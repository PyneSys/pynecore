"""
Read/write faults: timeouts, rate limits, unknown dispositions, storage
"""
import asyncio
import logging
import sqlite3
import time
import threading
from concurrent import futures

import pytest

from pynecore.core.broker.exceptions import (
    AuthenticationError,
    BrokerManualInterventionError,
    ExchangeConnectionError,
    ExchangeRateLimitError,
    OrderDispositionUnknownError,
    OrderSyncError,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import (
    EXTERNAL_FLATTEN_CONFIRM_GRACE_S,
    OrderSyncEngine,
    READ_OUTAGE_WARN_INTERVAL_S,
    READ_STUCK_GRACE_S,
    STORAGE_FAILURE_HALT_SYNCS,
)
from pynecore.core.plugin import ProviderError, TransientProviderError
from pynecore.core.broker.models import (
    FENCE_CAUSE_PREFIX,
    INTENT_KEY_SEP,
    QuarantineKind,
    ExchangeOrder,
    ExitIntent,
    OrderStatus,
    OrderType,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.lib.strategy import Order, Trade, _order_type_close

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _restart_identity,
    _pleg,
)


def __test_dispatch_connection_loss_is_a_warning_and_retried__(caplog):
    """A transport loss mid-dispatch self-heals on the next sync: no ERROR."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    b.raise_on_next_exit = ExchangeConnectionError("connection lost")
    n_exits = len(b.exit_calls)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(ExchangeConnectionError):
            engine.sync(BAR_TS + 60_000)
    dispatch_lines = [
        rec for rec in caplog.records
        if "L-X" in rec.getMessage() and "connection" in rec.getMessage()
    ]
    assert dispatch_lines and all(
        rec.levelno == logging.WARNING for rec in dispatch_lines
    ), "a self-healing connection loss was logged as an error"
    assert not [rec for rec in caplog.records if rec.levelno >= logging.ERROR]

    engine.sync(BAR_TS + 120_000)
    assert len(b.exit_calls) > n_exits, "the interrupted exit was not retried"
    assert f"L-X{INTENT_KEY_SEP}L" in engine.active_intents


# === Read-path backstop: untranslated transient faults park, never crash ===
#
# A plugin is contractually expected to translate a transient connectivity fault
# on a state-query READ into ``ExchangeConnectionError``. When a less-carefully-
# written plugin lets a raw provider/socket error escape instead, the engine's
# read-only bridge ``_run_async_read`` is the central safety net: it maps the
# untranslated transient to ``ExchangeConnectionError`` so the existing park-and-
# retry sites handle it rather than the raw error tearing down the live run.
# Reads are idempotent, so retry-next-bar is always safe. Mirrors the real
# cTrader net-drop crash on a per-bar reconcile ``get_position``.


def __test_reconcile_read_raw_retryable_provider_error_maps_to_exchange_connection__():
    """A raw retryable ``ProviderError`` on the reconcile read maps to a connection error.

    A raw retryable ``ProviderError`` on the reconcile ``get_position`` read is mapped to
    ``ExchangeConnectionError`` (the engine then parks + retries).
    """
    b = MockBroker()
    b.raise_on_next_get_position = TransientProviderError("net dropped mid-read")
    engine, _ = _mk_engine(b)
    with pytest.raises(ExchangeConnectionError):
        engine.reconcile()


def __test_reconcile_read_stdlib_connection_and_timeout_map_to_exchange_connection__():
    """Raw stdlib connection and timeout errors on a read map to a connection error.

    Raw stdlib ``ConnectionError`` / ``TimeoutError`` on a read map to
    ``ExchangeConnectionError`` too — covers a plugin that lets a socket/timeout fault
    propagate (or a wedged dispatch-bridge ``result(timeout=...)``).
    """
    for raw in (ConnectionError("socket gone"), TimeoutError("read timed out")):
        b = MockBroker()
        b.raise_on_next_get_position = raw
        engine, _ = _mk_engine(b)
        with pytest.raises(ExchangeConnectionError):
            engine.reconcile()


def __test_reconcile_read_rate_limit_maps_to_exchange_connection__():
    """A venue rate limit on the reconcile read maps to a connection error and parks.

    A venue rate limit (``error.too-many.requests`` -> ``ExchangeRateLimitError``) on the
    reconcile ``get_position`` read is a transient throttle: it maps to
    ``ExchangeConnectionError`` so the engine parks + retries instead of the run dying.
    Mirrors the real Capital.com ``GET /positions`` 429 crash.
    """
    b = MockBroker()
    b.raise_on_next_get_position = ExchangeRateLimitError(
        "API error occured: error.too-many.requests", retry_after=1.0,
    )
    engine, _ = _mk_engine(b)
    with pytest.raises(ExchangeConnectionError):
        engine.reconcile()


def __test_sync_skips_periodic_reconcile_rate_limit_then_recovers__():
    """A rate limit on periodic polling parks the reconcile; the run recovers after it.

    End-to-end: a venue rate limit during periodic ``get_position`` polling parks the
    reconcile and keeps the live run going, then recovers on the next poll once the throttle
    clears. Sibling of the connection-error test — proves a recoverable 429 never terminates
    the run.

    Also pins the pacing contract: while the venue's ``retry_after`` interval is
    unexpired the engine must park the read *locally* — a further sync issues no
    broker request at all. Without that, ``calc_on_every_tick`` would keep
    hammering a venue that just asked to be left alone.
    """

    b = MockBroker()
    b.raise_on_next_get_position = ExchangeRateLimitError(
        "API error occured: error.too-many.requests", retry_after=1.0,
    )
    engine, pos = _mk_engine(b)
    engine._reconcile_every = 1
    pos.size = 100.0
    pos.sign = 1.0
    pos.avg_price = 1.17
    pos.open_trades.append(Trade(
        size=100.0, entry_id="L", entry_bar_index=0, entry_time=0,
        entry_price=1.17, commission=0.0, entry_comment=None,
        entry_equity=1_000_000.0,
    ))

    engine.sync(BAR_TS)  # rate limit -> reconcile parked, run survives

    assert pos.size == 100.0
    assert pos.open_trades
    reads_after_throttle = b.get_position_calls
    assert engine._read_backoff_until > 0.0, "retry_after was not recorded"

    # Throttle still unexpired: the next sync must not touch the venue.
    b.position = None  # broker recovered, but we are not allowed to ask yet
    engine.sync(BAR_TS + 60_000)

    assert b.get_position_calls == reads_after_throttle, "read issued while throttled"
    assert pos.size == 100.0

    # Throttle expires -> the very next poll reads the flat broker and starts
    # the external-flatten confirmation clock; past the grace the book clears.
    engine._read_backoff_until = 0.0
    engine.sync(BAR_TS + 120_000)

    assert b.get_position_calls > reads_after_throttle
    assert pos.size == 100.0
    assert engine._flat_observed_since > 0.0  # type: ignore[attr-defined]
    engine._flat_observed_since = (  # type: ignore[attr-defined]
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)
    engine.sync(BAR_TS + 180_000)
    assert pos.size == 0.0
    assert pos.open_trades == []


def __test_timed_out_read_is_not_resubmitted_while_in_flight__():
    """
    A timed-out read stays owned and parks the next read instead of stacking one.

    ``result(timeout=...)`` abandons only the *wait* — the coroutine keeps running on the
    broker loop. The read bridge must therefore keep ownership of the timed-out future and
    park the next read, instead of stacking a second concurrent request on the same
    connection (three consecutive timeouts would otherwise leave three live reads piling
    into the plugin's shared executor).
    """

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True, name="test-loop")
    thread.start()
    started = threading.Event()
    loop.call_soon_threadsafe(started.set)
    assert started.wait(timeout=5.0), "loop failed to start"

    release = asyncio.Event()
    entered = threading.Event()
    concurrent_reads = 0

    class _SlowReadBroker(MockBroker):
        async def get_position(self, symbol):
            nonlocal concurrent_reads
            concurrent_reads += 1
            entered.set()
            # Blocks past ``execute_timeout``, exactly like a venue read whose
            # own request timeout is longer than the engine's bridge timeout.
            await release.wait()
            return self.position

    b = _SlowReadBroker()
    pos = BrokerPosition()
    engine = OrderSyncEngine(
        broker=b,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        event_loop=loop,
        execute_timeout=0.2,
    )

    try:
        # First read: wedged on the loop, the bridge gives up waiting.
        with pytest.raises(ExchangeConnectionError):
            engine._run_async_read(b.get_position(SYMBOL))
        assert entered.wait(timeout=5.0), "read never reached the broker"
        assert concurrent_reads == 1

        # Second read while the first is still unresolved: parked locally, and
        # crucially NOT handed to the broker.
        with pytest.raises(ExchangeConnectionError):
            engine._run_async_read(b.get_position(SYMBOL))
        assert concurrent_reads == 1, "a second read was stacked on the first"

        # Once the wedged read genuinely resolves, ownership is released and
        # reads resume. Ownership is dropped by the first cycle that observes
        # the future finished, so wait on the retained future itself.
        wedged = engine._inflight_read
        assert wedged is not None, "timed-out read was not retained"
        loop.call_soon_threadsafe(release.set)
        wedged.result(timeout=5.0)

        assert engine._run_async_read(b.get_position(SYMBOL)) is b.position
        assert concurrent_reads > 1
        assert engine._inflight_read is None
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()


def __test_late_rate_limit_from_timed_out_read_still_paces__():
    """
    A 429 arriving after a read timed out still paces the venue.

    A read that outruns ``execute_timeout`` and only *then* fails with a venue 429 must
    still pace the venue. The bridge stopped waiting, so the fault surfaces on the next
    cycle when the retained future is collected — dropping it there would discard
    ``retry_after`` and let the next tick hammer a venue that just asked to be left alone.
    """

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True, name="test-loop")
    thread.start()
    started = threading.Event()
    loop.call_soon_threadsafe(started.set)
    assert started.wait(timeout=5.0), "loop failed to start"

    release = asyncio.Event()

    class _LateRateLimitBroker(MockBroker):
        async def get_position(self, symbol):
            await release.wait()
            raise ExchangeRateLimitError(
                "API error occured: error.too-many.requests", retry_after=30.0,
            )

    b = _LateRateLimitBroker()
    pos = BrokerPosition()
    engine = OrderSyncEngine(
        broker=b,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        event_loop=loop,
        execute_timeout=0.2,
    )

    try:
        with pytest.raises(ExchangeConnectionError):
            engine._run_async_read(b.get_position(SYMBOL))

        wedged = engine._inflight_read
        assert wedged is not None, "timed-out read was not retained"
        loop.call_soon_threadsafe(release.set)
        with pytest.raises(ExchangeRateLimitError):
            wedged.result(timeout=5.0)

        assert engine._read_backoff_until == 0.0, "backoff armed too early"

        # Collecting the late failure must translate it and arm the backoff.
        with pytest.raises(ExchangeConnectionError):
            engine._run_async_read(b.get_position(SYMBOL))
        assert engine._read_backoff_until > time.monotonic(), \
            "late retry_after was discarded"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()


def __test_write_outrunning_the_bridge_waits_for_the_plugins_classification__():
    """
    A write outrunning the bridge window waits for the plugin's own classification.

    A write that outruns the bridge window must NOT die on a raw ``TimeoutError``: the venue
    call is still in flight and every plugin bounds it with its own timeout, whose
    classification is exactly what the park machinery needs (Capital.com's order POST bound
    is 50 s against the 30 s default window — a mid-outage EXIT dispatch outran the bridge
    live and the raw timeout killed the bot). The bridge keeps waiting on the same future
    and delivers the plugin's late ``OrderDispositionUnknownError`` verbatim.
    """

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True, name="test-loop")
    thread.start()
    started = threading.Event()
    loop.call_soon_threadsafe(started.set)
    assert started.wait(timeout=5.0), "loop failed to start"

    release = asyncio.Event()

    async def _slow_classifying_write():
        await release.wait()
        raise OrderDispositionUnknownError(
            "submit timed out mid-flight", client_order_id="coid-1",
        )

    b = MockBroker()
    pos = BrokerPosition()
    engine = OrderSyncEngine(
        broker=b,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        event_loop=loop,
        execute_timeout=0.2,
    )

    try:
        # Released only AFTER the first bridge window has expired but well
        # inside the classification grace — the shape of a venue call whose
        # own request timeout is longer than the engine's bridge window.
        loop.call_soon_threadsafe(loop.call_later, 0.35, release.set)
        with pytest.raises(OrderDispositionUnknownError):
            engine._run_async_write(_slow_classifying_write())
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()


def __test_write_unresolved_past_the_grace_parks_as_unknown_and_blocks_entries__():
    """
    A write unresolved past the grace parks as unknown and blocks new entries.

    A write still unresolved after the classification grace — a wedged loop or a plugin
    venue call with no timeout of its own — is a write of unknown outcome: it surfaces as
    :class:`OrderDispositionUnknownError` for the caller to park, blocks new entries under
    the untranslated-fault cause, and never escapes as a raw ``TimeoutError`` crash.
    """

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True, name="test-loop")
    thread.start()
    started = threading.Event()
    loop.call_soon_threadsafe(started.set)
    assert started.wait(timeout=5.0), "loop failed to start"

    release = asyncio.Event()

    async def _wedged_write():
        await release.wait()

    b = MockBroker()
    pos = BrokerPosition()
    engine = OrderSyncEngine(
        broker=b,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        event_loop=loop,
        execute_timeout=0.1,
    )

    try:
        with pytest.raises(OrderDispositionUnknownError) as excinfo:
            engine._run_async_write(_wedged_write(), client_order_id='coid-wedged')
        assert excinfo.value.client_order_id == 'coid-wedged'
        assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
        assert 'untranslated_write_fault' in engine._entry_block_causes  # type: ignore[attr-defined]
        assert not engine.venue_writes_blocked
    finally:
        # Release the wedged coroutine and let it finish BEFORE stopping the
        # loop, so teardown never destroys a still-pending task.
        loop.call_soon_threadsafe(release.set)

        async def _drain():
            return None

        asyncio.run_coroutine_threadsafe(_drain(), loop).result(timeout=5.0)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()


def __test_permanently_wedged_read_is_abandoned_and_the_run_keeps_going__():
    """
    A permanently wedged read is abandoned past the grace and the run keeps going.

    A read that never resolves parks every later read, which silently disables
    reconciliation — and the periodic reconcile runs AFTER ``_diff_and_dispatch`` and
    swallows its connection error, so nothing else would stop the engine from ordering
    against a position view it can no longer refresh. The guard must keep new exposure
    deferred for as long as the view is unconfirmed, and past ``READ_STUCK_GRACE_S`` it must
    abandon the wedge so a fresh read can go out — never halt: a venue outage is
    recoverable, and the run must pick up on its own the moment reads work again.
    """

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True, name="test-loop")
    thread.start()
    started = threading.Event()
    loop.call_soon_threadsafe(started.set)
    assert started.wait(timeout=5.0), "loop failed to start"

    release = asyncio.Event()

    class _WedgedReadBroker(MockBroker):
        reads_healthy = False

        async def get_position(self, symbol):
            if self.reads_healthy:
                return await MockBroker.get_position(self, symbol)
            await release.wait()
            return self.position

    b = _WedgedReadBroker()
    pos = BrokerPosition()
    engine = OrderSyncEngine(
        broker=b,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        event_loop=loop,
        execute_timeout=0.2,
    )

    try:
        with pytest.raises(ExchangeConnectionError):
            engine._run_async_read(b.get_position(SYMBOL))
        wedged = engine._inflight_read
        assert wedged is not None

        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        # Inside the grace: the wedge is kept (no stacking) and new exposure
        # is deferred, but the run is alive.
        engine.sync(BAR_TS)
        assert not engine.quarantined
        assert b.entry_calls == [], "entry dispatched against an unconfirmed view"
        assert engine._inflight_read is wedged, "a second read stacked inside the grace"

        # Age both the outage and the wedge past the grace.
        aged = time.monotonic() - (READ_STUCK_GRACE_S + 1.0)
        engine._reads_unconfirmed_since = aged
        engine._inflight_read_since = aged

        engine.sync(BAR_TS + 60_000)
        assert not engine.quarantined, "a read outage must never stop the run"
        assert b.entry_calls == [], "entry dispatched against an unconfirmed view"
        assert wedged.cancelled(), "the overdue read was not abandoned"
        fresh = engine._inflight_read
        assert fresh is not None, "no fresh read went out behind the abandoned one"
        assert fresh is not wedged, "the abandoned read was kept instead of a fresh one"

        # Connectivity returns: the fresh read resolves (late, so it only
        # counts as stale news), the next cycle re-reads live and dispatch
        # resumes without any restart.
        b.reads_healthy = True
        loop.call_soon_threadsafe(release.set)
        fresh.result(timeout=5.0)
        engine.sync(BAR_TS + 120_000)
        assert not engine.quarantined
        assert engine._read_view_confirmed
        assert len(b.entry_calls) == 1, "dispatch did not resume once reads recovered"
    finally:
        loop.call_soon_threadsafe(release.set)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()


def __test_late_read_failure_blocks_dispatch_in_the_same_sync__():
    """
    A retained failed read is collected before dispatch and blocks it in that sync.

    A retained read that has already completed with a fault must be collected BEFORE
    ``_diff_and_dispatch``. The periodic reconcile that would otherwise collect it runs at
    the end of ``sync``, so an order would go out first — dispatched against a position view
    that demonstrably could not be refreshed.
    """

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True, name="test-loop")
    thread.start()
    started = threading.Event()
    loop.call_soon_threadsafe(started.set)
    assert started.wait(timeout=5.0), "loop failed to start"

    release = asyncio.Event()

    class _LateFailingReadBroker(MockBroker):
        reads_healthy = False

        async def get_position(self, symbol):
            if self.reads_healthy:
                return await MockBroker.get_position(self, symbol)
            await release.wait()
            raise ExchangeRateLimitError(
                "API error occured: error.too-many.requests", retry_after=30.0,
            )

    b = _LateFailingReadBroker()
    pos = BrokerPosition()
    engine = OrderSyncEngine(
        broker=b,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        event_loop=loop,
        execute_timeout=0.2,
    )

    try:
        with pytest.raises(ExchangeConnectionError):
            engine._run_async_read(b.get_position(SYMBOL))

        wedged = engine._inflight_read
        assert wedged is not None
        loop.call_soon_threadsafe(release.set)
        with pytest.raises(ExchangeRateLimitError):
            wedged.result(timeout=5.0)

        # The read has now failed, but nothing has collected it yet.
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS)

        assert b.entry_calls == [], "order dispatched before the late read failure was collected"
        assert engine._read_backoff_until > time.monotonic(), "late retry_after was discarded"
        assert not engine.quarantined, "a recoverable late fault must not kill the run"

        # Next cycle, with reads healthy again, dispatch resumes — but only
        # because the guard's re-read actually lands: clearing the backoff is
        # not enough on its own, the broker view has to be confirmed afresh.
        engine._read_backoff_until = 0.0
        engine.sync(BAR_TS + 60_000)
        assert b.entry_calls == [], "dispatch resumed without a confirmed position re-read"

        # That re-read hit the throttle again and re-armed the backoff.
        assert engine._read_backoff_until > time.monotonic()

        b.reads_healthy = True
        engine._read_backoff_until = 0.0
        engine.sync(BAR_TS + 120_000)
        assert len(b.entry_calls) == 1
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()


def __test_read_outage_past_the_grace_keeps_running_and_recovers__(caplog):
    """
    A read outage past the grace escalates once per window; the run keeps going.

    The guard must not sit behind another read: ``_verify_pending_dispatches`` runs early in
    ``sync``, reads through the same bridge, and returns out of ``sync`` on its own
    ``ExchangeConnectionError`` — a guard placed after it would never re-read or escalate on
    exactly the outage runs it exists for. Past ``READ_STUCK_GRACE_S`` the outage is
    escalated to an ERROR log line (once per grace window, not on every sync) while the run
    keeps going with new exposure deferred, and the first successful read restores dispatch.
    """
    expected_coid = _preview_entry_coid("L", limit=50_000.0)

    class _AllReadsDownBroker(MockBroker):
        reads_down: bool = False

        async def get_open_orders(self, symbol=None):
            if self.reads_down:
                raise ExchangeConnectionError("socket closed")
            return await MockBroker.get_open_orders(self, symbol)

        async def get_position(self, symbol):
            if self.reads_down:
                raise ExchangeConnectionError("socket closed")
            return await MockBroker.get_position(self, symbol)

    b = _AllReadsDownBroker()
    b.raise_on_next_entry = OrderDispositionUnknownError(
        "simulated timeout", client_order_id=expected_coid,
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)
    assert expected_coid in engine.pending_verification, "no pending dispatch parked"

    # Every read is down from here: the pending verification bails out of sync
    # before anything else runs.
    b.reads_down = True
    engine.sync(BAR_TS)
    assert not engine.quarantined, "a transient read outage must not halt inside the grace"

    def outage_errors() -> list[logging.LogRecord]:
        return [
            rec for rec in caplog.records
            if rec.levelno == logging.ERROR and "reads have been unusable" in rec.getMessage()
        ]

    engine._reads_unconfirmed_since = time.monotonic() - (READ_STUCK_GRACE_S + 1.0)
    with caplog.at_level(logging.ERROR, logger="pyne_core_logger"):
        engine.sync(BAR_TS)
        assert not engine.quarantined, "a read outage is recoverable and must never stop the run"
        assert len(outage_errors()) == 1, "outage past the grace was not escalated"
        engine.sync(BAR_TS)
        assert not engine.quarantined
        assert len(outage_errors()) == 1, "outage escalated again inside the same grace window"

    # Reads are back: the very next sync confirms the view and the run goes on.
    b.reads_down = False
    engine.sync(BAR_TS + 60_000)
    assert not engine.quarantined
    assert engine._read_view_confirmed, "dispatch not re-enabled after reads recovered"


def __test_rate_limit_backoff_blocks_new_exposure__():
    """
    An unexpired rate-limit backoff blocks new exposure.

    While a venue ``retry_after`` backoff is unexpired the engine cannot read at all —
    nothing is retained in flight to inspect, so the guard must fall back on the
    confirmation flag rather than reading "no stuck read" as "healthy" and dispatching
    against a position view it has no way to refresh.
    """
    b = MockBroker()
    b.raise_on_next_get_position = ExchangeRateLimitError(
        "error.too-many.requests", retry_after=30.0,
    )
    engine, pos = _mk_engine(b)

    with pytest.raises(ExchangeConnectionError):
        engine.reconcile()
    assert engine._read_backoff_until > time.monotonic()
    assert engine._inflight_read is None, "a synchronous 429 retains nothing"

    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert b.entry_calls == [], "new exposure opened during the venue backoff"

    # Backoff expired: the guard's re-read lands and dispatch resumes.
    engine._read_backoff_until = 0.0
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1


def __test_unconfirmed_view_reports_a_deferred_entry_once_per_outage__(caplog):
    """
    A deferred entry is reported once per unconfirmed-view outage, not on every retry.

    A sync retries on every market update, so an outage must not repeat the same deferral
    WARNING on each retry (measured: 318 lines within one bar). Each deferred entry is
    reported once per unconfirmed stretch, and again when a later outage defers it anew.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)

    def throttle_reads() -> None:
        b.raise_on_next_get_position = ExchangeRateLimitError(
            "error.too-many.requests", retry_after=30.0,
        )
        with pytest.raises(ExchangeConnectionError):
            engine.reconcile()

    def deferral_lines() -> int:
        return sum(
            1 for rec in caplog.records
            if rec.levelno == logging.WARNING
            and "entry intent 'N' deferred" in rec.getMessage()
        )

    throttle_reads()
    pos.entry_orders["N"] = _entry_order("N", 1.0, limit=49_000.0)
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        for _ in range(5):
            engine.sync(BAR_TS)
        assert b.entry_calls == [], "new exposure opened on an unconfirmed view"
        assert deferral_lines() == 1, "deferral repeated within one outage"

        # Reads recover while the script no longer wants the entry.
        del pos.entry_orders["N"]
        engine._read_backoff_until = 0.0
        engine.sync(BAR_TS + 60_000)
        assert engine._read_view_confirmed

        # A later outage defers the entry again: reported again, once.
        throttle_reads()
        pos.entry_orders["N"] = _entry_order("N", 1.0, limit=49_000.0)
        for _ in range(3):
            engine.sync(BAR_TS + 120_000)
        assert deferral_lines() == 2, "a new outage's deferral was not reported"


def __test_unconfirmed_view_still_cancels_and_closes__():
    """
    An unconfirmed position view still lets cancels and closes through.

    The unconfirmed-view gate must only block *new* exposure. Cancelling an obsolete resting
    entry and dispatching ``strategy.close`` reduce risk — if they were skipped for the
    whole grace window the cancelled entry could still fill and an unwanted position would
    stay open while the strategy believes it asked to flatten.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    # Reads are throttled from here: the view can no longer be confirmed.
    b.raise_on_next_get_position = ExchangeRateLimitError(
        "error.too-many.requests", retry_after=30.0,
    )
    with pytest.raises(ExchangeConnectionError):
        engine.reconcile()
    assert engine._read_backoff_until > time.monotonic()

    # The script drops the resting entry, asks to flatten, and signals a new
    # entry in the same bar.
    del pos.entry_orders["L"]
    pos.entry_orders["N"] = _entry_order("N", 1.0, limit=49_000.0)
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -1.0, order_type=_order_type_close,
        exit_id="Close entry(s) order L",
    )
    engine.sync(BAR_TS + 60_000)

    assert [c.intent.pine_id for c in b.cancel_calls] == ["L"], \
        "obsolete resting entry was not cancelled on an unconfirmed view"
    assert len(b.close_calls) == 1, \
        "strategy.close was withheld on an unconfirmed view"
    assert len(b.entry_calls) == 1, "new exposure opened during the venue backoff"


def __test_unconfirmed_view_defers_the_bracket_of_a_deferred_fresh_entry__():
    """
    An unconfirmed view defers the bracket of a deferred fresh entry along with it.

    A fresh entry deferred on an unconfirmed view has no parent on the exchange, so its
    bracket must be deferred with it: an exit dispatched for a position that does not exist
    reaches the plugin as an orphan and a non-entry dispatch failure halts the bot. The
    bracket of an entry that is already working on the exchange must still go out.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    b.raise_on_next_get_position = ExchangeRateLimitError(
        "error.too-many.requests", retry_after=30.0,
    )
    with pytest.raises(ExchangeConnectionError):
        engine.reconcile()

    # Fresh bracketed entry plus a bracket for the already-working entry.
    pos.entry_orders["N"] = _entry_order("N", -1.0, limit=51_000.0)
    pos.exit_orders[("N-X", "N")] = _exit_order("N", -1.0, "N-X", stop=52_000.0)
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    engine.sync(BAR_TS + 60_000)

    assert len(b.entry_calls) == 1, "new exposure opened during the venue backoff"
    dispatched_exits = [
        c.intent.from_entry for c in b.exit_calls
        if isinstance(c.intent, ExitIntent)
    ]
    assert len(dispatched_exits) == len(b.exit_calls)
    assert dispatched_exits == ["L"], \
        "bracket of a deferred, never-dispatched entry reached the plugin"


def __test_read_resolving_at_the_timeout_boundary_is_not_lost__():
    """
    A read resolving at the timeout boundary is kept, its fault is not lost.

    ``result(timeout=...)`` can raise while the coroutine completes in the same instant.
    Dropping the future then would reduce a terminal fault — or a venue ``retry_after`` — to
    a plain bridge timeout, reopening the read gate on the very next cycle and hammering the
    venue it asked us to leave alone.
    """
    class _RacingFuture(futures.Future):
        """Times out on the bounded wait, yet is already resolved underneath."""

        def result(self, timeout=None):
            if timeout is not None:
                raise TimeoutError("bridge wait expired")
            return super().result()

    raced = _RacingFuture()
    raced.set_exception(
        ExchangeRateLimitError("error.too-many.requests", retry_after=30.0),
    )

    b = MockBroker()
    engine, _ = _mk_engine(b)
    # A loop only has to *exist* for the bridge to take its threadsafe path;
    # the submission itself is stubbed out below, so it never runs.
    engine._loop = asyncio.new_event_loop()

    def _fake_submit(coro, _loop):
        coro.close()
        return raced

    original = asyncio.run_coroutine_threadsafe
    asyncio.run_coroutine_threadsafe = _fake_submit
    try:
        with pytest.raises(ExchangeConnectionError):
            engine._run_async_read(b.get_position(SYMBOL))
    finally:
        asyncio.run_coroutine_threadsafe = original
        engine._loop.close()

    assert engine._read_backoff_until > time.monotonic(), \
        "the raced read's retry_after was discarded as a bridge timeout"
    assert engine._inflight_read is None, "a resolved future must not stay retained"


def __test_reconcile_read_non_retryable_provider_error_fails_loud__():
    """A non-retryable ``ProviderError`` on a read propagates and fails the run loud.

    A non-retryable ``ProviderError`` (permanent misconfig) is NOT mapped — it propagates so
    the run fails loud instead of looping forever.
    """
    b = MockBroker()
    b.raise_on_next_get_position = ProviderError("unknown symbol")  # retryable=False
    engine, _ = _mk_engine(b)
    with pytest.raises(ProviderError) as excinfo:
        engine.reconcile()
    # Stays the original provider error, NOT silently reclassified to a reconnect.
    assert not isinstance(excinfo.value, ExchangeConnectionError)


# === Write-path backstop: untranslated dispatch transients park, never dup ===
#
# The complement of the read backstop. A WRITE drop is disposition-ambiguous: a
# retry could duplicate a landed order, a blind park could strand a never-sent
# one. Only the plugin can tell pre-send from post-send, so an *untranslated*
# transient escaping a direct order write (``execute_*`` / ``modify_*``) is
# taken by ``_run_async_write`` as an unknown outcome: the write is parked for
# venue verification and new entries are blocked under the untranslated-fault
# cause until a quiet reconcile finds the venue matching the book. A plugin that
# DOES translate (ExchangeConnectionError / OrderDispositionUnknownError) is
# unaffected.


@pytest.mark.parametrize("fault", [
    TransientProviderError("link dropped after entry send"),
    ConnectionError("socket reset mid-dispatch"),
], ids=["retryable_provider_error", "stdlib_connection_error"])
def __test_write_untranslated_transient_parks_and_blocks_entries__(fault):
    """An untranslated transient write fault parks the entry and blocks new entries.

    A raw retryable ``ProviderError`` or stdlib ``ConnectionError`` escaping
    ``execute_entry`` parks the entry under its id for verification, blocks new entries and
    does NOT re-dispatch (no duplicate order); the run goes on.
    """
    expected_coid = _preview_entry_coid("L", limit=50_000.0)
    b = MockBroker()
    b.raise_on_next_entry = fault
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)

    assert expected_coid in engine.pending_verification
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert 'untranslated_write_fault' in engine._entry_block_causes  # type: ignore[attr-defined]
    assert not engine.venue_writes_blocked
    engine.sync(BAR_TS + 60_000)
    # Attempted exactly once — the ambiguous write is not retried.
    assert len(b.entry_calls) == 1


async def _raise_async(exc: BaseException) -> None:
    """A write coroutine that fails with ``exc``."""
    raise exc


def __test_untranslated_write_cause_ends_after_a_quiet_reconcile_on_a_matching_venue__():
    """The untranslated-fault entry block ends by itself.

    The reconcile right after the fault still counts the report and keeps the
    block; the next one sees no new report and the venue holding what the book
    holds (both flat), so it ends the cause and with it the quarantine.
    """
    b = MockBroker()
    engine, _pos = _mk_engine(b)
    with pytest.raises(OrderDispositionUnknownError):
        engine._run_async_write(  # type: ignore[attr-defined]
            _raise_async(ConnectionError("socket reset")), client_order_id='coid-u')
    assert 'untranslated_write_fault' in engine._entry_block_causes  # type: ignore[attr-defined]

    engine.reconcile()
    assert 'untranslated_write_fault' in engine._entry_block_causes  # type: ignore[attr-defined]
    engine.reconcile()
    assert 'untranslated_write_fault' not in engine._entry_block_causes  # type: ignore[attr-defined]
    assert not engine.quarantined


def __test_a_fence_cause_blocks_every_venue_write_of_the_process__():
    """A held ``fence:`` cause forbids exits and closes too, in this process only.

    The fenced zombie's replacement owns the position: the zombie must not
    write a single order. The block lives in memory (an entry block), so no
    other process or restart is caught by it.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(_fill_event('buy', 1.0, 50_000.0, pine_id="L"))  # type: ignore[attr-defined]
    engine.record_quarantine("lease lost", {}, cause=f"{FENCE_CAUSE_PREFIX}spot_inventory:X")
    assert engine.venue_writes_blocked
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK

    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    pos.exit_orders[("Close position order", None)] = Order(
        None, -1.0, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 60_000)
    assert b.exit_calls == [] and b.close_calls == []

    assert engine.end_quarantine_cause(f"{FENCE_CAUSE_PREFIX}spot_inventory:X", "test")
    assert not engine.venue_writes_blocked


def __test_write_disposition_unknown_parks_without_halt__():
    """A plugin-translated unknown disposition parks the write for verification, no halt.

    A plugin that DOES translate a post-send drop (``OrderDispositionUnknownError``) is
    parked for verification, NOT halted — the contract path is unaffected by the backstop.
    """
    b = MockBroker()
    b.raise_on_next_entry = OrderDispositionUnknownError(
        "entry ack timed out", client_order_id="coid-x",
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)

    assert not engine.quarantined


def __test_write_non_retryable_provider_error_parks_without_ending_the_run__():
    """A non-retryable ``ProviderError`` on a write is an unknown outcome, never a crash.

    The plugin did not say whether the request left, so the write is parked
    for venue verification under its id and never sent again blindly; the
    contract violation blocks new entries and is logged, and the run goes on.
    """
    expected_coid = _preview_entry_coid("L", limit=50_000.0)
    b = MockBroker()
    b.raise_on_next_entry = ProviderError("unsupported order type")  # retryable=False
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)

    assert expected_coid in engine.pending_verification
    assert 'untranslated_write_fault' in engine._entry_block_causes  # type: ignore[attr-defined]
    engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == 1


def _unclassified_faults() -> list:
    return [
        pytest.param(ValueError("bug in the plugin"), id="plugin_bug"),
        pytest.param(ProviderError("permanent"), id="non_retryable_provider_error"),
        pytest.param(ExchangeRateLimitError("throttled", 1.0), id="untranslated_rate_limit"),
        pytest.param(AuthenticationError("401"), id="untranslated_auth_error"),
        pytest.param(OrderSyncError("diverged"), id="bare_broker_error"),
    ]


def _write_path_setup(path: str, b: MockBroker, engine, pos, fault: Exception):
    """Drive ``path`` to the write that raises ``fault``; return the write's call list."""
    if path == 'entry':
        b.raise_on_next_entry = fault
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS)
        return b.entry_calls
    if path == 'modify_entry':
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS)
        b.raise_on_next_modify_entry = fault
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_000.0)
        engine.sync(BAR_TS + 60_000)
        return b.modify_entry_calls
    if path == 'cancel':
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS)
        b.raise_on_next_cancel = fault
        del pos.entry_orders["L"]
        engine.sync(BAR_TS + 60_000)
        return b.cancel_calls
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(_fill_event('buy', 1.0, 50_000.0, pine_id="L"))  # type: ignore[attr-defined]
    if path == 'exit':
        b.raise_on_next_exit = fault
        pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
        engine.sync(BAR_TS + 60_000)
        return b.exit_calls
    if path == 'modify_exit':
        pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
        engine.sync(BAR_TS + 60_000)
        b.raise_on_next_modify_exit = fault
        pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=48_000.0)
        engine.sync(BAR_TS + 120_000)
        return b.modify_exit_calls
    assert path == 'close'
    b.raise_on_next_close = fault
    pos.exit_orders[("Close position order", None)] = Order(
        None, -1.0, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 60_000)
    return b.close_calls


@pytest.mark.parametrize('fault', _unclassified_faults())
@pytest.mark.parametrize('path', ['entry', 'modify_entry', 'cancel', 'exit', 'modify_exit', 'close'])
def __test_an_unclassified_write_fault_is_an_unknown_outcome_on_every_path__(path, fault):
    """Any exception outside the classified write outcomes leaves the run going.

    The write may have reached the venue: it is taken as one of unknown
    outcome (the venue settles it), never sent again blindly, and the plugin's
    contract violation blocks new entries. Before, the exception escaped the
    sync and ended the run.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    calls = _write_path_setup(path, b, engine, pos, fault)
    n_calls = len(calls)
    assert 'untranslated_write_fault' in engine._entry_block_causes  # type: ignore[attr-defined]
    assert not engine.venue_writes_blocked
    engine.sync(BAR_TS + 180_000)
    assert len(calls) == n_calls, "the write of unknown outcome is not sent again blindly"


def _preview_entry_coid(pine_id: str, *, limit: float, bar_ts: int = BAR_TS) -> str:
    """Learn the ``client_order_id`` the engine will allocate for a given entry."""
    noop = MockBroker()
    engine, pos = _mk_engine(noop)
    pos.entry_orders[pine_id] = _entry_order(pine_id, 1.0, limit=limit)
    engine.sync(bar_ts)
    return noop.entry_calls[0].client_order_id('e')


def __test_verify_pending_promotes_matched_order__():
    """``_verify_pending_dispatches`` matches a pending CO-ID against open orders."""
    expected_coid = _preview_entry_coid("L", limit=50_000.0)

    b = MockBroker()
    b.raise_on_next_entry = OrderDispositionUnknownError(
        "simulated timeout", client_order_id=expected_coid,
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)
    assert expected_coid in engine.pending_verification

    # The order actually did land; surface it on get_open_orders.
    b.open_orders = [
        ExchangeOrder(
            id="xchg-42", symbol=SYMBOL, side="buy",
            order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.0,
            remaining_qty=1.0, price=50_000.0, stop_price=None,
            average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="",
            client_order_id=expected_coid,
        ),
    ]

    engine.sync(BAR_TS)

    assert expected_coid not in engine.pending_verification
    assert engine.order_mapping["L"] == ["xchg-42"]


def __test_exit_dispatch_waits_for_a_parked_parent_entry__():
    """An exit is not armed while its parent entry's dispatch is parked."""
    # A parked entry may never have reached the venue; on a spot venue the
    # exit legs are plain sells, so arming them would sell inventory the
    # bot never bought. The exit dispatches once the parent is confirmed.
    expected_coid = _preview_entry_coid("L", limit=50_000.0)

    b = MockBroker()
    b.raise_on_next_entry = OrderDispositionUnknownError(
        "simulated timeout", client_order_id=expected_coid,
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("L-X", "L")] = _exit_order(
        "L", -1.0, "L-X", limit=60_000.0, stop=45_000.0,
    )

    engine.sync(BAR_TS)
    assert expected_coid in engine.pending_verification
    assert b.exit_calls == []
    assert f"L-X{INTENT_KEY_SEP}L" not in engine.active_intents

    # Still parked on the next sync: the re-emitted exit keeps waiting.
    engine.sync(BAR_TS + 60_000)
    assert b.exit_calls == []

    # The entry did land; the exit arms right after the promotion.
    b.open_orders = [
        ExchangeOrder(
            id="xchg-42", symbol=SYMBOL, side="buy",
            order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.0,
            remaining_qty=1.0, price=50_000.0, stop_price=None,
            average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="",
            client_order_id=expected_coid,
        ),
    ]
    engine.sync(BAR_TS + 120_000)
    assert expected_coid not in engine.pending_verification
    assert len(b.exit_calls) == 1
    assert f"L-X{INTENT_KEY_SEP}L" in engine.active_intents


def __test_exit_dispatch_proceeds_for_a_parked_parent_with_a_recorded_fill__():
    """A fill recorded for the parked parent is proof it landed — no gate."""
    expected_coid = _preview_entry_coid("L", limit=50_000.0)

    b = MockBroker()
    b.raise_on_next_entry = OrderDispositionUnknownError(
        "simulated timeout", client_order_id=expected_coid,
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert expected_coid in engine.pending_verification

    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    pos.exit_orders[("L-X", "L")] = _exit_order(
        "L", -1.0, "L-X", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS + 60_000)

    assert len(b.exit_calls) == 1


def __test_exit_modify_waits_for_a_parked_parent_entry__():
    """An exit amend is deferred while the parent's replacement is parked."""
    # The default modify is cancel + re-execute: with the parent's own
    # amend parked, fresh exit legs would protect a position that may not
    # exist. The old exit stays as it is and the amend runs once the parent
    # resolves.
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("L-X", "L")] = _exit_order(
        "L", -1.0, "L-X", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    assert len(b.exit_calls) == 1

    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=51_000.0)
    pos.exit_orders[("L-X", "L")] = _exit_order(
        "L", -1.0, "L-X", limit=61_000.0, stop=45_000.0,
    )
    b.raise_on_next_modify_entry = OrderDispositionUnknownError(
        "replacement submit timed out", client_order_id="coid-L-replacement",
    )
    engine.sync(BAR_TS + 60_000)

    assert "coid-L-replacement" in engine.pending_verification
    assert b.modify_exit_calls == []
    assert len(b.exit_calls) == 1
    active_exit = engine.active_intents[f"L-X{INTENT_KEY_SEP}L"]
    assert isinstance(active_exit, ExitIntent)
    assert active_exit.tp_price == 60_000.0

    # The replacement lands; the deferred exit amend runs on the next diff.
    b.open_orders = [
        ExchangeOrder(
            id="xchg-43", symbol=SYMBOL, side="buy",
            order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.0,
            remaining_qty=1.0, price=51_000.0, stop_price=None,
            average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="",
            client_order_id="coid-L-replacement",
        ),
    ]
    engine.sync(BAR_TS + 120_000)

    assert "coid-L-replacement" not in engine.pending_verification
    assert len(b.modify_exit_calls) == 1
    active_exit = engine.active_intents[f"L-X{INTENT_KEY_SEP}L"]
    assert isinstance(active_exit, ExitIntent)
    assert active_exit.tp_price == 61_000.0


def __test_verify_pending_connection_error_keeps_pending__():
    """A transient read failure must leave parked dispatches for the next sync."""
    expected_coid = _preview_entry_coid("L", limit=50_000.0)

    b = MockBroker()
    b.raise_on_next_entry = OrderDispositionUnknownError(
        "simulated timeout", client_order_id=expected_coid,
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)
    b.raise_on_next_get_open_orders = ExchangeConnectionError("dns failed")
    pos.entry_orders["M"] = _entry_order("M", 1.0, limit=51_000.0)

    engine.sync(BAR_TS + 60_000)

    assert expected_coid in engine.pending_verification
    assert len(b.entry_calls) == 1
    assert "M" not in engine.active_intents

    engine.sync(BAR_TS + 120_000)

    assert expected_coid in engine.pending_verification
    assert len(b.entry_calls) == 2
    assert b.entry_calls[-1].intent.pine_id == "M"


def __test_a_plugin_report_on_dispatch_parks_the_write__():
    """A ``BrokerManualInterventionError`` from ``execute_entry`` parks the entry.

    The plugin could not tell what the write did: the entry is parked under
    its id for venue verification (never sent again blindly), and the report
    blocks new entries without stopping the run or the venue writes.
    """
    expected_coid = _preview_entry_coid("L", limit=50_000.0)
    b = MockBroker()
    b.raise_on_next_entry = BrokerManualInterventionError("venue answer not understood")
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)

    assert expected_coid in engine.pending_verification
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert not engine.venue_writes_blocked
    assert any(cause is not None and cause.startswith('intervention:')
               for cause in engine._entry_block_causes)
    engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == 1


def __test_read_outage_warnings_are_throttled_across_tick_syncs__(caplog):
    """
    Read-outage warnings are throttled across tick syncs, once per interval.

    ``calc_on_every_tick`` syncs on every market update, and a feed reconnect can replay a
    burst of ticks in well under a second: during a read outage every one of those syncs
    used to write the same WARNING lines. The outage is reported once per
    ``READ_OUTAGE_WARN_INTERVAL_S`` per unconfirmed stretch — the first failure immediately
    — and the throttle resets once a read confirms the view, so the next outage is again
    reported at once.
    """
    class _ReadsDownBroker(MockBroker):
        down: bool = False

        async def get_open_orders(self, symbol=None):
            if self.down:
                raise ExchangeConnectionError("not connected")
            return await MockBroker.get_open_orders(self, symbol)

        async def get_position(self, symbol):
            if self.down:
                raise ExchangeConnectionError("not connected")
            return await MockBroker.get_position(self, symbol)

    b = _ReadsDownBroker()
    engine, _ = _mk_engine(b)
    engine._reconcile_every = 1
    engine.sync(BAR_TS)

    def outage_warnings() -> list[logging.LogRecord]:
        return [
            rec for rec in caplog.records
            if rec.levelno == logging.WARNING and "not connected" in rec.getMessage()
        ]

    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        b.down = True
        # A burst of tick syncs inside one outage: reported exactly once.
        for i in range(6):
            engine.sync(BAR_TS + 1_000 * i)
        assert not engine.quarantined
        assert len(outage_warnings()) == 1, "burst syncs re-reported the same outage"
        assert not engine._read_view_confirmed

        # Past the interval the outage is reported again, with the view age.
        engine._read_outage_warned_at -= READ_OUTAGE_WARN_INTERVAL_S + 1.0
        engine._reads_unconfirmed_since -= 5.0
        engine.sync(BAR_TS + 60_000)
        assert len(outage_warnings()) == 2
        assert "unconfirmed for 5s" in outage_warnings()[-1].getMessage()
        assert "deferred" in outage_warnings()[-1].getMessage()

        # Reads recover: the throttle resets, so a fresh outage is reported
        # immediately rather than waiting out the previous stretch's interval.
        b.down = False
        engine.sync(BAR_TS + 120_000)
        assert engine._read_view_confirmed
        b.down = True
        engine.sync(BAR_TS + 121_000)
        assert len(outage_warnings()) == 3


def _start_test_loop() -> tuple[asyncio.AbstractEventLoop, asyncio.Event]:
    """Start a broker loop on a daemon thread; ``release`` frees stalled coroutines."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True, name="test-loop")
    thread.start()
    started = threading.Event()
    loop.call_soon_threadsafe(started.set)
    assert started.wait(timeout=5.0), "loop failed to start"
    return loop, asyncio.Event()


def _stop_test_loop(loop: asyncio.AbstractEventLoop, release: asyncio.Event) -> None:
    """Release every stalled coroutine, let it finish, then stop the loop."""
    async def _finish() -> None:
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    asyncio.run_coroutine_threadsafe(_finish(), loop).result(timeout=5.0)
    loop.call_soon_threadsafe(loop.stop)


def __test_recovery_bridge_timeout_surfaces_unknown_disposition__():
    """An expired bridge wait on a one-way recovery step is an unknown disposition, not a crash."""
    loop, release = _start_test_loop()
    try:
        b = MockBroker()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=BrokerPosition(),
            symbol=SYMBOL,
            run_tag=RUN_TAG,
            event_loop=loop,
            execute_timeout=0.1,
        )
        with pytest.raises(OrderDispositionUnknownError) as excinfo:
            engine._run_async_recovery(release.wait(), client_order_id="coid-clear")
        assert excinfo.value.client_order_id == "coid-clear"
        assert isinstance(excinfo.value.cause, TimeoutError)
    finally:
        _stop_test_loop(loop, release)


def __test_hedging_exit_cancel_bridge_timeout_does_not_crash__(tmp_path):
    """A stalled per-exit bracket clear retires the exit instead of killing the run.

    Measured live 2026-10-04 (bybit chaos cycle 228): a REST stall made the
    one-way ``run_exit_bracket_clear`` outrun the dispatch bridge inside
    ``_dispatch_cancel`` and the raw ``TimeoutError`` escaped ``_broker_sync``.
    """

    loop, release = _start_test_loop()
    try:
        with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
            ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
            b = MockBroker()
            b.position_port = b
            b.raw_legs = [_pleg("1", "buy", 2.0)]
            engine = OrderSyncEngine(
                broker=b,  # type: ignore[arg-type]
                position=BrokerPosition(),
                symbol=SYMBOL,
                run_tag=RUN_TAG,
                event_loop=loop,
                execute_timeout=0.1,
                store_ctx=ctx,
            )
            ex = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell",
                            qty=2.0, tp_price=120.0, sl_price=90.0)
            engine._dispatch_new(ex)
            assert set(engine.order_mapping[ex.intent_key]) == {"bracket:1"}

            stalled = threading.Event()

            async def _stalled_amend(symbol, leg_id, *, side, tp_price, sl_price,
                                     trail_offset, qty, coid):
                stalled.set()
                await release.wait()

            b.amend_bracket = _stalled_amend
            engine._dispatch_cancel(ex)
            assert stalled.is_set(), "the bracket clear never reached the port"
            # Unknown disposition on a whole-row exit: eager retire, no halt.
            assert ex.intent_key not in engine.order_mapping
            assert engine._cancel_disposition_pending == {}
    finally:
        _stop_test_loop(loop, release)


def __test_a_stalled_retirement_cannot_overwrite_a_newer_stop__(tmp_path):
    """A retirement the bridge gave up on holds the leg until it ends, so it cannot land last.

    The stalled clear keeps running on the broker loop after the bridge wait
    expired. A fresh attach of the exit sent meanwhile would reach the venue
    first and be wiped when the clear finally lands, leaving the position
    without its stop.
    """

    loop, release = _start_test_loop()
    try:
        with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
            ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
            b = MockBroker()
            b.position_port = b
            b.raw_legs = [_pleg("1", "buy", 2.0)]
            engine = OrderSyncEngine(
                broker=b,  # type: ignore[arg-type]
                position=BrokerPosition(),
                symbol=SYMBOL,
                run_tag=RUN_TAG,
                event_loop=loop,
                execute_timeout=0.1,
                store_ctx=ctx,
            )
            ex = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell",
                            qty=2.0, tp_price=120.0, sl_price=90.0)
            engine._dispatch_new(ex)

            stalled = threading.Event()
            venue_writes: list[tuple[float | None, float | None]] = []
            healthy_amend = b.amend_bracket

            async def _stalled_amend(symbol, leg_id, *, side, tp_price, sl_price,
                                     trail_offset, qty, coid):
                stalled.set()
                await release.wait()
                venue_writes.append((tp_price, sl_price))

            async def _recording_amend(symbol, leg_id, *, side, tp_price, sl_price,
                                       trail_offset, qty, coid):
                venue_writes.append((tp_price, sl_price))
                await healthy_amend(symbol, leg_id, side=side, tp_price=tp_price,
                                    sl_price=sl_price, trail_offset=trail_offset,
                                    qty=qty, coid=coid)

            b.amend_bracket = _stalled_amend
            engine._dispatch_cancel(ex)
            assert stalled.is_set()
            # The script places the exit again with a new stop while the clear
            # is still in flight: it is parked, nothing reaches the venue.
            b.amend_bracket = _recording_amend
            newer = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell",
                               qty=2.0, tp_price=120.0, sl_price=95.0)
            engine._dispatch_new(newer)
            engine._active_intents[newer.intent_key] = newer
            assert venue_writes == []

            # The clear lands late. The settle pass then brings the leg to the
            # exit's levels: the newer stop is the LAST write on the venue.
            emulator = engine._one_way_emulator
            asyncio.run_coroutine_threadsafe(
                _release_and_let_finish(release, emulator), loop).result(timeout=5.0)
            engine._settle_one_way_leg_writes(b)
            assert venue_writes == [(None, None), (120.0, 95.0)]
            assert engine.pending_verification == {}
    finally:
        _stop_test_loop(loop, release)


async def _release_and_let_finish(release: asyncio.Event, emulator) -> None:
    """Free the stalled port call and yield until its write is settled by its own return."""
    release.set()
    for _ in range(100):
        if not emulator._unsettled_writes:
            return
        await asyncio.sleep(0)


def __test_a_storage_failure_ends_the_sync_and_retries_it__():
    """A raw storage error of a dispatch ends the sync without stopping the run."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    b.raise_on_next_entry = sqlite3.OperationalError("disk I/O error")

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 1
    assert not engine.quarantined
    # Nothing uncommitted is kept: the entry is not taken for live.
    assert "L" not in engine.active_intents
    assert "L" not in engine.order_mapping
    # The next sync re-dispatches it.
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 2
    assert engine.active_intents.keys() == {"L"}


def __test_a_persistent_storage_failure_quarantines_after_the_bounded_retry__():
    """A store that keeps failing quarantines the bot after the bounded retry; it never exits."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    for _ in range(STORAGE_FAILURE_HALT_SYNCS - 1):
        b.raise_on_next_entry = sqlite3.OperationalError("database or disk is full")
        engine.sync(BAR_TS)
        assert not engine.quarantined
    b.raise_on_next_entry = sqlite3.OperationalError("database or disk is full")
    engine.sync(BAR_TS)
    assert engine.quarantined
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    # Alive but opening nothing: the next sync runs and sends no entry.
    calls = len(b.entry_calls)
    engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == calls
    assert not engine.quarantined


def __test_a_storage_quarantine_ends_by_itself_once_the_store_works_again__():
    """The store recovers: the first sync whose writes all land ends the quarantine.

    No operator resume: the bot dispatches the strategy's entries again from
    the next sync on, in the same process. A store that fails again under an
    other cause keeps its own cause, so that latch does not end early.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    for _ in range(STORAGE_FAILURE_HALT_SYNCS):
        b.raise_on_next_entry = sqlite3.OperationalError("database or disk is full")
        engine.sync(BAR_TS)
    assert engine.quarantined
    engine.sync(BAR_TS + 60_000)
    assert not engine.quarantined
    calls = len(b.entry_calls)
    engine.sync(BAR_TS + 120_000)
    assert len(b.entry_calls) == calls + 1
    assert engine.active_intents.keys() == {"L"}

    engine.record_quarantine("own trouble", cause="other")
    for _ in range(STORAGE_FAILURE_HALT_SYNCS):
        engine._note_storage_failure(sqlite3.OperationalError("disk I/O error"))
    engine.end_quarantine_cause("other", "resolved")
    assert engine.quarantined, "the storage cause still holds"


def __test_a_clean_sync_resets_the_storage_failure_count__():
    """Only consecutive failed syncs count toward the halt."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    for _ in range(STORAGE_FAILURE_HALT_SYNCS - 1):
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        b.raise_on_next_entry = sqlite3.OperationalError("disk I/O error")
        engine.sync(BAR_TS)
    engine.sync(BAR_TS)
    assert engine.active_intents.keys() == {"L"}
    pos.entry_orders["S"] = _entry_order("S", 1.0, limit=50_000.0)
    b.raise_on_next_entry = sqlite3.OperationalError("disk I/O error")
    engine.sync(BAR_TS)
    assert not engine.quarantined
