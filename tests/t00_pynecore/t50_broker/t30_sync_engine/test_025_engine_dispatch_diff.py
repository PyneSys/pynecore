"""
Diff and dispatch: place, amend, cancel, interceptors, event stream, stop
"""
import asyncio
import logging
import threading
from dataclasses import replace

import pytest

from pynecore.core.broker.exceptions import (
    BrokerManualInterventionError,
    ClientOrderIdSpentError,
    ExchangeOrderRejectedError,
)
from pynecore.core.broker.models import (
    QuarantineKind,
    CloseIntent,
    OrderType,
    LegType,
    InterceptorResult,
)
from pynecore.core.broker import interrupt_guard, sync_engine as se
from pynecore.core.broker.sync_engine import _PartialBracketModifyDeferred

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _order_order,
)


# === Diff / dispatch ===


def __test_new_entry_dispatches_execute_entry__():
    """A fresh entry intent dispatches ``execute_entry`` and registers active tracking."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 1
    assert b.entry_calls[0].intent.pine_id == "L"
    assert b.entry_calls[0].intent.limit == 50_000.0
    assert engine.active_intents.keys() == {"L"}
    assert engine.order_mapping["L"] == ["xchg-1"]


def __test_stop_during_a_dispatch_is_raised_after_the_sync__():
    """A stop request that lands mid-dispatch lets the sync record the order.

    Measured live (capitalcom cycle 268, 2026-10-11): the rotation SIGTERM
    arrived during a market entry POST; the venue opened the position while
    the interrupted run never recorded it.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    original = b.execute_entry

    async def _entry_hit_by_stop(envelope):
        interrupt_guard.request_interrupt()
        return await original(envelope)

    b.execute_entry = _entry_hit_by_stop  # type: ignore[method-assign]
    try:
        with pytest.raises(KeyboardInterrupt):
            engine.sync(BAR_TS)
    finally:
        interrupt_guard._pending = False  # noqa
    assert len(b.entry_calls) == 1
    assert engine.active_intents.keys() == {"L"}
    assert "L" in engine.order_mapping


def __test_settle_in_flight_fills_waits_for_the_market_fill__():
    """A stopped run ingests the fill of a market entry it already dispatched."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    assert engine.awaiting_market_fills()

    engine.on_order_event(_fill_event('buy', 1.0, 50_000.0, pine_id="L", xchg_id="x1"))
    assert engine.settle_in_flight_fills(5.0)
    assert pos.size == 1.0
    assert not engine.awaiting_market_fills()


@pytest.mark.parametrize("event_type", ["partial", "filled"])
def __test_a_market_entry_filled_net_of_a_base_fee_is_not_awaited_once_complete__(
        event_type: str):
    """A spot buy is booked net of its base-coin fee: the fills never add up to the qty.

    Measured live: every stop of a Bybit spot run with an open position waited
    out the settle bound and warned of a market order still waiting for its fill.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 0.01)
    engine.sync(BAR_TS)
    (ref,) = engine.order_mapping["L"]

    engine.on_order_event(_fill_event(
        'buy', 0.009995, 2419.39, pine_id="L", xchg_id=ref, event_type=event_type,
        filled_qty=0.01 if event_type == "filled" else 0.005,
        remaining_qty=0.0 if event_type == "filled" else 0.005,
    ))
    engine.apply_async_events()

    assert engine.awaiting_market_fills() is (event_type == "partial")


def __test_a_market_re_entry_after_a_completed_one_is_awaited__():
    """The completion of an earlier entry under the same id says nothing of the next one."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("L-X", "L")] = _exit_order("L", -1.0, "L-X", stop=45_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L", xchg_id="xchg-L", fill_id="f-L"))
    sl = _fill_event('sell', 1.0, 45_000.0, pine_id="L-X", leg=LegType.STOP_LOSS,
                     xchg_id="xchg-SL", fill_id="f-SL")
    engine._route_event(replace(sl, from_entry="L"))  # type: ignore[attr-defined]
    assert pos.size == 0.0

    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS + 60_000)

    assert [call.intent.pine_id for call in b.entry_calls] == ["L", "L"]
    assert engine.awaiting_market_fills()


def __test_settle_in_flight_fills_gives_up_at_the_timeout__():
    """No fill arriving within the bound ends the wait with ``False``."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    assert not engine.settle_in_flight_fills(0.05)
    assert pos.size == 0.0


def __test_resting_limit_entry_is_not_awaited_at_stop__():
    """A working limit entry may rest for hours — the stop does not wait for it."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=40_000.0)
    engine.sync(BAR_TS)
    assert not engine.awaiting_market_fills()
    assert engine.settle_in_flight_fills(0.05)


def __test_unchanged_entry_is_not_redispatched__():
    """An unchanged entry across two syncs is dispatched only once."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)
    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 1  # only once


def __test_modified_entry_dispatches_modify_entry__():
    """A changed entry limit dispatches ``modify_entry`` with the envelope identity preserved."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)

    # Replace with a different limit price
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_500.0)
    engine.sync(BAR_TS)

    assert len(b.modify_entry_calls) == 1
    old, new = b.modify_entry_calls[0]
    assert old.intent.limit == 50_000.0 and new.intent.limit == 49_500.0
    # Envelope identity is pinned on first dispatch and preserved on modify —
    # that is what makes the exchange treat the amend as idempotent.
    assert old.bar_ts_ms == new.bar_ts_ms == BAR_TS
    assert old.run_tag == new.run_tag == RUN_TAG


def __test_entry_spent_coid_redispatches_same_sync__():
    """A spent client order id re-anchors and re-dispatches within the same sync."""
    # A venue that never allows client-id reuse refuses a create whose
    # deterministic id was consumed by a now-dead order. Unlike a plain
    # reject (signal dropped, next bar re-evaluates), nothing is wrong with
    # the intent itself — the engine bumps ``retry_seq`` and re-sends
    # immediately so the entry lands in the SAME sync.
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    b.raise_on_next_entry = ClientOrderIdSpentError("orderLinkId spent")

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 2
    spent, redispatched = b.entry_calls
    assert spent.bar_ts_ms == redispatched.bar_ts_ms == BAR_TS
    assert spent.retry_seq == 0
    assert redispatched.retry_seq == 1
    assert engine.active_intents.keys() == {"L"}
    assert engine.order_mapping["L"] == ["xchg-1"]


def __test_entry_modify_spent_coid_dispatches_replacement_fresh__():
    """A spent id from the modify fallback re-anchors and dispatches the NEW intent fresh."""
    # The default cancel+recreate modify re-sends the pinned id the cancel
    # just spent; a no-reuse venue refuses it with nothing left live. The
    # engine must not halt and must not leave the key without a working
    # order: it re-anchors and dispatches the replacement as a fresh entry.
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_500.0)
    b.raise_on_next_modify_entry = ClientOrderIdSpentError("orderLinkId spent")
    engine.sync(BAR_TS)

    assert len(b.modify_entry_calls) == 1
    assert len(b.entry_calls) == 2
    redispatched = b.entry_calls[1]
    assert redispatched.intent.limit == 49_500.0
    # Same-bar re-anchor: identical bar_ts_ms, bumped retry_seq -> fresh id.
    assert redispatched.bar_ts_ms == BAR_TS
    assert redispatched.retry_seq == 1
    assert engine.active_intents["L"].limit == 49_500.0
    assert engine.order_mapping["L"] == ["xchg-2"]


@pytest.mark.parametrize("bar_ts, retry_seq", [
    # Same bar: the cancelled limit's id is spent, so the market takes a fresh one.
    (BAR_TS, 1),
    # A later bar mints its own id anyway.
    (BAR_TS + 60_000, 0),
])
def __test_an_entry_turned_market_is_replaced_not_amended__(bar_ts, retry_seq):
    """A working limit entry turned market is cancelled and re-dispatched, not amended.

    A working limit entry Pine turns into a market one is cancelled and the market entry
    dispatched fresh: an amend cannot change an order's type (measured live: cTrader refused
    the amend with ``limitPrice`` 0).
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)

    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(bar_ts)

    assert b.modify_entry_calls == []
    assert len(b.cancel_calls) == 1
    assert len(b.entry_calls) == 2
    replacement = b.entry_calls[1]
    assert replacement.intent.order_type is OrderType.MARKET
    assert (replacement.bar_ts_ms, replacement.retry_seq) == (bar_ts, retry_seq)
    assert replacement.client_order_id('e') != b.entry_calls[0].client_order_id('e')
    assert engine.active_intents["L"].order_type is OrderType.MARKET
    assert engine.order_mapping["L"] == ["xchg-2"]
    assert not engine.quarantined
    # A fill the cancelled limit still reports is not the market entry's.
    engine.on_order_event(_fill_event(
        'buy', 0.4, 50_000.0, pine_id="L", xchg_id="xchg-1", event_type='partial',
        filled_qty=0.4, remaining_qty=0.6,
    ))
    engine.apply_async_events()
    assert engine._active_entry_filled_qty.get("L", 0.0) == 0.0


def __test_an_entry_type_change_waits_for_its_cancel_to_land__():
    """An entry type change sends the market replacement once the limit's cancel landed.

    The market replacement goes out only once the limit's cancel landed: a still-working
    limit beside it would open the position twice.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)

    pos.entry_orders["L"] = _entry_order("L", 1.0)
    b.false_on_next_cancel = True
    engine.sync(BAR_TS + 60_000)

    assert len(b.entry_calls) == 1
    assert engine.active_intents["L"].limit == 50_000.0

    engine.sync(BAR_TS + 120_000)

    assert len(b.entry_calls) == 2
    assert b.entry_calls[1].intent.order_type is OrderType.MARKET
    assert engine.active_intents["L"].order_type is OrderType.MARKET


def __test_a_refused_entry_amend_cancels_and_dispatches_afresh__():
    """A refused entry amend cancels the working order and re-dispatches without a halt.

    The venue refusing an entry amend does not halt the run: the working order is cancelled
    and the next sync dispatches Pine's entry afresh.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)

    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_500.0)
    b.raise_on_next_modify_entry = ExchangeOrderRejectedError("illegal value of limitPrice")
    engine.sync(BAR_TS)

    assert not engine.quarantined
    assert len(b.modify_entry_calls) == 1
    assert len(b.cancel_calls) == 1
    assert "L" not in engine.active_intents

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 2
    fresh = b.entry_calls[1]
    assert fresh.intent.limit == 49_500.0
    assert (fresh.bar_ts_ms, fresh.retry_seq) == (BAR_TS, 1)
    assert engine.active_intents["L"].limit == 49_500.0
    engine.on_order_event(_fill_event(
        'buy', 0.4, 50_000.0, pine_id="L", xchg_id="xchg-1", event_type='partial',
        filled_qty=0.4, remaining_qty=0.6,
    ))
    engine.apply_async_events()
    assert engine._active_entry_filled_qty.get("L", 0.0) == 0.0


def __test_a_refused_entry_amend_waits_for_its_cancel_to_land__():
    """After a refused amend, Pine's entry waits until the retried cancel lands.

    While the cancel after a refused amend is refused, or does not land, it is retried every
    sync and Pine's entry is not dispatched beside the still-working order; it goes out once
    the cancel lands.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)

    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_500.0)
    b.raise_on_next_modify_entry = ExchangeOrderRejectedError("illegal value of limitPrice")
    b.raise_on_next_cancel = ExchangeOrderRejectedError("cancel refused")
    engine.sync(BAR_TS + 60_000)

    assert not engine.quarantined
    assert "L" not in engine.active_intents
    assert engine.order_mapping["L"] == ["xchg-1"]

    b.raise_on_next_cancel = ExchangeOrderRejectedError("cancel refused")
    engine.sync(BAR_TS + 120_000)
    b.false_on_next_cancel = True
    engine.sync(BAR_TS + 180_000)

    assert not engine.quarantined
    assert len(b.entry_calls) == 1
    assert len(b.modify_entry_calls) == 1

    engine.sync(BAR_TS + 240_000)

    assert len(b.entry_calls) == 2
    fresh = b.entry_calls[1]
    assert (fresh.intent.limit, fresh.bar_ts_ms) == (49_500.0, BAR_TS + 240_000)
    assert engine.active_intents["L"].limit == 49_500.0


def __test_exit_modify_spent_coid_dispatches_replacement_fresh__():
    """A spent id from an exit-bracket modify re-dispatches the bracket fresh."""
    # Same recovery on the bracket path: the position must not be left
    # silently without its TP/SL protection when the recreate collides
    # with the ids the cancel just spent.
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    assert len(b.exit_calls) == 1

    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=61_000.0, stop=45_000.0,
    )
    b.raise_on_next_modify_exit = ClientOrderIdSpentError("orderLinkId spent")
    engine.sync(BAR_TS)

    assert len(b.modify_exit_calls) == 1
    assert len(b.exit_calls) == 2
    redispatched = b.exit_calls[1]
    assert redispatched.bar_ts_ms == BAR_TS
    assert redispatched.retry_seq == 1


def __test_removed_entry_dispatches_cancel__():
    """An entry removed from the position dict dispatches a cancel and clears tracking."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)

    del pos.entry_orders["L"]
    engine.sync(BAR_TS)

    assert len(b.cancel_calls) == 1
    assert b.cancel_calls[0].intent.pine_id == "L"
    assert b.cancel_calls[0].intent.from_entry is None
    assert "L" not in engine.active_intents


def __test_cancel_all_orders_dispatches_cancel_for_every_active_intent__():
    """``cancel_all()`` clears the position dicts and dispatches a cancel per tracked intent.

    ``Pine strategy.cancel_all()`` clears the position dicts; the engine
    must then dispatch one cancel per previously tracked intent. Regression
    for the broker-mode crash where ``cancel_all()`` touched a non-existent
    ``orderbook`` attribute and bailed before any cancel went out."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L1"] = _entry_order("L1", 1.0, limit=50_000.0)
    pos.entry_orders["L2"] = _entry_order("L2", 1.0, limit=49_000.0)
    pos.exit_orders[("TP", "L1")] = _exit_order(
        "L1", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)

    pos._cancel_all_orders()
    engine.sync(BAR_TS)

    cancelled_ids = {(c.intent.pine_id, c.intent.from_entry) for c in b.cancel_calls}
    assert cancelled_ids == {("L1", None), ("L2", None), ("TP", "L1")}
    assert engine.active_intents == {}
    assert engine.order_mapping == {}


# === Interceptor ===


def __test_interceptor_rejects_intent__():
    """A registered interceptor that rejects an intent blocks dispatch and tracking."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    def veto(_intent) -> InterceptorResult:
        return InterceptorResult(intent=_intent, rejected=True, reject_reason="no")

    engine.register_interceptor(veto)
    engine.sync(BAR_TS)

    assert b.entry_calls == []
    assert engine.active_intents == {}


def __test_interceptor_modifies_qty__():
    """A registered interceptor that halves the qty changes the dispatched intent's quantity."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    def half(_intent):
        return InterceptorResult(intent=_intent, modified_qty=_intent.qty * 0.5)

    engine.register_interceptor(half)
    engine.sync(BAR_TS)

    assert b.entry_calls[0].intent.qty == 0.5


# === Reconciliation ===


# === run_event_stream (async bridge) ===


def __test_run_event_stream_queues_all_events__():
    """``run_event_stream`` queues every watched event so the next sync drains them end-to-end."""
    b = MockBroker()
    b.streamed_events = [
        _fill_event("buy", qty=1.0, price=50_000.0,
                    pine_id="L", leg=LegType.ENTRY, xchg_id="x1"),
        _fill_event("sell", qty=1.0, price=50_500.0,
                    pine_id="L", leg=LegType.CLOSE, xchg_id="x2"),
    ]
    engine, pos = _mk_engine(b)

    asyncio.run(engine.run_event_stream())

    # Drain via the public path (sync) — verifies integration with record_fill.
    pos.avg_price = 50_000.0  # make equity finite for Trade bookkeeping
    engine.sync(BAR_TS)

    assert len(pos.closed_trades) == 1
    assert pos.open_trades == []
    assert pos.size == 0.0


def __test_run_event_stream_handles_not_implemented__(monkeypatch):
    """``run_event_stream`` returns cleanly when ``watch_orders`` raises NotImplementedError."""
    b = MockBroker()
    b.watch_orders_impl = "not_implemented"
    calls = 0
    watch_orders = b.watch_orders

    def _counting():
        nonlocal calls
        calls += 1
        if calls > 1:
            # A stream reopened after NotImplementedError would loop forever:
            # end it so the test fails instead of hanging.
            raise asyncio.CancelledError
        return watch_orders()

    async def _no_sleep(_delay):
        pass

    monkeypatch.setattr(se.asyncio, "sleep", _no_sleep)
    b.watch_orders = _counting  # type: ignore[method-assign]
    engine, _ = _mk_engine(b)

    assert asyncio.run(engine.run_event_stream()) is None
    assert calls == 1
    assert engine._event_queue.empty()


def __test_run_event_stream_handles_async_gen_not_implemented__(monkeypatch):
    """NotImplementedError from the async-gen body is handled like one raised from the outer call.

    A plugin's ``watch_orders`` may raise NotImplementedError from the
    generator body rather than from the outer call — the engine must treat
    both the same way."""
    b = MockBroker()
    calls = 0

    def _raise_in_body():
        nonlocal calls
        calls += 1
        if calls > 1:
            # A stream reopened after NotImplementedError would loop forever:
            # end it so the test fails instead of hanging.
            raise asyncio.CancelledError

        async def _gen():
            raise NotImplementedError
            # The dead yield only makes _gen an async generator
            # noinspection PyUnreachableCode
            yield  # pragma: no cover — unreachable

        return _gen()

    async def _no_sleep(_delay):
        pass

    monkeypatch.setattr(se.asyncio, "sleep", _no_sleep)
    b.watch_orders = _raise_in_body  # type: ignore[method-assign]
    engine, _ = _mk_engine(b)

    assert asyncio.run(engine.run_event_stream()) is None
    assert calls == 1
    assert engine._event_queue.empty()


def __test_run_event_stream_reopens_after_an_unexpected_error__(monkeypatch, caplog):
    """A ``watch_orders`` that dies with an unexpected error is reopened, not abandoned.

    The stream is the bot's only PUSH channel for fills; abandoning it after
    one transport-layer surprise left a live bot dispatching orders for hours
    without ever seeing their fills. The reopen is paced by
    ``EVENT_STREAM_RESTART_BACKOFF_S``. A plugin's manual-intervention report
    blocks new entries and is reopened the same way; only cancellation ends
    the task."""

    b = MockBroker()
    fill = _fill_event("buy", qty=1.0, price=50_000.0,
                       pine_id="L", leg=LegType.ENTRY, xchg_id="x1")
    calls = 0

    def _flaky():
        nonlocal calls
        calls += 1
        attempt = calls

        async def _gen():
            if attempt < 3:
                raise RuntimeError(f"transport surprise {attempt}")
            yield fill

        return _gen()

    slept: list[float] = []

    async def _sleep(delay):
        slept.append(delay)

    monkeypatch.setattr(se.asyncio, "sleep", _sleep)
    b.watch_orders = _flaky  # type: ignore[method-assign]
    engine, _ = _mk_engine(b)

    with caplog.at_level(logging.ERROR, logger=se._log.name):
        asyncio.run(engine.run_event_stream())

    assert calls == 3
    assert slept == list(se.EVENT_STREAM_RESTART_BACKOFF_S[:2])
    assert engine._event_queue.get_nowait() is fill
    assert sum("reopening in" in r.getMessage() for r in caplog.records) == 2

    # A plugin's manual-intervention report from the stream blocks new
    # entries and the stream is reopened like after any other error.
    reports = 0

    def _reporting():
        nonlocal reports
        reports += 1
        attempt = reports

        async def _gen():
            if attempt == 1:
                raise BrokerManualInterventionError("venue says stop")
            yield fill

        return _gen()

    slept.clear()
    b.watch_orders = _reporting  # type: ignore[method-assign]
    engine, _ = _mk_engine(b)
    asyncio.run(engine.run_event_stream())

    assert reports == 2, "the stream was not reopened after the plugin's report"
    assert slept == [se.EVENT_STREAM_RESTART_BACKOFF_S[0]]
    assert engine._event_queue.get_nowait() is fill
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert not engine.venue_writes_blocked
    assert any(cause is not None and cause.startswith('intervention:')
               for cause in engine._entry_block_causes)  # type: ignore[attr-defined]


def __test_stop_event_stream_waits_for_the_stream_to_fully_unwind__():
    """``stop_event_stream`` returns only after ``watch_orders`` unwound.

    The runner's teardown closes the broker store and the plugin's HTTP
    client right after stopping the stream — if the stop returned while a
    reconcile pass inside ``watch_orders`` was still executing on the
    broker loop, that pass would hit a closed store / closed socket
    (measured: bybit-spot cycle 108). The generator here blocks in a
    worker thread like a REST read under ``asyncio.to_thread`` and does
    non-instant cleanup in its ``finally``; the join must cover both.
    """
    b = MockBroker()
    in_pass = threading.Event()
    release = threading.Event()
    unwound = threading.Event()

    def _blocking_stream():
        async def _gen():
            try:
                in_pass.set()
                await asyncio.to_thread(release.wait, 5.0)
                yield  # pragma: no cover — cancelled before the first yield
            finally:
                # Cleanup that suspends across loop iterations: a stop that
                # cancels without awaiting the task resolves its own future
                # first, and the join returns before this completes.
                await asyncio.sleep(0.05)
                unwound.set()

        return _gen()

    b.watch_orders = _blocking_stream  # type: ignore[method-assign]
    engine, _pos = _mk_engine(b)

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        asyncio.run_coroutine_threadsafe(engine.run_event_stream(), loop)
        assert in_pass.wait(5.0)
        # The stop owns both the cancel and the join — a prior cancel
        # request on the concurrent future (the runner also issues one)
        # would schedule the unwinding ahead of the stop on the loop and
        # mask a stop that forgot to await the task.
        join = asyncio.run_coroutine_threadsafe(engine.stop_event_stream(), loop)
        join.result(timeout=5.0)
        assert unwound.is_set()
        assert engine._event_stream_task is None
    finally:
        release.set()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()


# === Reconciliation ===


# === Idempotency: client_order_id allocation + unknown-disposition recovery ===


def __test_dispatch_passes_deterministic_client_order_id__():
    """Plugins receive a canonical ``client_order_id`` via the envelope."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)

    env = b.entry_calls[0]
    coid = env.client_order_id('e')
    # Deterministic prefix built from RUN_TAG + hash(pine_id="L") + BAR_TS.
    assert coid.startswith(RUN_TAG + "-")
    assert coid.endswith("-e0")
    assert len(coid) <= 30


def __test_retry_within_same_bar_reuses_client_order_id__():
    """A second dispatch attempt in the same bar yields the same CO-ID so the exchange can dedup it.

    A second dispatch attempt in the same bar yields the same CO-ID so the
    exchange can dedup the duplicate."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

    engine.sync(BAR_TS)
    coid_first = b.entry_calls[0].client_order_id('e')

    # Simulate a second engine building the same envelope for the same logical
    # intent on the same bar — same inputs must produce the same CO-ID.
    engine2, pos2 = _mk_engine(MockBroker())
    pos2.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine2.sync(BAR_TS)
    coid_second = engine2._envelopes["L"].client_order_id('e')  # type: ignore[attr-defined]

    assert coid_first == coid_second


def __test_general_cancel_false_parks_defers_reemit_no_double_open__():
    """An un-landed cancel parks its key and defers a same-key re-emit: no double open.

    General-path (non-short-gate) regression for the un-landed cancel: a working entry the
    script dropped is cancelled through the default diff path, but ``execute_cancel``
    returns ``False`` — the order is still live. Pre-fix the bool was discarded and the
    strict path tore the mapping / envelope down anyway, so a same-key re-emit dispatched a
    SECOND working order next to the still-resting one (2x exposure), and the retired
    partial-bracket state would have left an eventual fill unprotected. Now the tracking
    state survives, the key parks, the diff defers the re-emit, and the retry re-drives the
    cancel until it lands. Runs on a short-capable venue to prove the mechanism is
    venue-independent.
    """
    b = MockBroker()  # short_selling NATIVE — short gate inactive
    engine, pos = _mk_engine(b)
    pos.entry_orders["E"] = _order_order("E", 3.0, limit=100.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1
    assert "E" in engine.order_mapping

    # Script drops the entry; the broker reports the cancel did not land.
    pos.entry_orders.pop("E")
    b.false_on_next_cancel = True
    engine.sync(BAR_TS + 60_000)
    assert not engine.quarantined
    assert "E" in engine._forced_cancel_pending
    assert len(b.cancel_calls) == 1
    # The strict path kept the tracking state — the order is still live and
    # its fills must keep routing.
    assert "E" in engine.order_mapping

    # Script re-emits the same entry while the cancel is still un-landed:
    # the diff must defer (no second working order next to the resting one)
    # and the per-sync retry re-drives the cancel exactly once.
    pos.entry_orders["E"] = _order_order("E", 3.0, limit=100.0)
    b.false_on_next_cancel = True
    engine.sync(BAR_TS + 120_000)
    assert not engine.quarantined
    assert len(b.cancel_calls) == 2                   # retry, still False
    assert len(b.entry_calls) == 1                    # NO double-open
    assert "E" in engine._forced_cancel_pending
    assert "E" not in engine.active_intents           # deferred, not adopted

    # The cancel finally lands: the key is released, the teardown runs, and
    # the still-wanted entry re-dispatches fresh on the same sync's diff.
    engine.sync(BAR_TS + 180_000)
    assert not engine.quarantined
    assert "E" not in engine._forced_cancel_pending
    assert len(b.cancel_calls) == 3                   # landed
    assert len(b.entry_calls) == 2                    # re-dispatched after


def __test_modify_cancel_reexecute_deferred_while_cancel_unlanded__(caplog):
    """A cancel + re-execute modify waits for the old order's cancel to land.

    Mismatched-kind modify (cancel + re-execute): when the cancel of the old working order
    does not land (``execute_cancel`` returns ``False``), the replacement must NOT be
    dispatched in the same sync — the old order is still live and a fresh dispatch would
    double-live the key. The modify defers (old intent stays active for the next re-diff)
    until the parked cancel lands; a repeat attempt while parked defers WITHOUT another
    broker cancel round-trip (the per-sync retry owns the cancel).
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["E"] = _order_order("E", 3.0, limit=100.0)
    engine.sync(BAR_TS)
    old = engine.active_intents["E"]
    new = CloseIntent(pine_id="E", symbol=SYMBOL, side='sell', qty=3.0)

    b.false_on_next_cancel = True
    with caplog.at_level(logging.WARNING):
        with pytest.raises(_PartialBracketModifyDeferred):
            engine._dispatch_modify(old, new)
        assert "E" in engine._forced_cancel_pending
        assert b.close_calls == []            # replacement NOT dispatched
        assert len(b.cancel_calls) == 1

        with pytest.raises(_PartialBracketModifyDeferred):
            engine._dispatch_modify(old, new)
        assert len(b.cancel_calls) == 1       # no duplicate cancel round-trip
        assert b.close_calls == []
    # A deferral is retried, not failed: it must not surface as an ERROR
    # (measured: bybit-spot cycle 282 logged ten "modify failed" errors for
    # a deferral that resolved on its own once the venue recovered).
    assert not [rec for rec in caplog.records if rec.levelno >= logging.ERROR]
