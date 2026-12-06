"""
Persisted quarantine latch across a restart

An external-intervention latch survives a restart while an entry-block
latch ends with it; the operator's resume request is stamped, applied
once, and never resumes an intervention it did not name.
"""
import asyncio
import inspect
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer import Exit

from pynecore import lib
from pynecore.core.broker import disappearance as disappearance_module
from pynecore.core.broker.disappearance import (
    MISSING_ACCEPTED_BY_RESUME_EXTRA,
    MISSING_PENDING_EXTRA,
    RESUME_FIRST_ABSENCE_WINDOW_S,
)
from pynecore.core.broker.protection_guard import (
    PROTECTION_LEVELS_EXTRA,
    ProtectionLevelGuard,
    ProtectionLevels,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker import sync_engine as sync_engine_module
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.cli.app import app_state
from pynecore.cli.commands.broker import resume as cli_resume
from pynecore.core.broker.models import (
    QuarantineKind,
    ExchangeOrder,
    OrderEvent,
    OrderStatus,
    OrderType,
)
from pynecore.lib.strategy import Order, _order_type_entry

from ..t40_restart_recovery._store_engine_harness import (
    BAR_TS,
    _mk_engine,
    _MockBroker,
    _open_ctx,
    PLUGIN,
    SYMBOL,
)


@pytest.fixture(autouse=True)
def _stub_script():
    prev = lib._script
    lib._script = SimpleNamespace(initial_capital=1_000_000.0)
    try:
        yield
    finally:
        lib._script = prev


def _latch_external(engine: OrderSyncEngine) -> str:
    engine.record_quarantine("operator moved the stop", kind=QuarantineKind.EXTERNAL_INTERVENTION)
    assert engine.quarantine_id is not None
    return engine.quarantine_id


def __test_an_external_quarantine_survives_a_restart__(tmp_path: Path) -> None:
    """A restart (systemd, crash, deploy, node move) is never a resume."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        first = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), first)
        quarantine_id = _latch_external(engine)
        first.close()

        restarted = _open_ctx(store)
        broker = _MockBroker()
        engine, position = _mk_engine(broker, restarted)

        assert engine.venue_writes_blocked
        assert engine.quarantine_id == quarantine_id
        position.entry_orders["L"] = Order(
            "L", 1.0, order_type=_order_type_entry, limit=50_000.0,
        )
        engine.sync(BAR_TS)
        assert broker.entry_calls == []


def __test_an_entry_block_quarantine_ends_at_restart__(tmp_path: Path) -> None:
    """Venue-trouble quarantines keep their restart semantics; only interventions persist."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        first = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), first)
        engine.record_quarantine("close_rejected_repeatedly", cause="close_rejected:L")
        quarantine_id = engine.quarantine_id
        assert quarantine_id is not None
        first.close()

        restarted = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), restarted)

        assert not engine.quarantined
        row = restarted.get_quarantine(quarantine_id)
        assert row is not None and row.end_reason == 'restart'


def __test_a_resume_requested_while_the_bot_was_down_starts_it_normally__(
        tmp_path: Path,
) -> None:
    """A resume requested while the bot was down starts it unquarantined.

    The latch row stays open until the first sync completes the resume.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        first = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), first)
        quarantine_id = _latch_external(engine)
        first.close()

        assert store.request_quarantine_resume(first.run_id, quarantine_id) is not None

        restarted = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), restarted)
        assert not engine.quarantined
        row = restarted.get_quarantine(quarantine_id)
        assert row is not None and row.ended_ts_ms is None, "open until the resume completed"
        engine.sync(BAR_TS)
        row = restarted.get_quarantine(quarantine_id)
        assert row is not None and row.end_reason == 'operator_resume'


def __test_a_resume_is_applied_again_when_its_process_stopped_before_the_first_sync__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed connect or a crash right after the resume must not lose it."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        first = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), first)
        quarantine_id = _latch_external(engine)
        first.close()
        store.request_quarantine_resume(first.run_id, quarantine_id)

        died = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), died)
        assert engine.resumed_from_quarantine
        died.close()

        caplog.clear()
        again = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), again)
        assert engine.resumed_from_quarantine
        assert engine.operator_resume_ts_ms is not None
        assert any("sync engine quarantine resumed (again:" in r.getMessage()
                   for r in caplog.records)
        engine.sync(BAR_TS)
        row = again.get_quarantine(quarantine_id)
        assert row is not None and row.end_reason == 'operator_resume'
        again.close()

        plain = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), plain)
        assert not engine.resumed_from_quarantine, "a completed resume is never applied again"
        plain.close()


def __test_a_new_intervention_completes_a_pending_resume__(tmp_path: Path) -> None:
    """A new intervention completes the pending resume and latches anew.

    The next restart keeps the newer latch and applies no resume.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        first = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), first)
        quarantine_id = _latch_external(engine)
        first.close()
        store.request_quarantine_resume(first.run_id, quarantine_id)

        resumed = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), resumed)
        engine.record_quarantine("operator cancelled the stop",
                                 kind=QuarantineKind.EXTERNAL_INTERVENTION)
        row = resumed.get_quarantine(quarantine_id)
        assert row is not None and row.end_reason == 'operator_resume'
        newer = engine.quarantine_id
        resumed.close()

        restarted = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), restarted)
        assert engine.venue_writes_blocked and engine.quarantine_id == newer
        assert not engine.resumed_from_quarantine
        restarted.close()


def __test_a_resume_request_must_name_the_open_latch_of_that_run__(tmp_path: Path) -> None:
    """A resume request matches only the open latch id of the same run."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), ctx)
        quarantine_id = _latch_external(engine)

        assert store.request_quarantine_resume(ctx.run_id, "deadbeef") is None
        assert store.request_quarantine_resume("other-run", quarantine_id) is None
        assert [row.quarantine_id for row in store.open_quarantines()] == [quarantine_id]
        row = store.request_quarantine_resume(ctx.run_id, quarantine_id)
        assert row is not None and row.resume_requested_ts_ms is not None


def __test_the_resume_watch_stops_the_run_and_the_restarted_process_ends_the_latch__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """A running bot picks the resume up by itself and stops through the stop-signal path.

    The stopping process keeps the latch: the restarted one ends it and voids
    the protection baselines, so nothing the stopping process still writes can
    undo the resume.
    """
    signals: list[int] = []
    monkeypatch.setattr(sync_engine_module._thread, 'interrupt_main', signals.append)  # noqa
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        ctx.upsert_order("leg-1", symbol=SYMBOL, side="sell", qty=1.0,
                         state="confirmed", extras={})
        old_guard = ProtectionLevelGuard(lambda *_a: None, store_ctx=ctx)
        old_guard.expect("p1", ProtectionLevels(stop=95.0), row_coid="leg-1")
        old_guard.settle("p1", ProtectionLevels(stop=95.0))
        engine, _pos = _mk_engine(_MockBroker(), ctx)
        quarantine_id = _latch_external(engine)
        store.request_quarantine_resume(ctx.run_id, quarantine_id)

        asyncio.run(asyncio.wait_for(engine.run_quarantine_resume_watch(interval_s=0.0), 5.0))

        assert engine.quarantine_resume_restart
        assert signals == [signal.SIGTERM]
        assert engine.venue_writes_blocked, "the stopping process never writes again"
        row = ctx.get_quarantine(quarantine_id)
        assert row is not None and row.ended_ts_ms is None
        assert row.resume_requested_ts_ms is not None
        # The stopping process's guard still persists its own levels...
        old_guard.expect("p1", ProtectionLevels(stop=96.0))
        old_guard.settle("p1", ProtectionLevels(stop=96.0))
        ctx.close()

        restarted = _open_ctx(store)
        caplog.clear()
        engine, _pos = _mk_engine(_MockBroker(), restarted)
        assert not engine.quarantined
        assert engine.resumed_from_quarantine
        row = restarted.get_quarantine(quarantine_id)
        assert row is not None and row.ended_ts_ms is None, "open until the resume completed"
        leg = restarted.get_order("leg-1")
        assert leg is not None
        saved = (leg.extras or {})[PROTECTION_LEVELS_EXTRA]
        assert saved['rebaseline'] is True and saved['writes'] == []
        resumed = [r.getMessage() for r in caplog.records
                   if "sync engine quarantine resumed:" in r.getMessage()]
        assert len(resumed) == 1
        assert f"kind=external_intervention quarantine_id={quarantine_id}" in resumed[0]


def __test_the_resume_watch_persists_a_latch_whose_store_write_failed__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resume watch persists a latch whose first store write failed."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), ctx)
        original = ctx.record_quarantine

        def _failing(*_args, **_kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(ctx, 'record_quarantine', _failing)
        quarantine_id = _latch_external(engine)
        assert ctx.get_quarantine(quarantine_id) is None
        monkeypatch.setattr(ctx, 'record_quarantine', original)

        async def _watch_until_persisted() -> None:
            task = asyncio.create_task(engine.run_quarantine_resume_watch(interval_s=0.0))
            for _ in range(100):
                await asyncio.sleep(0)
                if ctx.get_quarantine(quarantine_id) is not None:
                    break
            task.cancel()

        asyncio.run(_watch_until_persisted())
        row = ctx.get_quarantine(quarantine_id)
        assert row is not None and row.kind == QuarantineKind.EXTERNAL_INTERVENTION


def __test_the_resume_command_stamps_the_request_and_lists_open_latches_on_a_miss__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The resume command stamps the request and lists the open latches on a miss."""
    monkeypatch.setattr(app_state, '_workdir', tmp_path)
    store_path = tmp_path / "output" / "logs" / "broker.sqlite"
    with BrokerStore(store_path, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), ctx)
        quarantine_id = _latch_external(engine)

        with pytest.raises(Exit):
            cli_resume(ctx.run_id, "deadbeef")
        assert quarantine_id in capsys.readouterr().err

        cli_resume(ctx.run_id, quarantine_id)
        row = ctx.get_quarantine(quarantine_id)
        assert row is not None and row.resume_requested_ts_ms is not None


def __test_the_resume_command_takes_no_statement_about_the_bots_own_trouble__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resume names the run and the quarantine only; the store keeps no operator decisions.

    The bot settles a held close and a held entry from the venue itself, so
    the command has no option that states an outcome, and the schema has no
    table for one.
    """
    monkeypatch.setattr(app_state, '_workdir', tmp_path)
    assert list(inspect.signature(cli_resume).parameters) == ['run_id', 'quarantine_id']
    store_path = tmp_path / "output" / "logs" / "broker.sqlite"
    with BrokerStore(store_path, plugin_name=PLUGIN) as store:
        tables = {row[0] for row in store._conn.execute(  # noqa: SLF001
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert 'operator_close_decisions' not in tables


@pytest.mark.parametrize(
    "case", ["first-absence", "stamped-before-the-resume", "past-the-window", "plain-restart",
             "seen-after-the-resume"])
def __test_a_cancel_the_operator_resume_accepted_is_no_new_intervention__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture, case: str,
) -> None:
    """A venue ``cancelled`` event for an order cancelled before the resume does not quarantine.

    The bot was down while quarantined; the operator deleted its resting
    order, resumed and started it. A plugin that replays the venue's history
    after the restart (Capital.com's activity catch-up) reports the deletion
    as a plain ``cancelled`` event of a mapped order. The resume accepted it,
    exactly as the disappearance tracker accepts the same row; a cancel the
    resume did not accept is judged as usual, and so is the cancel of an order
    the restarted engine's first open-orders read still listed after the resume.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        first = _open_ctx(store)
        broker = _MockBroker()
        engine, pos = _mk_engine(broker, first)
        pos.entry_orders["L"] = Order("L", 1.0, order_type=_order_type_entry, limit=50_000.0)
        engine.sync(BAR_TS)
        intent = engine.active_intents["L"]
        coid = broker.entry_calls[0].client_order_id('e')
        first.upsert_order(
            coid, symbol=SYMBOL, side="buy", qty=1.0, state="confirmed",
            pine_entry_id="L", exchange_order_id="xchg-1",
            extras=({MISSING_PENDING_EXTRA: time.time() - 60.0}
                    if case == "stamped-before-the-resume" else {}),
        )
        quarantine_id = _latch_external(engine)
        first.close()
        if case != "plain-restart":
            store.request_quarantine_resume(first.run_id, quarantine_id)

        restarted = _open_ctx(store)
        restarted_broker = _MockBroker()
        engine, _pos = _mk_engine(restarted_broker, restarted)
        row = restarted.get_order(coid)
        assert row is not None
        if case == "seen-after-the-resume":
            restarted_broker.open_orders = [ExchangeOrder(
                id="xchg-1", symbol=SYMBOL, side="buy", order_type=OrderType.LIMIT,
                qty=1.0, filled_qty=0.0, remaining_qty=1.0, price=50_000.0,
                stop_price=None, average_fill_price=None, status=OrderStatus.OPEN,
                timestamp=time.time(), fee=0.0, fee_currency="", client_order_id=coid,
            )]
            engine._scan_live_entry_anchors_for_restart()  # noqa: SLF001
            row = restarted.get_order(coid)
            assert row is not None and MISSING_ACCEPTED_BY_RESUME_EXTRA not in (row.extras or {})
        if case == "past-the-window":
            resumed_at_key = disappearance_module._MISSING_RESUMED_AT_EXTRA  # noqa: SLF001
            extras = dict(row.extras or {})
            extras[resumed_at_key] -= RESUME_FIRST_ABSENCE_WINDOW_S + 1.0
            restarted.upsert_order(coid, extras=extras)
        engine._order_mapping["L"] = ["xchg-1"]  # noqa: SLF001 -- the restored resting entry
        engine._active_intents["L"] = intent  # noqa: SLF001
        caplog.clear()
        engine._route_event(OrderEvent(  # noqa: SLF001
            order=ExchangeOrder(
                id="xchg-1", symbol=SYMBOL, side="buy", order_type=OrderType.LIMIT,
                qty=1.0, filled_qty=0.0, remaining_qty=1.0, price=50_000.0,
                stop_price=None, average_fill_price=None, status=OrderStatus.CANCELLED,
                timestamp=time.time(), fee=0.0, fee_currency="", client_order_id=coid,
            ),
            event_type='cancelled', fill_price=None, fill_qty=None,
            timestamp=time.time(), pine_id="L",
        ))

        assert "L" not in engine.order_mapping
        accepted = [coid for _key, coid, _xid, _payload
                    in restarted.iter_events_by_kind_for_run_id('cancel_accepted_by_resume')]
        if case in ("first-absence", "stamped-before-the-resume"):
            assert not engine.quarantined
            assert engine.resumed_from_quarantine
            assert accepted == [coid]
            assert any(r.levelname == "WARNING" and "the resume accepted it" in r.getMessage()
                       for r in caplog.records)
            latch = restarted.get_quarantine(quarantine_id)
            assert latch is not None and latch.ended_ts_ms is None, "the resume is still pending"
            row = restarted.get_order(coid)
            assert row is not None and MISSING_ACCEPTED_BY_RESUME_EXTRA in (row.extras or {}), (
                "the tracker accepts the same absence")
        else:
            assert engine.venue_writes_blocked
            assert accepted == []
            if case in ("past-the-window", "seen-after-the-resume"):
                assert engine.quarantine_id != quarantine_id, "a new intervention"
        restarted.close()


@pytest.mark.parametrize("when", ["before-the-watch", "while-stopping", "write-failed"])
def __test_an_entry_block_resume_never_resumes_the_intervention_it_escalated_to__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
        when: str,
) -> None:
    """The operator lifted an entry block; the intervention after it is not lifted with it.

    The escalation keeps the latch id, so the store must drop the pending
    resume request when it rewrites the kind: before the resume watch saw the
    request, while the process stops for it, or once a failed escalation
    write lands at last (the watch never consumes a request while its own
    latch is not on disk). The restarted bot then holds the intervention.
    """
    signals: list[int] = []
    monkeypatch.setattr(sync_engine_module._thread, 'interrupt_main', signals.append)  # noqa
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), ctx)
        engine.record_quarantine("close_rejected_repeatedly", cause="close_rejected:L")
        quarantine_id = engine.quarantine_id
        assert quarantine_id is not None
        assert store.request_quarantine_resume(ctx.run_id, quarantine_id) is not None

        async def _watch(ticks: int) -> None:
            task = asyncio.create_task(engine.run_quarantine_resume_watch(interval_s=0.0))
            for _ in range(ticks):
                await asyncio.sleep(0)
                if task.done():
                    break
            task.cancel()

        def _escalate() -> None:
            engine.record_quarantine("operator moved the stop",
                                     kind=QuarantineKind.EXTERNAL_INTERVENTION)

        if when == "while-stopping":
            asyncio.run(_watch(10))
            assert engine.quarantine_resume_restart
            _escalate()
        elif when == "write-failed":
            original = ctx.record_quarantine

            def _failing(*_args, **_kwargs):
                raise OSError("disk full")

            monkeypatch.setattr(ctx, 'record_quarantine', _failing)
            _escalate()
            asyncio.run(_watch(10))
            assert not engine.quarantine_resume_restart, "its own latch is not on disk yet"
            monkeypatch.setattr(ctx, 'record_quarantine', original)
            asyncio.run(_watch(10))
            assert not engine.quarantine_resume_restart
        else:
            _escalate()
            asyncio.run(_watch(10))
            assert not engine.quarantine_resume_restart
        row = ctx.get_quarantine(quarantine_id)
        assert row is not None and row.kind == QuarantineKind.EXTERNAL_INTERVENTION
        assert row.resume_requested_ts_ms is None
        ctx.close()

        caplog.clear()
        restarted = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), restarted)
        assert engine.venue_writes_blocked and engine.quarantine_id == quarantine_id
        assert not engine.resumed_from_quarantine
        assert any(r.levelname == "ERROR" and "(restored at startup" in r.getMessage()
                   and "kind=external_intervention" in r.getMessage()
                   for r in caplog.records)
        restarted.close()


def __test_a_late_entry_block_write_never_downgrades_a_persisted_escalation__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An entry-block store write that finishes after the escalation persisted is a no-op.

    The latch is persisted outside the latch lock, so the main thread's
    ``ENTRY_BLOCK`` write can still be in flight while the broker thread
    escalates to ``EXTERNAL_INTERVENTION`` and persists it. A restart ends an
    entry-block row by itself, so a downgrade would let the bot trade again
    without an operator resume.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), ctx)
        original = ctx.record_quarantine
        escalated: list[bool] = []

        def _escalate_while_in_flight(*args, **kwargs):
            if not escalated:
                escalated.append(True)
                engine.record_quarantine(
                    "operator moved the stop", kind=QuarantineKind.EXTERNAL_INTERVENTION,
                )
            original(*args, **kwargs)

        monkeypatch.setattr(ctx, 'record_quarantine', _escalate_while_in_flight)
        engine.record_quarantine("close_rejected_repeatedly", cause="close_rejected:L")
        quarantine_id = engine.quarantine_id
        assert quarantine_id is not None

        row = ctx.get_quarantine(quarantine_id)
        assert row is not None
        assert row.kind == QuarantineKind.EXTERNAL_INTERVENTION
        assert row.reason == "operator moved the stop"
        ctx.close()

        restarted = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), restarted)
        assert engine.venue_writes_blocked
        assert engine.quarantine_id == quarantine_id


def __test_a_late_write_of_an_older_latch_does_not_mark_the_escalation_persisted__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The escalation's own failed write stays pending even when an older write lands."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, _pos = _mk_engine(_MockBroker(), ctx)
        original = ctx.record_quarantine
        calls: list[str] = []

        def _escalation_write_fails(*args, **kwargs):
            calls.append(kwargs['kind'])
            if len(calls) == 1:
                engine.record_quarantine(
                    "operator moved the stop", kind=QuarantineKind.EXTERNAL_INTERVENTION,
                )
            if kwargs['kind'] == QuarantineKind.EXTERNAL_INTERVENTION:
                raise OSError("disk full")
            original(*args, **kwargs)

        monkeypatch.setattr(ctx, 'record_quarantine', _escalation_write_fails)
        engine.record_quarantine("close_rejected_repeatedly", cause="close_rejected:L")

        assert calls == [QuarantineKind.ENTRY_BLOCK, QuarantineKind.EXTERNAL_INTERVENTION]
        assert not engine._quarantine_persisted, (  # noqa
            "the resume watch must still re-assert the escalation"
        )
