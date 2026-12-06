"""
Store and sync engine: a landed send the stream will not report

A send that landed at the venue without a stream report is booked from
the venue's own records, blocks new entries while it is unresolved, and
survives a restart.
"""
import logging
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pynecore import lib
from pynecore.core.broker.exceptions import OrderDispositionUnknownError
from pynecore.core.broker.parked_dispatch import inherited_dispatch_in_flight
from pynecore.core.broker.storage import EXECUTION_HOLD_REQUEST_EVENT_KIND, BrokerStore, RunContext
from pynecore.core.broker import sync_engine as sync_engine_module
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.models import (
    QuarantineKind,
    CapabilityLevel,
    DispatchEnvelope,
    ExchangeOrder,
    ExchangePosition,
    LegType,
    OrderEvent,
    OrderExecution,
    OrderStatus,
    OrderType,
)
from pynecore.core.plugin.broker import BrokerPlugin
from pynecore.core.broker.store_helpers import (
    ENTRY_KIND_POSITION,
    ENTRY_KIND_WORKING,
    STATE_CONFIRMED,
    STATE_DISPOSITION_UNKNOWN,
    create_entry_order_row,
)
from pynecore.lib.strategy import Order, _order_type_entry

from .._store_engine_harness import (
    BAR_TS,
    _crashed_send,
    _engine_after_restart,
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


# === A landed send whose execution the stream will not report ===============

_DEAL = "deal-1"


def _landed_order(filled_qty: float = 1.0) -> ExchangeOrder:
    """The venue's record of the landed entry: executed, its deal closed since."""
    return ExchangeOrder(
        id=_DEAL, symbol=SYMBOL, side="buy", order_type=OrderType.MARKET, qty=1.0,
        filled_qty=filled_qty, remaining_qty=round(1.0 - filled_qty, 12), price=None,
        stop_price=None, average_fill_price=100.0 if filled_qty > 0.0 else None,
        status=OrderStatus.FILLED if filled_qty > 0.0 else OrderStatus.CANCELLED,
        timestamp=BAR_TS / 1000.0, fee=0.1, fee_currency="USDT",
    )


def _venue_reads(broker: _MockBroker, answers: list[OrderExecution | None]) -> list[tuple]:
    """Answer ``fetch_order_execution`` from ``answers`` (the last one repeats)."""
    asked: list[tuple] = []

    async def fetch_order_execution(order_id, client_order_id):
        asked.append((order_id, client_order_id))
        return answers.pop(0) if len(answers) > 1 else answers[0]

    broker.fetch_order_execution = fetch_order_execution  # type: ignore[attr-defined]
    return asked


def _request_hold(ctx: RunContext, coid: str) -> bool:
    plugin = SimpleNamespace(store_ctx=ctx)
    return BrokerPlugin.request_execution_hold(plugin, coid, _DEAL)  # type: ignore[arg-type]


def _long(size: float) -> ExchangePosition:
    return ExchangePosition(symbol=SYMBOL, side="long", size=size, entry_price=100.0,
                            unrealized_pnl=0.0, liquidation_price=None, leverage=1.0,
                            margin_mode="isolated")


def _read_and_book(engine: OrderSyncEngine) -> None:
    """One reconcile reads the venue and queues its record; the next books it and ends the block."""
    engine.reconcile()
    engine.apply_async_events()
    engine.reconcile()


def _taken_over_working_order(store: BrokerStore) -> str:
    """An earlier process placed limit entry ``L``, the venue took it, and the process stopped.

    The row is ``confirmed`` with its venue order id: the order rested on the
    venue, and it executed (and its position closed) while no process ran.

    :return: The row's client order id.
    """
    ctx = _open_ctx(store)
    coid = DispatchEnvelope(
        intent=SimpleNamespace(pine_id="L"),  # type: ignore[arg-type]
        run_tag=ctx.run_tag, bar_ts_ms=BAR_TS, retry_seq=0,
    ).client_order_id('e')
    ctx.record_envelope("L", BAR_TS, 0)
    create_entry_order_row(ctx, coid=coid, symbol=SYMBOL, side="buy", qty=1.0,
                           intent_key="L", pine_entry_id="L",
                           kind=ENTRY_KIND_WORKING, order_type="limit")
    ctx.upsert_order(coid, state=STATE_CONFIRMED, exchange_order_id=_DEAL)
    ctx.close()
    return coid


def _restarted_engine(store: BrokerStore, *, intent: bool, row: str = 'parked'):
    """The run restarted over entry ``L``'s unsettled row.

    :param row: ``'crash_before_answer'`` / ``'parked'``: an inherited send;
        ``'taken_over_working'``: a confirmed working order.
    """
    if row == 'taken_over_working':
        coid = _taken_over_working_order(store)
    else:
        coid = _crashed_send(store, park=row == 'parked')
    ctx = _open_ctx(store)
    engine, broker = _engine_after_restart(ctx, CapabilityLevel.SOFTWARE)
    if row == 'taken_over_working':
        engine._position.entry_orders["L"] = Order(  # noqa: SLF001
            "L", 1.0, order_type=_order_type_entry, limit=99.0)
    if not intent:
        engine._position.entry_orders.clear()  # noqa: SLF001
    return coid, ctx, engine, broker


_ROWS = ['crash_before_answer', 'parked', 'taken_over_working']


def _sync_before_the_request(engine: OrderSyncEngine, row: str) -> None:
    """An inherited send holds its entry through a first sync; the request comes later.

    A taken-over working order is handed over by the plugin's startup recovery,
    before the engine's first sync, so nothing syncs ahead of the request.
    """
    if row != 'taken_over_working':
        engine.sync(BAR_TS + 3_600_000)
        assert engine._broker.entry_calls == []  # noqa: SLF001


@pytest.mark.parametrize('intent', [True, False], ids=['intent_active', 'intent_gone'])
@pytest.mark.parametrize('row', _ROWS)
def __test_a_landed_send_the_stream_cannot_report_is_booked_from_the_venue__(
        tmp_path: Path, intent: bool, row: str,
) -> None:
    """The plugin proved the order reached the venue and ended there: the engine books it.

    Whether the row is an inherited send or a working order taken over before
    the restart, which executed into a position that closed while no process
    ran: the order is not sent again, a pending row gets the deal and leaves
    the pending states, new entries wait under ``fill_evidence:L`` while the
    bot reads the deal's execution from the venue, the execution is booked
    once with the venue's figures, and the block ends once the venue holds
    what the book holds. Whether the script still emits the entry does not
    matter. Before, an inherited row stayed pending for the whole run and the
    entry was held behind it for good, and a confirmed working row could not
    be handed over at all.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        coid, ctx, engine, broker = _restarted_engine(store, intent=intent, row=row)
        asked = _venue_reads(broker, [OrderExecution(order=_landed_order())])
        assert _request_hold(ctx, coid)
        if row != 'taken_over_working':
            engine.sync(BAR_TS + 3_600_000)
            assert broker.entry_calls == []
        engine.sync(BAR_TS + 7_200_000)

        stored = ctx.get_order(coid)
        assert stored is not None
        assert (stored.state, stored.exchange_order_id) == (STATE_CONFIRMED, _DEAL)
        assert inherited_dispatch_in_flight(ctx, "L") is None
        assert coid not in ctx.replay()[1]
        assert ctx.execution_hold_requests() == {}
        assert ctx.fill_evidence_holds() == {"L": (_DEAL,)}
        assert broker.entry_calls == []

        broker.position = _long(1.0)
        _read_and_book(engine)
        assert asked == [(_DEAL, None)]
        assert engine._position.fill_cursor([_DEAL]) == pytest.approx(1.0)  # noqa: SLF001
        assert engine._position.size == pytest.approx(1.0)  # noqa: SLF001
        assert not engine._entry_execution_unresolved("L")  # noqa: SLF001
        assert ctx.fill_evidence_holds() == {}
        assert "fill_evidence:L" not in engine._entry_block_causes  # noqa: SLF001

        engine.sync(BAR_TS + 10_800_000)
        assert broker.entry_calls == [], "the landed entry was sent a second time"
        ctx.close()


@pytest.mark.parametrize('row', ['parked', 'taken_over_working'])
def __test_a_landed_send_whose_deal_closed_since_ends_flat__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str,
) -> None:
    """The venue shows no position any more: the booked entry is closed out as external.

    The execution is booked from the venue's record; no close fill of it
    comes, so once the fill-report grace passed the position is closed out at
    its entry price (the trade is closed, not wiped, and audited), with no
    unattributed-change report, and the entry block ends with the book flat.
    Nothing is sent: neither the entry again nor a close of a position the
    venue does not hold.
    """
    wall = [time.time()]
    mono = [1000.0]
    monkeypatch.setattr(sync_engine_module.time, 'time', lambda: wall[0])
    monkeypatch.setattr(sync_engine_module.time, 'monotonic', lambda: mono[0])
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        coid, ctx, engine, broker = _restarted_engine(store, intent=True, row=row)
        events: list = []
        engine._broker_event_sink = events.append  # noqa: SLF001
        _sync_before_the_request(engine, row)
        _venue_reads(broker, [OrderExecution(order=_landed_order())])
        assert _request_hold(ctx, coid)
        engine.sync(BAR_TS + 7_200_000)

        booked = False
        for _ in range(8):
            engine.reconcile()
            engine.apply_async_events()
            booked = booked or engine._position.fill_cursor([_DEAL]) == pytest.approx(1.0)  # noqa: SLF001
            wall[0] += 60.0
            mono[0] += 60.0
        assert booked
        assert engine._position.size == 0.0  # noqa: SLF001
        assert not engine.quarantined
        _assert_closed_out_at_entry(engine, ctx, events)
        engine.sync(BAR_TS + 10_800_000)
        assert broker.entry_calls == []
        ctx.close()


def _assert_closed_out_at_entry(engine: OrderSyncEngine, ctx: RunContext, events: list) -> None:
    """The handed-over position was closed out at its entry price, audited, not reported."""
    (trade,) = engine._position.closed_trades  # noqa: SLF001
    assert trade.exit_price == pytest.approx(100.0)
    assert engine._position.netprofit == pytest.approx(-0.1)  # noqa: SLF001
    assert len(list(ctx.iter_events_by_kind_for_run_id('held_execution_close_adopted'))) == 1
    assert not any(type(event).__name__ == 'UnattributedPositionChangeEvent'
                   for event in events)


class _ClockedRun:
    """A running engine that dispatched entry ``L`` itself; its reply was lost.

    The plugin then proves the send landed on a deal that closed since and
    hands it over. Wall and monotonic clocks advance by hand.
    """

    def __init__(self, store: BrokerStore, monkeypatch: pytest.MonkeyPatch) -> None:
        self.wall = [time.time()]
        self.mono = [1000.0]
        monkeypatch.setattr(sync_engine_module.time, 'time', lambda: self.wall[0])
        monkeypatch.setattr(sync_engine_module.time, 'monotonic', lambda: self.mono[0])
        self.ctx = _open_ctx(store)
        self.broker = _MockBroker()
        ctx, broker = self.ctx, self.broker

        async def reply_lost(envelope):
            intent = envelope.intent
            coid = envelope.client_order_id('e')
            create_entry_order_row(ctx, coid=coid, symbol=SYMBOL, side="buy", qty=1.0,
                                   intent_key=intent.intent_key, pine_entry_id=intent.pine_id,
                                   kind=ENTRY_KIND_POSITION, order_type="market")
            ctx.set_order_state(coid, STATE_DISPOSITION_UNKNOWN)
            broker.entry_calls.append(envelope)
            raise OrderDispositionUnknownError("reply lost", client_order_id=coid)

        broker.execute_entry = reply_lost  # type: ignore[method-assign]
        self.engine, self.pos = _mk_engine(broker, ctx)
        self.events: list = []
        self.engine._broker_event_sink = self.events.append  # noqa: SLF001
        self.pos.entry_orders["L"] = Order("L", 1.0, order_type=_order_type_entry)
        self.engine.sync(BAR_TS)
        self.coid = broker.entry_calls[0].client_order_id('e')
        _venue_reads(broker, [OrderExecution(order=_landed_order())])
        assert _request_hold(ctx, self.coid)
        self.engine.sync(BAR_TS + 60_000)
        broker.position = None

    def reconcile(self, times: int = 1) -> None:
        for _ in range(times):
            self.engine.reconcile()
            self.engine.apply_async_events()
            self.wall[0] += 30.0
            self.mono[0] += 30.0

    def close_fill(self) -> OrderEvent:
        """The close of the deal as the plugin reports it, with the venue's figures."""
        return OrderEvent(
            order=ExchangeOrder(
                id="deal-1-close", symbol=SYMBOL, side="sell", order_type=OrderType.MARKET,
                qty=1.0, filled_qty=1.0, remaining_qty=0.0, price=None, stop_price=None,
                average_fill_price=110.0, status=OrderStatus.FILLED, timestamp=self.wall[0],
                fee=0.1, fee_currency="USDT"),
            event_type='filled', fill_price=110.0, fill_qty=1.0, timestamp=self.wall[0],
            pine_id="L", leg_type=LegType.CLOSE, fee=0.1, fee_currency="USDT",
            fill_id="close-1", journal_fill_qty=1.0,
        )


@pytest.mark.parametrize('when', ['before_the_booking', 'after_the_booking'])
def __test_a_handed_over_close_fill_books_the_real_round_trip__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str,
) -> None:
    """The plugin delivers the deal's close: the round trip is booked with the venue's prices.

    A close fill arriving while the entry's execution is still being read from
    the venue waits for it, then closes it; the entry block ends with the book
    flat like the venue, and nothing is closed out or reported as unexplained.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        run = _ClockedRun(store, monkeypatch)
        if when == 'before_the_booking':
            run.engine.on_order_event(run.close_fill())
            run.engine.apply_async_events()
            assert run.pos.size == 0.0 and len(run.pos.closed_trades) == 0
        run.reconcile()
        if when == 'after_the_booking':
            assert run.pos.size == pytest.approx(1.0)
            run.engine.on_order_event(run.close_fill())
        run.reconcile(3)

        assert run.pos.size == 0.0
        (trade,) = run.pos.closed_trades
        assert (trade.entry_price, trade.exit_price) == (pytest.approx(100.0), pytest.approx(110.0))
        assert run.pos.netprofit == pytest.approx(9.8)
        assert not run.engine.quarantined
        assert list(run.ctx.iter_events_by_kind_for_run_id('held_execution_close_adopted')) == []
        assert not any(type(event).__name__ == 'UnattributedPositionChangeEvent'
                       for event in run.events)
        run.engine.sync(BAR_TS + 120_000)
        assert len(run.broker.entry_calls) == 1
        run.ctx.close()


def __test_a_handed_over_position_closed_without_evidence_is_closed_out_and_repriced__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """No close fill comes in the grace: the bot closes the position out by itself.

    The flat venue is adopted as the reduction the handed-over execution was
    expected to end in: the trade is closed at its entry price (commission
    only, approximate), audited, logged as a WARNING without the
    "no fill explains it" ERROR or an unattributed-change report, and the
    entry block ends. The close fill the plugin delivers later is not booked
    again: it re-prices that close.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        run = _ClockedRun(store, monkeypatch)
        with caplog.at_level(logging.WARNING):
            run.reconcile(8)
        assert run.pos.size == 0.0
        assert not run.engine.quarantined
        _assert_closed_out_at_entry(run.engine, run.ctx, run.events)
        assert not any("no fill explains it" in record.getMessage() for record in caplog.records)

        run.engine.on_order_event(run.close_fill())
        run.reconcile(12)
        assert run.pos.size == 0.0
        (trade,) = run.pos.closed_trades
        assert trade.exit_price == pytest.approx(110.0)
        assert run.pos.netprofit == pytest.approx(9.8)
        assert not run.engine.quarantined
        run.ctx.close()


def __test_a_restart_after_the_booking_adopts_the_flat_venue_at_startup__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart between the booking and the close-out keeps the startup rule.

    The book the journal resumes holds the booked execution; the startup
    reconcile adopts the venue as it does for every resumed position, and
    nothing of the in-run close-out runs.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        run = _ClockedRun(store, monkeypatch)
        run.broker.position = _long(1.0)
        _read_and_book(run.engine)
        assert run.pos.size == pytest.approx(1.0)
        run.ctx.close()

        ctx = _open_ctx(store)
        engine, _broker = _engine_after_restart(ctx, CapabilityLevel.SOFTWARE)
        engine._position.entry_orders.clear()  # noqa: SLF001
        engine.reconcile()
        engine.sync(BAR_TS + 3_600_000)
        assert engine._position.size == 0.0  # noqa: SLF001
        assert list(ctx.iter_events_by_kind_for_run_id('held_execution_close_adopted')) == []
        ctx.close()


@pytest.mark.parametrize('row', ['parked', 'taken_over_working'])
def __test_a_landed_send_without_evidence_blocks_entries_and_is_read_again__(
        tmp_path: Path, row: str,
) -> None:
    """The venue cannot tell the execution yet: entries wait and the bot keeps asking.

    No deadline ends the wait and nothing is booked or sent meanwhile; the
    first answer that tells the execution books it.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        coid, ctx, engine, broker = _restarted_engine(store, intent=True, row=row)
        _sync_before_the_request(engine, row)
        asked = _venue_reads(broker, [None])
        assert _request_hold(ctx, coid)
        engine.sync(BAR_TS + 7_200_000)

        now = int(time.time() * 1000)
        cap_ms = int(sync_engine_module._VENUE_RECOVERY_CAP_S * 1000)
        engine._expire_fill_evidence_holds(now_ms=now)  # noqa: SLF001
        for step in range(3):
            engine._recover_held_executions(now_ms=now + step * cap_ms)  # noqa: SLF001
            engine.apply_async_events()
        assert len(asked) == 3
        assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
        assert "fill_evidence:L" in engine._entry_block_causes  # noqa: SLF001
        assert engine._entry_execution_unresolved("L")  # noqa: SLF001
        assert engine._position.size == 0.0  # noqa: SLF001

        _venue_reads(broker, [OrderExecution(order=_landed_order(0.4))])
        broker.position = _long(0.4)
        engine._recover_held_executions(now_ms=now + 4 * cap_ms)  # noqa: SLF001
        engine.apply_async_events()
        engine._resolve_entry_block_causes(now_ms=now + 4 * cap_ms)  # noqa: SLF001
        assert engine._position.size == pytest.approx(0.4)  # noqa: SLF001
        assert not engine._entry_execution_unresolved("L")  # noqa: SLF001
        assert broker.entry_calls == []
        ctx.close()


@pytest.mark.parametrize('row', ['parked', 'taken_over_working'])
@pytest.mark.parametrize('taken', [False, True], ids=['request_stored', 'hold_stored'])
def __test_a_landed_send_hold_survives_a_restart__(
        tmp_path: Path, taken: bool, row: str,
) -> None:
    """A restart before or after the engine took the request holds the entry the same way."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        coid, ctx, engine, broker = _restarted_engine(store, intent=True, row=row)
        _sync_before_the_request(engine, row)
        assert _request_hold(ctx, coid)
        if taken:
            engine.sync(BAR_TS + 7_200_000)
            assert ctx.fill_evidence_holds() == {"L": (_DEAL,)}
        ctx.close()

        ctx = _open_ctx(store)
        engine, broker = _engine_after_restart(ctx, CapabilityLevel.SOFTWARE)
        if row == 'taken_over_working':
            engine._position.entry_orders["L"] = Order(  # noqa: SLF001
                "L", 1.0, order_type=_order_type_entry, limit=99.0)
        asked = _venue_reads(broker, [OrderExecution(order=_landed_order())])
        broker.position = _long(1.0)
        engine.sync(BAR_TS + 10_800_000)
        assert broker.entry_calls == []
        assert ctx.fill_evidence_holds() == {"L": (_DEAL,)}

        _read_and_book(engine)
        assert asked == [(_DEAL, None)]
        assert engine._position.size == pytest.approx(1.0)  # noqa: SLF001
        assert ctx.fill_evidence_holds() == {}
        engine.sync(BAR_TS + 14_400_000)
        assert broker.entry_calls == []
        ctx.close()


def __test_a_hold_request_that_is_not_stored_changes_nothing__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed store write answers ``False``; so does a row that is no pending send.

    The dispatch stays pending, its park stays, the entry stays held behind
    it, and asking again later works.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        coid, ctx, engine, broker = _restarted_engine(store, intent=True)
        engine.sync(BAR_TS + 3_600_000)

        def broken(*_args, **_kwargs):
            raise sqlite3.OperationalError("disk I/O error (injected)")

        monkeypatch.setattr(ctx, 'replace_keyed_events', broken)
        assert not _request_hold(ctx, coid)
        monkeypatch.undo()
        assert ctx.execution_hold_requests() == {}
        assert not _request_hold(ctx, "coid-unknown")
        engine.sync(BAR_TS + 7_200_000)
        row = ctx.get_order(coid)
        assert row is not None and row.exchange_order_id is None
        assert inherited_dispatch_in_flight(ctx, "L") == coid
        assert ctx.fill_evidence_holds() == {}
        assert broker.entry_calls == []

        assert _request_hold(ctx, coid)
        assert set(ctx.keyed_events_for_run_id(EXECUTION_HOLD_REQUEST_EVENT_KIND)) == {coid}
        ctx.close()


def __test_an_engine_that_cannot_store_the_hold_takes_the_request_next_sync__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The take-over is one transaction: a failed write leaves memory and store as they were."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        coid, ctx, engine, broker = _restarted_engine(store, intent=True)
        engine.sync(BAR_TS + 3_600_000)
        assert _request_hold(ctx, coid)
        real_unpark = ctx.record_unpark

        def broken(_coid):
            raise sqlite3.OperationalError("disk I/O error (injected)")

        monkeypatch.setattr(ctx, 'record_unpark', broken)
        with pytest.raises(sqlite3.OperationalError):
            engine._consume_execution_hold_requests()  # noqa: SLF001
        row = ctx.get_order(coid)
        assert row is not None and row.exchange_order_id is None
        assert set(ctx.execution_hold_requests()) == {coid}
        assert not engine._entry_execution_unresolved("L")  # noqa: SLF001
        assert "L" not in engine._order_mapping  # noqa: SLF001

        monkeypatch.setattr(ctx, 'record_unpark', real_unpark)
        engine.sync(BAR_TS + 7_200_000)
        assert ctx.fill_evidence_holds() == {"L": (_DEAL,)}
        assert engine._entry_execution_unresolved("L")  # noqa: SLF001
        assert broker.entry_calls == []
        ctx.close()
