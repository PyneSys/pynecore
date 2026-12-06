"""
Storage fault injection and crash scenarios of the order sync engine tests.
"""
import sqlite3
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import FrameType
from typing import Any, Callable

import pynecore
from pynecore.core.broker import storage as _storage
from pynecore.core.broker.exceptions import (
    ExchangeOrderRejectedError,
    JournalWriteError,
    OrderDispositionUnknownError,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.models import (
    CancelDispositionOutcome,
    CapabilityLevel,
    ExchangeOrder,
    ExchangePosition,
    ExchangeCapabilities,
    OrderEvent,
    OrderExecution,
    OrderStatus,
    OrderType,
    LegType,
    PositionLeg,
)
from pynecore.core.broker.storage import BrokerStore, ENTRY_BOOK_EVENT_KIND
from pynecore.core.broker.store_helpers import (
    EXTRAS_KEY_CLOSE_PARENT_COID as _EXTRAS_KEY_CLOSE_PARENT_COID,
    CLOSE_ENDED_PARTIALLY_EVENT as _CLOSE_ENDED_PARTIALLY_EVENT,
    CLOSE_ENDED_UNFILLED_EVENT as _CLOSE_ENDED_UNFILLED_EVENT,
    CLOSE_EXECUTED_QTY_KEY as _CLOSE_EXECUTED_QTY_KEY,
    STATE_CLOSE_LEG as _STATE_CLOSE_LEG,
    EXTRAS_KEY_LEG_STATE,
    EXTRAS_KEY_TRAIL_ACTIVATION_LEVEL,
    EXTRAS_KEY_TRIGGER_LEVEL,
    STATE_PARTIAL_BRACKET_LEG,
)
from pynecore.lib.strategy import Order, _order_type_close, _exit_order_key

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


def _software_partial_native_exit_broker():
    """SOFTWARE partial-qty brackets with the plain ``execute_entry`` / ``execute_exit``
    surface (no one-way position port), so the mock's call lists record dispatches."""
    b = MockBroker()
    b.capabilities = ExchangeCapabilities(
        short_selling=CapabilityLevel.NATIVE,
        partial_qty_bracket_exit=CapabilityLevel.SOFTWARE,
    )
    return b


# === Storage fault injection over a multi-bar scenario ===================


class _ProcessCrash(BaseException):
    """The process dies at an injected write: no ``except Exception`` handler sees it."""


_PYNECORE_DIR = str(Path(pynecore.__file__).parent)


def _write_site(frame: FrameType | None) -> str:
    """The Core code that made a store write: the innermost PyneCore frame outside the store.

    :param frame: The frame that called the connection's ``execute``.
    :return: ``module:function:line`` of that frame, or of the innermost store
        frame when the store wrote on its own.
    """
    store_frame = None
    while frame is not None:
        path = frame.f_code.co_filename
        if path.startswith(_PYNECORE_DIR):
            site = f"{frame.f_globals.get('__name__')}:{frame.f_code.co_name}:{frame.f_lineno}"
            if path != _storage.__file__:
                return site
            store_frame = store_frame or site
        frame = frame.f_back
    return store_frame or '?'


def _first_write_of_each_site(sites: list[tuple[str, str]], count: int) -> set[int]:
    """The index of the first write of each distinct write among the first ``count`` writes.

    :param sites: The ``(statement, site)`` of every armed write of a fault-free
        run (``write_sites`` of a scenario's result).
    :param count: How many of them the matrix fails or crashes at.
    :return: The indexes of the writes a default slice of the matrix takes.
    """
    first: dict[tuple[str, str], int] = {}
    for index, site in enumerate(sites[:count]):
        first.setdefault(site, index)
    return set(first.values())


class _FaultyConnection:
    """A store connection whose ``fail_at``-th armed write statement fails once.

    With ``crash`` set the failing write kills the process instead
    (:class:`_ProcessCrash`), and the uncommitted transaction is lost. A dead
    process writes nothing more: every later write (a ``finally`` block
    unwinding the crash, armed or not) dies too, until the harness clears
    :attr:`dead` for the next process.
    """

    _WRITES = ('INSERT', 'UPDATE', 'DELETE', 'REPLAC')

    def __init__(self, conn) -> None:
        self._conn = conn
        self.armed = False
        self.writes = 0
        self.fail_at: int | None = None
        self.failed_sql: str | None = None
        self.crash = False
        self.dead = False
        # (statement, :func:`_write_site`) of every armed write, in order
        self.sites: list[tuple[str, str]] = []

    def _count(self, sql: str) -> None:
        if sql.lstrip()[:6].upper() not in self._WRITES:
            return
        if self.dead:
            raise _ProcessCrash(sql)
        if not self.armed:
            return
        index = self.writes
        self.writes += 1
        self.sites.append((' '.join(sql.split()), _write_site(sys._getframe(2))))
        if index == self.fail_at:
            self.failed_sql = sql
            if self.crash:
                self.dead = True
                raise _ProcessCrash(sql)
            raise sqlite3.OperationalError("disk I/O error (injected)")

    def execute(self, sql, *args):
        self._count(sql)
        return self._conn.execute(sql, *args)

    def executemany(self, sql, *args):
        self._count(sql)
        return self._conn.executemany(sql, *args)

    def __enter__(self):
        return self._conn.__enter__()

    def __exit__(self, *exc):
        return self._conn.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._conn, name)


@dataclass
class _JournalingHedgeBroker(MockBroker):
    """A hedging venue that journals its legs the way a plugin does.

    The plugin-side rows are written unarmed (the fault injection covers the
    Core's writes), so a restart adopts the position from the journal.
    """
    faulty: Any = None
    store_ctx: Any = None
    port_writes: list[tuple] = field(default_factory=list)

    def _unarmed(self, write) -> None:
        armed, self.faulty.armed = self.faulty.armed, False
        try:
            write()
        finally:
            self.faulty.armed = armed

    async def place_leg(self, envelope, qty):
        coid = envelope.client_order_id('e')
        self.port_writes.append(('place', coid, qty))
        intent = envelope.intent
        self._unarmed(lambda: self.store_ctx.upsert_order(
            coid, symbol=SYMBOL, side=intent.side, qty=qty, state='confirmed',
            intent_key=intent.intent_key, pine_entry_id=intent.pine_id,
            exchange_order_id=f"xchg-{coid[-6:]}", filled_qty=0.0,
            extras={'kind': 'position'},
        ))
        return await super().place_leg(envelope, qty)

    async def close_leg(self, symbol, leg_id, volume, coid):
        self.port_writes.append(('close', coid, leg_id, volume))
        await super().close_leg(symbol, leg_id, volume, coid)

    async def amend_bracket(self, symbol, leg_id, *, side, tp_price, sl_price,
                            trail_offset, qty, coid):
        self.port_writes.append(('amend', leg_id, tp_price, sl_price, qty))
        await super().amend_bracket(symbol, leg_id, side=side, tp_price=tp_price,
                                    sl_price=sl_price, trail_offset=trail_offset,
                                    qty=qty, coid=coid)

    async def execute_cancel(self, envelope):
        self.port_writes.append(('cancel', envelope.intent.intent_key))

        def close_rows() -> None:
            for row in list(self.store_ctx.iter_live_orders()):
                if (row.intent_key == envelope.intent.intent_key
                        and row.filled_qty == 0.0
                        and (row.extras or {}).get('kind') == 'position'):
                    self.store_ctx.close_order(row.client_order_id)
        self._unarmed(close_rows)
        return await super().execute_cancel(envelope)

    def journal_fill(self, pine_id: str, filled: float) -> None:
        """Journal an entry row's fill (``filled`` units, 0 closes the row)."""
        def write() -> None:
            row = next(row for row in self.store_ctx.iter_live_orders()
                       if row.pine_entry_id == pine_id and row.from_entry is None
                       and (row.extras or {}).get('kind') == 'position')
            self.store_ctx.upsert_order(row.client_order_id, qty=max(filled, row.qty)
                                        if row.filled_qty < filled else filled,
                                        filled_qty=filled)
            if filled == 0.0:
                self.store_ctx.close_order(row.client_order_id)
        self._unarmed(write)


def _hedge_venue(b: MockBroker, legs: list[PositionLeg]) -> None:
    b.raw_legs = legs
    net = sum(leg.qty if leg.side == 'buy' else -leg.qty for leg in legs)
    b.position = None if net == 0.0 else ExchangePosition(
        symbol=SYMBOL, side='long' if net > 0 else 'short', size=abs(net),
        entry_price=100.0, unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode='cross',
    )


def _journal_view(ctx) -> dict:
    """The run's journal, without timestamps.

    Of the binding books only the newest is compared: trimming the older ones
    is a cleanup the next book write repeats
    (:meth:`~pynecore.core.broker.storage.RunContext.delete_superseded_events`),
    so a failed trim leaves one more superseded book, which nothing reads.
    """
    conn = ctx._store._conn
    orders = sorted(
        (row['client_order_id'], row['state'], row['qty'], row['filled_qty'],
         row['closed_ts_ms'] is not None)
        for row in conn.execute(
            "SELECT * FROM orders WHERE run_instance_id IN "
            "(SELECT run_instance_id FROM runs WHERE run_id = ?)", (ctx.run_id,))
    )
    events = sorted(
        (row['kind'], row['client_order_id'] or '')
        for row in conn.execute(
            "SELECT kind, client_order_id FROM events WHERE kind != ? AND run_instance_id IN "
            "(SELECT run_instance_id FROM runs WHERE run_id = ?)",
            (ENTRY_BOOK_EVENT_KIND, ctx.run_id))
    )
    envelopes, pending = ctx.replay()
    latest = ctx.latest_event_for_run_id((ENTRY_BOOK_EVENT_KIND,))
    book = None if latest is None else {
        key: value for key, value in latest[1].items() if key != 'written_ms'}
    return {'orders': orders, 'events': events, 'book': book,
            'envelopes': sorted(envelopes), 'pending': sorted(pending)}


#: The commissions of the hedging scenario's fills that carry one
#: (:func:`_run_storage_fault_scenario`).
_HEDGE_FILL_FEES = {'f-C': 0.25, 'f-S': 0.1}


def _run_storage_fault_scenario(tmp_path, fail_at: int | None, *, crash: bool = False,
                                fees_on_fills: bool = False) -> dict:
    """Entry + bracket, amend, partial close, hedge reversal, cancel, restart, redelivery.

    Every ``sync`` / ``settle_restart_state`` / event hand-over runs with the
    store armed; the ``fail_at``-th write statement among them fails once.
    Each bar syncs three times on the same bar timestamp, the cadence of a
    live run within one bar, so a write that failed lands on the same bar
    and the run stays comparable to the fault-free one. With ``crash`` that
    write kills the first process instead: its open transaction is lost and
    the run goes straight to the restart.

    The partial close (``f-C``) and the short entry (``f-S``) have a
    commission (:data:`_HEDGE_FILL_FEES`). With ``fees_on_fills`` their fill
    events carry it; otherwise the fills come without it and the commission
    follows on fee events (``event_type`` ``'fee'``), each delivered twice.

    After the restart the plugin delivers again every fill the first process
    delivered, the way the plugin contract says: a fill the run took
    (:meth:`~pynecore.core.broker.storage.RunContext.fill_delivered`) as it
    was, any other one with ``journaled_before_restart`` (its journal write
    preceded the event, so the restart's position holds it), then the fee
    events once more. The position before and after that redelivery is
    recorded (``restart_size`` / ``redelivered_size``).
    """
    out: dict = {'raised': [], 'crashed': False}
    path = tmp_path / f"fi-{fail_at}-{crash}-{fees_on_fills}.sqlite"
    with BrokerStore(path, plugin_name="testbroker") as store:
        faulty = _FaultyConnection(store._conn)
        store._conn = faulty  # type: ignore[assignment]
        faulty.fail_at = fail_at
        faulty.crash = crash
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = _JournalingHedgeBroker(faulty=faulty, store_ctx=ctx)
        b.position_port = b
        engine, pos = _mk_engine(b, store_ctx=ctx)
        ts = BAR_TS
        delivered: list[OrderEvent] = []
        fee_events: list[OrderEvent] = []

        def call(fn, *args) -> None:
            faulty.armed = True
            try:
                fn(*args)
            except Exception as exc:
                out['raised'].append(f"{type(exc).__name__}: {exc}")
            finally:
                faulty.armed = False

        def bar() -> None:
            nonlocal ts
            ts += 60_000
            for _ in range(3):
                call(engine.sync, ts)

        def fill(side, qty, *, pine_id, fill_id, leg=LegType.ENTRY) -> None:
            fee = _HEDGE_FILL_FEES.get(fill_id, 0.0)
            event = replace(_fill_event(side, qty, 100.0, pine_id=pine_id, leg=leg,
                                        xchg_id=f"x-{fill_id}", fill_id=fill_id),
                            journal_fill_qty=qty, fee=fee if fees_on_fills else 0.0)
            if leg is LegType.ENTRY:
                # An entry fill carries its order's client order id, the key of
                # the journal row the plugin raised before the event.
                row = next((row for row in ctx.iter_live_orders()
                            if row.pine_entry_id == pine_id and row.from_entry is None
                            and (row.extras or {}).get('kind') == 'position'), None)
                if row is not None:
                    event = replace(event, order=replace(
                        event.order, client_order_id=row.client_order_id))
            delivered.append(event)
            call(engine.on_order_event, event)
            if fee and not fees_on_fills:
                fee_event = replace(event, event_type='fee', fill_qty=None, fill_price=None,
                                    journal_fill_qty=None, fee=fee)
                fee_events.append(fee_event)
                # Delivered twice: the second is a retry of the same report.
                call(engine.on_order_event, fee_event)
                call(engine.on_order_event, fee_event)
            bar()

        def first_process() -> None:
            # 1. A MARKET entry with a stop exit; its fill attaches the bracket.
            pos.entry_orders["L"] = _entry_order("L", 2.0)
            pos.exit_orders[("L-X", "L")] = _exit_order("L", -2.0, "L-X", stop=90.0)
            bar()
            _hedge_venue(b, [_pleg("7", "buy", 2.0, open_time=1.0)])
            b.journal_fill("L", 2.0)
            fill('buy', 2.0, pine_id="L", fill_id="f-L")
            # 2. The stop is amended.
            pos.exit_orders[("L-X", "L")] = _exit_order("L", -2.0, "L-X", stop=95.0)
            bar()
            # 3. Half the position is closed.
            close = Order("L", -1.0, order_type=_order_type_close,
                          exit_id="Close entry(s) order L")
            pos.exit_orders[_exit_order_key(close)] = close
            bar()
            _hedge_venue(b, [_pleg("7", "buy", 1.0, open_time=1.0)])
            b.journal_fill("L", 1.0)
            fill('sell', 1.0, pine_id="L", fill_id="f-C", leg=LegType.CLOSE)
            # 4. A MARKET short reverses the rest: the leg closes, then S opens.
            pos.exit_orders.pop(("L-X", "L"), None)
            pos.entry_orders.pop("L", None)
            pos.entry_orders["S"] = _entry_order("S", -1.0)
            bar()
            marker = engine._pending_reversal_opens.get("S")  # type: ignore[attr-defined]
            assert marker is not None or fail_at is not None
            if marker is not None:
                _hedge_venue(b, [])
                b.journal_fill("L", 0.0)
                fill('sell', 1.0, pine_id=marker.close_pine_id, fill_id="f-R",
                     leg=LegType.CLOSE)
            _hedge_venue(b, [_pleg("8", "sell", 1.0, open_time=2.0)])
            if any(row.pine_entry_id == "S" for row in ctx.iter_live_orders()):
                b.journal_fill("S", 1.0)
            fill('sell', 1.0, pine_id="S", fill_id="f-S")
            # 5. A resting entry, then its cancel.
            pos.entry_orders["P"] = _entry_order("P", -1.0, limit=110.0)
            bar()
            pos.entry_orders.pop("P")
            bar()
            out['first'] = {
                'size': pos.size, 'avg': pos.avg_price, 'netprofit': pos.netprofit,
                'closed': [(t.entry_id, t.size, t.exit_price) for t in pos.closed_trades],
                'commissions': ([t.commission for t in pos.closed_trades],
                                [t.commission for t in pos.open_trades]),
                'open': [(t.entry_id, t.size) for t in pos.open_trades],
                'owed': list(engine._owed_store_writes),  # type: ignore[attr-defined]
                'journal': _journal_view(ctx),
            }
            out['first_writes'] = faulty.writes

        def crashed() -> None:
            # The dead process commits nothing more: its open transaction is
            # lost and it never closes its run.
            out['crashed'] = True
            faulty.crash = False
            faulty.dead = False
            if faulty._conn.in_transaction:
                faulty._conn.rollback()
            store._txn_depth = 0  # type: ignore[attr-defined]
            if ctx._owner_lock is not None:
                store._release_owner_lock(ctx._owner_lock)  # type: ignore[attr-defined]

        try:
            first_process()
            ctx.close()
        except _ProcessCrash:
            crashed()
        # 6. Restart: a new process of the run adopts the position.
        ctx2 = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b.store_ctx = ctx2
        engine2, pos2 = _mk_engine(b, store_ctx=ctx2)
        engine2.reconcile()
        ts += 60_000
        call(engine2.settle_restart_state, ts)
        engine = engine2
        for _ in range(2):
            bar()
        out['restart_size'] = pos2.size
        # 7. The plugin delivers every fill of the first process again.
        out['flagged'] = []
        for event in delivered:
            taken = ctx2.fill_delivered(event.fill_id or '')
            if not taken:
                out['flagged'].append(event.fill_id)
            call(engine2.on_order_event, event if taken
                 else replace(event, journaled_before_restart=True))
        for fee_event in fee_events:
            call(engine2.on_order_event, fee_event)
        bar()
        out['redelivered_size'] = pos2.size
        out['second'] = {
            'size': pos2.size, 'open': [(t.entry_id, t.size) for t in pos2.open_trades],
            'open_commission': pos2.open_commission, 'netprofit': pos2.netprofit,
            'owed': list(engine2._owed_store_writes),  # type: ignore[attr-defined]
            'quarantined': engine2.quarantined,
            'journal': _journal_view(ctx2),
            'receipts': sorted(
                (fill_id, receipt.booked, receipt.fee)
                for fill_id in ('f-L', 'f-C', 'f-R', 'f-S')
                if (receipt := ctx2.fill_receipt(fill_id)) is not None),
        }
        out['port_writes'] = list(b.port_writes)
        out['writes'] = faulty.writes
        out['write_sites'] = faulty.sites
        out['failed_sql'] = faulty.failed_sql
        ctx2.close()
    return out


# === Fill-time netting of a resting reversal on a hedging account ===


@dataclass
class _NettingHedgeBroker(MockBroker):
    """A hedging venue whose leg closes execute at once and report their fills.

    Every ``close_leg`` takes its volume off the leg (whole units: the mock
    quantizer is ``int``) and queues the close's fill, with ``close_fee``,
    for the test to deliver. ``whole_legs`` makes it a port that only closes
    whole legs.
    """
    close_fee: float = 0.0
    close_price: float = 100.0
    whole_legs: bool = False
    fill_ids: bool = True
    close_fills: list[OrderEvent] = field(default_factory=list)
    sent_closes: list[tuple[str, str, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.whole_legs:
            self.supports_partial_leg_close = False

    async def close_leg(self, symbol, leg_id, volume, coid):
        await super().close_leg(symbol, leg_id, volume, coid)
        self.sent_closes.append((coid, leg_id, volume))
        legs = []
        for leg in self.raw_legs:
            if leg.leg_id != leg_id:
                legs.append(leg)
                continue
            closed = min(leg.qty, float(volume))
            side = 'sell' if leg.side == 'buy' else 'buy'
            self.close_fills.append(replace(
                _fill_event(side, closed, self.close_price, pine_id=leg.entry_id or '',
                            leg=LegType.CLOSE, xchg_id=f"x-{coid}",
                            fill_id=f"fc-{coid}" if self.fill_ids else None),
                journal_fill_qty=closed, fee=self.close_fee))
            if leg.qty - closed > 1e-12:
                legs.append(replace(leg, qty=leg.qty - closed))
        _hedge_venue(self, legs)


def _netting_leg(leg_id, side, qty, *, open_time, entry_id) -> PositionLeg:
    return PositionLeg(leg_id=leg_id, symbol=SYMBOL, side=side, qty=qty,
                       entry_price=100.0, open_time=open_time, unrealized_pnl=0.0,
                       entry_id=entry_id)


#: The partial-bracket scenario's modes whose first TP close the venue
#: acknowledges and settles only a bar later, with the store writes of their
#: fault-free run (:func:`_run_partial_bracket_fault_scenario`).
_ACKED_CLOSE_MODES = {'ack_then_fill': 74, 'ack_then_unfilled': 82, 'ack_then_partial': 83}


def _partial_bracket_view(engine) -> list[tuple]:
    """The engine-trigger legs as memory holds them."""
    return sorted(
        (leg.coid, leg.leg_state, leg.qty, leg.trigger_level, leg.trail_activation_level)
        for leg in engine._partial_bracket_engine.iter_legs()  # type: ignore[attr-defined]
    )


def _partial_bracket_rows(ctx) -> list[tuple]:
    """The engine-trigger legs as the store holds them."""
    return sorted(
        (row.client_order_id, (row.extras or {}).get(EXTRAS_KEY_LEG_STATE), row.qty,
         (row.extras or {}).get(EXTRAS_KEY_TRIGGER_LEVEL),
         (row.extras or {}).get(EXTRAS_KEY_TRAIL_ACTIVATION_LEVEL))
        for row in ctx.iter_live_orders() if row.state == STATE_PARTIAL_BRACKET_LEG
    )


def _run_partial_bracket_fault_scenario(
        tmp_path, fail_at: int | None, *, crash: bool = False,
        crash_after_tp_close: bool = False, close_journal: str = 'row',
        after_first_restart_bar: Callable[[Any], None] | None = None,
        venue_answer: bool | None = None) -> dict:
    """Partial brackets (pending, armed, trail, trigger, cascade), a cancel-tentative, restart.

    With ``crash`` the ``fail_at``-th write kills the first process instead of
    failing once: the run skips straight to the restart, which replays the
    journal and drives the legs to their end (the TP and the trail cross).
    ``crash_after_tp_close`` kills it at the first Core write after the venue
    took the TP's close instead. ``close_journal`` is how the venue's plugin
    journals a close: ``'row'`` a persist-first row with the venue's verdict
    and the executed quantity (Bybit, Capital.com), ``'pending'`` such a row
    whose verdict the dead process never wrote, ``'cancelled'`` a row the
    venue acknowledged and then ended with nothing filled, ``'lost_ack'`` a
    row whose first TP close executed while its answer was lost (the dispatch
    raises an unknown disposition, the row stays ``disposition_unknown``),
    ``'journal_fail'`` like ``'row'``, but the plugin's persist-first write of
    the first TP close fails, so that close is never sent
    (:class:`~pynecore.core.broker.exceptions.JournalWriteError`; the venue
    refuses no close then),
    ``'journal_fail_fanned'`` the same failure after a hedging fan-out sent
    the close's first leg (its close-leg row is in the journal),
    ``'event'`` no row but a ``close_dispatched`` event once the venue
    acknowledged it (cTrader), ``'none'`` nothing.
    Three modes have the venue acknowledge the first TP close it takes without
    executing it, and settle it only at the start of the next bar (its row
    stays live meanwhile, the leg held): ``'ack_then_fill'`` it then executes
    in full, ``'ack_then_unfilled'`` it ends with nothing filled (the core's
    ended-unfilled mark; the leg re-arms and a second close executes),
    ``'ack_then_partial'`` it ends after executing 0.2 of 0.5 (the core's
    ended-partially mark; the leg and its SL sibling are sized to 0.3, and the
    next close executes that). ``executed`` lists ``(pine id, quantity)`` of
    every close the venue executed.
    ``after_first_restart_bar`` runs with the restarted run's store after its
    first bar. With ``venue_answer`` the venue's order history then answers
    for every held close that it executed in full (``True``) or not at all
    (``False``), and the run restarts once more (``decided`` records the
    state before the venue answered).
    """
    out: dict = {'raised': [], 'crashed': False, 'tp_ack_lost': False,
                 'journal_failed': None, 'executed': []}
    acked_modes = ('ack_then_fill', 'ack_then_unfilled', 'ack_then_partial')
    acked_outcomes: list[tuple[str, str, float]] = []
    restart_bars = crash or crash_after_tp_close or close_journal == 'lost_ack'
    path = tmp_path / f"pb-{fail_at}-{crash}-{crash_after_tp_close}-{close_journal}.sqlite"
    with BrokerStore(path, plugin_name="testbroker") as store:
        faulty = _FaultyConnection(store._conn)
        store._conn = faulty  # type: ignore[assignment]
        faulty.fail_at = fail_at
        faulty.crash = crash
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = _software_partial_native_exit_broker()
        accepted_closes: list[str] = []
        real_close = b.execute_close
        journal = {'ctx': ctx}

        def journal_close(write) -> None:
            # The plugin's own rows are written unarmed: the fault injection
            # covers the Core's writes.
            armed, faulty.armed = faulty.armed, False
            try:
                write(journal['ctx'])
            finally:
                faulty.armed = armed

        async def _close(envelope):
            coid = envelope.client_order_id('c')
            intent = envelope.intent
            rows = close_journal in ('row', 'pending', 'cancelled', 'lost_ack', 'journal_fail',
                                     *acked_modes)
            if (close_journal in ('journal_fail', 'journal_fail_fanned')
                    and '\0tp_partial' in intent.pine_id and out['journal_failed'] is None):
                # The plugin's persist-first row does not commit: no venue call.
                out['journal_failed'] = coid
                if close_journal == 'journal_fail_fanned':
                    # A fan-out's first leg went out before its next leg's row failed.
                    journal_close(lambda c: c.upsert_order(
                        f"{coid}:leg-1", symbol=SYMBOL, side=intent.side, qty=intent.qty,
                        state=_STATE_CLOSE_LEG, intent_key=intent.intent_key,
                        extras={_EXTRAS_KEY_CLOSE_PARENT_COID: coid}))
                raise JournalWriteError(
                    f"close {coid}", sqlite3.OperationalError("disk I/O error (injected)"))
            if rows:
                journal_close(lambda c: c.upsert_order(
                    coid, symbol=SYMBOL, side=intent.side, qty=intent.qty,
                    state='submitted', intent_key=intent.intent_key,
                    extras={'kind': 'close'}))
            try:
                order = await real_close(envelope)
            except ExchangeOrderRejectedError:
                if rows:
                    journal_close(lambda c: (c.set_order_state(coid, 'rejected'),
                                             c.close_order(coid)))
                raise
            accepted_closes.append(envelope.intent.pine_id)
            tp_close = '\0tp_partial' in intent.pine_id
            if close_journal == 'lost_ack' and tp_close and not out['tp_ack_lost']:
                # The venue took the close; its answer never came back.
                out['tp_ack_lost'] = True
                journal_close(lambda c: c.set_order_state(coid, 'disposition_unknown'))
                raise OrderDispositionUnknownError("close answer lost", client_order_id=coid)
            # The close the process dies after is journaled the way
            # ``close_journal`` says; every other market close executes in
            # full and its venue's plugin shows it (a filled row, a
            # ``confirmed`` event, or a filled answer where nothing is
            # journaled).
            scenario_close = False
            if (close_journal in acked_modes and tp_close
                    and not any(pid == intent.pine_id for pid, _c, _q in acked_outcomes)):
                # Acknowledged and working; the venue settles it next bar.
                journal_close(lambda c: c.upsert_order(coid, state='confirmed',
                                                       exchange_order_id=order.id))
                acked_outcomes.append((intent.pine_id, coid, intent.qty))
                return order
            if crash_after_tp_close and tp_close and not out['crashed']:
                scenario_close = True
                faulty.fail_at = faulty.writes
                faulty.crash = True
                if close_journal == 'pending':
                    return order
            if close_journal in ('row', 'lost_ack', 'journal_fail', *acked_modes) or (
                    not scenario_close and close_journal in ('pending', 'cancelled')):
                # The market close executed in full.
                out['executed'].append((intent.pine_id, intent.qty))
                journal_close(lambda c: (c.upsert_order(coid, state='confirmed',
                                                        exchange_order_id=order.id,
                                                        filled_qty=intent.qty),
                                         c.close_order(coid)))
            elif close_journal == 'cancelled':
                # Acknowledged, then ended by the venue with nothing filled.
                journal_close(lambda c: (c.upsert_order(coid, state='confirmed',
                                                        exchange_order_id=order.id),
                                         c.close_order(coid)))
            elif close_journal == 'event':
                journal_close(lambda c: c.log_event(
                    'close_dispatched', client_order_id=coid,
                    exchange_order_id=order.id, intent_key=intent.intent_key))
                if not scenario_close:
                    journal_close(lambda c: c.log_event(
                        'confirmed', client_order_id=coid,
                        exchange_order_id=order.id, intent_key=intent.intent_key))
            elif not scenario_close:
                out['executed'].append((intent.pine_id, intent.qty))
                return replace(order, status=OrderStatus.FILLED, filled_qty=intent.qty,
                               remaining_qty=0.0)
            return order

        def settle_acked_closes() -> None:
            # The venue settles the acknowledged close: the plugin journals it.
            for index, (pine_id, coid, qty) in enumerate(acked_outcomes):
                if not coid:
                    continue
                acked_outcomes[index] = (pine_id, '', qty)
                if close_journal == 'ack_then_fill':
                    out['executed'].append((pine_id, qty))
                    journal_close(lambda c: (c.upsert_order(coid, filled_qty=qty),
                                             c.close_order(coid)))
                elif close_journal == 'ack_then_unfilled':
                    journal_close(lambda c: (c.log_event(_CLOSE_ENDED_UNFILLED_EVENT,
                                                         client_order_id=coid),
                                             c.close_order(coid)))
                else:
                    out['executed'].append((pine_id, 0.2))
                    journal_close(lambda c: (c.log_event(
                        _CLOSE_ENDED_PARTIALLY_EVENT, client_order_id=coid,
                        payload={_CLOSE_EXECUTED_QTY_KEY: 0.2}), c.close_order(coid)))

        b.execute_close = _close  # type: ignore[method-assign]

        def mk_engine(store_ctx) -> tuple[OrderSyncEngine, BrokerPosition]:
            position = BrokerPosition()
            return OrderSyncEngine(
                broker=b, position=position,  # type: ignore[arg-type]
                symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=store_ctx,
                reconcile_every_n_syncs=1,
            ), position

        engine, pos = mk_engine(ctx)
        ts = BAR_TS
        cancel_outcomes: list = []

        async def _cancel_with_outcome(_envelope):
            # A settled cancel stays settled: its last outcome answers every retry.
            return cancel_outcomes.pop(0) if len(cancel_outcomes) > 1 else cancel_outcomes[0]

        b.execute_cancel_with_outcome = _cancel_with_outcome  # type: ignore[attr-defined]

        def call(fn, *args, **kwargs) -> None:
            faulty.armed = True
            try:
                fn(*args, **kwargs)
            except Exception as exc:
                out['raised'].append(f"{type(exc).__name__}: {exc}")
            finally:
                faulty.armed = False

        def bar(price: float | None = None) -> None:
            nonlocal ts
            ts += 60_000
            settle_acked_closes()
            for _ in range(3):
                call(engine.sync, ts, last_price=price)

        def journal_entry_fill(pine_id: str, qty: float) -> bool:
            """Journal an entry's fill on its row, as a plugin does before the event.

            :return: Whether the row already held the fill.
            """
            coid = next(e.client_order_id('e') for e in b.entry_calls
                        if e.intent.pine_id == pine_id)
            row = journal['ctx'].get_order_for_run_id(coid)
            if row is not None and row.filled_qty >= qty:
                return True
            journal_close(lambda c: c.upsert_order(
                coid, symbol=SYMBOL, side='buy', qty=qty, state='confirmed',
                intent_key=pine_id, pine_entry_id=pine_id, exchange_order_id=f"x-{coid}",
                filled_qty=qty))
            return False

        def fill(side, qty, price, *, pine_id, fill_id, leg=LegType.ENTRY,
                 journaled_before_restart: bool = False) -> None:
            call(engine.on_order_event, replace(_fill_event(
                side, qty, price, pine_id=pine_id, leg=leg, xchg_id=f"x-{fill_id}",
                fill_id=fill_id), journal_fill_qty=qty,
                journaled_before_restart=journaled_before_restart))
            call(engine.apply_async_events)

        def first_process() -> None:
            # 1. A MARKET entry with a partial TP/SL exit and a partial trailing exit.
            pos.entry_orders["L"] = _entry_order("L", 2.0)
            pos.exit_orders[("X", "L")] = _exit_order("L", -0.5, "X", limit=120.0, stop=90.0)
            pos.exit_orders[("T", "L")] = _exit_order(
                "L", -0.5, "T", trail_price=105.0, trail_offset=3.0)
            bar()
            out['pending'] = (_partial_bracket_view(engine), _partial_bracket_rows(ctx))
            # 2. Its fill arms the legs; the trail activates and moves. The
            # venue holds the position and the plugin journaled the fill
            # before the event arrives.
            b.position = ExchangePosition(
                symbol=SYMBOL, side='long', size=2.0, entry_price=100.0, unrealized_pnl=0.0,
                liquidation_price=None, leverage=1.0, margin_mode='cross')
            journal_entry_fill("L", 2.0)
            fill('buy', 2.0, 100.0, pine_id="L", fill_id="f-L")
            bar(101.0)
            out['armed'] = (_partial_bracket_view(engine), _partial_bracket_rows(ctx))
            bar(106.0)
            bar(110.0)
            out['trailed'] = (_partial_bracket_view(engine), _partial_bracket_rows(ctx))
            # 3. The TP crosses: the venue refuses the first close (or, with a
            # failing plugin journal, the first close is never sent), the leg
            # re-arms and the next sync sends it; the SL sibling cascades.
            if close_journal not in ('journal_fail', 'journal_fail_fanned'):
                b.raise_on_next_close = ExchangeOrderRejectedError("below the minimum size")
            bar(121.0)
            out['triggered'] = (_partial_bracket_view(engine), _partial_bracket_rows(ctx))
            out['close_calls'] = [e.intent.qty for e in b.close_calls]
            # 4. A resting entry with a partial exit; its cancel times out, then resolves.
            pos.entry_orders["P"] = _entry_order("P", 1.0, limit=80.0)
            pos.exit_orders[("PX", "P")] = _exit_order("P", -0.4, "PX", limit=95.0, stop=70.0)
            bar(121.0)
            b.raise_on_next_cancel = OrderDispositionUnknownError(
                "cancel timed out", client_order_id="xchg-P")
            cancel_outcomes.append(CancelDispositionOutcome.CANCEL_CONFIRMED)
            pos.entry_orders.pop("P")
            pos.exit_orders.pop(("PX", "P"))
            bar(121.0)
            bar(121.0)
            out['first'] = {
                'size': pos.size, 'legs': _partial_bracket_view(engine),
                'leg_rows': _partial_bracket_rows(ctx),
                'tentative': sorted(engine._cancel_disposition_pending),  # type: ignore[attr-defined]
                'owed': list(engine._owed_store_writes),  # type: ignore[attr-defined]
                'journal': _journal_view(ctx),
            }

        def crashed(dead_ctx) -> None:
            # The dead process commits nothing more: its open transaction is
            # lost and it never closes its run.
            out['crashed'] = True
            faulty.crash = False
            faulty.dead = False
            if faulty._conn.in_transaction:
                faulty._conn.rollback()
            store._txn_depth = 0  # type: ignore[attr-defined]
            if dead_ctx._owner_lock is not None:
                store._release_owner_lock(dead_ctx._owner_lock)  # type: ignore[attr-defined]
            b.raise_on_next_close = None
            b.raise_on_next_cancel = None

        try:
            first_process()
            ctx.close()
        except _ProcessCrash:
            crashed(ctx)
        # 5. Restart: the new process replays the legs. With ``crash`` the
        # restart itself may die too; the process after it takes over.
        while True:
            ctx2 = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
            journal['ctx'] = ctx2
            engine2, _ = mk_engine(ctx2)
            engine = engine2
            try:
                engine2.reconcile()
                ts += 60_000
                call(engine2.settle_restart_state, ts)
                if (restart_bars
                        and any(e.intent.pine_id == "L" for e in b.entry_calls)):
                    # The venue holds the position the first process opened,
                    # and the plugin delivers the entry's fill again: one the
                    # dead process journaled is in the position this one
                    # started with (``journaled_before_restart`` unless the
                    # run took it), one it did not is journaled now.
                    b.position = ExchangePosition(
                        symbol=SYMBOL, side='long', size=2.0, entry_price=100.0,
                        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0,
                        margin_mode='cross')
                    journaled = journal_entry_fill("L", 2.0)
                    fill('buy', 2.0, 100.0, pine_id="L", fill_id="f-L",
                         journaled_before_restart=(journaled
                                                   and not ctx2.fill_delivered("f-L")))
                    out['restart_size'] = engine2._position.size  # type: ignore[attr-defined]
                if restart_bars:
                    bar(121.0)
                    out['held'] = {
                        'legs': _partial_bracket_view(engine2),
                        'close_coids': [e.client_order_id('c') for e in b.close_calls],
                        'quarantined': engine2.quarantined,
                    }
                    if after_first_restart_bar is not None:
                        after_first_restart_bar(ctx2)
                    bar(121.0)
                bar(110.0)
                if restart_bars:
                    bar(110.0)
                if venue_answer is not None and 'decided' not in out:
                    held = {leg.close_attempt_coid: leg.qty for leg in
                            engine2._partial_bracket_engine.iter_held_trigger_legs()}  # type: ignore[attr-defined]
                    out['decided'] = {'quarantine_id': engine2.quarantine_id,
                                      'quarantined': engine2.quarantined,
                                      'held_coids': sorted(held)}
                    assert engine2.quarantine_id is not None

                    async def fetch_order_execution(order_id, client_order_id, _held=held):
                        qty = _held.get(client_order_id)
                        if qty is None:
                            return None
                        filled = qty if venue_answer else 0.0
                        return OrderExecution(order=ExchangeOrder(
                            id=f"venue-{client_order_id}", symbol=SYMBOL, side='sell',
                            order_type=OrderType.MARKET, qty=qty, filled_qty=filled,
                            remaining_qty=qty - filled, price=None, stop_price=None,
                            average_fill_price=120.0 if venue_answer else None,
                            status=OrderStatus.FILLED if venue_answer else OrderStatus.CANCELLED,
                            timestamp=0.0, fee=0.0, fee_currency='USDT',
                            client_order_id=client_order_id))

                    b.fetch_order_execution = fetch_order_execution  # type: ignore[attr-defined]
                    ctx2.close()
                    continue
                break
            except _ProcessCrash:
                crashed(ctx2)
        out['all_leg_rows'] = sorted(
            (row.client_order_id, (row.extras or {}).get('leg_state'), row.qty)
            for row in ctx2.iter_orders_in_state_for_run_id('partial_bracket_leg'))
        out['second'] = {
            'legs': _partial_bracket_view(engine2),
            'leg_rows': _partial_bracket_rows(ctx2),
            'tentative': sorted(engine2._cancel_disposition_pending),  # type: ignore[attr-defined]
            'owed': list(engine2._owed_store_writes),  # type: ignore[attr-defined]
            'quarantined': engine2.quarantined,
            'journal': _journal_view(ctx2),
        }
        out['calls'] = {
            'entry': [e.client_order_id('e') for e in b.entry_calls],
            'close': [e.intent.qty for e in b.close_calls],
            'close_coids': [e.client_order_id('c') for e in b.close_calls],
            'cancel': [e.intent.intent_key for e in b.cancel_calls],
        }
        out['accepted_closes'] = accepted_closes
        out['close_sends'] = [(e.intent.pine_id, e.client_order_id('c')) for e in b.close_calls]
        out['writes'] = faulty.writes
        out['write_sites'] = faulty.sites
        out['failed_sql'] = faulty.failed_sql
        ctx2.close()
    return out
