"""A trading broker plugin over a :class:`FileVenue`, for the restart scenarios.

The venue lives in a file, so it goes on while no bot runs. The plugin follows
the authoring contract the way a plugin of a netting venue with resting exit
orders does: every order has a journal row before it is sent, every execution is
journaled together with its delivery record, and the executions of a downtime
are journaled before the startup reconcile reads the position and delivered as
``journaled_before_restart``.

``PYNE_LAB_DIE_AT`` names the point at which the process kills itself. With
``PYNE_LAB_DELIVERY=startup`` the first read of the position fails and the next one
waits for the executions of the downtime, so the engine books them in its startup
reconcile; otherwise they usually wait for the first live bar. With
``PYNE_LAB_ATTACH=1`` a market entry carries the script's stop, which the plugin
takes off once the exit's own stop rests.
"""

import asyncio
import os
import signal
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from pynecore.core.broker.attached_stop import (
    ATTACHED_STOP_FIRED,
    ATTACHED_STOP_SEEN,
    attached_stop_extras,
    attached_stop_of,
    mark_attached_stop,
)
from pynecore.core.broker.exceptions import ExchangeConnectionError
from pynecore.core.broker.idempotency import KIND_CLOSE, KIND_ENTRY, KIND_EXIT_SL, KIND_EXIT_TP
from pynecore.core.broker.models import (
    CANCEL_REASON_VENUE_OCA,
    CANCEL_REASON_VENUE_POSITION_CLEARED,
    CancelDispositionOutcome,
    CancelIntent,
    CapabilityLevel,
    CloseIntent,
    DispatchEnvelope,
    EntryIntent,
    ExchangeCapabilities,
    ExchangeOrder,
    ExchangePosition,
    ExitIntent,
    LegType,
    OrderEvent,
    OrderExecution,
    OrderStatus,
    OrderType,
    VenueTime,
)
from pynecore.core.broker.storage import OrderRow, RunContext
from pynecore.core.plugin.broker import BrokerPlugin
from pynecore.core.plugin.live_provider import LiveProviderConfig
from pynecore.core.syminfo import SymInfo
from pynecore.testing.broker_lab import FileVenue, VenueExecution, WorkingOrder
from pynecore.types.ohlcv import OHLCV
from pynecore.types.strategy import JOURNAL_EXPOSURE_RETIRED_EXTRA_KEY

#: The price every bar stands at; the levels of the exits are around it.
MARK = 100.0
FEE_PER_UNIT = 0.25
_BAR_MS = 1000
_HISTORY_BARS = 20
#: The delivery record of an execution, written with its journal rows.
_EXECUTION_EVENT = "lab_execution"
_EPS = 1e-9

_STATUS = {
    "open": OrderStatus.OPEN,
    "filled": OrderStatus.FILLED,
    "cancelled": OrderStatus.CANCELLED,
}
_TYPE = {"market": OrderType.MARKET, "limit": OrderType.LIMIT, "stop": OrderType.STOP}


@dataclass
class RestartLabConfig(LiveProviderConfig):
    """The venue's file comes from ``PYNE_LAB_VENUE``; nothing is configured."""


def _die_at(point: str) -> None:
    if os.environ.get("PYNE_LAB_DIE_AT") == point:
        os.kill(os.getpid(), signal.SIGKILL)


def _bar(open_ms: int) -> OHLCV:
    return OHLCV(open_ms, MARK, MARK, MARK, MARK, 1.0, is_closed=True)


class RestartLabPlugin(BrokerPlugin[RestartLabConfig]):
    """One-second bars at a standing price, and a venue that outlives the process."""

    Config = RestartLabConfig
    plugin_name = "restart-lab"
    reconnect_delay = 0.01
    max_reconnect_delay = 0.02
    history_publish_lag = 0.05
    fill_report_grace_s = 1.0

    def __init__(self, **kwargs):
        kwargs.setdefault("config", RestartLabConfig())
        super().__init__(**kwargs)
        self._venue = FileVenue(Path(os.environ["PYNE_LAB_VENUE"]), fee_per_unit=FEE_PER_UNIT)
        self._account_id = "restart-lab-account"
        self._legs_apart = os.environ.get("PYNE_LAB_LEGS") == "apart"
        self._attaches = os.environ.get("PYNE_LAB_ATTACH") == "1"
        self._connected = False
        self._last_open_ms = 0
        self._journaled: set[str] = set()
        self._baselined = False
        self._traded = asyncio.Event()
        self._replayed = False
        self._read = False

    # === Data ===

    @classmethod
    def to_tradingview_timeframe(cls, timeframe):
        return timeframe

    @classmethod
    def to_exchange_timeframe(cls, timeframe):
        return timeframe

    def get_list_of_symbols(self, *args, **kwargs):
        return ["LABUSD"]

    def update_symbol_info(self):
        return SymInfo(
            prefix="LAB", description="Restart lab", ticker="LABUSD", currency="USD",
            basecurrency="LAB", period="1S", type="crypto", mintick=0.01, pricescale=100,
            minmove=1, pointvalue=1.0, mincontract=0.5, opening_hours=[], session_starts=[],
            session_ends=[], timezone="UTC",
        )

    def download_ohlcv(self, time_from, time_to, on_progress=None, limit=None, with_extra=False):
        del time_from, limit, with_extra
        end = int(time_to.timestamp()) * _BAR_MS
        self.save_ohlcv_data([_bar(end - n * _BAR_MS) for n in range(_HISTORY_BARS, 0, -1)])
        if on_progress is not None:
            on_progress(time_to)

    async def connect(self):
        self._connected = True

    async def disconnect(self):
        self._connected = False

    @property
    def is_connected(self):
        return self._connected

    async def watch_ohlcv(self, symbol, timeframe):
        del symbol, timeframe
        now = time.time()
        open_ms = max(int(now) * _BAR_MS, self._last_open_ms + _BAR_MS)
        await asyncio.sleep(max(0.0, (open_ms + _BAR_MS) / 1000.0 - now))
        self._last_open_ms = open_ms
        return _bar(open_ms)

    async def backfill_closed_bars(self, symbol, timeframe, since_ms):
        del symbol, timeframe
        now_ms = int(time.time() * 1000)
        return [_bar(ms) for ms in range(since_ms + _BAR_MS, now_ms - _BAR_MS + 1, _BAR_MS)]

    # === Journal ===

    @property
    def _store(self) -> RunContext:
        assert self.store_ctx is not None
        return self.store_ctx

    def _journal_sent(self, envelope: DispatchEnvelope, coid: str, order: WorkingOrder,
                      **fields) -> None:
        store = self._store
        intent = envelope.intent
        attached = intent.attached_stop if isinstance(intent, EntryIntent) else None
        store.release_inherited_dispatch(coid)
        store.reopen_order(coid)
        store.upsert_order(
            coid, symbol="LABUSD", side=order.side, qty=order.qty, filled_qty=0.0,
            state="submitted", intent_key=intent.intent_key,
            extras=attached_stop_extras(attached), **fields)

    def _journal_landed(self, order: WorkingOrder) -> None:
        coid = str(order.client_id)
        self._store.upsert_order(coid, exchange_order_id=order.id, state="confirmed")
        self._store.add_ref(coid, "order_id", order.id)

    def _retire(self, side: str, qty: float, from_entry: str | None) -> None:
        """Take an exit's execution off the entry rows, its own entry's first."""
        rows = [row for row in self._store.iter_live_orders()
                if row.side != side and row.from_entry is None and row.filled_qty > 0.0]
        rows.sort(key=lambda row: (row.pine_entry_id != from_entry, row.created_ts_ms))
        for row in rows:
            extras = dict(row.extras or {})
            retired = float(extras.get(JOURNAL_EXPOSURE_RETIRED_EXTRA_KEY) or 0.0)
            taken = min(qty, row.filled_qty - retired)
            if taken <= _EPS:
                continue
            qty -= taken
            extras[JOURNAL_EXPOSURE_RETIRED_EXTRA_KEY] = retired + taken
            self._store.upsert_order(row.client_order_id, extras=extras)
            if retired + taken >= row.qty - _EPS:
                self._store.close_order(row.client_order_id)

    def _journal_execution(self, execution: VenueExecution, order: WorkingOrder) -> dict:
        row = (self._store.get_order_for_run_id(execution.client_id)
               if execution.client_id is not None else None)
        leg = LegType.ENTRY
        if execution.client_id is None or order.reduce_only:
            leg = {"limit": LegType.TAKE_PROFIT, "stop": LegType.STOP_LOSS}.get(
                order.kind, LegType.CLOSE)
        record = {
            "execution": execution.id, "leg": leg.value,
            "pine_id": row.pine_entry_id if row is not None else None,
            "from_entry": row.from_entry if row is not None else None,
        }
        if order.parent is not None:
            carrier = self._store.find_by_ref("order_id", order.parent)
            assert carrier is not None
            carried = attached_stop_of(carrier)
            assert carried is not None
            record["pine_id"] = carried.stop.exit_id
            record["from_entry"] = carrier.pine_entry_id
            mark_attached_stop(self._store, carrier, ATTACHED_STOP_FIRED)
        if leg is LegType.ENTRY:
            assert row is not None
            self._store.upsert_order(row.client_order_id, exchange_order_id=order.id,
                                     state="confirmed", filled_qty=row.filled_qty + execution.qty)
            mark_attached_stop(self._store, row, ATTACHED_STOP_SEEN)
        else:
            self._retire(execution.side, execution.qty, record["from_entry"])
            if row is not None and order.status == "filled":
                self._store.upsert_order(row.client_order_id, exchange_order_id=order.id,
                                         state="confirmed", filled_qty=order.qty)
                self._store.close_order(row.client_order_id)
        self._store.log_event(_EXECUTION_EVENT, client_order_id=execution.client_id,
                              exchange_order_id=order.id, payload=record)
        return record

    def _journal_venue(self) -> list[OrderEvent]:
        """Journal what the venue did since the last look, and say it in events."""
        events: list[OrderEvent] = []
        orders = {order.id: order for order in self._venue.orders()}
        with self._store.transaction():
            for execution in self._venue.executions():
                if execution.id not in self._journaled:
                    record = self._journal_execution(execution, orders[execution.order_id])
                    events.append(self._fill_event(execution, orders[execution.order_id], record))
            flat = self._venue.position == 0.0
            for row in list(self._store.iter_live_orders()):
                order = orders.get(str(row.exchange_order_id))
                if order is not None and order.cancelled_by == "venue":
                    self._store.close_order(row.client_order_id)
                    events.append(self._order_event(
                        order, row, "cancelled",
                        CANCEL_REASON_VENUE_POSITION_CLEARED if flat else CANCEL_REASON_VENUE_OCA))
        self._journaled.update(str(event.fill_id) for event in events if event.fill_id)
        return events

    def _baseline(self) -> None:
        """Bring the journal up to the venue before the engine reads the position."""
        if self._baselined:
            return
        self._baselined = True
        self._journaled = {str(payload["execution"]) for *_ids, payload
                           in self._store.iter_events_by_kind_for_run_id(_EXECUTION_EVENT)}
        landed = {order.client_id: order for order in self._venue.orders()}
        for row in list(self._store.iter_live_orders()):
            if row.state == "submitted":
                order = landed.get(row.client_order_id)
                if order is not None:
                    self._journal_landed(order)
                else:
                    self._store.set_order_state(row.client_order_id, "rejected")
                    self._store.close_order(row.client_order_id)
        self._journal_venue()

    def _inherited(self) -> list[OrderEvent]:
        """The journaled executions the engine never took."""
        orders = {order.id: order for order in self._venue.orders()}
        executions = {execution.id: execution for execution in self._venue.executions()}
        events: list[OrderEvent] = []
        for *_ids, payload in self._store.iter_events_by_kind_for_run_id(_EXECUTION_EVENT):
            execution = executions[payload["execution"]]
            if not self._store.fill_delivered(execution.id):
                events.append(self._fill_event(
                    execution, orders[execution.order_id], payload, inherited=True))
        return events

    # === Events ===

    @staticmethod
    def _exchange_order(order: WorkingOrder) -> ExchangeOrder:
        return ExchangeOrder(
            id=order.id, symbol="LABUSD", side=order.side, order_type=_TYPE[order.kind],
            qty=order.qty, filled_qty=order.filled, remaining_qty=order.remaining,
            price=order.price if order.kind == "limit" else None,
            stop_price=order.price if order.kind == "stop" else None,
            average_fill_price=None, status=_STATUS[order.status], timestamp=order.ts_ms / 1000.0,
            fee=order.filled * FEE_PER_UNIT, fee_currency="USD", reduce_only=order.reduce_only,
            client_order_id=order.client_id,
        )

    def _fill_event(self, execution: VenueExecution, order: WorkingOrder, record: dict, *,
                    inherited: bool = False) -> OrderEvent:
        return OrderEvent(
            order=self._exchange_order(order),
            event_type="filled" if order.status == "filled" else "partial",
            fill_price=execution.price, fill_qty=execution.qty,
            journal_fill_qty=execution.qty, timestamp=execution.ts_ms / 1000.0,
            pine_id=record["pine_id"], from_entry=record["from_entry"],
            leg_type=LegType(record["leg"]), fee=execution.fee, fee_currency="USD",
            fill_id=execution.id, journaled_before_restart=inherited,
        )

    def _order_event(self, order: WorkingOrder, row: OrderRow, kind: str,
                     reason: str) -> OrderEvent:
        return OrderEvent(
            order=self._exchange_order(order), event_type=kind, fill_price=None, fill_qty=None,
            timestamp=time.time(), pine_id=row.pine_entry_id, from_entry=row.from_entry,
            leg_type=LegType.TAKE_PROFIT if order.kind == "limit" else LegType.STOP_LOSS,
            cancel_reason=reason,
        )

    async def watch_orders(self) -> AsyncIterator[OrderEvent]:
        self._baseline()
        events = self._inherited()
        while True:
            for event in events:
                yield event
                if (event.fill_id is not None and event.pine_id is None
                        and event.order.client_order_id is None):
                    self.report_external_intervention(
                        "somebody else traded the bot's position", {"order": event.order.id},
                        exchange_order_id=event.order.id,
                        changed_at_ms=int(event.timestamp * 1000))
            self._replayed = True
            await self._traded.wait()
            self._traded.clear()
            events = self._journal_venue()
            if events:
                _die_at("fill_journaled")

    # === Orders ===

    async def _execute_market(self, envelope: DispatchEnvelope, order: WorkingOrder,
                              **fields) -> WorkingOrder:
        self.ensure_venue_writes_allowed(f"order {order.client_id}")
        self._journal_sent(envelope, str(order.client_id), order, **fields)
        placed = self._venue.place([order])[0]
        self._venue.execute(placed.id, MARK + 0.01 * len(self._venue.executions()))
        _die_at("entry_sent" if not order.reduce_only else "close_sent")
        self._journal_landed(placed)
        self._traded.set()
        return next(held for held in self._venue.orders() if held.id == placed.id)

    async def execute_entry(self, envelope):
        intent = envelope.intent
        assert isinstance(intent, EntryIntent)
        placed = await self._execute_market(
            envelope, WorkingOrder(id="", client_id=envelope.client_order_id(KIND_ENTRY),
                                   side=intent.side, qty=intent.qty, kind="market",
                                   stop=(intent.attached_stop.level
                                         if intent.attached_stop is not None else None)),
            pine_entry_id=intent.pine_id)
        return [self._exchange_order(placed)]

    async def execute_exit(self, envelope):
        self.ensure_venue_writes_allowed("exit")
        intent = envelope.intent
        assert isinstance(intent, ExitIntent)
        group = envelope.client_order_id(KIND_EXIT_SL)
        orders = [WorkingOrder(id="", client_id=envelope.client_order_id(kind), side=intent.side,
                               qty=intent.qty, kind=name, price=price, reduce_only=True,
                               group=group)
                  for kind, name, price in ((KIND_EXIT_TP, "limit", intent.tp_price),
                                            (KIND_EXIT_SL, "stop", intent.sl_price))
                  if price is not None]
        placed: list[WorkingOrder] = []
        for sent in ([[order] for order in orders] if self._legs_apart else [orders]):
            with self._store.transaction():
                for order in sent:
                    self._journal_sent(envelope, str(order.client_id), order,
                                       from_entry=intent.from_entry, pine_entry_id=intent.pine_id)
            placed += self._venue.place(sent)
            if len(placed) < len(orders):
                _die_at("take_profit_sent")
        _die_at("exit_sent")
        for order in placed:
            self._journal_landed(order)
        if intent.sl_price is not None:
            for row in list(self._store.iter_live_orders()):
                if row.pine_entry_id == intent.from_entry and attached_stop_of(row) is not None:
                    self._venue.drop_carried_stop(row.client_order_id)
        return [self._exchange_order(order) for order in placed]

    async def clear_attached_stop(self, client_order_id):
        self.ensure_venue_writes_allowed("attached stop")
        self._venue.drop_carried_stop(client_order_id)
        return True

    async def execute_close(self, envelope):
        intent = envelope.intent
        assert isinstance(intent, CloseIntent)
        placed = await self._execute_market(
            envelope, WorkingOrder(id="", client_id=envelope.client_order_id(KIND_CLOSE),
                                   side=intent.side, qty=intent.qty, kind="market",
                                   reduce_only=True),
            pine_entry_id=intent.pine_id, from_entry=intent.target_entry_id or "")
        return self._exchange_order(placed)

    async def execute_cancel(self, envelope):
        self.ensure_venue_writes_allowed("cancel")
        intent = envelope.intent
        assert isinstance(intent, CancelIntent)
        rows = [row.client_order_id for row in self._store.iter_live_orders()
                if row.pine_entry_id == intent.pine_id and row.from_entry == intent.from_entry]
        for coid in self._venue.cancel(rows):
            self._store.close_order(coid)
        return True

    async def execute_cancel_with_outcome(self, envelope):
        await self.execute_cancel(envelope)
        return CancelDispositionOutcome.CANCEL_CONFIRMED

    # === State ===

    async def get_open_orders(self, symbol=None):
        del symbol
        return [self._exchange_order(order) for order in self._venue.open_orders()
                if order.client_id is not None]

    async def get_position(self, symbol):
        self._baseline()
        if os.environ.get("PYNE_LAB_DIE_AT") == "startup_reconcile":
            raise RuntimeError("lab: the startup reconcile fails")
        first_read, self._read = not self._read, True
        if os.environ.get("PYNE_LAB_DELIVERY") == "startup" and (first_read or not self._replayed):
            # The engine drains its events before it reads the position, so only
            # a repeated read finds them all.
            raise ExchangeConnectionError("lab: the executions of the downtime are on their way")
        size = self._venue.position
        if size == 0.0:
            return None
        entry_price = self._venue.entry_price
        return ExchangePosition(
            symbol=symbol, side="long" if size > 0.0 else "short", size=abs(size),
            entry_price=entry_price, unrealized_pnl=(MARK - entry_price) * size,
            liquidation_price=None, leverage=1.0, margin_mode="cross",
        )

    async def get_balance(self):
        return {"USD": 1_000_000.0}

    async def fetch_order_execution(self, order_id, client_order_id):
        order = next((order for order in self._venue.orders()
                      if order_id == order.id or client_order_id == order.client_id), None)
        if order is None:
            return OrderExecution(order=None)
        records = {payload["execution"]: payload for *_ids, payload
                   in self._store.iter_events_by_kind_for_run_id(_EXECUTION_EVENT)}
        return OrderExecution(order=self._exchange_order(order), fills=tuple(
            self._fill_event(execution, order, records[execution.id])
            for execution in self._venue.executions()
            if execution.order_id == order.id and execution.id in records))

    async def fetch_venue_time(self):
        return VenueTime(server_ms=int(time.time() * 1000))

    def get_capabilities(self):
        return ExchangeCapabilities(
            stop_order=CapabilityLevel.NATIVE,
            tp_sl_bracket=(CapabilityLevel.SOFTWARE if self._legs_apart
                           else CapabilityLevel.NATIVE),
            partial_qty_bracket_exit=CapabilityLevel.NATIVE,
            partial_qty_bracket_exit_pyramiding=CapabilityLevel.NATIVE,
            oca_cancel=CapabilityLevel.NATIVE,
            amend_order=CapabilityLevel.SOFTWARE,
            cancel_all=CapabilityLevel.SOFTWARE,
            reduce_only=CapabilityLevel.NATIVE,
            watch_orders=CapabilityLevel.NATIVE,
            fetch_position=CapabilityLevel.NATIVE,
            idempotency=CapabilityLevel.SOFTWARE,
            short_selling=CapabilityLevel.NATIVE,
            market_entry_stop=(CapabilityLevel.PARTIAL_NATIVE if self._attaches
                               else CapabilityLevel.UNSUPPORTED),
        )
