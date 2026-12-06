"""
Shared engine, broker and fill fixtures of the cancel-tentative and fill-evidence tests
"""
import dataclasses
from dataclasses import dataclass, field
from typing import Any

from pynecore.core.broker.models import (
    CANCEL_REASON_VENUE_POSITION_CLEARED,
    BrokerEvent,
    CancelDispositionOutcome,
    CapabilityLevel,
    DispatchEnvelope,
    EntryIntent,
    ExchangeCapabilities,
    ExchangeOrder,
    ExchangePosition,
    OrderStatus,
    OrderType,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.software_partial_bracket_engine import PartialBracketLeg
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.store_helpers import LEG_KIND_TP_PARTIAL, LEG_STATE_PENDING_ENTRY
from pynecore.core.broker.sync_engine import OrderSyncEngine


SYMBOL = "BTCUSDT"
# 4 alphanumeric chars — the COID builder validates the tag shape once a
# store-backed test journals a cancel COID (idempotency.build_client_order_id).
RUN_TAG = "ct27"
BAR_TS = 1_700_000_000_000


# === Engine-isolated leg fixtures =====================================


def _mk_leg(
        *,
        coid: str = 'leg-1',
        pine_id: str = 'exit_tp',
        from_entry: str = 'parent',
        leg_kind: str = LEG_KIND_TP_PARTIAL,
        leg_state: str = LEG_STATE_PENDING_ENTRY,
        side: str = 'sell',
        trigger_level: float | None = 110.0,
) -> PartialBracketLeg:
    """Build a minimal :class:`PartialBracketLeg` for engine tests."""
    intent_key = f"{pine_id}\x00{from_entry}"
    return PartialBracketLeg(
        coid=coid,
        symbol=SYMBOL,
        pine_id=pine_id,
        from_entry=from_entry,
        leg_kind=leg_kind,
        leg_state=leg_state,
        side=side,
        qty=1.0,
        intent_key=intent_key,
        parent_pine_entry_id=from_entry,
        parent_entry_dispatch_ref='parent-coid',
        intent_partial_qty=1.0,
        trigger_level=trigger_level,
    )


# === Sync-engine integration: mock broker ==============================


@dataclass
class _MockBroker:
    """Minimal stand-in for :class:`~pynecore.core.plugin.broker.BrokerPlugin`.

    It exercises only the cancel pathway and the partial-qty-bracket SOFTWARE capability.

    Distinct knobs control the original ``execute_cancel`` (which can
    raise :class:`~pynecore.core.broker.exceptions.OrderDispositionUnknownError`) and the new
    ``execute_cancel_with_outcome`` (which returns a normalized
    :class:`CancelDispositionOutcome`). Tests configure each independently
    so the cancel-tentative entry path and the reconcile resolution path
    can be exercised in isolation.
    """
    client_order_id_max_len = 30  # BrokerPlugin contract attribute
    raise_on_cancel: list[Exception] = field(default_factory=list)
    cancel_returns: list[bool] = field(default_factory=list)
    cancel_outcomes: list[CancelDispositionOutcome] = field(default_factory=list)
    raise_on_cancel_with_outcome: list[Exception] = field(default_factory=list)
    cancel_with_outcome_calls: list[DispatchEnvelope] = field(default_factory=list)
    cancel_calls: list[DispatchEnvelope] = field(default_factory=list)
    capabilities: ExchangeCapabilities = field(default_factory=lambda: ExchangeCapabilities(
        partial_qty_bracket_exit=CapabilityLevel.SOFTWARE,
    ))
    on_unexpected_cancel: str = "stop"

    def get_capabilities(self) -> ExchangeCapabilities:
        return self.capabilities

    async def execute_cancel(self, envelope: DispatchEnvelope) -> bool:
        self.cancel_calls.append(envelope)
        if self.raise_on_cancel:
            raise self.raise_on_cancel.pop(0)
        if self.cancel_returns:
            return self.cancel_returns.pop(0)
        return True

    async def execute_cancel_with_outcome(
            self, envelope: DispatchEnvelope,
    ) -> CancelDispositionOutcome:
        self.cancel_with_outcome_calls.append(envelope)
        if self.raise_on_cancel_with_outcome:
            raise self.raise_on_cancel_with_outcome.pop(0)
        if self.cancel_outcomes:
            return self.cancel_outcomes.pop(0)
        return CancelDispositionOutcome.UNKNOWN

    async def get_position(self, symbol: str) -> ExchangePosition | None:
        return None

    # The cancel-tentative tests never call entry/exit/close — provide
    # only the surface the reconcile path touches.
    async def get_open_orders(self, symbol: str | None = None):
        return []

    def watch_orders(self):
        async def _gen():
            # The dead yield only makes _gen an async generator
            # noinspection PyUnreachableCode
            if False:
                yield  # pragma: no cover — empty stream
        return _gen()


def _mk_engine(
        broker: _MockBroker,
        events: list[BrokerEvent] | None = None,
        cancel_tentative_stale_grace_s: float = 10.0,
        store_ctx=None,
) -> OrderSyncEngine:
    pos = BrokerPosition()
    return OrderSyncEngine(
        broker=broker,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        mintick=1.0,
        broker_event_sink=(events.append if events is not None else None),
        cancel_tentative_stale_grace_s=cancel_tentative_stale_grace_s,
        store_ctx=store_ctx,
    )


def _run_identity() -> RunIdentity:
    return RunIdentity(
        strategy_id="t027", symbol=SYMBOL, timeframe="60",
        account_id="testbroker-demo", label=None,
    )


def _seed_parent_intent_and_leg(
        engine: OrderSyncEngine,
        *,
        intent_key: str = 'parent',
        with_leg: bool = True,
) -> EntryIntent:
    """Populate the engine state as if a parent EntryIntent had been
    dispatched and its partial brackets were registered. Returns the
    seeded EntryIntent so tests can pass it back into the engine
    internals. ``with_leg=False`` seeds the structural corner the
    parent-level journal persistence exists for: an entry with NO
    partial-bracket legs, where the shadow map alone guards the key."""
    intent = EntryIntent(
        pine_id=intent_key,
        symbol=SYMBOL,
        side='buy',
        qty=1.0,
        order_type=OrderType.MARKET,
    )
    engine._active_intents[intent.intent_key] = intent
    engine._order_mapping[intent.intent_key] = ['xchg-parent']
    envelope = DispatchEnvelope(
        intent=intent,
        run_tag=RUN_TAG,
        bar_ts_ms=BAR_TS,
        retry_seq=0,
    )
    engine._envelopes[intent.intent_key] = envelope
    if with_leg:
        leg = _mk_leg(from_entry=intent.intent_key)
        engine._partial_bracket_engine.register_leg(leg)
    engine._current_bar_ts_ms = BAR_TS
    return intent


def _ct_order_event(
        event_type: str, *, filled_qty: float, fill_qty: float | None,
        fill_id: str | None = None,
):
    """An event of the tentative parent ``xchg-parent`` (a 1-unit buy)."""
    from pynecore.core.broker.models import (
        ExchangeOrder, LegType, OrderEvent, OrderStatus,
    )
    status = {
        'cancelled': OrderStatus.CANCELLED, 'partial': OrderStatus.PARTIALLY_FILLED,
    }[event_type]
    order = ExchangeOrder(
        id='xchg-parent', symbol=SYMBOL, side='buy', order_type=OrderType.MARKET,
        qty=1.0, filled_qty=filled_qty, remaining_qty=1.0 - filled_qty,
        price=None, stop_price=None,
        average_fill_price=100.0 if filled_qty > 0.0 else None,
        status=status, timestamp=BAR_TS / 1000.0, fee=0.0, fee_currency='USDT',
    )
    return OrderEvent(
        order=order, event_type=event_type,
        fill_price=100.0 if fill_qty else None, fill_qty=fill_qty,
        timestamp=BAR_TS / 1000.0, pine_id='parent', leg_type=LegType.ENTRY,
        fill_id=fill_id, journal_fill_qty=fill_qty,
    )


def _ct_unknown_execution(event):
    """``event`` with an executed quantity the venue did not report."""
    import dataclasses
    return dataclasses.replace(
        event, order=dataclasses.replace(event.order, filled_qty_known=False))


def _hold_positive_terminal(event_type: str = 'cancelled'):
    """The venue's terminal event of ``xchg-parent`` reporting 0.4 of 1.0 executed."""
    event = dataclasses.replace(
        _ct_order_event('cancelled', filled_qty=0.4, fill_qty=None),
        cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)
    if event_type == 'rejected':
        event = dataclasses.replace(
            event, event_type='rejected', cancel_reason=None,
            order=dataclasses.replace(event.order, status=OrderStatus.REJECTED))
    return event


#: A sibling venue order of the entry, mapped next to the held one, whose
#: fills the book took in up to more than the held order reports executed.
_MATRIX_SIBLING_ORDER = 'xchg-sib'


def _matrix_sibling_event(event_type: str, *, filled_qty: float, fill_qty: float | None,
                          fill_id: str | None = None):
    """An event of the sibling order :data:`_MATRIX_SIBLING_ORDER` of the entry."""
    event = _ct_order_event(event_type, filled_qty=filled_qty, fill_qty=fill_qty,
                            fill_id=fill_id)
    if event_type == 'cancelled':
        event = dataclasses.replace(event, cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)
    return dataclasses.replace(event, order=dataclasses.replace(event.order,
                                                                id=_MATRIX_SIBLING_ORDER))


class _ReversalBroker(_MockBroker):
    """A mock broker that also places entries and closes, recording each placement."""

    def __init__(self) -> None:
        super().__init__(capabilities=ExchangeCapabilities(
            partial_qty_bracket_exit=CapabilityLevel.SOFTWARE,
            short_selling=CapabilityLevel.NATIVE))
        self.placed: list[tuple[str, Any]] = []

    @staticmethod
    def _order(order_id: str, intent) -> object:
        from pynecore.core.broker.models import ExchangeOrder
        return ExchangeOrder(
            id=order_id, symbol=SYMBOL, side=intent.side, order_type=OrderType.MARKET,
            qty=intent.qty, filled_qty=0.0, remaining_qty=intent.qty, price=None,
            stop_price=None, average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=BAR_TS / 1000.0, fee=0.0, fee_currency='USDT')

    async def execute_entry(self, envelope: DispatchEnvelope):
        self.placed.append(('entry', envelope.intent))
        return [self._order(f"xchg-{envelope.intent.pine_id}", envelope.intent)]

    async def execute_close(self, envelope: DispatchEnvelope):
        self.placed.append(('close', envelope.intent))
        return self._order('xchg-close', envelope.intent)


def _reversal_fill(order_id: str, pine_id: str, side: str, qty: float, fill_id: str,
                   leg_type=None):
    from pynecore.core.broker.models import ExchangeOrder, LegType, OrderEvent
    order = ExchangeOrder(
        id=order_id, symbol=SYMBOL, side=side, order_type=OrderType.MARKET, qty=qty,
        filled_qty=qty, remaining_qty=0.0, price=None, stop_price=None,
        average_fill_price=100.0, status=OrderStatus.FILLED, timestamp=BAR_TS / 1000.0,
        fee=0.0, fee_currency='USDT')
    return OrderEvent(
        order=order, event_type='filled', fill_price=100.0, fill_qty=qty,
        timestamp=BAR_TS / 1000.0, pine_id=pine_id, leg_type=leg_type or LegType.ENTRY,
        fill_id=fill_id, journal_fill_qty=qty)


class _HeldCloseBroker(_ReversalBroker):
    """A venue that keeps its own position: 0.4 long of the held order, closes reduce-only.

    Netting by default (``get_position``, ``execute_close`` reduces the venue
    position by the close's quantity, never past flat); ``hedging`` exposes
    the venue as one leg per opened order through a position port instead.
    """

    def __init__(self, *, hedging: bool = False, supports: bool = True) -> None:
        super().__init__()
        self.supports_held_execution_close = supports
        self.position_port = self if hedging else None
        self.read_error: Exception | None = None
        self.close_error: Exception | None = None
        #: The venue's legs: leg id -> (side, qty, entry id).
        self.legs: dict[str, tuple[str, float, str | None]] = {}
        self.closed_legs: list[tuple[str, float]] = []
        self.placed_legs: list[float] = []
        self.position_reads = 0
        #: The venue's answers to ``fetch_order_execution``, in order (the last
        #: one repeats); empty: the plugin cannot read an order's execution.
        self.executions: list[Any] = []
        self.execution_reads: list[tuple[str | None, str | None]] = []

    async def fetch_order_execution(self, order_id, client_order_id):
        self.execution_reads.append((order_id, client_order_id))
        if not self.executions:
            raise NotImplementedError
        answer = self.executions[0] if len(self.executions) == 1 else self.executions.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    @property
    def venue(self) -> float:
        return round(sum(qty if side == 'buy' else -qty
                         for side, qty, _entry in self.legs.values()), 12)

    def hold(self, qty: float) -> None:
        """The venue holds ``qty`` long of the held order."""
        self.legs = {'L1': ('buy', qty, 'parent')}

    def _reduce(self, side: str, qty: float) -> float:
        """Reduce the venue position by ``qty`` closing ``side``; what executed."""
        remaining = qty
        for leg_id, (leg_side, leg_qty, entry) in list(self.legs.items()):
            if leg_side == side or remaining <= 1e-12:
                continue
            part = min(leg_qty, remaining)
            remaining = round(remaining - part, 12)
            if leg_qty - part <= 1e-12:
                del self.legs[leg_id]
            else:
                self.legs[leg_id] = (leg_side, round(leg_qty - part, 12), entry)
        return round(qty - remaining, 12)

    async def get_position(self, symbol: str) -> ExchangePosition | None:
        self.position_reads += 1
        if self.read_error is not None:
            raise self.read_error
        venue = self.venue
        if abs(venue) <= 1e-12:
            return None
        return ExchangePosition(
            symbol=SYMBOL, side='long' if venue > 0.0 else 'short', size=abs(venue),
            entry_price=100.0, unrealized_pnl=0.0, liquidation_price=None, leverage=1.0,
            margin_mode='cross')

    async def execute_entry(self, envelope: DispatchEnvelope):
        intent = envelope.intent
        self.legs[f"E{len(self.legs) + 1}"] = (intent.side, intent.qty, intent.pine_id)
        return await super().execute_entry(envelope)

    async def execute_close(self, envelope: DispatchEnvelope):
        self.placed.append(('close', envelope.intent))
        if self.close_error is not None:
            raise self.close_error
        self._reduce(envelope.intent.side, envelope.intent.qty)
        return self._order('xchg-close', envelope.intent)

    # --- PositionPort surface (active with ``hedging=True``)

    async def fetch_raw_positions(self, symbol: str):
        from pynecore.core.broker.models import PositionLeg
        self.position_reads += 1
        if self.read_error is not None:
            raise self.read_error
        return [PositionLeg(leg_id=leg_id, symbol=SYMBOL, side=side, qty=qty,
                            entry_price=100.0, open_time=float(index), unrealized_pnl=0.0,
                            entry_id=entry)
                for index, (leg_id, (side, qty, entry)) in enumerate(self.legs.items())]

    async def get_volume_quantizer(self, symbol: str):
        return lambda units: int(round(units * 100))

    async def close_leg(self, symbol: str, leg_id: str, volume: int, coid: str) -> None:
        qty = volume / 100
        self.closed_legs.append((leg_id, qty))
        side, leg_qty, entry = self.legs[leg_id]
        if leg_qty - qty <= 1e-12:
            del self.legs[leg_id]
        else:
            self.legs[leg_id] = (side, round(leg_qty - qty, 12), entry)

    async def close_leg_executed(self, symbol, leg_id, coids, since_ms):
        return 0

    async def reject_out_of_range(self, envelope, qty):
        return None

    async def place_leg(self, envelope, qty):
        self.placed_legs.append(qty)
        intent = envelope.intent
        self.legs[f"P{len(self.placed_legs)}"] = (intent.side, qty, intent.pine_id)
        return [self._order(f"xchg-{intent.pine_id}", intent)]


def _venue_parent(status: OrderStatus, filled: float, *, avg: float | None = 100.5,
                  fee: float = 0.04):
    """The venue's record of the held order ``xchg-parent`` (a 1-unit buy), read again."""
    return ExchangeOrder(
        id='xchg-parent', symbol=SYMBOL, side='buy', order_type=OrderType.MARKET,
        qty=1.0, filled_qty=filled, remaining_qty=round(1.0 - filled, 12), price=None,
        stop_price=None, average_fill_price=avg if filled > 0.0 else None, status=status,
        timestamp=BAR_TS / 1000.0, fee=fee, fee_currency='USDT')


def _recover(engine: OrderSyncEngine, now_ms: int) -> None:
    """One reconcile pass of the recovery: read, drain what it queued, resolve the causes."""
    engine._recover_held_executions(now_ms=now_ms)
    engine.apply_async_events()
    engine._resolve_entry_block_causes(now_ms=now_ms)
