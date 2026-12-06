"""
Shared harness of the order sync engine tests.

A :class:`MockBroker` implements just the async surface the engine uses,
recording every call so assertions can check which intent ended up where.
"""
from dataclasses import dataclass, field, replace
from typing import Any

from pynecore.core.broker.exceptions import (
    BracketAttachAfterFillRejectedError,
    ExchangeConnectionError,
    ExchangeOrderRejectedError,
    ExchangeRateLimitError,
    OrderDispositionUnknownError,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.models import (
    BrokerEvent,
    CapabilityLevel,
    CloseIntent,
    DispatchEnvelope,
    ExchangeOrder,
    ExchangePosition,
    ExchangeCapabilities,
    ExitIntent,
    OcaPartialFillPolicy,
    OrderEvent,
    OrderStatus,
    OrderType,
    LegType,
    PositionLeg,
    Quote,
)
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.lib.strategy import (
    Order,
    Trade,
    _order_type_entry,
    _order_type_close,
    _order_type_normal,
)
from pynecore.core.broker.store_helpers import create_bracket_ownership_row


SYMBOL = "BTCUSDT"
RUN_TAG = "test"
BAR_TS = 1_700_000_000_000


# === Mock broker ===


@dataclass
class MockBroker:
    """Duck-typed stand-in for :class:`BrokerPlugin`. Records all calls.

    Each call captures the full :class:`DispatchEnvelope` the sync engine
    sends so tests can inspect both the wrapped intent and the allocated
    ``client_order_id``.
    """
    client_order_id_max_len = 30  # BrokerPlugin contract attribute
    on_unexpected_cancel = "stop"  # BrokerPlugin contract attribute
    fill_report_grace_s: float | None = None  # BrokerPlugin contract attribute
    entry_calls: list[DispatchEnvelope] = field(default_factory=list)
    exit_calls: list[DispatchEnvelope] = field(default_factory=list)
    close_calls: list[DispatchEnvelope] = field(default_factory=list)
    cancel_calls: list[DispatchEnvelope] = field(default_factory=list)
    modify_entry_calls: list[tuple[DispatchEnvelope, DispatchEnvelope]] = field(
        default_factory=list,
    )
    modify_exit_calls: list[tuple[DispatchEnvelope, DispatchEnvelope]] = field(
        default_factory=list,
    )
    open_orders: list[ExchangeOrder] = field(default_factory=list)
    position: ExchangePosition | None = None
    streamed_events: list[OrderEvent] = field(default_factory=list)
    watch_orders_impl: str = "generator"  # "generator" | "not_implemented"
    #: Mint a SOFTWARE bracket as two venue legs (TP, SL) per ``execute_exit``.
    two_leg_exits: bool = False
    raise_on_next_entry: Exception | None = None
    # Persistent entry-reject hook: unlike ``raise_on_next_entry`` (fires once
    # then clears), this raises on EVERY ``execute_entry`` until reset, to prove
    # the engine's bounded reject-retry cap terminalizes a permanently doomed
    # entry instead of hammering the venue every tick.
    always_raise_on_entry: Exception | None = None
    raise_on_next_exit: Exception | None = None
    # Persistent exit-reject hook (see ``always_raise_on_entry``): raises on EVERY
    # ``execute_exit`` until reset, to drive the second refusal of a protective
    # exit inside one dispatch.
    always_raise_on_exit: Exception | None = None
    raise_on_next_close: Exception | None = None
    raise_on_next_modify_entry: Exception | None = None
    raise_on_next_modify_exit: Exception | None = None
    raise_on_next_cancel: Exception | None = None
    false_on_next_cancel: bool = False
    raise_on_next_get_open_orders: Exception | None = None
    raise_on_next_get_position: Exception | None = None
    #: Entry ids the plugin reports a fill recovery for
    #: (:meth:`fill_recovery_pending`), and an error the port raises instead.
    recovering_entry_ids: set[str] = field(default_factory=set)
    fill_recovery_error: Exception | None = None
    #: Number of ``get_position`` reads that actually reached the broker. Used to
    #: prove a rate-limit backoff parks the read locally instead of issuing it.
    get_position_calls: int = 0
    # The mock emulates a margin-style venue (shorts and reversals are the
    # bread and butter of the engine tests) — declare short_selling so the
    # projected-position gate stays out of the way; the dedicated short-gate
    # tests override capabilities with the spot default (UNSUPPORTED).
    capabilities: ExchangeCapabilities = field(
        default_factory=lambda: ExchangeCapabilities(
            short_selling=CapabilityLevel.NATIVE,
        ),
    )
    _next_id: int = 0
    # One-way emulation (hedging): set ``position_port = self`` + canned
    # ``raw_legs`` to drive the engine through the core OneWayEmulator.
    position_port: Any = None
    raw_legs: list[PositionLeg] = field(default_factory=list)
    close_leg_calls: list[tuple[str, int]] = field(default_factory=list)
    place_leg_calls: list[float] = field(default_factory=list)
    amend_calls: list[tuple[str, float | None, float | None]] = field(
        default_factory=list,
    )
    # Number of upcoming ``amend_bracket`` calls that raise
    # ``OrderDispositionUnknownError`` (ambiguous timeout) before succeeding.
    fail_amend_unknown_count: int = 0
    # What each leg holds at the venue: the levels of the last confirmed amend.
    leg_brackets: dict = field(default_factory=dict)
    # ``leg_id`` whose ``amend_bracket`` raises ``ExchangeConnectionError`` (a
    # dropped link mid round-trip); ``None`` disables the hook.
    fail_amend_conn_leg: str | None = None
    #: The venue's fresh quote (:meth:`get_quote`); ``None`` = unknown.
    quote: Quote | None = None

    def get_capabilities(self) -> ExchangeCapabilities:
        return self.capabilities

    async def get_quote(self, symbol: str) -> Quote | None:
        return self.quote

    def _mk_order(self, envelope: DispatchEnvelope, kind: str) -> ExchangeOrder:
        self._next_id += 1
        intent = envelope.intent
        return ExchangeOrder(
            id=f"xchg-{self._next_id}",
            symbol=getattr(intent, 'symbol', SYMBOL),
            side=getattr(intent, 'side', 'buy'),
            order_type=OrderType.MARKET,
            qty=getattr(intent, 'qty', 0.0),
            filled_qty=0.0,
            remaining_qty=getattr(intent, 'qty', 0.0),
            price=None,
            stop_price=None,
            average_fill_price=None,
            status=OrderStatus.OPEN,
            timestamp=0.0,
            fee=0.0,
            fee_currency="",
            client_order_id=envelope.client_order_id(kind),
        )

    async def execute_entry(self, envelope):
        self.entry_calls.append(envelope)
        if self.always_raise_on_entry is not None:
            raise self.always_raise_on_entry
        if self.raise_on_next_entry is not None:
            err = self.raise_on_next_entry
            self.raise_on_next_entry = None
            raise err
        return [self._mk_order(envelope, 'e')]

    async def execute_exit(self, envelope):
        self.exit_calls.append(envelope)
        if self.always_raise_on_exit is not None:
            raise self.always_raise_on_exit
        if self.raise_on_next_exit is not None:
            err = self.raise_on_next_exit
            self.raise_on_next_exit = None
            raise err
        if self.two_leg_exits:
            return [self._mk_order(envelope, 't'), self._mk_order(envelope, 's')]
        return [self._mk_order(envelope, 't')]

    async def execute_close(self, envelope):
        self.close_calls.append(envelope)
        if self.raise_on_next_close is not None:
            err = self.raise_on_next_close
            self.raise_on_next_close = None
            raise err
        return self._mk_order(envelope, 'c')

    async def execute_cancel(self, envelope):
        self.cancel_calls.append(envelope)
        if self.raise_on_next_cancel is not None:
            err = self.raise_on_next_cancel
            self.raise_on_next_cancel = None
            raise err
        if self.false_on_next_cancel:
            self.false_on_next_cancel = False
            return False
        return True

    async def modify_entry(self, old, new):
        self.modify_entry_calls.append((old, new))
        if self.raise_on_next_modify_entry is not None:
            err = self.raise_on_next_modify_entry
            self.raise_on_next_modify_entry = None
            raise err
        return [self._mk_order(new, 'e')]

    async def modify_exit(self, old, new):
        self.modify_exit_calls.append((old, new))
        if self.raise_on_next_modify_exit is not None:
            err = self.raise_on_next_modify_exit
            self.raise_on_next_modify_exit = None
            raise err
        return [self._mk_order(new, 't')]

    # Defensive-close residual contract — defaults mirror BrokerPlugin
    # base. Tests that exercise residual cancellation override these on
    # the instance.
    residual_refs_for_reject: list[str] = field(default_factory=list)
    cancel_broker_order_calls: list[str] = field(default_factory=list)
    raise_on_next_cancel_broker_ref: Exception | None = None

    def get_residual_orders_after_bracket_attach_reject(self, context):
        return list(self.residual_refs_for_reject)

    async def cancel_broker_order_ref(self, ref):
        self.cancel_broker_order_calls.append(ref)
        if self.raise_on_next_cancel_broker_ref is not None:
            err = self.raise_on_next_cancel_broker_ref
            self.raise_on_next_cancel_broker_ref = None
            raise err

    async def get_open_orders(self, symbol=None):
        if self.raise_on_next_get_open_orders is not None:
            err = self.raise_on_next_get_open_orders
            self.raise_on_next_get_open_orders = None
            raise err
        return list(self.open_orders)

    def fill_recovery_pending(self, entry_ids) -> bool:
        if self.fill_recovery_error is not None:
            raise self.fill_recovery_error
        return bool(self.recovering_entry_ids & set(entry_ids))

    async def get_position(self, symbol):
        self.get_position_calls += 1
        if self.raise_on_next_get_position is not None:
            err = self.raise_on_next_get_position
            self.raise_on_next_get_position = None
            raise err
        return self.position

    def watch_orders(self):
        if self.watch_orders_impl == "not_implemented":
            raise NotImplementedError

        async def _gen():
            for event in self.streamed_events:
                yield event

        return _gen()

    # --- PositionPort surface (one-way emulation; active only when
    # ``position_port = self`` is set on the instance) ---
    async def fetch_raw_positions(self, symbol):
        return [leg for leg in self.raw_legs if leg.symbol == symbol]

    async def get_volume_quantizer(self, symbol):
        return lambda u: int(u)

    async def close_leg(self, symbol, leg_id, volume, coid):
        self.close_leg_calls.append((leg_id, volume))

    async def close_leg_executed(self, symbol, leg_id, coids, since_ms):
        return 0

    async def reject_out_of_range(self, envelope, qty):
        return None

    async def place_leg(self, envelope, qty):
        self.place_leg_calls.append(qty)
        return [self._mk_order(envelope, 'e')]

    async def amend_bracket(self, symbol, leg_id, *, side, tp_price, sl_price,
                            trail_offset, qty, coid):
        self.amend_calls.append((leg_id, tp_price, sl_price))
        if self.fail_amend_conn_leg is not None and leg_id == self.fail_amend_conn_leg:
            raise ExchangeConnectionError("amend link dropped")
        if self.fail_amend_unknown_count > 0:
            self.fail_amend_unknown_count -= 1
            raise OrderDispositionUnknownError(
                "amend timed out", client_order_id=coid,
            )
        self.leg_brackets[leg_id] = (tp_price, sl_price, trail_offset)

    async def bracket_matches(self, symbol, leg_id, *, side, tp_price, sl_price,
                              trail_offset, qty):
        return self.leg_brackets.get(leg_id, (None, None, None)) == (
            tp_price, sl_price, trail_offset)


# === Helpers ===


def _entry_order(order_id, size, **kw) -> Order:
    return Order(order_id, size, order_type=_order_type_entry, **kw)


def _exit_order(from_entry, size, exit_id, **kw) -> Order:
    return Order(from_entry, size, order_type=_order_type_close, exit_id=exit_id, **kw)


def _mk_engine(broker, mintick: float = 1.0,
               store_ctx=None) -> tuple[OrderSyncEngine, BrokerPosition]:
    pos = BrokerPosition()
    engine = OrderSyncEngine(
        broker=broker,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        mintick=mintick,
        store_ctx=store_ctx,
    )
    return engine, pos


def _fill_event(side: str, qty: float, price: float, *,
                pine_id: str, leg: LegType = LegType.ENTRY,
                xchg_id: str = "xchg-1", fill_id: str | None = None,
                event_type: str = 'filled', filled_qty: float | None = None,
                remaining_qty: float = 0.0) -> OrderEvent:
    exch = ExchangeOrder(
        id=xchg_id, symbol=SYMBOL, side=side,
        order_type=OrderType.MARKET, qty=qty,
        filled_qty=qty if filled_qty is None else filled_qty,
        remaining_qty=remaining_qty, price=None, stop_price=None,
        average_fill_price=price, status=OrderStatus.FILLED,
        timestamp=0.0, fee=0.0, fee_currency="",
    )
    return OrderEvent(
        order=exch, event_type=event_type, fill_price=price,
        fill_qty=qty, timestamp=0.0, pine_id=pine_id, leg_type=leg,
        fill_id=fill_id,
    )


def _dispatched_close(envelope: DispatchEnvelope) -> CloseIntent:
    """Narrow a recorded close dispatch's intent to :class:`CloseIntent`."""
    intent = envelope.intent
    assert isinstance(intent, CloseIntent)
    return intent


def _reversal_close_fill(close_intent: CloseIntent, qty: float, price: float, *,
                         xchg_id: str = "xchg-rc", fill_id: str = "rc-1"):
    """The venue's fill for a dispatched ``reversal_close`` leg."""
    return replace(
        _fill_event('buy' if close_intent.side == 'buy' else 'sell',
                    qty, price, pine_id="", leg=LegType.CLOSE,
                    xchg_id=xchg_id, fill_id=fill_id),
        pine_id=close_intent.pine_id,
    )


def _hedge_close_fill(marker, qty: float, price: float, *,
                      xchg_id: str = "xchg-hc", fill_id: str = "hc-1"):
    """A fill of the hedge reversal close's fanned ``close_leg`` child."""
    return replace(
        _fill_event(marker.entry_intent.side, qty, price, pine_id="",
                    leg=LegType.CLOSE, xchg_id=xchg_id, fill_id=fill_id),
        pine_id=marker.close_pine_id,
    )


def _open_long_with_bracket(b, engine, pos):
    """Open long 1.0 with a resting SL exit on a netting engine."""
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    assert pos.size == 1.0


def _live_working_order(coid: str, *, order_id: str = "live-1") -> ExchangeOrder:
    """A broker-side OPEN entry working order carrying ``coid`` — the shape
    Capital.com's ``get_open_orders`` surfaces (COID restored from its own
    ref index)."""
    return ExchangeOrder(
        id=order_id, symbol=SYMBOL, side="buy",
        order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.0,
        remaining_qty=1.0, price=50_000.0, stop_price=None,
        average_fill_price=None, status=OrderStatus.OPEN,
        timestamp=0.0, fee=0.0, fee_currency="",
        client_order_id=coid,
    )


def _restart_identity() -> "RunIdentity":  # noqa: F821 - local import in callers
    return RunIdentity(
        strategy_id="t025", symbol=SYMBOL, timeframe="60",
        account_id="testbroker-demo", label=None,
    )


def _open_long(b, engine, pos, pine_id="L", qty=1.0, price=50_000.0, bar_ts=BAR_TS):
    """Open a long via a market entry and its fill, no bracket yet."""
    pos.entry_orders[pine_id] = _entry_order(pine_id, qty)
    engine.sync(bar_ts)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', qty, price, pine_id=pine_id, xchg_id=f"xchg-{pine_id}"))
    assert any(trade.entry_id == pine_id for trade in pos.open_trades)


def _long_trade(entry_id: str, size: float) -> Trade:
    return Trade(size=size, entry_id=entry_id, entry_bar_index=0,
                 entry_time=0, entry_price=50_000.0, commission=0.0)


# noinspection PyProtectedMember
def _seed_book(pos: BrokerPosition, holdings: dict[str, float]) -> None:
    """Rewrite what open entries hold, in the trade rows and the bindings alike.

    Test-only, for a state no fill sequence yields (a residual an earlier
    path left behind, a venue-side close the cleanup missed). Each named
    entry's rows collapse to one row of the given signed size and its
    bindings to one binding of it; zero removes both. The position size and
    side follow the rows.
    """
    for entry_id, size in holdings.items():
        rows = [trade for trade in pos.open_trades if trade.entry_id == entry_id]
        book = [binding for binding in pos._entry_book if binding.entry_id == entry_id]
        for trade in rows[1:] if size else rows:
            pos.open_trades.remove(trade)
        for binding in book[1:] if size else book:
            pos._entry_book.remove(binding)
        if size:
            rows[0].size = size
            book[0].bound = abs(size)
    pos.size = sum(trade.size for trade in pos.open_trades)
    pos.sign = 0.0 if pos.size == 0.0 else 1.0 if pos.size > 0.0 else -1.0


def _book_long_entries(pos: BrokerPosition, *entries: tuple[str, float]) -> None:
    """Book each ``(entry_id, qty)`` as a long entry fill at 50,000, oldest first."""
    for i, (entry_id, qty) in enumerate(entries):
        pos.record_fill(_fill_event('buy', qty, 50_000.0, pine_id=entry_id,
                                    xchg_id=f"seed-{entry_id}-{i}"))


def _resting_leg(order: ExchangeOrder, *, qty: float, stop: float | None = None,
                 price: float | None = None) -> ExchangeOrder:
    """The venue's open-orders view of a dispatched bracket leg."""
    return replace(
        order, qty=qty, filled_qty=0.0, remaining_qty=qty,
        price=price, stop_price=stop, status=OrderStatus.OPEN,
    )


def _list_resting_stops(b, engine, pos) -> None:
    """Make the mock venue list one resting stop leg per active exit (sized to its parent)."""
    template = b._mk_order(b.exit_calls[0], 't')
    b.open_orders = []
    for key, intent in engine.active_intents.items():
        if not isinstance(intent, ExitIntent):
            continue
        parents = [t for t in pos.open_trades if t.entry_id == intent.from_entry]
        held = sum(abs(t.size) for t in parents)
        reduce_side = "sell" if parents and parents[0].sign > 0 else "buy"
        for leg_id in engine.order_mapping[key]:
            b.open_orders.append(_resting_leg(
                replace(template, id=leg_id, side=reduce_side), qty=held, stop=intent.sl_price))


def _age_shrink_observation(engine, seconds: float) -> None:
    """Pretend the venue has reported the reduced size for ``seconds`` with no fill since."""
    observed = engine._shrink_observed  # type: ignore[attr-defined]
    assert observed is not None
    engine._shrink_observed = (observed[0], observed[1] - seconds)  # type: ignore[attr-defined]
    engine._last_position_fill_monotonic -= seconds  # type: ignore[attr-defined]


# === OCA cascade cancel ===
#
# The engine must cancel OCA-cancel siblings the moment a fill event arrives,
# not wait for the next bar's diff pass. These tests exercise the full event
# → sync → cascade path with both entry-side and exit-side fills.


def _mk_engine_with_policy(
        broker: MockBroker,
        *,
        policy: OcaPartialFillPolicy = OcaPartialFillPolicy.FILL_CANCELS,
) -> tuple[OrderSyncEngine, BrokerPosition]:
    pos = BrokerPosition()
    engine = OrderSyncEngine(
        broker=broker,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        oca_partial_fill_policy=policy,
    )
    return engine, pos


def _oca_entry(order_id: str, size: float, *, oca_name: str,
               oca_type, limit: float | None = None) -> Order:
    return Order(
        order_id, size, order_type=_order_type_entry,
        limit=limit, oca_name=oca_name, oca_type=oca_type,
    )


def _mk_engine_with_sink(
        broker: MockBroker, sink: list[BrokerEvent],
) -> tuple[OrderSyncEngine, BrokerPosition]:
    pos = BrokerPosition()
    engine = OrderSyncEngine(
        broker=broker,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        broker_event_sink=sink.append,
    )
    return engine, pos


# === BracketAttachAfterFillRejectedError → defensive close ===


def _bracket_reject_exit_intent() -> ExitIntent:
    return ExitIntent(
        pine_id='Bracket',
        from_entry='Long',
        symbol=SYMBOL,
        side='sell',
        qty=1.0,
        tp_price=51_000.0,
        sl_price=49_000.0,
    )


def _bracket_reject_error(
        original_cause: Exception | None = None,
        *,
        level_crossed: bool = False,
) -> BracketAttachAfterFillRejectedError:
    err = BracketAttachAfterFillRejectedError(
        "bracket attach reject",
        position_deal_id='deal-L',
        position_coid='coid-entry',
        symbol=SYMBOL,
        position_side='buy',
        qty=1.0,
        from_entry='Long',
        level_crossed=level_crossed,
    )
    if original_cause is not None:
        err.__cause__ = original_cause
    return err


def _mk_bracket_with_inflight_close(b: MockBroker):
    """Entry L filled, whole-row bracket TP\\0L live, CloseIntent for L in flight.

    Returns ``(engine, pos, tp_id)`` where ``tp_id`` is the mapped venue id of
    the bracket exit leg. Mirrors the live-lab
    ``bybit_linear_entry_bracket_close`` sequence at the moment the venue
    reduce-only-cancels the TP leg during the explicit close.
    """
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="L", leg=LegType.ENTRY,
    ))
    tp_id = engine._order_mapping["TP\0L"][0]
    # ``strategy.close(id="L")`` dispatched, its fill not yet drained — the
    # CloseIntent shares the entry's ``pine_id`` key.
    engine._active_intents["L"] = CloseIntent(
        pine_id="L", symbol=SYMBOL, side="sell", qty=1.0,
    )
    return engine, pos, tp_id


def _reduce_only_cancel_event(order_id: str) -> OrderEvent:
    """A venue ``cancelled`` push for a reduce-only bracket TP leg."""
    return OrderEvent(
        order=ExchangeOrder(
            id=order_id, symbol=SYMBOL, side='sell',
            order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.0,
            remaining_qty=1.0, price=60_000.0, stop_price=None,
            average_fill_price=None, status=OrderStatus.CANCELLED,
            timestamp=0.0, fee=0.0, fee_currency="", reduce_only=True,
        ),
        event_type='cancelled', fill_price=None, fill_qty=None,
        timestamp=0.0, pine_id="TP", from_entry="L",
        leg_type=LegType.TAKE_PROFIT,
    )


# === One-way emulation routing (hedging, position_port set) ===============
#
# When ``broker.position_port`` is set the dispatch hub routes reducing /
# closing / reversing / bracket intents through the core OneWayEmulator (per-leg
# PositionPort primitives) instead of the single-position ``execute_*`` path.
# These drive ``_dispatch_new`` directly to assert the routing + the synthetic
# ``_order_mapping`` markers; the fan-out LOGIC itself is covered by
# ``t31_emulators/test_039_one_way_emulator.py``.


def _pleg(leg_id, side, qty, *, open_time=0.0) -> PositionLeg:
    return PositionLeg(
        leg_id=leg_id, symbol=SYMBOL, side=side, qty=qty,
        entry_price=100.0, open_time=open_time, unrealized_pnl=0.0,
    )


def _persist_bracket_ownership(ctx, *, leg_id="1", intent_key="X\0L",
                               pine_id="X", from_entry="L",
                               oca_name=None, oca_type=None):
    create_bracket_ownership_row(
        ctx, coid=f"bo-test:{leg_id}", symbol=SYMBOL, side="sell", qty=2.0,
        intent_key=intent_key, pine_entry_id=pine_id, from_entry=from_entry,
        leg_id=leg_id, attach_coid="t-attach",
        tp_price=120.0, sl_price=90.0, trail_price=None, trail_offset=None,
        oca_name=oca_name, oca_type=oca_type,
    )


def _software_partial_broker():
    b = MockBroker()
    b.position_port = b
    b.capabilities = ExchangeCapabilities(
        partial_qty_bracket_exit=CapabilityLevel.SOFTWARE,
    )
    return b


class _StopDistanceVenue:
    """Amend hook refusing every stop-loss (a price inside the minimum distance).

    ``throttled`` turns every amend into a venue rate limit; ``refusals``
    caps how many stop-loss amends are refused (``None`` = all of them).
    """

    def __init__(self, broker: MockBroker, *, refusals: int | None = None) -> None:
        self.broker = broker
        self.refusals = refusals
        self.throttled = False
        self.refused: list[tuple[str, float | None, float | None]] = []
        self.calls: list[tuple[str, float | None, float | None]] = []

    async def amend_bracket(self, symbol, leg_id, *, side, tp_price, sl_price,
                            trail_offset, qty, coid):
        self.calls.append((leg_id, tp_price, sl_price))
        if self.throttled:
            raise ExchangeRateLimitError("too many requests", retry_after=1.0)
        if sl_price is not None and (self.refusals is None or self.refusals > 0):
            if self.refusals is not None:
                self.refusals -= 1
            self.refused.append((leg_id, tp_price, sl_price))
            raise ExchangeOrderRejectedError("stop distance too small")
        self.broker.amend_calls.append((leg_id, tp_price, sl_price))


# === Push-detected unexpected cancel policy ===


def _cancelled_event(
        deal_id: str, *, pine_id: str | None = "L",
        from_entry: str | None = None, filled_qty: float = 0.0,
        from_disappearance_tracker: bool = False,
) -> OrderEvent:
    """A venue ``cancelled`` status event for a mapped bot order.

    ``from_disappearance_tracker`` mimics the marker the core
    :class:`DisappearanceTracker` stamps on its own synthesised events.
    """
    return OrderEvent(
        order=ExchangeOrder(
            id=deal_id, symbol=SYMBOL, side='buy',
            order_type=OrderType.MARKET, qty=1.0, filled_qty=filled_qty,
            remaining_qty=max(0.0, 1.0 - filled_qty), price=None,
            stop_price=None, average_fill_price=None,
            status=OrderStatus.CANCELLED, timestamp=0.0, fee=0.0,
            fee_currency="", client_order_id="coid-L",
        ),
        event_type='cancelled', fill_price=None, fill_qty=None,
        timestamp=0.0, pine_id=pine_id, from_entry=from_entry,
        from_disappearance_tracker=from_disappearance_tracker,
    )


def _order_order(order_id, size, **kw) -> Order:
    """A ``strategy.order`` style Pine order (normal type — never auto-reverses)."""
    return Order(order_id, size, order_type=_order_type_normal, **kw)
