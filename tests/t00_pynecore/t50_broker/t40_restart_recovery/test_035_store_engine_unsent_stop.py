"""
A stop the previous process never sent.

An exit bracket of separate take-profit and stop orders takes several venue
calls. A process that ends between them leaves the position without its stop,
and a script that places ``strategy.exit`` once never declares it again: the
restarted engine rebuilds the exit from the levels journaled before the send.
"""
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from pynecore import lib
from pynecore.core.broker.exceptions import OrderDispositionUnknownError
from pynecore.core.broker.idempotency import KIND_EXIT_SL, KIND_EXIT_TP
from pynecore.core.broker.models import (
    INTENT_KEY_SEP,
    CapabilityLevel,
    DispatchEnvelope,
    ExchangeCapabilities,
    ExchangeOrder,
    ExchangePosition,
    ExitIntent,
    OrderStatus,
    OrderType,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import BrokerStore, RunContext
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.lib.strategy import Order, _order_type_close

SYMBOL = "EURUSD"
BAR_TS = 1_700_000_000_000
KEY = f"L-X{INTENT_KEY_SEP}L"
TP, SL = 1.1200, 1.0900


@pytest.fixture(autouse=True)
def _stub_script():
    prev = lib._script
    lib._script = SimpleNamespace(initial_capital=1_000_000.0)
    try:
        yield
    finally:
        lib._script = prev


@dataclass
class _Venue:
    """A venue with separate exit legs; ``dies_after`` ends the process between them."""

    client_order_id_max_len = 30
    on_unexpected_cancel = "stop"
    journal: RunContext
    native: bool = False
    dies_after: str | None = None
    open_orders: list[ExchangeOrder] = field(default_factory=list)
    exit_calls: list[DispatchEnvelope] = field(default_factory=list)
    cancel_calls: list[DispatchEnvelope] = field(default_factory=list)

    def get_capabilities(self) -> ExchangeCapabilities:
        return ExchangeCapabilities(
            tp_sl_bracket=CapabilityLevel.NATIVE if self.native else CapabilityLevel.SOFTWARE)

    async def get_position(self, symbol):
        return ExchangePosition(
            symbol=symbol, side="long", size=1.0, entry_price=1.1000, unrealized_pnl=0.0,
            liquidation_price=None, leverage=1.0, margin_mode="cross")

    async def get_open_orders(self, symbol=None) -> list[ExchangeOrder]:
        del symbol
        return list(self.open_orders)

    async def execute_exit(self, envelope):
        self.exit_calls.append(envelope)
        intent = envelope.intent
        assert isinstance(intent, ExitIntent)
        placed = []
        for kind, tp, sl in ((KIND_EXIT_TP, intent.tp_price, None),
                             (KIND_EXIT_SL, None, intent.sl_price)):
            coid = envelope.client_order_id(kind)
            if self.dies_after == "nothing":
                raise OrderDispositionUnknownError("the process ends", client_order_id=coid)
            self.journal.upsert_order(
                coid, symbol=SYMBOL, side=intent.side, qty=intent.qty, state="submitted",
                intent_key=intent.intent_key, from_entry=intent.from_entry,
                tp_level=tp, sl_level=sl, extras={"kind": "exit_leg"})
            order = ExchangeOrder(
                id=f"x-{coid}", symbol=SYMBOL, side=intent.side,
                order_type=OrderType.LIMIT if tp else OrderType.STOP, qty=intent.qty,
                filled_qty=0.0, remaining_qty=intent.qty, price=tp, stop_price=sl,
                average_fill_price=None, status=OrderStatus.OPEN, timestamp=0.0, fee=0.0,
                fee_currency="", reduce_only=True, client_order_id=coid)
            self.open_orders.append(order)
            placed.append(order)
            if self.dies_after == kind:
                raise OrderDispositionUnknownError("the process ends", client_order_id=coid)
        return placed

    async def execute_cancel(self, envelope):
        self.cancel_calls.append(envelope)
        for order in self.open_orders:
            self.journal.close_order(order.client_order_id or "")
        self.open_orders.clear()
        return True


def _open_ctx(store: BrokerStore) -> RunContext:
    return store.open_run(
        RunIdentity(strategy_id="t035", symbol=SYMBOL, timeframe="1",
                    account_id="test-account", label=None),
        script_source="// t035")


def _engine(ctx: RunContext, venue: _Venue) -> OrderSyncEngine:
    engine = OrderSyncEngine(
        broker=venue,  # type: ignore[arg-type]
        position=BrokerPosition(), symbol=SYMBOL, run_tag=ctx.run_tag, mintick=0.0001,
        store_ctx=ctx)
    engine.reconcile()
    return engine


def _restart_after(store: BrokerStore, dies_after: str | None, *, native: bool = False,
                   lost: bool = False, cancelled: str | None = None, killed: bool = False,
                   ) -> tuple[RunContext, OrderSyncEngine, _Venue, DispatchEnvelope]:
    """One process places the exit and ends; the next one, whose script does not, starts.

    :param lost: The leg the process died on never reached the venue.
    :param cancelled: The leg kind somebody cancelled before the next start.
    :param killed: The process died before it could park the dispatch as unknown.
    """
    first = _open_ctx(store)
    first.upsert_order("row-l", symbol=SYMBOL, side="buy", qty=1.0, filled_qty=1.0,
                       state="confirmed", pine_entry_id="L", extras={"kind": "position"})
    venue = _Venue(first, native=native, dies_after=dies_after)
    engine = _engine(first, venue)
    engine._position.exit_orders[("L-X", "L")] = Order(  # noqa: SLF001
        "L", -1.0, order_type=_order_type_close, exit_id="L-X", limit=TP, stop=SL)
    engine.sync(BAR_TS, last_price=1.1000)
    (sent,) = venue.exit_calls
    if lost:
        venue.open_orders.clear()
    if cancelled is not None:
        coid = sent.client_order_id(cancelled)
        venue.open_orders = [order for order in venue.open_orders
                             if order.client_order_id != coid]
        first.close_order(coid)
    if killed:
        first.record_unpark(sent.client_order_id(KIND_EXIT_TP))
    first.close()

    ctx = _open_ctx(store)
    venue = _Venue(ctx, native=native, open_orders=venue.open_orders)
    return ctx, _engine(ctx, venue), venue, sent


def _run(engine: OrderSyncEngine, *, first: int = 1, bars: int = 4) -> None:
    for bar in range(first, first + bars):
        engine.sync(BAR_TS + bar * 60_000, last_price=1.1000)
        engine.reconcile()


def _resting(venue: _Venue) -> list[tuple[float | None, float | None]]:
    return [(order.price, order.stop_price) for order in venue.open_orders]


@pytest.mark.parametrize("killed", [False, True], ids=["parked", "killed"])
def __test_a_stop_the_dead_process_never_sent_is_armed_after_the_restart__(
        tmp_path: Path, killed: bool) -> None:
    """A lone take-profit is replaced by the full bracket at the levels of the dead process."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="Mock") as store:
        ctx, engine, venue, sent = _restart_after(store, KIND_EXIT_TP, killed=killed)
        assert _resting(venue) == [(TP, None)]

        _run(engine)

        assert _resting(venue) == [(TP, None), (None, SL)]
        assert len(venue.cancel_calls) == 1 and len(venue.exit_calls) == 1
        assert (venue.exit_calls[0].client_order_id(KIND_EXIT_TP)
                != sent.client_order_id(KIND_EXIT_TP)), "the cancelled leg's id is spent"
        assert not engine.quarantined
        ctx.close()


def __test_a_bracket_no_leg_of_which_was_sent_goes_out_after_the_restart__(
        tmp_path: Path) -> None:
    """With no leg at the venue the bracket is dispatched under its journaled client ids."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="Mock") as store:
        ctx, engine, venue, sent = _restart_after(store, "nothing")

        _run(engine)

        assert _resting(venue) == [(TP, None), (None, SL)]
        assert venue.cancel_calls == [] and len(venue.exit_calls) == 1
        assert (venue.exit_calls[0].client_order_id(KIND_EXIT_SL)
                == sent.client_order_id(KIND_EXIT_SL))
        ctx.close()


def __test_a_first_leg_proven_lost_after_the_restart_brings_the_bracket_back__(
        tmp_path: Path) -> None:
    """The bracket waits for the verdict on its first leg and goes out once it is refused."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="Mock") as store:
        ctx, engine, venue, sent = _restart_after(store, KIND_EXIT_TP, lost=True)
        _run(engine, bars=2)
        assert venue.exit_calls == [], "the take-profit may still turn up"

        coid = sent.client_order_id(KIND_EXIT_TP)
        ctx.close_order(coid)
        ctx.record_resolution(coid, "rejected")
        _run(engine, first=3)

        assert _resting(venue) == [(TP, None), (None, SL)]
        assert len(venue.exit_calls) == 1
        ctx.close()


@pytest.mark.parametrize(("dies_after", "cancelled", "native"), [
    pytest.param(None, None, False, id="complete"),
    pytest.param(None, KIND_EXIT_SL, False, id="stop_cancelled"),
    pytest.param(KIND_EXIT_TP, KIND_EXIT_TP, False, id="lone_target_cancelled"),
    pytest.param(None, None, True, id="native"),
])
def __test_a_leg_that_was_sent_and_judged_is_never_rebuilt__(
        tmp_path: Path, dies_after: str | None, cancelled: str | None, native: bool) -> None:
    """A complete, a native or a since cancelled bracket is not the restart's to send."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="Mock") as store:
        ctx, engine, venue, _sent = _restart_after(
            store, dies_after, native=native, cancelled=cancelled)
        before = _resting(venue)

        _run(engine)

        assert venue.exit_calls == [] and venue.cancel_calls == []
        assert _resting(venue) == before
        assert KEY not in engine.active_intents
        assert bool(ctx.keyed_events_for_run_id("exit_levels")) is not native
        ctx.close()


def __test_the_levels_of_an_earlier_dispatch_never_come_back__(tmp_path: Path) -> None:
    """Journaled levels whose dispatch the journal has retired are not rebuilt."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="Mock") as store:
        first = _open_ctx(store)
        first.upsert_order("row-l", symbol=SYMBOL, side="buy", qty=1.0, filled_qty=1.0,
                           state="confirmed", pine_entry_id="L", extras={"kind": "position"})
        first.replace_keyed_events("exit_levels", {KEY: {
            "bar_ts_ms": BAR_TS, "retry_seq": 0, "run_tag": first.run_tag, "side": "sell",
            "tp_price": TP, "sl_price": SL, "oca_name": None, "oca_type": None}})
        first.record_envelope(KEY, BAR_TS + 60_000, 0)
        first.close()
        ctx = _open_ctx(store)
        venue = _Venue(ctx)

        _run(_engine(ctx, venue))

        assert venue.exit_calls == []
        ctx.close()
