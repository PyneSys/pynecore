"""
Exits: tick deferral, OCA cascade, bracket sizing on partial/fee fills
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
from decimal import Decimal

import pytest

from pynecore import lib
from pynecore.lib import strategy
from pynecore.core.broker.exceptions import (
    ExchangeConnectionError,
    OrderDispositionUnknownError,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import (
    OrderSyncEngine,
    _PartialBracketModifyDeferred,
    _RejectedModifyDeferred,
)
from pynecore.core.broker.models import (
    BrokerEvent,
    CapabilityLevel,
    CloseIntent,
    EntryIntent,
    ExchangeOrder,
    ExchangeCapabilities,
    LegPartialRepairedEvent,
    LegRepairFailedEvent,
    OcaPartialFillPolicy,
    OrderEvent,
    OrderStatus,
    OrderType,
    LegType,
)
from pynecore.lib.strategy import Order, _order_type_close, oca as _oca

from ._harness import (
    SYMBOL,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _mk_engine_with_policy,
    _oca_entry,
    _mk_engine_with_sink,
)


def __test_exit_with_prices_dispatches_execute_exit__():
    """An exit with explicit TP/SL prices dispatches ``execute_exit`` carrying those levels."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )

    engine.sync(BAR_TS)

    assert len(b.exit_calls) == 1
    assert b.exit_calls[0].intent.tp_price == 60_000.0
    assert b.exit_calls[0].intent.sl_price == 45_000.0


# === Tick deferral + resolution ===


def __test_exit_with_ticks_without_entry_is_deferred__():
    """A tick-based exit with no entry fill yet is deferred, never reaching the plugin."""
    b = MockBroker()
    engine, pos = _mk_engine(b, mintick=1.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", profit_ticks=100.0, loss_ticks=50.0,
    )

    engine.sync(BAR_TS)

    # Exit never reaches the plugin while ticks are unresolved.
    assert b.exit_calls == []
    assert "TP\0L" in engine.deferred_exits
    assert "TP\0L" not in engine.active_intents


def __test_entry_fill_resolves_deferred_exit__():
    """A long entry fill resolves the deferred tick exit to absolute TP-above/SL-below prices."""
    b = MockBroker()
    engine, pos = _mk_engine(b, mintick=1.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", profit_ticks=100.0, loss_ticks=50.0,
    )
    engine.sync(BAR_TS)  # defers it

    engine.on_order_event(_fill_event(
        "buy", qty=1.0, price=50_000.0, pine_id="L", leg=LegType.ENTRY,
    ))
    engine.sync(BAR_TS)  # drains the event, resolves ticks, dispatches

    assert len(b.exit_calls) == 1
    resolved = b.exit_calls[0].intent
    # Long entry (sign=+1): TP above, SL below.
    assert resolved.tp_price == 50_100.0
    assert resolved.sl_price == 49_950.0
    assert resolved.profit_ticks is None
    assert resolved.loss_ticks is None
    assert "TP\0L" not in engine.deferred_exits


def __test_short_entry_fill_reverses_tick_direction__():
    """A short entry fill resolves tick exits with TP below and SL above the entry price."""
    b = MockBroker()
    engine, pos = _mk_engine(b, mintick=1.0)
    pos.exit_orders[("TP", "S")] = _exit_order(
        "S", 1.0, "TP", profit_ticks=100.0, loss_ticks=50.0,
    )
    engine.sync(BAR_TS)

    engine.on_order_event(_fill_event(
        "sell", qty=1.0, price=50_000.0, pine_id="S", leg=LegType.ENTRY,
    ))
    engine.sync(BAR_TS)

    resolved = b.exit_calls[0].intent
    # Short (sign=-1): TP below entry, SL above entry.
    assert resolved.tp_price == 49_900.0
    assert resolved.sl_price == 50_050.0


def __test_pyramiding_two_tick_exits_same_from_entry_no_collision__():
    """Pyramiding attaches multiple tick-deferred exits to one entry.

    Each exit lives under its own ``intent_key`` slot in ``_deferred_exits``;
    a single entry fill resolves every exit pointing at that entry in one
    pass. Fixture mirrors the Pine-side ``exit_orders`` composite keying.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b, mintick=1.0)
    pos.exit_orders[("TP1", "L")] = _exit_order(
        "L", -1.0, "TP1", profit_ticks=100.0, loss_ticks=50.0,
    )
    pos.exit_orders[("TP2", "L")] = _exit_order(
        "L", -1.0, "TP2", profit_ticks=200.0, loss_ticks=80.0,
    )

    engine.sync(BAR_TS)  # both should defer, neither dispatch

    assert b.exit_calls == []
    assert "TP1\0L" in engine.deferred_exits
    assert "TP2\0L" in engine.deferred_exits

    engine.on_order_event(_fill_event(
        "buy", qty=1.0, price=50_000.0, pine_id="L", leg=LegType.ENTRY,
    ))
    engine.sync(BAR_TS)

    # Both exits must reach the plugin with their own resolved prices.
    assert len(b.exit_calls) == 2
    by_id = {env.intent.pine_id: env.intent for env in b.exit_calls}
    assert by_id["TP1"].tp_price == 50_100.0
    assert by_id["TP1"].sl_price == 49_950.0
    assert by_id["TP2"].tp_price == 50_200.0
    assert by_id["TP2"].sl_price == 49_920.0
    assert "TP1\0L" not in engine.deferred_exits
    assert "TP2\0L" not in engine.deferred_exits


def __test_full_leg_fill_retires_the_spent_software_bracket__(_live_strategy_calls):
    """A bracket leg's full fill must cancel its sibling and retire the exit.

    The venue does not link the two legs of a SOFTWARE bracket, so once the
    SL fills the TP keeps resting for the exit's full qty. Spot fee-netted
    entries (0.009995) against grid-quantized legs (0.00999) leave a sub-step
    residual on the leg's own binding, which the venue's least tradable
    quantity spreads onto the other bindings. Measured live: bybit-spot cycle
    274, the stale L2-X / L3-X TP legs filled 30 minutes after their SL
    siblings and sold 0.01998 against 0.010005 held (negative spot ledger ->
    quarantine). Neither fill is bound to L1, so the unit left sits under
    L1-X, and a script issuing its exits on every bar re-arms neither spent
    bracket.
    """

    @dataclass
    class SpotBroker(MockBroker):
        @staticmethod
        def least_tradable_qty(price: float) -> float:
            return 0.00001

    b = SpotBroker(two_leg_exits=True)
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b, mintick=0.01)
    lib._script.position = pos
    lib._script.pyramiding = 3

    for i, (pine_id, price) in enumerate(
            [("L1", 2488.0), ("L2", 2489.0), ("L3", 2490.0)], start=1):
        pos.entry_orders[pine_id] = _entry_order(pine_id, 0.009995)
        engine.sync(BAR_TS + i * 60_000)
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('buy', 0.009995, price, pine_id=pine_id,
                        xchg_id=f"xchg-{pine_id}"))
        strategy.exit(f"{pine_id}-X", from_entry=pine_id, limit=2492.0, stop=2488.5)
        engine.sync(BAR_TS + i * 60_000)
    assert pos.size == pytest.approx(0.029985)
    l3_key = f"L3-X{chr(0)}L3"
    l2_key = f"L2-X{chr(0)}L2"
    l3_tp, l3_sl = engine.order_mapping[l3_key]
    _l2_tp, l2_sl = engine.order_mapping[l2_key]
    n_cancels = len(b.cancel_calls)

    # L3's SL fires first: FIFO consumes L1's row (the fee-netted entry is a
    # hair larger than the grid-sized leg; the remainder moves onto L2 and
    # L3), while the fill spends L3's binding.
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 0.00999, 2488.4, pine_id="L3-X",
                    leg=LegType.STOP_LOSS, xchg_id=l3_sl, fill_id="f-l3"),
        from_entry="L3",
    ))
    assert pos.size == pytest.approx(0.019995)
    assert any(trade.entry_id == "L3" for trade in pos.open_trades)
    # The spent exit is gone with its resting TP sibling cancelled.
    assert l3_key not in engine.active_intents
    assert l3_key not in engine.order_mapping
    assert ("L3-X", "L3") not in pos.exit_orders
    sweep = [
        (envelope.intent.pine_id, envelope.intent.from_entry)
        for envelope in b.cancel_calls[n_cancels:]
    ]
    assert sweep == [("L3-X", "L3")], "the resting TP sibling must be cancelled"
    assert l3_tp not in engine.order_mapping.get(l3_key, [])
    # The untouched bracket keeps both legs.
    assert len(engine.order_mapping[l2_key]) == 2

    # L2's SL fires next: FIFO consumes L2's row, whose sub-step remainder
    # moves onto L3's; the spent exit must still go.
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 0.00999, 2488.3, pine_id="L2-X",
                    leg=LegType.STOP_LOSS, xchg_id=l2_sl, fill_id="f-l2"),
        from_entry="L2",
    ))
    assert pos.size == pytest.approx(0.010005)
    assert [trade.entry_id for trade in pos.open_trades] == ["L3"]
    assert l2_key not in engine.active_intents
    assert ("L2-X", "L2") not in pos.exit_orders
    # Neither fill was bound to L1: its binding and its bracket survive the
    # FIFO walk that consumed its trade rows.
    assert "L1" in engine.active_intents
    assert ("L1-X", "L1") in pos.exit_orders
    assert len(engine.order_mapping[f"L1-X{chr(0)}L1"]) == 2

    # The script issues its exits on every bar: L2 and L3 are spent, the
    # unit left sits under L1-X with both legs, and nothing is dispatched.
    l1_key = f"L1-X{chr(0)}L1"
    l1_legs = list(engine.order_mapping[l1_key])
    n_exits = len(b.exit_calls)
    n_modifies = len(b.modify_exit_calls)
    n_cancels = len(b.cancel_calls)
    for pine_id in ("L1", "L2", "L3"):
        strategy.exit(f"{pine_id}-X", from_entry=pine_id, limit=2492.0, stop=2488.5)
    engine.sync(BAR_TS + 10 * 60_000)
    assert b.exit_calls[n_exits:] == []
    assert b.modify_exit_calls[n_modifies:] == []
    assert b.cancel_calls[n_cancels:] == []
    assert l3_key not in engine.active_intents
    assert engine.order_mapping[l1_key] == l1_legs


def __test_fill_cascades_cancel_to_oca_siblings__():
    """Full fill on A triggers an immediate cancel dispatch for sibling B."""
    b = MockBroker()
    engine, pos = _mk_engine_with_policy(b)
    pos.entry_orders["A"] = _oca_entry(
        "A", 1.0, oca_name="G", oca_type=_oca.cancel, limit=50_000.0,
    )
    pos.entry_orders["B"] = _oca_entry(
        "B", 1.0, oca_name="G", oca_type=_oca.cancel, limit=49_000.0,
    )
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 2
    assert set(engine.active_intents) == {"A", "B"}

    # A fills — must emit a cancel for B on the next sync's drain.
    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="A", leg=LegType.ENTRY,
    ))
    engine.sync(BAR_TS + 60_000)

    assert len(b.cancel_calls) == 1
    assert b.cancel_calls[0].intent.pine_id == "B"
    assert "B" not in engine.active_intents
    # Pine-side cleanup mirrors SimPosition._cancel_oca_group.
    assert "B" not in pos.entry_orders


def __test_partial_fill_cascades_under_fill_cancels_policy__():
    """Default policy treats a partial fill as a committed win for the leg."""
    b = MockBroker()
    engine, pos = _mk_engine_with_policy(b)
    pos.entry_orders["A"] = _oca_entry(
        "A", 1.0, oca_name="G", oca_type=_oca.cancel, limit=50_000.0,
    )
    pos.entry_orders["B"] = _oca_entry(
        "B", 1.0, oca_name="G", oca_type=_oca.cancel, limit=49_000.0,
    )
    engine.sync(BAR_TS)

    partial = _fill_event("buy", 0.4, 50_000.0, pine_id="A", leg=LegType.ENTRY)
    partial.event_type = 'partial'
    engine.on_order_event(partial)
    engine.sync(BAR_TS + 60_000)

    assert len(b.cancel_calls) == 1
    assert b.cancel_calls[0].intent.pine_id == "B"


def __test_partial_fill_does_not_cascade_under_full_fill_only_policy__():
    """FULL_FILL_ONLY keeps siblings live until the leg is fully filled."""
    b = MockBroker()
    engine, pos = _mk_engine_with_policy(
        b, policy=OcaPartialFillPolicy.FULL_FILL_ONLY,
    )
    pos.entry_orders["A"] = _oca_entry(
        "A", 1.0, oca_name="G", oca_type=_oca.cancel, limit=50_000.0,
    )
    pos.entry_orders["B"] = _oca_entry(
        "B", 1.0, oca_name="G", oca_type=_oca.cancel, limit=49_000.0,
    )
    engine.sync(BAR_TS)

    partial = _fill_event("buy", 0.4, 50_000.0, pine_id="A", leg=LegType.ENTRY)
    partial.event_type = 'partial'
    engine.on_order_event(partial)
    engine.sync(BAR_TS + 60_000)

    assert b.cancel_calls == []
    assert "B" in engine.active_intents

    # Full fill then arrives — cascade must trigger now.
    engine.on_order_event(_fill_event(
        "buy", 0.6, 50_000.0, pine_id="A", leg=LegType.ENTRY,
    ))
    engine.sync(BAR_TS + 120_000)

    assert len(b.cancel_calls) == 1
    assert b.cancel_calls[0].intent.pine_id == "B"


def __test_native_oca_cancel_suppresses_cascade__():
    """When the exchange owns the OCA group, the sync engine stays hands-off."""
    b = MockBroker(
        capabilities=ExchangeCapabilities(oca_cancel=CapabilityLevel.NATIVE),
    )
    engine, pos = _mk_engine_with_policy(b)
    pos.entry_orders["A"] = _oca_entry(
        "A", 1.0, oca_name="G", oca_type=_oca.cancel, limit=50_000.0,
    )
    pos.entry_orders["B"] = _oca_entry(
        "B", 1.0, oca_name="G", oca_type=_oca.cancel, limit=49_000.0,
    )
    engine.sync(BAR_TS)

    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="A", leg=LegType.ENTRY,
    ))
    engine.sync(BAR_TS + 60_000)

    assert b.cancel_calls == []
    # Exchange takes care of B; engine's active_intents still reflect both
    # until the plugin surfaces a separate cancelled event for B.
    assert "B" in engine.active_intents


def __test_two_fills_same_group_same_sync_emit_one_cancel__():
    """Per-group dedup inside a single sync pass prevents duplicate cancels."""
    b = MockBroker()
    engine, pos = _mk_engine_with_policy(b)
    pos.entry_orders["A"] = _oca_entry(
        "A", 1.0, oca_name="G", oca_type=_oca.cancel, limit=50_000.0,
    )
    pos.entry_orders["B"] = _oca_entry(
        "B", 1.0, oca_name="G", oca_type=_oca.cancel, limit=49_000.0,
    )
    pos.entry_orders["C"] = _oca_entry(
        "C", 1.0, oca_name="G", oca_type=_oca.cancel, limit=48_000.0,
    )
    engine.sync(BAR_TS)

    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="A", leg=LegType.ENTRY,
    ))
    # A second spurious fill on the same group (e.g. a partial followed by a
    # full fill reported separately) must not re-trigger the cascade.
    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="A", leg=LegType.ENTRY,
    ))
    engine.sync(BAR_TS + 60_000)

    # Two siblings cancelled, but only on the first fill — the second is no-op.
    assert len(b.cancel_calls) == 2
    assert {c.intent.pine_id for c in b.cancel_calls} == {"B", "C"}


def __test_oca_reduce_full_fill_cancels_zero_quantity_sibling__():
    """A full OCA-reduce fill retires an equal-sized sibling exactly once."""
    b = MockBroker()
    engine, pos = _mk_engine_with_policy(b)
    pos.entry_orders["A"] = _oca_entry(
        "A", 1.0, oca_name="G", oca_type=_oca.reduce, limit=50_000.0,
    )
    pos.entry_orders["B"] = _oca_entry(
        "B", 1.0, oca_name="G", oca_type=_oca.reduce, limit=49_000.0,
    )
    engine.sync(BAR_TS)

    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="A", leg=LegType.ENTRY,
    ))
    engine.sync(BAR_TS + 60_000)

    assert len(b.cancel_calls) == 1
    assert b.cancel_calls[0].intent.pine_id == "B"
    assert "B" not in engine.active_intents


@pytest.mark.parametrize('deferral', ['connection_lost', 'quarantine', 'refused', 'deferred'])
def __test_an_oca_reduce_amend_that_does_not_go_out_keeps_the_old_order__(deferral):
    """The OCA reduce of a sibling that cannot be amended now keeps the old order.

    The quarantine blocks entry amends or the refusal is deferred: the
    sibling keeps its OLD intent, the event drain goes on, and the next diff
    amends it to the reduced Pine order. Before, the refusal escaped the event
    routing. A request that never left ends the sync like any write that did
    not go out, and the next sync sends the amend again.
    """
    b = MockBroker()
    engine, pos = _mk_engine_with_policy(b)
    pos.entry_orders["A"] = _oca_entry(
        "A", 0.4, oca_name="G", oca_type=_oca.reduce, limit=50_000.0,
    )
    pos.entry_orders["B"] = _oca_entry(
        "B", 1.0, oca_name="G", oca_type=_oca.reduce, limit=49_000.0,
    )
    engine.sync(BAR_TS)
    if deferral == 'connection_lost':
        b.raise_on_next_modify_entry = ExchangeConnectionError("link dropped")
    elif deferral == 'quarantine':
        engine.record_quarantine("test block", {}, cause="test")
    else:
        signal = (_RejectedModifyDeferred if deferral == 'refused'
                  else _PartialBracketModifyDeferred)

        def _refuse(old, new):
            raise signal(new.intent_key)
        engine._dispatch_modify = _refuse  # type: ignore[method-assign]

    engine.on_order_event(_fill_event("buy", 0.4, 50_000.0, pine_id="A", leg=LegType.ENTRY))
    if deferral == 'connection_lost':
        with pytest.raises(ExchangeConnectionError):
            engine.sync(BAR_TS + 60_000)
        assert engine.active_intents["B"].qty == 1.0, "the OLD intent stays active"
        engine.sync(BAR_TS + 120_000)
    else:
        engine.sync(BAR_TS + 60_000)

    assert pos.entry_orders["B"].size == pytest.approx(0.6)
    if deferral == 'connection_lost':
        assert [new.intent.qty for _old, new in b.modify_entry_calls] == [
            pytest.approx(0.6), pytest.approx(0.6)]
        assert engine.active_intents["B"].qty == pytest.approx(0.6)
    else:
        assert engine.active_intents["B"].qty == 1.0, "the OLD intent stays active"


def __test_standalone_fill_without_oca_group_is_quiet__():
    """Fills on non-OCA intents never touch the cascade path."""
    b = MockBroker()
    engine, pos = _mk_engine_with_policy(b)
    pos.entry_orders["A"] = _entry_order("A", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)

    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="A", leg=LegType.ENTRY,
    ))
    engine.sync(BAR_TS + 60_000)

    assert b.cancel_calls == []


# === Partial entry fill → bracket qty amend (WS5, Option A) ===


def _partial_entry_event(*, pine_id: str, fill_delta: float,
                         cumulative_filled: float, order_qty: float,
                         price: float, xchg_id: str = "xchg-1") -> OrderEvent:
    """Build an ``event_type='partial'`` entry fill with cumulative tracking.

    ``fill_delta`` is what the plugin reports this tick; ``cumulative_filled``
    is the running total on the exchange-side order (what the sync engine
    reads via ``event.order.filled_qty``).
    """
    exch = ExchangeOrder(
        id=xchg_id, symbol=SYMBOL, side="buy",
        order_type=OrderType.LIMIT, qty=order_qty,
        filled_qty=cumulative_filled,
        remaining_qty=order_qty - cumulative_filled,
        price=price, stop_price=None, average_fill_price=price,
        status=OrderStatus.PARTIALLY_FILLED,
        timestamp=0.0, fee=0.0, fee_currency="",
    )
    return OrderEvent(
        order=exch, event_type='partial', fill_price=price,
        fill_qty=fill_delta, timestamp=0.0,
        pine_id=pine_id, leg_type=LegType.ENTRY,
    )


def __test_partial_entry_fill_amends_bracket_qty__():
    """A 40% partial entry fill scales the bracket down to 0.4."""
    b = MockBroker()
    events: list[BrokerEvent] = []
    engine, pos = _mk_engine_with_sink(b, events)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    assert len(b.exit_calls) == 1
    assert b.exit_calls[0].intent.qty == 1.0

    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.4, cumulative_filled=0.4,
        order_qty=1.0, price=50_000.0,
    ))
    engine.sync(BAR_TS + 60_000)

    assert len(b.modify_exit_calls) == 1
    old, new = b.modify_exit_calls[0]
    assert old.intent.qty == 1.0
    assert new.intent.qty == 0.4
    assert engine.active_intents["TP\0L"].qty == 0.4

    repair_events = [e for e in events if isinstance(e, LegPartialRepairedEvent)]
    assert len(repair_events) == 1
    assert repair_events[0].old_qty == 1.0
    assert repair_events[0].new_qty == 0.4


def __test_fee_netted_full_fill_amends_bracket_to_the_net_inventory__():
    """A base-coin fee shrinks what a spot buy actually received.

    The wire order completes in the GROSS domain (``order.filled_qty`` equals
    the dispatched qty), but the position-moving ``fill_qty`` the plugin
    reports is netted by the base-coin fee — the engine's entry fill ledger
    accumulates that net figure. The bracket must follow the ledger: a
    gross-sized exit leg sells more base than the run's spot inventory holds
    and quarantines the ledger (bybit-spot cycle 1, sell 0.01 vs inventory
    0.009995).
    """
    b = MockBroker()
    events: list[BrokerEvent] = []
    engine, pos = _mk_engine_with_sink(b, events)
    pos.entry_orders["L"] = _entry_order("L", 0.01)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -0.01, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    assert len(b.exit_calls) == 1
    assert b.exit_calls[0].intent.qty == 0.01

    exch = ExchangeOrder(
        id="xchg-1", symbol=SYMBOL, side="buy",
        order_type=OrderType.MARKET, qty=0.01,
        filled_qty=0.01, remaining_qty=0.0,
        price=None, stop_price=None, average_fill_price=50_000.0,
        status=OrderStatus.FILLED,
        timestamp=0.0, fee=0.000005, fee_currency="ETH",
    )
    engine.on_order_event(OrderEvent(
        order=exch, event_type='filled', fill_price=50_000.0,
        fill_qty=0.009995, timestamp=0.0,
        pine_id="L", leg_type=LegType.ENTRY,
    ))
    engine.sync(BAR_TS + 60_000)

    assert len(b.modify_exit_calls) == 1
    old, new = b.modify_exit_calls[0]
    assert old.intent.qty == 0.01
    assert new.intent.qty == 0.009995
    assert engine.active_intents["TP\0L"].qty == 0.009995


def _base_fee_entry_fill(pine_id: str, *, net: float, gross: float,
                         price: float = 50_000.0, xchg_id: str | None = None) -> OrderEvent:
    """A spot market buy whose base-coin fee shrinks the booked fill below the wire fill."""
    exch = ExchangeOrder(
        id=xchg_id or f"xchg-{pine_id}", symbol=SYMBOL, side="buy",
        order_type=OrderType.MARKET, qty=gross,
        filled_qty=gross, remaining_qty=0.0,
        price=None, stop_price=None, average_fill_price=price,
        status=OrderStatus.FILLED,
        timestamp=0.0, fee=gross - net, fee_currency="ETH",
    )
    return OrderEvent(
        order=exch, event_type='filled', fill_price=price,
        fill_qty=net, timestamp=0.0,
        pine_id=pine_id, leg_type=LegType.ENTRY,
    )


def _fee_netted_bracket(b: MockBroker) -> tuple[OrderSyncEngine, BrokerPosition]:
    """A 0.01 spot buy booked at 0.009995, its bracket amended to the net at the fill."""
    engine, pos = _mk_engine_with_sink(b, [])
    pos.entry_orders["L"] = _entry_order("L", 0.01)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -0.01, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    engine.on_order_event(_base_fee_entry_fill("L", net=0.009995, gross=0.01))
    engine.sync(BAR_TS + 60_000)
    assert engine.active_intents["TP\0L"].qty == 0.009995
    b.modify_exit_calls.clear()
    return engine, pos


def __test_fee_netted_bracket_keeps_the_net_qty_when_the_script_reissues_new_levels__():
    """A later-bar ``strategy.exit`` re-issue amends the levels, never back to the gross qty.

    The re-issued Pine exit is sized from the script's gross quantity again;
    amending the bracket to it oversold the run's spot inventory when the stop
    fired (measured live: bybit-spot cycle 348, sell 0.01 vs inventory 0.009995).
    """
    b = MockBroker()
    engine, pos = _fee_netted_bracket(b)

    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -0.01, "TP", limit=61_000.0, stop=46_000.0,
    )
    engine.sync(BAR_TS + 120_000)

    assert len(b.modify_exit_calls) == 1
    old, new = b.modify_exit_calls[0]
    assert old.intent.qty == 0.009995
    assert new.intent.qty == 0.009995
    assert (new.intent.tp_price, new.intent.sl_price) == (61_000.0, 46_000.0)
    assert engine.active_intents["TP\0L"].qty == 0.009995

    engine.sync(BAR_TS + 180_000)
    assert len(b.modify_exit_calls) == 1


def __test_fee_netted_bracket_amend_that_did_not_go_out_is_retried_by_the_next_sync__():
    """A fill-time net amend lost to a connection error is sent again by the next sync."""
    b = MockBroker()
    engine, pos = _mk_engine_with_sink(b, [])
    pos.entry_orders["L"] = _entry_order("L", 0.01)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -0.01, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    b.raise_on_next_modify_exit = ExchangeConnectionError("venue unreachable")
    engine.on_order_event(_base_fee_entry_fill("L", net=0.009995, gross=0.01))
    with pytest.raises(ExchangeConnectionError):
        engine.sync(BAR_TS + 60_000)
    assert engine.active_intents["TP\0L"].qty == 0.01

    engine.sync(BAR_TS + 120_000)

    assert [new.intent.qty for _, new in b.modify_exit_calls] == [0.009995, 0.009995]
    assert engine.active_intents["TP\0L"].qty == 0.009995


def __test_fill_amend_behind_an_exit_of_unknown_outcome_waits_for_its_verdict__():
    """A fill-time net amend waits while the exit's own dispatch has no verdict.

    The venue took the bracket but its answer was lost, then the entry fill
    asked for the net qty: the deferral escaped the event drain and ended the
    run with the position open (measured live: bybit-spot cycle 612). The fill
    is booked, nothing is sent, and the amend goes out once the parked
    dispatch turns up on the venue.
    """
    b = MockBroker()
    engine, pos = _mk_engine_with_sink(b, [])
    pos.entry_orders["L"] = _entry_order("L", 0.01)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -0.01, "TP", limit=60_000.0, stop=45_000.0,
    )
    b.raise_on_next_exit = OrderDispositionUnknownError(
        "answer lost", client_order_id="exit-coid",
    )
    engine.sync(BAR_TS)
    assert "exit-coid" in engine.pending_verification

    engine.on_order_event(_base_fee_entry_fill("L", net=0.009995, gross=0.01))
    engine.sync(BAR_TS + 60_000)

    assert pos.size == pytest.approx(0.009995)
    assert b.modify_exit_calls == []
    assert len(b.exit_calls) == 1
    assert engine.active_intents["TP\0L"].qty == 0.01, "the OLD intent stays active"

    b.open_orders = [replace(b._mk_order(b.exit_calls[0], 't'), client_order_id="exit-coid")]
    engine.sync(BAR_TS + 120_000)

    assert "exit-coid" not in engine.pending_verification
    assert [new.intent.qty for _, new in b.modify_exit_calls] == [0.009995]
    assert len(b.exit_calls) == 1
    assert engine.active_intents["TP\0L"].qty == 0.009995


def __test_exit_placed_after_a_fee_netted_fill_is_dispatched_at_the_net_qty__():
    """An exit the script first places on a bar after its entry filled covers only the net fill."""
    b = MockBroker()
    engine, pos = _mk_engine_with_sink(b, [])
    pos.entry_orders["L"] = _entry_order("L", 0.01)
    engine.sync(BAR_TS)
    engine.on_order_event(_base_fee_entry_fill("L", net=0.009995, gross=0.01))
    engine.sync(BAR_TS + 60_000)

    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -0.01, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS + 120_000)

    assert [env.intent.qty for env in b.exit_calls] == [0.009995]
    assert b.modify_exit_calls == []


def __test_tick_exit_resolved_on_a_fee_netted_fill_is_dispatched_at_the_net_qty__():
    """A tick-based exit armed by the entry fill goes out at the net fill, not gross then amended."""
    b = MockBroker()
    engine, pos = _mk_engine(b, mintick=1.0)
    pos.entry_orders["L"] = _entry_order("L", 0.01)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -0.01, "TP", profit_ticks=100.0, loss_ticks=50.0,
    )
    engine.sync(BAR_TS)
    assert "TP\0L" in engine.deferred_exits

    engine.on_order_event(_base_fee_entry_fill("L", net=0.009995, gross=0.01))
    engine.sync(BAR_TS)

    assert [env.intent.qty for env in b.exit_calls] == [0.009995]
    assert b.modify_exit_calls == []
    assert engine.active_intents["TP\0L"].qty == 0.009995


def __test_fee_netted_bracket_with_a_partly_filled_leg_is_not_amended_under_its_fill__():
    """After the bracket's own leg filled partly, a re-issue keeps the bracket's working qty.

    The venue order qty counts the filled part, so bounding the bracket to the
    exposure left after that fill would shrink the leg's remainder.
    """
    b = MockBroker()
    engine, pos = _fee_netted_bracket(b)
    tp_fill = _fill_event(
        'sell', 0.004, 60_000.0, pine_id="TP", leg=LegType.TAKE_PROFIT,
        xchg_id="xchg-TP", event_type='partial', filled_qty=0.004,
        remaining_qty=0.005995,
    )
    engine.on_order_event(replace(tp_fill, from_entry="L"))
    engine.sync(BAR_TS + 120_000)
    assert pos.size == pytest.approx(0.005995)
    assert b.modify_exit_calls == []

    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -0.01, "TP", limit=61_000.0, stop=46_000.0,
    )
    engine.sync(BAR_TS + 180_000)

    assert len(b.modify_exit_calls) == 1
    assert b.modify_exit_calls[0][1].intent.qty == 0.009995


def __test_gross_filled_bracket_reissue_keeps_the_script_qty__():
    """Where the booked fill equals the wire fill, a re-issue amends the levels at the script qty."""
    b = MockBroker()
    engine, pos = _mk_engine_with_sink(b, [])
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    engine.on_order_event(_fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    engine.sync(BAR_TS + 60_000)
    assert b.modify_exit_calls == []

    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=61_000.0, stop=46_000.0,
    )
    engine.sync(BAR_TS + 120_000)

    assert len(b.modify_exit_calls) == 1
    assert b.modify_exit_calls[0][1].intent.qty == 1.0


def __test_partially_filled_entry_bracket_reissue_stays_at_the_filled_qty__():
    """A re-issue while the entry is only partly filled does not size the bracket past the fill."""
    b = MockBroker()
    engine, pos = _mk_engine_with_sink(b, [])
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.4, cumulative_filled=0.4,
        order_qty=1.0, price=50_000.0,
    ))
    engine.sync(BAR_TS + 60_000)
    assert engine.active_intents["TP\0L"].qty == 0.4

    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=61_000.0, stop=46_000.0,
    )
    engine.sync(BAR_TS + 120_000)

    assert b.modify_exit_calls[-1][1].intent.qty == 0.4
    assert engine.active_intents["TP\0L"].qty == 0.4

    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.6, cumulative_filled=1.0,
        order_qty=1.0, price=50_000.0,
    ))
    engine.sync(BAR_TS + 180_000)
    assert engine.active_intents["TP\0L"].qty == 1.0


def _fee_netted_consumed_entry(b: MockBroker) -> tuple[OrderSyncEngine, BrokerPosition]:
    """A 0.01 spot market buy the venue completed, booked at 0.009995 net of its fee."""
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 0.01)
    engine.sync(BAR_TS)
    (ref,) = engine.order_mapping["L"]
    engine.on_order_event(_base_fee_entry_fill("L", net=0.009995, gross=0.01, xchg_id=ref))
    engine.sync(BAR_TS + 60_000)
    assert pos.size == pytest.approx(0.009995)
    assert len(b.entry_calls) == 1
    return engine, pos


def __test_fee_netted_completed_entry_marks_its_pine_order_fully_filled__():
    """The venue's completion closes the fee gap on the retained Pine entry order.

    ``strategy.exit`` binds the unfilled rest of a retained entry order as a
    pending add; left at the net 0.009995, the 5e-06 fee residue would be bound
    as a phantom pending entry and size the exit leg for it.
    """
    b = MockBroker()
    _engine, pos = _fee_netted_consumed_entry(b)

    assert pos.entry_orders["L"].filled_qty == 0.01


def __test_fee_netted_entry_reissued_by_the_script_dispatches_a_new_cycle__(monkeypatch):
    """A same-parameter ``strategy.entry`` re-issue over a fee-netted fill is a pyramid add.

    Measured live (bybit-spot cycle 348): the re-signalled ``L1`` add was
    swallowed as the sticky sentinel because the net fill never reached the
    gross qty, while the strategy runtime kept counting it as pending.
    """
    monkeypatch.setattr(lib._script, "pyramiding", 3, raising=False)
    b = MockBroker()
    engine, pos = _fee_netted_consumed_entry(b)
    engine.sync(BAR_TS + 120_000)
    assert len(b.entry_calls) == 1

    pos.entry_orders["L"] = _entry_order("L", 0.01)
    engine.sync(BAR_TS + 180_000)

    assert len(b.entry_calls) == 2


def __test_fee_netted_entry_superseded_with_new_parameters_is_not_amended__(monkeypatch):
    """A re-emitted entry with new parameters over a completed fee-netted fill is a fresh cycle."""
    monkeypatch.setattr(lib._script, "pyramiding", 3, raising=False)
    b = MockBroker()
    engine, pos = _fee_netted_consumed_entry(b)

    pos.entry_orders["L"] = _entry_order("L", 0.02)
    engine.sync(BAR_TS + 120_000)

    assert b.modify_entry_calls == []
    assert b.cancel_calls == []
    assert [env.intent.qty for env in b.entry_calls] == [0.01, 0.02]


def __test_keyed_close_over_a_fee_netted_entry_dispatches_without_cancelling__():
    """``strategy.close(id)`` over a completed fee-netted entry sends the close only.

    The consumed entry has no resting remainder: the cancel-then-close path
    would cancel the filled order and evict the protection of the residual.
    """
    b = MockBroker()
    engine, pos = _fee_netted_consumed_entry(b)

    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -0.005, order_type=_order_type_close,
        exit_id="Close entry(s) order L",
    )
    engine.sync(BAR_TS + 120_000)

    assert [env.intent.qty for env in b.close_calls] == [0.005]
    assert b.cancel_calls == []
    assert len(b.entry_calls) == 1


def __test_fee_netted_entry_reanchors_over_a_stale_close_slot_without_dispatch__():
    """The retained fee-netted entry re-anchors over a stale close slot, never re-executes."""

    b = MockBroker()
    engine, pos = _fee_netted_consumed_entry(b)
    engine._active_intents["L"] = CloseIntent(
        pine_id="L", symbol=SYMBOL, side="sell", qty=0.009995,
    )

    engine.sync(BAR_TS + 120_000)

    assert len(b.entry_calls) == 1
    assert b.close_calls == []
    assert b.cancel_calls == []
    assert isinstance(engine.active_intents["L"], EntryIntent)


def __test_same_id_add_fill_amends_the_bracket_to_the_whole_holding__(monkeypatch):
    """A same-id pyramid add filling partly grows the bracket, never shrinks it to the add's fill.

    The bracket covers every trade booked under the entry id: the 1.0 held
    plus each slice of the add.
    """
    monkeypatch.setattr(lib._script, "pyramiding", 3, raising=False)
    b = MockBroker()
    engine, pos = _mk_engine_with_sink(b, [])
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    (ref,) = engine.order_mapping["L"]
    engine.on_order_event(_fill_event('buy', 1.0, 50_000.0, pine_id="L", xchg_id=ref))
    engine.sync(BAR_TS + 60_000)
    assert engine.active_intents["TP\0L"].qty == 1.0

    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_000.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -2.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS + 120_000)
    assert len(b.entry_calls) == 2
    assert engine.active_intents["TP\0L"].qty == 1.0
    (add_ref,) = engine.order_mapping["L"]

    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.4, cumulative_filled=0.4,
        order_qty=1.0, price=49_000.0, xchg_id=add_ref,
    ))
    engine.sync(BAR_TS + 180_000)
    assert pos.size == pytest.approx(1.4)
    assert engine.active_intents["TP\0L"].qty == pytest.approx(1.4)

    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.6, cumulative_filled=1.0,
        order_qty=1.0, price=49_000.0, xchg_id=add_ref,
    ))
    engine.sync(BAR_TS + 240_000)
    assert engine.active_intents["TP\0L"].qty == pytest.approx(2.0)
    assert [new.intent.qty for _, new in b.modify_exit_calls] == pytest.approx([1.4, 2.0])


def __test_subsequent_partial_fill_emits_another_amend__():
    """Each partial fill with a new cumulative qty triggers a fresh amend."""
    b = MockBroker()
    events: list[BrokerEvent] = []
    engine, pos = _mk_engine_with_sink(b, events)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)

    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.3, cumulative_filled=0.3,
        order_qty=1.0, price=50_000.0,
    ))
    engine.sync(BAR_TS + 60_000)
    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.4, cumulative_filled=0.7,
        order_qty=1.0, price=50_000.0,
    ))
    engine.sync(BAR_TS + 120_000)

    assert len(b.modify_exit_calls) == 2
    assert b.modify_exit_calls[0][1].intent.qty == 0.3
    assert b.modify_exit_calls[1][1].intent.qty == 0.7


def __test_native_bracket_skips_partial_amend__():
    """tp_sl_bracket=NATIVE — the plugin/exchange tracks partial fills."""
    b = MockBroker(
        capabilities=ExchangeCapabilities(tp_sl_bracket=CapabilityLevel.NATIVE),
    )
    engine, pos = _mk_engine_with_policy(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)

    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.4, cumulative_filled=0.4,
        order_qty=1.0, price=50_000.0,
    ))
    engine.sync(BAR_TS + 60_000)

    assert b.modify_exit_calls == []
    # Bracket intent untouched: still the original 1.0 qty.
    assert engine.active_intents["TP\0L"].qty == 1.0


def __test_partial_fill_without_bracket_is_quiet__():
    """Entry without a paired exit → no amend, no event."""
    b = MockBroker()
    events: list[BrokerEvent] = []
    engine, pos = _mk_engine_with_sink(b, events)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)

    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.5, cumulative_filled=0.5,
        order_qty=1.0, price=50_000.0,
    ))
    engine.sync(BAR_TS + 60_000)

    assert b.modify_exit_calls == []
    assert events == []


def __test_overfill_is_capped_and_emits_leg_repair_failed__():
    """filled_qty > entry_intent.qty → cap at entry qty + LegRepairFailedEvent.

    The bracket was originally dispatched at 1.0; the cap lands it at 1.0
    again, so no second modify_exit is needed — the critical outcome is the
    :class:`LegRepairFailedEvent` surfacing the exchange anomaly.
    """
    b = MockBroker()
    events: list[BrokerEvent] = []
    engine, pos = _mk_engine_with_sink(b, events)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)

    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=1.2, cumulative_filled=1.2,
        order_qty=1.0, price=50_000.0,
    ))
    engine.sync(BAR_TS + 60_000)

    # Bracket qty stays at entry qty (cap), no redundant modify_exit.
    assert engine.active_intents["TP\0L"].qty == 1.0
    assert b.modify_exit_calls == []

    overfill = [e for e in events if isinstance(e, LegRepairFailedEvent)]
    assert len(overfill) == 1
    assert "overfill" in overfill[0].reason.lower()
    assert overfill[0].action_taken == 'capped'


def __test_overfill_after_partial_caps_at_entry_qty__():
    """0.4 partial amends to 0.4; follow-up 1.2 cumulative caps back at 1.0."""
    b = MockBroker()
    events: list[BrokerEvent] = []
    engine, pos = _mk_engine_with_sink(b, events)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)

    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.4, cumulative_filled=0.4,
        order_qty=1.0, price=50_000.0,
    ))
    engine.sync(BAR_TS + 60_000)

    # Second event over-reports 1.2 cumulative — cap at 1.0.
    engine.on_order_event(_partial_entry_event(
        pine_id="L", fill_delta=0.8, cumulative_filled=1.2,
        order_qty=1.0, price=50_000.0,
    ))
    engine.sync(BAR_TS + 120_000)

    # Two amends: 1.0 → 0.4 (first partial), 0.4 → 1.0 (second, capped).
    assert len(b.modify_exit_calls) == 2
    assert b.modify_exit_calls[0][1].intent.qty == 0.4
    assert b.modify_exit_calls[1][1].intent.qty == 1.0
    assert engine.active_intents["TP\0L"].qty == 1.0
    # The second amend carries the overfill flag.
    overfill = [e for e in events if isinstance(e, LegRepairFailedEvent)]
    assert len(overfill) == 1
    assert overfill[0].action_taken == 'capped'


# === Natural close cleanup ===========================================
# When a TP/SL/TRAILING_STOP/CLOSE leg fully closes the position
# (BrokerPosition.size hits 0), the engine must drop the entry +
# matching exit intents from ``_active_intents`` AND clear Pine's
# ``entry_orders`` / ``exit_orders`` dicts. Pine's ``strategy.exit``
# is unconditional in most scripts; only the simulator gates it via
# open trades. Without this cleanup the next bar's ``sync()`` rebuilds
# the same exit intent from the still-present dict entry and dispatches
# a pointless ``modify_exit`` against a position that no longer exists
# on the broker — which on Capital.com fails because the entry row is
# gone.


def _closing_fill_event(side: str, qty: float, price: float, *,
                        pine_id: str, from_entry: str,
                        leg: LegType = LegType.STOP_LOSS,
                        xchg_id: str = "xchg-close") -> OrderEvent:
    exch = ExchangeOrder(
        id=xchg_id, symbol=SYMBOL, side=side,
        order_type=OrderType.MARKET, qty=qty, filled_qty=qty,
        remaining_qty=0.0, price=None, stop_price=None,
        average_fill_price=price, status=OrderStatus.FILLED,
        timestamp=0.0, fee=0.0, fee_currency="",
    )
    return OrderEvent(
        order=exch, event_type='filled', fill_price=price,
        fill_qty=qty, timestamp=0.0,
        pine_id=pine_id, from_entry=from_entry, leg_type=leg,
    )


def __test_natural_close_cleans_entry_and_exit_intents__():
    """SL fill to flat wipes the entry intent, exit intent, and matching Pine-side dict entries.

    SL fill that brings position size to 0 must wipe the entry
    intent, the exit intent, and the matching Pine-side dict entries —
    otherwise Pine re-emits a stale exit on the next bar and the engine
    fires a pointless ``modify_exit`` against a closed position.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("Bracket", "L")] = _exit_order(
        "L", -1.0, "Bracket", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    assert "L" in engine.active_intents
    assert "Bracket\0L" in engine.active_intents

    # Entry fills — position opens, intents stay in tracking.
    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="L", leg=LegType.ENTRY,
    ))
    engine._drain_events()
    assert pos.size == 1.0

    # SL fires — position closes; cleanup must run.
    engine.on_order_event(_closing_fill_event(
        "sell", 1.0, 45_000.0,
        pine_id="L", from_entry="L", leg=LegType.STOP_LOSS,
    ))
    engine._drain_events()

    assert pos.size == 0.0, "SL fill must reduce position to flat"
    assert "L" not in engine.active_intents, (
        "entry intent must be dropped after natural close"
    )
    assert "Bracket\0L" not in engine.active_intents, (
        "exit intent must be dropped after natural close"
    )
    assert "L" not in pos.entry_orders, (
        "Pine entry_orders[L] must be cleared so next bar does not "
        "re-emit a modify against the closed position"
    )
    assert ("Bracket", "L") not in pos.exit_orders, (
        "Pine exit_orders[(Bracket, L)] must be cleared so next bar "
        "does not re-emit a stale Bracket exit"
    )


def __test_natural_close_partial_fill_does_not_cleanup__():
    """A partial closing fill that does not reach flat keeps the entry/exit intents intact.

    A partial closing fill that does NOT bring size to 0 must keep
    the entry/exit intents intact so the remainder can still close.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 2.0, limit=50_000.0)
    pos.exit_orders[("Bracket", "L")] = _exit_order(
        "L", -2.0, "Bracket", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)

    engine.on_order_event(_fill_event(
        "buy", 2.0, 50_000.0, pine_id="L", leg=LegType.ENTRY,
    ))
    engine._drain_events()
    assert pos.size == 2.0

    # Partial SL fill — size goes 2 → 1, not 0.
    partial = _closing_fill_event(
        "sell", 1.0, 45_000.0,
        pine_id="L", from_entry="L", leg=LegType.STOP_LOSS,
    )
    partial.event_type = 'partial'
    engine.on_order_event(partial)
    engine._drain_events()

    assert pos.size == 1.0
    assert "L" in engine.active_intents, "entry intent must survive partial close"
    assert "Bracket\0L" in engine.active_intents, "exit intent must survive partial close"
    assert "L" in pos.entry_orders
    assert ("Bracket", "L") in pos.exit_orders
