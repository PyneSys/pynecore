"""
Entry/exit bindings, FIFO settlement and pyramiding slots
"""
import logging
import time
from dataclasses import dataclass, replace

import pytest

from pynecore import lib
from pynecore.lib import strategy
from pynecore.core.broker.exceptions import (
    BracketAttachAfterFillRejectedError,
    OrderSkippedByPlugin,
)
from pynecore.core.broker.models import (
    INTENT_KEY_SEP,
    BracketAttachRejectContext,
    QuarantineKind,
    CapabilityLevel,
    CloseIntent,
    ExchangePosition,
    ExchangeCapabilities,
    ExitIntent,
    LegType,
    PendingDefensiveClose,
    PositionLeg,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.lib.strategy import Order, _order_type_close
from pynecore.core.broker.sync_engine import DEFENSIVE_CLOSE_RESOLUTION_GRACE_S

from ._harness import (
    SYMBOL,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _dispatched_close,
    _reversal_close_fill,
    _bracket_reject_exit_intent,
    _bracket_reject_error,
)


def __test_reissued_same_parameter_pyramid_entry_dispatches_fresh__():
    """A same-id, same-parameter re-issue over a consumed fill pyramids again.

    The filled entry stays in ``_active_intents`` as the sticky diff
    sentinel, and the retained book order re-derives a VALUE-equal intent
    every sync — that re-emission must stay a no-op. But a fresh
    ``strategy.entry`` call replaces the book slot with a NEW ``Order``
    instance; the simulator would fill it as another pyramid slice, so the
    engine must dispatch it as a fresh cycle under a bumped client order id
    (measured live: bybit-spot cycle 14, the swallowed add left the
    ``from_entry`` bracket sized over a fill that never came).
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 3
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1"))
    assert pos.size == 1.0
    assert len(b.entry_calls) == 1

    # Sticky re-emission: the SAME retained order instance stays a no-op.
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    # A fresh strategy.entry call replaces the slot with a NEW instance.
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    engine.sync(BAR_TS)

    assert [c.intent.pine_id for c in b.entry_calls] == ["L1", "L1"]
    # Same-bar re-issue: the consumed cycle's COID is spent, so the fresh
    # dispatch must mint the bumped retry instead of the deduped original.
    assert b.entry_calls[1].retry_seq == 1
    # The new cycle's fill ledger restarts from zero.
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_050.0, pine_id="L1",
                    xchg_id="xchg-9", fill_id="l1b-1"))
    assert pos.size == 2.0


def __test_native_bracket_fill_on_one_pyramid_deal_keeps_the_exit_armed__():
    """One deal's position-attached TP fill leaves the exit on its sibling deal.

    A venue with per-deal brackets (Capital.com) attaches a whole-row exit to
    every deal of a same-id pyramid and labels a TP fill with the PARENT's
    pine id and the deal's own id. The fill closes one trade; the exit still
    covers the surviving trade, so it must stay tracked with all its legs and
    its next re-emission must amend it — never a cancel that would strip the
    surviving deal's native protection (measured live: capitalcom cycle 356).
    """
    b = MockBroker(capabilities=ExchangeCapabilities(
        short_selling=CapabilityLevel.NATIVE, tp_sl_bracket=CapabilityLevel.NATIVE,
    ))
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 3
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1", xchg_id="deal-1",
                    fill_id="l1-a"))
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(
        _fill_event('buy', 1.0, 50_100.0, pine_id="L1", xchg_id="deal-2",
                    fill_id="l1-b"))
    pos.exit_orders[("L1-X", "L1")] = _exit_order(
        "L1", -2.0, "L1-X", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    key = "L1-X\0L1"
    assert key in engine.active_intents
    assert engine.active_intents[key].qty == 2.0
    assert not engine.active_intents[key].is_partial_qty_bracket
    legs = ["deal-1:tp", "deal-1:sl", "deal-2:tp", "deal-2:sl"]
    engine._order_mapping[key] = list(legs)

    engine._route_event(replace(
        _fill_event('sell', 1.0, 60_000.0, pine_id="L1",
                    leg=LegType.TAKE_PROFIT, xchg_id="deal-1", fill_id="tp-1"),
        from_entry=None,
    ))

    assert pos.size == 1.0
    assert [t.entry_id for t in pos.open_trades] == ["L1"]
    assert key in engine.active_intents
    assert engine.order_mapping[key] == legs
    assert ("L1-X", "L1") in pos.exit_orders
    assert b.cancel_calls == []

    pos.exit_orders[("L1-X", "L1")] = _exit_order(
        "L1", -1.0, "L1-X", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    assert b.cancel_calls == []
    assert [(old.intent.qty, new.intent.qty)
            for old, new in b.modify_exit_calls] == [(2.0, 1.0)]


def __test_reissued_entry_at_pyramiding_cap_is_dropped_like_the_simulator__():
    """A same-direction re-issue at the pyramiding cap never dispatches.

    The simulator drops the add when it processes the re-issued order
    (pyramiding <= open trades); the live diff must mirror the drop and
    consume the generation — one evaluation per fresh instance, no
    per-sync churn.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    # No ``pyramiding`` attribute on the stub script -> defaults to 1.
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1"))
    assert pos.size == 1.0

    reissued = _entry_order("L1", 1.0)
    pos.entry_orders["L1"] = reissued
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1
    # The generation is consumed: the pin now anchors the dropped instance.
    assert engine._entry_backing_orders["L1"] is reissued  # type: ignore[attr-defined]
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1


def __test_filled_close_all_retires_so_a_later_close_all_dispatches__():
    """A filled ``close_all`` slot must retire at flat, not swallow successors.

    ``close_all`` has no owning entry, so the per-entry flat teardown never
    pops its slot: left in place, every later ``close_all`` diffs against
    the already-filled slot and is silently dropped by the
    irreversible-market-close guard (measured live: bybit-spot cycle 14,
    only the run's FIRST flatten ever reached the venue).
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    assert pos.size == 1.0

    pos.exit_orders[("Close position order", None)] = Order(
        None, -1.0, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1
    close_id = engine.order_mapping[""][0]
    # The venue reports a close_all fill with NO entry id in either field.
    engine._route_event(  # type: ignore[attr-defined]
        replace(
            _fill_event('sell', 1.0, 50_100.0, pine_id="",
                        leg=LegType.CLOSE, xchg_id=close_id, fill_id="ca-1"),
            pine_id=None,
        ))
    assert pos.size == 0.0
    # The filled close_all state is fully retired.
    assert "" not in engine.active_intents
    assert ("Close position order", None) not in pos.exit_orders

    # Next ladder, next flatten: the second close_all must reach the venue.
    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    engine.sync(BAR_TS + 120_000)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_200.0, pine_id="L2",
                    xchg_id="xchg-8", fill_id="l2-1"))
    assert pos.size == 1.0
    pos.exit_orders[("Close position order", None)] = Order(
        None, -1.0, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 180_000)

    assert len(b.close_calls) == 2
    assert _dispatched_close(b.close_calls[1]).qty == 1.0


def __test_partial_fifo_close_keeps_a_pyramided_entry_alive__():
    """Retiring on the FIFO frontier must not drop an entry that still holds.

    With two trades under one id, a close that consumes only the older one
    leaves the entry live — its bracket and its diff slot are still owed.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)

    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    # A pyramid add under the same id: a second venue order's fill.
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L", xchg_id="xchg-1b",
                    fill_id="l-add"))
    assert pos.size == 2.0

    # A one-unit close consumes the older trade only.
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_000.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id="xchg-2"),
        pine_id=None, from_entry="L",
    ))

    assert any(trade.entry_id == "L" for trade in pos.open_trades)
    assert "L" in engine.active_intents


def __test_exit_fill_retires_its_own_entry_and_no_exit_is_dust_amended__():
    """An exit fill retires its own entry; a FIFO remainder never resizes an exit.

    Inverse legs of the same contract count book different base quantities,
    so S3's exit fill FIFO-closes S1's trade row and left it 1.4e-6 BTC, which
    the engine then tried to resize S1's exit to (bybit-inverse cycle 340).
    With the venue's least tradable quantity the row remainder moves onto S2
    and S3. The fill is bound to S3: S3's binding is spent and its exit
    retires, while S1 and S2 keep their bindings and their exits, and no exit
    is amended to a sub-contract size.
    """
    @dataclass
    class InverseBroker(MockBroker):
        @staticmethod
        def least_tradable_qty(price: float) -> float:
            return 1.0 / price

    b = InverseBroker()
    engine, pos = _mk_engine(b)
    legs = [("S1", 0.0019906400369125304), ("S2", 0.0019896564219125737),
            ("S3", 0.0019892553861395007)]
    for i, (pine_id, qty) in enumerate(legs, start=1):
        pos.entry_orders[pine_id] = _entry_order(pine_id, -qty)
        pos.exit_orders[(f"{pine_id}-X", pine_id)] = _exit_order(
            pine_id, qty, f"{pine_id}-X", stop=101_000.0)
        engine.sync(BAR_TS + i * 60_000)
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('sell', qty, 200.0 / qty, pine_id=pine_id,
                        xchg_id=f"xchg-{pine_id}"))
    s3_leg = engine.order_mapping[f"S3-X{chr(0)}S3"][0]

    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('buy', legs[2][1], 100_500.0, pine_id="S3-X",
                    leg=LegType.STOP_LOSS, xchg_id=s3_leg, fill_id="f-s3"),
        from_entry="S3",
    ))
    engine.sync(BAR_TS + 10 * 60_000)

    assert [trade.entry_id for trade in pos.open_trades] == ["S2", "S3"]
    assert pos.bound_exposure("S3")[0] == 0.0
    assert ("S3-X", "S3") not in pos.exit_orders
    assert "S3" not in engine.active_intents
    assert ("S1-X", "S1") in pos.exit_orders
    assert ("S2-X", "S2") in pos.exit_orders
    resized = [new.intent.qty for _old, new in b.modify_exit_calls]
    assert all(qty >= 1.0 / 100_500.0 for qty in resized), resized


def _open_bracketed_pyramid(b, engine, pos, legs):
    """Open ``(pine_id, qty)`` long legs in order, each with its own two-leg bracket."""
    for i, (pine_id, qty) in enumerate(legs, start=1):
        pos.entry_orders[pine_id] = _entry_order(pine_id, qty)
        pos.exit_orders[(f"{pine_id}-X", pine_id)] = _exit_order(
            pine_id, -qty, f"{pine_id}-X", limit=51_000.0, stop=49_000.0)
        engine.sync(BAR_TS + i * 60_000)
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('buy', qty, 50_000.0 + i, pine_id=pine_id,
                        xchg_id=f"xchg-{pine_id}"))


def _cancelled_exits(b, since: int = 0) -> list[tuple[str, str]]:
    """The ``(pine_id, from_entry)`` of every exit cancel dispatched after ``since``."""
    return [(envelope.intent.pine_id, envelope.intent.from_entry)
            for envelope in b.cancel_calls[since:]]


def __test_exit_fill_of_a_pyramid_add_cancels_only_its_own_bracket__(_live_strategy_calls):
    """An exit fill settles its own entry: the oldest entry's bracket survives FIFO.

    bybit-spot cycle c432: L1, L2, L3 open, each under its own bracket. L3-X's
    take-profit fills and the trade rows settle FIFO, consuming L1's row. The
    fill is bound to L3, so only L3-X's resting sibling is cancelled; L1 keeps
    its binding and both legs of L1-X. After L2-X fills the same way, one unit
    is left under the one bracket that covers it, and a script that issues
    its exits on every bar re-arms neither spent bracket.
    """
    b = MockBroker(two_leg_exits=True)
    engine, pos = _mk_engine(b)
    lib._script.position = pos
    lib._script.pyramiding = 3
    for i, pine_id in enumerate(("L1", "L2", "L3"), start=1):
        pos.entry_orders[pine_id] = _entry_order(pine_id, 1.0)
        engine.sync(BAR_TS + i * 60_000)
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('buy', 1.0, 50_000.0 + i, pine_id=pine_id,
                        xchg_id=f"xchg-{pine_id}"))
        strategy.exit(f"{pine_id}-X", from_entry=pine_id, limit=51_000.0, stop=49_000.0)
        engine.sync(BAR_TS + i * 60_000)
    keys = {pine_id: f"{pine_id}-X{INTENT_KEY_SEP}{pine_id}" for pine_id in ("L1", "L2", "L3")}
    legs = {pine_id: list(engine.order_mapping[key]) for pine_id, key in keys.items()}
    n_cancels = len(b.cancel_calls)

    for step, pine_id in enumerate(("L3", "L2"), start=1):
        tp, _sl = legs[pine_id]
        engine._route_event(replace(  # type: ignore[attr-defined]
            _fill_event('sell', 1.0, 51_000.0, pine_id=f"{pine_id}-X",
                        leg=LegType.TAKE_PROFIT, xchg_id=tp, fill_id=f"tp-{pine_id}"),
            from_entry=pine_id,
        ))
        assert pos.size == 3.0 - step

    # The rows settled FIFO; the bindings by the fills' own entries.
    assert [trade.entry_id for trade in pos.open_trades] == ["L3"]
    assert [binding.entry_id for binding in pos.bindings] == ["L1"]
    assert _cancelled_exits(b, n_cancels) == [("L3-X", "L3"), ("L2-X", "L2")]
    assert engine.order_mapping[keys["L1"]] == legs["L1"]
    assert keys["L2"] not in engine.active_intents
    assert keys["L3"] not in engine.active_intents

    # The script issues its exits on every bar: only L1-X has a target left,
    # and it rests unchanged.
    n_cancels = len(b.cancel_calls)
    n_exits = len(b.exit_calls)
    for pine_id in ("L1", "L2", "L3"):
        strategy.exit(f"{pine_id}-X", from_entry=pine_id, limit=51_000.0, stop=49_000.0)
    assert ("L2-X", "L2") not in pos.exit_orders
    assert ("L3-X", "L3") not in pos.exit_orders
    engine.sync(BAR_TS + 10 * 60_000)
    assert b.exit_calls[n_exits:] == []
    assert b.modify_exit_calls == []
    assert b.cancel_calls[n_cancels:] == []
    assert engine.order_mapping[keys["L1"]] == legs["L1"]


def __test_a_close_of_one_id_settles_that_entry_and_close_all_the_oldest__():
    """``strategy.close(id)`` is bound to its id; ``close_all`` walks the book.

    The keyed close of L3 consumes L1's trade row FIFO, yet it is L3 whose
    binding is spent: L3-X retires, L1 and L2 keep their brackets. A partial
    ``close_all`` fill is unbound and settles the oldest binding, L1's.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 3
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0), ("L2", 1.0), ("L3", 1.0)])
    keys = {pine_id: f"{pine_id}-X{INTENT_KEY_SEP}{pine_id}" for pine_id in ("L1", "L2", "L3")}
    n_cancels = len(b.cancel_calls)

    pos.exit_orders[("Close entry(s) order L3", "L3")] = Order(
        "L3", -1.0, order_type=_order_type_close, exit_id="Close entry(s) order L3",
    )
    engine.sync(BAR_TS + 10 * 60_000)
    close = _dispatched_close(b.close_calls[-1])
    assert close.pine_id == "L3"
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_500.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id=engine.order_mapping["L3"][0], fill_id="c-l3"),
        pine_id=None, from_entry="L3",
    ))

    assert pos.size == 2.0
    assert [trade.entry_id for trade in pos.open_trades] == ["L2", "L3"]
    assert [binding.entry_id for binding in pos.bindings] == ["L1", "L2"]
    assert _cancelled_exits(b, n_cancels) == [("L3-X", "L3")]
    assert keys["L1"] in engine.active_intents
    assert keys["L2"] in engine.active_intents
    assert keys["L3"] not in engine.active_intents

    n_cancels = len(b.cancel_calls)
    pos.exit_orders[("Close position order", None)] = Order(
        None, -2.0, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 11 * 60_000)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_500.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id=engine.order_mapping[""][0], fill_id="ca-1",
                    event_type='partial', remaining_qty=1.0))

    assert pos.size == 1.0
    assert [binding.entry_id for binding in pos.bindings] == ["L2"]
    assert _cancelled_exits(b, n_cancels) == [("L1-X", "L1")]
    assert keys["L2"] in engine.active_intents


def __test_a_one_way_close_leg_fill_is_bound_by_the_close_it_names__():
    """A one-way close-leg fill settles the binding of the entry its close targets.

    The one-way fan maps the close to its per-leg client order ids, so the
    fill's venue order id matches no mapping; the fill names the close it
    serves as ``from_entry``. That synthetic key is no entry id: read as
    one, the fill would settle FIFO and spend the older entry's binding while
    the closed leg was the target entry's.
    """
    b = MockBroker()
    engine, _pos = _mk_engine(b)
    synth_pine_id = "__pyne_marketable_exit__B-X\0B"
    intent = CloseIntent(pine_id=synth_pine_id, symbol=SYMBOL, side="sell", qty=1.0,
                         immediately=True, synthetic_kind='marketable_exit',
                         target_entry_id="B")
    engine._build_envelope(intent)  # type: ignore[attr-defined]
    engine._order_mapping[synth_pine_id] = ["coid-close:2"]  # type: ignore[attr-defined]
    event = replace(
        _fill_event('sell', 1.0, 50_500.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id="venue-close-77"),
        pine_id=None, from_entry=synth_pine_id,
    )
    assert engine._close_fill_entry_id(event) == "B"  # type: ignore[attr-defined]
    # The WS path labels the fill with the close key as ``pine_id``.
    assert engine._close_fill_entry_id(  # type: ignore[attr-defined]
        replace(event, pine_id=synth_pine_id, from_entry=None)) == "B"


def __test_a_vanished_defensive_target_settles_its_own_entry_not_the_older_leg__():
    """A defensive close whose target leg is gone keeps the older leg's stop armed.

    L2's bracket is refused and its leg vanished before the close read the
    legs (its fill withheld), while L1's leg stays open. The empty fan sends
    nothing; dropping the marker then would leave only an aggregate shrink,
    which the reconcile settles FIFO against L1 and retires L1's exit. The
    marker stays armed instead, and the stale-grace broker probe settles the
    reduction against L2's binding.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 2
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0), ("L2", 1.0)])
    l1_key = f"L1-X{INTENT_KEY_SEP}L1"
    n_cancels = len(b.cancel_calls)

    b.position_port = b
    b.raw_legs = [PositionLeg(leg_id="leg-L1", symbol=SYMBOL, side="buy", qty=1.0,
                              entry_price=50_001.0, open_time=0.0, unrealized_pnl=0.0,
                              entry_id="L1")]
    reject = BracketAttachAfterFillRejectedError(
        "bracket attach reject", position_deal_id='leg-L2', position_coid='coid-L2',
        symbol=SYMBOL, position_side='buy', qty=1.0, from_entry='L2',
    )
    exit_l2 = ExitIntent(pine_id='L2-X', from_entry='L2', symbol=SYMBOL, side='sell',
                         qty=1.0, tp_price=51_000.0, sl_price=49_000.0)
    with pytest.raises(OrderSkippedByPlugin):
        engine._handle_bracket_attach_after_fill_reject(exit_l2, reject)  # type: ignore[attr-defined]

    assert b.close_leg_calls == []
    assert 'L2' in engine._pending_defensive_close  # type: ignore[attr-defined]

    engine._pending_defensive_close['L2'] = replace(  # type: ignore[attr-defined]
        engine._pending_defensive_close['L2'],  # type: ignore[attr-defined]
        pending_since=engine._pending_defensive_close['L2'].pending_since  # type: ignore[attr-defined]
        - DEFENSIVE_CLOSE_RESOLUTION_GRACE_S - 60.0,
    )
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1.0, entry_price=50_001.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="isolated",
    )
    engine.reconcile()

    assert not engine.quarantined
    assert 'L2' not in engine._pending_defensive_close  # type: ignore[attr-defined]
    assert pos.size == 1.0
    assert [binding.entry_id for binding in pos.bindings] == ["L1"]
    assert ("L1-X", "L1") not in _cancelled_exits(b, n_cancels)
    assert l1_key in engine.active_intents


@pytest.mark.parametrize("target_entry_id", ["L2", None])
def __test_a_sibling_reduction_of_the_same_size_does_not_settle_an_open_defensive_target__(
        target_entry_id):
    """The grace probe does not settle a defensive target whose own leg is still open.

    L2's bracket is refused and the close read no L2 leg (a lagging read), so
    the marker stays armed. By the probe, L1's leg has closed instead: the
    aggregate shrank by exactly the marker's quantity, yet the venue still
    holds L2's leg, unprotected. The probe must not take the aggregate for
    L2's close; past the grace it keeps the marker armed and blocks new
    entries under the close's cause, whether or not the plugin attributes the
    surviving leg to its entry.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 2
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0), ("L2", 1.0)])

    b.position_port = b
    b.raw_legs = [PositionLeg(leg_id="leg-L1", symbol=SYMBOL, side="buy", qty=1.0,
                              entry_price=50_001.0, open_time=0.0, unrealized_pnl=0.0,
                              entry_id="L1")]
    reject = BracketAttachAfterFillRejectedError(
        "bracket attach reject", position_deal_id='leg-L2', position_coid='coid-L2',
        symbol=SYMBOL, position_side='buy', qty=1.0, from_entry='L2',
    )
    exit_l2 = ExitIntent(pine_id='L2-X', from_entry='L2', symbol=SYMBOL, side='sell',
                         qty=1.0, tp_price=51_000.0, sl_price=49_000.0)
    with pytest.raises(OrderSkippedByPlugin):
        engine._handle_bracket_attach_after_fill_reject(exit_l2, reject)  # type: ignore[attr-defined]
    assert 'L2' in engine._pending_defensive_close  # type: ignore[attr-defined]

    engine._pending_defensive_close['L2'] = replace(  # type: ignore[attr-defined]
        engine._pending_defensive_close['L2'],  # type: ignore[attr-defined]
        pending_since=engine._pending_defensive_close['L2'].pending_since  # type: ignore[attr-defined]
        - DEFENSIVE_CLOSE_RESOLUTION_GRACE_S - 60.0,
    )
    b.raw_legs = [PositionLeg(leg_id="leg-L2", symbol=SYMBOL, side="buy", qty=1.0,
                              entry_price=50_002.0, open_time=1.0, unrealized_pnl=0.0,
                              entry_id=target_entry_id)]
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1.0, entry_price=50_002.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="isolated",
    )
    engine.reconcile()

    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert 'defensive_close:L2' in engine._entry_block_causes  # type: ignore[attr-defined]
    assert 'L2' in engine._pending_defensive_close  # type: ignore[attr-defined]
    assert [binding.entry_id for binding in pos.bindings] == ["L1", "L2"]


def __test_a_partial_defensive_close_settles_while_its_target_leg_keeps_the_rest__():
    """A defensive close for part of an entry settles though its leg stays listed.

    L2 holds 2 units; its 1-unit exit is refused, so the defensive close takes
    1 unit off L2's leg. The close fill is withheld past the grace while the
    venue shows L2's leg at 1 unit and the aggregate down by 1: the leg holds
    no more than the entry's bound quantity minus the close, so the probe
    settles the close instead of blocking on the listed leg.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 2
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0), ("L2", 2.0)])

    b.position_port = b
    b.raw_legs = [
        PositionLeg(leg_id="leg-L1", symbol=SYMBOL, side="buy", qty=1.0,
                    entry_price=50_001.0, open_time=0.0, unrealized_pnl=0.0),
        PositionLeg(leg_id="leg-L2", symbol=SYMBOL, side="buy", qty=2.0,
                    entry_price=50_002.0, open_time=1.0, unrealized_pnl=0.0),
    ]
    reject = BracketAttachAfterFillRejectedError(
        "bracket attach reject", position_deal_id='leg-L2', position_coid='coid-L2',
        symbol=SYMBOL, position_side='buy', qty=1.0, from_entry='L2',
    )
    exit_l2 = ExitIntent(pine_id='L2-X', from_entry='L2', symbol=SYMBOL, side='sell',
                         qty=1.0, tp_price=51_000.0, sl_price=49_000.0)
    with pytest.raises(OrderSkippedByPlugin):
        engine._handle_bracket_attach_after_fill_reject(exit_l2, reject)  # type: ignore[attr-defined]
    assert 'L2' in engine._pending_defensive_close  # type: ignore[attr-defined]

    engine._pending_defensive_close['L2'] = replace(  # type: ignore[attr-defined]
        engine._pending_defensive_close['L2'],  # type: ignore[attr-defined]
        pending_since=engine._pending_defensive_close['L2'].pending_since  # type: ignore[attr-defined]
        - DEFENSIVE_CLOSE_RESOLUTION_GRACE_S - 60.0,
    )
    b.raw_legs = [
        PositionLeg(leg_id="leg-L1", symbol=SYMBOL, side="buy", qty=1.0,
                    entry_price=50_001.0, open_time=0.0, unrealized_pnl=0.0),
        PositionLeg(leg_id="leg-L2", symbol=SYMBOL, side="buy", qty=1.0,
                    entry_price=50_002.0, open_time=1.0, unrealized_pnl=0.0),
    ]
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=2.0, entry_price=50_001.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="isolated",
    )
    engine.reconcile()

    assert not engine.quarantined
    assert 'L2' not in engine._pending_defensive_close  # type: ignore[attr-defined]
    assert pos.size == 2.0


@pytest.mark.parametrize("target_closed", [False, True])
def __test_a_defensive_target_leg_is_judged_by_its_own_size_not_its_entrys__(target_closed):
    """The grace probe measures the target leg against its own size before the close.

    L2 holds 2 units in two venue legs of 1 unit each; its refused exit's
    defensive close targets ``leg-L2a``. By the probe the aggregate fell by
    the close's 1 unit. When L1's leg closed instead, ``leg-L2a`` still holds
    its whole unit: L2's bound quantity minus the close also equals 1, but the
    leg itself did not shrink, so the probe keeps the close pending and blocks
    new entries. When ``leg-L2a`` is gone,
    the close landed and the probe settles it.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 2
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0), ("L2", 2.0)])

    leg_l1 = PositionLeg(leg_id="leg-L1", symbol=SYMBOL, side="buy", qty=1.0,
                         entry_price=50_001.0, open_time=0.0, unrealized_pnl=0.0,
                         entry_id="L1")
    leg_l2a = PositionLeg(leg_id="leg-L2a", symbol=SYMBOL, side="buy", qty=1.0,
                          entry_price=50_002.0, open_time=1.0, unrealized_pnl=0.0,
                          entry_id="L2")
    leg_l2b = PositionLeg(leg_id="leg-L2b", symbol=SYMBOL, side="buy", qty=1.0,
                          entry_price=50_002.0, open_time=2.0, unrealized_pnl=0.0,
                          entry_id="L2")
    b.position_port = b
    b.raw_legs = [leg_l1, leg_l2a, leg_l2b]
    reject = BracketAttachAfterFillRejectedError(
        "bracket attach reject", position_deal_id='leg-L2a', position_coid='coid-L2',
        symbol=SYMBOL, position_side='buy', qty=1.0, from_entry='L2',
    )
    exit_l2 = ExitIntent(pine_id='L2-X', from_entry='L2', symbol=SYMBOL, side='sell',
                         qty=1.0, tp_price=51_000.0, sl_price=49_000.0)
    with pytest.raises(OrderSkippedByPlugin):
        engine._handle_bracket_attach_after_fill_reject(exit_l2, reject)  # type: ignore[attr-defined]
    marker = engine._pending_defensive_close['L2']  # type: ignore[attr-defined]
    assert marker.reject_context.position_leg_qty == 1.0

    engine._pending_defensive_close['L2'] = replace(  # type: ignore[attr-defined]
        marker, pending_since=marker.pending_since - DEFENSIVE_CLOSE_RESOLUTION_GRACE_S - 60.0,
    )
    b.raw_legs = [leg_l1, leg_l2b] if target_closed else [leg_l2a, leg_l2b]
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=2.0, entry_price=50_001.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="isolated",
    )
    if target_closed:
        engine.reconcile()
        assert not engine.quarantined
        assert 'L2' not in engine._pending_defensive_close  # type: ignore[attr-defined]
        assert pos.size == 2.0
    else:
        engine.reconcile()
        assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
        assert 'defensive_close:L2' in engine._entry_block_causes  # type: ignore[attr-defined]
        assert 'L2' in engine._pending_defensive_close  # type: ignore[attr-defined]
        assert [binding.entry_id for binding in pos.bindings] == ["L1", "L2"]


def __test_helper_reject_on_shared_leg(engine, entry_id):
    """Run the bracket-reject recovery for ``entry_id``'s 1-unit exit on ``leg-long``."""
    reject = BracketAttachAfterFillRejectedError(
        "bracket attach reject", position_deal_id='leg-long', position_coid=f'coid-{entry_id}',
        symbol=SYMBOL, position_side='buy', qty=1.0, from_entry=entry_id,
    )
    exit_intent = ExitIntent(pine_id=f'{entry_id}-X', from_entry=entry_id, symbol=SYMBOL,
                             side='sell', qty=1.0, tp_price=51_000.0, sl_price=49_000.0)
    with pytest.raises(OrderSkippedByPlugin):
        engine._handle_bracket_attach_after_fill_reject(exit_intent, reject)  # type: ignore[attr-defined]


@pytest.mark.parametrize("both_landed", [False, True])
def __test_a_shared_target_leg_shrink_waits_for_every_close_aimed_at_it__(both_landed):
    """Defensive closes aimed at one leg are judged together, never one by one.

    L1, L2 and L3 hold 1 unit each on one aggregated venue leg (one leg per
    side). The exits of L2 and L3 are refused, so two defensive closes target
    that leg, each read it at 3 units before dispatch, and both fills are
    withheld. When only L3's marker is past the grace and the leg is down by
    one unit, that unit may be L2's close: the probe neither settles L3 nor
    blocks, it waits. Once both markers are stale, a leg down by one unit
    proves one close missing and the probe blocks new entries under both
    closes' causes; a leg down by two settles both.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 3
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0), ("L2", 1.0), ("L3", 1.0)])

    b.position_port = b
    b.raw_legs = [PositionLeg(leg_id="leg-long", symbol=SYMBOL, side="buy", qty=3.0,
                              entry_price=50_002.0, open_time=0.0, unrealized_pnl=0.0)]
    __test_helper_reject_on_shared_leg(engine, 'L2')
    __test_helper_reject_on_shared_leg(engine, 'L3')
    markers = engine._pending_defensive_close  # type: ignore[attr-defined]
    assert markers['L2'].reject_context.position_leg_qty == 3.0
    assert markers['L3'].reject_context.position_leg_qty == 3.0

    past_grace = DEFENSIVE_CLOSE_RESOLUTION_GRACE_S + 60.0
    markers['L3'] = replace(markers['L3'], pending_since=markers['L3'].pending_since - past_grace)
    b.raw_legs = [replace(b.raw_legs[0], qty=2.0)]
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=2.0, entry_price=50_002.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="isolated",
    )
    engine.reconcile()

    assert not engine.quarantined
    assert set(markers) == {'L2', 'L3'}
    assert pos.size == 3.0

    markers['L2'] = replace(markers['L2'], pending_since=markers['L2'].pending_since - past_grace)
    if both_landed:
        b.raw_legs = [replace(b.raw_legs[0], qty=1.0)]
        b.position = replace(b.position, size=1.0)
        engine.reconcile()
        assert not engine.quarantined
        assert not markers
        assert pos.size == 1.0
    else:
        engine.reconcile()
        assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
        assert {'defensive_close:L2', 'defensive_close:L3'} <= set(
            engine._entry_block_causes)  # type: ignore[attr-defined]
        assert set(markers) == {'L2', 'L3'}


def __test_helper_shared_leg_with_two_defensive_closes(extra_legs):
    """L1, L2, L3 hold 1 unit each; L2 and L3 sit on ``leg-long`` with defensive closes on it.

    :param extra_legs: Further venue legs listed beside ``leg-long``; their
        sizes count in the venue aggregate.
    :return: ``(broker, engine, position)``.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 3
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0), ("L2", 1.0), ("L3", 1.0)])
    b.position_port = b
    b.raw_legs = [*extra_legs,
                  PositionLeg(leg_id="leg-long", symbol=SYMBOL, side="buy",
                              qty=3.0 - sum(leg.qty for leg in extra_legs),
                              entry_price=50_002.0, open_time=1.0, unrealized_pnl=0.0)]
    __test_helper_reject_on_shared_leg(engine, 'L2')
    __test_helper_reject_on_shared_leg(engine, 'L3')
    return b, engine, pos


def __test_one_close_of_a_shared_leg_does_not_settle_the_other__():
    """Two defensive closes of one leg keep separate settlement identities.

    Both closes reduce ``leg-long``. Only L2's close fill is booked; L3's has
    neither filled nor passed the grace. The reconcile's residual retry must
    not take L3's close for settled because L2's, aimed at the same leg,
    was: L3's marker stays armed and the run goes on.
    """
    b, engine, pos = __test_helper_shared_leg_with_two_defensive_closes([])
    markers = engine._pending_defensive_close  # type: ignore[attr-defined]
    assert markers['L2'].close_order_ref != markers['L3'].close_order_ref

    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_500.0, pine_id=markers['L2'].close_intent_key,
                    leg=LegType.CLOSE, xchg_id="venue-close-L2"),
        order=replace(_fill_event('sell', 1.0, 50_500.0, pine_id="").order,
                      id="venue-close-L2",
                      client_order_id=markers['L2'].close_client_order_id),
    ))
    assert 'L2' not in markers
    b.raw_legs = [replace(b.raw_legs[0], qty=2.0)]
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=2.0, entry_price=50_002.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="isolated",
    )
    engine.reconcile()

    assert not engine.quarantined
    assert set(markers) == {'L3'}
    assert pos.size == 2.0


def __test_a_booked_reduction_voids_the_target_leg_baselines__():
    """A leg baseline stops counting once the book has moved past it.

    L2 and L3 sit on ``leg-long`` (2 units, read as the baseline of both
    closes), L1 on its own leg. L2's close fill is booked, then L1's leg
    vanishes without a fill while L3's close never lands. The aggregate shrank
    by L3's unit and ``leg-long`` is one unit below the baseline, but that
    unit was L2's: the probe must not credit it to L3. With the baseline
    voided by the booked fill, the still-listed leg proves nothing and the
    probe keeps L3's close pending and blocks new entries.
    """

    leg_l1 = PositionLeg(leg_id="leg-L1", symbol=SYMBOL, side="buy", qty=1.0,
                         entry_price=50_001.0, open_time=0.0, unrealized_pnl=0.0,
                         entry_id="L1")
    b, engine, pos = __test_helper_shared_leg_with_two_defensive_closes([leg_l1])
    markers = engine._pending_defensive_close  # type: ignore[attr-defined]
    assert markers['L3'].reject_context.position_leg_qty == 2.0

    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_500.0, pine_id=markers['L2'].close_intent_key,
                    leg=LegType.CLOSE, xchg_id="venue-close-L2"),
        order=replace(_fill_event('sell', 1.0, 50_500.0, pine_id="").order,
                      id="venue-close-L2",
                      client_order_id=markers['L2'].close_client_order_id),
    ))
    assert set(markers) == {'L3'}
    markers['L3'] = replace(markers['L3'], pending_since=markers['L3'].pending_since
                            - DEFENSIVE_CLOSE_RESOLUTION_GRACE_S - 60.0)
    b.raw_legs = [replace(b.raw_legs[1], qty=1.0)]
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1.0, entry_price=50_002.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="isolated",
    )
    engine.reconcile()

    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert 'defensive_close:L3' in engine._entry_block_causes  # type: ignore[attr-defined]
    assert set(markers) == {'L3'}
    assert markers['L3'].reject_context.position_leg_qty is None
    assert pos.size == 2.0


def __test_a_baseline_void_is_in_memory_only_and_writes_nothing__():
    """Voiding leg baselines on a book move touches no journal row.

    L2 and L3 both hold a baseline of ``leg-long``. L1's take-profit books,
    so both baselines are void. The void must clear both in memory without
    a marker write, so a failing journal can neither keep one usable nor
    raise.
    """
    b, engine, pos = __test_helper_shared_leg_with_two_defensive_closes([])
    markers = engine._pending_defensive_close  # type: ignore[attr-defined]
    assert markers['L2'].reject_context.position_leg_qty == 3.0
    assert markers['L3'].reject_context.position_leg_qty == 3.0
    l1_leg = engine.order_mapping[f"L1-X{INTENT_KEY_SEP}L1"][0]
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 51_000.0, pine_id="L1-X",
                    leg=LegType.TAKE_PROFIT, xchg_id=l1_leg, fill_id="tp-l1"),
        from_entry="L1",
    ))
    assert pos.size == 2.0

    def failing_write(entry_id, marker):
        raise OSError("journal unavailable")

    engine._set_pending_defensive_close = failing_write  # type: ignore[method-assign]
    engine._void_leg_baselines_on_book_move()  # type: ignore[attr-defined]
    assert markers['L2'].reject_context.position_leg_qty is None
    assert markers['L3'].reject_context.position_leg_qty is None


def __test_a_replayed_leg_baseline_is_never_evidence__(tmp_path):
    """A target-leg baseline never reaches the journal, so it proves nothing after a restart.

    The prior process read ``leg-long`` at 3 units for L3's 1-unit close, then
    booked L2's close on the same leg and crashed. The venue now lists the leg
    at 2 units: that unit is L2's, and L3's close never landed. The journaled
    marker holds no baseline, so the replayed one has none either and the
    still-listed leg keeps L3's close unproven.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(strategy_id="t025", symbol=SYMBOL, timeframe="60",
                        account_id="testbroker-demo", label=None),
            script_source="src", script_path="t025.py",
        )
        ctx.upsert_order('coid-L3', symbol=SYMBOL, side='buy', qty=1.0, state='confirmed',
                         pine_entry_id='L3', filled_qty=1.0, extras={'kind': 'position'})
        marker = PendingDefensiveClose(
            entry_id='L3', close_intent_key='__pyne_defensive_close__coid-L3',
            close_order_ref='xchg-close-L3', pending_since=time.time(),
            reject_context=BracketAttachRejectContext(
                intent_key='Bracket\0L3', position_coid='coid-L3', position_side='buy',
                qty=1.0, symbol=SYMBOL, position_deal_id='leg-long', position_leg_qty=3.0,
            ),
        )
        payload = marker.to_extras_dict()
        assert 'position_leg_qty' not in payload['reject_context']
        ctx.upsert_order('coid-L3', extras={'kind': 'position',
                                            'defensive_close_pending': payload})

        b = MockBroker()
        b.position_port = b
        b.raw_legs = [PositionLeg(leg_id="leg-long", symbol=SYMBOL, side="buy", qty=2.0,
                                  entry_price=50_002.0, open_time=0.0, unrealized_pnl=0.0)]
        engine, _pos = _mk_engine(b, store_ctx=ctx)
        engine._replay_pending_defensive_closes()  # type: ignore[attr-defined]

        replayed = engine.pending_defensive_close['L3']
        assert replayed.reject_context.position_leg_qty is None
        assert engine._defensive_target_legs_verdict([replayed]) == (  # type: ignore[attr-defined]
            replayed, None,
        )


def __test_an_entry_keeps_its_pyramiding_slot_until_its_binding_is_spent__():
    """A pyramid slot frees only when its own entry's bound quantity is spent.

    TradingView (see :class:`~pynecore.lib.strategy._EntryBinding`): with
    L1 (1 unit) and L2 (3 units) under ``pyramiding=2``, one unit of L2's
    exit consumes L1's trade row FIFO, yet both entries still hold their
    slots, so a fresh same-direction re-issue stays dropped.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 2
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0), ("L2", 3.0)])
    l2_leg = engine.order_mapping[f"L2-X{INTENT_KEY_SEP}L2"][0]
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 51_000.0, pine_id="L2-X",
                    leg=LegType.TAKE_PROFIT, xchg_id=l2_leg, fill_id="tp-l2",
                    event_type='partial', remaining_qty=2.0),
        from_entry="L2",
    ))
    assert [trade.entry_id for trade in pos.open_trades] == ["L2"]
    assert pos.open_entry_count() == 2
    n_entries = len(b.entry_calls)

    pos.entry_orders["L2"] = _entry_order("L2", 3.0)
    engine.sync(BAR_TS + 10 * 60_000)

    assert len(b.entry_calls) == n_entries


def __test_native_bracket_fill_labelled_with_its_entry_settles_that_entry__():
    """A position-attached TP labelled ``pine_id=<entry>``, no ``from_entry``, is bound.

    Capital.com reports a deal's native take-profit under the parent entry's
    own pine id. L2's take-profit consumes L1's trade row FIFO, yet only L2
    is spent: L1 keeps its binding and its bracket.
    """
    b = MockBroker(capabilities=ExchangeCapabilities(
        short_selling=CapabilityLevel.NATIVE, tp_sl_bracket=CapabilityLevel.NATIVE,
    ))
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 2
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0), ("L2", 1.0)])
    n_cancels = len(b.cancel_calls)

    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 51_000.0, pine_id="L2",
                    leg=LegType.TAKE_PROFIT, xchg_id="deal-2", fill_id="tp-2"),
        from_entry=None,
    ))

    assert [trade.entry_id for trade in pos.open_trades] == ["L2"]
    assert [binding.entry_id for binding in pos.bindings] == ["L1"]
    assert f"L1-X{INTENT_KEY_SEP}L1" in engine.active_intents
    assert ("L1-X", "L1") in pos.exit_orders
    assert f"L2-X{INTENT_KEY_SEP}L2" not in engine.active_intents
    assert ("L1-X", "L1") not in _cancelled_exits(b, n_cancels)


def __test_defensive_close_settles_the_entry_it_protects__():
    """A defensive close is bound to the entry whose bracket the venue refused.

    With Old (older) and Long open, Long's bracket attach is rejected and the
    engine closes Long defensively. The close's trade rows settle FIFO and
    consume Old's row, yet it is Long's binding that is spent: Old keeps its
    binding and its tracking.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 2
    _open_bracketed_pyramid(b, engine, pos, [("Old", 1.0)])
    pos.entry_orders["Long"] = _entry_order("Long", 1.0)
    engine.sync(BAR_TS + 5 * 60_000)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_100.0, pine_id="Long", xchg_id="xchg-Long"))
    b.raise_on_next_exit = _bracket_reject_error()
    with pytest.raises(OrderSkippedByPlugin):
        engine._dispatch_new(_bracket_reject_exit_intent())  # type: ignore[attr-defined]
    close = _dispatched_close(b.close_calls[-1])
    assert "Long" in engine.pending_defensive_close

    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_000.0, pine_id=close.pine_id,
                    leg=LegType.CLOSE, xchg_id="xchg-dc", fill_id="dc-1"),
    ))

    assert pos.size == 1.0
    assert [trade.entry_id for trade in pos.open_trades] == ["Long"]
    assert [binding.entry_id for binding in pos.bindings] == ["Old"]
    assert "Long" not in engine.pending_defensive_close
    assert "Long" not in engine.active_intents
    assert "Old" in engine.active_intents
    assert f"Old-X{INTENT_KEY_SEP}Old" in engine.active_intents
    assert ("Old-X", "Old") in pos.exit_orders


def __test_an_exit_that_outlived_its_spent_parent_is_retired_not_dispatched__(caplog):
    """A Pine exit slot whose parent holds nothing on an open book never dispatches.

    L2's own take-profit spent its binding and the cleanup retired L2-X. A
    slot for it that comes back on a book built from fills (a cleanup a
    transient failure cut short) has nothing bound to its entry and no entry
    order still opening; sized from the script's qty it would close L1's
    unit. The sizing pass retires it instead. A book seeded without fills
    (a restart) attributes FIFO and is exempt, see
    ``__test_a_book_seeded_without_fills_never_retires_protection_it_does_not_bind__``.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 2
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0), ("L2", 1.0)])
    l2_leg = engine.order_mapping[f"L2-X{INTENT_KEY_SEP}L2"][0]
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 51_000.0, pine_id="L2-X",
                    leg=LegType.TAKE_PROFIT, xchg_id=l2_leg, fill_id="tp-l2"),
        from_entry="L2",
    ))
    assert pos.size == 1.0
    assert "L2" not in pos.entry_orders
    n_exits = len(b.exit_calls)

    pos.exit_orders[("L2-X", "L2")] = _exit_order(
        "L2", -1.0, "L2-X", limit=51_000.0, stop=49_000.0)
    with caplog.at_level(logging.WARNING):
        engine.sync(BAR_TS + 10 * 60_000)

    assert b.exit_calls[n_exits:] == []
    assert ("L2-X", "L2") not in pos.exit_orders
    assert f"L2-X{INTENT_KEY_SEP}L2" not in engine.active_intents
    assert f"L1-X{INTENT_KEY_SEP}L1" in engine.active_intents
    assert any("outlived its parent" in record.getMessage() for record in caplog.records)


def __test_a_book_seeded_without_fills_never_retires_protection_it_does_not_bind__():
    """An adoption-seeded book attributes FIFO: a missing binding cancels nothing.

    In session L1 holds the unit left after the c432 sequence under L1-X. A
    restart seeds the book from the journal, whose FIFO trim attributes the
    unit to L3, and reconstructs L1-X. Nothing is bound to L1 then, yet L1-X
    is the unit's protection: the book was not built from fills, so the
    spent-parent gate stands down and L1-X keeps resting.
    """
    b = MockBroker(two_leg_exits=True)
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 3
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0)])
    key = f"L1-X{INTENT_KEY_SEP}L1"
    legs = list(engine.order_mapping[key])

    pos.clear_entry_book()
    pos.open_trades.clear()
    pos.reconstruct_parent_trade(entry_id="L3", size=1.0, entry_price=50_000.0)
    assert not pos.book_faithful
    n_cancels = len(b.cancel_calls)
    engine.sync(BAR_TS + 10 * 60_000)

    assert ("L1-X", "L1") not in _cancelled_exits(b, n_cancels)
    assert engine.order_mapping[key] == legs
    assert ("L1-X", "L1") in pos.exit_orders


def __test_spent_pyramid_add_keeps_its_exit_for_the_resting_remainder__():
    """An add whose binding is spent while its entry order still works keeps its exit.

    L2's limit entry fills 0.5 of 1.0 and its take-profit closes that 0.5:
    L2's binding is spent, but the other 0.5 still rests on the venue. The
    entry intent and L2-X stay; once the remainder fills, the 0.5 sits under
    an L2-X bracket again.
    """
    b = MockBroker(two_leg_exits=True)
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 3
    _open_bracketed_pyramid(b, engine, pos, [("L1", 1.0)])
    pos.entry_orders["L2"] = _entry_order("L2", 1.0, limit=49_900.0)
    pos.exit_orders[("L2-X", "L2")] = _exit_order(
        "L2", -1.0, "L2-X", limit=51_000.0, stop=49_000.0)
    engine.sync(BAR_TS + 2 * 60_000)
    l2_order = engine.order_mapping["L2"][0]
    engine._route_event(_fill_event(  # type: ignore[attr-defined]
        'buy', 0.5, 49_900.0, pine_id="L2", xchg_id=l2_order, fill_id="l2-a",
        event_type='partial', filled_qty=0.5, remaining_qty=0.5))
    engine.sync(BAR_TS + 3 * 60_000)
    key = f"L2-X{INTENT_KEY_SEP}L2"
    tp = engine.order_mapping[key][0]
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 0.5, 51_000.0, pine_id="L2-X",
                    leg=LegType.TAKE_PROFIT, xchg_id=tp, fill_id="tp-l2"),
        from_entry="L2",
    ))
    n_exits = len(b.exit_calls)
    engine.sync(BAR_TS + 4 * 60_000)

    assert pos.size == 1.0
    assert "L2" in engine.active_intents
    assert engine.order_mapping["L2"] == [l2_order]
    assert ("L2-X", "L2") in pos.exit_orders
    # The re-armed bracket covers the remainder still working, not the order.
    assert [(call.intent.pine_id, call.intent.qty) for call in b.exit_calls[n_exits:]] == [
        ("L2-X", 0.5)]

    engine._route_event(_fill_event(  # type: ignore[attr-defined]
        'buy', 0.5, 49_900.0, pine_id="L2", xchg_id=l2_order, fill_id="l2-b",
        filled_qty=1.0))
    engine.sync(BAR_TS + 5 * 60_000)

    assert pos.size == 1.5
    assert pos.bound_exposure("L2")[0] == 0.5
    bracket = engine.active_intents[key]
    assert isinstance(bracket, ExitIntent) and bracket.qty == 0.5
    assert engine.order_mapping[key]
    assert f"L1-X{INTENT_KEY_SEP}L1" in engine.active_intents


def __test_reversal_close_labelled_with_the_reversing_id_spares_the_new_entry__():
    """A closing fill labelled with the REVERSING id must not wipe it.

    On a netting reversal some venues (cTrader) attribute the closing fill
    to the reversing intent's ``from_entry`` — the id that is about to
    OPEN. The label-derived cleanup would tear down the live new entry's
    tracking and bracket; the FIFO evidence (``record_fill`` consumed 'L')
    is authoritative and the label is only a fallback for fills with no
    FIFO walk. Measured on the cTrader lane: the wiped 'S' later swallowed
    four re-entry signals.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)

    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    assert pos.size == 1.0

    # Pine reverses short with S's fresh bracket: the engine dispatches the
    # reversal close and parks the raw entry.
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    pos.exit_orders[("S-X", "S")] = _exit_order("S", -1.0, "S-X", stop=51_000.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1

    # The venue attributes the closing fill to the reversing id 'S', not
    # the entry it actually consumed ('L').
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_100.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id="xchg-2"),
        pine_id=None, from_entry="S",
    ))
    assert pos.size == 0.0
    # The flat book dispatched the parked raw entry; the mislabelled close
    # must not have torn down its tracking or its bracket.
    assert "L" not in engine.active_intents
    assert "S" in engine.active_intents, \
        "the mislabelled close tore down the live reversing entry"

    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_100.0, pine_id="S", xchg_id="xchg-3"))
    assert pos.size == -1.0

    # The next reversal back to long must dispatch — 'L' was retired, so
    # once its close settles, the re-emitted entry is genuinely new.
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 2
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[1]), 1.0, 50_050.0,
                             xchg_id="xchg-rc2", fill_id="rc-2"))
    assert [call.intent.pine_id for call in b.entry_calls] == ["L", "S", "L"]


def __test_parent_labelled_tp_fill_retires_the_consumed_entrys_tracking__():
    """A TP fill labelled with the PARENT's pine_id must retire that parent.

    Plugins with position-attached brackets (Capital.com) report the TP/SL
    fill under the parent entry's own pine_id. The FIFO-cleanup guard's
    "own entry" exemption skipped it, so the consumed parent's entry + exit
    intents stayed active; the next same-name phase's exit then diffed as a
    MODIFY against a parent the venue closed long ago and the plugin's
    "no confirmed entry row" reject killed the run (capitalcom cycle 29,
    task #115). The surviving pyramid sibling must stay tracked.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)

    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X",
                                                  limit=51_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1"))
    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    engine.sync(BAR_TS + 60_000)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_010.0, pine_id="L2", xchg_id="xchg-2",
                    fill_id="l2-1"))
    assert pos.size == 2.0

    # The venue TP closes L1 in full, labelled with L1 itself; L2 survives.
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 51_000.0, pine_id="L1",
                    leg=LegType.TAKE_PROFIT, xchg_id="xchg-1",
                    fill_id="tp-1"))

    assert pos.size == 1.0
    assert "L1" not in engine.active_intents
    assert not any(
        isinstance(intent, ExitIntent) and intent.from_entry == "L1"
        for intent in engine.active_intents.values()
    )
    assert any(trade.entry_id == "L2" for trade in pos.open_trades)
