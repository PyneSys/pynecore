"""
Reconcile protection coverage: stale brackets, stop re-arm, orphan sweep
"""
import logging
import time
from dataclasses import replace
from types import SimpleNamespace
from decimal import Decimal

import pytest

from pynecore.core.broker.exceptions import ExchangeConnectionError
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import (
    EXTERNAL_FLATTEN_CONFIRM_GRACE_S,
    OrderSyncEngine,
    READ_OUTAGE_WARN_INTERVAL_S,
    STOP_FATE_VERDICT_CEILING_S,
)
from pynecore.core.broker.models import (
    BrokerEvent,
    ExchangePosition,
    ExitIntent,
    LegType,
    ProtectionRearmedUnverifiedEvent,
)
from pynecore.core.broker.software_partial_bracket_engine import PartialBracketLeg
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.store_helpers import LEG_KIND_SL_PARTIAL, LEG_STATE_ARMED
from pynecore.types.strategy import ADOPTED_STARTUP_ENTRY_ID

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _seed_book,
    _resting_leg,
)


def _spot_like_pyramid(
        b: MockBroker, store_ctx=None,
) -> tuple[OrderSyncEngine, BrokerPosition]:
    """Two fee-netted entries (0.009995 each) with two-leg software brackets."""

    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b, mintick=0.01, store_ctx=store_ctx)
    for i, (pine_id, price) in enumerate([("L2", 2489.0), ("L3", 2490.0)], start=1):
        pos.entry_orders[pine_id] = _entry_order(pine_id, 0.009995)
        pos.exit_orders[(f"{pine_id}-X", pine_id)] = _exit_order(
            pine_id, 0.009995, f"{pine_id}-X", limit=2492.0, stop=2488.5)
        engine.sync(BAR_TS + i * 60_000)
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('buy', 0.009995, price, pine_id=pine_id,
                        xchg_id=f"xchg-{pine_id}"))
    assert pos.size == pytest.approx(0.01999)
    # The fills are settled: the reduce-coverage pass judges the venue only
    # outside the recent-fill grace.
    engine._last_position_fill_monotonic = (
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)
    return engine, pos


def __test_reconcile_cancels_the_stale_bracket_whose_parent_no_longer_holds__():
    """Resting reduce orders above the held size cancel the stale bracket.

    The venue view is judged, not the book: whatever left the leg behind
    (here the cycle-274 shape — L2's exit still rests its full TP while
    the book holds a 0.00001 fee residual under L2), the resting reduce
    coverage exceeds the held inventory by a whole leg, and the exit whose
    parent holds less than half its leg size is the stale one. The
    rightly-sized L3 bracket must survive untouched.
    """
    b = MockBroker(two_leg_exits=True)
    engine, pos = _spot_like_pyramid(b)
    l2_key = f"L2-X{chr(0)}L2"
    l3_key = f"L3-X{chr(0)}L3"
    l2_tp = b.exit_calls[0]
    l3_tp = b.exit_calls[1]
    assert l2_tp.intent.from_entry == "L2" and l3_tp.intent.from_entry == "L3"

    # The book after L2's SL leg filled and the FIFO walk ate L1's residual:
    # L2 keeps a sub-step residual, L3 is whole.
    _seed_book(pos, {"L2": 0.00001})
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.010005, entry_price=2489.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0,
        margin_mode="cash",
    )
    l2_ids = engine.order_mapping[l2_key]
    l3_ids = engine.order_mapping[l3_key]
    template = b._mk_order(l2_tp, 't')
    b.open_orders = [
        _resting_leg(replace(template, id=l2_ids[0], side="sell"),
                     qty=0.00999, price=2492.0),
        _resting_leg(replace(template, id=l3_ids[0], side="sell"),
                     qty=0.00999, price=2492.0),
        _resting_leg(replace(template, id=l3_ids[1], side="sell"),
                     qty=0.00999, stop=2488.5),
    ]
    n_cancels = len(b.cancel_calls)

    engine.reconcile()

    cancelled = [(c.intent.pine_id, c.intent.from_entry)
                 for c in b.cancel_calls[n_cancels:]]
    assert cancelled == [("L2-X", "L2")]
    assert l2_key not in engine.active_intents
    assert ("L2-X", "L2") not in pos.exit_orders
    assert l3_key in engine.active_intents
    assert engine.order_mapping[l3_key] == l3_ids
    assert pos.size == pytest.approx(0.010005)


def _add_pyramid_leg_l4(b: MockBroker, engine: OrderSyncEngine,
                        pos: BrokerPosition) -> str:
    """Dispatch a third market leg ``L4`` with its two-leg bracket; return its exit key."""
    pos.entry_orders["L4"] = _entry_order("L4", 0.009995)
    pos.exit_orders[("L4-X", "L4")] = _exit_order(
        "L4", 0.009995, "L4-X", limit=2495.0, stop=2486.0)
    engine.sync(BAR_TS + 180_000)
    key = f"L4-X{chr(0)}L4"
    template = b._mk_order(b.exit_calls[0], 't')
    legs = []
    for exit_key in (f"L2-X{chr(0)}L2", f"L3-X{chr(0)}L3", key):
        ids = engine.order_mapping[exit_key]
        legs.append(_resting_leg(replace(template, id=ids[0], side="sell"),
                                 qty=0.00999, price=2492.0))
        legs.append(_resting_leg(replace(template, id=ids[1], side="sell"),
                                 qty=0.00999, stop=2486.0))
    b.open_orders = legs
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.01999, entry_price=2489.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0,
        margin_mode="cash",
    )
    return key


def __test_reconcile_keeps_the_fresh_bracket_of_an_unbooked_market_entry__():
    """A just-dispatched pyramid leg's bracket is not stale while its fill is on the way.

    Live (bybit-spot cycle 399, L2-X): the market entry and its bracket went
    out in one sync, the venue balance still showed the earlier legs only
    and the fill was not in the book yet, so the new exit's parent held
    nothing. The coverage pass cancelled the fresh bracket and retired its
    Pine exit for good; the leg rode on unprotected.
    """
    b = MockBroker(two_leg_exits=True)
    engine, pos = _spot_like_pyramid(b)
    key = _add_pyramid_leg_l4(b, engine, pos)
    n_cancels = len(b.cancel_calls)

    engine.reconcile()

    assert b.cancel_calls[n_cancels:] == []
    assert key in engine.active_intents
    assert ("L4-X", "L4") in pos.exit_orders


def __test_reconcile_waits_for_the_venue_to_settle_a_booked_fill__(caplog):
    """A venue snapshot trailing a fill just booked is not an unexplained excess."""
    b = MockBroker(two_leg_exits=True)
    engine, pos = _spot_like_pyramid(b)
    key = _add_pyramid_leg_l4(b, engine, pos)
    engine._route_event(_fill_event(
        'buy', 0.009995, 2491.0, pine_id="L4", xchg_id=engine.order_mapping["L4"][0],
    ))
    n_cancels = len(b.cancel_calls)

    with caplog.at_level(logging.WARNING):
        engine.reconcile()

    assert b.cancel_calls[n_cancels:] == []
    assert key in engine.active_intents
    assert not [r for r in caplog.records if "reduce-coverage" in r.getMessage()]


def __test_reduce_coverage_read_outage_is_reported_once_per_interval__(caplog):
    """A failed open-orders read skips the coverage check with a throttled warning.

    Every reconcile pass runs the check, and a venue outage fails each of them:
    the skip line used to repeat on every pass (a dozen per minute through one
    REST outage, bybit-spot cycle 401). It now shares the read-outage throttle.
    """
    class _OrdersDownBroker(MockBroker):
        down: bool = False

        async def get_open_orders(self, symbol=None):
            if self.down:
                raise ExchangeConnectionError("orders read timed out")
            return await MockBroker.get_open_orders(self, symbol)

    b = _OrdersDownBroker()
    engine, _ = _mk_engine(b)
    held = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.01, entry_price=2500.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cash",
    )
    b.down = True
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        for _ in range(5):
            engine._check_reduce_coverage(held)  # type: ignore[attr-defined]
        skips = [rec for rec in caplog.records
                 if "reduce-coverage check skipped" in rec.getMessage()]
        assert len(skips) == 1
        engine._read_outage_warned_at -= READ_OUTAGE_WARN_INTERVAL_S + 1.0
        engine._check_reduce_coverage(held)  # type: ignore[attr-defined]
        skips = [rec for rec in caplog.records
                 if "reduce-coverage check skipped" in rec.getMessage()]
        assert len(skips) == 2


def __test_reconcile_leaves_rounding_sized_coverage_alone__(caplog):
    """A leg a hair larger than its fee-netted parent is rounding, not stale."""
    b = MockBroker(two_leg_exits=True)
    engine, pos = _spot_like_pyramid(b)
    l2_tp, l3_tp = b.exit_calls[0], b.exit_calls[1]
    template = b._mk_order(l2_tp, 't')
    legs = []
    for key in (f"L2-X{chr(0)}L2", f"L3-X{chr(0)}L3"):
        tp_id, sl_id = engine.order_mapping[key]
        legs.append(_resting_leg(replace(template, id=tp_id, side="sell"),
                                 qty=0.00999, price=2492.0))
        legs.append(_resting_leg(replace(template, id=sl_id, side="sell"),
                                 qty=0.00999, stop=2488.5))
    b.open_orders = legs
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.01999, entry_price=2489.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0,
        margin_mode="cash",
    )
    n_cancels = len(b.cancel_calls)
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine.reconcile()
    assert len(b.cancel_calls) == n_cancels
    assert len(engine.active_intents) == 4
    assert not [r for r in caplog.records if "coverage invariant" in r.getMessage()]
    assert l3_tp.intent.from_entry == "L3"


def __test_reconcile_rearms_missing_stop_protection__(caplog):
    """A held position whose stop legs are gone gets its brackets re-armed.

    The first pass only observes the deficit (a just-dispatched leg can be
    missing from one snapshot); the second consecutive pass retires every
    stop-declaring exit without a resting stop leg — cancelling the lone
    TP siblings — so the next sync dispatches fresh, full brackets.
    """
    b = MockBroker(two_leg_exits=True)
    engine, pos = _spot_like_pyramid(b)
    l2_tp = b.exit_calls[0]
    template = b._mk_order(l2_tp, 't')
    legs = []
    for key in (f"L2-X{chr(0)}L2", f"L3-X{chr(0)}L3"):
        tp_id, _sl_id = engine.order_mapping[key]
        legs.append(_resting_leg(replace(template, id=tp_id, side="sell"),
                                 qty=0.00999, price=2492.0))
    b.open_orders = legs
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.01999, entry_price=2489.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0,
        margin_mode="cash",
    )
    n_cancels = len(b.cancel_calls)
    n_exits = len(b.exit_calls)
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine.reconcile()
    # First observation: reported, nothing cancelled yet.
    assert len(b.cancel_calls) == n_cancels
    assert [r for r in caplog.records if "re-arming on the next pass" in r.getMessage()]
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine.reconcile()
    cancelled = sorted((c.intent.pine_id, c.intent.from_entry)
                       for c in b.cancel_calls[n_cancels:])
    assert cancelled == [("L2-X", "L2"), ("L3-X", "L3")]
    assert not any(isinstance(i, ExitIntent) for i in engine.active_intents.values())
    assert pos.size == pytest.approx(0.01999)
    # The script placed its exits once and does not re-emit them: the kept
    # Pine orders alone bring fresh two-leg brackets back on the next sync.
    engine.sync(BAR_TS + 10 * 60_000)
    assert len(b.exit_calls) == n_exits + 2
    assert all(len(ids) == 2 for key, ids in engine.order_mapping.items()
               if chr(0) in key)


def __test_stop_coverage_is_judged_per_exit_under_pyramiding__():
    """One pyramid parent losing its stop leg is re-armed even when the rest hold theirs.

    Both exits rest a TP; only L3's SL is gone. An aggregate ratio would call
    the position protected (one stop for half the size); the per-exit rule
    retires exactly L3-X so its full bracket comes back, and leaves L2-X alone.
    """
    b = MockBroker(two_leg_exits=True)
    engine, pos = _spot_like_pyramid(b)
    template = b._mk_order(b.exit_calls[0], 't')
    l2_key, l3_key = f"L2-X{chr(0)}L2", f"L3-X{chr(0)}L3"
    l2_tp, l2_sl = engine.order_mapping[l2_key]
    l3_tp, _l3_sl = engine.order_mapping[l3_key]
    b.open_orders = [
        _resting_leg(replace(template, id=l2_tp, side="sell"), qty=0.00999, price=2492.0),
        _resting_leg(replace(template, id=l2_sl, side="sell"), qty=0.00999, stop=2488.5),
        _resting_leg(replace(template, id=l3_tp, side="sell"), qty=0.00999, price=2492.0),
    ]
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.01999, entry_price=2489.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cash",
    )
    n_cancels = len(b.cancel_calls)
    engine.reconcile()  # first observation
    assert len(b.cancel_calls) == n_cancels
    engine.reconcile()
    cancelled = [(c.intent.pine_id, c.intent.from_entry) for c in b.cancel_calls[n_cancels:]]
    assert cancelled == [("L3-X", "L3")]
    assert l2_key in engine.active_intents
    assert l3_key not in engine.active_intents


def __test_stop_coverage_leaves_position_attached_brackets_alone__(caplog):
    """A bracket set on the position is not a missing stop.

    Measured live (bybit cycles 265–270, 2026-10-13/14): the hedge account's
    one-way emulator attaches every bracket as a trading stop on the
    position-side legs, mapped to ``bracket:`` refs. No open order carries
    such an exit's stop, so the guard cancelled and re-sent every bracket
    — and, waiting on the journal row, re-armed it with an ERROR.
    """
    b = MockBroker(two_leg_exits=True)
    engine, _pos = _spot_like_pyramid(b)
    l2_key, l3_key = f"L2-X{chr(0)}L2", f"L3-X{chr(0)}L3"
    engine._order_mapping[l2_key] = ["bracket:0:coid-l2:tp", "bracket:0:coid-l2:sl"]  # noqa
    engine._order_mapping[l3_key] = ["bracket:1"]  # noqa
    b.open_orders = []
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.01999, entry_price=2489.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cash",
    )
    n_cancels = len(b.cancel_calls)
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine.reconcile()
        engine.reconcile()
    assert len(b.cancel_calls) == n_cancels
    assert l2_key in engine.active_intents
    assert l3_key in engine.active_intents
    assert not [r for r in caplog.records if "stop-coverage" in r.getMessage()]


def __test_stop_coverage_leaves_engine_trigger_partial_brackets_alone__(caplog):
    """An engine-trigger partial bracket's stop is not a missing stop.

    Measured live (bybit-inverse cycle 226, 2026-10-14): an exit converted
    to an engine-trigger partial bracket keeps its stop as an engine-watched
    leg that never rests on the venue. The guard waited on the leg's journal
    row, re-armed the bracket with an ERROR and repeated it every pass.
    """
    b = MockBroker(two_leg_exits=True)
    engine, _pos = _spot_like_pyramid(b)
    l2_key, l3_key = f"L2-X{chr(0)}L2", f"L3-X{chr(0)}L3"
    engine._order_mapping[l2_key] = ["bracket:0"]  # noqa
    engine._order_mapping[l3_key] = ["coid-l3-p0", "coid-l3-q0"]  # noqa
    engine._partial_bracket_engine.register_leg(PartialBracketLeg(  # noqa
        coid='coid-l3-q0', symbol=SYMBOL, pine_id='L3-X', from_entry='L3',
        leg_kind=LEG_KIND_SL_PARTIAL, leg_state=LEG_STATE_ARMED,
        side='sell', qty=0.00999, intent_key=l3_key, parent_pine_entry_id='L3',
        parent_entry_dispatch_ref='coid-l3', intent_partial_qty=0.00999,
        trigger_level=2480.0,
    ))
    b.open_orders = []
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.01999, entry_price=2489.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cash",
    )
    n_cancels = len(b.cancel_calls)
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine.reconcile()
        engine.reconcile()
    assert len(b.cancel_calls) == n_cancels
    assert l3_key in engine.active_intents
    assert not [r for r in caplog.records if "stop-coverage" in r.getMessage()]


def _l3_stop_gone(b, engine, ctx):
    """Both exits rest a TP, only L2 its SL; L3's SL row is still live in the journal."""
    template = b._mk_order(b.exit_calls[0], 't')
    l2_key, l3_key = f"L2-X{chr(0)}L2", f"L3-X{chr(0)}L3"
    l2_tp, l2_sl = engine.order_mapping[l2_key]
    l3_tp, l3_sl = engine.order_mapping[l3_key]
    b.open_orders = [
        _resting_leg(replace(template, id=l2_tp, side="sell"), qty=0.00999, price=2492.0),
        _resting_leg(replace(template, id=l2_sl, side="sell"), qty=0.00999, stop=2488.5),
        _resting_leg(replace(template, id=l3_tp, side="sell"), qty=0.00999, price=2492.0),
    ]
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.01999, entry_price=2489.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cash",
    )
    ctx.upsert_order(
        "sl-L3", symbol=SYMBOL, side="sell", qty=0.00999, state="confirmed",
        intent_key=l3_key, exchange_order_id=l3_sl, from_entry="L3",
        pine_entry_id="L3-X", extras={},
    )
    return l2_key, l3_key


def _stop_coverage_store(tmp_path):

    store = BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker")
    ctx = store.open_run(
        RunIdentity(strategy_id="t025", symbol=SYMBOL, timeframe="60",
                    account_id="testbroker-demo", label=None),
        script_source="src", script_path="t025.py",
    )
    return store, ctx


def __test_stop_rearm_waits_for_the_verdict_on_a_live_stop_row__(tmp_path, caplog):
    """A missing stop whose journal row is still live is not re-armed yet.

    The venue has not said why the stop vanished: its row is live, so the
    disappearance tracker is still checking it, and an external cancel must
    quarantine the run instead of being overridden. Once the verdict closes
    the row (a venue-driven or the bot's own cancel), the absence is
    explained and the regular two-pass re-arm follows.
    """
    store, ctx = _stop_coverage_store(tmp_path)
    with store:
        b = MockBroker(two_leg_exits=True)
        engine, _pos = _spot_like_pyramid(b, store_ctx=ctx)
        l2_key, l3_key = _l3_stop_gone(b, engine, ctx)
        n_cancels = len(b.cancel_calls)
        with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
            for _ in range(4):
                engine.reconcile()
        assert len(b.cancel_calls) == n_cancels
        waits = [r for r in caplog.records if "waiting for the venue's verdict" in r.getMessage()]
        assert len(waits) == 1 and "sl-L3" in waits[0].getMessage()
        assert l3_key in engine.active_intents

        ctx.close_order("sl-L3")
        engine.reconcile()  # first explained observation
        assert len(b.cancel_calls) == n_cancels
        engine.reconcile()
        cancelled = [(c.intent.pine_id, c.intent.from_entry) for c in b.cancel_calls[n_cancels:]]
        assert cancelled == [("L3-X", "L3")]
        assert l2_key in engine.active_intents
        assert l3_key not in engine.active_intents

        # The script does not re-emit its exit: the next sync re-arms the
        # full bracket from the kept Pine order.
        n_exits = len(b.exit_calls)
        engine.sync(BAR_TS + 10 * 60_000)
        rearmed = b.exit_calls[n_exits:]
        assert [(e.intent.pine_id, e.intent.from_entry) for e in rearmed] == [("L3-X", "L3")]
        assert rearmed[0].intent.sl_price is not None
        assert len(engine.order_mapping[l3_key]) == 2


def __test_stop_rearm_without_a_verdict_is_loud_after_the_ceiling__(tmp_path, caplog):
    """A verdict that never comes re-arms the stop after the ceiling, loudly.

    A lost cancel push with an unreadable order history leaves the row live
    for good; the position must not stay without its stop, so past
    STOP_FATE_VERDICT_CEILING_S the exit is retired for a fresh bracket with
    an ERROR, an audit event and a ProtectionRearmedUnverifiedEvent.
    """

    store, ctx = _stop_coverage_store(tmp_path)
    with store:
        b = MockBroker(two_leg_exits=True)
        engine, _pos = _spot_like_pyramid(b, store_ctx=ctx)
        events: list[BrokerEvent] = []
        engine._broker_event_sink = events.append  # type: ignore[attr-defined]
        l2_key, l3_key = _l3_stop_gone(b, engine, ctx)
        n_cancels = len(b.cancel_calls)
        engine.reconcile()
        assert len(b.cancel_calls) == n_cancels
        engine._stop_fate_pending_since[l3_key] -= STOP_FATE_VERDICT_CEILING_S  # type: ignore[attr-defined]
        with caplog.at_level(logging.ERROR, logger="pyne_core_logger"):
            engine.reconcile()
        cancelled = [(c.intent.pine_id, c.intent.from_entry) for c in b.cancel_calls[n_cancels:]]
        assert cancelled == [("L3-X", "L3")]
        assert l3_key not in engine.active_intents
        assert l2_key in engine.active_intents
        assert [r for r in caplog.records
                if r.levelno == logging.ERROR and "no verdict on the missing stop" in r.getMessage()]
        rearmed = [e for e in events if isinstance(e, ProtectionRearmedUnverifiedEvent)]
        assert len(rearmed) == 1
        assert rearmed[0].intent_key == l3_key and rearmed[0].from_entry == "L3"
        audit = ctx._store._conn.execute(  # type: ignore[attr-defined]
            "SELECT intent_key FROM events WHERE kind = 'stop_coverage_rearm_unverified'",
        ).fetchall()
        assert [row['intent_key'] for row in audit] == [l3_key]

        # A same-bar sync (calc_on_every_tick) re-arms the bracket from the
        # kept Pine order under a fresh client order id: the old bracket's id
        # is spent at the venue.
        spent = b.exit_calls[1]
        assert spent.intent.from_entry == "L3"
        n_exits = len(b.exit_calls)
        engine.sync(spent.bar_ts_ms)
        rearmed = b.exit_calls[n_exits:]
        assert [(e.intent.pine_id, e.intent.from_entry) for e in rearmed] == [("L3-X", "L3")]
        assert rearmed[0].intent.sl_price is not None
        assert (rearmed[0].bar_ts_ms, rearmed[0].retry_seq) != (spent.bar_ts_ms, spent.retry_seq)


def __test_stop_rearm_after_a_delayed_cancel_mints_fresh_ids__(tmp_path):
    """A re-arm cancel that lands only on retry still spends the old ids.

    ``execute_cancel`` returns ``False`` first: the exit stays parked and no
    bracket goes out beside the surviving TP. The next sync's retry lands the
    cancel and re-arms in the same pass; on the original bracket's bar the
    replacement must not reuse its client order id.
    """

    store, ctx = _stop_coverage_store(tmp_path)
    with store:
        b = MockBroker(two_leg_exits=True)
        engine, _pos = _spot_like_pyramid(b, store_ctx=ctx)
        _l2_key, l3_key = _l3_stop_gone(b, engine, ctx)
        engine.reconcile()
        engine._stop_fate_pending_since[l3_key] -= STOP_FATE_VERDICT_CEILING_S  # type: ignore[attr-defined]
        b.false_on_next_cancel = True
        n_cancels = len(b.cancel_calls)
        engine.reconcile()
        assert len(b.cancel_calls) == n_cancels + 1
        assert l3_key in engine._forced_cancel_pending  # type: ignore[attr-defined]
        assert l3_key not in engine.active_intents

        spent = b.exit_calls[1]
        assert spent.intent.from_entry == "L3"
        n_exits = len(b.exit_calls)
        engine.sync(spent.bar_ts_ms)
        assert l3_key not in engine._forced_cancel_pending  # type: ignore[attr-defined]
        rearmed = b.exit_calls[n_exits:]
        assert [(e.intent.pine_id, e.intent.from_entry) for e in rearmed] == [("L3-X", "L3")]
        assert rearmed[0].intent.sl_price is not None
        assert (rearmed[0].bar_ts_ms, rearmed[0].retry_seq) != (spent.bar_ts_ms, spent.retry_seq)
        assert len(engine.order_mapping[l3_key]) == 2


def __test_a_stop_filling_during_the_reconcile_reads_is_not_a_missing_stop__(tmp_path, caplog):
    """An SL fill that lands after the drain does not read as a missing stop.

    Measured live (bybit-inverse cycle 398, L-X): ``reconcile`` drained the
    queue, the position read still showed the parent, then the SL filled
    and the venue cancelled its TP sibling (reduce-only). The open-orders
    read listed neither leg, the plugin had closed the SL's journal row on
    the fill, and the fill waited unbooked in the queue — so the stop pass
    reported the closing parent as unprotected. The next pass books the
    fill and finds nothing to judge. Here the stop of the oldest parent
    fills, the trade the FIFO booking closes.
    """
    store, ctx = _stop_coverage_store(tmp_path)
    with store:
        b = MockBroker(two_leg_exits=True)
        engine, pos = _spot_like_pyramid(b, store_ctx=ctx)
        template = b._mk_order(b.exit_calls[0], 't')
        l2_key, l3_key = f"L2-X{chr(0)}L2", f"L3-X{chr(0)}L3"
        l2_tp, l2_sl = engine.order_mapping[l2_key]
        l3_tp, l3_sl = engine.order_mapping[l3_key]
        l3_legs = [
            _resting_leg(replace(template, id=l3_tp, side="sell"), qty=0.009995, price=2492.0),
            _resting_leg(replace(template, id=l3_sl, side="sell"), qty=0.009995, stop=2488.5),
        ]
        b.position = ExchangePosition(
            symbol=SYMBOL, side="long", size=0.01999, entry_price=2489.5,
            unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cash",
        )
        sl_fill = replace(
            _fill_event('sell', 0.009995, 2488.5, pine_id="L2-X", leg=LegType.STOP_LOSS,
                        xchg_id=l2_sl, fill_id="sl-l2-fill"),
            from_entry="L2",
        )
        tp_cancel = replace(
            _fill_event('sell', 0.009995, 2492.0, pine_id="L2-X", leg=LegType.TAKE_PROFIT,
                        xchg_id=l2_tp, event_type='cancelled', filled_qty=0.0),
            from_entry="L2", fill_qty=None, fill_price=None,
            cancel_reason='venue_reduce_only',
        )
        ctx.upsert_order(
            "sl-L2", symbol=SYMBOL, side="sell", qty=0.009995, state="confirmed",
            intent_key=l2_key, exchange_order_id=l2_sl, from_entry="L2",
            pine_entry_id="L2-X", extras={},
        )

        async def _sl_fills_between_the_reads(symbol=None):
            # The venue fills the SL after the position read: the plugin closes
            # the leg's journal row on the fill, the push lands in the queue,
            # and the open orders no longer list L2's legs.
            ctx.close_order("sl-L2")
            engine.on_order_event(tp_cancel)
            engine.on_order_event(sl_fill)
            return list(l3_legs)

        b.get_open_orders = _sl_fills_between_the_reads  # type: ignore[method-assign]
        n_cancels = len(b.cancel_calls)
        with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
            engine.reconcile()
        assert not [r for r in caplog.records if "stop-coverage" in r.getMessage()]
        assert len(b.cancel_calls) == n_cancels

        async def _settled_orders(symbol=None):
            return list(l3_legs)

        b.get_open_orders = _settled_orders  # type: ignore[method-assign]
        b.position = replace(b.position, size=0.009995)
        with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
            engine.reconcile()
            engine.reconcile()
        assert pos.size == pytest.approx(0.009995)
        assert l2_key not in engine.active_intents
        assert l3_key in engine.active_intents
        assert not [r for r in caplog.records if "stop-coverage" in r.getMessage()]


def __test_a_queued_cancel_of_the_stop_does_not_hide_its_absence__(caplog):
    """Only a queued fill settles a missing stop; a queued cancel push does not.

    The stop vanished and its cancel push landed after the drain: nothing
    of the parent filled, so the parent is still open without its stop and
    the pass reports it as usual.
    """
    b = MockBroker(two_leg_exits=True)
    engine, _pos = _spot_like_pyramid(b)
    template = b._mk_order(b.exit_calls[0], 't')
    l2_key, l3_key = f"L2-X{chr(0)}L2", f"L3-X{chr(0)}L3"
    l2_tp, l2_sl = engine.order_mapping[l2_key]
    l3_tp, l3_sl = engine.order_mapping[l3_key]
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.01999, entry_price=2489.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cash",
    )
    sl_cancel = replace(
        _fill_event('sell', 0.009995, 2488.5, pine_id="L2-X", leg=LegType.STOP_LOSS,
                    xchg_id=l2_sl, event_type='cancelled', filled_qty=0.0),
        from_entry="L2", fill_qty=None, fill_price=None,
    )

    async def _stop_cancelled_between_the_reads(symbol=None):
        engine.on_order_event(sl_cancel)
        return [
            _resting_leg(replace(template, id=l2_tp, side="sell"), qty=0.009995, price=2492.0),
            _resting_leg(replace(template, id=l3_tp, side="sell"), qty=0.009995, price=2492.0),
            _resting_leg(replace(template, id=l3_sl, side="sell"), qty=0.009995, stop=2488.5),
        ]

    b.get_open_orders = _stop_cancelled_between_the_reads  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine.reconcile()
    reports = [r.getMessage() for r in caplog.records if "stop-coverage" in r.getMessage()]
    assert len(reports) == 1 and "re-arming on the next pass" in reports[0]
    assert "L2-X|L2" in reports[0] and "L3-X" not in reports[0]


def __test_flat_close_retires_adopted_bracket_keyed_on_a_foreign_parent_id__(caplog):
    """A flat book must retire adopted exit legs keyed on the prior run's id.

    Startup adoption can seed the net exposure under the synthetic
    ``__adopted_startup__`` parent while the adopted protective leg of the
    SAME exposure keeps the prior run's real ``from_entry``. The close-fill
    cleanup keys on the FIFO-consumed ids only, so the adopted leg used to
    survive the flatten: its venue TP stayed resting against inventory the
    account no longer held and later filled into the flat book (negative
    spot ledger -> quarantine), while its sticky Pine-side reservation
    shrank every later exit under that id to the dust remainder and starved
    the re-entry (measured live: bybit-spot cycle 87).
    """

    b = MockBroker()
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b, mintick=0.01)

    # Startup-adopted state: net under the synthetic parent, the restored
    # bracket under the REAL prior-run parent 'L'.
    pos.size = 0.009995
    pos.sign = 1.0
    pos.avg_price = 2500.0
    pos.reconstruct_parent_trade(
        entry_id=ADOPTED_STARTUP_ENTRY_ID, size=0.009995, entry_price=2500.0,
    )
    pos.reconstruct_exit_order(
        pine_id="L-X", from_entry="L", side="sell", qty=0.00999,
        tp_price=2514.46, sl_price=None, trail_price=None, trail_offset=None,
    )
    engine.sync(BAR_TS)
    assert any(
        isinstance(intent, ExitIntent) and intent.from_entry == "L"
        for intent in engine.active_intents.values()
    )

    # Flat signal: the grid-floored close fill leaves sub-step dust and the
    # dust flatten books the position flat under the synthetic parent only.
    with caplog.at_level(logging.INFO):
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('sell', 0.00999, 2494.87, pine_id="",
                        leg=LegType.CLOSE, xchg_id="xchg-close"))

    assert pos.size == 0.0
    assert pos.open_trades == []
    # The retirement is the bot's own routine step: logged, never a warning.
    sweep = [rec for rec in caplog.records
             if "flat book left exit tracking" in rec.getMessage()]
    assert [rec.levelno for rec in sweep] == [logging.INFO]
    # The adopted leg must be retired with the book: no active exit intent,
    # no sticky Pine-side reservation, and its venue order cancelled.
    assert not any(
        isinstance(intent, ExitIntent) and intent.from_entry == "L"
        for intent in engine.active_intents.values()
    )
    assert not any(ex_key[1] == "L" for ex_key in pos.exit_orders)
    assert any(
        getattr(env.intent, 'from_entry', None) == "L"
        for env in b.cancel_calls
    )


def __test_flat_close_spares_the_bracket_of_a_still_pending_entry__():
    """The orphan-exit sweep must not touch a parent that is OPENING.

    A reversal / fresh signal can declare a new entry and its bracket in the
    same evaluation that flattens the book: the new parent has no open trade
    yet, but its exit state is owed to the fill that is about to land, not
    orphaned. The sweep keys on gone-parents only.
    """

    b = MockBroker()
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b, mintick=0.01)
    pos.size = 0.009995
    pos.sign = 1.0
    pos.avg_price = 2500.0
    pos.reconstruct_parent_trade(
        entry_id=ADOPTED_STARTUP_ENTRY_ID, size=0.009995, entry_price=2500.0,
    )
    # The script declares a fresh entry and its bracket while the close is
    # in flight — a declared pending entry owns its exit state.
    pos.entry_orders["N"] = _entry_order("N", 0.01, limit=2400.0)
    pos.exit_orders[("N-X", "N")] = _exit_order(
        "N", 0.01, "N-X", stop=2380.0)
    engine.sync(BAR_TS)

    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 0.00999, 2494.87, pine_id="",
                    leg=LegType.CLOSE, xchg_id="xchg-close"))

    assert pos.size == 0.0
    assert ("N-X", "N") in pos.exit_orders
    assert any(
        isinstance(intent, ExitIntent) and intent.from_entry == "N"
        for intent in engine.active_intents.values()
    )
    assert not any(
        getattr(env.intent, 'from_entry', None) == "N"
        for env in b.cancel_calls
    )


def __test_flat_close_retires_journal_only_adopted_legs__(tmp_path):
    """A flat book must retire adopted exit legs that exist ONLY in the journal.

    Cross-script rotation adopts the prior run's protective legs as durable
    journal rows, but the new script never declares those pine ids, so no
    in-memory intent or Pine order-book slot ever exists for them. The
    orphan-exit sweep used to walk only the in-memory tracking and retired
    nothing: the venue legs stayed armed after the flat close and later
    filled into empty inventory (measured live: bybit-spot cycle 90 — the
    prior pyramid cycle's three TP legs filled 11 minutes after the flat
    bot closed the adopted exposure, quarantining the spot ledger on
    negative inventory).
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src", script_path="t025.py",
        )
        b = MockBroker()
        b.spot_inventory_port = SimpleNamespace(
            position_dust_threshold=Decimal("0.00001"),
        )
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=0.01, store_ctx=ctx,
        )
        pos.size = 0.009995
        pos.sign = 1.0
        pos.avg_price = 2500.0
        pos.reconstruct_parent_trade(
            entry_id=ADOPTED_STARTUP_ENTRY_ID, size=0.009995,
            entry_price=2500.0,
        )
        # The prior run's bracket: startup-adopted journal rows under a
        # pine id ('L1') this script never declares.
        ctx.upsert_order(
            "test-l1x-t0", symbol=SYMBOL, side="sell", qty=0.00999,
            state="confirmed", intent_key="L1-X\0L1",
            exchange_order_id="X-TP-1", from_entry="L1", tp_level=2514.46,
            extras={"kind": "exit_leg", "leg": "tp", "exit_id": "L1-X"},
        )
        ctx.upsert_order(
            "test-l1x-s0", symbol=SYMBOL, side="sell", qty=0.00999,
            state="confirmed", intent_key="L1-X\0L1",
            exchange_order_id="X-SL-1", from_entry="L1", sl_level=2431.03,
            extras={"kind": "exit_leg", "leg": "sl", "exit_id": "L1-X"},
        )
        engine.sync(BAR_TS)

        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('sell', 0.00999, 2494.87, pine_id="",
                        leg=LegType.CLOSE, xchg_id="xchg-close"))

        assert pos.size == 0.0
        assert any(
            getattr(env.intent, 'from_entry', None) == "L1"
            for env in b.cancel_calls
        )


def __test_flat_close_retires_journal_only_legs_with_a_leg_suffixed_key__(tmp_path):
    """Leg rows keyed ``<exit>\\0<from_entry>\\0TP`` / ``\\0SL`` retire as their one exit.

    Capital.com journals each bracket leg under the exit's key plus a leg
    suffix. The durable recovery split such a key at its first separator,
    so the exit's ``from_entry`` read ``L1\\0TP`` and never matched the
    closed parent: the adopted legs were never cancelled, stayed live, and
    every later flat book re-flagged the parent as an orphan (measured
    live: capitalcom cycle 381, 45 warnings in one cycle; cycle 385, four).
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src", script_path="t025.py",
        )
        b = MockBroker()
        b.spot_inventory_port = SimpleNamespace(
            position_dust_threshold=Decimal("0.00001"),
        )
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=0.01, store_ctx=ctx,
        )
        pos.size = 0.01
        pos.sign = 1.0
        pos.avg_price = 2500.0
        pos.reconstruct_parent_trade(
            entry_id=ADOPTED_STARTUP_ENTRY_ID, size=0.01, entry_price=2500.0,
        )
        ctx.upsert_order(
            "test-l1x-t0", symbol=SYMBOL, side="sell", qty=0.01,
            state="confirmed", intent_key="L1-X\0L1\0TP",
            from_entry="L1", pine_entry_id="L1", tp_level=2514.46,
            extras={"leg_kind": "tp", "parent_deal_id": "D-1"},
        )
        ctx.upsert_order(
            "test-l1x-s0", symbol=SYMBOL, side="sell", qty=0.01,
            state="confirmed", intent_key="L1-X\0L1\0SL",
            from_entry="L1", pine_entry_id="L1", sl_level=2431.03,
            extras={"leg_kind": "sl", "parent_deal_id": "D-1"},
        )
        engine.sync(BAR_TS)

        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('sell', 0.01, 2494.87, pine_id="",
                        leg=LegType.CLOSE, xchg_id="xchg-close"))

        assert pos.size == 0.0
        cancels = [env.intent for env in b.cancel_calls
                   if getattr(env.intent, 'from_entry', None) == "L1"]
        assert [(c.pine_id, c.from_entry) for c in cancels] == [("L1-X", "L1")]


def __test_flat_close_spares_journal_legs_of_an_opening_parent__(tmp_path):
    """Journal-collected parents obey the same opening-parent guards.

    A journal exit-leg row whose parent has a declared pending entry in
    THIS run (a same-script restart replaying its own still-working entry
    and bracket) holds exit state for exposure that is about to exist —
    the flat-close sweep must not cancel its venue legs.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src", script_path="t025.py",
        )
        b = MockBroker()
        b.spot_inventory_port = SimpleNamespace(
            position_dust_threshold=Decimal("0.00001"),
        )
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=0.01, store_ctx=ctx,
        )
        pos.size = 0.009995
        pos.sign = 1.0
        pos.avg_price = 2500.0
        pos.reconstruct_parent_trade(
            entry_id=ADOPTED_STARTUP_ENTRY_ID, size=0.009995,
            entry_price=2500.0,
        )
        ctx.upsert_order(
            "test-nx-s0", symbol=SYMBOL, side="sell", qty=0.01,
            state="confirmed", intent_key="N-X\0N",
            exchange_order_id="X-SL-N", from_entry="N", sl_level=2380.0,
            extras={"kind": "exit_leg", "leg": "sl", "exit_id": "N-X"},
        )
        pos.entry_orders["N"] = _entry_order("N", 0.01, limit=2400.0)
        pos.exit_orders[("N-X", "N")] = _exit_order(
            "N", 0.01, "N-X", stop=2380.0)
        engine.sync(BAR_TS)

        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('sell', 0.00999, 2494.87, pine_id="",
                        leg=LegType.CLOSE, xchg_id="xchg-close"))

        assert pos.size == 0.0
        assert ("N-X", "N") in pos.exit_orders
        assert not any(
            getattr(env.intent, 'from_entry', None) == "N"
            for env in b.cancel_calls
        )


def __test_restart_on_a_flat_book_retires_journal_legs_of_gone_parents__(tmp_path):
    """A flat restart must cancel adopted exit legs whose parent owns nothing.

    The flat-close sweep only runs on a closing fill. When the prior
    process died between a venue-side TP fill and the cancel of its OCA
    sibling, the sibling SL rests on the venue under a parent no trade
    owns and the restart adopts its journal row; nothing closes that
    position again, so no fill ever triggers the sweep (measured live:
    bybit-inverse cycle 84 — two reduce-only SL stops of a short whose TPs
    filled while the lane was down survived the restart, armed to clip
    any later short). The first sync must retire them.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src", script_path="t025.py",
        )
        b = MockBroker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=0.01, store_ctx=ctx,
        )
        for parent in ("S2", "S3"):
            ctx.upsert_order(
                f"test-{parent.lower()}x-s0", symbol=SYMBOL, side="buy", qty=156.0,
                state="confirmed", intent_key=f"{parent}-X\0{parent}",
                exchange_order_id=f"X-SL-{parent}", from_entry=parent,
                sl_level=78307.9,
                extras={"kind": "exit_leg", "leg": "sl", "exit_id": f"{parent}-X"},
            )
        engine.sync(BAR_TS)

        assert pos.size == 0.0
        cancelled = {
            getattr(env.intent, 'from_entry', None) for env in b.cancel_calls
        }
        assert cancelled == {"S2", "S3"}


def __test_restart_on_a_flat_book_spares_journal_legs_of_an_opening_parent__(tmp_path):
    """The restart sweep obeys the opening-parent guard like the flat close.

    A same-script restart replays its own still-working entry and the
    bracket armed for it; the sweep runs after the entry reconstruction
    so that parent reads as opening and its journal leg stays.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src", script_path="t025.py",
        )
        b = MockBroker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=0.01, store_ctx=ctx,
        )
        ctx.upsert_order(
            "test-nx-s0", symbol=SYMBOL, side="sell", qty=0.01,
            state="confirmed", intent_key="N-X\0N",
            exchange_order_id="X-SL-N", from_entry="N", sl_level=2380.0,
            extras={"kind": "exit_leg", "leg": "sl", "exit_id": "N-X"},
        )
        pos.entry_orders["N"] = _entry_order("N", 0.01, limit=2400.0)
        pos.exit_orders[("N-X", "N")] = _exit_order(
            "N", 0.01, "N-X", stop=2380.0)
        engine.sync(BAR_TS)

        assert pos.size == 0.0
        assert ("N-X", "N") in pos.exit_orders
        assert not any(
            getattr(env.intent, 'from_entry', None) == "N"
            for env in b.cancel_calls
        )
