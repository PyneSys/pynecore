"""
Venue cancel classification: own, reduce-only, OCA, external
"""
import logging
import sqlite3
from dataclasses import replace

import pytest

from pynecore.core.broker.exceptions import OrderDispositionUnknownError
from pynecore.core.broker.idempotency import KIND_ENTRY
from pynecore.core.broker.models import (
    CANCEL_REASON_VENUE_REDUCE_ONLY,
    CANCEL_REASON_VENUE_REJECTED,
    QuarantineKind,
    CloseIntent,
    ExchangeOrder,
    OrderEvent,
    OrderStatus,
    OrderType,
    LegType,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.sync_engine import _ENTRY_REJECT_RETRY_CAP

from ._harness import (
    SYMBOL,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _live_working_order,
    _restart_identity,
    _mk_bracket_with_inflight_close,
    _reduce_only_cancel_event,
    _cancelled_event,
)


def __test_strategy_cancel_echo_logged_as_own_cancel__(caplog):
    """A venue CANCELLED echo of a strategy-requested cancel is not external.

    ``_dispatch_cancel`` tears down ``_order_mapping`` synchronously on a
    confirmed cancel, so the venue's follow-up ``CANCELLED`` push no longer
    matches an intent. The engine must recognise it as its OWN cancel via the
    expected-id ring and log ``strategy cancel confirmed``, not the misleading
    ``external cancel observed`` fallback.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    deal_id = engine._order_mapping["L"][0]

    # Strategy drops the entry -> synchronous confirmed cancel.
    del pos.entry_orders["L"]
    engine.sync(BAR_TS)
    assert "L" not in engine._order_mapping
    assert deal_id in engine._strategy_cancel_expected_ids

    cancelled = OrderEvent(
        order=ExchangeOrder(
            id=deal_id, symbol=SYMBOL, side='buy',
            order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.0,
            remaining_qty=1.0, price=50_000.0, stop_price=None,
            average_fill_price=None, status=OrderStatus.CANCELLED,
            timestamp=0.0, fee=0.0, fee_currency="",
        ),
        event_type='cancelled', fill_price=None, fill_qty=None,
        timestamp=0.0, pine_id=None, from_entry=None,
    )
    with caplog.at_level(logging.INFO, logger="pyne_core_logger"):
        engine._route_event(cancelled)
    messages = " ".join(rec.getMessage() for rec in caplog.records)
    assert "strategy cancel confirmed" in messages
    assert "external cancel observed" not in messages
    # One-shot: the id is consumed so a genuinely external later cancel of a
    # reused id would still be flagged.
    assert deal_id not in engine._strategy_cancel_expected_ids


def __test_reduce_only_bracket_cancel_during_bot_close_is_expected__():
    """A venue reduce-only cancel during a bot close is expected; the SL sibling is swept.

    When ``strategy.close`` flattens the position, Bybit auto-cancels the
    reduce-only TP limit (``cancelType=CancelByReduceOnly``) but leaves the
    conditional SL stop resting. The cancel is our own close's deterministic
    fallout, not an external operator cancel — the engine must recognise it,
    keep trading (no quarantine) and cancel the remaining bracket legs.
    """
    b = MockBroker()
    engine, pos, tp_id = _mk_bracket_with_inflight_close(b)

    engine._route_event(_reduce_only_cancel_event(tp_id))

    assert not engine._quarantined
    # The bracket intent's still-live SL leg is swept via a real cancel.
    swept = {(c.intent.pine_id, c.intent.from_entry) for c in b.cancel_calls}
    assert ("TP", "L") in swept
    # Tracking for the retired bracket is dropped so the next sync does not
    # re-diff it; the in-flight CloseIntent is left to settle.
    assert "TP\0L" not in engine.active_intents
    assert isinstance(engine.active_intents.get("L"), CloseIntent)
    assert ("TP", "L") not in pos.exit_orders


def __test_reduce_only_exit_cancel_without_bot_close_still_quarantines__():
    """Without a bot close in flight, a reduce-only exit cancel is external.

    The discriminator for the expected-cancel suppression is an active
    bot-initiated close for the same parent. An operator cancelling a
    reduce-only exit while no close is in flight is a genuine unexpected
    cancel and must still trip the ``on_unexpected_cancel`` quarantine.
    """
    b = MockBroker()
    engine, pos, tp_id = _mk_bracket_with_inflight_close(b)
    # Drop the in-flight close: no bot close is flattening the parent.
    engine._active_intents.pop("L", None)

    engine._route_event(_reduce_only_cancel_event(tp_id))

    assert engine._quarantined


def _mk_two_leg_bracket_without_close(b: MockBroker):
    """Entry L filled, bracket TP\\0L mapped to TWO legs, no close in flight.

    Returns ``(engine, pos, tp_id, sl_id)``. Mirrors the live-lab
    ``bybit_inverse_pyramid`` sequence at the instant the SL leg fires: no
    bot close is in flight — the position leaves through the bracket itself.
    """
    engine, pos, tp_id = _mk_bracket_with_inflight_close(b)
    engine._active_intents.pop("L", None)
    sl_id = "TP-sl-xchg"
    engine._order_mapping["TP\0L"].append(sl_id)
    return engine, pos, tp_id, sl_id


def _sl_leg_fill_event(order_id: str) -> OrderEvent:
    """The venue ``filled`` push for the bracket's conditional SL leg."""
    return replace(
        _fill_event("sell", 1.0, 45_000.0, pine_id="TP",
                    leg=LegType.STOP_LOSS, xchg_id=order_id,
                    fill_id="sl-fill-1"),
        from_entry="L",
    )


def __test_oca_cancel_ahead_of_queued_sibling_fill_is_expected__():
    """A venue OCA cancel ahead of its queued sibling fill does not quarantine.

    When the bracket's SL stop fills, Bybit auto-cancels the reduce-only TP
    limit — but the ``order``-topic cancel push can arrive before the
    ``execution``-topic fill push (measured: bybit-inverse cycle 11, L2-X and
    L3-X). Both sit in the same drain batch: the classifier must look ahead,
    recognise the queued sibling fill, trim only the dead TP leg and let the
    fill settle the position through the normal path.
    """
    b = MockBroker()
    engine, pos, tp_id, sl_id = _mk_two_leg_bracket_without_close(b)

    engine.on_order_event(_reduce_only_cancel_event(tp_id))
    engine.on_order_event(_sl_leg_fill_event(sl_id))
    engine._drain_events()

    assert not engine._quarantined
    # The SL fill settled the position; the bracket intent is retired.
    assert pos.size == 0.0
    assert "TP\0L" not in engine.active_intents
    assert "TP\0L" not in engine.order_mapping


def __test_oca_cancel_behind_a_routed_partial_sibling_fill_is_expected__():
    """An OCA cancel behind a sibling fill that leaves the parent alive does not quarantine.

    The fill-first ordering only reaches the cancelled classifier when the
    fill did NOT fully consume the parent — venue contract rounding on an
    inverse market can fill the SL leg slightly short of the entry, so the
    intent (and its mapping) stay live when the TP's CANCELLED echo routes
    right behind it (measured: bybit-inverse cycle 41, S2-X at bar 376 —
    the venue amended the TP to residual dust and cancelled it; the engine
    quarantined a healthy OCA teardown).
    """
    b = MockBroker()
    engine, pos, tp_id, sl_id = _mk_two_leg_bracket_without_close(b)

    # SL fill short of the 1.0 entry: residual exposure keeps the intent live.
    engine.on_order_event(replace(
        _fill_event("sell", 0.994, 45_000.0, pine_id="TP",
                    leg=LegType.STOP_LOSS, xchg_id=sl_id,
                    fill_id="sl-fill-1"),
        from_entry="L",
    ))
    engine.on_order_event(_reduce_only_cancel_event(tp_id))
    engine._drain_events()

    assert not engine._quarantined
    # Only the dead TP leg is trimmed; the intent survives for the residual.
    assert tp_id not in engine.order_mapping.get("TP\0L", [])
    assert pos.size != 0.0


def __test_oca_cancel_without_queued_sibling_fill_still_quarantines__():
    """A lone OCA cancel without a queued sibling fill still quarantines.

    An operator cancelling one reduce-only leg produces no sibling fill, so
    the same drain-batch machinery must still route the cancel through the
    ``on_unexpected_cancel`` quarantine path.
    """
    b = MockBroker()
    engine, pos, tp_id, sl_id = _mk_two_leg_bracket_without_close(b)

    engine.on_order_event(_reduce_only_cancel_event(tp_id))
    engine._drain_events()

    assert engine._quarantined


def _mk_multi_bracket_with_cross_entry_close(b: MockBroker):
    """Two entries L1/L2, each its own whole-row bracket; close(L1) in flight.

    Mirrors the live-lab ``bybit_linear_multi_entry_brackets`` sequence at the
    instant the venue reduce-only-cancels a leg of L2's bracket while the bot
    is flattening L1. On a netting venue both entries share one net position,
    so ``strategy.close(L1)`` shrinks it and Bybit drops an excess reduce-only
    leg — here L2's TP — even though L2 stays open.

    Returns ``(engine, pos, tp2_id, sl2_id)``. L2's bracket is mapped to TWO
    venue legs (the single-leg mock exit is augmented with a seeded SL id) so
    the leg-trim keeps a live sibling.
    """
    engine, pos = _mk_engine(b)
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    pos.exit_orders[("TP1", "L1")] = _exit_order(
        "L1", -1.0, "TP1", limit=60_000.0, stop=45_000.0,
    )
    pos.exit_orders[("TP2", "L2")] = _exit_order(
        "L2", -1.0, "TP2", limit=61_000.0, stop=46_000.0,
    )
    engine.sync(BAR_TS)
    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="L1", leg=LegType.ENTRY,
        xchg_id=engine._order_mapping["L1"][0],
    ))
    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="L2", leg=LegType.ENTRY,
        xchg_id=engine._order_mapping["L2"][0],
    ))
    tp2_id = engine._order_mapping["TP2\0L2"][0]
    # Model the second (conditional SL) leg the real plugin maps alongside the
    # TP: the single-leg mock exit only produced the TP id.
    sl2_id = "TP2-sl-xchg"
    engine._order_mapping["TP2\0L2"].append(sl2_id)
    # ``strategy.close(id="L1")`` dispatched, its fill not yet drained.
    engine._active_intents["L1"] = CloseIntent(
        pine_id="L1", symbol=SYMBOL, side="sell", qty=1.0,
    )
    return engine, pos, tp2_id, sl2_id


def _cross_entry_reduce_only_cancel_event(order_id: str) -> OrderEvent:
    """A venue ``cancelled`` push for L2's reduce-only TP leg."""
    return OrderEvent(
        order=ExchangeOrder(
            id=order_id, symbol=SYMBOL, side='sell',
            order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.0,
            remaining_qty=1.0, price=61_000.0, stop_price=None,
            average_fill_price=None, status=OrderStatus.CANCELLED,
            timestamp=0.0, fee=0.0, fee_currency="", reduce_only=True,
        ),
        event_type='cancelled', fill_price=None, fill_qty=None,
        timestamp=0.0, pine_id="TP2", from_entry="L2",
        leg_type=LegType.TAKE_PROFIT,
    )


def __test_cross_entry_reduce_only_cancel_during_bot_close_is_expected__():
    """A close that reduce-only-cancels another entry's leg keeps that entry's bracket.

    No quarantine either.

    On a netting / one-way venue the two entries share one net position, so
    ``strategy.close(L1)`` shrinks it and the venue drops an excess reduce-only
    leg belonging to L2 — a still-open entry NOT being closed. This is
    deterministic collateral of the bot's own close, not an external operator
    cancel: the engine must keep trading (no quarantine), trim only the dead
    leg, and leave L2's intent + its live SL leg intact (no defensive sweep).
    """
    b = MockBroker()
    engine, pos, tp2_id, sl2_id = _mk_multi_bracket_with_cross_entry_close(b)

    engine._route_event(_cross_entry_reduce_only_cancel_event(tp2_id))

    assert not engine._quarantined
    # L2's bracket intent survives with only its live SL leg mapped.
    assert "TP2\0L2" in engine.active_intents
    assert engine.order_mapping["TP2\0L2"] == [sl2_id]
    # The still-open sibling is NOT force-swept — no cancel dispatched for it.
    swept = {(c.intent.pine_id, c.intent.from_entry) for c in b.cancel_calls}
    assert ("TP2", "L2") not in swept
    # L2's Pine exit stays desired; the in-flight close of L1 is left to settle.
    assert ("TP2", "L2") in pos.exit_orders
    assert isinstance(engine.active_intents.get("L1"), CloseIntent)


def _cross_entry_reduce_only_sl_cancel_event(order_id: str) -> OrderEvent:
    """A venue ``cancelled`` push for L2's reduce-only conditional SL leg."""
    return OrderEvent(
        order=ExchangeOrder(
            id=order_id, symbol=SYMBOL, side='sell',
            order_type=OrderType.STOP, qty=1.0, filled_qty=0.0,
            remaining_qty=1.0, price=None, stop_price=46_000.0,
            average_fill_price=None, status=OrderStatus.CANCELLED,
            timestamp=0.0, fee=0.0, fee_currency="", reduce_only=True,
        ),
        event_type='cancelled', fill_price=None, fill_qty=None,
        timestamp=0.0, pine_id="TP2", from_entry="L2",
        leg_type=LegType.STOP_LOSS,
    )


def _settle_keyed_close_of_l1(engine, pos) -> None:
    """Model close(L1) settling: intent retired, L1's Pine orders leave the book.

    Mirrors the engine's keyed-close retirement ("close state retired") plus the
    next bar's Pine book after the trade closed — the script no longer holds
    L1's entry or its ``strategy.exit`` row, while L2 (still open, persistent
    Pine semantics) keeps both.
    """
    engine._active_intents.pop("L1", None)
    engine._order_mapping.pop("L1", None)
    del pos.entry_orders["L1"]
    del pos.exit_orders[("TP1", "L1")]


def __test_multi_entry_bracket_close_lifecycle_no_quarantine_no_halt__():
    """The multi-entry bracket close sequence ends without quarantine or halt.

    Full live-lab ``bybit_linear_multi_entry_brackets`` sequence: close(L1) with collateral
    cancel of L2's TP leg, then close(L2) sweeping its own bracket — no quarantine, no
    defensive close, clean convergence.

    Chains the two halves of the original failure (quarantine on the collateral
    cancel; halt via defensive close after the moot bracket re-emission) into
    the whole lifecycle from the evidence log. With the classification fix the
    surviving bracket intent is never swept, so the diff never re-emits the
    exit against a flat position and the 110017 → defensive-close → halt tail
    cannot start.
    """
    b = MockBroker()
    engine, pos, tp2_id, sl2_id = _mk_multi_bracket_with_cross_entry_close(b)
    exits_dispatched = len(b.exit_calls)

    # Venue reduce-only-cancels L2's TP as collateral of close(L1).
    engine._route_event(_cross_entry_reduce_only_cancel_event(tp2_id))
    assert not engine._quarantined
    assert engine.order_mapping["TP2\0L2"] == [sl2_id]

    # close(L1) fills and settles; next bar's book no longer holds L1.
    _settle_keyed_close_of_l1(engine, pos)
    engine.sync(BAR_TS)
    assert not engine._quarantined
    # L1's now-parentless bracket is retired via a real venue cancel; L2's
    # surviving bracket intent is adopted as-is — NOT re-dispatched.
    cancelled = {(c.intent.pine_id, c.intent.from_entry) for c in b.cancel_calls}
    assert ("TP1", "L1") in cancelled
    assert len(b.exit_calls) == exits_dispatched
    assert "TP2\0L2" in engine.active_intents

    # close(L2): the venue reduce-only-cancels L2's remaining SL leg — this
    # names the leg's OWN from_entry, so the whole bracket sweep applies.
    engine._active_intents["L2"] = CloseIntent(
        pine_id="L2", symbol=SYMBOL, side="sell", qty=1.0,
    )
    engine._route_event(_cross_entry_reduce_only_sl_cancel_event(sl2_id))
    assert not engine._quarantined
    assert "TP2\0L2" not in engine.active_intents
    assert ("TP2", "L2") not in pos.exit_orders

    # No defensive close was ever synthesised anywhere in the lifecycle.
    assert b.close_calls == []


def __test_cross_entry_cancel_of_last_leg_retires_and_redispatches_fresh__():
    """A sibling bracket losing both legs to collateral cancels is re-dispatched fresh.

    Both legs of the sibling's bracket collaterally cancelled: the intent is retired, the
    Pine exit stays desired, and the next sync re-dispatches it.

    When the venue drops BOTH the TP and the SL of a still-open sibling entry
    while another entry's close is in flight, the bracket has no venue presence
    left — the trim retires the intent but must NOT remove the Pine exit order,
    so the still-open entry regains protection through a fresh dispatch on the
    next sync instead of resting unprotected.
    """
    b = MockBroker()
    engine, pos, tp2_id, sl2_id = _mk_multi_bracket_with_cross_entry_close(b)
    exits_dispatched = len(b.exit_calls)

    engine._route_event(_cross_entry_reduce_only_cancel_event(tp2_id))
    engine._route_event(_cross_entry_reduce_only_sl_cancel_event(sl2_id))

    assert not engine._quarantined
    # Last mapped leg gone -> intent retired, but the Pine exit stays desired.
    assert "TP2\0L2" not in engine.active_intents
    assert "TP2\0L2" not in engine.order_mapping
    assert ("TP2", "L2") in pos.exit_orders

    # close(L1) settles; the next sync re-establishes L2's protection fresh.
    _settle_keyed_close_of_l1(engine, pos)
    engine.sync(BAR_TS)
    assert not engine._quarantined
    fresh = [c for c in b.exit_calls[exits_dispatched:]
             if c.intent.pine_id == "TP2"]
    assert len(fresh) == 1
    assert "TP2\0L2" in engine.active_intents
    assert b.close_calls == []


def __test_push_external_cancel_stop_quarantines_and_blocks_replace__():
    """A pushed cancel of a mapped bot order latches the quarantine and blocks re-placing.

    A venue-pushed cancel of a still-mapped bot order latches the quarantine under 'stop'
    and suppresses the strategy's next-bar re-dispatch — the fix for the operator-vs-bot
    re-place duel.
    """
    b = MockBroker()  # on_unexpected_cancel == "stop"
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1
    deal_id = engine.order_mapping["L"][0]

    engine._route_event(_cancelled_event(deal_id))

    assert engine.quarantined is True
    assert "L" not in engine.order_mapping
    assert "L" not in engine.active_intents

    # The Pine book still carries L, but the next sync must NOT re-place it:
    # the quarantine gate blocks the re-dispatch, so no duel.
    engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == 1


def __test_push_cancel_for_fully_filled_order_is_benign_echo__():
    """A cancelled push for a fully filled order is a benign echo, not an external cancel.

    A CANCELLED push whose order is FULLY FILLED is a post-fill bookkeeping echo, not an
    external cancel: there was nothing working left to cancel (measured on Capital.com cycle
    70 — the venue reported a netted-away entry CANCELLED 28 minutes after its complete
    fill). No quarantine, no teardown — the fill/close paths own the intent.
    """
    b = MockBroker()  # on_unexpected_cancel == "stop"
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    deal_id = engine.order_mapping["L"][0]

    engine._route_event(_cancelled_event(deal_id, filled_qty=1.0))

    assert engine.quarantined is False
    assert "L" in engine.order_mapping
    assert "L" in engine.active_intents


def __test_native_cancel_all_expected_is_precise_one_shot__():
    """A native bulk cancel retires the mapped orders without a quarantine, as a one-shot.

    A plugin native bulk cancel (``execute_cancel_all``) arms the engine's
    expected-cancel set via ``enqueue_native_cancel_all_expected`` BEFORE the
    venue call, so the follow-up ``CANCELLED`` pushes retire the mapped orders
    cleanly instead of tripping the ``on_unexpected_cancel`` quarantine. The
    arm snapshots only the orders mapped at marker time: a DIFFERENT order
    cancelled out from under the bot right after the bulk cancel is a genuine
    external cancel and must still quarantine — the arm is a precise per-id,
    one-shot latch, not a blanket symbol-wide suppression.
    """
    b = MockBroker()  # on_unexpected_cancel == "stop"
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.entry_orders["L2"] = _entry_order("L2", 1.0, limit=49_000.0)
    engine.sync(BAR_TS)
    deal_l = engine.order_mapping["L"][0]
    deal_l2 = engine.order_mapping["L2"][0]

    # The plugin arms the expected-cancel set (marker rides the event queue),
    # then the venue pushes CANCELLED for both bulk-cancelled orders.
    engine.enqueue_native_cancel_all_expected(SYMBOL)
    engine._event_queue.put(_cancelled_event(deal_l, pine_id="L"))
    engine._event_queue.put(_cancelled_event(deal_l2, pine_id="L2"))
    engine._drain_events()

    assert engine.quarantined is False
    assert "L" not in engine.order_mapping
    assert "L2" not in engine.order_mapping
    assert "L" not in engine.active_intents
    assert "L2" not in engine.active_intents

    # A NEW resting entry placed after the bulk cancel is not in the arm set;
    # an external cancel of it must still fire the quarantine.
    pos.entry_orders["L3"] = _entry_order("L3", 1.0, limit=48_000.0)
    engine.sync(BAR_TS + 60_000)
    deal_l3 = engine.order_mapping["L3"][0]
    engine._route_event(_cancelled_event(deal_l3, pine_id="L3"))

    assert engine.quarantined is True
    assert "L3" not in engine.order_mapping


def __test_push_external_cancel_under_an_unknown_policy_fails_closed_into_quarantine__():
    """An external cancel under an unknown policy fails closed into quarantine.

    'halt' is no policy any more: under an unknown policy a push-detected external cancel
    fails closed into the external-intervention quarantine, nothing propagates out of the
    event-application path, and the run goes on alive but inert.
    """
    b = MockBroker()
    b.on_unexpected_cancel = "halt"
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    deal_id = engine.order_mapping["L"][0]

    engine._route_event(_cancelled_event(deal_id))

    assert engine.quarantine_kind is QuarantineKind.EXTERNAL_INTERVENTION
    assert engine.venue_writes_blocked
    assert "L" not in engine.order_mapping


def __test_engine_initiated_cancel_does_not_trigger_policy__():
    """A cancel the engine dispatched itself never triggers the cancel policy.

    A cancel the engine itself dispatched (the strategy dropped the order) pops the mapping
    first, so the venue's later cancelled push lands in the 'external cancel observed'
    branch and never triggers the policy.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    deal_id = engine.order_mapping["L"][0]

    # Strategy drops L -> the engine dispatches its OWN cancel, popping the
    # mapping before any stream event for it arrives.
    del pos.entry_orders["L"]
    engine.sync(BAR_TS + 60_000)
    assert len(b.cancel_calls) == 1
    assert "L" not in engine.order_mapping

    # The venue now confirms that engine-initiated cancel on the stream.
    engine._route_event(_cancelled_event(deal_id))

    assert engine.quarantined is False


def __test_tracker_synthesized_cancel_does_not_reapply_policy__():
    """A tracker-synthesized cancel tears the mapping down without re-applying the policy.

    A cancelled event carrying ``from_disappearance_tracker`` tears down the mapping but
    does NOT re-run the policy — the tracker already applied it before emitting the event
    (no double quarantine / halt).
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    deal_id = engine.order_mapping["L"][0]

    engine._route_event(
        _cancelled_event(deal_id, from_disappearance_tracker=True),
    )

    # Teardown still ran (the tracker never touches ``_order_mapping``)...
    assert "L" not in engine.order_mapping
    # ...but the engine did NOT re-apply the policy.
    assert engine.quarantined is False


@pytest.mark.parametrize('declared', [
    pytest.param(False, id='undeclared'),
    pytest.param(True, id='declared_predecessor_ids'),
])
def __test_parked_modify_predecessor_cancel_is_not_unexpected__(declared):
    """A parked modify's predecessor cancel push is the engine's own, not unexpected.

    The default plugin modify is cancel + re-execute. When the REPLACEMENT submission parks
    (unknown disposition), the predecessor's ids stay in the mapping — its venue CANCELLED
    push confirms the engine's OWN cancel and must NOT fire the unexpected-cancel policy or
    tear down the parked verification state. A plugin that declares the exact predecessor
    ids it cancel-issued before the ambiguous replacement submission gets exactly those
    pushes consumed the same way.
    """
    b = MockBroker()  # on_unexpected_cancel == "stop"
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    deal_id = engine.order_mapping["L"][0]

    # The strategy moves the level; the plugin's cancel+re-execute modify
    # cancels the predecessor, then the replacement submission times out
    # ambiguously — the dispatch parks for verification.
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=51_000.0)
    b.raise_on_next_modify_entry = OrderDispositionUnknownError(
        "replacement submit timed out", client_order_id="coid-L-replacement",
        predecessor_cancel_ids=(deal_id,) if declared else None,
    )
    engine.sync(BAR_TS + 60_000)
    assert len(engine.pending_verification) == 1

    # The venue now pushes the CANCELLED for the predecessor the plugin
    # cancelled inside modify_entry — an engine-initiated cancel.
    engine._route_event(_cancelled_event(deal_id))

    assert engine.quarantined is False
    # The stale predecessor id was trimmed from the mapping, while the
    # parked verification state survives to resolve the replacement.
    assert "L" not in engine.order_mapping
    assert "L" in engine.active_intents
    assert len(engine.pending_verification) == 1


def __test_parked_modify_promoted_live_id_cancel_fires_policy__():
    """A cancel of a parked amend promoted live fires the policy as an external cancel.

    An atomic in-place amend that parks registers its OWN live order id as a possibly
    engine-cancelled predecessor (the engine cannot tell the modify shapes apart at park
    time). Once verification promotes that order LIVE from ``get_open_orders`` the marker
    must be dropped — a later operator cancel of the amended order is a GENUINE external
    cancel and must fire the unexpected-cancel policy, not be consumed silently as the
    predecessor confirmation.
    """
    b = MockBroker()  # on_unexpected_cancel == "stop"
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    deal_id = engine.order_mapping["L"][0]

    # The in-place amend times out ambiguously — the dispatch parks and
    # the still-live order id lands in the parked-cancel ring.
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=51_000.0)
    b.raise_on_next_modify_entry = OrderDispositionUnknownError(
        "amend timed out", client_order_id="coid-L-amend",
    )
    engine.sync(BAR_TS + 60_000)
    assert len(engine.pending_verification) == 1

    # The venue's open-orders view proves the amended order LIVE under
    # the parked COID — verification promotes it and retires the marker.
    b.open_orders = [replace(_live_working_order("coid-L-amend", order_id=deal_id),
                             price=51_000.0)]
    engine.sync(BAR_TS + 120_000)
    assert len(engine.pending_verification) == 0
    assert deal_id in engine.order_mapping["L"]

    # An operator now cancels the amended order out from under the bot.
    engine._route_event(_cancelled_event(deal_id))

    assert engine.quarantined is True
    assert "L" not in engine.order_mapping


def __test_parked_modify_declared_atomic_amend_cancel_fires_policy__():
    """A cancel push during a parked declared-atomic amend fires the policy at once.

    A plugin that declares the parked modify an atomic in-place amend
    (``predecessor_cancel_ids=()``) registers NOTHING in the parked-cancel ring — the engine
    issued no predecessor cancel, so a venue CANCELLED push during the still-unresolved park
    is a GENUINE external cancel and must fire the unexpected-cancel policy immediately,
    in-window.
    """
    b = MockBroker()  # on_unexpected_cancel == "stop"
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    deal_id = engine.order_mapping["L"][0]

    # The in-place amend times out ambiguously — the plugin declares the
    # shape: no predecessor cancel was issued.
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=51_000.0)
    b.raise_on_next_modify_entry = OrderDispositionUnknownError(
        "amend timed out", client_order_id="coid-L-amend",
        predecessor_cancel_ids=(),
    )
    engine.sync(BAR_TS + 60_000)
    assert len(engine.pending_verification) == 1

    # An operator cancels the order while the park is still unresolved.
    engine._route_event(_cancelled_event(deal_id))

    assert engine.quarantined is True
    assert "L" not in engine.order_mapping
    assert "L" not in engine.active_intents


def __test_parked_modify_teardown_retires_park_against_stale_snapshot__():
    """An external-cancel teardown retires the in-memory park against a stale snapshot.

    The external-cancel teardown retires the parked verification state IN-MEMORY too, in
    lockstep with the persisted rows — an eventually consistent ``get_open_orders`` snapshot
    that still lists the cancelled order under the parked COID must NOT re-promote the
    torn-down mapping on the next sync, and the modify rollback snapshot must not outlive
    the park either.
    """
    b = MockBroker()  # on_unexpected_cancel == "stop"
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    deal_id = engine.order_mapping["L"][0]

    # Declared atomic amend parks with an empty ring — an external cancel
    # during the park fires the policy and tears the key down.
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=51_000.0)
    b.raise_on_next_modify_entry = OrderDispositionUnknownError(
        "amend timed out", client_order_id="coid-L-amend",
        predecessor_cancel_ids=(),
    )
    engine.sync(BAR_TS + 60_000)
    assert len(engine.pending_verification) == 1

    engine._route_event(_cancelled_event(deal_id))

    assert engine.quarantined is True
    # The in-memory park died with the key at teardown time...
    assert len(engine.pending_verification) == 0
    # ...and the rollback snapshot did not outlive it.
    assert engine._modify_old_intents == {}

    # A stale open-orders snapshot still lists the cancelled order under
    # the parked COID — nothing is left to match it, so the cancelled
    # mapping must not resurrect.
    b.open_orders = [_live_working_order("coid-L-amend", order_id=deal_id)]
    engine.sync(BAR_TS + 120_000)
    assert "L" not in engine.order_mapping


def __test_venue_reduce_only_cancel_beside_its_sibling_fill_is_info__(caplog):
    """An SL hit that cancels its own reduce-only TP is the bracket working, not a warning.

    Measured live (bybit-inverse cycle 336): every bracket exit logged
    "exit leg ... cancelled by the venue itself (venue_reduce_only)" as a
    WARNING, because the venue tags the OCA fallout of the sibling's fill with
    its reduce-only reason. A lone cancel (no own sibling fill) still warns.
    """
    b = MockBroker()
    engine, pos, tp_id, sl_id = _mk_two_leg_bracket_without_close(b)

    with caplog.at_level(logging.INFO):
        engine.on_order_event(replace(
            _reduce_only_cancel_event(tp_id),
            cancel_reason=CANCEL_REASON_VENUE_REDUCE_ONLY,
        ))
        engine.on_order_event(_sl_leg_fill_event(sl_id))
        engine._drain_events()

    assert not engine._quarantined
    assert pos.size == 0.0
    trimmed = [r for r in caplog.records if "exit leg TP" in r.getMessage()]
    assert [r.levelno for r in trimmed] == [logging.INFO]


def __test_venue_reduce_only_cancel_with_reason_is_trimmed_not_quarantined__(caplog):
    """A cancel the venue attributes to reduce-only handling is trimmed, not quarantined.

    Measured live (bybit-inverse cycle 53): L3-X's SL fill shrank the shared
    net position, the venue amended L2-X's TP to the residual and cancelled it
    with ``cancelType=CancelByReduceOnly`` — no fill of L2-X's OWN sibling was
    anywhere near, so the batch classifiers could not clear it and the run was
    quarantined for the rest of the cycle. With the plugin passing the reason,
    the lone cancel must trim only the dead TP leg and keep the intent on its
    live SL leg.
    """
    b = MockBroker()
    engine, _, tp_id, sl_id = _mk_two_leg_bracket_without_close(b)

    with caplog.at_level(logging.WARNING):
        engine._route_event(replace(
            _reduce_only_cancel_event(tp_id),
            cancel_reason=CANCEL_REASON_VENUE_REDUCE_ONLY,
        ))

    assert not engine._quarantined
    assert engine.order_mapping.get("TP\0L") == [sl_id]
    assert "TP\0L" in engine.active_intents
    assert [r.levelno for r in caplog.records
            if "cancelled by the venue itself" in r.getMessage()] == [logging.WARNING]


def __test_venue_driven_cancel_of_a_spot_exit_leg_is_trimmed_not_quarantined__():
    """A spot exit leg is a plain sell on the venue, never a reduce-only order.

    The plugin enforces reduce-only in software on spot, so the venue's cancel
    push carries ``reduce_only=False``. The venue's own reason still decides:
    the dead leg is trimmed and its live sibling keeps the intent, exactly as
    the disappearance tracker would retire it.
    """
    b = MockBroker()
    engine, _, tp_id, sl_id = _mk_two_leg_bracket_without_close(b)
    spot_cancel = _reduce_only_cancel_event(tp_id)
    spot_cancel = replace(
        spot_cancel,
        order=replace(spot_cancel.order, reduce_only=False),
        cancel_reason=CANCEL_REASON_VENUE_REJECTED,
    )

    engine._route_event(spot_cancel)

    assert not engine._quarantined
    assert engine.order_mapping.get("TP\0L") == [sl_id]
    assert "TP\0L" in engine.active_intents


def __test_venue_driven_cancel_of_a_resting_entry_retires_it_without_policy__(tmp_path):
    """The venue refusing a resting entry is nobody's intervention.

    A ``CancelByCannotAffordOrderCost``-style cancel arrives on the private
    stream before the tracker ever sees the order missing. It retires the entry
    like a reject, is audited, and leaves the run free to place the entry again.
    """
    b = MockBroker()  # on_unexpected_cancel == "stop"
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        engine, pos = _mk_engine(b, store_ctx=ctx)
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS)
        assert len(b.entry_calls) == 1
        deal_id = engine.order_mapping["L"][0]

        engine._route_event(replace(
            _cancelled_event(deal_id), cancel_reason=CANCEL_REASON_VENUE_REJECTED,
        ))

        assert engine.quarantined is False
        assert "L" not in engine.order_mapping
        assert "L" not in engine.active_intents
        audited = list(ctx.iter_events_by_kind_since('venue_driven_cancel', 0))
        assert [e['cancel_reason'] for e in audited] == [CANCEL_REASON_VENUE_REJECTED]
        engine.sync(BAR_TS + 60_000)
        assert len(b.entry_calls) == 2, "the strategy's entry is placed again"
        ctx.close()


def __test_a_failed_audit_never_cuts_the_routing_short_and_lands_once__(tmp_path):
    """An audit write that fails is owed: the event's routing completes, the audit lands once."""
    b = MockBroker()
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        engine, pos = _mk_engine(b, store_ctx=ctx)
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS)
        deal_id = engine.order_mapping["L"][0]
        real_log_event = ctx.log_event
        failed: list[str] = []

        def log_event(kind, *args, **fields):
            if kind == 'venue_driven_cancel' and not failed:
                failed.append(kind)
                raise sqlite3.OperationalError("disk I/O error")
            return real_log_event(kind, *args, **fields)

        ctx.log_event = log_event  # type: ignore[method-assign]
        engine._route_event(replace(
            _cancelled_event(deal_id), cancel_reason=CANCEL_REASON_VENUE_REJECTED,
        ))
        assert failed == ['venue_driven_cancel']
        assert "L" not in engine.order_mapping
        assert "L" not in engine.active_intents
        assert list(ctx.iter_events_by_kind_since('venue_driven_cancel', 0)) == []

        engine.sync(BAR_TS + 60_000)
        audited = list(ctx.iter_events_by_kind_since('venue_driven_cancel', 0))
        assert [e['cancel_reason'] for e in audited] == [CANCEL_REASON_VENUE_REJECTED]
        assert len(b.entry_calls) == 2
        assert not engine.quarantined
        ctx.log_event = real_log_event  # type: ignore[method-assign]
        ctx.close()


def __test_venue_driven_cancel_of_a_partially_filled_entry_consumes_it__(tmp_path):
    """The venue cancels the unfilled remainder of a partially filled resting entry.

    The entry is consumed at its filled quantity like a fully filled one: no
    quarantine, the position keeps the 0.4, and neither the remainder nor the
    whole entry is placed again — the sentinel was dropped with the cancel, so
    the next sync re-placed the full 1.0 and the venue held 1.4 where the
    script asked for 1.0. A same-parameter re-issue of the entry while the
    position is open stops at the pyramiding gate.
    """
    b = MockBroker()  # on_unexpected_cancel == "stop"
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        engine, pos = _mk_engine(b, store_ctx=ctx)
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS)
        deal_id = engine.order_mapping["L"][0]
        engine._route_event(_fill_event(
            "buy", 0.4, 50_000.0, pine_id="L", xchg_id=deal_id,
            event_type='partial', filled_qty=0.4, remaining_qty=0.6,
        ))
        assert pos.size == 0.4

        engine._route_event(replace(
            _cancelled_event(deal_id, filled_qty=0.4),
            cancel_reason=CANCEL_REASON_VENUE_REJECTED,
        ))

        assert engine.quarantined is False
        assert "L" not in engine.order_mapping
        assert engine.active_intents["L"].qty == 0.4
        audited = list(ctx.iter_events_by_kind_since('venue_driven_cancel', 0))
        assert [(e['cancel_reason'], e['filled_qty']) for e in audited] \
            == [(CANCEL_REASON_VENUE_REJECTED, 0.4)]
        engine.sync(BAR_TS + 60_000)
        engine.sync(BAR_TS + 120_000)
        assert len(b.entry_calls) == 1, "the truncated entry was placed again"
        assert pos.size == 0.4

        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS + 180_000)
        assert len(b.entry_calls) == 1, "a re-issue passed the pyramiding cap"
        ctx.close()


def __test_venue_driven_cancels_of_an_entry_stop_at_the_retry_cap__():
    """A venue that keeps cancelling the same accepted entry does not get it re-placed forever.

    Each venue-driven cancel retires the entry and the next sync re-places it,
    a dispatch that succeeds and so used to reset the reject memory: under
    ``calc_on_every_tick`` the identical order was re-posted on every tick.
    The cancels count towards the entry retry cap; a re-placement on the bar
    of the cancel mints a fresh client order id, and a re-issue of the entry
    on a later bar is a new signal that is placed again.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    for _ in range(8):
        mapped = engine.order_mapping.get("L")
        if mapped is None:
            break
        engine._route_event(replace(
            _cancelled_event(mapped[0]), cancel_reason=CANCEL_REASON_VENUE_REJECTED,
        ))
        engine.sync(BAR_TS)
    assert len(b.entry_calls) == _ENTRY_REJECT_RETRY_CAP
    coids = [envelope.client_order_id(KIND_ENTRY) for envelope in b.entry_calls]
    assert len(set(coids)) == len(coids), "a same-bar re-placement reused a spent id"
    assert engine.quarantined is False
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == _ENTRY_REJECT_RETRY_CAP

    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == _ENTRY_REJECT_RETRY_CAP + 1
