"""
Spot short-selling gate and forced cancels
"""
import pytest

from pynecore.core.broker.exceptions import (
    ExchangeConnectionError,
    OrderDispositionUnknownError,
    OrderSkippedByPlugin,
)
from pynecore.core.broker.idempotency import KIND_ENTRY, build_client_order_id
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.models import (
    EntryIntent,
    ExchangeOrder,
    ExchangeCapabilities,
    OrderStatus,
    OrderType,
)
from pynecore.core.broker.storage import BrokerStore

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
    _long_trade,
    _book_long_entries,
    _order_order,
)


# === Short-selling runtime gate (spot venues) ===


def _spot_broker() -> MockBroker:
    """Mock with the spot default: ``short_selling`` UNSUPPORTED."""
    return MockBroker(capabilities=ExchangeCapabilities())


def __test_short_gate_refuses_entry_short_from_flat__():
    """A ``strategy.entry`` short on a flat spot book is refused; the run goes on.

    A ``strategy.entry`` short on a flat book targets a negative position — refused like a
    venue reject, no broker call, the run goes on.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["S"] = _entry_order("S", -1.0)

    engine.sync(BAR_TS)

    assert not engine.quarantined
    assert b.entry_calls == []


def __test_short_gate_runs_the_close_leg_of_a_reversal_on_spot__():
    """A reversing MARKET ``strategy.entry`` on spot runs its close leg.

    The strategy asked to close the long: the close leg goes out for the
    whole long, and only the short side, which the venue cannot hold, waits
    for the flat book (where the gate refuses it). No entry is sent and
    nothing blocks the run."""
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    pos.size = 0.0004
    pos.sign = 1.0
    pos.entry_orders["S"] = _entry_order("S", -0.0002)

    engine.sync(BAR_TS)

    assert not engine.quarantined
    assert b.entry_calls == []
    assert [(c.intent.side, c.intent.qty) for c in b.close_calls] == [('sell', 0.0004)]
    assert "S" in engine._pending_reversal_opens


def __test_short_gate_strategy_order_reduce_passes__():
    """A ``strategy.order`` sell that only reduces the long dispatches its raw quantity.

    A ``strategy.order`` sell that only reduces the long is NOT a short: it dispatches with
    its RAW quantity (no stop-and-reverse fold).
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    pos.size = 5.0
    pos.sign = 1.0
    pos.entry_orders["Sell"] = _order_order("Sell", -3.0)

    engine.sync(BAR_TS)

    assert not engine.quarantined
    assert len(b.entry_calls) == 1
    assert b.entry_calls[0].intent.qty == 3.0


def __test_short_gate_refuses_strategy_order_flip__():
    """A ``strategy.order`` sell larger than the position projects negative."""
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    pos.size = 5.0
    pos.sign = 1.0
    pos.entry_orders["Sell"] = _order_order("Sell", -8.0)

    engine.sync(BAR_TS)

    assert not engine.quarantined
    assert b.entry_calls == []


def __test_short_gate_aggregates_active_sell_intents__():
    """The short gate aggregates every active sell intent: two reductions can flip.

    Two individually-reducing sells can flip together — the projection aggregates every
    active sell-side entry intent.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    pos.size = 5.0
    pos.sign = 1.0
    pos.entry_orders["S1"] = _order_order("S1", -3.0, limit=50_000.0)
    engine.sync(BAR_TS)  # 5 - 3 = 2: passes
    assert not engine.quarantined
    assert len(b.entry_calls) == 1

    pos.entry_orders["S2"] = _order_order("S2", -3.0, limit=51_000.0)
    engine.sync(BAR_TS + 60_000)  # 5 - 3 - 3 = -1: refused

    assert not engine.quarantined
    assert len(b.entry_calls) == 1


def __test_short_gate_allows_exits_and_closes__():
    """Exits and closes flow untouched on a spot venue: they are reduce-only."""
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    pos.size = 5.0
    pos.sign = 1.0
    pos.open_trades.append(_long_trade("L", 5.0))
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -5.0, "TP", limit=60_000.0, stop=45_000.0,
    )

    engine.sync(BAR_TS)

    assert not engine.quarantined
    assert len(b.exit_calls) == 1


def __test_short_gate_ignores_buy_entries__():
    """Buy-side entries never trip the gate on a spot venue."""
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)

    engine.sync(BAR_TS)

    assert not engine.quarantined
    assert len(b.entry_calls) == 1


def __test_short_gate_modify_qty_raise_is_refused__():
    """An entry amend raising a resting sell past the inventory is refused.

    An entry amend that raises a resting sell's qty past the inventory projects negative —
    same gate, OLD qty excluded from the aggregation.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    pos.size = 5.0
    pos.sign = 1.0
    pos.entry_orders["S"] = _order_order("S", -3.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    # A raise still within the inventory modifies fine (old 3 is replaced,
    # not stacked: 5 - 4 = 1).
    pos.entry_orders["S"] = _order_order("S", -4.0, limit=50_000.0)
    engine.sync(BAR_TS + 60_000)
    assert not engine.quarantined
    assert len(b.modify_entry_calls) == 1

    pos.entry_orders["S"] = _order_order("S", -6.0, limit=50_000.0)
    engine.sync(BAR_TS + 120_000)  # 5 - 6 = -1: refused

    assert not engine.quarantined
    assert len(b.modify_entry_calls) == 1


def __test_short_gate_modify_replace_resets_fill_ledger__():
    """A cancel + re-execute amend reserves the replacement sell in full again.

    F1 regression: ``modify_entry`` defaults to cancel + re-execute, so a partial fill
    credited to the pre-amend order is stale once the amend lands a FRESH working order. The
    short gate must reserve the replacement in full again — a stale ledger value would
    under-reserve and pass an oversell on a spot venue.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 5.0))
    pos.entry_orders["S"] = _order_order("S", -3.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    # 1 of the resting 3 fills; the filled slice leaves ``_position.size``
    # and the filled entry stays active as the sticky-order sentinel.
    engine.on_order_event(_fill_event(
        'sell', 1.0, 50_000.0, pine_id="S", event_type='partial',
        filled_qty=1.0, remaining_qty=2.0,
    ))
    engine.apply_async_events()
    assert pos.size == 4.0

    # Script amends "S" to a fresh resting sell of 4 (qty + price change ->
    # a replace-style modify). 4 - 4 = 0: the amend itself passes.
    pos.entry_orders["S"] = _order_order("S", -4.0, limit=51_000.0)
    engine.sync(BAR_TS + 60_000)
    assert not engine.quarantined
    assert len(b.modify_entry_calls) == 1

    # An added sell-1 must be refused: the replacement "S" now works 4 units in
    # full (ledger reseeded to 0), so 4 - 4 - 1 = -1. A stale filled=1 leak
    # would reserve only 3 and let 5 working units oversell the inventory.
    pos.entry_orders["G"] = _order_order("G", -1.0)
    engine.sync(BAR_TS + 120_000)

    assert not engine.quarantined
    assert len(b.entry_calls) == 1


def __test_short_gate_modify_late_old_order_fill_not_credited__():
    """A late fill of the cancelled order is not credited to the replacement's ledger.

    F3 regression: ``modify_entry`` defaults to cancel + re-execute. A fill that was in
    flight on the cancelled order can arrive AFTER the replacement's fill ledger was reset
    to zero. It is keyed only by ``pine_id``, so a naive ledger bump would credit it to the
    replacement and shrink the short-gate reservation below the replacement's true
    still-working qty — passing an oversell. ``record_fill`` still applies the fill to the
    position (real inventory moved); only the spurious ledger credit must be suppressed.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 5.0))
    pos.entry_orders["S"] = _order_order("S", -3.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1  # order id xchg-1

    # 1 of the resting 3 fills on the ORIGINAL order (xchg-1).
    engine.on_order_event(_fill_event(
        'sell', 1.0, 50_000.0, pine_id="S", xchg_id="xchg-1",
        event_type='partial', filled_qty=1.0, remaining_qty=2.0,
    ))
    engine.apply_async_events()
    assert pos.size == 4.0

    # Script amends "S" (price change) -> replace-style modify lands a fresh
    # resting sell of 3 under a NEW order id (xchg-2); the old xchg-1 is retired.
    pos.entry_orders["S"] = _order_order("S", -3.0, limit=51_000.0)
    engine.sync(BAR_TS + 60_000)
    assert not engine.quarantined
    assert len(b.modify_entry_calls) == 1

    # A straggling fill from the CANCELLED old order (xchg-1) arrives after the
    # amend. It reduces inventory (5 -> 3 total sold) but must NOT be credited
    # to the replacement's reset ledger.
    engine.on_order_event(_fill_event(
        'sell', 1.0, 50_000.0, pine_id="S", xchg_id="xchg-1",
        event_type='filled', filled_qty=1.0, remaining_qty=0.0,
    ))
    engine.apply_async_events()
    assert pos.size == 3.0

    # An added sell-1 must be refused: the replacement "S" still works all 3 units
    # (ledger correctly stayed 0), so 3 - 3 - 1 = -1. A leaked filled=1 credit
    # would reserve only 2 and pass 3 - 2 - 1 = 0 — a 4-unit oversell of 3.
    pos.entry_orders["G"] = _order_order("G", -1.0)
    engine.sync(BAR_TS + 120_000)

    assert not engine.quarantined
    assert len(b.entry_calls) == 1


def __test_short_gate_fill_time_reconcile_cancels_unbacked_sell__():
    """A fill eroding the position below a resting sell cancels the unbacked sell.

    F3-deep regression: the dispatch gate proves ``position >= working sells`` only at
    DISPATCH time. A late fill from a retired (cancel + re-execute) order erodes the
    position below the replacement sell's still-working qty AFTER dispatch. Nothing
    re-checks the resting sell, so it could fill into an oversell through the async window.
    The fill-time reconcile must cancel the now-unbacked resting sell — without halting.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 5.0))
    pos.entry_orders["S"] = _order_order("S", -5.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1  # order id xchg-1, 5 - 5 = 0 backs it exactly

    # Amend "S" (price change) -> replace-style modify: xchg-1 is retired, a
    # fresh resting sell of 5 lands under xchg-2, the fill ledger resets to 0.
    pos.entry_orders["S"] = _order_order("S", -5.0, limit=51_000.0)
    engine.sync(BAR_TS + 60_000)
    assert not engine.quarantined
    assert len(b.modify_entry_calls) == 1

    # A straggling fill of 2 from the CANCELLED old order (xchg-1) arrives.
    # ``record_fill`` sells 2 against the long (5 -> 3 real inventory), the
    # retired-order guard keeps it OUT of the replacement's ledger. Now the
    # replacement works all 5 units against a position of only 3: 3 - 5 = -2.
    engine.on_order_event(_fill_event(
        'sell', 2.0, 50_000.0, pine_id="S", xchg_id="xchg-1",
        event_type='filled', filled_qty=2.0, remaining_qty=0.0,
    ))
    engine.apply_async_events()
    assert pos.size == 3.0

    # The fill-time reconcile cancelled the unbacked resting sell "S" at the
    # broker (xchg-2) so it can never fill into the oversell — and kept the
    # bot running (no halt). Without the fix "S" stays live and cancel_calls
    # is empty.
    assert not engine.quarantined
    assert len(b.cancel_calls) == 1
    assert b.cancel_calls[0].intent.pine_id == "S"
    assert "S" not in engine.active_intents


def __test_short_gate_fill_time_reconcile_noop_when_still_backed__():
    """The fill-time reconcile leaves a resting sell alone while it is still backed.

    The reconcile must NOT over-cancel: a fill that leaves the position still covering the
    aggregate working sell qty leaves the resting sell untouched (mirrors the F3
    fill-not-credited scenario, which stays flat).
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 5.0))
    pos.entry_orders["S"] = _order_order("S", -3.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1  # 5 - 3 = 2 backs it

    pos.entry_orders["S"] = _order_order("S", -3.0, limit=51_000.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.modify_entry_calls) == 1

    # A late fill of 1 from the retired old order: 5 -> 4, ledger stays 0.
    # 4 - 3 = 1 >= 0, so the resting sell is still fully backed: no cancel.
    engine.on_order_event(_fill_event(
        'sell', 1.0, 50_000.0, pine_id="S", xchg_id="xchg-1",
        event_type='filled', filled_qty=1.0, remaining_qty=0.0,
    ))
    engine.apply_async_events()
    assert pos.size == 4.0

    assert not engine.quarantined
    assert b.cancel_calls == []
    assert "S" in engine.active_intents


def __test_short_gate_fill_time_reconcile_noop_on_short_capable_venue__():
    """The fill-time reconcile never cancels a resting sell on a short-capable venue.

    The fill-time reconcile is a spot-only guard. On a short-capable (margin) venue the
    position may legitimately go negative, so an eroding fill must never cancel a resting
    sell.
    """
    b = MockBroker()  # default capabilities: short_selling NATIVE
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 5.0))
    pos.entry_orders["S"] = _order_order("S", -5.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    pos.entry_orders["S"] = _order_order("S", -5.0, limit=51_000.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.modify_entry_calls) == 1

    engine.on_order_event(_fill_event(
        'sell', 2.0, 50_000.0, pine_id="S", xchg_id="xchg-1",
        event_type='filled', filled_qty=2.0, remaining_qty=0.0,
    ))
    engine.apply_async_events()
    assert pos.size == 3.0

    # Short selling is supported: no reconcile, the resting sell stays live.
    assert not engine.quarantined
    assert b.cancel_calls == []
    assert "S" in engine.active_intents


def _reconcile_deficit_setup() -> tuple[MockBroker, OrderSyncEngine, BrokerPosition]:
    """Spot engine with a replacement sell "S" (xchg-2, works 5) and a
    long of 5, ready for a late retired-order fill of 2 to erode the position
    to 3 and leave the resting sell unbacked (deficit 2)."""
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 5.0))
    pos.entry_orders["S"] = _order_order("S", -5.0, limit=50_000.0)
    engine.sync(BAR_TS)  # xchg-1
    pos.entry_orders["S"] = _order_order("S", -5.0, limit=51_000.0)
    engine.sync(BAR_TS + 60_000)  # replace -> xchg-2, fill ledger reset to 0
    assert len(b.modify_entry_calls) == 1
    return b, engine, pos


@pytest.mark.parametrize('outcome', ['connection_error', 'returns_false', 'unknown_disposition'])
def __test_short_gate_reconcile_failed_cancel_parks_and_retries__(outcome):
    """F1 regression: a corrective cancel that does not provably land parks and retries.

    The cancel can fail with a dropped link (``ExchangeConnectionError``),
    return ``False`` WITHOUT raising (``execute_cancel``'s documented "cancel
    did not land, still pending" signal) or end ambiguously
    (``OrderDispositionUnknownError``: the resting sell MAY still be live). The
    engine must NOT leave the half-cancelled order for the cross-restart
    adoption branch to silently reclaim as healthy — that resurrects the
    unbacked sell. Pre-fix, ``_dispatch_cancel`` swallowed the ambiguous
    outcome and dropped the mapping, so the next sync re-dispatched into a
    dispatch-time refusal. The cancel is parked and re-attempted every sync
    (never halting); the diff refuses to adopt / re-dispatch the key until it
    lands."""
    b, engine, pos = _reconcile_deficit_setup()

    def _cancel_does_not_land(message):
        if outcome == 'connection_error':
            b.raise_on_next_cancel = ExchangeConnectionError(message)
        elif outcome == 'returns_false':
            b.false_on_next_cancel = True
        else:
            b.raise_on_next_cancel = OrderDispositionUnknownError(
                message, client_order_id="xchg-2",
            )

    # The corrective cancel does not land.
    _cancel_does_not_land("cancel link dropped")
    # Late fill of 2 from the retired old order (xchg-1): 5 -> 3, working sell
    # stays 5, so 3 - 5 = -2 deficit. The reconcile tries to cancel "S".
    engine.on_order_event(_fill_event(
        'sell', 2.0, 50_000.0, pine_id="S", xchg_id="xchg-1",
        event_type='filled', filled_qty=2.0, remaining_qty=0.0,
    ))
    engine.apply_async_events()
    assert pos.size == 3.0

    # Cancel attempted once and did not land -> parked, bot still running, and
    # the order is NOT silently kept active.
    assert not engine.quarantined
    assert "S" in engine._forced_cancel_pending
    assert "S" not in engine.active_intents
    assert len(b.cancel_calls) == 1

    # Next sync, "S" still emitted by Pine, the cancel STILL does not land: the
    # adoption branch must NOT reclaim the surviving mapping as a healthy order
    # (the pre-fix bug), and the still-unresolved cancel must not re-dispatch
    # into a halt. It defers; the retry re-attempts the cancel once per sync.
    _cancel_does_not_land("still down")
    engine.sync(BAR_TS + 120_000)
    assert not engine.quarantined
    assert "S" not in engine.active_intents          # adoption guard held
    assert "S" in engine._forced_cancel_pending
    assert len(b.cancel_calls) == 2                   # retry attempted

    # The cancel finally lands and the strategy drops "S": the key is
    # released — no halt, no lingering unbacked order.
    pos.entry_orders.pop("S")
    engine.sync(BAR_TS + 180_000)
    assert not engine.quarantined
    assert "S" not in engine._forced_cancel_pending
    assert "S" not in engine.active_intents
    assert len(b.cancel_calls) == 3                   # cancel landed


def __test_short_gate_reconcile_failed_first_cancel_continues_to_next__():
    """A failed cancel does not count towards the deficit: the next sell is cancelled.

    A failed cancel must NOT count towards the deficit. With TWO resting sells, if the
    newest cancel does not land (``execute_cancel`` returns ``False`` — still parked, still
    fillable), the loop must keep the deficit intact and cancel the next candidate so the
    CONFIRMED-remaining exposure is backed. Subtracting the parked order's working qty would
    stop the loop early, leaving a second sell live and adopted as healthy — both could then
    fill and drive the venue short.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 9.0))
    # Two resting sells of 4 each: 4 + 4 = 8 <= 9 backs both at dispatch.
    pos.entry_orders["S1"] = _order_order("S1", -4.0, limit=50_000.0)
    pos.entry_orders["S2"] = _order_order("S2", -4.0, limit=52_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 2

    # Replace-style modify of the NEWEST sell "S2" (price change): its old
    # order is retired, a fresh resting sell of 4 lands, the ledger resets.
    pos.entry_orders["S2"] = _order_order("S2", -4.0, limit=53_000.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.modify_entry_calls) == 1

    # A straggling fill of 4 from the CANCELLED old "S2" order (xchg-2) erodes
    # the long 9 -> 5; the retired-order guard keeps it out of "S2"'s ledger,
    # so both sells still work 4 each: reserved 8 vs position 5 => deficit 3.
    # The newest-first cancel of "S2" returns False (parked, still live).
    b.false_on_next_cancel = True
    engine.on_order_event(_fill_event(
        'sell', 4.0, 50_000.0, pine_id="S2", xchg_id="xchg-2",
        event_type='filled', filled_qty=4.0, remaining_qty=0.0,
    ))
    engine.apply_async_events()
    assert pos.size == 5.0

    # The failed "S2" cancel did NOT satisfy the deficit, so the loop went on
    # to cancel "S1" too (which landed). Confirmed-remaining exposure is the
    # parked "S2" (4) alone against a position of 5 — backed. Both orders were
    # cancelled at the broker; neither is left adopted as a healthy sell.
    assert not engine.quarantined
    assert [c.intent.pine_id for c in b.cancel_calls] == ["S2", "S1"]
    assert "S2" in engine._forced_cancel_pending      # parked, retried
    assert "S1" not in engine.active_intents          # cancel landed
    assert "S2" not in engine.active_intents          # popped + parked


def __test_short_gate_dispatch_counts_parked_forced_cancel_sell__():
    """The dispatch gate reserves the working qty of a sell whose forced cancel is parked.

    A forced-cancel-pending sell has left ``_active_intents`` but its working order may
    still rest live at the broker until the cancel lands. The dispatch gate must fold it
    into the reservation, otherwise a DIFFERENT sell can be admitted against inventory the
    parked order still reserves — both then fill and take a short-incapable venue negative.
    """
    b, engine, pos = _reconcile_deficit_setup()

    # Park "S" (works 5, still live) via a corrective cancel that returns False.
    b.false_on_next_cancel = True
    engine.on_order_event(_fill_event(
        'sell', 2.0, 50_000.0, pine_id="S", xchg_id="xchg-1",
        event_type='filled', filled_qty=2.0, remaining_qty=0.0,
    ))
    engine.apply_async_events()
    assert pos.size == 3.0
    assert "S" in engine._forced_cancel_pending
    assert "S" not in engine.active_intents
    assert engine._parked_working_sell_qty() == 5.0

    # A DIFFERENT sell "S2" of 3 is emitted while "S" stays parked-but-live.
    # A bare active-only aggregation would see reserved=0 and pass (3 - 3 = 0);
    # counting the still-live parked "S" (works 5) projects 3 - 5 - 3 = -5, so
    # the gate refuses and never dispatches "S2" — preventing the S + S2 oversell.
    # Keep "S"'s retry from landing this sync so it stays counted.
    b.false_on_next_cancel = True
    pos.entry_orders["S2"] = _order_order("S2", -3.0, limit=52_000.0)
    engine.sync(BAR_TS + 120_000)

    assert not engine.quarantined
    assert "S2" not in engine.active_intents  # blocked before the broker call
    assert len(b.entry_calls) == 1            # only the original "S" dispatch


def __test_short_gate_filled_sell_entry_not_double_reserved__():
    """A filled sell entry is not reserved again on top of the position it moved.

    F2 regression: a FILLED sell entry stays in ``_active_intents`` (it is the diff sentinel
    for the sticky Pine order) while ``record_fill`` already moved its qty into
    ``_position.size`` — the gate must reserve only the working residual, otherwise a
    legitimate later flatten is double-counted into a false refusal.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 5.0))
    pos.entry_orders["S"] = _order_order("S", -3.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    engine.on_order_event(_fill_event('sell', 3.0, 50_000.0, pine_id="S"))
    engine.apply_async_events()
    assert pos.size == 2.0
    # The filled intent deliberately stays active (sticky-order sentinel).
    assert "S" in engine.active_intents

    # Flatten the remainder: 2 - (3 - 3 filled) - 2 = 0 — must dispatch.
    pos.entry_orders["F"] = _order_order("F", -2.0)
    engine.sync(BAR_TS + 60_000)

    assert not engine.quarantined
    assert len(b.entry_calls) == 2


def __test_short_gate_partial_fill_reserves_working_residual__():
    """A partially filled sell entry reserves only its still-working slice.

    The filled slice already left ``_position.size`` via ``record_fill``.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 5.0))
    pos.entry_orders["S"] = _order_order("S", -3.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    engine.on_order_event(_fill_event(
        'sell', 1.0, 50_000.0, pine_id="S", event_type='partial',
        filled_qty=1.0, remaining_qty=2.0,
    ))
    engine.apply_async_events()
    assert pos.size == 4.0

    # 4 - (3 - 1 filled) - 2 = 0: passes.
    pos.entry_orders["F"] = _order_order("F", -2.0)
    engine.sync(BAR_TS + 60_000)
    assert not engine.quarantined
    assert len(b.entry_calls) == 2

    # Both working residuals aggregate: 4 - 2 - 2 - 1 = -1 is refused.
    pos.entry_orders["G"] = _order_order("G", -1.0)
    engine.sync(BAR_TS + 120_000)
    assert not engine.quarantined
    assert len(b.entry_calls) == 2


def __test_short_gate_reused_pine_id_reseeds_fill_ledger__():
    """A new order reusing a retired entry's ``pine_id`` starts a fresh fill ledger.

    A retired entry's fill ledger must not leak onto a NEW order reusing the same
    ``pine_id`` — the fresh dispatch reseeds to zero, so the new resting qty is reserved in
    full again.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 5.0))
    pos.entry_orders["S"] = _order_order("S", -3.0, limit=50_000.0)
    engine.sync(BAR_TS)
    engine.on_order_event(_fill_event('sell', 3.0, 50_000.0, pine_id="S"))
    engine.apply_async_events()
    assert pos.size == 2.0

    # Script drops the settled order -> the diff retires the slot.
    del pos.entry_orders["S"]
    engine.sync(BAR_TS + 60_000)
    assert "S" not in engine.active_intents

    # Same pine_id re-armed with a fresh resting sell: 2 - 2 = 0 passes and
    # the new order is reserved IN FULL (a stale filled=3 leak would zero
    # the reservation instead).
    pos.entry_orders["S"] = _order_order("S", -2.0, limit=51_000.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.entry_calls) == 2

    # 2 - 2 (fresh working "S") - 1 = -1: refused. With a leaked ledger the
    # projection would be +1 and the oversell would dispatch.
    pos.entry_orders["G"] = _order_order("G", -1.0)
    engine.sync(BAR_TS + 180_000)
    assert not engine.quarantined
    assert len(b.entry_calls) == 2


def __test_short_gate_restart_recovered_entry_seeds_fill_ledger__(tmp_path):
    """A restart-recovered sell entry seeds its fill ledger from the broker's filled qty.

    A cross-restart recovered parked sell entry seeds the fill ledger from the broker's
    cumulative ``filled_qty`` — the adopted position already contains the filled slice, and
    the pre-crash fill events never replay, so a full-qty reservation would double-count and
    falsely refuse.
    """

    coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="S", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src",
                             script_path="t025.py")
        b = MockBroker(capabilities=ExchangeCapabilities())
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.size = 5.0
        pos.sign = 1.0
        pos.open_trades.append(_long_trade("L", 5.0))
        pos.entry_orders["S"] = _order_order("S", -3.0, limit=50_000.0)
        b.raise_on_next_entry = OrderDispositionUnknownError(
            "simulated timeout", client_order_id=coid,
        )
        engine.sync(BAR_TS)  # parks under unknown disposition
        assert coid in engine.pending_verification

        # Crash / restart. The order landed and 2 of 3 filled while the bot
        # was down; the broker's open-orders view carries the cumulative
        # counter. The new engine adopts the reduced position (3.0).
        ctx.close()
        ctx2 = store.open_run(_restart_identity(), script_source="src",
                              script_path="t025.py")
        b2 = MockBroker(capabilities=ExchangeCapabilities())
        b2.open_orders = [ExchangeOrder(
            id="live-1", symbol=SYMBOL, side="sell",
            order_type=OrderType.LIMIT, qty=3.0, filled_qty=2.0,
            remaining_qty=1.0, price=50_000.0, stop_price=None,
            average_fill_price=50_000.0, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="",
            client_order_id=coid,
        )]
        pos2 = BrokerPosition()
        engine2 = OrderSyncEngine(
            broker=b2,  # type: ignore[arg-type]
            position=pos2, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx2,
        )
        pos2.size = 3.0
        pos2.sign = 1.0
        pos2.open_trades.append(_long_trade("L", 3.0))
        # Script re-emits the sticky sell entry plus a legit flatten of the
        # rest: 3 - (3 - 2 filled) - 2 = 0 — must dispatch, not be refused.
        pos2.entry_orders["S"] = _order_order("S", -3.0, limit=50_000.0)
        pos2.entry_orders["F"] = _order_order("F", -2.0)

        engine2.sync(BAR_TS + 60_000)

        assert not engine2.quarantined
        # Only the flatten dispatches fresh; "S" adopts the recovered order.
        assert len(b2.entry_calls) == 1
        assert b2.entry_calls[0].intent.pine_id == "F"


def __test_short_gate_restart_recovered_unbacked_sell_cancelled_same_sync__(tmp_path):
    """A restart-recovered unbacked sell is cancelled on the first post-restart sync.

    :meth:`_verify_pending_dispatches` seeds only ``_order_mapping`` for the
    recovered order; the script's re-emission adopts it into ``_active_intents``
    inside :meth:`_diff_and_dispatch`, so the pre-diff short-gate pass cannot
    see it yet. Without a post-diff re-scan the unbacked sell would rest live at
    the broker for a full extra bar (oversell window). The post-diff pass
    catches the freshly-adopted sell and cancels it in the same sync.
    """

    coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="S", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src",
                             script_path="t025.py")
        b = MockBroker(capabilities=ExchangeCapabilities())
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.size = 5.0
        pos.sign = 1.0
        pos.open_trades.append(_long_trade("L", 5.0))
        pos.entry_orders["S"] = _order_order("S", -5.0, limit=50_000.0)
        b.raise_on_next_entry = OrderDispositionUnknownError(
            "simulated timeout", client_order_id=coid,
        )
        engine.sync(BAR_TS)  # parks the sell under unknown disposition
        assert coid in engine.pending_verification

        # Crash / restart. The sell landed live (0 filled) but the long was
        # reduced to 3 while the bot was down (an exit the prior run's forced
        # cancel of "S" never completed against). The recovered book therefore
        # holds a resting sell of 5 against a long of only 3 — unbacked by 2.
        ctx.close()
        ctx2 = store.open_run(_restart_identity(), script_source="src",
                              script_path="t025.py")
        b2 = MockBroker(capabilities=ExchangeCapabilities())
        b2.open_orders = [ExchangeOrder(
            id="live-1", symbol=SYMBOL, side="sell",
            order_type=OrderType.LIMIT, qty=5.0, filled_qty=0.0,
            remaining_qty=5.0, price=50_000.0, stop_price=None,
            average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="",
            client_order_id=coid,
        )]
        pos2 = BrokerPosition()
        engine2 = OrderSyncEngine(
            broker=b2,  # type: ignore[arg-type]
            position=pos2, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx2,
        )
        pos2.size = 3.0
        pos2.sign = 1.0
        pos2.open_trades.append(_long_trade("L", 3.0))
        # Script re-emits the sticky sell entry: 3 - 5 = -2 unbacked.
        pos2.entry_orders["S"] = _order_order("S", -5.0, limit=50_000.0)

        engine2.sync(BAR_TS + 60_000)

        # The recovered unbacked sell is cancelled in THIS sync (post-diff
        # pass), never halting, and not left as a healthy adopted order.
        assert not engine2.quarantined
        assert len(b2.cancel_calls) == 1
        assert b2.cancel_calls[0].intent.pine_id == "S"
        assert "S" not in engine2.active_intents
        assert "S" not in engine2._forced_cancel_pending


def __test_forced_cancel_survives_restart_reissued_from_journal__(tmp_path):
    """A parked forced cancel is journaled and re-issued after a restart.

    A parked forced cancel is journaled, so a crash while parked cannot orphan the
    still-live unbacked sell. Pre-fix the pending map was memory-only: if the script no
    longer re-emitted the intent after the restart, NOTHING re-detected the un-landed cancel
    and the resting sell stayed live at the broker indefinitely (the oversell the short gate
    exists to prevent). The ``dispatch_kind='forced_cancel'`` journal row re-arms the retry
    on the first post-restart sync — with no script re-emission and no order-recovery needed
    — and the landed cancel deletes the row along with the envelope.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src",
                             script_path="t025.py")
        b = _spot_broker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        _book_long_entries(pos, ("L", 5.0))
        pos.entry_orders["S"] = _order_order("S", -5.0, limit=50_000.0)
        engine.sync(BAR_TS)  # xchg-1
        pos.entry_orders["S"] = _order_order("S", -5.0, limit=51_000.0)
        engine.sync(BAR_TS + 60_000)  # replace -> xchg-2, fill ledger reset
        assert len(b.modify_entry_calls) == 1

        # A late fill from the retired xchg-1 erodes the long to 3: the
        # fill-time reconcile force-cancels the resting sell, but the cancel
        # does not land — parked AND journaled.
        b.false_on_next_cancel = True
        engine.on_order_event(_fill_event(
            'sell', 2.0, 50_000.0, pine_id="S", xchg_id="xchg-1",
            event_type='filled', filled_qty=2.0, remaining_qty=0.0,
        ))
        engine.apply_async_events()
        assert "S" in engine._forced_cancel_pending
        assert len(b.cancel_calls) == 1

        # Crash while parked. The fresh run's script does NOT re-emit "S"
        # (the signal is gone), so nothing but the journal row knows the
        # resting sell still needs cancelling.
        ctx.close()
        ctx2 = store.open_run(_restart_identity(), script_source="src",
                              script_path="t025.py")
        b2 = _spot_broker()
        pos2 = BrokerPosition()
        engine2 = OrderSyncEngine(
            broker=b2,  # type: ignore[arg-type]
            position=pos2, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx2,
        )
        _book_long_entries(pos2, ("L", 3.0))

        # The journal re-armed the forced cancel at construction already.
        assert "S" in engine2._forced_cancel_pending

        engine2.sync(BAR_TS + 120_000)

        # The first post-restart sync re-drives and lands the cancel —
        # never halting — and the journal row dies with the envelope.
        assert not engine2.quarantined
        assert len(b2.cancel_calls) == 1
        assert b2.cancel_calls[0].intent.pine_id == "S"
        assert "S" not in engine2._forced_cancel_pending
        envelopes, pending = ctx2.replay()
        assert "S" not in envelopes
        assert not pending


def __test_forced_cancel_restart_recovers_working_sell_qty_from_orders__(tmp_path):
    """A rehydrated forced cancel recovers the working sell qty from the orders table.

    F2 regression: a forced cancel rehydrated from the journal synthesizes a ``qty=0.0``
    placeholder intent (only identity drives the cancel). If the cancel stays un-landed
    after the restart the still-live resting SELL order keeps claiming inventory, yet
    ``_parked_working_sell_qty`` read 0.0 from the placeholder — so a DIFFERENT sell passed
    the short gate and both could fill, an oversell on a short-incapable venue. The working
    residual is now recovered from the authoritative ``orders`` table (side + qty +
    filled_qty), so the parked exposure is reserved and the second sell is refused.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src",
                             script_path="t025.py")
        b = _spot_broker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        _book_long_entries(pos, ("L", 5.0))
        pos.entry_orders["S"] = _order_order("S", -5.0, limit=50_000.0)
        engine.sync(BAR_TS)  # xchg-1
        pos.entry_orders["S"] = _order_order("S", -5.0, limit=51_000.0)
        engine.sync(BAR_TS + 60_000)  # replace -> xchg-2, fill ledger reset

        # The real plugin persists the resting sell order row; MockBroker does
        # not, so mirror that persistence — the authoritative residual the
        # recovery reads after the restart lives in the ``orders`` table.
        ctx.upsert_order(
            "sell-S", symbol=SYMBOL, side="sell", qty=5.0, state="confirmed",
            intent_key="S", filled_qty=0.0,
        )

        # A late fill from the retired xchg-1 erodes the long to 3; the
        # fill-time reconcile force-cancels the resting sell but the cancel does
        # not land -> parked AND journaled.
        b.false_on_next_cancel = True
        engine.on_order_event(_fill_event(
            'sell', 2.0, 50_000.0, pine_id="S", xchg_id="xchg-1",
            event_type='filled', filled_qty=2.0, remaining_qty=0.0,
        ))
        engine.apply_async_events()
        assert "S" in engine._forced_cancel_pending
        ctx.close()

        # Crash while parked. The fresh run does NOT re-emit "S".
        ctx2 = store.open_run(_restart_identity(), script_source="src",
                              script_path="t025.py")
        b2 = _spot_broker()
        pos2 = BrokerPosition()
        engine2 = OrderSyncEngine(
            broker=b2,  # type: ignore[arg-type]
            position=pos2, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx2,
        )
        _book_long_entries(pos2, ("L", 3.0))

        # The journal re-armed "S" with a synthesized qty=0.0 placeholder.
        assert "S" in engine2._forced_cancel_pending
        assert engine2._forced_cancel_pending["S"].qty == 0.0
        # Pre-fix the placeholder reserved 0.0; the orders-table recovery now
        # supplies the still-live working residual of 5.0.
        assert engine2._parked_working_sell_qty() == 5.0

        # A DIFFERENT sell "S2" of 3 against the eroded long of 3 would pass a
        # bare active-only gate (3 - 3 = 0) and oversell alongside the parked
        # "S"; counting the recovered parked 5 projects 3 - 5 - 3 = -5, so the
        # dispatch gate refuses it before the broker call.
        s2 = EntryIntent(
            pine_id="S2", symbol=SYMBOL, side='sell', qty=3.0,
            order_type=OrderType.MARKET,
        )
        with pytest.raises(OrderSkippedByPlugin) as refused:
            engine2._enforce_short_gate(s2)
        assert refused.value.reason == "short_selling_unsupported"
        assert not engine2.quarantined
