"""
Native fail-safe stop (2.6.7): drive, observe, withhold, retire
"""
import logging
from dataclasses import replace

import pytest

from pynecore.core.broker.exceptions import BrokerManualInterventionError, UnexpectedCancelError
from pynecore.core.broker.idempotency import KIND_ENTRY, build_client_order_id
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.models import (
    INTENT_KEY_SEP,
    QuarantineKind,
    EntryIntent,
    ExchangeOrder,
    OcaType,
    OrderEvent,
    OrderStatus,
    OrderType,
    LegType,
    BrokerNativeFailsafeExternalEditEvent,
    BrokerNativeFailsafeUnavailableEvent,
    NativeFailsafeStateTransitionEvent,
)
from pynecore.core.broker.native_failsafe_manager import FailsafeHealth, FailsafeOwner
from pynecore.core.broker.software_partial_bracket_engine import PartialBracketLeg
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.store_helpers import (
    LEG_KIND_SL_PARTIAL as _LEG_KIND_SL_PARTIAL,
    LEG_KIND_TP_PARTIAL as _LEG_KIND_TP_PARTIAL,
    LEG_STATE_ARMED as _LEG_STATE_ARMED,
    LEG_STATE_TRIGGERING as _LEG_STATE_TRIGGERING,
)

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _open_long_with_bracket,
    _live_working_order,
    _restart_identity,
    _software_partial_broker,
)


def __test_adopted_entry_cancel_retires_native_failsafe_and_late_push_is_noop__(tmp_path):
    """A strategy cancel of an adopted entry retires its parked fail-safe state.

    The cTrader adopted-entry cancel stall: the plugin's ``execute_cancel``
    consumes the ``ORDER_CANCELLED`` ack synchronously and retires its own
    store row, so the engine's teardown drops the mapping FIRST and the
    venue's follow-up CANCELLED push only hits the log-only expected-id
    branch of ``_route_event`` — the key-matched branch that retires the
    parent's ``NativeStopState`` never runs. A restart-rehydrated DEGRADING
    state then strands forever: ``block_new_entry`` keeps blocking the flat
    symbol and the stale-window timer never stops. The eager retire in
    ``_dispatch_cancel_strict`` must clean it up regardless of whether the
    push arrives before or after the teardown.
    """

    live_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b = MockBroker()
        b.open_orders = [_live_working_order(live_coid, order_id="wo-1")]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        # First post-restart sync adopts the live order.
        engine.sync(BAR_TS + 60_000)
        assert engine._order_mapping["L"] == ["wo-1"]  # type: ignore[attr-defined]

        # Restart-rehydrated §2.6.7 state parked under the adopted entry's
        # opening dispatch ref — DEGRADING until confirmed, blocking entries.
        mgr = engine._native_failsafe_manager  # type: ignore[attr-defined]
        ref = engine._resolve_parent_opening_ref("L")  # type: ignore[attr-defined]
        assert ref is not None
        mgr.register_parent(
            parent_entry_dispatch_ref=ref, symbol=SYMBOL, parent_side='long',
            mintick=1.0, pending_confirmation=True, now_ms=float(BAR_TS),
        )
        assert mgr.get_state(ref).health is FailsafeHealth.DEGRADING
        assert mgr.block_new_entry(symbol=SYMBOL, pine_id="X", bar_ts_ms=BAR_TS)

        # strategy.cancel(): the plugin confirms synchronously (MockBroker
        # returns True, exactly like cTrader consuming the ack in-dispatch).
        del pos.entry_orders["L"]
        engine.sync(BAR_TS + 120_000)

        assert len(b.cancel_calls) == 1
        assert "L" not in engine._order_mapping  # type: ignore[attr-defined]
        assert "L" not in engine._active_intents  # type: ignore[attr-defined]
        # The parked state is retired eagerly — the symbol-level block unwinds
        # without needing the (suppressed) venue push.
        assert mgr.get_state(ref).health is FailsafeHealth.RETIRED
        assert not mgr.block_new_entry(symbol=SYMBOL, pine_id="X", bar_ts_ms=BAR_TS)

        # The venue's late CANCELLED push for the same order is a no-op: it is
        # recognised as the engine's own cancel (expected-id branch), applies
        # no unexpected-cancel policy, and leaves the retired state retired.
        late_push = OrderEvent(
            order=ExchangeOrder(
                id="wo-1", symbol=SYMBOL, side='buy',
                order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.0,
                remaining_qty=1.0, price=50_000.0, stop_price=None,
                average_fill_price=None, status=OrderStatus.CANCELLED,
                timestamp=0.0, fee=0.0, fee_currency="",
            ),
            event_type='cancelled', fill_price=None, fill_qty=None,
            timestamp=0.0, pine_id="L", from_entry=None,
        )
        engine._route_event(late_push)  # type: ignore[attr-defined]
        assert not engine.quarantined
        assert mgr.get_state(ref).health is FailsafeHealth.RETIRED
        assert not mgr.block_new_entry(symbol=SYMBOL, pine_id="X", bar_ts_ms=BAR_TS)


def __test_partially_filled_entry_cancel_keeps_native_failsafe_armed__():
    """The residual cancel of a partially filled entry must NOT retire its fail-safe."""

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 2.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1
    coid = b.entry_calls[0].client_order_id(KIND_ENTRY)

    # Half the entry fills — an open trade now exists under "L".
    engine.on_order_event(_fill_event(
        'buy', 2.0, 50_000.0, pine_id="L", event_type='partial',
        filled_qty=1.0, remaining_qty=1.0,
    ))
    engine._drain_events()  # type: ignore[attr-defined]
    assert any(t.entry_id == "L" for t in pos.open_trades)

    mgr = engine._native_failsafe_manager  # type: ignore[attr-defined]
    mgr.register_parent(
        parent_entry_dispatch_ref=coid, symbol=SYMBOL, parent_side='long',
        mintick=1.0,
    )

    # strategy.cancel() of the residual: the live position's fail-safe must
    # stay armed — only the never-filled path retires eagerly.
    del pos.entry_orders["L"]
    engine.sync(BAR_TS + 60_000)
    assert len(b.cancel_calls) == 1
    assert mgr.get_state(coid).health is not FailsafeHealth.RETIRED


@pytest.mark.parametrize("held, writes", [
    pytest.param(0.01, [], id="close_takes_the_whole_parent"),
    pytest.param(0.02, [None], id="close_takes_part_of_the_parent"),
    pytest.param(0.0, [None], id="nothing_held_under_the_parent"),
])
def __test_partial_close_of_the_whole_parent_leaves_its_native_stop__(held, writes):
    """A partial-bracket close that takes the whole parent does not move its native stop.

    The last TP leg's close cascades its SL sibling, and the worst-SL recompute
    then cleared the native stop on a deal the close was taking: the write hit a
    closed deal (cTrader POSITION_NOT_FOUND, cycle 365) and would have left the
    parent unprotected had the close not filled. A close for part of the parent
    still clears the stop the cancelled SL leg held, and so does a close for a
    parent the book holds nothing under.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    if held:
        pos.record_fill(_fill_event('sell', held, 75_600.0, pine_id="S", xchg_id="seed-S"))
    ref = "ref-S"
    mgr = engine._native_failsafe_manager  # type: ignore[attr-defined]
    mgr.register_parent(
        parent_entry_dispatch_ref=ref, symbol=SYMBOL, parent_side='short', mintick=1.0,
    )
    sent: list = []
    engine.set_native_bracket_dispatcher(sent.append)
    legs = {
        kind: PartialBracketLeg(
            coid=f"leg-{kind}", symbol=SYMBOL, pine_id="S-X2", from_entry="S",
            leg_kind=kind, leg_state=_LEG_STATE_ARMED, side='buy', qty=0.01,
            intent_key=f"S-X2{INTENT_KEY_SEP}S", parent_pine_entry_id="S",
            parent_entry_dispatch_ref=ref, intent_partial_qty=0.01,
            trigger_level=level, oca_group="S-X2-oca", oca_type=OcaType.CANCEL.value,
        )
        for kind, level in ((_LEG_KIND_TP_PARTIAL, 75_400.0),
                            (_LEG_KIND_SL_PARTIAL, 76_000.0))
    }
    engine._partial_bracket_engine.register_legs(legs.values())  # type: ignore[attr-defined]
    engine.drive_native_failsafe(now_ms=1.0)
    assert [snapshot.stop_level for snapshot in sent] == [76_000.0]

    tp = legs[_LEG_KIND_TP_PARTIAL]
    tp.leg_state = _LEG_STATE_TRIGGERING
    engine._dispatch_partial_bracket_close(tp)  # type: ignore[attr-defined]
    engine.drive_native_failsafe(now_ms=2.0)

    assert len(b.close_calls) == 1
    assert [snapshot.stop_level for snapshot in sent[1:]] == writes

    # The parent's later leg changes move its stop again.
    engine._partial_bracket_engine.register_leg(replace(  # type: ignore[attr-defined]
        legs[_LEG_KIND_SL_PARTIAL], coid="leg-x3", pine_id="S-X3",
        intent_key=f"S-X3{INTENT_KEY_SEP}S", oca_group="S-X3-oca",
        trigger_level=76_500.0, leg_state=_LEG_STATE_ARMED,
    ))
    engine.drive_native_failsafe(now_ms=3.0)
    assert sent[-1].stop_level == 76_500.0


# === §2.6.7 native fail-safe dispatcher drive ===
#
# These pin the contract that ``drive_native_failsafe`` is the SINGLE owner
# of the PUT outcome: it records a put-success on the dispatcher's normal
# return and a put-failure on any exception, so the plugin dispatcher stays
# a pure PUT-or-raise actuator and the retry budget cannot be double-counted.

def __test_drive_native_failsafe_dispatches_and_records_success__():
    """``drive_native_failsafe`` dispatches the worst-SL once and records the PUT success."""
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    snap = mgr.recompute_worst_sl(
        parent_entry_dispatch_ref=ref, active_sl_levels=[95.0, 90.0],
        now_ms=1000.0,
    )
    assert snap is not None and snap.stop_level == 90.0
    received = []
    engine.set_native_bracket_dispatcher(received.append)

    engine.drive_native_failsafe(now_ms=1000.0)

    # Dispatched exactly once with the worst-SL snapshot.
    assert len(received) == 1
    assert received[0].stop_level == 90.0
    assert received[0].generation == snap.generation
    # The else-branch recorded success: snapshot dropped + pending_put cleared
    # (NOT left in-flight, which is what a missing success-record would leave).
    assert mgr.pending_dispatch() == []
    assert mgr.get_state(ref).pending_put is False
    # A second drive does not re-dispatch — nothing is pending.
    engine.drive_native_failsafe(now_ms=1000.0)
    assert len(received) == 1


def __test_failsafe_confirmation_window_runs_on_the_wall_clock__(monkeypatch):
    """A PUT acked at a bar's close is not judged a full bar old on the next tick.

    The bar-open clock stands still for a whole bar and then jumps by the
    timeframe. Measured live (Capital.com cycles 294 and 297, a
    ``calc_on_every_tick`` strategy on a 1-minute chart): the fail-safe PUT
    acked at the bar's close was escalated to a confirmation-timeout
    DEGRADED one second later, on the next bar's first tick, before any
    reconcile could confirm it.
    """
    wall = [float(BAR_TS) + 59_000.0]
    monkeypatch.setattr(
        OrderSyncEngine, '_native_failsafe_now_ms', staticmethod(lambda: wall[0]))
    engine, pos = _mk_engine(_software_partial_broker())
    dispatched: list[float | None] = []
    engine.set_native_bracket_dispatcher(
        lambda snap: dispatched.append(snap.stop_level))
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("X", "L")] = _exit_order("L", 0.4, "X", limit=120.0, stop=90.0)
    engine.sync(BAR_TS)
    engine._route_event(
        _fill_event('buy', 1.0, 100.0, pine_id="L"))
    engine.sync(BAR_TS)
    assert dispatched == [90.0]
    ref = engine._resolve_parent_opening_ref("L")
    mgr = engine._native_failsafe_manager
    assert mgr.get_state(ref).batch_put_acked

    # Next bar's first tick, one second later: still inside the window.
    wall[0] += 1_000.0
    engine.sync(BAR_TS + 60_000)
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY

    # A confirmation that never arrives within the window still escalates.
    wall[0] += 30_000.0
    engine.sync(BAR_TS + 60_000)
    assert mgr.get_state(ref).health is FailsafeHealth.DEGRADED
    assert mgr.get_state(ref).degraded_reason == 'confirmation-timeout'


def __test_drive_native_failsafe_records_single_failure_per_dispatch__():
    """A raising dispatcher records exactly one PUT failure per drive, degrading after 3."""
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)
    calls = []

    def _raising_dispatcher(snapshot):
        calls.append(snapshot)
        raise RuntimeError("PUT failed")

    engine.set_native_bracket_dispatcher(_raising_dispatcher)

    # Default retry budget is 3 and exactly ONE failure is recorded per drive
    # (the engine wrapper is the sole failure owner; the dispatcher never
    # records), so it takes 3 drives to exhaust the budget and degrade — a
    # double-record would degrade after 2.
    engine.drive_native_failsafe(now_ms=1000.0)
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY
    engine.drive_native_failsafe(now_ms=1000.0)
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY
    engine.drive_native_failsafe(now_ms=1000.0)
    assert mgr.get_state(ref).health is FailsafeHealth.DEGRADING
    # Re-dispatched on each drive (the failure path re-queues the snapshot).
    assert len(calls) == 3


def __test_drive_native_failsafe_dispatcher_manual_intervention_blocks_entries__():
    """A dispatcher ``BrokerManualInterventionError`` blocks new entries and counts as a failed PUT.

    A dispatcher raising ``BrokerManualInterventionError`` is the plugin's
    report that it cannot place the fail-safe: the drive latches the
    report's entry block (so no new exposure opens on an unsafe broker
    state), books the attempt as a failed PUT for the retry budget, and
    returns. Nothing propagates and the run goes on."""
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)

    calls: list[object] = []

    def _reporting_dispatcher(snapshot):
        calls.append(snapshot)
        raise BrokerManualInterventionError(
            "cannot resolve parent dealId", intent_key=ref,
        )

    engine.set_native_bracket_dispatcher(_reporting_dispatcher)

    engine.drive_native_failsafe(now_ms=1000.0)

    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert not engine.venue_writes_blocked
    assert any(cause is not None and cause.startswith('intervention:')
               for cause in engine._entry_block_causes)
    # One failed PUT is inside the retry budget: the state is still healthy
    # and the snapshot is dispatched again by the next drive.
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY
    engine.drive_native_failsafe(now_ms=1000.0)
    assert len(calls) == 2


# === §2.6.7 native fail-safe observed recovery feed ===
#
# STEP 4: the reconcile-driven feed that ``record_native_bracket_observed``
# routes into. A successful PUT clears ``pending_put`` but leaves the state
# DEGRADING; only an observed snapshot matching the desired worst-SL flips it
# back to HEALTHY. Without this feed the stale-window timer would escalate
# DEGRADING -> DEGRADED and block new entries / brackets until a manual reset.

def __test_record_native_bracket_observed_recovers_degrading_to_healthy__():
    """An observed broker stop matching the desired worst-SL flips DEGRADING back to HEALTHY."""
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    # Restart-replay registers the parent DEGRADING (health/owner were not
    # persisted, so the broker-native stop cannot be assumed in place).
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0,
                        pending_confirmation=True, now_ms=1000.0)
    assert mgr.get_state(ref).health is FailsafeHealth.DEGRADING
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)
    # PUT succeeds (dispatcher returns) — clears pending_put, but the broker
    # side is not yet *confirmed* to carry the desired stop, so health holds.
    engine.set_native_bracket_dispatcher(lambda _snap: None)
    engine.drive_native_failsafe(now_ms=1000.0)
    assert mgr.get_state(ref).pending_put is False
    assert mgr.get_state(ref).health is FailsafeHealth.DEGRADING

    # Reconcile observes the broker carrying the desired worst-SL -> HEALTHY.
    engine.record_native_bracket_observed(
        ref, stop_level=90.0, profit_level=None, trailing_stop=None,
        now_ms=2000.0,
    )
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY


def __test_record_native_bracket_observed_external_edit_flips_owner_unknown__():
    """A mismatching observed stop (operator edit) quarantines the run.

    Ownership flips to UNKNOWN and the engine latches an external-intervention
    quarantine: it must NOT resend its now stale desired level over a manual
    edit, nor write anything else to the venue until the operator resumes.
    """
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)
    engine.set_native_bracket_dispatcher(lambda _snap: None)
    engine.drive_native_failsafe(now_ms=1000.0)
    assert mgr.get_state(ref).owner is FailsafeOwner.ENGINE_FAILSAFE

    engine.record_native_bracket_observed(
        ref, stop_level=80.0, profit_level=None, trailing_stop=None,
        now_ms=2000.0,
    )
    assert mgr.get_state(ref).owner is FailsafeOwner.UNKNOWN
    assert engine.quarantined
    assert engine.venue_writes_blocked


@pytest.mark.parametrize('policy', ['ignore', 're_place', 'halt'])
def __test_native_failsafe_external_edit_follows_the_unexpected_cancel_policy__(policy):
    """A moved fail-safe stop gets the configured policy, like any external edit.

    ``ignore`` / ``re_place`` leave the run trading (ownership still flips to
    UNKNOWN, so the edit is not overwritten). ``halt`` is no policy any more:
    an unknown policy fails closed into the external-intervention
    quarantine, and the process keeps running.
    """
    b = MockBroker()
    b.on_unexpected_cancel = policy
    engine, _ = _mk_engine(b)
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)
    engine.set_native_bracket_dispatcher(lambda _snap: None)
    engine.drive_native_failsafe(now_ms=1000.0)

    engine.record_native_bracket_observed(
        ref, stop_level=80.0, profit_level=None, trailing_stop=None,
        now_ms=2000.0,
    )
    assert mgr.get_state(ref).owner is FailsafeOwner.UNKNOWN
    if policy == 'halt':
        assert engine.quarantine_kind is QuarantineKind.EXTERNAL_INTERVENTION
        assert engine.venue_writes_blocked
    else:
        assert not engine.quarantined
        assert not engine.venue_writes_blocked


def __test_a_queued_close_is_booked_under_an_external_report_without_venue_writes__():
    """A fill queued before an external-intervention report is booked by the next drain.

    The reported shape: a plugin yields the fill of a manual close, then its
    ``report_external_intervention`` delivers the signal. The engine latches
    the external-intervention quarantine and keeps running, so the next
    ``apply_async_events`` books the queued close -- without letting the
    booking cancel the now orphaned stop, or write anything else.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    writes_before = (len(b.entry_calls), len(b.exit_calls), len(b.close_calls),
                     len(b.cancel_calls))

    engine.on_order_event(replace(
        _fill_event('sell', 1.0, 49_500.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id="manual-1"),
        pine_id=None, from_entry="L",
    ))
    engine._quarantine_intervention(  # type: ignore[attr-defined]
        UnexpectedCancelError("position closed by someone else"))
    assert engine.quarantine_kind is QuarantineKind.EXTERNAL_INTERVENTION
    assert pos.size == 1.0

    engine.apply_async_events()
    assert pos.size == 0.0
    assert engine.venue_writes_blocked
    assert (len(b.entry_calls), len(b.exit_calls), len(b.close_calls),
            len(b.cancel_calls)) == writes_before


@pytest.mark.parametrize('stale_window', [
    pytest.param({}, id='default_window'),
    pytest.param({'stale_window_ms': 100.0}, id='window_elapsed_before_the_drive'),
])
def __test_enqueue_native_bracket_observed_recovers_on_drive__(stale_window):
    """An enqueued observed confirm is applied only when the next drive drains the queue."""
    # Thread-safe production path: the reconcile (broker-loop) thread enqueues;
    # the MAIN thread applies it inside drive_native_failsafe, so the manager
    # state is mutated from one thread only. Nothing is applied until the next
    # drive drains the queue. The queued confirm is applied BEFORE
    # tick_stale_window: a confirm that lands after the stale window has elapsed
    # must still recover the parent (DEGRADING -> HEALTHY), not lose the race to
    # a DEGRADED escalation (on_native_bracket_observed recovers only from
    # DEGRADING).
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0,
                        pending_confirmation=True, now_ms=1000.0,
                        **stale_window)
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)
    engine.set_native_bracket_dispatcher(lambda _snap: None)
    engine.drive_native_failsafe(now_ms=1000.0)  # PUT lands, still DEGRADING
    assert mgr.get_state(ref).health is FailsafeHealth.DEGRADING

    # Enqueue the observed confirm — queued, not yet applied.
    engine.enqueue_native_bracket_observed(
        ref, stop_level=90.0, profit_level=None, trailing_stop=None)
    assert mgr.get_state(ref).health is FailsafeHealth.DEGRADING

    # The next drive drains the queue first -> HEALTHY. With the short window,
    # now_ms is 1000ms past degrading_since: the drained confirm wins because
    # it runs first.
    engine.drive_native_failsafe(now_ms=2000.0)
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY


def __test_drive_native_failsafe_coalesces_observed_keeps_latest__():
    """The drain coalesces observations per ref and applies only the latest snapshot."""
    # The reconcile (broker-loop) thread can enqueue several observations for
    # one parent between two main-thread drives (the bar interval spans many
    # polls). The drain must coalesce per ref and apply only the LATEST: a
    # stale pre-PUT mismatch enqueued ahead of the fresh matching snapshot must
    # NOT flip ENGINE_FAILSAFE -> UNKNOWN (which on_native_bracket_observed
    # cannot undo from a later match), or the parent would strand until reset.
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0,
                        pending_confirmation=True, now_ms=1000.0)
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)
    engine.set_native_bracket_dispatcher(lambda _snap: None)
    engine.drive_native_failsafe(now_ms=1000.0)  # PUT lands, still DEGRADING
    assert mgr.get_state(ref).owner is FailsafeOwner.ENGINE_FAILSAFE
    assert mgr.get_state(ref).health is FailsafeHealth.DEGRADING

    # Poll 1 still saw the pre-PUT broker level (stale mismatch); poll 2 saw
    # the desired worst-SL. Both queued before the next drive.
    engine.enqueue_native_bracket_observed(
        ref, stop_level=80.0, profit_level=None, trailing_stop=None)
    engine.enqueue_native_bracket_observed(
        ref, stop_level=90.0, profit_level=None, trailing_stop=None)
    engine.drive_native_failsafe(now_ms=2000.0)
    # Latest (matching) snapshot wins: ownership stays engine, state recovers.
    assert mgr.get_state(ref).owner is FailsafeOwner.ENGINE_FAILSAFE
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY


def __test_drive_native_failsafe_manual_edit_before_recompute_flips_unknown__():
    """A manual edit matching no outstanding level flips UNKNOWN and drops the queued PUT."""
    # The outstanding-levels exemption covers an observation that diverges from
    # the new desired level ONLY when it equals a level the broker still
    # legitimately carries (the baseline or a dispatched level). An operator's
    # manual broker-side edit observed BEFORE a same-sync recompute queued the
    # next PUT diverges from BOTH the new desired and every outstanding entry —
    # it must flip ownership to UNKNOWN, not be silently overwritten by the
    # queued PUT.
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    # First worst-SL armed at 90.0, dispatched + confirmed HEALTHY/engine-owned.
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)
    engine.set_native_bracket_dispatcher(lambda _snap: None)
    engine.drive_native_failsafe(now_ms=1000.0)
    engine.record_native_bracket_observed(
        ref, stop_level=90.0, profit_level=None, trailing_stop=None,
        now_ms=1000.0,
    )
    assert mgr.get_state(ref).owner is FailsafeOwner.ENGINE_FAILSAFE
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY

    # Operator manually moves the broker stop to 70.0; the reconcile poll
    # observes it and enqueues it (broker-loop thread).
    engine.enqueue_native_bracket_observed(
        ref, stop_level=70.0, profit_level=None, trailing_stop=None)
    # Before the drain, a leg-driven recompute on this same sync moves the
    # worst-SL to 85.0 and queues a fresh PUT (generation bumped, _pending set,
    # PUT not yet dispatched). The outstanding baseline captures the broker's
    # old 90.0 below the freshly dispatched 85.0.
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[85.0], now_ms=2000.0)
    assert [e.sl for e in mgr.get_state(ref).outstanding] == [90.0, 85.0]

    # drive drains the queued 70.0 observation first: it matches neither the
    # new desired (85.0) nor any outstanding level (90.0) -> external edit. The
    # owner flips to UNKNOWN AND the queued 85.0 PUT must be dropped, never
    # dispatched — dispatching it here would overwrite the operator's manual
    # 70.0 edit the guard exists to preserve.
    dispatched: list[float | None] = []
    engine.set_native_bracket_dispatcher(
        lambda snap: dispatched.append(snap.stop_level))
    engine.drive_native_failsafe(now_ms=2000.0)
    assert mgr.get_state(ref).owner is FailsafeOwner.UNKNOWN
    assert dispatched == []


def __test_drive_native_failsafe_stale_baseline_after_dispatch_keeps_engine__():
    """A stale post-dispatch baseline observation is exempt, keeping the parent engine-owned."""
    # The outstanding baseline must survive the queued snapshot being popped on
    # dispatch. The reconcile thread can sample the broker AFTER the fresh PUT
    # dispatched (``mark_dispatch_in_flight`` / ``record_put_success`` already
    # cleared ``_pending`` and ``pending_put``) but BEFORE the confirming poll
    # arrives, so the lone observation still reports the old baseline SL. Gating
    # the exemption on the queued snapshot's presence would misread that stale
    # sample as an external edit and flip ENGINE_FAILSAFE -> UNKNOWN, stranding
    # the parent until manual reset. The outstanding list (populated at
    # recompute, cleared on confirm) keeps the parent engine-owned across this
    # window.
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)
    engine.set_native_bracket_dispatcher(lambda _snap: None)
    engine.drive_native_failsafe(now_ms=1000.0)
    engine.record_native_bracket_observed(
        ref, stop_level=90.0, profit_level=None, trailing_stop=None,
        now_ms=1000.0,
    )
    assert mgr.get_state(ref).owner is FailsafeOwner.ENGINE_FAILSAFE
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY

    # A leg-driven recompute moves the worst-SL to 85.0; THIS drive dispatches
    # it (so ``_pending`` is popped and ``pending_put`` is cleared by the
    # synchronous success record). The outstanding baseline captures the
    # broker's 90.0 below the freshly dispatched 85.0.
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[85.0], now_ms=2000.0)
    assert [e.sl for e in mgr.get_state(ref).outstanding] == [90.0, 85.0]
    dispatched: list[float | None] = []
    engine.set_native_bracket_dispatcher(
        lambda snap: dispatched.append(snap.stop_level))
    engine.drive_native_failsafe(now_ms=2000.0)
    assert dispatched == [85.0]
    assert ref not in mgr._pending
    assert mgr.get_state(ref).pending_put is False

    # A reconcile poll that ran before the 85.0 PUT landed at the broker now
    # enqueues the stale 90.0; the confirming 85.0 poll has not arrived yet.
    engine.enqueue_native_bracket_observed(
        ref, stop_level=90.0, profit_level=None, trailing_stop=None)
    dispatched.clear()
    engine.drive_native_failsafe(now_ms=3000.0)
    # Stale baseline sample is exempt: ownership stays engine, no spurious PUT.
    assert mgr.get_state(ref).owner is FailsafeOwner.ENGINE_FAILSAFE
    assert dispatched == []

    # The confirming poll lands -> HEALTHY and the outstanding list is consumed.
    engine.enqueue_native_bracket_observed(
        ref, stop_level=85.0, profit_level=None, trailing_stop=None)
    engine.drive_native_failsafe(now_ms=4000.0)
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY
    assert mgr.get_state(ref).outstanding == []

    # With the baseline cleared, a genuine edit back to 90.0 is no longer
    # exempt and correctly flips ownership to UNKNOWN.
    engine.enqueue_native_bracket_observed(
        ref, stop_level=90.0, profit_level=None, trailing_stop=None)
    engine.drive_native_failsafe(now_ms=5000.0)
    assert mgr.get_state(ref).owner is FailsafeOwner.UNKNOWN


def __test_drive_native_failsafe_first_arm_none_baseline_keeps_engine__():
    """A first-arm ``None`` baseline observation is exempt, keeping the parent engine-owned."""
    # The outstanding exemption must survive the FIRST arm, where the broker
    # legitimately carries no stop at all. ``recompute_worst_sl`` records a
    # baseline entry with ``sl=None`` (the old desired) on the first PUT, so a
    # stale reconcile poll that still sees ``stop_level=None`` after the PUT
    # dispatched but before the confirming poll lands must NOT be misread as an
    # external edit. A model keyed on "is there a non-None baseline" would skip
    # it here (the value is a legitimate ``None``) and flip ENGINE_FAILSAFE ->
    # UNKNOWN, stranding the freshly armed parent until manual reset. The
    # explicit baseline entry keeps the parent engine-owned.
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    # First worst-SL armed at 90.0; the broker carried no stop before, so the
    # baseline entry carries sl=None below the freshly dispatched 90.0.
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)
    assert [e.sl for e in mgr.get_state(ref).outstanding] == [None, 90.0]
    dispatched: list[float | None] = []
    engine.set_native_bracket_dispatcher(
        lambda snap: dispatched.append(snap.stop_level))
    engine.drive_native_failsafe(now_ms=1000.0)
    assert dispatched == [90.0]
    assert ref not in mgr._pending
    assert mgr.get_state(ref).pending_put is False

    # A reconcile poll that ran before the 90.0 PUT landed still reports no
    # broker stop (None); the confirming poll has not arrived yet.
    engine.enqueue_native_bracket_observed(
        ref, stop_level=None, profit_level=None, trailing_stop=None)
    dispatched.clear()
    engine.drive_native_failsafe(now_ms=2000.0)
    # Stale baseline None sample is exempt: ownership stays engine, no spurious
    # PUT, the outstanding list still live.
    assert mgr.get_state(ref).owner is FailsafeOwner.ENGINE_FAILSAFE
    assert dispatched == []
    assert [e.sl for e in mgr.get_state(ref).outstanding] == [None, 90.0]

    # The confirming 90.0 poll lands -> HEALTHY and the outstanding list is
    # consumed.
    engine.enqueue_native_bracket_observed(
        ref, stop_level=90.0, profit_level=None, trailing_stop=None)
    engine.drive_native_failsafe(now_ms=3000.0)
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY
    assert mgr.get_state(ref).outstanding == []


def __test_drive_native_failsafe_coalesced_flush_records_baseline__():
    """A coalesced trail flush records the broker baseline, exempting a later stale poll."""
    # The trail-coalesce flush path (``flush_coalesced_trails``) dispatches a
    # throttled trail PUT WITHOUT going through ``recompute_worst_sl``'s
    # baseline capture. It must still record the broker baseline (the previously
    # dispatched trail level) as an outstanding entry — otherwise a stale
    # reconcile poll that still sees the old broker level after the flushed PUT
    # returns has no exemption (the trail-coalesce exemption was cleared with
    # ``pending_trail_change_ts_ms``) and wrongly flips ENGINE_FAILSAFE ->
    # UNKNOWN.
    engine, _ = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    ref = "run-pi-bar-e0"
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    dispatched: list[float | None] = []
    engine.set_native_bracket_dispatcher(
        lambda snap: dispatched.append(snap.stop_level))

    # Lifecycle arm at 90.0, confirmed HEALTHY/engine-owned.
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[90.0], now_ms=1000.0)
    engine.drive_native_failsafe(now_ms=1000.0)
    engine.record_native_bracket_observed(
        ref, stop_level=90.0, profit_level=None, trailing_stop=None,
        now_ms=1000.0)
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY

    # First trail move to 88.0 dispatches immediately (no prior trail dispatch
    # timestamp) and is confirmed; this seeds last_trail_dispatched_level=88.0.
    dispatched.clear()
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[88.0], now_ms=2000.0,
                           trigger_kind='trail')
    engine.drive_native_failsafe(now_ms=2000.0)
    assert dispatched == [88.0]
    engine.record_native_bracket_observed(
        ref, stop_level=88.0, profit_level=None, trailing_stop=None,
        now_ms=2000.0)
    assert mgr.get_state(ref).last_trail_dispatched_level == 88.0

    # Second trail move to 86.0 within the coalesce window is throttled (no PUT).
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[86.0], now_ms=2100.0,
                           trigger_kind='trail')
    assert mgr.get_state(ref).pending_trail_change_ts_ms == 2100.0
    assert ref not in mgr._pending

    # After the coalesce window elapses, drive flushes the throttled 86.0 PUT.
    # The flush must capture the broker baseline (88.0) and arm the flag.
    dispatched.clear()
    engine.drive_native_failsafe(now_ms=2400.0)
    assert dispatched == [86.0]
    assert [e.sl for e in mgr.get_state(ref).outstanding] == [88.0, 86.0]
    assert mgr.get_state(ref).pending_trail_change_ts_ms is None

    # A stale poll that still saw 88.0 (before the 86.0 PUT landed) is exempt:
    # it equals the recorded baseline level, so ownership stays engine.
    engine.enqueue_native_bracket_observed(
        ref, stop_level=88.0, profit_level=None, trailing_stop=None)
    dispatched.clear()
    engine.drive_native_failsafe(now_ms=3000.0)
    assert mgr.get_state(ref).owner is FailsafeOwner.ENGINE_FAILSAFE
    assert dispatched == []

    # The confirming 86.0 poll lands -> HEALTHY and the outstanding list is
    # consumed.
    engine.enqueue_native_bracket_observed(
        ref, stop_level=86.0, profit_level=None, trailing_stop=None)
    engine.drive_native_failsafe(now_ms=4000.0)
    assert mgr.get_state(ref).health is FailsafeHealth.HEALTHY
    assert mgr.get_state(ref).outstanding == []


# === §2.6.7 a native fail-safe stop the plugin withholds ===

def __test_withheld_failsafe_blocks_the_entry_until_the_plugin_lifts_it__():
    """The plugin's withheld set closes the entry gate of the next sync, without a quarantine.

    The set reaches the engine from the broker thread at any time; the sync
    dispatches before it drives the fail-safe, so the gate applies the latest
    set itself, a parent registered after the publication included. An empty
    set lifts it and the re-emitted entry goes out.
    """
    broker = MockBroker()
    engine, pos = _mk_engine(broker)
    mgr = engine._native_failsafe_manager
    engine.set_native_failsafe_withheld({'p-held'})
    mgr.register_parent(parent_entry_dispatch_ref='p-held', symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    engine.sync(BAR_TS)
    assert broker.entry_calls == []
    state = mgr.get_state('p-held')
    assert state.withheld is True and state.health is FailsafeHealth.HEALTHY
    assert not engine.quarantined

    engine.set_native_failsafe_withheld(())
    engine.sync(BAR_TS + 60_000)
    assert len(broker.entry_calls) == 1
    assert state.withheld is False
    assert not engine.quarantined


def __test_withheld_entry_skip_names_its_own_reason__():
    """A withheld stop drops the entry with ``native_failsafe_withheld_entry``, a degraded one not."""
    engine, _pos = _mk_engine(MockBroker())
    mgr = engine._native_failsafe_manager
    mgr.register_parent(parent_entry_dispatch_ref='p-held', symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    intent = EntryIntent(pine_id='L', symbol=SYMBOL, side='buy', qty=1.0,
                         order_type=OrderType.MARKET)
    mgr.set_withheld({'p-held'})
    assert engine._native_failsafe_entry_skip(intent).reason == 'native_failsafe_withheld_entry'
    mgr.set_withheld(())
    mgr.register_parent(parent_entry_dispatch_ref='p-restart', symbol=SYMBOL,
                        parent_side='long', mintick=1.0, pending_confirmation=True,
                        now_ms=float(BAR_TS))
    assert engine._native_failsafe_entry_skip(intent).reason == 'native_failsafe_blocked_entry'


# === §2.6.7 native fail-safe state retirement on parent cancel/close ===
#
# A parent whose position vanishes (external close, cancel, reject) must have
# its NativeStopState retired — else a DEGRADING/DEGRADED state strands and
# block_new_entry blocks the symbol indefinitely under non-halting
# on_unexpected_cancel policies. The WATCH-phase flat-snapshot cascade only
# retires from_entries that still have legs in the ledger (and early-returns on
# an empty ledger), so a state that outlived its legs needs the cancel/reject
# event handlers to retire it via _retire_native_failsafe_for_entry.

def __test_retire_native_failsafe_for_entry_drops_parked_state__():
    """``_retire_native_failsafe_for_entry`` resolves the parent COID and retires the state."""
    # The helper resolves the parent COID via the live entry envelope — the
    # leg-less case the WATCH cascade misses — and retires the state.
    engine, pos = _mk_engine(MockBroker())
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    coid = engine._envelopes["L"].client_order_id('e')
    mgr = engine._native_failsafe_manager
    mgr.register_parent(parent_entry_dispatch_ref=coid, symbol=SYMBOL,
                        parent_side='long', mintick=1.0,
                        pending_confirmation=True, now_ms=float(BAR_TS))
    assert mgr.get_state(coid).health is FailsafeHealth.DEGRADING

    engine._retire_native_failsafe_for_entry("L")
    assert mgr.get_state(coid).health is FailsafeHealth.RETIRED


@pytest.mark.parametrize('event_type, pine_id', [
    pytest.param('cancelled', "L", id='cancel'),
    pytest.param('cancelled', None, id='cancel_without_pine_id'),
    pytest.param('rejected', None, id='reject_without_pine_id'),
])
def __test_unexpected_cancel_event_retires_native_failsafe_state__(event_type, pine_id):
    """An unexpected cancel or reject event for an entry retires that parent's native fail-safe state."""
    # A broker-synthesized cancel / reject status event may carry only the
    # exchange order id (``pine_id`` and ``from_entry`` both None). The event is
    # still matched to the entry intent via ``_find_key_for_order_id``, so the
    # parent's native fail-safe state must be retired using the matched ``key``:
    # deriving the id from the event would pass ``''`` and leave a DEGRADING /
    # DEGRADED state parked under the COID, blocking the symbol indefinitely.
    engine, pos = _mk_engine(MockBroker())
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    coid = engine._envelopes["L"].client_order_id('e')
    deal_id = engine._order_mapping["L"][0]
    mgr = engine._native_failsafe_manager
    mgr.register_parent(parent_entry_dispatch_ref=coid, symbol=SYMBOL,
                        parent_side='long', mintick=1.0,
                        pending_confirmation=True, now_ms=float(BAR_TS))
    assert mgr.get_state(coid).health is FailsafeHealth.DEGRADING

    status = OrderStatus.CANCELLED if event_type == 'cancelled' else OrderStatus.REJECTED
    event = OrderEvent(
        order=ExchangeOrder(
            id=deal_id, symbol=SYMBOL, side='buy',
            order_type=OrderType.MARKET, qty=1.0, filled_qty=0.0,
            remaining_qty=1.0, price=None, stop_price=None,
            average_fill_price=None, status=status,
            timestamp=0.0, fee=0.0, fee_currency="",
        ),
        event_type=event_type, fill_price=None, fill_qty=None,
        timestamp=0.0, pine_id=pine_id, from_entry=None,
    )
    engine._route_event(event)
    assert mgr.get_state(coid).health is FailsafeHealth.RETIRED


def __test_failsafe_lifecycle_events_reach_the_broker_log_without_a_sink__(caplog):
    """§2.6.7 fail-safe lifecycle events must be visible in the broker log.

    Live runs install no broker_event_sink, so these events used to vanish
    into the module logger — a degradation that froze a symbol's entry gate
    for three live cycles was only diagnosable from the per-signal
    entry-block warnings (task #114).
    """

    b = MockBroker()
    engine, _ = _mk_engine(b)

    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine._emit_broker_event(NativeFailsafeStateTransitionEvent(
            parent_entry_dispatch_ref='ref-1', symbol=SYMBOL,
            from_state='healthy', to_state='degraded',
            reason='confirmation-timeout',
        ))
        engine._emit_broker_event(BrokerNativeFailsafeUnavailableEvent(
            parent_entry_dispatch_ref='ref-1', symbol=SYMBOL,
            reason='confirmation-timeout',
        ))
        engine._emit_broker_event(BrokerNativeFailsafeExternalEditEvent(
            parent_entry_dispatch_ref='ref-1', symbol=SYMBOL,
            desired_level=101.0, actual_level=None,
        ))

    messages = [rec.getMessage() for rec in caplog.records]
    assert any('healthy -> degraded' in m for m in messages)
    assert any('DEGRADED on' in m and 'entry gate engaged' in m
               for m in messages)
    assert any('ownership -> UNKNOWN' in m for m in messages)


def __test_routine_failsafe_transitions_are_info_degradation_warns__(caplog):
    """Retiring with the closed position or confirming the protection is routine.

    Measured live: every closed position logged "native fail-safe healthy ->
    retired ... dealId disappeared" as a WARNING (14 in the last 30 cycles).
    """

    b = MockBroker()
    engine, _ = _mk_engine(b)

    with caplog.at_level(logging.INFO, logger="pyne_core_logger"):
        for from_state, to_state in (("healthy", "retired"), ("degrading", "healthy"),
                                     ("healthy", "degrading"), ("degrading", "degraded")):
            engine._emit_broker_event(NativeFailsafeStateTransitionEvent(  # noqa: SLF001
                parent_entry_dispatch_ref='ref-1', symbol=SYMBOL,
                from_state=from_state, to_state=to_state, reason='r',
            ))

    assert [r.levelno for r in caplog.records if "native fail-safe" in r.getMessage()] == [
        logging.INFO, logging.INFO, logging.WARNING, logging.WARNING]
