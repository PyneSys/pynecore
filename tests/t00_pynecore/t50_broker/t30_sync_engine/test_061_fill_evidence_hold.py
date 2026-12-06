"""
Fill-evidence hold of a tentatively cancelled entry

An entry whose cancel or terminal arrives without execution evidence is
held until the evidence settles it: across strategy diffs, OCA cascades,
restarts and queued fills that land next to the cancel.
"""
import dataclasses
import sqlite3
import time
from dataclasses import dataclass, field

import pytest

from pynecore.core.broker.models import (
    CANCEL_REASON_VENUE_POSITION_CLEARED,
    CancelDispositionOutcome,
    CapabilityLevel,
    DispatchEnvelope,
    EntryIntent,
    ExchangeCapabilities,
    OrderExecution,
    OrderStatus,
    OrderType,
)
from pynecore.core.broker.storage import (
    ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND,
    ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND,
    BrokerStore,
)
from pynecore.core.broker.store_helpers import (
    EXTRAS_KEY_INTENT_PARTIAL_QTY,
    EXTRAS_KEY_LEG_KIND,
    EXTRAS_KEY_LEG_STATE,
    EXTRAS_KEY_PARENT_ENTRY_DISPATCH_REF,
    EXTRAS_KEY_PARENT_PINE_ENTRY_ID,
    EXTRAS_KEY_TRIGGER_OFFSET,
    LEG_KIND_TP_PARTIAL,
    LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED,
    LEG_STATE_ARMED,
    LEG_STATE_CANCEL_TENTATIVE,
    LEG_STATE_PENDING_ENTRY,
    STATE_PARTIAL_BRACKET_LEG,
)
from pynecore.core.broker.sync_engine import OrderSyncEngine, _CancelTentativeMeta
from types import SimpleNamespace

from .._cancel_tentative_harness import (
    BAR_TS,
    _ct_order_event,
    _ct_unknown_execution,
    _HeldCloseBroker,
    _hold_positive_terminal,
    _mk_engine,
    _MockBroker,
    _run_identity,
    _seed_parent_intent_and_leg,
    SYMBOL,
    _venue_parent,
)


def __test_a_tentative_cancel_without_execution_evidence_stays_tentative__():
    """A cancellation whose executed quantity is unknown confirms nothing.

    The venue's cancel push of the tentative parent omits the executed
    quantity. The parent stays tentative with its legs and mapping; the
    execution reported afterwards resolves it as filled and arms the leg. The
    same push with a reported zero confirms the cancel
    (:func:`__test_an_unexecuted_tentative_parent_cancel_still_aborts_its_legs__`).
    """
    broker = _MockBroker()
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    leg.parent_entry_dispatch_ref = sorted(engine._parent_dispatch_refs('parent'))[0]
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )

    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))

    assert intent.intent_key in engine._cancel_disposition_pending
    assert leg.leg_state == LEG_STATE_CANCEL_TENTATIVE
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert intent.intent_key in engine._envelopes

    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))

    assert engine._cancel_disposition_pending == {}
    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED
    assert engine.quarantined is False


@pytest.mark.parametrize('terminal', ['cancelled', 'venue_cancelled', 'rejected'])
def __test_an_entry_terminal_without_execution_evidence_keeps_the_entry__(terminal):
    """A terminal event of an entry with an unknown executed quantity retires nothing.

    Neither the legs nor the mapping or the entry intent are dropped; the
    terminal event delivered again with the venue's zero then ends the entry
    and aborts its legs as before.
    """
    import dataclasses
    broker = _MockBroker()
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    event = _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)
    if terminal == 'venue_cancelled':
        event = dataclasses.replace(event, cancel_reason='venue_rejected')
    elif terminal == 'rejected':
        event = dataclasses.replace(
            event, event_type='rejected',
            order=dataclasses.replace(event.order, status=OrderStatus.REJECTED))

    engine._route_event(_ct_unknown_execution(event))

    assert leg.leg_state == LEG_STATE_PENDING_ENTRY
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert engine._active_intents.get(intent.intent_key) is not None
    assert intent.intent_key in engine._envelopes
    assert engine.quarantined is False and not engine.quarantined

    engine._route_event(event)

    assert leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
    assert intent.intent_key not in engine._order_mapping


def __test_an_entry_cancel_without_execution_evidence_lets_a_late_fill_arm_the_legs__():
    """The execution reported after an evidence-less cancel still arms the entry's legs."""
    broker = _MockBroker()
    engine = _mk_engine(broker)
    _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    leg.parent_entry_dispatch_ref = sorted(engine._parent_dispatch_refs('parent'))[0]

    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))

    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED


@pytest.mark.parametrize('diff', ['removed', 'replaced'])
@pytest.mark.parametrize('evidence', ['fill', 'zero'])
def __test_a_strategy_diff_keeps_an_entry_awaiting_execution_evidence__(diff, evidence):
    """A strategy cancel or amend between an evidence-less terminal event and its evidence.

    The entry's order is terminal at the venue with an unknown executed
    quantity. The next diff drops the entry (or re-places it at another
    quantity): nothing is sent to the venue and the mapping, envelope, intent
    and pending leg stay. A later execution then arms the leg; the venue's
    reported zero instead ends the entry and aborts the leg.
    """
    import dataclasses
    broker = _MockBroker()
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    leg.parent_entry_dispatch_ref = sorted(engine._parent_dispatch_refs('parent'))[0]
    cancelled = _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)
    engine._route_event(_ct_unknown_execution(cancelled))

    engine._diff_and_dispatch(
        [] if diff == 'removed' else [dataclasses.replace(intent, qty=2.0)])

    assert broker.cancel_calls == [] and broker.cancel_with_outcome_calls == []
    assert engine._active_intents.get(intent.intent_key) == intent
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert intent.intent_key in engine._envelopes
    assert leg.leg_state == LEG_STATE_PENDING_ENTRY
    assert engine._forced_cancel_pending == {} and engine._cancel_disposition_pending == {}

    if evidence == 'fill':
        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                            fill_id='x-1'))
        assert engine._position.size == pytest.approx(0.4)
        assert leg.leg_state == LEG_STATE_ARMED
    else:
        engine._route_event(cancelled)
        assert leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
        assert intent.intent_key not in engine._order_mapping
    assert engine._entries_awaiting_fill_evidence == {}


@pytest.mark.parametrize('evidence', ['fill', 'zero'])
def __test_an_oca_cascade_keeps_an_entry_awaiting_execution_evidence__(evidence):
    """An OCA sibling's fill between an evidence-less terminal event and its evidence.

    The entry's order is terminal at the venue with an unknown executed
    quantity when a sibling of its ``cancel`` OCA group fills. The cascade
    sends nothing and keeps the entry's intent, mapping, envelope and pending
    leg, so the evidence that follows is applied to the entry as without the
    cascade: a later execution arms the leg, the venue's reported zero ends
    the entry and aborts the leg.
    """
    import dataclasses
    broker = _MockBroker()
    engine = _mk_engine(broker)
    seeded = _seed_parent_intent_and_leg(engine)
    intent = dataclasses.replace(seeded, oca_name='grp', oca_type='cancel')
    engine._active_intents[intent.intent_key] = intent
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    leg.parent_entry_dispatch_ref = sorted(engine._parent_dispatch_refs('parent'))[0]
    cancelled = _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)
    engine._route_event(_ct_unknown_execution(cancelled))
    sibling = EntryIntent(pine_id='sibling', symbol=SYMBOL, side='sell', qty=1.0,
                          order_type=OrderType.MARKET, oca_name='grp', oca_type='cancel')
    engine._active_intents[sibling.intent_key] = sibling

    engine._cascade_oca_cancel_for_key(sibling.intent_key)

    assert broker.cancel_calls == [] and broker.cancel_with_outcome_calls == []
    assert engine._active_intents.get(intent.intent_key) == intent
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert intent.intent_key in engine._envelopes
    assert leg.leg_state == LEG_STATE_PENDING_ENTRY
    assert engine._forced_cancel_pending == {} and engine._cancel_disposition_pending == {}

    if evidence == 'fill':
        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                            fill_id='x-1'))
        assert engine._position.size == pytest.approx(0.4)
        assert leg.leg_state == LEG_STATE_ARMED
    else:
        engine._route_event(cancelled)
        assert leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
        assert intent.intent_key not in engine._order_mapping
    assert engine._entries_awaiting_fill_evidence == {}


def __test_a_cancel_of_an_entry_awaiting_execution_evidence_does_not_land__():
    """Both cancel helpers answer ``False`` for an entry held for its execution evidence.

    A caller acting on a landed cancel would retire the entry's state or
    send its replacement; ``False`` keeps both, with no venue round-trip and
    nothing parked.
    """
    broker = _MockBroker()
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))

    assert engine._dispatch_cancel(intent) is False
    assert engine._dispatch_cancel_strict(intent) is False
    assert broker.cancel_calls == [] and broker.cancel_with_outcome_calls == []
    assert engine._forced_cancel_pending == {}
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert intent.intent_key in engine._envelopes


def __test_a_residual_cancel_that_did_not_land_keeps_the_remainder_mapped__():
    """A ``False`` residual cancel after a partial-fill resolution keeps the remainder tracked.

    ``execute_cancel`` returning ``False`` says the cancel did not land: the
    unfilled remainder still rests at the venue, so its mapping stays and its
    later execution still routes to the entry whose legs protect the position.
    """
    broker = _MockBroker(cancel_returns=[False])
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    leg.parent_entry_dispatch_ref = sorted(engine._parent_dispatch_refs('parent'))[0]
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )

    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))

    assert engine._cancel_disposition_pending == {}
    assert len(broker.cancel_calls) == 1
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED
    assert engine.quarantined is False


def __test_an_unexecuted_tentative_parent_cancel_still_aborts_its_legs__():
    """A cancellation with nothing executed stays a confirmed cancel."""
    broker = _MockBroker()
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )

    engine._route_event(_ct_order_event('cancelled', filled_qty=0.0, fill_qty=None))

    assert engine._cancel_disposition_pending == {}
    assert leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
    assert intent.intent_key not in engine._envelopes


@pytest.mark.parametrize('cancel_reason', [None, 'venue_rejected'])
def __test_a_cancel_delivered_before_its_execution_keeps_the_entry_legs__(cancel_reason):
    """A cancelled entry that executed 0.4 keeps its legs, the execution arms them.

    No cancel is in flight: the remainder was cancelled by someone else or by
    the venue itself, and the venue pushed the cancellation ahead of the
    execution it reports in ``filled_qty``.
    """
    import dataclasses
    broker = _MockBroker()
    engine = _mk_engine(broker)
    _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    leg.parent_entry_dispatch_ref = sorted(engine._parent_dispatch_refs('parent'))[0]
    cancelled = dataclasses.replace(
        _ct_order_event('cancelled', filled_qty=0.4, fill_qty=None),
        cancel_reason=cancel_reason,
    )

    engine._route_event(cancelled)
    assert leg.leg_state == LEG_STATE_PENDING_ENTRY
    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))

    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED


@pytest.mark.parametrize('oca_type', ['cancel', 'reduce'])
def __test_an_oca_cascade_over_a_held_entry_is_not_undone_by_its_evidence__(oca_type):
    """The OCA verdict on a held entry survives the venue's later zero.

    A sibling of the held entry's OCA group fills. The cascade sends nothing
    for the held entry, but its Pine order follows the group: a ``cancel``
    group drops it, a ``reduce`` group shrinks it by the sibling's fill. When
    the venue then reports that the held order executed nothing, the entry is
    retired and its Pine order stays as the group left it, so the next sync
    neither sends the cancelled entry again nor its full original size.
    """
    import dataclasses
    broker = _MockBroker()
    engine = _mk_engine(broker)
    seeded = _seed_parent_intent_and_leg(engine)
    intent = dataclasses.replace(seeded, oca_name='grp', oca_type=oca_type)
    engine._active_intents[intent.intent_key] = intent
    pine_order = SimpleNamespace(size=1.0, sign=1.0)
    engine._position.entry_orders['parent'] = pine_order  # type: ignore[assignment]
    cancelled = _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)
    engine._route_event(_ct_unknown_execution(cancelled))
    sibling = EntryIntent(pine_id='sibling', symbol=SYMBOL, side='sell', qty=1.0,
                          order_type=OrderType.MARKET, oca_name='grp', oca_type=oca_type)
    engine._active_intents[sibling.intent_key] = sibling

    if oca_type == 'cancel':
        engine._cascade_oca_cancel_for_key(sibling.intent_key)
        assert 'parent' not in engine._position.entry_orders
    else:
        sibling_fill = dataclasses.replace(
            _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='s-1'),
            pine_id='sibling')
        engine._cascade_oca_reduce(sibling_fill)
        assert engine._position.entry_orders['parent'] is pine_order
        assert pine_order.size == pytest.approx(0.6)

    assert broker.cancel_calls == [] and broker.cancel_with_outcome_calls == []
    assert engine._active_intents.get(intent.intent_key) == intent
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']

    engine._route_event(cancelled)

    assert intent.intent_key not in engine._order_mapping
    assert intent.intent_key not in engine._active_intents
    assert engine._entries_awaiting_fill_evidence == {}
    if oca_type == 'cancel':
        assert 'parent' not in engine._position.entry_orders
    else:
        assert pine_order.size == pytest.approx(0.6)


def __test_an_entry_held_for_its_evidence_stays_held_across_a_restart__(tmp_path):
    """A restart re-arms the hold instead of sending the entry again.

    The entry's order is terminal at the venue with an unknown executed
    quantity when the process stops. The restarted process re-arms the hold
    and the order mapping from the store: the script's re-issued entry adopts
    the mapping (no dispatch), and the execution reported afterwards routes to
    the entry and ends the hold, in memory and in the store.
    """
    from pynecore.core.broker.storage import ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        stored = ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)
        assert stored[intent.intent_key]['order_ids'] == ['xchg-parent']
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        broker2 = _MockBroker()
        engine2 = _mk_engine(broker2, store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        assert intent.intent_key in engine2._entries_awaiting_fill_evidence
        assert engine2._order_mapping.get(intent.intent_key) == ['xchg-parent']

        # ``_MockBroker`` has no ``execute_entry``: a fresh dispatch would raise.
        engine2._diff_and_dispatch([intent])
        assert engine2._active_intents.get(intent.intent_key) == intent
        assert engine2._order_mapping.get(intent.intent_key) == ['xchg-parent']
        assert broker2.cancel_calls == []

        # A re-delivered event without the quantity stays deferred.
        engine2._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        assert engine2._order_mapping.get(intent.intent_key) == ['xchg-parent']

        engine2._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                             fill_id='x-1'))
        assert engine2._position.size == pytest.approx(0.4)
        assert engine2._entries_awaiting_fill_evidence == {}
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert engine2.quarantined is False and not engine2.quarantined


def __test_a_hold_without_evidence_quarantines_once_and_the_venue_releases_it__(
        tmp_path):
    """A hold the stream never resolves ends in one quarantine, which the bot lifts itself.

    Past the fill-report grace without evidence the bot enters an
    ``ENTRY_BLOCK`` quarantine, once; the hold stays, so evidence arriving
    later still applies. A restart re-arms the expired hold and quarantines
    again. A resume of that quarantine keeps the hold: the venue may show
    what the order executed while the journal owns none of it. The venue's
    order history showing nothing executed releases it, the quarantine ends,
    and the restart after it neither holds the entry nor maps its order.
    """
    from pynecore.core.broker.models import QuarantineKind
    from pynecore.core.broker.storage import ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        hold = engine._entries_awaiting_fill_evidence[intent.intent_key]
        grace_ms = int(engine._fill_report_grace_s() * 1000)

        engine._expire_fill_evidence_holds(now_ms=hold.since_ms + grace_ms - 1)
        assert not engine.quarantined

        engine._expire_fill_evidence_holds(now_ms=hold.since_ms + grace_ms)
        assert engine.quarantined
        assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
        assert engine._quarantine_reason == 'entry_execution_evidence_missing'
        quarantine_id = engine.quarantine_id
        engine._expire_fill_evidence_holds(now_ms=hold.since_ms + 2 * grace_ms)
        assert engine.quarantine_id == quarantine_id
        assert intent.intent_key in engine._entries_awaiting_fill_evidence
        assert ctx.keyed_events_for_run_id(
            ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)[intent.intent_key]['expired'] is True
        ctx.close()

        # A plain restart re-arms the expired hold and quarantines again.
        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine2 = _mk_engine(_MockBroker(), store_ctx=ctx2)
        assert not engine2.quarantined
        assert engine2._order_mapping.get(intent.intent_key) == ['xchg-parent']
        engine2._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        assert engine2.quarantined
        assert engine2._quarantine_reason == 'entry_execution_evidence_missing'
        resumed_id = engine2.quarantine_id
        assert resumed_id is not None
        store.request_quarantine_resume(ctx2.run_id, resumed_id)
        ctx2.close()

        # A plain resume keeps the hold: the restart quarantines again.
        ctx3 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        broker3 = _HeldCloseBroker()
        broker3.executions = [OrderExecution(order=_venue_parent(OrderStatus.CANCELLED, 0.0))]
        engine3 = _mk_engine(broker3, store_ctx=ctx3)
        assert intent.intent_key in engine3._entries_awaiting_fill_evidence
        assert engine3._order_mapping.get(intent.intent_key) == ['xchg-parent']
        engine3._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        assert engine3.quarantined
        engine3._recover_held_executions(now_ms=int(time.time() * 1000))
        engine3._drain_events()
        assert engine3._entries_awaiting_fill_evidence == {}
        assert intent.intent_key not in engine3._order_mapping
        engine3._resolve_entry_block_causes(now_ms=int(time.time() * 1000))
        assert not engine3.quarantined
        engine3._flush_owed_store_writes()
        ctx3.close()

        ctx4 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine4 = _mk_engine(_HeldCloseBroker(), store_ctx=ctx4)
        assert ctx4.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert intent.intent_key not in engine4._order_mapping
        engine4._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        assert not engine4.quarantined


def __test_repeated_oca_reductions_of_a_held_entry_accumulate__():
    """Each OCA reduction of a held entry shrinks what the group already left.

    Two sibling fills (0.4, then 0.3) reduce a held one-unit entry. The held
    entry's venue intent keeps its sent quantity for the evidence, while its
    Pine order ends at 0.3, the size the next diff sends once the venue's zero
    retired the old order.
    """
    import dataclasses
    engine = _mk_engine(_MockBroker())
    seeded = _seed_parent_intent_and_leg(engine)
    intent = dataclasses.replace(seeded, oca_name='grp', oca_type='reduce')
    engine._active_intents[intent.intent_key] = intent
    pine_order = SimpleNamespace(size=1.0, sign=1.0)
    engine._position.entry_orders['parent'] = pine_order  # type: ignore[assignment]
    cancelled = _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)
    engine._route_event(_ct_unknown_execution(cancelled))
    sibling = EntryIntent(pine_id='sibling', symbol=SYMBOL, side='sell', qty=1.0,
                          order_type=OrderType.MARKET, oca_name='grp', oca_type='reduce')
    engine._active_intents[sibling.intent_key] = sibling

    for qty, fill_id in ((0.4, 's-1'), (0.3, 's-2')):
        engine._cascade_oca_reduce(dataclasses.replace(
            _ct_order_event('partial', filled_qty=qty, fill_qty=qty, fill_id=fill_id),
            pine_id='sibling'))

    assert pine_order.size == pytest.approx(0.3)
    assert engine._active_intents.get(intent.intent_key) == intent

    engine._cascade_oca_reduce(dataclasses.replace(
        _ct_order_event('partial', filled_qty=0.3, fill_qty=0.3, fill_id='s-3'),
        pine_id='sibling'))
    assert 'parent' not in engine._position.entry_orders


def __test_evidence_settling_a_restart_held_entry_retires_its_pending_protection__():
    """The venue's zero for a hold re-armed by a restart aborts the entry's pending legs.

    After a restart the hold and the order mapping are back, but the entry has
    no active intent until the script re-issues it. The proven zero that
    arrives first must still end the entry's pending partial-bracket leg
    (``parent_never_arrived``), so a later order under the same Pine id cannot
    arm it.
    """
    engine = _mk_engine(_MockBroker())
    intent = _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
    # The restart state: the hold and the mapping, no active intent.
    engine._active_intents.pop(intent.intent_key)
    assert intent.intent_key in engine._entries_awaiting_fill_evidence
    assert leg.leg_state == LEG_STATE_PENDING_ENTRY

    engine._route_event(_ct_order_event('cancelled', filled_qty=0.0, fill_qty=None))

    assert leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
    assert intent.intent_key not in engine._order_mapping
    assert engine._entries_awaiting_fill_evidence == {}
    assert intent.intent_key not in engine._fill_evidence_entry_keys


def __test_evidence_received_before_a_restart_settles_the_hold_after_it__(tmp_path):
    """The venue's quantity received but not applied before the process stopped still settles the hold.

    The plugin delivers the terminal event with the venue's zero; the engine
    stores it on receipt and queues it, and the process stops before the
    drain. The restarted engine re-arms the hold and queues the stored
    evidence again: its first drain retires the entry without the plugin
    delivering anything, and the store keeps neither the hold nor the
    evidence. The plugin delivering the same event once more afterwards
    changes nothing.
    """
    import dataclasses
    from pynecore.core.broker.models import CANCEL_REASON_VENUE_POSITION_CLEARED
    from pynecore.core.broker.storage import (
        ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND, ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND,
    )
    zero = dataclasses.replace(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None),
        cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(zero))
        engine.on_order_event(zero)
        assert set(ctx.keyed_events_for_run_id(
            ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND)) == {'xchg-parent'}
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine2 = _mk_engine(_MockBroker(), store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        assert intent.intent_key in engine2._entries_awaiting_fill_evidence

        engine2._drain_events()

        assert engine2._entries_awaiting_fill_evidence == {}
        assert intent.intent_key not in engine2._order_mapping
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}

        engine2.on_order_event(zero)
        engine2._drain_events()
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert intent.intent_key not in engine2._order_mapping
        assert engine2.quarantined is False and not engine2.quarantined


class _ProcessDeath(BaseException):
    """Stands for the process dying at the point a test patches it in."""


def __test_a_process_death_after_the_settling_evidence_replays_it_at_the_restart__(tmp_path):
    """The hold and its evidence stay stored until the terminal event's teardown ran.

    The venue's zero for a held entry is received (stored, queued) and the
    process dies while its teardown runs, right after the point where the
    hold used to be released. The store still holds the hold and the
    evidence, and the restarted engine's first drain completes the teardown
    and only then releases both.
    """
    zero = dataclasses.replace(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None),
        cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(zero))
        engine.on_order_event(zero)

        def _die(*_args, **_kwargs) -> None:
            raise _ProcessDeath()

        engine._abort_pending_partial_legs_for_dead_entry = _die  # type: ignore[method-assign]
        with pytest.raises(_ProcessDeath):
            engine._drain_events()
        assert set(ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)) == {
            intent.intent_key}
        assert set(ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND)) == {
            'xchg-parent'}
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine2 = _mk_engine(_MockBroker(), store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        assert engine2._order_mapping.get(intent.intent_key) == ['xchg-parent']

        engine2._drain_events()

        assert intent.intent_key not in engine2._order_mapping
        assert engine2._entries_awaiting_fill_evidence == {}
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert ctx2.fill_evidence_holds() == {}
        assert engine2.quarantined is False and not engine2.quarantined


def __test_a_plugin_resend_next_to_the_replayed_evidence_is_harmless__(tmp_path):
    """A plugin re-sending the owed terminal event after a restart changes nothing.

    The restarted engine queues the evidence it stored before the process
    stopped, and the plugin delivers the same event again before the first
    drain. The hold is read through the documented interface, the first copy
    settles it, the second finds no mapping and is only logged, and nothing
    is quarantined or halted.
    """
    zero = dataclasses.replace(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None),
        cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(zero))
        assert ctx.fill_evidence_holds() == {intent.intent_key: ('xchg-parent',)}
        engine.on_order_event(zero)
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine2 = _mk_engine(_MockBroker(), store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        assert ctx2.fill_evidence_holds() == {intent.intent_key: ('xchg-parent',)}
        engine2.on_order_event(zero)

        engine2._drain_events()

        assert intent.intent_key not in engine2._order_mapping
        assert intent.intent_key not in engine2._envelopes
        assert ctx2.fill_evidence_holds() == {}
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine2.quarantined is False and not engine2.quarantined


def __test_positive_evidence_for_a_restart_held_entry_waits_for_its_intent__():
    """The venue's partial execution of a restart-held entry is applied through its intent.

    After a restart the hold and the mapping are back but the script has not
    re-issued the entry. A venue cancel reporting 0.4 of 1.0 executed must not
    take the generic teardown, which would drop the mapping and let the script
    send the whole entry again: the event waits with the hold. Once the entry
    is active again, the next drain applies it, and the entry is consumed at
    the executed quantity.
    """
    engine = _mk_engine(_MockBroker())
    intent = _seed_parent_intent_and_leg(engine)
    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
    engine._active_intents.pop(intent.intent_key)
    partial = dataclasses.replace(
        _ct_order_event('cancelled', filled_qty=0.4, fill_qty=None),
        cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)

    engine.on_order_event(partial)
    engine._drain_events()

    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert intent.intent_key in engine._entries_awaiting_fill_evidence
    assert intent.intent_key in engine._envelopes

    engine._active_intents[intent.intent_key] = intent
    engine._drain_events()

    assert engine._entries_awaiting_fill_evidence == {}
    assert intent.intent_key not in engine._order_mapping
    consumed = engine._active_intents[intent.intent_key]
    assert isinstance(consumed, EntryIntent)
    assert consumed.qty == pytest.approx(0.4)
    assert engine.quarantined is False and not engine.quarantined


def __test_a_venue_proven_unexecuted_entry_retires_its_pending_protection__(tmp_path):
    """The venue's record of nothing executed tears the entry down like a proven zero.

    The restarted bot reads the held order from the venue, which shows it
    unexecuted: on the next drain its pending partial-bracket leg is aborted
    (``parent_never_arrived``), so a later order under the same Pine id
    cannot arm it, and the mapping, the envelope and the stored hold are gone.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        hold = engine._entries_awaiting_fill_evidence[intent.intent_key]
        engine._expire_fill_evidence_holds(
            now_ms=hold.since_ms + int(engine._fill_report_grace_s() * 1000))
        assert engine.quarantine_id is not None
        # The entry's pending partial-bracket leg, as the journal persisted it.
        ctx.upsert_order(
            'leg-1', symbol=SYMBOL, side='sell', qty=1.0, filled_qty=0.0,
            state=STATE_PARTIAL_BRACKET_LEG, intent_key='exit_tp\x00parent',
            from_entry=intent.intent_key, pine_entry_id='exit_tp',
            extras={
                EXTRAS_KEY_LEG_KIND: LEG_KIND_TP_PARTIAL,
                EXTRAS_KEY_LEG_STATE: LEG_STATE_PENDING_ENTRY,
                EXTRAS_KEY_PARENT_PINE_ENTRY_ID: intent.intent_key,
                EXTRAS_KEY_PARENT_ENTRY_DISPATCH_REF: 'parent-coid',
                EXTRAS_KEY_INTENT_PARTIAL_QTY: 1.0,
                EXTRAS_KEY_TRIGGER_OFFSET: 5.0,
            },
        )
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        broker2 = _HeldCloseBroker()
        broker2.executions = [OrderExecution(order=_venue_parent(OrderStatus.CANCELLED, 0.0))]
        engine2 = _mk_engine(broker2, store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        (leg,) = list(engine2._partial_bracket_engine.iter_legs())
        assert leg.leg_state == LEG_STATE_PENDING_ENTRY
        assert engine2._order_mapping.get(intent.intent_key) == ['xchg-parent']

        engine2._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        engine2._recover_held_executions(now_ms=int(time.time() * 1000))
        engine2._drain_events()
        engine2._flush_owed_store_writes()

        assert leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
        assert intent.intent_key not in engine2._order_mapping
        assert engine2._entries_awaiting_fill_evidence == {}
        assert ctx2.fill_evidence_holds() == {}
        engine2._resolve_entry_block_causes(now_ms=int(time.time() * 1000))
        assert not engine2.quarantined


def __test_an_arrival_without_its_hold_is_dropped_at_the_restart__(tmp_path):
    """Stored evidence of a hold that already ended is not replayed."""
    from pynecore.core.broker.storage import ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        ctx.replace_keyed_events(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND,
                                 {'xchg-gone': {'event_type': 'cancelled'}})
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine2 = _mk_engine(_MockBroker(), store_ctx=ctx2)
        assert engine2._event_queue.empty()
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}


@dataclass
class _QueueingCancelBroker(_MockBroker):
    """A plugin that journals an execution and delivers its event during the cancel.

    The first ``execute_cancel`` hands ``queued`` to the engine's event queue
    and then answers ``True`` (the venue order is gone, its executions are in
    the plugin's journal), so the cancel lands before the engine routed the
    execution.
    """
    engine: OrderSyncEngine | None = None
    queued: list = field(default_factory=list)

    async def execute_cancel(self, envelope: DispatchEnvelope) -> bool:
        assert self.engine is not None
        while self.queued:
            self.engine.on_order_event(self.queued.pop(0))
        return await super().execute_cancel(envelope)


def _queueing_engine(queued, *, capability=CapabilityLevel.SOFTWARE):
    broker = _QueueingCancelBroker(queued=list(queued))
    broker.capabilities = ExchangeCapabilities(partial_qty_bracket_exit=capability)
    engine = _mk_engine(broker)
    broker.engine = engine
    intent = _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    leg.parent_entry_dispatch_ref = sorted(engine._parent_dispatch_refs('parent'))[0]
    return broker, engine, intent, leg


def __test_a_landed_cancel_with_a_queued_fill_keeps_the_filled_part_protected__():
    """A cancel landing behind a queued fill tears nothing down before the fill is booked.

    The plugin books 0.4 of the entry and queues its event, then answers the
    strategy's cancel ``True``. The entry keeps its mapping, envelope and leg
    until the drain routes the fill: the fill is booked once and arms the leg,
    never ``parent_never_arrived``.
    """
    fill = _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1')
    broker, engine, intent, leg = _queueing_engine([fill])

    assert engine._dispatch_cancel(intent) is True

    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert intent.intent_key in engine._envelopes
    assert leg.leg_state == LEG_STATE_CANCEL_TENTATIVE

    engine._drain_events()

    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED
    assert engine._cancel_disposition_pending == {}
    # The unfilled remainder's cancel lands with nothing queued: its mapping goes.
    assert intent.intent_key not in engine._order_mapping
    engine._route_event(fill)
    engine._drain_events()
    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED
    assert engine.quarantined is False


def __test_a_landed_cancel_with_a_queued_partly_executed_terminal_keeps_the_legs__():
    """The same for a queued terminal event that reports a positive executed quantity."""
    cancelled = _ct_order_event('cancelled', filled_qty=0.4, fill_qty=None)
    broker, engine, intent, leg = _queueing_engine([cancelled])

    engine._dispatch_cancel(intent)

    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert leg.leg_state == LEG_STATE_CANCEL_TENTATIVE

    engine._drain_events()

    assert leg.leg_state != LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
    assert engine._cancel_disposition_pending == {}
    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))
    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED
    assert engine.quarantined is False


def __test_a_landed_cancel_with_nothing_queued_still_tears_the_entry_down__():
    """A cancel with no execution of the entry queued retires it at once, as before."""
    other = dataclasses.replace(
        _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-9'),
        order=dataclasses.replace(
            _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4).order, id='xchg-other'),
    )
    broker, engine, intent, leg = _queueing_engine([other])

    assert engine._dispatch_cancel(intent) is True

    assert intent.intent_key not in engine._order_mapping
    assert intent.intent_key not in engine._envelopes
    assert leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
    assert engine._forced_cancel_pending == {} and engine._cancel_disposition_pending == {}


def __test_a_landed_non_software_cancel_with_a_queued_fill_waits_for_the_fill__():
    """Outside the SOFTWARE bracket mode the cancel is parked until the fill is routed.

    The strict helper reports the cancel as not landed while the fill waits,
    the forced-cancel retry after the drain lands it once the fill is booked.
    """
    fill = _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1')
    broker, engine, intent, _leg = _queueing_engine(
        [fill], capability=CapabilityLevel.NATIVE)

    assert engine._dispatch_cancel(intent) is False

    assert intent.intent_key in engine._forced_cancel_pending
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']

    engine._drain_events()

    assert engine._position.size == pytest.approx(0.4)
    assert engine._forced_cancel_pending == {}
    assert intent.intent_key not in engine._order_mapping
    assert len(broker.cancel_calls) == 2
    assert engine.quarantined is False


def __test_a_confirmed_tentative_cancel_with_a_queued_fill_resolves_as_filled__():
    """A cancel-tentative retry confirming the cancel waits for a queued execution.

    The retry's ``CANCEL_CONFIRMED`` would abort the legs; the queued fill
    instead resolves the entry as filled when the drain routes it.
    """
    broker, engine, intent, leg = _queueing_engine([])
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )
    engine.on_order_event(
        _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))
    broker.cancel_outcomes = [CancelDispositionOutcome.CANCEL_CONFIRMED]

    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)

    assert intent.intent_key in engine._cancel_disposition_pending
    assert engine._cancel_disposition_pending[intent.intent_key].retry_count == 0
    assert leg.leg_state == LEG_STATE_CANCEL_TENTATIVE

    engine._drain_events()

    assert engine._cancel_disposition_pending == {}
    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED


def __test_a_landed_residual_cancel_with_a_queued_fill_routes_that_fill__():
    """A queued execution of a remainder whose residual cancel landed is still booked.

    A ``partial`` event resolves the tentative parent as filled and cancels
    the unfilled remainder; the plugin queues a further 0.2 execution of it
    and answers ``True``. That execution is booked to the entry and the dead
    remainder's mapping goes.
    """
    more = dataclasses.replace(
        _ct_order_event('partial', filled_qty=0.6, fill_qty=0.2, fill_id='x-2'),
    )
    broker, engine, intent, leg = _queueing_engine([more])
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )
    engine.on_order_event(
        _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))

    engine._drain_events()

    assert len(broker.cancel_calls) == 1
    assert engine._position.size == pytest.approx(0.6)
    assert intent.intent_key not in engine._order_mapping
    assert engine.quarantined is False


def __test_a_storage_failure_while_evidence_settles_a_hold_retries_it_in_process__(tmp_path):
    """The terminal event that settles a hold is routed again after a storage failure.

    The venue's zero for a held entry is delivered once. Its teardown fails
    once with a storage error: the hold stands again and the event stays for
    the next drain, which retires the entry and releases the stored hold and
    evidence without a restart and without the plugin delivering it again.
    """
    zero = dataclasses.replace(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None),
        cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(zero))
        engine.on_order_event(zero)
        real_abort = engine._abort_pending_partial_legs_for_dead_entry
        failed: list[str] = []

        def abort_once(*args, **kwargs):
            if not failed:
                failed.append(args[0])
                raise sqlite3.OperationalError("disk I/O error")
            return real_abort(*args, **kwargs)

        engine._abort_pending_partial_legs_for_dead_entry = abort_once  # type: ignore[method-assign]
        with pytest.raises(sqlite3.OperationalError):
            engine._drain_events()
        assert failed == [intent.intent_key]
        assert intent.intent_key in engine._entries_awaiting_fill_evidence

        engine._drain_events()

        assert engine._entries_awaiting_fill_evidence == {}
        assert intent.intent_key not in engine._order_mapping
        assert intent.intent_key not in engine._envelopes
        engine._flush_owed_store_writes()
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine.quarantined is False and not engine.quarantined


def __test_a_second_restart_before_the_execution_is_booked_keeps_the_hold__(tmp_path):
    """Applied positive evidence keeps the stored hold until its execution is booked.

    A restart-held entry gets the venue's cancel reporting 0.4 of 1.0
    executed; the re-issued entry is consumed at 0.4, but the 0.4 fill has not
    arrived yet. The store keeps the hold and the evidence, so a second
    restart in that window re-arms the hold and maps the order again instead
    of letting the script send a fresh entry. The fill arriving afterwards is
    booked once and only then releases both.
    """
    partial = dataclasses.replace(
        _ct_order_event('cancelled', filled_qty=0.4, fill_qty=None),
        cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)
    fill = _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1')
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine2 = _mk_engine(_MockBroker(), store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        engine2.on_order_event(partial)
        engine2._drain_events()
        engine2._active_intents[intent.intent_key] = intent
        engine2._drain_events()
        engine2._flush_owed_store_writes()
        assert engine2._entries_awaiting_fill_evidence == {}
        assert engine2._active_intents[intent.intent_key].qty == pytest.approx(0.4)
        assert set(ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)) == {
            intent.intent_key}
        assert set(ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND)) == {
            'xchg-parent'}
        ctx2.close()

        ctx3 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine3 = _mk_engine(_MockBroker(), store_ctx=ctx3)
        engine3._current_bar_ts_ms = BAR_TS
        assert intent.intent_key in engine3._entries_awaiting_fill_evidence
        assert engine3._order_mapping.get(intent.intent_key) == ['xchg-parent']
        engine3._active_intents[intent.intent_key] = intent
        engine3._drain_events()
        assert engine3._active_intents[intent.intent_key].qty == pytest.approx(0.4)
        engine3._flush_owed_store_writes()
        assert set(ctx3.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)) == {
            intent.intent_key}

        engine3.on_order_event(fill)
        engine3._drain_events()
        engine3._flush_owed_store_writes()

        assert engine3._position.size == pytest.approx(0.4)
        assert ctx3.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx3.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine3._fill_evidence_awaiting_execution == {}
        assert engine3.quarantined is False and not engine3.quarantined


def _hold_fsm_evidence(evidence: str) -> list:
    """The events that bring the held entry's execution evidence, in delivery order."""
    fill = _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1')
    if evidence == 'zero':
        return [dataclasses.replace(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None),
            cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)]
    if evidence == 'fill':
        return [fill]
    if evidence == 'fill_then_positive':
        # A first 0.2 slice queued ahead of the cancel reporting 0.4 executed,
        # then the second slice.
        return [_ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1'),
                _hold_positive_terminal(),
                _ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-2')]
    return [dataclasses.replace(
        _ct_order_event('cancelled', filled_qty=0.4, fill_qty=None),
        cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED), fill]


def _hold_fsm_restart(store, intent):
    """A restarted engine of the run whose script issued ``intent`` again."""
    ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
    engine = _mk_engine(_MockBroker(), store_ctx=ctx)
    engine._current_bar_ts_ms = BAR_TS
    assert intent.intent_key in engine._entries_awaiting_fill_evidence
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    engine._active_intents[intent.intent_key] = intent
    return engine, ctx


@pytest.mark.parametrize('crash', ['none', 'error_before', 'error_after', 'death_before_release'])
@pytest.mark.parametrize('evidence', ['zero', 'fill', 'positive', 'fill_then_positive'])
@pytest.mark.parametrize('state', ['held', 'restarted'])
def __test_the_fill_evidence_hold_reaches_its_outcome_from_every_state_and_crash_point__(
        tmp_path, state, evidence, crash):
    """The fill-evidence hold state machine, table-driven (state x evidence x crash point).

    An entry is held (in this process, or re-armed by a restart with the entry
    issued again). Its evidence arrives: the venue's zero, a 0.4 fill, or a
    cancel reporting 0.4 executed followed by the 0.4 fill, or a first 0.2
    slice queued ahead of that cancel and the second slice after it. The routing of the
    first evidence event raises a storage error once before or after its
    work, or the process dies after the last one before the hold's release
    lands. Whatever the crash, the hold reaches its outcome without a
    quarantine or halt: no hold in memory or store, the 0.4 booked once, the
    unexecuted entry unmapped, and a plugin re-sending the evidence afterwards
    changes nothing.
    """
    events = _hold_fsm_evidence(evidence)
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        assert intent.intent_key in engine._entries_awaiting_fill_evidence
        if state == 'restarted':
            ctx.close()
            engine, ctx = _hold_fsm_restart(store, intent)

        if crash in ('error_before', 'error_after'):
            real_route = engine._route_order_event
            raised: list[bool] = []

            def route_once(event):
                if not raised and crash == 'error_before':
                    raised.append(True)
                    raise sqlite3.OperationalError("disk I/O error")
                real_route(event)
                if not raised:
                    raised.append(True)
                    raise sqlite3.OperationalError("disk I/O error")

            engine._route_order_event = route_once  # type: ignore[method-assign]
            engine.on_order_event(events[0])
            with pytest.raises(sqlite3.OperationalError):
                engine._drain_events()
            for event in events[1:]:
                engine.on_order_event(event)
            engine._drain_events()
        elif crash == 'death_before_release':
            def no_release(_key, _hold) -> None:
                return None

            for event in events[:-1]:
                engine.on_order_event(event)
            engine._drain_events()
            engine._owe_fill_evidence_release = no_release  # type: ignore[method-assign]
            engine.on_order_event(events[-1])
            engine._drain_events()
            engine._flush_owed_store_writes()
            assert set(ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)) == {
                intent.intent_key}
            ctx.close()
            engine, ctx = _hold_fsm_restart(store, intent)
            if evidence != 'zero':
                # The startup takes in the fills the journal shows.
                engine._position.seed_fill_cursors({'xchg-parent': 0.4})
            engine._drain_events()
        else:
            for event in events:
                engine.on_order_event(event)
            engine._drain_events()

        engine._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        engine._flush_owed_store_writes()

        assert engine._entries_awaiting_fill_evidence == {}
        assert engine._settled_fill_evidence == {}
        assert engine._fill_evidence_awaiting_execution == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        size = engine._position.size
        if evidence == 'zero':
            assert intent.intent_key not in engine._order_mapping
            assert size == 0.0
        elif crash != 'death_before_release':
            assert size == pytest.approx(0.4)
        assert engine.quarantined is False and not engine.quarantined

        for event in events:
            engine.on_order_event(event)
        engine._drain_events()
        engine._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        engine._flush_owed_store_writes()

        assert engine._entries_awaiting_fill_evidence == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        if evidence == 'zero' or crash != 'death_before_release':
            # A restarted engine owns a pre-restart fill through the startup
            # adoption, which this test does not run.
            assert engine._position.size == pytest.approx(size)
        assert engine.quarantined is False and not engine.quarantined


def __test_an_out_of_order_slice_does_not_release_the_awaited_execution__(tmp_path):
    """The reported execution is released only once the book took all of it in.

    A held entry's venue cancel reports 0.4 executed. Its second 0.2 slice
    arrives first, carrying the cumulative 0.4: the book holds 0.2, so the
    stored hold and evidence stay. The first slice then completes the 0.4 and
    releases both.
    """
    second = _ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-2')
    first = _ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1')
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        engine.on_order_event(_hold_positive_terminal())
        engine.on_order_event(second)
        engine._drain_events()
        engine._flush_owed_store_writes()

        assert engine._position.size == pytest.approx(0.2)
        assert set(ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)) == {
            intent.intent_key}
        assert 'xchg-parent' in engine._fill_evidence_awaiting_execution

        engine.on_order_event(first)
        engine._drain_events()
        engine._flush_owed_store_writes()

        assert engine._position.size == pytest.approx(0.4)
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine._fill_evidence_awaiting_execution == {}


@pytest.mark.parametrize('when', ['after_terminal', 'row_not_rewritten', 'parked'])
def __test_a_restart_between_slices_keeps_the_hold_until_the_reported_execution_is_booked__(
        tmp_path, when):
    """A restart after the first slice of a reported execution keeps the hold.

    The held entry's venue cancel reports 0.4 executed and a first 0.2 slice is
    booked, either after the cancel was applied through the entry
    (``after_terminal``; ``row_not_rewritten``: the process died before the
    hold row took the 0.4, which the stored evidence still names) or while the
    cancel waits for the entry after an earlier restart (``parked``). The
    restarted engine's hold knows the 0.4:
    neither the 0.2 its startup takes in nor its reconcile releases it, only
    the second slice does.
    """
    first = _ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1')
    second = _ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-2')
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        if when == 'parked':
            ctx.close()
            ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
            engine = _mk_engine(_MockBroker(), store_ctx=ctx)
            engine._current_bar_ts_ms = BAR_TS
        elif when == 'row_not_rewritten':
            def keep_row(_key, _hold) -> None:
                return None

            engine._persist_fill_evidence_hold = keep_row  # type: ignore[method-assign]
        engine.on_order_event(_hold_positive_terminal())
        engine.on_order_event(first)
        engine._drain_events()
        engine._flush_owed_store_writes()
        assert engine._position.size == pytest.approx(0.2)
        assert set(ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)) == {
            intent.intent_key}
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine2 = _mk_engine(_MockBroker(), store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        # The startup takes in the fills the journal shows.
        engine2._position.seed_fill_cursors({'xchg-parent': 0.2})
        # A reconcile before and after the first drain.
        engine2._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        engine2._drain_events()
        engine2._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        engine2._flush_owed_store_writes()

        assert set(ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)) == {
            intent.intent_key}
        assert engine2._order_mapping.get(intent.intent_key) == ['xchg-parent']

        engine2._active_intents[intent.intent_key] = intent
        engine2._drain_events()
        engine2.on_order_event(second)
        engine2._drain_events()
        engine2._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        engine2._flush_owed_store_writes()

        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine2._entries_awaiting_fill_evidence == {}
        assert engine2._fill_evidence_awaiting_execution == {}
        assert engine2.quarantined is False and not engine2.quarantined


def __test_a_landed_cancel_with_a_queued_unknown_execution_terminal_keeps_the_legs__():
    """A cancel landing behind a queued terminal event without the venue's quantity.

    The plugin queues the entry's cancellation that does not say how much
    executed, then answers the cancel ``True``. Nothing is torn down before the
    drain routes that event, which holds the entry; the 0.4 fill reported
    afterwards arms the leg.
    """
    unknown = _ct_unknown_execution(_ct_order_event('cancelled', filled_qty=0.0, fill_qty=None))
    broker, engine, intent, leg = _queueing_engine([unknown])

    engine._dispatch_cancel(intent)

    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert leg.leg_state == LEG_STATE_CANCEL_TENTATIVE

    engine._drain_events()

    assert intent.intent_key in engine._entries_awaiting_fill_evidence
    assert leg.leg_state != LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))
    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED
    assert engine.quarantined is False


@pytest.mark.parametrize('terminal', ['cancelled', 'rejected'])
def __test_a_reported_execution_not_yet_booked_blocks_a_new_cycle_of_the_entry__(terminal):
    """An entry whose terminal event reported 0.4 executed is not sent again before the 0.4 is booked.

    The held entry's venue cancel (or reject) reports 0.4 executed: the entry
    is consumed at 0.4, not retired, so the diff does not re-place it, and
    while that fill is not booked the entry counts as awaiting it (the gate
    of a fresh same-parameter cycle). Once the fill is booked it no longer
    does.
    """
    engine = _mk_engine(_MockBroker())
    intent = _seed_parent_intent_and_leg(engine, with_leg=False)
    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
    engine.on_order_event(_hold_positive_terminal(terminal))
    engine._drain_events()

    consumed = engine._active_intents.get(intent.intent_key)
    assert isinstance(consumed, EntryIntent)
    assert consumed.qty == pytest.approx(0.4)
    assert intent.intent_key in engine._truncated_entries
    assert engine._entry_execution_awaiting_booking(intent.intent_key)

    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))

    assert engine._position.size == pytest.approx(0.4)
    assert not engine._entry_execution_awaiting_booking(intent.intent_key)
    assert engine.quarantined is False


def __test_a_fill_queued_ahead_of_the_reported_execution_keeps_the_restart_barrier__(tmp_path):
    """A first slice settling the hold ahead of the terminal event that reports 0.4 executed.

    Both events are queued before the drain: the 0.2 slice settles the hold
    first, the cancel reporting 0.4 comes after it. The hold waits for the 0.4
    (``HELD`` + received evidence -> ``SETTLING`` -> ``AWAITING_EXECUTION``), so
    a restart before the second slice re-arms it with its mapping; only the
    second slice releases it.
    """
    first = _ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1')
    second = _ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-2')
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        engine.on_order_event(first)
        engine.on_order_event(_hold_positive_terminal())
        engine._drain_events()
        engine._flush_owed_store_writes()

        assert engine._position.size == pytest.approx(0.2)
        assert 'xchg-parent' in engine._fill_evidence_awaiting_execution
        assert set(ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)) == {
            intent.intent_key}
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine2 = _mk_engine(_MockBroker(), store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        engine2._position.seed_fill_cursors({'xchg-parent': 0.2})
        engine2._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        assert intent.intent_key in engine2._entries_awaiting_fill_evidence
        assert engine2._order_mapping.get(intent.intent_key) == ['xchg-parent']

        engine2._active_intents[intent.intent_key] = intent
        engine2._drain_events()
        engine2.on_order_event(second)
        engine2._drain_events()
        engine2._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        engine2._flush_owed_store_writes()

        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine2._fill_evidence_awaiting_execution == {}
        assert engine2.quarantined is False and not engine2.quarantined


@pytest.mark.parametrize('evidence', ['zero', 'fill'])
def __test_a_native_strategy_cancel_with_a_queued_unknown_execution_holds_the_entry__(evidence):
    """The strategy drops an entry; its cancel lands behind a cancellation of unknown execution.

    NATIVE mode parks the landed cancel as a forced cancel (an execution may
    still be queued). The queued cancellation that does not say how much
    executed holds the entry (``HELD``, entered through the forced-cancel
    park), its mapping stays and the bot is not quarantined for its own
    cancel. The venue's zero then retires the entry through the forced-cancel
    retry; a 0.4 fill instead is booked first.
    """
    unknown = _ct_unknown_execution(_ct_order_event('cancelled', filled_qty=0.0, fill_qty=None))
    broker, engine, intent, _leg = _queueing_engine(
        [unknown], capability=CapabilityLevel.NATIVE)

    engine._diff_and_dispatch([])

    assert intent.intent_key in engine._forced_cancel_pending
    engine._drain_events()

    assert intent.intent_key in engine._entries_awaiting_fill_evidence
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert not engine.quarantined and engine.quarantined is False

    if evidence == 'zero':
        engine.on_order_event(_ct_order_event('cancelled', filled_qty=0.0, fill_qty=None))
    else:
        engine.on_order_event(
            _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))
    engine._drain_events()

    assert engine._entries_awaiting_fill_evidence == {}
    assert engine._forced_cancel_pending == {}
    assert intent.intent_key not in engine._order_mapping
    assert engine._position.size == pytest.approx(0.0 if evidence == 'zero' else 0.4)
    assert not engine.quarantined and engine.quarantined is False


@pytest.mark.parametrize('diff', ['changed', 'removed_then_readded'])
def __test_an_entry_awaiting_its_reported_execution_sends_nothing_on_its_key__(diff):
    """No diff path sends an entry while a terminal event's reported execution is unbooked.

    The held entry's venue reject reports 0.4 of 1.0 executed and the entry is
    consumed at 0.4. Before the 0.4 fill is booked, re-issuing it at another
    quantity, or dropping it and issuing it again, sends nothing and keeps
    the consumed entry; once the fill is booked the changed entry goes out.
    """
    engine = _mk_engine(_MockBroker())
    intent = _seed_parent_intent_and_leg(engine, with_leg=False)
    sent: list = []

    def record_new(new_intent) -> None:
        sent.append(('new', new_intent))

    def record_modify(*args, **kwargs) -> None:
        sent.append(('modify', args))

    engine._dispatch_new = record_new  # type: ignore[method-assign]
    engine._dispatch_modify = record_modify  # type: ignore[method-assign]
    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
    engine.on_order_event(_hold_positive_terminal('rejected'))
    engine._drain_events()
    assert engine._entry_execution_awaiting_booking(intent.intent_key)

    changed = dataclasses.replace(intent, qty=1.1)
    if diff == 'changed':
        engine._diff_and_dispatch([changed])
    else:
        engine._diff_and_dispatch([])
        engine._diff_and_dispatch([intent])

    assert sent == []
    consumed = engine._active_intents.get(intent.intent_key)
    assert isinstance(consumed, EntryIntent) and consumed.qty == pytest.approx(0.4)

    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))
    assert not engine._entry_execution_awaiting_booking(intent.intent_key)
    engine._diff_and_dispatch([changed])

    assert sent and sent[0][0] == 'new'
    assert engine.quarantined is False
