"""
Entries awaiting a reported execution

A terminal or fill slice reports more executed quantity than is booked:
the entry keeps its dispatch barrier and protection until the awaited
execution is booked, across reversals, sibling slices and restarts.
"""
import dataclasses
import time

import pytest

from pynecore.core.broker.models import EntryIntent, OrderExecution, OrderStatus, OrderType
from pynecore.core.broker.native_failsafe_manager import FailsafeHealth
from pynecore.core.broker.storage import (
    ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND,
    ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND,
    BrokerStore,
)
from pynecore.core.broker.store_helpers import (
    LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED,
    LEG_STATE_PENDING_ENTRY,
)
from pynecore.core.broker.sync_engine import _CancelTentativeMeta

from .._cancel_tentative_harness import (
    BAR_TS,
    _ct_order_event,
    _ct_unknown_execution,
    _HeldCloseBroker,
    _hold_positive_terminal,
    _matrix_sibling_event,
    _MATRIX_SIBLING_ORDER,
    _mk_engine,
    _MockBroker,
    _reversal_fill,
    _ReversalBroker,
    _run_identity,
    _seed_parent_intent_and_leg,
    SYMBOL,
)


def __test_a_held_tentative_entry_waits_for_its_hold_expiry_instead_of_halting__():
    """A SOFTWARE entry both held and cancel-tentative never halts on inconclusive probes.

    The strategy's cancel timed out and the venue's cancellation came without
    the executed quantity. Every cancel-retry probe past the stale grace
    answers ``UNKNOWN``: the bot is not halted, the hold stands, and its own
    expiry quarantines it (exits keep working) instead.
    """
    engine = _mk_engine(_MockBroker())
    _seed_parent_intent_and_leg(engine)
    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
    engine._cancel_disposition_pending['parent'] = _CancelTentativeMeta(
        since_ts_ms=int(time.time() * 1000) - 3_600_000, reason='broker_timeout',
        retry_count=1)
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        'parent', reason='broker_timeout', now_ms=BAR_TS)

    for step in range(3):
        engine._drive_cancel_tentative(now_ms=int(time.time() * 1000) + 120_000 + step)

    assert engine.quarantined is False
    assert 'parent' in engine._entries_awaiting_fill_evidence
    engine._expire_fill_evidence_holds(now_ms=int(time.time() * 1000) + 10 ** 9)
    assert engine.quarantined


def __test_a_fill_slice_showing_more_executed_keeps_the_dispatch_barrier__():
    """A 0.2 slice of a held order that shows 0.4 executed is a lower bound, not the total.

    Nothing reported the venue's executed quantity for the held entry. The
    first slice books 0.2 while the order shows 0.4 executed: the entry waits
    in ``AWAITING_EXECUTION``, so a changed entry sends nothing until the
    second slice is booked.
    """
    engine = _mk_engine(_MockBroker())
    intent = _seed_parent_intent_and_leg(engine, with_leg=False)
    sent: list = []

    def record_new(new_intent) -> None:
        sent.append(new_intent)

    engine._dispatch_new = record_new  # type: ignore[method-assign]
    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
    engine.on_order_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-1'))
    engine._drain_events()

    assert engine._entry_execution_awaiting_booking(intent.intent_key)
    changed = dataclasses.replace(intent, qty=1.1)
    engine._diff_and_dispatch([changed])
    assert sent == []

    engine.on_order_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-2'))
    engine._drain_events()
    assert not engine._entry_execution_unresolved(intent.intent_key)
    assert engine._position.size == pytest.approx(0.4)
    engine._diff_and_dispatch([changed])
    assert sent and sent[0] == changed


def __test_an_awaited_execution_that_never_arrives_expires_into_the_quarantine__():
    """``AWAITING_EXECUTION`` past the fill-report grace quarantines the bot.

    The held entry's venue cancel reports 0.4 executed and its fill never
    arrives: the expiry quarantines the bot (it is not left blocked silently),
    and the hold stays until the fill is booked.
    """
    engine = _mk_engine(_MockBroker())
    intent = _seed_parent_intent_and_leg(engine, with_leg=False)
    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
    engine.on_order_event(_hold_positive_terminal())
    engine._drain_events()
    assert engine._entry_execution_awaiting_booking(intent.intent_key)

    engine._expire_fill_evidence_holds(now_ms=int(time.time() * 1000) + 10 ** 9)

    assert engine.quarantined
    assert engine._entry_execution_awaiting_booking(intent.intent_key)
    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))
    assert not engine._entry_execution_unresolved(intent.intent_key)


def __test_booked_parked_evidence_releases_the_hold_without_a_reissue__(tmp_path):
    """A parked positive event whose execution the book holds ends the hold.

    After a restart the held entry's venue cancel reporting 0.4 executed waits
    for the script's re-issue, which never comes; the 0.4 fill is booked. The
    hold ends with no quarantine, no parked event and no mapping of the ended
    order left, so a later re-issue cannot adopt it as a working order.
    """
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
        engine2.on_order_event(_hold_positive_terminal())
        engine2._drain_events()
        assert intent.intent_key in engine2._positive_evidence_awaiting_intent

        engine2.on_order_event(
            _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))
        engine2._drain_events()
        engine2._expire_fill_evidence_holds(now_ms=int(time.time() * 1000) + 10 ** 9)
        engine2._flush_owed_store_writes()

        assert engine2._position.size == pytest.approx(0.4)
        assert not engine2._entry_execution_unresolved(intent.intent_key)
        assert intent.intent_key not in engine2._order_mapping
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert not engine2.quarantined and engine2.quarantined is False


def __test_a_later_fill_showing_more_executed_raises_the_awaited_execution__(tmp_path):
    """Each fill's cumulative executed quantity raises what the hold waits for.

    The held entry's first 0.2 slice shows 0.4 executed, its second 0.2
    slice shows 0.6: the book holds 0.4, so the hold still waits (in memory
    and in the stored hold) and a changed entry sends nothing until the
    third slice is booked.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        sent: list = []

        def record_new(new_intent) -> None:
            sent.append(new_intent)

        engine._dispatch_new = record_new  # type: ignore[method-assign]
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        engine.on_order_event(
            _ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-1'))
        engine.on_order_event(
            _ct_order_event('partial', filled_qty=0.6, fill_qty=0.2, fill_id='x-2'))
        engine._drain_events()
        engine._flush_owed_store_writes()

        assert engine._entry_execution_awaiting_booking(intent.intent_key)
        stored = ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)
        assert stored[intent.intent_key]['awaiting_execution'] == ['xchg-parent', 0.6]
        changed = dataclasses.replace(intent, qty=1.1)
        engine._diff_and_dispatch([changed])
        assert sent == []

        engine.on_order_event(
            _ct_order_event('partial', filled_qty=0.6, fill_qty=0.2, fill_id='x-3'))
        engine._drain_events()
        engine._flush_owed_store_writes()
        assert not engine._entry_execution_unresolved(intent.intent_key)
        assert engine._position.size == pytest.approx(0.6)
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        engine._diff_and_dispatch([changed])
        assert sent and sent[0] == changed


def __test_a_venue_record_contradicting_a_reported_execution_releases_nothing__(tmp_path):
    """A record of no such order cannot undo an execution the venue already reported.

    A 0.2 slice of the held entry shows 0.4 executed and the rest never
    arrives: the hold expires into the quarantine. After a resume and a
    restart the venue answers that it holds no such order: nothing is
    released (no synthetic zero is queued, the mapping stays), the hold
    re-quarantines and ends once the missing 0.2 is booked.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        key = intent.intent_key
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        engine.on_order_event(
            _ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-1'))
        engine._drain_events()
        engine._expire_fill_evidence_holds(now_ms=int(time.time() * 1000) + 10 ** 9)
        engine._flush_owed_store_writes()
        quarantine_id = engine.quarantine_id
        assert quarantine_id is not None
        store.request_quarantine_resume(ctx.run_id, quarantine_id)
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        broker2 = _HeldCloseBroker()
        broker2.executions = [OrderExecution(order=None)]
        engine2 = _mk_engine(broker2, store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        engine2._position.seed_fill_cursors({'xchg-parent': 0.2})
        engine2._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        engine2._recover_held_executions(now_ms=int(time.time() * 1000))
        assert broker2.execution_reads == [('xchg-parent', None)]
        assert engine2._event_queue.empty()
        engine2._drain_events()
        assert engine2._order_mapping.get(key) == ['xchg-parent']
        assert engine2._entry_execution_unresolved(key)
        engine2._expire_fill_evidence_holds(now_ms=int(time.time() * 1000))
        assert engine2.quarantined

        engine2.on_order_event(
            _ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-2'))
        engine2._drain_events()
        engine2._flush_owed_store_writes()
        assert engine2._position.fill_cursor(['xchg-parent']) == pytest.approx(0.4)
        assert not engine2._entry_execution_unresolved(key)
        assert ctx2.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}


@pytest.mark.parametrize('executed', [0.0, 0.4])
def __test_a_rejected_terminal_resolves_a_cancel_tentative_parent__(executed):
    """A venue ``rejected`` ends a tentative parent's order just as ``cancelled`` does.

    The strategy's cancel of the entry timed out (cancel-tentative). The
    venue then reports the order rejected with its executed quantity
    (nothing, or 0.4): the tentative cancel is resolved (confirmed, or as
    filled with the legs kept for the execution), so the cancel-retry probe
    past the stale grace no longer halts the bot over an order that ended.
    It is the terminal the venue's own record of a held order proves.
    """
    engine = _mk_engine(_MockBroker())
    intent = _seed_parent_intent_and_leg(engine)
    (leg,) = list(engine._partial_bracket_engine.iter_legs())
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=int(time.time() * 1000) - 3_600_000, reason='broker_timeout',
        retry_count=1)
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS)
    event = _ct_order_event('cancelled', filled_qty=executed, fill_qty=None)
    event = dataclasses.replace(
        event, event_type='rejected',
        order=dataclasses.replace(event.order, status=OrderStatus.REJECTED))

    engine._route_event(event)
    engine._drive_cancel_tentative(now_ms=int(time.time() * 1000) + 120_000)

    assert intent.intent_key not in engine._cancel_disposition_pending
    assert engine.quarantined is False
    if executed > 0.0:
        assert leg.leg_state == LEG_STATE_PENDING_ENTRY
    else:
        assert leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED


@pytest.mark.parametrize('reverse_id', ['parent', 'short'])
def __test_a_reversal_over_an_entry_awaiting_its_execution__(reverse_id):
    """A stop-and-reverse while the reversed entry's execution is still being booked.

    The held entry's 0.2 slice shows 0.4 executed (``AWAITING_EXECUTION``,
    the book long 0.2). The strategy reverses with a MARKET sell entry: under
    the same id it is a change of the held key and nothing is sent on that
    key; under another id the reversal waits (nothing is closed, cancelled or
    sent while the book holds only part of the execution). Once the missing
    0.2 is booked the order's 0.4 is booked exactly once, the reversal closes
    the whole 0.4 and opens the 1.0 short: the TradingView result.
    """
    from pynecore.core.broker.models import LegType
    broker = _ReversalBroker()
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine, with_leg=False)
    key = intent.intent_key
    cancels: list = []
    real_cancel = broker.execute_cancel

    async def execute_cancel(envelope):
        cancels.append(envelope.intent)
        return await real_cancel(envelope)

    broker.execute_cancel = execute_cancel  # type: ignore[method-assign]
    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-1'))
    assert engine._entry_execution_awaiting_booking(key)
    assert engine._position.size == pytest.approx(0.2)

    reverse = EntryIntent(pine_id=reverse_id, symbol=SYMBOL, side='sell', qty=1.0,
                          order_type=OrderType.MARKET)
    intents = [reverse] if reverse_id == key else [intent, reverse]
    engine._diff_and_dispatch(intents)
    engine._diff_and_dispatch(intents)
    assert broker.placed == []
    assert cancels == []

    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-2'))
    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-2'))
    assert not engine._entry_execution_unresolved(key)
    assert engine._position.fill_cursor(['xchg-parent']) == pytest.approx(0.4)
    assert engine._position.size == pytest.approx(0.4)

    def on_held_key(placed) -> bool:
        return getattr(placed, 'intent_key', None) == key

    if reverse_id == key:
        assert broker.placed == []
    else:
        engine._diff_and_dispatch(intents)
        (kind, close), = broker.placed
        assert kind == 'close' and close.synthetic_kind == 'reversal_close'
        assert close.qty == pytest.approx(0.4)
        engine._route_event(_reversal_fill('xchg-close', close.pine_id, 'sell', 0.4, 'c-1',
                                           leg_type=LegType.CLOSE))
        assert engine._position.size == pytest.approx(0.0)
        engine._diff_and_dispatch(intents)
        assert [kind for kind, _placed in broker.placed] == ['close', 'entry']
        assert broker.placed[1][1].pine_id == reverse_id
        assert broker.placed[1][1].qty == pytest.approx(1.0)
        engine._route_event(_reversal_fill('xchg-short', reverse_id, 'sell', 1.0, 's-1'))
    assert not any(on_held_key(placed) for _kind, placed in broker.placed)
    assert not any(on_held_key(cancelled) for cancelled in cancels)
    # The venue: 0.4 long, the reduce-only close of 0.4, the 1.0 short.
    expected = 0.4 if reverse_id == key else -1.0
    assert engine._position.size == pytest.approx(expected)
    assert engine.quarantined is False


@pytest.mark.parametrize('terminal', ['cancelled', 'rejected'])
def __test_a_tentative_parent_terminal_ahead_of_its_fill_keeps_the_dispatch_barrier__(
        tmp_path, terminal):
    """A tentative parent's terminal event reports an execution its fill has not delivered yet.

    The strategy's cancel of the 1.0 entry timed out (cancel-tentative, no
    hold). The venue then ends the order reporting 0.4 executed, ahead of the
    fill. The entry waits in ``AWAITING_EXECUTION`` with the reported
    quantity in its stored hold, so neither the kept nor a changed entry is
    sent before that fill is booked; once it is, the hold ends.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        sent: list = []

        def record_new(new_intent) -> None:
            sent.append(new_intent)

        engine._dispatch_new = record_new  # type: ignore[method-assign]
        engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
            since_ts_ms=BAR_TS, reason='broker_timeout')
        engine._partial_bracket_engine.mark_legs_cancel_tentative(
            intent.intent_key, reason='broker_timeout', now_ms=BAR_TS)

        engine._route_event(_hold_positive_terminal(terminal))
        engine._flush_owed_store_writes()

        assert intent.intent_key not in engine._cancel_disposition_pending
        assert engine._entry_execution_awaiting_booking(intent.intent_key)
        stored = ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)
        assert stored[intent.intent_key]['awaiting_execution'] == ['xchg-parent', 0.4]
        engine._diff_and_dispatch([intent])
        engine._diff_and_dispatch([dataclasses.replace(intent, qty=1.1)])
        assert sent == []

        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                            fill_id='x-1'))
        engine._flush_owed_store_writes()

        assert engine._position.size == pytest.approx(0.4)
        assert not engine._entry_execution_unresolved(intent.intent_key)
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert engine.quarantined is False and not engine.quarantined
        ctx.close()


@pytest.mark.parametrize('tentative', [True, False])
@pytest.mark.parametrize('terminal', ['cancelled', 'rejected'])
def __test_the_reported_execution_hold_is_stored_before_the_terminal_handling__(
        tmp_path, terminal, tentative):
    """The hold of an execution reported ahead of its fill is stored before the order retires.

    The venue ends the entry's order (a cancel-tentative parent's, or an
    active entry's) reporting 0.4 executed, ahead of the fill. When the
    terminal handling retires the tentative cancel or consumes the entry,
    the hold naming 0.4 is already in the store: a process dying at that
    point restarts with the barrier, never with neither.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        key = intent.intent_key
        if tentative:
            engine._cancel_disposition_pending[key] = _CancelTentativeMeta(
                since_ts_ms=BAR_TS, reason='broker_timeout')
            engine._partial_bracket_engine.mark_legs_cancel_tentative(
                key, reason='broker_timeout', now_ms=BAR_TS)
        stored_at_retirement: list = []

        def spy(real):
            def wrapper(*args, **kwargs):
                stored_at_retirement.append(
                    ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND).get(key))
                return real(*args, **kwargs)
            return wrapper

        engine._clear_intent_cancel_disposition_pending = spy(  # type: ignore[method-assign]
            engine._clear_intent_cancel_disposition_pending)
        engine._retire_venue_cancelled_entry = spy(  # type: ignore[method-assign]
            engine._retire_venue_cancelled_entry)

        engine._route_event(_hold_positive_terminal(terminal))

        assert stored_at_retirement
        assert all(row is not None and row['awaiting_execution'] == ['xchg-parent', 0.4]
                   for row in stored_at_retirement), stored_at_retirement
        assert engine._entry_execution_awaiting_booking(key)
        ctx.close()


def __test_a_later_terminal_report_raises_the_awaited_execution_after_unmapping__(tmp_path):
    """A second terminal event of the ended order raises what the book must hold.

    The venue rejects the entry reporting 0.4 executed as a lower bound (the
    executed quantity not confirmed), so the entry is consumed, its order
    unmapped and ``AWAITING_EXECUTION`` waits for 0.4. A second rejection
    then confirms 0.6. The wait (and its stored row) takes 0.6: the 0.4
    fill does not end it, a changed entry sends nothing until the last 0.2
    is booked too.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        key = intent.intent_key
        sent: list = []

        def record_new(new_intent) -> None:
            sent.append(new_intent)

        engine._dispatch_new = record_new  # type: ignore[method-assign]
        rejected = _hold_positive_terminal('rejected')
        engine._route_event(dataclasses.replace(
            rejected, order=dataclasses.replace(rejected.order, filled_qty_known=False)))
        assert engine._find_key_for_order_id('xchg-parent') is None
        engine._route_event(dataclasses.replace(
            rejected, order=dataclasses.replace(rejected.order, filled_qty=0.6)))
        engine._flush_owed_store_writes()

        stored = ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)
        assert stored[key]['awaiting_execution'] == ['xchg-parent', 0.6]
        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                            fill_id='x-1'))
        assert engine._entry_execution_awaiting_booking(key)
        changed = dataclasses.replace(intent, qty=1.1)
        engine._diff_and_dispatch([changed])
        assert sent == []

        engine._route_event(_ct_order_event('partial', filled_qty=0.6, fill_qty=0.2,
                                            fill_id='x-2'))
        engine._flush_owed_store_writes()
        assert not engine._entry_execution_unresolved(key)
        assert engine._position.size == pytest.approx(0.6)
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert engine.quarantined is False and not engine.quarantined
        ctx.close()


def __test_a_higher_terminal_report_queued_behind_a_fill_keeps_the_awaited_execution__(tmp_path):
    """A terminal event received behind the fill that reaches the awaited quantity still counts.

    ``AWAITING_EXECUTION`` waits for 0.4 (a lower bound). A 0.4 fill and a
    rejection confirming 0.6 are received together, in that order, and
    drained at once. The rejection is recorded on receipt, so the fill does
    not release the wait: a changed entry sends nothing until the last 0.2 is
    booked, and the stored wait names 0.6.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        key = intent.intent_key
        sent: list = []

        def record_new(new_intent) -> None:
            sent.append(new_intent)

        engine._dispatch_new = record_new  # type: ignore[method-assign]
        rejected = _hold_positive_terminal('rejected')
        engine._route_event(dataclasses.replace(
            rejected, order=dataclasses.replace(rejected.order, filled_qty_known=False)))
        assert engine._entry_execution_awaiting_booking(key)

        engine.on_order_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                              fill_id='x-1'))
        engine.on_order_event(dataclasses.replace(
            rejected, order=dataclasses.replace(rejected.order, filled_qty=0.6)))
        engine._drain_events()
        engine._flush_owed_store_writes()

        assert engine._entry_execution_awaiting_booking(key)
        stored = ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND)
        assert stored[key]['awaiting_execution'] == ['xchg-parent', 0.6]
        engine._diff_and_dispatch([dataclasses.replace(intent, qty=1.1)])
        assert sent == []

        engine._route_event(_ct_order_event('partial', filled_qty=0.6, fill_qty=0.2,
                                            fill_id='x-2'))
        engine._flush_owed_store_writes()
        assert not engine._entry_execution_unresolved(key)
        assert engine._position.size == pytest.approx(0.6)
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine.quarantined is False and not engine.quarantined
        ctx.close()


def __test_a_stale_lower_terminal_repeat_keeps_the_stored_execution_across_a_restart__(tmp_path):
    """A stale repeat of a lower report never replaces the stored higher one.

    ``AWAITING_EXECUTION`` waits for 0.4 (a lower bound). A rejection
    confirming 0.6 and a stale repeat of the 0.4 report are received, and
    the bot restarts before draining either: the stored arrival still names
    0.6, so the restarted bot's 0.4 fill does not release the hold, and a
    changed entry sends nothing until the last 0.2 is booked.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        key = intent.intent_key
        rejected = _hold_positive_terminal('rejected')
        lower = dataclasses.replace(
            rejected, order=dataclasses.replace(rejected.order, filled_qty_known=False))
        engine._route_event(lower)
        engine._flush_owed_store_writes()
        assert engine._entry_execution_awaiting_booking(key)

        engine.on_order_event(dataclasses.replace(
            rejected, order=dataclasses.replace(rejected.order, filled_qty=0.6)))
        engine.on_order_event(lower)
        arrivals = ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND)
        assert arrivals['xchg-parent']['order']['filled_qty'] == pytest.approx(0.6)
        ctx.close()

        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        engine._current_bar_ts_ms = BAR_TS
        _seed_parent_intent_and_leg(engine, with_leg=False)
        sent: list = []

        def record_new(new_intent) -> None:
            sent.append(new_intent)

        engine._dispatch_new = record_new  # type: ignore[method-assign]
        engine.on_order_event(lower)
        engine._drain_events()
        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                            fill_id='x-1'))
        engine._flush_owed_store_writes()
        assert engine._entry_execution_unresolved(key)
        engine._diff_and_dispatch([dataclasses.replace(intent, qty=1.1)])
        assert sent == []

        engine._route_event(_ct_order_event('partial', filled_qty=0.6, fill_qty=0.2,
                                            fill_id='x-2'))
        engine._flush_owed_store_writes()
        assert not engine._entry_execution_unresolved(key)
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine.quarantined is False and not engine.quarantined
        ctx.close()


@pytest.mark.parametrize('restart', [False, True])
def __test_a_hold_awaits_every_reporting_order_and_settles_on_the_last_fill__(tmp_path, restart):
    """Both orders of an entry report executions; the hold ends with the last one booked.

    The entry maps two venue orders, the book holds none of either. The venue
    ends the sibling reporting 0.2 and the held order reporting 0.4, with an
    optional restart before either is drained. Booking the held order's 0.4
    does not release the hold while the sibling's 0.2 is unbooked; the
    sibling's fill, booked last, does: nothing stays held and nothing is
    stored.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        key = intent.intent_key
        engine._order_mapping[key].append(_MATRIX_SIBLING_ORDER)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        engine._flush_owed_store_writes()
        assert key in engine._entries_awaiting_fill_evidence
        engine.on_order_event(_matrix_sibling_event('cancelled', filled_qty=0.2, fill_qty=None))
        engine.on_order_event(_hold_positive_terminal())
        if restart:
            ctx.close()
            ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
            engine = _mk_engine(_MockBroker(), store_ctx=ctx)
            engine._current_bar_ts_ms = BAR_TS
            _seed_parent_intent_and_leg(engine, with_leg=False)
            engine._order_mapping[key].append(_MATRIX_SIBLING_ORDER)
        sent: list = []

        def record_new(new_intent) -> None:
            sent.append(new_intent)

        engine._dispatch_new = record_new  # type: ignore[method-assign]
        engine._drain_events()
        engine._drain_events()
        engine._flush_owed_store_writes()
        assert engine._entry_execution_unresolved(key)

        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                            fill_id='x-1'))
        engine._flush_owed_store_writes()
        assert engine._entry_execution_unresolved(key)
        engine._diff_and_dispatch([dataclasses.replace(intent, qty=1.1)])
        assert sent == []

        engine._route_event(_matrix_sibling_event('partial', filled_qty=0.2, fill_qty=0.2,
                                                  fill_id='sib-1'))
        engine._flush_owed_store_writes()
        assert not engine._entry_execution_unresolved(key)
        assert engine._fill_evidence_awaiting_execution == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine.quarantined is False and not engine.quarantined
        ctx.close()


@pytest.mark.parametrize('restart', [False, True])
def __test_a_sibling_slice_showing_more_executed_raises_its_booking_target__(tmp_path, restart):
    """A sibling's slice showing more than its terminal reported keeps the hold for the rest.

    Both orders of the entry end at the venue: the sibling reporting 0.2 as a
    lower bound, the held order reporting 0.4. The held order's 0.4 is
    booked, then a 0.2 slice of the sibling whose order shows 0.3 executed:
    the hold stands for the sibling's 0.3, also across a restart (the startup
    takes in the journaled 0.4 and 0.2, and the reconcile's booked-hold check
    runs), and a changed entry sends nothing. The sibling's 0.1 slice ends it.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        key = intent.intent_key
        engine._order_mapping[key].append(_MATRIX_SIBLING_ORDER)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        engine.on_order_event(_matrix_sibling_event('cancelled', filled_qty=0.2, fill_qty=None))
        engine.on_order_event(_hold_positive_terminal())
        engine._drain_events()
        engine._flush_owed_store_writes()
        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                            fill_id='x-1'))
        engine._route_event(_matrix_sibling_event('partial', filled_qty=0.3, fill_qty=0.2,
                                                  fill_id='sib-1'))
        engine._flush_owed_store_writes()
        assert engine._entry_execution_unresolved(key)
        if restart:
            ctx.close()
            ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
            engine = _mk_engine(_MockBroker(), store_ctx=ctx)
            engine._current_bar_ts_ms = BAR_TS
            engine._position.seed_fill_cursors({'xchg-parent': 0.4, _MATRIX_SIBLING_ORDER: 0.2})
            _seed_parent_intent_and_leg(engine, with_leg=False)
            engine._order_mapping[key].append(_MATRIX_SIBLING_ORDER)
            engine._drain_events()
            engine._flush_owed_store_writes()
            engine._release_booked_fill_evidence_holds()
            engine._flush_owed_store_writes()
        sent: list = []

        def record_new(new_intent) -> None:
            sent.append(new_intent)

        engine._dispatch_new = record_new  # type: ignore[method-assign]
        assert engine._entry_execution_unresolved(key)
        engine._diff_and_dispatch([dataclasses.replace(intent, qty=1.1)])
        assert sent == []

        engine._route_event(_matrix_sibling_event('partial', filled_qty=0.3, fill_qty=0.1,
                                                  fill_id='sib-2'))
        engine._release_booked_fill_evidence_holds()
        engine._flush_owed_store_writes()
        assert not engine._entry_execution_unresolved(key)
        assert engine._fill_evidence_floors == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine.quarantined is False and not engine.quarantined
        ctx.close()


@pytest.mark.parametrize('restart', [False, True])
def __test_a_queued_fill_showing_more_executed_keeps_the_hold_after_an_earlier_fill__(
        tmp_path, restart):
    """A queued slice showing more executed than an earlier queued fill books keeps the hold.

    The held entry's venue cancel reports 0.4 executed. Its 0.4 fill and a 0.1
    slice whose order shows 0.6 executed are received together: the 0.4 fill
    reaches what the cancel reported, but the hold stands for the 0.6, also
    across a restart (the startup takes in the journaled 0.5 and the
    reconcile's booked-hold check runs), and a changed entry sends nothing.
    The last 0.1 slice ends it.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        key = intent.intent_key
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        engine.on_order_event(_hold_positive_terminal())
        engine._drain_events()
        engine._flush_owed_store_writes()
        assert engine._entry_execution_awaiting_booking(key)
        engine.on_order_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                              fill_id='x-1'))
        engine.on_order_event(_ct_order_event('partial', filled_qty=0.6, fill_qty=0.1,
                                              fill_id='x-2'))
        engine._drain_events()
        engine._flush_owed_store_writes()
        assert engine._position.fill_cursor(['xchg-parent']) == pytest.approx(0.5)
        assert engine._entry_execution_unresolved(key)
        if restart:
            ctx.close()
            ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
            engine = _mk_engine(_MockBroker(), store_ctx=ctx)
            engine._current_bar_ts_ms = BAR_TS
            engine._position.seed_fill_cursors({'xchg-parent': 0.5})
            _seed_parent_intent_and_leg(engine, with_leg=False)
            engine._drain_events()
            engine._flush_owed_store_writes()
            engine._release_booked_fill_evidence_holds()
            engine._flush_owed_store_writes()
        sent: list = []

        def record_new(new_intent) -> None:
            sent.append(new_intent)

        engine._dispatch_new = record_new  # type: ignore[method-assign]
        assert engine._entry_execution_unresolved(key)
        engine._diff_and_dispatch([dataclasses.replace(intent, qty=1.1)])
        assert sent == []

        engine.on_order_event(_ct_order_event('partial', filled_qty=0.6, fill_qty=0.1,
                                              fill_id='x-3'))
        engine._drain_events()
        engine._release_booked_fill_evidence_holds()
        engine._flush_owed_store_writes()
        assert not engine._entry_execution_unresolved(key)
        assert engine._fill_evidence_queued == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
        assert ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {}
        assert engine.quarantined is False and not engine.quarantined
        ctx.close()


def __test_a_received_sibling_slice_stores_its_booking_target_for_a_restart__(tmp_path):
    """A sibling slice received through the queue writes its raised target into the hold row.

    As in the routed variant, the sibling reports 0.2 as a lower bound and
    the held order 0.4; the 0.4 is booked. The sibling's 0.2 slice showing 0.3
    executed is received and drained: the hold row holds the 0.3, so after a
    restart (the startup takes in the journaled 0.4 and 0.2) the hold stands
    and a changed entry sends nothing.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        key = intent.intent_key
        engine._order_mapping[key].append(_MATRIX_SIBLING_ORDER)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        engine.on_order_event(_matrix_sibling_event('cancelled', filled_qty=0.2, fill_qty=None))
        engine.on_order_event(_hold_positive_terminal())
        engine._drain_events()
        engine._flush_owed_store_writes()
        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                            fill_id='x-1'))
        engine._flush_owed_store_writes()
        engine.on_order_event(_matrix_sibling_event('partial', filled_qty=0.3, fill_qty=0.2,
                                                    fill_id='sib-1'))
        engine._drain_events()
        engine._flush_owed_store_writes()
        ctx.close()
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        engine = _mk_engine(_MockBroker(), store_ctx=ctx)
        engine._current_bar_ts_ms = BAR_TS
        engine._position.seed_fill_cursors({'xchg-parent': 0.4, _MATRIX_SIBLING_ORDER: 0.2})
        _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._order_mapping[key].append(_MATRIX_SIBLING_ORDER)
        engine._drain_events()
        engine._flush_owed_store_writes()
        engine._release_booked_fill_evidence_holds()
        engine._flush_owed_store_writes()
        sent: list = []

        def record_new(new_intent) -> None:
            sent.append(new_intent)

        engine._dispatch_new = record_new  # type: ignore[method-assign]
        assert engine._entry_execution_unresolved(key)
        engine._diff_and_dispatch([dataclasses.replace(intent, qty=1.1)])
        assert sent == []
        ctx.close()


def __test_a_sibling_orders_booked_fills_do_not_release_the_awaited_execution__():
    """Only the reporting order's own booked fills end ``AWAITING_EXECUTION``.

    The entry maps two venue orders; the book took in 0.5 of the sibling. The
    venue cancels the other reporting 0.4 executed. Its 0.2 slice does not end
    the wait though the sibling's cursor is above 0.4: a changed entry sends
    nothing until the reporting order's 0.4 is booked.
    """
    engine = _mk_engine(_MockBroker())
    intent = _seed_parent_intent_and_leg(engine, with_leg=False)
    key = intent.intent_key
    engine._order_mapping[key].append('xchg-sib')
    engine._position.seed_fill_cursors({'xchg-sib': 0.5})
    sent: list = []

    def record_new(new_intent) -> None:
        sent.append(new_intent)

    engine._dispatch_new = record_new  # type: ignore[method-assign]
    engine._route_event(_hold_positive_terminal())
    assert engine._entry_execution_awaiting_booking(key)

    engine._route_event(_ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1'))
    assert engine._entry_execution_awaiting_booking(key)
    engine._diff_and_dispatch([dataclasses.replace(intent, qty=1.1)])
    assert sent == []

    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-2'))
    assert not engine._entry_execution_unresolved(key)
    assert engine.quarantined is False


@pytest.mark.parametrize('terminal', ['cancelled', 'rejected'])
def __test_a_tentative_parent_proven_unexecuted_retires_its_native_failsafe__(terminal):
    """A tentative parent's terminal event with a reported zero retires its native fail-safe.

    The parent's ``NativeStopState`` is DEGRADING and blocks new entries on
    the symbol. The venue ends the order reporting nothing executed: the
    tentative cancel is confirmed and the state is retired, as for a parent
    that was not tentative, so another entry on the flat symbol is no longer
    blocked.
    """
    engine = _mk_engine(_MockBroker())
    intent = _seed_parent_intent_and_leg(engine)
    (leg,) = list(engine._partial_bracket_engine.iter_legs())
    ref = engine._resolve_parent_opening_ref(intent.intent_key)
    assert ref is not None
    leg.parent_entry_dispatch_ref = ref
    manager = engine._native_failsafe_manager
    manager.register_parent(
        parent_entry_dispatch_ref=ref, symbol=SYMBOL, parent_side='long',
        mintick=1.0, pending_confirmation=True, now_ms=float(BAR_TS))
    assert manager.get_state(ref).health is FailsafeHealth.DEGRADING
    assert manager.block_new_entry(symbol=SYMBOL, pine_id='other', bar_ts_ms=BAR_TS)
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout')
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS)
    event = _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)
    if terminal == 'rejected':
        event = dataclasses.replace(
            event, event_type='rejected',
            order=dataclasses.replace(event.order, status=OrderStatus.REJECTED))

    engine._route_event(event)

    assert intent.intent_key not in engine._cancel_disposition_pending
    assert leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
    assert manager.get_state(ref).health is FailsafeHealth.RETIRED
    assert not manager.block_new_entry(symbol=SYMBOL, pine_id='other', bar_ts_ms=BAR_TS)
