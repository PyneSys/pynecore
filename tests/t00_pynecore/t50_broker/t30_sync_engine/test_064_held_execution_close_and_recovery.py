"""
Closing and recovering a held entry's execution

An expired hold closes the venue position and stays quarantined; the bot
then recovers the held execution from the venue's order history by itself
and settles the fan's unsettled leg sends in process.
"""
import dataclasses
import sqlite3
import time

import pytest

from pynecore.core.broker.exceptions import (
    OrderDispositionUnknownError,
)
from pynecore.core.broker.models import (
    CloseIntent,
    EntryIntent,
    ExchangeOrder,
    ExchangePosition,
    ExitIntent,
    LegType,
    OrderExecution,
    OrderStatus,
    OrderType,
    QuarantineKind,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.sync_engine import (
    _VENUE_RECOVERY_CAP_S,
    _VENUE_RECOVERY_FIRST_S,
    OrderSyncEngine,
)

from .._cancel_tentative_harness import (
    BAR_TS,
    _ct_order_event,
    _ct_unknown_execution,
    _HeldCloseBroker,
    _mk_engine,
    _recover,
    _reversal_fill,
    _run_identity,
    _seed_parent_intent_and_leg,
    SYMBOL,
    _venue_parent,
)


def _held_close_setup(state: str = 'awaiting', **broker_kw):
    """A held long entry whose order executed 0.4 at the venue.

    ``awaiting``: the venue's 0.2 slice showed 0.4 executed, the book holds 0.2
    (``AWAITING_EXECUTION``). ``held``: the order ended without the venue's
    executed quantity and no fill reached the book (``HELD``).
    """
    broker = _HeldCloseBroker(**broker_kw)
    broker.hold(0.4)
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine, with_leg=False)
    engine._route_event(_ct_unknown_execution(
        _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
    if state == 'awaiting':
        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.2,
                                            fill_id='x-1'))
        assert engine._entry_execution_awaiting_booking('parent')
    else:
        assert 'parent' in engine._entries_awaiting_fill_evidence
    return broker, engine, intent


def _expire(engine: OrderSyncEngine) -> None:
    engine._expire_fill_evidence_holds(now_ms=int(time.time() * 1000) + 10 ** 9)
    assert engine.quarantined


def _late_fill(qty: float, fill_id: str = 'x-2'):
    """The held order's missing fill: the order shows 0.4 executed."""
    return _ct_order_event('partial', filled_qty=0.4, fill_qty=qty, fill_id=fill_id)


def _held_close_requests(request: str, intent: EntryIntent, booked: float) -> list:
    """The strategy's intents for ``request`` over the held long entry.

    A close is emitted while the book holds a position, as Pine sizes it.
    """
    if request == 'reverse':
        return [intent, EntryIntent(pine_id='short', symbol=SYMBOL, side='sell', qty=1.0,
                                    order_type=OrderType.MARKET)]
    if request == 'limit_reverse':
        return [intent, EntryIntent(pine_id='short', symbol=SYMBOL, side='sell',
                                    qty=round(1.0 + booked, 12), order_type=OrderType.LIMIT,
                                    limit=101.0, flip_qty=booked)]
    if request == 'close_all':
        if booked <= 0.0:
            return [intent]
        return [intent, CloseIntent(pine_id='', symbol=SYMBOL, side='sell', qty=booked)]
    assert request == 'close_held'
    if booked <= 0.0:
        return []
    return [CloseIntent(pine_id='parent', symbol=SYMBOL, side='sell', qty=booked)]


def __test_a_waiting_reversal_never_tears_down_the_held_entrys_protection__():
    """The reversal waits before its pre-clear sweep: the held entry keeps its exit.

    The sweep of a stop-and-reverse cancels the closing legs of every
    consumed entry. While the held entry's execution is not all booked, the
    reversal does not start, so the exit that protects the executed entry is
    neither cancelled nor retired.
    """
    broker, engine, intent = _held_close_setup()
    cancels: list = []
    real_cancel = broker.execute_cancel

    async def execute_cancel(envelope):
        cancels.append(envelope.intent)
        return await real_cancel(envelope)

    broker.execute_cancel = execute_cancel  # type: ignore[method-assign]
    exit_intent = ExitIntent(pine_id='tp', from_entry='parent', symbol=SYMBOL, side='sell',
                             qty=1.0, tp_price=120.0)
    engine._active_intents[exit_intent.intent_key] = exit_intent
    engine._order_mapping[exit_intent.intent_key] = ['xchg-tp']

    engine._diff_and_dispatch([*_held_close_requests('reverse', intent, 0.2), exit_intent])

    assert broker.placed == []
    assert cancels == []
    assert engine._active_intents[exit_intent.intent_key] == exit_intent
    assert engine._order_mapping[exit_intent.intent_key] == ['xchg-tp']
    assert engine._pending_reversal_opens == {}


@pytest.mark.parametrize('request_kind', ['reverse', 'limit_reverse', 'close_all'])
def __test_a_position_sized_dispatch_waits_for_the_held_execution__(request_kind):
    """A reversal or close_all over a held entry waits, then goes out against the true book.

    Nothing is sent while the book holds 0.2 of the 0.4 the order executed.
    The sync that books the missing 0.2 sends it sized from the whole 0.4: the
    market reversal's close takes 0.4, a close_all goes out on the same bar
    (no decline gate delays it), a price-based reversal is placed as the
    strategy sized it then.
    """
    from pynecore.core.broker.models import LegType
    broker, engine, intent = _held_close_setup()
    for _sync in range(2):
        engine._diff_and_dispatch(_held_close_requests(request_kind, intent, 0.2))
    assert broker.placed == []
    assert not engine.quarantined

    engine._route_event(_late_fill(0.2))
    assert not engine._entry_execution_unresolved('parent')
    assert engine._position.size == pytest.approx(0.4)

    engine._diff_and_dispatch(_held_close_requests(request_kind, intent, 0.4))
    (kind, placed), = broker.placed
    if request_kind == 'reverse':
        assert kind == 'close' and placed.synthetic_kind == 'reversal_close'
        assert placed.qty == pytest.approx(0.4)
        engine._route_event(_reversal_fill('xchg-close', placed.pine_id, 'sell', 0.4, 'c-1',
                                           leg_type=LegType.CLOSE))
        engine._diff_and_dispatch(_held_close_requests(request_kind, intent, 0.0))
        assert [kind for kind, _placed in broker.placed] == ['close', 'entry']
        engine._route_event(_reversal_fill('xchg-short', 'short', 'sell', 1.0, 's-1'))
        assert engine._position.size == pytest.approx(-1.0)
    elif request_kind == 'close_all':
        assert kind == 'close' and placed.synthetic_kind is None and placed.pine_id == ''
        assert placed.qty == pytest.approx(0.4)
    else:
        assert kind == 'entry' and placed.pine_id == 'short'
        assert placed.qty == pytest.approx(1.4)
    assert engine.quarantined is False


@pytest.mark.parametrize('fill_order', ['close_first', 'late_fill_first', 'never'])
@pytest.mark.parametrize('request_kind,state', [
    ('reverse', 'awaiting'), ('reverse', 'held'), ('close_all', 'awaiting'),
    ('close_held', 'awaiting'),
])
def __test_an_expired_hold_closes_the_venue_position_then_stays_quarantined__(
        request_kind, state, fill_order):
    """Over an expired hold the strategy's close or reversal closes the venue position.

    The evidence never came within the grace: the bot is quarantined. The
    strategy asks to close (or reverse) the long, so the engine reads the
    venue (0.4 long, the book holds 0.2 or nothing) and closes all of it
    with one ``held_execution_close``; the reversal's new side never opens.
    The close's fill is booked up to the book and its excess waits for the
    held order's late fill, which it closes: the book never goes short, the
    late fill is booked exactly once, and the book ends flat with the venue.
    Without the late fill the book stays flat and the excess waits. The
    quarantine stands throughout.
    """
    from pynecore.core.broker.models import LegType
    broker, engine, intent = _held_close_setup(state)
    booked = engine._position.size
    _expire(engine)
    requests = _held_close_requests(request_kind, intent, booked)

    engine._diff_and_dispatch(requests)
    (kind, close), = broker.placed
    assert kind == 'close' and close.synthetic_kind == 'held_execution_close'
    assert close.side == 'sell' and close.qty == pytest.approx(0.4)
    assert broker.venue == pytest.approx(0.0)
    # Settling: no venue read, no second close.
    reads = broker.position_reads
    engine._diff_and_dispatch(requests)
    assert len(broker.placed) == 1 and broker.position_reads == reads

    close_fill = _reversal_fill('xchg-close', close.pine_id, 'sell', 0.4, 'c-1',
                                leg_type=LegType.CLOSE)
    sizes: list[float] = []
    if fill_order == 'late_fill_first':
        engine._route_event(_late_fill(0.4 - booked))
        sizes.append(engine._position.size)
        engine._route_event(close_fill)
    else:
        engine._route_event(close_fill)
        sizes.append(engine._position.size)
        if fill_order == 'close_first':
            engine._route_event(_late_fill(0.4 - booked))
            engine._route_event(_late_fill(0.4 - booked))
    sizes.append(engine._position.size)
    assert all(size >= -1e-12 for size in sizes)
    assert engine._position.size == pytest.approx(0.0)
    engine._diff_and_dispatch(_held_close_requests(request_kind, intent, 0.0))
    assert [kind for kind, _placed in broker.placed] == ['close']
    assert engine.quarantined
    if fill_order == 'never':
        assert engine._entry_execution_unresolved('parent')
        assert engine._position.close_excess_qty(['xchg-parent']) == pytest.approx(0.4 - booked)
        assert engine._held_execution_close is not None
    else:
        assert not engine._entry_execution_unresolved('parent')
        assert engine._position.fill_cursor(['xchg-parent']) == pytest.approx(0.4)
        assert engine._position.close_excess_qty(['xchg-parent']) == 0.0
        assert engine._held_execution_close is None
        # The round trip of the execution is booked with both real prices.
        assert sum(abs(trade.size) for trade in engine._position.closed_trades) == (
            pytest.approx(0.4))


def __test_an_expired_hold_with_an_unreadable_venue_position_closes_nothing__():
    """A venue position the engine cannot read is never closed blindly.

    The strategy asks to reverse over the expired hold, but ``get_position``
    fails: nothing is sent, the bot stays quarantined, and the close goes out
    once the venue can be read again.
    """
    from pynecore.core.broker.exceptions import ExchangeConnectionError
    broker, engine, intent = _held_close_setup()
    _expire(engine)
    broker.read_error = ExchangeConnectionError("positions endpoint down")
    engine._diff_and_dispatch(_held_close_requests('reverse', intent, 0.2))
    assert broker.placed == []
    assert engine.quarantined

    broker.read_error = None
    engine._held_close_read_ms = 0
    engine._diff_and_dispatch(_held_close_requests('reverse', intent, 0.2))
    (kind, close), = broker.placed
    assert close.synthetic_kind == 'held_execution_close' and close.qty == pytest.approx(0.4)


def __test_an_expired_hold_under_an_external_intervention_writes_nothing__():
    """An external-intervention latch forbids the held-execution close too.

    Someone else touched the account: the bot writes nothing to the venue,
    whatever the strategy asks.
    """
    from pynecore.core.broker.models import QuarantineKind
    broker, engine, intent = _held_close_setup()
    _expire(engine)
    engine.record_quarantine('order_moved', {'client_order_id': 'x'},
                             kind=QuarantineKind.EXTERNAL_INTERVENTION)
    for request_kind in ('reverse', 'close_all', 'close_held'):
        engine._diff_and_dispatch(_held_close_requests(request_kind, intent, 0.2))
    assert broker.placed == []
    assert broker.position_reads == 0
    assert broker.venue == pytest.approx(0.4)


def __test_an_expired_hold_on_a_plugin_without_venue_close_closes_the_booked_part__():
    """A netting plugin that cannot close by venue quantity closes what the book holds.

    Without :attr:`BrokerPlugin.supports_held_execution_close` the engine
    sends the book's own symbol-wide close for the booked 0.2 and leaves the
    rest to the operator; once the book is flat it sends nothing for the
    unbooked part the plugin cannot reach.
    """
    from pynecore.core.broker.models import LegType
    broker, engine, intent = _held_close_setup(supports=False)
    _expire(engine)
    engine._diff_and_dispatch(_held_close_requests('reverse', intent, 0.2))
    (kind, close), = broker.placed
    assert close.synthetic_kind == 'reversal_close' and close.qty == pytest.approx(0.2)
    assert broker.venue == pytest.approx(0.2)
    engine._route_event(_reversal_fill('xchg-close', close.pine_id, 'sell', 0.2, 'c-1',
                                       leg_type=LegType.CLOSE))
    assert engine._position.size == pytest.approx(0.0)
    marker = engine._held_execution_close
    assert marker is not None
    marker.sent_ms -= 10 ** 6
    engine._held_close_read_ms = 0
    engine._diff_and_dispatch(_held_close_requests('reverse', intent, 0.2))
    assert len(broker.placed) == 1
    assert broker.position_reads == 2
    assert engine.quarantined


@pytest.mark.parametrize('outcome', ['landed', 'lost'])
def __test_an_unknown_outcome_held_close_is_never_sent_again_blindly__(outcome):
    """A held-execution close of unknown outcome waits, then the venue decides.

    The close's dispatch timed out. Inside the settle window nothing is read
    or sent. Past it the venue is read: a close that landed left the venue
    flat and nothing more goes out; one that never landed is sent again
    under a fresh id, sized from the fresh read.
    """
    broker, engine, intent = _held_close_setup()
    _expire(engine)
    broker.close_error = OrderDispositionUnknownError("close timed out",
                                                      client_order_id='held-close')
    if outcome == 'landed':
        real_close = broker.execute_close

        async def landing_close(envelope):
            broker._reduce(envelope.intent.side, envelope.intent.qty)
            return await real_close(envelope)

        broker.execute_close = landing_close  # type: ignore[method-assign]
    engine._diff_and_dispatch(_held_close_requests('reverse', intent, 0.2))
    assert len(broker.placed) == 1
    first = broker.placed[0][1]
    broker.close_error = None
    engine._diff_and_dispatch(_held_close_requests('reverse', intent, 0.2))
    assert len(broker.placed) == 1

    marker = engine._held_execution_close
    assert marker is not None
    marker.sent_ms -= 10 ** 6
    engine._diff_and_dispatch(_held_close_requests('reverse', intent, 0.2))
    if outcome == 'landed':
        assert len(broker.placed) == 1
    else:
        (_kind, _first), (_kind2, second) = broker.placed
        assert second.pine_id != first.pine_id
        assert second.synthetic_kind == 'held_execution_close'
        assert second.qty == pytest.approx(0.4)


def __test_a_failed_held_close_write_sends_nothing_and_the_next_sync_sends_it__(tmp_path):
    """The held-execution close is stored before it is sent (persist-first).

    A storage error on that write ends the sync with nothing sent; the next
    sync sends the close. The stored record is what a restart re-arms.
    """
    from pynecore.core.broker.storage import HELD_EXECUTION_CLOSE_EVENT_KIND
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        broker = _HeldCloseBroker()
        broker.hold(0.4)
        engine = _mk_engine(broker, store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.2,
                                            fill_id='x-1'))
        engine._flush_owed_store_writes()
        _expire(engine)
        real_replace = ctx.replace_keyed_events
        failed: list[bool] = []

        def replace_keyed_events(event_kind, *args, **kwargs):
            if event_kind == HELD_EXECUTION_CLOSE_EVENT_KIND and not failed:
                failed.append(True)
                raise sqlite3.OperationalError("disk I/O error")
            return real_replace(event_kind, *args, **kwargs)

        ctx.replace_keyed_events = replace_keyed_events  # type: ignore[method-assign]
        with pytest.raises(sqlite3.OperationalError):
            engine._diff_and_dispatch(_held_close_requests('close_all', intent, 0.2))
        assert broker.placed == []
        assert engine._held_execution_close is None

        engine._diff_and_dispatch(_held_close_requests('close_all', intent, 0.2))
        (kind, close), = broker.placed
        assert close.synthetic_kind == 'held_execution_close'
        stored = ctx.keyed_events_for_run_id(HELD_EXECUTION_CLOSE_EVENT_KIND)['close']
        assert stored['pine_ids'] == [close.pine_id]
        assert stored['order_ids'] == ['xchg-parent']


def __test_a_restart_after_the_held_close_was_sent_reads_the_venue_before_another__(tmp_path):
    """A restart re-arms the sent held-execution close from the store.

    The restarted bot does not send another close while the first one
    settles, caps the first close's late fill at the book (the excess waits
    for the held order's fill), and once the venue shows the position closed
    sends nothing more. The held order's fill then closes against the excess
    and the record is retired.
    """
    from pynecore.core.broker.models import LegType
    from pynecore.core.broker.storage import HELD_EXECUTION_CLOSE_EVENT_KIND
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        broker = _HeldCloseBroker()
        broker.hold(0.4)
        engine = _mk_engine(broker, store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        _expire(engine)
        engine._diff_and_dispatch(_held_close_requests('reverse', intent, 0.0))
        (_kind, close), = broker.placed
        engine._flush_owed_store_writes()
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        broker2 = _HeldCloseBroker()
        engine2 = _mk_engine(broker2, store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        marker = engine2._held_execution_close
        assert marker is not None and marker.pine_ids == [close.pine_id]
        _expire(engine2)
        engine2._diff_and_dispatch(_held_close_requests('reverse', intent, 0.0))
        assert broker2.placed == [] and broker2.position_reads == 0

        engine2._route_event(_reversal_fill('xchg-close', close.pine_id, 'sell', 0.4, 'c-1',
                                            leg_type=LegType.CLOSE))
        assert engine2._position.size == pytest.approx(0.0)
        assert engine2._position.close_excess_qty(['xchg-parent']) == pytest.approx(0.4)

        marker.sent_ms -= 10 ** 6
        engine2._diff_and_dispatch(_held_close_requests('reverse', intent, 0.0))
        assert broker2.placed == [] and broker2.position_reads == 1

        engine2._route_event(_late_fill(0.4))
        assert engine2._position.size == pytest.approx(0.0)
        assert not engine2._entry_execution_unresolved('parent')
        assert engine2._held_execution_close is None
        engine2._flush_owed_store_writes()
        assert ctx2.keyed_events_for_run_id(HELD_EXECUTION_CLOSE_EVENT_KIND) == {}


def __test_a_close_of_a_held_entry_parked_for_its_cancel_closes_from_the_venue__():
    """A close of an expired held entry is not refused for good by its parked cancel.

    The strategy dropped the entry and its cancel is parked for retry, which
    the hold keeps from landing; the strategy then closes the entry. Over the
    expired hold the close goes out as the venue close, not deferred behind
    the cancel that never retries.
    """
    broker, engine, intent = _held_close_setup()
    engine._forced_cancel_pending['parent'] = intent
    _expire(engine)
    engine._diff_and_dispatch(_held_close_requests('close_held', intent, 0.2))
    (kind, close), = broker.placed
    assert close.synthetic_kind == 'held_execution_close' and close.qty == pytest.approx(0.4)


@pytest.mark.parametrize('latch', ['storage_failure', 'close_rejected', 'plugin_cause'])
def __test_a_market_reversal_under_a_quarantine_closes_the_position_only__(latch):
    """An ENTRY_BLOCK quarantine runs a reversal's close leg and blocks its new side.

    No entry is held: the book is the venue's. The quarantine (any cause, the
    engine's own or a plugin's) blocks new exposure, but
    the strategy asked to close the long: the close leg goes out, and once
    the book is flat the short is not opened.
    """
    from pynecore.core.broker.models import LegType
    broker = _HeldCloseBroker()
    broker.hold(0.5)
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine, with_leg=False)
    engine._route_event(_ct_order_event('partial', filled_qty=0.5, fill_qty=0.5,
                                        fill_id='x-1'))
    assert engine._position.size == pytest.approx(0.5)
    engine.record_quarantine(latch, cause={'storage_failure': 'storage_failure',
                                           'close_rejected': 'close_rejected:x',
                                           'plugin_cause': 'vanished_order:7'}[latch])
    requests = _held_close_requests('reverse', intent, 0.5)

    engine._diff_and_dispatch(requests)
    (kind, close), = broker.placed
    assert close.synthetic_kind == 'reversal_close' and close.qty == pytest.approx(0.5)
    engine._route_event(_reversal_fill('xchg-close', close.pine_id, 'sell', 0.5, 'c-1',
                                       leg_type=LegType.CLOSE))
    assert engine._position.size == pytest.approx(0.0)
    for _sync in range(2):
        engine._diff_and_dispatch(requests)
    assert [kind for kind, _placed in broker.placed] == ['close']
    assert engine._position.size == pytest.approx(0.0)


@pytest.mark.parametrize('evidence', ['settled', 'expired'])
def __test_a_hedging_reversal_over_a_held_entry_closes_the_whole_venue_leg__(evidence):
    """On a hedging account the reversal's per-leg close takes the held execution too.

    The held order's leg holds 0.4 at the venue, the book 0.2. A per-leg
    close of the booked 0.2 would leave 0.2 of that leg as a separate venue
    long next to the new short. The reversal waits instead; once the evidence
    settles, its close takes the whole 0.4 leg and the short opens (-1.0).
    Over an expired hold the engine closes the venue legs it reads (the whole
    0.4) and the short never opens.
    """
    from pynecore.core.broker.models import LegType
    broker, engine, intent = _held_close_setup(hedging=True)
    requests = _held_close_requests('reverse', intent, 0.2)
    engine._diff_and_dispatch(requests)
    assert broker.closed_legs == [] and broker.placed_legs == []

    if evidence == 'settled':
        engine._route_event(_late_fill(0.2))
        engine._diff_and_dispatch(requests)
        assert broker.closed_legs == [('L1', pytest.approx(0.4))]
        close_key = next(key for key in engine._envelopes
                         if key.startswith('__pyne_reversal_close__'))
        engine._route_event(dataclasses.replace(
            _reversal_fill('xchg-close-L1', close_key, 'sell', 0.4, 'c-1',
                           leg_type=LegType.CLOSE), from_entry=close_key))
        assert engine._position.size == pytest.approx(0.0)
        engine._diff_and_dispatch(requests)
        assert broker.placed_legs == [pytest.approx(1.0)]
        engine._route_event(_reversal_fill('xchg-short', 'short', 'sell', 1.0, 's-1'))
        assert engine._position.size == pytest.approx(-1.0)
        assert broker.venue == pytest.approx(-1.0)
        return

    _expire(engine)
    engine._diff_and_dispatch(requests)
    assert broker.closed_legs == [('L1', pytest.approx(0.4))]
    assert broker.venue == pytest.approx(0.0)
    marker = engine._held_execution_close
    assert marker is not None
    engine._route_event(dataclasses.replace(
        _reversal_fill('xchg-close-L1', marker.pine_ids[0], 'sell', 0.4, 'c-1',
                       leg_type=LegType.CLOSE), from_entry=marker.pine_ids[0]))
    engine._route_event(_late_fill(0.2))
    assert engine._position.size == pytest.approx(0.0)
    assert not engine._entry_execution_unresolved('parent')
    engine._diff_and_dispatch(requests)
    assert broker.placed_legs == []
    assert engine.quarantined


# === The bot's own recovery of a held entry's execution =======================


def __test_an_expired_awaiting_hold_is_booked_from_the_venues_executions__():
    """The fill never came: the bot reads the order's executions and books the missing one.

    The book holds 0.2 of the 0.4 the venue reported. The venue's executions
    are the stream's own fills: the booked one is taken once, the missing
    one is booked at its own price, the hold ends, and the quarantine ends by
    itself once the venue holds what the book holds. Nothing waits for a human.
    """
    broker, engine, _intent = _held_close_setup()
    _expire(engine)
    now = int(time.time() * 1000)
    fills = (_ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1'),
             dataclasses.replace(_late_fill(0.2), fill_price=100.9))
    broker.executions = [OrderExecution(order=_venue_parent(OrderStatus.CANCELLED, 0.4),
                                        fills=fills)]

    _recover(engine, now)

    assert broker.execution_reads == [('xchg-parent', None)]
    assert engine._position.size == pytest.approx(0.4)
    assert sorted(t.entry_price for t in engine._position.open_trades) == [100.0, 100.9]
    assert not engine._entry_execution_unresolved('parent')
    assert not engine.quarantined
    assert engine.quarantine_kind is None


@pytest.mark.parametrize('fee_reported', [True, False])
def __test_an_expired_unknown_hold_is_booked_from_the_venues_totals__(fee_reported, caplog):
    """The venue never said what the order executed: its totals are booked, exactly once.

    Nothing of the order is booked, so the venue's average is the price of
    the whole execution and its cumulative fee its commission; a fee the
    venue does not report is booked as none and said so. A later stream fill
    of the same execution, under its own fill id, is taken without booking
    it again.
    """
    broker, engine, _intent = _held_close_setup('held')
    _expire(engine)
    broker.executions = [OrderExecution(order=_venue_parent(OrderStatus.CANCELLED, 0.4),
                                        fee_reported=fee_reported)]

    _recover(engine, int(time.time() * 1000))

    assert engine._position.size == pytest.approx(0.4)
    (trade,) = engine._position.open_trades
    assert trade.entry_price == pytest.approx(100.5)
    assert trade.commission == pytest.approx(0.04 if fee_reported else 0.0)
    assert ('unreported' in caplog.text) is (not fee_reported)
    assert not engine._entry_execution_unresolved('parent')
    assert not engine.quarantined

    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                        fill_id='stream-1'))
    assert engine._position.size == pytest.approx(0.4)


def __test_a_partly_booked_order_is_never_booked_from_its_totals__():
    """The average alone does not give the price of the unbooked rest: nothing is invented.

    The book holds 0.2 of the order, the venue keeps only its totals. Nothing
    is booked, the quarantine stands and the bot asks again after its backoff
    (the plugin owes the executions); once the venue returns them the gap is
    booked and the quarantine ends.
    """
    broker, engine, _intent = _held_close_setup()
    _expire(engine)
    now = int(time.time() * 1000)
    broker.executions = [OrderExecution(order=_venue_parent(OrderStatus.CANCELLED, 0.4))]

    _recover(engine, now)
    assert engine._position.size == pytest.approx(0.2)
    assert engine.quarantined

    _recover(engine, now + 1000)
    assert len(broker.execution_reads) == 1, "the backoff holds the next read"

    broker.executions = [OrderExecution(
        order=_venue_parent(OrderStatus.CANCELLED, 0.4),
        fills=(_ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1'),
               _late_fill(0.2)))]
    _recover(engine, now + 6000)
    assert len(broker.execution_reads) == 2
    assert engine._position.size == pytest.approx(0.4)
    assert not engine.quarantined


@pytest.mark.parametrize('answer', ['zero_executed', 'no_such_order'])
def __test_an_order_the_venue_shows_unexecuted_releases_the_held_entry__(answer):
    """The venue proves nothing executed: the entry is released by the bot itself.

    The venue's order history shows zero executed (or no such order at
    all), so the hold ends as unexecuted, and with the venue flat the
    quarantine ends.
    """
    broker, engine, _intent = _held_close_setup('held')
    broker.legs = {}
    _expire(engine)
    order = _venue_parent(OrderStatus.CANCELLED, 0.0) if answer == 'zero_executed' else None
    broker.executions = [OrderExecution(order=order)]

    _recover(engine, int(time.time() * 1000))

    assert engine._position.size == pytest.approx(0.0)
    assert not engine._entry_execution_unresolved('parent')
    assert not engine.quarantined


def __test_the_recovery_reads_the_venue_with_a_capped_backoff_and_no_deadline__(caplog):
    """A venue that cannot answer is asked again, never in a tight loop and never given up.

    A failing read is logged once per situation; a failing read and a
    ``None`` answer are asked again after a doubling delay capped at a few
    minutes, also hours later.
    """
    broker, engine, _intent = _held_close_setup('held')
    _expire(engine)
    now = int(time.time() * 1000)
    broker.executions = [ConnectionError('venue down'), None, ConnectionError('venue down')]
    for step in range(3):
        engine._recover_held_executions(now_ms=now + step)
    assert len(broker.execution_reads) == 1
    assert caplog.text.count("reading its execution from the venue failed") == 1

    delays = []
    at = now
    for _read in range(12):
        state = engine._venue_recoveries['order:xchg-parent']
        delays.append((state.next_ms - at) / 1000.0)
        at = state.next_ms
        engine._recover_held_executions(now_ms=at)
    assert delays[0] == pytest.approx(_VENUE_RECOVERY_FIRST_S)
    assert all(later >= earlier for earlier, later in zip(delays, delays[1:]))
    assert max(delays) == pytest.approx(_VENUE_RECOVERY_CAP_S)
    assert len(broker.execution_reads) == 13
    assert engine.quarantined and engine._entry_execution_unresolved('parent')


def __test_a_restart_during_the_recovery_reads_the_venue_again_and_books_once__(tmp_path):
    """The process stops while the venue cannot answer; the next one recovers by itself.

    The expired hold survives the restart, the restarted bot reads the
    venue at once, books the totals and ends its quarantine. A stream fill
    of the same execution delivered after a second restart is taken once:
    what the totals booked is kept with the book.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        broker = _HeldCloseBroker()
        broker.hold(0.4)
        broker.executions = [ConnectionError('venue down')]
        engine = _mk_engine(broker, store_ctx=ctx)
        _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        _expire(engine)
        _recover(engine, int(time.time() * 1000))
        assert engine._position.size == pytest.approx(0.0) and engine.quarantined
        engine._flush_owed_store_writes()
        ctx.close()

        ctx2 = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        broker2 = _HeldCloseBroker()
        broker2.hold(0.4)
        broker2.executions = [OrderExecution(order=_venue_parent(OrderStatus.CANCELLED, 0.4))]
        engine2 = _mk_engine(broker2, store_ctx=ctx2)
        engine2._current_bar_ts_ms = BAR_TS
        assert engine2._entry_execution_unresolved('parent')
        _expire(engine2)
        _recover(engine2, int(time.time() * 1000))
        assert broker2.execution_reads == [('xchg-parent', None)]
        assert engine2._position.size == pytest.approx(0.4)
        assert not engine2._entry_execution_unresolved('parent')
        assert not engine2.quarantined
        engine2._persist_entry_book()
        engine2._flush_owed_store_writes()
        snapshot = engine2._position.entry_book_snapshot()
        assert [record['qty'] for record in snapshot['recovered_executions']] == [0.4]
        ctx2.close()


def __test_a_failed_audit_write_never_stops_the_recovery__(tmp_path):
    """The recovery's audit row is not part of the booking: a store that refuses it is logged."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        broker = _HeldCloseBroker()
        broker.hold(0.4)
        broker.executions = [OrderExecution(order=_venue_parent(OrderStatus.CANCELLED, 0.4))]
        engine = _mk_engine(broker, store_ctx=ctx)
        _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._route_event(_ct_unknown_execution(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None)))
        _expire(engine)

        def refuse(*_args, **_kwargs):
            raise sqlite3.OperationalError("disk I/O error")

        ctx.log_event = refuse  # type: ignore[method-assign]
        _recover(engine, int(time.time() * 1000))
        assert engine._position.size == pytest.approx(0.4)
        assert not engine._entry_execution_unresolved('parent')
        ctx.close()


def __test_a_venue_close_over_an_expired_hold_then_the_recovery_ends_the_quarantine__():
    """The strategy reversed over the expired hold: the venue close, then the bot's own recovery.

    The venue close flattened the venue and its excess waits for the held
    order's execution; the recovery books that execution, which the excess
    closes at the venue close's price. The book never went short, the
    reversal's new side did not open while the cause stood, and the
    quarantine ends by itself with the book and the venue flat.
    """
    broker, engine, intent = _held_close_setup('held')
    _expire(engine)
    engine._diff_and_dispatch(_held_close_requests('reverse', intent, 0.0))
    (_kind, close), = broker.placed
    engine._route_event(_reversal_fill('xchg-close', close.pine_id, 'sell', 0.4, 'c-1',
                                       leg_type=LegType.CLOSE))
    assert engine._position.size == pytest.approx(0.0)
    broker.executions = [OrderExecution(order=_venue_parent(OrderStatus.CANCELLED, 0.4))]

    _recover(engine, int(time.time() * 1000))

    assert engine._position.size == pytest.approx(0.0)
    assert not engine._entry_execution_unresolved('parent')
    assert engine._held_execution_close is None
    assert not engine.quarantined
    assert [kind for kind, _placed in broker.placed] == ['close']


def __test_a_waited_price_reversal_is_sized_from_the_true_book_without_a_reissue__():
    """A limit reversal created over the booked 0.2 goes out closing the whole 0.4.

    The strategy sized it 1.2 (flip 0.2) and does not issue it again. Once
    the held execution is booked, the order goes out as 1.4 (flip 0.4), and an
    amend of its level keeps that flip.
    """
    broker, engine, intent = _held_close_setup()
    stale = _held_close_requests('limit_reverse', intent, 0.2)
    engine._diff_and_dispatch(stale)
    assert broker.placed == []
    engine._route_event(_late_fill(0.2))
    assert engine._position.size == pytest.approx(0.4)

    engine._diff_and_dispatch(stale)
    (kind, placed), = broker.placed
    assert kind == 'entry' and placed.qty == pytest.approx(1.4)
    assert engine._active_intents['short'].qty == pytest.approx(1.2)

    moved = [stale[0], dataclasses.replace(stale[1], limit=102.0)]
    resized = engine._resize_waited_dispatch(moved[1])
    assert resized.qty == pytest.approx(1.4) and resized.flip_qty == pytest.approx(0.4)


def __test_a_waited_close_all_closes_the_true_position__():
    """A close_all the strategy sized from the booked 0.2 closes the whole 0.4 once it goes out."""
    broker, engine, intent = _held_close_setup()
    stale = _held_close_requests('close_all', intent, 0.2)
    engine._diff_and_dispatch(stale)
    assert broker.placed == []
    engine._route_event(_late_fill(0.2))

    engine._diff_and_dispatch(stale)
    (kind, placed), = broker.placed
    assert kind == 'close' and placed.pine_id == '' and placed.qty == pytest.approx(0.4)


@pytest.mark.parametrize('held_side', ['buy', 'sell'])
def __test_an_unbooked_held_execution_never_masks_an_external_reduction__(held_side):
    """The venue holds the reported unbooked execution too: a real shrink is still seen.

    The book holds 0.2 of a long entry the venue reported 0.4 executed of. A
    venue of 0.3 is an external reduction of 0.1, not "more than the book".
    A held entry on the other side could explain a lower venue by itself:
    nothing is judged while it stands.
    """
    broker, engine, _intent = _held_close_setup()
    (_key, hold), = engine._fill_evidence_awaiting_execution.values()
    hold.side = held_side
    venue = ExchangePosition(symbol=SYMBOL, side='long', size=0.3, entry_price=100.0,
                             unrealized_pnl=0.0, liquidation_price=None, leverage=1.0,
                             margin_mode='cross')
    expected = 0.1 if held_side == 'buy' else 0.0
    assert engine._external_shrink_delta(venue) == pytest.approx(expected)


@pytest.mark.parametrize(('answer', 'expected', 'fraction'), [
    ('no_such_order', 'refused', 0.0),
    ('zero', 'refused', 0.0),
    ('full', 'sent', 0.0),
    ('part', 'partial', 0.25),
    ('working', 'working', 0.0),
    ('cannot_tell', None, 0.0),
])
def __test_a_close_no_record_settles_is_settled_from_the_venues_order_history__(
        answer, expected, fraction):
    """The bot reads a held partial-bracket close by its client order id instead of asking a human."""
    broker = _HeldCloseBroker()
    engine = _mk_engine(broker)

    def order(status, filled):
        return ExchangeOrder(
            id='xchg-c', symbol=SYMBOL, side='sell', order_type=OrderType.MARKET, qty=0.4,
            filled_qty=filled, remaining_qty=round(0.4 - filled, 12), price=None,
            stop_price=None, average_fill_price=100.0 if filled else None, status=status,
            timestamp=BAR_TS / 1000.0, fee=0.0, fee_currency='USDT')

    broker.executions = [{
        'no_such_order': OrderExecution(order=None),
        'zero': OrderExecution(order=order(OrderStatus.CANCELLED, 0.0)),
        'full': OrderExecution(order=order(OrderStatus.FILLED, 0.4)),
        'part': OrderExecution(order=order(OrderStatus.CANCELLED, 0.1)),
        'working': OrderExecution(order=order(OrderStatus.OPEN, 0.0)),
        'cannot_tell': None,
    }[answer]]
    evidence = engine._venue_close_outcome('close-coid')
    assert broker.execution_reads == [(None, 'close-coid')]
    if expected is None:
        assert evidence is None
        return
    assert evidence is not None and evidence.outcome == expected
    assert evidence.executed_fraction == pytest.approx(fraction)
    assert engine._venue_close_outcome('close-coid') is None, "the backoff holds the next read"


# === The fan's unsettled leg send, settled in this process ======================


def __test_a_held_fan_close_runs_the_leg_settlement_in_process_after_its_window__():
    """No restart and no operator: the bot settles the fan's unsettled leg send itself.

    The emulator's leg settlement runs first after the settle window (a send
    still in flight lands first), then with the backoff; a settlement that
    could not complete is tried again; nothing runs while the venue writes are
    blocked.
    """
    broker = _HeldCloseBroker(hedging=True)
    engine = _mk_engine(broker)
    calls: list[int] = []
    answers = [False, True]

    async def settle(port):
        calls.append(1)
        return answers.pop(0)

    engine._one_way_emulator.settle_pending_close_legs = settle  # type: ignore[method-assign]
    now = int(time.time() * 1000)
    engine._replay_held_fan_close('close-1', broker)
    assert calls == []
    state = engine._venue_recoveries['fanreplay:close-1']
    assert state.next_ms >= now + 60_000

    state.next_ms = 0
    engine._replay_held_fan_close('close-1', broker)
    assert calls == [1]
    engine._replay_held_fan_close('close-1', broker)
    assert calls == [1], "the backoff holds the next settlement"

    engine.record_quarantine('someone moved the stop', kind=QuarantineKind.EXTERNAL_INTERVENTION)
    state.next_ms = 0
    engine._replay_held_fan_close('close-1', broker)
    assert calls == [1], "no settlement sends while the venue writes are blocked"


@pytest.mark.parametrize('answer', [
    'fills_above_filled', 'fills_below_filled', 'other_order', 'filled_above_qty',
    'fill_without_id', 'executions_of_no_order',
])
def __test_an_execution_record_that_breaks_the_contract_books_nothing__(answer, caplog):
    """A record whose figures do not add up is refused: nothing booked, the quarantine stands.

    Every figure is in the journal unit. The bot asks again after its
    backoff; once the plugin answers consistently the gap is booked.
    """
    broker, engine, _intent = _held_close_setup()
    _expire(engine)
    stream_fill = _ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1')
    late = _late_fill(0.2)
    order = _venue_parent(OrderStatus.CANCELLED, 0.4)
    bad = {
        'fills_above_filled': OrderExecution(order=order, fills=(stream_fill, late, _late_fill(
            0.2, fill_id='x-3'))),
        'fills_below_filled': OrderExecution(order=order, fills=(late,)),
        'other_order': OrderExecution(order=dataclasses.replace(order, id='xchg-other'),
                                      fills=(stream_fill, late)),
        'filled_above_qty': OrderExecution(order=dataclasses.replace(order, filled_qty=1.5)),
        'fill_without_id': OrderExecution(order=order, fills=(
            stream_fill, dataclasses.replace(late, fill_id=None))),
        'executions_of_no_order': OrderExecution(order=None, fills=(late,)),
    }[answer]
    broker.executions = [bad, OrderExecution(order=order, fills=(stream_fill, late))]
    now = int(time.time() * 1000)

    _recover(engine, now)
    assert engine._position.size == pytest.approx(0.2)
    assert engine.quarantined
    assert 'breaks the BrokerPlugin.fetch_order_execution contract' in caplog.text

    _recover(engine, now + int(_VENUE_RECOVERY_FIRST_S * 1000))
    assert engine._position.size == pytest.approx(0.4)
    assert not engine.quarantined
