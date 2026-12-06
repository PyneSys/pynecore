"""
Quarantine latch: entry block, external intervention, booking under latch
"""
import threading

import pytest

from pynecore.core.broker.exceptions import UnexpectedCancelError, VenueWritesQuarantinedError
from pynecore.core.broker.sync_engine import _CancelTentativeMeta
from pynecore.core.broker.models import BrokerEvent, QuarantineEnteredEvent, QuarantineKind
from pynecore.lib.strategy import oca as _oca

from ._harness import (
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _long_trade,
    _mk_engine_with_policy,
    _oca_entry,
    _mk_engine_with_sink,
    _mk_bracket_with_inflight_close,
    _reduce_only_cancel_event,
    _cancelled_event,
)


# === Quarantine ===


def __test_quarantine_blocks_new_entry_but_sync_keeps_running__():
    """Quarantine drops new entry dispatch while ``sync`` itself keeps running.

    The process stays alive, unlike the halt latch.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    engine.record_quarantine("external cancel detected", cause="test")
    assert engine.quarantined is True

    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)  # must not raise

    assert b.entry_calls == []
    assert "L" not in engine.active_intents
    assert "L" not in engine.order_mapping
    # The signal is dropped, not queued: a later sync of the same signal
    # is blocked again without any broker call.
    engine.sync(BAR_TS)
    assert b.entry_calls == []


def __test_quarantine_allows_exit_close_and_cancel__():
    """Risk-reducing exits, closes and cancels reach the broker under quarantine."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    # A resting entry placed BEFORE the quarantine.
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    engine.record_quarantine("external cancel detected", cause="test")

    # Protective exit for an open trade dispatches.
    pos.size = 1.0
    pos.sign = 1.0
    pos.open_trades.append(_long_trade("L", 1.0))
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    assert len(b.exit_calls) == 1

    # Cancelling the resting entry dispatches too (risk-reducing).
    del pos.entry_orders["L"]
    engine.sync(BAR_TS)
    assert len(b.cancel_calls) == 1


def __test_quarantine_blocks_entry_modify_and_keeps_old_intent__():
    """An entry amend under quarantine makes no broker call and keeps the old intent.

    An entry amend under quarantine makes no broker call and keeps the OLD intent active,
    staying in sync with the still-resting order.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    engine.record_quarantine("external cancel detected", cause="test")
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_500.0)
    engine.sync(BAR_TS)

    assert b.modify_entry_calls == []
    assert engine.active_intents["L"].limit == 50_000.0


def __test_record_quarantine_is_idempotent_and_emits_once__():
    """The latch emits exactly one ``QuarantineEnteredEvent``."""
    b = MockBroker()
    events: list[BrokerEvent] = []
    engine, _pos = _mk_engine_with_sink(b, events)
    engine.record_quarantine("first reason", {'origin': 'test'}, cause="first")
    engine.record_quarantine("second reason", cause="second")

    entered = [e for e in events if isinstance(e, QuarantineEnteredEvent)]
    assert len(entered) == 1
    assert entered[0].reason == "first reason"
    assert entered[0].context == {'origin': 'test'}
    assert engine.quarantined is True


def __test_record_quarantine_concurrent_callers_latch_once__():
    """Concurrent quarantine latch attempts latch and emit exactly once.

    Concurrent latch attempts (the sink is called from the broker event-loop thread while
    the main thread reads the gates) latch and emit exactly once, and the winner's
    reason/context are internally consistent.
    """
    b = MockBroker()
    events: list[BrokerEvent] = []
    engine, _pos = _mk_engine_with_sink(b, events)
    n = 8
    barrier = threading.Barrier(n)

    def _caller(i: int) -> None:
        barrier.wait()
        engine.record_quarantine(f"reason-{i}", {'origin': i}, cause=f"cause-{i}")

    threads = [threading.Thread(target=_caller, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    entered = [e for e in events if isinstance(e, QuarantineEnteredEvent)]
    assert len(entered) == 1
    assert engine.quarantined is True
    # The emitted event carries the SAME winner's reason/context the latch
    # holds — never a mix of two callers.
    winner = entered[0].reason.removeprefix("reason-")
    assert entered[0].context == {'origin': int(winner)}


# --- External-intervention quarantine -------------------------------------------


def _venue_write_counts(b: MockBroker) -> tuple[int, ...]:
    return (
        len(b.entry_calls), len(b.exit_calls), len(b.close_calls),
        len(b.cancel_calls), len(b.modify_entry_calls), len(b.modify_exit_calls),
    )


def __test_an_operator_cancel_quarantines_and_the_bot_never_rebuilds_the_leg__():
    """An operator deleting the bot's TP leaves the venue exactly as they left it.

    The unexpected-cancel teardown drops the exit's tracking but Pine still
    declares the exit; with an entry-only quarantine the next sync re-dispatched
    the deleted leg. The operator's change must stand: no write of any kind.
    """
    b = MockBroker()
    engine, pos, tp_id = _mk_bracket_with_inflight_close(b)
    engine._active_intents.pop("L", None)
    before = _venue_write_counts(b)

    engine._route_event(_reduce_only_cancel_event(tp_id))

    assert engine.quarantine_kind is QuarantineKind.EXTERNAL_INTERVENTION
    assert engine.venue_writes_blocked
    assert ("TP", "L") in pos.exit_orders, "Pine still declares the deleted exit"
    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    reads_before = b.get_position_calls
    for i in range(3):
        engine.sync(BAR_TS + (i + 1) * 60_000)
    engine.reconcile()
    assert _venue_write_counts(b) == before
    assert b.get_position_calls == reads_before, "no reconcile repair under the latch"


def __test_an_event_drained_under_the_latch_is_booked_without_its_follow_up_write__():
    """A fill that arrives during the quarantine is booked; nothing is dispatched for it."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    before = _venue_write_counts(b)
    engine.record_quarantine("operator edit", kind=QuarantineKind.EXTERNAL_INTERVENTION)

    engine.on_order_event(_fill_event("buy", 1.0, 50_000.0, pine_id="L"))
    engine.sync(BAR_TS + 60_000)

    assert pos.size == 1.0
    assert _venue_write_counts(b) == before


def __test_a_cancel_tentative_oca_entry_filling_under_the_latch_is_booked__():
    """The OCA sibling cancel the late fill triggers is refused, the fill is still booked.

    The cancel-tentative restore runs the OCA cascade BEFORE ``record_fill``;
    a refused sibling cancel there must not drop the fill on the floor.
    """
    b = MockBroker()
    engine, pos = _mk_engine_with_policy(b)
    pos.entry_orders["A"] = _oca_entry(
        "A", 1.0, oca_name="G", oca_type=_oca.cancel, limit=50_000.0,
    )
    pos.entry_orders["B"] = _oca_entry(
        "B", 1.0, oca_name="G", oca_type=_oca.cancel, limit=49_000.0,
    )
    engine.sync(BAR_TS)
    engine._cancel_disposition_pending["A"] = _CancelTentativeMeta(  # noqa
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    before = _venue_write_counts(b)
    engine.record_quarantine("operator edit", kind=QuarantineKind.EXTERNAL_INTERVENTION)

    engine.on_order_event(_fill_event(
        "buy", 1.0, 50_000.0, pine_id="A", xchg_id=engine.order_mapping["A"][0],
    ))
    engine.sync(BAR_TS + 60_000)

    assert pos.size == 1.0
    assert "A" not in engine._cancel_disposition_pending  # noqa
    assert _venue_write_counts(b) == before


def __test_every_write_runner_refuses_and_closes_the_coroutine_under_the_latch__():
    """Under an external-intervention latch every write runner refuses and closes its coroutine."""
    b = MockBroker()
    engine, _pos = _mk_engine(b)
    engine.record_quarantine("operator edit", kind=QuarantineKind.EXTERNAL_INTERVENTION)
    sent: list[str] = []

    async def _write(name: str) -> None:
        sent.append(name)

    runners = (engine._run_async, engine._run_async_write, engine._run_async_recovery)  # noqa
    for runner in runners:
        coro = _write(runner.__name__)
        with pytest.raises(VenueWritesQuarantinedError):
            runner(coro)
        assert coro.cr_frame is None, "the refused coroutine is closed, not leaked"
    assert sent == []


def __test_an_entry_block_escalates_on_the_same_id_and_never_downgrades__():
    """An entry block escalates to an intervention on the same id and never downgrades.

    Each kind is announced once with a :class:`QuarantineEnteredEvent` carrying the same
    quarantine id.
    """
    b = MockBroker()
    events: list[BrokerEvent] = []
    engine, _pos = _mk_engine(b)
    engine._broker_event_sink = events.append  # noqa

    engine.record_quarantine("close_rejected_repeatedly", cause="close_rejected:L")
    first_id = engine.quarantine_id
    assert engine.quarantined and not engine.venue_writes_blocked

    engine.record_quarantine("operator edit", kind=QuarantineKind.EXTERNAL_INTERVENTION)
    assert engine.quarantine_id == first_id
    assert engine.venue_writes_blocked

    engine.record_quarantine("protective_exit_rejected", cause="protective_exit_rejected:L")
    assert engine.quarantine_kind is QuarantineKind.EXTERNAL_INTERVENTION
    entered = [e for e in events if isinstance(e, QuarantineEnteredEvent)]
    assert [e.kind for e in entered] == [
        QuarantineKind.ENTRY_BLOCK, QuarantineKind.EXTERNAL_INTERVENTION,
    ]
    assert {e.quarantine_id for e in entered} == {first_id}


def __test_an_entry_block_quarantine_keeps_protection_running__():
    """A venue-trouble quarantine blocks new exposure only; exits still go out."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine.on_order_event(_fill_event("buy", 1.0, 50_000.0, pine_id="L"))
    engine.sync(BAR_TS + 60_000)
    engine.record_quarantine("close_rejected_repeatedly", cause="close_rejected:L")
    entries_before = len(b.entry_calls)

    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS + 120_000)

    assert len(b.entry_calls) == entries_before
    assert len(b.exit_calls) == 1


def _external_cancel_then_fill_queued(b):
    """Resting entries L and L2; the venue queues an external cancel of L, then L2's fill."""
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.entry_orders["L2"] = _entry_order("L2", 1.0, limit=49_000.0)
    engine.sync(BAR_TS)
    deal_l = engine.order_mapping["L"][0]
    deal_l2 = engine.order_mapping["L2"][0]
    engine.on_order_event(_cancelled_event(deal_l, pine_id="L"))
    engine.on_order_event(_fill_event('buy', 1.0, 49_000.0, pine_id="L2", xchg_id=deal_l2))
    return engine, pos


@pytest.mark.parametrize('pre_latched', [
    pytest.param(False, id='latched_by_the_cancel'),
    pytest.param(True, id='latch_already_held'),
])
def __test_an_external_cancel_mid_batch_books_the_rest_of_the_batch__(pre_latched):
    """The fill queued behind an external cancel is booked in the same drain.

    The cancel latches the external-intervention quarantine and the drain
    goes on: the fill behind it is booked once, with no venue write. When the
    latch is already held, the external cancel met while booking does not end
    the drain either.
    """
    b = MockBroker()
    engine, pos = _external_cancel_then_fill_queued(b)
    writes_before = (len(b.entry_calls), len(b.exit_calls), len(b.close_calls),
                     len(b.cancel_calls))
    if pre_latched:
        engine._quarantine_intervention(  # type: ignore[attr-defined]
            UnexpectedCancelError("position closed by someone else"))

    engine.apply_async_events()

    assert engine.quarantine_kind is QuarantineKind.EXTERNAL_INTERVENTION
    assert pos.size == 1.0
    assert "L" not in engine.order_mapping
    assert (len(b.entry_calls), len(b.exit_calls), len(b.close_calls),
            len(b.cancel_calls)) == writes_before
    engine.apply_async_events()
    assert pos.size == 1.0
