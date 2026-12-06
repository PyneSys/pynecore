"""
Entry-block causes of the quarantine latch

Every entry-block cause ends by its own producer, and the latch ends with
the last one in the same process.
"""
import dataclasses
import time

import pytest

from pynecore import lib
from pynecore.core.broker.models import (
    BrokerEvent,
    EntryIntent,
    LegType,
    OrderType,
    QuarantineEndedEvent,
    QuarantineKind,
)
from types import SimpleNamespace

from ..t30_sync_engine._cancel_tentative_harness import (
    _ct_order_event,
    _HeldCloseBroker,
    _mk_engine,
    _MockBroker,
    _reversal_fill,
    _seed_parent_intent_and_leg,
    SYMBOL,
)


@pytest.fixture(autouse=True)
def _stub_script():
    prev = lib._script
    lib._script = SimpleNamespace(initial_capital=1_000_000.0)
    try:
        yield
    finally:
        lib._script = prev


def __test_an_entry_block_ends_with_its_last_cause_and_never_on_its_own_otherwise__():
    """Each cause ends by its producer; the latch ends with the last one, in this process.

    A cause-less request is refused and latches nothing (nothing could ever
    end it), and an external-intervention latch never ends by the bot,
    whatever its entry-block causes do.
    """
    events: list[BrokerEvent] = []
    engine = _mk_engine(_MockBroker(), events)
    engine.record_quarantine('first', cause='a')
    engine.record_quarantine('second', cause='b')
    assert engine.end_quarantine_cause('a', 'gone') is False
    assert engine.quarantined
    assert engine.end_quarantine_cause('missing', 'gone') is False
    assert engine.end_quarantine_cause('b', 'gone') is True
    assert not engine.quarantined and engine.quarantine_id is None
    assert [type(event) for event in events if isinstance(event, QuarantineEndedEvent)] == [
        QuarantineEndedEvent]

    with pytest.raises(ValueError, match='needs a cause'):
        engine.record_quarantine('plugin latch without a cause')
    assert not engine.quarantined and engine._entry_block_causes == {}
    engine.record_quarantine('third', cause='c')
    assert engine.end_quarantine_cause('c', 'gone') is True
    assert not engine.quarantined

    engine2 = _mk_engine(_MockBroker())
    engine2.record_quarantine('own trouble', cause='d')
    engine2.record_quarantine('someone moved the stop', kind=QuarantineKind.EXTERNAL_INTERVENTION)
    assert engine2.end_quarantine_cause('d', 'gone') is False
    assert engine2.quarantine_kind is QuarantineKind.EXTERNAL_INTERVENTION


def __test_an_ended_entry_block_lets_the_next_entry_out__():
    """Once the bot ended its quarantine the strategy's next entry is dispatched."""
    broker = _HeldCloseBroker()
    engine = _mk_engine(broker)
    engine.record_quarantine('close_rejected_repeatedly', cause='close_rejected:x')
    entry = EntryIntent(pine_id='long', symbol=SYMBOL, side='buy', qty=1.0,
                        order_type=OrderType.MARKET)
    engine._diff_and_dispatch([entry])
    assert broker.placed == []
    engine._resolve_entry_block_causes(now_ms=int(time.time() * 1000))
    assert not engine.quarantined
    engine._diff_and_dispatch([dataclasses.replace(entry, pine_id='long2')])
    assert [kind for kind, _placed in broker.placed] == ['entry']


def __test_a_protective_exit_cause_ends_once_the_unprotected_position_is_closed__():
    """The venue refused to protect entry L; the cause ends once nothing of L is open."""
    broker = _HeldCloseBroker()
    engine = _mk_engine(broker)
    _seed_parent_intent_and_leg(engine, with_leg=False)
    engine._route_event(_ct_order_event('partial', filled_qty=0.5, fill_qty=0.5,
                                        fill_id='x-1'))
    engine.record_quarantine('protective_exit_rejected', cause='protective_exit_rejected:parent')
    engine._resolve_entry_block_causes(now_ms=int(time.time() * 1000))
    assert engine.quarantined
    engine._position.record_fill(_reversal_fill('xchg-c', 'c', 'sell', 0.5, 'c-1',
                                                leg_type=LegType.CLOSE))
    assert not any(b.entry_id == 'parent' for b in engine._position.bindings)
    engine._resolve_entry_block_causes(now_ms=int(time.time() * 1000))
    assert not engine.quarantined
