"""
One-way emulator: the stop a market entry carries, on its own leg and on a residual
"""
from dataclasses import replace

import pytest

from pynecore.core.broker.attached_stop import ATTACHED_STOP_REPLACED, mark_attached_stop
from pynecore.core.broker.models import AttachedStop, DispatchEnvelope, EntryIntent
from pynecore.core.broker.one_way_emulator import OneWayEmulator
from pynecore.core.broker.store_helpers import ENTRY_KIND_POSITION, create_entry_order_row

from ._one_way_harness import (
    _amended_levels,
    _entry_env,
    _exit_env,
    _FakePort,
    _leg,
    _make_store,
    _run,
)

STOP = AttachedStop(exit_id="X", level=1.00, reference=1.10)


def _carrying(side: str, qty: float) -> DispatchEnvelope:
    envelope = _entry_env(side, qty)
    assert isinstance(envelope.intent, EntryIntent)
    return replace(envelope, intent=replace(envelope.intent, attached_stop=STOP))


class _RecordingPort(_FakePort):
    """A port that keeps the attached stop of every leg it was asked to open."""

    def __init__(self, legs) -> None:
        super().__init__(legs)
        self.stops: list[AttachedStop | None] = []

    async def place_leg(self, envelope, qty):
        assert isinstance(envelope.intent, EntryIntent)
        self.stops.append(envelope.intent.attached_stop)
        return await super().place_leg(envelope, qty)


def __test_an_add_opens_its_leg_with_the_attached_stop_and_a_residual_without__():
    """Only a plain open may carry the stop: a refused residual would lose the entry."""
    port = _RecordingPort([_leg("10", "buy", 1.0)])
    _run(OneWayEmulator(store_ctx=None).run_reversal(_carrying("buy", 1.0), port))
    assert port.stops == [STOP]

    port = _RecordingPort([_leg("20", "sell", 2.0)])
    port.closes_execute = True
    _run(OneWayEmulator(store_ctx=None).run_reversal(_carrying("buy", 3.0), port))
    assert port.placed == [("EURUSD", 1.0)]
    assert port.stops == [None]


@pytest.mark.parametrize("entry_id, replaced, cleared", [
    pytest.param("Long", False, True, id='own_leg'),
    pytest.param(None, False, True, id='unattributed_leg'),
    pytest.param("Other", False, False, id='leg_of_another_entry'),
    pytest.param("Long", True, False, id='stop_already_replaced'),
])
def __test_a_leg_going_under_the_software_guard_loses_its_attached_stop__(
        tmp_path, entry_id, replaced, cleared):
    """A partly offset leg may keep no whole-leg stop, the one its entry carried included."""
    store, ctx = _make_store(tmp_path)
    create_entry_order_row(
        ctx, coid="entry", symbol="EURUSD", side="buy", qty=1.0, intent_key="Long",
        pine_entry_id="Long", kind=ENTRY_KIND_POSITION, order_type="market", attached_stop=STOP)
    ctx.set_filled("entry", 1.0)
    if replaced:
        row = ctx.get_order("entry")
        assert row is not None
        mark_attached_stop(ctx, row, ATTACHED_STOP_REPLACED)
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0, entry_id=entry_id),
                      _leg("20", "sell", 0.4, open_time=1.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    exit_env = _exit_env("X", entry_id or "Long", qty=0.6, sl=1.00)
    _run(eng.run_exit_bracket(exit_env, port))
    assert eng.has_software_guards()
    assert _amended_levels(port) == ([("10", None, None)] if cleared else [])
    store.close()
