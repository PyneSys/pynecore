"""
One-way emulator: one write per leg and its settlement

An unsettled bracket write holds every different write on the leg, the
settle pass judges each write once and re-sends a lost one, and a reused
leg id never inherits an earlier position's protection.
"""
import asyncio
import sqlite3

import pytest

from pynecore.core.broker.exceptions import (
    ExchangeConnectionError,
    ExchangeOrderRejectedError,
    OrderDispositionUnknownError,
)
from pynecore.core.broker.models import PositionLeg
import pynecore.core.broker.one_way_emulator as one_way_emulator_module
from pynecore.core.broker.one_way_emulator import UNSETTLED_WRITE_WINDOW_S, LegSettleResult
from pynecore.core.broker.store_helpers import EXTRAS_KEY_BRACKET_OWN_LEG_ID

from ._one_way_harness import (
    _amended_levels,
    _cancel_env,
    _capture_warnings,
    _close_env,
    _dispatched,
    _exit_env,
    _FakePort,
    _leg,
    _run,
)


# === One write per leg: an unsettled write holds every different write ===

class _GatedPort(_FakePort):
    """A port whose amend of ``gated_leg`` blocks until ``release`` is set.

    Models a venue call still in flight after the engine's bridge stopped
    waiting for it: the write takes effect only when the call is released.
    """

    def __init__(self, legs) -> None:
        super().__init__(legs)
        self.gated_leg: str | None = None
        self.release: asyncio.Event | None = None
        self.entered: asyncio.Event | None = None

    async def amend_bracket(self, symbol, leg_id, **kwargs) -> None:
        if leg_id == self.gated_leg:
            assert self.release is not None and self.entered is not None
            self.entered.set()
            await self.release.wait()
        await super().amend_bracket(symbol, leg_id, **kwargs)


def __test_a_write_still_in_flight_holds_a_newer_one_and_cannot_overwrite_it__(journal):
    """A stop modify still in flight is not overtaken by a newer one that it would later undo.

    The live defect: the bridge gave up on the first modify, the next sync sent
    a newer stop, and the first one then reached the venue and put the older
    stop back.
    """
    port = _GatedPort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()

    async def scenario() -> None:
        await eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port)
        port.release = asyncio.Event()
        port.entered = asyncio.Event()
        port.gated_leg = "10"
        older = asyncio.ensure_future(
            eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.02), port))
        await port.entered.wait()
        # The newer modify meets the leg's unsettled write and is not sent.
        with pytest.raises(OrderDispositionUnknownError):
            await eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.05), port)
        assert _amended_levels(port) == [("10", None, 1.00)]
        # Nothing to settle while the call is running: no venue read at all.
        reads = port.fetch_calls
        await eng.settle_leg_writes("EURUSD", port, 0.0)
        assert port.fetch_calls == reads
        # The older write completes; the newest levels the exit asks for go out
        # after it, never before.
        port.release.set()
        await older
        port.gated_leg = None
        await eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.05), port)

    _run(scenario())
    assert _amended_levels(port) == [("10", None, 1.00), ("10", None, 1.02), ("10", None, 1.05)]
    assert port.venue["10"][1] == 1.05


def __test_overlapping_settle_passes_judge_a_write_once__(journal):
    """A settle pass still reading the venue when the next starts is the only one that judges.

    The bridge can stop waiting for a slow pass while it keeps running. Two
    passes would both judge the same write from their reads, and the later
    one would remove a record the first already removed (or a newer one).
    """
    class _SlowMatchPort(_FakePort):
        def __init__(self, legs) -> None:
            super().__init__(legs)
            self.gate: asyncio.Event | None = None

        async def bracket_matches(self, symbol, leg_id, **kwargs):
            if self.gate is not None:
                await self.gate.wait()
            return await super().bracket_matches(symbol, leg_id, **kwargs)

    port = _SlowMatchPort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()

    async def scenario() -> None:
        port.fail_amend_unknown = True
        port.unknown_amends_land = True
        with pytest.raises(OrderDispositionUnknownError):
            await eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port)
        port.fail_amend_unknown = False
        port.gate = asyncio.Event()
        first = asyncio.ensure_future(eng.settle_leg_writes("EURUSD", port, 0.0))
        await asyncio.sleep(0)
        second = await eng.settle_leg_writes("EURUSD", port, 0.0)
        assert second == LegSettleResult()
        port.gate.set()
        await first

    _run(scenario())
    assert port.match_calls == 1
    assert not eng.needs_settling()


def __test_a_settle_read_raced_by_a_repeat_of_the_write_judges_nothing__(journal):
    """A repeat sent while the settle pass reads the venue voids that read.

    The read judges the earlier send; the repeat is another send of the same
    write, which ended without a verdict and restarted its settle window. The
    pass must neither confirm the write from the stale read nor fail on the
    reset window; the write stays unsettled for the next pass.
    """
    class _SlowMatchPort(_FakePort):
        def __init__(self, legs) -> None:
            super().__init__(legs)
            self.gate: asyncio.Event | None = None
            self.reading: asyncio.Event | None = None

        async def bracket_matches(self, symbol, leg_id, **kwargs):
            if self.gate is not None and self.reading is not None:
                self.reading.set()
                await self.gate.wait()
            return await super().bracket_matches(symbol, leg_id, **kwargs)

    port = _SlowMatchPort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()

    async def scenario() -> LegSettleResult:
        port.fail_amend_unknown = True
        port.unknown_amends_land = True
        with pytest.raises(OrderDispositionUnknownError):
            await eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port)
        port.gate = asyncio.Event()
        port.reading = asyncio.Event()
        pending = asyncio.ensure_future(eng.settle_leg_writes("EURUSD", port, 0.0))
        await port.reading.wait()
        # The identical repeat goes out and ends without a verdict too.
        port.unknown_amends_land = False
        with pytest.raises(OrderDispositionUnknownError):
            await eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port)
        port.gate.set()
        return await pending

    result = _run(scenario())
    assert result.confirmed == frozenset()
    assert eng.needs_settling()


def __test_a_timed_out_modify_that_landed_is_settled_by_reading_the_leg__(journal):
    """After a modify without a verdict the leg is written again only once its fate is read."""
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    port.fail_amend_unknown = True
    port.unknown_amends_land = True  # the venue applied it, the answer was lost
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.02), port))
    port.fail_amend_unknown = False
    port.amended.clear()
    # A different stop is held back: nothing reaches the venue.
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.05), port))
    assert port.amended == []
    assert eng.needs_settling()
    # The leg shows the timed-out write, so it landed; the leg is then brought
    # to what the exit asks for now.
    result = _run(eng.settle_leg_writes("EURUSD", port, 100.0))
    assert _amended_levels(port) == [("10", None, 1.05)]
    assert result.confirmed == frozenset({"X\0Long"}) and result.refused == ()
    assert not eng.needs_settling()


def __test_a_timed_out_modify_the_leg_never_shows_is_lost_only_after_its_window__(journal):
    """A write the leg does not show may still land: the leg stays held for the window."""
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.02), port))
    port.fail_amend_unknown = False
    port.amended.clear()
    # The leg does not show the write. The settle pass repeats the identical
    # stop at once (it cannot be undone by its own late arrival)...
    _run(eng.settle_leg_writes("EURUSD", port, 100.0))
    assert _amended_levels(port) == [("10", None, 1.02)]
    _run(eng.settle_leg_writes("EURUSD", port, 100.0 + UNSETTLED_WRITE_WINDOW_S - 0.5))
    assert _amended_levels(port) == [("10", None, 1.02)] and eng.needs_settling()
    # ...but a different one stays held, even though the leg now shows 1.02:
    # which of the two identical writes landed is not known.
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.05), port))
    _run(eng.settle_leg_writes("EURUSD", port, 100.0 + UNSETTLED_WRITE_WINDOW_S - 0.1))
    assert _amended_levels(port) == [("10", None, 1.02)]
    # Once the window has passed the leg takes the levels the exit asks for.
    _run(eng.settle_leg_writes("EURUSD", port, 100.0 + UNSETTLED_WRITE_WINDOW_S))
    assert _amended_levels(port) == [("10", None, 1.02), ("10", None, 1.05)]
    assert not eng.needs_settling()


def __test_a_lost_first_attach_is_sent_again_by_the_settle_pass__(journal, monkeypatch):
    """An attach that never reached the venue is repeated on the next sync, not at a restart."""
    warnings = _capture_warnings(monkeypatch)
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    port.fail_amend_unknown = False
    result = _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert _amended_levels(port) == [("10", None, 1.00)]
    assert result.confirmed == frozenset()  # the first write may still land
    result = _run(eng.settle_leg_writes("EURUSD", port, UNSETTLED_WRITE_WINDOW_S))
    assert _amended_levels(port) == [("10", None, 1.00)]
    assert result.confirmed == frozenset({"X\0Long"}) and not eng.needs_settling()
    assert warnings == []


def __test_a_write_the_venue_cannot_read_back_is_re_sent_once_after_its_window__(journal, monkeypatch):
    """A "cannot tell" answer neither confirms the write nor drops it: one re-send settles it.

    The cTrader case: a trailing-to-trailing amend with the take-profit kept
    whose answer was lost. The position shows a trailing stop either way and
    does not report its distance, so the read cannot tell the new write from
    the old protection. A confirmation would leave a lost amend in force
    forever; a "lost" verdict inside the window would rewrite a moved trail
    on every sync.
    """
    warnings = _capture_warnings(monkeypatch)
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, tp=1.20, sl=1.00), port))
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, tp=1.20, sl=1.02), port))
    port.fail_amend_unknown = False
    port.cannot_tell = True
    port.amended.clear()
    # Inside the window: held, not confirmed, and nothing is repeated.
    result = _run(eng.settle_leg_writes("EURUSD", port, 100.0))
    assert port.amended == [] and result.confirmed == frozenset() and eng.needs_settling()
    _run(eng.settle_leg_writes("EURUSD", port, 100.0 + UNSETTLED_WRITE_WINDOW_S - 0.1))
    assert port.amended == [] and eng.needs_settling()
    assert warnings == []
    # After the window the same write is sent once, and its confirmed return
    # settles the leg.
    result = _run(eng.settle_leg_writes("EURUSD", port, 100.0 + UNSETTLED_WRITE_WINDOW_S))
    assert _amended_levels(port) == [("10", 1.20, 1.02)]
    assert result.confirmed == frozenset({"X\0Long"}) and not eng.needs_settling()
    assert len(warnings) == 1 and "does not show whether the leg holds it" in warnings[0]
    # Settled: the confirmed levels are not written again.
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, tp=1.20, sl=1.02), port))
    assert _amended_levels(port) == [("10", 1.20, 1.02)]


def __test_a_cannot_tell_re_send_without_a_verdict_holds_the_leg_again__(journal):
    """The re-send after the window is a write of its own: an unknown outcome holds the leg again."""
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    port.cannot_tell = True
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    result = _run(eng.settle_leg_writes("EURUSD", port, UNSETTLED_WRITE_WINDOW_S))
    assert result.confirmed == frozenset() and eng.needs_settling()
    port.fail_amend_unknown = False
    # The re-send's own window: held again, then re-sent once more.
    _run(eng.settle_leg_writes("EURUSD", port, UNSETTLED_WRITE_WINDOW_S + 1.0))
    assert port.amended == []
    result = _run(eng.settle_leg_writes("EURUSD", port, 2 * UNSETTLED_WRITE_WINDOW_S + 1.0))
    assert _amended_levels(port) == [("10", None, 1.00)]
    assert result.confirmed == frozenset({"X\0Long"}) and not eng.needs_settling()


def __test_a_cannot_tell_write_whose_repeat_was_confirmed_is_not_sent_again__(journal):
    """An identical repeat the venue confirmed inside the window is the one re-assertion."""
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.02), port))
    port.fail_amend_unknown = False
    port.cannot_tell = True
    port.amended.clear()
    # The exit's own retry repeats the identical write; the venue confirms it.
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.02), port))
    assert _amended_levels(port) == [("10", None, 1.02)]
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    result = _run(eng.settle_leg_writes("EURUSD", port, UNSETTLED_WRITE_WINDOW_S))
    assert _amended_levels(port) == [("10", None, 1.02)]
    assert result.confirmed == frozenset({"X\0Long"}) and not eng.needs_settling()


def __test_a_refused_re_drive_is_handed_to_the_engine__(journal):
    """The venue refusing the levels after an unsettled write is reported, never raised."""
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    refusing = _FakePort([_leg("10", "buy", 1.0)], fail_amend_leg="10")
    _run(eng.settle_leg_writes("EURUSD", refusing, 0.0))
    result = _run(eng.settle_leg_writes("EURUSD", refusing, UNSETTLED_WRITE_WINDOW_S))
    assert [key for key, _error in result.refused] == ["X\0Long"]
    assert result.confirmed == frozenset() and not eng.needs_settling()


def __test_an_unknown_first_leg_still_writes_and_records_the_other_legs__(journal):
    """An attach of unknown outcome on one leg does not leave the later legs unowned.

    The fan used to stop at the first unknown outcome: the second leg had no
    ownership row, so the settle pass confirmed the exit while that leg carried
    no stop.
    """
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)],
                     fail_amend_unknown_leg="10")
    eng = journal.emulator()
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=2.0, sl=1.00), port))
    assert _amended_levels(port) == [("11", None, 1.00)]
    assert sorted((row.extras or {})[EXTRAS_KEY_BRACKET_OWN_LEG_ID]
                  for row in journal.rows()) == ["10", "11"]
    port.fail_amend_unknown_leg = None
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    result = _run(eng.settle_leg_writes("EURUSD", port, UNSETTLED_WRITE_WINDOW_S))
    assert result.confirmed == frozenset({"X\0Long"})
    assert port.venue["10"][1] == 1.00 and port.venue["11"][1] == 1.00


def __test_a_repeat_still_in_flight_cannot_undo_a_newer_stop__(journal):
    """The identical repeat of an unsettled write holds the leg until the repeat ends.

    The repeat used to run under the original write's settle window: once that
    expired a newer stop went out, and the repeat arriving late put the older
    stop back.
    """
    port = _GatedPort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()

    async def scenario() -> None:
        port.fail_amend_unknown = True
        with pytest.raises(OrderDispositionUnknownError):
            await eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.01), port)
        port.fail_amend_unknown = False
        port.release = asyncio.Event()
        port.entered = asyncio.Event()
        port.gated_leg = "10"
        # The settle pass repeats the identical stop; the repeat hangs.
        repeat = asyncio.ensure_future(eng.settle_leg_writes("EURUSD", port, 0.0))
        await port.entered.wait()
        # The script moves the stop; the leg is held.
        with pytest.raises(OrderDispositionUnknownError):
            await eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.05), port)
        # The original write's window passes while the repeat is in flight:
        # nothing else may go out.
        await eng.settle_leg_writes("EURUSD", port, UNSETTLED_WRITE_WINDOW_S + 1.0)
        assert port.amended == []
        port.release.set()
        await repeat
        port.gated_leg = None
        assert _amended_levels(port) == [("10", None, 1.01)]
        # Only now, with the repeat ended, does the newer stop go out.
        await eng.settle_leg_writes("EURUSD", port, UNSETTLED_WRITE_WINDOW_S + 2.0)

    _run(scenario())
    assert _amended_levels(port) == [("10", None, 1.01), ("10", None, 1.05)]
    assert port.venue["10"][1] == 1.05
    assert not eng.needs_settling()


# === A reused leg id never inherits an earlier position's protection ======

class _ReusedSlotPort(_FakePort):
    """A venue with one leg id per side that it reuses for every later position.

    The protection is an attribute of the position: a position that closes
    takes it along, and the next one opened on the same leg id starts bare.
    With ``gone`` set, the leg the emulator just read has closed by the time
    the amend arrives: the port answers the venue's "no position" refusal
    with ``False``, writing nothing.
    """

    def __init__(self, legs) -> None:
        super().__init__(legs)
        self.gone = False

    def reopen(self, leg: PositionLeg) -> None:
        """The leg closed and a new position opened on the same leg id."""
        self.venue.pop(leg.leg_id, None)
        self.set_legs([leg])

    async def amend_bracket(self, symbol, leg_id, *, side, tp_price, sl_price,
                            trail_offset, qty, coid) -> bool | None:
        if self.gone:
            return False
        return await super().amend_bracket(
            symbol, leg_id, side=side, tp_price=tp_price, sl_price=sl_price,
            trail_offset=trail_offset, qty=qty, coid=coid,
        )


def __test_a_leg_reopened_between_two_reads_gets_its_protection_written__(journal):
    """A confirmed protection does not outlive the position it was written on.

    The leg closes and a new position opens on the same leg id before any
    read shows it flat. The exit of the new position asks for the same
    levels; the new position carries none of them, so they are written.
    """
    port = _ReusedSlotPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    assert _amended_levels(port) == [("1", 1.20, 1.00)]
    port.reopen(_leg("1", "buy", 1.0, price=1.11))
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    assert _amended_levels(port) == [("1", 1.20, 1.00), ("1", 1.20, 1.00)]
    assert port.venue["1"][:2] == (1.20, 1.00)


def __test_a_reopened_leg_that_reads_the_same_is_written_after_a_fill__(journal):
    """A new position the leg read cannot tell from the old one is caught by its fill.

    Same quantity, same entry price: only the routed fill tells the
    emulator that the leg id may name another position now.
    """
    port = _ReusedSlotPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    port.reopen(_leg("1", "buy", 1.0))
    eng.note_fill()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    assert port.venue["1"][:2] == (1.20, 1.00)


def __test_a_leg_reopened_after_its_own_close_is_written_again__(journal):
    """A close this process sent makes the next skip ask the venue first."""
    port = _ReusedSlotPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    _run(eng.run_close(_close_env("sell", 1.0), port))
    assert _dispatched(port) == [("1", 1)]
    port.reopen(_leg("1", "buy", 1.0))
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    assert port.venue["1"][:2] == (1.20, 1.00)


def __test_a_gone_leg_answer_does_not_suppress_the_next_positions_protection__(journal):
    """An amend that found the leg gone records nothing on the leg id's next position."""
    port = _ReusedSlotPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    port.gone = True
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    assert "1" not in port.venue
    port.gone = False
    port.reopen(_leg("1", "buy", 1.0))
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    assert port.venue["1"][:2] == (1.20, 1.00)


def __test_a_doubted_leg_still_holding_its_protection_is_not_written_again__(journal):
    """The skip stands when the venue shows the protection, or cannot tell it apart.

    An unchanged leg is trusted without a read; a doubted one is read first.
    """
    port = _ReusedSlotPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, trail=5.0), port))
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, trail=5.0), port))
    assert port.match_calls == 0
    eng.note_fill()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, trail=5.0), port))
    port.cannot_tell = True
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, trail=5.0), port))
    assert len(port.amended) == 1
    assert port.match_calls == 2


def __test_a_failed_read_behind_the_skip_sends_nothing__(journal):
    """A transient fault reading whether a doubted leg still holds its protection writes nothing."""
    port = _ReusedSlotPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    eng.note_fill()

    async def read_fails(symbol, leg_id, **kwargs):
        raise ConnectionError("link dropped")

    port.bracket_matches = read_fails  # type: ignore[method-assign]
    with pytest.raises(ExchangeConnectionError):
        _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    assert len(port.amended) == 1
    assert not eng.needs_settling()


def __test_an_answer_that_arrives_after_the_leg_was_replaced_is_doubted__(journal):
    """A write confirmed after its leg id was reused does not stand for the new position.

    The venue applied the stop to the old position, which closed while the
    answer was still out; the new position on the same leg id opened, and
    its fill was routed, before the answer arrived. The next identical
    attach asks the venue and writes the new position's stop.
    """
    class _SlowAckPort(_ReusedSlotPort):
        def __init__(self, legs) -> None:
            super().__init__(legs)
            self.answered: asyncio.Event | None = None
            self.applied = asyncio.Event()

        async def amend_bracket(self, symbol, leg_id, **kwargs) -> bool | None:
            result = await super().amend_bracket(symbol, leg_id, **kwargs)
            if self.answered is not None:
                self.applied.set()
                await self.answered.wait()
            return result

    port = _SlowAckPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()

    async def scenario() -> None:
        port.answered = asyncio.Event()
        first = asyncio.ensure_future(eng.run_exit_bracket(
            _exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
        await port.applied.wait()
        port.reopen(_leg("1", "buy", 1.0))
        eng.note_fill()
        port.answered.set()
        await first
        port.answered = None
        await eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port)

    _run(scenario())
    assert len(port.amended) == 2
    assert port.venue["1"][:2] == (1.20, 1.00)


def __test_doubts_leave_with_the_legs_they_were_about__(journal):
    """A leg that closed leaves no doubt behind, on a venue with a new leg id per position."""
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, sl=1.00), port))
    eng.note_fill()
    assert eng._venue_levels_doubted == {("EURUSD", "10")}
    port.set_legs([_leg("11", "buy", 1.0)])
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, sl=1.00), port))
    assert eng._venue_levels_doubted == set()
    assert set(eng._venue_levels) == {("EURUSD", "11")}


def __test_an_attach_the_venue_answered_for_a_replaced_position_is_written_by_the_next_settle__(
        journal):
    """An amend answered for an earlier position on the leg id leaves the leg to the settle pass.

    The attach's answer proves nothing of the position the leg id names now:
    the next settle pass brings the leg to its owners' levels without the
    exit being dispatched again.
    """
    port = _ReusedSlotPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    port.gone = True
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    assert eng.needs_settling()
    port.gone = False
    port.reopen(_leg("1", "buy", 1.0, price=1.11))
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert port.venue["1"][:2] == (1.20, 1.00)
    assert not eng.needs_settling()


def __test_a_gone_leg_answer_on_a_leg_that_closed_leaves_nothing_to_settle__(journal):
    """The settle pass drops a leg the venue answered gone once its read shows it closed."""
    port = _ReusedSlotPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    port.gone = True
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    port.set_legs([])
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert port.amended == []
    assert not eng.needs_settling()


def __test_a_redrive_the_venue_answered_gone_is_retried_on_the_next_settle__(journal):
    """A settle re-drive whose answer proves nothing keeps the leg queued and its exit unconfirmed."""
    port = _ReusedSlotPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    port.gone = True
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    result = _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert result.confirmed == frozenset()
    assert eng.needs_settling()
    port.gone = False
    result = _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert port.venue["1"][:2] == (1.20, 1.00)
    assert result.confirmed == frozenset({"X\0L"})
    assert not eng.needs_settling()


def __test_a_leg_whose_writes_never_establish_its_protection_is_written_once_per_settle__(
        journal, caplog):
    """A port answering ``False`` on every write costs one write per settle pass and no log.

    The venue keeps the leg open but never confirms the requested levels on
    it (a trail-only bracket before the first quote, an anchor looser than
    the trailing stop the leg holds): each pass re-drives the leg exactly
    once, and nothing is reported per pass.
    """
    class _NeverEstablishedPort(_ReusedSlotPort):
        def __init__(self, legs) -> None:
            super().__init__(legs)
            self.writes = 0

        async def amend_bracket(self, symbol, leg_id, **kwargs) -> bool | None:
            self.writes += 1
            return False

    port = _NeverEstablishedPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    caplog.set_level("DEBUG")
    caplog.clear()
    for n in range(1, 6):
        result = _run(eng.settle_leg_writes("EURUSD", port, float(n)))
        assert port.writes == 1 + n
        assert result.confirmed == frozenset()
        assert eng.needs_settling()
    assert [r for r in caplog.records if "[BROKER]" in r.getMessage()] == []


def __test_a_software_guard_stays_until_the_venue_bracket_replacing_it_is_confirmed__(journal):
    """A switch back to the venue bracket whose answer proves nothing keeps the guard armed."""
    port = _ReusedSlotPort([_leg("1", "buy", 1.0, venue_qty=3.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    assert eng.has_software_guards()
    port.set_legs([_leg("1", "buy", 1.0)])
    port.gone = True
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert eng.has_software_guards() and eng.needs_settling()
    port.gone = False
    _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert port.venue["1"][1] == 1.00
    assert not eng.has_software_guards()


class _HeldReadPort(_ReusedSlotPort):
    """A reused-slot venue whose ``bracket_matches`` answer can be held until released.

    While ``reading`` and ``answer`` are set, the read signals ``reading``
    once it has looked at the leg and returns only after ``answer`` is set,
    so a test can replace the leg's position in between.
    """

    def __init__(self, legs) -> None:
        super().__init__(legs)
        self.reading: asyncio.Event | None = None
        self.answer: asyncio.Event | None = None

    async def bracket_matches(self, symbol, leg_id, **kwargs) -> bool | None:
        held = await super().bracket_matches(symbol, leg_id, **kwargs)
        if self.reading is not None and self.answer is not None:
            self.reading.set()
            await self.answer.wait()
        return held


def _replace_while_read(eng, port: _HeldReadPort, replacement: PositionLeg) -> None:
    """Attach a doubted leg's exit again; replace its position while the skip reads the leg.

    The read shows the old position's protection; the new position opens on
    the same leg id and its fill is routed before the answer is acted on.
    The attach writes nothing and reports its outcome unknown.
    """
    async def scenario() -> None:
        reading, answer = asyncio.Event(), asyncio.Event()
        port.reading, port.answer = reading, answer
        attach = asyncio.ensure_future(eng.run_exit_bracket(
            _exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
        await reading.wait()
        port.reopen(replacement)
        eng.note_fill()
        answer.set()
        with pytest.raises(OrderDispositionUnknownError):
            await attach
        port.reading = port.answer = None

    _run(scenario())


def __test_a_leg_replaced_while_its_protection_was_read_is_written__(journal):
    """A read that showed the old position's protection does not stand once a fill doubted it again.

    The skip asks the venue whether the doubted leg still holds its
    protection; the old position answers yes, but the leg id is reused and
    the new position's fill is routed before the answer is acted on. The
    next settle pass reads the leg again and writes the new position.
    """
    port = _HeldReadPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    eng.note_fill()
    _replace_while_read(eng, port, _leg("1", "buy", 1.0))
    assert len(port.amended) == 1
    assert eng.needs_settling()
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert len(port.amended) == 2
    assert port.venue["1"][:2] == (1.20, 1.00)
    assert not eng.needs_settling()


def __test_a_leg_replaced_by_a_shared_position_while_read_gets_a_software_guard__(journal):
    """A replacement the run owns only part of is protected as read after the replacement.

    The protection was planned for a whole-position bracket on the old
    one-unit position; the new position holds three units, one of them the
    run's. A whole-position bracket would close the two units the run does
    not own, so nothing is written on the stale plan, and the next settle
    pass puts the leg under the software guard.
    """
    port = _HeldReadPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    eng.note_fill()
    _replace_while_read(eng, port, _leg("1", "buy", 1.0, venue_qty=3.0))
    assert len(port.amended) == 1
    assert "1" not in port.venue
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert port.venue["1"][:3] == (None, None, None)
    assert eng.has_software_guards()


def __test_a_leg_seen_flat_while_its_protection_was_read_is_written__(journal):
    """A read that showed the old position's protection does not stand once another read saw the leg flat.

    The skip asks the venue whether the doubted leg still holds its
    protection; the old position answers yes. Before the answer is acted on,
    a settle pass reads the leg flat, and a new position opens on the same
    leg id with no fill routed yet. The attach writes nothing on its stale
    plan, and the next settle pass writes the new position.
    """
    port = _HeldReadPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    eng.note_fill()

    async def scenario() -> None:
        reading, answer = asyncio.Event(), asyncio.Event()
        port.reading, port.answer = reading, answer
        attach = asyncio.ensure_future(eng.run_exit_bracket(
            _exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
        await reading.wait()
        port.set_legs([])
        await eng.settle_leg_writes("EURUSD", port, 0.0)
        assert ("EURUSD", "1") not in eng._venue_levels
        port.reopen(_leg("1", "buy", 1.0))
        answer.set()
        with pytest.raises(OrderDispositionUnknownError):
            await attach
        port.reading = port.answer = None

    _run(scenario())
    assert len(port.amended) == 1
    assert eng.needs_settling()
    _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert len(port.amended) == 2
    assert port.venue["1"][:2] == (1.20, 1.00)
    assert not eng.needs_settling()


def __test_a_queued_redrive_survives_a_transient_fault__(journal):
    """A settle re-drive that never reached the venue keeps the leg queued for the next pass.

    The attach's answer proved nothing of the position the leg id names now;
    the first re-drive fails with a connection fault before anything is
    sent, and the pass after it still writes the leg.
    """
    class _FlakyPort(_ReusedSlotPort):
        def __init__(self, legs) -> None:
            super().__init__(legs)
            self.offline = False

        async def amend_bracket(self, symbol, leg_id, **kwargs) -> bool | None:
            if self.offline:
                raise ExchangeConnectionError("link dropped")
            return await super().amend_bracket(symbol, leg_id, **kwargs)

    port = _FlakyPort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    port.gone = True
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, tp=1.20, sl=1.00), port))
    port.gone = False
    port.offline = True
    with pytest.raises(ExchangeConnectionError):
        _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert eng.needs_settling()
    port.offline = False
    result = _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert port.venue["1"][:2] == (1.20, 1.00)
    assert result.confirmed == frozenset({"X\0L"})
    assert not eng.needs_settling()


def __test_a_refusal_survives_a_later_leg_losing_the_connection__(journal):
    """A refusal a settle pass got is handed over even when a later leg's write never left the client.

    Both legs of the exit are queued for a re-drive. The venue refuses the
    first leg's levels; the second leg's write fails on the connection, which
    ends the pass. The next pass re-drives the second leg and hands the
    refusal to the engine, so the exit is dispatched afresh.
    """
    class _SplitPort(_ReusedSlotPort):
        def __init__(self, legs) -> None:
            super().__init__(legs)
            self.refuse_leg: str | None = None
            self.offline_leg: str | None = None

        async def amend_bracket(self, symbol, leg_id, **kwargs) -> bool | None:
            if leg_id == self.refuse_leg:
                raise ExchangeOrderRejectedError(f"amend rejected for leg {leg_id}")
            if leg_id == self.offline_leg:
                raise ExchangeConnectionError("link dropped")
            return await super().amend_bracket(symbol, leg_id, **kwargs)

    port = _SplitPort([_leg("10", "buy", 1.0, open_time=0.0),
                       _leg("11", "buy", 1.0, open_time=1.0)])
    eng = journal.emulator()
    port.gone = True
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=2.0, sl=1.00), port))
    assert eng.needs_settling()
    port.gone = False
    port.refuse_leg, port.offline_leg = "10", "11"
    with pytest.raises(ExchangeConnectionError):
        _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert eng.needs_settling()
    port.refuse_leg = port.offline_leg = None
    result = _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert [key for key, _error in result.refused] == ["X\0Long"]
    assert result.confirmed == frozenset()
    assert port.venue["11"][1] == 1.00
    assert "10" not in port.venue
    assert not eng.needs_settling()
    result = _run(eng.settle_leg_writes("EURUSD", port, 2.0))
    assert result.refused == () and result.confirmed == frozenset()


def __test_a_confirmation_survives_a_later_leg_losing_the_connection__(journal):
    """An exit whose leg a settle pass brought to its levels is confirmed after a later leg's fault.

    Two exits own one leg each, both queued for a re-drive. The first leg is
    written; the second leg's write fails on the connection, which ends the
    pass. The next pass writes the second leg and confirms both exits.
    """
    class _FlakyPort(_ReusedSlotPort):
        def __init__(self, legs) -> None:
            super().__init__(legs)
            self.offline_leg: str | None = None

        async def amend_bracket(self, symbol, leg_id, **kwargs) -> bool | None:
            if leg_id == self.offline_leg:
                raise ExchangeConnectionError("link dropped")
            return await super().amend_bracket(symbol, leg_id, **kwargs)

    port = _FlakyPort([_leg("10", "buy", 1.0, open_time=0.0, entry_id="A"),
                       _leg("11", "buy", 1.0, open_time=1.0, entry_id="B")])
    eng = journal.emulator()
    port.gone = True
    _run(eng.run_exit_bracket(_exit_env("Y", "A", qty=1.0, sl=1.00), port))
    _run(eng.run_exit_bracket(_exit_env("X", "B", qty=1.0, sl=1.01), port))
    port.gone = False
    port.offline_leg = "11"
    with pytest.raises(ExchangeConnectionError):
        _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert port.venue["10"][1] == 1.00
    port.offline_leg = None
    result = _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert port.venue["11"][1] == 1.01
    assert result.confirmed == frozenset({"Y\0A", "X\0B"})
    assert not eng.needs_settling()


def __test_settle_outcomes_survive_a_journal_fault_while_they_are_handed_over__(
        journal, monkeypatch):
    """A failed ownership read at the hand-over keeps the pass's refusal and confirmation.

    Two exits own one leg each, both queued for a re-drive. The venue refuses
    the first leg's levels and takes the second's; the journal read that
    filters the confirmations then fails. The next pass hands both over.
    """
    class _SplitPort(_ReusedSlotPort):
        def __init__(self, legs) -> None:
            super().__init__(legs)
            self.refuse_leg: str | None = None
            self.break_journal_after: str | None = None

        async def amend_bracket(self, symbol, leg_id, **kwargs) -> bool | None:
            if leg_id == self.refuse_leg:
                raise ExchangeOrderRejectedError(f"amend rejected for leg {leg_id}")
            written = await super().amend_bracket(symbol, leg_id, **kwargs)
            if leg_id == self.break_journal_after:
                journal_broken[0] = True
            return written

    journal_broken = [False]
    real_iter = one_way_emulator_module.iter_active_bracket_ownerships

    def flaky_iter(ctx, **kwargs):
        if journal_broken[0]:
            raise sqlite3.OperationalError("disk I/O error")
        return real_iter(ctx, **kwargs)

    monkeypatch.setattr(one_way_emulator_module, "iter_active_bracket_ownerships", flaky_iter)
    port = _SplitPort([_leg("10", "buy", 1.0, open_time=0.0, entry_id="A"),
                       _leg("11", "buy", 1.0, open_time=1.0, entry_id="B")])
    eng = journal.emulator()
    port.gone = True
    _run(eng.run_exit_bracket(_exit_env("X", "A", qty=1.0, sl=1.00), port))
    _run(eng.run_exit_bracket(_exit_env("Y", "B", qty=1.0, sl=1.01), port))
    port.gone = False
    port.refuse_leg, port.break_journal_after = "10", "11"
    with pytest.raises(sqlite3.OperationalError):
        _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    journal_broken[0] = False
    port.refuse_leg = port.break_journal_after = None
    assert eng.needs_settling()
    result = _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert [key for key, _error in result.refused] == ["X\0A"]
    assert result.confirmed == frozenset({"Y\0B"})
    assert not eng.needs_settling()


class _UnclearablePort(_FakePort):
    """A venue that keeps the leg's bracket when asked to clear it, answering ``False``.

    While ``keep_bracket`` is set, an amend to no levels at all changes
    nothing on the venue: the answer does not confirm the clear.
    """

    def __init__(self, legs) -> None:
        super().__init__(legs)
        self.keep_bracket = False
        self.clears = 0

    async def amend_bracket(self, symbol, leg_id, *, side, tp_price, sl_price,
                            trail_offset, qty, coid) -> bool | None:
        if tp_price is None and sl_price is None and trail_offset is None:
            self.clears += 1
            if self.keep_bracket:
                return False
        return await super().amend_bracket(
            symbol, leg_id, side=side, tp_price=tp_price, sl_price=sl_price,
            trail_offset=trail_offset, qty=qty, coid=coid,
        )


def __test_an_unconfirmed_clear_keeps_the_retired_rows_until_the_drain_clears_the_leg__(
        journal):
    """A retirement whose clear the venue did not confirm stays ``clearing`` for the drain.

    Cancelling the leg's last owner asks for an empty bracket; the venue
    answers ``False`` and the stop stays. The rows must not be released: the
    per-sync drain writes the clear again, and releases them once it lands.
    """
    port = _UnclearablePort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, sl=1.00), port))
    port.keep_bracket = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket_clear(_cancel_env("X", from_entry="L"), port))
    assert port.venue["1"][1] == 1.00
    assert journal.rows() != []
    _run(eng.drain_clearing_rows("EURUSD", port))
    assert port.clears == 2
    assert journal.rows() != []
    port.keep_bracket = False
    _run(eng.drain_clearing_rows("EURUSD", port))
    assert port.venue["1"][:3] == (None, None, None)
    assert journal.rows() == []


def __test_an_unconfirmed_clear_on_a_leg_that_closed_releases_its_rows__(journal):
    """A ``clearing`` row whose leg a later read shows closed is released without a write."""
    port = _UnclearablePort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "L", qty=1.0, sl=1.00), port))
    port.keep_bracket = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket_clear(_cancel_env("X", from_entry="L"), port))
    port.set_legs([])
    _run(eng.drain_clearing_rows("EURUSD", port))
    assert port.clears == 1
    assert journal.rows() == []
