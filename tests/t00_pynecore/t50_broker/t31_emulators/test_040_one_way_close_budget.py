"""
One-way emulator: one net close budget

Overlapping closes, replays and drains never spend one close budget twice,
and a close never flips the net position.
"""
import asyncio

import pytest

from pynecore.core.broker.exceptions import ExchangeConnectionError, OrderSkippedByPlugin
from pynecore.core.broker.models import CloseIntent, DispatchEnvelope
import pynecore.core.broker.one_way_emulator as one_way_emulator_module
from pynecore.core.broker.one_way_emulator import (
    OneWayEmulator,
    close_leg_attempt_client_order_id,
    close_leg_client_order_id,
    close_leg_row_client_order_id,
)

from ._one_way_harness import (
    _close_env,
    _dispatched,
    _entry_env,
    _FakePort,
    _leg,
    _live_residuals,
    _make_store,
    _pending_leg_row,
    _run,
)


def __test_overlapping_restart_replays_never_spend_one_close_budget_twice__(tmp_path):
    """A replay still running when the next starts cannot spend the symbol's budget again.

    Two one-unit closes are owed against a book that is net long one unit:
    only one may go out. The second replay overlaps the first while that one
    waits for the venue's evidence of its first row.
    """
    class _SlowEvidencePort(_FakePort):
        def __init__(self, legs):
            super().__init__(legs)
            self.gate: asyncio.Event | None = None

        async def close_leg_executed(self, symbol, leg_id, coids, since_ms):
            if self.gate is not None and leg_id == "10":
                await self.gate.wait()
            return await super().close_leg_executed(symbol, leg_id, coids, since_ms)

    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=1, qty=1.0)
    _pending_leg_row(ctx, leg_id="11", volume=1, qty=1.0)
    port = _SlowEvidencePort([_leg("10", "buy", 1.0, open_time=0.0),
                              _leg("11", "buy", 1.0, open_time=1.0),
                              _leg("20", "sell", 1.0, open_time=2.0)])
    eng = OneWayEmulator(store_ctx=ctx)

    async def overlap():
        port.gate = asyncio.Event()
        first = asyncio.ensure_future(eng.restart_replay(port))
        for _ in range(5):
            await asyncio.sleep(0)
        second = await eng.restart_replay(port)
        port.gate.set()
        return await first, second

    first, second = _run(overlap())
    assert first is True and second is False
    assert sum(volume for _leg_id, volume in _dispatched(port)) == 1
    store.close()


class _GatedClosePort(_FakePort):
    """A port whose first ``close_leg`` after arming signals ``entered`` and waits on ``gate``."""

    def __init__(self, legs):
        super().__init__(legs)
        self.gate: asyncio.Event | None = None
        self.entered: asyncio.Event | None = None

    async def close_leg(self, symbol, leg_id, volume, coid):
        if (self.gate is not None and self.entered is not None
                and not self.entered.is_set()):
            self.entered.set()
            await self.gate.wait()
        await super().close_leg(symbol, leg_id, volume, coid)


def __test_overlapping_closes_never_spend_one_net_budget_twice__(journal):
    """A close still sending when the next one starts cannot spend the symbol's net again.

    The book is long 3 against a short 1, net long 2. Each close asks for 2,
    the net its own read shows. If the second planned from a read that does
    not show the first one's send, the two would close 4 of the long side
    and flip the net position short.
    """
    port = _GatedClosePort([_leg("10", "buy", 3.0, open_time=0.0),
                            _leg("20", "sell", 1.0, open_time=1.0)])
    eng = journal.emulator()

    async def overlap():
        port.gate = asyncio.Event()
        port.entered = asyncio.Event()
        first = asyncio.ensure_future(eng.run_close(_close_env("sell", 2.0), port))
        await port.entered.wait()
        fetches = port.fetch_calls
        with pytest.raises(ExchangeConnectionError):
            await eng.run_close(_close_env("sell", 2.0, pine_id="Other"), port)
        assert port.fetch_calls == fetches
        port.gate.set()
        return await first

    result = _run(overlap())
    assert result.dispatched_qty == 2.0
    assert _dispatched(port) == [("10", 2)]
    # Released once the first close returned: the next one is planned again.
    port.gate = None
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0), _leg("20", "sell", 1.0, open_time=1.0)])
    again = _run(eng.run_close(_close_env("sell", 2.0, pine_id="Other"), port))
    assert again.dispatched_qty == 0.0 and _dispatched(port) == [("10", 2)]


def __test_a_reversal_never_plans_while_a_close_holds_the_symbol__(journal):
    """A market reversal arriving while a close sends neither reads, closes nor opens."""
    port = _GatedClosePort([_leg("10", "buy", 3.0, open_time=0.0),
                            _leg("20", "sell", 1.0, open_time=1.0)])
    eng = journal.emulator()

    async def overlap():
        port.gate = asyncio.Event()
        port.entered = asyncio.Event()
        first = asyncio.ensure_future(eng.run_close(_close_env("sell", 2.0), port))
        await port.entered.wait()
        with pytest.raises(ExchangeConnectionError):
            await eng.run_reversal(_entry_env("sell", 4.0), port)
        port.gate.set()
        await first

    _run(overlap())
    assert _dispatched(port) == [("10", 2)]
    assert port.placed == []
    assert _live_residuals(eng) == []


def __test_a_residual_drain_waits_while_a_close_holds_the_symbol__(journal):
    """A drain never closes the opposing legs from a read another close pass is acting on."""
    port = _GatedClosePort([_leg("20", "sell", 2.0, open_time=0.0),
                            _leg("21", "sell", 1.0, open_time=1.0)])
    eng = journal.emulator()
    # The reversal's close of leg 20 and 21 was dispatched; the read still lists them.
    _run(eng.run_reversal(_entry_env("buy", 4.0), port))
    assert len(_live_residuals(eng)) == 1
    sent = list(port.closed)

    async def overlap():
        port.gate = asyncio.Event()
        port.entered = asyncio.Event()
        close = CloseIntent(pine_id="Short", symbol="EURUSD", side="buy", qty=1.0)
        first = asyncio.ensure_future(eng.run_close(
            DispatchEnvelope(intent=close, run_tag="t000", bar_ts_ms=2000), port))
        await port.entered.wait()
        fetches = port.fetch_calls
        await eng.drain_residual_opens(port)
        assert port.fetch_calls == fetches
        port.gate.set()
        await first

    _run(overlap())
    assert port.closed[:len(sent)] == sent
    # Only the close's own send went out; the drain sent nothing.
    assert len(port.closed) == len(sent) + 1
    assert port.placed == []
    assert len(_live_residuals(eng)) == 1


def __test_close_leg_attempt_ids_map_back_to_the_leg_close__():
    """A replay re-send's id resolves to the leg close's own id; other ids pass through."""
    leg_coid = close_leg_client_order_id("t000-x-y-c", "10")
    attempt = close_leg_attempt_client_order_id(leg_coid, 2)
    assert attempt != leg_coid
    assert close_leg_row_client_order_id(attempt) == leg_coid
    assert close_leg_row_client_order_id(leg_coid) == leg_coid


def __test_a_reduction_cut_short_after_a_close_went_out_closes_only_its_plan__(journal):
    """A reduction whose second close never left the client never flattens the opposing side.

    A buy of 2 against shorts of 1, 1 and 3 reduces the two oldest. The drain
    finishes that plan and leaves the third short open.
    """
    port = _FakePort([_leg("20", "sell", 1.0, open_time=0.0),
                      _leg("21", "sell", 1.0, open_time=1.0),
                      _leg("22", "sell", 3.0, open_time=2.0)],
                     fail_close_leg=ExchangeConnectionError("link down"),
                     fail_close_leg_id="21")
    port.closes_execute = True
    eng = journal.emulator()
    res = _run(eng.run_reversal(_entry_env("buy", 2.0), port))
    assert res.opened_orders == () and res.open_qty == 0.0
    port._fail_close_leg = None
    _run(eng.drain_residual_opens(port))
    _run(eng.drain_residual_opens(port))
    assert _dispatched(port) == [("20", 1), ("21", 1)]
    assert port.placed == []
    assert _live_residuals(eng) == []


def __test_a_partial_slice_cut_short_is_discharged_once_the_venue_settles_it__(journal):
    """A reduction slicing a leg leaves the rest of that leg open and its breadcrumb discharged."""
    port = _FakePort([_leg("20", "sell", 1.0, open_time=0.0),
                      _leg("21", "sell", 3.0, open_time=1.0)],
                     fail_close_leg=ExchangeConnectionError("link down"),
                     fail_close_leg_id="21")
    port.closes_execute = True
    eng = journal.emulator()
    _run(eng.run_reversal(_entry_env("buy", 2.0), port))
    port._fail_close_leg = None
    _run(eng.drain_residual_opens(port))
    assert _dispatched(port) == [("20", 1), ("21", 1)]
    _run(eng.drain_residual_opens(port))
    _run(eng.drain_residual_opens(port))
    assert _dispatched(port) == [("20", 1), ("21", 1)]
    assert _live_residuals(eng) == []


def __test_a_close_the_read_does_not_show_yet_is_not_spent_again__(journal):
    """Consecutive closes never reuse net exposure an earlier close was sent against.

    Long 3 against short 1 is net long 2. The first close of 2 is
    dispatched, but the read still lists the long in full and the venue
    cannot settle the send yet: the second close of 2 must not close more
    of the long, or both executing would flip the book short.
    """
    port = _FakePort([_leg("10", "buy", 3.0, open_time=0.0),
                      _leg("20", "sell", 1.0, open_time=1.0)])
    eng = journal.emulator()
    _run(eng.run_close(_close_env("sell", 2.0), port))
    assert _dispatched(port) == [("10", 2)]
    port.executed_unknown = True
    second = _run(eng.run_close(_close_env("sell", 2.0, pine_id="Other"), port))
    assert _dispatched(port) == [("10", 2)]
    assert second.dispatched_qty == 0.0 and second.legs == ()
    # Once the venue's record settles the first send as executed, the read
    # lagging behind it still does not free the exposure.
    port.executed_unknown = False
    port.executed_by_coid[port.closed[0][3]] = 2
    _run(eng.run_close(_close_env("sell", 2.0, pine_id="Third"), port))
    assert _dispatched(port) == [("10", 2)]
    # The read catches up: the reservation is gone and the book is flat net.
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0), _leg("20", "sell", 1.0, open_time=1.0)])
    _run(eng.run_close(_close_env("sell", 1.0, pine_id="Fourth"), port))
    assert _dispatched(port) == [("10", 2)]


def __test_one_shrink_never_frees_two_closes_of_the_same_leg__(journal):
    """A leg losing one unit settles one of two one-unit closes sent against it, not both.

    Long 3 against short 1 is net long 2. Two one-unit closes go out on the
    long, both recording its size as 3, and the venue cannot settle either.
    The read then shows the long at 2: that unit is the first close's, the
    second is still outstanding, so the book is already flat net and a
    third close must send nothing.
    """
    port = _FakePort([_leg("10", "buy", 3.0, open_time=0.0),
                      _leg("20", "sell", 1.0, open_time=1.0)])
    port.executed_unknown = True
    eng = journal.emulator()
    _run(eng.run_close(_close_env("sell", 1.0), port))
    _run(eng.run_close(_close_env("sell", 1.0, pine_id="Other"), port))
    assert _dispatched(port) == [("10", 1), ("10", 1)]
    port.set_legs([_leg("10", "buy", 2.0, open_time=0.0), _leg("20", "sell", 1.0, open_time=1.0)])
    _run(eng.run_close(_close_env("sell", 1.0, pine_id="Third"), port))
    assert _dispatched(port) == [("10", 1), ("10", 1)]
    # The same shrink is not credited again on the next view either.
    _run(eng.run_close(_close_env("sell", 1.0, pine_id="Fourth"), port))
    assert _dispatched(port) == [("10", 1), ("10", 1)]
    # The second close shows up as well: the book is flat net and stays so.
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0), _leg("20", "sell", 1.0, open_time=1.0)])
    _run(eng.run_close(_close_env("sell", 1.0, pine_id="Fifth"), port))
    assert _dispatched(port) == [("10", 1), ("10", 1)]


def __test_a_restart_still_holds_back_a_close_the_read_does_not_show_yet__(tmp_path):
    """A close sent before a restart still holds its exposure back after it.

    Long 3 against short 1 is net long 2. The close of 2 is dispatched and
    its row finished, the process restarts, and the read still lists the
    long in full while the venue cannot settle the send: a second close of 2
    must send nothing, or both executing would flip the book short.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 3.0, open_time=0.0),
                      _leg("20", "sell", 1.0, open_time=1.0)])
    _run(OneWayEmulator(store_ctx=ctx).run_close(_close_env("sell", 2.0), port))
    assert _dispatched(port) == [("10", 2)]
    port.executed_unknown = True
    restarted = OneWayEmulator(store_ctx=ctx)
    assert _run(restarted.restart_replay(port)) is True
    second = _run(restarted.run_close(_close_env("sell", 2.0, pine_id="Other"), port))
    assert _dispatched(port) == [("10", 2)]
    assert second.dispatched_qty == 0.0 and second.legs == ()
    # The read catches up: the reservation ends and its row is closed.
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0), _leg("20", "sell", 1.0, open_time=1.0)])
    _run(restarted.run_close(_close_env("sell", 1.0, pine_id="Third"), port))
    assert _dispatched(port) == [("10", 2)]
    row = ctx.get_order(port.closed[0][3])
    assert row is not None and row.closed_ts_ms is not None
    store.close()


def __test_a_handed_down_shrink_is_not_credited_again_after_a_restart__(tmp_path):
    """The shrink one close was credited with stays its own across a restart.

    Two one-unit closes go out on a long of 3 against a short of 1. The read
    shows the long at 2: the first close is settled and the second keeps
    holding its unit. A restarted emulator must not credit that same unit
    to the second close, so a further close sends nothing.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 3.0, open_time=0.0),
                      _leg("20", "sell", 1.0, open_time=1.0)])
    port.executed_unknown = True
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_close(_close_env("sell", 1.0), port))
    _run(eng.run_close(_close_env("sell", 1.0, pine_id="Other"), port))
    port.set_legs([_leg("10", "buy", 2.0, open_time=0.0), _leg("20", "sell", 1.0, open_time=1.0)])
    _run(eng.run_close(_close_env("sell", 1.0, pine_id="Third"), port))
    assert _dispatched(port) == [("10", 1), ("10", 1)]
    restarted = OneWayEmulator(store_ctx=ctx)
    _run(restarted.run_close(_close_env("sell", 1.0, pine_id="Fourth"), port))
    assert _dispatched(port) == [("10", 1), ("10", 1)]
    store.close()


def __test_a_stop_inside_the_credit_hand_down_never_frees_one_shrink_twice__(tmp_path, monkeypatch):
    """A process stop between a reservation's release and its hand-down leaves both undone.

    Two one-unit closes go out on a long of 3 against a short of 1, and the
    read then shows the long at 2. The view settles the first close and hands
    its unit down to the second; the process stops in between. A restarted
    emulator must still hold the second close, so a further close sends
    nothing.
    """
    class _ProcessStop(BaseException):
        pass

    def _stop(*_args, **_kwargs):
        raise _ProcessStop("process stopped")

    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 3.0, open_time=0.0),
                      _leg("20", "sell", 1.0, open_time=1.0)])
    port.executed_unknown = True
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_close(_close_env("sell", 1.0), port))
    _run(eng.run_close(_close_env("sell", 1.0, pine_id="Other"), port))
    port.set_legs([_leg("10", "buy", 2.0, open_time=0.0), _leg("20", "sell", 1.0, open_time=1.0)])
    monkeypatch.setattr(one_way_emulator_module, "lower_close_leg_send_pre_volume", _stop)
    with pytest.raises(_ProcessStop):
        _run(eng.run_close(_close_env("sell", 1.0, pine_id="Third"), port))
    monkeypatch.undo()
    restarted = OneWayEmulator(store_ctx=ctx)
    _run(restarted.run_close(_close_env("sell", 1.0, pine_id="Fourth"), port))
    assert _dispatched(port) == [("10", 1), ("10", 1)]
    store.close()


def __test_an_entry_never_opens_next_to_an_opposing_leg_a_close_still_holds__(journal):
    """A buy whose opposing short is held by an unsettled close opens only once the short is gone.

    A close of the whole short of 2 is dispatched; the read still lists the
    short and the venue cannot settle the send. A buy of 3 must neither open
    beside the short (a failed close would leave a hedge) nor close the short
    again: it opens once the read shows the short gone.
    """
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = journal.emulator()
    close = CloseIntent(pine_id="Short", symbol="EURUSD", side="buy", qty=2.0)
    _run(eng.run_close(DispatchEnvelope(intent=close, run_tag="t000", bar_ts_ms=500), port))
    port.executed_unknown = True
    res = _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert res.opened_orders == () and port.placed == []
    _run(eng.drain_residual_opens(port))
    assert _dispatched(port) == [("20", 2)] and port.placed == []
    port.set_legs([])
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 3.0)]
    assert _dispatched(port) == [("20", 2)]
    assert _live_residuals(eng) == []


def __test_a_close_the_drain_sends_itself_comes_off_the_reversal_open__(journal):
    """A deferred reversal opens only what its combined order leaves after the closes it sends.

    A close of the whole short of 2 is dispatched for another intent and a
    buy of 3 waits behind it. The venue then proves that close executed
    nothing: the drain closes the short itself under the reversal, so the
    combined order of 3 is the close of 2 plus an open of 1, never an open of
    3 on top of it.
    """
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = journal.emulator()
    close = CloseIntent(pine_id="Short", symbol="EURUSD", side="buy", qty=2.0)
    _run(eng.run_close(DispatchEnvelope(intent=close, run_tag="t000", bar_ts_ms=500), port))
    port.executed_unknown = True
    res = _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert res.opened_orders == () and port.placed == []
    # The earlier close executed nothing: the short is the reversal's to close.
    port.executed_unknown = False
    _run(eng.drain_residual_opens(port))
    assert _dispatched(port) == [("20", 2), ("20", 2)] and port.placed == []
    port.set_legs([])
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 1.0)]
    assert _live_residuals(eng) == []


def __test_consecutive_replay_passes_never_spend_one_net_budget_twice__(tmp_path):
    """A replay pass leaves the net exposure an earlier pass already sent a close against.

    Two longs of 1 against a short of 1 are net long 1, with a pending close
    row on each long. The first pass re-sends the first row (the venue says
    it executed nothing) and cannot decide the second. In the next pass the
    first re-send is still outstanding and the read still lists its leg, so
    the second row must not send another close: both executing would turn
    the book short.
    """
    class _PerLegEvidencePort(_FakePort):
        def __init__(self, legs):
            super().__init__(legs)
            self.unknown_legs: set[str] = set()

        async def close_leg_executed(self, symbol, leg_id, coids, since_ms):
            if leg_id in self.unknown_legs:
                return None
            return await super().close_leg_executed(symbol, leg_id, coids, since_ms)

    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=1, qty=1.0)
    _pending_leg_row(ctx, leg_id="11", volume=1, qty=1.0)
    port = _PerLegEvidencePort([_leg("10", "buy", 1.0, open_time=0.0),
                                _leg("11", "buy", 1.0, open_time=1.0),
                                _leg("20", "sell", 1.0, open_time=2.0)])
    port.unknown_legs = {"11"}
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is False
    assert _dispatched(port) == [("10", 1)]
    port.unknown_legs = {"10"}
    _run(eng.restart_replay(port))
    assert _dispatched(port) == [("10", 1)]
    store.close()


def __test_an_executed_close_never_holds_a_newer_position_on_a_reused_leg_id__(
        journal, monkeypatch):
    """A whole-leg close the venue settled stops holding the leg once the read lag has passed.

    A venue with one position per side reuses the leg id: the close of the
    whole long executes, the long reopens under the same id at the same
    size, and no read ever shows the leg shrunk by the old send. Inside the
    read-lag bound the send still holds the leg back (the read may lag);
    past it a close of the newer position goes out.
    """
    clock = [1_000 * 1_000_000_000]
    monkeypatch.setattr(one_way_emulator_module, "time_ns", lambda: clock[0])
    port = _FakePort([_leg("1", "buy", 1.0, open_time=0.0, price=1691.0)])
    eng = journal.emulator()
    _run(eng.run_close(_close_env("sell", 1.0), port))
    assert _dispatched(port) == [("1", 1)]
    port.executed_by_coid[port.closed[0][3]] = 1
    port.set_legs([_leg("1", "buy", 1.0, open_time=0.0, price=1662.0)])
    clock[0] += 5 * 1_000_000_000
    held = _run(eng.run_close(_close_env("sell", 1.0, pine_id="Other"), port))
    assert _dispatched(port) == [("1", 1)]
    assert held.legs == ()
    clock[0] += int(one_way_emulator_module.SETTLED_CLOSE_READ_LAG_S * 1_000_000_000)
    freed = _run(eng.run_close(_close_env("sell", 1.0, pine_id="Third"), port))
    assert _dispatched(port) == [("1", 1), ("1", 1)]
    assert freed.dispatched_qty == 1.0


def __test_a_close_the_venue_settles_as_unexecuted_frees_its_reservation__(journal):
    """A send the venue records as not executed no longer holds exposure back."""
    port = _FakePort([_leg("10", "buy", 3.0, open_time=0.0)])
    eng = journal.emulator()
    _run(eng.run_close(_close_env("sell", 2.0), port))
    _run(eng.run_close(_close_env("sell", 2.0, pine_id="Other"), port))
    assert _dispatched(port) == [("10", 2), ("10", 2)]


def __test_a_whole_leg_close_that_would_flip_the_net_is_not_sent__(monkeypatch):
    """On a whole-leg-only port a close is never widened past the net exposure."""
    warnings: list[str] = []
    monkeypatch.setattr(
        "pynecore.core.broker.one_way_emulator._blog_warning",
        lambda msg, *args, **_kw: warnings.append(msg % args),
    )
    port = _FakePort([_leg("10", "buy", 10.0, open_time=0.0),
                      _leg("20", "sell", 9.0, open_time=1.0)])
    port.supports_partial_leg_close = False
    eng = OneWayEmulator(store_ctx=None)
    with pytest.raises(OrderSkippedByPlugin):
        _run(eng.run_close(_close_env("sell", 1.0), port))
    assert port.closed == []
    assert len([w for w in warnings if "would flip the net position" in w]) == 1
    # The mirror through a reversal-shaped reduce: net short 1, a buy of 1.
    port = _FakePort([_leg("20", "sell", 10.0, open_time=0.0),
                      _leg("10", "buy", 9.0, open_time=1.0)])
    port.supports_partial_leg_close = False
    with pytest.raises(OrderSkippedByPlugin):
        _run(eng.run_reversal(_entry_env("buy", 1.0), port))
    assert port.closed == [] and port.placed == []


def __test_a_close_larger_than_the_net_never_flips_it__():
    """A close is capped at its side's net exposure, whole legs in the plan included.

    Long legs of four and six against a short leg of nine net to one long. A
    close of four would take the whole first leg and leave three short; it
    closes the one unit of net exposure, the rest reported as a shortfall.
    On a whole-leg-only port no leg fits inside that one unit, so nothing goes
    out.
    """
    legs = [_leg("10", "buy", 4.0, open_time=0.0), _leg("11", "buy", 6.0, open_time=1.0),
            _leg("20", "sell", 9.0, open_time=2.0)]
    port = _FakePort(legs)
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_close(_close_env("sell", 4.0), port))
    assert _dispatched(port) == [("10", 1)]
    assert res.shortfall == pytest.approx(3.0)
    port = _FakePort(legs)
    port.supports_partial_leg_close = False
    with pytest.raises(OrderSkippedByPlugin):
        _run(eng.run_close(_close_env("sell", 4.0), port))
    assert port.closed == []


def __test_a_close_the_plan_cut_short_records_the_volume_it_was_asked_for__():
    """The leg rows record the close's request next to the clipped plan.

    A close of four against a net of one sends one unit. Its rows record four
    units as the volume the close was asked for (and one as the fan's), so a
    held trigger close settled from them reads one of four executed
    (``'partial'``), never complete.
    """
    from pynecore.core.broker.store_helpers import (
        EXTRAS_KEY_CLOSE_FAN_VOLUME, EXTRAS_KEY_CLOSE_REQUESTED_VOLUME,
    )
    legs = [_leg("10", "buy", 4.0, open_time=0.0), _leg("11", "buy", 6.0, open_time=1.0),
            _leg("20", "sell", 9.0, open_time=2.0)]
    port = _FakePort(legs)
    eng = OneWayEmulator(store_ctx=None)
    _run(eng.run_close(_close_env("sell", 4.0), port))
    assert _dispatched(port) == [("10", 1)]
    rows = [row for _sym, _leg_id, _volume, coid in port.closed
            if (row := eng._close_journal.get_order(coid)) is not None]  # noqa
    assert rows
    assert {(row.extras or {})[EXTRAS_KEY_CLOSE_REQUESTED_VOLUME] for row in rows} == {4}
    assert {(row.extras or {})[EXTRAS_KEY_CLOSE_FAN_VOLUME] for row in rows} == {1}


def __test_a_whole_position_close_of_a_shared_venue_position_is_not_sent__():
    """A whole-position-only port never closes a venue position the run only partly owns."""
    port = _FakePort([_leg("1", "buy", 2.0, venue_qty=10.0)])
    port.supports_partial_leg_close = False
    eng = OneWayEmulator(store_ctx=None)
    with pytest.raises(OrderSkippedByPlugin):
        _run(eng.run_close(_close_env("sell", 2.0), port))
    assert port.closed == []
