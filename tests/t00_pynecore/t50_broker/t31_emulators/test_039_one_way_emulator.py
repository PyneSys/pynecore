"""
One-way emulator: close fan-out and restart replay

Unit + persistence tests for :class:`OneWayEmulator` — the engine that fans a
Pine ``CloseIntent`` out across a hedging account's legs and owns the
persist-first close-leg ledger.

The first group drives ``run_close`` against a fake :class:`PositionPort` with
``store_ctx=None`` (pure orchestration: FIFO fan-out, partial reduce, flat
no-op, below-grid skip, shortfall). The second uses a real on-disk
:class:`~pynecore.core.broker.storage.BrokerStore` to verify the close-leg rows
persist and that ``restart_replay`` resumes an interrupted fan-out — re-dispatching a still-open
leg's residual, finalising a vanished leg without re-closing it, and staying
idempotent across repeated replays.
"""
import asyncio

import pytest

from pynecore.core.broker.exceptions import (
    ExchangeOrderRejectedError,
    OrderDispositionUnknownError,
    OrderSkippedByPlugin,
)
from pynecore.core.broker.idempotency import KIND_CLOSE
from pynecore.core.broker.models import CloseIntent, DispatchEnvelope
from pynecore.core.broker.one_way_emulator import CloseFanResult, OneWayEmulator
from pynecore.core.broker.store_helpers import iter_active_close_legs, iter_active_residual_opens

from ._one_way_harness import (
    _assert_close_leg_rows_finalised,
    _close_env,
    _dispatched,
    _entry_env,
    _FakePort,
    _leg,
    _leg_skip,
    _make_store,
    _pending_leg_row,
    _rows_live_at_send,
    _run,
)


# === run_close — pure orchestration (store_ctx=None) ====================

def __test_run_close_fans_out_fifo__():
    """``run_close`` fans the close volume across long legs in FIFO order."""
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_close(_close_env("sell", 3.0), port))
    assert res.legs == (("10", 2), ("11", 1))
    assert _dispatched(port) == [("10", 2), ("11", 1)]
    assert res.shortfall == 0.0 and res.skipped is False


def __test_run_close_partial_targets_oldest_leg__():
    """A partial close reduces only the oldest leg, leaving the rest open."""
    port = _FakePort([_leg("10", "buy", 3.0, open_time=0.0),
                      _leg("11", "buy", 2.0, open_time=1.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_close(_close_env("sell", 2.0), port))
    assert _dispatched(port) == [("10", 2)]
    assert res.legs == (("10", 2),)


def __test_run_close_short_reduces_sell_legs__():
    """A ``side='buy'`` close reduces the sell legs, closing a short position."""
    # CloseIntent.side='buy' closes a short -> the legs to reduce are the sells.
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    _run(eng.run_close(_close_env("buy", 2.0), port))
    assert _dispatched(port) == [("20", 2)]


def __test_run_close_flat_is_noop__():
    """Closing a flat book dispatches no orders and returns an empty result."""
    port = _FakePort([])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_close(_close_env("sell", 1.0), port))
    assert res == CloseFanResult(
        legs=(), dispatched_qty=0.0, shortfall=0.0, skipped=False,
    )
    assert port.closed == []


def __test_run_close_below_grid_skips_without_order__():
    """A close below the broker minimum is skipped with no order dispatched."""
    port = _FakePort([_leg("10", "buy", 0.4, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_close(_close_env("sell", 0.4), port))
    assert res.skipped is True
    assert port.closed == []


def __test_run_close_reports_dispatched_qty_in_pine_units__():
    """``dispatched_qty`` stays in Pine units on a non-identity volume grid.

    ``legs`` carries the broker's integer grid volumes (centi-units here),
    but the caller compares the fan's size against Pine-unit fill
    quantities — so the result must expose the plan's Pine total, not the
    scaled leg volumes.
    """
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    port.volume_scale = 100
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_close(_close_env("sell", 3.0), port))
    assert res.legs == (("10", 200), ("11", 100))
    assert res.dispatched_qty == 3.0
    # A broker-holds-less plan reports only what the legs could cover.
    port2 = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    port2.volume_scale = 100
    res2 = _run(eng.run_close(_close_env("sell", 3.0), port2))
    assert res2.dispatched_qty == 1.0 and res2.shortfall == 2.0


def __test_run_close_shortfall_surfaced_not_halted__():
    """When the broker holds less than owed, close what is open and report the shortfall."""
    # Broker holds less than Pine believes: close what is open, report the rest.
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_close(_close_env("sell", 3.0), port))
    assert _dispatched(port) == [("10", 1)]
    assert res.shortfall == 2.0 and res.skipped is False


def __test_run_close_partial_leg_unsupported_closes_the_whole_leg__(monkeypatch):
    """A slice of a leg on a no-partial port closes that leg whole, with a warning."""
    warnings: list[str] = []
    monkeypatch.setattr(
        "pynecore.core.broker.one_way_emulator._blog_warning",
        lambda msg, *args, **_kw: warnings.append(msg % args),
    )
    port = _FakePort([_leg("10", "buy", 3.0, open_time=0.0),
                      _leg("11", "buy", 2.0, open_time=1.0)])
    port.supports_partial_leg_close = False
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_close(_close_env("sell", 2.0), port))
    assert _dispatched(port) == [("10", 3)]
    assert res.dispatched_qty == 3.0 and res.skipped is False
    assert len([w for w in warnings if "whole leg is closed" in w]) == 1


def __test_run_close_past_a_whole_leg_widens_only_the_sliced_leg__():
    """Whole legs of the plan stay as planned; only the sliced leg is widened."""
    port = _FakePort([_leg("10", "buy", 3.0, open_time=0.0),
                      _leg("11", "buy", 2.0, open_time=1.0),
                      _leg("12", "buy", 1.0, open_time=2.0)])
    port.supports_partial_leg_close = False
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_close(_close_env("sell", 4.0), port))
    assert _dispatched(port) == [("10", 3), ("11", 2)]
    assert res.dispatched_qty == 5.0


def __test_run_close_whole_legs_pass_without_partial_support__():
    """A whole-leg-only plan dispatches normally on a no-partial port."""
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    port.supports_partial_leg_close = False
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_close(_close_env("sell", 3.0), port))
    assert _dispatched(port) == [("10", 2), ("11", 1)]
    assert res.skipped is False


def __test_run_close_of_one_entry_closes_that_entrys_leg__():
    """``strategy.close("B")`` closes B's attributed leg, not the older leg of A.

    The fill settles B's binding, so a FIFO pick of A's leg would leave B's
    leg open while B's exits are retired, and A's exits never cover a leg
    attributed to B: the surviving leg would stay unprotected.
    """
    legs = [_leg("1", "buy", 1.0, open_time=1.0, entry_id="A"),
            _leg("2", "buy", 1.0, open_time=2.0, entry_id="B")]
    port = _FakePort(legs)
    eng = OneWayEmulator(store_ctx=None)
    _run(eng.run_close(_close_env("sell", 1.0, pine_id="B"), port))
    assert _dispatched(port) == [("2", 1)]
    # A larger close of B takes B's leg first, then the rest FIFO.
    port = _FakePort(legs)
    _run(eng.run_close(_close_env("sell", 2.0, pine_id="B"), port))
    assert _dispatched(port) == [("2", 1), ("1", 1)]
    # An engine close aimed at one entry follows its target entry.
    port = _FakePort(legs)
    intent = CloseIntent(pine_id="B-X", symbol="EURUSD", side="sell", qty=1.0,
                         synthetic_kind='marketable_exit', target_entry_id="B")
    _run(eng.run_close(DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000), port))
    assert _dispatched(port) == [("2", 1)]
    # ``strategy.close_all`` (empty pine_id) stays FIFO.
    port = _FakePort(legs)
    _run(eng.run_close(_close_env("sell", 1.0, pine_id=""), port))
    assert _dispatched(port) == [("1", 1)]


def __test_defensive_close_closes_the_leg_it_targets__():
    """A defensive close of B's unprotected leg closes that leg, not the older leg of A.

    The defensive-close marker settles B's binding, so a FIFO pick of A's
    leg would leave B's leg open and unprotected while the book counts it
    closed. A defensive close larger than its target (the leg shrank) closes
    only the target and reports the rest as shortfall.
    """
    legs = [_leg("1", "buy", 1.0, open_time=1.0, entry_id="A"),
            _leg("2", "buy", 1.0, open_time=2.0, entry_id="B"),
            _leg("3", "buy", 1.0, open_time=3.0, entry_id="B")]
    eng = OneWayEmulator(store_ctx=None)

    def defensive(qty: float, leg_id: str) -> DispatchEnvelope:
        intent = CloseIntent(
            pine_id=f"__pyne_defensive_close__{leg_id}", symbol="EURUSD", side="sell",
            qty=qty, immediately=True, synthetic_kind='defensive_close',
            target_position_coid="__pyne_orphan__EURUSD__B", target_exchange_id=leg_id,
            target_leg_id=leg_id,
        )
        return DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000)

    port = _FakePort(legs)
    _run(eng.run_close(defensive(1.0, "3"), port))
    assert _dispatched(port) == [("3", 1)]
    port = _FakePort(legs)
    fan = _run(eng.run_close(defensive(3.0, "3"), port))
    assert _dispatched(port) == [("3", 1)]
    assert fan.shortfall == 2.0


def __test_defensive_close_of_a_vanished_leg_closes_no_sibling__():
    """A defensive close whose target leg is gone dispatches nothing.

    The target closed between the bracket rejection and the close's fresh
    leg read; the remaining leg of A is a separate holding and must not be
    liquidated in its place. The whole quantity is reported as shortfall.
    """
    eng = OneWayEmulator(store_ctx=None)
    port = _FakePort([_leg("1", "buy", 1.0, open_time=1.0, entry_id="A")])
    intent = CloseIntent(
        pine_id="__pyne_defensive_close__2", symbol="EURUSD", side="sell",
        qty=1.0, immediately=True, synthetic_kind='defensive_close',
        target_position_coid="__pyne_orphan__EURUSD__B", target_exchange_id="2",
        target_leg_id="2",
    )
    fan = _run(eng.run_close(
        DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000), port,
    ))
    assert _dispatched(port) == []
    assert fan.legs == ()
    assert fan.shortfall == 1.0


# === Persistence + restart replay =======================================

def __test_run_close_persists_and_finalises_leg_rows__(tmp_path):
    """``run_close`` persists each close-leg row before its send and finalises all on success."""
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    at_send = _rows_live_at_send(ctx, port)
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_close(_close_env("sell", 3.0), port))
    assert _dispatched(port) == [("10", 2), ("11", 1)]
    assert at_send == [("10", True, True), ("11", True, True)], "a close went out before its row"
    # Every dispatched leg row was finalised — nothing left for replay.
    assert list(iter_active_close_legs(ctx)) == []
    _assert_close_leg_rows_finalised(ctx, port)
    store.close()


def __test_restart_replay_redispatches_still_open_leg__(tmp_path):
    """Restart replay re-dispatches a pending close leg still open on the broker, exactly once."""
    # Crash sim: a pending close-leg row whose dispatch never acked; the leg is
    # still open on the broker -> replay re-dispatches and finalises it. A
    # second replay finds no pending row and sends nothing.
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=2, qty=2.0)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.restart_replay(port))
    assert _dispatched(port) == [("10", 2)]
    assert list(iter_active_close_legs(ctx)) == []
    _run(eng.restart_replay(port))
    assert _dispatched(port) == [("10", 2)], "the second replay dispatched again"
    store.close()


def __test_restart_replay_finalises_vanished_leg_without_redispatch__(tmp_path):
    """Restart replay finalises a vanished close leg without re-dispatching it."""
    # The leg is GONE (the close landed before the crash) -> no re-dispatch.
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=2, qty=2.0)
    port = _FakePort([])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.restart_replay(port))
    assert port.closed == []
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_restart_replay_redispatches_only_residual_for_partly_closed_leg__(tmp_path):
    """Restart replay re-dispatches only the still-open residual of a partly-closed leg."""
    # The leg was partly closed before the crash: only 1.0 of the owed 3 remains
    # open -> re-dispatch min(persisted 3, live 1) = 1, never the full 3.
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=3, qty=3.0)
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.restart_replay(port))
    assert _dispatched(port) == [("10", 1)]
    store.close()


def __test_restart_replay_keeps_refused_close_leg_pending__(tmp_path):
    """A replayed close the exchange refuses stays pending and is retried by the next replay.

    A bot restarted into a closed market (symbol holiday) gets its owed close
    refused; the refusal must not settle the row (the leg is still open) and
    must not halt the startup — the next replay, once trading resumes, closes
    the leg exactly once.
    """
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=2, qty=2.0)
    port = _FakePort(
        [_leg("10", "buy", 2.0, open_time=0.0)],
        fail_close_leg=ExchangeOrderRejectedError("SYMBOL_HAS_HOLIDAY"),
    )
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is False
    assert port.closed == []
    assert [row.client_order_id for row in iter_active_close_legs(ctx)] == ["t000-x-y-c:10"]
    # Trading resumed: the same row is replayed and settled.
    port._fail_close_leg = None
    assert _run(eng.restart_replay(port)) is True
    assert _dispatched(port) == [("10", 2)]
    assert list(iter_active_close_legs(ctx)) == []
    # A settled replay reports completion on every later pass.
    assert _run(eng.restart_replay(port)) is True
    assert _dispatched(port) == [("10", 2)]
    store.close()


def __test_restart_replay_never_repeats_an_executed_partial_close__(tmp_path):
    """A partial close that executed before the crash is not sent again.

    Four of a ten-unit leg were closed, the venue executed them, and the
    process died before the ack: the leg is six now. Capping the replay at the
    live size would send four again and leave two; the replay reads the
    executed part from the leg's recorded size and sends nothing.
    """
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=10)
    port = _FakePort([_leg("10", "buy", 6.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is True
    assert port.closed == []
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_restart_replay_trusts_the_venue_record_over_a_grown_leg__(tmp_path):
    """A leg that grew after the close still counts the close the venue executed.

    The four-unit close executed, and an add filled on the same venue position
    (hedge-mode side positions grow): the leg went 10 -> 12 -> 8, so its size
    shows only two units gone. The venue's record of the close's own id says
    four executed, and nothing is re-sent.
    """
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=10)
    port = _FakePort([_leg("10", "buy", 8.0, open_time=0.0)])
    port.executed_by_coid["t000-x-y-c:10"] = 4
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is True
    assert port.closed == []
    assert port.executed_queries == [("10", ("t000-x-y-c:10",))]
    store.close()


def __test_restart_replay_sends_only_the_unexecuted_part_under_a_new_id__(tmp_path):
    """A close the venue executed in part is completed under a fresh attempt id.

    The id is recorded on the row before the send, so a second crash leaves a
    replay that asks the venue about both sends before it sends anything.
    """
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=12)
    # One of the four executed, and an add of one filled since: 12 -> 13 -> 12.
    port = _FakePort([_leg("10", "buy", 12.0, open_time=0.0)])
    port.executed_by_coid["t000-x-y-c:10"] = 1
    port._fail_close_leg = OrderDispositionUnknownError("timeout", client_order_id="x")
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.restart_replay(port))
    [row] = list(iter_active_close_legs(ctx))
    assert row.extras["close_leg_attempts"] == ["t000-x-y-c:10", "t000-x-y-c:10#r1"]
    # The re-send of three executed after all; the next replay sends nothing.
    port._fail_close_leg = None
    port.executed_by_coid["t000-x-y-c:10#r1"] = 3
    port.set_legs([_leg("10", "buy", 9.0, open_time=0.0)])
    assert _run(eng.restart_replay(port)) is True
    assert port.closed == []
    assert port.executed_queries[-1] == ("10", ("t000-x-y-c:10", "t000-x-y-c:10#r1"))
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_restart_replay_completes_a_partly_executed_close__(tmp_path):
    """The part of a close the venue provably did not execute is sent once."""
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=10)
    port = _FakePort([_leg("10", "buy", 9.0, open_time=0.0)])
    port.executed_by_coid["t000-x-y-c:10"] = 1
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is True
    assert port.closed == [("EURUSD", "10", 3, "t000-x-y-c:10#r1")]
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_restart_replay_waits_when_the_close_outcome_is_unknown__(tmp_path):
    """No evidence of what the close executed: nothing is sent, the row waits.

    The venue cannot settle the close yet and the leg's size does not account
    for it: a re-send could close the leg twice, so the replay reports itself
    incomplete (the bot is not halted) and asks again on the next sync.
    """
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=10)
    port = _FakePort([_leg("10", "buy", 10.0, open_time=0.0)])
    port.executed_unknown = True
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is False
    assert _run(eng.restart_replay(port)) is False
    assert port.closed == []
    assert [row.client_order_id for row in iter_active_close_legs(ctx)] == ["t000-x-y-c:10"]
    # The venue now shows the close never executed: the owed close goes out once.
    port.executed_unknown = False
    assert _run(eng.restart_replay(port)) is True
    assert port.closed == [("EURUSD", "10", 4, "t000-x-y-c:10#r1")]
    store.close()


def __test_restart_replay_settles_an_unknown_outcome_the_leg_size_proves__(tmp_path):
    """The venue cannot answer, but the leg already lost the whole close: settled, nothing sent."""
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=10)
    port = _FakePort([_leg("10", "buy", 6.0, open_time=0.0)])
    port.executed_unknown = True
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is True
    assert port.closed == []
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_overlapping_replays_never_send_the_same_close_twice__(tmp_path):
    """A replay still running when the next starts owns its row; the second sends nothing.

    The engine's bridge can stop waiting for a slow replay while it keeps
    running, and the next sync starts another. Both would read the same
    attempts and send the same remainder under the same new id.
    """
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=10)

    class _SlowPort(_FakePort):
        def __init__(self, legs) -> None:
            super().__init__(legs)
            self.gate = asyncio.Event()

        async def close_leg_executed(self, symbol, leg_id, coids, since_ms):
            await self.gate.wait()
            return 0

    async def scenario(port: _SlowPort) -> tuple[bool, bool]:
        eng = OneWayEmulator(store_ctx=ctx)
        first = asyncio.create_task(eng.restart_replay(port))
        await asyncio.sleep(0)
        second = await eng.restart_replay(port)
        port.gate.set()
        return await first, second

    port = _SlowPort([_leg("10", "buy", 10.0, open_time=0.0)])
    assert _run(scenario(port)) == (True, False)
    assert port.closed == [("EURUSD", "10", 4, "t000-x-y-c:10#r1")]
    store.close()


def __test_a_refired_leg_guard_never_resends_a_close_of_unknown_outcome__(tmp_path):
    """A software guard firing again after an unknown close sends only what is provably owed.

    The first close ended without a verdict and the position read does not
    show it yet. Re-sending the guard's quantity under the same id could close
    the leg twice on a venue that does not dedup it: the repeat waits for the
    venue's record, and sends nothing once that shows the close executed.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 10.0, open_time=0.0),
                      _leg("20", "sell", 4.0, open_time=1.0)],
                     fail_close_leg=OrderDispositionUnknownError("timeout", client_order_id="x"))
    intent = CloseIntent(pine_id="__pyne_leg_guard__10", symbol="EURUSD", side="sell",
                         qty=6.0, immediately=True, synthetic_kind='leg_guard',
                         target_leg_id="10")
    envelope = DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000)
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_close(envelope, port))
    [row] = list(iter_active_close_legs(ctx))
    port._fail_close_leg = None
    port.executed_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_close(envelope, port))
    assert port.closed == []
    port.executed_unknown = False
    port.executed_by_coid[row.client_order_id] = 6
    res = _run(eng.run_close(envelope, port))
    assert port.closed == [] and res.legs == (("10", 0),) and res.skipped is False
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_the_residual_drain_settles_an_unknown_reversal_close_first__(tmp_path):
    """The in-session residual drain never re-sends a reversal close blindly.

    The reversal's close ended without a verdict. The drain neither re-closes
    the leg under the same id nor opens the residual while that close cannot
    be settled; once the venue shows it never executed, the owed close goes out
    once under a new id. That close is only dispatched, so the residual opens
    on a later pass, once the book shows the opposing leg gone.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("20", "sell", 1.0, open_time=0.0)],
                     fail_close_leg=OrderDispositionUnknownError("timeout", client_order_id="x"))
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    [row] = list(iter_active_close_legs(ctx))
    port._fail_close_leg = None
    port.executed_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.drain_residual_opens(port))
    assert port.closed == [] and port.placed == []
    assert len(list(iter_active_residual_opens(ctx))) == 1
    port.executed_unknown = False
    _run(eng.drain_residual_opens(port))
    assert port.closed == [("EURUSD", "20", 1, f"{row.client_order_id}#r1")]
    assert port.placed == []
    assert len(list(iter_active_residual_opens(ctx))) == 1
    assert list(iter_active_close_legs(ctx)) == []
    # The re-sent close filled: the next pass opens the residual, once.
    port.set_legs([])
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 2.0)]
    assert port.closed == [("EURUSD", "20", 1, f"{row.client_order_id}#r1")]
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def _guard_env(qty: float) -> DispatchEnvelope:
    intent = CloseIntent(pine_id="__pyne_leg_guard__10", symbol="EURUSD", side="sell",
                         qty=qty, immediately=True, synthetic_kind='leg_guard',
                         target_leg_id="10")
    return DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000)


def __test_a_refired_guard_without_a_store_never_resends_a_close_of_unknown_outcome__():
    """A run without a store keeps the close's sends in memory: the repeat waits for evidence.

    Without a row the guard re-firing on the next price would send the same
    six units again under the same id while the first close's outcome is
    still unknown.
    """
    port = _FakePort([_leg("10", "buy", 10.0, open_time=0.0),
                      _leg("20", "sell", 4.0, open_time=1.0)],
                     fail_close_leg=OrderDispositionUnknownError("timeout", client_order_id="x"))
    eng = OneWayEmulator(store_ctx=None)
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_close(_guard_env(6.0), port))
    port._fail_close_leg = None
    port.executed_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_close(_guard_env(6.0), port))
    assert port.closed == []
    [(_leg_id, (coid,))] = port.executed_queries
    port.executed_unknown = False
    port.executed_by_coid[coid] = 6
    res = _run(eng.run_close(_guard_env(6.0), port))
    assert port.closed == [] and res.legs == (("10", 0),) and res.dispatched_qty == 0.0


def __test_a_settled_close_retry_never_sends_more_than_is_safe_now__(tmp_path):
    """The owed part of an earlier close is capped by what the fresh plan may close.

    The guard's six-unit close provably never executed, but an opposing leg
    grew meanwhile and only one unit of the long survives the netting: the
    retry sends one, never six (which would flip the position five short),
    and the fan reports the one it sent.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 10.0, open_time=0.0),
                      _leg("20", "sell", 4.0, open_time=1.0)],
                     fail_close_leg=OrderDispositionUnknownError("timeout", client_order_id="x"))
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_close(_guard_env(6.0), port))
    [row] = list(iter_active_close_legs(ctx))
    port._fail_close_leg = None
    port.set_legs([_leg("10", "buy", 10.0, open_time=0.0),
                   _leg("20", "sell", 9.0, open_time=1.0)])
    res = _run(eng.run_close(_guard_env(6.0), port))
    assert port.closed == [("EURUSD", "10", 1, f"{row.client_order_id}#r1")]
    assert res.legs == (("10", 1),) and res.dispatched_qty == 1.0
    store.close()


def __test_a_reopened_close_row_is_judged_from_its_first_send__(tmp_path):
    """A repeat of a settled close asks the venue from the first send, not from the reopen.

    Reopening the row restarts its creation time; a venue asked from then
    would miss the earlier send's executions and the repeat would close the
    leg again.
    """
    class _SincePort(_FakePort):
        def __init__(self, legs) -> None:
            super().__init__(legs)
            self.since: list[int] = []

        async def close_leg_executed(self, symbol, leg_id, coids, since_ms):
            self.since.append(since_ms)
            return await super().close_leg_executed(symbol, leg_id, coids, since_ms)

    store, ctx = _make_store(tmp_path)
    port = _SincePort([_leg("10", "buy", 10.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_close(_guard_env(6.0), port))
    [(_sym, _leg_id, _volume, coid)] = port.closed
    row = ctx.get_order(coid)
    # The row stays live while its send is reserved (the read does not show it).
    assert row is not None and row.extras["close_leg_state"] == "dispatched"
    first_send = row.extras["close_leg_since_ms"]
    # The guard fires again before the fill is visible in the book.
    port.executed_by_coid[coid] = 6
    res = _run(eng.run_close(_guard_env(6.0), port))
    assert port.since == [first_send]
    assert res.legs == (("10", 0),) and len(port.closed) == 1
    store.close()


def __test_restart_replay_never_flips_the_net_position__(tmp_path):
    """A replayed close is capped by the net exposure of its side in the fresh read.

    The four-unit close provably never executed, but an opposing leg of eight
    now offsets most of the ten-unit long: only two may close without turning
    the position short.
    """
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=10)
    port = _FakePort([_leg("10", "buy", 10.0, open_time=0.0),
                      _leg("20", "sell", 8.0, open_time=1.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is True
    assert port.closed == [("EURUSD", "10", 2, "t000-x-y-c:10#r1")]
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_restart_replay_never_flips_the_net_position_on_a_whole_leg_port__(tmp_path):
    """A port that only closes whole legs gets no re-send whose whole leg would flip the net.

    Two units of the ten-unit long may close against the eight-unit short,
    but the port would close all ten and leave the account eight short.
    """
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=10)
    port = _FakePort([_leg("10", "buy", 10.0, open_time=0.0),
                      _leg("20", "sell", 8.0, open_time=1.0)])
    port.supports_partial_leg_close = False
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is True
    assert port.closed == []
    store.close()


def __test_a_whole_leg_port_re_send_closes_the_whole_leg_when_that_is_safe__(tmp_path):
    """The owed part of a close is sent as the whole leg where that keeps the net side."""
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=10)
    port = _FakePort([_leg("10", "buy", 10.0, open_time=0.0)])
    port.supports_partial_leg_close = False
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is True
    assert port.closed == [("EURUSD", "10", 10, "t000-x-y-c:10#r1")]
    store.close()


def __test_a_whole_leg_port_re_send_never_closes_exposure_the_run_does_not_own__(tmp_path):
    """No re-send on a whole-position port whose venue position holds foreign exposure."""
    store, ctx = _make_store(tmp_path)
    _pending_leg_row(ctx, leg_id="10", volume=4, qty=4.0, pre_volume=10)
    port = _FakePort([_leg("10", "buy", 10.0, open_time=0.0, venue_qty=15.0)])
    port.supports_partial_leg_close = False
    eng = OneWayEmulator(store_ctx=ctx)
    assert _run(eng.restart_replay(port)) is True
    assert port.closed == []
    store.close()


def _skipped_close_env(side, qty, *, synthetic_kind, pine_id="Long") -> DispatchEnvelope:
    if synthetic_kind == 'defensive_close':
        intent = CloseIntent(pine_id=pine_id, symbol="EURUSD", side=side, qty=qty,
                             synthetic_kind=synthetic_kind,
                             target_position_coid="t000-x-y-e")
    else:
        intent = CloseIntent(pine_id=pine_id, symbol="EURUSD", side=side, qty=qty,
                             synthetic_kind=synthetic_kind, target_entry_id=pine_id)
    return DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000)


def __test_run_close_partial_trigger_leg_skip_is_non_halting_and_discharges_the_row__(tmp_path):
    """A plugin-skipped leg on an engine-trigger partial close propagates as a skip."""
    # Measured live (ctrader cycle 121): the native fail-safe fill locked the
    # leg the engine-trigger partial close targeted, and the plugin's per-leg
    # POSITION_LOCKED skip surfaced as a raw reject through the fan. The skip
    # must reach the engine as-is (re-evaluated next tick, no halt), and the
    # persist-first pending row must not survive for a restart replay to
    # re-close a leg the venue settled itself.
    store, ctx = _make_store(tmp_path)
    env = _skipped_close_env("sell", 1.0, synthetic_kind='partial_trigger')
    port = _FakePort([_leg("20", "buy", 2.0, open_time=0.0)],
                     fail_close_leg=_leg_skip())
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(OrderSkippedByPlugin) as info:
        _run(eng.run_close(env, port))
    assert info.value.reason == "position_locked"
    assert port.closed == []
    assert list(iter_active_close_legs(ctx)) == []
    leg_row = ctx.get_order(f"{env.client_order_id(KIND_CLOSE)}:20")
    assert leg_row is not None and leg_row.closed_ts_ms is not None
    store.close()


def __test_run_close_leg_skip_after_a_dispatched_leg_is_a_partial_success__(tmp_path):
    """A skip on a later leg ends the fan as a partial success, keeping the sent legs."""
    # Leg 10 went on the wire before leg 11 was declined: its fill is coming
    # back, so the caller must own it (order mapping, fill ledger) — the fan
    # returns what it sent instead of raising the skip, and the Pine-unit
    # dispatched quantity covers only the sent leg.
    store, ctx = _make_store(tmp_path)
    env = _skipped_close_env("sell", 3.0, synthetic_kind='partial_trigger')
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)],
                     fail_close_leg=_leg_skip(), fail_close_leg_id="11")
    eng = OneWayEmulator(store_ctx=ctx)
    res = _run(eng.run_close(env, port))
    assert res.legs == (("10", 2),)
    assert res.dispatched_qty == 2.0
    assert res.skipped is False
    assert _dispatched(port) == [("10", 2)]
    assert list(iter_active_close_legs(ctx)) == []
    parent = env.client_order_id(KIND_CLOSE)
    skipped_row = ctx.get_order(f"{parent}:11")
    assert skipped_row is not None and skipped_row.closed_ts_ms is not None
    store.close()


def __test_run_close_defensive_leg_skip_after_a_dispatched_leg_still_rejects__(tmp_path):
    """A non-skippable close keeps the definitive reject even mid-fan."""
    store, ctx = _make_store(tmp_path)
    env = _skipped_close_env("sell", 3.0, synthetic_kind='defensive_close')
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)],
                     fail_close_leg=_leg_skip(), fail_close_leg_id="11")
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(ExchangeOrderRejectedError):
        _run(eng.run_close(env, port))
    assert _dispatched(port) == [("10", 2)]
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_run_close_script_close_leg_skip_is_non_halting__(tmp_path):
    """A plain script close is skippable per leg the same way."""
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("20", "buy", 2.0, open_time=0.0)],
                     fail_close_leg=_leg_skip())
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(OrderSkippedByPlugin):
        _run(eng.run_close(_close_env("sell", 2.0), port))
    assert list(iter_active_close_legs(ctx)) == []
    store.close()


def __test_run_close_defensive_leg_skip_stays_a_definitive_reject__(tmp_path):
    """A defensive close keeps the loud contract: the leg skip becomes a reject."""
    store, ctx = _make_store(tmp_path)
    env = _skipped_close_env("sell", 2.0, synthetic_kind='defensive_close')
    port = _FakePort([_leg("20", "buy", 2.0, open_time=0.0)],
                     fail_close_leg=_leg_skip())
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(ExchangeOrderRejectedError) as info:
        _run(eng.run_close(env, port))
    assert isinstance(info.value.__cause__, OrderSkippedByPlugin)
    assert list(iter_active_close_legs(ctx)) == []
    store.close()
