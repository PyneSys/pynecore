"""
One-way emulator: reversals and the residual-open breadcrumb

``run_reversal`` decomposes a reversal into opposing-leg closes and a
residual open; the residual breadcrumb is replayed at restart and drained
per sync.
"""
import asyncio
from dataclasses import replace

import pytest

from pynecore.core.broker.exceptions import (
    ExchangeConnectionError,
    ExchangeOrderRejectedError,
    OrderDispositionUnknownError,
    OrderSkippedByPlugin,
)
from pynecore.core.broker.idempotency import KIND_CLOSE, KIND_ENTRY, KIND_ENTRY_TRIGGERED
from pynecore.core.broker.models import CloseIntent, DispatchEnvelope, EntryIntent, OrderType
from pynecore.core.broker.one_way_emulator import (
    OneWayEmulator,
    close_leg_attempt_client_order_id,
    close_leg_client_order_id,
)
from pynecore.core.broker.store_helpers import (
    ENTRY_KIND_POSITION,
    EXTRAS_KEY_RESIDUAL_OPEN_ENTRY_COID,
    create_entry_order_row,
    create_residual_open_row,
    iter_active_close_legs,
    iter_active_residual_opens,
)

from ._one_way_harness import (
    _assert_close_leg_rows_finalised,
    _dispatched,
    _entry_env,
    _FakePort,
    _leg,
    _leg_skip,
    _live_residuals,
    _make_store,
    _RowLeavingPort,
    _rows_live_at_send,
    _run,
)


# === run_reversal — decomposition =======================================

def __test_run_reversal_pure_add_opens_only__():
    """A reversal with no opposing legs closes nothing and opens the whole size."""
    # No opposing legs -> nothing to close, open the whole size.
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_reversal(_entry_env("buy", 1.0), port))
    assert port.closed == []
    assert port.placed == [("EURUSD", 1.0)]
    assert res.open_qty == 1.0 and len(res.opened_orders) == 1


def __test_run_reversal_flip_closes_opposing_then_opens_residual__():
    """A flipping reversal closes the opposing legs, then opens the residual size."""
    # Short 2.0, buy 3.0 -> close the 2.0 sell leg, open the 1.0 long residual.
    # The venue's read right after the close no longer lists the leg, so the
    # residual opens within the same call.
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    port.closes_execute = True
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert _dispatched(port) == [("20", 2)]
    assert port.placed == [("EURUSD", 1.0)]
    assert res.closes == (("20", 2),) and res.open_qty == 1.0


def __test_run_reversal_exact_flatten_opens_nothing__():
    """An exact-flatten reversal closes the opposing legs and opens nothing."""
    # Short 2.0, buy 2.0 -> close the sell leg, open nothing.
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_reversal(_entry_env("buy", 2.0), port))
    assert _dispatched(port) == [("20", 2)]
    assert port.placed == []
    assert res.open_qty == 0.0 and res.opened_orders == ()


def __test_run_reversal_below_min_residual_skips_whole_reversal__():
    """A below-minimum residual makes the pre-flight skip the reversal before any close lands."""
    # Residual 1.0 is below the broker minimum -> the pre-flight raises BEFORE
    # any close lands, so the book is never left half-reduced.
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)], min_qty=2.0)
    eng = OneWayEmulator(store_ctx=None)
    with pytest.raises(OrderSkippedByPlugin):
        _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert port.closed == [] and port.placed == []


def __test_run_reversal_partial_leg_unsupported_closes_the_whole_leg__():
    """An order smaller than the opposing leg closes that leg whole on a no-partial port."""
    # Broker holds a 3.0 sell leg while the combined order is only 2.0 —
    # the FIFO plan would reduce the leg partially, which the port cannot
    # express, so the leg is closed whole and nothing is opened.
    port = _FakePort([_leg("20", "sell", 3.0, open_time=0.0)])
    port.supports_partial_leg_close = False
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_reversal(_entry_env("buy", 2.0), port))
    assert _dispatched(port) == [("20", 3)]
    assert res.open_qty == 0.0 and port.placed == []


def __test_run_reversal_whole_leg_flip_passes_without_partial_support__():
    """A whole-leg flip works unchanged on a no-partial port."""
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    port.supports_partial_leg_close = False
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert _dispatched(port) == [("20", 2)]
    assert res.open_qty == 1.0


def __test_run_reversal_persists_close_leg_rows_and_the_residual_breadcrumb__(tmp_path):
    """A reversal persists its close-leg rows and breadcrumb before closing, then ends both.

    The close-leg rows and the breadcrumb are on disk when each FIFO close
    leaves the client; once the closes succeeded the rows are finalised, and the
    breadcrumb is discharged once ``place_leg`` persisted the residual entry row.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    port.closes_execute = True
    eng = OneWayEmulator(store_ctx=ctx)
    env = _entry_env("buy", 3.0)
    breadcrumb_coid = f"{env.client_order_id(KIND_CLOSE)}:residual"
    at_send = _rows_live_at_send(ctx, port, breadcrumb_coid)
    _run(eng.run_reversal(env, port))
    assert _dispatched(port) == [("20", 2)]
    assert port.placed == [("EURUSD", 1.0)]
    assert at_send == [("20", True, True)], "a close went out before its rows were persisted"
    assert list(iter_active_close_legs(ctx)) == []  # close-leg row finalised
    _assert_close_leg_rows_finalised(ctx, port)
    assert list(iter_active_residual_opens(ctx)) == []
    breadcrumb = ctx.get_order(breadcrumb_coid)
    assert breadcrumb is not None, "the residual breadcrumb was never written"
    assert breadcrumb.closed_ts_ms is not None, "the residual breadcrumb was not discharged"
    store.close()


def __test_run_reversal_resting_limit_rests_without_closing_opposing__():
    """A LIMIT reversal rests at full size without closing the opposing legs at placement."""
    # A LIMIT reversal opposing an open short must NOT close the short at
    # placement — it rests full-size; decomposition happens only on fill.
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_reversal(
        _entry_env("buy", 3.0, order_type=OrderType.LIMIT, limit=1.05), port,
    ))
    assert port.closed == []  # no opposing-leg close at placement
    assert port.placed == [("EURUSD", 3.0)]  # full combined size rests
    assert res.closes == () and res.open_qty == 3.0


def __test_run_reversal_resting_stop_rests_without_closing_opposing__():
    """A STOP reversal rests at full size without closing the opposing legs at placement."""
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_reversal(
        _entry_env("buy", 3.0, order_type=OrderType.STOP, stop=1.15), port,
    ))
    assert port.closed == []
    assert port.placed == [("EURUSD", 3.0)]
    assert res.open_qty == 3.0 and len(res.opened_orders) == 1


# === Reversal residual-open replay (2.7) ================================

def _seed_residual(ctx, *, entry_coid, qty=2.0, side="buy"):
    create_residual_open_row(
        ctx, coid="rev:residual", symbol="EURUSD", side=side, qty=qty,
        intent_key="Long", pine_entry_id="Long", entry_coid=entry_coid,
        run_tag="t000", bar_ts_ms=1000, retry_seq=0,
    )


def __test_reversal_pure_reduce_writes_no_breadcrumb__(tmp_path):
    """A pure reduce (smaller than opposing exposure) opens nothing and writes no breadcrumb."""
    # An order smaller than the opposing exposure is a pure reduce: no residual
    # opens, so no breadcrumb is ever persisted.
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("20", "sell", 3.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_reversal(_entry_env("buy", 2.0), port))
    assert port.placed == []
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def __test_pure_add_writes_no_breadcrumb__(tmp_path):
    """A pure add opens the whole size but persists no residual breadcrumb row."""
    # A pure add (no opposing legs, no close owed) opens the whole size but must
    # NOT persist a residual breadcrumb: re-opening it from a crash would bypass
    # the next sync's Pine re-evaluation and resurrect an unwanted entry. Only a
    # genuine reversal (closes actually dispatched) earns a breadcrumb. Asserting
    # on the breadcrumb ROW (not just the live iterator) catches the prior bug
    # where a pure add created-then-cleared a residual row in the happy path.
    store, ctx = _make_store(tmp_path)
    env = _entry_env("buy", 2.0)
    residual_coid = f"{env.client_order_id(KIND_CLOSE)}:residual"
    port = _FakePort([])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_reversal(env, port))
    assert port.placed == [("EURUSD", 2.0)]
    assert list(iter_active_residual_opens(ctx)) == []
    assert ctx.get_order(residual_coid) is None
    store.close()


def __test_restart_replay_redispatches_residual_when_entry_absent__(tmp_path):
    """Restart replay re-opens the residual when its entry row never persisted."""
    # Crash after the closes landed but before place_leg persisted the residual
    # entry row: the breadcrumb survives and replay re-opens the residual.
    store, ctx = _make_store(tmp_path)
    _seed_residual(ctx, entry_coid="entry-missing", qty=2.0)
    port = _FakePort([])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.restart_replay(port))
    assert port.placed == [("EURUSD", 2.0)]
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def __test_replay_withholds_residual_reopen_under_quarantine__(tmp_path):
    """Under quarantine the replay withholds the residual reopen but runs the FIFO closes.

    Under quarantine the residual reopen is withheld (new exposure) while the owed FIFO
    closes still run (risk-reducing), and the breadcrumb stays live so the committed
    reversal finishes once the operator restart lifts the quarantine.
    """
    store, ctx = _make_store(tmp_path)
    # The breadcrumb carries the combined order: close the short 1, open 2.
    _seed_residual(ctx, entry_coid="entry-missing", qty=3.0)
    # A still-live opposing leg: the crash hit before the FIFO closes landed.
    port = _FakePort([_leg("20", "sell", 1.0, open_time=0.0)])
    quarantined = True
    eng = OneWayEmulator(store_ctx=ctx,
                         block_exposure_reopens=lambda: quarantined)
    _run(eng.restart_replay(port))
    assert _dispatched(port) == [("20", 1)]  # owed close still ran
    assert port.placed == []                 # reopen withheld
    assert len(list(iter_active_residual_opens(ctx))) == 1  # breadcrumb live
    # The quarantine lifted (operator restart): the drain finishes the reopen.
    quarantined = False
    port2 = _FakePort([])
    _run(eng.drain_residual_opens(port2))
    assert port2.placed == [("EURUSD", 2.0)]
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


@pytest.mark.parametrize("entry_point", ["restart_replay", "drain_residual_opens"])
def __test_a_residual_whose_entry_row_exists_is_discharged_without_a_re_open__(
        tmp_path, entry_point):
    """Restart replay and the per-sync drain only clear a breadcrumb whose entry row exists."""
    # The residual entry row already exists (place_leg's persist-first write
    # landed before the ambiguous send): the entry / recovery path owns the
    # order, so a re-open would double-open — the breadcrumb is only discharged.
    store, ctx = _make_store(tmp_path)
    ctx.upsert_order("entry-present", symbol="EURUSD", side="buy", qty=2.0,
                     state="confirmed", pine_entry_id="Long")
    _seed_residual(ctx, entry_coid="entry-present", qty=2.0)
    port = _FakePort([])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(getattr(eng, entry_point)(port))
    assert port.placed == []
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def __test_stop_fired_reversal_breadcrumb_anchors_on_entry_stop_coid__(tmp_path):
    """A stop-fired reversal's breadcrumb entry coid uses KIND_ENTRY_TRIGGERED, so replay finds the row."""
    # A stop-fired market reversal dispatches its residual under KIND_ENTRY_TRIGGERED
    # (the plugin picks the kind from triggered_entry). The breadcrumb's
    # entry_coid must anchor on that SAME coid: anchoring on KIND_ENTRY would
    # make the replay's row-existence check miss the landed entry row and
    # double-open the residual.
    store, ctx = _make_store(tmp_path)
    env = _entry_env("buy", 3.0, stop_fired=True)
    port = _FakePort(
        [_leg("20", "sell", 2.0, open_time=0.0)],
        fail_place_leg=OrderDispositionUnknownError(
            "residual timed out", client_order_id="residual-coid",
        ),
    )
    port.closes_execute = True
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_reversal(env, port))
    rows = list(iter_active_residual_opens(ctx))
    assert len(rows) == 1
    stop_coid = env.client_order_id(KIND_ENTRY_TRIGGERED)
    assert (rows[0].extras or {})[EXTRAS_KEY_RESIDUAL_OPEN_ENTRY_COID] == stop_coid
    # The ambiguous send actually landed: the plugin's persist-first entry row
    # exists under the KIND_ENTRY_TRIGGERED coid. Replay must find it and discharge
    # the breadcrumb WITHOUT re-opening the residual.
    ctx.upsert_order(stop_coid, symbol="EURUSD", side="buy", qty=1.0,
                     state="confirmed", pine_entry_id="Long")
    replay_port = _FakePort([])
    _run(eng.restart_replay(replay_port))
    assert replay_port.placed == []
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def __test_replay_restores_stop_fired_flag_on_residual_redispatch__(tmp_path):
    """Residual replay re-dispatches a stop-fired reversal with triggered_entry restored."""
    # The re-dispatched place_leg must persist and dedup under the SAME
    # KIND_ENTRY_TRIGGERED coid as the original attempt, so the rebuilt intent needs
    # the triggered_entry flag back — recovered from the persisted coid's
    # kind code.
    class _CapturingPort(_FakePort):
        def __init__(self, legs):
            super().__init__(legs)
            self.place_envelopes: list[DispatchEnvelope] = []

        async def place_leg(self, envelope, qty):
            self.place_envelopes.append(envelope)
            return await super().place_leg(envelope, qty)

    store, ctx = _make_store(tmp_path)
    entry_coid = _entry_env("buy", 2.0).client_order_id(KIND_ENTRY_TRIGGERED)
    _seed_residual(ctx, entry_coid=entry_coid, qty=2.0)
    port = _CapturingPort([])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.restart_replay(port))
    assert port.placed == [("EURUSD", 2.0)]
    intent = port.place_envelopes[0].intent
    assert isinstance(intent, EntryIntent) and intent.triggered_entry is True
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def __test_reversal_clears_breadcrumb_on_definitive_entry_reject__(tmp_path):
    """A definitively-rejected residual entry discharges the breadcrumb after the closes land."""
    # The residual place_leg is definitively rejected by the exchange after the
    # closes already landed: the dispatch path turns this into a non-halting skip,
    # so the breadcrumb must be discharged here — leaving it live would let a
    # later restart re-open a residual the exchange rejected and Pine never
    # re-signalled.
    store, ctx = _make_store(tmp_path)
    env = _entry_env("buy", 3.0)
    residual_coid = f"{env.client_order_id(KIND_CLOSE)}:residual"
    port = _FakePort(
        [_leg("20", "sell", 2.0, open_time=0.0)],
        fail_place_leg=ExchangeOrderRejectedError("insufficient margin"),
    )
    port.closes_execute = True
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(ExchangeOrderRejectedError):
        _run(eng.run_reversal(env, port))
    # Closes still landed; the breadcrumb is discharged (closed) so no stale
    # residual replays after restart.
    assert _dispatched(port) == [("20", 2)]
    assert list(iter_active_residual_opens(ctx)) == []
    breadcrumb = ctx.get_order(residual_coid)
    assert breadcrumb is not None and breadcrumb.closed_ts_ms is not None
    store.close()


def __test_reversal_keeps_breadcrumb_on_ambiguous_entry_failure__(tmp_path):
    """An ambiguous residual entry failure keeps the breadcrumb live for replay to reconcile."""
    # An ambiguous place_leg failure (disposition unknown) leaves the residual's
    # fate unknown: the breadcrumb MUST survive so restart_replay can reconcile
    # and re-dispatch / clear it. A definitive-reject clear must NOT swallow it.
    store, ctx = _make_store(tmp_path)
    env = _entry_env("buy", 3.0)
    port = _FakePort(
        [_leg("20", "sell", 2.0, open_time=0.0)],
        fail_place_leg=OrderDispositionUnknownError(
            "residual timed out", client_order_id="residual-coid",
        ),
    )
    port.closes_execute = True
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_reversal(env, port))
    assert len(list(iter_active_residual_opens(ctx))) == 1
    store.close()


def __test_a_reversal_opens_its_residual_only_once_the_opposing_leg_is_gone__(journal):
    """A dispatched close that the read still lists never has the residual opened beside it.

    ``close_leg`` only dispatches: a reduce-only IOC close can fill in part
    and be cancelled. The residual opens only on a pass whose fresh read shows
    no opposing leg; meanwhile the unexecuted part of the close is re-sent from
    the venue's evidence, in-session, with or without a store.
    """
    env = _entry_env("buy", 3.0)
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = journal.emulator()
    res = _run(eng.run_reversal(env, port))
    assert _dispatched(port) == [("20", 2)]
    # The read right after the close still lists the short leg: no open.
    assert port.placed == []
    assert res.open_qty == 1.0 and res.opened_orders == ()
    assert len(_live_residuals(eng)) == 1
    # The close was an IOC that filled 1 of 2 and was cancelled.
    leg_coid = close_leg_client_order_id(env.client_order_id(KIND_CLOSE), "20")
    port.executed_by_coid[leg_coid] = 1
    port.set_legs([_leg("20", "sell", 1.0, open_time=0.0)])
    _run(eng.drain_residual_opens(port))
    assert eng.take_opened_residuals() == []
    # Only the unexecuted part is re-sent, under a new attempt coid; still
    # no residual beside the remaining short.
    assert _dispatched(port) == [("20", 2), ("20", 1)]
    assert port.closed[-1][3] == close_leg_attempt_client_order_id(leg_coid, 1)
    assert port.placed == []
    assert len(_live_residuals(eng)) == 1
    # The book shows the short gone: the residual opens exactly once and the
    # drain hands its orders back for the reversal's entry intent.
    port.set_legs([])
    _run(eng.drain_residual_opens(port))
    assert eng.take_opened_residuals() == [(env.intent.intent_key, ("order",))]
    assert port.placed == [("EURUSD", 1.0)]
    assert _live_residuals(eng) == []
    _run(eng.drain_residual_opens(port))
    assert eng.take_opened_residuals() == []
    assert port.placed == [("EURUSD", 1.0)]


def __test_a_deferred_residual_waits_while_the_close_outcome_is_unknown__(journal):
    """While the venue cannot say what the close executed, nothing is re-sent or opened."""
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = journal.emulator()
    _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    port.executed_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.drain_residual_opens(port))
    assert _dispatched(port) == [("20", 2)]
    assert port.placed == []
    assert len(_live_residuals(eng)) == 1


def __test_a_drained_residual_opens_under_the_reversals_own_envelope__():
    """In the same process the drain opens the residual with the reversal's own envelope."""
    class _CapturingPort(_FakePort):
        def __init__(self, legs):
            super().__init__(legs)
            self.place_envelopes: list[DispatchEnvelope] = []

        async def place_leg(self, envelope, qty):
            self.place_envelopes.append(envelope)
            return await super().place_leg(envelope, qty)

    env = _entry_env("buy", 3.0, stop_fired=True)
    port = _CapturingPort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    _run(eng.run_reversal(env, port))
    port.set_legs([])
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 1.0)]
    assert port.place_envelopes == [env]


def __test_an_ambiguous_residual_open_without_a_store_is_never_reopened__():
    """Without a store, a residual open of unknown outcome is discharged, not sent again.

    The store's persist-first entry row proves an open went out; on a run
    without one, the emulator records the entry coid before ``place_leg``, so
    the drain discharges the breadcrumb instead of opening a second residual.
    """
    port = _FakePort(
        [_leg("20", "sell", 2.0, open_time=0.0)],
        fail_place_leg=OrderDispositionUnknownError(
            "residual timed out", client_order_id="residual-coid",
        ),
    )
    port.closes_execute = True
    eng = OneWayEmulator(store_ctx=None)
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert len(_live_residuals(eng)) == 1
    port._fail_place_leg = None
    _run(eng.drain_residual_opens(port))
    assert eng.take_opened_residuals() == []
    assert port.placed == []
    assert _live_residuals(eng) == []


def __test_overlapping_drains_never_open_one_residual_twice__():
    """A drain still running when the next starts cannot open the same residual again."""
    class _SlowReadPort(_FakePort):
        def __init__(self, legs):
            super().__init__(legs)
            self.gate: asyncio.Event | None = None

        async def fetch_raw_positions(self, symbol):
            if self.gate is not None:
                await self.gate.wait()
            return await super().fetch_raw_positions(symbol)

    port = _SlowReadPort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    port.set_legs([])

    async def overlap():
        port.gate = asyncio.Event()
        first = asyncio.ensure_future(eng.drain_residual_opens(port))
        await asyncio.sleep(0)
        second = asyncio.ensure_future(eng.drain_residual_opens(port))
        await asyncio.sleep(0)
        port.gate.set()
        await asyncio.gather(first, second)

    _run(overlap())
    assert port.placed == [("EURUSD", 1.0)]
    assert _live_residuals(eng) == []


def __test_an_unsent_residual_open_without_a_store_is_retried__():
    """A residual open whose request never left the client stays owed and opens next sync."""
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    port.set_legs([])
    port._fail_place_leg = ExchangeConnectionError("link down")
    _run(eng.drain_residual_opens(port))
    assert port.placed == []
    assert len(_live_residuals(eng)) == 1
    port._fail_place_leg = None
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 1.0)]
    assert _live_residuals(eng) == []


def __test_an_unsent_in_session_residual_open_is_owned_by_the_breadcrumb__(journal):
    """An in-session residual open that never left the client opens its residual next sync.

    The closes already reduced the book: raising would let the dispatch path
    re-plan the combined entry from the reduced book and open its whole size.
    The breadcrumb keeps the residual's size, and the drain opens exactly it,
    also where the plugin's ``submitted`` entry row was left behind.
    """
    port = _RowLeavingPort([_leg("20", "sell", 2.0, open_time=0.0)], journal._ctx)
    port._fail_place_leg = ExchangeConnectionError("link down")
    port.closes_execute = True
    eng = journal.emulator()
    env = _entry_env("buy", 3.0)
    res = _run(eng.run_reversal(env, port))
    assert res.opened_orders == () and res.open_qty == 1.0
    assert port.placed == []
    assert len(_live_residuals(eng)) == 1
    port._fail_place_leg = None
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 1.0)]
    assert eng.take_opened_residuals() == [(env.intent.intent_key, ("order",))]
    assert _live_residuals(eng) == []


def __test_an_unsent_read_after_the_closes_leaves_the_residual_to_the_drain__(journal):
    """A read fault after the closes went out is absorbed; the drain opens the residual."""
    class _ReadFailsAfterClosePort(_FakePort):
        def __init__(self, legs):
            super().__init__(legs)
            self.read_ok = False

        async def fetch_raw_positions(self, symbol):
            if self.closed and not self.read_ok:
                raise ConnectionError("read dropped")
            return await super().fetch_raw_positions(symbol)

    port = _ReadFailsAfterClosePort([_leg("20", "sell", 2.0, open_time=0.0)])
    port.closes_execute = True
    eng = journal.emulator()
    res = _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert res.opened_orders == () and port.placed == []
    assert len(_live_residuals(eng)) == 1
    port.read_ok = True
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 1.0)]


def __test_a_reversal_cut_short_after_a_close_went_out_is_finished_by_the_drain__(journal):
    """A close that never left the client after another went out leaves the reversal committed.

    The dispatch path would re-plan the combined three-unit buy from the book
    the first close reduced (one short left) and open two; the drain closes
    the remaining short and opens the one-unit residual instead.
    """
    port = _FakePort([_leg("20", "sell", 1.0, open_time=0.0),
                      _leg("21", "sell", 1.0, open_time=1.0)],
                     fail_close_leg=ExchangeConnectionError("link down"),
                     fail_close_leg_id="21")
    port.closes_execute = True
    eng = journal.emulator()
    res = _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert res.opened_orders == () and res.closes == (("20", 1),)
    assert len(_live_residuals(eng)) == 1
    # The close that never went out leaves no pending row behind.
    assert list(iter_active_close_legs(eng._close_journal)) == []  # type: ignore[attr-defined]
    port._fail_close_leg = None
    _run(eng.drain_residual_opens(port))
    assert _dispatched(port) == [("20", 1), ("21", 1)]
    assert port.placed == []
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 1.0)]
    assert _live_residuals(eng) == []


def __test_a_flatten_cut_short_after_a_close_went_out_never_becomes_a_reversal__(journal):
    """An exact flatten whose second close never left the client only finishes its closes."""
    port = _FakePort([_leg("20", "sell", 1.0, open_time=0.0),
                      _leg("21", "sell", 1.0, open_time=1.0)],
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


def __test_a_restart_still_opens_a_residual_whose_open_never_left_the_client__(tmp_path):
    """The unsent outcome of a residual open survives a restart.

    The plugin's ``place_leg`` left its persist-first ``submitted`` entry row
    behind before the request failed to leave the client. A restarted
    emulator must not read that row as an open that went out.
    """
    store, ctx = _make_store(tmp_path)
    port = _RowLeavingPort([_leg("20", "sell", 2.0, open_time=0.0)], ctx)
    port._fail_place_leg = ExchangeConnectionError("link down")
    port.closes_execute = True
    res = _run(OneWayEmulator(store_ctx=ctx).run_reversal(_entry_env("buy", 3.0), port))
    assert res.opened_orders == () and port.placed == []
    port._fail_place_leg = None
    restarted = OneWayEmulator(store_ctx=ctx)
    assert _run(restarted.restart_replay(port)) is True
    assert port.placed == [("EURUSD", 1.0)]
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def __test_a_restart_during_a_residual_retry_still_opens_the_residual__(tmp_path):
    """A process stop right before the retry's ``place_leg`` never retires the owed open.

    The first attempt's ``place_leg`` left its ``submitted`` entry row
    behind and never left the client. The process then stops inside the
    retry, before the retry's own ``place_leg`` persisted anything: the
    stale row of the first attempt is no evidence of the retry, so the
    restarted emulator opens the residual, under the next attempt's coid.
    """
    class _ProcessStop(BaseException):
        pass

    class _StopBeforePlacePort(_RowLeavingPort):
        def __init__(self, legs, ctx):
            super().__init__(legs, ctx)
            self.stop = False
            self.place_envelopes: list[DispatchEnvelope] = []

        async def place_leg(self, envelope, qty):
            if self.stop:
                raise _ProcessStop("process stopped")
            self.place_envelopes.append(envelope)
            return await super().place_leg(envelope, qty)

    store, ctx = _make_store(tmp_path)
    port = _StopBeforePlacePort([_leg("20", "sell", 2.0, open_time=0.0)], ctx)
    port._fail_place_leg = ExchangeConnectionError("link down")
    port.closes_execute = True
    env = _entry_env("buy", 3.0)
    eng = OneWayEmulator(store_ctx=ctx)
    res = _run(eng.run_reversal(env, port))
    assert res.opened_orders == () and port.placed == []
    port._fail_place_leg = None
    port.stop = True
    with pytest.raises(_ProcessStop):
        _run(eng.drain_residual_opens(port))
    port.stop = False
    restarted = OneWayEmulator(store_ctx=ctx)
    assert _run(restarted.restart_replay(port)) is True
    assert port.placed == [("EURUSD", 1.0)]
    retry = port.place_envelopes[-1]
    # The re-attempt takes the first value of the dispatch's own retry block.
    assert retry.retry_seq == (env.retry_seq + 1) * 36 ** 3
    assert retry.client_order_id(KIND_ENTRY) != env.client_order_id(KIND_ENTRY)
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def __test_an_engine_bump_of_the_entry_never_reads_as_the_residual_open__(tmp_path):
    """An engine dispatch under the entry's bumped id is no evidence of the residual's re-attempt.

    The residual open's first attempt never left the client and left its
    entry row behind. On the same bar the engine spends the entry's id and
    dispatches it again under ``retry_seq + 1``, leaving an entry row under
    that id. The breadcrumb's next attempt must not share that id: the drain
    still opens the residual.
    """
    store, ctx = _make_store(tmp_path)
    port = _RowLeavingPort([_leg("20", "sell", 2.0, open_time=0.0)], ctx)
    port._fail_place_leg = ExchangeConnectionError("link down")
    port.closes_execute = True
    env = _entry_env("buy", 3.0)
    eng = OneWayEmulator(store_ctx=ctx)
    res = _run(eng.run_reversal(env, port))
    assert res.opened_orders == () and port.placed == []
    bumped = replace(env, retry_seq=env.retry_seq + 1)
    intent = env.intent
    create_entry_order_row(
        ctx, coid=bumped.client_order_id(KIND_ENTRY), symbol=intent.symbol,
        side=intent.side, qty=intent.qty, intent_key=intent.intent_key,
        pine_entry_id=intent.pine_id, kind=ENTRY_KIND_POSITION, order_type="market",
    )
    port._fail_place_leg = None
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 1.0)]
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def __test_a_reversal_closes_only_what_earlier_closes_left__(journal):
    """A market reversal is planned on the book less what an earlier close was sent against."""
    port = _FakePort([_leg("20", "sell", 3.0, open_time=0.0)])
    eng = journal.emulator()
    close = CloseIntent(pine_id="Short", symbol="EURUSD", side="buy", qty=2.0)
    _run(eng.run_close(DispatchEnvelope(intent=close, run_tag="t000", bar_ts_ms=500), port))
    port.executed_unknown = True
    res = _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert _dispatched(port) == [("20", 2), ("20", 1)]
    assert res.open_qty == 2.0


def __test_a_reversal_whose_first_close_never_went_out_is_retried_whole__(journal):
    """With no close on the wire the fault is raised and no breadcrumb or close row is left."""
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)],
                     fail_close_leg=ExchangeConnectionError("link down"))
    eng = journal.emulator()
    with pytest.raises(ExchangeConnectionError):
        _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert port.closed == [] and port.placed == []
    assert _live_residuals(eng) == []
    assert list(iter_active_close_legs(eng._close_journal)) == []  # type: ignore[attr-defined]


def __test_residual_recovery_never_closes_another_owners_share_on_a_whole_leg_port__(journal):
    """A new opposing position the run shares is not closed whole by the residual drain."""
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    port.supports_partial_leg_close = False
    eng = journal.emulator()
    _run(eng.run_reversal(_entry_env("buy", 3.0), port))
    assert _dispatched(port) == [("20", 2)]
    # The short is gone, but a five-unit venue position shows up on the short
    # side of which the run owns one unit.
    port.set_legs([_leg("30", "sell", 1.0, open_time=2.0, venue_qty=5.0)])
    _run(eng.drain_residual_opens(port))
    assert _dispatched(port) == [("20", 2)]
    assert port.placed == []
    assert len(_live_residuals(eng)) == 1


def __test_an_opened_residual_is_handed_over_even_when_a_later_row_fails__():
    """The orders of a residual the drain opened survive a later row's failure."""
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0),
                      _leg("30", "buy", 2.0, symbol="GBPUSD", open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    first = _entry_env("buy", 3.0)
    second = _entry_env("sell", 3.0, symbol="GBPUSD", pine_id="Short")
    _run(eng.run_reversal(first, port))
    _run(eng.run_reversal(second, port))
    assert len(_live_residuals(eng)) == 2
    # EURUSD is flat now; GBPUSD still lists its long and the venue cannot
    # tell what its close executed, so that row raises.
    port.set_legs([_leg("30", "buy", 2.0, symbol="GBPUSD", open_time=0.0)])
    port.executed_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.drain_residual_opens(port))
    assert port.placed == [("EURUSD", 1.0)]
    assert eng.take_opened_residuals() == [(first.intent.intent_key, ("order",))]
    assert eng.take_opened_residuals() == []


def __test_reversal_clears_breadcrumb_on_definitive_close_reject__(tmp_path):
    """A definitively-rejected FIFO close leg discharges the breadcrumb before any residual."""
    # A FIFO close leg is DEFINITIVELY rejected: the fan-out raises before the
    # residual place_leg ever runs. _dispatch_new turns this reject into a
    # non-halting skip for the entry, so the breadcrumb must be discharged here —
    # leaving it live would let a later restart re-close + re-open a reversal the
    # exchange already rejected and Pine never re-signalled.
    store, ctx = _make_store(tmp_path)
    env = _entry_env("buy", 3.0)
    residual_coid = f"{env.client_order_id(KIND_CLOSE)}:residual"
    port = _FakePort(
        [_leg("20", "sell", 2.0, open_time=0.0)],
        fail_close_leg=ExchangeOrderRejectedError("close rejected"),
    )
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(ExchangeOrderRejectedError):
        _run(eng.run_reversal(env, port))
    assert port.placed == []
    assert list(iter_active_residual_opens(ctx)) == []
    breadcrumb = ctx.get_order(residual_coid)
    assert breadcrumb is not None and breadcrumb.closed_ts_ms is not None
    store.close()


def __test_reversal_leg_skip_is_a_definitive_reject_and_clears_breadcrumb__(tmp_path):
    """A reversal's FIFO close leg skipped by the plugin is a definitive reject."""
    # The residual never opens and the breadcrumb is discharged exactly as for
    # a venue reject — a skipped close leg can never leave a reversal half-run.
    store, ctx = _make_store(tmp_path)
    env = _entry_env("buy", 3.0)
    residual_coid = f"{env.client_order_id(KIND_CLOSE)}:residual"
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)],
                     fail_close_leg=_leg_skip())
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(ExchangeOrderRejectedError):
        _run(eng.run_reversal(env, port))
    assert port.placed == []
    assert list(iter_active_residual_opens(ctx)) == []
    assert list(iter_active_close_legs(ctx)) == []
    breadcrumb = ctx.get_order(residual_coid)
    assert breadcrumb is not None and breadcrumb.closed_ts_ms is not None
    store.close()


def __test_reversal_keeps_breadcrumb_on_ambiguous_close_failure__(tmp_path):
    """An ambiguous FIFO close leg keeps the breadcrumb live for replay to reconcile."""
    # An ambiguous FIFO close leg (disposition unknown) leaves the close — and
    # thus a possibly-owed residual — unresolved: the breadcrumb MUST survive so
    # restart_replay reconciles it against the then-known leg state. A
    # definitive-reject clear must NOT swallow the ambiguous case.
    store, ctx = _make_store(tmp_path)
    env = _entry_env("buy", 3.0)
    port = _FakePort(
        [_leg("20", "sell", 2.0, open_time=0.0)],
        fail_close_leg=OrderDispositionUnknownError(
            "close timed out", client_order_id="close-coid",
        ),
    )
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_reversal(env, port))
    assert port.placed == []
    assert len(list(iter_active_residual_opens(ctx))) == 1
    store.close()


def __test_restart_replay_closes_opposing_legs_before_residual__(tmp_path):
    """Residual replay FIFO-closes every still-live opposing leg before opening the residual."""
    # Crash in the window AFTER the breadcrumb but BEFORE the FIFO closes landed:
    # the opposing legs are still live and no close-leg rows were persisted, so
    # _replay_close_legs has nothing to re-dispatch. Replaying the residual on top
    # of the still-open opposing legs would over-expose the book — the residual
    # replay must FIFO-close every still-live opposing leg before the open. The
    # close is only dispatched, so the open waits for a read that shows it.
    store, ctx = _make_store(tmp_path)
    # The breadcrumb carries the combined order: close the short 2, open 1.
    _seed_residual(ctx, entry_coid="entry-missing", qty=3.0, side="buy")
    port = _FakePort([_leg("20", "sell", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.restart_replay(port))
    assert _dispatched(port) == [("20", 2)]
    assert port.placed == []
    assert len(list(iter_active_residual_opens(ctx))) == 1
    port.set_legs([])
    _run(eng.drain_residual_opens(port))
    assert _dispatched(port) == [("20", 2)]
    assert port.placed == [("EURUSD", 1.0)]
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def __test_restart_replay_clears_breadcrumb_on_definitive_residual_reject__(tmp_path):
    """A definitive residual reject in replay discharges the breadcrumb, not aborting startup."""
    # The residual re-open is definitively rejected during replay. restart_replay
    # runs inside the sync startup wrapper, which only catches
    # ExchangeConnectionError, so the reject must NOT propagate (that would abort
    # startup and re-arm the same rejected residual every sync). The breadcrumb is
    # discharged so the residual the exchange refused never replays again.
    store, ctx = _make_store(tmp_path)
    _seed_residual(ctx, entry_coid="entry-missing", qty=2.0)
    port = _FakePort(
        [], fail_place_leg=ExchangeOrderRejectedError("insufficient margin"),
    )
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.restart_replay(port))  # no exception escapes
    assert port.placed == []
    assert list(iter_active_residual_opens(ctx)) == []
    breadcrumb = ctx.get_order("rev:residual")
    assert breadcrumb is not None and breadcrumb.closed_ts_ms is not None
    store.close()


# === Reversal residual-open per-sync drain (2.10) =======================

def __test_drain_residual_opens_reconciles_breadcrumb_restart_left_stranded__(tmp_path):
    """The per-sync drain re-opens a residual that one-shot restart replay left stranded."""
    # End-to-end: an ambiguous residual re-open during restart_replay leaves the
    # breadcrumb live (the 2.7 contract). restart_replay is one-shot — the engine
    # latches _one_way_replay_done after the first sync — so without a per-sync
    # drain that stranded breadcrumb would wait for the NEXT process restart.
    # drain_residual_opens reconciles it in-session: once the round-trip is healthy
    # the residual is re-opened and the breadcrumb discharged, no restart required.
    store, ctx = _make_store(tmp_path)
    _seed_residual(ctx, entry_coid="entry-missing", qty=2.0)
    eng = OneWayEmulator(store_ctx=ctx)
    # First sync: restart_replay's residual re-open times out ambiguously; the
    # breadcrumb survives and restart_replay will not retry it again.
    ambiguous = _FakePort(
        [], fail_place_leg=OrderDispositionUnknownError(
            "residual timed out", client_order_id="rev:residual",
        ),
    )
    _run(eng.restart_replay(ambiguous))
    assert ambiguous.placed == []
    assert len(list(iter_active_residual_opens(ctx))) == 1
    # Later sync, healthy broker: the per-sync drain re-opens the residual and
    # discharges the breadcrumb.
    healthy = _FakePort([])
    _run(eng.drain_residual_opens(healthy))
    assert healthy.placed == [("EURUSD", 2.0)]
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()


def __test_drain_residual_opens_keeps_breadcrumb_on_ambiguous_retry__(tmp_path):
    """An ambiguous drain re-open keeps the breadcrumb live and never escapes the drain."""
    # The per-sync drain's own re-open is ALSO ambiguous: the breadcrumb must stay
    # live for the next sync to retry, and the error must NOT escape the drain —
    # halting on a recoverable round-trip would strand the bot. Mirrors
    # drain_clearing_rows' leave-live-and-retry contract.
    store, ctx = _make_store(tmp_path)
    _seed_residual(ctx, entry_coid="entry-missing", qty=2.0)
    port = _FakePort(
        [], fail_place_leg=OrderDispositionUnknownError(
            "residual still timing out", client_order_id="rev:residual",
        ),
    )
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.drain_residual_opens(port))  # no exception escapes
    assert port.placed == []
    assert len(list(iter_active_residual_opens(ctx))) == 1
    store.close()


def __test_drain_residual_opens_drains_a_breadcrumb_in_the_venue_spelling__(tmp_path):
    """A run trades one instrument: a breadcrumb under the venue's spelling is the run's own."""
    store, ctx = _make_store(tmp_path)
    create_residual_open_row(
        ctx, coid="rev:residual", symbol="EUR/USD", side="buy", qty=2.0,
        intent_key="Long", pine_entry_id="Long", entry_coid="entry-missing",
        run_tag="t000", bar_ts_ms=1000, retry_seq=0,
    )
    port = _FakePort([])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.drain_residual_opens(port))
    assert port.placed == [("EUR/USD", 2.0)]
    assert list(iter_active_residual_opens(ctx)) == []
    store.close()
