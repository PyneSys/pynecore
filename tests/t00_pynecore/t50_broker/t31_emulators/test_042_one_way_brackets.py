"""
One-way emulator: exit brackets on hedging legs

``run_exit_bracket`` replicates a Pine exit across the legs it protects,
merges co-owned levels on shared legs, follows the venue's rules for
unchanged amends and refused retirements, and puts partly offset legs under
a software guard.
"""
import sqlite3

import pytest

from pynecore.core.broker.exceptions import (
    BracketAttachAfterFillRejectedError,
    ExchangeConnectionError,
    ExchangeOrderRejectedError,
    ExchangeRateLimitError,
    OrderDispositionUnknownError,
)
from pynecore.core.broker.idempotency import KIND_CANCEL
from pynecore.core.broker.models import CapabilityLevel, CloseIntent, DispatchEnvelope, PositionLeg
from pynecore.core.broker.one_way_emulator import (
    BOOK_INCOMPLETE_GRACE_S,
    UNSETTLED_WRITE_WINDOW_S,
    BracketFanResult,
    ClearFanResult,
    OneWayEmulator,
)
from pynecore.core.broker.store_helpers import (
    BRACKET_OWN_STATE_CLEARING,
    ENTRY_KIND_POSITION,
    ENTRY_KIND_WORKING,
    EXTRAS_KEY_BRACKET_OWN_GUARD_TRAIL_EXTREME,
    EXTRAS_KEY_BRACKET_OWN_LEG_ID,
    EXTRAS_KEY_BRACKET_OWN_STATE,
    EXTRAS_KEY_BRACKET_OWN_TP,
    STATE_CONFIRMED,
    create_entry_order_row,
    iter_active_bracket_ownerships,
)

from ._one_way_harness import (
    _amended_levels,
    _cancel_env,
    _capture_warnings,
    _dispatched,
    _exit_env,
    _fail_storage_once,
    _FakePort,
    _leg,
    _make_store,
    _own_states,
    _run,
)


# === run_exit_bracket / clear — per-leg ownership =======================

def __test_run_exit_bracket_replicates_across_legs__():
    """``run_exit_bracket`` replicates the same bracket onto every leg in FIFO order."""
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))
    assert res.legs == ("10", "11") and res.skipped is False
    # Same bracket on every position-side leg, FIFO order.
    assert _amended_levels(port) == [("10", 1.20, 1.00), ("11", 1.20, 1.00)]


def __test_run_exit_bracket_converts_trailing_ticks_to_price_distance__():
    """The strategy's tick offset crosses PositionPort in absolute price units."""
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None, mintick=0.01)

    _run(eng.run_exit_bracket(_exit_env("TR", "Long", trail=10.0), port))

    assert len(port.amended) == 1
    leg_id, side, tp, sl, trail, _coid = port.amended[0]
    assert (leg_id, side, tp, sl, trail) == ("10", "sell", None, None, 0.1)


def __test_run_exit_bracket_trail_activation_limit_reported_once_per_exit__(monkeypatch):
    """The per-leg ``trail_price`` limitation is reported once per exit, not per dispatch.

    A trailing exit is re-dispatched on every bar it changes; repeating the
    same limitation notice on each one floods an unattended live log
    (ctrader cycle 335: 20 identical warnings in one 6h cycle).
    """
    warnings: list[tuple] = []
    monkeypatch.setattr(
        "pynecore.core.broker.one_way_emulator._blog_warning",
        lambda msg, *args, **_kw: warnings.append(args),
    )
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None, mintick=0.01)

    for _ in range(3):
        _run(eng.run_exit_bracket(
            _exit_env("TR", "Long", trail=10.0, trail_price=1.15), port))
    assert len(warnings) == 1
    # The identical re-dispatches change nothing on the leg, so they are not
    # re-sent (a re-send would reset the venue's trailing stop).
    assert len(port.amended) == 1

    # A different exit is its own limitation instance.
    _run(eng.run_exit_bracket(
        _exit_env("TR2", "Long", trail=10.0, trail_price=1.15), port))
    assert [w[1] for w in warnings] == ["TR", "TR2"]


def __test_run_exit_bracket_flat_skips__():
    """``run_exit_bracket`` on a flat book skips, amending no legs."""
    port = _FakePort([])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_exit_bracket(_exit_env("TP", "Long", sl=1.00), port))
    assert res == BracketFanResult(legs=(), skipped=True)
    assert port.amended == []


def __test_run_exit_bracket_opposite_net_side_skips__():
    """An exit whose parent was reversed away skips instead of bracketing the new side.

    ``intent.side`` is the closing direction, so a ``sell`` exit belongs to a
    long. When the book has since flipped short, the exit's levels are upside
    down for that side (a long's take-profit sits above the price, a short's
    must sit below) and the venue rejects the attach — which escalates into a
    defensive close for a parent that no longer exists. The protected position
    is simply gone, so this is the same non-halting skip as a flat book.
    """
    port = _FakePort([_leg("2", "sell", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))
    assert res == BracketFanResult(legs=(), skipped=True)
    assert port.amended == []
    # The mirror case still attaches: a buy exit protects the short book.
    res = _run(eng.run_exit_bracket(
        _exit_env("TP", "Short", side="buy", tp=1.00, sl=1.20), port,
    ))
    assert res.legs == ("2",) and res.skipped is False
    assert _amended_levels(port) == [("2", 1.00, 1.20)]


def __test_run_exit_bracket_protects_only_net_survivor_legs__():
    """The bracket is amended onto only the net-survivor legs, not the gross majority side."""
    # Mixed book net long 2 (3 buys, 1 sell): the opposing sell virtually
    # FIFO-closes the oldest buy, so the bracket is amended onto ONLY the two
    # net-survivor legs — never the gross majority side, which on an SL hit
    # would close 3 and flip the book to the minority short.
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0),
                      _leg("12", "buy", 1.0, open_time=2.0),
                      _leg("20", "sell", 1.0, open_time=3.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))
    assert res.legs == ("11", "12")  # oldest buy "10" consumed by the sell, dropped
    assert [leg_id for leg_id, *_rest in port.amended] == ["11", "12"]


def _entry_row(ctx, coid, *, side, qty, pine_id, kind=ENTRY_KIND_POSITION,
               leg_id=None, filled=0.0, symbol="EURUSD"):
    create_entry_order_row(
        ctx, coid=coid, symbol=symbol, side=side, qty=qty,
        intent_key=pine_id, pine_entry_id=pine_id,
        kind=kind, order_type="market" if kind == ENTRY_KIND_POSITION else "limit",
    )
    if leg_id is not None or filled:
        ctx.upsert_order(coid, state=STATE_CONFIRMED,
                         exchange_order_id=leg_id, filled_qty=filled)


def __test_run_exit_bracket_defers_while_a_sibling_entry_fill_is_pending__(tmp_path):
    """A protected-side position entry with an unprocessed fill defers the fan.

    The live pyramiding incident: L1's leg is open and fetchable, L2's market
    entry was dispatched in the same sync but its FILL has not been processed
    yet, so neither the ownership index nor the venue snapshot can be tied to
    L2's leg. Fanning now would attach L2-X onto L1's leg only and the intent
    would go active without ever re-fanning — L2's own leg would stay
    permanently unprotected. The fan must instead skip (the same non-halting
    defer as a flat book) and cover BOTH legs on the re-run after the fill.
    """
    store, ctx = _make_store(tmp_path)
    _entry_row(ctx, "e-l1", side="buy", qty=1.0, pine_id="L1", leg_id="10", filled=1.0)
    _entry_row(ctx, "e-l2", side="buy", qty=1.0, pine_id="L2")  # fill pending
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    res = _run(eng.run_exit_bracket(
        _exit_env("L2-X", "L2", qty=1.0, tp=1.20, sl=1.00), port,
    ))
    assert res.skipped is True and res.legs == ()
    assert res.skip_reason is not None
    assert port.amended == []
    assert list(iter_active_bracket_ownerships(ctx)) == []
    # The fill lands (leg "11" journaled + fetchable): the re-run covers both.
    ctx.upsert_order("e-l2", state=STATE_CONFIRMED,
                     exchange_order_id="11", filled_qty=1.0)
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0),
                   _leg("11", "buy", 1.0, open_time=1.0)])
    res = _run(eng.run_exit_bracket(
        _exit_env("L2-X", "L2", qty=1.0, tp=1.20, sl=1.00), port,
    ))
    assert res.legs == ("10", "11") and res.skipped is False
    assert _amended_levels(port) == [("10", 1.20, 1.00), ("11", 1.20, 1.00)]
    store.close()


def __test_run_exit_bracket_incomplete_book_stalls_after_the_grace__(tmp_path):
    """The routine fill wait defers quietly; one that outgrows the grace is flagged once.

    Measured live (ctrader cycle 360, pyramid): every pyramid round deferred its
    new leg's exit for the one or two syncs its fill took to drain, each logged
    as a WARNING. Bybit cycle 438 took four syncs within the same second, and a
    sync count flagged that routine wait as a stall. A wait past
    :data:`BOOK_INCOMPLETE_GRACE_S` leaves the leg unprotected for real, so
    exactly that skip is ``stalled``, however many syncs came before it; the
    wait restarts once the fan passes the gate.
    """
    store, ctx = _make_store(tmp_path)
    _entry_row(ctx, "e-l1", side="buy", qty=1.0, pine_id="L1", leg_id="10", filled=1.0)
    _entry_row(ctx, "e-l2", side="buy", qty=1.0, pine_id="L2")  # fill pending
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    env = _exit_env("L2-X", "L2", qty=1.0, tp=1.20, sl=1.00)

    # Many syncs within the grace, then one past it, then another.
    times = [0.1 * i for i in range(10)] + [BOOK_INCOMPLETE_GRACE_S, BOOK_INCOMPLETE_GRACE_S + 1.0]
    results = [_run(eng.run_exit_bracket(env, port, now=t)) for t in times]
    assert all(r.skipped for r in results)
    assert [r.stalled for r in results] == [False] * 10 + [True, False]
    assert "unprotected" in (results[10].skip_reason or "")

    ctx.upsert_order("e-l2", state=STATE_CONFIRMED, exchange_order_id="11", filled_qty=1.0)
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0),
                   _leg("11", "buy", 1.0, open_time=1.0)])
    assert _run(eng.run_exit_bracket(env, port)).skipped is False
    assert not eng._book_incomplete_deferrals  # noqa: SLF001
    _entry_row(ctx, "e-l3", side="buy", qty=1.0, pine_id="L3")  # next round
    later = BOOK_INCOMPLETE_GRACE_S + 100.0
    again = [_run(eng.run_exit_bracket(env, port, now=later + t)) for t in (0.0, 1.0, 2.0)]
    assert [r.stalled for r in again] == [False] * 3
    store.close()


def __test_run_exit_bracket_ignores_resting_and_opposite_side_entries__(tmp_path):
    """Unfilled rows that cannot hide a protected-side leg do not defer the fan.

    A resting (working) entry has no venue leg until it fills, and an
    opposite-side entry's future leg is irrelevant to this exit's protected
    side — neither may hold the bracket back from the legs that ARE open.
    """
    store, ctx = _make_store(tmp_path)
    _entry_row(ctx, "e-l1", side="buy", qty=1.0, pine_id="L1", leg_id="10", filled=1.0)
    _entry_row(ctx, "e-rest", side="buy", qty=1.0, pine_id="L9",
               kind=ENTRY_KIND_WORKING, leg_id="order-77")
    _entry_row(ctx, "e-s1", side="sell", qty=1.0, pine_id="S1")  # fill pending
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    res = _run(eng.run_exit_bracket(
        _exit_env("L1-X", "L1", qty=1.0, tp=1.20, sl=1.00), port,
    ))
    assert res.legs == ("10",) and res.skipped is False
    assert _amended_levels(port) == [("10", 1.20, 1.00)]
    store.close()


def __test_clear_only_owns__(journal):
    """Clearing one exit wipes only its own legs; a co-located exit's bracket survives."""
    # THE regression test: a TP-exit and an SL-exit on the SAME legs. Cancelling
    # TP must clear ONLY TP's legs; SL's bracket must survive (the plugin's
    # broadcast clear strips both).
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("SL", "Long", sl=1.00), port))
    assert len(list(journal.rows())) == 4  # 2 exits x 2 legs
    port.amended.clear()
    res = _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry="Long"), port))
    assert set(res.legs) == {"10", "11"}
    # Each owned leg is re-amended to what its remaining owner (SL) asks for:
    # the TP is dropped, the stop stays.
    assert sorted(_amended_levels(port)) == [("10", None, 1.00), ("11", None, 1.00)]
    surviving = list(journal.rows())
    assert len(surviving) == 2
    assert all(row.intent_key == "SL\0Long" for row in surviving)


def __test_two_exits_distinct_ownership__(journal):
    """Two exits with different pine_ids get distinct intent_keys and attach coids."""
    # Different pine_ids -> different attach coids -> disjoint coid namespaces +
    # distinct intent_keys, which is what makes the scoped clear work.
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("SL", "Long", sl=1.00), port))
    rows = list(journal.rows())
    assert {row.intent_key for row in rows} == {"TP\0Long", "SL\0Long"}
    assert len({row.client_order_id for row in rows}) == 2


def __test_clear_all_by_pine_id_when_from_entry_none__(journal):
    """A cancel with ``from_entry=None`` clears every exit sharing the pine_id, leaving others."""
    # A cancel-all (from_entry None) drops every exit sharing the pine_id, across
    # from_entry values, and leaves a different pine_id untouched.
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "L1", tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("TP", "L2", tp=1.30), port))
    _run(eng.run_exit_bracket(_exit_env("RUN", "L1", sl=1.00), port))
    res = _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry=None), port))
    assert len(res.legs) == 2  # both TP rows (L1 + L2), not RUN
    surviving = list(journal.rows())
    assert all(row.intent_key == "RUN\0L1" for row in surviving)


def __test_clear_pure_path_is_noop__():
    """Clearing an exit that owns no leg is a no-op, without a store too (``store_ctx=None``)."""
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=None)
    res = _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry="Long"), port))
    assert res == ClearFanResult(legs=())
    assert port.amended == []


def __test_without_a_store_co_owners_are_merged_and_retired_like_with_one__():
    """A library caller without a store keeps the owner merge of a shared leg.

    The live defect (review F4): without a store no ownership was recorded, so
    the SL exit's attach replaced the TP exit's take-profit on the leg, and
    cancelling the TP exit retired nothing, leaving its level armed.
    """
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = OneWayEmulator(store_ctx=None)
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", qty=1.0, tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("SL", "Long", qty=1.0, sl=1.00), port))
    assert _amended_levels(port) == [("10", 1.20, None), ("10", 1.20, 1.00)]
    port.amended.clear()
    res = _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry="Long"), port))
    assert res.legs == ("10",)
    assert _amended_levels(port) == [("10", None, 1.00)]
    port.amended.clear()
    res = _run(eng.run_exit_bracket_clear(_cancel_env("SL", from_entry="Long"), port))
    assert res.legs == ("10",)
    assert _amended_levels(port) == [("10", None, None)]


def __test_an_ambiguous_retirement_is_finished_by_the_drain_in_session__(journal):
    """A retirement left ``clearing`` is finished by the per-sync drain, with or without a store.

    The leg is re-amended to the remaining owner's levels under the persisted
    clear coid, and only the retired exit's key is reported.
    """
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("SL", "Long", sl=1.00), port))
    cancel = _cancel_env("TP", from_entry="Long")
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket_clear(cancel, port))
    port.fail_amend_unknown = False
    assert _own_states(journal.rows()) == {
        "TP\0Long": BRACKET_OWN_STATE_CLEARING, "SL\0Long": "active"}
    # The leg takes no other write until the unsettled one is settled: once
    # its window has passed.
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    _run(eng.settle_leg_writes("EURUSD", port, UNSETTLED_WRITE_WINDOW_S))
    port.amended.clear()
    assert _run(eng.drain_clearing_rows("EURUSD", port)) == {"TP\0Long"}
    assert port.amended == [("10", "sell", None, 1.00, None, cancel.client_order_id(KIND_CANCEL))]
    assert _own_states(journal.rows()) == {"SL\0Long": "active"}


def __test_bracket_ownership_persist_and_replay__(tmp_path):
    """Restart replay releases the orphan ownership row and re-asserts the surviving leg."""
    # Crash sim: a bracket replicated onto two legs, then one leg vanishes. The
    # restart pass releases the orphan row and re-asserts the surviving leg.
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))
    assert len(list(iter_active_bracket_ownerships(ctx))) == 2
    port.set_legs([_leg("10", "buy", 2.0, open_time=0.0)])  # leg "11" gone
    port.amended.clear()
    _run(eng.restart_replay(port))
    surviving = list(iter_active_bracket_ownerships(ctx))
    assert [row.extras[EXTRAS_KEY_BRACKET_OWN_LEG_ID] for row in surviving] == ["10"]
    assert [leg_id for leg_id, *_rest in port.amended] == ["10"]  # only "10" re-asserted
    store.close()


def __test_run_exit_bracket_midfan_reject_releases_only_unamended_row__(tmp_path):
    """A mid-fan amend reject releases only the unamended leg's row, keeping the attached one."""
    # Leg "10" amends OK, leg "11" rejects mid-fan. The reject surfaces as a
    # BracketAttachAfterFillRejectedError (open + unprotected position -> the
    # engine flattens defensively, not halts). Leg "11"'s persist-first
    # ownership row is released (its bracket never attached); leg "10"'s row
    # stays active — that bracket DOES exist and the defensive close flattens it.
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)],
                     fail_amend_leg="11")
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(BracketAttachAfterFillRejectedError) as excinfo:
        _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))
    assert excinfo.value.from_entry == "Long" and excinfo.value.exit_id == "TP"
    assert excinfo.value.position_side == "buy"  # flatten a long (exit side sell)
    assert [leg_id for leg_id, *_rest in port.amended] == ["10"]  # "11" never amended
    surviving = list(iter_active_bracket_ownerships(ctx))
    assert [row.extras[EXTRAS_KEY_BRACKET_OWN_LEG_ID] for row in surviving] == ["10"]


def __test_dropped_leg_clear_timeout_does_not_skip_survivor_amend__(tmp_path):
    """A dropped leg's clear timeout does not abort the fan; survivors still get new levels."""
    # F: run_exit_bracket pre-clears dropped survivor legs BEFORE amending the
    # survivors. If that pre-clear times out (OrderDispositionUnknownError) the
    # error MUST NOT abort the fan — the dispatch path would park it while
    # promoting the new intent into _active_intents, so the next diff sees
    # Pine == active, never re-runs the fan, and the survivors stay on STALE
    # protection forever. The dropped row stays "clearing" for drain/replay to
    # retry; the survivors get their NEW levels now.
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0),
                      _leg("12", "buy", 1.0, open_time=2.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    # First attach protects all three buys.
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))
    assert {row.extras[EXTRAS_KEY_BRACKET_OWN_LEG_ID]
            for row in iter_active_bracket_ownerships(ctx)} == {"10", "11", "12"}
    # An opposing sell appears: virtual FIFO consumes the oldest buy "10", which
    # now drops out of the survivor set on re-attach. The dropped leg's clear
    # times out; the survivor amend on "11"/"12" must still land the new levels.
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0),
                   _leg("11", "buy", 1.0, open_time=1.0),
                   _leg("12", "buy", 1.0, open_time=2.0),
                   _leg("20", "sell", 1.0, open_time=3.0)])
    port.fail_amend_unknown_leg = "10"
    port.amended.clear()
    res = _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.30, sl=0.90), port))
    # Survivors re-amended with the NEW levels despite the dropped-leg timeout.
    assert res.legs == ("11", "12")
    assert _amended_levels(port) == [("11", 1.30, 0.90), ("12", 1.30, 0.90)]
    rows = {row.extras[EXTRAS_KEY_BRACKET_OWN_LEG_ID]: row
            for row in iter_active_bracket_ownerships(ctx)}
    # Dropped leg "10" stranded in "clearing" for drain_clearing_rows to retry.
    assert rows["10"].extras[EXTRAS_KEY_BRACKET_OWN_STATE] == BRACKET_OWN_STATE_CLEARING
    # A healthy drain re-clears + releases the dropped row.
    port.fail_amend_unknown_leg = None
    _run(eng.drain_clearing_rows("EURUSD", port))
    assert {row.extras[EXTRAS_KEY_BRACKET_OWN_LEG_ID]
            for row in iter_active_bracket_ownerships(ctx)} == {"11", "12"}
    store.close()


def __test_restart_replay_clear_timeout_does_not_abort_startup__(tmp_path):
    """A re-clear timeout during restart replay does not abort startup; the row stays clearing."""
    # F: _replay_bracket_leg re-clears a "clearing" row at startup. If that
    # re-clear times out (OrderDispositionUnknownError) it must NOT propagate —
    # restart_replay runs inside a sync wrapper that only catches
    # ExchangeConnectionError, so an ambiguous round-trip would abort startup.
    # The row stays "clearing" for the next drain/replay to retry.
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))
    # Drive the row into "clearing" via a clear whose amend times out.
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry="Long"), port))
    assert (list(iter_active_bracket_ownerships(ctx))[0]
            .extras[EXTRAS_KEY_BRACKET_OWN_STATE] == BRACKET_OWN_STATE_CLEARING)
    # Restart (a fresh emulator: the process that sent the timed-out clear is
    # gone): the re-clear for leg "10" times out again — must NOT raise.
    port.fail_amend_unknown = False
    port.fail_amend_unknown_leg = "10"
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.restart_replay(port))  # no exception escapes
    rows = list(iter_active_bracket_ownerships(ctx))
    assert len(rows) == 1
    assert rows[0].extras[EXTRAS_KEY_BRACKET_OWN_STATE] == BRACKET_OWN_STATE_CLEARING
    # A later healthy replay re-clears (amend to None, NOT the original
    # 1.20/1.00) and releases the row: the cancel is honoured.
    port.fail_amend_unknown_leg = None
    port.amended.clear()
    _run(eng.restart_replay(port))
    assert _amended_levels(port) == [("10", None, None)]
    assert list(iter_active_bracket_ownerships(ctx)) == []
    store.close()


class _RefusingPort(_FakePort):
    """A port whose next bracket amends raise the given errors, in order."""

    def __init__(self, legs, refusals: list[Exception]) -> None:
        super().__init__(legs)
        self.refusals = list(refusals)

    async def amend_bracket(self, symbol, leg_id, **kwargs) -> None:
        if self.refusals:
            raise self.refusals.pop(0)
        await super().amend_bracket(symbol, leg_id, **kwargs)


def __test_a_refused_bracket_re_assert_never_aborts_the_replay__(tmp_path):
    """The venue refusing a journaled bracket (a crossed level) is recorded, not raised."""
    from pynecore.core.broker.exceptions import ExchangeOrderRejectedError as Rejected

    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))

    refusing = _RefusingPort([_leg("10", "buy", 2.0)],
                             [Rejected("stop above the market", level_crossed=True)])
    assert _run(eng.restart_replay(refusing)) is True
    refusals = eng.take_replay_refusals()
    assert [(r.intent_key, r.leg_id, r.sl_price) for r in refusals] == [
        ("TP\x00Long", "10", 1.00)]
    assert refusals[0].error.level_crossed
    assert eng.take_replay_refusals() == []
    assert [row.extras[EXTRAS_KEY_BRACKET_OWN_STATE]
            for row in iter_active_bracket_ownerships(ctx)] == ["active"]
    store.close()


def __test_the_re_arm_after_a_refused_replay_rewrites_the_same_ownership_row__(tmp_path):
    """A refused row is never left behind next to a second row for the same leg.

    The engine re-arms the refused exit through the regular dispatch, under
    a later bar's attach coid; the ownership row is keyed by exit and leg
    only, so the re-arm rewrites the refused row instead of adding one, and
    the next restart replays exactly the re-armed levels.
    """
    from pynecore.core.broker.exceptions import ExchangeOrderRejectedError as Rejected

    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))

    refusing = _RefusingPort([_leg("10", "buy", 2.0)],
                             [Rejected("stop above the market", level_crossed=True)])
    assert _run(eng.restart_replay(refusing)) is True
    assert len(eng.take_replay_refusals()) == 1

    rearm = _exit_env("TP", "Long", tp=1.20, sl=0.98)
    rearm = DispatchEnvelope(intent=rearm.intent, run_tag="t000", bar_ts_ms=2000)
    _run(eng.run_exit_bracket(rearm, refusing))
    rows = list(iter_active_bracket_ownerships(ctx))
    assert len(rows) == 1, "one leg, one ownership row"
    assert rows[0].extras[EXTRAS_KEY_BRACKET_OWN_STATE] == "active"

    replay_port = _FakePort([_leg("10", "buy", 2.0)])
    assert _run(eng.restart_replay(replay_port)) is True
    assert _amended_levels(replay_port) == [("10", 1.20, 0.98)]
    store.close()


def __test_a_crossed_refusal_of_a_bracket_attach_keeps_the_crossed_verdict__(tmp_path):
    """The engine tells Pine's crossed-level exit from a venue refusing protection."""
    from pynecore.core.broker.exceptions import (
        BracketAttachAfterFillRejectedError,
        ExchangeOrderRejectedError as Rejected,
    )

    store, ctx = _make_store(tmp_path)
    port = _RefusingPort([_leg("10", "buy", 2.0)],
                         [Rejected("stop above the market", level_crossed=True)])
    eng = OneWayEmulator(store_ctx=ctx)
    with pytest.raises(BracketAttachAfterFillRejectedError) as raised:
        _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))
    assert raised.value.level_crossed
    assert list(iter_active_bracket_ownerships(ctx)) == [], "the refused row is released"
    store.close()


def __test_a_bracket_re_assert_into_a_closed_market_retries_the_replay__(tmp_path):
    """A bracket re-assert refused by a closed market retries the replay on the next pass.

    The market-closed refusal is not recorded as a replay refusal; the retry amends the leg
    to the bracket's levels.
    """
    from pynecore.core.broker.exceptions import MarketClosedError

    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))

    closed = _RefusingPort([_leg("10", "buy", 2.0)], [MarketClosedError("market closed")])
    assert _run(eng.restart_replay(closed)) is False
    assert eng.take_replay_refusals() == []
    assert _run(eng.restart_replay(closed)) is True
    assert _amended_levels(closed) == [("10", 1.20, 1.00)]
    store.close()


def __test_a_refused_re_clear_on_restart_keeps_the_row_clearing__(tmp_path):
    """A re-clear refused at restart does not raise and keeps the row clearing."""
    from pynecore.core.broker.exceptions import MarketClosedError

    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 2.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20, sl=1.00), port))
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry="Long"), port))

    refusing = _RefusingPort([_leg("10", "buy", 2.0)], [MarketClosedError("closed")])
    assert _run(eng.restart_replay(refusing)) is True  # must not raise
    rows = list(iter_active_bracket_ownerships(ctx))
    assert [row.extras[EXTRAS_KEY_BRACKET_OWN_STATE] for row in rows] == [
        BRACKET_OWN_STATE_CLEARING]
    store.close()


# === Per-entry targeting and merged levels on shared legs ===============

_PYRAMID_LEVELS = {"L1": (1.30, 1.00), "L2": (1.25, 1.05), "L3": (1.20, 1.08)}


def _venue_levels(port: _FakePort) -> dict[str, tuple[float | None, float | None]]:
    """The protection each leg carries after every amend so far (the last one wins)."""
    levels: dict[str, tuple[float | None, float | None]] = {}
    for leg_id, _side, tp, sl, _trail, _coid in port.amended:
        levels[leg_id] = (tp, sl)
    return levels


def _pyramid_legs() -> list[PositionLeg]:
    return [_leg(str(n), "buy", 1.0, open_time=float(n), entry_id=f"L{n}") for n in (1, 2, 3)]


def _attach_pyramid_exits(eng: OneWayEmulator, port: _FakePort) -> None:
    for entry, (tp, sl) in _PYRAMID_LEVELS.items():
        res = _run(eng.run_exit_bracket(
            _exit_env(f"{entry}-X", entry, qty=1.0, tp=tp, sl=sl), port,
        ))
        assert res.legs == (entry.removeprefix("L"),)


def __test_hedged_pyramid_each_leg_carries_its_own_entrys_bracket__(journal):
    """Three pyramided entries, one leg each: every leg carries its own exit's levels.

    The live defect: every exit was amended onto every leg, so the last
    writer (L3-X) won on all three legs and L1's and L2's own levels existed
    nowhere on the venue.
    """
    port = _FakePort(_pyramid_legs())
    eng = journal.emulator()
    _attach_pyramid_exits(eng, port)
    assert _venue_levels(port) == {"1": (1.30, 1.00), "2": (1.25, 1.05), "3": (1.20, 1.08)}
    assert [leg_id for leg_id, *_rest in port.amended] == ["1", "2", "3"]
    assert len(list(journal.rows())) == 3  # one row per exit


def __test_hedged_pyramid_retiring_one_exit_touches_only_its_own_leg__(tmp_path):
    """Retiring L3-X amends only L3's leg; L1's and L2's protection stays untouched."""
    store, ctx = _make_store(tmp_path)
    legs = _pyramid_legs()
    port = _FakePort(legs)
    eng = OneWayEmulator(store_ctx=ctx)
    _attach_pyramid_exits(eng, port)
    port.set_legs(legs[:2])  # the venue closed leg 3 at L3-X's take-profit
    port.amended.clear()
    res = _run(eng.run_exit_bracket_clear(_cancel_env("L3-X", from_entry="L3"), port))
    assert res.legs == ("3",)
    # Leg 3 is closed: it carries no bracket, so its row is released without a
    # venue call, and no other leg is written.
    assert _amended_levels(port) == []
    assert {row.intent_key for row in iter_active_bracket_ownerships(ctx)} == {
        "L1-X\0L1", "L2-X\0L2"}
    # A restart re-asserts each remaining leg's own levels.
    port.amended.clear()
    assert _run(eng.restart_replay(port)) is True
    assert _venue_levels(port) == {"1": (1.30, 1.00), "2": (1.25, 1.05)}
    store.close()


def __test_tp_only_and_sl_only_exits_on_one_leg_union__(journal):
    """A TP-only and an SL-only exit of one entry both stay on the leg; retiring one keeps the other."""
    port = _FakePort([_leg("1", "buy", 1.0, entry_id="L1")])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "L1", qty=1.0, tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("SL", "L1", qty=1.0, sl=1.00), port))
    assert _amended_levels(port) == [("1", 1.20, None), ("1", 1.20, 1.00)]
    # The SL exit is modified: the TP stays.
    _run(eng.run_exit_bracket(_exit_env("SL", "L1", qty=1.0, sl=1.02), port))
    assert _venue_levels(port) == {"1": (1.20, 1.02)}
    port.amended.clear()
    _run(eng.run_exit_bracket_clear(_cancel_env("SL", from_entry="L1"), port))
    assert _amended_levels(port) == [("1", 1.20, None)]
    port.amended.clear()
    _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry="L1"), port))
    assert _amended_levels(port) == [("1", None, None)]
    assert list(journal.rows()) == []


def __test_unattributed_legs_keep_the_single_exit_behaviour__(journal):
    """A plugin that never attributes legs gets every exit replicated onto every leg."""
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    eng = journal.emulator()
    res = _run(eng.run_exit_bracket(_exit_env("L1-X", "L1", qty=1.0, tp=1.20, sl=1.00), port))
    assert res.legs == ("10", "11")
    assert _amended_levels(port) == [("10", 1.20, 1.00), ("11", 1.20, 1.00)]


def __test_two_exits_on_unattributed_legs_merge_to_the_more_protective_levels__(
        journal, monkeypatch):
    """Conflicting levels on one leg give the level the price reaches first, reported once.

    For a long the highest stop-loss and the lowest take-profit, independent
    of the order the exits attached in; retiring the tighter exit hands the
    leg back to the remaining one.
    """
    warnings = _capture_warnings(monkeypatch)
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("L1-X", "L1", qty=1.0, tp=1.30, sl=1.00), port))
    _run(eng.run_exit_bracket(_exit_env("L2-X", "L2", qty=1.0, tp=1.25, sl=1.05), port))
    assert _venue_levels(port) == {"10": (1.25, 1.05)}
    # A re-dispatch of the looser exit does not loosen the leg.
    _run(eng.run_exit_bracket(_exit_env("L1-X", "L1", qty=1.0, tp=1.30, sl=1.00), port))
    assert _venue_levels(port) == {"10": (1.25, 1.05)}
    assert len([w for w in warnings if "different levels" in w]) == 1
    _run(eng.run_exit_bracket_clear(_cancel_env("L2-X", from_entry="L2"), port))
    assert _venue_levels(port) == {"10": (1.30, 1.00)}


def __test_merge_mirrors_for_a_short_and_keeps_the_tightest_trail__(journal):
    """A short takes the lowest stop-loss and the highest take-profit; trailing takes the tightest."""
    port = _FakePort([_leg("20", "sell", 1.0)])
    eng = journal.emulator(mintick=0.01)
    _run(eng.run_exit_bracket(
        _exit_env("S1-X", "S1", side="buy", qty=1.0, tp=0.90, sl=1.20, trail=20.0), port))
    _run(eng.run_exit_bracket(
        _exit_env("S2-X", "S2", side="buy", qty=1.0, tp=0.95, sl=1.15, trail=10.0), port))
    leg_id, side, tp, sl, trail, _coid = port.amended[-1]
    assert (leg_id, side, tp, sl, trail) == ("20", "buy", 0.95, 1.15, 0.1)


def __test_an_entry_without_a_leg_never_covers_other_entries_legs__(journal, monkeypatch):
    """An exit whose entry holds no leg skips instead of covering other entries' legs.

    Attribution comes only from the bot's own records and lost attribution
    is ``None``, so every open leg attributed to another entry means the
    exit's entry holds no leg — e.g. its leg was just closed at the venue by
    its own take-profit and Pine re-emits the exit before the fill is booked.
    Putting that exit's (touched) levels on the other entry's leg would close
    or flatten a position it does not protect. The fan is a non-halting skip,
    reported once per exit, and the exit's rows from an earlier attach on a
    leg it no longer covers are retired.
    """
    warnings = _capture_warnings(monkeypatch)
    legs = [_leg("1", "buy", 1.0, open_time=1.0, entry_id="L1"),
            _leg("2", "buy", 1.0, open_time=2.0, entry_id="L2"),
            _leg("3", "buy", 1.0, open_time=3.0, entry_id="L3")]
    port = _FakePort(legs)
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("L1-X", "L1", qty=1.0, tp=1.30, sl=1.00), port))
    _run(eng.run_exit_bracket(_exit_env("L3-X", "L3", qty=1.0, tp=1.20, sl=1.08), port))
    assert _venue_levels(port) == {"1": (1.30, 1.00), "3": (1.20, 1.08)}

    # L3's leg closes at its take-profit; the fill is not booked yet and Pine
    # re-emits L3-X.
    port.set_legs(legs[:2])
    port.amended.clear()
    for _ in range(2):
        res = _run(eng.run_exit_bracket(
            _exit_env("L3-X", "L3", qty=1.0, tp=1.20, sl=1.08), port))
        assert res.skipped and res.entry_without_leg and res.legs == ()
        assert "'L3' holds no open leg" in (res.skip_reason or "")
    # L1's and L2's legs are never touched; only L3-X's own row on the closed
    # leg "3" is retired, without a venue call (a closed leg carries no bracket).
    assert _amended_levels(port) == []
    assert len([w for w in warnings if "attributed to an entry other than" in w]) == 1
    assert {row.intent_key for row in journal.rows()} == {"L1-X\0L1"}


def __test_an_entry_without_a_leg_retires_its_rows_from_legs_it_covered__(journal):
    """The skip still retires the exit from a leg it covered before, keeping co-owners' levels.

    L3-X protected the unattributed leg "9" next to L1-X; once the plugin
    attributes "9" to L1, L3 holds no leg: L3-X's row comes off "9" and the
    leg is re-amended to L1-X's levels alone.
    """
    port = _FakePort([_leg("9", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("L1-X", "L1", qty=1.0, tp=1.30, sl=1.00), port))
    _run(eng.run_exit_bracket(_exit_env("L3-X", "L3", qty=1.0, tp=1.20, sl=1.08), port))
    assert _venue_levels(port) == {"9": (1.20, 1.08)}
    port.set_legs([_leg("9", "buy", 1.0, entry_id="L1")])
    port.amended.clear()
    res = _run(eng.run_exit_bracket(_exit_env("L3-X", "L3", qty=1.0, tp=1.20, sl=1.08), port))
    assert res.skipped and res.entry_without_leg
    assert _amended_levels(port) == [("9", 1.30, 1.00)]
    assert {row.intent_key for row in journal.rows()} == {"L1-X\0L1"}


def __test_an_entry_without_an_attributed_leg_covers_the_unattributed_legs__(journal):
    """With unattributed legs open, an exit without a leg of its own covers just those."""
    port = _FakePort([_leg("1", "buy", 1.0, open_time=1.0, entry_id="L1"),
                      _leg("9", "buy", 1.0, open_time=2.0)])
    eng = journal.emulator()
    res = _run(eng.run_exit_bracket(_exit_env("L3-X", "L3", qty=1.0, tp=1.20, sl=1.08), port))
    assert res.legs == ("9",)
    # An exit without a from_entry covers every survivor leg.
    res = _run(eng.run_exit_bracket(_exit_env("ALL", "", qty=2.0, sl=1.00), port))
    assert res.legs == ("1", "9")


def __test_restart_replay_re_asserts_the_merged_levels_once_per_leg__(tmp_path):
    """The replay amends each leg once, with the merge of all of its owners."""
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20), port))
    sl_env = _exit_env("SL", "Long", sl=1.00)
    sl_env = DispatchEnvelope(intent=sl_env.intent, run_tag="t000", bar_ts_ms=2000)
    _run(eng.run_exit_bracket(sl_env, port))
    replay_port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                             _leg("11", "buy", 1.0, open_time=1.0)])
    assert _run(OneWayEmulator(store_ctx=ctx).restart_replay(replay_port)) is True
    assert sorted(_amended_levels(replay_port)) == [("10", 1.20, 1.00), ("11", 1.20, 1.00)]
    store.close()


def __test_a_retirement_left_clearing_re_asserts_the_remaining_owner__(tmp_path):
    """The drain and the replay finish an ambiguous retirement with the remaining owner's levels.

    Never all-``None`` while another exit still owns the leg, and under the
    persisted clear coid, never an attach coid.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("SL", "Long", sl=1.00), port))
    cancel = _cancel_env("TP", from_entry="Long")
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket_clear(cancel, port))
    port.fail_amend_unknown = False

    # The restart finishes it.
    port.amended.clear()
    assert _run(eng.restart_replay(port)) is True
    assert port.amended == [("10", "sell", None, 1.00, None, cancel.client_order_id(KIND_CANCEL))]
    assert [row.intent_key for row in iter_active_bracket_ownerships(ctx)] == ["SL\0Long"]

    # The first retirement's write never got a verdict, so the leg takes no
    # different write until it is settled: once its window has passed.
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    _run(eng.settle_leg_writes("EURUSD", port, UNSETTLED_WRITE_WINDOW_S))

    # The per-sync drain does the same for a retirement left clearing in-session.
    port.amended.clear()
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20), port))
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket_clear(cancel, port))
    port.fail_amend_unknown = False
    port.amended.clear()
    assert _run(eng.drain_clearing_rows("EURUSD", port)) == {"TP\0Long"}
    assert port.amended == [("10", "sell", None, 1.00, None, cancel.client_order_id(KIND_CANCEL))]
    assert [row.intent_key for row in iter_active_bracket_ownerships(ctx)] == ["SL\0Long"]
    store.close()


def __test_a_dropped_leg_keeps_its_other_owners_levels__(journal):
    """A leg leaving one exit's covered set is handed back to the exits still owning it."""
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("SL", "Long", sl=1.00), port))
    # An opposing leg nets "10" away; the TP exit re-attaches on "11" only.
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0),
                   _leg("11", "buy", 1.0, open_time=1.0),
                   _leg("20", "sell", 1.0, open_time=2.0)])
    port.amended.clear()
    res = _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.25), port))
    assert res.legs == ("11",)
    # Leg "10" is offset whole by the opposing leg: nothing of it is net
    # exposure, so it carries no bracket at all — the SL exit's stop left on it
    # would close an offset leg and flip the net position. Leg "11" holds the
    # merge of both owners.
    assert _amended_levels(port) == [("10", None, None), ("11", 1.25, 1.00)]


# === Venue rules on shared legs: unchanged amends, refused retirements ===

class _VenueRulesPort(_FakePort):
    """A port with two real venue rules.

    A stop-loss closer than ``min_dist`` to ``mid`` is refused (Capital.com's
    minimum stop distance), and with ``reject_identical`` an amend that
    changes nothing on a protected leg is refused ("nothing to amend").
    ``rate_limited`` makes every amend raise a venue throttle.
    """

    def __init__(self, legs, *, mid=1.10, min_dist=0.0, reject_identical=False) -> None:
        super().__init__(legs)
        self.mid = mid
        self.min_dist = min_dist
        self.reject_identical = reject_identical
        self.rate_limited = False
        self.current: dict[str, tuple[float | None, float | None, float | None]] = {}
        self.calls = 0

    async def amend_bracket(self, symbol, leg_id, *, side, tp_price, sl_price,
                            trail_offset, qty, coid) -> None:
        self.calls += 1
        if self.rate_limited:
            raise ExchangeRateLimitError("too many requests", retry_after=1.0)
        levels = (tp_price, sl_price, trail_offset)
        if sl_price is not None and abs(self.mid - sl_price) < self.min_dist:
            raise ExchangeOrderRejectedError(
                f"stop distance too small (sl={sl_price} mid={self.mid})")
        if (self.reject_identical and levels != (None, None, None)
                and self.current.get(leg_id) == levels):
            raise ExchangeOrderRejectedError("INVALID_REQUEST: Nothing to amend.")
        self.current[leg_id] = levels
        await super().amend_bracket(
            symbol, leg_id, side=side, tp_price=tp_price, sl_price=sl_price,
            trail_offset=trail_offset, qty=qty, coid=coid,
        )


def __test_an_attach_dominated_by_a_co_owner_sends_no_amend__(journal):
    """Attaching an exit whose levels a co-owner dominates changes nothing on the venue.

    The merge equals what the leg already holds, so no amend goes out (a
    venue refuses "nothing to amend", and a re-send resets a moved trailing
    stop); the attaching exit still owns the leg.
    """
    port = _VenueRulesPort([_leg("10", "buy", 1.0)], reject_identical=True)
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("A", "L", tp=1.15), port))
    res = _run(eng.run_exit_bracket(_exit_env("B", "L", tp=1.20), port))
    assert res.legs == ("10",) and not res.skipped
    assert _amended_levels(port) == [("10", 1.15, None)]
    assert _own_states(journal.rows()) == {"A\0L": "active", "B\0L": "active"}
    # Once A is retired, B's own level is what the leg must carry: sent.
    _run(eng.run_exit_bracket_clear(_cancel_env("A", from_entry="L"), port))
    assert _amended_levels(port) == [("10", 1.15, None), ("10", 1.20, None)]


def __test_retiring_a_dominated_owner_sends_no_amend__(journal):
    """Retiring an exit whose levels were all dominated leaves the leg as it is, row released."""
    port = _VenueRulesPort([_leg("10", "buy", 1.0)], reject_identical=True)
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("B", "L", tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("A", "L", tp=1.15), port))
    port.amended.clear()
    res = _run(eng.run_exit_bracket_clear(_cancel_env("B", from_entry="L"), port))
    assert res.legs == ("10",)
    assert port.amended == []
    assert _own_states(journal.rows()) == {"A\0L": "active"}


def __test_an_unconfirmed_amend_is_never_skipped_as_unchanged__(tmp_path):
    """Only an amend the venue confirmed makes a leg's levels known; anything else re-sends.

    An ambiguous attach, then the identical re-dispatch, goes out again; the
    restart replay re-asserts even on the instance that just confirmed the
    levels.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    port.fail_amend_unknown = True
    with pytest.raises(OrderDispositionUnknownError):
        _run(eng.run_exit_bracket(_exit_env("A", "L", tp=1.20, sl=1.00), port))
    port.fail_amend_unknown = False
    _run(eng.run_exit_bracket(_exit_env("A", "L", tp=1.20, sl=1.00), port))
    assert _amended_levels(port) == [("10", 1.20, 1.00)]
    _run(eng.run_exit_bracket(_exit_env("A", "L", tp=1.20, sl=1.00), port))
    assert len(port.amended) == 1  # confirmed and unchanged: skipped
    assert _run(eng.restart_replay(port)) is True
    assert _amended_levels(port) == [("10", 1.20, 1.00), ("10", 1.20, 1.00)]
    store.close()


def __test_a_refused_retirement_stays_clearing_and_never_raises__(tmp_path, monkeypatch):
    """The venue refusing the remaining owners' levels never ends the run.

    TP-only exit at 1.20 and SL-only exit at 1.09 on one leg; the price drifts
    to 1.093, inside the venue's minimum stop distance. Cancelling the TP
    exit re-sends sl=1.09 alone, which is refused: the TP row stays
    ``clearing``, one WARNING says the retired levels may still be armed,
    and neither the clear, the per-sync drain nor a restart raises. Once
    the price moves away the drain lands the retirement.
    """
    warnings = _capture_warnings(monkeypatch)
    store, ctx = _make_store(tmp_path)
    port = _VenueRulesPort([_leg("10", "buy", 1.0)], mid=1.10, min_dist=0.005)
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("TP", "L", tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("SL", "L", sl=1.09), port))
    port.mid = 1.093
    res = _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry="L"), port))
    assert res.legs == ()
    assert _own_states(iter_active_bracket_ownerships(ctx)) == {"TP\0L": BRACKET_OWN_STATE_CLEARING, "SL\0L": "active"}
    refusals = [w for w in warnings if "may still be armed" in w]
    assert len(refusals) == 1
    assert "TP" in refusals[0] and "stop distance too small" in refusals[0]

    assert _run(eng.drain_clearing_rows("EURUSD", port)) == set()
    restarted = OneWayEmulator(store_ctx=ctx)
    assert _run(restarted.restart_replay(port)) is True
    assert _run(restarted.drain_clearing_rows("EURUSD", port)) == set()
    assert _own_states(iter_active_bracket_ownerships(ctx)) == {"TP\0L": BRACKET_OWN_STATE_CLEARING, "SL\0L": "active"}
    assert len([w for w in warnings if "may still be armed" in w]) == 2  # once per instance

    port.mid = 1.12
    port.amended.clear()
    assert _run(restarted.drain_clearing_rows("EURUSD", port)) == {"TP\0L"}
    assert _amended_levels(port) == [("10", None, 1.09)]
    assert _own_states(iter_active_bracket_ownerships(ctx)) == {"SL\0L": "active"}
    store.close()


def __test_a_refused_retirement_does_not_stop_the_other_legs__(journal):
    """A refusal on one leg keeps that leg clearing; the exit's other legs are still retired."""
    port = _VenueRulesPort([_leg("10", "buy", 1.0, entry_id="L1"),
                            _leg("11", "buy", 1.0, entry_id="L2")],
                           mid=1.10, min_dist=0.005)
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "", qty=2.0, tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("SL1", "L1", qty=1.0, sl=1.09), port))
    port.mid = 1.093
    res = _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry=""), port))
    assert res.legs == ("11",)
    assert _amended_levels(port)[-1] == ("11", None, None)
    states = {(row.intent_key, row.extras[EXTRAS_KEY_BRACKET_OWN_LEG_ID]):
              row.extras[EXTRAS_KEY_BRACKET_OWN_STATE]
              for row in journal.rows()}
    assert states == {("TP\0", "10"): BRACKET_OWN_STATE_CLEARING,
                      ("SL1\0L1", "10"): "active"}


def __test_a_throttled_retirement_stays_clearing_and_never_raises__(tmp_path):
    """A venue throttle on a retirement stops the loop, keeps the rows clearing, and retries."""
    store, ctx = _make_store(tmp_path)
    port = _VenueRulesPort([_leg("10", "buy", 1.0), _leg("11", "buy", 1.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("TP", "L", tp=1.20), port))
    port.rate_limited = True
    port.calls = 0
    res = _run(eng.run_exit_bracket_clear(_cancel_env("TP", from_entry="L"), port))
    assert res.legs == ()
    assert port.calls == 1  # the second leg is not hammered
    assert set(_own_states(iter_active_bracket_ownerships(ctx)).values()) == {BRACKET_OWN_STATE_CLEARING}
    assert _run(eng.drain_clearing_rows("EURUSD", port)) == set()
    assert _run(OneWayEmulator(store_ctx=ctx).restart_replay(port)) is True
    port.rate_limited = False
    assert _run(eng.drain_clearing_rows("EURUSD", port)) == {"TP\0L"}
    assert list(iter_active_bracket_ownerships(ctx)) == []
    store.close()


def __test_a_refused_retirement_of_a_dropped_leg_keeps_the_survivor_amend__(journal):
    """A refused retirement on a dropped leg stays clearing and never fails the exit's own fan.

    The retirement concerns a leg the exit no longer covers; raising it as
    the exit's refusal would send the engine into the refused-exit recovery
    of a bracket the venue accepted on every leg it does cover.
    """
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("11", "buy", 1.0, open_time=1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.20), port))
    # An opposing leg nets "10" away; the venue refuses any amend on "10".
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0),
                   _leg("11", "buy", 1.0, open_time=1.0),
                   _leg("20", "sell", 1.0, open_time=2.0)])
    port._fail_amend_leg = "10"
    port.amended.clear()
    res = _run(eng.run_exit_bracket(_exit_env("TP", "Long", tp=1.25), port))
    assert res.legs == ("11",) and not res.skipped
    assert _amended_levels(port) == [("11", 1.25, None)]
    states = {row.extras[EXTRAS_KEY_BRACKET_OWN_LEG_ID]: row.extras[EXTRAS_KEY_BRACKET_OWN_STATE]
              for row in journal.rows()}
    assert states == {"10": BRACKET_OWN_STATE_CLEARING, "11": "active"}


def __test_a_co_owned_attach_refusal_is_not_an_after_fill_flatten__(journal, monkeypatch):
    """A refused attach on a leg another exit protects is the exit's refusal, not a flatten.

    The SL exit's 1.09 sits on the leg; the price drifts to 1.093 and the TP
    exit attaches: the venue refuses the merge (its stop rule). The leg still
    holds SL's level, so the engine must get the venue's plain reject (the
    refused-exit recovery: retry, then the defensive close) instead of
    :class:`BracketAttachAfterFillRejectedError` (an immediate flatten). The
    TP exit's row is released; SL's stays.
    """
    warnings = _capture_warnings(monkeypatch)
    port = _VenueRulesPort([_leg("10", "buy", 1.0)], mid=1.10, min_dist=0.005)
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("SL", "L", sl=1.09), port))
    port.mid = 1.093
    with pytest.raises(ExchangeOrderRejectedError) as raised:
        _run(eng.run_exit_bracket(_exit_env("TP", "L", tp=1.20), port))
    assert not isinstance(raised.value, BracketAttachAfterFillRejectedError)
    assert "stop distance too small" in str(raised.value)
    assert _own_states(journal.rows()) == {"SL\0L": "active"}
    assert len([w for w in warnings if "other exits also protect" in w]) == 1


def __test_a_co_owned_modify_refusal_restores_the_previous_row__(journal):
    """A refused modify on a co-owned leg keeps the exit's previous levels as its row.

    The venue still holds the merge with the exit's previous levels, so the
    row must keep them (a later retirement must take them off the leg).
    """
    port = _VenueRulesPort([_leg("10", "buy", 1.0)], mid=1.10, min_dist=0.005)
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("TP", "L", tp=1.20), port))
    _run(eng.run_exit_bracket(_exit_env("SL", "L", sl=1.09), port))
    port.mid = 1.093
    with pytest.raises(ExchangeOrderRejectedError) as raised:
        _run(eng.run_exit_bracket(_exit_env("TP", "L", tp=1.25), port))
    assert not isinstance(raised.value, BracketAttachAfterFillRejectedError)
    rows = {row.intent_key: row for row in journal.rows()}
    assert rows["TP\0L"].extras[EXTRAS_KEY_BRACKET_OWN_STATE] == "active"
    assert rows["TP\0L"].extras[EXTRAS_KEY_BRACKET_OWN_TP] == 1.20


def __test_a_sole_owner_attach_refusal_keeps_the_after_fill_flatten__(journal):
    """With no co-owner the refused attach still means an unprotected position."""
    port = _VenueRulesPort([_leg("10", "buy", 1.0)], mid=1.093, min_dist=0.005)
    eng = journal.emulator()
    with pytest.raises(BracketAttachAfterFillRejectedError):
        _run(eng.run_exit_bracket(_exit_env("SL", "L", sl=1.09), port))
    assert list(journal.rows()) == []


def __test_a_stop_and_a_trail_of_different_exits_are_reported_once__(journal, monkeypatch):
    """A fixed stop of one exit and a trail of another cannot be carried as asked; WARN once."""
    warnings = _capture_warnings(monkeypatch)
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator(mintick=0.01)
    _run(eng.run_exit_bracket(_exit_env("ST", "L", sl=1.00), port))
    _run(eng.run_exit_bracket(_exit_env("TR", "L", trail=10.0), port))
    _run(eng.run_exit_bracket(_exit_env("TR", "L", trail=10.0), port))
    leg_id, _side, tp, sl, trail, _coid = port.amended[-1]
    assert (leg_id, tp, sl, trail) == ("10", None, 1.00, 0.1)
    assert len([w for w in warnings if "fixed stop-loss and a trailing stop" in w]) == 1


def __test_one_exit_asking_for_a_stop_and_a_trail_is_not_reported__(journal, monkeypatch):
    """A single exit asking for both a fixed stop and a trail draws no conflict warning."""
    warnings = _capture_warnings(monkeypatch)
    port = _FakePort([_leg("10", "buy", 1.0)])
    eng = journal.emulator(mintick=0.01)
    _run(eng.run_exit_bracket(_exit_env("ST", "L", sl=1.00, trail=10.0), port))
    _run(eng.run_exit_bracket(_exit_env("TP", "L", tp=1.20), port))
    assert [w for w in warnings if "fixed stop-loss and a trailing stop" in w] == []


# === Protection covers the surviving quantity only ===

def __test_a_partly_offset_leg_gets_no_whole_leg_bracket_but_a_software_guard__(
        journal, monkeypatch):
    """A whole-leg bracket on a partly offset leg would flip the net position.

    Long 1.0 on leg "10", an opposing 0.4 on leg "20": the net position is
    long 0.6. A venue bracket closes the whole 1.0 when it fires and leaves
    the book short 0.4, so the leg is guarded in software for 0.6 instead.
    """
    warnings = _capture_warnings(monkeypatch)
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("20", "sell", 0.4, open_time=1.0)])
    eng = journal.emulator()
    res = _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=0.6, tp=1.20, sl=1.00), port))
    assert res.legs == ("10",) and not res.skipped
    assert port.amended == []  # no venue bracket anywhere
    assert eng.has_software_guards()
    assert len([w for w in warnings if "guarded in software" in w]) == 1
    # Inside the levels nothing fires.
    assert eng.software_guard_triggers("EURUSD", 1.10) == []
    (trigger,) = eng.software_guard_triggers("EURUSD", 0.99)
    assert (trigger.leg_id, trigger.side, trigger.reason, trigger.level) == (
        "10", "sell", "stop_loss", 1.00)
    assert trigger.qty == pytest.approx(0.6)
    assert trigger.from_entry == "Long" and trigger.exit_ids == ("X",)
    # A firing guard is not evaluated again until the engine settles its close.
    assert eng.software_guard_triggers("EURUSD", 0.98) == []
    eng.software_guard_settled("EURUSD", "10", outcome="retry")
    assert len(eng.software_guard_triggers("EURUSD", 0.98)) == 1
    eng.software_guard_settled("EURUSD", "10", outcome="closed")
    assert not eng.has_software_guards()


def __test_a_venue_bracket_is_cleared_before_the_leg_goes_under_the_software_guard__(tmp_path):
    """A leg bracketed whole and then partly offset loses the venue bracket first."""
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0)])
    eng = OneWayEmulator(store_ctx=ctx)
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, tp=1.20, sl=1.00), port))
    assert _amended_levels(port) == [("10", 1.20, 1.00)]
    assert port.amended_qty == [("10", 1.0)]  # the whole venue position
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0),
                   _leg("20", "sell", 0.4, open_time=1.0)])
    port.amended.clear()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=0.6, tp=1.25, sl=1.00), port))
    assert _amended_levels(port) == [("10", None, None)]
    (trigger,) = eng.software_guard_triggers("EURUSD", 1.26)
    assert (trigger.reason, trigger.level) == ("take_profit", 1.25)
    assert trigger.qty == pytest.approx(0.6)
    eng.software_guard_settled("EURUSD", "10", outcome="retry")

    # A restart keeps the leg under the guard and writes no venue bracket: its
    # rows record that the venue bracket is gone.
    replay_port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                             _leg("20", "sell", 0.4, open_time=1.0)])
    restarted = OneWayEmulator(store_ctx=ctx)
    assert _run(restarted.restart_replay(replay_port)) is True
    assert replay_port.amended == []
    (trigger,) = restarted.software_guard_triggers("EURUSD", 0.99)
    assert trigger.reason == "stop_loss" and trigger.qty == pytest.approx(0.6)

    # The opposing leg closes: the leg is whole net exposure again and gets
    # its venue bracket back, the guard is gone.
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0)])
    port.amended.clear()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, tp=1.30, sl=1.00), port))
    assert _amended_levels(port) == [("10", 1.30, 1.00)]
    assert not eng.has_software_guards()
    store.close()


def __test_a_leg_sharing_its_venue_position_is_never_bracketed_whole__(journal):
    """A venue position holding exposure the run does not own gets no position bracket.

    The run owns 1.0 of a venue position of 3.0: a position-attribute stop
    would close all 3.0. The leg is guarded for the run's 1.0, and a leg this
    run never wrote is not sent a clear either (it would wipe a bracket of the
    exposure's other owner).
    """
    port = _FakePort([_leg("1", "buy", 1.0, venue_qty=3.0)])
    eng = journal.emulator()
    res = _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    assert res.legs == ("1",)
    assert port.amended == []
    (trigger,) = eng.software_guard_triggers("EURUSD", 1.00)
    assert trigger.qty == pytest.approx(1.0) and trigger.reason == "stop_loss"
    eng.software_guard_settled("EURUSD", "1", outcome="retry")
    # Retiring the exit drops the guard, again without a venue call.
    _run(eng.run_exit_bracket_clear(_cancel_env("X", from_entry="Long"), port))
    assert port.amended == [] and not eng.has_software_guards()
    assert list(journal.rows()) == []


def __test_a_leg_that_starts_sharing_its_venue_position_loses_its_whole_stop__(journal):
    """Foreign exposure joining a whole-bracketed leg moves its stop to the software guard.

    The run owned the whole venue position when its stop went on. Once the
    venue position also holds exposure the run does not own, the stop would
    close that too; the next settle pass clears it and guards the run's own
    quantity instead, with no bracket operation of the strategy. When the
    foreign exposure leaves, the venue stop comes back. Neither switch
    confirms a parked exit.
    """
    port = _FakePort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    assert _amended_levels(port) == [("1", None, 1.00)]
    assert eng.watches_leg_shares() and not eng.needs_settling()
    port.set_legs([_leg("1", "buy", 1.0, venue_qty=3.0)])
    port.amended.clear()
    result = _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert _amended_levels(port) == [("1", None, None)]
    assert result.confirmed == frozenset() and result.refused == ()
    (trigger,) = eng.software_guard_triggers("EURUSD", 1.00)
    assert trigger.qty == pytest.approx(1.0) and trigger.reason == "stop_loss"
    eng.software_guard_settled("EURUSD", "1", outcome="retry")
    # An unchanged share is not re-driven: no venue write.
    port.amended.clear()
    _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert port.amended == []
    # The foreign exposure leaves: the whole-position stop is written again.
    port.set_legs([_leg("1", "buy", 1.0)])
    result = _run(eng.settle_leg_writes("EURUSD", port, 2.0))
    assert _amended_levels(port) == [("1", None, 1.00)]
    assert result.confirmed == frozenset()
    assert not eng.has_software_guards()
    # Retired: nothing is watched any more.
    _run(eng.run_exit_bracket_clear(_cancel_env("X", from_entry="Long"), port))
    assert not eng.watches_leg_shares()


def __test_a_share_switch_never_leaves_the_leg_without_either_protection__(journal):
    """The guard is armed before the venue stop is cleared, and kept until it is replaced.

    Both switch writes end without a verdict here: the venue may still hold
    the old stop or may already hold the new one, so the guard stays armed
    throughout.
    """
    port = _FakePort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    port.set_legs([_leg("1", "buy", 1.0, venue_qty=3.0)])
    port.fail_amend_unknown = True
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert eng.has_software_guards() and eng.needs_settling()
    # The clear's outcome becomes known (it landed), and the share goes back
    # to whole while the venue stop is re-written without a verdict.
    port.fail_amend_unknown = False
    port.venue["1"] = (None, None, None, 3.0)
    _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert eng.has_software_guards()
    port.set_legs([_leg("1", "buy", 1.0)])
    port.fail_amend_unknown = True
    _run(eng.settle_leg_writes("EURUSD", port, 2.0))
    assert eng.has_software_guards()
    (trigger,) = eng.software_guard_triggers("EURUSD", 1.00)
    assert trigger.qty == pytest.approx(1.0)


def __test_a_share_switch_whose_clear_never_left_is_retried_on_the_next_sync__(journal):
    """A dropped connection on the clear keeps the switch pending until the clear goes out.

    The clear raised :class:`ExchangeConnectionError` (never sent): the
    venue still holds the whole-position stop. The settle pass of the next
    sync must clear it again, the guard protecting the run's share meanwhile.
    """
    port = _FakePort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    port.set_legs([_leg("1", "buy", 1.0, venue_qty=3.0)])
    amend = port.amend_bracket
    drops = [ExchangeConnectionError("connection dropped")]

    async def dropping_amend(*args, **kwargs) -> None:
        if drops:
            raise drops.pop()
        await amend(*args, **kwargs)

    port.amend_bracket = dropping_amend
    port.amended.clear()
    with pytest.raises(ExchangeConnectionError):
        _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert port.amended == [] and eng.has_software_guards()
    assert port.venue["1"][1] == 1.00
    _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert _amended_levels(port) == [("1", None, None)]
    assert eng.has_software_guards()
    # Done: the next pass sends nothing more.
    _run(eng.settle_leg_writes("EURUSD", port, 2.0))
    assert _amended_levels(port) == [("1", None, None)]


def __test_a_failed_share_switch_reverted_by_the_venue_drops_the_guard__(journal):
    """A switch whose clear never left is reconciled even when the share goes back.

    The clear raised :class:`ExchangeConnectionError` with the guard already
    armed, and the foreign exposure left before the next sync: the leg is
    whole again, its earlier mode. The settle pass must still reconcile it,
    so the venue stop stays the leg's only protection and no software guard
    races it with a second close.
    """
    port = _FakePort([_leg("1", "buy", 1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    port.set_legs([_leg("1", "buy", 1.0, venue_qty=3.0)])
    amend = port.amend_bracket
    drops = [ExchangeConnectionError("connection dropped")]

    async def dropping_amend(*args, **kwargs) -> None:
        if drops:
            raise drops.pop()
        await amend(*args, **kwargs)

    port.amend_bracket = dropping_amend
    port.amended.clear()
    with pytest.raises(ExchangeConnectionError):
        _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert eng.has_software_guards() and port.venue["1"][1] == 1.00
    port.set_legs([_leg("1", "buy", 1.0)])
    _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert not eng.has_software_guards()
    assert eng.software_guard_triggers("EURUSD", 1.00) == []
    assert port.venue["1"][1] == 1.00
    assert all(sl == 1.00 for _leg_id, _tp, sl in _amended_levels(port))
    # Reconciled: the next pass sends nothing more.
    sent = list(port.amended)
    _run(eng.settle_leg_writes("EURUSD", port, 2.0))
    assert port.amended == sent and eng.watches_leg_shares()


def __test_a_port_with_a_native_sized_bracket_receives_the_protected_quantity__(journal):
    """Where the venue can size a leg bracket, the amend carries the surviving quantity."""
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("20", "sell", 0.4, open_time=1.0)])
    eng = journal.emulator(sized_leg_bracket=CapabilityLevel.NATIVE)
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=0.6, sl=1.00), port))
    assert _amended_levels(port) == [("10", None, 1.00)]
    assert [(leg_id, pytest.approx(qty)) for leg_id, qty in port.amended_qty] == [("10", 0.6)]
    assert not eng.has_software_guards()


def __test_a_software_guard_trails_from_the_first_price_and_only_in_favour__():
    """The guard's trailing stop arms at the first price and never moves back."""
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("20", "sell", 0.4, open_time=1.0)])
    eng = OneWayEmulator(store_ctx=None, mintick=0.01)
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=0.6, trail=5.0), port))
    assert eng.software_guard_triggers("EURUSD", 1.10) == []  # arms at 1.05
    assert eng.software_guard_triggers("EURUSD", 1.20) == []  # trails to 1.15
    assert eng.software_guard_triggers("EURUSD", 1.16) == []  # does not move back
    (trigger,) = eng.software_guard_triggers("EURUSD", 1.15)
    assert trigger.reason == "trailing_stop" and trigger.level == pytest.approx(1.15)


#: Per protected side: the legs (the guarded leg "10" partly offset by "20"),
#: the exit side, and the prices of the run. The trail (5 ticks of 0.01)
#: arms at the first price and moves to the second; after the restart the
#: first price does not reach the stop, the second does.
_TRAIL_SIDES = {
    'long': ("buy", "sell", (1.10, 1.20), (1.16, 1.15), 1.15),
    'short': ("sell", "buy", (1.10, 1.00), (1.04, 1.05), 1.05),
}


@pytest.mark.parametrize("fault", [None, "move_retried", "move_lost", "reattach"])
@pytest.mark.parametrize("side", list(_TRAIL_SIDES))
def __test_a_software_guard_trail_resumes_after_a_restart_never_looser__(
        tmp_path, side, fault):
    """A restarted software guard trails on from the last persisted extreme, not from the price.

    The guard's trail moved to its extreme before the process stopped. The
    restarted emulator re-arms the guard in the replay and resumes the
    trailing stop where the store left it, so a price that no longer reaches
    a trail started afresh still triggers it. Variants:

    * ``move_retried``: the write of the move fails once; the guard keeps the
      price in memory, and the next evaluation (a less favourable price)
      writes it before the restart.
    * ``move_lost``: the write of the move fails and the process stops before
      another evaluation: the restart resumes the last PERSISTED stop (the
      armed one), never a looser one.
    * ``reattach``: the exit is attached again (a modify of its take-profit)
      after the move; its rewritten ownership row keeps the trail.
    """
    leg_side, exit_side, (arm, move), (near, reach), level = _TRAIL_SIDES[side]
    opposing = "sell" if leg_side == "buy" else "buy"
    store, ctx = _make_store(tmp_path)

    def port() -> _FakePort:
        return _FakePort([_leg("10", leg_side, 1.0, open_time=0.0),
                          _leg("20", opposing, 0.4, open_time=1.0)])

    eng = OneWayEmulator(store_ctx=ctx, mintick=0.01)
    _run(eng.run_exit_bracket(
        _exit_env("X", "Long", side=exit_side, qty=0.6, trail=5.0), port()))
    assert eng.software_guard_triggers("EURUSD", arm) == []
    if fault in ("move_retried", "move_lost"):
        _fail_storage_once(ctx, 'upsert_order')
        with pytest.raises(sqlite3.OperationalError):
            eng.software_guard_triggers("EURUSD", move)
    else:
        assert eng.software_guard_triggers("EURUSD", move) == []
    if fault == "move_retried":
        assert eng.software_guard_triggers("EURUSD", near) == []
    if fault == "reattach":
        _run(eng.run_exit_bracket(_exit_env(
            "X", "Long", side=exit_side, qty=0.6, trail=5.0,
            tp=2.0 if leg_side == "buy" else 0.5), port()))
    if fault != "move_lost":
        # The memory guard trails from the moved extreme (and writes it now if
        # the move's write failed).
        assert eng.software_guard_triggers("EURUSD", near) == []

    restarted = OneWayEmulator(store_ctx=ctx, mintick=0.01)
    assert _run(restarted.restart_replay(port())) is True
    if fault == "move_lost":
        # The last persisted stop is the armed one, 5 ticks behind ``arm``.
        armed_stop = arm - 0.05 if leg_side == "buy" else arm + 0.05
        inside = armed_stop + 0.01 if leg_side == "buy" else armed_stop - 0.01
        assert restarted.software_guard_triggers("EURUSD", inside) == []
        (trigger,) = restarted.software_guard_triggers("EURUSD", armed_stop)
        assert trigger.level == pytest.approx(armed_stop)
    else:
        assert restarted.software_guard_triggers("EURUSD", near) == []
        (trigger,) = restarted.software_guard_triggers("EURUSD", reach)
        assert trigger.reason == "trailing_stop" and trigger.level == pytest.approx(level)
    store.close()


def __test_a_leg_back_under_a_venue_bracket_drops_the_guard_trail__(tmp_path):
    """A guard trail is the guard's own: a venue bracket in between ends it, also across a restart.

    The opposing leg closes, the guarded leg gets its venue bracket back and
    its rows lose the trail. When an opposing leg returns, the new guard
    trails from the next price, in this process and after a restart.
    """
    store, ctx = _make_store(tmp_path)
    mixed = [_leg("10", "buy", 1.0, open_time=0.0), _leg("20", "sell", 0.4, open_time=1.0)]
    port = _FakePort(list(mixed))
    eng = OneWayEmulator(store_ctx=ctx, mintick=0.01)
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=0.6, trail=5.0), port))
    eng.software_guard_triggers("EURUSD", 1.10)
    eng.software_guard_triggers("EURUSD", 1.20)
    assert [row.extras.get(EXTRAS_KEY_BRACKET_OWN_GUARD_TRAIL_EXTREME)
            for row in iter_active_bracket_ownerships(ctx)] == [pytest.approx(1.20)]
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0)])
    _run(eng.settle_leg_writes("EURUSD", port, 0.0))
    assert not eng.has_software_guards()
    assert [EXTRAS_KEY_BRACKET_OWN_GUARD_TRAIL_EXTREME in row.extras
            for row in iter_active_bracket_ownerships(ctx)] == [False]
    port.set_legs(list(mixed))
    _run(eng.settle_leg_writes("EURUSD", port, 1.0))
    assert eng.software_guard_triggers("EURUSD", 1.10) == []  # arms afresh at 1.10
    assert eng.software_guard_triggers("EURUSD", 1.06) == []
    restarted = OneWayEmulator(store_ctx=ctx, mintick=0.01)
    assert _run(restarted.restart_replay(_FakePort(list(mixed)))) is True
    assert restarted.software_guard_triggers("EURUSD", 1.06) == []
    (trigger,) = restarted.software_guard_triggers("EURUSD", 1.05)
    assert trigger.level == pytest.approx(1.05)
    store.close()


def __test_a_trigger_is_never_held_back_by_a_trail_write__(tmp_path):
    """A pass on which the guard triggers writes no trail, so a store fault cannot cost the trigger.

    The price jumps past the take-profit, which would also move the trail.
    The trigger comes back although the store fails every write; the moved
    extreme waits in memory. The close is retried: the next pass trails from
    that extreme and its write fails (raised, nothing triggers); once the
    store is back the write lands and the trail stop is where the jump left it.
    """
    store, ctx = _make_store(tmp_path)
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("20", "sell", 0.4, open_time=1.0)])
    eng = OneWayEmulator(store_ctx=ctx, mintick=0.01)
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=0.6, trail=5.0, tp=1.30), port))
    assert eng.software_guard_triggers("EURUSD", 1.10) == []
    failing = {'on': True}
    _fail_storage_once(ctx, 'upsert_order', when=lambda *a, **f: failing['on'], times=100)
    (trigger,) = eng.software_guard_triggers("EURUSD", 1.31)
    assert trigger.reason == "take_profit"
    eng.software_guard_settled("EURUSD", "10", outcome="retry")
    with pytest.raises(sqlite3.OperationalError):
        eng.software_guard_triggers("EURUSD", 1.29)
    failing['on'] = False
    assert eng.software_guard_triggers("EURUSD", 1.27) == []
    assert [row.extras.get(EXTRAS_KEY_BRACKET_OWN_GUARD_TRAIL_EXTREME)
            for row in iter_active_bracket_ownerships(ctx)] == [pytest.approx(1.31)]
    (trigger,) = eng.software_guard_triggers("EURUSD", 1.26)
    assert trigger.reason == "trailing_stop" and trigger.level == pytest.approx(1.26)
    store.close()


def __test_a_partly_offset_leg_on_a_whole_leg_only_venue_is_reported_unprotectable__(
        journal, monkeypatch):
    """Neither a sized bracket nor a partial close: the leg gets no bracket, loudly."""
    errors: list[str] = []
    monkeypatch.setattr(
        "pynecore.core.broker.one_way_emulator._blog_error",
        lambda msg, *args, **_kw: errors.append(msg % args),
    )
    port = _FakePort([_leg("10", "buy", 1.0, open_time=0.0),
                      _leg("20", "sell", 0.4, open_time=1.0)])
    port.supports_partial_leg_close = False
    eng = journal.emulator()
    for _ in range(2):
        _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=0.6, sl=1.00), port))
    assert port.amended == [] and not eng.has_software_guards()
    assert len([e for e in errors if "cannot be protected" in e]) == 1
    # With the opposing leg gone the leg is whole net exposure and is bracketed.
    port.set_legs([_leg("10", "buy", 1.0, open_time=0.0)])
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=1.0, sl=1.00), port))
    assert _amended_levels(port) == [("10", None, 1.00)]


def __test_a_software_guard_close_never_exceeds_what_survives_now__(journal):
    """The guard closes at most the leg's current net share, never its armed quantity.

    Long 10 against an opposing 4 arms a guard for 6. The opposing leg then
    grows to 9: closing 6 would turn a net long of 1 into a net short of 5.
    """
    port = _FakePort([_leg("10", "buy", 10.0, open_time=0.0),
                      _leg("20", "sell", 4.0, open_time=1.0)])
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=6.0, sl=1.00), port))
    (trigger,) = eng.software_guard_triggers("EURUSD", 0.99)
    assert trigger.qty == pytest.approx(6.0)
    port.set_legs([_leg("10", "buy", 10.0, open_time=0.0),
                   _leg("20", "sell", 9.0, open_time=1.0)])

    def guard_close() -> DispatchEnvelope:
        intent = CloseIntent(
            pine_id="__pyne_leg_guard__10", symbol="EURUSD", side="sell",
            qty=trigger.qty, immediately=True, synthetic_kind="leg_guard",
            target_leg_id="10", target_entry_id=trigger.from_entry,
        )
        return DispatchEnvelope(intent=intent, run_tag="t000", bar_ts_ms=1000)

    res = _run(eng.run_close(guard_close(), port))
    assert _dispatched(port) == [("10", 1)] and res.dispatched_qty == pytest.approx(1.0)
    # Nothing of the leg survives any more: the guard close sends nothing.
    port.closed.clear()
    port.set_legs([_leg("10", "buy", 10.0, open_time=0.0),
                   _leg("20", "sell", 10.0, open_time=1.0)])
    res = _run(eng.run_close(guard_close(), port))
    assert port.closed == [] and res.legs == () and not res.skipped


def __test_a_shared_venue_position_on_a_whole_position_venue_gets_no_guard__(
        journal, monkeypatch):
    """A guard there would close the whole venue position, the other owner's share too."""
    errors: list[str] = []
    monkeypatch.setattr(
        "pynecore.core.broker.one_way_emulator._blog_error",
        lambda msg, *args, **_kw: errors.append(msg % args),
    )
    port = _FakePort([_leg("1", "buy", 2.0, venue_qty=10.0)])
    port.supports_partial_leg_close = False
    eng = journal.emulator()
    _run(eng.run_exit_bracket(_exit_env("X", "Long", qty=2.0, sl=1.00), port))
    assert port.amended == [] and not eng.has_software_guards()
    assert len([e for e in errors if "cannot be protected" in e]) == 1
