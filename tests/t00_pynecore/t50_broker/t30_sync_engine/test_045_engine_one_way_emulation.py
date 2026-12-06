"""
One-way emulation on hedging venues: port routing, leg protection
"""
from dataclasses import replace

import pytest

from pynecore.core.broker.exceptions import (
    ExchangeConnectionError,
    OrderDispositionUnknownError,
    OrderSkippedByPlugin,
)
from pynecore.core.broker.idempotency import KIND_CLOSE
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.one_way_emulator import LegSettleResult
from pynecore.core.broker.models import (
    QuarantineKind,
    CloseIntent,
    EntryIntent,
    ExitIntent,
    OrderType,
    LegType,
    PositionLeg,
)
from pynecore.core.broker.software_partial_bracket_engine import PartialBracketLeg
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.store_helpers import (
    BRACKET_OWN_STATE_CLEARING as _BRACKET_OWN_STATE_CLEARING,
    EXTRAS_KEY_BRACKET_OWN_STATE as _EXTRAS_KEY_BRACKET_OWN_STATE,
    iter_active_bracket_ownerships as _iter_active_bracket_ownerships,
    iter_active_bracket_ownerships,
    BRACKET_OWN_STATE_CLEARING,
    update_bracket_ownership_state,
    LEG_KIND_SL_PARTIAL,
    LEG_STATE_TRIGGERING,
)
from pynecore.lib.strategy import Order, _order_type_normal
from pynecore.core.broker import sync_engine as sync_engine_module

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _hedge_close_fill,
    _restart_identity,
    _open_long,
    _book_long_entries,
    _mk_engine_with_sink,
    _pleg,
    _persist_bracket_ownership,
    _StopDistanceVenue,
)
from ._storage_scenarios import _hedge_venue


def __test_emulated_close_routes_through_position_port__():
    """With a position_port set, a close fans through ``close_leg`` not ``execute_close``."""
    b = MockBroker()
    b.position_port = b
    b.raw_legs = [_pleg("1", "buy", 2.0)]
    engine, _pos = _mk_engine(b)
    close = CloseIntent(pine_id="x", symbol=SYMBOL, side="sell", qty=2.0)
    engine._dispatch_new(close)
    # Fanned through the port, NOT execute_close; mapped under the leg close's
    # own client order id.
    assert b.close_leg_calls == [("1", 2)]
    assert b.close_calls == []
    parent_coid = engine._build_envelope(close).client_order_id(KIND_CLOSE)  # type: ignore[attr-defined]
    assert engine.order_mapping[close.intent_key] == [f"{parent_coid}:1"]


def __test_emulated_close_transient_fault_parks_controlled_not_raw__():
    """A raw ``TimeoutError`` from a port-path dispatch parks the write, never crashes.

    The port-path dispatches (run_close / run_reversal / run_exit_bracket)
    ride the same classified write bridge as their ``execute_*`` siblings —
    a bybit reversal close once let the raw bridge ``TimeoutError`` escape
    and kill the run outright. The close is parked for venue verification
    and new entries are blocked under the untranslated-fault cause.
    """
    b = MockBroker()
    b.position_port = b
    b.raw_legs = [_pleg("1", "buy", 2.0)]
    engine, _pos = _mk_engine(b)

    async def _timeout_close(symbol, leg_id, volume, coid):
        raise TimeoutError

    b.close_leg = _timeout_close
    close = CloseIntent(pine_id="x", symbol=SYMBOL, side="sell", qty=2.0)
    engine._dispatch_new(close)

    assert engine.pending_verification, "the close of unknown outcome was not parked"
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert 'untranslated_write_fault' in engine._entry_block_causes


def __test_emulated_exit_routes_through_position_port__():
    """With a position_port set, an exit replicates its bracket onto each leg, not execute_exit."""
    b = MockBroker()
    b.position_port = b
    b.raw_legs = [_pleg("1", "buy", 1.0, open_time=1.0),
                  _pleg("2", "buy", 1.0, open_time=2.0)]
    engine, _pos = _mk_engine(b)
    ex = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell",
                    qty=2.0, tp_price=120.0, sl_price=90.0)
    engine._dispatch_new(ex)
    # Bracket replicated onto BOTH legs via the port, NOT execute_exit.
    assert {leg_id for leg_id, _tp, _sl in b.amend_calls} == {"1", "2"}
    assert b.exit_calls == []
    assert set(engine.order_mapping[ex.intent_key]) == {"bracket:1", "bracket:2"}


def __test_emulated_entry_reversal_routes_through_position_port__():
    """An emulated reversal closes the opposing leg via the port and opens the residual qty."""
    b = MockBroker()
    b.position_port = b
    # Short 2 leg; a combined buy 3 reverses -> close the short, open residual 1.
    b.raw_legs = [_pleg("9", "sell", 2.0, open_time=1.0)]
    engine, pos = _mk_engine(b)
    entry = EntryIntent(pine_id="L", symbol=SYMBOL, side="buy", qty=3.0,
                        order_type=OrderType.MARKET)
    engine._dispatch_new(entry)
    assert b.close_leg_calls == [("9", 2)]  # opposing leg FIFO-closed
    # The venue still lists the short right after the close: the residual is
    # not opened beside it.
    assert b.place_leg_calls == []
    assert engine.order_mapping[entry.intent_key] == []
    assert b.entry_calls == []              # execute_entry NOT called
    # The diff loop registers the dispatched intent; the next sync sees the
    # short gone, and its residual drain opens the residual via the port and
    # maps the order id to the reversal's entry intent.
    engine._active_intents[entry.intent_key] = entry  # type: ignore[attr-defined]
    b.raw_legs = []
    pos.entry_orders["L"] = _entry_order("L", 3.0)
    engine.sync(BAR_TS)
    assert b.close_leg_calls == [("9", 2)]
    assert b.place_leg_calls == [1.0]       # residual opened via the port
    assert b.entry_calls == []
    assert engine.order_mapping[entry.intent_key] == ["xchg-1"]


def __test_an_entry_owing_its_reversal_residual_is_not_amended_or_reopened__():
    """A same-bar change of an entry whose market reversal still owes its residual waits for it.

    Buy 3 against a short of 2 closes the short and owes a one-unit residual,
    which opens once the read shows the short gone. Pine changes the entry to
    4 units on the same bar while the short is still listed: amending or
    re-dispatching the entry would open a second order next to the owed
    residual. The entry stays as it is until the residual opened.
    """
    b = MockBroker()
    b.position_port = b
    b.raw_legs = [_pleg("9", "sell", 2.0, open_time=1.0)]
    engine, pos = _mk_engine(b)
    entry = EntryIntent(pine_id="L", symbol=SYMBOL, side="buy", qty=3.0,
                        order_type=OrderType.MARKET)
    engine._dispatch_new(entry)
    assert b.close_leg_calls == [("9", 2)] and b.place_leg_calls == []
    engine._active_intents[entry.intent_key] = entry  # type: ignore[attr-defined]
    pos.entry_orders["L"] = _entry_order("L", 4.0)
    engine.sync(BAR_TS)
    assert b.modify_entry_calls == [] and b.place_leg_calls == [] and b.entry_calls == []
    assert engine.active_intents[entry.intent_key] == entry
    # The short is gone: the residual opens under the reversal first; only
    # then is the entry free for Pine's change.
    b.raw_legs = []
    engine.sync(BAR_TS)
    assert b.place_leg_calls[0] == 1.0


def __test_a_residual_opened_without_an_active_entry_is_adopted_not_dispatched_again__():
    """Pine's re-emission of a committed reversal's entry adopts the residual its breadcrumb opened.

    Buy 3 against a short of 2 closes the short and owes a one-unit residual.
    A fresh engine after a restart has no active intent for the entry: the
    drain opens the residual first, and Pine re-emits the entry in the same
    sync. Dispatching it again would open the whole three units next to the
    residual; the residual's order is mapped to the entry, so the re-emitted
    entry adopts it instead.
    """
    b = MockBroker()
    b.position_port = b
    b.raw_legs = [_pleg("9", "sell", 2.0, open_time=1.0)]
    engine, pos = _mk_engine(b)
    entry = EntryIntent(pine_id="L", symbol=SYMBOL, side="buy", qty=3.0,
                        order_type=OrderType.MARKET)
    engine._dispatch_new(entry)
    assert b.close_leg_calls == [("9", 2)] and b.place_leg_calls == []
    # No active intent and no order mapping, as on a fresh engine: the short
    # is gone, the drain opens the residual and Pine re-emits the entry.
    engine._order_mapping.pop(entry.intent_key, None)  # type: ignore[attr-defined]
    b.raw_legs = []
    pos.entry_orders["L"] = _entry_order("L", 3.0)
    engine.sync(BAR_TS)
    assert b.place_leg_calls == [1.0]
    assert b.entry_calls == []
    assert engine.active_intents[entry.intent_key] == entry
    assert engine.order_mapping[entry.intent_key] == ["xchg-1"]


def __test_emulated_close_below_grid_skips_non_halting__():
    """An emulated close quantized below the grid raises ``OrderSkippedByPlugin``, no dispatch."""
    b = MockBroker()
    b.position_port = b
    b.raw_legs = [_pleg("1", "buy", 0.4)]  # int() quantizer floors 0.4 -> 0
    engine, _pos = _mk_engine(b)
    close = CloseIntent(pine_id="x", symbol=SYMBOL, side="sell", qty=0.4)
    with pytest.raises(OrderSkippedByPlugin):
        engine._dispatch_new(close)
    assert b.close_leg_calls == []  # nothing dispatched on a below-grid skip


def __test_emulated_exit_flat_skips_non_halting__():
    """An emulated exit with no legs raises ``OrderSkippedByPlugin`` and amends nothing."""
    b = MockBroker()
    b.position_port = b
    b.raw_legs = []  # flat: no legs to protect
    engine, _pos = _mk_engine(b)
    ex = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell",
                    qty=2.0, sl_price=90.0)
    with pytest.raises(OrderSkippedByPlugin):
        engine._dispatch_new(ex)
    assert b.amend_calls == []  # nothing amended on a flat skip


def __test_emulated_filled_entry_side_flip_dispatches_reversal_not_modify__():
    """An opposite-side re-entry after a filled market entry dispatches a reversal.

    A same-Pine-ID opposite-side re-entry after the market entry FILLED is a fresh entry
    cycle, never a broker amend of the consumed order.

    ``strategy.entry("pos", long)`` fills; the consumed market entry stays in
    ``_active_intents`` as the sticky diff sentinel. ``strategy.entry("pos",
    short)`` then collides on the same ``intent_key`` with a different side —
    before the fix the diff routed it through ``_dispatch_modify`` →
    ``modify_entry``, amending an already-FILLED market order (cTrader rejects
    that with ORDER_NOT_FOUND). The dispatch must instead flow through
    ``_dispatch_new`` — the one-way reversal planner on a hedging plugin —
    FIFO-closing the long leg and opening the residual short.
    """
    b = MockBroker()
    b.position_port = b
    engine, pos = _mk_engine(b)
    pos.entry_orders["pos"] = _entry_order("pos", 1000.0)

    engine.sync(BAR_TS)
    assert b.place_leg_calls == [1000.0]  # pure add: long opened via the port
    engine._route_event(_fill_event('buy', 1000.0, 1.0, pine_id="pos"))
    assert pos.size == 1000.0

    # Pine reversal: same ID, opposite side; the broker now holds the long leg.
    pos.entry_orders["pos"] = _entry_order("pos", -1000.0)
    b.raw_legs = [_pleg("7", "buy", 1000.0, open_time=1.0)]
    engine.sync(BAR_TS + 60_000)

    assert b.modify_entry_calls == []  # a filled market order is not amendable
    assert b.close_leg_calls == [("7", 1000)]  # long leg closed, targeted
    # Close-then-open: the raw entry is parked until the book settles flat
    # — no combined-size dispatch, nothing opened yet.
    assert b.place_leg_calls == [1000.0]
    marker = engine._pending_reversal_opens["pos"]
    b.raw_legs = []
    engine._route_event(  # type: ignore[attr-defined]
        _hedge_close_fill(marker, 1000.0, 1.0))
    assert pos.size == 0.0
    assert b.place_leg_calls == [1000.0, 1000.0]
    active = engine.active_intents["pos"]
    assert isinstance(active, EntryIntent)
    assert active.side == 'sell'
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1000.0, 1.0, pine_id="pos", xchg_id="xchg-s",
                    fill_id="s-1"))
    assert pos.size == -1000.0


def __test_emulated_same_bar_filled_entry_reversal_bumps_retry_sequence__():
    """A same-bar reversal must not reuse the fully-filled entry's client ID."""
    b = MockBroker()
    b.position_port = b
    engine, pos = _mk_engine(b)
    pos.entry_orders["pos"] = _entry_order("pos", 1000.0)

    engine.sync(BAR_TS)
    engine._route_event(_fill_event('buy', 1000.0, 1.0, pine_id="pos"))

    pos.entry_orders["pos"] = _entry_order("pos", -1000.0)
    b.raw_legs = [_pleg("7", "buy", 1000.0, open_time=1.0)]
    engine.sync(BAR_TS)

    assert b.close_leg_calls == [("7", 1000)]
    marker = engine._pending_reversal_opens["pos"]
    b.raw_legs = []
    engine._route_event(  # type: ignore[attr-defined]
        _hedge_close_fill(marker, 1000.0, 1.0))
    assert b.place_leg_calls == [1000.0, 1000.0]
    assert engine._envelopes["pos"].retry_seq == 1


def __test_first_sync_drives_one_way_replay_when_emulating__():
    """The first sync drives the one-way restart replay once when a position_port is set."""
    b = MockBroker()
    b.position_port = b
    engine, _pos = _mk_engine(b)
    called: list = []
    orig = engine._one_way_emulator.restart_replay

    async def _spy(port):
        called.append(port)
        return await orig(port)

    engine._one_way_emulator.restart_replay = _spy
    engine.sync(BAR_TS)
    assert called == [b]  # driven once, with the port
    assert engine._one_way_replay_done is True
    engine.sync(BAR_TS + 60_000)
    assert len(called) == 1  # one-time only — not re-driven each sync


def __test_first_sync_skips_one_way_replay_when_not_emulating__():
    """A netting broker (no position_port) never drives the one-way restart replay."""
    b = MockBroker()  # position_port stays None
    engine, _pos = _mk_engine(b)
    called: list = []

    async def _spy(port):
        called.append(port)
        return True

    engine._one_way_emulator.restart_replay = _spy
    engine.sync(BAR_TS)
    assert called == []  # netting broker -> replay never driven
    assert engine._one_way_replay_done is False


def __test_one_way_replay_connection_error_retries_next_sync__():
    """A one-way replay connection error bails the sync and retries on the next sync."""
    b = MockBroker()
    b.position_port = b
    engine, _pos = _mk_engine(b)
    calls: list = []

    async def _spy(port):
        calls.append(port)
        if len(calls) == 1:
            raise ExchangeConnectionError("transient broker read failure")
        return True

    engine._one_way_emulator.restart_replay = _spy
    engine.sync(BAR_TS)  # first sync: replay errors -> sync bails, flag unset
    assert engine._one_way_replay_done is False
    assert len(calls) == 1
    engine.sync(BAR_TS + 60_000)  # retried on the next sync
    assert len(calls) == 2
    assert engine._one_way_replay_done is True


def __test_one_way_replay_refused_close_retries_next_sync__():
    """A replayed close the exchange refuses leaves the replay pending for the next sync.

    (Live incident: a bot restarted into a symbol holiday; the venue rejected
    the replayed reversal close and the reject escaped the startup sync, so
    the run died although the close was merely owed until trading resumed.)
    """
    b = MockBroker()
    b.position_port = b
    engine, _pos = _mk_engine(b)
    calls: list = []

    async def _spy(port):
        calls.append(port)
        return len(calls) > 1

    engine._one_way_emulator.restart_replay = _spy
    engine.sync(BAR_TS)  # first sync: a close was refused -> sync bails, flag unset
    assert engine._one_way_replay_done is False
    assert len(calls) == 1
    engine.sync(BAR_TS + 60_000)  # retried on the next sync, now complete
    assert len(calls) == 2
    assert engine._one_way_replay_done is True
    engine.sync(BAR_TS + 120_000)
    assert len(calls) == 2  # settled: not re-driven again


def __test_orphan_clear_timeout_drained_drops_envelope__(tmp_path):
    """An orphan clear that times out then re-clears via drain retires the stale envelope."""
    # The orphan sweep's DIRECT clear hits an ambiguous timeout: it leaves the
    # row "clearing" and `continue`s BEFORE the success path's `_drop_envelope`,
    # so the in-memory envelope/mapping for the orphan key survive. The per-sync
    # drain then re-clears + releases that same row. Without dropping the
    # envelope here, a later re-emission of the exit would have `_build_envelope`
    # reuse the stale anchor and rebuild the SAME attach coid, which an
    # idempotent plugin dedups -> the re-attach never arms. The drain must
    # therefore retire the engine state for every key it released that Pine no
    # longer emits, mirroring the direct-success path.
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        # The direct orphan clear amend times out (1), the drain's re-clear lands.
        b.fail_amend_unknown_count = 1
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(), symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        # Seed the engine state a prior in-session bracket dispatch would leave
        # behind for this exit key (envelope + per-leg ownership mapping).
        ex = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell",
                        qty=2.0, tp_price=120.0, sl_price=90.0)
        engine._build_envelope(ex)
        engine._order_mapping["X\0L"] = ["bracket:1"]
        assert "X\0L" in engine._envelopes
        engine._diff_and_dispatch([])  # Pine emits nothing -> the exit is orphan
        # Direct clear timed out then the drain re-cleared + released the row.
        assert b.fail_amend_unknown_count == 0  # one failure consumed
        assert list(iter_active_bracket_ownerships(ctx)) == []  # row released
        # The stale engine state is retired so a re-emission mints a fresh coid.
        assert "X\0L" not in engine._envelopes
        assert "X\0L" not in engine._order_mapping


def __test_drain_connection_failure_preserves_already_released_keys__(tmp_path):
    """A drain hitting a dropped link reports the keys already released, leaving rest clearing."""
    # A multi-row drain releases the first clearing row (durably closed in the
    # store, its key collected) and then the second leg's re-clear amend drops the
    # link with ``ExchangeConnectionError``. If that exception escaped, the partial
    # ``released`` set would be lost: the caller logs + retries but never retires
    # the first key's envelope/mapping, so its row is gone from the store yet the
    # stale anchor survives -> a later re-emission rebuilds the same attach coid an
    # idempotent plugin dedups, leaving the leg unprotected. The drain must instead
    # stop on the dropped link but still REPORT the keys it already released, and
    # leave the unprocessed row ``clearing`` for the next sync to retry.
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        # Two orphan exits, each owning one leg, both pre-marked ``clearing``.
        _persist_bracket_ownership(ctx, leg_id="1", intent_key="A\0L",
                                   pine_id="A", from_entry="L")
        _persist_bracket_ownership(ctx, leg_id="2", intent_key="B\0M",
                                   pine_id="B", from_entry="M")
        for coid in ("bo-test:1", "bo-test:2"):
            update_bracket_ownership_state(
                ctx, coid=coid, new_state=BRACKET_OWN_STATE_CLEARING,
            )
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 1.0), _pleg("2", "buy", 1.0)]
        # Leg "2"'s re-clear amend drops the link; leg "1" is processed first.
        b.fail_amend_conn_leg = "2"
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(), symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        # Seed the engine state a prior in-session dispatch would leave for both.
        for pine_id, from_entry, key, coid in (
            ("A", "L", "A\0L", "bracket:1"),
            ("B", "M", "B\0M", "bracket:2"),
        ):
            ex = ExitIntent(pine_id=pine_id, from_entry=from_entry, symbol=SYMBOL,
                            side="sell", qty=1.0, tp_price=120.0, sl_price=90.0)
            engine._build_envelope(ex)
            engine._order_mapping[key] = [coid]
        # The drain must NOT propagate the connection error: it returns the
        # already-released key so the engine can retire it.
        drained = engine._run_async(
            engine._one_way_emulator.drain_clearing_rows(SYMBOL, b),
        )
        assert drained == {"A\0L"}  # leg "1" released; leg "2" lost the link
        live = list(iter_active_bracket_ownerships(ctx))
        assert [r.intent_key for r in live] == ["B\0M"]  # leg "2" still clearing
        # Engine retires the released key's stale anchor; the unfinished one stays.
        for key in drained:
            engine._order_mapping.pop(key, None)
            engine._drop_envelope(key)
        assert "A\0L" not in engine._envelopes
        assert "A\0L" not in engine._order_mapping
        assert "B\0M" in engine._envelopes  # still owns a live clearing row


def _own_states(ctx) -> dict[str, str]:
    return {row.intent_key: row.extras[_EXTRAS_KEY_BRACKET_OWN_STATE]
            for row in _iter_active_bracket_ownerships(ctx)}


def __test_refused_one_way_retirement_never_kills_the_run__(tmp_path):
    """A definitive refusal of a retirement re-assert stays clearing and retries every sync.

    A TP-only and an SL-only exit share a leg; the price sits inside the
    venue's minimum stop distance, so cancelling the TP exit re-sends the SL
    alone and the venue refuses it. Before: the reject escaped ``sync()``
    from the diff-cancel, and the per-sync drain raised it again (also after
    every restart). Now the cancel is settled for the engine (like an
    unknown disposition: mapping and envelope retired), the TP row stays
    ``clearing``, the drain retries it on every sync — a throttle included —
    and lands it once the venue accepts.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 1.0)]
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(), symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        tp = ExitIntent(pine_id="TP", from_entry="L", symbol=SYMBOL, side="sell",
                        qty=1.0, tp_price=120.0)
        sl = ExitIntent(pine_id="SL", from_entry="L", symbol=SYMBOL, side="sell",
                        qty=1.0, sl_price=99.0)
        for intent in (tp, sl):
            engine._dispatch_new(intent)
            engine._active_intents[intent.intent_key] = intent
        venue = _StopDistanceVenue(b)
        b.amend_bracket = venue.amend_bracket  # type: ignore[method-assign]

        engine._diff_and_dispatch([sl])  # Pine drops the TP exit: must not raise
        assert venue.refused == [("1", None, 99.0)]
        assert _own_states(ctx) == {"TP\0L": _BRACKET_OWN_STATE_CLEARING, "SL\0L": "active"}
        assert tp.intent_key not in engine._active_intents
        assert tp.intent_key not in engine._envelopes
        assert tp.intent_key not in engine._order_mapping

        # The next sync retries (the orphan sweep re-clears the no longer
        # emitted key, then the drain): refused again, still no raise.
        engine._diff_and_dispatch([sl])
        assert len(venue.refused) == 3
        venue.throttled = True
        engine._diff_and_dispatch([sl])  # a throttled drain does not raise either
        venue.throttled = False
        venue.refusals = 0  # the price moved away: the venue accepts
        engine._diff_and_dispatch([sl])
        assert b.amend_calls[-1] == ("1", None, 99.0)
        assert _own_states(ctx) == {"SL\0L": "active"}
        assert engine._active_intents[sl.intent_key] == sl


def __test_throttled_orphan_retirement_after_restart_never_kills_the_run__(tmp_path):
    """The restart orphan sweep and the drain tolerate a venue throttle on the retirement."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx, intent_key="TP\0L", pine_id="TP")
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 1.0)]
        venue = _StopDistanceVenue(b)
        b.amend_bracket = venue.amend_bracket  # type: ignore[method-assign]
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(), symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        venue.throttled = True
        engine._diff_and_dispatch([])  # orphan clear + drain throttled: no raise
        assert _own_states(ctx) == {"TP\0L": _BRACKET_OWN_STATE_CLEARING}
        venue.throttled = False
        engine._diff_and_dispatch([])  # the drain clears the leg
        assert b.amend_calls[-1] == ("1", None, None)
        assert _own_states(ctx) == {}


def __test_co_owned_one_way_attach_refusal_retries_before_any_close__(tmp_path):
    """A refused attach of exit B on a leg exit A protects is retried, never flattened at once.

    The venue refuses the merge once (A's stop then inside its minimum
    distance) and accepts the retry: no defensive close, B owns the leg.
    Before: the refusal was wrapped as an after-fill reject and the engine
    flattened the position at once while A's protection was still on it.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 10.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        _book_long_entries(pos, ("L", 10.0))
        sl = ExitIntent(pine_id="SL", from_entry="L", symbol=SYMBOL, side="sell",
                        qty=10.0, sl_price=49_000.0)
        engine._dispatch_new(sl)
        venue = _StopDistanceVenue(b, refusals=1)
        b.amend_bracket = venue.amend_bracket  # type: ignore[method-assign]
        tp = ExitIntent(pine_id="TP", from_entry="L", symbol=SYMBOL, side="sell",
                        qty=10.0, tp_price=51_000.0)
        engine._dispatch_new(tp)
        assert venue.refused == [("1", 51_000.0, 49_000.0)]
        assert b.amend_calls[-1] == ("1", 51_000.0, 49_000.0)  # the retry landed
        assert b.close_leg_calls == []
        assert not engine._pending_defensive_close
        assert _own_states(ctx) == {"SL\0L": "active", "TP\0L": "active"}
        assert engine._order_mapping[tp.intent_key] == ["bracket:1"]


def __test_co_owned_one_way_attach_refused_twice_goes_through_the_exit_recovery__(tmp_path):
    """Refused again on the retry, the co-owned attach takes the refused-exit recovery.

    The venue will not carry B's levels: the position is closed defensively
    and new entries are quarantined (the regular second-refusal verdict),
    after exactly one retry; A's row is untouched until the close settles.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 10.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        _book_long_entries(pos, ("L", 10.0))
        sl = ExitIntent(pine_id="SL", from_entry="L", symbol=SYMBOL, side="sell",
                        qty=10.0, sl_price=49_000.0)
        engine._dispatch_new(sl)
        venue = _StopDistanceVenue(b)
        b.amend_bracket = venue.amend_bracket  # type: ignore[method-assign]
        tp = ExitIntent(pine_id="TP", from_entry="L", symbol=SYMBOL, side="sell",
                        qty=10.0, tp_price=51_000.0)
        with pytest.raises(OrderSkippedByPlugin) as skipped:
            engine._dispatch_new(tp)
        assert skipped.value.reason == "bracket_reject_defensive_close"
        assert len(venue.refused) == 2  # the attach and its one retry
        assert b.close_leg_calls == [("1", 10)]
        assert _own_states(ctx) == {"SL\0L": "active"}


def __test_one_way_exit_whose_entry_holds_no_leg_keeps_retrying__(tmp_path):
    """An exit whose entry holds no leg is skipped every sync, never marked active.

    Every open leg is attributed to entry "G"; the exit of entry "F" covers
    nothing (its leg is gone, the close not booked yet). The skip keeps the
    intent out of ``_active_intents`` so the next sync re-evaluates it, and
    once F's leg appears the bracket attaches.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        b.position_port = b
        g_leg = PositionLeg(leg_id="1", symbol=SYMBOL, side="buy", qty=1.0,
                            entry_price=100.0, open_time=0.0, unrealized_pnl=0.0,
                            entry_id="G")
        b.raw_legs = [g_leg]
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(), symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        ex = ExitIntent(pine_id="X", from_entry="F", symbol=SYMBOL, side="sell",
                        qty=1.0, tp_price=120.0, sl_price=90.0)
        for _ in range(2):
            engine._diff_and_dispatch([ex])
            assert ex.intent_key not in engine._active_intents
            assert b.amend_calls == []
        b.raw_legs = [g_leg, PositionLeg(
            leg_id="2", symbol=SYMBOL, side="buy", qty=1.0, entry_price=100.0,
            open_time=1.0, unrealized_pnl=0.0, entry_id="F")]
        engine._diff_and_dispatch([ex])
        assert b.amend_calls == [("2", 120.0, 90.0)]
        assert engine._active_intents[ex.intent_key] == ex


# === One-way: sized protection and unsettled protection writes ===

def __test_a_fired_software_leg_guard_closes_only_the_protected_quantity_of_its_leg__(tmp_path):
    """A partly offset leg is closed by its software guard for the net quantity, not whole.

    Long 10 on leg "1", an opposing 4 on leg "2": the position is net long 6.
    A venue bracket on leg "1" would close 10 and leave the book short 4.
    """
    store = BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker")
    ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
    b = MockBroker()
    b.position_port = b
    b.raw_legs = [_pleg("1", "buy", 10.0, open_time=1.0),
                  _pleg("2", "sell", 4.0, open_time=2.0)]
    engine, _pos = _mk_engine(b, store_ctx=ctx)
    ex = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell",
                    qty=6.0, tp_price=120.0, sl_price=90.0)
    engine._dispatch_new(ex)
    assert b.amend_calls == []  # no venue bracket on the partly offset leg
    assert engine.order_mapping[ex.intent_key] == ["bracket:1"]

    engine._drive_software_leg_guards(last_price=100.0)
    assert b.close_leg_calls == []
    engine._drive_software_leg_guards(last_price=89.0)
    assert b.close_leg_calls == [("1", 6)]
    assert b.close_calls == [] and b.amend_calls == []
    # The guard is done: a further tick beyond the stop sends nothing more.
    engine._drive_software_leg_guards(last_price=88.0)
    assert b.close_leg_calls == [("1", 6)]
    # The close's envelope is retired; its fill is recognised by its label.
    assert "__pyne_leg_guard__1" not in engine._envelopes
    assert engine._leg_guard_close_entries == {"__pyne_leg_guard__1": "L"}
    store.close()


def __test_a_skipped_software_leg_guard_close_keeps_the_guard_armed__():
    """A guard close the plugin declines is tried again on the next price."""
    b = MockBroker()
    b.position_port = b
    b.raw_legs = [_pleg("1", "buy", 10.0, open_time=1.0),
                  _pleg("2", "sell", 4.0, open_time=2.0)]
    engine, _pos = _mk_engine(b)
    engine._dispatch_new(ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL,
                                    side="sell", qty=6.0, sl_price=90.0))
    sent: list[tuple[str, int]] = []
    declined = [True]

    async def _close_leg(symbol, leg_id, volume, coid):
        if declined[0]:
            raise OrderSkippedByPlugin("leg busy", intent_key="x", reason="leg_busy")
        sent.append((leg_id, volume))

    b.close_leg = _close_leg
    engine._drive_software_leg_guards(last_price=89.0)
    assert sent == []
    declined[0] = False
    engine._drive_software_leg_guards(last_price=89.0)
    assert sent == [("1", 6)]


#: Leg changes after the whole-leg stop of ``L-X`` went onto leg "7" (long
#: 2.0), and the protection leg "7" needs once the change is in: the venue
#: legs before the change (``None``: leg "7" alone), the change, whether it
#: arrives as a fill of an opposite order of the script, and the expected
#: ``(mode, quantity)`` of leg "7" with its venue stop afterwards.
_LEG_CHANGES = {
    'opposite_fill': (None, [("7", "buy", 2.0), ("8", "sell", 0.5)], True,
                      ('software', 1.5), None),
    'foreign_opposing_leg': (None, [("7", "buy", 2.0), ("8", "sell", 0.5)], False,
                             ('software', 1.5), None),
    'offsetting_leg_partly_closed': ([("7", "buy", 2.0), ("8", "sell", 0.5)],
                                     [("7", "buy", 2.0), ("8", "sell", 0.2)], False,
                                     ('software', 1.8), None),
    'offsetting_leg_retired': ([("7", "buy", 2.0), ("8", "sell", 0.5)],
                               [("7", "buy", 2.0)], False, ('whole', 2.0), 90.0),
    'bracketed_leg_partly_closed': ([("7", "buy", 2.0), ("8", "sell", 0.5)],
                                    [("7", "buy", 1.0), ("8", "sell", 0.5)], False,
                                    ('software', 0.5), None),
}


@pytest.mark.parametrize("change", list(_LEG_CHANGES))
def __test_a_leg_change_re_decides_the_leg_protection_in_the_sync_that_sees_it__(
        tmp_path, change):
    """Whatever changes what a bracketed leg needs, the first sync that sees it re-decides it.

    A long 2.0 on leg "7" carries the whole-leg stop of ``L-X``. Then the
    legs change: an opposite order of the script fills on a new leg, an
    opposing leg the run did not open appears, the offsetting leg is partly
    closed or closed, or the bracketed leg itself shrinks. The first sync
    after the change (the fill drained by it) brings leg "7" to the
    protection its new share asks for: the software guard over the
    surviving quantity once a whole-leg stop would close more than the net
    exposure (its venue stop cleared), the whole-leg stop back once nothing
    offsets the leg any more. A later sync changes nothing.
    """
    before, after, by_fill, mode, stop = _LEG_CHANGES[change]
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        b.position_port = b
        engine, pos = _mk_engine(b, store_ctx=ctx)
        emulator = engine._one_way_emulator  # type: ignore[attr-defined]
        ts = BAR_TS

        def sync() -> None:
            nonlocal ts
            ts += 60_000
            engine.sync(ts, last_price=100.0)

        def legs(spec) -> list[PositionLeg]:
            return [_pleg(leg_id, side, qty, open_time=float(index + 1))
                    for index, (leg_id, side, qty) in enumerate(spec)]

        pos.entry_orders["L"] = _entry_order("L", 2.0)
        pos.exit_orders[("L-X", "L")] = _exit_order("L", -2.0, "L-X", stop=90.0)
        sync()
        _hedge_venue(b, legs([("7", "buy", 2.0)]))
        engine.on_order_event(replace(
            _fill_event('buy', 2.0, 100.0, pine_id="L", xchg_id="x-L", fill_id="f-L"),
            journal_fill_qty=2.0))
        sync()
        assert b.leg_brackets == {"7": (None, 90.0, None)}
        if before is not None:
            _hedge_venue(b, legs(before))
            sync()
        if by_fill:
            pos.entry_orders["O"] = Order("O", -0.5, order_type=_order_type_normal,
                                          limit=105.0)
            sync()
            _hedge_venue(b, legs(after))
            engine.on_order_event(replace(
                _fill_event('sell', 0.5, 105.0, pine_id="O", xchg_id="x-O", fill_id="f-O"),
                journal_fill_qty=0.5))
        else:
            _hedge_venue(b, legs(after))
        sync()
        guards = emulator._software_guards  # type: ignore[attr-defined]
        modes = emulator._protection_modes  # type: ignore[attr-defined]
        assert modes[(SYMBOL, "7")] == (mode[0], pytest.approx(mode[1]))
        assert b.leg_brackets["7"] == (None, stop, None)
        assert ([guard.qty for key, guard in guards.items() if key == (SYMBOL, "7")]
                == ([] if mode[0] == 'whole' else [pytest.approx(mode[1])]))
        amends = list(b.amend_calls)
        sync()
        assert b.amend_calls == amends


def __test_an_attach_without_a_verdict_is_settled_from_the_venue_and_unparked__(tmp_path):
    """A parked one-way attach is confirmed by reading the leg, and a newer modify waits for it."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        engine, _pos = _mk_engine(b, store_ctx=ctx)
        ex = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell",
                        qty=2.0, tp_price=120.0, sl_price=90.0)
        b.fail_amend_unknown_count = 1
        engine._dispatch_new(ex)
        assert len(engine.pending_verification) == 1  # parked, fate unknown
        engine._active_intents[ex.intent_key] = ex
        # The venue applied the write although no answer came back.
        b.leg_brackets["1"] = (120.0, 90.0, None)
        # A different stop must not go out while that write is unsettled.
        newer = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell",
                           qty=2.0, tp_price=120.0, sl_price=95.0)
        engine._dispatch_modify(ex, newer)
        assert b.amend_calls == [("1", 120.0, 90.0)]

        engine._settle_one_way_leg_writes(b)
        # Settled as landed; the leg is brought to the levels asked for now,
        # and the parked dispatches of the exit are retired.
        assert b.amend_calls == [("1", 120.0, 90.0), ("1", 120.0, 95.0)]
        assert engine.pending_verification == {}
        assert engine.order_mapping[ex.intent_key] == ["bracket:1"]


def __test_a_direct_exit_modify_waits_for_an_earlier_one_without_a_verdict__(monkeypatch):
    """Off the emulator too, a modify of unknown outcome holds the next modify of the exit.

    The earlier request may still reach the venue; sent after it, the newer
    levels would be replaced by the older ones when it lands.
    """
    clock = [1000.0]
    monkeypatch.setattr(sync_engine_module.time, "monotonic", lambda: clock[0])
    b = MockBroker()
    engine, pos = _mk_engine_with_sink(b, [])
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("TP", "L")] = _exit_order("L", -1.0, "TP", limit=120.0, stop=90.0)
    engine.sync(BAR_TS)
    assert len(b.exit_calls) == 1

    pos.exit_orders[("TP", "L")] = _exit_order("L", -1.0, "TP", limit=120.0, stop=92.0)
    b.raise_on_next_modify_exit = OrderDispositionUnknownError(
        "amend timed out", client_order_id="parked-amend")
    engine.sync(BAR_TS + 60_000)
    assert len(b.modify_exit_calls) == 1 and "parked-amend" in engine.pending_verification

    # A newer stop while the first modify has no verdict: nothing is sent.
    pos.exit_orders[("TP", "L")] = _exit_order("L", -1.0, "TP", limit=120.0, stop=95.0)
    clock[0] += 5.0
    engine.sync(BAR_TS + 120_000)
    assert len(b.modify_exit_calls) == 1

    # Once the window has passed the earlier write can no longer land late.
    clock[0] += sync_engine_module.UNSETTLED_WRITE_WINDOW_S
    engine.sync(BAR_TS + 180_000)
    assert len(b.modify_exit_calls) == 2
    assert b.modify_exit_calls[1][1].intent.sl_price == 95.0


def __test_a_partial_close_on_a_whole_leg_only_venue_closes_the_whole_leg__():
    """Where a leg cannot be reduced, a close of a part of it closes it whole.

    The script asks to close 1 of a 3-unit leg. The venue only closes whole
    legs, so 3 go out; the fill of 3 flattens the book and the run goes on.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long(b, engine, pos, qty=3.0)
    b.position_port = b
    b.supports_partial_leg_close = False
    b.raw_legs = [_pleg("1", "buy", 3.0, open_time=1.0)]

    engine._dispatch_new(CloseIntent(pine_id="L", symbol=SYMBOL, side="sell", qty=1.0))
    assert b.close_leg_calls == [("1", 3)]

    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 3.0, 50_100.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id="venue-close-1"),
        pine_id=None, from_entry="L",
    ))
    assert pos.size == 0.0
    assert not engine.quarantined


def __test_a_partial_exit_trigger_on_a_whole_leg_only_venue_closes_the_whole_leg__():
    """A fired partial ``strategy.exit`` closes its whole leg where a leg cannot be reduced.

    The exit covers 1 of a 3-unit leg. Its stop fires; the venue only closes
    whole legs, so 3 go out. The fill of 3 flattens the book, the leg of the
    partial bracket is retired with its parent and the run goes on.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long(b, engine, pos, qty=3.0)
    b.position_port = b
    b.supports_partial_leg_close = False
    b.raw_legs = [_pleg("1", "buy", 3.0, open_time=1.0)]
    leg = PartialBracketLeg(
        coid='leg-sl', symbol=SYMBOL, pine_id='X1', from_entry='L',
        leg_kind=LEG_KIND_SL_PARTIAL, leg_state=LEG_STATE_TRIGGERING,
        side='sell', qty=1.0, intent_key="X1\0L", parent_pine_entry_id='L',
        parent_entry_dispatch_ref='parent-coid', intent_partial_qty=1.0,
        trigger_level=49_900.0, oca_group=None, oca_type=None,
    )
    pbe = engine._partial_bracket_engine  # type: ignore[attr-defined]
    pbe._legs[leg.key] = leg
    pbe._legs_by_parent.setdefault((leg.symbol, leg.from_entry), set()).add(leg.key)

    engine._dispatch_partial_bracket_close(leg)  # type: ignore[attr-defined]
    assert b.close_leg_calls == [("1", 3)]
    assert not engine.quarantined

    b.raw_legs = []
    b.position = None
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 3.0, 49_900.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id="venue-close-1", fill_id="pt-1"),
        pine_id=None, from_entry="__pyne_partial_trigger__X1\0L\0sl_partial",
    ))
    assert pos.size == 0.0
    assert pos.open_trades == []
    engine.sync(BAR_TS + 60_000, last_price=49_900.0)
    assert not engine.quarantined
    assert list(pbe.iter_legs()) == []


def __test_one_way_replay_settles_unsettled_leg_writes_before_it_runs__():
    """A replay held by an unsettled leg write can progress: the settlement runs first.

    The settle pass of a sync sits after the replay, so a replay that ended
    unknown and then wanted a different write on that leg bailed every sync
    before the one pass that could release the leg.
    """
    b = MockBroker()
    b.position_port = b
    engine, _pos = _mk_engine(b)
    calls: list[str] = []
    emulator = engine._one_way_emulator

    async def _settle(symbol, port, now):
        calls.append('settle')
        return LegSettleResult()

    async def _replay(port):
        calls.append('replay')
        if calls.count('replay') == 1:
            raise OrderDispositionUnknownError("replayed amend timed out", client_order_id="c")
        return True

    emulator.needs_settling = lambda: True
    emulator.settle_leg_writes = _settle
    emulator.restart_replay = _replay
    engine.sync(BAR_TS)
    assert calls[:2] == ['settle', 'replay']
    assert engine._one_way_replay_done is False
    engine.sync(BAR_TS + 60_000)
    assert calls[2:4] == ['settle', 'replay']
    assert engine._one_way_replay_done is True
