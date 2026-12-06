"""
Bracket attach reject -> defensive close dispatch
"""
import logging
import time
from dataclasses import replace

import pytest

from pynecore.core.broker.exceptions import (
    BracketAttachAfterFillRejectedError,
    ExchangeConnectionError,
    OrderDispositionUnknownError,
    OrderSkippedByPlugin,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import OrderSyncEngine, _bracket_skip_reason
from pynecore.core.broker.one_way_emulator import BracketFanResult
from pynecore.core.broker.models import (
    BracketAttachRejectContext,
    QuarantineKind,
    CloseIntent,
    ExchangePosition,
    ExitIntent,
    LegType,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.lib.strategy import Trade

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _open_long,
    _bracket_reject_exit_intent,
    _bracket_reject_error,
    _pleg,
    _cancelled_event,
)


def __test_bracket_reject_of_a_level_crossed_at_fill_is_an_immediate_exit__(caplog):
    """A stop already crossed by the entry fill closes at market without an ERROR.

    Measured live (ctrader cycle 254, 2026-10-12): a reversal entry filled
    after the 21:00 UTC session break above its own stop-loss; the venue
    refused the stop, and the defensive close was exactly the immediate exit
    Pine books for a crossed level — yet it was logged as an ERROR.
    """
    b = MockBroker()
    b.raise_on_next_exit = _bracket_reject_error()
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.open_trades.append(Trade(
        size=1.0, entry_id="Long", entry_bar_index=0, entry_time=0,
        entry_price=48_990.0, commission=0.0, entry_comment=None,
        entry_equity=1_000_000.0,
    ))

    with caplog.at_level(logging.INFO):
        with pytest.raises(OrderSkippedByPlugin) as exc:
            engine._dispatch_new(_bracket_reject_exit_intent())  # noqa

    assert exc.value.reason == "protective_level_crossed_at_fill"
    assert len(b.close_calls) == 1
    assert not [rec for rec in caplog.records if rec.levelno >= logging.WARNING]

    caplog.clear()
    with caplog.at_level(logging.INFO):
        OrderSyncEngine._log_plugin_skip(exc.value)  # noqa
        OrderSyncEngine._log_plugin_skip(OrderSkippedByPlugin(  # noqa
            "below grid", intent_key="k", reason="below_min_volume"))
    assert [rec.levelno for rec in caplog.records] == [logging.INFO, logging.WARNING]


@pytest.mark.parametrize(("reason", "level"), [
    ("reversal_close_pending", logging.INFO),
    ("reversal_close_in_flight", logging.INFO),
    ("no_position_to_protect", logging.INFO),
    ("spot_full_close_pre_clear", logging.INFO),
    ("pre_clear_leg_fill_pending", logging.INFO),
    ("pre_clear_leg_filled", logging.INFO),
    ("position_book_incomplete", logging.INFO),
    ("position_book_incomplete_stalled", logging.WARNING),
    ("parent_entry_disposition_pending", logging.WARNING),
])
def __test_the_bots_own_protocol_steps_are_logged_as_info__(caplog, reason, level):
    """A stop-and-reverse or a flat book is routine; an unprotected or unknown state is not.

    Measured live: every reversal on every lane logged its parked entry and
    its held-back exits as WARNINGs (some 2300 lines across the lanes).
    """
    caplog.clear()
    with caplog.at_level(logging.INFO):
        OrderSyncEngine._log_plugin_skip(OrderSkippedByPlugin(  # noqa
            "skipped", intent_key="k", reason=reason))
    assert [rec.levelno for rec in caplog.records] == [level]


def __test_a_skipped_one_way_bracket_maps_to_its_skip_reason__():
    """Flat book, routine fill wait and stalled fill wait each carry their own reason."""
    assert _bracket_skip_reason(BracketFanResult(legs=(), skipped=True)) \
        == "no_position_to_protect"
    assert _bracket_skip_reason(BracketFanResult(
        legs=(), skipped=True, skip_reason="waiting")) == "position_book_incomplete"
    assert _bracket_skip_reason(BracketFanResult(
        legs=(), skipped=True, skip_reason="stuck", stalled=True,
    )) == "position_book_incomplete_stalled"


def __test_a_reversal_parks_its_entry_without_a_warning__(caplog):
    """A reversal parks its entry with one INFO line and no warning."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS)
    engine._route_event(_fill_event('sell', 1.0, 50_000.0, pine_id="S"))  # noqa: SLF001
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    caplog.clear()

    with caplog.at_level(logging.INFO):
        engine.sync(BAR_TS + 60_000)

    parked = [r for r in caplog.records if "Reversal entry L parked" in r.getMessage()]
    assert [r.levelno for r in parked] == [logging.INFO]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def __test_bracket_reject_of_a_level_the_market_crossed_is_an_immediate_exit__(caplog):
    """A level the market traded through before the attach is Pine's exit, not an ERROR.

    Measured live (bybit-inverse cycle 223, 2026-10-13): the long filled at
    83076.5 with its stop at 83053.3, but the last price had already fallen
    to 83052.9 when the trading stop was set, so Bybit refused it. The plugin
    flags such a refusal; the defensive close is the stop's exit.
    """
    b = MockBroker()
    b.raise_on_next_exit = _bracket_reject_error(level_crossed=True)
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.open_trades.append(Trade(
        size=1.0, entry_id="Long", entry_bar_index=0, entry_time=0,
        entry_price=50_000.0, commission=0.0, entry_comment=None,
        entry_equity=1_000_000.0,
    ))

    with caplog.at_level(logging.INFO):
        with pytest.raises(OrderSkippedByPlugin) as exc:
            engine._dispatch_new(_bracket_reject_exit_intent())  # noqa

    assert exc.value.reason == "protective_level_crossed_at_fill"
    assert "crossed by the market" in str(exc.value)
    assert len(b.close_calls) == 1
    assert not [rec for rec in caplog.records if rec.levelno >= logging.WARNING]


def __test_bracket_reject_below_the_fill_stays_an_error__(caplog):
    """A stop still on the protective side of the fill is a genuine reject."""
    b = MockBroker()
    b.raise_on_next_exit = _bracket_reject_error()
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.open_trades.append(Trade(
        size=1.0, entry_id="Long", entry_bar_index=0, entry_time=0,
        entry_price=50_000.0, commission=0.0, entry_comment=None,
        entry_equity=1_000_000.0,
    ))

    with caplog.at_level(logging.INFO):
        with pytest.raises(OrderSkippedByPlugin) as exc:
            engine._dispatch_new(_bracket_reject_exit_intent())  # noqa

    assert exc.value.reason == "bracket_reject_defensive_close"
    assert [rec for rec in caplog.records if rec.levelno >= logging.ERROR]


def __test_bracket_reject_dispatches_defensive_close_and_skips_intent__():
    """Bracket attach reject dispatches a defensive close, skips the exit intent, and does not halt.

    The plugin raises :class:`BracketAttachAfterFillRejectedError`
    after a parent fill committed but the protective bracket attach was
    rejected. The sync engine must:

    1. Dispatch a market :class:`CloseIntent` with the OPPOSITE side
       (long parent → 'sell' close) for the same qty/symbol — defensive
       close to flatten the unprotected position.
    2. Surface the original exit intent as :class:`OrderSkippedByPlugin`
       so the caller drops it from ``_active_intents`` and lets the next
       bar re-evaluate from real state.
    3. NOT block — no quarantine of any kind once the close went out.
    """
    b = MockBroker()
    b.raise_on_next_exit = _bracket_reject_error()
    engine, _pos = _mk_engine(b)

    intent = _bracket_reject_exit_intent()
    with pytest.raises(OrderSkippedByPlugin) as exc:
        engine._dispatch_new(intent)

    assert exc.value.reason == "bracket_reject_defensive_close"
    assert exc.value.intent_key == intent.intent_key

    # Defensive close was dispatched: opposite side, same qty/symbol.
    assert len(b.close_calls) == 1
    close_env = b.close_calls[0]
    assert isinstance(close_env.intent, CloseIntent)
    assert close_env.intent.side == 'sell'  # long parent → close sells
    assert close_env.intent.qty == 1.0
    assert close_env.intent.symbol == SYMBOL
    assert close_env.intent.immediately is True
    assert close_env.intent.synthetic_kind == 'defensive_close'
    assert close_env.intent.target_position_coid == 'coid-entry'
    assert close_env.intent.target_exchange_id == 'deal-L'
    assert close_env.intent.target_entry_id is None

    # Did not block — no quarantine on the engine.
    assert not engine.quarantined


def __test_bracket_reject_without_exchange_id_still_dispatches_close__():
    """Generic defensive closing does not require a broker position id."""
    b = MockBroker()
    b.raise_on_next_exit = BracketAttachAfterFillRejectedError(
        "bracket attach reject",
        position_coid='coid-entry',
        symbol=SYMBOL,
        position_side='buy',
        qty=1.0,
        from_entry='Long',
    )
    engine, _pos = _mk_engine(b)

    with pytest.raises(OrderSkippedByPlugin):
        engine._dispatch_new(_bracket_reject_exit_intent())

    assert len(b.close_calls) == 1
    close_intent = b.close_calls[0].intent
    assert isinstance(close_intent, CloseIntent)
    assert close_intent.target_position_coid == 'coid-entry'
    assert close_intent.target_exchange_id is None
    assert not engine.quarantined


def __test_bracket_reject_short_position_close_side_is_buy__():
    """Bracket-reject defensive close of a short parent uses a 'buy' market order.

    Symmetry guard: a short parent must be closed with a 'buy'
    market order. Easy to flip accidentally because the *exit* intent's
    side ('buy' for short SL/TP) and the *position* side ('sell') are
    inverses."""
    b = MockBroker()
    err = BracketAttachAfterFillRejectedError(
        "bracket attach reject",
        position_deal_id='deal-S',
        position_coid='coid-short-entry',
        symbol=SYMBOL,
        position_side='sell',  # short parent
        qty=2.5,
        from_entry='Short',
    )
    b.raise_on_next_exit = err
    engine, _pos = _mk_engine(b)

    intent = ExitIntent(
        pine_id='Bracket', from_entry='Short', symbol=SYMBOL,
        side='buy', qty=2.5, tp_price=49_000.0, sl_price=51_000.0,
    )
    with pytest.raises(OrderSkippedByPlugin):
        engine._dispatch_new(intent)

    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.side == 'buy'
    assert b.close_calls[0].intent.qty == 2.5


def __test_bracket_reject_zero_residual_skips_close_and_does_not_halt__():
    """A proven-flat (qty=0) bracket reject dispatches NO defensive close and does not halt.

    When the plugin measured that a racing sibling fill consumed the
    ENTIRE bracket quantity, the reject arrives with ``qty=0`` — the
    position is already flat. The engine must not synthesize a
    zero-quantity :class:`CloseIntent`: a real plugin would skip it
    below the venue grid and the skip branch would escalate to a
    manual-intervention halt for a position that needs no intervention.
    The exit intent is surfaced as skipped, the re-dispatch guard is
    armed, and the run continues.
    """
    b = MockBroker()
    err = BracketAttachAfterFillRejectedError(
        "bracket attach reject",
        position_deal_id='deal-L',
        position_coid='coid-entry',
        symbol=SYMBOL,
        position_side='buy',
        qty=0.0,
        from_entry='Long',
    )
    b.raise_on_next_exit = err
    engine, _pos = _mk_engine(b)

    intent = _bracket_reject_exit_intent()
    with pytest.raises(OrderSkippedByPlugin) as exc:
        engine._dispatch_new(intent)

    assert exc.value.reason == "bracket_reject_defensive_close"
    assert exc.value.intent_key == intent.intent_key
    # No close dispatched at all — the position is proven flat.
    assert b.close_calls == []
    # The sync-loop guard against re-dispatching brackets for this
    # entry is still armed, same as on the dispatched-close path.
    assert 'Long' in engine._defensively_closed_entries_this_sync
    assert not engine.quarantined


def __test_bracket_reject_from_exit_modify_dispatches_defensive_close__():
    """A bracket reject raised by ``modify_exit`` runs the recovery instead of crashing the sync.

    The plugin's ``modify_exit`` can fall back to cancel+recreate (bracket
    shape change, missing inverse anchor, vanished amended leg), whose
    ``execute_exit`` recreate can reject AFTER the parent fill.
    ``_dispatch_modify`` must route the exception into
    :meth:`_handle_bracket_attach_after_fill_reject` exactly like
    ``_dispatch_new`` does — the defensive close dispatches, the exit slot
    is dropped, and ``sync()`` returns instead of propagating.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("Bracket", "L")] = _exit_order(
        "L", -1.0, "Bracket", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    assert len(b.exit_calls) == 1

    pos.exit_orders[("Bracket", "L")] = _exit_order(
        "L", -1.0, "Bracket", limit=61_000.0, stop=45_000.0,
    )
    b.raise_on_next_modify_exit = BracketAttachAfterFillRejectedError(
        "bracket recreate rejected after parent fill",
        position_deal_id='deal-L',
        position_coid='coid-entry',
        symbol=SYMBOL,
        position_side='buy',
        qty=1.0,
        from_entry='L',
    )
    engine.sync(BAR_TS)  # must not raise

    assert len(b.modify_exit_calls) == 1
    # Defensive close dispatched: opposite side, same qty/symbol.
    assert len(b.close_calls) == 1
    close_env = b.close_calls[0]
    assert isinstance(close_env.intent, CloseIntent)
    assert close_env.intent.side == 'sell'
    assert close_env.intent.qty == 1.0
    assert close_env.intent.immediately is True
    # The exit slot was dropped so the next bar re-evaluates from scratch.
    assert "Bracket\0L" not in engine.active_intents
    assert not engine.quarantined


def __test_bracket_reject_zero_residual_from_exit_modify_does_not_halt__():
    """A proven-flat (qty=0) bracket reject from ``modify_exit`` skips the close and keeps running.

    Same routing as the previous test with the proven-flat contract: the
    sibling fill already flattened the position, so no defensive close
    dispatches, the re-dispatch guard is armed, and the run continues.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("Bracket", "L")] = _exit_order(
        "L", -1.0, "Bracket", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    assert len(b.exit_calls) == 1

    pos.exit_orders[("Bracket", "L")] = _exit_order(
        "L", -1.0, "Bracket", limit=61_000.0, stop=45_000.0,
    )
    b.raise_on_next_modify_exit = BracketAttachAfterFillRejectedError(
        "bracket recreate rejected, sibling fill flattened the position",
        position_deal_id='deal-L',
        position_coid='coid-entry',
        symbol=SYMBOL,
        position_side='buy',
        qty=0.0,
        from_entry='L',
    )
    engine.sync(BAR_TS)  # must not raise

    assert len(b.modify_exit_calls) == 1
    assert b.close_calls == []
    # Proven flat: no pending defensive-close marker was armed (no close
    # FILL will ever arrive to settle one).
    assert 'L' not in engine._pending_defensive_close
    assert "Bracket\0L" not in engine.active_intents
    assert not engine.quarantined


def __test_bracket_reject_defensive_close_timeout_does_not_block__():
    """A parked (timed-out) defensive close does not block new entries.

    Defensive close itself parks (timeout) — at worst the position
    stays open until the next reconcile, and the grace probe follows it."""
    b = MockBroker()
    b.raise_on_next_exit = _bracket_reject_error()

    # Wire up execute_close to time out (parked disposition).
    original_close = b.execute_close

    async def _timeout_close(envelope):
        raise OrderDispositionUnknownError(
            "close timeout", client_order_id='c-coid',
        )

    b.execute_close = _timeout_close  # type: ignore[method-assign]
    engine, _pos = _mk_engine(b)

    intent = _bracket_reject_exit_intent()
    with pytest.raises(OrderSkippedByPlugin):
        engine._dispatch_new(intent)

    assert not engine.quarantined

    # Cleanup so other tests (if MockBroker was shared, which it isn't here)
    # don't trip — defensive belt-and-suspenders.
    b.execute_close = original_close  # type: ignore[method-assign]


def __test_bracket_reject_defensive_close_that_did_not_go_out_queues_a_retry__():
    """A defensive close the plugin says never left queues the close again and blocks new entries.

    The close did not go out (the request never left the client), so no
    marker stays armed, the close is queued for the next reconcile and new
    entries are blocked under the entry's defensive-close cause. The exit is
    surfaced as skipped and the run goes on."""
    b = MockBroker()
    b.raise_on_next_exit = _bracket_reject_error()

    async def _broken_close(envelope):
        raise ExchangeConnectionError("close request never left")

    b.execute_close = _broken_close  # type: ignore[method-assign]
    engine, _pos = _mk_engine(b)

    intent = _bracket_reject_exit_intent()
    with pytest.raises(OrderSkippedByPlugin) as exc:
        engine._dispatch_new(intent)

    assert exc.value.intent_key == intent.intent_key
    assert 'Long' not in engine._pending_defensive_close
    retry = engine._defensive_close_retries['coid-entry']  # type: ignore[attr-defined]
    assert retry.context.position_deal_id == 'deal-L'
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert 'defensive_close:Long' in engine._entry_block_causes
    assert not engine.venue_writes_blocked


def __test_a_defensive_close_retry_survives_a_restart__(tmp_path):
    """A defensive close owed when the process stops is sent again by the next one.

    The retry is stored on the position's journal row; the restart holds it
    again, blocks new entries under the entry's cause, waits for an attempt
    of the earlier process to settle, and then sends the close sized from the
    venue position under a fresh attempt id.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(strategy_id="t025", symbol=SYMBOL, timeframe="60",
                        account_id="testbroker-demo", label=None),
            script_source="src", script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry', symbol=SYMBOL, side='buy', qty=1.0,
            state='confirmed', pine_entry_id='Long', filled_qty=1.0,
            extras={'kind': 'position'},
        )
        b1 = MockBroker()
        b1.raise_on_next_exit = _bracket_reject_error()
        b1.raise_on_next_close = ExchangeConnectionError("close request never left")
        engine1, _pos1 = _mk_engine(b1, store_ctx=ctx)
        with pytest.raises(OrderSkippedByPlugin):
            engine1._dispatch_new(_bracket_reject_exit_intent())
        assert 'coid-entry' in engine1._defensive_close_retries  # type: ignore[attr-defined]
        stored = ctx.get_order('coid-entry')
        assert stored is not None and 'defensive_close_retry' in (stored.extras or {})

        b2 = MockBroker()
        engine2, pos2 = _mk_engine(b2, store_ctx=ctx)
        engine2._replay_pending_defensive_closes()  # type: ignore[attr-defined]
        retry = engine2._defensive_close_retries['coid-entry']  # type: ignore[attr-defined]
        assert retry.context.position_deal_id == 'deal-L'
        assert 'defensive_close:Long' in engine2._entry_block_causes  # type: ignore[attr-defined]

        pos2.entry_orders["Long"] = _entry_order("Long", 1.0)
        engine2.sync(BAR_TS)
        engine2._route_event(_fill_event('buy', 1.0, 50_000.0, pine_id="Long"))  # type: ignore[attr-defined]
        b2.position = ExchangePosition(
            symbol=SYMBOL, side="long", size=1.0, entry_price=50_000.0,
            unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="isolated",
        )
        engine2._drive_defensive_close_retries(now_ms=int(time.time() * 1000))  # type: ignore[attr-defined]
        assert b2.close_calls == [], "an attempt of the earlier process may still settle"
        engine2._drive_defensive_close_retries(  # type: ignore[attr-defined]
            now_ms=int(time.time() * 1000) + 3_600_000)
        assert len(b2.close_calls) == 1
        assert b2.close_calls[0].intent.qty == 1.0
        assert b2.close_calls[0].intent.pine_id.endswith("__retry1")
        stored = ctx.get_order('coid-entry')
        assert stored is not None and 'defensive_close_retry' not in (stored.extras or {})


def __test_bracket_reject_defensive_close_that_raised_raw_is_an_unknown_outcome__():
    """A raw exception escaping the defensive close may have landed: it is parked, never resent.

    The marker stays armed and the close waits for the venue's verdict (the
    grace probe), and the plugin's contract violation blocks new entries.
    Before, the raw exception was read as "did not go out" and the close was
    queued to go out again, which could have closed the position twice.
    """
    b = MockBroker()
    b.raise_on_next_exit = _bracket_reject_error()

    async def _broken_close(envelope):
        raise RuntimeError("close path is wedged")

    b.execute_close = _broken_close  # type: ignore[method-assign]
    engine, _pos = _mk_engine(b)

    with pytest.raises(OrderSkippedByPlugin):
        engine._dispatch_new(_bracket_reject_exit_intent())

    assert 'Long' in engine._pending_defensive_close
    assert 'coid-entry' not in engine._defensive_close_retries  # type: ignore[attr-defined]
    assert 'untranslated_write_fault' in engine._entry_block_causes  # type: ignore[attr-defined]
    assert engine.pending_verification


def __test_helper_reject_bracket_of_open_long(b, engine, venue_qty):
    """Open long ``L`` (1 unit), its bracket refused after the fill; the venue holds ``venue_qty``.

    :return: The pending defensive-close marker of ``L``.
    """
    pos = engine._position  # type: ignore[attr-defined]
    _open_long(b, engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=venue_qty, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="isolated",
    )
    reject = BracketAttachAfterFillRejectedError(
        "bracket attach reject", position_deal_id='deal-L', position_coid='coid-L',
        symbol=SYMBOL, position_side='buy', qty=1.0, from_entry='L',
    )
    exit_l = ExitIntent(pine_id='L-X', from_entry='L', symbol=SYMBOL, side='sell',
                        qty=1.0, tp_price=51_000.0, sl_price=49_000.0)
    with pytest.raises(OrderSkippedByPlugin):
        engine._handle_bracket_attach_after_fill_reject(exit_l, reject)  # type: ignore[attr-defined]
    return engine._pending_defensive_close['L']  # type: ignore[attr-defined]


def __test_helper_close_cancelled_event(marker, close_order_id):
    """The venue's ``cancelled`` event of ``marker``'s defensive close order."""
    event = _cancelled_event(close_order_id, pine_id=marker.close_intent_key)
    return replace(event, order=replace(event.order, side='sell',
                                        client_order_id=marker.close_client_order_id))


@pytest.mark.parametrize("venue_qty", [1.0, 0.6])
def __test_a_defensive_close_the_venue_cancelled_goes_out_again_sized_from_the_venue__(
        venue_qty):
    """A defensive close the venue ended unfilled is sent again by the next reconcile.

    The position is open and unprotected with nothing in flight: the marker
    is dropped, new entries are blocked under the entry's cause, and the
    next reconcile sends the close again as the same targeted, reduce-only
    defensive close under an id of its own, sized from the venue position
    read right before (never more than the position's own quantity or what
    the book holds of the entry). Its fill flattens the book, and the block
    ends by itself.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    marker = __test_helper_reject_bracket_of_open_long(b, engine, venue_qty)
    assert len(b.close_calls) == 1
    close_order_id = engine.order_mapping[marker.close_intent_key][0]

    engine._route_event(  # type: ignore[attr-defined]
        __test_helper_close_cancelled_event(marker, close_order_id))
    assert 'L' not in engine._pending_defensive_close
    assert 'defensive_close:L' in engine._entry_block_causes
    assert len(b.close_calls) == 1, "the close went out again before the venue was read"

    engine.reconcile()
    assert len(b.close_calls) == 2
    retry = b.close_calls[1].intent
    assert isinstance(retry, CloseIntent)
    assert retry.synthetic_kind == 'defensive_close'
    assert retry.side == 'sell' and retry.qty == venue_qty
    assert retry.target_position_coid == 'coid-L'
    assert retry.pine_id == '__pyne_defensive_close__coid-L__retry1'
    rearmed = engine._pending_defensive_close['L']
    assert rearmed.close_intent_key == retry.intent_key
    assert engine._defensive_close_retries == {}  # type: ignore[attr-defined]
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK

    if venue_qty == 1.0:
        retry_order_id = engine.order_mapping[retry.intent_key][0]
        engine._route_event(replace(  # type: ignore[attr-defined]
            _fill_event('sell', 1.0, 50_500.0, pine_id=retry.intent_key,
                        leg=LegType.CLOSE, xchg_id=retry_order_id),
            order=replace(_fill_event('sell', 1.0, 50_500.0, pine_id="").order,
                          id=retry_order_id,
                          client_order_id=rearmed.close_client_order_id),
        ))
        assert 'L' not in engine._pending_defensive_close
        assert pos.size == 0.0
        b.position = None
        engine.reconcile()
        assert 'defensive_close:L' not in engine._entry_block_causes
        assert not engine.quarantined


def __test_a_defensive_close_retry_never_sends_against_a_venue_without_the_position__():
    """A retry whose venue holds nothing on the position's side ends with nothing sent."""
    b = MockBroker()
    engine, _pos = _mk_engine(b)
    marker = __test_helper_reject_bracket_of_open_long(b, engine, 1.0)
    close_order_id = engine.order_mapping[marker.close_intent_key][0]
    engine._route_event(  # type: ignore[attr-defined]
        __test_helper_close_cancelled_event(marker, close_order_id))

    b.position = None
    engine.reconcile()

    assert len(b.close_calls) == 1, "a close went out against a flat venue"
    assert engine._defensive_close_retries == {}  # type: ignore[attr-defined]


def __test_a_failed_residual_cleanup_is_retried_by_the_next_reconcile__():
    """Residual orders a defensive close could not cancel are cancelled again.

    The cleanup is queued with an entry block of its own cause; the next
    reconcile cancels the residuals, and with nothing of the entry held the
    block ends by itself.
    """
    b = MockBroker()
    engine, _pos = _mk_engine(b)
    context = BracketAttachRejectContext(
        intent_key='Bracket\0L', position_coid='coid-L', position_side='buy',
        qty=1.0, symbol=SYMBOL, from_entry='L',
    )
    engine._schedule_residual_cleanup_retry(context, "cancel failed")  # type: ignore[attr-defined]
    assert 'coid-L#residuals' in engine._defensive_close_retries  # type: ignore[attr-defined]
    assert 'defensive_close:L' in engine._entry_block_causes

    engine.reconcile()
    assert engine._defensive_close_retries == {}  # type: ignore[attr-defined]
    engine.reconcile()
    assert 'defensive_close:L' not in engine._entry_block_causes
    assert not engine.quarantined


def __test_bracket_reject_defensive_close_stamps_natural_close_on_entry__(
        tmp_path,
):
    """A successful defensive close stamps ``extras['natural_close_at']`` on the parent entry row.

    After a successful defensive close, the parent entry row must
    be stamped with ``extras['natural_close_at']`` so the plugin-side
    reconciler skips missing-pending accounting.

    Without this stamp, the parent ``dealId`` disappears from the
    broker snapshot (we deliberately closed the position) BEFORE the
    close activity record arrives — the plugin's missing-pending
    grace tracker then raises
    :class:`~pynecore.core.broker.exceptions.UnexpectedCancelError` and
    halts the bot for a position we ourselves flattened.

    The row is NOT physically closed (``close_order`` would break
    ``find_by_ref`` lookups when the broker's close activity finally
    arrives) — only the breadcrumb extras field is set.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025",
                symbol=SYMBOL,
                timeframe="60",
                account_id="testbroker-demo",
                label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        # Seed the parent entry row in 'confirmed' state — what
        # ``execute_entry`` would have persisted after Capital's fill
        # confirm, before the bracket attach attempt.
        ctx.upsert_order(
            'coid-entry',
            symbol=SYMBOL, side='buy', qty=1.0, state='confirmed',
            exchange_order_id='deal-L',
            pine_entry_id='Long',
            filled_qty=1.0,
            extras={'kind': 'position'},
        )

        b = MockBroker()
        b.raise_on_next_exit = _bracket_reject_error()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos,
            symbol=SYMBOL,
            run_tag=RUN_TAG,
            mintick=1.0,
            store_ctx=ctx,
        )

        intent = _bracket_reject_exit_intent()
        with pytest.raises(OrderSkippedByPlugin):
            engine._dispatch_new(intent)

        # Defensive close was dispatched (sanity guard).
        assert len(b.close_calls) == 1

        # Parent entry row now carries the natural-close breadcrumb.
        row = ctx.get_order('coid-entry')
        assert row is not None
        assert (row.extras or {}).get('natural_close_at') is not None

        # Row is NOT physically closed — find_by_ref lookups for the
        # eventual close activity must still locate it.
        assert row.closed_ts_ms is None


def __test_bracket_reject_defensive_close_park_does_not_stamp_natural_close__(
        tmp_path,
):
    """A parked (timed-out) defensive close does NOT stamp ``natural_close_at`` on the parent.

    When the defensive close itself parks (timeout), the position
    may still be open — DO NOT stamp ``natural_close_at`` because
    that would mask a legitimately stuck position from the reconciler.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025",
                symbol=SYMBOL,
                timeframe="60",
                account_id="testbroker-demo",
                label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry',
            symbol=SYMBOL, side='buy', qty=1.0, state='confirmed',
            exchange_order_id='deal-L',
            pine_entry_id='Long',
            filled_qty=1.0,
            extras={'kind': 'position'},
        )

        b = MockBroker()
        b.raise_on_next_exit = _bracket_reject_error()

        async def _timeout_close(envelope):
            raise OrderDispositionUnknownError(
                "close timeout", client_order_id='c-coid',
            )

        b.execute_close = _timeout_close  # type: ignore[method-assign]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos,
            symbol=SYMBOL,
            run_tag=RUN_TAG,
            mintick=1.0,
            store_ctx=ctx,
        )

        intent = _bracket_reject_exit_intent()
        with pytest.raises(OrderSkippedByPlugin):
            engine._dispatch_new(intent)

        row = ctx.get_order('coid-entry')
        assert row is not None
        assert (row.extras or {}).get('natural_close_at') is None


def __test_bracket_reject_defensive_close_pending_state_set_before_dispatch__(
        tmp_path,
):
    """``PendingDefensiveClose`` is armed on the parent entry id before the close dispatch.

    The engine arms a :class:`~pynecore.core.broker.models.PendingDefensiveClose` marker on the
    parent entry id BEFORE the synthetic close dispatches.

    This is the load-bearing invariant of the defensive-close pending
    lifecycle: the close FILL may race in synchronously with the
    dispatch return, so the marker has to exist by the time the route
    layer asks "is this FILL ours?". The marker survives in
    ``engine.pending_defensive_close`` and is mirrored to the parent
    entry row's ``extras['defensive_close_pending']``.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025",
                symbol=SYMBOL,
                timeframe="60",
                account_id="testbroker-demo",
                label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry',
            symbol=SYMBOL, side='buy', qty=1.0, state='confirmed',
            exchange_order_id='deal-L',
            pine_entry_id='Long',
            filled_qty=1.0,
            extras={'kind': 'position'},
        )

        b = MockBroker()
        b.raise_on_next_exit = _bracket_reject_error()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos,
            symbol=SYMBOL,
            run_tag=RUN_TAG,
            mintick=1.0,
            store_ctx=ctx,
        )

        pos.entry_orders["Long"] = _entry_order("Long", 1.0, limit=50_000.0)
        pos.exit_orders[("Bracket", "Long")] = _exit_order(
            "Long", -1.0, "Bracket", limit=51_000.0, stop=49_000.0,
        )

        engine.sync(BAR_TS)

        # Marker exists in-memory under the parent entry id.
        marker = engine.pending_defensive_close.get("Long")
        assert marker is not None
        assert marker.entry_id == "Long"
        assert marker.close_intent_key == "__pyne_defensive_close__coid-entry"
        # close_order_ref captured from the successful dispatch (mock returns xchg-N).
        assert marker.close_order_ref == "xchg-2"
        assert marker.reject_context.position_coid == "coid-entry"
        assert marker.reject_context.symbol == SYMBOL

        # Mirrored to the parent entry row's extras for cross-restart replay.
        row = ctx.get_order('coid-entry')
        assert row is not None
        assert 'defensive_close_pending' in row.extras
        persisted = row.extras['defensive_close_pending']
        assert persisted['entry_id'] == 'Long'
        assert persisted['close_intent_key'] == "__pyne_defensive_close__coid-entry"


def __test_bracket_reject_defensive_close_without_broker_order_drops_marker__():
    """A defensive close the one-way fan sends nowhere drops its marker instead of timing out.

    The hedging emulator FIFO-closes legs on the position side. When the
    venue holds nothing there — the exposure the reject named is already
    gone, or the position flipped between the entry fill and the bracket
    attach — the fan dispatches zero legs and ``_order_mapping`` gets an
    EMPTY list: no close order exists on the wire. A
    :class:`~pynecore.core.broker.models.PendingDefensiveClose` armed in that state can only be
    resolved by a FILL that will never arrive, so the grace window would
    halt the run with a manual-intervention error for a position that is
    not there. The marker must be dropped at dispatch time instead.
    """
    b = MockBroker()
    b.position_port = b
    b.raw_legs = [_pleg("9", "buy", 1.0)]

    async def _reject_amend(symbol, leg_id, *, side, tp_price, sl_price,
                            trail_offset, qty, coid):
        # The venue flipped the position between the entry fill and the
        # bracket attach: the long the reject names is gone, a short sits
        # in its place, so the defensive close finds no leg to reduce.
        b.raw_legs = [_pleg("10", "sell", 1.0)]
        raise _bracket_reject_error()

    b.amend_bracket = _reject_amend  # type: ignore[method-assign]
    engine, _pos = _mk_engine(b)

    intent = _bracket_reject_exit_intent()
    with pytest.raises(OrderSkippedByPlugin) as exc:
        engine._dispatch_new(intent)

    assert exc.value.reason == "bracket_reject_defensive_close"
    # The close fanned out to nothing — no leg reduced, no order on the wire.
    assert b.close_leg_calls == []
    assert engine.order_mapping[
        f"__pyne_defensive_close____pyne_orphan__{SYMBOL}__Long"] == []
    # No marker survives to time out into a manual-intervention halt.
    assert engine.pending_defensive_close == {}
    assert not engine.quarantined


def __test_bracket_reject_defensive_close_cleanup_deferred_to_fill__(
        tmp_path,
):
    """Parent intent and Pine order state survive the defensive close; cleanup defers to fill.

    ``_active_intents`` + Pine ``entry_orders`` / ``exit_orders``
    state for the parent stay PUT immediately after the defensive
    close dispatches — cleanup is deferred to the FILL handler so
    :meth:`reconcile` cannot misclassify the flat broker snapshot as
    an external flatten while the close is in flight.

    A future change that re-introduces dispatch-time cleanup would
    silently re-open the same-bar duplicate-entry race the lifecycle
    redesign closed.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025",
                symbol=SYMBOL,
                timeframe="60",
                account_id="testbroker-demo",
                label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry',
            symbol=SYMBOL, side='buy', qty=1.0, state='confirmed',
            exchange_order_id='deal-L',
            pine_entry_id='Long',
            filled_qty=1.0,
            extras={'kind': 'position'},
        )

        b = MockBroker()
        b.raise_on_next_exit = _bracket_reject_error()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos,
            symbol=SYMBOL,
            run_tag=RUN_TAG,
            mintick=1.0,
            store_ctx=ctx,
        )

        pos.entry_orders["Long"] = _entry_order("Long", 1.0, limit=50_000.0)
        pos.exit_orders[("Bracket", "Long")] = _exit_order(
            "Long", -1.0, "Bracket", limit=51_000.0, stop=49_000.0,
        )

        engine.sync(BAR_TS)

        # Defensive close dispatched (sanity guard).
        assert len(b.close_calls) == 1

        # Cleanup deferred — state intact until the close FILL arrives.
        assert "Long" in pos.entry_orders
        assert ("Bracket", "Long") in pos.exit_orders
        assert "Long" in engine.active_intents
        # The sibling exit intent did get dropped (its dispatch raised
        # the reject — the engine surfaces OrderSkippedByPlugin which
        # the diff loop translates into "do not register").
        assert "Bracket\0Long" not in engine.active_intents


def __test_bracket_reject_skips_sibling_exit_for_same_from_entry_in_diff_loop__(
        tmp_path,
):
    """Bracket-reject recovery skips sibling exits for the same ``from_entry`` in the diff loop.

    When :meth:`_diff_and_dispatch` iterates a precomputed ``new_map``
    and the first bracket exit for an entry triggers the
    :class:`BracketAttachAfterFillRejectedError` recovery, sibling exits
    that reference the same ``from_entry`` later in the same loop MUST
    NOT be dispatched.

    Without the guard, ``_cleanup_position_tracking`` removes the sibling
    from ``_active_intents`` mid-loop and the diff loop then treats it as
    brand-new — dispatching another bracket against a position that was
    just defensively closed. The new
    ``_defensively_closed_entries_this_sync`` set short-circuits the
    sibling so only the first (failing) exit reaches the plugin and the
    runner converges next bar.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025",
                symbol=SYMBOL,
                timeframe="60",
                account_id="testbroker-demo",
                label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry',
            symbol=SYMBOL, side='buy', qty=1.0, state='confirmed',
            exchange_order_id='deal-L',
            pine_entry_id='Long',
            filled_qty=1.0,
            extras={'kind': 'position'},
        )

        b = MockBroker()
        # Every execute_exit hits the bracket-reject path (sibling exits
        # would otherwise look like a fresh attach attempt against the
        # just-flattened position and re-trigger the recovery).
        async def _always_bracket_reject(envelope):
            b.exit_calls.append(envelope)
            raise _bracket_reject_error()

        b.execute_exit = _always_bracket_reject  # type: ignore[method-assign]

        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos,
            symbol=SYMBOL,
            run_tag=RUN_TAG,
            mintick=1.0,
            store_ctx=ctx,
        )

        # Two bracket exits for the same Pine entry — Pine allows multiple
        # ``strategy.exit`` calls per entry (e.g. partial TP at different
        # levels). The diff loop iterates them in insertion order.
        pos.entry_orders['Long'] = _entry_order('Long', 1.0, limit=50_000.0)
        pos.exit_orders[('BracketA', 'Long')] = _exit_order(
            'Long', -1.0, 'BracketA', limit=51_000.0, stop=49_000.0,
        )
        pos.exit_orders[('BracketB', 'Long')] = _exit_order(
            'Long', -1.0, 'BracketB', limit=52_000.0, stop=48_000.0,
        )

        engine.sync(BAR_TS)

        # Exactly ONE exit dispatch reached the plugin: the second sibling
        # was short-circuited by the defensive-close-this-sync guard.
        assert len(b.exit_calls) == 1
        # And exactly ONE defensive close was emitted — without the guard
        # the second exit dispatch would re-enter the recovery path and
        # emit a duplicate (or escalate to halt if the plugin path raised
        # a plain ``ExchangeOrderRejectedError`` instead).
        assert len(b.close_calls) == 1
        # The parent entry intent intentionally STAYS in ``_active_intents``
        # until the close FILL — the defensive-close pending lifecycle
        # uses it as the guard that keeps :meth:`reconcile` from flipping
        # state out from under us while the close is in flight.
        assert 'Long' in engine.active_intents
        # Neither sibling bracket made it into ``_active_intents``:
        # ``BracketA`` was raised away by its own dispatch, ``BracketB``
        # was short-circuited by the defensively-closed-this-sync guard.
        assert 'BracketA\0Long' not in engine.active_intents
        assert 'BracketB\0Long' not in engine.active_intents
        # No halt — defensive recovery completed and absorbed both siblings.
        assert not engine.quarantined


def __test_bracket_reject_marker_survives_apply_async_events_to_sync__(tmp_path):
    """The defensively-closed-entries guard survives the apply_async_events -> script -> sync cycle.

    The ``_defensively_closed_entries_this_sync`` guard must remain
    valid across the apply_async_events -> script -> sync cycle.

    Scenario: a tick-deferred bracket exit waits for the parent entry
    fill. Between bars an async entry-fill event arrives. The runner
    calls :meth:`apply_async_events` BEFORE running the user script;
    that drain resolves the deferred exit, dispatches it, and the
    plugin raises :class:`BracketAttachAfterFillRejectedError` —
    populating ``_defensively_closed_entries_this_sync`` with the
    parent ``from_entry``. The user script then unconditionally
    re-emits ``strategy.exit('TP', from_entry='Long')``, re-populating
    ``position.exit_orders``. Finally :meth:`sync` runs and must
    short-circuit the recreated exit so it is NOT dispatched against
    the just defensively-closed position.

    Without the fix the marker is cleared at the top of :meth:`sync`,
    the diff loop treats the re-emitted exit as brand-new, and
    ``execute_exit`` is called against a flattened position (live
    behaviour: ``no confirmed entry row`` / duplicate defensive close).
    """
    b = MockBroker()
    # First exit dispatch (from the apply_async_events drain) hits the
    # bracket-reject path. Any subsequent execute_exit must NOT be
    # called — the guard must short-circuit it.
    async def _reject_first_exit_only(envelope):
        b.exit_calls.append(envelope)
        if len(b.exit_calls) == 1:
            raise _bracket_reject_error()

    b.execute_exit = _reject_first_exit_only  # type: ignore[method-assign]

    engine, pos = _mk_engine(b, mintick=1.0)
    # Deferred bracket exit pending parent fill.
    pos.exit_orders[('TP', 'Long')] = _exit_order(
        'Long', -1.0, 'TP', profit_ticks=100.0, loss_ticks=50.0,
    )
    engine.sync(BAR_TS)
    assert 'TP\0Long' in engine.deferred_exits

    # Async entry fill arrives between bars. Runner drains it via
    # apply_async_events BEFORE running the script. The drain resolves
    # the deferred exit, dispatches it, hits the bracket-reject path,
    # and populates _defensively_closed_entries_this_sync['Long'].
    engine.on_order_event(_fill_event(
        'buy', qty=1.0, price=50_000.0, pine_id='Long', leg=LegType.ENTRY,
    ))
    engine.apply_async_events()
    assert 'Long' in engine._defensively_closed_entries_this_sync
    assert len(b.exit_calls) == 1
    assert len(b.close_calls) == 1

    # Simulate the user script re-emitting strategy.exit() in the same
    # bar (Pine's strategy.exit is unconditional in most scripts), which
    # repopulates position.exit_orders after the cleanup wiped it.
    pos.exit_orders[('TP', 'Long')] = _exit_order(
        'Long', -1.0, 'TP', limit=50_100.0, stop=49_950.0,
    )

    engine.sync(BAR_TS + 1)

    # Guard held across the apply_async_events -> sync boundary: the
    # recreated exit was short-circuited, no second execute_exit, no
    # second defensive close.
    assert len(b.exit_calls) == 1
    assert len(b.close_calls) == 1
    # And cleared at end of sync — fresh bar starts clean.
    assert 'Long' not in engine._defensively_closed_entries_this_sync
    assert not engine.quarantined
