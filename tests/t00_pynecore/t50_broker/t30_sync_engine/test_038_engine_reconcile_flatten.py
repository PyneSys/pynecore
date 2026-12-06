"""
Reconcile: startup adoption, external flatten, fill-recovery hold
"""
import logging
import time
from dataclasses import replace
from types import SimpleNamespace
from decimal import Decimal

import pytest

from pynecore.core.broker.exceptions import ExchangeConnectionError
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import (
    EXTERNAL_FLATTEN_CONFIRM_GRACE_S,
    FILL_RECOVERY_HOLD_S,
    OrderSyncEngine,
)
from pynecore.core.broker.models import (
    BrokerEvent,
    CloseIntent,
    ExchangePosition,
    OrderEvent,
    LegType,
    UnattributedPositionChangeEvent,
)
from pynecore.lib.strategy import Trade
from pynecore.types.na import na_float

from ._harness import (
    SYMBOL,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _open_long_with_bracket,
    _list_resting_stops,
    _age_shrink_observation,
)


def __test_external_flatten_is_detected_despite_an_armed_bracket__():
    """An armed bracket must not blind the engine to an external flatten.

    The external-flatten branch used to return on ANY active intent — but a
    protected position always holds an armed ``ExitIntent``, so the branch
    was dead for every real bot: a venue-closed position whose fill was never
    attributed kept a stale book for the rest of the cycle (measured on the
    Bybit lane: 47 minutes blind, then a mis-sized folded reversal). The wait
    is now BOUNDED: past the grace with the book unmoved, the flatten is
    external — the state clears, the dead slots retire so the next signal
    dispatches, and the close's late attribution cannot phantom-book.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    assert pos.size == 1.0
    assert engine.active_intents, "armed bracket should keep intents live"

    # The venue flattens externally; reads show no position. The first
    # observation only starts the confirmation clock — an in-flight fill of
    # our own would look identical for a few seconds.
    b.position = None
    engine.reconcile()
    assert pos.size == 1.0, "flat observation must not clear immediately"

    # Still flat past the grace, no fill moved the book: external flatten.
    engine._flat_observed_since = (  # type: ignore[attr-defined]
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)
    engine.reconcile()
    assert pos.size == 0.0
    assert "L" not in engine.active_intents
    assert ("L-X", "L") not in pos.exit_orders

    # The venue-side close attributed LATE (reconnect backfill) must be
    # dropped — booking it would walk the empty FIFO into a phantom short.
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 49_500.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id="xchg-9"),
        pine_id=None, from_entry="L",
    ))
    assert pos.size == 0.0
    assert pos.open_trades == []

    # A fresh 'L' entry afterwards re-arms normal routing for the id.
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS + 60_000)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_200.0, pine_id="L", xchg_id="xchg-10"))
    assert pos.size == 1.0


def __test_a_close_fill_recovered_within_the_grace_books_the_exit_not_a_flatten__(caplog):
    """A close fill recovered within the grace books the exit, not a flatten.

    A venue SL fill whose push was lost, recovered by the plugin from the venue's history
    while the flat venue is still under confirmation (measured live: ctrader cycle 297),
    books the bracket's exit: no unexplained flatten, no ERROR, the trade's P&L kept.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # noqa: SLF001
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    assert pos.size == 1.0

    b.position = None
    with caplog.at_level(logging.WARNING):
        engine.reconcile()
        engine._route_event(replace(  # noqa: SLF001
            _fill_event('sell', 1.0, 49_000.0, pine_id="", leg=LegType.CLOSE,
                        xchg_id="deal-900"),
            pine_id=None, from_entry="L",
        ))
        engine._flat_observed_since = (  # noqa: SLF001
            time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)
        engine.reconcile()

    assert pos.size == 0.0
    assert [(t.entry_id, round(t.profit, 6)) for t in pos.closed_trades] == [("L", -1000.0)]
    assert not [rec for rec in caplog.records if rec.levelno >= logging.ERROR]


def _flat_long(b) -> tuple[OrderSyncEngine, BrokerPosition]:
    """A long 1.0 with an SL exit whose venue position is gone."""
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    b.position = None
    return engine, pos


def _age_flat_observation(engine, seconds: float) -> None:
    """Pretend the venue has shown flat for ``seconds``."""
    engine._flat_observed_since = time.monotonic() - seconds  # noqa: SLF001


def _recovered_sl_fill() -> OrderEvent:
    return replace(_fill_event('sell', 1.0, 49_000.0, pine_id="", leg=LegType.CLOSE,
                               xchg_id="deal-906"), pine_id=None, from_entry="L")


def __test_a_pending_fill_recovery_holds_the_flat_verdict_past_the_grace__(caplog):
    """A pending fill recovery holds the flat verdict past the grace.

    Worst-case ordering: the flat venue is observed first and the plugin delivers the
    recovered SL fill only after the fill-report grace. While the plugin reports the
    recovery as pending the verdict is held, and the late fill books the exit: no flatten,
    no ERROR.
    """
    b = MockBroker(recovering_entry_ids={"L"})
    engine, pos = _flat_long(b)
    with caplog.at_level(logging.INFO):
        engine.reconcile()
        _age_flat_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 60.0)
        engine.reconcile()
        assert pos.size == 1.0, "the pending recovery holds the verdict"
        engine.reconcile()
        engine._route_event(_recovered_sl_fill())  # noqa: SLF001
        b.recovering_entry_ids = set()
        engine.reconcile()

    assert pos.size == 0.0
    assert [(t.entry_id, round(t.profit, 6)) for t in pos.closed_trades] == [("L", -1000.0)]
    assert not [rec for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert len([rec for rec in caplog.records if "holding the verdict" in rec.getMessage()]) == 1


def __test_a_fill_recovery_that_outlasts_the_bound_ends_in_the_flatten_error__(caplog):
    """A fill recovery outlasting the hold bound ends in the flatten ERROR.

    A recovery still pending past the hold bound no longer holds the verdict: the
    unexplained flatten is cleared with its ERROR.
    """
    b = MockBroker(recovering_entry_ids={"L"})
    engine, pos = _flat_long(b)
    engine.reconcile()
    _age_flat_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + FILL_RECOVERY_HOLD_S - 1.0)
    engine.reconcile()
    assert pos.size == 1.0

    _age_flat_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + FILL_RECOVERY_HOLD_S + 1.0)
    with caplog.at_level(logging.WARNING):
        engine.reconcile()

    assert pos.size == 0.0
    assert any("no fill explains it" in rec.getMessage() and rec.levelno == logging.ERROR
               for rec in caplog.records)


def __test_a_recovery_of_another_entry_does_not_hold_the_flat_verdict__():
    """A pending fill recovery of another entry does not hold the flat verdict."""
    b = MockBroker(recovering_entry_ids={"S"})
    engine, pos = _flat_long(b)
    engine.reconcile()
    _age_flat_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    engine.reconcile()
    assert pos.size == 0.0


def __test_a_failing_fill_recovery_port_does_not_hold_the_flat_verdict__():
    """A fill-recovery port that raises does not hold the flat verdict."""
    b = MockBroker(recovering_entry_ids={"L"}, fill_recovery_error=RuntimeError("boom"))
    engine, pos = _flat_long(b)
    engine.reconcile()
    _age_flat_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    engine.reconcile()
    assert pos.size == 0.0


def _shrunk_long(b) -> tuple[OrderSyncEngine, BrokerPosition]:
    """A long 1.0 with an SL exit whose venue position holds 0.6."""
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    _list_resting_stops(b, engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.6, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )
    return engine, pos


def __test_a_pending_fill_recovery_holds_the_reduction_verdict__(caplog):
    """A pending fill recovery holds the reduction verdict too.

    The venue position shrank and the plugin still recovers the partial close: the reduction
    is not adopted past the grace; the recovered fill books it, without the
    unexplained-reduction ERROR.
    """
    b = MockBroker(recovering_entry_ids={"L"})
    engine, pos = _shrunk_long(b)
    with caplog.at_level(logging.WARNING):
        engine.reconcile()
        _age_shrink_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 60.0)
        engine.reconcile()
        assert pos.size == 1.0, "the pending recovery holds the verdict"
        engine._route_event(replace(  # noqa: SLF001
            _fill_event('sell', 0.4, 49_500.0, pine_id="", leg=LegType.CLOSE,
                        xchg_id="deal-903"), pine_id=None, from_entry="L"))
        b.recovering_entry_ids = set()
        engine.reconcile()

    assert pos.size == pytest.approx(0.6)
    assert not [rec for rec in caplog.records if rec.levelno >= logging.ERROR]


def __test_a_reduction_recovery_that_outlasts_the_bound_is_adopted__():
    """A reduction whose fill recovery outlasts the hold bound is adopted.

    Within the grace plus the hold bound the book keeps its size; past it the venue's
    reduced size is taken.
    """
    b = MockBroker(recovering_entry_ids={"L"})
    engine, pos = _shrunk_long(b)
    engine.reconcile()
    _age_shrink_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + FILL_RECOVERY_HOLD_S - 1.0)
    engine.reconcile()
    assert pos.size == 1.0
    _age_shrink_observation(engine, 2.0)
    engine.reconcile()
    assert pos.size == pytest.approx(0.6)


def __test_a_trade_recovered_whole_against_a_flat_venue_books_entry_and_exit__(caplog):
    """A whole trade recovered against a flat venue books both entry and exit.

    A working entry filled and its SL closed it while the stream was down; the plugin
    delivers both fills after the venue is already flat. The book takes the trade and ends
    flat: no position left, no ERROR.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_900.0)
    engine.sync(BAR_TS)
    b.position = None
    with caplog.at_level(logging.WARNING):
        engine.reconcile()
        engine._route_event(  # noqa: SLF001
            _fill_event('buy', 1.0, 49_900.0, pine_id="L", xchg_id="deal-905"))
        engine._route_event(_recovered_sl_fill())  # noqa: SLF001
        _age_flat_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
        engine.reconcile()

    assert pos.size == 0.0 and pos.open_trades == []
    assert [(t.entry_id, round(t.profit, 6)) for t in pos.closed_trades] == [("L", -900.0)]
    assert not [rec for rec in caplog.records if rec.levelno >= logging.ERROR]


def __test_a_flat_snapshot_right_after_a_fill_only_starts_the_clock__():
    """A stale flat venue snapshot must not clear a just-booked fill.

    The live Bybit resting-lane incident: the bot's 3-bar cancel raced the
    venue fill and lost — the fill was booked (position -0.01) while the
    cancel had already emptied the intent slots, and the script had not seen
    the position yet so no exit was armed. The very next reconcile read a
    /positions snapshot taken BEFORE the fill (the poll raced the execution
    stream) and, gated on ``_active_intents`` alone, the external-flatten
    branch cleared the fresh book instantly: engine flat, Pine flat, venue
    short — the leg invisible until the cycle-end reconciliation stopped the
    lane. A fill booked within the grace must start the SAME bounded
    confirmation clock; a venue still flat past the grace clears as before.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_000.0, pine_id="S"))
    assert pos.size == -1.0

    # The raced cancel emptied the slots; the venue read predates the fill.
    engine._active_intents.clear()  # type: ignore[attr-defined]
    b.position = None
    engine.reconcile()
    assert pos.size == -1.0, \
        "a flat snapshot within the fill grace must not clear the book"

    # Bounded: the venue is STILL flat past the grace and the fill is no
    # longer recent — the flatten really was external, the state clears.
    aged = time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0
    engine._flat_observed_since = aged  # type: ignore[attr-defined]
    engine._last_position_fill_monotonic = aged  # type: ignore[attr-defined]
    engine.reconcile()
    assert pos.size == 0.0


def __test_a_flat_snapshot_with_nothing_tracked_in_flight_only_starts_the_clock__():
    """Our own close whose tracking is already retired must not read as external.

    The cTrader resting-lane incident (cycles 210, 238, 245): a
    partial-bracket trigger close is dispatched and retires its own tracking
    at once — the synthetic mapping goes, and with no legs left the ExitIntent
    too. The same sync's periodic reconcile drained an empty queue, read the
    venue already flat, and with no intent, no recent fill and no reversal to
    gate on, cleared the book on the first observation. The close's own fill,
    booked on the next drain, then walked the empty FIFO into a phantom
    opposite position. A flat snapshot must only start the confirmation
    clock; the fill arriving within the grace settles the book flat.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 0.01)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 0.01, 84_000.0, pine_id="L"))
    assert pos.size == 0.01

    # The entry fill is long past; the trigger close retired every tracking
    # entry the gate could see before its own fill reached the queue.
    engine._last_position_fill_monotonic = (  # type: ignore[attr-defined]
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)
    engine._active_intents.clear()  # type: ignore[attr-defined]
    b.position = None
    engine.reconcile()
    assert pos.size == 0.01, "a flat snapshot must not clear the book at once"

    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 0.01, 84_796.52, pine_id="", leg=LegType.CLOSE,
                    xchg_id="xchg-close", fill_id="close-1"),
        pine_id=None, from_entry="__pyne_partial_trigger__L-X2\0L\0tp_partial",
    ))
    assert pos.size == 0.0
    assert pos.open_trades == []
    engine.reconcile()
    assert pos.size == 0.0
    assert engine._flat_observed_since == 0.0  # type: ignore[attr-defined]


def __test_a_fill_restarts_the_external_flatten_clock__():
    """A position booked inside an old confirmation window gets its own window.

    The clock confirms that the venue stayed flat while the book did not
    move. A full close followed by a fresh opposite entry between two
    reconcile passes moves the book twice; a stale flat snapshot right after
    the new entry must only start a new clock, not inherit the old window's
    age and clear the fresh position together with its tracking.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    assert pos.size == 1.0

    # A flat snapshot starts the clock; the window is nearly over.
    b.position = None
    engine.reconcile()
    assert pos.size == 1.0
    engine._flat_observed_since = (  # type: ignore[attr-defined]
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)

    # Our close and a new short entry both book before the next reconcile.
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_100.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id="xchg-close", fill_id="close-1"),
        pine_id=None, from_entry="L",
    ))
    assert pos.size == 0.0
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_100.0, pine_id="S", xchg_id="xchg-short",
                    fill_id="short-1"))
    assert pos.size == -1.0
    assert engine._flat_observed_since == 0.0  # type: ignore[attr-defined]

    # The venue read predates the short entry: only a fresh clock starts.
    engine.reconcile()
    assert pos.size == -1.0, "a fill must restart the flatten confirmation"
    assert len(pos.open_trades) == 1

    # Still flat past the new window with the book unmoved: external.
    aged = time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0
    engine._flat_observed_since = aged  # type: ignore[attr-defined]
    engine._last_position_fill_monotonic = aged  # type: ignore[attr-defined]
    engine.reconcile()
    assert pos.size == 0.0


def __test_reconcile_adopts_exchange_position_size__():
    """``reconcile`` adopts the exchange position's size, price, and PnL over the local view."""
    b = MockBroker()
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=2.0, entry_price=50_000.0,
        unrealized_pnl=12.5, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)
    pos.size = 1.0  # local tracking disagrees

    engine.reconcile()

    assert pos.size == 2.0
    assert pos.avg_price == 50_000.0
    assert pos.openprofit == 12.5
    assert engine.exchange_position is b.position


def __test_startup_adoption_seeds_open_trades_so_close_nets_flat__():
    """A non-zero startup adoption seeds ``open_trades`` so a later exit fill nets to flat.

    Regression: adoption used to restore only ``size``/``avg_price`` and leave
    ``open_trades`` empty. When the reconstructed bracket's reduce-only CLOSE
    leg then filled, ``record_fill`` walked an empty FIFO and minted a phantom
    opposite-side position instead of going flat.
    """
    b = MockBroker()
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1000.0, entry_price=1.15200,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)

    engine.reconcile()  # startup adoption

    assert pos.size == 1000.0
    assert pos.sign == 1.0
    assert len(pos.open_trades) == 1
    assert pos.open_trades[0].size == 1000.0
    assert pos.open_trades[0].entry_id == "__adopted_startup__"

    # The bracket's TP/SL fires: a reduce-only CLOSE sell of the full size.
    pos.record_fill(
        _fill_event("sell", 1000.0, 1.15263, pine_id="Bracket", leg=LegType.CLOSE)
    )

    assert pos.size == 0.0  # flat — NOT a phantom -1000 short
    assert pos.sign == 0.0
    assert pos.open_trades == []


def __test_startup_adoption_decodes_short_side_to_negative_size__():
    """``ExchangePosition.size`` is an unsigned magnitude — a short must adopt as a negative size.

    Regression: the plain adoption branch used ``exch_pos.size`` raw, so a
    short (``side="short"``, ``size=1000``) was adopted as a +1000 long.
    """
    b = MockBroker()
    b.position = ExchangePosition(
        symbol=SYMBOL, side="short", size=1000.0, entry_price=1.15200,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)

    engine.reconcile()

    assert pos.size == -1000.0  # short, not +1000
    assert pos.sign == -1.0
    assert len(pos.open_trades) == 1
    assert pos.open_trades[0].size == -1000.0

    # Closing a short is a BUY; nets cleanly to flat.
    pos.record_fill(
        _fill_event("buy", 1000.0, 1.15100, pine_id="Bracket", leg=LegType.CLOSE)
    )

    assert pos.size == 0.0
    assert pos.open_trades == []


def __test_startup_adoption_without_a_journal_warns__(caplog):
    """A venue position no durable journal accounts for is adopted with a WARNING.

    Only a run's own journal can show the position is its own; without one the
    adopted exposure is unattributed, unlike a warm restart resuming its own.
    """
    b = MockBroker()
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1000.0, entry_price=1.15200,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)

    with caplog.at_level(logging.INFO):
        engine.reconcile()

    assert pos.size == 1000.0
    assert any("position size mismatch" in r.getMessage()
               for r in caplog.records if r.levelno == logging.WARNING)
    assert not any("resuming this run's open position" in r.getMessage()
                   for r in caplog.records)


def __test_reconcile_clears_position_when_exchange_flat__():
    """User manually closes via web UI: ``get_position`` returns ``None``.

    The exchange is the source of truth — when it shows no position, the
    engine must drop ``position.size`` to 0 even if the local view still
    thinks there is an open position. Without this, a phantom adoption
    (or a real position closed externally during operation) leaves Pine
    forever convinced the bot is in a trade and blocks new entries. The
    open trades are wiped too: otherwise a re-entry on the next bar would
    mix new fills with stale trade rows and corrupt P&L bookkeeping.
    """
    b = MockBroker()
    b.position = None  # exchange flat — no row at all
    engine, pos = _mk_engine(b)
    pos.size = 100.0  # adopted earlier; user closed manually since
    pos.sign = 1.0
    pos.avg_price = 1.17
    pos.open_trades.append(Trade(
        size=100.0, entry_id="L", entry_bar_index=0, entry_time=0,
        entry_price=1.17, commission=0.0, entry_comment=None,
        entry_equity=1_000_000.0,
    ))
    pos.openprofit = 5.0
    pos.open_commission = 0.5

    engine.reconcile()

    assert pos.size == 0.0
    assert pos.sign == 0.0
    assert pos.avg_price is na_float
    assert pos.open_trades == []
    assert pos.openprofit == 0.0
    assert pos.open_commission == 0.0


def __test_reconcile_spot_dust_clears_without_external_close_warning__(caplog):
    """A venue-hidden sub-grid spot residual is not a manual external close."""

    b = MockBroker()
    b.position = None
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b)
    events: list[BrokerEvent] = []
    engine._broker_event_sink = events.append  # type: ignore[attr-defined]
    engine._sync_count = 1
    pos.size = 0.000007
    pos.sign = 1.0
    pos.avg_price = 1924.07

    engine.reconcile()
    assert pos.size == 0.000007, "flat observation must not clear immediately"
    engine._flat_observed_since = (  # type: ignore[attr-defined]
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine.reconcile()

    assert pos.size == 0.0
    assert not any(
        "no fill explains it" in rec.getMessage()
        for rec in caplog.records
    )
    assert events == []


def __test_reconcile_spot_position_above_dust_threshold_warns_external_close__(caplog):
    """A tradable spot position disappearing at the venue is reported loudly.

    Nothing tells a manual close from a liquidation or an unreported fill, so
    the book adopts the flat venue with an ERROR and an
    UnattributedPositionChangeEvent instead of a quarantine.
    """

    b = MockBroker()
    b.position = None
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b)
    events: list[BrokerEvent] = []
    engine._broker_event_sink = events.append  # type: ignore[attr-defined]
    engine._sync_count = 1
    pos.size = 0.00002
    pos.sign = 1.0
    pos.avg_price = 1924.07

    engine.reconcile()
    assert pos.size == 0.00002, "flat observation must not clear immediately"
    engine._flat_observed_since = (  # type: ignore[attr-defined]
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine.reconcile()

    assert pos.size == 0.0
    assert any(
        rec.levelno == logging.ERROR and "no fill explains it" in rec.getMessage()
        for rec in caplog.records
    )
    assert events == [UnattributedPositionChangeEvent(
        symbol=SYMBOL, change='flatten', book_size=0.00002, venue_size=0.0)]
    assert not engine.quarantined


def __test_reconcile_no_change_when_sizes_match__():
    """No mutation when exchange and internal already agree."""
    b = MockBroker()
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=100.0, entry_price=1.17,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)
    pos.size = 100.0
    pos.sign = 1.0
    pos.avg_price = 1.17

    engine.reconcile()

    assert pos.size == 100.0
    assert pos.avg_price == 1.17


def __test_periodic_reconcile_clears_state_on_external_flatten__():
    """Mid-operation reconcile after the user flattens via web UI.

    Pre-condition: bot has dispatched + filled an entry, internal mirrors
    the exchange. Then the user closes manually (exchange returns ``None``)
    and the next sync's reconcile must wipe internal state so Pine sees
    ``position_size == 0`` and can re-enter on a future bar.
    """
    b = MockBroker()
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=100.0, entry_price=1.17,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)
    pos.size = 100.0
    pos.sign = 1.0
    pos.avg_price = 1.17
    pos.open_trades.append(Trade(
        size=100.0, entry_id="L", entry_bar_index=0, entry_time=0,
        entry_price=1.17, commission=0.0, entry_comment=None,
        entry_equity=1_000_000.0,
    ))

    engine.reconcile()  # startup — agreement, no change
    assert pos.size == 100.0

    # User flattens externally; next periodic reconcile sees /positions empty.
    b.position = None
    engine._sync_count = 1  # simulate post-startup periodic call

    engine.reconcile()
    assert pos.size == 100.0, "flat observation must not clear immediately"

    # Still flat past the grace with the book unmoved: external flatten.
    engine._flat_observed_since = (  # type: ignore[attr-defined]
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)
    engine.reconcile()

    assert pos.size == 0.0
    assert pos.open_trades == []


def __test_periodic_reconcile_does_not_adopt_size_increase__():
    """Periodic reconcile MUST NOT adopt a size increase not yet seen via ``record_fill``.

    Mid-operation reconcile MUST NOT adopt a size increase the engine
    has not yet seen via ``record_fill``.

    Race scenario: a market entry the engine just dispatched fills
    *between* the activity poll and the engine's own /positions read, so
    /positions briefly shows a position the matching ``OrderEvent`` has
    not yet drained into ``BrokerPosition``. Adopting that here would
    double-count the size when the event eventually arrives.
    """
    b = MockBroker()
    # Exchange "ahead" of internal — fill in flight.
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=100.0, entry_price=1.17,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)
    pos.size = 0.0  # event has not yet drained
    engine._sync_count = 1  # post-startup

    engine.reconcile()

    assert pos.size == 0.0  # untouched — record_fill will own this update


def __test_sync_skips_periodic_reconcile_connection_error__():
    """Periodic read-side reconcile retries later instead of stopping live sync."""

    b = MockBroker()
    b.raise_on_next_get_position = ExchangeConnectionError("dns failed")
    engine, pos = _mk_engine(b)
    engine._reconcile_every = 1
    pos.size = 100.0
    pos.sign = 1.0
    pos.avg_price = 1.17
    pos.open_trades.append(Trade(
        size=100.0, entry_id="L", entry_bar_index=0, entry_time=0,
        entry_price=1.17, commission=0.0, entry_comment=None,
        entry_equity=1_000_000.0,
    ))

    engine.sync(BAR_TS)

    assert pos.size == 100.0
    assert pos.open_trades

    b.position = None
    engine.sync(BAR_TS + 60_000)

    assert pos.size == 100.0
    assert engine._flat_observed_since > 0.0  # type: ignore[attr-defined]
    engine._flat_observed_since = (  # type: ignore[attr-defined]
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)
    engine.sync(BAR_TS + 120_000)
    assert pos.size == 0.0
    assert pos.open_trades == []


def __test_periodic_reconcile_skips_clear_while_close_in_flight__():
    """Periodic reconcile must not clear the position while a bot-dispatched close is in flight.

    Reconcile must not clear the position while a bot-dispatched close
    is in flight.

    Race scenario: bar N dispatches ``execute_close``; the broker flattens
    /positions seconds before the matching ``OrderEvent`` reaches the
    queue. If reconcile zeros the position now, the closing fill (when it
    finally drains) would arrive with ``size == 0`` and enter
    :meth:`BrokerPosition.record_fill`'s "Opening" branch — counted as a
    fresh entry in the opposite direction.
    """
    b = MockBroker()
    b.position = None  # exchange has flattened — close hit
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.sign = 1.0
    pos.avg_price = 50_000.0
    pos.open_trades.append(Trade(
        size=1.0, entry_id="L", entry_bar_index=0, entry_time=0,
        entry_price=50_000.0, commission=0.0, entry_comment=None,
        entry_equity=1_000_000.0,
    ))
    engine._sync_count = 1
    # Simulate a CloseIntent we dispatched but whose fill event has not
    # yet drained.
    engine._active_intents["L"] = CloseIntent(
        pine_id="L", symbol=SYMBOL, side="sell", qty=1.0,
    )

    engine.reconcile()

    assert pos.size == 1.0  # left alone for record_fill to own
    assert len(pos.open_trades) == 1


def __test_reconcile_does_not_warn_on_tracked_orders_missing_from_exchange__(caplog):
    """Regression: ``reconcile()`` must not diff ``_order_mapping`` against ``get_open_orders``.

    On brokers like Capital.com a Pine entry becomes an exchange-side
    *position* (not a working order) and the bracket lives as
    ``profitLevel`` / ``stopLevel`` *attributes* on that position — neither
    is visible to ``get_open_orders``, which only enumerates the
    working-orders namespace. Diffing tracked IDs against that namespace
    produced a permanent false-positive ``tracked orders missing from
    exchange`` warning every bar.

    Detection of bot-owned-order disappearance is now plugin-owned (signal
    via ``watch_orders`` ``cancelled`` event or ``UnexpectedCancelError``);
    the engine reconcile only checks position size mismatch.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS)
    # Engine tracks both intents — the IDs were assigned by the mock broker
    # at dispatch time.
    assert engine.order_mapping  # sanity: tracking IS populated

    # Simulate the post-fill steady state: the bracket lives on a position
    # that ``get_open_orders`` cannot see (Capital.com semantics).
    b.open_orders = []
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1.0, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    pos.size = 1.0
    pos.sign = 1.0
    pos.avg_price = 50_000.0
    engine._sync_count = 1  # post-startup periodic call

    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine.reconcile()

    assert not any(
        "tracked orders missing from exchange" in rec.getMessage()
        for rec in caplog.records
    ), "engine must not diff _order_mapping against get_open_orders"
