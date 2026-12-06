"""
External reductions and late exit-fill settlement
"""
import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pynecore import lib
from pynecore.core.broker.sync_engine import EXTERNAL_FLATTEN_CONFIRM_GRACE_S, OrderSyncEngine
from pynecore.core.broker.models import INTENT_KEY_SEP, ExchangePosition, OrderEvent, LegType
from pynecore.core.broker.software_partial_bracket_engine import PartialBracketLeg
from pynecore.core.broker.store_helpers import (
    LEG_KIND_TP_PARTIAL as _LEG_KIND_TP_PARTIAL,
    LEG_STATE_TRIGGERING as _LEG_STATE_TRIGGERING,
)
from pynecore.lib.strategy import Order, _order_type_close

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


def __test_external_partial_reduction_is_adopted_after_the_confirmation_window__():
    """A venue position below the book is booked as a reduction once it is proven external.

    First observation only starts the window; past the grace with no fill and
    nothing in flight the book shrinks through the FIFO, the surviving parent
    keeps its exit, and the next diff amends the bracket to the new size.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    key = f"L-X{INTENT_KEY_SEP}L"
    _list_resting_stops(b, engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.6, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )

    engine.reconcile()
    assert pos.size == 1.0  # observed, not yet adopted
    engine.reconcile()
    assert pos.size == 1.0  # still inside the window

    _age_shrink_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    n_cancels = len(b.cancel_calls)
    engine.reconcile()
    assert pos.size == pytest.approx(0.6)
    assert [(t.entry_id, round(t.size, 12)) for t in pos.open_trades] == [("L", 0.6)]
    assert pos.closed_trades[-1].size == pytest.approx(0.4)
    assert key in engine.active_intents and "L" in engine.active_intents
    assert len(b.cancel_calls) == n_cancels

    # Pine rebuilds the exit from the shrunk parent: the bracket is amended.
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 0.6, "L-X", stop=49_000.0)
    engine.sync(BAR_TS + 60_000)
    assert b.modify_exit_calls[-1][1].intent.qty == pytest.approx(0.6)
    assert engine.active_intents[key].qty == pytest.approx(0.6)


def __test_external_reduction_waits_the_plugin_declared_fill_report_grace__():
    """A plugin's ``fill_report_grace_s`` replaces the engine default window."""
    b = MockBroker()
    b.fill_report_grace_s = 5.0
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    _list_resting_stops(b, engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.6, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )
    engine.reconcile()
    _age_shrink_observation(engine, 4.0)
    engine.reconcile()
    assert pos.size == 1.0  # still inside the declared 5 s
    _age_shrink_observation(engine, 2.0)
    engine.reconcile()
    assert pos.size == pytest.approx(0.6)


def __test_external_reduction_consuming_a_pyramid_parent_retires_it__():
    """An unbound external reduction spending a whole parent cancels its exit and tracking.

    The reduction is bound to no entry, so it settles the bindings oldest
    first, like the trade rows: L1's binding is spent, L2 keeps its own.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    for i, pine_id in enumerate(("L1", "L2")):
        pos.entry_orders[pine_id] = _entry_order(pine_id, 1.0)
        pos.exit_orders[(f"{pine_id}-X", pine_id)] = _exit_order(
            pine_id, 1.0, f"{pine_id}-X", stop=49_000.0)
        engine.sync(BAR_TS + i * 60_000)
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('buy', 1.0, 50_000.0 + i, pine_id=pine_id, xchg_id=f"xchg-{pine_id}"))
    assert pos.size == 2.0
    _list_resting_stops(b, engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1.0, entry_price=50_000.5,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )
    engine.reconcile()
    _age_shrink_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    n_cancels = len(b.cancel_calls)
    engine.reconcile()

    assert pos.size == pytest.approx(1.0)
    assert [t.entry_id for t in pos.open_trades] == ["L2"]
    cancelled = [(c.intent.pine_id, c.intent.from_entry) for c in b.cancel_calls[n_cancels:]]
    assert cancelled == [("L1-X", "L1")]
    assert "L1" not in engine.active_intents
    assert f"L1-X{INTENT_KEY_SEP}L1" not in engine.active_intents
    assert ("L1-X", "L1") not in pos.exit_orders
    assert f"L2-X{INTENT_KEY_SEP}L2" in engine.active_intents


def __test_external_reduction_is_not_adopted_while_our_own_close_is_in_flight__(caplog):
    """A dispatched close explains the smaller venue size: no adoption, the fill will.

    Nor a warning: live (ctrader cycle 360, 2026-11-07) a three-leg reversal
    close was netted on the venue while its fills were still streaming in,
    and every reversal logged "confirming the external reduction".
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    pos.exit_orders[("Close position order", None)] = Order(
        None, -0.4, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1 and engine.order_mapping[""]
    _list_resting_stops(b, engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.6, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )
    with caplog.at_level(logging.WARNING):
        engine.reconcile()
        _age_shrink_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
        engine.reconcile()
    assert pos.size == 1.0
    assert not [r for r in caplog.records if "external reduction" in r.getMessage()]

    # The close fill lands and the book agrees with the venue; the observation is dropped.
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 0.4, 50_100.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id=engine.order_mapping[""][0], fill_id="c-1"))
    assert pos.size == pytest.approx(0.6)
    engine.reconcile()
    assert engine._shrink_observed is None  # type: ignore[attr-defined]


def __test_a_fill_pushed_during_the_position_read_is_not_an_external_reduction__(caplog):
    """Our own fill queued between the reconcile drain and the read explains the venue.

    Live (bybit-inverse cycle 337, 2026-11-08): an engine-trigger partial TP
    close filled while the periodic reconcile was reading the position. The
    reconcile drains the queue before the read, so the fill was on the venue
    and in the queue but not yet in the book, and the shrink was announced as
    an external reduction. The next drain books it and the views agree.
    """
    class _FillDuringReadBroker(MockBroker):
        engine: OrderSyncEngine | None = None
        pending: OrderEvent | None = None

        async def get_position(self, symbol):
            if self.engine is not None and self.pending is not None:
                self.engine.on_order_event(self.pending)
                self.pending = None
            return await MockBroker.get_position(self, symbol)

    b = _FillDuringReadBroker()
    engine, pos = _mk_engine(b)
    b.engine = engine
    _open_long_with_bracket(b, engine, pos)
    _list_resting_stops(b, engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.6, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )
    b.pending = _fill_event('sell', 0.4, 50_100.0, pine_id="", leg=LegType.CLOSE,
                            xchg_id="xchg-partial-close", fill_id="pc-1")

    with caplog.at_level(logging.WARNING):
        engine.reconcile()
    assert not [r for r in caplog.records if "external reduction" in r.getMessage()]

    engine.reconcile()
    assert pos.size == pytest.approx(0.6)
    assert engine._shrink_observed is None


def __test_a_dispatched_trigger_close_ahead_of_its_fill_is_no_external_reduction__(caplog):
    """The venue shows our engine-trigger partial close before its fill event arrives.

    Live (capitalcom cycle 439, 2026-11-18, twice): the partial TP close went out,
    the reconcile of the same sync read the venue already reduced, and announced an
    external reduction a moment before the close's own fill was booked. The trigger
    close's mapping is retired at dispatch, so only its dispatch time tells that it
    is our work in flight; once a fill is booked after it, or the fill-report grace
    is over, it no longer is.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    _list_resting_stops(b, engine, pos)
    leg = PartialBracketLeg(
        coid="leg-tp", symbol=SYMBOL, pine_id="L-X1", from_entry="L",
        leg_kind=_LEG_KIND_TP_PARTIAL, leg_state=_LEG_STATE_TRIGGERING, side='sell',
        qty=0.4, intent_key=f"L-X1{INTENT_KEY_SEP}L", parent_pine_entry_id="L",
        parent_entry_dispatch_ref="ref-L", intent_partial_qty=0.4,
        trigger_level=50_200.0, oca_group=None, oca_type=None,
    )
    engine._partial_bracket_engine.register_legs([leg])  # type: ignore[attr-defined]
    engine._dispatch_partial_bracket_close(leg)  # type: ignore[attr-defined]
    assert len(b.close_calls) == 1
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.6, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )

    def notices() -> int:
        return len([r for r in caplog.records
                    if r.levelno == logging.WARNING
                    and "confirming the external reduction" in r.getMessage()])

    with caplog.at_level(logging.WARNING):
        engine.reconcile()
        assert notices() == 0
        # No fill of it within the grace: the shrink is no longer explained by it.
        engine._trigger_close_dispatched_monotonic -= (  # type: ignore[attr-defined]
            EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
        engine._last_position_fill_monotonic -= (  # type: ignore[attr-defined]
            EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
        engine.reconcile()
    assert notices() == 1


def __test_a_shrink_our_unlisted_protective_leg_may_hold_waits_for_the_grace__(caplog):
    """A venue-fired leg of ours may be the shrink until its fill report is overdue.

    Live (capitalcom cycle 442, 2026-11-19, twice): a pyramid leg's
    position-attached stop and take-profit fired, the position view showed
    the reduction first, and the reconcile announced "confirming the external
    reduction" right before the fill event arrived. A leg the open orders do
    not show resting (a position-attached bracket never does) may hold such
    an unreported fill, so the notice waits for the fill-report grace.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    b.open_orders = []
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.6, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )

    def notices() -> int:
        return len([r for r in caplog.records
                    if r.levelno == logging.WARNING
                    and "confirming the external reduction" in r.getMessage()])

    with caplog.at_level(logging.WARNING):
        engine.reconcile()
        engine.reconcile()
        assert notices() == 0 and pos.size == 1.0
        # Its fill report is overdue: the shrink is now news.
        _age_shrink_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
        engine.reconcile()
    assert notices() == 1


def __test_a_shrink_left_after_our_close_settles_is_reported_once__(caplog):
    """The shrink notice waits for our own work, then appears once, before the adoption."""

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    pos.exit_orders[("Close position order", None)] = Order(
        None, -0.4, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 60_000)
    _list_resting_stops(b, engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=0.6, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )

    def notices() -> int:
        return len([r for r in caplog.records
                    if r.levelno == logging.WARNING
                    and "confirming the external reduction" in r.getMessage()])

    with caplog.at_level(logging.WARNING):
        engine.reconcile()
        assert notices() == 0
        # Our close is gone from the engine without a fill that explains the venue.
        engine.active_intents.pop("", None)
        engine.order_mapping.pop("", None)
        engine.reconcile()
        engine.reconcile()
        assert notices() == 1 and pos.size == 1.0
        _age_shrink_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
        engine.reconcile()
    assert pos.size == pytest.approx(0.6)
    assert notices() == 1


def _age_unbooked_exit_observation(engine, seconds: float) -> None:
    """Pretend the venue has reported the same size for ``seconds`` with no fill since."""
    observed = engine._unbooked_exit_observed  # type: ignore[attr-defined]
    assert observed is not None
    engine._unbooked_exit_observed = (observed[0], observed[1] - seconds)  # type: ignore[attr-defined]
    engine._last_position_fill_monotonic -= seconds  # type: ignore[attr-defined]


def _book_long_then_late_stop_loss(engine, pos) -> None:
    """Book a long ``L``, flatten it, then route ``L``'s stop-loss fill late.

    The stop-loss leg is reduce-only on the venue, so the late fill does not
    reduce the flat book: it is held instead of opening a short.
    """
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L", xchg_id="xchg-L", fill_id="f-L"))
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 49_500.0, pine_id="S", xchg_id="xchg-S", fill_id="f-S"))
    assert pos.size == 0.0
    sl = _fill_event('sell', 1.0, 49_000.0, pine_id="L-X", leg=LegType.STOP_LOSS,
                     xchg_id="xchg-SL", fill_id="f-SL")
    engine._route_event(replace(sl, from_entry="L"))  # type: ignore[attr-defined]
    assert pos.size == 0.0 and pos.open_trades == []


def __test_late_exit_fill_matching_the_book_is_dropped__():
    """The venue holds the book: the late exit fill was already accounted for."""

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_then_late_stop_loss(engine, pos)
    b.position = None

    engine.reconcile()  # inside the no-fill grace: still held, nothing observed
    assert engine._unbooked_exit_ids == ["L"]  # type: ignore[attr-defined]
    assert engine._unbooked_exit_observed is None  # type: ignore[attr-defined]
    engine._last_position_fill_monotonic -= EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0  # type: ignore[attr-defined]
    engine.reconcile()
    _age_unbooked_exit_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    engine.reconcile()

    assert engine._unbooked_exit_ids == []  # type: ignore[attr-defined]
    assert pos.size == 0.0 and pos.open_trades == []


def __test_late_exit_fill_booked_out_of_order_takes_the_venue_size__():
    """The venue holds the book plus the late exit fill: an earlier fill was misordered.

    Within the confirmation window nothing changes; past it the book takes the
    venue's short, so the script no longer trades on a flat view.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_then_late_stop_loss(engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="short", size=1.0, entry_price=49_500.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )

    engine.reconcile()  # inside the no-fill grace: nothing observed yet
    assert pos.size == 0.0
    engine._last_position_fill_monotonic -= EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0  # type: ignore[attr-defined]
    engine.reconcile()  # first observation
    assert pos.size == 0.0
    _age_unbooked_exit_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    engine.reconcile()

    assert pos.size == -1.0 and pos.sign == -1.0
    assert pos.avg_price == 49_500.0
    assert [round(t.size, 12) for t in pos.open_trades] == [-1.0]
    assert engine._unbooked_exit_ids == []  # type: ignore[attr-defined]


def __test_late_exit_fill_settles_within_the_plugin_declared_grace__():
    """A short declared fill report grace settles the held fill in seconds."""
    b = MockBroker()
    b.fill_report_grace_s = 3.0
    engine, pos = _mk_engine(b)
    _book_long_then_late_stop_loss(engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="short", size=1.0, entry_price=49_500.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )
    engine._last_position_fill_monotonic -= 3.5  # type: ignore[attr-defined]
    engine.reconcile()
    _age_unbooked_exit_observation(engine, 3.5)
    engine.reconcile()
    assert pos.size == -1.0


@pytest.mark.parametrize('venue_size, shared', [
    pytest.param(3.0, False, id='size_neither_book_nor_book_plus_fill'),
    pytest.param(1.0, True, id='another_run_shares_the_symbol'),
])
def __test_late_exit_fill_the_venue_cannot_attribute_is_dropped__(venue_size, shared):
    """A late exit fill the venue size cannot attribute to this run changes nothing.

    That is a venue size that is neither the book nor the book plus the fill,
    or any size while another run shares the symbol: that run's exposure can
    make up the venue net, so it is not adopted.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_then_late_stop_loss(engine, pos)
    if shared:
        engine._venue_shared_with_other_runs = lambda: True  # type: ignore[method-assign]
    b.position = ExchangePosition(
        symbol=SYMBOL, side="short", size=venue_size, entry_price=49_500.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )
    engine._last_position_fill_monotonic -= EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0  # type: ignore[attr-defined]
    engine.reconcile()
    _age_unbooked_exit_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    engine.reconcile()

    assert pos.size == 0.0 and pos.open_trades == []
    assert engine._unbooked_exit_ids == []  # type: ignore[attr-defined]


def __test_late_exit_fill_waits_while_a_venue_size_change_restarts_the_window__():
    """A venue size that moves during the window restarts the confirmation."""

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_then_late_stop_loss(engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="short", size=2.0, entry_price=49_500.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )
    engine._last_position_fill_monotonic -= EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0  # type: ignore[attr-defined]
    engine.reconcile()
    _age_unbooked_exit_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    b.position = replace(b.position, size=1.0)
    engine.reconcile()  # new size: the window starts over
    assert pos.size == 0.0
    assert engine._unbooked_exit_ids == ["L"]  # type: ignore[attr-defined]
    _age_unbooked_exit_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    engine.reconcile()
    assert pos.size == -1.0


def __test_new_entry_waits_while_an_exit_fill_awaits_settlement__():
    """No entry is sized against a book a held exit fill may have put off.

    The book is flat while the venue is short 1: a long entry dispatched now
    would only flatten the venue while the book records a long. It waits for
    the settlement and then goes out against the settled short.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_then_late_stop_loss(engine, pos)
    b.position = ExchangePosition(
        symbol=SYMBOL, side="short", size=1.0, entry_price=49_500.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )
    pos.entry_orders["N"] = _entry_order("N", 1.0)

    engine.sync(BAR_TS + 60_000)
    assert b.entry_calls == [] and b.close_calls == []
    assert "N" not in engine.active_intents

    engine._last_position_fill_monotonic -= EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0  # type: ignore[attr-defined]
    engine.reconcile()
    _age_unbooked_exit_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    engine.reconcile()
    assert pos.size == -1.0

    engine.sync(BAR_TS + 120_000)
    assert b.entry_calls or b.close_calls


def __test_settlement_to_flat_retires_the_spent_entry_so_it_can_re_enter__():
    """A parent the settled book no longer holds is retired, not left as a dead slot.

    A resting long ``N`` fills while ``L``'s late stop-loss is held, so the book
    is long 1 against a flat venue. Settlement flattens the book; ``N``'s
    tracking must go with it, or Pine's next ``N`` compares equal to the dead
    slot and never dispatches.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["N"] = _entry_order("N", 1.0, limit=48_000.0)
    engine.sync(BAR_TS)
    assert [call.intent.pine_id for call in b.entry_calls] == ["N"]
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L", xchg_id="xchg-L", fill_id="f-L"))
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 49_500.0, pine_id="S", xchg_id="xchg-S", fill_id="f-S"))
    sl = _fill_event('sell', 1.0, 49_000.0, pine_id="L-X", leg=LegType.STOP_LOSS,
                     xchg_id="xchg-SL", fill_id="f-SL")
    engine._route_event(replace(sl, from_entry="L"))  # type: ignore[attr-defined]
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 48_000.0, pine_id="N", xchg_id="xchg-1", fill_id="f-N"))
    assert pos.size == 1.0
    b.position = None

    engine._last_position_fill_monotonic -= EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0  # type: ignore[attr-defined]
    engine.reconcile()
    _age_unbooked_exit_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    engine.reconcile()
    assert pos.size == 0.0 and pos.open_trades == []
    assert "N" not in engine.active_intents
    assert "N" not in engine.order_mapping

    pos.entry_orders["N"] = _entry_order("N", 1.0, limit=48_000.0)
    engine.sync(BAR_TS + 60_000)
    assert [call.intent.pine_id for call in b.entry_calls] == ["N", "N"]


def __test_unattributed_nonzero_settlement_keeps_every_exit_armed__():
    """Settling to a non-flat size the ledger cannot split keeps all protection.

    The book is short ``S`` 1 + ``T`` 0.5 with an exit on each, and a held
    sell exit fill of an earlier long settles it to the venue's short 2.5.
    Without an order ledger one fallback parent carries the 2.5, which does not
    prove ``S`` or ``T`` closed: their exits must stay armed for the short.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    lib._script.pyramiding = 2
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    pos.entry_orders["T"] = _entry_order("T", -0.5)
    pos.exit_orders[("S-X", "S")] = _exit_order("S", -1.0, "S-X", stop=51_000.0)
    pos.exit_orders[("T-X", "T")] = _exit_order("T", -0.5, "T-X", stop=51_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_000.0, pine_id="S", xchg_id="xchg-S", fill_id="f-S"))
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 0.5, 50_000.0, pine_id="T", xchg_id="xchg-T", fill_id="f-T"))
    engine.sync(BAR_TS)
    exit_keys = {f"S-X{INTENT_KEY_SEP}S", f"T-X{INTENT_KEY_SEP}T"}
    assert exit_keys <= set(engine.active_intents)
    assert pos.size == -1.5
    sl = _fill_event('sell', 1.0, 49_000.0, pine_id="L-X", leg=LegType.STOP_LOSS,
                     xchg_id="xchg-SL", fill_id="f-SL")
    engine._route_event(replace(sl, from_entry="L"))  # type: ignore[attr-defined]
    assert pos.size == -1.5
    b.position = ExchangePosition(
        symbol=SYMBOL, side="short", size=2.5, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )
    n_cancels = len(b.cancel_calls)

    engine._last_position_fill_monotonic -= EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0  # type: ignore[attr-defined]
    engine.reconcile()
    _age_unbooked_exit_observation(engine, EXTERNAL_FLATTEN_CONFIRM_GRACE_S + 1.0)
    engine.reconcile()

    assert pos.size == -2.5
    assert exit_keys <= set(engine.active_intents)
    assert all(key in engine.order_mapping for key in exit_keys)
    assert len(b.cancel_calls) == n_cancels

    engine.sync(BAR_TS + 60_000)
    assert exit_keys <= set(engine.active_intents)
    assert len(b.cancel_calls) == n_cancels


def __test_venue_shared_with_other_runs_asks_the_store_for_sibling_orders__():
    """The store scopes the sibling runs by instrument, whatever spelling their rows use."""
    b = MockBroker()
    engine, _ = _mk_engine(b)
    engine._store_ctx = SimpleNamespace(  # type: ignore[assignment]
        foreign_live_exchange_order_ids=lambda: {"other-run-order"},
    )
    assert engine._venue_shared_with_other_runs() is True  # type: ignore[attr-defined]
    engine._store_ctx = SimpleNamespace(  # type: ignore[assignment]
        foreign_live_exchange_order_ids=lambda: set(),
    )
    assert engine._venue_shared_with_other_runs() is False  # type: ignore[attr-defined]
