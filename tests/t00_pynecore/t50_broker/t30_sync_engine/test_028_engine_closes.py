"""
strategy.close / close_all: clamping, in-flight closes, spot pre-clear
"""
import logging
from dataclasses import replace
from types import SimpleNamespace
from decimal import Decimal

import pytest

from pynecore.core.broker.exceptions import OrderSkippedByPlugin
from pynecore.core.broker.idempotency import KIND_CLOSE
from pynecore.core.broker.models import (
    CancelDispositionOutcome,
    CloseIntent,
    DispatchEnvelope,
    EntryIntent,
    ExchangeOrder,
    ExitIntent,
    OrderEvent,
    OrderStatus,
    OrderType,
    LegType,
)
from pynecore.lib.strategy import Order, _order_type_close
from pynecore.core.broker.sync_engine import _CLOSE_DECLINE_RETRY_S
from pynecore.core.broker import sync_engine as sync_engine_mod

from ._harness import (
    SYMBOL,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _long_trade,
    _book_long_entries,
)


def __test_declined_script_close_waits_for_the_next_bar__():
    """A plugin-declined script close is retried once per bar, not per sync.

    ``strategy.close_all()`` reaches :meth:`_dispatch_new` directly (no
    reversal marker involved), so the reversal-path decline gate never
    covered it: the declined intent stayed out of ``_active_intents`` and
    every event-driven sync pass rebuilt and re-dispatched it into the
    same decline — 3745 dispatches over two bars (Capital.com trend lane,
    cycle 60). ``_close_skip_bar_gate`` now arms on the decline and holds
    the key until the next bar anchor.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    assert pos.size == 1.0

    pos.exit_orders[("Close position order", None)] = Order(
        None, -1.0, order_type=_order_type_close, exit_id="Close position order",
    )
    b.raise_on_next_close = OrderSkippedByPlugin(
        "nothing to close", intent_key="", reason="nothing_to_close",
    )
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1

    # A same-bar sync storm inside the time cap never re-dispatches the
    # declined close.
    for _ in range(10):
        engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1

    # The next bar retries against the settled book.
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 2


def __test_declined_script_close_time_cap_retries_within_the_same_bar__():
    """On a slow chart the wall-clock cap retries a declined script close.

    "Next bar" is the retry beat on an intraday chart, but an hourly/daily
    bar would park a still-needed close for hours; once the decline is
    older than ``_CLOSE_DECLINE_RETRY_S`` the same-bar retry goes out.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))

    pos.exit_orders[("Close position order", None)] = Order(
        None, -1.0, order_type=_order_type_close, exit_id="Close position order",
    )
    b.raise_on_next_close = OrderSkippedByPlugin(
        "nothing to close", intent_key="", reason="nothing_to_close",
    )
    engine.sync(BAR_TS + 60_000)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1

    bar_anchor, armed = engine._close_skip_bar_gate[""]
    engine._close_skip_bar_gate[""] = (
        bar_anchor, armed - _CLOSE_DECLINE_RETRY_S - 1.0,
    )
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 2


def __test_close_intent_dispatches_execute_close__():
    """A Pine close order dispatches ``execute_close`` with the opposite side."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -1.0, order_type=_order_type_close,
        exit_id="Close entry(s) order L",
    )

    engine.sync(BAR_TS)

    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.pine_id == "L"
    assert b.close_calls[0].intent.side == "sell"


def __test_marketable_whole_row_limit_exit_dispatches_close__():
    """An already-marketable pure limit exit closes immediately, not via TP attach.

    ``strategy.exit(limit=X)`` on a long whose ``X`` is already on the
    fillable side of the current price is an immediate fill in Pine — the
    limit crosses on the next bar's open. Routing it through the native
    take-profit attach (``execute_exit``) would ask the venue to accept a
    marketable TP, which native-TP venues (Capital.com) reject. The engine
    must instead dispatch an immediate close.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.sign = 1.0
    pos.open_trades = [_long_trade("L", 1.0)]
    # Long TP at 60_000; price already at 61_000 -> the sell limit is
    # marketable (fills at 61_000, better than the 60_000 limit).
    pos.exit_orders[("TP", "L")] = _exit_order("L", -1.0, "TP", limit=60_000.0)

    engine.sync(BAR_TS, last_price=61_000.0)

    assert len(b.close_calls) == 1
    assert len(b.exit_calls) == 0
    # Dispatched under a NUL-delimited synthetic id so the close cannot
    # collide in the diff's ``new_map`` with the persistent parent EntryIntent
    # (both would otherwise key on the entry id "L").
    assert b.close_calls[0].intent.pine_id == "__pyne_marketable_exit__TP\0L"
    assert b.close_calls[0].intent.synthetic_kind == "marketable_exit"
    assert b.close_calls[0].intent.target_entry_id == "L"
    assert b.close_calls[0].intent.target_position_coid is None
    assert b.close_calls[0].intent.side == "sell"
    assert b.close_calls[0].intent.qty == 1.0
    # The Pine exit slot is retired so the next bar does not re-emit it.
    assert ("TP", "L") not in pos.exit_orders


def __test_marketable_whole_row_limit_exit_fires_with_persistent_parent__():
    """The immediate close fires even while the filled parent entry persists.

    ``record_fill`` never pops a filled ``strategy.entry`` from
    ``position.entry_orders``, so ``build_intents`` emits an ``EntryIntent``
    for the parent on every sync of an open position. The earlier
    rewrite-to-``CloseIntent`` approach keyed the close on ``from_entry`` — the
    same key as that persistent ``EntryIntent`` — and suppressed itself to
    avoid the ``new_map`` collision, making the whole-row fix a permanent
    no-op live (Capital.com marketable full exit). The direct dispatch under a
    NUL-delimited synthetic id must fire regardless of the parent's presence.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.sign = 1.0
    pos.open_trades = [_long_trade("L", 1.0)]
    # The filled parent entry that record_fill leaves in the book.
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("TP", "L")] = _exit_order("L", -1.0, "TP", limit=60_000.0)

    engine.sync(BAR_TS, last_price=61_000.0)

    assert len(b.close_calls) == 1
    assert len(b.exit_calls) == 0
    assert b.close_calls[0].intent.side == "sell"
    assert b.close_calls[0].intent.qty == 1.0
    assert ("TP", "L") not in pos.exit_orders


def __test_non_marketable_whole_row_limit_exit_still_attaches_tp__():
    """A resting (not-yet-marketable) limit exit keeps the native TP attach path."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.sign = 1.0
    pos.open_trades = [_long_trade("L", 1.0)]
    # Long TP at 60_000; price at 59_000 -> the sell limit has not been
    # reached, so it must rest as a native take-profit.
    pos.exit_orders[("TP", "L")] = _exit_order("L", -1.0, "TP", limit=60_000.0)

    engine.sync(BAR_TS, last_price=59_000.0)

    assert len(b.exit_calls) == 1
    assert len(b.close_calls) == 0
    assert b.exit_calls[0].intent.tp_price == 60_000.0


def __test_marketable_limit_exit_with_stop_keeps_bracket_attach__():
    """A marketable limit paired with a stop is a real bracket, not a bare close.

    Only a *pure* limit exit (no SL / trail / tick offset) is converted — a
    limit+stop bracket must keep its protective stop, so it stays on the
    native attach path even when the limit leg is already marketable.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.sign = 1.0
    pos.open_trades = [_long_trade("L", 1.0)]
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )

    engine.sync(BAR_TS, last_price=61_000.0)

    assert len(b.exit_calls) == 1
    assert len(b.close_calls) == 0


def __test_marketable_whole_row_stop_exit_dispatches_close__():
    """An already-triggered pure stop exit closes immediately, not via SL attach.

    ``strategy.exit(stop=X)`` on a long whose ``X`` sits above the current
    market has already triggered its sell-stop — in Pine it fills on the next
    bar. Routing it through the native stop-loss attach (``execute_exit``)
    would ask the venue to accept a stop above the live quote, which native-SL
    venues (Capital.com: ``error.invalid.stoploss.maxvalue``) reject. The
    engine must instead dispatch an immediate close.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.sign = 1.0
    pos.open_trades = [_long_trade("L", 1.0)]
    # Long SL at 61_000; price already at 60_000 -> the sell-stop above the
    # market has triggered and fills immediately.
    pos.exit_orders[("SL", "L")] = _exit_order("L", -1.0, "SL", stop=61_000.0)

    engine.sync(BAR_TS, last_price=60_000.0)

    assert len(b.close_calls) == 1
    assert len(b.exit_calls) == 0
    assert b.close_calls[0].intent.pine_id == "__pyne_marketable_exit__SL\0L"
    assert b.close_calls[0].intent.synthetic_kind == "marketable_exit"
    assert b.close_calls[0].intent.target_entry_id == "L"
    assert b.close_calls[0].intent.side == "sell"
    assert b.close_calls[0].intent.qty == 1.0
    assert ("SL", "L") not in pos.exit_orders


def __test_non_marketable_whole_row_stop_exit_still_attaches_sl__():
    """A resting (not-yet-triggered) stop exit keeps the native SL attach path."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.sign = 1.0
    pos.open_trades = [_long_trade("L", 1.0)]
    # Long SL at 45_000; price at 60_000 -> the sell-stop below the market has
    # not been reached, so it must rest as a native stop-loss.
    pos.exit_orders[("SL", "L")] = _exit_order("L", -1.0, "SL", stop=45_000.0)

    engine.sync(BAR_TS, last_price=60_000.0)

    assert len(b.exit_calls) == 1
    assert len(b.close_calls) == 0
    assert b.exit_calls[0].intent.sl_price == 45_000.0


def __test_spot_full_close_pre_clears_resting_exits_before_the_close_dispatch__():
    """A spot flatten cancels the venue-resident brackets BEFORE the close.

    Spot has no reduce-only: a resting SL leg that triggers after the
    close fill sells inventory the account no longer holds (measured
    live: bybit-spot cycle 109 — negative-inventory quarantine). The
    pre-clear must dispatch every consumed leg's cancel ahead of the
    close on the wire, retire the legs from tracking, and must not
    re-arm them in the same sync.
    """

    b = MockBroker()
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1", xchg_id="x1", fill_id="f1"))
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_010.0, pine_id="L2", xchg_id="x2", fill_id="f2"))
    assert pos.size == 2.0
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", -1.0, "L1-X", stop=49_000.0)
    pos.exit_orders[("L2-X", "L2")] = _exit_order("L2", -1.0, "L2-X", stop=49_000.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.exit_calls) == 2

    # Record the wire order across the cancel and close calls.
    wire_sequence: list[str] = []
    orig_cancel = b.execute_cancel
    orig_close = b.execute_close

    async def _seq_cancel(envelope):
        wire_sequence.append(f"cancel:{envelope.intent.pine_id}")
        return await orig_cancel(envelope)

    async def _seq_close(envelope):
        wire_sequence.append("close")
        return await orig_close(envelope)

    b.execute_cancel = _seq_cancel  # type: ignore[method-assign]
    b.execute_close = _seq_close  # type: ignore[method-assign]

    # Flat signal: Pine still emits the persistent exits alongside the
    # close_all (the incident shape — the exits only die with the trades).
    pos.exit_orders[("Close position order", None)] = Order(
        None, -2.0, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 120_000)

    assert wire_sequence == ["cancel:L1-X", "cancel:L2-X", "close"]
    assert ("L1-X", "L1") not in {
        (i.pine_id, i.from_entry)
        for i in engine.active_intents.values() if isinstance(i, ExitIntent)
    }
    assert len(b.exit_calls) == 2  # no same-sync re-arm of the swept legs


def _spot_long_with_exit(outcome):
    """Spot engine holding a 1.0 long protected by ``L1-X``; cancels answer ``outcome``."""

    b = MockBroker()
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1", xchg_id="x1", fill_id="f1"))
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", -1.0, "L1-X", stop=49_000.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.exit_calls) == 1

    outcome_calls: list[DispatchEnvelope] = []

    async def _cancel_with_outcome(envelope):
        outcome_calls.append(envelope)
        return outcome

    b.execute_cancel_with_outcome = _cancel_with_outcome  # type: ignore[attr-defined]
    pos.exit_orders[("Close position order", None)] = Order(
        None, -1.0, order_type=_order_type_close, exit_id="Close position order",
    )
    return b, engine, outcome_calls


def __test_spot_full_close_withheld_when_a_pre_cleared_leg_already_filled__():
    """A leg that fills during its pre-clear cancel withholds the spot close.

    Measured live (bybit-spot cycle 277, 2026-10-10): the SL triggered in the
    same instant the flat signal's pre-clear cancelled it; the close still
    sold the same quantity, the extra sell came out of the wallet baseline and
    the spot ledger quarantined on negative inventory.
    """
    b, engine, outcome_calls = _spot_long_with_exit(CancelDispositionOutcome.ALREADY_FILLED)

    engine.sync(BAR_TS + 120_000)

    assert [e.intent.pine_id for e in outcome_calls] == ["L1-X"]
    assert len(b.close_calls) == 0
    assert len(b.cancel_calls) == 0
    assert not engine.quarantined


def __test_spot_close_stays_withheld_until_the_pre_cleared_leg_fill_is_booked__():
    """The withhold outlives the sync: the leg's fill can arrive much later.

    Measured live (bybit-spot cycle 282, 2026-10-11): the SL filled during its
    pre-clear cancel while the private stream was down; the next bar's sync
    re-dispatched the close before the inventory catch-up booked the SL fill,
    the close sold the same inventory again and the spot ledger quarantined.
    """
    b, engine, _ = _spot_long_with_exit(CancelDispositionOutcome.ALREADY_FILLED)
    engine.sync(BAR_TS + 120_000)
    exits_before = len(b.exit_calls)

    # The script re-emits its persistent exit on the next bar.
    pos = engine._position  # noqa
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", -1.0, "L1-X", stop=49_000.0)
    engine.sync(BAR_TS + 180_000)

    assert len(b.close_calls) == 0
    assert len(b.exit_calls) == exits_before  # no re-armed sell leg either

    sl_fill = _fill_event('sell', 1.0, 49_000.0, pine_id="L1-X",
                          leg=LegType.STOP_LOSS, xchg_id="x-sl", fill_id="f-sl")
    sl_fill.from_entry = "L1"
    engine._route_event(sl_fill)  # noqa
    engine.sync(BAR_TS + 240_000)

    assert pos.size == 0.0
    assert len(b.close_calls) == 0
    assert not engine._pre_clear_filled_entries  # noqa
    assert not engine.quarantined


def __test_spot_close_withhold_releases_when_a_partial_leg_fill_lands__():
    """A partial exit leg's booked fill releases the withhold for the remainder."""

    b = MockBroker()
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # noqa
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1", xchg_id="x1", fill_id="f1"))
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", -0.5, "L1-X", limit=51_000.0)
    engine.sync(BAR_TS + 60_000)

    async def _already_filled(_envelope):
        return CancelDispositionOutcome.ALREADY_FILLED

    b.execute_cancel_with_outcome = _already_filled  # noqa
    pos.exit_orders[("Close position order", None)] = Order(
        None, -1.0, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 0

    tp_fill = _fill_event('sell', 0.5, 51_000.0, pine_id="L1-X",
                          leg=LegType.TAKE_PROFIT, xchg_id="x-tp", fill_id="f-tp")
    tp_fill.from_entry = "L1"
    engine._route_event(tp_fill)  # noqa
    pos.exit_orders[("Close position order", None)] = Order(
        None, -0.5, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 180_000)

    assert pos.size == 0.5
    assert [e.intent.qty for e in b.close_calls] == [0.5]


def __test_spot_close_against_a_flat_book_is_dropped__():
    """Spot has no reduce-only: a flat-book close would sell foreign holdings."""

    b = MockBroker()
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b)
    pos.exit_orders[("Close position order", None)] = Order(
        None, -1.0, order_type=_order_type_close, exit_id="Close position order",
    )

    engine.sync(BAR_TS)

    assert len(b.close_calls) == 0


def __test_spot_close_withhold_releases_after_the_wait_bound__(monkeypatch):
    """A leg fill that never reaches the book does not strand the close for good."""

    b, engine, _ = _spot_long_with_exit(CancelDispositionOutcome.ALREADY_FILLED)
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 0

    monkeypatch.setattr(sync_engine_mod, '_PRE_CLEAR_FILL_WAIT_S', 0.0)
    engine.sync(BAR_TS + 180_000)

    assert len(b.close_calls) == 1
    assert not engine._pre_clear_filled_entries  # noqa


@pytest.mark.parametrize('outcome', [
    CancelDispositionOutcome.CANCEL_CONFIRMED,
    CancelDispositionOutcome.FILLED_AND_CLOSED,
])
def __test_spot_full_close_dispatches_after_a_confirmed_pre_clear_cancel__(caplog, outcome):
    """A definitive pre-clear cancel lets the close go out, with no second cancel.

    A leg the venue reports filled with its position closed since is
    definitive too: its fill is booked already, so it neither withholds the
    close nor falls back to the journaled cancel. The venue's ``CANCELLED``
    echo of a cancelled swept leg is the engine's own cancel, not an
    external one.
    """
    b, engine, outcome_calls = _spot_long_with_exit(outcome)
    leg_ids = [
        order_id
        for key, intent in engine.active_intents.items() if isinstance(intent, ExitIntent)
        for order_id in engine._order_mapping[key]  # type: ignore[attr-defined]
    ]
    assert leg_ids

    engine.sync(BAR_TS + 120_000)

    assert len(outcome_calls) == 1
    assert len(b.cancel_calls) == 0
    assert len(b.close_calls) == 1
    assert not engine._pre_clear_filled_entries  # type: ignore[attr-defined]
    if outcome is not CancelDispositionOutcome.CANCEL_CONFIRMED:
        return

    caplog.clear()
    with caplog.at_level(logging.INFO):
        for order_id in leg_ids:
            engine._route_event(OrderEvent(  # type: ignore[attr-defined]
                order=ExchangeOrder(
                    id=order_id, symbol=SYMBOL, side='sell',
                    order_type=OrderType.STOP, qty=1.0, filled_qty=0.0,
                    remaining_qty=1.0, price=None, stop_price=49_000.0,
                    average_fill_price=None, status=OrderStatus.CANCELLED,
                    timestamp=0.0, fee=0.0, fee_currency="",
                ),
                event_type='cancelled', fill_price=None, fill_qty=None,
                timestamp=0.0, pine_id="L1-X", from_entry="L1",
            ))
    messages = [record.getMessage() for record in caplog.records]
    assert not any("external cancel observed" in m for m in messages), messages
    assert sum("strategy cancel confirmed" in m for m in messages) == len(leg_ids)


def __test_spot_partial_close_keeps_the_resting_exits_armed__():
    """A partial spot close must NOT sweep the brackets — the trade lives on."""

    b = MockBroker()
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1", xchg_id="x1", fill_id="f1"))
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", -1.0, "L1-X", stop=49_000.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.exit_calls) == 1

    # Keyed partial close: half the entry stays open.
    pos.exit_orders[("Close entry(s) order L1", None)] = Order(
        "L1", -0.5, order_type=_order_type_close,
        exit_id="Close entry(s) order L1",
    )
    engine.sync(BAR_TS + 120_000)

    assert len(b.close_calls) == 1
    assert len(b.cancel_calls) == 0
    assert any(
        isinstance(i, ExitIntent) and i.from_entry == "L1"
        for i in engine.active_intents.values()
    )


def __test_close_plus_close_all_clamps_total__():
    """close(id) is honoured first; close_all flattens only the residual exposure."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 10.0))
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -3.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )
    pos.exit_orders[("Close position order", None)] = Order(
        None, -10.0, order_type=_order_type_close, exit_id="Close position order",
    )

    engine.sync(BAR_TS)

    qty_by_id = {c.intent.pine_id: c.intent.qty for c in b.close_calls}
    assert qty_by_id == {"L": 3.0, "": 7.0}  # 3 keyed + 7 residual = 10, never 13


def __test_close_clamped_by_per_id_exposure__():
    """A keyed close is capped by its entry id's open qty, not the whole position."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    # Pyramid: L1=6 + L2=4 = 10 net long.
    _book_long_entries(pos, ("L1", 6.0), ("L2", 4.0))
    # An oversized close of L1 (8) must clamp to L1's 6-unit exposure.
    pos.exit_orders[("Close entry(s) order L1", "L1")] = Order(
        "L1", -8.0, order_type=_order_type_close, exit_id="Close entry(s) order L1",
    )

    engine.sync(BAR_TS)

    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.qty == 6.0


def __test_clamped_away_close_all_is_removed_from_order_book__():
    """A close_all that clamps to zero is dropped from ``exit_orders``, never re-emitted.

    ``close(id)`` consumes the whole position and a same-evaluation ``close_all``
    has nothing left to flatten (clamps to zero). The backing close_all order
    must not survive in ``exit_orders``: otherwise the next sync (position now
    flat) re-derives it, hits the flat-position passthrough and dispatches a
    reduce-only close onto an already-flat account.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 10.0))
    # close("L") takes the full 10; close_all has nothing left -> clamps to 0.
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -10.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )
    pos.exit_orders[("Close position order", None)] = Order(
        None, -10.0, order_type=_order_type_close, exit_id="Close position order",
    )

    engine.sync(BAR_TS)

    # Only the keyed close is dispatched; close_all flattens nothing.
    qty_by_id = {c.intent.pine_id: c.intent.qty for c in b.close_calls}
    assert qty_by_id == {"L": 10.0}
    # The clamped-away close_all order must be gone from the Pine order book.
    assert ("Close position order", None) not in pos.exit_orders
    # The keyed close that actually dispatched stays until its fill cleanup.
    assert ("Close entry(s) order L", "L") in pos.exit_orders


def __test_stale_keyed_close_for_flattened_entry_drops_not_redispatches__():
    """A keyed ``close(id)`` whose entry is gone clamps to zero, never to the residual.

    L1's ``close`` already flattened L1 while L2 remains, so the whole position
    is NOT flat and the close-fill cleanup never popped the stale close Order.
    On this sync ``qty_by_entry`` has no ``L1`` key. Capping to the residual
    (L2's exposure) would re-dispatch the close against an UNRELATED entry — the
    missing per-id exposure must clamp to zero and drop the backing order.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    # L1 was fully closed; only L2=4 remains open.
    pos.size = 4.0
    pos.sign = 1.0
    pos.open_trades = [_long_trade("L2", 4.0)]
    # The stale close("L1") order still sits in exit_orders (no flat cleanup ran).
    pos.exit_orders[("Close entry(s) order L1", "L1")] = Order(
        "L1", -6.0, order_type=_order_type_close, exit_id="Close entry(s) order L1",
    )

    engine.sync(BAR_TS)

    # No close dispatched against L2's residual exposure.
    assert b.close_calls == []
    # The stale close order is dropped from the Pine order book.
    assert ("Close entry(s) order L1", "L1") not in pos.exit_orders


def __test_keyed_close_flattens_startup_adopted_position__():
    """A keyed ``close(id)`` flattens a startup-adopted position, never dropped.

    After a restart the real Pine entry id could not be recovered, so adoption
    seeded the open FIFO under the synthetic ``__adopted_startup__`` parent. The
    script then signals ``strategy.close("L")``: ``qty_by_entry`` has no ``L``
    key, but the FIFO is NOT faithful (it carries the synthetic id), so the close
    must dispatch against the adopted exposure rather than clamp to zero — else
    the live position can never be flattened by the script (reduce-only backstop
    guards over-close).
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 5.0
    pos.sign = 1.0
    pos.reconstruct_parent_trade(entry_id="__adopted_startup__", size=5.0, entry_price=50_000.0)
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -5.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )

    engine.sync(BAR_TS)

    # The close dispatches and flattens the adopted position (capped to 5).
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.pine_id == "L"
    assert b.close_calls[0].intent.qty == 5.0
    # The backing close order survives until its fill cleanup (it dispatched).
    assert ("Close entry(s) order L", "L") in pos.exit_orders


def __test_in_flight_close_not_redispatched_after_partial_fill__():
    """An in-flight market close is NOT re-dispatched when a partial fill shrinks the residual.

    ``strategy.close("L")`` dispatches a 10-unit market close. The broker
    partially fills 6 (residual 4 still working); ``record_fill`` reduces
    ``position.size`` to 4 but leaves the backing close ``Order`` in
    ``exit_orders`` (the natural-close cleanup only runs at ``size == 0``), and
    the original full-qty ``CloseIntent`` stays in ``_active_intents``. The next
    sync re-derives the same close at full qty; the clamp caps it to the 4-unit
    residual, so it differs from the active intent and the diff routes it to the
    modify branch — where the ``CloseIntent`` -> ``CloseIntent`` guard recognises
    the irreversible in-flight market close and skips re-dispatch. Routing it
    through ``_dispatch_modify`` (cancel + re-execute) would otherwise issue a
    second ``execute_close`` (a market close cannot be cancelled) and double it.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 10.0))
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -10.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )

    engine.sync(BAR_TS)
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.qty == 10.0

    # Broker partially fills 6; residual 4 still working on the same close.
    pos.record_fill(_fill_event('sell', 6.0, 50_000.0, pine_id="", leg=LegType.CLOSE,
                                 xchg_id="xchg-partial"))

    engine.sync(BAR_TS + 60_000)

    # No second close: the original is left to settle its residual.
    assert len(b.close_calls) == 1
    assert b.cancel_calls == []
    assert b.modify_exit_calls == []


def __test_in_flight_clamped_close_not_redispatched_after_partial_fill__():
    """A close CLAMPED on its first sync is not re-dispatched after a partial fill.

    ``strategy.close("L", qty=14)`` against a 10-unit long is clamped to 10 on
    the first sync; the 10-unit close is the intent stored in
    ``_active_intents``. The backing close ``Order`` still carries the
    script-declared full ``-14`` (the clamp never rewrites the Pine order book).
    A partial fill of 6 reduces ``position.size`` to 4, but the natural-close
    cleanup only runs at ``size == 0`` so the close Order survives. On the next
    sync ``build_intents`` re-derives the close at the full ``order.size`` (14):
    emitting that rebuilt intent unchanged would differ from the clamped active
    slot (qty 10) and route through ``_dispatch_modify`` (cancel + re-execute),
    doubling the market close. The diff-loop's ``CloseIntent`` -> ``CloseIntent``
    guard skips re-dispatching the irreversible in-flight close regardless of the
    first-sync clamp.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 10.0))
    # Pine order book carries the full script-declared 14 (clamp never rewrites it).
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -14.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )

    engine.sync(BAR_TS)
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.qty == 10.0  # clamped to the 10-unit long

    # Broker partially fills 6; residual 4 still working on the same close.
    pos.record_fill(_fill_event('sell', 6.0, 50_000.0, pine_id="", leg=LegType.CLOSE,
                                 xchg_id="xchg-partial"))

    engine.sync(BAR_TS + 60_000)

    # No second close, no modify/cancel: the clamped original settles its residual.
    assert len(b.close_calls) == 1
    assert b.cancel_calls == []
    assert b.modify_exit_calls == []


def __test_inflight_smaller_close_reserves_only_working_qty_for_close_all__():
    """A same-evaluation ``close_all`` still flattens the residual past an in-flight close.

    ``strategy.close("L", qty=5)`` dispatches a 5-unit market close against a
    10-unit long; it is on the wire (``_active_intents['L']`` holds the 5-unit
    ``CloseIntent``) but not yet filled. The next evaluation grows the backing
    keyed close to the full 10 AND adds ``strategy.close_all()``. The diff-loop
    guard skips re-dispatching the in-flight keyed close (a market close cannot
    be cancelled / re-dispatched), so the clamp must reserve only the 5 actually
    working — not the rebuilt 10 — leaving the
    other 5 as residual for ``close_all`` to flatten. If it reserved the rebuilt
    10, ``close_all`` would clamp to zero and be dropped, stranding 5 units open.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 10.0))
    # Sync 1: close("L", qty=5) — a 5-unit slice goes on the wire.
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -5.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )
    engine.sync(BAR_TS)
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.pine_id == "L"
    assert b.close_calls[0].intent.qty == 5.0

    # Sync 2: no fill yet; script grows close("L") to the full 10 and adds close_all().
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -10.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )
    pos.exit_orders[("Close position order", None)] = Order(
        None, -10.0, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 60_000)

    # The keyed close is NOT re-dispatched (still the in-flight 5), and close_all
    # flattens the remaining 5 — total close coverage equals the 10-unit position.
    new_close = [c for c in b.close_calls[1:]]
    qty_by_id = {c.intent.pine_id: c.intent.qty for c in new_close}
    assert qty_by_id == {"": 5.0}  # only the close_all residual is newly dispatched
    assert b.cancel_calls == []
    assert b.modify_exit_calls == []
    total_active = sum(
        v.qty for v in engine.active_intents.values() if isinstance(v, CloseIntent)
    )
    assert total_active == 10.0  # 5 in-flight keyed + 5 close_all = full position


def __test_fully_filled_inflight_keyed_close_drops_stale_order_no_redispatch__():
    """A fully-filled keyed close drops its stale backing order and is never re-dispatched.

    Two entries L1=6 + L2=4 (10 long). ``strategy.close("L1")`` dispatches a
    6-unit market close; the broker fills all 6, so ``record_fill`` flattens L1
    (position 10 -> 4) but the whole-position cleanup never runs (L2 keeps the
    book non-flat), leaving the now-fully-filled ``CloseIntent`` in
    ``_active_intents`` and its backing ``Order`` in ``exit_orders``. On the next
    sync the close's working remainder is 0 (``active.qty 6 - filled 6``): the
    clamp drops the stale backing ``Order``, so the rebuilt close vanishes from
    the diff and the cancellation pass retires the active slot via a local-only
    market-close cancel — never a second ``execute_close``.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L1", 6.0), ("L2", 4.0))
    pos.exit_orders[("Close entry(s) order L1", "L1")] = Order(
        "L1", -6.0, order_type=_order_type_close, exit_id="Close entry(s) order L1",
    )
    engine.sync(BAR_TS)
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.pine_id == "L1"
    assert b.close_calls[0].intent.qty == 6.0
    assert "L1" in engine.active_intents

    # Broker FULLY fills the 6-unit keyed close (position 10 -> 4); L2 stays open.
    full = OrderEvent(
        order=ExchangeOrder(
            id="xchg-1", symbol=SYMBOL, side="sell",
            order_type=OrderType.MARKET, qty=6.0, filled_qty=6.0,
            remaining_qty=0.0, price=None, stop_price=None,
            average_fill_price=50_000.0, status=OrderStatus.FILLED,
            timestamp=0.0, fee=0.0, fee_currency="",
        ),
        event_type='filled', fill_price=50_000.0,
        fill_qty=6.0, timestamp=0.0, pine_id="L1", leg_type=LegType.CLOSE,
    )
    engine._route_event(full)
    assert pos.size == 4.0  # L1 flattened, L2 (4) remains

    # Sync 2: the script still re-derives close("L1") from the stale backing Order.
    engine.sync(BAR_TS + 60_000)

    # No second close; the stale backing order is gone and the active slot retired.
    assert len(b.close_calls) == 1
    assert b.cancel_calls == []
    assert b.modify_exit_calls == []
    assert ("Close entry(s) order L1", "L1") not in pos.exit_orders
    assert "L1" not in engine.active_intents


def __test_completed_partial_close_retires_state_final_close_dispatches__():
    """A later ``strategy.close(id)`` for the residual dispatches after a filled partial close.

    ``strategy.close("L", qty=6)`` against a 10-unit long fills fully, leaving
    a 4-unit residual under the SAME id. The filled ``CloseIntent`` used to
    stay in ``_active_intents`` until the whole-position flat teardown, so the
    later ``strategy.close("L")`` for the residual was blocked (unchanged-skip
    against the identical slot / in-flight guard / working==0 clamp) and never
    reached the broker. The working==0 retirement at the fill site must pop
    the per-id close state (and drop the stale backing order) so the second
    close dispatches as a fresh intent. The CLOSE fill carries the entry id in
    ``from_entry`` (the Bybit / cTrader convention) to cover the
    ``from_entry or pine_id`` key derivation.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 10.0))
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -6.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )

    engine.sync(BAR_TS)
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.qty == 6.0

    # The 6-unit keyed close fills FULLY; 4 units of "L" stay open.
    fill = replace(
        _fill_event('sell', 6.0, 50_000.0, pine_id="", leg=LegType.CLOSE),
        pine_id=None, from_entry="L",
    )
    engine._route_event(fill)
    assert pos.size == 4.0

    # Retirement: slot + stale backing order gone, so the id is closable again.
    assert "L" not in engine.active_intents
    assert ("Close entry(s) order L", "L") not in pos.exit_orders

    # The script closes the residual — a genuinely new close on the same id.
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -4.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )
    engine.sync(BAR_TS + 60_000)

    assert len(b.close_calls) == 2
    assert b.close_calls[1].intent.pine_id == "L"
    assert b.close_calls[1].intent.qty == 4.0
    assert b.cancel_calls == []


def __test_inverse_undershoot_partial_close_retires_on_filled_event__():
    """An inverse partial close retires on the order's ``filled`` flag, not exact base sum.

    On an inverse contract the plugin converts each CLOSE fill from whole
    contracts back to base at the dispatch anchor, so the summed base
    typically UNDERSHOOTS the requested ``CloseIntent.qty`` by up to one
    contract's worth (~1e-5 BTC on BTCUSD) — orders of magnitude beyond the
    ``1e-9`` base tolerance the accumulation gate used. Retirement therefore
    never fired for inverse, the filled ``CloseIntent`` slot lingered, and the
    later keyed ``strategy.close(id)`` for the residual was suppressed (the
    live-inverse bug). The venue-authoritative ``event_type == "filled"`` flag
    must drive retirement regardless of the base-conversion residue, so the
    residual's fresh close still dispatches.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 10.0))
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -6.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )

    engine.sync(BAR_TS)
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.qty == 6.0

    # The keyed close fills FULLY at the venue, but the contracts->base
    # conversion lands the accumulated base 6e-5 SHORT of the 6.0 request —
    # far beyond ``1e-9``. Only the ``filled`` flag proves terminality.
    fill = replace(
        _fill_event('sell', 5.99994, 50_000.0, pine_id="", leg=LegType.CLOSE),
        pine_id=None, from_entry="L", event_type='filled',
    )
    engine._route_event(fill)
    assert pos.size == pytest.approx(4.00006)

    # Retirement fired despite the base undershoot: slot + backing order gone.
    assert "L" not in engine.active_intents
    assert ("Close entry(s) order L", "L") not in pos.exit_orders

    # The residual's fresh keyed close now dispatches instead of being blocked.
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -pos.size, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )
    engine.sync(BAR_TS + 60_000)

    assert len(b.close_calls) == 2
    assert b.close_calls[1].intent.pine_id == "L"
    assert b.cancel_calls == []


def __test_same_bar_residual_close_mints_fresh_client_order_id__():
    """A same-bar close after a filled partial close must NOT reuse its COID.

    ``strategy.close("L", qty=6)`` fills fully; the retirement re-dispatch of
    ``strategy.close("L")`` for the 4-unit residual can land on the SAME bar
    (live ``calc_on_every_tick`` syncing). The COID formula is
    ``run-pid-bar-kind+retry``, so a bare envelope drop would rebuild the
    identical ``retry_seq=0`` id the filled close already spent — an
    idempotency-caching venue (Bybit ``orderLinkId``) then returns the
    already-filled order instead of creating the fresh close, stranding the
    residual. Retirement must bump ``retry_seq`` for the same-bar window.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 10.0))
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -6.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )

    engine.sync(BAR_TS)
    assert len(b.close_calls) == 1
    first_coid = b.close_calls[0].client_order_id(KIND_CLOSE)

    # The 6-unit keyed close fills FULLY; 4 units of "L" stay open.
    fill = replace(
        _fill_event('sell', 6.0, 50_000.0, pine_id="", leg=LegType.CLOSE),
        pine_id=None, from_entry="L",
    )
    engine._route_event(fill)
    assert pos.size == 4.0

    # The script closes the residual on the SAME bar.
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -4.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )
    engine.sync(BAR_TS)

    assert len(b.close_calls) == 2
    assert b.close_calls[1].intent.qty == 4.0
    second_coid = b.close_calls[1].client_order_id(KIND_CLOSE)
    assert second_coid != first_coid, \
        "same-bar residual close reused the spent client_order_id"


def __test_partial_close_does_not_redispatch_retained_entry__():
    """A filled partial close must never let the retained market entry re-open exposure.

    ``strategy.entry("L", 200)`` fills; the consumed market ``Order`` stays in
    ``entry_orders`` as the sticky diff sentinel. ``strategy.close("L",
    qty=100)`` collides on the shared ``intent_key``, promotes the slot to the
    ``CloseIntent`` and fills. On the next sync only the retained
    ``EntryIntent`` is re-derived — before the fix the diff routed an
    active-CLOSE-vs-new-ENTRY modify through cancel + re-execute, re-dispatching
    the ORIGINAL 200-unit market entry (exposure 100 -> 300). The retirement
    plus the consumed-entry re-anchor guard must keep the entry off the wire,
    then let the final ``strategy.close("L")`` flatten the residual.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 200.0)

    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1
    engine._route_event(_fill_event('buy', 200.0, 1.0, pine_id="L"))
    assert pos.size == 200.0

    # Partial close: shares the intent key with the retained entry.
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -100.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.qty == 100.0
    assert isinstance(engine.active_intents["L"], CloseIntent)

    # The partial close fills fully; 100 units remain open.
    fill = replace(
        _fill_event('sell', 100.0, 1.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id="xchg-close-1"),
        pine_id="L", from_entry=None,
    )
    engine._route_event(fill)
    assert pos.size == 100.0

    # Next sync re-derives ONLY the retained 200-unit entry. It must re-anchor
    # as the diff sentinel — never re-dispatch (the historic 200-unit re-entry).
    engine.sync(BAR_TS + 120_000)
    assert len(b.entry_calls) == 1
    assert len(b.close_calls) == 1
    assert isinstance(engine.active_intents["L"], EntryIntent)

    # The final close for the residual dispatches fresh and flattens.
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -100.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )
    engine.sync(BAR_TS + 180_000)
    assert len(b.entry_calls) == 1
    assert len(b.close_calls) == 2
    assert b.close_calls[1].intent.qty == 100.0
    final_fill = replace(
        _fill_event('sell', 100.0, 1.0, pine_id="", leg=LegType.CLOSE,
                    xchg_id="xchg-close-2"),
        pine_id="L", from_entry=None,
    )
    engine._route_event(final_fill)
    assert pos.size == 0.0


def __test_protected_partial_close_keeps_existing_bracket_armed__():
    """A keyed partial close must not cancel or re-dispatch sibling protection.

    A filled entry and ``strategy.close(entry_id)`` share one intent key. The
    mismatched-kind modify fallback historically cancelled the consumed entry
    before dispatching the close; that cancellation also evicted the active
    bracket dependency, causing an immediate duplicate bracket dispatch while
    the parent position row was already marked closing. A fully consumed entry
    has no resting remainder to cancel, so the close must dispatch directly and
    leave the existing TP/SL mapping untouched over the residual position.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 2.0)

    engine.sync(BAR_TS)
    engine._route_event(_fill_event('buy', 2.0, 50_000.0, pine_id="L"))
    pos.exit_orders[("Bracket", "L")] = _exit_order(
        "L", -2.0, "Bracket", limit=60_000.0, stop=45_000.0,
    )
    engine.sync(BAR_TS + 60_000)
    assert len(b.exit_calls) == 1
    bracket_key = "Bracket\0L"
    bracket_mapping = list(engine.order_mapping[bracket_key])

    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -1.0, order_type=_order_type_close,
        exit_id="Close entry(s) order L",
    )
    engine.sync(BAR_TS + 120_000)

    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.qty == 1.0
    assert b.cancel_calls == []
    assert len(b.exit_calls) == 1
    assert engine.order_mapping[bracket_key] == bracket_mapping
    assert isinstance(engine.active_intents[bracket_key], ExitIntent)


def __test_consumed_entry_reanchors_over_stale_close_slot_without_dispatch__():
    """The consumed-entry guard alone re-anchors over a stale CloseIntent slot.

    Covers the path the fill-site retirement cannot reach: the active slot
    still holds a ``CloseIntent`` (e.g. one adopted without a captured backing
    order) while the only re-derived intent is the retained, fully-consumed
    market entry. The modify branch must re-anchor the sentinel without any
    broker round-trip — ``_dispatch_modify``'s mismatched-kinds branch would
    cancel + re-execute the entry and re-open closed exposure.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 100.0
    pos.sign = 1.0
    pos.open_trades = [_long_trade("L", 100.0)]
    retained = _entry_order("L", 200.0)
    retained.filled_qty = 200.0
    pos.entry_orders["L"] = retained
    engine._active_intents["L"] = CloseIntent(
        pine_id="L", symbol=SYMBOL, side="sell", qty=100.0,
    )

    engine.sync(BAR_TS)

    assert b.entry_calls == []
    assert b.close_calls == []
    assert b.cancel_calls == []
    assert isinstance(engine.active_intents["L"], EntryIntent)


def __test_close_fill_books_subdust_residual_flat_and_retires_the_bracket__(caplog):
    """A grid-floored full close must not leave a dust-kept bracket resting.

    Spot entries are fee-netted (off the venue's qty grid) while the close
    order is grid-quantized: three 0.009995 entries closed with a floored
    0.02998 sell leave 5e-06 on the newest entry. The venue cannot trade
    the residual, but the surviving trade used to keep its entry out of
    the closed-entry cleanup — its full-size protective legs stayed
    resting, and when one later triggered it sold inventory the account
    no longer held (negative spot ledger -> quarantine on the Bybit spot
    lane). The residual must be booked flat as dust and the entry retired
    with the rest.
    """

    b = MockBroker()
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b, mintick=0.01)

    for i, (pine_id, price) in enumerate(
            [("L1", 1918.0), ("L2", 1919.0), ("L3", 1920.0)], start=1):
        pos.entry_orders[pine_id] = _entry_order(pine_id, 0.009995)
        pos.exit_orders[(f"{pine_id}-X", pine_id)] = _exit_order(
            pine_id, 0.009995, f"{pine_id}-X", stop=1900.0)
        engine.sync(BAR_TS + i * 60_000)
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('buy', 0.009995, price, pine_id=pine_id,
                        xchg_id=f"xchg-{pine_id}"))
    assert pos.size == pytest.approx(0.029985)
    assert {"L1", "L2", "L3"} <= set(engine.active_intents)

    # Flat signal: the venue floors the close to the qty grid.
    with caplog.at_level(logging.INFO, logger="pyne_core_logger"):
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('sell', 0.02998, 1920.53, pine_id="",
                        leg=LegType.CLOSE, xchg_id="xchg-close"))

    assert pos.size == 0.0
    assert pos.open_trades == []
    # The residue every spot round trip leaves is expected: no warning.
    dust_records = [rec for rec in caplog.records
                    if "non-tradable dust" in rec.getMessage()]
    assert [rec.levelno for rec in dust_records] == [logging.INFO]
    assert "L3" not in engine.active_intents
    assert not any(
        isinstance(intent, ExitIntent) and intent.from_entry == "L3"
        for intent in engine.active_intents.values()
    )


def __test_close_fill_keeps_a_tradable_remainder_and_its_bracket__():
    """A partial close leaving a tradable remainder must not be dust-flattened.

    The dust rule applies only below the venue's qty step: a genuine
    partial close (pyramid reduce) keeps the surviving entry, its trade
    and its protective legs untouched.
    """

    b = MockBroker()
    b.spot_inventory_port = SimpleNamespace(
        position_dust_threshold=Decimal("0.00001"),
    )
    engine, pos = _mk_engine(b, mintick=0.01)

    for i, pine_id in enumerate(["L1", "L2"], start=1):
        pos.entry_orders[pine_id] = _entry_order(pine_id, 0.009995)
        pos.exit_orders[(f"{pine_id}-X", pine_id)] = _exit_order(
            pine_id, 0.009995, f"{pine_id}-X", stop=1900.0)
        engine.sync(BAR_TS + i * 60_000)
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('buy', 0.009995, 1918.0, pine_id=pine_id,
                        xchg_id=f"xchg-{pine_id}"))

    # Reduce by the OLDER entry's grid-floored size: L2 survives with a
    # tradable remainder well above the dust threshold.
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 0.00999, 1920.0, pine_id="",
                    leg=LegType.CLOSE, xchg_id="xchg-close"))

    assert pos.size == pytest.approx(0.01)
    assert any(trade.entry_id == "L2" for trade in pos.open_trades)
    assert "L2" in engine.active_intents
    assert any(
        isinstance(intent, ExitIntent) and intent.from_entry == "L2"
        for intent in engine.active_intents.values()
    )


def __test_partially_filled_inflight_close_reserves_only_working_qty_for_close_all__():
    """A same-evaluation ``close_all`` covers the full residual past a PARTIALLY filled close.

    ``strategy.close("L", qty=5)`` dispatches a 5-unit market close against a
    10-unit long; it is on the wire (``_active_intents['L']``). The broker then
    PARTIALLY fills 3 of those 5: ``record_fill`` drops ``position.size`` to 7 and
    shrinks ``open_trades`` but never shrinks the active 5-unit ``CloseIntent``.
    The next evaluation keeps ``close("L")`` and adds ``strategy.close_all()``.

    The diff-loop guard skips re-dispatching the in-flight close (a market close
    cannot be cancelled / re-dispatched), so the clamp must reserve only the
    still-WORKING 2 units (``active.qty 5 - filled 3``) — NOT the full active 5.
    Reserving 5 would double-debit the 3 already filled (``position.size`` is
    already net of them), leaving ``close_all`` only 2 instead of the 5 it must
    flatten and stranding 3 units of live exposure. Coverage must equal the
    7-unit residual: 2 (in-flight working) + 5 (close_all).
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _book_long_entries(pos, ("L", 10.0))
    # Sync 1: close("L", qty=5) — a 5-unit slice goes on the wire.
    pos.exit_orders[("Close entry(s) order L", "L")] = Order(
        "L", -5.0, order_type=_order_type_close, exit_id="Close entry(s) order L",
    )
    engine.sync(BAR_TS)
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.pine_id == "L"
    assert b.close_calls[0].intent.qty == 5.0

    # Broker PARTIALLY fills 3 of the 5-unit keyed close (position 10 -> 7),
    # routed through the real fill path so the engine accumulates the close-fill
    # ledger and ``record_fill`` shrinks the FIFO.
    partial = OrderEvent(
        order=ExchangeOrder(
            id="xchg-1", symbol=SYMBOL, side="sell",
            order_type=OrderType.MARKET, qty=5.0, filled_qty=3.0,
            remaining_qty=2.0, price=None, stop_price=None,
            average_fill_price=50_000.0, status=OrderStatus.PARTIALLY_FILLED,
            timestamp=0.0, fee=0.0, fee_currency="",
        ),
        event_type='partial', fill_price=50_000.0,
        fill_qty=3.0, timestamp=0.0, pine_id="L", leg_type=LegType.CLOSE,
    )
    engine._route_event(partial)
    assert pos.size == 7.0  # record_fill reduced the position by the 3 filled

    # Sync 2: script keeps close("L") and adds close_all() against the 7 residual.
    pos.exit_orders[("Close position order", None)] = Order(
        None, -7.0, order_type=_order_type_close, exit_id="Close position order",
    )
    engine.sync(BAR_TS + 60_000)

    # The keyed close is NOT re-dispatched (still the in-flight 5); close_all
    # flattens the full residual minus the 2 still working = 5.
    new_close = [c for c in b.close_calls[1:]]
    qty_by_id = {c.intent.pine_id: c.intent.qty for c in new_close}
    assert qty_by_id == {"": 5.0}  # only the close_all residual is newly dispatched
    assert b.cancel_calls == []
    assert b.modify_exit_calls == []
