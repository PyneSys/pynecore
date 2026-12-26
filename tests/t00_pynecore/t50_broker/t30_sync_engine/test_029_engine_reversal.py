"""
Stop-and-reverse: close-then-open protocol, markers, stale re-drive
"""
import logging
import time
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import pytest

from pynecore.core.broker.exceptions import (
    ExchangeConnectionError,
    ExchangeOrderRejectedError,
    MarketClosedError,
    OrderSkippedByPlugin,
)
from pynecore.core.broker.sync_engine import (
    EXTERNAL_FLATTEN_CONFIRM_GRACE_S,
    OrderSyncEngine,
    _OPPOSITE_ENTRY_FILL_WAIT_S,
    _REVERSAL_CLOSE_STALE_SYNCS,
    _CLOSE_DECLINE_RETRY_S,
)
from pynecore.core.broker.models import EntryIntent, ExitIntent, LegType
from pynecore.core.broker.native_failsafe_manager import FailsafeHealth

from ._harness import (
    SYMBOL,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _dispatched_close,
    _reversal_close_fill,
    _hedge_close_fill,
    _open_long_with_bracket,
    _seed_book,
    _pleg,
    _order_order,
)


def _age_reversal_markers(engine: OrderSyncEngine, seconds: float) -> None:
    """Pretend ``seconds`` of wall time passed since the reversal markers armed."""
    for marker in engine._pending_reversal_opens.values():
        marker.armed_monotonic -= seconds


def _spot_broker() -> MockBroker:
    """A broker whose account is a spot inventory (no reduce-only orders)."""
    b = MockBroker()
    b.spot_inventory_port = SimpleNamespace(position_dust_threshold=Decimal("0.00001"))
    return b


def _record_wire(b: MockBroker) -> list[str]:
    """Record the order in which cancels, closes and entries reach the venue."""
    wire: list[str] = []
    orig_cancel, orig_close, orig_entry = b.execute_cancel, b.execute_close, b.execute_entry

    async def _cancel(envelope):
        wire.append(f"cancel:{envelope.intent.pine_id}")
        return await orig_cancel(envelope)

    async def _close(envelope):
        wire.append("close")
        return await orig_close(envelope)

    async def _entry(envelope):
        wire.append(f"entry:{envelope.intent.pine_id}")
        return await orig_entry(envelope)

    b.execute_cancel = _cancel  # type: ignore[method-assign]
    b.execute_close = _close  # type: ignore[method-assign]
    b.execute_entry = _entry  # type: ignore[method-assign]
    return wire


def __test_reversal_retires_the_entry_it_consumed_so_a_re_entry_dispatches__():
    """The close-then-open reversal must retire the entry it consumed.

    On a netting venue the MARKET stop-and-reverse runs as a full-position
    ``reversal_close`` plus the parked raw entry. Once the close settles and
    the raw entry opens, the consumed entry's slot and bracket must be gone:
    left behind, the dead slot compares equal to Pine's next same-id entry,
    so the diff calls a genuine re-entry "unchanged" — the bot stops
    entering, and its orphaned exit keeps being modified against a position
    the venue closed.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    pos.exit_orders[("S-X", "S")] = _exit_order("S", -1.0, "S-X", stop=51_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_000.0, pine_id="S"))
    assert pos.size == -1.0
    assert b.exit_calls and b.modify_exit_calls == []

    # Pine reverses long with the RAW quantity; the engine flattens first.
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1
    close = _dispatched_close(b.close_calls[0])
    assert close.synthetic_kind == 'reversal_close'
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(close, 1.0, 50_000.0))
    assert pos.size == 0.0
    # The flat book dispatched the parked raw entry.
    assert [call.intent.pine_id for call in b.entry_calls] == ["S", "L"]
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L", xchg_id="xchg-2"))
    assert pos.size == 1.0

    assert "S" not in engine.active_intents
    assert not [intent for intent in engine.active_intents.values()
                if isinstance(intent, ExitIntent) and intent.from_entry == "S"]
    assert ("S-X", "S") not in pos.exit_orders

    # Pine goes short again with a fresh bracket. Once its reversal close
    # settles, the entry has to go out as a NEW dispatch: amending the
    # retired one is a modify against a position the venue closed, which is
    # the reject that halted the bot.
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    pos.exit_orders[("S-X", "S")] = _exit_order("S", -1.0, "S-X", stop=51_500.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 2
    close2 = _dispatched_close(b.close_calls[1])
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(close2, 1.0, 50_100.0,
                             xchg_id="xchg-rc2", fill_id="rc-2"))

    assert [call.intent.pine_id for call in b.entry_calls] == ["S", "L", "S"]
    assert b.modify_exit_calls == []


def _drive_hedge_reversal(b, engine, pos):
    """Open long 1.0 with an SL bracket on a hedging-mode account
    (``position_port`` set), then reverse short 1.0 raw: the close-then-open
    protocol dispatches the full-position reversal close — fanned through
    the port into a targeted ``close_leg`` — and parks the raw entry.
    Returns the armed :class:`_PendingReversalOpen` marker."""
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    assert pos.size == 1.0
    b.raw_legs = [_pleg("7", "buy", 1.0, open_time=1.0)]
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    marker = engine._pending_reversal_opens.get("S")  # type: ignore[attr-defined]
    assert marker is not None and marker.close_qty == 1.0
    return marker


def __test_hedge_market_reversal_fans_the_close_and_parks_the_entry__():
    """A hedge-account MARKET reversal is close-then-open, never combined.

    The close goes out as targeted per-leg ``close_leg`` calls through the
    port — a form that cannot open opposite exposure — and the raw entry
    is parked until the book settles flat. No combined-size order ever
    reaches the venue, so a racing protective leg can no longer
    double-settle the consumed exposure (the shape that over-opened the
    book on the old combined dispatch).
    """
    b = MockBroker()
    b.position_port = b
    engine, pos = _mk_engine(b)
    _drive_hedge_reversal(b, engine, pos)

    # The close fanned onto the opposing leg, targeted; nothing opened
    # (the single place_leg is the initial L open).
    assert b.close_leg_calls == [("7", 1)]
    assert b.close_calls == []  # port mode never uses execute_close
    assert b.place_leg_calls == [1.0]
    assert "S" not in engine.active_intents
    assert "S" not in engine.order_mapping


def __test_hedge_racing_sl_flattens_and_the_raw_entry_opens__():
    """The venue-native SL winning the race cannot double-close on hedge.

    The SL and the reversal close target the SAME leg — at most one of
    them fills. When the SL wins, the book settles flat, the parked raw
    entry opens with its raw size, and the final book is exactly the
    reversal target — never over-sold.
    """
    b = MockBroker()
    b.position_port = b
    engine, pos = _mk_engine(b)
    _drive_hedge_reversal(b, engine, pos)
    n_close_legs = len(b.close_leg_calls)

    # The still-armed SL closes the leg; the venue view goes flat.
    b.raw_legs = []
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 49_000.0, pine_id="L",
                    leg=LegType.STOP_LOSS, xchg_id="xchg-sl",
                    fill_id="sl-1"),
        from_entry="L",
    ))
    assert pos.size == 0.0
    # The flat book opened the parked entry with the RAW size through the
    # port (pure add — no further close legs).
    assert engine._pending_reversal_opens == {}
    assert b.place_leg_calls[-1:] == [1.0]
    assert len(b.close_leg_calls) == n_close_legs
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 48_990.0, pine_id="S", xchg_id="xchg-s",
                    fill_id="s-1"))
    assert pos.size == -1.0


def __test_hedge_close_fan_settles_flat_then_opens_the_raw_entry__():
    """The clean path: the fanned close fills, then the raw entry opens."""
    b = MockBroker()
    b.position_port = b
    engine, pos = _mk_engine(b)
    marker = _drive_hedge_reversal(b, engine, pos)

    b.raw_legs = []
    engine._route_event(  # type: ignore[attr-defined]
        _hedge_close_fill(marker, 1.0, 48_995.0))
    assert pos.size == 0.0
    assert engine._pending_reversal_opens == {}
    assert b.place_leg_calls[-1:] == [1.0]
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 48_990.0, pine_id="S", xchg_id="xchg-s",
                    fill_id="s-1"))
    assert pos.size == -1.0


def __test_hedge_same_bar_replacement_supersedes_the_parked_open__():
    """A same-bar ``skip_flip`` re-placement must not flip a hedge account.

    TV modifies the standing order with the raw quantity and does NOT
    recompute the flip — the position must only be REDUCED. The fanned
    close cannot be recalled, so the raw reduction is already covered:
    the parked open is dropped, and when the close settles flat nothing
    opens on the opposite side.
    """
    b = MockBroker()
    b.position_port = b
    engine, pos = _mk_engine(b)
    marker = _drive_hedge_reversal(b, engine, pos)
    n_places = len(b.place_leg_calls)

    replaced = _entry_order("S", -1.0)
    replaced.skip_flip = True
    pos.entry_orders["S"] = replaced
    engine.sync(BAR_TS + 60_000)
    assert marker.superseded is True
    assert len(b.place_leg_calls) == n_places

    b.raw_legs = []
    engine._route_event(  # type: ignore[attr-defined]
        _hedge_close_fill(marker, 1.0, 48_995.0))
    assert pos.size == 0.0
    assert engine._pending_reversal_opens == {}
    assert len(b.place_leg_calls) == n_places  # nothing opened


def __test_market_reversal_dispatches_the_close_leg_and_parks_the_entry__():
    """A netting MARKET reversal runs close-then-open, never a folded entry.

    The folded double-size entry raced the old position's still-armed
    protective legs: a concurrent SL fill double-closed the consumed
    exposure and the defensive surplus correction paid spread + fees twice
    (Capital.com demo lane, 2026-08-18, three times in one cycle). The
    engine instead dispatches a full-position ``reversal_close`` (a form that
    cannot open opposite exposure), leaves the old protection armed until it
    fills, and parks the RAW entry until the book settles flat.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    n_entries = len(b.entry_calls)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)

    # The old stop stays armed while the close is on its way.
    assert b.cancel_calls == []
    assert "L-X\0L" in engine.active_intents
    # The close leg went out for the FULL position, flagged reversal_close.
    assert len(b.close_calls) == 1
    close = _dispatched_close(b.close_calls[0])
    assert close.synthetic_kind == 'reversal_close'
    assert close.side == 'sell' and close.qty == 1.0
    assert close.immediately is True
    # No entry was dispatched: the raw entry is parked, not active, and the
    # deferral is non-counting (free to re-emit every sync).
    assert len(b.entry_calls) == n_entries
    assert "S" not in engine.active_intents
    assert "S" in engine._pending_reversal_opens
    assert "S" not in engine._rejected_entry_intents


def __test_entry_waits_for_the_opposite_market_entry_fill_before_reversing__(caplog):
    """An opposite entry never nets against a dispatched entry's unbooked fill.

    Measured live (Capital.com cycle 276, 2026-10-13): a REST outage
    swallowed the short entry's fill activity, the long signal then found a
    flat book and went out raw, and the netting venue folded the two entries
    into a flat position the book later read as twice the size. The long
    entry waits for the short fill instead, then reverses close-then-open.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    pos.entry_orders["L"] = _entry_order("L", 1.0)
    with caplog.at_level(logging.INFO):
        engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == 1, "the opposite entry went out raw"
    assert "L" not in engine.active_intents
    assert "L" not in engine._rejected_entry_intents
    deferrals = [rec for rec in caplog.records
                 if "has not reported its fill yet" in rec.getMessage()]
    assert deferrals and all(rec.levelno == logging.INFO for rec in deferrals)

    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 50_000.0, pine_id="S", xchg_id="xchg-s"))
    assert pos.size == -1.0
    engine.sync(BAR_TS + 120_000)
    assert len(b.entry_calls) == 1
    assert len(b.close_calls) == 1
    close = _dispatched_close(b.close_calls[0])
    assert close.synthetic_kind == 'reversal_close' and close.qty == 1.0
    assert "L" in engine._pending_reversal_opens
    assert engine._opposite_entry_fill_wait == {}


def __test_entry_stops_waiting_for_an_opposite_fill_that_never_arrives__(caplog):
    """The wait is bounded: a lost fill cannot block entries for the whole run."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == 1

    engine._opposite_entry_fill_wait["S"] = (
        time.monotonic() - _OPPOSITE_ENTRY_FILL_WAIT_S - 1.0)
    with caplog.at_level(logging.WARNING):
        engine.sync(BAR_TS + 120_000)
        assert len(b.entry_calls) == 2
        assert b.entry_calls[-1].intent.pine_id == "L"
        pos.entry_orders["L2"] = _entry_order("L2", 1.0)
        engine.sync(BAR_TS + 180_000)
    assert len(b.entry_calls) == 3, "an expired wait blocked a later entry"
    assert b.entry_calls[-1].intent.pine_id == "L2"
    expired = [rec for rec in caplog.records
               if "opposite entries no longer wait for it" in rec.getMessage()]
    assert len(expired) == 1 and expired[0].levelno == logging.WARNING


def __test_resting_opposite_entry_does_not_wait_for_an_unbooked_fill__():
    """A limit entry is placed as-is whatever the book holds, so it never waits."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_000.0)
    engine.sync(BAR_TS + 60_000)
    assert [c.intent.pine_id for c in b.entry_calls] == ["S", "L"]


def __test_entry_does_not_wait_once_the_opposite_fill_is_booked_below_its_qty__():
    """A fill a hair below the intent's quantity is booked, so the wait ends.

    Measured live (bybit-inverse cycle 223, 2026-10-13): the venue's lot
    rounding filled a ``0.002`` short as ``0.0019963``; reading that as
    unfilled kept the long reversal waiting the full bound.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 0.998, 50_000.0, pine_id="S", xchg_id="xchg-s"))
    assert pos.size == -0.998

    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1, "the reversal waited for a booked fill"
    assert "L" in engine._pending_reversal_opens


def __test_same_side_entry_does_not_wait_for_an_unbooked_fill__():
    """Only an opposite entry can net against the unbooked one."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    engine.sync(BAR_TS)
    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    engine.sync(BAR_TS + 60_000)
    assert [c.intent.pine_id for c in b.entry_calls] == ["L1", "L2"]


def __test_a_reversal_close_the_outage_swallowed_leaves_the_stop_armed__():
    """A reversal close that cannot reach the venue leaves the old stop armed.

    The bracket used to be cleared before the close went out: an outage
    between the two writes left the position without a stop until the venue
    came back (cTrader lane, 2026-12-26, cycle 574). The close is retried
    under its own id, and the stop goes only once the book is flat, before
    the parked entry opens.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    wire = _record_wire(b)

    b.raise_on_next_close = ExchangeConnectionError("connection lost")
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    with pytest.raises(ExchangeConnectionError):
        engine.sync(BAR_TS + 60_000)
    assert wire == ["close"]
    assert "L-X\0L" in engine.active_intents
    assert ("L-X", "L") in pos.exit_orders

    engine.sync(BAR_TS + 120_000)
    assert wire == ["close", "close"]
    assert b.close_calls[0].client_order_id("c") == b.close_calls[1].client_order_id("c")
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[1]), 1.0, 49_950.0))
    assert pos.size == 0.0
    assert wire == ["close", "close", "cancel:L-X", "entry:S"]
    assert "L-X\0L" not in engine.active_intents


def __test_a_moved_stop_is_not_amended_while_the_reversal_close_is_in_flight__():
    """The old stop keeps its level while the reversal close takes its position."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_100.0)
    engine.sync(BAR_TS + 30_000)
    assert len(b.modify_exit_calls) == 1, "without a reversal the amend goes out"

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_200.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.modify_exit_calls) == 1
    active = engine.active_intents["L-X\0L"]
    assert isinstance(active, ExitIntent) and active.sl_price == 49_100.0


def __test_spot_reversal_cancels_the_resting_exit_before_the_close__():
    """A spot reversal cancels the old exit first: spot has no reduce-only."""
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    wire = _record_wire(b)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    assert wire == ["cancel:L-X", "close"]
    assert "L-X\0L" not in engine.active_intents


def __test_spot_reversal_pre_clear_outage_is_a_warning_without_traceback__(caplog):
    """A venue outage during the spot reversal pre-clear is handled, not a crash.

    The cancel of the consumed parent's exit is best-effort; when the venue
    is unreachable the pre-clear must log one plain WARNING and still dispatch
    the reversal close. A traceback for this handled condition (measured:
    cTrader cycle 249, a chaos wire stall) only alarms the operator.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    b.raise_on_next_cancel = ExchangeConnectionError("connection lost")

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    with caplog.at_level(logging.WARNING):
        engine.sync(BAR_TS + 60_000)

    pre_clear = [
        rec for rec in caplog.records
        if "reversal pre-clear: cancel of closing leg" in rec.getMessage()
    ]
    assert len(pre_clear) == 1
    assert pre_clear[0].levelno == logging.WARNING
    assert pre_clear[0].exc_info is None, "handled outage logged a traceback"
    assert len(b.close_calls) == 1, "reversal close withheld by the outage"


def __test_parked_reversal_entry_opens_when_the_close_settles_flat__():
    """The close leg's fill flattens the book and opens the raw entry."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    close = _dispatched_close(b.close_calls[0])
    n_entries = len(b.entry_calls)

    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(close, 1.0, 49_995.0))
    assert pos.size == 0.0
    # The raw entry dispatched event-driven, with the RAW quantity.
    assert len(b.entry_calls) == n_entries + 1
    opened = b.entry_calls[-1].intent
    assert opened.pine_id == "S" and opened.qty == 1.0
    assert engine.active_intents["S"] is not None
    assert engine._pending_reversal_opens == {}

    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 49_990.0, pine_id="S", xchg_id="xchg-s",
                    fill_id="s-1"))
    assert pos.size == -1.0


def __test_second_reversal_close_mints_a_fresh_coid__():
    """A completed reversal must not pin its close COID for the next one.

    The close envelope is pinned so same-cycle retries stay idempotent,
    but a later reversal under the SAME synthetic close pine id is a new
    protocol run: replaying the spent COID makes an idempotency-caching
    venue answer with the already-filled order instead of placing a new
    close (measured live: bybit-inverse cycle 22 — the second S reversal's
    close "dispatched" to the first S reversal's filled order for 5.5
    hours, the book never settled flat, and the cycle ended in a K3
    MISMATCH with doubled exposure).
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    # First S reversal: close dispatched, fills flat, raw S entry opens.
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[0]),
                             1.0, 49_995.0))
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 49_990.0, pine_id="S", xchg_id="xchg-s",
                    fill_id="s-1"))
    assert pos.size == -1.0

    # Reverse back to long the same way.
    pos.entry_orders.pop("S", None)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 2
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[1]),
                             1.0, 50_010.0, xchg_id="xchg-rc2", fill_id="rc-2"))
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_015.0, pine_id="L", xchg_id="xchg-l2",
                    fill_id="l-2"))
    assert pos.size == 1.0

    # Second S reversal: the close leg MUST carry a fresh anchor — the
    # first cycle's COID is spent at the venue.
    pos.entry_orders.pop("L", None)
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 180_000)
    assert len(b.close_calls) == 3
    first, second = b.close_calls[0], b.close_calls[2]
    assert _dispatched_close(second).pine_id == _dispatched_close(first).pine_id
    assert second.bar_ts_ms != first.bar_ts_ms
    assert second.bar_ts_ms == BAR_TS + 180_000


def __test_stale_reversal_close_rerun_mints_a_fresh_coid__():
    """The stale re-run's "fresh close dispatch" must not replay the old COID.

    When the close has not settled for the stale window, the protocol
    re-runs with a promised fresh dispatch — but the surviving envelope
    pin would rebuild the SAME client order id, so an idempotency-caching
    venue keeps answering with the stuck order and the re-run loops
    forever without ever placing a new close.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1
    assert "S" in engine._pending_reversal_opens
    # The close never settles: force the marker past the stale window, the
    # settle floor and onto an older bar so the next re-emission takes the
    # re-run branch.
    engine._pending_reversal_opens["S"].blocked_syncs = 10
    _age_reversal_markers(engine, engine._timeout + 1.0)

    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 2
    first, rerun = b.close_calls
    assert _dispatched_close(rerun).pine_id == _dispatched_close(first).pine_id
    assert rerun.bar_ts_ms != first.bar_ts_ms
    assert rerun.bar_ts_ms == BAR_TS + 120_000


def __test_plain_redispatch_retires_the_stale_reversal_marker__():
    """A plain re-dispatch of the parked entry consumes its own marker.

    When an external flatten clears the book while a reversal marker is
    armed, Pine's re-emitted entry goes out through the plain path (the
    flat book disables the stop-and-reverse transform). The marker must
    retire with that dispatch: left armed, the next flat settle replays
    it as a duplicate raw entry that nets the fresh position back to
    zero (measured live: bybit-inverse cycle 29 — the stale S1 marker
    fired alongside the L1 open, both fills cancelled out, and the
    phantom L1 row drove a 110017 reject loop into a manual-intervention
    halt and a K3 MISMATCH).
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    # S reversal: the close leg goes out and the raw S entry is parked.
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1
    assert "S" in engine._pending_reversal_opens

    # External flatten clears the book before the close leg's own fill
    # lands (mirror of the engine's external-clear: position wiped, the
    # marker untouched).
    _seed_book(pos, {"L": 0.0})

    # Pine re-emits S against the flat book: it dispatches PLAIN — and
    # the stale marker must retire with it.
    engine.sync(BAR_TS + 120_000)
    assert [c.intent.pine_id for c in b.entry_calls] == ["L", "S"]
    assert engine._pending_reversal_opens == {}
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 49_990.0, pine_id="S", xchg_id="xchg-s",
                    fill_id="s-1"))
    assert pos.size == -1.0

    # Reverse back to long: when the close settles flat, ONLY the fresh
    # L marker may open — a surviving stale S marker would fire here too
    # and the duplicate entries would net the new position to zero.
    pos.entry_orders.pop("S", None)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS + 180_000)
    assert len(b.close_calls) == 2
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[1]),
                             1.0, 50_010.0, xchg_id="xchg-rc2",
                             fill_id="rc-2"))
    assert [c.intent.pine_id for c in b.entry_calls] == ["L", "S", "L"]


def __test_racing_protective_fill_flattens_and_opens_the_parked_entry__():
    """A venue-side protective leg racing the close leaves NO surplus.

    This is the incident shape the close-then-open protocol exists for:
    the old SL fires while the reversal is in flight. The close is
    dispatched in a form that cannot open opposite exposure, so the SL
    fill simply flattens the book — the close no-ops at the venue — and
    the parked raw entry opens exactly once. No defensive surplus close,
    no double-paid round-trip.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    n_entries = len(b.entry_calls)

    # The still-armed venue SL fills concurrently instead of the close.
    engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 49_000.0, pine_id="L",
                    leg=LegType.STOP_LOSS, xchg_id="xchg-sl",
                    fill_id="sl-1"),
        from_entry="L",
    ))
    assert pos.size == 0.0
    # The parked entry opened on the flat book; nothing else moved.
    assert len(b.entry_calls) == n_entries + 1
    assert b.entry_calls[-1].intent.qty == 1.0
    assert engine._pending_reversal_opens == {}
    assert len(b.close_calls) == 1  # only the reversal close itself

    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 48_990.0, pine_id="S", xchg_id="xchg-s",
                    fill_id="s-1"))
    assert pos.size == -1.0


def __test_reemitted_old_exit_is_suppressed_while_the_close_is_in_flight__():
    """Pine re-emitting the old exit must not re-arm it against the close.

    While the position has not flipped yet, the script still emits the old
    side's exits; arming one that is not on the venue yet would race the
    close — and it would fire against the NEW position once the parked entry
    opens. The pending reversal marker suppresses them; once the book flips
    the script stops emitting them on its own.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    close = _dispatched_close(b.close_calls[0])
    n_exits = len(b.exit_calls)

    # The close is dispatched but unfilled; the script still emits L's exit.
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    pos.exit_orders[("L-X2", "L")] = _exit_order("L", 1.0, "L-X2", stop=48_900.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.exit_calls) == n_exits
    assert "L-X2\0L" not in engine.active_intents

    # The close fills, the book flips — the suppression is moot from here.
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(close, 1.0, 49_900.0))
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 49_900.0, pine_id="S", xchg_id="xchg-s",
                    fill_id="s-1"))
    assert pos.size == -1.0


def __test_rejected_reversal_close_arms_the_marker_and_retries_after_the_stale_window__():
    """A rejected close leg defers the reversal without counting a reject.

    ``execute_close`` raising a venue reject commonly proves a racing
    protective fill already emptied the position (or the plugin retired
    its row before the fill reached the book); the reversal is skipped
    with the non-counting ``reversal_close_pending`` reason and the marker
    is armed exactly as after a dispatched close, so the re-emitted entry
    defers through the stale window and re-dispatches a fresh close only
    after it — never straight back into the same reject on every sync.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    b.raise_on_next_close = ExchangeOrderRejectedError("position not found")
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    n_entries = len(b.entry_calls)
    engine.sync(BAR_TS + 60_000)

    # No entry went out, nothing counted against the entry — but the
    # reversal is parked, exactly like after a dispatched close.
    assert len(b.entry_calls) == n_entries
    assert "S" not in engine.active_intents
    assert "S" in engine._pending_reversal_opens
    assert "S" not in engine._rejected_entry_intents
    assert len(b.close_calls) == 1

    # The re-emitted entry defers through the stale window without a
    # single fresh close dispatch.
    for i in range(_REVERSAL_CLOSE_STALE_SYNCS):
        engine.sync(BAR_TS + 120_000 + i * 60_000)
        assert len(b.close_calls) == 1
        assert len(b.entry_calls) == n_entries

    # Past the window the protocol re-runs; this time the close confirms
    # and the parked entry opens on the settled book.
    _age_reversal_markers(engine, engine._timeout + 1.0)
    engine.sync(BAR_TS + 600_000)
    assert len(b.close_calls) == 2
    assert "S" in engine._pending_reversal_opens
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[1]), 1.0, 49_950.0))
    assert b.entry_calls[-1].intent.pine_id == "S"
    assert pos.size == 0.0


def __test_a_rejected_reversal_close_is_reported_once_as_a_warning__(caplog):
    """The reversal path owns its close's reject and logs no ERROR for it.

    Measured live (Bybit inverse lane, cycle 318): the stop leg filled while
    the private stream was down, so the reversal close went out against a
    position the venue had already emptied and was rejected reduce-only
    ("current position is zero"). The reversal self-heals on the fill that
    settles the book, so the operator sees one warning, not an ERROR.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    b.raise_on_next_close = ExchangeOrderRejectedError(
        "current position is zero, cannot fix reduce-only order qty")
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    with caplog.at_level(logging.INFO):
        engine.sync(BAR_TS + 60_000)

    assert "S" in engine._pending_reversal_opens
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    warnings = [r.getMessage() for r in caplog.records
                if r.levelno == logging.WARNING]
    assert len([m for m in warnings if "reversal close for" in m]) == 1


def __test_persistently_rejected_reversal_close_dispatches_once_per_bar__():
    """A close rejected on every attempt is re-driven once per bar, not per sync.

    Event-driven sync passes run many times per second; a plugin that
    keeps rejecting the close (its position row already retired while the
    engine's book is still open) must not see a fresh dispatch on each of
    them — the same-bar gate holds the retry until the next bar boundary.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    n_entries = len(b.entry_calls)
    for _ in range(50):
        b.raise_on_next_close = ExchangeOrderRejectedError("position not found")
        engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1
    assert len(b.entry_calls) == n_entries
    assert "S" in engine._pending_reversal_opens
    assert "S" not in engine._rejected_entry_intents

    # The next bar re-drives the close once; it confirms and the parked
    # entry opens on the settled book.
    _age_reversal_markers(engine, engine._timeout + 1.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 2
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[1]), 1.0, 49_950.0))
    assert b.entry_calls[-1].intent.pine_id == "S"
    assert pos.size == 0.0


def __test_stale_reversal_close_redispatches_after_the_grace_syncs__():
    """A close that never settles re-dispatches after the stale bound.

    The marker defers the re-emitted entry sync after sync; once the
    deferrals exceed the stale bound with the position still open, the
    protocol re-runs with a fresh close dispatch — the close is dispatched
    in a form that cannot open opposite exposure, so a surviving duplicate
    at worst no-ops.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1

    # The close never settles; the re-emitted entry defers, then redoes.
    for i in range(_REVERSAL_CLOSE_STALE_SYNCS):
        engine.sync(BAR_TS + 120_000 + i * 60_000)
        assert len(b.close_calls) == 1
    _age_reversal_markers(engine, engine._timeout + 1.0)
    engine.sync(BAR_TS + 600_000)
    assert len(b.close_calls) == 2
    assert b.close_calls[1].intent.synthetic_kind == 'reversal_close'
    assert "S" in engine._pending_reversal_opens


def __test_stale_marker_defers_while_another_reversal_close_covers_the_book__():
    """A stale marker must not re-drive a close another marker already covers.

    Measured live (cTrader pyramid lane, cycle 112): the first reversal's
    close settled its own exposure, but a same-side add that filled in the
    meantime kept the book open; the second signal's reversal then closed
    that remainder. The first marker went stale on the next bar and fired
    a THIRD close for exposure the second close was already taking — the
    venue rejected it (POSITION_LOCKED). While another marker's close is
    still fresh the stale one keeps deferring; the flat book opens both.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1"))
    assert pos.size == 1.0

    # A same-side add dispatches; its fill is still on the wire.
    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == 2

    # Pine reverses: the close leg covers the JOURNALED 1.0 (L1) only.
    del pos.entry_orders["L1"]
    del pos.entry_orders["L2"]
    pos.entry_orders["S1"] = _entry_order("S1", -1.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 1
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_010.0, pine_id="L2", xchg_id="xchg-2"))
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[0]), 1.0, 50_020.0))
    assert pos.size == 1.0, "the add keeps the book open after the close settled"
    assert "S1" in engine._pending_reversal_opens

    # The second leg's reversal closes the remainder; S1 keeps deferring.
    pos.entry_orders["S2"] = _entry_order("S2", -1.0)
    engine.sync(BAR_TS + 180_000)
    assert len(b.close_calls) == 2
    assert {"S1", "S2"} <= engine._pending_reversal_opens.keys()

    # S1 passes its stale bound on later bars — no third close while S2's
    # fresh close already covers the whole remaining exposure.
    for i in range(_REVERSAL_CLOSE_STALE_SYNCS):
        engine.sync(BAR_TS + 240_000 + i * 60_000)
    assert len(b.close_calls) == 2
    assert {"S1", "S2"} <= engine._pending_reversal_opens.keys()

    # Once S2's close is stale too the book has no live close: exactly ONE
    # fresh close re-drives (the marker whose stale bound trips with no
    # fresh cover left — S2, evaluated after S1 deferred against its still
    # fresh close) and the other defers against it — never two closes for
    # the same exposure.
    stale_bar = BAR_TS + 240_000 + _REVERSAL_CLOSE_STALE_SYNCS * 60_000
    _age_reversal_markers(engine, engine._timeout + 1.0)
    engine.sync(stale_bar)
    engine.sync(stale_bar)
    assert len(b.close_calls) == 3
    assert _dispatched_close(b.close_calls[2]).pine_id == "__pyne_reversal_close__S2"
    assert {"S1", "S2"} <= engine._pending_reversal_opens.keys()

    # The re-driven close settles the book flat: both parked entries open.
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[2]), 1.0, 50_030.0,
                             xchg_id="xchg-rc3", fill_id="rc-3"))
    assert pos.size == 0.0
    assert engine._pending_reversal_opens == {}
    assert [c.intent.pine_id for c in b.entry_calls[2:]] == ["S1", "S2"]


def __test_new_reversal_defers_while_a_fresh_close_covers_every_open_trade__():
    """A second reversal key must not close legs a fresh close is consuming.

    Measured live (cTrader pyramid lane, cycle 226): the stop-and-reverse
    of three pyramided longs dispatched one close per leg; while those
    fills trickled in the script re-emitted its second short leg one bar
    later and the engine armed a second close over the same legs — the
    venue rejected it POSITION_NOT_FOUND for a leg the first close had
    already taken. While a fresh close covers every journaled open trade,
    a new reversal key defers and opens raw once the book is flat.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    for i, eid in enumerate(("L1", "L2", "L3")):
        pos.entry_orders[eid] = _entry_order(eid, 1.0)
        engine.sync(BAR_TS + i * 60_000)
        engine._route_event(  # type: ignore[attr-defined]
            _fill_event('buy', 1.0, 50_000.0 + i, pine_id=eid, xchg_id=f"xchg-{eid}"))
    assert pos.size == 3.0

    # Pine reverses: one close for the whole journaled book.
    for eid in ("L1", "L2", "L3"):
        del pos.entry_orders[eid]
    pos.entry_orders["S1"] = _entry_order("S1", -1.0)
    engine.sync(BAR_TS + 180_000)
    assert len(b.close_calls) == 1
    close = _dispatched_close(b.close_calls[0])
    assert close.qty == 3.0
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(close, 1.0, 50_010.0))
    assert pos.size == 2.0, "the first leg's fill trickled in"

    # The second short leg arrives while S1's close still covers L2 and L3:
    # no second close, the entry re-emits next sync.
    pos.entry_orders["S2"] = _entry_order("S2", -1.0)
    engine.sync(BAR_TS + 240_000)
    assert len(b.close_calls) == 1
    assert "S2" not in engine._pending_reversal_opens
    assert [c.intent.pine_id for c in b.entry_calls] == ["L1", "L2", "L3"]

    # The remaining fills settle the book flat: S1 opens on the fill, S2
    # goes out raw on the next sync.
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(close, 2.0, 50_020.0, xchg_id="xchg-rc", fill_id="rc-2"))
    assert pos.size == 0.0
    assert engine._pending_reversal_opens == {}
    engine.sync(BAR_TS + 300_000)
    assert [c.intent.pine_id for c in b.entry_calls[3:]] == ["S1", "S2"]
    assert len(b.close_calls) == 1


def __test_flat_snapshot_during_a_pending_reversal_only_starts_the_clock__():
    """A glitched flat /positions read must not clear a reversing book.

    The parked reversal's close leg lives in ``_pending_reversal_opens``,
    not ``_active_intents`` — the raw entry is parked, and the old exit's
    slot says nothing about a close. Gated on intents alone, a
    flat venue snapshot arriving seconds before the close's own fill
    cleared the book instantly; the fill then walked an empty FIFO into a
    phantom opposite position (Capital.com pyramid lane, cycle 47). The
    marker must start the same bounded confirmation clock.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    # Pine flips to the short: it stops emitting the consumed long.
    del pos.entry_orders["L"]
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    close = _dispatched_close(b.close_calls[0])
    assert "S" in engine._pending_reversal_opens
    # The consumed long and its armed exit stay pinned until the position
    # closes; neither explains a flat venue, so the marker is still the only
    # in-flight signal.
    assert set(engine.active_intents) == {"L", "L-X\0L"}
    assert engine._entry_orders_terminal("L"), \
        "the marker must be the only in-flight signal for this test"
    # Age the entry fill out of the recent-fill grace so only the marker
    # can gate the flat observation.
    engine._last_position_fill_monotonic = (  # type: ignore[attr-defined]
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)

    # The venue glitches flat before the close's fill arrives.
    b.position = None
    engine.reconcile()
    assert pos.size == 1.0, "flat observation must not clear immediately"

    # The close's own fill lands on the INTACT book, settles it flat and
    # opens the parked raw entry — no phantom, no external clear.
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(close, 1.0, 49_995.0))
    assert pos.size == 0.0
    assert pos.open_trades == []
    assert b.entry_calls[-1].intent.pine_id == "S"
    assert engine._pending_reversal_opens == {}
    assert "L" not in engine.active_intents, "the close retires the consumed long"


def __test_late_close_labelled_with_the_entry_pine_id_is_dropped_after_the_clear__():
    """A late close fill keyed by the entry's own pine id cannot phantom-book.

    Some venues label a close leg with the consumed entry's pine id and no
    ``from_entry`` (the ``close_key`` convention). The drop guard matched
    ``from_entry`` alone, so such a fill walked the already-cleared book
    into a phantom opposite position (Capital.com pyramid lane, cycle 47).
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    assert pos.size == 1.0

    b.position = None
    engine.reconcile()
    engine._flat_observed_since = (  # type: ignore[attr-defined]
        time.monotonic() - EXTERNAL_FLATTEN_CONFIRM_GRACE_S - 1.0)
    engine.reconcile()
    assert pos.size == 0.0

    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, 49_500.0, pine_id="L", leg=LegType.CLOSE,
                    xchg_id="xchg-9", fill_id="cl-1"))
    assert pos.size == 0.0
    assert pos.open_trades == []


def __test_declined_close_arms_the_marker_and_the_retry_waits_a_bar__():
    """A persistent close decline must not re-dispatch every sync pass.

    Sync passes are event-driven and can run many times per second; the
    declined close left no marker behind, so every pass re-ran the
    protocol straight into the same ``close_already_in_flight`` decline —
    a five-hour ~10/s dispatch loop (Capital.com pyramid lane, cycle 47).
    The decline now arms the marker, and the fresh re-dispatch waits for
    both the stale bound and the NEXT bar.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    b.raise_on_next_close = OrderSkippedByPlugin(
        "close already in flight",
        intent_key="__pyne_reversal_close__S",
        reason="close_already_in_flight",
    )
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1
    assert "S" in engine._pending_reversal_opens
    assert "S" not in engine._rejected_entry_intents

    # A same-bar sync storm defers every pass — no re-dispatch even past
    # the stale bound.
    for _ in range(_REVERSAL_CLOSE_STALE_SYNCS + 3):
        engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1

    # The next bar re-runs the protocol with a fresh close dispatch, and
    # its fill settles the book and opens the parked entry as usual.
    _age_reversal_markers(engine, engine._timeout + 1.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 2
    close = _dispatched_close(b.close_calls[1])
    assert close.synthetic_kind == 'reversal_close'
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(close, 1.0, 49_950.0))
    assert pos.size == 0.0
    assert b.entry_calls[-1].intent.pine_id == "S"


def __test_reversal_close_refused_by_a_closed_market_leaves_the_stop_alone__():
    """A reversal close the closed market refuses never touches the resting stop."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    b.raise_on_next_close = MarketClosedError("BTCUSD is currently closed")
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    for _ in range(_REVERSAL_CLOSE_STALE_SYNCS + 2):
        engine.sync(BAR_TS + 60_000)
    assert (len(b.close_calls), len(b.exit_calls), len(b.cancel_calls)) == (1, 1, 0)
    assert "L-X\0L" in engine.active_intents


def __test_spot_reversal_close_refused_by_a_closed_market_puts_the_exit_back__():
    """A spot reversal close the closed market refuses puts the stop back.

    The pre-clear had removed the old position's stop before the close went
    out, and the armed marker then held the re-emitted exit back: the position
    stood without a stop through the daily break (Capital.com lane, cycle
    600). The exit goes back in the same sync; the re-run after the reopen
    cancels it again and closes.
    """
    b = _spot_broker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    assert (len(b.exit_calls), len(b.cancel_calls)) == (1, 0)

    b.raise_on_next_close = MarketClosedError("BTCUSD is currently closed")
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    assert (len(b.close_calls), len(b.cancel_calls)) == (1, 1)
    assert "S" in engine._pending_reversal_opens
    assert len(b.exit_calls) == 2, "the stop must go back while the market is closed"
    rearmed = b.exit_calls[1].intent
    assert isinstance(rearmed, ExitIntent)
    assert (rearmed.from_entry, rearmed.sl_price) == ("L", 49_000.0)

    # The syncs of the pause neither churn the stop nor re-drive the close.
    for _ in range(_REVERSAL_CLOSE_STALE_SYNCS + 2):
        engine.sync(BAR_TS + 60_000)
    assert (len(b.close_calls), len(b.exit_calls), len(b.cancel_calls)) == (1, 2, 1)

    # Reopened: the protocol runs again, and this time the close is working,
    # so the swept exit stays away until the book settles flat.
    _age_reversal_markers(engine, engine._timeout + 1.0)
    engine.sync(BAR_TS + 120_000)
    assert (len(b.close_calls), len(b.exit_calls), len(b.cancel_calls)) == (2, 2, 2)
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[1]), 1.0, 49_950.0))
    assert pos.size == 0.0
    assert [c.intent.pine_id for c in b.entry_calls] == ["L", "S"]
    assert engine._pending_reversal_opens == {}


def __test_restored_stop_filling_at_the_reopen_opens_the_parked_reversal_once__():
    """The stop put back for a closed market may fill first; the reversal still opens once."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    b.raise_on_next_close = MarketClosedError("BTCUSD is currently closed")
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)

    stop_fill = _fill_event('sell', 1.0, 48_900.0, pine_id="L-X",
                            leg=LegType.STOP_LOSS, xchg_id="xchg-sl", fill_id="sl-1")
    engine._route_event(replace(stop_fill, from_entry="L"))  # type: ignore[attr-defined]
    assert pos.size == 0.0
    engine.sync(BAR_TS + 120_000)
    assert [c.intent.pine_id for c in b.entry_calls] == ["L", "S"]
    assert len(b.close_calls) == 1
    assert engine._pending_reversal_opens == {}


def __test_reversal_close_already_in_flight_keeps_the_exits_away__():
    """A close declined because an earlier one is working must not re-arm the stop."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    b.raise_on_next_close = OrderSkippedByPlugin(
        "close already in flight",
        intent_key="__pyne_reversal_close__S",
        reason="close_already_in_flight",
    )
    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    engine.sync(BAR_TS + 60_000)
    assert len(b.exit_calls) == 1


def __test_stale_redispatch_waits_for_the_next_bar__():
    """Same-bar sync passes inside the time cap never re-drive the close."""

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1

    for _ in range(_REVERSAL_CLOSE_STALE_SYNCS + 5):
        engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1
    assert "S" in engine._pending_reversal_opens

    _age_reversal_markers(engine, engine._timeout + 1.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 2


def __test_stale_redispatch_time_cap_re_drives_within_the_same_bar__():
    """On a slow chart the wall-clock cap re-drives a stuck reversal close.

    The bar boundary is the retry beat, which is right on an intraday
    chart — but an hourly/daily bar would park a stuck close for hours.
    Once the marker is older than ``_CLOSE_DECLINE_RETRY_S``, a same-bar
    sync past the stale-sync bound re-runs the protocol anyway.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    for _ in range(_REVERSAL_CLOSE_STALE_SYNCS + 2):
        engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1

    marker = engine._pending_reversal_opens["S"]
    marker.armed_monotonic -= _CLOSE_DECLINE_RETRY_S + 1.0
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 2
    assert _dispatched_close(b.close_calls[1]).synthetic_kind == 'reversal_close'


def __test_stale_redispatch_honours_the_settle_floor_across_a_bar_boundary__():
    """A bar boundary right after arming must not re-drive the close early.

    A reversal signalled on a bar close arms the marker in the same instant
    the next bar opens, so the "next bar" leg of the stale gate is met at
    once; the event-driven syncs of that first second then pushed the
    marker past the stale-sync bound and re-dispatched the close ~2 s after
    the first one, racing the venue's own fill (Bybit pyramid lane, cycle
    233, 2026-10-05: the duplicate rejected ``110017`` "position is zero"
    with the first close's fill landing right behind it). The marker stays
    fresh until ``execute_timeout`` has elapsed, whatever the bar says.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1

    # The next bar opens in the same instant; its sync storm runs past the
    # stale-sync bound while the first close is still inside the floor.
    for _ in range(_REVERSAL_CLOSE_STALE_SYNCS + 5):
        engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 1
    assert "S" in engine._pending_reversal_opens

    # The venue's fill lands: the book settles and the parked entry opens
    # without a duplicate close ever having been sent.
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[0]), 1.0, 49_950.0))
    assert pos.size == 0.0
    assert b.entry_calls[-1].intent.pine_id == "S"
    assert len(b.close_calls) == 1


def __test_stale_redispatch_re_drives_once_the_settle_floor_has_elapsed__():
    """Past the settle floor the next-bar re-drive proceeds as before."""

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    for _ in range(_REVERSAL_CLOSE_STALE_SYNCS + 1):
        engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 1

    _age_reversal_markers(engine, engine._timeout + 1.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.close_calls) == 2
    assert _dispatched_close(b.close_calls[1]).synthetic_kind == 'reversal_close'


def __test_reversal_keeps_the_native_failsafe_until_the_close_fills__():
    """The fail-safe stop outlives the reversal close's dispatch, not its fill."""
    b = MockBroker()
    engine, pos = _mk_engine(b)

    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    ref = engine._resolve_parent_opening_ref("L")  # type: ignore[attr-defined]
    assert ref is not None
    mgr = engine._native_failsafe_manager  # type: ignore[attr-defined]
    mgr.register_parent(parent_entry_dispatch_ref=ref, symbol=SYMBOL,
                        parent_side='long', mintick=1.0)
    mgr.recompute_worst_sl(parent_entry_dispatch_ref=ref,
                           active_sl_levels=[49_000.0], now_ms=1000.0)
    received = []
    engine.set_native_bracket_dispatcher(received.append)
    engine.drive_native_failsafe(now_ms=1000.0)
    assert received and received[-1].stop_level == 49_000.0

    pos.entry_orders["S"] = _entry_order("S", -1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.close_calls) == 1
    state = mgr.get_state(ref)
    assert state is not None and state.health is not FailsafeHealth.RETIRED

    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[0]), 1.0, 49_950.0))
    assert pos.size == 0.0
    assert state.health is FailsafeHealth.RETIRED
    engine.drive_native_failsafe(now_ms=2000.0)
    assert [snapshot.stop_level for snapshot in received] == [49_000.0]


def __test_same_bar_replacement_supersedes_the_parked_reversal_open__():
    """A same-bar ``skip_flip`` re-placement only reduces: the parked open never fires.

    The re-placement demotes the reversal to a reduction.

    TV modifies the standing order with the raw quantity and does NOT
    recompute the flip — the position must only be REDUCED. The dispatched
    close cannot be recalled, so the raw reduction is already covered;
    the parked open is dropped and the book must NOT flip when the close
    settles flat. The close overshooting the raw reduction is the same
    accepted can't-take-back divergence as the old folded dispatch
    filling past the raw replacement.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 10.0
    pos.sign = 1.0
    pos.entry_orders["S"] = _entry_order("S", -4.0)

    engine.sync(BAR_TS)
    assert len(b.close_calls) == 1
    close = _dispatched_close(b.close_calls[0])
    assert close.qty == 10.0
    n_entries = len(b.entry_calls)

    # Same bar, next tick: the script re-places the same entry raw.
    replaced = _entry_order("S", -4.0)
    replaced.skip_flip = True
    pos.entry_orders["S"] = replaced
    engine.sync(BAR_TS)

    # No entry dispatched: raw 4 is over-covered by the in-flight close 10.
    assert len(b.entry_calls) == n_entries
    marker = engine._pending_reversal_opens["S"]
    assert marker.superseded is True

    # A further tick with the same re-placed order is a genuine no-op.
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == n_entries
    assert len(b.close_calls) == 1

    # The close settles flat: the superseded parked open must NOT fire.
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(close, 10.0, 49_900.0))
    assert pos.size == 0.0
    assert len(b.entry_calls) == n_entries
    assert engine._pending_reversal_opens == {}


def __test_same_bar_replacement_past_the_close_reparks_the_remainder__():
    """A raw re-placement LARGER than the dispatched close works the rest.

    Raw 15 against a 10-long: TV executes the standing sell 15 and ends
    5 short. The close already flattened 10; the remainder 5 is re-parked
    (an immediate dispatch would race the close's still-settling fills)
    and opens the moment the book settles flat, so the book converges on
    TV's -5 without ever double-opening.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 10.0
    pos.sign = 1.0
    pos.entry_orders["S"] = _entry_order("S", -15.0)

    engine.sync(BAR_TS)
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.qty == 10.0
    n_entries = len(b.entry_calls)

    replaced = _entry_order("S", -15.0)
    replaced.skip_flip = True
    pos.entry_orders["S"] = replaced
    engine.sync(BAR_TS)

    # Nothing dispatches while the close settles: the marker now carries
    # the remainder past the close, with the RAW intent kept for the
    # sticky slot.
    assert len(b.entry_calls) == n_entries
    marker = engine._pending_reversal_opens["S"]
    assert marker.superseded is False
    assert marker.open_qty == 5.0
    assert marker.entry_intent.qty == 15.0

    # The close settles flat — only the remainder opens, and the slot
    # keeps the RAW quantity so the re-emitted Pine order diffs as
    # unchanged.
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(_dispatched_close(b.close_calls[0]), 10.0, 49_900.0))
    assert engine._pending_reversal_opens == {}
    assert len(b.entry_calls) == n_entries + 1
    assert b.entry_calls[-1].intent.qty == 5.0
    active = engine.active_intents["S"]
    assert isinstance(active, EntryIntent) and active.qty == 15.0
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('sell', 5.0, 49_890.0, pine_id="S", xchg_id="xchg-s",
                    fill_id="s-1"))
    assert pos.size == -5.0
    assert len(b.entry_calls) == n_entries + 1


# === MARKET stop-and-reverse fold at dispatch ===

def __test_market_reversal_dispatch_runs_close_then_open__():
    """A market reversal dispatches the full close first and opens the raw entry once flat.

    A fresh MARKET entry against an opposite net position dispatches the full-position
    ``reversal_close`` and parks the RAW entry; once the book settles flat the raw entry
    opens, and its active-intent slot keeps the RAW qty so the next bar's re-emitted Pine
    order still matches and never re-triggers the diff.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 0.0004
    pos.sign = 1.0
    pos.entry_orders["S"] = _entry_order("S", -0.0002)

    engine.sync(BAR_TS)

    assert b.entry_calls == []
    assert len(b.close_calls) == 1
    close = _dispatched_close(b.close_calls[0])
    assert close.synthetic_kind == 'reversal_close'
    assert close.side == 'sell'
    assert close.qty == 0.0004  # the FULL position, artifact-free
    engine._route_event(  # type: ignore[attr-defined]
        _reversal_close_fill(close, 0.0004, 50_000.0))
    assert len(b.entry_calls) == 1
    dispatched = b.entry_calls[0].intent
    assert dispatched.side == 'sell'
    assert dispatched.qty == 0.0002  # RAW — never the folded combination
    assert engine.active_intents["S"].qty == 0.0002
    # Second sync with the same pending order: no new dispatch.
    engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == 1
    assert len(b.close_calls) == 1


def __test_market_add_dispatch_keeps_raw_qty__():
    """A same-direction MARKET add dispatches the raw script quantity."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 0.0004
    pos.sign = 1.0
    pos.entry_orders["L2"] = _entry_order("L2", 0.0002)

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 1
    assert b.entry_calls[0].intent.qty == 0.0002


def __test_same_bar_replaced_market_entry_is_not_folded__():
    """A market entry re-placed on its own bar dispatches its raw quantity, not folded.

    An entry re-placed on its own bar carries the RAW quantity: TV modifies the standing
    order without recomputing the flip, so the dispatch must sell only the replacement size
    instead of reversing the whole position.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 10.0
    pos.sign = 1.0
    order = _entry_order("S", -4.0)
    order.skip_flip = True
    pos.entry_orders["S"] = order

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 1
    assert b.entry_calls[0].intent.qty == 4.0


def __test_limit_reversal_dispatch_is_not_folded_again__():
    """A limit or stop reversal entry is dispatched as-is, never folded again.

    LIMIT/STOP entries combine at creation (``strategy.entry`` subtracts the position size)
    — the dispatch must send that Pine-visible quantity as-is, and the close-then-open
    protocol (MARKET-only) must not touch a resting reversal.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 2.0
    pos.sign = 1.0
    pos.entry_orders["S"] = _entry_order("S", -3.0, limit=50_000.0)

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 1
    assert b.entry_calls[0].intent.qty == 3.0


def __test_strategy_order_market_reduce_is_not_folded_on_margin__():
    """An opposite-side ``strategy.order`` dispatches its raw quantity on margin too.

    The stop-and-reverse fold is ``strategy.entry`` semantics only: ``strategy.order`` never
    auto-reverses, so an opposite-side market order dispatches its RAW quantity on a margin
    venue too.
    """
    b = MockBroker()  # short_selling NATIVE — gate inactive
    engine, pos = _mk_engine(b)
    pos.size = 5.0
    pos.sign = 1.0
    pos.entry_orders["Sell"] = _order_order("Sell", -3.0)

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 1
    assert b.entry_calls[0].intent.qty == 3.0
