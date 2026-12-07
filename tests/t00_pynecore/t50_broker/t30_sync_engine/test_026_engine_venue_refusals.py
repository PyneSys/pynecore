"""
Venue refusals of entries, exits and amends: retry caps, crossed levels
"""
import pytest

from pynecore.core.broker.exceptions import (
    ExchangeOrderRejectedError,
    InsufficientMarginError,
    MarketClosedError,
    OrderSkippedByPlugin,
)
from pynecore.core.broker.idempotency import KIND_ENTRY, KIND_ENTRY_TRIGGERED
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import (
    OrderSyncEngine,
    _ENTRY_REJECT_RETRY_CAP,
    _CLOSE_REJECT_QUARANTINE_CAP,
)
from pynecore.core.broker.models import (
    INTENT_KEY_SEP,
    QuarantineKind,
    CapabilityLevel,
    CloseIntent,
    ExchangeCapabilities,
    OrderType,
    Quote,
)
from pynecore.lib.strategy import Order, _order_type_close

from ._harness import (
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _open_long,
    _seed_book,
    _resting_leg,
)


def __test_market_closed_reject_defers_a_protective_exit_instead_of_halting__():
    """A venue session pause declining an exit is retried, never fatal.

    The reported Capital.com incident: a dispatch landed inside the 21:00 UTC
    maintenance break and the venue answered "currently closed". Nothing
    landed and the position cannot move while the market is paused, so the
    non-entry reject contract (fatal) is wrong here — the intent re-evaluates
    on the next sync once trading resumes.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    b.raise_on_next_exit = MarketClosedError("BTCUSD is currently closed")
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    assert pos.size == 1.0
    assert len(b.exit_calls) == 1
    assert f"L-X{INTENT_KEY_SEP}L" not in engine.active_intents  # not pinned while declined

    # Market reopened: the next sync re-dispatches the protective exit.
    engine.sync(BAR_TS + 60_000)
    assert len(b.exit_calls) == 2
    assert f"L-X{INTENT_KEY_SEP}L" in engine.active_intents


@pytest.mark.parametrize('reject', [
    pytest.param(ExchangeOrderRejectedError("Capital confirm REJECTED: RISK_CHECK"),
                 id='plain_reject'),
    pytest.param(InsufficientMarginError("Capital reject: INSUFFICIENT_FUNDS"),
                 id='insufficient_margin'),
])
def __test_entry_exchange_reject_does_not_halt_and_retries__(reject):
    """An entry exchange reject does not halt the bot; the next sync re-attempts."""
    # An exchange reject on an ENTRY (e.g. a risk-engine veto / insufficient
    # funds that the plugin cannot pre-empt pre-flight) must NOT kill the bot.
    # The engine drops the signal for this sync and re-evaluates next bar.
    # InsufficientMarginError is a typed, non-terminal ExchangeOrderRejectedError
    # subclass — same survive-and-retry handling as a plain reject.
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    b.raise_on_next_entry = reject

    # Does not propagate — the bot stays alive.
    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 1
    # Skipped: not registered as active, no order mapping retained.
    assert "L" not in engine.active_intents
    assert "L" not in engine.order_mapping

    # Next sync re-attempts (broker no longer rejects) and the entry lands.
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 2
    assert engine.active_intents.keys() == {"L"}


def __test_entry_persistent_reject_is_bounded_not_hammered__():
    """A permanently-rejected entry stops re-dispatching after the bounded cap."""
    # Regression: under ``calc_on_every_tick`` the diff runs every tick, so an
    # entry the venue permanently refuses (e.g. an already-crossed native
    # trigger, Bybit retCode 110092) was re-POSTed every tick — an unbounded
    # reject storm. The reject stays non-fatal (the bot keeps running) but the
    # attempts must be BOUNDED: after the cap the identical resting entry is
    # suppressed until the script changes or drops it.

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    b.always_raise_on_entry = ExchangeOrderRejectedError(
        "expect Rising, but trigger_price <= current"
    )

    # Sync far more times than the cap — none halts, and the number of venue
    # submissions is capped, not one-per-tick.
    for _ in range(_ENTRY_REJECT_RETRY_CAP + 10):
        engine.sync(BAR_TS)

    assert len(b.entry_calls) == _ENTRY_REJECT_RETRY_CAP
    assert "L" not in engine.active_intents

    # The script drops the order (cancel) → the marker is pruned, so a genuinely
    # new order on the same id retries freely once the venue accepts it.
    del pos.entry_orders["L"]
    engine.sync(BAR_TS)
    b.always_raise_on_entry = None
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == _ENTRY_REJECT_RETRY_CAP + 1
    assert engine.active_intents.keys() == {"L"}


def __test_entry_reject_cap_released_by_reissue_on_later_bar__():
    """A re-issued value-equal entry on a later bar gets a fresh reject budget."""
    # Measured live (capitalcom, 2026-10-10): an insufficient-margin reject
    # exhausted the cap on the first signal, and every later crossover's
    # ``strategy.entry("L")`` — value-equal, so the marker matched — stayed
    # silenced for the rest of the 6 h cycle even after the account was funded.
    # A new Pine ``Order`` instance is a new signal; on a later bar it must be
    # dispatched again. The pinned (sticky) instance stays suppressed, and a
    # same-bar re-issue does not reopen the budget (per-tick storm guard).

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    b.always_raise_on_entry = InsufficientMarginError("Capital reject: RC_NOT_ENOUGH_MARGIN")
    for _ in range(_ENTRY_REJECT_RETRY_CAP + 5):
        engine.sync(BAR_TS)
    assert len(b.entry_calls) == _ENTRY_REJECT_RETRY_CAP

    # A re-issue on the reject bar itself does not reopen the budget.
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == _ENTRY_REJECT_RETRY_CAP

    # Sticky re-emission of the same instance on later bars stays suppressed.
    engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == _ENTRY_REJECT_RETRY_CAP

    # The account is funded; the next signal re-issues the entry on a later bar.
    b.always_raise_on_entry = None
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS + 120_000)
    assert len(b.entry_calls) == _ENTRY_REJECT_RETRY_CAP + 1
    assert engine.active_intents.keys() == {"L"}


def __test_entry_terminal_plugin_skip_not_released_by_reissue__():
    """A deterministic plugin decline stays suppressed across re-issues."""
    # ``below_min_size`` is a pure function of the intent: a re-issued
    # value-equal order would be declined identically, so only a changed
    # intent may retry it.
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    b.always_raise_on_entry = OrderSkippedByPlugin(
        "qty below venue minimum", intent_key="L", reason="below_min_size",
    )
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 1

    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS + 60_000)
    assert len(b.entry_calls) == 1
    assert "L" not in engine.active_intents


@pytest.mark.parametrize("level", [
    pytest.param({"stop": 51_000.0}, id="stop_entry"),
    pytest.param({"limit": 51_000.0}, id="limit_entry"),
])
def __test_crossed_single_level_entry_reject_goes_out_at_market__(level):
    """A single-level entry refused as already crossed is sent at market, not dropped."""
    # Measured live (Capital.com demo, 2026-11-23): a STOP entry whose trigger
    # the quote had already passed was refused with
    # ``error.validation.stop.price`` and the signal was dropped, while Pine
    # fills a crossed STOP (or a marketable LIMIT) at once. The LIMIT goes at
    # market only while the fresh quote is within its limit.
    b = MockBroker(quote=Quote(bid=50_999.0, ask=51_000.0))
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, **level)
    b.raise_on_next_entry = ExchangeOrderRejectedError(
        "error.validation.stop.price", level_crossed=True,
    )

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 2
    rejected, market = b.entry_calls
    assert market.intent.order_type is OrderType.MARKET
    assert market.intent.stop is None and market.intent.limit is None
    assert market.intent.qty == rejected.intent.qty
    assert market.intent.triggered_entry
    assert market.client_order_id(KIND_ENTRY_TRIGGERED) != rejected.client_order_id(KIND_ENTRY)
    assert engine.active_intents["L"] == rejected.intent
    assert engine.order_mapping["L"] == ["xchg-1"]

    # The diff sees the Pine order as already dispatched: no second entry.
    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 2


def __test_crossed_limit_entry_reject_rests_when_the_quote_moved_away__():
    """A marketable LIMIT whose quote left its limit is sent again to rest, not at market."""
    # Pine never fills a limit beyond its price: once the ask is above a buy
    # limit, a market order would fill worse than the order allows.
    b = MockBroker(quote=Quote(bid=51_004.0, ask=51_005.0))
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=51_000.0)
    b.raise_on_next_entry = ExchangeOrderRejectedError(
        "error.validation.limit.price", level_crossed=True,
    )

    engine.sync(BAR_TS)

    assert [(c.intent.order_type, c.intent.limit) for c in b.entry_calls] == [
        (OrderType.LIMIT, 51_000.0), (OrderType.LIMIT, 51_000.0)]
    assert b.entry_calls[1].intent.triggered_entry


def __test_crossed_limit_entry_reject_without_a_quote_is_dropped__():
    """Without a quote a refused marketable LIMIT is never sent at market."""
    b = MockBroker(quote=None)
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=51_000.0)
    b.raise_on_next_entry = ExchangeOrderRejectedError(
        "error.validation.limit.price", level_crossed=True,
    )

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 1
    assert "L" not in engine.active_intents


def __test_uncrossed_single_level_entry_reject_is_dropped__():
    """A reject without ``level_crossed`` keeps the drop-and-re-evaluate path."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, stop=51_000.0)
    b.raise_on_next_entry = ExchangeOrderRejectedError("Capital confirm REJECTED: RISK_CHECK")

    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 1
    assert "L" not in engine.active_intents


def __test_rejected_market_resend_of_a_crossed_entry_is_a_counted_reject__():
    """A refused market re-dispatch is one counted entry reject, never a loop."""

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, stop=51_000.0)
    b.always_raise_on_entry = ExchangeOrderRejectedError(
        "error.validation.stop.price", level_crossed=True,
    )

    engine.sync(BAR_TS)
    assert len(b.entry_calls) == 2
    assert b.entry_calls[1].intent.order_type is OrderType.MARKET
    assert "L" not in engine.active_intents

    for _ in range(_ENTRY_REJECT_RETRY_CAP + 5):
        engine.sync(BAR_TS)
    assert len(b.entry_calls) == 2 * _ENTRY_REJECT_RETRY_CAP


def __test_entry_reject_same_bar_retry_bumps_retry_seq__():
    """A same-bar retry after a reject keeps ``bar_ts_ms`` but bumps ``retry_seq`` to 1."""
    # A same-bar retry after an exchange reject must mint a FRESH COID: same
    # bar_ts_ms (the bar has not advanced) but a bumped retry_seq so it does
    # not collide with the spent COID in the exchange idempotency cache.
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    b.raise_on_next_entry = ExchangeOrderRejectedError("Capital confirm REJECTED: RISK_CHECK")

    engine.sync(BAR_TS)
    engine.sync(BAR_TS)

    assert len(b.entry_calls) == 2
    rejected, retried = b.entry_calls
    assert rejected.bar_ts_ms == retried.bar_ts_ms == BAR_TS
    assert rejected.retry_seq == 0
    assert retried.retry_seq == 1


def __test_entry_reject_later_bar_reemit_mints_fresh_anchor__():
    """A later-bar re-emit after a reject is stamped with the current bar and ``retry_seq=0``."""
    # When the entry is rejected on one bar but the strategy only re-emits it
    # on a LATER bar, the bumped reject anchor must NOT carry over: the new
    # bar's order is a fresh evaluation and must be stamped with the current
    # bar's bar_ts_ms and retry_seq=0, not the rejected bar's stale identity.
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    b.raise_on_next_entry = ExchangeOrderRejectedError("Capital confirm REJECTED: RISK_CHECK")

    engine.sync(BAR_TS)
    assert "L" not in engine.active_intents

    next_bar = BAR_TS + 60_000
    engine.sync(next_bar)

    assert len(b.entry_calls) == 2
    rejected, reemit = b.entry_calls
    assert rejected.bar_ts_ms == BAR_TS
    assert reemit.bar_ts_ms == next_bar
    assert reemit.retry_seq == 0
    assert engine.active_intents.keys() == {"L"}


def __test_exit_reject_over_a_vanished_parent_retires_the_stale_exit__():
    """A rejected exit whose parent holds nothing and has no working entry is moot.

    The venue closed the position before the bracket reached it (or the
    script re-emitted a bracket for a dead entry): nothing is exposed, so the
    run continues and the stale tracking is retired instead of the process
    dying on the reject.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.exit_orders[("TP", "L")] = _exit_order(
        "L", -1.0, "TP", limit=60_000.0, stop=45_000.0,
    )
    b.raise_on_next_exit = ExchangeOrderRejectedError("Capital confirm REJECTED: X")

    engine.sync(BAR_TS)  # must not raise

    assert f"TP{INTENT_KEY_SEP}L" not in engine.active_intents
    assert ("TP", "L") not in pos.exit_orders
    assert b.close_calls == []
    assert not engine.quarantined


def __test_exit_reject_over_a_live_parent_retries_once_under_a_fresh_id__():
    """The first refusal of a bracket over a held parent is re-sent at once.

    A bracket racing its own parent fill lands on the second try; the retry
    carries a fresh client order id so an idempotency cache cannot dedupe it
    into the refused attempt.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long(b, engine, pos)

    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    b.raise_on_next_exit = ExchangeOrderRejectedError("venue reject")
    engine.sync(BAR_TS + 60_000)  # must not raise

    assert len(b.exit_calls) == 2
    first, second = b.exit_calls
    assert first.client_order_id('t') != second.client_order_id('t')
    key = f"L-X{INTENT_KEY_SEP}L"
    assert key in engine.active_intents
    assert engine.order_mapping[key]
    assert b.close_calls == []
    assert not engine.quarantined


def __test_exit_rejected_twice_over_a_live_parent_closes_it_defensively__():
    """Two refusals of a bracket over a held parent flatten the parent and quarantine.

    The venue will not protect the position, so leaving it open would be the
    naked exposure the process must never carry: the parent is closed through
    the bracket-reject recovery (defensive market close, pending marker) and
    new entries are quarantined until an operator looks — the process itself
    stays alive and keeps managing the book.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long(b, engine, pos)

    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    b.always_raise_on_exit = ExchangeOrderRejectedError("venue reject")
    engine.sync(BAR_TS + 60_000)  # must not raise

    assert len(b.exit_calls) == 2
    assert f"L-X{INTENT_KEY_SEP}L" not in engine.active_intents
    assert len(b.close_calls) == 1
    close = b.close_calls[0].intent
    assert isinstance(close, CloseIntent)
    assert close.synthetic_kind == 'defensive_close'
    assert close.side == 'sell' and close.qty == 1.0 and close.immediately
    assert "L" in engine.pending_defensive_close
    assert engine.quarantined

    # Quarantine blocks new exposure while the close settles.
    b.always_raise_on_exit = None
    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    n_entries = len(b.entry_calls)
    engine.sync(BAR_TS + 120_000)
    assert len(b.entry_calls) == n_entries


def __test_an_exit_refused_over_a_level_the_market_crossed_closes_without_quarantine__():
    """A stop the current price already traded through is Pine's immediate exit.

    The exit reaches the venue on a path that did not judge the price itself
    (here: a sync without a price, the last one seen being below the stop);
    the venue refuses it because the market went through the level. That is
    not a venue refusing to protect the position: the parent is closed at
    market at once, with no retry and no entry block.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long(b, engine, pos)
    engine.sync(BAR_TS + 30_000, last_price=48_500.0)

    pos.exit_orders[("L-X", "L")] = _exit_order("L", -1.0, "L-X", stop=49_000.0)
    b.always_raise_on_exit = ExchangeOrderRejectedError("stop above the market")
    engine.sync(BAR_TS + 60_000)  # must not raise

    assert len(b.exit_calls) == 1, "a crossed level is not retried"
    assert len(b.close_calls) == 1
    close = b.close_calls[0].intent
    assert isinstance(close, CloseIntent) and close.synthetic_kind == 'defensive_close'
    assert close.side == 'sell' and close.qty == 1.0
    assert not engine.quarantined


def __test_an_exit_refusal_flagged_level_crossed_closes_without_quarantine__():
    """An exit refused with ``level_crossed`` closes the position without a quarantine."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long(b, engine, pos)

    pos.exit_orders[("L-X", "L")] = _exit_order("L", -1.0, "L-X", stop=49_000.0)
    b.always_raise_on_exit = ExchangeOrderRejectedError(
        "trigger price crossed", level_crossed=True)
    engine.sync(BAR_TS + 60_000)

    assert len(b.close_calls) == 1
    assert not engine.quarantined


def __test_a_stop_ratcheted_above_the_fill_but_not_crossed_is_a_genuine_refusal__():
    """The crossed check reads the current price, not the parent's fill price."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long(b, engine, pos, price=50_000.0)

    pos.exit_orders[("L-X", "L")] = _exit_order("L", -1.0, "L-X", stop=50_500.0)
    b.always_raise_on_exit = ExchangeOrderRejectedError("venue reject")
    engine.sync(BAR_TS + 60_000, last_price=51_000.0)

    assert len(b.exit_calls) == 2, "not crossed: one retry first"
    assert len(b.close_calls) == 1
    assert engine.quarantined
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK


def __test_exit_reject_while_the_parent_is_unfilled_waits_for_the_fill__():
    """A bracket refused over a working parent is re-sent on the fill, not every sync."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_500.0)
    pos.exit_orders[("L-X", "L")] = _exit_order("L", 1.0, "L-X", stop=49_000.0)
    b.raise_on_next_exit = ExchangeOrderRejectedError("no position to protect")
    key = f"L-X{INTENT_KEY_SEP}L"

    engine.sync(BAR_TS)  # must not raise
    assert len(b.exit_calls) == 1
    assert key not in engine.active_intents
    assert b.close_calls == []

    # Identical spec, parent still resting: no re-send.
    engine.sync(BAR_TS + 60_000)
    assert len(b.exit_calls) == 1

    # The parent fills: the bracket goes out and pins.
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 49_500.0, pine_id="L"))
    engine.sync(BAR_TS + 120_000)
    assert len(b.exit_calls) == 2
    assert key in engine.active_intents
    assert not engine.quarantined


def __test_close_reject_retries_per_bar_and_quarantines_after_the_cap__():
    """A refused Pine close is re-driven once per bar; the cap quarantines entries.

    The position keeps whatever protection rests on it, so the close simply
    retries; a position the venue will not let us reduce must not be built
    on, hence the quarantine after the third refusal — the close itself keeps
    retrying.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long(b, engine, pos)
    pos.exit_orders[("Close position order", None)] = Order(
        None, -1.0, order_type=_order_type_close, exit_id="Close position order",
    )

    for i in range(1, _CLOSE_REJECT_QUARANTINE_CAP + 1):
        b.raise_on_next_close = ExchangeOrderRejectedError("position not found")
        engine.sync(BAR_TS + i * 60_000)  # must not raise
        engine.sync(BAR_TS + i * 60_000)  # same-bar storm: no second attempt
        assert len(b.close_calls) == i
        assert "" not in engine.active_intents
        assert engine.quarantined is (i >= _CLOSE_REJECT_QUARANTINE_CAP)

    # Entries are blocked, the close still goes out and lands.
    pos.entry_orders["L2"] = _entry_order("L2", 1.0)
    n_entries = len(b.entry_calls)
    engine.sync(BAR_TS + 600_000)
    assert len(b.entry_calls) == n_entries
    assert len(b.close_calls) == _CLOSE_REJECT_QUARANTINE_CAP + 1
    assert "" in engine.active_intents


def __test_moot_exit_modify_reject_retires_instead_of_crashing__():
    """A rejected exit modify over a tradeless parent must not kill the run.

    When a stale exit intent survives its parent (any residual path) and the
    next phase re-emits the same exit id, the modify's replacement dispatch
    hits the plugin's "no confirmed entry row" reject. With no open trade
    under the parent there is nothing left to protect — the engine must
    retire the stale tracking and continue, not crash the run.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)

    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X",
                                                  limit=51_000.0)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1"))

    # Simulate a venue-side close the engine's cleanup missed: the book is
    # flat but the L1 / L1-X intents are still active.
    _seed_book(pos, {"L1": 0.0})
    assert "L1" in engine.active_intents

    # Pine's next phase re-emits L1-X with fresh levels; the diff modifies.
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X",
                                                  limit=52_000.0)
    b.raise_on_next_modify_exit = ExchangeOrderRejectedError(
        "Capital execute_exit: no confirmed entry row for from_entry='L1'"
    )
    engine.sync(BAR_TS + 60_000)  # must not raise

    # The stale parent's entry intent is gone. The same sync may then
    # legitimately re-dispatch Pine's current L1-X as a FRESH exit (it is
    # the script's live intent, not a stale leftover) — so the assertion is
    # on the retired entry and on the run surviving, not on the exit slot.
    assert "L1" not in engine.active_intents
    assert len(b.modify_exit_calls) == 1


def _open_long_with_tp(b, engine, pos, *, limit=51_000.0):
    """Open long 1.0 with a resting TP exit; returns the exit's diff key."""
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", limit=limit)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1"))
    assert any(trade.entry_id == "L1" for trade in pos.open_trades)
    return f"L1-X{INTENT_KEY_SEP}L1"


def __test_exit_modify_reject_on_a_native_bracket_keeps_the_old_protection__():
    """A refused in-place amend leaves the old levels armed: keep them, stop re-sending.

    The OLD intent stays active, the refused spec is not re-sent while Pine
    emits it unchanged (one venue call, not one per sync), and a retuned level
    goes out again.
    """
    b = MockBroker()
    b.capabilities = ExchangeCapabilities(
        short_selling=CapabilityLevel.NATIVE, tp_sl_bracket=CapabilityLevel.NATIVE,
    )
    engine, pos = _mk_engine(b)
    key = _open_long_with_tp(b, engine, pos)

    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", limit=52_000.0)
    b.raise_on_next_modify_exit = ExchangeOrderRejectedError("venue reject")
    engine.sync(BAR_TS + 60_000)  # must not raise
    assert len(b.modify_exit_calls) == 1
    assert engine.active_intents[key].tp_price == 51_000.0
    assert "L1" in engine.active_intents
    assert b.close_calls == []

    # Same refused levels: no re-send.
    engine.sync(BAR_TS + 120_000)
    assert len(b.modify_exit_calls) == 1

    # Retuned levels: the amend goes out and lands.
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", limit=53_000.0)
    engine.sync(BAR_TS + 180_000)
    assert len(b.modify_exit_calls) == 2
    assert engine.active_intents[key].tp_price == 53_000.0
    assert not engine.quarantined


def __test_exit_modify_reject_with_the_old_legs_still_listed_keeps_them__():
    """Software legs the venue still lists after a refused amend stay in charge."""
    b = MockBroker()
    engine, pos = _mk_engine(b)
    key = _open_long_with_tp(b, engine, pos)
    old_leg_id = engine.order_mapping[key][0]
    b.open_orders = [_resting_leg(
        _fill_event('sell', 1.0, 0.0, pine_id="L1-X", xchg_id=old_leg_id).order,
        qty=1.0, price=51_000.0,
    )]

    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", limit=52_000.0)
    b.raise_on_next_modify_exit = ExchangeOrderRejectedError("venue reject")
    n_exits = len(b.exit_calls)
    engine.sync(BAR_TS + 60_000)  # must not raise

    assert len(b.exit_calls) == n_exits
    assert engine.active_intents[key].tp_price == 51_000.0
    assert engine.order_mapping[key] == [old_leg_id]
    assert b.close_calls == []


def __test_exit_modify_reject_on_a_position_attached_bracket_keeps_it__():
    """A refused amend of a bracket set on the position leaves it armed.

    No open order lists such a bracket (``bracket:`` refs), so the venue
    read cannot be the proof; the refused amend changed nothing on the
    position.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    key = _open_long_with_tp(b, engine, pos)
    engine._order_mapping[key] = ["bracket:1"]  # noqa
    b.open_orders = []

    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", limit=52_000.0)
    b.raise_on_next_modify_exit = ExchangeOrderRejectedError("venue reject")
    n_exits = len(b.exit_calls)
    engine.sync(BAR_TS + 60_000)  # must not raise

    assert len(b.exit_calls) == n_exits
    assert engine.active_intents[key].tp_price == 51_000.0
    assert engine.order_mapping[key] == ["bracket:1"]


def __test_exit_modify_reject_with_the_old_legs_gone_redispatches_fresh__():
    """A refused amend that already tore the old legs down re-arms the exit fresh.

    The venue lists none of the previous legs, so the parent is unprotected:
    the replacement goes out as a new dispatch and pins; a refusal of that
    dispatch too flattens the parent defensively and quarantines.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    key = _open_long_with_tp(b, engine, pos)
    b.open_orders = []

    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", limit=52_000.0)
    b.raise_on_next_modify_exit = ExchangeOrderRejectedError("venue reject")
    n_exits = len(b.exit_calls)
    engine.sync(BAR_TS + 60_000)  # must not raise
    assert len(b.exit_calls) == n_exits + 1
    assert engine.active_intents[key].tp_price == 52_000.0
    assert b.close_calls == []
    assert not engine.quarantined

    # The same shape with the fresh dispatch refused as well: defensive close.
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", limit=53_000.0)
    b.raise_on_next_modify_exit = ExchangeOrderRejectedError("venue reject")
    b.raise_on_next_exit = ExchangeOrderRejectedError("venue reject")
    engine.sync(BAR_TS + 120_000)  # must not raise
    assert len(b.exit_calls) == n_exits + 2
    assert key not in engine.active_intents
    assert len(b.close_calls) == 1
    assert b.close_calls[0].intent.synthetic_kind == 'defensive_close'
    assert "L1" in engine.pending_defensive_close
    assert engine.quarantined


def _native_bracket_long_with_stop(stop: float) -> tuple[MockBroker, OrderSyncEngine,
                                                          BrokerPosition, str]:
    """A long whose stop rests on the position as a native bracket (the old level stays armed)."""
    b = MockBroker()
    b.capabilities = ExchangeCapabilities(
        short_selling=CapabilityLevel.NATIVE, tp_sl_bracket=CapabilityLevel.NATIVE,
    )
    engine, pos = _mk_engine(b)
    pos.entry_orders["L1"] = _entry_order("L1", 1.0)
    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", stop=stop)
    engine.sync(BAR_TS)
    engine._route_event(  # type: ignore[attr-defined]
        _fill_event('buy', 1.0, 50_000.0, pine_id="L1"))
    assert any(trade.entry_id == "L1" for trade in pos.open_trades)
    return b, engine, pos, f"L1-X{INTENT_KEY_SEP}L1"


def __test_an_exit_amend_refused_over_a_level_the_market_crossed_closes_at_market__():
    """A crossed level is Pine's immediate exit on the amend path too.

    The script tightens the stop to a level the market already trades below;
    the venue refuses the amend and the old stop is still armed. Keeping the
    old stop would leave the bot holding a position its own stop already
    closed: the parent is closed at market, with no entry block, and the
    refused spec is not parked.
    """
    b, engine, pos, key = _native_bracket_long_with_stop(49_000.0)

    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", stop=49_500.0)
    b.raise_on_next_modify_exit = ExchangeOrderRejectedError("venue reject")
    engine.sync(BAR_TS + 60_000, last_price=49_400.0)  # must not raise

    assert len(b.modify_exit_calls) == 1
    assert len(b.close_calls) == 1
    close = b.close_calls[0].intent
    assert isinstance(close, CloseIntent) and close.synthetic_kind == 'defensive_close'
    assert close.side == 'sell' and close.qty == 1.0
    assert "L1" in engine.pending_defensive_close
    assert key not in engine._rejected_exit_modifies  # noqa: SLF001
    assert not engine.quarantined


def __test_an_exit_amend_refusal_flagged_level_crossed_closes_at_market__():
    """The venue's own crossed verdict needs no price of ours."""
    b, engine, pos, key = _native_bracket_long_with_stop(49_000.0)

    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", stop=49_500.0)
    b.raise_on_next_modify_exit = ExchangeOrderRejectedError(
        "trigger price crossed", level_crossed=True)
    engine.sync(BAR_TS + 60_000)

    assert len(b.close_calls) == 1
    assert key not in engine._rejected_exit_modifies  # noqa: SLF001
    assert not engine.quarantined


def __test_an_exit_amend_refused_short_of_the_market_keeps_the_old_stop__():
    """Not crossed: the old stop stays in charge and the refused spec is parked."""
    b, engine, pos, key = _native_bracket_long_with_stop(49_000.0)

    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", stop=49_500.0)
    b.raise_on_next_modify_exit = ExchangeOrderRejectedError("venue reject")
    engine.sync(BAR_TS + 60_000, last_price=49_800.0)

    assert b.close_calls == []
    assert key in engine._rejected_exit_modifies  # noqa: SLF001
    assert engine.active_intents[key].sl_price == 49_000.0
    assert not engine.quarantined


@pytest.mark.parametrize("last_price", [49_400.0, 49_800.0],
                         ids=["level-beyond-the-last-close", "level-short-of-it"])
def __test_an_exit_amend_declined_by_a_closed_market_keeps_the_old_stop_and_retries__(
        last_price: float):
    """A session pause changes nothing on the venue, so no level counts as crossed.

    The old stop stays armed, nothing is closed, the run never halts, and the
    amend is not parked: it goes out again on a later sync.
    """
    b, engine, pos, key = _native_bracket_long_with_stop(49_000.0)

    pos.exit_orders[("L1-X", "L1")] = _exit_order("L1", 1.0, "L1-X", stop=49_500.0)
    b.raise_on_next_modify_exit = MarketClosedError("market closed")
    b.raise_on_next_close = MarketClosedError("market closed")
    engine.sync(BAR_TS + 60_000, last_price=last_price)

    assert not engine.quarantined
    assert b.close_calls == []
    assert key not in engine._rejected_exit_modifies  # noqa: SLF001
    assert engine.active_intents[key].sl_price == 49_000.0
    assert not engine.quarantined

    engine.sync(BAR_TS + 120_000, last_price=last_price)
    assert len(b.modify_exit_calls) == 2, "re-sent once the market reopens"
    assert engine.active_intents[key].sl_price == 49_500.0
