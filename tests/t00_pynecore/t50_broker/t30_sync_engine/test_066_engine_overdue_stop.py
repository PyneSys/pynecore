"""
A stop the market trades through without firing it closes the position

A resting stop passes every coverage check, but it protects nothing when the
venue armed it for the opposite move (bybit-spot cycle 639: the stop-loss of a
long rested above the market while the price kept falling).
"""
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import pytest

from pynecore.core.broker import sync_engine
from pynecore.core.broker.models import (
    INTENT_KEY_SEP,
    CancelDispositionOutcome,
    CloseIntent,
    ExchangePosition,
    LegType,
    OrderEvent,
    QuarantineKind,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import STOP_OVERDUE_S, OrderSyncEngine

from ._harness import (
    BAR_TS,
    SYMBOL,
    MockBroker,
    _exit_order,
    _fill_event,
    _mk_engine,
    _open_long,
    _resting_leg,
)

KEY = f"L-X{INTENT_KEY_SEP}L"
TP, SL = 51_000.0, 49_000.0
THROUGH, ABOVE = 48_900.0, 49_500.0


@dataclass
class _OutcomeBroker(MockBroker):
    """Classifies its cancels, as a plugin that overrides the outcome contract does."""
    outcome: CancelDispositionOutcome = CancelDispositionOutcome.CANCEL_CONFIRMED
    outcome_calls: list = field(default_factory=list)

    async def execute_cancel_with_outcome(self, envelope):
        self.outcome_calls.append(envelope)
        return self.outcome


@dataclass
class _Bot:
    broker: _OutcomeBroker
    engine: OrderSyncEngine
    position: BrokerPosition
    clock: SimpleNamespace
    bar: int = 1

    def sync(self, price: float) -> None:
        self.bar += 1
        self.engine.sync(BAR_TS + self.bar * 60_000, last_price=price)

    def wait(self, seconds: float) -> None:
        """Let the time pass with a reconcile pass on both ends."""
        self.engine.reconcile()
        self.clock.now += seconds
        self.engine.reconcile()

    @property
    def closes(self) -> list[CloseIntent]:
        return [call.intent for call in self.broker.close_calls]


def _bot(monkeypatch, outcome=CancelDispositionOutcome.CANCEL_CONFIRMED,
         *, placed_at: float = 50_000.0, stop_leg: float = SL, **levels) -> _Bot:
    """A long with its bracket resting, placed while the last price was ``placed_at``."""
    broker = _OutcomeBroker(two_leg_exits=True, outcome=outcome)
    engine, position = _mk_engine(broker)
    engine._fill_report_grace_s = lambda: 0.0  # type: ignore[method-assign]
    clock = SimpleNamespace(now=1_000.0)
    monkeypatch.setattr(sync_engine.time, 'monotonic', lambda: clock.now)
    _open_long(broker, engine, position)
    position.exit_orders[("L-X", "L")] = _exit_order(
        "L", -1.0, "L-X", **({"limit": TP, "stop": SL} | levels))
    engine.sync(BAR_TS + 60_000, last_price=placed_at)
    target, stop = engine.order_mapping[KEY]
    template = replace(broker._mk_order(broker.exit_calls[0], 't'), side="sell")
    broker.open_orders = [
        _resting_leg(replace(template, id=target), qty=1.0, price=TP),
        _resting_leg(replace(template, id=stop), qty=1.0, stop=stop_leg)]
    broker.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1.0, entry_price=50_000.0, unrealized_pnl=0.0,
        liquidation_price=None, leverage=1.0, margin_mode="cross")
    engine.reconcile()
    return _Bot(broker, engine, position, clock)


def __test_a_stop_the_market_passed_without_firing_closes_the_position__(monkeypatch):
    """The dead stop and its target are cancelled, then the parent is sold at market."""
    bot = _bot(monkeypatch)
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S)
    assert bot.closes == []
    bot.sync(THROUGH)

    assert len(bot.broker.outcome_calls) == 1
    (close,) = bot.closes
    assert (close.side, close.qty) == ("sell", 1.0)
    assert KEY not in bot.engine.order_mapping
    assert not bot.engine.quarantined


def __test_a_plugin_without_cancel_outcomes_gets_the_same_close__(monkeypatch):
    """An unclassified cancel falls back to the plain one and the close still goes out."""
    bot = _bot(monkeypatch, CancelDispositionOutcome.UNKNOWN)
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S)
    bot.sync(THROUGH)

    assert len(bot.broker.cancel_calls) == 1
    assert len(bot.closes) == 1


@pytest.mark.parametrize("outcome", [CancelDispositionOutcome.ALREADY_FILLED,
                                     CancelDispositionOutcome.FILLED_AND_CLOSED])
def __test_a_stop_that_fills_during_its_cancel_is_not_sold_twice__(monkeypatch, outcome):
    """A leg that filled after all has closed the parent: no market close follows."""
    bot = _bot(monkeypatch, outcome)
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S)
    bot.sync(THROUGH)

    assert len(bot.broker.outcome_calls) == 1
    assert bot.closes == []
    assert KEY in bot.engine.order_mapping, "the fill still has to find its exit"


def __test_a_cancel_that_did_not_land_sends_no_close__(monkeypatch):
    """While the old legs may still rest, nothing is sold beside them."""
    bot = _bot(monkeypatch, CancelDispositionOutcome.UNKNOWN)
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S)
    bot.broker.false_on_next_cancel = True
    bot.sync(THROUGH)

    assert bot.closes == []


def _too_early(bot: _Bot) -> None:
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S - 1.0)
    bot.sync(THROUGH)


def _came_back(bot: _Bot) -> None:
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S - 1.0)
    bot.sync(ABOVE)
    bot.wait(1.0)
    bot.sync(THROUGH)
    bot.wait(1.0)
    bot.sync(THROUGH)


def _back_at_the_close(bot: _Bot) -> None:
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S)
    bot.sync(ABOVE)


def _stop_moved(bot: _Bot) -> None:
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S - 1.0)
    target, stop = bot.broker.open_orders
    bot.broker.open_orders = [target, replace(stop, stop_price=SL - 50.0)]
    bot.wait(1.0)
    bot.sync(THROUGH)


def _quarantined(bot: _Bot) -> None:
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S)
    bot.engine.record_quarantine("the operator moved a level",
                                 kind=QuarantineKind.EXTERNAL_INTERVENTION)
    bot.sync(THROUGH)


def _stop_fill(bot: _Bot) -> OrderEvent:
    return replace(_fill_event('sell', 1.0, SL, pine_id="L-X", leg=LegType.STOP_LOSS,
                               xchg_id=bot.engine.order_mapping[KEY][1]), from_entry="L")


def _fill_before_the_sync(bot: _Bot) -> None:
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S)
    bot.engine.on_order_event(_stop_fill(bot))
    bot.sync(THROUGH)


def _fill_during_the_sync(bot: _Bot) -> None:
    """The fill arrives after the sync booked its events, before the close is decided."""
    bot.sync(THROUGH)
    bot.wait(STOP_OVERDUE_S)
    fill = _stop_fill(bot)
    bot.engine._rearm_exits_without_target = (  # type: ignore[method-assign]
        lambda: bot.engine.on_order_event(fill))
    bot.sync(THROUGH)


@pytest.mark.parametrize("course", [
    _too_early, _came_back, _back_at_the_close, _stop_moved, _quarantined,
    _fill_before_the_sync, _fill_during_the_sync])
def __test_a_stop_that_may_still_work_is_left_alone__(
        monkeypatch, course: Callable[[_Bot], None]) -> None:
    """No close before the stop is proven dead, nor when something else decides it."""
    bot = _bot(monkeypatch)
    course(bot)

    assert bot.broker.outcome_calls == []
    assert bot.closes == []


def __test_a_price_older_than_the_stop_does_not_count_against_it__(monkeypatch):
    """A stop placed after the last close is judged from the next price on."""
    bot = _bot(monkeypatch, placed_at=THROUGH)
    bot.wait(STOP_OVERDUE_S)
    bot.sync(THROUGH)
    assert bot.closes == [], "the market may just have reached it"

    bot.wait(STOP_OVERDUE_S)
    bot.sync(THROUGH)
    assert len(bot.closes) == 1


def __test_a_target_resting_as_a_trigger_order_is_no_dead_stop__(monkeypatch):
    """A venue may hold the take-profit as a trigger: below it, a long is in order."""
    bot = _bot(monkeypatch, stop_leg=TP)
    bot.sync(50_000.0)
    bot.wait(STOP_OVERDUE_S)
    bot.sync(50_000.0)

    assert bot.broker.outcome_calls == []
    assert bot.closes == []
