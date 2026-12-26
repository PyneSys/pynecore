"""
Reconcile protection coverage: a take-profit the venue dropped is put back
"""
from collections.abc import Callable
from dataclasses import dataclass, replace

import pytest

from pynecore.core.broker.exceptions import OrderDispositionUnknownError
from pynecore.core.broker.models import (
    CANCEL_REASON_VENUE_REDUCE_ONLY,
    ExchangeOrder,
    ExchangePosition,
    ExitIntent,
    LegType,
    QuarantineKind,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.sync_engine import OrderSyncEngine

from ._harness import (
    BAR_TS,
    SYMBOL,
    MockBroker,
    _entry_order,
    _exit_order,
    _fill_event,
    _mk_engine,
    _resting_leg,
)

TP, SL = 110.0, 90.0
KEYS = {entry: f"{entry}-X{chr(0)}{entry}" for entry in ("L1", "L2")}


@dataclass
class _Pyramid:
    broker: MockBroker
    engine: OrderSyncEngine
    position: BrokerPosition
    bar: int = 2

    def rest(self, *, without: tuple[str, str] | None = None) -> None:
        """The venue lists both legs of both exits, except ``without`` (entry, leg)."""
        template = self.broker._mk_order(self.broker.exit_calls[0], 't')
        self.broker.open_orders = [
            _resting_leg(replace(template, id=order_id, side="sell"), qty=1.0,
                         price=TP if leg == "tp" else None, stop=SL if leg == "sl" else None)
            for entry, key in KEYS.items()
            for leg, order_id in zip(("tp", "sl"), self.engine.order_mapping[key])
            if (entry, leg) != without]

    def step(self, passes: int = 2) -> list[tuple[str, str]]:
        """Reconcile ``passes`` times and sync a bar; the exits cancelled and sent."""
        cancels, exits = len(self.broker.cancel_calls), len(self.broker.exit_calls)
        for _ in range(passes):
            self.engine.reconcile()
        self.bar += 1
        self.engine.sync(BAR_TS + self.bar * 60_000)
        return ([("cancel", call.intent.from_entry)
                 for call in self.broker.cancel_calls[cancels:]]
                + [("exit", call.intent.from_entry) for call in self.broker.exit_calls[exits:]])


def _pyramid(store_ctx=None, **exit_levels) -> _Pyramid:
    broker = MockBroker(two_leg_exits=True)
    engine, position = _mk_engine(broker, mintick=0.01, store_ctx=store_ctx)
    engine._fill_report_grace_s = lambda: 0.0  # type: ignore[method-assign]
    for bar, entry in enumerate(KEYS, start=1):
        position.entry_orders[entry] = _entry_order(entry, 1.0)
        position.exit_orders[(f"{entry}-X", entry)] = _exit_order(
            entry, -1.0, f"{entry}-X", **({"limit": TP, "stop": SL} | exit_levels))
        engine.sync(BAR_TS + bar * 60_000)
        engine._route_event(_fill_event(  # type: ignore[attr-defined]
            'buy', 1.0, 100.0, pine_id=entry, xchg_id=f"xchg-{entry}"))
    broker.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=2.0, entry_price=100.0, unrealized_pnl=0.0,
        liquidation_price=None, leverage=1.0, margin_mode="cross")
    return _Pyramid(broker, engine, position)


def __test_a_target_the_venue_dropped_comes_back_with_its_stop_in_one_sync__():
    """The exit left with its stop alone gets a full bracket; its sibling is not touched."""
    book = _pyramid()
    book.engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 1.0, TP, pine_id="L1-X", leg=LegType.TAKE_PROFIT,
                    xchg_id=book.engine.order_mapping[KEYS["L1"]][0],
                    event_type='cancelled', filled_qty=0.0),
        from_entry="L1", fill_qty=None, fill_price=None,
        cancel_reason=CANCEL_REASON_VENUE_REDUCE_ONLY))
    (stop,) = book.engine.order_mapping[KEYS["L1"]]
    template = book.broker._mk_order(book.broker.exit_calls[0], 't')
    tp, sl = book.engine.order_mapping[KEYS["L2"]]
    book.broker.open_orders = [
        _resting_leg(replace(template, id=stop, side="sell"), qty=1.0, stop=SL),
        _resting_leg(replace(template, id=tp, side="sell"), qty=1.0, price=TP),
        _resting_leg(replace(template, id=sl, side="sell"), qty=1.0, stop=SL)]
    dropped = book.broker.exit_calls[0]

    assert book.step(passes=1) == [], "one look may have missed a fresh leg"
    assert book.step(passes=1) == [("cancel", "L1"), ("exit", "L1")]

    rearmed = book.broker.exit_calls[-1]
    assert isinstance(rearmed.intent, ExitIntent)
    assert (rearmed.intent.tp_price, rearmed.intent.sl_price) == (TP, SL)
    assert rearmed.client_order_id('t') != dropped.client_order_id('t')
    assert len(book.engine.order_mapping[KEYS["L1"]]) == 2
    book.rest()
    assert book.step() == []


def __test_a_target_the_venue_keeps_dropping_is_not_sent_in_a_loop__():
    """While the open trades are unchanged a second drop leaves the live stop alone."""
    book = _pyramid()
    book.rest(without=("L1", "tp"))
    assert book.step() == [("cancel", "L1"), ("exit", "L1")]

    book.rest(without=("L1", "tp"))
    assert book.step() == [] and book.step() == []

    book.engine._route_event(replace(  # type: ignore[attr-defined]
        _fill_event('sell', 0.5, TP, pine_id="L2-X", leg=LegType.TAKE_PROFIT,
                    xchg_id=book.engine.order_mapping[KEYS["L2"]][0],
                    event_type='partial', filled_qty=0.5), from_entry="L2"))
    assert book.broker.position is not None
    book.broker.position = replace(book.broker.position, size=1.5)
    book.rest(without=("L1", "tp"))
    assert ("exit", "L1") in book.step(), "another position is another case"


def _quarantined(book: _Pyramid) -> None:
    book.engine.record_quarantine("the operator moved a level",
                                  kind=QuarantineKind.EXTERNAL_INTERVENTION)


def _queued_fill(book: _Pyramid) -> None:
    """The target filled after the drain of each pass, so it is off the venue's list."""
    fill = replace(
        _fill_event('sell', 0.25, TP, pine_id="L1-X", leg=LegType.TAKE_PROFIT,
                    xchg_id=book.engine.order_mapping[KEYS["L1"]][0], event_type='partial',
                    filled_qty=0.25), from_entry="L1")
    orders: list[ExchangeOrder] = list(book.broker.open_orders)

    async def _fills_during_the_read(symbol=None):
        del symbol
        book.engine.on_order_event(replace(fill, fill_id=f"f{book.engine._event_queue.qsize()}"))
        return orders

    book.broker.get_open_orders = _fills_during_the_read  # type: ignore[method-assign]


@pytest.mark.parametrize("holds", [_quarantined, _queued_fill])
def __test_a_missing_target_is_left_while_something_else_decides_it__(
        holds: Callable[[_Pyramid], None]) -> None:
    """A quarantine and an unbooked fill of the parent keep the lone stop where it is."""
    book = _pyramid()
    book.rest(without=("L1", "tp"))
    holds(book)

    assert book.step() == []


def __test_a_missing_target_waits_for_the_verdict_on_its_live_row__(tmp_path):
    """The journal still holds the target live: somebody may have removed it on purpose."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(strategy_id="t048", symbol=SYMBOL, timeframe="1",
                        account_id="testbroker-demo", label=None), script_source="src")
        book = _pyramid(ctx)
        ctx.upsert_order(
            "tp-L1", symbol=SYMBOL, side="sell", qty=1.0, state="confirmed",
            intent_key=KEYS["L1"], exchange_order_id=book.engine.order_mapping[KEYS["L1"]][0],
            from_entry="L1", pine_entry_id="L1-X", extras={})
        book.rest(without=("L1", "tp"))
        assert book.step(passes=3) == []

        ctx.close_order("tp-L1")
        assert book.step() == [("cancel", "L1"), ("exit", "L1")]
        assert [event["tp_price"] for event
                in ctx.iter_events_by_kind_since("target_coverage_rearm", 0)] == [TP]


def __test_a_close_of_the_parent_is_not_crossed_by_a_fresh_bracket__():
    """The bar that closes the entry leaves its lone stop to the close."""
    book = _pyramid()
    book.rest(without=("L1", "tp"))
    book.engine.reconcile()
    book.engine.reconcile()
    close_id = "Close entry(s) order L1"
    book.position.exit_orders[(close_id, "L1")] = _exit_order("L1", -1.0, close_id)

    assert ("exit", "L1") not in book.step(passes=0)
    assert len(book.broker.close_calls) == 1


def __test_an_exit_that_declares_no_target_is_complete_with_its_stop__():
    """A stop-only exit rests one leg by design."""
    book = _pyramid(limit=None)
    template = book.broker._mk_order(book.broker.exit_calls[0], 's')
    book.broker.open_orders = [
        _resting_leg(replace(template, id=order_id, side="sell"), qty=1.0, stop=SL)
        for key in KEYS.values() for order_id in book.engine.order_mapping[key]]

    assert book.step() == []


def __test_an_unknown_answer_to_the_re_arm_is_parked_not_repeated__():
    """A re-arm without an answer waits for the verification like any dispatch."""
    book = _pyramid()
    book.rest(without=("L1", "tp"))
    book.broker.raise_on_next_exit = OrderDispositionUnknownError(
        "timeout", client_order_id="rearm")

    assert book.step() == [("cancel", "L1"), ("exit", "L1")]
    assert KEYS["L1"] in book.engine.active_intents
    assert book.step(passes=1) == []
