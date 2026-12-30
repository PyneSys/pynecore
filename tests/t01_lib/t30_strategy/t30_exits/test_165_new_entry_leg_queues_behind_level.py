"""
@pyne

A leg an entry's fill triggers at once queues behind the orders resting on that level

A stop entry and the target of an open position share one price. The entry fills first, being the
older order; its own exit is already beyond its level, but the resting target goes before it.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), 2250 of 2250 cycles.
"""
from pynecore.lib import bar_index, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "New Entry Leg Queues Behind Level",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main():
    if bar_index == 0:
        strategy.order('T', strategy.long, 1)
    if bar_index == 1:
        strategy.order('E', strategy.long, 2, stop=110.0)
        strategy.exit('XE', 'E', limit=108.0)
        strategy.exit('XT', 'T', limit=110.0)


def __test_helper_run(runner, rows, **inputs):
    """Run ``main`` over ``(open, high, low, close)`` rows and return the closed trades."""
    bars = [OHLCV(timestamp=1704067200000 + i * 1800000, open=o, high=h, low=lo, close=c, volume=10.0)
            for i, (o, h, lo, c) in enumerate(rows)]
    trades = []
    for _candle, _plot, new_closed in runner(bars, inputs=inputs).run_iter():
        trades.extend(new_closed)
    return trades


def __test_helper_flat(price, count):
    """``count`` bars that do not move off ``price``."""
    return [(price, price, price, price)] * count


def __test_resting_target_fills_before_the_new_entry_leg__(runner):
    """
    At 110 the target of T closes T; the exit of E, triggered by E's own fill, closes E.
    """
    rows = [*__test_helper_flat(100.0, 2), (100.0, 111.0, 100.0, 111.0), *__test_helper_flat(111.0, 1)]
    trades = __test_helper_run(runner, rows)
    assert [(t.entry_id, t.exit_id, abs(t.size), round(t.exit_price, 5)) for t in trades] == [
        ('T', 'XT', 1.0, 110.0), ('E', 'XE', 2.0, 110.0)]
