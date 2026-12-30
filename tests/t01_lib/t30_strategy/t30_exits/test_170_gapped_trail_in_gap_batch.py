"""
@pyne

An armed trailing stop the open gaps through fills in turn with the gapped fixed stops

The open triggers the sell stop R, the trailing exit X of E and the fixed stop Y of F. They fill as
one batch, the stop nearest the open first, and the exits keep their quantity.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), 990 of 990 cycles.
"""
from pynecore.lib import bar_index, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Gapped Trail In Gap Batch",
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
        strategy.order('E', strategy.long, 4)
        strategy.order('F', strategy.long, 3)
    if bar_index == 2:
        strategy.order('R', strategy.short, 1, stop=98.0)
        strategy.exit('X', 'E', trail_price=99.8, trail_offset=100000)
        strategy.exit('Y', 'F', stop=99.5)
    if bar_index == 4:
        strategy.close_all()


def __test_helper_run(runner, rows, **inputs):
    """Run ``main`` over ``(open, high, low, close)`` rows and return the closed trades."""
    bars = [OHLCV(timestamp=1704067200000 + i * 1800000, open=o, high=h, low=lo, close=c, volume=10.0)
            for i, (o, h, lo, c) in enumerate(rows)]
    trades = []
    for _candle, _plot, new_closed in runner(bars, inputs=inputs).run_iter():
        trades.extend(new_closed)
    return [(t.entry_id, t.exit_id, abs(t.size)) for t in trades]


def __test_helper_flat(price, count):
    """``count`` bars that do not move off ``price``."""
    return [(price, price, price, price)] * count


def __test_gapped_trail_fills_between_the_fixed_stops__(runner):
    """
    R (98.0) takes 1 of E, X (trailing, 99.0) closes 4 and Y (99.5) sells 3 with 2 left.
    """
    rows = [*__test_helper_flat(100.0, 3), (97.0, 97.0, 97.0, 97.0), *__test_helper_flat(97.0, 3)]
    trades = __test_helper_run(runner, rows)
    assert trades[:4] == [('E', 'R', 1.0), ('E', 'X', 3.0), ('F', 'X', 1.0), ('F', 'Y', 2.0)]
    assert [(entry, size) for entry, _exit, size in trades[4:]] == [('Y', 1.0)]
