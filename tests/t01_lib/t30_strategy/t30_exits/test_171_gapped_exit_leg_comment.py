"""
@pyne

An exit the open gaps through carries the comment of the leg that triggered

``comment_loss``, ``comment_profit`` and ``comment_trailing`` take over ``comment`` at the bar open
as they do inside the bar.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), 2477 of 2477 cycles with stops and limits
and 2477 of 2477 with trailing exits.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Gapped Exit Leg Comment",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(trail=input.bool(False, "Trail")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 1)
    if bar_index == 2:
        if trail:
            strategy.exit('X', 'E', trail_price=99.0, trail_offset=0, comment='any', comment_trailing='trailed')
        else:
            strategy.exit('X', 'E', stop=99.0, limit=101.0, comment='any', comment_profit='won',
                          comment_loss='lost')


def __test_helper_run(runner, rows, **inputs):
    """Run ``main`` over ``(open, high, low, close)`` rows and return the closed trades."""
    bars = [OHLCV(timestamp=1704067200000 + i * 1800000, open=o, high=h, low=lo, close=c, volume=10.0)
            for i, (o, h, lo, c) in enumerate(rows)]
    trades = []
    for _candle, _plot, new_closed in runner(bars, inputs=inputs).run_iter():
        trades.extend(new_closed)
    return [(t.entry_id, t.exit_comment) for t in trades]


def __test_helper_flat(price, count):
    """``count`` bars that do not move off ``price``."""
    return [(price, price, price, price)] * count


@pytest.mark.parametrize('trail, price, expected', [
    pytest.param(False, 98.0, 'lost', id='stop'),
    pytest.param(False, 102.0, 'won', id='limit'),
    pytest.param(True, 98.0, 'trailed', id='trailing'),
])
def __test_gapped_leg_uses_its_own_comment__(runner, trail, price, expected):
    """
    The exit filled at the open reports the comment of the triggered leg, not the common one.
    """
    rows = [*__test_helper_flat(100.0, 3), *__test_helper_flat(price, 2)]
    assert __test_helper_run(runner, rows, trail=trail) == [('E', expected)]
