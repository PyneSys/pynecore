"""
@pyne

Stops of one reduce group the close triggers together all fill whole

Under ``process_orders_on_close`` the close pass is one instant: a stop filling in it reduces no
other stop triggered by the same close, while a limit is reduced as usual.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), two orders of an ``oca.reduce``
group on one level, issued beyond the close.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "OCA Reduce Close Pass",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
    process_orders_on_close=True,
)
def main(stops=input.bool(True, "Stops")):
    if bar_index == 1:
        if stops:
            strategy.order('A', strategy.long, 0.5, stop=95.0, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.order('C', strategy.long, 2, stop=95.0, oca_name='G', oca_type=strategy.oca.reduce)
        else:
            strategy.order('A', strategy.long, 0.5, limit=105.0, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.order('C', strategy.long, 2, limit=105.0, oca_name='G', oca_type=strategy.oca.reduce)
    if bar_index == 2:
        strategy.close_all()


@pytest.mark.parametrize('stops, expected', [
    pytest.param(True, [('A', 0.5), ('C', 2.0)], id='stops'),
    pytest.param(False, [('A', 0.5), ('C', 1.5)], id='limits'),
])
def __test_close_pass_reduces_limits_only__(runner, stops, expected):
    """
    A of 0.5 and C of 2 fill at one close: C keeps its 2 as a stop and loses 0.5 as a limit.
    """
    bars = [OHLCV(timestamp=1704067200000 + i * 1800000, open=100.0, high=100.0, low=100.0, close=100.0,
                  volume=10.0) for i in range(4)]
    trades = []
    for _candle, _plot, new_closed in runner(bars, inputs={'stops': stops}).run_iter():
        trades.extend(new_closed)
    assert [(t.entry_id, abs(t.size)) for t in trades] == expected
