"""
@pyne

An oca.reduce fill spares the stops triggered with it and re-queues what it cuts

Stops of one group triggered at the same instant all keep their quantity, limits are cut
by each other's fill. An order a fill has cut moves behind the orders resting on its level.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): 6096 shared-level events of
two exits and 5389 of two ``strategy.order`` calls in one group, bar-open gaps included.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "OCA Reduce Batch",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(case=input.string("stops", "Case")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 10)
    if bar_index == 1:
        if case == "stops":
            strategy.order('A', strategy.short, 1, stop=95.0, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.order('B', strategy.short, 2, stop=95.0, oca_name='G', oca_type=strategy.oca.reduce)
        elif case == "limits":
            strategy.order('A', strategy.short, 1, limit=105.0, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.order('B', strategy.short, 2, limit=105.0, oca_name='G', oca_type=strategy.oca.reduce)
        elif case == "requeue_exit":
            strategy.exit('A', 'E', qty=4, stop=95.0, oca_name='G')
            strategy.order('B', strategy.short, 2, stop=95.0)
            strategy.order('C', strategy.short, 1, stop=98.0, oca_name='G', oca_type=strategy.oca.reduce)
        elif case == "cancel":
            strategy.order('A', strategy.short, 1, stop=95.0, oca_name='G', oca_type=strategy.oca.cancel)
            strategy.order('B', strategy.short, 2, stop=95.0, oca_name='G', oca_type=strategy.oca.cancel)
        else:
            strategy.order('A', strategy.short, 4, stop=95.0, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.order('B', strategy.short, 2, stop=95.0)
            strategy.order('C', strategy.short, 1, stop=98.0, oca_name='G', oca_type=strategy.oca.reduce)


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


@pytest.mark.parametrize('case, path, expected', [
    pytest.param('stops', [(100.0, 100.0, 94.0, 94.0)], [('A', 1.0), ('B', 2.0)], id='stops'),
    pytest.param('stops', [(94.0, 94.0, 94.0, 94.0)], [('A', 1.0), ('B', 2.0)], id='stops_at_gap'),
    pytest.param('limits', [(100.0, 106.0, 100.0, 100.0)], [('A', 1.0), ('B', 1.0)], id='limits'),
    pytest.param('limits', [(106.0, 106.0, 106.0, 106.0)], [('A', 1.0), ('B', 1.0)],
                 id='limits_at_gap'),
    pytest.param('requeue', [(100.0, 100.0, 97.0, 97.0), (97.0, 97.0, 94.0, 94.0)],
                 [('C', 1.0), ('B', 2.0), ('A', 3.0)], id='cut_order_requeues'),
    pytest.param('requeue_exit', [(100.0, 100.0, 97.0, 97.0), (97.0, 97.0, 94.0, 94.0)],
                 [('C', 1.0), ('B', 2.0), ('A', 3.0)], id='cut_exit_requeues'),
    pytest.param('cancel', [(100.0, 100.0, 94.0, 94.0)], [('A', 1.0)], id='cancel_stops'),
])
def __test_reduce_group_batch__(runner, case, path, expected):
    """
    Stops of 1 and 2 on one level sell 1 and 2, limits 1 and 1, and a cut order fills last.

    In an oca.cancel group the first stop cancels the second at once.
    """
    last = path[-1][3]
    rows = [*__test_helper_flat(100.0, 2), *path, *__test_helper_flat(last, 1)]
    trades = __test_helper_run(runner, rows, case=case)
    assert [(t.exit_id, abs(t.size)) for t in trades] == expected
