"""
@pyne

A security method dispatched through a parameter gets a context per call site
"""
from pynecore.lib import array, close, open, plot, request, script, syminfo, timeframe
from pynecore.core.pine_method import method, method_call


@script.indicator(title="Method Call Instances", shorttitle="MCI")
def main():
    @method
    def get(x: float, n: int):
        return request.security(syminfo.tickerid, timeframe.period, close) + x * 0 + n * 0

    def h(p):
        return method_call(get, p, 0)

    values = array.from_items(close, open)
    plot(get(close, 1), "direct")
    plot(h(close), "through")
    plot(h(values), "builtin")


def __test_method_called_directly_and_through_a_parameter_runs__(runner, log):
    """A method called directly and dispatched on a scalar and an array parameter runs.

    TV probe p7 (CAPITALCOM:EURUSD 30, 2026-12-09) stopped the run on its first bar
    (R0054): the direct call and the ``method_call(get, p, 0)`` of ``h(close)`` shared one
    chart-feed context, written twice a bar. Each call site now has its own context, and the clone
    ``h(values)`` dispatches to still finds the array's builtin ``get`` by the method's
    Pine name, as TradingView runs ``array.get`` there.
    """
    import os
    from pynecore.types.ohlcv import OHLCV

    os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
    chart = [OHLCV(timestamp=1_735_689_600_000 + i * 1_800_000, open=100.0 + i,
                   high=101.0 + i, low=99.0 + i, close=100.5 + i, volume=1.0)
             for i in range(30)]
    rows = [dict(pv) for _candle, pv in runner(chart, last_bar_index=len(chart) - 1).run_iter()]

    closes = [bar.close for bar in chart]
    assert [row["direct"] for row in rows] == closes
    assert [row["through"] for row in rows] == closes
    assert [row["builtin"] for row in rows] == closes
    log.info("three call sites, three contexts, the array path on the builtin get")
