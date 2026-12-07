"""
@pyne

``math.sum()`` and the builtins on its machine skip an infinite source like an na one
"""
from pynecore.lib import script, close, bar_index, math, ta, plot


@script.indicator(title="Math Sum Infinity", shorttitle="math_sum_infinity")
def main():
    # ``1 / 0`` and ``-1 / 0`` are +inf and -inf at runtime. Pine's na() calls both na,
    # and so does the rolling-sum machine: the bar stores nothing, and every builtin
    # on the machine reports its standing value
    z = close - close
    k = bar_index % 11
    x = 1 / z if k == 3 else -1 / z if k == 7 else k * 1.0
    plot(math.sum(x, 3), "sum3")
    plot(ta.sma(x, 3), "sma3")
    plot(ta.variance(x, 3), "var3")
    plot(ta.stdev(x, 3), "std3")
    plot(ta.sma(x, 1), "sma1")


# TradingView's output for this script (CAPITALCOM:EURUSD 30, 2026-12-07), one row per
# ``bar_index % 11``; the series is periodic once the first cycle has passed
__test_helper_tv_cycle = [
    (19.0, 6.333333333333333, 20.22222222222223, 4.4969125210773475, 0.0),
    (11.0, 3.6666666666666665, 20.22222222222222, 4.496912521077347, 1.0),
    (3.0, 1.0, 0.6666666666666667, 0.816496580927726, 2.0),
    (3.0, 1.0, 0.6666666666666667, 0.816496580927726, 2.0),
    (7.0, 2.3333333333333335, 1.5555555555555545, 1.2472191289246466, 4.0),
    (11.0, 3.6666666666666665, 1.5555555555555571, 1.2472191289246477, 5.0),
    (15.0, 5.0, 0.6666666666666679, 0.8164965809277268, 6.0),
    (15.0, 5.0, 0.6666666666666679, 0.8164965809277268, 6.0),
    (19.0, 6.333333333333333, 1.5555555555555571, 1.2472191289246477, 8.0),
    (23.0, 7.666666666666667, 1.55555555555555, 1.2472191289246448, 9.0),
    (27.0, 9.0, 0.6666666666666714, 0.8164965809277289, 10.0),
]


def __test_math_sum_infinity_is_na__(runner, dummy_ohlcv_iter):
    """ An infinite source is an na bar to math.sum, ta.sma, ta.variance and ta.stdev """
    cols = ("sum3", "sma3", "var3", "std3", "sma1")
    run_iter = runner(dummy_ohlcv_iter).run_iter()
    compared = 0
    for bar in range(44):
        _candle, plots = next(run_iter)
        if bar < 22:
            continue
        want = __test_helper_tv_cycle[bar % 11]
        got = tuple(plots[c] for c in cols)
        assert got == want, f"bar {bar}: expected {want}, got {got}"
        compared += 1
    assert compared == 22
