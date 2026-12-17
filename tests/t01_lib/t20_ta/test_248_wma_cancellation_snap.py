"""
@pyne

``ta.wma`` zeroes a partial sum that cancels below Pine's tolerance
"""
from pynecore.lib import script, plot, bar_index, ta


@script.indicator(title="WMA cancellation snap", shorttitle="wma_snap")
def main():
    # Every series below was run on TradingView (CAPITALCOM:EURUSD 30, 2026-12-17).
    # Length 2 sums ``x[1] + 2 * x[0]``, length 3 ``x[2] + 2 * x[1] + 3 * x[0]``.
    # A partial sum within ``1e-10 * max(1, |sum| + |term|)`` of zero is set to 0.0.
    snap199 = 1.0 + 1.99e-10 if bar_index % 2 == 0 else -0.5
    keep201 = 1.0 + 2.01e-10 if bar_index % 2 == 0 else -0.5
    chain3 = 1000.0 if bar_index % 3 == 0 else (
        (-1000.0 + 1e-3) / 2 if bar_index % 3 == 1 else (-1e-3 + 5e-10) / 3)
    # change(open) across three EURUSD opens: 1.11966, 1.11956, 1.11961
    eurusd = 1.11956 - 1.11966 if bar_index % 2 == 1 else 1.11961 - 1.11956

    plot(ta.wma(snap199, 2), "snap199")
    plot(ta.wma(keep201, 2), "keep201")
    plot(ta.wma(chain3, 3), "chain3")
    plot(ta.wma(eurusd, 2), "eurusd")
    plot(ta.wma(5e-11, 2), "tiny5e11")
    plot(ta.wma(1e-10, 2), "edge1e10")
    plot(ta.wma(3e-10, 2), "keep3e10")


def __test_wma_zeroes_a_partial_sum_that_cancels_below_tolerance__(runner, dummy_ohlcv_iter):
    """A wma partial sum within 1e-10 * max(1, |sum| + |term|) of zero becomes 0.0"""
    # TradingView's values for each column on the bar that closes the named window
    expected = {
        ("snap199", 1): 0.0,
        ("keep201", 1): 6.700003514955218e-11,
        ("chain3", 2): 8.332939217843328e-11,
        ("eurusd", 2): 0.0,
        ("tiny5e11", 1): 0.0,
        ("edge1e10", 1): 6.666666666666667e-11,
        ("keep3e10", 1): 3e-10,
    }
    compared = 0
    for index, (_candle, values) in enumerate(runner(dummy_ohlcv_iter).run_iter()):
        for (column, bar), value in expected.items():
            if bar == index:
                assert values[column] == value, f"{column} on bar {index}: {values[column]!r}"
                compared += 1
        if index >= 2:
            break
    assert compared == len(expected)
