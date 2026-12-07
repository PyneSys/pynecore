"""
@pyne

array.variance is not clamped at zero; a negative one makes stdev and standardize na

TradingView computes ``array.variance`` as ``q / n - m * m`` (biased) and
``q / (n - 1) - (p / (n - 1)) * m`` (unbiased) from the front-to-back sums of the
elements and their squares, WITHOUT the ``max(0, ...)`` floor ``ta.variance`` has. An
array of equal large values cancels to a slightly negative variance on most lengths;
``array.stdev`` of it is then na (the square root of a negative number), and so is
every element of ``array.standardize``. A variance of exactly 0 keeps stdev 0 and
standardizes to 1.0.

Measured on CAPITALCOM:EURUSD 30 (2026-12-07): 1850881427649.2317 pushed once per
bar into an array cleared every 50 bars; every column of all 1000 bars matched this
law, and ``data/test_021_array_variance_cancellation.csv`` is TradingView's own
export of one full 50-bar window. Found through the MVRV Z Score strategy of the
Pyne in the Wild corpus, whose z-score divides by the stdev of a market-cap array
that holds one repeated daily value on its first day.
"""
import csv
import io
import math

from pynecore.lib import script, array, bar_index


@script.indicator(title="Array variance cancellation", shorttitle="arr_var_cancel")
def main():
    # bar_index + 1 equal elements: lengths 1, 2, 3, ... on consecutive bars.
    a = array.new_float()
    for _ in range(bar_index + 1):
        array.push(a, 1850881427649.2317)
    return {
        "n": array.size(a),
        "var_biased": array.variance(a),
        "var_unbiased": array.variance(a, False),
        "stdev_biased": array.stdev(a),
        "stdev_unbiased": array.stdev(a, False),
        "standardized_first": array.get(array.standardize(a), 0),
    }


def __test_array_variance_cancellation_matches_tradingview__(runner, dummy_ohlcv_iter,
                                                              file_reader):
    """Variance, stdev and standardize of equal large values match TradingView bit for bit

    The first 50 lengths, including negative variances (stdev na) and exact zeros.
    """
    expected = list(csv.DictReader(io.StringIO(
        file_reader(subdir="data", suffix=".csv"))))
    assert len(expected) == 50
    run_iter = runner(dummy_ohlcv_iter).run_iter()
    compared = 0
    for row in expected:
        _candle, plot = next(run_iter)
        assert plot["n"] == int(row["n"])
        for col in ("var_biased", "var_unbiased", "stdev_biased", "stdev_unbiased",
                    "standardized_first"):
            got = plot[col]
            if row[col] == "na":
                assert math.isnan(got), (row["n"], col, got)
            else:
                assert got == float(row[col]), (row["n"], col, got, row[col])
        compared += 1
    assert compared == 50
