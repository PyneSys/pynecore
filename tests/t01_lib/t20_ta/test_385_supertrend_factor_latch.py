"""
@pyne

``ta.supertrend`` keeps the factor of its first call
"""
from pynecore.lib import script, ta, plot, na, bar_index, close, open


@script.indicator(title="Supertrend factor latch", overlay=True, calc_bars_count=400)
def main():
    f_switch = 1.75 if bar_index < 100 else 4.5
    f_alt = 1.5 if close > open else 3.0
    st_switch, dir_switch = ta.supertrend(f_switch, 10)
    st_alt, dir_alt = ta.supertrend(f_alt, 10)
    st_late = na(float)
    dir_late = na(float)
    if bar_index >= 50:
        f_late = 2.0 if bar_index < 60 else 3.0
        st_late, dir_late = ta.supertrend(f_late, 10)
    plot(st_switch, "st_switch")
    plot(dir_switch, "dir_switch")
    plot(st_alt, "st_alt")
    plot(dir_alt, "dir_alt")
    plot(st_late, "st_late")
    plot(dir_late, "dir_late")


# noinspection PyShadowingNames
def __test_supertrend_factor_latch__(csv_reader, runner, dict_comparator):
    """A series factor changing after the first call leaves the TradingView bands unchanged."""
    with csv_reader('supertrend_factor_latch.csv', subdir="data") as cr:
        for candle, plot in runner(cr).run_iter():
            dict_comparator(plot, candle.extra_fields)
