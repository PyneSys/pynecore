"""
@pyne

alertcondition: one plot data column per condition
"""
from pynecore.lib import script, alertcondition, plotshape, close, open, na


@script.indicator("Alerts", "al", overlay=True)
def main():
    plotshape(close > open, "sig")
    # The alert shares the plots' titles: "sig" is taken, so it is numbered.
    alertcondition(close > open, "sig", "up")
    # No title: "Alert".
    alertcondition(close < open)
    # A numeric condition keeps its value; close[1] is NA on bar 0.
    alertcondition(close[1], title="num")
    alertcondition(condition=close < open, title="kw", message="down")
    alertcondition(close if close > open else na, "pick")


__test_helper_rows = [(100.0, 100.5), (101.0, 100.5), (100.5, 101.5)]


def __test_helper_run(runner) -> list[dict]:
    """Run the script over three bars and return the plot record of each."""
    from pynecore.types.ohlcv import OHLCV

    base = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    bars = [OHLCV(timestamp=base + i * 300_000, open=o, high=max(o, c) + 1, low=min(o, c) - 1,
                  close=c, volume=100.0) for i, (o, c) in enumerate(__test_helper_rows)]
    return [dict(_plot) for _candle, _plot in runner(iter(bars)).run_iter()]


def __test_alertcondition_records_its_condition_as_a_plot_column__(runner):
    """Every alertcondition writes its condition per bar under its title, numbered with the plots.

    MEASURED on TradingView (the exports of 335 public v4 to v6 scripts, 2026-12-11): one
    column per ``alertcondition``, ``0`` / ``1`` for a bool condition, the value itself
    for a numeric one and na for na; an alert titled like an earlier plot is the numbered
    one and an untitled alert is ``Alert``.
    """
    from pynecore.types.na import isna_num

    per_bar = __test_helper_run(runner)
    assert [list(rec) for rec in per_bar] == [['sig', 'sig 0', 'Alert', 'num', 'kw', 'pick']] * 3
    for i, (o, c) in enumerate(__test_helper_rows):
        rec = per_bar[i]
        assert rec['sig'] == rec['sig 0'] == (1 if c > o else 0)
        assert rec['Alert'] == rec['kw'] == (1 if c < o else 0)
        if i == 0:
            assert isna_num(rec['num'])
        else:
            assert rec['num'] == __test_helper_rows[i - 1][1]
        if c > o:
            assert rec['pick'] == c
        else:
            assert isna_num(rec['pick'])


def __test_alertcondition_registers_a_meta_with_its_message__(runner):
    """Every alert column has a plot meta of kind ``alertcondition`` carrying the message."""
    from pynecore import lib
    from pynecore.core.viz import serialize_meta

    __test_helper_run(runner)
    # noinspection PyProtectedMember
    metas = lib._plot_meta
    assert [metas[key].kind for key in ('sig', 'sig 0', 'Alert', 'num', 'kw', 'pick')] == [
        'shape', 'alertcondition', 'alertcondition', 'alertcondition', 'alertcondition',
        'alertcondition']
    assert (metas['sig 0'].text, metas['Alert'].text, metas['kw'].text) == ('up', None, 'down')
    assert serialize_meta(metas['kw'])['message'] == 'down'
    assert 'message' not in serialize_meta(metas['Alert'])
