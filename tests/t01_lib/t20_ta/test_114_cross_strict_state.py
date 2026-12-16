"""
@pyne

ta.cross arms on any strict relation, with no tolerance
"""
from pynecore import Series
from pynecore.lib import script, bar_index, ta


@script.indicator(title="Cross Strict State", shorttitle="cross_strict_state", overlay=False)
def main():
    # ``ta.cross`` keeps the direction of the last STRICT relation. A step far below
    # ``pine_compare.EPSILON`` both fires and re-arms it; only exact equality leaves
    # it alone. Expected values measured on TradingView (CAPITALCOM:EURUSD 30m,
    # 2026-12-16) with steps of 1e-12 and 5e-11, both giving the same firing bars.
    d = 1e-12
    # A: above, a tiny step below (3-5), clearly below (6+): fires once, at 3
    a1: Series[float] = 2.0 if bar_index < 3 else (1.0 - d if bar_index < 6 else 0.0)
    # F: equal from the start, a tiny step above (3-5), clearly below (6+): the tiny
    # step arms the down-cross
    f1: Series[float] = 1.0 if bar_index < 3 else (1.0 + d if bar_index < 6 else 0.0)
    # E: mirror of F, a tiny step below arms the up-cross
    e1: Series[float] = 1.0 if bar_index < 3 else (1.0 - d if bar_index < 6 else 2.0)
    # G: above, then tiny steps below / above / below (3, 4, 5), clearly below (6+)
    g1: Series[float] = 2.0
    if bar_index == 3 or bar_index == 5:
        g1 = 1.0 - d
    elif bar_index == 4:
        g1 = 1.0 + d
    elif bar_index >= 6:
        g1 = 0.0
    # P: above, exactly equal (3-5), clearly below (6+): equality keeps the direction
    p1: Series[float] = 2.0 if bar_index < 3 else (1.0 if bar_index < 6 else 0.0)

    return {
        "a_cross": 1.0 if ta.cross(a1, 1.0) else 0.0,
        "f_cross": 1.0 if ta.cross(f1, 1.0) else 0.0,
        "e_cross": 1.0 if ta.cross(e1, 1.0) else 0.0,
        "g_cross": 1.0 if ta.cross(g1, 1.0) else 0.0,
        "p_cross": 1.0 if ta.cross(p1, 1.0) else 0.0,
    }


def __test_cross_strict_state__(runner, dummy_ohlcv_iter):
    """ ta.cross arms on a sub-epsilon strict relation """
    keys = ("a_cross", "f_cross", "e_cross", "g_cross", "p_cross")
    fired = {k: [] for k in keys}
    run_iter = runner(dummy_ohlcv_iter).run_iter()
    for i in range(10):
        _, plot = next(run_iter)
        for k in fired:
            if plot[k]:
                fired[k].append(i)

    assert fired["a_cross"] == [3]
    assert fired["f_cross"] == [6]
    assert fired["e_cross"] == [6]
    assert fired["g_cross"] == [3, 4, 5]
    assert fired["p_cross"] == [6]
