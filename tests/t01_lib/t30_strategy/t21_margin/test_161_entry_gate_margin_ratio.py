"""
@pyne

The entry gate rounds the whole position value before applying the margin ratio

In the tick regime the creation-time margin gate of a 50% margin entry moves and floors
the full position value on its own 10-significant-digit grid and only then multiplies the
threshold by the margin ratio; the half-up rounded term is taken on the margin itself. Longs
and shorts follow the same law. Every case below is also one that the same steps taken on
the margin (a halved cost with a halved move) judge the other way.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, mintick 1e-5, market entries of an
explicit qty at 50% long and short margin, 2026-12-17): 329 of 329 attempts follow the law
of ``_tick_gate_admits``. Every case below is one of them, with TradingView's qty and close and
its equity to a fraction of a grid unit; the first trade of each run only moves the equity
there. Every case sits at least 0.1 grid unit from its threshold.
"""
from pynecore.lib import script, strategy, bar_index, volume


@script.strategy(
    "Entry Gate Margin Ratio",
    overlay=True,
    initial_capital=102000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_long=50,
    margin_short=50,
)
def main():
    if bar_index == 0:
        strategy.entry('T', strategy.long, qty=volume)
    elif bar_index == 1:
        strategy.close_all()
    elif bar_index == 2:
        strategy.entry('A', strategy.short if volume[1] > 0.0 else strategy.long, qty=volume)
    return {
        "psize": strategy.position_size,
        "equity": strategy.initial_capital + strategy.netprofit,
    }


def __test_helper_make_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="EURUSD", currency="USD",
        period='1', type="forex", mintick=1e-05, pricescale=100000,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="tick",
        mincontract=0.1,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_helper_run(script_path, module_key, tune_qty, tune_entry, tune_move, qty, close_ticks,
                      short=False):
    """Run one attempt: ``tune_qty`` bought at ``tune_entry``, sold ``tune_move`` ticks on, then ``qty``.

    The attempt is placed on a bar closing at ``close_ticks`` ticks and would fill 20 ticks
    lower (a smaller margin for either side), so only the creation-time gate can refuse it.
    Bar 1's volume carries the side.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    def price(ticks: int) -> float:
        return float(f"{ticks / 100000:.5f}")

    tune_exit = tune_entry + tune_move
    fill = close_ticks - 20
    rows = [
        # open, close, volume
        (tune_entry, tune_entry, tune_qty),            # bar 0 - tuning trade placed
        (tune_entry, tune_entry, float(short)),        # bar 1 - it fills, close placed
        (tune_exit, close_ticks, qty),                 # bar 2 - it closes, the attempt is placed
        (fill, fill, 0.0),                             # bar 3 - the attempt fills or not
    ]
    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=price(o), high=price(max(o, c)),
              low=price(min(o, c)), close=price(c), volume=v)
        for i, (o, c, v) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo())
    plots = [plot for _candle, plot, _closed in runner.run_iter()]
    return plots[2]["equity"], round(plots[3]["psize"], 6)


def __test_half_margin_long__(script_path, module_key):
    """
    A long at 50% margin is judged on the full position value's grid.

    * 173064.3 contracts long on a close of 1.17871 with an equity of 101996.31055499999:
      refused.
    * 180421.6 contracts long on a close of 1.13081 with an equity of 102011.274746:
      filled.
    """
    equity, psize = __test_helper_run(script_path, module_key, 73788.9, 117921, -5,
                                      173064.3, 117871)
    assert equity == 101996.31055499999, repr(equity)
    assert psize == 0.0, psize

    equity, psize = __test_helper_run(script_path, module_key, 80533.9, 113131, 14,
                                      180421.6, 113081)
    assert equity == 102011.274746, repr(equity)
    assert psize == 180421.6, psize


def __test_half_margin_short__(script_path, module_key):
    """
    A short at 50% margin follows the same law.

    * 195491.6 contracts short on a close of 1.04897 with an equity of 102532.411855:
      refused.
    * 179616.1 contracts short on a close of 1.13813 with an equity of 102213.23594500001:
      filled.
    """
    equity, psize = __test_helper_run(script_path, module_key, 23300.3, 104947, 2285,
                                      195491.6, 104897, short=True)
    assert equity == 102532.411855, repr(equity)
    assert psize == 0.0, psize

    equity, psize = __test_helper_run(script_path, module_key, 68126.5, 113863, 313,
                                      179616.1, 113813, short=True)
    assert equity == 102213.23594500001, repr(equity)
    assert psize == -179616.1, psize
