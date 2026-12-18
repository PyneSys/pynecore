"""
@pyne

The entry gate's cost move is half the price's own 10-digit unit per contract

In the tick regime the creation-time margin gate moves an entry's cost by half of the
price's 10-significant-digit unit per contract before flooring it to the cost's grid: 5e-12
per contract for a price under 0.1 and 5e-11 from 0.1 to 1, not one constant per symbol.
The last case of each test is one a constant 5e-10 move (right between 1 and 10) refuses.

MEASURED on TradingView (BINANCE:DOGEUSDT 30m, mintick 1e-5, mincontract 0.001, market
long entries of an explicit qty at 100% margin, 2026-12-17): 288 of 288 attempts follow the law
of ``_tick_gate_admits``. Every case below is one of them, with TradingView's qty and close and
its equity to a fraction of a grid unit; the first trade of each run only moves the equity
there. Every case sits at least 0.1 grid unit from its threshold.
"""
from pynecore.lib import script, strategy, bar_index, volume


@script.strategy(
    "Entry Gate Price Decades",
    overlay=True,
    initial_capital=102000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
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
        prefix="TEST", description="Test", ticker="DOGEUSDT", currency="USD",
        period='1', type="crypto", mintick=1e-05, pricescale=100000,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=0.001,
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


def __test_price_under_a_tenth__(script_path, module_key):
    """
    Under 0.1 the move is 5e-12 per contract.

    * 1096261.945 contracts long on a close of 0.09275 with an equity of 101678.295405:
      refused.
    * 1075940.734 contracts long on a close of 0.09442 with an equity of 101590.324145:
      filled.
    * 1103819.662 contracts long on a close of 0.08989 with an equity of 99222.34944499999:
      filled.
    """
    equity, psize = __test_helper_run(script_path, module_key, 893623.875, 9325, -36,
                                      1096261.945, 9275)
    assert equity == 101678.295405, repr(equity)
    assert psize == 0.0, psize

    equity, psize = __test_helper_run(script_path, module_key, 819351.71, 9492, -50,
                                      1075940.734, 9442)
    assert equity == 101590.324145, repr(equity)
    assert psize == 1075940.734, psize

    equity, psize = __test_helper_run(script_path, module_key, 910705.1, 9039, -305,
                                      1103819.662, 8989)
    assert equity == 99222.34944499999, repr(equity)
    assert psize == 1103819.662, psize


def __test_price_from_a_tenth__(script_path, module_key):
    """
    From 0.1 to 1 the move is 5e-11 per contract.

    * 713258.266 contracts long on a close of 0.13767 with an equity of 98194.265505:
      refused.
    * 679276.238 contracts long on a close of 0.15045 with an equity of 102197.11004498:
      filled.
    * 725121.38 contracts long on a close of 0.13745 with an equity of 99667.93375499999:
      filled.
    """
    equity, psize = __test_helper_run(script_path, module_key, 507431.266, 13817, -750,
                                      713258.266, 13767)
    assert equity == 98194.265505, repr(equity)
    assert psize == 0.0, psize

    equity, psize = __test_helper_run(script_path, module_key, 334084.822, 15095, 59,
                                      679276.238, 15045)
    assert equity == 102197.11004498, repr(equity)
    assert psize == 679276.238, psize

    equity, psize = __test_helper_run(script_path, module_key, 621884.332, 13795, -375,
                                      725121.38, 13745)
    assert equity == 99667.93375499999, repr(equity)
    assert psize == 725121.38, psize
