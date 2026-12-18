"""
@pyne

Under slippage the entry gate rounds the cost at the close and moves it at the execution price

In the tick regime the creation-time margin gate of a market entry takes its half-up
rounded cost on the close, and its moved and floored cost on the price the order would
execute at: the close plus the slippage, as the correctly rounded double of the decimal
sum. A short is therefore judged on a cost under what the close asks, so the rounded term
decides it.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, mintick 1e-5, slippage 3 ticks, market
entries of an explicit qty at 100% margin, 2026-12-17): 336 of 336 attempts follow the law
of ``_tick_gate_admits``. Every case below is one of them, with TradingView's qty and close and
its equity to a fraction of a grid unit; the first trade of each run only moves the equity
there. Every case sits at least 0.3 grid unit from its threshold.
"""
from pynecore.lib import script, strategy, bar_index, volume


@script.strategy(
    "Entry Gate Slippage",
    overlay=True,
    initial_capital=102000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    slippage=3,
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


def __test_slipped_long__(script_path, module_key):
    """
    A long is moved at the close plus the slippage.

    * 97766.7 contracts long on a close of 1.04566 with an equity of 102233.660504:
      filled.
    * 99118.9 contracts long on a close of 1.02880 with an equity of 101976.49790700001:
      refused.
    * 88125.4 contracts long on a close of 1.13790 with an equity of 100280.536444:
      filled.
    """
    equity, psize = __test_helper_run(script_path, module_key, 75863.8, 104616, 314,
                                      97766.7, 104566)
    assert equity == 102233.660504, repr(equity)
    assert psize == 97766.7, psize

    equity, psize = __test_helper_run(script_path, module_key, 81041.7, 102930, -23,
                                      99118.9, 102880)
    assert equity == 101976.49790700001, repr(equity)
    assert psize == 0.0, psize

    equity, psize = __test_helper_run(script_path, module_key, 63495.7, 113840, -2702,
                                      88125.4, 113790)
    assert equity == 100280.536444, repr(equity)
    assert psize == 88125.4, psize


def __test_slipped_short__(script_path, module_key):
    """
    A short is decided by the cost rounded on the close.

    * 97288.9 contracts short on a close of 1.04886 with an equity of 102039.517054:
      refused.
    * 98854.9 contracts short on a close of 1.03330 with an equity of 102143.802555:
      refused.
    """
    equity, psize = __test_helper_run(script_path, module_key, 11388.2, 104936, 353,
                                      97288.9, 104886, short=True)
    assert equity == 102039.517054, repr(equity)
    assert psize == 0.0, psize

    equity, psize = __test_helper_run(script_path, module_key, 73744.9, 103380, 201,
                                      98854.9, 103330, short=True)
    assert equity == 102143.802555, repr(equity)
    assert psize == 0.0, psize
