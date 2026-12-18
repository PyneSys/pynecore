"""
@pyne

On a 0.01 mintick the entry gate follows the same two-price law

In the tick regime the creation-time margin gate on a 0.01 mintick symbol is the law measured
on the 1e-5 and 1e-4 minticks: the cost rounded half up on its 10-significant-digit grid
against the cost moved by half the price's 10-digit unit per contract, floored, plus half a
unit. The float32-offset law of the money-sized gate does not describe it.

MEASURED on TradingView (BINANCE:BTCUSDT 30m, mintick 0.01, mincontract 1e-5, market long
entries of an explicit qty at 100% margin, prices under and over 100000, 2026-12-17): 597 of
597 attempts follow the law of ``_tick_gate_admits``. Every case below is one of them, with
TradingView's qty and close and its equity to a fraction of a grid unit; the first trade of
each run only moves the equity there. Every case sits at least 0.3 grid unit from its
threshold.
"""
from pynecore.lib import script, strategy, bar_index, volume


@script.strategy(
    "Entry Gate Mintick Cent",
    overlay=True,
    initial_capital=10200000,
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
        prefix="TEST", description="Test", ticker="BTCUSDT", currency="USD",
        period='1', type="crypto", mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=1e-05,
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
        return float(f"{ticks / 100:.2f}")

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


def __test_price_under_100000__(script_path, module_key):
    """
    Under 100000 the move is 5e-6 per contract.

    * 161.76921 contracts long on a close of 63511.81 with an equity of 10274255.330494499:
      refused.
    * 118.36877 contracts long on a close of 86921.28 with an equity of 10288765.0044885:
      filled.
    """
    equity, psize = __test_helper_run(script_path, module_key, 69.96705, 6351231, 106129,
                                      161.76921, 6351181)
    assert equity == 10274255.330494499, repr(equity)
    assert psize == 0.0, psize

    equity, psize = __test_helper_run(script_path, module_key, 71.74495, 8692178, 123723,
                                      118.36877, 8692128)
    assert equity == 10288765.0044885, repr(equity)
    assert psize == 118.36877, psize


def __test_price_over_100000__(script_path, module_key):
    """
    From 100000 the move is 5e-5 per contract.

    * 98.50502 contracts long on a close of 104765.14 with an equity of 10319892.2144989:
      filled.
    * 100.13931 contracts long on a close of 104457.85 with an equity of 10460337.0245:
      filled.
    """
    equity, psize = __test_helper_run(script_path, module_key, 26.79461, 10476564, 447449,
                                      98.50502, 10476514)
    assert equity == 10319892.2144989, repr(equity)
    assert psize == 98.50502, psize

    equity, psize = __test_helper_run(script_path, module_key, 77.0798, 10445835, 337750,
                                      100.13931, 10445785)
    assert equity == 10460337.0245, repr(equity)
    assert psize == 100.13931, psize
