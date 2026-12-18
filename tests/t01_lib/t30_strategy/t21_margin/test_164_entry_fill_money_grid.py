"""
@pyne

In the tick regime a fill is refused only when the equity is a whole grid unit short

An entry the creation-time gate admits with the equity a fraction of a grid unit under its
cost fills at an open equal to the close: TradingView compares the equity rounded half up
with the margin floored, both on the grid of the margin's 10th significant digit (10 ticks
at 1e6 USD on a 1e-4 mintick).

MEASURED on TradingView (BYBIT:WIFUSDT.P 30m, mintick 1e-4, mincontract 0.1, market long
entries of an explicit qty at 100% margin, 2026-12-17): all ten entries admitted 0.1 to 1.9
ticks under their cost filled. The three below are the ones whose fill bar brought no
margin call, with TradingView's qty and close and its equity to a tenth of a tick; the
first trade of each run only moves the equity there.
"""
from pynecore.lib import script, strategy, bar_index, volume


@script.strategy(
    "Entry Fill Money Grid",
    overlay=True,
    initial_capital=1020000,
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
        prefix="TEST", description="Test", ticker="WIFUSDT.P", currency="USD",
        period='1', type="crypto", mintick=0.0001, pricescale=10000,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=0.1,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_helper_run(script_path, module_key, tune_qty, tune_entry, tune_move, qty, close_ticks,
                      short=False):
    """Run one attempt: ``tune_qty`` bought at ``tune_entry``, sold ``tune_move`` ticks on, then ``qty``.

    The attempt is placed on a bar closing at ``close_ticks`` ticks and fills at that same
    price on a flat bar, so the fill is margined on the cost the gate judged. Bar 1's volume
    carries the side.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    def price(ticks: int) -> float:
        return float(f"{ticks / 10000:.4f}")

    tune_exit = tune_entry + tune_move
    rows = [
        # open, close, volume
        (tune_entry, tune_entry, tune_qty),            # bar 0 - tuning trade placed
        (tune_entry, tune_entry, float(short)),        # bar 1 - it fills, close placed
        (tune_exit, close_ticks, qty),                 # bar 2 - it closes, the attempt is placed
        (close_ticks, close_ticks, 0.0),               # bar 3 - the attempt fills or not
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


def __test_fill_under_the_cost__(script_path, module_key):
    """
    An equity 0.1, 0.6 and 0.9 ticks under the cost still fills.

    * 5076608.2 contracts long on a close of 0.1983 with an equity of 1006691.40605:
      filled.
    * 6092160.3 contracts long on a close of 0.1671 with an equity of 1017999.98607:
      filled.
    * 8774376.6 contracts long on a close of 0.1179 with an equity of 1034499.00105:
      filled.
    """
    equity, psize = __test_helper_run(script_path, module_key, 1292096.5, 2033, -103,
                                      5076608.2, 1983)
    assert equity == 1006691.40605, repr(equity)
    assert psize == 5076608.2, psize

    equity, psize = __test_helper_run(script_path, module_key, 2222237.7, 1721, -9,
                                      6092160.3, 1671)
    assert equity == 1017999.98607, repr(equity)
    assert psize == 6092160.3, psize

    equity, psize = __test_helper_run(script_path, module_key, 6303913.5, 1229, 23,
                                      8774376.6, 1179)
    assert equity == 1034499.00105, repr(equity)
    assert psize == 8774376.6, psize
