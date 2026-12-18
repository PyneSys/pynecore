"""
@pyne

The creation-time margin gate moves the cost up or down by the close's tick product

In the tick regime (1e9 equity ticks upward) TradingView rounds an entry's cost to 10
significant decimals and admits it when the raw equity reaches the larger of the half-up
rounded cost and the cost moved by 5e-10 USD per contract (half the 10-digit unit of a
price between 1 and 10), floored to the grid, plus half a grid unit. The move is upward
when the close is not the double of its own tick product
(``round(close / mintick) * mintick != close``) and downward when it is.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, mintick 1e-5, market entries of an explicit
qty at 100% margin, 2026-12-17): 2530 of 2530 attempts follow the law. Every case below is
one of them, with TradingView's qty and close and its equity to the 1e-6 USD (a tenth of a
tick) that separates the attempts; the first trade of each run only moves the equity there.
Every case sits at least 0.3 tick from its threshold.
"""
from pynecore.lib import script, strategy, bar_index, volume


@script.strategy(
    "Tick Product Entry Gate",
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
        strategy.entry('L', strategy.long, qty=volume)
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
        period='1', type="forex", mintick=0.00001, pricescale=100000,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="tick",
        mincontract=0.1,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_helper_run(script_path, module_key, tune_qty, tune_entry, tune_move, qty, close_ticks):
    """Run one attempt: ``tune_qty`` bought at ``tune_entry``, sold ``tune_move`` ticks on, then ``qty``.

    The attempt is placed on a bar closing at ``close_ticks`` ticks and would fill 20 ticks
    lower, so only the creation-time gate can refuse it.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    def price(ticks: int) -> float:
        return float(f"{ticks / 100000:.5f}")

    tune_exit = tune_entry + tune_move
    rows = [
        # open, close, volume
        (tune_entry, tune_entry, tune_qty),   # bar 0 - tuning trade placed
        (tune_entry, tune_entry, 0.0),        # bar 1 - it fills, close placed
        (tune_exit, close_ticks, qty),        # bar 2 - it closes, the attempt is placed
        (close_ticks - 20, close_ticks - 20, 0.0),  # bar 3 - the attempt fills or not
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


def __test_tick_product_close_moves_the_cost_down__(script_path, module_key):
    """
    A close that is its own tick product fills under its cost while the residue is under the move.

    * 97791.4 contracts at 1.04101 cost 10180182531.4 ticks; the equity is 10180182531.0.
      The cost rounds down to ...530 (residue 1.4 under the 4.89-tick move): filled.
    * 99833.3 contracts at 1.02159 cost 10198870094.7 ticks; the equity is ...094.2.
      Residue 4.7 is still under the 4.99-tick move: filled.
    * 94166.3 contracts at 1.08423 cost 10209792744.9 ticks; the move is only 4.71 ticks,
      so the threshold is half a unit up at ...745, and the equity ...744.6 is refused.
    """
    equity, psize = __test_helper_run(script_path, module_key, 75929.0, 104312, -261, 97791.4, 104101)
    assert equity == 101801.82531, repr(equity)
    assert psize == 97791.4, psize

    equity, psize = __test_helper_run(script_path, module_key, 3992.6, 102392, -283, 99833.3, 102159)
    assert equity == 101988.700942, repr(equity)
    assert psize == 99833.3, psize

    equity, psize = __test_helper_run(script_path, module_key, 70451.4, 108234, 139, 94166.3, 108423)
    assert equity == 102097.927446, repr(equity)
    assert psize == 0.0, psize


def __test_other_close_inflates_the_cost__(script_path, module_key):
    """
    A close that is not its tick product moves the cost up before the grid floor.

    * 90825.1 contracts at 1.12313 cost 10200839456.3 ticks. Moved up by 4.54 ticks it
      floors to ...460, so the threshold is ...465: the equity ...462.5 is refused although
      it clears the rounded cost ...460.
    * 90591.6 contracts at 1.12597 cost 10200342385.2 ticks. Moved up it still floors to
      ...380, the threshold is the rounded cost ...390, and the equity ...390.6 fills.
    """
    equity, psize = __test_helper_run(script_path, module_key, 33578.5, 112238, 25, 90825.1, 112313)
    assert equity == 102008.394625, repr(equity)
    assert psize == 0.0, psize

    equity, psize = __test_helper_run(script_path, module_key, 57065.1, 112541, 6, 90591.6, 112597)
    assert equity == 102003.42390600001, repr(equity)
    assert psize == 90591.6, psize
