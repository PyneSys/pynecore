"""
@pyne

A margin call in the tick regime rounds the margin to its 10th significant digit

From 1e9 equity ticks upward TradingView rounds the required margin half up to 10
significant decimal digits and liquidates once the equity is below that: the grid is 0.01
USD on a 1e7 USD position, 0.001 USD on 1e6 and 0.0001 USD on 1e5. A position whose cost
sits a fraction of a grid unit under the equity is therefore cut by one contract at the
first price whose value rounds up past the equity.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, mintick 1e-5, mincontract 0.1, longs filled
at the close at 100% margin, 2026-12-29): the bars, quantities and margin-call prices below
are TradingView's.
"""
import pytest

from pynecore.lib import script, strategy, bar_index, volume


@script.strategy(
    "Margin Call Ten Digit Grid",
    overlay=True,
    initial_capital=10000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    process_orders_on_close=True,
    margin_long=100,
)
def main():
    if bar_index == 0 and volume > 0.0:
        strategy.entry('T', strategy.long, qty=volume)
    elif bar_index == 1:
        strategy.close_all()
    elif bar_index == 2:
        strategy.entry('A', strategy.long, qty=volume)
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


@pytest.mark.parametrize("tune_qty, tune_entry, tune_exit, equity, qty, entry, held, call", [
    pytest.param(
        0.0, 1.0, 1.0, 10000000.0, 9660062.4, 1.03519,
        [(1.0352, 1.03537, 1.03437, 1.03507),
         (1.03508, 1.03606, 1.03487, 1.03576),
         (1.03577, 1.03634, 1.03575, 1.03631)],
        (5, 1.03631), id='grid_of_1000_ticks'),
    pytest.param(
        4500000.0, 2.125, 0.125, 1000000.0, 970035.6, 1.03089,
        [(1.03088, 1.03164, 1.03087, 1.03125)],
        (3, 1.03125), id='grid_of_100_ticks'),
    pytest.param(
        5170175.0, 1.93, 0.01525, 100407.41875, 88056.6, 1.14026,
        [(1.14027, 1.14099, 1.14008, 1.14075)],
        (3, 1.14075), id='half_unit_rounds_up'),
])
def __test_margin_rounds_to_ten_digits__(script_path, module_key, tune_qty, tune_entry, tune_exit,
                                         equity, qty, entry, held, call):
    """
    One contract is cut at the first price whose margin rounds up past the equity.

    The first trade only moves the equity from 1e7 USD to the case's account size. The
    earlier path prices of the held bars, whose margin rounds down or stays inside the
    equity, call nothing. On the last case the margin 88056.6 * 1.14075 = 100450.56645 sits
    exactly on half a grid unit.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    rows = [
        # (open, high, low, close), volume
        ((tune_entry,) * 4, tune_qty),   # bar 0 - tuning trade fills at the close
        ((tune_exit,) * 4, 0.0),         # bar 1 - and closes
        ((entry,) * 4, qty),             # bar 2 - the position fills at the close
        *((prices, 0.0) for prices in held),
    ]
    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=lo, close=c, volume=v)
        for i, ((o, h, lo, c), v) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo())
    plots = []
    calls = []
    for _candle, plot, closed in runner.run_iter():
        plots.append(plot)
        calls.extend((t.exit_bar_index, round(t.exit_price, 5), round(t.size, 6))
                     for t in closed if t.entry_id == 'A' and t.exit_comment == 'Margin call')

    assert round(plots[2]["equity"], 6) == equity, repr(plots[2]["equity"])
    assert calls == [(*call, 1.0)], calls
