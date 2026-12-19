"""
@pyne

A resting entry is not cancelled when a later close prices it over the equity

A default-sized buy limit placed above the close is sized at that close and rests when
the next open gaps over its level. Later closes above the level price the order over
the equity, yet TradingView keeps it and fills it when the price comes back to the
level (the margin call then trims the position). MEASURED on CAPITALCOM:EURUSD 30m
(100% percent_of_equity, buy limits 1 to 5 ticks above the close, 1e4 and 1e5
capital): no resting entry was cancelled, 3 of 3 such orders filled on their level,
as did the wild `Fibonacci 5 Candles Retracement` long of 2025-09-23 00:00 UTC.
"""
from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Resting Entry Outlives Unaffordable Close",
    overlay=True,
    initial_capital=1000,
    default_qty_type=strategy.percent_of_equity,
    default_qty_value=100,
)
def main():
    if bar_index == 0:
        strategy.entry('L', strategy.long, limit=100.02)
    return {"psize": strategy.position_size}


def __test_helper_make_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period='1', type="crypto", mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=0.0001,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


# noinspection PyShadowingNames
def __test_resting_limit_survives_closes_it_cannot_margin__(script_path, module_key):
    """
    A resting buy limit priced over the equity by later closes still fills on its level.

    The order is sized at the 100.00 placement close (10 contracts). The two closes
    after it (100.10, 100.08) value those contracts at more than the 1000 equity; the
    third bar comes back down through 100.02 and the order fills there, then the
    margin call trims the position.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    rows = [
        (100.00, 100.00, 100.00, 100.00),
        (100.05, 100.12, 100.03, 100.10),
        (100.09, 100.11, 100.04, 100.08),
        (100.07, 100.07, 99.95, 100.00),
        (100.00, 100.00, 100.00, 100.00),
    ]
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=l, close=c, volume=100.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo())
    sizes = []
    for _candle, plot, _new_closed in runner.run_iter():
        sizes.append(round(plot["psize"], 6))

    # 10 contracts fill at 100.02 (1000.2 of margin on 1000 of equity) and the
    # margin call at the bar's low trims them to 9.992
    assert sizes == [0.0, 0.0, 0.0, 9.992, 9.992]
    assert [(trade.size, trade.entry_price)
            for trade in runner.script.position.open_trades] == [(9.992, 100.02)]
