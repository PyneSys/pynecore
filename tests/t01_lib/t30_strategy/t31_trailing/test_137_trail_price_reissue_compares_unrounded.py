"""
@pyne

Regression test: a re-issued ``trail_price`` one ulp off the resting one re-arms the trail from the close.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, ``process_orders_on_close``,
``strategy.exit(trail_price=nz(strategy.position_avg_price, close) * 0.9992,
trail_offset=17)`` re-issued every bar, 428 trades): the entry fills at the close
and is booked on the tick grid (``k * mintick``), which can sit one ulp off the
close. The first re-issue after the fill then states a raw activation level one
ulp off the one issued on the entry bar, although both round to the same tick.
TradingView treated it as a new level: the trail re-armed from the close of that
bar instead of carrying the water mark of the bar's walk (2 of 2 trades whose
outcome tells the two apart). Comparing the rounded levels missed both.
"""
from pynecore.lib import bar_index, close, nz, script, strategy


@script.strategy(
    "Trail Price Reissue Compares Unrounded",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    process_orders_on_close=True,
)
def main():
    if bar_index == 0 and strategy.position_size == 0:
        strategy.entry('L', strategy.long)
    avg = nz(strategy.position_avg_price, close)
    strategy.exit('X', 'L', trail_price=avg * 1.01, trail_offset=20)


def _make_syminfo():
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


def __test_trail_price_reissue_compares_unrounded__(script_path, module_key):
    """
    The re-issue after the fill re-arms from the close and fills at 101.20, not 101.30.

    * bar 0: entry filled at the close, 100.07, booked as 10007 * 0.01, one ulp
      above the close. The leg is issued at ``100.07 * 1.01`` (101.08 rounded up).
    * bar 1: rises to 101.50, arms the trail (stop 101.30) and closes at 101.40.
      The re-issue states ``100.07000000000001 * 1.01``, one ulp off the resting
      level: the trail re-arms from the close, stop 101.20.
    * bar 2: opens at 101.38 and falls to 101.10: the fill is 101.20. Carrying the
      bar 1 water mark would fill at 101.30.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    assert 10007 * 0.01 != 100.07, "the scenario needs a fill price one ulp off the close"

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    rows = [
        # open,   high,   low,    close
        (100.07, 100.07, 100.07, 100.07),  # bar 0 - entry filled at the close
        (100.10, 101.50, 100.05, 101.40),  # bar 1 - arms; the re-issue re-arms at the close
        (101.38, 101.39, 101.10, 101.15),  # bar 2 - falls through 101.20
        (101.15, 101.20, 101.10, 101.15),  # bar 3 - tail
    ]
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=l, close=c, volume=100.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), _make_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    assert len(trades) == 1, f"expected one closed trade, got {len(trades)}"
    trade = trades[0]
    assert trade.exit_bar_index == 2 and abs(trade.exit_price - 101.20) < 1e-9, (
        f"the trail re-armed at the bar 1 close must fill at 101.20 on bar 2, "
        f"got {trade.exit_price} on bar {trade.exit_bar_index}"
    )
