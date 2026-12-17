"""
@pyne

Percent commission on the tick price, split by the double lot ratio

Regression test: a percent commission rate is taken of the fill's tick count in decimal,
not of the materialized price's repr, and a reversal splits its rounded fee over the
legs as the double ``total * (leg_lots / total_lots)`` rounded to the cash grid.

Measured on TradingView with the wild "Acrypto - Weighted Strategy" on CAPITALCOM:EURUSD
30m (24381 bars, 460 trades, percent commission 0.075, one tick of slippage). With both
laws its plotted ``netprofit``, ``grossprofit`` and ``grossloss`` reproduce on all 24381
bars bit-exact (1893, 3041 and 1893 before):

* 1.05092 plus one tick of slippage snaps to 105093 * 0.00001 = 1.0509300000000001.
  The 2025-02-26 08:30 reversal of 9453 + 9357 lots at that price books
  ``r10(0.0007881975 * 1881)`` = 1.482599497 (the double product is
  1.4825994974999999); the repr rate 0.0007881975000000001 reaches the tie
  1.4825994975 and rounds up to 1.482599498.
* the 2025-03-20 09:30 reversal of 8753 + 8831 lots splits 1.429671516 into the exact
  decimal ties 0.71166485325 and 0.71800666275. TV books 0.7116648533 and
  0.7180066627, what the doubles 0.7116648532500001 and 0.7180066627499999 round to.
"""
from pynecore.lib import script, strategy, plot, bar_index


@script.strategy(
    "Reversal Commission Tick Price",
    initial_capital=1_000_000,
    commission_type=strategy.commission.percent,
    commission_value=0.075,
    slippage=1,
    margin_long=0,
    margin_short=0,
    process_orders_on_close=True,
)
def main():
    if bar_index == 0:
        strategy.entry('S', strategy.short, qty=945.3)
    if bar_index == 1:
        strategy.entry('L', strategy.long, qty=935.7)

    plot(strategy.opentrades.entry_price(0), "entry")
    plot(strategy.closedtrades.commission(0), "comm_closed")
    plot(strategy.opentrades.commission(0), "comm_open")


def __test_helper_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="EURUSD", currency="USD",
        period='30', type="forex", mintick=0.00001, pricescale=100000,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="tick",
        mincontract=0.1,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_helper_run(script_path, module_key):
    """Run the script over three bars: a short at 1.0464, the reversal at 1.05092."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    prices = (1.0464, 1.05092, 1.05092)
    bars = [
        OHLCV(timestamp=base_ts + i * 1_800_000, open=price, high=price, low=price,
              close=price, volume=1.0)
        for i, price in enumerate(prices)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_syminfo())
    return [dict(p) for _candle, p, _closed in runner.run_iter()]


def __test_helper_r10(amount: float) -> float:
    """Ten significant digits, half-up, of the double's shortest repr."""
    from decimal import Context, ROUND_HALF_UP
    return float(Context(prec=10, rounding=ROUND_HALF_UP).create_decimal(repr(amount)))


def __test_rate_is_taken_of_the_tick_price__(script_path, module_key):
    """The reversal at a dirty snapped price books 1.482599497 over its two legs."""
    plots = __test_helper_run(script_path, module_key)

    # A plot shows a fill on the bar after it; both fills sit an ULP off their decimal.
    assert plots[1]["entry"] == 1.0463900000000002, plots[1]["entry"]
    assert plots[2]["entry"] == 1.0509300000000001, plots[2]["entry"]
    total = __test_helper_r10(0.0007881975 * 1881.0)
    assert total == 1.482599497
    close_share = __test_helper_r10(total * (9453.0 / 18810.0))
    open_share = __test_helper_r10(total * (9357.0 / 18810.0))
    entry_fee = __test_helper_r10(0.000784792500 * 945.3)  # 1.04639 * 0.075%
    assert plots[2]["comm_open"] == open_share, plots[2]["comm_open"]
    assert plots[2]["comm_closed"] == entry_fee + close_share, plots[2]["comm_closed"]


# noinspection PyProtectedMember
def __test_split_share_is_the_double_lot_ratio__(script_path, module_key):
    """8753 + 8831 lots split 1.429671516 into 0.7116648533 and 0.7180066627."""
    from decimal import Decimal
    from pynecore.lib import strategy as strategy_lib

    __test_helper_run(script_path, module_key)

    booking = [Decimal(0), 0.0, [], 1758.4]
    first = strategy_lib._book_commission(booking, 875.3000000000001, 1.08407, 0.075, True)
    second = strategy_lib._book_commission(booking, 883.1, 1.08407, 0.075, True)

    # The exact decimal shares are ties that both round up (0.7116648533 + 0.7180066628).
    assert first == 0.7116648533, first
    assert second == 0.7180066627, second
