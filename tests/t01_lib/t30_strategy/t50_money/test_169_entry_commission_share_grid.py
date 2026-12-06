"""
@pyne

Entry commission share on the cash grid

Regression test: the entry commission a closed trade reports is its share on the cash
grid, the rounding error stays in the open-commission accumulator for good, and a
converted commission rate is plain double arithmetic.

Measured on TradingView with the wild "Acrypto - Weighted Strategy" (currency=USD on
BINANCE:BTCUSDT 30m, 33679 bars, 666 closed trades, partial take-profits). Three laws
come out of it; with all three ``grossprofit``, ``grossloss`` and ``netprofit``
reproduce its plots on all 33679 bars bit-exact (13744, 13744 and 18101 before):

* a close takes its share of the entry fee rounded half-up to ten significant digits
  over the exact lot counts, and the open remainder keeps the DECIMAL difference, so
  a remainder can carry an eleventh digit that its own close rounds again;
* what those roundings leave behind is never handed to another trade and never
  cleared: it stays in the accumulator behind the published ``grossloss`` and
  ``netprofit`` after the position went flat;
* with an account-currency conversion the percent rate is
  ``price * fx * (pct / 100)`` in doubles, rounded to the cash grid. The script's
  2026-08-01 20:00 order sits on the exact decimal tie 46.850467635, which the
  doubles reach and round up.

The numbers below follow from those laws rather than from the engine. The commission
rate is 96611.33 * 0.075% = 72.4584975 per contract and ``r10`` is the
ten-significant-digit half-up cash rounding:

* bar 0 opens 15000 lots: ``r10(72.4584975 * 0.00015)`` = 0.01086877462.
* bar 1 closes 1000 of them. The closed trade's entry share is
  ``r10(0.01086877462 / 15)`` = 0.0007245849747 (the plain proportion is
  0.000724584974666...), and the remainder keeps 0.0101441896453.
* bar 2 closes the other 14000, whose entry share is ``r10(0.0101441896453)``
  = 0.01014418965. The 4.7e-13 the two shares took too much stays in the
  accumulator, so the published ``grossloss`` is that much below the sum of the two
  losses and ``netprofit`` is exactly the fees paid.
"""
from pynecore.lib import script, strategy, plot, bar_index


@script.strategy(
    "Entry Commission Share Grid",
    initial_capital=1_000_000,
    commission_type=strategy.commission.percent,
    commission_value=0.075,
    margin_long=0,
    margin_short=0,
    process_orders_on_close=True,
)
def main():
    if bar_index == 0:
        strategy.entry('A', strategy.long, qty=0.00015)
    if bar_index == 1:
        strategy.close('A', qty=0.00001)
    if bar_index == 2:
        strategy.close('A')

    plot(strategy.closedtrades.commission(0), "comm0")
    plot(strategy.closedtrades.commission(1), "comm1")
    plot(strategy.opentrades.commission(0), "opencomm")
    plot(strategy.grossloss, "gl")
    plot(strategy.netprofit, "np")


def __test_helper_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period='30', type="crypto", mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=1e-8,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_helper_run(script_path, module_key):
    """Run the script over five flat bars; a plot shows a fill on the bar after it."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    price = 96611.33
    bars = [
        OHLCV(timestamp=base_ts + i * 1_800_000, open=price, high=price, low=price,
              close=price, volume=1.0)
        for i in range(5)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_syminfo())
    return [dict(p) for _candle, p, _closed in runner.run_iter()]


# noinspection PyShadowingNames
def __test_closed_part_takes_its_share_on_the_cash_grid__(script_path, module_key):
    """A 1000-lot close out of 15000 reports a rounded fifteenth of the entry fee."""
    plots = __test_helper_run(script_path, module_key)

    assert plots[1]["opencomm"] == 0.01086877462, plots[1]["opencomm"]
    # Entry share plus the close order's own fee.
    assert plots[2]["comm0"] == 0.0007245849747 + 0.000724584975, plots[2]["comm0"]
    # The remainder keeps the decimal difference, eleventh digit and all.
    assert plots[2]["opencomm"] == 0.0101441896453, plots[2]["opencomm"]
    # Its own close rounds that remainder again.
    assert plots[3]["comm1"] == 0.01014418965 + 0.01014418965, plots[3]["comm1"]


# noinspection PyShadowingNames
def __test_share_rounding_error_stays_in_the_ledger__(script_path, module_key):
    """After the position went flat the published grossloss still carries the residue."""
    plots = __test_helper_run(script_path, module_key)

    loss_0 = 0.0 - 0.0007245849747 - 0.000724584975
    loss_1 = 0.0 - 0.01014418965 - 0.01014418965
    losses = 0.0 - loss_0 - loss_1
    residue = 0.01086877462 - 0.0007245849747 - 0.01014418965
    assert residue != 0.0

    for flat_bar in (3, 4):
        assert plots[flat_bar]["gl"] == losses + residue, plots[flat_bar]["gl"]
        assert plots[flat_bar]["gl"] != losses
        assert plots[flat_bar]["np"] == 0.0 - (losses + residue), plots[flat_bar]["np"]


# noinspection PyShadowingNames,PyProtectedMember
def __test_converted_rate_is_double_arithmetic__(script_path, module_key):
    """62529.82 * 0.999 * 0.00075 lands on the decimal tie and rounds up."""
    from decimal import Decimal
    from pynecore.lib import strategy as strategy_lib

    __test_helper_run(script_path, module_key)

    strategy_lib._conv_identity_script = None
    strategy_lib._conv_safe = 0.999
    try:
        booking = [Decimal(0), 0.0, [], 0.0]
        total = strategy_lib._book_commission(booking, 0.01114, 62529.82, 0.075, True)
    finally:
        strategy_lib._reset_currency_state()

    # r10(46.850467635) = 46.85046764, times 0.01114 = 0.5219142095; a decimal product
    # over the converted price's repr rounds the rate down and books 0.5219142094.
    assert total == 0.5219142095, total
