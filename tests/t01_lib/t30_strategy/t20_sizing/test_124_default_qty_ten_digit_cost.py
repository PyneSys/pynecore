"""
@pyne

Default sizing rounds the unit cost with its percent commission to 10 digits

A quantity of ``percent_of_equity`` divides the budget by the price with the commission on it.
TradingView rounds that unit cost half up to 10 significant decimal digits first, so a close
of an odd tick count under a 0.015% commission (1.03217 * 1.00015 = 1.0323248255) can buy one
lot less than the exact division.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, mintick 1e-5, lot step 0.1, 1e7 USD, 2026-12-29):
``strategy.default_entry_qty(close)`` agrees on 24760 of 24760 bars, the unrounded cost on
24270.
"""
from pynecore.lib import script, strategy, plot, close


@script.strategy(
    "Default Qty Ten Digit Cost",
    initial_capital=10000000,
    default_qty_type=strategy.percent_of_equity,
    default_qty_value=100,
    commission_type=strategy.commission.percent,
    commission_value=0.015,
)
def main():
    plot(strategy.default_entry_qty(close), "qty")


def __test_helper_make_syminfo():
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


def __test_unit_cost_is_rounded_to_ten_digits__(script_path, module_key):
    """The size is one lot under the exact division on the closes TradingView sizes so.

    The last close, an even tick count, has a 10-digit unit cost already and sizes the same
    either way.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    sizes = {1.03217: 9686873.4, 1.02803: 9725883.6, 1.02977: 9709449.8, 1.03771: 9635158.3,
             1.03076: 9700124.3}
    base_ts = 1_735_689_600_000  # 2025-01-01 00:00:00 UTC, in ms
    bars = [
        OHLCV(timestamp=base_ts + i * 1_800_000, open=c, high=c, low=c, close=c, volume=1.0)
        for i, c in enumerate(sizes)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo())
    plots = [plot_["qty"] for _candle, plot_, _closed in runner.run_iter()]
    assert [round(q, 6) for q in plots] == list(sizes.values())
