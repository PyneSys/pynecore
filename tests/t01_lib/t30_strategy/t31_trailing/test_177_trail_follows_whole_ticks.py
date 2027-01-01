"""
@pyne

Regression test: a trailing stop follows a price between two ticks at the last whole tick it reached.

Split-adjusted stock history has prices on half and quarter ticks. TradingView moves a trail
tick by tick, so such a price takes the trail to the last whole tick behind it, while the
tick the price rounds to still arms the trail, triggers its stop and is the fill price. The
order of the bar's legs comes from the prices before rounding. Every case is one bar of
NASDAQ:AAPL 30m with the exit price TradingView gave it (2027-01-01, 7590 trades per probe).
"""
import pytest

from pynecore.lib import bar_index, close, script, strategy, syminfo, volume


@script.strategy(
    "Trail Follows Whole Ticks",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
)
def main():
    # The volume carries the case: 1 long or 2 short on bar 0, the trail offset on bar 1
    if bar_index == 0:
        if volume == 1:
            strategy.entry('E', strategy.long)
        else:
            strategy.entry('E', strategy.short)
    if bar_index == 1:
        if strategy.position_size > 0:
            strategy.exit('X', 'E', trail_price=close + syminfo.mintick, trail_offset=volume)
        else:
            strategy.exit('X', 'E', trail_price=close - syminfo.mintick, trail_offset=volume)


def __test_helper_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period='30', type="stock", mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=1,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


# side (1 long, 2 short), offset, close of the issue bar, next bar's OHLC, exit price
__test_helper_cases = [
    pytest.param(1, 0, 74.3675, (74.385, 74.5875, 74.2775, 74.53), 74.38,
                 id='long_half_tick_open_falls_onto_its_stop'),
    pytest.param(1, 0, 94.94, (94.965, 95.0925, 94.8325, 94.92), 95.09,
                 id='long_half_tick_open_rides_to_the_high'),
    pytest.param(2, 0, 310.91, (310.515, 312.13, 309.62, 311.07), 309.62,
                 id='short_half_tick_open_rides_to_the_low'),
    pytest.param(1, 1, 81.695, (81.7, 81.7275, 81.5525, 81.6675), 81.71,
                 id='long_mark_rounds_a_high_down'),
    pytest.param(2, 1, 77.255, (77.26, 77.4275, 77.1525, 77.4275), 77.17,
                 id='short_mark_rounds_a_low_up'),
    pytest.param(1, 0, 74.6225, (74.6325, 74.6375, 74.5275, 74.61), 74.64,
                 id='rounded_high_arms'),
    pytest.param(1, 1, 74.81, (74.8175, 74.97, 74.7375, 74.945), 74.81,
                 id='armed_stop_starts_from_the_activation_level'),
    pytest.param(2, 1, 70.2325, (70.21, 70.385, 70.02625, 70.0625), 70.22,
                 id='unrounded_prices_order_the_legs'),
]


@pytest.mark.parametrize('side, offset, issue_close, bar, expected', __test_helper_cases)
def __test_trail_exit_price_between_ticks__(script_path, module_key, side, offset, issue_close,
                                            bar, expected):
    """A trail followed through prices between two ticks exits where TradingView exits."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    flat = (issue_close,) * 4
    rows = [(flat, side), (flat, offset), (bar, 1), ((bar[3],) * 4, 1)]
    bars = [
        OHLCV(timestamp=1_704_067_200_000 + i * 1_800_000, open=o, high=h, low=l, close=c,
              volume=float(v))
        for i, ((o, h, l, c), v) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    assert len(trades) == 1, f"expected one closed trade, got {len(trades)}"
    assert trades[0].exit_bar_index == 2
    assert abs(trades[0].exit_price - expected) < 1e-9, trades[0].exit_price
