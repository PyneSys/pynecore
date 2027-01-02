"""
@pyne

Regression tests: where ``strategy.risk.max_intraday_loss`` counts from and where it closes.

The laws were measured on TradingView with NASDAQ:AAPL 30m (2027-01-02, five probes of 304 to
1727 trades with commission and slippage). The bars here are made up, one law per case: 10
contracts, a limit of 50, and every fill costs 6 (5 commission, 1 slippage).
"""
import pytest

from pynecore.lib import close, plot, script, strategy, volume


@script.strategy(
    "Max Intraday Loss Nodes",
    overlay=True,
    initial_capital=1100,
    default_qty_type=strategy.fixed,
    default_qty_value=10,
    commission_type=strategy.commission.cash_per_order,
    commission_value=5,
    slippage=10,
    margin_long=100,
    margin_short=100,
)
def main():
    strategy.risk.max_intraday_loss(50, strategy.cash)
    # The volume of a bar is the order it places
    if volume == 1:
        strategy.entry('L', strategy.long)
    if volume == 2:
        strategy.entry('S', strategy.short)
    if volume == 3:
        strategy.close_all()
    if volume == 4:
        strategy.entry('L', strategy.long, stop=close + 1)
    plot(strategy.position_size, 'size')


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


def __test_helper_run(script_path, module_key, days):
    """Run the script over the bars of each day; return its trades and the position it saw."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    ohlcv = [
        OHLCV(timestamp=1_704_067_200_000 + day * 86_400_000 + i * 1_800_000,
              open=o, high=h, low=l, close=c, volume=float(v))
        for day, bars in enumerate(days) for i, (o, h, l, c, v) in enumerate(bars)
    ]
    runner = ScriptRunner(Path(script_path), iter(ohlcv), __test_helper_syminfo())
    trades, sizes = [], []
    for _candle, plot_data, new_closed in runner.run_iter():
        trades.extend((t.entry_bar_index, round(t.entry_price, 6), t.exit_bar_index,
                       round(t.exit_price, 6), abs(t.size)) for t in new_closed)
        sizes.append(plot_data['size'])
    return trades, sizes


__test_helper_flat = (100, 100, 100, 100, 0)
# bars of each day (open, high, low, close, order), trades (entry bar and price, exit bar and
# price, quantity)
__test_helper_cases = [
    # From the last close the day would be down 55
    pytest.param([[(100, 100, 100, 100, 1), __test_helper_flat],
                  [(95, 95, 94.5, 95, 3), (95, 95, 95, 95, 0)]],
                 [(1, 100.1, 3, 94.9, 10)], id='overnight_gap_is_no_loss_of_the_day'),
    # 48 below the open, 54 with the cost of the fill
    pytest.param([[(100, 100, 100, 100, 1)],
                  [(100, 100, 95.3, 100, 3), __test_helper_flat]],
                 [(1, 100.1, 2, 99.9, 10)], id='fill_at_the_day_open_costs_nothing'),
    # The first trade is closed 57 down
    pytest.param([[(100, 100, 100, 100, 1), (100, 100, 100, 100, 3),
                   (95.5, 95.5, 95.5, 95.5, 1), (95.5, 96, 90, 95.5, 0)]],
                 [(1, 100.1, 2, 95.4, 10), (3, 95.6, 3, 95.4, 10)],
                 id='entry_after_a_passed_limit_closes_at_the_open'),
    # 47 down before the stop entry fills on the way to the high
    pytest.param([[(100, 100, 100, 100, 1), (100, 100, 100, 100, 3),
                   (96.5, 96.5, 96, 96, 4), (96, 97, 95.9, 96.5, 0)]],
                 [(1, 100.1, 2, 96.4, 10), (3, 97.1, 3, 96.9, 10)],
                 id='entry_on_a_leg_closes_at_its_end'),
    # Both are due at the high: the account is 66 down and short of margin
    pytest.param([[(100, 100, 100, 100, 2), (100, 106, 100, 105, 0)]],
                 [(1, 99.9, 1, 106.1, 10)], id='limit_goes_before_a_margin_call'),
    # The open profit at the second day's open is 69, and the winner closes during the day
    pytest.param([[(100, 100, 100, 100, 1), __test_helper_flat],
                  [(107, 107, 107, 107, 3), (107, 107, 107, 107, 1), (107, 107, 107, 107, 3),
                   (107, 107, 107, 107, 0)]],
                 [(1, 100.1, 3, 106.9, 10), (4, 107.1, 5, 106.9, 10)],
                 id='winning_close_does_not_block_the_day'),
]


@pytest.mark.parametrize('days, expected', __test_helper_cases)
def __test_max_intraday_loss_nodes__(script_path, module_key, days, expected):
    """The loss counts from the day's open and closes the position at the node that reached it."""
    trades, _sizes = __test_helper_run(script_path, module_key, days)
    assert trades == expected


def __test_max_intraday_loss_at_close_follows_the_script__(script_path, module_key):
    """A limit reached at the bar close closes there, after the script saw the open position."""
    # 42 down before the stop entry, 43 at the high, 53 at the close
    trades, sizes = __test_helper_run(script_path, module_key, [[
        (100, 100, 100, 100, 1), (100, 100, 100, 100, 3), (97, 97, 96, 96, 4),
        (96, 97.5, 95.9, 96.5, 0), (96.5, 96.5, 96.5, 96.5, 0)]])
    assert trades == [(1, 100.1, 2, 96.9, 10), (3, 97.1, 3, 96.4, 10)]
    assert sizes == [0, 10, 0, 10, 0]
