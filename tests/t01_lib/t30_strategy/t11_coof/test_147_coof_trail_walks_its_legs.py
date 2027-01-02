"""
@pyne

Regression test: a trailing exit walks the legs of a calc_on_order_fills pass, and no further.

An entry filling at the bar open ends the first pass there and the body runs again. The trail
moves on with the passes: it neither sees the rest of the bar early nor the open again. Every
case is one trade of NASDAQ:AAPL 30m with the prices TradingView gave it (2027-01-02, 7725
trades).
"""
import pytest

from pynecore.lib import bar_index, close, script, strategy, syminfo, volume


@script.strategy(
    "COOF Trail Walks Its Legs",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    slippage=3,
    calc_on_order_fills=True,
)
def main():
    # The volume of bar 0 carries the case: the trail offset + 1, plus 100 for a short
    if bar_index == 0:
        offset = volume % 100 - 1
        if volume < 100:
            strategy.entry('E', strategy.long)
            strategy.exit('X', 'E', trail_price=close - 5 * syminfo.mintick, trail_offset=offset)
        else:
            strategy.entry('E', strategy.short)
            strategy.exit('X', 'E', trail_price=close + 5 * syminfo.mintick, trail_offset=offset)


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


# side (1 long, 2 short), offset, close of the issue bar, next bars, entry, exit bar and price
__test_helper_cases = [
    pytest.param(2, 7, 74.6475,
                 [(74.6725, 74.6875, 74.485, 74.545),
                  (74.55, 74.9525, 74.5375, 74.835)],
                 74.64, 2, 74.59, id='short_high_first'),
    pytest.param(1, 7, 78.1475,
                 [(78.1525, 78.33, 78.1375, 78.285),
                  (78.285, 78.435, 78.215, 78.395)],
                 78.18, 2, 78.23, id='long_low_first'),
    pytest.param(1, 7, 78.8025,
                 [(78.79, 79.2675, 78.7825, 79.235),
                  (79.1575, 79.31, 78.34, 78.445)],
                 78.82, 2, 79.13, id='long_gaps_at_the_next_open'),
]


@pytest.mark.parametrize('side, offset, issue_close, bars, entry, exit_bar, expected',
                         __test_helper_cases)
def __test_coof_trail_walks_its_legs__(script_path, module_key, side, offset, issue_close, bars,
                                       entry, exit_bar, expected):
    """A trail on a calc_on_order_fills bar exits where TradingView exits."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    rows = [
        ((issue_close,) * 4, offset + 1 + (100 if side == 2 else 0)),
        *((bar, 0) for bar in bars),
        ((bars[-1][3],) * 4, 0),
    ]
    ohlcv = [
        OHLCV(timestamp=1_704_067_200_000 + i * 1_800_000, open=o, high=h, low=l, close=c,
              volume=float(v))
        for i, ((o, h, l, c), v) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(ohlcv), __test_helper_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    assert trades, "the trade did not close"
    assert abs(trades[0].entry_price - entry) < 1e-9, trades[0].entry_price
    assert trades[0].exit_bar_index == exit_bar
    assert abs(trades[0].exit_price - expected) < 1e-9, trades[0].exit_price
