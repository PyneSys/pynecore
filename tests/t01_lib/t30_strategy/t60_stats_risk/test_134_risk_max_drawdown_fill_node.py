"""
@pyne

Regression test for WHEN and WHERE ``strategy.risk.max_drawdown`` fires inside a bar.

MEASURED on TradingView (CAPITALCOM:EURUSD 60m, 2026-12-03 probes, a 50000-unit
long, no commission, ``max_drawdown(50, strategy.cash)``): the rule is judged the
moment a closing fill books, with the equity marked at that FILL price, and the
forced close executes at the next node of the bar's assumed path, the node the
fill's leg runs to. A 2500-unit limit exit whose fill left the account 40 down did
not halt although the bar closed 55.20 down; one whose fill left it 55.00 down on a
low -> high leg halted and closed the rest at the bar high.

The script replays both: the first partial exit must leave the strategy trading,
the second must halt it and close the rest at the high, not at its own price and
not at the close.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Max Drawdown Fill Node",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=50000,
    commission_value=0,
    pyramiding=0,
)
def main():
    strategy.risk.max_drawdown(50, strategy.cash)
    if bar_index == 0:
        strategy.entry('L', strategy.long)
    # Fills on bar 3, on its open -> high leg, 40 down at the fill, 55.20 at the close
    if bar_index == 2:
        strategy.exit('TP1', 'L', qty=2500, limit=1.10149)
    # Fills on bar 5, on its low -> high leg, 54.25 down at the fill
    if bar_index == 4:
        strategy.exit('TP2', 'L', qty=2500, limit=1.10119)


def __test_helper_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="EURUSD", currency="USD",
        period="60", type="forex", mintick=0.00001, pricescale=100000,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=1,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_drawdown_judged_at_fill_price_closed_at_leg_end__(script_path, module_key):
    """
    The fill price decides the halt, the end of the fill's leg prices the close.

    Bar 3 (O 1.10139, H 1.10153, L 1.1008, C 1.10117, open -> high first): TP1
    fills at 1.10149, 40.00 down at the fill, so no halt, although the close marks
    the account 55.20 down. Bar 5 (O 1.1002, L 1.10015, H 1.1013, C 1.1011, open ->
    low first): TP2 fills at 1.10119 on the rising leg, 54.25 down at the fill, so
    the rule fires and the remaining 45000 units close at the high 1.1013, for a
    net profit of -2.00 - 2.75 - 44.55 = -49.30.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    hour = 3_600_000
    bars = [
        OHLCV(timestamp=base_ts + 0 * hour, open=1.10230, high=1.10250, low=1.10201, close=1.10230,
              volume=100.0),
        # Entry fills at the open, 1.10229
        OHLCV(timestamp=base_ts + 1 * hour, open=1.10229, high=1.10268, low=1.10195, close=1.10225,
              volume=100.0),
        OHLCV(timestamp=base_ts + 2 * hour, open=1.10225, high=1.10230, low=1.10130, close=1.10139,
              volume=100.0),
        OHLCV(timestamp=base_ts + 3 * hour, open=1.10139, high=1.10153, low=1.10080, close=1.10117,
              volume=100.0),
        OHLCV(timestamp=base_ts + 4 * hour, open=1.10117, high=1.10118, low=1.10030, close=1.10020,
              volume=100.0),
        OHLCV(timestamp=base_ts + 5 * hour, open=1.10020, high=1.10130, low=1.10015, close=1.10110,
              volume=100.0),
        OHLCV(timestamp=base_ts + 6 * hour, open=1.10110, high=1.10150, low=1.10100, close=1.10140,
              volume=100.0),
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_syminfo())

    closed_trades: list = []
    halt_by_bar: list[bool] = []
    for _candle, _plot, new_closed in runner.run_iter():
        closed_trades.extend(new_closed)
        halt_by_bar.append(runner.script.position.risk_halt_trading)

    assert halt_by_bar[3] is False, (
        "A fill 40 down must not halt, whatever the bar close marks the account at"
    )
    assert halt_by_bar[5] is True, "A fill 54.25 down must halt on its own bar"

    position = runner.script.position
    assert position.size == 0.0, f"The halt must close the rest, got size={position.size}"
    exit_prices = [round(t.exit_price, 5) for t in closed_trades]
    assert exit_prices == [1.10149, 1.10119, 1.1013], (
        f"Exit prices {exit_prices}: the halt closes at the high the fill's leg runs to"
    )
    assert 'Max drawdown' in (closed_trades[-1].exit_comment or '')
    assert abs(position.netprofit - -49.3) < 1e-9, f"netprofit {position.netprofit}"
