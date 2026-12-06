"""
@pyne

Cumulative profit with open entry commissions

A closed trade's cumulative profit is the ledger netprofit at its exit instant, like
TradingView's trade list: the entry commission of every trade still open at that moment
is already booked, so it is in the cumulative. Measured on the wild (IK) Grid Script
(pyramiding 14, 0.1% commission, BINANCE:DOGEUSDT 30m): after every one of its 68 closes,
TV's cumulative equals the closed-profit sum minus the entry commission of each trade
still open, and the plain sum whenever the position is flat.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Cumulative Profit Open Entry Commission",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=3,
    commission_type=strategy.commission.percent,
    commission_value=0.1,
)
def main():
    if bar_index == 0:
        strategy.entry('A', strategy.long)
    if bar_index == 2:
        strategy.entry('B', strategy.long)
    if bar_index == 4:
        strategy.close('A')
    if bar_index == 6:
        strategy.close('B')


def __test_helper_make_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period="1", type="crypto", mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=0.0001,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


# noinspection PyShadowingNames
def __test_cum_profit_includes_open_entry_commission__(script_path, module_key):
    """The cumulative of a close made while another entry is open carries that entry's fee."""
    import sys
    from pathlib import Path

    import pytest

    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=100.0 + i, high=100.5 + i, low=99.5 + i,
              close=100.0 + i, volume=100.0)
        for i in range(10)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo())
    closed = []
    for _candle, _plot, new_closed in runner.run_iter():
        closed.extend(new_closed)

    assert [t.entry_id for t in closed] == ['A', 'B']
    a, b = closed
    # A: in at bar 1's open (101), out at bar 5's open (105); B: in at 103, out at 107.
    assert a.profit == pytest.approx(4.0 - 0.101 - 0.105)
    assert b.profit == pytest.approx(4.0 - 0.103 - 0.107)
    # B is open when A closes: its entry fee (0.103) is already in the ledger.
    assert a.cum_profit == pytest.approx(a.profit - 0.103)
    # Flat after B: the cumulative is the plain sum of the two closed trades.
    assert b.cum_profit == pytest.approx(a.profit + b.profit)
