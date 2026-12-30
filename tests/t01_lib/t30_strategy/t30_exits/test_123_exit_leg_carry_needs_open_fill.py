"""
@pyne

An exit leg survives ``close_all`` + a stop re-entry only when the entry fills at the same open

The bar body flattens with ``close_all``, re-enters the same long id with a STOP
order and re-issues the bracket while the old lot is still open. A stop entry the next
open has gapped through fills there among the buys, before the selling close: the old
lot is still open, so the exit covers the new one too and keeps it. A stop entry that
fills inside the bar, or on a later bar, comes after the close, which left the id
without an open entry and so ended the exit: no leg covers the new position.

MEASURED on TradingView (CAPITALCOM:EURUSD 60, 2026-12-06): with the stop above the
close, 811/811 re-entries filled after the flatten and none of them was ever closed
by the leg; with the stop below the close (gapped at the open), the leg fills,
and the probe's 2160 trades reproduce in full. The wild script `Babypips:
Inside Bar Momentum Strategy` (BINANCE:BTCUSDT 30m) shows the first shape on all 68
of its events.
"""
from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Exit Leg Carry Needs Open Fill",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=1,
)
def main():
    if bar_index == 0 or bar_index == 8:
        strategy.entry('L', strategy.long)
        strategy.exit('X', 'L', stop=50.0, limit=200.0)
    if bar_index == 2:
        strategy.cancel_all()
        strategy.close_all()
        strategy.entry('L', strategy.long, stop=100.20)
        strategy.exit('X', 'L', stop=50.0, limit=100.50)
    if bar_index == 10:
        strategy.cancel_all()
        strategy.close_all()
        strategy.entry('L', strategy.long, stop=99.00)
        strategy.exit('X', 'L', stop=50.0, limit=100.50)
    if bar_index == 5 or bar_index == 13:
        strategy.close_all()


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


# noinspection PyShadowingNames
def __test_carried_leg_needs_the_entry_at_the_open__(script_path, module_key):
    """
    An intrabar re-entry is left uncovered, a gapped one keeps the leg.

    * bar 2: ``close_all`` + stop entry ``L`` at 100.20, ``X`` re-issued at 100.50.
    * bar 3: the flatten fills at the open (100.00), the stop entry fills intrabar
      at 100.20 and the bar reaches 101.00 -- the leg is gone, nothing exits.
    * bar 5: ``close_all`` closes that long at the bar-6 open.
    * bar 10: the same shape with the stop at 99.00, below the price.
    * bar 11: the stop gaps through at the open and fills before the flatten, the
      leg covers the new long and fills at 100.50 on the same bar.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    rows = [
        # open,   high,   low,    close
        (100.00, 100.00, 100.00, 100.00),  # bar 0  - long entry signal
        (100.00, 100.05, 99.95, 100.00),   # bar 1  - long fills, X out of reach
        (100.00, 100.05, 99.95, 100.00),   # bar 2  - close_all + stop re-entry
        (100.00, 101.00, 99.90, 100.30),   # bar 3  - flatten, intrabar re-fill
        (100.30, 100.35, 100.25, 100.30),  # bar 4  - the long stays open
        (100.30, 100.35, 100.25, 100.30),  # bar 5  - close_all
        (100.00, 100.05, 99.95, 100.00),   # bar 6  - the close fills
        (100.00, 100.05, 99.95, 100.00),   # bar 7  - flat
        (100.00, 100.05, 99.95, 100.00),   # bar 8  - long entry signal
        (100.00, 100.05, 99.95, 100.00),   # bar 9  - long fills, X out of reach
        (100.00, 100.05, 99.95, 100.00),   # bar 10 - close_all + gapping re-entry
        (100.00, 101.00, 99.90, 100.30),   # bar 11 - flatten, re-fill, X fills
        (100.30, 100.35, 100.25, 100.30),  # bar 12 - flat
        (100.30, 100.35, 100.25, 100.30),  # bar 13 - close_all, nothing to close
        (100.30, 100.35, 100.25, 100.30),  # bar 14
    ]
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=l, close=c, volume=100.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), _make_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    shape = [(t.entry_bar_index, t.exit_bar_index, round(t.entry_price, 2),
              round(t.exit_price, 2)) for t in trades]
    assert len(trades) == 4, f"expected four closed trades, got {shape}"

    first, intrabar, second, gapped = trades

    assert (first.entry_bar_index, first.exit_bar_index) == (1, 3), shape

    assert intrabar.entry_bar_index == 3, shape
    assert abs(intrabar.entry_price - 100.20) < 1e-9, shape
    assert intrabar.exit_bar_index == 6, (
        f"the intrabar re-entry must not have a leg, got {shape}"
    )
    assert abs(intrabar.exit_price - 100.00) < 1e-9, shape

    assert (second.entry_bar_index, second.exit_bar_index) == (9, 11), shape

    assert gapped.entry_bar_index == 11, shape
    assert abs(gapped.entry_price - 100.00) < 1e-9, shape
    assert gapped.exit_bar_index == 11, (
        f"the re-entry gapped at the open must keep the leg, got {shape}"
    )
    assert abs(gapped.exit_price - 100.50) < 1e-9, shape
