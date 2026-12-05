"""
@pyne

Regression test: a default-sized limit entry is sized at its placement price.

A price-based entry sized by ``default_qty_type`` cash or percent of equity
resolves its quantity when it fills, from the money budget frozen at placement.
For a limit, TradingView divides that budget by the price the order would have
executed at when it was placed: the limit level, or the placement close when the
close was already past the level. This holds wherever the limit fills:

- at its level inside a bar (the level is the fill price anyway);
- at an open that gapped through the level (sized at the level, not the open);
- at the open when it was already marketable at placement (sized at the close);
- at its level on a later bar when it was marketable at placement but the open
  stepped away from it (sized at the placement close, not the level).

PyneCore used to size the gapped and the marketable cases at the fill price.

On the last regular bar of each day the script places one cash-sized limit,
the modes take turns; the next bar opens the following session, so the open
often gaps. Modes 0-3 rest one tick or 0.3% beyond the close, modes 4 and 5 are
already past the close.

Reference: TradingView run on NASDAQ:TSLA 15 minutes on 2026-12-05, the oldest
4000 bars of the chart, 123 trades.
"""
from pynecore.lib import close, hour, math, minute, script, strategy, string, syminfo
from pynecore.types import Persistent


@script.strategy("Gapped limit sizing TSLA", overlay=True, initial_capital=10000000, default_qty_type=strategy.cash, default_qty_value=2000000, pyramiding=1)
def main():
    # On the last regular bar of each day one scenario runs, the modes take turns.
    # A is a cash-sized limit; the next bar opens the following session, so its
    # open often gaps through the level.
    # 0: short limit one tick above the close
    # 1: long limit one tick below the close
    # 2: short limit 0.3% above the close
    # 3: long limit 0.3% below the close
    # 4: short limit already past the close (marketable)
    # 5: long limit already past the close (marketable)
    MODES: int = 6
    day: Persistent[int] = 0
    last: bool = hour == 15 and minute == 45
    mode: int = day % MODES
    aId: str = 'A' + string.tostring(mode)

    if last and strategy.position_size == 0:
        if mode == 0:
            strategy.entry(aId, strategy.short, limit=close + syminfo.mintick)
        elif mode == 1:
            strategy.entry(aId, strategy.long, limit=close - syminfo.mintick)
        elif mode == 2:
            strategy.entry(aId, strategy.short, limit=math.round_to_mintick(close * 1.003))
        elif mode == 3:
            strategy.entry(aId, strategy.long, limit=math.round_to_mintick(close * 0.997))
        elif mode == 4:
            strategy.entry(aId, strategy.short, limit=math.round_to_mintick(close * 0.99))
        else:
            strategy.entry(aId, strategy.long, limit=math.round_to_mintick(close * 1.01))

    if strategy.position_size != 0:
        strategy.close_all()

    if hour == 10 and minute == 0:
        strategy.cancel_all()

    if last:
        day += 1


def __test_limit_sized_at_placement_price__(csv_reader, runner, strat_equity_comparator):
    """ A default-sized limit entry is sized at its would-execute price at placement """
    with csv_reader('limit_sizing_tsla_ohlcv.csv', subdir="data") as cr, \
            csv_reader('limit_sizing_tsla_trades.csv', subdir="data") as cr_trades:
        r = runner(cr, syminfo_override=dict(
            period="15", type="stock", mintick=0.01, pricescale=100, mincontract=1,
            timezone="America/New_York"))
        trade_count = 0
        with strat_equity_comparator(cr_trades) as reference:
            for candle, plot, new_closed_trades in r.run_iter():
                for trade in new_closed_trades:
                    reference.compare(trade)
                    # The shared comparator does not check the quantity, which
                    # is what the sizing price changes
                    good_entry, _ = reference.closed[reference.compared - 1]
                    expected_qty = float(good_entry['Position size (qty)'])
                    assert abs(abs(trade.size) - expected_qty) < 1e-9, \
                        f"Quantity mismatch on {trade.entry_id}: {abs(trade.size)} != {expected_qty}"
                    trade_count += 1
        assert trade_count == 123, f"expected the 123 TradingView trades, got {trade_count}"
