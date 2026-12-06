"""
@pyne

Regression test: an oca.reduce fill reduces a default-sized entry's fill-time quantity.

A price-based entry sized by ``default_qty_type`` cash or percent of equity
resolves its quantity when it fills. When an ``oca.reduce`` sibling fills first,
TradingView takes the sibling's filled quantity off that fill-time quantity.
PyneCore used to reduce only the placement-time estimate and then resolved the
full budget again at the fill, so the reduction was lost.

The script cycles through three scenarios (modes) every 30 bars. ``A`` is a short
limit with ``qty=2`` that fills at the next open, ``X`` a cash-sized short limit
above the price that may fill after ``A``'s position has been closed. Modes 0
(``strategy.entry``) and 2 (``strategy.order``) put both in one ``oca.reduce``
group: ``X`` fills 2 contracts short of its budget. Mode 1 is a control without
an OCA group.

Reference: TradingView run on BINANCE:ETHUSDT.P 15 minutes on 2026-12-05, the
oldest 4000 bars of the chart, 210 trades.
"""
from pynecore.core.pine_cast import cast_int
from pynecore.lib import bar_index, close, math, script, strategy, string, ta


@script.strategy("OCA reduce money sizing", overlay=True, initial_capital=100000, default_qty_type=strategy.cash, default_qty_value=20000, pyramiding=1)
def main():
    # Every CYCLE bars one scenario runs, the modes take turns. A is a marketable
    # short limit that fills at the next open, X a short limit above the price
    # that may fill later, after the position of A has been closed.
    # 0: A qty=2, X default (cash) sized, both in the oca.reduce group "G";
    #    X fills with its fill-time quantity minus the 2 that A took off
    # 1: control, A qty=2 and X default sized, no OCA group
    # 2: like 0 with strategy.order instead of strategy.entry
    CYCLE: int = 30
    MODES: int = 3
    k: int = bar_index % CYCLE
    mode: int = cast_int(math.floor(bar_index / CYCLE)) % MODES
    atr: float = ta.atr(14)
    m: str = string.tostring(mode)
    aId: str = 'A' + m
    xId: str = 'X' + m
    aLim: float = close - atr
    xLim: float = close + 1.5 * atr

    if bar_index > 20 and k == 1 and (strategy.position_size == 0):
        if mode == 0:
            strategy.entry(aId, strategy.short, qty=2, limit=aLim, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.entry(xId, strategy.short, limit=xLim, oca_name='G', oca_type=strategy.oca.reduce)
        elif mode == 1:
            strategy.entry(aId, strategy.short, qty=2, limit=aLim)
            strategy.entry(xId, strategy.short, limit=xLim)
        else:
            strategy.order(aId, strategy.short, qty=2, limit=aLim, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.order(xId, strategy.short, limit=xLim, oca_name='G', oca_type=strategy.oca.reduce)

    if strategy.position_size != 0:
        strategy.close_all()

    if k == CYCLE - 2:
        strategy.cancel_all()


def __test_oca_reduce_deferred_qty__(csv_reader, runner, strat_equity_comparator):
    """ An oca.reduce fill reduces a default-sized entry's fill-time quantity """
    with csv_reader('oca_cancel_member_ohlcv.csv', subdir="data") as cr, \
            csv_reader('oca_reduce_deferred_trades.csv', subdir="data") as cr_trades:
        r = runner(cr, syminfo_override=dict(period="15", mintick=0.01, pricescale=100))
        trade_count = 0
        with strat_equity_comparator(cr_trades) as reference:
            for candle, plot, new_closed_trades in r.run_iter():
                for trade in new_closed_trades:
                    reference.compare(trade)
                    # The shared comparator does not check the quantity, which
                    # is what the reduction changes
                    good_entry, _ = reference.closed[reference.compared - 1]
                    expected_qty = float(good_entry['Position size (qty)'])
                    assert abs(abs(trade.size) - expected_qty) < 1e-9, \
                        f"Quantity mismatch on {trade.entry_id}: {abs(trade.size)} != {expected_qty}"
                    trade_count += 1
        assert trade_count == 210, f"expected the 210 TradingView trades, got {trade_count}"
