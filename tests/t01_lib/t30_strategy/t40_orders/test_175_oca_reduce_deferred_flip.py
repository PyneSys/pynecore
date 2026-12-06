"""
@pyne

Regression test: an oca.reduce fill larger than a default-sized reversal's own part.

A price-based entry sized by ``default_qty_type`` cash or percent of equity that
reverses an open position carries two parts: its money-sized quantity, resolved
at the fill, and the flip that closes the old position, frozen at placement. When
an ``oca.reduce`` sibling fills first, TradingView takes the sibling's filled
quantity off the WHOLE order. A reduction larger than the money-sized part
therefore eats into the flip part, and the order still fills. PyneCore used to
take the reduction off the money-sized part alone and cancelled the order once
that went negative.

The script cycles through five scenarios (modes) every 30 bars. ``S`` opens a
3-contract short, then ``L``, a cash-sized long limit below the price, reverses it
(about 1 contract of its own plus the 3-contract flip), and ``X``, a marketable
long ``strategy.order``, fills first at the next open. Mode 0 (``X`` qty=2) and
mode 4 (``X`` qty=3) reduce ``L`` by more than its own part; mode 1 (``X``
qty=0.5) by less. Mode 2 is a control without an OCA group, mode 3 one with a
fixed-qty ``L``.

Reference: TradingView run on BINANCE:ETHUSDT.P 15 minutes on 2026-12-05, the
oldest 4000 bars of the chart, 329 trades.
"""
from pynecore.core.pine_cast import cast_int
from pynecore.lib import bar_index, close, math, script, strategy, string, ta


@script.strategy("OCA reduce deferred flip", overlay=True, initial_capital=100000, default_qty_type=strategy.cash, default_qty_value=2500, pyramiding=1)
def main():
    # Every CYCLE bars one scenario runs, the modes take turns. S opens a 3-contract
    # short. Then L, a cash-sized long limit below the price, reverses it (about 1
    # contract of its own plus the 3-contract flip), and X, a marketable long
    # strategy.order, fills first at the next open.
    # 0: X qty=2 in the oca.reduce group with L: more than L's own part
    # 1: X qty=0.5 in the group: less than L's own part
    # 2: control, X qty=2, no OCA group
    # 3: X qty=2 in the group, L with a fixed qty=1 (not default sized)
    # 4: X qty=3 in the group: closes the whole short
    CYCLE: int = 30
    MODES: int = 5
    k: int = bar_index % CYCLE
    mode: int = cast_int(math.floor(bar_index / CYCLE)) % MODES
    atr: float = ta.atr(14)
    m: str = string.tostring(mode)
    lId: str = 'L' + m
    xId: str = 'X' + m
    lLim: float = close - 1.5 * atr
    xLim: float = close + atr

    if bar_index > 20 and k == 1 and (strategy.position_size == 0):
        strategy.entry('S' + m, strategy.short, qty=3)

    if k == 3 and strategy.position_size < 0:
        if mode == 0:
            strategy.entry(lId, strategy.long, limit=lLim, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.order(xId, strategy.long, qty=2, limit=xLim, oca_name='G', oca_type=strategy.oca.reduce)
        elif mode == 1:
            strategy.entry(lId, strategy.long, limit=lLim, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.order(xId, strategy.long, qty=0.5, limit=xLim, oca_name='G', oca_type=strategy.oca.reduce)
        elif mode == 2:
            strategy.entry(lId, strategy.long, limit=lLim)
            strategy.order(xId, strategy.long, qty=2, limit=xLim)
        elif mode == 3:
            strategy.entry(lId, strategy.long, qty=1, limit=lLim, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.order(xId, strategy.long, qty=2, limit=xLim, oca_name='G', oca_type=strategy.oca.reduce)
        else:
            strategy.entry(lId, strategy.long, limit=lLim, oca_name='G', oca_type=strategy.oca.reduce)
            strategy.order(xId, strategy.long, qty=3, limit=xLim, oca_name='G', oca_type=strategy.oca.reduce)

    if strategy.position_size > 0:
        strategy.close_all()

    if k == CYCLE - 2:
        strategy.cancel_all()
        strategy.close_all()


def __test_oca_reduce_deferred_flip__(csv_reader, runner, strat_equity_comparator):
    """ An oca.reduce fill larger than a default-sized reversal's own part """
    with csv_reader('oca_cancel_member_ohlcv.csv', subdir="data") as cr, \
            csv_reader('oca_reduce_deferred_flip_trades.csv', subdir="data") as cr_trades:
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
        assert trade_count == 329, f"expected the 329 TradingView trades, got {trade_count}"
