"""
@pyne

Regression test: an OCA group is the pair of name and type.

TradingView keeps orders that share an ``oca_name`` but not an ``oca_type`` in
separate groups. A fill or ``strategy.cancel`` of an ``oca.cancel`` member leaves
same-name ``oca.none``, ``oca.reduce`` and ``strategy.exit`` orders alive, and an
``oca.reduce`` fill leaves same-name ``oca.cancel`` orders alive. PyneCore used to
match the group by name alone, so it cancelled or reduced those orders too.

The script cycles through eight scenarios (modes) every 30 bars, every order in
the OCA group "G". Modes 0-4 and 6 differed from TradingView before the fix: the
reachable order ``X`` (or the exit of ``E6``) was dropped by a group of the other
type. Mode 5 is a control, and mode 7 matched before the fix as well.

Reference: TradingView run on BINANCE:ETHUSDT.P 15 minutes on 2026-12-04, the
oldest 4000 bars of the chart, 167 trades.
"""
from pynecore.core.pine_cast import cast_int
from pynecore.lib import bar_index, close, math, script, strategy, string, ta


@script.strategy("OCA mixed types", overlay=True, initial_capital=100000, default_qty_type=strategy.fixed, default_qty_value=1, pyramiding=1)
def main():
    # Every CYCLE bars one scenario runs, the modes take turns. All orders share
    # the OCA name "G" but not the OCA type. X is the reachable order whose fate
    # tells whether TradingView keeps groups of different types apart.
    # 0: X oca.none short limit waits, A oca.cancel long limit (never reached)
    #    joins, strategy.cancel(A); X still fills
    # 1: like 0 with X oca.reduce
    # 2: A oca.cancel fills at once, X oca.none short limit waits above
    # 3: like 2 with X oca.reduce
    # 4: A oca.reduce fills at once, X oca.cancel short limit waits above
    # 5: control, A oca.none fills at once, X oca.cancel waits above
    # 6: market short E, its exit bracket carries oca_name "G", A oca.cancel
    #    long limit (never reached) joins, strategy.cancel(A); the exit still fills
    # 7: market short E, exit with oca_name "G", A oca.cancel long limit below
    #    the exit's target, A survives the exit fill (oca.reduce)
    CYCLE: int = 30
    MODES: int = 8
    k: int = bar_index % CYCLE
    mode: int = cast_int(math.floor(bar_index / CYCLE)) % MODES
    atr: float = ta.atr(14)
    m: str = string.tostring(mode)
    aId: str = 'A' + m
    xId: str = 'X' + m
    eId: str = 'E' + m
    flat: bool = strategy.position_size == 0

    if bar_index > 20:
        if k == 1 and flat:
            if mode == 0:
                strategy.entry(xId, strategy.short, limit=close + atr, oca_name='G', oca_type=strategy.oca.none)
            elif mode == 1:
                strategy.entry(xId, strategy.short, limit=close + atr, oca_name='G', oca_type=strategy.oca.reduce)
            elif mode == 2:
                strategy.entry(aId, strategy.short, limit=close - atr, oca_name='G', oca_type=strategy.oca.cancel)
                strategy.entry(xId, strategy.short, limit=close + 1.5 * atr, oca_name='G', oca_type=strategy.oca.none)
            elif mode == 3:
                strategy.entry(aId, strategy.short, limit=close - atr, oca_name='G', oca_type=strategy.oca.cancel)
                strategy.entry(xId, strategy.short, limit=close + 1.5 * atr, oca_name='G', oca_type=strategy.oca.reduce)
            elif mode == 4:
                strategy.entry(aId, strategy.short, limit=close - atr, oca_name='G', oca_type=strategy.oca.reduce)
                strategy.entry(xId, strategy.short, limit=close + 1.5 * atr, oca_name='G', oca_type=strategy.oca.cancel)
            elif mode == 5:
                strategy.entry(aId, strategy.short, limit=close - atr, oca_name='G', oca_type=strategy.oca.none)
                strategy.entry(xId, strategy.short, limit=close + 1.5 * atr, oca_name='G', oca_type=strategy.oca.cancel)
            else:
                strategy.entry(eId, strategy.short)
        elif k == 2:
            if (mode == 0 or mode == 1) and flat:
                strategy.entry(aId, strategy.long, limit=close - 50 * atr, oca_name='G', oca_type=strategy.oca.cancel)
            elif mode >= 6 and strategy.position_size < 0:
                avg: float = strategy.position_avg_price
                strategy.exit(eId + 'x', eId, limit=avg - atr, stop=avg + 20 * atr, oca_name='G')
                if mode == 6:
                    strategy.entry(aId, strategy.long, limit=avg - 50 * atr, oca_name='G', oca_type=strategy.oca.cancel)
                else:
                    strategy.entry(aId, strategy.long, limit=avg - 2 * atr, oca_name='G', oca_type=strategy.oca.cancel)
        elif k == 3:
            if mode == 0 or mode == 1 or mode == 6:
                strategy.cancel(aId)

    if strategy.position_size != 0 and (mode < 6 or strategy.position_size > 0):
        strategy.close_all()

    if k == CYCLE - 3:
        strategy.close_all()

    if k == CYCLE - 2:
        strategy.cancel_all()


def __test_oca_group_is_name_and_type__(csv_reader, runner, strat_equity_comparator):
    """ Same-name OCA orders of a different type are a separate group """
    with csv_reader('oca_cancel_member_ohlcv.csv', subdir="data") as cr, \
            csv_reader('oca_mixed_types_trades.csv', subdir="data") as cr_trades:
        r = runner(cr, syminfo_override=dict(period="15", mintick=0.01, pricescale=100))
        trade_count = 0
        with strat_equity_comparator(cr_trades) as reference:
            for candle, plot, new_closed_trades in r.run_iter():
                for trade in new_closed_trades:
                    reference.compare(trade)
                    trade_count += 1
        assert trade_count == 167, f"expected the 167 TradingView trades, got {trade_count}"
