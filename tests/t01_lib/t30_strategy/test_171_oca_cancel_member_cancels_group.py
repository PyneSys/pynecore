"""
@pyne

Regression test: ``strategy.cancel`` of an ``oca.cancel`` group member cancels the group.

TradingView treats an explicit cancel of one member of an ``oca.cancel`` group like
its fill: the other orders of the group are cancelled too. A cancelled
``oca.reduce`` or ``oca.none`` member leaves the others untouched. PyneCore used to
cancel only the named order, so the other member filled later.

The script cycles through eight scenarios (modes) every 30 bars. In each, a short
limit entry ``B`` is reachable and a long limit entry ``A`` far below the price is
not. Modes 0, 2, 3 and 6 cancel ``A`` while ``B`` waits: TradingView fills ``B``
only on bars before the cancel. Modes 1, 4, 5 and 7 are controls.

Reference: TradingView run on BINANCE:ETHUSDT.P 15 minutes on 2026-12-04, the
oldest 4000 bars of the chart, 48 trades.
"""
from pynecore.core.pine_cast import cast_int
from pynecore.lib import bar_index, close, math, na, script, strategy, string, ta
from pynecore.types import Persistent


@script.strategy("OCA cancel member", overlay=True, initial_capital=100000, default_qty_type=strategy.fixed, default_qty_value=1, pyramiding=1)
def main():
    # Every CYCLE bars one scenario runs, the modes take turns:
    # 0: B (short limit) waits, A (long limit, never reached) joins the same
    #    oca.cancel group later, then strategy.cancel("A")
    # 1: control, the same orders with no strategy.cancel
    # 2: A waits, B joins the group later, then strategy.cancel("A")
    # 3: A and B placed on the same bar, strategy.cancel("A") right after
    # 4: like 0 with oca.none (the group name alone)
    # 5: like 0 with oca.reduce
    # 6: like 0, each entry with its own strategy.exit bracket
    # 7: like 0, but B (the waiting one) is cancelled by its own id
    CYCLE: int = 30
    MODES: int = 8
    k: int = bar_index % CYCLE
    mode: int = cast_int(math.floor(bar_index / CYCLE)) % MODES
    atr: float = ta.atr(14)
    m: str = string.tostring(mode)
    aId: str = 'A' + m
    bId: str = 'B' + m
    flat: bool = strategy.position_size == 0

    bLevel: Persistent[float] = na(float)
    aLevel: Persistent[float] = na(float)

    def placeB():
        if mode == 4:
            strategy.entry(bId, strategy.short, limit=bLevel, oca_name='G', oca_type=strategy.oca.none)
        elif mode == 5:
            strategy.entry(bId, strategy.short, limit=bLevel, oca_name='G', oca_type=strategy.oca.reduce)
        else:
            strategy.entry(bId, strategy.short, limit=bLevel, oca_name='G', oca_type=strategy.oca.cancel)
        __block_result__ = na
        if mode == 6:
            __block_result__ = strategy.exit(bId + 'x', bId, stop=bLevel + 20 * atr, limit=bLevel - 20 * atr)
        return __block_result__

    def placeA():
        if mode == 4:
            strategy.entry(aId, strategy.long, limit=aLevel, oca_name='G', oca_type=strategy.oca.none)
        elif mode == 5:
            strategy.entry(aId, strategy.long, limit=aLevel, oca_name='G', oca_type=strategy.oca.reduce)
        else:
            strategy.entry(aId, strategy.long, limit=aLevel, oca_name='G', oca_type=strategy.oca.cancel)
        __block_result_1__ = na
        if mode == 6:
            __block_result_1__ = strategy.exit(aId + 'x', aId, stop=aLevel - 20 * atr, limit=aLevel + 20 * atr)
        return __block_result_1__

    if bar_index > 20 and flat:
        if k == 1:
            bLevel = close + 1.0 * atr
            aLevel = close - 50 * atr
            if mode == 2:
                placeA()
            elif mode == 3:
                placeA()
                placeB()
                strategy.cancel(aId)
            else:
                placeB()
        elif k == 2:
            if mode == 2:
                placeB()
            elif mode != 3:
                placeA()
        elif k == 3:
            if mode == 7:
                strategy.cancel(bId)
            elif mode != 1 and mode != 3:
                strategy.cancel(aId)

    if strategy.position_size != 0:
        strategy.close_all()

    if k == CYCLE - 2:
        strategy.cancel_all()



# noinspection PyShadowingNames
def __test_oca_cancel_member_cancels_group__(csv_reader, runner, strat_equity_comparator):
    """ strategy.cancel of an oca.cancel group member cancels the rest of the group """
    with csv_reader('oca_cancel_member_ohlcv.csv', subdir="data") as cr, \
            csv_reader('oca_cancel_member_trades.csv', subdir="data") as cr_trades:
        r = runner(cr, syminfo_override=dict(period="15", mintick=0.01, pricescale=100))
        trade_count = 0
        with strat_equity_comparator(cr_trades) as reference:
            for candle, plot, new_closed_trades in r.run_iter():
                for trade in new_closed_trades:
                    reference.compare(trade)
                    trade_count += 1
        assert trade_count == 48, f"expected the 48 TradingView trades, got {trade_count}"
