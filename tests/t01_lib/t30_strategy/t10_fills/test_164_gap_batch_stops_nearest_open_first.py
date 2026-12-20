"""
@pyne

Gapped-through stops fill nearest the open first, entries and exits alike

When a bar opens beyond several stop orders at once, the one whose level lies nearest the
open fills first, whether it is a reversing entry or an exit, and orders resting at ONE
level fill in that level's queue order. A reversing entry that fills after the exit
already flattened the position still opens its full frozen size; one that fills first
leaves the exit to open its own quantity under its exit id.

MEASURED on TradingView, 2026-12-20, Pine v5 and v6, buy stops and sell stops: weekend
gaps on CAPITALCOM:EURUSD 30m (37/37 at two levels, 45/45 at one level), levels already
behind the placement close on BINANCE:BTCUSDT 30m (108/108 per variant, `from_entry`
given or not, either placement order) and CAPITALCOM:EURUSD 30m (102/102 per variant),
two `qty` stop exits at two levels (153/153 per variant).
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Gap Batch Stops Nearest Open First",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=4,
)
def main(short=input.bool(False, "Short"), behind=input.bool(False, "Behind"),
         mode=input.string("entry_exit", "Mode"), exit_offset=input.float(1.0, "Exit offset"),
         entry_offset=input.float(2.0, "Entry offset"), exit_first=input.bool(False, "Exit first"),
         named=input.bool(True, "Named")):
    # The position is short for buy stops above the close (or behind it, below), long
    # for sell stops below the close (or behind it, above).
    side = strategy.short if short else strategy.long
    away = (1.0 if short else -1.0) * (-1.0 if behind else 1.0)
    if mode == 'entry_exit':
        if bar_index == 0:
            strategy.entry('S', side, qty=1)
        if bar_index == 2:
            if exit_first:
                if named:
                    strategy.exit('XS', 'S', stop=100.0 + away * exit_offset)
                else:
                    strategy.exit('XS', stop=100.0 + away * exit_offset)
            strategy.entry('L', strategy.long if short else strategy.short, qty=3,
                           stop=100.0 + away * entry_offset)
            if not exit_first:
                if named:
                    strategy.exit('XS', 'S', stop=100.0 + away * exit_offset)
                else:
                    strategy.exit('XS', stop=100.0 + away * exit_offset)
    else:
        if bar_index == 0:
            strategy.entry('T1', side, qty=1)
        if bar_index == 1:
            strategy.entry('T2', side, qty=2)
        if bar_index == 2:
            strategy.exit('XA', qty=1, stop=100.0 + away * exit_offset)
            strategy.exit('XB', qty=2, stop=100.0 + away * entry_offset)
    if bar_index == 4:
        strategy.close_all()


def __test_helper_bars(gap_open):
    flat = (100.0, 100.0, 100.0, 100.0)
    gapped = (gap_open, gap_open, gap_open, gap_open)
    rows = [flat, flat, flat, gapped, gapped, gapped]
    for i, (o, h, lo, c) in enumerate(rows):
        yield OHLCV(timestamp=1704067200000 + i * 300000, open=o, high=h, low=lo, close=c,
                    volume=10.0)


def __test_helper_gap_open(short, behind):
    """Bar 3's open: beyond both levels, or the unchanged close when they rest behind it."""
    if behind:
        return 100.0
    return 105.0 if short else 95.0


@pytest.mark.parametrize('short', [
    pytest.param(True, id='buy_stops'),
    pytest.param(False, id='sell_stops'),
])
@pytest.mark.parametrize('behind', [
    pytest.param(False, id='gap_through_both'),
    pytest.param(True, id='both_behind_the_close'),
])
@pytest.mark.parametrize('named', [
    pytest.param(True, id='from_entry'),
    pytest.param(False, id='no_from_entry'),
])
@pytest.mark.parametrize('exit_offset, entry_offset, exit_first, first', [
    pytest.param(2.0, 1.0, False, 'XS', id='exit_nearer_open'),
    pytest.param(1.0, 2.0, True, 'L', id='entry_nearer_open'),
    pytest.param(2.0, 2.0, True, 'XS', id='one_level_exit_queued_first'),
    pytest.param(2.0, 2.0, False, 'L', id='one_level_entry_queued_first'),
])
def __test_stop_nearest_the_open_fills_first__(runner, short, behind, named, exit_offset,
                                                entry_offset, exit_first, first):
    """
    The stop nearest the open closes the position, a one-level tie goes to the queue.

    S (1) is open from bar 0. On bar 2 the script places a reversing stop entry L (3) and
    a stop exit XS for S; bar 3 opens beyond both. The exit first: L then opens its frozen
    4 alone. L first: L opens 3 and XS sells its own 1 again under ``XS``.
    """
    offsets = {'exit_offset': exit_offset, 'entry_offset': entry_offset}
    if behind:
        # Behind the close, the level nearest the open is the one nearest the close.
        offsets = {'exit_offset': 3.0 - exit_offset, 'entry_offset': 3.0 - entry_offset}
    run = runner(__test_helper_bars(__test_helper_gap_open(short, behind)),
                 inputs={"short": short, "behind": behind, "mode": "entry_exit",
                         "exit_first": exit_first, "named": named, **offsets})
    closed = []
    open_at_bar_3 = None
    for index, (_candle, _plot, new_closed) in enumerate(run.run_iter()):
        closed.extend(new_closed)
        if index == 3:
            open_at_bar_3 = [(t.entry_id, abs(t.size)) for t in run.script.position.open_trades]

    assert [(t.entry_id, t.exit_id) for t in closed][0] == ('S', first)
    if first == 'XS':
        assert open_at_bar_3 == [('L', 4.0)], open_at_bar_3
    else:
        assert open_at_bar_3 == [('L', 3.0), ('XS', 1.0)], open_at_bar_3


@pytest.mark.parametrize('short', [
    pytest.param(True, id='buy_stops'),
    pytest.param(False, id='sell_stops'),
])
@pytest.mark.parametrize('xa_offset, xb_offset, first', [
    pytest.param(2.0, 1.0, 'XA', id='xa_nearer_open'),
    pytest.param(1.0, 2.0, 'XB', id='xb_nearer_open'),
])
def __test_two_stop_exits_nearest_the_open_first__(runner, short, xa_offset, xb_offset, first):
    """
    Of two gapped stop exits the one nearest the open fills first and takes the oldest trade.

    T1 (1) and T2 (2) are open; XA (qty 1) and XB (qty 2) rest at two levels and bar 3
    opens beyond both. Under FIFO the first exit to fill closes T1.
    """
    run = runner(__test_helper_bars(105.0 if short else 95.0),
                 inputs={"short": short, "behind": False, "mode": "two_exits",
                         "exit_offset": xa_offset, "entry_offset": xb_offset})
    closed = []
    for _candle, _plot, new_closed in run.run_iter():
        closed.extend(new_closed)

    first_t1 = next(t for t in closed if t.entry_id == 'T1')
    assert first_t1.exit_id == first, [(t.entry_id, t.exit_id, abs(t.size)) for t in closed]
