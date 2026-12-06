"""
@pyne

Length 1 runs the full computation
"""
from pynecore.lib import script, log, bar_index, ta, na, close, high, low


@script.indicator(title="Length One Full Step", shorttitle="len1_full")
def main():
    # TradingView runs the full computation at length 1 too; no builtin takes a
    # shortcut there. Measured on CAPITALCOM:EURUSD 30 (300 bars, 2026-12-02), every
    # value and sign below bit-identical:
    # - rma's step ``(prev * 0 + source) / 1`` turns a -0.0 source into +0.0;
    # - median keeps the -0.0, and on an na bar answers the last non-na value;
    # - dev is na on an na bar and 0.0 otherwise;
    # - linreg over a single point is na;
    # - wpr is ``100 * (close - high) / (high - low)``, not the close.
    z = 5.0 if bar_index % 2 == 0 else close * 0.0 * -1.0
    n = na if bar_index % 3 == 0 else close * 1000.0

    r = ta.rma(z, 1)
    mz = ta.median(z, 1)
    mn = ta.median(n, 1)
    dn = ta.dev(n, 1)
    dc = ta.dev(close, 1)
    lr = ta.linreg(close, 1, 0)
    w = ta.wpr(1)

    if bar_index == 3 or bar_index == 4:
        log.info("{0}|{1}|{2}|{3}|{4}|{5}|{6}", 1.0 / r < 0, 1.0 / mz < 0,
                 mn == close * 1000.0, na(dn), dc, na(lr),
                 w == 100 * (close - high) / (high - low))


def __test_length_one_full_step__(runner, dummy_ohlcv_iter, file_reader, log_comparator):
    """ Length 1 runs the full computation, as on TradingView """
    tv_log_out = file_reader(subdir="data", suffix=".txt")
    run_iter = runner(dummy_ohlcv_iter).run_iter()
    with log_comparator(tv_log_out):
        for _ in range(6):
            next(run_iter)
