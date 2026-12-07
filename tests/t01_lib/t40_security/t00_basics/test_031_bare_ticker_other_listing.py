"""
@pyne

The chart's bare ticker mapped to a data file of another listing
"""
from pynecore.lib import close, plot, request, script, syminfo, timeframe


@script.indicator(title="Bare Ticker Other Listing", shorttitle="BTOL")
def main():
    plot(request.security(syminfo.ticker, timeframe.period, close), title="Sec")


def __test_helper_run(csv_reader, runner, prefix):
    """Run the script on a chart named ``<prefix>:ADVN.NY``, the bare ticker mapped to
    the USI:ADVN.NY file, and return ``(bar time, chart close, Sec)`` per bar."""
    from pathlib import Path

    from pynecore.types.na import NA

    data_dir = Path(__file__).parent / "data"
    rows = []
    with csv_reader('advance_decline_ratio.csv', subdir="data") as cr:
        r = runner(
            cr,
            syminfo_override=dict(timezone="US/Eastern", prefix=prefix, ticker="ADVN.NY"),
            security_data={"ADVN.NY": str(data_dir / "USI_ADVN_NY")},
        )
        for candle, plot_values in r.run_iter():
            sec = plot_values.get('Sec')
            if sec is not None and not isinstance(sec, NA):
                rows.append((candle.timestamp, candle.close, sec))
    return rows


def __test_bare_ticker_mapped_to_another_listing_reads_the_file__(csv_reader, runner, log):
    """A bare chart ticker mapped to another listing's file reads that file."""
    from pathlib import Path

    from pynecore.core.ohlcv import OHLCVReader

    with OHLCVReader(Path(__file__).parent / "data" / "USI_ADVN_NY.ohlcv") as reader:
        file_close = {c.timestamp: c.close for c in reader}

    rows = __test_helper_run(csv_reader, runner, "TEST")
    compared = [(t, sec) for t, _, sec in rows if t in file_close]
    assert compared, "no Sec value fell on a bar of the mapped file"
    for t, sec in compared:
        assert sec == file_close[t], f"bar {t}: Sec={sec} != mapped file close={file_close[t]}"
    assert any(chart != sec for _, chart, sec in rows), "Sec equals the chart close on every bar"
    log.info(f"Bare ticker read the other listing's file on {len(compared)} bars")


def __test_bare_ticker_mapped_to_its_own_listing_stays_the_chart__(csv_reader, runner, log):
    """A bare chart ticker mapped to the chart's own listing stays the chart."""
    rows = __test_helper_run(csv_reader, runner, "USI")
    assert rows, "every Sec value was na"
    for t, chart, sec in rows:
        assert sec == chart, f"bar {t}: Sec={sec} != chart close={chart}"
    log.info(f"Bare ticker stayed the chart instrument on {len(rows)} bars")
