"""
@pyne

Same-symbol contexts not tiled by chart bars
"""
from pynecore.lib import close, plot, request, script, syminfo


@script.indicator(title="Non-Tiling Same-Symbol Context", shorttitle="NTSS")
def main():
    # The chart's own symbol at "375" on a 30-minute chart: a period ends inside a
    # chart bar (06:15), so the chart bars cannot form it
    c375 = request.security(syminfo.tickerid, "375", close)
    # "120" is a whole multiple of 30: TradingView folds the chart bars into it
    c120 = request.security(syminfo.tickerid, "120", close)
    plot(c375, "c375")
    plot(c120, "c120")


# Every timestamp here is Unix MILLISECONDS.
__test_helper_T0 = 1_735_689_600_000  # 2025-01-01T00:00:00 UTC
__test_helper_MIN = 60_000
__test_helper_DAYS = 2
# The "375" periods of a 24/7 day restart at 00:00: 00:00, 06:15, 12:30, 18:45
__test_helper_PERIOD_STARTS = (0, 375, 750, 1125)


def __test_helper_chart_bars():
    from pynecore.types.ohlcv import OHLCV
    n = __test_helper_DAYS * 1440 // 30
    return [OHLCV(timestamp=__test_helper_T0 + i * 30 * __test_helper_MIN, open=1000.0 + i,
                  high=1000.5 + i, low=999.5 + i, close=1000.0 + i, volume=1.0)
            for i in range(n)]


def __test_helper_feed_bars():
    """The 15-minute feed the "375" context is given: closes no 30-minute bar has."""
    from pynecore.types.ohlcv import OHLCV
    n = __test_helper_DAYS * 1440 // 15
    return [OHLCV(timestamp=__test_helper_T0 + j * 15 * __test_helper_MIN, open=float(j),
                  high=j + 0.5, low=j - 0.5, close=float(j), volume=1.0)
            for j in range(n)]


def __test_helper_period_ends():
    """``(end_ms, close)`` of every "375" period, the close being its last 15-minute bar's."""
    ends = []
    for day in range(__test_helper_DAYS):
        for k, start in enumerate(__test_helper_PERIOD_STARTS):
            end = (__test_helper_PERIOD_STARTS[k + 1] if k + 1 < len(__test_helper_PERIOD_STARTS)
                   else 1440)
            last_feed_bar = (day * 1440 + end) // 15 - 1
            ends.append((__test_helper_T0 + (day * 1440 + end) * __test_helper_MIN,
                         float(last_feed_bar)))
    return ends


def __test_helper_write(path, bars, timeframe, syminfo):
    import copy
    from pynecore.core.ohlcv import OHLCVWriter
    with OHLCVWriter(path, timeframe) as w:
        for b in bars:
            w.write(b)
    si = copy.copy(syminfo)
    si.period = timeframe
    si.save_toml(path.with_suffix('.toml'))


def __test_helper_is_na(value):
    from pynecore.types.na import NA
    return isinstance(value, NA) or value != value


def __test_tiling_rule__():
    """Only an intraday whole multiple of the chart's timeframe is tiled by chart bars.

    Only an intraday timeframe that is a whole multiple of the chart's is tiled
    by chart bars; D/W/M and unparseable timeframes keep their notation rules."""
    # noinspection PyProtectedMember
    from pynecore.core.script_runner import _chart_bars_tile_period, _derives_from_chart_feed

    assert _chart_bars_tile_period("120", "30")
    assert _chart_bars_tile_period("1440", "30")
    assert _chart_bars_tile_period("60", "30S")
    assert not _chart_bars_tile_period("375", "30")
    assert not _chart_bars_tile_period("45S", "30S")
    assert _chart_bars_tile_period("D", "7")
    assert _chart_bars_tile_period("W", "45")

    sym = "BINANCE:BTCUSDT"
    assert _derives_from_chart_feed(sym, "120", False, sym, "30")
    assert not _derives_from_chart_feed(sym, "375", False, sym, "30")
    assert not _derives_from_chart_feed(sym, "D", False, sym, "30")


def __test_non_tiling_context_needs_a_feed__(runner, syminfo, tmp_path, log):
    """A non-tiling same-symbol context without a feed stops the run with R0026.

    Without a feed of its own, a non-tiling same-symbol context stops the run
    with R0026 instead of folding chart bars into a wrong series."""
    import pytest
    from pynecore.errorcodes import SecurityDataMissingError

    syminfo.period = "30"
    chart_path = tmp_path / "chart.ohlcv"
    __test_helper_write(chart_path, __test_helper_chart_bars(), "30", syminfo)
    r = runner(iter(__test_helper_chart_bars()), chart_data_path=chart_path)
    with pytest.raises(SecurityDataMissingError) as exc_info:
        for _ in r.run_iter():
            pass
    assert "375" in str(exc_info.value)
    log.info("non-tiling context without a feed raised R0026")


def __test_non_tiling_context_reads_its_feed__(runner, syminfo, tmp_path, log):
    """A non-tiling same-symbol context reads and aggregates its own finer feed.

    A non-tiling same-symbol context reads its own (finer) feed, aggregated on
    the daily-restarting grid, while a tiling one keeps folding the chart bars.

    MEASURED on BINANCE:BTCUSDT@30 (2026-12-05): TradingView's "375" context closes
    the 00:00 period at the 06:15 price, which no 30-minute bar closes at, and
    shows it from the 06:00 chart bar on; given TradingView's "375" series as its
    feed, PyneCore matches every field on all 33784 common bars.
    """
    syminfo.period = "30"
    chart_path = tmp_path / "chart.ohlcv"
    feed_path = tmp_path / "feed15.ohlcv"
    chart_bars = __test_helper_chart_bars()
    __test_helper_write(chart_path, chart_bars, "30", syminfo)
    __test_helper_write(feed_path, __test_helper_feed_bars(), "15", syminfo)

    tickerid = f"{syminfo.prefix}:{syminfo.ticker}"
    r = runner(iter(chart_bars), chart_data_path=chart_path,
               security_data={f"{tickerid}:375": str(feed_path.with_suffix(''))})
    ends = __test_helper_period_ends()
    checked = 0
    for candle, values in r.run_iter():
        bar_end = candle.timestamp + 30 * __test_helper_MIN
        closed = [c for end, c in ends if end <= bar_end]
        value = values.get("c375")
        if not closed:
            assert __test_helper_is_na(value), f"{candle.timestamp}: {value} before any close"
        else:
            assert value == closed[-1], f"{candle.timestamp}: c375 {value} != {closed[-1]}"
            checked += 1
        # "120" stays folded from the chart bars: its close is the chart's own
        i = (candle.timestamp - __test_helper_T0) // (30 * __test_helper_MIN)
        if i % 4 == 3:
            assert values.get("c120") == chart_bars[i].close, \
                f"{candle.timestamp}: c120 {values.get('c120')} != {chart_bars[i].close}"
    assert checked > 0
    log.info("non-tiling context read its own feed on %d bars", checked)


def __test_non_tiling_heikinashi_needs_a_feed__(runner, syminfo, tmp_path):
    """A non-tiling Heikin Ashi context of the chart's symbol needs a feed too.

    A Heikin Ashi context of the chart's own symbol is no exception: its "375"
    periods end inside a chart bar too, so it needs a feed of its own, while a
    tiling "120" one keeps deriving from the chart feed."""
    import pytest
    from pynecore.errorcodes import SecurityDataMissingError
    from pynecore.lib.ticker import heikinashi

    syminfo.period = "30"
    chart_path = tmp_path / "chart.ohlcv"
    __test_helper_write(chart_path, __test_helper_chart_bars(), "30", syminfo)
    r = runner(iter(__test_helper_chart_bars()), chart_data_path=chart_path)
    ha = heikinashi(f"{syminfo.prefix}:{syminfo.ticker}")

    # noinspection PyProtectedMember
    resolved = r._resolve_security_data({'ha120': {'symbol': ha, 'timeframe': "120"}})
    assert resolved == {'ha120': str(chart_path)}
    with pytest.raises(SecurityDataMissingError):
        # noinspection PyProtectedMember
        r._resolve_security_data({'ha375': {'symbol': ha, 'timeframe': "375"}})


def __test_non_dividing_feed_is_refused__(runner, syminfo, tmp_path):
    """A finer feed whose bars do not divide the context's periods is refused.

    A finer feed whose bars do not divide the context's periods is refused: a
    30-minute bar of 06:00 would put its prices into the "375" period ending at 06:15."""
    import pytest
    from pynecore.errorcodes import InvalidDataError

    syminfo.period = "30"
    chart_path = tmp_path / "chart.ohlcv"
    feed_path = tmp_path / "feed30.ohlcv"
    chart_bars = __test_helper_chart_bars()
    __test_helper_write(chart_path, chart_bars, "30", syminfo)
    __test_helper_write(feed_path, chart_bars, "30", syminfo)

    tickerid = f"{syminfo.prefix}:{syminfo.ticker}"
    r = runner(iter(chart_bars), chart_data_path=chart_path,
               security_data={f"{tickerid}:375": str(feed_path.with_suffix(''))})
    with pytest.raises(InvalidDataError) as exc_info:
        for _ in r.run_iter():
            pass
    assert "do not divide the 375 periods" in str(exc_info.value)


def __test_coarser_feed_is_refused__(runner, syminfo, tmp_path):
    """A chart-symbol feed coarser than the context's periods is refused.

    A feed of the chart's own symbol coarser than the context's intraday periods
    is refused: its 480-minute bars cannot stand for "375" periods."""
    import pytest
    from pynecore.errorcodes import InvalidDataError
    from pynecore.types.ohlcv import OHLCV

    syminfo.period = "30"
    chart_path = tmp_path / "chart.ohlcv"
    feed_path = tmp_path / "feed480.ohlcv"
    chart_bars = __test_helper_chart_bars()
    __test_helper_write(chart_path, chart_bars, "30", syminfo)
    feed_bars = [OHLCV(timestamp=__test_helper_T0 + j * 480 * __test_helper_MIN, open=float(j),
                       high=j + 0.5, low=j - 0.5, close=float(j), volume=1.0)
                 for j in range(__test_helper_DAYS * 3)]
    __test_helper_write(feed_path, feed_bars, "480", syminfo)

    tickerid = f"{syminfo.prefix}:{syminfo.ticker}"
    r = runner(iter(chart_bars), chart_data_path=chart_path,
               security_data={f"{tickerid}:375": str(feed_path.with_suffix(''))})
    with pytest.raises(InvalidDataError) as exc_info:
        for _ in r.run_iter():
            pass
    assert "480 bars are coarser than the 375 periods" in str(exc_info.value)
