"""
@pyne

``hlcc4`` as a direct source and as a source input
"""
from pynecore.lib import script, plot, input, hlcc4, close
from pynecore.types import Series


@script.indicator(title="hlcc4 source input", shorttitle="hlcc4_in")
def main(
        src_input: Series[float] = input(hlcc4, "Source"),
        src_source: Series[float] = input.source(hlcc4, "Source 2"),
        src_close: Series[float] = input.source(close, "Source 3"),
):
    plot(hlcc4, "direct")
    plot(src_input, "input")
    plot(src_source, "input_source")
    plot(src_close, "close")


def __test_hlcc4_direct_and_source_input__(runner):
    """ A direct hlcc4 is (h + l + 2 * c) / 4, a source input set to hlcc4 is (h + l + c + c) / 4 """
    from datetime import datetime, UTC

    from pynecore.types.ohlcv import OHLCV

    base = int(datetime.fromisoformat("2025-01-01T00:30:00").replace(tzinfo=UTC).timestamp())

    # BINANCE:BTCUSDT 30, 2025-01-01 00:30 UTC: one of the bars where the two summation
    # orders round differently. TradingView probes (v5 and v6) read the direct series
    # with ``2 * close`` and every source input with ``close + close``.
    candles = [
        OHLCV(timestamp=base, open=93761.9, high=94509.42, low=93761.89, close=94401.14,
              volume=484.71588),
    ]

    plots = [_plot for _candle, _plot in runner(iter(candles)).run_iter()]

    assert plots[0]["direct"] == 94268.39749999999, repr(plots[0]["direct"])
    assert plots[0]["input"] == 94268.3975, repr(plots[0]["input"])
    assert plots[0]["input_source"] == 94268.3975, repr(plots[0]["input_source"])
    assert plots[0]["close"] == 94401.14, repr(plots[0]["close"])
