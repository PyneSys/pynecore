"""
A stock traded 09:30-16:00 New York, requested from a live and from a backtest run.

Both runs read the same bars, so one table of expected values holds for both: a live
context has to pair its streamed bars with the chart exactly as a backtest pairs the
bars of its file.
"""
import itertools
import json
import sys
import time as clock
from collections.abc import Callable
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from pynecore.core.ohlcv import OHLCVWriter
from pynecore.core.plugin.live_provider import PluginSymbol
from pynecore.core.script_runner import LIVE_TRANSITION, ScriptRunner
from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
from pynecore.providers.replay import ReplayConfig
from pynecore.types.na import NA
from pynecore.types.ohlcv import OHLCV

NEW_YORK = ZoneInfo("America/New_York")
# The shortest time a context waits for a bar its stream does not have
SHORTEST_WAIT_SECONDS = 15.0


def ny(day: int, hour: int, minute: int = 0) -> int:
    """An instant of January 2025 by the New York clock, in epoch ms"""
    return int(datetime(2025, 1, day, hour, minute, tzinfo=NEW_YORK).timestamp() * 1000)


def stock_syminfo(ticker: str, period: str) -> SymInfo:
    """A US stock: Monday to Friday, 09:30-16:00 New York"""
    return SymInfo(
        prefix="EXCH", description="Stock", ticker=ticker, currency="USD", period=period,
        type="stock", mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=1.0,
        timezone="America/New_York", volumetype="base",
        opening_hours=[SymInfoInterval(day=d, start=time(9, 30), end=time(16, 0))
                       for d in range(5)],
        session_starts=[SymInfoSession(day=d, time=time(9, 30)) for d in range(5)],
        session_ends=[SymInfoSession(day=d, time=time(16, 0)) for d in range(5)],
    )


def bar(open_ms: int, price: float = 1.0) -> OHLCV:
    """A closed bar with one price"""
    return OHLCV(timestamp=open_ms, open=price, high=price, low=price, close=price, volume=1.0)


def run(script_path: Path, module_key: str, tmp_path: Path, *, live: bool, chart: SymInfo,
        chart_opens: list[int], history: int, feeds: dict[str, dict[int, float]],
        syminfo_of: Callable[[str, str], SymInfo] = stock_syminfo,
        warmup_until: int | None = None,
        ) -> tuple[list[dict], float]:
    """Run the script on the chart's bars.

    :param live: Stream the chart's bars after the first ``history`` ones and give every
        context a stream of its own, instead of a backtest over files.
    :param chart: The chart's symbol.
    :param chart_opens: Opens of the chart's bars.
    :param history: Number of chart bars in the history.
    :param feeds: ``"TICKER:timeframe"`` -> bar open -> close.
    :param syminfo_of: ``(ticker, timeframe) -> SymInfo`` of the contexts.
    :param warmup_until: A live context's bars opening before this instant are its warmup;
        ``None`` for the open of the first chart bar after the history.
    :return: The plots of every chart bar with ``None`` for na, and the seconds taken.
    """
    sys.modules.pop(script_path.stem, None)
    sys.modules.pop(module_key, None)
    security_data: dict[str, str | Path | PluginSymbol] = {}
    for key, prices in feeds.items():
        ticker, period = key.split(":")
        bars = [bar(open_ms, price) for open_ms, price in sorted(prices.items())]
        info = syminfo_of(ticker, period)
        stem = tmp_path / f"{ticker}_{period}"
        if live:
            # What had closed by the end of the chart's history is the warmup
            split = chart_opens[history] if warmup_until is None else warmup_until
            rows = [[b.timestamp, b.open, b.high, b.low, b.close, b.volume] for b in bars]
            fixture = stem.with_suffix(".json")
            fixture.write_text(json.dumps({"warmup": [r for r in rows if r[0] < split],
                                           "live": [r for r in rows if r[0] >= split]}))
            security_data[f"EXCH:{key}"] = PluginSymbol(
                provider_name="replay", symbol=ticker, timeframe=period,
                config=ReplayConfig(fixture_path=str(fixture)), syminfo=info)
        else:
            path = stem.with_suffix(".ohlcv")
            with OHLCVWriter(path, period) as writer:
                for b in bars:
                    writer.write(b)
            info.save_toml(path.with_suffix(".toml"))
            security_data[f"EXCH:{key}"] = str(path)
    chart_bars: list = [bar(open_ms) for open_ms in chart_opens]
    stream = (itertools.chain(chart_bars[:history], [LIVE_TRANSITION], chart_bars[history:])
              if live else chart_bars)
    started = clock.monotonic()
    runner = ScriptRunner(script_path, stream, chart, security_data=security_data, live=live,
                          last_bar_index=(history if live else len(chart_bars)) - 1,
                          last_bar_time=chart_opens[(history if live else len(chart_opens)) - 1])
    rows = [{title: None if isinstance(value, NA) or value != value else value
             for title, value in plots.items()} for _candle, plots in runner.run_iter()]
    return rows, clock.monotonic() - started
