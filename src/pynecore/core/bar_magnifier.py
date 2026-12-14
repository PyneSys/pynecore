"""
Bar Magnifier — groups lower-timeframe OHLCV candles into chart-timeframe windows.

Used by ScriptRunner when use_bar_magnifier=true: the script sees aggregated chart-TF
bars, while the broker emulator processes orders against each sub-bar for accurate fills.

Multi-period chart timeframes (nD/nW/nM, n > 1) live on the year-reset scheduled
grid (see the ``resampler`` module docs); 'observed' symbols (exchange-listed)
count the actual trading days seen in the sub-bar stream, which reproduces
TradingView's holiday-aware grid.
"""
from dataclasses import dataclass
from datetime import timezone as dt_timezone
from typing import Iterable, Iterator
from zoneinfo import ZoneInfo

from .aggregator import (
    VOLUME_ERROR_MAGNIFIER, _SourceBarEnd, _merge_candles, grid_session_starts,
)
from .resampler import (
    Resampler, ObservedDayCounter, grid_mode, overnight_opens, trading_day,
)
from .syminfo import SymInfoAnchor
# noinspection PyProtectedMember
from ..lib.timeframe import _process_tf
from ..types.ohlcv import OHLCV

__all__ = ['BarMagnifier', 'MagnifiedWindow']


@dataclass(slots=True)
class MagnifiedWindow:
    """A single chart-timeframe bar with its constituent sub-bars."""
    sub_bars: list[OHLCV]
    aggregated: OHLCV
    is_last_window: bool
    # Open time (ms) of the NEXT chart-timeframe window, 0 for the last one.
    # The peek-ahead below already holds it; HTF security confirmation reads it
    # to recognize a session that ended early (see ``lib._next_time``).
    next_time: int = 0


class BarMagnifier:
    """
    Groups sub-timeframe OHLCV candles into chart-timeframe windows.

    Uses Resampler for bar boundary alignment (same logic as aggregator.py);
    multi-period (nD/nW/nM) chart timeframes on 'observed' symbols count the
    actual trading days in the stream instead. Yields MagnifiedWindow objects
    with peek-ahead for last-window detection.
    """

    def __init__(
            self,
            ohlcv_iter: Iterable[OHLCV],
            chart_tf: str,
            tz: ZoneInfo | dt_timezone | None = None,
            session_starts: 'list | None' = None,
            opening_hours: 'list | None' = None,
            sym_type: str | None = None,
            source_tf: str | None = None,
            prefix: str | None = None,
            session_anchors: list[SymInfoAnchor] | None = None,
            corrections: dict | None = None,
    ):
        """
        :param ohlcv_iter: Iterator of sub-timeframe OHLCV candles
        :param chart_tf: Chart timeframe string (e.g., '60', '1D')
        :param tz: Timezone for day/week/month boundary alignment
        :param session_starts: Per-trading-day primary opens for intraday session
            anchoring and multi-period grids. ``None`` keeps the pure clock-floor
            (see :meth:`Resampler.get_bar_time`).
        :param opening_hours: ``SymInfo.opening_hours`` — trading-day roll source
            for multi-period (nD/nW/nM) grids.
        :param sym_type: ``SymInfo.type`` for :func:`grid_mode` classification of
            multi-period grids.
        :param source_tf: Sub-bar timeframe string. On D/W/M chart timeframes an
            intraday sub-bar belongs to the trading day its *last* instant falls
            into — the bar containing a session open starts the new day even when
            its timestamp precedes the open, and a session end inside the bar's
            span cuts it short (see :class:`~pynecore.core.aggregator._SourceBarEnd`).
            A multi-day sub-bar on an 'observed' nD chart counts as that many
            trading days.
        :param prefix: ``SymInfo.prefix``, the feed the sub-bars come from; a CFD
            feed has no exchange calendar and stays on the weekday grid.
        :param session_anchors: ``SymInfo.session_anchors`` of a regular-session symbol:
            TradingView's session starts and grid origins, which replace the ones derived
            from ``session_starts`` (the same grid as
            :func:`~pynecore.core.aggregator.aggregate_ohlcv`).
        :param corrections: ``SymInfo.session_corrections``: a corrected date's intraday
            grid keeps only the origins :func:`~pynecore.core.resampler.grid_origins_on`
            leaves standing.
        """
        self._ohlcv_iter = ohlcv_iter
        self._resampler = Resampler.get_resampler(chart_tf)
        self._tz = tz
        self._opening_hours = opening_hours
        self._corrections = corrections

        modifier, multiplier = _process_tf(chart_tf)
        self._modifier = modifier
        self._multiplier = multiplier
        self._grid_starts, self._grid_opens = grid_session_starts(
            modifier, session_anchors, session_starts, opening_hours)
        multi = modifier in ('D', 'W', 'M') and multiplier > 1
        self._mode = grid_mode(sym_type, opening_hours, prefix) if multi else None

        # The same session-capped last-instant resolver and observed day step as
        # ``aggregate_ohlcv``
        self._bar_end: _SourceBarEnd | None = None
        day_step = 1
        if modifier in ('D', 'W', 'M') and source_tf:
            src_mod, src_mult = _process_tf(source_tf)
            if src_mod in ('', 'S'):
                self._bar_end = _SourceBarEnd(source_tf, tz, opening_hours)
            elif src_mod == 'D':
                # Each nD sub-bar spans n trading days of the observed day count
                day_step = src_mult

        if multi and self._mode == 'observed':
            self._overnight = overnight_opens(opening_hours, session_starts)
            # Intraday sub-bars carry the end instants the holiday half-day fold
            # needs (a daily source stream is already folded).
            self._counter: ObservedDayCounter | None = ObservedDayCounter(
                tz, opening_hours, fold=self._bar_end is not None, step=day_step)
        else:
            self._overnight = {}
            self._counter = None

    def _key_and_stamp(self, candle: OHLCV) -> tuple[object, int]:
        """
        Grouping key and window-opening timestamp (milliseconds) for a sub-bar.

        For 'observed' multi-period grids the key counts the actual trading
        days and the window is stamped by its first sub-bar; everything else
        uses the scheduled-grid bar time as both.
        """
        # A D/W/M window takes an intraday sub-bar by its last instant
        last_ms = (candle.timestamp if self._bar_end is None
                   else self._bar_end.last_ms(candle.timestamp))
        if self._counter is not None:
            # The trading-day calendar works in seconds, OHLCV timestamps in ms.
            last_sec = last_ms // 1000
            td = trading_day(last_sec, self._tz, self._overnight)
            self._counter.ordinal(td, None if self._bar_end is None else last_sec + 1)
            key = self._counter.key(self._modifier, self._multiplier)
            return key, candle.timestamp

        bar_time = self._resampler.get_bar_time(
            last_ms, tz=self._tz,
            session_starts=self._grid_starts,
            opening_hours=self._opening_hours, mode=self._mode,
            session_opens=self._grid_opens, corrections=self._corrections)
        return bar_time, bar_time

    def __iter__(self) -> Iterator[MagnifiedWindow]:
        window: list[OHLCV] = []
        current_key: object | None = None
        window_stamp: int | None = None
        next_window: MagnifiedWindow | None = None

        for candle in self._ohlcv_iter:
            key, stamp = self._key_and_stamp(candle)

            if current_key is not None and key != current_key:
                # New bar boundary — flush current window
                new_window = MagnifiedWindow(
                    sub_bars=window,
                    aggregated=_merge_candles(window, window_stamp, volume_error=VOLUME_ERROR_MAGNIFIER),
                    is_last_window=False,
                )

                # Peek-ahead: yield the previous window (now we know it's not the last)
                if next_window is not None:
                    next_window.next_time = new_window.aggregated.timestamp
                    yield next_window
                next_window = new_window
                window = []
                window_stamp = None

            current_key = key
            if window_stamp is None:
                window_stamp = stamp
            window.append(candle)

        # Flush last window
        if window and window_stamp is not None:
            last_window = MagnifiedWindow(
                sub_bars=window,
                aggregated=_merge_candles(window, window_stamp, volume_error=VOLUME_ERROR_MAGNIFIER),
                is_last_window=True,
            )

            if next_window is not None:
                next_window.next_time = last_window.aggregated.timestamp
                yield next_window
            yield last_window
        elif next_window is not None:
            # Edge case: no trailing candles, previous window is the last
            next_window.is_last_window = True
            yield next_window
