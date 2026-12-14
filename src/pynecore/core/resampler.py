from datetime import datetime, timedelta, timezone as dt_timezone, date, time as dt_time
from collections.abc import Iterable, Mapping, Sequence
from typing import ClassVar, TYPE_CHECKING
from functools import lru_cache
from zoneinfo import ZoneInfo

from ..lib import timeframe as tf_module
# noinspection PyProtectedMember
from .syminfo import SessionAnchors, resolve_session_anchors, _trades_between

if TYPE_CHECKING:
    from .syminfo import SymInfoSession, SymInfoInterval

# Resolved session anchors per (session_starts, opening_hours) template, matched by
# identity: ``id`` keys with the template objects held, so an id is never reused
_ANCHOR_MEMO: dict[tuple[int, int], tuple[object, object, list]] = {}
_ANCHOR_MEMO_MAX = 64


def _resolved_anchors(session_starts: 'list[SymInfoSession]',
                      opening_hours: 'list[SymInfoInterval]') -> 'list[SymInfoSession]':
    """
    TradingView's session anchors of a template, derived once per template object.

    :param session_starts: ``SymInfo.session_starts``, or :class:`SessionAnchors`
                           resolved already, which are returned unchanged
    :param opening_hours: ``SymInfo.opening_hours``
    :return: The anchors, see :func:`~pynecore.core.syminfo.resolve_session_anchors`
    """
    if isinstance(session_starts, SessionAnchors):
        # Resolved already: an explicit anchor on a provider's reopening stays put
        return session_starts
    key = (id(session_starts), id(opening_hours))
    hit = _ANCHOR_MEMO.get(key)
    if hit is not None and hit[0] is session_starts and hit[1] is opening_hours:
        return hit[2]
    _, grid = resolve_session_anchors(None, list(session_starts), list(opening_hours))
    if len(_ANCHOR_MEMO) >= _ANCHOR_MEMO_MAX:
        _ANCHOR_MEMO.clear()
    _ANCHOR_MEMO[key] = (session_starts, opening_hours, grid)
    return grid


@lru_cache(maxsize=512)
def _candidate_opens_sec(
        ordinal: int,
        tz: ZoneInfo | dt_timezone | None,
        session_starts: 'tuple[SymInfoSession, ...]',
) -> tuple[int, ...]:
    """
    Session opens that may anchor a bar on the local date ``ordinal``, newest first.

    A session shorter than 24h is anchored either by an open on the bar's own local
    date or by one on the day before, so both days' opens are resolved together.
    They depend on the calendar day alone, never on the bar, and building them
    means one ``datetime`` construction plus a ``timestamp()`` per declared session
    — which a per-bar caller repeats identically for every bar of the same day.

    :param ordinal: Proleptic Gregorian ordinal of the bar's local date.
    :param tz: Exchange timezone the opens are stamped in. ``None`` uses local time.
    :param session_starts: Per-trading-day primary opens (``SymInfoSession``).
    :return: Opening instants in epoch seconds, sorted newest first.
    """
    local_date = date.fromordinal(ordinal)
    opens: list[int] = []
    for delta in (0, 1):
        d = local_date - timedelta(days=delta)
        weekday = d.weekday()
        for s in session_starts:
            if s.day != weekday:
                continue
            opens.append(int(datetime(
                d.year, d.month, d.day,
                s.time.hour, s.time.minute, s.time.second,
                tzinfo=tz,
            ).timestamp()))
    opens.sort(reverse=True)
    return tuple(opens)


def grid_origins_on(
        day: date,
        origins: 'Iterable[SymInfoSession]',
        corrections: 'Mapping[date, Sequence[SymInfoInterval]] | None',
) -> tuple[dt_time, ...]:
    """
    The times of day the weekly grid origins ``origins`` stand at on the date ``day``.

    An origin restarts the grid after a pause of the weekly schedule. On a corrected date
    (an explicit correction, or a date of an older session era as ``corrections.get``
    answers it) whose hours trade through that pause, the origin is no origin: one strictly
    inside a session opening on that date is dropped. MEASURED (TradingView, TVC:VIX
    15/30/60, 2025): on the 02:15-10:30 CT holiday sessions the 30 and 60 grids run on from
    02:15 through 08:30 (30: 07:45, 08:15, 08:45), while the early-close dates, whose
    corrected hours keep the 08:26-08:30 pause, restart them at 08:30.

    The one rule of every consumer of the grid: the bar stamps
    (:meth:`Resampler.get_bar_time`) and the context bar closes
    (:func:`~pynecore.core.security._day_bucket_bounds`) must agree on it.

    :param day: The exchange-local calendar date.
    :param origins: Weekly grid origins (``SymInfoSession``), any weekday.
    :param corrections: ``SymInfo.session_corrections``, or ``None``.
    :return: The origins of ``day``'s weekday that stand on ``day``, as times of day.
    """
    weekday = day.weekday()
    times = tuple(origin.time for origin in origins if origin.day == weekday)
    if not times or not corrections:
        return times
    corrected = corrections.get(day)
    if corrected is None:
        return times
    spans = []
    for interval in corrected:
        if interval.day != weekday:
            continue
        start = interval.start.hour * 3600 + interval.start.minute * 60 + interval.start.second
        end = interval.end.hour * 3600 + interval.end.minute * 60 + interval.end.second
        if crosses_midnight(interval.start, interval.end):
            end += 86400
        spans.append((start, end))
    return tuple(t for t in times
                 if not any(start < t.hour * 3600 + t.minute * 60 + t.second < end
                            for start, end in spans))


# Candidate opens of corrected templates per (ordinal, tz, session_starts, corrections
# id), matched by identity: the corrections object is held, so an id is never reused
_CORRECTED_OPENS_MEMO: dict[tuple, tuple[object, tuple[int, ...]]] = {}
_CORRECTED_OPENS_MEMO_MAX = 4096


def _corrected_candidate_opens_sec(
        ordinal: int,
        tz: ZoneInfo | dt_timezone | None,
        session_starts: 'tuple[SymInfoSession, ...]',
        corrections: 'Mapping[date, Sequence[SymInfoInterval]]',
) -> tuple[int, ...]:
    """
    :func:`_candidate_opens_sec` of a symbol with session corrections: each of the two
    dates keeps only the opens :func:`grid_origins_on` leaves standing on it.

    :param ordinal: Proleptic Gregorian ordinal of the bar's local date.
    :param tz: Exchange timezone the opens are stamped in. ``None`` uses local time.
    :param session_starts: Per-trading-day primary opens (``SymInfoSession``).
    :param corrections: ``SymInfo.session_corrections``.
    :return: Opening instants in epoch seconds, sorted newest first.
    """
    key = (ordinal, tz, session_starts, id(corrections))
    hit = _CORRECTED_OPENS_MEMO.get(key)
    if hit is not None and hit[0] is corrections:
        return hit[1]
    local_date = date.fromordinal(ordinal)
    opens: list[int] = []
    for delta in (0, 1):
        d = local_date - timedelta(days=delta)
        for t in grid_origins_on(d, session_starts, corrections):
            opens.append(int(datetime(
                d.year, d.month, d.day, t.hour, t.minute, t.second, tzinfo=tz,
            ).timestamp()))
    opens.sort(reverse=True)
    result = tuple(opens)
    if len(_CORRECTED_OPENS_MEMO) >= _CORRECTED_OPENS_MEMO_MAX:
        _CORRECTED_OPENS_MEMO.clear()
    _CORRECTED_OPENS_MEMO[key] = (corrections, result)
    return result


def _session_anchor_sec(
        t_sec: int,
        tz: ZoneInfo | dt_timezone | None,
        session_starts: 'list[SymInfoSession]',
        corrections: 'Mapping[date, Sequence[SymInfoInterval]] | None' = None,
) -> int:
    """
    Epoch seconds of the session open anchoring ``t_sec``'s trading session.

    Returns the opening instant of the trading session that *contains* ``t_sec`` —
    for overnight sessions this is the previous evening's open. Used to align
    intraday HTF bars to the session open the way TradingView does, instead of
    flooring to the UTC clock.

    Sessions are assumed shorter than 24h, so the containing open lies on the bar's
    local date or the one before it. Falls back to ``0`` — which makes the caller
    reproduce the plain UTC clock-floor — when no declared session covers ``t_sec``.

    :param t_sec: Bar timestamp in epoch seconds.
    :param tz: Exchange timezone for locating session opens. ``None`` uses local time.
    :param session_starts: Per-trading-day primary opens (``SymInfoSession``).
    :param corrections: ``SymInfo.session_corrections``: a corrected date keeps only the
                        opens :func:`grid_origins_on` leaves standing on it.
    :return: Anchor (session-open) time in epoch seconds, or 0 if none applies.
    """
    if tz is not None:
        local_date = datetime.fromtimestamp(t_sec, tz=tz).date()
    else:
        local_date = datetime.fromtimestamp(t_sec).date()

    if corrections:
        opens = _corrected_candidate_opens_sec(
            local_date.toordinal(), tz, tuple(session_starts), corrections)
    else:
        opens = _candidate_opens_sec(local_date.toordinal(), tz, tuple(session_starts))
    for open_sec in opens:
        if open_sec <= t_sec:
            return open_sec
    return 0


#
# Multi-period (nD/nW/nM) scheduled grid — TradingView counts *scheduled trading
# days* on a per-exchange calendar, restarts the counter at each year's first
# scheduled day, and stamps every period with its first scheduled day's session
# open (synthetic when that day has no data). Which days are scheduled depends
# on the market:
#
#   'calendar' — 24/7 markets (crypto): every calendar day. Pure arithmetic,
#                exact for any data window.
#   'weekday'  — FX and CFD feeds: every Mon-Fri weekday. TradingView has no
#                holiday calendar for them, so Dec 25 / Jan 1 consume a grid
#                slot even with no data. A CFD broker's stock and index feeds
#                (CAPITALCOM:AAPL, US500, GOLD) are typed as the underlying but
#                carry no exchange calendar either, so the feed decides, not the
#                type. Pure arithmetic, exact for any data window.
#   'observed' — exchange-listed symbols (futures, stocks): TradingView's real
#                holiday calendar, which we don't have — but the daily data is
#                its realization, so counting actual trading days reproduces it
#                (verified 100% on CME 2022+, NASDAQ:AAPL 2000-2026). Needs the
#                data stream; the arithmetic here serves only as the dataless
#                fallback.
#
# Verified against TradingView: OANDA/CAPITALCOM EURUSD 5D 2002-2026 (weekday,
# 100%), BINANCE:BTCUSDT 5D 2017-2026 (calendar, 100%), CME_MINI:RTY1! 5D/2D/6D
# 2022-2026 (observed, 100%), RTY 3W/3M (week/month grids) and NASDAQ:AAPL
# 2D-7D 1980-2026 (observed; TradingView's exchange calendar starts in 2000 --
# before it the grid is the weekday one -- and it lists no unscheduled closure
# before 2019, so the days of 2001-09-11, 2012-10-29 and 2018-12-05 keep their
# grid slot there while the observed count skips them).
#
# On intraday charts a chart bar belongs to the period its *last* instant falls
# into: the bar containing a session open is the new trading day's first bar
# even when its own timestamp precedes the open (CAPITALCOM EURUSD opens
# Mon-Thu at 17:05 ET — on a 240-minute grid the 17:00 bar starts the new day).
# The functions below map plain instants to the grid; callers resolve chart
# bars by passing ``bar open + chart span - 1``. D/W/M chart bars are
# session-aligned by construction and need no offset.
#


# Feeds without an exchange holiday calendar: every weekday is a scheduled
# trading day whatever the symbol's type. MEASURED (TradingView, 2026-09-26):
# CAPITALCOM:AAPL, GOLD and US500 2D/3D bars count Dec 25 and Jan 1 as grid
# slots, NASDAQ:AAPL's skip them.
_CALENDARLESS_FEEDS = frozenset({'CAPITALCOM'})


def grid_mode(sym_type: str | None,
              opening_hours: 'list[SymInfoInterval] | None',
              prefix: str | None = None) -> str:
    """
    Classify the symbol's scheduled-trading-day calendar.

    :param sym_type: ``SymInfo.type`` (e.g. "forex", "futures", "crypto")
    :param opening_hours: ``SymInfo.opening_hours`` intervals
    :param prefix: ``SymInfo.prefix``, the feed the symbol comes from
    :return: ``'calendar'``, ``'weekday'`` or ``'observed'``
    """
    if opening_hours:
        days = {day for day, _start, _end in opening_hours}
        if len(days) == 7:
            return 'calendar'
    if sym_type in ('crypto', 'spot', 'swap'):
        return 'calendar'
    if sym_type == 'forex' or prefix in _CALENDARLESS_FEEDS:
        return 'weekday'
    return 'observed'


# Three midnight-crossing predicates on a session interval's (start, end)
# times-of-day. They are deliberately distinct rules — kept here as the single
# definition each so the same test is never re-spelled slightly differently
# across modules (the historical source of trading-day grouping bugs):
#
#   crosses_midnight   end <= start            the interval ends on the next
#                                              calendar day (close cap, security)
#   rolls_trading_day  crosses & not midnight  the open belongs to the next
#                                              trading day (overnight roll)
#
# The strict ``end < start`` session-overlap test (``lib.timeframe`` /
# ``lib.session``) is a third, genuinely different rule and stays inline there.


def crosses_midnight(start: dt_time, end: dt_time) -> bool:
    """
    Whether a session interval ends on the next calendar day.

    :param start: Interval open time-of-day
    :param end: Interval close time-of-day
    :return: ``True`` when the close is at or before the open
    """
    return end <= start


def rolls_trading_day(start: dt_time, end: dt_time) -> bool:
    """
    Whether an overnight session open rolls the trading day forward.

    An interval rolls the trading day when it crosses midnight but does not open
    exactly at midnight (a ``00:00`` open belongs to its own calendar day).

    :param start: Interval open time-of-day
    :param end: Interval close time-of-day
    :return: ``True`` for evening opens of the following trading day
    """
    return crosses_midnight(start, end) and not (
        start.hour == 0 and start.minute == 0 and start.second == 0)


def overnight_opens(
        opening_hours: 'list[SymInfoInterval] | None',
        session_starts: 'list[SymInfoSession] | None' = None) -> dict[int, dt_time]:
    """
    Earliest trading-day-rolling session open per open-weekday.

    Only sessions that roll the trading day count (:func:`rolls_trading_day`) —
    same rule as ``lib.time_tradingday``. Without ``opening_hours`` the overnight
    status is inferred from ``session_starts`` alone: an open at or after 12:00
    is an evening open of the next trading day (true for every overnight market
    we know — CME 17:00, FX 17:00 — while day sessions open in the morning).

    With both, a session start in the closed span right before a rolling open (a
    resolved session anchor, see :func:`~pynecore.core.syminfo.resolve_session_anchors`)
    takes its place.

    :param opening_hours: ``SymInfo.opening_hours`` (preferred source)
    :param session_starts: ``SymInfo.session_starts`` fallback
    :return: weekday -> earliest rolling open time
    """
    res: dict[int, dt_time] = {}
    if opening_hours:
        for day, start, end in opening_hours:
            if rolls_trading_day(start, end):
                cur = res.get(day)
                if cur is None or start < cur:
                    res[day] = start
        if session_starts:
            # A session anchor in the pause before the rolling open starts the trading
            # day already (TradingView's 17:00 session start of a 17:05 reopening)
            for day, start in list(res.items()):
                earlier = [t for d, t in session_starts
                           if d == day and t < start
                           and not _trades_between(opening_hours, day, t, start)]
                if earlier and (day, start) not in session_starts:
                    res[day] = max(earlier)
    elif session_starts:
        for day, start in session_starts:
            if start.hour >= 12:
                cur = res.get(day)
                if cur is None or start < cur:
                    res[day] = start
    return res


def overnight_starts_by_weekday(
        opening_hours: 'list[SymInfoInterval] | None') -> dict[int, list[dt_time]]:
    """
    All trading-day-rolling session opens per open-weekday (list shape).

    Same selection as :func:`overnight_opens` (:func:`rolls_trading_day`) but
    keeps every rolling open, not just the earliest — the per-bar overnight-roll
    code in ``lib.time_tradingday`` / ``lib.time_close`` walks the full list.

    :param opening_hours: ``SymInfo.opening_hours``
    :return: weekday -> list of rolling open times
    """
    res: dict[int, list[dt_time]] = {}
    if opening_hours:
        for day, start, end in opening_hours:
            if rolls_trading_day(start, end):
                res.setdefault(day, []).append(start)
    return res


def close_table_by_weekday(
        opening_hours: 'list[SymInfoInterval]',
        overnight_by_wd: dict[int, list[dt_time]]) -> dict[int, tuple[dt_time, int]]:
    """
    Per-trading-day-weekday closing instant of the session that ends that day.

    Each interval's end is assigned to the trading day it closes — rolled to the
    next day when the end lies inside an overnight session — and the latest end
    per trading day wins (a lunch-break morning end loses to the afternoon
    close). The result maps a trading day's weekday to its close as a
    ``(time-of-day, calendar-day offset from the trading-day date)`` pair.

    :param opening_hours: ``SymInfo.opening_hours`` (``SymInfoInterval`` list)
    :param overnight_by_wd: Rolling opens from :func:`overnight_starts_by_weekday`
    :return: trading-day weekday -> (close time-of-day, +days offset)
    """
    midnight = dt_time(0, 0, 0)
    best: dict[int, tuple[int, dt_time, int]] = {}  # td_wd -> (sort key, tod, +days)
    for day, start, end in opening_hours:
        crosses = crosses_midnight(start, end)  # the interval ends next calendar day
        if end == midnight:
            # The instant just before the end is still on the opening day
            eps_day = day
            rolled = bool(overnight_by_wd.get(eps_day))
        else:
            eps_day = (day + 1) % 7 if crosses else day
            rolled = any(end > o for o in overnight_by_wd.get(eps_day, ()))
        td_wd = (eps_day + 1) % 7 if rolled else eps_day
        end_cal_day = (day + 1) % 7 if crosses else day
        offset = (end_cal_day - td_wd) % 7
        key = offset * 86_400 + end.hour * 3600 + end.minute * 60 + end.second
        prev = best.get(td_wd)
        if prev is None or key > prev[0]:
            best[td_wd] = (key, end, offset)
    return {wd: (tod, offset) for wd, (_key, tod, offset) in best.items()}


def trading_day(ts_sec: float, tz: ZoneInfo | dt_timezone | None,
                overnight: dict[int, dt_time]) -> date:
    """
    Calendar date of the trading day a timestamp belongs to.

    A bar at or after its weekday's overnight session open belongs to the next
    calendar day (CME Sunday 17:00 open -> Monday's trading day).

    :param ts_sec: Timestamp in epoch seconds
    :param tz: Exchange timezone (``None`` uses the system's local timezone)
    :param overnight: Per-weekday rolling opens from :func:`overnight_opens`
    :return: The trading day's calendar date
    """
    dt_loc = datetime.fromtimestamp(ts_sec, tz)
    d = dt_loc.date()
    if overnight:
        t0 = overnight.get(dt_loc.weekday())
        if t0 is not None and dt_loc.time() >= t0:
            d += timedelta(days=1)
    return d


def trading_day_span_sec(d: date, tz: ZoneInfo | dt_timezone | None,
                         overnight: dict[int, dt_time]) -> tuple[int, int] | None:
    """
    Instants :func:`trading_day` assigns to ``d``, as one epoch-second interval.

    In wall-clock terms trading day ``d`` runs from the overnight open of the calendar
    day before ``d`` (``d``'s own midnight when that day has none) to ``d``'s overnight
    open (the next midnight when it has none). Both boundaries are converted to instants,
    and the instants between them belong to ``d`` as long as the zone changes its UTC
    offset at most once inside that span of at most two days.

    :param d: Trading day date
    :param tz: Exchange timezone (``None`` uses the system's local timezone)
    :param overnight: Per-weekday rolling opens from :func:`overnight_opens`
    :return: ``(start, end)`` in epoch seconds, end exclusive. ``None`` when a boundary
             wall time is repeated or skipped by a DST change, or is not a whole
             second: the boundary then has no single instant.
    """
    prev = d - timedelta(days=1)
    t0 = overnight.get(prev.weekday())
    if t0 is None:
        start = datetime(d.year, d.month, d.day, tzinfo=tz)
    else:
        start = datetime(prev.year, prev.month, prev.day,
                         t0.hour, t0.minute, t0.second, t0.microsecond, tzinfo=tz)
    t1 = overnight.get(d.weekday())
    if t1 is None:
        nxt = d + timedelta(days=1)
        end = datetime(nxt.year, nxt.month, nxt.day, tzinfo=tz)
    else:
        end = datetime(d.year, d.month, d.day,
                       t1.hour, t1.minute, t1.second, t1.microsecond, tzinfo=tz)
    if start.microsecond or end.microsecond:
        return None
    start_sec = start.timestamp()
    end_sec = end.timestamp()
    # A wall time maps to one instant exactly when both folds agree on it
    if (start.replace(fold=1).timestamp() != start_sec
            or end.replace(fold=1).timestamp() != end_sec):
        return None
    return int(start_sec), int(end_sec)


def weekday_ordinal(d: date) -> int:
    """
    Index of ``d`` among its year's Mon-Fri weekdays (Jan 1 weekday = 0).

    :param d: A weekday date
    :return: 0-based scheduled-day ordinal in the 'weekday' grid
    """
    days = (d - date(d.year, 1, 1)).days
    weeks, rem = divmod(days, 7)
    n = weeks * 5
    w0 = date(d.year, 1, 1).weekday()
    for i in range(rem):
        if (w0 + i) % 7 < 5:
            n += 1
    return n


def weekday_from_ordinal(year: int, idx: int) -> date:
    """
    Inverse of :func:`weekday_ordinal`: the year's ``idx``-th Mon-Fri weekday.

    :param year: Calendar year
    :param idx: 0-based weekday ordinal
    :return: The weekday's date
    """
    jan1 = date(year, 1, 1)
    w0 = jan1.weekday()
    base = jan1 + timedelta(days=0 if w0 < 5 else 7 - w0)
    weeks, rem = divmod(idx, 5)
    base += timedelta(weeks=weeks)
    bw = base.weekday()
    return base + timedelta(days=rem if bw + rem <= 4 else rem + 2)


_DAY_END_MARKER = dt_time(23, 59, 59)


def trading_day_end_sec(d: date, tz: ZoneInfo | dt_timezone | None,
                        opening_hours: 'list[SymInfoInterval] | None') -> int | None:
    """
    Epoch seconds of the scheduled end of trading day ``d``.

    The day ends with the last of its sessions: a rolling (overnight) interval
    belongs to the trading day it opens into and ends the following weekday, a
    bounded day session ends on its own weekday. A round-the-clock interval
    (``00:00-00:00``) has no meaningful end inside the day and is skipped, which
    keeps 24/7 feeds on the plain open-driven model. A ``23:59:59`` end is PyneCore's
    end-of-day marker for a round-the-clock schedule, so that session really ends at
    midnight.

    TradingView closes a daily bar at this instant, which :func:`trading_day`
    cannot express — it answers with a calendar date, derived from opens alone.
    The last trading day of an overnight market's week makes the gap obvious: it
    opens the previous evening and ends when the week closes, without any open of
    its own (FX runs Sunday 17:00 -> Friday 17:00, so nothing opens on a Friday).

    :param d: Trading day date
    :param tz: Exchange timezone (``None`` uses the system's local timezone)
    :param opening_hours: ``SymInfo.opening_hours``
    :return: Latest scheduled end of ``d`` in epoch seconds, ``None`` if unknown
    """
    if not opening_hours:
        return None
    w = d.weekday()
    best: int | None = None
    for day, start, end in opening_hours:
        if rolls_trading_day(start, end):
            # Opens on weekday ``day``, so it ends inside trading day ``day + 1``
            if (day + 1) % 7 != w:
                continue
        elif day != w or end <= start:
            continue
        sec = int(datetime(d.year, d.month, d.day,
                           end.hour, end.minute, end.second, tzinfo=tz).timestamp())
        if end == _DAY_END_MARKER:
            sec += 1
        if best is None or sec > best:
            best = sec
    return best


def scheduled_day_open_sec(d: date, tz: ZoneInfo | dt_timezone | None,
                           session_starts: 'list[SymInfoSession] | None',
                           overnight: dict[int, dt_time]) -> int | None:
    """
    Epoch seconds of the session open that begins trading day ``d``, if scheduled.

    For overnight markets this is the previous day's evening open (CME Monday
    trading day -> Sunday 17:00). Returns ``None`` when the template schedules no
    open for ``d`` at all — a weekend day on a Mon-Fri market — which lets a
    caller walking the period grid skip such days instead of inventing one.

    :param d: Trading day date
    :param tz: Exchange timezone (``None`` uses the system's local timezone)
    :param session_starts: ``SymInfo.session_starts`` template
    :param overnight: Per-weekday rolling opens from :func:`overnight_opens`
    :return: Session open in epoch seconds, ``None`` if ``d`` is not scheduled
    """
    best: int | None = None
    if session_starts:
        for delta in (1, 0):
            od = d - timedelta(days=delta)
            w = od.weekday()
            for day, t in session_starts:
                if day != w:
                    continue
                rolls = w in overnight and t >= overnight[w]
                if (delta == 1) != rolls:
                    continue
                sec = int(datetime(od.year, od.month, od.day,
                                   t.hour, t.minute, t.second, tzinfo=tz).timestamp())
                if best is None or sec < best:
                    best = sec
    return best


def trading_day_open_sec(d: date, tz: ZoneInfo | dt_timezone | None,
                         session_starts: 'list[SymInfoSession] | None',
                         overnight: dict[int, dt_time]) -> int:
    """
    Epoch seconds of the session open that begins trading day ``d``.

    For overnight markets this is the previous day's evening open (CME Monday
    trading day -> Sunday 17:00). The instant exists on the schedule even when
    the exchange was closed that day — TradingView stamps multi-period bars
    with these synthetic opens (e.g. FX 5D bars opening on a dataless Jan 1).
    Falls back to ``d``'s local midnight when no template entry matches.

    :param d: Trading day date
    :param tz: Exchange timezone (``None`` uses the system's local timezone)
    :param session_starts: ``SymInfo.session_starts`` template
    :param overnight: Per-weekday rolling opens from :func:`overnight_opens`
    :return: Session open in epoch seconds
    """
    best = scheduled_day_open_sec(d, tz, session_starts, overnight)
    if best is None:
        return int(datetime(d.year, d.month, d.day, tzinfo=tz).timestamp())
    return best


def scheduled_day_ordinal(d: date, mode: str) -> int:
    """
    0-based ordinal of trading day ``d`` on its year's scheduled-day grid.

    :param d: Trading day date
    :param mode: ``'calendar'`` or ``'weekday'`` (``'observed'`` has no
                 dataless ordinal — callers count the data stream instead and
                 use the weekday grid only as pre-window approximation)
    :return: Scheduled-day ordinal within the year
    """
    if mode == 'calendar':
        return (d - date(d.year, 1, 1)).days
    return weekday_ordinal(d)


def scheduled_day_from_ordinal(year: int, idx: int, mode: str) -> date:
    """
    Inverse of :func:`scheduled_day_ordinal`.

    :param year: Calendar year
    :param idx: 0-based scheduled-day ordinal
    :param mode: ``'calendar'`` or ``'weekday'``
    :return: The scheduled day's date
    """
    if mode == 'calendar':
        return date(year, 1, 1) + timedelta(days=idx)
    return weekday_from_ordinal(year, idx)


def first_monday(year: int) -> date:
    """
    The year's first Monday — anchor of the weekly grid.

    A week belongs to its Monday's calendar year, so the week containing
    Jan 1 belongs to the previous year unless Jan 1 is a Monday.

    :param year: Calendar year
    :return: Date of the first Monday
    """
    jan1 = date(year, 1, 1)
    w0 = jan1.weekday()
    return jan1 + timedelta(days=0 if w0 == 0 else 7 - w0)


def observed_week_key(d: date) -> tuple[int, int]:
    """
    Weekly grid coordinates of trading day ``d``.

    A week belongs to its Monday's calendar year and weeks count from that
    year's first Monday. The single definition of the nD/nW/nM weekly grouping
    used by the aggregator, the bar magnifier and the ``_dg_*`` tracker.

    :param d: Trading day date
    :return: ``(week's year, 0-based week ordinal within that year)``
    """
    monday = d - timedelta(days=d.weekday())
    return monday.year, (monday - first_monday(monday.year)).days // 7


class ObservedDayCounter:
    """
    Year-reset observed-trading-day counter for multi-period grouping.

    Feed consecutive trading days; :meth:`ordinal` returns each day's in-year
    scheduled ordinal and :meth:`key` turns it into the nD/nW/nM grouping key.
    'Observed' symbols realize TradingView's holiday calendar through their
    actual daily data, so counting the days present in the stream reproduces the
    grid. The first day seeds the counter from the weekday grid — the days
    between Jan 1 and the stream start are not observable (exact when the stream
    begins at the year's first session).

    Holiday half-day fold (intraday source only): TradingView's daily feed does
    not emit a separate bar for the holiday half-day adjacent to an early close
    (e.g. the day after a 13:00 Thanksgiving close) — it folds into the
    early-close day. Detected from data alone, no calendar: a trading day is an
    early close when its last real bar ends before its scheduled session close
    (:meth:`_is_early`); the immediately following day then shares its ordinal
    instead of advancing. A folded day is itself not a trigger (chain-stop). Fold
    needs the per-bar end instants — pass ``bar_end`` to :meth:`ordinal`, or feed
    the previous day's last bar end via :meth:`note_bar_end` before rolling.

    A bare ``ObservedDayCounter()`` (no template, ``fold=False``) is the plain
    year-reset counter — ``ordinal(td)`` advances one slot per present day.

    A stream of nD bars (already on the observed grid) feeds one trading day per
    bar but stands for ``n`` of them: ``step=n`` advances ``n`` slots per bar and
    seeds the first bar on a multiple of ``n``.
    """

    __slots__ = ('_cur', '_ordinal', '_cur_end', '_folded', '_fold', '_tz',
                 '_close_table', '_step')

    def __init__(self,
                 tz: 'ZoneInfo | dt_timezone | None' = None,
                 opening_hours: 'list[SymInfoInterval] | None' = None,
                 fold: bool = False,
                 step: int = 1) -> None:
        """
        :param tz: Exchange timezone (only needed when ``fold`` is on)
        :param opening_hours: ``SymInfo.opening_hours`` for the fold's scheduled
            close table (no template -> fold disabled)
        :param fold: Enable holiday half-day folding (intraday source only)
        :param step: Trading days each fed day stands for (the ``n`` of an nD stream)
        """
        self._cur: date | None = None
        self._ordinal = 0
        self._step = step
        self._cur_end: int | None = None  # running max bar-end of the current day
        self._folded = False  # current day folded into the previous (chain-stop)
        self._fold = fold and bool(opening_hours)
        self._tz = tz
        if self._fold:
            assert opening_hours is not None
            self._close_table = close_table_by_weekday(
                opening_hours, overnight_starts_by_weekday(opening_hours))
        else:
            self._close_table: dict[int, tuple[dt_time, int]] = {}

    def note_bar_end(self, bar_end: int | None) -> None:
        """
        Record a bar's end instant (epoch seconds) for the current trading day.

        Keeps the running maximum so the fold can tell whether the day closed
        early. Used when the counter does not see every bar (the ``_dg_*``
        tracker fires once per trading day): feed the previous day's last bar end
        before calling :meth:`ordinal` for the new day.

        :param bar_end: Bar end instant in epoch seconds, or ``None`` (no-op)
        """
        if bar_end is not None and (self._cur_end is None or bar_end > self._cur_end):
            self._cur_end = bar_end

    def _is_early(self, day: date, end: int | None) -> bool:
        """
        Whether ``day``'s last real bar ``end`` precedes its scheduled close.

        :param day: Trading day
        :param end: The day's last bar end in epoch seconds
        :return: ``True`` for an early-close (holiday half) day
        """
        if end is None:
            return False
        entry = self._close_table.get(day.weekday())
        if entry is None:
            return False
        end_tod, offset = entry
        close_date = day + timedelta(days=offset)
        close_sec = int(datetime(
            close_date.year, close_date.month, close_date.day,
            end_tod.hour, end_tod.minute, end_tod.second,
            tzinfo=self._tz).timestamp())
        return end < close_sec

    def ordinal(self, td: date, bar_end: int | None = None) -> int:
        """
        In-year scheduled ordinal of trading day ``td``.

        :param td: Trading day of the current bar (must not decrease)
        :param bar_end: This bar's end instant in epoch seconds (fold only)
        :return: 0-based ordinal within ``td``'s year
        """
        cur = self._cur
        if td != cur:
            if cur is None:
                self._ordinal = weekday_ordinal(td) // self._step * self._step
                self._folded = False
            elif td.year != cur.year:
                self._ordinal = 0
                self._folded = False
            elif (self._fold and not self._folded
                  and (td - cur).days == 1
                  and self._is_early(cur, self._cur_end)):
                # td is the holiday half folding into the early-close day cur:
                # share its ordinal, and do not let the next day fold too.
                self._folded = True
            else:
                self._ordinal += self._step
                self._folded = False
            self._cur = td
            self._cur_end = bar_end
        elif bar_end is not None and (self._cur_end is None or bar_end > self._cur_end):
            self._cur_end = bar_end
        return self._ordinal

    def key(self, modifier: str, multiplier: int) -> tuple[int, int]:
        """
        nD/nW/nM grouping key of the current trading day.

        :param modifier: 'D', 'W' or 'M'
        :param multiplier: Period multiplier (> 1)
        :return: Period identity key
        """
        cur = self._cur
        assert cur is not None
        if modifier == 'D':
            return cur.year, self._ordinal // multiplier
        if modifier == 'W':
            wy, week = observed_week_key(cur)
            return wy, week // multiplier
        return cur.year, (cur.month - 1) // multiplier


# A validity window of a resolved single-period D/W/M bar open:
# (start ms, end ms exclusive, bar open ms, session_starts, tz, opening_hours)
_Window = tuple[int, int, int, object, object, object]
# No instant satisfies ``0 <= t < 0``
_NO_WINDOW: _Window = (0, 0, 0, None, None, None)


class Resampler:
    """
    Resampler class for handling different timeframes and calculating bar times.

    This class provides functionality to resample data to different timeframes
    and calculate the opening time of bars for various timeframe specifications.
    """

    _resamplers: ClassVar[dict[str, 'Resampler']] = {}

    def __init__(self, timeframe: str):
        """
        Initialize resampler for a specific timeframe.

        :param timeframe: Timeframe string (e.g., "1D", "4H", "60", "15")
        """
        self.timeframe = timeframe
        self._validate_timeframe()
        # noinspection PyProtectedMember
        self._modifier, self._multiplier = tf_module._process_tf(timeframe)
        # noinspection PyProtectedMember
        self._tf_seconds = tf_module._in_seconds(timeframe)
        # Single-period D/W/M bars on a session template remember the windows of their
        # latest results, newest first (see the session branch of get_bar_time)
        self._windowed = self._multiplier == 1 and self._modifier in ('D', 'W', 'M')
        self._windows: tuple[_Window, _Window, _Window] = (_NO_WINDOW, _NO_WINDOW, _NO_WINDOW)

    def _validate_timeframe(self) -> None:
        """Validate that the timeframe is supported.

        :raises InvalidTimeframeError: If the timeframe is invalid
        :raises TickTimeframeError: If the timeframe is a tick timeframe
        """
        # noinspection PyProtectedMember
        tf_module._in_seconds(self.timeframe)

    @classmethod
    @lru_cache(maxsize=128)
    def get_resampler(cls, timeframe: str) -> 'Resampler':
        """
        Get a resampler instance for the specified timeframe.

        :param timeframe: Timeframe string
        :return: Resampler instance
        :raises ValueError: If timeframe is invalid
        """
        if timeframe not in cls._resamplers:
            cls._resamplers[timeframe] = cls(timeframe)
        return cls._resamplers[timeframe]

    def get_bar_time(self, current_time_ms: int,
                     tz: ZoneInfo | dt_timezone | None = None,
                     session_starts: 'list[SymInfoSession] | None' = None,
                     opening_hours: 'list[SymInfoInterval] | None' = None,
                     mode: str | None = None,
                     session_opens: 'list[SymInfoSession] | None' = None,
                     corrections: 'Mapping[date, Sequence[SymInfoInterval]] | None' = None
                     ) -> int:
        """
        Calculate the bar opening time for the current timeframe.

        For daily, weekly, and monthly timeframes the timezone determines where
        the day boundary falls — i.e., which calendar day a timestamp belongs to.
        Without ``session_starts`` that boundary is the timezone's midnight; with
        one the period is the *trading* day (week/month) and it opens at that
        period's session open, which for an overnight market is the previous
        evening (FX daily bars open 17:00 New York). The two coincide for markets
        whose session opens at midnight, so 24/7 feeds are unaffected either way.

        For intraday timeframes the bar grid is, by default, a pure UTC-epoch
        clock-floor (session-unaware fast path). When ``session_starts`` is given
        the grid is instead anchored to the session open — matching TradingView,
        which aligns intraday HTF bars to the session open rather than the UTC
        clock (e.g. a 09:30 open at 1H yields 09:30, 10:30, 11:30…). For sessions
        that open on a ``tf`` boundary the two are identical; callers therefore
        pass ``session_starts`` only when the open is actually off-grid, so the
        common case keeps the zero-overhead fast path.

        With ``opening_hours`` the session starts are first resolved to TradingView's
        session anchors (:func:`~pynecore.core.syminfo.resolve_session_anchors`): a
        provider's reopening after a short pause anchors the grid, and stamps the daily
        bar, at the quarter hour TradingView's session starts at (17:05 -> 17:00).
        Anchors a caller resolved already (a
        :class:`~pynecore.core.syminfo.SessionAnchors`, e.g. from explicit
        ``session_anchors``) pass through unchanged.

        Multi-period timeframes (nD/nW/nM with n > 1) live on the year-reset
        scheduled grid (see the module docs): periods count scheduled trading
        days/weeks/months from the year's first scheduled one, and each period
        is stamped with its first scheduled day's session open. For 'observed'
        symbols (exchange-listed) this arithmetic is only the dataless fallback
        on the weekday grid — data-driven callers count actual trading days.

        A single-period D/W/M result on a session template is remembered together
        with the interval of instants it holds for, so the other bars of that trading
        day resolve with a range check. The template lists and the timezone are
        matched by identity: a changed template must be a new list, not one edited in
        place.

        :param current_time_ms: Current time in milliseconds (UNIX timestamp)
        :param tz: Timezone for day/week/month boundary calculation, and for
                   locating session opens when ``session_starts`` is given.
                   If None, uses the system's local timezone.
        :param session_starts: Per-trading-day primary opens for intraday session
                   anchoring and for multi-period session-open stamps.
                   ``None`` (default) selects the pure clock-floor.
        :param opening_hours: ``SymInfo.opening_hours`` — preferred source for
                   the trading-day roll of multi-period grids (inferred from
                   ``session_starts`` when omitted).
        :param mode: Scheduled-grid mode from :func:`grid_mode`; ``None`` infers
                   'calendar' when the session template covers all 7 days,
                   'weekday' otherwise. Only multi-period timeframes use it.
        :param session_opens: Session opens of an intraday grid that starts before
                   them (TradingView's ``A`` alignment, HKEX: grid 09:00, open 09:30):
                   the session's first bar is stamped at the open. Intraday only.
                   Defaults to the :attr:`~pynecore.core.syminfo.SessionAnchors.opens`
                   of a resolved grid passed as ``session_starts``; an empty sequence
                   gives the plain grid slot.
        :param corrections: ``SymInfo.session_corrections`` of an intraday grid: on a
                   corrected date an origin inside the date's corrected sessions is no
                   origin (:func:`grid_origins_on`). Intraday only.
        :return: Bar opening time in milliseconds
        """
        if self._windowed:
            # An instant inside the window of an earlier single-period D/W/M result on the
            # same template gets that result (see the session branch below)
            windows = self._windows
            w = windows[0]
            if (w[0] <= current_time_ms < w[1] and w[3] is session_starts and w[4] is tz
                    and w[5] is opening_hours):
                return w[2]
            w = windows[1]
            if (w[0] <= current_time_ms < w[1] and w[3] is session_starts and w[4] is tz
                    and w[5] is opening_hours):
                return w[2]
            w = windows[2]
            if (w[0] <= current_time_ms < w[1] and w[3] is session_starts and w[4] is tz
                    and w[5] is opening_hours):
                return w[2]

        # Convert to seconds for calculations
        current_time_sec = current_time_ms // 1000
        tf_seconds = self._tf_seconds
        modifier = self._modifier
        multiplier = self._multiplier

        # TradingView's session anchors: the grid origins of intraday bars and the opens
        # that stamp D/W/M bars. The template itself still decides the trading-day roll.
        if session_starts and opening_hours:
            starts = _resolved_anchors(session_starts, opening_hours)
        else:
            starts = session_starts

        if modifier in ('S', ''):  # Seconds / minutes (intraday)
            if starts is None:
                # Pure UTC-epoch clock-floor — session-unaware fast path
                bar_start_sec = (current_time_sec // tf_seconds) * tf_seconds
            else:
                # Session-anchored grid. Anchor and step in absolute epoch
                # seconds so the boundaries stay correct across DST transitions.
                anchor_sec = _session_anchor_sec(current_time_sec, tz, starts, corrections)
                bar_start_sec = anchor_sec + (
                    (current_time_sec - anchor_sec) // tf_seconds) * tf_seconds
                if session_opens is None and isinstance(starts, SessionAnchors):
                    session_opens = starts.opens
                if session_opens:
                    # A grid aligned before the open stamps the session's first bar at
                    # the open. MEASURED (TradingView, HKEX:700, 2026-11-27): 60-minute
                    # bars 09:30, 10:00, 11:00 on a grid from 09:00
                    open_sec = _session_anchor_sec(
                        current_time_sec, tz, session_opens, corrections)
                    if bar_start_sec < open_sec and anchor_sec <= open_sec:
                        bar_start_sec = open_sec

        elif modifier in ('D', 'W', 'M') and multiplier > 1:
            # Multi-period: year-reset scheduled grid stamped at session opens
            on = overnight_opens(opening_hours, starts)
            if mode in ('calendar', 'weekday'):
                gmode = mode
            else:
                day_set = {day for day, _t in starts} if starts else set()
                gmode = 'calendar' if len(day_set) == 7 else 'weekday'
            td = trading_day(current_time_sec, tz, on)

            if modifier == 'D':
                idx = scheduled_day_ordinal(td, gmode)
                slot = scheduled_day_from_ordinal(
                    td.year, (idx // multiplier) * multiplier, gmode)

            elif modifier == 'W':
                # A week belongs to its Monday's year; weeks count from the
                # year's first Monday.
                monday = td - timedelta(days=td.weekday())
                fm = first_monday(monday.year)
                weeks = (monday - fm).days // 7
                slot = fm + timedelta(weeks=(weeks // multiplier) * multiplier)

            else:  # 'M' — calendar months grouped within the year
                m0 = ((td.month - 1) // multiplier) * multiplier + 1
                slot = date(td.year, m0, 1)
                if gmode == 'weekday' and slot.weekday() >= 5:
                    # First scheduled day of the period's first month
                    slot += timedelta(days=7 - slot.weekday())

            bar_start_sec = trading_day_open_sec(slot, tz, starts, on)

        elif modifier in ('D', 'W', 'M') and starts:
            # Single-period D/W/M on a market with a known session template. The
            # period is the trading day (week/month) the timestamp belongs to, and
            # it opens at that period's session open — for an overnight market the
            # previous evening, exactly as TradingView stamps it (FX daily bars
            # open 17:00 New York, not at New York midnight). Identical to the
            # local-midnight branch below whenever the session opens at 00:00, so
            # 24/7 and midnight-opening markets are unaffected.
            on = overnight_opens(opening_hours, starts)
            td = trading_day(current_time_sec, tz, on)
            first_td = td
            # Of the thresholds the instant is compared against below, the latest one it
            # has reached and the earliest one it has not (bounds of the validity window)
            reached: int | None = None
            ahead: int | None = None

            # A session-anchored period runs from its own open to the next one,
            # so ``trading_day`` — which answers with a calendar date — has to be
            # corrected at both ends of that window.
            day_end = trading_day_end_sec(td, tz, opening_hours)
            if day_end is not None and current_time_sec >= day_end:
                # At or after the day's own close the period is over, but
                # ``trading_day`` still answers with that day (its next open is
                # what rolls it, and that may be days away, or never within the
                # week). Step past it, otherwise the closing chart bar would
                # resolve to the very period it completes.
                reached = day_end
                td += timedelta(days=1)
            else:
                ahead = day_end
                # Before the day's own open (a pre-market bar, or the overnight
                # gap of a market that closes and reopens) the containing period
                # is the previous SCHEDULED day's — skipping weekend days the
                # template has no open for, so no phantom period is invented.
                for _ in range(8):
                    day_open = scheduled_day_open_sec(td, tz, starts, on)
                    if day_open is not None and current_time_sec >= day_open:
                        reached = day_open
                        break
                    if day_open is not None and (ahead is None or day_open < ahead):
                        ahead = day_open
                    td -= timedelta(days=1)

            if modifier == 'D':
                slot = td

            elif modifier == 'W':
                slot = td - timedelta(days=td.weekday())

            else:  # 'M'
                slot = date(td.year, td.month, 1)
                if slot.weekday() >= 5:
                    day_set = {day for day, _t in starts}
                    if len(day_set) != 7:
                        # Weekday market: the period starts on the month's first
                        # scheduled day, not on a weekend calendar first.
                        slot += timedelta(days=7 - slot.weekday())

            bar_start_sec = trading_day_open_sec(slot, tz, starts, on)

            # Validity window. The instant enters the computation above in two ways only:
            # through its trading day, and through which side of each compared threshold
            # (the day's end, the scheduled opens walked back through) it lies on.
            # Everything else is a function of that trading day's date and the template.
            # So every instant whose trading day is the same and that lies between
            # ``reached`` and ``ahead`` takes the same path to the same result. The
            # instants of one trading day form a single interval when the zone changes
            # its UTC offset at most once within that day's span of at most two days
            # (the closest two offset changes of any IANA zone are 6.96 days apart in
            # tzdata 2025b and 2026c) and the span's boundary wall times are neither
            # repeated nor skipped, which ``trading_day_span_sec`` checks. A local-time
            # (``None``) or a foreign tzinfo is not cached.
            if isinstance(tz, (ZoneInfo, dt_timezone)):
                self._remember_window(current_time_sec, first_td, on, reached, ahead,
                                      bar_start_sec * 1000, tz, session_starts,
                                      opening_hours)

        elif modifier in ('D', 'W', 'M'):
            # Daily/Weekly/Monthly — timezone matters for calendar alignment
            if tz is not None:
                current_dt = datetime.fromtimestamp(current_time_sec, tz=tz)
            else:
                current_dt = datetime.fromtimestamp(current_time_sec)

            if modifier == 'D':  # Daily
                bar_start_dt = current_dt.replace(hour=0, minute=0, second=0, microsecond=0)

            elif modifier == 'W':  # Weekly
                bar_start_dt = current_dt.replace(hour=0, minute=0, second=0, microsecond=0)
                days_to_monday = bar_start_dt.weekday()  # 0 = Monday
                bar_start_dt -= timedelta(days=days_to_monday)

            else:  # Monthly
                bar_start_dt = current_dt.replace(
                    day=1, hour=0, minute=0, second=0, microsecond=0)

            bar_start_sec = int(bar_start_dt.timestamp())

        else:
            raise ValueError(f"Unsupported timeframe modifier: {modifier}")

        # Convert back to milliseconds
        return bar_start_sec * 1000

    def _remember_window(self, time_sec: int, day: date, overnight: dict[int, dt_time],
                         reached: int | None, ahead: int | None, bar_ms: int,
                         tz: ZoneInfo | dt_timezone,
                         session_starts: 'list[SymInfoSession]',
                         opening_hours: 'list[SymInfoInterval] | None') -> None:
        """
        Store the validity window of a single-period D/W/M result as the newest window.

        The window is the part of trading day ``day``'s span between ``reached`` and
        ``ahead``. Held windows with the same result on the same template that overlap or
        touch it are merged into it, and the oldest window beyond three is dropped.

        :param time_sec: The resolved instant in epoch seconds
        :param day: The instant's trading day (before any period correction)
        :param overnight: Per-weekday rolling opens the trading day was derived with
        :param reached: Latest compared threshold at or before the instant (epoch seconds)
        :param ahead: Earliest compared threshold after the instant (epoch seconds)
        :param bar_ms: The resolved bar open in milliseconds
        :param tz: Exchange timezone
        :param session_starts: Session template the result was resolved with
        :param opening_hours: Opening hours the result was resolved with
        """
        try:
            span = trading_day_span_sec(day, tz, overnight)
        except (OverflowError, ValueError, OSError):
            return
        if span is None:
            return
        lo, hi = span
        if reached is not None and reached > lo:
            lo = reached
        if ahead is not None and ahead < hi:
            hi = ahead
        if not lo <= time_sec < hi:
            return
        lo_ms = lo * 1000
        hi_ms = hi * 1000
        kept: list[_Window] = []
        for w in self._windows:
            if (w[2] == bar_ms and w[3] is session_starts and w[4] is tz
                    and w[5] is opening_hours and w[0] <= hi_ms and lo_ms <= w[1]):
                # The same result holds on both windows, so it holds on their union
                if w[0] < lo_ms:
                    lo_ms = w[0]
                if w[1] > hi_ms:
                    hi_ms = w[1]
            elif w[0] < w[1]:
                kept.append(w)
        kept.append(_NO_WINDOW)
        kept.append(_NO_WINDOW)
        self._windows = ((lo_ms, hi_ms, bar_ms, session_starts, tz, opening_hours),
                         kept[0], kept[1])
