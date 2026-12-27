"""The weekly trading intervals of a venue as :class:`~pynecore.core.syminfo.SymInfo` rows.

A venue cuts its week where its own clock turns (midnight in its zone, the start of its
week), which is no session boundary. The runtime tells from a row that crosses midnight
that its evening belongs to the next trading day, so a session must reach it as one row:
cut at midnight, a forex evening counts to the day before, and daily values are wrong.
"""
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, datetime, time, timedelta

from pynecore.core.syminfo import SymInfoInterval, SymInfoSession

DAY_SECONDS = 86_400
WEEK_SECONDS = 7 * DAY_SECONDS

_MIDNIGHT = time(0, 0)
#: The end of a session that closes at midnight: a row ending at 00:00 would read as
#: one that crosses midnight, and roll its evening into the next trading day.
_DAY_END = time(23, 59, 59)
_DAY = timedelta(days=1)


def join_week(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Join the pieces a session was cut into, the turn of the week included.

    Pieces a second apart belong together: venues state a day's last second as its end.

    :param spans: ``(start, end)`` in seconds from the start of the venue's week.
    :return: The sessions by their start. One that runs through the turn of the week
             ends after ``WEEK_SECONDS``.
    """
    joined: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if joined and start <= joined[-1][1] + 1:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end))
        else:
            joined.append((start, end))
    if len(joined) > 1 and joined[0][0] + WEEK_SECONDS <= joined[-1][1] + 1:
        _start, end = joined.pop(0)
        joined[-1] = (joined[-1][0], end + WEEK_SECONDS)
    return joined


def session_rows(start: datetime, end: datetime) -> list[SymInfoInterval]:
    """One session as rows, under the weekday it opens on.

    A row cannot express more than a day. A session gets longer than that in the week
    the clocks go back, by the hour that is then a row of its own.

    :param start: The open, in the symbol's timezone.
    :param end: The close, in the symbol's timezone.
    :return: The rows, in order.
    """
    # Rows are wall-clock times, so their length is measured on the wall clock too
    start, end = start.replace(tzinfo=None), end.replace(tzinfo=None)
    rows: list[SymInfoInterval] = []
    while start < end:
        close = min(end, start + _DAY)
        rows.append(SymInfoInterval(
            day=start.weekday(), start=start.time(),
            end=_DAY_END if close.time() == _MIDNIGHT else close.time()))
        start = close
    return rows


def week_to_sessions(
        spans: Iterable[tuple[int, int]],
        localize: Callable[[int, int], tuple[datetime, datetime]],
) -> tuple[list[SymInfoInterval], list[SymInfoSession], list[SymInfoSession]]:
    """Convert a venue's weekly trading intervals into SymInfo's session lists.

    A market open for days without a pause is cut into trading days at the time of day
    it opens at, as TradingView does (17:00-17:00). One that never closes has no such
    time and trades by the calendar day.

    :param spans: ``(start, end)`` in seconds from the start of the venue's week.
    :param localize: Gives the open and the close of a session, stated like ``spans``
                     (either may lie beyond the week), in the symbol's timezone.
    :return: ``(opening_hours, session_starts, session_ends)``.
    """
    joined = join_week(spans)
    if joined and joined[0][1] - joined[0][0] >= WEEK_SECONDS - 1:
        return ([SymInfoInterval(day=day, start=_MIDNIGHT, end=_DAY_END) for day in range(7)],
                [SymInfoSession(day=day, time=_MIDNIGHT) for day in range(7)],
                [SymInfoSession(day=day, time=_DAY_END) for day in range(7)])

    opening_hours: list[SymInfoInterval] = []
    starts: list[SymInfoSession] = []
    ends: list[SymInfoSession] = []
    for week_open, week_close in joined:
        for day_open in range(week_open, week_close, DAY_SECONDS):
            start, end = localize(day_open, min(day_open + DAY_SECONDS, week_close))
            rows = session_rows(start, end)
            if not rows:
                continue
            opening_hours.extend(rows)
            starts.append(SymInfoSession(day=start.weekday(), time=start.time()))
            if end.time() == _MIDNIGHT:
                ends.append(SymInfoSession(day=(end.weekday() - 1) % 7, time=_DAY_END))
            else:
                ends.append(SymInfoSession(day=end.weekday(), time=end.time()))
    return opening_hours, starts, ends


def _span(row: SymInfoInterval, day: int) -> tuple[int, int]:
    """The seconds a row covers, counted from the start of day 0.

    :param row: A row of a session table.
    :param day: The day it opens on.
    """
    start, end = row.start, row.end
    opened = start.hour * 3600 + start.minute * 60 + start.second
    if end == _DAY_END:
        closed = DAY_SECONDS
    else:
        closed = end.hour * 3600 + end.minute * 60 + end.second
        if end <= start:
            closed += DAY_SECONDS
    return day * DAY_SECONDS + opened, day * DAY_SECONDS + closed


def join_cut_sessions(
        opening_hours: list[SymInfoInterval],
) -> tuple[list[SymInfoInterval], list[SymInfoSession], list[SymInfoSession]] | None:
    """Join the evening sessions of a weekly table that was saved cut at midnight.

    Symbol info saved by an earlier provider version states an evening session as
    ``17:05-23:59:59`` and ``00:00-17:00`` of the next day. Such a pair is one session
    only when it opens in the evening (12:00 or later, as
    :func:`~pynecore.core.resampler.overnight_opens` reads an open): one that opens in
    the morning and closes after midnight belongs to the day it opens on.

    :param opening_hours: The table, in the symbol's timezone.
    :return: ``(opening_hours, session_starts, session_ends)`` of the joined week, or
             ``None`` for a table without such a cut.
    """
    spans = [_span(row, row.day) for row in opening_hours]
    midnights = {row.day for row in opening_hours if row.start == _MIDNIGHT}
    cuts = {(row.day + 1) * DAY_SECONDS for row in opening_hours
            if row.end == _DAY_END and row.start != _MIDNIGHT and (row.day + 1) % 7 in midnights}
    if not cuts:
        return None
    for opened, closed in join_week(spans):
        if closed - opened >= WEEK_SECONDS - 1:
            return None
        if opened % DAY_SECONDS < DAY_SECONDS // 2 and any(opened < cut < closed for cut in cuts):
            return None

    monday = datetime(2001, 1, 1)
    return week_to_sessions(spans, lambda opened, closed: (
        monday + timedelta(seconds=opened), monday + timedelta(seconds=closed)))


def join_cut_corrections(
        corrections: Mapping[date, Sequence[SymInfoInterval]],
        cut_hours: Sequence[SymInfoInterval],
        opening_hours: Sequence[SymInfoInterval],
) -> dict[date, tuple[SymInfoInterval, ...]]:
    """Restate the dated exceptions to a table :func:`join_cut_sessions` joined.

    An exception to the cut table lists the hours of a calendar date. The joined table
    lists a session under the date it opens on, so the hours after midnight move to the
    date before, unless nothing traded there: a session then opens at midnight.

    :param corrections: The exceptions to the cut table.
    :param cut_hours: The table as it was saved.
    :param opening_hours: The joined table.
    :return: The exceptions to the joined table.
    """
    restated: dict[date, tuple[SymInfoInterval, ...]] = {}
    for corrected in sorted({day - timedelta(days=before) for day in corrections for before in (-1, 0, 1)}):
        spans: list[tuple[int, int]] = []
        for offset in (-1, 0, 1):
            day = corrected + timedelta(days=offset)
            rows = corrections.get(day)
            if rows is None:
                rows = [row for row in cut_hours if row.day == day.weekday()]
            spans.extend(_span(row, offset) for row in rows)
        midnight = datetime.combine(corrected, _MIDNIGHT)
        hours = tuple(
            row for opened, closed in join_week(spans) if 0 <= opened < DAY_SECONDS
            for row in session_rows(midnight + timedelta(seconds=opened),
                                    midnight + timedelta(seconds=closed)))
        if hours != tuple(sorted(row for row in opening_hours if row.day == corrected.weekday())):
            restated[corrected] = hours
    return restated
