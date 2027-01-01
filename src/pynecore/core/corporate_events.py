"""
Corporate events of a stock: dividends, splits and earnings reports.

``request.dividends()``, ``request.splits()`` and ``request.earnings()`` read them from
one TOML file per ticker, which ``pyne data events`` writes from a plugin's answer
(:class:`~pynecore.core.plugin.events.CorporateEventsPlugin`)::

    version = 1
    ticker = "NASDAQ:AAPL"
    timezone = "America/New_York"
    currency = "USD"
    open = 09:30:00

    [source.dividends]
    provider = "yahoo"
    symbol = "AAPL"
    updated = 2027-01-01T13:15:00Z

    [events]
    dividends = [
        { date = 2026-08-10, gross = 0.27 },
    ]
    splits = []

An empty list says that the company is known to have no such event, a missing one that
nobody has downloaded them. The dates are the exchange's: the ex-date of a dividend or a
split, the day of an earnings report.

One timing rule covers every event: it shows on the first bar that closes after the event
was published. A daily or longer bar reads it one bar later with ``lookahead_off``.
"""
import logging
import os
import re
import tomllib
from bisect import bisect_left
from collections.abc import Callable, Hashable, Mapping, Sequence
from datetime import UTC, date as dt_date, datetime, time as dt_time, timedelta
from math import isfinite
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast, get_args

from ..errorcodes import InvalidDataError
from ._file_io import exclusive_file_lock, replace_file
from .datetime import parse_timezone

__all__ = ['EVENTS_DIR_ENV', 'FORMAT_VERSION', 'EventKind', 'EVENT_KINDS', 'ReportTime',
           'Dividend', 'Split', 'Earning', 'Event', 'EventSource', 'CorporateEvents',
           'BarSpan', 'EventFile', 'events_path', 'load_events', 'save_events',
           'stored_events']

logger = logging.getLogger(__name__)

#: Names the directory of the event files for a run that was not given one. A
#: ``request.security`` process gets the runner's directory in it.
EVENTS_DIR_ENV = 'PYNE_EVENTS_DIR'

#: The ``version`` key of the files this module reads and writes.
FORMAT_VERSION = 1

EventKind = Literal['dividends', 'splits', 'earnings']
EVENT_KINDS: tuple[EventKind, ...] = get_args(EventKind)

#: When in its day an earnings report came out, for a source that does not know the minute.
ReportTime = Literal['before_open', 'after_close', 'unknown']


class Dividend(NamedTuple):
    """
    One dividend.

    :ivar date: The ex-date
    :ivar gross: The amount paid on one share at the time, not adjusted for later splits
    :ivar net: The amount after tax, ``None`` when the source does not tell it
    """
    date: dt_date
    gross: float | None = None
    net: float | None = None


class Split(NamedTuple):
    """
    One split: ``denominator`` old shares became ``numerator`` new ones.

    :ivar date: The first day the shares trade at the new price
    :ivar numerator: 4 in a 4:1 split
    :ivar denominator: 1 in a 4:1 split
    """
    date: dt_date
    numerator: float | None = None
    denominator: float | None = None


class Earning(NamedTuple):
    """
    One earnings report.

    :ivar date: The day the report came out, in the exchange's timezone
    :ivar time: The minute it came out, ``None`` when the source does not tell it
    :ivar when: The part of the day it came out, read only without ``time``
    :ivar actual: The reported earnings per share
    :ivar estimate: The earnings per share analysts expected
    :ivar standardized: The reported value on a method common to all companies
    """
    date: dt_date
    time: dt_time | None = None
    when: ReportTime = 'unknown'
    actual: float | None = None
    estimate: float | None = None
    standardized: float | None = None


Event = Dividend | Split | Earning

_EVENT_TYPES: dict[EventKind, type[Event]] = {
    'dividends': Dividend, 'splits': Split, 'earnings': Earning,
}

#: The value fields of every kind: what a script can ask for.
_FIELDS: dict[EventKind, tuple[str, ...]] = {
    'dividends': ('gross', 'net'),
    'splits': ('numerator', 'denominator'),
    'earnings': ('actual', 'estimate', 'standardized'),
}


def _first(values: Sequence[float]) -> float:
    """:return: The value of the earliest event"""
    return values[0]


def _last(values: Sequence[float]) -> float:
    """:return: The value of the latest event"""
    return values[-1]


# Several events inside one weekly or longer bar read as one bar of a daily event series
# would. MEASURED (TradingView, NASDAQ:AAPL 12M, 2026-12-31): actual is the smallest (25/25),
# estimate the first (25/25), standardized the last (33/33), gross the last (24/24) and net the
# smallest (17/17). The two split fields are inferred from the same pattern: no measured
# company had two splits in one bar.
_MERGE: dict[str, Callable[[Sequence[float]], float]] = {
    'gross': _last, 'net': min,
    'numerator': _last, 'denominator': _first,
    'actual': min, 'estimate': _first, 'standardized': _last,
}


class EventSource(NamedTuple):
    """
    Where a kind of event was downloaded from.

    :ivar provider: Plugin name (``"yahoo"``)
    :ivar symbol: The provider's own symbol (``"AAPL"``)
    :ivar updated: The time of the download
    """
    provider: str
    symbol: str
    updated: datetime


class BarSpan(NamedTuple):
    """
    What the lookup has to know of the bar a script stands on.

    :ivar close_ms: The bar's close in epoch milliseconds
    :ivar prev_close_ms: The previous bar's close, ``None`` on the first bar
    :ivar day: The trading day the bar opens in when only events of earlier days may show
        (a daily or longer bar with ``lookahead_off``), else ``None``
    :ivar prev_day: The same of the previous bar
    """
    close_ms: float
    prev_close_ms: float | None
    day: dt_date | None = None
    prev_day: dt_date | None = None


class _FieldRows(NamedTuple):
    """The events that carry one field, oldest first, as parallel lists."""
    known_ms: list[int]
    dates: list[dt_date]
    values: list[float]

    def known_count(self, close_ms: float, day: dt_date | None) -> int:
        """
        :param close_ms: Close of a bar
        :param day: The bar's trading day when it may not show its own events
        :return: The number of events the bar can know of
        """
        known = bisect_left(self.known_ms, close_ms)
        return known if day is None else min(known, bisect_left(self.dates, day))


class CorporateEvents:
    """
    The corporate events of one ticker.

    :ivar ticker: The ticker scripts ask for (``"NASDAQ:AAPL"``)
    :ivar timezone: The exchange's timezone
    :ivar currency: Currency of the dividends and the earnings, ``""`` when unknown
    :ivar open: The regular session's open, which dates a report without a minute
    :ivar sources: Origin of each downloaded kind
    :ivar events: The events of each downloaded kind, oldest first
    """

    __slots__ = ('ticker', 'timezone', 'currency', 'open', 'sources', 'events', '_tz', '_rows')

    def __init__(self, ticker: str, timezone: str, *, currency: str = '',
                 session_open: dt_time | None = None,
                 events: Mapping[EventKind, Sequence[Event]] | None = None,
                 sources: Mapping[EventKind, EventSource] | None = None) -> None:
        """
        :param ticker: The ticker scripts ask for
        :param timezone: The exchange's timezone
        :param currency: Currency of the dividends and the earnings
        :param session_open: The regular session's open
        :param events: The events by kind, in any order
        :param sources: Where each kind came from
        :raises InvalidDataError: If a value is missing or wrong
        """
        if not ticker:
            raise InvalidDataError(where="corporate events", why="the ticker is empty")
        self.ticker = ticker
        self.timezone = timezone
        self._tz = parse_timezone(timezone)
        self.currency = currency
        self.open = session_open
        self.sources: dict[EventKind, EventSource] = dict(sources or {})
        self.events: dict[EventKind, list[Event]] = {}
        self._rows: dict[tuple[EventKind, str], _FieldRows] = {}
        for kind, events_of_kind in (events or {}).items():
            for event in events_of_kind:
                _check_event(ticker, kind, event)
                # Every event has to have a known time: it fails here, not in a run
                self.known_ms(event)
            self.events[kind] = sorted(events_of_kind, key=self.known_ms)

    def known_ms(self, event: Event) -> int:
        """
        The instant an event was published.

        MEASURED (TradingView, 2026-12-31): a dividend and a split show from the ex-date's
        midnight (on the 00:00 bar of a EURUSD chart), an earnings report from its own
        minute (NASDAQ:AAPL 16:30, NYSE:JPM 06:45), and one of unknown time from the
        regular open (NSE:RELIANCE). A report known only to have come before the open is
        dated to the open, one after the close to the next midnight: on regular-session
        bars that is the same bar as the exact minute's.

        :param event: The event
        :return: Epoch milliseconds
        :raises InvalidDataError: If the time of an earnings report depends on the unknown open
        """
        day, at = event.date, dt_time()
        if isinstance(event, Earning):
            if event.time is not None:
                at = event.time
            elif event.when == 'after_close':
                day += timedelta(days=1)
            elif self.open is not None:
                at = self.open
            else:
                raise InvalidDataError(where=self.ticker, why=f"the report of {event.date} has no "
                                       f"time, and the session `open` is not given")
        return int(datetime.combine(day, at, self._tz).timestamp() * 1000)

    def has_field(self, kind: EventKind, field: str) -> bool:
        """
        Whether the file can answer a request for a field.

        :param kind: The kind of event
        :param field: The field's name
        :return: ``False`` when the kind was not downloaded or its source does not tell
            the field for any event
        """
        events = self.events.get(kind)
        if events is None:
            return False
        return not events or bool(self._field_rows(kind, field).values)

    def _field_rows(self, kind: EventKind, field: str) -> _FieldRows:
        """
        :param kind: The kind of event, a downloaded one
        :param field: The field's name
        :return: The events that carry the field
        """
        rows = self._rows.get((kind, field))
        if rows is None:
            carrying = [e for e in self.events[kind] if getattr(e, field) is not None]
            rows = _FieldRows([self.known_ms(e) for e in carrying], [e.date for e in carrying],
                              [getattr(e, field) for e in carrying])
            self._rows[kind, field] = rows
        return rows

    def lookup(self, kind: EventKind, field: str, span: BarSpan, *, gaps: bool,
               period_of: Callable[[dt_date], Hashable] | None = None) -> tuple[float, dt_date] | None:
        """
        The value a bar shows.

        :param kind: The kind of event, a downloaded one
        :param field: The field's name
        :param span: The bar
        :param gaps: Answer only on a bar with a new event (``gaps_on``), else keep the
            last value
        :param period_of: Names the bar of the chart's timeframe a day belongs to; the
            events of one such bar read as one. ``None`` reads the latest event alone,
            which is how daily and intraday bars behave
        :return: The value and the day of the event that dates it, ``None`` for ``na``
        """
        rows = self._field_rows(kind, field)
        count = rows.known_count(span.close_ms, span.day)
        if not count:
            return None
        # MEASURED (TradingView, NASDAQ:AAPL, 2026-12-31): the chart's first bar shows the
        # last event before it even with gaps_on
        if gaps and span.prev_close_ms is not None \
                and rows.known_count(span.prev_close_ms, span.prev_day) == count:
            return None
        last = count - 1
        if period_of is None:
            return rows.values[last], rows.dates[last]
        period = period_of(rows.dates[last])
        start = last
        while start and period_of(rows.dates[start - 1]) == period:
            start -= 1
        return _MERGE[field](rows.values[start:count]), rows.dates[last]


def _check_event(ticker: str, kind: EventKind, event: Event) -> None:
    """
    :param ticker: The ticker of the events
    :param kind: The kind the event is listed under
    :param event: The event
    :raises InvalidDataError: If a value of the event cannot be right
    """
    if not isinstance(event, _EVENT_TYPES[kind]):
        raise InvalidDataError(where=ticker, why=f"{event!r} is not one of `{kind}`")
    values = {f: getattr(event, f) for f in _FIELDS[kind]}
    for field, value in values.items():
        if value is not None and not isfinite(value):
            raise InvalidDataError(where=ticker, why=f"`{field}` of {event.date} is not a number")
    if kind == 'splits' and not all(value and value > 0 for value in values.values()):
        raise InvalidDataError(where=ticker, why=f"the split of {event.date} needs a positive "
                               f"numerator and denominator")
    if isinstance(event, Earning) and event.when not in get_args(ReportTime):
        raise InvalidDataError(where=ticker, why=f"`when` of {event.date} is {event.when!r}, not "
                               f"one of {', '.join(get_args(ReportTime))}")


def events_path(events_dir: Path, ticker: str) -> Path:
    """
    The event file of a ticker.

    :param events_dir: Directory of the event files
    :param ticker: The ticker scripts ask for (``"NASDAQ:AAPL"``)
    :return: The path (``NASDAQ_AAPL.toml``)
    """
    return events_dir / (re.sub(r'[^\w.!&+-]', '_', ticker) + '.toml')


def _parse_event(where: Path, kind: EventKind, row: Any) -> Event:
    """
    :param where: The file
    :param kind: The kind of event
    :param row: One item of the list in the file
    :return: The event
    :raises InvalidDataError: If the item is malformed
    """
    if not isinstance(row, dict):
        raise InvalidDataError(where=where, why=f"an item of `{kind}` is not a table")
    day = row.get('date')
    # A datetime is a date too, and the file's timezone would be lost on it
    if type(day) is not dt_date:
        raise InvalidDataError(where=where, why=f"an item of `{kind}` has no `date`")
    fields = {'date': day}
    for key, value in row.items():
        if key in _FIELDS[kind]:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise InvalidDataError(where=where, why=f"`{key}` of {day} is not a number")
            fields[key] = float(value)
        elif kind == 'earnings' and key == 'time':
            if not isinstance(value, dt_time):
                raise InvalidDataError(where=where, why=f"`time` of {day} is not a time")
            fields[key] = value
        elif kind == 'earnings' and key == 'when':
            fields[key] = value
        elif key != 'date':
            raise InvalidDataError(where=where, why=f"`{key}` of {day} is not a key of `{kind}`")
    return _EVENT_TYPES[kind](**fields)


def _parse(where: Path, data: dict[str, Any]) -> CorporateEvents:
    """
    :param where: The file
    :param data: The parsed TOML file
    :return: The events
    :raises InvalidDataError: If the content is malformed
    """
    if data.get('version') != FORMAT_VERSION:
        raise InvalidDataError(where=where, why=f"the format version is {data.get('version')}, "
                               f"not {FORMAT_VERSION}")
    for key in ('ticker', 'timezone'):
        if not isinstance(data.get(key), str) or not data[key]:
            raise InvalidDataError(where=where, why=f"`{key}` is missing")
    session_open = data.get('open')
    if session_open is not None and not isinstance(session_open, dt_time):
        raise InvalidDataError(where=where, why="`open` is not a time")
    lists, origins = data.get('events', {}), data.get('source', {})
    events: dict[EventKind, list[Event]] = {}
    sources: dict[EventKind, EventSource] = {}
    for kind in EVENT_KINDS:
        if kind in lists:
            if not isinstance(lists[kind], list):
                raise InvalidDataError(where=where, why=f"`{kind}` is not a list")
            events[kind] = [_parse_event(where, kind, row) for row in lists[kind]]
        if kind in origins:
            try:
                origin = EventSource(**origins[kind])
            except TypeError:
                raise InvalidDataError(where=where, why=f"`source.{kind}` is malformed") from None
            if not isinstance(origin.updated, datetime) or origin.updated.tzinfo is None:
                raise InvalidDataError(where=where, why=f"`updated` of `source.{kind}` is not a "
                                       f"time with an offset")
            sources[kind] = origin
    for name in lists:
        if name not in EVENT_KINDS:
            raise InvalidDataError(where=where, why=f"`{name}` is not a kind of event")
    return CorporateEvents(data['ticker'], data['timezone'], currency=str(data.get('currency', '')),
                           session_open=session_open, events=events, sources=sources)


def _read(path: Path) -> CorporateEvents:
    """
    :param path: An event file
    :return: Its events
    :raises FileNotFoundError: If there is no such file
    :raises InvalidDataError: If the file is malformed
    """
    content = path.read_text(encoding='utf-8')
    try:
        return _parse(path, tomllib.loads(content))
    except ValueError as e:
        # The constructor names the ticker, and the user has to find the file
        why = e.params['why'] if isinstance(e, InvalidDataError) else str(e).rstrip('.')
        raise InvalidDataError(where=path, why=why) from e


def stored_events(events_dir: Path) -> list[CorporateEvents]:
    """
    Every stock with stored events.

    :param events_dir: Directory of the event files
    :return: The events of each readable file, in the order of the file names
    """
    found = []
    for path in sorted(events_dir.glob('*.toml')):
        try:
            found.append(_read(path))
        except (InvalidDataError, OSError):
            continue
    return found


def load_events(path: Path, ticker: str) -> CorporateEvents | None:
    """
    Read an event file.

    :param path: The file (:func:`events_path`)
    :param ticker: The ticker it has to belong to
    :return: The events, ``None`` when there is no such file
    :raises InvalidDataError: If the file is malformed or belongs to another ticker
    """
    try:
        events = _read(path)
    except FileNotFoundError:
        return None
    if events.ticker != ticker:
        raise InvalidDataError(where=path, why=f"it belongs to {events.ticker}, not to {ticker}")
    return events


class EventFile:
    """
    A ticker's event file as a run reads it.

    A live run looks for a newer file on every bar, so the events another process downloads
    reach it without a restart. All reads of one bar see the same state of the file.

    :ivar path: The file
    :ivar ticker: The ticker it belongs to
    :ivar events: The events, ``None`` when there is no such file
    """

    __slots__ = ('path', 'ticker', 'events', '_replaced', '_version', '_bar')

    def __init__(self, path: Path, ticker: str) -> None:
        """
        :param path: The file (:func:`events_path`)
        :param ticker: The ticker it has to belong to
        :raises InvalidDataError: If the file is malformed or belongs to another ticker
        """
        self.path = path
        self.ticker = ticker
        # Taken before the read: a change during it is found at the next look
        self._version = self._current_version()
        self.events = load_events(path, ticker)
        #: The events a newer file replaced on this bar
        self._replaced: CorporateEvents | None = None
        self._bar: Hashable = None

    def _current_version(self) -> tuple[int, int, int] | None:
        """:return: What changes with every new content, ``None`` when there is no file"""
        try:
            stat = self.path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size, stat.st_ino

    def refresh(self, bar: Hashable) -> None:
        """
        Read the file again when it has changed, at most once per bar.

        A file that is gone or cannot be read does not stop a live run: it goes on with the
        events it has, and the log tells about a malformed one.

        :param bar: Identity of the current bar
        """
        if bar == self._bar:
            return
        self._bar = bar
        self._replaced = None
        version = self._current_version()
        if version is None or version == self._version:
            return
        self._version = version
        try:
            events = load_events(self.path, self.ticker)
        except (InvalidDataError, OSError) as e:
            logger.warning("The changed event file of %s cannot be read, the earlier events stay "
                           "in use: %s", self.ticker, e)
            return
        if events is not None:
            self._replaced, self.events = self.events, events
            logger.info("The corporate events of %s were read again", self.ticker)

    def lookup(self, kind: EventKind, field: str, span: BarSpan, *, gaps: bool,
               period_of: Callable[[dt_date], Hashable] | None = None) -> tuple[float, dt_date] | None:
        """
        The value a bar shows (:meth:`CorporateEvents.lookup`).

        An event that reached the file after its own bar had passed shows on the bar that
        read the newer file, also with ``gaps``.

        :param kind: The kind of event, a downloaded one
        :param field: The field's name
        :param span: The bar
        :param gaps: Answer only on a bar with a new event
        :param period_of: Names the bar of the chart's timeframe a day belongs to
        :return: The value and the day of the event that dates it, ``None`` for ``na``
        """
        if self.events is None:
            return None
        found = self.events.lookup(kind, field, span, gaps=gaps, period_of=period_of)
        before = self._replaced
        if found is not None or before is None or kind not in before.events:
            return found
        latest = self.events.lookup(kind, field, span, gaps=False, period_of=period_of)
        known = before.lookup(kind, field, span, gaps=False, period_of=period_of)
        if latest is not None and (known is None or latest[1] > known[1]):
            return latest
        return None


def _toml_string(text: str) -> str:
    """
    :param text: Any text
    :return: The text as a TOML basic string
    """
    return '"' + ''.join(
        f'\\{c}' if c in '"\\' else f'\\u{ord(c):04X}' if ord(c) < 32 or ord(c) == 127 else c
        for c in text) + '"'


def _format_event(kind: EventKind, event: Event) -> str:
    """
    :param kind: The kind of event
    :param event: The event
    :return: The event as a TOML inline table
    """
    items = [f"date = {event.date.isoformat()}"]
    if isinstance(event, Earning):
        if (at := event.time) is not None:
            items.append(f"time = {at.isoformat()}")
        else:
            items.append(f"when = {_toml_string(event.when)}")
    for field in _FIELDS[kind]:
        value = getattr(event, field)
        if value is not None:
            items.append(f"{field} = {float(value)!r}")
    return '{ ' + ', '.join(items) + ' }'


def _format(events: CorporateEvents) -> str:
    """
    :param events: The events
    :return: The content of their file
    """
    lines = [f"version = {FORMAT_VERSION}",
             f"ticker = {_toml_string(events.ticker)}",
             f"timezone = {_toml_string(events.timezone)}"]
    if events.currency:
        lines.append(f"currency = {_toml_string(events.currency)}")
    if events.open is not None:
        lines.append(f"open = {events.open.isoformat()}")
    for kind, source in events.sources.items():
        updated = source.updated.astimezone(UTC).replace(microsecond=0, tzinfo=None)
        lines += ['', f"[source.{kind}]",
                  f"provider = {_toml_string(source.provider)}",
                  f"symbol = {_toml_string(source.symbol)}",
                  f"updated = {updated.isoformat()}Z"]
    lines += ['', "[events]"]
    for kind, events_of_kind in events.events.items():
        if events_of_kind:
            lines += [f"{kind} = [",
                      *(f"    {_format_event(kind, e)}," for e in events_of_kind), "]"]
        else:
            lines.append(f"{kind} = []")
    return '\n'.join(lines) + '\n'


def save_events(events_dir: Path, events: CorporateEvents) -> Path:
    """
    Store downloaded events.

    The kinds ``events`` does not hold keep what the file already has, so two sources can
    each provide some of them. A reader sees the file either before or after the change.
    An empty answer never replaces stored events: a company does not lose its history, so the
    source failed.

    :param events_dir: Directory of the event files, created when missing
    :param events: The downloaded events
    :return: The written file
    :raises InvalidDataError: If the existing file is malformed or belongs to another ticker,
        or the downloaded events contradict the stored ones
    """
    path = events_path(events_dir, events.ticker)
    events_dir.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix('.lock')
    with exclusive_file_lock(lock):
        stored = load_events(path, events.ticker)
        if stored is not None:
            events = _merged(stored, events)
        part = path.with_suffix(f'.{os.getpid()}.part')
        try:
            part.write_text(_format(events), encoding='utf-8')
            replace_file(part, path)
        finally:
            part.unlink(missing_ok=True)
    return path


def _merged(stored: CorporateEvents, new: CorporateEvents) -> CorporateEvents:
    """
    :param stored: The events of the file
    :param new: The downloaded ones
    :return: Every kind of both, the downloaded ones first
    :raises InvalidDataError: If stored events would be lost, or a kept kind is in another timezone
        or currency
    """
    for kind, events in new.events.items():
        if not events and stored.events.get(kind):
            raise InvalidDataError(where=new.ticker, why=f"the source gave no {kind}, but "
                                   f"{len(stored.events[kind])} are stored. They are kept; delete "
                                   f"the event file to start over")
    kept = [kind for kind in stored.events if kind not in new.events]
    for name, old_value, new_value in (('timezone', stored.timezone, new.timezone),
                                       ('currency', stored.currency, new.currency)):
        if kept and old_value and new_value and old_value != new_value:
            raise InvalidDataError(where=new.ticker, why=f"the {name} is {new_value}, but the stored "
                                   f"{' and '.join(kept)} have {old_value}. Delete the event "
                                   f"file to start over")
    return CorporateEvents(
        new.ticker, new.timezone,
        currency=new.currency or stored.currency,
        session_open=new.open or stored.open,
        events=cast(dict[EventKind, list[Event]],
                    {k: new.events.get(k, stored.events.get(k)) for k in EVENT_KINDS
                     if k in new.events or k in stored.events}),
        sources={k: s for k in EVENT_KINDS
                 if (s := (new if k in new.events else stored).sources.get(k)) is not None})
