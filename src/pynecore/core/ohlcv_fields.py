"""
The fields of a market data file, however its maker wrote them: which column is which, and how
a date and a number are written.

Files come from exchanges, brokers, statistics offices and spreadsheets, so column names are
matched loosely, and what one row leaves open (is 03/04/2026 in March or in April?) all of them
answer together.
"""
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta, tzinfo
from math import inf
from typing import NamedTuple

from pynecore.errorcodes import InvalidDataError

__all__ = ["Columns", "TimestampReader", "find_columns", "is_blank", "parse_number", "utc_offset"]

# Column names, letters and digits only, the likeliest first
_TIME_NAMES = (
    "timestamp", "time", "date", "datetime", "tsevent", "tsrecv", "opentime", "gmttime",
    "localtime", "tradedate", "observationdate", "snappedat", "unix", "unixtime", "t",
)
_PRICE_NAMES = {
    "open": ("open", "o", "openprice"),
    "high": ("high", "h", "highprice"),
    "low": ("low", "l", "lowprice"),
    "close": ("close", "c", "closeprice", "closelast", "last", "lastprice", "latest", "price",
              "settle"),
}
# MetaTrader 5 writes both the tick and the real volume: its own charts show the tick volume
_VOLUME_NAMES = ("volume", "tickvol", "tickvolume", "vol", "v", "totalvolume")
# Named after what it counts, too: `Volume BTC`
_VOLUME_PREFIX = re.compile(r"volume(?!weighted)")

# A cell that says there is no value. `nan` is a value: a bar may hold it.
_BLANK = re.compile(r"(?:[-–—.]|null|n/?a)?", re.IGNORECASE)

_CURRENCY_OR_SPACE = re.compile(r"[\s$€£]")
_THOUSANDS = re.compile(r"[+-]?[1-9]\d{0,2}((?:,\d{3})+)(\.\d*)?[KMB]?", re.IGNORECASE)
# How many the letter after a number stands for
_SCALES = {"K": 1e3, "M": 1e6, "B": 1e9}

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")

# Where the year, the month and the day stand in a date
_YMD = (0, 1, 2)
_MDY = (2, 0, 1)
_DMY = (2, 1, 0)

_INTEGER = re.compile(r"[+-]?\d+")
# A date of digits only: `2026`, `20261224`, `20261224093000`
_DIGIT_DATE = re.compile(
    r"(?:19|20)\d{2}(?:(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?:(?:[01]\d|2[0-3])[0-5]\d[0-5]\d)?)?"
)
# The date before a time in the same form: `20261224 093000`, `20261224T093000Z`
_COMPACT_DATE = re.compile(r"((?:19|20)\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?:[T\s]\s*|$)",
                           re.IGNORECASE)
_YEAR_AND_MONTH = re.compile(r"(?:19|20)\d{2}-(?:0[1-9]|1[0-2])")
_DAY_BEFORE_DOT = re.compile(r"\d{1,2}\s*\.")
# Three parts of a date, then a time and a zone where there are any
_DATE_TIME = re.compile(
    r"([^\W\d_]{3,}|\d{1,4})[-/.,\s]+([^\W\d_]{3,}|\d{1,4})[-/.,\s]+(\d{1,4})[.,]?"
    r"(?:(?:T|\s+)(\d{1,2}):?(\d{2})(?::?(\d{2})(?:[.,](\d+))?)?(?:\s*([AP])\.?M\.?)?)?"
    r"\s*(Z|UTC|GMT|(?:UTC|GMT)?[+-]\d{2}(?::?\d{2})?|[A-Z]{3,5})?",
    re.IGNORECASE,
)
_OFFSET = re.compile(r"([+-])(\d{2}):?(\d{2})?")
# A time of day alone, as the time column next to a date column holds it
_CLOCK = re.compile(r"\d{1,2}:\d{2}.*|\d{3,6}")
_SUB_MICROSECONDS = re.compile(r"(\.\d{6})\d+")

_DAY_MS = 86_400_000
_EPOCH = datetime(1970, 1, 1)
_EPOCH_ORDINAL = _EPOCH.toordinal()


class Columns(NamedTuple):
    """Where the columns a bar is read from are."""

    time: int
    """The timestamp column, or the date column of a date and a time column."""
    clock: int | None
    """The time column next to a date column."""
    clock_given: bool
    """Whether the caller named the time column, so it always completes the date."""
    prices: tuple[int, int, int, int]
    """Open, high, low and close; the same one four times in a file with one value a row."""
    volume: int | None
    """``None`` in a file without volume."""

    def timestamp_text(self, cells: Sequence[str]) -> str:
        """Return the timestamp of a row.

        :param cells: The row's cells.
        :return: One cell, or a date and a time cell joined.
        """
        text = cells[self.time].strip() if self.time < len(cells) else ""
        if self.clock is None or self.clock >= len(cells):
            return text
        clock = cells[self.clock].strip()
        if self.clock_given or not clock or _CLOCK.fullmatch(clock):
            return f"{text} {clock}".strip()
        # A `time` column that holds whole timestamps needs no date beside it
        return clock


def _bare(name: str) -> str:
    """Return a column name in lowercase, its letters and digits only."""
    return re.sub(r"[\W_]", "", name.lower())


def find_columns(
    headers: Sequence[str],
    *,
    timestamp_column: str | None = None,
    date_column: str | None = None,
    time_column: str | None = None,
    given: Mapping[str, int] | None = None,
    where: str = "header",
) -> Columns:
    """Find the columns a bar is read from.

    :param headers: Column names as the source writes them.
    :param timestamp_column: Explicit combined timestamp column.
    :param date_column: Explicit date column for split timestamps.
    :param time_column: Explicit time column for split timestamps.
    :param given: Indices of the ``open``, ``high``, ``low``, ``close`` and ``volume``
        columns the caller already knows.
    :param where: The source of the columns, as the error names it.
    :return: The columns.
    :raises InvalidDataError: If a column a bar needs is missing.
    """
    exact = [header.strip().lower() for header in headers]
    bare = [_bare(header) for header in headers]
    known = given or {}

    def find(*names: str) -> int | None:
        for name in names:
            # A column named exactly so goes before one that only reads so
            for candidates in (exact, bare):
                if name in candidates:
                    return candidates.index(name)
        return None

    if (date_column is None) != (time_column is None):
        raise InvalidDataError(where=where,
                               why="date_column and time_column must be supplied together")
    clock: int | None = None
    if date_column is not None and time_column is not None:
        try:
            time = exact.index(date_column.strip().lower())
            clock = exact.index(time_column.strip().lower())
        except ValueError:
            raise InvalidDataError(
                where=where, why=f"date/time columns not found: {date_column}/{time_column}"
            ) from None
    elif timestamp_column is not None:
        try:
            time = exact.index(timestamp_column.strip().lower())
        except ValueError:
            raise InvalidDataError(
                where=where, why=f"timestamp column not found: {timestamp_column}") from None
    else:
        date_index, time_index = find("date"), find("time")
        if date_index is not None and time_index is not None \
                and find("timestamp", "datetime") is None:
            time, clock = date_index, time_index
        else:
            found = find(*_TIME_NAMES)
            if found is None:
                raise InvalidDataError(where=where, why="timestamp column not found")
            time = found

    volume = known.get("volume")
    if volume is None:
        volume = find(*_VOLUME_NAMES)
    if volume is None:
        volume = next((index for index, name in enumerate(bare) if _VOLUME_PREFIX.match(name)),
                      None)

    prices = {field: known.get(field, find(*names)) for field, names in _PRICE_NAMES.items()}
    if prices["open"] is None and prices["high"] is None and prices["low"] is None:
        # One value a row, such as an index or an economic figure, often named after what it is
        value = prices["close"]
        if value is None:
            others = [index for index, name in enumerate(bare)
                      if name and index not in (time, clock, volume)]
            value = others[0] if len(others) == 1 else None
        prices = dict.fromkeys(prices, value)
    indices: list[int] = []
    for field, index in prices.items():
        if index is None:
            raise InvalidDataError(where=where, why=f"missing required column: {field}")
        indices.append(index)
    return Columns(time, clock, time_column is not None,
                   (indices[0], indices[1], indices[2], indices[3]), volume)


def is_blank(cell: str) -> bool:
    """Tell whether a cell says there is no value.

    :param cell: Source cell.
    :return: ``True`` for an empty cell and for a dash, a dot, ``null`` or ``n/a``.
    """
    return _BLANK.fullmatch(cell.strip()) is not None


def parse_number(cell: str, delimiter: str) -> float:
    """Read a number: ``394.40``, ``$394.40``, ``7,434.47``, ``7 434,47`` or ``1.2M``.

    A comma is the decimal point where it does not separate the cells, as spreadsheets
    write it.

    :param cell: Source cell.
    :param delimiter: The cell separator of the source.
    :return: The number.
    :raises InvalidDataError: If the cell is not a number.
    """
    try:
        return float(cell)
    except ValueError:
        pass
    text = _CURRENCY_OR_SPACE.sub("", cell)
    thousands = _THOUSANDS.fullmatch(text)
    # Between other separators `1,234` alone is a decimal
    if thousands is not None and (delimiter == "," or len(thousands[1]) > 4 or thousands[2]):
        text = text.replace(",", "")
    elif delimiter != "," and "," in text:
        text = text.replace(".", "").replace(",", ".", 1)
    scale = _SCALES.get(text[-1:].upper())
    try:
        if scale is None:
            return float(text)
        # 1.23M is 1230000, not a hair less
        return float(f"{float(text[:-1]) * scale:.12g}")
    except ValueError:
        raise InvalidDataError(where=cell, why=f"{cell!r} is not a number") from None


class _DateParts(NamedTuple):
    """A date and time whose year, month and day are still to be told apart."""

    date: tuple[str, str, str]
    clock_ms: int
    zone: str | None


def _parse_epoch(text: str) -> int:
    """Read a Unix timestamp, its unit told by its length.

    :param text: Digits with an optional sign.
    :return: Unix milliseconds.
    :raises InvalidDataError: If it has more digits than nanoseconds need.
    """
    timestamp = int(text)
    magnitude = abs(timestamp)
    digits = len(str(magnitude))
    if digits <= 10:
        magnitude *= 1000
    elif digits > 19:
        raise InvalidDataError(
            where=text, why="numeric timestamp has more than 19 digits and cannot be interpreted")
    elif digits > 16:
        magnitude //= 1_000_000
    elif digits > 13:
        magnitude //= 1000
    return -magnitude if timestamp < 0 else magnitude


def _parse_parts(text: str) -> _DateParts:
    """Take a date and time apart.

    :param text: Timestamp text, not a Unix timestamp.
    :return: Its parts.
    :raises InvalidDataError: If it is no date and time.
    """
    written = text
    if _DIGIT_DATE.fullmatch(text):
        text = f"{text[:4]}-{text[4:6] or '01'}-{text[6:8] or '01'} {text[8:]}".rstrip()
    elif _YEAR_AND_MONTH.fullmatch(text):
        text += "-01"
    else:
        text = _COMPACT_DATE.sub(r"\1-\2-\3 ", text, count=1) if text[:8].isdigit() else text
    match = _DATE_TIME.fullmatch(text)
    if match is None:
        raise InvalidDataError(where=written, why="unknown date or time format")
    first, second, third, hour_text, minute, second_text, fraction, half, zone = match.groups()
    if hour_text is None:
        return _DateParts((first, second, third), 0, zone)
    hour = int(hour_text)
    if half is not None:
        if not 1 <= hour <= 12:
            raise InvalidDataError(where=written, why="unknown date or time format")
        hour = hour % 12 + (12 if half in "Pp" else 0)
    seconds = int(second_text or 0)
    if hour > 24 or int(minute) > 59 or seconds > 60:
        raise InvalidDataError(where=written, why="unknown date or time format")
    clock_ms = ((hour * 60 + int(minute)) * 60 + seconds) * 1000
    if fraction is not None:
        clock_ms += int(fraction[:3].ljust(3, "0"))
    return _DateParts((first, second, third), clock_ms, zone)


def _day_ms(parts: tuple[str, str, str], order: tuple[int, int, int]) -> int | None:
    """Read the three parts of a date in one order.

    :param parts: The parts as the source writes them.
    :param order: Where the year, the month and the day are.
    :return: The start of the day in milliseconds, or ``None`` when it is no date in this order.
    """
    year_text, month_text, day_text = parts[order[0]], parts[order[1]], parts[order[2]]
    if len(year_text) not in (2, 4) or not year_text.isdigit() or len(day_text) > 2:
        return None
    if month_text.isdigit():
        if len(month_text) > 2:
            return None
        month = int(month_text)
    else:
        name = month_text[:3].lower()
        month = _MONTHS.index(name) + 1 if name in _MONTHS else 0
    year = int(year_text)
    if len(year_text) == 2:
        year += 2000 if year < 70 else 1900
    try:
        return (date(year, month, int(day_text)).toordinal() - _EPOCH_ORDINAL) * _DAY_MS
    except ValueError:
        return None


def _zone_offset_ms(zone: str) -> int | None:
    """Return the UTC offset a timestamp's zone text states.

    :param zone: Zone text such as ``Z``, ``GMT+0100``, ``-05:00`` or ``EST``.
    :return: The offset in milliseconds, or ``None`` for a zone known by its name only.
    """
    offset = _OFFSET.search(zone)
    if offset is None:
        return 0 if zone.upper() in ("Z", "UTC", "GMT") else None
    minutes = int(offset[2]) * 60 + int(offset[3] or 0)
    return (-minutes if offset[1] == "-" else minutes) * 60_000


def utc_offset(text: str) -> str | None:
    """Return the numeric UTC offset written in a timestamp.

    :param text: Timestamp text.
    :return: The offset as ``+0100``, or ``None`` when the text has none.
    """
    try:
        zone = _parse_parts(text.strip()).zone
    except ValueError:
        return None
    offset = _OFFSET.search(zone) if zone is not None else None
    return None if offset is None else f"{offset[1]}{offset[2]}{offset[3] or '00'}"


class _Reading:
    """The dates of a source read in one order: how far apart that puts its rows."""

    __slots__ = ("order", "first", "last", "longest", "rises", "falls")

    def __init__(self, order: tuple[int, int, int]):
        self.order = order
        self.first: int | None = None
        self.last = 0
        self.longest = 0
        self.rises = False
        self.falls = False

    def add(self, timestamp: int) -> None:
        """Take the next row's timestamp in."""
        if self.first is None:
            self.first = timestamp
        else:
            step = timestamp - self.last
            if step > 0:
                self.rises = True
            elif step < 0:
                self.falls = True
            self.longest = max(self.longest, abs(step))
        self.last = timestamp

    @property
    def longest_step(self) -> float:
        """The longest step between two rows, infinite when they do not run one way."""
        return inf if self.rises and self.falls else self.longest


class TimestampReader:
    """Read the timestamps of one source.

    Its dates are all written in one order. Where more than one order gives real dates, the
    right one is taken to be the one that keeps the rows in time order with the smallest
    gaps. Rows that leave even that open are read with the month first. Dots mean the day
    comes before the month, whatever the gaps.

    A number is Unix time by its length: up to 10 digits are seconds, 11-13 milliseconds,
    14-16 microseconds, 17-19 nanoseconds. Only when every row reads as a date of digits
    (``20261224``, ``2026``) are they dates.

    :ivar newest_first: Whether the source lists its newest row first.
    """

    __slots__ = ("newest_first", "_format", "_timezone", "_fixed_offset_ms", "_digit_dates",
                 "_order")

    def __init__(
        self,
        texts: Iterable[str],
        timestamp_format: str | None = None,
        timezone: tzinfo | None = None,
    ):
        """Learn from every timestamp of the source how it writes them.

        :param texts: The timestamp texts of the source, consumed once.
        :param timestamp_format: Explicit ``datetime.strptime`` format, if needed.
        :param timezone: Timezone of the timestamps that name none, ``None`` for the
            machine's own.
        :raises InvalidDataError: At the first text that is no timestamp in the order of
            those before it.
        :raises ValueError: At the first text that is not in ``timestamp_format``.
        """
        self._format = timestamp_format
        self._timezone = timezone
        fixed = timezone.utcoffset(None) if timezone is not None else None
        self._fixed_offset_ms = None if fixed is None else fixed // timedelta(milliseconds=1)
        self._digit_dates = timestamp_format is None
        self._order = _YMD
        self.newest_first = False

        readings = [_Reading(_MDY), _Reading(_DMY), _Reading(_YMD)]
        dotted = False
        first = value = ""
        for text in texts:
            value = text.strip()
            first = first or value
            if self._digit_dates and not _DIGIT_DATE.fullmatch(value):
                self._digit_dates = False
            if timestamp_format is not None or _INTEGER.fullmatch(value):
                timestamp = self._parse_formatted(value, timestamp_format)[0] \
                    if timestamp_format is not None else _parse_epoch(value)
                for reading in readings:
                    reading.add(timestamp)
                continue
            parts = _parse_parts(value)
            dotted = dotted or _DAY_BEFORE_DOT.match(value) is not None
            offset_ms = _zone_offset_ms(parts.zone) or 0 if parts.zone is not None else 0
            possible: list[_Reading] = []
            for reading in readings:
                day = _day_ms(parts.date, reading.order)
                if day is not None:
                    reading.add(day + parts.clock_ms - offset_ms)
                    possible.append(reading)
            if not possible:
                raise InvalidDataError(
                    where=value, why="it is no date in the order the rows before it are written")
            readings = possible

        if dotted and any(reading.order == _DMY for reading in readings):
            readings = [reading for reading in readings if reading.order != _MDY]
        best = min(readings, key=lambda candidate: candidate.longest_step)
        self._order = _YMD if self._digit_dates else best.order
        if self._digit_dates:
            # Taken for Unix time above, which can make one instant of times minutes apart
            self.newest_first = value < first
        else:
            self.newest_first = best.first is not None and best.last < best.first

    def read(self, text: str) -> tuple[int, int]:
        """Read one timestamp.

        :param text: Timestamp text of the source.
        :return: Unix milliseconds, and the wall-clock time in milliseconds the timeframe
            is measured on.
        :raises InvalidDataError: If the text is no timestamp.
        :raises ValueError: If the text is not in the explicit format of the source.
        """
        value = text.strip()
        if self._format is not None:
            wall, offset_ms = self._parse_formatted(value, self._format)
            return wall - (self._naive_offset_ms(wall) if offset_ms is None else offset_ms), wall
        if not self._digit_dates and _INTEGER.fullmatch(value):
            timestamp = _parse_epoch(value)
            return timestamp, timestamp

        parts = _parse_parts(value)
        day = _day_ms(parts.date, self._order)
        if day is None:
            raise InvalidDataError(where=value,
                                   why="it is no date in the order the source is written")
        wall = day + parts.clock_ms
        offset_ms = _zone_offset_ms(parts.zone) if parts.zone is not None else None
        if offset_ms is None:
            offset_ms = self._naive_offset_ms(wall, parts.zone)
        return wall - offset_ms, wall

    @staticmethod
    def _parse_formatted(value: str, timestamp_format: str) -> tuple[int, int | None]:
        """Read a timestamp in the explicit format.

        :param value: Timestamp text.
        :param timestamp_format: The ``datetime.strptime`` format.
        :return: The wall-clock time and the UTC offset it states, both in milliseconds.
        :raises ValueError: If the text is not in the format.
        """
        parsed = datetime.strptime(_SUB_MICROSECONDS.sub(r"\1", value), timestamp_format)
        if parsed.tzinfo is None and value.endswith("Z"):
            parsed = parsed.replace(tzinfo=UTC)
        offset = parsed.utcoffset()
        wall = (parsed.replace(tzinfo=None) - _EPOCH) // timedelta(milliseconds=1)
        return wall, None if offset is None else offset // timedelta(milliseconds=1)

    def _naive_offset_ms(self, wall: int, zone: str | None = None) -> int:
        """Return the UTC offset of a timestamp that states none as a number.

        :param wall: Its wall-clock time in milliseconds.
        :param zone: The zone's abbreviation where the timestamp has one, such as ``EST``.
        :return: The offset in the source's timezone, in milliseconds.
        :raises InvalidDataError: If the timezone has no such abbreviation at that time.
        """
        if zone is None and self._fixed_offset_ms is not None:
            return self._fixed_offset_ms
        naive = _EPOCH + timedelta(milliseconds=wall)
        # An hour the clocks repeat is told apart by the abbreviation
        for fold in (0, 1):
            local = naive.replace(tzinfo=self._timezone, fold=fold)
            if self._timezone is None:
                local = local.astimezone()
            offset = local.utcoffset()
            if offset is not None and (zone is None or local.tzname() == zone.upper()):
                return offset // timedelta(milliseconds=1)
        raise InvalidDataError(where=zone, why=f"the time zone {zone!r} is not that of the data")
