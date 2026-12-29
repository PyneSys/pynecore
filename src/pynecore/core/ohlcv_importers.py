"""Import CSV, TXT, and JSON market data into an open OHLCV v2 writer."""

import csv
import functools
import inspect
import json
import logging
import re
import tempfile
from abc import ABC, abstractmethod
from calendar import monthrange
from collections.abc import Iterable, Iterator, Mapping
from math import gcd
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Callable, NamedTuple, Protocol, TypeVar, cast

from pynecore.errorcodes import InvalidDataError
from pynecore.core._file_io import replace_file
from pynecore.core.errors import PyneError
from pynecore.core.ohlcv import OHLCVWriter, parse_timezone_name, price_range_fault
from pynecore.core.ohlcv_fields import (
    TimestampReader,
    find_columns,
    is_blank,
    parse_number,
    utc_offset,
)
from pynecore.types.ohlcv import OHLCV, AskOHLC

__all__ = [
    "delimited_utc_offsets",
    "infer_csv_period",
    "infer_json_period",
    "infer_txt_period",
    "load_from_csv",
    "load_from_json",
    "load_from_txt",
]

logger = logging.getLogger(__name__)

_TIMESTAMP_NAMES = ("timestamp", "time", "date", "datetime", "ts_event", "ts_recv")
# The ask side of a feed quoting both sides, as the OHLCV exporters name it
_ASK_NAMES = ("ask_open", "ask_high", "ask_low", "ask_close")
_STANDARD_COLUMNS = frozenset(
    (*_TIMESTAMP_NAMES, "open", "high", "low", "close", "volume", *_ASK_NAMES)
)
_PRICE_FIELDS = ("open", "high", "low", "close")
_JSON_WRAPPER_NAMES = ("data", "candles", "ohlcv", "results")
_QUOTED = re.compile(r'"[^"]*"')

_Timezone = tzinfo
_Value = str | int | float | None
_F = TypeVar('_F', bound=Callable[..., Any])


def _why(error: ValueError | OverflowError) -> str:
    """What is wrong, from ``error``: the reason of an invalid-data error, or the
    exception's own text."""
    if isinstance(error, InvalidDataError):
        return str(error.params['why'])
    text = str(error)
    if isinstance(error, OverflowError):
        return text
    if len(text) > 1 and text[1].islower():
        return text[0].lower() + text[1:]
    return text


def _invalid_data(function: _F) -> _F:
    """Report a source ``function``'s plain ``ValueError`` as the invalid data of its
    ``path`` argument; a coded error already names its place.

    :param function: An import entry point with a ``path`` parameter
    :return: The wrapped function
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except PyneError:
            raise
        except ValueError as error:
            path = signature.bind(*args, **kwargs).arguments['path']
            raise InvalidDataError(where=str(path), why=_why(error)) from None

    return cast(_F, wrapper)


class _RowWriter(Protocol):
    def writerow(self, row: Iterable[object], /) -> object:
        """Write one CSV row."""


class _ExtraSidecar:
    """Build a sidecar atomically while accepted bars are written.

    A sidecar data row is written only after the matching OHLCV bar has been accepted
    by the v2 writer. Data row ``N`` therefore corresponds exactly to binary record
    ``N``. Missing time intervals produce neither binary records nor empty sidecar rows.

    :param path: Final sidecar path, or ``None`` to disable sidecar output.
    :param headers: Extra-column headers in source order.
    """

    def __init__(self, path: str | Path | None, headers: list[str]):
        self._path = Path(path) if path is not None else None
        self._headers = headers
        self._file: IO[str] | None = None
        self._writer: _RowWriter | None = None
        self._temp_path: Path | None = None

    def __enter__(self) -> "_ExtraSidecar":
        if self._path is None or not self._headers:
            return self

        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp_file = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=self._path.parent,
            prefix=f".{self._path.name}.",
            suffix=".tmp",
            delete=False,
        )
        self._file = temp_file
        self._temp_path = Path(temp_file.name)
        row_writer = csv.writer(temp_file)
        self._writer = row_writer
        row_writer.writerow(self._headers)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._file is not None:
            self._file.close()

        if exc_type is not None:
            if self._temp_path is not None:
                self._temp_path.unlink(missing_ok=True)
            return

        if self._path is None:
            return
        if not self._headers:
            self._path.unlink(missing_ok=True)
            return

        assert self._temp_path is not None
        replace_file(self._temp_path, self._path)
        self._temp_path = None

    def write(self, row: list[str]) -> None:
        """Write one source-aligned extra-field row.

        :param row: Extra values in header order.
        """
        if self._writer is not None:
            self._writer.writerow(row)


def _parse_timezone_param(tz: str | None) -> _Timezone | None:
    """Parse a timezone name or numeric UTC offset.

    :param tz: Timezone name such as ``UTC`` or offset such as ``+01:00``.
    :return: Parsed timezone, or ``None`` when no timezone was supplied.
    :raises ValueError: If the timezone cannot be parsed.
    """
    if not tz:
        return None
    return parse_timezone_name(tz)


def _find_ask_columns(headers: list[str]) -> tuple[int, int, int, int] | None:
    """Find the four ask-side price column indices.

    :param headers: Normalized lowercase headers.
    :return: ``(ask_open, ask_high, ask_low, ask_close)`` indices, or ``None`` without
             ask columns.
    :raises ValueError: If only some of the ask columns are present.
    """
    present = [name for name in _ASK_NAMES if name in headers]
    if not present:
        return None
    if len(present) != len(_ASK_NAMES):
        missing = ", ".join(name for name in _ASK_NAMES if name not in present)
        raise ValueError(f"Incomplete ask columns, missing: {missing}")
    indices = [headers.index(name) for name in _ASK_NAMES]
    return indices[0], indices[1], indices[2], indices[3]


class _Row(NamedTuple):
    """One source row that holds a bar."""

    number: int
    """One-based row or record number."""
    timestamp: str
    prices: list[_Value]
    volume: _Value
    ask: list[_Value] | None
    extra: list[str]


class _Source(ABC):
    """A market data file, read row by row as often as needed."""

    path: Path
    row_name = "row"
    delimiter = ","
    extra_headers: list[str]

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.extra_headers = []

    @abstractmethod
    def rows(self) -> Iterator[_Row]:
        """Read the rows in source order.

        A row without any price, such as a holiday or a note at the end, is no bar and is
        left out.

        :return: The rows that hold a bar.
        :raises InvalidDataError: If a row does not have the shape of the source.
        """

    def place(self, number: int) -> str:
        """Name a row in a diagnostic.

        :param number: One-based row or record number.
        :return: The file and the row.
        """
        return f"{self.path}: {self.row_name} {number}"


class _DelimitedSource(_Source):
    """A CSV or TXT file.

    :param path: Source path.
    :param delimiter: Field delimiter.
    :param timestamp_column: Explicit combined timestamp column.
    :param date_column: Explicit date column for split timestamps.
    :param time_column: Explicit time column for split timestamps.
    :raises InvalidDataError: If the header row or a required column is missing.
    :raises ValueError: If only some of the ask columns are present.
    """

    def __init__(
        self,
        path: str | Path,
        delimiter: str,
        timestamp_column: str | None = None,
        date_column: str | None = None,
        time_column: str | None = None,
    ):
        super().__init__(path)
        self.delimiter = delimiter
        _, raw_headers = next(self._lines(), (0, []))
        if not raw_headers:
            raise InvalidDataError(where=str(self.path), why="the header row is missing")
        self._width = len(raw_headers)
        self._columns = find_columns(
            raw_headers,
            timestamp_column=timestamp_column,
            date_column=date_column,
            time_column=time_column,
            where=str(self.path),
        )
        headers = [header.strip().lower() for header in raw_headers]
        self._ask_indices = _find_ask_columns(headers)
        used = {self._columns.time, self._columns.clock, self._columns.volume,
                *self._columns.prices}
        self._extra_indices = [
            index for index, header in enumerate(headers)
            if index not in used and header not in _STANDARD_COLUMNS
        ]
        self.extra_headers = [raw_headers[index].strip() for index in self._extra_indices]

    @abstractmethod
    def _lines(self) -> Iterator[tuple[int, list[str]]]:
        """Read the lines, the header first.

        :return: One-based line numbers and the cells of the lines.
        """

    def _check_width(self, number: int, cells: list[str]) -> None:
        """Refuse a row whose cells do not match the header.

        :param number: One-based row number.
        :param cells: The row's cells.
        :raises InvalidDataError: If the source is strict about it and the row does not match.
        """

    def rows(self) -> Iterator[_Row]:
        columns, ask_indices = self._columns, self._ask_indices
        lines = self._lines()
        next(lines, None)
        for number, cells in lines:
            count = len(cells)
            prices = [cells[index] if index < count else "" for index in columns.prices]
            if all(is_blank(price) for price in prices):
                continue
            self._check_width(number, cells)
            yield _Row(
                number,
                columns.timestamp_text(cells),
                [*prices],
                cells[columns.volume] if columns.volume is not None and columns.volume < count
                else None,
                None if ask_indices is None
                else [cells[index] if index < count else "" for index in ask_indices],
                [cells[index] if index < count else "" for index in self._extra_indices],
            )


class _CsvSource(_DelimitedSource):
    """A CSV file, whatever separates its cells."""

    def _lines(self) -> Iterator[tuple[int, list[str]]]:
        with open(self.path, "r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, delimiter=self.delimiter)
            for cells in reader:
                yield reader.line_num, cells


class _TxtSource(_DelimitedSource):
    """A TXT file with single or double quotes and backslash escapes."""

    def _lines(self) -> Iterator[tuple[int, list[str]]]:
        width = 0
        with open(self.path, "r", encoding="utf-8-sig") as source:
            for number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                cells = [field.strip()
                         for field in _parse_txt_line(line.rstrip("\r\n"), self.delimiter)]
                # A delimiter at the end of a line opens no column the header has not
                while len(cells) > width and not cells[-1]:
                    cells.pop()
                width = width or len(cells)
                yield number, cells

    def _check_width(self, number: int, cells: list[str]) -> None:
        if len(cells) != self._width:
            raise InvalidDataError(where=self.place(number),
                                   why=f"it has {len(cells)} columns, not {self._width}")


def _timestamp_reader(
    source: _Source, timestamp_format: str | None, tz: str | None
) -> TimestampReader:
    """Learn how a source writes its timestamps.

    :param source: The source.
    :param timestamp_format: Explicit timestamp format, if needed.
    :param tz: Timezone for naive timestamps.
    :return: The reader of its timestamps.
    :raises InvalidDataError: If a timestamp cannot be read.
    """
    timezone = _parse_timezone_param(tz)
    row: _Row | None = None

    def texts() -> Iterator[str]:
        nonlocal row
        for current in source.rows():
            row = current
            yield current.timestamp
            row = None

    try:
        return TimestampReader(texts(), timestamp_format, timezone)
    except (ValueError, OverflowError) as error:
        if row is None:
            # The source itself failed, between two rows: its error names the place
            raise
        raise _invalid_timestamp(source, row, error) from None


def _invalid_timestamp(
    source: _Source, row: _Row, error: ValueError | OverflowError
) -> InvalidDataError:
    return InvalidDataError(where=source.place(row.number),
                            why=f"invalid timestamp {row.timestamp!r}: {_why(error)}")


def _rows_in_time(
    source: _Source, reader: TimestampReader
) -> Iterator[tuple[_Row, int, int]]:
    """Read the rows of a source, the oldest first.

    :param source: The source.
    :param reader: The reader of its timestamps.
    :return: The rows with their Unix and wall-clock timestamps in milliseconds.
    :raises InvalidDataError: If a timestamp cannot be read.
    """
    rows: Iterable[_Row] = source.rows()
    if reader.newest_first:
        rows = reversed(list(rows))
    for row in rows:
        try:
            timestamp, wall_clock = reader.read(row.timestamp)
        except (ValueError, OverflowError) as error:
            raise _invalid_timestamp(source, row, error) from None
        yield row, timestamp, wall_clock


def _number(name: str, value: _Value, delimiter: str) -> float:
    """Read a price or a volume.

    :param name: What it is, for the diagnostic.
    :param value: Source cell or JSON number.
    :param delimiter: The cell separator of the source.
    :return: The number.
    :raises InvalidDataError: If it is not a number.
    """
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return parse_number(cast(str, value), delimiter)
    except (TypeError, ValueError):
        raise InvalidDataError(where=name, why=f"the {name} {value!r} is not a number") from None


def _ask_prices(values: list[_Value], delimiter: str) -> AskOHLC | None:
    """Build the ask side of a bar from its four source values.

    :param values: ``ask_open``, ``ask_high``, ``ask_low`` and ``ask_close``.
    :param delimiter: The cell separator of the source.
    :return: The ask prices, or ``None`` when every cell is empty.
    :raises InvalidDataError: If only some cells are empty or a cell is not a number.
    """
    empty = [isinstance(value, str) and not value.strip() for value in values]
    if all(empty):
        return None
    if any(empty):
        raise InvalidDataError(where="ask", why="incomplete ask prices")
    return AskOHLC(*(_number(name, value, delimiter) for name, value in zip(_ASK_NAMES, values)))


def _load(
    writer: OHLCVWriter,
    source: _Source,
    timestamp_format: str | None,
    tz: str | None,
    extra_csv_path: str | Path | None = None,
) -> None:
    """Write the bars of a source, the oldest first, without filling timestamp gaps.

    A bar whose high or low is not the extreme of its prices is written as the source
    states it; one warning tells how many there are.

    :param writer: Open v2 writer.
    :param source: The source.
    :param timestamp_format: Explicit timestamp format, if needed.
    :param tz: Timezone for naive timestamps.
    :param extra_csv_path: Optional destination for user extra columns.
    :raises InvalidDataError: If a row cannot produce a valid v2 record.
    """
    reader = _timestamp_reader(source, timestamp_format, tz)
    delimiter = source.delimiter
    faults = 0
    first_fault: _Row | None = None
    with _ExtraSidecar(extra_csv_path, source.extra_headers) as sidecar:
        for row, timestamp, _ in _rows_in_time(source, reader):
            try:
                open_, high, low, close = (
                    _number(name, value, delimiter)
                    for name, value in zip(_PRICE_FIELDS, row.prices)
                )
                volume = row.volume
                candle = OHLCV(
                    timestamp, open_, high, low, close,
                    # Without volume it counts as none
                    0.0 if volume is None or isinstance(volume, str) and is_blank(volume)
                    else _number("volume", volume, delimiter),
                    ask=None if row.ask is None else _ask_prices(row.ask, delimiter),
                )
            except (ValueError, OverflowError) as error:
                raise InvalidDataError(where=source.place(row.number),
                                       why=f"invalid OHLCV values: {_why(error)}") from None
            try:
                writer.write(candle, check_range=False)
            except ValueError as error:
                raise InvalidDataError(where=source.place(row.number), why=_why(error)) from None
            sidecar.write(row.extra)
            if price_range_fault(candle) is not None:
                faults += 1
                first_fault = first_fault or row
    if first_fault is not None:
        logger.warning(
            "%s: bars whose high or low is not the extreme of their prices, imported as they "
            "are: %d, the first is %s %d (%s)",
            source.path.name, faults, source.row_name, first_fault.number, first_fault.timestamp)


def _calendar_month_step(previous_wall_clock: int, wall_clock: int) -> int | None:
    """Return how many whole calendar months separate two wall-clock instants.

    A pair is month-aligned when both instants share the time of day and either the
    same day of month (bars stamped with their opening day) or the last day of their
    own month (bars stamped with their closing day, where January 31 is followed by
    February 28). Anything else belongs to a fixed-duration cadence — a four-week
    series, for instance — that must not be labelled ``M``.

    :param previous_wall_clock: Earlier wall-clock timestamp in milliseconds.
    :param wall_clock: Later wall-clock timestamp in milliseconds.
    :return: Positive month step, or ``None`` if the pair is not month-aligned.
    """
    epoch = datetime(1970, 1, 1)
    start = epoch + timedelta(milliseconds=previous_wall_clock)
    end = epoch + timedelta(milliseconds=wall_clock)
    if start.time() != end.time():
        return None
    if start.day != end.day:
        start_is_month_end = start.day == monthrange(start.year, start.month)[1]
        end_is_month_end = end.day == monthrange(end.year, end.month)[1]
        if not (start_is_month_end and end_is_month_end):
            return None
    step = (end.year - start.year) * 12 + end.month - start.month
    return step if step > 0 else None


def _infer_period(source: _Source, timestamp_format: str | None, tz: str | None) -> str:
    """Derive the nominal v2 period from the smallest positive source interval.

    The cadence is measured on the wall clock so a daylight-saving transition — which
    stretches or shrinks the UTC interval of an otherwise regular series — does not
    masquerade as a shorter period. The UTC value stays authoritative for ordering
    and duplicate detection, and is used as the interval whenever the wall-clock
    delta is not positive (a backwards local-clock shift).

    Calendar months are recognised from the wall-clock calendar fields before the
    elapsed-duration ladder is consulted, because months have no fixed length: a
    monthly series covering a leap February would otherwise be declared ``29D`` and
    one that never spans a February ``30D`` or ``31D``. Missing bars only widen the
    month steps, so the nominal period is their greatest common divisor rather than
    a single repeated step.

    :param source: The source.
    :param timestamp_format: Explicit timestamp format, if needed.
    :param tz: Timezone for naive timestamps.
    :return: Canonical TradingView period for the v2 header.
    :raises ValueError: If timestamps are duplicated, unordered, or too few.
    """
    previous: int | None = None
    previous_wall_clock: int | None = None
    smallest_interval: int | None = None
    month_step: int | None = None
    calendar_monthly = True
    count = 0

    reader = _timestamp_reader(source, timestamp_format, tz)
    for row, timestamp, wall_clock in _rows_in_time(source, reader):
        count += 1
        if previous is not None and previous_wall_clock is not None:
            elapsed_interval = timestamp - previous
            if elapsed_interval == 0:
                raise InvalidDataError(where=source.place(row.number),
                                       why=f"the timestamp {timestamp} is there twice")
            if elapsed_interval < 0:
                raise InvalidDataError(where=source.place(row.number),
                                       why=f"the timestamp {timestamp} follows {previous}")
            wall_interval = wall_clock - previous_wall_clock
            interval = wall_interval if wall_interval > 0 else elapsed_interval
            if smallest_interval is None or interval < smallest_interval:
                smallest_interval = interval
            if calendar_monthly:
                step = _calendar_month_step(previous_wall_clock, wall_clock)
                if step is None:
                    calendar_monthly = False
                else:
                    month_step = step if month_step is None else gcd(month_step, step)
        previous = timestamp
        previous_wall_clock = wall_clock

    if count < 2 or smallest_interval is None:
        raise ValueError("Cannot infer OHLCV period from fewer than two records")
    if calendar_monthly and month_step is not None:
        return f"{month_step}M"
    if smallest_interval % 1000 != 0:
        raise ValueError(
            f"Cannot represent inferred {smallest_interval} ms period in the OHLCV v2 header"
        )

    seconds = smallest_interval // 1000
    week = 60 * 60 * 24 * 7
    day = 60 * 60 * 24
    # No month heuristic below this point. Calendar months are recognised above from
    # the wall-clock fields, gaps included; anything that reaches here is measured by
    # elapsed duration alone, so a 28-day step is four weeks. Reading it as a month
    # would mislabel every four-week feed that happens to be missing a bar, whose
    # steps are then 28 and 56 days long.
    if seconds % week == 0:
        return f"{seconds // week}W"
    if seconds % day == 0:
        return f"{seconds // day}D"
    if seconds % 60 == 0:
        return str(seconds // 60)
    return f"{seconds}S"


def _csv_source(
    path: str | Path,
    timestamp_column: str | None = None,
    date_column: str | None = None,
    time_column: str | None = None,
) -> _CsvSource:
    """Open a CSV file, its delimiter told by the header.

    :param path: Source CSV path.
    :param timestamp_column: Explicit combined timestamp column.
    :param date_column: Explicit date column for split timestamps.
    :param time_column: Explicit time column for split timestamps.
    :return: The source.
    """
    with open(path, "r", encoding="utf-8-sig") as source:
        header = _QUOTED.sub("", source.readline())
    delimiter = max(",;\t|", key=header.count)
    return _CsvSource(path, delimiter, timestamp_column, date_column, time_column)


@_invalid_data
def infer_csv_period(
    path: str | Path,
    timestamp_format: str | None = None,
    timestamp_column: str | None = None,
    date_column: str | None = None,
    time_column: str | None = None,
    tz: str | None = None,
) -> str:
    """Infer the nominal v2 period from the smallest positive CSV timestamp delta.

    :param path: Source CSV path.
    :param timestamp_format: Explicit timestamp format, if needed.
    :param timestamp_column: Explicit combined timestamp column.
    :param date_column: Explicit date column for split timestamps.
    :param time_column: Explicit time column for split timestamps.
    :param tz: Timezone for naive timestamps.
    :return: Canonical TradingView period for the v2 header.
    :raises InvalidDataError: If timestamps are malformed, unordered, or insufficient.
    """
    source = _csv_source(path, timestamp_column, date_column, time_column)
    return _infer_period(source, timestamp_format, tz)


@_invalid_data
def load_from_csv(
    writer: OHLCVWriter,
    path: str | Path,
    timestamp_format: str | None = None,
    timestamp_column: str | None = None,
    date_column: str | None = None,
    time_column: str | None = None,
    tz: str | None = None,
    extra_csv_path: str | Path | None = None,
) -> None:
    """Load CSV rows into an open v2 writer without filling timestamp gaps.

    When ``extra_csv_path`` is supplied, non-OHLCV source columns are written to an
    atomic sidecar. Its data rows are strictly 1:1 and position-aligned with accepted
    binary records; absent timestamps create no placeholder rows.

    :param writer: Open v2 writer.
    :param path: Source CSV path.
    :param timestamp_format: Explicit timestamp format, if needed.
    :param timestamp_column: Explicit combined timestamp column.
    :param date_column: Explicit date column for split timestamps.
    :param time_column: Explicit time column for split timestamps.
    :param tz: Timezone for naive timestamps.
    :param extra_csv_path: Optional destination for user extra columns.
    :raises InvalidDataError: If headers or any source row are malformed.
    """
    source = _csv_source(path, timestamp_column, date_column, time_column)
    _load(writer, source, timestamp_format, tz, extra_csv_path)


def _detect_txt_delimiter(path: Path) -> str:
    with open(path, "r", encoding="utf-8-sig") as source:
        first_line = source.readline().strip()
    if not first_line:
        raise InvalidDataError(where=str(path), why="the file is empty or its first line is blank")

    counts = {delimiter: first_line.count(delimiter) for delimiter in ("\t", ";", "|")}
    counts = {delimiter: count for delimiter, count in counts.items() if count > 0}
    if not counts:
        raise InvalidDataError(where=str(path),
                               why="no supported delimiter found (tab, semicolon, or pipe)")
    return max(counts, key=counts.__getitem__)


def _parse_txt_line(line: str, delimiter: str) -> list[str]:
    """Parse one TXT line with single or double quotes and backslash escapes.

    :param line: Source line without its newline terminator.
    :param delimiter: Detected field delimiter.
    :return: Parsed fields.
    :raises ValueError: If a quoted field is not closed.
    """
    if not line:
        return []

    fields: list[str] = []
    current = ""
    quote: str | None = None
    index = 0
    while index < len(line):
        character = line[index]
        if character == "\\" and index + 1 < len(line):
            escaped = line[index + 1]
            replacements = {"n": "\n", "t": "\t", "r": "\r"}
            if escaped in ('"', "'", "\\", "n", "t", "r"):
                current += replacements.get(escaped, escaped)
                index += 2
                continue
        if character in ('"', "'") and quote is None:
            quote = character
            index += 1
            continue
        if character == quote:
            if index + 1 < len(line) and line[index + 1] == quote:
                current += character
                index += 2
                continue
            quote = None
            index += 1
            continue
        if character == delimiter and quote is None:
            fields.append(current)
            current = ""
            index += 1
            continue
        current += character
        index += 1

    if quote is not None:
        raise ValueError(f"Unclosed quote in line: {line[:50]}...")
    fields.append(current)
    return fields


def _txt_source(
    path: str | Path,
    timestamp_column: str | None = None,
    date_column: str | None = None,
    time_column: str | None = None,
) -> _TxtSource:
    """Open a TXT file, its delimiter told by the first line.

    :param path: Source TXT path.
    :param timestamp_column: Explicit combined timestamp column.
    :param date_column: Explicit date column for split timestamps.
    :param time_column: Explicit time column for split timestamps.
    :return: The source.
    """
    return _TxtSource(path, _detect_txt_delimiter(Path(path)),
                      timestamp_column, date_column, time_column)


@_invalid_data
def infer_txt_period(
    path: str | Path,
    timestamp_format: str | None = None,
    timestamp_column: str | None = None,
    date_column: str | None = None,
    time_column: str | None = None,
    tz: str | None = None,
) -> str:
    """Infer the nominal v2 period from the smallest positive TXT timestamp delta.

    :param path: Source TXT path.
    :param timestamp_format: Explicit timestamp format, if needed.
    :param timestamp_column: Explicit combined timestamp column.
    :param date_column: Explicit date column for split timestamps.
    :param time_column: Explicit time column for split timestamps.
    :param tz: Timezone for naive timestamps.
    :return: Canonical TradingView period for the v2 header.
    :raises InvalidDataError: If timestamps are malformed, unordered, or insufficient.
    """
    source = _txt_source(path, timestamp_column, date_column, time_column)
    return _infer_period(source, timestamp_format, tz)


@_invalid_data
def load_from_txt(
    writer: OHLCVWriter,
    path: str | Path,
    timestamp_format: str | None = None,
    timestamp_column: str | None = None,
    date_column: str | None = None,
    time_column: str | None = None,
    tz: str | None = None,
    extra_csv_path: str | Path | None = None,
) -> None:
    """Load delimited TXT rows into an open v2 writer without gap filling.

    Sidecar alignment follows the same accepted-record rule as :func:`load_from_csv`.
    Blank source lines are ignored and therefore do not create sidecar rows.

    :param writer: Open v2 writer.
    :param path: Source TXT path.
    :param timestamp_format: Explicit timestamp format, if needed.
    :param timestamp_column: Explicit combined timestamp column.
    :param date_column: Explicit date column for split timestamps.
    :param time_column: Explicit time column for split timestamps.
    :param tz: Timezone for naive timestamps.
    :param extra_csv_path: Optional destination for user extra columns.
    :raises InvalidDataError: If headers, quoting, or any source row are malformed.
    """
    source = _txt_source(path, timestamp_column, date_column, time_column)
    _load(writer, source, timestamp_format, tz, extra_csv_path)


def _json_records(path: Path) -> list[Mapping[str, _Value]]:
    with open(path, "r", encoding="utf-8") as source:
        data = json.load(source)

    if isinstance(data, Mapping):
        for key in _JSON_WRAPPER_NAMES:
            candidate = data.get(key)
            if isinstance(candidate, list):
                data = candidate
                break
        else:
            raise InvalidDataError(where=str(path), why="it holds no OHLCV data array")
    if not isinstance(data, list):
        raise InvalidDataError(where=str(path), why="it is not an array of OHLCV records")

    records: list[Mapping[str, _Value]] = []
    for index, record in enumerate(data, start=1):
        if not isinstance(record, Mapping):
            raise InvalidDataError(where=f"{path}: record {index}", why="it is not an object")
        records.append(record)
    return records


class _JsonSource(_Source):
    """A JSON array of records.

    :param path: Source JSON path.
    :param timestamp_field: Explicit combined timestamp field.
    :param date_field: Explicit date field for split timestamps.
    :param time_field: Explicit time field for split timestamps.
    :param mapping: Optional logical-to-source field mapping.
    :raises InvalidDataError: If the file holds no array of records or a required field is
        missing.
    """

    row_name = "record"

    def __init__(
        self,
        path: str | Path,
        timestamp_field: str | None,
        date_field: str | None,
        time_field: str | None,
        mapping: dict[str, str] | None,
    ):
        super().__init__(path)
        self._records = _json_records(self.path)
        if not self._records:
            raise InvalidDataError(where=str(self.path), why="the JSON array is empty")
        supplied = mapping or {}
        if date_field is None:
            timestamp_field = supplied.get("timestamp", timestamp_field)
        # Fields the caller names count as present: a record without one is an error there
        named = [supplied[name] for name in (*_PRICE_FIELDS, "volume") if name in supplied]
        named += [field for field in (timestamp_field, date_field, time_field) if field]
        self._fields = list(dict.fromkeys(
            [*named, *(name for record in self._records for name in record)]
        ))
        self._columns = find_columns(
            self._fields,
            timestamp_column=timestamp_field,
            date_column=date_field,
            time_column=time_field,
            given={name: self._fields.index(supplied[name])
                   for name in (*_PRICE_FIELDS, "volume") if name in supplied},
            where=str(self.path),
        )
        self._ask_names = [supplied.get(name, name) for name in _ASK_NAMES]

    def rows(self) -> Iterator[_Row]:
        fields, columns = self._fields, self._columns
        price_names = [fields[index] for index in columns.prices]
        volume_name = None if columns.volume is None else fields[columns.volume]
        time_names = [fields[index] for index in (columns.time, columns.clock)
                      if index is not None]
        for number, record in enumerate(self._records, start=1):
            prices = [record.get(name) for name in price_names]
            if all(price is None or isinstance(price, str) and is_blank(price)
                   for price in prices):
                continue
            for name in (*time_names, *price_names):
                if record.get(name) is None:
                    raise InvalidDataError(where=self.place(number),
                                           why=f"the field {name!r} is missing")
            cells = {name: str(record[name]) for name in time_names}
            yield _Row(
                number,
                columns.timestamp_text([cells.get(name, "") for name in fields]),
                prices,
                None if volume_name is None else record.get(volume_name),
                self._ask(number, record),
                [],
            )

    def _ask(self, number: int, record: Mapping[str, _Value]) -> list[_Value] | None:
        """Take the ask side out of a record.

        :param number: One-based record number.
        :param record: The record.
        :return: The ask prices, or ``None`` when the record has no ask field.
        :raises InvalidDataError: If only some ask fields are present.
        """
        missing = [name for name in self._ask_names if name not in record]
        if len(missing) == len(self._ask_names):
            return None
        if missing:
            raise InvalidDataError(where=self.place(number),
                                   why=f"incomplete ask prices, missing: {', '.join(missing)}")
        return [record[name] for name in self._ask_names]


@_invalid_data
def infer_json_period(
    path: str | Path,
    timestamp_format: str | None = None,
    timestamp_field: str | None = None,
    date_field: str | None = None,
    time_field: str | None = None,
    tz: str | None = None,
    mapping: dict[str, str] | None = None,
) -> str:
    """Infer the nominal v2 period from the smallest positive JSON timestamp delta.

    :param path: Source JSON path.
    :param timestamp_format: Explicit timestamp format, if needed.
    :param timestamp_field: Explicit combined timestamp field.
    :param date_field: Explicit date field for split timestamps.
    :param time_field: Explicit time field for split timestamps.
    :param tz: Timezone for naive timestamps.
    :param mapping: Optional logical-to-source field mapping.
    :return: Canonical TradingView period for the v2 header.
    :raises InvalidDataError: If timestamps are malformed, unordered, or insufficient.
    """
    source = _JsonSource(path, timestamp_field, date_field, time_field, mapping)
    return _infer_period(source, timestamp_format, tz)


@_invalid_data
def load_from_json(
    writer: OHLCVWriter,
    path: str | Path,
    timestamp_format: str | None = None,
    timestamp_field: str | None = None,
    date_field: str | None = None,
    time_field: str | None = None,
    tz: str | None = None,
    mapping: dict[str, str] | None = None,
) -> None:
    """Load JSON records into an open v2 writer without filling timestamp gaps.

    :param writer: Open v2 writer.
    :param path: Source JSON path.
    :param timestamp_format: Explicit timestamp format, if needed.
    :param timestamp_field: Explicit combined timestamp field.
    :param date_field: Explicit date field for split timestamps.
    :param time_field: Explicit time field for split timestamps.
    :param tz: Timezone for naive timestamps.
    :param mapping: Optional logical-to-source field mapping.
    :raises InvalidDataError: If the JSON structure or any record is malformed.
    """
    source = _JsonSource(path, timestamp_field, date_field, time_field, mapping)
    _load(writer, source, timestamp_format, tz)


def delimited_utc_offsets(path: str | Path, *, txt: bool = False) -> set[str]:
    """Collect the numeric UTC offsets the timestamps of a CSV or TXT file state.

    :param path: Source path.
    :param txt: Read the file as TXT, not as CSV.
    :return: The offsets as ``+0100``, empty when no timestamp states one.
    :raises ValueError: If the file has no usable header or a row is malformed.
    """
    source = _txt_source(path) if txt else _csv_source(path)
    offsets = {utc_offset(row.timestamp) for row in source.rows()}
    return {offset for offset in offsets if offset is not None}
