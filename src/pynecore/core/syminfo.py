from typing import Literal, NamedTuple, Self
from pathlib import Path
from dataclasses import dataclass, field
from datetime import time, date, datetime, timedelta
from bisect import bisect_right
from decimal import Decimal
from math import gcd

from pynecore.errorcodes import InvalidDataError
from pynecore.core.errors import PyneError

SymInfoInterval = NamedTuple("SymInfoInterval", [('day', int), ('start', time), ('end', time)])
SymInfoSession = NamedTuple("SymInfoSession", [('day', int), ('time', time)])
SymInfoAnchor = NamedTuple("SymInfoAnchor", [('day', int), ('time', time), ('align', time | None)])
"""TradingView's session start of one trading day (see :attr:`SymInfo.session_anchors`):
``time`` is the session open, ``align`` the start of the intraday bar grid when it lies
before the open (``None``: the grid starts at the open)."""
SymInfoAnchor.__new__.__defaults__ = (None,)
SymInfoScheduleVariant = NamedTuple("SymInfoScheduleVariant", [
    ('effective_from', date),
    ('opening_hours', list[SymInfoInterval]),
    ('session_starts', list[SymInfoSession]),
    ('session_ends', list[SymInfoSession]),
])
"""One era of a symbol's trading schedule, in effect from ``effective_from``
(an exchange-local trading-day date) until the next variant's date. See
:attr:`SymInfo.session_schedules`."""

# Commented TOML appended by ``save_toml`` when a symbol has no schedule history,
# so anyone opening the file sees how to add one. Valid TOML if uncommented.
_SESSION_SCHEDULE_EXAMPLE_COMMENT = """\
# Effective-dated session history (optional).
#
# Markets occasionally change their trading hours. A single static schedule then
# mis-confirms the part of a backtest that falls on the other side of the change.
# Add [[session_schedules]] blocks below -- oldest first, each self-contained --
# to describe that history. `effective_from` MUST be the first line of its block
# (an exchange-local trading-day date). A bar whose trading day is on or after a
# block's date uses that block; a date before the earliest block uses the
# earliest block. The flat opening_hours / session_starts / session_ends above
# are regenerated from the NEWEST variant on save, so edit the variants here, not
# the flat blocks.
#
# Example -- a market whose night session END moved 23:30 -> 23:00 on 2026-01-12:
#
# [[session_schedules]]
# effective_from = 2025-06-01
# [[session_schedules.opening_hours]]
# day = 0
# start = "10:00:00"
# end = "18:00:00"
# [[session_schedules.opening_hours]]
# day = 0
# start = "21:00:00"
# end = "23:30:00"
# [[session_schedules.session_starts]]
# day = 0
# time = "10:00:00"
# [[session_schedules.session_ends]]
# day = 0
# time = "23:30:00"
#
# [[session_schedules]]
# effective_from = 2026-01-12
# [[session_schedules.opening_hours]]
# day = 0
# start = "10:00:00"
# end = "18:00:00"
# [[session_schedules.opening_hours]]
# day = 0
# start = "21:00:00"
# end = "23:00:00"
# [[session_schedules.session_starts]]
# day = 0
# time = "10:00:00"
# [[session_schedules.session_ends]]
# day = 0
# time = "23:00:00\""""

# Commented TOML appended by ``save_toml`` when a symbol has no explicit session anchors
_SESSION_ANCHOR_EXAMPLE_COMMENT = """\
# TradingView session starts (optional). TradingView cuts intraday bars from its own
# session start, which can differ from the provider's opening: CAPITALCOM:US30
# reopens at 17:05 New York, its TradingView session starts at 17:00. Without this
# block the start is derived from session_starts and opening_hours. `align` (optional)
# starts the bar grid before the open (HKEX: open 09:30, grid 09:00).
#
# [[session_anchors]]
# day = 0
# time = "17:00:00\""""

# Grid of the derived session anchor: TradingView's session starts lie on quarter hours
_ANCHOR_GRID_MINUTES = 15


class SessionAnchors(list):
    """
    Session anchors :func:`resolve_session_anchors` returned: a weekday-sorted list of
    :data:`SymInfoSession`. A consumer that resolves its ``session_starts`` itself
    (:meth:`~pynecore.core.resampler.Resampler.get_bar_time`) uses these unchanged, so
    an explicit anchor is never moved by the derivation meant for provider opens.

    The grid origins of a grid that starts before the open carry those opens in
    :attr:`opens` (``None`` otherwise), so every consumer that is handed the grid as
    its ``session_starts`` stamps the session's first bar at the open.
    """
    __slots__ = ('opens',)

    def __init__(self, iterable=(), opens: 'list[SymInfoSession] | None' = None):
        super().__init__(iterable)
        #: The session opens of a grid aligned before them, else ``None``
        self.opens = opens


_ONE_DAY = timedelta(days=1)


def _rolls(iv: SymInfoInterval) -> bool:
    """:func:`~pynecore.core.resampler.rolls_trading_day` of an interval: it crosses
    midnight from an open that is not midnight itself (the resampler imports this module)."""
    return iv.end <= iv.start and not (
        iv.start.hour == 0 and iv.start.minute == 0 and iv.start.second == 0)


class ScheduleCorrections(dict):
    """
    The :attr:`SymInfo.session_corrections` of a symbol with an effective-dated session
    history (:attr:`SymInfo.session_schedules`).

    The flat ``opening_hours`` mirror the NEWEST variant, so every date of an older era
    trades on hours that differ from the weekly template -- exactly what a correction is.
    The explicit single-day entries are the dict's own items; :meth:`get` answers every
    other date of an older era with that era's hours, so each consumer that resolves a
    date as ``corrections.get(day, opening_hours)`` measures the date against the
    schedule in effect on it (NSE:NIFTY1! closed at 15:30 until 2026-08-03, at 15:40
    until 2026-12-07 and at 15:45 since: a daily bar of 2025 closes at 15:30).

    A session belongs to the variant of its TRADING day: one that crosses midnight from
    an evening open (the rule of :func:`~pynecore.core.resampler.rolls_trading_day`)
    takes the variant of the following date, like ``_dated_session_bar_closes`` does.
    Iteration, ``len`` and saving see the explicit entries only.
    """
    __slots__ = ('_schedules', '_froms', '_hours', '_derived')

    def __init__(self, explicit: 'dict[date, tuple[SymInfoInterval, ...]]',
                 schedules: 'list[SymInfoScheduleVariant]'):
        super().__init__(explicit)
        self._schedules = schedules
        self._froms = [v.effective_from for v in schedules]
        self._hours = [tuple(v.opening_hours) for v in schedules]
        #: Per-date hours derived from the history, computed on first use
        self._derived: dict[date, 'tuple[SymInfoInterval, ...] | None'] = {}

    def _era(self, day: date) -> int:
        """Index of the variant in effect on trading day ``day`` (the oldest before it)."""
        return max(0, bisect_right(self._froms, day) - 1)

    def get(self, day: date, default=None):
        """
        The hours ``day`` trades on when they differ from the weekly template.

        :param day: Exchange-local date a session opens on.
        :param default: Returned when the template (the newest variant) applies.
        :return: The explicit correction, the hours of the date's own era, or ``default``.
        """
        explicit = dict.get(self, day)
        if explicit is not None:
            return explicit
        try:
            hours = self._derived[day]
        except KeyError:
            hours = self._derived[day] = self._derive(day)
        return default if hours is None else hours

    def _derive(self, day: date) -> 'tuple[SymInfoInterval, ...] | None':
        """``day``'s intervals under its own era, ``None`` when that is the newest one."""
        newest = len(self._schedules) - 1
        own = self._era(day)
        rolled = self._era(day + _ONE_DAY)
        if own == newest and rolled == newest:
            return None
        weekday = day.weekday()
        return tuple(
            [iv for iv in self._hours[own] if iv.day == weekday and not _rolls(iv)]
            + [iv for iv in self._hours[rolled] if iv.day == weekday and _rolls(iv)])

    def __bool__(self) -> bool:
        return True

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, ScheduleCorrections) and dict.__eq__(self, other)
                and self._froms == other._froms and self._hours == other._hours)

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self):
        return ScheduleCorrections, (dict(self), self._schedules)


def default_mincontract(sym_type: str, basecurrency: str | None = None) -> float:
    """
    Heuristic minimum order quantity step for symbols whose data source does
    not expose one.

    Crypto exchanges quote fractional lot steps (BTC pairs commonly 1e-5,
    other coins 1e-4); everything else trades in whole contracts. This is the
    last resort of the ``mincontract`` resolution chain (exchange value ->
    volume-data analysis -> heuristic), and it also fills the gap when
    loading symbol info saved before ``mincontract`` existed.

    :param sym_type: The symbol type (``SymInfo.type``).
    :param basecurrency: The symbol's base currency, if known.
    :return: The estimated minimum quantity step.
    """
    if sym_type == 'crypto':
        return 1e-05 if basecurrency == 'BTC' else 1e-04
    return 1.0


@dataclass(kw_only=True, slots=True)
class SymInfo:
    """
    Symbol information dataclass

    It is stored in TOML format in the working directory. It is initially from the provider, but
    users can edit according to their needs to make it compatible with the TradingView platform.
    It is almost impossible to make providers fully compatible, this is why users may need to
    edit the symbol information in very specific cases.
    """
    prefix: str
    description: str
    ticker: str
    currency: str
    basecurrency: str | None = None
    period: str
    type: Literal[
        "stock", "fund", "dr", "right", "bond", "warrant", "structured", "index", "forex",
        "futures", "spread", "economic", "fundamental", "crypto", "spot", "swap", "option",
        "commodity", "other"
    ]
    volumetype: Literal["base", "quote", "tick", "n/a"] = 'base'
    mintick: float
    pricescale: int
    minmove: int = 1
    pointvalue: float
    mincontract: float
    """Minimum order quantity step (Pine ``syminfo.mincontract``); order sizes
    are truncated to this grid. Always positive: filled from the exchange when
    available, otherwise estimated from volume data or the
    :func:`default_mincontract` heuristic."""
    opening_hours: list[SymInfoInterval]
    session_starts: list[SymInfoSession]
    session_ends: list[SymInfoSession]
    session_anchors: list[SymInfoAnchor] = field(default_factory=list)
    """TradingView's own session start of each trading day, in the exchange timezone.
    TradingView cuts intraday bars from these instants, not from the hours the data
    provider trades: CAPITALCOM:US30 reopens at 17:05 New York after a five-minute
    pause, while TradingView's session -- and so its 2-minute grid and its daily bar
    stamp -- starts at 17:00. An entry's ``align`` is the start of the intraday grid
    when TradingView aligns it before the open (HKEX opens at 09:30 on a grid that
    starts at 09:00). The entries replace :attr:`session_starts` as the grid origin
    entirely, so a reopening after an intraday break that is not listed continues
    the grid. Empty: derived from :attr:`session_starts` and :attr:`opening_hours`
    (see :func:`resolve_session_anchors`). Describes the regular hours."""
    session_schedules: list[SymInfoScheduleVariant] = field(default_factory=list)
    """Optional effective-dated session history (oldest first). When non-empty the
    flat ``opening_hours`` / ``session_starts`` / ``session_ends`` mirror the
    newest variant; consumers that need a schedule for a specific date resolve it
    via :meth:`schedule_for` / :meth:`schedule_index_for`. Empty for the common
    case of a symbol whose hours never changed."""
    session_corrections: dict[date, tuple[SymInfoInterval, ...]] = field(default_factory=dict)
    """Single-day exceptions to the weekly schedule, keyed by exchange-local date:
    the intervals that replace that date's ``opening_hours`` (an empty tuple means
    the market did not trade at all). Exchanges shorten sessions on a handful of
    days a year — US equities close at 13:00 the day after Thanksgiving, on
    Christmas Eve and around Independence Day — and a bar on such a day closes at
    the early close, not at the regular one. That is not derivable from the bar
    data (the day's last bar is a stub with no marker), so it comes from the
    exchange calendar the data source publishes."""
    extended_hours: list[SymInfoInterval] = field(default_factory=list)
    """The symbol's extended trading hours (pre-market through post-market) as a
    weekly template, in the exchange timezone: a US stock's 04:00-20:00 New York
    around its 09:30-16:00 regular session. Empty when the symbol has no session
    beyond the regular one, which is every market that is not an exchange-listed
    stock or fund."""
    extended_session_corrections: dict[date, tuple[SymInfoInterval, ...]] = field(
        default_factory=dict)
    """Single-day exceptions of the extended hours, like :attr:`session_corrections`
    (a US stock's early close ends its extended hours at 17:00)."""
    session: Literal["regular", "extended"] = 'regular'
    """Which hours the data follows (Pine ``syminfo.session``). ``"extended"`` bars
    cover the extended hours, and the symbol's own session -- ``opening_hours``,
    ``session_starts``, ``session_ends``, ``session_corrections`` as loaded -- is
    the extended one, the regular hours being kept in :attr:`regular_hours` and
    :attr:`regular_session_corrections`. A dated schedule history describes the
    regular hours only."""
    regular_hours: list[SymInfoInterval] | None = None
    """The regular hours of an ``"extended"`` symbol; ``None`` on a regular one,
    whose regular hours are :attr:`opening_hours`."""
    regular_session_corrections: dict[date, tuple[SymInfoInterval, ...]] | None = None
    """The regular hours' single-day exceptions of an ``"extended"`` symbol."""
    timezone: str = 'UTC'

    avg_spread: float | None = None
    taker_fee: float | None = None
    maker_fee: float | None = None

    # Reference data (None when the data source does not expose it)
    country: str | None = None
    sector: str | None = None
    industry: str | None = None
    isin: str | None = None

    # Futures contract information
    expiration_date: int | None = None  # UNIX timestamp
    current_contract: str | None = None

    # Fundamentals (stocks only, None elsewhere)
    employees: int | None = None
    shareholders: int | None = None
    shares_outstanding_total: float | None = None
    shares_outstanding_float: float | None = None

    # Analyst recommendation counts
    recommendations_buy: int | None = None
    recommendations_buy_strong: int | None = None
    recommendations_date: int | None = None  # UNIX timestamp
    recommendations_hold: int | None = None
    recommendations_sell: int | None = None
    recommendations_sell_strong: int | None = None
    recommendations_total: int | None = None

    # Analyst price target information (added 2025-07-08)
    target_price_average: float | None = None
    target_price_high: float | None = None
    target_price_low: float | None = None
    target_price_median: float | None = None
    target_price_date: int | None = None  # UNIX timestamp
    target_price_estimates: int | None = None

    def __post_init__(self):
        # A dated history describes the regular hours: its older eras become corrections
        # of the regular template, wherever that template lives
        if len(self.session_schedules) > 1:
            if self.regular_hours is None:
                self.session_corrections = ScheduleCorrections(
                    self.session_corrections, self.session_schedules)
            else:
                self.regular_session_corrections = ScheduleCorrections(
                    self.regular_session_corrections or {}, self.session_schedules)

    @classmethod
    def load_toml(cls, path: Path) -> Self:
        """
        Load SymInfo object from TOML file.

        :param path: Path to the TOML file
        :return: SymInfo instance
        :raises InvalidDataError: If the file is not TOML, or required fields are missing
            or invalid
        """
        try:
            return cls._parse_toml(path)
        except PyneError:
            raise
        except KeyError as error:
            raise InvalidDataError(where=str(path),
                                   why=f"the field {error.args[0]!r} is missing") from None
        except (ValueError, TypeError) as error:
            raise InvalidDataError(where=str(path), why=str(error)) from None

    @classmethod
    def _parse_toml(cls, path: Path) -> Self:
        """
        The SymInfo of a TOML file, its faults raised as Python's exceptions.

        :param path: Path to the TOML file
        :return: SymInfo instance
        """
        import tomllib

        with open(path, 'rb') as f:
            data = tomllib.load(f)

        if 'symbol' not in data:
            raise ValueError("the [symbol] section is missing")

        symbol = data['symbol']

        # Parse time strings in arrays
        # noinspection PyShadowingNames
        def parse_time(time_str: str) -> time:
            """Parse time string in HH:MM:SS fmt"""
            h, m, s = map(int, time_str.split(':'))
            return time(h, m, s)

        def parse_day(value: object) -> int:
            """Validate a schedule weekday: ``0`` = Monday ... ``6`` = Sunday"""
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 6:
                raise ValueError(f"Invalid schedule day {value!r} in {path}: expected "
                                 f"0 (Monday) ... 6 (Sunday)")
            return value

        # Convert opening hours
        opening_hours = []
        for oh in data.get('opening_hours', []):
            opening_hours.append(SymInfoInterval(
                day=parse_day(oh['day']),
                start=parse_time(oh['start']),
                end=parse_time(oh['end'])
            ))

        # Convert session times
        session_starts = []
        for s in data.get('session_starts', []):
            session_starts.append(SymInfoSession(
                day=parse_day(s['day']),
                time=parse_time(s['time'])
            ))

        session_ends = []
        for s in data.get('session_ends', []):
            session_ends.append(SymInfoSession(
                day=parse_day(s['day']),
                time=parse_time(s['time'])
            ))

        session_anchors = [
            SymInfoAnchor(day=parse_day(a['day']), time=parse_time(a['time']),
                          align=parse_time(a['align']) if 'align' in a else None)
            for a in data.get('session_anchors', [])]

        # Effective-dated session history (optional). Each variant is a
        # self-contained schedule taking effect on its ``effective_from``
        # exchange-local trading day. The list is sorted ascending and, when
        # present, overwrites the flat fields above with the NEWEST variant so
        # setup-time classification and the live "now" both see today's calendar.
        # noinspection PyShadowingNames
        def parse_local_date(value: object, what: str) -> date:
            """Normalize a TOML local-date / local-datetime / ISO string to a date."""
            if isinstance(value, datetime):  # datetime first: it subclasses date
                return value.date()
            if isinstance(value, date):
                return value
            if isinstance(value, str):
                return date.fromisoformat(value.replace(' ', 'T').split('T')[0])
            raise ValueError(f"Invalid {what} type "
                             f"{type(value).__name__}: expected a date or YYYY-MM-DD string")

        session_schedules: list[SymInfoScheduleVariant] = []
        seen_effective: set[date] = set()
        for sched in data.get('session_schedules', []):
            if 'effective_from' not in sched:
                raise ValueError("session_schedules entry is missing 'effective_from'")
            eff = parse_local_date(sched['effective_from'], "session_schedules effective_from")
            if eff in seen_effective:
                raise ValueError(f"Duplicate session_schedules effective_from: {eff}")
            seen_effective.add(eff)
            session_schedules.append(SymInfoScheduleVariant(
                effective_from=eff,
                opening_hours=[SymInfoInterval(day=parse_day(oh['day']),
                                               start=parse_time(oh['start']),
                                               end=parse_time(oh['end']))
                              for oh in sched.get('opening_hours', [])],
                session_starts=[SymInfoSession(day=parse_day(s['day']),
                                               time=parse_time(s['time']))
                                for s in sched.get('session_starts', [])],
                session_ends=[SymInfoSession(day=parse_day(s['day']),
                                             time=parse_time(s['time']))
                             for s in sched.get('session_ends', [])],
            ))
        session_schedules.sort(key=lambda v: v.effective_from)

        # A table saved with its evening sessions cut at midnight would count every
        # evening to the day before
        from .week_sessions import join_cut_corrections, join_cut_sessions

        saved_hours = session_schedules[-1].opening_hours if session_schedules else opening_hours
        joined = join_cut_sessions(opening_hours)
        if joined is not None:
            opening_hours, session_starts, session_ends = joined
        for index, variant in enumerate(session_schedules):
            joined = join_cut_sessions(variant.opening_hours)
            if joined is not None:
                session_schedules[index] = SymInfoScheduleVariant(variant.effective_from, *joined)

        if session_schedules:
            # History is the source of truth: the flat blocks mirror the newest.
            newest = session_schedules[-1]
            opening_hours = newest.opening_hours
            session_starts = newest.session_starts
            session_ends = newest.session_ends

        # Single-day calendar exceptions. One block lists every date sharing the
        # same corrected hours, so a decade of early closes stays a few lines. The
        # interval's weekday is the date's own -- it is not written out, and a
        # value contradicting the date could only be wrong.
        def parse_corrections(key: str) -> dict[date, tuple[SymInfoInterval, ...]]:
            """Parse the ``[[<key>]]`` blocks of dated exceptions to a weekly template"""
            corrections: dict[date, tuple[SymInfoInterval, ...]] = {}
            for corr in data.get(key, []):
                hours = [(parse_time(iv['start']), parse_time(iv['end']))
                         for iv in corr.get('opening_hours', [])]
                for raw_date in corr.get('dates', []):
                    corrected = parse_local_date(raw_date, f"{key} date")
                    if corrected in corrections:
                        raise ValueError(f"Duplicate {key} date: {corrected}")
                    corrections[corrected] = tuple(
                        SymInfoInterval(day=corrected.weekday(), start=start, end=end)
                        for start, end in hours)
            return corrections

        session_corrections = parse_corrections('session_corrections')
        if session_corrections and opening_hours != saved_hours:
            session_corrections = join_cut_corrections(
                session_corrections, saved_hours, opening_hours)

        extended_hours = [
            SymInfoInterval(day=parse_day(oh['day']), start=parse_time(oh['start']),
                            end=parse_time(oh['end']))
            for oh in data.get('extended_hours', [])]
        extended_session_corrections = parse_corrections('extended_session_corrections')

        # Bars of the extended hours: the symbol's own session is the extended
        # template, the regular one is kept aside for the session.* properties
        session = symbol.get('session', 'regular')
        if session not in ('regular', 'extended'):
            raise ValueError(f"Invalid session {session!r}: expected 'regular' or 'extended'")
        regular_hours = None
        regular_session_corrections = None
        if session == 'extended' and extended_hours:
            regular_hours = opening_hours
            regular_session_corrections = session_corrections
            opening_hours = extended_hours
            session_starts = [SymInfoSession(day=oh.day, time=oh.start) for oh in extended_hours]
            session_ends = [SymInfoSession(day=oh.day, time=oh.end) for oh in extended_hours]
            session_corrections = extended_session_corrections

        # Create instance with all fields
        return cls(
            prefix=symbol['prefix'],
            description=symbol['description'],
            ticker=symbol['ticker'],
            currency=symbol['currency'],
            basecurrency=symbol['basecurrency'] if 'basecurrency' in symbol else None,
            period=symbol['period'],
            type=symbol['type'],
            mintick=symbol['mintick'],
            pricescale=symbol['pricescale'],
            minmove=symbol.get('minmove', 1),
            pointvalue=symbol['pointvalue'],
            # Files saved before mincontract existed fall back to the heuristic
            mincontract=(float(symbol.get('mincontract', 0.0))
                         or default_mincontract(symbol['type'], symbol.get('basecurrency'))),
            opening_hours=opening_hours,
            session_starts=session_starts,
            session_ends=session_ends,
            session_anchors=session_anchors,
            session_schedules=session_schedules,
            session_corrections=session_corrections,
            extended_hours=extended_hours,
            extended_session_corrections=extended_session_corrections,
            session=session,
            regular_hours=regular_hours,
            regular_session_corrections=regular_session_corrections,
            timezone=symbol.get('timezone', 'UTC'),
            volumetype=symbol.get('volumetype', 'base'),
            avg_spread=symbol.get('avg_spread'),
            taker_fee=symbol.get('taker_fee'),
            maker_fee=symbol.get('maker_fee'),
            country=symbol.get('country'),
            sector=symbol.get('sector'),
            industry=symbol.get('industry'),
            isin=symbol.get('isin'),
            expiration_date=symbol.get('expiration_date'),
            current_contract=symbol.get('current_contract'),
            employees=symbol.get('employees'),
            shareholders=symbol.get('shareholders'),
            shares_outstanding_total=symbol.get('shares_outstanding_total'),
            shares_outstanding_float=symbol.get('shares_outstanding_float'),
            recommendations_buy=symbol.get('recommendations_buy'),
            recommendations_buy_strong=symbol.get('recommendations_buy_strong'),
            recommendations_date=symbol.get('recommendations_date'),
            recommendations_hold=symbol.get('recommendations_hold'),
            recommendations_sell=symbol.get('recommendations_sell'),
            recommendations_sell_strong=symbol.get('recommendations_sell_strong'),
            recommendations_total=symbol.get('recommendations_total'),
            target_price_average=symbol.get('target_price_average'),
            target_price_high=symbol.get('target_price_high'),
            target_price_low=symbol.get('target_price_low'),
            target_price_median=symbol.get('target_price_median'),
            target_price_date=symbol.get('target_price_date'),
            target_price_estimates=symbol.get('target_price_estimates')
        )

    def save_toml(self, path: Path):
        """
        Save SymInfo object to TOML-like fmt without dependencies.
        Organizes data under [symbol] section.
        None values are commented out with '#key ='

        An existing [download] section (written by `pyne data download`, see
        core.download_info) is preserved verbatim across the rewrite.

        :param path: Path to save the file
        """
        from .download_info import extract_download_section

        preserved_download = None
        if path.exists():
            try:
                preserved_download = extract_download_section(path.read_text(encoding='utf-8'))
            except OSError:
                pass

        def time_to_str(t):
            """Convert time object to string"""
            return t.strftime("%H:%M:%S")

        # noinspection PyShadowingNames
        def format_field(key, value):
            """Format field to TOML string"""
            if value is None:
                return f"#{key} ="
            if isinstance(value, str):
                return f"{key} = \"{value}\""
            if isinstance(value, bool):
                return f"{key} = {str(value).lower()}"
            if isinstance(value, float):
                return f"{key} = {value:.8f}"
            return f"{key} = {value}"

        lines = ["[symbol]"]  # Root table/section

        # Basic fields
        for key in ['prefix', 'description', 'ticker', 'currency', 'basecurrency',
                    'period', 'type', 'mintick', 'pricescale', 'minmove', 'pointvalue',
                    'mincontract', 'timezone', 'session', 'volumetype', 'avg_spread',
                    'taker_fee', 'maker_fee',
                    'country', 'sector', 'industry', 'isin',
                    'expiration_date', 'current_contract',
                    'employees', 'shareholders',
                    'shares_outstanding_total', 'shares_outstanding_float',
                    'recommendations_buy', 'recommendations_buy_strong', 'recommendations_date',
                    'recommendations_hold', 'recommendations_sell', 'recommendations_sell_strong',
                    'recommendations_total',
                    'target_price_average', 'target_price_high', 'target_price_low',
                    'target_price_median', 'target_price_date', 'target_price_estimates']:
            lines.append(format_field(key, getattr(self, key)))

        # Arrays of tables. With an effective-dated history the flat blocks mirror
        # the NEWEST variant (the load-time invariant); regenerate them from it on
        # save so a programmatic edit that left ``self.*`` stale cannot leak the old
        # schedule into the flat block -- this is what the comment below promises.
        if self.session_schedules:
            newest = self.session_schedules[-1]
            flat_opening_hours = newest.opening_hours
            flat_session_starts = newest.session_starts
            flat_session_ends = newest.session_ends
        elif self.regular_hours is not None:
            # Loaded as extended: the regular template is the one written back
            flat_opening_hours = self.regular_hours
            flat_session_starts = [SymInfoSession(day=oh.day, time=oh.start)
                                   for oh in self.regular_hours]
            flat_session_ends = [SymInfoSession(day=oh.day, time=oh.end)
                                 for oh in self.regular_hours]
        else:
            flat_opening_hours = self.opening_hours
            flat_session_starts = self.session_starts
            flat_session_ends = self.session_ends
        regular_corrections = (self.session_corrections if self.regular_session_corrections is None
                               else self.regular_session_corrections)

        lines.append("\n# Opening hours")
        for oh in flat_opening_hours:
            lines.append("[[opening_hours]]")
            lines.append(f"day = {oh.day}")
            lines.append(f'start = "{time_to_str(oh.start)}"')
            lines.append(f'end = "{time_to_str(oh.end)}"')
            lines.append("")

        lines.append("# Session starts")
        for s in flat_session_starts:
            lines.append("[[session_starts]]")
            lines.append(f"day = {s.day}")
            lines.append(f'time = "{time_to_str(s.time)}"')
            lines.append("")

        lines.append("# Session ends")
        for s in flat_session_ends:
            lines.append("[[session_ends]]")
            lines.append(f"day = {s.day}")
            lines.append(f'time = "{time_to_str(s.time)}"')
            lines.append("")

        if self.session_anchors:
            lines.append("# TradingView session starts: the intraday bar grid starts here (or")
            lines.append("# at `align`) and daily bars are stamped here")
            for a in self.session_anchors:
                lines.append("[[session_anchors]]")
                lines.append(f"day = {a.day}")
                lines.append(f'time = "{time_to_str(a.time)}"')
                if a.align is not None:
                    lines.append(f'align = "{time_to_str(a.align)}"')
                lines.append("")
        else:
            lines.append(_SESSION_ANCHOR_EXAMPLE_COMMENT)
            lines.append("")

        # Effective-dated session history, or a commented example when absent.
        if self.session_schedules:
            lines.append("# Effective-dated session history (oldest first). The flat")
            lines.append("# opening_hours / session_starts / session_ends above are regenerated")
            lines.append("# from the newest variant on save -- edit the variants below.")
            for variant in self.session_schedules:
                lines.append("[[session_schedules]]")
                lines.append(f"effective_from = {variant.effective_from.isoformat()}")
                for oh in variant.opening_hours:
                    lines.append("[[session_schedules.opening_hours]]")
                    lines.append(f"day = {oh.day}")
                    lines.append(f'start = "{time_to_str(oh.start)}"')
                    lines.append(f'end = "{time_to_str(oh.end)}"')
                for s in variant.session_starts:
                    lines.append("[[session_schedules.session_starts]]")
                    lines.append(f"day = {s.day}")
                    lines.append(f'time = "{time_to_str(s.time)}"')
                for s in variant.session_ends:
                    lines.append("[[session_schedules.session_ends]]")
                    lines.append(f"day = {s.day}")
                    lines.append(f'time = "{time_to_str(s.time)}"')
                lines.append("")
        else:
            lines.append(_SESSION_SCHEDULE_EXAMPLE_COMMENT)
            lines.append("")

        # noinspection PyShadowingNames
        def write_corrections(key: str, corrections: dict[date, tuple[SymInfoInterval, ...]],
                              heading: str) -> None:
            """Single-day calendar exceptions, grouped by identical hours so one block
            covers every date that shares them."""
            if not corrections:
                return
            groups: dict[tuple[tuple[time, time], ...], list[date]] = {}
            for corrected in sorted(corrections):
                groups.setdefault(tuple((iv.start, iv.end) for iv in corrections[corrected]),
                                  []).append(corrected)
            lines.append(heading)
            lines.append("# differ from the weekly schedule. Empty opening_hours = closed.")
            for hours, dates in groups.items():
                lines.append(f"[[{key}]]")
                intervals = ", ".join(
                    f'{{ start = "{time_to_str(start)}", end = "{time_to_str(end)}" }}'
                    for start, end in hours)
                lines.append(f"opening_hours = [{intervals}]")
                lines.append("dates = [" + ", ".join(d.isoformat() for d in dates) + "]")
                lines.append("")

        write_corrections('session_corrections', regular_corrections,
                          "# Single-day calendar exceptions: dates whose trading hours")

        if self.extended_hours:
            lines.append("# Extended trading hours (pre-market through post-market)")
            for oh in self.extended_hours:
                lines.append("[[extended_hours]]")
                lines.append(f"day = {oh.day}")
                lines.append(f'start = "{time_to_str(oh.start)}"')
                lines.append(f'end = "{time_to_str(oh.end)}"')
                lines.append("")
            write_corrections('extended_session_corrections', self.extended_session_corrections,
                              "# Single-day exceptions of the extended hours: dates whose hours")

        if preserved_download:
            lines.append(preserved_download)
            lines.append("")

        # Write to file
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

    @property
    def regular_session_anchors(self) -> list[SymInfoAnchor] | None:
        """
        The explicit :attr:`session_anchors` when they apply, else ``None``.

        They describe the regular hours, so a symbol loaded with its extended hours
        derives its anchors from its own (extended) session instead.
        """
        return self.session_anchors if self.session == 'regular' else None

    def resolved_session_anchors(self) -> tuple[list[SymInfoSession], list[SymInfoSession]]:
        """
        TradingView's session opens and intraday grid origins of this symbol.

        The explicit :attr:`session_anchors` describe the regular hours, so a symbol
        loaded with its extended hours derives them from its own (extended) session.

        :return: ``(opens, grid)`` from :func:`resolve_session_anchors`
        """
        return resolve_session_anchors(
            self.regular_session_anchors, self.session_starts, self.opening_hours)

    @property
    def has_schedule_history(self) -> bool:
        """``True`` when an effective-dated session history is present."""
        return bool(self.session_schedules)

    def schedule_index_for(self, d: date) -> int:
        """
        Index into :attr:`session_schedules` of the variant effective on ``d``.

        The chain is sorted ascending by ``effective_from`` at load time, so this
        is the last variant with ``effective_from <= d``. A date before the first
        variant clamps to index ``0`` (the oldest variant), never to the flat
        fields -- those mirror the NEWEST schedule and would reintroduce the stale
        divergence. Requires a non-empty :attr:`session_schedules`.

        :param d: Exchange-local trading-day date.
        :return: Index into :attr:`session_schedules`.
        """
        idx = 0
        for i, variant in enumerate(self.session_schedules):
            if variant.effective_from <= d:
                idx = i
            else:
                break
        return idx

    def schedule_for(self, d: date) -> tuple[
            list[SymInfoInterval], list[SymInfoSession], list[SymInfoSession]]:
        """
        Resolve the session schedule effective on date ``d``.

        Without history this returns the flat :attr:`opening_hours` /
        :attr:`session_starts` / :attr:`session_ends`, so a migrated caller is
        bit-identical to the pre-history behaviour. With history it returns the
        variant selected by :meth:`schedule_index_for`.

        :param d: Exchange-local trading-day date.
        :return: ``(opening_hours, session_starts, session_ends)`` effective on ``d``.
        """
        if not self.session_schedules:
            return self.opening_hours, self.session_starts, self.session_ends
        v = self.session_schedules[self.schedule_index_for(d)]
        return v.opening_hours, v.session_starts, v.session_ends


def mintick_decimals(mintick: float) -> int:
    """
    Number of decimal places implied by a symbol's ``mintick``.

    Derived from ``str(mintick)`` (Python's shortest round-trip repr), so
    ``0.05`` yields ``2`` and ``0.025`` yields ``3`` without exposing float
    dust (``f"{0.05:.20f}"`` would be ``"0.05000000000000000278"``). This
    mirrors the ``format.mintick`` logic in :mod:`pynecore.lib.string` and is
    correct for fractional tick grids, where ``pricescale`` may be
    ``round(1 / mintick)`` (e.g. ``20`` for ``0.05``) rather than a power of
    ten.

    :param mintick: The symbol's minimum tick size.
    :return: Decimal place count, ``0`` for non-positive or integer ticks.
    """
    if not mintick or mintick <= 0:
        return 0
    # ``Decimal`` reads the shortest repr exactly, so scientific notation
    # (``7.5e-05``) counts its true digits instead of fixed-point float dust.
    exponent = Decimal(str(mintick)).normalize().as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def tick_grid(mintick: float) -> tuple[int, int]:
    """
    Integer ``(minmove, pricescale)`` pair expressing ``mintick``.

    Pine defines ``mintick = minmove / pricescale``. A tick that is an integer
    reciprocal keeps ``minmove = 1`` (``0.05`` -> ``(1, 20)``); any other tick
    takes a power-of-ten ``pricescale`` from its decimal places and the
    matching ``minmove`` (``5.0`` -> ``(5, 1)``, ``0.03`` -> ``(3, 100)``,
    ``2.5`` -> ``(25, 10)``). A decimal grid wider than the 32-bit OHLCV
    header fields is reduced by its greatest common divisor (``7.5e-9`` ->
    ``(3, 400000000)``).

    :param mintick: The symbol's minimum tick size.
    :return: ``(minmove, pricescale)``, both positive integers.
    :raises ValueError: If ``mintick`` is not positive or has no exact grid
        that fits the 32-bit OHLCV header fields.
    """
    if not mintick > 0.0:
        raise ValueError(f"mintick must be positive, got {mintick!r}")
    pricescale = round(1.0 / mintick)
    if pricescale >= 1 and abs(mintick * pricescale - 1.0) <= 1e-9:
        minmove = 1
    else:
        pricescale = 10 ** mintick_decimals(mintick)
        minmove = round(mintick * pricescale)
        if minmove < 1 or abs(minmove / pricescale - mintick) > mintick * 1e-9:
            raise ValueError(f"mintick {mintick!r} has no exact minmove / pricescale grid")
        if pricescale >= 1 << 32:
            divisor = gcd(minmove, pricescale)
            minmove //= divisor
            pricescale //= divisor
    if minmove >= 1 << 32 or pricescale >= 1 << 32:
        raise ValueError(f"mintick {mintick!r} needs a tick grid wider than 32 bits")
    return minmove, pricescale


def _trades_between(opening_hours: list[SymInfoInterval], day: int, lo: time, hi: time) -> bool:
    """
    Whether the weekly template trades at any instant of ``[lo, hi)`` on weekday ``day``.

    :param opening_hours: Weekly template; an interval ending at or before its start
                          runs into the next day
    :param day: Weekday, ``0`` = Monday
    :param lo: Start of the probed span
    :param hi: End of the probed span (exclusive), after ``lo`` on the same day
    :return: ``True`` when an interval overlaps the span
    """
    lo_s = lo.hour * 3600 + lo.minute * 60 + lo.second
    hi_s = hi.hour * 3600 + hi.minute * 60 + hi.second
    for iv_day, start, end in opening_hours:
        a = start.hour * 3600 + start.minute * 60 + start.second
        b = end.hour * 3600 + end.minute * 60 + end.second
        if iv_day == day:
            # An overnight interval holds the rest of its opening day
            if a < hi_s and (86_400 if b <= a else b) > lo_s:
                return True
        elif (iv_day + 1) % 7 == day and b <= a and b > lo_s:
            # The next-day part of an overnight interval
            return True
    return False


def resolve_session_anchors(
        session_anchors: list[SymInfoAnchor] | None,
        session_starts: list[SymInfoSession] | None,
        opening_hours: list[SymInfoInterval] | None,
) -> tuple[list[SymInfoSession], list[SymInfoSession]]:
    """
    TradingView's session opens and intraday grid origins of a symbol.

    The result is a :class:`SessionAnchors`, which a consumer that resolves its input
    itself uses unchanged, so a caller may hand it on as that consumer's
    ``session_starts``. Derived anchors also resolve to themselves.

    MEASURED (TradingView, 2026-11-27, 29 symbols on 2-240 minute charts, regular and
    extended hours, and ``time(tf)`` / ``request.security`` / ``timeframe.change`` on
    1-minute charts): every intraday bar grid starts at TradingView's own session start
    of the trading day -- not at the provider's reopening, the hour, midnight or the UTC
    epoch -- and runs on through data gaps and lunch breaks; daily bars are stamped at
    that start. Explicit ``session_anchors`` give it. Without them each session start is
    moved back to the latest quarter hour before it when the market does not trade in
    between: a provider's reopening after a short pause (17:05 after a 17:00 close)
    becomes TradingView's 17:00, while an open that is itself a quarter hour (09:15,
    09:30, 18:00) stays. Scored against the same measurement, the rule changes no
    symbol whose session starts already are TradingView's, and it cannot recover an
    anchor that no provider boundary marks (a CFD on an exchange index that
    TradingView opens 20 minutes before the provider): those need the explicit field.

    :param session_anchors: :attr:`SymInfo.session_anchors`
    :param session_starts: :attr:`SymInfo.session_starts`
    :param opening_hours: :attr:`SymInfo.opening_hours`
    :return: ``(opens, grid)``: the session opens, which stamp daily bars, and the
             intraday grid origins (the ``align`` of an anchor that has one), both as
             weekday-sorted :class:`SessionAnchors`; empty without a template. A grid
             that differs from the opens carries them in :attr:`SessionAnchors.opens`.
    """
    if session_anchors:
        opens = SessionAnchors(sorted({SymInfoSession(a.day, a.time) for a in session_anchors}))
        grid = SessionAnchors(sorted({SymInfoSession(a.day, a.time if a.align is None else a.align)
                                      for a in session_anchors}))
        if grid != opens:
            grid.opens = opens
        return opens, grid
    if not session_starts:
        return SessionAnchors(), SessionAnchors()
    if not opening_hours:
        starts = SessionAnchors(sorted(set(session_starts)))
        return starts, starts
    step = _ANCHOR_GRID_MINUTES * 60
    anchors: set[SymInfoSession] = set()
    for day, start in session_starts:
        sec = start.hour * 3600 + start.minute * 60 + start.second
        floor = sec - sec % step
        anchor = start
        if floor < sec:
            candidate = time(floor // 3600, floor % 3600 // 60)
            if not _trades_between(opening_hours, day, candidate, start):
                anchor = candidate
        anchors.add(SymInfoSession(day, anchor))
    result = SessionAnchors(sorted(anchors))
    return result, result
