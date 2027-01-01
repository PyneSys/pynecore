from __future__ import annotations

import os as _os
from datetime import date as _date, datetime as _datetime, time as _dt_time
from math import nan
from pathlib import Path as _Path
from typing import TYPE_CHECKING, Any, TypeVar, overload, overload as _typing_overload

from ..core.corporate_events import (BarSpan as _BarSpan, EVENTS_DIR_ENV as _EVENTS_DIR_ENV,
                                     EventFile as _EventFile, events_path as _events_path)
from ..core.datetime import parse_timezone as _parse_timezone
from ..core.resampler import Resampler as _Resampler
from ..types.footprint import Footprint
from ..errorcodes import (CallArgumentsError as _CallArgumentsError,
                          NotAvailableError as _NotAvailableError,
                          SecurityNotRewrittenError as _SecurityNotRewrittenError)
from ..types.na import NA
from . import barmerge, syminfo

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable
    from ..core.corporate_events import CorporateEvents, EventKind
    from ..core.currency import CurrencyRateProvider

_currency_provider: CurrencyRateProvider | None = None

# Directory of the corporate event files; None falls back to the environment, which is
# how a security process learns the runner's
_events_dir: _Path | None = None
# Event files the run has read, by ticker; None marks a run without a directory of them
_events: dict[str, _EventFile | None] = {}
# The bar the spans below belong to, and the spans by "may show its own day's events"
_span_bar: tuple[int, float] | None = None
_spans: dict[bool, _BarSpan] = {}
# Converted values of the events already shown: (ticker, kind, field, event day, currency)
_event_rates: dict[tuple[str, str, str, _date, str], float] = {}

# Bound on first use, never at module level: importing ``pynecore.lib`` from here
# would load the runtime surface while this module is still being imported.
# Caching leaves that ordering untouched and only stops the lookup from running
# again on every later bar.
_lib: Any = None

T = TypeVar('T')


# IDE-facing stub: the SecurityTransformer rewrites every call, so the parameters only
# carry the Pine signature
# noinspection PyUnusedParameter
def security(symbol, timeframe, expression: T, *args, **kwargs) -> T:
    """
    Request data from another symbol/timeframe.

    Pine v6 positional signature:
    ``security(symbol, timeframe, expression, gaps, lookahead,
    ignore_invalid_symbol, currency, ...)``.

    Supported ``lookahead`` modes:

    - ``barmerge.lookahead_off`` (default): closed-only — the security
      context shows the most recently CLOSED security bar in both
      historical and live mode. Repaint-free.
    - ``barmerge.lookahead_last_closed``: PyneSys-native synonym for
      "last closed" in any mode. Functionally identical to
      ``lookahead_off`` in PyneCore; prefer it when "last closed" is the
      explicit intent (no reliance on the TV ``close[1]`` idiom).
    - ``barmerge.lookahead_on``: same-symbol HTF — the security context
      steps into the containing HTF bar, which runs with
      ``barstate.isconfirmed=False`` over OHLCV aggregated from the chart
      timeframe. Historical and live mode behave identically. The
      daily-pivot idiom ``security(sym, "D", close[1], lookahead=lookahead_on)`` reads
      the just-closed prior period, matching TradingView.

      A bare ``close`` reads the containing period AS BUILT SO FAR, which
      **differs from TradingView deliberately**: TV returns the period's
      final close on every chart bar of the period, i.e. future data
      everywhere but the period's last bar, and PyneCore does not reproduce
      lookahead. Cross-symbol HTF: the developing bar cannot be aggregated
      (wrong instrument), so a chart bar inside an open HTF period reads as
      ``na``; ``close[1]`` at the period boundary still delivers the
      just-closed cross-symbol HTF close, so the idiom continues to work.

    ``calc_bars_count`` (eighth positional): a call evaluated on every bar (not
    behind an ``if``, a ternary or a function called from one) that resolves to
    the chart's own symbol and timeframe limits the WHOLE script to the last
    ``calc_bars_count`` chart bars, like the declaration's ``calc_bars_count``;
    several limits combine by their maximum. Any other call asks for the last
    ``calc_bars_count`` bars of its own feed (symbol, chart type and
    timeframe), a call without one for the script's window (all of history when
    nothing limits the script), and every call reading the same feed sees the
    widest of these requests.

    This function exists for IDE support only. In compiled scripts, the
    SecurityTransformer rewrites all calls into the signal/write/read
    protocol at AST level — this function is never called at runtime.
    """
    raise _SecurityNotRewrittenError(function='request.security')


@overload
def security_lower_tf(
        symbol, timeframe, expression: tuple,
        ignore_invalid_symbol=False, currency=None,
        ignore_invalid_timeframe=False, calc_bars_count=None,
) -> tuple[list, ...]: ...


# PyCharm reads the TypeVar parameter as matched by overload 1's ``tuple``, yet every
# non-tuple expression resolves here
# noinspection PyOverloads
@overload
def security_lower_tf(
        symbol, timeframe, expression: T,
        ignore_invalid_symbol=False, currency=None,
        ignore_invalid_timeframe=False, calc_bars_count=None,
) -> list[T]: ...


# IDE-facing stub: the SecurityTransformer rewrites every call, so the parameters only
# carry the Pine signature
# noinspection PyUnusedParameter
def security_lower_tf(
        symbol, timeframe, expression,
        ignore_invalid_symbol=False, currency=None,
        ignore_invalid_timeframe=False, calc_bars_count=None,
) -> Any:
    """
    Request intrabar data from a lower timeframe.

    Returns an array of values, one per intrabar within each chart bar; a tuple
    expression yields a tuple of such arrays, one per tuple element.
    This function exists for IDE support only. In compiled scripts, the
    SecurityTransformer rewrites all calls into the LTF signal/write/read
    protocol at AST level — this function is never called at runtime.

    :param symbol: Symbol to request data from
    :param timeframe: Lower timeframe string (must be <= chart timeframe)
    :param expression: Expression to evaluate in the lower timeframe context
    :param ignore_invalid_symbol: If True, return empty array for invalid symbols
    :param currency: Currency for conversion (not yet supported)
    :param ignore_invalid_timeframe: If True, a timeframe higher than the chart's
        answers ``na`` instead of stopping the script
    :param calc_bars_count: Number of bars to calculate (not yet supported)
    :return: array of expression values per intrabar
    """
    raise _SecurityNotRewrittenError(function='request.security_lower_tf')


# A pair without rate data answers na whatever ``ignore_invalid_currency`` says: PyneCore
# cannot tell an invalid pair from one whose rate data was simply not provided
# noinspection PyUnusedParameter
def currency_rate(from_currency: str, to_currency: str,
                  ignore_invalid_currency: bool = False) -> float:
    """
    Get the currency conversion rate between two currencies.

    Returns the exchange rate to convert from ``from_currency`` to ``to_currency``
    at the current bar's timestamp. The rate is looked up from OHLCV data files
    whose TOML metadata matches the requested currency pair.

    An empty currency code means "no conversion" and the identity rate needs no
    data at all, so both cases answer 1.0 before any provider is consulted.

    :param from_currency: Source currency code (e.g. ``"EUR"``, ``currency.EUR``)
    :param to_currency: Target currency code (e.g. ``"USD"``, ``currency.USD``)
    :param ignore_invalid_currency: Return ``na`` instead of failing when no rate can be
                                    calculated for the pair
    :return: Exchange rate as float, or ``na`` if no data is available
    """
    # Measured on TradingView (CAPITALCOM:EURUSD 60): ("USD", ""), ("", "USD"),
    # ("", "") and ("USD", "USD") all plot 1.0, while ("EUR", "USD") plots the
    # real rate. Pine's own "Default currency" inputs pass "" for exactly this.
    _from, _to = str(from_currency), str(to_currency)
    if not _from or not _to or _from == _to:
        return 1.0
    if _currency_provider is None:
        return nan
    global _lib
    if (lib := _lib) is None:
        from .. import lib
        _lib = lib
    # noinspection PyProtectedMember
    timestamp = int(lib._datetime.timestamp())
    return _currency_provider.get_rate(_from, _to, timestamp)


# Symbol types TradingView carries no earnings, dividends or splits for. Measured on the
# chart's own ticker, every bar of 30-minute charts (2026-12-20): na from all three requests on
# crypto (BINANCE:BTCUSDT), forex (CAPITALCOM:EURUSD), index (SP:SPX, CAPITALCOM:US500,
# OANDA:SPX500USD), futures (NSE:NIFTY1!), cfd (TVC:GOLD, CAPITALCOM:GOLD), bond (TVC:US10Y) and
# economic (FRED:GDP, daily). A stock or fund chart has real data (NASDAQ:AAPL, AMEX:SPY), and a
# share CFD is typed ``stock`` (CAPITALCOM:AAPL), so those types stay explicit failures.
_NO_CORPORATE_DATA_TYPES = frozenset((
    'crypto', 'forex', 'index', 'futures', 'cfd', 'bond', 'economic',
))


def _own_symbol_has_no_corporate_data(ticker) -> bool:
    """
    Whether a corporate-action request asks for the chart's own symbol, whose type carries none.

    :param ticker: The ticker the script requested
    :return: True when the answer is ``na`` on every bar without any data feed
    """
    return bool(
        syminfo.type in _NO_CORPORATE_DATA_TYPES
        and syminfo.tickerid and ticker == syminfo.tickerid
    )


def _use_events_of(events_dir: _Path | None) -> None:
    """
    Start reading the corporate events from a directory, with nothing read yet.

    :param events_dir: Directory of the event files, None for the environment's
    """
    global _events_dir, _span_bar
    _events_dir = events_dir
    _span_bar = None
    _events.clear()
    _spans.clear()
    _event_rates.clear()


# noinspection PyProtectedMember
def _event_file(lib: Any, ticker: str) -> _EventFile | None:
    """
    The event file of a ticker.

    History reads it once, so every bar sees the same state of it. A realtime bar looks for a
    newer one.

    :param lib: The library module
    :param ticker: The ticker the script requested
    :return: The file, or None when the run has no directory of event files
    """
    if ticker not in _events:
        folder = _events_dir or _os.environ.get(_EVENTS_DIR_ENV)
        _events[ticker] = _EventFile(_events_path(_Path(folder), ticker), ticker) \
            if folder else None
    file = _events[ticker]
    if file is not None and lib.barstate.isrealtime:
        file.refresh((lib._time, lib.bar_index))
    return file


# noinspection PyProtectedMember
def _event_bar_span(lib: Any, own_day: bool) -> _BarSpan:
    """
    The current bar as the event lookup needs it, built once per bar.

    :param lib: The library module
    :param own_day: Whether the bar may show the events of the day it opens in
    :return: The bar's span
    """
    global _span_bar
    bar = (lib._time, lib.bar_index)
    if _span_bar != bar:
        _span_bar = bar
        _spans.clear()
    span = _spans.get(own_day)
    if span is None:
        prev_open = lib._chart_bar_open(1)
        span = _spans[own_day] = _BarSpan(
            float(lib.time_close()),
            None if prev_open is None else float(lib.time_close('', bars_back=1)),
            None if own_day else lib._trading_day_at(lib._time),
            None if own_day or prev_open is None else lib._trading_day_at(prev_open),
        )
    return span


# noinspection PyProtectedMember
def _event_period(lib: Any, modifier: str, multiplier: int) -> Callable[[_date], Hashable] | None:
    """
    How to tell which days fall into one bar of the chart.

    :param lib: The library module
    :param modifier: Modifier of the chart's timeframe
    :param multiplier: Multiplier of the chart's timeframe
    :return: Function naming the bar of a day, None when no bar is longer than a day
    """
    if modifier not in ('D', 'W', 'M') or (modifier == 'D' and multiplier == 1):
        return None
    resampler = _Resampler.get_resampler(lib.timeframe._current_period())
    args = lib._session_grid_args(False)
    tz = _parse_timezone(None)

    def period_of(day: _date) -> int:
        noon = _datetime.combine(day, _dt_time(12), tz)
        return resampler.get_bar_time(int(noon.timestamp()) * 1000, *args)

    return period_of


def _event_rate(events: CorporateEvents, kind: EventKind, field: str, day: _date,
                currency: str) -> float:
    """
    Conversion rate of an event's value, the one of the event's own day.

    Kept for the run: a value that stays on the chart does not follow later rates.

    :param events: The events the value is from
    :param kind: The kind of event
    :param field: The field's name
    :param day: Day of the event
    :param currency: The currency the script asked for
    :return: The rate, or na when no data is available for the pair
    """
    if not events.currency or events.currency == currency:
        return 1.0
    if _currency_provider is None:
        return nan
    key = (events.ticker, kind, field, day, currency)
    rate = _event_rates.get(key)
    if rate is None:
        opened = _datetime.combine(day, events.open or _dt_time(), _parse_timezone(events.timezone))
        rate = _currency_provider.get_rate(events.currency, currency, int(opened.timestamp()))
        _event_rates[key] = rate
    return rate


# noinspection PyProtectedMember
def _corporate_action(kind: EventKind, fields: tuple[str, ...], ticker: Any, field: Any, gaps: Any,
                      lookahead: Any, ignore_invalid_symbol: Any, currency: Any = None) -> float:
    """
    Answer one of the three corporate event requests.

    :param kind: The kind of event, which is also the function's name
    :param fields: The fields the function has
    :param ticker: Symbol ticker
    :param field: The requested field
    :param gaps: Gap handling mode
    :param lookahead: Lookahead mode
    :param ignore_invalid_symbol: Whether missing data answers na
    :param currency: Currency the value is converted to
    :return: The value or na
    :raises NotAvailableError: When the events have not been downloaded
    """
    if ticker and ticker == syminfo.ticker:
        # The chart's own symbol without its exchange
        ticker = syminfo.tickerid
    if _own_symbol_has_no_corporate_data(ticker):
        return nan
    global _lib
    if _lib is None:
        from .. import lib as loaded
        _lib = loaded
    lib = _lib
    function = f'request.{kind}'
    file = _event_file(lib, str(ticker)) if isinstance(ticker, str) and ticker else None
    events: CorporateEvents | None = None if file is None else file.events
    if events is not None and field not in fields:
        raise _CallArgumentsError(function=function, why=f"`field` is {field}, not one of "
                                                         f"{', '.join(fields)}")
    if file is None or events is None or not events.has_field(kind, field):
        if ignore_invalid_symbol:
            return nan
        error = _NotAvailableError(function=function)
        if events is not None and kind in events.events:
            origin = events.sources.get(kind)
            error.hint = (f"The stored {kind} of {ticker}"
                          f"{f' (source: {origin.provider})' if origin else ''} "
                          f"have no `{field}` values.")
        elif isinstance(ticker, str) and ticker:
            error.hint = (f"No {kind} are stored for {ticker}. A plugin that knows them can download "
                          f"them: `pyne data events PROVIDER:SYMBOL --ticker {ticker}`.")
        raise error

    modifier, multiplier = lib.timeframe._process_tf(lib.timeframe._current_period())
    # MEASURED (TradingView, NASDAQ:AAPL, NYSE:JPM, 60 minutes, 2026-12-31): an intraday bar
    # shows the same with either lookahead. On a daily or longer chart lookahead_on shows an
    # event on the bar of its day. TradingView does that with a report published after the
    # bar's close too, which the bar could not have known: PyneCore never reproduces
    # lookahead, the report shows on the next bar.
    own_day = modifier not in ('D', 'W', 'M') or lookahead == barmerge.lookahead_on
    found = file.lookup(kind, field, _event_bar_span(lib, own_day),
                        gaps=gaps == barmerge.gaps_on,
                        period_of=_event_period(lib, modifier, multiplier))
    if found is None:
        return nan
    value, day = found
    if isinstance(currency, str) and currency and currency != 'NONE':
        value *= _event_rate(events, kind, field, day, str(currency))
    return value


def dividends(
        ticker=None, field=None, gaps=None, lookahead=None,
        ignore_invalid_symbol=False, currency=None,
) -> float:
    """
    Request dividend data for a symbol.

    The value is the amount paid on one share at the time. It shows on the first bar that
    closes after the ex-date began, a daily or longer bar later with ``lookahead_off``.

    :param ticker: Symbol ticker
    :param field: Dividend field (dividends.gross, dividends.net)
    :param gaps: Gap handling mode (barmerge.gaps_on/off)
    :param lookahead: Lookahead mode (barmerge.lookahead_on/off)
    :param ignore_invalid_symbol: If True, return na instead of raising when there is no data
    :param currency: Currency the returned values are converted to
    :return: Dividend value or na
    :raises NotAvailableError: When the symbol's dividends have not been downloaded
    """
    return _corporate_action('dividends', ('gross', 'net'), ticker, field, gaps, lookahead,
                             ignore_invalid_symbol, currency)


def splits(
        ticker=None, field=None, gaps=None, lookahead=None,
        ignore_invalid_symbol=False,
) -> float:
    """
    Request stock split data for a symbol.

    A split shows on the first bar that closes after its day began, a daily or longer bar
    later with ``lookahead_off``.

    :param ticker: Symbol ticker
    :param field: Split field (splits.numerator, splits.denominator)
    :param gaps: Gap handling mode (barmerge.gaps_on/off)
    :param lookahead: Lookahead mode (barmerge.lookahead_on/off)
    :param ignore_invalid_symbol: If True, return na instead of raising when there is no data
    :return: Split value or na
    :raises NotAvailableError: When the symbol's splits have not been downloaded
    """
    return _corporate_action('splits', ('numerator', 'denominator'), ticker, field, gaps, lookahead,
                             ignore_invalid_symbol)


def earnings(
        ticker=None, field=None, gaps=None, lookahead=None,
        ignore_invalid_symbol=False, currency=None,
) -> float:
    """
    Request earnings data for a symbol.

    A report shows on the first bar that closes after it was published, a daily or longer
    bar later with ``lookahead_off``. With ``lookahead_on`` TradingView shows a report
    published after the close already on that day's daily bar; here it shows on the next one.

    :param ticker: Symbol ticker
    :param field: Earnings field (earnings.actual, earnings.estimate, earnings.standardized)
    :param gaps: Gap handling mode (barmerge.gaps_on/off)
    :param lookahead: Lookahead mode (barmerge.lookahead_on/off)
    :param ignore_invalid_symbol: If True, return na instead of raising when there is no data
    :param currency: Currency the returned values are converted to
    :return: Earnings value or na
    :raises NotAvailableError: When the symbol's earnings have not been downloaded
    """
    return _corporate_action('earnings', ('actual', 'estimate', 'standardized'), ticker, field, gaps,
                             lookahead, ignore_invalid_symbol, currency)


# Pine signature parity: the data source is not implemented, so most parameters go unread
# noinspection PyUnusedParameter
def financial(
        symbol=None, financial_id=None, period=None, gaps=None,
        ignore_invalid_symbol=False, currency=None,
) -> float:
    """
    Request financial data from FactSet.

    :param symbol: Symbol ticker
    :param financial_id: Financial metric id (e.g. "MARKET_CAP_BASIC")
    :param period: Reporting period ("FQ", "FH", "FY", "TTM", "D")
    :param gaps: Gap handling mode (barmerge.gaps_on/off)
    :param ignore_invalid_symbol: If True, return na instead of raising
    :param currency: Currency for conversion
    :return: Financial value or na
    :raises NotAvailableError: When ignore_invalid_symbol is False
    """
    if ignore_invalid_symbol:
        return nan
    raise _NotAvailableError(function='request.financial')


# Pine signature parity: the data source is not implemented, so most parameters go unread
# noinspection PyUnusedParameter
def economic(
        country_code=None, field=None, gaps=None, ignore_invalid_symbol=False,
) -> float:
    """
    Request economic data of a country or region.

    :param country_code: Code of the country or region (e.g. "US")
    :param field: Code of the economic metric (e.g. "GDP")
    :param gaps: Gap handling mode (barmerge.gaps_on/off)
    :param ignore_invalid_symbol: If True, return na instead of raising
    :return: Economic value or na
    :raises NotAvailableError: When ignore_invalid_symbol is False
    """
    if ignore_invalid_symbol:
        return nan
    raise _NotAvailableError(function='request.economic')


def quandl(*_, **__) -> float:
    """
    Request data from Quandl/Nasdaq.

    :raises NotAvailableError: Not yet implemented in PyneCore
    """
    raise _NotAvailableError(function='request.quandl')


# The static face of seed: the result is the expression's own type. Spelled through the
# typing alias on purpose: a decorator named ``overload`` would make the lib type registry
# read these as a runtime overload group
@_typing_overload
def seed(source: str, symbol: str, expression: T,
         ignore_invalid_symbol: bool = False, calc_bars_count: int | None = None) -> T: ...


@_typing_overload
def seed(source: str | None = None, symbol: str | None = None, expression: None = None,
         ignore_invalid_symbol: bool = False, calc_bars_count: int | None = None) -> Any: ...


# Seed data is unavailable: only ``expression`` shapes the na result, the other parameters
# are Pine signature parity
# noinspection PyUnusedParameter
def seed(source=None, symbol=None, expression=None,
         ignore_invalid_symbol=False, calc_bars_count=None) -> Any:
    """
    Request data from user-maintained GitHub repositories.

    Seed data lives in TradingView-hosted community repositories that PyneCore
    has no access to — like :func:`footprint`, the data is fundamentally
    unavailable, so the call returns ``na`` instead of aborting the script;
    well-written scripts guard their seed series with ``na()`` checks.

    :param source: Seed repository name (e.g. "seed_crypto_santiment")
    :param symbol: Data series name within the repository
    :param expression: Expression to evaluate in the seed context
    :param ignore_invalid_symbol: If True, return na for invalid symbols
    :param calc_bars_count: Number of bars to calculate (unused)
    :return: na, or a tuple of na when ``expression`` is a tuple
    """
    # A tuple expression yields a tuple in Pine, so the na fallback has to keep the
    # arity -- otherwise the compiled ``a, b = request.seed(...)`` destructuring dies
    # with "na is not iterable" instead of handing the script two na values.
    # Only a tuple, never a list: PyneComp compiles a Pine tuple expression to a tuple
    # literal, while a Pine array arrives as a plain list. Measured on TradingView
    # (BINANCE:BTCUSDT 1D): an array expression is legal and returns a single na array
    # id -- array.size() on it halts with RE10052 -- so it must stay one na here too.
    if isinstance(expression, tuple):
        return tuple(NA(None) for _ in expression)
    return NA(None)


# Order-flow data is unavailable: the parameters are Pine signature parity only
# noinspection PyUnusedParameter
def footprint(ticks_per_row: int, va_percent: float = 70,
              imbalance_percent: float = 300) -> Footprint | NA[Footprint]:
    """
    Request volume footprint data for the current bar.

    Footprint order flow (per-tick buy/sell aggressor split, POC, VAH, VAL) is
    sourced by TradingView from tick-level bid/ask data that PyneCore does not
    have — only OHLCV bars are available. Rather than aborting the whole script,
    the footprint is reported as ``na`` so that scripts guarding their footprint
    reads with ``na()`` (the required Pine pattern, since TV itself returns na
    when footprint data is unavailable) fall back to their price-action paths.

    :param ticks_per_row: Number of ticks per footprint row
    :param va_percent: Value Area percentage
    :param imbalance_percent: Buy/sell imbalance threshold percentage
    :return: ``na`` footprint (order-flow data unavailable in PyneCore)
    """
    return NA(Footprint)


def _reset_request_state() -> None:
    """Reset request module state between script runs."""
    global _currency_provider
    _currency_provider = None
    _use_events_of(None)
