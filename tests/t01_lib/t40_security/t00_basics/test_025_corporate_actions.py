"""Corporate-action requests (``request.earnings`` / ``dividends`` / ``splits``) without stored events.

A stock's events are downloaded into a file of their own; these are the answers without one.
A chart asking for its own symbol answers ``na`` when TradingView carries no corporate
actions for the symbol's type (measured on TradingView: crypto, forex, index, futures, cfd,
bond, economic), ``ignore_invalid_symbol`` answers ``na`` as well, and every other request
fails loudly instead of returning a silent ``na``.
"""
from collections.abc import Callable
from datetime import date
from math import isnan
from pathlib import Path

import pytest

from pynecore.core.corporate_events import CorporateEvents, Dividend, save_events
from pynecore.errorcodes import CallArgumentsError, NotAvailableError
from pynecore.lib import barmerge, dividends, earnings, request, splits, syminfo


@pytest.mark.parametrize(('operation', 'field'), [
    (request.earnings, earnings.actual),
    (request.dividends, dividends.gross),
    (request.splits, splits.denominator),
])
@pytest.mark.parametrize(('chart_type', 'chart_ticker'), [
    pytest.param('crypto', 'BINANCE:BTCUSDT', id='crypto'),
    pytest.param('forex', 'CAPITALCOM:EURUSD', id='forex'),
    pytest.param('index', 'SP:SPX', id='index'),
    pytest.param('futures', 'NSE:NIFTY1!', id='futures'),
    pytest.param('cfd', 'TVC:GOLD', id='cfd'),
    pytest.param('bond', 'TVC:US10Y', id='bond'),
    pytest.param('economic', 'FRED:GDP', id='economic'),
])
def __test_own_symbol_without_corporate_actions_is_empty__(
        monkeypatch: pytest.MonkeyPatch, operation: Callable[..., float], field: str,
        chart_type: str, chart_ticker: str,
):
    """A chart of a type without corporate actions requesting its own symbol gets ``na``."""
    monkeypatch.setattr(syminfo, 'type', chart_type)
    monkeypatch.setattr(syminfo, 'tickerid', chart_ticker)

    assert isnan(operation(syminfo.tickerid, field, barmerge.gaps_on, barmerge.lookahead_on))


@pytest.mark.parametrize(('operation', 'field'), [
    (request.earnings, earnings.actual),
    (request.dividends, dividends.gross),
    (request.splits, splits.denominator),
])
@pytest.mark.parametrize(('chart_type', 'chart_ticker', 'requested_ticker'), [
    pytest.param('stock', 'NASDAQ:AAPL', 'NASDAQ:AAPL', id='stock_own_symbol'),
    pytest.param('fund', 'AMEX:SPY', 'AMEX:SPY', id='fund_own_symbol'),
    pytest.param('forex', 'CAPITALCOM:EURUSD', 'NASDAQ:AAPL', id='forex_requests_a_stock'),
    pytest.param('crypto', 'BINANCE:BTCUSDT', 'NASDAQ:AAPL', id='crypto_requests_a_stock'),
    pytest.param('crypto', 'BINANCE:BTCUSDT', 'OTHER:BTCUSDT', id='crypto_other_exchange'),
    pytest.param('crypto', 'BINANCE:BTCUSDT', 'BINANCE:UNKNOWN', id='crypto_unknown_ticker'),
    pytest.param('crypto', 'BINANCE:BTCUSDT', '', id='crypto_empty_ticker'),
    pytest.param('crypto', 'BINANCE:BTCUSDT', None, id='crypto_none_ticker'),
    pytest.param('crypto', '', '', id='empty_chart_ticker'),
    pytest.param('', 'BINANCE:BTCUSDT', 'BINANCE:BTCUSDT', id='empty_chart_type'),
])
def __test_unsupported_corporate_action_feed_stays_explicit__(
        monkeypatch: pytest.MonkeyPatch, operation: Callable[..., float], field: str,
        chart_type: str, chart_ticker: str, requested_ticker: str | None,
):
    """Every other chart / symbol pairing raises ``NotImplementedError``, never a quiet ``na``.

    That covers a stock or fund chart's own symbol, a crypto or forex chart asking for another
    symbol (another exchange, an unknown ticker, an empty or ``None`` ticker),
    and a chart whose ``syminfo.type`` or ``syminfo.tickerid`` is empty.
    """
    monkeypatch.setattr(syminfo, 'type', chart_type)
    monkeypatch.setattr(syminfo, 'tickerid', chart_ticker)

    with pytest.raises(NotImplementedError):
        operation(requested_ticker, field, barmerge.gaps_on, barmerge.lookahead_on)


@pytest.mark.parametrize(('operation', 'field'), [
    (request.earnings, earnings.actual),
    (request.dividends, dividends.gross),
    (request.splits, splits.denominator),
])
def __test_corporate_actions_preserve_ignore_invalid_symbol__(
        monkeypatch: pytest.MonkeyPatch, operation: Callable[..., float], field: str,
):
    """``ignore_invalid_symbol=True`` turns the missing feed into ``na`` instead of an error."""
    monkeypatch.setattr(syminfo, 'type', 'stock')
    monkeypatch.setattr(syminfo, 'tickerid', 'NASDAQ:AAPL')

    assert isnan(operation('UNKNOWN:UNKNOWN', field, ignore_invalid_symbol=True))


def __test_missing_events_name_the_download_command__():
    """The error of a stock without stored events says how to download them"""
    with pytest.raises(NotAvailableError) as error:
        request.dividends('NASDAQ:AAPL', dividends.gross)
    assert error.value.report() == (
        "R0035: `request.dividends` is not available. No dividends are stored for NASDAQ:AAPL. "
        "A plugin that knows them can download them: "
        "`pyne data events PROVIDER:SYMBOL --ticker NASDAQ:AAPL`.")


@pytest.fixture
def __test_helper_dividend_file__(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stored file with gross dividends only."""
    save_events(tmp_path, CorporateEvents('NASDAQ:AAPL', 'America/New_York', events={
        'dividends': [Dividend(date(2026, 8, 10), 0.27)]}))
    monkeypatch.setattr(request, '_events_dir', tmp_path)
    monkeypatch.setattr(request, '_events', {})


@pytest.mark.usefixtures('__test_helper_dividend_file__')
def __test_what_the_stored_events_lack_stays_explicit__():
    """A kind or a field the stored file does not hold raises, never a quiet ``na``"""
    with pytest.raises(NotAvailableError, match='not available') as error:
        request.dividends('NASDAQ:AAPL', dividends.net)
    assert error.value.hint == 'The stored dividends of NASDAQ:AAPL have no `net` values.'
    with pytest.raises(NotAvailableError) as error:
        request.splits('NASDAQ:AAPL', splits.numerator)
    assert error.value.hint is not None and error.value.hint.startswith('No splits are stored')
    with pytest.raises(CallArgumentsError, match='`field` is actual, not one of gross, net'):
        request.dividends('NASDAQ:AAPL', earnings.actual)
