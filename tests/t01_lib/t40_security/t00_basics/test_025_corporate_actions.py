"""Corporate-action requests (``request.earnings`` / ``dividends`` / ``splits``) without a feed.

PyneCore has no corporate-action data source. A crypto chart asking for its own
symbol answers ``na`` (crypto has no corporate actions), ``ignore_invalid_symbol``
answers ``na`` as well, and every other request fails loudly instead of returning
a silent ``na``.
"""
from collections.abc import Callable
from math import isnan

import pytest

from pynecore.lib import barmerge, dividends, earnings, request, splits, syminfo


@pytest.mark.parametrize(('operation', 'field'), [
    (request.earnings, earnings.actual),
    (request.dividends, dividends.gross),
    (request.splits, splits.denominator),
])
def __test_crypto_chart_corporate_actions_are_empty__(
        monkeypatch: pytest.MonkeyPatch, operation: Callable[..., float], field: str,
):
    """A crypto chart requesting its own symbol's corporate actions gets ``na``."""
    monkeypatch.setattr(syminfo, 'type', 'crypto')
    monkeypatch.setattr(syminfo, 'tickerid', 'BINANCE:BTCUSDT')

    assert isnan(operation(syminfo.tickerid, field, barmerge.gaps_on, barmerge.lookahead_on))


@pytest.mark.parametrize(('operation', 'field'), [
    (request.earnings, earnings.actual),
    (request.dividends, dividends.gross),
    (request.splits, splits.denominator),
])
@pytest.mark.parametrize(('chart_type', 'chart_ticker', 'requested_ticker'), [
    pytest.param('stock', 'NASDAQ:AAPL', 'NASDAQ:AAPL', id='stock_own_symbol'),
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

    That covers a stock chart's own symbol, a crypto chart asking for another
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
