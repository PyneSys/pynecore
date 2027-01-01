"""
Plugins that know the corporate events of stocks.

A plugin mixes :class:`CorporateEventsPlugin` in, next to
:class:`~pynecore.core.plugin.ProviderPlugin` when it serves bars too, or alone when the
events are all it has. ``pyne data events`` calls it and stores the answer where
``request.dividends()``, ``request.splits()`` and ``request.earnings()`` read it
(:mod:`~pynecore.core.corporate_events`).
"""
from abc import ABCMeta, abstractmethod
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from ..corporate_events import CorporateEvents, EventKind, EventSource, save_events
from . import ConfigT, Plugin, ProviderError, load_plugin

__all__ = ['CorporateEventsPlugin', 'StoredEvents', 'load_events_plugin', 'store_events']


class CorporateEventsPlugin(Plugin[ConfigT], metaclass=ABCMeta):
    """
    Base class of the plugins that know dividends, splits or earnings reports.

    Example::

        class MyEvents(CorporateEventsPlugin[MyConfig]):
            Config = MyConfig
            event_kinds = ('dividends', 'splits')

            @classmethod
            def fetch_corporate_events(cls, symbol, config):
                return CorporateEvents('NASDAQ:AAPL', 'America/New_York', currency='USD', events={
                    'dividends': [Dividend(date(2026, 8, 10), gross=0.27)],
                    'splits': [],
                })
    """

    event_kinds: tuple[EventKind, ...] = ()
    """The kinds of event the plugin knows. :meth:`fetch_corporate_events` answers with all
    of them, an empty list for a company that has none."""

    @classmethod
    @abstractmethod
    def fetch_corporate_events(cls, symbol: str, config: ConfigT | None) -> CorporateEvents:
        """
        Download every corporate event of a stock.

        A dividend is the amount that was paid at the time: a source that adjusts old
        dividends for later splits has to be undone. A spin-off is not a split.
        :attr:`~CorporateEvents.sources` stays empty, the caller fills it.

        :param symbol: The plugin's own symbol (``"AAPL"``)
        :param config: The plugin's configuration, ``None`` when it has no ``Config``
        :return: The events under the TradingView ticker of the stock (``"NASDAQ:AAPL"``)
        :raises ProviderError: If the source has no such stock or cannot be reached
        """


class StoredEvents(NamedTuple):
    """
    What :func:`store_events` did.

    :ivar events: The downloaded events
    :ivar paths: The written file of each ticker
    """
    events: CorporateEvents
    paths: dict[str, Path]


def load_events_plugin(name: str) -> type[CorporateEventsPlugin]:
    """
    Load a plugin that knows corporate events.

    :param name: The plugin's name
    :return: The plugin class
    :raises ImportError: If there is no such plugin
    :raises ValueError: If the plugin knows no corporate events
    """
    plugin = load_plugin(name)
    if not issubclass(plugin, CorporateEventsPlugin):
        raise ValueError(f"Plugin '{name}' has no dividends, splits or earnings.")
    return plugin


def store_events(name: str, symbol: str, config: object, events_dir: Path,
                 tickers: Iterable[str] = ()) -> StoredEvents:
    """
    Download the corporate events of a stock and store them.

    :param name: The plugin's name
    :param symbol: The plugin's own symbol
    :param config: The plugin's configuration
    :param events_dir: Directory of the event files
    :param tickers: The tickers scripts ask for the stock by; the plugin's own answer when
        empty
    :return: The events and the written files
    :raises ImportError: If there is no such plugin
    :raises ProviderError: If the download fails or its answer is incomplete
    :raises ValueError: If the plugin knows no corporate events, or the answer contradicts
        the stored file
    """
    plugin = load_events_plugin(name)
    events = plugin.fetch_corporate_events(symbol, config)
    missing = [kind for kind in plugin.event_kinds if kind not in events.events]
    if missing:
        raise ProviderError(f"Plugin '{name}' gave no {' and no '.join(missing)} for {symbol}.")
    updated = datetime.now(UTC)
    sources = {kind: EventSource(name, symbol, updated) for kind in events.events}
    paths = {}
    for ticker in tuple(tickers) or (events.ticker,):
        paths[ticker] = save_events(events_dir, CorporateEvents(
            ticker, events.timezone, currency=events.currency, session_open=events.open,
            events=events.events, sources=sources))
    return StoredEvents(events, paths)
