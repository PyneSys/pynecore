"""
Plugins whose symbols have names, and can be searched.

A plugin mixes :class:`SymbolSearchPlugin` in next to
:class:`~pynecore.core.plugin.ProviderPlugin` or
:class:`~pynecore.core.plugin.events.CorporateEventsPlugin`. The terminal screens of
``pyne data download`` and ``pyne data events`` then show the names beside the symbols, and look
what the user types up at the source too.
"""
from abc import ABCMeta, abstractmethod
from typing import NamedTuple

from . import ConfigT, Plugin, ProviderPlugin

__all__ = ['NamedSymbol', 'SymbolSearchPlugin', 'list_symbols_of']


class NamedSymbol(NamedTuple):
    """
    A symbol and what it stands for.

    :ivar id: The plugin's own symbol (``"AAPL"``)
    :ivar name: The name for the user (``"Apple Inc."``), empty when there is none
    """
    id: str
    name: str = ""


class SymbolSearchPlugin(Plugin[ConfigT], metaclass=ABCMeta):
    """
    Base class of the plugins that can name and search their symbols.

    Example::

        class MyStocks(ProviderPlugin[MyConfig], SymbolSearchPlugin[MyConfig]):
            @classmethod
            def list_symbols(cls, config):
                return [NamedSymbol('AAPL', 'Apple Inc.'), NamedSymbol('MSFT', 'Microsoft')]

            @classmethod
            def search_symbols(cls, text, config):
                return [NamedSymbol(row['symbol'], row['name']) for row in my_search(text)]
    """

    @classmethod
    @abstractmethod
    def list_symbols(cls, config: ConfigT | None) -> list[NamedSymbol]:
        """
        The symbols a user can browse.

        They need not be all the plugin serves: :meth:`search_symbols` finds the others.

        :param config: The plugin's configuration, ``None`` when it has no ``Config``
        :return: The symbols in the order to show them
        :raises ProviderError: If the source cannot be reached
        """

    @classmethod
    def search_symbols(cls, text: str, config: ConfigT | None) -> list[NamedSymbol]:
        """
        Look a symbol or a name up at the source.

        Called in the background while the user types, so it should answer within a second or
        two. A plugin that lists everything it serves need not implement it.

        :param text: What the user typed, at least two characters
        :param config: The plugin's configuration, ``None`` when it has no ``Config``
        :return: The matches, the best one first
        :raises ProviderError: If the source cannot be reached
        """
        return []


def list_symbols_of(plugin: type[Plugin], config: object) -> list[NamedSymbol]:
    """
    The symbols of any plugin, with names when it knows them.

    :param plugin: The plugin
    :param config: The plugin's configuration
    :return: The symbols; empty when the plugin cannot list them, or has a list for each
        broker only
    :raises ProviderError: If the source cannot be reached
    """
    if issubclass(plugin, SymbolSearchPlugin):
        return plugin.list_symbols(config)
    if issubclass(plugin, ProviderPlugin) and not plugin.multi_broker:
        try:
            return [NamedSymbol(symbol)
                    for symbol in plugin(symbol=None, config=config).get_list_of_symbols()]
        except NotImplementedError:
            pass
    return []
