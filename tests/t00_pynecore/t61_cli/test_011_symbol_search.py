"""
Searching for a symbol in the terminal screens
"""
import pytest

from pynecore.cli.utils.keyreader import Key
from pynecore.cli.utils.symbol_browser import SymbolBrowser
from pynecore.cli.utils.symbol_search import SEARCH_DEBOUNCE_S, SymbolSearch, ranked
from pynecore.core.plugin import ProviderError, ProviderPlugin
from pynecore.core.plugin.symbols import NamedSymbol, list_symbols_of

from ._inline_executor import InlineExecutor

__test_helper_stocks = [
    NamedSymbol('BAC', 'Bank of America Corporation'), NamedSymbol('F', 'Ford Motor Company'),
    NamedSymbol('FORD', 'Forward Industries'), NamedSymbol('FORDX', 'Some Fund'),
    NamedSymbol('OXF', 'Oxford Industries'), NamedSymbol('XFRD', 'New Ford Fund'),
]


@pytest.fixture
def __test_helper_inline__(monkeypatch):
    """Background work that is done at once."""
    monkeypatch.setattr('pynecore.cli.utils.symbol_search.ThreadPoolExecutor', InlineExecutor)
    monkeypatch.setattr('pynecore.cli.utils.symbol_browser.ThreadPoolExecutor', InlineExecutor)


@pytest.mark.parametrize(('text', 'ids'), [
    pytest.param(' ford', ['FORD', 'FORDX', 'F', 'XFRD', 'OXF'], id='likeliest_first'),
    pytest.param('america bank', ['BAC'], id='words_in_any_order'),
    pytest.param('bank ford', [], id='every_word_is_needed'),
    pytest.param(' ', ['BAC', 'F', 'FORD', 'FORDX', 'OXF', 'XFRD'], id='no_text'),
])
def __test_matches_are_ranked__(text, ids):
    """The symbol itself comes first, then beginnings of symbols, names and words, then the rest"""
    assert [symbol.id for symbol in ranked(__test_helper_stocks, text)] == ids


def __test_the_plugin_is_asked_when_the_typing_stops__(__test_helper_inline__):
    """One request is sent for a settled text, and none for one letter or a text asked before"""
    asked = []

    def find(text):
        """Answer with one stock."""
        asked.append(text)
        return [NamedSymbol(text.upper())]

    search = SymbolSearch(find)
    assert not search.update('s', 0) and not search.update('s', 9)
    assert not search.update('so', 10)
    assert not search.update('sony', 10.1)
    assert not search.update('sony', 10.1 + SEARCH_DEBOUNCE_S * 0.9)
    assert (asked, search.state) == ([], 'searching...')
    assert not search.update('Sony ', 11)
    assert search.update('sony', 11.1)
    assert (asked, search.found('SONY'), search.state) == (['sony'], [NamedSymbol('SONY')], '')
    search.update('', 12)
    search.update('sony', 13)
    assert not search.update('sony', 20)
    assert asked == ['sony']


def __test_a_failed_search_is_told_and_asked_again_when_retyped__(__test_helper_inline__):
    """An error is shown for its text, without repeating the request until the text changes"""
    asked = []

    def find(text):
        """Fail."""
        asked.append(text)
        raise ProviderError('too many requests')

    search = SymbolSearch(find)
    for now in range(5):
        search.update('sony', now)
    assert (asked, search.state) == (['sony'], 'search failed: too many requests')
    search.update('son', 5)
    assert search.state == 'searching...'
    for now in range(6, 9):
        search.update('sony', now)
    assert asked == ['sony', 'sony']


class __test_helper_provider__(ProviderPlugin[None]):
    """A provider with a plain list of symbols."""

    @classmethod
    def to_tradingview_timeframe(cls, timeframe):
        """Same."""
        return timeframe

    @classmethod
    def to_exchange_timeframe(cls, timeframe):
        """Same."""
        return timeframe

    def get_list_of_symbols(self, *args, **kwargs):
        """Two symbols."""
        return ['ETHBTC', 'BTCUSD']

    def update_symbol_info(self):
        """Unused."""
        raise NotImplementedError

    def download_ohlcv(self, time_from, time_to, on_progress=None, limit=None, with_extra=False):
        """Unused."""
        raise NotImplementedError


class __test_helper_brokers__(__test_helper_provider__):
    """The same with a list for each broker."""
    multi_broker = True


def __test_symbols_without_names_are_listed_too__():
    """A plugin that names no symbols still gives its list, one with brokers has none to give"""
    assert list_symbols_of(__test_helper_provider__, None) == [NamedSymbol('ETHBTC'), NamedSymbol('BTCUSD')]
    assert list_symbols_of(__test_helper_brokers__, None) == []


def __test_helper_browser(tmp_path, symbols, search=None) -> SymbolBrowser:
    """
    :param tmp_path: Directory of the data files
    :param symbols: The listed symbols
    :param search: The provider's search
    :return: The browser
    """
    return SymbolBrowser(__test_helper_provider__(symbol=None), symbols, ohlcv_dir=tmp_path, search=search)


def __test_helper_press(browser, *keys) -> list[str]:
    """
    :param browser: The browser
    :param keys: Special keys, and texts that are typed letter by letter
    :return: The listed rows afterwards
    """
    for key in keys:
        for stroke in (key if isinstance(key, str) else [key]):
            browser._handle_key(stroke)
    return browser.filtered


def __test_browser_finds_names_and_keeps_plain_lists_in_order__(__test_helper_inline__, tmp_path):
    """Named symbols are found by name, a list without names is filtered in its own order"""
    assert __test_helper_press(__test_helper_browser(tmp_path, __test_helper_stocks), '/bank') == ['BAC']
    plain = [NamedSymbol('ETHBTC'), NamedSymbol('BTCUSD'), NamedSymbol('SOLUSD')]
    assert __test_helper_press(__test_helper_browser(tmp_path, plain), '/btc') == ['ETHBTC', 'BTCUSD']


def __test_browser_adds_what_the_provider_finds__(__test_helper_inline__, tmp_path):
    """Found symbols join the list with their names, but never while the wizard is open"""
    browser = __test_helper_browser(tmp_path, [NamedSymbol('SONY', 'Sony Group')], lambda text: [
        NamedSymbol('SONY', 'Sony Group (NYSE)'), NamedSymbol('SONYX'), NamedSymbol('6758.T', 'Sony Group (Tokyo)')])
    assert __test_helper_press(browser, '/sony') == ['SONY']
    browser._maybe_collect_search(0)
    browser._maybe_collect_search(1)
    __test_helper_press(browser, Key.ENTER)
    browser._maybe_collect_search(2)
    assert (browser.mode, browser.filtered) == ('wizard', ['SONY'])
    __test_helper_press(browser, Key.ESC)
    browser._maybe_collect_search(3)
    assert browser.filtered == ['SONY', 'SONYX', '6758.T']
    assert browser.names == {'SONY': 'Sony Group', '6758.T': 'Sony Group (Tokyo)'}
