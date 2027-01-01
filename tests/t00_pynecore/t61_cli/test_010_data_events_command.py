"""
The ``pyne data events`` command
"""
import sys
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pynecore.cli import app
from pynecore.cli.app import app_state
from pynecore.cli.commands import data
from pynecore.cli.utils.keyreader import Key
from pynecore.cli.utils.stock_picker import StockPicker
from pynecore.core.corporate_events import CorporateEvents, Dividend, load_events
from pynecore.core.plugin import Plugin, PluginNotFoundError, ProviderError
from pynecore.core.plugin.events import CorporateEventsPlugin
from pynecore.core.plugin.symbols import NamedSymbol, SymbolSearchPlugin

from ._inline_executor import InlineExecutor


class __test_helper_plugin__(CorporateEventsPlugin[None]):
    """A source that knows the dividends of one company."""
    plugin_name = 'Stocks Inc.'
    event_kinds = ('dividends', 'splits')

    @classmethod
    def fetch_corporate_events(cls, symbol, config):
        if symbol == 'HALF':
            return CorporateEvents('NYSE:HALF', 'America/New_York', events={'splits': []})
        if symbol != 'AAPL':
            raise ProviderError(f"No such stock: {symbol}")
        return CorporateEvents('NASDAQ:AAPL', 'America/New_York', currency='USD', events={
            'dividends': [Dividend(date(2026, 5, 11), 0.27), Dividend(date(2026, 8, 10), 0.27)],
            'splits': []})


@pytest.fixture
def __test_helper_workdir__(tmp_path, monkeypatch) -> Path:
    """An empty workdir and two installed plugins, only one of them with events."""
    monkeypatch.setattr(app_state, 'workdir', app_state.workdir)
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    monkeypatch.delenv('PYNE_DATA_DIR', raising=False)
    workdir = tmp_path / 'workdir'
    (workdir / 'config').mkdir(parents=True)
    (workdir / '.pyne').write_text('workdir_version = "1.0"\n', encoding='utf-8')

    plugins = {'stocks': __test_helper_plugin__, 'candles': Plugin}

    def load(name):
        if name not in plugins:
            raise PluginNotFoundError(f"Plugin '{name}' is not installed.\nAvailable plugins: ...")
        return plugins[name]

    monkeypatch.setattr('pynecore.core.plugin.events.load_plugin', load)
    monkeypatch.setattr('pynecore.cli.commands.data.discover_plugins', lambda: plugins)
    return workdir


def __test_helper_invoke(workdir, *args):
    """Run the command.

    :param workdir: The working directory
    :param args: The command's arguments
    :return: The result
    """
    return CliRunner().invoke(app, ['--workdir', str(workdir), 'data', 'events', *args])


def __test_events_are_stored_under_the_plugins_ticker__(__test_helper_workdir__):
    """The file is named by the ticker the plugin answers with, and records its source"""
    result = __test_helper_invoke(__test_helper_workdir__, 'stocks:AAPL')
    assert result.exit_code == 0, result.output
    assert '2026-05-11 .. 2026-08-10' in result.output
    path = __test_helper_workdir__ / 'data' / 'events' / 'NASDAQ_AAPL.toml'
    events = load_events(path, 'NASDAQ:AAPL')
    assert events is not None
    assert [getattr(e, 'gross') for e in events.events['dividends']] == [0.27, 0.27]
    assert events.events['splits'] == []
    assert [(s.provider, s.symbol) for s in events.sources.values()] == [('stocks', 'AAPL')] * 2


@pytest.mark.parametrize(('args', 'mapping', 'tickers'), [
    pytest.param(['--ticker', 'BATS:AAPL'], '"XETR:APC" = "stocks:AAPL"', ['BATS:AAPL'], id='option'),
    pytest.param([], '"XETR:APC" = "stocks:AAPL"\n"XETR:APC:60" = "stocks:AAPL"\n"A:B" = "other:AAPL"',
                 ['XETR:APC'], id='symbol_map'),
])
def __test_ticker_can_be_chosen__(__test_helper_workdir__, args, mapping, tickers):
    """--ticker names the file, else the symbol map does"""
    (__test_helper_workdir__ / 'config' / 'symbol_map.toml').write_text(
        f'[symbol_map]\n{mapping}\n', encoding='utf-8')
    result = __test_helper_invoke(__test_helper_workdir__, 'stocks:AAPL', *args)
    assert result.exit_code == 0, result.output
    folder = __test_helper_workdir__ / 'data' / 'events'
    assert sorted(p.name for p in folder.glob('*.toml')) == [
        ticker.replace(':', '_') + '.toml' for ticker in tickers]
    for ticker in tickers:
        assert load_events(folder / (ticker.replace(':', '_') + '.toml'), ticker) is not None


@pytest.mark.parametrize(('stock', 'code', 'message'), [
    pytest.param('stocks:NOPE', 1, 'No such stock: NOPE', id='unknown_stock'),
    pytest.param('stocks:HALF', 1, 'gave no dividends', id='incomplete_answer'),
    pytest.param('candles:AAPL', 2, 'Plugins with corporate events: stocks', id='plugin_without_events'),
    pytest.param('nothing:AAPL', 2, 'Plugins with corporate events: stocks', id='unknown_plugin'),
    pytest.param('stocks:', 2, 'the symbol after `stocks:` is missing', id='no_symbol'),
])
def __test_refused_requests__(__test_helper_workdir__, stock, code, message):
    """A request that cannot be served says why and stores nothing"""
    result = __test_helper_invoke(__test_helper_workdir__, stock)
    assert result.exit_code == code, result.output
    assert message in ' '.join(result.output.split())
    assert not (__test_helper_workdir__ / 'data' / 'events').exists()


def __test_helper_type(picker, *keys):
    """Send keys to a picker until it closes.

    :param picker: The picker
    :param keys: Special keys, and texts that are typed letter by letter
    :return: The selected symbol, None when the picker was left or is still open
    """
    picker.selected = None
    for key in keys:
        for stroke in (key if isinstance(key, str) else [key]):
            if not picker._handle_key(stroke):
                return picker.selected
    return None


@pytest.mark.parametrize(('keys', 'symbol'), [
    pytest.param(['VOD.L', Key.ENTER], 'VOD.L', id='new_symbol'),
    pytest.param(['quq', Key.ENTER], 'quq', id='letters_are_no_commands'),
    pytest.param([Key.DOWN, Key.ENTER], 'SAP.DE', id='known_stock'),
    pytest.param(['aapl', Key.ENTER], 'AAPL', id='known_stock_in_lower_case'),
    pytest.param(['SAP', Key.ENTER], 'SAP.DE', id='listed_stock_before_the_typed_text'),
    pytest.param(['SAP', Key.END, Key.ENTER], 'SAP', id='typed_text_is_the_last_row'),
    pytest.param(['SAP', Key.DOWN, '.PA', Key.ENTER], 'SAP.PA', id='typing_after_moving'),
    pytest.param(['apple', Key.ENTER], 'AAPL', id='by_company'),
    pytest.param(['xetr', Key.ENTER], 'SAP.DE', id='by_ticker'),
    pytest.param(['no company', Key.ENTER], None, id='words_are_no_symbol'),
    pytest.param(['SAP', Key.ESC, Key.ENTER], 'AAPL', id='cleared_text'),
    pytest.param([Key.ESC], None, id='left'),
])
def __test_stock_picker_keys__(keys, symbol):
    """A stock is found by its symbol or company, and an unlisted symbol can be typed"""
    picker = StockPicker([NamedSymbol('AAPL', 'Apple Inc.'),
                          NamedSymbol('SAP.DE', '[XETR:SAP, events of 2027-01-01]')], plugin_name='Stocks')
    assert __test_helper_type(picker, *keys) == symbol


def __test_stock_picker_shows_what_the_plugin_finds__(monkeypatch):
    """Stocks found by the plugin join the list, and the highlight leaves the typed text for them"""
    monkeypatch.setattr('pynecore.cli.utils.symbol_search.SEARCH_DEBOUNCE_S', 0)
    monkeypatch.setattr('pynecore.cli.utils.symbol_search.ThreadPoolExecutor', InlineExecutor)
    picker = StockPicker([NamedSymbol('7203.T', '[TSE:7203, events of 2027-01-01]')], plugin_name='Stocks',
                         search=lambda text: [NamedSymbol('TM', 'Toyota'), NamedSymbol('7203.T', 'Toyota')])
    __test_helper_type(picker, 'toyota')
    assert [row.id for row in picker.filtered] == ['toyota']
    picker._tick()
    picker._tick()
    assert [row.id for row in picker.filtered] == ['TM', '7203.T', 'toyota']
    assert picker.filtered[1].name.startswith('[TSE:7203')
    assert __test_helper_type(picker, Key.ENTER) == 'TM'


def __test_stock_picker_without_known_stocks__():
    """Without a list ENTER waits for a symbol, and a typed one is taken"""
    picker = StockPicker([], plugin_name='Stocks')
    assert __test_helper_type(picker, Key.ENTER) is None
    assert __test_helper_type(picker, 'T', Key.ENTER) == 'T'


@pytest.fixture
def __test_helper_terminal__(__test_helper_workdir__, monkeypatch):
    """A terminal whose user types what the returned list holds, one entry for each opened picker."""
    class Terminal:
        """An interactive standard input."""

        @staticmethod
        def isatty():
            """A terminal."""
            return True

    screens = []
    shown = []

    def run(picker):
        """Use the picker with the next keys."""
        shown.append(([tuple(stock) for stock in picker.brokers], picker.error))
        return __test_helper_type(picker, *screens.pop(0))

    monkeypatch.setattr(sys, 'stdin', Terminal)
    monkeypatch.setattr('pynecore.cli.utils.stock_picker.StockPicker.run', run)
    monkeypatch.setattr(app_state, 'workdir', __test_helper_workdir__)
    return screens, shown


def __test_stock_is_chosen_in_the_terminal__(__test_helper_workdir__, __test_helper_terminal__, capsys):
    """Without an argument the picker opens, and a failed download returns to it with the reason"""
    screens, shown = __test_helper_terminal__
    screens += [['NOPE', Key.ENTER], [Key.ESC, 'AAPL', Key.ENTER]]
    data.events(None, None)
    assert shown == [([], None), ([], 'No such stock: NOPE')]
    assert 'NASDAQ:AAPL -> ' in capsys.readouterr().out
    assert (__test_helper_workdir__ / 'data' / 'events' / 'NASDAQ_AAPL.toml').exists()


def __test_refresh_keeps_the_stored_tickers__(__test_helper_workdir__, __test_helper_terminal__):
    """A stock of the list is refreshed in the file it has, not under the plugin's own ticker"""
    screens, shown = __test_helper_terminal__
    data.events('stocks:AAPL', 'BATS:AAPL')
    bars = __test_helper_workdir__ / 'data' / 'stocks_MSFT_1D.toml'
    bars.write_text('[download]\nprovider = "stocks:MSFT@1D"\n', encoding='utf-8')
    screens.append([Key.ENTER])
    data.events('stocks', None)
    (rows, _), = shown
    assert rows[0][0] == 'AAPL' and rows[0][1].startswith('[BATS:AAPL, events of ')
    assert rows[1] == ('MSFT', '[bars only, no events yet]')
    assert [p.name for p in bars.parent.glob('events/*.toml')] == ['BATS_AAPL.toml']


class __test_helper_named_plugin__(__test_helper_plugin__, SymbolSearchPlugin[None]):
    """The same source with a list of its stocks."""
    offline = False

    @classmethod
    def list_symbols(cls, config):
        """Two companies."""
        if cls.offline:
            raise ProviderError("no connection")
        return [NamedSymbol('A', 'Agilent'), NamedSymbol('AAPL', 'Apple Inc.')]


@pytest.mark.parametrize(('offline', 'ids', 'error'), [
    pytest.param(False, ['AAPL', 'A'], None, id='listed'),
    pytest.param(True, ['AAPL'], 'The list of stocks is missing: no connection', id='list_unavailable'),
])
def __test_every_stock_of_the_plugin_is_listed__(__test_helper_workdir__, __test_helper_terminal__, monkeypatch,
                                                 offline, ids, error):
    """The picker opens with the plugin's whole list, the stocks of the workdir first"""
    screens, shown = __test_helper_terminal__
    data.events('stocks:AAPL', None)
    monkeypatch.setattr(__test_helper_named_plugin__, 'offline', offline)
    monkeypatch.setattr('pynecore.core.plugin.events.load_plugin', lambda name: __test_helper_named_plugin__)
    screens.append([Key.ESC])
    data.events('stocks', None)
    (rows, shown_error), = shown
    assert ([row[0] for row in rows], shown_error) == (ids, error)
    assert rows[0][1].startswith('[NASDAQ:AAPL' if offline else 'Apple Inc.  [NASDAQ:AAPL, events of ')


def __test_quitting_the_picker_stores_nothing__(__test_helper_workdir__, __test_helper_terminal__):
    """ESC leaves the command without a download"""
    screens, _ = __test_helper_terminal__
    screens.append([Key.ESC])
    data.events(None, None)
    assert not (__test_helper_workdir__ / 'data' / 'events').exists()


def __test_no_picker_without_a_terminal__(__test_helper_workdir__):
    """A script or a cron job that forgets the stock gets an error, not a waiting picker"""
    result = __test_helper_invoke(__test_helper_workdir__)
    assert result.exit_code == 2, result.output
    assert 'The stock is required in non-interactive mode' in ' '.join(result.output.split())
