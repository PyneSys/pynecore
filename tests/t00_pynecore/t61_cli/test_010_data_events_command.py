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
from pynecore.core.corporate_events import CorporateEvents, Dividend, load_events
from pynecore.core.plugin import Plugin, PluginNotFoundError, ProviderError
from pynecore.core.plugin.events import CorporateEventsPlugin


class __test_helper_plugin__(CorporateEventsPlugin[None]):
    """A source that knows the dividends of one company."""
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
