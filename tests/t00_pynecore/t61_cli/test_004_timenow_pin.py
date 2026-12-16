"""
Regression tests for :func:`pynecore.cli.commands.run._pin_timenow`.

The pin must reach BOTH the running process and the ``request.security``
subprocesses: those import ``pynecore.lib`` fresh under the ``spawn`` start
method and would otherwise read the system clock while the chart body reads the
anchored instant, so a script comparing ``timenow`` across the two would see
them disagree.
"""
import os
import sys
from datetime import time as dt_time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pynecore import lib
from pynecore.cli import app
from pynecore.cli.app import app_state
from pynecore.cli.commands.run import _pin_timenow
from pynecore.core.ohlcv import OHLCVWriter
from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
from pynecore.types.ohlcv import OHLCV

_ENV = 'PYNE_TIMENOW_MS'

__test_helper_data_name = 'pin_EURUSD_30'
__test_helper_first_ts = 1_767_225_600_000  # 2026-01-01T00:00:00 UTC, milliseconds
__test_helper_step = 1_800_000  # 30-minute bars
__test_helper_bar_count = 6

__test_helper_script = '''"""
@pyne
"""
from pynecore.lib import script, plot, timenow


@script.indicator("Timenow pin CLI")
def main():
    plot(timenow, "now")
'''


def _restore(previous_ms: int, previous_env: str | None) -> None:
    lib._timenow_ms = previous_ms
    if previous_env is None:
        os.environ.pop(_ENV, None)
    else:
        os.environ[_ENV] = previous_env


def __test_pin_sets_both_channels__():
    """The attribute drives this process, the env var the security children."""
    previous_ms, previous_env = lib._timenow_ms, os.environ.get(_ENV)
    try:
        _pin_timenow(1_735_689_600_000)
        assert lib._timenow_ms == 1_735_689_600_000
        assert os.environ[_ENV] == '1735689600000'
        # ``module_property`` only resolves as an attribute inside a @pyne script;
        # from plain Python the underlying function is called directly.
        assert lib.timenow() == 1_735_689_600_000
    finally:
        _restore(previous_ms, previous_env)


def __test_empty_window_leaves_the_clock_alone__():
    """``None`` (no bar in the window) must not pin anything."""
    previous_ms, previous_env = lib._timenow_ms, os.environ.get(_ENV)
    try:
        lib._timenow_ms = 0
        os.environ.pop(_ENV, None)
        _pin_timenow(None)
        assert lib._timenow_ms == 0
        assert _ENV not in os.environ
    finally:
        _restore(previous_ms, previous_env)


@pytest.fixture
def __test_helper_workdir__(tmp_path, monkeypatch) -> Path:
    """A workdir with six 30-minute bars, its clock state restored after the run."""
    monkeypatch.setattr(app_state, 'workdir', app_state.workdir)
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    monkeypatch.setattr(lib, '_timenow_ms', lib._timenow_ms)
    monkeypatch.delenv(_ENV, raising=False)
    monkeypatch.delenv('PYNE_DATA_DIR', raising=False)
    monkeypatch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')

    workdir = tmp_path / 'workdir'
    data_dir = workdir / 'data'
    data_dir.mkdir(parents=True)
    (workdir / '.pyne').write_text('workdir_version = "1.0"\n', encoding='utf-8')

    days = range(7)
    syminfo = SymInfo(
        prefix='TEST', description='Pin test', ticker='EURUSD', currency='USD',
        basecurrency='EUR', period='30', type='forex', volumetype='base', mintick=0.00001,
        pricescale=100000, minmove=1, pointvalue=1.0, mincontract=1.0,
        opening_hours=[SymInfoInterval(day=d, start=dt_time(0, 0), end=dt_time(23, 59, 59))
                       for d in days],
        session_starts=[SymInfoSession(day=d, time=dt_time(0, 0)) for d in days],
        session_ends=[SymInfoSession(day=d, time=dt_time(23, 59, 59)) for d in days],
        timezone='UTC',
    )
    base = data_dir / __test_helper_data_name
    syminfo.save_toml(Path(f'{base}.toml'))
    with OHLCVWriter(Path(f'{base}.ohlcv'), syminfo.period, truncate=True) as writer:
        for i in range(__test_helper_bar_count):
            price = 1.1 + i * 0.001
            writer.write(OHLCV(__test_helper_first_ts + i * __test_helper_step, price, price + 0.0005,
                               price - 0.0005, price, 10.0))
    return workdir


def __test_helper_run_now_column(workdir: Path, tmp_path: Path, *extra: str) -> list[float]:
    """``pyne run`` the ``timenow`` plot script and return its ``now`` column."""
    script_path = tmp_path / 'timenow_pin_cli.py'
    script_path.write_text(__test_helper_script, encoding='utf-8')
    plot_path = tmp_path / 'plot.csv'
    result = CliRunner().invoke(app, [
        '--workdir', str(workdir),
        'run', str(script_path), __test_helper_data_name, '--plot', str(plot_path), *extra,
    ])
    assert result.exit_code == 0, result.output
    lines = plot_path.read_text(encoding='utf-8').splitlines()
    col = lines[0].split(',').index('now')
    return [float(line.split(',')[col]) for line in lines[1:]]


def __test_run_pins_timenow_to_the_last_bar_by_default__(__test_helper_workdir__, tmp_path):
    """Without ``--timenow`` a historical ``pyne run`` reads the last bar's open time."""
    last_ms = __test_helper_first_ts + (__test_helper_bar_count - 1) * __test_helper_step
    now = __test_helper_run_now_column(__test_helper_workdir__, tmp_path)
    assert now == [float(last_ms)] * __test_helper_bar_count


def __test_run_timenow_option_sets_the_pin__(__test_helper_workdir__, tmp_path):
    """``pyne run --timenow MS`` makes every bar read that instant, not the last bar's time.

    A TradingView reference reads the moment it was computed (a server clock in the
    developing bar), so a script measuring time back from ``timenow`` is reproduced only
    with that instant: Volume Profile Free Ultra SLI on CAPITALCOM:EURUSD 30 started its
    1000-bar range two bars early on the last-bar pin.
    """
    pin_ms = __test_helper_first_ts + __test_helper_bar_count * __test_helper_step + 1_432_750
    now = __test_helper_run_now_column(__test_helper_workdir__, tmp_path,
                                       '--timenow', str(pin_ms))
    assert now == [float(pin_ms)] * __test_helper_bar_count
    assert os.environ[_ENV] == str(pin_ms)
