"""A library call the script reaches statically widens its feed like one of the script's own.

TradingView inlines an imported library into the script, so a ``request.security``
call in a library function is static when a path from the script's entry through the
library function is unguarded or has a series guard: its request is registered before
the first bar, like a call in a function of the script (TV probes c7, c11, v12, q1, L6
on CAPITALCOM:EURUSD 30, 2026-12-08/09). One reached through input guards only is
dynamic and registers nothing (L17, p8), and one in a library function nothing calls
has no request at all. That is INFERRED from the script functions' behavior, not
measured: measuring it needs a published library. A library is transformed as a
module of its own; the runner joins how the script reaches each library function with
how that function reaches each library context (``ScriptRunner._static_contexts``).
"""
import sys
from dataclasses import replace

import pytest

from pynecore.core import script as script_mod
from pynecore.core.ohlcv import OHLCVWriter
from pynecore.core.script_runner import ScriptRunner
from pynecore.lib import na
from pynecore.types.ohlcv import OHLCV

INNER = '''"""@pyne"""
from pynecore.core.pine_export import Exported, export
from pynecore.lib import bar_index, request, script

deep = Exported()


@script.library('T171 Inner')
def main():
    @export
    def deep():
        return request.security("EXCH:DEEP", "60", bar_index, calc_bars_count=5)
'''

LIBRARY = '''"""@pyne"""
import t171_inner as inner
from pynecore.core.pine_export import Exported, export
from pynecore.lib import bar_index, request, script

wide = Exported()
idle = Exported()
relay = Exported()
shown = Exported()


@script.library('T171 Library')
def main():
    @export
    def wide():
        return request.security("EXCH:WIDE", "60", bar_index, calc_bars_count=5)

    @export
    def idle():
        return request.security("EXCH:IDLE", "60", bar_index, calc_bars_count=5)

    @export
    def relay():
        return inner.deep()

    @export
    def shown():
        return request.security("EXCH:SHOWN", "60", bar_index, calc_bars_count=5)
'''

SCRIPT = '''"""@pyne"""
import t171_lib as el
from t171_lib import relay
from pynecore.lib import bar_index, close, input, na, plot, request, script


@script.indicator('T171 Script')
def main(on=input.bool(True, 'on')):
    wide_3: float = na(float)
    wide_5: float = na(float)
    idle_3: float = na(float)
    deep_3: float = na(float)
    deep_5: float = na(float)
    if close > 0:
        wide_3 = request.security("EXCH:WIDE", "60", bar_index, calc_bars_count=3)
    if close < 0:
        wide_5 = el.wide()
    if close > 0:
        idle_3 = request.security("EXCH:IDLE", "60", bar_index, calc_bars_count=3)
    if close > 0:
        deep_3 = request.security("EXCH:DEEP", "60", bar_index, calc_bars_count=3)
    if close < 0:
        deep_5 = relay()
    shown_3: float = na(float)
    shown_5: float = na(float)
    if close > 0:
        shown_3 = request.security("EXCH:SHOWN", "60", bar_index, calc_bars_count=3)
    if on:
        shown_5 = el.shown()
    plot(wide_3, 'wide_3')
    plot(wide_5, 'wide_5')
    plot(idle_3, 'idle_3')
    plot(deep_3, 'deep_3')
    plot(deep_5, 'deep_5')
    plot(shown_3, 'shown_3')
    plot(shown_5, 'shown_5')
'''

# Every timestamp here is Unix MILLISECONDS; the chart is 30 bars of 30 minutes
# from 2025-01-01 00:00 UTC (00:00 .. 14:30).
START = 1_735_689_600_000
MINUTE = 60_000


@pytest.fixture(autouse=True)
def __test_helper_clean_state():
    libraries = list(script_mod._registered_libraries)
    modules = set(sys.modules)
    yield
    script_mod._registered_libraries[:] = libraries
    for name in set(sys.modules) - modules:
        if name.startswith('t171_'):
            sys.modules.pop(name, None)


@pytest.mark.python_only("spies on the CPython engine's calc_bars_count probe")
def __test_a_reached_library_call_widens_its_feed_an_unreached_one_does_not__(
        tmp_path, monkeypatch, syminfo):
    """A library call under a never-true series if widens its feed; an input-guarded one not.

    Two counts, 3 in the script and 5 in the library, on "60" feeds of 15 bars:
    ``el.wide()`` under ``close < 0`` gives the script's 3 call on its feed the last 5
    bars, as does ``relay()``, imported by name, whose library function calls another
    library's ``deep()``. The library function ``idle()``, which nothing calls, leaves
    the 3 call on its own feed its last 3 bars, and so does ``el.shown()`` behind an
    input ``if``, which runs and reads the window the static 3 call made. The probe is
    one bar long: every library request here is known at module level.
    """
    monkeypatch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')
    (tmp_path / 't171_inner.py').write_text(INNER, encoding='utf-8')
    (tmp_path / 't171_lib.py').write_text(LIBRARY, encoding='utf-8')
    path = tmp_path / 't171_script.py'
    path.write_text(SCRIPT, encoding='utf-8')
    monkeypatch.syspath_prepend(str(tmp_path))
    feeds = {}
    for name in ('WIDE', 'IDLE', 'DEEP', 'SHOWN'):
        feed = tmp_path / f'EXCH_{name}_60.ohlcv'
        with OHLCVWriter(feed, '60') as writer:
            for index in range(15):
                price = 100.0 + index
                writer.write(OHLCV(timestamp=START + index * 60 * MINUTE, open=price,
                                   high=price, low=price, close=price, volume=1.0))
        replace(syminfo, prefix='EXCH', ticker=name, period='60').save_toml(
            feed.with_suffix('.toml'))
        feeds[f'EXCH:{name}:60'] = feed
    probed: list[int] = []
    probe = ScriptRunner._probe_calc_bars

    def recording_probe(self):
        probe(self)
        probed.append(self.bar_index + 1)

    monkeypatch.setattr(ScriptRunner, '_probe_calc_bars', recording_probe)
    bars = [OHLCV(timestamp=START + index * 30 * MINUTE, open=100.0, high=100.0, low=100.0,
                  close=100.0, volume=1.0) for index in range(30)]
    runner = ScriptRunner(path, bars, replace(syminfo, period='30'), security_data=feeds,
                          last_bar_index=len(bars) - 1, last_bar_time=bars[-1].timestamp)
    rows = [dict(row[1]) for row in runner.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    # The last 5 hours (10:00 .. 14:00) and the last 3 (12:00 .. 14:00), each confirmed
    # on the chart bar after it opens
    last_5 = [None] * 21 + [float((i - 21) // 2) for i in range(21, 30)]
    last_3 = [None] * 25 + [float((i - 25) // 2) for i in range(25, 30)]
    assert probed == [1]
    assert values('wide_3') == last_5
    assert values('deep_3') == last_5
    assert values('idle_3') == last_3
    assert values('wide_5') == [None] * 30
    assert values('deep_5') == [None] * 30
    assert values('shown_3') == last_3
    assert values('shown_5') == last_3
