"""Drawing objects in values that cross a security worker."""
import sys

from pynecore.core.import_hook import PyneLoader
from pynecore.core.ohlcv import OHLCVWriter
from pynecore.core.script_runner import ScriptRunner
from pynecore.core.syminfo import SymInfo
from pynecore.providers.ccxt import CCXTProvider
from pynecore.types.ohlcv import OHLCV


HEAD = '''
from pynecore.lib import script, request, label, close, bar_index, syminfo, na
from pynecore.core.pine_udt import udt
from pynecore.types import Label
'''


def _load(tmp_path, source, mode=''):
    path = tmp_path / 'security_drawing_probe.py'
    path.write_text(f'"""@pyne{mode}"""\n' + HEAD + source)
    return PyneLoader('security_drawing_probe', str(path)).get_code('security_drawing_probe')


def __test_empty_drawing_field_survives_security_worker__(tmp_path):
    """A UDT with an empty drawing field crosses the security worker and is drawn on."""
    _load(tmp_path, '''
from pynecore.lib import array, plot
@udt
class Data:
    value: float = na(float)
    tag: Label = na(Label)

@script.indicator("Probe")
def main():
    def get():
        return Data(close)
    x = request.security(syminfo.tickerid, "15", get())
    if not na(x):
        x.tag = label.new(bar_index, x.value)
    plot(array.size(label.all), "labels")
    plot(x.value if not na(x) else na, "value")
''')
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    info = SymInfo(prefix='TEST', description='Test', ticker='TEST', currency='USD',
                   period='15', type='crypto', mintick=0.01, pricescale=100,
                   minmove=1, pointvalue=1, timezone='UTC', volumetype='base',
                   mincontract=0.0001, opening_hours=opening_hours,
                   session_starts=session_starts, session_ends=session_ends)
    feed = tmp_path / 'feed.ohlcv'
    start = 1_704_067_200_000
    with OHLCVWriter(feed, '15') as writer:
        for i in range(4):
            writer.write(OHLCV(timestamp=start + i * 900_000, open=100, high=110,
                               low=90, close=100 + i, volume=1))
    info.save_toml(feed.with_suffix('.toml'))
    info.period = '5'
    bars = (OHLCV(timestamp=start + i * 300_000, open=100, high=110,
                  low=90, close=100, volume=1) for i in range(12))
    runner = ScriptRunner(tmp_path / 'security_drawing_probe.py', bars, info,
                          security_data={'15': feed})
    try:
        rows = [dict(row[1]) for row in runner.run_iter()]
        assert rows[-1]['value'] == 103
        assert rows[-1]['labels'] > 0
        assert len(runner.drawings()['labels']) == rows[-1]['labels']
    finally:
        sys.modules.pop('security_drawing_probe', None)
