"""Security replicas reuse resolved inputs without registering them twice."""
import inspect
import pickle
import sys
from dataclasses import replace

import pytest

from pynecore.core import script as script_mod
from pynecore.core.ohlcv import OHLCVWriter
from pynecore.core.script_runner import ScriptRunner, import_script
from pynecore.types.ohlcv import OHLCV


SOURCE = '''"""@pyne"""
from enum import Enum
from pynecore.lib import color, high, input, plot, request, script, syminfo

class Mode(Enum):
    first = 'First'
    second = 'Second'

@script.indicator('Snapshot')
def main(length=input.int(3), mode=input.enum(Mode.first),
         tint=input.color(color.red), src=input.source(high),
         generic=input(color.rgb(1, 2, 3)), *, extra=3.0):
    value = src * length + color.g(tint) + color.r(generic) + extra
    if mode == Mode.second:
        value += 1000
    remote = request.security(syminfo.tickerid, '60', value)
    plot(remote, 'remote')
'''


@pytest.fixture(autouse=True)
def __test_helper_clean_state():
    libraries = list(script_mod._registered_libraries)
    modules = set(sys.modules)
    yield
    script_mod._registered_libraries[:] = libraries
    script_mod.inputs.clear()
    for name in set(sys.modules) - modules:
        module = sys.modules.get(name)
        if (getattr(module, '__file__', None) or '').endswith('/snapshot_lib.py'):
            sys.modules.pop(name, None)


def __test_helper_write(tmp_path, source=SOURCE):
    path = tmp_path / 'snapshot.py'
    path.write_text(source, encoding='utf-8')
    return path


def __test_helper_config(module):
    return {str(module.__file__): module.main.script.resolved_config(module.main)}


def __test_clones_register_each_input_once__(tmp_path, monkeypatch):
    """The security clones of ``main()`` share its defaults, so each input is evaluated once.

    Importing a script with ``__sec_main_<n>__`` clones calls ``input.int`` once,
    the clones reuse ``main()``'s ``__defaults__`` / ``__kwdefaults__`` objects, and
    the global input registry is empty afterwards, so a script imported next does
    not inherit the inputs.
    """
    path = __test_helper_write(tmp_path)
    calls = []
    original = script_mod.input.int

    def record(*args, **kwargs):
        calls.append(kwargs.get('_id'))
        return original(*args, **kwargs)

    monkeypatch.setattr(script_mod.input, 'int', record)
    module = import_script(path, inputs={'length': 7})
    clones = [value for name, value in vars(module).items() if name.startswith('__sec_main_')]
    assert clones
    assert calls == ['length']
    assert all(clone.__defaults__ is module.main.__defaults__ for clone in clones)
    assert all(clone.__kwdefaults__ is module.main.__kwdefaults__ for clone in clones)
    assert not script_mod.inputs

    next_path = __test_helper_write(tmp_path, '''"""@pyne"""
from pynecore.lib import script
@script.indicator('No Inputs')
def main():
    pass
''')
    following = import_script(next_path)
    assert following.main.script.inputs == {}


@pytest.mark.parametrize('replica', [False, True])
def __test_failed_import_clears_partial_input_metadata__(tmp_path, replica):
    """An import that fails inside ``main()``'s signature leaves no input metadata behind.

    The second input's default raises ``NameError`` after the first was
    registered; with and without a resolved replica config the input registry,
    the old input values and the resolved configs are reset.
    """
    path = __test_helper_write(tmp_path, '''"""@pyne"""
from pynecore.lib import input, script
@script.indicator('Broken')
def main(first=input.int(1), second=input.int(undefined)):
    pass
''')
    configs = {str(path): script_mod.ScriptConfig(inputs={'first': 3}, settings={})} if replica else None
    with pytest.raises(NameError):
        import_script(path, resolved_configs=configs)
    assert not script_mod.inputs
    assert not script_mod._old_input_values
    assert script_mod._resolved_configs is None


@pytest.mark.parametrize('suffix', [
    pytest.param('', id='plain_name'),
    pytest.param('__global__', id='renamed_global_edge'),
])
def __test_snapshot_skips_toml_and_transports_value_types__(tmp_path, monkeypatch, suffix):
    """A replica rebuilds the resolved inputs and settings from the snapshot, never from TOML.

    The snapshot carries the effective values (the run's ``length`` over the TOML
    one, the TOML enum, color and source values, a default color) in a picklable
    form. After the TOML is corrupted and ``Script.load`` forbidden, the replica
    still reproduces the same config, the enum default as a member, and the
    ``precision`` setting; also for an input whose name carries ``__global__``.
    """
    source = SOURCE.replace('length', 'length' + suffix)
    if suffix:
        # Only a compiled module spells the suffix, and what the compiler writes is an
        # edge module: a string enum, plain positional parameters
        source = source.replace('@pyne', '@pyne edge').replace('Enum', 'StrEnum') \
            .replace(', *, extra=3.0', ', extra=3.0')
    path = __test_helper_write(tmp_path, source)
    path.with_suffix('.toml').write_text('''[script]
precision = 4
[inputs.length]
value = 5
[inputs.mode]
value = "Second"
[inputs.tint]
value = "#00FF00FF"
[inputs.src]
value = "low"
''', encoding='utf-8')
    original = import_script(path, inputs={'length': 7})
    configs = pickle.loads(pickle.dumps(__test_helper_config(original)))
    assert configs[str(path)].inputs == {
        'length' + suffix: 7.0, 'mode': 'Second', 'tint': '#00FF00FF', 'src': 'low',
        'generic': '#010203FF'}
    path.with_suffix('.toml').write_text('invalid TOML', encoding='utf-8')

    def forbid_load(*args):
        pytest.fail('a resolved security replica must not read script TOML')

    monkeypatch.setattr(script_mod.Script, 'load', forbid_load)
    replica = import_script(path, resolved_configs=configs)
    assert replica.main.script.resolved_config(replica.main) == configs[str(path)]
    assert inspect.signature(replica.main).parameters['mode'].default is replica.Mode.second
    assert replica.main.script.precision == 4
    assert not script_mod.inputs
    assert script_mod._resolved_configs is None


def __test_library_inputs_have_their_own_snapshot__(tmp_path):
    """An imported library's inputs and settings are restored from their own snapshot.

    The script's ``length`` (7, from the run) and the library's (11, from its
    TOML) stay apart, and the library keeps its ``overlay`` setting, with both
    TOML files corrupted before the replica import.
    """
    library_path = tmp_path / 'snapshot_lib.py'
    library_path.write_text('''"""@pyne"""
from pynecore.lib import input, script
@script.library('Library')
def main(length=input.int(2)):
    pass
''', encoding='utf-8')
    library_path.with_suffix('.toml').write_text(
        '[script]\noverlay = true\n[inputs.length]\nvalue = 11\n', encoding='utf-8')
    path = __test_helper_write(tmp_path, SOURCE.replace('from enum import Enum',
                                                      'import snapshot_lib\nfrom enum import Enum'))
    original = import_script(path, inputs={'length': 7})
    library = sys.modules['snapshot_lib']
    configs = __test_helper_config(original) | __test_helper_config(library)
    path.with_suffix('.toml').write_text('invalid', encoding='utf-8')
    library_path.with_suffix('.toml').write_text('invalid', encoding='utf-8')
    sys.modules.pop('snapshot_lib')
    replica = import_script(path, resolved_configs=configs)
    imported = sys.modules['snapshot_lib']
    assert inspect.signature(replica.main).parameters['length'].default == 7
    assert inspect.signature(imported.main).parameters['length'].default == 11
    assert imported.main.script.overlay is True
    assert not script_mod.inputs


@pytest.mark.parametrize('scale_name', ['left', 'none', 'right'])
def __test_snapshot_transports_scale_constants__(tmp_path, scale_name):
    """A ``scale`` setting travels as a plain ``int`` and survives pickling into the replica."""
    from pynecore.lib import scale

    source = SOURCE.replace('plot, request, script, syminfo', 'plot, request, scale, script, syminfo')
    source = source.replace("@script.indicator('Snapshot')",
                            f"@script.indicator('Snapshot', scale=scale.{scale_name})")
    path = __test_helper_write(tmp_path, source)
    original = import_script(path)
    configs = __test_helper_config(original)
    setting = configs[str(path)].settings['scale']
    assert type(setting) is int
    assert setting == getattr(scale, scale_name)
    configs = pickle.loads(pickle.dumps(configs))
    replica = import_script(path, resolved_configs=configs)
    assert replica.main.script.resolved_config(replica.main) == configs[str(path)]


@pytest.mark.parametrize('scale_name', ['left', 'none', 'right'])
def __test_security_process_uses_snapshot_after_toml_changes__(tmp_path, syminfo, scale_name):
    """The security child computes with the chart's resolved inputs after the TOML went bad.

    The TOML is corrupted after the runner resolved it; the child's value still
    uses ``length`` 7, mode ``Second``, the green tint, the ``low`` source and the
    generic color, and the run does not rewrite the TOML file.
    """
    source = SOURCE.replace('plot, request, script, syminfo', 'plot, request, scale, script, syminfo')
    source = source.replace("@script.indicator('Snapshot')",
                            f"@script.indicator('Snapshot', scale=scale.{scale_name})")
    path = __test_helper_write(tmp_path, source)
    path.with_suffix('.toml').write_text('''[script]
[inputs.length]
value = 5
[inputs.mode]
value = "Second"
[inputs.tint]
value = "#00FF00FF"
[inputs.src]
value = "low"
''', encoding='utf-8')
    start = 1_735_689_600_000
    chart_symbol = replace(syminfo, prefix='EXCH', ticker='SNAP', period='5')
    feed = tmp_path / 'hourly.ohlcv'
    with OHLCVWriter(feed, '60') as writer:
        for hour in range(4):
            writer.write(OHLCV(timestamp=start + hour * 3_600_000,
                               open=10.0, high=20.0, low=2.0, close=10.0, volume=1.0))
    replace(chart_symbol, period='60').save_toml(feed.with_suffix('.toml'))
    bars = [OHLCV(timestamp=start + bar * 300_000, open=10.0, high=20.0,
                  low=2.0, close=10.0, volume=1.0) for bar in range(48)]
    runner = ScriptRunner(path, bars, chart_symbol, inputs={'length': 7},
                          security_data={'60': feed})
    path.with_suffix('.toml').write_text('invalid TOML', encoding='utf-8')
    rows = list(runner.run_iter())
    assert rows[-1][1]['remote'] == 2 * 7 + 255 + 1 + 3 + 1000
    assert path.with_suffix('.toml').read_text() == 'invalid TOML'
