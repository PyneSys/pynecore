"""Export capture validation applies to handwritten Pyne as well as compiled Pine."""
import ast
import os
import sys
from pathlib import Path

import pytest

from pynecore.core.import_hook import PyneLoader
from pynecore.errorcodes import ExportCapturesGlobalError
from pynecore.core import script as script_mod
from pynecore.core.script_runner import ScriptRunner
from pynecore.transformers import native
from pynecore.transformers.export_capture import ExportCaptureTransformer
from pynecore.transformers.import_normalizer import ImportNormalizerTransformer
from pynecore.transformers.pipeline import PipelineContext
from pynecore.types.ohlcv import OHLCV


HEAD = '''
from pynecore.lib import script, label, close, color, high, low, math, ta
from pynecore.core.pine_export import export, Exported
from pynecore.types import Persistent, IBPersistent, Series
getObject = Exported()
'''


#: The pipeline context the native step is run with: a module without a source path
NATIVE_CONTEXT = PipelineContext(path=Path('probe.py'), pyne_mode=None)


def library_module(tmp_path, mode: str, name: str) -> tuple[Path, str]:
    """
    Where a module another fixture imports lives, and the name it is imported under.

    An edge module may import the PyneCore API and ``lib.*`` libraries only, so its
    dependencies are written into a ``lib`` package; a hand-written one imports
    them from the top level.

    :param tmp_path: The test's directory, already on ``sys.path``
    :param mode: The mode word of the importing module with its leading space, empty for none
    :param name: The module's own name
    :return: The source path to write and the dotted name to import
    """
    if not mode:
        return tmp_path / f'{name}.py', name
    (tmp_path / 'lib').mkdir(exist_ok=True)
    return tmp_path / 'lib' / f'{name}.py', f'lib.{name}'


def forget_modules(*names: str) -> None:
    """Drop fixture modules, and the ``lib`` package an edge fixture put them in."""
    for name in names:
        sys.modules.pop(name, None)
        sys.modules.pop(f'lib.{name}', None)
    sys.modules.pop('lib', None)


def check(source):
    """Run the step, and its native port on the same input wherever the port is current:
    the native step must handle every case here, with Python's tree or verdict."""
    tree = ImportNormalizerTransformer().visit(ast.parse(HEAD + source))
    ported = native.available() and 'ExportCapture' in native.current_steps()
    native_result = native.run(['ExportCapture'], tree, NATIVE_CONTEXT) if ported else None
    if ported:
        assert native_result is not None, 'the native ExportCapture declined the module'
    try:
        result = ExportCaptureTransformer().visit(tree)
    except SyntaxError as error:
        native.verify_rejection('ExportCapture', native_result, error, NATIVE_CONTEXT)
        if ported:
            assert isinstance(native_result, native.Rejection)
        raise
    native.verify('ExportCapture', result, native_result, NATIVE_CONTEXT)
    return result


@pytest.mark.parametrize('value', ['label.new(0, 1)', 'label.all', 'close', '[1, 2]', 'color.new(color.red, 20)'])
@pytest.mark.parametrize('indirect', [False, True])
def __test_export_capture__(value, indirect):
    """An export may capture a scalar or color from ``main``, but not a drawing or a list."""
    helper = '    def capture():\n        return obj\n' if indirect else ''
    result = 'capture()' if indirect else 'obj'
    source = f'''
@script.library("Probe")
def main():
    obj = {value}
{helper}    @export
    def getObject():
        return {result}
'''
    if value.startswith('color.') or value == 'close':
        check(source)
    else:
        with pytest.raises(ExportCapturesGlobalError, match='global `obj`'):
            check(source)


@pytest.mark.parametrize('declaration', [
    'obj = math.abs(high - low)',
    'obj = ta.ema(close, 14)',
    'obj = int(5 / 100) * (high - low)',
    'obj: Series[float] = high - low',
    'obj: Persistent[float] = close',
    'obj: IBPersistent[float] = close',
])
@pytest.mark.parametrize('indirect', [False, True])
def __test_read_only_scalar_capture__(declaration, indirect):
    """An export may capture a read-only scalar, also a Series or Persistent one."""
    helper = '    def capture():\n        return obj\n' if indirect else ''
    result = 'capture()' if indirect else 'obj'
    check(f'''@script.library("Probe")
def main():
    {declaration}
{helper}    @export
    def getObject():
        return {result}
''')


def __test_compiled_cast_scalar_capture__():
    """A scalar built with the compiler's ``cast_int`` may be captured by an export."""
    check('''from pynecore.core.pine_cast import cast_int
@script.library("Probe")
def main():
    obj = cast_int(5 / 100) * (high - low)
    @export
    def getObject():
        return obj
''')


@pytest.mark.parametrize('declaration', [
    pytest.param('obj = close\n    obj = close + 1', id='reassigned'),
    pytest.param('obj = close\n    if close > 0:\n        obj = close + 1\n    alias = obj * 2',
                 id='conditionally_reassigned_alias'),
    'obj = input.int(5)',
])
def __test_scalar_capture_rejects_mutation_and_inputs__(declaration):
    """A captured scalar that is reassigned, or comes from an input, is rejected."""
    result = 'alias' if 'alias =' in declaration else 'obj'
    with pytest.raises(ExportCapturesGlobalError):
        check(f'''from pynecore.lib import input
@script.library("Probe")
def main():
    {declaration}
    @export
    def getObject():
        return {result}
''')


@pytest.mark.parametrize('mode', [pytest.param('', id='hand_written'), pytest.param(' edge', id='edge')])
@pytest.mark.parametrize('annotation, read', [
    pytest.param('', 'spread', id='unannotated'),
    pytest.param(': Series[float]', 'spread', id='series'),
    pytest.param(': Persistent[float]', 'spread', id='persistent'),
    pytest.param(': IBPersistent[float]', 'spread', id='ibpersistent'),
    pytest.param(': Series[float]', 'spread[1]', id='series_history'),
])
@pytest.mark.parametrize('indirect', [False, True])
def __test_scalar_capture_updates_across_bars__(
        tmp_path, monkeypatch, syminfo, mode, annotation, read, indirect):
    """A captured scalar is read fresh on every bar; a Persistent one keeps its first value."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(script_mod, '_registered_libraries', [])
    helper = f'    def capture():\n        return {read}\n' if indirect else ''
    result = 'capture()' if indirect else read
    library_path, library = library_module(tmp_path, mode, 'capture_scalar_library')
    library_path.write_text(f'"""@pyne{mode}"""\n' + HEAD + f'''
@script.library("Probe")
def main():
    spread{annotation} = math.abs(high - low)
{helper}    @export
    def getObject():
        return {result}
''')
    path = tmp_path / 'capture_scalar_script.py'
    path.write_text(f'"""@pyne{mode}"""\n' + f'''
import {library} as captured
from pynecore.lib import script, plot, bar_index
@script.indicator("Probe")
def main():
    plot(captured.getObject(), "spread")
    delayed = 0.0
    if bar_index > 0:
        delayed = captured.getObject()
    plot(delayed, "delayed")
''')
    bars = [OHLCV(timestamp=1_735_689_600_000 + bar * 300_000,
                  open=10, high=12 + bar * 2, low=9, close=11, volume=1) for bar in range(3)]
    expected = [3, 3, 3] if 'Persistent' in annotation else [3, 5, 7]
    try:
        rows = list(ScriptRunner(path, bars, syminfo).run_iter())
        if read == 'spread[1]':
            assert [row[1]['spread'] for row in rows[1:]] == [3, 5]
            assert [row[1]['delayed'] for row in rows] == [0, 3, 5]
        else:
            assert [row[1]['spread'] for row in rows] == expected
            assert [row[1]['delayed'] for row in rows] == [0, *expected[1:]]
    finally:
        forget_modules('capture_scalar_library')


@pytest.mark.parametrize('source', [
    pytest.param('''@script.indicator("Probe")
def main():
    obj = label.new(0, 1)
    def getObject():
        return obj
''', id='non_export_function'),
    pytest.param('''@script.library("Probe")
def main():
    @export
    def getObject():
        obj: Persistent = label.new(0, 1)
        return obj
''', id='export_local'),
    pytest.param('''@script.library("Probe")
def main():
    n = 2
    factor = n * 3
    def helper():
        return factor
    @export
    def getObject():
        return helper()
''', id='scalar_helper'),
    pytest.param('''@script.library("Probe")
def main():
    obj = label.new(0, 1)
    @export
    def getObject(obj):
        return obj
''', id='shadowing_parameter'),
])
def __test_valid_closures__(source):
    """Non-export functions, export locals, scalar helpers and shadowing parameters pass."""
    check(source)


def __test_module_capture__():
    """An export that reads a module-level drawing is rejected."""
    with pytest.raises(ExportCapturesGlobalError, match='global `obj`'):
        check('''obj = label.new(0, 1)
@export
def getObject():
    return obj
@script.library("Probe")
def main():
    pass
''')


@pytest.mark.parametrize('mode', [pytest.param('', id='hand_written'), pytest.param(' edge', id='edge')])
def __test_loader_rejects_before_execution__(tmp_path, mode):
    """The import hook rejects a capturing export at compile time, before execution."""
    source = f'"""\n@pyne{mode}\n"""\n' + HEAD + '''
@script.library("Probe")
def main():
    obj = label.new(0, 1)
    @export
    def getObject():
        return obj
'''
    path = tmp_path / 'capture.py'
    path.write_text(source)
    with pytest.raises(ExportCapturesGlobalError, match='global `obj`'):
        PyneLoader('capture', str(path)).get_code('capture')


@pytest.mark.parametrize('body', [
    pytest.param('    @export\n    def getObject(obj=obj):\n        return obj\n',
                 id='parameter_default'),
    pytest.param('    capture = lambda: obj\n    @export\n    def getObject():\n'
                 '        return capture()\n', id='lambda'),
])
def __test_capture_paths__(body):
    """A capture through a parameter default or a lambda is rejected too."""
    with pytest.raises(ExportCapturesGlobalError):
        check('@script.library("Probe")\ndef main():\n    obj = label.new(0, 1)\n' + body)


def __test_nonlocal_write_invalidates_literal__():
    """A ``nonlocal`` write from the export makes a captured literal a mutable global."""
    with pytest.raises(ExportCapturesGlobalError, match='global `obj`'):
        check('''@script.library("Probe")
def main():
    obj = 1
    @export
    def getObject():
        nonlocal obj
        obj += 1
        return obj
''')


def __test_compiler_constant_storage__():
    """A Persistent constant the compiler stores in ``main`` may be captured."""
    check('''@script.library("Probe")
def main():
    factor: Persistent[float] = 3.0
    @export
    def getObject():
        return factor
''')


@pytest.mark.parametrize('initializer', ['auto()', '-1', '1 << 2'])
def __test_local_enum_capture_compatibility__(initializer):
    """A module constant holding a member of a local enum may be captured."""
    check(f'''from enum import Enum, auto
class Mode(Enum):
    fixed = {initializer}
obj = Mode.fixed
@script.library("Probe")
def main():
    @export
    def getObject():
        return obj
''')


@pytest.fixture
def __test_helper_enum_package(tmp_path, monkeypatch):
    package = tmp_path / 'capture_enums'
    package.mkdir()
    (package / '__init__.py').write_text('raise RuntimeError("Package must not execute")\n')
    (package / 'definitions.py').write_text('''from enum import StrEnum as Enum
class NumericSystem(Enum):
    decimal = 'DEC'
    hexadecimal = 'HEX'
''')
    (package / 'bridge.py').write_text('from .definitions import NumericSystem as NumberBase\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    return package


@pytest.mark.parametrize('import_line, value', [
    ('import capture_enums.definitions as sd', 'sd.NumericSystem.decimal'),
    ('import capture_enums.definitions', 'capture_enums.definitions.NumericSystem.decimal'),
    ('from capture_enums.definitions import NumericSystem as NS', 'NS.decimal'),
    ('from capture_enums.bridge import NumberBase', 'NumberBase.hexadecimal'),
])
@pytest.mark.parametrize('module_constant', [False, True])
def __test_imported_enum_capture__(__test_helper_enum_package, import_line, value, module_constant):
    """An imported enum member may be captured, proven without importing its package."""
    declaration = f'obj = {value}\n'
    source = import_line + '\n'
    if module_constant:
        source += declaration
    source += '@script.library("Probe")\ndef main():\n'
    if not module_constant:
        source += '    ' + declaration
    source += '''    def helper():
        return obj
    @export
    def getObject():
        return helper()
'''
    check(source)
    assert 'capture_enums' not in sys.modules
    assert 'capture_enums.definitions' not in sys.modules


@pytest.mark.parametrize('value', [
    'sd.NumericSystem.missing',
    'sd.NumericSystem.decimal.value',
    'sd.NumericSystem.__members__',
    'sd.mutable',
    'sd.close',
])
def __test_imported_non_enum_capture_rejected__(__test_helper_enum_package, value):
    """A captured imported value that is not an enum member is rejected."""
    with pytest.raises(ExportCapturesGlobalError, match='global `obj`'):
        check(f'''import capture_enums.definitions as sd
obj = {value}
@script.library("Probe")
def main():
    @export
    def getObject():
        return obj
''')


@pytest.mark.parametrize('extra', [
    pytest.param('sd = object()\n', id='rebound_to_an_object'),
    pytest.param('sd = 1\n', id='rebound_to_an_int'),
])
def __test_import_alias_rebinding_rejected__(__test_helper_enum_package, extra):
    """An enum member read through a rebound import alias is rejected."""
    with pytest.raises(ExportCapturesGlobalError, match='global `obj`'):
        check('import capture_enums.definitions as sd\n' + extra + '''
obj = sd.NumericSystem.decimal
@script.library("Probe")
def main():
    @export
    def getObject():
        return obj
''')


@pytest.mark.parametrize('definition', [
    pytest.param("class Enum:\n    pass\nclass NumericSystem(Enum):\n    decimal = 'DEC'\n",
                 id='non_enum_base'),
    pytest.param("from enum import Enum\nclass NumericSystem(Enum):\n    decimal = []\n",
                 id='non_string_member'),
    pytest.param("from enum import Enum\nclass NumericSystem(Enum):\n    decimal = 'DEC'\n"
                 "NumericSystem = object()\n", id='rebound_class'),
])
def __test_unproven_imported_enum_rejected__(__test_helper_enum_package, definition):
    """An imported class that cannot be proven a valid enum makes its capture rejected."""
    (__test_helper_enum_package / 'definitions.py').write_text(definition)
    with pytest.raises(ExportCapturesGlobalError, match='global `obj`'):
        check('''import capture_enums.definitions as sd
obj = sd.NumericSystem.decimal
@script.library("Probe")
def main():
    @export
    def getObject():
        return obj
''')


def __test_import_cycle_cannot_prove_enum__(__test_helper_enum_package):
    """An import cycle between re-exports cannot prove an enum, so the capture is rejected."""
    (__test_helper_enum_package / 'definitions.py').write_text('from .bridge import NumberBase as NumericSystem\n')
    with pytest.raises(ExportCapturesGlobalError, match='global `obj`'):
        check('''from capture_enums.bridge import NumberBase
obj = NumberBase.decimal
@script.library("Probe")
def main():
    @export
    def getObject():
        return obj
''')


def __test_unloaded_nested_namespace_enum__(tmp_path, monkeypatch):
    """An enum in an unloaded nested namespace package is proven without importing it."""
    package = tmp_path / 'capture_namespace' / 'author' / 'numeric'
    package.mkdir(parents=True)
    (package / 'v1.py').write_text("from enum import StrEnum\nclass Mode(StrEnum):\n    fixed = 'FIXED'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    check('''import capture_namespace.author.numeric.v1 as ns
obj = ns.Mode.fixed
@script.library("Probe")
def main():
    @export
    def getObject():
        return obj
''')
    assert 'capture_namespace' not in sys.modules


@pytest.mark.parametrize('mode', [pytest.param('', id='hand_written'), pytest.param(' edge', id='edge')])
def __test_enum_source_change_invalidates_capture_cache__(tmp_path, monkeypatch, mode):
    """Editing the captured enum's source invalidates the cached bytecode and rechecks it."""
    monkeypatch.syspath_prepend(str(tmp_path))
    enum_path, enum_module = library_module(tmp_path, mode, 'capture_enum')
    marker = f'"""@pyne{mode}"""\n' if mode else ''
    enum_path.write_text(marker + "from enum import StrEnum\nclass Mode(StrEnum):\n    fixed = 'FIXED'\n")
    path = tmp_path / 'capture.py'
    path.write_text(f'"""@pyne{mode}"""\n' + HEAD + f'''import {enum_module} as modes
obj = modes.Mode.fixed
@script.library("Probe")
def main():
    @export
    def getObject():
        return obj
''')
    loader = PyneLoader('capture', str(path))
    first = loader.get_code('capture')
    assert any(isinstance(item, tuple) and item and item[0] == '__pyne_capture_deps__'
               for item in first.co_consts)
    assert loader.get_code('capture') is not None
    before = enum_path.stat()
    enum_path.write_text("class Mode:\n    fixed = 'FIXED'\n")
    os.utime(enum_path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
    with pytest.raises(ExportCapturesGlobalError, match='global `obj`'):
        loader.get_code('capture')


@pytest.mark.parametrize('mode', [pytest.param('', id='hand_written'), pytest.param(' edge', id='edge')])
def __test_imported_enum_export_executes_across_bars__(tmp_path, monkeypatch, syminfo, mode):
    """An export returning an imported enum member runs correctly on every bar."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(script_mod, '_registered_libraries', [])
    enum_path, enum_module = library_module(tmp_path, mode, 'capture_runtime_enum')
    marker = f'"""@pyne{mode}"""\n' if mode else ''
    enum_path.write_text(marker + "from enum import StrEnum\nclass Mode(StrEnum):\n    fixed = 'FIXED'\n")
    library_path, library = library_module(tmp_path, mode, 'capture_runtime_library')
    library_path.write_text(f'"""@pyne{mode}"""\n' + HEAD + f'''
from {enum_module} import Mode
obj = Mode.fixed
@script.library("Probe")
def main():
    def helper():
        return obj
    @export
    def getObject():
        return helper()
''')
    path = tmp_path / 'capture_runtime_script.py'
    # An edge module reads the enum from the module that declares it: a name the
    # library merely imported is not one of its exports
    enum_import = f'from {enum_module} import Mode\n' if mode else ''
    member = 'Mode.fixed' if mode else 'captured.Mode.fixed'
    path.write_text(f'"""@pyne{mode}"""\n' + f'''
import {library} as captured
{enum_import}from pynecore.lib import script, plot
@script.indicator("Probe")
def main():
    result = 0
    if captured.getObject() == {member}:
        result = 1
    plot(result, "enum")
''')
    bars = [OHLCV(timestamp=1_735_689_600_000 + bar * 300_000,
                  open=10, high=12, low=9, close=11, volume=1) for bar in range(3)]
    try:
        rows = list(ScriptRunner(path, bars, syminfo).run_iter())
        assert [row[1]['enum'] for row in rows] == [1, 1, 1]
    finally:
        forget_modules('capture_runtime_enum', 'capture_runtime_library')
