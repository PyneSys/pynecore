"""
An import of a library the import system cannot find, and what the type pass reports for it.

A library is NOT FOUND when the import system has no module spec for its dotted path: a
segment has no spec, or a segment below the first one has a parent that is no package. A
library that is found but has no interface (it does not parse, is no Pyne code, or is
rejected) is a different case, reported as a library that cannot be used
(``test_116_rejected_library``).

The missing library is reported once, at the import, with the module path as the range.
Everything bound by that import is unchecked: whatever is computed from it is neither typed
nor reported, while every complaint that has nothing to do with the library still is.
"""
import ast
import sys
from pathlib import Path

import pytest

from pynecore.core.import_hook import PyneLoader
from pynecore.errorcodes import TYPE_IMPORT_NOT_FOUND, TypeImportNotFoundError
from pynecore.transformers import module_interface
from pynecore.transformers.module_paths import module_found
from pynecore.transformers.pine_type_rules import INT, UNKNOWN, get_ty
from pynecore.transformers.pine_type_table import Diag, PineTypeTable
from ...pine_analysis import analyse_module
from .test_111_cross_module import SHAPED_APP as FOUND_SHAPED_APP, SHAPED_LIB as FOUND_SHAPED_LIB


@pytest.fixture(autouse=True)
def _clean_registry():
    """Keep the process-wide interface registry from leaking between tests."""
    module_interface._registry.clear()
    module_interface._analysing.clear()
    yield
    module_interface._registry.clear()
    module_interface._analysing.clear()


@pytest.fixture(autouse=True)
def _clean_modules():
    """Drop the modules a test imported, so a later one starts from the source."""
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith(('xmiss_', 'xm_shaped_')):
            del sys.modules[name]


def _write(tmp_path: Path, name: str, source: str) -> Path:
    """Write a module under ``tmp_path`` and hand back its path."""
    path = tmp_path / f'{name.replace(".", "/")}.py'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')
    return path


def _analysed(path: Path) -> tuple[ast.Module, PineTypeTable]:
    """Run the analysing half of the pipeline, cross-module resolution included."""
    analysed = analyse_module(str(path))
    assert analysed is not None, 'the module was not recognized as Pyne code'
    return analysed[0], analysed[1]


def _missing(table: PineTypeTable) -> list[Diag]:
    """The missing-library diagnostics of a table, in report order."""
    return [diag for diag in table.diags if diag.code == TYPE_IMPORT_NOT_FOUND.code]


def _call(tree: ast.Module, callee: str) -> ast.Call:
    """The last call to one callee, as the analysed tree spells it."""
    found = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and ast.unparse(node.func) == callee]
    assert found, f'no call to {callee} in the analysed tree'
    return found[-1]


#: One missing library, used every way a value travels: called, its result's attribute
#: read, an operator applied, handed to a user function and returned from it, joined with
#: a known value in both a conditional expression and an if/else, a method called on it,
#: subscripted, iterated and unpacked
USES_APP = '''"""
@pyne
"""
from pynecore.lib import array, close, plot
import xmiss_absent.tools as tl


def passed(value):
    return value


def handed(x: float) -> float:
    return x


def main():
    a = tl.calc(close)
    b = a.field
    c = b + 1.0
    d = passed(c)
    e = tl.calc(close) if close > 1 else 2.0
    if close > 2:
        f = tl.level
    else:
        f = 3.0
    g = a.scaled(2)
    h = a[1]
    total = 0.0
    for item in tl.items():
        total += item
    left, right = tl.pair()
    k = handed(tl.level)
    values = array.new_float()
    array.push(values, tl.level)
    plot(c + d + e + f + g + h + total + left + right + k)
'''


def __test_a_missing_library_is_reported_once_at_its_import__(tmp_path, monkeypatch):
    """Every use of a missing library adds nothing to the one report at its import"""
    monkeypatch.syspath_prepend(tmp_path)
    app = _write(tmp_path, 'xmiss_uses_app', USES_APP)

    _, table = _analysed(app)

    assert [(diag.code, diag.args) for diag in table.diags] == \
        [(TYPE_IMPORT_NOT_FOUND.code, ('xmiss_absent.tools',))]
    diag = table.diags[0]
    assert diag.message == ('The library `xmiss_absent.tools` was not found, '
                            'so nothing imported from it can be checked.')
    # The range is the module path as the import spells it
    assert (diag.line, diag.col, diag.end_line, diag.end_col) == (5, 7, 5, 25)


#: A missing library's class, the methods a value of it answers, a container merged
#: with what it holds, an overload group handed it, a builtin namespace it is merged
#: over, and a loop over a range it bounds
SHAPES_APP = '''"""
@pyne
"""
from pynecore.core.overload import overload
from pynecore.core.pine_import import shadowed_namespace
from pynecore.core.pine_method import method_call
from pynecore.lib import array, close, plot, ta
from xmiss_absent.shapes import Box
import xmiss_absent.ta as ta__ren____lib
ta__ren__ = shadowed_namespace(ta__ren____lib, ta)


@overload
def pick(x: int) -> int:
    return x


@overload
def pick(x: float) -> float:
    return x


def width(box: Box) -> float:
    return box.right - box.left


def main():
    box = Box.new(1.0, 2.0)
    w = width(box)
    s = method_call('scaled', box, 2.0)
    m = method_call('grow', box, 2.0) + 1
    values = array.new_float()
    array.concat(values, box.items)
    p = pick(box.left)
    t = ta__ren__.sma(close, 3) + ta__ren__.custom(close)
    for i in range(0, box.count):
        w += i
    plot(w + s + m + p + t + array.get(values, 0))
'''


def __test_a_class_and_a_merged_namespace_of_a_missing_library_add_no_report__(
        tmp_path, monkeypatch):
    """A missing library's class, methods and merged namespace add no report either"""
    monkeypatch.syspath_prepend(tmp_path)
    app = _write(tmp_path, 'xmiss_shapes_app', SHAPES_APP)

    _, table = _analysed(app)

    assert [(diag.code, diag.args, diag.line) for diag in table.diags] == [
        (TYPE_IMPORT_NOT_FOUND.code, ('xmiss_absent.shapes',), 8),
        (TYPE_IMPORT_NOT_FOUND.code, ('xmiss_absent.ta',), 9),
    ]


@pytest.mark.parametrize('source', [USES_APP, SHAPES_APP], ids=['uses', 'shapes'])
def __test_the_unchecked_names_leave_no_marker_behind__(tmp_path, monkeypatch, source):
    """What the analysis publishes knows nothing of the unchecked marker"""
    monkeypatch.syspath_prepend(tmp_path)
    app = _write(tmp_path, 'xmiss_marker_app', source)

    tree, table = _analysed(app)

    assert UNKNOWN in {binding.ty for binding in table.bindings['main'].values()}
    bindings = [binding for scope in table.bindings.values() for binding in scope.values()]
    assert all(binding.ty != '!' for binding in bindings)
    assert all(binding.unknown is not None for binding in bindings if binding.ty == UNKNOWN)
    assert '!' not in repr((table.funcs, table.contexts, table.calls, table.groups,
                            table.class_sigs, table.extensions, table.classes))
    assert all(get_ty(node) != '!' and '1:!' not in get_ty(node) for node in ast.walk(tree))


def __test_a_type_error_beside_a_missing_library_is_still_reported__(tmp_path, monkeypatch):
    """A complaint that has nothing to do with the missing library keeps its report"""
    monkeypatch.syspath_prepend(tmp_path)
    app = _write(tmp_path, 'xmiss_error_app', '''"""
@pyne
"""
from pynecore.lib import close, plot
import xmiss_absent.tools as tl


def twice(x: int) -> int:
    return x * 2


def main():
    a = tl.calc(close)
    b = twice("text")
    plot(a + b)
''')

    _, table = _analysed(app)

    assert [(diag.code, diag.args) for diag in table.diags] == [
        (TYPE_IMPORT_NOT_FOUND.code, ('xmiss_absent.tools',)),
        ('E0064', ('twice', 'int', 'x', 'string')),
    ]


#: A library that is found and publishes a function whose result has no type
UNTYPED_LIB = '''"""
@pyne
"""


def helper(x: int):
    return x.nosuch
'''


def __test_an_untyped_value_unrelated_to_the_library_is_still_reported__(tmp_path, monkeypatch):
    """An untyped value inside an expression with an unchecked part is still reported"""
    monkeypatch.syspath_prepend(tmp_path)
    app = _write(tmp_path, 'xmiss_unknown_app', '''"""
@pyne
"""
from pynecore.lib import close, plot
import xmiss_absent.tools as tl
import xmiss_foreign_lib as foreign


def main():
    plot(tl.calc(close) + foreign.helper(3))
''')
    _write(tmp_path, 'xmiss_foreign_lib', UNTYPED_LIB)

    _, table = _analysed(app)

    assert [(diag.code, diag.origin.reason if diag.origin else '') for diag in table.diags] == [
        (TYPE_IMPORT_NOT_FOUND.code, 'missing-library'),
        ('E0014', 'unknown-call'),
    ]


def __test_two_missing_libraries_are_reported_once_each__(tmp_path, monkeypatch):
    """Each missing library is reported at its own import, and only once"""
    monkeypatch.syspath_prepend(tmp_path)
    app = _write(tmp_path, 'xmiss_two_app', '''"""
@pyne
"""
from pynecore.lib import close, plot
import xmiss_absent.tools as tl
from xmiss_other.pkg import helper, level
import xmiss_absent.tools as again


def main():
    plot(tl.calc(close) + helper(close) + level + again.calc(close))
''')

    _, table = _analysed(app)

    assert [(diag.code, diag.args, diag.line, diag.col, diag.end_col)
            for diag in table.diags] == [
        (TYPE_IMPORT_NOT_FOUND.code, ('xmiss_absent.tools',), 5, 7, 25),
        (TYPE_IMPORT_NOT_FOUND.code, ('xmiss_other.pkg',), 6, 5, 20),
    ]


def __test_a_found_library_is_typed_and_not_reported__(tmp_path, monkeypatch):
    """A library the import finds types its calls, and no missing library is reported"""
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'xmiss_found_lib', '''"""
@pyne
"""


def helper(x: int) -> int:
    return x * 2
''')
    app = _write(tmp_path, 'xmiss_found_app', '''"""
@pyne
"""
import xmiss_found_lib as found


def main():
    return found.helper(3)
''')

    tree, table = _analysed(app)

    assert module_found('xmiss_found_lib')
    assert get_ty(_call(tree, 'found.helper')) == INT
    assert table.diags == []


def __test_a_found_library_keeps_its_reports__(tmp_path, monkeypatch):
    """A call into a found library is held to its signature as before"""
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'xm_shaped_lib', FOUND_SHAPED_LIB)
    app = _write(tmp_path, 'xmiss_shaped_found_app', FOUND_SHAPED_APP)

    _, table = _analysed(app)

    assert [(diag.code, diag.args) for diag in table.diags] == [
        ('E0060', ('add', '3')),
        ('E0063', ('add', 'nosuch')),
        ('E0064', ('add', 'int', 'b', 'float')),
        ('E0066', ('a', 'add')),
    ]


#: Locals spelled like a missing library's alias: a parameter, a loop target and an
#: assignment, each holding a value of its own
SHADOWING_APP = '''"""
@pyne
"""
from pynecore.lib import close, plot
import xmiss_absent.tools as tl


def f(tl: int):
    return tl + "x"


def g():
    for tl in range(3):
        x = tl + "y"


def h():
    tl = 2
    return tl + "z"


def main():
    plot(f(1))
    g()
    plot(h())
'''


def __test_a_local_named_like_the_library_is_still_checked__(tmp_path, monkeypatch):
    """A parameter, a loop target or a local of the library's name holds its own value"""
    monkeypatch.syspath_prepend(tmp_path)
    app = _write(tmp_path, 'xmiss_shadow_app', SHADOWING_APP)

    _, table = _analysed(app)

    assert [(diag.code, diag.line) for diag in table.diags] == [
        (TYPE_IMPORT_NOT_FOUND.code, 5),
        ('E0021', 9), ('E0021', 14), ('E0021', 19),
        ('E0014', 23), ('E0014', 25),
    ]


def __test_a_library_in_a_namespace_directory_is_found__(tmp_path, monkeypatch):
    """A module below a directory without ``__init__.py`` is found, not reported"""
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'xmiss_ns/user/helpers', '''"""
@pyne
"""


def helper(x: int) -> int:
    return x * 2
''')
    app = _write(tmp_path, 'xmiss_ns_app', '''"""
@pyne
"""
import xmiss_ns.user.helpers as helpers
from xmiss_ns.user import helpers as same


def main():
    return helpers.helper(3) + same.helper(4)
''')

    tree, table = _analysed(app)

    assert module_found('xmiss_ns.user.helpers')
    assert get_ty(_call(tree, 'helpers.helper')) == INT
    assert table.diags == []


def __test_a_found_library_that_does_not_parse_is_no_missing_library__(tmp_path, monkeypatch):
    """A library that is found but has no interface is reported as one that cannot be used"""
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'xmiss_broken_lib', '''"""
@pyne
"""


def helper(x: int) -> int
    return x * 2
''')
    app = _write(tmp_path, 'xmiss_broken_app', '''"""
@pyne
"""
from xmiss_broken_lib import helper


def main():
    return helper(3) + 1
''')

    tree, table = _analysed(app)

    assert module_found('xmiss_broken_lib')
    assert get_ty(_call(tree, 'helper')) == UNKNOWN
    assert [(diag.code, diag.origin.reason if diag.origin else '') for diag in table.diags] == \
        [('E0074', 'rejected-library')]


def __test_a_missing_library_stops_an_edge_module_at_its_import__(tmp_path, monkeypatch):
    """An edge module importing a missing library is rejected with the import's error"""
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')
    app = _write(tmp_path, 'xmiss_edge_app', '''"""
@pyne edge
"""
from pynecore.lib import close, plot
import lib.xmiss_absent.tools as tl


def main():
    plot(tl.calc(close) * 2.0)
''')

    with pytest.raises(TypeImportNotFoundError) as caught:
        PyneLoader(app.stem, str(app)).source_to_code(app.read_bytes(), str(app))

    assert caught.value.lineno == 5
    assert 'lib.xmiss_absent.tools' in str(caught.value)
