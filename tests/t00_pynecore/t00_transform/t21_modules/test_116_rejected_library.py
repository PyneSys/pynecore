"""
An import of a library that is found but cannot be used, and what the type pass reports for it.

The lookup at the import gets no interface, for a reason of the module's own: its
transform raised an error (one of its own diagnostics as an edge module, Python's
syntax, a refusal of a step), it is no Pyne code, or it closes an import cycle. The
module is reported once, at the import, and everything the import binds is unchecked,
as for a library that is not found. A library that raises an error is reported whether
or not the module uses it, since importing it fails, with the first line of the error:
its code, its place in the library's file and its message. A module that is no Pyne
code, and one that closes a cycle, only once a name the import binds is used.

Through two levels -- A imports B, which imports a broken C -- A sees what B is: an edge
B is rejected by its own report on C, so A reports B, and B's reason names C's error; a
B that is no edge module publishes as before, and A reports nothing at its import.
"""
import ast
import os
import sys
from pathlib import Path

import pytest

from pynecore.core.import_hook import PyneLoader
from pynecore.errorcodes import (
    TYPE_IMPORT_CYCLE, TYPE_IMPORT_REJECTED, TypeDeclaredMismatchError, TypeImportRejectedError,
)
from pynecore.transformers import module_interface
from pynecore.transformers.pine_type_rules import INT, UNKNOWN, get_ty
from pynecore.transformers.pine_type_table import Diag, PineTypeTable
from ...pine_analysis import analyse_module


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
        if name.startswith('xrej_') or name == 'lib' or name.startswith('lib.'):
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


def _call(tree: ast.Module, callee: str) -> ast.Call:
    """The last call to one callee, as the analysed tree spells it."""
    found = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and ast.unparse(node.func) == callee]
    assert found, f'no call to {callee} in the analysed tree'
    return found[-1]


def _codes(table: PineTypeTable) -> list[tuple[str, str]]:
    """The table's diagnostics as (code, origin reason) pairs, in report order."""
    return [(diag.code, diag.origin.reason if diag.origin else '') for diag in table.diags]


def _rejected(table: PineTypeTable) -> list[Diag]:
    """The table's reports of a library that cannot be used."""
    return [diag for diag in table.diags if diag.code == TYPE_IMPORT_REJECTED.code]


#: An edge library one of whose exports breaks a type rule (line 15): an edge module
#: stops on its first diagnostic, so it publishes nothing
BROKEN_LIB = '''"""
@pyne edge
"""
from pynecore.core.pine_export import Exported, export
from pynecore.lib import script

__all__ = ['twice']
twice = Exported()


@script.library('broken')
def main():
    @export
    def twice(x: int) -> int:
        y: int = 'a'
        return x * 2
'''

#: A library that is no valid Python: the parameter list misses its colon
UNPARSABLE_LIB = '''"""
@pyne
"""


def helper(x: int) -> int
    return x * 2
'''

#: A module without the ``@pyne`` marker
PLAIN_LIB = '''def helper(x: int) -> int:
    return x * 2
'''

#: A script using a broken library every way a value travels, beside an error of its own
USES_APP = '''"""
@pyne
"""
from pynecore.lib import close, plot
import xrej_broken_lib as br


def twice(x: int) -> int:
    return x * 2


def main():
    a = br.twice(3)
    b = a.field + 1.0
    c = br.twice(a) if close > 1 else 2.0
    plot(a + b + c + twice('a'))
'''


def __test_a_broken_library_is_reported_once_at_its_import__(tmp_path, monkeypatch):
    """The library's first error rides along, and nothing it gives is checked"""
    monkeypatch.syspath_prepend(tmp_path)
    library = _write(tmp_path, 'xrej_broken_lib', BROKEN_LIB)
    app = _write(tmp_path, 'xrej_uses_app', USES_APP)

    tree, table = _analysed(app)

    reason = (f'E0041 at {library.resolve()}:15:9: '
              f'`y` is declared `int` and assigned `string`')
    assert [(diag.code, diag.args) for diag in table.diags] == [
        (TYPE_IMPORT_REJECTED.code, ('xrej_broken_lib', reason)),
        ('E0064', ('twice', 'int', 'x', 'string')),
    ]
    first = table.diags[0]
    assert (first.line, first.col, first.end_line, first.end_col) == (5, 7, 5, 22)
    assert table.diags[0].message == (
        f'The library `xrej_broken_lib` was found but cannot be used, so nothing imported '
        f'from it can be checked: {reason}.')
    assert table.diags[0].fix == "fix 'xrej_broken_lib' first"
    assert get_ty(_call(tree, 'br.twice')) == UNKNOWN
    assert table.deps == {}


def __test_an_unused_import_of_a_broken_library_is_reported__(tmp_path, monkeypatch):
    """Importing a library that raises fails, so the import is reported even when unused"""
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'xrej_broken_lib', BROKEN_LIB)
    app = _write(tmp_path, 'xrej_unused_app', '''"""
@pyne
"""
import xrej_broken_lib


def main():
    return 1
''')

    _, table = _analysed(app)

    assert _codes(table) == [(TYPE_IMPORT_REJECTED.code, 'rejected-library')]


def __test_a_library_that_does_not_parse_names_its_syntax_error__(tmp_path, monkeypatch):
    """Python's syntax error is the P0022 it stands for, at its place in the library"""
    monkeypatch.syspath_prepend(tmp_path)
    library = _write(tmp_path, 'xrej_unparsable_lib', UNPARSABLE_LIB)
    app = _write(tmp_path, 'xrej_parse_app', '''"""
@pyne
"""
from xrej_unparsable_lib import helper


def main():
    return helper(3) + 1
''')

    tree, table = _analysed(app)

    assert [(diag.code, diag.args, diag.line, diag.col) for diag in table.diags] == [
        (TYPE_IMPORT_REJECTED.code,
         ('xrej_unparsable_lib', f"P0022 at {library}:6:26: expected ':'"), 4, 5)]
    assert get_ty(_call(tree, 'helper')) == UNKNOWN


def __test_a_library_a_step_refuses_names_the_refusal__(tmp_path, monkeypatch):
    """A rule of Pyne code the library breaks is its reason, with its code"""
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'xrej_refused_lib', '''"""
@pyne
"""


def helper(x·y: int) -> int:
    return 2
''')
    app = _write(tmp_path, 'xrej_refused_app', '''"""
@pyne
"""
import xrej_refused_lib as rf


def main():
    return rf.helper(3)
''')

    _, table = _analysed(app)

    [diag] = table.diags
    assert diag.code == TYPE_IMPORT_REJECTED.code
    assert diag.args[1].startswith('P0001 at ')


def __test_a_library_that_is_no_utf8_text_says_so__(tmp_path, monkeypatch):
    """A Pyne module whose bytes do not decode is reported with that reason"""
    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / 'xrej_latin_lib.py').write_bytes(
        b'"""\n@pyne\n"""\n\n\ndef helper(x: int) -> int:\n    return 2  # \xe9\n')
    app = _write(tmp_path, 'xrej_latin_app', '''"""
@pyne
"""
import xrej_latin_lib as la


def main():
    return 1
''')

    _, table = _analysed(app)

    assert [(diag.code, diag.args, diag.line) for diag in table.diags] == [
        (TYPE_IMPORT_REJECTED.code, ('xrej_latin_lib', 'it is not UTF-8 text'), 4)]


@pytest.mark.skipif(sys.platform == 'win32' or os.geteuid() == 0,
                    reason='needs a file its owner cannot read')
def __test_a_library_that_cannot_be_read_says_so__(tmp_path, monkeypatch):
    """A found module whose file cannot be opened is reported, used or not"""
    monkeypatch.syspath_prepend(tmp_path)
    library = _write(tmp_path, 'xrej_locked_lib', UNPARSABLE_LIB)
    app = _write(tmp_path, 'xrej_locked_app', '''"""
@pyne
"""
import xrej_locked_lib


def main():
    return 1
''')
    library.chmod(0)
    try:
        _, table = _analysed(app)
    finally:
        library.chmod(0o644)

    assert [(diag.code, diag.args, diag.line) for diag in table.diags] == [
        (TYPE_IMPORT_REJECTED.code, ('xrej_locked_lib', 'it cannot be read'), 4)]


@pytest.mark.parametrize("body,codes", [
    pytest.param('    return pl.helper(3) + 1', [(TYPE_IMPORT_REJECTED.code, 'rejected-library')],
                 id='used'),
    pytest.param('    return 1', [], id='unused'),
])
def __test_a_module_that_is_no_pyne_code_is_reported_where_it_is_used__(
        tmp_path, monkeypatch, body, codes):
    """Importing plain Python works, so only a use of what it gives is reported"""
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'xrej_plain_lib', PLAIN_LIB)
    app = _write(tmp_path, 'xrej_plain_app', f'''"""
@pyne
"""
import xrej_plain_lib as pl


def main():
{body}
''')

    _, table = _analysed(app)

    assert _codes(table) == codes
    assert [diag.args for diag in _rejected(table)] == \
        [('xrej_plain_lib', 'it is not Pyne code')] * len(codes)


def __test_two_broken_libraries_are_reported_once_each__(tmp_path, monkeypatch):
    """Each library is reported at its first import, whatever else imports it"""
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'xrej_broken_lib', BROKEN_LIB)
    _write(tmp_path, 'xrej_unparsable_lib', UNPARSABLE_LIB)
    app = _write(tmp_path, 'xrej_two_app', '''"""
@pyne
"""
import xrej_broken_lib as br
from xrej_unparsable_lib import helper
import xrej_broken_lib as again


def main():
    return br.twice(1) + helper(2) + again.twice(3)
''')

    _, table = _analysed(app)

    assert [(diag.code, diag.args[0], diag.line) for diag in table.diags] == [
        (TYPE_IMPORT_REJECTED.code, 'xrej_broken_lib', 4),
        (TYPE_IMPORT_REJECTED.code, 'xrej_unparsable_lib', 5),
    ]


def __test_a_clean_library_is_typed_and_not_reported__(tmp_path, monkeypatch):
    """A library that publishes its interface is consulted as before"""
    monkeypatch.syspath_prepend(tmp_path)
    library = _write(tmp_path, 'xrej_clean_lib', BROKEN_LIB.replace("y: int = 'a'", 'y: int = 1'))
    app = _write(tmp_path, 'xrej_clean_app', '''"""
@pyne
"""
import xrej_clean_lib as cl


def main():
    return cl.twice(3)
''')

    tree, table = _analysed(app)

    assert table.diags == []
    assert get_ty(_call(tree, 'cl.twice')) == INT
    assert list(table.deps) == [str(library.resolve())]


def __test_a_broken_library_keeps_its_own_report__(tmp_path):
    """Transformed itself, the library still raises its own first error"""
    library = _write(tmp_path, 'xrej_broken_lib', BROKEN_LIB)

    with pytest.raises(TypeDeclaredMismatchError) as caught:
        PyneLoader(library.stem, str(library)).source_to_code(library.read_bytes(),
                                                               str(library))

    assert caught.value.lineno == 15


def __test_a_broken_library_stops_an_edge_module_at_its_import__(tmp_path, monkeypatch):
    """An edge module importing a broken library is rejected with the import's error"""
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')
    _write(tmp_path, 'lib/xrej_edge/broken', BROKEN_LIB)
    app = _write(tmp_path, 'xrej_edge_app', '''"""
@pyne edge
"""
from pynecore.lib import plot
import lib.xrej_edge.broken as br


def main():
    plot(br.twice(3) * 2.0)
''')

    with pytest.raises(TypeImportRejectedError) as caught:
        PyneLoader(app.stem, str(app)).source_to_code(app.read_bytes(), str(app))

    assert caught.value.lineno == 5
    assert 'lib.xrej_edge.broken' in str(caught.value) and 'E0041 at ' in str(caught.value)


#: An edge library B whose only fault is that it imports the broken C
BETWEEN_LIB = '''"""
@pyne MODE
"""
from pynecore.core.pine_export import Exported, export
from pynecore.lib import script
import lib.xrej_chain.broken as c

__all__ = ['through']
through = Exported()


@script.library('between')
def main():
    @export
    def through(x: int) -> int:
        return c.twice(x) + 1
'''


@pytest.mark.parametrize("mode", [pytest.param('edge', id='edge'),
                                  pytest.param('', id='script')])
def __test_a_library_importing_a_broken_one_is_what_its_importer_sees__(
        tmp_path, monkeypatch, mode):
    """A -> B -> broken C: an edge B is rejected by its report on C, any other B publishes"""
    monkeypatch.syspath_prepend(tmp_path)
    broken = _write(tmp_path, 'lib/xrej_chain/broken', BROKEN_LIB)
    between = _write(tmp_path, 'lib/xrej_chain/between', BETWEEN_LIB.replace(' MODE', f' {mode}'
                                                                              if mode else ''))
    app = _write(tmp_path, 'xrej_chain_app', '''"""
@pyne
"""
import lib.xrej_chain.between as b


def main():
    return b.through(3)
''')

    tree, table = _analysed(app)

    inner = (f'E0041 at {broken.resolve()}:15:9: '
             f'`y` is declared `int` and assigned `string`')
    if mode == 'edge':
        # B's first error is its report on C, which carries C's own
        [diag] = table.diags
        assert diag.args == ('lib.xrej_chain.between', (
            f'E0074 at {between.resolve()}:6:8: The library `lib.xrej_chain.broken` was found '
            f'but cannot be used, so nothing imported from it can be checked: {inner}'))
        assert get_ty(_call(tree, 'b.through')) == UNKNOWN
    else:
        # B publishes its signatures, its own report on C stays its own
        assert table.diags == []
        assert get_ty(_call(tree, 'b.through')) == INT


#: Two modules importing each other, each calling into the other
CYCLE_A = '''"""
@pyne
"""
from xrej_cycle_b import beta


def alpha(x: int) -> int:
    return beta(x) + 1
'''

CYCLE_B = '''"""
@pyne
"""
from xrej_cycle_a import alpha
import xrej_cycle_a as again


def beta(x: int) -> int:
    return alpha(x) + again.alpha(x) + 1
'''


def __test_an_import_cycle_is_reported_once_at_the_import__(tmp_path, monkeypatch):
    """The module reached back into is reported at its first used import, not at each use"""
    monkeypatch.syspath_prepend(tmp_path)
    first = _write(tmp_path, 'xrej_cycle_a', CYCLE_A)
    second = _write(tmp_path, 'xrej_cycle_b', CYCLE_B)
    tables: dict[str, PineTypeTable] = {}
    original = module_interface.build_interface

    def capture(tree, table, path, fingerprint):
        tables[str(Path(path).resolve())] = table
        return original(tree, table, path, fingerprint)

    monkeypatch.setattr(module_interface, 'build_interface', capture)

    tree, table = _analysed(first)

    assert get_ty(_call(tree, 'beta')) == INT
    inner = tables.get(str(second.resolve()))
    if inner is None:
        pytest.fail('the inner transform published nothing')
    assert [(diag.code, diag.args, diag.line, diag.col) for diag in inner.diags] == [
        (TYPE_IMPORT_CYCLE.code, ('xrej_cycle_a',), 4, 5)]
    assert inner.diags[0].fix == \
        f'break the import cycle between {second.resolve()} and {first.resolve()}'
