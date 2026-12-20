"""The native type pass against Python on an import of a library that cannot be found.

``test_115_missing_library`` sets out what the type pass reports for a missing library
and how the names it binds stay unchecked. The native port has to answer the same:
the same diagnostics in the same order, with the same ranges, and the same table and
stamps once the unchecked marker is demoted. Every case runs under the native backend
with the type pass answered natively, and under ``verify``, which compares the whole
analysed tree, the table included, with the Python pass.
"""
import ast
import dataclasses
import sys
from pathlib import Path

import pytest

from pynecore.core import import_hook
from pynecore.transformers import module_interface, native
from pynecore.transformers.pine_type_table import Diag, module_table

from ..t21_modules.test_115_missing_library import (
    FOUND_SHAPED_APP, FOUND_SHAPED_LIB, SHADOWING_APP, SHAPES_APP, UNTYPED_LIB, USES_APP,
)
from .test_137_native_transform import __test_helper_require_native

#: A library the import finds
__test_helper_FOUND_LIB = '''"""
@pyne
"""


def helper(x: int) -> int:
    return x * 2
'''

#: A library the import finds that does not parse
__test_helper_BROKEN_LIB = '''"""
@pyne
"""


def helper(x: int) -> int
    return x * 2
'''

#: Case id -> (the libraries written beside the script, by dotted name, the script)
__test_helper_CASES: dict[str, tuple[dict[str, str], str]] = {
    'uses': ({}, USES_APP),
    'shapes': ({}, SHAPES_APP),
    'error-beside': ({}, '''"""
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
'''),
    'two-libraries': ({}, '''"""
@pyne
"""
from pynecore.lib import close, plot
import xmiss_absent.tools as tl
from xmiss_other.pkg import helper, level
import xmiss_absent.tools as again


def main():
    plot(tl.calc(close) + helper(close) + level + again.calc(close))
'''),
    'found': ({'xmiss_found_lib': __test_helper_FOUND_LIB}, '''"""
@pyne
"""
import xmiss_found_lib as found


def main():
    return found.helper(3)
'''),
    'namespace-directory': ({'xmiss_ns.user.helpers': __test_helper_FOUND_LIB}, '''"""
@pyne
"""
import xmiss_ns.user.helpers as helpers
from xmiss_ns.user import helpers as same


def main():
    return helpers.helper(3) + same.helper(4)
'''),
    'shadowing': ({}, SHADOWING_APP),
    'found-shaped': ({'xm_shaped_lib': FOUND_SHAPED_LIB}, FOUND_SHAPED_APP),
    'contexts': ({'xmiss_foreign_lib': UNTYPED_LIB}, '''"""
@pyne
"""
from pynecore.lib import close, plot, ta
import xmiss_absent.tools as tl
import xmiss_foreign_lib as foreign


def pass_on(v):
    return ta.sma(v, 3)


def main():
    a = pass_on(tl.calc(close))
    b = pass_on(foreign.helper(3))
    c = pass_on(close)
    plot(a + b + c)
'''),
    'broken': ({'xmiss_broken_lib': __test_helper_BROKEN_LIB}, '''"""
@pyne
"""
from xmiss_broken_lib import helper


def main():
    return helper(3) + 1
'''),
}


def __test_helper_analyse(tmp_path: Path, monkeypatch, case: str,
                          backend: str) -> tuple[list[Diag], list[tuple[str, object]]]:
    """Analyse one case under one backend.

    :return: The script's diagnostics, and every native answer, by module and steps.
    """
    libraries, source = __test_helper_CASES[case]
    return __test_helper_analyse_case(tmp_path, monkeypatch, libraries, source, backend)


def __test_helper_analyse_case(tmp_path: Path, monkeypatch, libraries: dict[str, str],
                               source: str, backend: str
                               ) -> tuple[list[Diag], list[tuple[str, object]]]:
    """Analyse a script beside its libraries under one backend.

    :param libraries: The libraries written beside the script, by dotted name
    :param source: The script
    :return: The script's diagnostics, the backend's directory taken out of their
             text, and every native answer, by module and steps.
    """
    root = tmp_path / backend
    for dotted, text in libraries.items():
        path = root / f'{dotted.replace(".", "/")}.py'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
    app = root / 'xmiss_parity_app.py'
    app.parent.mkdir(parents=True, exist_ok=True)
    app.write_text(source, encoding='utf-8')
    answers: list[tuple[str, object]] = []
    run = native.run

    def recording(names, tree, ctx, layout=None, table=False):
        answer = run(names, tree, ctx, layout, table)
        answers.append((f'{ctx.path.name}: {"+".join(names)}', answer))
        return answer

    before = set(sys.modules)
    with monkeypatch.context() as patch:
        patch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')
        patch.setenv('PYNE_AST_BACKEND', backend)
        patch.syspath_prepend(str(root))
        patch.setattr(native, 'run', recording)
        module_interface._registry.clear()
        module_interface._analysing.clear()
        try:
            module = ast.parse(source)
            mode = import_hook._module_mode(module)[1]
            analysed = import_hook._analyse_tree(module, source, app.resolve(), mode)
        finally:
            module_interface._registry.clear()
            module_interface._analysing.clear()
            for name in set(sys.modules) - before:
                if __test_helper_written(sys.modules[name], root):
                    del sys.modules[name]
    found = module_table(analysed)
    assert found is not None
    # A library's own error names its file, which lies below the backend's directory
    return [__test_helper_unrooted(diag, root) for diag in found.diags], answers


def __test_helper_written(module: object, root: Path) -> bool:
    """Whether a module was imported from what a case wrote below ``root``."""
    places = [getattr(module, '__file__', None) or '', *(getattr(module, '__path__', None) or ())]
    return any(Path(place).resolve().is_relative_to(root.resolve())
               for place in places if place)


def __test_helper_unrooted(diag: Diag, root: Path) -> Diag:
    """A diagnostic with the backend's directory taken out of its text."""
    def strip(text: str) -> str:
        return text.replace(str(root.resolve()), '<root>').replace(str(root), '<root>')

    return dataclasses.replace(diag, message=strip(diag.message),
                               args=tuple(strip(arg) for arg in diag.args))


@pytest.mark.parametrize('case', list(__test_helper_CASES))
def __test_the_native_pass_reports_a_missing_library_as_python_does__(
        tmp_path, monkeypatch, case):
    """The native type pass answers every case, with Python's diagnostics."""
    __test_helper_require_native()

    expected, _ = __test_helper_analyse(tmp_path, monkeypatch, case, 'python')
    actual, answers = __test_helper_analyse(tmp_path, monkeypatch, case, 'native')

    assert any(where.startswith('xmiss_parity_app.py: ')
               and 'PineType' in where.split(' ')[1].split('+')
               and isinstance(answer, ast.Module) for where, answer in answers)
    assert [where for where, answer in answers if not isinstance(answer, ast.Module)] == []
    assert actual == expected


@pytest.mark.parametrize('case', list(__test_helper_CASES))
def __test_verify_finds_the_native_tree_equal__(tmp_path, monkeypatch, case):
    """Under ``verify`` the native tree, stamps and table equal the Python ones."""
    __test_helper_require_native()

    diags, answers = __test_helper_analyse(tmp_path, monkeypatch, case, 'verify')

    assert any('PineType' in where.split(' ')[1].split('+') for where, _ in answers)
    assert [where for where, answer in answers if not isinstance(answer, ast.Module)] == []
    assert any(diag.code for diag in diags) or case in ('found', 'namespace-directory')
    if case == 'contexts':
        # The two contexts of ``pass_on``, one over the missing library's value and
        # one over an unknown, are one once the marker reads as unknown
        assert [(diag.code, diag.line) for diag in diags] == [('E0073', 5), ('E0014', 15)]
