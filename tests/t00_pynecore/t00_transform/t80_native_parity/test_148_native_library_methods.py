"""The native type pass against Python on a library method called by name.

``test_113_shaped_types_across_modules`` sets out which receivers reach the methods a
library exports: a color for every name its ``Color`` object does not answer itself,
and an na of no type for every name. The native port has to answer the same: the same
diagnostics in the same order, and under ``verify`` the same tree and table.
"""
import ast
import sys
from pathlib import Path

import pytest

from pynecore.core import import_hook
from pynecore.transformers import module_interface, native
from pynecore.transformers.pine_type_table import Diag, module_table

from ..t21_modules.test_113_shaped_types_across_modules import COLOR_METHOD_LIB, NA_METHOD_LIB
from .test_137_native_transform import __test_helper_require_native

#: The script, with ``CALL`` standing for the method call it makes
__test_helper_APP = '''"""
@pyne
"""
from pynecore.core.pine_method import method_call
from pynecore.lib import color, na
import lib.xlm_methods.colors as cl
import lib.xlm_methods.slots as sl

c = color.rgb(10, 20, 30)
v = CALL
'''

#: Case id -> the method call the script makes
__test_helper_CASES: dict[str, str] = {
    'color-exported': "method_call('luma', c)",
    'color-exported-nowhere': "method_call('nosuch', c)",
    'color-own-attribute': "method_call('r', c)",
    'na-exported': "method_call('weigh', na, 2.0)",
    'na-exported-nowhere': "method_call('nosuch', na, 2.0)",
}


def __test_helper_analyse(tmp_path: Path, monkeypatch, case: str,
                          backend: str) -> tuple[list[Diag], list[tuple[str, object]]]:
    """Analyse one case under one backend.

    :return: The script's diagnostics, and every native answer, by module and steps.
    """
    root = tmp_path / backend
    package = root / 'lib' / 'xlm_methods'
    package.mkdir(parents=True)
    (package / 'colors.py').write_text(COLOR_METHOD_LIB, encoding='utf-8')
    (package / 'slots.py').write_text(NA_METHOD_LIB, encoding='utf-8')
    source = __test_helper_APP.replace('CALL', __test_helper_CASES[case])
    app = root / 'xlm_parity_app.py'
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
                if name == 'lib' or name.startswith('lib.'):
                    del sys.modules[name]
    found = module_table(analysed)
    assert found is not None
    return found.diags, answers


@pytest.mark.parametrize('case', list(__test_helper_CASES))
def __test_the_native_pass_reaches_library_methods_as_python_does__(
        tmp_path, monkeypatch, case):
    """The native type pass answers every case, with Python's diagnostics."""
    __test_helper_require_native()

    expected, _ = __test_helper_analyse(tmp_path, monkeypatch, case, 'python')
    actual, answers = __test_helper_analyse(tmp_path, monkeypatch, case, 'native')

    assert any(where.startswith('xlm_parity_app.py: ')
               and 'PineType' in where.split(' ')[1].split('+')
               and isinstance(answer, ast.Module) for where, answer in answers)
    assert [where for where, answer in answers if not isinstance(answer, ast.Module)] == []
    assert actual == expected
    assert [diag.code for diag in actual] == ([] if case.endswith('-exported') else ['E0053'])


@pytest.mark.parametrize('case', list(__test_helper_CASES))
def __test_verify_finds_the_native_tree_equal__(tmp_path, monkeypatch, case):
    """Under ``verify`` the native tree, stamps and table equal the Python ones."""
    __test_helper_require_native()

    _, answers = __test_helper_analyse(tmp_path, monkeypatch, case, 'verify')

    assert any('PineType' in where.split(' ')[1].split('+') for where, _ in answers)
    assert [where for where, answer in answers if not isinstance(answer, ast.Module)] == []
