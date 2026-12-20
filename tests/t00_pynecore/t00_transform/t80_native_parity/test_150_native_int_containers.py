"""The native type pass against Python on containers of ints under float declarations.

``test_118_shaped_checks`` sets out the rule: an int array, an int matrix and a map of
ints stand where the same container of floats is declared, and nothing fits the other
way. The native port has to answer the same: the same diagnostics in the same order,
and under ``verify`` the same tree and table.
"""
import ast
from pathlib import Path

from pynecore.core import import_hook
from pynecore.transformers import module_interface, native
from pynecore.transformers.pine_type_table import Diag, module_table

from ..t40_type_inference.test_118_shaped_checks import INT_CONTAINERS, UDT_SETUP
from .test_137_native_transform import __test_helper_require_native

#: The script: the shared cases as a Pyne module
__test_helper_APP = ('"""\n@pyne\n"""\n' + UDT_SETUP
                     + 'from pynecore.types import Matrix\n' + INT_CONTAINERS)


def __test_helper_analyse(tmp_path: Path, monkeypatch,
                          backend: str) -> tuple[list[Diag], list[tuple[str, object]]]:
    """Analyse the script under one backend.

    :return: The script's diagnostics, and every native answer, by its steps.
    """
    app = tmp_path / backend / 'int_containers_app.py'
    app.parent.mkdir(parents=True)
    app.write_text(__test_helper_APP, encoding='utf-8')
    answers: list[tuple[str, object]] = []
    run = native.run

    def recording(names, tree, ctx, layout=None, table=False):
        answer = run(names, tree, ctx, layout, table)
        answers.append(('+'.join(names), answer))
        return answer

    with monkeypatch.context() as patch:
        patch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')
        patch.setenv('PYNE_AST_BACKEND', backend)
        patch.setattr(native, 'run', recording)
        module_interface._registry.clear()
        module_interface._analysing.clear()
        try:
            module = ast.parse(__test_helper_APP)
            mode = import_hook._module_mode(module)[1]
            analysed = import_hook._analyse_tree(module, __test_helper_APP, app.resolve(), mode)
        finally:
            module_interface._registry.clear()
            module_interface._analysing.clear()
    found = module_table(analysed)
    assert found is not None
    return found.diags, answers


def __test_the_native_pass_fits_int_containers_as_python_does__(tmp_path, monkeypatch):
    """The native type pass reports the four misfits Python reports, and no int container."""
    __test_helper_require_native()

    expected, _ = __test_helper_analyse(tmp_path, monkeypatch, 'python')
    actual, answers = __test_helper_analyse(tmp_path, monkeypatch, 'native')

    assert any('PineType' in steps.split('+') and isinstance(answer, ast.Module)
               for steps, answer in answers)
    assert [steps for steps, answer in answers if not isinstance(answer, ast.Module)] == []
    assert actual == expected
    assert [diag.code for diag in actual] == ['E0064', 'E0064', 'E0064', 'E0041']


def __test_verify_finds_the_native_tree_equal__(tmp_path, monkeypatch):
    """Under ``verify`` the native tree, stamps and table equal the Python ones."""
    __test_helper_require_native()

    _, answers = __test_helper_analyse(tmp_path, monkeypatch, 'verify')

    assert any('PineType' in steps.split('+') for steps, _ in answers)
    assert [steps for steps, answer in answers if not isinstance(answer, ast.Module)] == []
