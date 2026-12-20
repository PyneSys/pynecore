"""The native type pass against Python on an import of a library that cannot be used.

``test_116_rejected_library`` sets out what the type pass reports for a library that is
found but publishes no interface, and how the names it binds stay unchecked. The native
port has to answer the same: the same diagnostics in the same order, with the same
ranges, and under ``verify`` the same tree, stamps and table.
"""
import ast

import pytest

from ..t21_modules.test_116_rejected_library import (
    BETWEEN_LIB, BROKEN_LIB, CYCLE_A, CYCLE_B, PLAIN_LIB, UNPARSABLE_LIB, USES_APP,
)
from .test_137_native_transform import __test_helper_require_native
from .test_147_native_missing_library import __test_helper_analyse_case

#: Case id -> (the libraries written beside the script, by dotted name, the script)
__test_helper_CASES: dict[str, tuple[dict[str, str], str]] = {
    'uses': ({'xrej_broken_lib': BROKEN_LIB}, USES_APP),
    'unused': ({'xrej_broken_lib': BROKEN_LIB}, '''"""
@pyne
"""
import xrej_broken_lib


def main():
    return 1
'''),
    'unparsable-and-plain': ({'xrej_unparsable_lib': UNPARSABLE_LIB,
                              'xrej_plain_lib': PLAIN_LIB}, '''"""
@pyne
"""
from xrej_unparsable_lib import helper
import xrej_plain_lib as pl
import xrej_plain_lib as unused


def main():
    return helper(3) + pl.helper(2)
'''),
    'chain-edge': ({'lib.xrej_chain.broken': BROKEN_LIB,
                    'lib.xrej_chain.between': BETWEEN_LIB.replace(' MODE', ' edge')}, '''"""
@pyne
"""
import lib.xrej_chain.between as b


def main():
    return b.through(3)
'''),
    # B, analysed for the script, reaches back into it: B reports the script, at its
    # import, and the script gets B's signatures
    'cycle': ({'xrej_cycle_b': CYCLE_B.replace('xrej_cycle_a', 'xmiss_parity_app')}, CYCLE_A),
}


@pytest.mark.parametrize('case', list(__test_helper_CASES))
def __test_the_native_pass_reports_a_rejected_library_as_python_does__(
        tmp_path, monkeypatch, case):
    """The native type pass answers every case, with Python's diagnostics."""
    __test_helper_require_native()
    libraries, source = __test_helper_CASES[case]

    expected, _ = __test_helper_analyse_case(tmp_path, monkeypatch, libraries, source, 'python')
    actual, answers = __test_helper_analyse_case(tmp_path, monkeypatch, libraries, source,
                                                 'native')

    assert any(where.startswith('xmiss_parity_app.py: ')
               and 'PineType' in where.split(' ')[1].split('+')
               and isinstance(answer, ast.Module) for where, answer in answers)
    assert [where for where, answer in answers if not isinstance(answer, ast.Module)] == []
    assert actual == expected
    assert [diag.code for diag in actual][:1] == (
        [] if case == 'cycle' else ['E0074'])


@pytest.mark.parametrize('case', list(__test_helper_CASES))
def __test_verify_finds_the_native_tree_equal__(tmp_path, monkeypatch, case):
    """Under ``verify`` the native tree, stamps and table equal the Python ones."""
    __test_helper_require_native()
    libraries, source = __test_helper_CASES[case]

    _, answers = __test_helper_analyse_case(tmp_path, monkeypatch, libraries, source, 'verify')

    assert any('PineType' in where.split(' ')[1].split('+') for where, _ in answers)
    assert [where for where, answer in answers if not isinstance(answer, ast.Module)] == []
