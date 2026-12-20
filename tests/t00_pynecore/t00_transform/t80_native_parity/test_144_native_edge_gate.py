"""The native edge gate against the Python gate

The port lives in ``rust/crates/pyne-transform/src/edge_gate/``. It is a check, not a
step: it answers a module's diagnostics and no tree, and must answer the very list
``pine_edge_gate.gate_module`` answers -- codes, messages, positions, origins, fixes and
order. The inputs are every source ``test_116_edge_gate`` gates, the edge scripts the
suite holds, and the parity corpus of ``test_137_native_transform`` gated as if it were
edge code, and constructs outside the profile in every place a read can stand. The
native gate declines none of them. The import hook reaches the gate through
``native.edge_gate``, which selects the backend like a step.
"""
import ast
import sys
import textwrap
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest

from pynecore.transformers import native
from pynecore.transformers.pine_edge_gate import gate_module
from pynecore.transformers.pine_type_table import Diag

from ..t50_code_rules import test_116_edge_gate
from .test_137_native_transform import __test_helper_inputs, __test_helper_require_native

def __test_helper_tests_dir() -> Path:
    """The ``tests`` directory, found by name above this file."""
    return next(parent for parent in Path(__file__).resolve().parents if parent.name == 'tests')


def __test_helper_cases(function: Callable[..., Any]) -> list[dict[str, Any]]:
    """The parameter sets a test function's parametrize marks call it with."""
    cases: list[dict[str, Any]] = [{}]
    for mark in getattr(function, 'pytestmark', ()):
        if mark.name != 'parametrize':
            continue
        names, values = mark.args[0], mark.args[1]
        names = [name.strip() for name in names.split(',')] if isinstance(names, str) else list(names)
        rows = []
        for value in values:
            # A ``pytest.param`` carries its values as a tuple, a bare value is the one value
            row = getattr(value, 'values', None)
            if not isinstance(row, tuple):
                row = value if len(names) > 1 else (value,)
            rows.append(dict(zip(names, row)))
        cases = [{**case, **row} for case in cases for row in rows]
    return cases


def __test_helper_strings(path: Path, cases: Callable[[str], list[dict[str, Any]]]) -> set[str]:
    """Every string a test module's code spells.

    Each expression of the module is evaluated without builtins, its names bound to
    the module's string constants, the strings a function assigned before it, and,
    per parametrized case, the function's parameters; what evaluates to a string is
    kept. That is every source the module builds by joining and editing literals.

    :param path: The test module.
    :param cases: The parameter sets of a test function, by its name.
    :return: The strings.
    """
    tree = ast.parse(path.read_text(encoding='utf-8'))
    found: set[str] = set()

    def evaluate(node: ast.expr, scope: dict[str, Any]) -> Any:
        try:
            return eval(compile(ast.Expression(node), str(path), 'eval'), {'__builtins__': {}}, scope)
        except Exception:
            return None

    def harvest(statements: Iterable[ast.stmt], scope: dict[str, Any]) -> None:
        for stmt in statements:
            for node in ast.walk(stmt):
                if isinstance(node, ast.expr):
                    value = evaluate(node, scope)
                    if isinstance(value, str):
                        found.add(value)
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                continue
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                value = evaluate(stmt.value, scope)
                if isinstance(value, str):
                    scope[target.id] = value

    constants: dict[str, Any] = {}
    harvest([stmt for stmt in tree.body if not isinstance(stmt, ast.FunctionDef)], constants)
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            for case in cases(stmt.name):
                harvest(stmt.body, {**constants, **case})
    return found


def __test_helper_parsed(sources: Iterable[str]) -> list[tuple[str, ast.Module]]:
    """The sources that parse, each with its tree, in a stable order."""
    parsed = []
    for source in sorted(sources):
        try:
            parsed.append((source, ast.parse(source)))
        except SyntaxError:
            continue
    return parsed


def __test_helper_compare(tree: ast.Module, source: str) -> tuple[list[Diag], str | None]:
    """The Python gate's list, and what the native gate answered differently.

    :return: The Python diagnostics, and None when the native list is the same, the
        reason the native gate declined, or the first difference.
    """
    from pynecore.transformers import _native

    expected = gate_module(tree, source)
    try:
        actual = _native.edge_gate(tree, source)
    except _native.Unsupported as exc:
        return expected, f'native declined: {exc}'
    if actual == expected:
        return expected, None
    for index, (want, got) in enumerate(zip(expected, actual)):
        if want != got:
            return expected, f'diagnostic {index}: python {want} != native {got}'
    return expected, f'python has {len(expected)} diagnostics, native {len(actual)}'


def __test_native_checks_are_current__():
    """The native edge gate was ported from the Python sources as they are now."""
    __test_helper_require_native()
    from pynecore.transformers import _native

    assert 'EdgeGate' in _native.checks()
    assert native.current_checks() == frozenset(_native.checks())


def __test_every_edge_gate_test_source_gates_alike__():
    """Every source of test_116_edge_gate gets the same diagnostics from both gates."""
    __test_helper_require_native()

    def cases(name: str) -> list[dict[str, Any]]:
        return __test_helper_cases(getattr(test_116_edge_gate, name, None))

    sources = __test_helper_parsed(__test_helper_strings(Path(test_116_edge_gate.__file__), cases))
    problems, diagnostics = [], 0
    for source, tree in sources:
        expected, problem = __test_helper_compare(tree, source)
        diagnostics += len(expected)
        if problem is not None:
            problems.append(f'{source!r}: {problem}')
    assert not problems, problems[:5]
    assert len(sources) >= 450 and diagnostics >= 350, (len(sources), diagnostics)


def __test_the_suite_edge_scripts_gate_alike__():
    """Every ``@pyne edge`` script the suite spells gets the same diagnostics from both gates."""
    __test_helper_require_native()
    scripts: set[str] = set()
    for path in sorted(__test_helper_tests_dir().rglob('test_*.py')):
        if '@pyne edge' in path.read_text(encoding='utf-8'):
            scripts.update(text for text in __test_helper_strings(path, lambda name: [{}])
                           if '@pyne edge' in text)
    problems = []
    sources = __test_helper_parsed(scripts)
    for source, tree in sources:
        problem = __test_helper_compare(tree, source)[1]
        if problem is not None:
            problems.append(f'{source[:200]!r}: {problem}')
    assert not problems, problems[:5]
    assert len(sources) >= 20, len(sources)


def __test_helper_corpus_id(path: Path) -> str:
    tests = __test_helper_tests_dir()
    if path.is_relative_to(tests):
        relative = path.relative_to(tests).with_suffix('')
        return relative.with_name(relative.name.removeprefix('test_')).as_posix()
    return path.relative_to(tests.parent / 'src').with_suffix('').as_posix()


@pytest.mark.parametrize('path', __test_helper_inputs(), ids=__test_helper_corpus_id)
def __test_the_corpus_gates_alike__(path: Path):
    """A module of the parity corpus, gated as edge code, gets the same list from both gates."""
    __test_helper_require_native()
    source = path.read_text(encoding='utf-8')
    problem = __test_helper_compare(ast.parse(source), source)[1]
    assert problem is None, problem


#: Where a read resolves turns on the gate's scope rule, which the port mirrors
__test_helper_SCOPES = [
    pytest.param('class top:\n    open = 1\n    x = open\n', id='class_named_top'),
    pytest.param('@udt\nclass C:\n    a: float = field(default_factory=lambda: 1.0); '
                 'b: float = field(default_factory=lambda: open)\n', id='two_lambdas_on_one_line'),
    pytest.param('def f():\n    global open\n    return open\nopen = 1\n', id='global_declaration'),
    pytest.param('def f():\n    open = 1\n    def g():\n        global open\n        return open\n'
                 '    return g\n', id='global_skips_the_enclosing_local'),
    pytest.param('def f(open):\n    @udt\n    class C:\n        x: float = open\n    return C\n',
                 id='class_in_function_reads_the_parameter'),
    pytest.param('def f(a: open) -> input:\n    return a\n', id='parameter_annotation'),
    pytest.param('from __future__ import annotations\ndef f(a: open) -> input:\n    return a\n',
                 id='postponed_annotation'),
    pytest.param('x = open\ndef g():\n    print(y)\n    global y\n', id='late_global'),
    pytest.param('x = open\ndef g():\n    nonlocal y\n', id='nonlocal_without_a_binding'),
    pytest.param('def f(a, a):\n    return open\n', id='duplicate_parameter'),
    pytest.param('from typing import Protocol, Any\nclass _ProtocolF(Protocol):\n'
                 '    def __call__(self, x: float = open) -> Any: ...\n', id='protocol_shim_default'),
]


@pytest.mark.parametrize('snippet', __test_helper_SCOPES)
def __test_a_read_resolves_alike__(snippet: str):
    """Both gates agree where a builtin-named read resolves."""
    __test_helper_require_native()
    # A ``__future__`` import stays the first statement
    future = snippet.startswith('from __future__')
    head, rest = snippet.split('\n', 1) if future else ('', snippet)
    source = (head + '\n' if future else '') + test_116_edge_gate.HEAD + rest
    assert __test_helper_compare(ast.parse(source), source)[1] is None


@pytest.mark.parametrize('test_function', [
    pytest.param('def __test_x__(a, a):\n    pass\n', id='duplicate_parameter'),
    pytest.param('def __test_x__(a, b):\n    global open\n    open = 1.0\n', id='global_binding'),
])
def __test_the_scope_rule_reads_the_tree__(test_function: str):
    """A test function stripped from the tree has no say in what a read of the rest is."""
    __test_helper_require_native()
    source = test_116_edge_gate.HEAD + 'x = open\n' + test_function
    tree = ast.parse(source)
    tree.body = [stmt for stmt in tree.body
                 if not (isinstance(stmt, ast.FunctionDef) and stmt.name.startswith('__test_'))]
    expected, problem = __test_helper_compare(tree, source)
    assert problem is None, problem
    assert [diag.code for diag in expected] == ['E0002']


#: Statements outside the profile, each binding ``open`` in its own way or not at all
__test_helper_OUTSIDE = [
    'x = [open for open in (1.0,)]', 'x = [(open := v) for v in (1.0,)]',
    'x = {open: 1 for open in (1,)}', 'x = (open for open in (1,))',
    'if (open := 1.0) > 0:\n    pass', 'x = [open := 1.0]', 'global open', 'nonlocal open',
    'del open', 'try:\n    open = 1.0\nexcept ValueError:\n    pass',
    'try:\n    pass\nexcept ValueError as open:\n    pass', 'x = 1\nwith lib as open:\n    pass',
    'match close:\n    case open:\n        pass', 'match close:\n    case [*open]:\n        pass',
    'match close:\n    case {**open}:\n        pass', 'async def open():\n    pass',
    'for open in (1.0,):\n    pass\nelse:\n    pass', 'x = lambda open: open',
    'x = (lambda: (open := 1.0))', 'from math import pi as open', 'import os as open',
    'x = f"{open}"', 'def g(a=(open := 1.0)):\n    return a', 'x = await open',
    'x = yield open', 'raise open', 'assert open, open',
]
if sys.version_info >= (3, 12):
    __test_helper_OUTSIDE += ['type open = float', 'def g[open]():\n    return open',
                              'class K[open]:\n    pass']


def __test_helper_placements(statement: str) -> list[str]:
    """``statement`` at the module, in a function, in a nested function and in a class body,
    each time with reads of ``open`` around it."""
    def nested(text: str) -> str:
        return textwrap.indent(text, '    ')

    reads = 'y = open\n'
    function = 'def main():\n' + nested(reads + statement + '\n' + reads + 'return open\n')
    return [
        reads + statement + '\n' + reads + 'def main():\n    return open\n',
        function,
        'def main():\n    open = 1.0\n    def inner():\n'
        + nested(nested(reads + statement + '\nreturn open\n')) + '    return inner()\n',
        'def main():\n' + nested('@udt\nclass Bar:\n' + nested('mid: float = open\n' + statement
                                                              + '\nlast: float = open\n'))
        + '    return open\n',
    ]


def __test_outside_the_profile_both_gates_read_alike__():
    """Constructs outside the profile, in every place a read stands, gate alike, none declined."""
    __test_helper_require_native()
    sources = __test_helper_parsed(test_116_edge_gate.HEAD + placed
                                   for statement in __test_helper_OUTSIDE
                                   for placed in __test_helper_placements(statement))
    problems, builtin_reads = [], 0
    for source, tree in sources:
        expected, problem = __test_helper_compare(tree, source)
        builtin_reads += [diag.code for diag in expected].count('E0002')
        if problem is not None:
            problems.append(f'{source!r}: {problem}')
    assert not problems, problems[:5]
    assert len(sources) >= 100 and builtin_reads >= 150, (len(sources), builtin_reads)


def __test_a_string_with_a_lone_surrogate_gates_alike__():
    """A string constant Rust cannot hold as text is still a string to the native gate."""
    __test_helper_require_native()
    source = test_116_edge_gate.HEAD + 'x = "\\ud800" "\\N{DIGIT ONE}"\n'
    expected, problem = __test_helper_compare(ast.parse(source), source)
    assert problem is None, problem
    assert [diag.code for diag in expected] == ['E0001']


def __test_helper_patch_python_gate(monkeypatch: pytest.MonkeyPatch) -> tuple[ast.Module, str]:
    """A module with two findings, and the Python gate patched to answer only the first."""
    source = test_116_edge_gate.HEAD + 'x = [1]\ny = {2}\n'

    def first_only(tree: ast.Module, text: str) -> list[Diag]:
        return gate_module(tree, text)[:1]

    monkeypatch.setattr(f'{native.__name__}.gate_module', first_only)
    return ast.parse(source), source


def __test_the_backend_selects_the_gate__(monkeypatch):
    """``native`` answers with the native gate, ``python`` with the Python one, ``verify`` compares."""
    __test_helper_require_native()
    tree, source = __test_helper_patch_python_gate(monkeypatch)
    monkeypatch.setenv('PYNE_AST_BACKEND', 'native')
    assert len(native.edge_gate(tree, source)) == 2
    monkeypatch.setenv('PYNE_AST_BACKEND', 'python')
    assert len(native.edge_gate(tree, source)) == 1
    monkeypatch.setenv('PYNE_AST_BACKEND', 'verify')
    with pytest.raises(native.NativeMismatch, match='EdgeGate'):
        native.edge_gate(tree, source)


def __test_a_stale_gate_port_runs_in_python__(monkeypatch):
    """A gate port whose Python sources changed is out of use: the Python gate answers."""
    __test_helper_require_native()
    tree, source = __test_helper_patch_python_gate(monkeypatch)
    monkeypatch.setattr(native, '_current_checks', None)
    monkeypatch.setattr(native, 'source_digest', lambda module: 'edited')
    monkeypatch.setenv('PYNE_AST_BACKEND', 'native')
    assert native.current_checks() == frozenset()
    assert len(native.edge_gate(tree, source)) == 1
