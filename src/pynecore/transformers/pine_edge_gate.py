"""
The ``@pyne edge`` gate: what a module may contain to be Pine.

An edge module is a promise: everything in it is Pine, so it runs on the fast
path. The promise has two halves and this module keeps the structural one --
the SYNTAX a Pine program can be written with. The other half, that every value has a known Pine type, is what
the type inference reports through its own diagnostics; the gate in the
import hook raises the first one of either kind.

The rules are not written here. The Pyne Edge profile is defined once, in
the PyneIDE's ``pyneide_edge_rules.py``, and ``scripts/edge_rules_collector.py``
extracts it into ``edge_rules.json`` next to this file, versioned by the
spec's own ``EDGE_RULES_VERSION``. This module pins that version: a spec
revision that is not re-extracted fails at import rather than gating against
stale rules. What the data cannot express -- the structural rules: what a
class or an enum may contain, which callee a bare name may be, where a ``lambda`` may
stand, which slice is a prefix unpack, where a builtin-named lib read resolves, how a string literal's escapes
are read from the source text -- is code here, and mirrors the IDE's checker
rule for rule.

Only an ``@pyne edge`` module is gated. PyneCore's own ``@pyne lib`` modules
are the machines behind the lib, written in Python -- ``ta.py`` alone uses
well over a hundred constructs the profile has no place for -- and a profile
that allowed them would allow Python. Their mode word selects the series
semantics of a builtin machine, nothing about this gate.
"""
import ast
import json
import os
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Final

from ..core.errors import Code
from ..errorcodes import (
    EDGE_ASSERT_MESSAGE, EDGE_ATTRIBUTE_ASSIGNMENT, EDGE_CALL, EDGE_CLASS, EDGE_DECORATOR, EDGE_IMPORT,
    EDGE_LAMBDA, EDGE_PYTHON_BUILTIN, EDGE_RESERVED_NAME, EDGE_SUBSCRIPT_ASSIGNMENT, EDGE_SYNTAX,
)
from . import ast_walk
from .factory_fields import FactoryFields
from .pine_type_table import Diag, Unknown

__all__ = ['EDGE_RULES_VERSION', 'DIAG_ENV', 'edge_rules', 'diag_dump_enabled', 'gated', 'gate_module',
           'render_diags']

#: The profile revision this gate was written against. ``edge_rules.json``
#: must carry the same one.
EDGE_RULES_VERSION: Final = '2026.12.2'

#: ``1`` prints every diagnostic of every analysed module to stderr, in any
#: mode -- the coverage meter for hand-written code.
DIAG_ENV: Final = 'PYNE_TYPE_DIAG'

#: Script decorators, spelled ``@script.<name>(...)`` on the lib's ``script``.
SCRIPT_DECORATORS: Final = frozenset({'indicator', 'strategy', 'library'})

#: The two roots a ``script`` chain may hang from.
_LIB_MODULES: Final = ('pynecore.lib', 'pynecore')

#: How a rejected node is named in a message, as the subject of its sentence.
_NODE_LABELS: Final[dict[str, str]] = {
    'AsyncFunctionDef': '`async def`', 'AsyncFor': '`async for`',
    'AsyncWith': '`async with`', 'Await': '`await`',
    'Try': '`try`', 'TryStar': '`try`', 'Raise': '`raise`',
    'With': '`with`', 'Delete': '`del`',
    'Global': '`global`', 'Nonlocal': '`nonlocal`', 'Match': '`match`',
    'Yield': '`yield`', 'YieldFrom': '`yield from`',
    'List': 'A list literal', 'Dict': 'A dict literal',
    'Set': 'A set literal', 'ListComp': 'A list comprehension',
    'SetComp': 'A set comprehension', 'DictComp': 'A dict comprehension',
    'GeneratorExp': 'A generator expression', 'JoinedStr': 'An f-string',
    'NamedExpr': 'A `:=` assignment', 'Starred': 'A starred expression',
    'Slice': 'A slice',
}

#: How a rejected operator is spelled in a message.
_OP_SYMBOLS: Final[dict[str, str]] = {
    'BitOr': '|', 'BitAnd': '&', 'BitXor': '^', 'LShift': '<<',
    'RShift': '>>', 'MatMult': '@', 'Invert': '~', 'Is': 'is',
    'IsNot': 'is not', 'In': 'in', 'NotIn': 'not in',
}

#: Nodes the walk has nothing to check in: contexts and operators, which the
#: node that holds them is judged by
_INERT: Final = (ast.expr_context, ast.boolop, ast.operator, ast.unaryop, ast.cmpop)

#: Where a statement stops binding names in its own scope
_NESTED_SCOPES: Final = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)

#: Expressions with a scope of their own: what they store stays inside
_OWN_SCOPE_EXPRS: Final = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

#: Where a statement's own bindings end: a nested definition or an expression
#: with a scope of its own
_SCOPE_BOUNDARIES: Final = _NESTED_SCOPES + _OWN_SCOPE_EXPRS

_rules: dict[str, Any] | None = None


def edge_rules() -> dict[str, Any]:
    """
    The extracted profile, read once.

    :return: The ``edge_rules.json`` document
    :raises RuntimeError: When the file was extracted from another revision of
                          the spec than this gate was written against
    """
    global _rules
    loaded = _rules
    if loaded is None:
        path = Path(__file__).with_name('edge_rules.json')
        loaded = json.loads(path.read_text(encoding='utf-8'))
        if loaded.get('rules_version') != EDGE_RULES_VERSION:
            raise RuntimeError(
                f'edge_rules.json carries profile {loaded.get("rules_version")!r}, this gate '
                f'is written against {EDGE_RULES_VERSION!r} -- rerun '
                f'scripts/edge_rules_collector.py and revise the gate')
        _rules = loaded
    return loaded


def diag_dump_enabled() -> bool:
    """Whether every module's diagnostics are printed: ``PYNE_TYPE_DIAG=1``."""
    return os.environ.get(DIAG_ENV, '0').strip() == '1'


def gated(pyne_mode: str | None) -> bool:
    """
    Whether a module's mode word puts it under the gate.

    :param pyne_mode: The ``@pyne`` mode word, None for a hand-written script
    :return: True for ``edge``
    """
    return pyne_mode == 'edge'


def render_diags(diags: Iterable[Diag], path: str) -> str:
    """
    The diagnostics as the dump prints them, one per line.

    :param diags: The diagnostics, in report order
    :param path: The module's source path
    :return: The lines, joined
    """
    lines = []
    for diag in diags:
        origin = ''
        if diag.origin is not None:
            origin = f' [{diag.origin.reason}@{diag.origin.line}:{diag.origin.col}'
            origin += f' {diag.origin.detail}]' if diag.origin.detail else ']'
        fix = f' fix: {diag.fix}' if diag.fix else ''
        lines.append(f'{path}:{diag.line}:{diag.col}: {diag.message}{origin}{fix}')
    return '\n'.join(lines)


def gate_module(tree: ast.Module, source: str) -> list[Diag]:
    """
    Every construct of a module the profile does not allow, in source order.

    Runs on the tree AS PARSED -- before any transform, because the transforms
    inject the plumbing (state parameters, security reads, hoisted
    temporaries) that no script wrote and no profile should judge. Each
    finding names the construct and the nearest Pine form; the walk does not
    descend into a rejected construct, so one construct is one finding.

    :param tree: The parsed module
    :param source: The text the tree was parsed from: a string literal's
                   escapes are read from it. Where a name resolves is read from
                   the tree alone, the same on every interpreter
    :return: The findings, as diagnostics with an ``edge-*`` origin
    """
    return _Gate(tree, source).run()


class _Gate:
    """One walk over one module."""

    def __init__(self, tree: ast.Module, source: str):
        rules = edge_rules()
        self.tree = tree
        self.source = source
        self.nodes: frozenset[str] = frozenset(rules['nodes'])
        self.bin_ops: frozenset[str] = frozenset(rules['bin_ops'])
        self.unary_ops: frozenset[str] = frozenset(rules['unary_ops'])
        self.bool_ops: frozenset[str] = frozenset(rules['bool_ops'])
        self.cmp_ops: frozenset[str] = frozenset(rules['cmp_ops'])
        self.import_prefixes: tuple[str, ...] = tuple(rules['import_prefixes'])
        self.from_modules: dict[str, frozenset[str]] = {
            module: frozenset(names) for module, names in rules['from_modules'].items()}
        self.func_decorators: frozenset[tuple[str, str]] = frozenset(
            (module, name) for module, name in rules['func_decorators']
        ) | frozenset((module, name)
                      for module, name in rules['extras'].get('func_decorators', ()))
        self.class_decorators: frozenset[tuple[str, str]] = frozenset(
            (module, name) for module, name in rules['class_decorators'])
        self.enum_bases: frozenset[tuple[str, str]] = frozenset(
            (module, name) for module, name in rules['enum_bases'])
        self.builtin_calls: frozenset[str] = frozenset(rules['builtin_calls'])
        self.string_escapes: frozenset[str] = frozenset(rules['disallowed_string_escapes'])
        #: The source lines as bytes, split where the parser counts lines: the
        #: tree's columns are UTF-8 byte offsets
        self.source_lines: list[bytes] = source.encode('utf-8').splitlines()
        #: Lib name -> what it stands for, for the lib names Python's builtins
        #: would answer here: the collection drops every one a module-wide lib
        #: import binds (the lifter and the normalizer put it there)
        self.lib_builtins: dict[str, str] = dict(rules['lib_builtin_names'])
        extras = rules['extras']
        self.dunder_names: frozenset[str] = frozenset(extras.get('dunder_names', ()))
        self.dunder_patterns: list[re.Pattern[str]] = [
            re.compile(pattern, re.ASCII) for pattern in extras.get('dunder_patterns', ())]
        self.diags: list[Diag] = []
        #: bound name -> (module, original name) for every ``from X import y [as z]``
        self.from_imports: dict[str, tuple[str, str]] = {}
        #: Every name any import binds, allowed or not: a rejected import is
        #: reported once, its uses must not cascade
        self.import_bound: set[str] = set()
        #: Names bound to the lib itself (``lib``) or to its ``script``
        self.lib_names: set[str] = set()
        self.script_names: set[str] = set()
        self.def_names: set[str] = set()
        #: name -> index of the first module statement that binds it by
        #: assignment or definition: a rebound import is not the import
        self.module_bound_at: dict[str, int] = {}
        #: The names the module's statements leave in its namespace, each with
        #: the source position from which it is bound: what an annotation
        #: without a value declares is not among them
        self.module_bound_from: dict[str, tuple[int, int]] = {}
        self.allowed_lambdas: set[int] = set()
        self.allowed_lists: set[int] = set()
        self.allowed_slices: set[int] = set()
        self.allowed_dicts: set[int] = set()
        #: For each enclosing function, innermost last: the function, name ->
        #: index of the body statement that first binds it (-1 for a
        #: parameter), and the index of the body statement being visited. The
        #: bindings are only needed by an attribute store, so they are
        #: collected (``None`` until then) when the first one asks
        self._functions: list[ast.FunctionDef] = []
        self._locals: list[dict[str, int] | None] = []
        self._local_index: list[int] = []
        self._stmt_index = 0
        self._reported: set[int] = set()
        #: The functions, classes and lambdas whose body is being visited,
        #: innermost last: a read resolves through their scopes
        self._scopes: list[ast.FunctionDef | ast.ClassDef | ast.Lambda] = []
        #: ``id()`` of a scope -> its locals and the names it declares ``global``,
        #: collected when the first read asks
        self._scope_names: dict[int, tuple[frozenset[str], frozenset[str]]] = {}
        #: ``id()`` of a class -> the names its body statements visited so far
        #: left in the class namespace
        self._class_bound: dict[int, set[str]] = {}
        #: What the walk does next, last first: it keeps its own stack, so a
        #: module nested as deep as the parser allows is walked whole
        self._todo: list[Callable[[], None]] = []

    def run(self) -> list[Diag]:
        self._collect()
        todo = self._todo
        todo.append(partial(self._visit, self.tree))
        while todo:
            todo.pop()()
        return self.diags

    # --- collection pre-pass ---------------------------------------------

    def _collect(self) -> None:
        # A lib import binds module-wide only where lowering puts it: at module
        # level (the normalizer) or lifted out of a function body it stands in
        # directly (the lifter). Anywhere else it binds in its own scope, which
        # the scope rule answers for. The walk yields a function before its
        # body, so the lifted ones are known when they are reached
        module_wide = {id(stmt) for stmt in self.tree.body}
        # Definitions and imports are statements: no expression is entered
        for node in ast_walk.walk_statements(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.def_names.add(node.name)
                if isinstance(node, ast.FunctionDef):
                    module_wide.update(id(stmt) for stmt in node.body
                                       if isinstance(stmt, ast.ImportFrom)
                                       and _is_lib_module(stmt.module or ''))
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                lib_module = _is_lib_module(module)
                binds_module = id(node) in module_wide
                for alias in node.names:
                    bound = alias.asname or alias.name
                    self.from_imports[bound] = (module, alias.name)
                    self.import_bound.add(bound)
                    if module == 'pynecore' and alias.name == 'lib':
                        self.lib_names.add(bound)
                        if binds_module:
                            self.lib_builtins.pop(bound, None)
                    elif lib_module:
                        if module == 'pynecore.lib' and alias.name == 'script':
                            self.script_names.add(bound)
                        # The lib's own star import binds every lib name -- it
                        # is rejected once, its uses must not cascade
                        if module == 'pynecore.lib' and alias.name == '*':
                            self.lib_builtins.clear()
                        if binds_module:
                            self.lib_builtins.pop(bound, None)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split('.')[0]
                    self.import_bound.add(bound)
                    if alias.asname is not None and alias.name == 'pynecore.lib':
                        self.lib_names.add(alias.asname)
                    if id(node) in module_wide and _is_lib_module(alias.name):
                        # The normalizer reads a lib module by its last part
                        self.lib_builtins.pop(alias.asname or alias.name.rpartition('.')[2], None)
        for index, stmt in enumerate(self.tree.body):
            for name in _stored_names(stmt):
                self.module_bound_at.setdefault(name, index)
        self.module_bound_from = _binding_points(self.tree.body)
        # ``field(default_factory=lambda: ...)`` is the one legitimate lambda:
        # a UDT field's default, which the compiler emits too -- and only
        # there, as the value of a field in a decorated class body (the
        # predicate is the type pass's, so the gate and the typing agree)
        factory = FactoryFields(self.tree)
        for node in ast_walk.walk_statements(self.tree):
            if not isinstance(node, ast.ClassDef) or len(node.decorator_list) != 1 \
                    or not self._decorator_ok(node.decorator_list[0], self.class_decorators):
                continue
            for call in factory.of(node):
                self.allowed_lambdas.add(id(call.keywords[0].value))
        # ``__all__ = ['name', ...]`` at module level is the one legitimate
        # list literal: the library emitter produces it
        for stmt in self.tree.body:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                continue
            target = stmt.targets[0]
            if isinstance(target, ast.Name) and target.id == '__all__' \
                    and isinstance(stmt.value, ast.List) \
                    and all(isinstance(e, ast.Constant) and isinstance(e.value, str)
                            for e in stmt.value.elts):
                self.allowed_lists.add(id(stmt.value))
        # ``a, b = f(...)[:2]`` is the one legitimate slice: the prefix unpack
        # of a call's tuple, which the compiler emits
        for node in ast_walk.walk_statements(self.tree):
            if isinstance(node, ast.Assign):
                prefix = _prefix_unpack_slice(node)
                if prefix is not None:
                    self.allowed_slices.add(id(prefix))
        # ``return {'name': value, ...}`` in the script function's own body is
        # the one legitimate dict literal: the values the script outputs, by name
        for stmt in self.tree.body:
            if not isinstance(stmt, ast.FunctionDef) or not any(
                    self._decorator_ok(decorator, frozenset(), allow_script=True)
                    for decorator in stmt.decorator_list):
                continue
            for result in _own_returns(stmt.body):
                if isinstance(result, ast.Dict) and all(
                        isinstance(key, ast.Constant) and isinstance(key.value, str)
                        for key in result.keys):
                    self.allowed_dicts.add(id(result))

    # --- the walk --------------------------------------------------------

    def _visit(self, node: ast.AST) -> None:
        kind = type(node).__name__
        if isinstance(node, _INERT):
            return
        if isinstance(node, ast.List) and id(node) in self.allowed_lists:
            # Its elements are string constants: only their escapes are left
            for element in node.elts:
                self._check_string(element)
            return
        if isinstance(node, ast.Slice) and id(node) in self.allowed_slices:
            # Its one child is the integer bound
            return
        if isinstance(node, ast.Dict) and id(node) in self.allowed_dicts:
            # Its keys are string constants; the values are ordinary expressions
            steps: list[Callable[[], None]] = []
            for key, value in zip(node.keys, node.values):
                steps += [partial(self._check_string, key), partial(self._visit, value)]
            self._then(steps)
            return
        if kind not in self.nodes and hasattr(node, 'lineno'):
            label = _NODE_LABELS.get(kind, f'`{kind}`')
            self._report(node, 'edge-syntax', EDGE_SYNTAX, (label,),
                         'write it with Pine constructs only')
            return
        if isinstance(node, ast.Module):
            steps = []
            for index, stmt in enumerate(node.body):
                steps += [partial(setattr, self, '_stmt_index', index), partial(self._visit, stmt)]
            self._then(steps)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self._check_import(node)
        elif isinstance(node, ast.FunctionDef):
            self._check_function(node)
            # The body is visited statement by statement, so a store on a
            # name knows whether the name is bound yet
            self._functions.append(node)
            self._locals.append(None)
            self._local_index.append(-1)
            steps = [partial(self._visit, child) for child in ast_walk.iter_child_nodes(node)
                     if not isinstance(child, ast.stmt)]
            steps.append(partial(self._scopes.append, node))
            for index, stmt in enumerate(node.body):
                steps += [partial(self._local_index.__setitem__, -1, index),
                          partial(self._visit, stmt)]
            steps.append(self._leave_function)
            self._then(steps)
            return
        elif isinstance(node, ast.ClassDef):
            self._check_ident(node, node.name)
            if self._is_protocol_shim(node):
                # Only the ellipsis bodies are inert: the signatures still run,
                # and a docstring is a string literal like any other
                steps = []
                for stmt in node.body:
                    if isinstance(stmt, ast.Expr):
                        steps.append(partial(self._check_string, stmt.value))
                    elif isinstance(stmt, ast.FunctionDef):
                        steps.append(partial(self._visit, stmt.args))
                        if stmt.returns is not None:
                            steps.append(partial(self._visit, stmt.returns))
                self._then(steps)
                return
            if self._is_enum(node):
                self._check_enum(node)
            else:
                self._check_class(node)
            self._visit_scope(node, node.body)
            return
        elif isinstance(node, ast.Call):
            if self._builtin_read(node.func) is None:
                self._check_call(node)
        elif isinstance(node, ast.Lambda):
            if id(node) not in self.allowed_lambdas:
                self._report(node, 'edge-lambda', EDGE_LAMBDA, (), 'define a function instead')
                return
            self._visit_scope(node, [node.body])
            return
        elif isinstance(node, ast.Assert):
            # A failed assertion ends the run on every runtime, and a compiled
            # script carries its message verbatim: only a string literal can be
            if node.msg is not None and not (isinstance(node.msg, ast.Constant)
                                             and isinstance(node.msg.value, str)):
                self._report(node.msg, 'edge-assert', EDGE_ASSERT_MESSAGE, (),
                             'write the message as a string literal')
                # The rejected message is one finding; the condition is still read
                self._then([partial(self._visit, node.test)])
                return
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            self._report(node, 'edge-subscript', EDGE_SUBSCRIPT_ASSIGNMENT, (), 'use array.set()')
        elif isinstance(node, ast.Attribute):
            self._check_ident(node, node.attr)
            if isinstance(node.ctx, ast.Store):
                self._check_attribute_store(node)
        elif isinstance(node, ast.Name):
            self._check_ident(node, node.id)
            name = self._builtin_read(node)
            if name is not None:
                self._report(node, 'edge-builtin', EDGE_PYTHON_BUILTIN,
                             (name, self.lib_builtins[name]),
                             f'from pynecore.lib import {name}')
        elif isinstance(node, ast.arg):
            self._check_ident(node, node.arg)
        elif isinstance(node, (ast.BinOp, ast.AugAssign)):
            self._check_op(node, node.op, self.bin_ops)
        elif isinstance(node, ast.UnaryOp):
            self._check_op(node, node.op, self.unary_ops)
        elif isinstance(node, ast.BoolOp):
            self._check_op(node, node.op, self.bool_ops)
        elif isinstance(node, ast.Compare):
            if len(node.ops) > 1:
                self._report(node, 'edge-syntax', EDGE_SYNTAX, ('A chained comparison',),
                             'compare pairwise, joined with and')
            for op in node.ops:
                self._check_op(node, op, self.cmp_ops)
        elif isinstance(node, ast.Constant):
            self._check_string(node)
        elif isinstance(node, (ast.For, ast.While)) and node.orelse:
            self._report(node.orelse[0], 'edge-syntax', EDGE_SYNTAX,
                         ("A loop's `else` clause",), 'put the code after the loop')
        elif isinstance(node, ast.keyword):
            if node.arg is None:
                self._report(node.value, 'edge-syntax', EDGE_SYNTAX, ('Keyword unpacking (`**`)',),
                             'pass the arguments one by one')
            else:
                self._check_ident(node, node.arg)
        self._then([partial(self._visit, child) for child in ast_walk.iter_child_nodes(node)
                    if not isinstance(child, _INERT)])

    def _then(self, steps: list[Callable[[], None]]) -> None:
        """Do ``steps`` next, in order, each one's own steps before the following one."""
        self._todo.extend(reversed(steps))

    def _leave_function(self) -> None:
        self._scopes.pop()
        self._functions.pop()
        self._locals.pop()
        self._local_index.pop()

    # --- structural rules ------------------------------------------------

    def _check_import(self, node: ast.Import | ast.ImportFrom) -> None:
        for alias in node.names:
            self._check_ident(node, alias.asname or alias.name.rpartition('.')[2])
        if isinstance(node, ast.ImportFrom):
            if node.level:
                self._report(node, 'edge-import', EDGE_IMPORT, ('A relative import',),
                             'import from pynecore or lib.*')
                return
            if any(alias.name == '*' for alias in node.names):
                self._report(node, 'edge-import', EDGE_IMPORT, ('A star import',),
                             'import the names one by one')
                return
            module = node.module or ''
            if self._has_allowed_prefix(module):
                return
            allowed = self.from_modules.get(module)
            if allowed is None:
                self._report(node, 'edge-import', EDGE_IMPORT, (f'The module `{module}`',),
                             'import from pynecore or lib.*')
                return
            for alias in node.names:
                if alias.name not in allowed:
                    self._report(node, 'edge-import', EDGE_IMPORT, (f'`{module}.{alias.name}`',),
                                 'import from pynecore or lib.*')
            return
        for alias in node.names:
            if not self._has_allowed_prefix(alias.name):
                self._report(node, 'edge-import', EDGE_IMPORT, (f'The module `{alias.name}`',),
                             'import from pynecore or lib.*')

    def _has_allowed_prefix(self, module: str) -> bool:
        return any(module == prefix or module.startswith(prefix + '.')
                   for prefix in self.import_prefixes)

    def _check_function(self, node: ast.FunctionDef) -> None:
        self._check_ident(node, node.name)
        if _has_special_parameters(node.args):
            self._report(node, 'edge-syntax', EDGE_SYNTAX,
                         ('A `*args`, `**kwargs`, keyword-only or positional-only parameter',),
                         'declare plain positional parameters')
        for decorator in node.decorator_list:
            if not self._decorator_ok(decorator, self.func_decorators, allow_script=True):
                self._report(decorator, 'edge-decorator', EDGE_DECORATOR, (),
                             'remove the decorator')

    def _check_class(self, node: ast.ClassDef) -> None:
        if node.bases or node.keywords:
            self._report(node, 'edge-class', EDGE_CLASS,
                         ('A class cannot have base classes or keywords.',),
                         'remove the base classes')
        decorators = node.decorator_list
        if len(decorators) != 1 or not self._decorator_ok(decorators[0], self.class_decorators):
            self._report(node, 'edge-class', EDGE_CLASS,
                         ('A class needs exactly one `@udt` or `@dataclass` decorator.',),
                         'decorate it with @udt')
        body = node.body
        if body and _is_docstring(body[0]):
            body = body[1:]
        for stmt in body:
            if isinstance(stmt, ast.FunctionDef):
                self._check_member(stmt)
            elif not isinstance(stmt, (ast.AnnAssign, ast.Pass)):
                self._report(stmt, 'edge-class', EDGE_CLASS,
                             ('A class body can hold only annotated fields and methods.',),
                             'declare fields and methods only')

    def _check_member(self, node: ast.FunctionDef) -> None:
        """
        A method in a class body: Pine's ``method m(Type this)`` spelled in the
        class, so it takes no decorator and its receiver first.
        """
        if node.decorator_list:
            self._report(node, 'edge-class', EDGE_CLASS,
                         ('A method in a class body takes no decorator.',),
                         'drop the decorator: a method takes its receiver first')
        elif not (node.args.posonlyargs or node.args.args):
            self._report(node, 'edge-class', EDGE_CLASS,
                         ('A method takes its receiver as its first parameter.',),
                         'take the receiver as the first parameter')

    def _is_enum(self, node: ast.ClassDef) -> bool:
        """
        A Pine ``enum``: a class whose single base is a string enum base of the
        profile, under whatever name it was imported.
        """
        base = node.bases[0] if len(node.bases) == 1 else None
        return isinstance(base, ast.Name) and self.from_imports.get(base.id) in self.enum_bases

    def _check_enum(self, node: ast.ClassDef) -> None:
        """
        An enum declares its members and nothing else: each one is its title,
        a string literal assigned to the member's name.
        """
        if node.keywords or node.decorator_list:
            self._report(node, 'edge-class', EDGE_CLASS,
                         ('An enum takes no decorator and no class keywords.',),
                         'remove the decorator and the keywords')
        body = node.body
        if body and _is_docstring(body[0]):
            body = body[1:]
        for stmt in body:
            if isinstance(stmt, ast.Pass):
                continue
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)):
                self._report(stmt, 'edge-class', EDGE_CLASS,
                             ("An enum body can hold only `member = 'title'` assignments.",),
                             'declare the members only')

    def _is_protocol_shim(self, node: ast.ClassDef) -> bool:
        """
        A library export's signature shim: ``class _ProtocolX(Protocol)`` with
        ellipsis-body method declarations only -- the compiler's typing
        scaffolding, erased at run time.
        """
        base = node.bases[0] if len(node.bases) == 1 else None
        if not isinstance(base, ast.Name) or node.keywords or node.decorator_list \
                or not self._is_typing_protocol(base.id):
            return False
        body = node.body
        if body and _is_docstring(body[0]):
            body = body[1:]
        return bool(body) and all(
            isinstance(stmt, ast.FunctionDef) and stmt.name == '__call__'
            and not stmt.decorator_list and len(stmt.body) == 1
            and _is_ellipsis(stmt.body[0])
            for stmt in body)

    def _check_ident(self, node: ast.AST, name: str) -> None:
        """A double-underscore name is the pipeline's unless the compiler spells it."""
        if not _is_dunder(name) or name in self.dunder_names \
                or any(pattern.match(name) for pattern in self.dunder_patterns) \
                or id(node) in self._reported:
            return
        self._report(node, 'edge-name', EDGE_RESERVED_NAME, (name,), 'rename the identifier')

    def _check_call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute):
            if _attribute_chain(func) is None:
                self._report(func, 'edge-call', EDGE_SYNTAX, ('Calling a computed expression',),
                             'call a defined function or a lib name')
            return
        if not isinstance(func, ast.Name):
            self._report(func, 'edge-call', EDGE_SYNTAX, ('Calling a computed expression',),
                         'call a defined function or a lib name')
            return
        name = func.id
        if name in self.def_names or name in self.import_bound or name in self.builtin_calls:
            return
        self._report(func, 'edge-call', EDGE_CALL, (name, ', '.join(sorted(self.builtin_calls))),
                     'call a defined function, an imported name or a lib name')

    def _visit_scope(self, node: ast.ClassDef | ast.Lambda, body: Sequence[ast.AST]) -> None:
        """
        Visit a class or a lambda: the body in its own scope, the rest -- bases,
        decorators, parameter defaults -- in the enclosing one, where it runs.
        """
        inside = {id(part) for part in body}
        steps = [partial(self._visit, child) for child in ast_walk.iter_child_nodes(node)
                 if not isinstance(child, _INERT) and id(child) not in inside]
        steps.append(partial(self._scopes.append, node))
        # A class body runs statement by statement: its bindings are recorded
        # after each one, so a read knows whether its class binding exists yet
        bound = self._class_bound.setdefault(id(node), set()) \
            if isinstance(node, ast.ClassDef) else None
        for child in body:
            steps.append(partial(self._visit, child))
            if bound is not None and isinstance(child, ast.stmt):
                steps.append(partial(bound.update, _binding_points([child]).keys()))
        steps.append(self._scopes.pop)
        self._then(steps)

    def _builtin_read(self, node: ast.expr) -> str | None:
        """
        The lib name a read resolves to Python's builtin for, None when it does not.

        The gate's own scope rule decides. It reads the tree alone, so every
        interpreter gets the same answer, and where interpreters differ it takes
        the reading that reaches the builtin:

        - A function, a lambda, a class body and a comprehension are scopes. A
          comprehension's bindings, a ``:=`` target among them, stay inside it.
          Decorators, parameter defaults and annotations, the return annotation,
          base classes and class keywords stand in the enclosing scope.
        - An annotation is a read where it stands, whether or not the
          interpreter evaluates it.
        - A scope's locals are its parameters, its type parameters and every
          name it binds itself: a store or ``del`` target, a definition's name,
          an import, an ``except ... as`` name, a ``match`` capture. A name the
          scope declares ``global`` or ``nonlocal`` is no local of it, wherever
          the declaration stands.
        - A read in a function or lambda body is a binding when the name is a
          local of that body or of an enclosing function or lambda; a scope on
          the way that declares it ``global`` sends the read to the module. A
          class scope is seen by its own body only: there a local of the class
          is the binding once a body statement binding it ran, and ahead of that
          the read goes to the module.
        - At the module, a read is the builtin unless a module statement binds
          the name (an annotation without a value binds nothing). The module is
          initialized top to bottom: a read that runs meanwhile -- at module
          level, in a class body there, in a default or a decorator -- sees only
          a binding made ahead of it. A function or lambda body is taken to run
          once the module is initialized, and sees every binding.

        A source Python's compiler rejects -- ``def f(a, a)``, a ``nonlocal``
        without a binding, a declaration after a use -- is read by the same
        rule: compiling reports the error itself.
        """
        if not isinstance(node, ast.Name) or node.id not in self.lib_builtins \
                or not isinstance(node.ctx, ast.Load):
            return None
        name = node.id
        for depth, owner in enumerate(reversed(self._scopes)):
            names = self._scope_names.get(id(owner))
            if names is None:
                names = self._scope_names[id(owner)] = _scope_locals(owner)
            local, declared_global = names
            if isinstance(owner, ast.ClassDef):
                if depth:
                    continue
                if name in declared_global:
                    break
                if name in local:
                    if name in self._class_bound.get(id(owner), ()):
                        return None
                    break
                continue
            if name in declared_global:
                break
            if name in local:
                return None
        bound_from = self.module_bound_from.get(name)
        if bound_from is None:
            return name
        if any(isinstance(owner, (ast.FunctionDef, ast.Lambda)) for owner in self._scopes) \
                or bound_from <= (node.lineno, node.col_offset):
            return None
        return name

    def _check_attribute_store(self, node: ast.Attribute) -> None:
        chain = _attribute_chain(node)
        if chain is None:
            return
        root = chain[0]
        if root not in self.def_names and root not in self.import_bound:
            return
        # A value of that name stands in front of the function or module
        for depth, bound in enumerate(self._locals):
            if bound is None:
                self._locals[depth] = bound = _scope_bound(self._functions[depth])
            if root in bound and bound[root] <= self._local_index[depth]:
                return
        if self.module_bound_at.get(root, len(self.tree.body)) < self._stmt_index:
            return
        self._report(node, 'edge-attr-store', EDGE_ATTRIBUTE_ASSIGNMENT, (root,),
                     'set fields of @udt objects only')

    def _decorator_ok(self, decorator: ast.expr, allowed: frozenset[tuple[str, str]],
                      allow_script: bool = False) -> bool:
        if allow_script and isinstance(decorator, ast.Call):
            # A script decorator configures the script: it is always CALLED
            chain = _attribute_chain(decorator.func)
            if chain is not None:
                if chain[0] in self.lib_names:
                    chain = chain[1:]
                elif chain[0] in self.script_names:
                    chain = ['script', *chain[1:]]
                if len(chain) == 2 and chain[0] == 'script' and chain[1] in SCRIPT_DECORATORS:
                    return True
        if isinstance(decorator, ast.Name):
            return self.from_imports.get(decorator.id) in allowed
        return False

    def _is_typing_protocol(self, name: str) -> bool:
        """
        Whether ``name`` denotes ``typing.Protocol`` at the current statement.

        The binding in effect is the LAST one in source order before the
        statement: a later import, assignment or definition of the same name
        counterfeits the base, whatever an earlier ``from typing import``
        said.
        """
        binding: str | None = None
        for stmt in self.tree.body[:self._stmt_index]:
            if isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if (alias.asname or alias.name) == name:
                        binding = 'protocol' if (stmt.module == 'typing' and not stmt.level
                                                 and alias.name == 'Protocol') else 'other'
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if (alias.asname or alias.name.split('.')[0]) == name:
                        binding = 'other'
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if stmt.name == name:
                    binding = 'other'
            elif name in _stored_names(stmt):
                binding = 'other'
        return binding == 'protocol'

    def _check_op(self, node: ast.AST, op: ast.AST, allowed: frozenset[str]) -> None:
        kind = type(op).__name__
        if kind not in allowed:
            symbol = _OP_SYMBOLS.get(kind, kind)
            self._report(node, 'edge-syntax', EDGE_SYNTAX, (f'The `{symbol}` operator',),
                         'write it with Pine operators only')

    def _check_string(self, node: ast.AST) -> None:
        """
        Report every disallowed escape a string literal is written with, at the
        escape itself: the parsed value no longer shows how a character was
        written, so the source text is read.
        """
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            return
        for line, start, end, text in _string_escapes(self.source_lines, node,
                                                      self.string_escapes):
            label = f'The named Unicode escape `{text}`' if text.startswith('\\N') \
                else f'The escape `{text}`'
            self._report(node, 'edge-syntax', EDGE_SYNTAX, (label,),
                         'write the character itself', at=(line, start, line, end))

    def _report(self, node: ast.AST, reason: str, code: Code, args: tuple[str, ...],
                fix: str, at: tuple[int, int, int, int] | None = None) -> None:
        """
        Record that a node breaks the profile.

        :param node: The offending node; the walk does not descend into it
        :param reason: The machine-readable cause, the diagnostic's origin
        :param code: The registry code of the rule
        :param args: The code's parameters, as the message shows them
        :param fix: The concrete remedy
        :param at: The 1-based line and byte column of the finding's start and
                   end, when it is a part of the node's text rather than all of it
        """
        self._reported.add(id(node))
        if at is not None:
            line, col, end_line, end_col = at
        else:
            line = getattr(node, 'lineno', 0)
            col = getattr(node, 'col_offset', 0)
            # A rejected EXPRESSION covers everything written inside it: the
            # typed half has nothing to add about its parts
            spans = isinstance(node, ast.expr)
            end_line = getattr(node, 'end_lineno', 0) or 0 if spans else 0
            end_col = getattr(node, 'end_col_offset', 0) or 0 if spans else 0
        self.diags.append(Diag(message=code.render(*args), line=line, col=col,
                               origin=Unknown(reason=reason, line=line, col=col,
                                              detail=type(node).__name__),
                               fix=fix, end_line=end_line, end_col=end_col,
                               code=code.code, args=args))


def _own_returns(body: Iterable[ast.stmt]) -> Iterator[ast.expr]:
    """
    The values a function body returns, in source order.

    :param body: The statements of the function
    :return: The value of every ``return`` of the function itself; the ones of
             a definition nested in it are not its own
    """
    pending = list(reversed(list(body)))
    while pending:
        stmt = pending.pop()
        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                yield stmt.value
        elif not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # An ``elif`` chain nests as deep as it is long: the walk keeps its own stack
            pending.extend(reversed([*getattr(stmt, 'body', ()), *getattr(stmt, 'orelse', ())]))


def _stored_names(stmt: ast.stmt) -> set[str]:
    """
    The names a statement binds to VALUES in its own scope.

    A nested definition binds a function or a class, which the definition
    rules answer for, and its body binds elsewhere; a comprehension binds
    inside itself: the walk stops at both.
    """
    out: set[str] = set()
    if isinstance(stmt, _NESTED_SCOPES):
        return out
    for node in ast_walk.iter_descendants(stmt, _SCOPE_BOUNDARIES):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.add(node.id)
    return out


def _binding_points(body: Iterable[ast.stmt]) -> dict[str, tuple[int, int]]:
    """
    The names module- or class-body statements leave in that namespace, each
    with the source position from which the first of them binds it.

    A name is bound once its statement ran -- a loop target once the iterable
    is evaluated, ahead of the loop body. A definition or an import binds its
    name, an annotation without a value binds nothing, and a nested scope -- a
    definition's body, a lambda, a comprehension -- binds inside itself.
    """
    points: dict[str, tuple[int, int]] = {}
    pending: list[tuple[ast.AST, tuple[int, int]]] = [(stmt, _end(stmt)) for stmt in body]
    while pending:
        node, at = pending.pop()
        if isinstance(node, ast.stmt):
            at = _end(node)
        names: Iterable[str] = ()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = (node.name,)
        elif isinstance(node, _OWN_SCOPE_EXPRS) \
                or (isinstance(node, ast.AnnAssign) and node.value is None):
            continue
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names = (node.id,)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.asname or alias.name.split('.')[0] for alias in node.names]
        for name in names:
            if name not in points or at < points[name]:
                points[name] = at
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        loop = node if isinstance(node, (ast.For, ast.AsyncFor)) else None
        for child in ast_walk.iter_child_nodes(node):
            pending.append((child, _end(loop.iter) if loop is not None and child is loop.target
                            else at))
    return points


def _string_escapes(lines: list[bytes], node: ast.Constant,
                    letters: frozenset[str]) -> list[tuple[int, int, int, str]]:
    """
    The escapes a string constant's source writes with one of ``letters``.

    The source text the node spans is lexed again: one or more literals
    (implicit concatenation), with whitespace, line continuations and comments
    between them. A raw literal has no escapes, and an escaped backslash is
    skipped whole, so ``\\\\N`` is no escape.

    :param lines: The source lines as bytes, split where the parser counts lines
    :param node: A constant parsed from string literals
    :param letters: The letters after the backslash to report
    :return: ``(line, start, end, text)`` per escape: the 1-based line, the
             UTF-8 byte columns and the escape as written
    """
    first = node.lineno - 1
    last = (node.end_lineno or node.lineno) - 1
    text = b'\n'.join(lines[first:last + 1])
    stop = len(text) - len(lines[last]) + (node.end_col_offset or 0) if last < len(lines) \
        else len(text)
    wanted = {letter.encode('ascii') for letter in letters}
    found: list[tuple[int, int, int, str]] = []
    i = node.col_offset
    while i < stop:
        char = text[i:i + 1]
        if char == b'#':
            newline = text.find(b'\n', i)
            i = stop if newline < 0 else newline
            continue
        if not char.isalpha() and char not in (b'"', b"'"):
            # Whitespace, a newline or a line continuation between two literals
            i += 1
            continue
        quote = i
        while text[quote:quote + 1].isalpha():
            quote += 1
        raw = b'r' in text[i:quote].lower()
        delimiter = text[quote:quote + 1] * (3 if text[quote:quote + 3] in (b'"""', b"'''") else 1)
        if not delimiter:
            break
        i = quote + len(delimiter)
        while i < stop and not text.startswith(delimiter, i):
            if text[i:i + 1] != b'\\':
                i += 1
                continue
            letter = text[i + 1:i + 2]
            if not raw and letter in wanted:
                end = i + 2
                if letter == b'N' and text[end:end + 1] == b'{':
                    end = text.find(b'}', end) + 1 or end
                line_start = text.rfind(b'\n', 0, i) + 1
                found.append((node.lineno + text.count(b'\n', 0, i), i - line_start,
                              end - line_start, text[i:end].decode('utf-8', 'replace')))
            i += 2
        i += len(delimiter)
    return found


def _end(node: ast.stmt | ast.expr) -> tuple[int, int]:
    """Where a node's source ends."""
    return node.end_lineno or node.lineno, node.end_col_offset or 0


def _scope_bound(node: ast.FunctionDef) -> dict[str, int]:
    """
    Every name a function binds, with the body statement that first binds it.

    A parameter is bound before the body (-1); a stored name is bound from
    its statement on -- a store on it before that is not a store on the value.
    """
    args = node.args
    out = {arg.arg: -1 for arg in args.posonlyargs + args.args + args.kwonlyargs}
    if args.vararg is not None:
        out[args.vararg.arg] = -1
    if args.kwarg is not None:
        out[args.kwarg.arg] = -1
    for index, stmt in enumerate(node.body):
        for name in _stored_names(stmt):
            out.setdefault(name, index)
    return out


def _scope_locals(owner: ast.FunctionDef | ast.ClassDef | ast.Lambda
                  ) -> tuple[frozenset[str], frozenset[str]]:
    """
    A scope's locals and the names it declares ``global``, by the gate's scope rule.

    :param owner: A function, a class or a lambda
    :return: The locals -- the parameters, the type parameters and every name
             its own body binds, less what it declares ``global`` or
             ``nonlocal`` -- and the names it declares ``global``
    """
    bound: set[str] = set()
    declared_global: set[str] = set()
    declared_nonlocal: set[str] = set()
    pending: list[ast.AST]
    if isinstance(owner, ast.ClassDef):
        pending = list(owner.body)
    else:
        args = owner.args
        bound.update(arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                                         args.vararg, args.kwarg) if arg is not None)
        pending = [owner.body] if isinstance(owner, ast.Lambda) else list(owner.body)
    bound.update(param.name for param in getattr(owner, 'type_params', ()))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Its name binds here, and what runs at its definition runs here:
            # decorators, defaults, annotations, base classes
            bound.add(node.name)
            pending.extend(node.decorator_list)
            if isinstance(node, ast.ClassDef):
                pending.extend(node.bases)
                pending.extend(node.keywords)
            else:
                pending.append(node.args)
                if node.returns is not None:
                    pending.append(node.returns)
            continue
        if isinstance(node, ast.Lambda):
            pending.extend(node.args.defaults)
            pending.extend(default for default in node.args.kw_defaults if default is not None)
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        if type(node).__name__ == 'TypeAlias':
            # Its type parameters and its value are a scope of their own; the
            # class exists from Python 3.12 on, so it is matched by name
            pending.append(getattr(node, 'name'))
            continue
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                bound.add(node.id)
        elif isinstance(node, ast.Import):
            bound.update(alias.asname or alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            bound.update(alias.asname or alias.name for alias in node.names if alias.name != '*')
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            if node.name is not None:
                bound.add(node.name)
        elif isinstance(node, ast.MatchMapping):
            if node.rest is not None:
                bound.add(node.rest)
        elif isinstance(node, ast.Global):
            declared_global.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            declared_nonlocal.update(node.names)
        pending.extend(ast_walk.iter_child_nodes(node))
    return frozenset(bound - declared_global - declared_nonlocal), frozenset(declared_global)


def _has_special_parameters(args: ast.arguments) -> bool:
    return bool(args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg)


def _prefix_unpack_slice(stmt: ast.Assign) -> ast.Slice | None:
    """
    The slice of a prefix unpack ``a, b = f(...)[:2]``, None for any other statement.

    The value is a call sliced by a constant, non-negative upper bound with no
    lower bound and no step, and the single tuple target has exactly as many
    elements as that bound, none of them starred.

    :param stmt: The assignment
    :return: Its slice when the assignment is a prefix unpack
    """
    if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Tuple):
        return None
    targets, value = stmt.targets[0].elts, stmt.value
    if not (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Call)
            and isinstance(value.slice, ast.Slice)):
        return None
    bounds = value.slice
    upper = bounds.upper
    if bounds.lower is not None or bounds.step is not None \
            or not isinstance(upper, ast.Constant) or type(upper.value) is not int \
            or upper.value != len(targets) \
            or any(isinstance(target, ast.Starred) for target in targets):
        return None
    return bounds


def _is_docstring(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) \
        and isinstance(stmt.value.value, str)


def _is_lib_module(module: str) -> bool:
    return module == 'pynecore.lib' or module.startswith('pynecore.lib.')


def _is_ellipsis(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) \
        and stmt.value.value is Ellipsis


def _is_dunder(name: str) -> bool:
    """
    Whether an identifier is a double-underscore name: ``__``, at least one
    character, ``__``.

    Every identifier character counts, whatever Unicode's word classes of the
    running interpreter say about a non-ASCII one, so the answer is the same on
    every interpreter. The names the compiler may spell (``dunder_patterns``)
    are matched with ASCII classes for the same reason: none of them holds a
    non-ASCII character.
    """
    return len(name) > 4 and name.startswith('__') and name.endswith('__')


def _attribute_chain(node: ast.expr) -> list[str] | None:
    """``a.b.c`` as ``['a', 'b', 'c']``, None when the chain does not start at a name."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    parts.reverse()
    return parts
