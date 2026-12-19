"""
Which ``request.security`` calls TradingView knows of before the first bar.

TradingView decides it from where a call stands, not from whether it runs.
MEASURED (CAPITALCOM:EURUSD 30, 2026-12-09, chart-feed calls with
``calc_bars_count = 42`` and "240" calls plotting their ``bar_index``):

- A GUARD is what stands between a call and its unconditional execution in its
  function: an ``if`` / ``else``, a ternary, a ``switch``, the later operands of
  ``and`` / ``or``, a loop. A guard is SERIES when its condition is series
  (``close > 0``, ``barstate.islast``, ``on and close > 0``), and every loop is
  one; it is SIMPLE when its condition is an input or simple value
  (``on = input.bool(...)``, ``timeframe.isintraday``); ``if true`` is no guard.
  A path from the script entry to a call, through function and method calls,
  has the guards of every construct enclosing it along the way.
- A call is STATIC when some path to it has no guard at all, or at least one
  series guard (simple guards beside it do not matter, in any nesting order and
  whether they hold or not). Its request is registered before the first bar,
  and a static chart-feed ``calc_bars_count`` limits the whole script, even
  when the call never runs.
- A call is DYNAMIC when every path to it has simple guards only. It registers
  nothing: when it runs, it reads its feed as it is, and it creates the feed
  with its own request only when nothing did before it.
- A call in a function nothing calls, or in a method overload or an
  instantiation no call binds to, is neither.

This module walks a module from its entries (:class:`ReachWalker`) and gives
every ``request.security`` and ``request.security_lower_tf`` call the PATH STATES
it is reached with (a lower-timeframe call's count widens its feed by the same
rules, INFERRED from the higher-timeframe measurements; it never limits the
script):
:data:`PLAIN` (no guard), :data:`SIMPLE_ONLY` (simple guards only) and
:data:`SERIES_GUARDED`; a call is static when one of them is not
:data:`SIMPLE_ONLY` (:func:`is_static`).

A guard's qualifier is decided with the Pine qualifier rules of
:mod:`~pynecore.transformers.pine_qualifier`, over the Pyne tree as the security
step sees it. What the rules cannot decide is series: an object field, a history
or collection read, a call of anything but a lib function, a Python builtin or a
script function returning one simple expression, a name bound more than once.
A name bound once takes the qualifier of its value, a persistent one too:
MEASURED (TV probes R4, R4b, R4c), ``var bool s = on`` or ``varip bool s = on``
never reassigned makes ``if s`` a simple guard; a ``var`` reassigned anywhere is
bound twice, so series.
A simple guard taken for series makes a dynamic call static, which limits the
script where TradingView runs it whole; the opposite error would run more bars
than TradingView. Either is a whole-chart difference, and the series rules
follow Pine's own: a value Pine cannot prove simple IS series there.

Which function a call reaches is decided the other way round: a call whose
target the walk cannot prove is not followed. A method call dispatched on a
receiver that may be a builtin object (``core.pine_method.method_call`` hands an
array, a map, a drawing to the lib method of its name) is followed only on a
receiver of a known scalar kind, and a call of an overloaded function only to
the one overload its argument kinds select. TradingView measurably leaves a
method alone that only an array reaches, and an overload no call selects (TV
probes p11, p12).
"""
import ast
from collections.abc import Callable, Iterator
from typing import Final, TypeAlias

from . import ast_walk
from .lib_registry import lib_types
from .pine_qualifier import (CONST, SERIES, SIMPLE, builtin_call_qualifier, lib_call_qualifier,
                             lib_value_qualifier)
from .pine_type_rules import METHOD_NAMESPACES
from .python_names import is_stdlib
from .script_entry import is_script_entry
from .security_calls import is_security_call, is_security_lower_tf_call
from .security_instantiation import instance_origin

__all__ = [
    'PLAIN', 'SIMPLE_ONLY', 'SERIES_GUARDED', 'is_static', 'combine', 'ReachWalker',
    'library_names', 'is_library_entry', 'def_lists', 'reads_series_lib_value',
]

Func: TypeAlias = ast.FunctionDef | ast.AsyncFunctionDef

#: A path with no guard
PLAIN: Final = 0
#: A path whose guards are all simple
SIMPLE_ONLY: Final = 1
#: A path with at least one series guard
SERIES_GUARDED: Final = 2

#: The scalar kinds a value can be told by (see :meth:`ReachWalker.kind`)
_SCALAR_KINDS: Final = frozenset({'int', 'float', 'bool', 'string', 'color'})

#: Registry type codes by the kind they name
_TY_KINDS: Final = {'i': 'int', 'f': 'float', 'b': 'bool', 's': 'string', 'c': 'color'}

#: Annotation names by the kind they name
_ANNOTATION_KINDS: Final = {
    'int': 'int', 'float': 'float', 'bool': 'bool', 'str': 'string', 'Color': 'color',
    'color': 'color',
}

#: Annotation heads that wrap the annotated type
_WRAPPERS: Final = frozenset({'Series', 'Simple', 'Const', 'Persistent', 'IBPersistent'})

#: The ``(parameter, argument)`` kinds Pine converts between when it binds an overload
_WIDENING: Final = frozenset({('float', 'int')})

#: Python builtins that convert to a kind
_BUILTIN_KINDS: Final = {'int': 'int', 'float': 'float', 'bool': 'bool', 'str': 'string'}


def combine(state: int, guard: int) -> int:
    """The state of a path that goes on under one more guard (the stronger one)."""
    return max(state, guard)


def is_static(states: set[int] | frozenset[int]) -> bool:
    """Whether a call reached with ``states`` is registered before the first bar."""
    return PLAIN in states or SERIES_GUARDED in states


def def_lists(body: list[ast.stmt]) -> dict[str, list[Func]]:
    """Every function a statement list defines, by name, overloads in order."""
    defs: dict[str, list[Func]] = {}
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.setdefault(stmt.name, []).append(stmt)
    return defs


def library_names(module: ast.Module) -> set[str]:
    """The names the module's top-level imports of a script library bind.

    A script library is any imported module that is neither part of PyneCore nor
    of the standard library: a Pine library compiled to Pyne
    (``import lib.tv.ta.v7 as ta``) or a hand-written one.

    :param module: The module
    :return: Every name such an ``import`` or ``from ... import`` binds
    """
    names: set[str] = set()
    for stmt in module.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root = alias.name.split('.')[0]
                if root != 'pynecore' and not is_stdlib(root):
                    names.add(alias.asname or root)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module and not stmt.level:
            root = stmt.module.split('.')[0]
            if root != 'pynecore' and not is_stdlib(root):
                names.update(alias.asname or alias.name for alias in stmt.names)
    return names


def is_library_entry(func: Func) -> bool:
    """Whether a script entry is a library's (``@script.library``)."""
    for dec in func.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute) and target.attr == 'library':
            return True
    return False


def _imported_names(module: ast.Module) -> set[str]:
    """The names the module's top-level imports bind."""
    names: set[str] = set()
    for stmt in module.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                names.add(alias.asname or alias.name.split('.')[0])
    return names


def _lib_key(node: ast.expr) -> str | None:
    """The registry key a ``lib.a.b`` chain names, None for anything else."""
    path: list[str] = []
    while isinstance(node, ast.Attribute):
        path.append(node.attr)
        node = node.value
    if not path or not isinstance(node, ast.Name) or node.id != 'lib':
        return None
    return '.'.join(reversed(path))


def reads_series_lib_value(node: ast.expr) -> bool:
    """Whether an expression reads a lib value the registry qualifies series
    (``lib.close``, ``lib.bar_index``), anywhere in it."""
    names = lib_types()
    for sub in ast_walk.walk(node):
        if isinstance(sub, ast.Attribute):
            key = _lib_key(sub)
            entry = names.get(key) if key is not None else None
            if (entry is not None and entry.get('kind') == 'value'
                    and lib_value_qualifier(key, entry['ty']) == SERIES):
                return True
    return False


def _head(node: ast.expr) -> str:
    """The name a subscript head or an annotation spells, ``''`` for anything else."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ''


def _annotation_kind(node: ast.expr | None) -> str | None:
    """The kind an annotation names, None for none or one it does not tell."""
    if node is None or isinstance(node, ast.Constant):
        return None
    if isinstance(node, ast.Subscript):
        if _head(node.value) in _WRAPPERS:
            return _annotation_kind(node.slice)
        return 'object'
    head = _head(node)
    return _ANNOTATION_KINDS.get(head, 'object') if head else None


def _annotation_bound(node: ast.expr | None) -> int:
    """The strongest qualifier an annotation lets a parameter take."""
    while isinstance(node, ast.Subscript):
        head = _head(node.value)
        if head == 'Const':
            return CONST
        if head == 'Simple':
            return SIMPLE
        node = node.slice
    return SERIES


def _ret_kind(code: object) -> str | None:
    """The kind of a registry type code."""
    if not isinstance(code, str):
        return None
    if code.startswith('o'):
        return 'object'
    return _TY_KINDS.get(code)


def _is_method_def(func: Func) -> bool:
    """Whether a function is declared a Pine method (``@method``)."""
    for decorator in func.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if _head(target) == 'method':
            return True
    return False


def _is_namespace(func: ast.Attribute, imported: set[str]) -> bool:
    """Whether an attribute call reads its function off a namespace, not a value.

    ``lib.ta.sma(...)`` calls the lib's ``ta.sma``, never a script method named
    ``sma``. A ``lib`` chain is a namespace when the whole callee path is a lib
    name (``lib.strategy.closedtrades.profit``, whose receiver is a value too) or
    when the receiver is not a value the lib registry lists (``lib.close``,
    ``lib.syminfo.tickerid`` are). Any other chain is rooted at an imported module
    (a library) when its root is imported, a value otherwise.
    """
    path: list[str] = []
    node = func.value
    while isinstance(node, ast.Attribute):
        path.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return False
    if node.id == 'lib':
        receiver = '.'.join(reversed(path))
        names = lib_types()
        entry = names.get(receiver)
        return (f'{receiver}.{func.attr}' in names
                or entry is None or entry.get('kind') != 'value')
    return node.id in imported


def _library_link(call: ast.Call, libraries: set[str]) -> tuple[str, str] | None:
    """The library function a call reads off a library binding, as ``(binding, path)``.

    ``el.f(...)`` as ``('el', 'f')`` and ``method_call(el.f, ...)`` the same; a
    function imported by name is resolved by :meth:`ReachWalker._call` after the
    module's own functions, which shadow it.
    """
    func = call.func
    if (isinstance(func, ast.Name) and func.id == 'method_call' and call.args
            and isinstance(call.args[0], ast.Attribute)):
        func = call.args[0]
    if not isinstance(func, ast.Attribute):
        return None
    path: list[str] = []
    while isinstance(func, ast.Attribute):
        path.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name) or func.id not in libraries:
        return None
    return func.id, '.'.join(reversed(path))


def _own_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """``node`` and every node under it, without the bodies of nested definitions."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        for child in ast_walk.iter_child_nodes(current):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                  ast.Lambda)):
                yield child
                continue
            stack.append(child)


class _Bindings:
    """The names a function body (or a module) binds, and how.

    ``values[name]`` holds one entry per binding: the bound expression and its
    annotation for an assignment, a persistent one (a Pine ``var`` / ``varip``)
    included, None for any other binding (an augmented assignment, a loop
    target, an unpacking, an import).
    ``defs`` and ``classes`` are the functions and classes it defines.
    """

    __slots__ = ('values', 'defs', 'classes')

    def __init__(self, body: list[ast.stmt]):
        self.values: dict[str, list[tuple[ast.expr, ast.expr | None] | None]] = {}
        self.defs: set[str] = set()
        self.classes: set[str] = set()
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Its own body is a scope of its own
                self._bind(stmt)
                continue
            for node in _own_nodes(stmt):
                self._bind(node)

    def _add(self, target: ast.expr, value: tuple[ast.expr, ast.expr | None] | None) -> None:
        if isinstance(target, ast.Name):
            self.values.setdefault(target.id, []).append(value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self._add(element, None)
        elif isinstance(target, ast.Starred):
            self._add(target.value, None)

    def _bind(self, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.defs.add(node.name)
        elif isinstance(node, ast.ClassDef):
            self.classes.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                self._add(target, (node.value, None) if len(node.targets) == 1 else None)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self._add(node.target, (node.value, node.annotation))
        elif isinstance(node, ast.NamedExpr):
            self._add(node.target, (node.value, None))
        elif isinstance(node, (ast.AugAssign, ast.For, ast.AsyncFor)):
            self._add(node.target, None)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            self._add(node.optional_vars, None)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                self.values.setdefault(alias.asname or alias.name.split('.')[0], []).append(None)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                self.values.setdefault(name, []).extend((None, None))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            self.values.setdefault(node.name, []).append(None)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            self.values.setdefault(node.name, []).append(None)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            self.values.setdefault(node.rest, []).append(None)


class _Frame:
    """One walked function: its definition, what its parameters hold, its enclosing frame."""

    __slots__ = ('func', 'params', 'parent', 'key')

    def __init__(self, func: Func, params: dict[str, tuple[int, str | None]],
                 parent: '_Frame | None'):
        self.func = func
        #: Per parameter, its qualifier and kind in this walk
        self.params = params
        self.parent = parent
        self.key: tuple = (id(func), tuple(sorted(params.items())),
                           None if parent is None else parent.key)


class _Scope:
    """The functions a body defines, and the frame the body belongs to (None: the module)."""

    __slots__ = ('defs', 'frame')

    def __init__(self, defs: dict[str, list[Func]], frame: _Frame | None):
        self.defs = defs
        self.frame = frame


class ReachWalker:
    """Walk a module from its entries, or a library from its functions.

    :attr:`~ReachWalker.calls` gets the path states of every ``request.security``
    call reached, by id of the call node; :attr:`~ReachWalker.links` the path states of every
    library function reached, by ``(binding, attribute path)``: ``el.f(...)`` as
    ``('el', 'f')``, a function imported by name, ``f(...)``, as ``('f', '')``,
    and ``method_call(el.f, ...)`` like ``el.f(...)``.

    :param module: The module, before any of its functions is lowered
    """

    def __init__(self, module: ast.Module):
        self.module = module
        self.imported = _imported_names(module)
        self.libraries = library_names(module)
        self.module_bindings = _Bindings(module.body)
        self.module_scope = _Scope(def_lists(module.body), None)
        self.calls: dict[int, set[int]] = {}
        self.links: dict[tuple[str, str], set[int]] = {}
        self._bindings: dict[int, _Bindings] = {}
        self._visited: set[tuple[tuple, int]] = set()
        self._pending: list[tuple[_Frame, list[_Scope], int]] = []
        self._visiting: set[tuple[tuple | None, str]] = set()
        self._settled: dict[tuple[tuple | None, str], int | str | None] = {}
        self._cycle_cuts = 0

    # --- Starts ---

    def entries(self) -> list[Func]:
        """The module's script entries."""
        return [func for funcs in self.module_scope.defs.values() for func in funcs
                if is_script_entry(func)]

    def entry_frame(self, entry: Func) -> _Frame:
        """The frame a script entry runs in: the runner calls it on every bar with
        its parameter defaults, the script's inputs."""
        args = entry.args
        positional = [*args.posonlyargs, *args.args]
        defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults))
        defaults += args.defaults
        params: dict[str, tuple[int, str | None]] = {}
        for arg, default in [*zip(positional, defaults), *zip(args.kwonlyargs, args.kw_defaults)]:
            annotated = _annotation_kind(arg.annotation)
            params[arg.arg] = ((SIMPLE, annotated) if default is None
                               else (self.qual(default, None), annotated or self.kind(default, None)))
        return _Frame(entry, params, None)

    def walk_entry(self, entry: Func) -> None:
        """Walk from a script entry, unguarded."""
        self._walk(self.entry_frame(entry), [self.module_scope], PLAIN)

    def walk_root(self, func: Func, outer: list[_Scope], parent: _Frame | None) -> None:
        """Walk from a library function as the importing script calls it, unguarded.

        The arguments are the script's, unknown here: a parameter is as strong
        as its annotation lets it be, of the kind its annotation names.

        :param func: The function
        :param outer: The scopes enclosing it, innermost first
        :param parent: The frame of the function defining it, None at module level
        """
        args = func.args
        params = {arg.arg: (_annotation_bound(arg.annotation), _annotation_kind(arg.annotation))
                  for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
        self._walk(_Frame(func, params, parent), outer, PLAIN)

    def library_roots(self) -> list[tuple[Func, list[_Scope], _Frame | None]]:
        """The functions a library exports, each with its enclosing scopes and frame.

        A function the library entry defines, named as the script calls it
        (``el.f``), and one at module level.
        """
        roots: list[tuple[Func, list[_Scope], _Frame | None]] = []
        for entry in self.entries():
            frame = self.entry_frame(entry)
            scope = _Scope(def_lists(entry.body), frame)
            roots.extend((func, [scope, self.module_scope], frame)
                         for funcs in scope.defs.values() for func in funcs)
        roots.extend((func, [self.module_scope], None)
                     for funcs in self.module_scope.defs.values() for func in funcs
                     if not is_script_entry(func))
        return roots

    def reset(self) -> None:
        """Forget what the walks so far found, to walk from another start."""
        self.calls = {}
        self.links = {}
        self._visited = set()

    def _walk(self, frame: _Frame, outer: list[_Scope], state: int) -> None:
        self._pending.append((frame, outer, state))
        while self._pending:
            current, scopes, current_state = self._pending.pop()
            if (current.key, current_state) in self._visited:
                continue
            self._visited.add((current.key, current_state))
            own = [_Scope(def_lists(current.func.body), current), *scopes]
            self._body(current.func.body, current, own, current_state)

    # --- Statements ---

    def _body(self, body: list[ast.stmt], frame: _Frame, scopes: list[_Scope],
              state: int) -> None:
        for stmt in body:
            self._stmt(stmt, frame, scopes, state)
            if isinstance(stmt, (ast.Return, ast.Raise)):
                return
            exit_guard = self._exit_guard(stmt, frame)
            if exit_guard is not None:
                state = combine(state, exit_guard)

    def _stmt(self, stmt: ast.stmt, frame: _Frame, scopes: list[_Scope], state: int) -> None:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(stmt, ast.If):
            self._expr(stmt.test, frame, scopes, state)
            inner = combine(state, self.guard(stmt.test, frame))
            self._body(stmt.body, frame, scopes, inner)
            self._body(stmt.orelse, frame, scopes, inner)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._expr(stmt.iter, frame, scopes, state)
            self._body(stmt.body, frame, scopes, SERIES_GUARDED)
            self._body(stmt.orelse, frame, scopes, SERIES_GUARDED)
        elif isinstance(stmt, ast.While):
            self._expr(stmt.test, frame, scopes, state)
            self._body(stmt.body, frame, scopes, SERIES_GUARDED)
            self._body(stmt.orelse, frame, scopes, SERIES_GUARDED)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            self._body(stmt.body, frame, scopes, state)
            for handler in stmt.handlers:
                self._body(handler.body, frame, scopes, SERIES_GUARDED)
            self._body(stmt.orelse, frame, scopes, state)
            self._body(stmt.finalbody, frame, scopes, state)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self._expr(item.context_expr, frame, scopes, state)
            self._body(stmt.body, frame, scopes, state)
        elif isinstance(stmt, ast.Match):
            self._expr(stmt.subject, frame, scopes, state)
            for case in stmt.cases:
                tests = [stmt.subject, *([case.guard] if case.guard is not None else [])]
                inner = combine(state, max(self._test_guard(test, frame) for test in tests))
                if case.guard is not None:
                    self._expr(case.guard, frame, scopes, inner)
                self._body(case.body, frame, scopes, inner)
        else:
            for child in ast_walk.iter_child_nodes(stmt):
                if isinstance(child, ast.expr):
                    self._expr(child, frame, scopes, state)

    def _exit_guard(self, stmt: ast.stmt, frame: _Frame) -> int | None:
        """The guard the statements after ``stmt`` stand under, when it may end
        its function early: the strongest condition an exit inside it stands
        under. None when it cannot end the function."""
        guards: list[int] = []

        def visit(body: list[ast.stmt], guard: int) -> None:
            for inner in body:
                if isinstance(inner, (ast.Return, ast.Raise)):
                    guards.append(guard)
                    return
                if isinstance(inner, ast.If):
                    test = combine(guard, self.guard(inner.test, frame))
                    visit(inner.body, test)
                    visit(inner.orelse, test)
                elif isinstance(inner, (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar,
                                        ast.Match)):
                    for sub in _own_nodes(inner):
                        if isinstance(sub, (ast.Return, ast.Raise)):
                            guards.append(SERIES_GUARDED)
                            return
                elif isinstance(inner, (ast.With, ast.AsyncWith)):
                    visit(inner.body, guard)

        if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar,
                             ast.Match, ast.With, ast.AsyncWith)):
            visit([stmt], PLAIN)
        return max(guards) if guards else None

    # --- Expressions ---

    def _expr(self, node: ast.expr, frame: _Frame, scopes: list[_Scope], state: int) -> None:
        if isinstance(node, ast.IfExp):
            self._expr(node.test, frame, scopes, state)
            inner = combine(state, self.guard(node.test, frame))
            self._expr(node.body, frame, scopes, inner)
            self._expr(node.orelse, frame, scopes, inner)
        elif isinstance(node, ast.BoolOp):
            self._expr(node.values[0], frame, scopes, state)
            for index in range(1, len(node.values)):
                inner = combine(state, self._operand_guard(node, index, frame))
                self._expr(node.values[index], frame, scopes, inner)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            # The first iterable is evaluated once; everything else per element
            first = node.generators[0].iter
            self._expr(first, frame, scopes, state)
            for child in ast_walk.iter_child_nodes(node):
                if isinstance(child, ast.comprehension):
                    for part in (child.target, child.iter, *child.ifs):
                        if part is not first:
                            self._expr(part, frame, scopes, SERIES_GUARDED)
                elif isinstance(child, ast.expr):
                    self._expr(child, frame, scopes, SERIES_GUARDED)
        elif isinstance(node, ast.Lambda):
            return
        else:
            for child in ast_walk.iter_child_nodes(node):
                if isinstance(child, ast.expr):
                    self._expr(child, frame, scopes, state)
                elif isinstance(child, ast.keyword):
                    self._expr(child.value, frame, scopes, state)
            if isinstance(node, ast.Call):
                self._call(node, frame, scopes, state)

    def guard(self, test: ast.expr, frame: _Frame) -> int:
        """The guard a condition makes: none for a constant that holds, series
        for a series condition, simple for any other."""
        if isinstance(test, ast.Constant) and test.value:
            return PLAIN
        return self._test_guard(test, frame)

    def _test_guard(self, test: ast.expr, frame: _Frame) -> int:
        return SERIES_GUARDED if self.qual(test, frame) == SERIES else SIMPLE_ONLY

    def _operand_guard(self, node: ast.BoolOp, index: int, frame: _Frame) -> int:
        """The guard the operands of ``node`` before ``index`` make for it: none
        when each of them is a constant that lets the evaluation go on."""
        earlier = node.values[:index]
        go_on = isinstance(node.op, ast.And)
        if all(isinstance(value, ast.Constant) and bool(value.value) == go_on
               for value in earlier):
            return PLAIN
        strongest = max(self.qual(value, frame) for value in earlier)
        return SERIES_GUARDED if strongest == SERIES else SIMPLE_ONLY

    # --- Calls ---

    def _call(self, node: ast.Call, frame: _Frame, scopes: list[_Scope], state: int) -> None:
        if is_security_call(node) or is_security_lower_tf_call(node):
            self.calls.setdefault(id(node), set()).add(state)
            return
        link = _library_link(node, self.libraries)
        if link is not None:
            self.links.setdefault(link, set()).add(state)
            return
        func = node.func
        args: list[ast.expr]
        if isinstance(func, ast.Name):
            if func.id == 'method_call':
                method = node.args[0] if node.args else None
                if not isinstance(method, ast.Name):
                    return
                name, args, receiver = method.id, list(node.args[1:]), True
            else:
                name, args, receiver = func.id, list(node.args), False
        elif isinstance(func, ast.Attribute):
            name, args, receiver = func.attr, [func.value, *node.args], True
        else:
            return
        if any(isinstance(arg, ast.Starred) for arg in args):
            return
        if receiver and not self._reaches_script_method(name, args[0] if args else None, frame):
            return
        for depth, scope in enumerate(scopes):
            candidates = scope.defs.get(name)
            if candidates:
                break
        else:
            if isinstance(func, ast.Name) and func.id in self.libraries:
                self.links.setdefault((func.id, ''), set()).add(state)
            return
        if isinstance(func, ast.Attribute) and (
                not any(_is_method_def(candidate) for candidate in candidates)
                or _is_namespace(func, self.imported)):
            return
        callee = self._bind(candidates, args, node.keywords, frame)
        if callee is None:
            return
        params = self._params(callee, args, node.keywords, frame)
        self._pending.append((_Frame(callee, params, scope.frame), scopes[depth:], state))

    def _reaches_script_method(self, name: str, receiver: ast.expr | None,
                               frame: _Frame) -> bool:
        """Whether a method dispatched on ``receiver`` provably runs the script's ``name``.

        ``core.pine_method.method_call`` hands a builtin receiver (an array, a
        matrix, a map, a drawing) to the method of that name in its lib
        namespace (:data:`~pynecore.transformers.pine_type_rules.METHOD_NAMESPACES`)
        before the script's own, by the method's Pine name (a per-call-site
        clone, ``get__pyne_inst3``, is the method ``get``). A name no such
        namespace has always reaches the script's method; a name one has only
        on a receiver of a known scalar kind (:meth:`kind`), which has no
        builtin methods.
        """
        names = lib_types()
        name = instance_origin(name)
        if not any(f'{namespace}.{name}' in names for namespace in METHOD_NAMESPACES):
            return True
        return receiver is not None and self.kind(receiver, frame) in _SCALAR_KINDS

    def _bind(self, candidates: list[Func], args: list[ast.expr], keywords: list[ast.keyword],
              frame: _Frame) -> Func | None:
        """The definition a call of ``candidates`` runs: the only one, or the one
        overload the argument kinds select (an exact match before one through
        Pine's int-to-float conversion). None when the kinds do not decide."""
        if len(candidates) == 1:
            return candidates[0]
        kinds = [self.kind(arg, frame) for arg in args]
        keyword_kinds = {kw.arg: self.kind(kw.value, frame) for kw in keywords if kw.arg}
        exact: list[Func] = []
        compatible: list[Func] = []
        for candidate in candidates:
            verdict = self._match(candidate, kinds, keyword_kinds, len(keywords))
            if verdict == 'exact':
                exact.append(candidate)
            elif verdict == 'compatible':
                compatible.append(candidate)
        if len(exact) == 1:
            return exact[0]
        if not exact and len(compatible) == 1:
            return compatible[0]
        return None

    @staticmethod
    def _match(candidate: Func, kinds: list[str | None], keyword_kinds: dict[str, str | None],
               keyword_count: int) -> str | None:
        """How an overload takes arguments of ``kinds``: 'exact', 'compatible' or None."""
        args = candidate.args
        positional = [*args.posonlyargs, *args.args]
        if len(kinds) > len(positional) and args.vararg is None:
            return None
        if keyword_count != len(keyword_kinds):
            return None
        by_name = {arg.arg: arg for arg in (*positional, *args.kwonlyargs)}
        passed: list[tuple[ast.arg, str | None]] = list(zip(positional, kinds))
        for name, kind in keyword_kinds.items():
            if name not in by_name:
                return None
            passed.append((by_name[name], kind))
        given = {arg.arg for arg, _ in passed}
        required = positional[:len(positional) - len(args.defaults)]
        required += [arg for arg, default in zip(args.kwonlyargs, args.kw_defaults)
                     if default is None]
        if any(arg.arg not in given for arg in required):
            return None
        verdict = 'exact'
        for arg, kind in passed:
            expected: str | None = _annotation_kind(arg.annotation)
            if kind is None or expected is None or (expected, kind) in _WIDENING:
                verdict = 'compatible'
            elif kind != expected:
                return None
        return verdict

    def _params(self, callee: Func, args: list[ast.expr], keywords: list[ast.keyword],
                frame: _Frame | None) -> dict[str, tuple[int, str | None]]:
        """What each parameter of ``callee`` holds in this call: the qualifier
        and kind of its argument, within the parameter annotation's bound."""
        cargs = callee.args
        positional = [*cargs.posonlyargs, *cargs.args]
        passed: dict[str, ast.expr] = {arg.arg: value for arg, value in zip(positional, args)}
        passed.update((kw.arg, kw.value) for kw in keywords if kw.arg)
        params: dict[str, tuple[int, str | None]] = {}
        for arg in (*positional, *cargs.kwonlyargs):
            annotated = _annotation_kind(arg.annotation)
            value = passed.get(arg.arg)
            if value is None:
                params[arg.arg] = (_annotation_bound(arg.annotation), annotated)
                continue
            params[arg.arg] = (min(self.qual(value, frame), _annotation_bound(arg.annotation)),
                               self.kind(value, frame) or annotated)
        return params

    # --- Qualifiers and kinds ---

    def _func_bindings(self, func: Func) -> _Bindings:
        found = self._bindings.get(id(func))
        if found is None:
            found = self._bindings[id(func)] = _Bindings(func.body)
        return found

    def _resolve(self, name: str, frame: _Frame | None) -> tuple[
            str, _Frame | None, object]:
        """Where a name read in ``frame`` is bound: ``('param', frame, (qual, kind))``,
        ``('bound', frame, bindings)`` (``frame`` None for the module) or
        ``('free', None, None)``."""
        current = frame
        while current is not None:
            if name in current.params:
                return 'param', current, current.params[name]
            bindings = self._func_bindings(current.func)
            if name in bindings.values or name in bindings.defs or name in bindings.classes:
                return 'bound', current, bindings
            current = current.parent
        bindings = self.module_bindings
        if name in bindings.values or name in bindings.defs or name in bindings.classes:
            return 'bound', None, bindings
        return 'free', None, None

    def _guarded(self, key: tuple[tuple | None, str], cycle: int | None, node: ast.expr,
                 frame: _Frame | None,
                 evaluate: Callable[[ast.expr, '_Frame | None'], int | str | None]
                 ) -> int | str | None:
        """What ``evaluate`` answers for ``node`` in ``frame``, or ``cycle`` when ``key``
        is under evaluation already.

        A binding many others read is evaluated once: an answer no cycle was cut under
        depends on nothing under evaluation, so it holds wherever the key is asked
        again. Without it a chain of names each read twice by the next costs two to
        the power of its length.
        """
        if key in self._settled:
            return self._settled[key]
        if key in self._visiting:
            self._cycle_cuts += 1
            return cycle
        cuts = self._cycle_cuts
        self._visiting.add(key)
        try:
            found = evaluate(node, frame)
        finally:
            self._visiting.discard(key)
        if self._cycle_cuts == cuts:
            self._settled[key] = found
        return found

    def qual(self, node: ast.expr, frame: _Frame | None) -> int:
        """The Pine qualifier of an expression evaluated in ``frame``
        (``None``: at module level)."""
        if isinstance(node, ast.Constant):
            return CONST
        if isinstance(node, ast.Name):
            return self._name_qual(node.id, frame)
        if isinstance(node, ast.Attribute):
            key = _lib_key(node)
            if key is not None:
                entry = lib_types().get(key)
                if entry is not None and entry.get('kind') == 'value':
                    return lib_value_qualifier(key, entry['ty'])
                return CONST
            if node.attr.startswith('__') and node.attr.endswith('__'):
                return self.qual(node.value, frame)
            root = node.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name):
                where, _owner, bindings = self._resolve(root.id, frame)
                if (where == 'bound' and isinstance(bindings, _Bindings)
                        and root.id in bindings.classes):
                    return CONST
            return SERIES
        if isinstance(node, ast.Call):
            return self._call_qual(node, frame)
        if isinstance(node, ast.NamedExpr):
            return self.qual(node.value, frame)
        if isinstance(node, (ast.BinOp, ast.BoolOp, ast.Compare, ast.UnaryOp, ast.IfExp,
                             ast.JoinedStr, ast.FormattedValue, ast.Tuple)):
            return max((self.qual(child, frame) for child in ast_walk.iter_child_nodes(node)
                        if isinstance(child, ast.expr)), default=CONST)
        return SERIES

    def _name_qual(self, name: str, frame: _Frame | None) -> int:
        where, owner, found = self._resolve(name, frame)
        if where == 'param':
            assert isinstance(found, tuple)
            return found[0]
        if where == 'free':
            # A builtin, a lib function or a type name
            return CONST
        assert isinstance(found, _Bindings)
        if name in found.defs or name in found.classes:
            return CONST
        values = found.values[name]
        binding = values[0] if len(values) == 1 else None
        if binding is None:
            return SERIES
        key = (None if owner is None else owner.key, name)
        found = self._guarded(key, SERIES, binding[0], owner, self.qual)
        assert isinstance(found, int)
        return found

    def _call_qual(self, node: ast.Call, frame: _Frame | None) -> int:
        arguments = [self.qual(arg.value if isinstance(arg, ast.Starred) else arg, frame)
                     for arg in node.args]
        arguments += [self.qual(keyword.value, frame) for keyword in node.keywords]
        key = _lib_key(node.func)
        if key is not None:
            starred = any(isinstance(arg, ast.Starred) for arg in node.args)
            return lib_call_qualifier(key, arguments,
                                      None if starred else len(node.args) + len(node.keywords))
        if not isinstance(node.func, ast.Name):
            return SERIES
        where, owner, found = self._resolve(node.func.id, frame)
        if where == 'free':
            builtin = builtin_call_qualifier(node.func.id, arguments)
            return SERIES if builtin is None else builtin
        if where != 'bound' or not isinstance(found, _Bindings) or node.func.id not in found.defs:
            return SERIES
        defs = def_lists(self.module.body if owner is None else owner.func.body).get(
            node.func.id, [])
        if len(defs) != 1 or any(isinstance(arg, ast.Starred) for arg in node.args):
            return SERIES
        callee = defs[0]
        returns = [stmt for stmt in _own_nodes(callee) if isinstance(stmt, ast.Return)]
        if len(returns) != 1 or returns[0] is not callee.body[-1] or returns[0].value is None:
            return SERIES
        params = self._params(callee, list(node.args), node.keywords, frame)
        inner = _Frame(callee, params, owner)
        found = self._guarded((inner.key, ''), SERIES, returns[0].value, inner, self.qual)
        assert isinstance(found, int)
        return found

    def kind(self, node: ast.expr, frame: _Frame | None) -> str | None:
        """The kind of value an expression gives: a scalar kind of
        :data:`_SCALAR_KINDS`, ``'object'``, or None when it does not tell."""
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool):
                return 'bool'
            if isinstance(value, int):
                return 'int'
            if isinstance(value, float):
                return 'float'
            if isinstance(value, str):
                return 'string'
            return None
        if isinstance(node, ast.Name):
            return self._name_kind(node.id, frame)
        if isinstance(node, ast.Attribute):
            key = _lib_key(node)
            if key is None:
                return None
            entry = lib_types().get(key)
            if entry is None or entry.get('kind') != 'value':
                return None
            return _ret_kind(entry.get('ty'))
        if isinstance(node, ast.Call):
            key = _lib_key(node.func)
            if key is not None:
                entry = lib_types().get(key) or {}
                if entry.get('kind') == 'function':
                    return _ret_kind(entry.get('ret'))
                if entry.get('kind') == 'overloads':
                    kinds = {_ret_kind(impl.get('ret')) for impl in entry['impls']}
                    return kinds.pop() if len(kinds) == 1 else None
                return None
            if isinstance(node.func, ast.Name) and self._resolve(node.func.id, frame)[0] == 'free':
                return _BUILTIN_KINDS.get(node.func.id)
            return None
        if isinstance(node, ast.BinOp):
            left, right = self.kind(node.left, frame), self.kind(node.right, frame)
            numbers = ('int', 'float')
            if left in numbers and right in numbers:
                if isinstance(node.op, ast.Div) or 'float' in (left, right):
                    return 'float'
                return 'int'
            if isinstance(node.op, ast.Add) and left == right == 'string':
                return 'string'
            return None
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return 'bool'
            operand = self.kind(node.operand, frame)
            return operand if operand in ('int', 'float') else None
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return 'bool'
        if isinstance(node, ast.IfExp):
            body, orelse = self.kind(node.body, frame), self.kind(node.orelse, frame)
            return body if body == orelse else None
        if isinstance(node, ast.NamedExpr):
            return self.kind(node.value, frame)
        return None

    def _name_kind(self, name: str, frame: _Frame | None) -> str | None:
        where, owner, found = self._resolve(name, frame)
        if where == 'param':
            assert isinstance(found, tuple)
            return found[1]
        if where != 'bound' or not isinstance(found, _Bindings) or name not in found.values:
            return None
        values = found.values[name]
        entries = [value for value in values if value is not None]
        if len(entries) != len(values):
            return None
        annotated = {_annotation_kind(annotation) for _, annotation in entries
                     if annotation is not None}
        if annotated:
            return annotated.pop() if len(annotated) == 1 else None
        if len(entries) != 1:
            return None
        key = (None if owner is None else owner.key, '#' + name)
        found = self._guarded(key, None, entries[0][0], owner, self.kind)
        assert found is None or isinstance(found, str)
        return found
