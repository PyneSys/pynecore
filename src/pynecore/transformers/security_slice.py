"""Per-context backward slicing of ``main()`` for ``request.security`` children.

A security child process re-runs the script's whole ``main()`` on every bar of
its own feed, even though only one ``__sec_write__`` block of it produces the
value the chart waits for. This pass answers the obvious question — which of
``main()``'s statements can that write possibly depend on? — and emits the
answer as an ordinary module-level function, one per static security context::

    def __sec_main_0__():
        <the backward slice of main() for sec·<hash>·0>

Contexts the security transformer put in the same ``group`` — those resolving to
one and the same feed — share ONE clone: it keeps every member's write block and
every member's reads, so a single child can serve all of them. The number in the
clone's name is the position of the context it was built for, and for a group
the position of its first member; a clone name therefore belongs to exactly one
unit.

The clone is recorded in ``__security_contexts__[sid]['slice_main']`` of every
context it serves; the child runs it instead of ``main()`` (see
``core/security_process.py``). Chart and child
load the SAME bytecode, so the clones must live in the same module as ``main``
— a child-only transform is impossible.

Placement in the pipeline: after :class:`~pynecore.transformers.security.
SecurityTransformer` (which assigns the positional sec ids, so nothing may be
dropped before it) and before the lowering half, so the clones are laid out by
the series / persistent / isolation passes as ordinary functions with their own
slot layout.

The slice is a conservative over-approximation: every uncertainty KEEPS a
statement, and a construct the pass cannot classify at all drops the whole
optimization for the module (the child then runs ``main()`` as before).
``PYNE_NO_SECURITY_SLICE=1`` switches the slicing off; the flag is mixed into
the transform pipeline digest, so chart and child can never load bytecode built
under the other setting.

The functions of the script defined in ``main()`` are sliced along with it
(:class:`_Program`): a helper that requests a context and then draws with the
result keeps, in the clone, what the request depends on, and loses the rest of
its body, the parameters only that rest reads and the values it returns to
nobody. Code TradingView does not evaluate in the context would otherwise run on
the context's own bars, where it may raise: a visible-range test
(``time == chart.left_visible_bar_time``) never holds on weekly bars, so the
array it fills stays empty and an index into it fails.

A ``request.security_lower_tf`` context is sliced like any other. Its child runs
the entry once per INTRABAR, which makes the slice matter most there: a whole
``main()`` costs every chart-side statement once per intrabar, and a chart-side
statement that raises on the context's own bars (one guarded by
``timeframe.period``, an index the chart's own bars keep in range) would kill
the child although TradingView never evaluates it in that context.

A clone is also where a guarded write is made unconditional
(:func:`_force_conditional_writes`). That is a matter of what the child
computes, not of how much it may skip, so a context the slice does not serve —
one of a module the analysis gave up on, any of them while the slicing is
switched off — still gets a clone whenever its write is guarded: one of the
whole ``main()``, with nothing dropped.
"""
import ast
import copy
import itertools
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from . import ast_walk
from .emission_settings import PYNE_RESERVED_NAME_CHAR, security_slice_disabled
from .export_once import export_names, is_export
from .locations import fix_locations
from .pine_type_rules import (
    COLOR, FLOAT, INT, OBJECT, SCALARS, STR, TYPELESS, get_ty, stamp_lowering,
)
from .script_entry import is_script_entry
from .security_dependencies import (
    _COLLECTION_NAMESPACES, _COLLECTION_READERS, _DependencyAnalyzer, _UNMODELLED_NODES,
)
from .security_contexts import ctx_get as _ctx_get, iter_contexts as _iter_contexts
from .varip_types import VARIP_TYPES

__all__ = ['SecuritySliceTransformer', 'CLONE_PREFIX', 'CLONE_SUFFIX', 'finalize_clone_defaults']

#: Name shape of an emitted clone. The security protocol's own injected names
#: (``__sec_write__``, ``__sec_read__``, ...) share this namespace; a script
#: spelling one of them would already be broken today.
CLONE_PREFIX = '__sec_main_'
CLONE_SUFFIX = '__'

#: Pseudo-name standing for state the pass cannot see: another module's
#: globals, an unresolvable call. A statement that touches it both reads and
#: writes it, so keeping any one of them keeps them all.
_EXTERNAL = '\x00external'

#: Statements that can end ``main()`` before a later statement is reached. One
#: of them is kept unconditionally: dropping it would let the write block run
#: on a bar where ``main()`` returned ahead of it.
_EXIT_NODES: tuple[type[ast.AST], ...] = (ast.Return,)

#: Statements that can keep a later write from being performed. A ``raise`` is
#: one of them next to the slicer's exits: whether it fires is decided by the
#: developing bar exactly like an early ``return``.
_WRITE_SKIPPING_NODES: tuple[type[ast.AST], ...] = (*_EXIT_NODES, ast.Raise)

#: The protocol calls the security split injects. None of them touches a name
#: of the script, so they carry no data dependency of their own.
_PROTOCOL_CALLS = frozenset({
    '__sec_read__', '__sec_write__', '__sec_signal__', '__sec_wait__', '__sec_register__',
    '__ltf_unzip__',
})

#: Every name the security split injects: the protocol calls and the dispatch
#: state the runner hands each module (which contexts the process serves, which
#: the chart serves itself). A statement of the script can neither rebind nor
#: mutate any of them.
_PROTOCOL_NAMES = _PROTOCOL_CALLS | {'__active_security__', '__same_context__'}

#: Calls the earlier passes emit that stand for a plain expression: they run
#: no script code of their own, so an unresolved one is not opaque.
_MARKER_CALLS = frozenset({'inline_series'})

#: The scalar types whose runtime values are immutable. A ``Color`` is not one:
#: its ``a`` / ``t`` setters change it in place, so it keeps its alias tracking.
_IMMUTABLE_SCALARS = SCALARS - {COLOR}

#: Fixpoint safety net for the call-graph summaries; the lattice is finite and
#: monotone, so the loop always converges well below this.
_MAX_ROUNDS = 1000


class _SliceScopes(_DependencyAnalyzer):
    """Scope tree and name resolution of the dependency analyzer, alone.

    Only the lexical half of :class:`_DependencyAnalyzer` is wanted here — the
    scope tree, the qualification of a bare name to the scope that binds it and
    the resolution of a call to the function it names. Subclassing gets all
    three without duplicating them and without running (or touching) the taint
    fixpoint.
    """

    def __init__(self, module: ast.Module):
        super().__init__(module, [])
        self._funcs = {
            n.name: n for n in ast_walk.walk_statements(module)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        self._build_scopes()

    def qualify(self, name: str, scope_key: str) -> str:
        """Qualify ``name`` with the key of the scope that binds it."""
        return self._q(name, scope_key)

    def func_key(self, name: str, scope_key: str) -> str | None:
        """Scope key of the user function ``name`` resolves to in ``scope_key``."""
        self._scope = scope_key
        return self._lookup_func(name)

    def scope_key_of(self, node: ast.AST) -> str | None:
        """Scope key of a function definition node."""
        return self._key_of.get(id(node))

    def scope_body(self, key: str) -> list[ast.stmt]:
        """Statement list of the scope."""
        return self._scopes[key].body

    def scope_node(self, key: str) -> ast.AST:
        """Defining node of the scope."""
        return self._scopes[key].node

    @staticmethod
    def root_name(node: ast.expr) -> str | None:
        """Base ``Name`` of a place expression (``a``, ``a.b``, ``a[i].c``)."""
        return _DependencyAnalyzer._root_name(node)


class _StmtIndex:
    """Per top-level statement of ``main()``, the facts every slice needs.

    All of it is independent of the context being sliced for, so it is built
    once and every context's fixpoint reads it instead of re-walking ``main()``.

    A name's value is what its last binding left in it, and the object it
    names is changed by a mutation through any alias of it. So a read depends
    on the statements that rebind that very name and on those that mutate its
    alias class, while rebinding an alias (``alias = other``) leaves the
    object the read reaches as it was.

    :ivar reads: qualified names the statement reads
    :ivar read_classes: alias classes of the names it reads
    :ivar rebinds: qualified names it rebinds
    :ivar mutates: alias classes it may mutate
    :ivar read_sids: sids whose ``__sec_read__`` the statement holds
    :ivar write_sids: sids whose ``__sec_write__`` the statement holds
    :ivar mandatory: a definition or an early exit — kept in every slice
    :ivar sites: the calls of the helpers sliced along with ``main()``; the
        other sets leave out what such a call does and what its arguments read
    """

    __slots__ = ('reads', 'read_classes', 'rebinds', 'mutates', 'read_sids', 'write_sids',
                 'mandatory', 'sites')

    def __init__(self) -> None:
        self.reads: set[str] = set()
        self.read_classes: set[str] = set()
        self.rebinds: set[str] = set()
        self.mutates: set[str] = set()
        self.read_sids: set[str] = set()
        self.write_sids: set[str] = set()
        self.mandatory: bool = False
        self.sites: list[_CallSite] = []


class _CallSite:
    """A call of a helper whose own body is sliced too.

    :ivar callee: scope key of the helper
    :ivar args: per parameter, the names its argument reads and their alias
        classes: needed only where the helper needs the parameter. An argument
        doing more than reading is not here, the statement's own facts have it.
    :ivar targets: the qualified names the returned value is bound to, empty
        when it is dropped, None when the code uses it in any other way
    :ivar unpacked: whether the targets take one element of the value each
    """

    __slots__ = ('callee', 'args', 'targets', 'unpacked')

    def __init__(self, callee: str, targets: list[str] | None, unpacked: bool) -> None:
        self.callee = callee
        self.args: dict[str, tuple[set[str], set[str]]] = {}
        self.targets = targets
        self.unpacked = unpacked


class _Facts:
    """What one statement (or one function body) does to the names around it.

    :ivar reads: qualified names whose VALUE the code reads
    :ivar writes: qualified names the code rebinds
    :ivar mutates: qualified names whose object the code may mutate in place
    :ivar calls: scope keys of the user functions the code calls
    :ivar read_sids: sids the code reads through ``__sec_read__``
    :ivar write_sids: sids the code writes through ``__sec_write__``
    """

    __slots__ = ('reads', 'writes', 'mutates', 'calls', 'read_sids', 'write_sids')

    def __init__(self) -> None:
        self.reads: set[str] = set()
        self.writes: set[str] = set()
        self.mutates: set[str] = set()
        self.calls: set[str] = set()
        self.read_sids: set[str] = set()
        self.write_sids: set[str] = set()

    def absorb(self, other: '_Facts') -> bool:
        """Merge another summary's name and sid sets in; True when anything grew."""
        before = (len(self.reads), len(self.writes), len(self.mutates),
                  len(self.read_sids), len(self.write_sids))
        self.reads |= other.reads
        self.writes |= other.writes
        self.mutates |= other.mutates
        self.read_sids |= other.read_sids
        self.write_sids |= other.write_sids
        return before != (len(self.reads), len(self.writes), len(self.mutates),
                          len(self.read_sids), len(self.write_sids))

    def external(self) -> None:
        """Mark the code as touching state the pass cannot model."""
        self.reads.add(_EXTERNAL)
        self.writes.add(_EXTERNAL)
        self.mutates.add(_EXTERNAL)


class _Aliases:
    """Union-find over qualified names that may denote the SAME object.

    ``b = a`` (and every call that hands one of its arguments back) puts the
    two names in one class, so a mutation written through either alias counts
    as a mutation of both.
    """

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, name: str) -> str:
        root = name
        while self._parent.get(root, root) != root:
            root = self._parent[root]
        while self._parent.get(name, name) != name:
            self._parent[name], name = root, self._parent[name]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra

    def classes(self, names: set[str]) -> set[str]:
        """The alias classes the names belong to."""
        return {self.find(name) for name in names}


def _is_lib_chain(node: ast.expr) -> bool:
    """Whether an expression is an attribute chain rooted at ``lib``."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name) and node.id == 'lib'


def _collection_call(func: ast.Attribute) -> tuple[str, str] | None:
    """``(namespace, function)`` of a ``lib.<array|matrix|map>.<fn>`` callee."""
    owner = func.value
    if (isinstance(owner, ast.Attribute)
            and owner.attr in _COLLECTION_NAMESPACES
            and isinstance(owner.value, ast.Name)
            and owner.value.id == 'lib'):
        return owner.attr, func.attr
    return None


def _collection_target(node: ast.Call) -> ast.expr | None:
    """The collection a ``lib.<array|matrix|map>.<fn>`` call acts on.

    Every collection builtin takes it as its first parameter, named ``id``, so
    a keyword call names the very same object a positional one passes. An
    unpacked positional (``array.set(*args)``) names nothing at all.
    """
    if node.args:
        first = node.args[0]
        return None if isinstance(first, ast.Starred) else first
    for kw in node.keywords:
        if kw.arg == 'id':
            return kw.value
    return None


def _protocol_sid(node: ast.AST, name: str) -> str | None:
    """Sid argument of a ``__sec_read__`` / ``__sec_write__`` call node."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == name and node.args):
        return None
    first = node.args[0]
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return first.value
    return None


def _walk_own(node: ast.AST):
    """Every descendant of ``node``, not entering nested function definitions."""
    return ast_walk.iter_descendants(node, (ast.FunctionDef, ast.AsyncFunctionDef))


def _target_roots(target: ast.expr) -> Iterator[str]:
    """Base names an assignment target binds or stores into, each of an unpacking."""
    if isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _target_roots(elt)
    elif isinstance(target, ast.Starred):
        yield from _target_roots(target.value)
    else:
        root = _SliceScopes.root_name(target)
        if root is not None:
            yield root


def _capture_name(node: ast.AST) -> str | None:
    """The name a ``case`` pattern node captures, if it captures one."""
    if isinstance(node, (ast.MatchAs, ast.MatchStar)):
        return node.name
    if isinstance(node, ast.MatchMapping):
        return node.rest
    return None


def _capture_names(pattern: ast.pattern) -> Iterator[str]:
    """Every name a ``case`` pattern captures, those of its sub-patterns included."""
    for node in ast_walk.walk(pattern):
        name = _capture_name(node)
        if name is not None:
            yield name


class _OwnWalks:
    """``[node, *_walk_own(node)]`` of statements and scopes, made once.

    The same statements are walked by every analysis of the pass: the scope
    scan, the alias recording, the facts of a statement and of a function body,
    the reachability facts and the ``varip`` scan. Each statement's walk is
    made once here, and a scope's walk — a module or a function — is put
    together from the walks of its statements, which are kept for the
    statement-level questions.

    The walks are cached by node identity, so they only serve code that does
    not change while it is asked about.
    """

    def __init__(self) -> None:
        self._walks: dict[int, tuple[ast.AST, list[ast.AST]]] = {}

    def own(self, node: ast.AST) -> list[ast.AST]:
        """``node``, then every node :func:`_walk_own` yields for it, in that order."""
        cached = self._walks.get(id(node))
        if cached is not None:
            return cached[1]
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)):
            # The pre-order of :func:`_walk_own` is each child, then its own
            # walk; a statement child brings the walk it is cached with.
            nodes: list[ast.AST] = [node]
            for child in ast_walk.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if isinstance(child, ast.stmt):
                    nodes.extend(self.own(child))
                else:
                    nodes.append(child)
                    nodes.extend(_walk_own(child))
        else:
            nodes = [node, *_walk_own(node)]
        if isinstance(node, (ast.Module, ast.stmt)):
            self._walks[id(node)] = (node, nodes)
        return nodes


class _Collector:
    """Builds :class:`_Facts` and alias classes for the statements of a scope."""

    def __init__(self, scopes: _SliceScopes, aliases: _Aliases,
                 import_names: frozenset[str], library_calls: frozenset[str],
                 walks: _OwnWalks):
        self._scopes = scopes
        self._aliases = aliases
        self._walks = walks
        self._imports = import_names
        self._library_calls = library_calls
        self._returns: dict[str, list[str]] = {}
        self._returning: set[str] = set()
        # Set when a mutation was seen that joins no alias class, so no slice of
        # the module may drop statements (see :attr:`module_skip`).
        self.unresolved: str | None = None

    # --- aliasing ---

    def alias_roots(self, expr: ast.expr | None, scope: str) -> list[str]:
        """Qualified names ``expr`` may evaluate to an alias of."""
        if expr is None:
            return []
        if get_ty(expr) in _IMMUTABLE_SCALARS:
            # An immutable scalar is a value, not an object: no later mutation
            # can reach it through a second name, so it joins no alias class.
            return []
        if isinstance(expr, (ast.Name, ast.Attribute, ast.Subscript)):
            root = self._scopes.root_name(expr)
            if root is None or root == 'lib' or root in self._library_calls:
                # A name a pynecore import binds is pynecore's own object (a
                # type, a function, a module), never one the script built:
                # handing it to a call (``NA(Color)``) or binding it to a name
                # aliases nothing of the script.
                return []
            return [self._scopes.qualify(root, scope)]
        if isinstance(expr, ast.IfExp):
            return (self.alias_roots(expr.body, scope)
                    + self.alias_roots(expr.orelse, scope))
        if isinstance(expr, ast.BoolOp):
            roots: list[str] = []
            for value in expr.values:
                roots.extend(self.alias_roots(value, scope))
            return roots
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
            # A container literal holds the very objects it is built of, so what
            # is taken out of it again (``a, b = store, other``) is one of them.
            parts = (list(expr.keys) + list(expr.values) if isinstance(expr, ast.Dict)
                     else expr.elts)
            roots = []
            for part in parts:
                roots.extend(self.alias_roots(part, scope))
            return roots
        if isinstance(expr, (ast.Starred, ast.NamedExpr)):
            return self.alias_roots(expr.value, scope)
        if not isinstance(expr, ast.Call):
            return []
        func = expr.func
        if isinstance(func, ast.Attribute):
            collection = _collection_call(func)
            if collection is not None:
                # A reader does not hand the collection itself back, but it may
                # hand back an element of it (``array.get`` of a UDT) or a view
                # sharing its storage, and a mutation written through that
                # element is a mutation of the collection. A constructor keeps
                # the objects it was seeded with (``array.new(size, item)``,
                # ``array.from_items(a, b)``), so its result shares their
                # storage too. Every argument is therefore taken as alias
                # provenance: a scalar index or size contributes nothing, and
                # widening a class only ever keeps more statements.
                roots = []
                for arg in list(expr.args) + [kw.value for kw in expr.keywords]:
                    roots.extend(self.alias_roots(arg, scope))
                return roots
            if _is_lib_chain(func):
                # Every other ``lib`` builtin returns a fresh value.
                return []
        # A user function or an unknown callee may return one of its arguments.
        roots = []
        for arg in list(expr.args) + [kw.value for kw in expr.keywords]:
            roots.extend(self.alias_roots(arg, scope))
        # It may also return an object of an enclosing scope it never got as an
        # argument (a module-level collection built once and handed out by a
        # getter), which no argument of the call names.
        if isinstance(func, ast.Name):
            key = self._scopes.func_key(func.id, scope)
            if key is not None:
                roots.extend(self._returned_roots(key))
        return roots

    def _returned_roots(self, key: str) -> list[str]:
        """Qualified names the user function ``key`` may hand back.

        The callee's ``return`` expressions are resolved in the callee's own
        scope, so a name it closes over or reads from module scope qualifies to
        the very object the caller's other statements mutate. A recursive
        callee is answered with :data:`_EXTERNAL`: the recursion cannot be
        unrolled here, and joining the external class keeps every statement
        that could reach the object.
        """
        cached = self._returns.get(key)
        if cached is not None:
            return cached
        if key in self._returning:
            return [_EXTERNAL]
        self._returning.add(key)
        roots: list[str] = []
        for sub in self._walks.own(self._scopes.scope_node(key)):
            if isinstance(sub, ast.Return) and sub.value is not None:
                roots.extend(self.alias_roots(sub.value, key))
        self._returning.discard(key)
        self._returns[key] = roots
        return roots

    def record_aliases(self, scope: str) -> None:
        """Union every ``target = <alias expression>`` of the scope.

        Every binding form counts: an assignment, an annotated one, a ``for``
        target, a walrus and a ``case`` pattern's captures. An unpacking target
        joins each of its names with the whole value; which element went where
        is not followed, which only ever keeps more statements.
        """
        for sub in self._walks.own(self._scopes.scope_node(scope)):
            if isinstance(sub, ast.Call):
                self._record_call_aliases(sub, scope)
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(sub, ast.Assign):
                targets, value = list(sub.targets), sub.value
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                targets, value = [sub.target], sub.value
            elif isinstance(sub, (ast.For, ast.AsyncFor)):
                targets, value = [sub.target], sub.iter
            elif isinstance(sub, ast.NamedExpr):
                targets, value = [sub.target], sub.value
            elif isinstance(sub, ast.Match):
                self._record_capture_aliases(sub, scope)
            if value is None:
                continue
            roots = self.alias_roots(value, scope)
            if not roots:
                continue
            for target in targets:
                for name in _target_roots(target):
                    if name == 'lib':
                        continue
                    qualified = self._scopes.qualify(name, scope)
                    for root in roots:
                        self._aliases.union(qualified, root)

    def _record_capture_aliases(self, node: ast.Match, scope: str) -> None:
        """Join every name a ``case`` pattern captures with the match subject.

        A capture binds the subject or a part of it (an element, a field, the
        rest of a mapping); taking it for the subject itself only ever keeps
        more statements.
        """
        roots = self.alias_roots(node.subject, scope)
        if not roots:
            return
        for case in node.cases:
            for name in _capture_names(case.pattern):
                qualified = self._scopes.qualify(name, scope)
                for root in roots:
                    self._aliases.union(qualified, root)

    def _bound_args(self, node: ast.Call, key: str) -> list[tuple[ast.expr, str]] | None:
        """Each argument of a call of the user function ``key``, with its parameter.

        :param node: the call
        :param key: scope key of the function it calls
        :return: ``(argument, parameter name)`` pairs, or None when an argument
            has no one parameter the code spells out: an unpacking (``*args``,
            ``**kwargs``), a positional past the last positional parameter with
            no ``*`` parameter to take it, a keyword naming no parameter (or one
            already bound) with no ``**`` parameter to take it
        """
        fn = self._scopes.scope_node(key)
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        spec = fn.args
        positional = [param.arg for param in (*spec.posonlyargs, *spec.args)]
        by_keyword = {param.arg for param in (*spec.args, *spec.kwonlyargs)}
        bound: list[tuple[ast.expr, str]] = []
        taken: set[str] = set()
        for position, arg in enumerate(node.args):
            if isinstance(arg, ast.Starred):
                return None
            if position < len(positional):
                bound.append((arg, positional[position]))
                taken.add(positional[position])
            elif spec.vararg is not None:
                bound.append((arg, spec.vararg.arg))
            else:
                return None
        for keyword in node.keywords:
            if keyword.arg is None:
                return None
            if keyword.arg in by_keyword and keyword.arg not in taken:
                bound.append((keyword.value, keyword.arg))
                taken.add(keyword.arg)
            elif spec.kwarg is not None:
                bound.append((keyword.value, spec.kwarg.arg))
            else:
                return None
        return bound

    def _record_call_aliases(self, node: ast.Call, scope: str) -> None:
        """Join the objects a call may store into one another.

        ``array.push(store, item)`` puts ``item`` inside ``store`` without
        binding any name, so a later ``array.get(store, 0).acc = x`` mutates
        ``item`` as well. A user or unknown callee may keep one argument inside
        another the same way, and a method call may keep an argument inside its
        receiver. Joining the argument classes is conservative: a wider class
        only ever keeps more statements.

        A call of a user function whose every argument binds one parameter
        (:meth:`_bound_args`) joins each argument with its parameter instead, as
        the assignment ``parameter = argument`` would: the callee's own body
        then records what it does to the object, every store into another
        object included, and its summary carries that to the call.
        """
        func = node.func
        if isinstance(func, ast.Name):
            key = self._scopes.func_key(func.id, scope)
            bound = None if key is None else self._bound_args(node, key)
            if key is not None and bound is not None:
                for arg, param in bound:
                    qualified = self._scopes.qualify(param, key)
                    for root in self.alias_roots(arg, scope):
                        self._aliases.union(qualified, root)
                return
        args: list[ast.expr] = list(node.args) + [kw.value for kw in node.keywords]
        if isinstance(func, ast.Attribute):
            collection = _collection_call(func)
            if collection is not None:
                namespace, fname = collection
                if fname in _COLLECTION_READERS[namespace]:
                    return
            elif _is_lib_chain(func):
                # Every other ``lib`` builtin keeps nothing of its arguments.
                return
            else:
                root = self._scopes.root_name(func)
                if root is not None and root != 'lib':
                    args.append(func.value)
        roots: list[str] = []
        for arg in args:
            roots.extend(self.alias_roots(arg, scope))
        for other in roots[1:]:
            self._aliases.union(roots[0], other)

    # --- facts ---

    def facts(self, nodes: Iterable[ast.AST], scope: str,
              without: Counter[int] | None = None) -> _Facts:
        """Collect what the given nodes do, not entering nested definitions.

        :param nodes: the nodes
        :param scope: key of the scope they run in
        :param without: per node identity, how many of its occurrences below
            the nodes to leave out (a tree may hold one node in two places)
        :return: the facts
        """
        facts = _Facts()
        for top in nodes:
            for sub in self._walks.own(top):
                if without is not None and without[id(sub)] > 0:
                    without[id(sub)] -= 1
                    continue
                self._visit(sub, scope, facts)
        return facts

    def bound_call(self, node: ast.AST, scope: str) -> tuple[str, list[tuple[ast.expr, str]]] | None:
        """The user function a node calls and its arguments by parameter.

        :param node: any node
        :param scope: key of the scope it stands in
        :return: the function's scope key and its ``(argument, parameter)``
            pairs, or None when the node is no such call
            (:meth:`_bound_args`)
        """
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return None
        key = self._scopes.func_key(node.func.id, scope)
        bound = None if key is None else self._bound_args(node, key)
        return None if key is None or bound is None else (key, bound)

    def _visit(self, node: ast.AST, scope: str, facts: _Facts) -> None:
        if isinstance(node, ast.Name):
            qualified = self._scopes.qualify(node.id, scope)
            if node.id == 'lib':
                return
            if isinstance(node.ctx, ast.Store):
                facts.writes.add(qualified)
            elif isinstance(node.ctx, ast.Del):
                facts.writes.add(qualified)
            else:
                facts.reads.add(qualified)
            return
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                root = self._scopes.root_name(node)
                if root is not None and root != 'lib':
                    qualified = self._scopes.qualify(root, scope)
                    facts.reads.add(qualified)
                    facts.mutates.add(qualified)
                elif root == 'lib':
                    # Writing onto the library namespace is global state.
                    facts.external()
                else:
                    # The object written to is produced by an expression
                    # (``array.get(store, 0).acc = x``): the store reaches
                    # whatever that expression is an alias of.
                    base = node
                    while isinstance(base, (ast.Attribute, ast.Subscript)):
                        base = base.value
                    roots = self.alias_roots(base, scope)
                    if roots:
                        facts.reads.update(roots)
                        facts.mutates.update(roots)
                    else:
                        self.unresolved = f'unresolved_store:{scope or "<module>"}'
            return
        if isinstance(node, ast.AugAssign):
            root = self._scopes.root_name(node.target)
            if root is not None and root != 'lib':
                facts.reads.add(self._scopes.qualify(root, scope))
            return
        if isinstance(node, ast.Call):
            self._visit_call(node, scope, facts)
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                facts.writes.add(self._scopes.qualify(name, scope))
            return
        captured = _capture_name(node)
        if captured is not None:
            # A ``case`` pattern binds the names it captures like an assignment.
            facts.writes.add(self._scopes.qualify(captured, scope))

    def _visit_call(self, node: ast.Call, scope: str, facts: _Facts) -> None:
        func = node.func
        args = list(node.args) + [kw.value for kw in node.keywords]
        if isinstance(func, ast.Name):
            key = self._scopes.func_key(func.id, scope)
            if key is not None:
                facts.calls.add(key)
                if self._bound_args(node, key) is None:
                    # An argument no one parameter takes may reach any of them,
                    # so whatever the callee does to a parameter cannot be
                    # traced back to it: the call may mutate every argument.
                    # A bound argument shares its parameter's alias class
                    # (:meth:`_record_call_aliases`), so the callee's summary
                    # names what the call does to it.
                    for arg in args:
                        facts.mutates.update(self.alias_roots(arg, scope))
                return
            if func.id in _PROTOCOL_CALLS:
                # A protocol call belongs to the context named by its first
                # argument, not to any name of the script.
                sid = _protocol_sid(node, '__sec_read__')
                if sid is not None:
                    facts.read_sids.add(sid)
                sid = _protocol_sid(node, '__sec_write__')
                if sid is not None:
                    facts.write_sids.add(sid)
                return
            if func.id in self._library_calls:
                # A library function bound by a pynecore import (``cast_int``)
                # or a marker call of an earlier pass: the trust the ``lib``
                # chain gets, it touches no global of the script. It may still
                # keep or change what it is handed.
                for arg in args:
                    facts.mutates.update(self.alias_roots(arg, scope))
                return
            if func.id in self._imports:
                facts.external()
                return
            # An unresolvable callee: assume it does everything.
            facts.external()
            for arg in args:
                facts.mutates.update(self.alias_roots(arg, scope))
            return
        if isinstance(func, ast.Attribute):
            collection = _collection_call(func)
            if collection is not None:
                namespace, fname = collection
                if fname not in _COLLECTION_READERS[namespace]:
                    target = _collection_target(node)
                    # A mutator whose collection argument cannot be named
                    # (unpacking) is not modelled at all: the module was given
                    # up before this point (see :func:`_unresolved_collection`).
                    if target is not None:
                        facts.mutates.update(self.alias_roots(target, scope))
                return
            if _is_lib_chain(func):
                return
            root = self._scopes.root_name(func)
            if root is not None and root in self._imports:
                # A call into another module: its globals are invisible here.
                facts.external()
                for arg in args:
                    facts.mutates.update(self.alias_roots(arg, scope))
                return
            if root is not None:
                # A method call on an object of the script's own.
                facts.mutates.add(self._scopes.qualify(root, scope))
                return
        facts.external()
        for arg in args:
            facts.mutates.update(self.alias_roots(arg, scope))


class SecuritySliceTransformer(ast_walk.NodeTransformer):
    """Emit a backward-sliced ``main()`` clone per security context.

    :ivar module_skip: why no context of the module could be sliced, if so
    :ivar skipped: per sid, why that context got no clone at all
    """

    def __init__(self) -> None:
        self.module_skip: str | None = None
        self.skipped: dict[str, str] = {}

    def visit_Module(self, node: ast.Module) -> ast.Module:
        reach = _Reach(_OwnWalks())
        sliced = self._emit_clones(node, reach)
        contexts = _find_contexts(node)
        if contexts is not None:
            _finalize_closed_shift(node, contexts, sliced, reach)
        return node

    def _emit_clones(self, node: ast.Module, reach: '_Reach') -> dict[str, list[ast.stmt]]:
        """Emit the clones and record what each served context's child runs.

        :param node: the lowered module
        :param reach: the module's reachability cache
        :return: per sid, the statements of the clone its child runs (absent for
            a context that got no clone — its child runs the whole ``main()``)
        """
        contexts = _find_contexts(node)
        main = _find_main(node)
        if contexts is None or main is None:
            self.module_skip = 'no_contexts' if main is not None else 'no_main'
            return {}
        entries = list(enumerate(_iter_contexts(contexts)))

        # A sliced clone per unit the analysis can serve, then a clone of the
        # WHOLE ``main()`` for every other unit with a guarded write: forcing
        # the write is a matter of what the child computes, not of how much of
        # ``main()`` it may skip, so it cannot depend on the slice succeeding.
        plans = self._sliced_units(node, main, entries, reach)
        covered = {sid for unit, _kept, _trims in plans for _index, sid, _ctx in unit}
        whole = list(range(len(main.body)))
        plans.extend((unit, None, []) for unit in _whole_units(entries, covered))

        # A clone is a copy of ``main()``'s kept statements, so the writes it
        # would reach are judged on ``main()``'s own statements — whose facts
        # every unit shares — and a whole unit with nothing to force is dropped
        # before paying for the copy.
        builds: list[tuple[_Unit, list[int], list[_Trim], bool, set[str]]] = []
        for unit, kept, trims in plans:
            if kept is None:
                guarded = _guarded_sids(unit, main.body, reach)
                if guarded:
                    builds.append((unit, whole, trims, True, guarded))
            else:
                guarded = _guarded_sids(unit, [main.body[index] for index in kept], reach)
                builds.append((unit, kept, trims, False, guarded))
        source = (_CloneSource(main)
                  if len(builds) > 1 and _CloneSource.usable(main, reach.walks) else None)

        clones: list[ast.stmt] = []
        sliced: dict[str, list[ast.stmt]] = {}
        for position, (unit, kept, trims, is_whole, guarded) in enumerate(builds):
            # The unit's first member names the clone: its index is its own,
            # so no other unit can pick the same name.
            name = f'{CLONE_PREFIX}{unit[0][0]}{CLONE_SUFFIX}'
            clone = (source.build(kept, name, last=position == len(builds) - 1)
                     if source is not None else _build_clone(main, kept, name))
            _trim_helpers(clone, trims)
            forced = bool(guarded) and _force_conditional_writes(node, clone, guarded)
            if is_whole and not forced:
                # Nothing to gain: the clone would be ``main()`` itself.
                continue
            clones.append(clone)
            clones.extend(_bind_defaults(main.name, name))
            for _index, _sid, ctx in unit:
                sliced[_sid] = clone.body
                if is_whole:
                    self.skipped.pop(_sid, None)
                # The type pass has already run, so the two new literals are
                # stamped here — an unstamped node inside a stamped subtree
                # loses the type of everything above it.
                ctx.keys.append(stamp_lowering(ast.Constant(value='slice_main'), STR))
                ctx.values.append(stamp_lowering(ast.Constant(value=name), STR))

        if clones:
            insert_at = node.body.index(main) + 1
            node.body[insert_at:insert_at] = clones
        return sliced

    def _sliced_units(self, node: ast.Module, main: ast.FunctionDef,
                      entries: list[tuple[int, tuple[str, ast.Dict]]], reach: '_Reach',
                      ) -> 'list[tuple[_Unit, list[int] | None, list[_Trim]]]':
        """The units a backward slice serves, each with the statements it keeps.

        :param node: the lowered module
        :param main: the script's ``main()``
        :param entries: ``(index, (sid, context dict))`` in context order
        :param reach: the module's reachability cache
        :return: ``(unit, kept indexes, cut helpers)`` per sliced unit; empty
            when the module cannot be sliced at all (see
            :attr:`~SecuritySliceTransformer.module_skip`)
        """
        if security_slice_disabled():
            self.module_skip = 'disabled'
            return []
        scopes = _SliceScopes(node)
        main_key = scopes.scope_key_of(main)
        if main_key is None:
            self.module_skip = 'no_main_scope'
            return []
        export_decorators = export_names(node)
        reachable, unmodelled = _reachable_scopes(scopes, main_key, reach.walks,
                                                  export_decorators)
        for key in reachable:
            reason = unmodelled.get(key)
            if reason is not None:
                self.module_skip = f'{reason}:{key or "<module>"}'
                return []

        # An import and a definition are statements, so the statements alone
        # hold every one; the module's nodes are its own walk and the own walk
        # of every definition, most of which the scans above have made.
        statements = list(ast_walk.walk_statements(node))
        import_names = _module_imports(statements)
        nodes = list(itertools.chain(reach.walks.own(node), *(
            reach.walks.own(stmt) for stmt in statements
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)))))
        pyne_imported = _pynecore_imported_names(statements)
        rebound = _rebound_names(nodes)
        library_calls = frozenset((pyne_imported - rebound) | _MARKER_CALLS)
        aliases = _Aliases()
        collector = _Collector(scopes, aliases, import_names, library_calls, reach.walks)
        # Module level binds names too (``store = array.new_float(1)`` followed
        # by ``alias = store``), and both names denote the same object at
        # runtime, so its bindings join the alias classes as well.
        for key in ['', *reachable]:
            collector.record_aliases(key)
        helpers = _sliced_helpers(main, main_key, reachable, scopes, collector, nodes,
                                  rebound | pyne_imported, export_decorators, reach.walks)
        summaries = _function_summaries(
            collector, scopes, [key for key in reachable if key not in helpers], main_key)
        program = _Program(main, main_key, helpers, collector, aliases, summaries, reach,
                           scopes, export_decorators)
        if collector.unresolved is not None:
            self.module_skip = collector.unresolved
            return []

        plans: list[tuple[_Unit, list[int] | None, list[_Trim]]] = []
        for unit in _slice_units(entries, program.written_sids, self.skipped):
            keep_reads: set[str] = set()
            for _index, sid, ctx in unit:
                keep_reads |= {sid} | _sid_list(ctx, 'depends') | _sid_list(ctx, 'late_reads')
            write_sids = {sid for _index, sid, _ctx in unit}
            sliced = _Slicer(program, write_sids, keep_reads).slice()
            if sliced is None:
                for _index, sid, _ctx in unit:
                    self.skipped[sid] = 'nothing_dropped'
                continue
            plans.append((unit, *sliced))
        return plans


# --- module inspection ---


def _find_main(module: ast.Module) -> ast.FunctionDef | None:
    """The script's ``main`` entry point, if the module has one."""
    for stmt in module.body:
        if (isinstance(stmt, ast.FunctionDef) and stmt.name == 'main'
                and is_script_entry(stmt)):
            return stmt
    return None


def _find_contexts(module: ast.Module) -> ast.Dict | None:
    """The ``__security_contexts__`` dict literal, if the module has one."""
    for stmt in module.body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.value, ast.Dict)):
            continue
        target = stmt.targets[0]
        if isinstance(target, ast.Name) and target.id == '__security_contexts__':
            return stmt.value
    return None


def _sid_list(ctx: ast.Dict, name: str) -> set[str]:
    """A context's ``depends`` / ``late_reads`` sid list."""
    value = _ctx_get(ctx, name)
    if not isinstance(value, ast.List):
        return set()
    sids: set[str] = set()
    for elt in value.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            sids.add(elt.value)
    return sids


def _module_imports(statements: list[ast.AST]) -> frozenset[str]:
    """Names bound by the module's imports (every call through one is opaque).

    :param statements: Every statement of the module.
    :return: The bound names, ``lib`` left out.
    """
    names: set[str] = set()
    for stmt in statements:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                names.add(alias.asname or alias.name.split('.')[0])
    names.discard('lib')
    return frozenset(names)


def _unresolved_collection(node: ast.Call) -> bool:
    """Whether a call is a collection builtin mutating an unnameable id.

    ``lib.array.set(**args)`` mutates a collection the pass cannot name, so the
    mutation joins no alias class and the statement holding it would be dropped
    from a slice that reads the very collection it writes. The whole module's
    optimization is given up instead.
    """
    if not isinstance(node.func, ast.Attribute):
        return False
    collection = _collection_call(node.func)
    if collection is None:
        return False
    namespace, fname = collection
    if fname in _COLLECTION_READERS[namespace]:
        return False
    return _collection_target(node) is None


def _reachable_scopes(scopes: _SliceScopes, main_key: str, walks: _OwnWalks,
                      export_decorators: frozenset[str]) -> tuple[list[str], dict[str, str]]:
    """Scope keys of ``main`` and every user function it can reach.

    The one walk of each scope's own body that finds its callees also finds
    what keeps the scope from being modelled: the first construct the pass
    cannot classify (``unmodelled:<node type>``), or else a collection builtin
    called on an unnameable id (``unresolved_collection``,
    :func:`_unresolved_collection`).

    :return: The sorted scope keys, and per key that cannot be modelled, why.
    """
    seen = {main_key}
    work = [main_key]
    # A library's importers call its exports from outside ``main()``, so an export
    # is reached with no call of it in this module.
    for stmt in scopes.scope_body(main_key):
        if isinstance(stmt, ast.FunctionDef) and is_export(stmt, export_decorators):
            key = scopes.scope_key_of(stmt)
            if key is not None and key not in seen:
                seen.add(key)
                work.append(key)
    reasons: dict[str, str] = {}
    while work:
        key = work.pop()
        node = scopes.scope_node(key)
        unmodelled: str | None = None
        unresolved = False
        for sub in itertools.islice(walks.own(node), 1, None):
            if unmodelled is None and isinstance(sub, _UNMODELLED_NODES):
                unmodelled = type(sub).__name__
            if not isinstance(sub, ast.Call):
                continue
            if not unresolved and _unresolved_collection(sub):
                unresolved = True
            if not isinstance(sub.func, ast.Name):
                continue
            callee = scopes.func_key(sub.func.id, key)
            if callee is not None and callee not in seen:
                seen.add(callee)
                work.append(callee)
        # A nested definition is reachable through any call of it; its own body
        # is scanned when the call is found, but the definition's decorators and
        # defaults belong to the enclosing scope and are covered there.
        if unmodelled is not None:
            reasons[key] = f'unmodelled:{unmodelled}'
        elif unresolved:
            reasons[key] = 'unresolved_collection'
    return sorted(seen), reasons


# --- summaries and slicing ---


def _function_summaries(collector: _Collector, scopes: _SliceScopes,
                        reachable: list[str], main_key: str) -> dict[str, _Facts]:
    """Transitive read / write / mutate summary of every reachable function."""
    summaries: dict[str, _Facts] = {}
    for key in reachable:
        if key == main_key:
            continue
        body = scopes.scope_body(key)
        summaries[key] = collector.facts(list(body), key)
    for _ in range(_MAX_ROUNDS):
        changed = False
        for key, facts in summaries.items():
            for callee in list(facts.calls):
                other = summaries.get(callee)
                if other is not None and facts.absorb(other):
                    changed = True
                elif other is None and _EXTERNAL not in facts.reads:
                    facts.external()
                    changed = True
        if not changed:
            break
    return summaries


def _expand(facts: _Facts, summaries: dict[str, _Facts]) -> _Facts:
    """Fold the summaries of the functions a statement calls into its facts.

    A name a callee binds itself is rebound in the callee's own frame: no
    statement of the caller reads it, and another call of the same function
    runs in a frame of its own, its persistent state that of its own call site
    (see the function isolation pass). What a callee rebinds is the statement's
    write only when the name belongs to a scope outside the callees (a
    ``nonlocal`` / ``global`` write); what it mutates always is.
    """
    seen: set[str] = set()
    work = list(facts.calls)
    while work:
        key = work.pop()
        if key in seen:
            continue
        seen.add(key)
        other = summaries.get(key)
        if other is None:
            facts.external()
            continue
        facts.absorb(other)
        work.extend(other.calls)
    if seen:
        facts.writes = {name for name in facts.writes if not _bound_in(name, seen)}
    return facts


def _bound_in(qualified: str, keys: set[str]) -> bool:
    """Whether a qualified name belongs to one of the scopes or to a scope nested in one.

    :param qualified: a name as :meth:`_SliceScopes.qualify` spells it
    :param keys: function scope keys
    """
    scope = qualified.partition('\x00')[0]
    while scope:
        if scope in keys:
            return True
        scope = scope.rpartition('.')[0]
    return False


def _skip_reason(sid: str, ctx: ast.Dict, written_sids: set[str]) -> str | None:
    """Why this context may not get a clone at all, or None when it may.

    Excluded: the plain-OHLCV fast path (which already skips ``main()``
    entirely) and a write block that does not sit in ``main()`` itself.

    A context whose symbol or timeframe is only resolved at runtime is NOT
    excluded: the slice is of ``main()``'s statements, which are the same
    whatever the resolved feed turns out to be, and the child picks its clone
    from the context meta the chart hands it when the process is spawned —
    after the deferred resolution, on the very same path as a static context.
    """
    if _ctx_get(ctx, 'ohlcv_fields') is not None:
        return 'ohlcv_passthrough'
    if sid not in written_sids:
        return 'write_block_outside_main'
    return None


def _ctx_group(ctx: ast.Dict) -> int | None:
    """A context's compile-time group ordinal, if it has one."""
    value = _ctx_get(ctx, 'group')
    if isinstance(value, ast.Constant) and isinstance(value.value, int):
        return value.value
    return None


#: Library functions whose own state is per EXECUTION rather than per bar — a
#: ``varip`` slot the child's re-tick rollback leaves alone, so a period whose
#: developing rounds are skipped would reach them a different number of times.
#: ``ta.valuewhen`` pushes its occurrence ring once per execution (see
#: ``lib/ta.py``); ``math.sum``'s machine is a self-restoring ``var`` slot the
#: rollback puts back whole, so its value does not depend on the count.
_PER_EXECUTION_LIB_CALLS = frozenset({'valuewhen'})

#: Pure Python builtins a call may name without a body to read: none of them
#: touches state of the script, so an unresolved one is not opaque. The list is
#: explicit rather than ``dir(builtins)`` — a builtin that runs arbitrary code
#: (``eval``, ``exec``, ``getattr``) must stay unresolvable.
_SAFE_BUILTIN_CALLS = frozenset({
    'abs', 'all', 'any', 'bool', 'dict', 'enumerate', 'filter', 'float', 'int',
    'len', 'list', 'map', 'max', 'min', 'range', 'reversed', 'round', 'set',
    'sorted', 'str', 'sum', 'tuple', 'zip',
})


def _is_varip_annotation(annotation: ast.expr) -> bool:
    """Whether an annotation declares a ``varip`` (``IBPersistent``) variable."""
    if isinstance(annotation, ast.Name):
        return annotation.id in VARIP_TYPES
    if isinstance(annotation, ast.Subscript) and isinstance(annotation.value, ast.Name):
        return annotation.value.id in VARIP_TYPES
    if isinstance(annotation, ast.Attribute):
        return annotation.attr in VARIP_TYPES
    return False


def _pynecore_imported_names(nodes: Iterable[ast.AST]) -> set[str]:
    """Names an import of the PYNECORE package binds.

    Such a name stands for a library function, and the library's per-execution
    state is enumerated (:data:`_PER_EXECUTION_LIB_CALLS`), so a call through it
    needs no body — the same trust the ``lib``-rooted attribute spelling gets.
    An import of any other module binds a body this module does not hold and is
    not in here (:func:`_import_bindings`).

    :param nodes: Every node (or every statement) of the lowered module.
    :return: The bound names.
    """
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= _import_bindings(node, pynecore=True)
    return names


def _import_bindings(node: ast.Import | ast.ImportFrom, pynecore: bool) -> set[str]:
    """Names an import binds from the pynecore package, or from any other module.

    :param node: The import.
    :param pynecore: Whether the pynecore bindings are asked for, or the others.
    :return: The bound names.
    """
    if isinstance(node, ast.ImportFrom):
        if _is_pynecore_module(node.module) != pynecore:
            return set()
        return {alias.asname or alias.name.split('.')[0] for alias in node.names}
    return {alias.asname or alias.name.split('.')[0] for alias in node.names
            if _is_pynecore_module(alias.name) == pynecore}


def _is_pynecore_module(module: str | None) -> bool:
    """Whether a module path names the PyneCore package itself."""
    return module is not None and (module == 'pynecore'
                                   or module.startswith('pynecore.'))


def _declares_varip(stmts: list[ast.stmt], funcs: dict[str, list[ast.AST]],
                    rebound: set[str], pyne_imported: set[str], walks: _OwnWalks) -> bool:
    """Whether the code these statements RUN carries ``varip`` state.

    The child's re-tick rollback restores the state VECTOR; ``varip``
    (``IBPersistent``) slots are deliberately outside it
    (``core/instance_state.py``), so a period whose developing rounds are
    skipped would end on a different number. Ordinary Python storage is outside
    the rollback too, and is not searched for here: the language rule forbids it
    (:mod:`~pynecore.transformers.outer_write` — an object created outside a
    function cannot be modified inside one), so the only state left is the one
    this scan enumerates.

    The scan has to be COMPLETE over the code the child can execute, so a call
    is followed only when its callee is statically visible:

    - a ``lib``-rooted (or pynecore-import-rooted) attribute chain whose
      attribute is not in :data:`_PER_EXECUTION_LIB_CALLS` — a library function,
      whose own per-execution state is enumerated and which never calls back
      into script code,
    - a bare ``Name`` the module defines with a ``def``, whose body — EVERY
      definition of that name — is then scanned with the same rules,
    - a bare ``Name`` bound by a pynecore import, one of the protocol / marker
      calls the earlier passes emit (:data:`_PROTOCOL_CALLS`,
      :data:`_MARKER_CALLS`), or one of the pure builtins in
      :data:`_SAFE_BUILTIN_CALLS`.

    A name an assignment, a parameter or a non-pynecore import also binds
    (``rebound``) is never resolved: it may shadow any of the above. Every other
    callee shape is unresolvable, and an unresolvable callee gives the skip up.

    :param stmts: The statements to scan.
    :param funcs: The module's function bodies by name (nested ones included).
    :param rebound: Names an assignment, parameter or foreign import binds.
    :param pyne_imported: Names an import of the pynecore package binds.
    :param walks: The module's own-walk cache.
    :return: Whether state outside the rollback is reachable.
    """
    seen: set[int] = set()
    work: list[ast.AST] = []
    for stmt in stmts:
        work.extend(_stmt_nodes(stmt))
    while work:
        node = work.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        for sub in walks.own(node):
            if isinstance(sub, ast.AnnAssign) and _is_varip_annotation(sub.annotation):
                return True
            if isinstance(sub, (ast.Global, ast.Nonlocal)):
                return True
            if not isinstance(sub, ast.Call):
                continue
            func = sub.func
            if isinstance(func, ast.Name):
                if func.id in rebound or func.id in _PER_EXECUTION_LIB_CALLS:
                    return True
                bodies = funcs.get(func.id)
                if bodies:
                    work.extend(bodies)
                elif func.id not in pyne_imported and func.id not in _PROTOCOL_CALLS \
                        and func.id not in _MARKER_CALLS \
                        and func.id not in _SAFE_BUILTIN_CALLS:
                    return True
            elif isinstance(func, ast.Attribute):
                if func.attr in _PER_EXECUTION_LIB_CALLS:
                    return True
                root = _chain_root_name(func)
                if root is None or root in rebound \
                        or not (root == 'lib' or root in pyne_imported):
                    return True
            else:
                # Neither a name nor an attribute chain: nothing to resolve.
                return True
    return False


def _chain_root_name(node: ast.expr) -> str | None:
    """The base ``Name`` id of an attribute chain, or None when it has none."""
    root: ast.expr = node
    while isinstance(root, ast.Attribute):
        root = root.value
    return root.id if isinstance(root, ast.Name) else None


#: What :func:`_rebound_names` reads off a node, by its class
_REBIND_NONE = 0
_REBIND_IMPORT = 1
_REBIND_PARAMS = 2
_REBIND_TARGETS = 3
_REBIND_TARGET = 4
_REBIND_WITH = 5

_rebind_kinds: dict[type, int] = {}


def _rebind_kind(cls: type) -> int:
    """The :func:`_rebound_names` kind of a node class, decided once per class."""
    kind = _rebind_kinds.get(cls)
    if kind is None:
        if issubclass(cls, (ast.Import, ast.ImportFrom)):
            kind = _REBIND_IMPORT
        elif issubclass(cls, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            kind = _REBIND_PARAMS
        elif issubclass(cls, ast.Assign):
            kind = _REBIND_TARGETS
        elif issubclass(cls, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor,
                              ast.comprehension)):
            kind = _REBIND_TARGET
        elif issubclass(cls, ast.withitem):
            kind = _REBIND_WITH
        else:
            kind = _REBIND_NONE
        _rebind_kinds[cls] = kind
    return kind


def _rebound_names(nodes: Iterable[ast.AST]) -> set[str]:
    """Names an assignment, a parameter, or a ``for``/``with``/comprehension
    target binds.

    A call through one of them is not resolvable by name, so
    :func:`_declares_varip` gives its context up rather than guess. Parameters
    belong here even though the R1 rule of :func:`_declares_varip` already
    rejects an unresolvable Name call: a parameter may SHADOW a resolvable name — a
    callable passed as ``abs`` shadows the builtin, a helper's ``src`` shadows
    a module-level ``def src`` — and the shadowed spelling would otherwise
    answer for the value actually passed in.

    An import of a NON-pynecore module belongs here for the same reason: ``from
    helper import abs`` and ``import helper as abs`` both bind an opaque user
    callable to a spelling :data:`_SAFE_BUILTIN_CALLS` would otherwise trust as
    a builtin, and the attribute root of ``helper.counter()`` is the same name.

    :param nodes: Every node of the lowered module.
    :return: The bound names.
    """
    names: set[str] = set()
    kinds = _rebind_kinds
    # The kind check stands in for the type narrowing
    untyped: Iterable[Any] = nodes
    for node in untyped:
        kind = kinds.get(node.__class__)
        if kind is None:
            kind = _rebind_kind(node.__class__)
        if kind == _REBIND_NONE:
            continue
        if kind == _REBIND_IMPORT:
            names |= _import_bindings(node, pynecore=False)
            continue
        if kind == _REBIND_PARAMS:
            args = node.args
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs,
                        args.vararg, args.kwarg]:
                if arg is not None:
                    names.add(arg.arg)
            continue
        if kind == _REBIND_TARGETS:
            targets = node.targets
        elif kind == _REBIND_TARGET:
            targets = [node.target]
        else:
            vars_ = node.optional_vars
            targets = [vars_] if vars_ is not None else []
        for target in targets:
            for sub in ast_walk.walk(target):
                if isinstance(sub, ast.Name):
                    names.add(sub.id)
    return names


#: The contexts one clone is built for: ``(index, sid, context dict)`` each.
_Unit = list[tuple[int, str, ast.Dict]]

#: Test deciding whether a node IS the target whose reachability is judged: the
#: sid's ``__sec_write__`` call (:func:`_sid_write`) or, while the static call
#: chain is followed, one exact call node (:func:`_same_node`).
_Hit = Callable[[ast.AST], bool]


def _sid_write(sid: str) -> _Hit:
    """A target test matching any ``__sec_write__`` call of ``sid``."""

    def hit(node: ast.AST) -> bool:
        return _protocol_sid(node, '__sec_write__') == sid

    return hit


def _same_node(target: ast.AST) -> _Hit:
    """A target test matching one exact node."""

    def hit(node: ast.AST) -> bool:
        return node is target

    return hit


def _contains_write(node: ast.AST, hit: _Hit) -> bool:
    """Whether ``node`` itself or one of its own descendants is the target."""
    return hit(node) or any(hit(sub) for sub in _walk_own(node))


def _has_exit(stmt: ast.stmt) -> bool:
    """Whether ``stmt`` can end the round before the next statement."""
    return any(isinstance(sub, _WRITE_SKIPPING_NODES) for sub in [stmt, *_walk_own(stmt)])


def _expr_unguarded(node: ast.AST, hit: _Hit) -> bool:
    """Whether the target stands under no expression-level branch inside ``node``.

    The two expression-level branches are ``IfExp`` and the short-circuit
    ``BoolOp``: a target in a branch of the first or in a later operand of the
    second is evaluated only for some values of what precedes it, so it is
    guarded. The ``IfExp``'s test and the ``BoolOp``'s first operand always
    run. A target standing in a call argument or in an
    operand of a plain operator is not guarded at all. A lambda or a
    comprehension answers False as well: when its body runs is not visible here.

    :param node: The node holding the target.
    :param hit: The target test.
    :return: Whether the target is free of expression-level guards.
    """
    if hit(node):
        return True
    if isinstance(node, ast.IfExp):
        # Only the test itself runs unconditionally.
        return (_contains_write(node.test, hit)
                and not any(_contains_write(branch, hit)
                            for branch in (node.body, node.orelse))
                and _expr_unguarded(node.test, hit))
    if isinstance(node, ast.BoolOp):
        # Only the first operand runs whatever the others evaluate to.
        first = node.values[0]
        return (_contains_write(first, hit)
                and not any(_contains_write(value, hit) for value in node.values[1:])
                and _expr_unguarded(first, hit))
    if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp,
                         ast.DictComp, ast.GeneratorExp)):
        return False
    for child in ast_walk.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if _contains_write(child, hit) and not _expr_unguarded(child, hit):
            return False
    return True


def _write_unconditional(stmts: list[ast.stmt], hit: _Hit) -> bool:
    """Whether the target runs on EVERY execution of ``stmts``.

    ``closed_shift`` says the context's value is the same on every chart bar of
    one HTF period, so the period's later developing rounds may be skipped —
    which also means their WRITE is skipped. That is only unobservable while the
    write is unconditional: a ``if close <= open: return`` ahead of it (an exit
    node the slicer keeps on purpose) is decided by the child's DEVELOPING bar,
    so it can turn from skipping the write to performing it inside one period,
    and the skipped round would leave the previous period's value standing.

    The rule is therefore purely structural: the target must stand in a TOP-LEVEL
    statement of ``stmts``, with no early exit (:data:`_WRITE_SKIPPING_NODES`) reachable
    ahead of it, and with no branch of any kind around it — no ``if``, no
    ``IfExp``, no short-circuit ``BoolOp``, no loop, no ``with``, no ``try``.
    The only ``if`` that is not a user branch is the protocol's own
    ``__active_security__`` dispatch (:func:`_is_dispatch_test`): the child
    always has its own sid active, so that body runs on every round. A target the
    scan does not find at all answers False.

    This scan never enters a nested ``def``; a write standing in a helper body
    is judged by :meth:`_Reach.write_reached`, which follows the call chain.

    :param stmts: The statements the child runs, in order.
    :param hit: The target test.
    :return: Whether the target is unconditional.
    """
    for stmt in stmts:
        # A nested ``def`` only binds a name here (:func:`_stmt_nodes`), so
        # neither its write nor its ``return`` belongs to this statement list.
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if any(hit(sub) for sub in _walk_own(stmt)):
            return _stmt_unconditional(stmt, hit)
        if _has_exit(stmt):
            return False
    return False


def _stmt_unconditional(stmt: ast.stmt, hit: _Hit) -> bool:
    """Whether the statement holding the target performs it on every run.

    :param stmt: The statement holding the target.
    :param hit: The target test.
    :return: Whether the target is unconditional within ``stmt``.
    """
    if _holds_write(stmt, hit):
        return _expr_unguarded(stmt, hit)
    if not isinstance(stmt, ast.If):
        return False
    if _contains_write(stmt.test, hit):
        # A target inside the test itself runs before the branch is taken.
        return _expr_unguarded(stmt.test, hit)
    if any(_contains_write(sub, hit) for sub in stmt.orelse):
        return False
    if any(_contains_write(sub, hit) for sub in stmt.body):
        if not (_is_dispatch_test(stmt.test) and not stmt.orelse):
            return False
        return _write_unconditional(stmt.body, hit)
    return True


def _is_dispatch_test(test: ast.expr) -> bool:
    """Whether ``test`` is the protocol's own ``__active_security__`` dispatch."""
    return any(isinstance(sub, ast.Name) and sub.id == '__active_security__'
               for sub in ast_walk.walk(test))


def _holds_write(stmt: ast.stmt, hit: _Hit) -> bool:
    """Whether a simple statement holds the target itself."""
    if not isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign,
                             ast.Return)):
        return False
    return any(hit(sub) for sub in _walk_own(stmt))


class _OwnFacts:
    """What one statement runs itself, nested definitions left out.

    :ivar node: the statement (held so its id cannot be reused while cached)
    :ivar ids: ids of the nodes :func:`_walk_own` yields for it
    :ivar sids: sids of the ``__sec_write__`` calls among them
    :ivar returns: whether an early exit (:data:`_EXIT_NODES`) stands in it
    :ivar exits: whether a write-skipping node (:data:`_WRITE_SKIPPING_NODES`)
        stands in it
    """

    __slots__ = ('node', 'ids', 'sids', 'returns', 'exits')

    def __init__(self, stmt: ast.stmt, walk: list[ast.AST]) -> None:
        # ``walk`` is the statement's own walk (:meth:`_OwnWalks.own`), which
        # starts with the statement itself.
        self.node = stmt
        self.ids: set[int] = set()
        self.sids: set[str] = set()
        for sub in itertools.islice(walk, 1, None):
            self.ids.add(id(sub))
            sid = _protocol_sid(sub, '__sec_write__')
            if sid is not None:
                self.sids.add(sid)
        self.returns = any(isinstance(sub, _EXIT_NODES) for sub in walk)
        self.exits = any(isinstance(sub, _WRITE_SKIPPING_NODES) for sub in walk)


def _whole_walk(node: ast.AST, walks: _OwnWalks) -> Iterator[ast.AST]:
    """The nodes :func:`ast_walk.walk` yields for ``node``, in another order.

    They are the node's own walk, then the own walk of every definition nested
    in it — and a definition only ever stands in a statement list, so the
    statements, handlers and cases of each own walk are where they are found.

    :param node: The node to walk.
    :param walks: The module's own-walk cache.
    :return: Every node of the tree, each as often as :func:`ast_walk.walk`
        yields it.
    """
    pending = [node]
    while pending:
        own = walks.own(pending.pop())
        yield from own
        for sub in own:
            if isinstance(sub, (ast.stmt, ast.excepthandler, ast.match_case)):
                for child in ast_walk.iter_child_statements(sub):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        pending.append(child)


class _WholeFacts:
    """Everything one statement holds, nested definitions included.

    :ivar node: the statement (held so its id cannot be reused while cached)
    :ivar ids: ids of every node :func:`ast_walk.walk` yields for it
    :ivar defs: the function definitions in it, by name
    :ivar params: the parameter names any of them declares
    :ivar calls: the calls through a bare ``Name``, by that name, in walk order
    :ivar exempt: ids of the ``Name`` nodes standing in callee position
    :ivar loose: per name, the ids of the ``Name`` nodes of it outside callee
        position in this statement
    """

    __slots__ = ('node', 'ids', 'defs', 'params', 'calls', 'exempt', 'loose')

    def __init__(self, stmt: ast.stmt, walks: _OwnWalks) -> None:
        self.node = stmt
        self.ids: set[int] = set()
        self.defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        self.params: set[str] = set()
        self.calls: dict[str, list[ast.Call]] = {}
        names: list[ast.Name] = []
        for sub in _whole_walk(stmt, walks):
            self.ids.add(id(sub))
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    self.calls.setdefault(sub.func.id, []).append(sub)
            elif isinstance(sub, ast.Name):
                names.append(sub)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.defs.setdefault(sub.name, []).append(sub)
            elif isinstance(sub, ast.arg):
                self.params.add(sub.arg)
        self.exempt = {id(call.func) for calls in self.calls.values() for call in calls}
        self.loose: dict[str, list[int]] = {}
        for name in names:
            if id(name) not in self.exempt:
                self.loose.setdefault(name.id, []).append(id(name))


class _Reach:
    """Whether a context's write runs on every execution of the child's code.

    The same statements are judged over and over: every unit of a module asks
    about ``main()``'s statements it keeps, and every link of a static call
    chain about the statements of the scope the link stands in. What a
    statement holds does not depend on the question, so its two walks are made
    once and cached (:class:`_OwnFacts`, :class:`_WholeFacts`), and so is the
    verdict of :func:`_stmt_unconditional` per statement and target.

    The caches are keyed by node identity, so one instance only serves code
    that does not change while it is asked about: ``main()``, which no pass of
    this module edits, and the clones once they are finished.
    """

    def __init__(self, walks: _OwnWalks) -> None:
        self.walks = walks
        self._own: dict[int, _OwnFacts] = {}
        self._whole: dict[int, _WholeFacts] = {}
        self._rules: dict[tuple[int, int | str], bool] = {}

    def own(self, stmt: ast.stmt) -> _OwnFacts:
        """The :class:`_OwnFacts` of a statement."""
        facts = self._own.get(id(stmt))
        if facts is None:
            facts = self._own[id(stmt)] = _OwnFacts(stmt, self.walks.own(stmt))
        return facts

    def whole(self, stmt: ast.stmt) -> _WholeFacts:
        """The :class:`_WholeFacts` of a statement."""
        facts = self._whole.get(id(stmt))
        if facts is None:
            facts = self._whole[id(stmt)] = _WholeFacts(stmt, self.walks)
        return facts

    def write_reached(self, stmts: list[ast.stmt], sid: str) -> bool:
        """Whether the sid's write runs on every execution of ``stmts``.

        The statement-level rule answers first, for a write standing in
        ``stmts`` itself. A write inside a helper body — what the lowered
        scripts actually emit, since :mod:`.security` puts the protocol block
        where the call is written — is then judged along the static call chain
        (:meth:`_node_reached`). One sid belongs to ONE call site there: the
        isolation pass gives every call of a helper its own copy of the def
        (``get_ma_htf__pyne_inst<N>``) and the security pass numbers the sids
        per copy, so the write node is unique and the chain is unambiguous. Two
        write nodes for one sid would not be, and answer False.

        :param stmts: The statements the child runs, in order.
        :param sid: The context's id.
        :return: Whether the write is unconditional.
        """
        hit = _sid_write(sid)
        if self._unconditional(stmts, sid, hit):
            return True
        targets = [call for stmt in stmts
                   for call in self.whole(stmt).calls.get('__sec_write__', ()) if hit(call)]
        if len(targets) != 1:
            return False
        return self._node_reached(targets[0], stmts, frozenset())

    def _unconditional(self, stmts: list[ast.stmt], key: int | str, hit: _Hit) -> bool:
        """:func:`_write_unconditional`, read from the cached facts.

        :param stmts: The statements the child runs, in order.
        :param key: What ``hit`` matches: a sid, or the id of one exact node.
        :param hit: The target test.
        :return: Whether the target is unconditional.
        """
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            own = self.own(stmt)
            if key in (own.sids if isinstance(key, str) else own.ids):
                rule = (id(stmt), key)
                verdict = self._rules.get(rule)
                if verdict is None:
                    verdict = self._rules[rule] = _stmt_unconditional(stmt, hit)
                return verdict
            if own.exits:
                return False
        return False

    def _def_chain(self, body: list[ast.stmt],
                   target: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef] | None:
        """The nested ``def``s standing between ``body`` and ``target``.

        An empty list means the target stands in ``body`` itself; ``None`` means
        the chain is not one this pass models — the target is not in ``body`` at
        all, or it is reached only through a ``def`` that is not a top-level
        statement of its scope (a ``def`` inside an ``if`` binds its name
        conditionally).

        :param body: The scope's statement list.
        :param target: The node to reach.
        :return: The defs from the outermost to the innermost, or ``None``.
        """
        key = id(target)
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if key not in self.whole(stmt).ids:
                    continue
                inner = self._def_chain(stmt.body, target)
                if inner is None:
                    # In a decorator or a default, or behind a conditional ``def``.
                    return None
                return [stmt, *inner]
            if key in self.whole(stmt).ids:
                return []
        return None

    def _def_called_unconditionally(self, func: ast.FunctionDef | ast.AsyncFunctionDef,
                                    body: list[ast.stmt], seen: frozenset[str]) -> bool:
        """Whether ``func``'s body runs on every execution of ``body``.

        The callee resolution is the closed R1 rule of the ``varip`` scan
        (:func:`_declares_varip`) narrowed to the one shape this pass can
        follow: a bare ``Name`` that resolves to this very ``def``. Anything
        else about the name makes it unresolvable and the answer False — a
        second ``def`` or an assignment binding it, a parameter shadowing it, or
        a reference outside callee position (``cb = helper``), which would let
        the body run from a place the scan does not see. Every call site must
        then run on every execution of ``body`` itself (:meth:`_node_reached`),
        so one conditional call cannot weaken the others; recursion answers
        False through ``seen``.

        :param func: The definition whose body holds the target.
        :param body: The scope the definition stands in.
        :param seen: Names already being resolved on this chain.
        :return: Whether the body is entered on every execution of ``body``.
        """
        name = func.name
        if name in seen:
            return False
        seen = seen | {name}
        facts = [self.whole(stmt) for stmt in body]
        calls: list[ast.Call] = []
        for whole in facts:
            if name in whole.params or any(node is not func for node in whole.defs.get(name, ())):
                return False
            # A node may stand in two statements, so a reference is in callee
            # position when ANY statement of the scope calls through it.
            for ref in whole.loose.get(name, ()):
                if not any(ref in other.exempt for other in facts):
                    return False
            calls.extend(whole.calls.get(name, ()))
        if not calls:
            return False
        return all(self._node_reached(call, body, seen) for call in calls)

    def _node_reached(self, target: ast.AST, body: list[ast.stmt],
                      seen: frozenset[str]) -> bool:
        """Whether ``target`` runs on every execution of ``body``.

        Either the target stands in ``body`` itself, and the statement-level
        rule decides (:func:`_write_unconditional`), or it stands in a nested
        ``def``, and both links have to hold: the target must run on every
        execution of that def's body, and the def must be entered on every
        execution of ``body`` (:meth:`_def_called_unconditionally`). Applied
        recursively, this walks up to the clone's top level.

        :param target: The node to reach.
        :param body: The scope's statement list.
        :param seen: Names already being resolved on this chain.
        :return: Whether the target runs on every execution of ``body``.
        """
        chain = self._def_chain(body, target)
        if chain is None:
            return False
        if not chain:
            return self._unconditional(body, id(target), _same_node(target))
        outer = chain[0]
        return (self._node_reached(target, outer.body, seen)
                and self._def_called_unconditionally(outer, body, seen))


def _guarded_sids(unit: list[tuple[int, str, ast.Dict]], stmts: list[ast.stmt],
                  reach: _Reach) -> set[str]:
    """The unit's contexts whose write does not run on every execution of ``stmts``.

    A plain-OHLCV member is never among them: its child does not run the
    clone at all.

    :param unit: ``(index, sid, context dict)`` per member
    :param stmts: The statements the child runs, in order.
    :param reach: The module's reachability cache.
    :return: The sids whose write is guarded.
    """
    return {sid for _index, sid, ctx in unit
            if _ctx_get(ctx, 'ohlcv_fields') is None and not reach.write_reached(stmts, sid)}


def _finalize_closed_shift(module: ast.Module, contexts: ast.Dict,
                           sliced: dict[str, list[ast.stmt]], reach: _Reach) -> None:
    """Clear ``closed_shift`` wherever the child's rounds are observable.

    Two reasons, both of them about the CODE the child runs and not about the
    expression's value: ``varip`` state, and a write that does not run on every
    round (:func:`_write_unconditional`).

    The flag the security transformer emits says the context's VALUE cannot
    change inside an HTF period. What makes skipping the period's developing
    rounds unobservable is the child's re-tick rollback — and ``varip`` state is
    deliberately outside it (``core/instance_state.py``), so a counter in the
    code the child runs would end the period on a different number. The decision
    belongs here because only the slicer knows WHAT the child runs: its own
    clone's kept statements, or the whole ``main()`` when it got no clone.

    Ordinary Python storage at module level is outside the rollback as well, and
    is not analysed here: the language rule enforced by
    :mod:`~pynecore.transformers.outer_write` makes writing such an object from
    inside a function a compile error, so a script that reaches this point has
    none. What a write through an alias or through a parameter does is
    documented as unpredictable, not proven safe.

    :param module: The lowered module.
    :param contexts: The ``__security_contexts__`` dict literal.
    :param sliced: Per sid, the statements its clone kept (see
        :meth:`SecuritySliceTransformer._emit_clones`).
    :param reach: The module's reachability cache.
    """
    candidates = [(sid, ctx) for sid, ctx in _iter_contexts(contexts)
                  if _ctx_closed_shift(ctx) is not None]
    if not candidates:
        return
    # One walk of the module, clones included, serves all three scans.
    nodes = list(ast_walk.walk(module))
    funcs: dict[str, list[ast.AST]] = {}
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.setdefault(node.name, []).append(node)
    rebound = _rebound_names(nodes)
    pyne_imported = _pynecore_imported_names(nodes)
    main = _find_main(module)
    whole: bool | None = None
    # The members of a group share one clone body, so its scan is made once.
    varip: dict[int, bool] = {}
    for sid, ctx in candidates:
        stmts = sliced.get(sid)
        if stmts is None:
            if main is None:
                observable = True
            else:
                if whole is None:
                    whole = _declares_varip(list(main.body), funcs, rebound,
                                            pyne_imported, reach.walks)
                observable = whole or not reach.write_reached(main.body, sid)
        else:
            declares = varip.get(id(stmts))
            if declares is None:
                declares = varip[id(stmts)] = _declares_varip(stmts, funcs, rebound,
                                                               pyne_imported, reach.walks)
            observable = declares or not reach.write_reached(stmts, sid)
        if observable:
            value = _ctx_closed_shift(ctx)
            assert value is not None
            value.value = False


def _ctx_closed_shift(ctx: ast.Dict) -> ast.Constant | None:
    """The context's ``closed_shift`` literal, only while it says True."""
    value = _ctx_get(ctx, 'closed_shift')
    if isinstance(value, ast.Constant) and value.value is True:
        return value
    return None


def _slice_units(entries: list[tuple[int, tuple[str, ast.Dict]]],
                 written_sids: set[str],
                 skipped: dict[str, str]) -> list[list[tuple[int, str, ast.Dict]]]:
    """Split the module's contexts into the units one clone is built for.

    A context without a group is a unit of its own, as before. The contexts of
    one group share a single clone: they resolve to the same feed, so one child
    can serve all of them, and the clone must then hold every member's write
    block and every member's reads.

    A member the pass cannot slice at all (a write block outside ``main()``)
    takes the whole group down with it — the group's child
    would be missing that member's value. A plain-OHLCV member does NOT: its
    write block is a single trivial statement the group clone simply keeps. A
    group of nothing but plain-OHLCV members gets no clone, because its child
    never runs ``main()`` in the first place.

    :param entries: ``(index, (sid, context dict))`` in context order
    :param written_sids: sids whose write block stands in ``main()``
    :param skipped: filled with the per-sid reason wherever no clone is built
    :return: the units, each a list of ``(index, sid, context dict)``
    """
    reasons: dict[str, str | None] = {}
    groups: dict[int, list[tuple[int, str, ast.Dict]]] = {}
    ordered: list[tuple[int, str, ast.Dict, int | None]] = []
    for index, (sid, ctx) in entries:
        reasons[sid] = _skip_reason(sid, ctx, written_sids)
        group = _ctx_group(ctx)
        ordered.append((index, sid, ctx, group))
        if group is not None:
            groups.setdefault(group, []).append((index, sid, ctx))

    units: list[list[tuple[int, str, ast.Dict]]] = []
    emitted: set[int] = set()
    for index, sid, ctx, group in ordered:
        if group is None:
            reason = reasons[sid]
            if reason is not None:
                skipped[sid] = reason
            else:
                units.append([(index, sid, ctx)])
            continue
        if group in emitted:
            continue
        emitted.add(group)
        members = groups[group]
        blocking = [s for _i, s, _c in members
                    if reasons[s] is not None and reasons[s] != 'ohlcv_passthrough']
        sliceable = [s for _i, s, _c in members if reasons[s] is None]
        if blocking or not sliceable:
            for _i, member, _c in members:
                skipped[member] = reasons[member] or 'group_unsliceable'
            continue
        units.append(members)
    return units


def _whole_units(entries: list[tuple[int, tuple[str, ast.Dict]]],
                 covered: set[str]) -> list[list[tuple[int, str, ast.Dict]]]:
    """The units no sliced clone serves, grouped the way their children are.

    Nothing blocks a unit here: a clone of the whole ``main()`` holds every
    write block ``main()`` does, whatever kind of context it belongs to.

    :param entries: ``(index, (sid, context dict))`` in context order
    :param covered: sids a sliced clone already serves
    :return: the remaining units, each a list of ``(index, sid, context dict)``
    """
    units: list[list[tuple[int, str, ast.Dict]]] = []
    by_group: dict[int, list[tuple[int, str, ast.Dict]]] = {}
    for index, (sid, ctx) in entries:
        if sid in covered:
            continue
        group = _ctx_group(ctx)
        if group is None:
            units.append([(index, sid, ctx)])
        elif group in by_group:
            by_group[group].append((index, sid, ctx))
        else:
            by_group[group] = [(index, sid, ctx)]
            units.append(by_group[group])
    return units


def _stmt_nodes(stmt: ast.stmt) -> list[ast.AST]:
    """The nodes of a top-level statement that RUN when the statement runs.

    A nested ``def`` only binds a name here: what its body reads and writes
    materializes at the call sites, through the function summaries.
    """
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        spec = stmt.args
        defaults: list[ast.AST] = [d for d in spec.defaults]
        defaults += [d for d in spec.kw_defaults if d is not None]
        return list(stmt.decorator_list) + defaults
    return [stmt]


class _Body:
    """The statements of ``main()`` or of one helper, as the slice sees them.

    :ivar node: the function
    :ivar key: its scope key
    :ivar entries: the facts of each statement of its body
    :ivar params: the names of its parameters, in order
    :ivar fixed: the parameters some call gives an argument that does more than
        read, so the helper keeps them
    :ivar return_at: position of its ``return``, if it has one
    :ivar returns: per element of the returned value, the names it reads and
        their alias classes; None for one that does more than read, which the
        statement's own facts hold
    :ivar unpackable: whether the returned value is a tuple written out, so an
        element of it can be left out alone
    """

    __slots__ = ('node', 'key', 'entries', 'params', 'fixed', 'return_at', 'returns',
                 'unpackable')

    def __init__(self, node: ast.FunctionDef, key: str) -> None:
        self.node = node
        self.key = key
        self.entries: list[_StmtIndex] = []
        self.params = [arg.arg for arg in node.args.args]
        self.fixed: set[str] = set()
        self.return_at: int | None = None
        self.returns: list[tuple[set[str], set[str]] | None] = []
        self.unpackable = False


def _returned_elements(value: ast.expr | None) -> list[ast.expr]:
    """The elements of a returned value: those of a tuple written out, or the value."""
    if value is None:
        return []
    if _is_unpackable(value):
        assert isinstance(value, ast.Tuple)
        return value.elts
    return [value]


def _is_unpackable(value: ast.expr | None) -> bool:
    """Whether a returned value is a tuple whose every element is written out."""
    return (isinstance(value, ast.Tuple)
            and not any(isinstance(elt, ast.Starred) for elt in value.elts))


def _sliced_helpers(main: ast.FunctionDef, main_key: str, reachable: list[str],
                    scopes: _SliceScopes, collector: _Collector, nodes: list[ast.AST],
                    bound: set[str], export_decorators: frozenset[str],
                    walks: _OwnWalks) -> dict[str, ast.FunctionDef]:
    """The functions of ``main()`` whose bodies a slice may cut.

    A helper qualifies when every use of it is known: its name means nothing
    else in the module and is only ever called, from ``main()`` or from another
    such helper, with arguments that each bind one parameter. Its body must run
    from top to bottom: one ``return`` at most, not inside a block, and no
    definition or scope declaration. Any other function is kept as it is.

    :param main: the script's ``main()``
    :param main_key: its scope key
    :param reachable: keys of the scopes ``main()`` reaches
    :param scopes: the module's scopes
    :param collector: the module's fact collector
    :param nodes: every node of the module
    :param bound: the names an assignment, a parameter or an import binds
    :param export_decorators: the names of the export decorator
    :param walks: the module's own-walk cache
    :return: the helpers by scope key, in the order of their definitions
    """
    defined = Counter(node.name for node in nodes
                      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
    helpers: dict[str, ast.FunctionDef] = {}
    for stmt in main.body:
        if not isinstance(stmt, ast.FunctionDef):
            continue
        key = scopes.scope_key_of(stmt)
        spec = stmt.args
        if (key is None or key not in reachable or stmt.decorator_list
                or defined[stmt.name] != 1 or stmt.name in bound
                or is_export(stmt, export_decorators)
                or spec.posonlyargs or spec.kwonlyargs or spec.vararg or spec.kwarg):
            continue
        returns = 0
        for sub in ast_walk.walk_statements(stmt):
            if sub is not stmt and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                    ast.ClassDef, ast.Global, ast.Nonlocal)):
                break
            returns += isinstance(sub, ast.Return)
        else:
            if returns == sum(isinstance(sub, ast.Return) for sub in stmt.body) <= 1:
                helpers[key] = stmt

    used = Counter(node.id for node in nodes if isinstance(node, ast.Name))
    while True:
        called: Counter[str] = Counter()
        for scope, func in [(main_key, main), *helpers.items()]:
            for stmt in func.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for sub in walks.own(stmt):
                    call = collector.bound_call(sub, scope)
                    if call is not None:
                        called[call[0]] += 1
        unknown = [key for key, stmt in helpers.items() if called[key] != used[stmt.name]]
        if not unknown:
            return helpers
        for key in unknown:
            del helpers[key]


#: A statement of the program: the position of its body and its own in there.
_At = tuple[int, int]


class _Program:
    """What every slice of a module reads: ``main()`` and the helpers cut with it.

    Independent of the context being sliced for, so it is built once.

    :ivar bodies: ``main()``, then the helpers
    :ivar position: per helper scope key, its position among the bodies
    :ivar rebinders: per qualified name, the statements rebinding it
    :ivar mutators: per alias class, the statements that may mutate it
    :ivar callers: per body, the statements calling it
    :ivar takers: per qualified name, the returned values it is bound to: the
        body and the element, None for the whole value
    :ivar param_of: per qualified parameter of a helper, its body and its name
    :ivar written_sids: the sids whose write block ``main()`` reaches
    """

    def __init__(self, main: ast.FunctionDef, main_key: str,
                 helpers: dict[str, ast.FunctionDef], collector: _Collector,
                 aliases: _Aliases, summaries: dict[str, _Facts], reach: '_Reach',
                 scopes: _SliceScopes, export_decorators: frozenset[str]) -> None:
        self._collector = collector
        self._aliases = aliases
        self._summaries = summaries
        self._reach = reach
        self._scopes = scopes
        self._export_decorators = export_decorators
        self.bodies = [_Body(main, main_key),
                       *(_Body(node, key) for key, node in helpers.items())]
        self.position = {body.key: at for at, body in enumerate(self.bodies) if at}
        for body in self.bodies:
            for stmt in body.node.body:
                body.entries.append(self._return_entry(body, stmt)
                                    if body.key in self.position and isinstance(stmt, ast.Return)
                                    else self._entry(body.key, stmt))

        self.rebinders: dict[str, list[_At]] = {}
        self.mutators: dict[str, list[_At]] = {}
        self.callers: dict[int, list[_At]] = {}
        self.takers: dict[str, list[tuple[int, int | None]]] = {}
        self.written_sids: set[str] = set()
        for number, body in enumerate(self.bodies):
            for index, entry in enumerate(body.entries):
                at = number, index
                self.written_sids |= entry.write_sids
                for name in entry.rebinds:
                    self.rebinders.setdefault(name, []).append(at)
                for alias_class in entry.mutates:
                    self.mutators.setdefault(alias_class, []).append(at)
                for site in entry.sites:
                    callee = self.position[site.callee]
                    self.callers.setdefault(callee, []).append(at)
                    for element, name in enumerate(site.targets or ()):
                        self.takers.setdefault(name, []).append(
                            (callee, self._element(site, element)))
        self.param_of = {scopes.qualify(param, body.key): (number, param)
                         for number, body in enumerate(self.bodies) if number
                         for param in body.params}

    def _element(self, site: _CallSite, element: int) -> int | None:
        """The element of the returned value a call's target takes, None for all of it."""
        callee = self.bodies[self.position[site.callee]]
        if (site.unpacked and callee.unpackable and site.targets is not None
                and len(site.targets) == len(callee.returns)):
            return element
        return None

    def wanted(self, site: _CallSite, needed: set[str]) -> set[int | None]:
        """The elements of the returned value a call hands to the needed names."""
        if site.targets is None:
            return {None}
        return {self._element(site, element) for element, name in enumerate(site.targets)
                if name in needed}

    def _reading(self, node: ast.AST, scope: str) -> tuple[set[str], set[str]] | None:
        """The names an expression reads and their classes, None when it does more."""
        facts = self._collector.facts([node], scope)
        if (facts.writes or facts.mutates or facts.calls or facts.read_sids
                or facts.write_sids):
            return None
        return facts.reads, self._aliases.classes(facts.reads)

    def _sites(self, nodes: list[ast.AST], scope: str) -> tuple[list[_CallSite], Counter[int]]:
        """The helper calls below the nodes, and the nodes of the arguments they hold."""
        sites: list[_CallSite] = []
        inside: Counter[int] = Counter()
        targets: dict[int, tuple[list[str] | None, bool]] = {}
        for top in nodes:
            for sub in self._reach.walks.own(top):
                if isinstance(sub, ast.Expr):
                    targets[id(sub.value)] = [], False
                elif isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                    targets[id(sub.value)] = self._targets(sub.targets[0], scope)
                elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                    targets[id(sub.value)] = self._targets(sub.target, scope)
                call = self._collector.bound_call(sub, scope)
                if call is None or call[0] not in self.position:
                    continue
                site = _CallSite(call[0], *targets.get(id(sub), (None, False)))
                sites.append(site)
                for arg, param in call[1]:
                    reading = self._reading(arg, scope)
                    if reading is None:
                        self.bodies[self.position[call[0]]].fixed.add(param)
                    else:
                        site.args[param] = reading
                        inside.update(id(node) for node in self._reach.walks.own(arg))
        return sites, inside

    def _targets(self, target: ast.expr, scope: str) -> tuple[list[str] | None, bool]:
        """The qualified names an assignment binds, and whether it unpacks."""
        unpacked = isinstance(target, (ast.Tuple, ast.List))
        names: list[str] = []
        for part in target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]:
            if not isinstance(part, ast.Name):
                return None, unpacked
            names.append(self._scopes.qualify(part.id, scope))
        return names, unpacked

    def _facts_entry(self, nodes: list[ast.AST], scope: str) -> _StmtIndex:
        """The facts of code that runs as one statement."""
        entry = _StmtIndex()
        entry.sites, inside = self._sites(nodes, scope)
        facts = self._collector.facts(nodes, scope, inside)
        facts.calls -= self.position.keys()
        facts = _expand(facts, self._summaries)
        entry.reads = facts.reads
        entry.rebinds = facts.writes
        entry.mutates = self._aliases.classes(facts.mutates)
        # The sids come from the same expansion as the names: a protocol call
        # inside a function belongs to the STATEMENT THAT CALLS it, not to the
        # ``def`` that only binds it — dropping the call site would leave the
        # write block unreached and the context silently unwritten.
        entry.read_sids = facts.read_sids
        entry.write_sids = facts.write_sids
        entry.read_classes = self._aliases.classes(entry.reads)
        return entry

    def _entry(self, scope: str, stmt: ast.stmt) -> _StmtIndex:
        """The facts of one statement of ``main()`` or of a helper."""
        entry = self._facts_entry(_stmt_nodes(stmt), scope)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A definition costs nothing per bar and may be called by anything
            # the slice keeps.
            entry.mandatory = True
            # An export is called by the library's importers, so no statement
            # kept here calls it: the names around it that its body reads are
            # read by the definition itself.
            key = self._scopes.scope_key_of(stmt)
            if (isinstance(stmt, ast.FunctionDef) and is_export(stmt, self._export_decorators)
                    and key in self._summaries):
                entry.reads |= self._summaries[key].reads
                entry.read_classes = self._aliases.classes(entry.reads)
        elif self._reach.own(stmt).returns:
            # An early exit decides whether a later write block is reached.
            entry.mandatory = True
        return entry

    def _return_entry(self, body: _Body, stmt: ast.Return) -> _StmtIndex:
        """The facts of a helper's ``return``, the elements that only read apart."""
        body.return_at = body.node.body.index(stmt)
        body.unpackable = _is_unpackable(stmt.value)
        acting: list[ast.AST] = []
        for element in _returned_elements(stmt.value):
            reading = self._reading(element, body.key)
            body.returns.append(reading)
            if reading is None:
                acting.append(element)
        entry = self._facts_entry(acting, body.key)
        entry.mandatory = True
        return entry


class _Trim:
    """What a clone leaves out of one helper.

    :ivar name: the helper's name
    :ivar params: the names of its parameters, in order
    :ivar kept: positions of the statements it keeps
    :ivar dropped: the parameters it loses
    :ivar return_at: position of its ``return`` in the whole body
    :ivar unread: the elements of the returned value no kept statement reads
    """

    __slots__ = ('name', 'params', 'kept', 'dropped', 'return_at', 'unread')

    def __init__(self, body: _Body, kept: list[int], needed: set[str],
                 returned: set[int]) -> None:
        self.name = body.node.name
        self.params = body.params
        self.kept = kept
        self.dropped = [param for param in body.params if param not in needed]
        self.return_at = body.return_at
        self.unread = [element for element, reading in enumerate(body.returns)
                       if reading is not None and element not in returned]


class _Slicer:
    """Backward slice of ``main()`` and its helpers for one unit.

    A statement is kept when it rebinds a name a kept statement reads, or may
    mutate the alias class of one. Each name and each class is followed once,
    from the moment the first kept statement reads it, to every statement
    defining it. A helper's statements are held to the same rule: a kept call
    needs an argument only where the helper needs the parameter, and an element
    of the returned value only where the name it is bound to is needed. A
    helper's statement kept for what it does outside the helper keeps every call
    of it.
    """

    def __init__(self, program: _Program, sids: set[str], keep_reads: set[str]) -> None:
        self._program = program
        self._kept: set[_At] = set()
        self._work: list[_At] = []
        self._names: set[str] = set()
        self._classes: set[str] = set()
        self._called: set[int] = set()
        self._live: set[int] = set()
        self._params: dict[int, set[str]] = {}
        self._returned: dict[int, set[int]] = {}
        for number, body in enumerate(program.bodies):
            for index, entry in enumerate(body.entries):
                if entry.write_sids & sids or entry.read_sids & keep_reads:
                    self._keep_acting((number, index))
                elif number == 0 and entry.mandatory:
                    self._keep((number, index))

    def slice(self) -> tuple[list[int], list[_Trim]] | None:
        """The slice.

        :return: indexes of the kept statements of ``main()`` and what the
            helpers lose, or None when nothing was dropped
        """
        while self._work:
            number, index = self._work.pop()
            entry = self._program.bodies[number].entries[index]
            self._need(entry.reads, entry.read_classes)
            for site in entry.sites:
                callee = self._program.position[site.callee]
                self._enter(callee)
                for param in list(self._params.get(callee, ())):
                    self._need(*site.args.get(param, ((), ())))
                for element in self._program.wanted(site, self._names):
                    self._need_returned(callee, element)

        trims: list[_Trim] = []
        for number in sorted(self._live):
            body = self._program.bodies[number]
            trim = _Trim(body, [index for index in range(len(body.entries))
                                if (number, index) in self._kept],
                         self._params.get(number, set()), self._returned.get(number, set()))
            if len(trim.kept) < len(body.entries) or trim.dropped or trim.unread:
                trims.append(trim)
        main = len(self._program.bodies[0].entries)
        kept = [index for index in range(main) if (0, index) in self._kept]
        return None if len(kept) == main and not trims else (kept, trims)

    def _keep(self, at: _At) -> None:
        if at not in self._kept:
            self._kept.add(at)
            self._work.append(at)

    def _keep_acting(self, at: _At) -> None:
        """Keep a statement for what it does outside its function: so are its calls."""
        self._keep(at)
        if at[0] and at[0] not in self._called:
            self._called.add(at[0])
            for caller in self._program.callers.get(at[0], ()):
                self._keep_acting(caller)

    def _need(self, names: Iterable[str], classes: Iterable[str]) -> None:
        """Keep what defines the names and the objects of the alias classes."""
        program = self._program
        for name in names:
            if name in self._names:
                continue
            self._names.add(name)
            for at in program.rebinders.get(name, ()):
                self._keep(at)
            if name in program.param_of:
                self._need_param(*program.param_of[name])
            for callee, element in program.takers.get(name, ()):
                self._need_returned(callee, element)
        for alias_class in classes:
            if alias_class in self._classes:
                continue
            self._classes.add(alias_class)
            for at in program.mutators.get(alias_class, ()):
                self._keep_acting(at)

    def _enter(self, number: int) -> None:
        """A kept statement calls the helper: its exit and fixed parameters stay."""
        if number in self._live:
            return
        self._live.add(number)
        body = self._program.bodies[number]
        if body.return_at is not None:
            self._keep((number, body.return_at))
        for param in body.fixed:
            self._need_param(number, param)

    def _need_param(self, number: int, param: str) -> None:
        """The helper needs the parameter: so do the kept calls its argument."""
        params = self._params.setdefault(number, set())
        if param in params:
            return
        params.add(param)
        key = self._program.bodies[number].key
        for at in self._program.callers.get(number, ()):
            if at in self._kept:
                for site in self._program.bodies[at[0]].entries[at[1]].sites:
                    if site.callee == key:
                        self._need(*site.args.get(param, ((), ())))

    def _need_returned(self, number: int, element: int | None) -> None:
        """A kept statement reads an element of what the helper returns, None for all."""
        body = self._program.bodies[number]
        returned = self._returned.setdefault(number, set())
        for wanted in range(len(body.returns)) if element is None else [element]:
            if wanted not in returned:
                returned.add(wanted)
                self._need(*(body.returns[wanted] or ((), ())))


def _trim_helpers(clone: ast.FunctionDef, trims: list[_Trim]) -> None:
    """Cut the helpers of a clone down to what its slice keeps of them.

    :param clone: the clone, modified in place
    :param trims: what each helper loses
    """
    if not trims:
        return
    defs = {stmt.name: stmt for stmt in clone.body if isinstance(stmt, ast.FunctionDef)}
    dropped: dict[str, _Trim] = {}
    for trim in trims:
        func = defs[trim.name]
        if trim.unread:
            assert trim.return_at is not None
            stmt = func.body[trim.return_at]
            assert isinstance(stmt, ast.Return) and stmt.value is not None
            if isinstance(stmt.value, ast.Tuple) and _is_unpackable(stmt.value):
                for element in trim.unread:
                    stmt.value.elts[element] = _unread_value(stmt.value.elts[element])
            else:
                stmt.value = _unread_value(stmt.value)
        func.body = [func.body[index] for index in trim.kept] or [
            ast.copy_location(ast.Pass(), func)]
        if trim.dropped:
            dropped[trim.name] = trim
            spec = func.args
            plain = len(spec.args) - len(spec.defaults)
            spec.defaults = [default for index, default in enumerate(spec.defaults)
                             if spec.args[plain + index].arg not in trim.dropped]
            spec.args = [arg for arg in spec.args if arg.arg not in trim.dropped]
    if not dropped:
        return
    seen: set[int] = set()
    for node in ast_walk.walk(clone):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        trim = dropped.get(node.func.id)
        if trim is None or id(node) in seen:
            continue
        seen.add(id(node))
        node.args = [arg for param, arg in zip(trim.params, node.args)
                     if param not in trim.dropped]
        node.keywords = [keyword for keyword in node.keywords
                         if keyword.arg not in trim.dropped]


def _unread_value(value: ast.expr) -> ast.expr:
    """The ``na`` standing where a helper returns a value nothing reads."""
    number = get_ty(value) in (INT, FLOAT)
    na = ast.Attribute(value=ast.Name(id='lib', ctx=ast.Load()),
                       attr='_na_float' if number else '_na_none', ctx=ast.Load())
    ast.copy_location(na, value)
    ast.copy_location(na.value, value)
    return stamp_lowering(na, FLOAT if number else TYPELESS)


def _reaching_defs(defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]],
                   hit: _Hit) -> set[str]:
    """Names of the ``def``s whose call can perform the target.

    A direct writer holds the target in its own body; an indirect one calls a
    writer by name. The closure is taken over the call graph the code spells
    out, so an unresolvable callee (an attribute, a value passed in) simply
    leaves its caller out — that path is then not forced.

    :param defs: The candidate definitions, by name.
    :param hit: The target test.
    :return: The names whose call reaches the target.
    """
    reaching = {name for name, nodes in defs.items()
                if any(_contains_write(stmt, hit)
                       for node in nodes for stmt in node.body
                       if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)))}
    callees: dict[str, set[str]] = {}
    for name, nodes in defs.items():
        called = callees[name] = set()
        for node in nodes:
            for sub in _walk_own(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    called.add(sub.func.id)
    for _ in range(len(defs) + 1):
        grown = False
        for name, called in callees.items():
            if name not in reaching and called & reaching:
                reaching.add(name)
                grown = True
        if not grown:
            break
    return reaching


def _nested_defs(func: ast.FunctionDef) -> dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Every ``def`` standing anywhere inside ``func``, by name."""
    defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for node in ast_walk.walk_statements(func):
        if node is func or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        defs.setdefault(node.name, []).append(node)
    return defs


def _stmt_reaches(stmt: ast.stmt, test: _Hit) -> bool:
    """Whether running ``stmt`` performs the target (nested ``def``s excluded)."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    return _contains_write(stmt, test)


#: Expression shapes whose body runs at a time the forcing pass does not see.
_DEFERRED_EXPRS: tuple[type[ast.AST], ...] = (
    ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

#: Simple statements whose expressions are rewritten in place.
_FORCED_SIMPLE: tuple[type[ast.AST], ...] = (
    ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return)


class _Forcer:
    """Rewrites a child's code so the targets run on every execution.

    Two kinds of guard can stand between a scope's body and a target: a user
    ``if`` statement, and an expression-level branch (``IfExp``, short-circuit
    ``BoolOp``) around the CALL of a helper that performs the target. The
    ``__sec_write__`` block is a statement of its own and always precedes the
    statement that held the ``request.security()`` call, so an expression-level
    guard only ever stands around a helper call.

    A user ``if`` stays where it is: only the statements that reach a target
    are LIFTED in front of it, each behind copies of the plain assignments of
    the same branch it reads. Everything else the branch does — drawings, the
    script's own conditionally advancing state — keeps running under its guard,
    as it does in the context TradingView compiles: the request is what is
    unconditional there, not the code around it.

    A loop, a ``with``, a ``try`` and a ``match`` are left as they are, and so
    is a lambda or a comprehension: how often their body runs is not a guard
    this pass can remove.

    :ivar changed: whether anything was rewritten
    """

    def __init__(self, test: _Hit, aliases: _Aliases) -> None:
        self.test = test
        self.aliases = aliases
        self.changed = False
        self._temps = 0
        self._locals: set[str] = set()
        self._certain: set[str] = set()

    def func_body(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
        """One function's body, forced, with its local bindings tracked.

        A lift moves reads in front of the guard they were written under, so a
        local the guard itself is what binds — ``if flag: original = close``
        read from a second ``if flag:`` — would be read unbound on a pass that
        takes neither branch. Telling such a name from a module-level one needs
        the function: a name bound nowhere in it is a global, an import or a
        builtin and is always available, while every name the function binds is
        a local that has to be proven bound before the guard.

        :param node: The function whose body to force.
        :return: The forced body.
        """
        # Judged once per statement here and handed to :meth:`body`: forcing
        # one statement only ever rewrites that statement, so whether a later
        # one reaches a target cannot change on the way.
        reaches = [_stmt_reaches(stmt, self.test) for stmt in node.body]
        if not any(reaches):
            # Nothing to force: the bindings tracked below would only be
            # dropped again, and the body comes back as it is.
            return list(node.body)
        saved_locals, saved_certain = self._locals, self._certain
        args = node.args
        params = {arg.arg for arg in
                  [*args.posonlyargs, *args.args, *args.kwonlyargs,
                   *([args.vararg] if args.vararg else []),
                   *([args.kwarg] if args.kwarg else [])]}
        self._locals = params.union(*(_bound_names(stmt) for stmt in node.body)) \
            if node.body else params
        self._certain = set(params)
        try:
            return self.body(node.body, reaches)
        finally:
            self._locals, self._certain = saved_locals, saved_certain

    def body(self, stmts: list[ast.stmt], reaches: list[bool] | None = None) -> list[ast.stmt]:
        """The statement list with every reaching statement forced.

        :param stmts: The statements.
        :param reaches: Whether each of them reaches a target, when known.
        :return: The statements that replace them.
        """
        out: list[ast.stmt] = []
        for index, stmt in enumerate(stmts):
            if reaches[index] if reaches is not None else _stmt_reaches(stmt, self.test):
                out.extend(self.stmt(stmt))
            else:
                out.append(stmt)
            bound, removed = _definite_bindings(stmt)
            self._certain = (self._certain - removed) | bound
        return out

    def stmt(self, stmt: ast.stmt) -> list[ast.stmt]:
        """One reaching statement, as the statements that replace it."""
        if isinstance(stmt, ast.If):
            return self._if(stmt)
        if not isinstance(stmt, _FORCED_SIMPLE):
            return [stmt]
        hoisted: list[ast.expr] = []
        for field, value in ast.iter_fields(stmt):
            if isinstance(value, ast.expr):
                setattr(stmt, field, self.expr(value, hoisted))
        return [*_as_statements(hoisted, stmt), stmt]

    def _if(self, stmt: ast.If) -> list[ast.stmt]:
        hoisted: list[ast.expr] = []
        in_test = _contains_write(stmt.test, self.test)
        if in_test:
            stmt.test = self.expr(stmt.test, hoisted)
        out = _as_statements(hoisted, stmt)
        in_body = any(_stmt_reaches(sub, self.test) for sub in stmt.body)
        in_else = any(_stmt_reaches(sub, self.test) for sub in stmt.orelse)
        # What is certainly bound in front of the ``if`` is what a lift out of
        # either branch may read; a branch's own bindings are undone for the
        # other branch and for everything after the statement.
        outer = set(self._certain)
        if _is_dispatch_test(stmt.test) or not (in_body or in_else):
            # The protocol's own dispatch stays: the child always has its sid
            # active. A target in the test alone already runs on every pass.
            stmt.body = self.body(stmt.body)
            self._certain = set(outer)
            stmt.orelse = self.body(stmt.orelse)
            self._certain = outer
            return [*out, stmt]
        # Both branches may hold a target — one context in each. TradingView
        # computes both series on every bar, so the child lifts both.
        for branch in (stmt.body, stmt.orelse):
            self._certain = set(outer)
            forced = self.body(branch)
            self._certain = outer
            kept, lifted = self._lift(forced, outer)
            if not lifted:
                continue
            self.changed = True
            out.extend(lifted)
            branch[:] = kept or ([ast.copy_location(ast.Pass(), stmt)] if branch else [])
        return [*out, stmt]

    def _lift(self, stmts: list[ast.stmt],
              certain: set[str]) -> tuple[list[ast.stmt], list[ast.stmt]]:
        """Split a branch into what stays guarded and what runs ahead of the guard.

        A reaching statement is lifted only when everything the branch does
        before it can run ahead of the guard unchanged: plain assignments of
        side-effect-free expressions, which the lift copies. A name bound any
        other way — a nested conditional, an augmented assignment, an
        assignment whose value calls something — keeps the statement reading
        it where it is, and so does a script value an earlier effect of the
        branch may have mutated: a lift would read an unbound name, publish a
        stale value, or run the effect twice.

        Every local the lifted group reads must also be certainly bound in
        front of the guard, or bound by a copy of the group itself: a local the
        branch alone binds is unbound on a pass that never takes it.

        A statement binding a name the branch reads or binds before it stays
        guarded too: lifted ahead, its value would reach an earlier read of the
        name — ``lib.array.push(store, x)`` would push the new ``x`` — or be
        overwritten by an earlier assignment running after it.

        :param stmts: The branch, its own nested guards already handled.
        :param certain: The locals certainly bound in front of the guard.
        :return: The statements left in the branch, and the reaching ones in
                 source order, each preceded by the assignments it reads.
        """
        kept: list[ast.stmt] = []
        lifted: list[ast.stmt] = []
        touched: set[str] = set()
        used: set[str] = set()
        for stmt in stmts:
            if not _stmt_reaches(stmt, self.test):
                kept.append(stmt)
                used |= _loaded_names(stmt) | _bound_names(stmt)
                if not _is_copyable_assignment(stmt):
                    touched |= _operand_names(stmt)
                continue
            feeding = _feeding_copies(stmt, kept)
            if feeding is not None and _bound_names(stmt) & used:
                # The statement would overtake an earlier read or write of a
                # name it binds.
                feeding = None
            reads = _operand_names(stmt)
            loaded = _loaded_names(stmt)
            provided = set(certain)
            for copied in feeding or ():
                reads |= _operand_names(copied)
                loaded |= _loaded_names(copied)
                provided |= _bound_names(copied)
            if feeding is not None and (loaded & self._locals) - provided:
                # A local only the branch binds would be read unbound ahead of
                # the guard.
                feeding = None
            if feeding is not None and self.aliases.classes(touched) & self.aliases.classes(reads):
                # An earlier effect of the branch — a collection mutation, a
                # call on a script value — may be what the statement reads.
                feeding = None
            if feeding is None:
                kept.append(stmt)
                used |= _loaded_names(stmt) | _bound_names(stmt)
                touched |= _operand_names(stmt)
                continue
            self._detach(feeding, stmt)
            lifted.extend(feeding)
            lifted.append(stmt)
        return kept, lifted

    def _detach(self, feeding: list[ast.stmt], stmt: ast.stmt) -> None:
        """Rebind the copied dependencies onto private names.

        The originals stay under the guard, so a copy keeping its own target
        would write that name ahead of the ``if`` — turning a test that reads
        it false when it was true, and leaving the branch's value behind on a
        pass that never took the branch. The copies therefore bind names of
        their own, and only the lifted statement follows them.

        :param feeding: The copies, in source order; renamed in place.
        :param stmt: The lifted statement; its reads are rewritten in place.
        """
        renamed: dict[str, str] = {}
        for copied in feeding:
            for name in sorted(_bound_names(copied)):
                if name not in renamed:
                    renamed[name] = (f'__sec_dep{PYNE_RESERVED_NAME_CHAR}'
                                     f'{self._temps}__')
                    self._temps += 1
        if not renamed:
            return
        # A namespace root is never bound by a copy, so it is never renamed
        for copied in feeding:
            for node in ast_walk.walk(copied):
                if isinstance(node, ast.Name) and node.id in renamed:
                    node.id = renamed[node.id]
        for node in ast_walk.walk(stmt):
            if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                    and node.id in renamed):
                node.id = renamed[node.id]

    def expr(self, node: ast.expr, hoisted: list[ast.expr]) -> ast.expr:
        """``node`` with every guard around a reaching call removed.

        An ``IfExp`` becomes the branch that reaches a target, and a guarded
        ``BoolOp`` operand is taken out of the chain. Whatever reaches a target
        but cannot stay in the expression — the second branch of an ``IfExp``
        holding one in each, the operand taken out — is handed to ``hoisted``
        and runs as a statement of its own ahead of the rewritten one.

        :param node: The expression.
        :param hoisted: Collects the expressions that must run separately.
        :return: The expression to put in ``node``'s place.
        """
        if isinstance(node, _DEFERRED_EXPRS) or not _contains_write(node, self.test):
            return node
        if isinstance(node, ast.IfExp):
            node.test = self.expr(node.test, hoisted)
            in_body = _contains_write(node.body, self.test)
            in_else = _contains_write(node.orelse, self.test)
            if not (in_body or in_else):
                return node
            self.changed = True
            body = self.expr(node.body, hoisted)
            orelse = self.expr(node.orelse, hoisted)
            if in_body and in_else:
                hoisted.append(orelse)
            return body if in_body else orelse
        if isinstance(node, ast.BoolOp):
            values = [self.expr(value, hoisted) for value in node.values]
            kept = [values[0]]
            for value in values[1:]:
                if _contains_write(value, self.test):
                    hoisted.append(value)
                    self.changed = True
                else:
                    kept.append(value)
            if len(kept) == 1:
                return kept[0]
            node.values = kept
            return node
        for field, value in ast.iter_fields(node):
            if isinstance(value, ast.expr):
                setattr(node, field, self.expr(value, hoisted))
            elif isinstance(value, list):
                setattr(node, field, [self.expr(item, hoisted) if isinstance(item, ast.expr)
                                      else item for item in value])
        for keyword in getattr(node, 'keywords', ()):
            keyword.value = self.expr(keyword.value, hoisted)
        return node


#: Annotations of a declaration that owns per-call-site state: running a copy of
#: one would give the script a second, independently advancing variable.
_STATEFUL_ANNOTATIONS = frozenset({'Persistent', 'Series', *VARIP_TYPES})


def _loaded_names(node: ast.AST) -> set[str]:
    """Every name the node reads."""
    names: set[str] = set()
    for sub in ast_walk.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            names.add(sub.id)
    return names


#: Statements whose bindings only happen on some paths through them.
_CONDITIONAL_STMT = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try,
                     ast.TryStar, ast.With, ast.AsyncWith, ast.Match)


def _definite_bindings(stmt: ast.stmt) -> tuple[set[str], set[str]]:
    """What the statement certainly gives a value to, and what it may unbind.

    This is deliberately not ``_bound_names``, which answers the other
    question — which names are locals of the scope at all. A name is local
    even when the statement that makes it one gives it no value
    (``original: float``) or takes its value away (``del original``), and
    neither of those may let a lift read it ahead of a guard.

    What binds is therefore listed by statement kind, and only outside a
    compound statement: a body may not run, may run zero times, or may leave
    through an exception halfway. A statement kind that is not listed adds
    nothing, which also keeps an assignment evaluated inside a short-circuiting
    expression — ``flag and (original := close)`` — out. Deletions are
    subtracted wherever they sit, nested ones included, since a compound
    statement that binds nothing certain can still take a binding away. An
    ``except E as name`` handler counts as such a deletion: Python unbinds
    ``name`` when the handler leaves, whatever value it held before.

    :param stmt: The statement.
    :return: The names certainly bound, and the names possibly unbound.
    """
    removed: set[str] = set()
    for sub in [stmt, *_walk_own(stmt)]:
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Del):
            removed.add(sub.id)
        elif isinstance(sub, ast.ExceptHandler) and sub.name is not None:
            removed.add(sub.name)
    if isinstance(stmt, _CONDITIONAL_STMT):
        return set(), removed
    bound: set[str] = set()
    targets: list[ast.expr] = []
    if isinstance(stmt, ast.Assign):
        targets = list(stmt.targets)
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        targets = [stmt.target]
    elif isinstance(stmt, ast.AugAssign):
        targets = [stmt.target]
    elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        bound.add(stmt.name)
    elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
        bound |= {(alias.asname or alias.name).split('.')[0] for alias in stmt.names}
    for target in targets:
        for sub in [target, *ast_walk.walk(target)]:
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                bound.add(sub.id)
    return bound - removed, removed


def _bound_names(stmt: ast.stmt) -> set[str]:
    """Every local name the statement may bind, nested statements included.

    Nested function definitions bind only their own name here: what their body
    binds is local to them.
    """
    names: set[str] = set()
    for node in [stmt, *_walk_own(stmt)]:
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.alias):
            names.add((node.asname or node.name).split('.')[0])
        elif isinstance(node, ast.ExceptHandler) and node.name is not None:
            names.add(node.name)
    for node in ast_walk.iter_child_nodes(stmt):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
    return names


def _is_repeatable(node: ast.expr) -> bool:
    """Whether the expression may be evaluated ahead of the guard it sits under.

    This is an allowlist: only expression kinds that provably neither advance
    state nor raise are accepted, because the copy runs on every pass while the
    original stays guarded. Accepted are a constant, a bare name and an
    attribute chain rooted in the compiler-owned ``lib`` binding, which always
    exists and whose members are the library namespaces.

    Everything else is rejected, and the reason is the same for all of it: the
    guard is usually what makes the expression valid at all. A call may advance
    state (``array.pop``) or draw; a subscript needs the index the guard
    establishes — ``if array.size(store) > 0: x = store[0]``; an attribute of a
    script value needs the owner the guard establishes — ``if item is not None:
    x = item.value``. Operators are no different: ``if item != 0: x = 10 //
    item`` raises ``ZeroDivisionError`` outside the guard, and ``if item is not
    None: x = item + 1`` raises ``TypeError``. Since neither the operand types
    nor their values are known here, no operator can be shown safe, so none is
    accepted.
    """
    for sub in [node, *ast_walk.walk(node)]:
        if isinstance(sub, ast.Attribute):
            if not _is_lib_attribute(sub):
                return False
        elif not isinstance(sub, (ast.Constant, ast.Name, ast.Load)):
            return False
    return True


def _is_lib_attribute(node: ast.Attribute) -> bool:
    """Whether the attribute chain is rooted in the compiler's ``lib`` binding."""
    base: ast.expr = node.value
    while isinstance(base, ast.Attribute):
        base = base.value
    return isinstance(base, ast.Name) and base.id == 'lib'


def _plain_aliases(nodes: list[ast.AST]) -> _Aliases:
    """Union-find over the bare names a scope may make denote one object.

    Only ``b = a`` is read here — annotated (``b: list[float] = a``) as much as
    plain, since the annotation changes nothing about the object the second
    name denotes: it is the spelling that hands a collection or an object to a
    second name, after which a mutation written through either one is a
    mutation of both. The names are taken unqualified, so two scopes spelling
    the same name share a class — that only makes the lift more conservative,
    never less.

    :param nodes: The roots to scan, nested functions included.
    :return: The alias classes.
    """
    aliases = _Aliases()
    for root in nodes:
        # Both spellings are statements, so no expression is entered.
        for node in ast_walk.walk_statements(root):
            if isinstance(node, ast.Assign):
                targets: list[ast.expr] = list(node.targets)
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            else:
                continue
            if not isinstance(node.value, ast.Name):
                continue
            for target in targets:
                if isinstance(target, ast.Name):
                    aliases.union(target.id, node.value.id)
    return aliases


def _operand_names(node: ast.AST) -> set[str]:
    """The script values the node touches, the compiler namespace left out.

    Only ``lib`` is dropped: it is the compiler-owned binding of the library
    namespaces — ``lib.array``, ``lib.close`` — and holds nothing a statement
    of the branch can mutate. Any other attribute owner is a value of the
    script itself, and a method called on it — ``store.append(3)`` — mutates
    it, so its root stays an operand and two statements naming it are treated
    as dependent.

    The security split's own names (:data:`_PROTOCOL_NAMES`) are dropped for
    the same reason. Every write block reads the dispatch state, and so does
    the inline signal standing in front of it in the branch: kept as operands,
    the signal would tie the write to its guard, and the child would publish
    only on its own bars that take the branch. MEASURED: a write behind
    ``bar_index > 1000`` with an input timeframe published from the context's
    own bar 1001 on (chart bar 8015 of a 30-minute chart, "240" context), where
    TradingView gives values from chart bar 1001 on.

    A name stamped with a scalar Pine type is dropped as well: it holds an
    immutable value no call can change in place, so handing it to a call —
    ``fn(close, use_alt, "60")`` — makes no later statement reading it
    dependent. Whether a guarded statement REBINDS it is
    :func:`_feeding_copies`' question, not this one.
    """
    roots: set[int] = set()
    for sub in ast_walk.walk(node):
        if isinstance(sub, ast.Attribute):
            base = sub.value
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name) and base.id == 'lib':
                roots.add(id(base))
    operands: set[str] = set()
    for sub in ast_walk.walk(node):
        if (isinstance(sub, ast.Name) and id(sub) not in roots
                and sub.id not in _PROTOCOL_NAMES and get_ty(sub) not in SCALARS):
            operands.add(sub.id)
    return operands


def _is_copyable_assignment(stmt: ast.stmt) -> bool:
    """Whether the statement may run a second time ahead of its own guard.

    Only a plain assignment of a repeatable expression qualifies. Anything
    else either binds a name in a way a copy cannot reproduce or performs an
    effect — a drawing, a collection mutation, an order — that must happen
    exactly once, in its original place.
    """
    targets = _plain_assignment_targets(stmt)
    value = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
    if not targets or value is None or not _is_repeatable(value):
        return False
    return not _bound_names(stmt) - targets


def _feeding_copies(stmt: ast.stmt, kept: list[ast.stmt]) -> list[ast.stmt] | None:
    """Copies of the branch statements the reaching statement reads.

    :param stmt: The reaching statement about to be lifted.
    :param kept: The branch statements before it that stay guarded.
    :return: The copies in source order, or ``None`` when a dependency cannot
             run ahead of the guard and the statement must stay where it is.
    """
    needed = _loaded_names(stmt)
    feeding: list[ast.stmt] = []
    for earlier in reversed(kept):
        bound = _bound_names(earlier)
        if not bound & needed:
            continue
        if not _is_copyable_assignment(earlier):
            return None
        feeding.append(ast_walk.clone(earlier))
        needed |= _loaded_names(earlier)
    feeding.reverse()
    # The originals stay under the guard and run again after the copies, so a
    # copy must not read a name the group itself binds at or after it:
    # ``length = length + 1`` would advance twice, and ``a = b`` followed by
    # ``b = a + 1`` would re-read the already advanced ``b``.
    for index, earlier in enumerate(feeding):
        later_targets: set[str] = set()
        for other in feeding[index:]:
            later_targets |= _bound_names(other)
        if later_targets & _loaded_names(earlier):
            return None
    return feeding


def _plain_assignment_targets(stmt: ast.stmt) -> set[str]:
    """The local names a plain assignment binds, or nothing for anything else.

    Only such a statement may be copied ahead of a guard: an augmented
    assignment or a persistent / series declaration advances state, so a lifted
    statement reads whatever value that state has under its own guard.
    """
    if isinstance(stmt, ast.Assign):
        targets = stmt.targets
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        if any(isinstance(node, ast.Name) and node.id in _STATEFUL_ANNOTATIONS
               for node in ast_walk.walk(stmt.annotation)):
            return set()
        targets = [stmt.target]
    else:
        return set()
    names: set[str] = set()
    for target in targets:
        # Only a bare name: an attribute or a subscript target writes through
        # an object, and a tuple / list / starred one unpacks — ``x, y =
        # items`` raises ``ValueError`` as soon as the guard above it is what
        # gives ``items`` the matching length.
        if not isinstance(target, ast.Name):
            return set()
        names.add(target.id)
    return names


def _as_statements(exprs: list[ast.expr], where: ast.stmt) -> list[ast.stmt]:
    """Expression statements running ``exprs``, located at ``where``."""
    return [ast.copy_location(ast.Expr(value=value), where) for value in exprs]


def _any_sid_write(sids: set[str]) -> _Hit:
    """A target test matching a ``__sec_write__`` call of any of ``sids``."""

    def hit(node: ast.AST) -> bool:
        return _protocol_sid(node, '__sec_write__') in sids

    return hit


def _force_conditional_writes(module: ast.Module, clone: ast.FunctionDef,
                              sids: set[str]) -> bool:
    """Make the writes of ``sids`` run on every bar the child computes.

    TradingView HOISTS a ``request.security()`` call to global scope: the branch
    it is written in decides where its RESULT lands on the chart, never whether
    the requested context's series is computed. The security split leaves the
    ``__sec_write__`` block where the call stood, so a call site inside a branch
    has the CHILD re-evaluate that test against ITS OWN bars and publish on only
    some of them — the chart then reads the previous period's value.
    MEASURED on a 90-minute context of a 30-minute chart gated by
    ``bar_index % 3 != 1``, against an ungated call of the same expression:
    TradingView delivers the same series on every bar for a call in an ``if``,
    in either branch of an ``if`` / ``else`` holding one context each, in a
    ternary, behind ``and``, through a helper in each of those positions, and
    for ``request.security_lower_tf``.

    The clone is the child's own code, so the path is forced here: every write,
    and every call of a helper performing one, is lifted in front of the guards
    standing between it and the clone's body (:class:`_Forcer`), inside the
    helper functions first and then in the clone's own body. Branches the
    EXPRESSION depends on are untouched — they are part of the subtree
    TradingView compiles into the security context.

    A writing helper defined at module level is shared with ``main()``, so the
    clone gets forced copies of the module-level definitions on the call chain
    as nested ``def``s, which shadow the originals inside the clone only.

    :param module: The lowered module.
    :param clone: The emitted clone, modified in place.
    :param sids: The contexts whose write must become unconditional.
    :return: Whether anything was rewritten.
    """
    hit = _any_sid_write(sids)
    outer: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for node in module.body:
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not is_script_entry(node) and not node.name.startswith(CLONE_PREFIX)):
            outer.setdefault(node.name, []).append(node)
    nested = _nested_defs(clone)
    shared = {name: nodes for name, nodes in outer.items() if name not in nested}
    reaching_shared = _reaching_defs(shared, hit)
    memo: dict[int, object] = {}
    copies = [ast_walk.clone(node, memo)
              for name in sorted(reaching_shared) for node in shared[name]]

    defs = dict(nested)
    for node in copies:
        defs.setdefault(node.name, []).append(node)
        for name, nodes in _nested_defs(node).items():
            defs.setdefault(name, []).extend(nodes)
    reaching = _reaching_defs(defs, hit)

    def test(candidate: ast.AST) -> bool:
        # Both targets are calls, and ``hit`` holds for no other node
        if not isinstance(candidate, ast.Call):
            return False
        if hit(candidate):
            return True
        return isinstance(candidate.func, ast.Name) and candidate.func.id in reaching

    shared_forcer = _Forcer(test, _plain_aliases(list(copies)))
    for node in copies:
        for sub in [node, *[n for nodes in _nested_defs(node).values() for n in nodes]]:
            sub.body = shared_forcer.func_body(sub)
    forcer = _Forcer(test, _plain_aliases([clone]))
    for nodes in nested.values():
        for node in nodes:
            node.body = forcer.func_body(node)
    clone.body = forcer.func_body(clone)
    if shared_forcer.changed:
        at = ast_walk.docstring_end(clone.body)
        clone.body[at:at] = copies
        # The clone comes located, and so does every node the forcing makes
        # (each takes the location of the statement it is lifted from); only
        # the copied module-level definitions may still lack one.
        fix_locations(clone)
    return forcer.changed or shared_forcer.changed


def _build_clone(main: ast.FunctionDef, kept: list[int], name: str) -> ast.FunctionDef:
    """Build the clone function from ``main``'s signature and the kept body.

    The clone carries no ``@script.*`` decorator — it is not an entry point the
    runner may discover — but it keeps ``main``'s parameter list so the child
    can call it with no arguments exactly like ``main``. The defaults the clone
    RUNS with are bound from ``main`` afterwards (see :func:`_bind_defaults`);
    the copied default expressions stay until input lowering has processed the
    signature. Final emission replaces them with inert placeholders.

    Only the KEPT statements are copied, through one memo shared across the
    statements of the clone, so an object hanging off several of them is copied
    once.
    """
    memo: dict[int, object] = {}
    clone = copy.copy(main)
    clone.name = name
    clone.decorator_list = []
    clone.args = ast_walk.clone(main.args, memo)
    clone.returns = ast_walk.clone(main.returns, memo)
    # PEP 695 type parameters exist from Python 3.12 on; a Pyne script never
    # has any, but the field must not stay shared with ``main`` where it does.
    type_params = getattr(main, 'type_params', None)
    if type_params is not None:
        clone.type_params = ast_walk.clone(type_params, memo)
    body = [ast_walk.clone(main.body[index], memo) for index in kept]
    clone.body = body or [ast.Pass()]
    ast.copy_location(clone, main)
    fix_locations(clone)
    return clone


def _unlocated(node: ast.AST) -> bool:
    """Whether :func:`locations.fix_locations` would fill a location of ``node``."""
    attributes = node._attributes
    return (('lineno' in attributes and not hasattr(node, 'lineno'))
            or ('end_lineno' in attributes and getattr(node, 'end_lineno', None) is None)
            or ('col_offset' in attributes and not hasattr(node, 'col_offset'))
            or ('end_col_offset' in attributes
                and getattr(node, 'end_col_offset', None) is None))


class _CloneSource:
    """``main()``'s parts copied and located once, for several clones to copy.

    Every clone :func:`_build_clone` makes copies and locates most of ``main()``
    again. When a module gets several clones, each part — the signature, and
    every statement on its first use — is copied and located here once instead,
    and a clone copies the located parts: a copy of a located tree needs no
    locating, and copying a copy takes the fast path of :func:`ast_walk.clone`
    for the nodes the earlier passes left a field short of.

    The result is the clone :func:`_build_clone` builds:
    :func:`locations.fix_locations` fills a node from its own ancestors,
    and every part is located under a root carrying what the clone's root
    carries. The one exception is an unlocated node standing in two parts:
    the part visited first decides its location, and which part that is
    depends on what the clone keeps. A ``main()`` holding one is not served
    (:meth:`usable`).
    """

    def __init__(self, main: ast.FunctionDef) -> None:
        self._main = main
        # One memo across every part keeps a node ``main()`` shares between two
        # parts shared between their copies, as one clone's memo does.
        self._memo: dict[int, object] = {}
        root = copy.copy(main)
        root.decorator_list = []
        root.args = ast_walk.clone(main.args, self._memo)
        root.returns = ast_walk.clone(main.returns, self._memo)
        type_params = getattr(main, 'type_params', None)
        if type_params is not None:
            root.type_params = ast_walk.clone(type_params, self._memo)
        root.body = []
        ast.copy_location(root, main)
        fix_locations(root)
        self._root = root
        # The root's location without its signature, to locate one statement
        # at a time under: the signature holds every input default and is
        # located already.
        holder = copy.copy(root)
        holder.args = ast.arguments(posonlyargs=[], args=[], kwonlyargs=[],
                                    kw_defaults=[], defaults=[])
        holder.returns = None
        if type_params is not None:
            holder.type_params = []
        self._holder = holder
        self._stmts: dict[int, ast.stmt] = {}

    @staticmethod
    def usable(main: ast.FunctionDef, walks: _OwnWalks) -> bool:
        """Whether no unlocated node of ``main()`` stands in two of its parts.

        :param main: The script's ``main()``.
        :param walks: The module's own-walk cache.
        :return: Whether :class:`_CloneSource` builds the same clones.
        """
        signature = [main.args, *([main.returns] if main.returns is not None else []),
                     *getattr(main, 'type_params', ())]
        parts: list[Iterable[ast.AST]] = [
            itertools.chain.from_iterable(ast_walk.walk(root) for root in signature),
            *(_whole_walk(stmt, walks) for stmt in main.body),
        ]
        owner: dict[int, int] = {}
        for part, nodes in enumerate(parts):
            for sub in nodes:
                if _unlocated(sub) and owner.setdefault(id(sub), part) != part:
                    return False
        return True

    def _stmt(self, index: int) -> ast.stmt:
        """The located copy of ``main()``'s statement at ``index``."""
        stmt = self._stmts.get(index)
        if stmt is None:
            stmt = ast_walk.clone(self._main.body[index], self._memo)
            self._holder.body = [stmt]
            fix_locations(self._holder)
            self._stmts[index] = stmt
        return stmt

    def build(self, kept: list[int], name: str, last: bool = False) -> ast.FunctionDef:
        """The clone :func:`_build_clone` builds for ``kept`` and ``name``.

        :param kept: The indexes of the statements the clone keeps.
        :param name: The clone's name.
        :param last: Whether no clone is built after this one. The last one
            takes the located parts themselves instead of a copy of them: no
            later clone copies them any more, and a copy would have the very
            shape they have, the nodes they share included.
        :return: The clone.
        """
        memo: dict[int, object] = {}
        root = self._root
        clone = copy.copy(root)
        clone.name = name
        clone.decorator_list = []
        if last:
            clone.body = [self._stmt(index) for index in kept]
        else:
            clone.args = ast_walk.clone(root.args, memo)
            clone.returns = ast_walk.clone(root.returns, memo)
            if getattr(root, 'type_params', None) is not None:
                clone.type_params = ast_walk.clone(root.type_params, memo)
            clone.body = [ast_walk.clone(self._stmt(index), memo) for index in kept]
        if not clone.body:
            clone.body = [ast.Pass()]
            fix_locations(clone)
        return clone


def _bind_defaults(main_name: str, clone_name: str) -> list[ast.stmt]:
    """Statements rebinding the clone's parameter defaults to ``main``'s.

    The values ``main`` was bound with include the configured inputs. The clone
    receives the same defaults without evaluating their expressions again.
    """
    def place(name: str, attr: str, ctx: ast.expr_context) -> ast.expr:
        # The type pass is behind us, so every emitted expression carries its
        # own stamp; a function object's dunder is opaque runtime state.
        return stamp_lowering(
            ast.Attribute(value=ast.Name(id=name, ctx=ast.Load()), attr=attr, ctx=ctx),
            OBJECT)

    def assign(attr: str) -> ast.stmt:
        return ast.Assign(targets=[place(clone_name, attr, ast.Store())],
                          value=place(main_name, attr, ast.Load()))

    stmts = [assign('__defaults__'), assign('__kwdefaults__')]
    for stmt in stmts:
        fix_locations(stmt)
    return stmts


def finalize_clone_defaults(node: ast.Module) -> None:
    """Make generated clone defaults inert after the input lowering passes.

    :param node: The lowered module, before bytecode emission
    """
    for statement in node.body:
        if (isinstance(statement, ast.FunctionDef)
                and statement.name.startswith(CLONE_PREFIX)
                and statement.name.endswith(CLONE_SUFFIX)):
            statement.args.defaults = [ast.copy_location(ast.Constant(None), default)
                                       for default in statement.args.defaults]
            statement.args.kw_defaults = [
                ast.copy_location(ast.Constant(None), default) if default is not None else None
                for default in statement.args.kw_defaults]
