"""
The Pine type inference engine.

Walks a module and gives every expression a Pine type, which it stamps on the
node itself (``node._pine_ty``). Later passes reuse the node objects, so the
stamp travels with the tree into the lowered form;
the passes that BUILD a wrapper node have to carry it over explicitly, which
is what ``inherit_ty`` is for.

Completeness on the Pine-expressible subset is the point, not best effort.
Int-ness has a CLOSED set of origins -- an int literal, an ``int``-ish
annotation, an int-returning lib name, an ``int()`` cast -- and travels over a
closed set of operators, so anything still UNKNOWN afterwards has genuinely
left the Pine world.

An unannotated user-function parameter is typed PER CALL SITE, which is what
TradingView measurably does: the parameter's type is JOIN(type of its default,
type of the argument), and the body behaves as if instantiated once per
distinct parameter-type tuple. There are no clones here -- one body is
analysed once per context, and the results are kept apart in the type table.
A node reached in several contexts carries the JOIN of what they found, and a
call site whose overload pin the contexts disagree on carries the per-context
pins (``node._pine_pins``) instead of a single one, for a later pass to turn
into per-instance data.

A call into an IMPORTED module is the one place that rule stops. Such a callee
is typed from its DECLARED signature alone -- the interface its module
publishes -- and never from the argument types at the call site: the callee's
body belongs to another module, which is analysed once, on its own. An
overload group is still pinned there, because a pin selects among signatures
and needs no body. Every interface consulted is recorded in ``table.deps``, so
the loader can tell when a dependency's signatures moved -- and so is every
Pyne module the module imports, consulted or not, because the lowering routes
a call on whatever object an import binds, which may live one module further
out than any interface the types read.

The other bounded fixpoint that remains is the loop one: a loop-carried
variable only reaches its type on the second walk of the body.

This module is analysis-only: it rewrites nothing, clones nothing and pins
nothing. That keeps it testable one rule at a time, and keeps the rules
(``pine_type_rules``) separable from the walking done here.
"""
import ast
from bisect import bisect_right
from collections import deque
from collections.abc import Callable, Container, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final

from ..core.errors import Code
from ..errorcodes import (
    CALL_ARGUMENT_COUNT, CALL_ARGUMENT_TWICE, CALL_ARGUMENT_TYPE, CALL_BOUND_NOT_NUMBER,
    CALL_MISSING_ARGUMENT, CALL_NO_OVERLOAD, CALL_POSITIONAL_COUNT, CALL_TOO_FEW_ARGUMENTS,
    CALL_UNKNOWN_PARAMETER, CONSTRUCTOR_FIELD_COUNT, CONSTRUCTOR_FIELD_TYPE,
    CONSTRUCTOR_MISSING_FIELD, LOOP_ENTER_ARITY, LOOP_STEP_ARITY, METHOD_CALL_SHAPE,
    OVERLOAD_ARGUMENT_UNKNOWN, OVERLOAD_NOT_DECIDED,
    TYPE_CALLEE_NOT_NAME, TYPE_CONFLICT, TYPE_CONTEXT_LIMIT, TYPE_DECLARED_MISMATCH,
    TYPE_FIELD_ASSIGN_MISMATCH, TYPE_IMPORT_CYCLE, TYPE_IMPORT_NOT_FOUND, TYPE_IMPORT_REJECTED,
    TYPE_IMPORTED_TWICE,
    TYPE_INDEX_NOT_PINE, TYPE_LIB_NAMESPACE_CALL, TYPE_LIB_VALUE_CALL, TYPE_LOOP_BOUNDS_UNKNOWN,
    TYPE_LOOP_COUNTER_FIELD, TYPE_METHOD_NOT_EXPORTED, TYPE_METHOD_NOT_FOUND, TYPE_NO_FIELD,
    TYPE_NO_FIELD_TO_ASSIGN, TYPE_NOT_ITERABLE, TYPE_NOT_LIB_NAME, TYPE_NOT_SERIES,
    TYPE_OPERAND_MISMATCH, TYPE_OPERAND_UNKNOWN, TYPE_PIN_PER_CONTEXT, TYPE_REBOUND_DEFINED,
    TYPE_REBOUND_IMPORTED, TYPE_RECURSION, TYPE_STARRED_TARGET, TYPE_SUPPRESSED_IMPORT,
    TYPE_UNANNOTATED_IMPORT, TYPE_UNKNOWN_CALL, TYPE_UNKNOWN_CALLEE, TYPE_UNKNOWN_CLASS_FIELD,
    TYPE_UNKNOWN_CLASS_METHOD, TYPE_UNKNOWN_CLASS_STORE, TYPE_UNPACK_COUNT,
    TYPE_WIDEN_PER_CONTEXT,
)
from . import ast_walk
from . import module_interface
from .factory_fields import FactoryFields, dotted_name
from .lib_registry import (
    lib_dispatchers, lib_registry, lib_routes, lib_star_exports, lib_types,
)
from .module_paths import module_found, module_spec_origin, package_member
from .node_ids import ID_ATTR, assign_node_ids, node_id
from .pine_type_report import unknown_diags
from .pine_type_rules import (
    INT, FLOAT, BOOL, STR, COLOR, TYPELESS, UNKNOWN, UNCHECKED, VOID, OBJECT, NUMERIC,
    join, binop_type, unaryop_type, compare_type, annotation_type, bare_wrapper,
    LIB_TYPE_OVERRIDES, OVERRIDE_PARAM_NAMES, BUILTIN_CALL_TYPES, BUILTIN_NAME_TYPES,
    TY_ATTR, get_ty, set_ty, inherit_ty,
    constant_type, PIN_ANY, pin_for, pin_chars, get_pins, set_pin, set_pins, set_vector,
    get_varying, set_varying,
    WIDEN_FLOAT, WIDEN_BOOL, WIDEN_ITEMS, WIDEN_MATRIX, WIDEN_STRING_NA, WIDEN_NUMBER_NA,
    WIDEN_BOOL_NA, WIDEN_NA_TEXT, WIDEN_ARRAY_NA, WIDEN_MAP_NA, WIDEN_MATRIX_NA, CONTAINER_NA_WIDENS,
    NA_TEXT_PARAMS,
    NOT_PINE_STRINGS, set_widen, get_widen_site,
    set_widen_site, get_widens, set_widens, is_na_widen, set_na_class,
    overload_result, ImplSig, overload_choice, overload_binding, overload_candidates,
    indexed_pin, pin_index, pine_choice, pine_keyword_choice, value_rival, value_chars,
    default_fit, FIT_REQUIRED, resolve_pin, is_unsettled, annotation_qualifier, qualifier_choice,
    has_twin,
    impl_sig, _param_defaults, _DYN_DEFAULT,  # noqa: internal API
    CLASS_SEP, LIB_MODULE, METHOD_NAMESPACES, SCALARS, PINE_LOOP, array_of, builtin_class_id,
    class_id, class_of, element_of, elements_of, is_array,
    is_map, is_matrix, is_tuple, key_of, matrix_of, namespace_of,
    object_ty, render_ty, shape_conflict, ternary_takes_first, tuple_of, value_of,
)
from .pine_type_table import (
    Analyser, Binding, CallSite, ClassSig, ContextKey, ContextResult, Diag, ExportSig,
    FuncSig, ModuleInterface, PineTypeTable, Unknown, qualify,
)
from .pine_qualifier import (
    CONST, SERIES, NOT_READ, WINDOW_CALLS, SERIES_LENGTH_KEYWORD, lib_value_qualifier,
    lib_call_qualifier, builtin_call_qualifier, window_length, get_series_lens,
    set_series_len, set_series_lens,
)
from .python_names import is_stdlib
from .script_entry import is_script_entry
from .security_default import is_requested, requested_functions

__all__ = ['infer_module', 'lib_classes', 'lib_namespaces', 'lib_routes',
           'lib_star_exports', 'TY_ATTR', 'get_ty', 'set_ty', 'inherit_ty']

#: How many times a loop body is re-inferred before the types are declared
#: stable. Both lattices are two high (int -> float -> unknown, const -> simple
#: -> series), so a binding can only move four times; the last pass exists to
#: OBSERVE that nothing moved.
_MAX_LOOP_PASSES = 5

#: Ceiling on how many per-call-site contexts one module may produce. Contexts
#: follow the call GRAPH, so a module that fans out through many layers of
#: generic helpers could in principle produce a path-shaped explosion. Real
#: scripts stay an order of magnitude below this (MEASURED: the largest of a
#: thousand published scripts needs 546, walked in under half a second); the
#: limit exists so a pathological one degrades to UNKNOWN instead of hanging
#: the compiler.
_MAX_CONTEXTS = 5000

#: The receivers ``core.pine_method.method_call`` never asks for a Python attribute
#: of their own: a Pine scalar has no methods, so a library method of the name of a
#: ``str`` / number attribute (``replace``, ``format``) still reaches the library,
#: and an na of no type is looked up by its declared type, which is none
_SCALAR_RECEIVERS: Final = frozenset({INT, FLOAT, BOOL, STR, TYPELESS})

#: The Python attributes of the objects an array and a map are, which answer a
#: method called by name before any library does
_LIST_ATTRS: Final = frozenset(dir(list))
_DICT_ATTRS: Final = frozenset(dir(dict))
#: The public attributes of ``types.color.Color``, the object a color is: every
#: other name called on a color reaches the libraries
_COLOR_ATTRS: Final = frozenset({'a', 'b', 'g', 'r', 'rgb', 't', 'value'})

#: What ``core.pine_udt.udt`` gives every user class besides its fields, which
#: answers a method called by name before any library does
_UDT_ATTRS: Final = frozenset({'copy', 'new'})

#: How each shape-reading override form derives its answer from the type of
#: the argument it names. Each one DECLINES -- answers UNKNOWN or a bare
#: object, which the caller turns into "no answer" -- where the shape it
#: needs is not there, so the call falls through to the lib's annotation.
_SHAPE_FORMS: Final[dict[str, Callable[[str], str]]] = {
    'array_of_map_keys': lambda ty: array_of(key_of(ty)),
    'array_of_map_values': lambda ty: array_of(value_of(ty)),
    'array_of_elem': lambda ty: array_of(element_of(ty)),
    'array_of_arg': array_of,
    'matrix_of_arg': matrix_of,
    'map_key': key_of,
    'map_value': value_of,
    'elem': element_of,
    # A container comes back as itself, but only a container of the KIND the
    # callee is for: ``array.copy`` of a tuple is a list at run time, whose
    # positions the tuple's types say nothing about
    'same_array': lambda ty: ty if is_array(ty) else UNKNOWN,
    'same_matrix': lambda ty: ty if is_matrix(ty) else UNKNOWN,
    'same_map': lambda ty: ty if is_map(ty) else UNKNOWN,
}

#: A node that opens a lexical scope of its own.
_Scope = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)

#: Node classes no scan of ``_scan_tree`` finds anything under: a name, a
#: constant, an expression context, an operator
_HOLLOW: frozenset[type] = frozenset(
    cls for cls in vars(ast).values()
    if isinstance(cls, type) and (cls in (ast.Name, ast.Constant) or issubclass(
        cls, (ast.expr_context, ast.operator, ast.unaryop, ast.cmpop, ast.boolop))))

#: The node classes besides ``Name`` that bind or declare a name in their scope
#: (see ``_scope_facts``)
_BINDING_TYPES: frozenset[type] = frozenset({
    ast.alias, ast.ExceptHandler, ast.MatchAs, ast.MatchStar, ast.MatchMapping, ast.Global,
    ast.Nonlocal})

#: Where one position stands in a module body's control flow: the chain of
#: (compound statement, branch label) pairs leading down to it from the body.
#: Two positions are mutually exclusive when the first branch they take apart
#: is one no single pass runs both of -- see ``_mutually_exclusive``.
_BranchPath = tuple[tuple[ast.stmt, str], ...]

#: Expression class -> the ``_Inference._e_<class>`` rule typing it (class name
#: lowercased), None for a class with no rule; resolved on first sight instead of
#: per node
_EXPR_RULES: dict[type, Callable[..., str] | None] = {}

#: Expression class -> how ``_Inference._expr_qual`` derives its qualifier;
#: resolved on first sight (``_qual_rule``) instead of matched per node
_QUAL_RULES: dict[type, Callable[..., int]] = {}


def _walker_rule(rule: Callable[[Any], str]) -> Callable[..., str]:
    """
    A static expression rule in the calling convention of the walk.

    ``_Inference._expr`` calls every rule as ``rule(walker, node)``; a rule that
    needs nothing of the walker is a static method and takes the node alone.

    :param rule: The static rule
    :return: The rule, taking the walker as well
    """
    return lambda walker, node: rule(node)

_LIB_CLASSES: dict[str, 'ClassSig'] = {}
_LIB_SCALARS: dict[str, str] = {}
_LIB_BIT_SETS: set[str] = set()
_LIB_NAMESPACES: set[str] = set()


def lib_classes() -> dict[str, ClassSig]:
    """
    The classes the lib publishes, with the fields they declare, loaded once.

    A ``chart.point`` knows its class like any other object, so ``p.price``
    is the field's declared type -- but a builtin class says what it holds in
    the type package rather than in a module interface, which is why the
    generated registry carries it.

    :return: Class id -> what that class declares
    """
    if not _LIB_CLASSES:
        published = lib_registry()['classes']
        for name, fields in published.items():
            cid = builtin_class_id(name)
            _LIB_CLASSES[cid] = ClassSig(name=name, id=cid, fields=dict(fields), methods={})
    return _LIB_CLASSES


def lib_scalar_classes() -> dict[str, str]:
    """
    The lib classes that ARE a scalar, loaded once.

    ``format.percent`` is a ``Format``, and a ``Format`` is a string: Pine
    spells such a constant as a ``const string``, and the parameter that takes
    it is annotated ``str``. The registry records which classes derive from a
    scalar so the value fits the parameter without losing its own identity.

    :return: Class id -> the scalar it is
    """
    if not _LIB_SCALARS:
        published = lib_registry().get('scalar_classes') or {}
        _LIB_SCALARS.update({object_ty(builtin_class_id(name)): scalar
                             for name, scalar in published.items()})
    return _LIB_SCALARS


def lib_bit_sets() -> set[str]:
    """
    The lib classes that are a set of flags, loaded once.

    ``display.all - display.status_line`` and ``text.format_bold +
    text.format_italic`` combine two sets into one of the same class: that is
    the only arithmetic Pine has over such a value.

    :return: The object type of every such class
    """
    if not _LIB_BIT_SETS:
        _LIB_BIT_SETS.update(object_ty(builtin_class_id(name))
                             for name in lib_registry().get('bit_sets') or ())
    return _LIB_BIT_SETS


def _binop_type(op: ast.operator, left: str, right: str) -> str:
    """
    Type of a binary arithmetic expression over two typed operands.

    :param op: The operator node
    :param left: Type of the left operand
    :param right: Type of the right operand
    :return: Type of the result
    """
    if isinstance(op, (ast.Add, ast.Sub)) and left == right and left in lib_bit_sets():
        return left
    return binop_type(op, left, right)


def lib_namespaces() -> set[str]:
    """
    Every dotted path the registry's names hang off, derived once.

    A namespace is not a name the registry lists -- ``ta`` has entries under
    it, not one of its own -- yet a script does pass the module object itself
    around (``shadowed_namespace(lib_alias, lib.ta)``). Such a reference is a
    known non-scalar, and telling it from a misspelled lib name needs the set
    of prefixes.

    :return: The dotted namespace paths
    """
    if not _LIB_NAMESPACES:
        for key in lib_types():
            parts = key.split('.')
            for depth in range(1, len(parts)):
                _LIB_NAMESPACES.add('.'.join(parts[:depth]))
    return _LIB_NAMESPACES


def infer_module(tree: ast.Module, module_path: str = '', *,
                 analyse: Analyser | None = None,
                 pipeline_hash: str = '',
                 qualify_windows: bool = False,
                 source: str = '') -> PineTypeTable:
    """
    Infer and stamp the Pine types of a whole module.

    One walk is enough. A call to a helper defined further down used to read
    UNKNOWN and needed the whole module re-walked until the return types
    stopped moving; now the call itself drives the analysis of the callee --
    the definitions are collected up front, so definition order says nothing
    about what a call site can know.

    :param tree: The module to walk; it is stamped in place
    :param module_path: Absolute source path, for diagnostics
    :param analyse: Produces an imported module's interface from its source
                    path when no transform of this process published it, for
                    resolving a call into another module
    :param pipeline_hash: Digest of the transform pipeline, which an imported
                          module's cached interface has to have been built by
    :param qualify_windows: Whether to decide the machine of every window call
                            (``pine_qualifier.WINDOW_CALLS``) from the qualifier
                            of its length -- a script's, never a lib module's
    :param source: The module's source text, for the range of a diagnostic that
                   covers the module name of an import; without it the
                   diagnostic is a point
    :return: The derived type table
    """
    assign_node_ids(tree)
    engine = _Inference(module_path, analyse=analyse, pipeline_hash=pipeline_hash,
                        qualify_windows=qualify_windows, source=source)
    # The module answers None for itself while it is being walked, which is
    # what terminates an import cycle -- and marking it HERE rather than only
    # in ``lookup`` is what makes the cycle visible to the module that has it,
    # instead of to a throwaway re-analysis one level further down
    with module_interface.analysing_scope(module_path):
        engine.run(tree)
    return engine.table


@dataclass(slots=True)
class _Frame:
    """One live lexical scope of the walk: its id and the names it binds."""
    #: Scope id, the same identity ``table.funcs`` and ``table.bindings`` use
    scope: str
    #: Names bound in THIS context of the scope, kept apart from every other
    names: dict[str, Binding] = field(default_factory=dict)
    #: Names the scope declared ``global``: they are not bound here at all,
    #: they read and write the MODULE's binding
    declared_global: set[str] = field(default_factory=set)
    #: Names it declared ``nonlocal``: the same, against the nearest
    #: enclosing function scope that has them
    declared_nonlocal: set[str] = field(default_factory=set)
    #: Names a bare ``x: Series`` declared before anything was assigned to them
    declared_series: set[str] = field(default_factory=set)
    #: Names a statement of the function binds anywhere in its body: local for
    #: the whole body, so they hide the module's names before the binding runs too
    local_names: set[str] = field(default_factory=set)
    #: Name of a ``pine_loop(...)`` counter object -> the type its counter
    #: has, the join of the bounds it was built and stepped with
    loop_counters: dict[str, str] = field(default_factory=dict)
    #: Name -> every typeless ``na`` stored into it, with its position inside the
    #: stored value (empty for the value itself, an index path into a tuple
    #: literal): the na of whatever type the name's assignments join to at that
    #: position, re-decided on each assignment
    na_stores: dict[str, list[tuple[ast.expr, tuple[int, ...]]]] = field(default_factory=dict)
    #: Binding key of a segment -> the key of the segment that was open where it
    #: started (``_Segments``): the variable it continues unless their types
    #: say they are two
    segment_parents: dict[str, str] = field(default_factory=dict)
    #: Binding key of a segment -> the key of the binding it turned out to
    #: continue, decided at its first store (``_continued``)
    continued: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class _ScopeFacts:
    """
    What one lexical scope's own statements bind, declare and read.

    Nested scopes are not descended into: their bindings, declarations and
    reads belong to them. Their HEADERS -- decorators, defaults, annotations,
    bases -- are evaluated where the nested scope stands, and are read here.
    """
    #: Every name a statement binds by something other than a ``def`` -- see
    #: ``_bound_positions``, which answers the same with the positions
    bound: set[str]
    #: Names a ``global`` statement sends to the module scope
    declared_global: set[str]
    #: Names a ``nonlocal`` statement sends to an enclosing function scope
    declared_nonlocal: set[str]
    #: Every name read, the nested scopes' headers included
    loaded: set[str]
    #: The nested definitions, classes and lambdas, headers' lambdas included
    nested: tuple[_Scope, ...]


@dataclass(slots=True, frozen=True)
class _Import:
    """
    A module-level name an import binds, and the module it reaches.

    ``attrs`` is what the import spelling already consumed: ``from m import f``
    binds ``f`` with ``('f',)`` still to resolve against module ``m``, while
    ``import a.b as x`` binds ``x`` to module ``a.b`` with nothing left over.
    """
    #: Dotted module the import statement names
    module: str
    #: Attribute path the spelling consumed, module-relative
    attrs: tuple[str, ...]


@dataclass(slots=True, frozen=True)
class _Shadowed:
    """
    A name bound to a Pine library merged over the builtin namespace it shadows.

    MEASURED: ``shadowed_namespace`` resolves MEMBER BY MEMBER -- what the
    library exports comes from the library, every other member from the
    builtin namespace -- so the binding has to carry both halves.
    """
    #: The import the merged namespace wraps
    source: _Import
    #: Registry prefix of the builtin namespace, e.g. ``'ta'``
    namespace: str


class _Inference:
    """The walker. One instance per module."""

    def __init__(self, module_path: str, *, analyse: Analyser | None = None,
                 pipeline_hash: str = '', qualify_windows: bool = False, source: str = ''):
        self.table = PineTypeTable(module_path=module_path)
        #: The module's source text, empty when it was not handed over
        self._source = source
        #: How an imported module's interface is produced when the registry
        #: has none. Not ``_analyse`` -- that name is the walker's own body
        #: analysis
        self._analyser = analyse
        #: Which pipeline an imported module's cached interface must come from
        self._pipeline_hash = pipeline_hash
        #: Live lexical scopes, outermost first; the module scope is ``''``
        self._frames: list[_Frame] = [_Frame('')]
        self.table.bindings[''] = self._frames[0].names
        #: Names bound by the enclosing lib import, e.g. ``lib``
        self._lib_aliases: set[str] = set()
        #: id(node) -> the node and the registry key it references (``_lib_name``)
        self._lib_names: dict[int, tuple[ast.AST, str | None]] = {}
        #: Module-level name -> the import that binds it. Module level only: a
        #: function-level import is a local of that scope and stays opaque,
        #: the same shapes the isolation pass declines to resolve
        self._imports: dict[str, _Import] = {}
        #: Module-level name -> the merged namespace ``shadowed_namespace``
        #: binds it to
        self._shadowed: dict[str, _Shadowed] = {}
        #: Name -> the positions its OWN import (or its ``shadowed_namespace``
        #: assignment) binds it at. Every other module-level binding of that
        #: name is a rebinding, and makes the import unusable
        self._import_positions: dict[str, set[tuple[int, int]]] = {}
        #: Names more than one import binds. ``_imports`` holds one entry per
        #: name, so such a name has no single answer to give -- which module
        #: it reaches depends on which statement ran last, and two of them in
        #: exclusive branches make even that unanswerable
        self._multi_imports: set[str] = set()
        #: Dotted module name -> its source path, resolved without importing
        #: the module itself
        self._module_paths: dict[str, str | None] = {}
        #: Source path -> the interface that module publishes. One lookup per
        #: module for the whole walk, however many call sites reach it
        self._interfaces: dict[str, ModuleInterface | None] = {}
        #: Whether each function spelled its return type out
        self._annotated_returns: dict[str, bool] = {}
        #: Scope-qualified ids of the module's ``@overload`` groups -- the only
        #: user callees where a call site has anything to choose between; in
        #: declaration order, which is the order the table publishes them in
        self._overload_groups: dict[str, None] = {}
        #: Every implementation's return type per group, in declaration order.
        #: A group's own type is what they all agree on (``overload_result``),
        #: so the entries have to stay apart until the last one is known
        self._group_returns: dict[str, list[str]] = {}
        #: Def node id -> its slot in its group's ``_group_returns`` list. Keyed
        #: by the NODE, so a body analysed out of declaration order -- or twice
        #: -- still fills in its own return and never another's
        self._group_slot: dict[int, int] = {}
        #: Every definition, by scope-qualified id. A list, because an overload
        #: group spells several implementations under one id
        self._defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        #: Scope id -> the names that scope binds by something OTHER than a
        #: ``def``. Such a name is not the definition's any more, whatever the
        #: definition is called
        self._rebound: dict[str, set[str]] = {}
        #: Def node ids that already have at least one context
        self._walked: set[int] = set()
        #: Def node ids of the generic overload implementations: nested, not
        #: exported, with a parameter that has no annotation. A call that
        #: reaches one alone instantiates it, like a plain definition
        #: (``_generic_call``)
        self._generic_impls: set[int] = set()
        #: The generic implementations already walked in their declaration context
        self._generic_declared: set[int] = set()
        #: ``id()`` of the definitions no walk ever enters, see ``_uninstantiated_def``,
        #: and of the export signature shims, see ``_own_class_nodes``
        self._uninstantiated: set[int] = set()
        #: ``id()`` of the nodes every walk typed, with types that have no join,
        #: see ``_restamped``
        self._varying: set[int] = set()
        #: Context ids, innermost last; 0 is the module body itself
        self._contexts: list[int] = [0]
        self._next_context = 1
        #: (function id, parameter tuple, def node id) whose analysis has not
        #: returned yet
        self._in_progress: set[tuple[str, tuple[str, ...], int | None]] = set()
        #: How many of the walks in progress were started for implementations a
        #: group call may not reach (``_ensure_group``); under one, a call that
        #: selects an implementation in progress is not known to be a recursion
        self._unsure_walks = 0
        #: Def node id -> the enclosing-scope names its body reads, computed
        #: once per definition: the lexically resolved ones and the ones a
        #: ``global`` declaration sends straight to the module scope
        self._free: dict[int, tuple[tuple[str, ...], tuple[str, ...]]] = {}
        #: id(scope node) -> that scope's ``_scope_free`` answer. An enclosing
        #: definition's answer is built from its nested scopes' answers, so
        #: without it every nested scope is rescanned once per enclosing one
        self._scope_free_memo: dict[int, tuple[_Scope, frozenset[str], frozenset[str]]] = {}
        #: id(scope node) -> the node and what its own statements bind, declare
        #: and read (``_scope_facts``). The collection, every context's frame and
        #: the free-name scan all ask it, and none of the answers depends on the
        #: context. The frames only ever read the sets.
        self._facts_memo: dict[int, tuple[_Scope, _ScopeFacts]] = {}
        #: id(name node) -> the key it is bound under, for every occurrence of a
        #: local outside its first segment (``_Segments``); every other name is
        #: bound under its own spelling
        self._segment_keys: dict[int, str] = {}
        #: id(definition) -> the definition and its segments' parents, once scanned
        self._segments_memo: dict[int, tuple[ast.AST, dict[str, str]]] = {}
        #: id(def node) -> the node and its own ``return`` statements, in the
        #: order the return type joins them. A body is analysed once per context,
        #: but where its returns stand does not move
        self._returns_memo: dict[int, tuple[ast.AST, list[ast.Return]]] = {}
        #: id(def node) -> the node and the bare names it calls (``_called_names``)
        self._called_memo: dict[int, tuple[ast.AST, set[str]]] = {}
        #: One call site's analysis identity -- everything but the
        #: free-variable types of a memo key, plus the call node -> the memo
        #: key that currently answers it. What makes a re-analysis of the SAME
        #: site under widened enclosing types supersede the stale one instead
        #: of joining it, while leaving a different site its own context
        self._anchors: dict[tuple, ContextKey] = {}
        #: Node id -> type THIS walk gave it. A body walked in two contexts
        #: gives its nodes two types; the stamp on the node is their join, so
        #: the walk needs its own view to derive a context's own answers from
        self._ty: dict[int, str] = {}
        #: Node id -> context id -> the pin that context justified
        self._pins: dict[int, dict[int, str | None]] = {}
        # Per value node: the conversion each context decided it needs on its
        # way into a float-element container (see ``_record_widen``)
        self._widens: dict[int, dict[int, str | None]] = {}
        #: Value node id -> the node, for the per-instance conversion sites
        self._widen_nodes: dict[int, ast.expr] = {}
        #: Where the running context collects its inner pins; None at module
        #: level, which owns no context result
        self._pin_sink: list[dict[int, str | None] | None] = [None]
        #: Definitions whose body walk is still owed, per live walk
        self._pending: list[list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]] = [[]]
        #: Function ids whose signature already absorbed one context
        self._signed: set[str] = set()
        #: Overload call node id -> the node, for the sites whose disagreeing
        #: contexts are reported (``_report_context_pins``)
        self._pin_reports: dict[int, ast.Call] = {}
        #: Overload call node id -> context id -> whether the value dispatch of
        #: that context runs the implementation its pin selects
        self._pin_settled: dict[int, dict[int, bool]] = {}
        #: Overload call node id -> the node and, per context id, how the static
        #: types decide it: None where they name the implementation, the 1-based
        #: position of the first positional argument of unknown type, else the
        #: name of the first keyword argument of unknown type, or 0 where every
        #: type is known and they still do not (``_report_undecided``)
        self._undecided: dict[int, tuple[ast.Call, dict[int, int | str | None]]] = {}
        #: Node ids of the varying sites whose every instance is handed its
        #: vector entry (``_stamp_instance_vectors``)
        self._delivered: set[int] = set()
        #: Contexts an instance is created in with no instance vector: reached
        #: through a call site the per-instance channel does not record (a
        #: method call, a call this analysis could not bind)
        self._unvectored: set[int] = set()
        #: Call node id -> calling context id -> the context the callee was
        #: instantiated in there. What ``_pins`` is for an overload site, this
        #: is for a call to a generic user function: the per-instance channel
        #: needs to know WHICH instantiation each caller's instance reaches
        self._call_ctx: dict[int, dict[int, int]] = {}
        #: Call node id -> scope-qualified id of the generic user function it
        #: calls, for the same reason
        self._callee_key: dict[int, str] = {}
        #: Module-scope name -> every position it is bound at by something
        #: other than a ``def``, each with the branch path it stands on. Module
        #: bindings are SEQUENTIAL, so a call above all of them still reaches
        #: the definition -- and one in a branch the call cannot share reaches
        #: it wherever it stands
        self._module_rebinds: dict[str, list[tuple[tuple[int, int], _BranchPath]]] = {}
        #: Module-scope name -> the position of every ``def`` that binds it, the
        #: stores ``_module_rebinds`` leaves out
        self._module_def_positions: dict[str, list[tuple[int, int]]] = {}
        #: The module-scope names every store of which is an ``Exported()`` proxy,
        #: see ``_own_export``
        self._own_proxies: frozenset[str] = frozenset()
        #: The branch path of every module statement, for the same question
        self._branches = _BranchIndex(())
        #: The loop statements the walk is inside, outermost first. A loop
        #: body runs again after its own later statements, so a rebinding
        #: anywhere in one reaches the calls above it on the next iteration
        self._loop_stack: list[ast.stmt] = []
        #: Every class name an annotation of this module may name -> its class
        #: id, its own and its imports' alike; filled in before anything reads
        #: an annotation
        self._classes: dict[str, str] = {}
        #: The class ids among ``_classes`` that are enums, the only classes a
        #: map key may be; filled in together with ``_classes``
        self._enums: frozenset[str] = frozenset()
        #: Class id -> how this module spells the class in value position: its
        #: own classes by name, an imported one by the path that reached it
        #: (an annotation's spelling, a constructor's callee). It is what the na
        #: OF a class is built with where a typeless ``na`` goes as one
        self._class_spellings: dict[str, str] = {}
        #: Lib class name -> the name a ``pynecore.types`` import binds it to,
        #: the one spelling of a builtin class (``Line``) this module has
        self._type_imports: dict[str, str] = {}
        #: Dotted module name -> whether an import of it finds a module
        self._module_found: dict[str, bool] = {}
        #: Module-level name -> the dotted module that cannot be found behind
        #: it, for every name an import of a missing library binds and every
        #: alias merged over one. A read of such a name is UNCHECKED. A module
        #: that is found but cannot be used is one too (``_check_usable``)
        self._unchecked: dict[str, str] = {}
        #: The reports that stand for the UNCHECKED names, in report order: one
        #: per module that is missing or cannot be used
        self._unchecked_reports: list[Diag] = []
        #: Source path -> what the lookup at the import answered for it
        self._probes: dict[str, ModuleInterface | None] = {}
        #: Source paths of the imported modules that cannot be used: no lookup
        #: asks about them again, and nothing is reported for them past the import
        self._refused: set[str] = set()
        #: The module being walked
        self._module_tree = ast.Module(body=[], type_ignores=[])
        #: Names the module reads somewhere, filled in on the first import that
        #: is reported only where what it binds is used
        self._loaded_names: frozenset[str] | None = None
        #: Class id -> what that class declares. Its own classes are here, and
        #: so is every class of every interface this module consulted: a value
        #: reaching this module from another one carries its class id, and a
        #: field read of it needs the fields behind that id
        self._class_sigs: dict[str, ClassSig] = dict(lib_classes())
        #: Class id -> method name -> its definition, for the classes this
        #: module DECLARES. A Pine method is a free function whose first
        #: parameter is annotated with the class, so what a receiver reaches is
        #: resolved through the ordinary scope search on that name; the node is
        #: what the published signature is derived from
        self._class_methods: dict[str, dict[str, ast.FunctionDef]] = {}
        #: Class id -> method name -> (its key in ``table.funcs``, the scope the
        #: class stands in), for the methods declared IN the class bodies of
        #: this module. Those are attributes of the receiver, so a call through
        #: one reaches its definition directly
        self._members: dict[str, dict[str, tuple[str, str]]] = {}
        #: Nodes a shape complaint was already reported for, a join conflict
        #: keyed with the name of what it joined. A body is walked once per
        #: context and again per loop pass, and one mismatch is one complaint
        #: however many walks find it
        self._shape_diags: set[int | tuple[int, str]] = set()
        #: The ``field(default_factory=...)`` calls that stand as UDT field defaults
        self._factory_fields: set[int] = set()
        self._factory = FactoryFields(ast.Module(body=[], type_ignores=[]))
        #: The diagnostic that took every pin away from the module, once one has
        self._pins_suppressed: Diag | None = None
        #: Call nodes whose shape or argument types the callee rejected
        self._bad_calls: set[int] = set()
        #: Security id -> the expressions ``__sec_write__`` publishes under it.
        #: What a ``__sec_read__`` of the same id evaluates to
        self._sec_writes: dict[str, list[ast.expr]] = {}
        #: Functions whose every ``return`` gives a security read: an unpack of
        #: their call, like one of the read itself, may name fewer values than
        #: the tuple gives
        self._requested: set[str] = set()
        #: Node id -> Pine qualifier THIS walk gave it, the qualifier twin of
        #: ``_ty``: a context reads its own answers back from here
        self._q: dict[int, int] = {}
        #: Qualifiers of the conditions (``if`` tests, loop bounds) enclosing the
        #: running statement, within the body being walked
        self._conds: list[int] = []
        #: Call node id -> qualifier of what the user function it called returns,
        #: in the context this walk instantiated it in
        self._call_q: dict[int, int] = {}
        #: Whether window calls get their machine decided here -- see
        #: ``infer_module``
        self._qualify_windows = qualify_windows
        #: Window call node id -> context id -> whether its length is series. What
        #: ``_pins`` is for an overload site, this is for a window call
        self._series_len: dict[int, dict[int, bool]] = {}
        #: Window call node id -> the node, for the stamps written at the end
        self._window_nodes: dict[int, ast.Call] = {}
        #: Node id of a local ``x: Series`` declaration's target -> context id ->
        #: its history kind (``_history_kind_of``) in that context
        self._local_kinds: dict[int, dict[int, str | None]] = {}

    # --- scope plumbing --------------------------------------------------

    @property
    def _scope(self) -> str:
        return self._frames[-1].scope

    @property
    def _context(self) -> int:
        return self._contexts[-1]

    @staticmethod
    def _qualify(scope: str, name: str) -> str:
        """The scope-qualified identity of a name declared in one scope."""
        return qualify(scope, name)

    def _resolve_func(self, name: str, node: ast.AST) -> tuple[str, int, bool] | None:
        """
        The signature a call name resolves to, searching outward.

        Function signatures are keyed the same way bindings are, because a bare
        ``helper()`` means a DIFFERENT function in each enclosing scope that
        defines one; keying by the bare name alone let two same-named nested
        helpers overwrite each other's return type.

        The frame index comes back with the key: the callee's lexical parents
        are exactly the frames up to and including that one, which is the
        environment its body has to be walked in.

        A name a scope on the way also BINDS is reported as shadowed, and a
        shadowed name must be treated as unresolvable. Its runtime value is
        whatever was assigned to it, so everything derived from the definition
        -- its contexts, its pin, its instance vector -- would describe a
        function the call never reaches; the vector is the dangerous one, since
        it is handed to the callee that DOES run and indexes that one's slots.
        The isolation pass routes such a name through its uniform path for the
        same reason, so the two passes agree on which names are opaque.

        Where the shadowing is decided differs by scope, though, because
        Python's own binding rules do -- see ``_reaches_def``.

        :param name: The name as the call spells it
        :param node: The call node, for the module scope's ordering rule
        :return: (key in ``table.funcs``, declaring frame index, shadowed), or
                 None when no definition of that name is live at all
        """
        shadowed = False
        for index in range(len(self._frames) - 1, -1, -1):
            scope = self._frames[index].scope
            if name in self._rebound.get(scope, ()) \
                    and not self._reaches_def(scope, name, node):
                shadowed = True
            key = self._qualify(scope, name)
            if key in self.table.funcs:
                return key, index, shadowed
        return None

    def _reaches_def(self, scope: str, name: str, node: ast.AST) -> bool:
        """
        Whether a call reaches the definition despite a rebinding of its name.

        MODULE scope binds sequentially: ``result = f(1 / 2)`` written above
        ``f = other`` calls the definition, because the rebinding has not run
        yet when the call does. A FUNCTION body has no such order -- a name
        assigned anywhere in it is local to the whole of it, so a call above
        the assignment raises ``UnboundLocalError`` rather than reaching an
        outer definition -- which is why this only ever answers for the module,
        and only for a call the module body itself makes.

        A loop up there does not suspend that order, it only adds a back edge:
        a module-level loop COMPLETES before the statement below it runs, so
        ``for _ in range(1): result = f(1 / 2)`` followed by ``f = other``
        calls the definition on every iteration. What the back edge does add is
        the loop's OWN later statements -- a rebinding standing after the call
        inside the same loop body has run by the second iteration -- so a
        rebinding shadows the call when it stands above it, or anywhere inside
        a loop that encloses it.

        Order is not the whole of it either, because BRANCHES break it: with
        ``if flag: f = other`` and the call in the ``else``, the rebinding
        stands above the call and no run of the module executes both, so the
        call always reaches the definition. Reading position alone lost the pin
        there. A rebinding a branch keeps away from the call is therefore
        skipped -- unless a loop puts it back in reach, since the next
        iteration is free to take the branch this one did not.

        :param scope: The scope the rebinding was found in
        :param name: The name being called
        :param node: The call node
        :return: True when the definition is what the call reaches
        """
        if scope or len(self._frames) > 1:
            return False
        rebinds = self._module_rebinds.get(name)
        if not rebinds:
            return False
        at = (_line(node), _col(node))
        path = self._branches.of(at)
        spans = [_span(loop) for loop in self._loop_stack]
        for position, rebind_path in rebinds:
            if any(start <= position <= end for start, end in spans):
                return False
            if _mutually_exclusive(rebind_path, path):
                continue
            if position < at:
                return False
        return True

    def _bindings(self) -> dict[str, Binding]:
        return self._frames[-1].names

    def _declared_home(self, name: str) -> dict[str, Binding] | None:
        """
        Where a ``global``/``nonlocal`` declaration sends one name.

        The declaration moves the name WHOLE, reads and writes alike, so the
        walk that types a body and the memo key that decides whether it has to
        run again look at the same binding. ``global`` lands on the module
        however many same-named locals stand in between; ``nonlocal`` lands on
        the nearest enclosing function scope that has the name, and a
        ``nonlocal`` no scope answers is not valid Python at all -- the local
        frame is what is left of it.

        :param name: The name being bound or read
        :return: The name map to use, or None for an ordinary local
        """
        current = self._frames[-1]
        if name in current.declared_global:
            return self._frames[0].names
        if name in current.declared_nonlocal:
            for frame in reversed(self._frames[1:-1]):
                if name in frame.names:
                    return frame.names
            return current.names
        return None

    def _lookup(self, name: str) -> Binding | None:
        """Find a name in the innermost live scope that has it."""
        name = self._canonical(name)
        current = self._frames[-1]
        if SEGMENT_SEP in name:
            return current.names.get(name)
        if current.declared_global or current.declared_nonlocal:
            declared = self._declared_home(name)
            if declared is not None:
                return declared.get(name)
        for frame in reversed(self._frames):
            found = frame.names.get(name)
            if found is not None:
                return found
        return None

    def _bind(self, name: str, ty: str, node: ast.AST, unknown: Unknown | None = None,
              series: bool = False, qual: int = SERIES, persistent: bool = False) -> None:
        """
        Record an assignment.

        Re-assigning a name JOINS with what it already had: Pine's variables
        are single-typed, and a branch that stores a float into an int-typed
        variable widens it for every later read.

        The qualifier joins the same way, plus the conditions the reassignment
        stands under that the declaration did not: a variable declared 8 and
        reassigned 9 under a series ``if`` is series, while one reassigned 8
        unconditionally stays const. A ``var`` reassigned anywhere is series.

        A ``global``/``nonlocal`` name is written where it LIVES, not here --
        otherwise the scope that widens it and the closure that reads it would
        be looking at two different bindings.

        ``name`` is the binding KEY (``_key``): a local that splits into
        segments is bound once per segment.
        """
        name = self._canonical(name)
        bindings = self._declared_home(name)
        if bindings is None:
            bindings = self._bindings()
        existing = bindings.get(name)
        if existing is None:
            name = self._continued(name, ty)
            existing = bindings.get(name)
        line = getattr(node, 'lineno', 0)
        series = series or name in self._frames[-1].declared_series
        decl = node_id(node)
        if existing is None:
            bindings[name] = Binding(name=name, ty=ty, line=line, unknown=unknown, series=series,
                                     qual=qual, depth=len(self._conds), persistent=persistent,
                                     decl=decl)
            self._note_na_store(bindings, name, ty, node)
            return
        # A series declaration holds for the name, whatever is assigned later
        existing.series = existing.series or series
        existing.persistent = existing.persistent or persistent
        if decl is not None and decl == existing.decl:
            # The loop fixpoint walking the declaration again, not a reassignment
            existing.qual = max(existing.qual, qual)
        elif existing.persistent:
            existing.qual = SERIES
        else:
            existing.qual = max(existing.qual, qual,
                                max(self._conds[existing.depth:], default=CONST))
        before = existing.ty
        joined = self._joined(before, ty, node, f'`{_plain_name(name)}`')
        existing.ty = joined
        if joined == UNKNOWN and existing.unknown is None:
            existing.unknown = self._shape_unknown(before, ty, node) or unknown \
                or self._unknown('joined-branches', node, _plain_name(name))
        self._note_na_store(bindings, name, ty, node)
        self._settle_na_stores(bindings, name, joined)

    def _canonical(self, key: str) -> str:
        """
        The key a segment's binding is kept under, once its first store decided it.

        :param key: The binding key of a name node (``_key``)
        :return: The key of the binding it continues, or the key itself
        """
        if SEGMENT_SEP not in key:
            return key
        # A segment key is spelled per function, and only that function's own
        # frame ever asks for it: no nested scope reaches a name that splits
        return self._frames[-1].continued.get(key, key)

    def _continued_key(self, name: str) -> str:
        """
        The key a store finds the variable it may continue under.

        :param name: The key about to be stored
        :return: The key itself once it is bound or decided, else the nearest
                 bound segment it replaced
        """
        frame = self._frames[-1]
        key: str | None = self._canonical(name)
        while key is not None and key not in frame.names:
            parent = frame.segment_parents.get(key)
            key = None if parent is None else self._canonical(parent)
        return name if key is None else key

    def _continued(self, name: str, ty: str) -> str:
        """
        The key a segment's first store binds under: its own, or the one it continues.

        A segment opens at every store that reads nothing of the name, and most
        of those are Pine's ``:=`` on a variable declared above: ``x = 1`` and,
        further down, ``x = 2.5`` are one variable, and it is a float from the
        start. So a segment takes the binding of the one it replaced, and the
        two are joined the way any reassignment is. Only a store whose type
        CONFLICTS with that binding proves a second variable -- Pine has no
        variable holding both -- and gets a binding of its own. The first
        segment of a block replaces nothing: it is another block's variable.

        :param name: The key being bound for the first time
        :param ty: The type stored
        :return: The key to bind under
        """
        frame = self._frames[-1]
        if name not in frame.segment_parents:
            return name
        found = self._continued_key(name)
        if found == name or _conflicting(frame.names[found].ty, ty):
            return name
        frame.continued[name] = found
        return found

    def _frame_of(self, bindings: dict[str, Binding]) -> _Frame | None:
        """The live frame whose names these are, if it is one of the walk's."""
        return next((frame for frame in reversed(self._frames) if frame.names is bindings), None)

    def _note_na_store(self, bindings: dict[str, Binding], name: str, ty: str,
                       node: ast.AST) -> None:
        """
        Remember every typeless ``na`` a value stored into a name holds.

        :param bindings: The names of the scope the store binds in
        :param name: The name stored
        :param ty: The type stored
        :param node: The value stored
        """
        if not isinstance(node, ast.expr):
            return
        frame = self._frame_of(bindings)
        if frame is None:
            return
        stored = frame.na_stores.setdefault(name, [])
        for value, path in _typeless_nas(node, ty):
            if not any(found is value for found, _ in stored):
                stored.append((value, path))

    def _settle_na_stores(self, bindings: dict[str, Binding], name: str, ty: str) -> None:
        """
        Convert every typeless ``na`` stored into a name to the na of the name's type.

        A hand-written ``result = na`` followed by ``result = f()`` in a branch
        declares nothing: the variable's type is the join of its assignments, and
        the na it started as is the na of that type -- the way the declared
        ``float result = na`` the compiler would spell it reads. It is re-decided
        on every assignment, so a later branch that moves the join, or breaks it,
        has the last word. A tuple's ``[na, na]`` start is the same per position:
        each element is the na of the type its position joins to.

        :param bindings: The names of the scope the store binds in
        :param name: The name stored
        :param ty: The type the name's assignments join to now
        """
        frame = self._frame_of(bindings)
        if frame is None:
            return
        for value, path in frame.na_stores.get(name, ()):
            self._record_widen(value, _na_widen(_element_at(ty, path)))

    def _joined(self, left: str, right: str, node: ast.AST, what: str) -> str:
        """
        Join two types one expression may have, reporting a SHAPE conflict.

        Two branches producing different shapes is a Pine compile error, not
        an untypable expression: ``array<int>`` and ``array<float>`` are
        different types and the language rejects a variable that holds either.
        So the join is UNKNOWN -- widening them to "some object" would throw
        away exactly the element type the next read needs -- and the walker
        says so, because ``join`` is a pure function on strings and has no
        node to point at. Two known types that do not join at all -- a string
        against a number, a bool against an object -- are the same error, and
        are reported the same way; only a side that is unknown, typeless or a
        bare object says nothing, since it may be the cascade of something
        reported already.

        :param left: The type established so far
        :param right: The type the new branch produces
        :param node: Where the two meet
        :param what: How the joined thing is named in the message
        :return: The joined type
        """
        joined = join(left, right)
        if is_tuple(left) and is_tuple(right) \
                and len(elements_of(left)) == len(elements_of(right)):
            # Two tuples of one arity join position by position, and so are
            # they reported: a conflict in one position leaves the others
            # typed, which is what the unpack that follows needs, and each
            # pair that disagrees is named with its position
            for index, (item, other) in enumerate(zip(elements_of(left), elements_of(right))):
                self._joined(item, other, node, f'element {index + 1} of {what}')
            return joined
        conflict = shape_conflict(left, right)
        if conflict is None and joined == UNKNOWN \
                and left not in _NO_FIT_CHECK and right not in _NO_FIT_CHECK:
            conflict = (left, right)
        if conflict is None:
            return joined
        nid = node_id(node)
        # One node is one complaint per named thing, however many walks find it;
        # the positions of a tuple are as many things
        key = (nid, what)
        if nid is not None and key in self._shape_diags:
            return joined
        if nid is not None:
            self._shape_diags.add(key)
        # The DIAGNOSTIC is what marks the program wrong, and it points at the
        # pair that disagrees
        self._diag(
            TYPE_CONFLICT, (what, render_ty(conflict[0]), render_ty(conflict[1])), node,
            self._shape_unknown(conflict[0], conflict[1], node)
            or self._unknown('joined-branches', node,
                             f'{render_ty(conflict[0])} vs {render_ty(conflict[1])}'),
            fix='make both branches the same type')
        return joined

    @staticmethod
    def _shape_unknown(left: str, right: str, node: ast.AST) -> Unknown | None:
        """
        The provenance of a type lost to a shape conflict.

        :param left: One type
        :param right: The other type
        :param node: Where they meet
        :return: The provenance, or None when the conflict is not one of shape
        """
        if shape_conflict(left, right) is None:
            return None
        return Unknown(reason='shape-mismatch', line=getattr(node, 'lineno', 0),
                       col=getattr(node, 'col_offset', 0),
                       detail=f'{render_ty(left)} vs {render_ty(right)}')

    @staticmethod
    def _unknown(reason: str, node: ast.AST, detail: str = '') -> Unknown:
        return Unknown(reason=reason, line=getattr(node, 'lineno', 0),
                       col=getattr(node, 'col_offset', 0), detail=detail)

    def _diag(self, code: Code, args: tuple[str, ...], node: ast.AST,
              origin: Unknown | None = None, fix: str = '') -> None:
        """
        Report a typing complaint.

        :param code: The registry code of the complaint
        :param args: The code's parameters, as the message shows them
        :param node: Where it is reported
        :param origin: Where the type was lost
        :param fix: The concrete remedy
        """
        self.table.diags.append(Diag(
            message=code.render(*args), line=getattr(node, 'lineno', 0),
            col=getattr(node, 'col_offset', 0), origin=origin, fix=fix,
            code=code.code, args=args))

    # --- the per-node type view ------------------------------------------

    def _ty_of(self, node: ast.AST) -> str:
        """
        The type THIS walk gave a node.

        Not the stamp: the stamp is the join over every context that reached
        the node, and a context has to derive its own answers -- its return
        type, its overload pins -- from what IT found, or an int context that
        shares a body with a float one would read the float back.

        :param node: A node this walk has already visited
        :return: Its type in the running context
        """
        nid = node_id(node)
        if nid is not None and nid in self._ty:
            return self._ty[nid]
        return get_ty(node)

    def _stamp(self, node: ast.expr, ty: str) -> str:
        """
        Record a node's type in this walk, and JOIN it into the node's stamp.

        The stamp is what the later passes read, and they see one tree, not one
        per context -- so it has to be the type that is true for every context
        the node is reached in. Joining is also what makes the loop fixpoint
        safe: a binding only ever moves upward, so re-walking a body can widen
        a stamp but never silently narrow one.

        :param node: The node being typed
        :param ty: Its type in the running context
        :return: ``ty``
        """
        nid = node_id(node)
        if nid is not None:
            self._ty[nid] = ty
        existing = getattr(node, TY_ATTR, None)
        set_ty(node, ty if existing is None else self._restamped(node, existing, ty))
        return ty

    def _restamped(self, node: ast.AST, existing: str, ty: str) -> str:
        """
        The stamp of a node an earlier walk already typed.

        Two walks that each found a type the other's does not join with leave
        the stamp without one, and the node is recorded as varying: a helper's
        parameter given an int array at one call site and a float array at
        another is typed in every instance, which a single stamp cannot spell.
        A walk that found no type at all takes the node out again.

        :param node: The node being typed
        :param existing: Its stamp so far
        :param ty: Its type in the running context
        :return: The new stamp
        """
        joined = join(existing, ty)
        if joined in (UNKNOWN, UNCHECKED):
            if ty in (UNKNOWN, UNCHECKED):
                self._varying.discard(id(node))
            elif existing not in (UNKNOWN, UNCHECKED):
                self._varying.add(id(node))
        return joined

    # --- entry point -----------------------------------------------------

    def run(self, tree: ast.Module) -> None:
        """Walk a module: the lib aliases, the imports, the definitions, the body."""
        self._factory = FactoryFields(tree)
        for node in ast_walk.walk_statements(tree):
            if isinstance(node, ast.ImportFrom) and node.module == 'pynecore':
                self._lib_aliases.update(a.asname or a.name for a in node.names)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith('pynecore.lib'):
                        self._lib_aliases.add(alias.asname or alias.name.split('.')[0])
        # A module with no explicit import still spells lib references
        # ``lib.<name>`` after normalization
        self._lib_aliases.add('lib')

        self._branches = _BranchIndex(tree.body)
        self._module_rebinds = {
            name: [(position, self._branches.of(position)) for position in positions]
            for name, positions in _bound_positions(tree.body).items()}
        self._module_def_positions = {
            name: [position for position, _ in defs]
            for name, defs in _module_defs(tree.body).items()}
        self._rebound[''] = set(self._module_rebinds)
        self._own_proxies = frozenset(
            name for name, stores in _export_proxies(tree.body).items()
            if len(self._module_rebinds.get(name, ())) == stores
            and name not in self._module_def_positions)
        annotations, self._sec_writes = _scan_tree(tree)
        self._requested = requested_functions(tree)
        self._module_tree = tree
        self._collect_imports(tree)
        self._collect_classes(tree, annotations)
        self._collect(tree.body, '')
        self._body(tree.body)
        self._flush_pending()
        self._stamp_window_machines()
        self._stamp_widen_sites()
        self._stamp_instance_vectors(tree)
        self._suppress_pins(tree)
        self._report_context_pins()
        self._report_undecided()
        self._report_unhandled_widens()
        # Where the types ran out, once per cause: the coverage meter of a
        # hand-written script, the first error of an edge module
        self.table.diags.extend(unknown_diags(
            tree, self.table, self._uninstantiated, self._varying))
        # The implementations are only final once every body has been walked:
        # an unannotated return only gets its type from the walk. Published
        # here so a consumer -- the module interface, and through it another
        # module's call sites -- reads the same shapes the selection does.
        for key in self._overload_groups:
            self.table.groups[key] = tuple(self._impl_sigs(key))
        # What the module interface publishes. Computed here rather than from
        # the shapes alone, because the answer is POSITIONAL: which binding a
        # name ends the module's run under is what an importer receives, and
        # the groups are only known once every definition has been collected
        self.table.exportable = _exportable_names(
            tree.body, self._module_rebinds, self._overload_groups)
        self._publish_methods()
        # Last, so it records and nothing reads it: no type here rests on it
        self._record_imports(tree)
        if self._unchecked:
            self._demote_unchecked(tree)

    def _demote_unchecked(self, tree: ast.Module) -> None:
        """
        Turn every UNCHECKED the walk left behind into UNKNOWN.

        UNCHECKED exists so that a missing library is reported once instead of at
        every use, which the diagnostics are done with by now. The passes that read
        the stamps and the table, and the modules that read the interface built
        from it, treat a value nothing is known about one way, and this is it.

        :param tree: The walked module
        """
        for node in ast_walk.walk(tree):
            ty = getattr(node, TY_ATTR, None)
            if ty is not None and UNCHECKED in ty:
                setattr(node, TY_ATTR, _demoted(ty))
        table = self.table
        for names in table.bindings.values():
            for binding in names.values():
                if binding.ty == UNCHECKED and binding.unknown is None:
                    binding.unknown = Unknown(reason='missing-library', line=binding.line, col=0,
                                              detail=binding.name)
                binding.ty = _demoted(binding.ty)
        for func in table.funcs.values():
            func.params = [_demoted(param) for param in func.params]
            func.ret = _demoted(func.ret)
        contexts: dict[ContextKey, ContextResult] = {}
        for (scope, params, caller, definition, env, quals), result in table.contexts.items():
            result.params = tuple(_demoted(param) for param in result.params)
            result.ret = _demoted(result.ret)
            key = (scope, tuple(_demoted(param) for param in params), caller, definition,
                   tuple((name, _demoted(ty), qual) for name, ty, qual in env), quals)
            contexts.setdefault(key, result)
        table.contexts = contexts
        for call in table.calls:
            call.ty = _demoted(call.ty)
        for sig in table.class_sigs.values():
            for name, ty in sig.fields.items():
                sig.fields[name] = _demoted(ty)
            for methods in (sig.methods, sig.members):
                for name, export in methods.items():
                    methods[name] = _demoted_export(export)
        for methods in table.extensions.values():
            for name, export in methods.items():
                methods[name] = _demoted_export(export)
        table.groups = {key: tuple(_demoted_impl(impl) for impl in impls)
                        for key, impls in table.groups.items()}

    def _publish_methods(self) -> None:
        """
        Give every class the signatures of the methods declared on it.

        Last, because a method's return type is only final once its body has
        been walked. What this publishes is what a DEPENDENT needs: a receiver
        of an imported class reaches the method through the class, not through
        the module's own name for it.

        A method on a class this module does NOT declare goes to the
        extensions instead: it belongs to no class of ours, and a dependent
        finds it by searching the modules it imports, the way the runtime does.
        """
        keys = {id(node): key for key, defs in self._defs.items() for node in defs}
        for cid, methods in self._class_methods.items():
            sig = self.table.class_sigs.get(cid)
            for name, node in methods.items():
                published = self._published_method(name, node, keys.get(id(node), ''))
                if published is None:
                    continue
                if sig is not None:
                    sig.methods[name] = published
                else:
                    # A method on a class another module declares: it belongs
                    # to no class of ours, and travels as an extension
                    self.table.extensions.setdefault(cid, {})[name] = published
        for cid, members in self._members.items():
            sig = self.table.class_sigs.get(cid)
            if sig is None:
                continue
            for name, (key, _) in members.items():
                definitions = self._defs.get(key)
                published = None if not definitions \
                    else self._published_method(name, definitions[-1], key)
                if published is not None:
                    sig.members[name] = published

    def _published_method(self, name: str, node: ast.FunctionDef,
                          key: str) -> ExportSig | None:
        """
        The signature a method is published with, receiver first.

        :param name: The method name
        :param node: Its definition
        :param key: Its key in ``table.funcs``
        :return: The signature, or None when the definition has none
        """
        func = self.table.funcs.get(key)
        if func is None:
            return None
        # The table's classes, which a dependent reads the signature with: a
        # class of a missing library is no type it knows
        shape = impl_sig(node, func.ret, self._ty_of, self.table.classes, self._enums)
        positional = list(node.args.posonlyargs) + list(node.args.args)
        return ExportSig(
            name=name, kind='function', params=shape.params,
            required=shape.required, open_ended=shape.open_ended, ret=shape.ret,
            annotated=all(annotation_type(arg.annotation, self.table.classes, self._enums)
                          != UNKNOWN for arg in positional),
            line=_line(node), names=shape.names)

    def _collect_imports(self, tree: ast.Module) -> None:
        """
        Record what the module's own imports bind, before anything is typed.

        Module level only, and for the same reason the isolation pass reads
        only those: a function-level import binds a local of that scope, and a
        relative one names a package this pass has no anchor for. ``pynecore``
        itself is left out because the lib registry already owns those names,
        and the standard library because it publishes no Pine interface.

        The ``shadowed_namespace`` bindings come second: what they merge is one
        of the imports, so the import map has to be complete first.

        One name, one import. A name two statements bind is recorded as
        unusable instead: the map holds a single entry per name, and picking
        either of two imports would type the call against a module it may
        never reach -- two spellings in exclusive branches have no answer at
        all, and a later import simply replaces the earlier one.

        An import whose module cannot be found, or cannot be used, is reported
        here, once per module (``_check_found``, ``_check_usable``), and the names
        it binds are UNCHECKED.

        :param tree: The module being walked
        """
        statements = list(_module_statements(tree.body))
        for stmt in statements:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.asname:
                        self._add_import(alias.asname, _Import(alias.name, ()), alias)
                    else:
                        # ``import a.b.c`` binds ``a``, and the rest of the
                        # path is spelled out again at every use
                        head = alias.name.split('.')[0]
                        self._add_import(head, _Import(head, ()), alias)
                    self._check_found(alias.name, alias.asname or alias.name.split('.')[0],
                                      alias, alias, ())
            elif isinstance(stmt, ast.ImportFrom) and stmt.module and not stmt.level:
                for alias in stmt.names:
                    self._add_import(alias.asname or alias.name,
                                     _Import(stmt.module, (alias.name,)), alias)
                    if stmt.module == 'pynecore.types' or stmt.module.startswith('pynecore.types.'):
                        self._type_imports[alias.name] = alias.asname or alias.name
                    self._check_found(stmt.module, alias.asname or alias.name, stmt, alias,
                                      [item.name for item in stmt.names])
        for stmt in statements:
            self._add_shadowed(stmt)

    def _check_found(self, dotted: str, bound: str, spelled: ast.AST, alias: ast.alias,
                     members: Sequence[str]) -> None:
        """
        Mark a name an import binds UNCHECKED when its module cannot be found.

        Not found means what the import itself would raise ``ModuleNotFoundError``
        for (``module_paths.module_found``): the module the statement names --
        ``a.b`` of ``import a.b`` and of ``from a.b import x`` -- is nowhere the
        import looks for it. A module that is found and still publishes no
        interface (it fails to parse, it is no Pyne code, it closes an import
        cycle) is reported by ``_check_usable`` instead, and a name a found module
        does not export is reported where it is used, as before. A module PyneCore or
        the standard library provides is never asked about. A ``from`` import
        that takes a submodule with a source out of the package is found too,
        whatever the host knows of the package itself (a directory without an
        ``__init__.py`` has no source of its own).

        The missing module is reported once, at the first import that names it.
        A name the lib registry answers (``lib`` itself, which ``import lib.x.y``
        binds) is not marked: the lib references a script spells through it are
        not the library's.

        :param dotted: The dotted module the statement names
        :param bound: The name the import binds
        :param spelled: Where the module name is written: the ``import`` alias, or
                        the ``from`` statement whose module name follows ``from``
        :param alias: The alias that binds ``bound``
        :param members: The names a ``from`` import takes out of the module, empty
                        for an ``import``
        """
        if _publishes_nothing(dotted):
            return
        found = self._module_found.get(dotted)
        if found is None:
            found = self._module_found[dotted] = module_found(dotted)
        if found or any(member != '*' and self._module_source(f'{dotted}.{member}') is not None
                        for member in members):
            self._check_usable(dotted, bound, spelled, alias, members)
            return
        if alias.name != '*' and bound not in self._lib_aliases:
            self._unchecked[bound] = dotted
        if any(diag.code == TYPE_IMPORT_NOT_FOUND.code and diag.args == (dotted,)
               for diag in self.table.diags):
            return
        keyword = b'from' if isinstance(spelled, ast.ImportFrom) else b''
        span = _dotted_span(self._source, _line(spelled), _col(spelled), dotted, keyword)
        line, col, end_line, end_col = span if span is not None \
            else (_line(spelled), _col(spelled), 0, 0)
        self.table.diags.append(Diag(
            message=TYPE_IMPORT_NOT_FOUND.render(dotted), line=line, col=col,
            origin=Unknown(reason='missing-library', line=line, col=col, detail=dotted),
            fix='put the library where the import looks for it, or correct the module path',
            end_line=end_line, end_col=end_col, code=TYPE_IMPORT_NOT_FOUND.code,
            args=(dotted,)))
        self._unchecked_reports.append(self.table.diags[-1])

    def _check_usable(self, dotted: str, bound: str, spelled: ast.AST, alias: ast.alias,
                      members: Sequence[str]) -> None:
        """
        Mark a name an import binds UNCHECKED when the module it reaches cannot be used.

        The module is found, but the lookup at the import gets no interface for a
        reason of the module's own (``module_interface.rejection``): its transform
        raised an error, it is no Pyne code, it cannot be read -- or it closes an
        import cycle. Its names are then UNCHECKED, as a missing library's are, and
        the module is reported once, at the first import that names it:

        * one that raises an error is reported whatever the module uses, since
          importing it fails (``TYPE_IMPORT_REJECTED``, with the error's first line);
        * one that is no Pyne code or cannot be read, and one that closes a cycle
          (``TYPE_IMPORT_CYCLE``), only where the module reads a name the import
          binds: importing it works, and only what it gives is not known.

        The module a ``from`` import takes a submodule out of is not what the name
        reaches: the submodule is. A module without a source (a namespace
        directory, an extension module) is not asked about. The lookup makes no
        dependency and installs nothing: what it found is handed to the dependency
        record later (``_record_imports``), as a lookup there would find it.

        :param dotted: The dotted module the statement names
        :param bound: The name the import binds
        :param spelled: Where the module name is written (see ``_check_found``)
        :param alias: The alias that binds ``bound``
        :param members: The names a ``from`` import takes out of the module, empty
                        for an ``import``
        """
        target, path = dotted, None
        if members and alias.name != '*':
            path = self._module_source(f'{dotted}.{alias.name}')
            if path is not None:
                target = f'{dotted}.{alias.name}'
        if path is None:
            path = self._module_source(dotted)
        if path is None:
            return
        if path not in self._probes:
            self._probes[path] = module_interface.lookup(path, self._analyser,
                                                         self._pipeline_hash)
        if self._probes[path] is not None:
            return
        cycle = module_interface.closes_cycle(path)
        rejection = None if cycle else module_interface.rejection(path)
        if not cycle and rejection is None:
            return
        self._refused.add(path)
        named = alias.name != '*' and bound not in self._lib_aliases
        if rejection is None or not rejection.raises:
            if self._loaded_names is None:
                self._loaded_names = frozenset(
                    node.id for node in ast_walk.walk(self._module_tree)
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load))
            if not named or bound not in self._loaded_names:
                return
        if named:
            self._unchecked[bound] = target
        code = TYPE_IMPORT_CYCLE if rejection is None else TYPE_IMPORT_REJECTED
        if any(diag.code == code.code and diag.args[0] == target
               for diag in self._unchecked_reports):
            return
        keyword = b'from' if isinstance(spelled, ast.ImportFrom) else b''
        span = _dotted_span(self._source, _line(spelled), _col(spelled), dotted, keyword)
        line, col, end_line, end_col = span if span is not None \
            else (_line(spelled), _col(spelled), 0, 0)
        if rejection is None:
            diag = Diag(
                message=TYPE_IMPORT_CYCLE.render(target), line=line, col=col,
                origin=Unknown(reason='import-cycle', line=line, col=col, detail=target),
                fix=f'break the import cycle between {self.table.module_path} and {path}',
                end_line=end_line, end_col=end_col, code=TYPE_IMPORT_CYCLE.code,
                args=(target,))
        else:
            diag = Diag(
                message=TYPE_IMPORT_REJECTED.render(target, rejection.reason), line=line,
                col=col,
                origin=Unknown(reason='rejected-library', line=line, col=col, detail=target),
                fix=f"fix '{target}' first" if rejection.raises
                else 'make the module Pyne code to have what it gives checked',
                end_line=end_line, end_col=end_col, code=TYPE_IMPORT_REJECTED.code,
                args=(target, rejection.reason))
        self.table.diags.append(diag)
        self._unchecked_reports.append(diag)

    def _collect_classes(self, tree: ast.Module, annotations: dict[str, ast.expr]) -> None:
        """
        Every class an annotation of this module may name, with what it holds.

        A UDT is a type, so a parameter annotated with one is annotated --
        reading such a name as unknown made the parameter behave like an
        unannotated one and took the whole export out of the typed world for
        its callers. It is a type with FIELDS, too, so reading it as an
        anonymous object lost every ``obj.field`` behind it. Which names ARE
        classes cannot be answered from the annotation alone: ``Pivot`` is a
        class here and a stray name there, so the map has to be built before
        anything reads an annotation.

        A class is identified by (module, name) and never by the bare name:
        two libraries each publishing a ``Settings`` publish two different
        types, and a value of one must not answer a field of the other.

        Two passes, because a field annotation may name a class declared
        further down or the class itself: the NAMES are resolved first, then
        every field is typed against the complete map.

        The module's own classes come from the tree, whatever scope they are
        declared in -- a forward reference names a class that stands further
        down, and a nested one is nameable from the body it lives in. An
        imported one is resolved through the same interface the calls go
        through, and only for a name some annotation actually spells: an
        import nothing annotates with is not worth an interface lookup.

        The map is over SPELLINGS: an imported class is keyed by the path
        that reaches it (``Settings`` for ``from m import Settings``,
        ``m.Settings`` for a namespace import), because identity is (module,
        name) and two libraries' same-named classes are two different types.
        Keying by the leaf made the second one unreachable -- both spellings
        resolved to whichever interface was consulted first, and every field
        read behind the loser was answered with the winner's type. The
        module's OWN classes stay under their bare names, which is the only
        spelling that reaches them, and a class declared inside a function is
        nameable from every scope. What IS excluded is a class name the module
        binds again at module scope (``class Amount: ...`` then ``Amount =
        int``): the name is that binding's, and reading an annotation on it as
        an object would type against a class nothing holds.

        :param tree: The module being walked
        :param annotations: Every dotted name its annotations spell -> where
        """
        own = self._own_class_nodes(tree)
        module_key = self.table.module_path or ''
        names = {name: class_id(module_key, name) for name in own}
        imported: dict[str, ClassSig] = {}
        unchecked: dict[str, str] = {}
        for spelled, node in annotations.items():
            parts = spelled.split('.')
            if spelled in names or spelled in imported:
                continue
            if parts[0] in self._multi_imports:
                continue
            binding = self._imports.get(parts[0])
            if binding is None:
                continue
            if parts[0] in self._unchecked:
                # A class of a library that cannot be found: what the
                # annotation declares is UNCHECKED (``object_ty``)
                unchecked[spelled] = UNCHECKED
                continue
            if len(parts) == 1:
                # ``from m import C``: the spelling consumed the name already
                if not binding.attrs:
                    continue
                hops, wanted = binding.attrs[:-1], binding.attrs[-1]
            else:
                hops, wanted = binding.attrs + tuple(parts[1:-1]), parts[-1]
            interface = self._interface_of(binding.module, hops, node)
            found = None if interface is None else interface.classes.get(wanted)
            if found is not None:
                imported[spelled] = found
        self._classes = {**{name: sig.id for name, sig in imported.items()}, **unchecked, **names}
        # The table is what the later passes read annotations with, and no
        # other pass knows UNCHECKED
        self.table.classes = {name: cid for name, cid in self._classes.items()
                              if cid != UNCHECKED} if unchecked else self._classes
        enum_bases = _imported_as(tree, 'enum', 'StrEnum')
        self._enums = frozenset(
            [sig.id for sig in imported.values() if sig.enum]
            + [names[name] for name, node in own.items() if _is_enum_class(node, enum_bases)])
        self.table.enums = self._enums
        self._class_spellings = {cid: spelled for spelled, cid in self._classes.items()
                                 if cid != UNCHECKED}
        for sig in imported.values():
            self._class_sigs.setdefault(sig.id, sig)
        self._declare_classes(tree, own, names)

    def _declare_classes(self, tree: ast.Module, own: dict[str, ast.ClassDef],
                         names: dict[str, str]) -> None:
        """
        Type the fields of this module's own classes, and collect its methods.

        Every ``@method`` the module declares is kept, whether it attaches to
        one of these classes or to an imported one -- what tells the two apart
        is where the finished signature is published.

        :param tree: The module being walked
        :param own: Class name -> its declaration
        :param names: Class name -> class id, for this module's own classes
        """
        methods = self._declared_methods(tree)
        for name, node in own.items():
            cid = names[name]
            fields: dict[str, str] = {}
            required = 0
            enum = cid in self._enums
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    fields[stmt.target.id] = annotation_type(stmt.annotation, self._classes,
                                                             self._enums)
                    if stmt.value is None:
                        required += 1
                elif enum and isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                        and isinstance(stmt.targets[0], ast.Name):
                    # ``fast = 'Fast'``: a member, which is a value of the enum
                    fields[stmt.targets[0].id] = object_ty(cid)
            self.table.class_sigs[cid] = ClassSig(
                name=name, id=cid, fields=fields, required=required, methods={}, enum=enum)
        self._class_methods = methods
        self._class_sigs.update(self.table.class_sigs)

    def _declared_methods(self, tree: ast.Module) -> dict[str, dict[str, ast.FunctionDef]]:
        """
        The Pine methods this module declares, by the class they attach to.

        A method is a free function carrying the ``@method`` decorator whose
        FIRST parameter is annotated with the class -- ``def bump(self: Pivot,
        amt: int)``, wherever it stands, since a compiled script declares its
        methods inside ``main``. What is recorded is the bare NAME: which
        definition a receiver reaches is a scope question, and the ordinary
        outward search is what answers it.

        The receiver's class needs no relation to this module: Pine lets one
        library declare a method on another library's UDT, and the runtime
        finds it by searching the modules the script imports. Such a method is
        an EXTENSION, and it is told apart where the results are published.

        :param tree: The module being walked
        :return: class id -> method name -> its definition
        """
        out: dict[str, dict[str, ast.FunctionDef]] = {}
        for node in ast_walk.walk_statements(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not _is_method(node):
                continue
            positional = list(node.args.posonlyargs) + list(node.args.args)
            if not positional:
                continue
            cid = class_of(annotation_type(positional[0].annotation, self._classes, self._enums))
            if cid is not None:
                out.setdefault(cid, {})[node.name] = node
        return out

    def _own_class_nodes(self, tree: ast.Module) -> dict[str, ast.ClassDef]:
        """
        The classes this module declares and still holds, by name.

        A name the module binds at module scope by anything but its own
        ``class`` statement is not one: what stands under it at import time is
        the assignment's value, so an annotation naming it describes an object
        that never exists. The comparison is by POSITION, the same way an
        import's own binding is told from a rebinding of it -- the class
        statement is itself a module-scope binding, so nothing else would tell
        the two apart.

        A library export's signature shim (``class _ProtocolDraw(Protocol)``)
        is not one either. It is typing scaffolding around the module-level
        ``draw: _ProtocolDraw = Exported()`` proxy, erased at run time, and no
        value is ever an object of it: read as a class it typed the proxy as
        one, and an overloaded export, which is declared once per signature,
        as several different ones.

        :param tree: The module being walked
        :return: Class name -> its declaration, the LAST one under that name
        """
        protocols = _imported_as(tree, 'typing', 'Protocol')
        declared: dict[str, list[ast.ClassDef]] = {}
        for node in ast_walk.walk_statements(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if any(isinstance(base, ast.Name) and base.id in protocols for base in node.bases):
                # Nothing in a shim is a value of the program: a parameter that
                # is required after a defaulted one stands there as ``= ...``
                self._uninstantiated.add(id(node))
            else:
                declared.setdefault(node.name, []).append(node)
        out: dict[str, ast.ClassDef] = {}
        for name, nodes in declared.items():
            positions = {(_line(node), _col(node)) for node in nodes}
            if all(position in positions
                   for position, _ in self._module_rebinds.get(name, ())):
                out[name] = nodes[-1]
        return out

    def _add_import(self, name: str, binding: _Import, node: ast.AST) -> None:
        """
        Record one import binding, unless the module behind it is not ours.

        :param name: The name the import binds
        :param binding: What it names
        :param node: The ``alias`` node, whose position identifies the binding
        """
        if _publishes_nothing(binding.module):
            return
        if name in self._imports:
            self._multi_imports.add(name)
        self._imports[name] = binding
        self._import_positions.setdefault(name, set()).add((_line(node), _col(node)))

    def _add_shadowed(self, stmt: ast.stmt) -> None:
        """
        Record a ``N = shadowed_namespace(<import>, lib.<ns>)`` binding.

        :param stmt: A module-level statement, which may be that assignment
        """
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            targets, value = [stmt.target], stmt.value
        else:
            return
        if not isinstance(value, ast.Call) or len(value.args) != 2:
            return
        called = dotted_name(value.func)
        if called is None or called.split('.')[-1] != 'shadowed_namespace':
            return
        library = value.args[0]
        if not isinstance(library, ast.Name):
            return
        source = self._imports.get(library.id)
        namespace = self._lib_name(value.args[1])
        if source is None or namespace is None:
            return
        for target in targets:
            if isinstance(target, ast.Name):
                if target.id in self._imports or target.id in self._shadowed:
                    self._multi_imports.add(target.id)
                self._shadowed[target.id] = _Shadowed(source=source, namespace=namespace)
                if library.id in self._unchecked:
                    # Which members the library takes over is not known, so
                    # none of them is the builtin's for sure
                    self._unchecked[target.id] = self._unchecked[library.id]
                self._import_positions.setdefault(target.id, set()).add(
                    (_line(target), _col(target)))

    def _collect(self, body: list[ast.stmt], scope: str) -> None:
        """
        Record every definition and its annotated signature, before any walk.

        Every nested statement list is descended into, not just the plain ones:
        a ``def`` inside an ``if`` or a ``try`` is a definition like any other,
        and skipping those left such a helper with no signature at all, so
        every call to it read UNKNOWN.

        :param body: The statements to scan
        :param scope: Scope id the definitions live in, empty at module level
        """
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._collect_def(stmt, self._qualify(scope, stmt.name))
            elif isinstance(stmt, ast.ClassDef):
                self._collect_members(stmt, scope)
            else:
                for nested in _statement_lists(stmt):
                    self._collect(nested, scope)

    def _collect_def(self, stmt: ast.FunctionDef | ast.AsyncFunctionDef, key: str) -> None:
        """
        Record one definition and its annotated signature under its key.

        :param stmt: The definition
        :param key: Its scope-qualified id
        """
        self._defs.setdefault(key, []).append(stmt)
        params = [annotation_type(a.annotation, self._classes, self._enums)
                  for a in list(stmt.args.posonlyargs) + list(stmt.args.args)]
        declared = annotation_type(stmt.returns, self._classes, self._enums)
        annotated = declared != UNKNOWN
        if _is_overload(stmt):
            # One name, several implementations: each contributes its
            # own return, and the group's type is what they agree on
            self._overload_groups[key] = None
            returns = self._group_returns.setdefault(key, [])
            nid = node_id(stmt)
            if nid is not None:
                self._group_slot[nid] = len(returns)
            returns.append(declared)
            declared = overload_result(returns)
            annotated = annotated and self._annotated_returns.get(key, True)
        self.table.funcs[key] = FuncSig(
            name=stmt.name, params=params, ret=declared, line=_line(stmt))
        self._annotated_returns[key] = annotated
        # A parameter binds its name in the body's own scope, so it
        # shadows an outer definition of that name like an assignment
        own = self._rebound.setdefault(key, set())
        own.update(arg.arg for arg in _every_param(stmt))
        own.update(arg.arg for arg in (stmt.args.vararg, stmt.args.kwarg)
                   if arg is not None)
        own.update(self._scope_facts(stmt).bound)
        self._collect(stmt.body, key)

    def _collect_members(self, stmt: ast.ClassDef, scope: str) -> None:
        """
        Record the methods a class body declares.

        A method is an attribute of its class, never a name of the scope the
        class stands in, so it is keyed under the class -- ``Pair.m``, which is
        also how a call through the class spells it, and that call resolves
        through the ordinary search.

        Its receiver is the class: a plain method's first parameter is given
        the class as its annotation where it has none, which is what Pine's
        ``method m(Pair this)`` spells out, so every reader of the parameter
        types -- a call site, the declaration context, the published
        signature -- sees the same receiver type. The annotation is a string,
        which Python leaves unevaluated: the class is not bound yet while its
        body runs.

        :param stmt: The class statement
        :param scope: Scope id the class stands in
        """
        cid = self._classes.get(stmt.name)
        for member in stmt.body:
            if not isinstance(member, ast.FunctionDef):
                continue
            positional = list(member.args.posonlyargs) + list(member.args.args)
            plain = not member.decorator_list
            if plain and positional and positional[0].annotation is None:
                receiver = positional[0]
                receiver.annotation = ast.copy_location(ast.Constant(value=stmt.name), receiver)
            key = self._qualify(scope, f'{stmt.name}.{member.name}')
            self._collect_def(member, key)
            # A leading underscore is never a Pine method name -- a library
            # export's ``__call__`` shim among them -- and no call reaches one
            if plain and cid is not None and not member.name.startswith('_'):
                self._members.setdefault(cid, {})[member.name] = (key, scope)

    # --- statements ------------------------------------------------------

    def _body(self, body: list[ast.stmt]) -> None:
        for stmt in body:
            self._stmt(stmt)

    def _stmt(self, stmt: ast.stmt) -> None:
        match stmt:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                self._definition(stmt)
            case ast.Assign():
                ty = self._expr(stmt.value)
                target = stmt.targets[0] if len(stmt.targets) == 1 else None
                if isinstance(target, (ast.Tuple, ast.List)):
                    ty = self._leading(target, ty, stmt.value)
                if isinstance(target, ast.Name):
                    found = self._lookup(self._continued_key(self._key(target)))
                    if found is not None:
                        ty = self._declared_constructor(found.ty, stmt.value, ty)
                qual = self._qual(stmt.value)
                for target in stmt.targets:
                    self._store(target, ty, stmt.value, qual=qual)
                    if ty == PINE_LOOP and isinstance(target, ast.Name) \
                            and isinstance(stmt.value, ast.Call):
                        func = stmt.value.func
                        what = func.id if isinstance(func, ast.Name) else 'pine_loop'
                        self._frames[-1].loop_counters[self._key(target)] = \
                            self._loop_bound(stmt.value, what, stmt.value.args, None)
            case ast.AnnAssign():
                declared: str | None = annotation_type(stmt.annotation, self._classes, self._enums)
                value_ty = self._expr(stmt.value) if stmt.value is not None else None
                if declared is not None and value_ty is not None and stmt.value is not None:
                    value_ty = self._declared_constructor(declared, stmt.value, value_ty)
                unknown = None
                if bare_wrapper(stmt.annotation) or _is_export_proxy(stmt.value):
                    # ``x: Series = expr`` and ``var x = expr``: the wrapper says
                    # how the variable lives, the VALUE says what it holds. A
                    # bare declaration without a value binds nothing yet -- the
                    # assignment that follows is what gives the name its type.
                    # ``draw: _ProtocolDraw = Exported()`` is the proxy of a
                    # library export: its annotation is a signature shim, which
                    # is no type, and an overloaded export has one per signature
                    declared = value_ty
                elif declared != UNKNOWN and value_ty is not None \
                        and value_ty not in _NO_FIT_CHECK and not _fits(declared, value_ty):
                    # An explicit annotation is a DECLARATION, the way Pine's
                    # ``int x = ...`` is -- and Pine rejects a value that does
                    # not fit it. Trusting the annotation over the value would
                    # carry the lie into every pin downstream
                    spelled = ast.unparse(stmt.target)
                    self._node_diag(
                        TYPE_DECLARED_MISMATCH,
                        (spelled, render_ty(declared), render_ty(value_ty)),
                        stmt.target, 'type-mismatch', spelled,
                        fix=f"declare it {render_ty(value_ty)}, or assign {render_ty(declared)}")
                    unknown = self._unknown('type-mismatch', stmt.target, spelled)
                    declared = UNKNOWN
                if declared is not None:
                    self._store(stmt.target, declared,
                                stmt.value if stmt.value is not None else stmt,
                                _spells_series(stmt.annotation), unknown,
                                SERIES if stmt.value is None else self._qual(stmt.value),
                                _spells_persistent(stmt.annotation),
                                declared=not bare_wrapper(stmt.annotation) and unknown is None)
                elif isinstance(stmt.target, ast.Name) and _spells_series(stmt.annotation):
                    # ``x: Series`` with no value declares how the name lives
                    # before the assignment that gives it its type
                    self._frames[-1].declared_series.add(stmt.target.id)
            case ast.AugAssign():
                value_ty = self._expr(stmt.value)
                current = self._target_type(stmt.target)
                result = _binop_type(stmt.op, current, value_ty)
                if result == UNKNOWN and UNCHECKED in (current, value_ty):
                    result = UNCHECKED
                self._store(stmt.target, result, stmt,
                            qual=max(self._target_qual(stmt.target), self._qual(stmt.value)))
            case ast.Return():
                qual = CONST
                if stmt.value is not None:
                    self._expr(stmt.value)
                    qual = self._qual(stmt.value)
                nid = node_id(stmt)
                if nid is not None:
                    # Which ``return`` runs is decided by the conditions around
                    # it: one under a series test makes the result series, even
                    # when every return hands back a constant
                    self._q[nid] = max(qual, max(self._conds, default=CONST))
            case ast.If():
                self._expr(stmt.test)
                self._conds.append(self._qual(stmt.test))
                try:
                    self._body(stmt.body)
                    self._body(stmt.orelse)
                finally:
                    self._conds.pop()
            case ast.While():
                self._loop(stmt, lambda: self._while_pass(stmt))
            case ast.For() | ast.AsyncFor():
                iter_ty = self._expr(stmt.iter)
                if iter_ty in SCALARS:
                    self._node_diag(
                        TYPE_NOT_ITERABLE, (ast.unparse(stmt.iter)[:40], render_ty(iter_ty)),
                        stmt.iter, 'not-iterable',
                        render_ty(iter_ty), fix='loop over range(...) or an array')
                    iter_ty = UNKNOWN
                self._store_iteration(stmt, iter_ty)
                self._conds.append(self._qual(stmt.iter))
                loop_body = stmt.body
                try:
                    self._loop(stmt, lambda: self._body(loop_body))
                finally:
                    self._conds.pop()
                self._body(stmt.orelse)
            case ast.Expr():
                self._expr(stmt.value)
            case ast.With() | ast.AsyncWith():
                for item in stmt.items:
                    self._expr(item.context_expr)
                self._body(stmt.body)
            case ast.Try():
                self._body(stmt.body)
                for handler in stmt.handlers:
                    self._body(handler.body)
                self._body(stmt.orelse)
                self._body(stmt.finalbody)
            case ast.Match():
                self._expr(stmt.subject)
                for branch in stmt.cases:
                    condition = self._qual(stmt.subject)
                    if branch.guard is not None:
                        self._expr(branch.guard)
                        condition = max(condition, self._qual(branch.guard))
                    self._conds.append(condition)
                    try:
                        self._body(branch.body)
                    finally:
                        self._conds.pop()
            case ast.ClassDef():
                self._class_body(stmt)
            case _:
                # Import, Pass, Break, Continue, Global, Nonlocal, Delete:
                # nothing to type
                for child in ast_walk.iter_child_nodes(stmt):
                    if isinstance(child, ast.expr):
                        self._expr(child)

    def _while_pass(self, stmt: ast.While) -> None:
        """One pass of a ``while``: the test, then the body under it."""
        self._expr(stmt.test)
        self._conds.append(self._qual(stmt.test))
        try:
            self._body(stmt.body)
        finally:
            self._conds.pop()

    def _class_body(self, stmt: ast.ClassDef) -> None:
        """
        Type a class body without letting its fields bind names outside it.

        ``price: float = 0.0`` in a class declares a FIELD, and a field is
        reached through an instance -- it is not a variable of the scope the
        class stands in. Walking the body in the enclosing frame bound it as
        one, so a script that also has a ``price`` of its own met the field's
        type in it: a widening at best, and for two different shapes a
        conflict the program does not have.

        The frame keeps the enclosing scope's id, so what the body's
        expressions record -- a call site, a pin -- still belongs where it is
        written.

        :param stmt: The class statement
        """
        for value in self._factory.of(stmt):
            self._factory_fields.add(id(value))
        self._frames.append(_Frame(self._frames[-1].scope))
        try:
            for member in stmt.body:
                if isinstance(member, ast.FunctionDef):
                    # A method is keyed under its class (see ``_collect_members``)
                    self._definition(member, self._qualify(self._scope,
                                                           f'{stmt.name}.{member.name}'))
                else:
                    self._stmt(member)
        finally:
            self._frames.pop()

    def _loop(self, stmt: ast.stmt, walk) -> None:
        """
        Run a loop body until its bindings stop moving.

        A loop-carried variable is the one place a single forward pass is not
        enough: ``total = 0`` then ``total := total + close`` inside the body
        reads as int on the first pass and only becomes float on the second.
        The lattice is two high, so three passes are provably enough -- the
        third exists to confirm the second changed nothing.

        The loop STATEMENT is kept, not just a depth count: its span is what
        tells ``_reaches_def`` which rebindings the back edge puts ahead of a
        call written inside it.

        :param stmt: The loop statement being walked
        :param walk: Runs one pass over it
        """
        self._loop_stack.append(stmt)
        try:
            for _ in range(_MAX_LOOP_PASSES):
                before = self._snapshot()
                walk()
                if self._snapshot() == before:
                    return
        finally:
            self._loop_stack.pop()

    def _snapshot(self) -> list[dict[str, tuple[str, int]]]:
        """The bindings every live scope holds right now, type and qualifier."""
        return [{name: (b.ty, b.qual) for name, b in frame.names.items()}
                for frame in self._frames]

    # --- definitions and contexts ----------------------------------------

    def _definition(self, node: ast.FunctionDef | ast.AsyncFunctionDef,
                    key: str | None = None) -> None:
        """
        Type a definition's defaults, and decide when its body is walked.

        The defaults belong to the ENCLOSING scope and are typed right here.
        The body is another matter: walking it now, with its unannotated
        parameters bound to UNKNOWN, would put an UNKNOWN into the join of
        every node a caller is about to type properly. So an ordinary function
        waits -- if nothing ever calls it, the pending flush walks it at the
        end of this scope, which is the only case where UNKNOWN is the truth.

        :param node: The definition
        :param key: Its id, when it is not its name in this scope (a method)
        """
        self._type_defaults(node)

        if key is None:
            key = self._qualify(self._scope, node.name)
        nid = node_id(node)
        if nid is not None and key in self._overload_groups and self._generic_impl(key, node):
            # An implementation with a parameter that has no annotation is
            # typed like a plain definition: per call, by the call that reaches
            # it alone, and in its declaration context only where nothing does
            self._generic_impls.add(nid)
            self._pending[-1].append((key, node))
            return
        if key in self._overload_groups or is_script_entry(node):
            # An implementation of an overload group is already per-signature
            # -- the pin selects among them, so a call site has nothing to
            # instantiate. An entry point has exactly one context: the runner
            # calls it with no arguments, so its defaults ARE its parameters.
            self._declaration_context(key, node)
            return
        self._pending[-1].append((key, node))

    def _generic_impl(self, key: str, node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        """
        Whether an overload implementation is instantiated per call.

        Pine lets the implementations of a group leave parameters without a
        type where they differ in arity, and such an implementation is typed
        per call like any function without one. The runtime checks such a
        parameter against ``Any``, which takes every value, so the arguments
        that select it are the ones its body runs with.

        Only an implementation nested in a function, under its own name in
        that scope, qualifies: an exported one publishes the shape its own
        definition describes, and a module-level one may be imported. One
        with ``*args`` or ``**kwargs`` binds a call this analysis does not
        describe.

        :param key: Scope-qualified id of the group
        :param node: The implementation
        :return: True when a call that reaches it alone instantiates it
        """
        if self._scope == '' or _is_exported(node):
            return False
        if key != self._qualify(self._scope, node.name):
            return False
        if node.args.vararg is not None or node.args.kwarg is not None:
            return False
        return any(arg.annotation is None for arg in _every_param(node))

    def _flush_pending(self) -> None:
        """
        Walk the definitions of this scope that no call site ever typed.

        Order decides whether that set is right. A helper whose only caller is
        another definition waiting here must not be walked first: the walk
        would bind its parameters to UNKNOWN, and that answer then JOINS into
        every type its real call sites are about to establish. So a definition
        goes last if anything still waiting calls it -- callers first, and by
        the time a called helper comes up it already has its contexts and is
        skipped. A cycle has no such order and takes the first one left.

        A definition that has no instance at all is not walked: see
        ``_uninstantiated_def``. A generic overload implementation no call
        selected is walked in its declaration context, which types the code it
        emits the way the definition itself describes it, and the report passes
        its body by: it has no instance either.
        """
        remaining = [(key, node, self._called_names(node)) for key, node in self._pending[-1]]
        self._pending[-1].clear()
        # How many OTHER definitions still waiting call each one, kept current
        # as they leave instead of recounted for every pick
        callers = [sum(1 for other, (_, _, names) in enumerate(remaining)
                       if other != index and node.name in names)
                   for index, (_, node, _) in enumerate(remaining)]
        while remaining:
            picked = next((index for index, count in enumerate(callers) if not count), 0)
            key, node, names = remaining.pop(picked)
            callers.pop(picked)
            for index, (_, waiting, _) in enumerate(remaining):
                if waiting.name in names:
                    callers[index] -= 1
            nid = node_id(node)
            if nid is None or nid not in self._walked:
                if nid is not None and nid in self._generic_impls:
                    self._uninstantiated.add(id(node))
                    self._declaration_context(key, node)
                elif self._uninstantiated_def(key, node):
                    self._uninstantiated.add(id(node))
                else:
                    self._declaration_context(key, node)

    def _uninstantiated_def(self, key: str,
                            node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        """
        Whether a definition nothing called has no instance to type.

        Pine instantiates a function per call, so one that is never called is
        never typed and its body cannot be wrong about a type. A parameter
        without a declared type has none there: walking the body would report
        every read of it, and would join UNKNOWN into each helper the body
        calls. Such a definition is left untyped, and the report passes it by.

        Only a plain definition nested in a function qualifies. A module-level
        one may be imported and a decorated one (``@export``, ``@method``) is
        published, so both keep the context their own definition describes;
        so does a method, which is reached through its class.

        :param key: Scope-qualified id of the definition
        :param node: The definition, which no call site typed
        :return: True when its body is not to be walked
        """
        if self._scope == '' or node.decorator_list:
            return False
        if key != self._qualify(self._scope, node.name):
            return False
        return UNKNOWN in self._declared_params(node)

    def _declared_params(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, ...]:
        """
        The parameter types a definition states on its own, with no caller.

        An annotation states one outright. A script entry's default states one
        too, because the runner passes no arguments -- see ``_param_defaults``.
        Anything else is UNKNOWN, which is the honest answer for a function
        nothing calls.

        :param node: The definition to read
        :return: One type per parameter, positional first then keyword-only
        """
        defaults = _param_defaults(node) if is_script_entry(node) else {}
        out: list[str] = []
        for arg in _every_param(node):
            ty = annotation_type(arg.annotation, self._classes, self._enums)
            if ty == UNKNOWN:
                default = defaults.get(arg.arg)
                ty = UNKNOWN if default is None else self._ty_of(default)
            out.append(ty)
        return tuple(out)

    def _declared_quals(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, ...]:
        """
        The parameter qualifiers a definition states on its own, with no caller.

        A script entry's parameter IS its default on every bar, an input; a
        function nothing calls (a library export among them) may be passed
        anything, which is series, except where its qualifier marker says
        what it takes (``annotation_qualifier``).

        :param node: The definition to read
        :return: One qualifier per parameter, positional first then keyword-only
        """
        defaults = _param_defaults(node) if is_script_entry(node) else {}
        out: list[int] = []
        for arg in _every_param(node):
            default = defaults.get(arg.arg)
            if default is not None:
                out.append(self._qual(default))
                continue
            marked = annotation_qualifier(arg.annotation)
            out.append(SERIES if marked is None else int(marked))
        return tuple(out)

    def _type_defaults(self, node: ast.FunctionDef | ast.AsyncFunctionDef,
                       frames: list[_Frame] | None = None) -> None:
        """
        Type a definition's defaults, which belong to the ENCLOSING scope.

        :param node: The definition
        :param frames: The enclosing scopes to type them under, where the walk
                       is not standing in them (``_ensure_group``)
        """
        outer = self._frames
        if frames is not None:
            self._frames = frames
        try:
            for default in node.args.defaults:
                self._expr(default)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    self._expr(kw_default)
        finally:
            self._frames = outer

    def _declaration_context(self, key: str,
                             node: ast.FunctionDef | ast.AsyncFunctionDef) -> ContextResult | None:
        """Analyse a body in the only context its own definition describes."""
        return self._analyse(key, node, self._declared_params(node),
                             quals=self._declared_quals(node))

    def _analyse(self, key: str, node: ast.FunctionDef | ast.AsyncFunctionDef,
                 params: tuple[str, ...], parents: list[_Frame] | None = None,
                 site: ast.Call | None = None,
                 quals: tuple[int, ...] | None = None) -> ContextResult | None:
        """
        Walk one function body under one parameter-type tuple.

        The result is memoized on (function id, parameter tuple, CALLING
        context, DEFINITION, enclosing types). Everything past the parameters
        is there because a body reads more than its own arguments:

        * The calling context: the enclosing scopes hold different types in
          different contexts of the enclosing function -- ``main -> helper ->
          inner`` is the shape where dropping it would let one ``inner`` answer
          stand for two different ``helper`` instantiations.
        * The definition: an overload group spells SEVERAL implementations
          under one id, and they are analysed under the parameter types they
          declare -- two of them whose annotations collapse onto the same Pine
          characters (``list[int]`` and ``list[float]`` are both objects) would
          otherwise share one context and only the first body would be walked.
        * The types of the enclosing bindings the body READS: the calling
          context's id does not move while the loop fixpoint widens a
          loop-carried variable, so a callee closing over one would be analysed
          once, under the type of the first pass, and would keep the pin that
          pass justified. Their qualifiers too, for the same reason.
        * The parameter qualifiers: TradingView specializes a function per call
          on them as well, so a const and a series argument are two instances.

        :param key: Scope-qualified id of the function
        :param node: Its definition
        :param params: Type of each parameter, positional first then kw-only
        :param parents: The callee's lexical parent frames; the live ones when
                        the definition is being analysed where it stands
        :param site: The call node this analysis was started from, when one was
        :param quals: Qualifier of each parameter; the definition's own when None
        :return: The context, or None when it is re-entrant or over budget
        """
        # A module-level function's only enclosing scope is the module, and the
        # module has exactly one context -- so who calls it adds nothing to its
        # environment, and every caller shares one analysis. Only a NESTED
        # function reads a scope that differs per context, and that is the case
        # the calling context is in the key for.
        outer = self._frames
        env = list(outer if parents is None else parents)
        nid = node_id(node)
        origin = self._context if '·' in key else 0
        if quals is None:
            quals = self._declared_quals(node)
        memo: ContextKey = (key, params, origin, nid, self._free_env(node, env), quals)
        found = self.table.contexts.get(memo)
        if found is not None:
            return found
        guard = (key, params, nid)
        if guard in self._in_progress or len(self.table.contexts) >= _MAX_CONTEXTS:
            return None

        # The qualifiers stay out of the anchor: the same site re-analysed under
        # raised qualifiers is the stale answer being replaced, like a widened type
        cid = self._supersede((key, params, origin, nid, node_id(site)), memo)
        result = ContextResult(cid=cid, key=key, params=params, quals=quals)
        self.table.contexts[memo] = result
        self._in_progress.add(guard)
        facts = self._scope_facts(node)
        self._frames = env + [_Frame(key, declared_global=facts.declared_global,
                                     declared_nonlocal=facts.declared_nonlocal,
                                     local_names=facts.bound - facts.declared_global
                                     - facts.declared_nonlocal,
                                     segment_parents=self._segments(node))]
        self._contexts.append(cid)
        self._pin_sink.append(result.pins)
        self._pending.append([])
        conditions, self._conds = self._conds, []
        try:
            self._bind_params(node, params, quals)
            self._function_body(node.body)
            declared = annotation_type(node.returns, self._classes, self._enums)
            if declared != UNKNOWN:
                # A caller reads the call as the declared type and converts nothing,
                # so a typeless na returned here goes out as that type's na
                kind = _na_widen(declared)
                for stmt in self._returns(node):
                    if stmt.value is not None and self._ty_of(stmt.value) == TYPELESS:
                        self._record_widen(stmt.value, kind)
            result.ret = declared if declared != UNKNOWN else self._return_type(node)
            result.ret_qual = self._return_qual(node)
            self._flush_pending()
            bound = self._frames[-1].names
        finally:
            self._conds = conditions
            self._pending.pop()
            self._pin_sink.pop()
            self._contexts.pop()
            self._frames = outer
            self._in_progress.discard(guard)

        instance = site is not None and nid is not None and nid in self._generic_impls
        if nid is not None:
            self._walked.add(nid)
            if nid in self._generic_impls and not instance:
                self._generic_declared.add(nid)
        for target in _series_locals(node):
            target_nid = node_id(target)
            if target_nid is not None:
                binding = bound.get(target.id)
                self._local_kinds.setdefault(target_nid, {})[cid] = _history_kind_of(
                    UNKNOWN if binding is None else binding.ty)
        self._merge_bindings(key, bound)
        self._record_signature(key, node, result, instance)
        return result

    def _function_body(self, body: list[ast.stmt]) -> None:
        """
        Walk a function body until no read saw a qualifier below its final one.

        Pine's qualifier belongs to the VARIABLE: a reassignment under a series
        condition makes every read of it series, the ones above it included --
        the script runs again from the top on the next bar. A single forward walk
        gives such a read the qualifier the variable had so far, so the body is
        walked again while some read was stale. Most bodies need one pass.

        A walk carries a raise back across ONE assignment above it, so a chain
        ``a = b; b = c; ...`` needs one walk per link -- no fixed budget covers
        every body. The walks still end: a stale read saw less than the
        variable ended the walk with, and every read sees at least what the
        variable started it with, so a walk that leaves a stale read has raised
        a qualifier, and a binding rises at most twice. A walk that raised
        nothing is the fixpoint by that same argument.

        :param body: The statements of the function
        """
        names = self._frames[-1].names
        while True:
            before = {name: binding.qual for name, binding in names.items()}
            for binding in names.values():
                binding.min_read = NOT_READ
            self._body(body)
            if all(binding.min_read >= binding.qual for binding in names.values()):
                return
            if all(before.get(name) == binding.qual for name, binding in names.items()):
                return

    def _supersede(self, anchor: tuple, memo: ContextKey) -> int:
        """
        The context id a fresh analysis of ONE call site takes over.

        A memo entry that differs from this one only in the types of the
        enclosing bindings is not a second instantiation, it is the same one
        answered before those types settled -- the loop fixpoint re-walking a
        body after a loop-carried variable widened. Its verdict has to
        DISAPPEAR, not stand alongside the new one: the two together would look
        like a body reached in two contexts, the call sites inside it would be
        marked instance-varying over a difference no instance ever sees, and
        the stale pin would be the one a per-instance channel handed out.

        Which is why the anchor carries the ORIGINATING CALL NODE. Only the
        same site re-analysed says "the answer I gave has gone stale"; a
        different site under a different environment is a second instantiation
        and must keep its own context, or one nested closure called once
        before and once after its captured variable widens would collapse into
        whichever call the walk reached last.

        Taking the stale context's id over is what erases it. Every pin the
        stale walk justified is filed under that id, and the new walk visits
        the same sites in the same body, so ``_record_pin``'s same-context
        overwrite replaces each of them -- the node ends up carrying what the
        last walk stands behind, exactly as it does for a call site the
        fixpoint re-walks directly.

        :param anchor: The memo key with the call site in place of the
                       enclosing types
        :param memo: The full memo key of the analysis about to run
        :return: The context id to run under
        """
        previous = self._anchors.get(anchor)
        self._anchors[anchor] = memo
        if previous is None:
            cid = self._next_context
            self._next_context += 1
            return cid
        return self.table.contexts.pop(previous).cid

    def _free_env(self, node: ast.FunctionDef | ast.AsyncFunctionDef,
                  frames: list[_Frame]) -> tuple[tuple[str, str, int], ...]:
        """
        The types and qualifiers the enclosing scopes hold for the names a body reads.

        :param node: The definition about to be analysed
        :param frames: The lexical parent frames its body will see
        :return: (name, type, qualifier) for every free name that resolves, sorted
        """
        out: list[tuple[str, str, int]] = []
        lexical, module_level = self._free_names(node)
        for name in lexical:
            for frame in reversed(frames):
                found = frame.names.get(name)
                if found is not None:
                    out.append((name, found.ty, found.qual))
                    break
        # A ``global`` name resolves to the MODULE's binding however many
        # scopes with a same-named local stand between, so the search that
        # walks outward would answer with the wrong one
        module = frames[0] if frames else None
        for name in module_level:
            found = None if module is None else module.names.get(name)
            if found is not None:
                out.append((name, found.ty, found.qual))
        out.sort()
        return tuple(out)

    def _free_names(self, node: ast.FunctionDef | ast.AsyncFunctionDef
                    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """
        The enclosing-scope names one definition's body reads, computed once.

        Nested definitions count as part of the body: they read the same
        enclosing scopes, and a call to the outer definition is what makes them
        run at all. What they do NOT do is BIND for it, which is why the answer
        is computed one lexical scope at a time (``_scope_free``) rather than
        over one flattened walk.

        :param node: The definition to scan
        :return: (names resolved lexically, ``global`` names), each sorted
        """
        nid = node_id(node)
        cached = None if nid is None else self._free.get(nid)
        if cached is not None:
            return cached
        # The definition's own name is bound where the definition stands, so a
        # body that calls itself is reading its own scope, not the one above
        lexical, module_level = _scope_free(node, self._scope_free_memo, self._scope_facts)
        free = (tuple(sorted(lexical - {node.name})),
                tuple(sorted(module_level - {node.name})))
        if nid is not None:
            self._free[nid] = free
        return free

    def _segments(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, str]:
        """
        Split one definition's locals into segments, once.

        :param node: The definition about to be analysed
        :return: Segment key -> the key of the segment it may continue
        """
        cached = self._segments_memo.get(id(node))
        if cached is not None and cached[0] is node:
            return cached[1]
        keys, parents = _Segments(
            node, lambda scope: _scope_free(scope, self._scope_free_memo, self._scope_facts)[0]
        ).result()
        self._segment_keys.update(keys)
        self._segments_memo[id(node)] = (node, parents)
        return parents

    def _key(self, node: ast.Name) -> str:
        """The key a name node's binding is kept under."""
        return self._segment_keys.get(id(node), node.id)

    def _scope_facts(self, node: _Scope) -> _ScopeFacts:
        """
        What one scope's own statements bind, declare and read, computed once.

        :param node: The definition, class or lambda
        :return: Its facts
        """
        cached = self._facts_memo.get(id(node))
        if cached is not None and cached[0] is node:
            return cached[1]
        facts = _scope_facts(node)
        self._facts_memo[id(node)] = (node, facts)
        return facts

    def _called_names(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
        """
        Every bare name a definition calls, nested definitions included, computed once.

        A nested definition is pending once per context of the body it stands
        in, and what it calls does not depend on the context.

        :param node: The definition
        :return: The bare callee names it mentions; never mutated by a reader
        """
        cached = self._called_memo.get(id(node))
        if cached is not None and cached[0] is node:
            return cached[1]
        names = _called_names(node)
        self._called_memo[id(node)] = (node, names)
        return names

    def _returns(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Return]:
        """
        A definition's own ``return`` statements, nested scopes left out, computed once.

        :param node: The definition
        :return: Its returns, in the order the return type joins them
        """
        cached = self._returns_memo.get(id(node))
        if cached is not None and cached[0] is node:
            return cached[1]
        # Statements only: no expression holds one. Popped back to front, which
        # is the order the joined return type reports a disagreement in
        returns: list[ast.Return] = []
        stack = list(ast_walk.iter_child_statements(node))
        while stack:
            current = stack.pop()
            if isinstance(current, ast.Return):
                returns.append(current)
            elif not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stack.extend(ast_walk.iter_child_statements(current))
        self._returns_memo[id(node)] = (node, returns)
        return returns

    def _bind_params(self, node: ast.FunctionDef | ast.AsyncFunctionDef,
                     params: tuple[str, ...], quals: tuple[int, ...]) -> None:
        """Bind a context's parameters in the freshly pushed frame."""
        bindings = self._bindings()
        for index, (arg, ty) in enumerate(zip(_every_param(node), params)):
            unknown = None
            if ty == UNKNOWN:
                unknown = self._unknown('unannotated-param', arg, arg.arg)
            bindings[arg.arg] = Binding(name=arg.arg, ty=ty, line=_line(arg), unknown=unknown,
                                        series=_spells_series(arg.annotation),
                                        qual=quals[index] if index < len(quals) else SERIES,
                                        decl=node_id(arg))

    def _merge_bindings(self, scope: str, names: dict[str, Binding]) -> None:
        """
        Fold a finished context's bindings into the scope's public view.

        ``table.bindings`` is one entry per SCOPE, so what it can report about
        a name analysed twice is the join of the two answers -- the same thing
        the node stamps carry, and for the same reason. The contexts themselves
        stay apart in ``table.contexts``.
        """
        target = self.table.bindings.setdefault(scope, {})
        for name, binding in names.items():
            existing = target.get(name)
            if existing is None:
                target[name] = Binding(name=name, ty=binding.ty, line=binding.line,
                                       unknown=binding.unknown, series=binding.series,
                                       qual=binding.qual, persistent=binding.persistent)
                continue
            existing.series = existing.series or binding.series
            existing.qual = max(existing.qual, binding.qual)
            joined = join(existing.ty, binding.ty)
            existing.ty = joined
            if joined == UNKNOWN and existing.unknown is None:
                existing.unknown = binding.unknown

    def _record_signature(self, key: str, node: ast.FunctionDef | ast.AsyncFunctionDef,
                          result: ContextResult, instance: bool = False) -> None:
        """
        Fold a context's parameter and return types into the signature.

        :param key: Scope-qualified id of the function
        :param node: Its definition
        :param result: The context just walked
        :param instance: Whether the context is one call's instance of a
                         generic overload implementation. Its return is that
                         call's alone, so it does not stand for the
                         implementation in the group's returns.
        """
        signature = self.table.funcs.get(key)
        if signature is None:
            return
        positional = len(node.args.posonlyargs) + len(node.args.args)
        observed = list(result.params[:positional])
        if key in self._signed and len(signature.params) == len(observed):
            signature.params = [join(a, b) for a, b in zip(signature.params, observed)]
        else:
            signature.params = observed

        if key in self._overload_groups:
            # One implementation of a group just finished: fill in its own
            # return if it declared none, then re-derive what they agree on
            returns = self._group_returns.get(key, [])
            slot = self._group_slot.get(node_id(node) or -1)
            if slot is not None and slot < len(returns) and returns[slot] == UNKNOWN \
                    and not instance:
                returns[slot] = result.ret
            signature.ret = overload_result(returns)
        elif self._annotated_returns.get(key):
            signature.ret = result.ret
        elif key in self._signed:
            signature.ret = join(signature.ret, result.ret)
        else:
            signature.ret = result.ret
        self._signed.add(key)

    def _return_type(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        """
        Join every ``return`` in a function body, ignoring nested functions.

        The join is the reporting one: two returns of different SHAPE -- a
        tuple against a scalar, or two tuples of different length -- are a
        Pine error rather than something to widen, and the message points at
        the return that disagreed.
        """
        result: str | None = None
        for stmt in self._returns(node):
            ty = VOID if stmt.value is None else self._ty_of(stmt.value)
            result = ty if result is None else \
                self._joined(result, ty, stmt, 'the function')
        return VOID if result is None else result

    def _store(self, target: ast.expr, ty: str, source: ast.AST, series: bool = False,
               unknown: Unknown | None = None, qual: int = SERIES,
               persistent: bool = False, declared: bool = False) -> None:
        """
        Bind an assignment target, recursing into tuple/list targets.

        :param target: The target expression
        :param ty: The type stored
        :param source: The node the binding is attributed to
        :param series: Whether the declaration spells a series
        :param unknown: The provenance to record for an UNKNOWN store, when
                        the caller has a more precise one than "the value"
        :param qual: The qualifier stored
        :param persistent: Whether the declaration spells a ``Persistent``
        :param declared: Whether an explicit type annotation declares the name
        """
        if isinstance(target, ast.Name):
            if ty in (UNKNOWN, UNCHECKED) and not declared:
                # ``float x = 0.0`` then ``x := f()`` with f's type unknown here:
                # a declared type holds through every reassignment, so the name
                # keeps it. An unknown would spread into every array the name is
                # pushed into and suppress the module's overload pins.
                # A reassignment inside a function opens a new segment: look the
                # declaration up under the segment it continues
                key = self._continued_key(self._key(target))
                home = self._declared_home(key)
                found = (home if home is not None else self._bindings()).get(key)
                if found is not None and found.declared and found.ty != UNKNOWN:
                    ty = found.ty
            self._stamp(target, ty)
            if ty == UNKNOWN and unknown is None:
                unknown = self._unknown('unknown-value', source)
            key = self._key(target)
            self._bind(key, ty, source, unknown, series, qual, persistent)
            if declared and ty != UNKNOWN:
                key = self._canonical(key)   # the binding _bind continued, if any
                home = self._declared_home(key)
                found = (home if home is not None else self._bindings()).get(key)
                if found is not None:
                    found.declared = True
        elif isinstance(target, (ast.Tuple, ast.List)):
            self._stamp(target, ty if is_tuple(ty) else OBJECT)
            self._distribute(target, ty, source, qual)
        elif isinstance(target, ast.Attribute):
            self._field_store(self._expr(target.value), target, ty,
                              source if isinstance(source, ast.expr) else None)
            self._stamp(target, ty)
        elif isinstance(target, ast.Subscript):
            self._expr(target.value)
            self._stamp(target, ty)

    def _field_store(self, base: str, node: ast.Attribute, ty: str,
                     value: ast.AST | None = None) -> None:
        """
        Check a ``obj.field = value`` against the receiver's class.

        A store is the read's mirror: the class has to declare the field, and
        what is stored has to fit what the field holds. A scalar has no
        fields at all, and a bare object cannot be checked, which is a
        complaint about the receiver's typing.

        :param base: The receiver's type
        :param node: The attribute target
        :param ty: The type being stored
        :param value: The stored value, when the store has one
        """
        cid = class_of(base)
        if cid is not None:
            sig = self._class_sig(cid, node)
            if sig is None:
                return
            found = sig.fields.get(node.attr)
            if found is not None and value is not None:
                ty = self._declared_constructor(found, value, ty)
            if found is None:
                self._node_diag(
                    TYPE_NO_FIELD, (sig.name, node.attr), node,
                    'unknown-field', f'{sig.name}.{node.attr}',
                    fix=f"declare '{node.attr}' on '{sig.name}', or assign a field it has")
            elif ty not in _NO_FIT_CHECK and not _fits(found, ty):
                self._node_diag(
                    TYPE_FIELD_ASSIGN_MISMATCH,
                    (f'{sig.name}.{node.attr}', render_ty(found), render_ty(ty)),
                    node, 'type-mismatch', f'{sig.name}.{node.attr}',
                    fix=f'assign {render_ty(found)}')
            return
        if base in SCALARS:
            self._node_diag(
                TYPE_NO_FIELD_TO_ASSIGN, (render_ty(base), node.attr), node,
                'unknown-field', node.attr, fix='assign a field of a @udt object')
        elif base == OBJECT and not self._is_reference(node.value):
            self._node_diag(
                TYPE_UNKNOWN_CLASS_STORE,
                (dotted_name(node.value) or ast.unparse(node.value), node.attr), node,
                'unknown-class', node.attr, fix='annotate the value with the type it holds')

    def _distribute(self, target: ast.Tuple | ast.List, ty: str, source: ast.AST,
                    qual: int = SERIES) -> None:
        """
        Bind the names of an unpack, one element type each.

        ``[a, b] = f()`` is where a tuple pays off: each name gets the type of
        ITS position, which is what puts an int-typed half of a pair back into
        the typed world. A value that is not a tuple says nothing about any of
        them, and one of the WRONG arity is a Pine error, not an approximation
        to make -- Pine matches the arity of an unpack against the type, so
        both names are unknown and the mismatch is reported where it stands.

        :param target: The tuple or list target
        :param ty: Type of the value being unpacked
        :param source: The node the binding is attributed to
        :param qual: Qualifier of the value being unpacked
        """
        names = [element.value if isinstance(element, ast.Starred) else element
                 for element in target.elts]
        if any(isinstance(element, ast.Starred) for element in target.elts):
            self._diag(
                TYPE_STARRED_TARGET, (), target,
                self._unknown('shape-mismatch', target, render_ty(ty)),
                fix='unpack exactly as many names as the tuple has elements')
            for name in names:
                self._store(name, UNKNOWN, source, qual=qual)
            return
        elements = elements_of(ty)
        if elements and len(elements) != len(names):
            self._diag(
                TYPE_UNPACK_COUNT, (render_ty(ty), str(len(elements)), str(len(names))), target,
                self._unknown('shape-mismatch', target,
                              f'{len(elements)} vs {len(names)}'),
                fix=f'unpack {len(elements)} names, as many as the tuple has')
            elements = ()
        # A value of a missing library unpacks into as many unchecked ones
        rest = UNCHECKED if ty == UNCHECKED else UNKNOWN
        for index, name in enumerate(names):
            self._store(name, elements[index] if elements else rest, source, qual=qual)

    def _leading(self, target: ast.Tuple | ast.List, ty: str, value: ast.expr) -> str:
        """
        The type an unpack of a security read binds from.

        A tuple read unpacked into fewer names than the tuple gives takes its
        leading values, as on TradingView, also through a function whose every
        ``return`` gives the read. Any other arity mismatch stays one.

        :param target: The tuple or list target
        :param ty: Type of the value being unpacked
        :param value: The value being unpacked
        :return: The leading elements' tuple where the read gives more, else ``ty``
        """
        names = len(target.elts)
        elements = elements_of(ty)
        if (len(elements) <= names
                or any(isinstance(element, ast.Starred) for element in target.elts)
                or not is_requested(value, self._requested)):
            return ty
        return tuple_of(elements[:names])

    def _target_qual(self, target: ast.expr) -> int:
        """Current qualifier of an augmented-assignment target."""
        if isinstance(target, ast.Name):
            found = self._lookup(self._key(target))
            return found.qual if found is not None else SERIES
        return SERIES

    def _target_type(self, target: ast.expr) -> str:
        """Current type of an augmented-assignment target."""
        if isinstance(target, ast.Name):
            found = self._lookup(self._key(target))
            return found.ty if found is not None else UNKNOWN
        if isinstance(target, ast.Attribute):
            # ``point.price += x`` reads the field before it writes it
            return self._e_attribute(target)
        return UNKNOWN

    def _element_type(self, iter_node: ast.expr, iter_ty: str) -> str:
        """
        Type of a ``for`` loop variable.

        MEASURED: TradingView does NOT truncate a Pine ``for``. With
        ``R = input.int(14)``, ``for i = R / 8 to R / 4`` iterates i = 1.75 and
        2.75, so the counter is an int-TYPED variable carrying a fractional
        value -- exactly the law this whole pass exists for.

        MEASURED (v5 and v6): the counter has the type of the ``from``
        expression alone. ``for i = 1 to x`` over a float ``x`` leaves ``i``
        an int (``array.get(a, i)`` compiles), ``for i = 0.5 to x`` makes it a
        float (the same read is rejected), and a float step beside an int
        ``from`` does not compile at all. A native ``range`` of one argument
        starts at 0, an int.

        Iterating a CONTAINER is the other half: ``for x in arr`` gives ``x``
        the array's element type, which is the shape's whole point. A matrix
        iterates its ROWS (``Matrix.__iter__``), so ``for row in m`` gives an
        array of the matrix's element type.
        """
        if isinstance(iter_node, ast.Call):
            callee = dotted_name(iter_node.func)
            if callee in ('range', 'pine_range', 'lib.pine_range'):
                bounds = [self._ty_of(a) for a in iter_node.args]
                if bounds and all(b in NUMERIC for b in bounds):
                    return INT if len(bounds) == 1 or bounds[0] == INT else FLOAT
                return UNCHECKED if UNCHECKED in bounds else UNKNOWN
        if iter_ty == UNCHECKED:
            return UNCHECKED
        if is_matrix(iter_ty):
            return array_of(element_of(iter_ty))
        return element_of(iter_ty)

    def _store_iteration(self, stmt: ast.For | ast.AsyncFor, iter_ty: str) -> None:
        """
        Bind what one pass of a ``for`` puts under its target.

        ``for [i, x] in arr`` compiles to ``for i, x in enumerate(arr)``, whose
        two halves are typed apart: the index is an int and the value is the
        array's element. Storing the pair as one opaque tuple lost both. Over a
        map the same loop compiles to ``for key, value in m.items()``, and the
        halves are the map's key and value.

        :param stmt: The loop statement
        :param iter_ty: Type of the expression being iterated
        """
        target = stmt.target
        indexed = _enumerated(stmt.iter)
        if isinstance(target, (ast.Tuple, ast.List)) and indexed is not None \
                and len(target.elts) == 2:
            element = self._element_type(indexed, self._ty_of(indexed))
            self._stamp(target, OBJECT)
            self._store(target.elts[0], INT, stmt, qual=self._qual(stmt.iter))
            self._store(target.elts[1], element, stmt, qual=self._qual(stmt.iter))
            return
        pairs = _map_items(stmt.iter)
        if isinstance(target, (ast.Tuple, ast.List)) and pairs is not None \
                and len(target.elts) == 2 and is_map(self._ty_of(pairs)):
            mapped = self._ty_of(pairs)
            self._stamp(target, OBJECT)
            self._store(target.elts[0], key_of(mapped), stmt, qual=self._qual(stmt.iter))
            self._store(target.elts[1], value_of(mapped), stmt, qual=self._qual(stmt.iter))
            return
        self._store(target, self._element_type(stmt.iter, iter_ty), stmt,
                    qual=self._qual(stmt.iter))

    # --- expressions -----------------------------------------------------

    def _expr(self, node: ast.expr) -> str:
        """Type one expression, stamping it and everything under it."""
        cls = type(node)
        try:
            rule = _EXPR_RULES[cls]
        except KeyError:
            found = vars(_Inference).get(f'_e_{cls.__name__.lower()}')
            if isinstance(found, staticmethod):
                found = _walker_rule(found.__func__)
            rule = _EXPR_RULES[cls] = found
        if rule is None:
            for child in ast_walk.iter_child_nodes(node):
                if isinstance(child, ast.expr):
                    self._expr(child)
            ty = UNKNOWN
        else:
            ty = rule(self, node)
        if (ty == UNKNOWN or ty == OBJECT and isinstance(node, ast.Call)) and self._unchecked \
                and self._reads_unchecked_value(node):
            # What the expression could not be typed from -- or the call could
            # not tell the class of -- is a value of a missing library, which
            # is reported at its import already
            ty = UNCHECKED
        # ``_stamp`` inlined, the qualifier recorded under the same id read:
        # every expression of every walk passes through here
        nid = getattr(node, ID_ATTR, None)
        if nid is not None:
            self._q[nid] = self._expr_qual(node)
            self._ty[nid] = ty
        existing = getattr(node, TY_ATTR, None)
        setattr(node, TY_ATTR, ty if existing is None else self._restamped(node, existing, ty))
        return ty

    def _reads_unchecked_value(self, node: ast.expr) -> bool:
        """
        Whether this walk found an UNCHECKED value among an expression's operands.

        :param node: An expression whose children this walk has just typed
        :return: True when a child expression, a call's callee, argument or
                 keyword value included, is UNCHECKED
        """
        children = [node.func, *node.args, *(keyword.value for keyword in node.keywords)] \
            if isinstance(node, ast.Call) else ast_walk.iter_child_nodes(node)
        for child in children:
            nid = getattr(child, ID_ATTR, None)
            if nid is not None and self._ty.get(nid) == UNCHECKED:
                return True
        return False

    # --- qualifiers --------------------------------------------------------

    def _qual(self, node: ast.AST) -> int:
        """
        The qualifier THIS walk gave an expression it has already visited.

        :param node: The expression
        :return: Its qualifier, series when the walk did not reach it
        """
        nid = getattr(node, ID_ATTR, None)
        return SERIES if nid is None else self._q.get(nid, SERIES)

    def _expr_qual(self, node: ast.expr) -> int:
        """
        The qualifier of an expression whose children this walk has just visited.

        What each class of expression derives it from is ``_qual_rule``.

        :param node: The expression
        :return: Its qualifier
        """
        cls = type(node)
        try:
            rule = _QUAL_RULES[cls]
        except KeyError:
            rule = _QUAL_RULES[cls] = self._qual_rule(cls)
        return rule(self, node)

    @staticmethod
    def _qual_rule(expr_class: type) -> Callable[..., int]:
        """
        How ``_Inference._expr_qual`` derives the qualifier of one expression class.

        A constant is const; a name, an attribute, a call and a subscript have
        rules of their own; a walrus is its value's; what Pine has no qualifier
        for -- a lambda, a comprehension, a generator -- is series. Anything else
        is an operation, as strong as its strongest operand. The common operations
        name their operands outright: the same operands ``_children_qual`` finds,
        without asking the class for its fields.

        :param expr_class: The expression class
        :return: The rule, called with the walker and the node
        """
        if issubclass(expr_class, ast.Constant):
            return lambda engine, node: CONST
        if issubclass(expr_class, ast.Name):
            return _Inference._name_qual
        if issubclass(expr_class, ast.Attribute):
            return _Inference._attribute_qual
        if issubclass(expr_class, ast.Call):
            return _Inference._call_qual
        if issubclass(expr_class, ast.Subscript):
            return _Inference._subscript_qual
        if issubclass(expr_class, ast.NamedExpr):
            return _Inference._namedexpr_qual
        if issubclass(expr_class, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                            ast.GeneratorExp, ast.Await, ast.Yield, ast.YieldFrom)):
            return lambda engine, node: SERIES
        if expr_class is ast.BinOp:
            return _Inference._binop_qual
        if expr_class is ast.UnaryOp:
            return _Inference._unaryop_qual
        if expr_class is ast.IfExp:
            return _Inference._ifexp_qual
        if expr_class is ast.BoolOp:
            return _Inference._boolop_qual
        if expr_class is ast.Compare:
            return _Inference._compare_qual
        return _Inference._children_qual

    def _namedexpr_qual(self, node: ast.NamedExpr) -> int:
        """The qualifier of a walrus: its value's."""
        return self._qual(node.value)

    def _binop_qual(self, node: ast.BinOp) -> int:
        """The qualifier of a binary operation: the stronger operand's."""
        return max(self._qual(node.left), self._qual(node.right))

    def _unaryop_qual(self, node: ast.UnaryOp) -> int:
        """The qualifier of a unary operation: its operand's."""
        return self._qual(node.operand)

    def _ifexp_qual(self, node: ast.IfExp) -> int:
        """The qualifier of a conditional expression: the strongest of its parts'."""
        return max(self._qual(node.test), self._qual(node.body), self._qual(node.orelse))

    def _boolop_qual(self, node: ast.BoolOp) -> int:
        """The qualifier of a boolean operation: the strongest operand's."""
        return max(map(self._qual, node.values), default=CONST)

    def _compare_qual(self, node: ast.Compare) -> int:
        """The qualifier of a comparison chain: the strongest operand's."""
        return max(self._qual(node.left), *map(self._qual, node.comparators))

    def _subscript_qual(self, node: ast.Subscript) -> int:
        """The qualifier of a subscript: a tuple position's, or series."""
        # A position of a tuple is the tuple's; anything else is the history
        # operator or a container read, which is series
        if is_tuple(self._ty_of(node.value)):
            return self._qual(node.value)
        return SERIES

    def _children_qual(self, node: ast.expr) -> int:
        """The qualifier of an operation: the strongest of its operands'."""
        return max((self._qual(child) for child in ast_walk.iter_child_nodes(node)
                    if isinstance(child, ast.expr)), default=CONST)

    def _name_qual(self, node: ast.Name) -> int:
        """The qualifier of a bare name read, resolved the way ``_e_name`` types it."""
        if node.id == _DYN_DEFAULT:
            return CONST
        found = self._lookup(self._key(node))
        if found is not None:
            found.min_read = min(found.min_read, found.qual)
            return found.qual
        entry = lib_types().get(node.id)
        if entry is not None and entry['kind'] == 'value':
            return lib_value_qualifier(node.id, entry['ty'])
        # A lib function, a builtin constant, a namespace head or a type name
        return CONST

    def _attribute_qual(self, node: ast.Attribute) -> int:
        """The qualifier of an attribute read: a lib value, or a field of an object."""
        name = self._lib_name(node)
        if name is None:
            name = self._shadowed_member(node)
        if name is None:
            # A field of an object changes with the object; a class named through
            # its module is a constant, and so is a member of an enum
            return CONST if self._names_class(node) is not None \
                or self._enum_of(node) is not None else SERIES
        entry = lib_types().get(name)
        if entry is not None and entry['kind'] == 'value':
            return lib_value_qualifier(name, entry['ty'])
        return CONST

    def _call_qual(self, node: ast.Call) -> int:
        """The qualifier of a call's result."""
        arguments = [self._qual(arg) for arg in node.args]
        arguments += [self._qual(keyword.value) for keyword in node.keywords]
        callee = self._lib_name(node.func)
        if callee is not None:
            return lib_call_qualifier(callee, arguments, _call_arity(node))
        nid = node_id(node)
        if nid is not None and nid in self._call_q:
            return self._call_q[nid]
        if isinstance(node.func, ast.Name) and self._lookup(self._key(node.func)) is None:
            builtin = builtin_call_qualifier(node.func.id, arguments)
            if builtin is not None:
                return builtin
        return SERIES

    def _return_qual(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
        """
        The qualifier a function body returns in this walk: its strongest ``return``.

        Each ``return`` carries the conditions it stands under, the bare one of an
        early exit included -- the value it skips is the one the caller misses.
        """
        return max((self._qual(stmt) for stmt in self._returns(node)), default=CONST)

    # Each ``_e_*`` returns the type; the caller stamps it.

    @staticmethod
    def _e_constant(node: ast.Constant) -> str:
        # A stamp already on the node wins: the constant folder replaces a
        # Pine-typed subtree with its literal and records what the TYPE was,
        # which the Python literal alone can no longer tell (``14 / 8`` folds
        # to 1.75, indistinguishable from a float literal)
        existing = getattr(node, TY_ATTR, None)
        if existing is not None:
            return existing
        return constant_type(node.value)

    def _e_name(self, node: ast.Name) -> str:
        """
        Type a bare name read.

        The searches run in the order the RUNTIME resolves the name: a live
        binding first, then the lib registry, then the plumbing the pipeline
        binds around a script. What is left is a name that denotes a TYPE --
        the ``float`` of the truthiness test's ``.__class__ is float``, the
        ``int`` of a ``na(int)``, a UDT named in a constructor -- and a class
        object is a known non-scalar, not a typing failure.

        :param node: The name node
        :return: The type of a read of it
        """
        if node.id == _DYN_DEFAULT:
            # ``DynamicDefaultTransformer``'s "no argument passed" marker: the
            # parameter holds nothing yet, and the prologue that tests for it
            # assigns the real default -- typeless, so that assignment decides
            return TYPELESS
        if self._reads_unchecked(node.id):
            # Before the bindings: an alias merged over a builtin namespace is
            # bound by an assignment, and what it holds is the missing library
            return UNCHECKED
        found = self._lookup(self._key(node))
        if found is not None:
            return found.ty
        entry = lib_types().get(node.id)
        if entry is not None:
            return entry['ty'] if entry['kind'] == 'value' else OBJECT
        builtin = BUILTIN_NAME_TYPES.get(node.id)
        if builtin is not None:
            return builtin
        if node.id in self._lib_aliases or node.id in lib_namespaces():
            # The head of a normalized lib reference: the module object itself
            return OBJECT
        return OBJECT if self._names_type(node) else UNKNOWN

    def _names_class(self, node: ast.expr) -> str | None:
        """
        The class a qualified spelling in value position names, if any.

        ``zigzag.Pivot`` is the class when ``zigzag`` is the namespace import
        that reaches it, resolved through the library's interface the way a
        constructor's callee is -- an annotation need not have spelled it
        first. A script value of the head's name makes the same spelling a
        field read, which is the other answer's business.

        :param node: The expression in value position
        :return: The class id, or None when the spelling names no class
        """
        if not isinstance(node, ast.Attribute):
            return None
        spelled = dotted_name(node)
        return None if spelled is None else self._class_named(tuple(spelled.split('.')), node)

    def _names_type(self, node: ast.expr) -> bool:
        """
        Whether an expression in value position NAMES a type rather than a value.

        The compiled form spells a declared ``na`` as ``na(int)`` / ``NA(Line)``
        and the truthiness test as ``... .__class__ is float``, so a type name
        reaches value position. It is only a type name where nothing binds it:
        a script's own ``float = 3`` makes it an ordinary variable, and the
        binding search has already answered for that case.

        :param node: The expression to test
        :return: True when it resolves to a type
        """
        if isinstance(node, ast.Name) and self._lookup(self._key(node)) is not None:
            return False
        return annotation_type(node, self._classes, self._enums) != UNKNOWN

    def _e_attribute(self, node: ast.Attribute) -> str:
        base = self._expr(node.value)
        if node.attr == '__class__':
            # ``PineTruthinessTransformer``'s float test reads the Python class
            # of a bound temporary; a class object is not a Pine value
            return OBJECT
        name = self._lib_name(node)
        if name is None:
            name = self._shadowed_member(node)
        if name is None:
            if base == UNCHECKED:
                # Whatever the missing library's value holds, and whatever a
                # module of it publishes
                return UNCHECKED
            if self._names_class(node) is not None:
                # A class named through its module, ``zigzag.Pivot`` in a
                # ``na(zigzag.Pivot)``: the class object, as a bare class name
                return OBJECT
            enum = self._enum_of(node)
            if enum is not None:
                # Before the constructor case: an enum has no ``new``, so
                # ``chrono.Zone.new`` is a member read, declared or not
                return self._enum_member(enum, node)
            if node.attr == 'new' and self._names_class(node.value) is not None:
                # ``zigzag.Settings.new``: the constructor Pine spells on a
                # type, a callable reference; what it builds is the call's
                return OBJECT
            return self._field_read(base, node)
        override = LIB_TYPE_OVERRIDES.get(name)
        if isinstance(override, str) and len(override) == 1:
            return override
        entry = lib_types().get(name)
        if entry is None:
            # A namespace, not a name in it: ``shadowed_namespace(x, lib.ta)``
            # passes the module object itself
            return OBJECT if name in lib_namespaces() else UNKNOWN
        if entry['kind'] == 'value':
            if override is not None:
                # A property that is also called: the bare read is the call
                # without arguments
                resolved = self._apply_override(override, (), (), 0)
                if resolved is not None:
                    return resolved
            return entry['ty']
        if name == 'na':
            # In value position ``na`` is Pine's typeless absence marker, not
            # the predicate it names: ``module_property`` rewrites such a read
            # to ``lib._na_none``, but a view that has not run that pass yet
            # -- and every reader of this pass' own output -- still sees it
            return TYPELESS
        # A bare reference to a lib function is the function itself
        return OBJECT

    def _enum_of(self, node: ast.Attribute) -> ClassSig | None:
        """
        The enum an attribute is read on, when its base NAMES one.

        ``Speed.fast`` and ``chart.Speed.fast`` read a member through the class,
        own or imported; a value of the enum is an object like any other and is
        not this case.

        :param node: The attribute node
        :return: The enum's signature, or None when the base names no enum
        """
        spelled = dotted_name(node.value)
        if spelled is None:
            return None
        cid = self._class_named(tuple(spelled.split('.')), node.value)
        if cid is None:
            return None
        sig = self._class_sig(cid, node)
        return sig if sig is not None and sig.enum else None

    def _enum_member(self, sig: ClassSig, node: ast.Attribute) -> str:
        """
        Type a member read of an enum: a value of the enum itself.

        Pine's enum is a type of its own, so a member is an object of the
        enum's class and nothing a string operation takes.

        :param sig: The enum's signature
        :param node: The attribute node
        :return: The enum's object type, or UNKNOWN for a member it does not declare
        """
        if node.attr in sig.fields:
            return object_ty(sig.id)
        self._node_diag(
            TYPE_NO_FIELD, (sig.name, node.attr), node,
            'unknown-field', f'{sig.name}.{node.attr}',
            fix=f"read a member '{sig.name}' declares")
        return UNKNOWN

    def _field_read(self, base: str, node: ast.Attribute) -> str:
        """
        Type a ``obj.field`` read from the receiver's class.

        A Pine object knows its class, so the field's DECLARED type is the
        answer -- that is the whole reason a shaped type carries a class id.
        Two failures are worth telling apart, and both get a diagnostic of
        their own: a field the class does not declare, and a receiver whose
        class was lost upstream (a bare object), which is where the fix has to
        go. A receiver that is not even known to be an object says nothing new
        -- its own UNKNOWN already carries the provenance.

        :param base: The receiver's type
        :param node: The attribute node
        :return: The field's type, or UNKNOWN
        """
        if base == PINE_LOOP:
            return self._loop_field(node)
        cid = class_of(base)
        if cid is not None:
            sig = self._class_sig(cid, node)
            if sig is None:
                return UNKNOWN
            found = sig.fields.get(node.attr)
            if found is not None:
                return found
            if node.attr in sig.methods or node.attr in sig.members \
                    or node.attr in self._class_methods.get(cid, ()) \
                    or node.attr in self._members.get(cid, ()):
                # ``p.bump`` under ``p.bump(2)``: a bound method, which is an
                # object like any other callable reference. What the CALL
                # evaluates to is the call's question, not the reference's
                return OBJECT
            self._node_diag(
                TYPE_NO_FIELD, (sig.name, node.attr), node,
                'unknown-field', f'{sig.name}.{node.attr}',
                fix=f"declare '{node.attr}' on '{sig.name}', or read a field it has")
            return UNKNOWN
        if base == OBJECT and not self._is_reference(node.value):
            self._node_diag(
                TYPE_UNKNOWN_CLASS_FIELD,
                (dotted_name(node.value) or ast.unparse(node.value), node.attr), node,
                'unknown-class', node.attr,
                fix='annotate the value with the type it holds')
        return UNKNOWN

    def _loop_field(self, node: ast.Attribute) -> str:
        """
        Type a read of the compiled loop counter object.

        ``__loop_1__ = pine_loop(0, 1)`` / ``while __loop_1__.step(10)`` /
        ``i = __loop_1__.value`` is what a Pine ``for`` with a re-read bound
        compiles to (an ``entry=True`` loop takes ``by`` through
        ``__loop_1__.enter(1)`` once ``__loop_1__.entering`` says so), and ``i``
        has to be typed the way the ``for`` variable is: from ``from``. The
        object has exactly the ``value`` and ``entering`` fields and the ``step``
        and ``enter`` methods; ``value`` is the counter type recorded for the
        name, which is the type of the ``from`` it was built with.

        :param node: The attribute node
        :return: The counter type for ``value``, BOOL for ``entering``, OBJECT
                 for the methods
        """
        if node.attr in ('step', 'enter'):
            return OBJECT
        if node.attr == 'entering':
            return BOOL
        if node.attr != 'value':
            self._node_diag(TYPE_LOOP_COUNTER_FIELD, (node.attr,), node, 'unknown-field',
                            f'PineLoop.{node.attr}',
                            fix="read 'value' or 'entering', or call 'step' or 'enter'")
            return UNKNOWN
        counter = self._loop_counter(node.value)
        if counter is None or counter == UNKNOWN:
            self._node_diag(
                TYPE_LOOP_BOUNDS_UNKNOWN, (ast.unparse(node.value),), node, 'unknown-value',
                'PineLoop.value',
                fix='give the loop bounds known numeric types')
            return UNKNOWN
        return counter

    def _loop_counter(self, receiver: ast.expr) -> str | None:
        """
        The recorded counter type of a loop object, by the name that holds it.

        :param receiver: The receiver expression
        :return: The counter type, or None when the name holds no loop object
        """
        if not isinstance(receiver, ast.Name):
            return None
        for frame in reversed(self._frames):
            found = frame.loop_counters.get(self._key(receiver))
            if found is not None:
                return found
        return None

    def _loop_bound(self, node: ast.Call, what: str, bounds: Sequence[ast.expr],
                    counter: str | None) -> str:
        """
        Check the bounds one call passes against a loop's counter.

        The counter has the type of ``from`` alone, the first bound the object
        is built with: a float ``to`` leaves an int counter an int (see
        :meth:`_element_type`). A bound that is not a number is not a bound at
        all and is reported at the call. An unknown bound leaves the counter
        unknown, with its own cause reported where it was lost.

        :param node: The call passing the bounds
        :param what: The callee, for the message
        :param bounds: The bound expressions
        :param counter: The counter so far, or None when the object is built
        :return: The counter type
        """
        result = counter if counter is not None else INT
        for index, bound in enumerate(bounds):
            ty = self._ty_of(bound)
            if ty in NUMERIC:
                if counter is None and index == 0:
                    result = ty
            elif ty in _NO_FIT_CHECK:
                # A bound of a missing library leaves the counter unchecked
                result = join(result, UNKNOWN if ty != UNCHECKED else ty)
            else:
                self._node_diag(
                    CALL_BOUND_NOT_NUMBER, (what, render_ty(ty)), node,
                    'bad-call', what, fix='pass int or float bounds')
                result = UNKNOWN
        return result

    def _loop_step(self, node: ast.Call, func: ast.Attribute) -> str:
        """
        Type a ``loop.step(to)`` call: it advances the counter and says whether
        the loop goes on, so it is a bool, and the bound it passes has to be a
        number. A ``loop.enter(by)`` call takes one too and returns nothing.

        :param node: The call node
        :param func: Its ``loop.step`` or ``loop.enter`` callee
        :return: BOOL for ``step``, VOID for ``enter``
        """
        if func.attr == 'enter':
            if len(node.args) > 1 or node.keywords:
                self._node_diag(LOOP_ENTER_ARITY, (str(_call_arity(node)),),
                                node, 'bad-call', 'PineLoop.enter', fix="pass the step: 'enter(by)'")
                return VOID
            self._check_loop_bounds(node, func, 'enter')
            return VOID
        if func.attr != 'step':
            return UNKNOWN
        if len(node.args) != 1 or node.keywords:
            self._node_diag(LOOP_STEP_ARITY, (str(_call_arity(node)),), node,
                            'bad-call', 'PineLoop.step', fix="pass the bound: 'step(to)'")
            return BOOL
        self._check_loop_bounds(node, func, 'step')
        return BOOL

    def _check_loop_bounds(self, node: ast.Call, func: ast.Attribute, what: str) -> None:
        """
        Check the bounds a call passes against the counter recorded for a loop object.

        :param node: The ``step`` or ``enter`` call
        :param func: Its callee attribute
        :param what: The method name, for the message
        """
        counter = self._loop_counter(func.value)
        if counter is not None and isinstance(func.value, ast.Name):
            checked = self._loop_bound(node, what, node.args, counter)
            key = self._key(func.value)
            for frame in reversed(self._frames):
                if key in frame.loop_counters:
                    frame.loop_counters[key] = checked
                    break

    def _is_reference(self, node: ast.expr) -> bool:
        """
        Whether an attribute's base is a MODULE or namespace rather than a value.

        ``math.floor`` and ``lib.ta`` read a member of something imported, not
        a field of a Pine object, so a missing class there is no complaint to
        make. A bare name nothing binds is exactly that case: every Pine value
        the walk can see is bound somewhere, or is not a bare name at all. An
        IMPORTED name is the other case -- a Pine library and a namespace
        merged over a builtin one (``shadowed_namespace``) both bind a name
        whose members are functions, not fields. So is the module's own
        ``Exported()`` proxy read at module scope (``disp.new = disp__ren__``):
        it stands for an export, and is no Pine object.

        :param node: The attribute's base expression
        :return: True when the base names a module or a namespace
        """
        if not isinstance(node, ast.Name):
            return False
        return node.id in self._imports or node.id in self._shadowed \
            or (node.id in self._own_proxies and self._scope == '') \
            or self._lookup(self._key(node)) is None

    def _node_diag(self, code: Code, args: tuple[str, ...], node: ast.AST, reason: str,
                   detail: str, fix: str = '') -> None:
        """
        Report a node once, however many walks reach it.

        :param code: The registry code of the complaint
        :param args: The code's parameters, as the message shows them
        :param node: The attribute node
        :param reason: The provenance reason
        :param detail: The provenance detail
        :param fix: The concrete remedy
        """
        nid = node_id(node)
        if nid is not None:
            if nid in self._shape_diags:
                return
            self._shape_diags.add(nid)
        self._diag(code, args, node, self._unknown(reason, node, detail), fix=fix)

    def _e_binop(self, node: ast.BinOp) -> str:
        left = self._expr(node.left)
        right = self._expr(node.right)
        result = _binop_type(node.op, left, right)
        # A typeless na operand takes the other operand's type (``binop_type``), so it
        # is the na of that type: ``na * x`` of a float is the float na, not the
        # typeless one the na object's own arithmetic would hand on
        for operand, operand_ty in ((node.left, left), (node.right, right)):
            if operand_ty == TYPELESS:
                self._record_widen(operand, _na_widen(result))
        return result

    def _e_unaryop(self, node: ast.UnaryOp) -> str:
        return unaryop_type(node.op, self._expr(node.operand))

    def _e_boolop(self, node: ast.BoolOp) -> str:
        for value in node.values:
            self._expr(value)
        return BOOL

    def _e_compare(self, node: ast.Compare) -> str:
        left = self._expr(node.left)
        right = left
        for comparator in node.comparators:
            right = self._expr(comparator)
        return compare_type(left, right)

    def _e_ifexp(self, node: ast.IfExp) -> str:
        self._expr(node.test)
        # MEASURED: ``d > 1 ? d : R`` is int, ``d > 1 ? d : 1.0`` is float --
        # the arms join, they do not widen unconditionally
        body = self._expr(node.body)
        orelse = self._expr(node.orelse)
        # The map one arm holds is the template an argument-less ``map.new()``
        # in the other was written with (see ``_declared_constructor``)
        if is_map(body) and orelse == OBJECT:
            orelse = self._declared_constructor(body, node.orelse, orelse)
        elif is_map(orelse) and body == OBJECT:
            body = self._declared_constructor(orelse, node.body, body)
        if ternary_takes_first(body, orelse):
            return body
        joined = self._joined(body, orelse, node, 'the ternary')
        # A typeless na arm next to a string is the string na, next to a number the
        # numeric na
        for arm, arm_ty in ((node.body, body), (node.orelse, orelse)):
            if arm_ty == TYPELESS:
                self._record_widen(arm, _na_widen(joined))
        return joined

    def _e_namedexpr(self, node: ast.NamedExpr) -> str:
        ty = self._expr(node.value)
        self._store(node.target, ty, node, qual=self._qual(node.value))
        return ty

    def _e_subscript(self, node: ast.Subscript) -> str:
        base = self._expr(node.value)
        prefix = self._tuple_prefix(base, node.slice)
        if prefix is not None:
            return prefix
        self._expr(node.slice)
        if is_tuple(base):
            # A tuple has no history: the index picks a POSITION, and only a
            # constant one is known before the program runs
            elements = elements_of(base)
            index = node.slice.value if isinstance(node.slice, ast.Constant) else None
            if isinstance(index, int) and not isinstance(index, bool) \
                    and 0 <= index < len(elements):
                return elements[index]
            return UNKNOWN
        if (is_array(base) or is_matrix(base) or is_map(base)) \
                and not self._is_series(node.value):
            # An element read is ``array.get``: a Python index on the
            # container is not the Pine form. A SERIES of containers has a
            # history like any other series, and ``prices[1]`` reads the
            # container of the bar before
            self._node_diag(
                TYPE_INDEX_NOT_PINE, (render_ty(base),), node, 'not-pine', 'Subscript',
                fix='read elements with array.get / matrix.get / map.get')
            return UNKNOWN
        if base in SCALARS and not self._is_series(node.value):
            # The history operator reads a SERIES: a plain scalar name has no
            # bars behind it, and a call's result is a value, not a series
            self._node_diag(
                TYPE_NOT_SERIES, (ast.unparse(node.value)[:40], render_ty(base)), node,
                'not-series', render_ty(base),
                fix=f'declare it Series[{render_ty(base)}] to read its history')
            return UNKNOWN
        # MEASURED: ``d[1]`` on an int-typed ``d`` is int -- the history index
        # is type-preserving, it reads the same series one bar back
        return base

    def _tuple_prefix(self, base: str, index: ast.expr) -> str | None:
        """
        Type the leading elements of a tuple, ``f(...)[:2]``.

        It is what Pine's ``[a, b] = f()`` compiles to where ``f`` returns more
        values than the names it is unpacked into: the tuple of the first ``n``
        positions, each with its own type. Only a constant bound within the
        tuple is known before the program runs.

        :param base: The type of the subscripted value
        :param index: The subscript's index expression
        :return: The prefix tuple's type, or None when the read is not one
        """
        if not is_tuple(base) or not isinstance(index, ast.Slice) \
                or index.lower is not None or index.step is not None:
            return None
        upper = index.upper
        if not isinstance(upper, ast.Constant) or type(upper.value) is not int:
            return None
        elements = elements_of(base)
        if not 0 <= upper.value <= len(elements):
            return None
        self._expr(upper)
        # The slice itself is no value: it is known for what it is, like a
        # tuple target, whatever an earlier walk without the callee's type left
        self._stamp(index, OBJECT)
        return tuple_of(elements[:upper.value])

    def _is_series(self, node: ast.expr) -> bool:
        """
        Whether an expression reads a series, whose history ``[n]`` exists.

        A name declared ``Series[...]`` is one, and so is a lib value
        (``close``); a name assigned without the declaration, a field and a
        call's result are plain values at run time.

        :param node: The subscripted expression
        :return: True for a series
        """
        if isinstance(node, ast.Name):
            found = self._lookup(self._key(node))
            if found is not None:
                return found.series or node.id in self._frames[-1].declared_series
            return node.id in lib_types()
        return self._lib_name(node) is not None

    def _e_tuple(self, node: ast.Tuple) -> str:
        """
        A tuple literal is a tuple of what its elements are.

        Pine's ``[a, b]`` is a value of type ``[<a>, <b>]``, and PyneComp emits
        it as this literal -- as the value of a tuple-returning function, as a
        block result, and as the ``na`` filler a security read defaults to.
        Reading it as an anonymous object lost every element on the way to the
        unpack that follows.

        :param node: The tuple (or list) literal
        :return: The tuple shape
        """
        return tuple_of([self._expr(element) for element in node.elts])

    # PyneComp emits a Pine tuple as either of the two Python sequence
    # literals; the empty one -- the array a security read defaults to -- has
    # no elements and stays an object
    _e_list = _e_tuple

    def _e_set(self, node: ast.Set) -> str:
        """A set is not a Pine type; its elements are still typed."""
        for element in node.elts:
            self._expr(element)
        return OBJECT

    def _e_dict(self, node: ast.Dict) -> str:
        for key in node.keys:
            if key is not None:
                self._expr(key)
        for value in node.values:
            self._expr(value)
        return OBJECT

    def _e_listcomp(self, node) -> str:
        """
        Walk a comprehension so nothing under it is left untyped.

        Comprehensions are outside Pine and the ``edge`` gate rejects them, but
        the lib's own code uses them, and an unvisited subtree would leave
        typed literals sitting under untyped nodes. The loop variables are
        bound in the ENCLOSING scope here rather than a scope of their own --
        an approximation Python does not make, and one that only matters for a
        name the comprehension shadows.
        """
        for generator in node.generators:
            iter_ty = self._expr(generator.iter)
            self._store(generator.target, self._element_type(generator.iter, iter_ty), node)
            for condition in generator.ifs:
                self._expr(condition)
        if isinstance(node, ast.DictComp):
            self._expr(node.key)
            self._expr(node.value)
        else:
            self._expr(node.elt)
        return OBJECT

    _e_setcomp = _e_listcomp
    _e_generatorexp = _e_listcomp
    _e_dictcomp = _e_listcomp

    def _e_call(self, node: ast.Call) -> str:
        nid = node_id(node)
        if nid is not None:
            # Whatever another walk found for this call, this one decides anew
            self._call_q.pop(nid, None)
        for arg in node.args:
            self._expr(arg)
        for keyword in node.keywords:
            self._expr(keyword.value)

        callee = self._lib_name(node.func)
        if callee is None:
            self._expr(node.func)
            return self._user_call(node)
        return self._lib_call(node, callee)

    def _lib_call(self, node: ast.Call, callee: str) -> str:
        """
        Type a call to a lib name and record its call site.

        :param node: The call node, whose arguments are already typed
        :param callee: The registry key the callee resolves to
        :return: The type the call evaluates to
        """
        argc = _call_arity(node)
        entry = lib_types().get(callee)
        if entry is None and LIB_TYPE_OVERRIDES.get(callee) is None:
            if callee in lib_namespaces():
                self._node_diag(TYPE_LIB_NAMESPACE_CALL, (callee,), node,
                                'unknown-lib', callee, fix=f"call a name in '{callee}'")
            else:
                self._node_diag(TYPE_NOT_LIB_NAME, (callee,), node, 'unknown-lib', callee,
                                fix='call a lib name that exists')
        if isinstance(entry, dict) and argc is not None \
                and not self._lib_call_fits(callee, entry, node):
            self.table.calls.append(CallSite(
                callee=callee, line=_line(node), col=_col(node), argc=argc, ty=UNKNOWN, pin=None))
            return UNKNOWN
        # Only a group that dispatches has implementations to select among: the
        # others spell the types of one function, which every context runs
        dispatches = callee in lib_dispatchers()
        impls = _lib_impl_sigs(entry) \
            if dispatches and isinstance(entry, dict) and entry['kind'] == 'overloads' else None
        pin = self._pin(node, dispatches, impls)
        ty = self._lib_call_type(callee, node.args, node.keywords, argc, pin)
        self.table.calls.append(CallSite(
            callee=callee, line=_line(node), col=_col(node), argc=argc, ty=ty, pin=pin))
        if self._qualify_windows and callee in WINDOW_CALLS:
            self._record_window(node, callee)
        if isinstance(entry, dict):
            self._record_lib_na_args(callee, entry, node.args, node.keywords)
        positions = _FILL_POSITIONS.get(callee)
        fill = _na_widen(element_of(ty)) if positions is not None \
            and (is_array(ty) or is_matrix(ty)) else None
        if positions is not None and fill in (WIDEN_NUMBER_NA, WIDEN_BOOL_NA):
            # The value a numeric or bool container is filled with goes in as one of
            # its elements: a typeless na there is the na of the element, the same one
            # the constructor fills it with when the value is left out
            for arg in _element_args(callee, node, positions):
                if self._ty_of(arg) == TYPELESS:
                    self._record_widen(arg, fill)
        return ty

    def _record_lib_na_args(self, callee: str, entry: dict[str, Any], args: Sequence[ast.expr],
                            keywords: Sequence[ast.keyword]) -> None:
        """
        Mark the typeless ``na`` literals a lib call passes to its string parameters.

        A string parameter takes the string na, the empty string -- MEASURED,
        ``label.new(x, y, na)`` has the text ``""`` and ``array.join(a, na)`` joins
        with nothing. Compile-time text of the study (``NA_TEXT_PARAMS``) takes the
        text ``na`` instead. Any other parameter says nothing here: the type of a lib
        parameter is the same in every context, and an element a container call
        puts in is decided by the container (``_merge_override``).

        :param callee: The registry key
        :param entry: Its registry entry
        :param args: The positional arguments, typed already (a method call's
                     receiver first)
        :param keywords: The keyword arguments, typed already
        """
        texts = NA_TEXT_PARAMS.get(callee, frozenset())
        for name, declared, arg in self._lib_bound_args(callee, entry, args, keywords):
            if self._ty_of(arg) != TYPELESS:
                continue
            if name in texts:
                self._record_widen(arg, WIDEN_NA_TEXT)
            elif declared == STR and (callee, name) not in NOT_PINE_STRINGS:
                self._record_widen(arg, WIDEN_STRING_NA)

    def _lib_bound_args(self, callee: str, entry: dict[str, Any], args: Sequence[ast.expr],
                        keywords: Sequence[ast.keyword]
                        ) -> list[tuple[str | None, str, ast.expr]]:
        """
        Bind a lib call's arguments to the callee's parameters.

        An overload group binds a position only where every implementation that
        takes the call agrees on the parameter there; ``fill`` and
        ``alertcondition`` take ``*args`` and are bound the way Pine spells them.

        :param callee: The registry key
        :param entry: Its registry entry
        :param args: The positional arguments, typed already (a method call's
                     receiver first)
        :param keywords: The keyword arguments, typed already
        :return: ``(parameter name, declared type, argument)`` per argument; the
                 name is None and the type UNKNOWN where the binding is not known
        """
        positional = [arg for arg in args if not isinstance(arg, ast.Starred)]
        if len(positional) != len(args):
            return []
        kind = entry.get('kind')
        if kind == 'function':
            impls = [entry]
        elif kind == 'overloads':
            argc = len(positional) + len(keywords)
            impls = [impl for impl in entry['impls'] if _arity_fits(impl, argc)
                     and all(_lib_param_takes(declared, self._ty_of(arg))
                             for declared, arg in zip(impl['params'], positional))]
        else:
            return []
        names_of_varargs = _VARARG_NAMES.get(callee)
        bound: list[tuple[str | None, str, ast.expr]] = []
        for index, arg in enumerate(positional):
            if names_of_varargs is not None:
                name = names_of_varargs(positional, self._ty_of, index)
                bound.append((name, UNKNOWN, arg))
                continue
            seen = {(impl['names'][index], impl['params'][index]) for impl in impls
                    if index < len(impl['names'])}
            bound.append(next(iter(seen)) + (arg,) if len(seen) == 1 else (None, UNKNOWN, arg))
        for keyword in keywords:
            seen = {impl['params'][impl['names'].index(keyword.arg)] for impl in impls
                    if keyword.arg in impl['names']}
            declared = next(iter(seen)) if len(seen) == 1 else UNKNOWN
            bound.append((keyword.arg, declared, keyword.value))
        return bound

    def _record_window(self, node: ast.Call, callee: str) -> None:
        """
        Record whether a window call's length is series in the running context.

        A call that already passes the machine keyword decided it itself. The
        loop fixpoint and the qualifier fixpoint re-walk a body in the SAME
        context, and the last walk is the verdict, so it overwrites.

        :param node: The call node, whose arguments this walk has visited
        :param callee: Its registry key
        """
        if any(keyword.arg == SERIES_LENGTH_KEYWORD for keyword in node.keywords):
            return
        length = window_length(callee, node)
        nid = node_id(node)
        if length is None or nid is None:
            return
        self._series_len.setdefault(nid, {})[self._context] = self._qual(length) == SERIES
        self._window_nodes[nid] = node

    def _stamp_window_machines(self) -> None:
        """
        Stamp each window call with the machine its length selects.

        Where every context agrees the node carries one verdict; where they
        disagree -- a helper called with a const length at one site and a series
        one at another -- the per-context map takes its place, and the
        per-instance channel hands each instance its own (``_stamp_instance_vectors``).
        """
        for nid, seen in self._series_len.items():
            node = self._window_nodes[nid]
            if len(set(seen.values())) == 1:
                set_series_len(node, next(iter(seen.values())))
                set_series_lens(node, None)
            elif get_pins(node) is not None:
                # A site reads ONE entry of its instance vector, and the varying
                # overload pin takes it: an instance that reads the length as
                # series gets the series machine everywhere
                set_series_len(node, any(seen.values()))
                set_series_lens(node, None)
            else:
                set_series_len(node, None)
                set_series_lens(node, dict(seen))

    def _lib_call_fits(self, callee: str, entry: dict[str, Any], node: ast.Call,
                       args: Sequence[ast.expr] | None = None) -> bool:
        """
        Whether a lib call has the shape and the argument types its callee takes.

        The registry records each function's positional parameters, their
        types, how many have defaults and whether it is open-ended; an
        overload group records that per implementation. A call that fits no
        shape, names a parameter that does not exist, or passes a value the
        parameter's type does not take is a Pine error, and is reported once,
        here, whatever becomes of its result. A number passed to a ``bool``
        parameter is not one: it is marked for the conversion (``WIDEN_BOOL``).

        :param callee: The registry key
        :param entry: Its registry entry
        :param node: The call node, whose arguments are typed already
        :param args: The positional arguments, when they are not the node's
                     own (a method call binds the receiver first)
        :return: True when the call is well-formed
        """
        positional_args = list(node.args if args is None else args)
        kind = entry.get('kind')
        if kind == 'overloads':
            impls = entry['impls']
        elif kind == 'function':
            impls = [entry]
        elif kind == 'value' and entry.get('ty') in SCALARS and not entry.get('callable'):
            # ``close(1)``: a scalar is nothing a call can reach (a module
            # property may be called, and reads the same)
            self._node_diag(TYPE_LIB_VALUE_CALL, (callee,), node, 'unknown-lib',
                            callee, fix=f"read '{callee}' without calling it")
            return False
        else:
            return True
        argc = len(positional_args) + len(node.keywords)
        if not any(_arity_fits(impl, argc) for impl in impls):
            counts = sorted({len(impl['params']) - impl['defaults'] for impl in impls})
            self._bad_call(node, callee, CALL_TOO_FEW_ARGUMENTS,
                           (callee, str(argc), str(counts[0])))
            return False
        for keyword in node.keywords:
            if not any(keyword.arg in impl['names'] or impl.get('kwarg') for impl in impls):
                self._bad_call(node, callee, CALL_UNKNOWN_PARAMETER, (callee, keyword.arg))
                return False
        if not any(isinstance(arg, ast.Starred) for arg in positional_args):
            # A keyword may not name a parameter a positional argument fills
            # already. A group is wrong only where every implementation the
            # call could reach binds one twice
            filled = len(positional_args)
            twice = [_bound_twice(impl, filled, node.keywords) for impl in impls
                     if _arity_fits(impl, argc) and _takes_keywords(impl, node.keywords)]
            if twice and all(name is not None for name in twice):
                self._bad_call(node, callee, CALL_ARGUMENT_TWICE, (twice[0], callee))
                return False
        if kind != 'function':
            return True
        params, names = entry['params'], entry['names']
        given: list[tuple[str, str, ast.expr]] = []
        for index, arg in enumerate(positional_args[:len(params)]):
            given.append((names[index] if index < len(names) else str(index),
                          params[index], arg))
        for keyword in node.keywords:
            if keyword.arg in names:
                given.append((keyword.arg, params[names.index(keyword.arg)], keyword.value))
        for pname, declared, arg in given:
            if declared not in SCALARS:
                # The registry spells a container parameter the way the
                # Python signature does (``Array[float]``), while Pine's law
                # is generic in the element: only a scalar parameter is a
                # type the call has to meet
                continue
            passed = get_ty(arg)
            if declared == BOOL:
                # A number goes into a bool parameter by Pine's tolerant
                # float-to-bool rule, the one the truthiness rewrite gives the
                # script's own bool contexts; the lib function itself tests the
                # value with Python's truthiness, which takes a nan for true
                self._record_widen(arg, WIDEN_BOOL if passed in NUMERIC else _WIDEN_HARMLESS)
                if passed in NUMERIC:
                    continue
            if passed in _NO_FIT_CHECK or _fits(declared, passed):
                continue
            self._bad_call(node, callee, CALL_ARGUMENT_TYPE,
                           (callee, render_ty(declared), pname, render_ty(passed)))
            return False
        return True

    def _pin(self, node: ast.Call, is_group: bool,
             impls: Sequence[ImplSig] | None = None) -> str | None:
        """
        The overload pin this call site justifies in the running context.

        Only a proven overload group is worth pinning: everything else has a
        single implementation and nothing to choose between. An unpacked
        argument, positional or keyword, is declined rather than guessed. A
        group whose implementations the static selection reads is decided by
        its argument types, keyword ones included (``_decided_pin``); one whose
        implementations it does not read is pinned by its positional
        characters only, and a call with keyword arguments not at all.

        :param node: The call node
        :param is_group: Whether the callee is a proven overload group
        :param impls: The group's implementations, where the static selection
                      can read them (``_settled``)
        :return: The pin this context justifies, or None
        """
        pin = None
        shapes: list[str] = []
        kw_shapes = self._keyword_shapes(node.keywords)
        if is_group and kw_shapes is not None and not any(
                isinstance(a, ast.Starred) for a in node.args):
            shapes = [self._ty_of(a) for a in node.args]
            if impls is not None:
                return self._decided_pin(node, impls, shapes, False, kw_shapes,
                                         [self._qual(a) for a in node.args],
                                         self._keyword_quals(node.keywords))
            if not kw_shapes:
                pin = pin_for(shapes)
        return self._record_pin(node, pin,
                                settled=self._settled(impls, pin, shapes))

    def _decided_pin(self, node: ast.Call, impls: Sequence[ImplSig], shapes: Sequence[str],
                     by_name: bool, kw_shapes: Mapping[str, str] | None = None,
                     quals: Sequence[int] | None = None,
                     kw_quals: Mapping[str, int] | None = None) -> str | None:
        """
        Stamp the pin of a call to an overload group the static selection reads.

        The call runs the implementation its static types decide
        (``_group_choice``), named by its index; in a group whose
        implementations differ by a qualifier marker, a positional call runs
        the one its arguments' qualifiers select (``qualifier_choice``), which
        the value dispatch cannot tell from its twins -- keyword arguments
        included, each under the name the dispatcher hands it to
        (``_runtime_keyword``). A choice another implementation cannot be told
        apart from (``has_twin``) is no choice: the call is undecided. One neither
        decides carries no pin, dispatches on its values and is reported
        (``_report_undecided``). The pin's characters are those of the
        positional arguments; the index covers the keyword ones too.

        :param node: The call node
        :param impls: The group's implementations, in declaration order
        :param shapes: The static type of each positional argument
        :param by_name: Whether the call finds the group by its name
        :param kw_shapes: Keyword name -> the keyword argument's static type, as
                          the call spells it
        :param quals: The qualifier of each positional argument, where the
                      caller knows them
        :param kw_quals: Keyword name -> the keyword argument's qualifier, as the
                         call spells it
        :return: The indexed pin, or None
        """
        chosen, settled = self._group_choice(impls, shapes, by_name, kw_shapes)
        if quals is not None and not any(is_unsettled(shape) for shape in shapes) \
                and not any(is_unsettled(shape) for shape in (kw_shapes or {}).values()):
            declared = {pname for impl in impls for pname in impl.names}
            bound_shapes = {_runtime_keyword(pname, declared): ty
                            for pname, ty in (kw_shapes or {}).items()}
            bound_quals = {_runtime_keyword(pname, declared): qual
                           for pname, qual in (kw_quals or {}).items()}
            position = qualifier_choice(impls, shapes, quals, bound_shapes, bound_quals)
            if position is not None and impls[position].slot >= 0 \
                    and impls[position] is not chosen:
                chosen, settled = impls[position], False
        if chosen is not None and has_twin(impls, chosen):
            chosen = None
        nid = node_id(node)
        if nid is not None:
            verdict: int | str | None = None
            if chosen is None and UNCHECKED not in shapes \
                    and UNCHECKED not in (kw_shapes or {}).values():
                # An argument of a missing library leaves it undecided
                # without a report: the library is reported at its import
                verdict = next((position + 1 for position, shape in enumerate(shapes)
                                if is_unsettled(shape)), None)
                if verdict is None:
                    verdict = next((name for name, shape in (kw_shapes or {}).items()
                                    if is_unsettled(shape)), 0)
            self._undecided.setdefault(nid, (node, {}))[1][self._context] = verdict
        if chosen is None:
            return self._record_pin(node, None, settled=True)
        return self._record_pin(node, indexed_pin(shapes, chosen.slot), settled=settled)

    @staticmethod
    def _group_choice(impls: Sequence[ImplSig], shapes: Sequence[str], by_name: bool,
                      kw_shapes: Mapping[str, str] | None = None
                      ) -> tuple[ImplSig | None, bool]:
        """
        The one implementation a call to an overload group runs, from the static types.

        An argument of unknown type (``is_unsettled``) decides nothing: the
        values then select, and a call no implementation takes stops the run
        there. Otherwise the implementation Pine selects where the selection
        from the pin's characters or from the values runs another one
        (``_pine_index``), else the one the selector runs for the argument
        types (``resolve_pin``), else the one Pine selects (``pine_choice``),
        which reads the positions the pin has no witness for by their types,
        else the one the selection reads off those types (``_selected``): a
        typeless na goes to the first implementation the other arguments let
        through, as the value dispatch on the na it is converted to does. An
        implementation that declares another class where the pin has a wildcard
        for an object argument is no answer (``_takes_wild_classes``).

        A call with keyword arguments is decided by ``_keyword_choice``.

        :param impls: The group's implementations, in declaration order
        :param shapes: The static type of each positional argument
        :param by_name: Whether the call finds the group by its name
        :param kw_shapes: Keyword name -> the keyword argument's static type, as
                          the call spells it
        :return: The implementation, or None where the types do not decide it,
                 and whether the call's value dispatch runs it too (``_settled``)
        """
        if any(is_unsettled(shape) for shape in shapes):
            return None, True
        if kw_shapes:
            return _Inference._keyword_choice(impls, shapes, kw_shapes)
        pin = None if by_name else pin_for(shapes)
        indexed = _Inference._pine_index(impls, shapes, pin, by_name)
        if indexed is not None:
            return indexed, False
        settled = _Inference._settled(impls, pin, shapes)
        resolved = resolve_pin(impls, pin_chars(shapes))
        if resolved is not None and _takes_wild_classes(resolved, shapes):
            return resolved, settled
        position = pine_choice(impls, shapes)
        if position is None:
            found = _selected(impls, pin_chars(shapes), shapes)
            position = found[0] if found is not None and len(found) == 1 else None
        if position is None or impls[position].slot < 0 \
                or not _takes_wild_classes(impls[position], shapes):
            return None, True
        return impls[position], settled

    @staticmethod
    def _keyword_choice(impls: Sequence[ImplSig], shapes: Sequence[str],
                        kw_shapes: Mapping[str, str]) -> tuple[ImplSig | None, bool]:
        """
        The one implementation a call with keyword arguments runs, from the static types.

        An argument of unknown type (``is_unsettled``) decides nothing. Otherwise
        the implementation Pine selects (``pine_keyword_choice``), each keyword
        bound under the name the dispatcher hands it to (``_runtime_keyword``),
        else the one the selector's exact pass settles on for the types
        (``_choice``), which is the one the value dispatch runs.

        :param impls: The group's implementations, in declaration order
        :param shapes: The static type of each positional argument
        :param kw_shapes: Keyword name -> the keyword argument's static type, as
                          the call spells it
        :return: The implementation, or None where the types do not decide it,
                 and whether the call's value dispatch runs it too
        """
        if any(is_unsettled(shape) for shape in kw_shapes.values()):
            return None, True
        declared = {pname for impl in impls for pname in impl.names}
        bound = {_runtime_keyword(pname, declared): ty for pname, ty in kw_shapes.items()}
        by_values = _Inference._choice(impls, None, shapes, kw_shapes)
        position = pine_keyword_choice(impls, shapes, bound)
        chosen = by_values if position is None else impls[position]
        if chosen is None or chosen.slot < 0:
            return None, True
        return chosen, chosen is by_values

    @staticmethod
    def _pine_index(impls: Sequence[ImplSig], shapes: Sequence[str], pin: str | None,
                    by_name: bool = False) -> ImplSig | None:
        """
        The implementation a call site's pin has to name by its index.

        A pin without an index makes the runtime select from its characters,
        and an unpinned call from the values. Where that selection -- the exact
        pass and the candidates it leaves (``_selected``) -- does not settle on
        the one implementation Pine selects from the static types
        (``pine_choice``), and does once the implementations the values alone
        can make it run are out of the way (``value_rival``), the index is
        what makes it run that one: an implementation that declares another
        element type of an argument's container kind, and for a call by name
        one that declares an int for a float argument or the other way round.
        Everywhere else the site stays as it is.

        :param impls: The group's implementations, in declaration order
        :param shapes: The static type of each positional argument
        :param pin: The pin the site justifies without an index, or None for
                    a site the runtime selects from the values
        :param by_name: Whether the call finds the group by its name, which no
                        pin without an index reaches
        :return: The implementation Pine selects, or None where the site needs
                 no index or one would not settle it
        """
        position = pine_choice(impls, shapes)
        if position is None or impls[position].slot < 0:
            return None
        chosen = impls[position]
        chars = pin if pin is not None else value_chars(shapes)
        if _selected(impls, chars, shapes) == [position]:
            return None
        kept = [impl for impl in impls
                if impl is chosen or not value_rival(impl, shapes, by_name)]
        if len(kept) == len(impls):
            return None
        # With its numeric rivals out of the way, a call by name reads its
        # numbers by their types, as the index makes the runtime do
        if _selected(kept, pin_chars(shapes) if by_name else chars, shapes) \
                != [kept.index(chosen)]:
            return None
        return chosen

    @staticmethod
    def _settled(impls: Sequence[ImplSig] | None, pin: str | None,
                 shapes: Sequence[str]) -> bool:
        """
        Whether a call site's value dispatch runs the implementation its pin selects.

        An instance that is not handed its pin dispatches on its values, which
        changes nothing where the values settle on the implementation the pin
        does, for every value the argument types admit: both readings leave one
        and the same candidate (``overload_candidates``). The values are read
        as ``value_chars`` reads them, an int-typed one included: it may hold a
        Python float (``14 / 8``, and the numeric na, a NaN), which is what the
        pin is there to overrule. A site without a pin dispatches on its values
        either way.

        :param impls: The group's implementations, or None where they are not read
        :param pin: The pin the running context justified
        :param shapes: The static type of each positional argument
        :return: True when the pin makes no difference at run time
        """
        if pin is None:
            return True
        if impls is None:
            return False
        pinned = overload_candidates(list(impls), pin, shapes)
        return pinned is not None and len(pinned) == 1 \
            and overload_candidates(list(impls), value_chars(shapes).replace(INT, PIN_ANY),
                                    shapes) == pinned

    def _history_pin(self, node: ast.Call) -> str | None:
        """
        The pin of an ``inline_series`` call site in the running context.

        The history of an array, a matrix or a map holds the object as each bar
        closed it, so the site's ``__pyne_bind__`` factory has to know whether
        its expression is one. A shared body can be a collection in one context
        and a scalar in another; the per-context pins then reach each instance
        through its vector, the way an overload pin does, and nothing needs an
        annotation for it.

        :param node: The ``inline_series`` call node
        :return: :data:`_COLLECTION_HISTORY` or None
        """
        ty = self._ty_of(node.args[0]) if node.args else UNKNOWN
        collection = is_array(ty) or is_matrix(ty) or is_map(ty)
        return self._record_pin(node, _COLLECTION_HISTORY if collection else None,
                                diagnose=False)

    def _record_pin(self, node: ast.Call, pin: str | None, diagnose: bool = True,
                    settled: bool = False) -> str | None:
        """
        Merge this context's verdict into the node's pin and stamp both forms.

        ``set_pin`` always stamps, the None included, and that has to keep
        working through two different kinds of repeat visit:

        * The LOOP fixpoint re-walks a body in the SAME context. The second
          walk is the verdict -- ``total`` starts int and widens to float --
          so it OVERWRITES this context's entry, and a pin the first walk
          justified disappears from the node with it.
        * A second CONTEXT is a different instantiation, not a correction. Its
          verdict is recorded ALONGSIDE the first one. While they agree the
          node keeps the pin, because every instance would resolve the same
          way; the moment they disagree the single pin is erased and the
          per-context map takes its place, for a later pass to hand the right
          character to each instance.

        Both are the same rule: the node carries what holds for every context,
        and nothing else. Whether contexts that disagree are a problem is only
        known once the per-instance vectors are worked out
        (``_report_context_pins``).

        :param node: The call node
        :param pin: What the running context justified
        :param diagnose: Whether contexts that disagree are reported where some
            instance is not handed its own pin; a site whose instances resolve
            their own pin needs no annotation
        :param settled: Whether this context's value dispatch runs the
            implementation its pin selects (``_settled``)
        :return: ``pin``
        """
        nid = node_id(node)
        if nid is None:
            set_pin(node, pin)
            set_pins(node, None)
            return pin
        self.table.call_pos[nid] = (_line(node), _col(node))
        seen = self._pins.setdefault(nid, {})
        seen[self._context] = pin
        sink = self._pin_sink[-1]
        if sink is not None:
            sink[nid] = pin
        agreed = len(set(seen.values())) == 1
        set_pin(node, pin if agreed else None)
        set_pins(node, None if agreed else dict(seen))
        if diagnose:
            self._pin_reports[nid] = node
            self._pin_settled.setdefault(nid, {})[self._context] = settled
        return pin

    def _report_context_pins(self) -> None:
        """
        Report the overload sites whose contexts disagree where it changes what runs.

        A site whose contexts justify different pins is handed each instance's
        own pin through the instance vector where every instance of its
        definition is created by a call site that hands one
        (``_stamp_instance_vectors``). Elsewhere an instance dispatches on its
        values: a site inside an overload implementation, one reached from the
        module body, through a method found by name or through a call this
        analysis could not bind, and every site of a module whose pins were
        taken away. Such a site is reported only where some context's values
        may run another implementation than its pin selects (``_settled``).
        """
        delivered = set() if self._pins_suppressed is not None else self._delivered
        for nid, node in self._pin_reports.items():
            seen = self._pins.get(nid, {})
            if len(set(seen.values())) < 2 or nid in delivered \
                    or all(self._pin_settled.get(nid, {}).get(cid, False) for cid in seen):
                continue
            pins = ', '.join(f'`{each}`' for each in sorted(set(seen.values()), key=str))
            self._diag(
                TYPE_PIN_PER_CONTEXT, (pins,), node,
                self._unknown('context-dependent-pin', node, dotted_name(node.func) or ''),
                fix='annotate the parameters so every call site agrees')

    def _report_undecided(self) -> None:
        """
        Report the positional overload calls whose static types do not decide the implementation.

        Such a call carries no pin (``_decided_pin``) and dispatches on its
        values. A context's later walk overwrites its verdict, so only what a
        context finally saw is reported, once per site: the first argument of
        unknown type of any context, else that the known types do not decide.
        A call no implementation takes is reported as that already.
        """
        for node, verdicts in self._undecided.values():
            found = [verdict for verdict in verdicts.values() if verdict is not None]
            if not found or id(node) in self._bad_calls:
                continue
            name = _overload_callee(node)
            origin = self._unknown('undecided-overload', node, name)
            positional = [verdict for verdict in found
                          if isinstance(verdict, int) and verdict > 0]
            keyword = sorted(verdict for verdict in found if isinstance(verdict, str))
            if positional or keyword:
                argument = str(min(positional)) if positional else f'`{keyword[0]}`'
                self._diag(OVERLOAD_ARGUMENT_UNKNOWN, (argument, name), node, origin,
                           fix='give the argument a known type')
            else:
                self._diag(OVERLOAD_NOT_DECIDED, (name,), node, origin,
                           fix='pass arguments whose types name one overload')

    def _record_widen(self, node: ast.expr, kind: str | None) -> None:
        """
        Merge this context's conversion verdict for a value into its stamp.

        Mirrors :meth:`_record_pin`: a later walk of the SAME context overwrites
        its verdict, another context adds its own. A context whose value is a
        float already (``_WIDEN_HARMLESS``) has no say: converting a float to
        float changes nothing, so the conversion an int context needs is kept
        -- a generic ``array.push(a, v)`` into a float array converts ``v``
        whether it is reached with an int or with a float. The node carries a
        conversion while every other context agrees on it; a body that puts
        its parameter into a float array in one context and into an int array
        in another has no single conversion that is right for both, so the
        stamp is cleared and :meth:`_stamp_widen_sites` makes the value an
        instance-varying site once every context has been walked.

        :param node: The value node
        :param kind: What this context decided (``WIDEN_*``, ``_WIDEN_HARMLESS``, an
                     object type for the na of that class), or None when the value
                     must stay as it is
        """
        if is_na_widen(kind) and not _holds_na(node):
            kind = None
        if kind is not None and (class_of(kind) is not None or kind in CONTAINER_NA_WIDENS):
            # The na of a class or of a container is built from the class's
            # spelling here, which a name the enclosing scopes bind would read
            # as their own value
            spelled = self._na_spelling(kind)
            if spelled is None or self._hides_module_name(spelled.partition('.')[0]):
                kind = None
            else:
                set_na_class(node, spelled)
        nid = node_id(node)
        if nid is None:
            set_widen(node, None if kind == _WIDEN_HARMLESS else kind)
            return
        seen = self._widens.setdefault(nid, {})
        seen[self._context] = kind
        self._widen_nodes[nid] = node
        needed = set(seen.values()) - {_WIDEN_HARMLESS}
        set_widen(node, next(iter(needed)) if len(needed) == 1 else None)

    def _stamp_widen_sites(self) -> None:
        """
        Give every value whose conversion differs per context its per-instance site.

        The site is the call ``safe_convert.implicit_convert(value, None)`` that
        :mod:`~pynecore.transformers.implicit_conversion` puts in the value's
        place, carrying the conversion of each context. To the per-instance
        channel it is an instance-varying site like a varying overload pin
        (``_stamp_instance_vectors``): its vector entry is the conversion THIS
        instance needs (``WIDEN_*``), or None for none, and the isolation pass
        hands the call that entry in place of the None. A float that goes into
        a float container needs nothing, the way it has no say in the constant
        stamp. The na of a class has no conversion character either: the class
        is named where the value stands, and the class one context needs may be
        spelled nowhere in the body's module, so such a context configures
        nothing and the typeless na goes on as it is
        (:meth:`_report_unhandled_widens` reports it).
        """
        for nid, seen in self._widens.items():
            node = self._widen_nodes.get(nid)
            if node is None:
                continue
            if len(set(seen.values()) - {_WIDEN_HARMLESS}) < 2:
                set_widen_site(node, None)
                continue
            site = ast.copy_location(ast.Call(
                func=ast.Attribute(value=ast.Name(id='safe_convert', ctx=ast.Load()),
                                   attr='implicit_convert', ctx=ast.Load()),
                args=[node, ast.Constant(value=None)], keywords=[]), node)
            set_widens(site, {cid: _vector_widen(kind) for cid, kind in seen.items()})
            set_widen_site(node, site)

    def _report_unhandled_widens(self) -> None:
        """
        Report the per-instance conversions some instance cannot be given.

        A site converts per instance only where the instance knows which
        instance it is. That fails in two ways: the site belongs to no
        definition's varying sites (an overload implementation, a definition a
        later one of the same name shadows, a module whose pins were taken
        away), or an instance that needs a conversion is created by a call site
        the channel does not record -- a method found by name on the receiver's
        class, a call this analysis could not bind -- or is reached from such an
        instance through its
        varying sites, and runs with the all-None default vector. A site of the
        first kind is dropped, so the value goes in unconverted everywhere; one
        of the second kind still converts in every instance that is handed its
        vector. Both are reported.

        A context that needs the na of a class has no vector entry to be handed
        at all: the vector carries conversion characters, and the class that
        context needs may be spelled nowhere in the body's module. That instance
        goes on with the typeless na, which an overload group answers with its
        first implementation rather than the one declaring the class, so such a
        site is reported as well.
        """
        placed: set[int] = set()
        varying_sites: set[int] = set()
        for definitions in self._defs.values():
            for definition in definitions:
                for site in get_varying(definition) or ():
                    placed.add(id(site))
                    nid = node_id(site)
                    if nid is not None:
                        varying_sites.add(nid)
        unvectored = set(self._unvectored)
        frontier = list(unvectored)
        while frontier:
            caller = frontier.pop()
            for site_nid in varying_sites:
                callee = self._call_ctx.get(site_nid, {}).get(caller)
                if callee is not None and callee not in unvectored:
                    unvectored.add(callee)
                    frontier.append(callee)
        for nid, node in self._widen_nodes.items():
            site = get_widen_site(node)
            if site is None:
                continue
            if id(site) not in placed:
                set_widen_site(node, None)
            elif not (any(kind is not None for cid, kind in (get_widens(site) or {}).items()
                          if cid in unvectored)
                      or any(kind is not None and class_of(kind) is not None
                             for kind in self._widens.get(nid, {}).values())):
                continue
            self._diag(
                TYPE_WIDEN_PER_CONTEXT, (), node, self._unknown('context-dependent-widen', node),
                fix='annotate the parameters so every call site passes the same types')

    def _declared_constructor(self, declared: str, value: ast.AST, value_ty: str) -> str:
        """
        The type a container constructor builds where a declaration says what it holds.

        A constructor reads its element type off the value it is built from, so
        ``Matrix[float]`` built with ``matrix.new(1, 1, -3)`` -- PyneComp's
        spelling of ``matrix.new<float>(1, 1, -3)``, whose template it cannot
        emit -- reads as a matrix of ints. The declaration is the template: the
        int initial value is converted to the float the container holds, and
        the constructor builds the declared type. A typeless ``na`` initial value
        (``matrix.new<float>(2, 2, na)``) is the na of the declared element type.

        ``map.new<K, V>()`` has nothing to read its types off: with its template
        dropped it builds a bare object, and the declared map is the template
        it was written with.

        A typeless ``na`` assigned to a string is the string na, the empty string;
        assigned to a float or an int, it is the numeric na, NaN.

        :param declared: The declared type of the target
        :param value: The assigned value
        :param value_ty: The type the value was inferred to
        :return: ``declared`` when the value is such a constructor or a typed na,
                 else ``value_ty``
        """
        if value_ty == TYPELESS:
            kind = _na_widen(declared)
            self._record_widen(value, kind)
            return declared if kind is not None and _holds_na(value) else value_ty
        if not isinstance(value, ast.Call):
            return value_ty
        if not (value_ty == OBJECT and is_map(declared) and not value.args
                and not value.keywords and self._lib_name(value.func) == 'map.new'):
            held = element_of(value_ty)
            if value_ty == declared \
                    or not ((held == INT and element_of(declared) == FLOAT)
                            or (held == TYPELESS
                                and _na_widen(element_of(declared)) is not None)) \
                    or not ((is_array(declared) and is_array(value_ty))
                            or (is_matrix(declared) and is_matrix(value_ty))):
                return value_ty
            callee = self._lib_name(value.func)
            positions = _CONSTRUCTOR_ELEMENTS.get(callee) if callee is not None else None
            if callee is None or positions is None:
                return value_ty
            for arg in _element_args(callee, value, positions):
                arg_ty = self._ty_of(arg)
                if arg_ty == INT:
                    self._record_widen(arg, WIDEN_FLOAT)
                elif arg_ty == TYPELESS:
                    self._record_widen(arg, _na_widen(element_of(declared)))
        nid = node_id(value)
        if nid is not None:
            self._ty[nid] = declared
        set_ty(value, declared)
        return declared

    def _lib_call_type(self, callee: str, args: Sequence[ast.expr],
                       keywords: Sequence[ast.keyword], argc: int | None,
                       pin: str | None = None) -> str:
        """
        Result type of a call to a lib name.

        The measured override wins over the annotation: the lib annotates
        ``math.round`` as a float because that is what Python returns, while
        TradingView types the one-argument form as an int.

        The arguments are passed in rather than read off a node, because one
        call shape does not spell them where its own node has them: a
        ``method_call('get', arr, i)`` is an ``array.get(arr, i)`` whose
        receiver stands in the SECOND slot of a different call.

        :param callee: The registry key the call resolves to
        :param args: The positional arguments, in order
        :param keywords: The keyword arguments
        :param argc: How many arguments it passes, or None when an unpacking
                     hides the count
        :param pin: The overload pin this call site justified, when it has one
        :return: The type the call evaluates to
        """
        entry = lib_types().get(callee)
        if callee in _MAP_KEY_LOOKUPS:
            self._record_key_widen(args, keywords,
                                   entry.get('names') if isinstance(entry, dict) else None)
        override = LIB_TYPE_OVERRIDES.get(callee)
        if override is not None:
            names = entry.get('names') if isinstance(entry, dict) else None
            if names is None:
                names = OVERRIDE_PARAM_NAMES.get(callee)
            resolved = self._apply_override(override, args, keywords, argc, names)
            if resolved is not None:
                return resolved

        if entry is None:
            return UNKNOWN
        if entry['kind'] == 'value':
            # A module property read that the property pass turned into a call
            return entry['ty']
        if entry['kind'] == 'function':
            return entry['ret']
        # An overload group: the argument types name one implementation
        # outright, and otherwise only the implementations this arity can
        # reach speak, with the call's type being what they agree on
        if argc is None:
            return UNKNOWN
        choice = self._choice(_lib_impl_sigs(entry), pin, self._shapes(args),
                              self._keyword_shapes(keywords))
        if choice is not None:
            return choice.ret
        return overload_result([impl['ret'] for impl in entry['impls']
                                if _arity_fits(impl, argc)])

    def _apply_override(self, override: Any, args: Sequence[ast.expr],
                        keywords: Sequence[ast.keyword], argc: int | None,
                        param_names: list[str] | None = None) -> str | None:
        """
        Resolve one entry of the measured override table.

        ``param_names`` is the callee's declared parameter order, which is what
        turns a keyword spelling back into a position; without it only the
        positional arguments can be addressed.

        A LIST is a chain: each form is tried in turn and the first one with an
        answer wins. That is what lets one name carry two faces -- ``na(int)``
        builds an na OF a type while ``na(close)`` tests one -- without the
        arity split being able to tell them apart.

        The SHAPE forms decline instead of answering UNKNOWN. ``array.avg`` of
        an array whose element type is not known here is exactly the case the
        lib's own annotation still types, and claiming an unknown would be a
        regression dressed up as honesty.
        """
        if isinstance(override, list):
            for candidate in override:
                resolved = self._apply_override(candidate, args, keywords, argc, param_names)
                if resolved is not None:
                    return resolved
            return None
        if isinstance(override, dict):
            if argc is None:
                return UNKNOWN
            picked = override.get(argc)
            return None if picked is None else self._apply_override(
                picked, args, keywords, argc, param_names)
        if not isinstance(override, str):
            return None
        if override == 'na_arg':
            # The typed-na constructors: the argument NAMES the type, it is not
            # a value of it. A call that passes a value has nothing to say here
            argument = _bound_arg(args, keywords, 0, param_names)
            if argument is None:
                return None
            built = self._names_class(argument)
            if built is not None:
                return object_ty(built)
            if not self._names_type(argument):
                return None
            return annotation_type(argument, self._classes, self._enums)
        if override == 'join_args':
            # Every argument widens the result: MEASURED, ``nz(int, float)`` is
            # a float on TradingView while ``nz(int, int)`` is an int
            passed = self._passed(args, keywords, argc)
            if passed is None:
                return UNKNOWN
            if not passed:
                return None
            result = passed[0]
            for ty in passed[1:]:
                result = join(result, ty)
            return result
        if override == 'all_int':
            # Every argument counts, however it was spelled: ``math.max`` is
            # int-typed exactly when all of them are -- and an unpacking hides
            # some of them, so there is nothing to decide on
            passed = self._passed(args, keywords, argc)
            if passed is None:
                return UNKNOWN
            if not passed or any(t not in NUMERIC for t in passed):
                return UNKNOWN if passed else None
            return INT if all(t == INT for t in passed) else FLOAT
        if override == 'array_of_join_args':
            # ``array.from(x, y, ...)``: MEASURED, ``array.from(int, float)``
            # reads back as a float, so the elements JOIN
            passed = self._passed(args, keywords, argc)
            if not passed:
                return None
            result = passed[0]
            for ty in passed[1:]:
                result = join(result, ty)
            # An int next to a float is converted where it goes in, as Pine does,
            # and a typeless na next to a string is the string na
            for arg in args:
                if not isinstance(arg, ast.Starred):
                    self._record_widen(arg, _widen_for('array', result, self._ty_of(arg)))
            return array_of(result) if result != UNKNOWN else None
        if override.startswith('merge_') or override.startswith('put_'):
            return self._merge_override(override, args, keywords, param_names)
        if override == 'vwap':
            # The band multiplier is what turns the value into the value with
            # its two bands, however the call spells it
            if any(isinstance(arg, ast.Starred) for arg in args) \
                    or any(keyword.arg is None for keyword in keywords):
                return UNKNOWN
            mult = _bound_arg(args, keywords, 2, param_names)
            if mult is None or self._ty_of(mult) == VOID:
                # A ``None`` passed, spelled out or through a name bound to it,
                # is the default: no bands
                return FLOAT
            return tuple_of([FLOAT, FLOAT, FLOAT])
        if override == 'matrix_mult':
            # ``matrix.mult`` follows its SECOND operand: a matrix by a matrix
            # or a scalar is a matrix, a matrix by an array is an array. Which
            # one it is has to be KNOWN: an unknown or classless second operand
            # may be either at run time, and answering the matrix shape there
            # would hand the next read an element type of the wrong container
            base = self._arg_ty(args, keywords, 0, param_names)
            other = self._arg_ty(args, keywords, 1, param_names)
            if element_of(base) == UNKNOWN:
                return None
            if is_array(other):
                return array_of(element_of(base))
            if is_matrix(other) or other in SCALARS:
                return base
            return None
        return self._shape_override(override, args, keywords, param_names)

    def _record_key_widen(self, args: Sequence[ast.expr], keywords: Sequence[ast.keyword],
                          param_names: list[str] | None) -> None:
        """
        Record the conversion of the key a map call is handed.

        A typeless ``na`` key of a string-keyed map is the string na, the empty
        string: ``map.put(m, na, v)`` stores under ``""``, and ``map.get(m, na)``
        reads it back.

        :param args: The positional arguments, the map first and the key second
        :param keywords: The keyword arguments
        :param param_names: The callee's declared parameter order
        """
        key = _bound_arg(args, keywords, 1, param_names)
        if key is None:
            return
        base = self._arg_ty(args, keywords, 0, param_names)
        self._record_widen(key, WIDEN_STRING_NA if is_map(base) and key_of(base) == STR
                           and self._ty_of(key) == TYPELESS else None)

    def _merge_override(self, form: str, args: Sequence[ast.expr],
                        keywords: Sequence[ast.keyword],
                        param_names: list[str] | None) -> str | None:
        """
        Resolve a container operation that takes a SECOND container.

        ``array.concat(a, b)`` appends ``b``'s elements to ``a`` and hands
        ``a`` back, so ``a`` keeps its type only while ``b`` is an array whose
        elements fit ITS element type -- Pine takes an array of the same type
        there and nothing else. A second operand of another kind, of an
        element type that does not fit, or of a type this pass does not know
        may have put anything into ``a``: the call is reported, and ``a``'s
        binding is INVALIDATED, because the array is mutated in place and a
        later read through the old type would be a confident wrong answer
        about a value that is no longer there.

        :param form: ``merge_array``, ``merge_matrix`` or
                     ``merge_matrix_or_scalar``
        :param args: The positional arguments, in order
        :param keywords: The keyword arguments
        :param param_names: The callee's declared parameter order, when known
        :return: The receiver's type, UNKNOWN once it was invalidated, or None
                 when the receiver is not the container the form is for
        """
        putting = form.startswith('put_')
        put_kind = form[4:].partition(':')[0] if putting else ''
        if putting:
            kind = {'array': is_array, 'map': is_map,
                    'matrix': is_matrix, 'matrix_array': is_matrix}[put_kind]
        else:
            kind = is_array if form == 'merge_array' else is_matrix
        base = self._arg_ty(args, keywords, 0, param_names)
        if not kind(base):
            return None
        # ``array.set(a, i, v)`` puts its THIRD argument in: the form says which
        operand_at = int(form.partition(':')[2]) if putting else 1
        if putting and _bound_arg(args, keywords, operand_at, param_names) is None:
            # ``matrix.add_row(m)`` appends an empty row: nothing goes in
            return VOID
        other = self._arg_ty(args, keywords, operand_at, param_names)
        element = value_of(base) if put_kind == 'map' else element_of(base)
        if putting:
            # One element in: it fits when the container's element type takes
            # it (an int into ``array<float>``); a typeless na, a bare object
            # or a void value goes in unchecked, the way a declaration takes
            # them, while an UNKNOWN stays a report; a row or column goes in
            # as an array of fitting elements; a map's key has to fit its key
            # type as well
            unchecked = other != UNKNOWN and other in _NO_FIT_CHECK
            if put_kind == 'matrix_array':
                fits = unchecked or (is_array(other) and element_of(other) != UNKNOWN
                                     and _fits(element, element_of(other)))
            else:
                fits = unchecked or (other != UNKNOWN and _fits(element, other))
            if fits and put_kind == 'map':
                key = self._arg_ty(args, keywords, 1, param_names)
                fits = (key != UNKNOWN and key in _NO_FIT_CHECK) \
                    or (key != UNKNOWN and _fits(key_of(base), key))
                if fits:
                    self._record_key_widen(args, keywords, param_names)
                else:
                    operand_at, other = 1, key
        elif kind(other):
            fits = element_of(other) != UNKNOWN \
                and shape_conflict(element, element_of(other)) is None \
                and join(element, element_of(other)) == element
        elif form == 'merge_matrix_or_scalar' and other in NUMERIC:
            fits = join(element, other) == element
        else:
            fits = False
        operand = _bound_arg(args, keywords, operand_at, param_names)
        if operand is not None:
            self._record_widen(operand, _widen_for(put_kind if putting else form, element, other)
                               if fits else None)
        if fits:
            if putting:
                # ``map.put`` hands back what the key held before
                return value_of(base) if put_kind == 'map' else VOID
            return base
        receiver = _bound_arg(args, keywords, 0, param_names)
        if other == UNCHECKED:
            # What a missing library's value put in is not known, and the
            # library is reported at its import: the receiver holds an
            # UNCHECKED value from here on, and nothing is reported. The
            # container may hold what its type does not, as after a failed
            # merge, so the module's pins go the same way, on the library's
            # report
            if self._pins_suppressed is None and self._unchecked_reports:
                self._pins_suppressed = self._unchecked_reports[0]
            if isinstance(receiver, ast.Name):
                found = self._lookup(self._key(receiver))
                if found is not None:
                    found.ty = UNCHECKED
            return UNCHECKED
        where = operand if operand is not None else receiver
        assert where is not None
        nid = node_id(where)
        already = nid is not None and nid in self._shape_diags
        if already:
            # The operand is reported already, by whatever failed in it; the
            # merge's own diagnostic would only repeat that it is unknown
            unknown = self._unknown('unknown-value', where, render_ty(base))
        else:
            if nid is not None:
                self._shape_diags.add(nid)
            if other == UNKNOWN or (kind(other) and element_of(other) == UNKNOWN):
                unknown = self._unknown('unknown-value', where, render_ty(base))
                self._diag(
                    TYPE_OPERAND_UNKNOWN, (render_ty(base),), where,
                    unknown, fix='give the operand a known type')
            else:
                unknown = Unknown(reason='shape-mismatch',
                                  line=getattr(where, 'lineno', 0),
                                  col=getattr(where, 'col_offset', 0),
                                  detail=f'{render_ty(base)} vs {render_ty(other)}')
                self._diag(
                    TYPE_OPERAND_MISMATCH, (render_ty(base), render_ty(other)), where, unknown,
                    fix=f'pass {render_ty(base)}')
        # Every failed merge takes the pins away, reported here or before
        if self._pins_suppressed is None:
            self._pins_suppressed = self._diag_at(where) or self.table.diags[-1]
        if isinstance(receiver, ast.Name):
            found = self._lookup(self._key(receiver))
            if found is not None and found.ty != UNKNOWN:
                found.ty = UNKNOWN
                found.unknown = unknown
        return UNKNOWN

    def _diag_at(self, node: ast.AST) -> Diag | None:
        """The diagnostic already standing at a node's position, if any."""
        line, col = _line(node), _col(node)
        return next((diag for diag in self.table.diags
                     if diag.line == line and diag.col == col), None)

    def _suppress_pins(self, tree: ast.Module) -> None:
        """
        Take every overload pin away from a module whose containers cannot be trusted.

        A merge that failed put something into a container that its type
        does not hold, and invalidating the name it was passed under is not
        enough: ``alias = ai`` names the same list, a field or a parameter
        does too, and a ``var`` container read EARLIER in source order holds
        the mutated contents on the next bar, because the script runs again
        from the top. None of those aliases is tracked, so any type derived
        from a container downstream may be a confident wrong answer, and a
        pin built on it would drive the wrong overload. Without a pin the
        runtime dispatches on the values it actually sees, which is what it
        does today for every unpinned site. The program is reported either
        way -- the diagnostic is what marks it wrong.

        :param tree: The walked module, whose stamps are cleared in place
        """
        if self._pins_suppressed is None:
            return
        self.table.pins_suppressed = self._pins_suppressed
        for node in ast_walk.walk(tree):
            if isinstance(node, ast.Call):
                set_pin(node, None)
                set_pins(node, None)
                set_vector(node, None)
                lens = get_series_lens(node)
                if lens is not None:
                    # The per-instance channel is gone with the pins, so a window
                    # call some instance reads as series takes the series machine
                    set_series_len(node, any(lens.values()))
                    set_series_lens(node, None)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                set_varying(node, None)
        for site in self.table.calls:
            site.pin = None

    def _shape_override(self, override: str, args: Sequence[ast.expr],
                        keywords: Sequence[ast.keyword],
                        param_names: list[str] | None) -> str | None:
        """
        Resolve the forms that read ONE argument, shape or not.

        :param override: The form, ending in the argument position it reads
        :param args: The positional arguments, in order
        :param keywords: The keyword arguments
        :param param_names: The callee's declared parameter order, when known
        :return: The type, or None when the form has no answer here
        """
        if override.startswith('arg') and override[3:].isdigit():
            argument = _bound_arg(args, keywords, int(override[3:]), param_names)
            return UNKNOWN if argument is None else self._ty_of(argument)
        for form, read in _SHAPE_FORMS.items():
            if override.startswith(form) and override[len(form):].isdigit():
                ty = self._arg_ty(args, keywords, int(override[len(form):]), param_names)
                answer = read(ty)
                return None if answer in (UNKNOWN, OBJECT) else answer
        # Not a form at all: the entry IS the type, a whole shape included
        return override

    def _arg_ty(self, args: Sequence[ast.expr], keywords: Sequence[ast.keyword],
                index: int, param_names: list[str] | None) -> str:
        """
        The type of the argument bound to one declared position.

        :param args: The positional arguments, in order
        :param keywords: The keyword arguments
        :param index: Declared parameter position, 0-based
        :param param_names: The callee's declared parameter order, when known
        :return: Its type, UNKNOWN when the position is not filled
        """
        argument = _bound_arg(args, keywords, index, param_names)
        return UNKNOWN if argument is None else self._ty_of(argument)

    def _passed(self, args: Sequence[ast.expr], keywords: Sequence[ast.keyword],
                argc: int | None) -> list[str] | None:
        """
        The type of every argument a call passes, however it spelled them.

        :param args: The positional arguments, in order
        :param keywords: The keyword arguments
        :param argc: The argument count, None when an unpacking hides it
        :return: The types, or None when the call cannot be read
        """
        if argc is None:
            return None
        passed = [self._ty_of(a) for a in args]
        passed += [self._ty_of(k.value) for k in keywords if k.arg is not None]
        return passed

    def _user_call(self, node: ast.Call) -> str:
        """
        Result type of a call to a function this module defines or imports.

        A definition of this module wins, with its own shadowing rules. Only
        when there is none does the import map speak -- the imported callee is
        then typed from its DECLARED signature, never from this call site.

        Two shapes are answered before either: the plumbing an earlier pass
        emitted, which is not a call a script wrote at all, and a CONSTRUCTOR,
        which names a class rather than a function and so resolves through
        neither map.
        """
        name = dotted_name(node.func) or ''
        if name == '__sec_read__':
            return self._security_read(node)
        if name == '__ltf_unzip__':
            return self._ltf_unzip(node)
        if name == 'method_call':
            dispatched = self._method_call(node)
            return dispatched if dispatched is not None else self._unknown_method(node)
        if id(node) in self._factory_fields:
            # ``field(default_factory=...)`` as a UDT field's default: the
            # dataclass machinery builds it, the annotation types the field
            return OBJECT
        resolved = self._resolve_func(name, node)
        if resolved is None:
            constructed = self._constructor_call(name, node)
            if constructed is not None:
                return constructed
            invoked = self._method_of(node)
            if invoked is not None:
                return invoked
            pairs = _map_items(node)
            if pairs is not None and is_map(self._ty_of(pairs)):
                # What a ``for [key, value] in map`` iterates; the loop types
                # its two halves from the map (``_store_iteration``)
                return OBJECT
            imported = self._imported_call(node, name)
            if imported is not None:
                return imported
            # A module function shadows the builtin of the same name, so the
            # builtins are only consulted once the module has no such name
            builtin = BUILTIN_CALL_TYPES.get(name)
            if builtin is not None and isinstance(node.func, ast.Name):
                if name == 'inline_series':
                    self._history_pin(node)
                fallback = self._apply_override(
                    builtin, node.args, node.keywords, _call_arity(node))
                if fallback is not None:
                    return fallback
                self._node_diag(TYPE_UNKNOWN_CALL, (name,), node,
                                'unknown-call', name, fix=f"call '{name}' the way Pine spells it")
                return UNKNOWN
            # Nothing answers for the callee: not a definition, not a class,
            # not a method, not an import, not a builtin. That is the case
            # whatever becomes of the value, so it is told here, not by the
            # reader of the result
            self._node_diag(
                TYPE_UNKNOWN_CALLEE if name else TYPE_CALLEE_NOT_NAME, (name,) if name else (),
                node, 'unknown-call', name,
                fix='define it, import it or call a lib name')
            return UNKNOWN

        key, frame, shadowed = resolved
        if shadowed:
            self._diag(
                TYPE_REBOUND_DEFINED, (name,), node, self._unknown('rebound-name', node, name),
                fix=f"call '{name}' under a name nothing assigns to")
            return UNKNOWN
        is_group = key in self._overload_groups
        if is_group:
            # A group is per-signature already; the pin is what selects among
            # its implementations, so there is no context to instantiate --
            # but a call no implementation takes is an error before any pin
            if not self._ensure_group(key, frame, name, node) \
                    or not self._group_call_fits(key, name, node):
                self.table.calls.append(CallSite(
                    callee=name, line=_line(node), col=_col(node),
                    argc=_call_arity(node), ty=UNKNOWN, pin=None))
                return UNKNOWN
        pin = self._pin(node, is_group, self._impl_sigs(key) if is_group else None)
        if is_group:
            ty = self._generic_call(key, frame, node, node.args)
            if ty is None:
                ty = self._group_type(key, pin, node.args, node.keywords)
        else:
            ty = self._call_context(key, node, frame)
        self.table.calls.append(CallSite(
            callee=name, line=_line(node), col=_col(node),
            argc=_call_arity(node), ty=ty, pin=pin))
        return ty

    def _group_call_fits(self, key: str, name: str, node: ast.Call,
                         args: Sequence[ast.expr] | None = None) -> bool:
        """
        Whether some implementation of a user group takes a call's arguments.

        Each implementation is measured the way a plain definition is, a
        keyword bound to the parameter the dispatcher hands it to
        (``_runtime_keyword``); the call is an error only when NONE fits. An
        open-ended implementation or an unpacked argument is a shape this
        analysis does not describe, and is let through to the runtime dispatch.

        :param key: Scope-qualified id of the group
        :param name: The callee as written
        :param node: The call node
        :param args: The positional arguments, when they are not the node's
                     own (a method call binds the receiver first)
        :return: True when the call may run
        """
        positional = node.args if args is None else args
        if any(isinstance(arg, ast.Starred) for arg in node.args) \
                or any(keyword.arg is None for keyword in node.keywords):
            return True
        impls = self._defs.get(key, ())
        if not impls:
            return True
        declared = {param.arg for impl in impls for param in _every_param(impl)}
        renames = {keyword.arg: _runtime_keyword(keyword.arg, declared)
                   for keyword in node.keywords if keyword.arg is not None}
        for impl in impls:
            if impl.args.vararg is not None or impl.args.kwarg is not None:
                return True
            if self._call_params(impl, node, positional, report=False,
                                 renames=renames) is not None:
                return True
        self._bad_call(node, name, CALL_NO_OVERLOAD, (name,))
        return False

    def _constructor_call(self, name: str, node: ast.Call) -> str | None:
        """
        Type a call that builds an instance of a class.

        A UDT is constructed either directly (``SessionInfo(...)``, which is
        what a dataclass compiles to) or through the ``new`` classmethod Pine
        spells (``Settings.new(...)``, ``zigzag.Settings.new(...)``), and both
        evaluate to the object. Neither resolves through the function map: the
        callee is a CLASS, and a class is not one of the definitions the walk
        collected.

        :param name: The callee as written, dotted
        :param node: The call node
        :return: The object type it builds, or None when it builds none
        """
        parts = tuple(part for part in name.split('.') if part)
        if not parts:
            return None
        built = None
        if len(parts) > 1 and parts[-1] == 'new':
            built = self._class_named(parts[:-1], node)
        if built is None:
            built = self._class_named(parts, node)
        if built is None:
            return None
        if not self._constructor_fits(built, name, node):
            return UNKNOWN
        return object_ty(built)

    def _constructor_fits(self, cid: str, name: str, node: ast.Call) -> bool:
        """
        Whether a constructor call matches the class it builds.

        A UDT is a dataclass: its fields are the parameters, in declaration
        order, and the ones without a default have to be passed. What is
        passed has to fit what the field holds.

        :param cid: The class id
        :param name: The callee as written
        :param node: The call node
        :return: True when the call builds the object
        """
        if any(isinstance(arg, ast.Starred) for arg in node.args) \
                or any(keyword.arg is None for keyword in node.keywords):
            return True
        sig = self._class_sig(cid, node)
        if sig is None:
            return True
        fields = list(sig.fields)
        if len(node.args) > len(fields):
            self._bad_call(node, name, CONSTRUCTOR_FIELD_COUNT,
                           (sig.name, str(len(fields)), str(len(node.args))))
            return False
        bound = dict(zip(fields, node.args))
        for keyword in node.keywords:
            if keyword.arg not in sig.fields:
                self._bad_call(node, name, TYPE_NO_FIELD, (sig.name, keyword.arg))
                return False
            if keyword.arg in bound:
                self._bad_call(node, name, CALL_ARGUMENT_TWICE, (keyword.arg, sig.name))
                return False
            bound[keyword.arg] = keyword.value
        for index, field_name in enumerate(fields):
            passed = bound.get(field_name)
            if passed is None:
                if index < sig.required:
                    self._bad_call(node, name, CONSTRUCTOR_MISSING_FIELD, (sig.name, field_name))
                    return False
                continue
            declared = sig.fields[field_name]
            given = self._ty_of(passed)
            if declared != UNKNOWN and given not in _NO_FIT_CHECK and not _fits(declared, given):
                self._bad_call(node, name, CONSTRUCTOR_FIELD_TYPE,
                               (f'{sig.name}.{field_name}', render_ty(declared), render_ty(given)))
                return False
            if given == TYPELESS:
                # A typeless na passed for a field is the na of what the field holds
                self._record_widen(passed, _na_widen(declared))
        return True

    def _class_named(self, parts: tuple[str, ...], node: ast.AST) -> str | None:
        """
        The class a dotted path names.

        The module's own classes are known outright. An imported one is
        resolved through the same interface the imported CALLS go through, so
        ``zigzag.Settings`` is answered by the library's published classes --
        and answered with the library's own class id, which is what keeps two
        libraries' same-named types apart. A qualified spelling is answered by
        that interface or not at all: its leaf never stands for a class of
        this module. A value bound under the head's name shadows every class
        behind it.

        :param parts: The dotted path, split
        :param node: The node the question is asked for, for the cycle diagnostic
        :return: The class id, or None when the path names no class
        """
        if not parts or self._lookup(parts[0]) is not None:
            # A value of that name stands in front of the class: ``Pivot(1)``
            # under a parameter ``Pivot`` calls the value, ``bogus.Pivot.new``
            # reads a field of it
            return None
        cid = self._class_behind(parts, node)
        if cid is not None:
            # The path that reached the class is how this module names it in
            # value position, which the na of the class is built with
            self._class_spellings.setdefault(cid, '.'.join(parts))
        return cid

    def _class_behind(self, parts: tuple[str, ...], node: ast.AST) -> str | None:
        """
        The class a dotted path names, the shadowing value already ruled out.

        :param parts: The dotted path, split, its head bound to no value
        :param node: The node the question is asked for, for the cycle diagnostic
        :return: The class id, or None when the path names no class
        """
        leaf = parts[-1]
        if len(parts) == 1:
            own = self._classes.get(leaf)
            if own == UNCHECKED:
                # The class of a missing library is no class this pass knows
                return None
            if own is not None:
                return own
            # ``from lib.m import Settings`` binds the class itself
            binding = self._imports.get(leaf)
            if binding is None or not binding.attrs or leaf in self._multi_imports \
                    or self._nearer_binding(leaf):
                return None
            interface = self._interface_of(binding.module, binding.attrs[:-1], node)
            if interface is None:
                return None
            bound = interface.classes.get(binding.attrs[-1])
            return None if bound is None else bound.id
        binding = self._imports.get(parts[0])
        if binding is None or parts[0] in self._multi_imports \
                or self._nearer_binding(parts[0]):
            return None
        interface = self._interface_of(binding.module, binding.attrs + parts[1:-1], node)
        if interface is None:
            return None
        found = interface.classes.get(leaf)
        return None if found is None else found.id

    def _hides_module_name(self, name: str) -> bool:
        """
        Whether a scope the walk stands in binds a name, hiding the module's.

        The spelling of a class is valid at the module's top level, and a
        function that binds its head -- a parameter, a local assigned anywhere
        in the body -- or a class body that bound it as a field before reads
        its own value under it instead.

        :param name: The head of a class's spelling
        :return: True when the name does not reach the module here
        """
        return any(name in frame.names or name in frame.local_names
                   for frame in self._frames[1:])

    def _na_spelling(self, kind: str) -> str | None:
        """
        How this module spells the class whose na a conversion builds.

        :param kind: An object type, or the conversion into the na of a container
                     (``CONTAINER_NA_WIDENS``)
        :return: The spelling, valid at the module's top level, or None where the
                 module spells the class nowhere
        """
        cid = class_of(kind)
        if cid is not None:
            return self._class_spelling(cid)
        if kind == WIDEN_ARRAY_NA:
            return 'list'
        if kind == WIDEN_MAP_NA:
            return 'dict'
        return self._type_imports.get('Matrix')

    def _class_spelling(self, cid: str) -> str | None:
        """
        How this module spells a class in value position, for the na of it.

        A typeless ``na`` that goes where an object of the class goes becomes
        ``lib.na(<class>)``, and the class has to be named where the value
        stands. The module's own class is its bare name; an imported one is
        the path an annotation or a constructor reached it by
        (``chr.SessionTimeRange``); a lib class is the name a ``pynecore.types``
        import binds it to. A class this module spells nowhere has no na this
        module can build, and the typeless na stays.

        :param cid: The class id
        :return: The spelling, valid at the module's top level, or None
        """
        spelled = self._class_spellings.get(cid)
        if spelled is not None:
            return spelled
        module, _, name = cid.rpartition(CLASS_SEP)
        return self._type_imports.get(name) if module == LIB_MODULE else None

    def _method_call(self, node: ast.Call) -> str | None:
        """
        Type a ``method_call(name, obj, ...)`` the method transform emitted.

        The receiver's class is what selects the implementation at run time,
        and now the receiver's TYPE carries it: an ``array<int>`` sends
        ``'get'`` to ``array.get`` and answers int, a ``Box`` sends
        ``'get_top'`` to ``box.get_top``, and a UDT sends the name to the
        library export the runtime's search reaches. The receiver decides,
        exactly as the runtime's own dispatch does -- and in its order, which
        puts the BUILTIN namespace the receiver's shape reaches ahead of
        everything a script declared (``core/pine_method.method_call`` calls
        ``_get_builtin_method`` first, in both of its branches).

        Two shapes reach here. The compiled form spells a LOCAL method by the
        function itself (``method_call(bump, x, 1)``), and a builtin or a
        library one by its name (``method_call('get', a, 0)``); a name reaches
        a user method only through a library's ``Exported`` proxy.

        Where the receiver's class is not known the old rule still stands: the
        answer is claimed only where every builtin namespace the name could
        reach agrees on it, and only while no user function of that name is in
        scope to shadow them.

        :param node: The ``method_call`` node
        :return: The type the call evaluates to, or None
        """
        if len(node.args) < 2:
            return None
        selector, receiver = node.args[0], node.args[1]
        args = node.args[1:]
        if self._ty_of(selector) == UNCHECKED:
            # A method a missing library provides: what it returns is the
            # library's business
            return UNCHECKED
        if isinstance(selector, (ast.Name, ast.Attribute)):
            return self._named_method(selector, node, args)
        if not isinstance(selector, ast.Constant) or not isinstance(selector.value, str):
            return None
        name = selector.value
        receiver_ty = self._ty_of(receiver)
        if receiver_ty == UNCHECKED:
            # Whatever a value of a missing library answers the name with
            return UNCHECKED
        namespace = namespace_of(receiver_ty)
        if namespace is not None and f'{namespace}.{name}' in lib_types():
            # The builtin the receiver's shape reaches, which the runtime
            # resolves BEFORE anything a script declared: a user method
            # annotated with the BUILTIN class itself does not displace it
            return self._builtin_method(f'{namespace}.{name}', node, args)
        cid = class_of(receiver_ty)
        if cid is not None:
            # No other builtin namespace is ever asked for an object of a known
            # class: ``_get_builtin_method`` answers only from the receiver's own
            return self._method_result(cid, name, node, args)
        if _reaches_library_methods(receiver_ty, name):
            # The caller's own globals are asked before the libraries it
            # imports, and what this module stores under the name may be the
            # proxy of its own export
            own = self._own_export(name, node)
            if own is not None:
                return self._own_export_result(own[0], own[1], name, node, args)
        if self._resolve_func(name, node) is not None:
            return None
        if _reaches_library_methods(receiver_ty, name):
            published = self._library_method(name, node)
            if published is not None:
                return self._published_result(published, name, node, args, by_name=True)
            if self._missing_method(name):
                # A missing library the search reaches may be the one that answers
                return UNCHECKED
        returns: list[str] = []
        for candidate in METHOD_NAMESPACES:
            entry = lib_types().get(f'{candidate}.{name}')
            if entry is None:
                continue
            if entry['kind'] != 'function':
                return None
            returns.append(entry['ret'])
        if not returns:
            return None
        agreed = overload_result(returns)
        return None if agreed == UNKNOWN else agreed

    def _builtin_method(self, callee: str, node: ast.Call, args: Sequence[ast.expr]) -> str:
        """
        Type a builtin reached through the method spelling, held to its shape.

        ``method_call('get', a, 0)`` IS ``array.get(a, 0)``: the receiver is
        the first argument, and the call has to meet the registry's shape the
        way the direct spelling does.

        :param callee: The registry key the receiver's namespace reaches
        :param node: The ``method_call`` node
        :param args: The receiver and the arguments after it
        :return: The type the call evaluates to
        """
        entry = lib_types().get(callee)
        if isinstance(entry, dict) and not self._lib_call_fits(callee, entry, node, args):
            return UNKNOWN
        ty = self._lib_call_type(callee, args, node.keywords, _arity(args, node.keywords))
        if isinstance(entry, dict):
            self._record_lib_na_args(callee, entry, args, node.keywords)
        return ty

    def _named_method(self, selector: ast.expr, node: ast.Call,
                      args: Sequence[ast.expr]) -> str | None:
        """
        Type a ``method_call(<the method itself>, obj, ...)``.

        Naming the function does NOT make it the one that runs: the runtime
        tries ``_get_builtin_method(method.__name__, var)`` first and only
        calls the function it was handed when the receiver's shape reaches no
        builtin of that name (see ``core/pine_method.method_call``). So a user
        method called ``delete`` on a ``Box`` receiver is ``box.delete``.

        Past that check the function IS the answer -- ``_bound_method(method)``
        calls the one it was handed, whatever the receiver's class declares --
        so what is typed here is the definition the name resolves to, in this
        module or in the one that exports it, and never a search over the
        receiver's other methods.

        The name a builtin is looked up by is the FUNCTION's own, which is the
        spelling's leaf wherever a script can write it down.

        :param selector: The expression naming the method function
        :param node: The ``method_call`` node
        :param args: The receiver and the arguments after it
        :return: The type the call evaluates to, or None
        """
        spelled = dotted_name(selector)
        if spelled is None:
            return None
        imported = self._imported_selector(spelled)
        name = spelled.rpartition('.')[2] if imported is None else imported[1][-1]
        receiver_ty = self._ty_of(args[0]) if args else UNKNOWN
        namespace = namespace_of(receiver_ty)
        if namespace is not None and f'{namespace}.{name}' in lib_types():
            # The builtin takes none of a closure-converted method's captures,
            # which the closure pass threaded right after the receiver: the
            # runtime drops them the same way (``pine_method.method_call``)
            captures: tuple[str, ...] = getattr(node, 'pyne_closure_args', ())
            if captures:
                args = [args[0], *args[1 + len(captures):]]
            return self._builtin_method(f'{namespace}.{name}', node, args)
        resolved = self._resolve_func(spelled, node)
        if resolved is None:
            if imported is None:
                return None
            binding, path = imported
            return self._imported_method(binding, path, node, args)
        key, frame, shadowed = resolved
        if shadowed:
            self._diag(
                TYPE_REBOUND_DEFINED, (spelled,), node,
                self._unknown('rebound-name', node, spelled),
                fix=f"call '{spelled}' under a name nothing assigns to")
            return UNKNOWN
        if key in self._overload_groups:
            # A group is per-signature already: the receiver and the arguments
            # select the implementation the way the direct spelling's pin
            # does, and the pin is stamped on the ``method_call`` node the same
            # way: its anchor hands it to the call site's dispatch entry, which
            # binds the group with it (``core/pine_method``). Without it the
            # method spelling would select from the VALUES, and take the float
            # implementation for an int-typed fractional argument
            if not self._ensure_group(key, frame, spelled, node, args) \
                    or not self._group_call_fits(key, name, node, args):
                self._record_pin(node, None, settled=True)
                return UNKNOWN
            pin = self._method_pin(node, args, self._impl_sigs(key), False)
            ty = self._generic_call(key, frame, node, args)
            return self._group_type(key, pin, args, node.keywords) if ty is None else ty
        # The method handed over as a function is the one the call site's dispatch
        # entry binds, so the instance vector stamped here configures it
        # (``core/pine_method``)
        return self._call_context(key, node, frame, args)

    def _method_pin(self, node: ast.Call, args: Sequence[ast.expr],
                    impls: Sequence[ImplSig], by_name: bool) -> str | None:
        """
        Stamp the pin of a ``method_call`` site that reaches an overload group.

        It is pinned the way a direct call is, by the index of the
        implementation its static types decide (``_decided_pin``), whether
        the method is handed over as a function or found by NAME: the dispatch
        entry hands an indexed pin, and no other, to the export it finds
        (``core/pine_method``).

        :param node: The ``method_call`` node
        :param args: The receiver and the arguments after it
        :param impls: The group's implementations, in declaration order
        :param by_name: Whether the call finds the group by its name
        :return: The pin this context justified, or None
        """
        shapes = self._shapes(args)
        kw_shapes = self._keyword_shapes(node.keywords)
        if shapes is None or kw_shapes is None:
            return self._record_pin(node, None, settled=True)
        return self._decided_pin(node, impls, shapes, by_name, kw_shapes,
                                 [self._qual(a) for a in args],
                                 self._keyword_quals(node.keywords))

    def _by_name_pin(self, node: ast.Call, args: Sequence[ast.expr],
                     impls: Sequence[ImplSig]) -> str | None:
        """
        The pin of a ``method_call`` site that reaches another module's group or its own export.

        Its dispatch entry selects from the values unless the site carries an
        indexed pin: it is stamped with the one its static types decide
        (``_method_pin``), and only on a ``method_call`` node, the one whose
        anchor hands the pin over.

        :param node: The call node
        :param args: The receiver and the arguments after it
        :param impls: The group's implementations, in declaration order
        :return: The indexed pin this context justified, or None
        """
        if dotted_name(node.func) != 'method_call':
            return None
        return self._method_pin(node, args, impls, True)

    def _unknown_method(self, node: ast.Call) -> str:
        """
        Report a ``method_call`` that reaches no method, naming the METHOD.

        The plumbing itself is always there; what is missing is a method of
        the receiver, and that is what the message has to say. A receiver of
        unknown type says nothing new -- its own UNKNOWN carries the
        provenance -- while one whose class was lost upstream is told where
        the fix has to go, like a field read on it.

        :param node: The ``method_call`` node
        :return: UNKNOWN
        """
        if len(node.args) < 2:
            self._node_diag(METHOD_CALL_SHAPE, (), node, 'bad-call',
                            'method_call', fix="spell it 'method_call(method, receiver, ...)'")
            return UNKNOWN
        selector, receiver = node.args[0], node.args[1]
        if isinstance(selector, ast.Constant) and isinstance(selector.value, str):
            spelled = selector.value
        else:
            spelled = dotted_name(selector) or ast.unparse(selector)
        receiver_ty = self._ty_of(receiver)
        if receiver_ty == UNKNOWN:
            return UNKNOWN
        if receiver_ty == UNCHECKED:
            return UNCHECKED
        if receiver_ty == OBJECT:
            self._node_diag(
                TYPE_UNKNOWN_CLASS_METHOD,
                (dotted_name(receiver) or ast.unparse(receiver), spelled), node,
                'unknown-class', spelled,
                fix='annotate the receiver with the type it holds')
            return UNKNOWN
        cid = class_of(receiver_ty)
        if isinstance(selector, ast.Constant) and cid is not None \
                and self._declares_method(cid, spelled, node):
            self._node_diag(
                TYPE_METHOD_NOT_EXPORTED, (spelled, render_ty(receiver_ty)), node,
                'unknown-method', spelled,
                fix=f"pass the method itself: 'method_call({spelled}, ...)'")
            return UNKNOWN
        self._node_diag(
            TYPE_METHOD_NOT_FOUND, (spelled, render_ty(receiver_ty)), node,
            'unknown-method', spelled,
            fix=f"declare '{spelled}' on the receiver's class, or call a method its shape has")
        return UNKNOWN

    def _declares_method(self, cid: str, name: str, node: ast.AST) -> bool:
        """
        Whether a module within reach declares a ``@method`` of that name on a class.

        :param cid: The class id
        :param name: The method name
        :param node: The node the question is asked for, for the cycle diagnostic
        :return: True when this module, the class's own one or an import declares one
        """
        if name in self._class_methods.get(cid, ()):
            return True
        sig = self._class_sig(cid, node)
        if sig is not None and name in sig.methods:
            return True
        for _, binding in self._import_sources():
            # ``import m`` names the module itself, ``from m import x`` a name in it
            for hops in dict.fromkeys((binding.attrs, binding.attrs[:-1])):
                interface = self._interface_of(binding.module, hops, node)
                if interface is not None and name in interface.extensions.get(cid, {}):
                    return True
        return False

    def _imported_selector(self, spelled: str) -> tuple[_Import, tuple[str, ...]] | None:
        """
        The import a named selector comes from, and the path to it inside it.

        An alias is another NAME for a function, not another function: the
        runtime looks the builtin up by ``method.__name__``, which is the name
        the declaring module gave it, so ``from ext import delete as erase``
        still runs ``box.delete`` on a box. The last segment of the path is
        that declared name.

        A name the module also assigns to, or one two imports bind, holds
        something else by the time the call runs -- the same reason a plain
        call through it is unknowable.

        :param spelled: The selector as the call spells it, dotted
        :return: (the import binding, the path inside it), or None when the
                 selector is not a usable imported name
        """
        head, _, rest = spelled.partition('.')
        binding = self._imports.get(head)
        if binding is None or head in self._multi_imports \
                or self._import_rebound(head) or self._nearer_binding(head):
            return None
        path = binding.attrs + tuple(part for part in rest.split('.') if part)
        return None if not path else (binding, path)

    def _imported_method(self, binding: _Import, path: tuple[str, ...],
                         node: ast.Call, args: Sequence[ast.expr]) -> str | None:
        """
        Type a named method the call site reached through an import.

        The function handed to ``method_call`` is the one that runs, and one
        an import binds is no different: it is typed from what its module
        publishes, exactly as a direct call to it would be.

        :param binding: The import the selector comes from
        :param path: The path to the function inside that import
        :param node: The ``method_call`` node, for the dependency it creates
        :param args: The receiver and the arguments after it
        :return: The type the call evaluates to, or None
        """
        interface = self._interface_of(binding.module, path[:-1], node)
        if interface is None:
            return None
        sig = interface.exports.get(path[-1])
        if sig is None:
            return None
        return self._published_result(sig, path[-1], node, args)

    def _method_of(self, node: ast.Call) -> str | None:
        """
        Type an ``obj.method(...)`` call on a receiver whose class is known.

        :param node: The call node
        :return: The type the call evaluates to, or None when this is not one
        """
        func = node.func
        if not isinstance(func, ast.Attribute):
            return None
        receiver = self._ty_of(func.value)
        if receiver == UNCHECKED:
            return UNCHECKED
        if receiver == PINE_LOOP:
            return self._loop_step(node, func)
        cid = class_of(receiver)
        if cid is None:
            return None
        return self._method_result(cid, func.attr, node, [func.value] + list(node.args))

    def _missing_method(self, name: str) -> bool:
        """
        Whether a library that cannot be found may hold the method a name calls.

        The runtime searches the libraries among the caller's globals, the ones
        named ``lib.*``, and the global of the method's own name
        (``_library_method``), so a missing library any of those is could be the
        one that answers.

        :param name: The method name
        :return: True when no answer can be ruled out
        """
        if not self._unchecked:
            return False
        for bound, binding in self._import_sources():
            if bound in self._unchecked and (
                    bound in (name, name + '__ren__')
                    or '.'.join((binding.module,) + binding.attrs).startswith('lib.')):
                return True
        return False

    def _class_sig(self, cid: str, node: ast.AST) -> ClassSig | None:
        """
        What a class id declares, loading the module that declares it if needed.

        An interface installs the classes IT declares, and a value's class does
        not have to be one of them: a wrapper exporting ``get() -> base.Pivot``
        hands out a class of a module the caller never names, and reading a
        field of it needs that module's own interface. The class id carries
        where to find it -- its module half is the declaring module's source
        path -- and the load goes through the same machinery an import does, so
        the dependency is recorded and the cycle guard applies.

        :param cid: The class id
        :param node: The node the class is wanted for
        :return: The class signature, or None when it cannot be had
        """
        sig = self._class_sigs.get(cid)
        if sig is not None:
            return sig
        source = cid.rpartition(CLASS_SEP)[0]
        if not source or source == LIB_MODULE:
            # The lib's own classes are the one family whose module key is not
            # a path; they are loaded from the registry up front
            return None
        interface = self._interface_at(source, source, node)
        if interface is None:
            return None
        for published in interface.classes.values():
            self._class_sigs.setdefault(published.id, published)
        return self._class_sigs.get(cid)

    def _method_result(self, cid: str, name: str, node: ast.Call,
                       args: Sequence[ast.expr]) -> str | None:
        """
        Type one call to a method of a known class, spelled by its name.

        The runtime's own search (``core/pine_method.method_call``), past the
        receiver's builtin namespace: the receiver object answers first, with a
        field or with what ``@udt`` gives every class, and the exports only
        after it. Of those, the module that DECLARES the receiver's class comes
        first, whatever it is named, and then the caller's globals and the
        ``lib.*`` libraries among them -- the search a receiver without a class
        gets too (``_library_method``). A library may declare a method on
        another library's UDT, so the search does not stop at the class's own
        module.

        Only an ``Exported`` proxy answers a name, so a ``@method`` is reached
        this way only where its module exports it. A compiled script spells a
        call to its own method by the function itself; a plain ``@method``
        called by name ends in "No such method", whether this module, the
        class's own one or a library declares it.

        :param cid: The receiver's class id
        :param name: The method name
        :param node: The call node, for its keywords and its position
        :param args: The receiver followed by the arguments after it
        :return: The type the call evaluates to, or None when there is none
        """
        member = self._member_result(cid, name, node, args)
        if member is not None:
            return member
        sig = self._class_sig(cid, node)
        source = cid.rpartition(CLASS_SEP)[0]
        builtin = not source or source == LIB_MODULE
        if sig is None or name.startswith('_') or name in sig.fields \
                or (not builtin and name in _UDT_ATTRS):
            # The receiver's own attribute, which the runtime calls before it
            # looks for an export at all
            return None
        home = None
        if not builtin and cid not in self.table.class_sigs:
            # This module's own globals are the caller's, which the search
            # asks next anyway; a builtin class's module exports nothing
            home = self._interface_at(source, source, node)
            if home is None:
                return None
        if home is None or name not in home.proxies:
            # A library exports methods on the classes of another module too
            own = self._own_export(name, node)
            if own is not None:
                return self._own_export_result(own[0], own[1], name, node, args)
        published = self._library_method(name, node, home)
        if published is None:
            # A missing library the search reaches may be the one that answers
            return UNCHECKED if self._missing_method(name) else None
        return self._published_result(published, name, node, args, by_name=True)

    def _own_export(self, name: str, node: ast.Call) -> tuple[str, int] | None:
        """
        The definition this module's own ``Exported`` proxy of a name holds.

        A library calling one of its own exported methods by name on an object
        of its own class: the module that declares the class is the first one
        the runtime asks, and what it holds under the name is the proxy, bound
        to the ``@export`` definition of that name. A receiver of no class --
        an array, a map, a matrix, a scalar -- reaches the same proxy, as the
        caller's global of the name, before any library the caller imports,
        and so does an object of another module's class that exports no such
        method itself.
        The answer is claimed only where nothing but a proxy is stored under
        the name at module scope (an overloaded export has one per signature)
        and the name resolves, from the call, to definitions that are all
        exported.

        :param name: The method name
        :param node: The ``method_call`` node
        :return: (scope-qualified id of the definition, its declaring frame
                 index), or None
        """
        if name not in self._own_proxies:
            return None
        resolved = self._resolve_func(name, node)
        if resolved is None:
            return None
        key, frame, shadowed = resolved
        definitions = self._defs.get(key)
        if shadowed or not frame or not definitions \
                or not all(_is_exported(definition) for definition in definitions):
            return None
        return key, frame

    def _own_export_result(self, key: str, frame: int, name: str, node: ast.Call,
                           args: Sequence[ast.expr]) -> str:
        """
        Type a call by name to an export of this module.

        A method spelled by name is never pinned (the runtime selects from the
        values), so a group answers the way a published one does: from the
        implementations its arguments, read as values, can run
        (``_group_result``), and otherwise only where the implementations the
        receiver can reach agree on the return. A single definition is typed in
        the context the call describes, outside the per-instance channel, which
        a call by name hands nothing through, with each keyword bound to the
        parameter the proxy hands it to (``_runtime_keyword``,
        ``core/pine_method._adapt_exported_kwargs``).

        :param key: Scope-qualified id of the definition
        :param frame: Index of the frame whose scope declares it
        :param name: The method name
        :param node: The call node, for its keywords and position
        :param args: The receiver followed by the arguments after it
        :return: The type the call evaluates to
        """
        if key in self._overload_groups:
            self._ensure_group(key, frame, name, node, args, by_name=True)
            if not self._group_call_fits(key, name, node, args):
                return UNKNOWN
            impls = self._impl_sigs(key)
            settled = self._group_result(impls, self._by_name_pin(node, args, impls),
                                         args, node.keywords)
            if settled is not None:
                return settled
            receiver = self._ty_of(args[0]) if args else UNKNOWN
            return overload_result([impl.ret for impl in impls
                                    if _takes_receiver(impl, receiver)])
        definitions = self._defs.get(key, ())
        declared = {param.arg for param in _every_param(definitions[-1])} if definitions else set()
        renames = {keyword.arg: _runtime_keyword(keyword.arg, declared)
                   for keyword in node.keywords if keyword.arg is not None}
        return self._call_context(key, node, frame, args, record=False, renames=renames)

    def _member_result(self, cid: str, name: str, node: ast.Call,
                       args: Sequence[ast.expr]) -> str | None:
        """
        Type a call to a method its class declares in its own body.

        Such a method is an attribute of the receiver, which the runtime asks
        before anything else, the ``method_call`` search by name included. One
        of this module's classes is typed in the context the call describes,
        like any call to a definition; another module's through the signature
        it publishes.

        A ``method_call`` by name binds the method in its dispatch entry, which
        hands no instance vector over, so such a site takes no part in the
        per-instance channel (see ``_call_context``).

        :param cid: The receiver's class id
        :param name: The method name
        :param node: The call node
        :param args: The receiver followed by the arguments after it
        :return: The type the call evaluates to, or None when the class
                 declares no such method
        """
        own = self._members.get(cid, {}).get(name)
        if own is not None:
            key, scope = own
            for frame in range(len(self._frames) - 1, -1, -1):
                if self._frames[frame].scope == scope:
                    return self._call_context(key, node, frame, args,
                                              record=dotted_name(node.func) != 'method_call')
            return None
        sig = self._class_sig(cid, node)
        published = None if sig is None else sig.members.get(name)
        if published is None:
            return None
        return self._published_result(published, name, node, args)

    def _published_result(self, sig: ExportSig, name: str, node: ast.Call,
                          args: Sequence[ast.expr], by_name: bool = False) -> str:
        """
        Type a call to a method another module publishes.

        The receiver is the first positional argument of the published
        signature, and the call is held to that signature the way any call
        into another module is; the declared return is the answer only
        where the parameters are annotated. A method spelled by name is never
        pinned (the runtime selects from the values), so a group answers from
        the implementations its arguments, read as values, can run
        (``_group_result``), and otherwise only where the implementations the
        receiver can reach agree on the return: the selector checks an object
        against the class its parameter declares, so a receiver of a known
        class is taken only by the implementations declaring that class, or
        none.

        :param sig: The published signature
        :param name: The method name
        :param node: The call node, for its keywords and position
        :param args: The receiver followed by the arguments after it
        :param by_name: Whether the call found the export by its name, through
                        its ``Exported`` proxy
        :return: The type the call evaluates to
        """
        if not self._export_call_fits(node, name, sig, args, by_name):
            return UNKNOWN
        if sig.kind == 'group':
            settled = self._group_result(sig.impls, self._by_name_pin(node, args, sig.impls),
                                         args, node.keywords)
            if settled is not None:
                return settled
            receiver = self._ty_of(args[0]) if args else UNKNOWN
            return overload_result([impl.ret for impl in sig.impls
                                    if _takes_receiver(impl, receiver)])
        return sig.ret if sig.annotated else UNKNOWN

    def _library_method(self, name: str, node: ast.Call,
                        home: ModuleInterface | None = None) -> ExportSig | None:
        """
        The library export a method called by name reaches.

        The runtime's own search (``core/pine_method.method_call``), in its order:
        the module that declares the receiver's class, when it has one, then the
        caller's global of that name, then every library module among the
        caller's globals -- the ones named ``lib.*`` -- in the order they are
        bound, and the whole search once more under PyneComp's ``__ren__``
        spelling. Only the last step asks for a module's name. Only an
        ``Exported`` proxy answers any of them (``ModuleInterface.proxies``); a
        plain function, a module object or a merged namespace bound under the
        name is passed by, and a merged namespace answers only what it took over
        from its library.

        A global bound more than once holds whatever was stored last, so the
        search cannot be followed past one -- nor past a value the module stores
        under the name itself, its own proxy included, or a ``def`` of the name,
        which is a store like any other; a library that cannot be read could
        hold the answer, so the search cannot be followed past that either.

        :param name: The method name
        :param node: The ``method_call`` node, for the dependencies it creates
        :param home: The interface of the module that declares the receiver's
                     class, when that is another module
        :return: The published signature, or None when no import answers or the
                 answer cannot be known
        """
        sources = self._import_sources()
        for lookup in (name, name + '__ren__'):
            if home is not None and lookup in home.proxies:
                return home.exports.get(lookup)
            if lookup in self._multi_imports or self._import_rebound(lookup) \
                    or (lookup in self._module_def_positions
                        and (lookup in self._imports or lookup in self._shadowed)):
                return None
            for bound, binding in sources:
                if bound != lookup or bound in self._shadowed:
                    continue
                if not binding.attrs:
                    continue
                if self._interface_of(binding.module, binding.attrs, node) is not None:
                    # ``from pkg import mod`` binds a module object
                    continue
                owner = self._interface_of(binding.module, binding.attrs[:-1], node)
                if owner is None:
                    return None
                if binding.attrs[-1] in owner.proxies:
                    return owner.exports.get(binding.attrs[-1])
            for bound, binding in sources:
                if bound in self._multi_imports or self._import_rebound(bound) \
                        or bound in self._module_def_positions:
                    # What was stored last stands where the name was first stored,
                    # so it may be the library this scan reaches first
                    return None
                if not '.'.join((binding.module,) + binding.attrs).startswith('lib.'):
                    continue
                interface = self._interface_of(binding.module, binding.attrs, node)
                if interface is None:
                    if binding.attrs and self._interface_of(
                            binding.module, binding.attrs[:-1], node) is not None:
                        # ``from m import helper`` binds a name, not a module
                        continue
                    return None
                if lookup not in interface.proxies:
                    continue
                if bound in self._shadowed and lookup not in (
                        interface.all if interface.all is not None
                        else [n for n in interface.exports if not n.startswith('_')]):
                    continue
                return interface.exports.get(lookup)
        return None

    def _import_sources(self) -> list[tuple[str, _Import]]:
        """
        Every import of this module, with the name it binds, once each.

        The NAME matters as much as the module: what an import puts in the
        caller's globals is either the module object or a single name out of
        it, and the runtime's method search treats the two differently.

        A namespace merged over a builtin one (``shadowed_namespace``) is an
        import like any other -- what it wraps is the module whose methods
        matter here.

        The order is the one the runtime's search walks the globals in: a name
        takes its place at its FIRST store, which a rebinding never moves, and
        which an assignment or a ``def`` above the import moves up.

        :return: (the name it binds, what it names), in the order of the globals
        """
        out: list[tuple[str, _Import]] = []
        seen: set[tuple[str, str, tuple[str, ...]]] = set()
        for name, binding in list(self._imports.items()) + \
                [(name, shadow.source) for name, shadow in self._shadowed.items()]:
            key = (name, binding.module, binding.attrs)
            if key in seen:
                continue
            seen.add(key)
            out.append((name, binding))

        def first_store(source: tuple[str, _Import]) -> tuple[int, int]:
            stores = [position for position, _ in self._module_rebinds.get(source[0], ())] \
                + self._module_def_positions.get(source[0], [])
            return min(stores) if stores else (0, 0)

        return sorted(out, key=first_store)

    def _security_read(self, node: ast.Call) -> str:
        """
        Type a ``__sec_read__('id', default)`` the security transform emitted.

        What the read yields is what the matching ``__sec_write__('id', expr)``
        put there, so the write's expression IS the type -- the two halves are
        one expression the pass split in two, and reading them apart is what
        left every security-fed variable untyped. The DEFAULT joins in as a
        second possible value, except where it is the interned typeless ``na``,
        or a tuple of nothing else: that one says "no value on this bar" and has
        no type to contribute. Its width is the unpack target's, which may name
        fewer values than the write gives.

        The write's node is read, not a type recorded when it was walked, so
        the answer improves on its own if a re-walk widens the expression.
        What it does need is for the write to have been walked already, which
        the emitted form guarantees: the transform puts the guarded write
        above the read of the same id, in the same body.

        A lower-timeframe read -- the one whose default is the empty intrabar
        list -- gives one array per written value: an array of the write's
        type, or for a tuple a tuple of arrays, one per column. That is the
        value the unpack sees, after ``__ltf_unzip__`` transposed the intrabar
        rows, and the empty default adds nothing to it.

        :param node: The ``__sec_read__`` call node
        :return: The type the read evaluates to
        """
        sec_id = node.args[0] if node.args else None
        default = node.args[1] if len(node.args) > 1 else None
        lower_tf = isinstance(default, ast.List) and not default.elts
        parts: list[str] = []
        if isinstance(sec_id, ast.Constant) and isinstance(sec_id.value, str):
            parts += [self._ty_of(written)
                      for written in self._sec_writes.get(sec_id.value, ())]
        if lower_tf:
            return _lower_tf_type(parts)
        if default is not None and not _typeless_default(default):
            parts.append(self._ty_of(default))
        result = UNKNOWN
        if parts:
            result = parts[0]
            for ty in parts[1:]:
                result = join(result, ty)
        if default is not None:
            # The typeless na the read falls back to -- one per position of a
            # tuple -- is the na of what the write puts there, the way the
            # declared variable the read lands in would type it
            for value, path in _typeless_nas(default, self._ty_of(default)):
                self._record_widen(value, _na_widen(_element_at(result, path)))
        return result

    def _ltf_unzip(self, node: ast.Call) -> str:
        """
        Type an ``__ltf_unzip__(read, n)`` the security transform emitted.

        The read already has the column-major type (see ``_security_read``);
        the unzip keeps its leading ``n`` columns.

        :param node: The ``__ltf_unzip__`` call node
        :return: The tuple of the leading arrays, OBJECT when the read is no tuple
        """
        ty = self._ty_of(node.args[0]) if node.args else UNKNOWN
        width = node.args[1] if len(node.args) == 2 else None
        elements = elements_of(ty)
        if not elements or not (isinstance(width, ast.Constant)
                                and type(width.value) is int and width.value > 0):
            return OBJECT
        return tuple_of(elements[:width.value])

    def _ensure_group(self, key: str, frame: int, name: str, node: ast.Call,
                      args: Sequence[ast.expr] | None = None, by_name: bool = False) -> bool:
        """
        Walk the implementations of a group a call can reach that no walk has typed yet.

        The defaults of every such implementation are typed first, in the scope
        they belong to: the selection checks them against the parameters a call
        omits (``impl_sig``), and the walk that types them where the definition
        stands has not reached it.

        Only the implementations the call can run are walked: the ones the
        static selection leaves for it (``_group_result`` reads the same ones),
        under the pin the site justifies, or with its arguments read as values
        for a call by name, which the runtime selects from the values. Where the
        selection leaves the call open, a call by name reaches every
        implementation that can take its receiver (``_takes_receiver``), and
        any other call reaches them all. An implementation the call cannot run
        has nothing to tell it, and walking it from here puts the group in a
        cycle the script does not have: a body of it that calls back into the
        implementation being walked would read that one's return before it is
        known, and the UNKNOWN would stay in what the body is typed with.

        The one implementation the selection leaves for a call that is not by
        name, where it is being walked already, is the one the call is made
        from, directly or through the functions it calls: a recursion, which is
        reported the way ``_call_context`` reports one. That holds only where
        every walk in progress is one the script makes: under a walk of
        implementations the call that started it may not run (several of them,
        or an open selection), the cycle may run through a call that never
        selects it, and the call is left to read the return as it stands.

        A generic implementation (``_generic_impl``) the call reaches alone is
        left to the call, which instantiates it (``_generic_call``). One that is
        reached among others is walked in its declaration context, once, the
        way it is walked where nothing selects it.

        :param key: Scope-qualified id of the group
        :param frame: Index of the frame whose scope declares the group
        :param name: The callee as written, for the report
        :param node: The call node
        :param args: The positional arguments, when they are not the node's
                     own (a method call binds the receiver first)
        :param by_name: Whether the call found the group by its name, which
                        the runtime selects from the values without a pin
        :return: False when the call is a recursion, reported here
        """
        parents = self._frames[:frame + 1]
        pending = [impl for impl in self._defs.get(key, ()) if self._owes_walk(impl)]
        if not pending:
            return True
        for impl in pending:
            self._type_defaults(impl, parents)
        positional = node.args if args is None else args
        group = self._group_impls(key)
        found = self._reached(group, positional, node.keywords, by_name)
        reached = pending
        unsure = True
        if found is None:
            if by_name:
                receiver = self._ty_of(positional[0]) if positional else UNKNOWN
                reached = [impl for impl in pending
                           if all(impl is not known or _takes_receiver(sig, receiver)
                                  for known, sig in group)]
        elif len(found) == 1 and not by_name:
            chosen = group[found[0]][0]
            if node_id(chosen) in self._generic_impls:
                # The call instantiates it itself (``_generic_call``)
                return True
            if not any(impl is chosen for impl in pending):
                return True
            if (key, self._declared_params(chosen), node_id(chosen)) in self._in_progress:
                if self._unsure_walks:
                    return True
                self._diag(TYPE_RECURSION, (name,), node,
                           self._unknown('recursion', node, key))
                return False
            reached = [chosen]
            unsure = False
        else:
            reached = [impl for impl in pending if any(impl is group[index][0] for index in found)]
        if unsure:
            self._unsure_walks += 1
        try:
            for impl in reached:
                self._analyse(key, impl, self._declared_params(impl), parents)
        finally:
            if unsure:
                self._unsure_walks -= 1
        return True

    def _owes_walk(self, impl: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        """
        Whether an implementation of a group still waits for its declaration-context walk.

        A generic implementation's instances are the calls' own, so only its
        declaration context counts; any other implementation is walked once.

        :param impl: The implementation
        :return: True when no walk has typed it the way its definition describes it
        """
        nid = node_id(impl)
        if nid is None:
            return True
        return nid not in (self._generic_declared if nid in self._generic_impls else self._walked)

    def _generic_call(self, key: str, frame: int, node: ast.Call,
                      args: Sequence[ast.expr]) -> str | None:
        """
        Type a call that reaches one generic implementation of a group alone.

        The implementation is instantiated for the call the way a plain
        definition is (``_call_context``): its parameters take the types and
        the qualifiers of the arguments bound to them, a keyword bound to the
        parameter the dispatcher hands it to (``_runtime_keyword``), and the
        call evaluates to that context's return. The runtime selects that
        implementation for every value the arguments admit, since a parameter
        without an annotation takes every value (``ImplSig.bare``).

        No instance vector reaches an implementation: the dispatcher binds it
        and creates its state itself (``core/overload``), so the context is one
        the per-instance channel does not record. A call this analysis cannot
        bind to the parameters gets the context the definition describes.

        :param key: Scope-qualified id of the group
        :param frame: Index of the frame whose scope declares the group
        :param node: The call node
        :param args: The positional arguments, when they are not the node's
                     own (a method call binds the receiver first)
        :return: The type the call evaluates to, or None where the call does not
                 reach one generic implementation alone
        """
        if not self._generic_impls:
            return None
        group = self._group_impls(key)
        found = self._reached(group, args, node.keywords, False)
        if found is None or len(found) != 1:
            return None
        target, sig = group[found[0]]
        if node_id(target) not in self._generic_impls:
            return None
        self._widen_group_nas(sig, args, node.keywords)
        parents = self._frames[:frame + 1]
        declared = {param.arg for impl in self._defs.get(key, ()) for param in _every_param(impl)}
        renames = {keyword.arg: _runtime_keyword(keyword.arg, declared)
                   for keyword in node.keywords if keyword.arg is not None}
        params = self._call_params(target, node, args, report=False, renames=renames)
        nid = node_id(node)
        if params is None:
            settled = self._analyse(key, target, self._declared_params(target), parents)
            if settled is None:
                return UNKNOWN
            self._unvectored.add(settled.cid)
            if nid is not None:
                self._call_q[nid] = settled.ret_qual
            return settled.ret
        if (key, params, node_id(target)) in self._in_progress:
            self._diag(TYPE_RECURSION, (str(dotted_name(node.func)),), node,
                       self._unknown('recursion', node, key))
            return UNKNOWN
        result = self._analyse(key, target, params, parents, node,
                               self._call_quals(target, node, args, renames))
        if result is None:
            self._diag(TYPE_CONTEXT_LIMIT, (str(dotted_name(node.func)),), node,
                       self._unknown('context-budget', node, key))
            return UNKNOWN
        self._unvectored.add(result.cid)
        if nid is not None:
            self._call_q[nid] = result.ret_qual
        return result.ret

    def _reached(self, group: Sequence[tuple[ast.AST, ImplSig]], args: Sequence[ast.expr],
                 keywords: Sequence[ast.keyword], by_name: bool) -> list[int] | None:
        """
        The implementations of a group a call can run, by index, as ``_group_result`` reads them.

        :param group: (definition, shape) per implementation, in declaration order
        :param args: The positional arguments, typed already
        :param keywords: The keyword arguments, typed already
        :param by_name: Whether the call found the group by its name, which is never pinned
        :return: The indices, or None where the selection leaves the call open
        """
        shapes = self._shapes(args)
        kw_shapes = self._keyword_shapes(keywords)
        if shapes is None or kw_shapes is None:
            return None
        sigs = [sig for _, sig in group]
        chosen, _ = self._group_choice(sigs, shapes, by_name, kw_shapes)
        if kw_shapes and chosen is None:
            chosen = self._choice(sigs, None, shapes, kw_shapes)
            return None if chosen is None \
                else [index for index, sig in enumerate(sigs) if sig is chosen]
        if chosen is not None:
            return [index for index, sig in enumerate(sigs) if sig is chosen]
        return overload_candidates(sigs, value_chars(shapes), shapes)

    def _group_type(self, key: str, pin: str | None, args: Sequence[ast.expr],
                    keywords: Sequence[ast.keyword]) -> str:
        """
        Type of a call to a user overload group.

        The group's own type is what its implementations AGREE on, which is
        nothing where they return different types -- but a call site whose
        argument types narrow down which implementations can run has what
        those agree on (``_group_result``). Without this a composed group
        (``g(h(1))``) loses the pin the inner call earned: the outer site would
        read UNKNOWN and dispatch on the value ``h`` happens to produce.

        :param key: Scope-qualified id of the group
        :param pin: The pin this call site justified, when it has one
        :param args: The positional arguments, typed already
        :param keywords: The keyword arguments, typed already
        :return: The type the call evaluates to
        """
        settled = self._group_result(self._impl_sigs(key), pin, args, keywords)
        return self.table.funcs[key].ret if settled is None else settled

    def _group_result(self, impls: Sequence[ImplSig], pin: str | None,
                      args: Sequence[ast.expr], keywords: Sequence[ast.keyword]) -> str | None:
        """
        Type of a call to an overload group, from the implementations it can run.

        Where the selector's exact pass settles one implementation (``_choice``)
        that one runs, and its typeless ``na`` arguments are converted to what it
        declares (``_widen_group_nas``); a call with keyword arguments is only
        answered that way. Otherwise a positional call can run the
        implementations ``overload_candidates`` leaves, under the pin the site
        justified, or with its arguments read as values where it has none -- a
        call by name never has one. A single one of them is the implementation
        that runs, the same way. Several of them type the call where they all
        return the same type; which one runs is then left to the runtime, and so
        are the typeless ``na`` arguments.

        :param impls: The group's implementations, in declaration order
        :param pin: The pin the site justified, when it has one
        :param args: The positional arguments, typed already
        :param keywords: The keyword arguments, typed already
        :return: The type, or None where the implementations that can run are
                 not known or disagree
        """
        shapes = self._shapes(args)
        kw_shapes = self._keyword_shapes(keywords)
        if shapes is None or kw_shapes is None:
            return None
        choice = self._choice(impls, pin, shapes, kw_shapes)
        if choice is not None:
            self._widen_group_nas(choice, args, keywords)
            return choice.ret
        if kw_shapes or pin_index(pin) is not None:
            return None
        found = overload_candidates(list(impls), pin if pin is not None else value_chars(shapes),
                                    shapes)
        if found is None:
            return None
        if len(found) == 1:
            self._widen_group_nas(impls[found[0]], args, keywords)
            return impls[found[0]].ret
        returns = {impls[index].ret for index in found}
        return returns.pop() if len(returns) == 1 else None

    def _widen_group_nas(self, impl: ImplSig, args: Sequence[ast.expr],
                         keywords: Sequence[ast.keyword]) -> None:
        """
        Convert the typeless ``na`` arguments of a call the exact pass settled.

        The selected implementation declares what each position holds, so a
        typeless na passed there is the na of that type: of a string, of a
        class, of a container. A numeric position keeps the typeless na: the
        numeric na is a float, which the selector's exact pass does not take
        for an int parameter, while the typeless na it takes for an int and a
        float parameter alike -- converting it there could hand the call to
        another implementation than the one selected here.

        :param impl: The selected implementation
        :param args: The positional arguments, typed already
        :param keywords: The keyword arguments, typed already
        """
        bound = [(impl.params[index], arg) for index, arg in enumerate(args)
                 if index < len(impl.params)]
        for keyword in keywords:
            pname = None if keyword.arg is None else _runtime_keyword(keyword.arg, impl.names)
            if pname in impl.names:
                bound.append((impl.params[impl.names.index(pname)], keyword.value))
        for declared, value in bound:
            if self._ty_of(value) == TYPELESS and declared not in NUMERIC:
                self._record_widen(value, _na_widen(declared))

    def _shapes(self, args: Sequence[ast.expr]) -> list[str] | None:
        """
        The static type of each positional argument of a call, in order.

        :param args: The positional arguments, typed already
        :return: One type per argument, or None when an unpacked argument
                 makes the call one the exact pass does not read
        """
        if any(isinstance(arg, ast.Starred) for arg in args):
            return None
        return [self._ty_of(arg) for arg in args]

    def _keyword_quals(self, keywords: Sequence[ast.keyword]) -> dict[str, int]:
        """
        The qualifier of each named keyword argument of a call, by parameter name.

        :param keywords: The keyword arguments, visited already
        :return: Parameter name -> qualifier
        """
        return {keyword.arg: self._qual(keyword.value)
                for keyword in keywords if keyword.arg is not None}

    def _keyword_shapes(self, keywords: Sequence[ast.keyword]) -> dict[str, str] | None:
        """
        The static type of each keyword argument of a call, by parameter name.

        :param keywords: The keyword arguments, typed already
        :return: Parameter name -> type, or None when an unpacked mapping makes
                 the call one the exact pass does not read
        """
        if any(keyword.arg is None for keyword in keywords):
            return None
        return {keyword.arg: self._ty_of(keyword.value)
                for keyword in keywords if keyword.arg is not None}

    @staticmethod
    def _choice(impls: Sequence[ImplSig], pin: str | None, shapes: Sequence[str] | None,
                kw_shapes: Mapping[str, str] | None = None) -> ImplSig | None:
        """
        The implementation the selector's exact pass settles on for a call site.

        The pin is read where the site has one: the runtime selects by the pin's
        witnesses, so what the pin says runs. An unpinned site (nothing in it
        worth a pin, or a keyword argument) dispatches on its values, which are
        read as such (``value_chars``): a string and a bool are what their type
        says, a number or a container of numbers is read from its static type
        as the selector checks a value of it. A call with keyword arguments is
        bound to each implementation's
        parameters by name (``overload_binding``), under the name the
        dispatcher hands each keyword to (``_runtime_keyword``).

        :param impls: The group's implementations, in declaration order
        :param pin: The pin the site justified, when it has one
        :param shapes: The static type of each positional argument, or None
                       where an unpacked argument hides them
        :param kw_shapes: Parameter name -> the keyword argument's static type,
                          or None where an unpacked mapping hides them
        :return: The selected implementation, or None
        """
        if shapes is None or kw_shapes is None:
            return None
        index = pin_index(pin)
        if index is not None:
            # The runtime runs the implementation the index names
            return next((impl for impl in impls if impl.slot == index), None)
        if kw_shapes:
            declared = {pname for impl in impls for pname in impl.names}
            kw_shapes = {_runtime_keyword(pname, declared): ty for pname, ty in kw_shapes.items()}
            kw_chars = {name: value_chars([ty]) for name, ty in kw_shapes.items()}
            return overload_binding(list(impls), value_chars(shapes), shapes, kw_chars,
                                    kw_shapes)
        chars = pin if pin is not None else value_chars(shapes)
        return overload_choice(list(impls), chars, shapes)

    def _impl_sigs(self, key: str) -> list[ImplSig]:
        """
        Every implementation of a user group, as the static selection reads it.

        An implementation with a keyword-only parameter that has no default is
        left out: a pin describes positional arguments only, so such a
        signature cannot be the one a pinned site binds to.

        :param key: Scope-qualified id of the group
        :return: One entry per implementation, in declaration order
        """
        return [sig for _, sig in self._group_impls(key)]

    def _group_impls(
            self, key: str) -> list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, ImplSig]]:
        """
        Every implementation of a user group the static selection reads, with its definition.

        The implementations are the ones ``_impl_sigs`` reads, each paired with
        the definition it was measured from, so a selected shape can be traced
        back to the body that runs for it.

        :param key: Scope-qualified id of the group
        :return: (definition, shape) per implementation, in declaration order
        """
        returns = self._group_returns.get(key, [])
        out: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, ImplSig]] = []
        for impl in self._defs.get(key, ()):
            if any(default is None for default in impl.args.kw_defaults):
                continue
            slot = self._group_slot.get(node_id(impl) or -1)
            ret = returns[slot] if slot is not None and slot < len(returns) else UNKNOWN
            # The table's classes: a parameter typed by a class of a missing
            # library takes what an unknown one takes, as the selector does
            sig = impl_sig(impl, ret, self._ty_of, self.table.classes, self._enums,
                           -1 if slot is None else slot)
            out.append((impl, sig._replace(size=len(returns))))
        return out

    def _call_context(self, key: str, node: ast.Call, frame: int,
                      args: Sequence[ast.expr] | None = None, record: bool = True,
                      renames: Mapping[str, str] | None = None) -> str:
        """
        Analyse the callee in the context this call site describes, and type it.

        The positional arguments are passed in where the call node does not
        spell them itself: a method call binds the RECEIVER to the first
        parameter, and its own node has the receiver in another slot.

        :param key: Scope-qualified id of the callee
        :param node: The call node
        :param frame: Index of the frame whose scope declares the callee
        :param args: The positional arguments, when they are not the node's own
        :param record: Whether the site takes part in the per-instance channel.
                       A method a ``method_call`` finds by NAME on the
                       receiver's class does not: the dispatch entry hands a
                       vector only to the method passed as a function, so a
                       vector stamped there would configure nobody
        :param renames: Keyword as the call spells it -> the parameter it binds,
                        where the runtime moves it (``_runtime_keyword``)
        :return: The type this call evaluates to
        """
        definitions = self._defs.get(key)
        if not definitions:
            return self.table.funcs[key].ret
        # A redefined name is the LAST definition, the way Python binds it
        target = definitions[-1]
        parents = self._frames[:frame + 1]
        positional = node.args if args is None else args
        params = self._call_params(target, node, positional, renames=renames)
        nid = node_id(node)
        if params is None:
            if id(node) in self._bad_calls:
                # The call was reported: what it would evaluate to is moot
                return UNKNOWN
            # A shape this analysis does not describe -- an unpacking or a
            # starred argument. The callee still gets the one context its own
            # definition states, so the call is typed by whatever the body
            # says with UNKNOWN parameters
            settled = self._analyse(key, target, self._declared_params(target), parents)
            if settled is None:
                return UNKNOWN
            self._unvectored.add(settled.cid)
            if nid is not None:
                self._call_q[nid] = settled.ret_qual
            return settled.ret
        if (key, params, node_id(target)) in self._in_progress:
            self._diag(TYPE_RECURSION, (str(dotted_name(node.func)),), node,
                       self._unknown('recursion', node, key))
            return UNKNOWN
        result = self._analyse(key, target, params, parents, node,
                               self._call_quals(target, node, positional, renames))
        if result is None:
            self._diag(TYPE_CONTEXT_LIMIT, (str(dotted_name(node.func)),), node,
                       self._unknown('context-budget', node, key))
            return UNKNOWN
        if nid is not None:
            self._call_q[nid] = result.ret_qual
        if nid is not None and record:
            # Only the RESOLVED path is recorded. The fallbacks above hand the
            # callee its own declaration context instead of the one this site
            # describes, so a vector derived from them would configure an
            # instance the call site never actually establishes
            self._call_ctx.setdefault(nid, {})[self._context] = result.cid
            self._callee_key[nid] = key
        else:
            self._unvectored.add(result.cid)
        return result.ret

    def _call_params(self, target: ast.FunctionDef | ast.AsyncFunctionDef,
                     node: ast.Call, args: Sequence[ast.expr],
                     report: bool = True,
                     renames: Mapping[str, str] | None = None) -> tuple[str, ...] | None:
        """
        The parameter types one call site instantiates the callee with.

        MEASURED on TradingView: the type of a parameter at a call site is
        JOIN(type of its default, type of the argument) -- a float argument to
        ``f(x = 0)`` makes ``x`` float, and an int argument to ``h(x = 0.0)``
        makes it float too. An annotation still outranks both, and an omitted
        argument leaves the default alone as the value that IS passed.

        :param target: The callee's definition
        :param node: The call node
        :param args: The positional arguments the call binds, in order
        :param report: Whether a call that does not fit is reported
        :param renames: Keyword as the call spells it -> the parameter it binds,
                        where the runtime moves it (``_runtime_keyword``)
        :return: One type per parameter, or None when the shape is unresolvable
        """
        declared = target.args
        name = target.name

        def reject(code: Code, code_args: tuple[str, ...]) -> None:
            if report:
                self._bad_call(node, name, code, code_args)

        if declared.vararg is not None or declared.kwarg is not None:
            return None
        if any(isinstance(a, ast.Starred) for a in args):
            return None
        if any(k.arg is None for k in node.keywords):
            return None
        positional = list(declared.posonlyargs) + list(declared.args)
        if len(args) > len(positional):
            reject(CALL_POSITIONAL_COUNT, (name, str(len(positional)), str(len(args))))
            return None

        bound: dict[str, ast.expr] = {}
        for arg, value in zip(positional, args):
            bound[arg.arg] = value
        declared_names = {a.arg for a in positional + list(declared.kwonlyargs)}
        for keyword in node.keywords:
            pname = keyword.arg
            if renames is not None and pname is not None:
                pname = renames.get(pname, pname)
            if pname not in declared_names:
                reject(CALL_UNKNOWN_PARAMETER, (name, keyword.arg))
                return None
            if pname in bound:
                reject(CALL_ARGUMENT_TWICE, (pname, name))
                return None
            bound[pname] = keyword.value

        defaults = _param_defaults(target)
        out: list[str] = []
        for arg in _every_param(target):
            passed = bound.get(arg.arg)
            default = defaults.get(arg.arg)
            if passed is None and default is None:
                reject(CALL_MISSING_ARGUMENT, (name, arg.arg))
                return None
            annotated = annotation_type(arg.annotation, self._classes, self._enums)
            if annotated != UNKNOWN:
                given_node = passed if passed is not None else default
                given = self._ty_of(given_node)
                if passed is not None and given not in _NO_FIT_CHECK \
                        and not _fits(annotated, given):
                    reject(CALL_ARGUMENT_TYPE,
                           (name, render_ty(annotated), arg.arg, render_ty(given)))
                    return None
                if report and given == TYPELESS:
                    # A typeless na passed (or defaulted) to a string is the string na,
                    # to a float or an int the numeric na
                    self._record_widen(given_node, _na_widen(annotated))
                out.append(annotated)
            elif passed is None:
                out.append(self._ty_of(default))
            elif default is None:
                out.append(self._ty_of(passed))
            else:
                joined = join(self._ty_of(default), self._ty_of(passed))
                if report and self._ty_of(passed) == TYPELESS:
                    self._record_widen(passed, _na_widen(joined))
                out.append(joined)
        return tuple(out)

    def _call_quals(self, target: ast.FunctionDef | ast.AsyncFunctionDef, node: ast.Call,
                    args: Sequence[ast.expr],
                    renames: Mapping[str, str] | None = None) -> tuple[int, ...]:
        """
        The parameter qualifiers one call site instantiates the callee with.

        A parameter takes the qualifier of the argument passed to it, and an
        omitted one that of its default -- the value that IS passed. The shape
        was already checked by ``_call_params``.

        :param target: The callee's definition
        :param node: The call node
        :param args: The positional arguments the call binds, in order
        :param renames: Keyword as the call spells it -> the parameter it binds,
                        where the runtime moves it (``_runtime_keyword``)
        :return: One qualifier per parameter, positional first then keyword-only
        """
        declared = target.args
        bound: dict[str, ast.expr] = {}
        for arg, value in zip(list(declared.posonlyargs) + list(declared.args), args):
            bound[arg.arg] = value
        for keyword in node.keywords:
            if keyword.arg is not None:
                pname = keyword.arg if renames is None else renames.get(keyword.arg, keyword.arg)
                bound[pname] = keyword.value
        defaults = _param_defaults(target)
        out: list[int] = []
        for arg in _every_param(target):
            passed = bound.get(arg.arg, defaults.get(arg.arg))
            out.append(SERIES if passed is None else self._qual(passed))
        return tuple(out)

    def _bad_call(self, node: ast.Call, name: str, code: Code, args: tuple[str, ...]) -> None:
        """
        Report a call whose shape or argument types the callee does not take.

        :param node: The call node
        :param name: The callee as written
        :param code: The registry code of the complaint
        :param args: The code's parameters, as the message shows them
        """
        self._bad_calls.add(id(node))
        self._node_diag(code, args, node, 'bad-call', name,
                        fix=f"call '{name}' the way it is declared")

    # --- calls into another module ---------------------------------------

    def _imported_call(self, node: ast.Call, name: str) -> str | None:
        """
        Type a call whose callee comes from another module.

        MEASURED: an imported function is typed from what it DECLARES and
        nothing else. TradingView compiles a library on its own, so a caller's
        argument types cannot reach into it the way they reach a helper of the
        same script -- an unannotated library parameter stays unannotated
        however the call spells its arguments.

        :param node: The call node
        :param name: The callee as written, dotted
        :return: The call's type, or None when the callee is not imported
        """
        head, _, rest = name.partition('.')
        parts = tuple(part for part in rest.split('.') if part)
        shadow = self._shadowed.get(head)
        binding = shadow.source if shadow is not None else self._imports.get(head)
        if binding is None:
            return None
        if self._nearer_binding(head):
            # A parameter or a local of some scope in between holds the name;
            # what it holds is whatever was assigned to it, not the import
            return UNKNOWN
        if head in self._multi_imports:
            self._diag(
                TYPE_IMPORTED_TWICE, (head,), node, self._unknown('rebound-name', node, head),
                fix=f"import '{head}' once, under a name nothing else binds")
            return UNKNOWN
        if self._import_rebound(head):
            self._diag(
                TYPE_REBOUND_IMPORTED, (head,), node, self._unknown('rebound-name', node, head),
                fix=f"call '{head}' under a name nothing assigns to")
            return UNKNOWN
        if head in self._unchecked:
            return UNCHECKED
        if shadow is not None:
            return self._shadowed_call(node, name, shadow, parts)

        path = binding.attrs + parts
        if not path:
            # The module object itself is being called, which types nothing
            return UNKNOWN
        interface = self._interface_of(binding.module, path[:-1], node)
        if interface is None:
            return UNKNOWN
        sig = interface.exports.get(path[-1])
        return UNKNOWN if sig is None else self._export_call(node, name, sig, interface)

    def _shadowed_call(self, node: ast.Call, name: str, shadow: _Shadowed,
                       parts: tuple[str, ...]) -> str:
        """
        Type a call through an alias that merges a library over a builtin namespace.

        The merge is per MEMBER, so the answer is too: the library's own
        exports come from its interface, and every other member from the
        builtin namespace the alias shadows. A library that cannot be resolved
        at all decides neither half, so nothing is claimed for it.

        :param node: The call node
        :param name: The callee as written
        :param shadow: The merged namespace the head is bound to
        :param parts: The attribute path after the head
        :return: The type the call evaluates to
        """
        if len(parts) != 1:
            return UNKNOWN
        member = parts[0]
        interface = self._interface_of(shadow.source.module, shadow.source.attrs, node)
        if interface is None:
            return UNKNOWN
        published = interface.all if interface.all is not None else tuple(interface.exports)
        if member not in published:
            return self._lib_call(node, f'{shadow.namespace}.{member}')
        sig = interface.exports.get(member)
        return UNKNOWN if sig is None else self._export_call(node, name, sig, interface)

    def _shadowed_member(self, node: ast.Attribute) -> str | None:
        """
        The lib name a read through an alias that merges a library over a builtin
        namespace reaches, when the builtin half answers it.

        The merge is per MEMBER (see ``_shadowed_call``): a member the library
        does not publish is the builtin namespace's, and is read as that lib
        name. A member the library publishes is its export, and an alias some
        scope or the module itself rebinds holds whatever was stored in it,
        so neither is a lib name; nor is anything of a library that cannot be
        resolved at all.

        :param node: The attribute read
        :return: The registry key it reads, or None when it reads none
        """
        head = node.value
        if not isinstance(head, ast.Name):
            return None
        shadow = self._shadowed.get(head.id)
        if shadow is None or self._nearer_binding(head.id) or head.id in self._multi_imports \
                or self._import_rebound(head.id):
            return None
        interface = self._interface_of(shadow.source.module, shadow.source.attrs, node)
        if interface is None:
            return None
        published = interface.all if interface.all is not None else tuple(interface.exports)
        if node.attr in published:
            return None
        name = f'{shadow.namespace}.{node.attr}'
        return name if name in lib_types() else None

    def _export_call(self, node: ast.Call, name: str, sig: ExportSig,
                     interface: ModuleInterface) -> str:
        """
        Type one call against the signature its module publishes.

        A group is pinnable exactly as a same-module one is: the pin selects
        among SIGNATURES, and needs no body to do it. A plain function has
        nothing to select, so its declared return is the whole answer -- and
        where its parameters carry no annotations there is no answer at all,
        because the module was analysed without this call site and the types it
        would have needed are the ones it never got.

        :param node: The call node
        :param name: The callee as written, for the call site record
        :param sig: The published signature
        :param interface: The module that publishes it
        :return: The type the call evaluates to
        """
        is_group = sig.kind == 'group'
        if not self._export_call_fits(node, name, sig):
            self.table.calls.append(CallSite(
                callee=name, line=_line(node), col=_col(node),
                argc=_call_arity(node), ty=UNKNOWN, pin=None))
            return UNKNOWN
        pin = self._pin(node, is_group, sig.impls if is_group else None)
        if is_group:
            settled = self._group_result(sig.impls, pin, node.args, node.keywords)
            ty = sig.ret if settled is None else settled
        elif sig.annotated:
            ty = sig.ret
        else:
            ty = UNKNOWN
            where = f'{interface.path}:{sig.line}'
            self._diag(
                TYPE_UNANNOTATED_IMPORT, (sig.name, where), node,
                self._unknown('unannotated-import', node, sig.name),
                fix=f"annotate the parameters of '{sig.name}' in {where}")
        self.table.calls.append(CallSite(
            callee=name, line=_line(node), col=_col(node),
            argc=_call_arity(node), ty=ty, pin=pin))
        return ty

    def _export_call_fits(self, node: ast.Call, name: str, sig: ExportSig,
                          args: Sequence[ast.expr] | None = None, by_name: bool = False) -> bool:
        """
        Whether a call matches the signature its module publishes.

        The interface carries each export's parameter types, names and
        arity -- for a group, one shape per implementation -- which is all a
        call site needs to be held to it, the same way a same-module call is.
        A keyword binds the parameter the runtime hands it to: a group's
        dispatcher and a proxy found by name move a keyword the callee declares
        only under its ``__ren__`` spelling onto that parameter
        (``_runtime_keyword``); a plain proxy called directly passes it on as
        written.

        :param node: The call node
        :param name: The callee as written
        :param sig: The published signature
        :param args: The positional arguments, when they are not the node's
                     own (a method call binds the receiver first)
        :param by_name: Whether a ``method_call`` found the export by its name
        :return: True when the call may run
        """
        positional_args = list(node.args if args is None else args)
        if any(isinstance(arg, ast.Starred) for arg in positional_args) \
                or any(keyword.arg is None for keyword in node.keywords):
            return True
        shapes: list[ExportSig | ImplSig] = list(sig.impls) if sig.kind == 'group' else [sig]
        argc = len(positional_args) + len(node.keywords)
        if not any(shape.required <= argc and (shape.open_ended or argc <= len(shape.params))
                   for shape in shapes):
            self._bad_call(node, name, CALL_ARGUMENT_COUNT, (name, str(argc)))
            return False
        known = {pname for shape in shapes for pname in shape.names}
        adapts = by_name or sig.kind == 'group'
        keywords = [(keyword, _runtime_keyword(keyword.arg, known) if adapts else keyword.arg)
                    for keyword in node.keywords if keyword.arg is not None]
        for keyword, pname in keywords:
            if not any(pname in shape.names for shape in shapes):
                self._bad_call(node, name, CALL_UNKNOWN_PARAMETER, (name, keyword.arg))
                return False
        if sig.kind == 'group':
            return True
        given: list[tuple[str, str, ast.expr]] = []
        for index, arg in enumerate(positional_args[:len(sig.params)]):
            given.append((sig.names[index] if index < len(sig.names) else str(index),
                          sig.params[index], arg))
        positional = set(sig.names[:len(positional_args)])
        for keyword, pname in keywords:
            if pname in positional:
                self._bad_call(node, name, CALL_ARGUMENT_TWICE, (pname, name))
                return False
            if pname in sig.names:
                given.append((pname, sig.params[sig.names.index(pname)], keyword.value))
        for pname, declared, arg in given:
            passed = self._ty_of(arg)
            if declared == UNKNOWN or passed in _NO_FIT_CHECK or _fits(declared, passed):
                continue
            self._bad_call(node, name, CALL_ARGUMENT_TYPE,
                           (name, render_ty(declared), pname, render_ty(passed)))
            return False
        return True

    def _interface_of(self, module: str, hops: tuple[str, ...],
                      node: ast.AST) -> ModuleInterface | None:
        """
        The interface of the module a dotted callee reaches, and the dependency on it.

        Every segment before the export name has to be a MODULE. One that is
        not is an attribute path -- a UDT's method, an object's field -- and
        this pass does not follow those, so the callee is simply unknown.

        Consulting an interface is what creates a dependency: the record goes
        into the table, the loader bakes it into the bytecode and re-checks it
        before accepting the cache, so a signature that moves is noticed.

        :param module: Dotted module the import names
        :param hops: Attribute path leading to the module that owns the export
        :param node: The node the interface is wanted for, for the cycle
                     diagnostic
        :return: The interface, or None when there is none to be had
        """
        dotted = '.'.join((module,) + hops)
        path = self._module_source(dotted)
        if path is None:
            return None
        return self._interface_at(path, dotted, node)

    def _interface_at(self, path: str, dotted: str,
                      node: ast.AST) -> ModuleInterface | None:
        """
        The interface of one module SOURCE, and the dependency on it.

        Taking the source path rather than the import spelling is what lets a
        class id be followed home: its module half IS a resolvable source path
        by contract (see ``class_id``), so a value whose class no import of
        this module names can still be asked what it declares.

        :param path: Resolved source path of the module
        :param dotted: What names it, for the cycle diagnostic
        :param node: The node the interface is wanted for
        :return: The interface, or None when there is none to be had
        """
        if path in self._refused:
            # Reported at its import, where it is reported at all
            return None
        if module_interface.closes_cycle(path):
            self._node_diag(
                TYPE_IMPORT_CYCLE, (dotted,), node, 'import-cycle', dotted,
                fix=f'break the import cycle between {self.table.module_path} and {path}')
            return None
        if path not in self._interfaces:
            interface = module_interface.lookup(path, self._analyser, self._pipeline_hash)
            self._interfaces[path] = interface
            if interface is not None:
                if interface.suppressed:
                    # What it publishes may rest on a container it cannot
                    # trust, and neither can a pin built here on one of its
                    # return types: this module gives its pins up with it
                    self._diag(
                        TYPE_SUPPRESSED_IMPORT, (dotted, interface.suppressed), node,
                        self._unknown('suppressed-import', node, dotted),
                        fix=f"fix '{dotted}' first")
                    if self._pins_suppressed is None:
                        self._pins_suppressed = self.table.diags[-1]
                # Every class the module publishes, whether or not an
                # annotation here names one: a value of such a class reaches
                # this module through a CALL as readily as through a
                # declaration, and a field read of it needs the fields behind
                # the class id that value carries
                for sig in interface.classes.values():
                    self._class_sigs.setdefault(sig.id, sig)
                self._record_dep(interface)
        return self._interfaces[path]

    def _record_dep(self, interface: ModuleInterface) -> None:
        """
        Record the dependency on one module, and the dependencies it carries
        (see :func:`module_interface.add_dep`).

        :param interface: The interface this module now depends on
        """
        module_interface.add_dep(self.table.deps, interface, self.table.module_path)

    def _record_imports(self, tree: ast.Module) -> None:
        """
        Record a dependency on every Pyne module this one imports, consulted or not.

        The types only need the interfaces a call was typed against, but the
        lowering routes calls by what an import BINDS: it resolves a dotted
        callee through the module-level imports and reads the state the object
        at the end carries. That object need not live where the import points.
        ``from b import g`` in library ``a`` puts ``b.g`` into ``a``'s globals,
        and a script calling ``a.g(x)`` is routed on ``b``'s ``g`` -- while its
        types consulted ``a`` alone, which neither exports ``g`` nor changes
        when ``g`` starts keeping state. Recording what every module imports
        closes that gap along the closure: the script inherits ``a``'s records,
        and ``b`` is one of them.

        Every import spelling counts, since every one of them binds something
        another module can reach through: the dotted prefixes ``import a.b``
        walks, the module of a ``from`` import or a ``*`` import, and the
        submodules a ``from`` import takes out of a package. A relative import
        is resolved against this module's own directory -- what it needs is a
        FILE, which the directory answers without any package context. What is
        no Pyne module records nothing: ``lookup`` gives it no interface.

        Nothing is diagnosed and nothing is typed from what this finds: an
        import that no call reaches is no reason for an import-cycle report,
        and a class it publishes was never named here.

        :param tree: The module being walked
        """
        paths: dict[str, None] = {}
        anchor = Path(self.table.module_path).parent if self.table.module_path else None
        for stmt in _module_statements(tree.body):
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if _publishes_nothing(alias.name):
                        continue
                    parts = alias.name.split('.')
                    # ``import a.b`` binds ``a`` and reaches ``a.b`` through it;
                    # ``import a.b as x`` binds ``a.b`` itself
                    first = len(parts) if alias.asname else 1
                    for end in range(first, len(parts) + 1):
                        source = self._module_source('.'.join(parts[:end]))
                        if source is not None:
                            paths[source] = None
            elif isinstance(stmt, ast.ImportFrom):
                package: Path | None = None
                if stmt.level:
                    if anchor is None:
                        continue
                    directory = anchor
                    for _ in range(stmt.level - 1):
                        directory = directory.parent
                    source = package_member(directory, stmt.module or '')
                    if not stmt.module:
                        # ``from . import x``: the names are the package's own,
                        # whether or not it has an ``__init__.py``
                        package = directory
                elif stmt.module and not _publishes_nothing(stmt.module):
                    source = self._module_source(stmt.module)
                else:
                    continue
                if source is not None:
                    paths[source] = None
                    if Path(source).name == '__init__.py':
                        package = Path(source).parent
                if package is None:
                    continue
                # A name a package hands out may be one of its submodules
                for alias in stmt.names:
                    member = None if alias.name == '*' else package_member(package, alias.name)
                    if member is not None:
                        paths[member] = None
        for path in paths:
            if path in self._interfaces:
                # Consulted by a call already, and recorded then if it had an
                # interface to give
                continue
            # The import's own lookup answered already (``_check_usable``)
            interface = self._probes[path] if path in self._probes else \
                module_interface.lookup(path, self._analyser, self._pipeline_hash)
            if interface is not None:
                self._record_dep(interface)

    def _module_source(self, dotted: str) -> str | None:
        """
        Where a module's source lives, without importing the module itself.

        ``find_spec`` is what keeps this free of side effects: the module whose
        signatures are wanted is never executed -- its interface is read off
        its ``.pyc`` or its source -- and a segment that is not a module has no spec at all, which
        is exactly the question the caller is asking.

        :param dotted: Dotted module name
        :return: Its source path, or None when it is not a readable Python module
        """
        if dotted in self._module_paths:
            return self._module_paths[dotted]
        origin = module_spec_origin(dotted)
        self._module_paths[dotted] = origin
        return origin

    def _nearer_binding(self, name: str) -> bool:
        """
        Whether a scope between the call and the module binds the imported name.

        A class body written at module level opens a frame of the module's own
        scope (see ``_class_body``), and the module's names -- the import among
        them -- are no nearer binding there: whether the module itself rebinds
        an import is ``_import_rebound``'s question.

        :param name: The head of the callee
        :return: True when some enclosing function scope binds it
        """
        return any(name in self._rebound.get(frame.scope, ())
                   for frame in self._frames[1:] if frame.scope)

    def _import_rebound(self, name: str) -> bool:
        """
        Whether the module binds an imported name by anything but the import.

        Order says nothing here, unlike for a definition: an import is a VALUE
        binding like every other one, so two of them are simply two stores to
        the same name and neither is the one a call reaches.

        :param name: The head of the callee
        :return: True when a module-level binding other than the import has it
        """
        own = self._import_positions.get(name, frozenset())
        return any(position not in own
                   for position, _ in self._module_rebinds.get(name, ()))

    def _reads_unchecked(self, name: str) -> bool:
        """
        Whether a read of a name reaches an import of a library that cannot be found.

        The name has to reach the import and nothing else: a scope in between or
        the module itself binding it, or a second import of it, holds what that
        binding stores, which is told where it is used, as for any import.

        :param name: The name read, or the head of a dotted callee
        :return: True when what it reads is UNCHECKED
        """
        return name in self._unchecked and name not in self._multi_imports \
            and not self._nearer_binding(name) and not self._import_rebound(name)

    # --- the per-instance pin channel ------------------------------------

    def _stamp_instance_vectors(self, tree: ast.Module) -> None:
        """
        Work out what a shared body resolves PER INSTANCE, and stamp the wire.

        One body is shared by every context it was instantiated in, so a site
        inside it whose answer differs between those contexts cannot be
        emitted as a constant. Such a site is *instance-varying*: an overload
        site whose pin differs (``get_pins`` is present), a window call whose
        machine differs (``get_series_lens`` is present), the conversion call of
        a value whose implicit conversion differs (``get_widens`` is present),
        a declared series (a parameter or a local ``x: Series``) that holds an
        array, a matrix or a map in some contexts only (its history keeps closed-bar copies there), or a
        call to a generic callee whose own instance vector differs. They are the same
        question one level apart, so the definition is recursive and settled by
        a fixpoint -- making a callee's site vary can make its caller's site
        vary too.

        A function's VECTOR under one context is one entry per varying site of
        that function, in source order: the pin character for an overload site,
        whether the length is series for a window call, the conversion
        (``WIDEN_*``) for a value whose implicit conversion differs
        (``_stamp_widen_sites``), :data:`_COLLECTION_HISTORY` or None for a
        declared series, the callee's own vector (nested) for a
        generic one, and None where this
        context reached the site with nothing to say. None means "configure
        nothing" all the way down -- the callee then keeps the all-None default
        its layout carries, which is the value dispatch the site had before
        there was a channel.

        Two stamps come out, and they are the whole contract with
        :mod:`~pynecore.transformers.function_isolation`:

        * ``set_varying`` on a definition -- its varying sites in source order,
          the declared series first. The list index IS the site's index in
          every vector of that function, and the isolation pass reserves one
          state slot to hold the vector; the series pass ties a declared
          series' slot to its index.
        * ``set_vector`` on a call site -- the vector to hand the callee, where
          every context reaching the site agrees on one. A site that is itself
          varying is left unstamped on purpose: it reads its vector out of its
          caller's slot instead of carrying a constant.

        An overload GROUP is left out entirely. Its implementations are
        per-signature already, they are reached through a dispatcher that
        creates their state vectors itself (``overload._anchored``), and no
        call site of the group can hand that dispatcher anything. The calls OUT
        of an implementation are ordinary sites, though: each is analysed in the
        contexts of its own implementation (the memo key names that definition),
        so it is owned by the implementation and gets a vector like any other.

        :param tree: The module being stamped
        """
        targets = {key: defs[-1] for key, defs in self._defs.items()
                   if key not in self._overload_groups and defs}
        impls = [node for key in self._overload_groups for node in self._defs.get(key, ())]
        cids: dict[str, list[int]] = {}
        impl_cids: dict[int, list[int]] = {}
        context_params: dict[int, tuple[str, ...]] = {}
        for memo_key, result in self.table.contexts.items():
            cids.setdefault(result.key, []).append(result.cid)
            context_params[result.cid] = result.params
            if result.key in self._overload_groups and memo_key[3] is not None:
                impl_cids.setdefault(memo_key[3], []).append(result.cid)
        # A declared series -- a parameter, then the local declarations -- whose
        # history kind differs per context: the merged type of the name answers
        # neither, so each instance is told
        param_kinds: dict[int, dict[int, str | None]] = {}
        param_sites: dict[str, list[ast.arg | ast.Name]] = {}
        for key, node in targets.items():
            sites: list[ast.arg | ast.Name] = []
            declared: list[tuple[ast.arg | ast.Name, dict[int, str | None]]] = [
                (arg, {cid: _history_kind(context_params[cid], position)
                       for cid in cids.get(key, ())})
                for position, arg in _series_params(node)]
            for target in _series_locals(node):
                seen = self._local_kinds.get(node_id(target) or -1, {})
                declared.append((target, {cid: seen.get(cid) for cid in cids.get(key, ())}))
            for site, kinds in declared:
                if len(set(kinds.values())) > 1:
                    param_kinds[id(site)] = kinds
                    sites.append(site)
            param_sites[key] = sites
        own = {key: _own_calls(node) for key, node in targets.items()}
        owner: dict[int, str] = {}
        for key, calls in own.items():
            for call in calls:
                nid = node_id(call)
                if nid is not None:
                    owner[nid] = key
        impl_owner: dict[int, int] = {}
        for impl in impls:
            impl_nid = node_id(impl)
            if impl_nid is None:
                continue
            for call in _own_calls(impl):
                nid = node_id(call)
                if nid is not None:
                    impl_owner[nid] = impl_nid
        varying: dict[str, list[ast.Call | ast.arg | ast.Name]] = {
            key: [*param_sites[key], *(call for call in calls if _per_context(call))]
            for key, calls in own.items()}
        memo: dict[tuple[str, int], tuple] = {}

        def vector_of(key: str, cid: int, stack: frozenset) -> tuple:
            callee_sites = varying.get(key)
            if not callee_sites:
                return ()
            token = (key, cid)
            memoized = memo.get(token)
            if memoized is not None:
                return memoized
            if token in stack:
                # A context cycle cannot be unfolded; the callee keeps its
                # default, which is the dispatch it had before
                return (None,) * len(callee_sites)
            built = tuple(entry_of(site, cid, stack | {token}) for site in callee_sites)
            memo[token] = built
            return built

        def entry_of(site: ast.Call | ast.arg | ast.Name, cid: int, stack: frozenset) -> Any:
            if not isinstance(site, ast.Call):
                return param_kinds[id(site)].get(cid)
            widens = get_widens(site)
            if widens is not None:
                return widens.get(cid)
            site_id = node_id(site)
            if site_id is None:
                return None
            if get_series_lens(site) is not None:
                return self._series_len.get(site_id, {}).get(cid)
            if get_pins(site) is not None:
                return self._pins.get(site_id, {}).get(cid)
            site_callee = self._callee_key.get(site_id)
            target = self._call_ctx.get(site_id, {}).get(cid)
            if site_callee is None or target is None:
                return None
            return vector_of(site_callee, target, stack)

        changed = True
        while changed:
            changed = False
            for key, calls in own.items():
                found: list[ast.Call | ast.arg | ast.Name] = list(param_sites[key])
                for call in calls:
                    if _per_context(call):
                        found.append(call)
                    elif len({entry_of(call, cid, frozenset())
                              for cid in cids.get(key, ())}) > 1:
                        found.append(call)
                if found != varying[key]:
                    varying[key] = found
                    memo.clear()
                    changed = True

        for key, key_sites in varying.items():
            set_varying(targets[key], key_sites or None)
        if not any(varying.values()):
            # No callee has a vector to be handed, so no call site gets one
            return
        per_instance = {id(call) for key_sites in varying.values() for call in key_sites}
        # The call sites that hand the instance they create its vector: a
        # constant one, the same for every context of the caller. The module
        # body's own sites are left as raw calls by the isolation pass, which
        # hands nothing there
        handing: set[int] = set()
        for node in ast_walk.walk(tree):
            if not isinstance(node, ast.Call) or id(node) in per_instance:
                continue
            nid = node_id(node)
            callee = self._callee_key.get(nid) if nid is not None else None
            if callee is None or not varying.get(callee):
                continue
            key = owner.get(nid)
            if key is not None:
                callers = cids.get(key, ())
            elif nid in impl_owner:
                callers = impl_cids.get(impl_owner[nid], ())
            else:
                callers = (0,)
            seen = {entry_of(node, cid, frozenset()) for cid in callers}
            if len(seen) != 1:
                continue
            if key is not None or nid in impl_owner:
                handing.add(nid)
            vector = seen.pop()
            if vector is not None and vector != (None,) * len(varying[callee]):
                set_vector(node, vector)
        self._delivered = self._delivered_sites(varying, cids, handing)

    def _delivered_sites(self, varying: Mapping[str, Sequence[ast.AST]],
                         cids: Mapping[str, Sequence[int]], handing: set[int]) -> set[int]:
        """
        The varying call sites whose every instance is handed its own vector entry.

        An instance of a definition is handed its vector by the call site that
        creates it: a site with a constant vector (``handing``), or a varying
        site of the caller, which hands what the caller's own vector holds for
        it -- and so only where the caller is handed its own. An instance is
        handed nothing where it is created by any other site (one of the module
        body, one whose callers disagree on the vector), by a site the channel
        does not record (``_unvectored``), or by no site of this module at all.

        :param varying: Definition id -> its varying sites, in source order
        :param cids: Definition id -> the contexts it was instantiated in
        :param handing: Node ids of the non-varying sites that hand a constant vector
        :return: Node ids of the varying call sites every instance is handed
        """
        varying_nids = {nid for sites in varying.values() for site in sites
                        if isinstance(site, ast.Call) for nid in (node_id(site),)
                        if nid is not None}
        created: set[int] = set()
        undelivered = set(self._unvectored)
        for site_nid, per_caller in self._call_ctx.items():
            created.update(per_caller.values())
            if site_nid not in varying_nids and site_nid not in handing \
                    and varying.get(self._callee_key.get(site_nid, '')):
                undelivered.update(per_caller.values())
        for key, sites in varying.items():
            if sites:
                undelivered.update(cid for cid in cids.get(key, ()) if cid not in created)
        frontier = list(undelivered)
        while frontier:
            caller = frontier.pop()
            for site_nid in varying_nids:
                callee = self._call_ctx.get(site_nid, {}).get(caller)
                if callee is not None and callee not in undelivered:
                    undelivered.add(callee)
                    frontier.append(callee)
        return {nid for key, sites in varying.items()
                if not any(cid in undelivered for cid in cids.get(key, ()))
                for site in sites if isinstance(site, ast.Call)
                for nid in (node_id(site),) if nid is not None}

    def _lib_name(self, node: ast.expr) -> str | None:
        """
        The registry key a lib reference resolves to.

        After import normalization every lib reference is spelled
        ``lib.<dotted path>``, so the key is that path with the alias stripped.

        :param node: The referenced expression
        :return: The dotted key, or None when this is not a lib reference
        """
        # Asked several times per node and walk, of a tree that does not change
        # and aliases fixed before the walk starts
        cached = self._lib_names.get(id(node))
        if cached is not None and cached[0] is node:
            return cached[1]
        name = None
        dotted = dotted_name(node)
        if dotted is not None:
            head, _, rest = dotted.partition('.')
            if head in self._lib_aliases and rest:
                name = rest
        self._lib_names[id(node)] = (node, name)
        return name


#: Constructors whose element type comes from the values they are built from,
#: by the positions of those values; ``()`` is every positional argument
_CONSTRUCTOR_ELEMENTS: dict[str, tuple[int, ...]] = {
    'array.new': (1,),
    'matrix.new': (2,),
    'array.from_items': (),
}

#: The history kind of an array, a matrix or a map, kept as closed-bar copies: the
#: pin of an ``inline_series`` call site over one, and the instance-vector entry of a
#: declared series parameter that is one in some contexts only
_COLLECTION_HISTORY: Final = 'collection'

#: Constructors that fill the container they build with one value, by its
#: position; ``array.from`` places its items through its own override
_FILL_POSITIONS: Final[dict[str, tuple[int, ...]]] = {
    'array.new': (1,),
    'array.new_float': (1,),
    'array.new_int': (1,),
    'array.new_bool': (1,),
    'matrix.new': (2,),
}


def _element_args(callee: str, call: ast.Call, positions: tuple[int, ...]) -> list[ast.expr]:
    """
    The arguments a container constructor places as elements.

    :param callee: The constructor's registry key
    :param call: The constructor call
    :param positions: Where the elements are passed; ``()`` is every positional
                      argument
    :return: The element arguments the call passes
    """
    if positions == ():
        return [arg for arg in call.args if not isinstance(arg, ast.Starred)]
    entry = lib_types().get(callee)
    names = entry.get('names') if isinstance(entry, dict) else None
    if names is None:
        names = OVERRIDE_PARAM_NAMES.get(callee)
    return [arg for arg in (_bound_arg(call.args, call.keywords, at, names)
                            for at in positions) if arg is not None]


#: The map calls that look a key up: the key goes where a string-keyed map's keys
#: are, so a typeless ``na`` key converts there the way it does in ``map.put``
_MAP_KEY_LOOKUPS: Final = frozenset({'map.get', 'map.contains', 'map.remove'})

#: A conversion verdict that never reaches a stamp: the value goes into a float
#: container as a float already, so converting it would change nothing
_WIDEN_HARMLESS: Final = '='

def _holds_na(node: ast.AST) -> bool:
    """
    Whether a typeless value is Pine's typeless ``na``, which a conversion turns into
    the na of the type it goes in as.

    Every typeless value is, but the dynamic-default marker: that one stands for "no
    argument passed", and the prologue that tests for it gives the parameter its real
    default. A value other than the ``na`` literal itself (``is_na_literal``) -- a
    defaulted parameter, a variable -- is converted at run time (``implicit_conversion``),
    so a call site the analysis never saw, which passes a value of its own, gets that
    value through.

    :param node: A value the type pass found typeless
    :return: True when a typed na may take its place
    """
    return not (isinstance(node, ast.Name) and node.id == _DYN_DEFAULT)


def _lower_tf_type(written: Sequence[str]) -> str:
    """
    The type a lower-timeframe read gives for what its writes put there.

    :param written: The types of the writes of the read's id
    :return: An array of the written type, a tuple of arrays for a tuple, UNKNOWN
             when there is no write
    """
    result = UNKNOWN
    for index, ty in enumerate(written):
        elements = elements_of(ty)
        column = tuple_of([array_of(element) for element in elements]) if elements \
            else array_of(ty)
        result = column if index == 0 else join(result, column)
    return result


def _typeless_default(node: ast.expr) -> bool:
    """
    Whether a security read's default is the interned typeless ``na``, or a tuple of it.

    :param node: The default
    :return: Whether it is
    """
    if isinstance(node, ast.Tuple):
        return bool(node.elts) and all(dotted_name(element) == 'lib._na_none'
                                       for element in node.elts)
    return dotted_name(node) == 'lib._na_none'


def _typeless_nas(node: ast.expr, ty: str, path: tuple[int, ...] = ()
                  ) -> Iterator[tuple[ast.expr, tuple[int, ...]]]:
    """
    The typeless ``na`` values a stored value holds, each with its position in it.

    A scalar is the value itself. A tuple literal holds one per element that is a
    typeless na -- the ``[na, na]`` a block result starts as, the default a security
    read of a tuple falls back to -- and the position is what picks the element's
    type out of the tuple type the value is later matched against.

    :param node: The value stored
    :param ty: The type the value was found to have
    :param path: The position of ``node`` inside the value stored
    :return: (the na node, its index path) pairs
    """
    if isinstance(node, (ast.Tuple, ast.List)):
        elements = elements_of(ty)
        if len(elements) == len(node.elts):
            for index, (element, item) in enumerate(zip(node.elts, elements)):
                yield from _typeless_nas(element, item, path + (index,))
    elif ty == TYPELESS and _holds_na(node):
        yield node, path


def _element_at(ty: str, path: Sequence[int]) -> str:
    """
    The type at a position of a tuple type.

    :param ty: A type, a tuple for a non-empty path
    :param path: Index path into the tuple's elements
    :return: The element type there, or UNKNOWN past the tuple's shape
    """
    for index in path:
        elements = elements_of(ty)
        if index >= len(elements):
            return UNKNOWN
        ty = elements[index]
    return ty


def _overload_callee(node: ast.Call) -> str:
    """
    The overload group a call reaches, as the call spells it.

    :param node: The call node; a ``method_call`` names its method first
    :return: The method of a ``method_call``, the callee of any other call
    """
    callee = node.func
    if dotted_name(callee) == 'method_call' and node.args:
        selector = node.args[0]
        if isinstance(selector, ast.Constant) and isinstance(selector.value, str):
            return selector.value
        callee = selector
    return dotted_name(callee) or ast.unparse(callee)


def _takes_wild_classes(impl: ImplSig, shapes: Sequence[str]) -> bool:
    """
    Whether an implementation declares the class of every object argument its pin cannot witness.

    A pin character witnesses a scalar; a UDT or enum argument (``o:<class id>``)
    is a wildcard to the pin, so a selection read from the characters never sees
    its class. The runtime binds an indexed pin without checking the arguments,
    so an implementation declaring another class there would run on an object it
    was not written for, where the value dispatch refuses the call. A parameter
    without an annotation takes every value.

    :param impl: The implementation a selection settled on
    :param shapes: The static type of each positional argument
    :return: True when every such argument is of the class its parameter declares
    """
    for position, (char, shape) in enumerate(zip(pin_chars(shapes), shapes)):
        if char != PIN_ANY or class_of(shape) is None or position >= len(impl.params):
            continue
        if impl.params[position] != shape and not (position < len(impl.bare)
                                                   and impl.bare[position] == '1'):
            return False
    return True


def _selected(impls: Sequence[ImplSig], chars: str, shapes: Sequence[str]) -> list[int] | None:
    """
    The implementations a positional call can run, by index, as ``_group_result`` reads them.

    :param impls: The group's implementations, in declaration order
    :param chars: The call's pin, or its arguments read as values
    :param shapes: The static type of each positional argument
    :return: The one the exact pass settles on, else the candidates
             (``overload_candidates``)
    """
    choice = overload_choice(list(impls), chars, shapes)
    if choice is not None:
        return [index for index, impl in enumerate(impls) if impl is choice]
    return overload_candidates(list(impls), chars, shapes)


def _reaches_library_methods(receiver: str, name: str) -> bool:
    """
    Whether the runtime looks a method name up among the libraries' exports for a
    receiver of this type, once the receiver's builtin namespace has answered no.

    ``core/pine_method.method_call`` asks the receiver object for a Python
    attribute of that name first -- every receiver but a Pine scalar and an na; an
    na of no type has no class to search either, so every name reaches the
    libraries. An array is a
    ``list``, a map a ``dict`` and a color a ``Color``, whose attributes answer
    before any library; a matrix has no public attribute outside its builtin
    namespace. A receiver of no known type could be any of them, and an object's
    class decides on its own.

    :param receiver: The receiver's type
    :param name: The method name
    :return: True when the libraries are where the name is looked up
    """
    if receiver in _SCALAR_RECEIVERS:
        return True
    if name.startswith('_'):
        return False
    if is_array(receiver):
        return name not in _LIST_ATTRS
    if is_map(receiver):
        return name not in _DICT_ATTRS
    if receiver == COLOR:
        return name not in _COLOR_ATTRS
    return is_matrix(receiver)


def _na_widen(ty: str) -> str | None:
    """
    The conversion a typeless ``na`` literal needs where a value of a type goes.

    Pine has no typeless na at run time: where a string goes it is the string na,
    where a float or an int goes the numeric na, where a bool goes the bool na,
    where an object of a class goes the na of that class, where an array, a map or
    a matrix goes the na of that container. Anywhere else (a bare object, a type
    this pass does not know) it stays as it is. The bool na is the one the script
    runs with: the third state under ``na_bool``, false otherwise.

    :param ty: The type the na takes there
    :return: ``WIDEN_STRING_NA``, ``WIDEN_NUMBER_NA``, ``WIDEN_BOOL_NA``, the object
             type itself, one of ``CONTAINER_NA_WIDENS``, or None
    """
    if ty == STR:
        return WIDEN_STRING_NA
    if ty in NUMERIC:
        return WIDEN_NUMBER_NA
    if ty == BOOL:
        # MEASURED (CAPITALCOM:EURUSD 60): a v5 ``na`` put where a bool goes -- an
        # ``array<bool>`` element by any array call, a bool variable, parameter,
        # ternary arm, map value, matrix element or UDT field -- is the third state
        # (``na(x)`` true, ``x == false`` not true). v6 refuses every one of them at
        # compile time (CE10121 / CE10123 / CE10171 / CE10173), so a two-state module
        # only meets them in a v5 source compiled two-state or in hand-written Pyne
        # code, where the only bool na there is is false
        return WIDEN_BOOL_NA
    if class_of(ty) is not None:
        return ty
    if is_array(ty):
        return WIDEN_ARRAY_NA
    if is_map(ty):
        return WIDEN_MAP_NA
    if is_matrix(ty):
        return WIDEN_MATRIX_NA
    return None


def _vector_widen(kind: str | None) -> str | None:
    """
    What an instance vector carries for one context's conversion verdict.

    :param kind: The context's verdict (``WIDEN_*``, ``_WIDEN_HARMLESS``, an object
                 type), or None
    :return: The conversion character, or None where the context configures
             nothing: no conversion, a harmless one, or the na of a class
    """
    if kind is None or kind == _WIDEN_HARMLESS or class_of(kind) is not None:
        return None
    return kind


def _widen_for(kind: str, element: str, other: str) -> str | None:
    """
    The conversion a value needs to go into a container of ``element``.

    Pine converts an int that goes into a float container: a single element
    (``array.push``, ``map.put``, ``matrix.set``), and the elements of an int
    array or matrix copied in (``array.concat``, ``matrix.add_row``,
    ``matrix.concat``). Arithmetic merges (``matrix.sum``, ``matrix.kron``)
    compute floats anyway; converting their operand first changes no value.

    :param kind: The put kind (``array``, ``map``, ``matrix``, ``matrix_array``)
                 or the merge form (``merge_array``, ``merge_matrix``, ...)
    :param element: The container's element (or map value) type
    :param other: The value's type
    :return: ``WIDEN_FLOAT``, ``WIDEN_ITEMS``, ``WIDEN_MATRIX``, ``_WIDEN_HARMLESS``
             when the value is a float (or holds floats) already, ``WIDEN_STRING_NA`` /
             ``WIDEN_NUMBER_NA`` / ``WIDEN_BOOL_NA`` for a typeless na element of a
             string / numeric / bool container, or None
    """
    if other == TYPELESS:
        return _na_widen(element) if kind in ('array', 'map', 'matrix') else None
    if element != FLOAT:
        return None
    if kind in ('array', 'map', 'matrix'):
        return WIDEN_FLOAT if other == INT else _WIDEN_HARMLESS if other == FLOAT else None
    if kind in ('matrix_array', 'merge_array'):
        if not is_array(other):
            return None
        conversion = WIDEN_ITEMS
    elif is_matrix(other):
        conversion = WIDEN_MATRIX
    else:
        return None
    held = element_of(other)
    return conversion if held == INT else _WIDEN_HARMLESS if held == FLOAT else None


def _scan_tree(tree: ast.Module) -> tuple[dict[str, ast.expr], dict[str, list[ast.expr]]]:
    """
    What the walk needs from the whole tree before it starts, in one pass over it.

    Every dotted name the module's annotations spell, with where it stands.
    Only the annotations, not the whole tree: this is what decides which
    imports are worth resolving an interface for, and an import a call reaches
    is resolved by the call itself. A stringized annotation is parsed and read
    the same way, since that is how a forward reference is spelled.

    What every security id publishes, by id. ``SecurityTransformer`` splits
    one ``request.security(...)`` expression into a guarded
    ``__sec_write__('id', expr)`` and a ``__sec_read__('id', default)`` that
    stands where the expression did. Collected up front, because the read is
    what a script's value flows through and it has to find the write however
    the two are laid out.

    :param tree: The module to scan
    :return: (dotted spelling -> the annotation node it was found in,
              security id -> the expressions written under it)
    """
    annotations: dict[str, ast.expr] = {}
    writes: dict[str, list[ast.expr]] = {}

    def take(expr: ast.expr, where: ast.expr) -> None:
        for child in ast_walk.walk(expr):
            if isinstance(child, (ast.Name, ast.Attribute)):
                spelled = dotted_name(child)
                if spelled is not None:
                    annotations.setdefault(spelled, where)
            elif isinstance(child, ast.Constant) and isinstance(child.value, str):
                try:
                    take(ast.parse(child.value, mode='eval').body, where)
                except SyntaxError:
                    continue

    # Breadth first, the order ``ast.walk`` visits in: the first annotation to
    # spell a name is the one recorded, and the writes of an id keep their order.
    # A name or a constant holds nothing either collection reads, and leaving
    # them unentered reorders nothing
    todo: deque[ast.AST] = deque([tree])
    popleft = todo.popleft
    append = todo.append
    while todo:
        node = popleft()
        if isinstance(node, ast.Call):
            if len(node.args) >= 2 and dotted_name(node.func) == '__sec_write__':
                sec_id = node.args[0]
                if isinstance(sec_id, ast.Constant) and isinstance(sec_id.value, str):
                    writes.setdefault(sec_id.value, []).append(node.args[1])
        elif isinstance(node, (ast.arg, ast.AnnAssign)):
            if node.annotation is not None:
                take(node.annotation, node.annotation)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is not None:
                take(node.returns, node.returns)
        for name in node._fields:
            value = getattr(node, name, None)
            if isinstance(value, ast.AST):
                if type(value) not in _HOLLOW:
                    append(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST) and type(item) not in _HOLLOW:
                        append(item)
    return annotations, writes


def _every_param(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    """Every named parameter of a definition, positional first then kw-only."""
    return list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)


def _runtime_keyword(name: str, declared: Container[str]) -> str:
    """
    The parameter a keyword argument binds where the runtime adapts its spelling.

    A compiled library declares a parameter whose Pine name cannot live
    verbatim in Python under ``name + '__ren__'``, and a call site that cannot
    tell it reaches such a library spells the keyword the way Pine does. Every
    overload dispatcher and a ``method_call`` that finds an ``Exported`` proxy
    by name bind that keyword to the renamed parameter
    (``core/overload._canonical_kwarg_renames``,
    ``core/pine_method._adapt_exported_kwargs``) -- and only where no parameter
    takes the name as written, so a keyword that binds as written stays.

    :param name: The keyword as the call spells it
    :param declared: Every parameter name the callee declares; for a group,
                     those of all its implementations
    :return: The parameter name the keyword binds
    """
    if name in declared or name + '__ren__' not in declared:
        return name
    return name + '__ren__'


def _bound_positions(body: Sequence[ast.AST]) -> dict[str, list[tuple[int, int]]]:
    """
    Every name one scope's statements bind by something other than a ``def``,
    with the position of EVERY binding of each.

    An assignment, an augmented assignment, a walrus, a loop target, a ``with``
    target, an import, an ``except ... as``, a ``match`` capture and a class
    name all put a VALUE under the name; a definition does not appear here,
    because the definition is what these are measured against. Nested
    definitions are not descended into -- their bindings belong to their own
    scope -- while an ``if`` or a ``for`` body is part of this one, and a
    binding nested in one counts where it stands.

    A ``global``/``nonlocal`` STATEMENT is not one of them. It stores nothing;
    it only says where the name lives, and a scope that declares ``global g``
    without ever assigning to it reads the very binding the declaration names.
    An actual store through the declaration is an assignment like any other and
    is recorded as one. ``_scope_facts`` is what tracks the declarations.

    The positions are what makes MODULE scope answerable: binding is
    sequential up there, so a call written above the rebinding still reaches
    the definition -- and every position is kept, not just the earliest,
    because a rebinding inside a LOOP shadows the calls of that loop's body
    however many earlier ones stand below them (see ``_reaches_def``).

    :param body: The scope's own statements
    :return: bound name -> the positions it is bound at, in source order
    """
    out: dict[str, list[tuple[int, int]]] = {}

    def record(name: str, at: ast.AST) -> None:
        out.setdefault(name, []).append((_line(at), _col(at)))

    stack: list[ast.AST] = list(body)
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(current, ast.ClassDef):
            record(current.name, current)
            continue
        if isinstance(current, ast.Name):
            if not isinstance(current.ctx, ast.Load):
                record(current.id, current)
        elif isinstance(current, ast.alias):
            record((current.asname or current.name).split('.')[0], current)
        elif isinstance(current, ast.ExceptHandler) and current.name is not None:
            record(current.name, current)
        elif isinstance(current, (ast.MatchAs, ast.MatchStar)) and current.name is not None:
            record(current.name, current)
        elif isinstance(current, ast.MatchMapping) and current.rest is not None:
            record(current.rest, current)
        stack.extend(ast_walk.iter_child_nodes(current))
    # The walk is depth-first over a LIFO stack, which visits the siblings
    # back to front; source order is what the positions are compared in
    return {name: sorted(positions) for name, positions in out.items()}


def _module_defs(body: Sequence[ast.stmt]) -> dict[str, list[tuple[tuple[int, int], bool]]]:
    """
    Every ``def`` the MODULE scope declares, with where it stands and whether
    anything guards it.

    Guarded means nested in a statement at all -- an ``if``, a ``for``, a
    ``try``, a ``with``, a ``match``. Only a definition directly in the
    module's own body is certain to have run by the time the module is
    imported; every other one is a definition that MAY have bound the name.
    Nested scopes are not descended into: a method or an inner helper binds a
    name in its own scope, and no importer ever reaches it.

    :param body: The module's own statements
    :return: name -> (position, unguarded) per definition of it, in source order
    """
    out: dict[str, list[tuple[tuple[int, int], bool]]] = {}

    def collect(stmts: Sequence[ast.stmt], unguarded: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.setdefault(stmt.name, []).append(((_line(stmt), _col(stmt)), unguarded))
            elif isinstance(stmt, ast.ClassDef):
                continue
            else:
                for nested in _statement_lists(stmt):
                    collect(nested, False)

    collect(body, True)
    return out


def _exportable_names(body: Sequence[ast.stmt],
                      rebinds: dict[str, list[tuple[tuple[int, int], _BranchPath]]],
                      groups: Container[str]) -> frozenset[str]:
    """
    The module-level names an importer is guaranteed to find a definition under.

    A module binds sequentially, so what an importer receives is whatever the
    LAST binding of a name put there -- and that is a question of POSITION, not
    of which shapes the module happens to contain. ``pick = other`` above
    ``def pick`` leaves the definition bound and is perfectly exportable; the
    same two lines the other way round are not, and an order-blind "the name is
    bound by something else too" answers neither.

    So the rule is the runtime one: the last module-level binding of the name
    has to be a ``def``, and that def has to be one no branch guards. Two
    definitions in exclusive branches (``if X: def f`` / ``else: def f``) fail
    it -- publishing either would name a function half the runs never bind --
    while a guarded definition CLOSED by a later unguarded one passes, because
    the later one binds the name whatever the branch did.

    An ``@overload`` group is held to more than its last member: a group
    publishes every implementation, so one of them standing in a branch makes
    the published set itself conditional.

    :param body: The module's own statements
    :param rebinds: Module-scope name -> where anything OTHER than a ``def``
                    binds it, with the branch path of each
    :param groups: The scope-qualified ids of the module's ``@overload``
                   groups; a module-level group's id is its bare name
    :return: The names the interface may publish a definition for
    """
    exportable: set[str] = set()
    for name, positions in _module_defs(body).items():
        last, unguarded = max(positions)
        if not unguarded:
            continue
        if any(position > last for position, _ in rebinds.get(name, ())):
            continue
        if name in groups and not all(flag for _, flag in positions):
            continue
        exportable.add(name)
    return frozenset(exportable)


def _scope_facts(node: _Scope) -> _ScopeFacts:
    """
    What one lexical scope's own statements bind, declare and read, in one walk.

    The bound names are the ones ``_bound_positions`` records, without the
    positions. A ``global``/``nonlocal`` declaration is not a binding at all:
    it says the name lives in ANOTHER scope, so every read and every write goes
    there. What makes a ``global helper`` scope's ``helper()`` unresolvable is
    the STORE the declaration enables, not the declaration -- and the store is
    an ordinary assignment, recorded as a binding where it stands. The
    declarations are what tells the free-name walk to take such a name back
    out of the locals.

    Nested scopes are not descended into: their bindings, declarations and
    reads belong to them. A nested scope's decorators, defaults and annotations
    are evaluated where the scope STANDS, so they are read here -- and only
    read: nothing in them binds or declares a name for this scope.

    :param node: The scope to scan
    :return: What its own statements bind, declare and read
    """
    stack: list[ast.AST] = list(node.body) if isinstance(node.body, list) else [node.body]
    bound: set[str] = set()
    declared_global: set[str] = set()
    declared_nonlocal: set[str] = set()
    loaded: set[str] = set()
    nested: list[_Scope] = []
    headers: list[ast.AST] = []
    while stack:
        current = stack.pop()
        if isinstance(current, ast.Name):
            if isinstance(current.ctx, ast.Load):
                loaded.add(current.id)
            else:
                bound.add(current.id)
            # Nothing under a name but its context
            continue
        if isinstance(current, _SCOPE_NODES):
            nested.append(current)
            if isinstance(current, ast.ClassDef):
                bound.add(current.name)
            headers.extend(_scope_header(current))
            continue
        if type(current) in _BINDING_TYPES:
            if isinstance(current, ast.Global):
                declared_global.update(current.names)
            elif isinstance(current, ast.Nonlocal):
                declared_nonlocal.update(current.names)
            elif isinstance(current, ast.alias):
                bound.add((current.asname or current.name).split('.')[0])
            elif isinstance(current, ast.MatchMapping):
                if current.rest is not None:
                    bound.add(current.rest)
            elif isinstance(current, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) \
                    and current.name is not None:
                bound.add(current.name)
        stack.extend(ast_walk.iter_child_nodes(current))
    # The headers hold expressions only, so the one scope they can open is a lambda
    while headers:
        current = headers.pop()
        if isinstance(current, ast.Name):
            if isinstance(current.ctx, ast.Load):
                loaded.add(current.id)
            continue
        if isinstance(current, _SCOPE_NODES):
            nested.append(current)
            headers.extend(_scope_header(current))
            continue
        headers.extend(ast_walk.iter_child_nodes(current))
    return _ScopeFacts(bound=bound, declared_global=declared_global,
                       declared_nonlocal=declared_nonlocal, loaded=loaded,
                       nested=tuple(nested))


def _scope_free(node: _Scope, memo: dict[int, tuple[_Scope, frozenset[str], frozenset[str]]],
                facts_of: Callable[[_Scope], _ScopeFacts]) -> tuple[frozenset[str], frozenset[str]]:
    """
    The names one lexical scope reads from OUTSIDE itself.

    Scope by scope, not one flat walk over the subtree. A nested definition
    binds its own parameters and its own locals, so ``def inner(total)`` says
    nothing about the ``total`` the enclosing body reads -- flattening the two
    let that parameter cancel the enclosing read, and the read is exactly what
    tells the inference a memoized analysis has gone stale: the enclosing type
    could then widen without any memo key moving with it.

    What a nested scope contributes instead is its OWN free names, minus
    whatever this scope binds -- a capture the enclosing body does not define
    is a read of the scope above it, and travels outward until some scope does.

    A ``global``/``nonlocal`` declaration is the case where the name is bound
    here and free all the same: it names a binding somewhere else, so a body
    that says ``nonlocal total`` and reads ``total`` is reading the enclosing
    scope's value, and the memo key has to move when that value's type does.
    Counting the declaration as a local binding hid exactly that, and the pin
    a stale context had justified stayed on the call site.

    The two halves are kept apart because they resolve differently: a
    ``global`` name skips every intermediate scope and lands on the module's
    binding, so an enclosing scope's same-named local must NOT cancel it.

    :param node: The scope to scan
    :param memo: id(scope) -> the scope and its answer; the tree does not change
                 while it is analysed, so one scope's answer holds for every
                 enclosing one
    :param facts_of: What a scope's own statements bind, declare and read
                     (``_scope_facts``, memoized by the caller)
    :return: (names resolved lexically, names ``global`` forces to the module)
    """
    cached = memo.get(id(node))
    if cached is not None and cached[0] is node:
        return cached[1], cached[2]
    facts = facts_of(node)
    declared_global = facts.declared_global
    bound = facts.bound - declared_global - facts.declared_nonlocal
    args = getattr(node, 'args', None)
    if isinstance(args, ast.arguments):
        bound.update(arg.arg for arg in
                     args.posonlyargs + args.args + args.kwonlyargs)
        bound.update(arg.arg for arg in (args.vararg, args.kwarg) if arg is not None)
    # A nested definition or class binds its name here, unless a ``global``
    # sends the name to the module
    for scope in facts.nested:
        if not isinstance(scope, ast.Lambda) and scope.name not in declared_global:
            bound.add(scope.name)

    free = (facts.loaded - bound) - declared_global
    module_free = facts.loaded & declared_global
    for scope in facts.nested:
        nested_free, nested_module = _scope_free(scope, memo, facts_of)
        free |= nested_free - bound
        module_free |= nested_module
    answer = frozenset(free), frozenset(module_free)
    memo[id(node)] = (node, *answer)
    return answer


#: Separator between a local's name and its segment number in a binding key. No
#: identifier holds it, so a key never collides with a name a script spells
SEGMENT_SEP: Final = '@'

#: Expression nodes that open a scope of their own without being a ``_Scope``
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _plain_name(key: str) -> str:
    """The name a binding key is spelled with in the source."""
    return key.partition(SEGMENT_SEP)[0]


@dataclass(slots=True)
class _SegmentedName:
    """What the scan knows about one local name."""
    #: The block whose own statement opened the segment that is open now, None
    #: when none is
    block: int | None = None
    #: Number of the open segment
    current: int = -1
    #: Every occurrence with the number of the segment it belongs to
    nodes: list[tuple[ast.Name, int]] = field(default_factory=list)
    #: Segment number -> the segment it replaced in its block, None for the
    #: first one a block opens
    parents: list[int | None] = field(default_factory=list)


class _Segments:
    """
    Split the locals of one function into the variables they spell.

    Pine scopes a variable to its block, Python to its function, so two blocks
    that each declare an ``l`` -- a line in one, a label in the other -- reach
    the type pass as ONE name. Joining their types reports a conflict the
    program does not have. A segment is the stretch one such variable lives in:
    it opens at a statement of a block that stores the name without reading it
    (``x = value``, ``x: T = value``, the target of a ``for``), and runs to the
    next such statement of the SAME block or to the block's end. Whatever a
    nested block stores belongs to the segment open around it: a branch that
    assigns leaves the variable holding either value, so it is one variable.

    No value flows between two segments, which is what makes the split hold for
    a hand-written body as well: every occurrence stands in the block of its
    segment, after the store that opened it, and that store reads nothing of
    the name. A name with an occurrence no segment is open for keeps the one
    binding it has always had -- and so does every name a nested scope reaches,
    a parameter, a ``var`` or series declaration, and anything a ``try``, a
    ``match``, a ``del``, an import or a ``global`` touches.

    :param node: The definition to scan
    :param free_of: The names a nested scope reads from outside itself
    """

    def __init__(self, node: ast.FunctionDef | ast.AsyncFunctionDef,
                 free_of: Callable[[_Scope], frozenset[str]]):
        self._free_of = free_of
        self._excluded: set[str] = set()
        self._names: dict[str, _SegmentedName] = {}
        self._blocks = 0
        #: Block -> the names whose open segment it opened
        self._opened: dict[int, list[str]] = {}
        args = node.args
        self._excluded.update(arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs)
        self._excluded.update(arg.arg for arg in (args.vararg, args.kwarg) if arg is not None)
        self._body(node.body)

    def result(self) -> tuple[dict[int, str], dict[str, str]]:
        """
        The binding keys of the names that split.

        :return: id(name node) -> its key, for every occurrence outside the
                 name's first segment, and key -> the key of the segment it
                 replaced
        """
        keys: dict[int, str] = {}
        parents: dict[str, str] = {}
        for name, found in self._names.items():
            if name in self._excluded or len(found.parents) < 2:
                continue
            for node, index in found.nodes:
                if index:
                    keys[id(node)] = _segment_key(name, index)
            for index, parent in enumerate(found.parents):
                if parent is not None:
                    parents[_segment_key(name, index)] = _segment_key(name, parent)
        return keys, parents

    def _plain(self, node: ast.Name) -> None:
        """An occurrence that opens nothing: it belongs to the open segment."""
        name = node.id
        if name in self._excluded:
            return
        found = self._names.get(name)
        if found is None or found.block is None:
            self._excluded.add(name)
            return
        found.nodes.append((node, found.current))

    def _declare(self, node: ast.Name, block: int) -> None:
        """A store of one block's own statement that reads nothing of the name."""
        name = node.id
        if name in self._excluded:
            return
        found = self._names.setdefault(name, _SegmentedName())
        if found.block is None:
            self._opened.setdefault(block, []).append(name)
            found.parents.append(None)
        elif found.block == block:
            found.parents.append(found.current)
        else:
            # A nested block storing into the variable open around it
            found.nodes.append((node, found.current))
            return
        found.block = block
        found.current = len(found.parents) - 1
        found.nodes.append((node, found.current))

    def _exclude(self, node: ast.AST) -> None:
        """Take every name under a node out of the split."""
        self._excluded.update(sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name))

    def _expr(self, node: ast.AST | None) -> None:
        """Take the occurrences of an expression, in source order."""
        if node is None:
            return
        stack: list[ast.AST] = [node]
        while stack:
            current = stack.pop()
            if isinstance(current, ast.Name):
                self._plain(current)
            elif isinstance(current, _SCOPE_NODES):
                self._scope(current)
            elif isinstance(current, _COMPREHENSIONS):
                self._exclude(current)
            else:
                stack.extend(reversed(list(ast_walk.iter_child_nodes(current))))

    def _scope(self, node: _Scope) -> None:
        """A nested scope: what it reaches from here is not split."""
        for header in _scope_header(node):
            self._exclude(header)
        self._excluded.update(self._free_of(node))
        if not isinstance(node, ast.Lambda):
            self._excluded.add(node.name)

    def _store(self, target: ast.expr, value: ast.expr, block: int) -> None:
        """
        Take an assignment target after its value.

        :param target: The target expression
        :param value: The value stored, already taken
        :param block: The block a segment of the target opens in
        """
        names = _target_names(target)
        if names is None:
            self._expr(target)
            return
        read = {sub.id for sub in ast.walk(value) if isinstance(sub, ast.Name)}
        seen: set[str] = set()
        for name in names:
            if name.id in read or name.id in seen:
                self._plain(name)
            else:
                self._declare(name, block)
            seen.add(name.id)

    def _block(self, stmts: list[ast.stmt], block: int) -> None:
        """Scan one statement list, and close the segments it opened."""
        for stmt in stmts:
            self._stmt(stmt, block)
        for name in self._opened.pop(block, ()):
            self._names[name].block = None

    def _new_block(self) -> int:
        self._blocks += 1
        return self._blocks

    def _body(self, stmts: list[ast.stmt]) -> None:
        self._block(stmts, self._new_block())

    def _stmt(self, stmt: ast.stmt, block: int) -> None:
        match stmt:
            case ast.Assign():
                self._expr(stmt.value)
                if len(stmt.targets) == 1:
                    self._store(stmt.targets[0], stmt.value, block)
                else:
                    for target in stmt.targets:
                        self._expr(target)
            case ast.AnnAssign():
                self._expr(stmt.annotation)
                self._expr(stmt.value)
                if stmt.value is None or not isinstance(stmt.target, ast.Name) \
                        or _spells_persistent(stmt.annotation) or _spells_series(stmt.annotation):
                    self._exclude(stmt.target)
                else:
                    self._store(stmt.target, stmt.value, block)
            case ast.For() | ast.AsyncFor():
                self._expr(stmt.iter)
                body = self._new_block()
                self._store(stmt.target, stmt.iter, body)
                self._block(stmt.body, body)
                self._body(stmt.orelse)
            case ast.While():
                self._expr(stmt.test)
                self._body(stmt.body)
                self._body(stmt.orelse)
            case ast.If():
                self._expr(stmt.test)
                self._body(stmt.body)
                self._body(stmt.orelse)
            case ast.With() | ast.AsyncWith():
                for item in stmt.items:
                    self._expr(item.context_expr)
                    self._expr(item.optional_vars)
                self._body(stmt.body)
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                self._scope(stmt)
            case ast.Import() | ast.ImportFrom():
                self._excluded.update((alias.asname or alias.name).split('.')[0]
                                      for alias in stmt.names)
            case ast.Global() | ast.Nonlocal():
                self._excluded.update(stmt.names)
            case _ if isinstance(stmt, ast.Delete) or next(_statement_lists(stmt), None) is not None:
                # A ``try``, a ``match``, a ``del``: nothing under it is split
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Name):
                        self._excluded.add(sub.id)
                    elif isinstance(sub, _SCOPE_NODES):
                        self._scope(sub)
                    elif isinstance(sub, ast.ExceptHandler) and sub.name is not None:
                        self._excluded.add(sub.name)
                    elif isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name is not None:
                        self._excluded.add(sub.name)
                    elif isinstance(sub, ast.MatchMapping) and sub.rest is not None:
                        self._excluded.add(sub.rest)
            case _:
                for child in ast_walk.iter_child_nodes(stmt):
                    self._expr(child)


def _segment_key(name: str, index: int) -> str:
    """
    The key one segment of a name is bound under.

    :param name: The name as the source spells it
    :param index: The segment's number, 0 for the first
    :return: The name itself for the first segment, a numbered key for the rest
    """
    return name if index == 0 else f'{name}{SEGMENT_SEP}{index + 1}'


def _target_names(target: ast.expr) -> list[ast.Name] | None:
    """
    The names an assignment target binds, when names are all it binds.

    :param target: The target expression
    :return: Its names in source order, or None when it stores anywhere else
    """
    if isinstance(target, ast.Name):
        return [target]
    if not isinstance(target, (ast.Tuple, ast.List)):
        return None
    names: list[ast.Name] = []
    for element in target.elts:
        inner = _target_names(element)
        if inner is None:
            return None
        names.extend(inner)
    return names


def _conflicting(left: str, right: str) -> bool:
    """
    Whether two types are ones no single variable holds: what ``_joined`` reports.

    :param left: One type
    :param right: The other
    :return: True when joining them is a conflict
    """
    if is_tuple(left) and is_tuple(right) and len(elements_of(left)) == len(elements_of(right)):
        return any(_conflicting(item, other)
                   for item, other in zip(elements_of(left), elements_of(right)))
    if shape_conflict(left, right) is not None:
        return True
    return join(left, right) == UNKNOWN and left not in _NO_FIT_CHECK and right not in _NO_FIT_CHECK


def _scope_header(node: _Scope) -> list[ast.expr]:
    """
    The parts of a nested scope that are evaluated where it STANDS.

    :param node: The nested definition, class or lambda
    :return: The expressions belonging to the enclosing scope
    """
    out: list[ast.expr] = list(getattr(node, 'decorator_list', ()))
    if isinstance(node, ast.ClassDef):
        out += list(node.bases) + [keyword.value for keyword in node.keywords]
        return out
    args = node.args
    out += list(args.defaults)
    out += [default for default in args.kw_defaults if default is not None]
    out += [arg.annotation
            for arg in args.posonlyargs + args.args + args.kwonlyargs
            if arg.annotation is not None]
    if not isinstance(node, ast.Lambda) and node.returns is not None:
        out.append(node.returns)
    return out


def _called_names(node: ast.AST) -> set[str]:
    """
    Every bare name a subtree calls, its nested definitions included.

    Nested ones count: a module-level helper whose only caller sits three
    scopes down inside another definition is still called by that definition
    as far as walk ORDER is concerned.

    :param node: The subtree to scan
    :return: The bare callee names it mentions
    """
    names: set[str] = set()
    for child in ast_walk.walk(node):
        if isinstance(child, ast.Call):
            callee = child.func
            if isinstance(callee, ast.Name):
                names.add(callee.id)
    return names


def _labelled_lists(stmt: ast.stmt) -> Iterator[tuple[str, list[ast.stmt]]]:
    """
    Every statement list nested directly in one statement, with its label.

    The label names WHICH branch of the statement the list is: ``'body'``,
    ``'orelse'`` or ``'finalbody'`` of an ``if``, a loop or a ``try``,
    ``'handler:<i>'`` of one ``except`` clause, ``'case:<i>'`` of one ``match``
    case. That is what tells two nested positions apart -- see
    ``_mutually_exclusive``.

    :param stmt: The statement to open up
    :return: (branch label, statements) pairs
    """
    for label in ('body', 'orelse', 'finalbody'):
        nested = getattr(stmt, label, None)
        if isinstance(nested, list):
            yield label, nested
    if isinstance(stmt, (ast.Try, ast.TryStar)):
        for index, handler in enumerate(stmt.handlers):
            yield f'handler:{index}', handler.body
    elif isinstance(stmt, ast.Match):
        for index, case in enumerate(stmt.cases):
            yield f'case:{index}', case.body


def _module_statements(body: Sequence[ast.stmt]) -> Iterator[ast.stmt]:
    """
    Every statement that belongs to the MODULE scope, nested ones included.

    An ``if`` or a ``try`` at module level opens no scope, so an import inside
    one binds a module-level name like any other -- which is how a guarded
    import (``try: import x``) is spelled. A ``def`` or a ``class`` does open
    one and is not descended into.

    Source order, which is the order the module RUNS in: a reader of this
    sequence is deciding what a name is bound to, and the last statement to
    bind it is the one that decides.

    :param body: The module's own statements
    :return: Its statements, in source order
    """
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield stmt
        for nested in _statement_lists(stmt):
            yield from _module_statements(nested)


def _statement_lists(stmt: ast.stmt) -> Iterator[list[ast.stmt]]:
    """
    Every statement list nested directly in one statement.

    A ``def`` can live inside an ``if``, a ``for``, a ``try`` or a class body,
    and it is a definition wherever it lives. Walking only the plain top-level
    lists left those functions with no signature at all.

    :param stmt: The statement to open up
    :return: Its nested statement lists
    """
    for _, nested in _labelled_lists(stmt):
        yield nested


def _mutually_exclusive(first: _BranchPath, second: _BranchPath) -> bool:
    """
    Whether one pass of the module body can never reach both positions.

    Source order alone cannot answer that: ``if flag: g = other`` with the call
    in the ``else`` puts the rebinding ABOVE the call and yet no run of the
    module executes them both. What decides it is where the two paths first
    take different branches of the SAME statement: an ``if`` runs one of its
    two branches and a ``match`` one of its cases, so those separate them.

    Nothing else does. A ``try`` body and one of its handlers both run when the
    body raises halfway through -- the body may well have rebound the name
    before it did -- and a loop's ``body`` and its ``orelse`` both run in the
    ordinary case. ``elif`` needs no rule of its own: it is an ``if`` nested in
    the outer one's ``orelse``, which the first-divergence test already covers.

    Paths that never diverge -- one a prefix of the other, or a divergence into
    two different sibling statements -- are sequential, not exclusive.

    :param first: One position's branch path
    :param second: The other position's branch path
    :return: True when no single pass reaches both
    """
    for (stmt, label), (other, other_label) in zip(first, second):
        if stmt is not other:
            return False
        if label != other_label:
            return isinstance(stmt, (ast.If, ast.Match))
    return False


class _BranchIndex:
    """
    Where every statement of one module body stands in its branch structure.

    Built once per module: the branch path of a position is then a lookup, not
    another walk of the tree. Function bodies are left out -- they are other
    scopes, and ``_reaches_def`` answers for the module body alone.

    An UNGUARDED ``match`` case's PATTERN is indexed on the case's own path
    too, not only its body. A capture there binds exactly when that case is
    the one taken, so ``case [g]:`` above ``case _: result = g(1 / 2)`` is as
    exclusive with the call as an assignment in the first case's body would be
    -- the pattern that did not match bound nothing.

    A GUARDED case's pattern is not, and neither is the guard itself. A
    pattern that matched leaves its captures bound even when the guard then
    fails, and the subject goes on to the NEXT case carrying them, so both the
    capture and the guard's walrus fall back to the ``match`` statement's own
    path, which no case is exclusive with.
    """

    __slots__ = ('_entries', '_starts')

    def __init__(self, body: Sequence[ast.stmt]) -> None:
        entries: list[tuple[tuple[int, int], tuple[int, int], _BranchPath]] = []

        def collect(stmts: Sequence[ast.stmt], path: _BranchPath) -> None:
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                start, end = _span(stmt)
                entries.append((start, end, path))
                if isinstance(stmt, ast.Match):
                    for index, case in enumerate(stmt.cases):
                        if case.guard is not None:
                            continue
                        pattern_start, pattern_end = _span(case.pattern)
                        entries.append((pattern_start, pattern_end,
                                        path + ((stmt, f'case:{index}'),)))
                for label, nested in _labelled_lists(stmt):
                    collect(nested, path + ((stmt, label),))

        collect(body, ())
        entries.sort(key=lambda entry: entry[0])
        self._entries = entries
        self._starts = [entry[0] for entry in entries]

    def of(self, position: tuple[int, int]) -> _BranchPath:
        """
        The branch path of the innermost statement covering one position.

        A statement starts before everything nested in it, so the innermost
        cover is the LAST one to start at or before the position -- the ones
        walked past on the way are siblings that already ended above it.

        :param position: A (line, column) pair
        :return: Its branch path, empty when the module body does not cover it
        """
        for index in range(bisect_right(self._starts, position) - 1, -1, -1):
            _, end, path = self._entries[index]
            if position <= end:
                return path
        return ()


def _is_overload(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """
    Whether a definition is one implementation of an ``@overload`` group.

    The decorator is matched by its bare name, however it is spelled: a Pyne
    script imports it as ``overload``, the compiled form may qualify it. A
    ``typing.overload`` stub matches too, and harmlessly -- such a name
    publishes no ``__pyne_bind__`` factory, so the pin never reaches a
    binding.

    :param node: The definition to inspect
    :return: True when it carries an ``overload`` decorator
    """
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Attribute) and target.attr == 'overload':
            return True
        if isinstance(target, ast.Name) and target.id == 'overload':
            return True
    return False


def _imported_as(tree: ast.Module, module: str, name: str) -> set[str]:
    """
    The names a module's statements bind to one name of a module outside PyneCore.

    A class statement spells its base by the name the import binds: PyneComp
    writes a Pine enum's as ``from enum import StrEnum as Enum``, an export
    shim's as ``from typing import Protocol``.

    :param tree: The module being walked
    :param module: The module imported from
    :param name: The name imported from it
    :return: Every name bound to it
    """
    return {alias.asname or alias.name
            for node in ast_walk.walk_statements(tree)
            if isinstance(node, ast.ImportFrom) and node.module == module and not node.level
            for alias in node.names if alias.name == name}


def _is_enum_class(node: ast.ClassDef, enum_bases: set[str]) -> bool:
    """
    Whether a class statement declares a Pine enum.

    :param node: The class statement
    :param enum_bases: The names the module binds to ``enum.StrEnum`` (``_imported_as``)
    :return: True when its one base is such a name
    """
    return len(node.bases) == 1 and isinstance(node.bases[0], ast.Name) \
        and node.bases[0].id in enum_bases


def _is_method(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """
    Whether a definition is a Pine method.

    The decorator is matched by its bare name, however it is spelled: a
    compiled script imports it as ``method`` and may qualify it.

    :param node: The definition to inspect
    :return: True when it carries a ``method`` decorator
    """
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Attribute) and target.attr == 'method':
            return True
        if isinstance(target, ast.Name) and target.id == 'method':
            return True
    return False


def _is_exported(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """
    Whether a definition is a library export.

    The decorator is matched by its bare name, like a method's.

    :param node: The definition to inspect
    :return: True when it carries ``@export``
    """
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Attribute) and target.attr == 'export':
            return True
        if isinstance(target, ast.Name) and target.id == 'export':
            return True
    return False


def _export_proxies(body: Sequence[ast.stmt]) -> dict[str, int]:
    """
    The names a module's own statements bind an ``Exported()`` proxy to.

    :param body: The module body
    :return: Every module-level name assigned one -> how many times
    """
    stores: dict[str, int] = {}
    for stmt in body:
        if isinstance(stmt, ast.Assign) and _is_export_proxy(stmt.value):
            targets = stmt.targets
        elif isinstance(stmt, ast.AnnAssign) and _is_export_proxy(stmt.value):
            targets = [stmt.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                stores[target.id] = stores.get(target.id, 0) + 1
    return stores


def _publishes_nothing(module: str) -> bool:
    """
    Whether an imported module is one no Pine interface can come from.

    ``pynecore`` itself is left out because the lib registry already owns
    those names, and the standard library because it publishes none.

    :param module: Dotted module name an import spells
    :return: True when the import is not worth an interface lookup
    """
    return module == 'pynecore' or module.startswith('pynecore.') or is_stdlib(module)


def _line(node: ast.AST) -> int:
    """
    A node's line, tolerating the synthetic ones.

    Earlier passes emit nodes without positions; the pipeline only fills them
    in at the very end (``transformers/locations.py``), so anything read here
    has to survive their absence.
    """
    return getattr(node, 'lineno', 0)


def _col(node: ast.AST) -> int:
    """A node's column, tolerating the synthetic ones."""
    return getattr(node, 'col_offset', 0)


def _demoted(ty: str) -> str:
    """
    A type with every UNCHECKED in it read as UNKNOWN (``_demote_unchecked``).

    Only a tuple holds one inside: every other shape over an UNCHECKED is
    UNCHECKED as a whole.

    :param ty: Any type
    :return: The type the passes after the inference read
    """
    if ty == UNCHECKED:
        return UNKNOWN
    if UNCHECKED in ty and is_tuple(ty):
        return tuple_of([_demoted(element) for element in elements_of(ty)])
    return ty


def _demoted_impl(impl: ImplSig) -> ImplSig:
    """An implementation's shape with its types demoted (``_demoted``)."""
    return impl._replace(params=tuple(_demoted(param) for param in impl.params),
                         ret=_demoted(impl.ret))


def _demoted_export(export: ExportSig) -> ExportSig:
    """A published signature with its types demoted (``_demoted``)."""
    return replace(export, params=tuple(_demoted(param) for param in export.params),
                   ret=_demoted(export.ret),
                   impls=tuple(_demoted_impl(impl) for impl in export.impls))


def _dotted_span(source: str, line: int, col: int, dotted: str,
                 keyword: bytes) -> tuple[int, int, int, int] | None:
    """
    Where a dotted module name is written in the source.

    The name is read the way the tokenizer reads it: names joined by dots, with
    blanks and backslash continuations allowed around each dot. What is read
    has to spell ``dotted`` exactly, or there is no answer.

    :param source: The module's source text
    :param line: 1-based line the name, or the keyword before it, starts on
    :param col: Its column, in UTF-8 bytes like the parser's
    :param dotted: The dotted name the parser read there
    :param keyword: The keyword the name follows (``b'from'``), or empty when
                    the name itself starts at the position
    :return: (line, column, end line, end column), or None when the source does
             not spell the name there
    """
    data = source.encode('utf-8', 'surrogatepass')
    starts = [0]
    index = 0
    while index < len(data):
        byte = data[index]
        index += 1
        if byte == 0x0D and index < len(data) and data[index] == 0x0A:
            index += 1
        if byte in (0x0A, 0x0D):
            starts.append(index)
    if not 0 < line <= len(starts):
        return None
    at = starts[line - 1] + col
    if keyword:
        if data[at:at + len(keyword)] != keyword:
            return None
        at = _skip_blank(data, at + len(keyword))
    begin = at
    parts: list[bytes] = []
    while True:
        stop = at
        while stop < len(data) and (data[stop] >= 0x80 or data[stop] == 0x5F
                                    or chr(data[stop]).isalnum()):
            stop += 1
        if stop == at:
            return None
        parts.append(data[at:stop])
        after = _skip_blank(data, stop)
        if data[after:after + 1] != b'.':
            break
        at = _skip_blank(data, after + 1)
    if b'.'.join(parts) != dotted.encode('utf-8', 'surrogatepass'):
        return None
    first, last = bisect_right(starts, begin), bisect_right(starts, stop)
    return first, begin - starts[first - 1], last, stop - starts[last - 1]


def _skip_blank(data: bytes, at: int) -> int:
    """
    The first position at or after ``at`` that is no blank between two tokens.

    :param data: The source, UTF-8 encoded
    :param at: Where to start
    :return: The position of the next token's first byte
    """
    while at < len(data):
        if data[at] in b' \t\f':
            at += 1
        elif data[at] == 0x5C and data[at + 1:at + 3] == b'\r\n':
            at += 3
        elif data[at] == 0x5C and data[at + 1:at + 2] in (b'\n', b'\r'):
            at += 2
        else:
            break
    return at


def _span(node: ast.AST) -> tuple[tuple[int, int], tuple[int, int]]:
    """
    The source range one statement covers, as comparable positions.

    A synthetic node has no end either, and an empty span is the honest answer
    for it: nothing can be found inside a statement the parser never saw.

    :param node: The statement to measure
    :return: (start, end), each a (line, column) pair
    """
    start = (_line(node), _col(node))
    end = (getattr(node, 'end_lineno', None) or start[0],
           getattr(node, 'end_col_offset', None) or start[1])
    return start, end


#: Values no fit check has a say about: a lost type, a value of a library that
#: cannot be found, a typeless na, a bare object, and ``None`` -- the na of every
#: object and reference type
_NO_FIT_CHECK = frozenset({UNKNOWN, UNCHECKED, TYPELESS, OBJECT, VOID})

#: The type of an ``hline`` object, the first argument of the hline form of ``fill``
_HLINE: Final = 'o:lib#HLine'


def _fits(declared: str, passed: str) -> bool:
    """
    Whether a value of one type may stand where another is declared.

    An int fits a float slot, a float does not fit an int slot, and so does
    a container of ints a container of floats: an int array, an int matrix,
    and a map of ints under the same key. Any other two shapes fit only when
    they are the same: the declared type has to be what the join comes back
    as.

    :param declared: The declared type
    :param passed: The value's type
    :return: True when the value fits
    """
    if declared in SCALARS and passed.startswith('o:'):
        # A lib constant that IS a scalar (``format.percent`` is a string)
        passed = lib_scalar_classes().get(passed, passed)
    if _holds_ints_for_floats(declared, passed):
        return True
    return shape_conflict(declared, passed) is None and join(declared, passed) == declared


def _holds_ints_for_floats(declared: str, passed: str) -> bool:
    """
    Whether a container of ints stands where the same container of floats is declared.

    A Pine int is a float at run time, so the elements need no conversion.

    :param declared: The declared type
    :param passed: The value's type
    :return: True for an int array, matrix or map value under a float declaration
    """
    if (is_array(declared) and is_array(passed)) or (is_matrix(declared) and is_matrix(passed)):
        return element_of(declared) == FLOAT and element_of(passed) == INT
    if is_map(declared) and is_map(passed):
        return key_of(declared) == key_of(passed) \
            and value_of(declared) == FLOAT and value_of(passed) == INT
    return False


#: Annotation heads that give a name a HISTORY: ``x[n]`` reads a series
_SERIES_HEADS = frozenset({'Series', 'PersistentSeries', 'IBPersistentSeries'})


#: Annotation heads that declare a variable ``var`` (kept across bars)
_PERSISTENT_HEADS = frozenset({'Persistent', 'PersistentSeries', 'IBPersistent',
                               'IBPersistentSeries'})


def _spells_persistent(annotation: ast.expr | None) -> bool:
    """Whether an annotation wraps its type in a persistent head."""
    if annotation is None:
        return False
    return any((isinstance(sub, ast.Name) and sub.id in _PERSISTENT_HEADS)
               or (isinstance(sub, ast.Attribute) and sub.attr in _PERSISTENT_HEADS)
               for sub in ast_walk.walk(annotation))


def _is_export_proxy(value: ast.expr | None) -> bool:
    """Whether a value is ``Exported()``, the module-level proxy of a library export."""
    return isinstance(value, ast.Call) and not value.args and not value.keywords \
        and dotted_name(value.func) == 'Exported'


def _spells_series(annotation: ast.expr | None) -> bool:
    """Whether an annotation wraps its type in a series head."""
    if annotation is None:
        return False
    return any((isinstance(sub, ast.Name) and sub.id in _SERIES_HEADS)
               or (isinstance(sub, ast.Attribute) and sub.attr in _SERIES_HEADS)
               for sub in ast_walk.walk(annotation))


def _call_arity(node: ast.Call) -> int | None:
    """
    How many arguments a call actually passes.

    A keyword argument IS an argument: ``math.round(x, precision=2)`` is the
    two-argument -- float-typed -- form, and counting only ``node.args`` would
    resolve it to the one-argument int overload. An unpacking (``*seq``,
    ``**kw``) makes the count unknowable, which is what None says; the
    overrides and the overload groups then decline to pick rather than pick
    wrong.

    :param node: The call node
    :return: The argument count, or None when an unpacking hides it
    """
    return _arity(node.args, node.keywords)


def _arity(args: Sequence[ast.expr], keywords: Sequence[ast.keyword]) -> int | None:
    """
    How many arguments one argument list passes.

    :param args: The positional arguments
    :param keywords: The keyword arguments
    :return: The count, or None when an unpacking hides it
    """
    if any(isinstance(a, ast.Starred) for a in args):
        return None
    if any(k.arg is None for k in keywords):
        return None
    return len(args) + len(keywords)


def _bound_arg(args: Sequence[ast.expr], keywords: Sequence[ast.keyword], index: int,
               param_names: list[str] | None) -> ast.expr | None:
    """
    The expression bound to one declared parameter position.

    A type-preserving override names the parameter it copies from, and Python
    lets the caller spell that parameter either way, so the keywords have to be
    bound back to their declared position before the position can be read. An
    unpacking hides which position an argument landed on, and is unresolvable.

    :param args: The positional arguments, in order
    :param keywords: The keyword arguments
    :param index: Declared parameter position, 0-based
    :param param_names: The callee's declared parameter order, when it is known
    :return: The bound expression, or None when it cannot be determined
    """
    if any(isinstance(a, ast.Starred) for a in args):
        return None
    if index < len(args):
        return args[index]
    if param_names is None or index >= len(param_names):
        return None
    wanted = param_names[index]
    for keyword in keywords:
        if keyword.arg == wanted:
            return keyword.value
    return None


def _lib_impl_sig(impl: dict[str, Any], slot: int = -1, size: int = -1) -> ImplSig:
    """
    One registry implementation, as the static selection reads it.

    The implementation of a group that dispatches carries what the collector
    measured on the registered one (``measure_dispatchers``): how each
    positional parameter checks a witness, and the fits of both passes over
    every parameter, the keyword-only ones included. Any other one records its
    positional parameters only, so its fits string is exactly as long as
    ``params``, read off the default types.

    ``default_none_ok`` is absent unless the implementation has a literal
    ``None`` default, which is the only default whose fit the annotation's
    None-acceptance decides; where it is absent the flag is never read.

    :param impl: The generated entry of one implementation
    :param slot: Its position in the group's registration order, -1 for none
    :param size: How many implementations the group registers, -1 for unknown
    :return: Its shape
    """
    params = tuple(impl['params'])
    required = len(params) - impl['defaults']
    fits = impl.get('fits')
    if fits is None:
        default_ty = impl.get('default_ty', ())
        none_ok = impl.get('default_none_ok') or [False] * len(default_ty)
        fits = FIT_REQUIRED * required + ''.join(
            default_fit(declared, ty, takes_none)
            for declared, ty, takes_none in zip(params[required:], default_ty, none_ok))
    return ImplSig(params=params, required=required,
                   open_ended=impl.get('vararg') is not None, ret=impl['ret'],
                   fits=fits, names=tuple(impl.get('names') or ()), slot=slot,
                   accepts=tuple(impl.get('accepts') or ()),
                   wide_fits=impl.get('wide_fits', ''), kwarg=bool(impl.get('kwarg')),
                   size=size)


def _lib_impl_sigs(entry: dict[str, Any]) -> list[ImplSig]:
    """
    Every implementation of a registry group, in registration order.

    :param entry: The generated entry of the group
    :return: Their shapes, each with its registration index
    """
    impls = entry['impls']
    return [_lib_impl_sig(impl, slot, len(impls)) for slot, impl in enumerate(impls)]


def _lib_param_takes(declared: str, passed: str) -> bool:
    """Whether a lib parameter may take an argument, as far as its type tells."""
    if passed in _NO_FIT_CHECK:
        return True
    if declared in SCALARS:
        return _fits(declared, passed)
    if declared.startswith('o:'):
        return passed not in SCALARS
    return True


def _fill_arg_name(positional: Sequence[ast.expr], ty_of: Callable[[ast.expr], str],
                   index: int) -> str | None:
    """
    The parameter a positional ``fill`` argument binds to.

    ``fill(a, b, color, title, editable, ...)`` fills with one color, and so does
    the hline form, with the title at the same position. The gradient form
    ``fill(a, b, top_value, bottom_value, top_color, bottom_color, title, ...)``
    is the one the runtime ``fill`` picks for a first argument that is no hline
    and a number third, or an ``na`` third followed by a fifth argument that is no
    bool (``top_color`` where the other forms pass ``editable``; an ``na`` is no
    bool either). Where the types do not tell the forms apart, nothing is bound.
    Only the title matters to the caller.
    """
    first = ty_of(positional[0]) if positional else VOID
    if first == _HLINE:
        return 'title' if index == 3 else None
    third = ty_of(positional[2]) if len(positional) > 2 else VOID
    if third == TYPELESS and len(positional) > 4:
        fifth = ty_of(positional[4])
        if fifth != TYPELESS and fifth in _NO_FIT_CHECK:
            return None
        gradient = fifth != BOOL
    elif third in (UNKNOWN, UNCHECKED, OBJECT):
        return None
    else:
        gradient = third in NUMERIC
    if gradient and first in _NO_FIT_CHECK:
        return None
    return 'title' if index == (6 if gradient else 3) else None


def _alertcondition_arg_name(_positional: Sequence[ast.expr],
                             _ty_of: Callable[[ast.expr], str], index: int) -> str | None:
    """The parameter a positional ``alertcondition(condition, title, message)`` argument binds to."""
    return ('condition', 'title', 'message')[index] if index < 3 else None


#: How the positional arguments of a lib callee that takes ``*args`` bind to the
#: parameters Pine spells for it
_VARARG_NAMES: Final[dict[str, Callable[[Sequence[ast.expr], Callable[[ast.expr], str], int],
                                        str | None]]] = {
    'fill': _fill_arg_name,
    'alertcondition': _alertcondition_arg_name,
}


def _takes_receiver(impl: ImplSig, receiver: str) -> bool:
    """
    Whether a method implementation can take a receiver of a type.

    Only an object of a known class rules anything out: the selector checks
    it against the class the first parameter declares, so an implementation
    declaring another class never runs for it. Any other receiver -- a scalar,
    a container, one of no known class -- is left to every implementation.

    :param impl: The implementation's shape, its receiver the first parameter
    :param receiver: The receiver's type
    :return: True when the implementation may run for the receiver
    """
    if class_of(receiver) is None:
        return True
    if not impl.params:
        return impl.open_ended
    return impl.params[0] in (receiver, UNKNOWN, OBJECT)


def _arity_fits(impl: dict[str, Any], argc: int) -> bool:
    """Whether an overload implementation can take this many positional arguments."""
    if impl.get('vararg') is not None:
        return True
    params = impl['params']
    if impl.get('kwarg'):
        return len(params) - impl['defaults'] <= argc
    return len(params) - impl['defaults'] <= argc <= len(params)


def _takes_keywords(impl: dict[str, Any], keywords: Sequence[ast.keyword]) -> bool:
    """Whether a lib implementation has a parameter for every keyword of a call."""
    if impl.get('kwarg'):
        return True
    names = impl['names']
    return all(keyword.arg is None or keyword.arg in names for keyword in keywords)


def _bound_twice(impl: dict[str, Any], filled: int,
                 keywords: Sequence[ast.keyword]) -> str | None:
    """
    The parameter of a lib implementation a call fills both ways.

    :param impl: The registry entry of the implementation
    :param filled: How many positional arguments the call passes
    :param keywords: The call's keyword arguments
    :return: The first keyword naming a parameter a positional argument fills, or None
    """
    taken = impl['names'][:filled]
    for keyword in keywords:
        if keyword.arg in taken:
            return keyword.arg
    return None


def _own_calls(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Call]:
    """
    Every call site of a function's own body, in source order.

    A nested definition owns its own sites, so the walk stops there; a lambda
    does NOT own one, because the isolation pass anchors a lambda's sites in
    the enclosing function's state vector. The conversion call a value is to be
    wrapped in (``get_widen_site``) is a site too, just before the value itself.

    :param node: The definition to walk
    :return: The call nodes, ordered by their pre-order node id
    """
    calls: list[ast.Call] = []
    stack: list[ast.AST] = list(node.body)
    while stack:
        current = stack.pop()
        site = get_widen_site(current)
        if site is not None:
            calls.append(site)
        if isinstance(current, ast.Call):
            calls.append(current)
        elif isinstance(current, (ast.Name, ast.FunctionDef, ast.AsyncFunctionDef)):
            # A name holds no call, a nested definition owns its own
            continue
        stack.extend(ast_walk.iter_child_nodes(current))
    calls.sort(key=_site_order)
    return calls


def _site_order(call: ast.Call) -> tuple[int, int]:
    """The pre-order position of a call site; a conversion call goes before its value."""
    if get_widens(call) is not None:
        return node_id(call.args[0]) or 0, 0
    return node_id(call) or 0, 1


def _series_params(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[int, ast.arg]]:
    """
    The parameters the series pass gives a history slot, by their position among
    every parameter (the order of a context's parameter types).

    :param node: The definition
    :return: ``(position, parameter)`` pairs
    """
    offset = len(node.args.posonlyargs)
    found: list[tuple[int, ast.arg]] = []
    for i, arg in enumerate(node.args.args):
        annotation = arg.annotation
        if isinstance(annotation, ast.Subscript):
            annotation = annotation.value
        if isinstance(annotation, ast.Name) and annotation.id == 'Series':
            found.append((offset + i, arg))
    return found


def _series_locals(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Name]:
    """
    The targets of a definition's own ``x: Series`` declarations, in source order;
    a nested definition owns its own.

    :param node: The definition
    :return: The target names
    """
    found: list[ast.Name] = []
    stack: list[ast.AST] = list(reversed(node.body))
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                ast.Lambda)):
            continue
        if isinstance(current, ast.AnnAssign) and isinstance(current.target, ast.Name):
            annotation = current.annotation
            if isinstance(annotation, ast.Subscript):
                annotation = annotation.value
            if isinstance(annotation, ast.Name) and annotation.id == 'Series':
                found.append(current.target)
        stack.extend(reversed(list(ast_walk.iter_child_nodes(current))))
    return found


def _history_kind_of(ty: str) -> str | None:
    """
    The history kind of a value of a type: :data:`_COLLECTION_HISTORY` for an
    array, a matrix or a map, otherwise None.

    :param ty: The type
    :return: The kind
    """
    return _COLLECTION_HISTORY if is_array(ty) or is_matrix(ty) or is_map(ty) else None


def _history_kind(params: tuple[str, ...], position: int) -> str | None:
    """
    The history kind of a parameter in one context (:func:`_history_kind_of`).

    :param params: The context's parameter types
    :param position: The parameter's position among them
    :return: The kind
    """
    return _history_kind_of(params[position] if position < len(params) else UNKNOWN)


def _per_context(call: ast.Call) -> bool:
    """Whether a call site's answer differs between the contexts reaching it."""
    return get_pins(call) is not None or get_series_lens(call) is not None \
        or get_widens(call) is not None


def _map_items(node: ast.expr) -> ast.expr | None:
    """
    What an ``x.items()`` call iterates, when the expression is one.

    ``for [key, value] in m`` over a map is the Pine spelling PyneComp emits as
    ``for key, value in m.items()``, and the key and value types live on ``m``.

    :param node: The expression being iterated
    :return: The receiver of the call, or None
    """
    if not isinstance(node, ast.Call) or node.args or node.keywords:
        return None
    func = node.func
    return func.value if isinstance(func, ast.Attribute) and func.attr == 'items' else None


def _enumerated(node: ast.expr) -> ast.expr | None:
    """
    What an ``enumerate(x)`` call iterates, when the expression is one.

    ``for [i, v] in arr`` is the Pine spelling PyneComp emits as
    ``for i, v in enumerate(arr)``, and the element type lives on ``arr``.

    :param node: The expression being iterated
    :return: The enumerated expression, or None
    """
    if not isinstance(node, ast.Call) or len(node.args) != 1:
        return None
    return node.args[0] if dotted_name(node.func) == 'enumerate' else None
