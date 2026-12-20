//! Port of `transformers/security_reach.py`: which `request.security` calls
//! TradingView knows of before the first bar.
//!
//! TradingView decides it from where a call stands, not from whether it runs.
//! MEASURED (CAPITALCOM:EURUSD 30, 2026-12-09, chart-feed calls with
//! `calc_bars_count = 42` and "240" calls plotting their `bar_index`):
//!
//! - A GUARD is what stands between a call and its unconditional execution in its
//!   function: an `if` / `else`, a ternary, a `switch`, the later operands of `and` /
//!   `or`, a loop. A guard is SERIES when its condition is series (`close > 0`,
//!   `barstate.islast`, `on and close > 0`), and every loop is one; it is SIMPLE
//!   when its condition is an input or simple value (`on = input.bool(...)`,
//!   `timeframe.isintraday`); `if true` is no guard. A path from the script entry
//!   to a call, through function and method calls, has the guards of every
//!   construct enclosing it along the way.
//! - A call is STATIC when some path to it has no guard at all, or at least one
//!   series guard (simple guards beside it do not matter, in any nesting order and
//!   whether they hold or not). Its request is registered before the first bar,
//!   and a static chart-feed `calc_bars_count` limits the whole script, even when
//!   the call never runs.
//! - A call is DYNAMIC when every path to it has simple guards only. It registers
//!   nothing: when it runs, it reads its feed as it is, and it creates the feed
//!   with its own request only when nothing did before it.
//! - A call in a function nothing calls, or in a method overload or an
//!   instantiation no call binds to, is neither.
//!
//! [`ReachWalker`] walks a module from its entries and gives every
//! `request.security` and `request.security_lower_tf` call the PATH STATES it is
//! reached with (a lower-timeframe call's count widens its feed by the same rules,
//! INFERRED from the higher-timeframe measurements; it never limits the script):
//! [`PLAIN`] (no
//! guard), [`SIMPLE_ONLY`] (simple guards only) and [`SERIES_GUARDED`]; a call is
//! static when one of them is not [`SIMPLE_ONLY`] ([`is_static`]).
//!
//! A guard's qualifier is decided with the Pine qualifier rules of
//! [`crate::pine_qualifier`], over the Pyne tree as the security step sees it. What
//! the rules cannot decide is series: an object field, a history or collection
//! read, a call of anything but a lib function, a Python builtin or a script
//! function returning one simple expression, a name bound more than once. A simple
//! guard taken for series makes a dynamic call static, which limits the script
//! where TradingView runs it whole; the opposite error would run more bars than
//! TradingView. Either is a whole-chart difference, and the series rules follow
//! Pine's own: a value Pine cannot prove simple IS series there.
//!
//! Which function a call reaches is decided the other way round: a call whose
//! target the walk cannot prove is not followed. A method call dispatched on a
//! receiver that may be a builtin object (`core.pine_method.method_call` hands an
//! array, a map, a drawing to the lib method of its name) is followed only on a
//! receiver of a known scalar kind, and a call of an overloaded function only to
//! the one overload its argument kinds select. TradingView measurably leaves a
//! method alone that only an array reaches, and an overload no call selects (TV
//! probes p11, p12).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use indexmap::IndexMap;
use pyne_ast::walk::{children, walk};
use pyne_ast::{Ast, BoolOperator, Category, Constant, Int, Kind, NodeId, Operator, UnaryOperator};

use super::collection::{function_args, function_body, function_name, is_function};
use super::predicates::{is_security_call, is_security_lower_tf_call};
use crate::data::{is_stdlib, lib_names};
use crate::pine_qualifier::{
    CONST, SERIES, SIMPLE, builtin_call_qualifier, lib_call_qualifier, lib_value_qualifier,
};
use crate::pine_type_rules::METHOD_NAMESPACES;
use crate::steps::dynamic_default::{function_parts, is_script_entry};
use crate::steps::security_instantiation::instance_origin;

/// A path with no guard
pub(crate) const PLAIN: u8 = 0;
/// A path whose guards are all simple
pub(crate) const SIMPLE_ONLY: u8 = 1;
/// A path with at least one series guard
pub(crate) const SERIES_GUARDED: u8 = 2;

/// The path states a call or a library function is reached with.
pub(crate) type States = BTreeSet<u8>;

/// The kind of value an expression gives (see [`ReachWalker::kind`]).
type ValueKind = Option<&'static str>;

/// What a parameter holds in one walk: its qualifier and its kind.
type Param = (u8, ValueKind);

/// The scalar kinds a value can be told by (`_SCALAR_KINDS`)
const SCALAR_KINDS: [&str; 5] = ["int", "float", "bool", "string", "color"];

/// Annotation heads that wrap the annotated type (`_WRAPPERS`)
const WRAPPERS: [&str; 5] = ["Series", "Simple", "Const", "Persistent", "IBPersistent"];

/// The state of a path that goes on under one more guard (the stronger one).
pub(crate) fn combine(state: u8, guard: u8) -> u8 {
    state.max(guard)
}

/// Whether a call reached with `states` is registered before the first bar.
pub(crate) fn is_static(states: &States) -> bool {
    states.contains(&PLAIN) || states.contains(&SERIES_GUARDED)
}

/// Every function a statement list defines, by name, overloads in order (`def_lists`).
pub(crate) fn def_lists(ast: &Ast, body: &[NodeId]) -> IndexMap<String, Vec<NodeId>> {
    let mut defs: IndexMap<String, Vec<NodeId>> = IndexMap::new();
    for &stmt in body {
        if is_function(ast.kind(stmt)) {
            defs.entry(function_name(ast, stmt).to_string()).or_default().push(stmt);
        }
    }
    defs
}

/// The names the module's top-level imports of a script library bind
/// (`library_names`).
///
/// A script library is any imported module that is neither part of PyneCore nor of
/// the standard library: a Pine library compiled to Pyne (`import lib.tv.ta.v7 as
/// ta`) or a hand-written one.
pub(crate) fn library_names(ast: &Ast, module: NodeId) -> HashSet<String> {
    let Kind::Module { body, .. } = ast.kind(module) else { unreachable!("no module") };
    let mut names = HashSet::new();
    for &stmt in body {
        match ast.kind(stmt) {
            Kind::Import { names: aliases, .. } => {
                for &alias in aliases {
                    let Kind::Alias { name, asname } = ast.kind(alias) else { continue };
                    let root = name.split('.').next().unwrap_or(name);
                    if root != "pynecore" && !is_stdlib(root) {
                        names.insert(asname.clone().unwrap_or_else(|| root.to_string()));
                    }
                }
            }
            Kind::ImportFrom { module: Some(from), names: aliases, level, .. }
                if !from.is_empty() && level.unwrap_or(0) == 0 =>
            {
                let root = from.split('.').next().unwrap_or(from);
                if root == "pynecore" || is_stdlib(root) {
                    continue;
                }
                for &alias in aliases {
                    let Kind::Alias { name, asname } = ast.kind(alias) else { continue };
                    names.insert(asname.clone().unwrap_or_else(|| name.clone()));
                }
            }
            _ => {}
        }
    }
    names
}

/// Whether a script entry is a library's (`@script.library`, `is_library_entry`).
pub(crate) fn is_library_entry(ast: &Ast, function: NodeId) -> bool {
    let Some((_, _, decorators)) = function_parts(ast.kind(function)) else {
        return false;
    };
    decorators.iter().any(|&decorator| {
        let target = match ast.kind(decorator) {
            Kind::Call { func, .. } => *func,
            _ => decorator,
        };
        matches!(ast.kind(target), Kind::Attribute { attr, .. } if attr == "library")
    })
}

/// The names the module's top-level imports bind (`_imported_names`).
fn imported_names(ast: &Ast, body: &[NodeId]) -> HashSet<String> {
    let mut names = HashSet::new();
    for &stmt in body {
        let (Kind::Import { names: aliases, .. } | Kind::ImportFrom { names: aliases, .. }) =
            ast.kind(stmt)
        else {
            continue;
        };
        for &alias in aliases {
            if let Kind::Alias { name, asname } = ast.kind(alias) {
                names.insert(match asname {
                    Some(asname) => asname.clone(),
                    None => name.split('.').next().unwrap_or(name).to_string(),
                });
            }
        }
    }
    names
}

/// The registry key a `lib.a.b` chain names, `None` for anything else (`_lib_key`).
fn lib_key(ast: &Ast, mut node: NodeId) -> Option<String> {
    let mut path: Vec<&str> = Vec::new();
    while let Kind::Attribute { value, attr, .. } = ast.kind(node) {
        path.push(attr);
        node = *value;
    }
    if path.is_empty() || !matches!(ast.kind(node), Kind::Name { id, .. } if id == "lib") {
        return None;
    }
    path.reverse();
    Some(path.join("."))
}

/// Whether an expression reads a lib value the registry qualifies series
/// (`lib.close`, `lib.bar_index`), anywhere in it (`reads_series_lib_value`).
pub(crate) fn reads_series_lib_value(ast: &Ast, node: NodeId) -> bool {
    let names = lib_names();
    walk(ast, node).into_iter().any(|sub| {
        if !matches!(ast.kind(sub), Kind::Attribute { .. }) {
            return false;
        }
        let Some(key) = lib_key(ast, sub) else { return false };
        names.get(&key).is_some_and(|entry| {
            entry.kind == "value"
                && lib_value_qualifier(&key, entry.ty.as_deref().unwrap_or_default()) == SERIES
        })
    })
}

/// The name a subscript head or an annotation spells, `""` for anything else (`_head`).
fn head(ast: &Ast, node: NodeId) -> &str {
    match ast.kind(node) {
        Kind::Name { id, .. } => id,
        Kind::Attribute { attr, .. } => attr,
        _ => "",
    }
}

/// The kind an annotation names, `None` for none or one it does not tell
/// (`_annotation_kind`).
fn annotation_kind(ast: &Ast, node: Option<NodeId>) -> ValueKind {
    let node = node?;
    match ast.kind(node) {
        Kind::Constant { .. } => None,
        Kind::Subscript { value, slice, .. } => {
            if WRAPPERS.contains(&head(ast, *value)) {
                annotation_kind(ast, Some(*slice))
            } else {
                Some("object")
            }
        }
        _ => match head(ast, node) {
            "" => None,
            "int" => Some("int"),
            "float" => Some("float"),
            "bool" => Some("bool"),
            "str" => Some("string"),
            "Color" | "color" => Some("color"),
            _ => Some("object"),
        },
    }
}

/// The strongest qualifier an annotation lets a parameter take (`_annotation_bound`).
fn annotation_bound(ast: &Ast, mut node: Option<NodeId>) -> u8 {
    while let Some(Kind::Subscript { value, slice, .. }) = node.map(|node| ast.kind(node)) {
        match head(ast, *value) {
            "Const" => return CONST,
            "Simple" => return SIMPLE,
            _ => node = Some(*slice),
        }
    }
    SERIES
}

/// The kind of a registry type code (`_ret_kind`).
fn ret_kind(code: Option<&str>) -> ValueKind {
    let code = code?;
    if code.starts_with('o') {
        return Some("object");
    }
    match code {
        "i" => Some("int"),
        "f" => Some("float"),
        "b" => Some("bool"),
        "s" => Some("string"),
        "c" => Some("color"),
        _ => None,
    }
}

/// Whether a function is declared a Pine method (`@method`, `_is_method_def`).
fn is_method_def(ast: &Ast, function: NodeId) -> bool {
    let Some((_, _, decorators)) = function_parts(ast.kind(function)) else {
        return false;
    };
    decorators.iter().any(|&decorator| {
        let target = match ast.kind(decorator) {
            Kind::Call { func, .. } => *func,
            _ => decorator,
        };
        head(ast, target) == "method"
    })
}

/// Whether an attribute call reads its function off a namespace, not a value
/// (`_is_namespace`).
///
/// `lib.ta.sma(...)` calls the lib's `ta.sma`, never a script method named `sma`. A
/// `lib` chain is a namespace when the whole callee path is a lib name
/// (`lib.strategy.closedtrades.profit`, whose receiver is a value too) or when the
/// receiver is not a value the lib registry lists (`lib.close`,
/// `lib.syminfo.tickerid` are). Any other chain is rooted at an imported module (a
/// library) when its root is imported, a value otherwise.
fn is_namespace(ast: &Ast, func: NodeId, imported: &HashSet<String>) -> bool {
    let Kind::Attribute { value, attr, .. } = ast.kind(func) else { return false };
    let mut path: Vec<&str> = Vec::new();
    let mut node = *value;
    while let Kind::Attribute { value, attr, .. } = ast.kind(node) {
        path.push(attr);
        node = *value;
    }
    let Kind::Name { id, .. } = ast.kind(node) else { return false };
    if id == "lib" {
        path.reverse();
        let receiver = path.join(".");
        let names = lib_names();
        return names.contains_key(&format!("{receiver}.{attr}"))
            || names.get(&receiver).is_none_or(|entry| entry.kind != "value");
    }
    imported.contains(id)
}

/// The library function a call reads off a library binding, as `(binding, path)`
/// (`_library_link`).
///
/// `el.f(...)` as `("el", "f")` and `method_call(el.f, ...)` the same; a function
/// imported by name is resolved by [`ReachWalker::call`] after the module's own
/// functions, which shadow it.
fn library_link(ast: &Ast, call: NodeId, libraries: &HashSet<String>) -> Option<(String, String)> {
    let Kind::Call { func, args, .. } = ast.kind(call) else { return None };
    let mut func = *func;
    if matches!(ast.kind(func), Kind::Name { id, .. } if id == "method_call")
        && let Some(&first) = args.first()
        && matches!(ast.kind(first), Kind::Attribute { .. })
    {
        func = first;
    }
    if !matches!(ast.kind(func), Kind::Attribute { .. }) {
        return None;
    }
    let mut path: Vec<&str> = Vec::new();
    while let Kind::Attribute { value, attr, .. } = ast.kind(func) {
        path.push(attr);
        func = *value;
    }
    let Kind::Name { id, .. } = ast.kind(func) else { return None };
    if !libraries.contains(id) {
        return None;
    }
    path.reverse();
    Some((id.clone(), path.join(".")))
}

/// Whether a node opens a scope of its own, which [`own_nodes`] does not enter.
fn is_scope(kind: &Kind) -> bool {
    is_function(kind) || matches!(kind, Kind::ClassDef { .. } | Kind::Lambda { .. })
}

/// `node` and every node under it, without the bodies of nested definitions
/// (`_own_nodes`): a nested definition is yielded but not entered, `node` itself
/// always is.
fn own_nodes(ast: &Ast, node: NodeId) -> Vec<NodeId> {
    let mut out = Vec::new();
    let mut stack = vec![node];
    while let Some(current) = stack.pop() {
        out.push(current);
        for child in children(ast, current) {
            if is_scope(ast.kind(child)) {
                out.push(child);
                continue;
            }
            stack.push(child);
        }
    }
    out
}

/// Python's truth value of a constant.
fn truthy(value: &Constant) -> bool {
    match value {
        Constant::None => false,
        Constant::Bool(flag) => *flag,
        Constant::Int(Int::Small(number)) => *number != 0,
        Constant::Int(Int::Big(_)) => true,
        Constant::Float(number) => *number != 0.0,
        Constant::Complex { real, imag } => *real != 0.0 || *imag != 0.0,
        Constant::Str(text) => !text.is_empty(),
        Constant::Bytes(bytes) => !bytes.is_empty(),
        Constant::Ellipsis => true,
        Constant::Tuple(items) | Constant::FrozenSet(items) => !items.is_empty(),
    }
}

/// Whether a node is an expression.
fn is_expr(ast: &Ast, node: NodeId) -> bool {
    ast.kind(node).class().category == Category::Expr
}

/// One binding of a name: the bound expression and its annotation, `None` for a
/// binding that is no assignment.
type Binding = Option<(NodeId, Option<NodeId>)>;

/// The names a function body (or a module) binds, and how (`_Bindings`).
///
/// `values[name]` holds one entry per binding: the bound expression and its
/// annotation for an assignment, a persistent one (a Pine `var` / `varip`) included,
/// `None` for any other binding (an augmented assignment, a loop target, an
/// unpacking, an import).
/// `defs` and `classes` are the functions and classes it defines.
#[derive(Default)]
struct Bindings {
    values: HashMap<String, Vec<Binding>>,
    defs: HashSet<String>,
    classes: HashSet<String>,
}

impl Bindings {
    fn new(ast: &Ast, body: &[NodeId]) -> Bindings {
        let mut bindings = Bindings::default();
        for &stmt in body {
            if is_scope(ast.kind(stmt)) {
                // Its own body is a scope of its own
                bindings.bind(ast, stmt);
                continue;
            }
            for node in own_nodes(ast, stmt) {
                bindings.bind(ast, node);
            }
        }
        bindings
    }

    /// Whether the body binds `name` in any way.
    fn binds(&self, name: &str) -> bool {
        self.values.contains_key(name) || self.defs.contains(name) || self.classes.contains(name)
    }

    fn push(&mut self, name: &str, value: Binding) {
        self.values.entry(name.to_string()).or_default().push(value);
    }

    fn add(&mut self, ast: &Ast, target: NodeId, value: Binding) {
        match ast.kind(target) {
            Kind::Name { id, .. } => self.push(id, value),
            Kind::Tuple { elts, .. } | Kind::List { elts, .. } => {
                for &element in elts {
                    self.add(ast, element, None);
                }
            }
            Kind::Starred { value, .. } => self.add(ast, *value, None),
            _ => {}
        }
    }

    fn bind(&mut self, ast: &Ast, node: NodeId) {
        match ast.kind(node) {
            Kind::FunctionDef { name, .. } | Kind::AsyncFunctionDef { name, .. } => {
                self.defs.insert(name.clone());
            }
            Kind::ClassDef { name, .. } => {
                self.classes.insert(name.clone());
            }
            Kind::Assign { targets, value, .. } => {
                let single = targets.len() == 1;
                for &target in targets {
                    self.add(ast, target, single.then_some((*value, None)));
                }
            }
            Kind::AnnAssign { target, annotation, value: Some(value), .. } => {
                self.add(ast, *target, Some((*value, Some(*annotation))));
            }
            Kind::NamedExpr { target, value } => self.add(ast, *target, Some((*value, None))),
            Kind::AugAssign { target, .. }
            | Kind::For { target, .. }
            | Kind::AsyncFor { target, .. } => self.add(ast, *target, None),
            Kind::WithItem { optional_vars: Some(vars), .. } => self.add(ast, *vars, None),
            Kind::Import { names, .. } | Kind::ImportFrom { names, .. } => {
                for &alias in names {
                    if let Kind::Alias { name, asname } = ast.kind(alias) {
                        let bound = match asname {
                            Some(asname) => asname.as_str(),
                            None => name.split('.').next().unwrap_or(name),
                        };
                        self.push(bound, None);
                    }
                }
            }
            Kind::Global { names } | Kind::Nonlocal { names } => {
                for name in names {
                    self.push(name, None);
                    self.push(name, None);
                }
            }
            Kind::ExceptHandler { name: Some(name), .. }
            | Kind::MatchAs { name: Some(name), .. }
            | Kind::MatchStar { name: Some(name) }
            | Kind::MatchMapping { rest: Some(name), .. }
                if !name.is_empty() =>
            {
                self.push(name, None);
            }
            _ => {}
        }
    }
}

/// The identity of a frame: its function, what its parameters hold, and its
/// enclosing frame's identity.
#[derive(PartialEq, Eq, Hash)]
struct FrameKey {
    func: NodeId,
    params: Vec<(String, Param)>,
    parent: Option<FrameId>,
}

/// A [`FrameKey`] as the walker interned it ([`ReachWalker::frame`]): frames with
/// equal keys have the same id, so the id stands for the key wherever frames are
/// compared.
type FrameId = u32;

/// One walked function: its definition, what its parameters hold, its enclosing
/// frame (`_Frame`).
struct Frame {
    func: NodeId,
    /// Per parameter, its qualifier and kind in this walk
    params: HashMap<String, Param>,
    parent: Option<Rc<Frame>>,
    key: FrameId,
}

/// A settled answer of [`ReachWalker::guarded`]: a qualifier or a kind.
#[derive(Clone, Copy)]
enum Settled {
    Qual(u8),
    Kind(ValueKind),
}

/// What [`ReachWalker::guarded`] evaluates: a qualifier or a kind.
trait Answer: Copy {
    fn settle(self) -> Settled;
    fn of(settled: Settled) -> Self;
}

impl Answer for u8 {
    fn settle(self) -> Settled {
        Settled::Qual(self)
    }

    fn of(settled: Settled) -> u8 {
        let Settled::Qual(qual) = settled else {
            unreachable!("a kind settled under a qualifier key")
        };
        qual
    }
}

impl Answer for ValueKind {
    fn settle(self) -> Settled {
        Settled::Kind(self)
    }

    fn of(settled: Settled) -> ValueKind {
        let Settled::Kind(kind) = settled else {
            unreachable!("a qualifier settled under a kind key")
        };
        kind
    }
}

/// The functions a body defines, and the frame the body belongs to (`None`: the
/// module) (`_Scope`).
struct Scope {
    defs: Rc<Defs>,
    frame: Option<Rc<Frame>>,
}

/// The functions a body defines, by name, overloads in order ([`def_lists`]).
type Defs = IndexMap<String, Vec<NodeId>>;

/// The scopes enclosing a walked body, innermost first.
type Scopes = Vec<Rc<Scope>>;

/// A function a library exports, with the scopes enclosing it and the frame of the
/// function defining it (see [`ReachWalker::library_roots`]).
pub(crate) struct Root {
    pub(crate) func: NodeId,
    outer: Scopes,
    parent: Option<Rc<Frame>>,
}

/// Where a name read in a frame is bound (`_resolve`).
enum Resolved {
    /// A parameter of a frame, with what it holds
    Param(Param),
    /// A binding of a frame's function (`None`: the module) and that body's bindings
    Bound(Option<Rc<Frame>>, Rc<Bindings>),
    /// Bound nowhere in the module: a builtin, a lib function or a type name
    Free,
}

/// How an overload takes the arguments of a call (`_match`).
#[derive(PartialEq, Eq)]
enum Verdict {
    Exact,
    Compatible,
}

/// Walk a module from its entries, or a library from its functions (`ReachWalker`).
///
/// [`ReachWalker::calls`] gets the path states of every `request.security` call
/// reached, by call node; [`ReachWalker::links`] the path states of every library
/// function reached, by `(binding, attribute path)`: `el.f(...)` as `("el", "f")`, a
/// function imported by name, `f(...)`, as `("f", "")`, and `method_call(el.f, ...)`
/// like `el.f(...)`.
pub(crate) struct ReachWalker<'a> {
    ast: &'a Ast,
    module: NodeId,
    imported: HashSet<String>,
    libraries: HashSet<String>,
    module_bindings: Rc<Bindings>,
    module_scope: Rc<Scope>,
    pub(crate) calls: HashMap<NodeId, States>,
    pub(crate) links: BTreeMap<(String, String), States>,
    bindings: HashMap<NodeId, Rc<Bindings>>,
    /// The [`def_lists`] of the module's and each function's body, by its node
    defs: HashMap<NodeId, Rc<Defs>>,
    /// Per loop, `try` or `match` statement, whether a `return` / `raise` stands in
    /// it outside nested definitions
    exits: HashMap<NodeId, bool>,
    /// Per function, the value of its one `return` when that is its last statement
    single_returns: HashMap<NodeId, Option<NodeId>>,
    /// The id of every frame key built so far, kept across [`ReachWalker::reset`]
    frame_keys: HashMap<FrameKey, FrameId>,
    visited: HashSet<(FrameId, u8)>,
    pending: Vec<(Rc<Frame>, Scopes, u8)>,
    /// The bindings and calls under evaluation, against a cycle: a name's qualifier
    /// (`name`), its kind (`#name`) and a call's qualifier (`""`)
    visiting: HashSet<(Option<FrameId>, String)>,
    /// The answers of the keys evaluated with no cycle cut under them
    settled: HashMap<(Option<FrameId>, String), Settled>,
    /// How many evaluations a cycle has cut so far
    cycle_cuts: usize,
}

impl<'a> ReachWalker<'a> {
    /// A walker of `module`, before any of its functions is lowered.
    pub(crate) fn new(ast: &'a Ast, module: NodeId) -> ReachWalker<'a> {
        let Kind::Module { body, .. } = ast.kind(module) else { unreachable!("no module") };
        let module_defs = Rc::new(def_lists(ast, body));
        ReachWalker {
            ast,
            module,
            imported: imported_names(ast, body),
            libraries: library_names(ast, module),
            module_bindings: Rc::new(Bindings::new(ast, body)),
            module_scope: Rc::new(Scope { defs: module_defs.clone(), frame: None }),
            calls: HashMap::new(),
            links: BTreeMap::new(),
            bindings: HashMap::new(),
            defs: HashMap::from([(module, module_defs)]),
            exits: HashMap::new(),
            single_returns: HashMap::new(),
            frame_keys: HashMap::new(),
            visited: HashSet::new(),
            pending: Vec::new(),
            visiting: HashSet::new(),
            settled: HashMap::new(),
            cycle_cuts: 0,
        }
    }

    /// The frame of `func` with `params`, enclosed in `parent`.
    fn frame(
        &mut self,
        func: NodeId,
        params: HashMap<String, Param>,
        parent: Option<Rc<Frame>>,
    ) -> Rc<Frame> {
        let mut sorted: Vec<(String, Param)> =
            params.iter().map(|(name, param)| (name.clone(), *param)).collect();
        sorted.sort();
        let key =
            FrameKey { func, params: sorted, parent: parent.as_ref().map(|parent| parent.key) };
        let next = FrameId::try_from(self.frame_keys.len()).expect("frame overflow");
        let key = *self.frame_keys.entry(key).or_insert(next);
        Rc::new(Frame { func, params, parent, key })
    }

    // --- Starts ---

    /// The module's script entries.
    pub(crate) fn entries(&self) -> Vec<NodeId> {
        self.module_scope
            .defs
            .values()
            .flatten()
            .copied()
            .filter(|&func| is_script_entry(self.ast, func))
            .collect()
    }

    /// The frame a script entry runs in: the runner calls it on every bar with its
    /// parameter defaults, the script's inputs.
    fn entry_frame(&mut self, entry: NodeId) -> Rc<Frame> {
        let ast = self.ast;
        let Kind::Arguments { posonlyargs, args, kwonlyargs, kw_defaults, defaults, .. } =
            ast.kind(function_args(ast, entry))
        else {
            unreachable!("no arguments")
        };
        let positional: Vec<NodeId> = posonlyargs.iter().chain(args).copied().collect();
        let mut aligned: Vec<Option<NodeId>> =
            vec![None; positional.len().saturating_sub(defaults.len())];
        aligned.extend(defaults.iter().map(|&default| Some(default)));
        let mut params = HashMap::new();
        let pairs = positional
            .iter()
            .copied()
            .zip(aligned)
            .chain(kwonlyargs.iter().copied().zip(kw_defaults.iter().copied()));
        for (arg, default) in pairs {
            let Kind::Arg { arg: name, annotation, .. } = ast.kind(arg) else { unreachable!() };
            let annotated = annotation_kind(ast, *annotation);
            let param = match default {
                None => (SIMPLE, annotated),
                Some(default) => {
                    (self.qual(default, None), annotated.or_else(|| self.kind(default, None)))
                }
            };
            params.insert(name.clone(), param);
        }
        self.frame(entry, params, None)
    }

    /// Walk from a script entry, unguarded.
    pub(crate) fn walk_entry(&mut self, entry: NodeId) {
        let frame = self.entry_frame(entry);
        let scopes = vec![self.module_scope.clone()];
        self.walk(frame, scopes, PLAIN);
    }

    /// Walk from a library function as the importing script calls it, unguarded.
    ///
    /// The arguments are the script's, unknown here: a parameter is as strong as its
    /// annotation lets it be, of the kind its annotation names.
    pub(crate) fn walk_root(&mut self, root: &Root) {
        let ast = self.ast;
        let Kind::Arguments { posonlyargs, args, kwonlyargs, .. } =
            ast.kind(function_args(ast, root.func))
        else {
            unreachable!("no arguments")
        };
        let mut params = HashMap::new();
        for &arg in posonlyargs.iter().chain(args).chain(kwonlyargs) {
            let Kind::Arg { arg: name, annotation, .. } = ast.kind(arg) else { unreachable!() };
            params.insert(
                name.clone(),
                (annotation_bound(ast, *annotation), annotation_kind(ast, *annotation)),
            );
        }
        let frame = self.frame(root.func, params, root.parent.clone());
        self.walk(frame, root.outer.clone(), PLAIN);
    }

    /// The functions a library exports, each with its enclosing scopes and frame.
    ///
    /// A function the library entry defines, named as the script calls it (`el.f`),
    /// and one at module level.
    pub(crate) fn library_roots(&mut self) -> Vec<Root> {
        let mut roots = Vec::new();
        for entry in self.entries() {
            let frame = self.entry_frame(entry);
            let scope = Rc::new(Scope { defs: self.defs_of(entry), frame: Some(frame.clone()) });
            for &func in scope.defs.values().flatten() {
                roots.push(Root {
                    func,
                    outer: vec![scope.clone(), self.module_scope.clone()],
                    parent: Some(frame.clone()),
                });
            }
        }
        for &func in self.module_scope.defs.values().flatten() {
            if !is_script_entry(self.ast, func) {
                roots.push(Root { func, outer: vec![self.module_scope.clone()], parent: None });
            }
        }
        roots
    }

    /// Forget what the walks so far found, to walk from another start.
    pub(crate) fn reset(&mut self) {
        self.calls.clear();
        self.links.clear();
        self.visited.clear();
    }

    fn walk(&mut self, frame: Rc<Frame>, outer: Scopes, state: u8) {
        self.pending.push((frame, outer, state));
        while let Some((current, scopes, current_state)) = self.pending.pop() {
            if !self.visited.insert((current.key, current_state)) {
                continue;
            }
            let body = function_body(self.ast, current.func);
            let mut own = vec![Rc::new(Scope {
                defs: self.defs_of(current.func),
                frame: Some(current.clone()),
            })];
            own.extend(scopes);
            self.body(body, &current, &own, current_state);
        }
    }

    /// The [`def_lists`] of the module's body or of a function's.
    fn defs_of(&mut self, owner: NodeId) -> Rc<Defs> {
        let ast = self.ast;
        self.defs
            .entry(owner)
            .or_insert_with(|| Rc::new(def_lists(ast, function_body(ast, owner))))
            .clone()
    }

    // --- Statements ---

    fn body(&mut self, body: &[NodeId], frame: &Rc<Frame>, scopes: &[Rc<Scope>], mut state: u8) {
        for &stmt in body {
            self.stmt(stmt, frame, scopes, state);
            if matches!(self.ast.kind(stmt), Kind::Return { .. } | Kind::Raise { .. }) {
                return;
            }
            if let Some(exit_guard) = self.exit_guard(stmt, frame) {
                state = combine(state, exit_guard);
            }
        }
    }

    fn stmt(&mut self, stmt: NodeId, frame: &Rc<Frame>, scopes: &[Rc<Scope>], state: u8) {
        let ast = self.ast;
        match ast.kind(stmt) {
            Kind::FunctionDef { .. } | Kind::AsyncFunctionDef { .. } | Kind::ClassDef { .. } => {}
            Kind::If { test, body, orelse } => {
                self.expr(*test, frame, scopes, state);
                let inner = combine(state, self.guard(*test, frame));
                self.body(body, frame, scopes, inner);
                self.body(orelse, frame, scopes, inner);
            }
            Kind::For { iter, body, orelse, .. } | Kind::AsyncFor { iter, body, orelse, .. } => {
                self.expr(*iter, frame, scopes, state);
                self.body(body, frame, scopes, SERIES_GUARDED);
                self.body(orelse, frame, scopes, SERIES_GUARDED);
            }
            Kind::While { test, body, orelse } => {
                self.expr(*test, frame, scopes, state);
                self.body(body, frame, scopes, SERIES_GUARDED);
                self.body(orelse, frame, scopes, SERIES_GUARDED);
            }
            Kind::Try { body, handlers, orelse, finalbody }
            | Kind::TryStar { body, handlers, orelse, finalbody } => {
                self.body(body, frame, scopes, state);
                for &handler in handlers {
                    if let Kind::ExceptHandler { body, .. } = ast.kind(handler) {
                        self.body(body, frame, scopes, SERIES_GUARDED);
                    }
                }
                self.body(orelse, frame, scopes, state);
                self.body(finalbody, frame, scopes, state);
            }
            Kind::With { items, body, .. } | Kind::AsyncWith { items, body, .. } => {
                for &item in items {
                    if let Kind::WithItem { context_expr, .. } = ast.kind(item) {
                        self.expr(*context_expr, frame, scopes, state);
                    }
                }
                self.body(body, frame, scopes, state);
            }
            Kind::Match { subject, cases } => {
                self.expr(*subject, frame, scopes, state);
                for &case in cases {
                    let Kind::MatchCase { guard, body, .. } = ast.kind(case) else { continue };
                    let mut strongest = self.test_guard(*subject, frame);
                    if let Some(guard) = guard {
                        strongest = strongest.max(self.test_guard(*guard, frame));
                    }
                    let inner = combine(state, strongest);
                    if let Some(guard) = guard {
                        self.expr(*guard, frame, scopes, inner);
                    }
                    self.body(body, frame, scopes, inner);
                }
            }
            _ => {
                for child in children(ast, stmt) {
                    if is_expr(ast, child) {
                        self.expr(child, frame, scopes, state);
                    }
                }
            }
        }
    }

    /// The guard the statements after `stmt` stand under, when it may end its
    /// function early: the strongest condition an exit inside it stands under.
    /// `None` when it cannot end the function (`_exit_guard`).
    fn exit_guard(&mut self, stmt: NodeId, frame: &Rc<Frame>) -> Option<u8> {
        if !matches!(
            self.ast.kind(stmt),
            Kind::If { .. }
                | Kind::For { .. }
                | Kind::AsyncFor { .. }
                | Kind::While { .. }
                | Kind::Try { .. }
                | Kind::TryStar { .. }
                | Kind::Match { .. }
                | Kind::With { .. }
                | Kind::AsyncWith { .. }
        ) {
            return None;
        }
        let mut guards = Vec::new();
        self.exit_visit(&[stmt], PLAIN, frame, &mut guards);
        guards.into_iter().max()
    }

    fn exit_visit(&mut self, body: &[NodeId], guard: u8, frame: &Rc<Frame>, guards: &mut Vec<u8>) {
        let ast = self.ast;
        for &inner in body {
            match ast.kind(inner) {
                Kind::Return { .. } | Kind::Raise { .. } => {
                    guards.push(guard);
                    return;
                }
                Kind::If { test, body, orelse } => {
                    let test = combine(guard, self.guard(*test, frame));
                    self.exit_visit(body, test, frame, guards);
                    self.exit_visit(orelse, test, frame, guards);
                }
                Kind::For { .. }
                | Kind::AsyncFor { .. }
                | Kind::While { .. }
                | Kind::Try { .. }
                | Kind::TryStar { .. }
                | Kind::Match { .. } => {
                    let exits = *self.exits.entry(inner).or_insert_with(|| {
                        own_nodes(ast, inner).into_iter().any(|sub| {
                            matches!(ast.kind(sub), Kind::Return { .. } | Kind::Raise { .. })
                        })
                    });
                    if exits {
                        guards.push(SERIES_GUARDED);
                        return;
                    }
                }
                Kind::With { body, .. } | Kind::AsyncWith { body, .. } => {
                    self.exit_visit(body, guard, frame, guards);
                }
                _ => {}
            }
        }
    }

    // --- Expressions ---

    fn expr(&mut self, node: NodeId, frame: &Rc<Frame>, scopes: &[Rc<Scope>], state: u8) {
        let ast = self.ast;
        match ast.kind(node) {
            Kind::IfExp { test, body, orelse } => {
                self.expr(*test, frame, scopes, state);
                let inner = combine(state, self.guard(*test, frame));
                self.expr(*body, frame, scopes, inner);
                self.expr(*orelse, frame, scopes, inner);
            }
            Kind::BoolOp { op, values } => {
                self.expr(values[0], frame, scopes, state);
                for index in 1..values.len() {
                    let inner = combine(state, self.operand_guard(*op, values, index, frame));
                    self.expr(values[index], frame, scopes, inner);
                }
            }
            Kind::ListComp { generators, .. }
            | Kind::SetComp { generators, .. }
            | Kind::GeneratorExp { generators, .. }
            | Kind::DictComp { generators, .. } => {
                // The first iterable is evaluated once; everything else per element
                let Kind::Comprehension { iter: first, .. } = ast.kind(generators[0]) else {
                    unreachable!("no comprehension")
                };
                let first = *first;
                self.expr(first, frame, scopes, state);
                for child in children(ast, node) {
                    if let Kind::Comprehension { target, iter, ifs, .. } = ast.kind(child) {
                        for &part in [*target, *iter].iter().chain(ifs) {
                            if part != first {
                                self.expr(part, frame, scopes, SERIES_GUARDED);
                            }
                        }
                    } else if is_expr(ast, child) {
                        self.expr(child, frame, scopes, SERIES_GUARDED);
                    }
                }
            }
            Kind::Lambda { .. } => {}
            kind => {
                let is_call = matches!(kind, Kind::Call { .. });
                for child in children(ast, node) {
                    if is_expr(ast, child) {
                        self.expr(child, frame, scopes, state);
                    } else if let Kind::Keyword { value, .. } = ast.kind(child) {
                        self.expr(*value, frame, scopes, state);
                    }
                }
                if is_call {
                    self.call(node, frame, scopes, state);
                }
            }
        }
    }

    /// The guard a condition makes: none for a constant that holds, series for a
    /// series condition, simple for any other.
    fn guard(&mut self, test: NodeId, frame: &Rc<Frame>) -> u8 {
        if let Kind::Constant { value, .. } = self.ast.kind(test)
            && truthy(value)
        {
            return PLAIN;
        }
        self.test_guard(test, frame)
    }

    fn test_guard(&mut self, test: NodeId, frame: &Rc<Frame>) -> u8 {
        if self.qual(test, Some(frame)) == SERIES { SERIES_GUARDED } else { SIMPLE_ONLY }
    }

    /// The guard the operands of a `BoolOp` before `index` make for it: none when
    /// each of them is a constant that lets the evaluation go on.
    fn operand_guard(
        &mut self,
        op: BoolOperator,
        values: &[NodeId],
        index: usize,
        frame: &Rc<Frame>,
    ) -> u8 {
        let earlier = &values[..index];
        let go_on = op == BoolOperator::And;
        let constant_go_on = earlier.iter().all(|&value| {
            matches!(self.ast.kind(value), Kind::Constant { value, .. } if truthy(value) == go_on)
        });
        if constant_go_on {
            return PLAIN;
        }
        let strongest =
            earlier.iter().map(|&value| self.qual(value, Some(frame))).max().unwrap_or(CONST);
        if strongest == SERIES { SERIES_GUARDED } else { SIMPLE_ONLY }
    }

    // --- Calls ---

    fn call(&mut self, node: NodeId, frame: &Rc<Frame>, scopes: &[Rc<Scope>], state: u8) {
        let ast = self.ast;
        if is_security_call(ast, node) || is_security_lower_tf_call(ast, node) {
            self.calls.entry(node).or_default().insert(state);
            return;
        }
        if let Some(link) = library_link(ast, node, &self.libraries) {
            self.links.entry(link).or_default().insert(state);
            return;
        }
        let Kind::Call { func, args: call_args, keywords } = ast.kind(node) else { unreachable!() };
        let func = *func;
        let (name, args, receiver): (&str, Vec<NodeId>, bool) = match ast.kind(func) {
            Kind::Name { id, .. } if id == "method_call" => {
                let Some(Kind::Name { id: method, .. }) = call_args.first().map(|&a| ast.kind(a))
                else {
                    return;
                };
                (method, call_args[1..].to_vec(), true)
            }
            Kind::Name { id, .. } => (id, call_args.clone(), false),
            Kind::Attribute { value, attr, .. } => {
                let mut args = vec![*value];
                args.extend(call_args);
                (attr, args, true)
            }
            _ => return,
        };
        if args.iter().any(|&arg| matches!(ast.kind(arg), Kind::Starred { .. })) {
            return;
        }
        if receiver && !self.reaches_script_method(name, args.first().copied(), frame) {
            return;
        }
        let Some((depth, scope)) = scopes
            .iter()
            .enumerate()
            .find(|(_, scope)| scope.defs.get(name).is_some_and(|defs| !defs.is_empty()))
        else {
            if let Kind::Name { id, .. } = ast.kind(func)
                && self.libraries.contains(id)
            {
                self.links.entry((id.clone(), String::new())).or_default().insert(state);
            }
            return;
        };
        let candidates = &scope.defs[name];
        if matches!(ast.kind(func), Kind::Attribute { .. })
            && (!candidates.iter().any(|&candidate| is_method_def(ast, candidate))
                || is_namespace(ast, func, &self.imported))
        {
            return;
        }
        let Some(callee) = self.bind(candidates, &args, keywords, frame) else { return };
        let params = self.params(callee, &args, keywords, Some(frame));
        let callee_frame = self.frame(callee, params, scope.frame.clone());
        self.pending.push((callee_frame, scopes[depth..].to_vec(), state));
    }

    /// Whether a method dispatched on `receiver` provably runs the script's `name`
    /// (`_reaches_script_method`).
    ///
    /// `core.pine_method.method_call` hands a builtin receiver (an array, a matrix, a
    /// map, a drawing) to the method of that name in its lib namespace
    /// ([`METHOD_NAMESPACES`]) before the script's own, by the method's Pine name (a
    /// per-call-site clone, `get__pyne_inst3`, is the method `get`). A name no such
    /// namespace has always reaches the script's method; a name one has only on a
    /// receiver of a known scalar kind ([`ReachWalker::kind`]), which has no builtin
    /// methods.
    fn reaches_script_method(
        &mut self,
        name: &str,
        receiver: Option<NodeId>,
        frame: &Rc<Frame>,
    ) -> bool {
        let names = lib_names();
        let name = instance_origin(name);
        if !METHOD_NAMESPACES
            .iter()
            .any(|namespace| names.contains_key(&format!("{namespace}.{name}")))
        {
            return true;
        }
        receiver.is_some_and(|receiver| {
            self.kind(receiver, Some(frame)).is_some_and(|kind| SCALAR_KINDS.contains(&kind))
        })
    }

    /// The definition a call of `candidates` runs: the only one, or the one overload
    /// the argument kinds select (an exact match before one through Pine's
    /// int-to-float conversion). `None` when the kinds do not decide (`_bind`).
    fn bind(
        &mut self,
        candidates: &[NodeId],
        args: &[NodeId],
        keywords: &[NodeId],
        frame: &Rc<Frame>,
    ) -> Option<NodeId> {
        if let [only] = candidates {
            return Some(*only);
        }
        let kinds: Vec<ValueKind> = args.iter().map(|&arg| self.kind(arg, Some(frame))).collect();
        let mut keyword_kinds: IndexMap<String, ValueKind> = IndexMap::new();
        for &keyword in keywords {
            if let Kind::Keyword { arg: Some(arg), value } = self.ast.kind(keyword)
                && !arg.is_empty()
            {
                let kind = self.kind(*value, Some(frame));
                keyword_kinds.insert(arg.clone(), kind);
            }
        }
        let mut exact = Vec::new();
        let mut compatible = Vec::new();
        for &candidate in candidates {
            match self.match_overload(candidate, &kinds, &keyword_kinds, keywords.len()) {
                Some(Verdict::Exact) => exact.push(candidate),
                Some(Verdict::Compatible) => compatible.push(candidate),
                None => {}
            }
        }
        match (&exact[..], &compatible[..]) {
            ([only], _) => Some(*only),
            ([], [only]) => Some(*only),
            _ => None,
        }
    }

    /// How an overload takes arguments of `kinds` (`_match`).
    fn match_overload(
        &self,
        candidate: NodeId,
        kinds: &[ValueKind],
        keyword_kinds: &IndexMap<String, ValueKind>,
        keyword_count: usize,
    ) -> Option<Verdict> {
        let ast = self.ast;
        let Kind::Arguments {
            posonlyargs, args, vararg, kwonlyargs, kw_defaults, defaults, ..
        } = ast.kind(function_args(ast, candidate))
        else {
            unreachable!("no arguments")
        };
        let positional: Vec<NodeId> = posonlyargs.iter().chain(args).copied().collect();
        if kinds.len() > positional.len() && vararg.is_none() {
            return None;
        }
        if keyword_count != keyword_kinds.len() {
            return None;
        }
        let arg_name = |arg: NodeId| match ast.kind(arg) {
            Kind::Arg { arg, .. } => arg.as_str(),
            _ => unreachable!(),
        };
        let mut passed: Vec<(NodeId, ValueKind)> =
            positional.iter().copied().zip(kinds.iter().copied()).collect();
        for (name, kind) in keyword_kinds {
            let found =
                positional.iter().chain(kwonlyargs).copied().rfind(|&arg| arg_name(arg) == name)?;
            passed.push((found, *kind));
        }
        let given: HashSet<&str> = passed.iter().map(|&(arg, _)| arg_name(arg)).collect();
        let mut required: Vec<NodeId> =
            positional[..positional.len().saturating_sub(defaults.len())].to_vec();
        required.extend(
            kwonlyargs
                .iter()
                .zip(kw_defaults)
                .filter(|(_, default)| default.is_none())
                .map(|(&arg, _)| arg),
        );
        if required.iter().any(|&arg| !given.contains(arg_name(arg))) {
            return None;
        }
        let mut verdict = Verdict::Exact;
        for (arg, kind) in passed {
            let Kind::Arg { annotation, .. } = ast.kind(arg) else { unreachable!() };
            let expected = annotation_kind(ast, *annotation);
            match (expected, kind) {
                (None, _) | (_, None) | (Some("float"), Some("int")) => {
                    verdict = Verdict::Compatible;
                }
                (Some(expected), Some(kind)) if expected != kind => return None,
                _ => {}
            }
        }
        Some(verdict)
    }

    /// What each parameter of `callee` holds in this call: the qualifier and kind of
    /// its argument, within the parameter annotation's bound (`_params`).
    fn params(
        &mut self,
        callee: NodeId,
        args: &[NodeId],
        keywords: &[NodeId],
        frame: Option<&Rc<Frame>>,
    ) -> HashMap<String, Param> {
        let ast = self.ast;
        let Kind::Arguments { posonlyargs, args: positional_args, kwonlyargs, .. } =
            ast.kind(function_args(ast, callee))
        else {
            unreachable!("no arguments")
        };
        let positional: Vec<NodeId> = posonlyargs.iter().chain(positional_args).copied().collect();
        let mut passed: HashMap<&str, NodeId> = HashMap::new();
        for (&arg, &value) in positional.iter().zip(args) {
            let Kind::Arg { arg: name, .. } = ast.kind(arg) else { unreachable!() };
            passed.insert(name, value);
        }
        for &keyword in keywords {
            if let Kind::Keyword { arg: Some(arg), value } = ast.kind(keyword)
                && !arg.is_empty()
            {
                passed.insert(arg, *value);
            }
        }
        let mut params = HashMap::new();
        for &arg in positional.iter().chain(kwonlyargs) {
            let Kind::Arg { arg: name, annotation, .. } = ast.kind(arg) else { unreachable!() };
            let annotated = annotation_kind(ast, *annotation);
            let bound = annotation_bound(ast, *annotation);
            let param = match passed.get(name.as_str()) {
                None => (bound, annotated),
                Some(&value) => {
                    (self.qual(value, frame).min(bound), self.kind(value, frame).or(annotated))
                }
            };
            params.insert(name.clone(), param);
        }
        params
    }

    // --- Qualifiers and kinds ---

    fn func_bindings(&mut self, func: NodeId) -> Rc<Bindings> {
        let ast = self.ast;
        self.bindings
            .entry(func)
            .or_insert_with(|| Rc::new(Bindings::new(ast, function_body(ast, func))))
            .clone()
    }

    /// Where a name read in `frame` is bound (`_resolve`).
    fn resolve(&mut self, name: &str, frame: Option<&Rc<Frame>>) -> Resolved {
        let mut current = frame.cloned();
        while let Some(frame) = current {
            if let Some(&param) = frame.params.get(name) {
                return Resolved::Param(param);
            }
            let bindings = self.func_bindings(frame.func);
            if bindings.binds(name) {
                return Resolved::Bound(Some(frame), bindings);
            }
            current = frame.parent.clone();
        }
        if self.module_bindings.binds(name) {
            return Resolved::Bound(None, self.module_bindings.clone());
        }
        Resolved::Free
    }

    /// Run `evaluate` unless `key` is under evaluation already, which answers `cycle`.
    ///
    /// A binding many others read is evaluated once: an answer no cycle was cut under
    /// depends on nothing under evaluation, so it holds wherever the key is asked
    /// again. Without it a chain of names each read twice by the next costs two to
    /// the power of its length.
    fn guarded<T: Answer>(
        &mut self,
        key: (Option<FrameId>, String),
        cycle: T,
        evaluate: impl FnOnce(&mut Self) -> T,
    ) -> T {
        if let Some(&settled) = self.settled.get(&key) {
            return T::of(settled);
        }
        if self.visiting.contains(&key) {
            self.cycle_cuts += 1;
            return cycle;
        }
        let cuts = self.cycle_cuts;
        self.visiting.insert(key.clone());
        let result = evaluate(self);
        self.visiting.remove(&key);
        if self.cycle_cuts == cuts {
            self.settled.insert(key, result.settle());
        }
        result
    }

    /// The Pine qualifier of an expression evaluated in `frame` (`None`: at module
    /// level).
    fn qual(&mut self, node: NodeId, frame: Option<&Rc<Frame>>) -> u8 {
        let ast = self.ast;
        match ast.kind(node) {
            Kind::Constant { .. } => CONST,
            Kind::Name { id, .. } => self.name_qual(id, frame),
            Kind::Attribute { value, attr, .. } => {
                if let Some(key) = lib_key(ast, node) {
                    return match lib_names().get(&key) {
                        Some(entry) if entry.kind == "value" => {
                            lib_value_qualifier(&key, entry.ty.as_deref().unwrap_or_default())
                        }
                        _ => CONST,
                    };
                }
                if attr.starts_with("__") && attr.ends_with("__") {
                    return self.qual(*value, frame);
                }
                let mut root = *value;
                while let Kind::Attribute { value, .. } = ast.kind(root) {
                    root = *value;
                }
                if let Kind::Name { id, .. } = ast.kind(root)
                    && let Resolved::Bound(_, bindings) = self.resolve(id, frame)
                    && bindings.classes.contains(id)
                {
                    return CONST;
                }
                SERIES
            }
            Kind::Call { .. } => self.call_qual(node, frame),
            Kind::NamedExpr { value, .. } => self.qual(*value, frame),
            Kind::BinOp { .. }
            | Kind::BoolOp { .. }
            | Kind::Compare { .. }
            | Kind::UnaryOp { .. }
            | Kind::IfExp { .. }
            | Kind::JoinedStr { .. }
            | Kind::FormattedValue { .. }
            | Kind::Tuple { .. } => children(ast, node)
                .into_iter()
                .filter(|&child| is_expr(ast, child))
                .map(|child| self.qual(child, frame))
                .max()
                .unwrap_or(CONST),
            _ => SERIES,
        }
    }

    fn name_qual(&mut self, name: &str, frame: Option<&Rc<Frame>>) -> u8 {
        match self.resolve(name, frame) {
            Resolved::Param((qual, _)) => qual,
            // A builtin, a lib function or a type name
            Resolved::Free => CONST,
            Resolved::Bound(owner, bindings) => {
                if bindings.defs.contains(name) || bindings.classes.contains(name) {
                    return CONST;
                }
                let Some(&[Some((value, _))]) = bindings.values.get(name).map(|v| &v[..]) else {
                    return SERIES;
                };
                let key = (owner.as_ref().map(|owner| owner.key), name.to_string());
                self.guarded(key, SERIES, |walker| walker.qual(value, owner.as_ref()))
            }
        }
    }

    fn call_qual(&mut self, node: NodeId, frame: Option<&Rc<Frame>>) -> u8 {
        let ast = self.ast;
        let Kind::Call { func, args, keywords } = ast.kind(node) else { unreachable!() };
        let starred = args.iter().any(|&arg| matches!(ast.kind(arg), Kind::Starred { .. }));
        let mut arguments = Vec::with_capacity(args.len() + keywords.len());
        for &arg in args {
            let value = match ast.kind(arg) {
                Kind::Starred { value, .. } => *value,
                _ => arg,
            };
            arguments.push(self.qual(value, frame));
        }
        for &keyword in keywords {
            let Kind::Keyword { value, .. } = ast.kind(keyword) else { unreachable!() };
            arguments.push(self.qual(*value, frame));
        }
        if let Some(key) = lib_key(ast, *func) {
            let argc = (!starred).then_some(args.len() + keywords.len());
            return lib_call_qualifier(&key, arguments, argc);
        }
        let Kind::Name { id, .. } = ast.kind(*func) else { return SERIES };
        let (owner, bindings) = match self.resolve(id, frame) {
            Resolved::Free => return builtin_call_qualifier(id, arguments).unwrap_or(SERIES),
            Resolved::Bound(owner, bindings) => (owner, bindings),
            Resolved::Param(_) => return SERIES,
        };
        if !bindings.defs.contains(id) {
            return SERIES;
        }
        let defs = self.defs_of(owner.as_ref().map_or(self.module, |owner| owner.func));
        let callee = match defs.get(id.as_str()).map(|defs| &defs[..]) {
            Some(&[callee]) if !starred => callee,
            _ => return SERIES,
        };
        let value = *self.single_returns.entry(callee).or_insert_with(|| {
            let returns: Vec<NodeId> = own_nodes(ast, callee)
                .into_iter()
                .filter(|&sub| matches!(ast.kind(sub), Kind::Return { .. }))
                .collect();
            let body = function_body(ast, callee);
            let [only] = returns[..] else { return None };
            let Kind::Return { value: Some(value) } = ast.kind(only) else { return None };
            (body.last() == Some(&only)).then_some(*value)
        });
        let Some(value) = value else { return SERIES };
        let params = self.params(callee, args, keywords, frame);
        let inner = self.frame(callee, params, owner);
        let key = (Some(inner.key), String::new());
        self.guarded(key, SERIES, |walker| walker.qual(value, Some(&inner)))
    }

    /// The kind of value an expression gives: a scalar kind of [`SCALAR_KINDS`],
    /// `"object"`, or `None` when it does not tell.
    fn kind(&mut self, node: NodeId, frame: Option<&Rc<Frame>>) -> ValueKind {
        let ast = self.ast;
        match ast.kind(node) {
            Kind::Constant { value, .. } => match value {
                Constant::Bool(_) => Some("bool"),
                Constant::Int(_) => Some("int"),
                Constant::Float(_) => Some("float"),
                Constant::Str(_) => Some("string"),
                _ => None,
            },
            Kind::Name { id, .. } => self.name_kind(id, frame),
            Kind::Attribute { .. } => {
                let key = lib_key(ast, node)?;
                let entry = lib_names().get(&key)?;
                if entry.kind != "value" {
                    return None;
                }
                ret_kind(entry.ty.as_deref())
            }
            Kind::Call { func, .. } => {
                if let Some(key) = lib_key(ast, *func) {
                    let entry = lib_names().get(&key)?;
                    return match entry.kind.as_str() {
                        "function" => ret_kind(entry.ret.as_deref()),
                        "overloads" => {
                            let kinds: HashSet<ValueKind> = entry
                                .impl_rets
                                .iter()
                                .map(|ret| ret_kind(ret.as_deref()))
                                .collect();
                            match kinds.into_iter().collect::<Vec<_>>()[..] {
                                [only] => only,
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                }
                if let Kind::Name { id, .. } = ast.kind(*func)
                    && matches!(self.resolve(id, frame), Resolved::Free)
                {
                    return match id.as_str() {
                        "int" => Some("int"),
                        "float" => Some("float"),
                        "bool" => Some("bool"),
                        "str" => Some("string"),
                        _ => None,
                    };
                }
                None
            }
            Kind::BinOp { left, op, right } => {
                let left = self.kind(*left, frame);
                let right = self.kind(*right, frame);
                let number = |kind: ValueKind| matches!(kind, Some("int" | "float"));
                if number(left) && number(right) {
                    if *op == Operator::Div || left == Some("float") || right == Some("float") {
                        return Some("float");
                    }
                    return Some("int");
                }
                if *op == Operator::Add && left == Some("string") && right == Some("string") {
                    return Some("string");
                }
                None
            }
            Kind::UnaryOp { op, operand } => {
                if *op == UnaryOperator::Not {
                    return Some("bool");
                }
                match self.kind(*operand, frame) {
                    kind @ Some("int" | "float") => kind,
                    _ => None,
                }
            }
            Kind::Compare { .. } | Kind::BoolOp { .. } => Some("bool"),
            Kind::IfExp { body, orelse, .. } => {
                let body = self.kind(*body, frame);
                let orelse = self.kind(*orelse, frame);
                if body == orelse { body } else { None }
            }
            Kind::NamedExpr { value, .. } => self.kind(*value, frame),
            _ => None,
        }
    }

    fn name_kind(&mut self, name: &str, frame: Option<&Rc<Frame>>) -> ValueKind {
        let (owner, bindings) = match self.resolve(name, frame) {
            Resolved::Param((_, kind)) => return kind,
            Resolved::Bound(owner, bindings) => (owner, bindings),
            Resolved::Free => return None,
        };
        let values = bindings.values.get(name)?;
        let entries: Vec<(NodeId, Option<NodeId>)> = values.iter().flatten().copied().collect();
        if entries.len() != values.len() {
            return None;
        }
        let annotated: HashSet<ValueKind> = entries
            .iter()
            .filter_map(|&(_, annotation)| annotation)
            .map(|annotation| annotation_kind(self.ast, Some(annotation)))
            .collect();
        if !annotated.is_empty() {
            return match annotated.into_iter().collect::<Vec<_>>()[..] {
                [only] => only,
                _ => None,
            };
        }
        let [(value, _)] = entries[..] else { return None };
        let key = (owner.as_ref().map(|owner| owner.key), format!("#{name}"));
        self.guarded(key, None, |walker| walker.kind(value, owner.as_ref()))
    }
}
