//! Which security calls TradingView knows of before the first bar, as the step
//! records them: the reach scan of the untransformed module ([`super::reach`]), the
//! `static` / `roots` marks of the contexts, the module's `__security_reach__`, and
//! the request registrations the entry emits ahead of a call
//! (`if __sec_register__ is not None: __sec_register__(sid, symbol, timeframe,
//! calc_bars_count)`).

use std::collections::{BTreeMap, HashMap, HashSet};

use indexmap::IndexMap;
use pyne_ast::locations::anchor_all_at;
use pyne_ast::walk::{Transformer, Visited, children, clone, generic_visit, walk};
use pyne_ast::{Ast, CmpOperator, Constant, ExprContext, Kind, NodeId, Value};

use super::builders::{constant, expr_stmt, func_call, int_constant, str_constant};
use super::collection::{
    arg_name, binding_counts, extract_args, extract_calc_bars_count, extract_ltf_args,
    function_args, function_body, function_body_mut, function_name, is_function, params,
    walk_skip_funcs_body,
};
use super::lift::{call_sid, can_exit, guard_block_calls, param_mapping_of};
use super::predicates::{is_security_call, is_security_lower_tf_call};
use super::reach::{
    ReachWalker, States, def_lists, is_library_entry, is_static, library_names,
    reads_series_lib_value,
};
use super::{Entries, Security};
use crate::Error;
use crate::steps::dynamic_default::is_script_entry;

/// The extra a name of the entry carries in a translated request argument, so the
/// callers further up leave it alone (`_entry_name`).
const ENTRY_NAME: &str = "_entry_name";

/// Where the entry registers a call's request (see [`Security::plan_registrations`]):
/// the entry, its top-level statement the registration goes in front of, and the
/// symbol, timeframe and count in the entry's names (`None` for one the call does not
/// pass).
pub(crate) type Plan = (NodeId, NodeId, Vec<Option<NodeId>>);

/// Whether a dotted callee is one a request registration may evaluate ahead of its
/// `request.security` call (`_REGISTRATION_CALLS`): Pine builtins that build a
/// symbol, a timeframe or a count with no state and no effect of their own.
fn is_registration_call(path: &str) -> bool {
    const TICKER: [&str; 9] = [
        "heikinashi",
        "inherit",
        "kagi",
        "linebreak",
        "modify",
        "new",
        "pointfigure",
        "renko",
        "standard",
    ];
    const STRING: [&str; 15] = [
        "contains",
        "endswith",
        "format",
        "length",
        "lower",
        "pos",
        "repeat",
        "replace",
        "replace_all",
        "startswith",
        "substring",
        "tonumber",
        "tostring",
        "trim",
        "upper",
    ];
    const MATH: [&str; 6] = ["abs", "ceil", "floor", "max", "min", "round"];
    if let Some(name) = path.strip_prefix("lib.ticker.") {
        return TICKER.contains(&name);
    }
    if let Some(name) = path.strip_prefix("lib.string.") {
        return STRING.contains(&name);
    }
    if let Some(name) = path.strip_prefix("lib.math.") {
        return MATH.contains(&name);
    }
    matches!(path, "lib.timeframe.from_seconds" | "lib.timeframe.in_seconds" | "lib.nz")
}

/// Rewrites a request argument from a function's names into its caller's
/// (`_RegistrationArgSubstituter`).
///
/// A parameter becomes the argument the caller passes, a name the function binds
/// sets `failed`, and a name it does not bind at all is passed through as the
/// entry's, which defines the function: it is marked ([`ENTRY_NAME`]), so a caller
/// further up, which may bind the same name, leaves it alone.
struct RegistrationArgSubstituter {
    mapping: HashMap<String, NodeId>,
    bound: HashSet<String>,
    failed: bool,
}

impl RegistrationArgSubstituter {
    fn visit_node(&mut self, ast: &mut Ast, node: NodeId) -> NodeId {
        match self.visit(ast, node) {
            Visited::Node(new) => new,
            _ => unreachable!("the substituter hands back a node"),
        }
    }
}

/// Whether a name carries the [`ENTRY_NAME`] mark.
fn is_entry_name(ast: &Ast, name: NodeId) -> bool {
    matches!(ast.extra(name, ENTRY_NAME), Some(Value::Bool(true)))
}

impl Transformer for RegistrationArgSubstituter {
    fn visit(&mut self, ast: &mut Ast, id: NodeId) -> Visited {
        let Kind::Name { id: name, .. } = ast.kind(id) else {
            generic_visit(self, ast, id);
            return Visited::Node(id);
        };
        if name == "lib" || is_entry_name(ast, id) {
            return Visited::Node(id);
        }
        let name = name.clone();
        if let Some(&value) = self.mapping.get(&name) {
            return Visited::Node(clone(ast, value, &mut HashMap::new()));
        }
        if self.bound.contains(&name) {
            self.failed = true;
            return Visited::Node(id);
        }
        let free = ast.add(Kind::Name { id: name, ctx: ExprContext::Load });
        ast.set_extra(free, ENTRY_NAME, Value::Bool(true));
        Visited::Node(free)
    }
}

/// Replaces the names a binding chain folded by their values (`_ChainSubstituter`).
///
/// The values of [`chain_values`], already folded, go in as they are. A marked entry
/// name ([`ENTRY_NAME`]) is replaced only in the entry's own chain (`entry`); in a
/// helper's it is not one of its names.
struct ChainSubstituter<'v> {
    values: &'v HashMap<String, NodeId>,
    entry: bool,
}

impl ChainSubstituter<'_> {
    fn visit_node(&mut self, ast: &mut Ast, node: NodeId) -> NodeId {
        match self.visit(ast, node) {
            Visited::Node(new) => new,
            _ => unreachable!("the substituter hands back a node"),
        }
    }
}

impl Transformer for ChainSubstituter<'_> {
    fn visit(&mut self, ast: &mut Ast, id: NodeId) -> Visited {
        let Kind::Name { id: name, .. } = ast.kind(id) else {
            generic_visit(self, ast, id);
            return Visited::Node(id);
        };
        if let Some(&value) = self.values.get(name)
            && (self.entry || !is_entry_name(ast, id))
        {
            return Visited::Node(clone(ast, value, &mut HashMap::new()));
        }
        Visited::Node(id)
    }
}

/// Whether a registration may evaluate `node` ahead of its call
/// (`_is_registration_expr`): constants, names, attribute reads, operators and
/// conditional expressions over them, and calls of the functions
/// [`is_registration_call`] accepts; nothing with a state or an effect of its own, as
/// the call evaluates the expression again when it runs.
fn is_registration_expr(ast: &Ast, node: NodeId) -> bool {
    match ast.kind(node) {
        Kind::Constant { .. } | Kind::Name { .. } => true,
        Kind::Attribute { value, .. } => is_registration_expr(ast, *value),
        Kind::Call { func, args, keywords } => {
            let mut path: Vec<&str> = Vec::new();
            let mut callee = *func;
            while let Kind::Attribute { value, attr, .. } = ast.kind(callee) {
                path.push(attr);
                callee = *value;
            }
            let Kind::Name { id, .. } = ast.kind(callee) else { return false };
            path.push(id);
            path.reverse();
            is_registration_call(&path.join("."))
                && args.iter().all(|&arg| {
                    !matches!(ast.kind(arg), Kind::Starred { .. }) && is_registration_expr(ast, arg)
                })
                && keywords.iter().all(|&keyword| {
                    matches!(ast.kind(keyword),
                        Kind::Keyword { arg: Some(_), value } if is_registration_expr(ast, *value))
                })
        }
        Kind::BinOp { .. }
        | Kind::UnaryOp { .. }
        | Kind::BoolOp { .. }
        | Kind::Compare { .. }
        | Kind::IfExp { .. }
        | Kind::JoinedStr { .. }
        | Kind::FormattedValue { .. } => children(ast, node)
            .into_iter()
            .filter(|&child| ast.kind(child).class().category == pyne_ast::Category::Expr)
            .all(|child| is_registration_expr(ast, child)),
        _ => false,
    }
}

/// Every name `node` binds or deletes, nested definitions included (`_stored_names`).
fn stored_names(ast: &Ast, node: NodeId) -> HashSet<String> {
    walk(ast, node)
        .into_iter()
        .filter_map(|sub| match ast.kind(sub) {
            Kind::Name { id, ctx: ExprContext::Store | ExprContext::Del } => Some(id.clone()),
            _ => None,
        })
        .collect()
}

/// Whether `anchor` is `node` or stands inside it (`_holds`).
fn holds(ast: &Ast, node: NodeId, anchor: NodeId) -> bool {
    walk(ast, node).contains(&anchor)
}

/// What the names `region` binds hold where `anchor` is evaluated (`_chain_values`).
///
/// The statements that run before `anchor` on every run reaching it are those ahead
/// of it in its own statement list and, going out, ahead of the `if` (in the arm
/// holding it) or `with` holding that list, up to `region`. Their plain bindings
/// (`k = v`, `k: T = v`, `k += v`) are folded in order ([`fold_binding`]): each
/// value with the names bound before it replaced by what they hold then. A name read
/// before its first binding keeps its name: it holds the value from before `region`.
///
/// A name is unknowable (the second result) when `region` binds it anywhere else: in
/// a nested `if` / loop / `try` / `match` ahead of `anchor`, in the other arm of an
/// `if` on the way, in a loop or other construct holding `anchor`, at or after
/// `anchor`, by an unpacking, a loop target or a walrus, or when a persistent binding
/// (a Pine `var`) meets any other binding of it.
fn chain_values(
    ast: &mut Ast,
    region: &[NodeId],
    anchor: NodeId,
) -> (HashMap<String, NodeId>, HashSet<String>) {
    let mut values: HashMap<String, NodeId> = HashMap::new();
    let mut unknown: HashSet<String> = HashSet::new();
    let mut persistent: HashSet<String> = HashSet::new();
    let mut block: Vec<NodeId> = region.to_vec();
    loop {
        let Some(index) = block.iter().position(|&stmt| holds(ast, stmt, anchor)) else {
            for &stmt in &block {
                unknown.extend(stored_names(ast, stmt));
            }
            break;
        };
        for &stmt in &block[..index] {
            fold_binding(ast, stmt, &mut values, &mut unknown, &mut persistent);
        }
        for &stmt in &block[index + 1..] {
            unknown.extend(stored_names(ast, stmt));
        }
        let holder = block[index];
        let mut inner: Option<Vec<NodeId>> = None;
        match ast.kind(holder) {
            Kind::If { test, body, orelse } if !holds(ast, *test, anchor) => {
                let in_body = body.iter().any(|&stmt| holds(ast, stmt, anchor));
                let (taken, other) = if in_body { (body, orelse) } else { (orelse, body) };
                unknown.extend(stored_names(ast, *test));
                for &stmt in other {
                    unknown.extend(stored_names(ast, stmt));
                }
                inner = Some(taken.clone());
            }
            Kind::With { items, body, .. } | Kind::AsyncWith { items, body, .. }
                if !items.iter().any(|&item| holds(ast, item, anchor)) =>
            {
                for &item in items {
                    unknown.extend(stored_names(ast, item));
                }
                inner = Some(body.clone());
            }
            _ => {}
        }
        let Some(inner) = inner else {
            unknown.extend(stored_names(ast, holder));
            break;
        };
        block = inner;
    }
    for name in &unknown {
        values.remove(name);
    }
    (values, unknown)
}

/// Fold one statement ahead of an anchor into [`chain_values`]'s state
/// (`_fold_binding`).
fn fold_binding(
    ast: &mut Ast,
    stmt: NodeId,
    values: &mut HashMap<String, NodeId>,
    unknown: &mut HashSet<String>,
    persistent: &mut HashSet<String>,
) {
    // The target, the value, the augmenting operator, and whether it is persistent
    let (target, value, op, is_persistent) = match ast.kind(stmt) {
        Kind::Assign { targets, value, .. } if targets.len() == 1 => {
            (Some(targets[0]), Some(*value), None, false)
        }
        Kind::AnnAssign { target, annotation, value, .. } => {
            let is_persistent = matches!(ast.kind(*annotation),
                Kind::Subscript { value: head, .. }
                    if matches!(ast.kind(*head),
                        Kind::Name { id, .. } if id == "Persistent" || id == "IBPersistent"));
            (Some(*target), *value, None, is_persistent)
        }
        Kind::AugAssign { target, op, value } if matches!(ast.kind(*target), Kind::Name { .. }) => {
            (Some(*target), Some(*value), Some(*op), false)
        }
        _ => (None, None, None, false),
    };
    let (Some(target), Some(value)) = (target, value) else {
        unknown.extend(stored_names(ast, stmt));
        return;
    };
    let Kind::Name { id: name, .. } = ast.kind(target) else {
        unknown.extend(stored_names(ast, stmt));
        return;
    };
    let name = name.clone();
    unknown.extend(stored_names(ast, value));
    if persistent.contains(&name) || (is_persistent && values.contains_key(&name)) {
        unknown.insert(name.clone());
    }
    if is_persistent {
        persistent.insert(name.clone());
    }
    let known: HashMap<String, NodeId> = values
        .iter()
        .filter(|(key, _)| !unknown.contains(*key))
        .map(|(key, &held)| (key.clone(), held))
        .collect();
    let mut substituter = ChainSubstituter { values: &known, entry: true };
    let right = clone(ast, value, &mut HashMap::new());
    let right = substituter.visit_node(ast, right);
    let folded = match op {
        None => right,
        Some(op) => {
            let left = match known.get(&name) {
                Some(&held) => clone(ast, held, &mut HashMap::new()),
                None => ast.add(Kind::Name { id: name.clone(), ctx: ExprContext::Load }),
            };
            ast.add(Kind::BinOp { left, op, right })
        }
    };
    values.insert(name, folded);
}

/// The arguments a call site passes a helper: the call's own, or for a Pine method
/// call `method_call(f, receiver, ...)` the ones after `f` (the call as a plain call).
struct Site {
    args: Vec<NodeId>,
    keywords: Vec<NodeId>,
}

/// The names of a function's parameters, `*args` and `**kwargs` included.
fn param_names(ast: &Ast, function: NodeId) -> HashSet<String> {
    params(ast, function).into_iter().map(|arg| arg_name(ast, arg).to_string()).collect()
}

/// Rewrite an expression of `func`'s names into the names of its caller
/// (`_to_caller`).
///
/// A name `func` binds on the way to `anchor` becomes the value it holds there
/// ([`chain_values`]), a parameter read before any binding of it the argument `site`
/// passes, a name `func` does not bind at all a name of the entry, which defines
/// `func`. A name of the entry is marked, so the callers on the way up leave it alone.
///
/// Answers the expression in the caller's names, `None` when a name has no exact
/// equivalent there.
fn to_caller(
    ast: &mut Ast,
    expr: NodeId,
    func: NodeId,
    site: &Site,
    anchor: NodeId,
) -> Option<NodeId> {
    let mapping = param_mapping_of(ast, func, &site.args, &site.keywords)?;
    let (counts, declared) = binding_counts(ast, func);
    let params = param_names(ast, func);
    let body = function_body(ast, func).to_vec();
    let (mut values, mut unknown) = chain_values(ast, &body, anchor);
    unknown.extend(declared.iter().cloned());
    for name in &declared {
        values.remove(name);
    }
    let folded = ChainSubstituter { values: &values, entry: false }.visit_node(ast, expr);
    let mut bound: HashSet<String> = counts.keys().cloned().collect();
    bound.extend(declared.iter().cloned());
    bound.extend(params.iter().cloned());
    let mut substituter = RegistrationArgSubstituter {
        mapping: mapping.into_iter().filter(|(name, _)| !unknown.contains(name)).collect(),
        bound,
        failed: false,
    };
    let result = substituter.visit_node(ast, folded);
    (!substituter.failed).then_some(result)
}

/// The functions a statement list defines, by name, the last one of a name winning at
/// the first one's place (`_defs`).
fn defs(ast: &Ast, body: &[NodeId]) -> IndexMap<String, NodeId> {
    let mut out = IndexMap::new();
    for &stmt in body {
        if is_function(ast.kind(stmt)) {
            out.insert(function_name(ast, stmt).to_string(), stmt);
        }
    }
    out
}

/// Whether a context's request is known at module level (`_request_known`).
///
/// The runner's rule: a symbol and a timeframe (an absent one is the chart's) that
/// are not `None` placeholders, and a `calc_bars_count` copied into the context when
/// the call passes one.
fn request_known(ast: &Ast, entries: &Entries) -> bool {
    let placeholder = |key: &str, absent: bool| match entries.get(key) {
        None => absent,
        Some(&value) => matches!(ast.kind(value), Kind::Constant { value: Constant::None, .. }),
    };
    !(placeholder("symbol", true)
        || placeholder("timeframe", false)
        || (entries.contains_key("has_calc_bars") && !entries.contains_key("calc_bars_count")))
}

/// The sids a lowered function signals in its own statement list on every run
/// (`_signalled_every_run`): those of the `__sec_signal__` calls of its top-level
/// chart guard blocks ahead of any statement that can end it.
fn signalled_every_run(ast: &Ast, func: NodeId) -> HashSet<String> {
    let mut sids = HashSet::new();
    for &stmt in function_body(ast, func) {
        if is_function(ast.kind(stmt)) {
            continue;
        }
        if let Some(calls) = guard_block_calls(ast, stmt, "__sec_signal__") {
            sids.extend(calls.into_iter().filter_map(|call| call_sid(ast, call).map(String::from)));
        }
        if can_exit(ast, stmt) {
            break;
        }
    }
    sids
}

impl Security {
    /// Which security calls of the module TradingView registers before the first bar
    /// (`_scan_reach`).
    ///
    /// Walks the untransformed module with [`ReachWalker`]: `static_calls` gets the
    /// calls its entries reach statically (see [`super::reach`]), `links` under `""`
    /// the library functions they reach, each with the path states it is reached
    /// with.
    ///
    /// For a library module, `root_states` gets, per function the library exports
    /// ([`ReachWalker::library_roots`]), the path states of every security call the
    /// function reaches, and `links` under its name the library functions it reaches.
    /// The runner joins them with what the importing script reaches
    /// (`ScriptRunner._static_contexts`): TradingView inlines a library into the
    /// script, so a call in a library function is static when a path from the
    /// script's entry through the library function is. INFERRED from the behavior of
    /// script functions, not measured: measuring it needs a published library.
    pub(crate) fn scan_reach(&mut self, ast: &Ast, module: NodeId) {
        let mut walker = ReachWalker::new(ast, module);
        let entries = walker.entries();
        for &entry in &entries {
            walker.walk_entry(entry);
        }
        self.static_calls = walker
            .calls
            .iter()
            .filter(|(_, states)| is_static(states))
            .map(|(&call, _)| call)
            .collect();
        self.links = BTreeMap::new();
        if !walker.links.is_empty() {
            self.links.insert(String::new(), walker.links.clone());
        }
        self.root_states = BTreeMap::new();
        if !entries.iter().any(|&func| is_library_entry(ast, func)) {
            return;
        }
        for root in walker.library_roots() {
            walker.reset();
            walker.walk_root(&root);
            let name = function_name(ast, root.func).to_string();
            for (&call, states) in &walker.calls {
                let found = self.root_states.entry(name.clone()).or_default();
                found.entry(call).or_default().extend(states);
            }
            for (link, states) in &walker.links {
                let found = self.links.entry(name.clone()).or_default();
                found.entry(link.clone()).or_default().extend(states);
            }
        }
    }

    /// `__security_reach__`: the library functions the module's code reaches
    /// (`_reach_assign`).
    ///
    /// A dict of `links`, the entry's under `""`, a library function's under its
    /// name, each a sorted list of `[binding, attribute path, path state]` triples,
    /// one per state the library function is reached with (see [`ReachWalker`]). The
    /// runner joins them with the `roots` of the libraries' contexts
    /// (`ScriptRunner._static_contexts`).
    pub(crate) fn reach_assign(&self, ast: &mut Ast) -> NodeId {
        let mut keys = Vec::with_capacity(self.links.len());
        let mut values = Vec::with_capacity(self.links.len());
        for (key, links) in &self.links {
            keys.push(Some(str_constant(ast, key)));
            let mut triples = Vec::new();
            for ((binding, path), states) in links {
                for &state in states {
                    let elts = vec![
                        str_constant(ast, binding),
                        str_constant(ast, path),
                        int_constant(ast, i64::from(state)),
                    ];
                    triples.push(ast.add(Kind::List { elts, ctx: ExprContext::Load }));
                }
            }
            values.push(ast.add(Kind::List { elts: triples, ctx: ExprContext::Load }));
        }
        let target =
            ast.add(Kind::Name { id: "__security_reach__".into(), ctx: ExprContext::Store });
        let value = ast.add(Kind::Dict { keys, values });
        ast.add(Kind::Assign { targets: vec![target], value, type_comment: None })
    }

    /// Where and how the entry can register each call's request ahead of the call
    /// (`_plan_registrations`).
    ///
    /// TradingView registers the request (symbol, timeframe and `calc_bars_count`,
    /// Pine "simple" values) of every static call (see [`super::reach`]) before any
    /// bar runs, whether the call ever runs or not. MEASURED (CAPITALCOM:EURUSD 30,
    /// 2026-12-08, TV probes c6, c8, v13): a 500 call behind a series `if` widens the
    /// feed of a 42 call when its timeframe is an input or its count a value computed
    /// in the body, and it runs late or never.
    ///
    /// A call qualifies when it stands in the entry, or in a function the entry
    /// defines whose only call is in another such function or in the entry, and so on
    /// up to the entry, and every argument of its request translates into the entry's
    /// names ([`to_caller`]). The registration goes in front of the entry's top-level
    /// statement `S` that holds the call, or the outermost call leading to it. The
    /// arguments must be [`is_registration_expr`] and read no series lib value
    /// (`lib.close`, `lib.bar_index`: Pine takes a "simple" request only), and every
    /// name they read must hold there the value the call reads. A name bound inside
    /// `S` or inside a helper on the way, say in the `if` the call stands in, is
    /// replaced by the value its bindings ahead of the call fold to
    /// ([`chain_values`]), even when that branch never runs. MEASURED (TV probes R1,
    /// R7): `k = length + 0`, or that and `k := k + 0`, and a call with
    /// `calc_bars_count = k` under an `if close < 0` that never holds widen the feed
    /// to `length` bars. What is left must be a parameter of the entry or a name an
    /// earlier top-level statement binds, declared `global` / `nonlocal` nowhere: the
    /// registration reads it live, as the call would (c8: `n = w()`, `n := n + 0`
    /// ahead of the call's statement). A name bound inside `S` off the way to the call
    /// (in a nested `if` or a loop, in the other arm, after the call) is known only by
    /// running it: such a call is left to its own signal.
    ///
    /// Read on the untransformed module. Answers the plans by call node.
    pub(crate) fn plan_registrations(ast: &mut Ast, module: NodeId) -> HashMap<NodeId, Plan> {
        let mut plans = HashMap::new();
        let mut declared: HashSet<String> = HashSet::new();
        let mut loads: HashMap<String, usize> = HashMap::new();
        for sub in walk(ast, module) {
            match ast.kind(sub) {
                Kind::Global { names } | Kind::Nonlocal { names } => {
                    declared.extend(names.iter().cloned());
                }
                Kind::Name { id, ctx: ExprContext::Load } => {
                    *loads.entry(id.clone()).or_default() += 1
                }
                _ => {}
            }
        }
        let Kind::Module { body, .. } = ast.kind(module) else { unreachable!("no module") };
        let entries: Vec<NodeId> = defs(ast, body).into_values().collect();
        for entry in entries {
            if !is_script_entry(ast, entry) {
                continue;
            }
            let helpers = defs(ast, function_body(ast, entry));
            // Each helper's call sites: (calling function, the call as a plain call,
            // the node the call stands at)
            let mut sites: HashMap<String, Vec<(NodeId, Site, NodeId)>> = HashMap::new();
            let mut calls: Vec<(NodeId, NodeId)> = Vec::new();
            for func in std::iter::once(entry).chain(helpers.values().copied()) {
                for node in walk_skip_funcs_body(ast, func) {
                    let Kind::Call { func: callee, args, keywords } = ast.kind(node) else {
                        continue;
                    };
                    if is_security_call(ast, node) || is_security_lower_tf_call(ast, node) {
                        calls.push((func, node));
                        continue;
                    }
                    let Kind::Name { id, .. } = ast.kind(*callee) else { continue };
                    let (site, name) = match args.first().map(|&method| ast.kind(method)) {
                        Some(Kind::Name { id: method, .. }) if id == "method_call" => {
                            (Site { args: args[1..].to_vec(), keywords: keywords.clone() }, method)
                        }
                        _ => (Site { args: args.clone(), keywords: keywords.clone() }, id),
                    };
                    if helpers.contains_key(name.as_str()) {
                        sites.entry(name.clone()).or_default().push((func, site, node));
                    }
                }
            }
            let entry_params: HashSet<String> = {
                let Kind::Arguments { posonlyargs, args, kwonlyargs, .. } =
                    ast.kind(function_args(ast, entry))
                else {
                    unreachable!("no arguments")
                };
                posonlyargs
                    .iter()
                    .chain(args)
                    .chain(kwonlyargs)
                    .map(|&arg| arg_name(ast, arg).to_string())
                    .collect()
            };
            for (func, call) in calls {
                // Each helper on the way up, the call of it, and the node the
                // arguments are evaluated at inside it
                let mut chain: Vec<(NodeId, &Site, NodeId)> = Vec::new();
                let mut anchor = call;
                let mut current = func;
                while current != entry && chain.len() <= helpers.len() {
                    let name = function_name(ast, current);
                    let found = sites.get(name);
                    let Some([(caller, site, node)]) = found.map(|found| &found[..]) else {
                        break;
                    };
                    if helpers.get(name) != Some(&current) || loads.get(name) != Some(&1) {
                        break;
                    }
                    chain.push((current, site, anchor));
                    anchor = *node;
                    current = *caller;
                }
                if current != entry {
                    continue;
                }
                let body = function_body(ast, entry);
                let Some(index) = body.iter().position(|&stmt| {
                    !is_function(ast.kind(stmt)) && walk(ast, stmt).contains(&anchor)
                }) else {
                    continue;
                };
                let stmt = body[index];
                let mut bound = entry_params.clone();
                for &earlier in &body[..index] {
                    let binds = match ast.kind(earlier) {
                        Kind::Assign { .. } | Kind::AugAssign { .. } => true,
                        Kind::AnnAssign { value, .. } => value.is_some(),
                        _ => false,
                    };
                    if binds {
                        bound.extend(stored_names(ast, earlier));
                    }
                }
                let (mut values, unknown) = chain_values(ast, &[stmt], anchor);
                let usable: HashSet<String> = bound
                    .into_iter()
                    .filter(|name| {
                        !unknown.contains(name)
                            && !declared.contains(name)
                            && !helpers.contains_key(name.as_str())
                    })
                    .collect();
                values.retain(|name, _| {
                    !declared.contains(name) && !helpers.contains_key(name.as_str())
                });
                let is_ltf = is_security_lower_tf_call(ast, call);
                let (symbol, timeframe) = if is_ltf {
                    let [symbol, timeframe, ..] = extract_ltf_args(ast, call);
                    (symbol, timeframe)
                } else {
                    let [symbol, timeframe, ..] = extract_args(ast, call);
                    (symbol, timeframe)
                };
                let count = extract_calc_bars_count(ast, call, is_ltf);
                let mut exprs: Vec<Option<NodeId>> = Vec::new();
                let mut complete = true;
                for expr in [symbol, timeframe, count] {
                    let Some(expr) = expr else {
                        exprs.push(None);
                        continue;
                    };
                    let mut translated = Some(clone(ast, expr, &mut HashMap::new()));
                    for &(helper, site, inner) in &chain {
                        translated = translated
                            .and_then(|current| to_caller(ast, current, helper, site, inner));
                    }
                    if let Some(current) = translated
                        && !values.is_empty()
                    {
                        let mut substituter = ChainSubstituter { values: &values, entry: true };
                        translated = Some(substituter.visit_node(ast, current));
                    }
                    let acceptable = translated.is_some_and(|translated| {
                        is_registration_expr(ast, translated)
                            && !reads_series_lib_value(ast, translated)
                            && walk(ast, translated).into_iter().all(|sub| {
                                !matches!(ast.kind(sub), Kind::Name { id, .. }
                                    if id != "lib" && !usable.contains(id))
                            })
                    });
                    if !acceptable {
                        complete = false;
                        break;
                    }
                    exprs.push(translated);
                }
                if complete {
                    plans.insert(call, (entry, stmt, exprs));
                }
            }
        }
        plans
    }

    /// Register in the probe every request the entry can know ahead of its call
    /// (`_emit_registrations`).
    ///
    /// In front of the entry's statement a plan names (see
    /// [`Security::plan_registrations`]), for every static context whose request is
    /// not known at module level (the runner registers those before the first bar)
    /// and that the entry does not signal on every run:
    ///
    /// ```text
    /// if __sec_register__ is not None:
    ///     __sec_register__(sid, symbol, timeframe, calc_bars_count)
    /// ```
    ///
    /// The runner sets `__sec_register__` only while it probes the requests
    /// (`ScriptRunner._probe_calc_bars`), so a run pays one name test per block and
    /// evaluates no argument; a security child never registers.
    pub(crate) fn emit_registrations(
        &mut self,
        ast: &mut Ast,
        plans: &HashMap<NodeId, Plan>,
    ) -> Result<(), Error> {
        let mut blocks: IndexMap<NodeId, (NodeId, Vec<NodeId>)> = IndexMap::new();
        let mut signalled: HashMap<NodeId, HashSet<String>> = HashMap::new();
        for (sid, entries) in &self.all_contexts {
            let Some((entry, stmt, exprs)) = plans.get(&self.sid_call[sid]) else { continue };
            if !self.static_sids.contains(sid) || request_known(ast, entries) {
                continue;
            }
            let every_run =
                signalled.entry(*entry).or_insert_with(|| signalled_every_run(ast, *entry));
            if every_run.contains(sid) {
                continue;
            }
            let mut args = vec![str_constant(ast, sid)];
            for expr in exprs {
                args.push(match expr {
                    Some(expr) => clone(ast, *expr, &mut HashMap::new()),
                    None => constant(ast, Constant::None),
                });
            }
            let call = func_call(ast, "__sec_register__", args);
            let statement = expr_stmt(ast, call);
            blocks.entry(*stmt).or_insert_with(|| (*entry, Vec::new())).1.push(statement);
        }
        for (stmt, (entry, body)) in blocks {
            let Some(index) = function_body(ast, entry).iter().position(|&sub| sub == stmt) else {
                continue;
            };
            let left =
                ast.add(Kind::Name { id: "__sec_register__".into(), ctx: ExprContext::Load });
            let none = constant(ast, Constant::None);
            let test = ast.add(Kind::Compare {
                left,
                ops: vec![CmpOperator::IsNot],
                comparators: vec![none],
            });
            let block = ast.add(Kind::If { test, body, orelse: Vec::new() });
            let block = anchor_all_at(ast, block, stmt)?;
            function_body_mut(ast, entry).insert(index, block);
        }
        Ok(())
    }

    /// Mark the contexts TradingView registers before the first bar, and in a
    /// library the functions reaching each context (`_mark_static`).
    ///
    /// A `calc_bars_count` widens the one series its feed shares with every other
    /// call reading it, and a chart-feed one limits the whole script, so before the
    /// first bar the runner has to know the request of every static call (see
    /// [`super::reach`]), whether it runs then, later or never
    /// (`ScriptRunner._probe_calc_bars`): those of the module's entries are marked
    /// `static`. A library's context also lists the functions of the library that
    /// reach it, each with the path states it reaches the context with (`roots`, see
    /// [`Security::scan_reach`]), which the runner joins with what the script
    /// reaches.
    ///
    /// Only a module whose calls the runner may have to know before the first bar is
    /// marked: one with a counted call (`has_calc_bars`), a library, and a
    /// module calling a library, whose counted calls the module cannot see. Answers
    /// whether the module is marked.
    pub(crate) fn mark_static(&mut self, ast: &mut Ast, module: NodeId) -> bool {
        let Kind::Module { body, .. } = ast.kind(module) else { unreachable!("no module") };
        let library = def_lists(ast, body)
            .values()
            .flatten()
            .any(|&func| is_script_entry(ast, func) && is_library_entry(ast, func));
        if !(self.all_contexts.values().any(|entries| entries.contains_key("has_calc_bars"))
            || !self.root_states.is_empty()
            || !library_names(ast, module).is_empty()
            || library)
        {
            return false;
        }
        let sids: Vec<String> = self.all_contexts.keys().cloned().collect();
        for sid in sids {
            if self.static_sids.contains(&sid) {
                let flag = constant(ast, Constant::Bool(true));
                self.all_contexts[&sid].insert("static".into(), flag);
            }
            let call = self.sid_call[&sid];
            let roots: Vec<(&String, &States)> = self
                .root_states
                .iter()
                .filter_map(|(root, states)| states.get(&call).map(|states| (root, states)))
                .collect();
            if roots.is_empty() {
                continue;
            }
            let mut keys = Vec::with_capacity(roots.len());
            let mut values = Vec::with_capacity(roots.len());
            for (root, states) in roots {
                keys.push(Some(str_constant(ast, root)));
                let elts =
                    states.iter().map(|&state| int_constant(ast, i64::from(state))).collect();
                values.push(ast.add(Kind::List { elts, ctx: ExprContext::Load }));
            }
            let dict = ast.add(Kind::Dict { keys, values });
            self.all_contexts[&sid].insert("roots".into(), dict);
        }
        true
    }
}
