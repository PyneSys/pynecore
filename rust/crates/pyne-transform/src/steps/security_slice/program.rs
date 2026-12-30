//! The backward slice over `main()` and the helpers cut along with it
//! (`_sliced_helpers`, `_Program`, `_Slicer`), and the cut itself (`_trim_helpers`).

use std::collections::{HashMap, HashSet};

use indexmap::{IndexMap, IndexSet};
use pyne_ast::walk::{copy_location, walk, walk_statements};
use pyne_ast::{Ast, ExprContext, Kind, NodeId};

use super::facts::{Collector, Facts, expand};
use super::{is_def, own, stmt_nodes};
use crate::pine_type_rules::{FLOAT, INT, TYPELESS, get_ty, stamp_lowering};
use crate::steps::export_once::is_export;
use crate::steps::security::collection::{arg_name, function_args, function_body, function_name};

/// Qualified names, and the alias classes they belong to.
type Reading = (HashSet<String>, HashSet<String>);

/// A statement of the program: the position of its body and its own in there.
type At = (usize, usize);

/// Per statement of a body, the facts every slice needs (`_StmtIndex`).
///
/// A name's value is what its last binding left in it, and the object it names is
/// changed by a mutation through any alias of it. So a read depends on the
/// statements that rebind that very name and on those that mutate its alias class,
/// while rebinding an alias (`alias = other`) leaves the object the read reaches as
/// it was.
#[derive(Default)]
struct StmtIndex {
    /// Qualified names the statement reads
    reads: HashSet<String>,
    /// Alias classes of the names it reads
    read_classes: HashSet<String>,
    /// Qualified names it rebinds
    rebinds: HashSet<String>,
    /// Alias classes it may mutate
    mutates: HashSet<String>,
    /// Sids whose `__sec_read__` the statement holds
    read_sids: HashSet<String>,
    /// Sids whose `__sec_write__` the statement holds
    write_sids: HashSet<String>,
    /// A definition or an early exit: kept in every slice
    mandatory: bool,
    /// The calls of the helpers sliced along with `main()`; the other sets leave out
    /// what such a call does and what its arguments read
    sites: Vec<CallSite>,
}

/// A call of a helper whose own body is sliced too (`_CallSite`).
struct CallSite {
    /// Position of the helper's body
    callee: usize,
    /// Per parameter, what its argument reads: needed only where the helper needs the
    /// parameter. An argument doing more than reading is not here, the statement's
    /// own facts have it.
    args: HashMap<String, Reading>,
    /// The qualified names the returned value is bound to, empty when it is dropped,
    /// `None` when the code uses it in any other way
    targets: Option<Vec<String>>,
    /// Whether the targets take one element of the value each
    unpacked: bool,
}

/// The statements of `main()` or of one helper, as the slice sees them (`_Body`).
struct Body {
    name: String,
    key: String,
    entries: Vec<StmtIndex>,
    /// The names of its parameters, in order
    params: Vec<String>,
    /// The parameters some call gives an argument that does more than read, so the
    /// helper keeps them
    fixed: HashSet<String>,
    /// Position of its `return`, if it has one
    return_at: Option<usize>,
    /// Per element of the returned value, what it reads; `None` for one that does
    /// more than read, which the statement's own facts hold
    returns: Vec<Option<Reading>>,
    /// Whether the returned value is a tuple written out, so an element of it can be
    /// left out alone
    unpackable: bool,
}

/// Whether a returned value is a tuple whose every element is written out
/// (`_is_unpackable`).
fn is_unpackable(ast: &Ast, value: NodeId) -> bool {
    matches!(ast.kind(value), Kind::Tuple { elts, .. }
        if !elts.iter().any(|&elt| matches!(ast.kind(elt), Kind::Starred { .. })))
}

/// The elements of a returned value: those of a tuple written out, or the value
/// (`_returned_elements`).
fn returned_elements(ast: &Ast, value: Option<NodeId>) -> Vec<NodeId> {
    let Some(value) = value else { return Vec::new() };
    match ast.kind(value) {
        Kind::Tuple { elts, .. } if is_unpackable(ast, value) => elts.clone(),
        _ => vec![value],
    }
}

/// The functions of `main()` whose bodies a slice may cut, by scope key in the order
/// of their definitions (`_sliced_helpers`).
///
/// A helper qualifies when every use of it is known: its name means nothing else in
/// the module (`bound`: the names an assignment, a parameter or an import binds) and
/// is only ever called, from `main()` or from another such helper, with arguments
/// that each bind one parameter. Its body must run from top to bottom: one `return`
/// at most, not inside a block, and no definition or scope declaration. Any other
/// function is kept as it is.
pub(super) fn sliced_helpers(
    collector: &Collector<'_, '_>,
    main: NodeId,
    main_key: &str,
    reachable: &[String],
    nodes: &[NodeId],
    bound: &HashSet<String>,
    export_decorators: &HashSet<String>,
) -> IndexMap<String, NodeId> {
    let ast = collector.ast;
    let mut defined: HashMap<&str, usize> = HashMap::new();
    let mut used: HashMap<&str, usize> = HashMap::new();
    for &node in nodes {
        if is_def(ast, node) {
            *defined.entry(function_name(ast, node)).or_default() += 1;
        } else if let Kind::Name { id, .. } = ast.kind(node) {
            *used.entry(id).or_default() += 1;
        }
    }
    let is_return = |node: NodeId| matches!(ast.kind(node), Kind::Return { .. });
    let mut helpers: IndexMap<String, NodeId> = IndexMap::new();
    for &stmt in function_body(ast, main) {
        let Kind::FunctionDef { name, args, decorator_list, body, .. } = ast.kind(stmt) else {
            continue;
        };
        let Some(key) = collector.scopes.key_of.get(&stmt) else { continue };
        let Kind::Arguments { posonlyargs, vararg, kwonlyargs, kwarg, .. } = ast.kind(*args) else {
            unreachable!("no arguments")
        };
        if !reachable.contains(key)
            || !decorator_list.is_empty()
            || defined[name.as_str()] != 1
            || bound.contains(name)
            || is_export(ast, stmt, export_decorators)
            || !posonlyargs.is_empty()
            || !kwonlyargs.is_empty()
            || vararg.is_some()
            || kwarg.is_some()
        {
            continue;
        }
        let statements = walk_statements(ast, stmt);
        if statements.iter().any(|&sub| {
            sub != stmt
                && (is_def(ast, sub)
                    || matches!(
                        ast.kind(sub),
                        Kind::ClassDef { .. } | Kind::Global { .. } | Kind::Nonlocal { .. }
                    ))
        }) {
            continue;
        }
        let returns = statements.iter().filter(|&&sub| is_return(sub)).count();
        if returns <= 1 && returns == body.iter().filter(|&&sub| is_return(sub)).count() {
            helpers.insert(key.clone(), stmt);
        }
    }

    loop {
        let mut called: HashMap<String, usize> = HashMap::new();
        let mut scan = |scope: &str, function: NodeId| {
            for &stmt in function_body(ast, function) {
                if is_def(ast, stmt) {
                    continue;
                }
                for sub in own(ast, stmt) {
                    if let Some((key, _)) = collector.bound_call(sub, scope) {
                        *called.entry(key).or_default() += 1;
                    }
                }
            }
        };
        scan(main_key, main);
        for (key, &node) in &helpers {
            scan(key, node);
        }
        let before = helpers.len();
        helpers.retain(|key, node| {
            called.get(key).copied().unwrap_or(0)
                == used.get(function_name(ast, *node)).copied().unwrap_or(0)
        });
        if helpers.len() == before {
            return helpers;
        }
    }
}

/// What every slice of a module reads: `main()` and the helpers cut with it
/// (`_Program`). Independent of the context being sliced for, so it is built once.
pub(super) struct Program {
    /// `main()`, then the helpers
    bodies: Vec<Body>,
    /// Per qualified name, the statements rebinding it
    rebinders: HashMap<String, Vec<At>>,
    /// Per alias class, the statements that may mutate it
    mutators: HashMap<String, Vec<At>>,
    /// Per body, the statements calling it
    callers: HashMap<usize, Vec<At>>,
    /// Per qualified name, the returned values it is bound to: the body and the
    /// element, `None` for the whole value
    takers: HashMap<String, Vec<(usize, Option<usize>)>>,
    /// Per qualified parameter of a helper, its body and its name
    param_of: HashMap<String, (usize, String)>,
    /// The sids whose write block `main()` reaches
    pub(super) written_sids: HashSet<String>,
}

/// Collects the facts a [`Program`] is made of.
struct Builder<'c, 's, 'a> {
    ast: &'a Ast,
    collector: &'c mut Collector<'s, 'a>,
    summaries: &'c IndexMap<String, Facts>,
    export_decorators: &'c HashSet<String>,
    position: HashMap<String, usize>,
    bodies: Vec<Body>,
}

impl Program {
    pub(super) fn new<'a>(
        ast: &'a Ast,
        main: NodeId,
        main_key: &str,
        helpers: &IndexMap<String, NodeId>,
        collector: &mut Collector<'_, 'a>,
        summaries: &IndexMap<String, Facts>,
        export_decorators: &HashSet<String>,
    ) -> Program {
        let functions: Vec<(String, NodeId)> = std::iter::once((main_key.to_string(), main))
            .chain(helpers.iter().map(|(key, &node)| (key.clone(), node)))
            .collect();
        let bodies = functions
            .iter()
            .map(|(key, node)| {
                let Kind::Arguments { args, .. } = ast.kind(function_args(ast, *node)) else {
                    unreachable!("no arguments")
                };
                Body {
                    name: function_name(ast, *node).to_string(),
                    key: key.clone(),
                    entries: Vec::new(),
                    params: args.iter().map(|&arg| arg_name(ast, arg).to_string()).collect(),
                    fixed: HashSet::new(),
                    return_at: None,
                    returns: Vec::new(),
                    unpackable: false,
                }
            })
            .collect();
        let position = functions
            .iter()
            .enumerate()
            .skip(1)
            .map(|(number, (key, _))| (key.clone(), number))
            .collect();
        let mut builder =
            Builder { ast, collector, summaries, export_decorators, position, bodies };
        for (number, (key, node)) in functions.iter().enumerate() {
            for (index, &stmt) in function_body(ast, *node).iter().enumerate() {
                let entry = match ast.kind(stmt) {
                    &Kind::Return { value } if number > 0 => {
                        builder.return_entry(number, index, value)
                    }
                    _ => builder.entry(key, stmt),
                };
                builder.bodies[number].entries.push(entry);
            }
        }
        let bodies = builder.bodies;

        let mut program = Program {
            bodies: Vec::new(),
            rebinders: HashMap::new(),
            mutators: HashMap::new(),
            callers: HashMap::new(),
            takers: HashMap::new(),
            param_of: HashMap::new(),
            written_sids: HashSet::new(),
        };
        for (number, body) in bodies.iter().enumerate() {
            for (index, entry) in body.entries.iter().enumerate() {
                let at = (number, index);
                program.written_sids.extend(entry.write_sids.iter().cloned());
                for name in &entry.rebinds {
                    program.rebinders.entry(name.clone()).or_default().push(at);
                }
                for class in &entry.mutates {
                    program.mutators.entry(class.clone()).or_default().push(at);
                }
                for site in &entry.sites {
                    program.callers.entry(site.callee).or_default().push(at);
                    for (element, name) in site.targets.iter().flatten().enumerate() {
                        program
                            .takers
                            .entry(name.clone())
                            .or_default()
                            .push((site.callee, taken_element(&bodies, site, element)));
                    }
                }
            }
            if number > 0 {
                for param in &body.params {
                    program
                        .param_of
                        .insert(collector.qualify(param, &body.key), (number, param.clone()));
                }
            }
        }
        program.bodies = bodies;
        program
    }

    /// The elements of the returned value a call hands to the needed names (`wanted`).
    fn wanted(&self, site: &CallSite, needed: &HashSet<String>) -> Vec<Option<usize>> {
        let Some(targets) = &site.targets else { return vec![None] };
        targets
            .iter()
            .enumerate()
            .filter(|(_, name)| needed.contains(*name))
            .map(|(element, _)| taken_element(&self.bodies, site, element))
            .collect()
    }
}

/// The element of the returned value a call's target takes, `None` for all of it
/// (`_element`).
fn taken_element(bodies: &[Body], site: &CallSite, element: usize) -> Option<usize> {
    let callee = &bodies[site.callee];
    (site.unpacked
        && callee.unpackable
        && site.targets.as_ref().is_some_and(|targets| targets.len() == callee.returns.len()))
    .then_some(element)
}

impl Builder<'_, '_, '_> {
    /// What an expression reads, `None` when it does more (`_reading`).
    fn reading(&mut self, node: NodeId, scope: &str) -> Option<Reading> {
        let facts = self.collector.facts(&[node], scope, HashMap::new());
        if !(facts.writes.is_empty()
            && facts.mutates.is_empty()
            && facts.calls.is_empty()
            && facts.read_sids.is_empty()
            && facts.write_sids.is_empty())
        {
            return None;
        }
        let classes = self.collector.aliases.classes(&facts.reads);
        Some((facts.reads, classes))
    }

    /// The helper calls below the nodes, and the nodes of the arguments they hold
    /// (`_sites`).
    fn sites(&mut self, nodes: &[NodeId], scope: &str) -> (Vec<CallSite>, HashMap<NodeId, usize>) {
        let ast = self.ast;
        let mut sites = Vec::new();
        let mut inside: HashMap<NodeId, usize> = HashMap::new();
        let mut targets: HashMap<NodeId, (Option<Vec<String>>, bool)> = HashMap::new();
        for &top in nodes {
            for sub in own(ast, top) {
                match ast.kind(sub) {
                    Kind::Expr { value } => {
                        targets.insert(*value, (Some(Vec::new()), false));
                    }
                    Kind::Assign { targets: to, value, .. } if to.len() == 1 => {
                        targets.insert(*value, self.targets(to[0], scope));
                    }
                    Kind::AnnAssign { target, value: Some(value), .. } => {
                        targets.insert(*value, self.targets(*target, scope));
                    }
                    _ => {}
                }
                let Some((key, bound)) = self.collector.bound_call(sub, scope) else { continue };
                let Some(&callee) = self.position.get(&key) else { continue };
                let (names, unpacked) = targets.get(&sub).cloned().unwrap_or((None, false));
                let mut args = HashMap::new();
                for (arg, param) in bound {
                    match self.reading(arg, scope) {
                        None => {
                            self.bodies[callee].fixed.insert(param);
                        }
                        Some(reading) => {
                            args.insert(param, reading);
                            for node in own(ast, arg) {
                                *inside.entry(node).or_default() += 1;
                            }
                        }
                    }
                }
                sites.push(CallSite { callee, args, targets: names, unpacked });
            }
        }
        (sites, inside)
    }

    /// The qualified names an assignment binds, and whether it unpacks (`_targets`).
    fn targets(&self, target: NodeId, scope: &str) -> (Option<Vec<String>>, bool) {
        let (parts, unpacked) = match self.ast.kind(target) {
            Kind::Tuple { elts, .. } | Kind::List { elts, .. } => (elts.clone(), true),
            _ => (vec![target], false),
        };
        let names = parts
            .into_iter()
            .map(|part| match self.ast.kind(part) {
                Kind::Name { id, .. } => Some(self.collector.qualify(id, scope)),
                _ => None,
            })
            .collect();
        (names, unpacked)
    }

    /// The facts of code that runs as one statement (`_facts_entry`).
    fn facts_entry(&mut self, nodes: &[NodeId], scope: &str) -> StmtIndex {
        let (sites, inside) = self.sites(nodes, scope);
        let mut facts = self.collector.facts(nodes, scope, inside);
        facts.calls.retain(|key| !self.position.contains_key(key));
        let Facts { reads, writes, mutates, read_sids, write_sids, .. } =
            expand(facts, self.summaries);
        let aliases = &self.collector.aliases;
        StmtIndex {
            read_classes: aliases.classes(&reads),
            mutates: aliases.classes(&mutates),
            reads,
            rebinds: writes,
            // The sids come from the same expansion as the names: a protocol call
            // inside a function belongs to the STATEMENT THAT CALLS it, not to the
            // ``def`` that only binds it -- dropping the call site would leave the
            // write block unreached and the context silently unwritten.
            read_sids,
            write_sids,
            mandatory: false,
            sites,
        }
    }

    /// The facts of one statement of `main()` or of a helper (`_entry`).
    fn entry(&mut self, scope: &str, stmt: NodeId) -> StmtIndex {
        let ast = self.ast;
        let mut entry = self.facts_entry(&stmt_nodes(ast, stmt), scope);
        if is_def(ast, stmt) {
            // A definition costs nothing per bar and may be called by anything the
            // slice keeps.
            entry.mandatory = true;
            // An export is called by the library's importers, so no statement kept
            // here calls it: the names around it that its body reads are read by the
            // definition itself.
            if is_export(ast, stmt, self.export_decorators)
                && let Some(summary) =
                    self.collector.scopes.key_of.get(&stmt).and_then(|key| self.summaries.get(key))
            {
                entry.reads.extend(summary.reads.iter().cloned());
                entry.read_classes = self.collector.aliases.classes(&entry.reads);
            }
        } else {
            // An early exit decides whether a later write block is reached.
            entry.mandatory =
                own(ast, stmt).into_iter().any(|sub| matches!(ast.kind(sub), Kind::Return { .. }));
        }
        entry
    }

    /// The facts of a helper's `return`, the elements that only read apart
    /// (`_return_entry`).
    fn return_entry(&mut self, number: usize, index: usize, value: Option<NodeId>) -> StmtIndex {
        let ast = self.ast;
        let key = self.bodies[number].key.clone();
        self.bodies[number].return_at = Some(index);
        self.bodies[number].unpackable = value.is_some_and(|value| is_unpackable(ast, value));
        let mut acting = Vec::new();
        for element in returned_elements(ast, value) {
            let reading = self.reading(element, &key);
            if reading.is_none() {
                acting.push(element);
            }
            self.bodies[number].returns.push(reading);
        }
        let mut entry = self.facts_entry(&acting, &key);
        entry.mandatory = true;
        entry
    }
}

/// What a clone leaves out of one helper (`_Trim`).
pub(super) struct Trim {
    name: String,
    /// The names of its parameters, in order
    params: Vec<String>,
    /// Positions of the statements it keeps
    kept: Vec<usize>,
    /// The parameters it loses
    dropped: HashSet<String>,
    /// Position of its `return` in the whole body
    return_at: Option<usize>,
    /// The elements of the returned value no kept statement reads
    unread: Vec<usize>,
}

/// Backward slice of `main()` and its helpers for one unit (`_Slicer`).
///
/// A statement is kept when it rebinds a name a kept statement reads, or may mutate
/// the alias class of one. Each name and each class is followed once, from the
/// moment the first kept statement reads it, to every statement defining it. A
/// helper's statements are held to the same rule: a kept call needs an argument only
/// where the helper needs the parameter, and an element of the returned value only
/// where the name it is bound to is needed. A helper's statement kept for what it
/// does outside the helper keeps every call of it.
struct Slicer<'p> {
    program: &'p Program,
    kept: HashSet<At>,
    work: Vec<At>,
    names: HashSet<String>,
    classes: HashSet<String>,
    called: HashSet<usize>,
    live: HashSet<usize>,
    params: HashMap<usize, IndexSet<String>>,
    returned: HashMap<usize, HashSet<usize>>,
}

/// The slice of one unit (`_Slicer.slice`): the sorted indexes of the kept statements
/// of `main()` and what the helpers lose, or `None` when nothing was dropped.
pub(super) fn slice(
    program: &Program,
    sids: &HashSet<String>,
    keep_reads: &HashSet<String>,
) -> Option<(Vec<usize>, Vec<Trim>)> {
    let mut slicer = Slicer {
        program,
        kept: HashSet::new(),
        work: Vec::new(),
        names: HashSet::new(),
        classes: HashSet::new(),
        called: HashSet::new(),
        live: HashSet::new(),
        params: HashMap::new(),
        returned: HashMap::new(),
    };
    for (number, body) in program.bodies.iter().enumerate() {
        for (index, entry) in body.entries.iter().enumerate() {
            if !entry.write_sids.is_disjoint(sids) || !entry.read_sids.is_disjoint(keep_reads) {
                slicer.keep_acting((number, index));
            } else if number == 0 && entry.mandatory {
                slicer.keep((number, index));
            }
        }
    }
    slicer.run();

    let kept_of = |number: usize| -> Vec<usize> {
        (0..program.bodies[number].entries.len())
            .filter(|&index| slicer.kept.contains(&(number, index)))
            .collect()
    };
    let mut trims = Vec::new();
    for (number, body) in program.bodies.iter().enumerate() {
        if !slicer.live.contains(&number) {
            continue;
        }
        let needed = slicer.params.get(&number);
        let returned = slicer.returned.get(&number);
        let trim = Trim {
            name: body.name.clone(),
            params: body.params.clone(),
            kept: kept_of(number),
            dropped: body
                .params
                .iter()
                .filter(|param| !needed.is_some_and(|needed| needed.contains(*param)))
                .cloned()
                .collect(),
            return_at: body.return_at,
            unread: body
                .returns
                .iter()
                .enumerate()
                .filter(|(element, reading)| {
                    reading.is_some()
                        && !returned.is_some_and(|returned| returned.contains(element))
                })
                .map(|(element, _)| element)
                .collect(),
        };
        if trim.kept.len() < body.entries.len()
            || !trim.dropped.is_empty()
            || !trim.unread.is_empty()
        {
            trims.push(trim);
        }
    }
    let kept = kept_of(0);
    (kept.len() < program.bodies[0].entries.len() || !trims.is_empty()).then_some((kept, trims))
}

impl<'p> Slicer<'p> {
    fn run(&mut self) {
        let program = self.program;
        while let Some((number, index)) = self.work.pop() {
            let entry = &program.bodies[number].entries[index];
            self.need(&entry.reads, &entry.read_classes);
            for site in &entry.sites {
                self.enter(site.callee);
                let params: Vec<String> =
                    self.params.get(&site.callee).into_iter().flatten().cloned().collect();
                for param in params {
                    self.need_arg(site, &param);
                }
                for element in program.wanted(site, &self.names) {
                    self.need_returned(site.callee, element);
                }
            }
        }
    }

    fn keep(&mut self, at: At) {
        if self.kept.insert(at) {
            self.work.push(at);
        }
    }

    /// Keep a statement for what it does outside its function: so are its calls
    /// (`_keep_acting`).
    fn keep_acting(&mut self, at: At) {
        self.keep(at);
        if at.0 > 0 && self.called.insert(at.0) {
            for &caller in self.program.callers.get(&at.0).into_iter().flatten() {
                self.keep_acting(caller);
            }
        }
    }

    /// Keep what defines the names and the objects of the alias classes (`_need`).
    fn need(&mut self, names: &HashSet<String>, classes: &HashSet<String>) {
        let program = self.program;
        for name in names {
            if !self.names.insert(name.clone()) {
                continue;
            }
            for &at in program.rebinders.get(name).into_iter().flatten() {
                self.keep(at);
            }
            if let Some((number, param)) = program.param_of.get(name) {
                self.need_param(*number, param);
            }
            for &(callee, element) in program.takers.get(name).into_iter().flatten() {
                self.need_returned(callee, element);
            }
        }
        for class in classes {
            if !self.classes.insert(class.clone()) {
                continue;
            }
            for &at in program.mutators.get(class).into_iter().flatten() {
                self.keep_acting(at);
            }
        }
    }

    /// A kept statement calls the helper: its exit and fixed parameters stay (`_enter`).
    fn enter(&mut self, number: usize) {
        if !self.live.insert(number) {
            return;
        }
        let body = &self.program.bodies[number];
        if let Some(index) = body.return_at {
            self.keep((number, index));
        }
        for param in &body.fixed {
            self.need_param(number, param);
        }
    }

    fn need_arg(&mut self, site: &CallSite, param: &str) {
        if let Some((names, classes)) = site.args.get(param) {
            self.need(names, classes);
        }
    }

    /// The helper needs the parameter: so do the kept calls its argument
    /// (`_need_param`).
    fn need_param(&mut self, number: usize, param: &str) {
        if !self.params.entry(number).or_default().insert(param.to_string()) {
            return;
        }
        let program = self.program;
        for at in program.callers.get(&number).into_iter().flatten() {
            if !self.kept.contains(at) {
                continue;
            }
            for site in &program.bodies[at.0].entries[at.1].sites {
                if site.callee == number {
                    self.need_arg(site, param);
                }
            }
        }
    }

    /// A kept statement reads an element of what the helper returns, `None` for all
    /// (`_need_returned`).
    fn need_returned(&mut self, number: usize, element: Option<usize>) {
        let returns = &self.program.bodies[number].returns;
        let wanted = match element {
            None => 0..returns.len(),
            Some(element) => element..element + 1,
        };
        for element in wanted {
            if self.returned.entry(number).or_default().insert(element)
                && let Some((names, classes)) = &returns[element]
            {
                self.need(names, classes);
            }
        }
    }
}

/// Cut the helpers of a clone down to what its slice keeps of them (`_trim_helpers`).
pub(super) fn trim_helpers(ast: &mut Ast, clone: NodeId, trims: &[Trim]) {
    if trims.is_empty() {
        return;
    }
    let defs: HashMap<String, NodeId> = function_body(ast, clone)
        .iter()
        .filter(|&&stmt| matches!(ast.kind(stmt), Kind::FunctionDef { .. }))
        .map(|&stmt| (function_name(ast, stmt).to_string(), stmt))
        .collect();
    let mut dropped: HashMap<&str, &Trim> = HashMap::new();
    for trim in trims {
        let func = defs[&trim.name];
        let body = function_body(ast, func).clone();
        if let (Some(at), false) = (trim.return_at, trim.unread.is_empty()) {
            leave_unread(ast, body[at], &trim.unread);
        }
        let mut kept: Vec<NodeId> = trim.kept.iter().map(|&index| body[index]).collect();
        if kept.is_empty() {
            let pass = ast.add(Kind::Pass);
            copy_location(ast, pass, func);
            kept.push(pass);
        }
        let Kind::FunctionDef { args, body, .. } = ast.kind_mut(func) else { unreachable!() };
        *body = kept;
        let args = *args;
        if trim.dropped.is_empty() {
            continue;
        }
        dropped.insert(&trim.name, trim);
        let Kind::Arguments { args: params, defaults, .. } = ast.kind_mut(args) else {
            unreachable!("no arguments")
        };
        let plain = params.len() - defaults.len();
        let stays = |index: usize| !trim.dropped.contains(&trim.params[index]);
        *defaults = keep_positions(defaults, |index| stays(plain + index));
        *params = keep_positions(params, stays);
    }
    if dropped.is_empty() {
        return;
    }
    let mut seen: HashSet<NodeId> = HashSet::new();
    for node in walk(ast, clone) {
        let Kind::Call { func, args, keywords } = ast.kind(node) else { continue };
        let Kind::Name { id, .. } = ast.kind(*func) else { continue };
        let Some(trim) = dropped.get(id.as_str()) else { continue };
        if !seen.insert(node) {
            continue;
        }
        let new_args = keep_positions(args, |index| !trim.dropped.contains(&trim.params[index]));
        let new_keywords: Vec<NodeId> = keywords
            .iter()
            .copied()
            .filter(|&keyword| {
                !matches!(ast.kind(keyword), Kind::Keyword { arg: Some(arg), .. }
                    if trim.dropped.contains(arg))
            })
            .collect();
        let Kind::Call { args, keywords, .. } = ast.kind_mut(node) else { unreachable!() };
        *args = new_args;
        *keywords = new_keywords;
    }
}

/// The nodes whose position passes the test.
fn keep_positions(nodes: &[NodeId], stays: impl Fn(usize) -> bool) -> Vec<NodeId> {
    nodes.iter().copied().enumerate().filter(|&(index, _)| stays(index)).map(|(_, n)| n).collect()
}

/// Put the `na` in the place of the returned elements nothing reads.
fn leave_unread(ast: &mut Ast, stmt: NodeId, unread: &[usize]) {
    let &Kind::Return { value: Some(value) } = ast.kind(stmt) else { unreachable!() };
    if is_unpackable(ast, value) {
        for &element in unread {
            let Kind::Tuple { elts, .. } = ast.kind(value) else { unreachable!() };
            let na = unread_value(ast, elts[element]);
            let Kind::Tuple { elts, .. } = ast.kind_mut(value) else { unreachable!() };
            elts[element] = na;
        }
    } else {
        let na = unread_value(ast, value);
        let Kind::Return { value } = ast.kind_mut(stmt) else { unreachable!() };
        *value = Some(na);
    }
}

/// The `na` standing where a helper returns a value nothing reads (`_unread_value`).
fn unread_value(ast: &mut Ast, value: NodeId) -> NodeId {
    let number = [INT, FLOAT].contains(&get_ty(ast, value));
    let lib = ast.add(Kind::Name { id: "lib".into(), ctx: ExprContext::Load });
    let attr = if number { "_na_float" } else { "_na_none" };
    let na = ast.add(Kind::Attribute { value: lib, attr: attr.into(), ctx: ExprContext::Load });
    copy_location(ast, na, value);
    copy_location(ast, lib, value);
    stamp_lowering(ast, na, if number { FLOAT } else { TYPELESS })
}
