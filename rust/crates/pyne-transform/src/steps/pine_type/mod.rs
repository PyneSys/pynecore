//! `PineType` (`pine_type_transformer.py`, `pine_type_infer.py`,
//! `pine_type_report.py`): Pine's static types, stamped on the nodes, and the
//! module's type table.
//!
//! The port mirrors `_Inference` method for method, split by concern:
//!
//! - this module: the walker's state, the scope plumbing, the stamps, the entry;
//! - [`facts`]: what the walk reads off the tree without typing anything;
//! - [`collect`]: the imports, the classes and the definitions, before the walk;
//! - [`stmts`]: statements, stores and the loop fixpoint;
//! - [`defs`]: definitions and their per-call-site contexts;
//! - [`exprs`]: expressions and their qualifiers;
//! - [`lib_calls`]: calls into the lib registry, its override forms and the
//!   implicit conversions and pins they decide;
//! - [`user_calls`]: calls to the module's own functions, groups, constructors
//!   and methods;
//! - [`imports`]: calls into other modules, through the host;
//! - [`finish`]: the per-instance channel and the stamps written at the end;
//! - [`report`]: where the types ran out (`unknown_diags`).
//!
//! Every map the Python walker keys by a node's pre-order id (`_pine_nid`) is keyed
//! by that id here too; a map keyed by the node object is keyed by its
//! [`NodeId`]. Iteration orders that reach the table or a stamp follow Python's
//! dict insertion order ([`IndexMap`]).

mod collect;
mod defs;
mod exprs;
pub mod facts;
mod finish;
mod imports;
mod lib_calls;
mod maps;
mod report;
mod segments;
mod stmts;
mod ty;
mod user_calls;

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::rc::Rc;

use indexmap::{IndexMap, IndexSet};
use pyne_ast::walk::{walk, walk_statements};
use pyne_ast::{Ast, Kind, NodeId, Unsupported, Value};
use pynecore_codes::Code;

use crate::node_ids::assign_node_ids;
use crate::pine_qualifier::{CONST, SERIES};
use crate::pine_type_rules::{
    Classes, Enums, FactoryFields, ImplSig, TY_ATTR, UNCHECKED, UNKNOWN, elements_of, is_tuple,
    join, render_ty, set_ty, shape_conflict, tuple_of,
};
use crate::pine_type_table::{
    Binding, CallSite, ClassSig, ContextKey, ContextResult, DepRecord, Diag, ExportSig, FuncSig,
    ModuleInterface, PineTypeTable, TABLE_ATTR, Unknown, qualify,
};
use crate::steps::security_default::requested_functions;
use crate::{Context, Error, Host};

use facts::{BranchIndex, BranchPath, Pos, ScopeFacts, nid, no_fit_check};
use maps::{HashMap, HashSet, OrderedMap};
use ty::Ty;

/// How many times a loop body is re-inferred before the types are declared stable
/// (`_MAX_LOOP_PASSES`).
const MAX_LOOP_PASSES: usize = 5;

/// Ceiling on how many per-call-site contexts one module may produce (`_MAX_CONTEXTS`).
const MAX_CONTEXTS: usize = 5000;

type R<T> = Result<T, Unsupported>;

/// The enclosing-scope names a definition's body reads, each sorted: the lexically resolved
/// ones and the `global` ones.
type FreeLists = (Rc<Vec<String>>, Rc<Vec<String>>);

/// A binding's frame and index in it, with the type and the qualifier it had before a
/// change, `None` where it was not bound.
type Change = (usize, usize, Option<(String, u8)>);

/// One live lexical scope of the walk (`_Frame`).
#[derive(Debug, Default)]
struct Frame {
    scope: String,
    names: OrderedMap<String, Binding>,
    declared_global: HashSet<String>,
    declared_nonlocal: HashSet<String>,
    declared_series: HashSet<String>,
    local_names: HashSet<String>,
    loop_counters: HashMap<String, String>,
    na_stores: HashMap<String, Vec<(NodeId, Vec<usize>)>>,
    /// Binding key of a segment -> the key of the segment it replaced
    segment_parents: Rc<HashMap<String, String>>,
    /// Binding key of a segment -> the key of the binding it turned out to continue
    continued: HashMap<String, String>,
}

impl Frame {
    fn new(scope: &str) -> Frame {
        Frame { scope: scope.to_string(), ..Frame::default() }
    }
}

/// A module-level name an import binds, and the module it reaches (`_Import`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Import {
    module: String,
    attrs: Vec<String>,
}

/// A name bound to a library merged over a builtin namespace (`_Shadowed`).
#[derive(Clone, Debug)]
struct Shadowed {
    source: Import,
    namespace: String,
}

/// One call site's analysis identity (`_anchors`' key).
type Anchor = (String, Vec<String>, i64, Option<i64>, Option<i64>);

/// Why the static types do not decide an overload call (`_undecided`).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Undecided {
    /// The 1-based position of the first positional argument of unknown type, or 0
    /// where every type is known and they still do not decide
    Position(i64),
    /// The first keyword argument of unknown type, as the call spells it
    Keyword(String),
}

/// The walker (`_Inference`).
struct Engine<'a, 'h> {
    ast: &'a mut Ast,
    host: &'h dyn Host,
    module_path: String,
    /// Pre-order id of every numbered node, by arena index
    nids: Vec<Option<i64>>,
    qualify_windows: bool,
    /// The module's source text, which the range of an import's diagnostic is read
    /// from (`_source`)
    source: String,
    // --- the table being built ---
    funcs: IndexMap<String, FuncSig>,
    /// Memo key -> index into `results`; `table.contexts`
    contexts: OrderedMap<ContextKey, usize>,
    results: Vec<ContextResult>,
    calls: Vec<CallSite>,
    diags: Vec<Diag>,
    bindings: IndexMap<String, IndexMap<String, Binding>>,
    deps: IndexMap<String, DepRecord>,
    class_sigs_table: IndexMap<String, ClassSig>,
    extensions: IndexMap<String, IndexMap<String, ExportSig>>,
    call_pos: IndexMap<i64, (i64, i64)>,
    // --- the walk ---
    frames: Vec<Frame>,
    stack: Vec<usize>,
    lib_aliases: HashSet<String>,
    lib_names: HashMap<NodeId, Option<Rc<str>>>,
    /// Lib overload group -> its implementations, once a call reached it
    lib_impls: HashMap<String, Rc<Vec<ImplSig>>>,
    imports: IndexMap<String, Import>,
    shadowed: IndexMap<String, Shadowed>,
    import_positions: HashMap<String, HashSet<Pos>>,
    multi_imports: HashSet<String>,
    module_paths: HashMap<String, Option<String>>,
    interfaces: HashMap<String, Option<Rc<ModuleInterface>>>,
    annotated_returns: HashMap<String, bool>,
    overload_groups: IndexSet<String>,
    group_returns: HashMap<String, Vec<String>>,
    group_slot: HashMap<i64, usize>,
    defs: IndexMap<String, Vec<NodeId>>,
    rebound: HashMap<String, HashSet<String>>,
    walked: HashSet<i64>,
    /// The generic overload implementations, instantiated per call (`_generic_impls`).
    generic_impls: HashSet<i64>,
    /// The generic implementations walked in their declaration context
    /// (`_generic_declared`).
    generic_declared: HashSet<i64>,
    /// The definitions no walk ever enters (`_uninstantiated_def`).
    uninstantiated: HashSet<NodeId>,
    /// The nodes every walk typed, with types that have no join (`_restamped`).
    varying: HashSet<NodeId>,
    context_stack: Vec<i64>,
    next_context: i64,
    in_progress: HashSet<(String, Vec<String>, Option<i64>)>,
    /// How many of the walks in progress were started for implementations a group
    /// call may not reach (`_unsure_walks`).
    unsure_walks: usize,
    free: HashMap<i64, FreeLists>,
    scope_free_memo: HashMap<NodeId, facts::FreeNames>,
    facts_memo: HashMap<NodeId, Rc<ScopeFacts>>,
    /// Name node -> the key it is bound under, for every occurrence of a local outside
    /// its first segment (`_segment_keys`)
    segment_keys: HashMap<NodeId, String>,
    /// Definition -> its segments' parents, once scanned (`_segments_memo`)
    segments_memo: HashMap<NodeId, Rc<HashMap<String, String>>>,
    returns_memo: HashMap<NodeId, Rc<Vec<NodeId>>>,
    called_memo: HashMap<NodeId, Rc<HashSet<String>>>,
    anchors: HashMap<Anchor, ContextKey>,
    /// Node -> the type this walk gave it, by arena index (`_ty`)
    ty: Vec<Option<Ty>>,
    pins: HashMap<i64, OrderedMap<i64, Option<String>>>,
    widens: OrderedMap<i64, OrderedMap<i64, Option<String>>>,
    widen_nodes: OrderedMap<i64, NodeId>,
    pin_sink: Vec<Option<usize>>,
    pending: Vec<Vec<(String, NodeId)>>,
    signed: HashSet<String>,
    /// Overload call node id -> the node, for the sites whose disagreeing contexts are
    /// reported (`_pin_reports`)
    pin_reports: OrderedMap<i64, NodeId>,
    /// Overload call node id -> context id -> whether that context's value dispatch
    /// runs the implementation its pin selects (`_pin_settled`)
    pin_settled: HashMap<i64, HashMap<i64, bool>>,
    /// Overload call node id -> the node and, per context id, how the static types
    /// decide it: None where they name the implementation, else why not (`_undecided`)
    undecided: OrderedMap<i64, (NodeId, OrderedMap<i64, Option<Undecided>>)>,
    /// Node ids of the varying sites whose every instance is handed its vector entry
    /// (`_delivered`)
    delivered: HashSet<i64>,
    unvectored: HashSet<i64>,
    call_ctx: HashMap<i64, OrderedMap<i64, i64>>,
    callee_key: HashMap<i64, String>,
    module_rebinds: IndexMap<String, Vec<(Pos, BranchPath)>>,
    module_def_positions: HashMap<String, Vec<Pos>>,
    /// The module-scope names every store of which is an `Exported()` proxy
    /// (`_own_export`).
    own_proxies: HashSet<String>,
    branches: BranchIndex,
    loop_stack: Vec<NodeId>,
    /// What the loops being walked changed, in order
    changed: Vec<Change>,
    classes: IndexMap<String, String>,
    classes_lookup: Classes,
    /// `classes_lookup` without the classes of a missing library, `None` when it has
    /// none: the table's classes (`table.classes`)
    checked_classes: Option<Classes>,
    /// The class ids among `classes` that are enums (`_enums`)
    enums: Enums,
    class_spellings: HashMap<String, String>,
    type_imports: HashMap<String, String>,
    /// Dotted module name -> whether an import of it finds a module (`_module_found`)
    module_found: HashMap<String, bool>,
    /// Module-level name -> the dotted module that cannot be found behind it, for
    /// every name an import of a missing library binds and every alias merged over
    /// one (`_unchecked`). A read of such a name is `UNCHECKED`. A module that is
    /// found but cannot be used is one too ([`Engine::check_usable`])
    unchecked: HashMap<String, String>,
    /// The reports that stand for the `UNCHECKED` names, in report order
    /// (`_unchecked_reports`)
    unchecked_reports: Vec<Diag>,
    /// Source path -> what the lookup at the import answered for it (`_probes`)
    probes: HashMap<String, Option<Rc<ModuleInterface>>>,
    /// Source paths of the imported modules that cannot be used (`_refused`)
    refused: HashSet<String>,
    /// The module being walked (`_module_tree`)
    module_tree: Option<NodeId>,
    /// Names the module reads somewhere, filled in on the first import that is
    /// reported only where what it binds is used (`_loaded_names`)
    loaded_names: Option<HashSet<String>>,
    /// The classes the walk has read, a lib class among them once it is asked for
    class_sigs: HashMap<String, Rc<ClassSig>>,
    class_methods: IndexMap<String, IndexMap<String, NodeId>>,
    /// Class id -> method name -> (its key in `funcs`, the scope the class stands in),
    /// for the methods declared in this module's class bodies (`_members`)
    members: IndexMap<String, IndexMap<String, (String, String)>>,
    shape_diags: HashSet<i64>,
    shape_diags_named: HashSet<(i64, String)>,
    factory_fields: HashSet<NodeId>,
    factory: FactoryFields,
    pins_suppressed: Option<Diag>,
    bad_calls: HashSet<NodeId>,
    sec_writes: HashMap<String, Vec<NodeId>>,
    /// Functions whose every `return` gives a security read: an unpack of their call, like
    /// one of the read itself, may name fewer values than the tuple gives
    requested: std::collections::HashSet<String>,
    /// Node -> the qualifier this walk gave it, by arena index (`_q`)
    q: Vec<Option<u8>>,
    conds: Vec<u8>,
    call_q: HashMap<i64, u8>,
    series_len: OrderedMap<i64, OrderedMap<i64, bool>>,
    window_nodes: HashMap<i64, NodeId>,
    /// Node id of a local `x: Series` declaration's target -> context id -> its
    /// history kind in that context (`_local_kinds`)
    local_kinds: HashMap<i64, HashMap<i64, Option<String>>>,
}

impl<'a, 'h> Engine<'a, 'h> {
    fn new(ast: &'a mut Ast, tree: NodeId, host: &'h dyn Host, module_path: String) -> Self {
        let factory = FactoryFields::new(ast, tree);
        let nids: Vec<Option<i64>> =
            (0..ast.len()).map(|index| nid(ast, NodeId(index as u32))).collect();
        let mut bindings = IndexMap::new();
        bindings.insert(String::new(), IndexMap::new());
        Engine {
            ast,
            host,
            module_path,
            qualify_windows: false,
            source: String::new(),
            funcs: IndexMap::new(),
            contexts: OrderedMap::default(),
            results: Vec::new(),
            calls: Vec::new(),
            diags: Vec::new(),
            bindings,
            deps: IndexMap::new(),
            class_sigs_table: IndexMap::new(),
            extensions: IndexMap::new(),
            call_pos: IndexMap::new(),
            frames: vec![Frame::new("")],
            stack: vec![0],
            lib_aliases: HashSet::default(),
            lib_names: HashMap::default(),
            lib_impls: HashMap::default(),
            imports: IndexMap::new(),
            shadowed: IndexMap::new(),
            import_positions: HashMap::default(),
            multi_imports: HashSet::default(),
            module_paths: HashMap::default(),
            interfaces: HashMap::default(),
            annotated_returns: HashMap::default(),
            overload_groups: IndexSet::new(),
            group_returns: HashMap::default(),
            group_slot: HashMap::default(),
            defs: IndexMap::new(),
            rebound: HashMap::default(),
            walked: HashSet::default(),
            generic_impls: HashSet::default(),
            generic_declared: HashSet::default(),
            uninstantiated: HashSet::default(),
            varying: HashSet::default(),
            context_stack: vec![0],
            next_context: 1,
            in_progress: HashSet::default(),
            unsure_walks: 0,
            free: HashMap::default(),
            scope_free_memo: HashMap::default(),
            facts_memo: HashMap::default(),
            segment_keys: HashMap::default(),
            segments_memo: HashMap::default(),
            returns_memo: HashMap::default(),
            called_memo: HashMap::default(),
            anchors: HashMap::default(),
            ty: vec![None; nids.len()],
            pins: HashMap::default(),
            widens: OrderedMap::default(),
            widen_nodes: OrderedMap::default(),
            pin_sink: vec![None],
            pending: vec![Vec::new()],
            signed: HashSet::default(),
            pin_reports: OrderedMap::default(),
            pin_settled: HashMap::default(),
            undecided: OrderedMap::default(),
            delivered: HashSet::default(),
            unvectored: HashSet::default(),
            call_ctx: HashMap::default(),
            callee_key: HashMap::default(),
            module_rebinds: IndexMap::new(),
            module_def_positions: HashMap::default(),
            own_proxies: HashSet::default(),
            branches: BranchIndex::default(),
            loop_stack: Vec::new(),
            changed: Vec::new(),
            classes: IndexMap::new(),
            classes_lookup: Classes::new(),
            checked_classes: None,
            enums: Enums::new(),
            class_spellings: HashMap::default(),
            type_imports: HashMap::default(),
            module_found: HashMap::default(),
            unchecked: HashMap::default(),
            unchecked_reports: Vec::new(),
            probes: HashMap::default(),
            refused: HashSet::default(),
            module_tree: None,
            loaded_names: None,
            class_sigs: HashMap::default(),
            class_methods: IndexMap::new(),
            members: IndexMap::new(),
            shape_diags: HashSet::default(),
            shape_diags_named: HashSet::default(),
            factory_fields: HashSet::default(),
            factory,
            pins_suppressed: None,
            bad_calls: HashSet::default(),
            sec_writes: HashMap::default(),
            requested: Default::default(),
            q: vec![None; nids.len()],
            conds: Vec::new(),
            call_q: HashMap::default(),
            series_len: OrderedMap::default(),
            window_nodes: HashMap::default(),
            local_kinds: HashMap::default(),
            nids,
        }
    }

    // --- node reading ----------------------------------------------------

    fn kind(&self, node: NodeId) -> &Kind {
        self.ast.kind(node)
    }

    fn nid(&self, node: NodeId) -> Option<i64> {
        // The call sites `stamp_widen_sites` adds after the walk have no id
        self.nids.get(node.0 as usize).copied().flatten()
    }

    fn line(&self, node: NodeId) -> i64 {
        facts::line(self.ast, node)
    }

    fn col(&self, node: NodeId) -> i64 {
        facts::col(self.ast, node)
    }

    fn is_expr(&self, node: NodeId) -> bool {
        self.ast.kind(node).class().category == pyne_ast::Category::Expr
    }

    fn dotted(&self, node: NodeId) -> Option<String> {
        crate::pine_type_rules::dotted(self.ast, node)
    }

    fn unparse(&self, node: NodeId) -> R<String> {
        crate::unparse::unparse(self.ast, node, self.host.python())
    }

    fn unparse_prefix(&self, node: NodeId, limit: usize) -> R<String> {
        crate::unparse::unparse_prefix(self.ast, node, limit, self.host.python())
    }

    /// `_dotted(node) or ast.unparse(node)`.
    fn spelled(&self, node: NodeId) -> R<String> {
        match self.dotted(node) {
            Some(spelled) if !spelled.is_empty() => Ok(spelled),
            _ => self.unparse(node),
        }
    }

    /// The classes the table holds, which a dependent reads a signature with: a class
    /// of a missing library is no type it knows.
    fn checked_lookup(&self) -> &Classes {
        self.checked_classes.as_ref().unwrap_or(&self.classes_lookup)
    }

    fn annotation_type(&self, node: Option<NodeId>) -> R<String> {
        crate::pine_type_rules::annotation_type(self.ast, node, &self.classes_lookup, &self.enums)
    }

    // --- scope plumbing --------------------------------------------------

    fn top(&self) -> usize {
        *self.stack.last().expect("a frame")
    }

    fn scope(&self) -> String {
        self.frames[self.top()].scope.clone()
    }

    fn context(&self) -> i64 {
        *self.context_stack.last().expect("a context")
    }

    fn push_frame(&mut self, frame: Frame) -> usize {
        self.frames.push(frame);
        let index = self.frames.len() - 1;
        self.stack.push(index);
        index
    }

    /// The signature a call name resolves to, searching outward (`_resolve_func`):
    /// (key in `funcs`, declaring frame index, shadowed).
    fn resolve_func(&self, name: &str, node: NodeId) -> Option<(String, usize, bool)> {
        let mut shadowed = false;
        for index in (0..self.stack.len()).rev() {
            let scope = &self.frames[self.stack[index]].scope;
            if self.rebound.get(scope).is_some_and(|names| names.contains(name))
                && !self.reaches_def(scope, name, node)
            {
                shadowed = true;
            }
            let key = qualify(scope, name);
            if self.funcs.contains_key(&key) {
                return Some((key, index, shadowed));
            }
        }
        None
    }

    /// Whether a call reaches the definition despite a rebinding of its name
    /// (`_reaches_def`).
    fn reaches_def(&self, scope: &str, name: &str, node: NodeId) -> bool {
        if !scope.is_empty() || self.stack.len() > 1 {
            return false;
        }
        let Some(rebinds) = self.module_rebinds.get(name).filter(|binds| !binds.is_empty()) else {
            return false;
        };
        let at = (self.line(node), self.col(node));
        let path = self.branches.of(at);
        let spans: Vec<(Pos, Pos)> =
            self.loop_stack.iter().map(|&stmt| facts::span(self.ast, stmt)).collect();
        for (position, rebind_path) in rebinds {
            if spans.iter().any(|(start, end)| start <= position && position <= end) {
                return false;
            }
            if facts::mutually_exclusive(self.ast, rebind_path, &path) {
                continue;
            }
            if *position < at {
                return false;
            }
        }
        true
    }

    /// Where a `global`/`nonlocal` declaration sends one name (`_declared_home`): the
    /// frame whose names to use, `None` for an ordinary local.
    fn declared_home(&self, name: &str) -> Option<usize> {
        let current = &self.frames[self.top()];
        if current.declared_global.contains(name) {
            return Some(self.stack[0]);
        }
        if current.declared_nonlocal.contains(name) {
            let inner = &self.stack[1..self.stack.len().saturating_sub(1).max(1)];
            for &frame in inner.iter().rev() {
                if self.frames[frame].names.contains_key(name) {
                    return Some(frame);
                }
            }
            return Some(self.top());
        }
        None
    }

    /// The binding a store of `name` writes: in the frame a `global`/`nonlocal`
    /// declaration sends it to, else in the current frame.
    fn declared_binding(&self, name: &str) -> Option<&Binding> {
        let home = self.declared_home(name).unwrap_or_else(|| self.top());
        self.frames[home].names.get(name)
    }

    fn declared_binding_mut(&mut self, name: &str) -> Option<&mut Binding> {
        let home = self.declared_home(name).unwrap_or_else(|| self.top());
        self.frames[home].names.get_mut(name)
    }

    /// The frame and the binding a name reads (`_lookup`).
    fn lookup_at(&self, name: &str) -> Option<usize> {
        let current = &self.frames[self.top()];
        if name.contains(segments::SEGMENT_SEP) {
            return current.names.contains_key(name).then_some(self.top());
        }
        if (!current.declared_global.is_empty() || !current.declared_nonlocal.is_empty())
            && let Some(home) = self.declared_home(name)
        {
            return self.frames[home].names.contains_key(name).then_some(home);
        }
        self.stack.iter().rev().copied().find(|&frame| self.frames[frame].names.contains_key(name))
    }

    fn lookup(&self, name: &str) -> Option<&Binding> {
        let name = self.canonical(name);
        self.lookup_at(&name).and_then(|frame| self.frames[frame].names.get(name.as_ref()))
    }

    /// The binding a name node reads, as its frame and its index there.
    fn lookup_node(&self, node: NodeId) -> Option<(usize, usize)> {
        let name = self.canonical(self.key(node));
        let frame = self.lookup_at(&name)?;
        Some((frame, self.frames[frame].names.get_index_of(name.as_ref())?))
    }

    /// Give a binding a type and a qualifier, noting what it had for the loops being
    /// walked.
    fn settle(&mut self, frame: usize, index: usize, ty: &str, qual: u8) {
        let binding = &mut self.frames[frame].names[index];
        if binding.ty == ty && binding.qual == qual {
            return;
        }
        let before = std::mem::replace(&mut binding.qual, qual);
        let was = if binding.ty == ty {
            ty.to_string()
        } else {
            std::mem::replace(&mut binding.ty, ty.to_string())
        };
        if !self.loop_stack.is_empty() {
            self.changed.push((frame, index, Some((was, before))));
        }
    }

    /// The key a name node's binding is kept under (`_key`).
    fn key(&self, node: NodeId) -> &str {
        if let Some(key) = self.segment_keys.get(&node) {
            return key;
        }
        match self.kind(node) {
            Kind::Name { id, .. } => id,
            _ => "",
        }
    }

    /// The key a segment's binding is kept under, once its first store decided it
    /// (`_canonical`).
    fn canonical<'k>(&self, key: &'k str) -> Cow<'k, str> {
        if !key.contains(segments::SEGMENT_SEP) {
            return Cow::Borrowed(key);
        }
        // A segment key is spelled per function, and only that function's own frame
        // ever asks for it: no nested scope reaches a name that splits
        match self.frames[self.top()].continued.get(key) {
            Some(found) => Cow::Owned(found.clone()),
            None => Cow::Borrowed(key),
        }
    }

    /// The key a store finds the variable it may continue under (`_continued_key`).
    fn continued_key(&self, name: &str) -> String {
        let frame = &self.frames[self.top()];
        let mut key = Some(self.canonical(name).into_owned());
        while let Some(current) = &key {
            if frame.names.contains_key(current) {
                break;
            }
            key = frame
                .segment_parents
                .get(current)
                .map(|parent| self.canonical(parent).into_owned());
        }
        key.unwrap_or_else(|| name.to_string())
    }

    /// The key a segment's first store binds under: its own, or the one it continues
    /// (`_continued`).
    fn continued(&mut self, name: &str, ty: &str) -> String {
        let top = self.top();
        if !self.frames[top].segment_parents.contains_key(name) {
            return name.to_string();
        }
        let found = self.continued_key(name);
        if found == name || segments::conflicting(&self.frames[top].names[&found].ty, ty) {
            return name.to_string();
        }
        self.frames[top].continued.insert(name.to_string(), found.clone());
        found
    }

    /// Record an assignment (`_bind`).
    #[allow(clippy::too_many_arguments)]
    fn bind(
        &mut self,
        name: &str,
        ty: &str,
        node: NodeId,
        unknown: Option<Unknown>,
        series: bool,
        qual: u8,
        persistent: bool,
    ) -> R<()> {
        let mut name = self.canonical(name).into_owned();
        let home = self.declared_home(&name).unwrap_or_else(|| self.top());
        if !self.frames[home].names.contains_key(&name) {
            name = self.continued(&name, ty);
        }
        let name = name.as_str();
        let line = self.line(node);
        let series = series || self.frames[self.top()].declared_series.contains(name);
        let decl = self.nid(node);
        if !self.frames[home].names.contains_key(name) {
            let mut binding = Binding::new(name);
            binding.ty = ty.to_string();
            binding.line = line;
            binding.unknown = unknown;
            binding.series = series;
            binding.qual = qual;
            binding.depth = self.conds.len() as i64;
            binding.persistent = persistent;
            binding.decl = decl;
            let (index, _) = self.frames[home].names.insert_full(name.to_string(), binding);
            if !self.loop_stack.is_empty() {
                self.changed.push((home, index, None));
            }
            self.note_na_store(home, name, ty, node);
            return Ok(());
        }
        let (index, _, existing) = self.frames[home].names.get_full_mut(name).expect("bound");
        existing.series = existing.series || series;
        existing.persistent = existing.persistent || persistent;
        let qual = if decl.is_some() && decl == existing.decl {
            existing.qual.max(qual)
        } else if existing.persistent {
            SERIES
        } else {
            let depth = usize::try_from(existing.depth).unwrap_or(0);
            let enclosing = self.conds.get(depth..).and_then(|rest| rest.iter().max().copied());
            existing.qual.max(qual).max(enclosing.unwrap_or(CONST))
        };
        let (before, existing_unknown) = (existing.ty.clone(), existing.unknown.is_some());
        let joined = if before == ty {
            before.clone()
        } else {
            self.joined(&before, ty, node, &format!("`{}`", segments::plain_name(name)))?
        };
        let unknown_now = if joined == UNKNOWN && !existing_unknown {
            Some(self.shape_unknown(&before, ty, node).or(unknown).unwrap_or_else(|| {
                self.unknown("joined-branches", node, segments::plain_name(name))
            }))
        } else {
            None
        };
        self.settle(home, index, &joined, qual);
        if let Some(unknown) = unknown_now {
            self.frames[home].names[index].unknown = Some(unknown);
        }
        self.note_na_store(home, name, ty, node);
        self.settle_na_stores(home, name, &joined)
    }

    /// Remember every typeless `na` a value stored into a name holds (`_note_na_store`).
    fn note_na_store(&mut self, frame: usize, name: &str, ty: &str, node: NodeId) {
        if !self.is_expr(node) || !self.stack.contains(&frame) {
            return;
        }
        let found = facts::typeless_nas(self.ast, node, ty);
        if found.is_empty() {
            return;
        }
        let stored = self.frames[frame].na_stores.entry(name.to_string()).or_default();
        for (value, path) in found {
            if !stored.iter().any(|(known, _)| *known == value) {
                stored.push((value, path));
            }
        }
    }

    /// Convert every typeless `na` stored into a name to the na of its type
    /// (`_settle_na_stores`).
    fn settle_na_stores(&mut self, frame: usize, name: &str, ty: &str) -> R<()> {
        if !self.stack.contains(&frame) {
            return Ok(());
        }
        let Some(stored) = self.frames[frame].na_stores.get(name).cloned() else {
            return Ok(());
        };
        for (value, path) in stored {
            let kind = facts::na_widen(&facts::element_at(ty, &path));
            self.record_widen(value, kind)?;
        }
        Ok(())
    }

    /// Join two types one expression may have, reporting a shape conflict (`_joined`).
    fn joined(&mut self, left: &str, right: &str, node: NodeId, what: &str) -> R<String> {
        let joined = join(left, right);
        if is_tuple(left) && is_tuple(right) {
            let lefts = elements_of(left);
            let rights = elements_of(right);
            if lefts.len() == rights.len() {
                let pairs: Vec<(String, String)> = lefts
                    .iter()
                    .zip(&rights)
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .collect();
                for (index, (item, other)) in pairs.iter().enumerate() {
                    self.joined(item, other, node, &format!("element {} of {what}", index + 1))?;
                }
                return Ok(joined);
            }
        }
        let mut conflict = shape_conflict(left, right).map(|(a, b)| (a.to_string(), b.to_string()));
        if conflict.is_none() && joined == UNKNOWN && !no_fit_check(left) && !no_fit_check(right) {
            conflict = Some((left.to_string(), right.to_string()));
        }
        let Some((first, second)) = conflict else { return Ok(joined) };
        let nid = self.nid(node);
        if let Some(nid) = nid
            && !self.shape_diags_named.insert((nid, what.to_string()))
        {
            return Ok(joined);
        }
        let origin = self.shape_unknown(&first, &second, node).unwrap_or_else(|| {
            self.unknown(
                "joined-branches",
                node,
                &format!("{} vs {}", render_ty(&first), render_ty(&second)),
            )
        });
        self.diag(
            &pynecore_codes::TYPE_CONFLICT,
            &[what, &render_ty(&first), &render_ty(&second)],
            node,
            Some(origin),
            "make both branches the same type",
        );
        Ok(joined)
    }

    /// The provenance of a type lost to a shape conflict (`_shape_unknown`).
    fn shape_unknown(&self, left: &str, right: &str, node: NodeId) -> Option<Unknown> {
        shape_conflict(left, right)?;
        Some(Unknown {
            reason: "shape-mismatch".into(),
            line: self.line(node),
            col: self.col(node),
            detail: format!("{} vs {}", render_ty(left), render_ty(right)),
        })
    }

    fn unknown(&self, reason: &str, node: NodeId, detail: &str) -> Unknown {
        Unknown {
            reason: reason.to_string(),
            line: self.line(node),
            col: self.col(node),
            detail: detail.to_string(),
        }
    }

    fn diag(
        &mut self,
        code: &'static Code,
        args: &[&str],
        node: NodeId,
        origin: Option<Unknown>,
        fix: &str,
    ) {
        self.diags.push(Diag {
            message: code.render(args),
            line: self.line(node),
            col: self.col(node),
            origin,
            fix: fix.to_string(),
            end_line: 0,
            end_col: 0,
            code: code.code.to_string(),
            args: args.iter().map(|arg| arg.to_string()).collect(),
        });
    }

    /// Report a node once, however many walks reach it (`_node_diag`).
    fn node_diag(
        &mut self,
        code: &'static Code,
        args: &[&str],
        node: NodeId,
        reason: &str,
        detail: &str,
        fix: &str,
    ) {
        if let Some(nid) = self.nid(node)
            && !self.shape_diags.insert(nid)
        {
            return;
        }
        let origin = self.unknown(reason, node, detail);
        self.diag(code, args, node, Some(origin), fix);
    }

    // --- the per-node type view ------------------------------------------

    /// The type this walk gave a node (`_ty_of`).
    fn ty_of(&self, node: NodeId) -> Ty {
        match self.walked_ty(node) {
            Some(ty) => ty.clone(),
            None => crate::pine_type_rules::get_ty(self.ast, node).into(),
        }
    }

    /// The type this walk gave a node, when it reached it.
    fn walked_ty(&self, node: NodeId) -> Option<&Ty> {
        self.ty.get(node.0 as usize)?.as_ref()
    }

    /// Record a node's type in this walk; a node without an id takes none.
    fn set_walked_ty(&mut self, node: NodeId, ty: Ty) {
        if self.nid(node).is_some() {
            self.ty[node.0 as usize] = Some(ty);
        }
    }

    /// Record a node's type in this walk and join it into the stamp (`_stamp`).
    fn stamp(&mut self, node: NodeId, ty: &str) {
        self.set_walked_ty(node, ty.into());
        self.join_stamp(node, ty);
    }

    fn join_stamp(&mut self, node: NodeId, ty: &str) {
        let lost = |ty: &str| ty == UNKNOWN || ty == UNCHECKED;
        let stamped = match self.ast.extra(node, TY_ATTR) {
            Some(Value::Str(existing)) => {
                if existing == ty && !lost(ty) {
                    return;
                }
                let joined = join(existing, ty);
                // `_restamped`: two walks whose types have no join leave a node
                // that is typed in every instance, which one stamp cannot spell
                if lost(&joined) {
                    if lost(ty) {
                        self.varying.remove(&node);
                    } else if !lost(existing) {
                        self.varying.insert(node);
                    }
                }
                joined
            }
            _ => ty.to_string(),
        };
        self.ast.set_extra(node, TY_ATTR, Value::Str(stamped));
    }

    // --- entry point -----------------------------------------------------

    fn run(&mut self, tree: NodeId) -> R<()> {
        let statements = walk_statements(self.ast, tree);
        for node in statements {
            match self.ast.kind(node) {
                Kind::ImportFrom { module: Some(module), names, .. } if module == "pynecore" => {
                    for &alias in names {
                        if let Kind::Alias { name, asname } = self.ast.kind(alias) {
                            self.lib_aliases.insert(asname.clone().unwrap_or(name.clone()));
                        }
                    }
                }
                Kind::Import { names, .. } => {
                    for &alias in names {
                        if let Kind::Alias { name, asname } = self.ast.kind(alias)
                            && name.starts_with("pynecore.lib")
                        {
                            let bound = asname
                                .clone()
                                .unwrap_or_else(|| name.split('.').next().unwrap_or("").into());
                            self.lib_aliases.insert(bound);
                        }
                    }
                }
                _ => {}
            }
        }
        self.lib_aliases.insert("lib".to_string());

        let body = match self.kind(tree) {
            Kind::Module { body, .. } => body.clone(),
            _ => return Err(Unsupported("PineType of a non-module".into())),
        };
        self.branches = BranchIndex::new(self.ast, &body);
        let bound = facts::bound_positions(self.ast, &body);
        self.module_rebinds = bound
            .into_iter()
            .map(|(name, positions)| {
                let paths = positions.into_iter().map(|at| (at, self.branches.of(at))).collect();
                (name, paths)
            })
            .collect();
        self.module_def_positions = facts::module_defs(self.ast, &body)
            .into_iter()
            .map(|(name, defs)| (name, defs.into_iter().map(|(at, _)| at).collect()))
            .collect();
        self.rebound.insert(String::new(), self.module_rebinds.keys().cloned().collect());
        self.own_proxies = facts::export_proxies(self.ast, &body)
            .into_iter()
            .filter(|(name, stores)| {
                self.module_rebinds.get(name).map_or(0, Vec::len) == *stores
                    && !self.module_def_positions.contains_key(name)
            })
            .map(|(name, _)| name)
            .collect();
        let scan = facts::scan_tree(self.ast, tree)?;
        self.sec_writes = scan.writes;
        self.requested = requested_functions(self.ast, tree);
        self.module_tree = Some(tree);
        self.collect_imports(&body)?;
        self.collect_classes(tree, &scan.annotations)?;
        self.collect(&body, "")?;
        self.body(&body)?;
        self.flush_pending()?;
        self.stamp_window_machines();
        self.stamp_widen_sites();
        self.stamp_instance_vectors(tree);
        self.suppress_pins(tree);
        self.report_context_pins();
        self.report_undecided()?;
        self.report_unhandled_widens()?;
        self.sync_module_bindings();
        let reported = report::unknown_diags(self, tree)?;
        self.diags.extend(reported);
        Ok(())
    }

    /// The module scope's bindings, as the table holds them (`table.bindings['']` is
    /// the module frame's own names).
    fn sync_module_bindings(&mut self) {
        let names = &self.frames[0].names;
        let names = names.iter().map(|(name, bound)| (name.clone(), bound.clone())).collect();
        self.bindings.insert(String::new(), names);
    }

    /// Turn every `UNCHECKED` the walk left behind into `UNKNOWN`
    /// (`_demote_unchecked`), the contexts aside, which [`Engine::finish`] rebuilds.
    ///
    /// `UNCHECKED` exists so that a missing library is reported once instead of at
    /// every use, which the diagnostics are done with by now. The passes that read
    /// the stamps and the table, and the modules that read the interface built from
    /// it, treat a value nothing is known about one way, and this is it.
    fn demote_unchecked(&mut self, tree: NodeId, groups: &mut IndexMap<String, Vec<ImplSig>>) {
        for node in walk(self.ast, tree) {
            if let Some(Value::Str(ty)) = self.ast.extra(node, TY_ATTR)
                && ty.contains(UNCHECKED)
            {
                let ty = demoted(ty);
                set_ty(self.ast, node, &ty);
            }
        }
        for names in self.bindings.values_mut() {
            for binding in names.values_mut() {
                if binding.ty == UNCHECKED && binding.unknown.is_none() {
                    binding.unknown = Some(Unknown {
                        reason: "missing-library".into(),
                        line: binding.line,
                        col: 0,
                        detail: binding.name.clone(),
                    });
                }
                binding.ty = demoted(&binding.ty);
            }
        }
        for func in self.funcs.values_mut() {
            func.params = func.params.iter().map(|ty| demoted(ty)).collect();
            func.ret = demoted(&func.ret);
        }
        for call in &mut self.calls {
            call.ty = demoted(&call.ty);
        }
        for sig in self.class_sigs_table.values_mut() {
            for ty in sig.fields.values_mut() {
                *ty = demoted(ty);
            }
            for export in sig.methods.values_mut().chain(sig.members.values_mut()) {
                demote_export(export);
            }
        }
        for methods in self.extensions.values_mut() {
            for export in methods.values_mut() {
                demote_export(export);
            }
        }
        for impls in groups.values_mut() {
            for imp in impls {
                demote_impl(imp);
            }
        }
    }

    /// Finish the table: the groups, the exportable names, the published methods
    /// and the import records, in the order `run` writes them.
    fn finish(mut self, tree: NodeId) -> R<PineTypeTable> {
        let mut groups = IndexMap::new();
        for key in self.overload_groups.clone() {
            groups.insert(key.clone(), self.impl_sigs(&key)?);
        }
        let body = match self.kind(tree) {
            Kind::Module { body, .. } => body.clone(),
            _ => Vec::new(),
        };
        let overloads = self.overload_groups.clone();
        let exportable: BTreeSet<String> =
            facts::exportable_names(self.ast, &body, &self.module_rebinds, &|name| {
                overloads.contains(name)
            });
        self.publish_methods()?;
        self.record_imports(&body)?;
        self.sync_module_bindings();
        let contexts = if self.unchecked.is_empty() {
            self.contexts
                .iter()
                .map(|(key, &index)| (key.clone(), self.results[index].clone()))
                .collect()
        } else {
            self.demote_unchecked(tree, &mut groups);
            let mut contexts: IndexMap<ContextKey, ContextResult> = IndexMap::new();
            for (key, &index) in &self.contexts {
                let mut result = self.results[index].clone();
                result.params = result.params.iter().map(|ty| demoted(ty)).collect();
                result.ret = demoted(&result.ret);
                let key = ContextKey {
                    params: key.params.iter().map(|ty| demoted(ty)).collect(),
                    env: key
                        .env
                        .iter()
                        .map(|(name, ty, qual)| (name.clone(), demoted(ty), *qual))
                        .collect(),
                    ..key.clone()
                };
                contexts.entry(key).or_insert(result);
            }
            contexts
        };
        Ok(PineTypeTable {
            module_path: self.module_path.clone(),
            bindings: self.bindings,
            funcs: self.funcs,
            contexts,
            calls: self.calls,
            diags: self.diags,
            groups,
            deps: self.deps,
            classes: self.classes.into_iter().filter(|(_, cid)| cid != UNCHECKED).collect(),
            enums: self.enums.into_iter().collect(),
            class_sigs: self.class_sigs_table,
            extensions: self.extensions,
            pins_suppressed: self.pins_suppressed,
            exportable,
            call_pos: self.call_pos,
        })
    }
}

/// A type with every `UNCHECKED` in it read as `UNKNOWN` (`_demoted`). Only a tuple
/// holds one inside: every other shape over an `UNCHECKED` is `UNCHECKED` as a whole.
fn demoted(ty: &str) -> String {
    if ty == UNCHECKED {
        return UNKNOWN.to_string();
    }
    if ty.contains(UNCHECKED) && is_tuple(ty) {
        let elements: Vec<String> = elements_of(ty).into_iter().map(demoted).collect();
        return tuple_of(&elements);
    }
    ty.to_string()
}

/// An implementation's shape with its types demoted (`_demoted_impl`).
fn demote_impl(imp: &mut ImplSig) {
    imp.params = imp.params.iter().map(|ty| demoted(ty)).collect();
    imp.ret = demoted(&imp.ret);
}

/// A published signature with its types demoted (`_demoted_export`).
fn demote_export(export: &mut ExportSig) {
    export.params = export.params.iter().map(|ty| demoted(ty)).collect();
    export.ret = demoted(&export.ret);
    for imp in &mut export.impls {
        demote_impl(imp);
    }
}

/// The module's source path (`getattr(tree, '_module_file_path', '')`).
fn module_file_path(ast: &Ast, tree: NodeId) -> R<String> {
    match ast.extra(tree, "_module_file_path") {
        None => Ok(String::new()),
        Some(Value::Str(path)) => Ok(path.clone()),
        Some(other) => Err(Unsupported(format!("a module path of {other:?}"))),
    }
}

/// Infer and stamp the Pine types of a module, and attach its table
/// (`PineTypeTransformer.visit`).
pub fn run(ast: &mut Ast, module: NodeId, ctx: &Context<'_>) -> Result<NodeId, Error> {
    let module_path = module_file_path(ast, module)?;
    assign_node_ids(ast, module, 0);
    ctx.host.begin_analysis(&module_path)?;
    let result = (|| {
        let mut engine = Engine::new(ast, module, ctx.host, module_path);
        engine.qualify_windows = ctx.user_code;
        engine.source = ctx.source.clone();
        engine.run(module)?;
        engine.finish(module)
    })();
    ctx.host.end_analysis()?;
    let table = result?;
    let value = ast.add_native(table);
    ast.set_extra(module, TABLE_ATTR, value);
    Ok(module)
}
