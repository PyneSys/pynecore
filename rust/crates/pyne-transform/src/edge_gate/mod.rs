//! The `@pyne edge` gate, native: the port of `transformers/pine_edge_gate.py`.
//!
//! The gate is a check, not a step: it reads a module as written, before any
//! transform, and answers the constructs the Pyne Edge profile does not allow, as
//! diagnostics; it changes no tree. The Python gate is the reference and the
//! fallback, and this port must answer the same list for the same input: the same
//! codes, messages, positions, origins and fixes, in the same order. The host
//! runs it while its digest is current (`ported.json`, entry `EdgeGate`) and
//! compares the two lists under `PYNE_AST_BACKEND=verify`.
//!
//! The profile itself is data: `transformers/edge_rules.json`, compiled in by
//! `build.rs` ([`rules`]). The revision is pinned here as in the Python gate; a
//! data file of another revision fails the build. Where a read resolves is the
//! gate's own scope rule ([`scopes`]), read from the tree alone, so the answer is
//! the same whatever interpreter hands the tree over.

mod pattern;
mod scopes;

use std::collections::{HashMap, HashSet};

use pyne_ast::walk::{children, descendants, walk_statements};
use pyne_ast::{Ast, Category, CmpOperator, Constant, ExprContext, Int, Kind, NodeId, Unsupported};
use pynecore_codes::{
    Code, EDGE_ASSERT_MESSAGE, EDGE_ATTRIBUTE_ASSIGNMENT, EDGE_CALL, EDGE_CLASS, EDGE_DECORATOR,
    EDGE_IMPORT, EDGE_LAMBDA, EDGE_PYTHON_BUILTIN, EDGE_RESERVED_NAME, EDGE_SUBSCRIPT_ASSIGNMENT,
    EDGE_SYNTAX,
};

use crate::pine_type_rules::FactoryFields;
use crate::pine_type_table::{Diag, Unknown};
use pattern::Pattern;
use scopes::{ScopeNames, scope_locals};

/// The Pyne Edge profile, as `build.rs` wrote it from `edge_rules.json`.
mod rules {
    include!(concat!(env!("OUT_DIR"), "/edge_rules.rs"));
}

/// The profile revision this gate was written against; `edge_rules.json` must
/// carry the same one.
pub const EDGE_RULES_VERSION: &str = "2026.12.2";

const _: () = assert!(
    same(rules::RULES_VERSION, EDGE_RULES_VERSION),
    "edge_rules.json carries another profile revision than the native edge gate is written \
     against: revise the gate"
);

const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut at = 0;
    while at < a.len() {
        if a[at] != b[at] {
            return false;
        }
        at += 1;
    }
    true
}

/// Script decorators, spelled `@script.<name>(...)` on the lib's `script`.
const SCRIPT_DECORATORS: &[&str] = &["indicator", "strategy", "library"];

/// How a rejected node is named in a message, as the subject of its sentence.
const NODE_LABELS: &[(&str, &str)] = &[
    ("AsyncFunctionDef", "`async def`"),
    ("AsyncFor", "`async for`"),
    ("AsyncWith", "`async with`"),
    ("Await", "`await`"),
    ("Try", "`try`"),
    ("TryStar", "`try`"),
    ("Raise", "`raise`"),
    ("With", "`with`"),
    ("Delete", "`del`"),
    ("Global", "`global`"),
    ("Nonlocal", "`nonlocal`"),
    ("Match", "`match`"),
    ("Yield", "`yield`"),
    ("YieldFrom", "`yield from`"),
    ("List", "A list literal"),
    ("Dict", "A dict literal"),
    ("Set", "A set literal"),
    ("ListComp", "A list comprehension"),
    ("SetComp", "A set comprehension"),
    ("DictComp", "A dict comprehension"),
    ("GeneratorExp", "A generator expression"),
    ("JoinedStr", "An f-string"),
    ("NamedExpr", "A `:=` assignment"),
    ("Starred", "A starred expression"),
    ("Slice", "A slice"),
];

/// How a rejected operator is spelled in a message.
const OP_SYMBOLS: &[(&str, &str)] = &[
    ("BitOr", "|"),
    ("BitAnd", "&"),
    ("BitXor", "^"),
    ("LShift", "<<"),
    ("RShift", ">>"),
    ("MatMult", "@"),
    ("Invert", "~"),
    ("Is", "is"),
    ("IsNot", "is not"),
    ("In", "in"),
    ("NotIn", "not in"),
];

/// Stack the walk keeps free before it recurses, and how much it adds when it
/// runs short: a module nested as deep as the parser allows is walked whole.
const STACK_RED_ZONE: usize = 128 * 1024;
const STACK_GROWTH: usize = 4 * 1024 * 1024;

/// How deep the walk nests on a target whose stack cannot grow, before it leaves
/// the module to the host's Python gate rather than overflow.
const FIXED_STACK_DEPTH: usize = 400;

type Result<T> = std::result::Result<T, Unsupported>;

/// Every construct of a module the profile does not allow, in source order.
///
/// Runs on the tree AS PARSED, before any transform: the transforms inject the
/// plumbing no script wrote and no profile should judge. Each finding names the
/// construct and the nearest Pine form; the walk does not descend into a rejected
/// construct, so one construct is one finding.
///
/// :param ast: The arena holding the module.
/// :param module: The parsed module.
/// :param source: The text the module was parsed from: the escapes of a string
///     literal are read from it.
/// :return: The findings, as diagnostics with an `edge-*` origin.
/// :raises Unsupported: When `module` is no module, or a string constant carries
///     no position: a tree the parser did not produce; or, on a target whose stack
///     cannot grow, when the module nests deeper than [`FIXED_STACK_DEPTH`].
pub fn gate_module(ast: &Ast, module: NodeId, source: &str) -> Result<Vec<Diag>> {
    let mut gate = Gate::new(ast, module, source)?;
    gate.collect();
    gate.visit(module)?;
    Ok(gate.diags)
}

/// One walk over one module.
struct Gate<'a> {
    ast: &'a Ast,
    module: NodeId,
    body: Vec<NodeId>,
    dunder_patterns: Vec<Pattern>,
    /// The source lines as bytes, split where the parser counts lines: the tree's
    /// columns are UTF-8 byte offsets
    source_lines: Vec<&'a [u8]>,
    /// Lib name -> what it stands for, for the lib names Python's builtins would
    /// answer here: the collection drops every one a module-wide lib import binds
    lib_builtins: HashMap<String, String>,
    diags: Vec<Diag>,
    /// bound name -> (module, original name) for every `from X import y [as z]`
    from_imports: HashMap<String, (String, String)>,
    /// Every name any import binds, allowed or not
    import_bound: HashSet<String>,
    /// Names bound to the lib itself (`lib`) or to its `script`
    lib_names: HashSet<String>,
    script_names: HashSet<String>,
    def_names: HashSet<String>,
    /// name -> index of the first module statement that binds it
    module_bound_at: HashMap<String, usize>,
    /// The names the module's statements leave in its namespace, each with the
    /// source position from which it is bound
    module_bound_from: HashMap<String, (i64, i64)>,
    allowed_lambdas: HashSet<NodeId>,
    allowed_lists: HashSet<NodeId>,
    allowed_slices: HashSet<NodeId>,
    allowed_dicts: HashSet<NodeId>,
    /// For each enclosing function, innermost last: the function, name -> index
    /// of the body statement that first binds it (-1 for a parameter; collected
    /// when the first attribute store asks), and the body statement being visited
    functions: Vec<NodeId>,
    locals: Vec<Option<HashMap<String, i64>>>,
    local_index: Vec<i64>,
    stmt_index: usize,
    reported: HashSet<NodeId>,
    /// The functions, classes and lambdas whose body is being visited, innermost last
    scopes: Vec<NodeId>,
    /// class -> the names its body statements visited so far left in its namespace
    class_bound: HashMap<NodeId, HashSet<String>>,
    /// scope -> its locals and the names it declares `global`, collected when
    /// the first read asks
    scope_names: HashMap<NodeId, ScopeNames>,
    /// How many visits are open, innermost included
    depth: usize,
}

impl<'a> Gate<'a> {
    fn new(ast: &'a Ast, module: NodeId, source: &'a str) -> Result<Gate<'a>> {
        let Kind::Module { body, .. } = ast.kind(module) else {
            return Err(Unsupported("the edge gate reads a module".to_string()));
        };
        // `build.rs` compiled every one of them: a pattern outside the subset fails the build
        let dunder_patterns = rules::DUNDER_PATTERNS
            .iter()
            .map(|pattern| Pattern::compile(pattern).expect("build.rs compiles every pattern"))
            .collect();
        Ok(Gate {
            ast,
            module,
            body: body.clone(),
            dunder_patterns,
            source_lines: split_lines(source.as_bytes()),
            lib_builtins: rules::LIB_BUILTIN_NAMES
                .iter()
                .map(|(name, meaning)| (name.to_string(), meaning.to_string()))
                .collect(),
            diags: Vec::new(),
            from_imports: HashMap::new(),
            import_bound: HashSet::new(),
            lib_names: HashSet::new(),
            script_names: HashSet::new(),
            def_names: HashSet::new(),
            module_bound_at: HashMap::new(),
            module_bound_from: HashMap::new(),
            allowed_lambdas: HashSet::new(),
            allowed_lists: HashSet::new(),
            allowed_slices: HashSet::new(),
            allowed_dicts: HashSet::new(),
            functions: Vec::new(),
            locals: Vec::new(),
            local_index: Vec::new(),
            stmt_index: 0,
            reported: HashSet::new(),
            scopes: Vec::new(),
            class_bound: HashMap::new(),
            scope_names: HashMap::new(),
            depth: 0,
        })
    }

    // --- collection pre-pass ---------------------------------------------

    fn collect(&mut self) {
        let ast = self.ast;
        // A lib import binds module-wide only where lowering puts it: at module
        // level (the normalizer) or lifted out of a function body it stands in
        // directly (the lifter). The walk yields a function before its body, so
        // the lifted ones are known when they are reached
        let mut module_wide: HashSet<NodeId> = self.body.iter().copied().collect();
        for node in walk_statements(ast, self.module) {
            match ast.kind(node) {
                Kind::FunctionDef { name, body, .. } => {
                    self.def_names.insert(name.clone());
                    module_wide.extend(body.iter().copied().filter(|&stmt| {
                        matches!(ast.kind(stmt), Kind::ImportFrom { module, .. }
                            if is_lib_module(module.as_deref().unwrap_or("")))
                    }));
                }
                Kind::AsyncFunctionDef { name, .. } | Kind::ClassDef { name, .. } => {
                    self.def_names.insert(name.clone());
                }
                Kind::ImportFrom { module, names, .. } => {
                    let module = module.as_deref().unwrap_or("");
                    let lib_module = is_lib_module(module);
                    let binds_module = module_wide.contains(&node);
                    for &alias in names {
                        let (name, bound) = alias_names(ast, alias);
                        self.from_imports
                            .insert(bound.to_string(), (module.to_string(), name.to_string()));
                        self.import_bound.insert(bound.to_string());
                        if module == "pynecore" && name == "lib" {
                            self.lib_names.insert(bound.to_string());
                            if binds_module {
                                self.lib_builtins.remove(bound);
                            }
                        } else if lib_module {
                            if module == "pynecore.lib" && name == "script" {
                                self.script_names.insert(bound.to_string());
                            }
                            // The lib's own star import binds every lib name -- it is
                            // rejected once, its uses must not cascade
                            if module == "pynecore.lib" && name == "*" {
                                self.lib_builtins.clear();
                            }
                            if binds_module {
                                self.lib_builtins.remove(bound);
                            }
                        }
                    }
                }
                Kind::Import { names, .. } => {
                    for &alias in names {
                        let Kind::Alias { name, asname } = ast.kind(alias) else { continue };
                        let bound = asname.as_deref().unwrap_or(first_part(name));
                        self.import_bound.insert(bound.to_string());
                        if asname.is_some() && name == "pynecore.lib" {
                            self.lib_names.insert(bound.to_string());
                        }
                        if module_wide.contains(&node) && is_lib_module(name) {
                            // The normalizer reads a lib module by its last part
                            let read = asname.as_deref().unwrap_or(last_part(name));
                            self.lib_builtins.remove(read);
                        }
                    }
                }
                _ => {}
            }
        }
        for (index, &stmt) in self.body.iter().enumerate() {
            for name in stored_names(ast, stmt) {
                self.module_bound_at.entry(name).or_insert(index);
            }
        }
        self.module_bound_from = binding_points(ast, &self.body);
        // `field(default_factory=lambda: ...)` is the one legitimate lambda: a UDT
        // field's default, as the value of a field in a decorated class body
        let factory = FactoryFields::new(ast, self.module);
        for node in walk_statements(ast, self.module) {
            let Kind::ClassDef { decorator_list, .. } = ast.kind(node) else { continue };
            if decorator_list.len() != 1
                || !self.decorator_ok(decorator_list[0], rules::CLASS_DECORATORS, false)
            {
                continue;
            }
            for call in factory.of(ast, node) {
                if let Kind::Call { keywords, .. } = ast.kind(call)
                    && let Kind::Keyword { value, .. } = ast.kind(keywords[0])
                {
                    self.allowed_lambdas.insert(*value);
                }
            }
        }
        // `__all__ = ['name', ...]` at module level is the one legitimate list literal
        for &stmt in &self.body {
            let Kind::Assign { targets, value, .. } = ast.kind(stmt) else { continue };
            if targets.len() != 1 {
                continue;
            }
            if matches!(ast.kind(targets[0]), Kind::Name { id, .. } if id == "__all__")
                && let Kind::List { elts, .. } = ast.kind(*value)
                && elts.iter().all(|&elt| is_str_constant(ast, elt))
            {
                self.allowed_lists.insert(*value);
            }
        }
        // `a, b = f(...)[:2]` is the one legitimate slice: the prefix unpack of a
        // call's tuple
        for node in walk_statements(ast, self.module) {
            if let Some(prefix) = prefix_unpack_slice(ast, node) {
                self.allowed_slices.insert(prefix);
            }
        }
        // `return {'name': value, ...}` in the script function's own body is the
        // one legitimate dict literal: the values the script outputs, by name
        for &stmt in &self.body {
            let Kind::FunctionDef { body, decorator_list, .. } = ast.kind(stmt) else { continue };
            if !decorator_list.iter().any(|&decorator| self.decorator_ok(decorator, &[], true)) {
                continue;
            }
            for result in own_returns(ast, body) {
                if let Kind::Dict { keys, .. } = ast.kind(result)
                    && keys.iter().all(|key| key.is_some_and(|key| is_str_constant(ast, key)))
                {
                    self.allowed_dicts.insert(result);
                }
            }
        }
    }

    // --- the walk --------------------------------------------------------

    fn visit(&mut self, node: NodeId) -> Result<()> {
        if self.depth >= FIXED_STACK_DEPTH && stacker::remaining_stack().is_none() {
            return Err(Unsupported(
                "a module nested deeper than a stack that cannot grow walks".into(),
            ));
        }
        self.depth += 1;
        let result = stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || self.visit_node(node));
        self.depth -= 1;
        result
    }

    fn visit_node(&mut self, node: NodeId) -> Result<()> {
        let ast = self.ast;
        let kind = ast.name(node);
        match ast.kind(node) {
            Kind::List { elts, .. } if self.allowed_lists.contains(&node) => {
                // Its elements are string constants: only their escapes are left
                for &element in elts {
                    self.check_string(element)?;
                }
                return Ok(());
            }
            // Its one child is the integer bound
            Kind::Slice { .. } if self.allowed_slices.contains(&node) => return Ok(()),
            Kind::Dict { keys, values } if self.allowed_dicts.contains(&node) => {
                // Its keys are string constants; the values are ordinary expressions
                for (key, &value) in keys.iter().zip(values) {
                    if let Some(key) = key {
                        self.check_string(*key)?;
                    }
                    self.visit(value)?;
                }
                return Ok(());
            }
            _ => {}
        }
        if !rules::NODES.contains(&kind) && ast[node].loc.lineno.is_some() {
            let label = NODE_LABELS
                .iter()
                .find(|(name, _)| *name == kind)
                .map_or_else(|| format!("`{kind}`"), |(_, label)| label.to_string());
            self.report(
                node,
                "edge-syntax",
                &EDGE_SYNTAX,
                vec![label],
                "write it with Pine constructs only",
                None,
            );
            return Ok(());
        }
        match ast.kind(node) {
            Kind::Module { body, .. } => {
                for (index, &stmt) in body.iter().enumerate() {
                    self.stmt_index = index;
                    self.visit(stmt)?;
                }
                return Ok(());
            }
            Kind::Import { .. } | Kind::ImportFrom { .. } => self.check_import(node)?,
            Kind::FunctionDef { body, .. } => {
                self.check_function(node)?;
                // The body is visited statement by statement, so a store on a name
                // knows whether the name is bound yet
                self.functions.push(node);
                self.locals.push(None);
                self.local_index.push(-1);
                for child in children(ast, node) {
                    if ast.kind(child).class().category != Category::Stmt {
                        self.visit(child)?;
                    }
                }
                self.scopes.push(node);
                for (index, &stmt) in body.iter().enumerate() {
                    *self.local_index.last_mut().expect("a function is being visited") =
                        index as i64;
                    self.visit(stmt)?;
                }
                self.scopes.pop();
                self.functions.pop();
                self.locals.pop();
                self.local_index.pop();
                return Ok(());
            }
            Kind::ClassDef { name, body, .. } => {
                self.check_ident(node, name);
                if self.is_protocol_shim(node) {
                    // Only the ellipsis bodies are inert: the signatures still run,
                    // and a docstring is a string literal like any other
                    for &stmt in body {
                        match ast.kind(stmt) {
                            Kind::Expr { value } => self.check_string(*value)?,
                            Kind::FunctionDef { args, returns, .. } => {
                                self.visit(*args)?;
                                if let Some(returns) = returns {
                                    self.visit(*returns)?;
                                }
                            }
                            _ => {}
                        }
                    }
                    return Ok(());
                }
                if self.is_enum(node) {
                    self.check_enum(node);
                } else {
                    self.check_class(node);
                }
                return self.visit_scope(node, body);
            }
            Kind::Call { func, .. } => {
                if self.builtin_read(*func).is_none() {
                    self.check_call(node);
                }
            }
            Kind::Lambda { body, .. } => {
                if !self.allowed_lambdas.contains(&node) {
                    self.report(
                        node,
                        "edge-lambda",
                        &EDGE_LAMBDA,
                        vec![],
                        "define a function instead",
                        None,
                    );
                    return Ok(());
                }
                return self.visit_scope(node, &[*body]);
            }
            Kind::Assert { test, msg: Some(msg) } if !is_str_constant(ast, *msg) => {
                // A failed assertion ends the run on every runtime, and a compiled
                // script carries its message verbatim: only a string literal can be
                self.report(
                    *msg,
                    "edge-assert",
                    &EDGE_ASSERT_MESSAGE,
                    vec![],
                    "write the message as a string literal",
                    None,
                );
                // The rejected message is one finding; the condition is still read
                return self.visit(*test);
            }
            Kind::Subscript { ctx: ExprContext::Store, .. } => {
                self.report(
                    node,
                    "edge-subscript",
                    &EDGE_SUBSCRIPT_ASSIGNMENT,
                    vec![],
                    "use array.set()",
                    None,
                );
            }
            Kind::Attribute { attr, ctx, .. } => {
                self.check_ident(node, attr);
                if *ctx == ExprContext::Store {
                    self.check_attribute_store(node);
                }
            }
            Kind::Name { id, .. } => {
                self.check_ident(node, id);
                if let Some(name) = self.builtin_read(node) {
                    let meaning = self.lib_builtins[&name].clone();
                    let fix = format!("from pynecore.lib import {name}");
                    self.report(
                        node,
                        "edge-builtin",
                        &EDGE_PYTHON_BUILTIN,
                        vec![name, meaning],
                        &fix,
                        None,
                    );
                }
            }
            Kind::Arg { arg, .. } => self.check_ident(node, arg),
            Kind::BinOp { op, .. } | Kind::AugAssign { op, .. } => {
                self.check_op(node, op.name(), rules::BIN_OPS)
            }
            Kind::UnaryOp { op, .. } => self.check_op(node, op.name(), rules::UNARY_OPS),
            Kind::BoolOp { op, .. } => self.check_op(node, op.name(), rules::BOOL_OPS),
            Kind::Compare { ops, .. } => {
                if ops.len() > 1 {
                    self.report(
                        node,
                        "edge-syntax",
                        &EDGE_SYNTAX,
                        vec!["A chained comparison".into()],
                        "compare pairwise, joined with and",
                        None,
                    );
                }
                for op in ops {
                    self.check_op(node, CmpOperator::name(*op), rules::CMP_OPS);
                }
            }
            Kind::Constant { .. } => self.check_string(node)?,
            Kind::For { orelse, .. } | Kind::While { orelse, .. } if !orelse.is_empty() => {
                self.report(
                    orelse[0],
                    "edge-syntax",
                    &EDGE_SYNTAX,
                    vec!["A loop's `else` clause".into()],
                    "put the code after the loop",
                    None,
                );
            }
            Kind::Keyword { arg, value } => match arg {
                None => self.report(
                    *value,
                    "edge-syntax",
                    &EDGE_SYNTAX,
                    vec!["Keyword unpacking (`**`)".into()],
                    "pass the arguments one by one",
                    None,
                ),
                Some(arg) => self.check_ident(node, arg),
            },
            _ => {}
        }
        for child in children(ast, node) {
            self.visit(child)?;
        }
        Ok(())
    }

    // --- structural rules ------------------------------------------------

    fn check_import(&mut self, node: NodeId) -> Result<()> {
        let ast = self.ast;
        let (Kind::Import { names, .. } | Kind::ImportFrom { names, .. }) = ast.kind(node) else {
            return Ok(());
        };
        for &alias in names {
            let Kind::Alias { name, asname } = ast.kind(alias) else { continue };
            self.check_ident(node, asname.as_deref().unwrap_or(last_part(name)));
        }
        const FIX: &str = "import from pynecore or lib.*";
        if let Kind::ImportFrom { module, level, .. } = ast.kind(node) {
            if level.unwrap_or(0) != 0 {
                self.report(
                    node,
                    "edge-import",
                    &EDGE_IMPORT,
                    vec!["A relative import".into()],
                    FIX,
                    None,
                );
                return Ok(());
            }
            if names.iter().any(|&alias| alias_names(ast, alias).0 == "*") {
                self.report(
                    node,
                    "edge-import",
                    &EDGE_IMPORT,
                    vec!["A star import".into()],
                    "import the names one by one",
                    None,
                );
                return Ok(());
            }
            let module = module.as_deref().unwrap_or("");
            if has_allowed_prefix(module) {
                return Ok(());
            }
            let Some((_, allowed)) = rules::FROM_MODULES.iter().find(|(name, _)| *name == module)
            else {
                self.report(
                    node,
                    "edge-import",
                    &EDGE_IMPORT,
                    vec![format!("The module `{module}`")],
                    FIX,
                    None,
                );
                return Ok(());
            };
            for &alias in names {
                let name = alias_names(ast, alias).0;
                if !allowed.contains(&name) {
                    self.report(
                        node,
                        "edge-import",
                        &EDGE_IMPORT,
                        vec![format!("`{module}.{name}`")],
                        FIX,
                        None,
                    );
                }
            }
            return Ok(());
        }
        for &alias in names {
            let name = alias_names(ast, alias).0;
            if !has_allowed_prefix(name) {
                self.report(
                    node,
                    "edge-import",
                    &EDGE_IMPORT,
                    vec![format!("The module `{name}`")],
                    FIX,
                    None,
                );
            }
        }
        Ok(())
    }

    fn check_function(&mut self, node: NodeId) -> Result<()> {
        let ast = self.ast;
        let Kind::FunctionDef { name, args, decorator_list, .. } = ast.kind(node) else {
            return Ok(());
        };
        self.check_ident(node, name);
        if has_special_parameters(ast, *args) {
            self.report(
                node,
                "edge-syntax",
                &EDGE_SYNTAX,
                vec!["A `*args`, `**kwargs`, keyword-only or positional-only parameter".into()],
                "declare plain positional parameters",
                None,
            );
        }
        for &decorator in decorator_list {
            if !self.decorator_ok(decorator, rules::FUNC_DECORATORS, true) {
                self.report(
                    decorator,
                    "edge-decorator",
                    &EDGE_DECORATOR,
                    vec![],
                    "remove the decorator",
                    None,
                );
            }
        }
        Ok(())
    }

    fn check_class(&mut self, node: NodeId) {
        let ast = self.ast;
        let Kind::ClassDef { bases, keywords, body, decorator_list, .. } = ast.kind(node) else {
            return;
        };
        if !bases.is_empty() || !keywords.is_empty() {
            self.report(
                node,
                "edge-class",
                &EDGE_CLASS,
                vec!["A class cannot have base classes or keywords.".into()],
                "remove the base classes",
                None,
            );
        }
        if decorator_list.len() != 1
            || !self.decorator_ok(decorator_list[0], rules::CLASS_DECORATORS, false)
        {
            self.report(
                node,
                "edge-class",
                &EDGE_CLASS,
                vec!["A class needs exactly one `@udt` or `@dataclass` decorator.".into()],
                "decorate it with @udt",
                None,
            );
        }
        for &stmt in without_docstring(ast, body) {
            match ast.kind(stmt) {
                Kind::FunctionDef { .. } => self.check_member(stmt),
                Kind::AnnAssign { .. } | Kind::Pass => {}
                _ => self.report(
                    stmt,
                    "edge-class",
                    &EDGE_CLASS,
                    vec!["A class body can hold only annotated fields and methods.".into()],
                    "declare fields and methods only",
                    None,
                ),
            }
        }
    }

    /// A method in a class body: Pine's `method m(Type this)` spelled in the class,
    /// so it takes no decorator and its receiver first.
    fn check_member(&mut self, node: NodeId) {
        let ast = self.ast;
        let Kind::FunctionDef { args, decorator_list, .. } = ast.kind(node) else { return };
        if !decorator_list.is_empty() {
            self.report(
                node,
                "edge-class",
                &EDGE_CLASS,
                vec!["A method in a class body takes no decorator.".into()],
                "drop the decorator: a method takes its receiver first",
                None,
            );
        } else if let Kind::Arguments { posonlyargs, args, .. } = ast.kind(*args)
            && posonlyargs.is_empty()
            && args.is_empty()
        {
            self.report(
                node,
                "edge-class",
                &EDGE_CLASS,
                vec!["A method takes its receiver as its first parameter.".into()],
                "take the receiver as the first parameter",
                None,
            );
        }
    }

    /// A Pine `enum`: a class whose single base is a string enum base of the
    /// profile, under whatever name it was imported.
    fn is_enum(&self, node: NodeId) -> bool {
        let Kind::ClassDef { bases, .. } = self.ast.kind(node) else { return false };
        let [base] = bases[..] else { return false };
        let Kind::Name { id, .. } = self.ast.kind(base) else { return false };
        self.from_imports.get(id).is_some_and(|(module, name)| {
            rules::ENUM_BASES.iter().any(|(m, n)| m == module && n == name)
        })
    }

    /// An enum declares its members and nothing else: each one is its title, a
    /// string literal assigned to the member's name.
    fn check_enum(&mut self, node: NodeId) {
        let ast = self.ast;
        let Kind::ClassDef { keywords, body, decorator_list, .. } = ast.kind(node) else {
            return;
        };
        if !keywords.is_empty() || !decorator_list.is_empty() {
            self.report(
                node,
                "edge-class",
                &EDGE_CLASS,
                vec!["An enum takes no decorator and no class keywords.".into()],
                "remove the decorator and the keywords",
                None,
            );
        }
        for &stmt in without_docstring(ast, body) {
            let member = match ast.kind(stmt) {
                Kind::Pass => continue,
                Kind::Assign { targets, value, .. } => {
                    targets.len() == 1
                        && matches!(ast.kind(targets[0]), Kind::Name { .. })
                        && is_str_constant(ast, *value)
                }
                _ => false,
            };
            if !member {
                self.report(
                    stmt,
                    "edge-class",
                    &EDGE_CLASS,
                    vec!["An enum body can hold only `member = 'title'` assignments.".into()],
                    "declare the members only",
                    None,
                );
            }
        }
    }

    /// A library export's signature shim: `class _ProtocolX(Protocol)` with
    /// ellipsis-body method declarations only -- the compiler's typing
    /// scaffolding, erased at run time.
    fn is_protocol_shim(&self, node: NodeId) -> bool {
        let ast = self.ast;
        let Kind::ClassDef { bases, keywords, body, decorator_list, .. } = ast.kind(node) else {
            return false;
        };
        let [base] = bases[..] else { return false };
        let Kind::Name { id, .. } = ast.kind(base) else { return false };
        if !keywords.is_empty() || !decorator_list.is_empty() || !self.is_typing_protocol(id) {
            return false;
        }
        let body = without_docstring(ast, body);
        !body.is_empty()
            && body.iter().all(|&stmt| {
                matches!(ast.kind(stmt), Kind::FunctionDef { name, decorator_list, body, .. }
                    if name == "__call__" && decorator_list.is_empty() && body.len() == 1
                        && is_ellipsis(ast, body[0]))
            })
    }

    /// A double-underscore name is the pipeline's unless the compiler spells it.
    fn check_ident(&mut self, node: NodeId, name: &str) {
        if !is_dunder(name) || rules::DUNDER_NAMES.contains(&name) {
            return;
        }
        if self.dunder_patterns.iter().any(|pattern| pattern.matches(name))
            || self.reported.contains(&node)
        {
            return;
        }
        self.report(
            node,
            "edge-name",
            &EDGE_RESERVED_NAME,
            vec![name.to_string()],
            "rename the identifier",
            None,
        );
    }

    fn check_call(&mut self, node: NodeId) {
        let ast = self.ast;
        let Kind::Call { func, .. } = ast.kind(node) else { return };
        let func = *func;
        const COMPUTED: &str = "Calling a computed expression";
        const COMPUTED_FIX: &str = "call a defined function or a lib name";
        match ast.kind(func) {
            Kind::Attribute { .. } => {
                if attribute_chain(ast, func).is_none() {
                    self.report(
                        func,
                        "edge-call",
                        &EDGE_SYNTAX,
                        vec![COMPUTED.into()],
                        COMPUTED_FIX,
                        None,
                    );
                }
            }
            Kind::Name { id, .. } => {
                if self.def_names.contains(id)
                    || self.import_bound.contains(id)
                    || rules::BUILTIN_CALLS.contains(&id.as_str())
                {
                    return;
                }
                let mut builtins = rules::BUILTIN_CALLS.to_vec();
                builtins.sort_unstable();
                self.report(
                    func,
                    "edge-call",
                    &EDGE_CALL,
                    vec![id.clone(), builtins.join(", ")],
                    "call a defined function, an imported name or a lib name",
                    None,
                );
            }
            _ => self.report(
                func,
                "edge-call",
                &EDGE_SYNTAX,
                vec![COMPUTED.into()],
                COMPUTED_FIX,
                None,
            ),
        }
    }

    /// Visit a class or a lambda: the body in its own scope, the rest -- bases,
    /// decorators, parameter defaults -- in the enclosing one, where it runs.
    fn visit_scope(&mut self, node: NodeId, body: &[NodeId]) -> Result<()> {
        let ast = self.ast;
        for child in children(ast, node) {
            if !body.contains(&child) {
                self.visit(child)?;
            }
        }
        self.scopes.push(node);
        // A class body runs statement by statement: its bindings are recorded after
        // each one, so a read knows whether its class binding exists yet
        let class = matches!(ast.kind(node), Kind::ClassDef { .. });
        if class {
            self.class_bound.entry(node).or_default();
        }
        for &child in body {
            self.visit(child)?;
            if class && ast.kind(child).class().category == Category::Stmt {
                let bound = binding_points(ast, &[child]);
                self.class_bound.entry(node).or_default().extend(bound.into_keys());
            }
        }
        self.scopes.pop();
        Ok(())
    }

    /// The lib name a read resolves to Python's builtin for, `None` when it does not.
    ///
    /// The gate's own scope rule decides ([`scope_locals`]), as the Python gate's
    /// `_builtin_read` documents it: a read in a function or lambda body is a
    /// binding when the name is a local of that body or of an enclosing function or
    /// lambda, and a scope on the way that declares it `global` sends the read to
    /// the module; a class scope is seen by its own body only, where a local of the
    /// class is the binding once a body statement binding it ran. At the module a
    /// read is the builtin unless a module statement binds the name; a read that
    /// runs while the module is initialized sees only a binding made ahead of it,
    /// and a function or lambda body is taken to run once it is.
    fn builtin_read(&mut self, node: NodeId) -> Option<String> {
        let ast = self.ast;
        let Kind::Name { id: name, ctx: ExprContext::Load } = ast.kind(node) else {
            return None;
        };
        if !self.lib_builtins.contains_key(name) {
            return None;
        }
        for (depth, &owner) in self.scopes.iter().rev().enumerate() {
            let names = self.scope_names.entry(owner).or_insert_with(|| scope_locals(ast, owner));
            if matches!(ast.kind(owner), Kind::ClassDef { .. }) {
                if depth > 0 {
                    continue;
                }
                if names.globals.contains(name) {
                    break;
                }
                if names.locals.contains(name) {
                    if self.class_bound.get(&owner).is_some_and(|bound| bound.contains(name)) {
                        return None;
                    }
                    break;
                }
                continue;
            }
            if names.globals.contains(name) {
                break;
            }
            if names.locals.contains(name) {
                return None;
            }
        }
        let Some(&bound_from) = self.module_bound_from.get(name) else {
            return Some(name.clone());
        };
        let in_function = self.scopes.iter().any(|&owner| {
            matches!(ast.kind(owner), Kind::FunctionDef { .. } | Kind::Lambda { .. })
        });
        let at = (ast[node].loc.lineno.unwrap_or(0), ast[node].loc.col_offset.unwrap_or(0));
        if in_function || bound_from <= at {
            return None;
        }
        Some(name.clone())
    }

    fn check_attribute_store(&mut self, node: NodeId) {
        let ast = self.ast;
        let Some(chain) = attribute_chain(ast, node) else { return };
        let root = chain[0];
        if !self.def_names.contains(root) && !self.import_bound.contains(root) {
            return;
        }
        // A value of that name stands in front of the function or module
        for depth in 0..self.locals.len() {
            let bound =
                self.locals[depth].get_or_insert_with(|| scope_bound(ast, self.functions[depth]));
            if bound.get(root).is_some_and(|&at| at <= self.local_index[depth]) {
                return;
            }
        }
        if self.module_bound_at.get(root).copied().unwrap_or(self.body.len()) < self.stmt_index {
            return;
        }
        let root = root.to_string();
        self.report(
            node,
            "edge-attr-store",
            &EDGE_ATTRIBUTE_ASSIGNMENT,
            vec![root],
            "set fields of @udt objects only",
            None,
        );
    }

    fn decorator_ok(
        &self,
        decorator: NodeId,
        allowed: &[(&str, &str)],
        allow_script: bool,
    ) -> bool {
        let ast = self.ast;
        if allow_script
            && let Kind::Call { func, .. } = ast.kind(decorator)
            && let Some(chain) = attribute_chain(ast, *func)
        {
            // A script decorator configures the script: it is always CALLED
            let chain: Vec<&str> = if self.lib_names.contains(chain[0]) {
                chain[1..].to_vec()
            } else if self.script_names.contains(chain[0]) {
                std::iter::once("script").chain(chain[1..].iter().copied()).collect()
            } else {
                chain
            };
            if let ["script", name] = chain[..]
                && SCRIPT_DECORATORS.contains(&name)
            {
                return true;
            }
        }
        if let Kind::Name { id, .. } = ast.kind(decorator) {
            return self.from_imports.get(id).is_some_and(|(module, name)| {
                allowed.iter().any(|(m, n)| m == module && n == name)
            });
        }
        false
    }

    /// Whether `name` denotes `typing.Protocol` at the current module statement:
    /// the binding in effect is the LAST one in source order before it.
    fn is_typing_protocol(&self, name: &str) -> bool {
        let ast = self.ast;
        let mut protocol = false;
        for &stmt in &self.body[..self.stmt_index.min(self.body.len())] {
            match ast.kind(stmt) {
                Kind::ImportFrom { module, names, level, .. } => {
                    for &alias in names {
                        let (imported, bound) = alias_names(ast, alias);
                        if bound == name {
                            protocol = module.as_deref() == Some("typing")
                                && level.unwrap_or(0) == 0
                                && imported == "Protocol";
                        }
                    }
                }
                Kind::Import { names, .. } => {
                    for &alias in names {
                        let Kind::Alias { name: imported, asname } = ast.kind(alias) else {
                            continue;
                        };
                        if asname.as_deref().unwrap_or(first_part(imported)) == name {
                            protocol = false;
                        }
                    }
                }
                Kind::FunctionDef { name: defined, .. }
                | Kind::AsyncFunctionDef { name: defined, .. }
                | Kind::ClassDef { name: defined, .. } => {
                    if defined == name {
                        protocol = false;
                    }
                }
                _ => {
                    if stored_names(ast, stmt).contains(name) {
                        protocol = false;
                    }
                }
            }
        }
        protocol
    }

    fn check_op(&mut self, node: NodeId, kind: &str, allowed: &[&str]) {
        if !allowed.contains(&kind) {
            let symbol = OP_SYMBOLS.iter().find(|(name, _)| *name == kind).map_or(kind, |(_, s)| s);
            self.report(
                node,
                "edge-syntax",
                &EDGE_SYNTAX,
                vec![format!("The `{symbol}` operator")],
                "write it with Pine operators only",
                None,
            );
        }
    }

    /// Report every disallowed escape a string literal is written with, at the
    /// escape itself: the parsed value no longer shows how a character was
    /// written, so the source text is read.
    fn check_string(&mut self, node: NodeId) -> Result<()> {
        if !is_str_constant(self.ast, node) {
            return Ok(());
        }
        let loc = self.ast[node].loc;
        let (Some(lineno), Some(col)) = (loc.lineno, loc.col_offset) else {
            return Err(Unsupported("a string constant without a position".into()));
        };
        let span = Span {
            lineno,
            end_lineno: loc.end_lineno.filter(|&line| line != 0).unwrap_or(lineno),
            col,
            end_col: loc.end_col_offset.unwrap_or(0),
        };
        for (line, start, end, text) in string_escapes(&self.source_lines, span) {
            let label = if text.starts_with("\\N") {
                format!("The named Unicode escape `{text}`")
            } else {
                format!("The escape `{text}`")
            };
            self.report(
                node,
                "edge-syntax",
                &EDGE_SYNTAX,
                vec![label],
                "write the character itself",
                Some((line, start, line, end)),
            );
        }
        Ok(())
    }

    /// Record that a node breaks the profile.
    ///
    /// :param node: The offending node; the walk does not descend into it.
    /// :param reason: The machine-readable cause, the diagnostic's origin.
    /// :param code: The registry code of the rule.
    /// :param args: The code's parameters, as the message shows them.
    /// :param fix: The concrete remedy.
    /// :param at: The 1-based line and byte column of the finding's start and end,
    ///     when it is a part of the node's text rather than all of it.
    fn report(
        &mut self,
        node: NodeId,
        reason: &str,
        code: &Code,
        args: Vec<String>,
        fix: &str,
        at: Option<(i64, i64, i64, i64)>,
    ) {
        self.reported.insert(node);
        let loc = self.ast[node].loc;
        let (line, col, end_line, end_col) = at.unwrap_or_else(|| {
            // A rejected EXPRESSION covers everything written inside it: the typed
            // half has nothing to add about its parts
            let spans = self.ast.kind(node).class().category == Category::Expr;
            (
                loc.lineno.unwrap_or(0),
                loc.col_offset.unwrap_or(0),
                if spans { loc.end_lineno.unwrap_or(0) } else { 0 },
                if spans { loc.end_col_offset.unwrap_or(0) } else { 0 },
            )
        });
        let rendered: Vec<&str> = args.iter().map(String::as_str).collect();
        self.diags.push(Diag {
            message: code.render(&rendered),
            line,
            col,
            origin: Some(Unknown {
                reason: reason.to_string(),
                line,
                col,
                detail: self.ast.name(node).to_string(),
            }),
            fix: fix.to_string(),
            end_line,
            end_col,
            code: code.code.to_string(),
            args,
        });
    }
}

/// The values a function body returns, in source order: the value of every
/// `return` of the function itself; the ones of a definition nested in it are not
/// its own.
fn own_returns(ast: &Ast, body: &[NodeId]) -> Vec<NodeId> {
    let mut out = Vec::new();
    // An `elif` chain nests as deep as it is long: the walk keeps its own stack
    let mut pending: Vec<NodeId> = body.iter().rev().copied().collect();
    while let Some(stmt) = pending.pop() {
        match ast.kind(stmt) {
            Kind::Return { value } => out.extend(value.iter().copied()),
            Kind::FunctionDef { .. } | Kind::AsyncFunctionDef { .. } | Kind::ClassDef { .. } => {}
            kind => {
                let class = kind.class();
                let mut inner: Vec<NodeId> = Vec::new();
                for wanted in ["body", "orelse"] {
                    for (index, field) in class.fields.iter().enumerate() {
                        if field.name == wanted
                            && let pyne_ast::FieldRef::Nodes(nodes) = kind.field(index)
                        {
                            inner.extend(nodes);
                        }
                    }
                }
                pending.extend(inner.into_iter().rev());
            }
        }
    }
    out
}

fn is_nested_scope(kind: &Kind) -> bool {
    matches!(
        kind,
        Kind::FunctionDef { .. }
            | Kind::AsyncFunctionDef { .. }
            | Kind::ClassDef { .. }
            | Kind::Lambda { .. }
    )
}

/// The names a statement binds to VALUES in its own scope. A nested definition
/// binds a function or a class, and its body binds elsewhere: the walk stops there.
fn stored_names(ast: &Ast, stmt: NodeId) -> HashSet<String> {
    let mut out = HashSet::new();
    if is_nested_scope(ast.kind(stmt)) {
        return out;
    }
    // A comprehension binds inside itself
    let stop = |kind: &Kind| {
        is_nested_scope(kind)
            || matches!(
                kind,
                Kind::ListComp { .. }
                    | Kind::SetComp { .. }
                    | Kind::DictComp { .. }
                    | Kind::GeneratorExp { .. }
            )
    };
    for node in descendants(ast, stmt, &stop) {
        if let Kind::Name { id, ctx: ExprContext::Store } = ast.kind(node) {
            out.insert(id.clone());
        }
    }
    out
}

/// The end of a node's source.
fn end(ast: &Ast, node: NodeId) -> (i64, i64) {
    let loc = ast[node].loc;
    let line = loc.end_lineno.filter(|&line| line != 0).or(loc.lineno).unwrap_or(0);
    (line, loc.end_col_offset.unwrap_or(0))
}

/// The names module- or class-body statements leave in that namespace, each with
/// the source position from which the first of them binds it.
///
/// A name is bound once its statement ran -- a loop target once the iterable is
/// evaluated, ahead of the loop body. A definition or an import binds its name, an
/// annotation without a value binds nothing, and a nested scope -- a definition's
/// body, a lambda, a comprehension -- binds inside itself.
fn binding_points(ast: &Ast, body: &[NodeId]) -> HashMap<String, (i64, i64)> {
    let mut points: HashMap<String, (i64, i64)> = HashMap::new();
    let mut pending: Vec<(NodeId, (i64, i64))> =
        body.iter().map(|&stmt| (stmt, end(ast, stmt))).collect();
    while let Some((node, mut at)) = pending.pop() {
        let kind = ast.kind(node);
        if kind.class().category == Category::Stmt {
            at = end(ast, node);
        }
        let names: Vec<String> = match kind {
            Kind::FunctionDef { name, .. }
            | Kind::AsyncFunctionDef { name, .. }
            | Kind::ClassDef { name, .. } => vec![name.clone()],
            Kind::Lambda { .. }
            | Kind::ListComp { .. }
            | Kind::SetComp { .. }
            | Kind::DictComp { .. }
            | Kind::GeneratorExp { .. }
            | Kind::AnnAssign { value: None, .. } => continue,
            Kind::Name { id, ctx: ExprContext::Store } => vec![id.clone()],
            Kind::Import { names, .. } | Kind::ImportFrom { names, .. } => names
                .iter()
                .filter_map(|&alias| match ast.kind(alias) {
                    Kind::Alias { name, asname } => {
                        Some(asname.as_deref().unwrap_or(first_part(name)).to_string())
                    }
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        for name in names {
            let entry = points.entry(name).or_insert(at);
            if at < *entry {
                *entry = at;
            }
        }
        if matches!(
            kind,
            Kind::FunctionDef { .. } | Kind::AsyncFunctionDef { .. } | Kind::ClassDef { .. }
        ) {
            continue;
        }
        let target_at = match kind {
            Kind::For { target, iter, .. } | Kind::AsyncFor { target, iter, .. } => {
                Some((*target, end(ast, *iter)))
            }
            _ => None,
        };
        for child in children(ast, node) {
            let child_at = match target_at {
                Some((target, iter_end)) if target == child => iter_end,
                _ => at,
            };
            pending.push((child, child_at));
        }
    }
    points
}

/// The positions of a constant's source: 1-based lines, UTF-8 byte columns.
#[derive(Clone, Copy)]
struct Span {
    lineno: i64,
    end_lineno: i64,
    col: i64,
    end_col: i64,
}

/// `bytes.splitlines()`: split at `\n`, `\r\n` and `\r`, no empty last line.
fn split_lines(text: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let (mut start, mut at) = (0, 0);
    while at < text.len() {
        match text[at] {
            b'\n' => {
                out.push(&text[start..at]);
                at += 1;
                start = at;
            }
            b'\r' => {
                out.push(&text[start..at]);
                at += if text.get(at + 1) == Some(&b'\n') { 2 } else { 1 };
                start = at;
            }
            _ => at += 1,
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// `text[start:end]` as Python slices: clamped to the text.
fn slice(text: &[u8], start: i64, end: i64) -> &[u8] {
    let length = text.len() as i64;
    let start = start.clamp(0, length);
    let end = end.clamp(start, length);
    &text[start as usize..end as usize]
}

/// The escapes a string constant's source writes with one of the profile's
/// disallowed letters.
///
/// The source text the node spans is lexed again: one or more literals (implicit
/// concatenation), with whitespace, line continuations and comments between them.
/// A raw literal has no escapes, and an escaped backslash is skipped whole.
///
/// :return: `(line, start, end, text)` per escape: the 1-based line, the UTF-8
///     byte columns and the escape as written.
fn string_escapes(lines: &[&[u8]], span: Span) -> Vec<(i64, i64, i64, String)> {
    let count = lines.len() as i64;
    let first = span.lineno - 1;
    let last = span.end_lineno - 1;
    let joined = lines
        [first.clamp(0, count) as usize..(last + 1).clamp(first.clamp(0, count), count) as usize]
        .join(&b'\n');
    let text = joined.as_slice();
    let length = text.len() as i64;
    let stop = if last < count {
        length - lines[last as usize].len() as i64 + span.end_col
    } else {
        length
    };
    let wanted: Vec<&[u8]> = rules::STRING_ESCAPES.iter().map(|letter| letter.as_bytes()).collect();
    let mut found = Vec::new();
    let mut i = span.col;
    while i < stop {
        let char = slice(text, i, i + 1);
        if char == b"#" {
            i = find(text, b"\n", i).unwrap_or(stop);
            continue;
        }
        if !is_alpha(char) && char != b"\"" && char != b"'" {
            // Whitespace, a newline or a line continuation between two literals
            i += 1;
            continue;
        }
        let mut quote = i;
        while is_alpha(slice(text, quote, quote + 1)) {
            quote += 1;
        }
        let raw = slice(text, i, quote).iter().any(|byte| byte.eq_ignore_ascii_case(&b'r'));
        let opening = slice(text, quote, quote + 1);
        let triple = matches!(slice(text, quote, quote + 3), b"\"\"\"" | b"'''");
        let delimiter: Vec<u8> = opening.repeat(if triple { 3 } else { 1 });
        if delimiter.is_empty() {
            break;
        }
        let width = delimiter.len() as i64;
        i = quote + width;
        while i < stop && !starts_with(text, &delimiter, i) {
            if slice(text, i, i + 1) != b"\\" {
                i += 1;
                continue;
            }
            let letter = slice(text, i + 1, i + 2);
            if !raw && wanted.contains(&letter) {
                let mut end = i + 2;
                if letter == b"N" && slice(text, end, end + 1) == b"{" {
                    end = find(text, b"}", end).map_or(end, |close| close + 1);
                }
                let line_start = rfind_newline(text, i) + 1;
                let newlines = slice(text, 0, i).iter().filter(|&&byte| byte == b'\n').count();
                found.push((
                    span.lineno + newlines as i64,
                    i - line_start,
                    end - line_start,
                    String::from_utf8_lossy(slice(text, i, end)).into_owned(),
                ));
            }
            i += 2;
        }
        i += width;
    }
    found
}

/// `bytes.isalpha()`: a non-empty run of ASCII letters.
fn is_alpha(bytes: &[u8]) -> bool {
    !bytes.is_empty() && bytes.iter().all(u8::is_ascii_alphabetic)
}

/// `text.find(needle, start)`, `None` for -1.
fn find(text: &[u8], needle: &[u8], start: i64) -> Option<i64> {
    let start = start.clamp(0, text.len() as i64) as usize;
    text[start..]
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|at| (start + at) as i64)
}

/// `text.rfind(b'\n', 0, end)`.
fn rfind_newline(text: &[u8], end: i64) -> i64 {
    slice(text, 0, end).iter().rposition(|&byte| byte == b'\n').map_or(-1, |at| at as i64)
}

/// `text.startswith(prefix, start)`.
fn starts_with(text: &[u8], prefix: &[u8], start: i64) -> bool {
    start >= 0 && start as usize <= text.len() && text[start as usize..].starts_with(prefix)
}

/// Every name a function binds, with the body statement that first binds it. A
/// parameter is bound before the body (-1); a stored name from its statement on.
fn scope_bound(ast: &Ast, function: NodeId) -> HashMap<String, i64> {
    let mut out = HashMap::new();
    let Kind::FunctionDef { args, body, .. } = ast.kind(function) else { return out };
    if let Kind::Arguments { posonlyargs, args, vararg, kwonlyargs, kwarg, .. } = ast.kind(*args) {
        for &arg in posonlyargs.iter().chain(args).chain(kwonlyargs).chain(vararg).chain(kwarg) {
            if let Kind::Arg { arg, .. } = ast.kind(arg) {
                out.insert(arg.clone(), -1);
            }
        }
    }
    for (index, &stmt) in body.iter().enumerate() {
        for name in stored_names(ast, stmt) {
            out.entry(name).or_insert(index as i64);
        }
    }
    out
}

fn has_special_parameters(ast: &Ast, args: NodeId) -> bool {
    matches!(ast.kind(args), Kind::Arguments { posonlyargs, kwonlyargs, vararg, kwarg, .. }
        if !posonlyargs.is_empty() || !kwonlyargs.is_empty() || vararg.is_some() || kwarg.is_some())
}

/// The slice of a prefix unpack `a, b = f(...)[:2]`, `None` for any other statement.
///
/// The value is a call sliced by a constant, non-negative upper bound with no lower
/// bound and no step, and the single tuple target has exactly as many elements as
/// that bound, none of them starred.
fn prefix_unpack_slice(ast: &Ast, stmt: NodeId) -> Option<NodeId> {
    let Kind::Assign { targets, value, .. } = ast.kind(stmt) else { return None };
    let [target] = targets[..] else { return None };
    let Kind::Tuple { elts, .. } = ast.kind(target) else { return None };
    let Kind::Subscript { value: called, slice, .. } = ast.kind(*value) else { return None };
    if !matches!(ast.kind(*called), Kind::Call { .. }) {
        return None;
    }
    let Kind::Slice { lower: None, upper: Some(upper), step: None } = ast.kind(*slice) else {
        return None;
    };
    let Kind::Constant { value: Constant::Int(Int::Small(bound)), .. } = ast.kind(*upper) else {
        return None;
    };
    if *bound != elts.len() as i64
        || elts.iter().any(|&elt| matches!(ast.kind(elt), Kind::Starred { .. }))
    {
        return None;
    }
    Some(*slice)
}

fn is_str_constant(ast: &Ast, node: NodeId) -> bool {
    matches!(ast.kind(node), Kind::Constant { value: Constant::Str(_), .. })
}

fn is_docstring(ast: &Ast, stmt: NodeId) -> bool {
    matches!(ast.kind(stmt), Kind::Expr { value } if is_str_constant(ast, *value))
}

fn is_ellipsis(ast: &Ast, stmt: NodeId) -> bool {
    matches!(ast.kind(stmt), Kind::Expr { value }
        if matches!(ast.kind(*value), Kind::Constant { value: Constant::Ellipsis, .. }))
}

/// A class body without its leading docstring.
fn without_docstring<'b>(ast: &Ast, body: &'b [NodeId]) -> &'b [NodeId] {
    match body.first() {
        Some(&first) if is_docstring(ast, first) => &body[1..],
        _ => body,
    }
}

fn is_lib_module(module: &str) -> bool {
    module == "pynecore.lib" || module.starts_with("pynecore.lib.")
}

fn has_allowed_prefix(module: &str) -> bool {
    rules::IMPORT_PREFIXES.iter().any(|prefix| {
        module == *prefix || module.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('.'))
    })
}

/// `name.split('.')[0]`.
fn first_part(name: &str) -> &str {
    name.split('.').next().unwrap_or(name)
}

/// `name.rpartition('.')[2]`.
fn last_part(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

/// An alias's imported name and the name it binds (`alias.asname or alias.name`).
fn alias_names(ast: &Ast, alias: NodeId) -> (&str, &str) {
    match ast.kind(alias) {
        Kind::Alias { name, asname } => (name, asname.as_deref().unwrap_or(name)),
        _ => ("", ""),
    }
}

/// `a.b.c` as `["a", "b", "c"]`, `None` when the chain does not start at a name.
fn attribute_chain(ast: &Ast, node: NodeId) -> Option<Vec<&str>> {
    let mut parts = Vec::new();
    let mut current = node;
    while let Kind::Attribute { value, attr, .. } = ast.kind(current) {
        parts.push(attr.as_str());
        current = *value;
    }
    let Kind::Name { id, .. } = ast.kind(current) else { return None };
    parts.push(id);
    parts.reverse();
    Some(parts)
}

/// Whether an identifier is a double-underscore name: `__`, at least one
/// character, `__`. Every identifier character counts, as in the Python gate.
fn is_dunder(name: &str) -> bool {
    name.chars().count() > 4 && name.starts_with("__") && name.ends_with("__")
}
