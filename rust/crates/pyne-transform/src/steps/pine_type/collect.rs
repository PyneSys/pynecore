//! What the walk records before it types anything: the lib aliases' classes, the
//! module's imports and classes, every definition with its annotated signature,
//! and, once every body is walked, the methods the classes publish.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::OnceLock;

use indexmap::IndexMap;
use pyne_ast::walk::{copy_location, walk, walk_statements};
use pyne_ast::{Constant, ExprContext, Kind, NodeId};

use super::facts::{self, arg_parts, args_of, every_param, is_method, is_overload, pos};
use super::{Engine, Import, R, Shadowed};
use crate::data;
use crate::pine_type_rules::{
    Enums, UNCHECKED, UNKNOWN, builtin_class_id, class_id, class_of, impl_sig, object_ty,
    overload_result,
};
use crate::pine_type_table::{ClassSig, Diag, ExportSig, FuncSig, Unknown, qualify};

/// The classes the lib publishes, with the fields they declare (`lib_classes`).
pub(super) fn lib_classes() -> &'static IndexMap<String, ClassSig> {
    static CLASSES: OnceLock<IndexMap<String, ClassSig>> = OnceLock::new();
    CLASSES.get_or_init(|| {
        let mut names: Vec<&String> = data::classes().keys().collect();
        names.sort();
        names
            .into_iter()
            .map(|name| {
                let cid = builtin_class_id(name);
                let fields = data::classes()[name].iter().cloned().collect();
                let sig = ClassSig {
                    name: name.clone(),
                    id: cid.clone(),
                    fields,
                    required: 0,
                    methods: IndexMap::new(),
                    members: IndexMap::new(),
                    is_enum: false,
                };
                (cid, sig)
            })
            .collect()
    })
}

impl Engine<'_, '_> {
    /// Whether an imported module is one no Pine interface can come from
    /// (`_publishes_nothing`).
    pub(super) fn publishes_nothing(&self, module: &str) -> R<bool> {
        if module == "pynecore" || module.starts_with("pynecore.") {
            return Ok(true);
        }
        Ok(data::is_stdlib(module))
    }

    /// Record what the module's own imports bind (`_collect_imports`).
    pub(super) fn collect_imports(&mut self, body: &[NodeId]) -> R<()> {
        let statements = facts::module_statements(self.ast, body);
        for &stmt in &statements {
            match self.kind(stmt).clone() {
                Kind::Import { names, .. } => {
                    for alias in names {
                        let Kind::Alias { name, asname } = self.kind(alias).clone() else {
                            continue;
                        };
                        let head = name.split('.').next().unwrap_or("").to_string();
                        match &asname {
                            Some(asname) => self.add_import(
                                asname,
                                Import { module: name.clone(), attrs: vec![] },
                                alias,
                            )?,
                            None => {
                                let binding = Import { module: head.clone(), attrs: vec![] };
                                self.add_import(&head, binding, alias)?;
                            }
                        }
                        let bound = asname.unwrap_or(head);
                        self.check_found(&name, &bound, alias, false, alias, &[])?;
                    }
                }
                Kind::ImportFrom { module: Some(module), names, level, .. }
                    if !module.is_empty() && level.unwrap_or(0) == 0 =>
                {
                    let members: Vec<String> = names
                        .iter()
                        .filter_map(|&alias| match self.kind(alias) {
                            Kind::Alias { name, .. } => Some(name.clone()),
                            _ => None,
                        })
                        .collect();
                    for alias in names {
                        let Kind::Alias { name, asname } = self.kind(alias).clone() else {
                            continue;
                        };
                        let bound = asname.clone().unwrap_or_else(|| name.clone());
                        let binding = Import { module: module.clone(), attrs: vec![name.clone()] };
                        self.add_import(&bound, binding, alias)?;
                        if module == "pynecore.types" || module.starts_with("pynecore.types.") {
                            self.type_imports.insert(name.clone(), bound.clone());
                        }
                        self.check_found(&module, &bound, stmt, true, alias, &members)?;
                    }
                }
                _ => {}
            }
        }
        for stmt in statements {
            self.add_shadowed(stmt);
        }
        Ok(())
    }

    /// Mark a name an import binds unchecked when its module cannot be found
    /// (`_check_found`), reporting the module once, at the first import that names it.
    ///
    /// `spelled` is where the module name is written: the `import` alias, or the
    /// `from` statement (`after_from`) whose module name follows the keyword.
    fn check_found(
        &mut self,
        dotted: &str,
        bound: &str,
        spelled: NodeId,
        after_from: bool,
        alias: NodeId,
        members: &[String],
    ) -> R<()> {
        if self.publishes_nothing(dotted)? {
            return Ok(());
        }
        let found = match self.module_found.get(dotted) {
            Some(&found) => found,
            None => {
                let found = self.host.module_found(dotted)?;
                self.module_found.insert(dotted.to_string(), found);
                found
            }
        };
        let mut found = found;
        for member in members {
            if found {
                break;
            }
            found = member != "*" && self.module_source(&format!("{dotted}.{member}"))?.is_some();
        }
        if found {
            return self.check_usable(dotted, bound, spelled, after_from, alias, members);
        }
        let star = matches!(self.kind(alias), Kind::Alias { name, .. } if name == "*");
        if !star && !self.lib_aliases.contains(bound) {
            self.unchecked.insert(bound.to_string(), dotted.to_string());
        }
        let code = &pynecore_codes::TYPE_IMPORT_NOT_FOUND;
        if self
            .diags
            .iter()
            .any(|diag| diag.code == code.code && diag.args.len() == 1 && diag.args[0] == dotted)
        {
            return Ok(());
        }
        let (line, col) = pos(self.ast, spelled);
        let keyword: &[u8] = if after_from { b"from" } else { b"" };
        let (line, col, end_line, end_col) =
            facts::dotted_span(&self.source, line, col, dotted, keyword)
                .unwrap_or((line, col, 0, 0));
        self.diags.push(Diag {
            message: code.render(&[dotted]),
            line,
            col,
            origin: Some(Unknown {
                reason: "missing-library".into(),
                line,
                col,
                detail: dotted.to_string(),
            }),
            fix: "put the library where the import looks for it, or correct the module path".into(),
            end_line,
            end_col,
            code: code.code.to_string(),
            args: vec![dotted.to_string()],
        });
        self.unchecked_reports.push(self.diags[self.diags.len() - 1].clone());
        Ok(())
    }

    /// Mark a name an import binds unchecked when the module it reaches cannot be used
    /// (`_check_usable`): the module is found, but the lookup at the import gets no
    /// interface, for a reason of the module's own ([`crate::Host::rejection`]) or
    /// because it closes an import cycle. One that raises an error is reported at the
    /// first import that names it whatever the module uses; one that is no Pyne code
    /// or cannot be read, and one that closes a cycle, only where the module reads a
    /// name the import binds. The lookup makes no dependency and installs nothing.
    fn check_usable(
        &mut self,
        dotted: &str,
        bound: &str,
        spelled: NodeId,
        after_from: bool,
        alias: NodeId,
        members: &[String],
    ) -> R<()> {
        let alias_name = match self.kind(alias) {
            Kind::Alias { name, .. } => name.clone(),
            _ => String::new(),
        };
        let mut target = dotted.to_string();
        let mut path = None;
        if !members.is_empty() && alias_name != "*" {
            let member = format!("{dotted}.{alias_name}");
            path = self.module_source(&member)?;
            if path.is_some() {
                target = member;
            }
        }
        if path.is_none() {
            path = self.module_source(dotted)?;
        }
        let Some(path) = path else { return Ok(()) };
        if !self.probes.contains_key(&path) {
            let found = self.host.interface(&path)?.map(Rc::new);
            self.probes.insert(path.clone(), found);
        }
        if self.probes[&path].is_some() {
            return Ok(());
        }
        let cycle = self.host.closes_cycle(&path)?;
        let rejection = if cycle { None } else { self.host.rejection(&path)? };
        if !cycle && rejection.is_none() {
            return Ok(());
        }
        self.refused.insert(path.clone());
        let named = alias_name != "*" && !self.lib_aliases.contains(bound);
        if rejection.as_ref().is_none_or(|rejection| !rejection.raises) {
            if self.loaded_names.is_none() {
                let mut names = HashSet::new();
                if let Some(tree) = self.module_tree {
                    for node in walk(self.ast, tree) {
                        if let Kind::Name { id, ctx: ExprContext::Load } = self.kind(node) {
                            names.insert(id.clone());
                        }
                    }
                }
                self.loaded_names = Some(names);
            }
            if !named || !self.loaded_names.as_ref().is_some_and(|names| names.contains(bound)) {
                return Ok(());
            }
        }
        if named {
            self.unchecked.insert(bound.to_string(), target.clone());
        }
        let code = match &rejection {
            None => &pynecore_codes::TYPE_IMPORT_CYCLE,
            Some(_) => &pynecore_codes::TYPE_IMPORT_REJECTED,
        };
        if self
            .unchecked_reports
            .iter()
            .any(|diag| diag.code == code.code && diag.args.first() == Some(&target))
        {
            return Ok(());
        }
        let (line, col) = pos(self.ast, spelled);
        let keyword: &[u8] = if after_from { b"from" } else { b"" };
        let (line, col, end_line, end_col) =
            facts::dotted_span(&self.source, line, col, dotted, keyword)
                .unwrap_or((line, col, 0, 0));
        let diag = match rejection {
            None => Diag {
                message: code.render(&[&target]),
                line,
                col,
                origin: Some(Unknown {
                    reason: "import-cycle".into(),
                    line,
                    col,
                    detail: target.clone(),
                }),
                fix: format!("break the import cycle between {} and {path}", self.module_path),
                end_line,
                end_col,
                code: code.code.to_string(),
                args: vec![target],
            },
            Some(rejection) => Diag {
                message: code.render(&[&target, &rejection.reason]),
                line,
                col,
                origin: Some(Unknown {
                    reason: "rejected-library".into(),
                    line,
                    col,
                    detail: target.clone(),
                }),
                fix: if rejection.raises {
                    format!("fix '{target}' first")
                } else {
                    "make the module Pyne code to have what it gives checked".into()
                },
                end_line,
                end_col,
                code: code.code.to_string(),
                args: vec![target, rejection.reason],
            },
        };
        self.diags.push(diag.clone());
        self.unchecked_reports.push(diag);
        Ok(())
    }

    /// Record one import binding, unless the module behind it is not ours (`_add_import`).
    fn add_import(&mut self, name: &str, binding: Import, node: NodeId) -> R<()> {
        if self.publishes_nothing(&binding.module)? {
            return Ok(());
        }
        if self.imports.contains_key(name) {
            self.multi_imports.insert(name.to_string());
        }
        self.imports.insert(name.to_string(), binding);
        let at = pos(self.ast, node);
        self.import_positions.entry(name.to_string()).or_default().insert(at);
        Ok(())
    }

    /// Record a `N = shadowed_namespace(<import>, lib.<ns>)` binding (`_add_shadowed`).
    fn add_shadowed(&mut self, stmt: NodeId) {
        let (targets, value) = match self.kind(stmt) {
            Kind::Assign { targets, value, .. } => (targets.clone(), Some(*value)),
            Kind::AnnAssign { target, value, .. } => (vec![*target], *value),
            _ => return,
        };
        let Some(value) = value else { return };
        let Kind::Call { func, args, .. } = self.kind(value).clone() else { return };
        if args.len() != 2 {
            return;
        }
        let Some(called) = self.dotted(func) else { return };
        if called.rsplit('.').next() != Some("shadowed_namespace") {
            return;
        }
        let Kind::Name { id: library, .. } = self.kind(args[0]).clone() else { return };
        let source = self.imports.get(&library).cloned();
        let namespace = self.lib_name(args[1]);
        let (Some(source), Some(namespace)) = (source, namespace) else { return };
        for target in targets {
            let Kind::Name { id, .. } = self.kind(target).clone() else { continue };
            if self.imports.contains_key(&id) || self.shadowed.contains_key(&id) {
                self.multi_imports.insert(id.clone());
            }
            self.shadowed.insert(
                id.clone(),
                Shadowed { source: source.clone(), namespace: namespace.clone() },
            );
            if let Some(dotted) = self.unchecked.get(&library).cloned() {
                // Which members the library takes over is not known, so none of
                // them is the builtin's for sure
                self.unchecked.insert(id.clone(), dotted);
            }
            let at = pos(self.ast, target);
            self.import_positions.entry(id).or_default().insert(at);
        }
    }

    /// Every class an annotation of this module may name, with what it holds
    /// (`_collect_classes`).
    pub(super) fn collect_classes(
        &mut self,
        tree: NodeId,
        annotations: &IndexMap<String, NodeId>,
    ) -> R<()> {
        let own = self.own_class_nodes(tree);
        let module_key = self.module_path.clone();
        let names: IndexMap<String, String> =
            own.keys().map(|name| (name.clone(), class_id(&module_key, name))).collect();
        let mut imported: IndexMap<String, ClassSig> = IndexMap::new();
        let mut unchecked: IndexMap<String, String> = IndexMap::new();
        for (spelled, &node) in annotations {
            let parts: Vec<&str> = spelled.split('.').collect();
            if names.contains_key(spelled) || imported.contains_key(spelled) {
                continue;
            }
            if self.multi_imports.contains(parts[0]) {
                continue;
            }
            let Some(binding) = self.imports.get(parts[0]).cloned() else { continue };
            if self.unchecked.contains_key(parts[0]) {
                // A class of a library that cannot be found: what the annotation
                // declares is UNCHECKED (`object_ty`)
                unchecked.insert(spelled.clone(), UNCHECKED.to_string());
                continue;
            }
            let (hops, wanted) = if parts.len() == 1 {
                let Some((last, init)) = binding.attrs.split_last() else { continue };
                (init.to_vec(), last.clone())
            } else {
                let mut hops = binding.attrs.clone();
                hops.extend(parts[1..parts.len() - 1].iter().map(|part| part.to_string()));
                (hops, parts[parts.len() - 1].to_string())
            };
            let interface = self.interface_of(&binding.module, &hops, node)?;
            if let Some(found) = interface.and_then(|found| found.classes.get(&wanted).cloned()) {
                imported.insert(spelled.clone(), found);
            }
        }
        let mut classes: IndexMap<String, String> =
            imported.iter().map(|(name, sig)| (name.clone(), sig.id.clone())).collect();
        let has_unchecked = !unchecked.is_empty();
        classes.extend(unchecked);
        for (name, cid) in &names {
            classes.insert(name.clone(), cid.clone());
        }
        self.classes_lookup = classes.iter().map(|(a, b)| (a.clone(), b.clone())).collect();
        // The table's classes, which the later passes and a dependent read
        // annotations with: no other pass knows UNCHECKED
        self.checked_classes = has_unchecked.then(|| {
            self.classes_lookup
                .iter()
                .filter(|(_, cid)| *cid != UNCHECKED)
                .map(|(a, b)| (a.clone(), b.clone()))
                .collect()
        });
        self.class_spellings = HashMap::new();
        for (spelled, cid) in &classes {
            if cid != UNCHECKED {
                self.class_spellings.insert(cid.clone(), spelled.clone());
            }
        }
        self.classes = classes;
        let enum_bases = self.imported_as(tree, "enum", "StrEnum");
        let mut enums: Enums =
            imported.values().filter(|sig| sig.is_enum).map(|sig| sig.id.clone()).collect();
        for (name, &node) in &own {
            if self.is_enum_class(node, &enum_bases) {
                enums.insert(names[name].clone());
            }
        }
        self.enums = enums;
        for sig in imported.into_values() {
            self.class_sigs.entry(sig.id.clone()).or_insert_with(|| Rc::new(sig));
        }
        self.declare_classes(tree, &own, &names)
    }

    /// Type the fields of this module's own classes, and collect its methods
    /// (`_declare_classes`).
    fn declare_classes(
        &mut self,
        tree: NodeId,
        own: &IndexMap<String, NodeId>,
        names: &IndexMap<String, String>,
    ) -> R<()> {
        let methods = self.declared_methods(tree)?;
        for (name, &node) in own {
            let cid = names[name].clone();
            let mut fields: IndexMap<String, String> = IndexMap::new();
            let mut required = 0;
            let is_enum = self.enums.contains(&cid);
            for &stmt in facts::def_body(self.ast, node) {
                if let Kind::AnnAssign { target, annotation, value, .. } = self.kind(stmt)
                    && let Kind::Name { id, .. } = self.kind(*target)
                {
                    let ty = self.annotation_type(Some(*annotation))?;
                    fields.insert(id.clone(), ty);
                    if value.is_none() {
                        required += 1;
                    }
                } else if is_enum
                    && let Kind::Assign { targets, .. } = self.kind(stmt)
                    && targets.len() == 1
                    && let Kind::Name { id, .. } = self.kind(targets[0])
                {
                    // `fast = 'Fast'`: a member, which is a value of the enum
                    fields.insert(id.clone(), object_ty(&cid));
                }
            }
            let sig = ClassSig {
                name: name.clone(),
                id: cid.clone(),
                fields,
                required,
                methods: IndexMap::new(),
                members: IndexMap::new(),
                is_enum,
            };
            self.class_sigs_table.insert(cid, sig);
        }
        self.class_methods = methods;
        for (cid, sig) in &self.class_sigs_table {
            self.class_sigs.insert(cid.clone(), Rc::new(sig.clone()));
        }
        Ok(())
    }

    /// The names a module's statements bind to one name of a module outside
    /// PyneCore (`_imported_as`).
    /// Whether a class statement declares a Pine enum: its one base is a name the
    /// module binds to `enum.StrEnum` (`_is_enum_class`).
    fn is_enum_class(&self, node: NodeId, enum_bases: &BTreeSet<String>) -> bool {
        match self.kind(node) {
            Kind::ClassDef { bases, .. } if bases.len() == 1 => {
                matches!(self.kind(bases[0]), Kind::Name { id, .. } if enum_bases.contains(id))
            }
            _ => false,
        }
    }

    fn imported_as(&self, tree: NodeId, wanted_module: &str, wanted: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for node in walk_statements(self.ast, tree) {
            let Kind::ImportFrom { module: Some(module), names, level, .. } = self.kind(node)
            else {
                continue;
            };
            if module != wanted_module || level.unwrap_or(0) != 0 {
                continue;
            }
            for &alias in names {
                if let Kind::Alias { name, asname } = self.kind(alias)
                    && name == wanted
                {
                    out.insert(asname.clone().unwrap_or_else(|| name.clone()));
                }
            }
        }
        out
    }

    /// The Pine methods this module declares, by the class they attach to
    /// (`_declared_methods`).
    fn declared_methods(&self, tree: NodeId) -> R<IndexMap<String, IndexMap<String, NodeId>>> {
        let mut out: IndexMap<String, IndexMap<String, NodeId>> = IndexMap::new();
        for node in walk_statements(self.ast, tree) {
            let Kind::FunctionDef { name, .. } = self.kind(node) else { continue };
            if !is_method(self.ast, node) {
                continue;
            }
            let Some(args) = args_of(self.ast, node) else { continue };
            let positional = args.positional();
            let Some(&first) = positional.first() else { continue };
            let declared = self.annotation_type(arg_parts(self.ast, first).1)?;
            if let Some(cid) = class_of(&declared) {
                out.entry(cid.to_string()).or_default().insert(name.clone(), node);
            }
        }
        Ok(out)
    }

    /// The classes this module declares and still holds, by name (`_own_class_nodes`).
    fn own_class_nodes(&mut self, tree: NodeId) -> IndexMap<String, NodeId> {
        // A library export's signature shim is typing scaffolding, no class
        let protocols = self.imported_as(tree, "typing", "Protocol");
        let mut declared: IndexMap<String, Vec<NodeId>> = IndexMap::new();
        for node in walk_statements(self.ast, tree) {
            let Kind::ClassDef { name, bases, .. } = self.kind(node) else { continue };
            let shim = bases.iter().any(
                |&base| matches!(self.kind(base), Kind::Name { id, .. } if protocols.contains(id)),
            );
            if shim {
                // Nothing in a shim is a value of the program: a parameter that
                // is required after a defaulted one stands there as `= ...`
                self.uninstantiated.insert(node);
            } else {
                declared.entry(name.clone()).or_default().push(node);
            }
        }
        let mut out = IndexMap::new();
        for (name, nodes) in declared {
            let positions: Vec<_> = nodes.iter().map(|&node| pos(self.ast, node)).collect();
            let kept = self
                .module_rebinds
                .get(&name)
                .is_none_or(|binds| binds.iter().all(|(at, _)| positions.contains(at)));
            if kept {
                out.insert(name, *nodes.last().expect("a class"));
            }
        }
        out
    }

    /// Record every definition and its annotated signature (`_collect`).
    pub(super) fn collect(&mut self, body: &[NodeId], scope: &str) -> R<()> {
        for &stmt in body {
            match self.kind(stmt) {
                Kind::FunctionDef { name, .. } | Kind::AsyncFunctionDef { name, .. } => {
                    let key = qualify(scope, name);
                    self.collect_def(stmt, key)?;
                }
                Kind::ClassDef { .. } => self.collect_members(stmt, scope)?,
                _ => {
                    for nested in facts::statement_lists(self.ast, stmt) {
                        self.collect(&nested, scope)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Record one definition and its annotated signature under its key (`_collect_def`).
    fn collect_def(&mut self, stmt: NodeId, key: String) -> R<()> {
        let (name, returns) = match self.kind(stmt) {
            Kind::FunctionDef { name, returns, .. }
            | Kind::AsyncFunctionDef { name, returns, .. } => (name.clone(), *returns),
            _ => return Ok(()),
        };
        self.defs.entry(key.clone()).or_default().push(stmt);
        let args = args_of(self.ast, stmt).map(|args| args.positional()).unwrap_or_default();
        let mut params = Vec::with_capacity(args.len());
        for arg in args {
            params.push(self.annotation_type(arg_parts(self.ast, arg).1)?);
        }
        let mut declared = self.annotation_type(returns)?;
        let mut annotated = declared != UNKNOWN;
        if is_overload(self.ast, stmt) {
            self.overload_groups.insert(key.clone());
            let returns = self.group_returns.entry(key.clone()).or_default();
            if let Some(nid) = facts::nid(self.ast, stmt) {
                self.group_slot.insert(nid, returns.len());
            }
            returns.push(declared);
            declared = overload_result(returns).to_string();
            annotated = annotated && self.annotated_returns.get(&key).copied().unwrap_or(true);
        }
        let line = facts::line(self.ast, stmt);
        self.funcs.insert(key.clone(), FuncSig { name, params, ret: declared, line });
        self.annotated_returns.insert(key.clone(), annotated);
        let mut own: Vec<String> = every_param(self.ast, stmt)
            .into_iter()
            .map(|arg| facts::arg_name(self.ast, arg))
            .collect();
        if let Some(args) = args_of(self.ast, stmt) {
            for arg in [args.vararg, args.kwarg].into_iter().flatten() {
                own.push(facts::arg_name(self.ast, arg));
            }
        }
        let facts = self.scope_facts(stmt);
        let entry = self.rebound.entry(key.clone()).or_default();
        entry.extend(own);
        entry.extend(facts.bound.iter().cloned());
        let inner = facts::def_body(self.ast, stmt).to_vec();
        self.collect(&inner, &key)
    }

    /// Record the methods a class body declares (`_collect_members`): each keyed under
    /// its class (`Pair.m`), a plain one's unannotated receiver annotated with the
    /// class name as a string.
    fn collect_members(&mut self, stmt: NodeId, scope: &str) -> R<()> {
        let class_name = facts::def_name(self.ast, stmt).to_string();
        let cid = self.classes.get(&class_name).cloned();
        for member in facts::def_body(self.ast, stmt).to_vec() {
            let Kind::FunctionDef { name, .. } = self.kind(member) else { continue };
            let name = name.clone();
            let positional =
                args_of(self.ast, member).map(|args| args.positional()).unwrap_or_default();
            let plain = facts::decorators(self.ast, member).is_empty();
            if plain
                && let Some(&receiver) = positional.first()
                && arg_parts(self.ast, receiver).1.is_none()
            {
                let annotation = self
                    .ast
                    .add(Kind::Constant { value: Constant::Str(class_name.clone()), kind: None });
                copy_location(self.ast, annotation, receiver);
                if let Kind::Arg { annotation: slot, .. } = self.ast.kind_mut(receiver) {
                    *slot = Some(annotation);
                }
            }
            let key = qualify(scope, &format!("{class_name}.{name}"));
            self.collect_def(member, key.clone())?;
            if plain
                && let Some(cid) = &cid
                && !name.starts_with('_')
            {
                self.members.entry(cid.clone()).or_default().insert(name, (key, scope.to_string()));
            }
        }
        Ok(())
    }

    /// Give every class the signatures of the methods declared on it
    /// (`_publish_methods`).
    pub(super) fn publish_methods(&mut self) -> R<()> {
        let mut keys: HashMap<NodeId, String> = HashMap::new();
        for (key, defs) in &self.defs {
            for &node in defs {
                keys.insert(node, key.clone());
            }
        }
        for (cid, methods) in self.class_methods.clone() {
            for (name, node) in methods {
                let key = keys.get(&node).cloned().unwrap_or_default();
                let Some(published) = self.published_method(&name, node, &key)? else { continue };
                match self.class_sigs_table.get_mut(&cid) {
                    Some(sig) => {
                        sig.methods.insert(name, published);
                    }
                    None => {
                        self.extensions.entry(cid.clone()).or_default().insert(name, published);
                    }
                }
            }
        }
        for (cid, members) in self.members.clone() {
            if !self.class_sigs_table.contains_key(&cid) {
                continue;
            }
            for (name, (key, _)) in members {
                let Some(&node) = self.defs.get(&key).and_then(|defs| defs.last()) else {
                    continue;
                };
                if let Some(published) = self.published_method(&name, node, &key)?
                    && let Some(sig) = self.class_sigs_table.get_mut(&cid)
                {
                    sig.members.insert(name, published);
                }
            }
        }
        Ok(())
    }

    /// The signature a method is published with, receiver first (`_published_method`).
    fn published_method(&self, name: &str, node: NodeId, key: &str) -> R<Option<ExportSig>> {
        let Some(func) = self.funcs.get(key) else { return Ok(None) };
        let ret = func.ret.clone();
        let shape = impl_sig(
            self.ast,
            node,
            &ret,
            &|value| self.ty_of(value),
            self.checked_lookup(),
            &self.enums,
        )?;
        let positional = args_of(self.ast, node).map(|args| args.positional()).unwrap_or_default();
        let mut annotated = true;
        for arg in positional {
            let declared = crate::pine_type_rules::annotation_type(
                self.ast,
                arg_parts(self.ast, arg).1,
                self.checked_lookup(),
                &self.enums,
            )?;
            if declared == UNKNOWN {
                annotated = false;
                break;
            }
        }
        Ok(Some(ExportSig {
            name: name.to_string(),
            kind: "function".into(),
            params: shape.params,
            required: shape.required as i64,
            open_ended: shape.open_ended,
            ret: shape.ret,
            annotated,
            impls: Vec::new(),
            line: facts::line(self.ast, node),
            names: shape.names,
        }))
    }
}
