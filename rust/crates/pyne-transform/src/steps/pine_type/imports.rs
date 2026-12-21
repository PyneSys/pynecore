//! Calls into other modules, typed from the interfaces those modules publish, which
//! the host answers.

use std::rc::Rc;

use indexmap::IndexMap;
use pyne_ast::{Kind, NodeId};

use super::facts::{self, Pos, call_arity, fits, keyword_parts, no_fit_check};
use super::{Engine, Import, R, Shadowed};
use crate::data;
use crate::pine_type_rules::{UNCHECKED, UNKNOWN, render_ty};
use crate::pine_type_table::{CallSite, ExportSig, ModuleInterface};

/// `str(Path(path).parent)` for a POSIX path.
fn path_parent(path: &str) -> String {
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() {
        return if path.starts_with('/') { "/".to_string() } else { ".".to_string() };
    }
    match trimmed.rfind('/') {
        None => ".".to_string(),
        Some(0) => "/".to_string(),
        Some(index) => trimmed[..index].trim_end_matches('/').to_string(),
    }
}

/// `Path(path).name` for a POSIX path.
fn path_name(path: &str) -> &str {
    let trimmed = path.trim_end_matches('/');
    trimmed.rsplit('/').next().unwrap_or("")
}

impl Engine<'_, '_> {
    /// Type a call whose callee comes from another module (`_imported_call`).
    pub(super) fn imported_call(&mut self, node: NodeId, name: &str) -> R<Option<String>> {
        let (head, rest) = name.split_once('.').unwrap_or((name, ""));
        let parts: Vec<String> =
            rest.split('.').filter(|part| !part.is_empty()).map(str::to_string).collect();
        let shadow = self.shadowed.get(head).cloned();
        let binding = match &shadow {
            Some(shadow) => Some(shadow.source.clone()),
            None => self.imports.get(head).cloned(),
        };
        let Some(binding) = binding else { return Ok(None) };
        if self.nearer_binding(head) {
            return Ok(Some(UNKNOWN.to_string()));
        }
        if self.multi_imports.contains(head) {
            let origin = self.unknown("rebound-name", node, head);
            self.diag(
                &pynecore_codes::TYPE_IMPORTED_TWICE,
                &[head],
                node,
                Some(origin),
                &format!("import '{head}' once, under a name nothing else binds"),
            );
            return Ok(Some(UNKNOWN.to_string()));
        }
        if self.import_rebound(head) {
            let origin = self.unknown("rebound-name", node, head);
            self.diag(
                &pynecore_codes::TYPE_REBOUND_IMPORTED,
                &[head],
                node,
                Some(origin),
                &format!("call '{head}' under a name nothing assigns to"),
            );
            return Ok(Some(UNKNOWN.to_string()));
        }
        if self.unchecked.contains_key(head) {
            return Ok(Some(UNCHECKED.to_string()));
        }
        if let Some(shadow) = shadow {
            return self.shadowed_call(node, name, &shadow, &parts).map(Some);
        }
        let mut path = binding.attrs.clone();
        path.extend(parts);
        let Some((last, hops)) = path.split_last() else {
            return Ok(Some(UNKNOWN.to_string()));
        };
        let Some(interface) = self.interface_of(&binding.module, hops, node)? else {
            return Ok(Some(UNKNOWN.to_string()));
        };
        match interface.exports.get(last).cloned() {
            None => Ok(Some(UNKNOWN.to_string())),
            Some(sig) => self.export_call(node, name, &sig, &interface).map(Some),
        }
    }

    /// Type a call through an alias that merges a library over a builtin namespace
    /// (`_shadowed_call`).
    fn shadowed_call(
        &mut self,
        node: NodeId,
        name: &str,
        shadow: &Shadowed,
        parts: &[String],
    ) -> R<String> {
        if parts.len() != 1 {
            return Ok(UNKNOWN.to_string());
        }
        let member = &parts[0];
        let Some(interface) =
            self.interface_of(&shadow.source.module, &shadow.source.attrs, node)?
        else {
            return Ok(UNKNOWN.to_string());
        };
        let published = match &interface.all {
            Some(all) => all.contains(member),
            None => interface.exports.contains_key(member),
        };
        if !published {
            return self.lib_call(node, &format!("{}.{member}", shadow.namespace));
        }
        match interface.exports.get(member).cloned() {
            None => Ok(UNKNOWN.to_string()),
            Some(sig) => self.export_call(node, name, &sig, &interface),
        }
    }

    /// The lib name a read through an alias that merges a library over a
    /// builtin namespace reaches, when the builtin half answers it
    /// (`_shadowed_member`).
    pub(super) fn shadowed_member(&mut self, node: NodeId) -> R<Option<Rc<str>>> {
        if self.shadowed.is_empty() {
            return Ok(None);
        }
        let Kind::Attribute { value, attr, .. } = self.kind(node).clone() else {
            return Ok(None);
        };
        let Kind::Name { id: head, .. } = self.kind(value).clone() else { return Ok(None) };
        let Some(shadow) = self.shadowed.get(&head).cloned() else { return Ok(None) };
        if self.nearer_binding(&head)
            || self.multi_imports.contains(&head)
            || self.import_rebound(&head)
        {
            return Ok(None);
        }
        let Some(interface) =
            self.interface_of(&shadow.source.module, &shadow.source.attrs, node)?
        else {
            return Ok(None);
        };
        let published = match &interface.all {
            Some(all) => all.contains(&attr),
            None => interface.exports.contains_key(&attr),
        };
        if published {
            return Ok(None);
        }
        let name = format!("{}.{attr}", shadow.namespace);
        Ok(data::lib_entries().contains_key(name.as_str()).then(|| name.into()))
    }

    /// Type one call against the signature its module publishes (`_export_call`).
    fn export_call(
        &mut self,
        node: NodeId,
        name: &str,
        sig: &ExportSig,
        interface: &ModuleInterface,
    ) -> R<String> {
        let is_group = sig.kind == "group";
        let (line, col) = (self.line(node), self.col(node));
        let argc = call_arity(self.ast, node);
        if !self.export_call_fits(node, name, sig, None, false)? {
            self.calls.push(CallSite {
                callee: name.to_string(),
                line,
                col,
                argc,
                ty: UNKNOWN.to_string(),
                pin: None,
            });
            return Ok(UNKNOWN.to_string());
        }
        let pin = self.pin(node, is_group, is_group.then_some(sig.impls.as_slice()))?;
        let ty = if is_group {
            let (_, args, keywords) = facts::call_parts(self.ast, node).expect("a call");
            let (args, keywords) = (args.to_vec(), keywords.to_vec());
            self.group_result(&sig.impls, pin.as_deref(), &args, &keywords)?
                .unwrap_or_else(|| sig.ret.clone())
        } else if sig.annotated {
            sig.ret.clone()
        } else {
            let place = format!("{}:{}", interface.path, sig.line);
            let origin = self.unknown("unannotated-import", node, &sig.name);
            self.diag(
                &pynecore_codes::TYPE_UNANNOTATED_IMPORT,
                &[&sig.name, &place],
                node,
                Some(origin),
                &format!("annotate the parameters of '{}' in {place}", sig.name),
            );
            UNKNOWN.to_string()
        };
        self.calls.push(CallSite {
            callee: name.to_string(),
            line,
            col,
            argc,
            ty: ty.clone(),
            pin,
        });
        Ok(ty)
    }

    /// Whether a call matches the signature its module publishes (`_export_call_fits`).
    /// A group's dispatcher and a proxy found by name (`by_name`) bind a keyword
    /// to the parameter `runtime_keyword` names; a plain proxy called directly
    /// passes it on as written.
    pub(super) fn export_call_fits(
        &mut self,
        node: NodeId,
        name: &str,
        sig: &ExportSig,
        args: Option<&[NodeId]>,
        by_name: bool,
    ) -> R<bool> {
        let (_, own_args, keywords) = facts::call_parts(self.ast, node).expect("a call");
        let positional_args: Vec<NodeId> = args.unwrap_or(own_args).to_vec();
        let keywords = keywords.to_vec();
        if positional_args.iter().any(|&arg| facts::is_starred(self.ast, arg))
            || keywords.iter().any(|&keyword| keyword_parts(self.ast, keyword).0.is_none())
        {
            return Ok(true);
        }
        // (required, open-ended, parameter count, names) of every shape the export has
        let shapes: Vec<(i64, bool, usize, Vec<String>)> = if sig.kind == "group" {
            sig.impls
                .iter()
                .map(|imp| {
                    (imp.required as i64, imp.open_ended, imp.params.len(), imp.names.clone())
                })
                .collect()
        } else {
            vec![(sig.required, sig.open_ended, sig.params.len(), sig.names.clone())]
        };
        let argc = (positional_args.len() + keywords.len()) as i64;
        let takes = shapes.iter().any(|(required, open_ended, params, _)| {
            *required <= argc && (*open_ended || argc <= *params as i64)
        });
        if !takes {
            self.bad_call(
                node,
                name,
                &pynecore_codes::CALL_ARGUMENT_COUNT,
                &[name, &argc.to_string()],
            );
            return Ok(false);
        }
        let adapts = by_name || sig.kind == "group";
        let declares = |known: &str| {
            shapes.iter().any(|(_, _, _, names)| names.iter().any(|named| named == known))
        };
        // Each keyword with the parameter name it binds
        let named: Vec<(NodeId, String, String)> = keywords
            .iter()
            .filter_map(|&keyword| {
                let (arg, value) = keyword_parts(self.ast, keyword);
                let arg = arg?;
                let pname =
                    if adapts { facts::runtime_keyword(arg, declares) } else { arg.to_string() };
                Some((value, arg.to_string(), pname))
            })
            .collect();
        for (_, arg, pname) in &named {
            if !declares(pname) {
                self.bad_call(node, name, &pynecore_codes::CALL_UNKNOWN_PARAMETER, &[name, arg]);
                return Ok(false);
            }
        }
        if sig.kind == "group" {
            return Ok(true);
        }
        let mut given: Vec<(String, String, NodeId)> = Vec::new();
        for (index, &arg) in positional_args.iter().take(sig.params.len()).enumerate() {
            let pname = sig.names.get(index).cloned().unwrap_or_else(|| index.to_string());
            given.push((pname, sig.params[index].clone(), arg));
        }
        let positional: Vec<&String> = sig.names.iter().take(positional_args.len()).collect();
        for (value, _, pname) in named {
            if positional.contains(&&pname) {
                self.bad_call(node, name, &pynecore_codes::CALL_ARGUMENT_TWICE, &[&pname, name]);
                return Ok(false);
            }
            if let Some(at) = sig.names.iter().position(|known| *known == pname) {
                given.push((pname, sig.params[at].clone(), value));
            }
        }
        for (pname, declared, arg) in given {
            let passed = self.ty_of(arg);
            if declared == UNKNOWN || no_fit_check(&passed) || fits(&declared, &passed) {
                continue;
            }
            self.bad_call(
                node,
                name,
                &pynecore_codes::CALL_ARGUMENT_TYPE,
                &[name, &render_ty(&declared), &pname, &render_ty(&passed)],
            );
            return Ok(false);
        }
        Ok(true)
    }

    /// The interface of the module a dotted callee reaches (`_interface_of`).
    pub(super) fn interface_of(
        &mut self,
        module: &str,
        hops: &[String],
        node: NodeId,
    ) -> R<Option<Rc<ModuleInterface>>> {
        let mut dotted = module.to_string();
        for hop in hops {
            dotted.push('.');
            dotted.push_str(hop);
        }
        let Some(path) = self.module_source(&dotted)? else { return Ok(None) };
        self.interface_at(&path, &dotted, node)
    }

    /// The interface of one module source, and the dependency on it (`_interface_at`).
    pub(super) fn interface_at(
        &mut self,
        path: &str,
        dotted: &str,
        node: NodeId,
    ) -> R<Option<Rc<ModuleInterface>>> {
        if self.refused.contains(path) {
            // Reported at its import, where it is reported at all
            return Ok(None);
        }
        if !path.is_empty() && self.host.closes_cycle(path)? {
            self.node_diag(
                &pynecore_codes::TYPE_IMPORT_CYCLE,
                &[dotted],
                node,
                "import-cycle",
                dotted,
                &format!("break the import cycle between {} and {path}", self.module_path),
            );
            return Ok(None);
        }
        if !self.interfaces.contains_key(path) {
            let interface = self.host.interface(path)?.map(Rc::new);
            self.interfaces.insert(path.to_string(), interface.clone());
            if let Some(interface) = interface {
                if !interface.suppressed.is_empty() {
                    let origin = self.unknown("suppressed-import", node, dotted);
                    self.diag(
                        &pynecore_codes::TYPE_SUPPRESSED_IMPORT,
                        &[dotted, &interface.suppressed],
                        node,
                        Some(origin),
                        &format!("fix '{dotted}' first"),
                    );
                    if self.pins_suppressed.is_none() {
                        self.pins_suppressed = self.diags.last().cloned();
                    }
                }
                for sig in interface.classes.values() {
                    self.know_class(sig);
                }
                self.record_dep(&interface);
            }
        }
        Ok(self.interfaces[path].clone())
    }

    /// Record the dependency on one module and the dependencies it carries
    /// (`module_interface.add_dep`).
    fn record_dep(&mut self, interface: &ModuleInterface) {
        let record = interface.record.clone();
        self.deps.insert(record.path.clone(), record);
        for inherited in interface.deps.values() {
            if inherited.path == self.module_path {
                continue;
            }
            self.deps.entry(inherited.path.clone()).or_insert_with(|| inherited.clone());
        }
    }

    /// Record a dependency on every Pyne module this one imports (`_record_imports`).
    pub(super) fn record_imports(&mut self, body: &[NodeId]) -> R<()> {
        let mut paths: IndexMap<String, ()> = IndexMap::new();
        let anchor =
            if self.module_path.is_empty() { None } else { Some(path_parent(&self.module_path)) };
        for stmt in facts::module_statements(self.ast, body) {
            match self.kind(stmt).clone() {
                Kind::Import { names, .. } => {
                    for alias in names {
                        let Kind::Alias { name, asname } = self.kind(alias).clone() else {
                            continue;
                        };
                        if self.publishes_nothing(&name)? {
                            continue;
                        }
                        let parts: Vec<&str> = name.split('.').collect();
                        let first = if asname.is_some() { parts.len() } else { 1 };
                        for end in first..=parts.len() {
                            if let Some(source) = self.module_source(&parts[..end].join("."))? {
                                paths.insert(source, ());
                            }
                        }
                    }
                }
                Kind::ImportFrom { module, names, level, .. } => {
                    let level = level.unwrap_or(0);
                    let module = module.unwrap_or_default();
                    let mut package: Option<String> = None;
                    let source = if level != 0 {
                        let Some(anchor) = &anchor else { continue };
                        let mut directory = anchor.clone();
                        for _ in 0..level - 1 {
                            directory = path_parent(&directory);
                        }
                        let source = self.host.package_member(&directory, &module)?;
                        if module.is_empty() {
                            package = Some(directory);
                        }
                        source
                    } else if !module.is_empty() && !self.publishes_nothing(&module)? {
                        self.module_source(&module)?
                    } else {
                        continue;
                    };
                    if let Some(source) = source {
                        if path_name(&source) == "__init__.py" {
                            package = Some(path_parent(&source));
                        }
                        paths.insert(source, ());
                    }
                    let Some(package) = package else { continue };
                    for alias in names {
                        let Kind::Alias { name, .. } = self.kind(alias).clone() else { continue };
                        if name == "*" {
                            continue;
                        }
                        if let Some(member) = self.host.package_member(&package, &name)? {
                            paths.insert(member, ());
                        }
                    }
                }
                _ => {}
            }
        }
        for path in paths.into_keys() {
            if self.interfaces.contains_key(&path) {
                continue;
            }
            // The import's own lookup answered already (`check_usable`)
            let interface = match self.probes.get(&path) {
                Some(probed) => probed.clone(),
                None => self.host.interface(&path)?.map(Rc::new),
            };
            if let Some(interface) = interface {
                self.record_dep(&interface);
            }
        }
        Ok(())
    }

    /// Where a module's source lives, without importing it (`_module_source`).
    pub(super) fn module_source(&mut self, dotted: &str) -> R<Option<String>> {
        if let Some(found) = self.module_paths.get(dotted) {
            return Ok(found.clone());
        }
        let origin = self.host.module_spec_origin(dotted)?;
        self.module_paths.insert(dotted.to_string(), origin.clone());
        Ok(origin)
    }

    /// Whether a scope between the call and the module binds the imported name
    /// (`_nearer_binding`). A module-level class body's frame has the module's
    /// own scope, which is no nearer binding.
    pub(super) fn nearer_binding(&self, name: &str) -> bool {
        self.stack[1..].iter().any(|&frame| {
            let scope = &self.frames[frame].scope;
            !scope.is_empty() && self.rebound.get(scope).is_some_and(|names| names.contains(name))
        })
    }

    /// Whether the module binds an imported name by anything but the import
    /// (`_import_rebound`).
    pub(super) fn import_rebound(&self, name: &str) -> bool {
        let own = self.import_positions.get(name);
        self.module_rebinds.get(name).is_some_and(|binds| {
            binds.iter().any(|(at, _)| !own.is_some_and(|own| own.contains(at)))
        })
    }

    /// Whether a read of a name reaches an import of a library that cannot be found
    /// (`_reads_unchecked`): the name has to reach the import and nothing else, no
    /// scope in between or the module itself binding it, and no second import of it.
    pub(super) fn reads_unchecked(&self, name: &str) -> bool {
        self.unchecked.contains_key(name)
            && !self.multi_imports.contains(name)
            && !self.nearer_binding(name)
            && !self.import_rebound(name)
    }

    /// Whether a library that cannot be found may hold the method a name calls
    /// (`_missing_method`): the runtime searches the libraries among the caller's
    /// globals, the ones named `lib.*`, and the global of the method's own name.
    pub(super) fn missing_method(&self, name: &str) -> bool {
        if self.unchecked.is_empty() {
            return false;
        }
        let renamed = format!("{name}__ren__");
        self.import_sources().iter().any(|(bound, binding)| {
            if !self.unchecked.contains_key(bound) {
                return false;
            }
            if bound == name || *bound == renamed {
                return true;
            }
            let mut spelled = binding.module.clone();
            for attr in &binding.attrs {
                spelled.push('.');
                spelled.push_str(attr);
            }
            spelled.starts_with("lib.")
        })
    }

    /// The library export a method called by name reaches (`_library_method`).
    pub(super) fn library_method(
        &mut self,
        name: &str,
        node: NodeId,
        home: Option<Rc<ModuleInterface>>,
    ) -> R<Option<ExportSig>> {
        let sources = self.import_sources();
        for lookup in [name.to_string(), format!("{name}__ren__")] {
            if let Some(home) = &home
                && home.proxies.contains(&lookup)
            {
                return Ok(home.exports.get(&lookup).cloned());
            }
            if self.multi_imports.contains(&lookup)
                || self.import_rebound(&lookup)
                || (self.module_def_positions.contains_key(&lookup)
                    && (self.imports.contains_key(&lookup) || self.shadowed.contains_key(&lookup)))
            {
                return Ok(None);
            }
            for (bound, binding) in &sources {
                if *bound != lookup || self.shadowed.contains_key(bound) {
                    continue;
                }
                let Some((last, init)) = binding.attrs.split_last() else { continue };
                if self.interface_of(&binding.module, &binding.attrs, node)?.is_some() {
                    continue;
                }
                let Some(owner) = self.interface_of(&binding.module, init, node)? else {
                    return Ok(None);
                };
                if owner.proxies.contains(last) {
                    return Ok(owner.exports.get(last).cloned());
                }
            }
            for (bound, binding) in &sources {
                if self.multi_imports.contains(bound)
                    || self.import_rebound(bound)
                    || self.module_def_positions.contains_key(bound)
                {
                    return Ok(None);
                }
                let mut spelled = binding.module.clone();
                for attr in &binding.attrs {
                    spelled.push('.');
                    spelled.push_str(attr);
                }
                if !spelled.starts_with("lib.") {
                    continue;
                }
                let Some(interface) = self.interface_of(&binding.module, &binding.attrs, node)?
                else {
                    if let Some((_, init)) = binding.attrs.split_last()
                        && self.interface_of(&binding.module, init, node)?.is_some()
                    {
                        continue;
                    }
                    return Ok(None);
                };
                if !interface.proxies.contains(&lookup) {
                    continue;
                }
                if self.shadowed.contains_key(bound) {
                    let listed = match &interface.all {
                        Some(all) => all.contains(&lookup),
                        None => interface.exports.contains_key(&lookup) && !lookup.starts_with('_'),
                    };
                    if !listed {
                        continue;
                    }
                }
                return Ok(interface.exports.get(&lookup).cloned());
            }
        }
        Ok(None)
    }

    /// Every import of this module, with the name it binds, in the order of the
    /// globals (`_import_sources`).
    pub(super) fn import_sources(&self) -> Vec<(String, Import)> {
        let mut out: Vec<(String, Import)> = Vec::new();
        let mut seen: Vec<(String, Import)> = Vec::new();
        let candidates =
            self.imports.iter().map(|(name, binding)| (name.clone(), binding.clone())).chain(
                self.shadowed.iter().map(|(name, shadow)| (name.clone(), shadow.source.clone())),
            );
        for (name, binding) in candidates {
            let key = (name.clone(), binding.clone());
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            out.push((name, binding));
        }
        let first_store = |name: &str| -> Pos {
            let mut stores: Vec<Pos> = self
                .module_rebinds
                .get(name)
                .map(|binds| binds.iter().map(|(at, _)| *at).collect())
                .unwrap_or_default();
            stores.extend(self.module_def_positions.get(name).cloned().unwrap_or_default());
            stores.into_iter().min().unwrap_or((0, 0))
        };
        out.sort_by_key(|(name, _)| first_store(name));
        out
    }
}
