//! Statements, stores and the loop fixpoint.

use pyne_ast::walk::children;
use pyne_ast::{Kind, NodeId};

use super::facts::{
    self, enumerated, is_export_proxy, map_items, no_fit_check, spells_persistent, spells_series,
};
use super::maps::HashSet;
use super::ty::Ty;
use super::{Engine, Frame, R};
use crate::pine_qualifier::{CONST, SERIES};
use crate::pine_type_rules::{
    FLOAT, INT, NUMERIC, OBJECT, PINE_LOOP, SCALARS, UNCHECKED, UNKNOWN, array_of, bare_wrapper,
    class_of, element_of, elements_of, is_map, is_matrix, is_tuple, key_of, render_ty, tuple_of,
    value_of,
};
use crate::pine_type_table::{Unknown, qualify};
use crate::steps::security_default::is_requested;

/// One pass of a loop body.
#[derive(Clone, Copy)]
enum LoopPass<'b> {
    /// A `while`: the test, then the body under it
    While(NodeId),
    /// A `for` body
    Body(&'b [NodeId]),
}

impl Engine<'_, '_> {
    pub(super) fn body(&mut self, body: &[NodeId]) -> R<()> {
        for &stmt in body {
            self.stmt(stmt)?;
        }
        Ok(())
    }

    fn stmt(&mut self, stmt: NodeId) -> R<()> {
        match self.kind(stmt) {
            Kind::FunctionDef { .. } | Kind::AsyncFunctionDef { .. } => self.definition(stmt)?,
            &Kind::Assign { ref targets, value, .. } => {
                let targets = targets.clone();
                let mut ty = self.expr(value)?;
                if targets.len() == 1 {
                    ty = self.leading(targets[0], ty, value);
                }
                if targets.len() == 1
                    && let Kind::Name { .. } = self.kind(targets[0])
                    && let Some(found) = self.lookup(&self.continued_key(self.key(targets[0])))
                {
                    let declared = found.ty.clone();
                    ty = self.declared_constructor(&declared, value, &ty)?;
                }
                let qual = self.qual(value);
                for &target in &targets {
                    self.store(target, &ty, value, false, None, qual, false, false)?;
                    if ty == PINE_LOOP
                        && let Kind::Name { .. } = self.kind(target)
                        && let Kind::Call { func, args, .. } = self.kind(value).clone()
                    {
                        let id = self.key(target).to_string();
                        let what = match self.kind(func) {
                            Kind::Name { id, .. } => id.clone(),
                            _ => "pine_loop".to_string(),
                        };
                        let counter = self.loop_bound(value, &what, &args, None)?;
                        let top = self.top();
                        self.frames[top].loop_counters.insert(id, counter);
                    }
                }
            }
            &Kind::AnnAssign { target, annotation, value, .. } => {
                let mut declared: Option<Ty> = Some(self.annotation_type(Some(annotation))?.into());
                let mut value_ty = match value {
                    Some(value) => Some(self.expr(value)?),
                    None => None,
                };
                if let (Some(declared), Some(ty), Some(value)) = (&declared, &value_ty, value) {
                    value_ty = Some(self.declared_constructor(declared, value, ty)?);
                }
                let mut unknown: Option<Unknown> = None;
                if bare_wrapper(self.ast, annotation) || is_export_proxy(self.ast, value) {
                    declared = value_ty.clone();
                } else if let (Some(was), Some(ty)) = (&declared, &value_ty)
                    && was != UNKNOWN
                    && !no_fit_check(ty)
                    && !facts::fits(was, ty)
                {
                    let spelled = self.unparse(target)?;
                    self.node_diag(
                        &pynecore_codes::TYPE_DECLARED_MISMATCH,
                        &[&spelled, &render_ty(was), &render_ty(ty)],
                        target,
                        "type-mismatch",
                        &spelled,
                        &format!("declare it {}, or assign {}", render_ty(ty), render_ty(was)),
                    );
                    unknown = Some(self.unknown("type-mismatch", target, &spelled));
                    declared = Some(UNKNOWN.into());
                }
                if let Some(declared) = declared {
                    let source = value.unwrap_or(stmt);
                    let qual = match value {
                        None => SERIES,
                        Some(value) => self.qual(value),
                    };
                    let series = spells_series(self.ast, Some(annotation));
                    let persistent = spells_persistent(self.ast, Some(annotation));
                    let explicit = !bare_wrapper(self.ast, annotation) && unknown.is_none();
                    self.store(
                        target, &declared, source, series, unknown, qual, persistent, explicit,
                    )?;
                } else if let Kind::Name { id, .. } = self.kind(target).clone()
                    && spells_series(self.ast, Some(annotation))
                {
                    let top = self.top();
                    self.frames[top].declared_series.insert(id);
                }
            }
            &Kind::AugAssign { target, op, value } => {
                let value_ty = self.expr(value)?;
                let current = self.target_type(target)?;
                let qual = self.target_qual(target).max(self.qual(value));
                let mut result = facts::typed_binop(op, &current, &value_ty);
                if result == UNKNOWN && (current == UNCHECKED || value_ty == UNCHECKED) {
                    result = UNCHECKED.to_string();
                }
                self.store(target, &result, stmt, false, None, qual, false, false)?;
            }
            &Kind::Return { value } => {
                let mut qual = CONST;
                if let Some(value) = value {
                    self.expr(value)?;
                    qual = self.qual(value);
                }
                if self.nid(stmt).is_some() {
                    let enclosing = self.conds.iter().max().copied().unwrap_or(CONST);
                    self.q[stmt.0 as usize] = Some(qual.max(enclosing));
                }
            }
            Kind::If { .. } => {
                let outer = self.conds.len();
                let walked = self.arms(stmt);
                self.conds.truncate(outer);
                walked?;
            }
            Kind::While { .. } => self.run_loop(stmt, LoopPass::While(stmt))?,
            &Kind::For { iter, ref body, ref orelse, .. }
            | &Kind::AsyncFor { iter, ref body, ref orelse, .. } => {
                let (body, orelse) = (body.clone(), orelse.clone());
                let mut iter_ty = self.expr(iter)?;
                if SCALARS.contains(&iter_ty.as_str()) {
                    let spelled = self.unparse_prefix(iter, 40)?;
                    let rendered = render_ty(&iter_ty);
                    self.node_diag(
                        &pynecore_codes::TYPE_NOT_ITERABLE,
                        &[&spelled, &rendered],
                        iter,
                        "not-iterable",
                        &rendered,
                        "loop over range(...) or an array",
                    );
                    iter_ty = UNKNOWN.into();
                }
                self.store_iteration(stmt, &iter_ty)?;
                self.conds.push(self.qual(iter));
                let walked = self.run_loop(stmt, LoopPass::Body(&body));
                self.conds.pop();
                walked?;
                self.body(&orelse)?;
            }
            &Kind::Expr { value } => {
                self.expr(value)?;
            }
            Kind::With { items, body, .. } | Kind::AsyncWith { items, body, .. } => {
                let (items, body) = (items.clone(), body.clone());
                for item in items {
                    if let &Kind::WithItem { context_expr, .. } = self.kind(item) {
                        self.expr(context_expr)?;
                    }
                }
                self.body(&body)?;
            }
            Kind::Try { body, handlers, orelse, finalbody } => {
                let (body, handlers) = (body.clone(), handlers.clone());
                let (orelse, finalbody) = (orelse.clone(), finalbody.clone());
                self.body(&body)?;
                for handler in handlers {
                    if let Kind::ExceptHandler { body, .. } = self.kind(handler) {
                        self.body(&body.clone())?;
                    }
                }
                self.body(&orelse)?;
                self.body(&finalbody)?;
            }
            &Kind::Match { subject, ref cases } => {
                let cases = cases.clone();
                self.expr(subject)?;
                for case in cases {
                    let &Kind::MatchCase { guard, ref body, .. } = self.kind(case) else {
                        continue;
                    };
                    let body = body.clone();
                    let mut condition = self.qual(subject);
                    if let Some(guard) = guard {
                        self.expr(guard)?;
                        condition = condition.max(self.qual(guard));
                    }
                    self.conds.push(condition);
                    let walked = self.body(&body);
                    self.conds.pop();
                    walked?;
                }
            }
            Kind::ClassDef { .. } => self.class_body(stmt)?,
            _ => {
                // Import, Pass, Break, Continue, Global, Nonlocal, Delete: nothing to type
                for child in children(self.ast, stmt) {
                    if self.is_expr(child) {
                        self.expr(child)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Walk an `if` and the chain of `elif` arms in its `else`, each arm under the
    /// conditions before it; the caller takes the conditions back.
    fn arms(&mut self, stmt: NodeId) -> R<()> {
        let mut arm = stmt;
        while let &Kind::If { test, ref body, ref orelse } = self.kind(arm) {
            let (body, orelse) = (body.clone(), orelse.clone());
            self.expr(test)?;
            self.conds.push(self.qual(test));
            self.body(&body)?;
            match orelse[..] {
                [next] => arm = next,
                _ => return self.body(&orelse),
            }
        }
        self.stmt(arm)
    }

    /// One pass of a loop.
    fn loop_pass(&mut self, pass: LoopPass<'_>) -> R<()> {
        match pass {
            LoopPass::While(stmt) => {
                let &Kind::While { test, ref body, .. } = self.kind(stmt) else {
                    return Ok(());
                };
                let body = body.clone();
                self.expr(test)?;
                self.conds.push(self.qual(test));
                let walked = self.body(&body);
                self.conds.pop();
                walked
            }
            LoopPass::Body(body) => self.body(body),
        }
    }

    /// Type a class body without letting its fields bind names outside it (`_class_body`).
    fn class_body(&mut self, stmt: NodeId) -> R<()> {
        for value in self.factory.of(self.ast, stmt) {
            self.factory_fields.insert(value);
        }
        let scope = self.scope();
        self.push_frame(Frame::new(&scope));
        let class_name = facts::def_name(self.ast, stmt).to_string();
        let body = facts::def_body(self.ast, stmt).to_vec();
        let walked = (|| {
            for member in body {
                if let Kind::FunctionDef { name, .. } = self.kind(member) {
                    // A method is keyed under its class (see `collect_members`)
                    let key = qualify(&self.scope(), &format!("{class_name}.{name}"));
                    self.definition_keyed(member, key)?;
                } else {
                    self.stmt(member)?;
                }
            }
            Ok(())
        })();
        self.stack.pop();
        walked
    }

    /// Run a loop body until its bindings stop moving (`_loop`).
    fn run_loop(&mut self, stmt: NodeId, pass: LoopPass<'_>) -> R<()> {
        self.loop_stack.push(stmt);
        let mut outcome = Ok(());
        for _ in 0..super::MAX_LOOP_PASSES {
            let start = self.changed.len();
            outcome = self.loop_pass(pass);
            if outcome.is_err() || !self.moved_since(start) {
                break;
            }
        }
        self.loop_stack.pop();
        if self.loop_stack.is_empty() {
            self.changed.clear();
        }
        outcome
    }

    /// Whether a binding of a live scope has another type or qualifier than it had when
    /// [`Engine::changed`] was `start` long (two `_snapshot`s that differ).
    fn moved_since(&self, start: usize) -> bool {
        // The first change of a binding holds what it had at the start
        let mut seen = HashSet::default();
        self.changed[start..].iter().any(|(frame, index, was)| {
            self.stack.contains(frame)
                && seen.insert((frame, index))
                && was.as_ref().is_none_or(|(ty, qual)| {
                    let now = &self.frames[*frame].names[*index];
                    now.ty != *ty || now.qual != *qual
                })
        })
    }

    /// Bind an assignment target, recursing into tuple and list targets (`_store`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn store(
        &mut self,
        target: NodeId,
        ty: &str,
        source: NodeId,
        series: bool,
        unknown: Option<Unknown>,
        qual: u8,
        persistent: bool,
        declared: bool,
    ) -> R<()> {
        match self.kind(target) {
            Kind::Name { .. } => {
                let id = self.key(target).to_string();
                let mut ty = ty.to_string();
                if (ty == UNKNOWN || ty == UNCHECKED) && !declared {
                    // ``float x = 0.0`` then ``x := f()`` with f's type unknown here:
                    // a declared type holds through every reassignment, so the name
                    // keeps it. An unknown would spread into every array the name is
                    // pushed into and suppress the module's overload pins.
                    // A reassignment inside a function opens a new segment: look the
                    // declaration up under the segment it continues
                    let key = self.continued_key(&id);
                    if let Some(found) = self.declared_binding(&key)
                        && found.declared
                        && found.ty != UNKNOWN
                    {
                        ty = found.ty.clone();
                    }
                }
                let ty = ty.as_str();
                self.stamp(target, ty);
                let unknown = match unknown {
                    None if ty == UNKNOWN => Some(self.unknown("unknown-value", source, "")),
                    other => other,
                };
                self.bind(&id, ty, source, unknown, series, qual, persistent)?;
                if declared && ty != UNKNOWN {
                    // The binding ``bind`` continued, if any
                    let key = self.canonical(&id).into_owned();
                    if let Some(found) = self.declared_binding_mut(&key) {
                        found.declared = true;
                    }
                }
            }
            Kind::Tuple { .. } | Kind::List { .. } => {
                self.stamp(target, if is_tuple(ty) { ty } else { OBJECT });
                self.distribute(target, ty, source, qual)?;
            }
            &Kind::Attribute { value, .. } => {
                let base = self.expr(value)?;
                let stored = if self.is_expr(source) { Some(source) } else { None };
                self.field_store(&base, target, ty, stored)?;
                self.stamp(target, ty);
            }
            &Kind::Subscript { value, .. } => {
                self.expr(value)?;
                self.stamp(target, ty);
            }
            _ => {}
        }
        Ok(())
    }

    /// Check a `obj.field = value` against the receiver's class (`_field_store`).
    fn field_store(&mut self, base: &str, node: NodeId, ty: &str, value: Option<NodeId>) -> R<()> {
        let Kind::Attribute { value: receiver, attr, .. } = self.kind(node).clone() else {
            return Ok(());
        };
        let mut ty = Ty::from(ty);
        if let Some(cid) = class_of(base) {
            let Some(sig) = self.class_sig(cid, node)? else { return Ok(()) };
            let found = sig.fields.get(&attr).cloned();
            if let (Some(found), Some(value)) = (&found, value) {
                ty = self.declared_constructor(found, value, &ty)?;
            }
            match found {
                None => {
                    let name = &sig.name;
                    self.node_diag(
                        &pynecore_codes::TYPE_NO_FIELD,
                        &[name, &attr],
                        node,
                        "unknown-field",
                        &format!("{name}.{attr}"),
                        &format!("declare '{attr}' on '{name}', or assign a field it has"),
                    );
                }
                Some(found) if !no_fit_check(&ty) && !facts::fits(&found, &ty) => {
                    let name = &sig.name;
                    self.node_diag(
                        &pynecore_codes::TYPE_FIELD_ASSIGN_MISMATCH,
                        &[&format!("{name}.{attr}"), &render_ty(&found), &render_ty(&ty)],
                        node,
                        "type-mismatch",
                        &format!("{name}.{attr}"),
                        &format!("assign {}", render_ty(&found)),
                    );
                }
                Some(_) => {}
            }
            return Ok(());
        }
        if SCALARS.contains(&base) {
            self.node_diag(
                &pynecore_codes::TYPE_NO_FIELD_TO_ASSIGN,
                &[&render_ty(base), &attr],
                node,
                "unknown-field",
                &attr,
                "assign a field of a @udt object",
            );
        } else if base == OBJECT && !self.is_reference(receiver) {
            let spelled = self.spelled(receiver)?;
            self.node_diag(
                &pynecore_codes::TYPE_UNKNOWN_CLASS_STORE,
                &[&spelled, &attr],
                node,
                "unknown-class",
                &attr,
                "annotate the value with the type it holds",
            );
        }
        Ok(())
    }

    /// The type an unpack of a security read binds from (`_leading`): a tuple read unpacked
    /// into fewer names than the tuple gives takes its leading values, as on TradingView, also
    /// through a function whose every `return` gives the read. Any other arity mismatch stays
    /// one.
    fn leading(&self, target: NodeId, ty: Ty, value: NodeId) -> Ty {
        let names = match self.kind(target) {
            Kind::Tuple { elts, .. } | Kind::List { elts, .. } => {
                if elts.iter().any(|&elt| matches!(self.kind(elt), Kind::Starred { .. })) {
                    return ty;
                }
                elts.len()
            }
            _ => return ty,
        };
        let elements = elements_of(&ty);
        if elements.len() <= names || !is_requested(self.ast, Some(value), &self.requested) {
            return ty;
        }
        tuple_of(&elements[..names]).into()
    }

    /// Bind the names of an unpack, one element type each (`_distribute`).
    fn distribute(&mut self, target: NodeId, ty: &str, source: NodeId, qual: u8) -> R<()> {
        let elts = match self.kind(target) {
            Kind::Tuple { elts, .. } | Kind::List { elts, .. } => elts.clone(),
            _ => return Ok(()),
        };
        let names: Vec<NodeId> = elts
            .iter()
            .map(|&element| match self.kind(element) {
                Kind::Starred { value, .. } => *value,
                _ => element,
            })
            .collect();
        if elts.iter().any(|&element| facts::is_starred(self.ast, element)) {
            let origin = self.unknown("shape-mismatch", target, &render_ty(ty));
            self.diag(
                &pynecore_codes::TYPE_STARRED_TARGET,
                &[],
                target,
                Some(origin),
                "unpack exactly as many names as the tuple has elements",
            );
            for name in names {
                self.store(name, UNKNOWN, source, false, None, qual, false, false)?;
            }
            return Ok(());
        }
        let mut elements: Vec<String> = elements_of(ty).into_iter().map(str::to_string).collect();
        if !elements.is_empty() && elements.len() != names.len() {
            let origin = self.unknown(
                "shape-mismatch",
                target,
                &format!("{} vs {}", elements.len(), names.len()),
            );
            self.diag(
                &pynecore_codes::TYPE_UNPACK_COUNT,
                &[&render_ty(ty), &elements.len().to_string(), &names.len().to_string()],
                target,
                Some(origin),
                &format!("unpack {} names, as many as the tuple has", elements.len()),
            );
            elements.clear();
        }
        // A value of a missing library unpacks into as many unchecked ones
        let rest = if ty == UNCHECKED { UNCHECKED } else { UNKNOWN };
        for (index, name) in names.into_iter().enumerate() {
            let element =
                if elements.is_empty() { rest.to_string() } else { elements[index].clone() };
            self.store(name, &element, source, false, None, qual, false, false)?;
        }
        Ok(())
    }

    /// Current qualifier of an augmented-assignment target (`_target_qual`).
    fn target_qual(&self, target: NodeId) -> u8 {
        match self.kind(target) {
            Kind::Name { .. } => self.lookup(self.key(target)).map_or(SERIES, |found| found.qual),
            _ => SERIES,
        }
    }

    /// Current type of an augmented-assignment target (`_target_type`).
    fn target_type(&mut self, target: NodeId) -> R<Ty> {
        match self.kind(target) {
            Kind::Name { .. } => {
                let found = self.lookup(self.key(target));
                Ok(found.map_or(UNKNOWN, |found| &found.ty).into())
            }
            Kind::Attribute { .. } => self.e_attribute(target),
            _ => Ok(UNKNOWN.into()),
        }
    }

    /// Type of a `for` loop variable (`_element_type`).
    pub(super) fn element_type(&self, iter_node: NodeId, iter_ty: &str) -> Ty {
        if let Kind::Call { func, args, .. } = self.kind(iter_node) {
            let callee = self.dotted(*func);
            if matches!(callee.as_deref(), Some("range" | "pine_range" | "lib.pine_range")) {
                let bounds: Vec<Ty> = args.iter().map(|&arg| self.ty_of(arg)).collect();
                if !bounds.is_empty()
                    && bounds.iter().all(|bound| NUMERIC.contains(&bound.as_str()))
                {
                    // MEASURED: the counter has the type of `from` alone
                    let from_int = bounds.len() == 1 || bounds[0] == INT;
                    return if from_int { INT } else { FLOAT }.into();
                }
                let unchecked = bounds.iter().any(|bound| bound == UNCHECKED);
                return if unchecked { UNCHECKED } else { UNKNOWN }.into();
            }
        }
        if iter_ty == UNCHECKED {
            return UNCHECKED.into();
        }
        if is_matrix(iter_ty) {
            return array_of(element_of(iter_ty)).into();
        }
        element_of(iter_ty).into()
    }

    /// Bind what one pass of a `for` puts under its target (`_store_iteration`).
    fn store_iteration(&mut self, stmt: NodeId, iter_ty: &str) -> R<()> {
        let (target, iter) = match self.kind(stmt) {
            Kind::For { target, iter, .. } | Kind::AsyncFor { target, iter, .. } => {
                (*target, *iter)
            }
            _ => return Ok(()),
        };
        let indexed = enumerated(self.ast, iter);
        let pair = match self.kind(target) {
            Kind::Tuple { elts, .. } | Kind::List { elts, .. } if elts.len() == 2 => {
                Some((elts[0], elts[1]))
            }
            _ => None,
        };
        if let (Some((first, second)), Some(indexed)) = (pair, indexed) {
            let element = self.element_type(indexed, &self.ty_of(indexed));
            self.stamp(target, OBJECT);
            let qual = self.qual(iter);
            self.store(first, INT, stmt, false, None, qual, false, false)?;
            let qual = self.qual(iter);
            self.store(second, &element, stmt, false, None, qual, false, false)?;
            return Ok(());
        }
        if let (Some((first, second)), Some(pairs)) = (pair, map_items(self.ast, iter)) {
            let mapped = self.ty_of(pairs);
            if is_map(&mapped) {
                self.stamp(target, OBJECT);
                let qual = self.qual(iter);
                self.store(first, key_of(&mapped), stmt, false, None, qual, false, false)?;
                let qual = self.qual(iter);
                self.store(second, value_of(&mapped), stmt, false, None, qual, false, false)?;
                return Ok(());
            }
        }
        let element = self.element_type(iter, iter_ty);
        let qual = self.qual(iter);
        self.store(target, &element, stmt, false, None, qual, false, false)
    }
}
