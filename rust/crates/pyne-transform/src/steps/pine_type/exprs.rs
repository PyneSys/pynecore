//! Expressions and their qualifiers.

use std::rc::Rc;

use pyne_ast::walk::children;
use pyne_ast::{Constant, Int, Kind, NodeId, Value};

use super::facts::{self, call_arity, no_fit_check};
use super::ty::Ty;
use super::{Engine, R};
use crate::data;
use crate::pine_qualifier::{
    CONST, SERIES, builtin_call_qualifier, lib_call_qualifier, lib_value_qualifier,
};
use crate::pine_type_rules::{
    BOOL, CallRule, DYN_DEFAULT, INT, NUMERIC, OBJECT, PINE_LOOP, SCALARS, TY_ATTR, TYPELESS,
    UNCHECKED, UNKNOWN, VOID, builtin_name_type, class_of, compare_type, constant_type,
    elements_of, is_array, is_map, is_matrix, is_tuple, join, lib_type_override, object_ty,
    render_ty, ternary_takes_first, tuple_of, unaryop_type,
};
use crate::pine_type_table::ClassSig;

impl Engine<'_, '_> {
    /// Type one expression, stamping it and everything under it (`_expr`).
    pub(super) fn expr(&mut self, node: NodeId) -> R<Ty> {
        let ty = match self.kind(node) {
            Kind::Constant { .. } => self.e_constant(node),
            Kind::Name { .. } => self.e_name(node)?,
            Kind::Attribute { .. } => self.e_attribute(node)?,
            Kind::BinOp { .. } => self.e_binop(node)?,
            Kind::UnaryOp { op, operand } => {
                let (op, operand) = (*op, *operand);
                let operand_ty = self.expr(operand)?;
                unaryop_type(op, &operand_ty).into()
            }
            Kind::BoolOp { values, .. } => {
                for value in values.clone() {
                    self.expr(value)?;
                }
                BOOL.into()
            }
            Kind::Compare { left, comparators, .. } => {
                let (left, comparators) = (*left, comparators.clone());
                let left_ty = self.expr(left)?;
                let mut right = left_ty.clone();
                for comparator in comparators {
                    right = self.expr(comparator)?;
                }
                compare_type(&left_ty, &right).into()
            }
            Kind::IfExp { .. } => self.e_ifexp(node)?,
            Kind::NamedExpr { target, value } => {
                let (target, value) = (*target, *value);
                let ty = self.expr(value)?;
                let qual = self.qual(value);
                self.store(target, &ty, node, false, None, qual, false, false)?;
                ty
            }
            Kind::Subscript { .. } => self.e_subscript(node)?,
            Kind::Tuple { elts, .. } | Kind::List { elts, .. } => {
                let mut types = Vec::new();
                for element in elts.clone() {
                    types.push(self.expr(element)?);
                }
                tuple_of(&types).into()
            }
            Kind::Set { elts } => {
                for element in elts.clone() {
                    self.expr(element)?;
                }
                OBJECT.into()
            }
            Kind::Dict { keys, values } => {
                let (keys, values) = (keys.clone(), values.clone());
                for key in keys.into_iter().flatten() {
                    self.expr(key)?;
                }
                for value in values {
                    self.expr(value)?;
                }
                OBJECT.into()
            }
            Kind::ListComp { .. }
            | Kind::SetComp { .. }
            | Kind::GeneratorExp { .. }
            | Kind::DictComp { .. } => self.e_comprehension(node)?,
            Kind::Call { .. } => self.e_call(node)?,
            _ => {
                for child in children(self.ast, node) {
                    if self.is_expr(child) {
                        self.expr(child)?;
                    }
                }
                UNKNOWN.into()
            }
        };
        let ty = if (ty == UNKNOWN || ty == OBJECT && matches!(self.kind(node), Kind::Call { .. }))
            && self.reads_unchecked_value(node)
        {
            // What the expression could not be typed from -- or the call could not
            // tell the class of -- is a value of a missing library, which is
            // reported at its import already, or one a host's interface leaves
            // unchecked ([`Files::settled`](crate::resolver::Files::settled))
            UNCHECKED.into()
        } else {
            ty
        };
        if self.nid(node).is_some() {
            self.q[node.0 as usize] = Some(self.expr_qual(node)?);
            self.set_walked_ty(node, ty.clone());
        }
        self.join_stamp(node, &ty);
        Ok(ty)
    }

    /// Whether this walk found an `UNCHECKED` value among an expression's operands
    /// (`_reads_unchecked_value`): a child expression, a call's callee, argument or
    /// keyword value included.
    fn reads_unchecked_value(&self, node: NodeId) -> bool {
        let operands: Vec<NodeId> = match self.kind(node) {
            Kind::Call { func, args, keywords } => {
                let mut operands = vec![*func];
                operands.extend(args.iter().copied());
                operands.extend(keywords.iter().filter_map(|&keyword| match self.kind(keyword) {
                    Kind::Keyword { value, .. } => Some(*value),
                    _ => None,
                }));
                operands
            }
            _ => children(self.ast, node),
        };
        operands.into_iter().any(|child| self.walked_ty(child).is_some_and(|ty| *ty == UNCHECKED))
    }

    // --- qualifiers --------------------------------------------------------

    /// The qualifier this walk gave an expression it has visited (`_qual`).
    pub(super) fn qual(&self, node: NodeId) -> u8 {
        self.q.get(node.0 as usize).copied().flatten().unwrap_or(SERIES)
    }

    fn max_qual(&self, nodes: impl IntoIterator<Item = NodeId>) -> u8 {
        nodes.into_iter().map(|node| self.qual(node)).max().unwrap_or(CONST)
    }

    /// The qualifier of an expression whose children were just visited (`_expr_qual`).
    fn expr_qual(&mut self, node: NodeId) -> R<u8> {
        Ok(match self.kind(node) {
            Kind::Constant { .. } => CONST,
            Kind::Name { .. } => self.name_qual(node),
            Kind::Attribute { .. } => self.attribute_qual(node)?,
            Kind::Call { .. } => self.call_qual(node),
            Kind::Subscript { value, .. } => {
                if is_tuple(&self.ty_of(*value)) {
                    self.qual(*value)
                } else {
                    SERIES
                }
            }
            Kind::NamedExpr { value, .. } => self.qual(*value),
            Kind::Lambda { .. }
            | Kind::ListComp { .. }
            | Kind::SetComp { .. }
            | Kind::DictComp { .. }
            | Kind::GeneratorExp { .. }
            | Kind::Await { .. }
            | Kind::Yield { .. }
            | Kind::YieldFrom { .. } => SERIES,
            Kind::BinOp { left, right, .. } => self.qual(*left).max(self.qual(*right)),
            Kind::UnaryOp { operand, .. } => self.qual(*operand),
            Kind::IfExp { test, body, orelse } => {
                self.qual(*test).max(self.qual(*body)).max(self.qual(*orelse))
            }
            Kind::BoolOp { values, .. } => self.max_qual(values.iter().copied()),
            Kind::Compare { left, comparators, .. } => {
                self.qual(*left).max(self.max_qual(comparators.iter().copied()))
            }
            _ => {
                let operands: Vec<NodeId> = children(self.ast, node)
                    .into_iter()
                    .filter(|&child| self.is_expr(child))
                    .collect();
                self.max_qual(operands)
            }
        })
    }

    /// The qualifier of a bare name read (`_name_qual`).
    fn name_qual(&mut self, node: NodeId) -> u8 {
        if facts::is_name(self.ast, node, DYN_DEFAULT) {
            return CONST;
        }
        if let Some((frame, index)) = self.lookup_node(node) {
            let found = &mut self.frames[frame].names[index];
            found.min_read = found.min_read.min(found.qual);
            return found.qual;
        }
        let id = facts::name_id(self.ast, node).unwrap_or("");
        match data::lib_entries().get(id) {
            Some(entry) if entry.kind == "value" => {
                lib_value_qualifier(id, entry.ty.as_deref().unwrap_or(UNKNOWN))
            }
            _ => CONST,
        }
    }

    /// The qualifier of an attribute read (`_attribute_qual`).
    fn attribute_qual(&mut self, node: NodeId) -> R<u8> {
        let name = match self.lib_name(node) {
            Some(name) => Some(name),
            None => self.shadowed_member(node)?,
        };
        let Some(name) = name else {
            let constant = self.names_class(node)?.is_some() || self.enum_of(node)?.is_some();
            return Ok(if constant { CONST } else { SERIES });
        };
        Ok(match data::lib_entries().get(&*name) {
            Some(entry) if entry.kind == "value" => {
                lib_value_qualifier(&name, entry.ty.as_deref().unwrap_or(UNKNOWN))
            }
            _ => CONST,
        })
    }

    /// The qualifier of a call's result (`_call_qual`).
    fn call_qual(&self, node: NodeId) -> u8 {
        let Some((func, args, keywords)) = facts::call_parts(self.ast, node) else {
            return SERIES;
        };
        let values = keywords.iter().map(|&keyword| facts::keyword_parts(self.ast, keyword).1);
        let arguments = args.iter().copied().chain(values).map(|arg| self.qual(arg));
        if let Some(callee) = self.cached_lib_name(func) {
            let argc = call_arity(self.ast, node).map(|count| count as usize);
            return lib_call_qualifier(&callee, arguments, argc);
        }
        if let Some(nid) = self.nid(node)
            && let Some(&qual) = self.call_q.get(&nid)
        {
            return qual;
        }
        if let Kind::Name { id, .. } = self.kind(func)
            && self.lookup(self.key(func)).is_none()
            && let Some(builtin) = builtin_call_qualifier(id, arguments)
        {
            return builtin;
        }
        SERIES
    }

    // --- the rules ---------------------------------------------------------

    fn e_constant(&self, node: NodeId) -> Ty {
        if let Some(Value::Str(existing)) = self.ast.extra(node, TY_ATTR) {
            return existing.into();
        }
        match self.kind(node) {
            Kind::Constant { value, .. } => constant_type(value).into(),
            _ => UNKNOWN.into(),
        }
    }

    /// Type a bare name read (`_e_name`).
    fn e_name(&self, node: NodeId) -> R<Ty> {
        let Kind::Name { id, .. } = self.kind(node) else { return Ok(UNKNOWN.into()) };
        if id == DYN_DEFAULT {
            return Ok(TYPELESS.into());
        }
        if self.reads_unchecked(id) {
            // Before the bindings: an alias merged over a builtin namespace is
            // bound by an assignment, and what it holds is the missing library
            return Ok(UNCHECKED.into());
        }
        if let Some(found) = self.lookup(self.key(node)) {
            return Ok((&found.ty).into());
        }
        if let Some(entry) = data::lib_entries().get(id.as_str()) {
            return Ok(if entry.kind == "value" {
                entry.ty.as_deref().unwrap_or(UNKNOWN).into()
            } else {
                OBJECT.into()
            });
        }
        if let Some(builtin) = builtin_name_type(id) {
            return Ok(builtin.into());
        }
        if self.lib_aliases.contains(id.as_str()) || data::lib_namespaces().contains(id.as_str()) {
            return Ok(OBJECT.into());
        }
        Ok(if self.names_type(node)? { OBJECT } else { UNKNOWN }.into())
    }

    /// The class a qualified spelling in value position names (`_names_class`).
    pub(super) fn names_class(&mut self, node: NodeId) -> R<Option<String>> {
        if !matches!(self.kind(node), Kind::Attribute { .. }) {
            return Ok(None);
        }
        self.class_spelled(node)
    }

    /// Whether an expression in value position names a type (`_names_type`).
    pub(super) fn names_type(&self, node: NodeId) -> R<bool> {
        if let Kind::Name { .. } = self.kind(node)
            && self.lookup(self.key(node)).is_some()
        {
            return Ok(false);
        }
        Ok(self.annotation_type(Some(node))? != UNKNOWN)
    }

    pub(super) fn e_attribute(&mut self, node: NodeId) -> R<Ty> {
        let &Kind::Attribute { value, ref attr, .. } = self.kind(node) else {
            return Ok(UNKNOWN.into());
        };
        let (is_class, is_new) = (attr == "__class__", attr == "new");
        let base = self.expr(value)?;
        if is_class {
            return Ok(OBJECT.into());
        }
        let name = match self.lib_name(node) {
            Some(name) => Some(name),
            None => self.shadowed_member(node)?,
        };
        let Some(name) = name else {
            if base == UNCHECKED {
                // Whatever the missing library's value holds, and whatever a
                // module of it publishes
                return Ok(UNCHECKED.into());
            }
            if self.names_class(node)?.is_some() {
                return Ok(OBJECT.into());
            }
            if let Some(sig) = self.enum_of(node)? {
                // Before the constructor case: an enum has no `new`
                return Ok(self.enum_member(&sig, node));
            }
            if is_new && self.names_class(value)?.is_some() {
                return Ok(OBJECT.into());
            }
            return self.field_read(&base, node);
        };
        if let Some(CallRule::Is(ty)) = lib_type_override(&name)
            && ty.chars().count() == 1
        {
            return Ok(ty.into());
        }
        let Some(entry) = data::lib_entries().get(&*name) else {
            return Ok(
                if data::lib_namespaces().contains(&*name) { OBJECT } else { UNKNOWN }.into()
            );
        };
        if entry.kind == "value" {
            if let Some(rule) = lib_type_override(&name)
                && let Some(resolved) =
                    self.apply_override(rule, &[], &[], Some(0), None::<&[String]>)?
            {
                // A property that is also called: the bare read is the call
                // without arguments
                return Ok(resolved.into());
            }
            return Ok(entry.ty.as_deref().unwrap_or(UNKNOWN).into());
        }
        if &*name == "na" {
            return Ok(TYPELESS.into());
        }
        Ok(OBJECT.into())
    }

    /// The enum an attribute is read on, when its base names one (`_enum_of`).
    fn enum_of(&mut self, node: NodeId) -> R<Option<Rc<ClassSig>>> {
        let &Kind::Attribute { value, .. } = self.kind(node) else { return Ok(None) };
        let Some(cid) = self.class_spelled(value)? else { return Ok(None) };
        Ok(self.class_sig(&cid, node)?.filter(|sig| sig.is_enum))
    }

    /// Type a member read of an enum: a value of the enum itself (`_enum_member`).
    fn enum_member(&mut self, sig: &ClassSig, node: NodeId) -> Ty {
        let Kind::Attribute { attr, .. } = self.kind(node).clone() else {
            return UNKNOWN.into();
        };
        if sig.fields.contains_key(&attr) {
            return object_ty(&sig.id).into();
        }
        let name = sig.name.clone();
        self.node_diag(
            &pynecore_codes::TYPE_NO_FIELD,
            &[&name, &attr],
            node,
            "unknown-field",
            &format!("{name}.{attr}"),
            &format!("read a member '{name}' declares"),
        );
        UNKNOWN.into()
    }

    /// Type a `obj.field` read from the receiver's class (`_field_read`).
    fn field_read(&mut self, base: &str, node: NodeId) -> R<Ty> {
        let Kind::Attribute { value: receiver, attr, .. } = self.kind(node).clone() else {
            return Ok(UNKNOWN.into());
        };
        if base == PINE_LOOP {
            return self.loop_field(node);
        }
        if let Some(cid) = class_of(base) {
            let Some(sig) = self.class_sig(cid, node)? else { return Ok(UNKNOWN.into()) };
            if let Some(found) = sig.fields.get(&attr) {
                return Ok(found.into());
            }
            let declared_here =
                self.class_methods.get(cid).is_some_and(|methods| methods.contains_key(&attr))
                    || self.members.get(cid).is_some_and(|members| members.contains_key(&attr));
            if sig.methods.contains_key(&attr) || sig.members.contains_key(&attr) || declared_here {
                return Ok(OBJECT.into());
            }
            let name = sig.name.clone();
            self.node_diag(
                &pynecore_codes::TYPE_NO_FIELD,
                &[&name, &attr],
                node,
                "unknown-field",
                &format!("{name}.{attr}"),
                &format!("declare '{attr}' on '{name}', or read a field it has"),
            );
            return Ok(UNKNOWN.into());
        }
        if base == OBJECT && !self.is_reference(receiver) {
            let spelled = self.spelled(receiver)?;
            self.node_diag(
                &pynecore_codes::TYPE_UNKNOWN_CLASS_FIELD,
                &[&spelled, &attr],
                node,
                "unknown-class",
                &attr,
                "annotate the value with the type it holds",
            );
        }
        Ok(UNKNOWN.into())
    }

    /// Type a read of the compiled loop counter object (`_loop_field`).
    fn loop_field(&mut self, node: NodeId) -> R<Ty> {
        let Kind::Attribute { value, attr, .. } = self.kind(node).clone() else {
            return Ok(UNKNOWN.into());
        };
        if attr == "step" || attr == "enter" {
            return Ok(OBJECT.into());
        }
        if attr == "entering" {
            return Ok(BOOL.into());
        }
        if attr != "value" {
            self.node_diag(
                &pynecore_codes::TYPE_LOOP_COUNTER_FIELD,
                &[&attr],
                node,
                "unknown-field",
                &format!("PineLoop.{attr}"),
                "read 'value' or 'entering', or call 'step' or 'enter'",
            );
            return Ok(UNKNOWN.into());
        }
        match self.loop_counter(value) {
            Some(counter) if counter != UNKNOWN => Ok(counter.into()),
            _ => {
                let spelled = self.unparse(value)?;
                self.node_diag(
                    &pynecore_codes::TYPE_LOOP_BOUNDS_UNKNOWN,
                    &[&spelled],
                    node,
                    "unknown-value",
                    "PineLoop.value",
                    "give the loop bounds known numeric types",
                );
                Ok(UNKNOWN.into())
            }
        }
    }

    /// The recorded counter type of a loop object, by the name that holds it
    /// (`_loop_counter`).
    pub(super) fn loop_counter(&self, receiver: NodeId) -> Option<String> {
        let Kind::Name { .. } = self.kind(receiver) else { return None };
        let key = self.key(receiver);
        self.stack
            .iter()
            .rev()
            .find_map(|&frame| self.frames[frame].loop_counters.get(key).cloned())
    }

    /// Check the bounds one call passes against a loop's counter, which has the type
    /// of `from` alone (`_loop_bound`).
    pub(super) fn loop_bound(
        &mut self,
        node: NodeId,
        what: &str,
        bounds: &[NodeId],
        counter: Option<String>,
    ) -> R<String> {
        let building = counter.is_none();
        let mut result = counter.unwrap_or_else(|| INT.into());
        for (index, &bound) in bounds.iter().enumerate() {
            let ty = self.ty_of(bound);
            if NUMERIC.contains(&ty.as_str()) {
                if building && index == 0 {
                    result = ty.to_string();
                }
            } else if no_fit_check(&ty) {
                // A bound of a missing library leaves the counter unchecked
                result = join(&result, if ty == UNCHECKED { UNCHECKED } else { UNKNOWN });
            } else {
                self.node_diag(
                    &pynecore_codes::CALL_BOUND_NOT_NUMBER,
                    &[what, &render_ty(&ty)],
                    node,
                    "bad-call",
                    what,
                    "pass int or float bounds",
                );
                result = UNKNOWN.into();
            }
        }
        Ok(result)
    }

    /// Type a `loop.step(to)` or `loop.enter(by)` call (`_loop_step`).
    pub(super) fn loop_step(&mut self, node: NodeId, func: NodeId) -> R<Ty> {
        let Kind::Attribute { value, attr, .. } = self.kind(func).clone() else {
            return Ok(UNKNOWN.into());
        };
        if attr == "enter" {
            let Some((_, args, keywords)) = facts::call_parts(self.ast, node) else {
                return Ok(VOID.into());
            };
            let (args, has_keywords) = (args.to_vec(), !keywords.is_empty());
            if args.len() > 1 || has_keywords {
                let arity =
                    call_arity(self.ast, node).map_or("None".to_string(), |n| n.to_string());
                self.node_diag(
                    &pynecore_codes::LOOP_ENTER_ARITY,
                    &[&arity],
                    node,
                    "bad-call",
                    "PineLoop.enter",
                    "pass the step: 'enter(by)'",
                );
                return Ok(VOID.into());
            }
            self.check_loop_bounds(node, value, "enter", &args)?;
            return Ok(VOID.into());
        }
        if attr != "step" {
            return Ok(UNKNOWN.into());
        }
        let Some((_, args, keywords)) = facts::call_parts(self.ast, node) else {
            return Ok(BOOL.into());
        };
        let (args, has_keywords) = (args.to_vec(), !keywords.is_empty());
        if args.len() != 1 || has_keywords {
            let arity = call_arity(self.ast, node).map_or("None".to_string(), |n| n.to_string());
            self.node_diag(
                &pynecore_codes::LOOP_STEP_ARITY,
                &[&arity],
                node,
                "bad-call",
                "PineLoop.step",
                "pass the bound: 'step(to)'",
            );
            return Ok(BOOL.into());
        }
        self.check_loop_bounds(node, value, "step", &args)?;
        Ok(BOOL.into())
    }

    /// Check the bounds a call passes against the counter recorded for a loop object
    /// (`_check_loop_bounds`).
    fn check_loop_bounds(
        &mut self,
        node: NodeId,
        receiver: NodeId,
        what: &str,
        args: &[NodeId],
    ) -> R<()> {
        let counter = self.loop_counter(receiver);
        if let (Some(counter), Kind::Name { .. }) = (counter, self.kind(receiver).clone()) {
            let id = self.key(receiver).to_string();
            let checked = self.loop_bound(node, what, args, Some(counter))?;
            for index in (0..self.stack.len()).rev() {
                let frame = self.stack[index];
                if self.frames[frame].loop_counters.contains_key(&id) {
                    self.frames[frame].loop_counters.insert(id.clone(), checked);
                    break;
                }
            }
        }
        Ok(())
    }

    /// Whether an attribute's base is a module or a namespace (`_is_reference`).
    pub(super) fn is_reference(&self, node: NodeId) -> bool {
        let Kind::Name { id, .. } = self.kind(node) else { return false };
        self.imports.contains_key(id)
            || self.shadowed.contains_key(id)
            || (self.own_proxies.contains(id) && self.scope().is_empty())
            || self.lookup(self.key(node)).is_none()
    }

    fn e_binop(&mut self, node: NodeId) -> R<Ty> {
        let Kind::BinOp { left, op, right } = *self.kind(node) else {
            return Ok(UNKNOWN.into());
        };
        let left_ty = self.expr(left)?;
        let right_ty = self.expr(right)?;
        let result = facts::typed_binop(op, &left_ty, &right_ty);
        for (operand, operand_ty) in [(left, &left_ty), (right, &right_ty)] {
            if operand_ty == TYPELESS {
                self.record_widen(operand, facts::na_widen(&result))?;
            }
        }
        Ok(result.into())
    }

    fn e_ifexp(&mut self, node: NodeId) -> R<Ty> {
        let Kind::IfExp { test, body, orelse } = *self.kind(node) else {
            return Ok(UNKNOWN.into());
        };
        self.expr(test)?;
        let mut body_ty = self.expr(body)?;
        let mut orelse_ty = self.expr(orelse)?;
        // The map one arm holds is the template an argument-less `map.new()`
        // in the other was written with (see `declared_constructor`)
        if is_map(&body_ty) && orelse_ty == OBJECT {
            orelse_ty = self.declared_constructor(&body_ty, orelse, &orelse_ty)?;
        } else if is_map(&orelse_ty) && body_ty == OBJECT {
            body_ty = self.declared_constructor(&orelse_ty, body, &body_ty)?;
        }
        if ternary_takes_first(&body_ty, &orelse_ty) {
            return Ok(body_ty);
        }
        let joined = self.joined(&body_ty, &orelse_ty, node, "the ternary")?;
        for (arm, arm_ty) in [(body, &body_ty), (orelse, &orelse_ty)] {
            if arm_ty == TYPELESS {
                self.record_widen(arm, facts::na_widen(&joined))?;
            }
        }
        Ok(joined.into())
    }

    fn e_subscript(&mut self, node: NodeId) -> R<Ty> {
        let Kind::Subscript { value, slice, .. } = *self.kind(node) else {
            return Ok(UNKNOWN.into());
        };
        let base = self.expr(value)?;
        if let Some(prefix) = self.tuple_prefix(&base, slice)? {
            return Ok(prefix);
        }
        self.expr(slice)?;
        if is_tuple(&base) {
            let elements = elements_of(&base);
            if let Kind::Constant { value: Constant::Int(Int::Small(index)), .. } = self.kind(slice)
                && *index >= 0
                && (*index as usize) < elements.len()
            {
                return Ok(elements[*index as usize].into());
            }
            return Ok(UNKNOWN.into());
        }
        if (is_array(&base) || is_matrix(&base) || is_map(&base)) && !self.is_series(value) {
            self.node_diag(
                &pynecore_codes::TYPE_INDEX_NOT_PINE,
                &[&render_ty(&base)],
                node,
                "not-pine",
                "Subscript",
                "read elements with array.get / matrix.get / map.get",
            );
            return Ok(UNKNOWN.into());
        }
        if SCALARS.contains(&base.as_str()) && !self.is_series(value) {
            let spelled = self.unparse_prefix(value, 40)?;
            let rendered = render_ty(&base);
            self.node_diag(
                &pynecore_codes::TYPE_NOT_SERIES,
                &[&spelled, &rendered],
                node,
                "not-series",
                &rendered,
                &format!("declare it Series[{rendered}] to read its history"),
            );
            return Ok(UNKNOWN.into());
        }
        Ok(base)
    }

    /// Type the leading elements of a tuple, `f(...)[:2]` (`_tuple_prefix`).
    fn tuple_prefix(&mut self, base: &str, index: NodeId) -> R<Option<Ty>> {
        if !is_tuple(base) {
            return Ok(None);
        }
        let Kind::Slice { lower: None, upper: Some(upper), step: None } = *self.kind(index) else {
            return Ok(None);
        };
        let Kind::Constant { value: Constant::Int(Int::Small(bound)), .. } = *self.kind(upper)
        else {
            return Ok(None);
        };
        let elements = elements_of(base);
        let Some(count) = usize::try_from(bound).ok().filter(|&count| count <= elements.len())
        else {
            return Ok(None);
        };
        self.expr(upper)?;
        self.stamp(index, OBJECT);
        Ok(Some(tuple_of(&elements[..count]).into()))
    }

    /// Whether an expression reads a series (`_is_series`).
    fn is_series(&self, node: NodeId) -> bool {
        if let Kind::Name { id, .. } = self.kind(node) {
            if let Some(found) = self.lookup(self.key(node)) {
                return found.series || self.frames[self.top()].declared_series.contains(id);
            }
            return data::lib_entries().contains_key(id.as_str());
        }
        self.cached_lib_name(node).is_some()
    }

    /// Walk a comprehension so nothing under it is left untyped (`_e_listcomp`).
    fn e_comprehension(&mut self, node: NodeId) -> R<Ty> {
        let generators = match self.kind(node) {
            Kind::ListComp { generators, .. }
            | Kind::SetComp { generators, .. }
            | Kind::GeneratorExp { generators, .. }
            | Kind::DictComp { generators, .. } => generators.clone(),
            _ => Vec::new(),
        };
        for generator in generators {
            let Kind::Comprehension { target, iter, ifs, .. } = self.kind(generator).clone() else {
                continue;
            };
            let iter_ty = self.expr(iter)?;
            let element = self.element_type(iter, &iter_ty);
            self.store(target, &element, node, false, None, SERIES, false, false)?;
            for condition in ifs {
                self.expr(condition)?;
            }
        }
        match self.kind(node).clone() {
            Kind::DictComp { key, value, .. } => {
                self.expr(key)?;
                if let Some(value) = value {
                    self.expr(value)?;
                }
            }
            Kind::ListComp { elt, .. }
            | Kind::SetComp { elt, .. }
            | Kind::GeneratorExp { elt, .. } => {
                self.expr(elt)?;
            }
            _ => {}
        }
        Ok(OBJECT.into())
    }

    fn e_call(&mut self, node: NodeId) -> R<Ty> {
        let Some((func, args, keywords)) = facts::call_parts(self.ast, node) else {
            return Ok(UNKNOWN.into());
        };
        let (args, keywords) = (args.to_vec(), keywords.to_vec());
        if let Some(nid) = self.nid(node) {
            self.call_q.remove(&nid);
        }
        for arg in args {
            self.expr(arg)?;
        }
        for keyword in keywords {
            let value = facts::keyword_parts(self.ast, keyword).1;
            self.expr(value)?;
        }
        match self.lib_name(func) {
            None => {
                self.expr(func)?;
                self.user_call(node).map(Ty::from)
            }
            Some(callee) => self.lib_call(node, &callee).map(Ty::from),
        }
    }

    /// The registry key a lib reference resolves to (`_lib_name`).
    pub(super) fn lib_name(&mut self, node: NodeId) -> Option<Rc<str>> {
        if let Some(cached) = self.lib_names.get(&node) {
            return cached.clone();
        }
        let name = self.resolve_lib_name(node);
        self.lib_names.insert(node, name.clone());
        name
    }

    /// `_lib_name` without its memo, for a reader that cannot write it.
    pub(super) fn cached_lib_name(&self, node: NodeId) -> Option<Rc<str>> {
        match self.lib_names.get(&node) {
            Some(cached) => cached.clone(),
            None => self.resolve_lib_name(node),
        }
    }

    fn resolve_lib_name(&self, node: NodeId) -> Option<Rc<str>> {
        if !self.lib_aliases.contains(self.chain_head(node)?) {
            return None;
        }
        let dotted = self.dotted(node)?;
        dotted.split_once('.').map(|(_, rest)| rest.into())
    }

    /// The name a chain of attributes hangs off, `None` for any other expression.
    fn chain_head(&self, node: NodeId) -> Option<&str> {
        let mut current = node;
        while let Kind::Attribute { value, .. } = self.kind(current) {
            current = *value;
        }
        facts::name_id(self.ast, current)
    }

    /// The class the dotted spelling of an expression names (`_class_named` of its
    /// parts); a chain hanging off a variable names none.
    fn class_spelled(&mut self, node: NodeId) -> R<Option<String>> {
        let Some(head) = self.chain_head(node) else { return Ok(None) };
        if self.lookup(head).is_some() {
            return Ok(None);
        }
        let spelled = self.dotted(node).unwrap_or_default();
        let parts: Vec<String> = spelled.split('.').map(str::to_string).collect();
        self.class_named(&parts, node)
    }
}
