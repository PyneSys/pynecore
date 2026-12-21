//! Calls into the lib registry: their shape, their type through the measured
//! override forms, and the overload pins and implicit conversions they decide.

use std::rc::Rc;

use indexmap::IndexMap;
use pyne_ast::{Kind, NodeId, Unsupported};

use super::facts::{
    self, HLINE, WIDEN_HARMLESS, bound_arg, call_arity, fits, holds_na, keyword_parts, no_fit_check,
};
use super::maps::{HashSet, OrderedMap};
use super::ty::Ty;
use super::{Engine, R, Undecided};
use crate::data::{self, LibEntry};
use crate::pine_qualifier::{SERIES, SERIES_LENGTH_KEYWORD, WINDOW_CALLS, window_length};
use crate::pine_type_rules::{
    BOOL, CONTAINER_NA_WIDENS, CallRule, FIT_REQUIRED, FLOAT, INT, ImplSig, NUMERIC, OBJECT,
    PIN_ANY, SCALARS, STR, TYPELESS, UNCHECKED, UNKNOWN, VOID, WIDEN_ARRAY_NA, WIDEN_BOOL,
    WIDEN_BOOL_NA, WIDEN_FLOAT, WIDEN_MAP_NA, WIDEN_NA_TEXT, WIDEN_NUMBER_NA, WIDEN_STRING_NA,
    array_of, class_of, default_fit, element_of, get_ty, has_twin, indexed_pin, is_array, is_map,
    is_matrix, is_na_text_param, is_na_widen, is_not_pine_string, is_unsettled, join, key_of,
    lib_type_override, matrix_of, object_ty, overload_binding, overload_candidates,
    overload_choice, overload_result, override_param_names, pin_chars, pin_for, pin_index,
    pine_choice, pine_keyword_choice, qualifier_choice, render_ty, resolve_pin, set_na_class,
    set_pin, set_pins, set_widen, shape_conflict, tuple_of, value_chars, value_of, value_rival,
};
use crate::pine_type_table::{CallSite, Diag, Unknown};

/// Constructors whose element type comes from the values they are built from
/// (`_CONSTRUCTOR_ELEMENTS`); empty is every positional argument.
fn constructor_elements(callee: &str) -> Option<&'static [usize]> {
    match callee {
        "array.new" => Some(&[1]),
        "matrix.new" => Some(&[2]),
        "array.from_items" => Some(&[]),
        _ => None,
    }
}

/// Constructors that fill the container they build with one value (`_FILL_POSITIONS`).
fn fill_positions(callee: &str) -> Option<&'static [usize]> {
    match callee {
        "array.new" | "array.new_float" | "array.new_int" | "array.new_bool" => Some(&[1]),
        "matrix.new" => Some(&[2]),
        _ => None,
    }
}

/// The map calls that look a key up (`_MAP_KEY_LOOKUPS`).
const MAP_KEY_LOOKUPS: &[&str] = &["map.get", "map.contains", "map.remove"];

/// The history kind of an array, a matrix or a map, kept as closed-bar copies: the
/// pin of an `inline_series` call site over one, and the instance-vector entry of a
/// declared series parameter that is one in some contexts only (`_COLLECTION_HISTORY`).
pub(super) const COLLECTION_HISTORY: &str = "collection";

/// The shape-reading override forms, in `_SHAPE_FORMS`' order.
const SHAPE_FORMS: &[&str] = &[
    "array_of_map_keys",
    "array_of_map_values",
    "array_of_elem",
    "array_of_arg",
    "matrix_of_arg",
    "map_key",
    "map_value",
    "elem",
    "same_array",
    "same_matrix",
    "same_map",
];

fn shape_form(form: &str, ty: &str) -> String {
    match form {
        "array_of_map_keys" => array_of(key_of(ty)),
        "array_of_map_values" => array_of(value_of(ty)),
        "array_of_elem" => array_of(element_of(ty)),
        "array_of_arg" => array_of(ty),
        "matrix_of_arg" => matrix_of(ty),
        "map_key" => key_of(ty).to_string(),
        "map_value" => value_of(ty).to_string(),
        "elem" => element_of(ty).to_string(),
        "same_array" => if is_array(ty) { ty } else { UNKNOWN }.to_string(),
        "same_matrix" => if is_matrix(ty) { ty } else { UNKNOWN }.to_string(),
        _ => if is_map(ty) { ty } else { UNKNOWN }.to_string(),
    }
}

/// Whether a text is a non-empty run of decimal digits (`str.isdigit`, ASCII).
fn is_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

/// Whether an overload implementation can take this many positional arguments
/// (`_arity_fits`).
pub(super) fn arity_fits(entry: &LibEntry, argc: i64) -> bool {
    if entry.vararg {
        return true;
    }
    let params = entry.params.as_ref().map_or(0, Vec::len) as i64;
    let required = params - entry.defaults;
    if entry.kwarg {
        return required <= argc;
    }
    required <= argc && argc <= params
}

/// Whether a lib implementation has a parameter for every keyword of a call
/// (`_takes_keywords`).
fn takes_keywords(entry: &LibEntry, keywords: &[Option<&str>]) -> bool {
    if entry.kwarg {
        return true;
    }
    let names = entry.names.as_deref().unwrap_or(&[]);
    keywords.iter().all(|keyword| keyword.is_none_or(|name| names.iter().any(|n| n == name)))
}

/// The parameter of a lib implementation a call fills both ways (`_bound_twice`).
fn bound_twice<'a>(
    entry: &LibEntry,
    filled: usize,
    keywords: &[Option<&'a str>],
) -> Option<&'a str> {
    let names = entry.names.as_deref().unwrap_or(&[]);
    let taken = &names[..filled.min(names.len())];
    keywords.iter().flatten().copied().find(|name| taken.iter().any(|n| n == name))
}

/// Whether a lib parameter may take an argument (`_lib_param_takes`).
fn lib_param_takes(declared: &str, passed: &str) -> bool {
    if no_fit_check(passed) {
        return true;
    }
    if SCALARS.contains(&declared) {
        return fits(declared, passed);
    }
    if declared.starts_with("o:") {
        return !SCALARS.contains(&passed);
    }
    true
}

/// One registry implementation, as the static selection reads it (`_lib_impl_sig`):
/// what the collector measured on a dispatching group's, the default types read
/// otherwise.
///
/// :param slot: Its position in the group's registration order, -1 for none
/// :param size: How many implementations the group registers, -1 for unknown
pub(super) fn lib_impl_sig(entry: &LibEntry, slot: i64, size: i64) -> ImplSig {
    let params: Vec<String> = entry.params.clone().unwrap_or_default();
    let required = (params.len() as i64 - entry.defaults).max(0) as usize;
    let fits = match &entry.fits {
        Some(fits) => fits.clone(),
        None => {
            let none_ok = entry
                .default_none_ok
                .clone()
                .filter(|flags| !flags.is_empty())
                .unwrap_or_else(|| vec![false; entry.default_ty.len()]);
            let mut fits: String = std::iter::repeat_n(FIT_REQUIRED, required).collect();
            for ((declared, ty), takes_none) in
                params.iter().skip(required).zip(&entry.default_ty).zip(none_ok)
            {
                fits.push(default_fit(declared, Some(ty), takes_none));
            }
            fits
        }
    };
    ImplSig {
        params,
        required,
        open_ended: entry.vararg,
        ret: entry.ret.clone().unwrap_or_else(|| UNKNOWN.to_string()),
        fits,
        names: entry.names.clone().unwrap_or_default(),
        bare: String::new(),
        slot,
        accepts: entry.accepts.clone(),
        wide_fits: entry.wide_fits.clone().unwrap_or_default(),
        kwarg: entry.kwarg,
        size,
        quals: String::new(),
    }
}

/// Every implementation of a registry group, in registration order, each with its
/// registration index (`_lib_impl_sigs`).
fn lib_impl_sigs(entry: &LibEntry) -> Vec<ImplSig> {
    let size = i64::try_from(entry.impls.len()).unwrap_or(-1);
    entry
        .impls
        .iter()
        .enumerate()
        .map(|(slot, imp)| lib_impl_sig(imp, i64::try_from(slot).unwrap_or(-1), size))
        .collect()
}

/// Whether a call site's value dispatch runs the implementation its pin selects
/// (`_settled`): both readings leave one and the same candidate, an int-typed value
/// read as one that may hold a float.
pub(super) fn settled(impls: Option<&[ImplSig]>, pin: Option<&str>, shapes: &[String]) -> bool {
    let Some(pin) = pin else { return true };
    let Some(impls) = impls else { return false };
    let Some(pinned) = overload_candidates(impls, pin, shapes) else { return false };
    let values = value_chars(shapes).replace(INT, &PIN_ANY.to_string());
    pinned.len() == 1 && overload_candidates(impls, &values, shapes) == Some(pinned)
}

/// The implementation a call site's pin has to name by its index, by its index in
/// `impls` (`_pine_index`): Pine's static selection (`pine_choice`), where the selection
/// the pin without an index or the values make does not settle on it and does once the
/// implementations only the values can make it run are out of the way (`value_rival`).
pub(super) fn pine_index(
    impls: &[ImplSig],
    shapes: &[String],
    pin: Option<&str>,
    by_name: bool,
) -> Option<usize> {
    let position = pine_choice(impls, shapes)?;
    if impls[position].slot < 0 {
        return None;
    }
    let chars = match pin {
        Some(pin) => pin.to_string(),
        None => value_chars(shapes),
    };
    if selected(impls, &chars, shapes) == Some(vec![position]) {
        return None;
    }
    let kept: Vec<usize> = (0..impls.len())
        .filter(|&index| index == position || !value_rival(&impls[index], shapes, by_name))
        .collect();
    if kept.len() == impls.len() {
        return None;
    }
    let kept_impls: Vec<ImplSig> = kept.iter().map(|&index| impls[index].clone()).collect();
    // With its numeric rivals out of the way, a call by name reads its numbers by
    // their types, as the index makes the runtime do
    let kept_chars = if by_name { pin_chars(shapes) } else { chars };
    let at = kept.iter().position(|&index| index == position)?;
    (selected(&kept_impls, &kept_chars, shapes) == Some(vec![at])).then_some(position)
}

/// The one implementation a positional call to an overload group runs, from the static
/// types, by its index in `impls` (`_group_choice`), and whether the call's value
/// dispatch runs it too (`settled`): none where an argument's type is unknown
/// (`is_unsettled`); else Pine's where the pin's characters or the values run another
/// (`pine_index`), the selector's for the types (`resolve_pin`), Pine's
/// (`pine_choice`), and the one the selection reads off the types (`selected`); an
/// implementation declaring another class at an object argument the pin has a wildcard
/// for is no answer (`takes_wild_classes`).
pub(super) fn group_choice(
    impls: &[ImplSig],
    shapes: &[String],
    by_name: bool,
    kw_shapes: Option<&IndexMap<String, String>>,
) -> (Option<usize>, bool) {
    if shapes.iter().any(|shape| is_unsettled(shape)) {
        return (None, true);
    }
    if let Some(kw_shapes) = kw_shapes.filter(|kw_shapes| !kw_shapes.is_empty()) {
        return keyword_choice(impls, shapes, kw_shapes);
    }
    let pin = if by_name { None } else { pin_for(shapes) };
    if let Some(index) = pine_index(impls, shapes, pin.as_deref(), by_name) {
        return (Some(index), false);
    }
    let settled = settled(Some(impls), pin.as_deref(), shapes);
    let chars = pin_chars(shapes);
    if let Some(index) = resolve_pin(impls, &chars)
        && takes_wild_classes(&impls[index], shapes)
    {
        return (Some(index), settled);
    }
    let position = pine_choice(impls, shapes).or_else(|| match selected(impls, &chars, shapes) {
        Some(found) if found.len() == 1 => Some(found[0]),
        _ => None,
    });
    match position {
        Some(index) if impls[index].slot >= 0 && takes_wild_classes(&impls[index], shapes) => {
            (Some(index), settled)
        }
        _ => (None, true),
    }
}

/// Whether an implementation declares the class of every object argument its pin cannot
/// witness (`_takes_wild_classes`): a UDT or enum argument is a wildcard to the pin, so a
/// selection read from the characters never sees its class, and the runtime binds an
/// indexed pin without checking the arguments. A parameter without an annotation takes
/// every value.
fn takes_wild_classes(imp: &ImplSig, shapes: &[String]) -> bool {
    pin_chars(shapes).chars().zip(shapes).enumerate().all(|(position, (char, shape))| {
        char != PIN_ANY
            || class_of(shape).is_none()
            || position >= imp.params.len()
            || imp.params[position] == *shape
            || imp.bare.as_bytes().get(position) == Some(&b'1')
    })
}

/// The one implementation a call with keyword arguments runs, from the static types
/// (`_keyword_choice`), and whether the value dispatch runs it too: none where an
/// argument's type is unknown; else Pine's (`pine_keyword_choice`), each keyword under
/// the name the dispatcher hands it to, else the exact pass's (`keyword_value_choice`).
fn keyword_choice(
    impls: &[ImplSig],
    shapes: &[String],
    kw_shapes: &IndexMap<String, String>,
) -> (Option<usize>, bool) {
    if kw_shapes.values().any(|shape| is_unsettled(shape)) {
        return (None, true);
    }
    let by_values = keyword_value_choice(impls, shapes, kw_shapes);
    let bound = runtime_keywords(impls, kw_shapes);
    let chosen = pine_keyword_choice(impls, shapes, &bound).or(by_values);
    match chosen {
        Some(index) if impls[index].slot >= 0 => (Some(index), chosen == by_values),
        _ => (None, true),
    }
}

/// Each keyword argument's type under the name the dispatcher hands it to
/// (`runtime_keyword`), in call order.
fn runtime_keywords<T: Clone>(
    impls: &[ImplSig],
    kw_shapes: &IndexMap<String, T>,
) -> Vec<(String, T)> {
    let declares =
        |known: &str| impls.iter().any(|imp| imp.names.iter().any(|named| named == known));
    kw_shapes
        .iter()
        .map(|(name, ty)| (facts::runtime_keyword(name, declares), ty.clone()))
        .collect()
}

/// The implementation the selector's exact pass settles on for a call with keyword
/// arguments read as values (`_choice`, its keyword branch).
fn keyword_value_choice(
    impls: &[ImplSig],
    shapes: &[String],
    kw_shapes: &IndexMap<String, String>,
) -> Option<usize> {
    let kw_types = runtime_keywords(impls, kw_shapes);
    let chars = value_chars(shapes);
    let kw_chars: Vec<(String, String)> = kw_types
        .iter()
        .map(|(name, ty)| (name.clone(), value_chars(std::slice::from_ref(ty))))
        .collect();
    overload_binding(impls, &chars, shapes, &kw_chars, &kw_types)
}

/// The implementations a positional call can run, by index (`_selected`): the one the
/// exact pass settles on, else the candidates.
pub(super) fn selected(impls: &[ImplSig], chars: &str, shapes: &[String]) -> Option<Vec<usize>> {
    match overload_choice(impls, chars, shapes) {
        Some(index) => Some(vec![index]),
        None => overload_candidates(impls, chars, shapes),
    }
}

impl Engine<'_, '_> {
    /// Type a call to a lib name and record its call site (`_lib_call`).
    pub(super) fn lib_call(&mut self, node: NodeId, callee: &str) -> R<String> {
        let argc = call_arity(self.ast, node);
        let entry = data::lib_entries().get(callee);
        if entry.is_none() && lib_type_override(callee).is_none() {
            if data::lib_namespaces().contains(callee) {
                self.node_diag(
                    &pynecore_codes::TYPE_LIB_NAMESPACE_CALL,
                    &[callee],
                    node,
                    "unknown-lib",
                    callee,
                    &format!("call a name in '{callee}'"),
                );
            } else {
                self.node_diag(
                    &pynecore_codes::TYPE_NOT_LIB_NAME,
                    &[callee],
                    node,
                    "unknown-lib",
                    callee,
                    "call a lib name that exists",
                );
            }
        }
        let (line, col) = (self.line(node), self.col(node));
        if let Some(entry) = entry
            && argc.is_some()
            && !self.lib_call_fits(callee, entry, node, None)?
        {
            self.calls.push(CallSite {
                callee: callee.to_string(),
                line,
                col,
                argc,
                ty: UNKNOWN.to_string(),
                pin: None,
            });
            return Ok(UNKNOWN.to_string());
        }
        // Only a group that dispatches has implementations to select among: the
        // others spell the types of one function, which every context runs
        let dispatches = data::dispatchers().contains(callee);
        let impls = entry
            .filter(|entry| dispatches && entry.kind == "overloads")
            .map(|entry| self.lib_impls(callee, entry));
        let pin = self.pin(node, dispatches, impls.as_ref().map(|impls| &impls[..]))?;
        let (_, args, keywords) = facts::call_parts(self.ast, node).expect("a call");
        let (args, keywords) = (args.to_vec(), keywords.to_vec());
        let ty = self.lib_call_type(callee, &args, &keywords, argc, pin.as_deref())?;
        self.calls.push(CallSite {
            callee: callee.to_string(),
            line,
            col,
            argc,
            ty: ty.clone(),
            pin: pin.clone(),
        });
        if self.qualify_windows && WINDOW_CALLS.contains(&callee) {
            self.record_window(node, callee);
        }
        if let Some(entry) = entry {
            self.record_lib_na_args(callee, entry, &args, &keywords)?;
        }
        if let Some(positions) = fill_positions(callee)
            && (is_array(&ty) || is_matrix(&ty))
            && let Some(fill) = facts::na_widen(element_of(&ty))
            && (fill == WIDEN_NUMBER_NA || fill == WIDEN_BOOL_NA)
        {
            for arg in self.element_args(callee, node, positions) {
                if self.ty_of(arg) == TYPELESS {
                    self.record_widen(arg, Some(fill.clone()))?;
                }
            }
        }
        Ok(ty)
    }

    /// [`lib_impl_sigs`] of one group, worked out once.
    fn lib_impls(&mut self, callee: &str, entry: &LibEntry) -> Rc<Vec<ImplSig>> {
        if let Some(known) = self.lib_impls.get(callee) {
            return known.clone();
        }
        let impls = Rc::new(lib_impl_sigs(entry));
        self.lib_impls.insert(callee.to_string(), impls.clone());
        impls
    }

    /// Mark the typeless `na` literals a lib call passes to its string parameters
    /// (`_record_lib_na_args`).
    pub(super) fn record_lib_na_args(
        &mut self,
        callee: &str,
        entry: &LibEntry,
        args: &[NodeId],
        keywords: &[NodeId],
    ) -> R<()> {
        let typeless = |arg: NodeId| self.ty_of(arg) == TYPELESS;
        let values = keywords.iter().map(|&keyword| keyword_parts(self.ast, keyword).1);
        if !args.iter().copied().chain(values).any(typeless) {
            return Ok(());
        }
        for (name, declared, arg) in self.lib_bound_args(callee, entry, args, keywords) {
            if self.ty_of(arg) != TYPELESS {
                continue;
            }
            match name {
                Some(name) if is_na_text_param(callee, &name) => {
                    self.record_widen(arg, Some(WIDEN_NA_TEXT.to_string()))?;
                }
                name if declared == STR
                    && !name.as_deref().is_some_and(|name| is_not_pine_string(callee, name)) =>
                {
                    self.record_widen(arg, Some(WIDEN_STRING_NA.to_string()))?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Bind a lib call's arguments to the callee's parameters (`_lib_bound_args`).
    fn lib_bound_args(
        &self,
        callee: &str,
        entry: &LibEntry,
        args: &[NodeId],
        keywords: &[NodeId],
    ) -> Vec<(Option<String>, String, NodeId)> {
        let positional: Vec<NodeId> =
            args.iter().copied().filter(|&arg| !facts::is_starred(self.ast, arg)).collect();
        if positional.len() != args.len() {
            return Vec::new();
        }
        let impls: Vec<&LibEntry> =
            match entry.kind.as_str() {
                "function" => vec![entry],
                "overloads" => {
                    let argc = (positional.len() + keywords.len()) as i64;
                    entry
                        .impls
                        .iter()
                        .filter(|imp| {
                            arity_fits(imp, argc)
                                && imp.params.as_deref().unwrap_or(&[]).iter().zip(&positional).all(
                                    |(declared, &arg)| lib_param_takes(declared, &self.ty_of(arg)),
                                )
                        })
                        .collect()
                }
                _ => return Vec::new(),
            };
        let mut bound = Vec::new();
        for (index, &arg) in positional.iter().enumerate() {
            if callee == "fill" || callee == "alertcondition" {
                let name = if callee == "fill" {
                    self.fill_arg_name(&positional, index)
                } else {
                    ["condition", "title", "message"].get(index).map(|name| name.to_string())
                };
                bound.push((name, UNKNOWN.to_string(), arg));
                continue;
            }
            let mut seen: Vec<(String, String)> = Vec::new();
            for imp in &impls {
                let names = imp.names.as_deref().unwrap_or(&[]);
                let params = imp.params.as_deref().unwrap_or(&[]);
                if index < names.len() {
                    let pair =
                        (names[index].clone(), params.get(index).cloned().unwrap_or_default());
                    if !seen.contains(&pair) {
                        seen.push(pair);
                    }
                }
            }
            if seen.len() == 1 {
                let (name, declared) = seen.remove(0);
                bound.push((Some(name), declared, arg));
            } else {
                bound.push((None, UNKNOWN.to_string(), arg));
            }
        }
        for &keyword in keywords {
            let (name, value) = keyword_parts(self.ast, keyword);
            let mut seen: Vec<String> = Vec::new();
            if let Some(name) = name {
                for imp in &impls {
                    let names = imp.names.as_deref().unwrap_or(&[]);
                    if let Some(at) = names.iter().position(|known| known == name) {
                        let declared = imp.params.as_deref().unwrap_or(&[]).get(at).cloned();
                        let declared = declared.unwrap_or_default();
                        if !seen.contains(&declared) {
                            seen.push(declared);
                        }
                    }
                }
            }
            let declared = if seen.len() == 1 { seen.remove(0) } else { UNKNOWN.to_string() };
            bound.push((name.map(str::to_string), declared, value));
        }
        bound
    }

    /// The parameter a positional `fill` argument binds to (`_fill_arg_name`).
    fn fill_arg_name(&self, positional: &[NodeId], index: usize) -> Option<String> {
        let first = positional.first().map_or(VOID.into(), |&arg| self.ty_of(arg));
        if first == HLINE {
            return (index == 3).then(|| "title".to_string());
        }
        let third = positional.get(2).map_or(VOID.into(), |&arg| self.ty_of(arg));

        let gradient = if third == TYPELESS && positional.len() > 4 {
            let fifth = self.ty_of(positional[4]);
            if fifth != TYPELESS && no_fit_check(&fifth) {
                return None;
            }
            fifth != BOOL
        } else if third == UNKNOWN || third == UNCHECKED || third == OBJECT {
            return None;
        } else {
            NUMERIC.contains(&third.as_str())
        };
        if gradient && no_fit_check(&first) {
            return None;
        }
        (index == if gradient { 6 } else { 3 }).then(|| "title".to_string())
    }

    /// Record whether a window call's length is series in the running context
    /// (`_record_window`).
    fn record_window(&mut self, node: NodeId, callee: &str) {
        let Some((_, _, keywords)) = facts::call_parts(self.ast, node) else { return };
        if keywords
            .iter()
            .any(|&keyword| keyword_parts(self.ast, keyword).0 == Some(SERIES_LENGTH_KEYWORD))
        {
            return;
        }
        let length = window_length(self.ast, callee, node);
        let (Some(length), Some(nid)) = (length, self.nid(node)) else { return };
        let series = self.qual(length) == SERIES;
        let context = self.context();
        self.series_len.entry(nid).or_default().insert(context, series);
        self.window_nodes.insert(nid, node);
    }

    /// Whether a lib call has the shape and the argument types its callee takes
    /// (`_lib_call_fits`).
    pub(super) fn lib_call_fits(
        &mut self,
        callee: &str,
        entry: &LibEntry,
        node: NodeId,
        args: Option<&[NodeId]>,
    ) -> R<bool> {
        let (_, own_args, keywords) = facts::call_parts(self.ast, node).expect("a call");
        let positional_args: Vec<NodeId> = args.unwrap_or(own_args).to_vec();
        let keywords = keywords.to_vec();
        let impls: &[LibEntry] = match entry.kind.as_str() {
            "overloads" => &entry.impls,
            "function" => std::slice::from_ref(entry),
            "value"
                if entry.ty.as_deref().is_some_and(|ty| SCALARS.contains(&ty))
                    && !entry.callable =>
            {
                self.node_diag(
                    &pynecore_codes::TYPE_LIB_VALUE_CALL,
                    &[callee],
                    node,
                    "unknown-lib",
                    callee,
                    &format!("read '{callee}' without calling it"),
                );
                return Ok(false);
            }
            _ => return Ok(true),
        };
        let argc = (positional_args.len() + keywords.len()) as i64;
        if !impls.iter().any(|imp| arity_fits(imp, argc)) {
            let mut counts: Vec<i64> = impls
                .iter()
                .map(|imp| imp.params.as_ref().map_or(0, Vec::len) as i64 - imp.defaults)
                .collect();
            counts.sort();
            let least = counts.first().copied().unwrap_or(0);
            self.bad_call(
                node,
                callee,
                &pynecore_codes::CALL_TOO_FEW_ARGUMENTS,
                &[callee, &argc.to_string(), &least.to_string()],
            );
            return Ok(false);
        }
        for &keyword in &keywords {
            let name = keyword_parts(self.ast, keyword).0;
            let taken = impls.iter().any(|imp| {
                name.is_some_and(|name| {
                    imp.names.as_deref().unwrap_or(&[]).iter().any(|n| n == name)
                }) || imp.kwarg
            });
            if !taken {
                let spelled = name.unwrap_or("None").to_string();
                self.bad_call(
                    node,
                    callee,
                    &pynecore_codes::CALL_UNKNOWN_PARAMETER,
                    &[callee, &spelled],
                );
                return Ok(false);
            }
        }
        let starred =
            positional_args.iter().any(|&arg| matches!(self.ast.kind(arg), Kind::Starred { .. }));
        if !starred {
            // A keyword may not name a parameter a positional argument fills
            // already. A group is wrong only where every implementation the
            // call could reach binds one twice
            let spelled: Vec<Option<&str>> =
                keywords.iter().map(|&keyword| keyword_parts(self.ast, keyword).0).collect();
            let twice: Vec<Option<&str>> = impls
                .iter()
                .filter(|imp| arity_fits(imp, argc) && takes_keywords(imp, &spelled))
                .map(|imp| bound_twice(imp, positional_args.len(), &spelled))
                .collect();
            if let Some(Some(name)) = twice.first()
                && twice.iter().all(Option::is_some)
            {
                let name = name.to_string();
                self.bad_call(node, callee, &pynecore_codes::CALL_ARGUMENT_TWICE, &[&name, callee]);
                return Ok(false);
            }
        }
        if entry.kind != "function" {
            return Ok(true);
        }
        let params = entry.params.as_deref().unwrap_or(&[]);
        let names = entry.names.as_deref().unwrap_or(&[]);
        // The position of each argument's parameter, and the argument
        let mut given: Vec<(usize, NodeId)> =
            positional_args.iter().copied().take(params.len()).enumerate().collect();
        for &keyword in &keywords {
            let (name, value) = keyword_parts(self.ast, keyword);
            if let Some(name) = name
                && let Some(at) = names.iter().position(|known| known == name)
            {
                given.push((at, value));
            }
        }
        for (at, arg) in given {
            let declared = params[at].as_str();
            if !SCALARS.contains(&declared) {
                continue;
            }
            let passed = get_ty(self.ast, arg).to_string();
            if declared == BOOL {
                // A number goes into a bool parameter by Pine's tolerant
                // float-to-bool rule; the lib function itself tests the value with
                // Python's truthiness, which takes a nan for true
                let numeric = NUMERIC.contains(&passed.as_str());
                let kind = if numeric { WIDEN_BOOL } else { WIDEN_HARMLESS };
                self.record_widen(arg, Some(kind.to_string()))?;
                if numeric {
                    continue;
                }
            }
            if no_fit_check(&passed) || fits(declared, &passed) {
                continue;
            }
            let pname = names.get(at).cloned().unwrap_or_else(|| at.to_string());
            self.bad_call(
                node,
                callee,
                &pynecore_codes::CALL_ARGUMENT_TYPE,
                &[callee, &render_ty(declared), &pname, &render_ty(&passed)],
            );
            return Ok(false);
        }
        Ok(true)
    }

    /// The overload pin this call site justifies in the running context (`_pin`);
    /// `impls` are the group's implementations, where the static selection reads them.
    pub(super) fn pin(
        &mut self,
        node: NodeId,
        is_group: bool,
        impls: Option<&[ImplSig]>,
    ) -> R<Option<String>> {
        let mut pin = None;
        let mut shapes: Vec<String> = Vec::new();
        if let Some((_, args, keywords)) = facts::call_parts(self.ast, node)
            && is_group
            && let Some(kw_shapes) = self.keyword_shapes(keywords)
            && !args.iter().any(|&arg| facts::is_starred(self.ast, arg))
        {
            shapes = args.iter().map(|&arg| self.ty_of(arg).to_string()).collect();
            if let Some(impls) = impls {
                let quals: Vec<u8> = args.iter().map(|&arg| self.qual(arg)).collect();
                let kw_quals = self.keyword_quals(keywords);
                return self.decided_pin(
                    node,
                    impls,
                    &shapes,
                    false,
                    Some(&kw_shapes),
                    Some((&quals, &kw_quals)),
                );
            }
            if kw_shapes.is_empty() {
                pin = pin_for(&shapes);
            }
        }
        let settled = settled(impls, pin.as_deref(), &shapes);
        self.record_pin(node, pin, true, settled)
    }

    /// Stamp the pin of a call to an overload group the static selection reads
    /// (`_decided_pin`): the index of the implementation its static types decide
    /// (`group_choice`), keyword arguments included; in a group whose implementations
    /// differ by a qualifier marker, a call's the one its arguments'
    /// qualifiers (`quals`) select (`qualifier_choice`); a choice with an
    /// indistinguishable twin (`has_twin`) is none; or no pin and a report
    /// (`report_undecided`).
    pub(super) fn decided_pin(
        &mut self,
        node: NodeId,
        impls: &[ImplSig],
        shapes: &[String],
        by_name: bool,
        kw_shapes: Option<&IndexMap<String, String>>,
        quals: Option<(&[u8], &IndexMap<String, u8>)>,
    ) -> R<Option<String>> {
        let (mut chosen, mut settled) = group_choice(impls, shapes, by_name, kw_shapes);
        let empty = IndexMap::new();
        let kw_shapes_or = kw_shapes.unwrap_or(&empty);
        if let Some((quals, kw_quals)) = quals
            && !shapes.iter().any(|shape| is_unsettled(shape))
            && !kw_shapes_or.values().any(|shape| is_unsettled(shape))
            && let Some(position) = qualifier_choice(
                impls,
                shapes,
                quals,
                &runtime_keywords(impls, kw_shapes_or),
                &runtime_keywords(impls, kw_quals),
            )
            && impls[position].slot >= 0
            && chosen != Some(position)
        {
            (chosen, settled) = (Some(position), false);
        }
        if let Some(index) = chosen
            && has_twin(impls, index)
        {
            chosen = None;
        }
        if let Some(nid) = self.nid(node) {
            // An argument of a missing library leaves the call undecided without a
            // report: the library is reported at its import
            let unchecked = shapes.iter().any(|shape| shape == UNCHECKED)
                || kw_shapes_or.values().any(|shape| shape == UNCHECKED);
            let verdict = match chosen {
                Some(_) => None,
                None if unchecked => None,
                None => Some(match shapes.iter().position(|shape| is_unsettled(shape)) {
                    Some(position) => Undecided::Position(position as i64 + 1),
                    None => kw_shapes
                        .and_then(|kw_shapes| {
                            kw_shapes.iter().find(|(_, shape)| is_unsettled(shape))
                        })
                        .map_or(Undecided::Position(0), |(name, _)| {
                            Undecided::Keyword(name.clone())
                        }),
                }),
            };
            let context = self.context();
            self.undecided
                .entry(nid)
                .or_insert_with(|| (node, OrderedMap::default()))
                .1
                .insert(context, verdict);
        }
        match chosen {
            Some(index) => {
                let indexed = indexed_pin(shapes, impls[index].slot);
                self.record_pin(node, Some(indexed), true, settled)
            }
            None => self.record_pin(node, None, true, true),
        }
    }

    /// Report the positional overload calls whose static types do not decide the
    /// implementation (`_report_undecided`): the first argument of unknown type of any
    /// context, else that the known types do not decide; a bad call is reported already.
    pub(super) fn report_undecided(&mut self) -> R<()> {
        for (node, verdicts) in self.undecided.clone().into_values() {
            let found: Vec<Undecided> = verdicts.values().flatten().cloned().collect();
            if found.is_empty() || self.bad_calls.contains(&node) {
                continue;
            }
            let name = self.overload_callee(node)?;
            let origin = self.unknown("undecided-overload", node, &name);
            let positional = found
                .iter()
                .filter_map(|verdict| match verdict {
                    Undecided::Position(position) if *position > 0 => Some(*position),
                    _ => None,
                })
                .min();
            let keyword = found
                .iter()
                .filter_map(|verdict| match verdict {
                    Undecided::Keyword(name) => Some(name.as_str()),
                    Undecided::Position(_) => None,
                })
                .min();
            let argument = positional
                .map(|position| position.to_string())
                .or_else(|| keyword.map(|keyword| format!("`{keyword}`")));
            match argument {
                Some(argument) => self.diag(
                    &pynecore_codes::OVERLOAD_ARGUMENT_UNKNOWN,
                    &[&argument, &name],
                    node,
                    Some(origin),
                    "give the argument a known type",
                ),
                None => self.diag(
                    &pynecore_codes::OVERLOAD_NOT_DECIDED,
                    &[&name],
                    node,
                    Some(origin),
                    "pass arguments whose types name one overload",
                ),
            }
        }
        Ok(())
    }

    /// The overload group a call reaches, as the call spells it (`_overload_callee`):
    /// the method of a `method_call`, the callee of any other call.
    fn overload_callee(&self, node: NodeId) -> R<String> {
        let (func, args, _) = facts::call_parts(self.ast, node).expect("a call");
        let mut callee = func;
        if self.dotted(func).as_deref() == Some("method_call") && !args.is_empty() {
            if let Some(text) = facts::str_constant(self.ast, args[0]) {
                return Ok(text.to_string());
            }
            callee = args[0];
        }
        self.spelled(callee)
    }

    /// The pin of an `inline_series` call site in the running context
    /// (`_history_pin`): [`COLLECTION_HISTORY`] when its expression is an array, a
    /// matrix or a map, whose history the site's factory keeps as closed-bar copies.
    pub(super) fn history_pin(&mut self, node: NodeId) -> R<Option<String>> {
        let ty = match facts::call_parts(self.ast, node) {
            Some((_, args, _)) if !args.is_empty() => self.ty_of(args[0]),
            _ => UNKNOWN.into(),
        };
        let collection = is_array(&ty) || is_matrix(&ty) || is_map(&ty);
        self.record_pin(node, collection.then(|| COLLECTION_HISTORY.to_string()), false, false)
    }

    /// Merge this context's verdict into the node's pin and stamp both forms
    /// (`_record_pin`); `diagnose` keeps the site for `report_context_pins`, with
    /// `settled` (`_settled`) for this context.
    pub(super) fn record_pin(
        &mut self,
        node: NodeId,
        pin: Option<String>,
        diagnose: bool,
        settled: bool,
    ) -> R<Option<String>> {
        let Some(nid) = self.nid(node) else {
            set_pin(self.ast, node, pin.as_deref());
            set_pins(self.ast, node, None);
            return Ok(pin);
        };
        let at = (self.line(node), self.col(node));
        self.call_pos.insert(nid, at);
        let context = self.context();
        let seen = self.pins.entry(nid).or_default();
        seen.insert(context, pin.clone());
        if let Some(Some(sink)) = self.pin_sink.last() {
            self.results[*sink].pins.insert(nid, pin.clone());
        }
        let agreed = seen.values().all(|other| *other == pin);
        set_pin(self.ast, node, if agreed { pin.as_deref() } else { None });
        let pairs: Option<Vec<(i64, Option<String>)>> =
            (!agreed).then(|| seen.iter().map(|(&cid, pin)| (cid, pin.clone())).collect());
        set_pins(self.ast, node, pairs.as_deref());
        if diagnose {
            self.pin_reports.insert(nid, node);
            self.pin_settled.entry(nid).or_default().insert(context, settled);
        }
        Ok(pin)
    }

    /// Report the overload sites whose contexts disagree where it changes what runs
    /// (`_report_context_pins`): a site not every instance of which is handed its own
    /// pin, where some context's values may run another implementation than its pin.
    pub(super) fn report_context_pins(&mut self) {
        let suppressed = self.pins_suppressed.is_some();
        for (nid, node) in self.pin_reports.clone() {
            let Some(seen) = self.pins.get(&nid) else { continue };
            let distinct: HashSet<&Option<String>> = seen.values().collect();
            let settled = self.pin_settled.get(&nid);
            let all_settled = seen
                .keys()
                .all(|cid| settled.and_then(|settled| settled.get(cid)).copied().unwrap_or(false));
            if distinct.len() < 2 || (!suppressed && self.delivered.contains(&nid)) || all_settled {
                continue;
            }
            let mut values: Vec<&Option<String>> = distinct.into_iter().collect();
            values.sort_by_key(|value| match value {
                None => "None".to_string(),
                Some(text) => text.clone(),
            });
            let rendered: Vec<String> = values
                .into_iter()
                .map(|value| format!("`{}`", value.as_deref().unwrap_or("None")))
                .collect();
            let func = facts::call_parts(self.ast, node).map(|(func, _, _)| func);
            let spelled = func.and_then(|func| self.dotted(func)).unwrap_or_default();
            let origin = self.unknown("context-dependent-pin", node, &spelled);
            self.diag(
                &pynecore_codes::TYPE_PIN_PER_CONTEXT,
                &[&rendered.join(", ")],
                node,
                Some(origin),
                "annotate the parameters so every call site agrees",
            );
        }
    }

    /// Merge this context's conversion verdict for a value into its stamp
    /// (`_record_widen`).
    pub(super) fn record_widen(&mut self, node: NodeId, kind: Option<String>) -> R<()> {
        let mut kind = kind;
        if is_na_widen(kind.as_deref()) && !holds_na(self.ast, node) {
            kind = None;
        }
        if let Some(found) = kind.clone()
            && (class_of(&found).is_some() || CONTAINER_NA_WIDENS.contains(&found.as_str()))
        {
            let spelled = self.na_spelling(&found);
            match spelled {
                Some(spelled)
                    if !self.hides_module_name(spelled.split('.').next().unwrap_or("")) =>
                {
                    set_na_class(self.ast, node, &spelled);
                }
                _ => kind = None,
            }
        }
        let Some(nid) = self.nid(node) else {
            let stamped = kind.filter(|kind| kind != WIDEN_HARMLESS);
            set_widen(self.ast, node, stamped.as_deref());
            return Ok(());
        };
        let context = self.context();
        let seen = self.widens.entry(nid).or_default();
        seen.insert(context, kind);
        let mut needed: Vec<&Option<String>> = Vec::new();
        for value in seen.values() {
            if value.as_deref() != Some(WIDEN_HARMLESS) && !needed.contains(&value) {
                needed.push(value);
            }
        }
        let stamped = if needed.len() == 1 { needed[0].clone() } else { None };
        self.widen_nodes.insert(nid, node);
        set_widen(self.ast, node, stamped.as_deref());
        Ok(())
    }

    /// Whether a scope the walk stands in binds a name, hiding the module's
    /// (`_hides_module_name`).
    fn hides_module_name(&self, name: &str) -> bool {
        self.stack[1..].iter().any(|&frame| {
            self.frames[frame].names.contains_key(name)
                || self.frames[frame].local_names.contains(name)
        })
    }

    /// How this module spells the class whose na a conversion builds (`_na_spelling`).
    fn na_spelling(&self, kind: &str) -> Option<String> {
        if let Some(cid) = class_of(kind) {
            return self.class_spelling(cid);
        }
        if kind == WIDEN_ARRAY_NA {
            return Some("list".to_string());
        }
        if kind == WIDEN_MAP_NA {
            return Some("dict".to_string());
        }
        self.type_imports.get("Matrix").cloned()
    }

    /// How this module spells a class in value position (`_class_spelling`).
    fn class_spelling(&self, cid: &str) -> Option<String> {
        if let Some(spelled) = self.class_spellings.get(cid) {
            return Some(spelled.clone());
        }
        let (module, name) = cid.rsplit_once('#').unwrap_or(("", cid));
        if module == "lib" { self.type_imports.get(name).cloned() } else { None }
    }

    /// The type a container constructor builds where a declaration says what it
    /// holds (`_declared_constructor`).
    pub(super) fn declared_constructor(
        &mut self,
        declared: &str,
        value: NodeId,
        value_ty: &Ty,
    ) -> R<Ty> {
        if *value_ty == TYPELESS {
            let kind = facts::na_widen(declared);
            self.record_widen(value, kind.clone())?;
            return Ok(if kind.is_some() && holds_na(self.ast, value) {
                declared.into()
            } else {
                value_ty.clone()
            });
        }
        let Some((func, args, keywords)) = facts::call_parts(self.ast, value) else {
            return Ok(value_ty.clone());
        };
        // `map.new<K, V>()` with its template dropped builds a bare object
        let bare_map = *value_ty == OBJECT
            && is_map(declared)
            && args.is_empty()
            && keywords.is_empty()
            && self.lib_name(func).as_deref() == Some("map.new");
        if !bare_map {
            let held = element_of(value_ty);
            let element = element_of(declared);
            let convertible = (held == INT && element == FLOAT)
                || (held == TYPELESS && facts::na_widen(element).is_some());
            let same_kind = (is_array(declared) && is_array(value_ty))
                || (is_matrix(declared) && is_matrix(value_ty));
            if *value_ty == *declared || !convertible || !same_kind {
                return Ok(value_ty.clone());
            }
            let Some(callee) = self.lib_name(func) else { return Ok(value_ty.clone()) };
            let Some(positions) = constructor_elements(&callee) else {
                return Ok(value_ty.clone());
            };
            for arg in self.element_args(&callee, value, positions) {
                let arg_ty = self.ty_of(arg);
                if arg_ty == INT {
                    self.record_widen(arg, Some(WIDEN_FLOAT.to_string()))?;
                } else if arg_ty == TYPELESS {
                    self.record_widen(arg, facts::na_widen(element_of(declared)))?;
                }
            }
        }
        self.set_walked_ty(value, declared.into());
        crate::pine_type_rules::set_ty(self.ast, value, declared);
        Ok(declared.into())
    }

    /// The arguments a container constructor places as elements (`_element_args`).
    fn element_args(&self, callee: &str, call: NodeId, positions: &[usize]) -> Vec<NodeId> {
        let Some((_, args, keywords)) = facts::call_parts(self.ast, call) else { return vec![] };
        if positions.is_empty() {
            return args.iter().copied().filter(|&arg| !facts::is_starred(self.ast, arg)).collect();
        }
        let names = self.param_names(callee);
        positions
            .iter()
            .filter_map(|&at| bound_arg(self.ast, args, keywords, at, names.as_deref()))
            .collect()
    }

    /// The callee's declared parameter order, the registry's or the override table's.
    fn param_names(&self, callee: &str) -> Option<Vec<String>> {
        match data::lib_entries().get(callee).and_then(|entry| entry.names.clone()) {
            Some(names) => Some(names),
            None => override_param_names(callee)
                .map(|names| names.iter().map(|name| name.to_string()).collect()),
        }
    }

    /// Result type of a call to a lib name (`_lib_call_type`).
    pub(super) fn lib_call_type(
        &mut self,
        callee: &str,
        args: &[NodeId],
        keywords: &[NodeId],
        argc: Option<i64>,
        pin: Option<&str>,
    ) -> R<String> {
        let entry = data::lib_entries().get(callee);
        if MAP_KEY_LOOKUPS.contains(&callee) {
            let names = entry.and_then(|entry| entry.names.clone());
            self.record_key_widen(args, keywords, names.as_deref())?;
        }
        if let Some(rule) = lib_type_override(callee) {
            let names = self.param_names(callee);
            if let Some(resolved) =
                self.apply_override(rule, args, keywords, argc, names.as_deref())?
            {
                return Ok(resolved);
            }
        }
        let Some(entry) = entry else { return Ok(UNKNOWN.to_string()) };
        match entry.kind.as_str() {
            "value" => return Ok(entry.ty.clone().unwrap_or_else(|| UNKNOWN.to_string())),
            "function" => return Ok(entry.ret.clone().unwrap_or_else(|| UNKNOWN.to_string())),
            _ => {}
        }
        let Some(argc) = argc else { return Ok(UNKNOWN.to_string()) };
        let impls = self.lib_impls(callee, entry);
        let shapes = self.shapes(args);
        let kw_shapes = self.keyword_shapes(keywords);
        if let Some(choice) = self.choice(&impls, pin, shapes.as_deref(), kw_shapes.as_ref()) {
            return Ok(choice.ret);
        }
        let returns: Vec<String> = entry
            .impls
            .iter()
            .filter(|imp| arity_fits(imp, argc))
            .map(|imp| imp.ret.clone().unwrap_or_else(|| UNKNOWN.to_string()))
            .collect();
        Ok(overload_result(&returns).to_string())
    }

    /// Resolve one entry of the measured override table (`_apply_override`).
    pub(super) fn apply_override(
        &mut self,
        rule: CallRule,
        args: &[NodeId],
        keywords: &[NodeId],
        argc: Option<i64>,
        names: Option<&[String]>,
    ) -> R<Option<String>> {
        let form = match rule {
            CallRule::FirstOf(rules) => {
                for &candidate in rules {
                    if let Some(resolved) =
                        self.apply_override(candidate, args, keywords, argc, names)?
                    {
                        return Ok(Some(resolved));
                    }
                }
                return Ok(None);
            }
            CallRule::ByArity(table) => {
                let Some(argc) = argc else { return Ok(Some(UNKNOWN.to_string())) };
                let picked = table.iter().find(|(count, _)| *count as i64 == argc);
                return match picked {
                    None => Ok(None),
                    Some(&(_, picked)) => {
                        self.apply_override(picked, args, keywords, Some(argc), names)
                    }
                };
            }
            CallRule::Is(form) => form,
        };
        match form {
            "na_arg" => {
                let Some(argument) = bound_arg(self.ast, args, keywords, 0, names) else {
                    return Ok(None);
                };
                if let Some(built) = self.names_class(argument)? {
                    return Ok(Some(object_ty(&built)));
                }
                if !self.names_type(argument)? {
                    return Ok(None);
                }
                Ok(Some(self.annotation_type(Some(argument))?))
            }
            "join_args" => {
                let Some(passed) = self.passed(args, keywords, argc) else {
                    return Ok(Some(UNKNOWN.to_string()));
                };
                let Some((first, rest)) = passed.split_first() else { return Ok(None) };
                Ok(Some(rest.iter().fold(first.clone(), |result, ty| join(&result, ty))))
            }
            "all_int" => {
                let Some(passed) = self.passed(args, keywords, argc) else {
                    return Ok(Some(UNKNOWN.to_string()));
                };
                if passed.is_empty() {
                    return Ok(None);
                }
                if passed.iter().any(|ty| !NUMERIC.contains(&ty.as_str())) {
                    return Ok(Some(UNKNOWN.to_string()));
                }
                Ok(Some(if passed.iter().all(|ty| ty == INT) { INT } else { FLOAT }.to_string()))
            }
            "array_of_join_args" => {
                let passed = self.passed(args, keywords, argc).unwrap_or_default();
                let Some((first, rest)) = passed.split_first() else { return Ok(None) };
                let result = rest.iter().fold(first.clone(), |result, ty| join(&result, ty));
                for &arg in args {
                    if !facts::is_starred(self.ast, arg) {
                        let kind = facts::widen_for("array", &result, &self.ty_of(arg));
                        self.record_widen(arg, kind)?;
                    }
                }
                Ok(if result != UNKNOWN { Some(array_of(&result)) } else { None })
            }
            form if form.starts_with("merge_") || form.starts_with("put_") => {
                self.merge_override(form, args, keywords, names)
            }
            "vwap" => {
                let hidden = args.iter().any(|&arg| facts::is_starred(self.ast, arg))
                    || keywords
                        .iter()
                        .any(|&keyword| facts::keyword_parts(self.ast, keyword).0.is_none());
                if hidden {
                    return Ok(Some(UNKNOWN.to_string()));
                }
                Ok(Some(match bound_arg(self.ast, args, keywords, 2, names) {
                    // A `None` passed, spelled out or through a name bound to
                    // it, is the default: no bands
                    None => FLOAT.to_string(),
                    Some(mult) if self.ty_of(mult) == VOID => FLOAT.to_string(),
                    Some(_) => tuple_of(&[FLOAT, FLOAT, FLOAT]),
                }))
            }
            "matrix_mult" => {
                let base = self.arg_ty(args, keywords, 0, names);
                let other = self.arg_ty(args, keywords, 1, names);
                if element_of(&base) == UNKNOWN {
                    return Ok(None);
                }
                if is_array(&other) {
                    return Ok(Some(array_of(element_of(&base))));
                }
                if is_matrix(&other) || SCALARS.contains(&other.as_str()) {
                    return Ok(Some(base.to_string()));
                }
                Ok(None)
            }
            form => Ok(self.shape_override(form, args, keywords, names)),
        }
    }

    /// Record the conversion of the key a map call is handed (`_record_key_widen`).
    fn record_key_widen(
        &mut self,
        args: &[NodeId],
        keywords: &[NodeId],
        names: Option<&[String]>,
    ) -> R<()> {
        let Some(key) = bound_arg(self.ast, args, keywords, 1, names) else { return Ok(()) };
        let base = self.arg_ty(args, keywords, 0, names);
        let kind = (is_map(&base) && key_of(&base) == STR && self.ty_of(key) == TYPELESS)
            .then(|| WIDEN_STRING_NA.to_string());
        self.record_widen(key, kind)
    }

    /// Resolve a container operation that takes a second container or puts one
    /// element in (`_merge_override`).
    fn merge_override(
        &mut self,
        form: &str,
        args: &[NodeId],
        keywords: &[NodeId],
        names: Option<&[String]>,
    ) -> R<Option<String>> {
        let putting = form.starts_with("put_");
        let put_kind = if putting { form[4..].split(':').next().unwrap_or("") } else { "" };
        let kind: fn(&str) -> bool = if putting {
            match put_kind {
                "array" => is_array,
                "map" => is_map,
                "matrix" | "matrix_array" => is_matrix,
                _ => return Err(Unsupported(format!("put form {form}"))),
            }
        } else if form == "merge_array" {
            is_array
        } else {
            is_matrix
        };
        let base = self.arg_ty(args, keywords, 0, names);
        if !kind(&base) {
            return Ok(None);
        }
        let mut operand_at: usize = if putting {
            form.split_once(':')
                .and_then(|(_, at)| at.parse().ok())
                .ok_or_else(|| Unsupported(format!("put form {form}")))?
        } else {
            1
        };
        if putting && bound_arg(self.ast, args, keywords, operand_at, names).is_none() {
            return Ok(Some(VOID.to_string()));
        }
        let mut other = self.arg_ty(args, keywords, operand_at, names);
        let element =
            if put_kind == "map" { value_of(&base) } else { element_of(&base) }.to_string();

        let fits_now: bool = if putting {
            let lenient = other != UNKNOWN && no_fit_check(&other);
            let mut fit = if put_kind == "matrix_array" {
                lenient
                    || (is_array(&other)
                        && element_of(&other) != UNKNOWN
                        && fits(&element, element_of(&other)))
            } else {
                lenient || (other != UNKNOWN && fits(&element, &other))
            };
            if fit && put_kind == "map" {
                let key = self.arg_ty(args, keywords, 1, names);
                fit = (key != UNKNOWN && no_fit_check(&key))
                    || (key != UNKNOWN && fits(key_of(&base), &key));
                if fit {
                    self.record_key_widen(args, keywords, names)?;
                } else {
                    operand_at = 1;
                    other = key;
                }
            }
            fit
        } else if kind(&other) {
            let held = element_of(&other);
            held != UNKNOWN
                && shape_conflict(&element, held).is_none()
                && join(&element, held) == element
        } else if form == "merge_matrix_or_scalar" && NUMERIC.contains(&other.as_str()) {
            join(&element, &other) == element
        } else {
            false
        };
        let operand = bound_arg(self.ast, args, keywords, operand_at, names);
        if let Some(operand) = operand {
            let conversion = if fits_now {
                facts::widen_for(if putting { put_kind } else { form }, &element, &other)
            } else {
                None
            };
            self.record_widen(operand, conversion)?;
        }
        if fits_now {
            if putting {
                return Ok(Some(
                    if put_kind == "map" { value_of(&base) } else { VOID }.to_string(),
                ));
            }
            return Ok(Some(base.to_string()));
        }
        let receiver = bound_arg(self.ast, args, keywords, 0, names);
        if other == UNCHECKED {
            // What a missing library's value put in is not known, and the library
            // is reported at its import: the receiver holds an UNCHECKED value from
            // here on, and nothing is reported. The container may hold what its type
            // does not, as after a failed merge, so the module's pins go the same
            // way, on the library's report
            if self.pins_suppressed.is_none() && !self.unchecked_reports.is_empty() {
                self.pins_suppressed = Some(self.unchecked_reports[0].clone());
            }
            if let Some(receiver) = receiver
                && matches!(self.kind(receiver), Kind::Name { .. })
                && let Some((frame, index)) = self.lookup_node(receiver)
            {
                let qual = self.frames[frame].names[index].qual;
                self.settle(frame, index, UNCHECKED, qual);
            }
            return Ok(Some(UNCHECKED.to_string()));
        }
        let place = operand
            .or(receiver)
            .ok_or_else(|| Unsupported("a merge with neither operand nor receiver".into()))?;
        let nid = self.nid(place);
        let already = nid.is_some_and(|nid| self.shape_diags.contains(&nid));
        let unknown: Unknown;
        if already {
            unknown = self.unknown("unknown-value", place, &render_ty(&base));
        } else {
            if let Some(nid) = nid {
                self.shape_diags.insert(nid);
            }
            if other == UNKNOWN || (kind(&other) && element_of(&other) == UNKNOWN) {
                unknown = self.unknown("unknown-value", place, &render_ty(&base));
                self.diag(
                    &pynecore_codes::TYPE_OPERAND_UNKNOWN,
                    &[&render_ty(&base)],
                    place,
                    Some(unknown.clone()),
                    "give the operand a known type",
                );
            } else {
                unknown = Unknown {
                    reason: "shape-mismatch".into(),
                    line: self.line(place),
                    col: self.col(place),
                    detail: format!("{} vs {}", render_ty(&base), render_ty(&other)),
                };
                self.diag(
                    &pynecore_codes::TYPE_OPERAND_MISMATCH,
                    &[&render_ty(&base), &render_ty(&other)],
                    place,
                    Some(unknown.clone()),
                    &format!("pass {}", render_ty(&base)),
                );
            }
        }
        if self.pins_suppressed.is_none() {
            let found: Option<Diag> = self.diag_at(place).or_else(|| self.diags.last().cloned());
            self.pins_suppressed = Some(
                found.ok_or_else(|| Unsupported("pins suppressed with no diagnostic".into()))?,
            );
        }
        if let Some(receiver) = receiver
            && let Kind::Name { .. } = self.kind(receiver)
            && let Some((frame, index)) = self.lookup_node(receiver)
            && let found = &mut self.frames[frame].names[index]
            && found.ty != UNKNOWN
        {
            found.unknown = Some(unknown);
            let qual = found.qual;
            self.settle(frame, index, UNKNOWN, qual);
        }
        Ok(Some(UNKNOWN.to_string()))
    }

    /// The diagnostic already standing at a node's position (`_diag_at`).
    fn diag_at(&self, node: NodeId) -> Option<Diag> {
        let (line, col) = (self.line(node), self.col(node));
        self.diags.iter().find(|diag| diag.line == line && diag.col == col).cloned()
    }

    /// Resolve the forms that read one argument (`_shape_override`).
    fn shape_override(
        &self,
        form: &str,
        args: &[NodeId],
        keywords: &[NodeId],
        names: Option<&[String]>,
    ) -> Option<String> {
        if let Some(index) = form.strip_prefix("arg")
            && is_digits(index)
        {
            let at: usize = index.parse().ok()?;
            return Some(self.arg_ty(args, keywords, at, names).to_string());
        }
        for &shape in SHAPE_FORMS {
            if let Some(index) = form.strip_prefix(shape)
                && is_digits(index)
            {
                let at: usize = index.parse().ok()?;
                let ty = self.arg_ty(args, keywords, at, names);
                let answer = shape_form(shape, &ty);
                return (answer != UNKNOWN && answer != OBJECT).then_some(answer);
            }
        }
        Some(form.to_string())
    }

    /// The type of the argument bound to one declared position (`_arg_ty`).
    fn arg_ty(
        &self,
        args: &[NodeId],
        keywords: &[NodeId],
        index: usize,
        names: Option<&[String]>,
    ) -> Ty {
        match bound_arg(self.ast, args, keywords, index, names) {
            None => UNKNOWN.into(),
            Some(argument) => self.ty_of(argument),
        }
    }

    /// The type of every argument a call passes (`_passed`).
    fn passed(
        &self,
        args: &[NodeId],
        keywords: &[NodeId],
        argc: Option<i64>,
    ) -> Option<Vec<String>> {
        argc?;
        let mut passed: Vec<String> = args.iter().map(|&arg| self.ty_of(arg).to_string()).collect();
        for &keyword in keywords {
            let (name, value) = keyword_parts(self.ast, keyword);
            if name.is_some() {
                passed.push(self.ty_of(value).to_string());
            }
        }
        Some(passed)
    }

    /// The static type of each positional argument (`_shapes`).
    pub(super) fn shapes(&self, args: &[NodeId]) -> Option<Vec<String>> {
        if args.iter().any(|&arg| facts::is_starred(self.ast, arg)) {
            return None;
        }
        Some(args.iter().map(|&arg| self.ty_of(arg).to_string()).collect())
    }

    /// The static type of each keyword argument, by parameter name (`_keyword_shapes`).
    /// The qualifier of each named keyword argument of a call, by parameter name
    /// (`_keyword_quals`).
    pub(super) fn keyword_quals(&self, keywords: &[NodeId]) -> IndexMap<String, u8> {
        let mut out = IndexMap::new();
        for &keyword in keywords {
            if let (Some(name), value) = keyword_parts(self.ast, keyword) {
                out.insert(name.to_string(), self.qual(value));
            }
        }
        out
    }

    pub(super) fn keyword_shapes(&self, keywords: &[NodeId]) -> Option<IndexMap<String, String>> {
        let mut out = IndexMap::new();
        for &keyword in keywords {
            let (name, value) = keyword_parts(self.ast, keyword);
            let name = name?;
            out.insert(name.to_string(), self.ty_of(value).to_string());
        }
        Some(out)
    }

    /// The implementation the selector's exact pass settles on (`_choice`); a
    /// keyword binds the parameter the dispatcher hands it to (`runtime_keyword`).
    pub(super) fn choice(
        &self,
        impls: &[ImplSig],
        pin: Option<&str>,
        shapes: Option<&[String]>,
        kw_shapes: Option<&IndexMap<String, String>>,
    ) -> Option<ImplSig> {
        self.choice_at(impls, pin, shapes, kw_shapes).map(|index| impls[index].clone())
    }

    /// [`Self::choice`] as the index of the selected implementation in `impls`.
    pub(super) fn choice_at(
        &self,
        impls: &[ImplSig],
        pin: Option<&str>,
        shapes: Option<&[String]>,
        kw_shapes: Option<&IndexMap<String, String>>,
    ) -> Option<usize> {
        let (shapes, kw_shapes) = (shapes?, kw_shapes?);
        if let Some(index) = pin_index(pin) {
            // The runtime runs the implementation the index names
            return impls.iter().position(|imp| imp.slot == index);
        }
        if !kw_shapes.is_empty() {
            return keyword_value_choice(impls, shapes, kw_shapes);
        }
        let chars = match pin {
            Some(pin) => pin.to_string(),
            None => value_chars(shapes),
        };
        overload_choice(impls, &chars, shapes)
    }
}
