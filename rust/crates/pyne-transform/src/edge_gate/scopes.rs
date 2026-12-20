//! The gate's own scope rule: which names a function, a lambda or a class binds.
//!
//! The port of `_scope_locals` in `transformers/pine_edge_gate.py`. The rule reads
//! the tree alone, so its answer is the same on every interpreter: a function, a
//! lambda, a class body and a comprehension are scopes; a comprehension's bindings
//! stay inside it; what runs at a definition (decorators, defaults, annotations,
//! base classes) runs in the enclosing scope.

use std::collections::HashSet;

use pyne_ast::walk::children;
use pyne_ast::{Ast, ExprContext, Kind, NodeId};

/// A scope's locals and the names it declares `global`.
pub struct ScopeNames {
    /// The parameters, the type parameters and every name the scope's own body
    /// binds, less what it declares `global` or `nonlocal`
    pub locals: HashSet<String>,
    pub globals: HashSet<String>,
}

/// The names a function, a lambda or a class binds, by the gate's scope rule.
pub fn scope_locals(ast: &Ast, owner: NodeId) -> ScopeNames {
    let mut bound: HashSet<String> = HashSet::new();
    let mut globals: HashSet<String> = HashSet::new();
    let mut nonlocals: HashSet<String> = HashSet::new();
    let mut pending: Vec<NodeId> = Vec::new();
    match ast.kind(owner) {
        Kind::ClassDef { body, type_params, .. } => {
            pending.extend(body);
            bound.extend(type_params.iter().filter_map(|&param| type_param_name(ast, param)));
        }
        Kind::FunctionDef { args, body, type_params, .. }
        | Kind::AsyncFunctionDef { args, body, type_params, .. } => {
            bound.extend(parameters(ast, *args));
            pending.extend(body);
            bound.extend(type_params.iter().filter_map(|&param| type_param_name(ast, param)));
        }
        Kind::Lambda { args, body } => {
            bound.extend(parameters(ast, *args));
            pending.push(*body);
        }
        _ => {}
    }
    while let Some(node) = pending.pop() {
        match ast.kind(node) {
            Kind::FunctionDef { name, args, decorator_list, returns, .. }
            | Kind::AsyncFunctionDef { name, args, decorator_list, returns, .. } => {
                // Its name binds here, and what runs at its definition runs here
                bound.insert(name.clone());
                pending.extend(decorator_list);
                pending.push(*args);
                pending.extend(returns);
                continue;
            }
            Kind::ClassDef { name, bases, keywords, decorator_list, .. } => {
                bound.insert(name.clone());
                pending.extend(decorator_list);
                pending.extend(bases);
                pending.extend(keywords);
                continue;
            }
            Kind::Lambda { args, .. } => {
                if let Kind::Arguments { defaults, kw_defaults, .. } = ast.kind(*args) {
                    pending.extend(defaults);
                    pending.extend(kw_defaults.iter().flatten());
                }
                continue;
            }
            Kind::ListComp { .. }
            | Kind::SetComp { .. }
            | Kind::DictComp { .. }
            | Kind::GeneratorExp { .. } => continue,
            // Its type parameters and its value are a scope of their own
            Kind::TypeAlias { name, .. } => {
                pending.push(*name);
                continue;
            }
            Kind::Name { id, ctx } => {
                if *ctx != ExprContext::Load {
                    bound.insert(id.clone());
                }
            }
            Kind::Import { names, .. } => {
                for &alias in names {
                    if let Kind::Alias { name, asname } = ast.kind(alias) {
                        let first = name.split('.').next().unwrap_or(name);
                        bound.insert(asname.clone().unwrap_or_else(|| first.to_string()));
                    }
                }
            }
            Kind::ImportFrom { names, .. } => {
                for &alias in names {
                    if let Kind::Alias { name, asname } = ast.kind(alias)
                        && name != "*"
                    {
                        bound.insert(asname.clone().unwrap_or_else(|| name.clone()));
                    }
                }
            }
            Kind::ExceptHandler { name: Some(name), .. }
            | Kind::MatchAs { name: Some(name), .. }
            | Kind::MatchStar { name: Some(name) }
            | Kind::MatchMapping { rest: Some(name), .. } => {
                bound.insert(name.clone());
            }
            Kind::Global { names } => globals.extend(names.iter().cloned()),
            Kind::Nonlocal { names } => nonlocals.extend(names.iter().cloned()),
            _ => {}
        }
        pending.extend(children(ast, node));
    }
    let locals = bound
        .into_iter()
        .filter(|name| !globals.contains(name) && !nonlocals.contains(name))
        .collect();
    ScopeNames { locals, globals }
}

/// The names a function's or a lambda's parameters bind.
fn parameters(ast: &Ast, args: NodeId) -> Vec<String> {
    let Kind::Arguments { posonlyargs, args, vararg, kwonlyargs, kwarg, .. } = ast.kind(args)
    else {
        return Vec::new();
    };
    posonlyargs
        .iter()
        .chain(args)
        .chain(kwonlyargs)
        .chain(vararg)
        .chain(kwarg)
        .filter_map(|&arg| match ast.kind(arg) {
            Kind::Arg { arg, .. } => Some(arg.clone()),
            _ => None,
        })
        .collect()
}

fn type_param_name(ast: &Ast, param: NodeId) -> Option<String> {
    match ast.kind(param) {
        Kind::TypeVar { name, .. }
        | Kind::ParamSpec { name, .. }
        | Kind::TypeVarTuple { name, .. } => Some(name.clone()),
        _ => None,
    }
}
