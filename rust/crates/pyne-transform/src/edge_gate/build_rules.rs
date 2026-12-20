//! Writes `edge_rules.json` as constants for the edge gate (`edge_gate/rules.rs`
//! includes them). Compiled by `build.rs` only, which supplies the JSON readers.

use std::fmt::Write;
use std::path::Path;

use serde_json::{Map, Value};

use super::pattern::Pattern;
use super::{object, parse, section, string, strings};

/// A list of strings as a `&[&str]` literal.
fn list(items: &[&str]) -> String {
    let items: Vec<String> = items.iter().map(|item| format!("{item:?}")).collect();
    format!("&[{}]", items.join(", "))
}

/// A list of `[module, name]` pairs as a `&[(&str, &str)]` literal.
fn pairs(value: &Value, what: &str) -> Vec<String> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{what} is not a list"))
        .iter()
        .map(|pair| match strings(pair, what)[..] {
            [module, name] => format!("({module:?}, {name:?})"),
            _ => panic!("{what}: an entry is no [module, name] pair"),
        })
        .collect()
}

/// An optional list of `extras`, empty when the section does not name it.
fn extra<'a>(extras: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    extras.get(name)
}

/// Write the profile of `path` into `out_dir/edge_rules.rs`.
pub fn write(path: &Path, out_dir: &Path) {
    let rules = parse(path);
    let extras = object(section(&rules, "extras"), "extras");
    let mut out = String::new();
    let mut constant = |name: &str, ty: &str, value: String| {
        writeln!(out, "pub(crate) const {name}: {ty} = {value};").unwrap();
    };
    constant(
        "RULES_VERSION",
        "&str",
        format!("{:?}", string(section(&rules, "rules_version"), "rules_version")),
    );
    for (name, field) in [
        ("NODES", "nodes"),
        ("BIN_OPS", "bin_ops"),
        ("UNARY_OPS", "unary_ops"),
        ("BOOL_OPS", "bool_ops"),
        ("CMP_OPS", "cmp_ops"),
        ("IMPORT_PREFIXES", "import_prefixes"),
        ("BUILTIN_CALLS", "builtin_calls"),
        ("STRING_ESCAPES", "disallowed_string_escapes"),
    ] {
        constant(name, "&[&str]", list(&strings(section(&rules, field), field)));
    }
    let from_modules: Vec<String> = object(section(&rules, "from_modules"), "from_modules")
        .iter()
        .map(|(module, names)| format!("({module:?}, {})", list(&strings(names, "from_modules"))))
        .collect();
    constant("FROM_MODULES", "&[(&str, &[&str])]", format!("&[{}]", from_modules.join(", ")));
    let mut decorators = pairs(section(&rules, "func_decorators"), "func_decorators");
    if let Some(more) = extra(extras, "func_decorators") {
        decorators.extend(pairs(more, "extras.func_decorators"));
    }
    constant("FUNC_DECORATORS", "&[(&str, &str)]", format!("&[{}]", decorators.join(", ")));
    for (name, field) in [("CLASS_DECORATORS", "class_decorators"), ("ENUM_BASES", "enum_bases")] {
        let items = pairs(section(&rules, field), field);
        constant(name, "&[(&str, &str)]", format!("&[{}]", items.join(", ")));
    }
    let builtins: Vec<String> = object(section(&rules, "lib_builtin_names"), "lib_builtin_names")
        .iter()
        .map(|(name, meaning)| format!("({name:?}, {:?})", string(meaning, "lib_builtin_names")))
        .collect();
    constant("LIB_BUILTIN_NAMES", "&[(&str, &str)]", format!("&[{}]", builtins.join(", ")));
    let dunder_names =
        extra(extras, "dunder_names").map(|v| strings(v, "dunder_names")).unwrap_or_default();
    constant("DUNDER_NAMES", "&[&str]", list(&dunder_names));
    let patterns =
        extra(extras, "dunder_patterns").map(|v| strings(v, "dunder_patterns")).unwrap_or_default();
    for pattern in &patterns {
        if let Err(problem) = Pattern::compile(pattern) {
            panic!(
                "edge_rules.json: dunder pattern {pattern:?} is outside the supported subset: {problem}"
            );
        }
    }
    constant("DUNDER_PATTERNS", "&[&str]", list(&patterns));
    std::fs::write(out_dir.join("edge_rules.rs"), out).expect("write the edge rules");
}
