//! Python source to the CPython-shaped [`pyne_ast`] tree.
//!
//! The syntax is Ruff's parser; this crate lowers its tree into the node classes
//! and fields CPython's `ast.parse` produces, with the locations CPython reports
//! (1-based lines, UTF-8 byte columns). Where the two trees disagree the CPython
//! shape wins: an `elif` becomes a nested `If`, a `def` starts at its keyword
//! rather than its first decorator, a lone generator argument spans the call's
//! parentheses, and so on. The parity gate compares the result with
//! `ast.dump(ast.parse(source), include_attributes=True)` over the corpus.
//!
//! F-strings take the shape and the locations of CPython 3.12+ (PEP 701), or those
//! of 3.11 for a host that names it ([`parse_module_as`]): there every literal and
//! field of an f-string stands at the whole string, and a format spec at the token
//! it is written in. What this lowering does not reproduce yet is refused with
//! [`Unsupported`] (t-strings among them, and what 3.11 refuses inside an f-string),
//! so a host falls back to CPython's own parser for such a module.

use pyne_ast::{
    Ast, BoolOperator, CmpOperator, Constant, ExprContext, Int, Kind, Loc, NodeId, Operator,
    UnaryOperator, Unsupported,
};
use ruff_python_ast as ra;
use ruff_text_size::{Ranged, TextRange, TextSize};

type Result<T> = std::result::Result<T, Unsupported>;

/// Parse a module into a fresh arena, as CPython 3.12+ parses it.
///
/// :return: The arena and the `Module` node.
pub fn parse_module(source: &str) -> Result<(Ast, NodeId)> {
    parse_module_as(source, (3, 12))
}

/// Parse a module into a fresh arena, as the interpreter `python` parses it.
pub fn parse_module_as(source: &str, python: (u32, u32)) -> Result<(Ast, NodeId)> {
    let parsed = ruff_python_parser::parse_module(source)
        .map_err(|err| Unsupported(format!("syntax error: {err}")))?;
    lower_module_as(parsed.syntax(), source, python)
}

/// A syntax error of a source, and where it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyntaxError {
    /// What the parser says of it
    pub message: String,
    /// 1-based
    pub line: usize,
    /// 1-based, in characters, as `SyntaxError.offset`
    pub column: usize,
}

/// The first syntax error of a source, `None` for one that parses: what tells a
/// source [`parse_module_as`] cannot parse from one it only cannot express.
pub fn syntax_error(source: &str) -> Option<SyntaxError> {
    let error = ruff_python_parser::parse_module(source).err()?;
    let before = &source[..usize::from(error.location.start()).min(source.len())];
    let line_start = before.rfind('\n').map_or(0, |at| at + 1);
    Some(SyntaxError {
        message: error.error.to_string(),
        line: before.matches('\n').count() + 1,
        column: before[line_start..].chars().count() + 1,
    })
}

/// Lower a module Ruff has already parsed into a fresh arena, as the interpreter
/// `python` parses it, so a caller holding the parse of `source` does not parse it
/// again.
///
/// `module` is the tree of `source`, typically from the error-tolerant
/// `ruff_python_parser::parse_unchecked_source`. A source without syntax errors
/// gives the tree [`parse_module_as`] gives. A source with syntax errors gives the
/// lowering of the tree Ruff recovered, which CPython has no counterpart for; a
/// recovered node the lowering cannot express (an expression in an invalid context,
/// for one) is refused with [`Unsupported`].
///
/// :return: The arena and the `Module` node.
pub fn lower_module_as(
    module: &ra::ModModule,
    source: &str,
    python: (u32, u32),
) -> Result<(Ast, NodeId)> {
    let mut ast = Ast::new();
    let mut lower = Lowerer::new(&mut ast, source);
    lower.legacy_fstrings = python < (3, 12);
    lower.import_laziness = (python >= (3, 15)).then_some(0);
    let body = lower.suite(&module.body)?;
    let module = lower.ast.add(Kind::Module { body, type_ignores: Vec::new() });
    Ok((ast, module))
}

/// Parse a module into an existing arena.
pub fn parse_module_into(ast: &mut Ast, source: &str) -> Result<NodeId> {
    let parsed = ruff_python_parser::parse_module(source)
        .map_err(|err| Unsupported(format!("syntax error: {err}")))?;
    let module = parsed.into_syntax();
    let mut lower = Lowerer::new(ast, source);
    let body = lower.suite(&module.body)?;
    Ok(lower.ast.add(Kind::Module { body, type_ignores: Vec::new() }))
}

/// Parse a single expression (`ast.parse(source, mode='eval').body`).
pub fn parse_expression_into(ast: &mut Ast, source: &str) -> Result<NodeId> {
    let parsed = ruff_python_parser::parse_expression(source)
        .map_err(|err| Unsupported(format!("syntax error: {err}")))?;
    let expression = parsed.into_syntax();
    let mut lower = Lowerer::new(ast, source);
    lower.expr(&expression.body)
}

/// Whether an f-string field holds a `#` outside its string literals, which 3.11
/// refuses (`fstring_find_expr`).
fn comments(field: &str) -> bool {
    let bytes = field.as_bytes();
    let mut quote: Option<&[u8]> = None;
    let mut at = 0;
    while at < bytes.len() {
        let rest = &bytes[at..];
        match quote {
            Some(closing) => {
                if rest.starts_with(closing) {
                    at += closing.len();
                    quote = None;
                    continue;
                }
            }
            None => match rest[0] {
                b'\'' | b'"' => {
                    let triple = rest.len() >= 3 && rest[1] == rest[0] && rest[2] == rest[0];
                    let length = if triple { 3 } else { 1 };
                    quote = Some(&rest[..length]);
                    at += length;
                    continue;
                }
                b'#' => return true,
                _ => {}
            },
        }
        at += 1;
    }
    false
}

/// A piece of an f-string before the literal runs are merged.
enum Piece {
    Literal { value: String, range: TextRange, unicode: bool },
    Value(NodeId),
}

struct Lowerer<'a> {
    ast: &'a mut Ast,
    source: &'a str,
    /// Byte offset of the first character of every line
    line_starts: Vec<usize>,
    /// Whether f-strings take their CPython 3.11 shape
    legacy_fstrings: bool,
    /// The `is_lazy` of an eager import: `0` from CPython 3.15 (PEP 810), absent before
    import_laziness: Option<i64>,
    /// The f-string token being lowered, which a 3.11 format spec stands at
    fstring_token: Option<TextRange>,
    /// How many format specs the field being lowered stands in
    spec_depth: usize,
}

impl<'a> Lowerer<'a> {
    fn new(ast: &'a mut Ast, source: &'a str) -> Lowerer<'a> {
        let bytes = source.as_bytes();
        let mut line_starts = vec![0];
        let mut index = 0;
        while index < bytes.len() {
            match bytes[index] {
                b'\n' => line_starts.push(index + 1),
                b'\r' => {
                    if bytes.get(index + 1) == Some(&b'\n') {
                        index += 1;
                    }
                    line_starts.push(index + 1);
                }
                _ => {}
            }
            index += 1;
        }
        Lowerer {
            ast,
            source,
            line_starts,
            legacy_fstrings: false,
            import_laziness: None,
            fstring_token: None,
            spec_depth: 0,
        }
    }

    /// The 1-based line and the byte column of an offset.
    fn position(&self, offset: TextSize) -> (i64, i64) {
        let offset = offset.to_usize();
        let line = self.line_starts.partition_point(|&start| start <= offset) - 1;
        ((line + 1) as i64, (offset - self.line_starts[line]) as i64)
    }

    fn loc(&self, range: TextRange) -> Loc {
        let (lineno, col) = self.position(range.start());
        let (end_lineno, end_col) = self.position(range.end());
        Loc::new(lineno, col, end_lineno, end_col)
    }

    fn add(&mut self, kind: Kind, range: TextRange) -> NodeId {
        let loc = self.loc(range);
        self.ast.add_at(kind, loc)
    }

    fn suite(&mut self, body: &[ra::Stmt]) -> Result<Vec<NodeId>> {
        body.iter().map(|stmt| self.stmt(stmt)).collect()
    }

    fn exprs(&mut self, items: &[ra::Expr]) -> Result<Vec<NodeId>> {
        items.iter().map(|item| self.expr(item)).collect()
    }

    fn opt_expr(&mut self, item: Option<&ra::Expr>) -> Result<Option<NodeId>> {
        item.map(|item| self.expr(item)).transpose()
    }

    /// Where a compound statement starts for CPython: its keyword, not its decorators.
    fn keyword_start(&self, name: &ra::Identifier, keyword: &str) -> Result<TextSize> {
        let bytes = self.source.as_bytes();
        let mut index = name.range.start().to_usize();
        index = skip_space_back(bytes, index);
        let start = index
            .checked_sub(keyword.len())
            .filter(|&start| &bytes[start..index] == keyword.as_bytes())
            .ok_or_else(|| Unsupported(format!("no `{keyword}` before `{}`", name.id)))?;
        // ``async def``: the statement starts at ``async``
        let before = skip_space_back(bytes, start);
        if keyword == "def" && before >= 5 && &bytes[before - 5..before] == b"async" {
            return Ok(TextSize::try_from(before - 5).unwrap());
        }
        Ok(TextSize::try_from(start).unwrap())
    }

    fn decorators(&mut self, decorators: &[ra::Decorator]) -> Result<Vec<NodeId>> {
        decorators.iter().map(|decorator| self.expr(&decorator.expression)).collect()
    }

    fn stmt(&mut self, stmt: &ra::Stmt) -> Result<NodeId> {
        let range = stmt.range();
        let kind = match stmt {
            ra::Stmt::FunctionDef(def) => {
                let start = self.keyword_start(&def.name, "def")?;
                let decorator_list = self.decorators(&def.decorator_list)?;
                let args = self.parameters(Some(&def.parameters))?;
                let returns = self.opt_expr(def.returns.as_deref())?;
                let body = self.suite(&def.body)?;
                let type_params = self.type_params(def.type_params.as_deref())?;
                let name = def.name.id.to_string();
                let kind = if def.is_async {
                    Kind::AsyncFunctionDef {
                        name,
                        args,
                        body,
                        decorator_list,
                        returns,
                        type_comment: None,
                        type_params,
                    }
                } else {
                    Kind::FunctionDef {
                        name,
                        args,
                        body,
                        decorator_list,
                        returns,
                        type_comment: None,
                        type_params,
                    }
                };
                return Ok(self.add(kind, TextRange::new(start, range.end())));
            }
            ra::Stmt::ClassDef(def) => {
                let start = self.keyword_start(&def.name, "class")?;
                let decorator_list = self.decorators(&def.decorator_list)?;
                let (bases, keywords) = match def.arguments.as_deref() {
                    Some(arguments) => self.call_arguments(arguments)?,
                    None => (Vec::new(), Vec::new()),
                };
                let body = self.suite(&def.body)?;
                let type_params = self.type_params(def.type_params.as_deref())?;
                let kind = Kind::ClassDef {
                    name: def.name.id.to_string(),
                    bases,
                    keywords,
                    body,
                    decorator_list,
                    type_params,
                };
                return Ok(self.add(kind, TextRange::new(start, range.end())));
            }
            ra::Stmt::Return(node) => Kind::Return { value: self.opt_expr(node.value.as_deref())? },
            ra::Stmt::Delete(node) => Kind::Delete { targets: self.exprs(&node.targets)? },
            ra::Stmt::TypeAlias(node) => Kind::TypeAlias {
                name: self.expr(&node.name)?,
                type_params: self.type_params(node.type_params.as_deref())?,
                value: self.expr(&node.value)?,
            },
            ra::Stmt::Assign(node) => Kind::Assign {
                targets: self.exprs(&node.targets)?,
                value: self.expr(&node.value)?,
                type_comment: None,
            },
            ra::Stmt::AugAssign(node) => Kind::AugAssign {
                target: self.expr(&node.target)?,
                op: operator(node.op),
                value: self.expr(&node.value)?,
            },
            ra::Stmt::AnnAssign(node) => Kind::AnnAssign {
                target: self.expr(&node.target)?,
                annotation: self.expr(&node.annotation)?,
                value: self.opt_expr(node.value.as_deref())?,
                simple: i64::from(node.simple),
            },
            ra::Stmt::For(node) => {
                let target = self.expr(&node.target)?;
                let iter = self.expr(&node.iter)?;
                let body = self.suite(&node.body)?;
                let orelse = self.suite(&node.orelse)?;
                if node.is_async {
                    Kind::AsyncFor { target, iter, body, orelse, type_comment: None }
                } else {
                    Kind::For { target, iter, body, orelse, type_comment: None }
                }
            }
            ra::Stmt::While(node) => Kind::While {
                test: self.expr(&node.test)?,
                body: self.suite(&node.body)?,
                orelse: self.suite(&node.orelse)?,
            },
            ra::Stmt::If(node) => {
                let test = self.expr(&node.test)?;
                let body = self.suite(&node.body)?;
                let orelse = self.elif_else(&node.elif_else_clauses)?;
                Kind::If { test, body, orelse }
            }
            ra::Stmt::With(node) => {
                let items = node
                    .items
                    .iter()
                    .map(|item| {
                        let context_expr = self.expr(&item.context_expr)?;
                        let optional_vars = self.opt_expr(item.optional_vars.as_deref())?;
                        Ok(self.ast.add(Kind::WithItem { context_expr, optional_vars }))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let body = self.suite(&node.body)?;
                if node.is_async {
                    Kind::AsyncWith { items, body, type_comment: None }
                } else {
                    Kind::With { items, body, type_comment: None }
                }
            }
            ra::Stmt::Match(node) => {
                let subject = self.expr(&node.subject)?;
                let cases = node
                    .cases
                    .iter()
                    .map(|case| {
                        let pattern = self.pattern(&case.pattern)?;
                        let guard = self.opt_expr(case.guard.as_deref())?;
                        let body = self.suite(&case.body)?;
                        Ok(self.ast.add(Kind::MatchCase { pattern, guard, body }))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Kind::Match { subject, cases }
            }
            ra::Stmt::Raise(node) => Kind::Raise {
                exc: self.opt_expr(node.exc.as_deref())?,
                cause: self.opt_expr(node.cause.as_deref())?,
            },
            ra::Stmt::Try(node) => {
                let body = self.suite(&node.body)?;
                let handlers = node
                    .handlers
                    .iter()
                    .map(|handler| {
                        let ra::ExceptHandler::ExceptHandler(handler) = handler;
                        let r#type = self.opt_expr(handler.type_.as_deref())?;
                        let name = handler.name.as_ref().map(|name| name.id.to_string());
                        let body = self.suite(&handler.body)?;
                        Ok(self.add(Kind::ExceptHandler { r#type, name, body }, handler.range))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let orelse = self.suite(&node.orelse)?;
                let finalbody = self.suite(&node.finalbody)?;
                if node.is_star {
                    Kind::TryStar { body, handlers, orelse, finalbody }
                } else {
                    Kind::Try { body, handlers, orelse, finalbody }
                }
            }
            ra::Stmt::Assert(node) => Kind::Assert {
                test: self.expr(&node.test)?,
                msg: self.opt_expr(node.msg.as_deref())?,
            },
            ra::Stmt::Import(node) => {
                if node.is_lazy {
                    return Err(Unsupported("lazy import".into()));
                }
                Kind::Import { names: self.aliases(&node.names), is_lazy: self.import_laziness }
            }
            ra::Stmt::ImportFrom(node) => {
                if node.is_lazy {
                    return Err(Unsupported("lazy import".into()));
                }
                Kind::ImportFrom {
                    module: node.module.as_ref().map(|module| module.id.to_string()),
                    names: self.aliases(&node.names),
                    level: Some(i64::from(node.level)),
                    is_lazy: self.import_laziness,
                }
            }
            ra::Stmt::Global(node) => {
                Kind::Global { names: node.names.iter().map(|name| name.id.to_string()).collect() }
            }
            ra::Stmt::Nonlocal(node) => Kind::Nonlocal {
                names: node.names.iter().map(|name| name.id.to_string()).collect(),
            },
            ra::Stmt::Expr(node) => Kind::Expr { value: self.expr(&node.value)? },
            ra::Stmt::Pass(_) => Kind::Pass,
            ra::Stmt::Break(_) => Kind::Break,
            ra::Stmt::Continue(_) => Kind::Continue,
            ra::Stmt::IpyEscapeCommand(_) => return Err(Unsupported("IPython escape".into())),
        };
        Ok(self.add(kind, range))
    }

    /// An `elif` chain as CPython nests it: each `elif` an `If` in the `orelse` of
    /// the one before, spanning from its keyword to the end of the whole chain.
    fn elif_else(&mut self, clauses: &[ra::ElifElseClause]) -> Result<Vec<NodeId>> {
        let Some((first, rest)) = clauses.split_first() else {
            return Ok(Vec::new());
        };
        match &first.test {
            None => self.suite(&first.body),
            Some(test) => {
                let test = self.expr(test)?;
                let body = self.suite(&first.body)?;
                let orelse = self.elif_else(rest)?;
                let end = clauses.last().unwrap().range.end();
                let range = TextRange::new(first.range.start(), end);
                Ok(vec![self.add(Kind::If { test, body, orelse }, range)])
            }
        }
    }

    fn aliases(&mut self, names: &[ra::Alias]) -> Vec<NodeId> {
        names
            .iter()
            .map(|alias| {
                let kind = Kind::Alias {
                    name: alias.name.id.to_string(),
                    asname: alias.asname.as_ref().map(|name| name.id.to_string()),
                };
                self.add(kind, alias.range)
            })
            .collect()
    }

    fn arg(&mut self, parameter: &ra::Parameter) -> Result<NodeId> {
        let annotation = self.opt_expr(parameter.annotation.as_deref())?;
        let kind = Kind::Arg { arg: parameter.name.id.to_string(), annotation, type_comment: None };
        // CPython starts ``*args`` / ``**kwargs`` at the name, after the stars
        Ok(self.add(kind, TextRange::new(parameter.name.range.start(), parameter.range.end())))
    }

    fn parameters(&mut self, parameters: Option<&ra::Parameters>) -> Result<NodeId> {
        let mut posonlyargs = Vec::new();
        let mut args = Vec::new();
        let mut kwonlyargs = Vec::new();
        let mut defaults = Vec::new();
        let mut kw_defaults = Vec::new();
        let mut vararg = None;
        let mut kwarg = None;
        if let Some(parameters) = parameters {
            for parameter in &parameters.posonlyargs {
                posonlyargs.push(self.arg(&parameter.parameter)?);
                if let Some(default) = &parameter.default {
                    defaults.push(self.expr(default)?);
                }
            }
            for parameter in &parameters.args {
                args.push(self.arg(&parameter.parameter)?);
                if let Some(default) = &parameter.default {
                    defaults.push(self.expr(default)?);
                }
            }
            vararg = parameters.vararg.as_deref().map(|p| self.arg(p)).transpose()?;
            for parameter in &parameters.kwonlyargs {
                kwonlyargs.push(self.arg(&parameter.parameter)?);
                kw_defaults.push(self.opt_expr(parameter.default.as_deref())?);
            }
            kwarg = parameters.kwarg.as_deref().map(|p| self.arg(p)).transpose()?;
        }
        Ok(self.ast.add(Kind::Arguments {
            posonlyargs,
            args,
            vararg,
            kwonlyargs,
            kw_defaults,
            kwarg,
            defaults,
        }))
    }

    fn type_params(&mut self, params: Option<&ra::TypeParams>) -> Result<Vec<NodeId>> {
        let Some(params) = params else {
            return Ok(Vec::new());
        };
        params
            .type_params
            .iter()
            .map(|param| {
                let kind = match param {
                    ra::TypeParam::TypeVar(param) => Kind::TypeVar {
                        name: param.name.id.to_string(),
                        bound: self.opt_expr(param.bound.as_deref())?,
                        default_value: self.opt_expr(param.default.as_deref())?,
                    },
                    ra::TypeParam::TypeVarTuple(param) => Kind::TypeVarTuple {
                        name: param.name.id.to_string(),
                        default_value: self.opt_expr(param.default.as_deref())?,
                    },
                    ra::TypeParam::ParamSpec(param) => Kind::ParamSpec {
                        name: param.name.id.to_string(),
                        default_value: self.opt_expr(param.default.as_deref())?,
                    },
                };
                Ok(self.add(kind, param.range()))
            })
            .collect()
    }

    fn call_arguments(&mut self, arguments: &ra::Arguments) -> Result<(Vec<NodeId>, Vec<NodeId>)> {
        let lone_generator = arguments.args.len() == 1 && arguments.keywords.is_empty();
        let mut args = Vec::with_capacity(arguments.args.len());
        for arg in &arguments.args {
            match arg {
                // ``f(x for x in y)``: CPython spans the generator over the call's parentheses
                ra::Expr::Generator(generator) if lone_generator && !generator.parenthesized => {
                    let id = self.generator(generator)?;
                    self.ast[id].loc = self.loc(arguments.range);
                    args.push(id);
                }
                _ => args.push(self.expr(arg)?),
            }
        }
        let keywords = arguments
            .keywords
            .iter()
            .map(|keyword| {
                let value = self.expr(&keyword.value)?;
                let arg = keyword.arg.as_ref().map(|arg| arg.id.to_string());
                Ok(self.add(Kind::Keyword { arg, value }, keyword.range))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((args, keywords))
    }

    fn comprehensions(&mut self, generators: &[ra::Comprehension]) -> Result<Vec<NodeId>> {
        generators
            .iter()
            .map(|generator| {
                let target = self.expr(&generator.target)?;
                let iter = self.expr(&generator.iter)?;
                let ifs = self.exprs(&generator.ifs)?;
                Ok(self.ast.add(Kind::Comprehension {
                    target,
                    iter,
                    ifs,
                    is_async: i64::from(generator.is_async),
                }))
            })
            .collect()
    }

    /// The value of a string literal; `Unsupported` for one that spells a lone
    /// surrogate (`'\\ud800'`), which a Python string holds and a Rust one cannot: the
    /// parser hands it over as U+FFFD.
    fn string_value(&self, value: &str, range: TextRange) -> Result<String> {
        if value.contains('\u{fffd}') && spells_surrogate(&self.source[range]) {
            return Err(Unsupported("a string literal with a lone surrogate".into()));
        }
        Ok(value.to_string())
    }

    /// An f-string, implicitly concatenated parts included, as one `JoinedStr`.
    ///
    /// Every run of adjacent literal pieces -- string tokens, the literal text of an
    /// f-string, the text of a `{x=}` -- becomes one `Constant` spanning the run, an
    /// empty run none; the run is `u`-kinded when its first piece is a `u'...'` token.
    fn fstring(&mut self, node: &ra::ExprFString) -> Result<NodeId> {
        let mut pieces = Vec::new();
        for part in node.value.iter() {
            match part {
                ra::FStringPartRef::Literal(literal) => pieces.push(Piece::Literal {
                    value: self.string_value(&literal.value, literal.range)?,
                    range: literal.range,
                    unicode: literal.flags.prefix() == ra::str_prefix::StringLiteralPrefix::Unicode,
                }),
                ra::FStringPartRef::FString(fstring) => {
                    if self.legacy_fstrings && self.spans_lines(fstring.range) {
                        return Err(Unsupported(
                            "a single-quoted f-string over lines before 3.12".into(),
                        ));
                    }
                    let outer = self.fstring_token.replace(fstring.range);
                    let depth = std::mem::take(&mut self.spec_depth);
                    let found = self.interpolated_pieces(&fstring.elements, &mut pieces);
                    self.fstring_token = outer;
                    self.spec_depth = depth;
                    found?;
                }
            }
        }
        let values = self.joined_values(pieces);
        let joined = self.add(Kind::JoinedStr { values: values.clone() }, node.range);
        if self.legacy_fstrings {
            let whole = self.ast[joined].loc;
            self.relocate_legacy(&values, whole);
        }
        Ok(joined)
    }

    /// The 3.11 locations of an f-string's pieces: each literal and field at the
    /// whole string, but the literal a format spec ends with at the spec, which
    /// stands at its token.
    fn relocate_legacy(&mut self, values: &[NodeId], whole: Loc) {
        for &value in values {
            self.ast[value].loc = whole;
            if let Kind::FormattedValue { format_spec: Some(spec), .. } = self.ast.kind(value) {
                let spec = *spec;
                let Kind::JoinedStr { values: pieces } = self.ast.kind(spec) else { continue };
                let pieces = pieces.clone();
                self.relocate_legacy(&pieces, whole);
                if let Some(&last) = pieces.last()
                    && matches!(self.ast.kind(last), Kind::Constant { .. })
                {
                    self.ast[last].loc = self.ast[spec].loc;
                }
            }
        }
    }

    /// Whether a single-quoted string token holds a line break no backslash escapes,
    /// which only 3.12 tokenizes inside an f-string.
    fn spans_lines(&self, token: TextRange) -> bool {
        let text = &self.source[token.start().to_usize()..token.end().to_usize()];
        let body = text.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        if body.starts_with("\"\"\"") || body.starts_with("'''") {
            return false;
        }
        let bytes = body.as_bytes();
        bytes.iter().enumerate().any(|(at, &byte)| {
            (byte == b'\r' || byte == b'\n' && (at == 0 || bytes[at - 1] != b'\r'))
                && bytes[..at].iter().rev().take_while(|&&c| c == b'\\').count() % 2 == 0
        })
    }

    /// Refuse a field 3.11 cannot tokenize: one holding a backslash, a comment or the
    /// quote that closes its f-string.
    fn check_legacy_field(&self, expression: TextRange) -> Result<()> {
        let Some(token) = self.fstring_token else { return Ok(()) };
        let text = &self.source[token.start().to_usize()..token.end().to_usize()];
        let body = text.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        let quote = if body.starts_with("\"\"\"") || body.starts_with("'''") {
            &body[..3]
        } else {
            &body[..1]
        };
        let field = &self.source[expression.start().to_usize()..expression.end().to_usize()];
        if field.contains('\\') || field.contains(quote) || comments(field) {
            return Err(Unsupported("an f-string field Python 3.11 cannot tokenize".into()));
        }
        Ok(())
    }

    fn interpolated_pieces(
        &mut self,
        elements: &ra::InterpolatedStringElements,
        pieces: &mut Vec<Piece>,
    ) -> Result<()> {
        for element in elements.iter() {
            match element {
                ra::InterpolatedStringElement::Literal(literal) => pieces.push(Piece::Literal {
                    value: self.string_value(&literal.value, literal.range)?,
                    range: literal.range,
                    unicode: false,
                }),
                ra::InterpolatedStringElement::Interpolation(interpolation) => {
                    if let Some(debug) = &interpolation.debug_text {
                        // The text between the `{` and the conversion, spec or `}`
                        let start = interpolation.range.start() + TextSize::from(1);
                        let end = start + TextSize::try_from(debug.as_str().len()).unwrap();
                        pieces.push(Piece::Literal {
                            value: debug.as_str().to_string(),
                            range: TextRange::new(start, end),
                            unicode: false,
                        });
                    }
                    pieces.push(Piece::Value(self.formatted_value(interpolation)?));
                }
            }
        }
        Ok(())
    }

    fn formatted_value(&mut self, node: &ra::InterpolatedElement) -> Result<NodeId> {
        if self.legacy_fstrings {
            self.check_legacy_field(node.expression.range())?;
            if self.spec_depth >= 2 {
                return Err(Unsupported("an f-string nested too deeply for Python 3.11".into()));
            }
        }
        let value = self.expr(&node.expression)?;
        let mut conversion = node.conversion as i64;
        // `{x=}` converts with `repr` unless it names a conversion or a format spec
        if node.debug_text.is_some()
            && node.conversion == ra::ConversionFlag::None
            && node.format_spec.is_none()
        {
            conversion = i64::from(b'r');
        }
        let format_spec = match node.format_spec.as_deref() {
            None => None,
            Some(spec) => {
                let mut pieces = Vec::new();
                self.spec_depth += 1;
                let found = self.interpolated_pieces(&spec.elements, &mut pieces);
                self.spec_depth -= 1;
                found?;
                let values = self.joined_values(pieces);
                if self.legacy_fstrings
                    && let Some(token) = self.fstring_token
                {
                    return Ok(self.add_formatted(value, conversion, values, token, node.range));
                }
                // The spec starts at its `:`
                let mut start = spec.range.start();
                if start > TextSize::from(0) && self.source.as_bytes()[start.to_usize() - 1] == b':'
                {
                    start -= TextSize::from(1);
                }
                let range = TextRange::new(start, spec.range.end());
                Some(self.add(Kind::JoinedStr { values }, range))
            }
        };
        Ok(self.add(Kind::FormattedValue { value, conversion, format_spec }, node.range))
    }

    /// A field whose format spec stands at the token it is written in (3.11).
    fn add_formatted(
        &mut self,
        value: NodeId,
        conversion: i64,
        values: Vec<NodeId>,
        token: TextRange,
        range: TextRange,
    ) -> NodeId {
        let format_spec = Some(self.add(Kind::JoinedStr { values }, token));
        self.add(Kind::FormattedValue { value, conversion, format_spec }, range)
    }

    /// The values of a `JoinedStr`: each run of literal pieces merged into a `Constant`.
    fn joined_values(&mut self, pieces: Vec<Piece>) -> Vec<NodeId> {
        let mut values = Vec::new();
        let mut run: Option<(String, TextRange, bool)> = None;
        for piece in pieces {
            match piece {
                Piece::Literal { value, range, unicode } => match &mut run {
                    Some((text, span, _)) => {
                        text.push_str(&value);
                        *span = TextRange::new(span.start(), range.end());
                    }
                    None => run = Some((value, range, unicode)),
                },
                Piece::Value(node) => {
                    if let Some(run) = run.take() {
                        values.extend(self.literal_run(run));
                    }
                    values.push(node);
                }
            }
        }
        if let Some(run) = run {
            values.extend(self.literal_run(run));
        }
        values
    }

    fn literal_run(&mut self, (text, range, unicode): (String, TextRange, bool)) -> Option<NodeId> {
        if text.is_empty() {
            return None;
        }
        let kind = unicode.then(|| "u".to_string());
        Some(self.add(Kind::Constant { value: Constant::Str(text), kind }, range))
    }

    fn generator(&mut self, node: &ra::ExprGenerator) -> Result<NodeId> {
        let elt = self.expr(&node.elt)?;
        let generators = self.comprehensions(&node.generators)?;
        Ok(self.add(Kind::GeneratorExp { elt, generators }, node.range))
    }

    fn expr(&mut self, expr: &ra::Expr) -> Result<NodeId> {
        let range = expr.range();
        let kind = match expr {
            ra::Expr::BoolOp(node) => Kind::BoolOp {
                op: match node.op {
                    ra::BoolOp::And => BoolOperator::And,
                    ra::BoolOp::Or => BoolOperator::Or,
                },
                values: self.exprs(&node.values)?,
            },
            ra::Expr::Named(node) => {
                Kind::NamedExpr { target: self.expr(&node.target)?, value: self.expr(&node.value)? }
            }
            ra::Expr::BinOp(node) => Kind::BinOp {
                left: self.expr(&node.left)?,
                op: operator(node.op),
                right: self.expr(&node.right)?,
            },
            ra::Expr::UnaryOp(node) => Kind::UnaryOp {
                op: match node.op {
                    ra::UnaryOp::Invert => UnaryOperator::Invert,
                    ra::UnaryOp::Not => UnaryOperator::Not,
                    ra::UnaryOp::UAdd => UnaryOperator::UAdd,
                    ra::UnaryOp::USub => UnaryOperator::USub,
                },
                operand: self.expr(&node.operand)?,
            },
            ra::Expr::Lambda(node) => Kind::Lambda {
                args: self.parameters(node.parameters.as_deref())?,
                body: self.expr(&node.body)?,
            },
            ra::Expr::If(node) => Kind::IfExp {
                test: self.expr(&node.test)?,
                body: self.expr(&node.body)?,
                orelse: self.expr(&node.orelse)?,
            },
            ra::Expr::Dict(node) => {
                let mut keys = Vec::with_capacity(node.items.len());
                let mut values = Vec::with_capacity(node.items.len());
                for item in &node.items {
                    keys.push(self.opt_expr(item.key.as_ref())?);
                    values.push(self.expr(&item.value)?);
                }
                Kind::Dict { keys, values }
            }
            ra::Expr::Set(node) => Kind::Set { elts: self.exprs(&node.elts)? },
            ra::Expr::ListComp(node) => Kind::ListComp {
                elt: self.expr(&node.elt)?,
                generators: self.comprehensions(&node.generators)?,
            },
            ra::Expr::SetComp(node) => Kind::SetComp {
                elt: self.expr(&node.elt)?,
                generators: self.comprehensions(&node.generators)?,
            },
            ra::Expr::DictComp(node) => Kind::DictComp {
                key: match node.key.as_deref() {
                    Some(key) => self.expr(key)?,
                    None => return Err(Unsupported("dict comprehension without a key".into())),
                },
                value: Some(self.expr(&node.value)?),
                generators: self.comprehensions(&node.generators)?,
            },
            ra::Expr::Generator(node) => return self.generator(node),
            ra::Expr::Await(node) => Kind::Await { value: self.expr(&node.value)? },
            ra::Expr::Yield(node) => Kind::Yield { value: self.opt_expr(node.value.as_deref())? },
            ra::Expr::YieldFrom(node) => Kind::YieldFrom { value: self.expr(&node.value)? },
            ra::Expr::Compare(node) => {
                let (first, rest) = node.operands.split_first().expect("a comparison operand");
                Kind::Compare {
                    left: self.expr(first)?,
                    ops: node.ops.iter().map(|&op| cmp_operator(op)).collect(),
                    comparators: self.exprs(rest)?,
                }
            }
            ra::Expr::Call(node) => {
                let func = self.expr(&node.func)?;
                let (args, keywords) = self.call_arguments(&node.arguments)?;
                Kind::Call { func, args, keywords }
            }
            ra::Expr::FString(node) => return self.fstring(node),
            ra::Expr::TString(_) => return Err(Unsupported("t-string".into())),
            ra::Expr::StringLiteral(node) => Kind::Constant {
                value: Constant::Str(self.string_value(node.value.to_str(), range)?),
                kind: node.value.is_unicode().then(|| "u".to_string()),
            },
            ra::Expr::BytesLiteral(node) => {
                Kind::Constant { value: Constant::Bytes(node.value.bytes().collect()), kind: None }
            }
            ra::Expr::NumberLiteral(node) => Kind::Constant {
                value: match &node.value {
                    ra::Number::Int(_) => Constant::Int(self.int_literal(range)?),
                    ra::Number::Float(value) => Constant::Float(*value),
                    ra::Number::Complex { real, imag } => {
                        Constant::Complex { real: *real, imag: *imag }
                    }
                },
                kind: None,
            },
            ra::Expr::BooleanLiteral(node) => {
                Kind::Constant { value: Constant::Bool(node.value), kind: None }
            }
            ra::Expr::NoneLiteral(_) => Kind::Constant { value: Constant::None, kind: None },
            ra::Expr::EllipsisLiteral(_) => {
                Kind::Constant { value: Constant::Ellipsis, kind: None }
            }
            ra::Expr::Attribute(node) => Kind::Attribute {
                value: self.expr(&node.value)?,
                attr: node.attr.id.to_string(),
                ctx: context(node.ctx)?,
            },
            ra::Expr::Subscript(node) => Kind::Subscript {
                value: self.expr(&node.value)?,
                slice: self.expr(&node.slice)?,
                ctx: context(node.ctx)?,
            },
            ra::Expr::Starred(node) => {
                Kind::Starred { value: self.expr(&node.value)?, ctx: context(node.ctx)? }
            }
            ra::Expr::Name(node) => Kind::Name { id: node.id.to_string(), ctx: context(node.ctx)? },
            ra::Expr::List(node) => {
                Kind::List { elts: self.exprs(&node.elts)?, ctx: context(node.ctx)? }
            }
            ra::Expr::Tuple(node) => {
                Kind::Tuple { elts: self.exprs(&node.elts)?, ctx: context(node.ctx)? }
            }
            ra::Expr::Slice(node) => Kind::Slice {
                lower: self.opt_expr(node.lower.as_deref())?,
                upper: self.opt_expr(node.upper.as_deref())?,
                step: self.opt_expr(node.step.as_deref())?,
            },
            ra::Expr::IpyEscapeCommand(_) => return Err(Unsupported("IPython escape".into())),
        };
        Ok(self.add(kind, range))
    }

    /// An integer literal's value, from its spelling (Ruff keeps a too-large one as text).
    fn int_literal(&self, range: TextRange) -> Result<Int> {
        let text: String = self.source[range].chars().filter(|&c| c != '_').collect();
        let lower = text.to_ascii_lowercase();
        let (digits, radix) = if let Some(rest) = lower.strip_prefix("0x") {
            (rest, 16)
        } else if let Some(rest) = lower.strip_prefix("0o") {
            (rest, 8)
        } else if let Some(rest) = lower.strip_prefix("0b") {
            (rest, 2)
        } else {
            (lower.as_str(), 10)
        };
        if let Ok(value) = i64::from_str_radix(digits, radix) {
            return Ok(Int::Small(value));
        }
        decimal_digits(digits, radix)
            .map(Int::Big)
            .ok_or_else(|| Unsupported(format!("integer literal {text}")))
    }

    fn pattern(&mut self, pattern: &ra::Pattern) -> Result<NodeId> {
        let range = pattern.range();
        let kind = match pattern {
            ra::Pattern::MatchValue(node) => Kind::MatchValue { value: self.expr(&node.value)? },
            ra::Pattern::MatchSingleton(node) => Kind::MatchSingleton {
                value: match node.value {
                    ra::Singleton::None => Constant::None,
                    ra::Singleton::True => Constant::Bool(true),
                    ra::Singleton::False => Constant::Bool(false),
                },
            },
            ra::Pattern::MatchSequence(node) => Kind::MatchSequence {
                patterns: node.patterns.iter().map(|p| self.pattern(p)).collect::<Result<_>>()?,
            },
            ra::Pattern::MatchMapping(node) => Kind::MatchMapping {
                keys: self.exprs(&node.keys)?,
                patterns: node.patterns.iter().map(|p| self.pattern(p)).collect::<Result<_>>()?,
                rest: node.rest.as_ref().map(|rest| rest.id.to_string()),
            },
            ra::Pattern::MatchClass(node) => Kind::MatchClass {
                cls: self.expr(&node.cls)?,
                patterns: node
                    .arguments
                    .patterns
                    .iter()
                    .map(|p| self.pattern(p))
                    .collect::<Result<_>>()?,
                kwd_attrs: node.arguments.keywords.iter().map(|k| k.attr.id.to_string()).collect(),
                kwd_patterns: node
                    .arguments
                    .keywords
                    .iter()
                    .map(|k| self.pattern(&k.pattern))
                    .collect::<Result<_>>()?,
            },
            ra::Pattern::MatchStar(node) => {
                Kind::MatchStar { name: node.name.as_ref().map(|name| name.id.to_string()) }
            }
            ra::Pattern::MatchAs(node) => Kind::MatchAs {
                pattern: node.pattern.as_deref().map(|p| self.pattern(p)).transpose()?,
                name: node.name.as_ref().map(|name| name.id.to_string()),
            },
            ra::Pattern::MatchOr(node) => Kind::MatchOr {
                patterns: node.patterns.iter().map(|p| self.pattern(p)).collect::<Result<_>>()?,
            },
        };
        Ok(self.add(kind, range))
    }
}

/// The offset before the whitespace (and line continuations) that end at `index`.
fn skip_space_back(bytes: &[u8], mut index: usize) -> usize {
    loop {
        while index > 0 && matches!(bytes[index - 1], b' ' | b'\t' | b'\x0c') {
            index -= 1;
        }
        // A backslash continuation: ``def \`` + newline + name
        if index >= 2 && bytes[index - 1] == b'\n' && bytes[index - 2] == b'\\' {
            index -= 2;
        } else if index >= 3 && &bytes[index - 3..index] == b"\\\r\n" {
            index -= 3;
        } else {
            return index;
        }
    }
}

/// The decimal spelling of an unsigned integer written in `radix`.
fn decimal_digits(digits: &str, radix: u32) -> Option<String> {
    // Little-endian limbs of 10^9
    let mut limbs: Vec<u64> = vec![0];
    for c in digits.chars() {
        let digit = u64::from(c.to_digit(radix)?);
        let mut carry = digit;
        for limb in limbs.iter_mut() {
            let value = *limb * u64::from(radix) + carry;
            *limb = value % 1_000_000_000;
            carry = value / 1_000_000_000;
        }
        while carry > 0 {
            limbs.push(carry % 1_000_000_000);
            carry /= 1_000_000_000;
        }
    }
    let mut out = limbs.last().unwrap().to_string();
    for limb in limbs.iter().rev().skip(1) {
        out.push_str(&format!("{limb:09}"));
    }
    Some(out)
}

fn operator(op: ra::Operator) -> Operator {
    match op {
        ra::Operator::Add => Operator::Add,
        ra::Operator::Sub => Operator::Sub,
        ra::Operator::Mult => Operator::Mult,
        ra::Operator::MatMult => Operator::MatMult,
        ra::Operator::Div => Operator::Div,
        ra::Operator::Mod => Operator::Mod,
        ra::Operator::Pow => Operator::Pow,
        ra::Operator::LShift => Operator::LShift,
        ra::Operator::RShift => Operator::RShift,
        ra::Operator::BitOr => Operator::BitOr,
        ra::Operator::BitXor => Operator::BitXor,
        ra::Operator::BitAnd => Operator::BitAnd,
        ra::Operator::FloorDiv => Operator::FloorDiv,
    }
}

fn cmp_operator(op: ra::CmpOp) -> CmpOperator {
    match op {
        ra::CmpOp::Eq => CmpOperator::Eq,
        ra::CmpOp::NotEq => CmpOperator::NotEq,
        ra::CmpOp::Lt => CmpOperator::Lt,
        ra::CmpOp::LtE => CmpOperator::LtE,
        ra::CmpOp::Gt => CmpOperator::Gt,
        ra::CmpOp::GtE => CmpOperator::GtE,
        ra::CmpOp::Is => CmpOperator::Is,
        ra::CmpOp::IsNot => CmpOperator::IsNot,
        ra::CmpOp::In => CmpOperator::In,
        ra::CmpOp::NotIn => CmpOperator::NotIn,
    }
}

/// Whether string source spells a surrogate code point with a `\\u` or `\\U` escape.
fn spells_surrogate(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'\\' {
            index += 1;
            continue;
        }
        let digits = match bytes.get(index + 1) {
            Some(b'u') => 4,
            Some(b'U') => 8,
            _ => {
                // Skip the escaped character, a backslash included
                index += 2;
                continue;
            }
        };
        let hex = text.get(index + 2..index + 2 + digits);
        if let Some(code) = hex.and_then(|hex| u32::from_str_radix(hex, 16).ok())
            && (0xd800..=0xdfff).contains(&code)
        {
            return true;
        }
        index += 2;
    }
    false
}

fn context(ctx: ra::ExprContext) -> Result<ExprContext> {
    match ctx {
        ra::ExprContext::Load => Ok(ExprContext::Load),
        ra::ExprContext::Store => Ok(ExprContext::Store),
        ra::ExprContext::Del => Ok(ExprContext::Del),
        ra::ExprContext::Invalid => Err(Unsupported("invalid expression context".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruff_python_ast::PySourceType;

    const SOURCE: &str = "\
import math
from pynecore.lib import close

def main(length: int = 14):
    label = f\"{close:.2f} {length}\"
    if close > 0:
        return {'value': math.sqrt(close)}
    elif length:
        pass
";

    fn same(left: &(Ast, NodeId), right: &(Ast, NodeId)) -> bool {
        left.1 == right.1
            && left.0.len() == right.0.len()
            && (0..left.0.len() as u32).all(|index| left.0[NodeId(index)] == right.0[NodeId(index)])
    }

    #[test]
    fn a_parsed_module_lowers_as_the_source_parses() {
        let parsed = ruff_python_parser::parse_unchecked_source(SOURCE, PySourceType::Python);
        assert!(parsed.has_valid_syntax());
        for python in [(3, 11), (3, 12), (3, 15)] {
            let lowered = lower_module_as(parsed.syntax(), SOURCE, python).unwrap();
            let reparsed = parse_module_as(SOURCE, python).unwrap();
            assert!(same(&lowered, &reparsed), "{python:?}");
        }
        let legacy = lower_module_as(parsed.syntax(), SOURCE, (3, 11)).unwrap();
        let current = lower_module_as(parsed.syntax(), SOURCE, (3, 12)).unwrap();
        assert!(!same(&legacy, &current));
    }

    #[test]
    fn a_recovered_module_lowers_what_it_can() {
        let source = "x = 1\ny = (\n";
        assert!(parse_module_as(source, (3, 12)).is_err());
        let parsed = ruff_python_parser::parse_unchecked_source(source, PySourceType::Python);
        assert!(parsed.has_invalid_syntax());
        let _ = lower_module_as(parsed.syntax(), source, (3, 12));
        let source = "x = \n";
        let parsed = ruff_python_parser::parse_unchecked_source(source, PySourceType::Python);
        assert!(lower_module_as(parsed.syntax(), source, (3, 12)).is_err());
    }
}
