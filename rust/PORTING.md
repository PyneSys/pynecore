# Porting map of the remaining steps

The order the remaining Python steps are ported in, and why. Line references
are to `src/pynecore/transformers/` unless noted; they drift, so treat them as
pointers.

## Shared prerequisites

| Id | What                                         | Needed by                                              |
|----|----------------------------------------------|--------------------------------------------------------|
| F1 | Core of `pine_type_rules.py`                 | ConstFold, ExportCapture, ImplicitConversion, SecuritySlice, PineType |
| F2 | `pine_qualifier.py` + more `lib_types.json`  | ExportCapture, PineType                                |
| F3 | The `_pine_types` table across the boundary  | Every native step after PineType                       |
| F4 | SHA-1, shortest float digits, shallow copy   | Security, ConstFold, SecuritySlice                     |

- **F1.** Pine types are strings: scalars `i f b s c o v ? *`, shaped
  `a:` / `m:` / `M:` / `T:` / `o:<module>#Name`. Port `join`, `binop_type`,
  `unaryop_type`, `compare_type`, the `annotation_type` family,
  `LIB_TYPE_OVERRIDES`, `BUILTIN_CALL_TYPES` and the stamp accessors
  (`stamp_lowering`). Hermetic. Ported as `crates/pyne-transform/src/pine_type_rules.rs`,
  gated against the Python module by `tests/t00_pynecore/t00_transform/t80_native_parity/test_138_native_type_rules.py`
  through `_native._rules`.
- **F2.** Ported as `crates/pyne-transform/src/pine_qualifier.rs`; `data.rs` carries
  the `routes`, `classes` and `scalar_classes` sections of `lib_types.json` whole,
  and of `names` the fields a native step reads so far (`data::LibName`: kind,
  value type, callable, return types). Both are gated against Python by
  `tests/t00_pynecore/t00_transform/t80_native_parity/test_139_native_qualifier.py` through `_native._qualifier`
  and `_native._data`. PineType needs the rest of `names` (parameters, defaults).
- **F3.** The module's `_pine_types` (a `PineTypeTable` dataclass) crosses the
  bridge one of two ways, chosen per run:
  - **Handed through** (`Value::Opaque`), the very Python object handed back, when
    no step of the run reads the table (every port so far). Any other stamp that is
    no plain builtin value goes the same way; the rest (`_pine_ty`, `_pine_pin(s)`,
    `_pine_vector`, `_pine_varying`, `_pine_widen*`, `_pine_series_len(s)`) are
    plain values and node references.
  - **Owned natively** (`Value::Native`): `crates/pyne-transform/src/pine_type_table.rs`
    mirrors the table and every dataclass it holds (`Unknown`, `Binding`, `FuncSig`,
    `ContextKey`, `ContextResult`, `CallSite`, `Diag`, `DepRecord`, `ExportSig`,
    `ClassSig`, and `ImplSig` from `pine_type_rules.rs`) field for field; a `dict`
    is an `IndexMap` (insertion order kept), a `frozenset` a `BTreeSet`. The tree
    keeps the object in a type-erased slot of the arena (`Ast::add_native`,
    `Ast::native::<PineTypeTable>`), so `pyne-ast` stays free of the transform's
    types and the WASM host of Python. The bridge converts a Python table into
    one when a step of the run is listed in `TYPE_TABLE_READERS`
    (`FromPython::native_type_tables`: strict, an unexpected type answers
    `Unsupported`), and turns any native table, converted or built by a native
    step, into a real `PineTypeTable` of the same classes, values, container types
    and order (`crates/pyne-transform-py/src/type_table.rs`), which
    `function_isolation`, `module_interface.build_interface` and the import hook
    read as they read the Python pass's own. `native.describe` writes a dataclass
    field by field, so `verify` compares a native table by value. A native
    PineType stamps the module with `Ast::add_native(table)`; a native reader
    joins `TYPE_TABLE_READERS`.

  `node_ids.rs` ports `assign_node_ids`: the operator and context objects take an
  id from the count though they are no arena nodes. Both are gated against Python
  by `tests/t00_pynecore/t00_transform/t80_native_parity/test_142_native_type_table.py` (`_native._type_table`,
  `_native._node_ids`) over the corpus and a two-module library that fills every
  field. The interface payload (`module_interface.interface_payload`) is no shape
  for the table: it serializes a `ModuleInterface`, which `build_interface`
  derives from the tree and a projection of the table (exports, classes,
  extensions, the suppression message); bindings, contexts, call sites,
  diagnostics, groups, dependency records and call positions do not travel in it.
  Its `ExportSig`/`ClassSig` JSON fits the native types as they are, for the Host
  method that will hand an imported module's interface to a native PineType.
- **Digest closures.** `native._closure` follows `transformers` imports
  transitively. Before porting, cut couplings that would stale a port on
  unrelated edits:
  - ConstFold's closure covers `lib/math.py`, `core/fdlibm.py`,
    `core/safe_convert.py`, `pine_type_rules.py`: correct, those decide its output.

## Steps, in porting order

1. **ImplicitConversion** (S). Hermetic; reads `_pine_widen`, `_pine_widen_site`,
   `_pine_na_class`, `_pine_ty`. Needs F1, F3. Ported as `steps/implicit_conversion.rs`;
   it never reads the `PineTypeTable`.
2. **ExportCapture** (M). Ported. The imported modules are located and read
   through `Host::module_origin` (`export_capture.module_origin`) and
   `Host::read_source` (`source_read.stable_source` plus `path.resolve()`),
   and parsed into the same arena; a source the native parser or the UTF-8 check
   does not take answers `Unsupported`. The WASM host answers both from the files
   its request carries (see *A host without Python*).
3. **ConstFold** (M-L). Bakes numerics into the tree:
   - `core/fdlibm.py` (all nine public functions and their kernels): port it, do
     not use the `libm` crate (musl's exp/log/pow are not fdlibm 5.3); gate against
     Python over millions of arguments as `test_016_native_math_matches_python`
     does for the Cython twin;
   - the `lib.math` folds (`sqrt`, `abs`, `floor`/`ceil` returning float, `max`/
     `min` with Python's mixed compare, Kahan `avg`, `sign`, `todegrees`/
     `toradians`, `round` — whose precision path uses the platform `pow` natively
     and a correctly rounded `10**y` in WebAssembly (`pow10.rs`), with an exact tie
     check over big limbs);
   - Pine int semantics for `+ - * / %` (`safe_mod`): a Pine int is a double, so
     an int literal and int arithmetic are `f64` (the literal rounded to the
     nearest double, ties to even; one that rounds to infinity is a domain edge
     and stays in the code), and an int is embedded as the Python int of the
     double's exact value, its exact decimal digits (`Int::Big`) beyond `i64`;
   - `quantize_embed`: shortest digits, round-down at 1e-16 with an exact binary
     tie check (fits in `u128`), correctly rounded parse.

   Ported as `steps/const_fold.rs` with `fdlibm.rs`. The fdlibm port and
   `quantize_embed` are gated bit for bit by `test_141_native_fdlibm`
   (`PYNE_FDLIBM_SWEEP=2000000` for the full sweep), the evaluation and the step
   by `test_140_native_const_fold`. The one numeric `Unsupported` is the rare
   `10**y` a WebAssembly build cannot round with certainty.
4. **Security** (XL, 4.4k lines). Ported as `steps/security/`: `collection`
   (call arguments, the simple-chain / hoistable-binding rules, the
   history-reference rule behind `closed_shift`), `builders`, `rewrite` (the
   per-function lowering), `lift` (the cross-function signal lift and the
   reachability rules), `groups` (`always_read`, `signal_per_bar`, the feed
   groups), the module visit with the registry in `mod.rs`, and `dependencies`,
   the port of `security_dependencies.py` (`_DependencyAnalyzer`, which the slice
   pass reuses). The sec id prefix is `sha1(module path)[:8]`, the path taken from
   the module's `_module_file_path` stamp as in Python, the digest from
   `crate::sha1` (written out: a few dozen lines, nothing extra for the WebAssembly
   build; it covers F4's SHA-1). Its closure was cut to leaf modules
   (`script_entry`, `factory_fields`, `lib_series_attrs`, `security_dependencies`).
   Gated by `tests/t00_pynecore/t00_transform/t80_native_parity/test_143_native_security.py`. `Unsupported`:
   more than one write site the analysis's site walk never reaches (Python numbers
   them in string-set order, which follows the hash seed), a `__hist_N__` temp
   spelled with a non-ASCII digit, and a `_module_file_path` that is no str.
5. **SecuritySlice** (L, 2.8k lines). Ported as `steps/security_slice/`: `facts`
   (the reads / writes / mutations of `main()`'s statements and of the functions it
   reaches, the alias classes, the slice), `reach` (whether a write runs on every
   execution of the child's code, the `varip` scan behind `closed_shift`), `forcer`
   (the rewrite making a guarded write unconditional) and the module visit in
   `mod.rs`. It reuses the lexical half of the dependency analyzer
   (`DependencyAnalyzer::scopes_only`, `lookup_func_from`) and reads `_pine_ty`
   stamps only, never the `PineTypeTable`. `PYNE_NO_SECURITY_SLICE` crosses the
   bridge as `Context::security_slice_disabled`, which `native._context` reads from
   `emission_settings.security_slice_disabled()` where the Python step reads it.
   The Python step builds several clones of one module from parts of `main()` copied
   and located once (`_CloneSource`), which yields the clone `_build_clone` builds
   whenever it is used, so the port always builds it the latter way. `VARIP_TYPES`
   moved into the leaf `varip_types.py`, so the closure no longer holds
   `persistent.py` and `slot_layout.py`. Gated by `test_143_native_security.py`
   (typed and untyped inputs, the slicing on and off). Nothing answers
   `Unsupported`.
6. **PineType** (XXL, ~11k lines in its closure). `assign_node_ids` stamps
   `_pine_nid` in preorder on every node; `_Inference` (scopes, statements and
   the loop fixpoint, definitions and per-call-site contexts, expressions,
   qualifiers, lib / user / method calls and overload groups, cross-module calls,
   instance vectors) stamps `_pine_ty`, `_pine_pin(s)`, `_pine_vector`,
   `_pine_varying`, `_pine_widen*`, `_pine_na_class`, `_pine_series_len(s)` and
   builds the `PineTypeTable`. Ported as `steps/pine_type/`, one module per part
   of `_Inference`: `mod` (the engine state, frames, stamping, the entry point),
   `facts` (the module-level helpers of `pine_type_infer.py`), `collect` (imports,
   classes, definitions), `stmts` (statements, the loop fixpoint, stores), `defs`
   (definitions, call-site contexts, signatures), `exprs` (expressions and
   qualifiers), `lib_calls`, `user_calls` (user and method calls, overload
   groups), `imports` (imported callees and dependency records), `finish`
   (instance vectors, window machines, widen sites, pin suppression) and `report`
   (`pine_type_report.py`); `unparse.rs` is `ast.unparse` for expressions as the host's
   interpreter (`Host::python`, 3.11 to 3.14) writes them, its printability table
   the generated `python_names.json`. The lib names come from the compiled `lib_types.json`
   (`data::lib_entries`). Cross-module analysis asks the Host, whose Python side
   calls the functions the Python pass calls: `interface` (`module_interface.lookup`,
   sent as the JSON of `dataclasses.asdict` of the interface and of its
   `dep_record`), `closes_cycle`, `begin_analysis` / `end_analysis`
   (`analysing_scope`), `module_spec_origin` and `package_member`
   (`module_paths`); the standard library is the generated `python_names.json`.
   A host without Python answers them by transforming the dependency natively (see
   *A host without Python*).
   `_overload_groups` and the hops of `_declares_method` were sets whose order
   reached the table; they are ordered now. `module_interface` types the layout
   `routes_digest` reads with a protocol, so `slot_layout.py` is out of the
   closure. A blank string annotation, or one indented before its first token, is
   the `SyntaxError` it is on every interpreter. `Unsupported`: a string
   annotation the native expression parser cannot provably read as CPython does,
   `ast.unparse` of a node outside the expression subset, and any failing Host
   answer.

## Lowering steps

`pipeline.run_steps` dispatches a plain `Step` of `LOWERING` exactly as one of
`ANALYSIS`. A `Phase` is dispatched the same way, as one unit under the phase's
name (`Expression`): `crates/pyne-transform/src/phase.rs` ports `phase.py` (one
post-order traversal, `enter` hooks in rule order, then the children, then the
`leave` hooks, each handed what the previous one answered, the function-body
hooks around a `def`'s `body`), and `PHASES` declares each phase's rules with
their `user_code_only`. Every rule is also a step of `STEPS`, ported from its own
module with its own `ported.json` entry. `native.current_phases` lets a phase run
natively while the native phase declares the same rules (names, order,
`user_code_only`) and every rule is current; otherwise the phase runs in Python.
In sequential mode (`PYNE_AST_SEQUENTIAL`, `PipelineContext.sequential`) each rule
is a unit of its own, so `verify` compares every rule separately; otherwise it
compares the phase's result. The rule constructor arguments come from the context:
`pyne_mode` (`lib`), `user_code` (`pine_mod`) and `na_bool`, which crosses the
bridge with `sequential` (a phase name run with `sequential` runs its rules as
separate passes, for a host without Python). The steps that read
`ctx.slot_layout` get the layout across the boundary as described below.

**The slot layout.** `crates/pyne-transform/src/slot_layout.rs` mirrors
`slot_layout.py` (`ModuleLayout`, `ScopeLayout`, `_Slot` as `Slot` with a
`SlotKind`, the scope scan, `scope_for_function`); `Context::slot_layout` holds
the run's layout (`RefCell`, the steps fill it in place). A slot's `init` and
`max_bars_back` templates are nodes of the arena, and the definition caches
(`_segments`, `_nests`, keyed by `id()` in Python) are keyed by the definition's
`NodeId`. For a run with a step of `SLOT_LAYOUT_STEPS`, the bridge
(`crates/pyne-transform-py/src/slot_layout.rs`) converts `context['slot_layout']`
after the tree with the same `FromPython`, so a template that is a node of the
tree stays one node (strict: exact classes and field types, a `_tree` cached for
another module answers `Unsupported`), and converts the layout the steps left
back with the same `ToPython` into a new `ModuleLayout`
(`context['slot_layout_result']`); a cache entry of a definition the conversion
does not reach is dropped, since no step can ask for it. `native.run(names, tree,
ctx, layout)` replaces `layout`'s state field for field with it: the native
backend passes `ctx.slot_layout`, `verify` a fresh layout per step, which
`native.verify` compares with what the Python step left (`describe(tree,
layout)`: the scopes slot by slot with node references shared with the tree, and
what the layout answers for every definition of the tree). The WASM host starts a
request from `ModuleLayout::new(pyne_mode == "lib")`, as the import hook does.
`apply_layout` moved to `layout_emit.py`, so the layout model no longer imports
`pine_type_rules.py`.

1. **SecurityDefault**, **ExportOnce**, **UnusedSeriesDetector**. Ported as
   `steps/security_default.rs`, `steps/export_once.rs` and
   `steps/unused_series_detector.rs`; none reads the `PineTypeTable`.
   SecurityDefault's closure includes `pine_type_rules.py` (`get_ty`,
   `elements_of`, `stamp_lowering` decide its output). `Unsupported`: a `_pine_ty`
   stamp on a security read that is no string, and a `Series[...]` annotation
   whose slice is neither a name nor a node with a node `value` field (the Python
   pass would put a constant's raw value or `None` into the annotation).
2. **Series**, **VerifyClosedShift**, **Persistent**. Ported as `steps/series.rs`,
   `steps/security_closed_shift_check.rs` and `steps/persistent.rs`; none reads
   the `PineTypeTable`. Their closures were cut to what decides their output: the
   dynamic-default guard predicate lives in `dynamic_default_guard.py` (Series no
   longer covers DynamicDefault), and the `__security_contexts__` readers in
   `security_contexts.py` (VerifyClosedShift no longer covers SecuritySlice,
   Security, LibrarySeries and Persistent; ported as `steps/security/contexts.rs`).
   Series' closure includes `pine_type_rules.py` (`get_ty`, `set_ty`,
   `stamp_lowering` decide its output). `Unsupported`: a `_pine_ty` stamp that is
   neither a string nor `None` where Series types the plumbing it builds (the
   Python pass keeps such a stamp, the native `stamp_lowering` reads strings
   only), a visit inside a dynamic-default guard that answers no single node (the
   Python pass would put the answer into the body as it is), a series declaration
   in a scope the pass never entered (a `KeyError` in Python), and an int
   persistent initializer beyond the double range (`float()` of a Python int
   raises `OverflowError`).
   `Rejected`: a Series or Persistent declaration outside a function.
3. **ScriptRequirements**, **Input**, the `Expression` phase (**SafeConvert**,
   **SafeDivision**, **FloatTolerance**) and **FixLocations**. Ported as
   `steps/script_requirements.rs`, `steps/input.rs`, `steps/safe_convert.rs`,
   `steps/safe_division.rs`, `steps/float_tolerance.rs` and `steps/locations.rs`
   (`pyne_ast::locations`); none reads the `PineTypeTable` or the slot layout.
   `BUILTIN_PRICE_SERIES` moved into the leaf `price_series.py`, so Input's closure
   no longer holds `lib_series.py`; FloatTolerance's holds `core/pine_compare.py`
   (`EPSILON`), as PineTruthiness's does. `Unsupported`: a `_pine_ty` stamp that is
   no string where a rule carries it over to a new node, an opaque `pine_exact`
   stamp, a leave hook handed a list by an earlier rule, and a node with a line but no column for
   `fix_locations`. `Rejected`: an input call that is not a parameter default of
   module-level `main()` or of one of its security-slice clones, which Input tells by
   their pipeline names (the leaf `pipeline_names.py` in its closure).
4. **CallInline**. Hermetized first: the inline templates are the generated
   registry `transformers/call_inline_templates.json`, written by
   `scripts/call_inline_collector.py` (the body-shape derivation moved there from
   the step) and guarded by `tests/t00_pynecore/t00_transform/t70_pipeline/test_144_call_inline_templates.py`,
   which names the function whose template changed. Per function the registry holds
   its parameters and derived expression (a parameter read is `{"param": i}`, every
   other node its class and fields, no location: the emission is anchored at the
   call site's point, the argument subtrees keep theirs), or the builtin and
   anchors of the varargs expansion; plus the callee
   paths (`callees`), the spellings of `pine_range` (`loop_ranges`) and the varargs
   arities. The Python step builds its templates from it and proves a callee by the
   path its import map resolves to, where it compared live objects before;
   `DEFAULT_STATE_PARAM` moved into the leaf `state_param.py`, so the closure is the
   step, its registry, `ast_walk.py`, `pine_type_rules.py` and `factory_fields.py`.
   Ported as `steps/call_inline.rs`, reading the registry through
   `data::inline_templates`; it never reads the `PineTypeTable` or the slot layout.
   `Unsupported`: an `_inl_argument` marker that is no bool, a `_pine_ty` stamp on
   the call that is no string or one in the inlined expression that is neither a
   string nor `None`.
5. **FinalizeCloneDefaults**. Ported in `steps/security_slice/mod.rs` with the step
   it finishes; it shares SecuritySlice's module and digest.
6. **FunctionIsolation** and **ApplyLayout**. Ported as `steps/function_isolation.rs`
   and `steps/layout_emit.rs`; both read and fill the slot layout, and
   FunctionIsolation is the first reader of the `PineTypeTable`
   (`TYPE_TABLE_READERS`): the routes of imported callees extend the table's
   `deps`. The native backend then writes the table the steps left back into the
   module's own table object (`native.run(..., table=True)`), which the loader
   holds and bakes. `emit_layout` is a context input (`Context::emit_layout`);
   ApplyLayout hands the module back untouched without it. The isolation step was
   made hermetic first, in Python with the same emission: a Pyne module's lowering
   publishes how a call through each of its module-level names is routed
   (`ModuleInterface.call_routes`, from `module_interface.call_plan` and the slot
   layout) and where the imports it binds lead (`.reexports`), both covered by the
   routes digest, and the isolation reads them through
   `Host::call_interface` (`module_interface.lookup(..., settled=True)`) instead of
   importing the module. Builtins, keywords and the standard library are the
   generated `python_names.json` (`scripts/python_names_collector.py`, the union
   over the supported interpreters; `test_145`); the lib routes come from the
   compiled `routes` section (`Host::lib_route`). A module that publishes no
   interface (plain Python, pynecore's own modules, a package's `__init__`, a Pyne
   module without settled routes) is routed by what its source binds
   (`module_interface.static_interface`, read through `Host::read_source`): a class
   is constructed raw, an import leads on, a function takes the uniform route, and
   a name an `__init__` cannot bind is the package's submodule. No module is run,
   by either backend. The dependency tracking asks
   `Host::source_key` and `Host::source_record`. A module without a
   `_module_file_path` gets the content stamp Python gives it, the SHA-256 of its
   `ast.dump(include_attributes=True)` (`ast_dump.rs`).
   `NON_TRANSFORMABLE_FUNCTIONS` is mirrored in `function_isolation_plain.in`,
   held equal by `test_137`. `Unsupported`: a callee copy the reparse fallback
   would normalize (an identifier beyond ASCII other than the separator `·`), a
   close call without a location, a stamp of an unexpected shape
   (`_pine_pin`, `_pine_vector`, `_pine_varying`, `_pine_series_len`, a type that
   is no string), a route word outside the five, and any failing host answer.
   `Rejected`: a stateful call at module level, and (ApplyLayout) a state-carrying
   method of a class body with a decorator other than a lone `@staticmethod`.
   The methods of a class body are isolation scopes of the enclosing scope; a
   state-carrying one gets the `__state_method__` descriptor and the layout
   decorator. The native `ClassSig` carries the class-body `members` the table
   publishes.

## A host without Python

`crates/pyne-transform/src/resolver.rs` is the `Host` of a pipeline that runs
without an interpreter: the browser, through `pyne-transform-wasm`. It ports what
the Python host does for a step's questions about other modules: the registry, the
analysing marks and the dependency transforms of `module_interface` (`lookup`,
`closes_cycle`, `dep_current`, `settle`, `Compile` / `reached_back`) and the import
hook's `compile_interface` path (`source_to_code`, `_transform_module`, `_publish`,
`_lower_published`, `_settle_deps`, `_script_bool_na`, the reserved-name checks). A
Pyne dependency is analysed and lowered by the native steps in the order
`lib.rs` declares (`ANALYSIS`, `LOWERING`, held equal to `pipeline.py` by
`test_137`), and published by `module_interface.rs`, the port of
`build_interface`, `interface_digest`, `routes_shape`, `routes_digest`,
`call_plan` and `call_routes`; the digests are SHA-256 (`sha256.rs`) over the same
canonical JSON, and the routes shape is taken over the `ast.dump` text of the
interpreter the host names (`ast_dump.rs`). There is no `.pyc` to read an
interface from: every dependency is transformed once per request.

What only a file system can say comes from a `Files` source: where a dotted name's
source is, the enum capture's module search, and the files themselves with their
stat. Nothing in the pipeline runs a module, so the transform needs no interpreter
to answer anything else. The WebAssembly entry reads them from its request;
a question the request leaves open is answered "none" for the rest of the run and
returned as a `needs` list, so its caller answers every one and sends the request
again. `pyne-parse` takes the interpreter's version too (`parse_module_as`): before
3.12 an f-string has CPython 3.11's locations and refuses what 3.11 cannot tokenize.

A host can ship what a resolver works out of a fixed set of modules instead of
their source. `Resolver::prebuild` runs over the files with their bytes and
returns a `Prebuilt`: every interface its registry ends up holding (the settled
interface of each Pyne module, with every dependency transformed on the way) and
the static interface of each module. `Resolver::with_prebuilt` takes it over
files that are only found and stated, with no bytes: the interfaces are
registered as if this host had transformed the modules already, and
`read_static_interface` asks `Host::prebuilt_static_interface` before it reads a
source (the Python host answers `None`). The fields are public, so a host can
build the table into its binary as code. The enum capture still reads an imported
module's source; a host that ships a module bare has to know that module
declares no enum member the capture could find.

`rust/tools/wasm_gate.py` gates it: every corpus input runs through the whole
pipeline in the WebAssembly module and through the Python pipeline with
`compile_interface` as its analyser; the gate answers each `needs` from this
interpreter and file system. The dumps must be equal, a rejection must be one on
both sides, and no input may be declined. It holds on every supported interpreter.
