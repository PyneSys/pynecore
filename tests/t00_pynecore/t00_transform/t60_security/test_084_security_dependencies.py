"""
@pyne

request.security dependency analysis: depends records, back edges and taint
"""
import ast

from pynecore.transformers.security import SecurityTransformer
from pynecore.transformers.security_instantiation import SecurityInstantiationTransformer


def _transform_tree(source: str) -> ast.Module:
    """Parse source, apply SecurityTransformer, return AST tree."""
    tree = ast.parse(source)
    tree = SecurityTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    return tree


def _find_func(tree: ast.Module, name: str = 'main') -> ast.FunctionDef:
    """Find a FunctionDef by name in the module body."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"FunctionDef '{name}' not found")


def _find_contexts(tree: ast.Module) -> ast.Assign:
    """Find the __security_contexts__ assignment in the module body."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == '__security_contexts__':
                return node
    raise AssertionError("__security_contexts__ not found")


def _sec_meta(source: str, instantiate: bool = False) -> dict[str, dict]:
    """Transform ``source`` and return per-context metadata.

    Contexts are keyed by their timeframe literal (every fixture below uses a
    distinct one), and ``depends`` entries are translated to the same keys, so
    the assertions stay readable instead of carrying opaque sec ids.
    """
    tree = ast.parse(source)
    if instantiate:
        tree = SecurityInstantiationTransformer().visit(tree)
    tree = SecurityTransformer().visit(tree)
    ast.fix_missing_locations(tree)

    ctx_assign = _find_contexts(tree)
    tf_of: dict[str, str] = {}
    raw: dict[str, dict] = {}
    for key, val in zip(ctx_assign.value.keys, ctx_assign.value.values):
        entry: dict = {}
        for k, v in zip(val.keys, val.values):
            if k.value == 'depends':
                entry['depends'] = [e.value for e in v.elts]
            elif k.value == 'late_reads':
                entry['late_reads'] = [e.value for e in v.elts]
            elif k.value == 'in_loop':
                entry['in_loop'] = v.value
            elif k.value == 'timeframe' and isinstance(v, ast.Constant):
                tf_of[key.value] = v.value
        raw[key.value] = entry

    return {
        tf_of.get(sid, sid): {
            'depends': sorted(tf_of.get(d, d) for d in entry.get('depends', [])),
            'late_reads': sorted(tf_of.get(d, d) for d in entry.get('late_reads', [])),
            'in_loop': entry.get('in_loop', False),
        }
        for sid, entry in raw.items()
    }


def __test_depends_longer_chain_is_direct_only__(log):
    """A three-link chain records DIRECT producers only.

    The transitive closure is the runtime's business.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.sma(a, 3))
    c = lib.request.security(lib.syminfo.tickerid, "M", lib.ta.sma(b, 3))
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == ['D']
    assert meta['M']['depends'] == ['W']
    log.info("chain dependency OK")


def __test_back_edge_onto_later_site_is_dropped__(log):
    """A value carried back from a LATER site is not a dependency.

    The consumer's write would block on a producer whose site the chart has not
    reached yet, and in the historical warmup batch that stops the very write
    that releases the round. Such a value can only be a previous-bar carry, so
    the edge is dropped and the child reads the default.
    """
    source = """
def main():
    acc = 0.0
    b = lib.request.security(lib.syminfo.tickerid, "W", acc)
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    acc = acc + a
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == []
    assert meta['D']['depends'] == []
    log.info("back edge dropped OK")


def __test_depends_implicit_flow_via_if_condition__(log):
    """A write block standing under a tainted condition depends on it.

    It does so even though no value flows into the expression.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    if a > 0:
        b = lib.request.security(lib.syminfo.tickerid, "W", lib.close)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("implicit flow OK")


def __test_depends_alias_through_container__(log):
    """Mutating a container through an alias taints the container itself."""
    source = """
def main():
    box = lib.array.new_float()
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    alias = box
    lib.array.push(alias, a)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.get(box, 0))
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("alias/mutation flow OK")


def __test_depends_through_user_function__(log):
    """Both directions of a user call carry taint.

    The callee's return value and the arguments the caller passes in both carry it.
    """
    source = """
def producer():
    return lib.request.security(lib.syminfo.tickerid, "D", lib.close)
def scale(x):
    return x * 2
def main():
    p = producer()
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.sma(p, 3))
    c = lib.request.security(lib.syminfo.tickerid, "M", scale(b))
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    assert meta['M']['depends'] == ['W']
    log.info("user function flow OK")


def __test_depends_tainted_return_taints_what_follows__(log):
    """A ``return`` taken under a tainted condition taints everything after it."""
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    if a > 0:
        return
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.close)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("tainted return OK")


def __test_depends_unhandled_construct_falls_back_to_all__(log):
    """An unmodelled construct in a scope makes its writes depend on every earlier context.

    Every EARLIER-sited context counts (safe over-approximation).
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.close)
    c = lib.request.security(lib.syminfo.tickerid, "M", lib.close)
    try:
        lib.plot(a)
    except Exception:
        lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == ['D']
    assert meta['M']['depends'] == ['D', 'W']
    log.info("fallback to all earlier sids OK")


def __test_depends_field_only_class_is_modelled__(log):
    """A Pine ``type`` (a class of field declarations) keeps the analysis precise.

    Its body runs at import, before any security value exists.
    """
    source = """
from pynecore import lib

@udt
class Level:
    top: float = lib.na(float)
    bot: float = lib.na(float)

LENGTH = 9

def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.ema(lib.close, LENGTH))
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.ema(lib.high, LENGTH))
    lvl = Level(top=a, bot=b)
    lib.plot(lvl.top)
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == []
    log.info("field-only class keeps the dependencies precise")


def __test_depends_compiler_field_factory_is_modelled__(log):
    """A lowered bool field factory reading only the reserved helper keeps the class a record.

    The bool field default is lowered to ``field(default_factory=lambda: ...)`` reading only
    the lowering's reserved helper.
    """
    source = """
from pynecore import lib
from dataclasses import field as __pyne_field·__
from pynecore.types.na import new_bool_na as __pyne_bool_na·__

@udt
class Flag:
    on: bool = __pyne_field·__(default_factory=lambda: __pyne_bool_na·__())

LENGTH = 9

def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.ema(lib.close, LENGTH))
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.ema(lib.high, LENGTH))
    lib.plot(a + b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == []
    log.info("compiler field factory keeps the dependencies precise")


def __test_depends_factory_reading_a_script_name_falls_back__(log):
    """A factory lambda reading a name the script can bind stays unmodelled."""
    source = """
from pynecore import lib
from dataclasses import field as __pyne_field·__

@udt
class Flag:
    on: float = __pyne_field·__(default_factory=lambda: LENGTH)

LENGTH = 9

def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.ema(lib.close, LENGTH))
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.ema(lib.high, LENGTH))
    lib.plot(a + b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("factory reading a script name falls back")


def __test_depends_break_taints_the_whole_loop_body__(log):
    """A tainted ``break`` makes the whole loop body conditional on it.

    It decides whether the body runs again, so the statements before it are included.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    total = 0.0
    for i in range(10):
        b = lib.request.security(lib.syminfo.tickerid, "W", lib.close)
        total += b
        if a > 0:
            break
    lib.plot(total)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("break taint covers the loop body it can cut short")


def __test_depends_break_taints_a_later_write__(log):
    """A write placed after the loop does run conditionally on the ``break``."""
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    for i in range(3):
        if a > 0:
            break
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.close)
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("break taint reaches the following write")


def __test_depends_collection_reader_leaves_the_container_alone__(log):
    """A tainted ``array.get`` index taints the returned VALUE, never the array."""
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    store = lib.array.new_float(4, 0.0)
    value = lib.array.get(store, a)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.size(store))
    c = lib.request.security(lib.syminfo.tickerid, "M", value)
    lib.plot(b + c)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == []
    assert meta['M']['depends'] == ['D']
    log.info("reader keeps the index out of the container")


def __test_depends_mutator_writes_back_index_and_value__(log):
    """``array.set`` taints the array with both the stored value and its index.

    The position it writes at decides which slot a later read observes, so both are part of
    what the array holds.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    at_index = lib.array.new_float(4, 0.0)
    lib.array.set(at_index, a, 1.0)
    of_value = lib.array.new_float(4, 0.0)
    lib.array.set(of_value, 0, a)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.size(at_index))
    c = lib.request.security(lib.syminfo.tickerid, "M", lib.array.size(of_value))
    lib.plot(b + c)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    assert meta['M']['depends'] == ['D']
    log.info("mutator writes back its index as well as its value")


def __test_depends_map_put_stores_key_and_value__(log):
    """``map.put`` taints the map with both its key and its value.

    A map hands its keys back out, so a tainted key is part of what the map holds.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    of_key = lib.map.new()
    lib.map.put(of_key, a, 1.0)
    of_value = lib.map.new()
    lib.map.put(of_value, 1.0, a)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.size(lib.map.keys(of_key)))
    c = lib.request.security(lib.syminfo.tickerid, "M", lib.map.size(of_value))
    lib.plot(b + c)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    assert meta['M']['depends'] == ['D']
    log.info("map.put stores its key as well as its value")


def __test_depends_unknown_collection_function_stays_mutating__(log):
    """An unknown collection function keeps the conservative mutating rule.

    Everything the call touches flows into the collection.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    store = lib.array.new_float(4, 0.0)
    lib.array.no_such_function(store, a)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.size(store))
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("unknown collection function stays mutating")


def __test_depends_loop_variable_is_private_to_its_loop__(log):
    """A counter used only by its own loops gets a taint cell per loop.

    A tainted loop therefore does not taint the next one's counter.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    tainted = lib.array.new_float(4, 0.0)
    lib.array.push(tainted, a)
    for i in range(lib.array.size(tainted)):
        lib.plot(i)
    other = lib.array.new_float()
    for i in range(3):
        lib.array.push(other, i)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.size(other))
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == []
    log.info("loop variable stays private to its loop")


def __test_depends_loop_variable_read_after_the_loop_stays_shared__(log):
    """A counter read outside its loops keeps the single scope-wide cell."""
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    tainted = lib.array.new_float(4, 0.0)
    lib.array.push(tainted, a)
    for i in range(lib.array.size(tainted)):
        lib.plot(i)
    lib.plot(i)
    other = lib.array.new_float()
    for i in range(3):
        lib.array.push(other, i)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.size(other))
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("loop variable read outside its loop stays shared")


def __test_depends_conditional_loop_store_stays_shared__(log):
    """A store the loop body may skip does not make the name loop-private.

    The value a skipped pass reads is still the one an earlier loop left behind.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    acc = 0.0
    for i in range(3):
        acc = lib.ta.sma(a, 3)
    for i in range(3):
        if lib.close < 0:
            acc = 0.0
        b = lib.request.security(lib.syminfo.tickerid, "W", acc)
        lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("conditional loop store keeps the shared cell")


def __test_nested_call_writes_inner_context_first__(log):
    """A call nested in another call's expression is written first.

    The outer context then depends on it instead of reading it as a late producer.
    """
    source = """
def main():
    v = lib.request.security("EXCH:OUT", "60", lib.ta.sma(lib.request.security("EXCH:INN", "D", lib.close), 3))
    lib.plot(v)
"""
    meta = _sec_meta(source)
    assert meta['60']['depends'] == ['D']
    assert meta['60']['late_reads'] == []

    func = _find_func(_transform_tree(source))
    writes = [
        stmt.body[0].value.args[0].value
        for stmt in func.body
        if isinstance(stmt, ast.If) and isinstance(stmt.body[0], ast.Expr)
        and getattr(stmt.body[0].value.func, 'id', None) == '__sec_write__'
    ]
    assert [w.rsplit('·', 1)[1] for w in writes] == ['1', '0']
    log.info("nested call writes the inner context first")


def __test_late_producer_read_is_kept_in_late_reads__(log):
    """A loop-carried read of a later-sited producer is recorded in ``late_reads``.

    It is no dependency (it cannot be waited for) but stays a read of the expression.
    """
    source = """
def main():
    y = 0.0
    for i in range(2):
        x = lib.request.security("EXCH:A", "D", y + 1.0)
        y = lib.request.security("EXCH:B", "W", lib.close * 2.0)
    lib.plot(x)
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['D']['late_reads'] == ['W']
    assert meta['W']['late_reads'] == []
    log.info("late producer read kept apart from depends")


def __test_depends_annotated_loop_accumulator_carries_between_loops__(log):
    """An annotated accumulator ``acc: float = acc + 1.0`` carries between loops.

    It evaluates its value before binding the name, so the loop reads the value an earlier
    loop left behind.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    for i in range(2):
        acc = lib.ta.sma(a, 3)
    for j in range(2):
        acc: float = acc + 1.0
        b = lib.request.security(lib.syminfo.tickerid, "W", acc)
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("annotated read-modify-write keeps the shared cell")


def __test_depends_loop_else_read_stays_shared__(log):
    """A read in a loop's ``else`` stays on the shared taint cell.

    The ``else`` also runs after zero iterations, so the read can see the value from before
    the loop even when the body stores first.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    for i in range(2):
        acc = lib.ta.sma(a, 3)
    for j in range(0):
        acc = 0.0
    else:
        b = lib.request.security(lib.syminfo.tickerid, "W", acc)
        lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("loop-else read keeps the shared cell")


def __test_depends_loop_accumulator_carries_between_loops__(log):
    """An accumulator ``acc = acc + x`` carries its value between loops.

    It READS the name before it stores into it, so the loop does not own it: the value an
    earlier loop left behind is carried over.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    for i in range(2):
        acc = lib.ta.sma(a, 3)
    for j in range(2):
        acc = acc + 1
        b = lib.request.security(lib.syminfo.tickerid, "W", acc)
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("read-modify-write keeps the shared cell")


def __test_depends_named_expr_accumulator_carries_between_loops__(log):
    """A walrus accumulator ``(acc := acc + x)`` carries its value between loops.

    It evaluates its value before binding, and an assignment expression never establishes a
    loop-private name.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    for i in range(2):
        acc = lib.ta.sma(a, 3)
    for j in range(2):
        (acc := acc + 1.0)
        b = lib.request.security(lib.syminfo.tickerid, "W", acc)
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("assignment-expression accumulator keeps the shared cell")


def __test_depends_loop_augmented_accumulator_carries_between_loops__(log):
    """``acc += x`` is a read-modify-write too."""
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    for i in range(2):
        acc = lib.ta.sma(a, 3)
    for j in range(2):
        acc += 1
        b = lib.request.security(lib.syminfo.tickerid, "W", acc)
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("augmented accumulator keeps the shared cell")


def __test_depends_loop_variable_read_by_a_closure_stays_shared__(log):
    """A loop variable a nested function closes over keeps the scope-wide taint cell.

    A nested function is visited as its own scope and cannot see a loop's private cell.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    tainted = lib.array.new_float(4, 0.0)
    lib.array.push(tainted, a)
    for j in range(2):
        i = lib.array.size(tainted) + j

        def inner():
            return i

        lib.plot(inner())
    for i in range(3):
        b = lib.request.security(lib.syminfo.tickerid, "W", i)
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("closure read keeps the loop variable shared")


def __test_depends_factory_naming_another_record_is_modelled__(log):
    """A field defaulting to ``na(<another UDT>)`` keeps the class a record.

    A class name is an import-time constant binding, taint-free.
    """
    source = """
from pynecore import lib
from dataclasses import field as __pyne_field·__

@udt
class Inner:
    top: float = lib.na(float)

@udt
class Outer:
    info: Inner = __pyne_field·__(default_factory=lambda: lib.na(Inner))

LENGTH = 9

def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.ema(lib.close, LENGTH))
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.ema(lib.high, LENGTH))
    lib.plot(a + b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == []
    log.info("factory naming another record keeps the analysis precise")


def __test_depends_field_only_class_still_carries_instance_taint__(log):
    """A value stored into an instance field flows on through that instance."""
    source = """
from pynecore import lib

@udt
class Level:
    top: float = lib.na(float)

def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    lvl = Level(top=a)
    b = lib.request.security(lib.syminfo.tickerid, "W", lvl.top)
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("instance field taint flows OK")


def __test_depends_class_with_a_method_falls_back__(log):
    """A class body with anything but field declarations stays unmodelled."""
    source = """
from pynecore import lib

class Box:
    top: float = 0.0

    def grow(self, v):
        self.top = v

LENGTH = 9

def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.ema(lib.close, LENGTH))
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.ema(lib.high, LENGTH))
    lib.plot(a + b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("class with a method falls back OK")


def __test_depends_local_class_falls_back__(log):
    """A class defined inside a function stays unmodelled.

    It runs with the function, so its field defaults can read security values.
    """
    source = """
from pynecore import lib

def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)

    class Box:
        value = a

    b = lib.request.security(lib.syminfo.tickerid, "W", Box.value)
    lib.plot(b)
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == ['D']
    log.info("local class falls back OK")


def __test_mutual_cycle_keeps_only_the_forward_edge__(log):
    """A two-way flow collapses to the forward (earlier-sited) edge only."""
    source = """
def main():
    prevB = 0.0
    a = lib.request.security(lib.syminfo.tickerid, "D", prevB)
    b = lib.request.security(lib.syminfo.tickerid, "W", a)
    prevB = b
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == ['D']
    log.info("forward edge only OK")


def __test_depends_independent_calls_have_none__(log):
    """Unrelated contexts keep an empty depends list."""
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.high)
    lib.plot(a + b)
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == []
    log.info("independent contexts OK")


def __test_depends_on_runtime_context_is_recorded_not_rejected__(log):
    """A dependency on a runtime-resolved context is recorded, not rejected.

    A producer whose context is only resolved while the bar runs is legal: the runtime hands
    the resolved context to the child over the registry pipe, so the transformer only
    records the edge.
    """
    source = """
def main(sym):
    a = lib.request.security(sym, "D", lib.close)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.sma(a, 3))
"""
    tree = ast.parse(source)
    tree = SecurityTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    ctx_assign = _find_contexts(tree)
    sids = [k.value for k in ctx_assign.value.keys]
    ctx_b = ctx_assign.value.values[1]
    keys_b = [k.value for k in ctx_b.keys]
    assert [e.value for e in ctx_b.values[keys_b.index('depends')].elts] == [sids[0]]
    log.info("runtime-context dependency recorded OK")


def __test_hoisted_context_can_be_depended_on__(log):
    """A hoistable (input-derived) producer is a legal dependency."""
    source = """
def main():
    tf = lib.input.timeframe("D", "HTF")
    a = lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.sma(a, 3))
"""
    tree = ast.parse(source)
    tree = SecurityTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    ctx_assign = _find_contexts(tree)
    sids = [k.value for k in ctx_assign.value.keys]
    ctx_b = ctx_assign.value.values[1]
    keys_b = [k.value for k in ctx_b.keys]
    deps = [e.value for e in ctx_b.values[keys_b.index('depends')].elts]
    assert deps == [sids[0]]
    log.info("hoisted producer dependency OK")


def __test_length_argument_is_not_tainted_by_the_series__(log):
    """``ta.sma(<security result>, len)`` must not taint ``len``.

    A shared length input reused by a second security expression would
    otherwise link two completely independent contexts (measured on the wild
    corpus' Swing Data script).
    """
    source = """
def main():
    length = lib.input.int(50)
    vol = lib.request.security(lib.syminfo.tickerid, "60", lib.volume)
    ma = lib.ta.sma(vol, length)
    avg = lib.request.security(lib.syminfo.tickerid, "W", ma)
    volDa = lib.request.security(lib.syminfo.tickerid, "D", lib.volume)
    maDa = lib.request.security(lib.syminfo.tickerid, "M", lib.ta.sma(volDa, length))
"""
    meta = _sec_meta(source)
    assert meta['60']['depends'] == []
    assert meta['W']['depends'] == ['60']
    assert meta['D']['depends'] == []
    assert meta['M']['depends'] == ['D']
    log.info("length argument not tainted OK")


def __test_display_calls_do_not_taint_their_arguments__(log):
    """``plot`` / ``fill`` / ``table.cell`` do not taint their arguments.

    They consume values and feed nothing back into their arguments.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    shared = lib.input.float(1.0)
    lib.plot(a * shared)
    lib.plot(a, shared)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.sma(lib.close, shared))
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == []
    log.info("display calls do not taint OK")


def __test_nested_helper_function_is_analysed_not_a_fallback__(log):
    """A ``def`` nested in ``main()`` is analysed like any other scope.

    It is not an unmodelled construct, so independent contexts stay independent.
    """
    source = """
def main(tfSlope):
    def ma(kind, src, length):
        if kind == "EMA":
            return lib.ta.ema(src, length)
        return lib.ta.sma(src, length)
    adr = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.high - lib.low, 21))
    slope = lib.request.security(lib.syminfo.tickerid, tfSlope, ma("SMA", lib.close, 20))
    rising = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.rising(slope, 1))
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    # The tfSlope context has no timeframe literal, so it is keyed by its sid
    slope_key = next(k for k in meta if k not in ('D', 'W'))
    assert meta[slope_key]['depends'] == []
    assert meta['W']['depends'] == [slope_key]
    log.info("nested helper analysed OK")


def __test_scoped_fallback_does_not_leak_to_other_functions__(log):
    """An unmodelled construct only affects the writes of the scope it stands in."""
    source = """
def risky():
    try:
        lib.plot(lib.close)
    except Exception:
        pass
    return lib.request.security(lib.syminfo.tickerid, "D", lib.close)
def main():
    a = risky()
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.close)
    c = lib.request.security(lib.syminfo.tickerid, "M", lib.close)
"""
    meta = _sec_meta(source)
    # risky() is called first, so its write is the earliest site: the fallback
    # has nothing earlier to depend on, and it does not leak into main()
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == []
    assert meta['M']['depends'] == []
    log.info("scoped fallback OK")


def __test_symbol_alias_and_series_annotation__(log):
    """Symbol aliases and ``Series``-annotated assignments carry no taint of their own.

    The alias is e.g. ``s = syminfo.tickerid``.
    """
    source = """
def main():
    s = lib.syminfo.tickerid
    a = lib.request.security(s, "D", (lib.bar_index + 1) / 252)
    b: Series = lib.request.security(s, "W", lib.close)
    c = lib.request.security(s, "M", lib.close if b > 0 else lib.open)
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == []
    assert meta['M']['depends'] == ['W']
    log.info("alias / annotation / conditional OK")


def __test_walrus_is_modelled_as_an_assignment__(log):
    """A walrus binding carries taint like a plain assignment.

    The walrus is injected by the earlier lowering passes; it does not fall back to every
    context.
    """
    source = """
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.ta.sma((carry := a), 3))
    c = lib.request.security(lib.syminfo.tickerid, "M", lib.close)
    lib.plot(carry)
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == ['D']
    # No fallback: the unrelated third context stays independent
    assert meta['M']['depends'] == []
    log.info("walrus modelled OK")


def __test_back_edge_through_user_function_is_dropped__(log):
    """A write inside a user function is sited at the CALL that instantiates it.

    A call standing later therefore cannot be depended on.
    """
    source = """
def late():
    return lib.request.security(lib.syminfo.tickerid, "M", lib.close)
def main():
    carry = 0.0
    early = lib.request.security(lib.syminfo.tickerid, "D", carry)
    carry = late()
    after = lib.request.security(lib.syminfo.tickerid, "W", carry)
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['M']['depends'] == []
    assert meta['W']['depends'] == ['M']
    log.info("call-site ordering OK")


def __test_depends_same_function_different_call_sites__(log):
    """One helper called from several expressions does not link them.

    The taint of an argument belongs to its own call site: a tainted call of
    ``fmt()`` must not put that taint on the results of the two untainted
    calls.
    """
    source = """
def main():
    def fmt(v):
        return lib.math.round(v)
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    lbl = fmt(a)
    lib.plot(lbl)
    b = lib.request.security(lib.syminfo.tickerid, "W", fmt(lib.high))
    c = lib.request.security(lib.syminfo.tickerid, "M", fmt(lib.low))
"""
    meta = _sec_meta(source)
    assert meta['W']['depends'] == []
    assert meta['M']['depends'] == []
    log.info("per-call-site argument taint OK")


def __test_depends_argument_reaching_the_return__(log):
    """An argument the callee's return actually draws on IS a dependency."""
    source = """
def main():
    def scaled(v):
        return v * 2
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    b = lib.request.security(lib.syminfo.tickerid, "W", scaled(a))
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == ['D']
    log.info("argument reaching the return OK")


def __test_depends_argument_mutated_inside_the_callee__(log):
    """A callee pushing a peer's value into its argument array taints the caller's array.

    The consumer reading that array depends on the peer.
    """
    source = """
def main():
    def collect(box, v):
        lib.array.push(box, v)
    store = lib.array.new_float()
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    collect(store, a)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.get(store, 0))
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == ['D']
    log.info("argument mutation write-back OK")


def __test_same_named_locals_do_not_share_taint__(log):
    """Two functions with a same-named parameter are separate taint classes."""
    source = """
def main():
    def left(x):
        return x
    def right(x):
        return lib.ta.sma(lib.close, x)
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    used = left(a)
    lib.plot(used)
    b = lib.request.security(lib.syminfo.tickerid, "W", right(lib.high))
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == []
    log.info("scoped locals OK")


def __test_closure_over_a_main_local_keeps_the_dependency__(log):
    """A nested function reading a ``main`` local sees that local's taint.

    The scoping separates same-named locals, it does not cut closures.
    """
    source = """
def main():
    def carried():
        return lib.ta.sma(shared, 3)
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    shared = a
    b = lib.request.security(lib.syminfo.tickerid, "W", carried())
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == ['D']
    log.info("closure taint OK")


def __test_nonlocal_write_in_helper_taints_the_enclosing_variable__(log):
    """A ``nonlocal`` write of a peer's value in a helper taints the enclosing variable.

    A later reader of that variable depends on the peer even though the helper's own result
    is discarded.
    """
    source = """
def main():
    shared = 0.0
    def helper():
        nonlocal shared
        shared = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    helper()
    b = lib.request.security(lib.syminfo.tickerid, "W", shared)
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == ['D']
    log.info("nonlocal write-back OK")


def __test_returned_argument_alias_carries_later_mutations__(log):
    """A callee returning its collection argument makes the result an alias of it.

    Pushing into the alias afterwards is visible to a reader of the original.
    """
    source = """
def main():
    def identity(box):
        return box
    store = lib.array.new_float()
    alias = identity(store)
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    lib.array.push(alias, a)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.get(store, 0))
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == ['D']
    log.info("returned alias OK")


def __test_returned_alias_composes_through_nested_calls__(log):
    """Alias summaries compose through wrapper and nested identity calls.

    A wrapper that returns another identity call, and an identity call fed with an identity
    call, both still alias the original collection, so a later push through the alias
    reaches it.
    """
    wrapper = """
def main():
    def identity(box):
        return box
    def wrapper(box):
        return identity(box)
    store = lib.array.new_float()
    alias = wrapper(store)
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    lib.array.push(alias, a)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.get(store, 0))
"""
    nested_argument = """
def main():
    def identity(box):
        return box
    store = lib.array.new_float()
    alias = identity(identity(store))
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    lib.array.push(alias, a)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.get(store, 0))
"""
    for source in (wrapper, nested_argument):
        meta = _sec_meta(source)
        assert meta['D']['depends'] == []
        assert meta['W']['depends'] == ['D']
    log.info("composed alias OK")


def __test_conditional_constant_mutation_carries_the_control_taint__(log):
    """Pushing a constant under a tainted condition taints the collection.

    The collection's state depends on that taint, directly and through a helper called from
    the conditional branch.
    """
    direct = """
def main():
    store = lib.array.new_float()
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    if a > 0:
        lib.array.push(store, 1)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.size(store))
"""
    through_helper = """
def main():
    def collect(box):
        lib.array.push(box, 1)
    store = lib.array.new_float()
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    if a > 0:
        collect(store)
    b = lib.request.security(lib.syminfo.tickerid, "W", lib.array.size(store))
"""
    for source in (direct, through_helper):
        meta = _sec_meta(source)
        assert meta['D']['depends'] == []
        assert meta['W']['depends'] == ['D']
    log.info("conditional mutation control taint OK")


def __test_write_inside_conditionally_called_helper_depends_on_the_condition__(log):
    """A security write in a conditionally called helper depends on the condition's producer."""
    source = """
def main():
    def writer():
        return lib.request.security(lib.syminfo.tickerid, "W", lib.close)
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    if a > 0:
        writer()
"""
    meta = _sec_meta(source)
    assert meta['D']['depends'] == []
    assert meta['W']['depends'] == ['D']
    log.info("call-site control taint OK")
