"""
Shaped types of objects: fields, methods and builtin receivers.

A field read has the declared type, a method is typed from the class it attaches
to, a builtin object has fields too, and a constructed value knows its class; a
field store is checked like a read.
"""
import ast
import sys

import pytest

from pynecore.transformers import module_interface
from pynecore.transformers.import_normalizer import ImportNormalizerTransformer
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.pine_type_rules import (
    FLOAT, INT, OBJECT, STR, UNKNOWN, VOID, array_of, builtin_class_id, class_id, object_ty,
)
from pynecore.transformers.pine_type_table import PineTypeTable


@pytest.fixture(autouse=True)
def _clean_registry():
    """Keep the process-wide interface registry from leaking between tests."""
    module_interface._registry.clear()
    module_interface._analysing.clear()
    yield
    module_interface._registry.clear()
    module_interface._analysing.clear()


@pytest.fixture(autouse=True)
def _clean_modules():
    """Drop the modules a test imported, so a later one starts from the source."""
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith('shp_'):
            del sys.modules[name]


def _infer(source: str) -> tuple[ast.Module, PineTypeTable]:
    """Infer a snippet the way the pipeline does, import normalization first.

    The normalizer is what turns ``array.get`` into the ``lib.array.get``
    spelling the registry is keyed by, so without it nothing here is typed at
    all.

    :param source: Module source
    :return: (the normalized tree, its table)
    """
    tree = ImportNormalizerTransformer().visit(ast.parse(source))
    return tree, infer_module(tree, 'test')


def _types(source: str, scope: str = '') -> dict[str, str]:
    """The bindings of one scope, as name -> type."""
    _, table = _infer(source)
    return {name: binding.ty for name, binding in table.bindings.get(scope, {}).items()}


#: What the shaped tests declare, in the shape a COMPILED script has: a
#: ``@udt`` class at module level and its methods as decorated free functions.
UDT_SETUP = '''
from pynecore.core.pine_method import method, method_call
from pynecore.core.pine_udt import udt
from pynecore import lib
from pynecore.lib import array, box, map, matrix, na
from pynecore.types import NA


@udt
class Pivot:
    price: float = 0.0
    idx: int = 0
    tag: str = ""


@udt
class Holder:
    top: Pivot = NA(Pivot)
    points: list[float] = []
'''

#: The class ids the setup declares, for a module analysed under ``'test'``.
PIVOT = object_ty(class_id('test', 'Pivot'))


# --- 4. objects: fields and methods ----------------------------------------

def __test_a_field_read_has_the_declared_type__():
    """The whole point of a class id: ``p.price`` is a float, not an unknown"""
    types = _types(UDT_SETUP + '''
p = Pivot(1.0, 2, "x")
price = p.price
idx = p.idx
tag = p.tag
''')
    assert types['p'] == PIVOT
    assert (types['price'], types['idx'], types['tag']) == (FLOAT, INT, STR)


def __test_a_field_of_a_field_is_typed_too__():
    """Nesting is not a special case: the field's own type carries its class"""
    types = _types(UDT_SETUP + '''
h = Holder(NA(Pivot), array.new_float(2, 0.0))
inner = h.top
deep = h.top.price
points = h.points
first = array.get(h.points, 0)
''')
    assert types['inner'] == PIVOT
    assert types['deep'] == FLOAT
    assert types['points'] == array_of(FLOAT)
    assert types['first'] == FLOAT


def __test_a_field_the_class_does_not_have_is_reported__():
    """A misspelled field is a fact about the CLASS, so the message names it"""
    _, table = _infer(UDT_SETUP + '''
p = Pivot(1.0, 2, "x")
nope = p.nowhere
''')
    reasons = {diag.origin.reason for diag in table.diags if diag.origin is not None}
    assert 'unknown-field' in reasons
    assert [(diag.code, diag.args, diag.fix) for diag in table.diags] == [
        ('E0048', ('Pivot', 'nowhere'), "declare 'nowhere' on 'Pivot', or read a field it has")]


def __test_a_receiver_whose_class_was_lost_points_at_the_receiver__():
    """
    The fix goes where the class went missing, not at the field.

    ``map.new()`` carries its key and value types in the ANNOTATION, so an
    unannotated one is an object of no known class -- and a field read on it
    is answerable only by saying where the type has to be written down.
    """
    _, table = _infer(UDT_SETUP + '''
m = map.new()
missing = m.depth
''')
    found = [diag for diag in table.diags
             if diag.origin is not None and diag.origin.reason == 'unknown-class']
    assert [(diag.code, diag.args, diag.fix) for diag in found] == [
        ('E0045', ('m', 'depth'), 'annotate the value with the type it holds')]


def __test_a_method_is_typed_from_the_class_it_attaches_to__():
    """``@method def bump(self: Pivot, ...)`` is a member of ``Pivot``"""
    source = UDT_SETUP + '''
@method
def bump(self: Pivot, amt: float) -> int:
    self.price += amt
    return self.idx


p = Pivot(1.0, 2, "x")
direct = bump(p, 1.0)
by_ref = method_call(bump, p, 1.0)
by_name = method_call('bump', p, 1.0)
'''
    _, table = _infer(source)
    types = {name: binding.ty for name, binding in table.bindings[''].items()}
    assert types['direct'] == types['by_ref'] == INT
    # By its NAME the runtime reaches only an ``Exported`` proxy, which a plain
    # ``@method`` is not: that call ends in "No such method"
    assert types['by_name'] == UNKNOWN

    sig = table.class_sigs[class_id('test', 'Pivot')]
    assert sig.fields == {'price': FLOAT, 'idx': INT, 'tag': STR}
    assert sig.methods['bump'].ret == INT
    # The receiver is the first parameter, so the signature carries the shape
    assert sig.methods['bump'].params[0] == PIVOT


def __test_a_class_body_method_is_typed_from_its_receiver__():
    """A class-body method is typed from its receiver class, however it is called.

    ``def m(self)`` in the class body is Pine's ``method m(Pivot this)``: the
    receiver is the class without an annotation, and a call through an
    instance, through the class or by name reaches the definition
    """
    source = UDT_SETUP + '''
@udt
class Counter:
    start: int = 0

    def scaled(self, by: float):
        return self.start * by

    def twice(self):
        return self.scaled(2.0)


c = Counter(1)
through_instance = c.scaled(1.5)
through_class = Counter.scaled(c, 1.5)
by_name = method_call('scaled', c, 1.5)
chained = c.twice()
'''
    _, table = _infer(source)
    assert [diag.render() for diag in table.diags] == []
    types = {name: binding.ty for name, binding in table.bindings[''].items()}
    assert types['through_instance'] == types['through_class'] == FLOAT
    assert types['by_name'] == types['chained'] == FLOAT

    sig = table.class_sigs[class_id('test', 'Counter')]
    assert sig.methods == {}
    assert sig.members['scaled'].ret == FLOAT
    # The receiver is the first parameter, like a Pine method's
    assert sig.members['scaled'].params == (object_ty(class_id('test', 'Counter')), FLOAT)


def __test_a_class_body_method_is_not_a_name_of_the_scope__():
    """A method binds an attribute of its class, so a bare call does not reach it"""
    _, table = _infer(UDT_SETUP + '''
@udt
class Counter:
    start: int = 0

    def scaled(self, by: float):
        return self.start * by


x = scaled(Counter(1), 2.0)
''')
    reasons = {diag.origin.reason for diag in table.diags if diag.origin is not None}
    assert 'unknown-call' in reasons


def __test_a_builtin_object_has_fields_too__():
    """
    ``chart.point`` is a class like any other: its fields have declared types.

    A builtin class says what it holds in the type package rather than in a
    module interface, so the generated registry is what carries it -- without
    that, every ``p.price`` in a pitchfork or a fib script was an unknown
    that took the arithmetic built on it down with it.
    """
    types = _types(UDT_SETUP + '''
point = lib.chart.point.from_index(1, 2.0)
point_price = point.price
point_index = point.index
''')
    assert types['point'] == object_ty(builtin_class_id('ChartPoint'))
    assert types['point_price'] == FLOAT
    assert types['point_index'] == INT


def __test_a_bound_method_reference_is_an_object__():
    """``p.bump`` is a callable value; what the CALL evaluates to is the call's question"""
    types = _types(UDT_SETUP + '''
@method
def bump(self: Pivot, amt: float) -> int:
    return self.idx


p = Pivot(1.0, 2, "x")
ref = p.bump
''')
    assert types['ref'] == OBJECT


@pytest.mark.parametrize("expression,expected", [
    ('Pivot(1.0, 2, "x")', PIVOT),
    ('Pivot.new(1.0, 2, "x")', PIVOT),
    ('Pivot(price=1.0)', PIVOT),
    ('na(Pivot)', PIVOT),
    ('NA(Pivot)', PIVOT),
    ('box.new(1, 1.0, 2, 2.0)', object_ty(builtin_class_id('Box'))),
    ('na(lib.Box)', object_ty(builtin_class_id('Box'))),
])
def __test_a_constructed_value_knows_its_class__(expression: str, expected: str):
    """However it is spelled, what comes out is an instance of that class"""
    assert _types(UDT_SETUP + f'value = {expression}\n')['value'] == expected


def __test_a_builtin_receiver_dispatches_to_its_namespace__():
    """
    ``method_call('get_top', b)`` reaches ``box.get_top`` because ``b`` is a Box.

    This is the runtime's own dispatch rule, statically: the receiver's CLASS
    selects the implementation, and the builtin one wins over a same-named
    user function -- see ``core/pine_method.method_call``.
    """
    types = _types(UDT_SETUP + '''
b = box.new(1, 1.0, 2, 2.0)
top = method_call('get_top', b)
gone = method_call('delete', b)
a = array.new_int(3, 0)
got = method_call('get', a, 0)
''')
    assert types['top'] == FLOAT
    assert types['gone'] == VOID
    assert types['got'] == INT


def __test_a_named_user_method_still_loses_to_the_builtin__():
    """
    Handing ``method_call`` the function does not make it the one that runs.

    ``core/pine_method.method_call`` tries ``_get_builtin_method(
    method.__name__, var)`` FIRST for a callable selector too, so a user
    method named after a builtin one reaches a ``Box`` receiver only if
    ``box`` has no such name. Typing the named function outright answered
    with a type the call never produces -- here an int where the box's own
    ``delete`` returns nothing.
    """
    types = _types(UDT_SETUP + '''
@method
def delete(self: Pivot) -> int:
    return 1


b = box.new(1, 1.0, 2, 2.0)
p = Pivot(1.0, 2, "x")
builtin_wins = method_call(delete, b)
user_method = method_call(delete, p)
''')
    assert types['builtin_wins'] == VOID
    # ... while a receiver no builtin namespace answers for reaches it
    assert types['user_method'] == INT


def __test_a_user_method_on_the_builtin_class_never_displaces_it__():
    """
    Annotating the receiver with the BUILTIN class does not claim its methods.

    ``core/pine_method.method_call`` asks ``_get_builtin_method`` first in BOTH
    of its branches, so a ``@method`` declared on a ``Box`` reaches a box only
    where the ``box`` namespace has no such name. Resolving the receiver's
    class first answered with the user function instead -- an int where the
    builtin returns nothing, which is a false int-typed value.
    """
    types = _types(UDT_SETUP + '''
@method
def delete(self: Box) -> int:
    return 1


@method
def tag(self: Box) -> str:
    return "x"


b = box.new(1, 1.0, 2, 2.0)
by_name = method_call('delete', b)
by_ref = method_call(delete, b)
free_by_name = method_call('tag', b)
free_by_ref = method_call(tag, b)
''')
    assert (types['by_name'], types['by_ref']) == (VOID, VOID)
    # ... while a name the namespace does NOT have is the user's -- through the
    # function itself, since by name only a library's export proxy is reached
    assert (types['free_by_name'], types['free_by_ref']) == (UNKNOWN, STR)


def __test_a_field_name_is_not_a_variable_of_the_scope_around_it__():
    """
    A class body declares FIELDS, and a field is reached through an instance.

    Typing the body in the enclosing scope bound every field name there too,
    so a script whose own variable happened to share a field's name met the
    field's type in it -- and two different shapes then read as a conflict
    the program does not have. Names like ``points`` or ``price`` are
    ordinary variables in a compiled script, so this was not a corner.
    """
    types = _types(UDT_SETUP + '''
points = array.new_int(3, 0)
first = array.get(points, 0)
''')
    assert types['points'] == array_of(INT)
    assert types['first'] == INT
    assert 'price' not in types


def __test_an_augmented_assignment_on_a_field_reads_the_field__():
    """``p.price += 1`` is a read of the field and a write of the same type"""
    types = _types(UDT_SETUP + '''
@udt
class Pivot:
    price: float
    count: int


def main(x: int):
    p = Pivot(1.0, x)
    p.price += 1
    p.count += x
    total = p.price + p.count
    return total
''', 'main')
    assert types['total'] == FLOAT


def __test_a_value_named_like_a_class_shadows_the_constructor__():
    """A value named like a class shadows the class constructor.

    ``Pivot(...)`` under a parameter ``Pivot`` calls the value; ``bogus.Pivot.new`` reads a field.
    """
    _, table = _infer(UDT_SETUP + '''
def main(bogus: int, Pivot: float):
    fresh = bogus.Pivot.new(1.0, 1, "")
    made = Pivot(1.0, 1, "")
    return fresh
''')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['fresh'] == UNKNOWN
    assert types['made'] == UNKNOWN
    reasons = [diag.origin.reason for diag in table.diags if diag.origin is not None]
    assert reasons.count('unknown-call') == 2, [diag.message for diag in table.diags]


def _reasons(table: PineTypeTable) -> list[str]:
    return [diag.origin.reason for diag in table.diags if diag.origin is not None]


def _lines(table: PineTypeTable) -> list[int]:
    """Diagnostic lines counted from the end of ``UDT_SETUP``."""
    base = UDT_SETUP.count('\n')
    return [diag.line - base for diag in table.diags]


def __test_a_field_store_is_checked_like_a_read__():
    """``p.x = v`` needs the field to exist and the value to fit what it holds"""
    _, table = _infer(UDT_SETUP + '''
def main(x: int, f: float):
    p = Pivot(1.0, x, "a")
    p.nosuch = 3
    p.idx = f
    p.price = x
    p.tag = na
    x.y = 1
    return p
''')
    assert _reasons(table) == ['unknown-field', 'type-mismatch', 'unknown-field']
    assert _lines(table) == [4, 5, 8]
    assert (table.diags[0].code, table.diags[0].args) == ('E0048', ('Pivot', 'nosuch'))
    assert (table.diags[1].code, table.diags[1].args[1:]) == ('E0042', ('int', 'float'))
    assert (table.diags[2].code, table.diags[2].args) == ('E0049', ('int', 'y'))


def __test_a_bare_object_cannot_take_a_field_store__():
    """An object of no known class is a complaint about the receiver's typing"""
    _, table = _infer(UDT_SETUP + '''
def main():
    o = enumerate(array.new_int(0))
    o.x = 1
    return o
''')
    assert _reasons(table) == ['unknown-class']


def __test_a_udt_copy_is_of_the_copied_type__():
    """``x.copy()`` of a user type compiles to ``udt_copy(x)``, a value of x's class"""
    types = _types(UDT_SETUP + '''
from pynecore.core.pine_udt import udt_copy

p = Pivot()
q = udt_copy(p, price=2.0)
''')
    assert types['q'] == PIVOT
