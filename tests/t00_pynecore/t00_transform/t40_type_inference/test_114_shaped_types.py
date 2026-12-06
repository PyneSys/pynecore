"""
Pine's types are SHAPED: a value knows its class, a container its element.

``int`` and ``float`` fit in one character, but the types a Pine script
actually writes down do not. An object knows the class it is an instance of --
that is what makes ``p.price`` a float rather than an unknown. An
``array<int>`` is a different type from an ``array<float>``, which is what
makes ``array.get(a, 0)`` an int, and a ``map<string, array<float>>`` holds
float arrays all the way down. Collapsing all of that onto ``'o'`` lost the
element type at the first read, and every expression built on that read lost
its overload pin with it.

So the representation stays a string and grows a grammar::

    ty := <char> | 'o:' <class-id> | 'a:' <ty> | 'm:' <ty> | 'M:' <key> ':' <ty>

with a class id of ``<module-key>#<ClassName>``, because class identity is
(module, name) -- two modules' same-named classes are two different types, and
the shapes nest without a depth limit.

Everything that reads the LATTICE keeps reading one character: ``head()`` is
what the arithmetic, the pin and the overload selection see, so the pin wire
format never learns about shapes. And two branches producing different shapes
is a Pine compile ERROR, so it is UNKNOWN with a diagnostic that names both
types in Pine's own spelling -- never a silent widening to "some object",
which would throw away exactly the element type the next read needs.
"""
import ast
import sys

import pytest

from pynecore.transformers import module_interface
from pynecore.transformers.import_normalizer import ImportNormalizerTransformer
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.pine_type_rules import (
    BOOL, FLOAT, INT, OBJECT, PIN_ANY, STR, TYPELESS, UNKNOWN, VOID, annotation_type, array_of,
    builtin_class_id, class_id, class_of, element_of, head, is_int_typed, is_shaped, join, key_of,
    map_of, matrix_of, object_ty, pin_for, render_ty, shape_mismatch, tuple_of, value_of,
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


def _annotation(spelling: str, classes: dict[str, str] | None = None) -> str:
    """The type one annotation spells, resolved against a class map."""
    return annotation_type(ast.parse(spelling, mode='eval').body, classes or {})


#: The class ids the setup declares, for a module analysed under ``'test'``.
PIVOT = object_ty(class_id('test', 'Pivot'))
HOLDER = object_ty(class_id('test', 'Holder'))


# --- 1. the grammar --------------------------------------------------------

@pytest.mark.parametrize("ty,rendered", [
    (INT, 'int'),
    (FLOAT, 'float'),
    (OBJECT, 'object'),
    (PIVOT, 'Pivot'),
    (object_ty(builtin_class_id('Line')), 'Line'),
    (array_of(INT), 'array<int>'),
    (matrix_of(FLOAT), 'matrix<float>'),
    (map_of(STR, FLOAT), 'map<string, float>'),
    (map_of(STR, array_of(FLOAT)), 'map<string, array<float>>'),
    (array_of(array_of(PIVOT)), 'array<array<Pivot>>'),
])
def __test_a_shape_renders_in_pine_spelling__(ty: str, rendered: str):
    """A message names a type the way the language does, not by its character"""
    assert render_ty(ty) == rendered


def __test_a_shape_round_trips_through_its_accessors__():
    """What a constructor builds is what the reader takes back out"""
    assert element_of(array_of(INT)) == INT
    assert element_of(matrix_of(FLOAT)) == FLOAT
    assert key_of(map_of(STR, FLOAT)) == STR
    assert value_of(map_of(STR, FLOAT)) == FLOAT
    assert class_of(PIVOT) == class_id('test', 'Pivot')

    # Nesting is unbounded: the grammar reads left to right, so a map's TAIL
    # is a whole type of its own
    nested = map_of(STR, array_of(matrix_of(INT)))
    assert value_of(nested) == array_of(matrix_of(INT))
    assert element_of(element_of(value_of(nested))) == INT


def __test_an_accessor_of_the_wrong_shape_says_so__():
    """Asking an int for its element type is a question with no answer"""
    assert element_of(INT) == UNKNOWN
    assert element_of(PIVOT) == UNKNOWN
    assert key_of(array_of(INT)) == UNKNOWN
    assert value_of(OBJECT) == UNKNOWN
    assert class_of(array_of(INT)) is None
    assert class_of(OBJECT) is None


def __test_an_enum_map_key_is_an_item_of_its_own__():
    """
    A map key is a scalar character or an enum, and nothing else.

    An enum's class id may hold any character -- colons and digits included --
    so its key carries its own length, and a scalar key is spelled exactly as
    it always was.
    """
    speed = object_ty(class_id('/Ádám/a, b:1:c.py', 'Speed'))
    enums = frozenset({class_of(speed)})
    assert map_of(STR, FLOAT) == 'M:s:f'
    assert map_of(INT, array_of(FLOAT), enums) == 'M:i:a:f'
    keyed = map_of(speed, map_of(STR, speed, enums), enums)
    assert keyed == f'M:{len(speed)}:{speed}:M:s:{speed}'
    assert key_of(keyed) == speed
    assert value_of(keyed) == map_of(STR, speed)
    assert key_of(value_of(keyed)) == STR and value_of(value_of(keyed)) == speed
    assert render_ty(keyed) == 'map<Speed, map<string, Speed>>'
    nested = map_of(speed, map_of(speed, INT, enums), enums)
    assert value_of(nested) == map_of(speed, INT, enums) and key_of(value_of(nested)) == speed
    # A class that is no enum is no map key, and neither is anything unknown
    assert map_of(speed, FLOAT) == OBJECT
    assert map_of(PIVOT, FLOAT, enums) == OBJECT
    assert map_of(object_ty(builtin_class_id('Line')), FLOAT, enums) == OBJECT
    assert map_of(array_of(INT), FLOAT, enums) == OBJECT
    assert map_of(speed, UNKNOWN, enums) == OBJECT
    # The annotation reads an enum key only where the enum is one
    classes = {'Speed': class_of(speed), 'Pivot': class_id('test', 'Pivot')}
    spelled = ast.parse('dict[Speed, list[float]]', mode='eval').body
    assert annotation_type(spelled, classes, enums) == map_of(speed, array_of(FLOAT), enums)
    assert annotation_type(spelled, classes) == OBJECT
    assert _annotation('dict[Pivot, float]', classes) == OBJECT


def __test_an_unknown_element_collapses_to_a_bare_object__():
    """
    A shape carrying nothing is worse than no shape at all.

    ``array_of(UNKNOWN)`` would claim a shape while saying nothing, and two
    such arrays would then read as a shape MISMATCH -- a compile error the
    program does not have -- rather than as the one honest thing they are:
    containers nothing is known about.
    """
    assert array_of(UNKNOWN) == OBJECT
    assert matrix_of(UNKNOWN) == OBJECT
    assert array_of(VOID) == OBJECT
    assert map_of(STR, UNKNOWN) == OBJECT
    # A map key is a Pine SCALAR, so a shaped key is not a map at all
    assert map_of(array_of(INT), FLOAT) == OBJECT
    assert map_of(UNKNOWN, FLOAT) == OBJECT
    assert not is_shaped(OBJECT)
    assert is_shaped(array_of(INT)) and is_shaped(PIVOT)


# --- 2. what reads a shape as one character --------------------------------

@pytest.mark.parametrize("ty", [PIVOT, array_of(INT), matrix_of(FLOAT), map_of(STR, FLOAT)])
def __test_every_shape_heads_to_an_object__(ty: str):
    """The lattice is unchanged: a shape IS an object wherever a char is read"""
    assert head(ty) == OBJECT


def __test_the_pin_reads_a_shape_only_where_it_has_a_witness__():
    """An array or matrix of a scalar pins its element type; any other shape is a wildcard"""
    assert pin_for([array_of(INT), INT]) == 'Ii'
    assert pin_for([array_of(FLOAT)]) == 'F'
    assert pin_for([matrix_of(FLOAT), STR]) == '2s'
    # A shape without a witness value takes the wildcard: the position is left
    # out of the selection, not allowed to block the int next to it
    assert pin_for([PIVOT, INT]) == PIN_ANY + 'i'
    assert pin_for([map_of(STR, FLOAT), INT]) == PIN_ANY + 'i'
    # ... and the arguments a shape READS OUT are pinnable as usual
    assert pin_for([INT, INT]) == 'ii'
    # A site with neither an int nor a witnessed container is still not worth a pin
    assert pin_for([PIVOT, FLOAT]) is None
    assert pin_for([map_of(STR, FLOAT), FLOAT]) is None


@pytest.mark.parametrize("left,right,expected", [
    # Same shape: nothing to widen
    (array_of(INT), array_of(INT), array_of(INT)),
    (PIVOT, PIVOT, PIVOT),
    (map_of(STR, FLOAT), map_of(STR, FLOAT), map_of(STR, FLOAT)),
    # Different shapes: a Pine compile error, so UNKNOWN -- widening to an
    # object would throw away the element type the next read needs
    (array_of(INT), array_of(FLOAT), UNKNOWN),
    (array_of(INT), matrix_of(INT), UNKNOWN),
    (PIVOT, HOLDER, UNKNOWN),
    (PIVOT, array_of(INT), UNKNOWN),
    # A bare object is a shape whose class was LOST, which is a difference too
    (PIVOT, OBJECT, UNKNOWN),
    # The scalar lattice is untouched by any of it
    (INT, FLOAT, FLOAT),
    (INT, INT, INT),
    (INT, BOOL, UNKNOWN),
    # A typeless side takes the other's type, shape included
    (TYPELESS, array_of(INT), array_of(INT)),
    (PIVOT, TYPELESS, PIVOT),
])
def __test_the_join_matrix__(left: str, right: str, expected: str):
    """One expression with two types is the join of them"""
    assert join(left, right) == expected
    assert join(right, left) == expected


@pytest.mark.parametrize("left,right,conflict", [
    (array_of(INT), array_of(FLOAT), True),
    (PIVOT, HOLDER, True),
    (PIVOT, OBJECT, True),
    (array_of(INT), array_of(INT), False),
    # Not a shape conflict: an int and a float are a WIDENING, and an unknown
    # side is a type that was never established
    (INT, FLOAT, False),
    (array_of(INT), UNKNOWN, False),
])
def __test_a_shape_conflict_is_told_from_a_widening__(left: str, right: str, conflict: bool):
    """Only two objects that disagree are the compile error worth reporting"""
    assert shape_mismatch(left, right) is conflict


# --- 2b. the untyped na ----------------------------------------------------

#: A script whose block result is seeded with a bare ``na``, which is the
#: shape every compiled ``if`` without an else arrives in.
NA_SETUP = '''
from pynecore.lib import array, line, na, ta
'''


@pytest.mark.parametrize("expression,expected", [
    # A ternary with an na branch IS the other branch
    ('line.new(1, 2.0, 3, 4.0) if flag else na', object_ty(builtin_class_id('Line'))),
    ('na if flag else line.new(1, 2.0, 3, 4.0)', object_ty(builtin_class_id('Line'))),
    ('array.new_int(2, 0) if flag else na', array_of(INT)),
    ('ta.sma(src, 3) if flag else na', FLOAT),
    # MEASURED (FX:EURUSD@60, ``na_probe1``/``3``/``4``): an na operand takes
    # the other operand's type, two of them are int, and a sign keeps it
    # typeless (``int e = -na`` compiles)
    ('na + 1', INT),
    ('na + src', FLOAT),
    ('na + "x"', STR),
    ('na + na', INT),
    ('-na', TYPELESS),
    ('na', TYPELESS),
])
def __test_an_untyped_na_takes_the_type_it_meets__(expression: str, expected: str):
    """Pine's ``na`` carries no type of its own, so it can never disagree"""
    types = _types(NA_SETUP + f'''
def main(flag: bool, src: float):
    value = {expression}
    return value
''', 'main')
    assert types['value'] == expected, expression


def __test_a_block_result_seeded_with_na_takes_the_branch_type__():
    """
    The shape every compiled ``if`` without an else arrives in.

    PyneComp seeds the block temporary with a bare ``na`` and assigns the
    real value inside the branch. Reading the seed as a type of its own made
    the join UNKNOWN and took the whole expression down with it -- while Pine
    simply types the variable by what the branch stores.
    """
    types = _types(NA_SETUP + '''
def main(flag: bool, src: float):
    __block_result__ = na
    if flag:
        __block_result__ = ta.sma(src, 3)
    return __block_result__
''', 'main')
    assert types['__block_result__'] == FLOAT


def __test_a_binding_that_only_ever_holds_na_stays_typeless__():
    """
    Nothing to infer, and nothing to invent.

    Pine rejects ``x = na`` outright -- a variable needs a declared type when
    an untyped na is all it gets -- so the honest answer is the typeless one,
    not a guessed float and not an UNKNOWN that would read as a failure.
    """
    types = _types(NA_SETUP + '''
def main(flag: bool):
    empty = na
    if flag:
        empty = na
    return empty
''', 'main')
    assert types['empty'] == TYPELESS


def __test_a_typeless_argument_pins_as_a_wildcard__():
    """
    A pin is a witness VALUE per argument, and na is no witness.

    The same rule the selector already follows for a typeless default: it
    answers every annotation, so it discriminates nothing -- which is exactly
    what the wildcard says. It never makes a site pinnable on its own: without
    an int-typed argument there is nothing for the pin to correct.
    """
    assert pin_for([TYPELESS, INT]) == PIN_ANY + 'i'
    assert pin_for([TYPELESS]) is None
    assert not is_int_typed(TYPELESS)


def __test_a_typeless_type_renders_as_na__():
    """It is what a user reads in a message, so it is spelled Pine's way"""
    assert render_ty(TYPELESS) == 'na'


# --- 3. annotations --------------------------------------------------------

@pytest.mark.parametrize("spelling,expected", [
    ('list[int]', array_of(INT)),
    ('list[float]', array_of(FLOAT)),
    ('Array[int]', array_of(INT)),
    ('SequenceView[float]', array_of(FLOAT)),
    ('Matrix[float]', matrix_of(FLOAT)),
    ('dict[str, float]', map_of(STR, FLOAT)),
    ('Map[str, int]', map_of(STR, INT)),
    # Nested, which is the form a ``map<string, array<float>>`` arrives in
    ('dict[str, list[float]]', map_of(STR, array_of(FLOAT))),
    ('list[list[int]]', array_of(array_of(INT))),
    # The Pine wrappers are transparent to the shape
    ('Series[list[int]]', array_of(INT)),
    ('Persistent[dict[str, float]]', map_of(STR, FLOAT)),
    ('list[int] | NA', array_of(INT)),
    # A bare container says nothing about its elements
    ('list', OBJECT),
    ('dict', OBJECT),
    # A Pine tuple is a shape of its own -- see test_115 for the whole family
    ('tuple[int, int]', tuple_of([INT, INT])),
    # What Pine has no container for stays an opaque object
    ('set[int]', OBJECT),
    # A class the LIB publishes is nameable without importing anything
    ('Line', object_ty(builtin_class_id('Line'))),
    ('list[Label]', array_of(object_ty(builtin_class_id('Label')))),
])
def __test_an_annotation_spells_a_whole_shape__(spelling: str, expected: str):
    """The declared type is the type, containers and classes included"""
    assert _annotation(spelling) == expected


@pytest.mark.parametrize("spelling,expected", [
    ('Pivot', 'o:m#Pivot'),
    ('list[Pivot]', 'a:o:m#Pivot'),
    ('Series[Pivot]', 'o:m#Pivot'),
    ('dict[str, Pivot]', 'M:s:o:m#Pivot'),
    ('matrix[Pivot]', UNKNOWN),
])
def __test_a_class_annotation_carries_the_class_id__(spelling: str, expected: str):
    """A class is (module, name), so the module key travels with it"""
    assert _annotation(spelling, {'Pivot': 'm#Pivot'}) == expected
