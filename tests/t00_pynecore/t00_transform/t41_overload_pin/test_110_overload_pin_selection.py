"""
The overload pin as the selector's exact pass: defaults, classes, keywords and candidates.

The static selection is the ordinary selector's exact pass run on types: a pinned
call is typed by the implementation it selects, defaulted and ``None``-defaulted
parameters answer the way the runtime does, an object is read by its class, a
call with keywords is bound by name, and the candidates are what the selector can
run.
"""
import ast

import pytest

from pynecore.core.instance_state import _make_state
from pynecore.core.overload import Implementation, _select  # noqa: internal API
from pynecore.transformers.function_isolation import FunctionIsolationTransformer
from pynecore.transformers.layout_emit import apply_layout
from pynecore.transformers.persistent import PersistentTransformer
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.pine_type_rules import (
    FIT_OMISSIBLE, FIT_REQUIRED, INT, ImplSig, NONE_DEFAULT, OBJECT, TYPELESS,
    annotation_takes_none, class_id, default_fit, object_ty, overload_bind, overload_binding,
    overload_candidates, overload_choice, overload_pick,
)
from pynecore.transformers.pine_type_transformer import PineTypeTransformer
from pynecore.transformers.series import SeriesTransformer
from pynecore.transformers.slot_layout import ModuleLayout
from pynecore.types.box import Box
from pynecore.types.color import Color
from pynecore.types.line import Line
from pynecore.types.na import NA


def _transform(source: str, mod_name: str) -> tuple[dict, str]:
    """Run the slot mini pipeline WITH the type pass and exec the result.

    The type pass sits exactly where the real pipeline puts it: after the
    closure arguments, before the series and isolation passes.

    :param source: Pyne-style module source.
    :param mod_name: Unique module name (isolates the overload registry).
    :return: (exec'd module namespace, unparsed transformed source)
    """
    tree = ast.parse(source)
    layout = ModuleLayout()
    tree = PineTypeTransformer(None).visit(tree)
    tree = SeriesTransformer(layout).visit(tree)
    tree = PersistentTransformer(layout).visit(tree)
    tree = FunctionIsolationTransformer(layout).visit(tree)
    tree = apply_layout(tree, layout)
    ast.fix_missing_locations(tree)
    ns: dict = {'__name__': mod_name}
    exec(compile(tree, '<overload-pin-test>', 'exec'), ns)  # noqa: S102
    return ns, ast.unparse(tree)


PIN_SRC = '''
from pynecore.core.overload import overload

@overload
def f(x: int) -> float:
    return 1.0

@overload
def f(x: float) -> float:
    return 2.0
'''


# --- the pin as the selector's exact pass --------------------------------

#: Two groups composed: ``h`` returns a different type per implementation, so
#: the group itself has no type -- only the SELECTED implementation does.
COMPOSED_GROUPS = '''
from pynecore.core.overload import overload

@overload
def h(x: int) -> int:
    return x / 2

@overload
def h(x: float) -> float:
    return x / 2

@overload
def g(x: int) -> str:
    return 'int-impl'

@overload
def g(x: float) -> str:
    return 'float-impl'
'''


def __test_a_pinned_call_is_typed_by_the_implementation_it_selects__():
    """
    A pin has already named an implementation, so its return types the call.

    ``h(1)`` pins ``'i'``, and that pin IS the exact pass of the runtime
    selector: the int implementation runs, so the call is int-typed however
    much the two implementations disagree. Reading the GROUP's type there left
    ``h(1)`` UNKNOWN, ``g(h(1))`` unpinned, and the outer site dispatching on
    the value ``h`` produces -- 0.5, the float implementation TradingView
    never picks.
    """
    table = infer_module(ast.parse(COMPOSED_GROUPS + '''
def main(r: int):
    return g(h(1))
'''), 'test')
    assert table.funcs['h'].ret == '?'
    assert [call.ty for call in table.calls if call.callee == 'h'] == ['i']
    assert [call.pin for call in table.calls if call.callee == 'g'] == ['i=0']


def __test_the_composed_pin_reaches_the_int_implementation__():
    """ The composed groups run the way the pins say, through the pipeline """
    ns, _ = _transform(COMPOSED_GROUPS + '''
def main(r: int):
    return h(1), g(h(1))
''', 'pin_mod_composed')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == (0.5, 'int-impl')


@pytest.mark.parametrize("impls,pin,expected", [
    # The implementation whose parameters ARE the pin, in either order
    pytest.param([ImplSig(('i',), 1, False, 'i', 'n'), ImplSig(('f',), 1, False, 'f', 'n')],
                 'i', 'i', id='exact_int_listed_first'),
    pytest.param([ImplSig(('f',), 1, False, 'f', 'n'), ImplSig(('i',), 1, False, 'i', 'n')],
                 'i', 'i', id='exact_int_listed_second'),
    pytest.param([ImplSig(('i', 'i'), 2, False, 'A', 'nn'),
                  ImplSig(('f', 'i'), 2, False, 'B', 'nn')], 'ii', 'A', id='exact_two_positions'),
    # No exact match: the exact pass answers nothing, and the widening pass that
    # takes the int for the float is ``resolve_pin``'s (``RESOLVED_PINS`` below)
    pytest.param([ImplSig(('f',), 1, False, 'f', 'n')], 'i', None, id='no_exact_match'),
    # An earlier implementation that takes anything would win on declaration
    # order, so the site is unanswerable rather than overruled
    pytest.param([ImplSig(('?',), 1, False, 'x', 'n'), ImplSig(('i',), 1, False, 'i', 'n')],
                 'i', None, id='earlier_takes_anything'),
    pytest.param([ImplSig(('i',), 1, False, 'i', 'n'), ImplSig(('?',), 1, False, 'x', 'n')],
                 'i', 'i', id='later_takes_anything'),
    # An implementation the defaults let take one argument is reached only by
    # the selector's SECOND half, so the exact-arity one wins wherever there
    # is one, whatever the declaration order
    pytest.param([ImplSig(('i', 'f'), 1, False, 'x', 'ny'),
                  ImplSig(('i',), 1, False, 'i', 'n')], 'i', 'i', id='exact_arity_beats_defaulted'),
    # ... and answers the pin itself where there is not
    pytest.param([ImplSig(('i', 'i'), 1, False, 'x', 'ny'),
                  ImplSig(('f',), 1, False, 'f', 'n')], 'i', 'x', id='defaulted_answers_alone'),
    # A default the exact pass would REJECT (an int default under a float
    # parameter) takes the implementation out of that pass entirely
    pytest.param([ImplSig(('i', 'f'), 1, False, 'x', 'nn')], 'i', None,
                 id='default_rejected_by_exact_pass'),
    # A default this pass cannot type leaves the site unanswerable
    pytest.param([ImplSig(('i', 'i'), 1, False, 'x', 'n?')], 'i', None, id='untypable_default'),
    # A parameter beyond the pin with no default at all: the bind fails
    pytest.param([ImplSig(('i', 'i'), 2, False, 'x', 'nn')], 'i', None, id='required_beyond_pin'),
    # A keyword-only parameter is bound and type-checked with the rest, so a
    # fitting default keeps the implementation and a rejected one drops it
    pytest.param([ImplSig(('i',), 1, False, 'x', 'ny')], 'i', 'x', id='keyword_only_default_fits'),
    pytest.param([ImplSig(('i',), 1, False, 'x', 'nn')], 'i', None,
                 id='keyword_only_default_rejected'),
    # A ``*args`` implementation can take any shape and matches none exactly
    pytest.param([ImplSig((), 0, True, 'x', ''), ImplSig(('i',), 1, False, 'i', 'n')], 'i', None,
                 id='star_args_matches_nothing_exactly'),
    # An arity nothing answers
    pytest.param([ImplSig(('i',), 1, False, 'i', 'n')], 'ii', None, id='arity_nothing_answers'),
])
def __test_the_static_selection_is_the_exact_pass__(impls: list[ImplSig], pin: str,
                                                    expected: str | None):
    """ Only what the selector's first pass settles is answered here """
    assert overload_pick(impls, pin) == expected


DEFAULTED_GROUPS = '''
from pynecore.core.overload import overload

@overload
def h(x: int, y: int = 0) -> int:
    return x / 2 + y

@overload
def h(x: float) -> float:
    return x / 2 + 100

@overload
def g(x: int) -> str:
    return 'int-impl'

@overload
def g(x: float) -> str:
    return 'float-impl'
'''


def __test_a_defaulted_parameter_keeps_the_selected_return_type__():
    """
    The exact pass binds the omitted defaults, so the pin still names one.

    ``h(1)`` reaches ``h(x: int, y: int = 0)``: the selector's positional half
    skips it on arity, and its second half binds ``y`` to the default and
    type-checks that too. Reading only the first half left ``h(1)`` UNKNOWN,
    which unpinned ``g(h(1))`` and sent it to the float implementation.
    """
    table = infer_module(ast.parse(DEFAULTED_GROUPS + '''
def main(r: int):
    return g(h(1))
'''), 'test')
    assert [call.ty for call in table.calls if call.callee == 'h'] == ['i']
    assert [call.pin for call in table.calls if call.callee == 'g'] == ['i=0']


def __test_a_defaulted_pin_reaches_the_int_implementation__():
    """ The defaulted group runs the way the pin says, through the pipeline """
    ns, _ = _transform(DEFAULTED_GROUPS + '''
def main(r: int):
    return h(1), g(h(1))
''', 'pin_mod_defaulted')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == (0.5, 'int-impl')


#: The same shape, with the int implementation's default spelled ``None``.
#: MEASURED against ``core/overload.py::_check_type``: ``None`` is not an
#: ``int``, so the selector's exact pass drops that implementation and its
#: widening pass takes the float one -- ``h(1)`` runs ``h(x: float)``.
NONE_DEFAULT_GROUPS = '''
from pynecore.core.overload import overload

@overload
def h(x: int, y: int = None) -> int:
    return 1

@overload
def h(x: float, y: float = 0.0) -> float:
    return 2.5

@overload
def g(x: int) -> str:
    return 'int-impl'

@overload
def g(x: float) -> str:
    return 'float-impl'
'''

#: ... and with an annotation that DOES take it, which is the whole point of
#: writing ``| None``: the exact pass keeps the int implementation.
OPTIONAL_DEFAULT_GROUPS = NONE_DEFAULT_GROUPS.replace('y: int = None', 'y: int | None = None')


def __test_a_none_default_the_annotation_rejects_answers_nothing__():
    """
    ``y: int = None`` takes its implementation out of the exact pass.

    ``int`` and ``int | None`` are the same Pine type, so the type character
    cannot tell them apart -- and the runtime does, because it type-checks the
    bound default like any other value. Reading the ``None`` as typeless made
    the static pass answer ``h(1)`` with the int implementation while the
    selector ran the float one, and the pin that inconsistency handed to
    ``g(h(1))`` forced the int implementation on a float value.

    The widening pass is the one that answers, as it does at run time: it takes
    the int witness for ``h(x: float, ...)``, so ``h(1)`` is a float, and the
    float-typed argument of ``g`` takes the float implementation.
    """
    table = infer_module(ast.parse(NONE_DEFAULT_GROUPS + '''
def main(r: int):
    return g(h(1))
'''), 'test')
    assert [call.pin for call in table.calls if call.callee == 'h'] == ['i=1']
    assert [call.ty for call in table.calls if call.callee == 'h'] == ['f']
    assert [call.pin for call in table.calls if call.callee == 'g'] == ['f=1']


def __test_a_none_default_dispatches_the_way_the_static_pass_says__():
    """ The unpinned group falls back to the values, and they agree """
    ns, _ = _transform(NONE_DEFAULT_GROUPS + '''
def main(r: int):
    return h(1), g(h(1))
''', 'pin_mod_none_default')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == (2.5, 'float-impl')


def __test_an_optional_annotation_takes_the_none_default__():
    """ ``y: int | None = None`` binds, so the int implementation is picked """
    table = infer_module(ast.parse(OPTIONAL_DEFAULT_GROUPS + '''
def main(r: int):
    return g(h(1))
'''), 'test')
    assert [call.ty for call in table.calls if call.callee == 'h'] == ['i']
    assert [call.pin for call in table.calls if call.callee == 'g'] == ['i=0']

    ns, _ = _transform(OPTIONAL_DEFAULT_GROUPS + '''
def main(r: int):
    return h(1), g(h(1))
''', 'pin_mod_optional_default')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == (1, 'int-impl')


@pytest.mark.parametrize("annotation,expected", [
    ('int', False),
    ('float', False),
    ('str', False),
    ('int | None', True),
    ('None | int', True),
    ('Optional[int]', True),
    ('Union[int, None]', True),
    ('Union[int, str]', False),
    ('Any', True),
    ('object', True),
    ('None', True),
    ('"int | None"', True),
    ('"_ExitOrderKey"', False),
    # The absence markers the Pine type reads THROUGH are not None-takers:
    # neither an ``NA`` instance nor a ``Series`` answers ``isinstance(None, ..)``
    ('NA[int]', False),
    ('int | NA', False),
    ('Series[float]', False),
    ('list[int]', False),
])
def __test_which_annotations_take_a_none_default__(annotation: str, expected: bool):
    """ Mirrors ``_check_type(None, hint, strict=True)``, spelling by spelling """
    assert annotation_takes_none(ast.parse(annotation, mode='eval').body) is expected


def __test_a_missing_annotation_takes_a_none_default__():
    """ An unannotated parameter reads as ``Any`` at run time, which takes it """
    assert annotation_takes_none(None) is True


@pytest.mark.parametrize("declared,default,takes_none,expected", [
    ('i', NONE_DEFAULT, True, FIT_OMISSIBLE),
    ('i', NONE_DEFAULT, False, FIT_REQUIRED),
    # ``na`` and the dynamic-default sentinel are omissible whatever the
    # annotation says: the first satisfies every type, the second is skipped
    ('i', TYPELESS, False, FIT_OMISSIBLE),
    ('i', 'i', False, FIT_OMISSIBLE),
    ('f', 'i', False, FIT_REQUIRED),
    ('i', None, False, FIT_REQUIRED),
])
def __test_the_fit_of_one_default__(declared: str, default: str | None,
                                    takes_none: bool, expected: str):
    """ Only a literal ``None`` is decided by the annotation's None-acceptance """
    assert default_fit(declared, default, takes_none) == expected


def __test_a_required_parameter_beyond_the_pin_answers_nothing__():
    """
    A parameter the call does not fill and no default covers is a non-match.

    ``h(1)`` cannot bind ``h(x: int, y: int)`` at all, in either pass, so the
    selector's widening pass takes the int witness for ``h(x: float)``: the call
    is a float, the way the runtime selects it.
    """
    table = infer_module(ast.parse('''
from pynecore.core.overload import overload

@overload
def h(x: int, y: int) -> int:
    return x / 2 + y

@overload
def h(x: float) -> float:
    return x / 2

def main(r: int):
    return h(1)
'''), 'test')
    assert [call.pin for call in table.calls if call.callee == 'h'] == ['i=1']
    assert [call.ty for call in table.calls if call.callee == 'h'] == ['f']


def __test_a_module_level_pin_binds_in_place__():
    """
    Module level owns no anchor, so a pinned site binds its dispatcher there.

    ``R / 8`` is int-TYPED with a fractional value: left alone, the top-level
    call resolves from the VALUE and runs the float implementation. Only the
    int-typed site names the int implementation, the float one the float one.
    """
    ns, dump = _transform(PIN_SRC + '''
R = 14
pinned = f(R / 8)
plain = f(R * 1.0)
''', 'pin_mod_module')
    assert "pinned = __bind_pinned·__(f, 'i=0')(R / 8)" in dump
    assert "plain = __bind_pinned·__(f, 'f=1')(R * 1.0)" in dump
    assert ns['pinned'] == 1.0
    assert ns['plain'] == 2.0


#: Two classes a group may tell apart at a position the pin has no witness for
PIVOT_TY = object_ty(class_id('test', 'Pivot'))
HOLDER_TY = object_ty(class_id('test', 'Holder'))


@pytest.mark.parametrize("impls,pin,shapes,expected", [
    # An object of a known class is taken only by the implementation declaring
    # its class: the selector checks the object against the parameter's class
    pytest.param([ImplSig((HOLDER_TY, 'i'), 2, False, 'A', 'nn'),
                  ImplSig((PIVOT_TY, 'i'), 2, False, 'B', 'nn')], '*i', [PIVOT_TY, INT], 'B',
                 id='class_picks_its_implementation'),
    # ... or by one declaring nothing there, which may take anything: an earlier
    # such one leaves the site unanswerable, a later one is never reached
    pytest.param([ImplSig(('?', 'i'), 2, False, 'A', 'nn'),
                  ImplSig((PIVOT_TY, 'i'), 2, False, 'B', 'nn')], '*i', [PIVOT_TY, INT], None,
                 id='earlier_untyped_position'),
    pytest.param([ImplSig((PIVOT_TY, 'i'), 2, False, 'B', 'nn'),
                  ImplSig(('?', 'i'), 2, False, 'A', 'nn')], '*i', [PIVOT_TY, INT], 'B',
                 id='later_untyped_position'),
    # A position of no known class says nothing, so the first implementation
    # that could take it leaves the site unanswerable
    pytest.param([ImplSig((HOLDER_TY, 'i'), 2, False, 'A', 'nn'),
                  ImplSig((PIVOT_TY, 'i'), 2, False, 'B', 'nn')], '*i', [OBJECT, INT], None,
                 id='unknown_class'),
    pytest.param([ImplSig((PIVOT_TY, 'i'), 2, False, 'B', 'nn')], '*i', [], None, id='no_shapes'),
    # Two classed positions both have to match
    pytest.param([ImplSig((PIVOT_TY, HOLDER_TY), 2, False, 'A', 'nn'),
                  ImplSig((PIVOT_TY, PIVOT_TY), 2, False, 'B', 'nn')], '**', [PIVOT_TY, PIVOT_TY],
                 'B', id='two_classed_positions'),
    # The second half of the pass reads a classed position the same way
    pytest.param([ImplSig((HOLDER_TY, 'i'), 1, False, 'A', 'ny'),
                  ImplSig((PIVOT_TY, 'i'), 1, False, 'B', 'ny')], '*', [PIVOT_TY], 'B',
                 id='second_half_reads_class'),
    # A typeless na is taken for whatever a position declares -- a class, a
    # string, a container -- so the first implementation the other positions
    # let through runs; a position declaring nothing still says nothing
    pytest.param([ImplSig((HOLDER_TY, 'i'), 2, False, 'A', 'nn'),
                  ImplSig((PIVOT_TY, 'i'), 2, False, 'B', 'nn')], '*i', [TYPELESS, INT], 'A',
                 id='typeless_na_takes_class'),
    pytest.param([ImplSig((PIVOT_TY, 'i'), 2, False, 'A', 'nn'),
                  ImplSig((PIVOT_TY, 's'), 2, False, 'B', 'nn')], '**', [PIVOT_TY, TYPELESS], 'A',
                 id='typeless_na_takes_string'),
    pytest.param([ImplSig((HOLDER_TY, 'a:' + PIVOT_TY), 2, False, 'A', 'nn'),
                  ImplSig((PIVOT_TY, 's'), 2, False, 'B', 'nn')], '**', [PIVOT_TY, TYPELESS], 'B',
                 id='typeless_na_takes_container'),
    pytest.param([ImplSig((PIVOT_TY, '?'), 2, False, 'A', 'nn'),
                  ImplSig((PIVOT_TY, 's'), 2, False, 'B', 'nn')], '**', [PIVOT_TY, TYPELESS], None,
                 id='typeless_na_untyped_position'),
])
def __test_the_static_selection_reads_an_object_by_its_class__(impls: list[ImplSig], pin: str,
                                                               shapes: list[str],
                                                               expected: str | None):
    """A position the pin has no witness for is read from the argument's class"""
    assert overload_pick(impls, pin, shapes) == expected
    choice = overload_choice(impls, pin, shapes)
    assert choice is (None if expected is None else next(i for i in impls if i.ret == expected))


@pytest.mark.parametrize("impls,chars,shapes,kw_chars,kw_shapes,expected", [
    # A keyword binds to the parameter of its name, and the first implementation
    # whose every bound value fits is the one that runs
    pytest.param([ImplSig((PIVOT_TY, 's'), 2, False, 'A', 'nn', ('this', 'sess')),
                  ImplSig((PIVOT_TY, 's', 's'), 3, False, 'B', 'nnn', ('this', 'sess', 'tz'))],
                 '*', [PIVOT_TY], {'sess': 's', 'tz': 's'}, {'sess': 's', 'tz': 's'}, 'B',
                 id='keywords_fill_three_parameters'),
    pytest.param([ImplSig((PIVOT_TY, 's'), 2, False, 'A', 'nn', ('this', 'sess')),
                  ImplSig((PIVOT_TY, 's', 's'), 3, False, 'B', 'nnn', ('this', 'sess', 'tz'))], '*',
                 [PIVOT_TY], {'sess': 's'}, {'sess': 's'}, 'A', id='keyword_fills_two_parameters'),
    # The receiver's class rules an implementation out before its keywords are read
    pytest.param([ImplSig((HOLDER_TY, 's'), 2, False, 'A', 'nn', ('this', 'sess')),
                  ImplSig((PIVOT_TY, 's'), 2, False, 'B', 'nn', ('this', 'sess'))],
                 '*', [PIVOT_TY], {'sess': 's'}, {'sess': 's'}, 'B', id='receiver_class_rules_out'),
    # A parameter left out has to have a default the exact pass accepts
    pytest.param([ImplSig((PIVOT_TY, 's', 'i'), 2, False, 'A', 'nny', ('this', 'sess', 'n'))], '*',
                 [PIVOT_TY], {'sess': 's'}, {'sess': 's'}, 'A',
                 id='omitted_parameter_default_fits'),
    pytest.param([ImplSig((PIVOT_TY, 's', 'i'), 3, False, 'A', 'nnn', ('this', 'sess', 'n'))], '*',
                 [PIVOT_TY], {'sess': 's'}, {'sess': 's'}, None, id='omitted_parameter_no_default'),
    # A keyword no parameter is named by fails the bind, unless a keyword-only
    # parameter the shape does not name could take it
    pytest.param([ImplSig((PIVOT_TY,), 1, False, 'A', 'n', ('this',)),
                  ImplSig((PIVOT_TY, 's'), 2, False, 'B', 'nn', ('this', 'sess'))], '*', [PIVOT_TY],
                 {'sess': 's'}, {'sess': 's'}, 'B', id='unknown_keyword_skips_implementation'),
    pytest.param([ImplSig((PIVOT_TY,), 1, False, 'A', 'ny', ('this',)),
                  ImplSig((PIVOT_TY, 's'), 2, False, 'B', 'nn', ('this', 'sess'))], '*', [PIVOT_TY],
                 {'sess': 's'}, {'sess': 's'}, None, id='keyword_only_parameter_may_take_it'),
    # A keyword for a position already filled fails the bind
    pytest.param([ImplSig((PIVOT_TY, 's'), 2, False, 'A', 'nn', ('this', 'sess'))], '*s',
                 [PIVOT_TY, 's'], {'sess': 's'}, {'sess': 's'}, None,
                 id='keyword_for_filled_position'),
    # A keyword of no witness and no class says nothing
    pytest.param([ImplSig((PIVOT_TY, 's'), 2, False, 'A', 'nn', ('this', 'sess'))], '*', [PIVOT_TY],
                 {'sess': '*'}, {'sess': OBJECT}, None, id='keyword_without_witness_or_class'),
    # A typeless na keyword is taken by whatever its parameter declares
    pytest.param([ImplSig((PIVOT_TY, 's'), 2, False, 'A', 'nn', ('this', 'sess')),
                  ImplSig((PIVOT_TY, HOLDER_TY), 2, False, 'B', 'nn', ('this', 'top'))],
                 '*', [PIVOT_TY], {'top': '*'}, {'top': TYPELESS}, 'B', id='typeless_na_keyword'),
])
def __test_a_call_with_keywords_is_bound_by_name__(impls: list[ImplSig], chars: str,
                                                   shapes: list[str], kw_chars: dict[str, str],
                                                   kw_shapes: dict[str, str],
                                                   expected: str | None):
    """A keyword call is the selector's bind-and-check pass, read statically"""
    assert overload_bind(impls, chars, shapes, kw_chars, kw_shapes) == expected
    choice = overload_binding(impls, chars, shapes, kw_chars, kw_shapes)
    assert choice is (None if expected is None else next(i for i in impls if i.ret == expected))


LINES_TY = 'a:' + PIVOT_TY
BOXES_TY = 'a:' + HOLDER_TY
PIVOT_MAP_TY = 'M:s:' + PIVOT_TY


@pytest.mark.parametrize("impls,pin,shapes,expected", [
    # A container of a known element: the declared type itself takes it for
    # sure, a container of another kind never does
    pytest.param([ImplSig((PIVOT_MAP_TY,), 1, False, 'M', 'n'),
                  ImplSig((LINES_TY,), 1, False, 'A', 'n')], '*', [LINES_TY], [1],
                 id='other_container_kind_never_takes'),
    pytest.param([ImplSig((LINES_TY,), 1, False, 'A', 'n'),
                  ImplSig((BOXES_TY,), 1, False, 'B', 'n')], '*', [LINES_TY], [0],
                 id='declared_container_takes_for_sure'),
    # ... while one of the same kind with another element may take it: an empty
    # one passes for the first ``list[...]`` parameter
    pytest.param([ImplSig((BOXES_TY,), 1, False, 'B', 'n'),
                  ImplSig((LINES_TY,), 1, False, 'A', 'n')], '*', [LINES_TY], [0, 1],
                 id='same_kind_other_element_may_take'),
    # A scalar or a class parameter never takes a container
    pytest.param([ImplSig(('f',), 1, False, 'F', 'n'), ImplSig((PIVOT_TY,), 1, False, 'P', 'n'),
                  ImplSig((LINES_TY,), 1, False, 'A', 'n')], '*', [LINES_TY], [2],
                 id='scalar_and_class_never_take_container'),
    # A container of numbers is matched by a sampled element that may not be of
    # its declared type, so not even the declared type is sure to take it
    pytest.param([ImplSig(('M:s:f',), 1, False, 'F', 'n'), ImplSig(('M:s:i',), 1, False, 'I', 'n')],
                 '*', ['M:s:f'], [0, 1], id='number_container_not_sure'),
    # A color: a color parameter takes it, any other parameter may take the
    # typeless na a color na is
    pytest.param([ImplSig(('c',), 1, False, 'C', 'n'), ImplSig(('s',), 1, False, 'S', 'n')],
                 '*', ['c'], [0], id='color_parameter_takes_color'),
    pytest.param([ImplSig(('s',), 1, False, 'S', 'n'), ImplSig(('c',), 1, False, 'C', 'n')],
                 '*', ['c'], [0, 1], id='other_parameter_may_take_color_na'),
    # No implementation is sure to take the call: the one left is what runs where
    # every other one is out of the widening pass's reach too -- a class mismatch is
    pytest.param([ImplSig((PIVOT_TY, 'f'), 2, False, 'P', 'nn'),
                  ImplSig((HOLDER_TY, 'f'), 2, False, 'H', 'nn')], '**', [HOLDER_TY, 'f'], [1],
                 id='class_mismatch_out_of_reach'),
    # ... an int argument for a float parameter is not, the widening pass takes it
    pytest.param([ImplSig(('f', 's'), 2, False, 'F', 'nn'),
                  ImplSig(('i', '?'), 2, False, 'I', 'nn')], 'is', [], None,
                 id='int_for_float_widened'),
    # ... a bool for an int parameter is
    pytest.param([ImplSig(('b', 's'), 2, False, 'B', 'nn'),
                  ImplSig(('i', '?'), 2, False, 'I', 'nn')], 'is', [], [1],
                 id='bool_for_int_out_of_reach'),
    # ... nor is the na of a class for a float parameter, which that pass takes
    pytest.param([ImplSig(('f', 'f'), 2, False, 'F', 'nn'),
                  ImplSig((PIVOT_TY, '?'), 2, False, 'P', 'nn')], '*f', [PIVOT_TY, 'f'], None,
                 id='class_na_for_float_widened'),
    # ... nor a default the exact pass rejects, which that pass may take
    pytest.param([ImplSig(('i', 'f'), 1, False, 'X', 'nn'), ImplSig(('?',), 1, False, 'U', 'n')],
                 'i', [], None, id='rejected_default_widened'),
    # ... while an arity the call does not meet is
    pytest.param([ImplSig(('i', 'f'), 2, False, 'X', 'nn'), ImplSig(('?',), 1, False, 'U', 'n')],
                 'i', [], [1], id='unmet_arity_out_of_reach'),
])
def __test_the_candidates_are_what_the_selector_can_run__(impls: list[ImplSig], pin: str,
                                                          shapes: list[str],
                                                          expected: list[int] | None):
    """The candidate walk collects what may run, and answers only where nothing else can"""
    assert overload_candidates(impls, pin, shapes) == expected


def __test_the_candidate_readings_hold_at_run_time__():
    """The container, color and widening readings hold in the runtime selector itself.

    The values behind the container, color and widening readings, through the
    runtime selector itself: an empty list passes for the first ``list[...]``
    implementation whatever its element, a list of objects for the one of its
    class, a color na (the typeless na) for a string parameter, the na of a class
    for a float parameter in the widening pass
    """
    def boxes(x: list[Box]) -> str:
        return 'boxes'

    def lines(x: list[Line]) -> str:
        return 'lines'

    def mapped(x: dict[str, Line]) -> str:
        return 'map'

    group = [Implementation(boxes), Implementation(lines)]
    assert _select(group, ([],), {}).func is boxes
    assert _select(group, ([NA(Line)],), {}).func is lines
    assert _select([Implementation(mapped), Implementation(lines)], ([],), {}).func is lines
    assert _select([Implementation(mapped), Implementation(lines)], (NA(list),), {}).func is lines

    def text(x: str) -> str:
        return 'str'

    def color(x: Color) -> str:
        return 'color'

    assert _select([Implementation(text), Implementation(color)], (NA(None),), {}).func is text
    assert _select([Implementation(text), Implementation(color)], (NA(Color),), {}).func is color

    def number(x: float) -> str:
        return 'float'

    assert _select([Implementation(number)], (NA(Line),), {}).func is number


CANDIDATE_GROUPS = '''
from pynecore.core.overload import overload
from pynecore.lib import array, na
from pynecore.types import Box, Label, Line

@overload
def count(x: list[Line]) -> int:
    return array.size(x)

@overload
def count(x: list[Box]) -> int:
    return array.size(x) + 1

@overload
def first(x: list[Box]) -> Box:
    return array.get(x, 0)

@overload
def first(x: list[Line]) -> Line:
    return array.get(x, 0)

@overload
def tag(x: dict[str, Label], y: str) -> str:
    return y

@overload
def tag(x: list[Line], y: str) -> int:
    return 1
'''


def __test_a_call_the_candidates_agree_on_is_typed__():
    """A call whose candidate implementations agree is typed and pinned to Pine's choice.

    ``count(lines)`` runs the ``list[Line]`` implementation, declared first;
    ``first(lines)`` can run either by its values (an empty array of lines
    passes for the ``list[Box]`` one, declared first), so its pin names the
    ``list[Line]`` one Pine selects by index, and the call has its type; ``tag``
    takes an array by its kind, so a map runs the map implementation
    """
    table = infer_module(ast.parse(CANDIDATE_GROUPS + '''
def main():
    lines: list[Line] = array.new_line(0)
    labels: dict[str, Label] = {}
    n = count(lines)
    f = first(lines)
    t = tag(labels, 'x')
    u = tag(lines, 'x')
    return n
'''), 'test')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert (types['n'], types['f'], types['t'], types['u']) == ('i', 'o:lib#Line', 's', 'i')


@pytest.mark.parametrize("bare,expected", [
    # Unannotated: the selector checks the position against ``Any``
    pytest.param('11', 0, id='unannotated'),
    # A type this pass cannot read may reject the value: nothing is claimed
    pytest.param('', None, id='published_shape'),
    pytest.param('10', None, id='second_annotated'),
])
def __test_an_unannotated_position_takes_every_argument__(bare: str, expected: int | None):
    """ The exact pass takes any value for a parameter without an annotation """
    impls = [ImplSig(params=('?', '?'), required=2, open_ended=False, ret='f', fits='nn',
                     names=('x', 'y'), bare=bare),
             ImplSig(params=('i',), required=1, open_ended=False, ret='i', fits='n',
                     names=('x',))]
    choice = overload_choice(impls, '*f', ['a:i', 'f'])
    assert (None if choice is None else impls.index(choice)) == expected
    # Either way it is the only implementation the call can reach
    assert overload_candidates(impls, '*f', ['a:i', 'f']) == [0]


@pytest.mark.parametrize("bare,expected", [
    pytest.param('11', 0, id='unannotated'),
    pytest.param('', None, id='published_shape'),
])
def __test_an_unannotated_position_takes_every_keyword_argument__(bare: str,
                                                                  expected: int | None):
    """ A keyword bound to a parameter without an annotation is taken like a positional one """
    impls = [ImplSig(params=('?', '?'), required=2, open_ended=False, ret='f', fits='nn',
                     names=('x', 'y'), bare=bare)]
    choice = overload_binding(impls, '*', ['a:i'], {'y': '*'}, {'y': 'o:m#A'})
    assert (None if choice is None else impls.index(choice)) == expected
