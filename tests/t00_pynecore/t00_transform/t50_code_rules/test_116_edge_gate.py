"""
The ``@pyne edge`` gate: a module that promises to be Pine is held to it.

The promise has two halves. The STRUCTURAL half is the Pyne Edge profile --
the syntax a Pine program can be written with -- defined once in the
PyneIDE's spec, extracted into ``edge_rules.json`` and applied by
``pine_edge_gate`` on the tree as written. The TYPE half is that every value
has a known Pine type, which the inference reports once per cause through
``pine_type_report``. Both halves are diagnostics; in hand-written code they
are a coverage meter and stop nothing, in an edge module the first one is its
code's error, with a real caret.
"""
import ast
import builtins
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from pynecore.core.import_hook import PyneLoader
from pynecore.errorcodes import (
    TYPE_UNKNOWN_NAME, EdgeCallError, EdgePythonBuiltinError, EdgeSyntaxError, TypeUnknownNameError,
)
from ...pine_analysis import analyse_module
from pynecore.transformers import pine_edge_gate, module_interface
from pynecore.transformers.import_normalizer import ImportNormalizerTransformer
from pynecore.transformers.pine_edge_gate import (
    EDGE_RULES_VERSION, DIAG_ENV, edge_rules, gate_module, gated, render_diags,
)
from pynecore.transformers.pine_type_infer import infer_module, lib_star_exports
from pynecore.transformers.pine_type_table import Diag, PineTypeTable, Unknown, diag_error
from pynecore.transformers.pine_type_report import unknown_diags

_REPO_ROOT = Path(__file__).resolve().parents[4]
_JSON_PATH = _REPO_ROOT / 'src' / 'pynecore' / 'transformers' / 'edge_rules.json'


@pytest.fixture(autouse=True)
def _clean_registry():
    module_interface._registry.clear()
    module_interface._analysing.clear()
    yield
    module_interface._registry.clear()
    module_interface._analysing.clear()


def _gate(source: str) -> list[Diag]:
    return gate_module(ast.parse(source), source)


def _reasons(diags: list[Diag]) -> list[str]:
    return [diag.origin.reason for diag in diags if diag.origin is not None]


def _infer(source: str) -> tuple[ast.Module, PineTypeTable]:
    tree = ImportNormalizerTransformer().visit(ast.parse(source))
    return tree, infer_module(tree, 'probe.py')


def _type_diags(source: str) -> list[Diag]:
    _, table = _infer(source)
    return table.diags


HEAD = '''
from pynecore import lib
from pynecore.lib import script, close, math, ta, array
from pynecore.core.pine_udt import udt
from pynecore.core.pine_method import method
from pynecore.core.overload import overload
from dataclasses import field
'''


# --- 1. the rules are extracted, not written ------------------------------


def _load_collector():
    path = _REPO_ROOT / 'scripts' / 'edge_rules_collector.py'
    spec = importlib.util.spec_from_file_location('edge_rules_collector', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def __test_edge_rules_json_is_current__():
    """The committed rules are what the collector extracts from the spec today"""
    collector = _load_collector()
    spec_path = collector.default_spec_path()
    if not spec_path.exists():
        pytest.skip(f'the Pyne Edge spec is not checked out at {spec_path}')
    generated = collector.collect(collector.load_spec(spec_path))
    assert generated == json.loads(_JSON_PATH.read_text()), \
        'edge_rules.json is stale -- rerun scripts/edge_rules_collector.py'


def __test_the_gate_pins_the_profile_revision__():
    """A spec revision that was not re-extracted is an error, not a stale gate"""
    rules = edge_rules()
    assert rules['rules_version'] == EDGE_RULES_VERSION
    assert rules['v'] == _load_collector().SCHEMA_VERSION
    pine_edge_gate._rules = None
    saved = pine_edge_gate.EDGE_RULES_VERSION
    try:
        pine_edge_gate.EDGE_RULES_VERSION = '1999.01.1'
        with pytest.raises(RuntimeError, match='edge_rules_collector'):
            edge_rules()
    finally:
        pine_edge_gate.EDGE_RULES_VERSION = saved
        pine_edge_gate._rules = None


def __test_only_an_edge_module_is_gated__():
    """Only a module marked ``@pyne edge`` is gated, not a lib or an unmarked one."""
    assert gated('edge') and not gated('lib') and not gated(None)


# --- 2. the structural half --------------------------------------------------


@pytest.mark.parametrize("snippet,reason,code,words", [
    pytest.param('try:\n    x = 1\nexcept TypeError:\n    x = 2\n', 'edge-syntax', 'E0001', '`try`',
                 id='try_statement'),
    # Not at the start of the snippet: a string opening with ``with`` reads as SQL to the IDE
    pytest.param('x = 1\nwith open("f") as h:\n    pass\n', 'edge-syntax', 'E0001', '`with`',
                 id='with_statement'),
    pytest.param('match close:\n    case 1:\n        pass\n', 'edge-syntax', 'E0001', '`match`',
                 id='match_statement'),
    pytest.param('def f():\n    global g\n', 'edge-syntax', 'E0001', '`global`',
                 id='global_statement'),
    pytest.param('del close\n', 'edge-syntax', 'E0001', '`del`', id='del_statement'),
    pytest.param('assert close > 0, str.tostring(close)\n', 'edge-assert', 'E0004',
                 '`assert` message', id='assert_with_computed_message'),
    pytest.param('x = {1: 2}\n', 'edge-syntax', 'E0001', 'dict literal', id='dict_literal'),
    pytest.param('x = {1, 2}\n', 'edge-syntax', 'E0001', 'set literal', id='set_literal'),
    pytest.param('x = [i for i in (1, 2)]\n', 'edge-syntax', 'E0001', 'comprehension',
                 id='comprehension'),
    pytest.param('x = f"{close}"\n', 'edge-syntax', 'E0001', 'f-string', id='f_string'),
    pytest.param('x = (y := 1)\n', 'edge-syntax', 'E0001', '`:=`', id='walrus_operator'),
    pytest.param('x = close[1:2]\n', 'edge-syntax', 'E0001', 'slice', id='slice'),
    pytest.param('x = 1 | 2\n', 'edge-syntax', 'E0001', '`|`', id='bitwise_or'),
    pytest.param('x = 1 << 2\n', 'edge-syntax', 'E0001', '`<<`', id='left_shift'),
    pytest.param('x = close is None\n', 'edge-syntax', 'E0001', '`is`', id='is_comparison'),
    pytest.param('def f(*a):\n    pass\n', 'edge-syntax', 'E0001', '`*args`', id='star_args'),
    pytest.param('def f(a, *, b):\n    pass\n', 'edge-syntax', 'E0001', 'keyword-only',
                 id='keyword_only_parameter'),
    pytest.param('x = lambda: 1\n', 'edge-lambda', 'E0003', '`lambda`', id='lambda'),
    pytest.param('x = [1, 2]\n', 'edge-syntax', 'E0001', 'list literal', id='list_literal'),
    pytest.param('import os\n', 'edge-import', 'E0006', '`os`', id='os_import'),
    pytest.param('from typing import List\n', 'edge-import', 'E0006', '`typing.List`',
                 id='typing_import'),
    pytest.param('from . import sibling\n', 'edge-import', 'E0006', 'relative',
                 id='relative_import'),
    pytest.param('def f():\n    pass\nf.attr = 1\n', 'edge-attr-store', 'E0010', '`f`',
                 id='function_attribute_store'),
    pytest.param('x = print\nx(1)\n', 'edge-call', 'E0009', '`x`', id='call_through_an_alias'),
    pytest.param('exec("1")\n', 'edge-call', 'E0009', '`exec`', id='exec_call'),
])
def __test_a_construct_outside_the_profile_is_reported__(snippet: str, reason: str, code: str,
                                                         words: str):
    """A construct outside the Pyne Edge profile is reported with its code, name and fix."""
    diags = _gate(HEAD + snippet)
    assert diags, snippet
    assert _reasons(diags)[0] == reason, [diag.message for diag in diags]
    assert diags[0].code == code, diags[0].message
    assert words in diags[0].message, diags[0].message
    assert diags[0].fix


def __test_the_script_function_may_return_its_outputs_by_name__():
    """A dict literal with string keys is admitted as the script function's return value"""
    assert _gate(HEAD + '@script.indicator("x")\ndef main():\n    if close > 1:\n'
                        '        return {"a": close}\n    return {"a": close, "b": close + 1}\n') == []


@pytest.mark.parametrize("snippet", [
    pytest.param('@script.indicator("x")\ndef main():\n    x = {"a": close}\n', id='not_returned'),
    pytest.param('@script.indicator("x")\ndef main():\n    return {1: close}\n', id='number_key'),
    pytest.param('@script.indicator("x")\ndef main():\n    return {close: 1}\n', id='name_key'),
    pytest.param('@script.indicator("x")\ndef main():\n    return {"a": {"b": close}}\n',
                 id='nested_dict'),
    pytest.param('@script.indicator("x")\ndef main():\n    def helper():\n'
                 '        return {"a": close}\n    helper()\n', id='nested_function'),
    pytest.param('def helper():\n    return {"a": close}\n', id='plain_function'),
])
def __test_a_dict_literal_elsewhere_stays_outside_the_profile__(snippet: str):
    """A dict that is not the script function's string-keyed return value is rejected"""
    diags = _gate(HEAD + snippet)
    assert len(diags) == 1 and diags[0].code == 'E0001' and 'dict literal' in diags[0].message


def __test_a_returned_value_is_still_checked__():
    """The values of the returned dict are checked like any other expression"""
    diags = _gate(HEAD + '@script.indicator("x")\ndef main():\n    return {"a": [close]}\n')
    assert len(diags) == 1 and 'list literal' in diags[0].message


def __test_one_construct_is_one_finding__():
    """The walk does not descend into a rejected construct"""
    diags = _gate(HEAD + 'x = [i | 1 for i in {1, 2}]\n')
    assert len(diags) == 1 and diags[0].code == 'E0001' and 'comprehension' in diags[0].message


@pytest.mark.parametrize("snippet", [
    pytest.param('x = close + 1\ny = x // 2\nz = -x ** 2\nw = not (x > 1 and y < 2 or z == 3)\n',
                 id='operators'),
    pytest.param('x = (1, 2)\na, b = x\n', id='tuple_unpack'),
    pytest.param('import lib.TradingView.ta.v8\nfrom lib.mine import helper\n',
                 id='library_imports'),
    pytest.param('@script.indicator("x")\ndef main():\n    pass\n', id='indicator_decorator'),
    pytest.param('@lib.script.strategy("x")\ndef main():\n    pass\n',
                 id='qualified_strategy_decorator'),
    pytest.param('@udt\nclass Point:\n    """Two floats"""\n    x: float\n    y: float = 0.0\n',
                 id='udt_with_docstring_and_default'),
    pytest.param('@udt\nclass Bag:\n'
                 '    items: list = field(default_factory=lambda: array.new_float(0))\n',
                 id='udt_field_factory'),
    pytest.param('@method\ndef area(self: Bag) -> float:\n    return 1.0\n', id='method_decorator'),
    pytest.param('@overload\ndef f(x: int) -> int:\n    return x\n@overload\n'
                 'def f(x: float) -> float:\n    return x\n', id='overload_group'),
    pytest.param('def f(a, b=1):\n    return a + b\nx = f(1)\n'
                 'y = len("ab") + abs(-1) + max(1, 2) + int(1.5)\n',
                 id='default_parameter_and_builtin_calls'),
    pytest.param('__all__ = ["f"]\nfrom typing import Protocol, Any\n'
                 'class _ProtocolF(Protocol):\n    def __call__(self, x: int) -> Any: ...\n',
                 id='protocol_shim'),
    pytest.param('for i in range(3):\n    pass\nwhile close > 1:\n    break\n',
                 id='for_and_while_loops'),
    pytest.param('x = 1 if close > 1 else 2\nx += 1\n',
                 id='conditional_expression_and_augmented_assignment'),
    pytest.param('assert close > 0\nassert close > 1, "positive"\n',
                 id='assert_with_literal_message'),
    pytest.param('x = 1 in (1, 2)\ny = 3 not in (1, 2)\n', id='membership_tests'),
])
def __test_pine_is_let_through__(snippet: str):
    """Constructs Pine can be written with pass the structural gate without a finding."""
    diags = _gate(HEAD + snippet)
    assert not diags, [diag.message for diag in diags]


@pytest.mark.parametrize("snippet,found", [
    pytest.param('x = "\\N{DEGREE SIGN}"\n', [(0, 5, '\\N{DEGREE SIGN}')], id='plain_string'),
    # An escaped backslash, then the escape
    pytest.param('x = "\\\\\\N{DEGREE SIGN}"\n', [(0, 7, '\\N{DEGREE SIGN}')],
                 id='after_an_escaped_backslash'),
    # An escaped quote does not end the literal
    pytest.param('x = "\\"\\N{BULLET}"\n', [(0, 7, '\\N{BULLET}')], id='after_an_escaped_quote'),
    # Implicit concatenation over lines and a comment: every part is read
    pytest.param('x = ("a"  # "\\N{BULLET}"\n     "b\\N{DEGREE SIGN}" \'\\N{BULLET}\')\n',
                 [(1, 7, '\\N{DEGREE SIGN}'), (1, 25, '\\N{BULLET}')],
                 id='implicit_concatenation_over_lines'),
    # A raw part has no escapes, the part after it has
    pytest.param('x = r"\\N{x}" "\\N{BULLET}"\n', [(0, 14, '\\N{BULLET}')], id='after_a_raw_part'),
    pytest.param("x = u'''a\n\\N{BULLET}'''\n", [(1, 0, '\\N{BULLET}')],
                 id='triple_quoted_second_line'),
    # The column is a byte offset, as the tree's are
    pytest.param('x = "\u00e9" + "\\N{BULLET}"\n', [(0, 12, '\\N{BULLET}')],
                 id='after_a_non_ascii_character'),
    pytest.param('def f():\n    """deg \\N{DEGREE SIGN}"""\n    return 1\n',
                 [(1, 11, '\\N{DEGREE SIGN}')], id='function_docstring'),
    pytest.param('@udt\nclass C:\n    """\\N{BULLET}"""\n    x: int\n', [(2, 7, '\\N{BULLET}')],
                 id='udt_docstring'),
    pytest.param('__all__ = ["\\N{BULLET}"]\n', [(0, 12, '\\N{BULLET}')], id='all_entry'),
    pytest.param('assert close > 0, "\\N{BULLET}"\n', [(0, 19, '\\N{BULLET}')],
                 id='assert_message'),
])
def __test_a_named_unicode_escape_is_reported_where_it_is_written__(
        snippet: str, found: list[tuple[int, int, str]]):
    """
    A named Unicode escape is reported at the position where it is written.

    ``\\N{NAME}`` has no Pine form: the escape is read from the source, since
    the parsed value no longer shows how its character was written
    """
    first = HEAD.count('\n') + 1
    diags = _gate(HEAD + snippet)
    assert [(diag.line - first, diag.col, diag.end_line - first, diag.end_col)
            for diag in diags] == [(line, col, line, col + len(text)) for line, col, text in found]
    for diag, (_, _, text) in zip(diags, found):
        assert diag.code == 'E0001' and _reasons([diag]) == ['edge-syntax']
        assert diag.message == f'The named Unicode escape `{text}` is not allowed in the Pyne ' \
                               f'Edge profile.'
        assert diag.fix == 'write the character itself'


@pytest.mark.parametrize("snippet", [
    pytest.param('x = "\u00b0"\n', id='literal_character'),
    pytest.param('x = "\\u00b0" + "\\U000000b0" + "\\xb0" + "\\260"\n', id='other_escapes'),
    pytest.param('x = r"\\N{DEGREE SIGN}"\n', id='raw_string'),
    pytest.param('x = R"""\\N{x}"""\n', id='raw_triple_quoted_string'),
    pytest.param('x = "\\\\N{DEGREE SIGN}"\n', id='escaped_backslash'),
    pytest.param('x = "N{DEGREE SIGN}" + "\\n"\n', id='no_backslash'),
    pytest.param('# "\\N{DEGREE SIGN}"\nx = 1\n', id='comment'),
])
def __test_a_character_written_any_other_way_is_let_through__(snippet: str):
    """A character written literally or with any other escape than ``\\N{...}`` passes."""
    diags = _gate(HEAD + snippet)
    assert not diags, [diag.message for diag in diags]


def __test_a_named_escape_in_an_f_string_is_the_f_string_finding__():
    """The f-string is rejected whole: one construct, one finding"""
    diags = _gate(HEAD + 'x = f"\\N{DEGREE SIGN}"\ny = "a" f"\\N{BULLET}"\n')
    assert [diag.message for diag in diags] == [
        'An f-string is not allowed in the Pyne Edge profile.'] * 2


def __test_a_class_is_a_field_list__():
    """A class needs ``@udt``, no base and a body of annotated fields and methods only."""
    diags = _gate(HEAD + 'class A(object):\n    x: int\n')
    assert diags[0].code == 'E0008' and 'base classes' in diags[0].message
    diags = _gate(HEAD + 'class B:\n    x: int\n')
    assert diags[0].code == 'E0008' and 'decorator' in diags[0].message
    diags = _gate(HEAD + '@udt\nclass C:\n    x: int\n    y = 1\n')
    assert diags[0].code == 'E0008' and 'annotated fields and methods' in diags[0].message


@pytest.mark.parametrize('snippet', [
    pytest.param('def f():\n    return (1, 2, 3)\na, b = f()[:2]\n', id='module_level'),
    pytest.param('def f(x):\n    return (x, x, x)\ndef main():\n    a, b = f(1)[:2]\n'
                 '    return a + b\n', id='inside_a_function'),
])
def __test_a_prefix_unpack_is_the_one_slice__(snippet: str):
    """``a, b = f(...)[:2]``: Pine's ``[a, b] = f()`` over a longer tuple"""
    assert not _gate(HEAD + snippet)


@pytest.mark.parametrize('snippet', [
    # The bound is the number of targets, a constant, with nothing before it
    pytest.param('def f():\n    return (1, 2, 3)\na, b = f()[:3]\n',
                 id='bound_above_the_target_count'),
    pytest.param('def f():\n    return (1, 2, 3)\na, b = f()[1:3]\n', id='nonzero_start'),
    pytest.param('def f():\n    return (1, 2, 3)\na, b = f()[:2:1]\n', id='explicit_step'),
    pytest.param('def f():\n    return (1, 2, 3)\nn = 2\na, b = f()[:n]\n', id='variable_bound'),
    # The value is a call, and the targets are plain
    pytest.param('t = (1, 2, 3)\na, b = t[:2]\n', id='value_not_a_call'),
    pytest.param('def f():\n    return (1, 2, 3)\nt = f()[:2]\n', id='plain_target'),
])
def __test_any_other_slice_is_reported__(snippet: str):
    """Every slice except the constant prefix unpack of a call result is reported."""
    diags = _gate(HEAD + snippet)
    assert [diag.code for diag in diags] == ['E0001'], [diag.message for diag in diags]
    assert diags[0].message == 'A slice is not allowed in the Pyne Edge profile.'


ENUM_HEAD = HEAD + 'from enum import StrEnum as Enum\n'


@pytest.mark.parametrize('snippet', [
    pytest.param("class Speed(Enum):\n    fast = 'Fast'\n    slow = 'Slow'\n", id='two_members'),
    pytest.param('class Speed(Enum):\n    """How fast"""\n    fast = \'Fast\'\n',
                 id='docstring_and_member'),
    pytest.param('class Speed(Enum):\n    pass\n', id='empty_body'),
    pytest.param("class Speed(Enum):\n    fast = 'Fast'\nx = Speed.fast\ny = x == Speed.fast\n",
                 id='member_read_and_compared'),
])
def __test_a_pine_enum_is_let_through__(snippet: str):
    """Pine's ``enum``: a string enum base over ``member = 'title'`` assignments"""
    assert not _gate(ENUM_HEAD + snippet)
    assert not _gate(HEAD + 'from enum import StrEnum\n' + snippet.replace('(Enum)', '(StrEnum)'))


@pytest.mark.parametrize('snippet, fragment', [
    pytest.param('class Speed(Enum):\n    fast = 1\n', 'An enum body', id='non_string_value'),
    pytest.param("class Speed(Enum):\n    fast: str = 'Fast'\n", 'An enum body',
                 id='annotated_member'),
    pytest.param("class Speed(Enum):\n    fast = slow = 'Fast'\n", 'An enum body',
                 id='chained_assignment'),
    pytest.param('class Speed(Enum):\n    def m(self):\n        return 1\n', 'An enum body',
                 id='method'),
    pytest.param("@udt\nclass Speed(Enum):\n    fast = 'Fast'\n", 'An enum takes no decorator',
                 id='decorator'),
    pytest.param("class Speed(Enum, metaclass=type):\n    fast = 'Fast'\n",
                 'An enum takes no decorator', id='metaclass_keyword'),
])
def __test_an_enum_declares_its_members_only__(snippet: str, fragment: str):
    """An enum body holds only ``member = 'title'`` lines and takes no decorator or keyword."""
    diags = _gate(ENUM_HEAD + snippet)
    assert [diag.code for diag in diags] == ['E0008'], [diag.message for diag in diags]
    assert fragment in diags[0].message


def __test_only_the_string_enum_is_an_enum_base__():
    """Another ``enum`` base is neither importable nor an enum: the class is judged as a class"""
    diags = _gate(HEAD + 'from enum import IntEnum\nclass Speed(IntEnum):\n    fast = 1\n')
    assert diags[0].code == 'E0006' and '`enum.IntEnum`' in diags[0].message
    assert any(diag.code == 'E0008' and 'base classes' in diag.message for diag in diags)
    diags = _gate(ENUM_HEAD + "class Speed(Enum, object):\n    fast = 'Fast'\n")
    assert any(diag.code == 'E0008' and 'base classes' in diag.message for diag in diags)


def __test_a_class_body_declares_plain_methods__():
    """
    A method in a UDT body must be undecorated and take its receiver first.

    A method in the class body is Pine's ``method m(Type this)``: undecorated,
    with the receiver first. Any decorator decides what the attribute holds.
    """
    diags = _gate(HEAD + '@udt\nclass C:\n    x: int\n    def m(self):\n        pass\n')
    assert not diags, [diag.message for diag in diags]
    diags = _gate(HEAD + '@udt\nclass C:\n    x: int\n    @staticmethod\n'
                         '    def m():\n        pass\n')
    assert any(diag.code == 'E0008' and 'takes no decorator' in diag.message for diag in diags), \
        [diag.message for diag in diags]
    diags = _gate(HEAD + '@udt\nclass C:\n    x: int\n    def m():\n        pass\n')
    assert diags[0].code == 'E0008' and 'receiver' in diags[0].message


def __test_a_rejected_import_does_not_cascade_into_its_uses__():
    """A rejected import is one finding; the uses of the imported name are not reported."""
    diags = _gate(HEAD + 'import os\nx = os.getcwd()\n')
    assert len(diags) == 1 and _reasons(diags) == ['edge-import']


def __test_the_builtin_named_lib_names_are_every_collision__():
    """A lib name Python's builtins would answer without its import is in the profile"""
    exports = set(lib_star_exports()['pynecore.lib'])
    assert set(edge_rules()['lib_builtin_names']) == exports & set(dir(builtins))


@pytest.mark.parametrize("snippet,name", [
    pytest.param('x = open[1]\n', 'open', id='module_level_subscript'),
    pytest.param('def main():\n    return open + 1\n', 'open', id='function_arithmetic'),
    pytest.param('def main():\n    open("prices.csv")\n', 'open', id='function_call'),
    pytest.param('def main():\n    return input.int(14)\n', 'input', id='input_namespace_call'),
    pytest.param('def main():\n    return input(1.0)\n', 'input', id='input_called'),
    # Only a pynecore.lib import is lifted out of its function
    pytest.param('def main():\n    return open\ndef helper():\n'
                 '    from lib.Example.v1 import open\n'
                 '    return open\n', 'open', id='import_from_another_library'),
    # ... and only a 'from' import standing directly in the function body
    pytest.param('def main():\n    return open\ndef helper():\n    import pynecore.lib as open\n'
                 '    return open\n', 'open', id='module_imported_as_the_name'),
    pytest.param('def main():\n    return input\ndef helper():\n    import pynecore.lib.input\n'
                 '    return 1\n', 'input', id='submodule_import'),
    pytest.param('def main():\n    return open\ndef helper(c: bool):\n    if c:\n'
                 '        from pynecore.lib import open\n    return 1.0\n', 'open',
                 id='import_nested_in_an_if'),
    pytest.param('def main():\n    return open\ndef helper(open):\n    return open\n', 'open',
                 id='parameter_of_another_function'),
    # An annotation without a value declares the name and binds nothing
    pytest.param('open: float\ndef main():\n    return open\n', 'open',
                 id='annotation_read_in_a_function'),
    pytest.param('open: float\nx = open\n', 'open', id='annotation_read_at_module_level'),
    # The module is initialized top to bottom: a read that runs meanwhile sees
    # only the bindings made ahead of it, its own assignment's not yet
    pytest.param('open: float = open\ndef main():\n    return open + 1.0\n', 'open',
                 id='annotated_initializer_reads_itself'),
    pytest.param('open = open\n', 'open', id='self_assignment'),
    pytest.param('x = open\nopen = 1.0\n', 'open', id='read_before_assignment'),
    pytest.param('x = open\ndef open():\n    return 1.0\n', 'open', id='read_before_def'),
    pytest.param('for open in open:\n    x = 1.0\n', 'open', id='for_iterates_over_its_target'),
    pytest.param('while close > 0:\n    x = open\n    open = 1.0\n', 'open',
                 id='loop_read_before_assignment'),
    pytest.param('def price(a: float = open):\n    return a\nopen = 1.0\n', 'open',
                 id='default_read_before_assignment'),
    pytest.param('@udt\nclass Bar:\n    mid: float = open\nopen = 1.0\n', 'open',
                 id='udt_field_read_before_assignment'),
    pytest.param('def main():\n    from pynecore.lib import open as price\n'
                 '    return price + open\n', 'open', id='import_bound_under_an_alias'),
    # A default runs in the enclosing scope, before the parameter exists
    pytest.param('def main(open: float = open):\n    return open\n', 'open',
                 id='parameter_default'),
    pytest.param('def main():\n    def price(open: float = open):\n        return open\n'
                 '    return price()\n', 'open', id='nested_parameter_default'),
    pytest.param('@udt\nclass Bag:\n    first: float = field(default_factory=lambda: open)\n',
                 'open', id='field_factory_lambda'),
    # A class body reads its own field only once the field is assigned: ahead
    # of it, Python looks the name up in the module and the builtins
    pytest.param('@udt\nclass Bar:\n    open: float = open\n', 'open',
                 id='udt_field_initializer_reads_itself'),
    pytest.param('@udt\nclass Bar:\n    input: int = input.int(14)\n', 'input',
                 id='udt_input_field'),
    pytest.param('@udt\nclass Bar:\n    open: float\n    mid: float = open\n', 'open',
                 id='udt_field_declared_without_value'),
    pytest.param('def main():\n    open = 1.0\n    @udt\n    class Bar:\n'
                 '        open: float = open\n'
                 '    return Bar()\n', 'open', id='nested_udt_skips_the_function_local'),
])
def __test_a_lib_name_left_to_the_builtin_is_reported__(snippet: str, name: str):
    """A lib name read while Python's builtin still answers for it is reported once."""
    diags = _gate(HEAD + snippet)
    assert _reasons(diags) == ['edge-builtin'], [diag.message for diag in diags]
    assert diags[0].code == 'E0002' and diags[0].args[0] == name
    assert diags[0].fix is not None and f'from pynecore.lib import {name}' in diags[0].fix
    assert diags[0].end_col - diags[0].col == len(name)


@pytest.mark.parametrize("snippet", [
    pytest.param('from pynecore.lib import open, input\nx = open[1] + input.int(14)\n',
                 id='imported_from_lib'),
    pytest.param('def main(open: float = 1.0):\n    return open\n', id='parameter'),
    pytest.param('def main():\n    open = 1.0\n    return open\n', id='function_local'),
    pytest.param('def main():\n    open = 1.0\n    def price():\n        return open\n'
                 '    return price()\n', id='enclosing_function_local'),
    pytest.param('def main():\n    from pynecore.lib import open\n    return open\n',
                 id='import_in_the_function'),
    pytest.param('def main():\n    return open\ndef helper():\n'
                 '    from pynecore.lib import open\n    return open\n',
                 id='lib_import_in_another_function'),
    pytest.param('def main():\n    for open in (1.0, 2.0):\n        x = open\n',
                 id='for_target_in_a_function'),
    pytest.param('def main():\n    import pynecore.lib as open\n    return open\n',
                 id='module_imported_as_the_name'),
    pytest.param('open = 1.0\ndef main():\n    return open\n',
                 id='module_assignment_read_in_a_function'),
    pytest.param('open: float = 1.0\ndef main():\n    return open\n',
                 id='module_annotated_assignment'),
    pytest.param('open = 1.0\nx = open\n', id='module_assignment_read_after'),
    pytest.param('open: float\nopen = 1.0\nx = open\n', id='annotation_then_assignment'),
    pytest.param('if close > 0:\n    open = 1.0\n    x = open\n', id='assignment_inside_an_if'),
    pytest.param('for open in (1.0, 2.0):\n    x = open\n', id='module_for_target'),
    pytest.param('def open():\n    return 1.0\nx = open\n', id='module_def'),
    # A function body is taken to run once the module is initialized
    pytest.param('def main():\n    return open\nopen = 1.0\n',
                 id='function_reads_a_later_module_binding'),
    pytest.param('open = 1.0\n@udt\nclass Bar:\n    open: float = open\n',
                 id='udt_field_after_the_module_binding'),
    pytest.param('@udt\nclass Bar:\n    open: float = 0.0\n    mid: float = open\n',
                 id='udt_field_after_its_own_field'),
    pytest.param('def main():\n    open = 1.0\n    @udt\n    class Bar:\n'
                 '        mid: float = open\n'
                 '    return Bar()\n', id='nested_udt_reads_the_function_local'),
])
def __test_a_bound_lib_name_is_let_through__(snippet: str):
    """A builtin-named lib name read after a binding in effect at the read passes."""
    diags = _gate(HEAD + snippet)
    assert not diags, [diag.message for diag in diags]


def __test_a_builtin_named_read_does_not_cascade_from_a_star_import__():
    """Under a rejected star import, builtin-named reads are not reported again."""
    diags = _gate(HEAD + 'from pynecore.lib import *\nx = open[1] + input.int(14)\n')
    assert _reasons(diags) == ['edge-import']


def __test_a_source_only_the_compiler_rejects_keeps_the_builtin_rule__():
    """``def f(a, a)``, a stray ``nonlocal`` or a late ``global`` parse; the scope rule reads them."""
    assert _reasons(_gate(HEAD + 'def f(a, a):\n    return open\n')) == ['edge-builtin']
    assert _reasons(_gate(HEAD + 'def f():\n    nonlocal x\nx = open\n')) \
        == ['edge-syntax', 'edge-builtin']
    assert _reasons(_gate(HEAD + 'def f():\n    open = 1.0\n    global open\n    return open\n')) \
        == ['edge-syntax', 'edge-builtin']


@pytest.mark.parametrize("snippet", [
    pytest.param('def main():\n    x: open = 1.0\n    return x\n', id='local_annotation'),
    pytest.param('def main(a: open = 1.0):\n    return a\n', id='parameter_annotation'),
    pytest.param('def main() -> open:\n    return 1.0\n', id='return_annotation'),
    pytest.param('def main(open: open = 1.0):\n    return open\n', id='annotation_of_the_parameter'),
    pytest.param('@udt\nclass Bar:\n    mid: open = 1.0\n', id='field_annotation'),
])
def __test_an_annotation_is_a_read_where_it_stands__(snippet: str):
    """An annotation reads its names where it stands, evaluated by the interpreter or not."""
    diags = _gate(HEAD + snippet)
    assert _reasons(diags) == ['edge-builtin'], [diag.message for diag in diags]


@pytest.mark.parametrize("snippet,reasons", [
    # A comprehension is a scope of its own: nothing it binds leaks
    pytest.param('def main():\n    y = [open for open in (1.0,)]\n    return open\n',
                 ['edge-syntax', 'edge-builtin'], id='comprehension_target'),
    pytest.param('def main():\n    y = [(open := v) for v in (1.0,)]\n    return open\n',
                 ['edge-syntax', 'edge-builtin'], id='walrus_in_a_comprehension'),
    pytest.param('x = [open for _ in (1,)]\n', ['edge-syntax'], id='read_inside_a_rejected_construct'),
    pytest.param('def main():\n    if (open := 1.0) > 0:\n        pass\n    return open\n',
                 ['edge-syntax'], id='walrus_binds_its_function'),
    pytest.param('def main():\n    def g(a=(open := 1.0)):\n        return a\n    return open\n',
                 ['edge-syntax'], id='walrus_in_a_default_binds_the_enclosing_function'),
    pytest.param('def main():\n    global open\n    return open\n',
                 ['edge-syntax', 'edge-builtin'], id='global_declaration'),
    pytest.param('def main():\n    global open\n    def g():\n        return open\n    return g()\n',
                 ['edge-syntax', 'edge-builtin'], id='global_in_the_enclosing_function'),
    pytest.param('def main():\n    open = 1.0\n    def g():\n        nonlocal open\n'
                 '        return open\n    return g()\n', ['edge-syntax'], id='nonlocal_binding'),
    pytest.param('def main():\n    def g():\n        nonlocal open\n        return open\n'
                 '    return g()\n', ['edge-syntax', 'edge-builtin'], id='nonlocal_without_a_binding'),
    pytest.param('def main():\n    try:\n        open = 1.0\n    except ValueError:\n        pass\n'
                 '    return open\n', ['edge-syntax'], id='store_inside_try'),
    pytest.param('def main():\n    try:\n        pass\n    except ValueError as open:\n        pass\n'
                 '    return open\n', ['edge-syntax'], id='except_name'),
    pytest.param('def main():\n    x = open\n    del open\n    return x\n', ['edge-syntax'],
                 id='del_target'),
    pytest.param('def main(x: float):\n    match x:\n        case open:\n            pass\n'
                 '    return open\n', ['edge-syntax'], id='match_capture'),
    pytest.param('def main():\n    with lib as open:\n        pass\n    return open\n',
                 ['edge-syntax'], id='with_target'),
    pytest.param('def main():\n    async def open():\n        pass\n    return open\n',
                 ['edge-syntax'], id='async_def_name'),
    pytest.param('def main():\n    return open\nx = [open := 1.0]\n',
                 ['edge-syntax'], id='module_walrus_binds_the_module'),
    pytest.param('def main[open]():\n    return open\n', ['edge-syntax'], id='type_parameter',
                 marks=pytest.mark.skipif(sys.version_info < (3, 12),
                                          reason='type parameters parse from Python 3.12')),
])
def __test_the_scope_rule_reads_constructs_outside_the_profile__(snippet: str, reasons: list[str]):
    """Constructs outside the profile are reported, and their bindings still scope a read."""
    diags = _gate(HEAD + snippet)
    assert _reasons(diags) == reasons, [diag.message for diag in diags]


def __test_an_assert_with_a_rejected_message_still_reads_its_condition__():
    """A message that is no string literal is one finding; the condition is checked on."""
    diags = _gate(HEAD + 'def main():\n    assert open > 0, close\n')
    assert _reasons(diags) == ['edge-assert', 'edge-builtin'], [diag.message for diag in diags]


@pytest.mark.parametrize("snippet", [
    pytest.param('x = ' + '1.0 + ' * 1500 + 'open\n', id='deep_expression'),
    pytest.param('@script.indicator("x")\ndef main():\n    if close > 0:\n        return {"a": open}\n'
                 + '    elif close > 0:\n        return {"a": open}\n' * 1500, id='long_elif_chain'),
])
def __test_a_module_nested_as_deep_as_the_parser_allows_is_gated__(snippet: str):
    """The walk keeps its own stack: a deep expression or a long ``elif`` chain is answered."""
    diags = _gate(HEAD + snippet)
    assert diags and set(_reasons(diags)) == {'edge-builtin'}


def __test_a_comprehension_target_binds_nothing_outside__():
    """A comprehension's target is no binding of the module: the attribute store is reported."""
    source = 'def main():\n    return 1\nx = [main for main in (1,)]\nmain.cache = 1\n'
    assert _reasons(_gate(HEAD + source)) == ['edge-syntax', 'edge-attr-store']


@pytest.mark.parametrize("name", [
    pytest.param('__é__', id='letter'),
    pytest.param('__a·b__', id='middle_dot'),
    pytest.param('__x\u0301\u0302__', id='combining_marks'),
    # The names the compiler spells are ASCII: its patterns read ASCII classes
    pytest.param('__hist_é__', id='history_alias_pattern'),
    pytest.param('__loop_\u0663__', id='loop_counter_pattern'),
])
def __test_a_non_ascii_double_underscore_name_is_reserved__(name: str):
    """Every identifier character counts, the same on every interpreter."""
    assert _reasons(_gate(HEAD + f'{name} = 1.0\n')) == ['edge-name']


def __test_a_computed_callee_and_a_reserved_name_are_rejected__():
    """A computed callee and a reserved dunder are rejected; compiler-emitted dunders pass."""
    reasons = _reasons(_gate(HEAD + 'x = __builtins__["eval"]("40+2")\n'))
    assert 'edge-call' in reasons and 'edge-name' in reasons
    assert _reasons(_gate(HEAD + 'y = __builtins__.eval("40+2")\n')) == ['edge-name']
    assert _reasons(_gate(HEAD + 'z = close.__class__\n')) == ['edge-name']
    # What the compiler spells is let through
    assert not _gate(HEAD + 'if __name__ == "__main__":\n    pass\n__block_result_3__ = 1\n'
                            '__all__ = ["f"]\ndef f(__input_0__):\n    return __input_0__\n')


def __test_a_shim_signature_still_runs__():
    """A Protocol shim's decorators and defaults still run, so they are gated like code."""
    shim = ('from typing import Protocol, Any\nclass _ProtocolF(Protocol):\n'
            '    @print("executed")\n    def __call__(self, x: int) -> Any: ...\n')
    assert _gate(HEAD + shim)
    shim = ('from typing import Protocol, Any\nclass _ProtocolF(Protocol):\n'
            '    def __call__(self, x: int = __import__("os")) -> Any: ...\n')
    assert 'edge-call' in _reasons(_gate(HEAD + shim))


def __test_a_rebound_protocol_is_no_shim__():
    """A class is a Protocol shim only while ``Protocol`` is typing's at the class."""
    shim = ('from typing import Protocol, Any\nProtocol = 1\n'
            'class _ProtocolF(Protocol):\n    def __call__(self, x: int) -> Any: ...\n')
    assert _gate(HEAD + shim)
    shim = ('from typing import Protocol as P, Any\nP = 1\n'
            'class _ProtocolF(P):\n    def __call__(self, x: int) -> Any: ...\n')
    assert _gate(HEAD + shim)
    # A later import counterfeits the base as well as a value does
    shim = ('from typing import Protocol, Any\nimport pynecore.lib as Protocol\n'
            'class _ProtocolF(Protocol):\n    def __call__(self, x: int) -> Any: ...\n')
    assert _gate(HEAD + shim)
    # An earlier import is overridden by the typing one
    shim = ('import pynecore.lib as Protocol\nfrom typing import Protocol, Any\n'
            'class _ProtocolF(Protocol):\n    def __call__(self, x: int) -> Any: ...\n')
    assert not _gate(HEAD + shim)


def __test_a_script_decorator_is_always_called__():
    """A script decorator used without a call is reported."""
    assert _reasons(_gate(HEAD + '@script.indicator\ndef main():\n    pass\n')) == ['edge-decorator']
    assert _reasons(_gate(HEAD + '@lib.script.strategy\ndef main():\n    pass\n')) \
        == ['edge-decorator']


def __test_a_store_on_a_shadowing_value_is_a_field_write__():
    """An attribute store on a value that shadows a lib namespace is a UDT field write."""
    box = '@udt\nclass Box:\n    x: int\n'
    assert not _gate(HEAD + box + 'def f(math: Box):\n    math.x = 1\n')
    assert not _gate(HEAD + box + 'def g():\n    math = Box(1)\n    math.x = 1\n')
    assert not _gate(HEAD + box + 'math = Box(1)\nmath.x = 1\n')
    assert _reasons(_gate(HEAD + box + 'math.x = 1\nmath = Box(1)\n')) == ['edge-attr-store']
    assert _reasons(_gate(HEAD + 'math.x = 1\n')) == ['edge-attr-store']


def __test_the_call_shape_is_pine_too__():
    """Keyword unpacking, a loop's else and a chained comparison are not Pine"""
    assert _reasons(_gate(HEAD + 'def f(x):\n    return x\ny = f(**close)\n')) == ['edge-syntax']
    assert _reasons(_gate(HEAD + 'for i in range(3):\n    pass\nelse:\n    pass\n')) \
        == ['edge-syntax']
    assert _reasons(_gate(HEAD + 'while close > 1:\n    break\nelse:\n    pass\n')) \
        == ['edge-syntax']
    assert _reasons(_gate(HEAD + 'x = 1 < 2 < 3\n')) == ['edge-syntax']
    assert not _gate(HEAD + 'x = 1 < 2 and 2 < 3\n')


def __test_one_node_is_one_finding__():
    """A reserved-name callee is reported as the call, not twice"""
    assert _reasons(_gate(HEAD + 'x = __import__("os")\n')) == ['edge-call']


def __test_every_identifier_position_is_checked__():
    """Keywords, class names and import aliases are identifiers too"""
    assert _reasons(_gate(HEAD + 'def f(x):\n    return x\ny = f(__x__=1)\n')) == ['edge-name']
    assert _reasons(_gate(HEAD + '@udt\nclass __A__:\n    x: int\n')) == ['edge-name']
    assert _reasons(_gate(HEAD + 'from pynecore.lib import high as __h__\n')) == ['edge-name']
    assert _reasons(_gate(HEAD + 'import pynecore.lib as __l__\n')) == ['edge-name']


def __test_a_star_import_is_rejected__():
    """A star import is rejected."""
    assert _reasons(_gate(HEAD + 'from pynecore.lib import *\n')) == ['edge-import']


def __test_a_function_scope_store_is_order_aware__():
    """A name the function binds LATER is not yet a value at the store"""
    assert _reasons(_gate(HEAD + 'def f():\n    math.x = 1\n    math = 1\n')) \
        == ['edge-attr-store']
    assert not _gate(HEAD + 'def g():\n    math = 1\n    math.x = 1\n')


def __test_every_compiler_dunder_is_let_through__():
    """Every dunder name the compiler emits passes; a malformed lookalike is rejected.

    The names the compiler emits for blocks, switches, loops, ``var`` block
    initializers and call-history aliases are Pine's.
    """
    assert not _gate(HEAD + '__switch_1__ = 1\n__loop_2__ = 1\n__block_keep_3__ = 1\n'
                            '__switch__ = 1\n__block_result__ = 1\n__loop_2___ = 1\n'
                            '__var_init_4__ = 1\n__hist_atr__ = 1\n__hist_hl2_x__ = 1\n'
                            '__hist_atr___ = 1\n')
    assert _reasons(_gate(HEAD + '__switch_x__ = 1\n')) == ['edge-name']
    assert _reasons(_gate(HEAD + '__var_init_x__ = 1\n')) == ['edge-name']
    assert _reasons(_gate(HEAD + '__hist__ = 1\n')) == ['edge-name']


# --- 3. the type half: one cause, one report -------------------------------


def __test_a_cascade_is_reported_once_at_its_root__():
    """An unknown type that flows through a chain is reported once, at its root cause."""
    diags = _type_diags(HEAD + '''
def helper(x):
    return x.foo


def main(length: int):
    a = helper(3)
    b = a + 1
    c = math.max(b, length)
    d = c * 2
    return d
''')
    assert [diag.line for diag in diags] == [10, 14], render_diags(diags, 'probe.py')
    assert _reasons(diags) == ['unknown-field', 'unknown-return']
    assert diags[1].fix == "annotate the return of 'helper'"
    assert diags[0].code == 'E0019' and diags[0].args[0] == 'foo'
    assert diags[1].code == 'E0014' and diags[1].args == ('helper',)


def __test_each_root_kind_names_its_remedy__():
    """An unknown call and an unknown lib name each carry their own code and fix."""
    diags = _type_diags(HEAD + '''
def main(length: int):
    a = getattr(close, "x")
    b = lib.nosuch
    c = close + 1
    return a + b + c
''')
    assert _reasons(diags) == ['unknown-call', 'unknown-lib-name']
    assert diags[0].code == 'E0043' and diags[0].args == ('getattr',)
    assert 'import it' in diags[0].fix
    assert diags[1].code == 'E0018' and diags[1].args == ('nosuch',)


def __test_an_unannotated_parameter_with_typed_arguments_is_not_reported__():
    """A helper with an unannotated parameter, called with typed arguments, reports nothing."""
    diags = _type_diags(HEAD + '''
def helper(x):
    return x + 1


def main(length: int):
    return helper(length) + helper(1.5)
''')
    assert not diags, render_diags(diags, 'probe.py')


def __test_a_typed_module_has_nothing_to_report__():
    """A fully typed module produces no type diagnostic."""
    diags = _type_diags(HEAD + '''
def main(length: int):
    s = ta.sma(close, length)
    a = array.new_float(2, s)
    first = array.get(a, 0)
    return first + s
''')
    assert not diags, render_diags(diags, 'probe.py')


def __test_plumbing_and_statement_values_are_not_reported__():
    """Compiler plumbing and discarded statement values are not reported as unknown."""
    tree, table = _infer(HEAD + '''
def main(length: int):
    getattr(close, "x")
    a = __pyne_bind__(close)
    b = a + 1
    return length
''')
    assert not unknown_diags(tree, table)


def __test_an_unresolved_callee_is_reported_where_its_value_is_discarded__():
    """An unresolved callee is reported even where its value is discarded."""
    diags = _type_diags(HEAD + 'def main():\n    lib.nosuch()\n    nothing()\n')
    assert _reasons(diags) == ['unknown-lib', 'unknown-call']


def __test_a_namespace_is_not_callable__():
    """Calling a lib namespace is reported as an unknown lib call."""
    diags = _type_diags(HEAD + 'def main():\n    math()\n    lib.math()\n')
    assert _reasons(diags) == ['unknown-lib', 'unknown-lib']
    assert all('namespace' in diag.message for diag in diags)


def __test_only_a_dataclass_field_factory_is_plumbing__():
    """A default_factory keyword on an ordinary call is a call like any other"""
    factory = ('def factory(x):\n    return x\n'
               '@udt\nclass Bag:\n    x: int = factory(default_factory=1)\n')
    assert _type_diags(HEAD + factory)
    real = ('from dataclasses import field as fld\n'
            '@udt\nclass Bag:\n    items: list = fld(default_factory=lambda: array.new_float(0))\n')
    assert not _type_diags(HEAD + real)


def __test_the_field_binding_is_the_one_in_effect_at_the_class__():
    """A later rebinding of the field name counterfeits it; an earlier one is overridden"""
    bag = '@udt\nclass Bag:\n    items: list = fld(default_factory=lambda: array.new_float(0))\n'
    counterfeit = 'from dataclasses import field as fld\ndef fld(**kw):\n    return 0\n' + bag
    assert _type_diags(HEAD + counterfeit)
    assert 'edge-lambda' in _reasons(_gate(HEAD + counterfeit))
    overridden = 'def fld(**kw):\n    return 0\nfrom dataclasses import field as fld\n' + bag
    assert not _type_diags(HEAD + overridden)
    assert 'edge-lambda' not in _reasons(_gate(HEAD + overridden))
    module = ('import dataclasses\n@udt\nclass Bag:\n'
              '    items: list = dataclasses.field(default_factory=lambda: array.new_float(0))\n')
    assert not _type_diags(HEAD + module)


def __test_only_the_zero_argument_lambda_factory_is_plumbing__():
    """``default_factory=dict`` or a lambda with parameters is an ordinary call"""
    named = ('from dataclasses import field\n@udt\nclass Bag:\n'
             '    items: list = field(default_factory=dict)\n')
    assert _type_diags(HEAD + named)
    with_arg = ('from dataclasses import field\n@udt\nclass Bag:\n'
                '    items: list = field(default_factory=lambda n: array.new_float(n))\n')
    assert _type_diags(HEAD + with_arg)
    assert 'edge-lambda' in _reasons(_gate(HEAD + with_arg))


def __test_a_field_factory_belongs_to_a_class_body__():
    """A ``field(default_factory=lambda: ...)`` is plumbing only inside a class body."""
    stray = 'def main():\n    x = field(default_factory=lambda: 1)\n    return x\n'
    assert _reasons(_gate(HEAD + stray)) == ['edge-lambda']
    assert 'unknown-call' in _reasons(_type_diags(HEAD + stray))
    housed = '@udt\nclass Bag:\n    items: list = field(default_factory=lambda: array.new_float(0))\n'
    assert not _gate(HEAD + housed)
    assert not _type_diags(HEAD + housed)


def __test_every_unknown_operand_is_a_root__():
    """``foo + bar`` has two causes and reports both"""
    diags = _type_diags(HEAD + 'def main():\n    return foo + bar\n')
    assert _reasons(diags) == ['unknown-name', 'unknown-name']
    assert [diag.col for diag in diags] == [11, 17]


# --- 4. the error ------------------------------------------------------------


def __test_the_error_carries_the_caret_the_origin_and_the_fix__():
    """A diagnostic error carries the caret position, the origin line and the fix as notes."""
    diag = Diag(message=TYPE_UNKNOWN_NAME.render('a'), line=3, col=4,
                origin=Unknown('unannotated-param', 1, 8, 'x'),
                fix="annotate 'x'", code=TYPE_UNKNOWN_NAME.code, args=('a',))
    error = diag_error(diag, 'probe.py', '    a = x')
    assert isinstance(error, TypeUnknownNameError)
    assert error.filename == 'probe.py' and error.lineno == 3 and error.offset == 5
    assert error.text == '    a = x'
    notes = '\n'.join(error.__notes__)
    assert 'type was lost at line 1' in notes and "annotate 'x'" in notes


def __test_the_dump_prints_one_line_per_diagnostic__():
    """The diagnostic dump prints one ``path:line:col`` line per diagnostic with its fix."""
    diags = _type_diags(HEAD + '''
def main(length: int):
    a = getattr(close, "x")
    return a
''')
    dumped = render_diags(diags, '/p/probe.py')
    assert dumped.startswith('/p/probe.py:10:8: ')
    assert '[unknown-call@10:8 getattr]' in dumped and 'fix: ' in dumped


# --- 5. through the import hook ---------------------------------------------


def _write(tmp_path: Path, name: str, source: str) -> Path:
    path = tmp_path / f'{name}.py'
    path.write_text(source, encoding='utf-8')
    return path


EDGE_MODULE = '''"""
@pyne edge
"""
from pynecore.lib import script, close


@script.indicator("x")
def main():
    a = getattr(close, "x")
    return a
'''


def _compile(path: Path) -> None:
    loader = PyneLoader(path.stem, str(path))
    loader.source_to_code(path.read_bytes(), str(path))


def __test_the_first_diagnostic_of_an_edge_module_is_an_error__(tmp_path):
    """The first diagnostic of an edge module raises with a real caret."""
    path = _write(tmp_path, 'edge_strict', EDGE_MODULE)
    with pytest.raises(EdgeCallError) as caught:
        _compile(path)
    assert caught.value.lineno == 9 and caught.value.filename == str(path)
    assert '`getattr`' in str(caught.value)
    assert caught.value.text is not None and 'getattr' in caught.value.text


def __test_the_analysis_keeps_the_merged_list__(tmp_path):
    """The analysis of an edge module keeps its merged diagnostic list."""
    path = _write(tmp_path, 'edge_lenient', EDGE_MODULE)
    analysed = analyse_module(str(path))
    assert analysed is not None
    # The structural half names the construct; the typed half of the same
    # node is not repeated behind it
    assert _reasons(analysed[1].diags) == ['edge-call']


def __test_a_builtin_named_read_is_one_finding_through_the_hook__(tmp_path):
    """Through the import hook a builtin-named read is one finding, not a typed repeat."""
    path = _write(tmp_path, 'edge_builtin', EDGE_MODULE.replace(
        '    a = getattr(close, "x")', '    a = input.int(14) + input + open'))
    analysed = analyse_module(str(path))
    assert analysed is not None
    # The typed half says the builtin has no type -- what the structural one said
    assert _reasons(analysed[1].diags) == ['edge-builtin'] * 3


@pytest.mark.parametrize("declaration,text", [
    # ``open: float`` types the name, yet the read is still Python's builtin
    pytest.param('open: float', 'a = open + 1.0', id='annotation_only'),
    # The initializer reads the builtin before its assignment binds the name
    pytest.param('open: float = open', 'open: float = open', id='initializer_reads_itself'),
    pytest.param('x = open\nopen = 1.0', 'x = open', id='read_before_assignment'),
])
def __test_a_builtin_read_ahead_of_the_module_binding_is_rejected__(
        tmp_path, declaration: str, text: str):
    """A builtin read that runs before the module binds the name is rejected."""
    path = _write(tmp_path, 'edge_annotated_builtin', EDGE_MODULE.replace(
        'close\n\n\n@script', f'close\n\n{declaration}\n\n\n@script').replace(
        '    a = getattr(close, "x")', '    a = open + 1.0'))
    with pytest.raises(EdgePythonBuiltinError) as caught:
        _compile(path)
    assert "`open` is Python's built-in" in str(caught.value)
    assert caught.value.text is not None and caught.value.text.strip() == text


def __test_a_hand_written_script_is_never_gated__(tmp_path):
    """A hand-written ``@pyne`` script gets the type half only, never the structural gate."""
    path = _write(tmp_path, 'hand_written', EDGE_MODULE.replace('@pyne edge', '@pyne')
                  .replace('    a = getattr', '    try:\n        pass\n    except TypeError:\n'
                                              '        pass\n    a = getattr'))
    _compile(path)
    analysed = analyse_module(str(path))
    assert analysed is not None
    # The type half is still measured -- the structural half is not applied
    assert _reasons(analysed[1].diags) == ['unknown-call']


def __test_the_structural_half_comes_first__(tmp_path):
    """A structural finding is raised before a type finding."""
    path = _write(tmp_path, 'edge_syntax', EDGE_MODULE.replace(
        '    a = getattr(close, "x")', '    b = [1, 2]\n    a = getattr(close, "x")'))
    with pytest.raises(EdgeSyntaxError) as caught:
        _compile(path)
    assert 'list literal' in str(caught.value) and caught.value.lineno == 9


def __test_a_named_unicode_escape_is_rejected_at_the_escape__(tmp_path):
    """A named Unicode escape is rejected with the caret on the escape."""
    path = _write(tmp_path, 'edge_named_escape', EDGE_MODULE.replace(
        '    a = getattr(close, "x")', '    a = "deg: \\N{DEGREE SIGN}"'))
    with pytest.raises(EdgeSyntaxError) as caught:
        _compile(path)
    assert caught.value.lineno == 9 and caught.value.offset == 15
    assert '`\\N{DEGREE SIGN}`' in str(caught.value)


@pytest.mark.parametrize("marker", ['@pyne', '@pyne lib'])
def __test_a_named_unicode_escape_outside_an_edge_module_is_accepted__(
        tmp_path, marker: str):
    """A named Unicode escape compiles in a non-edge module."""
    source = EDGE_MODULE.replace('@pyne edge', marker).replace(
        '    a = getattr(close, "x")', '    a = "deg: \\N{DEGREE SIGN}"')
    _compile(_write(tmp_path, 'named_escape_' + marker.replace('@pyne', 'pyne').replace(' ', '_'),
                    source))


def __test_the_dump_goes_to_stderr_in_any_mode__(tmp_path, monkeypatch, capsys):
    """The diagnostic dump goes to stderr for a non-edge module, which still compiles."""
    monkeypatch.setenv(DIAG_ENV, '1')
    path = _write(tmp_path, 'dumped', EDGE_MODULE.replace('@pyne edge', '@pyne'))
    _compile(path)
    err = capsys.readouterr().err
    assert f'{path}:9:8: ' in err and '[unknown-call@9:8 getattr]' in err


def __test_the_merge_keeps_an_unrelated_typed_finding__(tmp_path):
    """A structural finding hides only the typed repeat of ITS construct"""
    path = _write(tmp_path, 'edge_merge', EDGE_MODULE.replace(
        '    a = getattr(close, "x")', '    a = nosuchname | 1'))
    analysed = analyse_module(str(path))
    assert analysed is not None
    assert _reasons(analysed[1].diags) == ['edge-syntax', 'unknown-name']


def __test_the_merged_list_is_in_source_order__(tmp_path):
    """The merged structural and type diagnostics are sorted in source order."""
    path = _write(tmp_path, 'edge_order', EDGE_MODULE.replace(
        '    a = getattr(close, "x")', '    a = nosuch\n    b = [1]\n    c = getattr(close, "x")'))
    analysed = analyse_module(str(path))
    assert analysed is not None
    positions = [(diag.line, diag.col) for diag in analysed[1].diags]
    assert positions == sorted(positions) and len(positions) == 3


def __test_a_rejected_expression_covers_its_parts__(tmp_path):
    """The typed half says nothing about what is written inside a rejected construct"""
    path = _write(tmp_path, 'edge_span', EDGE_MODULE.replace(
        '    a = getattr(close, "x")', '    a = f"bar {close} and {close}"\n    b = nosuch | 1'))
    analysed = analyse_module(str(path))
    assert analysed is not None
    assert _reasons(analysed[1].diags) == ['edge-syntax', 'edge-syntax', 'unknown-name']
