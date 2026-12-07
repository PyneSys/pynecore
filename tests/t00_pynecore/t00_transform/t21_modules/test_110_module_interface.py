"""
What a module publishes, and how the next process finds it again.

Three things are under test here, and they are one mechanism: the INTERFACE a
module exports, the digest that says whether it changed, and the registry plus
the constant baked into the module's ``.pyc`` that let a dependent read it
without executing anything.

The interface is what makes the dependency check worth having. It is derived
from the signatures alone, so editing a body leaves every dependent's cached
bytecode valid, while changing a return annotation invalidates exactly the
dependents that could care.
"""
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from pynecore.core.import_hook import PyneLoader
from ...pine_analysis import analyse_module
from pynecore.transformers import module_interface
from pynecore.transformers.module_interface import build_interface, interface_digest, registered
from pynecore.transformers.pine_type_rules import FLOAT, INT, UNKNOWN
from pynecore.transformers.pine_type_table import ModuleInterface


@contextmanager
def _bytecode_writing_enabled():
    """Temporarily allow ``.pyc`` writing (the test suite disables it globally)."""
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = False
    try:
        yield
    finally:
        sys.dont_write_bytecode = saved


@pytest.fixture(autouse=True)
def _clean_registry():
    """Keep the process-wide registry from leaking between tests."""
    module_interface._registry.clear()
    module_interface._analysing.clear()
    yield
    module_interface._registry.clear()
    module_interface._analysing.clear()


def _module(tmp_path: Path, name: str, source: str) -> Path:
    """Write a Pyne module and hand back its path."""
    path = tmp_path / f'{name}.py'
    path.write_text(source, encoding='utf-8')
    return path


def _interface(tmp_path: Path, name: str, source: str) -> ModuleInterface:
    """Analyse a source and build the interface it publishes."""
    path = _module(tmp_path, name, source)
    analysed = analyse_module(str(path))
    assert analysed is not None, 'the module was not recognized as Pyne code'
    tree, table, fingerprint = analysed
    return build_interface(tree, table, str(path.resolve()), fingerprint)


def _loader(path: Path) -> PyneLoader:
    """The loader an import of one module would use."""
    return PyneLoader(path.stem, str(path))


# --- the interface --------------------------------------------------------


PLAIN = '''"""
@pyne
"""
__all__ = ['typed', 'plain']

WIDTH = 3


class Holder:
    value: int = 1


def typed(length: int, source: float) -> float:
    return source / length


def plain(x):
    return x
'''


def __test_module_level_defs_are_the_exports__(tmp_path):
    """A module-level def is an export; a class and a variable are not"""
    interface = _interface(tmp_path, 'plain_mod', PLAIN)

    assert set(interface.exports) == {'typed', 'plain'}
    assert interface.all == ('typed', 'plain')


def __test_an_annotated_def_publishes_its_shape__(tmp_path):
    """Parameter types, arity and return type come out of the annotations"""
    sig = _interface(tmp_path, 'shape_mod', PLAIN).exports['typed']

    assert sig.kind == 'function'
    assert sig.params == (INT, FLOAT)
    assert sig.required == 2
    assert sig.open_ended is False
    assert sig.ret == FLOAT
    assert sig.annotated is True


def __test_an_unannotated_def_says_so__(tmp_path):
    """A parameter with no readable annotation makes the export unannotated"""
    sig = _interface(tmp_path, 'unannotated_mod', PLAIN).exports['plain']

    assert sig.annotated is False
    assert sig.params == (UNKNOWN,)


def __test_the_last_definition_wins_the_name__(tmp_path):
    """Two defs of one name publish the second, the way Python binds it"""
    interface = _interface(tmp_path, 'rebound_mod', '''"""
@pyne
"""


def pick(x: int) -> int:
    return x


def pick(x: int, y: int) -> float:
    return x + y + 0.5
''')

    sig = interface.exports['pick']
    assert sig.params == (INT, INT)
    assert sig.ret == FLOAT


@pytest.mark.parametrize('name,rebinding', [
    pytest.param('assignment', 'pick = other', id='assignment'),
    pytest.param('import', 'from math import pick', id='import'),
    pytest.param('class', 'class pick:\n    pass', id='class'),
])
def __test_a_replaced_definition_is_not_published__(tmp_path, name: str, rebinding: str):
    """An importer receives what the NAME is bound to, never the def that lost it"""
    # Publishing the definition would have every dependent type -- and pin --
    # against a function the import never hands them.
    interface = _interface(tmp_path, f'replaced_{name}', f'''"""
@pyne
"""


def other(x: int) -> float:
    return x + 0.5


def pick(x: int) -> int:
    return x


{rebinding}
''')

    assert 'pick' not in interface.exports
    assert 'other' in interface.exports


def __test_a_conditional_rebinding_unpublishes_too__(tmp_path):
    """A binding in a branch is a binding: whether it ran is not a static question"""
    interface = _interface(tmp_path, 'replaced_branch_mod', '''"""
@pyne
"""


def pick(x: int) -> int:
    return x


if True:
    pick = None
''')

    assert interface.exports == {}


def __test_a_definition_that_wins_the_name_back_is_published__(tmp_path):
    """The last binding decides, so a def BELOW the assignment is the export"""
    # Order matters and an order-blind "this name is bound elsewhere too"
    # loses a perfectly good signature here.
    interface = _interface(tmp_path, 'reclaimed_mod', '''"""
@pyne
"""


def other(x: int) -> float:
    return x + 0.5


pick = other


def pick(x: int) -> int:
    return x
''')

    assert interface.exports['pick'].ret == INT
    assert interface.exports['pick'].params == (INT,)


def __test_exclusive_branch_definitions_are_not_published__(tmp_path):
    """Neither def binds the name for certain, so neither may be published"""
    # Both are "not rebound" -- a def is not a rebinding -- and the lexically
    # last one is no more the runtime binding than the first.
    interface = _interface(tmp_path, 'branch_defs_mod', '''"""
@pyne
"""
FLAG = True

if FLAG:

    def pick(x: int) -> int:
        return x

else:

    def pick(x: int) -> float:
        return x + 0.5
''')

    assert 'pick' not in interface.exports


def __test_an_unconditional_definition_closes_a_branched_one__(tmp_path):
    """A def no branch guards binds the name whatever the branch did"""
    interface = _interface(tmp_path, 'closed_branch_mod', '''"""
@pyne
"""
FLAG = True

if FLAG:

    def pick(x: int) -> int:
        return x


def pick(x: int) -> float:
    return x + 0.5
''')

    assert interface.exports['pick'].ret == FLOAT


def __test_a_branched_overload_group_is_not_published__(tmp_path):
    """A group publishes every implementation, so one in a branch conditions the set"""
    interface = _interface(tmp_path, 'branch_group_mod', '''"""
@pyne
"""
from pynecore.core.overload import overload

FLAG = True

if FLAG:

    @overload
    def pick(x: int) -> int:
        return x


@overload
def pick(x: float) -> float:
    return x
''')

    assert 'pick' not in interface.exports


GROUP = '''"""
@pyne
"""
from pynecore.core.overload import overload


@overload
def pick(x: int) -> int:
    return x


@overload
def pick(x: float) -> float:
    return x
'''


def __test_an_overload_group_publishes_its_implementations__(tmp_path):
    """A group is one export carrying every implementation's own shape"""
    sig = _interface(tmp_path, 'group_mod', GROUP).exports['pick']

    assert sig.kind == 'group'
    assert [impl.params for impl in sig.impls] == [(INT,), (FLOAT,)]
    assert [impl.ret for impl in sig.impls] == [INT, FLOAT]
    # The implementations disagree, so the group itself has no single type
    assert sig.ret == UNKNOWN
    assert sig.annotated is True


EXPORTED = '''"""
@pyne edge
"""
from pynecore.core.pine_export import Exported, export
from pynecore.lib import script
from typing import Protocol, Any


__all__ = ['scaled']


class _ProtocolScaled(Protocol):
    def __call__(self, length: int) -> Any: ...


scaled: _ProtocolScaled = Exported()


@script.library('probe')
def main():
    def helper(length: int) -> int:
        return length * 2

    @export
    def scaled(length: int):
        return helper(length) + 1
'''


def __test_an_exported_proxy_takes_the_nested_signature__(tmp_path):
    """``X = Exported()`` publishes the ``@export def X`` nested in ``main``"""
    interface = _interface(tmp_path, 'exported_mod', EXPORTED)

    assert set(interface.exports) == {'main', 'scaled'}
    sig = interface.exports['scaled']
    assert sig.kind == 'function'
    assert sig.params == (INT,)
    # The nested def spells no return annotation, so the type is the inferred one
    assert sig.ret == INT
    # ``helper`` is nested but carries no ``@export``, so it publishes nothing
    assert 'helper' not in interface.exports


EXPORTED_GROUP = '''"""
@pyne edge
"""
from pynecore.core.overload import overload
from pynecore.core.pine_export import Exported, export
from pynecore.lib import script
from typing import Protocol, Any


__all__ = ['at']


class _ProtocolAt(Protocol):
    def __call__(self, length: int) -> Any: ...


at: _ProtocolAt = Exported()


@script.library('probe')
def main():
    @export
    @overload
    def at(length: int, flag: bool = True):
        return length + (1 if flag else 0)

    @export
    @overload
    def at(length: int, name: str = ''):
        return length + len(name)
'''


def __test_an_exported_proxy_can_be_a_group__(tmp_path):
    """A compiled library stacks ``@export`` on ``@overload``; that is one group"""
    sig = _interface(tmp_path, 'exported_group_mod', EXPORTED_GROUP).exports['at']

    assert sig.kind == 'group'
    assert len(sig.impls) == 2
    assert [impl.params for impl in sig.impls] == [(INT, 'b'), (INT, 's')]
    # Both implementations return an int, so the group does too
    assert [impl.ret for impl in sig.impls] == [INT, INT]
    assert sig.ret == INT


# --- the digest -----------------------------------------------------------


DIGEST_BASE = '''"""
@pyne
"""
__all__ = ['area']


def area(width: int, height: int) -> int:
    return width * height
'''


def __test_a_body_change_keeps_the_digest__(tmp_path):
    """The digest is over the signatures; a body is not part of the contract"""
    first = _interface(tmp_path, 'digest_a', DIGEST_BASE)
    second = _interface(tmp_path, 'digest_b', DIGEST_BASE.replace(
        'return width * height', 'total: int = width * height\n    return total'))

    assert first.digest == second.digest


@pytest.mark.parametrize('name,changed', [
    pytest.param('return_type', DIGEST_BASE.replace('-> int:', '-> float:'), id='return_type'),
    pytest.param('param_annotation', DIGEST_BASE.replace('height: int', 'height: float'),
                 id='param_annotation'),
    pytest.param('added_export',
                 DIGEST_BASE + '\n\ndef perimeter(side: int) -> int:\n    return 4 * side\n',
                 id='added_export'),
    pytest.param('changed_all',
                 DIGEST_BASE.replace("__all__ = ['area']", "__all__ = ['area', 'other']"),
                 id='changed_all'),
])
def __test_an_interface_change_moves_the_digest__(tmp_path, name: str, changed: str):
    """Everything a dependent could resolve a call against is in the digest"""
    base = _interface(tmp_path, f'base_{name}', DIGEST_BASE)
    other = _interface(tmp_path, f'other_{name}', changed)

    assert base.digest != other.digest


def __test_the_digest_is_a_short_hex_string__(tmp_path):
    """The digest rides in a code constant and a file name, so it stays short"""
    interface = _interface(tmp_path, 'short_mod', DIGEST_BASE)

    assert len(interface.digest) == 16
    assert interface_digest(interface) == interface.digest
    int(interface.digest, 16)  # raises if it is not hex


PYC_SOURCE = '''"""
@pyne edge
"""
__all__ = ['halve']

LENGTH: int = 14
STEP = LENGTH / 2


def halve(length: int) -> int:
    return length / 2
'''


def _write_compiled(tmp_path: Path, name: str, source: str) -> Path:
    """Write a module and import-compile it into its ``.pyc``."""
    path = _module(tmp_path, name, source)
    with _bytecode_writing_enabled():
        _loader(path).get_code(path.stem)
    return path


# --- the analyser ---------------------------------------------------------


def __test_the_analysis_half_derives_what_the_transform_registers__(tmp_path):
    """The analysis-only half publishes the same interface as the full pipeline.

    The analysis-only half answers exactly what the full pipeline would: a
    dependency transform that stops at the analysis (an import cycle) publishes
    the same interface
    """
    path = _write_compiled(tmp_path, 'agree_mod', PYC_SOURCE)
    compiled = registered(str(path.resolve()))
    assert compiled is not None

    analysed = analyse_module(str(path))
    assert analysed is not None
    tree, table, fingerprint = analysed
    derived = build_interface(tree, table, str(path.resolve()), fingerprint)

    assert derived.digest == compiled.digest
    assert {key: sig.ret for key, sig in table.funcs.items()}['halve'] == INT


def __test_the_published_shape_is_the_modules_own__(tmp_path):
    """What is published is the module's signature, never the emission's

    The isolation pass prepends a state parameter to every script function and
    the series pass rewrites the parameter annotations, so an interface read off
    the lowered tree describes a function no caller ever writes: one argument
    too many, and every annotation unreadable.
    """
    path = _write_compiled(tmp_path, 'shape_edge_mod', EXPORTED)
    compiled = registered(str(path.resolve()))
    assert compiled is not None

    sig = compiled.exports['scaled']
    assert sig.params == (INT,)
    assert sig.required == 1
    assert sig.annotated is True
