"""
Shaped types across modules: classes, extensions and library methods.

A class travels with its fields, two modules' same-named classes are two types, a
library may extend another library's class, the interface payload round-trips
classes and extensions, and a named method is searched in library modules only.
"""
import ast
import dataclasses
import importlib
import json
import os
import sys
import zlib
from pathlib import Path

import pytest

from ...pine_analysis import analyse_module
from pynecore.transformers import module_interface
from pynecore.transformers.module_interface import (
    build_interface, interface_from_payload, interface_payload, registered,
)
from pynecore.transformers.pine_type_infer import _COLOR_ATTRS
from pynecore.transformers.pine_type_rules import (
    BOOL, FLOAT, INT, STR, UNKNOWN, VOID, array_of, class_id, get_pin, get_ty, object_ty,
)
from pynecore.transformers.pine_type_table import PineTypeTable
from pynecore.types.color import Color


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


def _write(tmp_path: Path, name: str, source: str) -> Path:
    """Write a module under ``tmp_path`` and hand back its path."""
    path = tmp_path / f'{name}.py'
    path.write_text(source, encoding='utf-8')
    return path


def _analysed(path: Path) -> tuple[ast.Module, PineTypeTable]:
    """Run the analysing half of the pipeline, cross-module resolution included."""
    analysed = analyse_module(str(path))
    assert analysed is not None, 'the module was not recognized as Pyne code'
    return analysed[0], analysed[1]


# --- 7. across modules -----------------------------------------------------

SHAPED_LIB = '''"""
@pyne
"""
from pynecore.core.pine_export import Exported, export
from pynecore.core.pine_method import method
from pynecore.core.pine_udt import udt

__all__ = ['Settings', 'build', 'bump']
bump = Exported()


@udt
class Settings:
    depth: int = 10
    weights: list[float] = []


def build() -> Settings:
    return Settings(10, [])


@export
@method
def bump(self: Settings, amt: int) -> int:
    self.depth += amt
    return self.depth
'''


def __test_a_class_travels_with_its_fields__(tmp_path, monkeypatch):
    """A dependent reads ``s.depth`` as int only because the interface says so"""
    monkeypatch.syspath_prepend(tmp_path)
    lib = _write(tmp_path, 'shp_lib', SHAPED_LIB)
    app = _write(tmp_path, 'shp_app', '''"""
@pyne
"""
from pynecore.core.pine_method import method_call
from pynecore.lib import array
from shp_lib import Settings, build

s: Settings = build()
depth = s.depth
weights = s.weights
first = array.get(s.weights, 0)
bumped = method_call('bump', s, 1)
''')

    _, table = _analysed(app)

    expected = object_ty(class_id(str(lib.resolve()), 'Settings'))
    types = {name: binding.ty for name, binding in table.bindings[''].items()}
    assert types['s'] == expected
    assert types['depth'] == INT
    assert types['weights'] == array_of(FLOAT)
    assert types['first'] == FLOAT
    assert types['bumped'] == INT
    assert table.classes['Settings'] == class_id(str(lib.resolve()), 'Settings')


def __test_two_modules_same_named_classes_are_two_types__(tmp_path, monkeypatch):
    """Identity is (module, name): the bare name would make them one type"""
    monkeypatch.syspath_prepend(tmp_path)
    one = _write(tmp_path, 'shp_one', SHAPED_LIB)
    two = _write(tmp_path, 'shp_two', SHAPED_LIB)
    app = _write(tmp_path, 'shp_both', '''"""
@pyne
"""
from shp_one import build as build_one
from shp_two import build as build_two


def pick(flag: bool):
    s = build_one()
    if flag:
        s = build_two()
    return s
''')

    _, table = _analysed(app)

    assert table.bindings['pick']['s'].ty == UNKNOWN
    assert [diag.origin.reason for diag in table.diags if diag.origin is not None] \
        == ['shape-mismatch']
    # The two are only distinguishable because the module key is part of the id
    assert class_id(str(one.resolve()), 'Settings') \
        != class_id(str(two.resolve()), 'Settings')


#: Two libraries publishing a same-named class whose same-named field holds a
#: different scalar. The leaf says nothing about which is which.
COLLIDING_LIB = '''"""
@pyne
"""
from pynecore.core.pine_udt import udt

__all__ = ['Settings', 'build']


@udt
class Settings:
    value: int = 1


def build() -> Settings:
    return Settings(1)
'''


def __test_two_libraries_same_named_classes_stay_apart__(tmp_path, monkeypatch):
    """
    A qualified annotation is resolved by its WHOLE spelling, not by its leaf.

    ``one.Settings`` and ``two.Settings`` are two types. Keyed by the leaf, the
    second import was skipped as already known and both annotations resolved to
    whichever interface was consulted first -- so one library's field reads came
    back with the other library's type, and a false int could reach the overload
    pin of every call built on one.
    """
    monkeypatch.syspath_prepend(tmp_path)
    one = _write(tmp_path, 'shp_coll_one', COLLIDING_LIB)
    two = _write(tmp_path, 'shp_coll_two', COLLIDING_LIB.replace(
        'value: int = 1', 'value: float = 1.0').replace('Settings(1)', 'Settings(1.0)'))
    app = _write(tmp_path, 'shp_coll_app', '''"""
@pyne
"""
import shp_coll_one
import shp_coll_two
from pynecore.lib import ta


def take(a: shp_coll_one.Settings, b: shp_coll_two.Settings):
    first = a.value
    second = b.value
    return ta.highest(a.value, 5), ta.highest(b.value, 5)
''')

    tree, table = _analysed(app)

    one_id = class_id(str(one.resolve()), 'Settings')
    two_id = class_id(str(two.resolve()), 'Settings')
    assert one_id != two_id
    assert table.classes['shp_coll_one.Settings'] == one_id
    assert table.classes['shp_coll_two.Settings'] == two_id

    types = {name: binding.ty for name, binding in table.bindings['take'].items()}
    assert types['a'] == object_ty(one_id)
    assert types['b'] == object_ty(two_id)
    # The field each of them declares, which is the whole point of the id
    assert (types['first'], types['second']) == (INT, FLOAT)

    # ... and the pin follows: two int-typed arguments pin as ints
    pins = [get_pin(node) for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == 'lib.ta.highest']
    assert pins == ['ii=0', 'fi=0']


#: A library that declares a UDT, and one that declares a METHOD on it. Pine
#: lets a library extend another library's type, and the runtime finds such a
#: method by searching the ``lib.*`` modules the script imports for an
#: ``Exported`` proxy -- the shape PyneComp compiles an exported method to.
BASE_LIB = '''"""
@pyne
"""
from pynecore.core.pine_udt import udt

__all__ = ['Pivot', 'build']


@udt
class Pivot:
    price: float = 0.0


def build() -> Pivot:
    return Pivot(1.0)
'''

#: What a module declaring an exported method imports
_METHOD_IMPORTS = ('from pynecore.core.pine_export import Exported, export\n'
                   'from pynecore.core.pine_method import method\n')

EXTENSION_LIB = '''"""
@pyne
"""
''' + _METHOD_IMPORTS + '''from shp_ext_base import Pivot

__all__ = ['tag']
tag = Exported()


@export
@method
def tag(self: Pivot, extra: int) -> str:
    return "x"
'''


def __test_a_library_may_extend_another_librarys_class__(tmp_path, _lib_package):
    """
    The receiver's class is not always where its methods live.

    ``core/pine_method.method_call`` looks in the module that defines the
    receiver's class, then in the caller's own globals, then in every library
    module the caller imported -- so a method declared on an IMPORTED class is
    part of what the declaring module publishes, and a third module calling it
    resolves through that.
    """
    base = _write(tmp_path, 'shp_ext_base', BASE_LIB)
    extension = _write(_lib_package, 'ext', EXTENSION_LIB)
    app = _write(tmp_path, 'shp_ext_app', '''"""
@pyne
"""
from pynecore.core.pine_method import method_call
import lib.shp_named.ext as ext
from shp_ext_base import Pivot, build

p: Pivot = build()
tagged = method_call('tag', p, 1)
''')

    _, table = _analysed(app)

    cid = class_id(str(base.resolve()), 'Pivot')
    # The method travels with the module that DECLARES it, keyed by the class
    # it extends -- the base library knows nothing about it
    published = registered(str(extension.resolve()))
    assert published is not None and list(published.extensions[cid]) == ['tag']
    declaring = registered(str(base.resolve()))
    assert declaring is not None and declaring.classes['Pivot'].methods == {}

    types = {name: binding.ty for name, binding in table.bindings[''].items()}
    assert types['p'] == object_ty(cid)
    assert types['tagged'] == STR


def __test_a_local_method_on_an_imported_class_is_an_extension__(tmp_path, monkeypatch):
    """
    The calling module may declare one too, and it publishes it the same way.

    A call reaches it through the function itself: by name the runtime asks for
    an ``Exported`` proxy, and a plain ``@method`` is none.
    """
    monkeypatch.syspath_prepend(tmp_path)
    base = _write(tmp_path, 'shp_loc_base', BASE_LIB.replace('shp_ext_base', 'shp_loc_base'))
    app = _write(tmp_path, 'shp_loc_app', '''"""
@pyne
"""
from pynecore.core.pine_method import method, method_call
from shp_loc_base import Pivot, build


@method
def scale(self: Pivot, by: int) -> bool:
    return True


p: Pivot = build()
scaled = method_call(scale, p, 2)
by_name = method_call('scale', p, 2)
''')

    _, table = _analysed(app)

    cid = class_id(str(base.resolve()), 'Pivot')
    assert list(table.extensions[cid]) == ['scale']
    assert table.bindings['']['scaled'].ty == BOOL
    assert table.bindings['']['by_name'].ty == UNKNOWN
    # ... and the report says why, rather than asking for a declaration it has
    assert [(diag.code, diag.args, diag.fix) for diag in table.diags] == [(
        'E0054', ('scale', 'Pivot'), "pass the method itself: 'method_call(scale, ...)'")]


def __test_a_library_calls_its_own_export_by_name_on_an_imported_class__(tmp_path, monkeypatch):
    """
    A library's own export answers a method called by name on another module's class.

    The runtime asks the module of the receiver's class first and the caller's
    globals next, so the proxy the calling library binds is found, unless the
    class's own module exports the name too
    """
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'shp_own_base', BASE_WITH_METHOD.replace('shp_f6_base', 'shp_own_base'))
    library = _write(tmp_path, 'shp_own_lib', '''"""
@pyne
"""
from pynecore.core.pine_export import Exported, export
from pynecore.core.pine_method import method, method_call
from pynecore.lib import script
import shp_own_base as base

__all__ = ['area', 'fill', 'run']
area = Exported()
fill = Exported()
run = Exported()


@script.library("own")
def main():
    @export
    @method
    def fill(p: base.Pivot, by: int):
        return p.price > by

    @export
    @method
    def area(p: base.Pivot, by: int):
        return "own"

    @export
    def run(p: base.Pivot):
        filled = method_call('fill', p, 2)
        sized = method_call('area', p, 2)
        return filled
''')

    _, table = _analysed(library)

    assert table.diags == []
    types = {name: binding.ty for name, binding in table.bindings['main·run'].items()}
    assert (types['filled'], types['sized']) == (BOOL, INT)


def _method_def(name: str, ret: str, value: str, proxy: bool = True) -> str:
    """One ``@method`` on ``Pivot``, bound to an ``Exported`` proxy or left bare."""
    bound = f'{name} = Exported()\n\n\n@export\n' if proxy else '\n'
    return f'{bound}@method\ndef {name}(self: Pivot) -> {ret}:\n    return {value}\n'


#: A method library on the base library's ``Pivot``, before its methods
_METHOD_LIB_HEAD = '"""\n@pyne\n"""\n' + _METHOD_IMPORTS + 'from shp_ext_base import Pivot\n\n'

#: The base library with methods of its own, appended after it
_BASE_WITH_IMPORTS = BASE_LIB.replace(
    'from pynecore.core.pine_udt import udt',
    _METHOD_IMPORTS + 'from pynecore.core.pine_udt import udt') + '\n\n'

_IMPORT_LIB = 'import lib.shp_named.ext as ext'


@pytest.mark.parametrize("base,extension,module,imports,app_code,method,expected,outcome", [
    # The compiled shape: a proxy in a ``lib.*`` library the script imports
    (BASE_LIB, _method_def('tag', 'str', '"x"'), 'lib.shp_named.ext', _IMPORT_LIB, '',
     'tag', STR, 'str'),
    # The module scan reads only modules named ``lib.*`` ...
    (BASE_LIB, _method_def('tag', 'str', '"x"'), 'shp_ext', 'import shp_ext as ext', '',
     'tag', UNKNOWN, 'AssertionError'),
    # ... while the caller's global of the name is asked whatever module it came from
    (BASE_LIB, _method_def('tag', 'str', '"x"'), 'shp_ext', 'from shp_ext import tag', '',
     'tag', STR, 'str'),
    # A plain ``@method`` answers no name: in a library, in the class's own module,
    # or in the caller -- whose own global the search passes by
    (BASE_LIB, _method_def('tag', 'str', '"x"', proxy=False), 'lib.shp_named.ext',
     _IMPORT_LIB, '', 'tag', UNKNOWN, 'AssertionError'),
    (_BASE_WITH_IMPORTS + _method_def('tag', 'int', '1', proxy=False), '', 'lib.shp_named.ext',
     _IMPORT_LIB, '', 'tag', UNKNOWN, 'AssertionError'),
    (BASE_LIB, _method_def('tag', 'str', '"x"'), 'lib.shp_named.ext', _IMPORT_LIB,
     '\n@method\ndef tag(self: Pivot) -> int:\n    return 1\n\n\n', 'tag', STR, 'str'),
    # The class's own module is asked first, whatever it is named
    (_BASE_WITH_IMPORTS + _method_def('tag', 'int', '1'), _method_def('tag', 'str', '"x"'),
     'lib.shp_named.ext', _IMPORT_LIB, '', 'tag', INT, 'int'),
    # The receiver object answers before any export: a field of its class ...
    (BASE_LIB, _method_def('price', 'str', '"x"'), 'lib.shp_named.ext', _IMPORT_LIB, '',
     'price', UNKNOWN, 'TypeError'),
    # ... and what ``@udt`` gives every class
    (BASE_LIB, _method_def('copy', 'str', '"x"'), 'lib.shp_named.ext', _IMPORT_LIB, '',
     'copy', UNKNOWN, 'Pivot'),
    # A builtin namespace is never asked for an object of a user class
    (BASE_LIB, _method_def('tag', 'str', '"x"'), 'lib.shp_named.ext', _IMPORT_LIB, '',
     'get_top', UNKNOWN, 'AssertionError'),
], ids=['lib-proxy', 'outside-lib', 'name-import', 'plain-in-lib', 'plain-in-home',
        'plain-in-caller', 'home-first', 'field', 'udt-attribute', 'builtin-name'])
def __test_a_named_method_on_a_class_follows_the_runtime_search__(
        tmp_path, _lib_package, base, extension, module, imports, app_code, method,
        expected, outcome):
    """
    ``method_call('<name>', obj)`` on a user class is typed by what the runtime calls.

    ``core/pine_method.method_call`` asks the receiver object first, and then
    only for an ``Exported`` proxy: in the module that declares the class, as the
    caller's global of that name, and in the ``lib.*`` modules among the
    caller's globals. Reading every ``@method`` any import declared on the class
    instead -- a module outside ``lib.*``, a bare ``@method`` no proxy binds --
    typed calls that end in "No such method". Every case is run as well: a typed
    call has to produce that type, an untyped one must not reach the export.
    """
    _write(tmp_path, 'shp_ext_base', base)
    _write(tmp_path.joinpath(*module.split('.')[:-1]), module.split('.')[-1],
           _METHOD_LIB_HEAD + extension)
    app = _write(tmp_path, 'shp_search_app', '"""\n@pyne\n"""\n'
                 'from pynecore.core.pine_method import method, method_call\n'
                 + imports + '\n'
                 'from shp_ext_base import Pivot, build\n\n'
                 + app_code +
                 'p: Pivot = build()\n'
                 f"out = method_call('{method}', p)\n")

    _, table = _analysed(app)

    assert table.bindings['']['out'].ty == expected
    importlib.invalidate_caches()
    try:
        ran = type(importlib.import_module('shp_search_app').out).__name__
    except (AssertionError, TypeError) as error:
        # A coded runtime error is named by the built-in exception it derives from
        ran = next(cls.__name__ for cls in type(error).__mro__ if cls.__module__ == 'builtins')
    assert ran == outcome


def __test_a_field_type_change_moves_the_digest__(tmp_path):
    """A field's type is part of the contract: a dependent's reads follow it"""
    def digest_of(source: str) -> str:
        # The SAME path every time: a class id carries the module key, so two
        # file names would move the digest by themselves
        path = _write(tmp_path, 'shp_digest', source)
        module_interface._registry.clear()
        sys.modules.pop('shp_digest', None)
        tree, table = _analysed(path)
        return build_interface(tree, table, str(path.resolve())).digest

    base = digest_of(SHAPED_LIB)
    changed = digest_of(SHAPED_LIB.replace('depth: int = 10', 'depth: float = 10.0'))
    body_edit = digest_of(SHAPED_LIB.replace('self.depth += amt',
                                             'self.depth += amt * 1'))

    assert base != changed
    # ... while a body edit that leaves the interface alone does not move it
    assert base == body_edit


def __test_the_payload_round_trips_an_extension__(tmp_path, monkeypatch):
    """An extension is part of the contract, so it is in the payload and in the digest"""
    monkeypatch.syspath_prepend(tmp_path)
    base = _write(tmp_path, 'shp_ext_base', BASE_LIB)
    path = _write(tmp_path, 'shp_json_ext', EXTENSION_LIB)
    tree, table = _analysed(path)
    interface = build_interface(tree, table, str(path.resolve()))

    cid = class_id(str(base.resolve()), 'Pivot')
    payload = interface_payload(interface)
    assert json.loads(zlib.decompress(payload))['extensions'][cid]['tag']['ret'] == STR

    stat = os.stat(path)
    restored = interface_from_payload(interface.path, payload, interface.deps,
                                      (stat.st_mtime_ns, stat.st_size))
    assert restored is not None
    assert restored.extensions == interface.extensions
    assert restored.digest == interface.digest

    # A moved return type is a moved contract: every caller of the method
    # resolves through this signature
    changed = _write(tmp_path, 'shp_json_ext', EXTENSION_LIB.replace(
        '-> str:\n    return "x"', '-> int:\n    return 1'))
    module_interface._registry.clear()
    sys.modules.pop('shp_json_ext', None)
    moved_tree, moved_table = _analysed(changed)
    moved = build_interface(moved_tree, moved_table, str(changed.resolve()))
    assert moved.digest != interface.digest


def __test_the_payload_round_trips_a_class__(tmp_path):
    """What the .pyc carries is what a later process reads back"""
    path = _write(tmp_path, 'shp_json', SHAPED_LIB)
    tree, table = _analysed(path)
    interface = build_interface(tree, table, str(path.resolve()))

    payload = interface_payload(interface)

    published = json.loads(zlib.decompress(payload))['classes']['Settings']
    assert published['fields'] == {'depth': INT, 'weights': array_of(FLOAT)}
    assert published['methods']['bump']['ret'] == INT

    stat = os.stat(path)
    restored = interface_from_payload(interface.path, payload, interface.deps,
                                      (stat.st_mtime_ns, stat.st_size))
    assert restored is not None
    assert restored.classes == interface.classes
    assert restored.digest == interface.digest


#: The extension library, plus an export that is not a method at all. Which
#: name an import binds is the whole question here, so there have to be two.
EXTENSION_WITH_HELPER = EXTENSION_LIB.replace(
    "from shp_ext_base import Pivot", "from shp_f5_base import Pivot").replace(
    "__all__ = ['tag']", "__all__ = ['tag', 'helper']") + '''

def helper(value: int) -> int:
    return value
'''


def __test_a_name_import_does_not_expose_a_librarys_extensions__(tmp_path, _lib_package):
    """
    A library is within reach of a method call only where the import bound it.

    ``core/pine_method.method_call`` searches the caller's globals for the
    method, and then the ``lib.*`` MODULE objects it finds there -- so ``import
    ext`` puts everything ``ext`` exports within reach, while ``from ext import
    helper`` puts ``helper`` there and nothing else. Reading every import as
    access to the whole module typed a call that ends in "No such method" at
    run time.
    """
    base = _write(tmp_path, 'shp_f5_base', BASE_LIB)
    _write(_lib_package, 'f5_ext', EXTENSION_WITH_HELPER)
    cid = class_id(str(base.resolve()), 'Pivot')

    def tagged(name: str, imports: str, call: str) -> str:
        """The type of a ``tag`` call under one import spelling."""
        path = _write(tmp_path, name, '"""\n@pyne\n"""\n'
                      'from pynecore.core.pine_method import method_call\n'
                      + imports + '\n'
                      'from shp_f5_base import Pivot, build\n\n'
                      'p: Pivot = build()\n'
                      'out = ' + call + '\n')
        _, table = _analysed(path)
        types = {n: binding.ty for n, binding in table.bindings[''].items()}
        assert types['p'] == object_ty(cid), 'the receiver is the library class'
        return types['out']

    # A name import binds the name, not the library behind it
    assert tagged('shp_f5_name', 'from lib.shp_named.f5_ext import helper',
                  "method_call('tag', p, 1)") == UNKNOWN
    # The selector itself IS in the globals, under both spellings of the call
    assert tagged('shp_f5_sel', 'from lib.shp_named.f5_ext import tag',
                  'method_call(tag, p, 1)') == STR
    assert tagged('shp_f5_str', 'from lib.shp_named.f5_ext import tag',
                  "method_call('tag', p, 1)") == STR
    # A module import is what puts the whole library within reach
    assert tagged('shp_f5_mod', 'import lib.shp_named.f5_ext as f5_ext',
                  "method_call('tag', p, 1)") == STR


#: A library whose class carries a method of its own, and a wrapper that hands
#: that class out without declaring -- or even re-exporting -- it. All the
#: caller ever receives is the class id inside the factory's return type.
BASE_WITH_METHOD = _BASE_WITH_IMPORTS + '''area = Exported()


@export
@method
def area(self: Pivot, mult: int) -> int:
    return 1
'''

WRAPPER_LIB = '''"""
@pyne
"""
from shp_f6_base import Pivot, build

__all__ = ['get']


def get() -> Pivot:
    return build()
'''


def __test_a_class_is_followed_home_through_its_id__(tmp_path, monkeypatch):
    """
    A class id names the module that declares it, and that is enough to read it.

    An interface installs the classes it DECLARES, and the class a value
    carries need not be one of them: a wrapper exporting ``get() -> Pivot``
    passes another library's class through, and the caller was left holding a
    class id behind which nothing was known -- every field read of it UNKNOWN,
    every method call on it untyped. The id's module half is a source path, so
    the declaring interface is loaded on the miss, through the same machinery
    an import goes through: the dependency is recorded and the cycle guard
    still applies.
    """
    monkeypatch.syspath_prepend(tmp_path)
    base = _write(tmp_path, 'shp_f6_base', BASE_WITH_METHOD)
    wrapper = _write(tmp_path, 'shp_f6_wrap', WRAPPER_LIB)
    app = _write(tmp_path, 'shp_f6_app', '''"""
@pyne
"""
from pynecore.core.pine_method import method_call
from shp_f6_wrap import get

p = get()
price = p.price
size = method_call('area', p, 2)
''')

    _, table = _analysed(app)

    cid = class_id(str(base.resolve()), 'Pivot')
    types = {name: binding.ty for name, binding in table.bindings[''].items()}
    assert types['p'] == object_ty(cid)
    assert types['price'] == FLOAT
    assert types['size'] == INT
    # The wrapper does not publish the class: the caller reaches it only
    # because the id says where it lives
    published = registered(str(wrapper.resolve()))
    assert published is not None and published.classes == {}
    # Both modules are dependencies -- the one it imports, and the one whose
    # class it ended up holding
    assert str(wrapper.resolve()) in table.deps
    assert str(base.resolve()) in table.deps


#: A library whose methods hang off the BUILTIN Box class: one name the ``box``
#: namespace also has, one it does not.
BOX_METHOD_LIB = '''"""
@pyne
"""
from pynecore.core.pine_method import method
from pynecore.types.box import Box

__all__ = ['delete', 'tag']


@method
def delete(self: Box) -> int:
    return 1


@method
def tag(self: Box) -> str:
    return "x"
'''


def __test_an_alias_does_not_rename_the_method__(tmp_path, monkeypatch):
    """
    ``from ext import delete as erase`` still runs ``box.delete`` on a box.

    The runtime looks the builtin up by ``method.__name__`` -- the name the
    DECLARING module gave the function, which no import spelling changes -- so
    a method whose name collides with a builtin one loses to it however the
    call site spells the selector. Reading the name off the spelling missed the
    collision and answered with the user function's int.
    """
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'shp_f2_ext', BOX_METHOD_LIB)
    app = _write(tmp_path, 'shp_f2_app', '''"""
@pyne
"""
from pynecore.core.pine_method import method_call
from pynecore.lib import box
from shp_f2_ext import delete as erase, tag as t

b = box.new(1, 1.0, 2, 2.0)
aliased = method_call(erase, b)
free = method_call(t, b)
''')

    _, table = _analysed(app)

    types = {name: binding.ty for name, binding in table.bindings[''].items()}
    assert types['aliased'] == VOID
    # ... while an alias of a name the namespace does NOT have is the user's
    assert types['free'] == STR


def __test_a_rebound_import_is_no_longer_the_library__(tmp_path, _lib_package):
    """
    What the globals hold AT THE CALL is what the runtime searches.

    ``method_call`` reads the caller's globals: a name the module assigns to
    holds that value and not the import, and a module alias assigned over is
    not a module at all any more, so the scan that looks for the library walks
    past it and the call ends in "No such method". Recording the import and
    never asking what became of the name typed such a call as though the
    library were still within reach.
    """
    base = _write(tmp_path, 'shp_f5_base', BASE_LIB)
    _write(_lib_package, 'f5_ext', EXTENSION_WITH_HELPER)
    cid = class_id(str(base.resolve()), 'Pivot')

    def tagged(name: str, imports: str) -> str:
        """The type of a ``tag`` call under one import spelling."""
        path = _write(tmp_path, name, '"""\n@pyne\n"""\n'
                      'from pynecore.core.pine_method import method_call\n'
                      + imports + '\n'
                      'from shp_f5_base import Pivot, build\n\n'
                      'p: Pivot = build()\n'
                      "out = method_call('tag', p, 1)\n")
        _, table = _analysed(path)
        types = {n: binding.ty for n, binding in table.bindings[''].items()}
        assert types['p'] == object_ty(cid), 'the receiver is the library class'
        return types['out']

    # The name the selector matched holds a number by the time the call runs
    assert tagged('shp_f5_reb_name',
                  'from lib.shp_named.f5_ext import tag\ntag = 0') == UNKNOWN
    # ... and an alias assigned over is not a module to be searched
    assert tagged('shp_f5_reb_mod',
                  'import lib.shp_named.f5_ext as f5_ext\nf5_ext = 0') == UNKNOWN


def __test_a_class_reached_through_a_namespace_import_is_a_type__(tmp_path, monkeypatch):
    """A class reached through a namespace import is a type wherever a type is named.

    ``ns.Settings`` names the class wherever a type is named: in the ``new``
    constructor Pine spells on it and in a typed ``na``, with no annotation
    having spelled it first.
    """
    monkeypatch.syspath_prepend(tmp_path)
    lib = _write(tmp_path, 'shp_ns_lib', SHAPED_LIB)
    app = _write(tmp_path, 'shp_ns_app', '''"""
@pyne
"""
from pynecore.lib import na
import shp_ns_lib as ns


def main():
    fresh = ns.Settings.new(3, [])
    empty = na(ns.Settings)
    held: ns.Settings = fresh
    return fresh.depth + held.depth
''')

    _, table = _analysed(app)

    expected = object_ty(class_id(str(lib.resolve()), 'Settings'))
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['fresh'] == expected
    assert types['empty'] == expected
    assert types['held'] == expected
    assert table.diags == []


def __test_a_compiled_library_export_proxy_is_a_callable_reference__(tmp_path, monkeypatch):
    """A compiled library's export proxy is a callable reference with the export's signature.

    ``name: _Protocol = Exported()`` is what a compiled library binds each export to
    at module level; it is nothing to report, and an importer reads the export's own
    signature through it
    """
    monkeypatch.syspath_prepend(tmp_path)
    _write(tmp_path, 'shp_r6_addlib', '''
"""
@pyne edge
"""
from pynecore.core.pine_cast import cast_int
from pynecore.core.pine_export import Exported, export
from pynecore.lib import plot, script
from typing import Protocol, Any


__all__ = ['addOne', 'twice']


class _ProtocolAddone(Protocol):
    def __call__(self, x: int) -> Any: ...


class _ProtocolTwice(Protocol):
    def __call__(self, v: float) -> Any: ...


addOne: _ProtocolAddone = Exported()
twice: _ProtocolTwice = Exported()


@script.library("addlib")
def main():
    @export
    def addOne(x: int):
        return x + 1

    @export
    def twice(v: float):
        return addOne(cast_int(v)) * 2

    plot(addOne(1))
''')
    path = _write(tmp_path, 'shp_r6_user', '''
"""
@pyne
"""
import shp_r6_addlib as addlib
from shp_r6_addlib import twice
from pynecore.lib import plot


def main():
    a = addlib.addOne(1)
    b = twice(2.5)
    plot(a + b)
''')
    _, library = _analysed(tmp_path / 'shp_r6_addlib.py')
    assert not library.diags
    _, table = _analysed(path)
    assert not table.diags
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['a'] == INT and types['b'] == INT


# --- library methods on a receiver without a class --------------------------

#: A compiled library in the shape PyneComp emits: every export is an
#: ``Exported()`` proxy its ``@export`` definition fills in, and ``plain`` is a
#: module-level function bound under its own name, which no method call reaches.
#: ``update`` is a method a map receiver's own ``dict`` answers first.
NAMED_METHOD_LIB = '''"""
@pyne
"""
from pynecore.core.overload import overload
from pynecore.core.pine_export import Exported, export
from pynecore.core.pine_method import method
from pynecore.lib import script

__all__ = ['replace', 'ceil', 'update', 'plain']
replace = Exported()
ceil = Exported()
update = Exported()


def plain(this: str) -> str:
    return this


@script.library(title='named')
def main():
    @export
    @overload
    @method
    def replace(this: str, mapping: dict[str, str]) -> str:
        return this

    @export
    @overload
    @method
    def replace(this: str, mapping: dict[str, float]) -> str:
        return this

    @export
    @method
    def ceil(this: float, digits: int) -> float:
        return this

    @export
    @method
    def update(this: dict[str, float]) -> int:
        return 1
'''


@pytest.fixture
def _lib_package(tmp_path, monkeypatch):
    """A ``lib`` namespace package under ``tmp_path``: the runtime searches only the
    library modules named ``lib.*`` for a method called by name"""
    monkeypatch.syspath_prepend(tmp_path)
    package = tmp_path / 'lib' / 'shp_named'
    package.mkdir(parents=True)
    before = set(sys.modules)
    yield package
    for name in set(sys.modules) - before:
        if name == 'lib' or name.startswith('lib.'):
            del sys.modules[name]


def __test_a_named_method_on_a_scalar_or_container_reaches_the_library__(tmp_path, _lib_package):
    """
    ``method_call('replace', s, m)`` on a string runs the library's export.

    A Pine scalar has no methods of its own and an array or a map none outside
    its builtin namespace, so ``core/pine_method.method_call`` looks the name up
    among the ``Exported`` proxies of the libraries the caller imports. The type
    pass follows the same search -- a group answers where its implementations
    agree on the return -- and passes by what the runtime passes by: a plain
    function of the name, and a name the receiver's own Python object answers.
    """
    _write(_lib_package, 'strlib', NAMED_METHOD_LIB)
    app = _write(tmp_path, 'shp_named_app', '''"""
@pyne
"""
from pynecore import lib
from pynecore.core.pine_method import method_call
import lib.shp_named.strlib as su

s: str = "a"
m: dict[str, float] = lib.map.new()
r = method_call('replace', s, m)
c = method_call('ceil', 1.5, 2)
p = method_call('plain', s)
u = method_call('update', m)
''')

    _, table = _analysed(app)

    types = {name: binding.ty for name, binding in table.bindings[''].items()}
    assert types['r'] == STR
    assert types['c'] == FLOAT
    assert types['p'] == UNKNOWN
    assert types['u'] == UNKNOWN
    assert not any('replace' in diag.message or 'ceil' in diag.message for diag in table.diags)


def __test_a_named_method_is_searched_only_in_lib_modules__(tmp_path, _lib_package):
    """A module not named ``lib.*`` is not where the runtime looks a method name up"""
    _write(tmp_path, 'shp_named_outside', NAMED_METHOD_LIB)
    app = _write(tmp_path, 'shp_named_app2', '''"""
@pyne
"""
from pynecore.core.pine_method import method_call
import shp_named_outside as su

r = method_call('ceil', 1.5, 2)
''')

    _, table = _analysed(app)

    assert table.bindings['']['r'].ty == UNKNOWN


#: A library exporting methods on a color: ``luma``, a name a ``Color`` object has no
#: attribute of, and ``r``, a name it answers itself
COLOR_METHOD_LIB = '''"""
@pyne
"""
from pynecore.core.pine_export import Exported, export
from pynecore.core.pine_method import method
from pynecore.lib import color, script
from pynecore.types.color import Color

__all__ = ['luma', 'r']
luma = Exported()
r = Exported()


@script.library(title='colors')
def main():
    @export
    @method
    def luma(this: Color) -> float:
        return (0.299 * color.r(this) + 0.587 * color.g(this) + 0.114 * color.b(this)) / 255

    @export
    @method
    def r(this: Color) -> float:
        return color.r(this) / 255
'''


def _color_method_app(tmp_path: Path, package: Path, method: str) -> PineTypeTable:
    """Analyse a script calling one method by name on a color, next to ``COLOR_METHOD_LIB``."""
    _write(package, 'colorlib', COLOR_METHOD_LIB)
    app = _write(tmp_path, 'shp_color_app', f'''"""
@pyne
"""
from pynecore.core.pine_method import method_call
from pynecore.lib import color
import lib.shp_named.colorlib as cl

c = color.rgb(10, 20, 30)
v = method_call('{method}', c)
''')
    return _analysed(app)[1]


def __test_a_named_method_on_a_color_reaches_the_library__(tmp_path, _lib_package):
    """A ``Color`` has no attribute ``luma``, so the runtime runs the library's export"""
    table = _color_method_app(tmp_path, _lib_package, 'luma')

    assert not table.diags
    assert table.bindings['']['v'].ty == FLOAT


def __test_a_named_method_no_library_exports_is_reported_on_a_color__(tmp_path, _lib_package):
    """A name neither the color nor a library answers is no method of the color"""
    table = _color_method_app(tmp_path, _lib_package, 'nosuch')

    assert [diag.code for diag in table.diags] == ['E0053']


def __test_a_color_s_own_attribute_answers_before_the_library__(tmp_path, _lib_package):
    """The runtime finds the ``Color``'s own ``r`` first, so the library's ``r`` never runs"""
    table = _color_method_app(tmp_path, _lib_package, 'r')

    assert [diag.code for diag in table.diags] == ['E0053']


def __test_the_names_kept_from_the_libraries_are_a_color_s_public_attributes__():
    """The type pass keeps from the libraries exactly the names a ``Color`` answers itself"""
    assert _COLOR_ATTRS == {name for name in dir(Color) if not name.startswith('_')}


#: A library exporting a method on its own class, which an na of no type reaches too
NA_METHOD_LIB = '''"""
@pyne
"""
from pynecore.core.pine_export import Exported, export
from pynecore.core.pine_method import method
from pynecore.core.pine_udt import udt
from pynecore.lib import na, script

__all__ = ['Slot', 'weigh']
weigh = Exported()


@udt
class Slot:
    v: float = 0.0


@script.library(title='slots')
def main():
    @export
    @method
    def weigh(this: Slot, k: float) -> float:
        return k * 3.0 if na(this) else this.v * k
'''


@pytest.mark.parametrize("method,codes,ty", [
    pytest.param('weigh', [], FLOAT, id='exported'),
    pytest.param('nosuch', ['E0053'], UNKNOWN, id='exported_nowhere'),
])
def __test_a_named_method_on_a_typeless_na_reaches_the_library__(
        tmp_path, _lib_package, method, codes, ty):
    """An na of no type has no class to answer, so a library's export runs with it"""
    _write(_lib_package, 'slotlib', NA_METHOD_LIB)
    app = _write(tmp_path, 'shp_na_app', f'''"""
@pyne
"""
from pynecore.core.pine_method import method_call
from pynecore.lib import na
import lib.shp_named.slotlib as sl

v = method_call('{method}', na, 2.0)
''')

    _, table = _analysed(app)

    assert [diag.code for diag in table.diags] == codes
    assert table.bindings['']['v'].ty == ty


#: A second library exporting ``ceil``, answering a string where ``strlib``'s
#: answers a float
OTHER_METHOD_LIB = '''"""
@pyne
"""
from pynecore.core.pine_export import Exported, export
from pynecore.core.pine_method import method
from pynecore.lib import script

__all__ = ['ceil']
ceil = Exported()


@script.library(title='other')
def main():
    @export
    @method
    def ceil(this: float, digits: int) -> str:
        return 'x'
'''


@pytest.mark.parametrize("imports,expected", [
    # imported twice: the global keeps the place of its first import
    pytest.param('import lib.shp_named.strlib as su\nimport lib.shp_named.otherlib as other\n'
                 'import lib.shp_named.strlib as su', UNKNOWN, id='imported_twice'),
    # assigned before it is imported: the place is the assignment's
    pytest.param(
        'su = 0\nimport lib.shp_named.otherlib as other\nimport lib.shp_named.strlib as su',
        UNKNOWN, id='assigned_before_import'),
    # a global the scan reaches only after the library that answers changes nothing
    pytest.param(
        'import lib.shp_named.strlib as su\nimport lib.shp_named.otherlib as other\nother = 0',
        FLOAT, id='rebound_after_the_answering_library'),
    # a definition is a store too: one below the import leaves a function there
    pytest.param('import lib.shp_named.strlib as su\nimport lib.shp_named.otherlib as other\n'
                 'def su():\n    pass', UNKNOWN, id='def_below_the_import'),
    # one above the import keeps the global's place ahead of the other library
    pytest.param('def su():\n    pass\nimport lib.shp_named.otherlib as other\n'
                 'import lib.shp_named.strlib as su', UNKNOWN, id='def_above_the_import'),
])
def __test_a_named_method_is_not_followed_past_a_rebound_library_global__(
        tmp_path, _lib_package, imports, expected):
    """A by-name method is not resolved past a rebound library global that comes first.

    The runtime scans the caller's globals in the order they were first stored, and a
    global bound more than once may hold the library found first. A later library is
    not the answer while such a global stands before it.
    """
    _write(_lib_package, 'strlib', NAMED_METHOD_LIB)
    _write(_lib_package, 'otherlib', OTHER_METHOD_LIB)
    app = _write(tmp_path, 'shp_named_app_rebound', '"""\n@pyne\n"""\n'
                 'from pynecore.core.pine_method import method_call\n'
                 + imports + '\n\n'
                 "c = method_call('ceil', 1.5, 2)\n")

    _, table = _analysed(app)

    assert table.bindings['']['c'].ty == expected


def __test_the_interface_publishes_its_proxies__(tmp_path, _lib_package):
    """Which exports a method call reaches is part of the contract and of the payload"""
    path = _write(_lib_package, 'strlib', NAMED_METHOD_LIB)
    tree, table = _analysed(path)
    interface = build_interface(tree, table, str(path.resolve()))

    assert interface.proxies == ('ceil', 'replace', 'update')
    assert 'plain' in interface.exports

    payload = interface_payload(interface)
    stat = os.stat(path)
    restored = interface_from_payload(interface.path, payload, interface.deps,
                                      (stat.st_mtime_ns, stat.st_size))
    assert restored is not None
    assert restored.proxies == interface.proxies
    assert restored.digest == interface.digest

    # The same signatures, with ``plain`` bound to a proxy: a method call reaches it now
    module_interface._registry.clear()
    proxied = _write(_lib_package, 'strlib', NAMED_METHOD_LIB.replace(
        "update = Exported()\n", "update = Exported()\nplain = Exported()\n").replace(
        "\ndef plain(", "\n@export\ndef plain("))
    moved_tree, moved_table = _analysed(proxied)
    moved = build_interface(moved_tree, moved_table, str(proxied.resolve()))
    assert moved.proxies == ('ceil', 'plain', 'replace', 'update')
    # Line numbers aside (the digest leaves them out), what the module exports is unchanged
    assert {name: dataclasses.replace(sig, line=0) for name, sig in moved.exports.items()} \
        == {name: dataclasses.replace(sig, line=0) for name, sig in interface.exports.items()}
    assert moved.digest != interface.digest


def __test_a_method_called_by_name_answers_for_its_receivers_class__(tmp_path, monkeypatch):
    """A library method group called by name is typed by its receiver class's implementation.

    A library's ``init`` group, one implementation per UDT, reached by name on
    a ``ns.Tm`` receiver is the ``Tm`` implementation's return: the runtime
    checks the receiver against the class each implementation declares. A
    typeless ``na`` next to such a call is the na of that class, spelled the
    way the module reaches it.
    """
    monkeypatch.syspath_prepend(tmp_path)
    lib = _write(tmp_path, 'shp_recv_lib', '''"""
@pyne
"""
from pynecore.core.overload import overload
from pynecore.core.pine_export import Exported, export
from pynecore.core.pine_method import method
from pynecore.core.pine_udt import udt

__all__ = ['Win', 'Tm', 'init']
init = Exported()


@udt
class Win:
    a: int = 0


@udt
class Tm:
    h: int = 0


def setup():
    @export
    @overload
    @method
    def init(this: Win, x: int):
        this.a = x
        return this

    @export
    @overload
    @method
    def init(this: Tm, x: int):
        this.h = x
        return this
''')
    app = _write(tmp_path, 'shp_recv_app', '''"""
@pyne
"""
from pynecore.core.pine_method import method_call
from pynecore.lib import na
import shp_recv_lib as ns


def main():
    t = method_call('init', ns.Tm.new(), 1)
    w = method_call('init', ns.Win.new(), 1)
    held = method_call('init', ns.Tm.new(), 1) if t.h > 0 else na
    return held
''')

    tree, table = _analysed(app)

    tm = object_ty(class_id(str(lib.resolve()), 'Tm'))
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['t'] == tm
    assert types['w'] == object_ty(class_id(str(lib.resolve()), 'Win'))
    assert types['held'] == tm
    arm = next(node for node in ast.walk(tree) if isinstance(node, ast.IfExp)).orelse
    assert ast.unparse(arm) == 'lib.na(ns.Tm)'
    assert get_ty(arm) == tm
    assert table.diags == []
