"""
Module interface persistence across processes

How the next process finds a module's interface again: the ``.pyc``, fingerprints and dependencies.

The interface is baked into the module's ``.pyc`` and kept in a process-wide
registry, so a dependent reads it without executing anything. Both are trusted
only while the fingerprint of the bytes they were built from still matches, and
an interface inferred from a third module carries the dependency closure it was
derived under, which every reader re-checks.
"""
import importlib
import json
import marshal
import os
import sys
import zlib
from contextlib import contextmanager
from pathlib import Path

import pytest

from pynecore.core.import_hook import (
    PIPELINE_DIGEST, PyneLoader, _PYNE_INTERFACE, _baked_deps, _cache_from_source,
    compile_interface,
)
from ...pine_analysis import analyse_module
from pynecore.transformers import module_interface
from pynecore.transformers.module_interface import (
    NO_FINGERPRINT, build_interface, lookup, register, registered, source_digest,
)
from pynecore.transformers.pine_type_rules import FLOAT, INT
from pynecore.transformers.pine_type_table import ModuleInterface
from pynecore.transformers.source_read import stable_source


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


def _compile(path: Path):
    """Run the real pipeline over a module, the way an import would."""
    return _loader(path).source_to_code(path.read_bytes(), str(path))


DIGEST_BASE = '''"""
@pyne
"""
__all__ = ['area']


def area(width: int, height: int) -> int:
    return width * height
'''


# --- the interface in the .pyc --------------------------------------------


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


def _cached_code(path: Path):
    """The code object a module's ``.pyc`` holds, read without executing it."""
    return marshal.loads(_cache_from_source(path).read_bytes()[16:])


def _baked_interface(code) -> tuple | None:
    """The interface constant a module's code object carries."""
    return next((const for const in code.co_consts
                 if isinstance(const, tuple) and const and const[0] == _PYNE_INTERFACE), None)


@contextmanager
def _transforms(monkeypatch):
    """Record the source of every transform the block runs."""
    seen: list[str] = []
    real = PyneLoader.source_to_code

    def counted(self, data, source_path, fullname=None, *, _optimize: int = -1):
        seen.append(str(Path(source_path).resolve()))
        return real(self, data, source_path, fullname, _optimize=_optimize)

    with monkeypatch.context() as patch:
        patch.setattr(PyneLoader, 'source_to_code', counted)
        yield seen


def __test_the_pyc_carries_the_interface__(tmp_path):
    """A transformed module leaves what it publishes in its own bytecode"""
    path = _write_compiled(tmp_path, 'pyc_mod', PYC_SOURCE)
    baked = _baked_interface(_cached_code(path))

    assert baked is not None
    stat = path.stat()
    assert (baked[1], baked[2]) == (stat.st_mtime_ns, stat.st_size)
    data = json.loads(zlib.decompress(baked[3]))
    assert data['all'] == ['halve']
    assert data['exports']['halve']['params'] == [INT]
    # ``length / 2`` is int-typed on TradingView, which is the whole point of
    # the pass whose answers this constant carries
    assert data['exports']['halve']['ret'] == INT
    assert data['routes'], 'the lowering settled the routes before the constant was baked'


def __test_a_valid_pyc_answers_without_a_transform__(tmp_path, monkeypatch):
    """Across processes the .pyc stands in for the transform"""
    path = _write_compiled(tmp_path, 'crossproc_mod', PYC_SOURCE)
    expected = registered(str(path.resolve()))
    assert expected is not None
    module_interface._registry.clear()

    with _transforms(monkeypatch) as seen:
        interface = lookup(str(path), compile_interface, PIPELINE_DIGEST)

    assert seen == []
    assert interface is not None
    assert interface.digest == expected.digest
    assert interface.routes == expected.routes
    assert set(interface.exports) == set(expected.exports)


def __test_a_foreign_pipeline_pyc_is_not_read__(tmp_path, monkeypatch):
    """A .pyc of another pipeline is transformed again, never believed"""
    path = _write_compiled(tmp_path, 'foreign_mod', PYC_SOURCE)
    key = str(path.resolve())

    with _transforms(monkeypatch) as seen:
        assert compile_interface(key, PIPELINE_DIGEST) is not None
        assert seen == []
        assert compile_interface(key, '0000oldpipeline0') is not None
    assert seen == [key]


def __test_a_missing_pyc_is_written_by_the_lookup__(tmp_path, monkeypatch):
    """The transform a lookup runs leaves the .pyc the import then reuses"""
    path = _module(tmp_path, 'written_mod', PYC_SOURCE)

    with _bytecode_writing_enabled(), _transforms(monkeypatch) as seen:
        interface = lookup(str(path), compile_interface, PIPELINE_DIGEST)
        assert interface is not None and interface.routes
        assert _baked_interface(_cached_code(path)) is not None
        _loader(path).get_code(path.stem)

    assert seen == [str(path.resolve())], 'the import transformed the module again'


def __test_no_bytecode_means_no_pyc_but_an_answer__(tmp_path, monkeypatch):
    """Where nothing may be written, the transform answers from the registry"""
    path = _module(tmp_path, 'nocache_mod', PYC_SOURCE)
    monkeypatch.setattr(sys, 'dont_write_bytecode', True)

    interface = lookup(str(path), compile_interface, PIPELINE_DIGEST)

    assert interface is not None and interface.routes
    assert registered(str(path)) is interface
    assert not _cache_from_source(path).exists()


def __test_compile_interface_declines_what_is_not_pyne_code__(tmp_path):
    """A plain module publishes nothing, and neither does a missing one"""
    plain = tmp_path / 'not_pyne_compiled.py'
    plain.write_text('def f(x):\n    return x\n', encoding='utf-8')

    assert compile_interface(str(plain), PIPELINE_DIGEST) is None
    assert compile_interface(str(tmp_path / 'absent.py'), PIPELINE_DIGEST) is None


CYCLE_IMPORTER = '''"""
@pyne
"""
import cyc_pyc_back


def outer(x: int) -> int:
    return x
'''

CYCLE_BACK = '''"""
@pyne
"""
import cyc_pyc_importer


def back(x: int) -> int:
    return cyc_pyc_importer.outer(x)
'''


def __test_a_compile_that_reaches_back_into_its_importer_stops_at_the_analysis__(
        tmp_path, monkeypatch):
    """Compiled inside its importer's analysis, a module sees no interface the import would"""
    # The importer only imports its partner and calls nothing of it, so its
    # lowering never imports the partner: the partner's transforms are the
    # ones its lookups start, and the one executing the importer imports
    monkeypatch.syspath_prepend(tmp_path)
    back = _module(tmp_path, 'cyc_pyc_back', CYCLE_BACK)
    importer = _module(tmp_path, 'cyc_pyc_importer', CYCLE_IMPORTER)
    for name in (back.stem, importer.stem):
        monkeypatch.delitem(sys.modules, name, raising=False)

    with _bytecode_writing_enabled(), _transforms(monkeypatch) as seen:
        importlib.import_module(importer.stem)

    # Once inside the importer's analysis, where the partner reaches back into
    # a module under analysis and stops at its own analysis, and once when the
    # importer settles its routes, with the importer's interface published.
    # Executing the importer imports the partner from the .pyc that second
    # transform left
    assert seen.count(str(back.resolve())) == 2
    assert seen.count(str(importer.resolve())) == 1
    assert str(importer.resolve()) in {record.path for record in
                                       _baked_deps(_cached_code(back))}, \
        'the .pyc left behind was built without the interface its import gets'
    for name in (back.stem, importer.stem):
        sys.modules.pop(name, None)


def __test_a_reach_into_a_module_under_analysis_marks_the_compiles_around_it__(tmp_path):
    """Only a compile that began while the module was already under analysis is marked"""
    outer = str((tmp_path / 'outer.py').resolve())
    first, second = str(tmp_path / 'first.py'), str(tmp_path / 'second.py')
    with module_interface.analysing_scope(outer):
        with module_interface.compiling(first) as around:
            with module_interface.compiling(second) as inner:
                assert module_interface.closes_cycle(outer)
                assert module_interface.reached_back(second)
                assert not module_interface.reached_back(first), 'only the innermost asks'
            assert module_interface.reached_back(first)
        with module_interface.compiling(first) as unrelated:
            assert not module_interface.closes_cycle(str(tmp_path / 'other.py'))
    with module_interface.compiling(first) as later:
        with module_interface.analysing_scope(outer):
            assert module_interface.closes_cycle(outer)

    assert around.cyclic and inner.cyclic
    assert not unrelated.cyclic
    assert not later.cyclic, 'a module that began its analysis inside the compile is its own'
    assert not module_interface.reached_back(first), 'no compile is in progress'


# --- the lookup order -----------------------------------------------------


def __test_the_transform_publishes_the_bytes_its_fingerprint_belongs_to__(tmp_path):
    """The loader read the source before handing it over; the file may have moved since"""
    # ``get_code`` reads the bytes and only then calls in here, so an atomic
    # replace in between would otherwise pair the OLD bytes with the NEW
    # file's stat -- a state that never existed, which every later fingerprint
    # check then certifies as current.
    path = _module(tmp_path, 'race_mod', PYC_SOURCE)
    superseded = PYC_SOURCE.replace('-> int:', '-> float:').encode('utf-8')

    _loader(path).source_to_code(superseded, str(path))

    interface = registered(str(path.resolve()))
    on_disk = path.stat()
    assert interface is not None
    assert interface.exports['halve'].ret == INT, 'the superseded bytes were published'
    assert (interface.mtime_ns, interface.size) == (on_disk.st_mtime_ns, on_disk.st_size)
    # The fingerprint is now one a lookup may hand out, because it describes
    # the file the signatures were read from
    assert lookup(str(path), None, PIPELINE_DIGEST) is interface


def __test_bytes_with_no_file_behind_them_publish_no_fingerprint__(tmp_path):
    """A source that cannot be read alongside its stat gets a pairing nothing matches"""
    path = tmp_path / 'absent_mod.py'

    with _bytecode_writing_enabled():
        code = _loader(path).source_to_code(PYC_SOURCE, str(path))

    interface = registered(str(path))
    assert interface is not None, 'the transform itself still has to work'
    assert (interface.mtime_ns, interface.size) == NO_FINGERPRINT
    assert _baked_interface(code) is None, 'an interface baked under no fingerprint'

    # A file appearing under that name does not make the sentinel match, so
    # the entry is evicted rather than handed out
    path.write_text(PYC_SOURCE, encoding='utf-8')
    assert lookup(str(path), compile_interface, PIPELINE_DIGEST) is not interface


def __test_a_registered_interface_answers_without_a_file__(tmp_path):
    """The registry is the first answer, and it reads nothing"""
    interface = _interface(tmp_path, 'registry_mod', DIGEST_BASE)
    register(interface)

    def forbidden(*_args):
        raise AssertionError('the registry hit should not reach the analyser')

    assert lookup(interface.path, forbidden, PIPELINE_DIGEST) is interface
    assert registered(interface.path) is interface


class _LyingStat:
    """A stat describing no file on disk, for the preliminary-stat check.

    ``lookup`` takes one stat BEFORE the analyser reads a byte, so it can only
    ever answer "has this entry's file moved". Standing in for it with a pair
    no real file has is what proves nothing is CONSTRUCTED from it.
    """
    st_mtime_ns = -1
    st_size = -2


def __test_the_analysis_hands_back_the_fingerprint_it_read__(tmp_path):
    """A tree comes back with the pairing its own bytes were read under"""
    path = _module(tmp_path, 'analyse_pair_mod', PYC_SOURCE)

    analysed = analyse_module(str(path))
    read = stable_source(path)

    assert analysed is not None and read is not None
    assert analysed[2] == read[1]
    assert source_digest(read[0]) == source_digest(path.read_bytes())


def __test_the_pyc_publishes_the_fingerprint_it_was_built_from__(tmp_path, monkeypatch):
    """The .pyc matched one version's bytes; the fingerprint has to be theirs"""
    path = _write_compiled(tmp_path, 'pyc_pair_mod', PYC_SOURCE)
    on_disk = path.stat()
    module_interface._registry.clear()
    monkeypatch.setattr(module_interface, '_stat', lambda _path: _LyingStat())

    with _transforms(monkeypatch) as seen:
        interface = lookup(str(path), compile_interface, PIPELINE_DIGEST)

    assert seen == [], 'the .pyc was not read'
    assert interface is not None
    assert (interface.mtime_ns, interface.size) == (on_disk.st_mtime_ns, on_disk.st_size)


def __test_the_transform_publishes_the_fingerprint_of_the_bytes_it_parsed__(
        tmp_path, monkeypatch):
    """Same for a module with no .pyc: the signatures and the stat are one read's"""
    path = _module(tmp_path, 'analyse_lookup_mod', PYC_SOURCE)
    on_disk = path.stat()
    monkeypatch.setattr(module_interface, '_stat', lambda _path: _LyingStat())

    interface = lookup(str(path), compile_interface, PIPELINE_DIGEST)

    assert interface is not None, 'the transform was not reached'
    assert (interface.mtime_ns, interface.size) == (on_disk.st_mtime_ns, on_disk.st_size)


def __test_a_stale_pyc_falls_back_to_a_transform__(tmp_path, monkeypatch):
    """A .pyc whose source moved on is ignored, not trusted"""
    path = _write_compiled(tmp_path, 'stale_mod', PYC_SOURCE)
    module_interface._registry.clear()
    path.write_text(PYC_SOURCE.replace('-> int:', '-> float:'), encoding='utf-8')

    with _transforms(monkeypatch) as seen:
        interface = lookup(str(path), compile_interface, PIPELINE_DIGEST)

    assert seen == [str(path.resolve())]
    assert interface is not None
    assert interface.exports['halve'].ret == FLOAT


def __test_a_changed_source_evicts_the_registry_entry__(tmp_path):
    """A registry entry answers for the file it was derived from, and no other"""
    # Without the eviction the stale entry would answer forever, and
    # ``dep_record`` would then pair the file's FRESH stat with the OLD digest
    # -- a state that never existed, which the cheap stat check believes.
    path = _module(tmp_path, 'evict_mod', PYC_SOURCE)
    first = lookup(str(path), compile_interface, PIPELINE_DIGEST)
    assert first is not None and first.exports['halve'].ret == INT

    path.write_text(PYC_SOURCE.replace('-> int:', '-> float:'), encoding='utf-8')
    second = lookup(str(path), compile_interface, PIPELINE_DIGEST)

    assert second is not None
    assert second.exports['halve'].ret == FLOAT
    assert second.digest != first.digest
    assert registered(str(path)) is second


def __test_the_dependency_record_is_the_interfaces_own_fingerprint__(tmp_path):
    """The record pairs the digest with the stat that digest was derived from"""
    path = _module(tmp_path, 'fingerprint_mod', PYC_SOURCE)
    interface = _interface(tmp_path, 'fingerprint_mod', PYC_SOURCE)
    before = path.stat()

    changed = PYC_SOURCE.replace('-> int:', '-> float:')
    path.write_text(changed, encoding='utf-8')
    record = module_interface.dep_record(interface)

    assert (record.mtime_ns, record.size) == (before.st_mtime_ns, before.st_size)
    assert record.size != path.stat().st_size
    assert record.digest == interface.digest


# --- the interface's own dependencies --------------------------------------
#
# An export can be INFERRED from a third module: annotated parameters and no
# return annotation take the return from whatever the body calls. Its module's
# source then says nothing about a signature that moved, so the interface has
# to carry the closure it was derived under and a reader has to re-check it.


CHAIN_LEAF = '''"""
@pyne
"""


def cval(x: int) -> {ret}:
    return x{tail}
'''

CHAIN_MIDDLE = '''"""
@pyne
"""
from chain_leaf import cval


def bval(x: int):
    return cval(x)
'''


def __test_the_interface_carries_its_own_dependency_closure__(tmp_path, monkeypatch):
    """What a module was derived from travels with what it publishes"""
    monkeypatch.syspath_prepend(tmp_path)
    _write_compiled(tmp_path, 'chain_leaf', CHAIN_LEAF.format(ret='float', tail=' + 0.5'))
    middle = _write_compiled(tmp_path, 'chain_middle', CHAIN_MIDDLE)
    leaf = str((tmp_path / 'chain_leaf.py').resolve())

    interface = registered(str(middle.resolve()))
    assert interface is not None
    assert interface.exports['bval'].ret == FLOAT
    assert list(interface.deps) == [leaf]

    # The .pyc carries the same closure, which a later process reads back
    module_interface._registry.clear()
    read = lookup(str(middle), compile_interface, PIPELINE_DIGEST)
    assert read is not None
    assert list(read.deps) == [leaf]


def __test_a_pyc_with_a_stale_dependency_is_not_accepted__(tmp_path, monkeypatch):
    """The middle module's own bytes are untouched; its published return is not"""
    # Its own module names: a finder that still remembers another test's
    # directory would resolve the import there and never see the edit
    monkeypatch.syspath_prepend(tmp_path)
    leaf = _write_compiled(tmp_path, 'stale_leaf', CHAIN_LEAF.format(ret='float', tail=' + 0.5'))
    middle = _write_compiled(tmp_path, 'stale_middle',
                             CHAIN_MIDDLE.replace('chain_leaf', 'stale_leaf'))
    before = middle.read_bytes()

    leaf.write_text(CHAIN_LEAF.format(ret='int', tail=' * 2'), encoding='utf-8')
    module_interface._registry.clear()

    with _bytecode_writing_enabled(), _transforms(monkeypatch) as seen:
        interface = lookup(str(middle), compile_interface, PIPELINE_DIGEST)

    assert middle.read_bytes() == before, 'the middle module was not touched'
    assert interface is not None
    assert interface.exports['bval'].ret == INT, 'the stale .pyc was believed'
    assert str(middle.resolve()) in seen, 'the middle module was not transformed again'


REGISTRY_LEAF = '''"""
@pyne
"""


def rval(x: int) -> {ret}:
    return x{tail}
'''

REGISTRY_MIDDLE = '''"""
@pyne
"""
from registry_leaf import rval


def rmid(x: int):
    return rval(x)
'''

REGISTRY_TOP = '''"""
@pyne
"""
from registry_middle import rmid


def rtop(x: int):
    return rmid(x)
'''


def __test_a_registry_hit_revalidates_its_closure__(tmp_path, monkeypatch):
    """The middle module's own bytes never move; the return it INFERRED does"""
    # Its own fingerprint answers for its own source and nothing else. A
    # registry entry handed out on that check alone would keep publishing a
    # return type the leaf stopped having, for the rest of the process.
    monkeypatch.syspath_prepend(tmp_path)
    leaf = _write_compiled(tmp_path, 'registry_leaf',
                           REGISTRY_LEAF.format(ret='float', tail=' + 0.5'))
    middle = _write_compiled(tmp_path, 'registry_middle', REGISTRY_MIDDLE)
    stale = registered(str(middle.resolve()))
    assert stale is not None and stale.exports['rmid'].ret == FLOAT
    before = middle.read_bytes()

    leaf.write_text(REGISTRY_LEAF.format(ret='int', tail=' * 2'), encoding='utf-8')
    fresh = lookup(str(middle), compile_interface, PIPELINE_DIGEST)

    assert middle.read_bytes() == before, 'the middle module was not touched'
    assert fresh is not None
    assert fresh is not stale, 'the registry answered from its own fingerprint alone'
    assert fresh.exports['rmid'].ret == INT
    assert fresh.digest != stale.digest

    # And a module transformed NOW records the interface that is true now
    top = _module(tmp_path, 'registry_top', REGISTRY_TOP)
    _compile(top)
    dependent = registered(str(top.resolve()))
    assert dependent is not None
    assert dependent.deps[str(middle.resolve())].digest == fresh.digest


def __test_a_dependency_cycle_in_the_closure_terminates__(tmp_path, monkeypatch):
    """A module under validation is not current, which is what ends the recursion"""
    monkeypatch.syspath_prepend(tmp_path)
    first = _module(tmp_path, 'cyc_first', '''"""
@pyne
"""
from cyc_second import beta


def alpha(x: int) -> int:
    return beta(x)
''')
    second = _module(tmp_path, 'cyc_second', '''"""
@pyne
"""
from cyc_first import alpha


def beta(x: int) -> int:
    return x


def gamma(x: int) -> int:
    return alpha(x)
''')
    with _bytecode_writing_enabled():
        _loader(first).get_code(first.stem)
    # The isolation pass imports the callee's module, so the second module is
    # compiled in its own right and names the first one back: a real cycle
    first_interface = registered(str(first.resolve()))
    second_interface = registered(str(second.resolve()))
    assert first_interface is not None and second_interface is not None
    assert list(first_interface.deps) == [str(second.resolve())]
    assert list(second_interface.deps) == [str(first.resolve())]

    # Both files move without their CONTENT moving, which is the shape that
    # recurses: no stat short-circuit can answer, so each one's validation
    # reaches the other's
    for path in (first, second):
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns + 10 ** 9, stat.st_mtime_ns + 10 ** 9))
    module_interface._registry.clear()

    interface = lookup(str(first), compile_interface, PIPELINE_DIGEST)

    assert interface is not None
    assert interface.exports['alpha'].ret == INT


def __test_a_module_being_analysed_answers_nothing__(tmp_path):
    """The guard that makes an import cycle terminate instead of recursing"""
    path = _module(tmp_path, 'cycle_mod', DIGEST_BASE)
    key = str(path.resolve())
    module_interface._analysing.add(key)

    def forbidden(*_args):
        raise AssertionError('a module being analysed must not be analysed again')

    try:
        assert lookup(key, forbidden, PIPELINE_DIGEST) is None
    finally:
        module_interface._analysing.discard(key)


# --- the pipeline digest --------------------------------------------------


def __test_the_pipeline_digest_is_the_public_face_of_the_hash__():
    """Stored transformed code carries it to notice a pipeline it was not built by"""
    assert len(PIPELINE_DIGEST) == 16
    int(PIPELINE_DIGEST, 16)  # raises if it is not hex
