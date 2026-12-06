"""
Cached bytecode is invalidated by the interfaces it depends on, through the whole closure.
"""
import sys
from contextlib import contextmanager
from pathlib import Path

from pynecore.core.import_hook import PyneLoader, _baked_deps, _cache_from_source
from pynecore.transformers import module_interface


@contextmanager
def _bytecode_writing_enabled():
    """Temporarily allow ``.pyc`` writing (the test suite disables it globally)."""
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = False
    try:
        yield
    finally:
        sys.dont_write_bytecode = saved


# --- dependency-aware invalidation ----------------------------------------
#
# A module's types are a function of its own source AND of the interfaces it
# imports, so CPython's mtime/size check on the source alone cannot tell that a
# cached .pyc has gone wrong. Every transformed module therefore carries the
# state of its dependencies in a folded ``__pyne_type_deps__`` constant, which
# ``get_code`` re-checks before it accepts the cache.


@contextmanager
def _registry_dropped():
    """Forget every interface the transforms inside published, once they are done."""
    try:
        yield
    finally:
        module_interface._registry.clear()
        module_interface._analysing.clear()


def _dependency_pair(tmp_path: Path, ret: str = "int") -> tuple[Path, Path]:
    """Write a dependency and a dependent that imports it, and hand back both paths."""
    lib = tmp_path / "dep_lib.py"
    lib.write_text(f'"""\n@pyne\n"""\n\n\ndef area(width: int) -> {ret}:\n    return width * 2\n')
    app = tmp_path / "dep_app.py"
    app.write_text('"""\n@pyne\n"""\nfrom dep_lib import area\n\nSIZE: int = 3\n')
    return lib, app


def _build_dependent(app: Path, lib: Path, monkeypatch) -> tuple[str, float]:
    """Transform the dependent once and report its baked digest and cache mtime."""
    monkeypatch.syspath_prepend(lib.parent)
    with _registry_dropped(), _bytecode_writing_enabled():
        code = PyneLoader(app.stem, str(app)).get_code(app.stem)
    records = _baked_deps(code)
    assert len(records) == 1, "the dependency record was not baked into the module"
    assert records[0].path == str(lib.resolve())
    return records[0].digest, _cache_from_source(app).stat().st_mtime_ns


@contextmanager
def _counted(monkeypatch, app: Path):
    """Count the dependency transforms and the retransforms one load costs."""
    counts = {"dependency": 0, "transform": 0}
    real_transform = PyneLoader.source_to_code

    def transform(self, data, path, fullname=None, *, _optimize: int = -1):
        counts["transform" if Path(path).resolve() == app.resolve() else "dependency"] += 1
        return real_transform(self, data, path, fullname, _optimize=_optimize)

    monkeypatch.setattr(PyneLoader, "source_to_code", transform)
    yield counts


def _reload(app: Path, monkeypatch) -> tuple[dict, tuple]:
    """Load the dependent again from a cold registry, as a new process would."""
    # The registry answers for this process only; a fresh process starts empty,
    # which is the situation the invalidation exists for.
    module_interface._registry.clear()
    with _registry_dropped(), _counted(monkeypatch, app) as counts:
        with _bytecode_writing_enabled():
            code = PyneLoader(app.stem, str(app)).get_code(app.stem)
    return counts, _baked_deps(code)


def __test_untouched_dependency_costs_one_stat__(tmp_path, monkeypatch):
    """A dependency whose file did not move is accepted without any analysis"""
    lib, app = _dependency_pair(tmp_path)
    digest, mtime = _build_dependent(app, lib, monkeypatch)

    counts, records = _reload(app, monkeypatch)

    assert counts["dependency"] == 0, "an untouched dependency must not be transformed"
    assert counts["transform"] == 0, "valid bytecode was needlessly retransformed"
    assert _cache_from_source(app).stat().st_mtime_ns == mtime
    assert records[0].digest == digest


def __test_edited_dependency_body_keeps_the_cache__(tmp_path, monkeypatch):
    """A body edit moves the file but not the interface, so the cache stands"""
    lib, app = _dependency_pair(tmp_path)
    digest, mtime = _build_dependent(app, lib, monkeypatch)

    lib.write_text('"""\n@pyne\n"""\n\n\ndef area(width: int) -> int:\n'
                   '    doubled: int = width * 2\n    return doubled\n')

    counts, records = _reload(app, monkeypatch)

    assert counts["dependency"] == 1, "the moved file has to be transformed exactly once"
    assert counts["transform"] == 0, "an unchanged interface must not invalidate the cache"
    assert _cache_from_source(app).stat().st_mtime_ns == mtime
    assert records[0].digest == digest


def __test_changed_dependency_signature_drops_the_cache__(tmp_path, monkeypatch):
    """A return-type change is exactly what the dependent has to be rebuilt for"""
    lib, app = _dependency_pair(tmp_path)
    digest, _ = _build_dependent(app, lib, monkeypatch)
    pyc = _cache_from_source(app)

    lib.write_text('"""\n@pyne\n"""\n\n\ndef area(width: int) -> float:\n    return width * 2\n')

    counts, records = _reload(app, monkeypatch)

    assert counts["transform"] >= 1, "the stale bytecode was not retransformed"
    assert records[0].digest != digest, "the rebuilt module kept the old dependency digest"
    assert pyc.exists(), "invalidation must refresh the cache, not delete the cache dir"


def __test_missing_dependency_drops_the_cache__(tmp_path, monkeypatch):
    """A dependency that is gone cannot answer for itself, so nothing is assumed"""
    lib, app = _dependency_pair(tmp_path)
    _build_dependent(app, lib, monkeypatch)
    lib.unlink()

    counts, records = _reload(app, monkeypatch)

    assert counts["transform"] >= 1, "a vanished dependency must force a retransform"
    assert records == (), "there is no dependency left to record"


def _real_pair(tmp_path: Path, ret: str = "int") -> tuple[Path, Path]:
    """Write a dependency and a dependent that really imports it."""
    lib = tmp_path / "xm_real_lib.py"
    lib.write_text(f'"""\n@pyne\n"""\n\n\ndef area(width: int) -> {ret}:\n    return width * 2\n')
    app = tmp_path / "xm_real_app.py"
    app.write_text('"""\n@pyne\n"""\nfrom xm_real_lib import area\n\nSIZE = area(3)\n')
    return lib, app


def _load(app: Path):
    """Load the dependent from a cold registry, as a new process would."""
    module_interface._registry.clear()
    module_interface._analysing.clear()
    with _bytecode_writing_enabled():
        return PyneLoader(app.stem, str(app)).get_code(app.stem)


def __test_the_inference_records_its_own_dependencies__(tmp_path, monkeypatch):
    """The cross-module resolution fills ``table.deps`` on its own, end to end"""
    monkeypatch.syspath_prepend(tmp_path)
    lib, app = _real_pair(tmp_path)

    records = _baked_deps(_load(app))
    digest = records[0].digest
    mtime = _cache_from_source(app).stat().st_mtime_ns
    assert [record.path for record in records] == [str(lib.resolve())]

    # A body edit moves the file but not the interface, so the cache stands
    lib.write_text('"""\n@pyne\n"""\n\n\ndef area(width: int) -> int:\n'
                   '    doubled: int = width * 2\n    return doubled\n')
    assert _baked_deps(_load(app))[0].digest == digest
    assert _cache_from_source(app).stat().st_mtime_ns == mtime

    # A return-type change is exactly what the dependent has to be rebuilt for
    lib.write_text('"""\n@pyne\n"""\n\n\ndef area(width: int) -> float:\n'
                   '    return width * 2.0\n')
    assert _baked_deps(_load(app))[0].digest != digest


# --- the transitive closure -----------------------------------------------
#
# An export can be INFERRED from a third module: annotated parameters and no
# return annotation take the return from whatever the body calls. The middle
# module's own source then says nothing about a signature that moved, and its
# stat short-circuit would keep answering "unchanged" forever -- so the
# dependent has to remember the whole closure, not just the modules it names.


def _chain(tmp_path: Path, prefix: str, ret: str = "float",
           tail: str = " + 0.5") -> tuple[Path, Path, Path]:
    """Write an app -> middle -> leaf chain whose middle return is inferred."""
    leaf = tmp_path / f"{prefix}_leaf.py"
    leaf.write_text(f'''"""
@pyne
"""


def cval(x: int) -> {ret}:
    return x{tail}
''')
    middle = tmp_path / f"{prefix}_mid.py"
    middle.write_text(f'''"""
@pyne
"""
from {prefix}_leaf import cval


def bval(x: int):
    return cval(x)
''')
    app = tmp_path / f"{prefix}_app.py"
    app.write_text(f'''"""
@pyne
"""
from {prefix}_mid import bval

SIZE = bval(3)
''')
    return leaf, middle, app


def __test_the_dependent_remembers_the_whole_chain__(tmp_path, monkeypatch):
    """A module two hops away is a dependency like any other"""
    monkeypatch.syspath_prepend(tmp_path)
    leaf, middle, app = _chain(tmp_path, "xm_chain_all")

    records = _baked_deps(_load(app))

    assert sorted(record.path for record in records) == \
        sorted([str(leaf.resolve()), str(middle.resolve())])


def __test_a_changed_leaf_signature_drops_the_cache__(tmp_path, monkeypatch):
    """The middle module's file never moves, and its published return still does"""
    monkeypatch.syspath_prepend(tmp_path)
    leaf, middle, app = _chain(tmp_path, "xm_chain_sig")
    before = _baked_deps(_load(app))
    middle_bytes = middle.read_bytes()
    leaf_digest = {record.path: record.digest for record in before}[str(leaf.resolve())]

    leaf.write_text(leaf.read_text().replace("-> float:", "-> int:").replace(" + 0.5", " * 2"))
    records = _baked_deps(_load(app))

    assert middle.read_bytes() == middle_bytes, "the middle module was not touched"
    digests = {record.path: record.digest for record in records}
    assert digests[str(leaf.resolve())] != leaf_digest, "the stale bytecode was kept"


def __test_an_edited_leaf_body_keeps_the_cache__(tmp_path, monkeypatch):
    """A body edit two hops away moves no signature, so nothing is rebuilt"""
    monkeypatch.syspath_prepend(tmp_path)
    leaf, _middle, app = _chain(tmp_path, "xm_chain_body")
    before = {record.path: record.digest for record in _baked_deps(_load(app))}
    mtime = _cache_from_source(app).stat().st_mtime_ns

    leaf.write_text(leaf.read_text().replace(
        "    return x + 0.5", "    doubled: float = x + 0.5\n    return doubled"))
    records = _baked_deps(_load(app))

    assert {record.path: record.digest for record in records} == before
    assert _cache_from_source(app).stat().st_mtime_ns == mtime
