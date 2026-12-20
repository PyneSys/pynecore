"""
Where an imported module's source lives, found without executing the module.

Shared by the type pass, which reads an imported module's interface, and the
call-site isolation, which routes a call into it; a leaf, so neither depends on
the other for it.
"""
import importlib.util
from importlib.machinery import PathFinder
from pathlib import Path

__all__ = ['module_spec_origin', 'module_found', 'package_member']


def module_spec_origin(dotted: str) -> str | None:
    """
    The source file a dotted module name resolves to, found without executing anything.

    ``find_spec`` of a dotted name imports -- runs -- every package on the way to
    it. Only the top-level name goes through ``find_spec`` here, which runs nothing
    for a name without a parent; every further segment is looked up in the search
    locations of the package before it, where the import would look for it.

    :param dotted: Dotted module name
    :return: Its ``.py`` source path, or None when it is not a readable Python module
    """
    head, *rest = dotted.split('.')
    try:
        spec = importlib.util.find_spec(head)
        for segment in rest:
            if spec is None or spec.submodule_search_locations is None:
                return None
            spec = PathFinder.find_spec(segment, list(spec.submodule_search_locations))
    except Exception:  # noqa: any resolution failure means "not a module here"
        return None
    if spec is not None and spec.origin and spec.origin.endswith('.py'):
        return spec.origin
    return None


def module_found(dotted: str) -> bool:
    """
    Whether an import of a dotted module name finds a module of any kind, found
    without executing anything.

    The search is the one ``module_spec_origin`` makes, and so is the answer it
    reads, only the kind of module does not matter: a ``.py`` source, a package,
    a namespace package (a directory without an ``__init__.py``) and a compiled
    extension are all found. The name is not found when its first segment has no
    spec, a later one has none in the search locations of the package before it,
    or the segment before it is no package -- where the import itself raises
    ``ModuleNotFoundError``. A finder that fails answers nothing about the module,
    which counts as found.

    :param dotted: Dotted module name
    :return: False when the import finds no module of that name, True otherwise
    """
    head, *rest = dotted.split('.')
    try:
        spec = importlib.util.find_spec(head)
        for segment in rest:
            if spec is None or spec.submodule_search_locations is None:
                return False
            spec = PathFinder.find_spec(segment, list(spec.submodule_search_locations))
    except Exception:  # noqa: a finder that fails proves nothing missing
        return True
    return spec is not None


def package_member(directory: Path, dotted: str) -> str | None:
    """
    The source of a module below a package directory, found without importing.

    The candidates are tried in the import hook's order, ``name.py`` before
    ``name/__init__.py``.

    :param directory: The package directory the name is relative to
    :param dotted: Dotted module name below it; empty for the package itself
    :return: Its source path, or None when there is no such file
    """
    if dotted:
        target = directory.joinpath(*dotted.split('.'))
        candidates = (target.parent / f'{target.name}.py', target / '__init__.py')
    else:
        candidates = (directory / '__init__.py',)
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None
