"""
Conventions of the test tree: category headings, file numbering and test docstrings.

The tree reporter prints a category heading per directory, a title per file and the
first docstring paragraph per test, so these are part of the suite's output. The rules
are described in ``docs/development/writing-tests.md``.
"""
import ast
import re
from pathlib import Path

_TESTS = Path(__file__).resolve().parents[1]
_SKIPPED_DIRS = {'data', '__pycache__'}
_CATEGORY_DIR = re.compile(r't\d{2}_[a-z0-9_]+')
_TEST_FILE = re.compile(r'test_(\d{3})_[a-z0-9_+]+\.py')


def _category_dirs() -> list[Path]:
    """Every directory of the tree that is a category (not a data or cache directory)."""
    return sorted(path for path in _TESTS.rglob('*') if path.is_dir()
                  and not _SKIPPED_DIRS.intersection(path.relative_to(_TESTS).parts))


def _test_files() -> list[Path]:
    return sorted(path for directory in [_TESTS, *_category_dirs()]
                  for path in directory.glob('test_*.py'))


def _title(docstring: str | None) -> str:
    """The first paragraph of a module docstring, a leading ``@pyne`` marker left out."""
    text = re.sub(r'^\s*@pyne\b[^\n]*', '', docstring or '').strip()
    return text.split('\n\n', 1)[0].strip()


def _relative(path: Path) -> str:
    return str(path.relative_to(_TESTS))


def __test_every_category_has_a_heading__():
    """Every category directory is named ``tNN_<topic>`` and has an ``__init__.py`` heading."""
    problems = []
    for directory in _category_dirs():
        if not _CATEGORY_DIR.fullmatch(directory.name):
            problems.append(f"{_relative(directory)}: not named tNN_<topic>")
            continue
        init = directory / '__init__.py'
        heading = ast.get_docstring(ast.parse(init.read_text())) if init.exists() else None
        if not heading or not heading.strip():
            problems.append(f"{_relative(directory)}: no __init__.py docstring heading")
    assert not problems, "\n".join(problems)


def __test_test_files_are_numbered_once_per_directory__():
    """Every test file is ``test_NNN_<topic>.py`` and no number repeats within a directory."""
    problems = []
    seen: dict[tuple[Path, str], Path] = {}
    for path in _test_files():
        if path.parent == _TESTS:
            problems.append(f"{_relative(path)}: test files belong in a category directory")
        match = _TEST_FILE.fullmatch(path.name)
        if match is None:
            problems.append(f"{_relative(path)}: not named test_NNN_<topic>.py")
            continue
        other = seen.setdefault((path.parent, match.group(1)), path)
        if other is not path:
            problems.append(f"{_relative(path)}: number {match.group(1)} is taken by {other.name}")
    assert not problems, "\n".join(problems)


def __test_every_test_file_has_a_one_line_title__():
    """Every test file's module docstring starts with a one-line title (after ``@pyne``)."""
    problems = []
    for path in _test_files():
        title = _title(ast.get_docstring(ast.parse(path.read_text()), clean=False))
        if not title:
            problems.append(f"{_relative(path)}: no title")
        elif '\n' in title:
            problems.append(f"{_relative(path)}: the title is wrapped")
    assert not problems, f"{len(problems)} file(s):\n" + "\n".join(problems[:60])


def __test_every_test_states_what_it_guards_in_one_line__():
    """Every test function has a docstring whose first paragraph is a single line."""
    problems = []
    for path in _test_files():
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            name = node.name
            if not (name.startswith('__test_') and name.endswith('__')) \
                    or name.startswith('__test_helper'):
                continue
            docstring = ast.get_docstring(node)
            if not docstring:
                problems.append(f"{_relative(path)}::{name}: no docstring")
            elif '\n' in docstring.split('\n\n', 1)[0].strip():
                problems.append(f"{_relative(path)}::{name}: the summary is wrapped")
    assert not problems, f"{len(problems)} test(s):\n" + "\n".join(problems[:60])
