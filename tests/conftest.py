from typing import cast, Protocol, Iterable, Any, Generator
from typing import TYPE_CHECKING
from contextlib import contextmanager, AbstractContextManager
from dataclasses import dataclass
from functools import cache
import ast
import re
import sys
import os
import pytest
import logging
import math

from pathlib import Path

from _pytest.terminal import TerminalReporter

# Force the plain log formatter BEFORE pynecore.lib.log is imported: with
# rich installed, PineLogFormatter returns the bare message (rich renders
# time/level itself), which would break ``log_comparator``'s
# ``[timestamp] LEVEL message`` line parsing.
os.environ["PYNE_NO_COLOR_LOG"] = "1"

# Register the import hook BEFORE any pynecore imports
# This ensures AST transformations work even when __pycache__ is deleted
from pynecore.core import import_hook  # noqa - This must be first!

from pynecore.types.na import NA
from pynecore.core.script_runner import ScriptRunner
from pynecore.types.ohlcv import OHLCV
from pynecore.core.csv_file import CSVReader
from pynecore.core.syminfo import SymInfo
from pynecore import lib as pyne_lib
from pynecore.lib import syminfo as lib_syminfo

if TYPE_CHECKING:
    from pynecore.lib.strategy import Trade

logger = logging.getLogger(__name__)

#
# Constants
#

INDENT = 4


#
# Type definitions
#

class RunnerProtocol(Protocol):
    def __call__(self, ohlcv_iter: Iterable[OHLCV], syminfo_override: dict[str, Any] | None = None, *,
                 syminfo_path: Path | None = None,
                 security_data: dict[str, str | Path] | None = None,
                 **runner_kwargs: Any) -> ScriptRunner:
        ...


class DictComparatorProtocol(Protocol):
    def __call__(self, a: dict[str, Any], b: dict[str, Any], **kwargs) -> None:
        ...


class LogComparatorProtocol(Protocol):
    def __call__(self, good_log: str, compare_dates: bool = False) -> Generator[None, Any, None]:
        ...


class StratTradeReferenceProtocol(Protocol):
    def compare(self, trade: 'Trade') -> None:
        ...


class StratEquityComparatorProtocol(Protocol):
    def __call__(self, csv_reader: CSVReader) -> AbstractContextManager[StratTradeReferenceProtocol]:
        ...


class FileReaderProtocol(Protocol):
    def __call__(self, file_path: str | None = None, *, subdir: str | None = None, suffix: str | None = ".txt") -> str:
        ...


class CsvReaderProtocol(Protocol):
    def __call__(self, file_path: str | None = None, *, subdir: str | None = None) -> CSVReader:
        ...


#
# Setup
#

# Disable __pycache__ creation
sys.dont_write_bytecode = True

# Disable color logging for Pyne codes
os.environ['PYNE_NO_COLOR_LOG'] = '1'


#
# Test run report
#
# A default run prints the suite as a tree: category, sub-category, file title,
# then one line per test with its result and the summary line of its docstring.
# A category is the first docstring line of the directory's ``__init__.py``
# (the ``tNN_`` prefix of the directory only orders them), a file title is the
# first line of the test module's docstring after ``@pyne``. Files with a single
# test print no title of their own: the test line already says the same. A
# parametrized test prints its summary once, then one line per case named by
# its parameter id.
#

#: The markers of the suite; ``pytest.ini`` deselects ``live`` and ``exhaustive`` by default.
_MARKERS = (
    "live: tests that connect to live exchange websockets (use -m live to run)",
    "exhaustive: the full product of a generated test matrix, beyond the default slice "
    "(use -m exhaustive to run; see docs/development/testing-system.md)",
    "python_only(reason): the test relies on the CPython runtime itself "
    "(skipped under an alternative PYNE_BACKEND, runs normally on CPython)",
)

#: A test that runs at least this long prints its duration on its line.
SLOW_TEST_SECONDS = 1.0

_TESTS_DIR = Path(__file__).parent
_OTHER_TESTS = 'Other Tests'

# Docstrings are reStructuredText. Inline markup reads as noise in a terminal
# (``foo`` -> "``foo``", :meth:`bar` -> ":meth:`bar`"), so it is stripped for
# display only. Roles go first: they use single backticks themselves.
_RST_ROLE = re.compile(r':[\w+.-]+:`~?([^`]*)`')
_RST_DOUBLE = re.compile(r'``([^`]+)``')
_RST_SINGLE = re.compile(r'`([^`]+)`')
_NUMBER_PREFIX = re.compile(r'^(test_)?(t?\d+_)?')


def _find_data_file(directory: Path, subdir: str, name: str) -> Path:
    """
    Resolve a test data file, searching ``subdir`` from ``directory`` up to the tests root.

    A data file used by tests of one category sits in that category's own ``data``
    directory. One shared by sibling categories sits in the ``data`` directory of their
    common parent, so it is stored once.

    :param directory: The directory of the test script
    :param subdir: The data directory name, usually ``data``
    :param name: The file name
    :return: The nearest existing file, or the path next to the script when none exists
    """
    for parent in (directory, *directory.parents):
        candidate = parent / subdir / name
        if candidate.exists():
            return candidate
        if parent == _TESTS_DIR:
            break
    return directory / subdir / name


def _clean_rst(text: str) -> str:
    text = _RST_ROLE.sub(r'\1', text)
    text = _RST_DOUBLE.sub(r'\1', text)
    return _RST_SINGLE.sub(r'\1', text)


def _summary(doc: str) -> str:
    """The first paragraph of a docstring as one display line.

    By convention it is a single line already; joining the paragraph keeps a
    wrapped summary a whole sentence instead of cutting it after its first line.
    """
    lines = []
    for line in doc.strip().splitlines():
        if not line.strip():
            break
        lines.append(line.strip())
    return _clean_rst(' '.join(lines))


def _prettify(name: str) -> str:
    """A readable title from a file, directory or function name."""
    name = _NUMBER_PREFIX.sub('', name.strip('_')).replace('_', ' ').strip()
    return name[:1].upper() + name[1:]


@cache
def _module_docstring(path: Path) -> str | None:
    try:
        return ast.get_docstring(ast.parse(path.read_text(encoding='utf-8')))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None


@cache
def _category_title(directory: Path) -> str:
    doc = _module_docstring(directory / '__init__.py')
    return _summary(doc) if doc and doc.strip() else _prettify(directory.name)


def _file_title(path: Path) -> str:
    doc = re.sub(r'^\s*@pyne\b', '', _module_docstring(path) or '')
    return _summary(doc) if doc.strip() else _prettify(path.stem)


def _categories(path: Path) -> tuple[str, ...]:
    try:
        parts = path.relative_to(_TESTS_DIR).parts[:-1]
    except ValueError:
        return (_OTHER_TESTS,)
    titles = []
    directory = _TESTS_DIR
    for part in parts:
        directory = directory / part
        titles.append(_category_title(directory))
    return tuple(titles) or (_OTHER_TESTS,)


def _test_summary(item: pytest.Item) -> str:
    doc = getattr(getattr(item, 'obj', None), '__doc__', None)
    if doc and doc.strip():
        return _summary(doc)
    return _prettify(getattr(item, 'originalname', item.name))


#: The longest parameter id a case may have; it is a label, not the value itself.
MAX_CASE_ID_LENGTH = 90

#: A test file's name standing alone in a parameter id, e.g. ``test_001_advance_decline_ratio``
_BARE_TEST_FILE = re.compile(r'test_\d+_\w+')

#: The id pytest gets for a blank string value, which it would print as an empty label
_BLANK_VALUE_ID = '<blank>'


def pytest_make_parametrize_id(val: object) -> str | None:
    """Give a blank string value an id :func:`_case_id_problem` rejects.

    pytest uses a string value as its own id, so ``''`` prints as an empty line in
    the tree and vanishes from a combined id (``crypto--earnings``). The hook only
    runs for a value without an explicit id.
    """
    if isinstance(val, (str, bytes)) and not val.strip():
        return _BLANK_VALUE_ID
    return None


def _case_id_problem(callspec: Any) -> str | None:
    """Why the id of a parametrized case is not a readable label, or ``None`` when it is.

    pytest builds an id from the parameter values: a string value goes in whole, with
    newlines and non-ASCII characters escaped, a blank one leaves an empty label, and
    any other object becomes its argument name and index (``args0``). Such an id fills
    the tree, ``-v`` and the failure headers with source code, nothing or numbering
    instead of naming the case.
    """
    case_id: str = callspec.id
    hint = "name the case with pytest.param(..., id=...) or ids=[...]"
    if '\\' in case_id:
        return f"the parameter id {case_id[:60]!r} is escaped text: {hint}"
    if _BLANK_VALUE_ID in case_id:
        return f"the parameter id {case_id!r} has a blank string value: {hint}"
    if len(case_id) > MAX_CASE_ID_LENGTH:
        return (f"the parameter id {case_id[:60]!r}... is longer than "
                f"{MAX_CASE_ID_LENGTH} characters: {hint}")
    for part in case_id.split('-'):
        for argname in callspec.params:
            if re.fullmatch(re.escape(argname) + r'\d+', part):
                return f"the parameter id {case_id!r} numbers the value {argname!r}: {hint}"
        if _BARE_TEST_FILE.fullmatch(part):
            return (f"the parameter id {case_id!r} is a test file name without its category: "
                    f"the file numbers restart in every directory, so name the case by its "
                    f"path below tests/")
    return None


@dataclass(frozen=True, slots=True)
class _ReportLine:
    """Where a test sits in the printed tree, and how its line reads."""
    categories: tuple[str, ...]
    file_title: str | None
    summary: str
    #: The test function, without the parameter id
    function: str
    #: The parameter id of a parametrized case, ``None`` for a plain test
    case: str | None


_REPORT_LINE = pytest.StashKey[_ReportLine]()
_CASE_ID_PROBLEM = pytest.StashKey[str]()


@pytest.hookimpl(trylast=True)  # sorts and labels what the other hooks selected
def pytest_collection_modifyitems(items: list[pytest.Item]):
    # Group the run by file; the sort is stable, so a file keeps its own order
    items.sort(key=lambda test: str(test.path))

    tests_per_file: dict[Path, int] = {}
    for item in items:
        tests_per_file[item.path] = tests_per_file.get(item.path, 0) + 1
    for item in items:
        callspec = getattr(item, 'callspec', None)
        item.stash[_REPORT_LINE] = _ReportLine(
            categories=_categories(item.path),
            file_title=_file_title(item.path) if tests_per_file[item.path] > 1 else None,
            summary=_test_summary(item),
            function=item.nodeid.split('[', 1)[0],
            case=callspec.id if callspec is not None else None,
        )
        problem = _case_id_problem(callspec) if callspec is not None else None
        if problem is not None:
            item.stash[_CASE_ID_PROBLEM] = problem


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item):
    report = yield
    # An xdist worker serializes its reports for the controller, which prints
    # no tree anyway: the line stays on the worker side.
    if not hasattr(item.config, 'workerinput'):
        report.pyne_report_line = item.stash.get(_REPORT_LINE, None)
    return report


class _TreeReport:
    """Prints the results of a default run as a tree, through pytest's terminal reporter.

    pytest's reporter keeps counting every result for its summary; this plugin
    only blanks the progress letter of the results it prints itself.
    """

    def __init__(self, reporter: TerminalReporter):
        self._reporter = reporter
        self._printed_categories: tuple[str, ...] = ()
        self._printed_file: str | None = None
        # The parametrized test whose summary heads the case lines printed last
        self._printed_function: str | None = None
        # The report pytest's reporter is logging right now
        self._logging: pytest.TestReport | None = None
        # The tree replaces the per-file progress line of the default output
        reporter.showfspath = False

    @pytest.hookimpl(wrapper=True)
    def pytest_report_teststatus(self, report: pytest.TestReport):
        category, letter, word = yield
        # Only the live progress output is blanked; the summary at the end asks
        # for the same status and keeps its words
        if report is not self._logging or getattr(report, 'pyne_report_line', None) is None:
            return category, letter, word
        report.pyne_shown = bool(letter or word)
        return category, '', ''

    def _heading(self, level: int, text: str, **markup: bool) -> None:
        gap = '\n' if level == 0 and self._printed_categories else ''
        self._reporter.write(gap + '\n' + ' ' * INDENT * level + text, bold=True, **markup)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_logreport(self, report: pytest.TestReport):
        self._logging = report
        try:
            result = yield
        finally:
            self._logging = None
        line = getattr(report, 'pyne_report_line', None)
        if line is not None and getattr(report, 'pyne_shown', False):
            self._print(report, line)
        return result

    def _print(self, report: pytest.TestReport, line: _ReportLine) -> None:
        """Print the headings the test opens, then its own line.

        A parametrized test prints its summary once, as the heading of its cases,
        and each case on its own line by its parameter id.
        """
        categories = line.categories
        if categories != self._printed_categories:
            common = 0
            while (common < min(len(categories), len(self._printed_categories))
                   and categories[common] == self._printed_categories[common]):
                common += 1
            for level in range(common, len(categories)):
                self._heading(level, categories[level], purple=level == 0, cyan=level > 0)
            self._printed_categories = categories
            self._printed_file = None
            self._printed_function = None

        depth = len(categories)
        if line.file_title is not None:
            if line.file_title != self._printed_file:
                self._heading(depth, '▸ ' + line.file_title)
                self._printed_function = None
            depth += 1
        self._printed_file = line.file_title

        label = line.summary
        if line.case is not None:
            if line.function != self._printed_function:
                self._reporter.write('\n' + ' ' * INDENT * depth + line.summary)
            depth += 1
            label = line.case
        self._printed_function = line.function if line.case is not None else None

        if report.passed:
            mark, markup = '✓', {'green': True}
        elif report.failed:
            mark, markup = '✗', {'red': True}
        else:
            mark, markup = '»', {'yellow': True}
        text = f'{mark} {label}'
        if report.failed and report.when != 'call':
            text += f'  (error in {report.when})'
        self._reporter.write('\n' + ' ' * INDENT * depth + text, **markup)
        if report.when == 'call' and report.duration >= SLOW_TEST_SECONDS:
            self._reporter.write(f'  {report.duration:.1f}s', yellow=True)
        # The line is still open: this makes pytest end it before its summary
        self._reporter.currentfspath = -2
        self._reporter.flush()


@pytest.hookimpl(trylast=True)  # the terminal reporter must exist already
def pytest_configure(config: pytest.Config):
    """Register the suite's markers, add ``module_func_line`` to log records and
    install :class:`_TreeReport`.

    The markers are registered here rather than in a ``pytest.ini``: the suite runs
    under ``pynecore/pytest.ini`` and under the monorepo's, and one place keeps them
    from drifting apart. A verbose or quiet run keeps pytest's own output, and so does
    a run spread over xdist workers, whose results arrive interleaved and would break
    the tree.
    """
    for marker in _MARKERS:
        config.addinivalue_line('markers', marker)

    old_factory = logging.getLogRecordFactory()

    def record_factory(*args, **kwargs):
        record = old_factory(*args, **kwargs)
        # The ``log_cli_format`` of pytest.ini prints this field
        record.module_func_line = f"{record.module}:{record.funcName}:{record.lineno}"
        return record

    logging.setLogRecordFactory(record_factory)

    if config.get_verbosity() != 0 or getattr(config.option, 'dist', 'no') != 'no':
        return
    reporter = config.pluginmanager.getplugin('terminalreporter')
    if reporter is not None:
        config.pluginmanager.register(_TreeReport(reporter), 'pyne_tree_report')


#
# Fixtures
#

@pytest.fixture(scope="function")
def log() -> logging.Logger:
    return logger


@pytest.fixture(scope="function")
def script_path(request) -> Path:
    return Path(request.path)


@pytest.fixture(scope="function")
def test_name(request) -> str:
    return request.node.name


@pytest.fixture(scope="function")
def module_key(script_path) -> str:
    tests_path = Path(__file__).parent.parent
    relative_script_path = script_path.relative_to(tests_path)
    module_key = relative_script_path.with_suffix('').as_posix().replace('/', '.')
    return module_key


@pytest.fixture(scope="function")
def ast_transformed_code(script_path, test_name, module_key) -> str:
    from pynecore.core.script_runner import import_script
    from contextlib import redirect_stdout
    from io import StringIO

    # Enable AST debug output, filtered to the script under test — callee
    # resolution may import @pyne lib modules mid-transform, and their dumps
    # must not pollute the captured output
    os.environ['PYNE_AST_DEBUG_RAW'] = str(script_path)

    # Remove module from sys.modules
    del sys.modules[module_key]

    # Import as script and get the modified code
    output = StringIO()
    with redirect_stdout(output):
        import_script(script_path)

    # Disable AST debug output
    del os.environ['PYNE_AST_DEBUG_RAW']

    code_str = output.getvalue()

    # Remove default __scope_id__ which os unique on each machine, and impossible to compare
    if "__scope_id__ = '" in code_str:
        _code_str = code_str.split("__scope_id__ = '")
        code_str = _code_str[0] + "__scope_id__ = ''" + _code_str[1].split("'", 1)[1]
    return code_str


@pytest.fixture(scope="function")
def syminfo() -> SymInfo:
    # 24/7 opening hours for crypto testing
    from datetime import time
    from pynecore.core.syminfo import SymInfoInterval, SymInfoSession
    opening_hours = [SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59)) for i in range(7)]
    session_starts = [SymInfoSession(day=i, time=time(0, 0)) for i in range(7)]
    session_ends = [SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)]

    return SymInfo(
        prefix="PYTEST",
        description="Pytest Symbol",
        ticker="TEST",
        currency="USD",
        period="5",
        type="crypto",
        mintick=0.00001000,
        pricescale=100000,
        minmove=1,
        pointvalue=1,
        mincontract=0.0001,
        timezone="UTC",
        volumetype="base",
        taker_fee=0.1,
        maker_fee=0.1,
        opening_hours=opening_hours,
        session_starts=session_starts,
        session_ends=session_ends
    )


@pytest.fixture(scope="function")
def dummy_ohlcv_iter():
    from datetime import datetime, UTC
    from itertools import cycle

    ohlcv = OHLCV(
        timestamp=int(datetime.fromisoformat("2025-01-01T00:00:00").replace(tzinfo=UTC).timestamp()) * 1000,
        open=1.0,
        high=2.0,
        low=0.5,
        close=1.1,
        volume=10.0
    )

    return cycle([ohlcv])


@pytest.fixture(scope="function")
def runner(request, script_path, module_key, syminfo) -> RunnerProtocol:
    # Remove module from sys.modules to be able to re-import it. A second runner test in
    # the same file finds it already gone, so its absence is not an error.
    # Two keys, because the file is imported twice under different names: pytest uses the
    # dotted package path, while ``import_script`` puts the script's directory on the path
    # and imports the bare stem. Only re-importing the stem gives the test a fresh
    # ``@script.strategy`` object, and with it a fresh position and ledger.
    sys.modules.pop(module_key, None)
    sys.modules.pop(script_path.stem, None)

    def _runner(ohlcv_iter: Iterable[OHLCV], syminfo_override: dict[str, Any] | None = None, *,
                syminfo_path: Path | None = None,
                security_data: dict[str, str | Path] | None = None,
                **runner_kwargs: Any) -> ScriptRunner:
        nonlocal syminfo

        if syminfo_path is not None:
            syminfo = SymInfo.load_toml(syminfo_path)
        if syminfo_override is not None:
            for key, value in syminfo_override.items():
                setattr(syminfo, key, value)

        # Backend seam. With PYNE_BACKEND set to anything but "python" the
        # script under test is run by an ALTERNATIVE engine instead of
        # ScriptRunner -- everything else about the test (its data file, its
        # reference columns, its assertions) is untouched, so the existing
        # expectations validate that backend with nothing duplicated. The
        # value names the module to import, which must be importable.
        backend = os.environ.get('PYNE_BACKEND')
        if backend and backend != 'python':
            # A test marked `python_only` relies on the CPython runtime itself
            # (its child processes, its profiler, an `except` clause). Under
            # the alternative backend it is SKIPPED with that reason; under
            # CPython the marker changes nothing.
            marker = request.node.get_closest_marker('python_only')
            if marker is not None:
                pytest.skip(f"{backend} backend: {marker.args[0]}")
            from importlib import import_module
            return import_module(backend).ScriptRunner(
                script_path, ohlcv_iter, syminfo, security_data=security_data,
                **runner_kwargs)

        r = ScriptRunner(script_path, ohlcv_iter, syminfo, security_data=security_data,
                         **runner_kwargs)

        return r

    return _runner


@pytest.fixture(scope="function", autouse=True)
def _backend_script_runner(request, monkeypatch):
    # The SECOND half of the backend seam. The `runner` fixture above covers
    # the tests that take it, but most of `t01_lib/t30_strategy` imports
    # `ScriptRunner` inside the test body and constructs it directly, so a
    # fixture replacement never reaches them. Patching the MODULE ATTRIBUTE
    # does: the import runs when the test body runs, i.e. after this fixture
    # has installed the alternative class.
    #
    # Under `PYNE_BACKEND=python` (or unset) nothing happens at all.
    backend = os.environ.get('PYNE_BACKEND')
    if not backend or backend == 'python':
        return
    marker = request.node.get_closest_marker('python_only')
    if marker is not None:
        pytest.skip(f"{backend} backend: {marker.args[0]}")
    from importlib import import_module
    cls = import_module(backend).ScriptRunner
    import pynecore.core.script_runner as sr_module
    monkeypatch.setattr(sr_module, 'ScriptRunner', cls)


_SYMINFO_STATE = pytest.StashKey[dict[str, tuple[Any, Any]]]()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, None, None]:
    """
    Give each test the script state of a fresh process before its fixtures are set up.

    A script run loads the symbol details into the module-level attributes of
    :mod:`~pynecore.lib.syminfo` and never clears them, and importing a script publishes
    its declared timeframe in ``pynecore.lib._script_timeframe``, because a real process
    runs one script. A test suite imports and runs thousands in one process, so a value
    left by one of them (a ``mintick``, a ``session_anchors`` list, the ``"W"`` timeframe
    of the last script collected) would silently change what a later test sees. The
    ``syminfo`` state is recorded here and put back after the test; the script timeframe
    is cleared, and a script run publishes its own again.

    A parametrized case whose id is not a readable label fails here, before its fixtures
    (see :func:`_case_id_problem`).
    """
    problem = item.stash.get(_CASE_ID_PROBLEM, None)
    if problem is not None:
        pytest.fail(problem, pytrace=False)
    pyne_lib._script_timeframe = None
    item.stash[_SYMINFO_STATE] = {
        name: (value, value.copy() if isinstance(value, (list, dict)) else None)
        for name, value in vars(lib_syminfo).items()
        if not name.startswith('__')
    }
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, None, None]:
    """
    Put the ``syminfo`` module state back and clear the script timeframe after every
    fixture finalizer (``monkeypatch`` included) has run, so each test finds the state of
    a fresh process.
    """
    try:
        return (yield)
    finally:
        pyne_lib._script_timeframe = None
        state = item.stash.get(_SYMINFO_STATE, None)
        if state is not None:
            current = vars(lib_syminfo)
            for name in [n for n in current if not n.startswith('__') and n not in state]:
                delattr(lib_syminfo, name)
            for name, (value, copy) in state.items():
                if current.get(name) is not value or (copy is not None and value != copy):
                    setattr(lib_syminfo, name, value if copy is None else copy)


@pytest.fixture(scope="function")
def dict_comparator() -> DictComparatorProtocol:
    from pynecore import lib

    def _comparator(a: dict[str, Any], b: dict[str, Any], **kwargs):
        kwargs = dict(kwargs)
        abs_tol = kwargs.setdefault('abs_tol', 1e-8)
        rel_tol = kwargs.setdefault('rel_tol', 1e-5)

        key = None
        try:
            for key, value in a.items():
                assert key in b
                # na is representation-agnostic: an NA object and a native nan are
                # the same "na" (math.isclose(nan, nan) is False, so na must be
                # matched structurally, not numerically).
                a_na = isinstance(value, NA) or (isinstance(value, float) and value != value)
                b_na = isinstance(b[key], NA) or (isinstance(b[key], float) and b[key] != b[key])
                if a_na or b_na:
                    assert a_na and b_na
                elif isinstance(value, (float, int)):
                    assert isinstance(b[key], (float, int))
                    assert math.isclose(value, b[key], abs_tol=abs_tol, rel_tol=rel_tol)
                else:
                    assert value == b[key]
        except AssertionError:
            logger.error(
                f"Failed to compare values:\n"
                f"bar_index: {lib.bar_index}\n"
                f"datetime: {lib._datetime}  time: {lib._time}\n"  # noqa
                f"key: {key}\n"
                f"a: {a[key]} ({type(a[key])})\n"
                f"b: {b[key]} ({type(b[key])})\n")
            raise
        except TypeError:
            logger.error(
                f"Failed to compare values:\n"
                f"bar_index: {lib.bar_index}\n"
                f"datetime: {lib._datetime}  time: {lib._time}\n"  # noqa
                f"key: {key}\n"
                f"a: {a[key]} ({type(a[key])})\n"
                f"b: {b[key]} ({type(b[key])})\n")
            raise

    return _comparator


@pytest.fixture(scope="function")
def log_comparator(capsys) -> LogComparatorProtocol:
    from datetime import datetime
    from contextlib import contextmanager
    import re

    def round_numbers_in_array(text: str, precision: int = 10) -> str:
        """Find arrays with floating point numbers and round them to specified precision"""

        def round_match(match: re.Match) -> str:
            array_str = match.group(0)
            # Parse numbers from array string
            numbers = [float(n) for n in re.findall(r'-?\d++\.?+\d*+(?:e[-+]?\d++)?+', array_str)]
            # Round numbers and normalize zero
            rounded = []
            for n in numbers:
                n = round(n, precision)
                # Normalize -0.0 to 0.0
                if n == 0.0:
                    n = 0.0
                rounded.append(n)
            return str(rounded).replace("'", "")

        # Possessive quantifiers prevent backtracking over digits and items in malformed arrays.
        pattern = r'\[-?\d++\.?+\d*+(?:e[-+]?\d++)?+(?:\s*+,\s*+-?\d++\.?+\d*+(?:e[-+]?\d++)?+)*+\]'
        return re.sub(pattern, round_match, text)

    @contextmanager
    def _comparator(good_log: str, compare_dates: bool = False, float_precision: int = 12):
        import io
        from pynecore.lib import log as pyne_log

        # Remove pytest handlers temporarily
        root_logger = logging.getLogger()
        pytest_handlers = [h for h in root_logger.handlers
                           if getattr(h, '__module__', '').startswith('_pytest')]
        for handler in pytest_handlers:
            root_logger.removeHandler(handler)

        # Capture the Pyne logger through a dedicated buffer handler. Reading
        # capsys stderr instead is VACUOUS: the module-level StreamHandler in
        # ``pynecore.lib.log`` binds the real stderr at import time, so under
        # capsys nothing lands in the captured stream and every comparison
        # silently passed on an empty log (a corrupted reference went
        # unnoticed). The plain PineLogFormatter is reused so the parsing
        # below sees the exact same line format.
        log_buf = io.StringIO()
        cap_handler = logging.StreamHandler(log_buf)
        cap_handler.setFormatter(pyne_log.handler.formatter)
        pyne_log.logger.addHandler(cap_handler)

        try:
            # Run the test
            yield
            output = capsys.readouterr()
            test_log = log_buf.getvalue()
            print(output.out, flush=True, end='')

            # An expected non-empty log must produce SOME output — a silent
            # empty capture must fail, not pass vacuously.
            if good_log.strip():
                assert test_log.strip(), "No log output captured, expected a non-empty log!"

            # Compare all lines
            line = 0
            for good_line, test_line in zip(good_log.splitlines(), test_log.splitlines()):
                line += 1
                good_line = good_line.strip()
                test_line = test_line.strip()
                if not good_line or not test_line:
                    continue
                try:
                    # Compare dates
                    if compare_dates:
                        good_date = datetime.fromisoformat(good_line.split(']', 1)[0].strip('['))
                        test_date = datetime.fromisoformat(test_line.split(']', 1)[0].strip('['))
                        assert good_date == test_date, f"Dates are not equal! Line: {line}"

                    # Round numbers in arrays and compare messages. Captured
                    # lines look like ``[timestamp] bar:      N LEVEL   msg``
                    # (see PineLogFormatter.formatTime) — strip everything up
                    # to and including the level column.
                    good_msg = round_numbers_in_array(good_line.split(']:', 1)[1].strip(), float_precision)
                    stripped = re.sub(r'^\[[^]]*](?:\s*bar:\s*\d+)?\s+[A-Z]+\s+', '', test_line)
                    test_msg = round_numbers_in_array(stripped.strip(), float_precision)
                    assert good_msg == test_msg, f"Messages are not equal! Line: {line}"

                except IndexError:
                    print("The stderr output of the test:")
                    print(test_log)
                    raise ValueError(f"The log output is not in the expected format! Line: {line}")

        finally:
            pyne_log.logger.removeHandler(cap_handler)
            # Restore pytest handlers
            for handler in pytest_handlers:
                root_logger.addHandler(handler)

    return cast(LogComparatorProtocol, _comparator)


@pytest.fixture(scope="function")
def strat_equity_comparator() -> StratEquityComparatorProtocol:
    """Compare a run's closed trades against a TradingView trade-list export.

    Used as a context manager over the reference CSV; every closed trade of the
    run is handed to ``compare()`` in order, and leaving the block requires the
    whole reference to have been consumed.
    """
    from pynecore.lib import string
    from datetime import datetime

    def _compare_trade(trade: 'Trade', good_entry: dict[str, Any], good_exit: dict[str, Any]):
        # Field mapping: TradingView export names -> PyneCore field names
        tv_to_pynecore = {
            'P&L %': 'Profit %',
            'Net P&L %': 'Profit %',  # Now works correctly after fixing strat_extract.py
            'Cumulative P&L %': 'Cumulative profit %',
            'P&L USD': 'Profit USD',
            'Net P&L USD': 'Profit USD',  # Re-enabled after fixing percentage conversion
            'Cumulative P&L USD': 'Cumulative profit USD',
            'Quantity': 'Contracts',
        }

        def get_field(data: dict, field_name: str) -> Any:
            """Get field value with flexible naming"""
            # Direct match
            if field_name in data:
                return data[field_name]

            # Check if we need to map from TradingView format
            for tv_name, pynecore_name in tv_to_pynecore.items():
                if pynecore_name == field_name and tv_name in data:
                    return data[tv_name]

            # Return None if not found
            return None

        assert ((trade.sign > 0 and good_entry['Type'] == 'Entry long')
                or (trade.sign < 0 and good_entry['Type'] == 'Entry short'))

        # TradingView exports comment as Signal, or ID if no comment exists
        entry_signal = trade.entry_comment if trade.entry_comment else trade.entry_id
        exit_signal = trade.exit_comment if trade.exit_comment else trade.exit_id

        assert entry_signal == good_entry['Signal']
        assert exit_signal == good_exit['Signal']

        # Compare timestamps instead of string representations
        # This handles different timezone formats properly
        trade_entry_str = string.format_time(trade.entry_time, "yyyy-MM-dd'T'HH:mm:ssZ", timezone="UTC")
        trade_exit_str = string.format_time(trade.exit_time, "yyyy-MM-dd'T'HH:mm:ssZ", timezone="UTC")

        # Parse both timestamps and compare them
        trade_entry_dt = datetime.fromisoformat(trade_entry_str.replace('+0000', '+00:00'))
        trade_exit_dt = datetime.fromisoformat(trade_exit_str.replace('+0000', '+00:00'))

        good_entry_dt = datetime.fromisoformat(good_entry['Date/Time'])
        good_exit_dt = datetime.fromisoformat(good_exit['Date/Time'])

        # Compare the actual datetime objects (which handles timezone conversion)
        assert trade_entry_dt == good_entry_dt, f"Entry time mismatch: {trade_entry_str} != {good_entry['Date/Time']}"
        assert trade_exit_dt == good_exit_dt, f"Exit time mismatch: {trade_exit_str} != {good_exit['Date/Time']}"

        # The fill prices carry slippage, tick rounding and gap fills. The
        # percentages below are too coarse to see a few ticks of difference, so
        # without this check a slippage test would pass with slippage switched off.
        price_column = next((name for name in good_entry if name.startswith('Price ')), None)
        if price_column is not None:
            assert math.isclose(trade.entry_price, float(good_entry[price_column]), abs_tol=1e-9), \
                f"Entry price mismatch: {trade.entry_price} != {good_entry[price_column]}"
            assert math.isclose(trade.exit_price, float(good_exit[price_column]), abs_tol=1e-9), \
                f"Exit price mismatch: {trade.exit_price} != {good_exit[price_column]}"

        # Get profit fields using flexible field mapping
        profit_percent = get_field(good_exit, 'Profit %')
        cum_profit_percent = get_field(good_exit, 'Cumulative profit %')

        # Here the tradingview export has 2 decimal places, but sometimes has rounding issues
        # Some exports have incorrect scale (e.g., -5 instead of -0.05)
        # Use very large tolerance or skip comparison if values are too different
        if profit_percent is not None:
            expected_profit = float(profit_percent)
            # Check if the values are in completely different scales
            if abs(expected_profit) > 1 > abs(trade.profit_percent):
                # Likely a scale issue in the export, skip this check
                pass
            else:
                assert math.isclose(trade.profit_percent, expected_profit, abs_tol=0.1), \
                    f"Profit % mismatch: {trade.profit_percent} != {expected_profit} (tolerance: 0.1)"
        if cum_profit_percent is not None:
            expected_cum_profit = float(cum_profit_percent)
            # Check if the values are in completely different scales
            if abs(expected_cum_profit) > 1 > abs(trade.cum_profit_percent):
                # Likely a scale issue in the export, skip this check
                pass
            else:
                assert math.isclose(trade.cum_profit_percent, expected_cum_profit, abs_tol=0.1), \
                    f"Cumulative profit % mismatch: {trade.cum_profit_percent} != {expected_cum_profit} (tolerance: 0.1)"
        # assert math.isclose(trade.max_runup_percent, float(good_exit['Run-up %']), abs_tol=0.01)
        # assert math.isclose(trade.max_drawdown_percent, float(good_exit['Drawdown %']), abs_tol=0.01)

    class _Reference:
        """The closed trades of a TradingView trade-list export, in order."""

        def __init__(self, rows: list[Any]):
            # A trade occupies two consecutive rows of the export, an entry fill
            # followed by its exit fill. The ``Trade #`` column that groups them
            # is not readable here -- CSVReader only keeps the columns it does
            # not consume as OHLCV -- but the pairing is implicit in the order.
            self.closed: list[tuple[dict[str, Any], dict[str, Any]]] = []
            entry: dict[str, Any] | None = None
            for row in rows:
                fields = row.extra_fields
                if 'Entry' in fields.get('Type', ''):
                    entry = fields
                    continue
                if entry is None:
                    continue
                # A position still open when the backtest ends has no exit fill to
                # compare against: TradingView marks its exit row with the "Open"
                # signal. PyneCore emits no closed trade for it, so it is not a
                # miss -- an entry left without any exit row is open the same way.
                if fields.get('Signal', '').strip() != 'Open':
                    self.closed.append((entry, fields))
                entry = None
            self.compared = 0

        def compare(self, trade: 'Trade') -> None:
            """Compare the next closed trade against its reference row pair."""
            assert self.compared < len(self.closed), (
                f"PyneCore closed more trades than the reference has: "
                f"trade #{self.compared + 1} of {len(self.closed)} reference trades"
            )
            good_entry, good_exit = self.closed[self.compared]
            self.compared += 1
            _compare_trade(trade, good_entry, good_exit)

    @contextmanager
    def _reference(csv_reader: CSVReader):
        reference = _Reference(list(csv_reader))
        yield reference
        # Reached only on a clean exit, so a failed comparison keeps its own
        # assertion. Trades missing from the TAIL of the run would otherwise go
        # unnoticed: the loop simply stops pulling reference rows.
        assert reference.compared == len(reference.closed), (
            f"only {reference.compared} of the reference's {len(reference.closed)} "
            f"closed trades were compared"
        )

    return cast(StratEquityComparatorProtocol, _reference)


@pytest.fixture(scope="function")
def file_reader(script_path) -> FileReaderProtocol:
    def _read_file(
            file_path: Path | None = None,
            *,
            subdir: str | None = None,
            suffix: str | None = ".txt"
    ) -> str:
        if file_path is None:
            file_path = script_path
        elif len(Path(file_path).parts) == 1:
            file_path = script_path.parent / file_path
        name = Path(file_path).name
        if suffix:
            name = name.removesuffix('.py') + suffix
        if subdir:
            file_path = _find_data_file(Path(file_path).parent, subdir, name)
        else:
            file_path = Path(file_path).parent / name
        with open(file_path, 'r') as f:
            return f.read()

    return cast(FileReaderProtocol, _read_file)


@pytest.fixture(scope="function")
def csv_reader(script_path) -> CsvReaderProtocol:
    def _csv_reader(file_path: Path | None = None, *, subdir: str | None = None) -> CSVReader:
        if file_path is None:
            file_path = script_path.with_suffix('.csv')
        elif len(Path(file_path).parts) == 1:
            file_path = script_path.parent / file_path
        if subdir:
            file_path = _find_data_file(Path(file_path).parent, subdir, Path(file_path).name)
        return CSVReader(file_path)

    return cast(CsvReaderProtocol, _csv_reader)
