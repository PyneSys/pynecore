"""
Every use of the broker store's shared connection holds the store lock

The run thread and the broker event-loop thread share one sqlite connection. A
use outside ``BrokerStore._lock`` reads another thread's uncommitted rows, and a
close under a statement another thread steps crashes the interpreter. Such a race
shows once in many runs, so the rule is checked on the source of ``storage.py``.
"""
import ast
import inspect

import pytest

from pynecore.core.broker import storage

#: What holds the lock for the body of a ``with`` statement.
_LOCKING_CALLS = {'transaction', 'immediate_transaction', 'read_lock'}
#: Before the constructor returns, no other thread knows the store.
_SINGLE_THREADED = {'__init__', '_configure_pragmas'}
#: A method named like this runs under its caller's lock.
_CALLED_LOCKED = '_inside_tx'


def _takes_lock(node: ast.With) -> bool:
    for item in node.items:
        expr = item.context_expr
        if isinstance(expr, ast.Attribute) and expr.attr == '_lock':
            return True
        if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                and expr.func.attr in _LOCKING_CALLS):
            return True
    return False


def _is_cursor(node: ast.expr | None) -> bool:
    """An ``execute`` call whose rows nobody fetched yet."""
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in ('execute', 'executemany'))


class _LockCheck(ast.NodeVisitor):
    """Collects the uses of the shared connection that do not hold the lock."""

    def __init__(self) -> None:
        self.problems: list[str] = []
        self._function = '<module>'
        self._locked = False

    def _report(self, node: ast.expr | ast.stmt, what: str) -> None:
        self.problems.append(f"line {node.lineno}, {self._function}: {what}")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        outer = self._function, self._locked
        self._function = node.name
        self._locked = (self._locked or node.name in _SINGLE_THREADED
                        or node.name.endswith(_CALLED_LOCKED))
        self.generic_visit(node)
        self._cursors_read_after_the_lock(node)
        self._function, self._locked = outer

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item)
        outer, self._locked = self._locked, self._locked or _takes_lock(node)
        for statement in node.body:
            self.visit(statement)
        self._locked = outer

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == '_conn' and not self._locked:
            self._report(node, "uses the connection without the lock")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (isinstance(node.func, ast.Attribute) and node.func.attr.endswith(_CALLED_LOCKED)
                and not self._locked):
            self._report(node, f"calls {node.func.attr} without the lock")
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if _is_cursor(node.value):
            self._report(node, "returns a cursor: its rows are read without the lock")
        self.generic_visit(node)

    def _cursors_read_after_the_lock(self, function: ast.FunctionDef) -> None:
        for block in ast.walk(function):
            if not isinstance(block, ast.With) or not _takes_lock(block):
                continue
            cursors = {target.id for node in ast.walk(block)
                       if isinstance(node, ast.Assign) and _is_cursor(node.value)
                       for target in node.targets if isinstance(target, ast.Name)}
            for node in ast.walk(function):
                if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                        and node.id in cursors and node.lineno > (block.end_lineno or 0)):
                    self._report(node, f"reads cursor {node.id!r} after the lock is released")


def _unlocked_uses(source: str) -> list[str]:
    check = _LockCheck()
    check.visit(ast.parse(source))
    return check.problems


def __test_every_use_of_the_shared_connection_holds_the_lock__():
    """No method of the store touches the shared connection outside the store lock."""
    source = inspect.getsource(storage)
    assert source.count('._conn.execute(') > 50, "the check looks at the wrong attribute"
    problems = _unlocked_uses(source)
    assert not problems, "\n".join(problems)


_READ = "rows = self._conn.execute('SELECT 1')"


@pytest.mark.parametrize("body, found", [
    pytest.param(f"def read(self):\n    {_READ}.fetchall()", 1, id="bare_read"),
    pytest.param("def close(self):\n    with self._lock:\n        locks = 1\n"
                 "    self._conn.close()", 1, id="close_after_the_lock"),
    pytest.param("def purge(self):\n    self._purge_inside_tx()", 1, id="helper_without_the_lock"),
    pytest.param(f"def read(self):\n    with self._lock:\n        {_READ}\n    return list(rows)",
                 1, id="cursor_read_after_the_lock"),
    pytest.param("def read(self):\n    with self.read_lock() as conn:\n"
                 "        return conn.execute('SELECT 1')", 1, id="returned_cursor"),
    pytest.param(f"def read(self):\n    with self.other() as conn:\n        {_READ}.fetchall()",
                 1, id="with_that_takes_no_lock"),
    pytest.param(f"def read(self):\n    with self._lock:\n        {_READ}.fetchall()\n"
                 "    return rows", 0, id="fetched_under_the_lock"),
    pytest.param("def purge(self):\n    with self._store.transaction():\n"
                 "        self._purge_inside_tx()", 0, id="helper_under_the_lock"),
    pytest.param(f"def _purge_inside_tx(self):\n    {_READ}.fetchall()", 0, id="locked_helper"),
])
def __test_the_lock_check_finds_what_it_looks_for__(body, found):
    """The check reports each way to use the connection without the lock, and nothing else."""
    assert len(_unlocked_uses(body)) == found
