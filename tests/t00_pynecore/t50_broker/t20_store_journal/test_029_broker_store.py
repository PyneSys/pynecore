"""
Standalone unit tests for the unified SQLite-based ``BrokerStore``.

These tests assume nothing about ``OrderSyncEngine`` or plugin
integration — only the storage layer in isolation. End-to-end
(sync_engine + storage) scenarios live under
``test_031_broker_store_sync_engine.py``.
"""
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import (
    BrokerStore,
    EnvelopeRecord,
    FillReceipt,
    HEARTBEAT_INTERVAL_MS,
    OrderRow,
    PendingRecord,
    PURGE_INTERVAL_MS,
    RETENTION_DAYS,
    RunContext,
    TransactionRollbackError,
)
from pynecore.core.broker.store_helpers import STATE_CONFIRMED


PLUGIN = "Capital.com"
SCRIPT_SOURCE = "// stub source for run_tag derivation\n"
BAR_TS = 1_700_000_000_000
DAY_MS = 86_400_000


def _make_identity(
        *, strategy_id: str = "ema_cross",
        symbol: str = "EURUSD",
        timeframe: str = "60",
        account_id: str = "capitalcom-demo-1234567",
        label: str | None = None,
) -> RunIdentity:
    return RunIdentity(
        strategy_id=strategy_id, symbol=symbol, timeframe=timeframe,
        account_id=account_id, label=label,
    )


def _open_run(store: BrokerStore, **overrides) -> RunContext:
    return store.open_run(
        _make_identity(**overrides),
        script_source=SCRIPT_SOURCE,
        script_path="strategies/ema_cross.py",
    )


# === Migration + PRAGMA ===================================================


def __test_migrations_applied_on_fresh_db__(tmp_path: Path) -> None:
    """First open creates the schema and adds a ``_migrations`` row."""
    path = tmp_path / "broker.sqlite"
    with BrokerStore(path, plugin_name=PLUGIN):
        pass

    # Inspect with raw sqlite3 — independent of BrokerStore.
    conn = sqlite3.connect(str(path))
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        assert version >= 1

        rows = conn.execute(
            "SELECT version, description FROM _migrations ORDER BY version"
        ).fetchall()
        assert rows, "the migrations table must hold at least one row"
        assert rows[0][0] == 1

        # Schema check: every main table exists.
        tables = {
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        expected = {
            '_migrations', 'runs', 'envelopes', 'pending_verifications',
            'orders', 'order_refs', 'events',
        }
        assert expected.issubset(tables)

        # The ``live_runs`` VIEW is also created.
        views = {
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='view'"
            )
        }
        assert 'live_runs' in views
    finally:
        conn.close()


def __test_live_runs_view_heals_on_threshold_drift__(tmp_path: Path) -> None:
    """A ``live_runs`` VIEW carrying a stale threshold is recreated on open.

    The migration chain is append-only history, so a change to
    ``STALE_THRESHOLD_MS`` cannot reach existing DBs through it — the
    self-heal on open is what keeps the stored VIEW aligned with the
    running code.
    """
    path = tmp_path / "broker.sqlite"
    with BrokerStore(path, plugin_name=PLUGIN):
        pass

    def _view_sql() -> str:
        conn = sqlite3.connect(str(path))
        try:
            return conn.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE type='view' AND name='live_runs'"
            ).fetchone()[0]
        finally:
            conn.close()

    from pynecore.core.broker.storage import STALE_THRESHOLD_MS

    # Fresh DB: the VIEW already carries the current constant.
    assert f"- {STALE_THRESHOLD_MS}" in _view_sql()

    # Simulate a DB migrated under an older constant.
    conn = sqlite3.connect(str(path))
    try:
        with conn:
            conn.execute("DROP VIEW live_runs")
            conn.execute(
                "CREATE VIEW live_runs AS SELECT * FROM runs "
                "WHERE ended_ts_ms IS NULL "
                "AND last_heartbeat_ts_ms > ("
                "CAST(strftime('%s', 'now') AS INTEGER) * 1000 - 999)"
            )
    finally:
        conn.close()

    with BrokerStore(path, plugin_name=PLUGIN):
        pass
    healed = _view_sql()
    assert "- 999" not in healed
    assert f"- {STALE_THRESHOLD_MS}" in healed


def __test_migrations_idempotent_on_reopen__(tmp_path: Path) -> None:
    """The second open does not drop or duplicate the schema."""
    path = tmp_path / "broker.sqlite"
    with BrokerStore(path, plugin_name=PLUGIN):
        pass
    with BrokerStore(path, plugin_name=PLUGIN):
        pass

    conn = sqlite3.connect(str(path))
    try:
        rows = conn.execute("SELECT version FROM _migrations").fetchall()
        versions = sorted(r[0] for r in rows)
        # Each migration runs exactly once — no duplicates, and the
        # versions are strictly increasing.
        assert versions == sorted(set(versions))
        assert versions[0] == 1
        # Current schema cursor: the length of the _MIGRATIONS list.
        from pynecore.core.broker.storage import _MIGRATIONS
        assert versions == [v for v, _, _ in _MIGRATIONS]
    finally:
        conn.close()


def __test_migration_partial_failure_leaves_no_schema__(tmp_path: Path,
                                                        monkeypatch):
    """A migration failing midway rolls back entirely, leaving no schema behind.

    F9: a migration that fails midway must roll back entirely — no orphan tables, no
    advanced user_version that bricks the retry.
    """
    from pynecore.core.broker import storage as st

    fake = [
        (1, "base", (
            "CREATE TABLE _migrations (version INTEGER PRIMARY KEY, "
            "  applied_ts_ms INTEGER NOT NULL, description TEXT NOT NULL);"
            "CREATE TABLE m_a (x);"
        )),
        # Second statement re-creates m_b -> the script aborts midway.
        (2, "bad", "CREATE TABLE m_b (x); CREATE TABLE m_b (x);"),
    ]
    monkeypatch.setattr(st, "_MIGRATIONS", fake)
    conn = sqlite3.connect(tmp_path / "m.sqlite")  # default isolation_level=""
    conn.row_factory = sqlite3.Row
    with pytest.raises(sqlite3.OperationalError):
        st._apply_migrations(conn)
    # v1 committed atomically; v2 rolled back with nothing left behind.
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    assert conn.execute(
        "SELECT name FROM sqlite_master WHERE name = 'm_a'").fetchone()
    assert conn.execute(
        "SELECT name FROM sqlite_master WHERE name = 'm_b'").fetchone() is None
    conn.close()


def __test_wal_mode_enabled__(tmp_path: Path) -> None:
    """At start-up the DB must be in WAL mode — crash-safety + concurrent read."""
    path = tmp_path / "broker.sqlite"
    with BrokerStore(path, plugin_name=PLUGIN) as store:
        mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"


def __test_store_syncs_every_commit__(tmp_path: Path) -> None:
    """Every commit is synced: a host crash must not lose a persist-first row."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        assert store._conn.execute("PRAGMA synchronous").fetchone()[0] == 2


# === open_run lifecycle ===================================================


def __test_open_run_inserts_runs_row_and_returns_context__(tmp_path: Path) -> None:
    """``open_run`` inserts an active ``runs`` row and returns its ``RunContext``."""
    path = tmp_path / "broker.sqlite"
    with BrokerStore(path, plugin_name=PLUGIN) as store:
        ctx = _open_run(store)

        assert ctx.run_id == "ema_cross@capitalcom-demo-1234567:EURUSD:60"
        assert len(ctx.run_tag) == 4
        assert ctx.run_instance_id >= 1

        row = store._conn.execute(
            "SELECT * FROM runs WHERE run_instance_id = ?",
            (ctx.run_instance_id,),
        ).fetchone()
        assert row['run_id'] == ctx.run_id
        assert row['run_tag'] == ctx.run_tag
        assert row['ended_ts_ms'] is None
        assert row['plugin_name'] == PLUGIN


def __test_open_run_with_label_includes_suffix__(tmp_path: Path) -> None:
    """A run ``label`` appends a ``#label`` suffix to ``run_id`` and changes the ``run_tag``."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx_a = _open_run(store, label="a")
        assert ctx_a.run_id.endswith("#a")
        ctx_a.close()

        ctx_b = _open_run(store, label="b")
        assert ctx_b.run_id.endswith("#b")
        # Different label → different run_tag too (input set widened).
        assert ctx_a.run_tag != ctx_b.run_tag


def __test_open_run_collision_raises__(tmp_path: Path) -> None:
    """Same run_id active twice → RuntimeError on the second open_run."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        _open_run(store)
        with pytest.raises(RuntimeError, match="Active run_id already exists"):
            _open_run(store)


def __test_close_allows_reopen_with_same_run_id__(tmp_path: Path) -> None:
    """After a run is closed, the same run_id can be reopened (with a new run_instance_id)."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx1 = _open_run(store)
        ctx1.close()

        ctx2 = _open_run(store)
        assert ctx2.run_id == ctx1.run_id
        assert ctx2.run_instance_id != ctx1.run_instance_id

        # Both rows are kept historically — "show every run of this bot"
        # remains queryable.
        run_rows = store._conn.execute(
            "SELECT run_instance_id, ended_ts_ms FROM runs WHERE run_id = ? "
            "ORDER BY run_instance_id",
            (ctx1.run_id,),
        ).fetchall()
        assert len(run_rows) == 2
        assert run_rows[0]['ended_ts_ms'] is not None  # first one is closed
        assert run_rows[1]['ended_ts_ms'] is None      # second one is active


# === Stale-run cleanup ====================================================


def __test_stale_run_auto_cleaned_on_open_run__(tmp_path: Path) -> None:
    """SIGKILL simulation: last_heartbeat_ts_ms expires → open_run closes it."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx_crashed = _open_run(store)
        # Simulate the missing heartbeat by faking the value directly in the DB.
        fake_stale_hb = 1_000_000  # far in the past
        store._conn.execute(
            "UPDATE runs SET last_heartbeat_ts_ms = ? WHERE run_instance_id = ?",
            (fake_stale_hb, ctx_crashed.run_instance_id),
        )
        store._conn.commit()

        # Restart simulation: new open_run on the same run_id.
        ctx_new = _open_run(store)
        assert ctx_new.run_instance_id != ctx_crashed.run_instance_id

        # The old row is closed, the new one is alive.
        old = store._conn.execute(
            "SELECT ended_ts_ms FROM runs WHERE run_instance_id = ?",
            (ctx_crashed.run_instance_id,),
        ).fetchone()
        assert old['ended_ts_ms'] == fake_stale_hb

        # Cleanup event logged.
        ev = store._conn.execute(
            "SELECT kind, payload FROM events "
            "WHERE run_instance_id = ? AND kind = 'stale_run_cleaned'",
            (ctx_crashed.run_instance_id,),
        ).fetchone()
        assert ev is not None
        payload = json.loads(ev['payload'])
        assert payload['run_id'] == ctx_crashed.run_id
        assert payload['reason'] == 'heartbeat_expired'


# The holder opens the run the way a bot does, journals one live order, reports
# its run_instance_id and then blocks on stdin until the test kills it.
_RUN_HOLDER_SCRIPT = """
import sys
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import BrokerStore

store = BrokerStore(sys.argv[1], plugin_name=sys.argv[2])
ctx = store.open_run(
    RunIdentity(
        strategy_id="ema_cross", symbol="EURUSD", timeframe="60",
        account_id="capitalcom-demo-1234567", label=None,
    ),
    script_source=sys.argv[3],
)
ctx.upsert_order(
    "coid-held", symbol="EURUSD", side="buy", qty=1.0, state="submitted",
)
print(ctx.run_instance_id, flush=True)
sys.stdin.readline()
"""


def __test_open_run_takes_over_run_of_killed_process__(tmp_path: Path) -> None:
    """A killed owner's run is taken over at once; a live owner's run stays blocked.

    Power-loss scenario: the previous process died seconds ago, so its heartbeat
    is still fresh, yet its released owner lock proves it gone.
    """
    db = tmp_path / "broker.sqlite"
    with BrokerStore(db, plugin_name=PLUGIN):
        pass
    holder = subprocess.Popen(
        [sys.executable, "-c", _RUN_HOLDER_SCRIPT, str(db), PLUGIN, SCRIPT_SOURCE],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout is not None
        held_instance = int(holder.stdout.readline())

        with BrokerStore(db, plugin_name=PLUGIN) as store:
            with pytest.raises(RuntimeError, match="Active run_id already exists"):
                _open_run(store)
    finally:
        holder.kill()
        holder.wait()

    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        assert ctx.run_instance_id != held_instance

        old = store._conn.execute(
            "SELECT ended_ts_ms, last_heartbeat_ts_ms FROM runs WHERE run_instance_id = ?",
            (held_instance,),
        ).fetchone()
        assert old['ended_ts_ms'] == old['last_heartbeat_ts_ms']

        ev = store._conn.execute(
            "SELECT payload FROM events "
            "WHERE run_instance_id = ? AND kind = 'stale_run_cleaned'",
            (held_instance,),
        ).fetchone()
        assert ev is not None
        assert json.loads(ev['payload'])['reason'] == 'owner_process_gone'

        adopted = ctx.get_order("coid-held")
        assert adopted is not None
        assert adopted.state == "submitted"


def __test_open_run_keeps_live_row_its_lock_does_not_name__(tmp_path: Path) -> None:
    """A free owner lock proves only the instance its tag names gone.

    A live row whose instance never recorded itself in the tag (a process that
    could not take the lock) keeps blocking the run until its heartbeat expires.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx_live = _open_run(store)
        assert ctx_live._owner_lock is not None
        tag_path = ctx_live._owner_lock._tag_path
        store._release_owner_lock(ctx_live._owner_lock)
        tag_path.unlink()

        with pytest.raises(RuntimeError, match="Active run_id already exists"):
            _open_run(store)
        assert not store._owner_locks


def __test_close_releases_owner_lock__(tmp_path: Path) -> None:
    """A cleanly closed run hands its owner lock to the next instance."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx_first = _open_run(store)
        ctx_first.close()

        ctx_next = _open_run(store)
        assert ctx_next._owner_lock is not None
        assert ctx_next._owner_lock.held


_CLOSE_UNDER_READ_SCRIPT = """
import os, sys, threading
from pynecore.core.broker.storage import BrokerStore

for attempt in range(40):
    store = BrokerStore(os.path.join(sys.argv[1], f"b{attempt}.sqlite"), plugin_name="x")
    with store.transaction() as conn:
        conn.execute("CREATE TABLE t (a)")
        conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(2000)])
    reading = threading.Event()

    def read_until_closed() -> None:
        while True:
            try:
                with store.read_lock() as conn:
                    reading.set()
                    conn.execute("SELECT a FROM t").fetchall()
            except Exception:
                return

    reader = threading.Thread(target=read_until_closed)
    reader.start()
    reading.wait()
    store.close()
    reader.join(5.0)
print("closed", attempt + 1)
"""


def __test_closing_the_store_waits_for_a_read_on_another_thread__(tmp_path: Path) -> None:
    """Closing the store while another thread reads it never crashes the interpreter.

    A run that died before its first bar closed its storage while the broker
    event-loop thread still read it; the connection closed under the stepping
    statement and the process ended with a segmentation fault (capitalcom
    cycles 584-587). The race runs in a child process, so a crash fails the
    test instead of the test run.
    """
    child = subprocess.run(
        [sys.executable, "-c", _CLOSE_UNDER_READ_SCRIPT, str(tmp_path)],
        capture_output=True, text=True, timeout=60,
    )
    assert child.returncode == 0, child.stderr[-2000:]
    assert child.stdout.split() == ["closed", "40"]


def __test_a_closed_store_refuses_reads_and_writes__(tmp_path: Path) -> None:
    """A use of the store after its close raises sqlite3's error, and a second close is a no-op."""
    store = BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN)
    store.close()
    with pytest.raises(sqlite3.ProgrammingError):
        with store.read_lock() as conn:
            conn.execute("SELECT 1").fetchall()
    with pytest.raises(sqlite3.ProgrammingError):
        with store.transaction() as conn:
            conn.execute("SELECT 1")
    store.close()


def __test_open_run_takes_over_run_of_closed_store__(tmp_path: Path) -> None:
    """Closing the store releases the owner locks of the runs it left open."""
    db = tmp_path / "broker.sqlite"
    with BrokerStore(db, plugin_name=PLUGIN) as store_a:
        ctx_a = _open_run(store_a)

    with BrokerStore(db, plugin_name=PLUGIN) as store_b:
        ctx_b = _open_run(store_b)
        assert ctx_b.run_instance_id != ctx_a.run_instance_id
        old = store_b._conn.execute(
            "SELECT ended_ts_ms FROM runs WHERE run_instance_id = ?",
            (ctx_a.run_instance_id,),
        ).fetchone()
        assert old['ended_ts_ms'] is not None


def __test_cleanup_stale_runs_public_api__(tmp_path: Path) -> None:
    """The public ``cleanup_stale_runs`` also works (debug-CLI scenario)."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        store._conn.execute(
            "UPDATE runs SET last_heartbeat_ts_ms = 1 WHERE run_instance_id = ?",
            (ctx.run_instance_id,),
        )
        store._conn.commit()

        cleaned = store.cleanup_stale_runs()
        assert cleaned == 1


def __test_live_runs_view_excludes_stale__(tmp_path: Path) -> None:
    """The ``live_runs`` VIEW filters zombies even when no physical cleanup ran."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx_fresh = _open_run(store)
        ctx_stale = _open_run(store, label="stale")

        # The stale run's heartbeat is too old — the VIEW must skip it.
        store._conn.execute(
            "UPDATE runs SET last_heartbeat_ts_ms = 1 WHERE run_instance_id = ?",
            (ctx_stale.run_instance_id,),
        )
        store._conn.commit()

        rows = store._conn.execute(
            "SELECT run_instance_id FROM live_runs"
        ).fetchall()
        ids = {r['run_instance_id'] for r in rows}
        assert ctx_fresh.run_instance_id in ids
        assert ctx_stale.run_instance_id not in ids, (
            "live_runs VIEW must skip the stale row even when the runs "
            "table still has ``ended_ts_ms IS NULL`` for it"
        )


# === Envelope / pending replay ============================================


def __test_replay_round_trip_envelope_and_pending__(tmp_path: Path) -> None:
    """``replay`` returns recorded envelopes and parked pending records keyed by intent/coid."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_envelope(key="Long", bar_ts_ms=BAR_TS, retry_seq=0)
        ctx.record_envelope(key="TP\0Long", bar_ts_ms=BAR_TS, retry_seq=1)
        ctx.record_park(coid="coid-1", key="Long")

        envelopes, pending = ctx.replay()

    assert envelopes == {
        "Long": EnvelopeRecord(
            key="Long", bar_ts_ms=BAR_TS, retry_seq=0, run_tag=ctx.run_tag,
        ),
        "TP\0Long": EnvelopeRecord(
            key="TP\0Long", bar_ts_ms=BAR_TS, retry_seq=1, run_tag=ctx.run_tag,
        ),
    }
    park_row = pending.pop("coid-1")
    assert pending == {}
    assert park_row.parked_ts_ms > 0  # stamped at park time, replayed verbatim
    assert park_row == PendingRecord(
        key="Long", coid="coid-1", parked_ts_ms=park_row.parked_ts_ms,
    )


def __test_record_complete_drops_envelope_and_pending__(tmp_path: Path) -> None:
    """``record_complete`` clears the intent's envelope and all of its pending records."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_envelope(key="Long", bar_ts_ms=BAR_TS, retry_seq=0)
        ctx.record_park(coid="coid-1", key="Long")
        ctx.record_complete(key="Long")

        envelopes, pending = ctx.replay()
        assert envelopes == {}
        assert pending == {}


def __test_record_unpark_drops_only_that_coid__(tmp_path: Path) -> None:
    """``record_unpark`` removes only the named coid, leaving the envelope and other pendings."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_envelope(key="Long", bar_ts_ms=BAR_TS, retry_seq=0)
        ctx.record_park(coid="coid-1", key="Long")
        ctx.record_park(coid="coid-2", key="Long")
        ctx.record_unpark(coid="coid-1")

        envelopes, pending = ctx.replay()
        assert "Long" in envelopes
        assert list(pending) == ["coid-2"]


def __test_record_envelope_upsert_on_retry_seq_bump__(tmp_path: Path) -> None:
    """A repeated ``record_envelope`` for the same ``intent_key`` overwrites the row."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_envelope(key="Long", bar_ts_ms=BAR_TS, retry_seq=0)
        ctx.record_envelope(key="Long", bar_ts_ms=BAR_TS, retry_seq=1)

        envelopes, _ = ctx.replay()
        assert envelopes["Long"].retry_seq == 1


@pytest.mark.parametrize(('first', 'second', 'expected'), [
    ("rejected", "attached", "rejected"),
    ("attached", "rejected", "rejected"),
    ("attached", "attached", "attached"),
], ids=["rejected_is_sticky", "attached_then_rejected", "attached_twice"])
def __test_record_resolution_keeps_rejected_whatever_the_order__(
        tmp_path: Path, first: str, second: str, expected: str) -> None:
    """The final ``record_resolution`` is ``'rejected'`` whenever any leg wrote it.

    Bracket scenario: the TP and SL legs each call ``record_resolution`` for
    the same parent COID. If the TP is ``'rejected'`` and the SL is
    ``'attached'``, an order-dependent naive UPDATE could end up with
    ``'attached'`` and the engine would keep the ExitIntent despite the
    missing TP. ``'rejected'`` is sticky against a later ``'attached'``, a
    later ``'rejected'`` overwrites an earlier ``'attached'``, and two
    ``'attached'`` writes are idempotent (TP attached + SL attached = bracket
    fully attached). Re-dispatch is idempotent: a missing leg goes out again
    with the same parameters, an already-attached leg is a broker-side no-op.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_envelope(key="Long", bar_ts_ms=BAR_TS, retry_seq=0)
        ctx.record_park(coid="coid-entry", key="Long")
        ctx.record_resolution("coid-entry", first)
        ctx.record_resolution("coid-entry", second)

        resolutions = ctx.iter_pending_resolutions()
        assert len(resolutions) == 1
        assert resolutions[0].coid == "coid-entry"
        assert resolutions[0].resolution == expected, (
            f"{first!r} then {second!r} must end as {expected!r}; "
            f"got {resolutions[0].resolution!r}"
        )


def __test_record_park_resets_stale_resolution_on_repark__(
        tmp_path: Path) -> None:
    """Re-parking the same ``(run_id, client_order_id)`` clears the previous ``resolution`` to NULL.

    When the same ``(run_id, client_order_id)`` is re-parked, the
    previous ``'attached'`` (or any) ``resolution`` is *cleared* (reset
    to NULL). Otherwise a modify/retry timeout that re-parks the same
    coid would keep the old ``'attached'`` decision and the next
    restart's
    :meth:`OrderSyncEngine._consume_plugin_resolutions` would
    immediately adopt the freshly parked dispatch — yet the whole point
    of the new park is that the exchange-side state is *unknown*.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_envelope(key="Long", bar_ts_ms=BAR_TS, retry_seq=0)
        ctx.record_park(coid="coid-entry", key="Long")
        ctx.record_resolution("coid-entry", "attached")

        # Sanity: the 'attached' resolution is present.
        before = ctx.iter_pending_resolutions()
        assert len(before) == 1 and before[0].resolution == "attached"

        # Re-park onto the same coid (modify/retry timeout simulation).
        ctx.record_park(coid="coid-entry", key="Long")

        # ``resolution`` is now NULL → ``iter_pending_resolutions``
        # (which only requests resolved rows) returns an empty list.
        after = ctx.iter_pending_resolutions()
        assert after == [], (
            f"re-park must clear stale resolution; got {after!r}"
        )

        # Belt-and-braces: ``replay()`` also sees the NULL-reset row, so
        # after a restart the engine will not produce a stale adopt.
        _, pending = ctx.replay()
        assert "coid-entry" in pending
        assert pending["coid-entry"].resolution is None, (
            f"re-parked row's persisted resolution must be NULL, "
            f"got {pending['coid-entry'].resolution!r}"
        )


# === Multi-run isolation ==================================================


def __test_replay_isolated_per_run_instance__(tmp_path: Path) -> None:
    """Two parallel runs do not see each other's envelopes."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx_a = _open_run(store, timeframe="15")
        ctx_b = _open_run(store, timeframe="60")

        ctx_a.record_envelope(key="Long", bar_ts_ms=BAR_TS, retry_seq=0)
        ctx_b.record_envelope(key="Short", bar_ts_ms=BAR_TS, retry_seq=0)

        env_a, _ = ctx_a.replay()
        env_b, _ = ctx_b.replay()

        assert set(env_a) == {"Long"}
        assert set(env_b) == {"Short"}


# === Orders + order_refs ==================================================


def __test_upsert_order_new_then_update__(tmp_path: Path) -> None:
    """``upsert_order`` inserts a new order, then a state update leaves other fields intact."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)

        # New row
        ctx.upsert_order(
            "coid-1", symbol="EURUSD", side="buy", qty=1.0,
            state="submitted", from_entry="L", pine_entry_id="L",
            sl_level=1.0, tp_level=1.2,
            extras={"deal_reference": "o_abc"},
        )

        row = ctx.get_order("coid-1")
        assert row is not None
        assert row.symbol == "EURUSD"
        assert row.qty == 1.0
        assert row.state == "submitted"
        assert row.sl_level == 1.0
        assert row.extras == {"deal_reference": "o_abc"}

        # State update
        ctx.set_order_state("coid-1", "confirmed")
        row = ctx.get_order("coid-1")
        assert row is not None
        assert row.state == "confirmed"
        # Fields not passed must remain untouched.
        assert row.sl_level == 1.0
        assert row.extras == {"deal_reference": "o_abc"}


def __test_upsert_order_requires_core_fields_for_new_row__(tmp_path: Path) -> None:
    """``upsert_order`` raises ``ValueError`` when a new row omits required core fields."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        with pytest.raises(ValueError, match="missing required fields"):
            ctx.upsert_order("coid-missing", state="submitted")


def __test_add_ref_and_find_by_ref_round_trip__(tmp_path: Path) -> None:
    """Generic alias lookup: deal_reference → OrderRow via one indexed SELECT."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.upsert_order(
            "coid-1", symbol="EURUSD", side="buy", qty=1.0, state="submitted",
        )
        ctx.add_ref("coid-1", "deal_reference", "o_abc")
        ctx.add_ref("coid-1", "deal_id", "p_xyz")

        found_by_ref = ctx.find_by_ref("deal_reference", "o_abc")
        found_by_id = ctx.find_by_ref("deal_id", "p_xyz")
        assert found_by_ref is not None and found_by_ref.client_order_id == "coid-1"
        assert found_by_id is not None and found_by_id.client_order_id == "coid-1"

        # Unknown key → None, no raise.
        assert ctx.find_by_ref("deal_id", "ghost") is None


def __test_close_order_cascades_delete_refs__(tmp_path: Path) -> None:
    """``close_order`` marks the order closed and cascade-deletes its ``order_refs`` aliases."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.upsert_order(
            "coid-1", symbol="EURUSD", side="buy", qty=1.0, state="submitted",
        )
        ctx.add_ref("coid-1", "deal_reference", "o_abc")
        ctx.add_ref("coid-1", "deal_id", "p_xyz")

        ctx.close_order("coid-1")

        # The order still exists but is closed.
        row = ctx.get_order("coid-1")
        assert row is not None
        assert row.closed_ts_ms is not None
        # The refs were cascade-deleted.
        assert ctx.find_by_ref("deal_reference", "o_abc") is None
        assert ctx.find_by_ref("deal_id", "p_xyz") is None


def __test_reopen_order_clears_closed_ts_ms_and_logs_event__(tmp_path: Path) -> None:
    """``reopen_order`` nulls ``closed_ts_ms`` and writes an ``order_reopened`` event.

    ``reopen_order`` nulls ``closed_ts_ms`` and writes an
    ``order_reopened`` event. A previously closed row can come back to
    the live range (e.g. a bracket leg COID that ``close_order`` had
    closed after an earlier REJECTED attach, and now a fresh protective
    leg has been attached at the broker under the same COID).
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.upsert_order(
            "coid-1", symbol="EURUSD", side="buy", qty=1.0, state="rejected",
        )
        ctx.close_order("coid-1")
        pre = ctx.get_order("coid-1")
        assert pre is not None and pre.closed_ts_ms is not None
        # Age the first lifecycle so the reopen's fresh creation instant is
        # distinguishable from it.
        aged_created = pre.created_ts_ms - 600_000
        store._conn.execute(
            "UPDATE orders SET created_ts_ms = ? WHERE client_order_id = ?",
            (aged_created, "coid-1"),
        )
        store._conn.commit()

        ctx.reopen_order("coid-1")
        post = ctx.get_order("coid-1")
        assert post is not None
        assert post.closed_ts_ms is None, (
            f"reopen_order must null closed_ts_ms; got {post.closed_ts_ms!r}"
        )
        # A reopen starts a new dispatch lifecycle: the creation instant is
        # the reopen's, not the first lifecycle's (plugins anchor their
        # spent-duplicate guard on it).
        assert post.created_ts_ms >= aged_created + 600_000, (
            f"reopen_order must restart created_ts_ms; got {post.created_ts_ms!r} "
            f"for a first lifecycle created at {aged_created!r}"
        )
        # The row is now visible to iter_live_orders again.
        live_ids = {r.client_order_id for r in ctx.iter_live_orders()}
        assert "coid-1" in live_ids, (
            "reopened order must appear in iter_live_orders"
        )
        # Audit-event written.
        kinds = [p for p in ctx.iter_events_by_kind_since(
            'order_reopened', 0,
        )]
        # No payload on the reopen event — just verify presence by
        # walking the events table directly via the existing helper:
        # the iterator yields parsed payloads only for non-empty
        # payloads, so we confirm via SQL that the audit row exists.
        cur = store._conn.execute(
            "SELECT COUNT(*) AS n FROM events "
            "WHERE kind = 'order_reopened' AND client_order_id = ?",
            ("coid-1",),
        )
        assert cur.fetchone()['n'] == 1, (
            f"order_reopened event must be written; "
            f"iter_events sample={kinds!r}"
        )


def __test_reopen_order_no_op_on_unknown_or_already_open_row__(tmp_path: Path) -> None:
    """``reopen_order`` is a silent no-op on an unknown or already-open ``client_order_id``.

    ``reopen_order`` does not raise on an unknown client_order_id or
    on an already-open row: it returns silently and writes no audit
    event.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        # Unknown coid — must not raise.
        ctx.reopen_order("nonexistent-coid")
        # Already-open row — must not raise, must not write event.
        ctx.upsert_order(
            "coid-open", symbol="EURUSD", side="buy", qty=1.0, state="submitted",
        )
        ctx.reopen_order("coid-open")
        cur = store._conn.execute(
            "SELECT COUNT(*) AS n FROM events WHERE kind = 'order_reopened'",
        )
        assert cur.fetchone()['n'] == 0, (
            "reopen_order on a still-open row must not write an audit event"
        )


def __test_iter_live_orders_filters_closed__(tmp_path: Path) -> None:
    """``iter_live_orders`` excludes orders that have been closed."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        for coid in ("a", "b", "c"):
            ctx.upsert_order(
                coid, symbol="EURUSD", side="buy", qty=1.0, state="submitted",
            )
        ctx.close_order("b")

        live_ids = {r.client_order_id for r in ctx.iter_live_orders()}
        assert live_ids == {"a", "c"}


def __test_iter_live_orders_returns_the_run_rows_of_every_symbol_spelling__(
        tmp_path: Path) -> None:
    """The engine journals under the chart ticker, a plugin under the venue wire name.

    Measured live: Bybit inverse cycle 319 -- the operator resume's journal
    rebuild filtered by ``BTCUSD.P`` and never saw the plugin's ``BTCUSD``
    exit-leg rows, so the take-profit the operator removed did not come back.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store, symbol="BTCUSD.P")
        ctx.upsert_order(
            "a", symbol="BTCUSD.P", side="buy", qty=1.0, state="submitted",
        )
        ctx.upsert_order(
            "b", symbol="BTCUSD", side="buy", qty=1.0, state="submitted",
        )

        assert {r.client_order_id for r in ctx.iter_live_orders()} == {"a", "b"}


def __test_set_risk_preserves_unset_fields__(tmp_path: Path) -> None:
    """``set_risk`` ``None`` parameters do not erase existing values."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.upsert_order(
            "c", symbol="EURUSD", side="buy", qty=1.0, state="submitted",
            sl_level=1.0, tp_level=1.2,
        )
        ctx.set_risk("c", sl=1.1)  # only set SL

        row = ctx.get_order("c")
        assert row is not None
        assert row.sl_level == 1.1
        assert row.tp_level == 1.2, "set_risk=None must not clear the TP"


# === Extras JSON ==========================================================


def __test_extras_round_trip_preserves_dict__(tmp_path: Path) -> None:
    """An order's ``extras`` dict round-trips through JSON, preserving nested and unicode values."""
    payload = {
        "deal_reference": "o_abc",
        "working_order": True,
        "nested": {"x": 1, "y": [1, 2, 3]},
        "unicode": "Falsches Üben von Xylophonmusik quält größere Zwerge",
    }
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.upsert_order(
            "coid-1", symbol="EURUSD", side="buy", qty=1.0, state="submitted",
            extras=payload,
        )
        row = ctx.get_order("coid-1")
    assert row is not None
    assert row.extras == payload


# === Events ===============================================================


def __test_log_event_written_with_payload__(tmp_path: Path) -> None:
    """``log_event`` writes an events row with its kind, coid, intent key and JSON payload."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.log_event(
            "dispatch", client_order_id="coid-1", intent_key="Long",
            payload={"status": "submitted", "details": {"foo": 1}},
        )

        rows = store._conn.execute(
            "SELECT kind, client_order_id, intent_key, payload FROM events "
            "WHERE run_instance_id = ?",
            (ctx.run_instance_id,),
        ).fetchall()
    assert len(rows) == 1
    assert rows[0]['kind'] == "dispatch"
    assert rows[0]['client_order_id'] == "coid-1"
    assert json.loads(rows[0]['payload']) == {
        "status": "submitted", "details": {"foo": 1}
    }


# === Heartbeat ============================================================


def __test_heartbeat_rate_limited__(tmp_path: Path) -> None:
    """Two heartbeats in quick succession → only the first writes to the DB."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        # open_run already wrote a last_heartbeat_ts_ms; capture it.
        hb_after_open = store._conn.execute(
            "SELECT last_heartbeat_ts_ms FROM runs WHERE run_instance_id = ?",
            (ctx.run_instance_id,),
        ).fetchone()[0]

        # Pretend we wrote recently (now ms). This activates the gate.
        from pynecore.core.broker import storage as _storage
        ctx._last_heartbeat_write_ms = _storage._now_ms()
        ctx.heartbeat()  # no-op — too soon after the last write

        hb_after_nothing = store._conn.execute(
            "SELECT last_heartbeat_ts_ms FROM runs WHERE run_instance_id = ?",
            (ctx.run_instance_id,),
        ).fetchone()[0]
        assert hb_after_nothing == hb_after_open, "rate-limit gate must skip the UPDATE"

        # Now pretend the previous write is older than the interval.
        ctx._last_heartbeat_write_ms = (
            _storage._now_ms() - HEARTBEAT_INTERVAL_MS - 1
        )
        ctx.heartbeat()

        hb_after_write = store._conn.execute(
            "SELECT last_heartbeat_ts_ms FROM runs WHERE run_instance_id = ?",
            (ctx.run_instance_id,),
        ).fetchone()[0]
        assert hb_after_write >= hb_after_open, "the allowed call must write to the DB"


# === Retention purge =======================================================


def _backdated_ts() -> int:
    """A timestamp safely past the default retention window."""
    from pynecore.core.broker import storage as _storage
    return _storage._now_ms() - (RETENTION_DAYS + 10) * 86_400_000


def __test_retention_purge_removes_expired_rows__(tmp_path: Path) -> None:
    """The retention purge removes old closed orders and their events, nothing live.

    Old closed orders + their events are purged; live orders (and their events) and recent
    events survive the same cutoff.
    """
    old_ts = _backdated_ts()
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.upsert_order(
            "coid-old", symbol="EURUSD", side="buy", qty=1.0, state="filled",
        )
        ctx.close_order("coid-old")
        ctx.upsert_order(
            "coid-live", symbol="EURUSD", side="buy", qty=1.0, state="filled",
        )
        ctx.log_event("dispatch", client_order_id="coid-old")
        ctx.log_event("dispatch", client_order_id="coid-live")
        ctx.log_event("misc")

        # Backdate everything written so far past the retention window.
        store._conn.execute("UPDATE events SET ts_ms = ?", (old_ts,))
        store._conn.execute(
            "UPDATE orders SET closed_ts_ms = ? WHERE closed_ts_ms IS NOT NULL",
            (old_ts,),
        )
        # Written after the backdating — recent, must survive.
        ctx.log_event("fresh")

        deleted = store.cleanup_old_data()
        assert deleted > 0

        coids = {
            r[0] for r in store._conn.execute(
                "SELECT client_order_id FROM orders"
            )
        }
        assert coids == {"coid-live"}, "only the live order row survives"

        events = {
            (r[0], r[1]) for r in store._conn.execute(
                "SELECT kind, client_order_id FROM events"
            )
        }
        assert events == {
            ("dispatch", "coid-live"),  # live-order guard
            ("fresh", None),            # inside the retention window
        }


def __test_fill_receipts_are_seen_by_every_process_of_the_run__(tmp_path: Path) -> None:
    """A receipt is the logical run's: the next process reads it; a fee-only one is not delivery.

    A rewrite keeps ``booked`` once set and takes the new fee and order ids
    (an order id left out keeps the stored one).
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_fill_receipts([
            FillReceipt("d-1", booked=True, fee=0.5, client_order_id="c-1", order_id="o-1"),
            FillReceipt("d-2", booked=False, fee=0.3, order_id="o-2"),
        ])
        assert ctx.fill_delivered("d-1") and not ctx.fill_delivered("d-2")
        assert not ctx.fill_delivered("d-3") and ctx.fill_receipt("d-3") is None
        ctx.close()
        ctx2 = _open_run(store)
        assert ctx2.fill_delivered("d-1")
        ctx2.record_fill_receipts([
            FillReceipt("d-1", booked=False, fee=0.7),
            FillReceipt("d-2", booked=True, fee=0.3, client_order_id="c-2"),
        ])
        first = ctx2.fill_receipt("d-1")
        assert first is not None
        assert (first.booked, first.fee, first.client_order_id, first.order_id) == (
            True, 0.7, "c-1", "o-1")
        assert ctx2.fill_delivered("d-2")
        other = _open_run(store, strategy_id="other")
        assert other.fill_receipt("d-1") is None


def __test_a_fill_receipt_keeps_its_entry_and_booked_quantity__(tmp_path: Path) -> None:
    """The entry id and quantity of an entry fill's receipt survive a fee-only rewrite.

    A rewrite without an entry id keeps the stored one, and the quantity never
    shrinks; only receipts naming an entry are listed as entry receipts.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_fill_receipts([
            FillReceipt("e-1", booked=True, fee=0.2, client_order_id="c-1", entry_id="L",
                        qty=1.5),
            FillReceipt("x-1", booked=True, fee=0.1, client_order_id="c-x", qty=1.5),
        ])
        ctx.record_fill_receipts([FillReceipt("e-1", booked=False, fee=0.4)])
        receipt = ctx.fill_receipt("e-1")
        assert receipt is not None
        assert (receipt.booked, receipt.fee, receipt.entry_id, receipt.qty) == (
            True, 0.4, "L", 1.5)
        ctx.close()
        ctx2 = _open_run(store)
        assert [(r.fill_id, r.entry_id, r.qty) for r in ctx2.iter_entry_fill_receipts()] == [
            ("e-1", "L", 1.5)]


def __test_order_fill_receipts_list_what_the_engine_took_of_one_order__(tmp_path: Path) -> None:
    """Only the booked fills of the asked order, for every process of the run and no other run."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_fill_receipts([
            FillReceipt("f-1", booked=True, fee=0.1, order_id="o-1", qty=1.0),
            FillReceipt("f-2", booked=True, fee=0.1, order_id="o-1", qty=0.5),
            FillReceipt("f-3", booked=False, fee=0.1, order_id="o-1"),
            FillReceipt("f-4", booked=True, fee=0.1, order_id="o-2", qty=2.0),
        ])
        ctx.close()
        ctx2 = _open_run(store)
        assert [(r.fill_id, r.qty) for r in ctx2.order_fill_receipts("o-1")] == [
            ("f-1", 1.0), ("f-2", 0.5)]
        assert _open_run(store, strategy_id="other").order_fill_receipts("o-1") == []


def __test_retention_purge_keeps_a_fill_receipt_while_its_order_row_exists__(
        tmp_path: Path) -> None:
    """A receipt goes with its journal row, and lives at least the retention window.

    Old receipts whose order still has a row (live, or closed inside the
    window, matched by client or venue order id) stay; one whose row the
    same purge removes goes with it; one with no row goes once it is past
    the window; a recent one stays whatever its row.
    """
    old_ts = _backdated_ts()
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.upsert_order("c-live", symbol="EURUSD", side="buy", qty=1.0, state="filled")
        ctx.upsert_order("c-venue", symbol="EURUSD", side="buy", qty=1.0, state="filled",
                         exchange_order_id="o-venue")
        ctx.upsert_order("c-old", symbol="EURUSD", side="buy", qty=1.0, state="filled")
        ctx.close_order("c-old")
        store._conn.execute("UPDATE orders SET closed_ts_ms = ? WHERE client_order_id = ?",
                            (old_ts, "c-old"))
        ctx.record_fill_receipts([
            FillReceipt("live", booked=True, fee=0.0, client_order_id="c-live"),
            FillReceipt("venue", booked=True, fee=0.0, order_id="o-venue"),
            FillReceipt("with-old-row", booked=True, fee=0.0, client_order_id="c-old"),
            FillReceipt("rowless", booked=True, fee=0.0, order_id="o-gone"),
        ])
        store._conn.execute("UPDATE fill_receipts SET ts_ms = ?", (old_ts,))
        ctx.record_fill_receipts([FillReceipt("recent", booked=True, fee=0.0)])
        store.cleanup_old_data()
        kept = {row[0] for row in store._conn.execute("SELECT fill_id FROM fill_receipts")}
        assert kept == {"live", "venue", "recent"}


def __test_retention_purge_keeps_events_of_live_intents__(tmp_path: Path) -> None:
    """The retention purge keeps old events whose intent still has a live envelope.

    An old event whose ``intent_key`` still has a live envelope is protected; completing the
    intent makes it purgeable.
    """
    old_ts = _backdated_ts()
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_envelope("Long", BAR_TS, 0)
        ctx.log_event("defensive_close_filled", intent_key="Long")
        store._conn.execute("UPDATE events SET ts_ms = ?", (old_ts,))

        store.cleanup_old_data()
        remaining = store._conn.execute(
            "SELECT COUNT(*) FROM events WHERE intent_key = 'Long'"
        ).fetchone()[0]
        assert remaining == 1, "live envelope must protect the event"

        ctx.record_complete("Long")
        store.cleanup_old_data()
        remaining = store._conn.execute(
            "SELECT COUNT(*) FROM events WHERE intent_key = 'Long'"
        ).fetchone()[0]
        assert remaining == 0, "completed intent's old event is purgeable"


def __test_retention_purge_removes_childless_ended_runs__(tmp_path: Path) -> None:
    """An old ended run with no child rows is deleted; the live run stays."""
    old_ts = _backdated_ts()
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx_old = _open_run(store, label="old")
        ctx_old.close()
        ctx = _open_run(store)

        store._conn.execute(
            "UPDATE runs SET ended_ts_ms = ? WHERE ended_ts_ms IS NOT NULL",
            (old_ts,),
        )
        store.cleanup_old_data()

        instance_ids = {
            r[0] for r in store._conn.execute(
                "SELECT run_instance_id FROM runs"
            )
        }
        assert instance_ids == {ctx.run_instance_id}


def __test_heartbeat_daily_purge_gate__(tmp_path: Path) -> None:
    """The heartbeat triggers the retention purge at most once per ``PURGE_INTERVAL_MS``."""
    from pynecore.core.broker import storage as _storage
    old_ts = _backdated_ts()
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.log_event("misc")
        store._conn.execute("UPDATE events SET ts_ms = ?", (old_ts,))

        # Gate is closed: open_run just purged.
        ctx._last_heartbeat_write_ms = 0
        ctx.heartbeat()
        count = store._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        assert count == 1, "purge must not run again within the interval"

        # Open the gate and heartbeat again.
        store._last_purge_ms = _storage._now_ms() - PURGE_INTERVAL_MS - 1
        ctx._last_heartbeat_write_ms = 0
        ctx.heartbeat()
        count = store._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        assert count == 0, "heartbeat past the gate must purge the old event"


def __test_the_purge_uses_the_store_retention__(tmp_path: Path) -> None:
    """A store with a 10-day retention drops a closed order of 20 days by default."""
    with BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN, retention_days=10) as store:
        ctx = _open_run(store)
        ctx.upsert_order("c-1", symbol="EURUSD", side="buy", qty=1.0, state="confirmed")
        ctx.close_order("c-1")
        old = int(time.time() * 1000) - 20 * DAY_MS
        with store.transaction() as conn:
            conn.execute("UPDATE orders SET closed_ts_ms = ?", (old,))
        assert store.cleanup_old_data() >= 1
        assert ctx.get_order("c-1") is None
        ctx.close()


def __test_spot_cleanup_drops_only_retired_rows_and_superseded_closed_epochs__(
        tmp_path: Path) -> None:
    """Retired rows and closed epochs a later epoch superseded past retention go; nothing else.

    Epoch 2 opened 200 days ago and epoch 3 10 days ago. The retired fill of
    300 days ago predates epoch 2, so it was retired at least 200 days ago:
    purged, and so is epoch 1, which epoch 2 superseded. The retired fill of
    100 days ago is within the retention, epoch 2 was superseded only 10 days
    ago, epoch 3 is open, the live fill (however old) is its inventory, and
    the asset lease stays.
    """
    now = int(time.time() * 1000)
    path = tmp_path / "b.sqlite"
    with BrokerStore(path, plugin_name=PLUGIN) as store:
        ctx = _open_run(store)

        def execution(fill_id: str, ts_ms: int) -> None:
            ctx.record_spot_execution(
                "acct", "BTC-USD", fill_id=fill_id, side='buy', base_delta='1',
                quote_delta='-100', price='100', fee_amount='0', fee_currency='USD',
                ts_ms=ts_ms)

        execution("old", now - 300 * DAY_MS)
        for _ in range(3):
            ctx.insert_spot_epoch(account_id="acct", base_asset="BTC", product_id="BTC-USD",
                                  foreign_baseline='0', cursor_scope='product',
                                  exec_cursor='c')
        ctx.set_spot_epoch_state("BTC-USD", 1, 'closed')
        ctx.set_spot_epoch_state("BTC-USD", 2, 'closed')
        ctx.retire_spot_executions("acct", "BTC-USD")
        execution("mid", now - 100 * DAY_MS)
        ctx.retire_spot_executions("acct", "BTC-USD")
        execution("live", now - 250 * DAY_MS)
        ctx.claim_spot_asset("acct", "BTC", "USD")
        with store.transaction() as conn:
            for seq, created in ((1, now - 400 * DAY_MS), (2, now - 200 * DAY_MS),
                                 (3, now - 10 * DAY_MS)):
                conn.execute("UPDATE spot_inventory_epoch SET created_ts_ms = ? "
                             "WHERE epoch_seq = ?", (created, seq))
        store.cleanup_old_data()
        with sqlite3.connect(path) as conn:
            assert sorted(row[0] for row in conn.execute(
                "SELECT fill_id FROM spot_executions")) == ["live", "mid"]
            assert [row[0] for row in conn.execute(
                "SELECT epoch_seq FROM spot_inventory_epoch ORDER BY epoch_seq")] == [2, 3]
            assert conn.execute("SELECT COUNT(*) FROM spot_asset_owner").fetchone()[0] == 1
        assert [row.fill_id for row in ctx.iter_spot_executions("acct", "BTC-USD")] == ["live"]
        ctx.close()


# === Close (happy path) ====================================================


def __test_close_run_sets_ended_ts_ms__(tmp_path: Path) -> None:
    """Closing a ``RunContext`` stamps the run's ``ended_ts_ms`` (was NULL while active)."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        assert store._conn.execute(
            "SELECT ended_ts_ms FROM runs WHERE run_instance_id = ?",
            (ctx.run_instance_id,),
        ).fetchone()[0] is None

        ctx.close()
        ended = store._conn.execute(
            "SELECT ended_ts_ms FROM runs WHERE run_instance_id = ?",
            (ctx.run_instance_id,),
        ).fetchone()[0]
    assert ended is not None


def __test_close_idempotent__(tmp_path: Path) -> None:
    """Calling ``RunContext.close`` a second time is a no-op and does not raise."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.close()
        # A second close must not raise.
        ctx.close()


def __test_foreign_live_exchange_order_ids_include_stopped_sibling__(
        tmp_path: Path,
) -> None:
    """A stopped sibling keeps ownership of its still-live physical deal."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        run_a = _open_run(store, label="A")
        run_b = _open_run(store, label="B")
        other_account = _open_run(store, label="C", account_id="other-account")
        other_symbol = _open_run(store, label="D", symbol="GBPUSD")
        run_a.upsert_order(
            "a", symbol="EURUSD", side="buy", qty=1.0, state="confirmed",
            exchange_order_id="deal-a",
        )
        run_b.upsert_order(
            "b", symbol="EURUSD", side="buy", qty=1.0, state="confirmed",
            exchange_order_id="deal-b",
        )
        other_account.upsert_order(
            "c", symbol="EURUSD", side="buy", qty=1.0, state="confirmed",
            exchange_order_id="deal-c",
        )
        other_symbol.upsert_order(
            "d", symbol="EURUSD", side="buy", qty=1.0, state="confirmed",
            exchange_order_id="deal-d",
        )
        run_a.close()

        assert run_b.foreign_live_exchange_order_ids() == {"deal-a"}


def __test_foreign_live_exchange_order_ids_scope_by_the_runs_instrument__(
        tmp_path: Path) -> None:
    """A sibling's row in the venue wire spelling is still on this run's instrument."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        sibling = _open_run(store, label="A", symbol="BTCUSD.P")
        run = _open_run(store, label="B", symbol="BTCUSD.P")
        sibling.upsert_order(
            "a", symbol="BTCUSD", side="buy", qty=1.0, state="confirmed",
            exchange_order_id="deal-a",
        )

        assert run.foreign_live_exchange_order_ids() == {"deal-a"}


# === Torn write / recovery ================================================


def __test_persistence_survives_reopen__(tmp_path: Path) -> None:
    """Writes from the first open are readable in the second open."""
    path = tmp_path / "broker.sqlite"
    with BrokerStore(path, plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_envelope(key="Long", bar_ts_ms=BAR_TS, retry_seq=0)
        ctx.upsert_order(
            "coid-1", symbol="EURUSD", side="buy", qty=1.0, state="submitted",
        )
        saved_instance_id = ctx.run_instance_id

    # Second open with a separate BrokerStore — must still be queryable.
    with BrokerStore(path, plugin_name=PLUGIN) as store:
        row = store._conn.execute(
            "SELECT run_id FROM runs WHERE run_instance_id = ?",
            (saved_instance_id,),
        ).fetchone()
        assert row is not None
        assert row['run_id'] == "ema_cross@capitalcom-demo-1234567:EURUSD:60"

        # Reopening the same run would now collide (the previous run is
        # still alive, heartbeat is fresh). That is the correct
        # behaviour — the ``close`` and stale-cleanup scenarios cover
        # the rest separately.


# === OrderRow field coverage ==============================================


def __test_order_row_fields_are_typed__(tmp_path: Path) -> None:
    """The dataclass returns fields with their proper types (not raw sqlite.Row)."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.upsert_order(
            "coid-1", symbol="EURUSD", side="buy", qty=1.0, state="submitted",
            trailing_stop=True, trailing_distance=5.0,
        )
        row = ctx.get_order("coid-1")
    assert isinstance(row, OrderRow)
    assert row is not None
    assert row.trailing_stop is True
    assert row.trailing_distance == 5.0
    assert row.closed_ts_ms is None


def __test_envelope_replay_carries_the_dispatch_run_tag__(tmp_path: Path) -> None:
    """An envelope replays under the tag it was dispatched with, not the reader's.

    Envelopes replay on the logical ``run_id``, which a rotated bot with a
    different script source (hence a different ``run_tag``) shares. The
    anchor alone rebuilds a coid under the CURRENT run's tag — an order that
    never existed (measured live: capitalcom cycle 113 classified every
    replayed partial leg stale and re-armed against a parent with no order
    row). An explicit tag round-trips; the default is the writer's own tag;
    a row written before the column existed replays as ``None``.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        ctx.record_envelope(key="Long", bar_ts_ms=BAR_TS, retry_seq=0, run_tag="prev")
        ctx.record_envelope(key="Short", bar_ts_ms=BAR_TS, retry_seq=0)
        with store.transaction():
            store._conn.execute(
                "INSERT INTO envelopes (run_id, intent_key, bar_ts_ms, retry_seq, "
                "updated_ts_ms) VALUES (?, ?, ?, ?, ?)",
                (ctx.run_id, "Legacy", BAR_TS, 0, 1),
            )
        envelopes, _ = ctx.replay()

    assert envelopes["Long"].run_tag == "prev"
    assert envelopes["Short"].run_tag == ctx.run_tag
    assert envelopes["Legacy"].run_tag is None


# === Store-transaction nesting (the atomic-apply substrate) =================

def _seed_row(ctx: RunContext, coid: str, *, filled: float = 0.0) -> None:
    ctx.upsert_order(
        coid, symbol="EURUSD", side="buy", qty=1.0, filled_qty=filled,
        state=STATE_CONFIRMED, intent_key="Long", pine_entry_id="Long",
        exchange_order_id="D1", extras={},
    )


def _read_events(ctx: RunContext, kind: str) -> list[tuple[str | None, dict | None]]:
    """Return (client_order_id, payload) tuples for an event kind."""
    rows = ctx._store._conn.execute(  # type: ignore[attr-defined]
        "SELECT client_order_id, payload FROM events "
        "WHERE run_instance_id = ? AND kind = ? ORDER BY ts_ms, id",
        (ctx.run_instance_id, kind),
    ).fetchall()
    return [(r['client_order_id'],
             json.loads(r['payload']) if r['payload'] else None)
            for r in rows]


def __test_store_transaction_nesting_is_atomic__(tmp_path: Path) -> None:
    """Nested ``transaction()`` blocks join one span that rolls back as a whole.

    Nested ``transaction()`` blocks join one span: an exception rolls back every write made
    through the nested helpers.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        _seed_row(ctx, "c1")

        class _Boom(Exception):
            pass

        with pytest.raises(_Boom):
            with ctx.transaction():
                ctx.upsert_order("c1", filled_qty=0.7)
                ctx.log_event('nested_txn_probe', client_order_id="c1")
                raise _Boom()

        row = ctx.get_order("c1")
        assert row is not None
        assert row.filled_qty == pytest.approx(0.0)
        assert _read_events(ctx, 'nested_txn_probe') == []

        # The happy path commits both nested writes.
        with ctx.transaction():
            ctx.upsert_order("c1", filled_qty=0.7)
            ctx.log_event('nested_txn_probe', client_order_id="c1")
        row = ctx.get_order("c1")
        assert row is not None
        assert row.filled_qty == pytest.approx(0.7)
        assert len(_read_events(ctx, 'nested_txn_probe')) == 1


def __test_store_transaction_swallowed_inner_exception_rolls_back__(
        tmp_path: Path,
) -> None:
    """A nested exception swallowed inside the outer block still rolls back the whole span.

    A nested-level exception caught INSIDE the outer block still aborts the whole span: the
    outer rolls back and surfaces a ``TransactionRollbackError`` so the discarded span
    cannot be mistaken for a commit.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        _seed_row(ctx, "c1", filled=0.1)

        class _Boom(Exception):
            pass

        with pytest.raises(TransactionRollbackError) as exc_info:
            with ctx.transaction():
                ctx.upsert_order("c1", filled_qty=0.2)
                try:
                    with ctx.transaction():
                        ctx.upsert_order("c1", filled_qty=0.3)
                        raise _Boom()
                except _Boom:
                    pass
                # The caller swallowed the inner failure and keeps writing —
                # the span is already rollback-only, so this is discarded too.
                ctx.upsert_order("c1", filled_qty=0.9)

        # The surfaced error chains the first nested cause.
        assert isinstance(exc_info.value.__cause__, _Boom)
        row = ctx.get_order("c1")
        assert row is not None
        assert row.filled_qty == pytest.approx(0.1)


def __test_store_transaction_unswallowed_nested_propagates_original__(
        tmp_path: Path,
) -> None:
    """An unswallowed inner exception propagates as the original object and rolls back.

    An inner exception that is NOT swallowed propagates the exact original object (not
    TransactionRollbackError) and still rolls back.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        _seed_row(ctx, "c1", filled=0.1)

        class _Boom(Exception):
            pass

        boom = _Boom()
        with pytest.raises(_Boom) as exc_info:
            with ctx.transaction():
                ctx.upsert_order("c1", filled_qty=0.5)
                with ctx.transaction():
                    ctx.upsert_order("c1", filled_qty=0.7)
                    raise boom

        assert exc_info.value is boom
        row = ctx.get_order("c1")
        assert row is not None
        assert row.filled_qty == pytest.approx(0.1)
