"""
Unified SQLite-backed broker storage.

This module replaces the previously split persistence:

- the core ``state_store.py`` (append-only JSONL, envelope + parked verifications),
- plugin-level ledgers (Capital.com ``DealLedger`` etc.).

:class:`BrokerStore` writes every broker-relevant piece of state into a
single SQLite file: the sync-engine envelope identity, parked
dispatches, the live view of orders, the generic alias table (for
broker-specific lookup keys) and the structured audit log.

Main abstractions of the module:

- :class:`RunIdentity` — the run's human-readable logical key
  (``{strategy_id}@{account}:{symbol}:{timeframe}[#label]``).
  Constructed before storage is opened.
- :class:`RunContext` — context object for a concrete invocation. The
  ``run_instance_id`` (physical autoincrement FK) lives here; the
  caller (sync engine, plugin) never sees it.
- :class:`BrokerStore` — the lifecycle: ``open_run()`` returns a
  ``RunContext``, handles stale-run cleanup and schema migration.

Two crash-recovery mechanisms run side by side:

1. **Passive** — the ``live_runs`` VIEW automatically excludes rows
   whose ``last_heartbeat_ts_ms`` is past the threshold. The dashboard
   always sees the right answer even if physical cleanup has not run
   yet.
2. **Active** — every ``open_run()`` closes expired rows by setting
   ``ended_ts_ms`` and writing a ``stale_run_cleaned`` event. A row whose
   process is proven gone by the run's owner lock is closed the same way at
   once, without waiting for its heartbeat to expire.

Transactionality: every compound operation (e.g. ``close_order`` =
update orders + delete order_refs + insert events) runs in a single
``BEGIN IMMEDIATE ... COMMIT`` block. No half-written state, no
half-lost log.
"""
import contextlib
import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from pynecore.core._file_io import ProcessLifetimeLock
from pynecore.core.broker.models import QuarantineKind
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.store_helpers import (
    ENTRY_KIND_POSITION,
    ENTRY_KIND_WORKING,
    PENDING_DISPATCH_STATES,
    STATE_DISPOSITION_UNKNOWN,
    STATE_REJECTED,
)
# The closed trades of the strategy statistics a run lists at most, re-exported
# from the module its users read it from.
from pynecore.core.closed_trade_stats import STRATEGY_CLOSED_TRADES_LIMIT

__all__ = [
    'BrokerStore',
    'RunContext',
    'RunIdentity',
    'EnvelopeRecord',
    'PendingRecord',
    'OrderRow',
    'FillReceipt',
    'SpotExecutionRow',
    'SpotEpochRow',
    'QuarantineRow',
    'TransactionRollbackError',
    'HEARTBEAT_INTERVAL_MS',
    'STALE_THRESHOLD_MS',
    'RETENTION_DAYS',
    'STRATEGY_CLOSED_TRADES_LIMIT',
    'PURGE_INTERVAL_MS',
    'ENTRY_BOOK_EVENT_KIND',
    'ENTRY_BOOK_CURSOR_EVENT_KIND',
    'ENTRY_FILL_ORDER_EVENT_KIND',
    'ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND',
    'ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND',
    'HELD_EXECUTION_CLOSE_EVENT_KIND',
    'EXECUTION_HOLD_REQUEST_EVENT_KIND',
]

_log = logging.getLogger(__name__)

# Heartbeat cadence: a denser ``RunContext.heartbeat()`` call is a no-op.
HEARTBEAT_INTERVAL_MS: Final[int] = 60_000  # 1 minute
# A run is considered stale after this much heartbeat silence. The
# ``live_runs`` VIEW bakes the value into its stored SQL (SQLite cannot
# parameterise a VIEW); ``_heal_live_runs_view`` recreates the VIEW on
# open whenever the stored threshold drifts from this constant.
STALE_THRESHOLD_MS: Final[int] = 5 * HEARTBEAT_INTERVAL_MS  # 5 minutes
# Default retention window for historical rows (events, closed orders, ended
# runs, retired spot rows; the sync engine applies it to the closed trades of
# the strategy statistics at startup); a store takes its own from
# ``brokers.toml`` (``BrokerDefaults.retention_days``).
# See :meth:`BrokerStore.cleanup_old_data` for what is protected from purging
# regardless of age.
RETENTION_DAYS: Final[int] = 180
# The purge runs at ``open_run()`` and then at most once per this
# interval, piggybacking on ``RunContext.heartbeat()`` — a bot that runs
# for months never revisits ``open_run()``, so the heartbeat path is
# what keeps the DB bounded while live.
PURGE_INTERVAL_MS: Final[int] = 24 * 60 * 60 * 1000  # 1 day
# Event kind of the sync engine's binding book, written after every change of
# it (``OrderSyncEngine._persist_entry_book``). The newest one of a run is
# what a restart resumes the book from, so the retention purge keeps it
# however old it is (:meth:`BrokerStore.cleanup_old_data`).
ENTRY_BOOK_EVENT_KIND: Final[str] = 'entry_book_snapshot'
# Event kind of the binding book's fill cursors, one event per order id
# (the event's ``client_order_id`` column holds the cursor key, a client or a
# venue order id), written in the same transaction as the book they belong to
# (:meth:`RunContext.replace_keyed_events`). A write replaces only the cursors
# that changed, so the book event itself does not grow with the orders a
# long-open position cycles through. They are kept however old they are.
ENTRY_BOOK_CURSOR_EVENT_KIND: Final[str] = 'entry_book_fill_cursor'
# Event kind of an entry order's place in the order the binding book opened
# its bindings, one event per order id (the ``client_order_id`` column holds
# the key, a client or a venue order id; payload ``{'seq': n}``), written by
# the sync engine whenever a booked fill of the order opens a binding
# (``OrderSyncEngine._persist_entry_fill_order``). A restart that cannot
# resume the stored book rebuilds it in this order, the order the book
# settles an unbound close in. Replaced in place and pruned to the orders
# with a live journal row, they are kept however old they are.
ENTRY_FILL_ORDER_EVENT_KIND: Final[str] = 'entry_fill_order'
# Event kind of an entry held for its execution evidence, one event per intent
# key (the ``client_order_id`` column holds the key; payload ``{'order_ids':
# [...], 'since_ms': n}``): the entry's order is terminal at the venue and its
# terminal event did not say how much executed
# (``OrderSyncEngine._defer_entry_terminal_without_fill_evidence``). Written
# before the deferral returns and deleted once the evidence arrived, so a
# restart re-arms the hold (and the order mapping the evidence routes through)
# instead of dispatching the entry afresh. Kept however old it is.
ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND: Final[str] = 'entry_fill_evidence_hold'
# Event kind of the execution evidence of a held entry the sync engine received
# but may not have applied yet, one event per venue order id (the
# ``client_order_id`` column holds the order id; payload: the terminal event,
# ``sync_engine._fill_evidence_arrival_payload``). Written when the event is
# received, before it is queued, and deleted with its hold, so a process that
# stops before applying it settles the hold at its restart. Kept however old
# it is.
ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND: Final[str] = 'entry_fill_evidence_arrival'
# Event kind of the venue close the sync engine sends when an entry's execution
# evidence never arrived and the strategy asked to close or reverse the
# exposure it covers (``OrderSyncEngine._close_held_exposure_from_venue``), one
# event under the fixed key ``'close'`` (payload: the close attempts' pine ids,
# the held orders, the venue position read before the send, the request). Written
# before the close is sent and deleted once the venue shows the position closed
# or no hold is left, so a restart neither forgets that a close went out nor
# sends another one before reading the venue again. Kept however old it is.
HELD_EXECUTION_CLOSE_EVENT_KIND: Final[str] = 'held_execution_close'
# Event kind of a plugin's request that the sync engine hold an entry for its
# execution read from the venue (:meth:`RunContext.request_execution_hold`),
# one event per client order id (payload ``{'order_id': ..., 'intent_key':
# ..., 'requested_ts_ms': n}``): the dispatch provably landed on a venue order
# whose execution the stream will never report. The engine consumes it at its
# next sync and deletes it in the transaction that stores the hold
# (``OrderSyncEngine._consume_execution_hold_requests``), so a restart in
# between consumes it then. Kept however old it is.
EXECUTION_HOLD_REQUEST_EVENT_KIND: Final[str] = 'execution_hold_request'
# Keys per statement of :meth:`RunContext.replace_keyed_events`'s delete, under
# SQLite's bound-parameter limit.
_KEYED_EVENT_BATCH: Final[int] = 500


def _now_ms() -> int:
    """Current time in ms, UTC. Centralised so the time import lives in one place."""
    return int(time.time() * 1000)


def _fill_receipt_from_row(row: sqlite3.Row) -> 'FillReceipt':
    """A :class:`FillReceipt` from its ``fill_receipts`` row."""
    return FillReceipt(
        fill_id=row['fill_id'], booked=bool(row['booked']), fee=float(row['fee']),
        client_order_id=row['client_order_id'], order_id=row['order_id'],
        entry_id=row['entry_id'], qty=float(row['qty']), ts_ms=int(row['ts_ms']),
    )


def _gone_owner_instance(owner_lock: ProcessLifetimeLock) -> int | None:
    """Return the ``run_instance_id`` a taken owner lock's tag names.

    The lock is free, so the instance that wrote the tag no longer holds it:
    its process ended, or it closed its run.

    :return: The named ``run_instance_id``, or ``None`` when the lock is not
        held or carries no valid tag.
    """
    if not owner_lock.held:
        return None
    tag = owner_lock.read_tag()
    if tag is None:
        return None
    try:
        return int(tag)
    except ValueError:
        return None


# === Replay-result dataclasses =============================================

@dataclass(frozen=True)
class EnvelopeRecord:
    """Replay output for a live envelope.

    Same shape as the former ``state_store.EnvelopeRecord`` — the sync
    engine consumes it unchanged.
    """
    key: str
    bar_ts_ms: int
    retry_seq: int
    # The ``run_tag`` the envelope was dispatched under. Envelopes replay on
    # the logical ``run_id``, which a rotated bot (different script source,
    # hence a different tag) can share, so the tag is part of the dispatch
    # identity: rebuilding the coid with the CURRENT run's tag names an order
    # that never existed. ``None`` on rows written before the column existed;
    # the engine then falls back to its own tag.
    run_tag: str | None = None


@dataclass(frozen=True)
class PendingRecord:
    """Replay output for a parked dispatch.

    ``resolution`` is ``None`` while the dispatch is parked; it flips to
    ``'attached'`` or ``'rejected'`` once the plugin decides the outcome
    via a snapshot-recovery path (see
    :meth:`RunContext.record_resolution`). The engine consumes and
    deletes the row on the next
    :meth:`OrderSyncEngine._verify_pending_dispatches` cycle.

    ``dispatch_kind`` distinguishes a parked new dispatch
    (``'new'``: ``execute_entry`` / ``execute_exit`` / ``execute_close``)
    from a parked amend (``'modify'``: ``modify_entry`` /
    ``modify_exit``). On a ``'rejected'`` resolution the engine uses
    this to decide whether to clear the ``_active_intents`` /
    ``_order_mapping`` slot tied to a now-live exchange order (yes for
    new dispatches — no broker-side order ever materialised) or to
    keep the original mapping and only drop the parked envelope
    (modify case — the original order is still live and the next
    :meth:`OrderSyncEngine._diff_and_dispatch` re-emits a modify rather
    than a fresh order). Defaults to ``'new'`` for pre-v3 rows and any
    code path that did not specify the kind explicitly.

    ``parked_ts_ms`` is the row's park timestamp (epoch ms). For
    ``dispatch_kind='cancel_tentative'`` rows it carries the original
    cancel-tentative ``since_ts_ms`` anchor so a restart re-arms the
    stale-grace deadline without slippage (see
    :meth:`OrderSyncEngine._absorb_journal_retry_rows`).
    """
    key: str
    coid: str
    resolution: str | None = None
    dispatch_kind: str = 'new'
    order_ids: list[str] = field(default_factory=list)
    parked_ts_ms: int = 0


@dataclass
class OrderRow:
    """One row of the ``orders`` table, exposed to the caller.

    ``extras`` is already a parsed dict (decoded from JSON), not the raw
    string — so plugins can access broker-specific fields natively.
    """
    client_order_id: str
    plugin_name: str
    intent_key: str | None
    exchange_order_id: str | None
    symbol: str
    side: str
    qty: float
    filled_qty: float
    state: str
    from_entry: str | None
    pine_entry_id: str | None
    sl_level: float | None
    tp_level: float | None
    trailing_stop: bool
    trailing_distance: float | None
    created_ts_ms: int
    updated_ts_ms: int
    closed_ts_ms: int | None
    extras: dict = field(default_factory=dict)


@dataclass(frozen=True)
class FillReceipt:
    """The sync engine's durable receipt of one fill, keyed by its ``fill_id``.

    Written by the engine (:meth:`RunContext.record_fill_receipts`) in the
    transaction of the binding-book write that follows the booking
    (:meth:`~OrderSyncEngine._persist_entry_book`),
    so a receipt exists exactly when the store holds the engine's books with
    the fill in them. Read by plugins through :meth:`RunContext.fill_delivered`
    and :meth:`RunContext.fill_receipt`, and by the engine's duplicate-fill gate
    across restarts. Scoped to the logical ``run_id``: every process of the run
    sees it.

    :ivar fill_id: The fill's :attr:`~OrderEvent.fill_id`.
    :ivar booked: ``True`` once the engine took the fill itself (booked it, or
        decided it must not move the book); ``False`` while only a fee of it
        came through the fee channel (an :class:`~pynecore.core.broker.models.OrderEvent`
        of ``event_type`` ``'fee'``).
    :ivar fee: The commission the engine has accounted the fill id with: the
        last total reported for it, by its fill event or by a fee event.
    :ivar client_order_id: The client order id of the fill's order, when the
        event carried one. The retention purge keeps the receipt while a
        journal row of the run has this id.
    :ivar order_id: The venue order id of the fill's order. The retention
        purge keeps the receipt while a journal row of the run has this
        venue order id.
    :ivar entry_id: The Pine entry id of an entry-leg fill, ``None`` for any
        other fill. A restart restores the commission of the entry fills its
        adopted position still holds from these receipts
        (:meth:`~OrderSyncEngine._adopted_entry_commissions`).
    :ivar qty: The fill's quantity in the journal's unit
        (:attr:`~OrderEvent.journal_fill_qty`),
        ``0.0`` when only a fee of it was taken: what the fill added to its
        order row's ``filled_qty``, against which the row's still owned
        exposure prorates the fee.
    :ivar ts_ms: When the receipt was last written (epoch ms).
    """
    fill_id: str
    booked: bool
    fee: float
    client_order_id: str | None = None
    order_id: str | None = None
    entry_id: str | None = None
    qty: float = 0.0
    ts_ms: int = 0


@dataclass(frozen=True)
class SpotExecutionRow:
    """One row of the ``spot_executions`` ledger.

    Numeric fields stay canonical decimal *strings* at this layer — the
    :mod:`~pynecore.core.broker.spot_inventory` module owns the
    ``decimal.Decimal`` parse/serialize round trip; the storage layer
    never does float arithmetic on them.
    """
    fill_id: str
    exchange_order_id: str | None
    client_order_id: str | None
    side: str  # "buy" | "sell"
    base_delta: str
    quote_delta: str
    price: str
    fee_amount: str
    fee_currency: str
    ts_ms: int
    delivered: bool
    venue_seq: int | None = None
    retired: bool = False


@dataclass(frozen=True)
class SpotEpochRow:
    """One row of the ``spot_inventory_epoch`` table."""
    plugin_name: str
    account_id: str
    base_asset: str
    product_id: str
    epoch_seq: int
    foreign_baseline: str
    cursor_scope: str | None
    exec_cursor: str | None
    state: str  # "active" | "quarantined" | "taken" | "closed"
    created_ts_ms: int
    pending_conflict_ts_ms: int | None = None
    pending_conflict: dict | None = None
    reread_cursor: str | None = None
    reread_until_ms: int | None = None


@dataclass(frozen=True)
class QuarantineRow:
    """One row of the ``quarantines`` table: a quarantine latch of a logical run."""
    quarantine_id: str
    run_id: str
    kind: str
    reason: str
    intent_key: str | None
    context: dict | None
    entered_ts_ms: int
    resume_requested_ts_ms: int | None = None
    ended_ts_ms: int | None = None
    end_reason: str | None = None


# === Schema migrations =====================================================
#: The migration that created ``fill_receipts``: no fill before it has a receipt.
_FILL_RECEIPTS_VERSION: Final = 10

# This list is **append-only** — old tuples are never modified because
# they already represent state applied in production DBs. A new column
# or table arrives as a new tuple.
_MIGRATIONS: list[tuple[int, str, str]] = [
    (1, "initial schema", """
        CREATE TABLE _migrations (
            version       INTEGER PRIMARY KEY,
            applied_ts_ms INTEGER NOT NULL,
            description   TEXT NOT NULL
        );

        CREATE TABLE runs (
            run_instance_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id               TEXT NOT NULL,
            run_tag              TEXT NOT NULL,
            strategy_id          TEXT NOT NULL,
            script_path          TEXT NOT NULL,
            symbol               TEXT NOT NULL,
            timeframe            TEXT NOT NULL,
            account_id           TEXT NOT NULL,
            run_label            TEXT,
            plugin_name          TEXT NOT NULL,
            started_ts_ms        INTEGER NOT NULL,
            last_heartbeat_ts_ms INTEGER NOT NULL,
            ended_ts_ms          INTEGER
        );
        CREATE INDEX idx_runs_run_id    ON runs(run_id);
        CREATE INDEX idx_runs_active    ON runs(run_id)
            WHERE ended_ts_ms IS NULL;
        CREATE INDEX idx_runs_heartbeat ON runs(last_heartbeat_ts_ms)
            WHERE ended_ts_ms IS NULL;

        -- The 300000 ms (5 minute) threshold is HARD-CODED because SQLite
        -- does not support parameterised VIEWs. If STALE_THRESHOLD_MS
        -- changes, a new migration must DROP VIEW + CREATE VIEW.
        CREATE VIEW live_runs AS
            SELECT *
            FROM runs
            WHERE ended_ts_ms IS NULL
              AND last_heartbeat_ts_ms > (
                  CAST(strftime('%s', 'now') AS INTEGER) * 1000 - 300000
              );

        -- Envelopes and pending_verifications are scoped to the LOGICAL
        -- run_id, not run_instance_id — they are the broker-side
        -- idempotency anchors that every restart (new instance)
        -- inherits, because the same bot starts again with the same
        -- intents. Orders/order_refs/events, by contrast, are
        -- instance-scoped because they belong to the historical runs.
        CREATE TABLE envelopes (
            run_id           TEXT NOT NULL,
            intent_key       TEXT NOT NULL,
            bar_ts_ms        INTEGER NOT NULL,
            retry_seq        INTEGER NOT NULL,
            updated_ts_ms    INTEGER NOT NULL,
            PRIMARY KEY (run_id, intent_key)
        );

        CREATE TABLE pending_verifications (
            run_id           TEXT NOT NULL,
            client_order_id  TEXT NOT NULL,
            intent_key       TEXT NOT NULL,
            parked_ts_ms     INTEGER NOT NULL,
            PRIMARY KEY (run_id, client_order_id)
        );

        CREATE TABLE orders (
            run_instance_id    INTEGER NOT NULL,
            client_order_id    TEXT NOT NULL,
            plugin_name        TEXT NOT NULL,
            intent_key         TEXT,
            exchange_order_id  TEXT,
            symbol             TEXT NOT NULL,
            side               TEXT NOT NULL,
            qty                REAL NOT NULL,
            filled_qty         REAL DEFAULT 0.0,
            state              TEXT NOT NULL,
            from_entry         TEXT,
            pine_entry_id      TEXT,
            sl_level           REAL,
            tp_level           REAL,
            trailing_stop      INTEGER DEFAULT 0,
            trailing_distance  REAL,
            created_ts_ms      INTEGER NOT NULL,
            updated_ts_ms      INTEGER NOT NULL,
            closed_ts_ms       INTEGER,
            extras             TEXT,
            PRIMARY KEY (run_instance_id, client_order_id),
            FOREIGN KEY (run_instance_id) REFERENCES runs(run_instance_id)
        );
        CREATE INDEX idx_orders_live  ON orders(run_instance_id, symbol)
            WHERE closed_ts_ms IS NULL;
        CREATE INDEX idx_orders_entry ON orders(run_instance_id, from_entry)
            WHERE closed_ts_ms IS NULL;

        CREATE TABLE order_refs (
            run_instance_id  INTEGER NOT NULL,
            ref_type         TEXT NOT NULL,
            ref_value        TEXT NOT NULL,
            client_order_id  TEXT NOT NULL,
            created_ts_ms    INTEGER NOT NULL,
            PRIMARY KEY (run_instance_id, ref_type, ref_value),
            FOREIGN KEY (run_instance_id) REFERENCES runs(run_instance_id)
        );
        CREATE INDEX idx_order_refs_coid ON order_refs(run_instance_id, client_order_id);

        CREATE TABLE events (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            run_instance_id    INTEGER NOT NULL,
            ts_ms              INTEGER NOT NULL,
            plugin_name        TEXT NOT NULL,
            kind               TEXT NOT NULL,
            client_order_id    TEXT,
            exchange_order_id  TEXT,
            intent_key         TEXT,
            payload            TEXT,
            FOREIGN KEY (run_instance_id) REFERENCES runs(run_instance_id)
        );
        CREATE INDEX idx_events_run_ts  ON events(run_instance_id, ts_ms);
        CREATE INDEX idx_events_coid    ON events(run_instance_id, client_order_id);
        CREATE INDEX idx_events_kind_ts ON events(run_instance_id, kind, ts_ms);
    """),
    (2, "pending_verifications resolution column", """
        -- Plugin-driven resolution channel for parked dispatches whose
        -- exchange-side disposition the engine cannot observe via
        -- get_open_orders (e.g. position-attached brackets on Capital.com).
        -- The plugin's snapshot recovery writes 'attached' or 'rejected'
        -- here; OrderSyncEngine._verify_pending_dispatches consumes it on
        -- the next sync. NULL = still parked, default behaviour.
        ALTER TABLE pending_verifications
            ADD COLUMN resolution TEXT;
    """),
    (3, "pending_verifications dispatch_kind column", """
        -- Distinguishes a parked 'new' dispatch (execute_entry/exit/close)
        -- from a parked 'modify' dispatch (modify_entry/modify_exit). The
        -- 'rejected' path in OrderSyncEngine._consume_plugin_resolutions
        -- must NOT clear _active_intents/_order_mapping when the original
        -- exchange order is still live and only the amend failed —
        -- otherwise the next _diff_and_dispatch treats the Pine intent as
        -- brand new and re-dispatches via execute_*, creating a duplicate
        -- order alongside the still-live original. Default 'new' covers
        -- pre-migration rows and the unspecified-kind path.
        ALTER TABLE pending_verifications
            ADD COLUMN dispatch_kind TEXT NOT NULL DEFAULT 'new';
    """),
    (4, "pending_verifications order_ids column", """
        -- Stores the ``_order_mapping[key]`` snapshot at park time as a
        -- JSON array so a post-restart modify-rejected resolution can
        -- recover the original exchange order IDs and prevent a duplicate
        -- ``execute_*`` dispatch.
        ALTER TABLE pending_verifications
            ADD COLUMN order_ids TEXT NOT NULL DEFAULT '[]';
    """),
    (5, "spot inventory tables", """
        -- Append-only per-fill execution ledger for spot venues. The
        -- ``orders`` table keeps only a cumulative filled_qty and the
        -- ``events`` table is retention-purged; neither can reconstruct
        -- a spot position that has been open longer than the retention
        -- window, so spot inventory gets its own ledger that
        -- ``cleanup_old_data`` never touches. Numeric columns are
        -- canonical decimal STRINGS (see
        -- ``pynecore.core.broker.spot_inventory``) — float accumulation
        -- over crypto atoms is not acceptable.
        --
        -- The PK carries the venue's fill-id uniqueness dimension
        -- (account + product); ``run_id`` is deliberately NOT part of it
        -- so the same venue execution can never be booked under two
        -- logical runs. ``delivered`` is the engine-outbox marker: 0 =
        -- recorded but not yet handed to the sync engine (startup
        -- adoption folds such rows into the synthesized position).
        -- ``venue_seq`` is the venue's monotonic execution-sequence key
        -- (NULL when the venue exposes none); the fold orders by
        -- (ts_ms, venue_seq, fill_id) so a buy and a sell sharing one
        -- millisecond cannot replay in the wrong order and fabricate a
        -- false oversell.
        CREATE TABLE spot_executions (
            run_id            TEXT NOT NULL,
            account_id        TEXT NOT NULL,
            product_id        TEXT NOT NULL,
            fill_id           TEXT NOT NULL,
            exchange_order_id TEXT,
            client_order_id   TEXT,
            side              TEXT NOT NULL,
            base_delta        TEXT NOT NULL,
            quote_delta       TEXT NOT NULL,
            price             TEXT NOT NULL,
            fee_amount        TEXT NOT NULL,
            fee_currency      TEXT NOT NULL,
            ts_ms             INTEGER NOT NULL,
            venue_seq         INTEGER,
            delivered         INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (account_id, product_id, fill_id)
        );
        CREATE INDEX idx_spot_exec_fold
            ON spot_executions(run_id, account_id, product_id,
                               ts_ms, venue_seq, fill_id);

        -- Inventory epoch: the reconciliation baseline generation. The
        -- balance invariant is
        --   expected_total = foreign_baseline + bot_inventory(ledger)
        -- where foreign_baseline was frozen at epoch creation as
        -- (current_total - reconstructed bot inventory). ``exec_cursor``
        -- is the plugin's durable execution-history cursor; it may only
        -- advance in the transaction that recorded every execution
        -- before it. ``pending_conflict_*`` persist the runtime
        -- settlement-grace state so a crash loop cannot keep resetting
        -- the grace window and mask a real drift.
        CREATE TABLE spot_inventory_epoch (
            run_id                 TEXT NOT NULL,
            plugin_name            TEXT NOT NULL,
            account_id             TEXT NOT NULL,
            base_asset             TEXT NOT NULL,
            product_id             TEXT NOT NULL,
            epoch_seq              INTEGER NOT NULL,
            foreign_baseline       TEXT NOT NULL,
            cursor_scope           TEXT,
            exec_cursor            TEXT,
            state                  TEXT NOT NULL,
            created_ts_ms          INTEGER NOT NULL,
            pending_conflict_ts_ms INTEGER,
            pending_conflict       TEXT,
            PRIMARY KEY (run_id, product_id, epoch_seq)
        );

        -- Atomic ownership claim: one active logical run per
        -- (plugin, account, base asset). The UNIQUE constraint turns
        -- check-then-act races into a hard conflict; an expired
        -- heartbeat is taken over. ``run_instance_id`` is the PHYSICAL
        -- claimant (run_id is reused across restarts by design) — a
        -- resumed zombie whose run_id still matches but whose instance
        -- does not cannot steal the lease back, and its heartbeat
        -- becomes a detected no-op. ``quote_asset`` lets the claim
        -- reject a base-vs-quote overlap (another live run trading the
        -- shared asset as cash) before it silently mutates this run's
        -- balance invariant. Scope caveat: the constraint is local to
        -- this SQLite file — a bot started from another workdir/machine
        -- is only DETECTED by the balance invariant, not prevented here.
        -- No FK on ``run_instance_id``: the lease outlives its run row on
        -- purpose (retention may purge an ended run while a not-yet-taken
        -- -over lease still points at it), and the claim path resolves a
        -- missing prior run as "not live" (takeover permitted) rather
        -- than relying on referential integrity.
        CREATE TABLE spot_asset_owner (
            plugin_name     TEXT NOT NULL,
            account_id      TEXT NOT NULL,
            base_asset      TEXT NOT NULL,
            quote_asset     TEXT NOT NULL,
            run_id          TEXT NOT NULL,
            run_instance_id INTEGER NOT NULL,
            claimed_ts_ms   INTEGER NOT NULL,
            heartbeat_ts_ms INTEGER NOT NULL,
            UNIQUE (plugin_name, account_id, base_asset)
        );
    """),
    (6, "spot_executions retired column", """
        -- Startup quarantine recovery closes the corrupt stretch of the
        -- ledger by flagging its rows retired: they stay on disk as the
        -- audit trail, but the inventory fold excludes them, so the
        -- fresh epoch (baseline = the venue's actual balance) starts
        -- from a clean zero bot inventory. The fill-id primary key still
        -- dedups venue re-serves against retired rows.
        ALTER TABLE spot_executions
            ADD COLUMN retired INTEGER NOT NULL DEFAULT 0;
    """),
    (7, "envelopes run_tag column", """
        -- The run_tag an envelope was dispatched under. Envelopes replay
        -- on the logical run_id, which a rotated bot with a different
        -- script source (and therefore a different tag) can share, so a
        -- coid rebuilt from the anchor with the current run's tag names an
        -- order that never existed. NULL on pre-existing rows: the engine
        -- falls back to its own tag for those.
        ALTER TABLE envelopes
            ADD COLUMN run_tag TEXT;
    """),
    (8, "quarantines table", """
        -- One row per quarantine latch of a logical run. Keyed by run_id,
        -- not run_instance_id: an external-intervention quarantine must
        -- survive every restart (systemd, crash, deploy, node move) until
        -- an operator resumes it. ``pyne broker resume`` stamps
        -- resume_requested_ts_ms from another process; the live bot (or
        -- the next start) consumes the request and stamps ended_ts_ms.
        CREATE TABLE quarantines (
            quarantine_id          TEXT PRIMARY KEY,
            run_id                 TEXT NOT NULL,
            kind                   TEXT NOT NULL,
            reason                 TEXT NOT NULL,
            intent_key             TEXT,
            context                TEXT,
            entered_ts_ms          INTEGER NOT NULL,
            resume_requested_ts_ms INTEGER,
            ended_ts_ms            INTEGER,
            end_reason             TEXT
        );
        CREATE INDEX idx_quarantines_open
            ON quarantines (run_id) WHERE ended_ts_ms IS NULL;
    """),
    (9, "spot_inventory_epoch reread window columns", """
        -- The execution span a foreign-holdings re-anchor kept its cursor
        -- on: every reconcile reads the history again from
        -- ``reread_cursor`` until ``reread_until_ms``, so a fill of the
        -- bot's own the venue indexes late is still booked. Persisted with
        -- the epoch the re-anchor creates, so a restart inside the window
        -- keeps reading the span instead of advancing past it. NULL
        -- ``reread_until_ms`` = no window.
        ALTER TABLE spot_inventory_epoch
            ADD COLUMN reread_cursor TEXT;
        ALTER TABLE spot_inventory_epoch
            ADD COLUMN reread_until_ms INTEGER;
    """),
    (_FILL_RECEIPTS_VERSION, "fill_receipts table", """
        -- The sync engine's durable receipt of every fill it took, keyed by
        -- the venue's fill id on the LOGICAL run_id (a restart is a new
        -- instance of the same run and must see the receipts of the
        -- earlier ones). Written in the transaction of the binding-book
        -- write that follows the booking. ``booked`` 0 = only a fee of the
        -- fill came through the fee channel; ``fee`` = the commission the
        -- engine accounted the fill id with. ``client_order_id`` /
        -- ``order_id`` tie the receipt to its journal row for retention.
        CREATE TABLE fill_receipts (
            run_id           TEXT NOT NULL,
            fill_id          TEXT NOT NULL,
            booked           INTEGER NOT NULL,
            fee              REAL NOT NULL,
            client_order_id  TEXT,
            order_id         TEXT,
            ts_ms            INTEGER NOT NULL,
            PRIMARY KEY (run_id, fill_id)
        );
        CREATE INDEX idx_fill_receipts_ts ON fill_receipts (ts_ms);
    """),
    (11, "operator_close_decisions table", """
        -- The operator's decision on a held partial-bracket close whose
        -- outcome no venue record settles: did the close execute on the
        -- venue (executed 1) or not (executed 0). Written by
        -- ``pyne broker resume --close-executed / --close-not-executed``
        -- from another process, together with the resume request; read by
        -- the restarted bot of the LOGICAL run_id, which settles the held
        -- leg with it. ``applied_ts_ms`` is stamped once a bot applied it.
        CREATE TABLE operator_close_decisions (
            run_id          TEXT NOT NULL,
            close_coid      TEXT NOT NULL,
            executed        INTEGER NOT NULL,
            quarantine_id   TEXT NOT NULL,
            recorded_ts_ms  INTEGER NOT NULL,
            applied_ts_ms   INTEGER,
            PRIMARY KEY (run_id, close_coid)
        );
    """),
    (12, "fill_receipts entry_id and qty columns", """
        -- Which entry a fill opened (``entry_id``: the Pine entry id of an
        -- entry-leg fill, NULL for any other fill) and the quantity it added
        -- to its order row's ``filled_qty`` (``qty``, journal unit; 0 while
        -- only a fee of it was taken). A restart restores the commission of
        -- the entry fills its adopted position still holds from them.
        ALTER TABLE fill_receipts
            ADD COLUMN entry_id TEXT;
        ALTER TABLE fill_receipts
            ADD COLUMN qty REAL NOT NULL DEFAULT 0;
    """),
    (13, "drop operator_close_decisions", """
        -- A held partial-bracket close is settled from the venue's order
        -- history (``BrokerPlugin.fetch_order_execution``).
        DROP TABLE operator_close_decisions;
    """),
    (14, "strategy statistics tables", """
        -- The strategy statistics of a LOGICAL run, so ``strategy.netprofit``,
        -- ``strategy.closedtrades`` and the rest continue across restarts and
        -- server moves. ``strategy_state`` holds the aggregates and the open
        -- trades (one row per run, replaced in place, never purged: the
        -- aggregates outlive every closed-trade row). ``strategy_closed_trades``
        -- holds the closed-trade history, ``trade_no`` the trade's 1-based
        -- place among every trade the run closed: the trades the engine still
        -- keeps (the newest 9000 within the retention, and older ones a late
        -- fee may still change). Both are written in the transaction of the
        -- binding-book write that books the fills; the engine deletes the rows
        -- of the trades it folded into the aggregates.
        CREATE TABLE strategy_state (
            run_id   TEXT PRIMARY KEY,
            payload  TEXT NOT NULL,
            ts_ms    INTEGER NOT NULL
        );
        CREATE TABLE strategy_closed_trades (
            run_id        TEXT NOT NULL,
            trade_no      INTEGER NOT NULL,
            exit_time_ms  INTEGER NOT NULL,
            payload       TEXT NOT NULL,
            PRIMARY KEY (run_id, trade_no)
        );
        CREATE INDEX idx_strategy_closed_trades_exit
            ON strategy_closed_trades (exit_time_ms);
    """),
]


def _apply_migrations(conn: sqlite3.Connection) -> None:
    """Migrate the schema from ``PRAGMA user_version`` up to the latest.

    :param conn: An open ``sqlite3.Connection``. The function opens
        transaction blocks on the connection; the caller must be in a
        transaction-free state (``conn.isolation_level`` at its default
        ``""``).
    """
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    for version, description, sql in _MIGRATIONS:
        if version <= current:
            continue
        # ``executescript`` COMMITs any pending transaction on entry and
        # adds NO implicit transaction control of its own — a plain
        # ``with conn`` around it would be committed away before the DDL
        # runs, leaving each statement in its own autocommit span. A
        # crash between two CREATEs would then leave a half-built schema
        # while ``user_version`` stays put, and the retry would fail
        # permanently on the already-existing table. So the atomicity is
        # embedded IN the script: BEGIN IMMEDIATE ... COMMIT wraps the
        # DDL, the ``_migrations`` bookkeeping and the ``user_version``
        # bump (all three transactional, verified — a rolled-back script
        # leaves ``user_version`` untouched). The ``_migrations`` table
        # is created inside migration 1's own script, so the INSERT is
        # safe on the very first invocation too.
        desc_literal = description.replace("'", "''")
        script = (
            "BEGIN IMMEDIATE;\n"
            f"{sql}\n"
            "INSERT INTO _migrations (version, applied_ts_ms, description) "
            f"VALUES ({version}, {_now_ms()}, '{desc_literal}');\n"
            f"PRAGMA user_version = {version};\n"
            "COMMIT;"
        )
        try:
            conn.executescript(script)
        except Exception:
            # The script aborted with its transaction still open; roll
            # the partial schema (and the version bump) back so a retry
            # starts from a clean, consistent state.
            if conn.in_transaction:
                conn.rollback()
            raise
        _log.info("broker storage migrated to version %d (%s)", version, description)


_LIVE_RUNS_VIEW_SQL = f"""\
CREATE VIEW live_runs AS
    SELECT *
    FROM runs
    WHERE ended_ts_ms IS NULL
      AND last_heartbeat_ts_ms > (
          CAST(strftime('%s', 'now') AS INTEGER) * 1000 - {STALE_THRESHOLD_MS}
      )"""


def _heal_live_runs_view(conn: sqlite3.Connection) -> None:
    """Recreate the ``live_runs`` VIEW when its stored staleness threshold
    drifts from :data:`STALE_THRESHOLD_MS`.

    The migration that created the VIEW baked the threshold in as a
    literal (SQLite cannot parameterise a VIEW), and the migration list
    is append-only history — so a later change to
    :data:`STALE_THRESHOLD_MS` would silently leave existing DBs
    filtering on the old value. Healing outside the migration chain keeps
    every DB consistent with the running code without a schema-version
    bump. The membership check is the no-op fast path: matching DBs are
    not write-locked on open.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'view' AND name = 'live_runs'"
    ).fetchone()
    if row is not None and f"- {STALE_THRESHOLD_MS}" in row[0]:
        return
    with conn:
        conn.execute("DROP VIEW IF EXISTS live_runs")
        conn.execute(_LIVE_RUNS_VIEW_SQL)
    _log.info("broker storage live_runs VIEW recreated with stale threshold %d ms",
              STALE_THRESHOLD_MS)


# === BrokerStore ===========================================================

class TransactionRollbackError(Exception):
    """Raised at the outermost :meth:`BrokerStore.transaction` boundary when
    a nested level exited exceptionally and the exception was swallowed
    *inside* the span.

    The whole span was rolled back — none of its writes committed. A caller
    that swallowed an inner failure and kept going therefore does NOT get a
    silently-successful ``with`` block; this error signals the discarded
    span so it cannot mistake it for a commit. Chained (``from``) the first
    nested exception.
    """


class _TransactionAborted(Exception):
    """Internal sentinel forcing the outermost ``transaction()`` span to
    roll back.

    A nested ``transaction()`` level that exits with an exception marks the
    whole span rollback-only; if the exception is then swallowed *inside*
    the outer block, the outermost ``with conn:`` would otherwise see no
    exception and COMMIT the partial work. Raising this sentinel just before
    the outer block would commit makes ``sqlite3`` roll back instead; the
    outermost level converts it into a :class:`TransactionRollbackError`.
    """


class BrokerStore:
    """Unified SQLite broker-state store for one workdir.

    Construction opens the DB, applies migrations and sets up the
    WAL + crash-safe PRAGMAs. Every ``open_run()`` returns a fresh
    :class:`RunContext` — every actual data movement goes through it.

    :param path: Absolute path of the SQLite file. The parent directory
        is created automatically.
    :param plugin_name: The BrokerPlugin's ``plugin_name`` attribute
        (e.g. ``"Capital.com"``). Every ``events`` / ``orders`` row
        carries this value so a multi-plugin workdir can be filtered.
    :param retention_days: How many days historical rows are kept
        (:meth:`cleanup_old_data`); ``brokers.toml``'s
        ``retention_days``. At least 1.
    :raises ValueError: When ``retention_days`` is below 1.
    """

    def __init__(self, path: Path | str, *, plugin_name: str,
                 retention_days: int = RETENTION_DAYS) -> None:
        if isinstance(retention_days, bool) or not isinstance(retention_days, int) \
                or retention_days < 1:
            raise ValueError(
                f"retention_days must be a whole number of days, at least 1, "
                f"got {retention_days!r}",
            )
        self._path = Path(path)
        self._plugin_name = plugin_name
        self._retention_days = retention_days
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # The connection is shared by the run thread and the broker
        # event-loop thread (``check_same_thread=False``). ``sqlite3``'s
        # implicit-transaction state is connection-global, so every
        # BEGIN…COMMIT span must be serialized through this re-entrant
        # lock — see :meth:`transaction`.
        self._lock = threading.RLock()
        # Same-thread nesting depth of :meth:`transaction` — only the
        # outermost level opens the real BEGIN…COMMIT span. Guarded by
        # ``_lock`` (re-entrant), so cross-thread spans stay serialized.
        self._txn_depth = 0
        # Set when any nested :meth:`transaction` level exits with an
        # exception; forces the outermost span to roll back even if the
        # exception was swallowed inside the outer block. ``_txn_rollback_cause``
        # holds the first such exception, chained into the surfaced
        # :class:`TransactionRollbackError`.
        self._txn_rollback_only = False
        self._txn_rollback_cause: BaseException | None = None
        # Gate for :meth:`maybe_cleanup_old_data` — 0 means the first
        # caller (``open_run``) purges immediately.
        self._last_purge_ms = 0
        # Owner locks of the runs this store opened and has not closed yet.
        # Holding the reference keeps the lock alive; :meth:`close` releases
        # every lock left, since no run of a closed store can be driven.
        self._owner_locks: set[ProcessLifetimeLock] = set()
        # Set by :meth:`close`; the closed connection stays referenced so a
        # late use raises sqlite3's own error instead of touching ``None``.
        self._closed = False
        # ``isolation_level=""`` = default; we open explicit transactions
        # via :meth:`transaction` (which wraps ``with conn:``). The
        # sqlite3 module's autocommit mode is not what it looks like at
        # first glance — the default behaviour is to start an implicit
        # BEGIN before DML and close it on the next commit. That fits our
        # needs.
        # noinspection PyTypeChecker
        self._conn: sqlite3.Connection = sqlite3.connect(
            str(self._path),
            isolation_level="",
            check_same_thread=False,
            timeout=5.0,
        )
        # ``sqlite3.Row`` returns columns accessible by name — the
        # query helpers stay position-insensitive, so adding a column
        # later is easy.
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        _apply_migrations(self._conn)
        _heal_live_runs_view(self._conn)

    @property
    def retention_days(self) -> int:
        """How many days historical rows are kept (:meth:`cleanup_old_data`)."""
        return self._retention_days

    def retention_cutoff_ms(self) -> int:
        """The wall-clock time (epoch ms) a row older than which the retention purge drops."""
        return _now_ms() - self._retention_days * 86_400_000

    def _configure_pragmas(self) -> None:
        """Configure WAL + crash-safety + FK + busy-timeout."""
        # WAL: concurrent read + single writer.
        self._conn.execute("PRAGMA journal_mode=WAL")
        # FULL: every commit is synced before it returns. Under NORMAL a WAL
        # commit is durable only after the next checkpoint, so a host crash
        # loses the newest commits — among them the persist-first row of an
        # order already sent to the venue, which then lives on as an
        # exposure no journal owns.
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        # 5 s wait on lock collision — rare with a single writer, but
        # parallel debug-CLI invocations can trigger it.
        self._conn.execute("PRAGMA busy_timeout=5000")

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialized write transaction over the shared connection.

        The connection is shared by the run thread (per-bar
        :meth:`OrderSyncEngine.sync` → ``record_envelope`` etc.) and the
        broker event-loop thread (``watch_orders`` PUSH events →
        ``log_event`` / ``upsert_order`` / ``set_filled``). ``sqlite3``'s
        implicit-transaction state is connection-global: two overlapping
        ``with conn:`` blocks let one thread's COMMIT close the other's
        transaction, so the late COMMIT raises ``OperationalError: cannot
        commit - no transaction is active``. The re-entrant lock makes
        each BEGIN…COMMIT span mutually exclusive across the two threads.

        Standalone reads must also take the lock — see :meth:`read_lock`.
        They open no transaction of their own, but transaction visibility
        is connection-global: a read issued while the writer thread is
        mid-transaction sees that writer's uncommitted rows, and a later
        writer rollback leaves the reader having acted on phantom data.

        **Nestable on the same thread.** A ``transaction()`` block opened
        inside another one joins the outer span instead of opening (and
        prematurely committing) its own — sqlite3's connection context
        manager is not nesting-safe, so only the outermost level runs the
        real ``with conn:``. Composite writers (e.g. the disappearance
        tracker's confirm-outcome apply) rely on this to wrap several
        existing single-transaction helpers into one atomic span.

        **All-or-nothing under swallowed inner exceptions.** An exception
        anywhere inside the span rolls back the whole outer span — even
        when a caller catches it *inside* the outer block. A nested level
        that exits exceptionally marks the span rollback-only; the
        outermost level then rolls back instead of committing the partial
        work and raises :class:`TransactionRollbackError` at its boundary
        so the caller cannot mistake the discarded span for a commit.
        Recovering from an inner failure and continuing to write in the
        same span is therefore impossible by design — start a fresh
        (non-nested) span for work that must survive.
        """
        with self._lock:
            if self._txn_depth > 0:
                self._txn_depth += 1
                try:
                    yield self._conn
                except BaseException as exc:
                    self._txn_rollback_only = True
                    if self._txn_rollback_cause is None:
                        self._txn_rollback_cause = exc
                    raise
                finally:
                    self._txn_depth -= 1
            else:
                self._txn_depth = 1
                self._txn_rollback_only = False
                self._txn_rollback_cause = None
                try:
                    with self._conn:
                        yield self._conn
                        if self._txn_rollback_only:
                            raise _TransactionAborted
                except _TransactionAborted:
                    cause = self._txn_rollback_cause
                    raise TransactionRollbackError(
                        "nested transaction level failed and was swallowed "
                        "inside the span; the whole span was rolled back"
                    ) from cause
                finally:
                    self._txn_depth = 0
                    self._txn_rollback_only = False
                    self._txn_rollback_cause = None

    @contextlib.contextmanager
    def immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        """A write transaction that takes the DB write lock UP FRONT.

        :meth:`transaction` opens a DEFERRED span (sqlite3's ``with
        conn:``), so a check-then-insert reads under a shared snapshot and
        two SEPARATE connections to the same file can both pass the
        pre-write check before either writes — a real hazard for the
        base-vs-quote exclusion in :meth:`RunContext.claim_spot_asset`,
        which the per-store re-entrant lock cannot prevent because it only
        serializes users of ONE connection. ``BEGIN IMMEDIATE`` acquires
        the database write lock before the first read, so a concurrent
        claimant on another connection blocks (up to ``busy_timeout``) and
        then reads the first claim's committed rows.

        Top-level only — it must not nest inside an open
        :meth:`transaction` span (a raised :class:`RuntimeError` guards
        that).
        """
        with self._lock:
            if self._txn_depth > 0:
                raise RuntimeError(
                    "immediate_transaction() cannot nest inside an open "
                    "transaction span"
                )
            # At depth 0 the store holds no span of its own, but sqlite3's
            # legacy isolation may have a dangling implicit transaction
            # from a bare ``execute`` (the deferred ``with conn:`` path
            # would have committed it on exit) — settle it before the
            # explicit BEGIN, which cannot nest.
            if self._conn.in_transaction:
                self._conn.commit()
            self._conn.execute("BEGIN IMMEDIATE")
            self._txn_depth = 1
            try:
                yield self._conn
            except BaseException:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()
            finally:
                self._txn_depth = 0

    @contextlib.contextmanager
    def read_lock(self) -> Iterator[sqlite3.Connection]:
        """Serialize a standalone read against the concurrent writer.

        Reads open no transaction, but they share the connection with the
        writer thread, and SQLite's transaction visibility is
        connection-global: a read issued mid-write sees the writer's
        uncommitted rows, and a subsequent writer rollback leaves the
        reader having acted on phantom data. Holding :attr:`~BrokerStore._lock` for the
        fetch closes that window. The lock is re-entrant, so a read nested
        inside a :meth:`transaction` block on the same thread is safe.

        Fetch eagerly inside the block (``fetchone`` / ``fetchall``) so the
        lock is not held while the caller processes rows.
        """
        with self._lock:
            yield self._conn

    # --- Lifecycle ---------------------------------------------------------

    @property
    def path(self) -> Path:
        return self._path

    @property
    def plugin_name(self) -> str:
        return self._plugin_name

    def close(self) -> None:
        """Release the owner locks of the runs left open and close the connection.

        The connection closes under :attr:`~BrokerStore._lock`, like every other
        use of it: a read or write still running on the broker event-loop
        thread finishes first, and one arriving later raises
        :class:`sqlite3.ProgrammingError` on the closed connection. Closing it
        under a statement another thread is stepping crashes the interpreter.

        Repeated calls are no-ops.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            owner_locks, self._owner_locks = self._owner_locks, set()
        try:
            with contextlib.ExitStack() as releases:
                for owner_lock in owner_locks:
                    releases.callback(owner_lock.release)
        finally:
            with self._lock:
                self._conn.close()

    def __enter__(self) -> 'BrokerStore':
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # --- Run lifecycle -----------------------------------------------------

    def open_run(
            self,
            identity: RunIdentity,
            *,
            script_source: str,
            script_path: str | Path = "",
    ) -> 'RunContext':
        """Open a new run instance.

        A previous instance of the same ``run_id`` that died without closing
        its row (a crash, ``SIGKILL``, a power loss) blocks the run until its
        heartbeat expires, unless its process is proven gone. The proof is
        the run's owner lock: every instance holds a
        :class:`ProcessLifetimeLock` for its ``run_id`` while it lives (in a
        ``.run-locks`` directory next to the DB file) and records its
        ``run_instance_id`` in the lock's tag. A lock that can be taken while
        its tag names a live row proves the owner of that row gone.

        Five steps in a single transaction:

        1. Stale-run cleanup: every row marked alive whose
           ``last_heartbeat_ts_ms`` has expired is closed by setting
           ``ended_ts_ms`` and gets a ``stale_run_cleaned`` event.
        2. Gone-owner cleanup: the live row the taken owner lock's tag names
           is closed the same way, at once.
        3. Live-collision check: if a live row with the same ``run_id``
           still exists after cleanup, raise ``RuntimeError``.
        4. INSERT a new ``runs`` row.
        5. Order adoption: every live order
           (``closed_ts_ms IS NULL``) and its ``order_refs`` rows
           that still belong to a previous (now ended) instance of the
           same logical ``run_id`` get re-pointed to the fresh
           ``run_instance_id`` and audited via an ``order_adopted``
           event. Without this step, ``iter_live_orders`` /
           :func:`~pynecore.core.broker.store_helpers.find_pending_dispatch`
           would not see pending dispatches left behind by a crashed
           instance, and :meth:`DispatchJournal.recover_pending` would
           return an empty result after a real restart.

        After the commit the new instance records its ``run_instance_id`` in
        the owner lock's tag. :meth:`RunContext.close` releases the lock, and
        so does :meth:`close` for every run left open. The adopted rows whose
        dispatch was still pending are the new context's inherited
        dispatches (:meth:`RunContext.is_inherited_dispatch`): the new
        instance has written nothing yet, so every pending row it holds now
        was left by an earlier process.

        :param identity: Logical identity of the run
            (strategy, symbol, ...).
        :param script_source: Full source of the Pine script — fed into
            ``run_tag`` generation.
        :param script_path: Path to the script file (audit metadata
            only; empty string is allowed).
        :raises RuntimeError: If a live run already exists with the
            same ``run_id``.
        :return: A freshly opened :class:`RunContext`.
        """
        run_id = identity.run_id
        run_tag = identity.make_run_tag(script_source)
        owner_lock = self._acquire_owner_lock(run_id)
        try:
            run_instance_id = self._open_run_inside_lock(
                identity, run_tag=run_tag, script_path=script_path,
                gone_owner=_gone_owner_instance(owner_lock),
            )
        except BaseException:
            self._release_owner_lock(owner_lock)
            raise
        self._record_owner(owner_lock, run_instance_id)

        # Retention purge piggybacks on startup; the other trigger is
        # the daily gate in :meth:`RunContext.heartbeat`. Outside the
        # main transaction — a purge failure must not block the run.
        self.maybe_cleanup_old_data()

        return RunContext(
            run_id=run_id,
            run_instance_id=run_instance_id,
            run_tag=run_tag,
            _store=self,
            _owner_lock=owner_lock,
            _inherited_dispatches=self._pending_dispatch_coids(run_instance_id),
        )

    # noinspection SqlResolve
    def _pending_dispatch_coids(self, run_instance_id: int) -> set[str]:
        """Client order ids of an instance's live rows whose dispatch is pending.

        :param run_instance_id: The instance whose rows are read.
        :return: The ids of its live rows in a
            :data:`~pynecore.core.broker.store_helpers.PENDING_DISPATCH_STATES`
            state.
        """
        states = sorted(PENDING_DISPATCH_STATES)
        placeholders = ','.join('?' * len(states))
        with self.read_lock() as conn:
            rows = conn.execute(
                "SELECT client_order_id FROM orders "
                "WHERE run_instance_id = ? AND closed_ts_ms IS NULL "
                f"  AND state IN ({placeholders})",
                (run_instance_id, *states),
            ).fetchall()
        return {row['client_order_id'] for row in rows}

    def _open_run_inside_lock(
            self,
            identity: RunIdentity,
            *,
            run_tag: str,
            script_path: str | Path,
            gone_owner: int | None,
    ) -> int:
        """Run the transaction of :meth:`open_run` and return the new ``run_instance_id``.

        :param gone_owner: The ``run_instance_id`` whose process the owner
            lock proved gone, or ``None``.
        """
        run_id = identity.run_id
        now = _now_ms()

        with self.transaction():
            # (1) Stale cleanup — close every expired live row
            self._cleanup_stale_runs_inside_tx(now=now)

            # (2) Gone-owner cleanup — the owner lock proved the process of
            #     this row gone, so its heartbeat need not expire first
            if gone_owner is not None:
                self._end_run_of_gone_owner_inside_tx(
                    now=now, run_id=run_id, run_instance_id=gone_owner,
                )

            # (3) Collision check AFTER cleanup
            row = self._conn.execute(
                "SELECT run_instance_id, last_heartbeat_ts_ms FROM runs "
                "WHERE run_id = ? AND ended_ts_ms IS NULL",
                (run_id,),
            ).fetchone()
            if row is not None:
                raise RuntimeError(
                    f"Active run_id already exists: {run_id!r} "
                    f"(run_instance_id={row['run_instance_id']}, "
                    f"last_heartbeat={row['last_heartbeat_ts_ms']}). "
                    f"Pass `--run-label`, or stop the previous instance."
                )

            # (4) INSERT a new instance
            cur = self._conn.execute(
                "INSERT INTO runs ("
                "  run_id, run_tag, strategy_id, script_path, symbol, timeframe,"
                "  account_id, run_label, plugin_name,"
                "  started_ts_ms, last_heartbeat_ts_ms"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id, run_tag,
                    identity.strategy_id, str(script_path),
                    identity.symbol, identity.timeframe,
                    identity.account_id, identity.label,
                    self._plugin_name,
                    now, now,
                ),
            )
            run_instance_id = cur.lastrowid
            if run_instance_id is None:
                # Theoretical case: AUTOINCREMENT always returns a
                # lastrowid; handled only to keep the static analyzer
                # happy.
                raise RuntimeError("sqlite3 lastrowid is None after INSERT")

            # (5) Adopt orphan live orders + refs left behind by previous
            #     instances of the same run_id (crash recovery).
            self._adopt_orphan_rows_inside_tx(
                now=now,
                new_run_instance_id=run_instance_id,
                run_id=run_id,
            )
        return run_instance_id

    def _acquire_owner_lock(self, run_id: str) -> ProcessLifetimeLock:
        """Try to take the owner lock of ``run_id``; the result may not hold it.

        A lock another live instance holds, or one the file system cannot
        provide, leaves the run on the heartbeat semantics alone.
        """
        digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:32]
        owner_lock = ProcessLifetimeLock(
            self._path.with_name(self._path.name + ".run-locks") / f"{digest}.lock"
        )
        if owner_lock.try_acquire():
            with self._lock:
                self._owner_locks.add(owner_lock)
        return owner_lock

    def _release_owner_lock(self, owner_lock: ProcessLifetimeLock) -> None:
        """Release one owner lock and forget it."""
        with self._lock:
            self._owner_locks.discard(owner_lock)
        owner_lock.release()

    @staticmethod
    def _record_owner(owner_lock: ProcessLifetimeLock, run_instance_id: int) -> None:
        """Name the new instance in the owner lock's tag for its successor."""
        if not owner_lock.held:
            return
        try:
            owner_lock.write_tag(str(run_instance_id))
        except OSError as error:
            _log.warning(
                "broker storage: cannot record the owner of run_instance_id=%d "
                "(%s); a restart after a crash of this run waits until its "
                "heartbeat expires", run_instance_id, error,
            )

    def _end_run_of_gone_owner_inside_tx(
            self, *, now: int, run_id: str, run_instance_id: int,
    ) -> None:
        """Close the live row whose process the owner lock proved gone.

        Caller owns the surrounding :meth:`transaction` block. A row that is
        already closed, or belongs to another ``run_id``, is left alone.
        """
        row = self._conn.execute(
            "SELECT last_heartbeat_ts_ms FROM runs "
            "WHERE run_instance_id = ? AND run_id = ? AND ended_ts_ms IS NULL",
            (run_instance_id, run_id),
        ).fetchone()
        if row is None:
            return
        last_hb = row['last_heartbeat_ts_ms']
        self._end_dead_run_inside_tx(
            now=now, run_instance_id=run_instance_id, run_id=run_id,
            last_hb=last_hb, reason='owner_process_gone',
        )
        # A crash recovery the restart handles by itself: nothing for the
        # operator to do, so INFO, not WARNING.
        _log.info(
            "broker storage: the process of run_instance_id=%d run_id=%r is "
            "gone (last heartbeat %d); taking its run over",
            run_instance_id, run_id, last_hb,
        )

    def _end_dead_run_inside_tx(
            self, *, now: int, run_instance_id: int, run_id: str, last_hb: int,
            reason: str,
    ) -> None:
        """Close a dead instance's row at its last heartbeat and audit it.

        Caller owns the surrounding :meth:`transaction` block.

        :param reason: ``heartbeat_expired`` or ``owner_process_gone``, stored
            in the ``stale_run_cleaned`` event's payload.
        """
        self._conn.execute(
            "UPDATE runs SET ended_ts_ms = ? WHERE run_instance_id = ?",
            (last_hb, run_instance_id),
        )
        self._conn.execute(
            "INSERT INTO events ("
            "  run_instance_id, ts_ms, plugin_name, kind, payload"
            ") VALUES (?, ?, ?, ?, ?)",
            (
                run_instance_id, now, self._plugin_name, 'stale_run_cleaned',
                json.dumps({
                    'run_id': run_id,
                    'last_heartbeat_ts_ms': last_hb,
                    'cleaned_at_ts_ms': now,
                    'reason': reason,
                }),
            ),
        )

    def _adopt_orphan_rows_inside_tx(
            self, *, now: int, new_run_instance_id: int, run_id: str,
    ) -> int:
        """Re-point live orders + refs from previous instances onto the new one.

        Caller owns the surrounding :meth:`transaction` block. Idempotent
        for an empty input (no orphan rows → no-op). Every adopted COID
        gets a per-row ``order_adopted`` audit event tied to the new
        ``run_instance_id`` (the new owner), with a payload carrying the
        ``prior_run_instance_id`` and ``prior_state`` for forensics.

        Adoption only touches rows whose ``closed_ts_ms IS NULL`` — a
        properly finalised order stays linked to the instance that
        finalised it. ``order_refs`` rows for adopted COIDs follow the
        same migration; refs for already-closed orders are left alone
        (they will be cleaned up by the standard
        :meth:`RunContext.close_order` path). A live row already in the
        terminal :data:`STATE_REJECTED` is closed in its prior instance
        (``order_adopt_terminal_closed`` audit event) instead of adopted.

        :return: Count of adopted COIDs (useful for tests / diagnostics).
        """
        all_orphan_rows = self._conn.execute(
            "SELECT o.run_instance_id AS prior_run_instance_id, "
            "       o.client_order_id, o.exchange_order_id, "
            "       o.intent_key, o.state "
            "FROM orders o "
            "JOIN runs r ON o.run_instance_id = r.run_instance_id "
            "WHERE r.run_id = ? "
            "  AND o.run_instance_id != ? "
            "  AND o.closed_ts_ms IS NULL "
            "ORDER BY o.run_instance_id DESC",
            (run_id, new_run_instance_id),
        ).fetchall()
        if not all_orphan_rows:
            return 0

        # Deduplicate by COID. Repeated crash/restart cycles before
        # adoption existed could leave the same live ``client_order_id``
        # under multiple ended ``run_instance_id``s of this ``run_id``.
        # The PRIMARY KEY ``(run_instance_id, client_order_id)`` forbids
        # collapsing them onto ``new_run_instance_id`` in a single UPDATE,
        # so adopt only the most recent prior instance's row (the highest
        # ``run_instance_id``) and terminalize the older duplicates with
        # ``closed_ts_ms`` so they vanish from recovery's view.
        adopted_rows: list = []
        superseded_rows: list = []
        terminal_rows: list = []
        seen_coids: set[str] = set()
        for row in all_orphan_rows:
            coid = row['client_order_id']
            if coid in seen_coids:
                superseded_rows.append(row)
            elif row['state'] == STATE_REJECTED:
                # A definitively rejected dispatch is terminal: nothing of it
                # can land on the venue any more. Carried into the new
                # instance as a live row it would read as an entry still
                # awaiting its fill and defer the run's exits for good, so it
                # is closed where it is instead.
                seen_coids.add(coid)
                terminal_rows.append(row)
            else:
                seen_coids.add(coid)
                adopted_rows.append(row)

        adopted_priors = sorted({row['prior_run_instance_id'] for row in adopted_rows})
        adopted_coids = sorted({row['client_order_id'] for row in adopted_rows})
        adopted_prior_placeholders = ','.join('?' * len(adopted_priors))
        coid_placeholders = ','.join('?' * len(adopted_coids))

        # Close superseded duplicates BEFORE migrating the canonical
        # rows, so the UPDATE below cannot accidentally pick them up via
        # the ``run_instance_id IN (...)`` predicate. Also drop their
        # ``order_refs`` rows — leaving them attached to the closed prior
        # instance would still collide with the canonical refs once they
        # land on ``new_run_instance_id`` (PK includes ``ref_value``).
        # Terminal rows are closed the same way, under their own audit kind.
        retired = [(row, 'order_adopt_superseded') for row in superseded_rows]
        retired += [(row, 'order_adopt_terminal_closed') for row in terminal_rows]
        for row, event_kind in retired:
            self._conn.execute(
                "UPDATE orders SET closed_ts_ms = ?, updated_ts_ms = ? "
                "WHERE run_instance_id = ? AND client_order_id = ? "
                "  AND closed_ts_ms IS NULL",
                (now, now,
                 row['prior_run_instance_id'], row['client_order_id']),
            )
            self._conn.execute(
                "DELETE FROM order_refs "
                "WHERE run_instance_id = ? AND client_order_id = ?",
                (row['prior_run_instance_id'], row['client_order_id']),
            )
            self._conn.execute(
                "INSERT INTO events ("
                "  run_instance_id, ts_ms, plugin_name, kind,"
                "  client_order_id, exchange_order_id, intent_key, payload"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    new_run_instance_id, now, self._plugin_name,
                    event_kind,
                    row['client_order_id'],
                    row['exchange_order_id'],
                    row['intent_key'],
                    json.dumps({
                        'prior_run_instance_id': row['prior_run_instance_id'],
                        'prior_state': row['state'],
                    }),
                ),
            )
            # Forensic only — the operator has nothing to do with this.
            # Full audit row lands in the ``events`` table.
            _log.debug(
                "broker storage: closed orphan order coid=%r of "
                "run_instance_id=%d (state=%r) instead of adopting it (%s)",
                row['client_order_id'], row['prior_run_instance_id'],
                row['state'], event_kind,
            )

        # Migrate the canonical orders rows.
        self._conn.execute(
            f"UPDATE orders SET run_instance_id = ?, updated_ts_ms = ? "
            f"WHERE run_instance_id IN ({adopted_prior_placeholders}) "
            f"  AND client_order_id IN ({coid_placeholders}) "
            f"  AND closed_ts_ms IS NULL",
            (new_run_instance_id, now, *adopted_priors, *adopted_coids),
        )

        # Migrate the order_refs rows for the same COIDs. order_refs has
        # PRIMARY KEY (run_instance_id, ref_type, ref_value) — colliding
        # refs from superseded duplicates would also fail the UPDATE, so
        # restrict the migration to refs belonging to the canonical prior
        # instances only.
        self._conn.execute(
            f"UPDATE order_refs SET run_instance_id = ? "
            f"WHERE run_instance_id IN ({adopted_prior_placeholders}) "
            f"  AND client_order_id IN ({coid_placeholders})",
            (new_run_instance_id, *adopted_priors, *adopted_coids),
        )

        # Per-COID audit event under the NEW run_instance_id.
        for row in adopted_rows:
            self._conn.execute(
                "INSERT INTO events ("
                "  run_instance_id, ts_ms, plugin_name, kind,"
                "  client_order_id, exchange_order_id, intent_key, payload"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    new_run_instance_id, now, self._plugin_name,
                    'order_adopted',
                    row['client_order_id'],
                    row['exchange_order_id'],
                    row['intent_key'],
                    json.dumps({
                        'prior_run_instance_id': row['prior_run_instance_id'],
                        'prior_state': row['state'],
                    }),
                ),
            )
            _log.debug(
                "broker storage: adopted order coid=%r from "
                "run_instance_id=%d to %d (state=%r)",
                row['client_order_id'], row['prior_run_instance_id'],
                new_run_instance_id, row['state'],
            )

        # Summary INFO so the operator sees a single, actionable line on a
        # crash-recovery restart, while the per-row noise stays at DEBUG.
        if adopted_coids:
            _log.info(
                "broker storage: adopted %d order(s) from %d prior "
                "instance(s) of run_id; per-row details at DEBUG",
                len(adopted_coids), len(adopted_priors),
            )

        return len(adopted_coids)

    def cleanup_stale_runs(
            self, *, stale_threshold_ms: int = STALE_THRESHOLD_MS,
    ) -> int:
        """Public stale-cleanup, callable manually (e.g. from debug CLI).

        :param stale_threshold_ms: A heartbeat older than this counts as
            stale.
        :return: Number of rows closed.
        """
        now = _now_ms()
        with self.transaction():
            return self._cleanup_stale_runs_inside_tx(
                now=now, stale_threshold_ms=stale_threshold_ms,
            )

    def _cleanup_stale_runs_inside_tx(
            self, *, now: int, stale_threshold_ms: int = STALE_THRESHOLD_MS,
    ) -> int:
        """Stale-cleanup inside a transaction. Caller owns the :meth:`transaction` block.

        Split from the public ``cleanup_stale_runs`` because
        ``open_run`` calls this inside an already-open transaction — a
        nested :meth:`transaction` would open a block savepoint, adding
        complexity for no benefit here.
        """
        threshold = now - stale_threshold_ms
        rows = self._conn.execute(
            "SELECT run_instance_id, last_heartbeat_ts_ms, run_id "
            "FROM runs WHERE ended_ts_ms IS NULL AND last_heartbeat_ts_ms < ?",
            (threshold,),
        ).fetchall()
        for row in rows:
            rid = row['run_instance_id']
            last_hb = row['last_heartbeat_ts_ms']
            self._end_dead_run_inside_tx(
                now=now, run_instance_id=rid, run_id=row['run_id'],
                last_hb=last_hb, reason='heartbeat_expired',
            )
            _log.warning(
                "broker storage: stale run cleaned run_instance_id=%d run_id=%r "
                "last_heartbeat=%d", rid, row['run_id'], last_hb,
            )
        return len(rows)

    # noinspection SqlResolve
    def cleanup_old_data(self, retention_days: int | None = None) -> int:
        """Purge historical rows past the retention window.

        Seven deletions in one transaction:

        1. ``events`` older than the cutoff. Six kinds of rows are protected
           regardless of age: events whose ``client_order_id`` matches a
           still-live order (the audit trail of an open position stays
           intact), events whose ``intent_key`` still has a live
           envelope for the same logical ``run_id`` — the engine's
           startup replay (:meth:`RunContext.find_event_by_intent_key`,
           :meth:`RunContext.iter_events_by_kind_for_run_id`) reads
           those to dedup defensive-close FILLs across restarts — the
           newest :data:`ENTRY_BOOK_EVENT_KIND` event of each logical
           ``run_id``, the binding book a restart resumes, and every
           :data:`ENTRY_BOOK_CURSOR_EVENT_KIND` event, its fill cursors
           (one per order id, replaced in place, so they stay bounded),
           every :data:`ENTRY_FILL_ORDER_EVENT_KIND` event, the entry orders'
           places in the fill order (bounded the same way), and every
           :data:`ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND` event (an entry still
           waiting for its execution evidence, deleted once it arrived) and
           every :data:`ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND` event (that
           evidence, received but maybe not applied, deleted with its hold),
           and every :data:`HELD_EXECUTION_CLOSE_EVENT_KIND` event (a venue
           close sent over such an entry, deleted once it settled), and every
           :data:`EXECUTION_HOLD_REQUEST_EVENT_KIND` event (a plugin's request
           to hold a landed entry, deleted once the engine took it).
        2. ``orders`` closed before the cutoff. Live rows are never
           touched.
        3. Orphan ``order_refs`` — rows whose order no longer exists.
           :meth:`RunContext.close_order` already trims refs eagerly;
           this catches rows left behind by crashes and by step 2.
        4. ``fill_receipts`` (:class:`FillReceipt`) written before the
           cutoff whose fill's order has no journal row of the run any more
           (neither by client order id nor by venue order id): a receipt
           lives as long as the journal row of its order, and at least
           ``retention_days`` after it was written. Its row goes in step 2,
           so a receipt leaves in the same purge as the row it belongs to.
        5. Ended ``runs`` rows older than the cutoff with no remaining
           child rows (orders / order_refs / events).
        6. Retired ``spot_executions`` rows (flagged by a quarantine
           recovery, out of every inventory fold) whose fill is older than the
           cutoff and that were retired at least the retention window ago: a
           later epoch of their run and product opened after the fill and
           before the cutoff. A live row (``retired`` 0) is never purged,
           however old: it is part of an open position's inventory.
        7. Closed ``spot_inventory_epoch`` rows that a later epoch of their
           run and product superseded before the cutoff. The newest epoch of a
           run and product, and every epoch not ``closed`` (``active``,
           ``quarantined``, ``taken``), are never purged.

        Freed pages are reused by SQLite, so the file stops growing
        even without VACUUM.

        The strategy statistics (``strategy_state``, ``strategy_closed_trades``)
        are exempt: their closed-trade rows and the aggregates beside them must
        change together, so the sync engine itself drops the rows of the trades
        it folded into the aggregates (a trade older than the retention is
        unlisted and folded on the first bar it is that old on, see
        :meth:`~pynecore.core.broker.position.BrokerPosition.observe_bar`).

        The rest of the spot inventory is exempt from retention by design:
        a spot position's reconstructibility must not expire while the
        position is open, however old its fills are. ``spot_asset_owner``
        holds one lease per asset and is released by the run itself, so it
        stays bounded without a purge. The ``quarantines`` table is exempt
        too: an open latch must never expire, and an ended one is the
        operator's audit trail.

        :param retention_days: Rows older than this many days are
            eligible for purging; ``None`` takes the store's own
            (:attr:`retention_days`).
        :return: Total number of deleted rows.
        """
        if retention_days is None:
            retention_days = self._retention_days
        cutoff = _now_ms() - retention_days * 86_400_000
        with self.transaction():
            deleted_events = self._conn.execute(
                "DELETE FROM events "
                "WHERE ts_ms < ? "
                "  AND (client_order_id IS NULL OR NOT EXISTS ("
                "      SELECT 1 FROM orders o "
                "      WHERE o.client_order_id = events.client_order_id "
                "        AND o.closed_ts_ms IS NULL)) "
                "  AND NOT EXISTS ("
                "      SELECT 1 FROM envelopes v "
                "      JOIN runs r ON r.run_instance_id = events.run_instance_id "
                "      WHERE v.run_id = r.run_id "
                "        AND v.intent_key = events.intent_key) "
                "  AND NOT (events.kind = ? AND events.id = ("
                "      SELECT MAX(e.id) FROM events e "
                "      JOIN runs r ON r.run_instance_id = e.run_instance_id "
                "      JOIN runs own ON own.run_instance_id = events.run_instance_id "
                "      WHERE r.run_id = own.run_id AND e.kind = events.kind)) "
                "  AND events.kind NOT IN (?, ?, ?, ?, ?, ?)",
                (cutoff, ENTRY_BOOK_EVENT_KIND, ENTRY_BOOK_CURSOR_EVENT_KIND,
                 ENTRY_FILL_ORDER_EVENT_KIND, ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND,
                 ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND, HELD_EXECUTION_CLOSE_EVENT_KIND,
                 EXECUTION_HOLD_REQUEST_EVENT_KIND),
            ).rowcount
            deleted_orders = self._conn.execute(
                "DELETE FROM orders "
                "WHERE closed_ts_ms IS NOT NULL AND closed_ts_ms < ?",
                (cutoff,),
            ).rowcount
            deleted_refs = self._conn.execute(
                "DELETE FROM order_refs "
                "WHERE NOT EXISTS ("
                "    SELECT 1 FROM orders o "
                "    WHERE o.run_instance_id = order_refs.run_instance_id "
                "      AND o.client_order_id = order_refs.client_order_id)",
            ).rowcount
            deleted_receipts = self._conn.execute(
                "DELETE FROM fill_receipts "
                "WHERE ts_ms < ? "
                "  AND NOT EXISTS ("
                "      SELECT 1 FROM orders o "
                "      JOIN runs r ON r.run_instance_id = o.run_instance_id "
                "      WHERE r.run_id = fill_receipts.run_id "
                "        AND (o.client_order_id = fill_receipts.client_order_id "
                "             OR o.exchange_order_id = fill_receipts.order_id))",
                (cutoff,),
            ).rowcount
            deleted_runs = self._conn.execute(
                "DELETE FROM runs "
                "WHERE ended_ts_ms IS NOT NULL AND ended_ts_ms < ? "
                "  AND NOT EXISTS (SELECT 1 FROM orders o "
                "      WHERE o.run_instance_id = runs.run_instance_id) "
                "  AND NOT EXISTS (SELECT 1 FROM order_refs f "
                "      WHERE f.run_instance_id = runs.run_instance_id) "
                "  AND NOT EXISTS (SELECT 1 FROM events e "
                "      WHERE e.run_instance_id = runs.run_instance_id)",
                (cutoff,),
            ).rowcount
            deleted_spot_executions = self._conn.execute(
                "DELETE FROM spot_executions "
                "WHERE retired = 1 AND ts_ms < ? "
                "  AND EXISTS ("
                "      SELECT 1 FROM spot_inventory_epoch e "
                "      WHERE e.run_id = spot_executions.run_id "
                "        AND e.product_id = spot_executions.product_id "
                "        AND e.created_ts_ms > spot_executions.ts_ms "
                "        AND e.created_ts_ms < ?)",
                (cutoff, cutoff),
            ).rowcount
            deleted_spot_epochs = self._conn.execute(
                "DELETE FROM spot_inventory_epoch "
                "WHERE state = 'closed' "
                "  AND EXISTS ("
                "      SELECT 1 FROM spot_inventory_epoch later "
                "      WHERE later.run_id = spot_inventory_epoch.run_id "
                "        AND later.product_id = spot_inventory_epoch.product_id "
                "        AND later.epoch_seq > spot_inventory_epoch.epoch_seq "
                "        AND later.created_ts_ms < ?)",
                (cutoff,),
            ).rowcount
        total = (deleted_events + deleted_orders + deleted_refs + deleted_receipts
                 + deleted_runs + deleted_spot_executions + deleted_spot_epochs)
        if total:
            _log.info(
                "broker storage: retention purge removed %d row(s) "
                "(events=%d, orders=%d, order_refs=%d, fill_receipts=%d, runs=%d, "
                "spot_executions=%d, spot_inventory_epoch=%d, retention=%d days)",
                total, deleted_events, deleted_orders, deleted_refs,
                deleted_receipts, deleted_runs,
                deleted_spot_executions, deleted_spot_epochs, retention_days,
            )
        return total

    def maybe_cleanup_old_data(self) -> None:
        """Rate-limited retention purge for periodic callers.

        Runs :meth:`cleanup_old_data` at most once per
        ``PURGE_INTERVAL_MS``. The gate is stamped *before* the attempt
        and failures are logged and swallowed — retention is
        maintenance; it must never stop a live bot, and a persistent
        failure retries daily instead of every heartbeat.
        """
        now = _now_ms()
        if now - self._last_purge_ms < PURGE_INTERVAL_MS:
            return
        self._last_purge_ms = now
        try:
            self.cleanup_old_data()
        except sqlite3.Error:
            _log.warning(
                "broker storage: retention purge failed; "
                "next attempt in %d ms", PURGE_INTERVAL_MS,
                exc_info=True,
            )

    # --- Quarantine latches (operator CLI) -------------------------------

    # noinspection SqlResolve
    def open_quarantines(self) -> list[QuarantineRow]:
        """Every quarantine latch not yet ended, across all runs, oldest first."""
        with self.read_lock() as conn:
            rows = conn.execute(
                "SELECT * FROM quarantines WHERE ended_ts_ms IS NULL "
                "ORDER BY entered_ts_ms",
            ).fetchall()
        return [_row_to_quarantine(row) for row in rows]

    # noinspection SqlResolve
    def request_quarantine_resume(self, run_id: str, quarantine_id: str) -> QuarantineRow | None:
        """Stamp an operator resume request on an open quarantine latch.

        Called from another process (``pyne broker resume``) while the bot
        may be running. The bot consumes the request on its next quarantine
        poll (or at its next start) and ends the latch itself; this method
        only records the request. Idempotent: a second request keeps the
        first stamp.

        :param run_id: The logical run the latch belongs to.
        :param quarantine_id: The latch to resume; a request naming another
            or an already ended latch matches nothing.
        :return: The latch row after the stamp, or ``None`` when no open
            latch matches both ``run_id`` and ``quarantine_id`` (nothing is
            recorded then).
        """
        now = _now_ms()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM quarantines WHERE run_id = ? AND quarantine_id = ? "
                "AND ended_ts_ms IS NULL",
                (run_id, quarantine_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE quarantines SET resume_requested_ts_ms = ? "
                "WHERE run_id = ? AND quarantine_id = ? "
                "AND ended_ts_ms IS NULL AND resume_requested_ts_ms IS NULL",
                (now, run_id, quarantine_id),
            )
            row = conn.execute(
                "SELECT * FROM quarantines WHERE run_id = ? AND quarantine_id = ? "
                "AND ended_ts_ms IS NULL",
                (run_id, quarantine_id),
            ).fetchone()
        return None if row is None else _row_to_quarantine(row)


# === RunContext ============================================================

# noinspection PyProtectedMember
@dataclass
class RunContext:
    """Context object for one concrete running run.

    Every actual data movement goes through it. The ``run_instance_id``
    (physical FK) is stored here but not exposed on the caller surface —
    every method already filters on this run.

    ``close()`` is the happy-path teardown (``SIGINT`` / ``SIGTERM`` /
    context manager). The crash path is handled at the start of the next
    ``BrokerStore.open_run``: at once when the run's owner lock proves the
    process gone, otherwise by the stale-cleanup once the heartbeat expires.
    """
    run_id: str
    run_instance_id: int
    run_tag: str
    _store: BrokerStore
    _last_heartbeat_write_ms: int = 0
    # Owner lock of the run (see :meth:`BrokerStore.open_run`); it may not
    # hold the lock when another instance or the file system kept it.
    _owner_lock: ProcessLifetimeLock | None = field(default=None, repr=False, compare=False)
    # Client order ids of the pending dispatches an earlier process left
    # (see :meth:`is_inherited_dispatch`).
    _inherited_dispatches: set[str] = field(default_factory=set, repr=False, compare=False)
    # Parks the engine holds in memory whose row has not landed yet, with the
    # plugin verdict recorded for each meanwhile (see :meth:`await_park_row`).
    _verdicts_awaiting_park: dict[str, str | None] = field(
        default_factory=dict, repr=False, compare=False)
    # Where :meth:`owe_write` hands a failed follow-up write (the sync engine's
    # owed-write queue), and the writes owed before anything claimed them.
    _owed_write_sink: Callable[[str, Callable[[], None]], None] | None = field(
        default=None, repr=False, compare=False)
    _unclaimed_owed_writes: list[tuple[str, Callable[[], None]]] = field(
        default_factory=list, repr=False, compare=False)

    # --- Owed writes --------------------------------------------------------

    def owe_write(self, label: str, write: Callable[[], None]) -> None:
        """Run a follow-up write whose fact already stands, owing it when it fails.

        For a Core component that holds only the run context (the dispatch
        journal, the one-way emulator) and has to record what a venue write it
        just made did: the write goes to the sync engine's owed-write queue
        (:meth:`~OrderSyncEngine._owe_store_write`),
        which runs it now, or queues it behind the writes already owed and
        retries it at the top of the next sync. Before an engine claimed the
        queue (:meth:`claim_owed_writes`) the write is run here and kept on a
        failure, for the engine to take over.

        :param label: What the write does, for the log.
        :param write: The idempotent write; it re-reads what it changes.
        """
        if self._owed_write_sink is not None:
            self._owed_write_sink(label, write)
            return
        try:
            if not self._unclaimed_owed_writes:
                write()
                return
        except sqlite3.Error as exc:
            _log.warning("store write %s failed (%s: %s) — owed", label,
                         type(exc).__name__, exc)
        self._unclaimed_owed_writes.append((label, write))

    def claim_owed_writes(self, sink: Callable[[str, Callable[[], None]], None]) -> None:
        """Route every later :meth:`owe_write` to ``sink``, starting with the writes owed so far.

        :param sink: The sync engine's owed-write queue.
        """
        self._owed_write_sink = sink
        owed, self._unclaimed_owed_writes = self._unclaimed_owed_writes, []
        for label, write in owed:
            sink(label, write)

    # --- Inherited dispatches -----------------------------------------------

    def is_inherited_dispatch(self, client_order_id: str) -> bool:
        """Whether a dispatch row was left pending by an earlier process of the run.

        A row is inherited when this instance adopted it at
        :meth:`BrokerStore.open_run` in a
        :data:`~pynecore.core.broker.store_helpers.PENDING_DISPATCH_STATES`
        state, and no dispatch of this process has written it since
        (:meth:`release_inherited_dispatch`). Nothing of this process waits
        for such a row's answer: its send, if it went out at all, belonged to
        a process that is gone. A pending row this process wrote is either
        mid-flight or waits for the engine's own retry.

        The answer says nothing about the row's current state; a caller
        that needs a still-pending row reads it.

        :param client_order_id: The row's client order id.
        :return: Whether the row is an inherited dispatch.
        """
        return client_order_id in self._inherited_dispatches

    def inherited_dispatch_ids(self) -> frozenset[str]:
        """Client order ids of every inherited dispatch (:meth:`is_inherited_dispatch`).

        :return: The ids; empty when the run inherited no pending dispatch.
        """
        return frozenset(self._inherited_dispatches)

    def awaits_venue_answer(self, row: 'OrderRow') -> bool:
        """Whether a live row's dispatch waits for the venue's answer about it.

        A :data:`~pynecore.core.broker.store_helpers.STATE_DISPOSITION_UNKNOWN`
        row does, and so does an inherited dispatch (:meth:`is_inherited_dispatch`)
        in any pending state. A ``submitted`` row of this process does not: it
        is mid-flight, or the engine retries it itself. A row that has its
        venue order id is answered already.

        :param row: A row of this run.
        :return: Whether the row's outcome is still the venue's to tell.
        """
        if row.closed_ts_ms is not None or row.exchange_order_id:
            return False
        if row.state == STATE_DISPOSITION_UNKNOWN:
            return True
        return (row.state in PENDING_DISPATCH_STATES
                and row.client_order_id in self._inherited_dispatches)

    def execution_hold_applies(self, row: 'OrderRow') -> bool:
        """Whether :meth:`request_execution_hold` may hand ``row``'s order to the engine.

        The row is a live entry row (``extras['kind']`` a position or a working
        order, with an intent key) whose order is not settled in the store:
        either its dispatch still waits for the venue's answer
        (:meth:`awaits_venue_answer`), or it is taken over, with its venue order
        id, and still live.

        :param row: A row of this run.
        """
        if (row.closed_ts_ms is not None or not row.intent_key
                or (row.extras or {}).get('kind') not in (ENTRY_KIND_POSITION,
                                                          ENTRY_KIND_WORKING)):
            return False
        return self.awaits_venue_answer(row) or bool(row.exchange_order_id)

    def request_execution_hold(self, client_order_id: str, order_id: str) -> None:
        """Ask the sync engine to hold an entry for its execution, read from the venue.

        For a live entry row (:meth:`execution_hold_applies`) whose order the
        plugin proved reached the venue as ``order_id`` and ended there, while
        the stream will never report what it executed: the order, or the
        position it opened, is closed since, and the venue does not list it any
        more. Two rows get here:

        - a dispatch whose outcome waits for the venue's answer (parked with an
          unknown disposition, or left pending by an earlier process): the
          engine's verification only promotes an order the venue still lists
          open, so without this the dispatch stays pending, and the intent's
          entry held, for the rest of the run;
        - a taken-over working order (its row has its venue order id) that
          executed while no process of the run was watching, so no fill of it
          reaches the engine.

        The request is stored as one keyed event
        (:data:`EXECUTION_HOLD_REQUEST_EVENT_KIND`); a second request for the
        same row replaces it. The sync engine takes it at its next sync, in one
        transaction: a pending row gets ``order_id`` and the
        :data:`~pynecore.core.broker.store_helpers.STATE_CONFIRMED` state (the
        dispatch landed, it is not sent again), a park of the row is retired,
        and the entry gets an expired fill-evidence hold over ``order_id``,
        whether or not its Pine intent is active. From then on the
        held-execution recovery owns it: the engine reads the order's execution
        from the venue (:meth:`BrokerPlugin.fetch_order_execution`) and books
        it, with new entries blocked until the book holds what the order
        executed and the venue holds what the book holds.

        :param client_order_id: The entry row's client order id.
        :param order_id: The venue order id the execution is read under.
        :raises ValueError: When ``order_id`` is empty, or the row is no live
            entry row :meth:`execution_hold_applies` to.
        :raises sqlite3.Error: When the request could not be stored.
        """
        if not order_id:
            raise ValueError(f"request_execution_hold({client_order_id!r}): no venue order id")
        with self._store.transaction():
            row = self.get_order(client_order_id)
            if row is None or not self.execution_hold_applies(row):
                raise ValueError(
                    f"request_execution_hold({client_order_id!r}): not a live entry row "
                    f"whose order is unsettled")
            self.replace_keyed_events(EXECUTION_HOLD_REQUEST_EVENT_KIND, {
                client_order_id: {'order_id': order_id, 'intent_key': row.intent_key,
                                  'requested_ts_ms': _now_ms()}})

    def execution_hold_requests(self) -> dict[str, dict]:
        """The stored :meth:`request_execution_hold` requests, by client order id.

        :return: Client order id -> ``{'order_id', 'intent_key', 'requested_ts_ms'}``.
        """
        return self.keyed_events_for_run_id(EXECUTION_HOLD_REQUEST_EVENT_KIND)

    def release_inherited_dispatch(self, client_order_id: str) -> None:
        """Hand an inherited dispatch row over to this process.

        Called when a dispatch of this process writes the row afresh (the
        persist-first write of a new send under the same client order id):
        from then on the row tracks this process's own send.

        :param client_order_id: The row's client order id.
        """
        self._inherited_dispatches.discard(client_order_id)

    # --- Composite writes ---------------------------------------------------

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Open (or join) the store's serialized write transaction.

        Passthrough to :meth:`BrokerStore.transaction` so composite
        writers holding only the run context can make several helper
        calls (``upsert_order`` + journal writes + ``close_order``)
        atomic: the helpers' own ``transaction()`` blocks nest into this
        span, and an exception anywhere rolls back all of it.
        """
        with self._store.transaction() as conn:
            yield conn

    # --- Core sync engine: envelope-identity ------------------------------

    # noinspection SqlResolve
    def record_envelope(
            self, key: str, bar_ts_ms: int, retry_seq: int,
            run_tag: str | None = None,
    ) -> None:
        """Persist the first envelope for an ``intent_key``.

        UPSERT on the ``(run_id, key)`` pair: ``run_id`` is the logical
        key, so every new instance inherits the previous envelopes of
        the same bot. Because of the sync engine's pinning semantics, a
        conflict only occurs on a retry_seq bump.

        :param key: The intent key the envelope belongs to.
        :param bar_ts_ms: The pinned bar timestamp of the envelope.
        :param retry_seq: The pinned retry sequence of the envelope.
        :param run_tag: The tag the envelope's coids carry; defaults to
            this run's own tag. An envelope rebuilt from a replayed anchor
            of a rotated bot keeps that bot's tag.
        """
        now = _now_ms()
        with self._store.transaction():
            self._store._conn.execute(
                "INSERT INTO envelopes ("
                "  run_id, intent_key, bar_ts_ms, retry_seq, updated_ts_ms, "
                "  run_tag"
                ") VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(run_id, intent_key) DO UPDATE SET "
                "  bar_ts_ms = excluded.bar_ts_ms, "
                "  retry_seq = excluded.retry_seq, "
                "  updated_ts_ms = excluded.updated_ts_ms, "
                "  run_tag = excluded.run_tag",
                (self.run_id, key, bar_ts_ms, retry_seq, now,
                 self.run_tag if run_tag is None else run_tag),
            )

    # noinspection SqlResolve
    def record_park(
            self, coid: str, key: str, *, kind: str = 'new',
            order_ids: list[str] | None = None,
            parked_ts_ms: int | None = None,
    ) -> None:
        """Persist a parked dispatch (unknown-disposition response).

        On a re-park for the same ``(run_id, client_order_id)`` the
        ``resolution`` column is also reset to ``NULL``: the row becomes
        parked again after a modify/retry timeout, so the *previous*
        attach/reject decision is now stale. Leaving an old
        ``'attached'`` value in place would make the next restart's
        :meth:`OrderSyncEngine._consume_plugin_resolutions` immediately
        adopt the freshly parked dispatch (skipping the broker call) —
        exactly the wrong outcome, since the new park exists precisely
        because the exchange-side state is unknown.

        :param coid: The dispatch's ``client_order_id`` — the broker-side
            idempotency key the park row is anchored on.
        :param key: The ``intent_key`` this parked dispatch belongs to.
        :param kind: ``'new'`` (default) when the parked dispatch was an
            ``execute_*`` call (new order), ``'modify'`` when it was a
            ``modify_entry`` / ``modify_exit``, ``'forced_cancel'`` when
            the row records an intent the engine decided to cancel whose
            cancel did not provably land (see
            ``OrderSyncEngine._park_forced_cancel`` — these rows re-arm
            the forced-cancel retry after a restart and never enter the
            ``get_open_orders`` matching path), ``'cancel_tentative'``
            when the row records a parent whose cancel disposition is
            unresolved (see
            ``OrderSyncEngine._mark_intent_cancel_disposition_pending``
            — these rows re-arm the cancel-tentative retry loop after a
            restart independently of partial-bracket leg rows, and never
            enter the ``get_open_orders`` matching path either), or
            ``'cancel_probe'`` for the speculative pre-park a SOFTWARE
            partial-bracket parent-entry cancel writes BEFORE the broker
            round-trip (see ``OrderSyncEngine._dispatch_cancel``). A
            ``'cancel_probe'`` row exists only inside the crash window
            between the pre-park and the disposition landing: on a live
            path it is immediately reshaped to its final kind
            (``'cancel_tentative'`` on an unknown-disposition timeout,
            ``'forced_cancel'`` on an ``execute_cancel`` ``False``, or
            deleted on a landed cancel). If a crash strands one, the
            restart rehydrates it through the OUTCOME-based
            cancel-tentative machine (``execute_cancel_with_outcome``,
            which distinguishes ALREADY_FILLED from CANCEL_CONFIRMED)
            instead of the bool-only forced-cancel retry — the latter
            would mistake a parent that filled during the window for a
            confirmed cancel and retire the live position's protection.
            The value is overwritten on re-park — a modify-park can be
            replaced by a later new-park and vice versa; the engine's
            cancel-probe-to-cancel-tentative / cancel-probe-to-forced-cancel
            ownership transfer relies on this UPDATE being atomic (a
            single row flips kind, no delete+insert window). The engine
            uses this when processing
            a ``'rejected'`` resolution to decide whether to clear the
            ``_active_intents`` / ``_order_mapping`` slot (kind='new')
            or to keep the original mapping and only drop the envelope
            (kind='modify' — the original exchange order is still live).
        :param order_ids: The ``_order_mapping[key]`` snapshot captured at
            park time (the exchange order IDs), persisted as a JSON array
            so a post-restart modify-rejected resolution can recover them
            and avoid a duplicate ``execute_*`` dispatch. Defaults to an
            empty list.
        :param parked_ts_ms: Explicit park timestamp (epoch ms); defaults
            to now. ``'cancel_tentative'`` and ``'cancel_probe'`` rows pass
            the mark / pre-park time so the restart re-arm restores the
            original stale-grace deadline instead of granting a fresh
            window.
        """
        if kind not in (
                'new', 'modify', 'forced_cancel',
                'cancel_tentative', 'cancel_probe',
        ):
            raise ValueError(
                f"record_park: unknown kind {kind!r}; "
                f"expected 'new', 'modify', 'forced_cancel', "
                f"'cancel_tentative' or 'cancel_probe'"
            )
        now = _now_ms() if parked_ts_ms is None else parked_ts_ms
        ids_json = json.dumps(order_ids) if order_ids else '[]'
        # The lock spans the commit and the marker's removal: a verdict
        # recorded in between would go to the marker and be dropped with it.
        # A failed commit keeps the marker for the owed retry.
        with self._store._lock:
            with self._store.transaction():
                # A verdict recorded while this park's row was still owed
                # (:meth:`await_park_row`) belongs to this park: it lands with it.
                verdict = self._verdicts_awaiting_park.get(coid)
                self._store._conn.execute(
                    "INSERT INTO pending_verifications ("
                    "  run_id, client_order_id, intent_key, parked_ts_ms, "
                    "  dispatch_kind, order_ids, resolution"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(run_id, client_order_id) DO UPDATE SET "
                    "  intent_key = excluded.intent_key, "
                    "  parked_ts_ms = excluded.parked_ts_ms, "
                    "  resolution = excluded.resolution, "
                    "  dispatch_kind = excluded.dispatch_kind, "
                    "  order_ids = excluded.order_ids",
                    (self.run_id, coid, key, now, kind, ids_json, verdict),
                )
            self._verdicts_awaiting_park.pop(coid, None)

    def await_park_row(self, coid: str) -> None:
        """Keep the plugin verdicts for ``coid`` until its park row lands.

        The engine holds a park in memory before its row is written when the
        write failed and is owed, and a dispatch's command row turns
        ``disposition_unknown`` (which a resolver may settle) before the engine
        parks it at all. A plugin verdict
        (:meth:`record_resolution`) arriving in that gap has no row to update;
        it is kept here and written by the :meth:`record_park` that lands the
        row, so neither the gap nor the late park drops it.

        :param coid: The parked dispatch's ``client_order_id``.
        """
        with self._store._lock:
            self._verdicts_awaiting_park.setdefault(coid, None)

    def record_unpark(self, coid: str) -> None:
        """Remove a parked dispatch (it has shown up at the broker)."""
        with self._store.transaction():
            self._store._conn.execute(
                "DELETE FROM pending_verifications "
                "WHERE run_id = ? AND client_order_id = ?",
                (self.run_id, coid),
            )

    # noinspection SqlResolve
    def record_resolution(self, coid: str, resolution: str) -> None:
        """Record a plugin-resolved disposition for a parked COID.

        Used by plugins that can determine the parked dispatch's outcome
        through a path other than ``get_open_orders`` (e.g. a position
        snapshot). The engine consumes and deletes the row on the next
        sync.

        ``'rejected'`` is *sticky*: once a row is ``'rejected'`` a later
        ``'attached'`` write does not overwrite it. The motivation is
        the Capital.com bracket scenario: TP and SL legs each call
        ``record_resolution`` for the same parent COID (the bracket has
        a single park entry). If the TP is missing (``'rejected'``) and
        the SL is attached (``'attached'``), an order-dependent naive
        UPDATE could store ``'attached'`` last, the engine would keep
        the ExitIntent and never re-dispatch the TP, leaving protection
        permanently incomplete. ``'rejected'`` means "at least one leg
        is definitely missing" and always wins, because re-dispatch is
        idempotent (the already-attached leg is re-emitted with the
        same parameters and is a no-op at the broker).

        A verdict for a park whose row has not landed yet
        (:meth:`await_park_row`) is kept until that row lands, under the same
        sticky rule; a row already there is updated too.

        :param coid: The parent ``client_order_id`` whose parked dispatch
            disposition is being recorded.
        :param resolution: ``'attached'`` if the dispatch landed at the
            broker (engine keeps the ``_active_intents`` entry),
            ``'rejected'`` if it definitely did not (engine drops the
            intent so the next sync re-dispatches). Any other value
            raises ``ValueError``.
        """
        if resolution not in ('attached', 'rejected'):
            raise ValueError(
                f"record_resolution: unknown resolution {resolution!r}; "
                f"expected 'attached' or 'rejected'"
            )
        with self._store.transaction():
            if (coid in self._verdicts_awaiting_park
                    and self._verdicts_awaiting_park[coid] != 'rejected'):
                self._verdicts_awaiting_park[coid] = resolution
            if resolution == 'attached':
                self._store._conn.execute(
                    "UPDATE pending_verifications "
                    "SET resolution = ? "
                    "WHERE run_id = ? AND client_order_id = ? "
                    "  AND (resolution IS NULL OR resolution != 'rejected')",
                    (resolution, self.run_id, coid),
                )
            else:
                self._store._conn.execute(
                    "UPDATE pending_verifications "
                    "SET resolution = ? "
                    "WHERE run_id = ? AND client_order_id = ?",
                    (resolution, self.run_id, coid),
                )

    def record_complete(self, key: str) -> None:
        """Fully close an ``intent_key`` (cancel / close / rejected).

        Atomically deletes the envelope and every parked dispatch
        attached to it within the ``run_id`` logical scope.
        """
        with self._store.transaction():
            self._store._conn.execute(
                "DELETE FROM envelopes "
                "WHERE run_id = ? AND intent_key = ?",
                (self.run_id, key),
            )
            self._store._conn.execute(
                "DELETE FROM pending_verifications "
                "WHERE run_id = ? AND intent_key = ?",
                (self.run_id, key),
            )

    # noinspection SqlResolve
    def replay(
            self,
    ) -> tuple[dict[str, EnvelopeRecord], dict[str, PendingRecord]]:
        """Reconstruct the in-memory state after a restart.

        Replays on the ``run_id`` logical key — a new instance inherits
        the previous envelopes and parked dispatches of the same logical
        bot.

        :return: ``(envelopes_by_key, pending_by_coid)`` — same shape as
            the former ``state_store.replay`` returned.
        """
        envelopes: dict[str, EnvelopeRecord] = {}
        pending: dict[str, PendingRecord] = {}

        with self._store.read_lock() as conn:
            envelope_rows = conn.execute(
                "SELECT intent_key, bar_ts_ms, retry_seq, run_tag "
                "FROM envelopes WHERE run_id = ?",
                (self.run_id,),
            ).fetchall()
            pending_rows = conn.execute(
                "SELECT client_order_id, intent_key, resolution, "
                "       dispatch_kind, order_ids, parked_ts_ms "
                "FROM pending_verifications "
                "WHERE run_id = ?",
                (self.run_id,),
            ).fetchall()

        for row in envelope_rows:
            envelopes[row['intent_key']] = EnvelopeRecord(
                key=row['intent_key'],
                bar_ts_ms=int(row['bar_ts_ms']),
                retry_seq=int(row['retry_seq']),
                run_tag=row['run_tag'],
            )

        for row in pending_rows:
            raw_ids = row['order_ids'] or '[]'
            pending[row['client_order_id']] = PendingRecord(
                key=row['intent_key'],
                coid=row['client_order_id'],
                resolution=row['resolution'],
                dispatch_kind=row['dispatch_kind'] or 'new',
                order_ids=json.loads(raw_ids),
                parked_ts_ms=int(row['parked_ts_ms']),
            )

        return envelopes, pending

    # noinspection SqlResolve
    def iter_pending_resolutions(self) -> list[PendingRecord]:
        """Fetch parked rows that the plugin has already resolved.

        Called by the engine's ``_verify_pending_dispatches`` at the
        start of every sync to learn which COIDs the plugin wrote a
        ``record_resolution`` entry for. Returned records always have a
        non-``None`` ``resolution`` — still-parked (unresolved) rows are
        skipped.
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT client_order_id, intent_key, resolution, "
                "       dispatch_kind, order_ids, parked_ts_ms "
                "FROM pending_verifications "
                "WHERE run_id = ? AND resolution IS NOT NULL",
                (self.run_id,),
            ).fetchall()
        return [
            PendingRecord(
                key=row['intent_key'],
                coid=row['client_order_id'],
                resolution=row['resolution'],
                dispatch_kind=row['dispatch_kind'] or 'new',
                order_ids=json.loads(row['order_ids'] or '[]'),
                parked_ts_ms=int(row['parked_ts_ms']),
            )
            for row in rows
        ]

    # --- Orders ------------------------------------------------------------

    def upsert_order(
            self, client_order_id: str, **fields: Any,
    ) -> None:
        """UPSERT an order row — insert a new one or update an existing one.

        Accepted fields: ``symbol``, ``side``, ``qty``, ``state``,
        ``intent_key``, ``exchange_order_id``, ``from_entry``,
        ``pine_entry_id``, ``sl_level``, ``tp_level``, ``trailing_stop``,
        ``trailing_distance``, ``filled_qty``, ``extras``. Missing
        fields are filled with the DB defaults on insert; on update
        only the explicitly passed fields are written.

        ``extras`` is supplied as a dict and serialised to a JSON string.

        :raises ValueError: When inserting a new row with required
            fields missing (``symbol``, ``side``, ``qty``, ``state``).
        """
        now = _now_ms()
        extras = fields.pop('extras', None)
        extras_json = json.dumps(extras) if extras is not None else None

        with self._store.transaction():
            existing = self._store._conn.execute(
                "SELECT 1 FROM orders "
                "WHERE run_instance_id = ? AND client_order_id = ?",
                (self.run_instance_id, client_order_id),
            ).fetchone()

            if existing is None:
                required = ('symbol', 'side', 'qty', 'state')
                missing = [r for r in required if r not in fields]
                if missing:
                    raise ValueError(
                        f"upsert_order({client_order_id!r}) new row, "
                        f"missing required fields: {missing}"
                    )
                self._store._conn.execute(
                    "INSERT INTO orders ("
                    "  run_instance_id, client_order_id, plugin_name,"
                    "  intent_key, exchange_order_id, symbol, side, qty,"
                    "  filled_qty, state, from_entry, pine_entry_id,"
                    "  sl_level, tp_level, trailing_stop, trailing_distance,"
                    "  created_ts_ms, updated_ts_ms, extras"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        self.run_instance_id, client_order_id, self._store._plugin_name,
                        fields.get('intent_key'), fields.get('exchange_order_id'),
                        fields['symbol'], fields['side'], fields['qty'],
                        fields.get('filled_qty', 0.0), fields['state'],
                        fields.get('from_entry'), fields.get('pine_entry_id'),
                        fields.get('sl_level'), fields.get('tp_level'),
                        int(bool(fields.get('trailing_stop', False))),
                        fields.get('trailing_distance'),
                        now, now, extras_json,
                    ),
                )
                return

            # Update path: only the explicitly passed fields are written.
            sets: list[str] = []
            params: list[Any] = []
            for col in (
                    'intent_key', 'exchange_order_id', 'symbol', 'side', 'qty',
                    'filled_qty', 'state', 'from_entry', 'pine_entry_id',
                    'sl_level', 'tp_level', 'trailing_distance',
            ):
                if col in fields:
                    sets.append(f"{col} = ?")
                    params.append(fields[col])
            if 'trailing_stop' in fields:
                sets.append("trailing_stop = ?")
                params.append(int(bool(fields['trailing_stop'])))
            if extras_json is not None:
                sets.append("extras = ?")
                params.append(extras_json)
            sets.append("updated_ts_ms = ?")
            params.append(now)
            params.extend([self.run_instance_id, client_order_id])

            self._store._conn.execute(
                f"UPDATE orders SET {', '.join(sets)} "
                f"WHERE run_instance_id = ? AND client_order_id = ?",
                params,
            )

    def set_order_state(self, client_order_id: str, state: str) -> None:
        """Single-field update: ``orders.state``."""
        self.upsert_order(client_order_id, state=state)

    def set_exchange_id(
            self, client_order_id: str, exchange_order_id: str,
    ) -> None:
        """Populate ``orders.exchange_order_id`` (Capital.com confirm, IB orderId, ...)."""
        self.upsert_order(client_order_id, exchange_order_id=exchange_order_id)

    def set_risk(
            self, client_order_id: str, *,
            sl: float | None = None,
            tp: float | None = None,
            trailing_stop: bool | None = None,
            trailing_distance: float | None = None,
    ) -> None:
        """Update SL/TP/trailing attributes in one go.

        A ``None`` parameter *does not* erase the existing value — it
        just indicates that the caller is not setting it now. To clear
        a value, pass an explicit ``sl=0.0`` or use a dedicated UPDATE
        (no delete method exists yet — added if a real need arises).
        """
        fields: dict[str, Any] = {}
        if sl is not None:
            fields['sl_level'] = sl
        if tp is not None:
            fields['tp_level'] = tp
        if trailing_stop is not None:
            fields['trailing_stop'] = trailing_stop
        if trailing_distance is not None:
            fields['trailing_distance'] = trailing_distance
        if fields:
            self.upsert_order(client_order_id, **fields)

    def set_filled(self, client_order_id: str, filled_qty: float) -> None:
        """Update ``orders.filled_qty`` (non-incremental — caller passes the full amount)."""
        self.upsert_order(client_order_id, filled_qty=filled_qty)

    def reopen_order(self, client_order_id: str) -> None:
        """Re-activate a previously closed order for a fresh lifecycle.

        Typical use: a bracket leg row was closed by :meth:`close_order`
        on an earlier REJECTED attach (``state='rejected'``,
        ``closed_ts_ms`` set), then a later ``modify_exit`` /
        ``execute_exit`` re-attached a fresh protective leg at the
        broker under the same ``client_order_id`` — the row has to
        return to the live range (``iter_live_orders``, recovery,
        fill-fallback) or the post-persistence logic will not find it.

        Nulls ``closed_ts_ms`` and restarts ``created_ts_ms`` at now: the
        reopen begins a new dispatch lifecycle under the same id, and the
        persist-first row's creation instant is what plugins anchor their
        spent-duplicate guard on (a venue-returned original created long
        before this instant belongs to the first lifecycle, not to this
        send). The caller is responsible for harmonising ``state`` and
        the other per-lifecycle fields via :meth:`upsert_order`. For audit
        purposes the reopen itself writes an event (``order_reopened``),
        so the full lifecycle remains traceable from the ``events`` table.

        :raises: no specific error signalling. If the row does not
            exist or is no longer closed the SQL UPDATE affects zero
            rows and the method returns silently.
        """
        now = _now_ms()
        with self._store.transaction():
            existing = self._store._conn.execute(
                "SELECT closed_ts_ms FROM orders "
                "WHERE run_instance_id = ? AND client_order_id = ?",
                (self.run_instance_id, client_order_id),
            ).fetchone()
            if existing is None or existing['closed_ts_ms'] is None:
                return
            self._store._conn.execute(
                "UPDATE orders SET closed_ts_ms = NULL, created_ts_ms = ?, "
                "updated_ts_ms = ? "
                "WHERE run_instance_id = ? AND client_order_id = ?",
                (now, now, self.run_instance_id, client_order_id),
            )
            self._store._conn.execute(
                "INSERT INTO events ("
                "  run_instance_id, ts_ms, plugin_name, kind,"
                "  client_order_id, exchange_order_id, intent_key, payload"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.run_instance_id, now, self._store._plugin_name,
                    'order_reopened', client_order_id, None, None, None,
                ),
            )

    def close_order(self, client_order_id: str) -> None:
        """Close an order: set ``closed_ts_ms``, delete the related
        ``order_refs`` rows and write an ``order_closed`` audit event in
        a single transaction.

        Eagerly trimming ``order_refs`` keeps the table's size in line
        with the number of live orders. Historical dealReference /
        dealId lookups are served by the ``events`` table — that is why
        we also write an event here, carrying the ``exchange_order_id``
        valid at close time.
        """
        now = _now_ms()
        with self._store.transaction():
            exchange_order_id: str | None = None
            row = self._store._conn.execute(
                "SELECT exchange_order_id FROM orders "
                "WHERE run_instance_id = ? AND client_order_id = ?",
                (self.run_instance_id, client_order_id),
            ).fetchone()
            if row is not None:
                exchange_order_id = row['exchange_order_id']
            self._store._conn.execute(
                "UPDATE orders SET closed_ts_ms = ?, updated_ts_ms = ? "
                "WHERE run_instance_id = ? AND client_order_id = ?",
                (now, now, self.run_instance_id, client_order_id),
            )
            self._store._conn.execute(
                "DELETE FROM order_refs "
                "WHERE run_instance_id = ? AND client_order_id = ?",
                (self.run_instance_id, client_order_id),
            )
            self._store._conn.execute(
                "INSERT INTO events ("
                "  run_instance_id, ts_ms, plugin_name, kind,"
                "  client_order_id, exchange_order_id, intent_key, payload"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.run_instance_id, now, self._store._plugin_name,
                    'order_closed', client_order_id, exchange_order_id,
                    None, None,
                ),
            )

    # --- Order refs (generic alias lookup) --------------------------------

    def add_ref(
            self, client_order_id: str, ref_type: str, ref_value: str,
    ) -> None:
        """Record a broker-specific alias key.

        E.g. Capital.com's ``deal_reference`` from the POST response,
        followed by ``deal_id`` from the confirm. For IB:
        ``perm_id`` / ``order_id``. The
        ``(run_instance_id, ref_type, ref_value)`` triplet is unique.
        """
        now = _now_ms()
        with self._store.transaction():
            self._store._conn.execute(
                "INSERT INTO order_refs ("
                "  run_instance_id, ref_type, ref_value, client_order_id, created_ts_ms"
                ") VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(run_instance_id, ref_type, ref_value) DO UPDATE SET "
                "  client_order_id = excluded.client_order_id, "
                "  created_ts_ms = excluded.created_ts_ms",
                (self.run_instance_id, ref_type, ref_value, client_order_id, now),
            )

    def iter_refs_for_coid(
            self, client_order_id: str,
    ) -> Iterator[tuple[str, str]]:
        """Yield ``(ref_type, ref_value)`` pairs for one COID.

        Used by recovery to materialise all alias keys that were
        durably recorded before a crash. The narrow but real crash
        window is between ``add_ref(deal_reference, ...)`` (commits
        the alias) and the subsequent ``upsert_order(extras={...})``
        that mirrors it into ``orders.extras``: in that gap the
        ``deal_reference`` is only present in ``order_refs``, and the
        resume hook needs it to confirm the already-submitted order
        against the exchange.

        Filtered by the current ``run_instance_id`` — adoption (see
        :meth:`BrokerStore.open_run`) already migrates orphan refs
        into the live instance, so this matches the row's owner.
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT ref_type, ref_value FROM order_refs "
                "WHERE run_instance_id = ? AND client_order_id = ?",
                (self.run_instance_id, client_order_id),
            ).fetchall()
        for row in rows:
            yield row['ref_type'], row['ref_value']

    def find_by_ref(
            self, ref_type: str, ref_value: str,
    ) -> OrderRow | None:
        """Alias-based order lookup in O(log n).

        Joins ``order_refs`` × ``orders`` on the PK. A single indexed
        SELECT that reduces this use case to one DB call.
        """
        with self._store.read_lock() as conn:
            row = conn.execute(
                "SELECT o.* FROM orders o "
                "JOIN order_refs r ON "
                "  r.run_instance_id = o.run_instance_id "
                "  AND r.client_order_id = o.client_order_id "
                "WHERE r.run_instance_id = ? AND r.ref_type = ? AND r.ref_value = ?",
                (self.run_instance_id, ref_type, ref_value),
            ).fetchone()
        return _row_to_order(row) if row is not None else None

    # --- Queries ----------------------------------------------------------

    def get_order(self, client_order_id: str) -> OrderRow | None:
        """Direct lookup by CO-ID."""
        with self._store.read_lock() as conn:
            row = conn.execute(
                "SELECT * FROM orders "
                "WHERE run_instance_id = ? AND client_order_id = ?",
                (self.run_instance_id, client_order_id),
            ).fetchone()
        return _row_to_order(row) if row is not None else None

    def get_order_for_run_id(self, client_order_id: str) -> OrderRow | None:
        """Look up ``client_order_id`` across every process instance of this logical run.

        Scoped to ``runs.run_id`` like :meth:`iter_closed_orders_for_run_id`:
        a restart re-homes only the live rows into the new instance, so a row
        closed before it stays with the instance that closed it, while the
        journal's envelope anchors outlive the restart. This instance's own row
        wins; otherwise the most recently updated row of an earlier instance.
        Read-only.

        :param client_order_id: The client order id to look up.
        """
        with self._store.read_lock() as conn:
            row = conn.execute(
                "SELECT o.* FROM orders AS o "
                "JOIN runs AS r ON o.run_instance_id = r.run_instance_id "
                "WHERE r.run_id = ? AND o.client_order_id = ? "
                "ORDER BY o.run_instance_id = ? DESC, o.updated_ts_ms DESC "
                "LIMIT 1",
                (self.run_id, client_order_id, self.run_instance_id),
            ).fetchone()
        return _row_to_order(row) if row is not None else None

    def iter_live_orders(
            self, *,
            from_entry: str | None = None,
    ) -> Iterator[OrderRow]:
        """Iterator over this run's live (not yet closed) orders.

        A run trades exactly one instrument, so there is no symbol filter:
        its rows spell that instrument differently -- the sync engine
        journals under the chart ticker (``BTCUSD.P``), a plugin under the
        venue wire name (``BTCUSD``) -- and a filter by either spelling
        would hide the other writer's rows.

        The partial index (``idx_orders_live``) serves the filter; a
        realistic one-way Pine strategy has fewer than 50 live rows at
        any time, so the query cost is negligible.
        """
        sql = (
            "SELECT * FROM orders "
            "WHERE run_instance_id = ? AND closed_ts_ms IS NULL"
        )
        params: list[Any] = [self.run_instance_id]
        if from_entry is not None:
            sql += " AND from_entry = ?"
            params.append(from_entry)
        with self._store.read_lock() as conn:
            rows = conn.execute(sql, params).fetchall()
        for row in rows:
            yield _row_to_order(row)

    def iter_orders_in_state_for_run_id(self, state: str) -> Iterator[OrderRow]:
        """Iterate every order row in ``state`` of this logical run, live or closed.

        Scoped to ``runs.run_id`` like :meth:`iter_events_by_kind_for_run_id`:
        the rows of every process instance of the run, the closed ones
        included, until the retention purge removes them
        (:meth:`BrokerStore.cleanup_old_data`). Oldest first. Read-only.

        :param state: The ``orders.state`` value to match.
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT o.* FROM orders AS o "
                "JOIN runs AS r ON o.run_instance_id = r.run_instance_id "
                "WHERE r.run_id = ? AND o.state = ? "
                "ORDER BY o.created_ts_ms",
                (self.run_id, state),
            ).fetchall()
        for row in rows:
            yield _row_to_order(row)

    def iter_closed_orders_for_run_id(self, *, from_entry: str) -> Iterator[OrderRow]:
        """Iterate the closed order rows of this logical run under one parent entry.

        Scoped to ``runs.run_id`` like :meth:`iter_orders_in_state_for_run_id`:
        a restart re-homes only the live rows into the new instance, so a row
        closed before it stays with the instance that closed it. Oldest first.
        Read-only.

        :param from_entry: The parent entry id the rows protect.
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT o.* FROM orders AS o "
                "JOIN runs AS r ON o.run_instance_id = r.run_instance_id "
                "WHERE r.run_id = ? AND o.from_entry = ? "
                "AND o.closed_ts_ms IS NOT NULL "
                "ORDER BY o.created_ts_ms",
                (self.run_id, from_entry),
            ).fetchall()
        for row in rows:
            yield _row_to_order(row)

    def iter_orders_closed_since_for_run_id(self, since_ts_ms: int) -> Iterator[OrderRow]:
        """Iterate the order rows of this logical run closed at or after ``since_ts_ms``.

        Scoped to ``runs.run_id`` like :meth:`iter_closed_orders_for_run_id`:
        the rows every process instance of the run closed, until the
        retention purge removes them. Oldest closed first. Read-only.

        :param since_ts_ms: Lower bound on ``closed_ts_ms`` (inclusive).
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT o.* FROM orders AS o "
                "JOIN runs AS r ON o.run_instance_id = r.run_instance_id "
                "WHERE r.run_id = ? AND o.closed_ts_ms IS NOT NULL "
                "AND o.closed_ts_ms >= ? "
                "ORDER BY o.closed_ts_ms",
                (self.run_id, since_ts_ms),
            ).fetchall()
        for row in rows:
            yield _row_to_order(row)

    def foreign_live_exchange_order_ids(self) -> set[str]:
        """Return physical order ids claimed by another run on this account and instrument.

        Ended run instances remain authoritative owners while their order row is
        still live. This lets a restarting sibling distinguish genuinely
        untracked venue exposure from a position opened by another run label.

        The instrument is the runs' own symbol, never the rows': one run's
        rows spell it both as the chart ticker and as the venue wire name.

        :return: Non-empty exchange order ids owned outside this run instance.
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT DISTINCT owned.exchange_order_id "
                "FROM orders owned "
                "JOIN runs owner_run "
                "  ON owner_run.run_instance_id = owned.run_instance_id "
                "JOIN runs current_run "
                "  ON current_run.run_instance_id = ? "
                "WHERE owned.run_instance_id != ? "
                "  AND owned.closed_ts_ms IS NULL "
                "  AND owned.exchange_order_id IS NOT NULL "
                "  AND owned.exchange_order_id != '' "
                "  AND owner_run.symbol = current_run.symbol "
                "  AND owner_run.account_id = current_run.account_id "
                "  AND owner_run.plugin_name = current_run.plugin_name",
                (self.run_instance_id, self.run_instance_id),
            ).fetchall()
        return {str(row['exchange_order_id']) for row in rows}

    # --- Events -----------------------------------------------------------

    def log_event(
            self, kind: str, *,
            client_order_id: str | None = None,
            exchange_order_id: str | None = None,
            intent_key: str | None = None,
            payload: dict | None = None,
    ) -> None:
        """Write an audit event.

        ``payload`` is serialised to JSON; plugin-specific fields can
        be added freely.
        """
        now = _now_ms()
        payload_json = json.dumps(payload) if payload is not None else None
        with self._store.transaction():
            self._store._conn.execute(
                "INSERT INTO events ("
                "  run_instance_id, ts_ms, plugin_name, kind,"
                "  client_order_id, exchange_order_id, intent_key, payload"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.run_instance_id, now, self._store._plugin_name, kind,
                    client_order_id, exchange_order_id, intent_key, payload_json,
                ),
            )

    def find_event_by_intent_key(
            self, intent_key: str, kind: str,
    ) -> bool:
        """Return ``True`` iff at least one event with the given
        ``intent_key`` and ``kind`` exists for this *logical* run.

        Scoped to ``run_id``, not ``run_instance_id`` — the engine's
        startup replay uses this to detect whether a defensive-close
        FILL event was recorded in a *previous* process instance (whose
        adopted orders carry over into the current run). A query
        scoped to the current ``run_instance_id`` would always miss
        cross-restart settlements and re-arm markers that are already
        done.

        The JOIN cost is amortised over the rare set of startup-replay
        invocations; the ``runs.run_id`` lookup uses the existing
        ``idx_runs_run_id`` index.
        """
        with self._store.read_lock() as conn:
            row = conn.execute(
                "SELECT 1 FROM events AS e "
                "JOIN runs AS r ON e.run_instance_id = r.run_instance_id "
                "WHERE r.run_id = ? AND e.intent_key = ? AND e.kind = ? "
                "LIMIT 1",
                (self.run_id, intent_key, kind),
            ).fetchone()
        return row is not None

    def iter_events_by_kind_since(
            self, kind: str, since_ts_ms: int,
    ) -> Iterator[dict]:
        """Iterate event payloads of a given ``kind`` since ``since_ts_ms``.

        ASC by ``ts_ms``; only payloads that JSON-deserialise
        successfully are yielded (empty or malformed payloads are
        skipped). Used by plugin-side cross-restart recovery (e.g.
        activity-cursor rebuild) so the persisted audit-event tail can
        be read without dropping down to raw SQL.

        :param kind: Filter on ``events.kind``.
        :param since_ts_ms: Lower bound on ``ts_ms`` (inclusive).
        :return: Iterator of payload dicts in insertion order.
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT payload FROM events "
                "WHERE run_instance_id = ? AND kind = ? AND ts_ms >= ? "
                "ORDER BY ts_ms",
                (self.run_instance_id, kind, since_ts_ms),
            ).fetchall()
        for row in rows:
            raw = row['payload']
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except ValueError:
                continue

    def iter_events_by_kind_for_run_id(
            self, kind: str,
    ) -> Iterator[tuple[str | None, str | None, str | None, dict]]:
        """Iterate events of a given ``kind`` across every run instance
        sharing this logical ``run_id``.

        Scoped to ``runs.run_id`` (not ``run_instance_id``) — the engine's
        startup replay uses this to recover dedup state from
        ``defensive_close_filled`` audit events written by prior process
        instances. The ``find_event_by_intent_key`` helper only answers
        "does any matching event exist?"; this iterator returns the
        identifying columns + payload so callers can reseed in-memory
        caches.

        Yields ``(intent_key, client_order_id, exchange_order_id,
        payload_dict)`` tuples in insertion order. Rows with malformed
        payloads yield an empty dict (the column data is still
        useful).
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT e.intent_key, e.client_order_id, e.exchange_order_id, "
                "       e.payload "
                "FROM events AS e "
                "JOIN runs AS r ON e.run_instance_id = r.run_instance_id "
                "WHERE r.run_id = ? AND e.kind = ? "
                "ORDER BY e.ts_ms",
                (self.run_id, kind),
            ).fetchall()
        for row in rows:
            raw = row['payload']
            payload: dict = {}
            if raw:
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    payload = parsed
            yield (
                row['intent_key'],
                row['client_order_id'],
                row['exchange_order_id'],
                payload,
            )

    def latest_event_for_run_id(
            self, kinds: Iterable[str],
    ) -> tuple[str, dict] | None:
        """Return the most recently written event of any of ``kinds`` for this logical run.

        Scoped to ``runs.run_id`` like :meth:`iter_events_by_kind_for_run_id`
        and ordered by insertion, so events of different kinds written by
        different process instances compare in the order they happened.

        :param kinds: The event kinds to consider.
        :return: ``(kind, payload)``, the payload an empty dict when it is
            missing or malformed; ``None`` when no such event exists.
        """
        kind_list = list(kinds)
        if not kind_list:
            return None
        placeholders = ', '.join('?' for _ in kind_list)
        with self._store.read_lock() as conn:
            row = conn.execute(
                "SELECT e.kind, e.payload "
                "FROM events AS e "
                "JOIN runs AS r ON e.run_instance_id = r.run_instance_id "
                f"WHERE r.run_id = ? AND e.kind IN ({placeholders}) "
                "ORDER BY e.id DESC LIMIT 1",
                (self.run_id, *kind_list),
            ).fetchone()
        if row is None:
            return None
        payload: dict = {}
        raw = row['payload']
        if raw:
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                payload = parsed
        return row['kind'], payload

    def delete_superseded_events(self, kind: str) -> int:
        """Delete every event of ``kind`` of this logical run but the newest one.

        For a kind of which only the newest event is ever read
        (:meth:`latest_event_for_run_id`), such as the binding book
        (:data:`ENTRY_BOOK_EVENT_KIND`): the writer calls this after its own
        write committed, so the stored events of the kind stay bounded by one
        per run. Scoped to ``runs.run_id`` like :meth:`latest_event_for_run_id`,
        so the events earlier process instances of the run wrote go too. The
        newest event is never deleted: a crash, or a failure of this call,
        leaves more events, never none.

        :param kind: The event kind to trim.
        :return: Number of deleted events.
        """
        with self._store.transaction() as conn:
            return conn.execute(
                "DELETE FROM events "
                "WHERE kind = ? "
                "  AND run_instance_id IN ("
                "      SELECT run_instance_id FROM runs WHERE run_id = ?) "
                "  AND id < ("
                "      SELECT MAX(e.id) FROM events AS e "
                "      JOIN runs AS r ON r.run_instance_id = e.run_instance_id "
                "      WHERE r.run_id = ? AND e.kind = ?)",
                (kind, self.run_id, self.run_id, kind),
            ).rowcount

    def keyed_events_for_run_id(self, kind: str) -> dict[str, dict]:
        """The payload of every keyed event of ``kind`` of this logical run, by key.

        Reads what :meth:`replace_keyed_events` wrote: the key is the event's
        ``client_order_id`` column. Scoped to ``runs.run_id`` like
        :meth:`latest_event_for_run_id`, so the events earlier process
        instances of the run wrote count too. Should a key hold several
        events, the newest one wins; a missing or malformed payload reads as
        an empty dict.

        :param kind: The event kind.
        :return: Key -> payload.
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT e.client_order_id, e.payload "
                "FROM events AS e "
                "JOIN runs AS r ON e.run_instance_id = r.run_instance_id "
                "WHERE r.run_id = ? AND e.kind = ? AND e.client_order_id IS NOT NULL "
                "ORDER BY e.id",
                (self.run_id, kind),
            ).fetchall()
        values: dict[str, dict] = {}
        for row in rows:
            payload: dict = {}
            raw = row['payload']
            if raw:
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    payload = parsed
            values[row['client_order_id']] = payload
        return values

    def replace_keyed_events(self, kind: str, values: Mapping[str, dict],
                             removed: Iterable[str] = ()) -> None:
        """Make the run hold one event of ``kind`` per key of ``values``, and none for ``removed``.

        A keyed event stores its key in the ``client_order_id`` column. Each
        key of ``values`` gets a fresh event with the given payload, the
        run's older events of that key (any process instance of the logical
        run) are deleted, and so are all events of the keys in ``removed``;
        keys named in neither keep their events. One transaction: it nests
        into the caller's (:meth:`transaction`), so the keyed events can land
        together with another write or not at all.

        :param kind: The event kind.
        :param values: Key -> payload to store.
        :param removed: Keys whose events are deleted.
        """
        doomed = [*values, *removed]
        now = _now_ms()
        with self._store.transaction() as conn:
            for start in range(0, len(doomed), _KEYED_EVENT_BATCH):
                batch = doomed[start:start + _KEYED_EVENT_BATCH]
                placeholders = ', '.join('?' for _ in batch)
                conn.execute(
                    "DELETE FROM events "
                    "WHERE kind = ? "
                    "  AND run_instance_id IN ("
                    "      SELECT run_instance_id FROM runs WHERE run_id = ?) "
                    f"  AND client_order_id IN ({placeholders})",
                    (kind, self.run_id, *batch),
                )
            conn.executemany(
                "INSERT INTO events ("
                "  run_instance_id, ts_ms, plugin_name, kind,"
                "  client_order_id, exchange_order_id, intent_key, payload"
                ") VALUES (?, ?, ?, ?, ?, NULL, NULL, ?)",
                [(self.run_instance_id, now, self._store._plugin_name, kind,
                  key, json.dumps(payload))
                 for key, payload in values.items()],
            )

    # --- Fill receipts ------------------------------------------------------

    # noinspection SqlResolve
    def record_fill_receipts(self, receipts: Iterable[FillReceipt]) -> None:
        """Write the sync engine's receipts of fills it took (:class:`FillReceipt`).

        Engine-only: the sync engine calls it in the transaction of its
        binding-book write (:meth:`~OrderSyncEngine._persist_entry_book`),
        so it nests into the caller's :meth:`transaction`. An existing
        receipt of the same ``fill_id`` is replaced: ``booked`` never goes
        back to ``False``, ``fee`` and the order ids take the new values, a
        missing ``entry_id`` keeps the stored one and ``qty`` never shrinks.

        :param receipts: The receipts to write.
        """
        now = _now_ms()
        rows = [(self.run_id, receipt.fill_id, int(receipt.booked), float(receipt.fee),
                 receipt.client_order_id, receipt.order_id, receipt.entry_id,
                 float(receipt.qty), now)
                for receipt in receipts]
        if not rows:
            return
        with self._store.transaction() as conn:
            conn.executemany(
                "INSERT INTO fill_receipts ("
                "  run_id, fill_id, booked, fee, client_order_id, order_id, entry_id, qty, "
                "  ts_ms"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (run_id, fill_id) DO UPDATE SET "
                "  booked = MAX(fill_receipts.booked, excluded.booked), "
                "  fee = excluded.fee, "
                "  client_order_id = COALESCE(excluded.client_order_id, "
                "                             fill_receipts.client_order_id), "
                "  order_id = COALESCE(excluded.order_id, fill_receipts.order_id), "
                "  entry_id = COALESCE(excluded.entry_id, fill_receipts.entry_id), "
                "  qty = MAX(fill_receipts.qty, excluded.qty), "
                "  ts_ms = excluded.ts_ms",
                rows,
            )

    # noinspection SqlResolve
    def fill_receipt(self, fill_id: str) -> FillReceipt | None:
        """The sync engine's receipt of a fill, ``None`` when it has none.

        Scoped to the logical run, so a receipt an earlier process of the run
        wrote is found. A receipt is written in the transaction of the
        engine's binding-book write after the fill was routed, so within the
        process that yielded the fill it appears only once the engine has
        drained and booked it (the next sync at the latest, unless a storage
        failure delays it).

        :param fill_id: The fill's :attr:`~OrderEvent.fill_id`.
        :return: The receipt; ``None`` when the engine never took the fill
            nor a fee of it, or the retention purge removed it
            (:meth:`BrokerStore.cleanup_old_data`).
        """
        with self._store.read_lock() as conn:
            row = conn.execute(
                "SELECT * FROM fill_receipts WHERE run_id = ? AND fill_id = ?",
                (self.run_id, fill_id),
            ).fetchone()
        if row is None:
            return None
        return _fill_receipt_from_row(row)

    # noinspection SqlResolve
    def order_fill_receipts(self, order_id: str) -> list[FillReceipt]:
        """The run's receipts of the fills the engine took of one venue order.

        Scoped to the logical run, in write order; a receipt of a fee alone
        (:attr:`FillReceipt.booked` ``False``) is left out. Tells a plugin
        how much of an order the engine holds when the venue's own execution
        list does not show it.

        :param order_id: The venue order id (:attr:`FillReceipt.order_id`).
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT * FROM fill_receipts WHERE run_id = ? AND order_id = ? AND booked = 1 "
                "ORDER BY ts_ms, fill_id",
                (self.run_id, order_id),
            ).fetchall()
        return [_fill_receipt_from_row(row) for row in rows]

    # noinspection SqlResolve
    def iter_entry_fill_receipts(self) -> list[FillReceipt]:
        """The run's receipts of entry-leg fills (:attr:`FillReceipt.entry_id` set).

        Scoped to the logical run, in write order.
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT * FROM fill_receipts WHERE run_id = ? AND entry_id IS NOT NULL "
                "ORDER BY ts_ms, fill_id",
                (self.run_id,),
            ).fetchall()
        return [_fill_receipt_from_row(row) for row in rows]

    def fill_delivered(self, fill_id: str) -> bool:
        """Whether the sync engine took a fill: its receipt exists and is ``booked``.

        ``True`` means the store holds the engine's books with the fill in
        them (or the engine's decision that it must not move them, see
        :attr:`~OrderEvent.journaled_before_restart`):
        delivering it again is ignored. ``False`` means the engine has not
        taken it, or only a fee of it.

        :param fill_id: The fill's :attr:`~OrderEvent.fill_id`.
        """
        receipt = self.fill_receipt(fill_id)
        return receipt is not None and receipt.booked

    # --- Strategy statistics -----------------------------------------------

    @property
    def retention_days(self) -> int:
        """The store's retention window in days (:attr:`BrokerStore.retention_days`)."""
        return self._store.retention_days

    # noinspection SqlResolve
    def strategy_state(self) -> dict[str, Any] | None:
        """The stored strategy statistics of this logical run, ``None`` when none is stored.

        What :meth:`write_strategy_state` wrote last, by any process instance
        of the run (a restart, or the store copied to another host).

        :raises ValueError: When the stored payload is not a JSON object.
        """
        with self._store.read_lock() as conn:
            row = conn.execute(
                "SELECT payload FROM strategy_state WHERE run_id = ?",
                (self.run_id,),
            ).fetchone()
        if row is None:
            return None
        payload = json.loads(row['payload'])
        if not isinstance(payload, dict):
            raise ValueError("the stored strategy state is not a JSON object")
        return payload

    # noinspection SqlResolve
    def strategy_closed_trades(self, *, from_trade_no: int,
                               since_ms: int) -> list[tuple[int, dict[str, Any]]]:
        """The stored closed trades of this logical run, oldest first.

        :param from_trade_no: The lowest trade number to return.
        :param since_ms: Only trades that closed at or after this time (epoch
            ms) are returned.
        :return: ``(trade_no, payload)`` pairs in trade-number order.
        :raises ValueError: When a stored payload is not a JSON object.
        """
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT trade_no, payload FROM strategy_closed_trades "
                "WHERE run_id = ? AND trade_no >= ? AND exit_time_ms >= ? "
                "ORDER BY trade_no",
                (self.run_id, from_trade_no, since_ms),
            ).fetchall()
        trades: list[tuple[int, dict[str, Any]]] = []
        for row in rows:
            payload = json.loads(row['payload'])
            if not isinstance(payload, dict):
                raise ValueError(
                    f"stored closed trade #{row['trade_no']} is not a JSON object")
            trades.append((int(row['trade_no']), payload))
        return trades

    # noinspection SqlResolve
    def write_strategy_state(
            self, payload: Mapping[str, Any] | None,
            closed_trades: Mapping[int, tuple[int, Mapping[str, Any]]],
            *, keep_from_trade_no: int,
    ) -> None:
        """Write the strategy statistics of this logical run.

        Engine-only: the sync engine calls it in the transaction of its
        binding-book write (:meth:`~OrderSyncEngine._persist_entry_book`), so
        it nests into the caller's :meth:`transaction` and lands with the
        fills it booked, or not at all.

        :param payload: The aggregates and open trades, replacing the stored
            ones; ``None`` keeps them.
        :param closed_trades: Trade number -> ``(exit time in epoch ms,
            payload)`` of the closed trades to store, replacing stored ones of
            the same number.
        :param keep_from_trade_no: The run's stored closed trades numbered
            below this are deleted (the window of the newest
            :data:`STRATEGY_CLOSED_TRADES_LIMIT`); 1 or less deletes none.
        """
        now = _now_ms()
        with self._store.transaction() as conn:
            if payload is not None:
                conn.execute(
                    "INSERT INTO strategy_state (run_id, payload, ts_ms) VALUES (?, ?, ?) "
                    "ON CONFLICT (run_id) DO UPDATE SET "
                    "  payload = excluded.payload, ts_ms = excluded.ts_ms",
                    (self.run_id, json.dumps(payload, sort_keys=True), now),
                )
            if closed_trades:
                conn.executemany(
                    "INSERT INTO strategy_closed_trades ("
                    "  run_id, trade_no, exit_time_ms, payload"
                    ") VALUES (?, ?, ?, ?) "
                    "ON CONFLICT (run_id, trade_no) DO UPDATE SET "
                    "  exit_time_ms = excluded.exit_time_ms, payload = excluded.payload",
                    [(self.run_id, int(trade_no), int(exit_ms),
                      json.dumps(trade, sort_keys=True))
                     for trade_no, (exit_ms, trade) in closed_trades.items()],
                )
            if keep_from_trade_no > 1:
                conn.execute(
                    "DELETE FROM strategy_closed_trades WHERE run_id = ? AND trade_no < ?",
                    (self.run_id, keep_from_trade_no),
                )

    # --- Spot inventory: execution ledger ----------------------------------

    # noinspection SqlResolve
    def record_spot_execution(
            self, account_id: str, product_id: str, *,
            fill_id: str,
            side: str,
            base_delta: str,
            quote_delta: str,
            price: str,
            fee_amount: str,
            fee_currency: str,
            ts_ms: int,
            venue_seq: int | None = None,
            exchange_order_id: str | None = None,
            client_order_id: str | None = None,
            delivered: bool = False,
    ) -> bool:
        """Append one venue execution to the spot ledger.

        Idempotent on the ``(account_id, product_id, fill_id)`` primary
        key: re-recording an already-known fill (overlapping catch-up
        window, PUSH replay, restart) is a no-op and returns ``False``.
        The row is stamped with this context's logical ``run_id`` — the
        PK deliberately excludes it, so the same venue execution can
        never be booked under two logical runs; use
        :meth:`spot_execution_owner` to inspect a conflicting row.

        Numeric parameters are canonical decimal strings produced by
        :mod:`~pynecore.core.broker.spot_inventory` — the storage layer
        stores them verbatim.

        :param account_id: The plugin's authenticated account id (fill-id
            uniqueness dimension).
        :param product_id: Venue product identifier the fill belongs to.
        :param fill_id: The venue's execution id — the dedup key.
        :param side: ``'buy'`` or ``'sell'``.
        :param base_delta: Signed base-asset delta (canonical decimal string).
        :param quote_delta: Signed quote-asset delta (canonical decimal string).
        :param price: Fill price (canonical decimal string).
        :param fee_amount: Fee amount (canonical decimal string).
        :param fee_currency: Currency the fee was charged in.
        :param ts_ms: Venue execution timestamp (ms).
        :param venue_seq: The venue's monotonic execution-sequence number
            when it exposes one, else ``None``. Used only as a tiebreak
            in the fold ordering; a venue whose fills can share a
            millisecond MUST provide it or same-ms buy/sell pairs may
            replay reversed.
        :param exchange_order_id: Broker order ref, when known.
        :param client_order_id: Bot client-order-id, when the fill maps
            to a bot dispatch.
        :param delivered: ``True`` when the caller hands the fill to the
            sync engine in the same transaction (live outbox flip);
            ``False`` for catch-up rows that the next startup adoption
            folds into the synthesized position.
        :return: ``True`` if the row was inserted, ``False`` on dedup.
        """
        if side not in ('buy', 'sell'):
            raise ValueError(
                f"record_spot_execution: unknown side {side!r}; "
                f"expected 'buy' or 'sell'"
            )
        with self._store.transaction():
            cur = self._store._conn.execute(
                "INSERT INTO spot_executions ("
                "  run_id, account_id, product_id, fill_id,"
                "  exchange_order_id, client_order_id, side,"
                "  base_delta, quote_delta, price, fee_amount, fee_currency,"
                "  ts_ms, venue_seq, delivered"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(account_id, product_id, fill_id) DO NOTHING",
                (
                    self.run_id, account_id, product_id, fill_id,
                    exchange_order_id, client_order_id, side,
                    base_delta, quote_delta, price, fee_amount, fee_currency,
                    ts_ms, venue_seq, int(delivered),
                ),
            )
            return cur.rowcount == 1

    # noinspection SqlResolve
    def spot_execution_owner(
            self, account_id: str, product_id: str, fill_id: str,
    ) -> str | None:
        """Return the ``run_id`` that owns a ledger row, or ``None``.

        Used after a dedup'd :meth:`record_spot_execution` to distinguish
        the benign case (this run already recorded the fill) from the
        ownership conflict (another logical run booked it first).
        """
        with self._store.read_lock() as conn:
            row = conn.execute(
                "SELECT run_id FROM spot_executions "
                "WHERE account_id = ? AND product_id = ? AND fill_id = ?",
                (account_id, product_id, fill_id),
            ).fetchone()
        return None if row is None else row['run_id']

    # noinspection SqlResolve
    def iter_spot_executions(
            self, account_id: str, product_id: str, *,
            undelivered_only: bool = False,
    ) -> list[SpotExecutionRow]:
        """Fetch this logical run's LIVE ledger rows, oldest first.

        Deterministic order: ``(ts_ms, venue_seq, fill_id)`` — venue
        timestamps can tie, so the venue's own execution-sequence key
        (``COALESCE``d to 0 when absent) is the primary tiebreak and the
        fill-id the last resort. This keeps the inventory fold replayable
        and prevents a same-millisecond buy/sell pair from reordering
        into a false oversell. Returns a list (not a lazy iterator) so
        the read lock is not held while the caller processes rows.

        Rows retired by a startup quarantine recovery stay on disk as
        the audit trail but never surface here: they belong to a closed
        epoch whose net effect the fresh baseline already carries.
        """
        sql = (
            "SELECT * FROM spot_executions "
            "WHERE run_id = ? AND account_id = ? AND product_id = ? "
            "  AND retired = 0"
        )
        if undelivered_only:
            sql += " AND delivered = 0"
        sql += " ORDER BY ts_ms, COALESCE(venue_seq, 0), fill_id"
        with self._store.read_lock() as conn:
            rows = conn.execute(
                sql, (self.run_id, account_id, product_id),
            ).fetchall()
        return [_row_to_spot_execution(row) for row in rows]

    # noinspection SqlResolve
    def untaken_spot_executions(
            self, account_id: str, product_id: str,
    ) -> list[SpotExecutionRow]:
        """The ledger rows of this logical run whose fill the sync engine never took.

        A row without a ``booked`` receipt (:meth:`fill_delivered`), oldest
        first in the order of :meth:`iter_spot_executions`, whatever its
        ``delivered`` and ``retired`` markers say: both speak of the
        inventory, not of the engine's books. Only fills a missing receipt
        says something about are looked at: those younger than the store's
        receipts and than :attr:`retention_days` (:meth:`~BrokerStore.purge`
        deletes older receipts, never the rows of an open inventory).

        :param account_id: The plugin's authenticated account id.
        :param product_id: Venue product identifier.
        """
        with self._store.read_lock() as conn:
            kept_since = conn.execute(
                "SELECT applied_ts_ms FROM _migrations WHERE version = ?",
                (_FILL_RECEIPTS_VERSION,),
            ).fetchone()['applied_ts_ms']
            rows = conn.execute(
                "SELECT * FROM spot_executions "
                "WHERE run_id = ? AND account_id = ? AND product_id = ? AND ts_ms >= ? "
                "  AND NOT EXISTS ("
                "      SELECT 1 FROM fill_receipts r "
                "      WHERE r.run_id = spot_executions.run_id "
                "        AND r.fill_id = spot_executions.fill_id AND r.booked = 1) "
                "ORDER BY ts_ms, COALESCE(venue_seq, 0), fill_id",
                (self.run_id, account_id, product_id,
                 max(kept_since, _now_ms() - self.retention_days * 86_400_000)),
            ).fetchall()
        return [_row_to_spot_execution(row) for row in rows]

    # noinspection SqlResolve
    def retire_spot_executions(self, account_id: str, product_id: str) -> int:
        """Close out the run's live ledger rows during quarantine recovery.

        Retired rows leave the inventory fold (their net effect is
        absorbed into the fresh epoch's venue-balance baseline) and are
        flipped delivered so startup adoption never re-emits them; they
        stay on disk as the audit trail and keep serving the fill-id
        dedup against venue re-serves.

        :return: Number of rows retired.
        """
        with self._store.transaction():
            cursor = self._store._conn.execute(
                "UPDATE spot_executions SET retired = 1, delivered = 1 "
                "WHERE run_id = ? AND account_id = ? AND product_id = ? "
                "  AND retired = 0",
                (self.run_id, account_id, product_id),
            )
            return cursor.rowcount

    # noinspection SqlResolve
    def mark_spot_executions_delivered(
            self, account_id: str, product_id: str,
            fill_ids: list[str] | None = None,
    ) -> int:
        """Flip the ``delivered`` outbox marker on ledger rows.

        :param account_id: The plugin's authenticated account id.
        :param product_id: Venue product identifier.
        :param fill_ids: The rows to flip; ``None`` flips every
            undelivered row of this logical run (the startup-adoption
            watermark: the synthesized position the engine adopts already
            folds them, so they must never be re-delivered as events).
        :return: Number of rows flipped.
        """
        base_sql = (
            "UPDATE spot_executions SET delivered = 1 "
            "WHERE run_id = ? AND account_id = ? AND product_id = ? "
            "  AND delivered = 0"
        )
        with self._store.transaction():
            if fill_ids is None:
                return self._store._conn.execute(
                    base_sql, (self.run_id, account_id, product_id),
                ).rowcount
            flipped = 0
            # Chunked IN-lists — SQLite's bound-variable budget is finite.
            for start in range(0, len(fill_ids), 500):
                chunk = fill_ids[start:start + 500]
                placeholders = ','.join('?' * len(chunk))
                flipped += self._store._conn.execute(
                    f"{base_sql} AND fill_id IN ({placeholders})",
                    (self.run_id, account_id, product_id, *chunk),
                ).rowcount
            return flipped

    # --- Spot inventory: epoch ---------------------------------------------

    # noinspection SqlResolve
    def get_latest_spot_epoch(self, product_id: str) -> SpotEpochRow | None:
        """Fetch this logical run's newest epoch row for a product."""
        with self._store.read_lock() as conn:
            row = conn.execute(
                "SELECT * FROM spot_inventory_epoch "
                "WHERE run_id = ? AND product_id = ? "
                "ORDER BY epoch_seq DESC LIMIT 1",
                (self.run_id, product_id),
            ).fetchone()
        return None if row is None else _row_to_spot_epoch(row)

    # noinspection SqlResolve
    def insert_spot_epoch(
            self, *,
            account_id: str,
            base_asset: str,
            product_id: str,
            foreign_baseline: str,
            cursor_scope: str | None,
            exec_cursor: str | None,
            state: str = 'active',
            reread_until_ms: int | None = None,
    ) -> SpotEpochRow:
        """Insert the next epoch generation for a product.

        ``epoch_seq`` continues from this run's newest existing epoch
        (1 for the first). Runs inside the caller's transaction when one
        is open — the recovery path relies on this to make "write new
        epoch + activate" a single atomic span.

        :param reread_until_ms: When set, the epoch opens a reread window:
            reconciles read the history again from ``exec_cursor`` (kept as
            ``reread_cursor``) until this time.

        :return: The freshly inserted row.
        """
        _validate_spot_epoch_state(state)
        now = _now_ms()
        with self._store.transaction():
            row = self._store._conn.execute(
                "SELECT COALESCE(MAX(epoch_seq), 0) AS seq "
                "FROM spot_inventory_epoch "
                "WHERE run_id = ? AND product_id = ?",
                (self.run_id, product_id),
            ).fetchone()
            epoch_seq = int(row['seq']) + 1
            self._store._conn.execute(
                "INSERT INTO spot_inventory_epoch ("
                "  run_id, plugin_name, account_id, base_asset, product_id,"
                "  epoch_seq, foreign_baseline, cursor_scope, exec_cursor,"
                "  state, created_ts_ms, reread_cursor, reread_until_ms"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.run_id, self._store._plugin_name, account_id,
                    base_asset, product_id, epoch_seq, foreign_baseline,
                    cursor_scope, exec_cursor, state, now,
                    exec_cursor if reread_until_ms is not None else None,
                    reread_until_ms,
                ),
            )
        return SpotEpochRow(
            plugin_name=self._store._plugin_name,
            account_id=account_id,
            base_asset=base_asset,
            product_id=product_id,
            epoch_seq=epoch_seq,
            foreign_baseline=foreign_baseline,
            cursor_scope=cursor_scope,
            exec_cursor=exec_cursor,
            state=state,
            created_ts_ms=now,
            reread_cursor=exec_cursor if reread_until_ms is not None else None,
            reread_until_ms=reread_until_ms,
        )

    # noinspection SqlResolve
    def set_spot_epoch_state(
            self, product_id: str, epoch_seq: int, state: str,
    ) -> None:
        """Update one epoch row's lifecycle state."""
        _validate_spot_epoch_state(state)
        with self._store.transaction():
            self._store._conn.execute(
                "UPDATE spot_inventory_epoch SET state = ? "
                "WHERE run_id = ? AND product_id = ? AND epoch_seq = ?",
                (state, self.run_id, product_id, epoch_seq),
            )

    # noinspection SqlResolve
    def set_spot_epoch_cursor(
            self, product_id: str, epoch_seq: int, exec_cursor: str | None,
    ) -> None:
        """Advance the durable execution-history cursor.

        MUST be called inside the same transaction that recorded every
        execution before the new cursor position (the caller opens the
        span; this joins it) — a cursor ahead of the recorded ledger
        would silently skip fills on the next catch-up.
        """
        with self._store.transaction():
            self._store._conn.execute(
                "UPDATE spot_inventory_epoch SET exec_cursor = ? "
                "WHERE run_id = ? AND product_id = ? AND epoch_seq = ?",
                (exec_cursor, self.run_id, product_id, epoch_seq),
            )

    # noinspection SqlResolve
    def clear_spot_epoch_reread(self, product_id: str, epoch_seq: int) -> None:
        """Close an epoch's reread window: the history's cursor advances freely again."""
        with self._store.transaction():
            self._store._conn.execute(
                "UPDATE spot_inventory_epoch "
                "SET reread_cursor = NULL, reread_until_ms = NULL "
                "WHERE run_id = ? AND product_id = ? AND epoch_seq = ?",
                (self.run_id, product_id, epoch_seq),
            )

    # noinspection SqlResolve
    def set_spot_epoch_pending_conflict(
            self, product_id: str, epoch_seq: int, *,
            ts_ms: int | None,
            payload: dict | None = None,
    ) -> None:
        """Persist (or clear) the runtime settlement-grace conflict state.

        A balance-invariant mismatch first observed at runtime arms this
        marker instead of quarantining immediately — settlement lag is a
        *temporal* state, not a numeric tolerance. Persisting it keeps
        the grace clock monotonic across crashes: a crash loop cannot
        keep resetting the window and mask a real drift. ``ts_ms=None``
        clears the marker (the invariant reconciled).
        """
        payload_json = json.dumps(payload) if payload is not None else None
        with self._store.transaction():
            self._store._conn.execute(
                "UPDATE spot_inventory_epoch "
                "SET pending_conflict_ts_ms = ?, pending_conflict = ? "
                "WHERE run_id = ? AND product_id = ? AND epoch_seq = ?",
                (ts_ms, payload_json, self.run_id, product_id, epoch_seq),
            )

    # --- Spot inventory: asset-ownership lease ------------------------------

    # noinspection SqlResolve
    def claim_spot_asset(
            self, account_id: str, base_asset: str, quote_asset: str, *,
            stale_threshold_ms: int = STALE_THRESHOLD_MS,
    ) -> bool:
        """Claim (or refresh) the exclusive base-asset lease for this run.

        One active logical run per ``(plugin, account, base_asset)``.
        The lease is keyed on the PHYSICAL ``run_instance_id`` (``run_id``
        is reused across restarts by design). Own-instance re-claim
        refreshes the heartbeat; a lease held by a DIFFERENT instance is
        taken over only when that instance is no longer live — its
        ``runs`` row ended cleanly (a normal restart handing off) or its
        lease heartbeat went stale (a crash). A prior instance that is
        still live keeps the lease, so the claimant starts quarantined.

        Two guards this enforces:

        - **Physical-instance fencing.** A resumed zombie carries the
          same ``run_id`` as the replacement instance that already took
          its lease, but a different ``run_instance_id``. Keying on the
          instance (and checking the prior instance's ``runs`` liveness,
          not just the lease heartbeat, so a quick clean restart is not
          mistaken for a live conflict) means the zombie cannot reclaim,
          and its next :meth:`heartbeat_spot_asset` reports the loss.
        - **Base-vs-quote exclusivity.** A live foreign run that trades
          the shared asset as its quote cash (or owns this run's quote
          as its base) would silently move this run's balance invariant.
          Such an overlap fails the claim up front instead of surfacing
          later as a spurious conflict quarantine.

        A cross-``run_id`` takeover writes a ``spot_lease_taken_over``
        audit event; a same-``run_id`` restart adopts its predecessor's
        lease silently. The exclusion is local to this SQLite file by
        design; a second instance on another workdir/machine is detected
        by the balance invariant, not prevented here.

        :return: ``True`` when this run holds the lease on return.
        """
        now = _now_ms()
        live_after = now - stale_threshold_ms
        # IMMEDIATE: the base-vs-quote overlap check-then-insert must be
        # atomic even across separate connections to the same store file;
        # a DEFERRED span would let two claimants both pass the pre-write
        # overlap read (verified) before either writes its row.
        with self._store.immediate_transaction():
            # Base-vs-quote overlap: any LIVE foreign lease that uses our
            # base as its quote, or owns our quote as its base, shares an
            # asset with us and must block the claim.
            overlap = self._store._conn.execute(
                "SELECT run_id FROM spot_asset_owner "
                "WHERE plugin_name = ? AND account_id = ? "
                "  AND run_instance_id != ? AND heartbeat_ts_ms > ? "
                "  AND (quote_asset = ? OR base_asset = ?)",
                (self._store._plugin_name, account_id,
                 self.run_instance_id, live_after,
                 base_asset, quote_asset),
            ).fetchone()
            if overlap is not None:
                return False
            row = self._store._conn.execute(
                "SELECT run_id, run_instance_id, heartbeat_ts_ms "
                "FROM spot_asset_owner "
                "WHERE plugin_name = ? AND account_id = ? AND base_asset = ?",
                (self._store._plugin_name, account_id, base_asset),
            ).fetchone()
            if row is None:
                cur = self._store._conn.execute(
                    "INSERT INTO spot_asset_owner ("
                    "  plugin_name, account_id, base_asset, quote_asset,"
                    "  run_id, run_instance_id, claimed_ts_ms, heartbeat_ts_ms"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(plugin_name, account_id, base_asset) "
                    "DO NOTHING",
                    (self._store._plugin_name, account_id, base_asset,
                     quote_asset, self.run_id, self.run_instance_id, now, now),
                )
                return cur.rowcount == 1
            prior_instance = int(row['run_instance_id'])
            if prior_instance == self.run_instance_id:
                self._store._conn.execute(
                    "UPDATE spot_asset_owner SET heartbeat_ts_ms = ? "
                    "WHERE plugin_name = ? AND account_id = ? "
                    "  AND base_asset = ? AND run_instance_id = ?",
                    (now, self._store._plugin_name, account_id,
                     base_asset, self.run_instance_id),
                )
                return True
            # A different physical instance holds it. Take over only if
            # that instance is no longer live: its ``runs`` row ended
            # cleanly (normal restart handoff), was cleaned up, or its
            # lease heartbeat went stale (crash). A live prior instance —
            # a genuine concurrent run, or a resumed zombie sharing our
            # run_id — keeps the lease.
            prior_run = self._store._conn.execute(
                "SELECT ended_ts_ms FROM runs WHERE run_instance_id = ?",
                (prior_instance,),
            ).fetchone()
            prior_ended = prior_run is None or prior_run['ended_ts_ms'] is not None
            lease_stale = now - int(row['heartbeat_ts_ms']) > stale_threshold_ms
            if not (prior_ended or lease_stale):
                return False
            # Guarded takeover: the WHERE re-checks the observed instance
            # and heartbeat so a concurrent refresh by the (actually
            # live) holder makes this a zero-row no-op instead of a steal.
            cur = self._store._conn.execute(
                "UPDATE spot_asset_owner "
                "SET run_id = ?, run_instance_id = ?, quote_asset = ?,"
                "    claimed_ts_ms = ?, heartbeat_ts_ms = ? "
                "WHERE plugin_name = ? AND account_id = ? AND base_asset = ? "
                "  AND run_instance_id = ? AND heartbeat_ts_ms = ?",
                (self.run_id, self.run_instance_id, quote_asset, now, now,
                 self._store._plugin_name, account_id, base_asset,
                 prior_instance, row['heartbeat_ts_ms']),
            )
            if cur.rowcount != 1:
                return False
            # A same-run_id restart adopts its predecessor's lease
            # silently; only a cross-run_id takeover is an audit event.
            if row['run_id'] != self.run_id:
                self._store._conn.execute(
                    "INSERT INTO events ("
                    "  run_instance_id, ts_ms, plugin_name, kind, payload"
                    ") VALUES (?, ?, ?, ?, ?)",
                    (
                        self.run_instance_id, now, self._store._plugin_name,
                        'spot_lease_taken_over',
                        json.dumps({
                            'account_id': account_id,
                            'base_asset': base_asset,
                            'prior_run_id': row['run_id'],
                            'prior_run_instance_id': prior_instance,
                            'prior_heartbeat_ts_ms': int(row['heartbeat_ts_ms']),
                        }),
                    ),
                )
                _log.warning(
                    "broker storage: spot asset lease taken over "
                    "(account=%r base=%r prior_run_id=%r prior_instance=%d "
                    "heartbeat=%d ended=%s)",
                    account_id, base_asset, row['run_id'],
                    prior_instance, int(row['heartbeat_ts_ms']), prior_ended,
                )
            return True

    # noinspection SqlResolve
    def heartbeat_spot_asset(self, account_id: str, base_asset: str) -> bool:
        """Refresh this run's lease heartbeat.

        Guarded by the physical ``run_instance_id``: a resumed zombie
        whose lease a replacement instance already took over updates zero
        rows and gets ``False`` back, so the caller can quarantine
        instead of trading on a lease it no longer holds.

        :return: ``True`` when this instance still holds the lease.
        """
        now = _now_ms()
        with self._store.transaction():
            cur = self._store._conn.execute(
                "UPDATE spot_asset_owner SET heartbeat_ts_ms = ? "
                "WHERE plugin_name = ? AND account_id = ? "
                "  AND base_asset = ? AND run_instance_id = ?",
                (now, self._store._plugin_name, account_id,
                 base_asset, self.run_instance_id),
            )
            return cur.rowcount == 1

    # noinspection SqlResolve
    def release_spot_asset(self, account_id: str, base_asset: str) -> None:
        """Release this run's lease on a clean shutdown.

        Only this physical instance's own row is deleted; a lease another
        instance took over in the meantime is left alone.
        """
        with self._store.transaction():
            self._store._conn.execute(
                "DELETE FROM spot_asset_owner "
                "WHERE plugin_name = ? AND account_id = ? "
                "  AND base_asset = ? AND run_instance_id = ?",
                (self._store._plugin_name, account_id,
                 base_asset, self.run_instance_id),
            )

    # --- Quarantine latches -----------------------------------------------

    # noinspection SqlResolve
    def record_quarantine(
            self, quarantine_id: str, *,
            kind: str,
            reason: str,
            intent_key: str | None,
            context: dict | None,
            entered_ts_ms: int,
    ) -> None:
        """Persist a quarantine latch of this logical run, or escalate its kind.

        Idempotent on ``quarantine_id``: a repeated call (the engine re-asserts
        an unpersisted latch on its next poll) refreshes the latch, which is how
        an escalation from an entry block to an external-intervention latch is
        recorded on the same id, together with the escalation's reason. The
        update is monotonic: an ``external_intervention`` row is never
        rewritten, so a late ``entry_block`` write of the same id (one that
        raced the escalation on another thread) cannot downgrade it. The
        escalation drops a resume requested for the entry block: the operator
        lifted an entry block and never saw the intervention, so it must be
        resumed on its own.
        """
        context_json = json.dumps(context, default=str) if context else None
        external = str(QuarantineKind.EXTERNAL_INTERVENTION)
        with self._store.transaction() as conn:
            conn.execute(
                "INSERT INTO quarantines ("
                "  quarantine_id, run_id, kind, reason, intent_key, context,"
                "  entered_ts_ms"
                ") VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (quarantine_id) DO UPDATE SET"
                "  kind = excluded.kind, reason = excluded.reason,"
                "  intent_key = excluded.intent_key, context = excluded.context,"
                "  resume_requested_ts_ms = CASE WHEN excluded.kind = ? THEN NULL"
                "    ELSE quarantines.resume_requested_ts_ms END "
                "WHERE quarantines.kind != ?",
                (quarantine_id, self.run_id, kind, reason, intent_key,
                 context_json, entered_ts_ms, external, external),
            )

    # noinspection SqlResolve
    def get_quarantine(self, quarantine_id: str) -> QuarantineRow | None:
        """Return one latch of this logical run, ended or not."""
        with self._store.read_lock() as conn:
            row = conn.execute(
                "SELECT * FROM quarantines WHERE run_id = ? AND quarantine_id = ?",
                (self.run_id, quarantine_id),
            ).fetchone()
        return None if row is None else _row_to_quarantine(row)

    # noinspection SqlResolve
    def iter_open_quarantines(self) -> list[QuarantineRow]:
        """Every latch of this logical run not yet ended, oldest first."""
        with self._store.read_lock() as conn:
            rows = conn.execute(
                "SELECT * FROM quarantines WHERE run_id = ? AND ended_ts_ms IS NULL "
                "ORDER BY entered_ts_ms",
                (self.run_id,),
            ).fetchall()
        return [_row_to_quarantine(row) for row in rows]

    def intervention_latch_stored(self) -> bool:
        """Whether an external-intervention latch that still blocks after a restart is stored.

        The one query for "the venue-write block survives a restart": an open
        ``external_intervention`` latch of this logical run whose resume no
        operator requested yet. The sync engine latches in memory first and
        retries a failed store write on its own
        (:meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.record_quarantine`),
        so a quarantine request returning proves nothing about a restart;
        state whose retirement only that latch guards may be retired once
        this returns ``True``. A latch whose resume was requested does not
        count: the next start resumes it, so it blocks nothing across a
        restart. An ``entry_block`` latch never survives a restart either.
        A failed read answers ``False``.
        """
        try:
            latches = self.iter_open_quarantines()
        except sqlite3.Error as exc:
            _log.error("the quarantine latches could not be read (%s)", exc)
            return False
        external = str(QuarantineKind.EXTERNAL_INTERVENTION)
        return any(latch.kind == external and latch.resume_requested_ts_ms is None
                   for latch in latches)

    def fill_evidence_holds(self) -> dict[str, tuple[str, ...]]:
        """The entries the sync engine holds for their execution evidence, with their orders.

        The one documented read of the engine's fill-evidence holds for a
        plugin: an entry whose order is terminal at the venue while its
        terminal event did not report the executed quantity is held until
        the venue's quantity arrives, and the hold survives a restart. A hold
        is released only after the event that settles it was applied, or once
        the book took in a fill of its order, so a hold listed here names an
        order whose terminal event the engine has not applied yet. Scoped to the logical run, like
        :meth:`keyed_events_for_run_id`.

        :return: Intent key -> the venue order ids the hold names.
        """
        holds: dict[str, tuple[str, ...]] = {}
        for key, payload in self.keyed_events_for_run_id(
                ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND).items():
            raw_ids = payload.get('order_ids')
            holds[key] = (tuple(str(order_id) for order_id in raw_ids if order_id)
                          if isinstance(raw_ids, list) else ())
        return holds

    def held_execution_order_ids(self) -> frozenset[str]:
        """The venue order ids whose execution the sync engine still owes to its book.

        The one documented read for a plugin that must count such an order's
        execution as the run's own (in its venue position read, its owned
        legs, its startup adoption), though no journal row of the plugin
        shows it: the orders of every entry held for its execution evidence
        (:meth:`fill_evidence_holds`), and the orders a venue close the engine
        sent over an expired hold took the execution of
        (:data:`HELD_EXECUTION_CLOSE_EVENT_KIND`), until that close is
        retired. Scoped to the logical run; read it fresh on every pass, never
        cache it across passes.

        :return: The venue order ids.
        """
        order_ids = {order_id for ids in self.fill_evidence_holds().values() for order_id in ids}
        for payload in self.keyed_events_for_run_id(HELD_EXECUTION_CLOSE_EVENT_KIND).values():
            raw_ids = payload.get('order_ids')
            if isinstance(raw_ids, list):
                order_ids.update(str(order_id) for order_id in raw_ids if order_id)
        return frozenset(order_ids)

    # noinspection SqlResolve
    def end_quarantine(self, quarantine_id: str, end_reason: str) -> None:
        """Mark a latch of this logical run ended (no-op when already ended)."""
        with self._store.transaction() as conn:
            conn.execute(
                "UPDATE quarantines SET ended_ts_ms = ?, end_reason = ? "
                "WHERE run_id = ? AND quarantine_id = ? AND ended_ts_ms IS NULL",
                (_now_ms(), end_reason, self.run_id, quarantine_id),
            )

    # --- Lifecycle --------------------------------------------------------

    def heartbeat(self) -> None:
        """Heartbeat for the current run. Rate-limited to ``HEARTBEAT_INTERVAL_MS``.

        The caller can call this every sync cycle — the internal gate
        ensures at most one UPDATE per minute. Does NOT run stale-run
        cleanup (that is exclusively ``open_run()``'s responsibility —
        clear separation of concerns); it does trigger the daily
        retention purge (see :meth:`BrokerStore.maybe_cleanup_old_data`).
        """
        now = _now_ms()
        if now - self._last_heartbeat_write_ms < HEARTBEAT_INTERVAL_MS:
            return
        with self._store.transaction():
            self._store._conn.execute(
                "UPDATE runs SET last_heartbeat_ts_ms = ? "
                "WHERE run_instance_id = ?",
                (now, self.run_instance_id),
            )
        self._last_heartbeat_write_ms = now
        # Daily retention purge rides on the heartbeat cadence — a
        # months-running bot never revisits ``open_run()``, so this is
        # what keeps the events/orders tables bounded while live.
        self._store.maybe_cleanup_old_data()

    def close(self) -> None:
        """Happy-path run teardown: populate ``ended_ts_ms``, release the owner lock.

        Repeated calls are no-ops (after the first UPDATE
        ``ended_ts_ms`` is non-NULL and the WHERE clause excludes the
        row). SIGKILL is handled by the next ``open_run``; this method is
        only the controlled-shutdown path. The owner lock is released only
        after the row is closed: a failed close keeps it until the store
        closes or the process ends.
        """
        now = _now_ms()
        with self._store.transaction():
            self._store._conn.execute(
                "UPDATE runs SET ended_ts_ms = ?, last_heartbeat_ts_ms = ? "
                "WHERE run_instance_id = ? AND ended_ts_ms IS NULL",
                (now, now, self.run_instance_id),
            )
        if self._owner_lock is not None:
            self._store._release_owner_lock(self._owner_lock)

    def __enter__(self) -> 'RunContext':
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# === Private helpers =======================================================

_SPOT_EPOCH_STATES = ('active', 'quarantined', 'taken', 'closed')


def _validate_spot_epoch_state(state: str) -> None:
    if state not in _SPOT_EPOCH_STATES:
        raise ValueError(
            f"spot epoch state must be one of {_SPOT_EPOCH_STATES}, "
            f"got {state!r}"
        )


def _row_to_spot_execution(row: sqlite3.Row) -> SpotExecutionRow:
    return SpotExecutionRow(
        fill_id=row['fill_id'],
        exchange_order_id=row['exchange_order_id'],
        client_order_id=row['client_order_id'],
        side=row['side'],
        base_delta=row['base_delta'],
        quote_delta=row['quote_delta'],
        price=row['price'],
        fee_amount=row['fee_amount'],
        fee_currency=row['fee_currency'],
        ts_ms=int(row['ts_ms']),
        delivered=bool(row['delivered']),
        venue_seq=(
            None if row['venue_seq'] is None else int(row['venue_seq'])
        ),
        retired=bool(row['retired']),
    )


def _row_to_spot_epoch(row: sqlite3.Row) -> SpotEpochRow:
    raw_conflict = row['pending_conflict']
    conflict: dict | None = None
    if raw_conflict:
        try:
            parsed = json.loads(raw_conflict)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            conflict = parsed
    return SpotEpochRow(
        plugin_name=row['plugin_name'],
        account_id=row['account_id'],
        base_asset=row['base_asset'],
        product_id=row['product_id'],
        epoch_seq=int(row['epoch_seq']),
        foreign_baseline=row['foreign_baseline'],
        cursor_scope=row['cursor_scope'],
        exec_cursor=row['exec_cursor'],
        state=row['state'],
        created_ts_ms=int(row['created_ts_ms']),
        pending_conflict_ts_ms=(
            None if row['pending_conflict_ts_ms'] is None
            else int(row['pending_conflict_ts_ms'])
        ),
        pending_conflict=conflict,
        reread_cursor=row['reread_cursor'],
        reread_until_ms=(
            None if row['reread_until_ms'] is None else int(row['reread_until_ms'])
        ),
    )


def _row_to_quarantine(row: sqlite3.Row) -> QuarantineRow:
    raw_context = row['context']
    context: dict | None = None
    if raw_context:
        try:
            parsed = json.loads(raw_context)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            context = parsed
    return QuarantineRow(
        quarantine_id=row['quarantine_id'],
        run_id=row['run_id'],
        kind=row['kind'],
        reason=row['reason'],
        intent_key=row['intent_key'],
        context=context,
        entered_ts_ms=int(row['entered_ts_ms']),
        resume_requested_ts_ms=(
            None if row['resume_requested_ts_ms'] is None
            else int(row['resume_requested_ts_ms'])
        ),
        ended_ts_ms=None if row['ended_ts_ms'] is None else int(row['ended_ts_ms']),
        end_reason=row['end_reason'],
    )


def _row_to_order(row: sqlite3.Row) -> OrderRow:
    """Convert ``sqlite3.Row`` → :class:`OrderRow`, parsing extras JSON."""
    extras_raw = row['extras']
    extras: dict = json.loads(extras_raw) if extras_raw else {}
    return OrderRow(
        client_order_id=row['client_order_id'],
        plugin_name=row['plugin_name'],
        intent_key=row['intent_key'],
        exchange_order_id=row['exchange_order_id'],
        symbol=row['symbol'],
        side=row['side'],
        qty=float(row['qty']),
        filled_qty=float(row['filled_qty'] or 0.0),
        state=row['state'],
        from_entry=row['from_entry'],
        pine_entry_id=row['pine_entry_id'],
        sl_level=None if row['sl_level'] is None else float(row['sl_level']),
        tp_level=None if row['tp_level'] is None else float(row['tp_level']),
        trailing_stop=bool(row['trailing_stop']),
        trailing_distance=(
            None if row['trailing_distance'] is None
            else float(row['trailing_distance'])
        ),
        created_ts_ms=int(row['created_ts_ms']),
        updated_ts_ms=int(row['updated_ts_ms']),
        closed_ts_ms=(
            None if row['closed_ts_ms'] is None else int(row['closed_ts_ms'])
        ),
        extras=extras,
    )
