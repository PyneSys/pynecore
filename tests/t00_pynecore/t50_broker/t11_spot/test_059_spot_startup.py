"""
Spot inventory: startup and in-process recovery

The first epoch's baseline, catch-up recovery of missed fills (outbox
exactly-once, paged catch-up crash resume), a drift found at startup judged
like at runtime, recovery of quarantined epochs, and the in-process recovery
of the manager's own trouble.
"""
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from pynecore.core.broker.exceptions import SpotInventoryConflictError
from pynecore.core.broker.models import QuarantineKind
from pynecore.core.broker.spot_inventory import SpotExecutionBatch
from pynecore.core.broker.storage import BrokerStore, FillReceipt

from ._spot_harness import (
    ACCOUNT,
    _bot_holding_one,
    FakeSpotPort,
    _fill,
    _inconclusive_restart,
    _Latch,
    _manager,
    _open_run,
    PLUGIN,
    _read_events,
    _run,
    T0_MS,
)


# === Startup: first epoch, catch-up recovery, adoption watermark ============


def __test_startup_first_epoch_freezes_baseline_not_raw_total__(tmp_path: Path):
    """First epoch: baseline = current_total − reconstructed bot inventory.

    A crash after fills landed in the ledger but BEFORE the first epoch
    write must not launder those fills into the foreign baseline.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('12'))  # 10 foreign + 2 bot
    # Pre-existing bot fills in the ledger, no epoch yet (crash window).
    ctx.record_spot_execution(
        ACCOUNT, port.product_id, fill_id="pre1", side='buy',
        base_delta='2', quote_delta='-200', price='100',
        fee_amount='0', fee_currency='USD', ts_ms=T0_MS,
    )
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((r, c)))
    result = _run(mgr.startup())
    assert not result.quarantined
    assert result.epoch is not None
    assert Decimal(result.epoch.foreign_baseline) == Decimal('10')
    assert result.epoch.state == 'active'
    assert result.epoch.epoch_seq == 1
    # Adoption watermark: every row delivered.
    rows = ctx.iter_spot_executions(ACCOUNT, port.product_id)
    assert [r.delivered for r in rows] == [True]
    assert not calls
    store.close()


def __test_startup_catchup_recovers_missed_fill__(tmp_path: Path):
    """Crash after venue fill, before local persist: catch-up recovers it."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    result = _run(mgr.startup())
    assert not result.quarantined
    epoch1 = result.epoch
    assert epoch1 is not None and epoch1.exec_cursor == "anchor-0"
    ctx.close()

    # The bot bought 1 BTC; the venue filled it but the process died
    # before record_live_fill. History serves it from the cursor.
    ctx2 = _open_run(store)
    port2 = FakeSpotPort(balance=Decimal('11'))
    port2.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("missed-1", base='1', price='100'),),
        next_cursor="anchor-1",
    )
    mgr2 = _manager(ctx2, port2)
    result2 = _run(mgr2.startup())
    assert not result2.quarantined
    assert result2.recovered_fills == 1
    assert result2.fold.net_base == Decimal('1')
    assert result2.epoch is not None
    assert result2.epoch.exec_cursor == "anchor-1"
    # The recovered fill entered via the adoption path: delivered.
    rows = ctx2.iter_spot_executions(ACCOUNT, port2.product_id)
    assert [(r.fill_id, r.delivered) for r in rows] == [("missed-1", True)]
    store.close()


def __test_outbox_exactly_once_live_then_restart_adoption__(tmp_path: Path):
    """A live fill is emitted once; after restart it folds, never re-emits.

    Also covers the duplicate-fill-across-restart dedup: the venue
    re-serving the same fill id in catch-up must not double-book.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined

    # Live fill: record returns True exactly once (emit gate).
    fill = _fill("live-1", base='1', price='100')
    port.balance = Decimal('1')
    assert mgr.record_live_fill(fill) is True
    assert mgr.record_live_fill(fill) is False  # PUSH replay dedup
    assert mgr.fold.net_base == Decimal('1')
    ctx.close()

    # Restart: history re-serves the SAME fill (overlapping window).
    ctx2 = _open_run(store)
    port2 = FakeSpotPort(balance=Decimal('1'))
    port2.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("live-1", base='1', price='100'),),
        next_cursor="anchor-1",
    )
    mgr2 = _manager(ctx2, port2)
    result = _run(mgr2.startup())
    assert not result.quarantined
    assert result.recovered_fills == 0  # dedup — not booked twice
    assert result.fold.net_base == Decimal('1')
    # And a live replay after restart still refuses to re-emit.
    assert mgr2.record_live_fill(_fill("live-1", base='1', price='100')) is False
    store.close()


def __test_startup_returns_the_fills_the_engine_never_took_until_it_did__(tmp_path: Path):
    """A fill of the downtime and one its process died with come back, oldest first.

    The markers of the inventory do not matter: a retired row's profit is still
    missing from the books. A receipt that only accounted a fee is no booking,
    and a fill older than the store's receipts is none it could tell about.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    assert _run(mgr.startup()).untaken == ()
    now = int(time.time() * 1000) + 1_000
    port.balance = Decimal('13')
    for fill in (_fill("ancient", ts_ms=T0_MS), _fill("taken", ts_ms=now),
                 _fill("lost", ts_ms=now + 1)):
        assert mgr.record_live_fill(fill)
    ctx.record_fill_receipts([FillReceipt("taken", booked=True, fee=0.0),
                              FillReceipt("lost", booked=False, fee=0.1)])
    ctx.close()

    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("down", side='sell', base='-3', ts_ms=now + 2),),
        next_cursor="anchor-1",
    )
    result = _run(_manager(ctx, port).startup())
    assert result.fold.net_base == 0
    assert [row.fill_id for row in result.untaken] == ["lost", "down"]
    ctx.retire_spot_executions(ACCOUNT, port.product_id)
    ctx.record_fill_receipts([FillReceipt("lost", booked=True, fee=0.1)])
    ctx.close()

    ctx = _open_run(store)
    result = _run(_manager(ctx, FakeSpotPort(balance=Decimal('10'))).startup())
    assert [row.fill_id for row in result.untaken] == ["down"]
    store.close()


def __test_a_receipt_past_the_retention_is_not_missed__(tmp_path: Path):
    """The purge drops old receipts, never a live ledger row: its fill is not owed again."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    day = 86_400_000
    now = int(time.time() * 1000)
    store._conn.execute("UPDATE _migrations SET applied_ts_ms = 0")  # type: ignore[attr-defined]
    port = FakeSpotPort(balance=Decimal('2'))
    for fill_id, age in (("old", store.retention_days + 1), ("young", store.retention_days - 1)):
        ctx.record_spot_execution(
            ACCOUNT, port.product_id, fill_id=fill_id, side='buy', base_delta='1',
            quote_delta='-100', price='100', fee_amount='0', fee_currency='USD',
            ts_ms=now - age * day,
        )
    assert [row.fill_id for row in _run(_manager(ctx, port).startup()).untaken] == ["young"]
    store.close()


def __test_a_start_another_run_blocked_owes_no_fill__(tmp_path: Path):
    """The engine of a start stopped at the asset lease adopts a flat position, not the ledger."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('1'))
    ctx.record_spot_execution(
        ACCOUNT, port.product_id, fill_id="own", side='buy', base_delta='1', quote_delta='-100',
        price='100', fee_amount='0', fee_currency='USD', ts_ms=int(time.time() * 1000) + 1_000,
    )
    other = _open_run(store, label="other")
    assert other.claim_spot_asset(ACCOUNT, port.base_asset, port.quote_asset)
    result = _run(_manager(ctx, port, hook=lambda *_a, **_kw: True).startup())
    assert result.reason == 'spot_lease_conflict'
    assert result.untaken == ()
    store.close()


def __test_startup_paged_catchup_crash_resumes_from_cursor__(tmp_path: Path):
    """A crash mid-pagination resumes the catch-up from the last committed cursor.

    Crash mid-pagination: committed pages + cursor survive; the retry resumes at the last
    committed cursor and dedups the overlap.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    ctx.close()

    ctx2 = _open_run(store)
    port2 = FakeSpotPort(balance=Decimal('3'))
    port2.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("p1", base='1'), _fill("p2", base='1', ts_ms=T0_MS + 1)),
        next_cursor="c1", has_more=True,
    )
    port2.batches["c1"] = ConnectionError("venue died mid-pagination")
    mgr2 = _manager(ctx2, port2)
    with pytest.raises(ConnectionError):
        _run(mgr2.startup())
    # Page 1 committed atomically with its cursor advance.
    rows = ctx2.iter_spot_executions(ACCOUNT, port2.product_id)
    assert sorted(r.fill_id for r in rows) == ["p1", "p2"]
    epoch = ctx2.get_latest_spot_epoch(port2.product_id)
    assert epoch is not None and epoch.exec_cursor == "c1"
    ctx2.close()

    # Retry: resumes from c1 (with overlap), not from the beginning.
    ctx3 = _open_run(store)
    port3 = FakeSpotPort(balance=Decimal('3'))
    port3.batches["c1"] = SpotExecutionBatch(
        executions=(_fill("p2", base='1', ts_ms=T0_MS + 1),
                    _fill("p3", base='1', ts_ms=T0_MS + 2)),
        next_cursor="c2",
    )
    mgr3 = _manager(ctx3, port3)
    result = _run(mgr3.startup())
    assert not result.quarantined
    assert port3.fetch_calls == ["c1", "c2"], "resumed at c1, read again after the balance"
    assert result.fold.net_base == Decimal('3')
    assert result.recovered_fills == 1  # p2 dedup'd, p3 new
    store.close()


def __test_startup_inconclusive_catchup_fails_closed__(tmp_path: Path):
    """An inconclusive startup catch-up quarantines through the hook, with no pending halt."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    port.batches[None] = SpotExecutionBatch(conclusive=False)
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((r, c)))
    result = _run(mgr.startup())
    assert result.quarantined
    assert result.reason == 'spot_catchup_inconclusive'
    assert len(calls) == 1
    assert mgr.pending_halt is None
    store.close()


def __test_startup_balance_failure_fails_closed__(tmp_path: Path):
    """A failed balance read at startup quarantines through the hook."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort()
    port.balance_error = ConnectionError("balance endpoint down")
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((r, c)))
    result = _run(mgr.startup())
    assert result.quarantined
    assert result.reason == 'spot_startup_balance_unavailable'
    assert len(calls) == 1
    store.close()


def __test_foreign_base_added_while_down_is_reanchored_by_the_runtime__(tmp_path: Path):
    """Someone deposits base while the bot is down; the bot's own 1 is untouched.

    The startup does not judge the drift: no quarantine, the ledger is
    adopted, and the runtime reconcile re-anchors the foreign holdings after
    the grace (ERROR and audit). A strict startup check latched the entry
    block here, and the next restart then retired the bot's ledger.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    _bot_holding_one(store, foreign='10')

    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('16'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append(r))
    result = _run(mgr.startup())
    assert not result.quarantined
    assert result.fold.net_base == Decimal('1')
    pending = _read_events(ctx, 'spot_startup_drift_pending')
    assert len(pending) == 1 and pending[0]['drift'] == '5'

    _run(mgr.reconcile(T0_MS + 60_000))
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert not mgr.quarantined and calls == []
    events = _read_events(ctx, 'spot_foreign_holdings_reanchored')
    assert len(events) == 1 and Decimal(events[0]['foreign_baseline']) == Decimal('15')
    ctx.close()

    ctx2 = _open_run(store)
    result2 = _run(_manager(ctx2, FakeSpotPort(balance=Decimal('16'))).startup())
    assert not result2.quarantined
    assert result2.fold.net_base == Decimal('1'), "nothing of the bot's was retired"
    assert _read_events(ctx2, 'spot_epoch_recovered') == []
    store.close()


def __test_bot_base_taken_while_down_is_an_external_intervention__(tmp_path: Path):
    """Someone sells 0.6 of the bot's own base while it is down.

    The runtime verdict after the grace is the external intervention with a
    ``taken`` epoch: a plain restart holds it, only the operator resume lifts
    it, and the first start after the resume keeps the 0.4 the account still
    holds. A strict startup check latched the entry block instead, which the
    next plain restart lifted by retiring the bot's remaining inventory.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    _bot_holding_one(store, foreign='0')

    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0.4'))
    kinds: list = []

    def _hook(reason: str, context: dict, **kw: Any) -> None:
        kinds.append(kw.get('kind'))
        ctx.record_quarantine("q-taken", kind=str(kw.get('kind')), reason=reason,
                              intent_key=None, context=context, entered_ts_ms=T0_MS)

    mgr = _manager(ctx, port, hook=_hook)
    result = _run(mgr.startup())
    assert not result.quarantined and kinds == []
    _run(mgr.reconcile(T0_MS + 60_000))
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert kinds == [QuarantineKind.EXTERNAL_INTERVENTION]
    assert mgr.quarantine_reason == 'spot_inventory_taken'
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.state == 'taken'
    ctx.close()

    ctx2 = _open_run(store)
    held = _run(_manager(ctx2, FakeSpotPort(balance=Decimal('0.4'))).startup())
    assert held.quarantined and held.reason == 'spot_external_quarantine_held'
    assert held.fold.net_base == Decimal('1')
    ctx2.close()

    probe = _open_run(store)
    assert store.request_quarantine_resume(probe.run_id, "q-taken") is not None
    probe.close()
    ctx3 = _open_run(store)
    resumed = _run(_manager(ctx3, FakeSpotPort(balance=Decimal('0.4'))).startup())
    assert not resumed.quarantined
    assert resumed.fold.net_base == Decimal('0.4')
    store.close()


def __test_an_own_sell_the_venue_indexes_late_at_startup_is_no_intervention__(tmp_path: Path):
    """The bot's resting sell filled just before the start; the history lags the balance.

    The startup history does not return the fill yet, so the balance shows
    less than the bot's inventory. The startup leaves the drift to the
    runtime and keeps the execution cursor where its catch-up began: the next
    read returns the fill and the drift resolves, with no quarantine and no
    re-anchor.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    _bot_holding_one(store, foreign='0')

    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0.4'))
    port.batches["anchor-0"] = SpotExecutionBatch(next_cursor="anchor-1")
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append(r))
    assert not _run(mgr.startup()).quarantined
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.exec_cursor == "anchor-0"

    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("own-tp", side='sell', base='-0.6', quote='60', price='100',
                          ts_ms=T0_MS + 1),),
        next_cursor="anchor-1",
    )
    delivered = _run(mgr.reconcile(T0_MS + 60_000))
    assert [row.fill_id for row in delivered] == ["own-tp"]
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert not mgr.quarantined and calls == []
    assert mgr.fold.net_base == Decimal('0.4')
    assert _read_events(ctx, 'spot_foreign_holdings_reanchored') == []
    store.close()


def __test_startup_recovers_a_quarantined_epoch_on_the_venue_balance__(tmp_path: Path):
    """A startup after a persisted quarantine re-anchors on the venue's measured balance.

    The restart itself is the recovery.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    ctx.close()
    ctx2, _, result2 = _inconclusive_restart(store, FakeSpotPort(balance=Decimal('15')))
    assert result2.quarantined
    ctx2.close()

    # Third start: whatever the account holds NOW is the new baseline —
    # the corrupt epoch closes and trading resumes.
    ctx3 = _open_run(store)
    port3 = FakeSpotPort(balance=Decimal('12'))
    calls: list = []
    mgr3 = _manager(ctx3, port3, hook=lambda r, c, **kw: calls.append((r, c)))
    result = _run(mgr3.startup())
    assert not result.quarantined
    assert calls == []
    assert result.epoch is not None
    assert result.epoch.epoch_seq == 2 and result.epoch.state == 'active'
    assert Decimal(result.epoch.foreign_baseline) == Decimal('12')
    # noinspection SqlResolve
    old = ctx3._store._conn.execute(  # type: ignore[attr-defined]
        "SELECT state FROM spot_inventory_epoch WHERE epoch_seq = 1",
    ).fetchone()
    assert old['state'] == 'closed'
    assert len(_read_events(ctx3, 'spot_epoch_recovered')) == 1

    # The clean ledger trades on: a fresh fill folds from zero and the
    # invariant holds against the recovered baseline.
    mgr3.record_live_fill(_fill("post1", base='1', price='100'))
    port3.balance = Decimal('13')
    _run(mgr3.reconcile(T0_MS))
    assert not mgr3.quarantined
    store.close()


def __test_startup_recovery_retires_a_corrupt_ledger__(tmp_path: Path):
    """A startup recovery retires a corrupt ledger and re-anchors on the balance.

    The #123 incident shape: an oversell drove the fold negative and quarantined the epoch;
    the restart retires the corrupt rows (audit kept, fold excluded) and re-anchors on the
    balance.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    mgr.record_live_fill(_fill("b1", base='1', price='100'))
    mgr.record_live_fill(
        _fill("s1", side='sell', base='-2', quote='200', price='100',
              ts_ms=T0_MS + 1),
    )
    assert mgr.quarantine_reason == 'spot_ledger_negative_inventory'
    ctx.close()

    ctx2 = _open_run(store)
    port2 = FakeSpotPort(balance=Decimal('0.5'))
    mgr2 = _manager(ctx2, port2)
    result = _run(mgr2.startup())
    assert not result.quarantined
    assert result.epoch is not None
    assert Decimal(result.epoch.foreign_baseline) == Decimal('0.5')
    # The corrupt rows survive on disk as the audit trail but left the
    # fold: the fresh epoch starts from zero bot inventory.
    assert result.fold.fill_count == 0 and result.fold.violation is None
    # noinspection SqlResolve
    kept = ctx2._store._conn.execute(  # type: ignore[attr-defined]
        "SELECT COUNT(*) AS n FROM spot_executions WHERE retired = 1",
    ).fetchone()
    assert kept['n'] == 2
    events = _read_events(ctx2, 'spot_epoch_recovered')
    assert events and events[0]['retired_fills'] == 2
    assert events[0]['retired_net_base'] == '-1'
    store.close()


def __test_startup_recovery_stays_quarantined_when_measurement_fails__(tmp_path: Path):
    """A startup recovery keeps the quarantine while the balance measurement fails.

    Recovery is measurement-gated: a failed balance read or an inconclusive catch-up keeps
    the quarantine; the next restart with a working venue recovers.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    ctx.close()
    ctx2, _, result2 = _inconclusive_restart(store, FakeSpotPort(balance=Decimal('15')))
    assert result2.quarantined
    ctx2.close()

    # Balance read down: still quarantined, epoch untouched.
    ctx3 = _open_run(store)
    port3 = FakeSpotPort(balance=Decimal('15'))
    port3.balance_error = RuntimeError("venue down")
    mgr3 = _manager(ctx3, port3)
    result = _run(mgr3.startup())
    assert result.quarantined
    assert result.reason == 'spot_recovery_balance_unavailable'
    ctx3.close()

    # Inconclusive catch-up: still quarantined.
    ctx4 = _open_run(store)
    port4 = FakeSpotPort(balance=Decimal('15'))
    port4.batches[None] = SpotExecutionBatch(conclusive=False)
    port4.batches["anchor-0"] = SpotExecutionBatch(conclusive=False)
    mgr4 = _manager(ctx4, port4)
    result = _run(mgr4.startup())
    assert result.quarantined
    assert result.reason == 'spot_recovery_catchup_inconclusive'
    ctx4.close()

    # Venue back: the same restart path recovers.
    ctx5 = _open_run(store)
    port5 = FakeSpotPort(balance=Decimal('15'))
    mgr5 = _manager(ctx5, port5)
    result = _run(mgr5.startup())
    assert not result.quarantined
    assert result.epoch is not None
    assert Decimal(result.epoch.foreign_baseline) == Decimal('15')
    store.close()


def __test_startup_cursor_scope_change_recovers_on_the_balance_at_once__(tmp_path: Path):
    """A plugin upgrade changed what the stored cursor means: the start recovers right away.

    The stale cursor is never trusted, and a read from no cursor starts at
    the venue's watermark, so the ledger cannot be carried over: the start
    re-anchors a fresh epoch on the measured balance, as the restart after
    the quarantine did, before the engine adopts. The start latched the entry
    block here and waited for that restart.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    _bot_holding_one(store, foreign='3')

    ctx2 = _open_run(store)
    port2 = FakeSpotPort(balance=Decimal('4'))
    port2.cursor_scope = "time"  # plugin upgrade changed cursor meaning
    calls: list = []
    mgr2 = _manager(ctx2, port2, hook=lambda r, c, **kw: calls.append(r))
    result = _run(mgr2.startup())
    assert not result.quarantined and calls == []
    assert port2.fetch_calls[0] is None, "the stale cursor is never read"
    assert result.fold.net_base == Decimal(0)
    assert result.epoch is not None
    assert result.epoch.epoch_seq == 2 and result.epoch.cursor_scope == "time"
    assert Decimal(result.epoch.foreign_baseline) == Decimal('4')
    events = _read_events(ctx2, 'spot_cursor_scope_changed')
    assert len(events) == 1 and events[0]['stored_scope'] == "product"
    assert len(_read_events(ctx2, 'spot_epoch_recovered')) == 1
    store.close()


def __test_a_scope_change_whose_measurement_fails_recovers_in_process__(tmp_path: Path):
    """The re-anchor at the scope change cannot measure: the engine adopts flat, the bot retries."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    _bot_holding_one(store, foreign='3')

    ctx2 = _open_run(store)
    port2 = FakeSpotPort(balance=Decimal('4'))
    port2.cursor_scope = "time"
    port2.balance_error = ConnectionError("balance endpoint down")
    latch = _Latch()
    mgr2 = _manager(ctx2, port2, hook=latch.request, release=latch.release)
    result = _run(mgr2.startup())
    assert result.quarantined and result.reason == 'spot_recovery_balance_unavailable'
    assert mgr2.synthesize_position(100.0) is None, "the engine adopts a flat position"

    port2.balance_error = None
    _run(mgr2.reconcile(T0_MS))
    assert not mgr2.quarantined
    assert mgr2.fold.net_base == Decimal(0)
    epoch = ctx2.get_latest_spot_epoch(port2.product_id)
    assert epoch is not None and epoch.cursor_scope == "time"
    assert Decimal(epoch.foreign_baseline) == Decimal('4')
    assert port2.fetch_calls and all(cursor is None or cursor == "anchor-0"
                                     for cursor in port2.fetch_calls)
    assert [cause for cause, _ in latch.released] == [mgr2.quarantine_cause]
    store.close()


# === In-process recovery of the manager's own trouble ========================


def __test_a_startup_measurement_failure_recovers_in_process__(tmp_path: Path):
    """The balance read fails at the start: the bot measures again by itself and resumes.

    The entry block carries the manager's cause; every reconcile while it
    holds is a recovery attempt, paced after a failed one, and the first
    settled measurement writes the epoch and releases the cause. The block
    held until a restart before.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('7'))
    port.balance_error = ConnectionError("balance endpoint down")
    latch = _Latch()
    mgr = _manager(ctx, port, hook=latch.request, release=latch.release)
    result = _run(mgr.startup())
    assert result.quarantined and result.reason == 'spot_startup_balance_unavailable'
    assert latch.requested == [(latch.requested[0][0], None, mgr.quarantine_cause)]
    assert mgr.quarantine_cause == "spot_inventory:BTC-USD"

    assert _run(mgr.reconcile(T0_MS)) == []
    assert mgr.quarantined, "the venue is still down"
    calls = port.balance_calls
    _run(mgr.reconcile(T0_MS + 1_000))
    assert port.balance_calls == calls, "a failed attempt paces the next one"
    assert latch.released == []

    port.balance_error = None
    assert _run(mgr.reconcile(T0_MS + 5_000)) == []
    assert not mgr.quarantined and mgr.quarantine_reason is None
    assert [cause for cause, _ in latch.released] == [mgr.quarantine_cause]
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.state == 'active'
    assert Decimal(epoch.foreign_baseline) == Decimal('7')
    recovered = _read_events(ctx, 'spot_inventory_quarantine_recovered')
    assert len(recovered) == 1 and recovered[0]['attempts'] == 2
    store.close()


def __test_a_negative_ledger_the_history_repairs_recovers_with_its_fill__(tmp_path: Path):
    """A stream gap lost the bot's buy before its sell: the history returns it.

    The recovery books the missing buy, hands it to the plugin for delivery
    and resumes on the same epoch.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    latch = _Latch()
    mgr = _manager(ctx, port, hook=latch.request, release=latch.release)
    assert not _run(mgr.startup()).quarantined
    mgr.record_live_fill(_fill("b1", base='1', price='100'))
    mgr.record_live_fill(_fill("s1", side='sell', base='-2', quote='200', price='100',
                               ts_ms=T0_MS + 1))
    assert mgr.quarantine_reason == 'spot_ledger_negative_inventory'

    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("b0", base='1', price='100', ts_ms=T0_MS - 1),),
        next_cursor="anchor-1",
    )
    delivered = _run(mgr.reconcile(T0_MS + 10_000))
    assert [row.fill_id for row in delivered] == ["b0"]
    assert not mgr.quarantined
    assert mgr.fold.net_base == Decimal(0) and mgr.fold.violation is None
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.epoch_seq == 1 and epoch.state == 'active'
    assert [cause for cause, _ in latch.released] == [mgr.quarantine_cause]
    assert _read_events(ctx, 'spot_ledger_consolidated') == []
    store.close()


def __test_a_negative_ledger_no_history_repairs_is_consolidated__(tmp_path: Path):
    """No fill in a complete history repairs the ledger: its net inventory is kept.

    The engine tracks the fold's net inventory, so the recovery keeps exactly
    that: the rows retire into one consolidated row at the fold's cost basis
    and the rest of the balance becomes the foreign baseline.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    latch = _Latch()
    mgr = _manager(ctx, port, hook=latch.request, release=latch.release)
    assert not _run(mgr.startup()).quarantined
    mgr.record_live_fill(_fill("s1", side='sell', base='-1', quote='100', price='100'))
    assert mgr.quarantine_reason == 'spot_ledger_negative_inventory'
    mgr.record_live_fill(_fill("b1", base='3', price='100', ts_ms=T0_MS + 1))
    position = mgr.synthesize_position(100.0)
    assert position is not None and position.size == 2.0
    port.balance = Decimal('2.5')

    assert _run(mgr.reconcile(T0_MS + 10_000)) == []
    assert not mgr.quarantined
    assert mgr.fold.net_base == Decimal('2') and mgr.fold.violation is None
    after = mgr.synthesize_position(100.0)
    assert after is not None and after.size == 2.0, "the engine's position is unchanged"
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.epoch_seq == 2
    assert Decimal(epoch.foreign_baseline) == Decimal('0.5')
    events = _read_events(ctx, 'spot_ledger_consolidated')
    assert len(events) == 1 and events[0]['retired_fills'] == 2 and events[0]['kept'] == '2'
    assert [cause for cause, _ in latch.released] == [mgr.quarantine_cause]
    assert _run(mgr.reconcile(T0_MS + 20_000)) == [] and not mgr.quarantined
    store.close()


def __test_a_start_another_run_blocked_resumes_flat_once_the_lease_is_free__(tmp_path: Path):
    """Another live run held the base asset at the start; the bot resumes once it is gone.

    The engine adopted a flat position (the start read no ledger), so the
    recovery anchors a fresh epoch on the whole balance and retires the
    ledger rather than show the engine inventory it never adopted.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx_a = _open_run(store)
    assert ctx_a.claim_spot_asset(ACCOUNT, "BTC", "USD")
    ctx_b = _open_run(store, label="second")
    ctx_b.record_spot_execution(
        ACCOUNT, "BTC-USD", fill_id="b-old", side='buy',
        base_delta='1', quote_delta='-100', price='100',
        fee_amount='0', fee_currency='USD', ts_ms=T0_MS, client_order_id="c-b-old",
    )
    port = FakeSpotPort(balance=Decimal('4'))
    latch = _Latch()
    mgr = _manager(ctx_b, port, hook=latch.request, release=latch.release)
    result = _run(mgr.startup())
    assert result.quarantined and result.reason == 'spot_lease_conflict'
    assert mgr.synthesize_position(100.0) is None, "the engine adopts a flat position"

    _run(mgr.reconcile(T0_MS))
    assert mgr.quarantined and port.balance_calls == 0, "the other run still holds it"
    ctx_a.release_spot_asset(ACCOUNT, "BTC")
    assert _run(mgr.reconcile(T0_MS + 5_000)) == []
    assert not mgr.quarantined
    assert mgr.synthesize_position(100.0) is None
    epoch = ctx_b.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and Decimal(epoch.foreign_baseline) == Decimal('4')
    assert [cause for cause, _ in latch.released] == [mgr.quarantine_cause]
    store.close()


def __test_a_hook_that_raised_is_tried_again_and_its_cause_released__(tmp_path: Path):
    """The engine's sink failed once: the signal reports it, the sink is tried again."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    assert not _run(_manager(ctx, FakeSpotPort(balance=Decimal('5'))).startup()).quarantined
    ctx.close()

    latch = _Latch()
    failures = [RuntimeError("sink broken")]

    def flaky(reason: str, context: dict, **kw: Any) -> bool:
        if failures:
            raise failures.pop()
        return latch.request(reason, context, **kw)

    port = FakeSpotPort(balance=Decimal('5'))
    ctx2, mgr, result = _inconclusive_restart(store, port, hook=flaky)
    mgr._release_quarantine = latch.release  # noqa: SLF001 — the runner's wiring
    assert result.quarantined
    assert isinstance(mgr.consume_pending_halt(), SpotInventoryConflictError)

    _run(mgr.reconcile(T0_MS))
    assert mgr.quarantined
    assert latch.requested == [(latch.requested[0][0], None, mgr.quarantine_cause)]
    assert mgr.pending_halt is None, "the signal is delivered once"

    port.batches["anchor-0"] = SpotExecutionBatch(next_cursor="anchor-0")
    _run(mgr.reconcile(T0_MS + 5_000))
    assert not mgr.quarantined
    assert [cause for cause, _ in latch.released] == [mgr.quarantine_cause]
    store.close()


def __test_a_signal_latched_block_is_not_reported_again_once_recovered__(tmp_path: Path):
    """Without a hook the engine ends the signal's block itself: no report comes any more."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    assert not _run(_manager(ctx, FakeSpotPort(balance=Decimal('5'))).startup()).quarantined
    ctx.close()

    port = FakeSpotPort(balance=Decimal('5'))
    ctx2, mgr, result = _inconclusive_restart(store, port, hook=None)
    assert result.quarantined
    assert isinstance(mgr.consume_pending_halt(), SpotInventoryConflictError)
    _run(mgr.reconcile(T0_MS))
    assert mgr.quarantined and mgr.pending_halt is None
    port.batches["anchor-0"] = SpotExecutionBatch(next_cursor="anchor-0")
    _run(mgr.reconcile(T0_MS + 5_000))
    assert not mgr.quarantined and mgr.pending_halt is None
    store.close()


def __test_a_fill_id_another_run_booked_keeps_the_block_while_it_stands__(tmp_path: Path):
    """Two runs claim one fill: every attempt finds the conflict again, nothing resumes."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx_a = _open_run(store)
    ctx_a.record_spot_execution(
        ACCOUNT, "BTC-USD", fill_id="shared-1", side='buy',
        base_delta='1', quote_delta='-100', price='100',
        fee_amount='0', fee_currency='USD', ts_ms=T0_MS,
    )
    ctx_a.close()
    ctx_a.release_spot_asset(ACCOUNT, "BTC")

    ctx_b = _open_run(store, label="second")
    port = FakeSpotPort(balance=Decimal('1'))
    port.batches[None] = SpotExecutionBatch(
        executions=(_fill("shared-1", base='1', price='100'),), next_cursor="anchor-1")
    latch = _Latch()
    mgr = _manager(ctx_b, port, hook=latch.request, release=latch.release)
    assert _run(mgr.startup()).reason == 'spot_foreign_ledger_row'
    assert "two runs book the same fill 'shared-1'" in latch.requested[0][0]
    (audit,) = _read_events(ctx_b, 'spot_inventory_quarantine')
    assert "configuration conflict" in audit['diagnosis']
    for offset_ms in (0, 5_000, 20_000):
        assert _run(mgr.reconcile(T0_MS + offset_ms)) == []
    assert mgr.quarantined and latch.released == []
    assert len(latch.requested) == 1
    store.close()


# === Startup: inconclusive pages and a balance below the ledger =============


def __test_inconclusive_page_does_not_advance_cursor__(tmp_path: Path):
    """An inconclusive page records its fills but does not advance the cursor.

    F2: an inconclusive page records its fills but must NOT persist a cursor past history
    the venue could not vouch for.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.exec_cursor == "anchor-0"
    ctx.close()

    # A restart whose first page is inconclusive but still carries a fill
    # and a tempting next_cursor.
    ctx2 = _open_run(store)
    port2 = FakeSpotPort(balance=Decimal('1'))
    port2.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("mid-1", base='1', price='100'),),
        next_cursor="anchor-99", conclusive=False,
    )
    mgr2 = _manager(ctx2, port2)
    result = _run(mgr2.startup())
    assert result.quarantined and result.reason == 'spot_catchup_inconclusive'
    # The fill was recorded (dedup makes a re-fetch safe) but the cursor
    # stayed at the last conclusive position — NOT 'anchor-99'.
    rows = ctx2.iter_spot_executions(ACCOUNT, port2.product_id)
    assert [r.fill_id for r in rows] == ["mid-1"]
    epoch2 = ctx2.get_latest_spot_epoch(port2.product_id)
    assert epoch2 is not None and epoch2.exec_cursor == "anchor-0"
    store.close()


def __test_startup_below_the_ledger_freezes_no_foreign_holdings__(tmp_path: Path):
    """F3: a first start whose account holds less base than the ledger's inventory.

    No negative foreign baseline is ever frozen: the first epoch holds no
    foreign base, and the shortfall gets the runtime verdict. A complete
    history that never explains it is someone taking the bot's base, the
    external intervention. The start latched an entry block here that no
    restart could ever lift (every first start found the same shortfall).
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    # Crash window: ledger already holds a 2 BTC bot buy, but the account
    # total has fallen to 0.5 (a foreign withdrawal).
    ctx.record_spot_execution(
        ACCOUNT, "BTC-USD", fill_id="pre1", side='buy',
        base_delta='2', quote_delta='-200', price='100',
        fee_amount='0', fee_currency='USD', ts_ms=T0_MS,
        client_order_id="c-pre1",
    )
    port = FakeSpotPort(balance=Decimal('0.5'))
    latch = _Latch()
    mgr = _manager(ctx, port, hook=latch.request, release=latch.release)
    result = _run(mgr.startup())
    assert not result.quarantined and latch.requested == []
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and Decimal(epoch.foreign_baseline) == Decimal(0)
    pending = _read_events(ctx, 'spot_startup_drift_pending')
    assert len(pending) == 1 and pending[0]['drift'] == '-1.5'

    _run(mgr.reconcile(T0_MS + 60_000))
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert latch.requested == [
        (latch.requested[0][0], QuarantineKind.EXTERNAL_INTERVENTION, None)]
    assert mgr.quarantine_reason == 'spot_inventory_taken'
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.state == 'taken'
    store.close()


def __test_startup_below_the_ledger_resolves_when_the_own_sell_is_indexed__(tmp_path: Path):
    """The shortfall at the first start is the bot's own sell the history returns late."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    ctx.record_spot_execution(
        ACCOUNT, "BTC-USD", fill_id="pre1", side='buy',
        base_delta='2', quote_delta='-200', price='100',
        fee_amount='0', fee_currency='USD', ts_ms=T0_MS,
        client_order_id="c-pre1",
    )
    port = FakeSpotPort(balance=Decimal('0.5'))
    latch = _Latch()
    mgr = _manager(ctx, port, hook=latch.request, release=latch.release)
    assert not _run(mgr.startup()).quarantined
    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("own-sell", side='sell', base='-1.5', quote='150', price='100',
                          ts_ms=T0_MS + 1),),
        next_cursor="anchor-1",
    )
    delivered = _run(mgr.reconcile(T0_MS + 60_000))
    assert [row.fill_id for row in delivered] == ["own-sell"]
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert not mgr.quarantined and latch.requested == []
    assert mgr.fold.net_base == Decimal('0.5')
    store.close()
