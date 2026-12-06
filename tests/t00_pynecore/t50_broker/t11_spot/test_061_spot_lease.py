"""
Spot inventory: the asset-ownership lease

Concurrent claim, stale takeover, zombie fencing, base/quote overlap and
foreign ledger rows.
"""
import threading
from decimal import Decimal
from pathlib import Path

import pytest

from pynecore.core.broker.exceptions import SpotInventoryConflictError
from pynecore.core.broker.models import FENCE_CAUSE_PREFIX
from pynecore.core.broker.spot_inventory import SpotExecutionBatch
from pynecore.core.broker.storage import BrokerStore, RunContext

from ._spot_harness import (
    ACCOUNT,
    FakeSpotPort,
    _fill,
    _Latch,
    _manager,
    _open_run,
    PLUGIN,
    _read_events,
    _run,
    T0_MS,
)


# === Ownership: lease + foreign ledger rows =================================


def __test_lease_second_run_starts_quarantined__(tmp_path: Path):
    """A second run on the same base asset starts quarantined and touches no ledger."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx_a = _open_run(store)
    port_a = FakeSpotPort(balance=Decimal('0'))
    mgr_a = _manager(ctx_a, port_a)
    assert not _run(mgr_a.startup()).quarantined

    # A second logical run (different label -> different run_id) on the
    # same base asset must not trade.
    ctx_b = _open_run(store, label="second")
    port_b = FakeSpotPort(balance=Decimal('0'))
    calls: list = []
    mgr_b = _manager(ctx_b, port_b, hook=lambda r, c, **kw: calls.append((r, c)))
    result = _run(mgr_b.startup())
    assert result.quarantined
    assert result.reason == 'spot_lease_conflict'
    assert len(calls) == 1
    # The loser touched nothing: no ledger reads, no epoch.
    assert ctx_b.get_latest_spot_epoch(port_b.product_id) is None
    store.close()


def __test_lease_concurrent_claim_single_winner__(tmp_path: Path):
    """Two concurrent claims of one asset lease produce exactly one winner."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx_a = _open_run(store)
    ctx_b = _open_run(store, label="second")
    barrier = threading.Barrier(2)
    results: dict[str, bool] = {}

    def claim(name: str, ctx: RunContext) -> None:
        barrier.wait()
        results[name] = ctx.claim_spot_asset(ACCOUNT, "BTC", "USD")

    threads = [
        threading.Thread(target=claim, args=("a", ctx_a)),
        threading.Thread(target=claim, args=("b", ctx_b)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results.values()) == [False, True]
    store.close()


# noinspection SqlResolve,SqlWithoutWhere
def __test_lease_stale_heartbeat_taken_over__(tmp_path: Path):
    """A lease with a stale heartbeat is taken over; the old owner cannot evict the new one.

    A re-claim by the owner only refreshes the lease. The takeover is journaled once, and
    the old owner's later heartbeat and release are no-ops.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx_a = _open_run(store)
    assert ctx_a.claim_spot_asset(ACCOUNT, "BTC", "USD")
    # Re-claim by the owner refreshes, no takeover.
    assert ctx_a.claim_spot_asset(ACCOUNT, "BTC", "USD")

    ctx_b = _open_run(store, label="second")
    assert not ctx_b.claim_spot_asset(ACCOUNT, "BTC", "USD")

    # Age the heartbeat past the stale threshold.
    store._conn.execute(  # type: ignore[attr-defined]
        "UPDATE spot_asset_owner SET heartbeat_ts_ms = heartbeat_ts_ms - ?",
        (10 * 60 * 1000,),
    )
    assert ctx_b.claim_spot_asset(ACCOUNT, "BTC", "USD")
    events = _read_events(ctx_b, 'spot_lease_taken_over')
    assert len(events) == 1 and events[0]['base_asset'] == "BTC"

    # The old owner's heartbeat is now a no-op (guarded by run_id)...
    ctx_a.heartbeat_spot_asset(ACCOUNT, "BTC")
    # ...and its release must not evict the new owner.
    ctx_a.release_spot_asset(ACCOUNT, "BTC")
    assert not ctx_a.claim_spot_asset(ACCOUNT, "BTC", "USD")
    store.close()


def __test_foreign_ledger_row_quarantines_both_paths__(tmp_path: Path):
    """A fill id booked under another logical run breaks exclusivity."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx_a = _open_run(store)
    ctx_a.record_spot_execution(
        ACCOUNT, "BTC-USD", fill_id="shared-1", side='buy',
        base_delta='1', quote_delta='-100', price='100',
        fee_amount='0', fee_currency='USD', ts_ms=T0_MS,
    )
    ctx_a.close()
    # Free the lease so run B fails on the LEDGER row, not the lease.
    ctx_a.release_spot_asset(ACCOUNT, "BTC")

    ctx_b = _open_run(store, label="second")
    port = FakeSpotPort(balance=Decimal('1'))
    port.batches[None] = SpotExecutionBatch(
        executions=(_fill("shared-1", base='1', price='100'),),
        next_cursor="anchor-1",
    )
    calls: list = []
    mgr = _manager(ctx_b, port, hook=lambda r, c, **kw: calls.append((r, c)))
    result = _run(mgr.startup())
    assert result.quarantined
    assert result.reason == 'spot_foreign_ledger_row'
    assert len(calls) == 1
    # The quarantine evidence survived the rolled-back page transaction.
    assert _read_events(ctx_b, 'spot_inventory_quarantine')

    # The LIVE path must raise (the caller must not emit the event).
    mgr._started = True
    with pytest.raises(SpotInventoryConflictError):
        mgr._quarantined = False  # re-arm to exercise the raise path
        mgr.record_live_fill(_fill("shared-1", base='1', price='100'))
    store.close()


# noinspection SqlResolve,SqlWithoutWhere
def __test_reconcile_quarantines_on_lease_loss__(tmp_path: Path):
    """A resumed run whose lease a replacement took over stops trading.

    F4: a resumed run whose lease a replacement took over must stop trading — the fenced
    heartbeat reports the loss.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx_a = _open_run(store)
    port_a = FakeSpotPort(balance=Decimal('10'))
    calls: list = []
    mgr_a = _manager(ctx_a, port_a, hook=lambda r, c, **kw: calls.append((r, c)))
    assert not _run(mgr_a.startup()).quarantined

    # A replacement run takes the (now stale) lease over.
    ctx_b = _open_run(store, label="second")
    ctx_b._store._conn.execute(  # type: ignore[attr-defined]
        "UPDATE spot_asset_owner SET heartbeat_ts_ms = heartbeat_ts_ms - ?",
        (10 * 60 * 1000,),
    )
    assert ctx_b.claim_spot_asset(ACCOUNT, "BTC", "USD")

    # ctx_a's next reconcile heartbeat now updates zero rows -> quarantine.
    _run(mgr_a.reconcile(T0_MS))
    assert mgr_a.quarantined
    assert mgr_a.quarantine_reason == 'spot_lease_lost'
    assert len(calls) == 1
    assert "writes nothing to the venue" in calls[0][0]
    # The fenced zombie never resumes in-process, even once the lease is free.
    ctx_b.release_spot_asset(ACCOUNT, "BTC")
    calls_before = port_a.balance_calls
    for offset_ms in (5_000, 60_000, 600_000):
        _run(mgr_a.reconcile(T0_MS + offset_ms))
    assert mgr_a.quarantined and port_a.balance_calls == calls_before
    store.close()


def _take_lease_over(store: BrokerStore) -> RunContext:
    """A replacement run takes the (aged) lease of the running one over."""
    ctx_b = _open_run(store, label="second")
    # noinspection SqlResolve,SqlWithoutWhere
    ctx_b._store._conn.execute(  # type: ignore[attr-defined]
        "UPDATE spot_asset_owner SET heartbeat_ts_ms = heartbeat_ts_ms - ?",
        (10 * 60 * 1000,),
    )
    assert ctx_b.claim_spot_asset(ACCOUNT, "BTC", "USD")
    return ctx_b


@pytest.mark.parametrize('blocked_before', [False, True])
def __test_a_fenced_zombie_latches_the_write_fence__(tmp_path: Path, blocked_before):
    """The zombie's block forbids every venue write of its process, exits included.

    The cause carries :data:`FENCE_CAUSE_PREFIX`, which the engine turns into
    a write block in this process only; an entry block the manager already
    held does not keep it from fencing.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx_a = _open_run(store)
    port_a = FakeSpotPort(balance=Decimal('10'))
    latch = _Latch()
    mgr_a = _manager(ctx_a, port_a, hook=latch.request, release=latch.release)
    assert not _run(mgr_a.startup()).quarantined
    if blocked_before:
        port_a.balance_error = ConnectionError("down")
        mgr_a.record_live_fill(_fill("s1", side='sell', base='-1', quote='100', price='100'))
        assert mgr_a.quarantine_reason == 'spot_ledger_negative_inventory'
    _take_lease_over(store)

    _run(mgr_a.reconcile(T0_MS))
    assert mgr_a.quarantine_reason == 'spot_lease_lost'
    fence = f"{FENCE_CAUSE_PREFIX}{mgr_a.quarantine_cause}"
    assert latch.requested[-1] == (latch.requested[-1][0], None, fence)
    assert latch.released == []
    store.close()


# noinspection SqlResolve
def __test_lease_same_run_id_zombie_cannot_reclaim__(tmp_path: Path):
    """A resumed zombie sharing the run_id but not the instance cannot reclaim its lease.

    F4: run_id is reused across restarts; a resumed zombie sharing the run_id but not the
    physical instance must not steal its lease back.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx1 = _open_run(store)  # run_id R, instance 1
    assert ctx1.claim_spot_asset(ACCOUNT, "BTC", "USD")
    ctx1.close()  # instance 1's run ends (but the lease is not released)

    # Restart: same identity -> same run_id R, new instance 2. It adopts
    # the ended predecessor's lease silently (no takeover event).
    ctx2 = _open_run(store)
    assert ctx2.claim_spot_asset(ACCOUNT, "BTC", "USD")
    assert _read_events(ctx2, 'spot_lease_taken_over') == []

    # The zombie instance 1 resumes: its heartbeat is a detected no-op...
    assert ctx1.heartbeat_spot_asset(ACCOUNT, "BTC") is False
    # ...and it cannot reclaim while instance 2 is live.
    assert not ctx1.claim_spot_asset(ACCOUNT, "BTC", "USD")
    # instance 2 still holds it.
    assert ctx2.heartbeat_spot_asset(ACCOUNT, "BTC") is True
    store.close()


def __test_lease_base_vs_quote_overlap_rejected__(tmp_path: Path):
    """A run trading an asset as cash blocks a claim owning it as the position asset.

    F5: a live run trading the shared asset as cash blocks a claim that owns it as the
    position asset (and vice versa).
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx_a = _open_run(store)
    assert ctx_a.claim_spot_asset(ACCOUNT, "BTC", "USD")  # owns BTC
    # A second run wanting ETH/BTC uses BTC as quote cash -> overlap.
    ctx_b = _open_run(store, label="second")
    assert not ctx_b.claim_spot_asset(ACCOUNT, "ETH", "BTC")
    store.close()

    # The mirror: a run that owns BTC as its quote blocks a later BTC-base
    # claim.
    store2 = BrokerStore(tmp_path / "b2.sqlite", plugin_name=PLUGIN)
    ctx_c = _open_run(store2)
    assert ctx_c.claim_spot_asset(ACCOUNT, "ETH", "BTC")  # BTC as quote
    ctx_d = _open_run(store2, label="second")
    assert not ctx_d.claim_spot_asset(ACCOUNT, "BTC", "USD")
    store2.close()


def __test_lease_overlap_atomic_across_connections__(tmp_path: Path):
    """The base-vs-quote lease exclusion holds across separate connections.

    F5: the base-vs-quote exclusion must hold even across SEPARATE connections — a DEFERRED
    span would let both claimants pass the pre-write overlap read; BEGIN IMMEDIATE
    serializes them.
    """
    dbfile = tmp_path / "b.sqlite"
    store_a = BrokerStore(dbfile, plugin_name=PLUGIN)
    store_b = BrokerStore(dbfile, plugin_name=PLUGIN)
    ctx_a = _open_run(store_a)
    ctx_b = _open_run(store_b, label="second")
    barrier = threading.Barrier(2)
    results: dict[str, bool] = {}

    def claim(name: str, ctx: RunContext, base: str, quote: str) -> None:
        barrier.wait()
        results[name] = ctx.claim_spot_asset(ACCOUNT, base, quote)

    threads = [
        threading.Thread(target=claim, args=("a", ctx_a, "BTC", "USD")),
        threading.Thread(target=claim, args=("b", ctx_b, "ETH", "BTC")),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # BTC/USD and ETH/BTC share BTC — exactly one may hold a lease.
    assert sorted(results.values()) == [False, True]
    store_a.close()
    store_b.close()
