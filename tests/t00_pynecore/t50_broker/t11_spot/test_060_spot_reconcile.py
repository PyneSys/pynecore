"""
Spot inventory: runtime reconcile

The balance invariant judged against the bot's own inventory: someone
else's activity that leaves it intact re-anchors the foreign holdings
without a quarantine; a shortfall below it is the external intervention, or
stays pending while the history is incomplete. Measurements are settled
against an own fill landing between the history and balance reads; dust is
compacted into the baseline; quarantine delivery falls back to the signal.
"""
import logging
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from pynecore.core.broker.exceptions import SpotInventoryConflictError
from pynecore.core.broker.models import QuarantineKind
from pynecore.core.broker.spot_inventory import (
    _HISTORY_LAG_CEILING_S,
    SpotExecution,
    SpotExecutionBatch,
    SpotInventoryManager,
)
from pynecore.core.broker.storage import BrokerStore, RunContext
from pynecore.core.broker.store_helpers import STATE_CONFIRMED

from ._spot_harness import (
    ACCOUNT,
    _bot_holding_one,
    FakeSpotPort,
    _fill,
    _inconclusive_restart,
    _manager,
    _open_run,
    PLUGIN,
    _read_events,
    _run,
    T0_MS,
)


# === Runtime reconcile: grace state machine =================================


def __test_reconcile_fill_first_race_resolves_via_catchup__(tmp_path: Path):
    """A balance moved by a not-yet-seen fill resolves through the catch-up, no quarantine."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('5'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((r, c)))
    assert not _run(mgr.startup()).quarantined

    # A fill landed at the venue (balance 6) but the stream lagged.
    port.balance = Decimal('6')
    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("lag-1", base='1', price='100'),),
        next_cursor="anchor-1",
    )
    _run(mgr.reconcile(T0_MS))
    assert not mgr.quarantined
    assert not calls
    assert mgr.fold.net_base == Decimal('1')
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None
    assert epoch.state == 'active' and epoch.pending_conflict_ts_ms is None
    assert _read_events(ctx, 'spot_inventory_conflict_resolved')
    store.close()


def __test_reconcile_deposit_then_foreign_sale_reanchors_the_foreign_holdings__(tmp_path: Path, caplog):
    """A deposit +10 then a foreign sale −5 leaves the bot's inventory intact.

    Base is fungible: the balance still holds the bot's own 1 (and more), so
    whatever moved is someone else's separate activity. Past the settlement
    grace it is an ERROR and a durable audit, the foreign holdings are
    re-anchored on the balance, and the bot keeps trading — never a
    quarantine.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((r, c)))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('11')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))
    assert not mgr.quarantined

    # Deposit +10, then foreign sale -5: net drift +5.
    port.balance = Decimal('16')
    _run(mgr.reconcile(T0_MS + 60_000))
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None
    assert epoch.pending_conflict_ts_ms == T0_MS + 60_000, "the settlement grace comes first"
    assert epoch.pending_conflict is not None
    assert epoch.pending_conflict['drift'] == '5'
    assert not _read_events(ctx, 'spot_foreign_holdings_reanchored')

    with caplog.at_level(logging.ERROR):
        _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert not mgr.quarantined
    assert calls == []
    assert any("foreign holdings re-anchored" in r.getMessage()
               for r in caplog.records if r.levelno == logging.ERROR)
    reanchored = _read_events(ctx, 'spot_foreign_holdings_reanchored')
    assert len(reanchored) == 1
    assert (reanchored[0]['drift'], reanchored[0]['old_foreign_baseline'],
            reanchored[0]['foreign_baseline']) == ('5', '10', '15')
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None
    assert (epoch.epoch_seq, epoch.state, epoch.foreign_baseline) == (2, 'active', '15')
    assert epoch.pending_conflict_ts_ms is None
    assert mgr.fold.net_base == Decimal('1'), "the bot's inventory is untouched"

    # The bot keeps trading on the re-anchored book.
    port.balance = Decimal('15')
    mgr.record_live_fill(
        _fill("own-2", side='sell', base='-1', quote='100', price='100', ts_ms=T0_MS + 1))
    _run(mgr.reconcile(T0_MS + 200_000))
    assert not mgr.quarantined
    assert len(_read_events(ctx, 'spot_foreign_holdings_reanchored')) == 1
    store.close()


def __test_reconcile_grace_clears_when_settlement_lands__(tmp_path: Path):
    """A balance drift that settles back within the grace clears the pending conflict."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined

    # Venue balance briefly out of line (settlement wobble).
    port.balance = Decimal('10.5')
    _run(mgr.reconcile(T0_MS))
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.pending_conflict_ts_ms == T0_MS

    # It settles back within the grace: pending cleared, no quarantine.
    port.balance = Decimal('10')
    _run(mgr.reconcile(T0_MS + 10_000))
    assert not mgr.quarantined
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.pending_conflict_ts_ms is None
    store.close()


def __test_reconcile_unexplained_drift_holds_the_cursor__(tmp_path: Path):
    """A conclusive-but-empty catch-up must not advance past a live drift.

    Measured live (Bybit spot lane, cycle 258): the balance showed a
    close fill the execution list did not return 61 s later; the cursor
    advanced to that read's end, so the next read's overlapped start sat
    1.4 s past the fill and it was never recovered — a false quarantine.
    While the drift is unexplained the cursor stays where it was.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('5'))
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: None)
    assert not _run(mgr.startup()).quarantined

    # The balance moved, the history lags: the read drains nothing and
    # offers an advanced cursor.
    port.balance = Decimal('6')
    port.batches["anchor-0"] = SpotExecutionBatch(next_cursor="anchor-1")
    _run(mgr.reconcile(T0_MS))
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None
    assert epoch.pending_conflict_ts_ms == T0_MS
    assert epoch.exec_cursor == "anchor-0", "an unexplained drift holds the cursor"

    # The venue indexes the fill behind the balance: the held cursor
    # re-reads the span and recovers it; only then does the cursor move.
    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("late-1", base='1', price='100'),),
        next_cursor="anchor-1",
    )
    delivered = _run(mgr.reconcile(T0_MS + 10_000))
    assert [row.fill_id for row in delivered] == ["late-1"]
    assert not mgr.quarantined
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None
    assert epoch.pending_conflict_ts_ms is None
    assert epoch.exec_cursor == "anchor-1"
    assert port.fetch_calls[2:] == ["anchor-0", "anchor-0"], "after the startup's two reads"
    store.close()


def __test_reconcile_in_flight_own_order_holds_the_verdict__(tmp_path: Path):
    """A drift the bot's own live order covers is latency, not a conflict.

    Past the settlement grace the verdict holds while the unfilled quantity
    of the bot's live rows on the drift's side covers it; it follows as soon
    as those rows resolve without a fill. The balance still holds the bot's
    inventory here, so the verdict is the re-anchor of the foreign holdings.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((r, c)))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('11')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))
    assert not mgr.quarantined

    # The bot's close is dispatched; its fill reaches the balance only.
    ctx.upsert_order(
        "close-1", symbol="BTCUSD", side="sell", qty=1.0, filled_qty=0.0,
        state=STATE_CONFIRMED, intent_key="L", exchange_order_id="X1",
        extras={},
    )
    port.balance = Decimal('10')
    _run(mgr.reconcile(T0_MS + 60_000))
    assert not mgr.quarantined
    for i in (1, 2, 3):
        _run(mgr.reconcile(T0_MS + 60_000 + 31_000 * i))
        assert not mgr.quarantined, "the in-flight sell covers the drift"
    assert not calls
    held = _read_events(ctx, 'spot_inventory_conflict_held')
    assert len(held) == 1, "the hold logs once per set of covering rows"
    assert held[0]['client_order_ids'] == ["close-1"]
    assert held[0]['drift'] == '-1'
    assert not _read_events(ctx, 'spot_foreign_holdings_reanchored')

    # The row resolves without a fill: nothing covers the drift any more.
    ctx.close_order("close-1")
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000 * 4))
    assert not mgr.quarantined
    assert not calls
    reanchored = _read_events(ctx, 'spot_foreign_holdings_reanchored')
    assert len(reanchored) == 1 and reanchored[0]['foreign_baseline'] == '9'
    store.close()


def __test_reconcile_in_flight_order_never_excuses_a_larger_drift__(tmp_path: Path):
    """A live sell of 1 cannot explain a shortfall of 2: the verdict is not held."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    calls: list = []
    mgr = _manager(ctx, port,
                   hook=lambda r, c, **kw: calls.append((r, kw.get('kind'))))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('2')
    mgr.record_live_fill(_fill("own-1", base='2', price='100'))
    _run(mgr.reconcile(T0_MS))
    assert not mgr.quarantined

    # An external sale of the bot's whole inventory rode along with a live
    # sell of 1: past the grace the conflict latches as before.
    ctx.upsert_order(
        "close-1", symbol="BTCUSD", side="sell", qty=1.0, filled_qty=0.0,
        state=STATE_CONFIRMED, intent_key="L", exchange_order_id="X1",
        extras={},
    )
    port.balance = Decimal('0')
    _run(mgr.reconcile(T0_MS + 60_000))
    assert not mgr.quarantined
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert mgr.quarantined
    assert calls == [(calls[0][0], QuarantineKind.EXTERNAL_INTERVENTION)]
    assert 'spot_inventory_taken' in calls[0][0]
    assert not _read_events(ctx, 'spot_inventory_conflict_held')
    store.close()


def __test_reconcile_sale_of_bot_inventory_is_external_intervention__(tmp_path: Path):
    """An unexplained sale that leaves less base than the bot holds.

    Someone else sold (or withdrew) the bot's own inventory: past the
    settlement grace the conflict latches the external-intervention
    quarantine, not the restart-recoverable entry block.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    calls: list = []
    mgr = _manager(ctx, port,
                   hook=lambda r, c, **kw: calls.append((r, c, kw.get('kind'))))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('1')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))
    assert not mgr.quarantined

    # A foreign sell of 0.6: the account now holds 0.4 of the bot's 1.
    port.balance = Decimal('0.4')
    _run(mgr.reconcile(T0_MS + 60_000))
    assert not mgr.quarantined, "the settlement grace comes first"
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert mgr.quarantined
    assert len(calls) == 1
    reason, context, kind = calls[0]
    assert kind is QuarantineKind.EXTERNAL_INTERVENTION
    assert 'spot_inventory_taken' in reason
    assert context['bot_inventory'] == '1'
    assert context['current_total'] == '0.4'
    quarantines = _read_events(ctx, 'spot_inventory_quarantine')
    assert quarantines[-1]['kind'] == QuarantineKind.EXTERNAL_INTERVENTION.value
    store.close()


def _taken_run(store: BrokerStore) -> str:
    """A run whose 1.0 of inventory someone cut to 0.4; returns the latch's id.

    The hook persists the engine's external-intervention latch the way the
    engine does, so the next start finds it open in the store.
    """
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    latched: list[str] = []

    def _hook(reason: str, context: dict, **kw: Any) -> None:
        assert kw.get('kind') is QuarantineKind.EXTERNAL_INTERVENTION
        ctx.record_quarantine("q-taken", kind=str(kw['kind']), reason=reason,
                              intent_key=None, context=context, entered_ts_ms=T0_MS)
        latched.append("q-taken")

    mgr = _manager(ctx, port, hook=_hook)
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('1')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))
    port.balance = Decimal('0.4')
    _run(mgr.reconcile(T0_MS + 60_000))
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert latched == ["q-taken"]
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.state == 'taken'
    ctx.close()
    return latched[0]


def __test_a_taken_epoch_is_held_as_it_is_while_the_latch_holds__(tmp_path: Path):
    """No restart touches the ledger before the operator resumes the run."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    _taken_run(store)

    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0.4'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append(r))
    result = _run(mgr.startup())

    assert result.quarantined
    assert mgr.quarantine_reason == 'spot_external_quarantine_held'
    assert calls == [], "the engine restores its own latch"
    assert result.fold.net_base == Decimal('1'), "the bot's inventory as it left it"
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and (epoch.epoch_seq, epoch.state) == (1, 'taken')
    assert _read_events(ctx, 'spot_epoch_taken_recovered') == []
    assert _read_events(ctx, 'spot_epoch_recovered') == []
    store.close()


def __test_a_resumed_taken_epoch_keeps_what_the_account_still_holds__(tmp_path: Path):
    """After the resume the bot keeps min(inventory, balance); only the taken part leaves."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    quarantine_id = _taken_run(store)
    probe = _open_run(store)
    assert store.request_quarantine_resume(probe.run_id, quarantine_id) is not None
    probe.close()

    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0.4'))
    mgr = _manager(ctx, port)
    result = _run(mgr.startup())

    assert not result.quarantined
    assert result.fold.net_base == Decimal('0.4')
    assert result.fold.vwap == Decimal('100'), "what is kept keeps its average price"
    assert result.epoch is not None and result.epoch.state == 'active'
    assert Decimal(result.epoch.foreign_baseline) == Decimal('0')
    rows = ctx.iter_spot_executions(ACCOUNT, port.product_id)
    assert [(r.fill_id, r.base_delta) for r in rows] == [
        ("own-1", "1"), ("external-taken:1", "-0.6")]
    assert all(r.delivered for r in rows)
    events = _read_events(ctx, 'spot_epoch_taken_recovered')
    assert len(events) == 1
    assert (events[0]['kept'], events[0]['taken']) == ('0.4', '0.6')
    position = mgr.synthesize_position(mark=100.0)
    assert position is not None and position.size == pytest.approx(0.4)

    _run(mgr.reconcile(T0_MS + 600_000))
    assert not mgr.quarantined, "the invariant holds on the kept inventory"
    store.close()


def __test_base_deposited_during_the_quarantine_is_not_the_bots__(tmp_path: Path):
    """The latch measured 0.4 of the bot's 1.0 left; a later deposit is someone else's."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    quarantine_id = _taken_run(store)
    probe = _open_run(store)
    assert store.request_quarantine_resume(probe.run_id, quarantine_id) is not None
    probe.close()

    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('1.4'))
    result = _run(_manager(ctx, port).startup())

    assert not result.quarantined
    assert result.fold.net_base == Decimal('0.4')
    assert result.epoch is not None and Decimal(result.epoch.foreign_baseline) == Decimal('1')
    events = _read_events(ctx, 'spot_epoch_taken_recovered')
    assert (events[0]['kept'], events[0]['taken']) == ('0.4', '0.6')
    store.close()


def __test_an_own_fill_during_the_quarantine_stays_the_bots__(tmp_path: Path):
    """A resting buy of the bot filled while quarantined; a deposit arrived as well."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    quarantine_id = _taken_run(store)
    probe = _open_run(store)
    assert store.request_quarantine_resume(probe.run_id, quarantine_id) is not None
    probe.close()

    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('1.9'))
    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("own-2", base='0.5', price='110', ts_ms=T0_MS + 200_000),),
        next_cursor="c-after",
    )
    result = _run(_manager(ctx, port).startup())

    assert not result.quarantined
    assert result.fold.net_base == Decimal('0.9'), "0.4 left at the latch + its own 0.5"
    assert result.epoch is not None and Decimal(result.epoch.foreign_baseline) == Decimal('1')
    store.close()


class _RacePort(FakeSpotPort):
    """Serves ``fill`` from the second history read at ``cursor`` on.

    The bot's own order fills right after the first read: the balance shows
    it at once, the history from the next read.
    """

    def __init__(self, *, balance: Decimal, fill: SpotExecution,
                 cursor: str = "anchor-0", reads_before: int = 1) -> None:
        super().__init__(balance=balance)
        self._race_fill = fill
        self._race_cursor = cursor
        self._reads_before = reads_before
        self._race_reads = 0

    async def fetch_executions(self, cursor: str | None) -> SpotExecutionBatch:
        if cursor != self._race_cursor:
            return await super().fetch_executions(cursor)
        self.fetch_calls.append(cursor)
        self._race_reads += 1
        if self._race_reads > self._reads_before:
            return SpotExecutionBatch(executions=(self._race_fill,), next_cursor="c-after")
        return SpotExecutionBatch(next_cursor=cursor)


@pytest.mark.parametrize("own_fill, balance, kept", [
    (_fill("own-2", base='0.5', price='110', ts_ms=T0_MS + 200_000), '0.9', '0.9'),
    (_fill("own-tp", side='sell', base='-0.4', quote='44', price='110',
           ts_ms=T0_MS + 200_000), '0', '0'),
], ids=["own_buy", "own_sell"])
def __test_an_own_fill_between_the_recovery_reads_is_booked_once__(
        tmp_path: Path, own_fill: SpotExecution, balance: str, kept: str):
    """The resumed recovery reads the history again after its balance read.

    Before, an own buy landing between the two reads was frozen into the
    foreign baseline and booked again by the startup catch-up (the strict
    invariant quarantined the resumed run on the difference), and an own sell
    was counted as taken and then booked again into a negative ledger.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    quarantine_id = _taken_run(store)
    probe = _open_run(store)
    assert store.request_quarantine_resume(probe.run_id, quarantine_id) is not None
    probe.close()

    ctx = _open_run(store)
    port = _RacePort(balance=Decimal(balance), fill=own_fill)
    result = _run(_manager(ctx, port).startup())

    assert not result.quarantined, result.reason
    assert result.fold.violation is None
    assert result.fold.net_base == Decimal(kept)
    assert result.epoch is not None and Decimal(result.epoch.foreign_baseline) == Decimal('0')
    events = _read_events(ctx, 'spot_epoch_taken_recovered')
    assert events[0]['taken'] == '0.6', "only what the latch measured left the bot"
    store.close()


def __test_an_own_fill_between_the_startup_reads_is_booked_once__(tmp_path: Path):
    """The plain startup settles its history read against the balance as well."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    assert not _run(_manager(ctx, FakeSpotPort(balance=Decimal('5'))).startup()).quarantined
    ctx.close()

    ctx = _open_run(store)
    port = _RacePort(balance=Decimal('6'), fill=_fill("own-1", base='1', price='100'))
    result = _run(_manager(ctx, port).startup())

    assert not result.quarantined, result.reason
    assert result.fold.net_base == Decimal('1')
    assert result.epoch is not None and result.epoch.exec_cursor == "c-after"
    store.close()


def __test_a_startup_whose_reads_never_settle_blocks_entries__(tmp_path: Path):
    """Own fills still arriving after every balance read: fail closed, retried at restart."""

    class _BusyPort(FakeSpotPort):
        async def fetch_executions(self, cursor: str | None) -> SpotExecutionBatch:
            self.fetch_calls.append(cursor)
            n = len(self.fetch_calls)
            return SpotExecutionBatch(
                executions=(_fill(f"busy-{n}", base='1', price='100', ts_ms=T0_MS + n),),
                next_cursor=f"c{n}",
            )

    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    calls: list = []
    port = _BusyPort(balance=Decimal('100'))
    result = _run(_manager(ctx, port, hook=lambda r, c, **kw: calls.append(kw.get('kind'))
                           ).startup())
    assert result.quarantined
    assert result.reason == 'spot_startup_unsettled'
    assert calls == [None], "the entry block is the hook's default kind"
    assert port.balance_calls == 3
    store.close()


def __test_a_plain_startup_whose_reads_never_settle_defers_the_drift__(tmp_path: Path):
    """The bot's resting sell is eaten in pieces while it starts: no entry block.

    An existing epoch freezes nothing on the startup measurement, so fills
    still arriving after every balance read leave a drift the runtime
    reconcile judges like any other. The entry block latched here, and the
    restart it asked for retired the bot's remaining inventory as foreign.
    """

    class _PiecesPort(FakeSpotPort):
        async def fetch_executions(self, cursor: str | None) -> SpotExecutionBatch:
            self.fetch_calls.append(cursor)
            n = len(self.fetch_calls)
            if n > 4:
                return SpotExecutionBatch(next_cursor=cursor)
            self.balance -= Decimal('0.1')
            return SpotExecutionBatch(
                executions=(_fill(f"own-piece-{n}", side='sell', base='-0.1', quote='10',
                                  price='100', ts_ms=T0_MS + n, coid="own-sell"),),
                next_cursor=f"c{n}",
            )

    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    _bot_holding_one(store, foreign='0')
    ctx = _open_run(store)
    calls: list = []
    port = _PiecesPort(balance=Decimal('1'))
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append(r))
    result = _run(mgr.startup())
    assert not result.quarantined and calls == []
    assert port.balance_calls == 3
    assert result.fold.net_base == Decimal('0.6')
    assert len(_read_events(ctx, 'spot_startup_drift_pending')) == 1
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.exec_cursor == "anchor-0", "the drift holds the cursor"
    _run(mgr.reconcile(T0_MS + 60_000))
    assert not mgr.quarantined
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.pending_conflict_ts_ms is None
    ctx.close()

    ctx = _open_run(store)
    restarted = _run(_manager(ctx, FakeSpotPort(balance=Decimal('0.6'))).startup())
    assert not restarted.quarantined
    assert restarted.fold.net_base == Decimal('0.6'), "nothing of the bot's was retired"
    assert _read_events(ctx, 'spot_epoch_recovered') == []
    store.close()


def __test_a_failed_measurement_keeps_a_resumed_epoch_taken__(tmp_path: Path):
    """The next start must still keep the inventory, not retire it."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    quarantine_id = _taken_run(store)
    probe = _open_run(store)
    assert store.request_quarantine_resume(probe.run_id, quarantine_id) is not None
    probe.close()

    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0.4'))
    port.balance_error = RuntimeError("venue down")
    result = _run(_manager(ctx, port).startup())
    assert result.quarantined
    assert result.reason == 'spot_recovery_balance_unavailable'
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.state == 'taken'
    ctx.close()

    ctx = _open_run(store)
    result = _run(_manager(ctx, FakeSpotPort(balance=Decimal('0.4'))).startup())
    assert not result.quarantined
    assert result.fold.net_base == Decimal('0.4')
    store.close()


def __test_a_taken_epoch_over_a_corrupt_ledger_retires_it__(tmp_path: Path):
    """A negative fold is the ledger's own corruption: it retires as any quarantined epoch."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    mgr.record_live_fill(_fill("b1", base='1', price='100'))
    mgr.record_live_fill(
        _fill("s1", side='sell', base='-2', quote='200', price='100', ts_ms=T0_MS + 1))
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None
    ctx.set_spot_epoch_state(port.product_id, epoch.epoch_seq, 'taken')
    ctx.close()

    ctx2 = _open_run(store)
    result = _run(_manager(ctx2, FakeSpotPort(balance=Decimal('0.5'))).startup())
    assert not result.quarantined
    assert result.fold.fill_count == 0
    assert result.epoch is not None and Decimal(result.epoch.foreign_baseline) == Decimal('0.5')
    assert len(_read_events(ctx2, 'spot_epoch_recovered')) == 1
    assert _read_events(ctx2, 'spot_epoch_taken_recovered') == []
    store.close()


@pytest.mark.parametrize("history", ["own_sell", "nothing"])
def __test_reconcile_inconclusive_shortfall_waits_for_a_complete_history__(
        tmp_path: Path, caplog, history: str):
    """An incomplete execution history cannot rule out an own fill.

    The balance is below the bot's inventory, but the catch-up could not read
    the full history: past the grace it is an ERROR and a durable audit, once,
    no quarantine and nothing booked — the conflict stays pending. The first
    complete read decides it: the bot's own unreported sell resolves it, an
    unexplained shortfall is the external intervention.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    calls: list = []
    mgr = _manager(ctx, port,
                   hook=lambda r, c, **kw: calls.append((r, kw.get('kind'))))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('1')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))

    port.batches["anchor-0"] = SpotExecutionBatch(conclusive=False)
    port.balance = Decimal('0.4')
    _run(mgr.reconcile(T0_MS + 60_000))
    with caplog.at_level(logging.ERROR):
        for i in (1, 2, 3):
            _run(mgr.reconcile(T0_MS + 60_000 + 31_000 * i))
    assert "anchor-0" in port.fetch_calls
    assert not mgr.quarantined
    assert calls == []
    assert mgr.fold.net_base == Decimal('1'), "the venue truth is not booked"
    unverified = _read_events(ctx, 'spot_inventory_shortfall_unverified')
    assert len(unverified) == 1, "reported once per pending conflict"
    assert (unverified[0]['bot_inventory'], unverified[0]['current_total']) == ('1', '0.4')
    assert len([r for r in caplog.records
                if r.levelno == logging.ERROR and "cannot be read completely" in r.getMessage()]) == 1
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.pending_conflict_ts_ms == T0_MS + 60_000

    if history == "own_sell":
        port.batches["anchor-0"] = SpotExecutionBatch(
            executions=(_fill("own-sell", side='sell', base='-0.6', quote='60',
                              price='100', ts_ms=T0_MS + 50_000),),
            next_cursor="anchor-1",
        )
        delivered = _run(mgr.reconcile(T0_MS + 300_000))
        assert [row.fill_id for row in delivered] == ["own-sell"]
        assert not mgr.quarantined
        assert calls == []
        epoch = ctx.get_latest_spot_epoch(port.product_id)
        assert epoch is not None and epoch.pending_conflict_ts_ms is None
    else:
        port.batches["anchor-0"] = SpotExecutionBatch(next_cursor="anchor-0")
        _run(mgr.reconcile(T0_MS + 300_000))
        assert mgr.quarantined
        assert calls == [(calls[0][0], QuarantineKind.EXTERNAL_INTERVENTION)]
        assert 'spot_inventory_taken' in calls[0][0]
    store.close()


def __test_reconcile_sale_of_foreign_holdings_reanchors_without_quarantine__(tmp_path: Path):
    """A sale out of the foreign holdings leaves the bot's inventory intact.

    The balance stays above the bot's own inventory: someone else's separate
    activity. The foreign holdings are re-anchored, the cursor stays where
    the unexplained drift held it (a late own fill is still read back), and
    no quarantine latches.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    calls: list = []
    mgr = _manager(ctx, port,
                   hook=lambda r, c, **kw: calls.append((r, kw.get('kind'))))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('11')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))

    port.batches["anchor-0"] = SpotExecutionBatch(next_cursor="anchor-1")
    port.balance = Decimal('10.4')
    _run(mgr.reconcile(T0_MS + 60_000))
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert not mgr.quarantined
    assert calls == []
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None
    assert (epoch.state, epoch.foreign_baseline) == ('active', '9.4')
    assert epoch.exec_cursor == "anchor-0", "the held cursor survives the re-anchor"
    assert len(_read_events(ctx, 'spot_foreign_holdings_reanchored')) == 1
    _run(mgr.reconcile(T0_MS + 200_000))
    assert not mgr.quarantined
    assert len(_read_events(ctx, 'spot_foreign_holdings_reanchored')) == 1
    store.close()


def __test_reconcile_own_sell_in_flight_never_reports_a_taken_inventory__(tmp_path: Path):
    """The bot's own unbooked sell explains a balance below its inventory."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append(kw.get('kind')))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('1')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))

    ctx.upsert_order(
        "close-1", symbol="BTCUSD", side="sell", qty=1.0, filled_qty=0.0,
        state=STATE_CONFIRMED, intent_key="L", exchange_order_id="X1",
        extras={},
    )
    port.balance = Decimal('0')
    _run(mgr.reconcile(T0_MS + 60_000))
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert not mgr.quarantined
    assert calls == []
    store.close()


def __test_reconcile_a_resting_own_order_holds_the_verdict_only_for_a_bounded_time__(
        tmp_path: Path):
    """The bot's stop-loss sell rests on the venue for the whole life of the position.

    Someone sells 0.6 of the bot's own 1 in the venue UI. The resting stop
    covers that drift, so it holds the verdict like an in-flight close, but
    only for as long as a fill of the bot's own can be missing from the
    execution history; then the shortfall is the external intervention. The
    hold had no bound: the intervention went unreported while the stop rested.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((c, kw.get('kind'))))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('1')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))
    ctx.upsert_order(
        "sl-1", symbol="BTCUSD", side="sell", qty=1.0, filled_qty=0.0,
        state=STATE_CONFIRMED, intent_key="L-X", exchange_order_id="X-SL", extras={},
    )

    port.balance = Decimal('0.4')
    armed = T0_MS + 60_000
    _run(mgr.reconcile(armed))
    hold_ends = armed + int((port.settlement_grace_s + _HISTORY_LAG_CEILING_S) * 1000)
    for now in (armed + 31_000, hold_ends - 1):
        _run(mgr.reconcile(now))
        assert not mgr.quarantined, "an own fill may still reach the history"
    assert [e['client_order_ids'] for e in _read_events(ctx, 'spot_inventory_conflict_held')] \
        == [["sl-1"]]

    _run(mgr.reconcile(hold_ends))
    assert mgr.quarantined and mgr.quarantine_reason == 'spot_inventory_taken'
    assert len(calls) == 1
    context, kind = calls[0]
    assert kind is QuarantineKind.EXTERNAL_INTERVENTION
    assert (context['bot_inventory'], context['current_total']) == ('1', '0.4')
    assert context['in_flight_orders_without_fill'] == ["sl-1"]
    store.close()


def _bot_holding_one_with_a_resting_stop(ctx: RunContext, port: FakeSpotPort,
                                         calls: list) -> SpotInventoryManager:
    """The bot bought 1 on a flat account and its stop sell of 1 rests."""
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((r, kw.get('kind'))))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('1')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))
    ctx.upsert_order(
        "sl-1", symbol="BTCUSD", side="sell", qty=1.0, filled_qty=0.0,
        state=STATE_CONFIRMED, intent_key="L-X", exchange_order_id="X-SL", extras={},
    )
    return mgr


def __test_an_own_stop_fill_after_a_conflict_an_earlier_run_left_pending_is_held__(
        tmp_path: Path):
    """A pending conflict from an earlier run does not date an own fill found at startup.

    Someone deposits 0.5 beside the bot's 1 and the run stops within the
    settlement grace, leaving the conflict pending. An hour later the bot's
    own stop sells its 1 just before the restart, and the venue has not
    indexed the fill in its execution history yet. The verdict is held on
    the stop for as long as its fill can be missing from the history,
    measured from when the restarted process first saw this drift; the
    history then returns the fill. The hold used to run from the earlier
    run's first observation, an hour old, so the first pass judged the
    bot's 1 taken and quarantined a healthy bot.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    first = _bot_holding_one_with_a_resting_stop(ctx, port, [])
    port.balance = Decimal('1.5')
    _run(first.reconcile(T0_MS + 10_000))
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.pending_conflict_ts_ms == T0_MS + 10_000
    ctx.close()

    ctx2 = _open_run(store)
    port2 = FakeSpotPort(balance=Decimal('0.5'))
    calls: list = []
    mgr = _manager(ctx2, port2, hook=lambda r, c, **kw: calls.append((r, kw.get('kind'))))
    assert not _run(mgr.startup()).quarantined
    restarted = T0_MS + 3_600_000
    _run(mgr.reconcile(restarted))
    _run(mgr.reconcile(restarted + 60_000))
    assert not mgr.quarantined and calls == [], "the own stop fill was judged as base taken"
    assert [e['client_order_ids'] for e in _read_events(ctx2, 'spot_inventory_conflict_held')] \
        == [["sl-1"]]

    port2.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("own-sl", side='sell', base='-1', quote='100', price='100',
                          ts_ms=restarted - 1_000),),
        next_cursor="anchor-1",
    )
    delivered = _run(mgr.reconcile(restarted + 120_000))
    assert [row.fill_id for row in delivered] == ["own-sl"]
    assert mgr.fold.net_base == Decimal('0')
    _run(mgr.reconcile(restarted + 150_000))
    assert not mgr.quarantined and calls == []
    store.close()


def __test_an_own_stop_fill_while_an_unverified_conflict_stays_pending_is_held__(
        tmp_path: Path):
    """A conflict an incomplete history keeps pending does not date a later own fill.

    Someone deposits 0.5 beside the bot's 1 while the execution history
    cannot be read completely: the conflict stays pending for ten minutes.
    Then the bot's own stop sells its 1, its push lost, and the history,
    complete again, has not indexed the fill yet. The changed drift gets the
    full hold on the stop, and the history then returns the fill: the
    deposit is re-anchored as the foreign holdings, no quarantine. The hold
    used to run from the deposit's first observation and judged at once.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    calls: list = []
    mgr = _bot_holding_one_with_a_resting_stop(ctx, port, calls)

    port.batches["anchor-0"] = SpotExecutionBatch(conclusive=False)
    port.balance = Decimal('1.5')
    armed = T0_MS + 60_000
    for i in range(20):
        _run(mgr.reconcile(armed + 31_000 * i))
    assert not mgr.quarantined
    assert len(_read_events(ctx, 'spot_foreign_activity_unverified')) == 1

    port.batches["anchor-0"] = SpotExecutionBatch(next_cursor="anchor-0")
    port.balance = Decimal('0.5')
    sold = armed + 31_000 * 20
    _run(mgr.reconcile(sold))
    _run(mgr.reconcile(sold + 60_000))
    assert not mgr.quarantined and calls == [], "the own stop fill was judged as base taken"

    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("own-sl", side='sell', base='-1', quote='100', price='100',
                          ts_ms=sold - 1_000),),
        next_cursor="anchor-1",
    )
    _run(mgr.reconcile(sold + 90_000))
    _run(mgr.reconcile(sold + 130_000))
    assert not mgr.quarantined and calls == []
    assert mgr.fold.net_base == Decimal('0')
    reanchored = _read_events(ctx, 'spot_foreign_holdings_reanchored')
    assert [e['foreign_baseline'] for e in reanchored] == ['0.5']
    store.close()


def __test_reconcile_own_sell_beside_a_sale_of_foreign_base_is_no_intervention__(tmp_path: Path):
    """The bot closes its 1 while the account owner sells 0.2 of their own 0.5.

    The close filled on the venue, but neither the stream nor the history has
    its fill yet, and the coincident sale makes the drift larger than the
    close. Had the close filled, the account's 0.3 still holds the bot's
    share: the verdict waits for the close instead of judging the bot's 1
    taken, and once the history returns the fill, the foreign holdings are
    re-anchored on the 0.3. The verdict used to compare the balance with the
    bot's inventory before its own sell and latched the external
    intervention.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0.5'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((r, kw.get('kind'))))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('1.5')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))
    ctx.upsert_order(
        "close-1", symbol="BTCUSD", side="sell", qty=1.0, filled_qty=0.0,
        state=STATE_CONFIRMED, intent_key="L", exchange_order_id="X1", extras={},
    )

    port.balance = Decimal('0.3')
    _run(mgr.reconcile(T0_MS + 60_000))
    _run(mgr.reconcile(T0_MS + 60_000 + 31_000))
    assert not mgr.quarantined and calls == []
    held = _read_events(ctx, 'spot_inventory_conflict_held')
    assert [(e['drift'], e['client_order_ids']) for e in held] == [('-1.2', ["close-1"])]

    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("own-close", side='sell', base='-1', quote='100', price='100',
                          ts_ms=T0_MS + 59_000, coid="close-1"),),
        next_cursor="anchor-1",
    )
    delivered = _run(mgr.reconcile(T0_MS + 60_000 + 62_000))
    assert [row.fill_id for row in delivered] == ["own-close"]
    assert not mgr.quarantined and calls == []
    assert mgr.fold.net_base == Decimal('0')
    reanchored = _read_events(ctx, 'spot_foreign_holdings_reanchored')
    assert len(reanchored) == 1 and reanchored[0]['foreign_baseline'] == '0.3'
    store.close()


class _OwnFillAfterBalanceRead(FakeSpotPort):
    """The bot's own fill lands on the venue right after one balance read.

    The history serves it on the read that follows, so the pass books a fill
    the balance it read does not hold.
    """

    def __init__(self, *, balance: Decimal) -> None:
        super().__init__(balance=balance)
        self.race_fill: SpotExecution | None = None
        self.race_on_balance_call: int | None = None
        self._race_due = False

    async def fetch_base_balance(self) -> Decimal:
        value = await super().fetch_base_balance()
        if self.race_fill is not None and self.balance_calls == self.race_on_balance_call:
            self.balance += self.race_fill.base_delta
            self._race_due = True
        return value

    async def fetch_executions(self, cursor: str | None) -> SpotExecutionBatch:
        if self._race_due and self.race_fill is not None:
            self._race_due = False
            self.fetch_calls.append(cursor)
            return SpotExecutionBatch(executions=(self.race_fill,), next_cursor=cursor)
        return await super().fetch_executions(cursor)


@pytest.mark.parametrize(("bot", "own", "reanchored_at"), [
    ('1', _fill("own-buy", base='6', price='100', ts_ms=T0_MS + 90_000), '5'),
    ('3', _fill("own-sell", side='sell', base='-2', quote='200', price='100',
                ts_ms=T0_MS + 90_000), '5'),
], ids=["own-buy", "own-sell"])
def __test_reconcile_verdict_is_not_judged_on_a_balance_read_before_an_own_fill__(
        tmp_path: Path, bot: str, own: SpotExecution, reanchored_at: str):
    """Someone sells 5 of the foreign 10; on the verdict pass the bot's own fill lands.

    It lands right after the pass's balance read and the history books it in
    the same pass. Judged on that stale read, the bot's own buy was base taken
    from it (an EXTERNAL_INTERVENTION quarantine of a healthy bot), and its own
    sell re-anchored the foreign holdings on base that was the bot's.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = _OwnFillAfterBalanceRead(balance=Decimal('10'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((r, kw.get('kind'))))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('10') + Decimal(bot)
    mgr.record_live_fill(_fill("own-1", base=bot, price='100'))
    _run(mgr.reconcile(T0_MS))

    port.balance -= Decimal('5')
    _run(mgr.reconcile(T0_MS + 60_000))
    port.race_fill = own
    port.race_on_balance_call = port.balance_calls + 1
    delivered = _run(mgr.reconcile(T0_MS + 60_000 + 31_000))

    assert [row.fill_id for row in delivered] == [own.fill_id]
    assert not mgr.quarantined and calls == []
    assert mgr.fold.net_base == Decimal(bot) + own.base_delta
    reanchored = _read_events(ctx, 'spot_foreign_holdings_reanchored')
    assert [e['foreign_baseline'] for e in reanchored] == [reanchored_at]
    _run(mgr.reconcile(T0_MS + 60_000 + 62_000))
    assert not mgr.quarantined
    store.close()


def __test_reconcile_inconclusive_history_never_reanchors_the_foreign_holdings__(
        tmp_path: Path, caplog):
    """The bot's own exit sell filled unreported; the history cannot be read completely.

    The balance still holds the bot's booked inventory, but only a complete
    history tells a sale out of the foreign holdings from the bot's own sell.
    Re-anchoring here absorbed the own sell into the foreign holdings, and the
    bot went on to sell base it no longer held, out of someone else's. The
    conflict stays pending, an ERROR and an audit once, and the complete
    history resolves it without a re-anchor.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append(r))
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('11')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))

    port.batches["anchor-0"] = SpotExecutionBatch(conclusive=False)
    port.balance = Decimal('10')
    _run(mgr.reconcile(T0_MS + 60_000))
    with caplog.at_level(logging.ERROR):
        for i in (1, 2, 3):
            _run(mgr.reconcile(T0_MS + 60_000 + 31_000 * i))
    assert not mgr.quarantined and calls == []
    assert _read_events(ctx, 'spot_foreign_holdings_reanchored') == []
    unverified = _read_events(ctx, 'spot_foreign_activity_unverified')
    assert len(unverified) == 1, "reported once per pending conflict"
    assert (unverified[0]['bot_inventory'], unverified[0]['current_total']) == ('1', '10')
    assert len([r for r in caplog.records if r.levelno == logging.ERROR
                and "cannot be read completely" in r.getMessage()]) == 1
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and (epoch.epoch_seq, epoch.foreign_baseline) == (1, '10')

    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("own-exit", side='sell', base='-1', quote='100', price='100',
                          ts_ms=T0_MS + 50_000),),
        next_cursor="anchor-1",
    )
    delivered = _run(mgr.reconcile(T0_MS + 300_000))
    assert [row.fill_id for row in delivered] == ["own-exit"]
    assert mgr.fold.net_base == Decimal('0')
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None
    assert (epoch.epoch_seq, epoch.pending_conflict_ts_ms) == (1, None)
    assert _read_events(ctx, 'spot_foreign_holdings_reanchored') == []
    store.close()


def __test_a_reanchor_reads_the_span_it_held_until_a_late_own_fill_is_indexed__(
        tmp_path: Path):
    """A complete history returns the bot's own exit sell only after the grace.

    The re-anchor absorbs the sell into the foreign holdings. Every clean pass
    reads the span the re-anchor held again until the sell would have been
    indexed: the sell is booked, and the drift it leaves re-anchors the
    holdings back. A clean pass never read the history before, so the bot
    went on selling base it no longer held.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: None)
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('11')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))

    port.batches["anchor-0"] = SpotExecutionBatch(next_cursor="anchor-1")
    port.balance = Decimal('10')
    _run(mgr.reconcile(T0_MS + 60_000))
    reanchored_at = T0_MS + 91_000
    _run(mgr.reconcile(reanchored_at))
    reanchored = _read_events(ctx, 'spot_foreign_holdings_reanchored')
    assert [e['foreign_baseline'] for e in reanchored] == ['9']

    reads = len(port.fetch_calls)
    _run(mgr.reconcile(reanchored_at + 30_000))
    assert port.fetch_calls[reads:] == ["anchor-0"], "a clean pass reads the held span"
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.exec_cursor == "anchor-0"

    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("own-exit", side='sell', base='-1', quote='100', price='100',
                          ts_ms=T0_MS + 55_000),),
        next_cursor="anchor-1",
    )
    delivered = _run(mgr.reconcile(reanchored_at + 60_000))
    assert [row.fill_id for row in delivered] == ["own-exit"]
    _run(mgr.reconcile(reanchored_at + 91_000))
    assert not mgr.quarantined
    assert mgr.fold.net_base == Decimal('0')
    reanchored = _read_events(ctx, 'spot_foreign_holdings_reanchored')
    assert [e['foreign_baseline'] for e in reanchored] == ['9', '10']

    window_ends = reanchored_at + 91_000 + int(_HISTORY_LAG_CEILING_S * 1000)
    _run(mgr.reconcile(window_ends))
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.exec_cursor == "anchor-1", "the span is read"
    reads = len(port.fetch_calls)
    _run(mgr.reconcile(window_ends + 30_000))
    assert port.fetch_calls[reads:] == [], "a clean pass reads nothing once it is covered"
    store.close()


def __test_a_restart_inside_the_reread_window_keeps_reading_the_held_span__(
        tmp_path: Path):
    """The reread window a re-anchor opened survives a restart.

    The bot's own exit sell is in the balance but not yet in the history when
    the re-anchor absorbs it into the foreign holdings, and the process
    restarts before the venue indexes it. The startup reads from the held
    cursor and keeps it there; the first clean pass of the new process reads
    the span again and books the sell. Without the persisted window the
    startup advanced the cursor past the span and the bot kept believing it
    owned base it had sold.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: None)
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('11')
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))

    port.batches["anchor-0"] = SpotExecutionBatch(next_cursor="anchor-1")
    port.balance = Decimal('10')
    _run(mgr.reconcile(T0_MS + 60_000))
    reanchored_at = T0_MS + 91_000
    _run(mgr.reconcile(reanchored_at))
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None
    assert (epoch.foreign_baseline, epoch.exec_cursor, epoch.reread_cursor) == (
        '9', 'anchor-0', 'anchor-0')
    assert epoch.reread_until_ms == reanchored_at + int(_HISTORY_LAG_CEILING_S * 1000)
    ctx.close()

    ctx2 = _open_run(store)
    port2 = FakeSpotPort(balance=Decimal('10'))
    port2.batches["anchor-0"] = SpotExecutionBatch(next_cursor="anchor-1")
    mgr2 = _manager(ctx2, port2, hook=lambda r, c, **kw: None)
    assert not _run(mgr2.startup()).quarantined
    epoch = ctx2.get_latest_spot_epoch(port2.product_id)
    assert epoch is not None and epoch.exec_cursor == "anchor-0", "the startup holds the span"

    port2.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("own-exit", side='sell', base='-1', quote='100', price='100',
                          ts_ms=T0_MS + 55_000),),
        next_cursor="anchor-1",
    )
    delivered = _run(mgr2.reconcile(reanchored_at + 60_000))
    assert [row.fill_id for row in delivered] == ["own-exit"]
    assert mgr2.fold.net_base == Decimal('0')
    store.close()


def __test_reconcile_transient_balance_failure_logs_one_line__(tmp_path: Path, caplog):
    """A failed balance read skips the cycle: one log line, no halt, nothing armed.

    A retryable transport fault on the balance read is ONE warning line
    carrying the fault's message — no traceback (the live log would count it
    as errors) — while an unclassified failure keeps its traceback. A live bot
    must not halt (or arm anything) on a recoverable read."""
    import logging
    from pynecore.core.plugin import TransientProviderError
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined

    def read_failures() -> list[logging.LogRecord]:
        return [r for r in caplog.records if "base-balance read failed" in r.getMessage()]

    with caplog.at_level(logging.WARNING):
        port.balance_error = TransientProviderError("wallet-balance: dns down")
        _run(mgr.reconcile(T0_MS))
        assert len(read_failures()) == 1
        assert not read_failures()[0].exc_info
        assert "dns down" in read_failures()[0].getMessage()

        port.balance_error = ConnectionError("hiccup")
        _run(mgr.reconcile(T0_MS + 60_000))
        assert len(read_failures()) == 2
        assert read_failures()[1].exc_info               # traceback attached
    assert not mgr.quarantined and mgr.pending_halt is None
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.pending_conflict_ts_ms is None
    store.close()


def __test_reconcile_locked_base_needs_total_ownership_read__(tmp_path: Path):
    """Base locked in a resting sell order stays owned: no drift while the order rests.

    Base locked in a resting sell order stays owned: a port honouring the total-ownership
    contract shows no drift while the order rests.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal('12')
    mgr.record_live_fill(_fill("b1", base='2', price='100'))

    # The bot rests a sell for 1 BTC: available drops to 11, but TOTAL
    # ownership (available + locked) is still 12 — no drift.
    _run(mgr.reconcile(T0_MS))
    assert not mgr.quarantined
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.pending_conflict_ts_ms is None

    # An available-only (contract-violating) read would false-fire:
    port.balance = Decimal('11')
    _run(mgr.reconcile(T0_MS + 1_000))
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.pending_conflict_ts_ms is not None
    store.close()


# === Quarantine delivery: policies, hook fallback, halt ====================


def __test_policy_halt_is_refused__(tmp_path: Path):
    """No policy ends the process: ``halt`` is refused at construction."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    with pytest.raises(ValueError):
        _manager(ctx, FakeSpotPort(balance=Decimal('5')), policy='halt')
    store.close()


def __test_quarantine_hook_failure_falls_back_to_the_signal__(tmp_path: Path):
    """A raising quarantine hook falls back to a consume-once conflict signal.

    The signal carries the entry-block quarantine the conflict decided, for the engine.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('5'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    ctx.close()

    def raising_hook(_reason: str, _context: dict) -> None:
        raise RuntimeError("sink broken")

    ctx2, mgr2, result = _inconclusive_restart(
        store, FakeSpotPort(balance=Decimal('9')), hook=raising_hook)
    assert result.quarantined
    signal = mgr2.consume_pending_halt()
    assert isinstance(signal, SpotInventoryConflictError)
    # The signal carries the quarantine the conflict decided, for the engine.
    assert signal.kind is QuarantineKind.ENTRY_BLOCK
    assert mgr2.consume_pending_halt() is None  # consume-once
    store.close()


def __test_missing_hook_falls_back_to_the_signal__(tmp_path: Path):
    """Without a quarantine hook the conflict falls back to the pending signal."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('5'))
    mgr = _manager(ctx, port, hook=None)
    assert not _run(mgr.startup()).quarantined
    ctx.close()

    ctx2, mgr2, result = _inconclusive_restart(
        store, FakeSpotPort(balance=Decimal('9')), hook=None)
    assert result.quarantined
    assert isinstance(mgr2.pending_halt, SpotInventoryConflictError)
    store.close()


def __test_negative_inventory_live_fill_quarantines__(tmp_path: Path):
    """An oversell reaching the ledger is bookkeeping corruption."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('0'))
    calls: list = []
    mgr = _manager(ctx, port, hook=lambda r, c, **kw: calls.append((r, c)))
    assert not _run(mgr.startup()).quarantined
    mgr.record_live_fill(_fill("b1", base='1', price='100'))
    mgr.record_live_fill(
        _fill("s1", side='sell', base='-2', quote='200', price='100',
              ts_ms=T0_MS + 1),
    )
    assert mgr.quarantined
    assert mgr.quarantine_reason == 'spot_ledger_negative_inventory'
    assert len(calls) == 1
    store.close()


# === Runtime reconcile: recovered fills and dust compaction ================


def __test_reconcile_recovered_fills_returned_for_delivery__(tmp_path: Path):
    """A runtime catch-up hands its recovered fills back for the plugin to emit.

    F1: a runtime catch-up must hand its recovered fills back so the plugin can emit them —
    otherwise the engine position stays stale.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('5'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined

    # A fill landed at the venue (balance 6) but the stream lagged.
    port.balance = Decimal('6')
    port.batches["anchor-0"] = SpotExecutionBatch(
        executions=(_fill("lag-1", base='1', price='100'),),
        next_cursor="anchor-1",
    )
    recovered = _run(mgr.reconcile(T0_MS))
    assert [r.fill_id for r in recovered] == ["lag-1"]
    # The ledger row is flipped to delivered so a restart adoption won't
    # re-emit it, and a clean follow-up cycle returns nothing.
    rows = ctx.iter_spot_executions(ACCOUNT, port.product_id)
    assert [(r.fill_id, r.delivered) for r in rows] == [("lag-1", True)]
    assert _run(mgr.reconcile(T0_MS + 1_000)) == []
    store.close()


def __test_reconcile_compacts_unsellable_dust_into_the_baseline__(tmp_path: Path):
    """A fold that is pure unsellable fee dust rolls into the baseline.

    Fee residues accumulate across round trips (close orders are sized
    from FIFO exposure, not the wallet), so an engine-flat book's fold
    climbs above the grid step and every "flat means fold ≈ 0" consumer
    breaks. The clean-pass compaction must retire the rows and grow the
    baseline by EXACTLY the retired net — never re-anchor on the venue
    balance, which would absorb a real drift.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined

    # Two round trips, each stranding 0.000005 of base-coin fee dust.
    mgr.record_live_fill(_fill("b-1", base='0.009995', price='100'))
    mgr.record_live_fill(_fill("s-1", side='sell', base='-0.00999', price='100'))
    mgr.record_live_fill(_fill("b-2", base='0.009995', price='100', ts_ms=T0_MS + 1))
    mgr.record_live_fill(_fill("s-2", side='sell', base='-0.00999', price='100',
                               ts_ms=T0_MS + 2))
    port.balance = Decimal('10.00001')
    port.min_sellable = Decimal('0.00125')
    assert _run(mgr.reconcile(T0_MS + 10_000)) == []

    assert mgr.fold.net_base == Decimal(0)
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.state == 'active'
    assert epoch.epoch_seq == 2
    assert Decimal(epoch.foreign_baseline) == Decimal('10.00001')
    assert ctx.iter_spot_executions(ACCOUNT, port.product_id) == []
    events = _read_events(ctx, 'spot_dust_compacted')
    assert len(events) == 1
    assert events[0]['dust_net_base'] == '0.00001'
    assert events[0]['retired_fills'] == 4
    # The invariant still holds on the fresh epoch: a follow-up clean
    # pass neither re-compacts nor arms a conflict.
    assert _run(mgr.reconcile(T0_MS + 20_000)) == []
    assert not mgr.quarantined
    fresh = ctx.get_latest_spot_epoch(port.product_id)
    assert fresh is not None
    assert fresh.epoch_seq == 2 and fresh.pending_conflict_ts_ms is None
    store.close()


def __test_reconcile_never_compacts_a_sellable_net__(tmp_path: Path):
    """A net at or above the sell floor is a position, not dust."""
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    mgr.record_live_fill(_fill("b-1", base='0.00125', price='100'))
    port.balance = Decimal('10.00125')
    port.min_sellable = Decimal('0.00125')
    assert _run(mgr.reconcile(T0_MS + 10_000)) == []
    assert mgr.fold.net_base == Decimal('0.00125')
    epoch = ctx.get_latest_spot_epoch(port.product_id)
    assert epoch is not None and epoch.epoch_seq == 1
    assert _read_events(ctx, 'spot_dust_compacted') == []
    store.close()


def __test_reconcile_compaction_needs_a_known_floor__(tmp_path: Path):
    """No sell floor (no price yet) or a failing read skips the pass.

    Compaction is opportunistic — a skipped pass costs nothing, while an
    assumed floor could compact away sellable inventory.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    mgr.record_live_fill(_fill("b-1", base='0.00001', price='100'))
    port.balance = Decimal('10.00001')

    port.min_sellable = None
    assert _run(mgr.reconcile(T0_MS + 10_000)) == []
    assert mgr.fold.net_base == Decimal('0.00001')

    port.min_sellable_error = RuntimeError("venue hiccup")
    assert _run(mgr.reconcile(T0_MS + 20_000)) == []
    assert mgr.fold.net_base == Decimal('0.00001')
    assert not mgr.quarantined
    assert _read_events(ctx, 'spot_dust_compacted') == []
    store.close()


def __test_reconcile_compaction_waits_for_undelivered_rows__(tmp_path: Path):
    """A recovered-but-undelivered fill still owes its OrderEvent.

    Retiring flips ``delivered``, so compacting under it would swallow
    the event and leave the engine position stale. The pass that
    recovers a fill returns it for delivery — the NEXT clean pass may
    compact.
    """
    store = BrokerStore(tmp_path / "b.sqlite", plugin_name=PLUGIN)
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal('10'))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    port.min_sellable = Decimal('0.00125')

    # Book the dust row bypassing delivery: simulate the crash window in
    # which a recovered row exists with ``delivered = 0``.
    ctx.record_spot_execution(
        ACCOUNT, port.product_id, fill_id="lag-1", side='buy',
        base_delta='0.00001', quote_delta='-0.001', price='100',
        fee_amount='0', fee_currency='USD', ts_ms=T0_MS,
        client_order_id='c-lag-1', delivered=False,
    )
    mgr._refresh_fold()  # noqa: SLF001 — test drives the internal state
    port.balance = Decimal('10.00001')
    _run(mgr.reconcile(T0_MS + 10_000))
    assert _read_events(ctx, 'spot_dust_compacted') == []
    rows = ctx.iter_spot_executions(ACCOUNT, port.product_id)
    assert [(r.fill_id, r.retired) for r in rows] == [("lag-1", False)]
    store.close()
