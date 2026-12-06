"""
Storage fault and crash-at-every-write matrices (slow)
"""
import collections
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from pynecore import lib
from pynecore.core.broker.models import OrderEvent, OrderType, PositionLeg
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.store_helpers import (
    iter_active_bracket_ownerships as _iter_active_bracket_ownerships,
    LEG_STATE_TRIGGERING as _LEG_STATE_TRIGGERING,
    EXTRAS_KEY_BRACKET_OWN_GUARD_TRAIL_EXTREME,
    LEG_STATE_CANCEL_TENTATIVE,
    LEG_STATE_TRIGGERED_FAILED,
    LEG_STATE_TRIGGERED_UNKNOWN,
)

from ._harness import (
    SYMBOL,
    BAR_TS,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _restart_identity,
    _pleg,
)
from ._storage_scenarios import (
    _ProcessCrash,
    _FaultyConnection,
    _JournalingHedgeBroker,
    _hedge_venue,
    _HEDGE_FILL_FEES,
    _run_storage_fault_scenario,
    _NettingHedgeBroker,
    _netting_leg,
    _ACKED_CLOSE_MODES,
    _run_partial_bracket_fault_scenario,
    _first_write_of_each_site,
)


def _storage_fault_hedging(tmp_path, fail_at: int | None) -> dict:
    """The hedging scenario's run, in the shape the fault matrix compares."""
    run = _run_storage_fault_scenario(tmp_path, fail_at)
    run['compared'] = {'first': run['first'], 'second': run['second']}
    run['sends'] = [write[1] for write in run['port_writes'] if write[0] in ('place', 'close')]
    run['venue_writes'] = run['port_writes']
    return run


def _storage_fault_partial_bracket(
        tmp_path, fail_at: int | None, *, close_journal: str = 'row') -> dict:
    """The partial-bracket scenario's run, in the shape the fault matrix compares."""
    run = _run_partial_bracket_fault_scenario(tmp_path, fail_at, close_journal=close_journal)
    run['compared'] = {key: run[key] for key in (
        'pending', 'armed', 'trailed', 'triggered', 'first', 'second')}
    run['sends'] = run['calls']['entry'] + run['calls']['close_coids']
    run['venue_writes'] = [(kind, value) for kind, values in sorted(run['calls'].items())
                           if kind != 'close_coids' for value in values]
    return run


def _storage_fault_partial_bracket_unsent_close(tmp_path, fail_at: int | None) -> dict:
    """The partial-bracket run whose first TP close the plugin's journal failed to record."""
    return _storage_fault_partial_bracket(tmp_path, fail_at, close_journal='journal_fail')


def _storage_fault_partial_bracket_acked_fill(tmp_path, fail_at: int | None) -> dict:
    """The partial-bracket run whose TP close the venue acknowledged and executed a bar later."""
    return _storage_fault_partial_bracket(tmp_path, fail_at, close_journal='ack_then_fill')


def _storage_fault_partial_bracket_acked_unfilled(tmp_path, fail_at: int | None) -> dict:
    """The partial-bracket run whose acknowledged TP close ended with nothing filled."""
    return _storage_fault_partial_bracket(tmp_path, fail_at, close_journal='ack_then_unfilled')


def _storage_fault_partial_bracket_acked_partial(tmp_path, fail_at: int | None) -> dict:
    """The partial-bracket run whose acknowledged TP close ended partially filled."""
    return _storage_fault_partial_bracket(tmp_path, fail_at, close_journal='ack_then_partial')


def _run_software_guard_trail_scenario(tmp_path, fail_at: int | None, *,
                                       crash: bool = False) -> dict:
    """A trailing exit under the software leg guard, across a restart.

    A long 3.0 on leg "7" gets the trailing exit ``L-X`` (5 ticks of 1.0) as
    a whole-leg venue bracket. The venue position then grows to 4.0 with
    exposure the run does not own, so the bracket is cleared and the leg is
    guarded in software for the run's 3.0. The guard trails from 100 over
    110 to 112 (stop 107). The process ends (or, with ``crash``, dies at the
    ``fail_at``-th write); the restarted process re-arms the guard, a price
    of 108 does not reach the stop, 107 does, and the guard closes the run's
    3.0 of the leg. Every ``sync`` / ``settle_restart_state`` / event
    hand-over runs with the store armed; the ``fail_at``-th write fails once
    (or kills the process). Each bar syncs three times.

    Recorded: the trail extreme the store holds when the first process ends
    (``persisted_extreme``) and the one the restarted guard trails from after
    its first price (``restored_extreme``).
    """
    out: dict = {'raised': [], 'crashed': False}
    path = tmp_path / f"guard-{fail_at}-{crash}.sqlite"

    def shared_leg() -> PositionLeg:
        return replace(_pleg("7", "buy", 3.0, open_time=1.0), venue_qty=4.0)

    def persisted(ctx) -> float | None:
        values = [(row.extras or {}).get(EXTRAS_KEY_BRACKET_OWN_GUARD_TRAIL_EXTREME)
                  for row in _iter_active_bracket_ownerships(ctx)]
        values = [value for value in values if value is not None]
        return max(values) if values else None

    with BrokerStore(path, plugin_name="testbroker") as store:
        faulty = _FaultyConnection(store._conn)
        store._conn = faulty  # type: ignore[assignment]
        faulty.fail_at = fail_at
        faulty.crash = crash
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = _JournalingHedgeBroker(faulty=faulty, store_ctx=ctx)
        b.position_port = b
        engine, pos = _mk_engine(b, store_ctx=ctx)
        ts = BAR_TS
        executed: dict[str, int] = {}
        journaling_close = b.close_leg

        async def close_leg(symbol, leg_id, volume, coid) -> None:
            # The venue executes the close: the leg shrinks by it.
            await journaling_close(symbol, leg_id, volume, coid)
            executed[coid] = volume
            _hedge_venue(b, [replace(leg, qty=leg.qty - volume, venue_qty=(
                None if leg.venue_qty is None else leg.venue_qty - volume))
                for leg in b.raw_legs if leg.leg_id != leg_id or leg.qty > volume])

        async def close_leg_executed(symbol, leg_id, coids, since_ms) -> int:
            return sum(executed.get(coid, 0) for coid in coids)

        b.close_leg = close_leg  # type: ignore[method-assign]
        b.close_leg_executed = close_leg_executed  # type: ignore[method-assign]

        def call(fn, *args, **kwargs) -> None:
            faulty.armed = True
            try:
                fn(*args, **kwargs)
            except Exception as exc:
                out['raised'].append(f"{type(exc).__name__}: {exc}")
            finally:
                faulty.armed = False

        def bar(price: float) -> None:
            nonlocal ts
            ts += 60_000
            for _ in range(3):
                call(engine.sync, ts, last_price=price)

        def first_process() -> None:
            pos.entry_orders["L"] = _entry_order("L", 3.0)
            pos.exit_orders[("L-X", "L")] = _exit_order(
                "L", -3.0, "L-X", trail_price=100.0, trail_offset=5.0)
            bar(100.0)
            _hedge_venue(b, [_pleg("7", "buy", 3.0, open_time=1.0)])
            b.journal_fill("L", 3.0)
            call(engine.on_order_event, replace(
                _fill_event('buy', 3.0, 100.0, pine_id="L", xchg_id="x-f-L", fill_id="f-L"),
                journal_fill_qty=3.0))
            bar(100.0)
            _hedge_venue(b, [shared_leg()])
            bar(100.0)
            bar(110.0)
            bar(112.0)
            bar(109.0)
            out['first'] = {'size': pos.size, 'closes': list(b.close_leg_calls),
                            'owed': list(engine._owed_store_writes)}  # type: ignore[attr-defined]
            out['first_writes'] = faulty.writes

        try:
            first_process()
            ctx.close()
        except _ProcessCrash:
            out['crashed'] = True
            faulty.crash = False
            faulty.dead = False
            if faulty._conn.in_transaction:
                faulty._conn.rollback()
            store._txn_depth = 0  # type: ignore[attr-defined]
            if ctx._owner_lock is not None:
                store._release_owner_lock(ctx._owner_lock)  # type: ignore[attr-defined]
        ctx2 = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        out['persisted_extreme'] = persisted(ctx2)
        b.store_ctx = ctx2
        engine2, pos2 = _mk_engine(b, store_ctx=ctx2)
        engine = engine2
        engine2.reconcile()
        ts += 60_000
        call(engine2.settle_restart_state, ts)
        bar(108.0)
        guards = engine2._one_way_emulator._software_guards  # type: ignore[attr-defined]
        guard = guards.get((SYMBOL, "7"))
        out['restored_extreme'] = None if guard is None else guard.trail_extreme
        restart_closes = len(b.close_leg_calls)
        bar(107.0)
        out['second'] = {
            'size': pos2.size,
            'restart_closes': b.close_leg_calls[:restart_closes],
            'closes': list(b.close_leg_calls),
            'owed': list(engine2._owed_store_writes),  # type: ignore[attr-defined]
            'quarantined': engine2.quarantined,
        }
        out['port_writes'] = list(b.port_writes)
        out['writes'] = faulty.writes
        out['write_sites'] = faulty.sites
        out['failed_sql'] = faulty.failed_sql
        ctx2.close()
    return out


def _storage_fault_software_guard(tmp_path, fail_at: int | None) -> dict:
    """The software-guard trail scenario's run, in the shape the fault matrix compares."""
    run = _run_software_guard_trail_scenario(tmp_path, fail_at)
    run['compared'] = {key: run[key] for key in (
        'first', 'second', 'persisted_extreme', 'restored_extreme')}
    run['sends'] = [write[1] for write in run['port_writes'] if write[0] in ('place', 'close')]
    run['venue_writes'] = run['port_writes']
    return run


def _run_netting_fault_scenario(tmp_path, fail_at: int | None, *,
                                crash: bool = False) -> dict:
    """A long 2, a resting short 1 that fills on a hedging account, its netting, a restart.

    Every ``sync`` / ``settle_restart_state`` / event hand-over runs with the
    store armed; the ``fail_at``-th write statement among them fails once
    (with ``crash`` it kills the first process instead). The plugin's journal
    rows are written unarmed before each fill event, the way a plugin
    journals a fill before it reports it. After the restart every fill the
    first process was delivered is delivered again (a taken one as it was,
    any other with ``journaled_before_restart``), and the venue's close fills
    still queued are delivered as they come.
    """
    out: dict = {'raised': [], 'crashed': False}
    path = tmp_path / f"netting-fi-{fail_at}-{crash}.sqlite"
    with BrokerStore(path, plugin_name="testbroker") as store:
        faulty = _FaultyConnection(store._conn)
        store._conn = faulty  # type: ignore[assignment]
        faulty.fail_at = fail_at
        faulty.crash = crash
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = _NettingHedgeBroker(close_fee=0.05)
        b.position_port = b
        engine, pos = _mk_engine(b, store_ctx=ctx)
        ts = BAR_TS
        delivered: list[OrderEvent] = []

        def unarmed(write) -> None:
            armed, faulty.armed = faulty.armed, False
            try:
                write()
            finally:
                faulty.armed = armed

        def call(fn, *args) -> None:
            faulty.armed = True
            try:
                fn(*args)
            except Exception as exc:
                out['raised'].append(f"{type(exc).__name__}: {exc}")
            finally:
                faulty.armed = False

        def deliver(event: OrderEvent, record: bool = True) -> None:
            if record:
                delivered.append(event)
            call(engine.on_order_event, event)

        def bar() -> None:
            nonlocal ts
            ts += 60_000
            for _ in range(3):
                call(engine.sync, ts)
                while b.close_fills:
                    deliver(b.close_fills.pop(0))

        def first_process() -> None:
            engine.reconcile()
            unarmed(lambda: ctx.upsert_order(
                "row-L", symbol=SYMBOL, side="buy", qty=2.0, state="confirmed",
                intent_key="L", pine_entry_id="L", exchange_order_id="x-L",
                filled_qty=2.0, extras={'kind': 'position'}))
            _hedge_venue(b, [_netting_leg("70", 'buy', 2.0, open_time=0.0, entry_id="L")])
            deliver(replace(_fill_event('buy', 2.0, 100.0, pine_id="L", xchg_id="x-L",
                                        fill_id="f-L"), journal_fill_qty=2.0))
            pos.entry_orders["S"] = _entry_order("S", -1.0, limit=101.0)
            bar()
            s_key = next(key for key in engine._order_mapping  # type: ignore[attr-defined]
                         if 'S' in str(key))
            s_order = engine._order_mapping[s_key][0]  # type: ignore[attr-defined]
            unarmed(lambda: ctx.upsert_order(
                "row-S", symbol=SYMBOL, side="sell", qty=1.0, state="confirmed",
                intent_key=s_key, pine_entry_id="S", exchange_order_id=s_order,
                filled_qty=1.0, extras={'kind': 'position'}))
            _hedge_venue(b, [*b.raw_legs,
                             _netting_leg("80", 'sell', 1.0, open_time=10.0, entry_id="S")])
            s_fill = _fill_event('sell', 1.0, 101.0, pine_id="S", xchg_id=s_order,
                                 fill_id="f-S")
            deliver(replace(s_fill, order=replace(s_fill.order, order_type=OrderType.LIMIT),
                            journal_fill_qty=1.0))
            bar()
            bar()
            out['first'] = {
                'size': pos.size, 'netprofit': round(pos.netprofit, 9),
                'closed': [(t.entry_id, t.size, round(t.commission, 9))
                           for t in pos.closed_trades],
                'legs': sorted((leg.leg_id, leg.side, leg.qty) for leg in b.raw_legs),
                'owed': list(engine._owed_store_writes),  # type: ignore[attr-defined]
                'nettings': engine._one_way_emulator.netting_in_flight(),  # type: ignore[attr-defined]
            }
            out['first_writes'] = faulty.writes

        try:
            first_process()
            ctx.close()
        except _ProcessCrash:
            out['crashed'] = True
            faulty.crash = False
            faulty.dead = False
            if faulty._conn.in_transaction:
                faulty._conn.rollback()
            store._txn_depth = 0  # type: ignore[attr-defined]
            if ctx._owner_lock is not None:
                store._release_owner_lock(ctx._owner_lock)  # type: ignore[attr-defined]
        ctx2 = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        engine2, pos2 = _mk_engine(b, store_ctx=ctx2)
        engine = engine2
        engine2.reconcile()
        ts += 60_000
        call(engine2.settle_restart_state, ts)
        bar()
        for event in list(delivered):
            taken = ctx2.fill_delivered(event.fill_id or '')
            deliver(event if taken else replace(event, journaled_before_restart=True),
                    record=False)
        bar()
        bar()
        out['second'] = {
            'size': pos2.size,
            'legs': sorted((leg.leg_id, leg.side, leg.qty) for leg in b.raw_legs),
            'owed': list(engine2._owed_store_writes),  # type: ignore[attr-defined]
            'nettings': engine2._one_way_emulator.netting_in_flight(),  # type: ignore[attr-defined]
            'quarantined': engine2.quarantined,
        }
        out['sent_closes'] = list(b.sent_closes)
        out['writes'] = faulty.writes
        out['write_sites'] = faulty.sites
        out['failed_sql'] = faulty.failed_sql
        ctx2.close()
    return out


def _storage_fault_netting(tmp_path, fail_at: int | None) -> dict:
    """The netting scenario's run, in the shape the fault matrix compares."""
    run = _run_netting_fault_scenario(tmp_path, fail_at)
    run['compared'] = {'first': run['first'], 'second': run['second']}
    run['sends'] = [coid for coid, _leg_id, _volume in run['sent_closes']]
    run['venue_writes'] = [(leg_id, volume) for _coid, leg_id, volume in run['sent_closes']]
    return run


def _crash_cases(run: Callable[[Path], dict], count: int, *prefix: Any) -> list:
    """The cases of a crash-at-every-write matrix: one per write, the first of each site default.

    Runs the scenario fault-free while collecting (with the ``lib._script``
    stub of the directory's fixture) and takes the first write of each
    distinct ``(statement, site)`` (:func:`_first_write_of_each_site`) into the
    default run; every other write is an ``exhaustive`` case.

    :param run: The scenario's fault-free run, in a given directory.
    :param count: The writes the matrix crashes at (the first process's).
    :param prefix: The parameters of the case before ``crash_at``.
    :return: The ``pytest.param`` of every write, in order.
    """
    prev = lib._script
    lib._script = SimpleNamespace(initial_capital=1_000_000.0)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            sites = run(Path(tmp))['write_sites']
    finally:
        lib._script = prev
    first = _first_write_of_each_site(sites, count)
    return [pytest.param(*prefix, index, marks=() if index in first else pytest.mark.exhaustive)
            for index in range(count)]


_STORE_FAULT_SCENARIOS = [
    ('hedging', _storage_fault_hedging, 83),
    ('partial_bracket', _storage_fault_partial_bracket, 74),
    ('partial_bracket_unsent_close', _storage_fault_partial_bracket_unsent_close, 71),
    ('partial_bracket_acked_fill', _storage_fault_partial_bracket_acked_fill, 74),
    ('partial_bracket_acked_unfilled', _storage_fault_partial_bracket_acked_unfilled, 82),
    ('partial_bracket_acked_partial', _storage_fault_partial_bracket_acked_partial, 83),
    ('software_guard', _storage_fault_software_guard, 22),
    ('netting', _storage_fault_netting, 68),
]


@pytest.mark.parametrize('scenario,writes,other_writes', [
    *(pytest.param(scenario, writes, False, id=name)
      for name, scenario, writes in _STORE_FAULT_SCENARIOS),
    *(pytest.param(scenario, writes, True, id=f'{name}-other_writes', marks=pytest.mark.exhaustive)
      for name, scenario, writes in _STORE_FAULT_SCENARIOS),
])
def __test_every_single_store_write_failure_keeps_the_storage_contract__(
        tmp_path, scenario, writes, other_writes):
    """Each write of a whole scenario fails once in turn; the run ends as without faults.

    Three scenarios: a hedging run (:func:`_run_storage_fault_scenario`: entry
    and bracket, amend, partial close, reversal, cancel, fees reported without
    their fills and delivered twice, restart, every fill and fee delivered
    again), a
    software partial-bracket run (:func:`_run_partial_bracket_fault_scenario`:
    pending legs, promotion, trail, trigger and OCA cascade, a cancel-tentative
    resolution, restart) and a software leg guard run
    (:func:`_run_software_guard_trail_scenario`: a whole-leg trailing bracket
    moved to the guard, the guard's trail, restart, the resumed trail
    firing). Each is run fault-free, then once per write
    statement the Core makes in it (the restart's included), that one write
    failing. Every run keeps the storage failure contract: nothing raises out
    of ``sync`` / ``settle_restart_state`` / the event hand-over, nothing is
    sent twice, every fill is booked once, and the books, the legs, the
    journal and the venue writes end as in the fault-free run with no owed
    write left. The venue writes are compared as a multiset: a park the
    failure caused can reorder two writes of one sync.

    The default run fails the first write of each distinct statement and Core
    call site (:func:`_first_write_of_each_site`); the ``-other_writes`` cases
    (``exhaustive``) fail every other write.
    """
    base = scenario(tmp_path, None)
    assert base['raised'] == []
    assert len(base['sends']) == len(set(base['sends'])), "a send went out twice"
    assert base['first']['owed'] == [] and base['second']['owed'] == []
    if scenario is _storage_fault_hedging:
        assert base['first']['size'] == -1.0 and base['second']['size'] == -1.0
        # The redelivery after the restart books nothing a second time.
        assert base['restart_size'] == base['redelivered_size'] == -1.0
        assert base['second']['receipts'] == [
            ('f-C', True, 0.25), ('f-L', True, 0.0), ('f-R', True, 0.0), ('f-S', True, 0.1)]
    if scenario is _storage_fault_software_guard:
        # The restarted guard trails on from the persisted 112 and fires at 107.
        assert base['persisted_extreme'] == base['restored_extreme'] == 112.0
        assert base['second']['restart_closes'] == [] and base['second']['closes'] == [("7", 3)]
    total = base['writes']
    assert total == writes
    first = _first_write_of_each_site(base['write_sites'], total)
    for index in range(total):
        if (index in first) == other_writes:
            continue
        run = scenario(tmp_path, index)
        where = f"write #{index} ({(run['failed_sql'] or '').split('(')[0].strip()})"
        assert run['failed_sql'] is not None, where
        assert run['raised'] == [], where
        assert len(run['sends']) == len(set(run['sends'])), f"{where}: a send went out twice"
        assert (collections.Counter(run['venue_writes'])
                == collections.Counter(base['venue_writes'])), where
        for key, value in base['compared'].items():
            assert run['compared'][key] == value, f"{where}: {key}"


@pytest.mark.parametrize('fees_on_fills,crash_at', [
    *_crash_cases(lambda path: _run_storage_fault_scenario(path, None, crash=True), 83, False),
    *_crash_cases(lambda path: _run_storage_fault_scenario(
        path, None, crash=True, fees_on_fills=True), 78, True),
])
def __test_a_crash_at_any_hedging_store_write_redelivers_every_fill_once__(
        tmp_path, fees_on_fills, crash_at):
    """The first process of the hedging scenario dies at each of its writes in turn.

    :func:`_run_storage_fault_scenario` with ``crash``, once with the
    commissions on fee events and once on the fills themselves: whatever was
    in flight, the fills the dead process journaled are in the position the
    restart adopts, and the plugin's redelivery of every fill (a taken one as
    it was, any other one with ``journaled_before_restart``) and of every fee
    event moves nothing: each fill is in the books once. Afterwards every
    delivered fill has its receipt, nothing is owed and the run goes on.

    The commission of a redelivered entry fill the restart holds
    (``f-S``, 0.1) is on the short's adopted open trade, whichever way it was
    reported; the partial close's commission (``f-C``, 0.25) belonged to a
    trade of the dead process and is on no trade of this one.
    """
    base = _run_storage_fault_scenario(tmp_path, None, crash=True,
                                       fees_on_fills=fees_on_fills)
    assert base['first_writes'] == (78 if fees_on_fills else 83) and not base['crashed']
    run = _run_storage_fault_scenario(tmp_path, crash_at, crash=True,
                                      fees_on_fills=fees_on_fills)
    assert run['crashed'] and run['raised'] == []
    assert run['redelivered_size'] == run['restart_size']
    second = run['second']
    assert second['owed'] == []
    assert [fill_id for fill_id, booked, _ in second['receipts'] if booked] == [
        fill_id for fill_id, _, _ in second['receipts']]
    if 'f-S' in run['flagged'] and second['open'] == [('S', -1.0)]:
        assert second['open_commission'] == pytest.approx(0.1)
    assert second['open_commission'] in (0.0, pytest.approx(0.1))
    if second['open'] == [('S', -1.0)]:
        # The short's entry commission survives the restart whichever way the
        # restart learnt it: from the receipt the dead process wrote (the
        # adoption), or from the flagged redelivery of a fill it had none of.
        assert second['open_commission'] == pytest.approx(0.1)
    assert all(fee == _HEDGE_FILL_FEES.get(fill_id, 0.0) or not fees_on_fills
               for fill_id, _, fee in second['receipts'])


@pytest.mark.parametrize('crash_at', _crash_cases(
    lambda path: _run_software_guard_trail_scenario(path, None, crash=True), 16))
def __test_a_crash_at_any_software_guard_store_write_never_loosens_the_trail__(
        tmp_path, crash_at):
    """The process of the software-guard scenario dies at each of its writes in turn.

    :func:`_run_software_guard_trail_scenario` with ``crash``: whatever was in
    flight, the restarted guard trails from no less favourable an extreme
    than the store held when the process died, so its stop is never looser
    than the last persisted one. The restart fires (at 107, once) exactly
    when the store held the final 112 extreme; nothing is sent twice, nothing
    is owed and the run goes on.
    """
    base = _run_software_guard_trail_scenario(tmp_path, None, crash=True)
    assert base['first_writes'] == 16 and not base['crashed']
    run = _run_software_guard_trail_scenario(tmp_path, crash_at, crash=True)
    assert run['crashed'] and run['raised'] == []
    sends = [write[1] for write in run['port_writes'] if write[0] in ('place', 'close')]
    assert len(sends) == len(set(sends)), sends
    persisted = run['persisted_extreme']
    if persisted is not None:
        assert run['restored_extreme'] is not None and run['restored_extreme'] >= persisted
    assert (run['second']['closes'] == [("7", 3)]) == (persisted == 112.0)
    assert run['second']['closes'] in ([], [("7", 3)])
    second = run['second']
    assert second['owed'] == [] and not second['quarantined']


@pytest.mark.parametrize('crash_at', _crash_cases(
    lambda path: _run_partial_bracket_fault_scenario(path, None, crash=True), 74))
def __test_a_crash_at_any_partial_bracket_store_write_restarts_to_a_settled_end__(
        tmp_path, crash_at):
    """The process dies at each write of the partial-bracket scenario in turn.

    The ``crash_at``-th write kills the process
    (:func:`_run_partial_bracket_fault_scenario` with ``crash``): its open
    transaction is lost and the next process restarts from the journal and
    the venue (the position the first process opened, its fill replayed).
    The plugin journals the entry's fill before its event and delivers it
    again after the restart (with ``journaled_before_restart`` when the dead
    process journaled it and the run has no receipt of it), and the
    restarted book holds it once.
    Whatever was in flight, the restart sends no exit's close twice (neither
    again under its client order id nor as a second close under a new one),
    settles a leg whose close the venue took from the plugin's journal row of
    that close, leaves no leg half-way (``triggering``, ``triggered_*``,
    ``cancel_tentative``) or differing from its row, owes no write and keeps
    the run going.
    """
    base = _run_partial_bracket_fault_scenario(tmp_path, None, crash=True)
    assert base['writes'] == 74 and not base['crashed']
    run = _run_partial_bracket_fault_scenario(tmp_path, crash_at, crash=True)
    assert run['crashed'] and run['raised'] == []
    if 'restart_size' in run:
        # The entry's fill delivered again is in the books once.
        assert run['restart_size'] == 2.0
    closed_exits = collections.Counter(
        pine_id.split('__', 2)[2].split('\0')[0] for pine_id in run['accepted_closes'])
    assert all(count == 1 for count in closed_exits.values()), closed_exits
    close_coids = run['calls']['close_coids']
    assert len(close_coids) == len(set(close_coids)), close_coids
    second = run['second']
    assert second['legs'] == second['leg_rows']
    assert not [leg for leg in second['legs'] if leg[1] in (
        _LEG_STATE_TRIGGERING, LEG_STATE_TRIGGERED_FAILED, LEG_STATE_TRIGGERED_UNKNOWN,
        LEG_STATE_CANCEL_TENTATIVE)]
    assert second['tentative'] == [] and second['owed'] == []
    assert not second['quarantined']


@pytest.mark.parametrize('close_journal,crash_at', [
    case for mode, writes in _ACKED_CLOSE_MODES.items() for case in _crash_cases(
        lambda path, journal=mode: _run_partial_bracket_fault_scenario(
            path, None, crash=True, close_journal=journal), writes, mode)
])
def __test_a_crash_at_any_write_around_an_acknowledged_partial_close_never_over_closes__(
        tmp_path, close_journal, crash_at):
    """The process dies at each write of a run whose TP close the venue acknowledged first.

    The venue acknowledges the first TP close it takes without executing it,
    and a bar later executes it in full, ends it with nothing filled, or ends
    it after executing 0.2 of 0.5 (:func:`_run_partial_bracket_fault_scenario`
    with ``crash``). Whatever was in flight when the process died, the
    restart settles the held leg from the plugin's journal: the venue
    executes no more of any exit than its quantity, no client order id goes
    out twice, no leg is left half-way or differing from its row, nothing is
    owed and the bot neither quarantines nor halts.
    """
    base = _run_partial_bracket_fault_scenario(
        tmp_path / 'base', None, crash=True, close_journal=close_journal)
    assert base['writes'] == _ACKED_CLOSE_MODES[close_journal] and not base['crashed']
    run = _run_partial_bracket_fault_scenario(
        tmp_path, crash_at, crash=True, close_journal=close_journal)
    assert run['crashed'] and run['raised'] == []
    executed = collections.defaultdict(float)
    for pine_id, qty in run['executed']:
        executed[pine_id.split('__', 2)[2].split('\0')[0]] += qty
    assert all(qty <= 0.5 + 1e-9 for qty in executed.values()), dict(executed)
    close_coids = run['calls']['close_coids']
    assert len(close_coids) == len(set(close_coids)), close_coids
    second = run['second']
    assert second['legs'] == second['leg_rows']
    assert not [leg for leg in second['legs'] if leg[1] in (
        _LEG_STATE_TRIGGERING, LEG_STATE_TRIGGERED_FAILED, LEG_STATE_TRIGGERED_UNKNOWN,
        LEG_STATE_CANCEL_TENTATIVE)]
    assert second['tentative'] == [] and second['owed'] == []
    assert not second['quarantined']


@pytest.mark.parametrize('crash_at', _crash_cases(
    lambda path: _run_netting_fault_scenario(path, None, crash=True), 68))
def __test_a_crash_at_any_netting_store_write_restarts_to_one_netted_side__(
        tmp_path, crash_at):
    """The first process of the netting scenario dies at each of its writes in turn.

    :func:`_run_netting_fault_scenario` with ``crash``: whatever was in flight
    (the netting record, a half planned, one close sent, its fill taken), the
    restarted process finishes the netting from the store and the venue's
    evidence: no close goes out twice, the venue ends on one side holding
    what the book holds, nothing is owed or left in flight, and the run goes
    on. A crash before the resting entry was placed restarts with the long 2
    alone; once its fill reached the journal, the restart ends at the one-way
    net of 1.
    """
    base = _run_netting_fault_scenario(tmp_path, None, crash=True)
    assert base['first_writes'] == 68 and not base['crashed']
    run = _run_netting_fault_scenario(tmp_path, crash_at, crash=True)
    assert run['crashed'] and run['raised'] == []
    sends = [coid for coid, _leg_id, _volume in run['sent_closes']]
    assert len(sends) == len(set(sends)), sends
    second = run['second']
    assert second['owed'] == [] and not second['nettings']
    assert not second['quarantined']
    assert second['legs'] in ([('70', 'buy', 1.0)], [('70', 'buy', 2.0)]), second['legs']
    assert second['size'] == sum(qty for _leg_id, _side, qty in second['legs'])
