"""
Protection level guard and the external-intervention report

Behavior tests for the protection level guard
(:mod:`pynecore.core.broker.protection_guard`) and the plugin-side
:meth:`BrokerPlugin.report_external_intervention` it reports through.
"""
import dataclasses
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from pynecore.core.broker.exceptions import UnexpectedCancelError
from pynecore.core.broker.models import QuarantineKind
from pynecore.core.broker.protection_guard import (
    POSITION_PROTECTION_LEVELS_EXTRA,
    PROTECTION_LEVELS_EXTRA,
    ProtectionLevelGuard,
    ProtectionLevels,
    rebaseline_after_resume,
)
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import BrokerStore, RunContext
from pynecore.core.plugin.broker import BrokerPlugin

TICK = 0.01


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _guard(store_ctx: RunContext | None = None):
    reports: list[tuple[str, dict]] = []
    clock = _Clock()
    guard = ProtectionLevelGuard(
        lambda reason, context: reports.append((reason, context)),
        store_ctx=store_ctx, clock=clock,
    )
    return guard, reports, clock


def _open_run(store: BrokerStore) -> RunContext:
    return store.open_run(
        RunIdentity(strategy_id="t161", symbol="BTCUSDT", timeframe="60",
                    account_id="testbroker-demo", label=None),
        script_source="src", script_path="t161.py",
    )


def _seed_row(ctx: RunContext, coid: str) -> None:
    ctx.upsert_order(coid, symbol="BTCUSDT", side="sell", qty=1.0,
                     state="confirmed", extras={})


def _place(guard, key: str, levels: ProtectionLevels, **kw) -> None:
    guard.expect(key, levels, **kw)
    guard.settle(key, levels)


BRACKET = ProtectionLevels(stop=95.0, limit=110.0)


def __test_own_levels_never_report__():
    """The bot's own levels, within a tick, are never reported however often observed."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", BRACKET)
    for _ in range(3):
        assert not guard.observe("p1", ProtectionLevels(stop=95.004, limit=110.0), tick=TICK)
    assert reports == []


def __test_a_moved_stop_reports_after_two_polls__():
    """A moved stop is reported on the second matching poll, once per key, with both level sets."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", BRACKET)
    moved = ProtectionLevels(stop=97.0, limit=110.0)
    assert not guard.observe("p1", moved, tick=TICK)
    assert guard.observe("p1", moved, tick=TICK)
    assert len(reports) == 1
    reason, context = reports[0]
    assert "p1" in reason
    assert context['expected'] == BRACKET.as_list()
    assert context['observed'] == moved.as_list()
    # Reported once per key.
    assert not guard.observe("p1", moved, tick=TICK)
    assert len(reports) == 1


def __test_a_push_reports_at_once_and_a_removed_level_counts__():
    """A pushed snapshot reports at once, and a level that disappeared counts as a change."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", BRACKET)
    assert guard.observe("p1", ProtectionLevels(stop=None, limit=110.0),
                         tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_two_different_mismatches_do_not_confirm_each_other__():
    """Only two polls showing the same foreign levels confirm a change, not two different ones."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", BRACKET)
    assert not guard.observe("p1", ProtectionLevels(stop=97.0, limit=110.0), tick=TICK)
    assert not guard.observe("p1", ProtectionLevels(stop=98.0, limit=110.0), tick=TICK)
    assert guard.observe("p1", ProtectionLevels(stop=98.0, limit=110.0), tick=TICK)
    assert len(reports) == 1


def __test_an_own_write_in_flight_and_an_older_snapshot_are_not_judged__():
    """Nothing is judged while an own write is in flight or from a read started before it."""
    guard, reports, clock = _guard()
    _place(guard, "p1", BRACKET)
    clock.now = 1_010.0
    read_started = clock.now
    clock.now = 1_011.0
    amended = ProtectionLevels(stop=97.0, limit=110.0)
    guard.expect("p1", amended)
    # In flight: nothing is judged, not even the old level.
    for _ in range(3):
        assert not guard.observe("p1", ProtectionLevels(stop=99.0, limit=110.0), tick=TICK)
    guard.settle("p1", amended)
    # A snapshot whose read started before the write is stale.
    for _ in range(3):
        assert not guard.observe("p1", BRACKET, tick=TICK, read_started_at=read_started)
    assert reports == []


def __test_a_late_push_of_the_previous_own_level_is_accepted__():
    """A late push of the previous own level is accepted until the venue shows the new one."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", BRACKET)
    amended = ProtectionLevels(stop=97.0, limit=110.0)
    _place(guard, "p1", amended)
    # The venue's push for the earlier level arrives after the amend's ACK.
    assert not guard.observe("p1", BRACKET, tick=TICK, immediate=True)
    # Once the venue shows the new level, the old one is no longer accepted.
    assert not guard.observe("p1", amended, tick=TICK)
    assert guard.observe("p1", BRACKET, tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_returning_to_an_earlier_own_level_retires_the_one_between__():
    """Writing an earlier own level again retires the level written in between."""
    guard, reports, _clock = _guard()
    amended = ProtectionLevels(stop=97.0, limit=110.0)
    _place(guard, "p1", BRACKET)
    _place(guard, "p1", amended)
    _place(guard, "p1", BRACKET)
    assert not guard.observe("p1", BRACKET, tick=TICK, immediate=True)
    assert guard.observe("p1", amended, tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_an_unknown_write_stays_acceptable_until_the_venue_decides__():
    """A push never resolves an unknown write: it may predate a late landing."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", BRACKET)
    guard.expect("p1", ProtectionLevels(stop=97.0, limit=110.0))
    guard.settle("p1", None)
    for _ in range(3):
        assert not guard.observe("p1", BRACKET, tick=TICK)
    assert not guard.observe("p1", ProtectionLevels(stop=97.0, limit=110.0),
                             tick=TICK, immediate=True)
    assert reports == []


def __test_a_refused_write_stops_being_acceptable_at_once__():
    """A level the venue refused is foreign at once if it later shows up on the venue."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", BRACKET)
    refused = ProtectionLevels(stop=97.0, limit=110.0)
    guard.expect("p1", refused)
    guard.settle("p1", None, rejected=refused)
    assert not guard.observe("p1", BRACKET, tick=TICK, immediate=True)
    # Someone else moves the stop to the very level the venue refused.
    assert guard.observe("p1", refused, tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_a_refused_first_write_leaves_the_key_unguarded__():
    """A refused first write leaves the key unknown, so nothing is judged for it."""
    guard, reports, _clock = _guard()
    guard.expect("p1", BRACKET)
    guard.settle("p1", None, rejected=BRACKET)
    assert not guard.known("p1")
    assert not guard.observe("p1", ProtectionLevels(stop=90.0), tick=TICK, immediate=True)
    assert reports == []


def __test_snapshots_without_an_unknown_write_retire_it__():
    """Two fresh snapshots of the confirmed level: the unknown write did not land."""
    guard, reports, clock = _guard()
    _place(guard, "p1", BRACKET)
    unknown = ProtectionLevels(stop=97.0, limit=110.0)
    guard.expect("p1", unknown)
    guard.settle("p1", None)
    clock.now += 1.0
    assert not guard.observe("p1", BRACKET, tick=TICK, read_started_at=clock.now)
    assert not guard.observe("p1", BRACKET, tick=TICK, read_started_at=clock.now)
    # A later manual move to that level is someone else's.
    assert not guard.observe("p1", unknown, tick=TICK, read_started_at=clock.now)
    assert guard.observe("p1", unknown, tick=TICK, read_started_at=clock.now)
    assert len(reports) == 1


def __test_an_unknown_write_seen_on_the_venue_landed__():
    """An unknown-outcome write the venue then shows has landed; the level it replaced retires."""
    guard, reports, clock = _guard()
    _place(guard, "p1", BRACKET)
    landed = ProtectionLevels(stop=97.0, limit=110.0)
    guard.expect("p1", landed)
    guard.settle("p1", None)
    clock.now += 1.0
    assert not guard.observe("p1", landed, tick=TICK, read_started_at=clock.now)
    # The level it replaced is history now.
    assert guard.observe("p1", BRACKET, tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_a_late_answer_to_an_older_write_never_outranks_a_newer_one__():
    """Overlapping writes answered out of order keep their write order."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", BRACKET)
    first = ProtectionLevels(stop=97.0, limit=110.0)
    second = ProtectionLevels(stop=99.0, limit=110.0)
    guard.expect("p1", first)
    guard.expect("p1", second)
    guard.settle("p1", second)
    guard.settle("p1", first)
    # The venue's delayed push for the first write, then the second as polled.
    assert not guard.observe("p1", first, tick=TICK, immediate=True)
    for _ in range(3):
        assert not guard.observe("p1", second, tick=TICK)
    assert reports == []


def _settle_overlapping_repeat(guard, first, second) -> None:
    """Writes first, second, first again; answered first, second, a refusal of first.

    Without write ids the answers cannot say which write of ``first`` landed
    and which was refused: the venue may end up carrying either level.
    """
    _place(guard, "p1", BRACKET)
    guard.expect("p1", first)
    guard.expect("p1", second)
    guard.expect("p1", first)
    guard.settle("p1", first)
    guard.settle("p1", second)
    guard.settle("p1", None, rejected=first)


def __test_an_ambiguous_repeat_where_the_earlier_write_landed_never_reports__():
    """The earlier write of ``first`` landed, then ``second``: the venue carries ``second``."""
    guard, reports, clock = _guard()
    first = ProtectionLevels(stop=97.0, limit=110.0)
    second = ProtectionLevels(stop=99.0, limit=110.0)
    _settle_overlapping_repeat(guard, first, second)
    # The venue's delayed push for the earlier write, then ``second`` as polled.
    assert not guard.observe("p1", first, tick=TICK, immediate=True)
    clock.now += 1.0
    for _ in range(3):
        assert not guard.observe("p1", second, tick=TICK, read_started_at=clock.now)
    assert reports == []
    # Fresh snapshots of ``second`` decided it: ``first`` is no longer the bot's.
    assert guard.observe("p1", first, tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_an_ambiguous_repeat_where_the_later_write_landed_never_reports__():
    """An ambiguous repeated level whose later write landed is never reported.

    The earlier write of ``first`` was refused, the later one landed after ``second``: the
    venue carries ``first``.
    """
    guard, reports, clock = _guard()
    first = ProtectionLevels(stop=97.0, limit=110.0)
    second = ProtectionLevels(stop=99.0, limit=110.0)
    _settle_overlapping_repeat(guard, first, second)
    # The venue's delayed push for ``second``, then ``first`` as polled.
    assert not guard.observe("p1", second, tick=TICK, immediate=True)
    clock.now += 1.0
    for _ in range(3):
        assert not guard.observe("p1", first, tick=TICK, read_started_at=clock.now)
    assert reports == []
    # The venue carried the later ``first``: ``second`` is history.
    assert guard.observe("p1", second, tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_repeated_echoes_of_an_ambiguous_level_resolve_only_one_write__():
    """Repeated echoes of an ambiguous level resolve only one write.

    The earlier write of ``first`` landed, then ``second``: the venue pushes the earlier
    write twice. Repeated views of one level prove one write, so the later, refused write of
    ``first`` never retires ``second``.
    """
    guard, reports, clock = _guard()
    first = ProtectionLevels(stop=97.0, limit=110.0)
    second = ProtectionLevels(stop=99.0, limit=110.0)
    _settle_overlapping_repeat(guard, first, second)
    assert not guard.observe("p1", first, tick=TICK, immediate=True)
    assert not guard.observe("p1", first, tick=TICK, immediate=True)
    clock.now += 1.0
    for _ in range(3):
        assert not guard.observe("p1", second, tick=TICK, read_started_at=clock.now)
    assert reports == []
    # Fresh snapshots of ``second`` decided it: ``first`` is no longer the bot's.
    assert guard.observe("p1", first, tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_fresh_snapshots_of_an_ambiguous_repeat_retire_the_level_between__():
    """Fresh snapshots of an ambiguous repeat retire the level written in between.

    The earlier write of ``first`` was refused, the later one landed after ``second``, and
    only fresh snapshots of ``first`` follow: they settle the venue on the later ``first``,
    so a manual move back to ``second`` reports.
    """
    guard, reports, clock = _guard()
    first = ProtectionLevels(stop=97.0, limit=110.0)
    second = ProtectionLevels(stop=99.0, limit=110.0)
    _settle_overlapping_repeat(guard, first, second)
    clock.now += 1.0
    for _ in range(3):
        assert not guard.observe("p1", first, tick=TICK, read_started_at=clock.now)
    assert reports == []
    assert not guard.observe("p1", second, tick=TICK, read_started_at=clock.now)
    assert guard.observe("p1", second, tick=TICK, read_started_at=clock.now)
    assert len(reports) == 1


def __test_a_refused_revert_keeps_the_landed_write_of_that_level__():
    """A refused revert keeps the landed earlier write of that level as the bot's.

    Refusing a revert to an earlier level retires only the refused write: the earlier write
    of that level landed and its late push is still the bot's.
    """
    guard, reports, _clock = _guard()
    first = ProtectionLevels(stop=97.0, limit=110.0)
    second = ProtectionLevels(stop=99.0, limit=110.0)
    _place(guard, "p1", first)
    _place(guard, "p1", second)
    guard.expect("p1", first)
    guard.settle("p1", None, rejected=first)
    # The venue's delayed push for the first, landed write.
    assert not guard.observe("p1", first, tick=TICK, immediate=True)
    for _ in range(3):
        assert not guard.observe("p1", second, tick=TICK)
    assert reports == []
    # The venue carried the second write: the first one is history.
    assert guard.observe("p1", first, tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_settle_by_write_id_closes_exactly_that_write__():
    """Settling by write id closes exactly that write, so the last landed write is current."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", BRACKET)
    first = ProtectionLevels(stop=97.0, limit=110.0)
    second = ProtectionLevels(stop=99.0, limit=110.0)
    early = guard.expect("p1", first)
    guard.expect("p1", second)
    late = guard.expect("p1", first)
    guard.settle("p1", None, rejected=first, write=early)
    guard.settle("p1", second)
    guard.settle("p1", first, write=late)
    # The later write of 97 landed last: the venue carries it, 99 is history.
    assert not guard.observe("p1", first, tick=TICK)
    assert guard.observe("p1", second, tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_unknown_writes_survive_a_restart__(tmp_path: Path):
    """An unknown-outcome write is persisted and still accepted, then settled, after a restart."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        guard, _reports, _clock = _guard(ctx)
        _place(guard, "p1", BRACKET, row_coid="leg-1")
        unknown = ProtectionLevels(stop=97.0, limit=110.0)
        guard.expect("p1", unknown)
        guard.settle("p1", None)

        restarted, reports, clock = _guard(ctx)
        clock.now += 5.0
        assert not restarted.observe("p1", BRACKET, tick=TICK, read_started_at=clock.now)
        assert not restarted.observe("p1", BRACKET, tick=TICK, read_started_at=clock.now)
        assert restarted.observe("p1", unknown, tick=TICK, immediate=True)
        assert len(reports) == 1


def __test_a_trailing_stop_is_judged_by_flag_distance_and_take_profit__():
    """A trailing stop is judged by its flag, distance and take profit, not its moving stop."""
    guard, reports, _clock = _guard()
    trail = ProtectionLevels(stop=95.0, limit=110.0, trailing=True, trail_distance=5.0)
    _place(guard, "p1", trail)
    # The venue moves the stop by itself.
    assert not guard.observe("p1", ProtectionLevels(stop=99.0, limit=110.0, trailing=True,
                                                    trail_distance=5.0), tick=TICK, immediate=True)
    assert not guard.observe("p1", ProtectionLevels(stop=None, limit=110.0, trailing=True,
                                                    trail_distance=None), tick=TICK, immediate=True)
    assert reports == []
    assert guard.observe("p1", ProtectionLevels(stop=99.0, limit=110.0, trailing=False),
                         tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_a_changed_trail_distance_reports__():
    """A changed trailing distance is reported as an external change."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", ProtectionLevels(limit=110.0, trailing=True,
                                                      trail_distance=5.0))
    assert guard.observe("p1", ProtectionLevels(limit=110.0, trailing=True, trail_distance=8.0),
                         tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_an_unknown_key_is_never_judged__():
    """A key the guard never saw a write for is never judged."""
    guard, reports, _clock = _guard()
    assert not guard.observe("nope", BRACKET, tick=TICK, immediate=True)
    assert reports == []


def __test_levels_survive_a_restart_and_forget_clears_them__(tmp_path: Path):
    """Guarded levels are persisted on the row, judged after a restart, and removed by forget."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        guard, _reports, _clock = _guard(ctx)
        _place(guard, "p1", BRACKET, row_coid="leg-1")
        row = ctx.get_order("leg-1")
        assert row is not None and row.extras[PROTECTION_LEVELS_EXTRA]['key'] == "p1"

        restarted, reports, _clock = _guard(ctx)
        assert restarted.known("p1")
        moved = ProtectionLevels(stop=97.0, limit=110.0)
        assert not restarted.observe("p1", BRACKET, tick=TICK, immediate=True)
        assert restarted.observe("p1", moved, tick=TICK, immediate=True)
        assert len(reports) == 1

        restarted.forget("p1")
        row = ctx.get_order("leg-1")
        assert row is not None and PROTECTION_LEVELS_EXTRA not in row.extras


def __test_moving_a_key_to_another_row_drops_the_old_copy__(tmp_path: Path):
    """Placing a key on another row moves its persisted levels and drops the old copy."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        _seed_row(ctx, "leg-2")
        guard, _reports, _clock = _guard(ctx)
        _place(guard, "p1", BRACKET, row_coid="leg-1")
        _place(guard, "p1", BRACKET, row_coid="leg-2")
        old = ctx.get_order("leg-1")
        new = ctx.get_order("leg-2")
        assert old is not None and PROTECTION_LEVELS_EXTRA not in old.extras
        assert new is not None and new.extras[PROTECTION_LEVELS_EXTRA]['key'] == "p1"


def __test_an_order_record_and_a_position_record_share_a_row__(tmp_path: Path):
    """A resting entry keeps its own levels beside the position protection homed on it."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "entry-1")

        def position_scoped(key: str) -> bool:
            return key.startswith("position:")

        def scoped_guard():
            reports: list[tuple[str, dict]] = []
            guard = ProtectionLevelGuard(
                lambda reason, context: reports.append((reason, context)),
                store_ctx=ctx, clock=_Clock(), position_scoped=position_scoped,
            )
            return guard, reports

        guard, _reports = scoped_guard()
        limit = ProtectionLevels(limit=99.0)
        _place(guard, "entry-1", limit, row_coid="entry-1")
        _place(guard, "position:1", BRACKET, row_coid="entry-1")
        row = ctx.get_order("entry-1")
        assert row is not None
        assert row.extras[PROTECTION_LEVELS_EXTRA]['key'] == "entry-1"
        assert row.extras[POSITION_PROTECTION_LEVELS_EXTRA]['key'] == "position:1"

        # Both survive a restart, each judged against its own levels.
        restarted, reports = scoped_guard()
        assert restarted.known("entry-1") and restarted.known("position:1")
        assert restarted.observe("position:1", ProtectionLevels(stop=97.0, limit=110.0),
                                 tick=TICK, immediate=True)
        assert restarted.observe("entry-1", ProtectionLevels(limit=98.0),
                                 tick=TICK, immediate=True)
        assert [context['protection_key'] for _, context in reports] == [
            "position:1", "entry-1"]

        # Forgetting the order's record leaves the position's in place.
        restarted.forget("entry-1")
        row = ctx.get_order("entry-1")
        assert row is not None and PROTECTION_LEVELS_EXTRA not in row.extras
        assert row.extras[POSITION_PROTECTION_LEVELS_EXTRA]['key'] == "position:1"
        assert scoped_guard()[0].known("position:1")

        # A resume voids the position record too.
        rebaseline_after_resume(ctx)
        row = ctx.get_order("entry-1")
        assert row is not None
        saved = row.extras[POSITION_PROTECTION_LEVELS_EXTRA]
        assert saved['writes'] == [] and saved['rebaseline'] is True


def __test_adopt_replaces_the_accepted_levels__():
    """Adopting levels replaces the accepted ones, so the earlier levels become foreign."""
    guard, reports, _clock = _guard()
    _place(guard, "p1", BRACKET)
    resized = ProtectionLevels(stop=96.0, limit=None)
    guard.adopt("p1", resized)
    assert not guard.observe("p1", resized, tick=TICK, immediate=True)
    assert guard.observe("p1", BRACKET, tick=TICK, immediate=True)
    assert len(reports) == 1


def __test_a_resume_adopts_the_venue_view_as_the_new_baseline__(tmp_path: Path):
    """After an operator resume the operator's levels are accepted, not re-reported."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        guard, _reports, _clock = _guard(ctx)
        _place(guard, "p1", BRACKET, row_coid="leg-1")

        rebaseline_after_resume(ctx)
        restarted, reports, _clock = _guard(ctx)
        operator_levels = ProtectionLevels(stop=90.0, limit=None)
        assert not restarted.observe("p1", operator_levels, tick=TICK, immediate=True)
        assert not restarted.observe("p1", operator_levels, tick=TICK, immediate=True)
        assert reports == []
        # A later edit is judged against the adopted baseline.
        assert restarted.observe("p1", ProtectionLevels(stop=93.0, limit=None),
                                 tick=TICK, immediate=True)
        assert len(reports) == 1


OPERATOR = ProtectionLevels(stop=90.0, limit=None)


def _resumed_guard(tmp_path: Path, store: BrokerStore):
    """A guard over a row whose pre-resume levels were rebaselined, in a 'new process'."""
    ctx = _open_run(store)
    _seed_row(ctx, "leg-1")
    guard, _reports, _clock = _guard(ctx)
    _place(guard, "p1", BRACKET, row_coid="leg-1")
    rebaseline_after_resume(ctx)
    restarted, reports, clock = _guard(ctx)
    return ctx, restarted, reports, clock


def __test_a_resume_voids_the_persisted_pre_resume_writes__(tmp_path: Path):
    """An operator resume clears the persisted writes and marks the key for a rebaseline."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx, _guard_after, _reports, _clock = _resumed_guard(tmp_path, store)
        row = ctx.get_order("leg-1")
        assert row is not None
        saved = (row.extras or {})[PROTECTION_LEVELS_EXTRA]
        assert saved['writes'] == [] and saved['confirmed'] is None
        assert saved['unresolved'] == [] and saved['rebaseline'] is True


def __test_a_refused_re_assert_after_a_resume_keeps_the_operator_levels__(tmp_path: Path):
    """The bot re-asserts its own levels after the resume; the venue refuses it."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        _ctx, guard, reports, clock = _resumed_guard(tmp_path, store)
        write = guard.expect("p1", BRACKET)
        guard.settle("p1", None, rejected=BRACKET, write=write)
        assert guard.known("p1"), "the key stays guarded: the venue carries the operator's levels"
        clock.now += 1.0
        for _ in range(3):
            assert not guard.observe("p1", OPERATOR, tick=TICK, read_started_at=clock.now)
        assert reports == []
        # Once the operator's levels are the baseline, a further edit reports.
        moved = ProtectionLevels(stop=93.0, limit=None)
        assert not guard.observe("p1", moved, tick=TICK, read_started_at=clock.now)
        assert guard.observe("p1", moved, tick=TICK, read_started_at=clock.now)
        assert len(reports) == 1


def __test_an_unknown_re_assert_after_a_resume_never_reports_the_operator_levels__(
        tmp_path: Path):
    """After a resume, an unknown-outcome re-assert never reports the operator's levels."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        _ctx, guard, reports, clock = _resumed_guard(tmp_path, store)
        guard.expect("p1", BRACKET)
        guard.settle("p1", None)
        clock.now += 1.0
        for _ in range(4):
            assert not guard.observe("p1", OPERATOR, tick=TICK, read_started_at=clock.now)
        assert reports == []


def __test_a_confirmed_re_assert_after_a_resume_is_accepted_with_a_stale_push__(
        tmp_path: Path):
    """After a resume a stale operator push is accepted until the venue shows the re-assert."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        _ctx, guard, reports, clock = _resumed_guard(tmp_path, store)
        _place(guard, "p1", BRACKET)
        # A late push of the operator's levels, then the venue carrying the re-assert.
        assert not guard.observe("p1", OPERATOR, tick=TICK, immediate=True)
        clock.now += 1.0
        for _ in range(3):
            assert not guard.observe("p1", BRACKET, tick=TICK, read_started_at=clock.now)
        assert reports == []
        # The venue carries the bot's levels again: the operator's are history.
        assert guard.observe("p1", OPERATOR, tick=TICK, immediate=True)
        assert len(reports) == 1


def __test_an_edit_after_a_confirmed_re_assert_is_reported__(tmp_path: Path):
    """The venue took the bot's re-assert: a later edit is not the operator's baseline."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        _ctx, guard, reports, clock = _resumed_guard(tmp_path, store)
        _place(guard, "p1", BRACKET)
        moved = ProtectionLevels(stop=93.0, limit=110.0)
        # A push may still predate the re-assert: not judged until a snapshot decides.
        assert not guard.observe("p1", moved, tick=TICK, immediate=True)
        clock.now += 1.0
        assert not guard.observe("p1", moved, tick=TICK, read_started_at=clock.now)
        assert guard.observe("p1", moved, tick=TICK, read_started_at=clock.now)
        assert len(reports) == 1
        assert reports[0][1]['expected'] == BRACKET.as_list()


def __test_a_confirmed_re_assert_survives_a_restart__(tmp_path: Path):
    """The rebaseline the confirmed re-assert ended stays ended in the next process."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx, guard, _reports, _clock = _resumed_guard(tmp_path, store)
        _place(guard, "p1", BRACKET)
        restarted, reports, clock = _guard(ctx)
        moved = ProtectionLevels(stop=93.0, limit=110.0)
        clock.now += 1.0
        assert not restarted.observe("p1", moved, tick=TICK, read_started_at=clock.now)
        assert restarted.observe("p1", moved, tick=TICK, read_started_at=clock.now)
        assert len(reports) == 1


def __test_an_unseen_confirmed_re_assert_survives_a_restart__(tmp_path: Path):
    """A restart before any view showed the re-assert keeps a late push unjudged."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx, guard, _reports, _clock = _resumed_guard(tmp_path, store)
        _place(guard, "p1", BRACKET)
        restarted, reports, clock = _guard(ctx)
        # Pushes of the operator's levels may predate the re-assert.
        assert not restarted.observe("p1", OPERATOR, tick=TICK)
        assert not restarted.observe("p1", OPERATOR, tick=TICK)
        assert reports == []
        # A snapshot read after the write decides.
        clock.now += 1.0
        assert not restarted.observe("p1", OPERATOR, tick=TICK, read_started_at=clock.now)
        assert restarted.observe("p1", OPERATOR, tick=TICK, read_started_at=clock.now)
        assert len(reports) == 1

    # Once a view showed the re-assert, a restart judges a push again.
    with BrokerStore(tmp_path / "broker-seen.sqlite", plugin_name="testbroker") as store:
        ctx, guard, _reports, _clock = _resumed_guard(tmp_path, store)
        _place(guard, "p1", BRACKET)
        assert not guard.observe("p1", BRACKET, tick=TICK)
        restarted, reports, _clock = _guard(ctx)
        assert not restarted.observe("p1", OPERATOR, tick=TICK)
        assert restarted.observe("p1", OPERATOR, tick=TICK)
        assert len(reports) == 1


def __test_a_view_older_than_the_first_write_precedes_it__(tmp_path: Path):
    """The venue's state before the bot's first write of a key stays the bot's own."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        guard, reports, _clock = _guard(ctx)
        _place(guard, "p1", BRACKET, row_coid="leg-1")
        bare = ProtectionLevels()
        assert guard.precede("p1", bare, tick=TICK)
        assert not guard.precede("p1", BRACKET, tick=TICK), "a recorded write explains it"
        assert not guard.precede("p2", bare, tick=TICK), "an unknown key"
        # Persisted with the writes: a restarted guard accepts it too.
        restarted, reports, _clock = _guard(ctx)
        for _ in range(3):
            assert not restarted.observe("p1", bare, tick=TICK)
        assert reports == []
        # Once the venue is seen carrying the bot's write, the older state is history.
        assert not restarted.observe("p1", BRACKET, tick=TICK)
        assert not restarted.observe("p1", bare, tick=TICK)
        assert restarted.observe("p1", bare, tick=TICK)
        assert len(reports) == 1
        assert reports[0][1]['expected'] == BRACKET.as_list()


def __test_a_guard_of_the_stopped_process_cannot_undo_a_later_rebaseline__(tmp_path: Path):
    """The resume is applied by the new process: whatever the old guard persisted is voided."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        old_guard, _reports, _clock = _guard(ctx)
        _place(old_guard, "p1", BRACKET, row_coid="leg-1")
        # The stopping process keeps writing its own levels...
        _place(old_guard, "p1", ProtectionLevels(stop=96.0, limit=110.0))
        # ...then the new process applies the resume before its plugin uses the guard.
        rebaseline_after_resume(ctx)
        new_guard, reports, _clock = _guard(ctx)
        assert not new_guard.observe("p1", OPERATOR, tick=TICK, immediate=True)
        assert reports == []


# === BrokerPlugin.report_external_intervention =============================

def _plugin(policy: str, sink=None, store_ctx=None):
    return SimpleNamespace(on_unexpected_cancel=policy, quarantine_sink=sink,
                           store_ctx=store_ctx)


def __test_report_external_intervention_quarantines_under_stop__():
    """Under the stop policy a reported intervention latches an external-intervention quarantine."""
    latched: list = []
    plugin = _plugin(
        'stop', lambda reason, context, *, kind: latched.append((reason, context, kind)))
    BrokerPlugin.report_external_intervention(  # type: ignore[arg-type]
        plugin, "SL moved", {'protection_key': 'p1'})
    assert len(latched) == 1
    reason, context, kind = latched[0]
    assert reason == "SL moved"
    assert context == {'protection_key': 'p1', 'policy': 'stop'}
    assert kind is QuarantineKind.EXTERNAL_INTERVENTION


def __test_report_external_intervention_raises_the_signal_without_a_sink_or_policy__():
    """Without a working sink, or under an unknown policy, the report raises the signal.

    Fail-closed: ``stop`` without a working sink, and an unknown policy value, raise the
    signal the engine latches the quarantine on.
    """
    with pytest.raises(UnexpectedCancelError):
        BrokerPlugin.report_external_intervention(  # type: ignore[arg-type]
            _plugin('stop'), "SL moved")
    with pytest.raises(UnexpectedCancelError):
        BrokerPlugin.report_external_intervention(  # type: ignore[arg-type]
            _plugin('halt', lambda *a, **k: None), "SL moved")


def __test_report_external_intervention_only_audits_under_ignore__(tmp_path: Path):
    """Under the ignore policy a reported intervention is only audited, nothing is latched."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        latched: list = []
        plugin = _plugin('ignore', lambda *a, **k: latched.append(a), ctx)
        BrokerPlugin.report_external_intervention(  # type: ignore[arg-type]
            plugin, "SL moved", client_order_id="leg-1")
        assert latched == []
        kinds = [r['kind'] for r in ctx._store._conn.execute(  # type: ignore[attr-defined]
            "SELECT kind FROM events WHERE run_instance_id = ?",
            (ctx.run_instance_id,)).fetchall()]
        assert 'external_intervention_ignored' in kinds


def __test_a_change_dated_before_the_operator_resume_is_accepted__(tmp_path: Path):
    """The operator accepted the venue as it stood: no new quarantine for older changes."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        latched: list = []
        plugin = _plugin('stop', lambda reason, context, *, kind: latched.append(reason), ctx)
        plugin.operator_resume_ts_ms = 1_700_000_000_000

        BrokerPlugin.report_external_intervention(  # type: ignore[arg-type]
            plugin, "position closed by hand", {'deal_id': 'd1'}, client_order_id="row-1",
            changed_at_ms=1_699_999_999_000)
        assert latched == []
        payloads = [p for _k, _c, _x, p in ctx.iter_events_by_kind_for_run_id(
            'external_intervention_accepted_by_resume')]
        assert payloads == [{'reason': "position closed by hand",
                             'changed_at_ms': 1_699_999_999_000,
                             'resume_ts_ms': 1_700_000_000_000,
                             'context': {'deal_id': 'd1'}}]

        BrokerPlugin.report_external_intervention(  # type: ignore[arg-type]
            plugin, "position closed by hand", {'deal_id': 'd2'},
            changed_at_ms=1_700_000_001_000)
        assert latched == ["position closed by hand"], "a later change is judged as usual"

        plugin.operator_resume_ts_ms = None
        BrokerPlugin.report_external_intervention(  # type: ignore[arg-type]
            plugin, "stop moved", changed_at_ms=1_600_000_000_000)
        assert len(latched) == 2, "without a resume the time changes nothing"


def __test_the_engine_exposes_the_resume_it_applied__(tmp_path: Path):
    """A restarted engine exposes the applied resume's timestamp and does not block venue writes."""
    from pynecore.core.broker.models import ExchangeCapabilities
    from pynecore.core.broker.position import BrokerPosition
    from pynecore.core.broker.sync_engine import OrderSyncEngine

    def _engine(ctx: RunContext) -> OrderSyncEngine:
        broker = SimpleNamespace(client_order_id_max_len=30, on_unexpected_cancel='stop',
                                 get_capabilities=ExchangeCapabilities)
        return OrderSyncEngine(broker=broker, position=BrokerPosition(),  # type: ignore[arg-type]
                               symbol="BTCUSDT", run_tag=ctx.run_tag, store_ctx=ctx)

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        engine = _engine(ctx)
        assert engine.operator_resume_ts_ms is None
        engine.record_quarantine("SL moved", kind=QuarantineKind.EXTERNAL_INTERVENTION)
        assert engine.quarantine_id is not None
        store.request_quarantine_resume(ctx.run_id, engine.quarantine_id)
        ctx.close()

        resumed = _open_run(store)
        engine = _engine(resumed)
        assert engine.operator_resume_ts_ms is not None
        assert not engine.venue_writes_blocked
        payload = next(p for _k, _c, _x, p in resumed.iter_events_by_kind_for_run_id(
            'quarantine_resumed'))
        assert payload['resume_ts_ms'] == engine.operator_resume_ts_ms
        resumed.close()


def _fail_once(monkeypatch, target, name: str) -> list[int]:
    """Make ``target.name`` raise a storage error on its next call only."""
    original = getattr(target, name)
    calls = [0]

    def failing(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 1:
            raise sqlite3.OperationalError("disk I/O error")
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, failing)
    return calls


def _record(guard, key: str) -> dict | None:
    entry = guard._entries.get(key)
    return dataclasses.asdict(entry) if entry is not None else None


def __test_a_failed_expect_write_leaves_the_guard_unchanged__(tmp_path: Path, monkeypatch):
    """A failed write of an expected level leaves the guard and the stored record unchanged."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        guard, _reports, _clock = _guard(ctx)
        _place(guard, "p1", BRACKET, row_coid="leg-1")
        before = _record(guard, "p1")
        persisted = ctx.get_order("leg-1").extras[PROTECTION_LEVELS_EXTRA]
        _fail_once(monkeypatch, ctx, "upsert_order")
        moved = ProtectionLevels(stop=97.0, limit=110.0)
        with pytest.raises(sqlite3.OperationalError):
            guard.expect("p1", moved)
        assert _record(guard, "p1") == before
        assert ctx.get_order("leg-1").extras[PROTECTION_LEVELS_EXTRA] == persisted

        gen = guard.expect("p1", moved)
        guard.settle("p1", moved, write=gen)
        assert not guard.observe("p1", moved, tick=TICK, immediate=True)
        restarted, reports, _clock = _guard(ctx)
        assert not restarted.observe("p1", moved, tick=TICK, immediate=True)
        assert reports == []


def __test_a_failed_first_expect_write_leaves_the_key_unknown__(tmp_path: Path, monkeypatch):
    """A failed first write of an expected level leaves the key unknown until a retry lands."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        guard, _reports, _clock = _guard(ctx)
        _fail_once(monkeypatch, ctx, "upsert_order")
        with pytest.raises(sqlite3.OperationalError):
            guard.expect("p1", BRACKET, row_coid="leg-1")
        assert not guard.known("p1")
        _place(guard, "p1", BRACKET, row_coid="leg-1")
        assert ctx.get_order("leg-1").extras[PROTECTION_LEVELS_EXTRA]['key'] == "p1"


def __test_a_failed_settle_write_holds_the_answer_and_lands_on_the_next_use__(
        tmp_path: Path, monkeypatch):
    """A settle whose write fails still closes the write: observations resume at once."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        guard, reports, clock = _guard(ctx)
        _place(guard, "p1", BRACKET, row_coid="leg-1")
        moved = ProtectionLevels(stop=97.0, limit=110.0)
        gen = guard.expect("p1", moved)
        _fail_once(monkeypatch, ctx, "upsert_order")
        guard.settle("p1", moved, write=gen)
        assert guard._entries["p1"].in_flight == 0
        assert guard._entries["p1"].confirmed == gen
        assert ctx.get_order("leg-1").extras[PROTECTION_LEVELS_EXTRA]['confirmed'] != gen

        # The next use lands the owed record, and a newer write settles as usual.
        newer = ProtectionLevels(stop=96.0, limit=110.0)
        newer_gen = guard.expect("p1", newer)
        assert ctx.get_order("leg-1").extras[PROTECTION_LEVELS_EXTRA]['unresolved'] == [newer_gen]
        guard.settle("p1", newer, write=newer_gen)
        assert guard._entries["p1"].in_flight == 0
        assert ctx.get_order("leg-1").extras[PROTECTION_LEVELS_EXTRA]['confirmed'] == newer_gen
        # Observations are judged again: a changed stop is reported.
        clock.now += 5.0
        assert guard.observe("p1", ProtectionLevels(stop=50.0, limit=110.0), tick=TICK,
                             immediate=True)
        assert len(reports) == 1


def __test_a_failed_forget_write_keeps_the_key_guarded__(tmp_path: Path, monkeypatch):
    """A failed forget write keeps the key guarded and persisted until a retry lands."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        guard, _reports, _clock = _guard(ctx)
        _place(guard, "p1", BRACKET, row_coid="leg-1")
        before = _record(guard, "p1")
        _fail_once(monkeypatch, ctx, "upsert_order")
        with pytest.raises(sqlite3.OperationalError):
            guard.forget("p1")
        assert _record(guard, "p1") == before
        assert PROTECTION_LEVELS_EXTRA in ctx.get_order("leg-1").extras

        guard.forget("p1")
        assert not guard.known("p1")
        assert PROTECTION_LEVELS_EXTRA not in ctx.get_order("leg-1").extras


def __test_a_failed_resolve_write_leaves_the_unknown_write_open__(tmp_path: Path, monkeypatch):
    """A failed write resolving an unknown-outcome write leaves it open until a retry lands."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        guard, reports, clock = _guard(ctx)
        _place(guard, "p1", BRACKET, row_coid="leg-1")
        unknown = ProtectionLevels(stop=97.0, limit=110.0)
        guard.expect("p1", unknown)
        guard.settle("p1", None)
        before = _record(guard, "p1")
        _fail_once(monkeypatch, ctx, "upsert_order")
        with pytest.raises(sqlite3.OperationalError):
            guard.observe("p1", unknown, tick=TICK, immediate=True)
        assert _record(guard, "p1") == before

        assert not guard.observe("p1", unknown, tick=TICK, immediate=True)
        assert ctx.get_order("leg-1").extras[PROTECTION_LEVELS_EXTRA]['unresolved'] == []
        clock.now += 5.0
        assert guard.observe("p1", BRACKET, tick=TICK, immediate=True)
        assert len(reports) == 1


def __test_a_failed_restore_read_is_retried_on_next_use__(tmp_path: Path, monkeypatch):
    """A failed read of the persisted levels after a restart is retried on the next use."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = _open_run(store)
        _seed_row(ctx, "leg-1")
        guard, _reports, _clock = _guard(ctx)
        _place(guard, "p1", BRACKET, row_coid="leg-1")

        restarted, _reports, _clock = _guard(ctx)
        _fail_once(monkeypatch, ctx, "iter_live_orders")
        with pytest.raises(sqlite3.OperationalError):
            restarted.known("p1")
        assert restarted.known("p1")
