"""
Own cancels whose answer was lost: noted, recognised, never an intervention

The bot asks the venue to cancel its order, the order dies, and both the
answer and the push are lost. The venue's history does not say who cancelled
it, so the disappearance tracker relies on the note the core wrote on the
journal row before the request left
(:func:`~pynecore.core.broker.disappearance.note_own_cancel`).
"""
from pathlib import Path

import pytest

from pynecore.core.broker.disappearance import (
    OWN_CANCEL_EXTRA,
    OWN_CANCEL_SETTLE_S,
    DisappearanceTracker,
    MissingConfirmation,
    MissingResolution,
    note_own_cancel,
)
from pynecore.core.broker.models import CancelIntent
from pynecore.core.broker.storage import BrokerStore, RunContext

from ._tracker_harness import (
    PLUGIN,
    T0,
    T_EXPIRED,
    _confirm_const,
    _drain,
    _make_tracker,
    _open_run,
    _read_events,
    _run,
    _seed_row,
    _storing_sink,
)

LONG_CANCEL = CancelIntent(pine_id="Long", symbol="EURUSD")


def _vanish(ctx: RunContext, **kwargs) -> tuple[list, list]:
    """Row ``D1`` is missed at ``T0`` and judged after the grace; ``(events, quarantines)``."""
    latched: list[str] = []
    tracker = _make_tracker(ctx, request_quarantine=_storing_sink(
        ctx, lambda reason, _context, _kind: latched.append(reason)), **kwargs)
    assert _run(_drain(tracker, {'working': set()}, T0)) == []
    return _run(_drain(tracker, {'working': set()}, T_EXPIRED)), latched


def _note_of(ctx: RunContext, coid: str) -> dict | None:
    row = ctx.get_order(coid)
    assert row is not None
    return (row.extras or {}).get(OWN_CANCEL_EXTRA)


@pytest.mark.parametrize('policy', ['stop', 're_place', 'ignore'])
def __test_an_own_cancel_with_a_lost_answer_is_no_intervention__(tmp_path: Path, policy) -> None:
    """An order gone after the bot's own cancel request retires without any policy.

    Measured live: bybit-inverse cycle 578, 2027-01-01. The answer of the
    bracket stop's cancel was lost in an outage, and 25 s later the bot
    quarantined itself over its own cancel.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        _seed_row(ctx, "c1")
        assert note_own_cancel(ctx, intent=LONG_CANCEL, sent_at=T0 - 3.0) == 1

        events, latched = _vanish(ctx, policy=policy)

        assert latched == []
        assert [(e.event_type, e.from_disappearance_tracker) for e in events] == [
            ('cancelled', True)]
        row = ctx.get_order("c1")
        assert row is not None and row.closed_ts_ms is not None and row.state == 'closed'
        assert [coid for coid, _ in _read_events(ctx, 'own_cancel_recovered')] == ["c1"]
        for suffix in ('', '_quarantine', '_re_place', '_ignored'):
            assert _read_events(ctx, f'unexpected_cancel{suffix}') == []


def __test_an_order_gone_before_the_bot_asked_is_an_intervention__(tmp_path: Path) -> None:
    """A cancel request sent after the order was first missed explains nothing."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        _seed_row(ctx, "c1")
        note_own_cancel(ctx, intent=LONG_CANCEL, sent_at=T0 + 10.5)

        _events, latched = _vanish(ctx)

        assert len(latched) == 1
        assert len(_read_events(ctx, 'unexpected_cancel')) == 1


def __test_a_repeated_request_keeps_the_time_of_the_first__(tmp_path: Path) -> None:
    """A retry sent after the order was missed does not hide the request that cancelled it."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        _seed_row(ctx, "c1")
        note_own_cancel(ctx, intent=LONG_CANCEL, sent_at=T0 - 3.0)
        note_own_cancel(ctx, intent=LONG_CANCEL, sent_at=T0 + 20.0)
        assert _note_of(ctx, "c1") == {'first': T0 - 3.0, 'last': T0 + 20.0}

        _events, latched = _vanish(ctx)

        assert latched == []


def __test_an_order_that_outlived_the_request_is_judged_again__(tmp_path: Path) -> None:
    """A later cancel of an order the bot's request did not cancel is an intervention."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        _seed_row(ctx, "c1")
        sent_at = T0 - OWN_CANCEL_SETTLE_S - 20.0
        note_own_cancel(ctx, intent=LONG_CANCEL, sent_at=sent_at)
        tracker = _make_tracker(ctx)
        # Within the settle time the request may still land: the note stays.
        _run(_drain(tracker, {'working': {"D1"}}, sent_at + OWN_CANCEL_SETTLE_S))
        assert _note_of(ctx, "c1") is not None
        _run(_drain(tracker, {'working': {"D1"}}, sent_at + OWN_CANCEL_SETTLE_S + 1.0))
        assert _note_of(ctx, "c1") is None

        _events, latched = _vanish(ctx)

        assert len(latched) == 1


def __test_the_note_survives_a_restart__(tmp_path: Path) -> None:
    """A process that died with the answer outstanding leaves the proof to the next one."""
    path = tmp_path / "broker.sqlite"
    with BrokerStore(path, plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        _seed_row(ctx, "c1")
        # The next process starts long after the request.
        note_own_cancel(ctx, intent=LONG_CANCEL, sent_at=T0 - 3600.0)
        ctx.close()
    with BrokerStore(path, plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        assert [row.client_order_id for row in ctx.iter_live_orders()] == ["c1"]

        _events, latched = _vanish(ctx)

        assert latched == []
        assert len(_read_events(ctx, 'own_cancel_recovered')) == 1


@pytest.mark.parametrize('kwargs,noted', [
    pytest.param({'intent': CancelIntent(pine_id="X", symbol="EURUSD", from_entry="Long")},
                 {"tp", "sl"}, id='exit_intent'),
    pytest.param({'intent': LONG_CANCEL}, {"entry"}, id='entry_intent'),
    pytest.param({'refs': ("sl",)}, {"sl"}, id='client_order_id'),
    pytest.param({'refs': ("D-tp", "D-other")}, {"tp", "other"}, id='venue_order_id'),
    pytest.param({'refs': ("D-none",)}, set(), id='unknown_order'),
])
def __test_only_the_rows_being_cancelled_are_noted__(tmp_path: Path, kwargs, noted) -> None:
    """The note goes on the live, not fully filled rows the cancel addresses."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        for coid, key, entry, parent, filled in (
                ("entry", "Long", "Long", None, 0.0),
                ("filled", "Long", "Long", None, 1.0),
                ("tp", "X\0Long", "X", "Long", 0.0),
                ("sl", "X\0Long", "X", "Long", 0.0),
                ("other", "X\0Long2", "X", "Long2", 0.0),
        ):
            ctx.upsert_order(coid, symbol="EURUSD", side="buy", qty=1.0, filled_qty=filled,
                             state='confirmed', intent_key=key, pine_entry_id=entry,
                             from_entry=parent, exchange_order_id=f"D-{coid}", extras={'k': 1})

        assert note_own_cancel(ctx, sent_at=T0, **kwargs) == len(noted)

        assert {row.client_order_id for row in ctx.iter_live_orders()
                if row.extras.get(OWN_CANCEL_EXTRA) == {'first': T0, 'last': T0}} == noted
        assert all(row.extras['k'] == 1 for row in ctx.iter_live_orders())


def __test_an_untracked_row_drops_its_note_after_the_settle_time__(tmp_path: Path) -> None:
    """A row outside presence tracking keeps its note only while the request may still land.

    A plugin that stamps such a row on its own evidence would otherwise have a
    cancel judged against a request sent hours earlier.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_run(store)
        _seed_row(ctx, "c1")
        note_own_cancel(ctx, intent=LONG_CANCEL, sent_at=T0)
        tracker = DisappearanceTracker(
            ctx, grace_s=10.0, policy='stop', tracked_refs=lambda _row: set(),
            confirm_missing=_confirm_const(MissingConfirmation(MissingResolution.CANCELLED)))

        tracker.observe_presence({}, T0 + OWN_CANCEL_SETTLE_S)
        assert _note_of(ctx, "c1") is not None
        tracker.observe_presence({}, T0 + OWN_CANCEL_SETTLE_S + 1.0)
        assert _note_of(ctx, "c1") is None
