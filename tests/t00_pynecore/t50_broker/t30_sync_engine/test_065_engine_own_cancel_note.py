"""
Every cancel request of the engine is noted on the journal before it leaves

A cancel whose answer and push are both lost ends as an order that
disappeared. The note is what tells the disappearance tracker, and a late
``cancelled`` push, that the bot itself asked for it.
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import pytest

from pynecore.core.broker.disappearance import (
    OWN_CANCEL_EXTRA,
    DisappearanceTracker,
    MissingConfirmation,
    MissingResolution,
    note_own_cancel,
)
from pynecore.core.broker.exceptions import OrderDispositionUnknownError
from pynecore.core.broker.models import (
    BracketAttachRejectContext,
    CancelDispositionOutcome,
    CancelIntent,
    ExitIntent,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.sync_engine import _CancelTentativeMeta

from ._harness import (
    BAR_TS,
    SYMBOL,
    MockBroker,
    _cancelled_event,
    _entry_order,
    _live_working_order,
    _mk_engine,
    _restart_identity,
)

EXIT = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell", qty=1.0,
                  tp_price=60_000.0, sl_price=40_000.0)


@dataclass
class _NoteWatchingBroker(MockBroker):
    """Records, at each cancel request, the venue order ids noted in the journal."""
    store_ctx: object = None
    noted_at_request: list[set[str]] = field(default_factory=list)

    def _look(self) -> None:
        self.noted_at_request.append({
            row.exchange_order_id for row in self.store_ctx.iter_live_orders()  # type: ignore[attr-defined]
            if OWN_CANCEL_EXTRA in (row.extras or {})})

    async def execute_cancel(self, envelope):
        self._look()
        return await super().execute_cancel(envelope)

    async def execute_cancel_with_outcome(self, envelope):
        self._look()
        self.cancel_calls.append(envelope)
        return CancelDispositionOutcome.CANCEL_CONFIRMED

    async def cancel_broker_order_ref(self, ref):
        self._look()
        await super().cancel_broker_order_ref(ref)


def _journal_row(ctx, coid: str, order_id: str, *, pine_id: str = "L",
                 from_entry: str | None = None) -> None:
    ctx.upsert_order(
        coid, symbol=SYMBOL, side='buy' if from_entry is None else 'sell', qty=1.0,
        filled_qty=0.0, state='confirmed', exchange_order_id=order_id,
        intent_key=pine_id if from_entry is None else f"{pine_id}\0{from_entry}",
        pine_entry_id=pine_id, from_entry=from_entry, extras={})


def _cancel_tentative(engine) -> None:
    engine._cancel_disposition_pending["L"] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason="test")
    engine._drive_cancel_tentative(now_ms=BAR_TS)


def _legacy_oco_limit(engine, monkeypatch) -> None:
    watch = SimpleNamespace(symbol=SYMBOL, legacy=True, pine_id="L", state='limit_working')
    monkeypatch.setattr(engine._stop_limit_engine, 'iter_watches', lambda: [watch])
    monkeypatch.setattr(engine._stop_limit_engine, 'retire_legacy', lambda *_a, **_k: None)
    engine._retire_legacy_oco_watches()


def _defensive_residual(engine) -> None:
    engine._broker.residual_refs_for_reject = ["xchg-L"]
    assert engine._cancel_bracket_reject_residuals(BracketAttachRejectContext(
        intent_key="X\0L", position_coid="c-L", position_side='buy', qty=1.0, symbol=SYMBOL))


@pytest.mark.parametrize('act,noted', [
    pytest.param(lambda e, _m: e._dispatch_cancel(EXIT), {"xchg-tp", "xchg-sl"},
                 id='script_cancel'),
    pytest.param(lambda e, _m: e._cancel_owned_venue_order(
        _live_working_order("c-L", order_id="xchg-L"), "c-L", 'stray_cancelled', payload={}),
        {"xchg-L"}, id='unmanaged_order'),
    pytest.param(lambda e, _m: _cancel_tentative(e), {"xchg-L"}, id='cancel_tentative_retry'),
    pytest.param(lambda e, _m: e._cancel_residual_after_partial_resolution("L"), {"xchg-L"},
                 id='partly_filled_residual'),
    pytest.param(_legacy_oco_limit, {"xchg-L"}, id='legacy_oco_limit'),
    pytest.param(lambda e, _m: e._pre_clear_cancel_leg(EXIT), {"xchg-tp", "xchg-sl"},
                 id='spot_pre_clear'),
    pytest.param(lambda e, _m: _defensive_residual(e), {"xchg-L"}, id='defensive_residual'),
])
def __test_a_cancel_is_noted_before_its_request_leaves__(tmp_path, monkeypatch, act, noted):
    """The journal names the order as being cancelled by the bot when the venue gets the request."""
    with BrokerStore(tmp_path / "b.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        broker = _NoteWatchingBroker(store_ctx=ctx)
        engine, _pos = _mk_engine(broker, store_ctx=ctx)
        engine._current_bar_ts_ms = BAR_TS
        _journal_row(ctx, "c-L", "xchg-L")
        _journal_row(ctx, "c-tp", "xchg-tp", pine_id="X", from_entry="L")
        _journal_row(ctx, "c-sl", "xchg-sl", pine_id="X", from_entry="L")
        engine._order_mapping["L"] = ["xchg-L"]
        engine._order_mapping["X\0L"] = ["xchg-tp", "xchg-sl"]

        act(engine, monkeypatch)

        assert broker.noted_at_request == [noted]


def __test_a_native_cancel_all_is_noted_on_every_mapped_order__(tmp_path):
    """The bulk cancel of the plugin marks every order the engine maps."""
    with BrokerStore(tmp_path / "b.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        engine, _pos = _mk_engine(MockBroker(), store_ctx=ctx)
        _journal_row(ctx, "c-L", "xchg-L")
        _journal_row(ctx, "c-tp", "xchg-tp", pine_id="X", from_entry="L")
        _journal_row(ctx, "c-held", "xchg-held", pine_id="Y", from_entry="L")
        _journal_row(ctx, "c-else", "xchg-else", pine_id="Z")
        engine._order_mapping["L"] = ["xchg-L"]
        engine._order_mapping["X\0L"] = ["xchg-tp"]
        engine._journal_held_exit_legs["xchg-held"] = "Y\0L"

        engine.enqueue_native_cancel_all_expected(SYMBOL)
        engine._drain_events()

        assert {row.client_order_id for row in ctx.iter_live_orders()
                if OWN_CANCEL_EXTRA in row.extras} == {"c-L", "c-tp", "c-held"}


@pytest.mark.parametrize('by_bot', [True, False], ids=['bot', 'operator'])
def __test_a_cancel_whose_answer_was_lost_never_quarantines_the_bot__(tmp_path, by_bot):
    """A lost cancel answer ends as the bot's own cancel; an operator's cancel still quarantines.

    The path of bybit-inverse cycle 578 (2027-01-01): the script's cancel
    reaches the venue, its answer and its push are lost, the engine lets the
    order go, and the tracker finds the order dead after the grace.
    """
    with BrokerStore(tmp_path / "b.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        broker = MockBroker()
        engine, pos = _mk_engine(broker, store_ctx=ctx)
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS)
        order_id, = engine._order_mapping["L"]
        _journal_row(ctx, "c-L", order_id)
        if by_bot:
            broker.raise_on_next_cancel = OrderDispositionUnknownError(
                "answer lost", client_order_id="c-cancel")
            del pos.entry_orders["L"]
            engine.sync(BAR_TS)
            assert len(broker.cancel_calls) == 1 and "L" not in engine._order_mapping

        async def _dead(_row) -> MissingConfirmation:
            return MissingConfirmation(MissingResolution.CANCELLED)

        tracker = DisappearanceTracker(
            ctx, grace_s=10.0, policy='stop', confirm_missing=_dead,
            tracked_refs=lambda tracked: {('orders', tracked.exchange_order_id)},
            request_quarantine=engine.record_quarantine)

        async def _pass(now: float) -> None:
            async for event in tracker.observe({'orders': set()}, now):
                engine.on_order_event(event)

        missed = time.time() + 1.0
        asyncio.run(_pass(missed))
        asyncio.run(_pass(missed + 11.0))
        engine._drain_events()

        assert engine._quarantined is not by_bot
        row = ctx.get_order("c-L")
        assert row is not None and row.closed_ts_ms is not None


def __test_the_late_push_of_a_lost_cancel_is_logged_as_the_bots_own__(caplog):
    """The push arriving after the lost answer confirms the bot's cancel, not an external one."""
    broker = MockBroker()
    engine, pos = _mk_engine(broker)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
    engine.sync(BAR_TS)
    order_id, = engine._order_mapping["L"]
    broker.raise_on_next_cancel = OrderDispositionUnknownError(
        "answer lost", client_order_id="c-cancel")
    del pos.entry_orders["L"]
    engine.sync(BAR_TS)

    with caplog.at_level(logging.INFO, logger="pyne_core_logger"):
        engine._route_event(_cancelled_event(order_id))

    messages = [record.getMessage() for record in caplog.records]
    assert any("strategy cancel confirmed" in message for message in messages)
    assert not any("external cancel observed" in message for message in messages)


@pytest.mark.parametrize('sent_before_s,quarantined', [
    pytest.param(5.0, False, id='asked_before'),
    pytest.param(-60.0, True, id='asked_after'),
])
def __test_a_push_for_a_still_mapped_order_honours_the_note__(
        tmp_path, sent_before_s, quarantined):
    """A cancel the plugin's own cancel-and-replace lost the answer of applies no policy.

    The engine still maps the order then. A cancel the venue dates before the
    bot asked is someone else's.
    """
    with BrokerStore(tmp_path / "b.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        engine, pos = _mk_engine(MockBroker(), store_ctx=ctx)
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS)
        order_id, = engine._order_mapping["L"]
        _journal_row(ctx, "coid-L", order_id)
        cancelled_at = time.time()
        note_own_cancel(ctx, intent=CancelIntent(pine_id="L", symbol=SYMBOL),
                        sent_at=cancelled_at - sent_before_s)

        engine._route_event(replace(_cancelled_event(order_id), timestamp=cancelled_at))

        assert engine._quarantined is quarantined
        assert "L" not in engine._order_mapping
