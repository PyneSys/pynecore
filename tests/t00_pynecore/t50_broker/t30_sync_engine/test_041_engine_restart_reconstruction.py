"""
Restart: one-way bracket reconstruction, unsettled-restart cancels
"""
import collections
import logging
import sqlite3
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pynecore.core.broker.exceptions import ExchangeConnectionError
from pynecore.core.broker.idempotency import KIND_ENTRY, build_client_order_id
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.models import (
    CapabilityLevel,
    ExchangeOrder,
    ExchangeCapabilities,
    ExitIntent,
    OrderStatus,
    OrderType,
    InterceptorResult,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker import one_way_emulator as _one_way_emulator
from pynecore.core.broker.store_helpers import (
    EXTRAS_KEY_BRACKET_OWN_LEG_ID as _EXTRAS_KEY_BRACKET_OWN_LEG_ID,
    EXTRAS_KEY_BRACKET_OWN_SL as _EXTRAS_KEY_BRACKET_OWN_SL,
    EXTRAS_KEY_BRACKET_OWN_TP as _EXTRAS_KEY_BRACKET_OWN_TP,
    create_bracket_ownership_row as _create_bracket_ownership_row,
    iter_active_bracket_ownerships as _iter_active_bracket_ownerships,
    iter_active_bracket_ownerships,
)
from pynecore.core import script_runner

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _restart_identity,
    _pleg,
    _persist_bracket_ownership,
    _StopDistanceVenue,
)


def __test_orphan_one_way_bracket_cleared_after_restart__(tmp_path):
    """After restart, the orphan sweep clears a bracket Pine no longer emits and frees its row."""
    # F1: after a restart the persist-first bracket-ownership ledger is
    # re-asserted, but ``_active_intents`` starts empty. An exit the script no
    # longer emits is never seen by the cancellation diff (it iterates
    # ``_active_intents``), so without an orphan sweep its bracket would stay
    # armed on the leg forever. The diff's one-way orphan cleanup clears any
    # ownership row whose intent is in neither ``_active_intents`` nor new_map.
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(), symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine._diff_and_dispatch([])  # Pine emits nothing -> the exit is orphan
        assert ("1", None, None) in b.amend_calls  # bracket cleared to None
        assert list(iter_active_bracket_ownerships(ctx)) == []  # row released


def __test_closed_position_cancels_durable_software_bracket_after_restart__(tmp_path):
    """A final close sweeps durable software-OCA legs without an active exit slot."""

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025",
                symbol=SYMBOL,
                timeframe="60",
                account_id="testbroker-demo",
                label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        for coid, tp_level, sl_level in (
                ("coid-tp", 120.0, None),
                ("coid-sl", None, 90.0),
        ):
            ctx.upsert_order(
                coid,
                symbol="ETHPERP",
                side="sell",
                qty=2.0,
                state="confirmed",
                intent_key="X",
                exchange_order_id=f"venue-{coid}",
                pine_entry_id="X",
                from_entry="L",
                tp_level=tp_level,
                sl_level=sl_level,
            )

        broker = MockBroker()
        engine = OrderSyncEngine(
            broker=broker,  # type: ignore[arg-type]
            position=BrokerPosition(),
            symbol=SYMBOL,
            run_tag=RUN_TAG,
            mintick=1.0,
            store_ctx=ctx,
        )

        engine._cleanup_position_tracking("L")

        assert len(broker.cancel_calls) == 1
        cancel = broker.cancel_calls[0].intent
        assert cancel.pine_id == "X"
        assert cancel.from_entry == "L"


def __test_active_one_way_bracket_not_orphan_swept__(tmp_path):
    """The orphan sweep spares a bracket whose intent is still emitted, keeping the row live."""
    # The orphan sweep must spare an exit that is still live: a row whose
    # intent_key is in ``_active_intents`` (or new_map) is never cleared.
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(), symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        ex = ExitIntent(pine_id="X", from_entry="L", symbol=SYMBOL, side="sell",
                        qty=2.0, tp_price=120.0, sl_price=90.0)
        engine._active_intents["X\0L"] = ex
        engine._diff_and_dispatch([ex])  # still emitted -> in _active_intents + new_map
        assert b.amend_calls == []  # neither cleared nor re-dispatched
        assert any(r.intent_key == "X\0L"
                   for r in iter_active_bracket_ownerships(ctx))  # still protected


def __test_an_orphan_clear_that_keeps_failing_to_confirm_warns_once__(tmp_path, caplog):
    """An orphan exit's clear the venue never confirms is retried every sync but warned once.

    A retirement whose answer does not confirm the levels (``False``) keeps its
    rows ``clearing``, so the orphan sweep re-clears the exit on every sync. A
    venue can answer so for as long as the leg is open (a trailing stop the
    venue ratcheted past the anchor of the remaining owner's re-assert), which
    must not become one WARNING per sync. Once the clear confirms, a later
    failure of the same exit is warned again.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        confirm = [False]
        real_amend = b.amend_bracket

        async def amend_bracket(symbol, leg_id, *, side, tp_price, sl_price,
                                trail_offset, qty, coid):
            await real_amend(symbol, leg_id, side=side, tp_price=tp_price, sl_price=sl_price,
                             trail_offset=trail_offset, qty=qty, coid=coid)
            return None if confirm[0] else False

        b.amend_bracket = amend_bracket  # type: ignore[method-assign]
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(), symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )

        def orphan_warnings() -> int:
            return sum(1 for record in caplog.records if record.levelno >= logging.WARNING)

        with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
            for _ in range(4):
                sent = len(b.amend_calls)
                engine._diff_and_dispatch([])  # Pine emits nothing -> the exit is orphan
                assert len(b.amend_calls) > sent  # retried on every sync
            assert any(r.intent_key == "X\0L" for r in iter_active_bracket_ownerships(ctx))
            assert orphan_warnings() == 1  # the first failure stays visible

            confirm[0] = True
            _persist_bracket_ownership(ctx, leg_id="2")
            b.raw_legs = [_pleg("1", "buy", 2.0), _pleg("2", "buy", 2.0)]
            engine._diff_and_dispatch([])  # the clear confirms: rows released
            assert list(iter_active_bracket_ownerships(ctx)) == []

            confirm[0] = False
            _persist_bracket_ownership(ctx, leg_id="3")
            b.raw_legs = [_pleg("3", "buy", 2.0)]
            engine._diff_and_dispatch([])
            assert orphan_warnings() == 2  # a new failure after the recovery is warned


def __test_a_throttled_one_way_bracket_write_is_retried_not_parked__(tmp_path):
    """A venue throttle on a one-way bracket attach or modify is a write the venue did not apply.

    ``PositionPort.amend_bracket`` reports a throttle as a verdict
    (:class:`~pynecore.core.broker.exceptions.ExchangeRateLimitError`): nothing was
    written. The engine takes it as a write that was not sent: the cycle parks,
    the venue's ``retry_after`` paces the reads, and the next sync sends the
    protection again. Before, the
    dispatch bridge took it as an untranslated fault: the exit was parked for
    unknown-order verification, new entries were blocked, and the leg stayed
    unprotected after the throttle was over.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 1.0)]
        venue = _StopDistanceVenue(b, refusals=0)
        b.amend_bracket = venue.amend_bracket  # type: ignore[method-assign]
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(), symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        sl = ExitIntent(pine_id="SL", from_entry="L", symbol=SYMBOL, side="sell",
                        qty=1.0, sl_price=99.0)
        for intent in (sl, replace(sl, sl_price=98.0)):
            venue.throttled = True
            with pytest.raises(ExchangeConnectionError):
                engine._diff_and_dispatch([intent])
            assert 'untranslated_write_fault' not in engine._entry_block_causes  # type: ignore[attr-defined]
            assert not engine.pending_verification
            assert engine._read_backoff_until > time.monotonic()  # retry_after recorded
            assert engine._active_intents.get(sl.intent_key) != intent

            engine._read_backoff_until = 0.0
            venue.throttled = False
            engine._diff_and_dispatch([intent])  # the throttle is over: the write goes out
            assert b.amend_calls[-1] == ("1", None, intent.sl_price)
            assert engine._active_intents[sl.intent_key] == intent


def __test_restart_reconstructs_one_way_bracket_and_adopts__(tmp_path):
    """A restart rebuilds a persisted one-way bracket the script no longer re-emits, and adopts it.

    Pine ``strategy.exit`` orders persist across bars without re-emission, so a
    common script attaches the bracket only on the entry bar. After a restart
    with the position adopted, the entry bar never re-fires — but the bracket
    must NOT be torn down. The first sync reconstructs the Pine-side exit from
    the persisted ownership ledger, the diff adopts it, and the live broker
    protection is preserved (re-asserted, never cleared).
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine.sync(BAR_TS)  # Pine emits nothing; reconstruction + adoption run
        assert ("1", None, None) not in b.amend_calls  # never cleared to None
        assert ("1", 120.0, 90.0) in b.amend_calls  # re-asserted by restart_replay
        assert ("X", "L") in pos.exit_orders  # Pine-side exit rebuilt
        assert engine._order_mapping.get("X\0L") == ["bracket:1"]
        assert "X\0L" in engine.active_intents  # adopted, not re-dispatched
        assert any(r.intent_key == "X\0L"
                   for r in iter_active_bracket_ownerships(ctx))  # still protected


def __test_a_storage_failure_in_the_restart_settle_is_retried_not_raised__(tmp_path):
    """A failed store read in the pre-script restart settle never stops the runner."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        real_iter = ctx.iter_live_orders
        failed: list[int] = []

        def iter_live_orders(*args, **kwargs):
            if not failed:
                failed.append(1)
                raise sqlite3.OperationalError("disk I/O error")
            return real_iter(*args, **kwargs)

        ctx.iter_live_orders = iter_live_orders  # type: ignore[method-assign]
        engine.settle_restart_state(BAR_TS)
        assert failed == [1]
        assert engine._pine_bracket_reconstruct_done is False  # type: ignore[attr-defined]
        assert engine._storage_failed_syncs == 1  # type: ignore[attr-defined]
        assert not engine.quarantined

        engine.settle_restart_state(BAR_TS + 60_000)
        assert engine._pine_bracket_reconstruct_done is True  # type: ignore[attr-defined]
        assert ("X", "L") in pos.exit_orders
        ctx.iter_live_orders = real_iter  # type: ignore[method-assign]
        ctx.close()


def __test_first_bar_cancel_survives_restart_settle__(tmp_path):
    """A first-bar ``strategy.cancel`` after a restart removes the rebuilt bracket for good.

    ``settle_restart_state`` rebuilds the bracket BEFORE the first-bar script, so the cancel
    takes effect instead of being overwritten.

    The bar-close branch runs the script before sync. After a restart the Pine
    order dicts start empty, so a first-bar cancel would no-op against an empty
    ``exit_orders`` and the post-script sync would then reconstruct the bracket,
    silently resurrecting the exit the user just cancelled. Running
    reconstruction in :meth:`settle_restart_state` (before the script) lets the
    cancel see — and remove — the rebuilt exit; the post-script sync no longer
    reconstructs (the one-time flag latched in settle), so the cancel survives
    and the diff clears the live broker bracket.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        # Fresh process: the Pine order book is empty until reconstruction.
        assert ("X", "L") not in pos.exit_orders
        # settle runs BEFORE the first-bar script -> rebuilds the exit so the
        # script's cancel can act on a populated book.
        engine.settle_restart_state(BAR_TS)
        assert ("X", "L") in pos.exit_orders  # reconstructed pre-script
        assert engine._pine_bracket_reconstruct_done is True  # type: ignore[attr-defined]
        # The first-bar script issues strategy.cancel -> the exit is removed.
        del pos.exit_orders[("X", "L")]
        # Post-script sync: reconstruction is one-time (already done in settle),
        # so it does NOT resurrect the cancelled exit; the diff clears the leg.
        engine.sync(BAR_TS)
        assert ("X", "L") not in pos.exit_orders  # cancel NOT overwritten
        assert ("1", None, None) in b.amend_calls  # live bracket cleared
        assert list(iter_active_bracket_ownerships(ctx)) == []  # row released


def __test_a_first_bar_cancel_after_a_failed_restart_settle_is_applied_once_settled__(tmp_path):
    """A cancel the script issues while the restart is unsettled deletes the venue exit later.

    The settle before the first-bar script fails on the store, so the script
    runs against a book without the rebuilt exit and its ``strategy.cancel``
    removes nothing. While the store stays down no sync sends anything; once a
    sync settles the restart, the recorded cancel removes the rebuilt exit and
    the diff clears the venue bracket, which no later sync re-places.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        real_iter = ctx.iter_live_orders
        down = [True]

        def iter_live_orders(*args, **kwargs):
            if down[0]:
                raise sqlite3.OperationalError("disk I/O error")
            return real_iter(*args, **kwargs)

        ctx.iter_live_orders = iter_live_orders  # type: ignore[method-assign]
        assert engine.settle_restart_state(BAR_TS) is False
        assert ("X", "L") not in pos.exit_orders
        # The first-bar script cancels the exit it placed before the restart
        pos._remove_order_by_id("X")
        amends_before = list(b.amend_calls)
        engine.sync(BAR_TS)
        # Unsettled: nothing derived from the unrebuilt book is sent
        assert b.amend_calls == amends_before
        assert (b.entry_calls, b.exit_calls, b.close_calls, b.cancel_calls) == ([], [], [], [])
        assert engine._pine_bracket_reconstruct_done is False  # type: ignore[attr-defined]

        down[0] = False
        engine.sync(BAR_TS + 60_000)
        assert engine._pine_bracket_reconstruct_done is True  # type: ignore[attr-defined]
        assert ("X", "L") not in pos.exit_orders
        assert ("1", None, None) in b.amend_calls  # venue bracket cleared
        assert list(iter_active_bracket_ownerships(ctx)) == []
        assert pos.restart_cancels is None

        cleared_at = b.amend_calls.index(("1", None, None))
        engine.sync(BAR_TS + 120_000)
        assert ("1", 120.0, 90.0) not in b.amend_calls[cleared_at:]  # never re-placed
        assert ("X", "L") not in pos.exit_orders
        ctx.iter_live_orders = real_iter  # type: ignore[method-assign]
        ctx.close()


def __test_the_restart_replay_never_re_asserts_a_bracket_cancelled_while_unsettled__(tmp_path):
    """A cancel recorded before the replay ran clears the venue bracket without re-arming it.

    The settle fails before the one-way replay (the entry-anchor scan cannot
    read the venue), the first-bar script cancels the exit, and the next sync
    runs the replay. The cancelled exit's ownership rows are retired by that
    replay, so the venue sees only the clear, never the cancelled levels again.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        _persist_bracket_ownership(ctx, leg_id="2", intent_key="Y\0L", pine_id="Y")
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0), _pleg("2", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        b.raise_on_next_get_open_orders = ExchangeConnectionError("socket closed")
        assert engine.settle_restart_state(BAR_TS) is False
        assert b.amend_calls == []  # the replay was not reached
        pos._remove_order_by_id("X")  # the first-bar script

        engine.sync(BAR_TS)
        assert engine._pine_bracket_reconstruct_done is True  # type: ignore[attr-defined]
        assert ("1", 120.0, 90.0) not in b.amend_calls  # never re-armed
        assert ("1", None, None) in b.amend_calls  # cleared
        assert ("2", 120.0, 90.0) in b.amend_calls  # the other exit is re-asserted
        assert ("X", "L") not in pos.exit_orders
        assert ("Y", "L") in pos.exit_orders
        assert [row.intent_key for row in iter_active_bracket_ownerships(ctx)] == ["Y\0L"]

        engine.sync(BAR_TS + 60_000)
        assert ("1", 120.0, 90.0) not in b.amend_calls


def __test_an_exit_id_placed_again_for_another_entry_spares_no_cancelled_bracket__(tmp_path):
    """A cancelled exit re-placed under its id for another entry still has its bracket retired.

    While the restart is unsettled the script cancels ``X`` (the exit of ``L``)
    and places ``X`` for ``OTHER``. Only an exit placed again for the same entry
    is the script's own: the replay never re-arms ``L``'s cancelled levels.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        b.raise_on_next_get_open_orders = ExchangeConnectionError("socket closed")
        assert engine.settle_restart_state(BAR_TS) is False
        # The first-bar script
        pos._remove_order_by_id("X")
        pos.exit_orders[("X", "OTHER")] = _exit_order("OTHER", -1.0, "X", limit=130.0, stop=80.0)

        engine.sync(BAR_TS)
        assert engine._pine_bracket_reconstruct_done is True  # type: ignore[attr-defined]
        assert ("1", 120.0, 90.0) not in b.amend_calls  # L's cancelled levels never re-armed
        assert ("1", None, None) in b.amend_calls
        assert ("X", "L") not in pos.exit_orders
        assert ("X", "OTHER") in pos.exit_orders
        assert [row.intent_key for row in iter_active_bracket_ownerships(ctx)
                if row.from_entry == "L"] == []


def __test_a_cancel_all_while_the_restart_is_unsettled_retires_the_rebuilt_entry__(tmp_path):
    """A ``strategy.cancel_all`` before the settle succeeds still cancels a rebuilt working entry."""

    live_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        _seed_live_entry_order_row(ctx, coid=live_coid, order_id="wo-1", pine_id="L")
        b = MockBroker()
        b.open_orders = [_live_stop_entry_order(live_coid, order_id="wo-1", stop=1.30000)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        b.raise_on_next_get_open_orders = ExchangeConnectionError("socket closed")
        assert engine.settle_restart_state(BAR_TS) is False
        assert "L" not in pos.entry_orders
        pos._cancel_all_orders()  # the first-bar script
        b.raise_on_next_get_open_orders = ExchangeConnectionError("socket closed")
        engine.sync(BAR_TS)
        assert b.cancel_calls == [] and b.entry_calls == []  # unsettled: nothing sent

        engine.sync(BAR_TS + 60_000)
        assert "L" not in pos.entry_orders
        assert len(b.cancel_calls) == 1  # the live working order is retired
        assert b.entry_calls == []
        assert "L" not in engine._order_mapping  # type: ignore[attr-defined]


def __test_a_cancel_recorded_while_unsettled_spares_the_scripts_own_order__(tmp_path):
    """A recorded cancel only removes rebuilt orders, never one the script placed itself."""

    live_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        _seed_live_entry_order_row(ctx, coid=live_coid, order_id="wo-1", pine_id="L")
        b = MockBroker()
        b.open_orders = [_live_stop_entry_order(live_coid, order_id="wo-1", stop=1.30000)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        b.raise_on_next_get_open_orders = ExchangeConnectionError("socket closed")
        assert engine.settle_restart_state(BAR_TS) is False
        # The script cancels "L", then places a new "L" of its own
        pos._remove_order_by_id("L")
        pos.reconstruct_entry_order(pine_id="L", side="buy", qty=1.0, limit=None, stop=1.25)
        own = pos.entry_orders["L"]
        assert engine.settle_restart_state(BAR_TS) is True
        assert pos.entry_orders.get("L") is own


def _persist_stable_bracket_ownership(ctx) -> None:
    """Persist the ownership row of exit ``X`` of ``L`` on leg 1 under the emulator's own row key."""
    _create_bracket_ownership_row(
        ctx, coid="bo:X\0L:1", symbol=SYMBOL, side="sell", qty=2.0,
        intent_key="X\0L", pine_entry_id="X", from_entry="L",
        leg_id="1", attach_coid="t-attach",
        tp_price=120.0, sl_price=90.0, trail_price=None, trail_offset=None,
        oca_name=None, oca_type=None,
    )


def __test_a_rebuilt_exit_placed_again_with_other_levels_is_amended_after_restart__(tmp_path):
    """The first script after a settled restart moving a persisted exit's levels amends the venue.

    The rebuild puts the exit back with the levels the venue holds; the script
    then places it again with other ones. The diff amends the bracket to the
    script's levels instead of adopting the new exit over the old protection.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_stable_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        assert engine.settle_restart_state(BAR_TS) is True
        # The first-bar script
        pos.exit_orders[("X", "L")] = _exit_order("L", -2.0, "X", limit=125.0, stop=95.0)
        engine.sync(BAR_TS)
        assert b.leg_brackets["1"][:2] == (125.0, 95.0)
        assert [(_row.extras or {}).get(_EXTRAS_KEY_BRACKET_OWN_SL)
                for _row in _iter_active_bracket_ownerships(ctx)] == [95.0]

        sent = len(b.amend_calls)
        engine.sync(BAR_TS + 60_000)
        assert len(b.amend_calls) == sent


def __test_a_rebuilt_exit_the_script_keeps_is_adopted_without_an_amend__(tmp_path):
    """A rebuilt exit the first script places again unchanged is adopted, not re-sent."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_stable_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        assert engine.settle_restart_state(BAR_TS) is True
        sent = len(b.amend_calls)
        pos.exit_orders[("X", "L")] = _exit_order("L", -2.0, "X", limit=120.0, stop=90.0)
        engine.sync(BAR_TS)
        assert len(b.amend_calls) == sent
        assert "X\0L" in engine.active_intents


@pytest.mark.parametrize("verdict", ["moved", "rejected", "stateful", "changed", "handed"])
def __test_the_unsettled_replay_asserts_a_replacement_only_as_the_interceptors_leave_it__(
        tmp_path, verdict):
    """An exit placed again while the restart is unsettled reaches the replay through the interceptors.

    An interceptor moves the replacement's stop, or rejects the replacement:
    the replay sends the moved stop (never the script's own one), or clears
    the bracket (never the replaced levels). A stateful interceptor, which
    would move the stop elsewhere on a second call, is asked once in the sync
    that replays: the replay and the diff carry that one decision, so the
    venue gets one stop. A decision lives for one attempt: when the replay's
    write fails and the interceptor's policy changes before the next sync,
    that sync asserts the new stop. The same holds when a settle that
    replayed hands its decision to the next sync and that sync ends on a
    storage failure before its diff: the sync after it asks again.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_stable_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )

        calls: list[float] = []
        policy_stop = [85.0]

        def interceptor(intent) -> InterceptorResult:
            if not isinstance(intent, ExitIntent) or intent.sl_price != 95.0:
                return InterceptorResult(intent=intent)
            calls.append(intent.sl_price)
            if verdict in ("changed", "handed"):
                return InterceptorResult(intent=intent, modified_stop=policy_stop[0])
            if verdict == "stateful":
                return InterceptorResult(intent=intent, modified_stop=85.0 + len(calls) - 1)
            if verdict == "rejected":
                return InterceptorResult(intent=intent, rejected=True, reject_reason="no")
            return InterceptorResult(intent=intent, modified_stop=85.0)

        engine.register_interceptor(interceptor)
        b.raise_on_next_get_open_orders = ExchangeConnectionError("socket closed")
        assert engine.settle_restart_state(BAR_TS) is False
        # The first-bar script
        pos.exit_orders[("X", "L")] = _exit_order("L", -2.0, "X", limit=125.0, stop=95.0)
        if verdict == "changed":
            b.fail_amend_conn_leg = "1"
            engine.sync(BAR_TS)
            assert b.amend_calls == [("1", 125.0, 85.0)]
            b.fail_amend_conn_leg = None
            policy_stop[0] = 86.0
            engine.sync(BAR_TS + 60_000)
            assert b.amend_calls[1:] == [("1", 125.0, 86.0)]
            assert b.leg_brackets["1"][:2] == (125.0, 86.0)
            return
        if verdict == "handed":
            assert engine.settle_restart_state(BAR_TS) is True
            assert b.amend_calls == [("1", 125.0, 85.0)]
            policy_stop[0] = 86.0
            drain = engine._drain_events  # type: ignore[attr-defined]
            failures = [sqlite3.OperationalError("disk I/O error")]

            def drain_events(*args, **kwargs):
                if failures:
                    raise failures.pop()
                return drain(*args, **kwargs)

            engine._drain_events = drain_events  # type: ignore[attr-defined]
            engine.sync(BAR_TS)
            assert failures == []
            assert b.amend_calls == [("1", 125.0, 85.0)]
            engine.sync(BAR_TS + 60_000)
            assert b.amend_calls[1:] == [("1", 125.0, 86.0)]
            assert b.leg_brackets["1"][:2] == (125.0, 86.0)
            return
        engine.sync(BAR_TS)
        if verdict == "stateful":
            assert len(calls) == 1
            assert b.amend_calls == [("1", 125.0, 85.0)]
            return
        engine.sync(BAR_TS + 60_000)
        assert ("1", 120.0, 90.0) not in b.amend_calls
        assert ("1", 125.0, 95.0) not in b.amend_calls
        if verdict == "moved":
            assert b.amend_calls == [("1", 125.0, 85.0)]
        else:
            assert b.amend_calls == [("1", None, None)]
            assert list(_iter_active_bracket_ownerships(ctx)) == []


@pytest.mark.parametrize("change", ["stop", "qty"])
@pytest.mark.parametrize("settled", [True, False], ids=["settled", "unsettled"])
def __test_a_rebuilt_entry_redeclared_otherwise_is_modified_after_restart__(
        tmp_path, settled, change):
    """The first script after a restart changing a live working entry's level or size modifies it.

    Whether the restart settled before the script or only in the sync after it.
    """

    live_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        _seed_live_entry_order_row(ctx, coid=live_coid, order_id="wo-1", pine_id="L")
        b = MockBroker()
        b.open_orders = [_live_stop_entry_order(live_coid, order_id="wo-1", stop=1.30000)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        if not settled:
            b.raise_on_next_get_open_orders = ExchangeConnectionError("socket closed")
        assert engine.settle_restart_state(BAR_TS) is settled
        # The first-bar script re-declares the entry at another stop
        qty, stop = (1.0, 1.25) if change == "stop" else (2.0, 1.30000)
        pos.reconstruct_entry_order(pine_id="L", side="buy", qty=qty, limit=None, stop=stop)
        engine.sync(BAR_TS)
        engine.sync(BAR_TS + 60_000)
        assert b.entry_calls == []
        assert len(b.modify_entry_calls) == 1
        old, new = b.modify_entry_calls[0]
        assert (old.intent.qty, old.intent.stop) == (1.0, 1.30000)
        assert (new.intent.qty, new.intent.stop) == (qty, stop)


def __test_the_runner_retries_a_failed_restart_settle_before_the_first_script__(monkeypatch):
    """The first fresh bar retries a failed settle a bounded number of times, later bars once."""
    monkeypatch.setattr(script_runner, "STARTUP_RECONCILE_RETRY_BASE_S", 0.0)
    answers = [False, False, True]
    calls: list[int] = []

    class Engine:
        venue_writes_blocked = False

        @staticmethod
        def settle_restart_state(bar_ts_ms: int) -> bool:
            calls.append(bar_ts_ms)
            return answers.pop(0) if answers else False

    runner = SimpleNamespace(_restart_settle_waited=False)
    script_runner.ScriptRunner._settle_restart_before_script(
        runner, Engine(), BAR_TS)  # type: ignore[arg-type]
    assert calls == [BAR_TS] * 3  # settled on the second retry, before the script

    calls.clear()
    script_runner.ScriptRunner._settle_restart_before_script(
        runner, Engine(), BAR_TS + 60_000)  # type: ignore[arg-type]
    assert calls == [BAR_TS + 60_000]  # later bars: one attempt, the sync retries

    fresh = SimpleNamespace(_restart_settle_waited=False)
    calls.clear()
    script_runner.ScriptRunner._settle_restart_before_script(
        fresh, Engine(), BAR_TS)  # type: ignore[arg-type]
    assert calls == [BAR_TS] * (1 + script_runner.RESTART_SETTLE_RETRIES)  # bounded


# --- Restart-cancel matrix: an unsettled restart ends like a settled one ---

_RESTART_CANCEL_SHAPES = {
    # leg ids, then (leg id, intent key, exit id, tp, sl) per ownership row
    "single": (("1",), (("1", "X\0L", "X", 120.0, 90.0),)),
    "merged": (("1",), (("1", "X\0L", "X", 120.0, 90.0), ("1", "Y\0L", "Y", 130.0, 85.0))),
    "pyramided": (("1", "2"), (("1", "X\0L", "X", 120.0, 90.0),
                               ("2", "X\0L", "X", 120.0, 90.0))),
}


def _restart_cancel_superseded(rows, cancel: str | None, action: str) -> list[tuple]:
    """The ownership rows of a matrix shape whose exit the script cancels or replaces."""
    return [row for row in rows
            if cancel is None or cancel == row[2] or (action == "same" and row[1] == "X\0L")]


def _restart_cancel_matrix_run(tmp_path, monkeypatch, *, shape: str, cancel: str | None,
                               action: str, outcome: str | None,
                               place_next_bar: bool) -> dict:
    """One restart-cancel scenario through the real engine; ``outcome=None`` is the baseline.

    The baseline settles the restart before the first-bar script. The other
    outcomes leave it unsettled while the script runs: ``same_bar`` settles in
    the bar's sync, ``later`` two bars later (the script acts on the next bar),
    ``retire_fault`` / ``reconstruct_fault`` hit a store failure in the middle of
    the cancelled-owner retirement / the book rebuild of the first settling
    sync, and settle on the next one. The script cancels on the first bar and
    places on it, or on the next bar with ``place_next_bar``.
    """
    legs, rows = _RESTART_CANCEL_SHAPES[shape]
    run_dir = tmp_path / f"{outcome or 'baseline'}"
    run_dir.mkdir()
    with BrokerStore(run_dir / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        for n, (leg_id, intent_key, exit_id, tp, sl) in enumerate(rows):
            _create_bracket_ownership_row(
                ctx, coid=f"bo:{intent_key}:{leg_id}", symbol=SYMBOL, side="sell", qty=2.0,
                intent_key=intent_key, pine_entry_id=exit_id, from_entry="L",
                leg_id=leg_id, attach_coid=f"t-attach-{n}",
                tp_price=tp, sl_price=sl, trail_price=None, trail_offset=None,
                oca_name=None, oca_type=None,
            )
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg(leg_id, "buy", 2.0) for leg_id in legs]
        sent: list[tuple[str, tuple]] = []
        real_amend = b.amend_bracket

        async def amend_bracket(symbol, leg_id, *, side, tp_price, sl_price,
                                trail_offset, qty, coid):
            sent.append((coid, (leg_id, tp_price, sl_price)))
            await real_amend(symbol, leg_id, side=side, tp_price=tp_price, sl_price=sl_price,
                             trail_offset=trail_offset, qty=qty, coid=coid)

        b.amend_bracket = amend_bracket  # type: ignore[method-assign]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )

        faults: list[str] = []
        if outcome == "retire_fault":
            real_update = _one_way_emulator.update_bracket_ownership_state
            updates = [0]
            # Inside the pre-replay pass: its second row write, or its only one
            fail_at = 2 if len(_restart_cancel_superseded(rows, cancel, action)) >= 2 else 1

            def update_bracket_ownership_state(*args, **kwargs):
                updates[0] += 1
                if updates[0] == fail_at and not faults:
                    faults.append("retire")
                    raise sqlite3.OperationalError("disk I/O error")
                return real_update(*args, **kwargs)

            monkeypatch.setattr(_one_way_emulator, "update_bracket_ownership_state",
                                update_bracket_ownership_state)
        if outcome == "reconstruct_fault":
            real_partial = engine._reconstruct_partial_bracket_exits  # type: ignore[attr-defined]

            def reconstruct_partial_bracket_exits():
                if not faults:
                    faults.append("reconstruct")
                    raise sqlite3.OperationalError("disk I/O error")
                return real_partial()

            engine._reconstruct_partial_bracket_exits = (  # type: ignore[attr-defined]
                reconstruct_partial_bracket_exits)

        def script_cancel():
            if cancel is None:
                pos._cancel_all_orders()
            else:
                pos._remove_order_by_id(cancel)

        def script_place():
            if action == "same":
                pos.exit_orders[("X", "L")] = _exit_order("L", -2.0, "X", limit=125.0, stop=95.0)
            elif action == "other":
                pos.exit_orders[("X", "OTHER")] = _exit_order(
                    "OTHER", -1.0, "X", limit=130.0, stop=80.0)
            elif action == "new":
                pos.exit_orders[("Z", "L")] = _exit_order("L", -2.0, "Z", limit=125.0, stop=95.0)

        if outcome is None:
            assert engine.settle_restart_state(BAR_TS) is True
        else:
            b.raise_on_next_get_open_orders = ExchangeConnectionError("socket closed")
            assert engine.settle_restart_state(BAR_TS) is False
        writes_before_script = len(sent)
        script_cancel()
        if not place_next_bar:
            script_place()
        if outcome == "later":
            b.raise_on_next_get_open_orders = ExchangeConnectionError("socket closed")
        engine.sync(BAR_TS)
        if place_next_bar:
            script_place()
        if outcome == "later":
            b.raise_on_next_get_open_orders = ExchangeConnectionError("socket closed")
        engine.sync(BAR_TS + 60_000)
        engine.sync(BAR_TS + 120_000)
        engine.sync(BAR_TS + 180_000)
        assert engine._pine_bracket_reconstruct_done is True  # type: ignore[attr-defined]
        assert pos.restart_cancels is None
        assert not engine.quarantined
        if outcome == "reconstruct_fault" or (
                outcome == "retire_fault" and _restart_cancel_superseded(rows, cancel, action)):
            assert faults, "the store fault was never reached"
        book = {key: (order.limit, order.stop) for key, order in pos.exit_orders.items()}
        owners = sorted((
            (row.intent_key, (row.extras or {}).get(_EXTRAS_KEY_BRACKET_OWN_LEG_ID),
             (row.extras or {}).get(_EXTRAS_KEY_BRACKET_OWN_TP),
             (row.extras or {}).get(_EXTRAS_KEY_BRACKET_OWN_SL))
            for row in _iter_active_bracket_ownerships(ctx)
        ), key=repr)
        # A write sent again under its coid (a retry after a store failure)
        # is one write
        distinct: list[tuple] = []
        coids: dict[tuple[str, str], set] = {}
        for n, (coid, write) in enumerate(sent):
            coids.setdefault((coid, write[0]), set()).add(write)
            if (coid, write) not in sent[:n]:
                distinct.append(write if n >= writes_before_script else ("pre",) + write)
        result = {
            "pre_script": [write[1:] for write in distinct if write[0] == "pre"],
            "writes": [write for write in distinct if write[0] != "pre"],
            "other_writes": (len(b.entry_calls), len(b.exit_calls), len(b.close_calls),
                             len(b.cancel_calls), list(b.close_leg_calls),
                             list(b.place_leg_calls)),
            "venue": {leg_id: levels[:2] for leg_id, levels in b.leg_brackets.items()},
            "book": book,
            "owners": owners,
            "coids": coids,
        }
        ctx.close()
        monkeypatch.undo()
        return result


@pytest.mark.parametrize("outcome", ["same_bar", "later", "retire_fault", "reconstruct_fault"])
@pytest.mark.parametrize("action", ["none", "same", "other", "new"])
@pytest.mark.parametrize("cancel", ["X", "L", None], ids=["exit", "entry", "all"])
@pytest.mark.parametrize("shape", list(_RESTART_CANCEL_SHAPES))
def __test_an_unsettled_restart_cancel_ends_like_a_settled_one__(
        tmp_path, monkeypatch, shape, cancel, action, outcome):
    """A cancel issued while the restart is unsettled sends what a settled restart would.

    The baseline settles the restart before the first-bar script. Against it,
    the unsettled run sends the same venue writes apart from order (minus the
    replay's re-assert of levels the script then replaced), never a level the
    script cancelled, no coid for two different writes, and ends with the same
    venue protection, Pine book and ownership rows.
    """
    base = _restart_cancel_matrix_run(tmp_path, monkeypatch, shape=shape, cancel=cancel,
                                      action=action, outcome=None,
                                      place_next_bar=outcome == "later")
    run = _restart_cancel_matrix_run(tmp_path, monkeypatch, shape=shape, cancel=cancel,
                                     action=action, outcome=outcome,
                                     place_next_bar=outcome == "later")
    # A leg one of whose owners the script cancelled or replaced: what the
    # baseline's replay re-asserted there before the script is superseded, so
    # the unsettled run never sends it; every other write is the baseline's.
    _legs, rows = _RESTART_CANCEL_SHAPES[shape]
    superseded = {row[0] for row in _restart_cancel_superseded(rows, cancel, action)}
    expected = base["writes"] + [write for write in base["pre_script"]
                                 if write[0] not in superseded]
    cancelled = [write for write in base["pre_script"]
                 if write[0] in superseded and write not in base["writes"]]
    assert run["pre_script"] == []
    assert not collections.Counter(run["writes"]) - collections.Counter(expected)
    assert not any(write in cancelled for write in run["writes"])
    assert run["other_writes"] == base["other_writes"]
    assert all(len(sent) == 1 for sent in run["coids"].values()), run["coids"]
    assert run["venue"] == base["venue"]
    assert run["book"] == base["book"]
    assert run["owners"] == base["owners"]


def _seed_live_entry_order_row(ctx, *, coid: str, order_id: str, pine_id: str,
                               side: str = "buy", qty: float = 1.0) -> None:
    """Journal a live entry working-order row the way a plugin's ``_persist_entry``
    would — keyed by ``pine_entry_id`` with the broker order id, no ``from_entry``
    (a bare entry, not a bracket leg). The restart entry reconstruction reads this
    to reverse-map the live order back to its Pine id."""
    ctx.upsert_order(
        coid, symbol=SYMBOL, side=side, qty=qty, state='confirmed',
        intent_key=pine_id, pine_entry_id=pine_id,
        exchange_order_id=order_id, extras={'order_id': order_id},
    )


def _live_stop_entry_order(coid: str, *, order_id: str, stop: float,
                           side: str = "buy") -> ExchangeOrder:
    """A broker-side OPEN STOP entry working order carrying ``coid`` — the shape
    ``get_open_orders`` surfaces for a resting ``strategy.entry(..., stop=X)``."""
    return ExchangeOrder(
        id=order_id, symbol=SYMBOL, side=side,
        order_type=OrderType.STOP, qty=1.0, filled_qty=0.0,
        remaining_qty=1.0, price=None, stop_price=stop,
        average_fill_price=None, status=OrderStatus.OPEN,
        timestamp=0.0, fee=0.0, fee_currency="",
        client_order_id=coid,
    )


def __test_cancel_only_restart_retires_reconstructed_entry__(tmp_path):
    """A cancel-only restart retires the reconstructed live entry instead of stranding it.

    The reported cTrader stall: phase A placed a distant STOP entry and stopped
    cleanly; phase B (same run identity) reloads its persisted phase and issues
    ``strategy.cancel`` WITHOUT re-declaring the entry. Because a fresh process
    starts with an empty Pine order book, the cancel used to no-op and the live
    order was neither adopted nor cancelled — :meth:`_hydrate_restart_entry_adoptions`
    only binds an entry the script RE-declares. Reconstructing the working order
    pre-script (in :meth:`settle_restart_state`) gives the cancel a target: the
    diff's entry-orphan sweep retires the live broker order.
    """

    live_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        _seed_live_entry_order_row(ctx, coid=live_coid, order_id="wo-1", pine_id="L")
        b = MockBroker()
        b.open_orders = [_live_stop_entry_order(live_coid, order_id="wo-1", stop=1.30000)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        # Fresh process: the Pine order book is empty until reconstruction.
        assert "L" not in pos.entry_orders
        # settle runs BEFORE the first-bar script -> rebuilds the entry so the
        # script's cancel can act on a populated book.
        engine.settle_restart_state(BAR_TS)
        assert "L" in pos.entry_orders  # reconstructed pre-script
        assert pos.entry_orders["L"].stop == 1.30000  # STOP level restored
        assert engine._order_mapping["L"] == ["wo-1"]  # type: ignore[attr-defined]

        # The first-bar script issues strategy.cancel -> the entry is removed
        # and NOT re-declared.
        del pos.entry_orders["L"]
        engine.sync(BAR_TS)

        # The reconstructed entry's live order is cancelled at the venue; no
        # duplicate entry was ever dispatched.
        assert len(b.entry_calls) == 0
        assert len(b.cancel_calls) == 1
        assert "L" not in engine._order_mapping  # type: ignore[attr-defined]
        assert engine._restart_reconstructed_entry_keys == {}  # type: ignore[attr-defined]


def __test_cancel_only_restart_kept_entry_is_adopted_not_cancelled__(tmp_path):
    """A reconstructed working order the script leaves standing is adopted, not cancelled.

    The counterpart to the cancel-only case: a persistent Pine entry the script
    does not re-emit (nor cancel) must survive the restart. Reconstruction seeds
    the order book and mapping; the first post-restart diff routes it through the
    cross-restart adoption branch, which pins the live order as the active intent
    and dispatches nothing. The entry-orphan sweep must NOT fire.
    """

    live_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        _seed_live_entry_order_row(ctx, coid=live_coid, order_id="wo-1", pine_id="L")
        b = MockBroker()
        b.open_orders = [_live_stop_entry_order(live_coid, order_id="wo-1", stop=1.30000)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        engine.settle_restart_state(BAR_TS)
        assert "L" in pos.entry_orders  # reconstructed pre-script

        # The first-bar script leaves the entry standing (persistent Pine order).
        engine.sync(BAR_TS)

        # The live order is adopted, not re-dispatched, and not cancelled.
        assert len(b.entry_calls) == 0
        assert len(b.cancel_calls) == 0
        assert engine._order_mapping["L"] == ["wo-1"]  # type: ignore[attr-defined]
        assert "L" in engine._active_intents  # type: ignore[attr-defined]
        assert engine._restart_reconstructed_entry_keys == {}  # type: ignore[attr-defined]


def __test_rotated_restart_cancels_predecessor_tag_working_order__(tmp_path):
    """A rotated restart owns its predecessor's resting entry and cancels it when dropped.

    The reported cTrader rotation incident: the previous instance (tag
    ``prev``) left a STOP entry resting and stopped cleanly; the next instance
    of the same logical run loads a different script, so its own tag differs.
    The journal adopts the row and the envelope anchor under the shared run,
    but the restart scan used to admit only live orders under the CURRENT
    tag, so the resting order was neither reconstructed nor cancelled. When
    the new script later re-emitted the same entry id, the persisted anchor
    rebuilt the predecessor's COID onto a fresh MARKET dispatch while the
    STOP stayed working — it filled an hour later into an unmanaged leg.
    """

    prev_coid = build_client_order_id(
        run_tag="prev", pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        ctx.record_envelope(key="L", bar_ts_ms=BAR_TS, retry_seq=0, run_tag="prev")
        _seed_live_entry_order_row(ctx, coid=prev_coid, order_id="wo-1", pine_id="L")
        b = MockBroker()
        b.open_orders = [_live_stop_entry_order(prev_coid, order_id="wo-1", stop=1.30000)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        engine.settle_restart_state(BAR_TS)
        assert "L" in pos.entry_orders  # the predecessor's order is reconstructed
        assert engine._order_mapping["L"] == ["wo-1"]  # type: ignore[attr-defined]

        # The rotated script never declares L on its first bar.
        del pos.entry_orders["L"]
        engine.sync(BAR_TS)

        assert len(b.entry_calls) == 0
        assert len(b.cancel_calls) == 1
        assert "L" not in engine._order_mapping  # type: ignore[attr-defined]

        # A later re-emission of L mints a fresh entry: nothing of the
        # predecessor's dispatch identity leaks onto it.
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=1.20000)
        engine.sync(BAR_TS + 60_000)
        assert len(b.entry_calls) == 1
        assert b.entry_calls[0].client_order_id(KIND_ENTRY) != prev_coid


def __test_rotated_restart_adopts_predecessor_tag_order_by_position_alias__(tmp_path):
    """A re-declared entry binds to the predecessor's order keyed by a position alias.

    A re-declared entry binds to the predecessor's live order even when the journal row keys
    it by a position alias (cTrader shape) — no duplicate dispatch, and the bound envelope
    carries the live order's own tag.
    """

    prev_coid = build_client_order_id(
        run_tag="prev", pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        ctx.record_envelope(key="L", bar_ts_ms=BAR_TS, retry_seq=0, run_tag="prev")
        # cTrader reserves the positionId for a pending order and keys the row
        # by it; the venue order id lives in ``extras`` only.
        ctx.upsert_order(
            prev_coid, symbol=SYMBOL, side="buy", qty=1.0, state='confirmed',
            intent_key="L", pine_entry_id="L",
            exchange_order_id="pos-9", extras={'order_id': "wo-1", 'position_id': "pos-9"},
        )
        b = MockBroker()
        b.open_orders = [_live_stop_entry_order(prev_coid, order_id="wo-1", stop=1.30000)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        engine.settle_restart_state(BAR_TS)
        assert "L" in pos.entry_orders
        assert pos.entry_orders["L"].stop == 1.30000

        # The rotated script leaves the entry standing.
        engine.sync(BAR_TS)

        assert len(b.entry_calls) == 0
        assert len(b.cancel_calls) == 0
        assert engine._order_mapping["L"] == ["wo-1"]  # type: ignore[attr-defined]
        assert "L" in engine._active_intents  # type: ignore[attr-defined]
        envelope = engine._envelopes["L"]  # type: ignore[attr-defined]
        assert envelope.client_order_id(KIND_ENTRY) == prev_coid


def __test_restart_close_cancels_partially_filled_entry_residual_first__(tmp_path):
    """A keyed close replaces, rather than preserves, a reconstructed entry.

    A partially filled working entry owns both live exposure and an unfilled
    residual. After restart, ``strategy.close(entry_id)`` must cancel that
    run-owned residual before dispatching the position close. A foreign
    working order in the same venue snapshot is never reconstructed or
    targeted.
    """

    live_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    own = ExchangeOrder(
        id="wo-own", symbol=SYMBOL, side="buy",
        order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.4,
        remaining_qty=0.6, price=1.1, stop_price=None,
        average_fill_price=1.1, status=OrderStatus.PARTIALLY_FILLED,
        timestamp=0.0, fee=0.0, fee_currency="", client_order_id=live_coid,
    )
    foreign = replace(
        own,
        id="wo-foreign",
        client_order_id="foreign-client-order-id",
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            _restart_identity(), script_source="src", script_path="t025.py",
        )
        _seed_live_entry_order_row(
            ctx, coid=live_coid, order_id="wo-own", pine_id="L",
        )
        ctx.set_filled(live_coid, 0.4)
        b = MockBroker()
        b.open_orders = [own, foreign]
        pos = BrokerPosition()
        pos.size = 0.4
        pos.sign = 1.0
        pos.avg_price = 1.1
        pos.reconstruct_parent_trade(
            entry_id="L", size=0.4, entry_price=1.1,
        )
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )

        engine.settle_restart_state(BAR_TS)
        assert engine._order_mapping["L"] == ["wo-own"]  # type: ignore[attr-defined]
        pos.exit_orders[("Close entry(s) order L", "L")] = _exit_order(
            "L", -0.4, "Close entry(s) order L",
        )

        engine.sync(BAR_TS)

        assert len(b.cancel_calls) == 1
        assert b.cancel_calls[0].intent.pine_id == "L"
        assert len(b.close_calls) == 1
        assert b.close_calls[0].intent.qty == 0.4
        assert all(
            call.intent.pine_id != "foreign-client-order-id"
            for call in b.cancel_calls
        )


def __test_settle_restart_state_skips_when_already_reconstructed__(tmp_path):
    """Once reconstruction has latched, settle_restart_state is an immediate no-op.

    Guards the steady-state contract: the script runner calls
    :meth:`settle_restart_state` every bar before the script, and once the
    one-time restart reconstruction is done it must do zero work — no replay, no
    reconstruction, no ``get_open_orders`` — so steady-state bars pay nothing and
    the per-bar ``verify`` runs only in :meth:`sync`.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)  # a reconstructable bracket exists in the ledger
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine._pine_bracket_reconstruct_done = True  # type: ignore[attr-defined]
        engine.settle_restart_state(BAR_TS)
        # Early-returned: the ledger bracket was NOT reconstructed and the live
        # leg was NOT re-asserted.
        assert ("X", "L") not in pos.exit_orders
        assert b.amend_calls == []


def __test_restart_reconstruction_restores_oca_cancel_group__(tmp_path):
    """A reconstructed one-way bracket carries the OCA group it was emitted under.

    The persist-first ownership ledger records the exit's ``oca_name`` /
    ``oca_type``; without it the rebuilt Pine ``Order`` would have no OCA group,
    so an explicit ``oca_type='cancel'`` cross-bracket cascade (the engine's job
    when ``oca_cancel`` is SOFTWARE) would silently stop firing after a restart.
    Reconstruction restores both so ``build_intents`` re-derives the same group.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx, oca_name="G", oca_type="cancel")
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        b.capabilities = ExchangeCapabilities(oca_cancel=CapabilityLevel.SOFTWARE)
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine.sync(BAR_TS)
        order = pos.exit_orders[("X", "L")]
        assert order.oca_name == "G"  # group name restored on the Pine Order
        assert str(order.oca_type) == "cancel"  # cancel type restored
        # build_intents re-derives the same group on the adopted intent.
        intent = engine.active_intents["X\0L"]
        assert intent.oca_name == "G"
        assert intent.oca_type == "cancel"


def __test_restart_reconstruction_without_oca_metadata_is_groupless__(tmp_path):
    """A row persisted before the OCA keys existed reconstructs as a groupless exit.

    Graceful-degradation guard: an old ownership row carries no ``oca_name`` /
    ``oca_type``, so reconstruction leaves the rebuilt exit without an OCA group
    (a single-member synthetic reduce group is a cascade no-op, so the only thing
    ever lost is an explicit group) — and never raises over the missing keys.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)  # no oca_name / oca_type
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine.sync(BAR_TS)
        order = pos.exit_orders[("X", "L")]
        assert order.oca_name is None  # no group on a pre-OCA-keys row
        assert engine.active_intents["X\0L"].oca_name is None


def __test_restart_one_way_multi_leg_grouped_into_one_order__(tmp_path):
    """A bracket replicated onto several hedged legs rebuilds as ONE exit, mapping every leg."""
    # The emulator writes one ownership row per position-side leg, all sharing
    # the exit's intent_key with identical levels. Reconstruction must collapse
    # them into a single Pine exit Order and seed _order_mapping with every leg.
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx, leg_id="1")
        _persist_bracket_ownership(ctx, leg_id="2")
        _persist_bracket_ownership(ctx, leg_id="3")
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0), _pleg("2", "buy", 2.0),
                      _pleg("3", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine.sync(BAR_TS)
        assert len([k for k in pos.exit_orders if k == ("X", "L")]) == 1  # one Order
        assert sorted(engine._order_mapping["X\0L"]) == [
            "bracket:1", "bracket:2", "bracket:3"]
        assert all(("1", None, None) != c and ("2", None, None) != c
                   and ("3", None, None) != c for c in b.amend_calls)  # no clears


def __test_restart_reconstructed_bracket_modify_not_duplicate__(tmp_path):
    """After a restart adopts a bracket, a changed TP on the next bar amends — not re-attaches."""
    # Reconstruction + adoption pins the intent in _active_intents, so the normal
    # diff handles a subsequent level change as a modify of the live bracket
    # rather than a fresh duplicate attach.
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_bracket_ownership(ctx)
        b = MockBroker()
        b.position_port = b
        b.raw_legs = [_pleg("1", "buy", 2.0)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine.sync(BAR_TS)  # adopt
        b.amend_calls.clear()
        # The script now emits the same exit with a raised TP on the next bar.
        pos.exit_orders[("X", "L")] = _exit_order("L", -2.0, "X", limit=130.0, stop=90.0)
        engine.sync(BAR_TS + 60_000)
        # The live leg's bracket is amended to the new TP; never cleared to None.
        assert ("1", 130.0, 90.0) in b.amend_calls
        assert ("1", None, None) not in b.amend_calls
