"""
Software partial brackets: stale legs, scale-out, held partial closes
"""
import asyncio
import collections
import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pynecore.core.broker.exceptions import OrderSkippedByPlugin
from pynecore.core.broker.idempotency import KIND_ENTRY, build_client_order_id
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import OrderSyncEngine, _PartialBracketModifyDeferred
from pynecore.core.broker.models import INTENT_KEY_SEP, ExitIntent, OcaType, LegType
from pynecore.core.broker.native_failsafe_manager import FailsafeHealth
from pynecore.core.broker.software_partial_bracket_engine import PartialBracketLeg
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.store_helpers import (
    EXTRAS_KEY_CLOSE_FAN_VOLUME as _EXTRAS_KEY_CLOSE_FAN_VOLUME,
    EXTRAS_KEY_CLOSE_REQUESTED_VOLUME as _EXTRAS_KEY_CLOSE_REQUESTED_VOLUME,
    EXTRAS_KEY_REJECTED_ON_ABSENCE as _EXTRAS_KEY_REJECTED_ON_ABSENCE,
    STATE_REJECTED as _STATE_REJECTED,
    create_close_leg_row as _create_close_leg_row,
    create_engine_trigger_partial_leg_row as _create_engine_trigger_partial_leg_row,
    finish_close_leg_row as _finish_close_leg_row,
    LEG_KIND_SL_PARTIAL as _LEG_KIND_SL_PARTIAL,
    LEG_KIND_TP_PARTIAL as _LEG_KIND_TP_PARTIAL,
    LEG_STATE_ARMED as _LEG_STATE_ARMED,
    LEG_STATE_TRIGGERING as _LEG_STATE_TRIGGERING,
    create_engine_trigger_partial_leg_row,
    LEG_KIND_TP_PARTIAL,
    LEG_KIND_SL_PARTIAL,
    LEG_KIND_TRAIL_PARTIAL,
    LEG_STATE_ARMED,
    LEG_STATE_TRIGGERING,
)

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _open_long_with_bracket,
    _restart_identity,
    _software_partial_broker,
)
from ._storage_scenarios import (
    _software_partial_native_exit_broker,
    _ACKED_CLOSE_MODES,
    _run_partial_bracket_fault_scenario,
)


def _persist_partial_leg(ctx, *, leg_kind, leg_state="armed",
                         intent_key="X\0L", pine_id="X", from_entry="L",
                         qty=0.4, intent_partial_qty=0.4, trigger_level=None,
                         trigger_offset=None, trail_activation_level=None,
                         oca_group=None, oca_type=None,
                         parent_entry_dispatch_ref="parent-ref"):
    create_engine_trigger_partial_leg_row(
        ctx, coid=f"pl-test:{pine_id}:{from_entry}:{leg_kind}", symbol=SYMBOL,
        side="sell", qty=qty, intent_key=intent_key, pine_entry_id=pine_id,
        from_entry=from_entry, leg_kind=leg_kind, leg_state=leg_state,
        parent_pine_entry_id=from_entry,
        parent_entry_dispatch_ref=parent_entry_dispatch_ref,
        intent_partial_qty=intent_partial_qty, trigger_level=trigger_level,
        trigger_offset=trigger_offset,
        trail_activation_level=trail_activation_level,
        oca_group=oca_group, oca_type=oca_type,
    )


def __test_recover_adopted_parent_entry_id_from_partial_legs__(tmp_path):
    """Startup parent-id recovery folds in the partial-leg ledger, not only one-way rows.

    A partial-only restart has no one-way ownership rows, so without reading the
    partial-leg ledger the seeded parent trade keeps the synthetic id and the
    exit's ``from_entry`` finds no match — ``build_intents`` then reads a zero
    parent total and misclassifies the bracket as whole-row.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_TP_PARTIAL, trigger_level=120.0)
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_SL_PARTIAL, trigger_level=90.0)
        engine = OrderSyncEngine(
            broker=_software_partial_broker(), position=BrokerPosition(),  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        assert engine._recover_adopted_parent_entry_id(1.0) == "L"  # type: ignore[attr-defined]


def __test_restart_reconstructs_partial_bracket_exit__(tmp_path):
    """The replayed partial legs rebuild a single Pine exit Order in exit_orders.

    Mirrors the one-way reconstruction: the in-memory leg ledger that
    ``restart_replay`` rebuilds is invisible to ``build_intents`` until the
    Pine-side exit is re-installed. The TP/SL trigger levels, the partial qty,
    and the OCA group are restored onto one combined exit.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_TP_PARTIAL, trigger_level=120.0,
                             oca_group="__partial_exit_X_L__", oca_type="cancel")
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_SL_PARTIAL, trigger_level=90.0,
                             oca_group="__partial_exit_X_L__", oca_type="cancel")
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=_software_partial_broker(), position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine._reconstruct_partial_bracket_exits()  # type: ignore[attr-defined]
        order = pos.exit_orders[("X", "L")]
        assert abs(order.size) == 0.4  # partial qty, not the parent total
        assert order.limit == 120.0  # tp from the TP leg's trigger_level
        assert order.stop == 90.0  # sl from the SL leg's trigger_level
        assert order.oca_name == "__partial_exit_X_L__"
        assert str(order.oca_type) == "cancel"


def __test_restart_reconstructs_partial_active_trail_leg__(tmp_path):
    """An active trail leg re-derives as a TRAIL leg (trail_price falls back to the moving stop).

    A pre-activation trail carries ``trail_activation_level``; an already-active
    trail has cleared it and tracks the live moving stop in ``trigger_level``.
    Either way the rebuilt Order must keep a non-None ``trail_price`` so
    ``_enumerate_engine_trigger_legs`` emits a trail leg and the adoption
    branch's leg-kind completeness check matches (the value is inert once the
    live leg is adopted).
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_TRAIL_PARTIAL,
                             trigger_level=95.0, trigger_offset=5.0,
                             trail_activation_level=None)
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=_software_partial_broker(), position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine._reconstruct_partial_bracket_exits()  # type: ignore[attr-defined]
        order = pos.exit_orders[("X", "L")]
        assert order.trail_price == 95.0  # active trail -> live moving stop
        assert order.trail_offset == 5.0


def __test_restart_partial_reconstruction_skips_pending_entry_group__(tmp_path):
    """A group still pending its parent entry is not reconstructed (no open position yet)."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_TP_PARTIAL,
                             leg_state="pending_entry", trigger_offset=20.0)
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_SL_PARTIAL,
                             leg_state="pending_entry", trigger_offset=10.0)
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=_software_partial_broker(), position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine._reconstruct_partial_bracket_exits()  # type: ignore[attr-defined]
        assert ("X", "L") not in pos.exit_orders


def __test_restart_partial_reconstruction_noop_when_not_software__(tmp_path):
    """Reconstruction only runs in the SOFTWARE partial mode; default UNSUPPORTED is a no-op."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_TP_PARTIAL, trigger_level=120.0)
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_SL_PARTIAL, trigger_level=90.0)
        b = MockBroker()  # default ExchangeCapabilities -> partial_qty_bracket_exit UNSUPPORTED
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos, symbol=SYMBOL,  # type: ignore[arg-type]
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine._reconstruct_partial_bracket_exits()  # type: ignore[attr-defined]
        assert ("X", "L") not in pos.exit_orders


def __test_restart_partial_bracket_adopted_not_swept__(tmp_path):
    """End-to-end: the first post-restart sync reconstructs, classifies partial, and ADOPTS the legs.

    Without reconstruction the orphan-leg sweep in :meth:`_diff_and_dispatch`
    would cancel the replayed legs (their intent_key is in neither
    ``_active_intents`` nor new_map). Reconstruction makes ``build_intents``
    re-derive the partial bracket; the parent ref matches the replayed legs and
    the leg set is complete, so the adoption branch pins the intent and the live
    legs survive instead of being torn down.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        parent_ref = build_client_order_id(
            run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
            kind=KIND_ENTRY, retry_seq=0,
        )
        # Persist the parent-entry envelope anchor so the engine's replay rebuilds
        # the SAME coid the legs were stamped with -> _resolve_parent_opening_ref
        # matches and the adoption branch does not treat the legs as stale.
        ctx.record_envelope("L", BAR_TS, 0, run_tag=RUN_TAG)
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_TP_PARTIAL, trigger_level=120.0,
                             parent_entry_dispatch_ref=parent_ref,
                             oca_group="__partial_exit_X_L__", oca_type="cancel")
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_SL_PARTIAL, trigger_level=90.0,
                             parent_entry_dispatch_ref=parent_ref,
                             oca_group="__partial_exit_X_L__", oca_type="cancel")
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=_software_partial_broker(), position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        # Adopted parent: open total 1.0 > partial 0.4 -> is_partial_qty_bracket.
        pos.size = 1.0
        pos.reconstruct_parent_trade(entry_id="L", size=1.0, entry_price=100.0)
        engine.sync(BAR_TS)
        assert ("X", "L") in pos.exit_orders  # Pine-side exit rebuilt
        assert "X\0L" in engine.active_intents  # adopted, not re-dispatched
        # The replayed legs survive the orphan sweep.
        assert engine._partial_bracket_engine.has_active_legs_for_intent("X\0L")  # type: ignore[attr-defined]


@pytest.mark.parametrize("held, cause", [
    (0.01, "the exit now covers the parent's whole open qty"),
    (0.0, "open_trades holds no row for the parent after a pyramided restart"),
])
def __test_partial_bracket_read_as_whole_row_keeps_its_legs__(caplog, held, cause):
    """An exit working as engine-trigger legs stays a partial bracket.

    Two 0.01 exits on a 0.02 parent: once the first fills, the builder reads the
    second, now equal to the 0.01 still held, as a whole-row exit (ctrader cycle
    365, no restart). A pyramided restart that seeds no row for the parent reads
    it so too. The live legs keep it partial, and the log names the cause.
    """
    engine, pos = _mk_engine(_software_partial_broker())
    if held:
        pos.record_fill(_fill_event('buy', held, 74_562.69, pine_id="L", xchg_id="seed-L"))
    engine._partial_bracket_engine.register_leg(PartialBracketLeg(  # type: ignore[attr-defined]
        coid="leg-tp", symbol=SYMBOL, pine_id="L-X2", from_entry="L",
        leg_kind=_LEG_KIND_TP_PARTIAL, leg_state=_LEG_STATE_ARMED, side='sell',
        qty=0.01, intent_key=f"L-X2{INTENT_KEY_SEP}L", parent_pine_entry_id="L",
        parent_entry_dispatch_ref="ref-L", intent_partial_qty=0.01,
        trigger_level=75_140.0,
    ))
    exit_intent = ExitIntent(
        pine_id="L-X2", from_entry="L", symbol=SYMBOL, side="sell", qty=0.01,
        tp_price=75_140.0, sl_price=73_870.0,
    )

    with caplog.at_level(logging.INFO):
        restored = engine._restore_partial_bracket_classification(  # type: ignore[attr-defined]
            [exit_intent])

    assert isinstance(restored[0], ExitIntent) and restored[0].is_partial_qty_bracket
    kept = [rec.getMessage() for rec in caplog.records
            if "kept the partial-qty classification" in rec.getMessage()]
    assert len(kept) == 1 and cause in kept[0], kept


def __test_restart_multi_parent_partial_brackets_adopted_not_converted__(tmp_path):
    """A pyramided (multi-parent) restart adopts every partial bracket, never converting one.

    Startup adoption of a position opened under several distinct ``from_entry``
    parents seeds a single synthetic ``__adopted_startup__`` trade (the parent id
    cannot be collapsed into one), so each real ``from_entry`` carries no
    ``open_trades`` row and ``build_intents`` reads ``parent_total_qty == 0`` —
    misclassifying every partial bracket as a whole-row exit. Left uncorrected the
    dispatch else-branch fires the ``partial_to_whole_row_conversion`` cleanup and
    cancels the replayed legs, rewriting the live software protection. The leg
    ledger is authoritative: ``_restore_partial_bracket_classification``
    re-flags the exits as partial so the adoption branch pins each one and the
    live legs of BOTH parents survive.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        for parent in ("L1", "L2"):
            ref = build_client_order_id(
                run_tag=RUN_TAG, pine_id=parent, bar_ts_ms=BAR_TS,
                kind=KIND_ENTRY, retry_seq=0,
            )
            ctx.record_envelope(parent, BAR_TS, 0, run_tag=RUN_TAG)
            for leg_kind, level in (
                (LEG_KIND_TP_PARTIAL, 120.0), (LEG_KIND_SL_PARTIAL, 90.0),
            ):
                _persist_partial_leg(
                    ctx, leg_kind=leg_kind, trigger_level=level,
                    intent_key=f"TP\0{parent}", pine_id="TP", from_entry=parent,
                    parent_entry_dispatch_ref=ref,
                    oca_group=f"__partial_exit_TP_{parent}__", oca_type="cancel",
                )
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=_software_partial_broker(), position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        # Multi-parent adoption result: the net size lives under one synthetic
        # trade, so neither real from_entry has an open_trades row and
        # build_intents classifies both partial brackets as whole-row.
        pos.size = 2.0
        pos.reconstruct_parent_trade(
            entry_id="__adopted_startup__", size=2.0, entry_price=100.0,
        )
        engine.sync(BAR_TS)
        for parent in ("L1", "L2"):
            key = f"TP\0{parent}"
            assert ("TP", parent) in pos.exit_orders  # Pine-side exit rebuilt
            assert key in engine.active_intents  # adopted, not converted
            # The replayed legs survive — no partial_to_whole_row_conversion.
            assert engine._partial_bracket_engine.has_active_legs_for_intent(key)  # type: ignore[attr-defined]


def __test_stale_replayed_legs_retire_their_foreign_failsafe_state__(tmp_path):
    """Cancelling stale replayed legs retires their foreign parent's §2.6.7 state.

    The restart replay registers a DEGRADING fail-safe state for EACH
    replayed leg's ``parent_entry_dispatch_ref`` — including a PRIOR
    run's parent when the script re-used the ``from_entry`` (measured:
    ctrader cycle 62, parent '099c-…'). The stale-parent branch cancels
    those legs, which evicts the only handle the retire walk uses to
    reach the foreign ref; without the explicit retire the state later
    hits DEGRADED (stale-window / confirmation-timeout) and
    ``block_new_entry`` drops every entry on the symbol for the rest of
    the process — on a flat book, with nothing left to protect.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        # The legs carry a PRIOR run's parent coid; this run's own anchor
        # for "L" resolves to a different coid -> stale-parent branch.
        foreign_ref = build_client_order_id(
            run_tag="dead", pine_id="L", bar_ts_ms=BAR_TS - 60_000,
            kind=KIND_ENTRY, retry_seq=0,
        )
        ctx.record_envelope("L", BAR_TS, 0, run_tag=RUN_TAG)
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_TP_PARTIAL, trigger_level=120.0,
                             parent_entry_dispatch_ref=foreign_ref,
                             oca_group="__partial_exit_X_L__", oca_type="cancel")
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_SL_PARTIAL, trigger_level=90.0,
                             parent_entry_dispatch_ref=foreign_ref,
                             oca_group="__partial_exit_X_L__", oca_type="cancel")
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=_software_partial_broker(), position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        pos.size = 1.0
        pos.reconstruct_parent_trade(entry_id="L", size=1.0, entry_price=100.0)
        engine.sync(BAR_TS)
        # The replay registered the foreign parent's state; the stale-leg
        # cancel must retire it so it can never degrade into a permanent
        # symbol-level entry gate.
        mgr = engine._native_failsafe_manager  # type: ignore[attr-defined]
        state = mgr.get_state(foreign_ref)
        assert state is not None
        assert state.health is FailsafeHealth.RETIRED
        assert not mgr.block_new_entry(
            symbol=SYMBOL, pine_id="L2", bar_ts_ms=BAR_TS,
        )


def _persist_stale_pending_legs(ctx, *, exit_id: str) -> None:
    """Two ``pending_entry`` legs for ``exit_id`` under parent ``L``, stamped with a
    ref this run never dispatched (a previous bot's parent)."""
    for leg_kind, level in ((LEG_KIND_TP_PARTIAL, 51_000.0), (LEG_KIND_SL_PARTIAL, 49_000.0)):
        _persist_partial_leg(
            ctx, leg_kind=leg_kind, leg_state="pending_entry", trigger_level=level,
            intent_key=f"{exit_id}\0L", pine_id=exit_id, from_entry="L",
            parent_entry_dispatch_ref="prev-run:L:e0",
            oca_group=f"__partial_exit_{exit_id}_L__", oca_type="cancel",
        )


def __test_partial_trigger_close_skipped_by_plugin_logs_warning_and_rearms__(caplog):
    """A plugin-declined partial trigger close logs one WARNING and the leg re-arms.

    A plugin decline of the engine-trigger partial close (the venue found the position
    already gone: the native fail-safe took it in the same tick) is one WARNING line, the
    leg re-arms with the skip reason, nothing halts.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)
    _open_long_with_bracket(b, engine, pos)
    leg = PartialBracketLeg(
        coid='leg-sl', symbol=SYMBOL, pine_id='X1', from_entry='L',
        leg_kind=LEG_KIND_SL_PARTIAL, leg_state=LEG_STATE_TRIGGERING,
        side='sell', qty=0.5, intent_key="X1\0L", parent_pine_entry_id='L',
        parent_entry_dispatch_ref='parent-coid', intent_partial_qty=0.5,
        trigger_level=49_900.0, oca_group=None, oca_type=None,
    )
    pbe = engine._partial_bracket_engine  # type: ignore[attr-defined]
    pbe._legs[leg.key] = leg
    pbe._legs_by_parent.setdefault((leg.symbol, leg.from_entry), set()).add(leg.key)
    b.raise_on_next_close = OrderSkippedByPlugin(
        "execute_close: the position closed before the close landed "
        "(POSITION_NOT_FOUND) for symbol 'BTCUSDT'; nothing to close",
        intent_key="__pyne_partial_trigger__X1\0L\0sl_partial",
        reason='nothing_to_close',
    )
    with caplog.at_level(logging.WARNING, logger="pyne_core_logger"):
        engine._dispatch_partial_bracket_close(leg)  # type: ignore[attr-defined]
    assert len(b.close_calls) == 1
    assert not engine.quarantined
    assert leg.leg_state == LEG_STATE_ARMED
    assert leg.extras['trigger_failed_reason'] == 'plugin_skipped:nothing_to_close'
    records = [r for r in caplog.records if 'partial bracket close skipped' in r.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert 'nothing to close' in records[0].getMessage()
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def __test_stale_pending_partial_legs_retired_on_new_parent_fill_deferred_whole_row_exit__(tmp_path):
    """A new parent fill retires stale pending partial legs so a whole-row exit goes out.

    Measured live (bybit-inverse cycle 52): a previous bot left ``pending_entry`` partial
    legs under ``L``; the lane's next bot re-used the ``L`` entry id with a tick-deferred
    whole-row exit. The legs are not orphan-swept (all pending) and nothing cascades them
    (the adopted parent was flattened by a reversal close), so at the new parent's fill they
    counted as an active partial bracket: the deferred whole-row exit was refused with a
    RuntimeError and the run died. The fill must retire the stale legs, retire their
    fail-safe state, and let the whole-row exit dispatch.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_stale_pending_legs(ctx, exit_id="S-X1")
        b = _software_partial_native_exit_broker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0)
        pos.exit_orders[("L-X", "L")] = _exit_order("L", -1.0, "L-X", loss_ticks=50.0)
        engine.sync(BAR_TS)
        assert len(b.entry_calls) == 1
        assert "L-X\0L" in engine.deferred_exits
        # Stale legs are still tracked: no fill has happened yet, the parent is
        # anchored but the legs' ref belongs to nobody in this run.
        assert engine._partial_bracket_engine.has_active_legs_for_intent("S-X1\0L")  # type: ignore[attr-defined]

        engine.on_order_event(_fill_event(
            "buy", qty=1.0, price=50_000.0, pine_id="L", leg=LegType.ENTRY,
        ))
        engine.sync(BAR_TS + 60_000)  # must not raise

        assert not engine.quarantined
        assert not engine._partial_bracket_engine.has_active_legs_for_intent("S-X1\0L")  # type: ignore[attr-defined]
        assert len(b.exit_calls) == 1, "whole-row exit did not dispatch on the new parent"
        assert b.exit_calls[0].intent.sl_price == 49_950.0
        assert "L-X\0L" in engine.active_intents
        assert "L-X\0L" not in engine.deferred_exits
        stale_state = engine._native_failsafe_manager.get_state("prev-run:L:e0")  # type: ignore[attr-defined]
        assert stale_state is None or stale_state.health is FailsafeHealth.RETIRED


def __test_stale_pending_partial_legs_retired_before_same_sync_whole_row_exit__(tmp_path):
    """Stale pending partial legs are retired at a same-sync whole-row exit dispatch.

    Absolute-level variant: the whole-row exit dispatches in the SAME sync as the parent
    entry (before any fill), so the stale legs are met at the whole-row dispatch guard
    itself. They must be retired there and the exit must land.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_stale_pending_legs(ctx, exit_id="S-X1")
        b = _software_partial_native_exit_broker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0)
        pos.exit_orders[("L-X", "L")] = _exit_order("L", -1.0, "L-X", stop=49_000.0)
        engine.sync(BAR_TS)  # must not raise

        assert not engine.quarantined
        assert len(b.entry_calls) == 1
        assert len(b.exit_calls) == 1, "whole-row exit refused by stale pending legs"
        assert "L-X\0L" in engine.active_intents
        assert not engine._partial_bracket_engine.has_active_legs_for_intent("S-X1\0L")  # type: ignore[attr-defined]


def __test_pending_partial_legs_of_the_current_parent_survive_the_stale_retire__(tmp_path):
    """Pending partial legs of the current parent survive the stale-leg retire.

    The retire must act only on a DEFINITE mismatch: legs stamped with the ref the parent
    currently resolves to are this run's own pending bracket and must stay.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        parent_ref = build_client_order_id(
            run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
            kind=KIND_ENTRY, retry_seq=0,
        )
        ctx.record_envelope("L", BAR_TS, 0, run_tag=RUN_TAG)
        for leg_kind, level in ((LEG_KIND_TP_PARTIAL, 120.0), (LEG_KIND_SL_PARTIAL, 90.0)):
            _persist_partial_leg(
                ctx, leg_kind=leg_kind, leg_state="pending_entry", trigger_level=level,
                parent_entry_dispatch_ref=parent_ref,
                oca_group="__partial_exit_X_L__", oca_type="cancel",
            )
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=_software_partial_native_exit_broker(), position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        # Resting limit parent, Pine has not re-emitted the exit yet this bar.
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=100.0)
        engine.sync(BAR_TS)
        assert engine._partial_bracket_engine.has_active_legs_for_intent("X\0L")  # type: ignore[attr-defined]


def __test_whole_row_exit_conflicting_with_live_partial_legs_is_skipped_not_fatal__(tmp_path, caplog):
    """A whole-row exit conflicting with live partial legs is skipped, never fatal.

    A genuine §12 #4 conflict (partial legs of THIS parent under another key, and Pine
    attaches a whole-row exit) is refused — but the run must not end on it: the exit is
    skipped with one ERROR per key and the partial protection stays.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        parent_ref = build_client_order_id(
            run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
            kind=KIND_ENTRY, retry_seq=0,
        )
        ctx.record_envelope("L", BAR_TS, 0, run_tag=RUN_TAG)
        for leg_kind, level in ((LEG_KIND_TP_PARTIAL, 120.0), (LEG_KIND_SL_PARTIAL, 90.0)):
            _persist_partial_leg(
                ctx, leg_kind=leg_kind, leg_state="pending_entry", trigger_level=level,
                parent_entry_dispatch_ref=parent_ref,
                oca_group="__partial_exit_X_L__", oca_type="cancel",
            )
        b = _software_partial_native_exit_broker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        pos.size = 1.0
        pos.reconstruct_parent_trade(entry_id="L", size=1.0, entry_price=100.0)
        pos.exit_orders[("Y", "L")] = _exit_order("L", -1.0, "Y", stop=90.0)

        def conflict_errors() -> list[logging.LogRecord]:
            return [
                rec for rec in caplog.records
                if rec.levelno == logging.ERROR and "whole-row exit" in rec.getMessage()
            ]

        with caplog.at_level(logging.ERROR, logger="pyne_core_logger"):
            engine.sync(BAR_TS)  # must not raise
            assert not engine.quarantined
            assert b.exit_calls == [], "conflicting whole-row exit was dispatched"
            assert "Y\0L" not in engine.active_intents
            assert engine._partial_bracket_engine.has_active_legs_for_intent("X\0L")  # type: ignore[attr-defined]
            assert len(conflict_errors()) == 1
            engine.sync(BAR_TS + 60_000)
            assert not engine.quarantined
            assert b.exit_calls == []
            assert len(conflict_errors()) == 1, "conflict escalated again for the same key"


def __test_helper_scale_out_engine(*, held_x1_tp: bool):
    """Two armed scale-out brackets ``L-X1`` / ``L-X2`` of 0.002 each on parent ``L``,
    as the partial bot keeps them; ``held_x1_tp`` holds ``L-X1``'s TP leg on a close
    the venue acknowledged and has not reported executed."""
    b = _software_partial_native_exit_broker()
    engine, _pos = _mk_engine(b)
    pbe = engine._partial_bracket_engine  # type: ignore[attr-defined]
    for exit_id in ("L-X1", "L-X2"):
        for leg_kind, level in ((LEG_KIND_TP_PARTIAL, 59_333.1), (LEG_KIND_SL_PARTIAL, 58_789.0)):
            held = held_x1_tp and exit_id == "L-X1" and leg_kind == LEG_KIND_TP_PARTIAL
            leg = PartialBracketLeg(
                coid=f"leg:{exit_id}:{leg_kind}", symbol=SYMBOL, pine_id=exit_id,
                from_entry="L", leg_kind=leg_kind,
                leg_state=LEG_STATE_TRIGGERING if held else LEG_STATE_ARMED,
                side="sell", qty=0.002, intent_key=f"{exit_id}\0L",
                parent_pine_entry_id="L", parent_entry_dispatch_ref="parent-coid",
                intent_partial_qty=0.002, trigger_level=level,
                oca_group=f"__partial_exit_{exit_id}_L__", oca_type="cancel",
            )
            if held:
                leg.close_attempt_coid = "held-close"
            pbe.register_leg(leg)
    x1 = ExitIntent(pine_id="L-X1", from_entry="L", symbol=SYMBOL, side="sell", qty=0.002,
                    tp_price=59_333.1, sl_price=58_789.0, is_partial_qty_bracket=True)
    engine._active_intents[x1.intent_key] = x1  # type: ignore[attr-defined]
    return b, engine, x1


def __test_helper_leg_states(engine) -> dict[str, str]:
    return {leg.coid: leg.leg_state
            for leg in engine._partial_bracket_engine.iter_legs()}  # type: ignore[attr-defined]


def __test_a_modify_behind_a_held_partial_close_waits_for_its_settlement__(caplog):
    """A bracket modify behind a held partial close waits for the close's settlement.

    Measured live (bybit-inverse cycle 440): ``L-X1``'s TP close filled while its leg was
    held, a contract-rounded 0.0019966 of 0.002. Pine clamped ``L-X1`` to the shrunk
    position, the builder read it whole-row, and the modify ended the run on the §12 #4
    refusal. While a leg's close is held, nothing of the bracket is replaced: the modify
    defers, silently past the first INFO line, and every leg stays as it is for the
    settlement of the next sync.
    """
    b, engine, x1 = __test_helper_scale_out_engine(held_x1_tp=True)
    before = __test_helper_leg_states(engine)
    clamped = replace(x1, qty=0.0019966, is_partial_qty_bracket=False)
    with caplog.at_level(logging.INFO, logger="pyne_core_logger"):
        for _ in range(2):
            with pytest.raises(_PartialBracketModifyDeferred):
                engine._dispatch_modify(x1, clamped)  # type: ignore[attr-defined]
    assert __test_helper_leg_states(engine) == before
    assert b.exit_calls == [] and b.cancel_calls == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    deferrals = [r for r in caplog.records if "is held until" in r.getMessage()]
    assert len(deferrals) == 1


def __test_a_sibling_modify_behind_a_held_partial_close_waits_for_its_settlement__(caplog):
    """A sibling bracket's modify behind a held partial close waits for its settlement.

    Measured live (bybit-spot cycle 530): ``L-X1``'s TP close filled while its leg was
    held, and on the same bar Pine clamped ``L-X2`` to the shrunk position; the builder
    read it whole-row and the modify logged the §12 #4 refusal as an ERROR, though the
    script cancelled nothing it should have. While any leg of the parent holds a close,
    no bracket of the parent is replaced: the modify defers with one INFO line, no
    warning or error, and every leg stays as it is for the settlement of the next sync.
    """
    b, engine, _x1 = __test_helper_scale_out_engine(held_x1_tp=True)
    x2 = ExitIntent(pine_id="L-X2", from_entry="L", symbol=SYMBOL, side="sell", qty=0.002,
                    tp_price=59_333.1, sl_price=58_789.0, is_partial_qty_bracket=True)
    engine._active_intents[x2.intent_key] = x2  # type: ignore[attr-defined]
    before = __test_helper_leg_states(engine)
    clamped = replace(x2, qty=0.0019966, is_partial_qty_bracket=False)
    with caplog.at_level(logging.INFO, logger="pyne_core_logger"):
        for _ in range(2):
            with pytest.raises(_PartialBracketModifyDeferred):
                engine._dispatch_modify(x2, clamped)  # type: ignore[attr-defined]
    assert __test_helper_leg_states(engine) == before
    assert b.exit_calls == [] and b.cancel_calls == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    deferrals = [r for r in caplog.records if "is held until" in r.getMessage()]
    assert len(deferrals) == 1


def __test_a_whole_row_modify_beside_scale_out_siblings_is_refused_not_fatal__(caplog):
    """A whole-row modify beside armed scale-out siblings is refused, never fatal.

    A genuine whole-row replacement of one scale-out bracket while its sibling's legs stay
    armed violates §12 #4. The modify is refused by deferring it — one ERROR per key, the
    partial protection stays — instead of ending the run.
    """
    b, engine, x1 = __test_helper_scale_out_engine(held_x1_tp=False)
    before = __test_helper_leg_states(engine)
    whole_row = replace(x1, qty=0.004, is_partial_qty_bracket=False)
    with caplog.at_level(logging.ERROR, logger="pyne_core_logger"):
        for _ in range(2):
            with pytest.raises(_PartialBracketModifyDeferred):
                engine._dispatch_modify(x1, whole_row)  # type: ignore[attr-defined]
    assert __test_helper_leg_states(engine) == before
    assert b.exit_calls == [] and b.cancel_calls == []
    assert len([r for r in caplog.records if "violate §12 #4" in r.getMessage()]) == 1


def __test_a_partial_conversion_beside_a_native_sibling_exit_is_refused_not_fatal__(caplog):
    """A partial conversion beside a native sibling exit is refused, never fatal.

    The mirror refusal: a native whole-row exit turned into a partial-qty bracket while
    another native whole-row exit of the same parent is active. The conversion defers — one
    ERROR per key, the native bracket untouched — instead of ending the run.
    """
    b = _software_partial_native_exit_broker()
    engine, _pos = _mk_engine(b)
    native_x1 = ExitIntent(pine_id="L-X1", from_entry="L", symbol=SYMBOL, side="sell",
                           qty=0.004, sl_price=58_789.0)
    native_x2 = ExitIntent(pine_id="L-X2", from_entry="L", symbol=SYMBOL, side="sell",
                           qty=0.004, tp_price=59_566.2)
    engine._active_intents[native_x1.intent_key] = native_x1  # type: ignore[attr-defined]
    engine._active_intents[native_x2.intent_key] = native_x2  # type: ignore[attr-defined]
    partial_x1 = replace(native_x1, qty=0.002, is_partial_qty_bracket=True)
    with caplog.at_level(logging.ERROR, logger="pyne_core_logger"):
        for _ in range(2):
            with pytest.raises(_PartialBracketModifyDeferred):
                engine._dispatch_modify(native_x1, partial_x1)  # type: ignore[attr-defined]
    assert b.exit_calls == [] and b.cancel_calls == []
    assert engine._active_intents[native_x1.intent_key] is native_x1  # type: ignore[attr-defined]
    assert len([r for r in caplog.records if "conversion of" in r.getMessage()]) == 1


def __test_stale_pending_partial_legs_are_not_promoted_by_the_new_parent_fill__(tmp_path):
    """A new parent's fill never promotes the previous parent's stale pending legs.

    Without any whole-row exit in play the danger is promotion itself: the new parent's
    ENTRY fill would arm the previous parent's ``pending_entry`` legs at their old levels
    against the new position. The fill handler must retire them BEFORE the promotion step,
    in the same event.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        _persist_stale_pending_legs(ctx, exit_id="S-X1")
        b = _software_partial_native_exit_broker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0)
        engine.sync(BAR_TS)
        assert len(b.entry_calls) == 1
        assert engine._partial_bracket_engine.has_active_legs_for_intent("S-X1\0L")  # type: ignore[attr-defined]

        engine.on_order_event(_fill_event(
            "buy", qty=1.0, price=50_000.0, pine_id="L", leg=LegType.ENTRY,
        ))
        engine.apply_async_events()

        assert pos.size == 1.0
        assert not engine._partial_bracket_engine.has_active_legs_for_intent("S-X1\0L"), \
            "previous parent's pending legs were promoted onto the new position"  # type: ignore[attr-defined]
        assert not engine._partial_bracket_engine.has_active_partial_bracket(SYMBOL, "L")  # type: ignore[attr-defined]


def __test_consumed_entry_dropped_by_the_script_keeps_its_partial_brackets__(tmp_path):
    """A filled entry the script stops emitting keeps the open position's brackets.

    Measured live on every lane's partial bot (bybit-inverse cycle 337, bar
    320): a second same-direction signal re-places ``strategy.entry("L")``
    while the first fill is still held, the pyramiding limit drops the new
    order, and the consumed entry leaves the intent list. Nothing works on
    the venue any more, yet the cancel diff tore the entry down with its
    envelope and its engine-trigger partial exits; the re-emitted exits then
    read as a previous run's orphans, their live legs were cancelled and the
    long rode on without protection until the next reversal.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = _software_partial_broker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b, position=pos,
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0)
        pos.exit_orders[("X1", "L")] = _exit_order(
            "L", -0.5, "X1", limit=51_000.0, stop=49_000.0,
        )
        pos.exit_orders[("X2", "L")] = _exit_order(
            "L", -0.5, "X2", limit=52_000.0, stop=49_000.0,
        )
        engine.sync(BAR_TS)
        engine.on_order_event(_fill_event(
            "buy", qty=1.0, price=50_000.0, pine_id="L", leg=LegType.ENTRY,
            xchg_id=engine.order_mapping["L"][0],
        ))
        engine.apply_async_events()
        engine.sync(BAR_TS + 60_000)
        legs = engine._partial_bracket_engine
        assert pos.size == 1.0
        assert legs.has_active_legs_for_intent("X1\0L")
        assert legs.has_active_legs_for_intent("X2\0L")

        del pos.entry_orders["L"]
        engine.sync(BAR_TS + 120_000)

        assert legs.has_active_legs_for_intent("X1\0L"), "X1 lost its live legs"
        assert legs.has_active_legs_for_intent("X2\0L"), "X2 lost its live legs"
        assert ("X1", "L") in pos.exit_orders
        assert ("X2", "L") in pos.exit_orders
        assert b.cancel_calls == [], "a consumed entry has nothing to cancel"
        ctx.close()


def __test_restart_partial_bracket_of_a_rotated_bot_is_adopted_not_cancelled__(tmp_path):
    """The legs of a previous bot with another run_tag are adopted, not torn down.

    Measured live (capitalcom cycle 113): the trailing bot replayed the
    partial bot's ``L-X2|L`` legs (same logical run_id, different script,
    different tag), rebuilt the parent ref under its OWN tag, saw a mismatch
    on every leg, cancelled them and re-armed a fresh bracket against a
    parent ref no order row carries — the native fail-safe then degraded on
    136 refused PUTs in one bar. With the anchor carrying its tag the refs
    match and the adoption branch pins the intent on the live legs.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        parent_ref = build_client_order_id(
            run_tag="prev", pine_id="L", bar_ts_ms=BAR_TS,
            kind=KIND_ENTRY, retry_seq=0,
        )
        ctx.record_envelope("L", BAR_TS, 0, run_tag="prev")
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_TP_PARTIAL, trigger_level=120.0,
                             parent_entry_dispatch_ref=parent_ref,
                             oca_group="__partial_exit_X_L__", oca_type="cancel")
        _persist_partial_leg(ctx, leg_kind=LEG_KIND_SL_PARTIAL, trigger_level=90.0,
                             parent_entry_dispatch_ref=parent_ref,
                             oca_group="__partial_exit_X_L__", oca_type="cancel")
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=_software_partial_broker(), position=pos,  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        assert RUN_TAG != "prev"
        assert engine._resolve_parent_opening_ref("L") == parent_ref  # type: ignore[attr-defined]
        pos.size = 1.0
        pos.reconstruct_parent_trade(entry_id="L", size=1.0, entry_price=100.0)
        engine.sync(BAR_TS)
        assert "X\0L" in engine.active_intents
        legs = [
            leg for leg in engine._partial_bracket_engine.iter_legs()  # type: ignore[attr-defined]
            if leg.intent_key == "X\0L"
        ]
        assert len(legs) == 2
        assert all(leg.parent_entry_dispatch_ref == parent_ref for leg in legs), \
            "the replayed legs were replaced by a fresh bracket"


@pytest.mark.parametrize('executed', [True, False], ids=['executed', 'not_executed'])
def __test_the_bot_settles_a_held_close_no_journal_record_settles_from_the_venue__(
        tmp_path, caplog, executed):
    """An undecidable hold is settled by the bot from the venue's order history.

    The process dies right after the venue took the TP's close, and nothing
    journals the close: the restart holds the leg and quarantines, and the
    ERROR names the close's client order id and says the bot reads it from
    the venue. The venue's order history answers (no operator); the next
    process settles the leg with it: executed -> the leg ends ``triggered``
    and its SL sibling cascades, with no second TP close; not executed -> the
    leg re-arms, and its next cross sends a TP close under a fresh client
    order id. Nothing quarantines again.
    """
    caplog.set_level(logging.WARNING)
    run = _run_partial_bracket_fault_scenario(
        tmp_path, None, crash_after_tp_close=True, close_journal='none',
        venue_answer=executed)
    assert run['crashed'] and run['raised'] == []
    tp_closes = _tp_close_coids(run)
    decided = run['decided']
    # The refused first send, then the send the process died after.
    held_coid = tp_closes[1]
    assert decided['quarantined'] and decided['held_coids'] == [held_coid]
    errors = _held_partial_bracket_errors(caplog)
    assert errors and all(held_coid in error for error in errors)
    assert "BrokerPlugin.fetch_order_execution" in errors[0]
    assert "pyne broker resume" not in errors[0]
    second = run['second']
    assert second['legs'] == second['leg_rows']
    assert _LEG_STATE_TRIGGERING not in [leg[1] for leg in second['legs']]
    assert not second['quarantined'] and second['owed'] == []
    closed = collections.Counter(pine_id.split('\0')[2] for pine_id in run['accepted_closes'])
    if executed:
        assert closed == {'tp_partial': 1, 'trail_partial': 1}
        assert len(tp_closes) == 2
    else:
        assert closed == {'tp_partial': 2, 'trail_partial': 1}
        assert len(tp_closes) == len(set(tp_closes)) == 3


@pytest.mark.parametrize('close_journal', list(_ACKED_CLOSE_MODES))
def __test_an_acknowledged_partial_close_holds_its_leg_until_the_venue_settles_it__(
        tmp_path, caplog, close_journal):
    """An acknowledged close does not tear the leg's protection down before it executes.

    The venue acknowledges the TP's close without executing it: the leg stays
    held (``triggering``) and its SL sibling stays armed, neither cancelled nor
    allowed to trigger. A bar later the venue settles the close and the leg
    follows the evidence: executed -> ``triggered`` with the SL cascaded; ended
    with nothing filled -> re-armed, and its next cross closes under a fresh
    client order id; ended after 0.2 of 0.5 -> the leg and its SL sibling are
    sized to 0.3 and the next close takes exactly that. Every exit closes its
    quantity once in total, nothing is reported as an undecidable hold, and the
    bot is never quarantined.
    """
    caplog.set_level(logging.INFO)
    run = _run_partial_bracket_fault_scenario(tmp_path, None, close_journal=close_journal)
    base = _run_partial_bracket_fault_scenario(tmp_path / 'base', None)
    assert run['raised'] == []
    held = {leg[0]: leg[1] for leg in run['triggered'][0]}
    base_after = {leg[0]: leg[1] for leg in base['triggered'][0]}
    tp_coid = next(coid for coid in held if coid not in base_after and held[coid] == 'triggering')
    assert sorted(held.values()) == ['armed', 'armed', _LEG_STATE_TRIGGERING], held
    assert len(held) == len(base_after) + 2
    executed = collections.defaultdict(float)
    for pine_id, qty in run['executed']:
        executed[pine_id.split('\0')[2]] += qty
    assert executed == pytest.approx({'tp_partial': 0.5, 'trail_partial': 0.5})
    close_coids = run['calls']['close_coids']
    assert len(close_coids) == len(set(close_coids))
    tp_closes = [qty for pine_id, qty in zip(
        [pine_id for pine_id, _coid in run['close_sends']], run['calls']['close'])
        if '\0tp_partial' in pine_id]
    # The refused first send, then the acknowledged one, then what is left.
    assert tp_closes == {'ack_then_fill': [0.5, 0.5], 'ack_then_unfilled': [0.5, 0.5, 0.5],
                         'ack_then_partial': [0.5, 0.5, 0.3]}[close_journal]
    if close_journal == 'ack_then_partial':
        rows = {coid: (state, qty) for coid, state, qty in run['all_leg_rows']}
        sl_coid = next(coid for coid in held if coid not in base_after and coid != tp_coid)
        assert rows[tp_coid] == ('triggered', pytest.approx(0.3))
        assert rows[sl_coid] == ('cascaded_cancel', pytest.approx(0.3))
    for key in ('first', 'second'):
        assert run[key]['legs'] == run[key]['leg_rows'] == base[key]['legs'], key
        assert run[key]['owed'] == [], key
    assert _held_partial_bracket_errors(caplog) == []
    assert not run['second']['quarantined']


def _tp_close_coids(run: dict) -> list[str]:
    """The client order ids of every TP close the run sent, in order."""
    return [coid for pine_id, coid in run['close_sends'] if '\0tp_partial' in pine_id]


def _held_partial_bracket_errors(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records
            if record.levelname == 'ERROR' and 'held: its close' in record.getMessage()]


def __test_a_restart_settles_a_partial_close_the_venue_executed_without_sending_it_again__(
        tmp_path):
    """The process dies right after the venue executed the TP's close.

    The leg row is still ``triggering`` with the close's client order id. The
    restart holds it, finds the venue's evidence that the close executed (the
    plugin's row with its filled quantity) and settles the leg as the dead
    process owed it: the
    leg ends ``triggered``, its SL sibling cascades, and no second TP close
    goes out, under its id or a new one. The trail of the other exit keeps
    working, and nothing quarantines or halts.
    """
    run = _run_partial_bracket_fault_scenario(
        tmp_path, None, crash_after_tp_close=True, close_journal='row')
    assert run['crashed'] and run['raised'] == []
    tp_closes = _tp_close_coids(run)
    # The refused first send and the accepted re-send, both before the crash.
    assert len(tp_closes) == len(set(tp_closes)) == 2
    assert run['held']['close_coids'][-1] == tp_closes[-1]
    # Settled on the restart's first bar: the TP and its SL sibling are gone.
    assert [leg[1] for leg in run['held']['legs']] == ['armed']
    assert not run['held']['quarantined']
    closed = collections.Counter(pine_id.split('\0')[2] for pine_id in run['accepted_closes'])
    assert closed == {'tp_partial': 1, 'trail_partial': 1}
    second = run['second']
    assert second['legs'] == second['leg_rows'] == []
    assert second['owed'] == [] and not second['quarantined']


@pytest.mark.parametrize('close_journal', ['none', 'event', 'cancelled'])
def __test_a_restart_holds_a_partial_close_no_venue_record_can_settle__(
        tmp_path, caplog, close_journal):
    """No record shows whether a close executed; the process dies after the venue took it.

    The plugin records nothing of the close, only the venue's acknowledgement
    (``close_dispatched``), or a row the venue acknowledged and ended with
    nothing filled: an acknowledged order can end unfilled, and a zero-fill
    end looks like a fill not recorded. Nothing will ever say whether the
    close executed, so it is never sent
    again: the leg stays held in ``triggering`` with its row, its SL sibling
    neither triggers nor cascades, the hold is reported once at ERROR with the
    close's client order id, and the bot is quarantined (alive, new entries
    blocked) without halting. The trail of the other exit keeps protecting
    and closes on its own cross.
    """
    caplog.set_level(logging.WARNING)
    run = _run_partial_bracket_fault_scenario(
        tmp_path, None, crash_after_tp_close=True, close_journal=close_journal)
    assert run['crashed'] and run['raised'] == []
    tp_closes = _tp_close_coids(run)
    assert len(tp_closes) == len(set(tp_closes)) == 2
    second = run['second']
    assert second['legs'] == second['leg_rows']
    # The held TP and its SL sibling; the trail closed on its own cross.
    assert sorted(leg[1] for leg in second['legs']) == ['armed', _LEG_STATE_TRIGGERING]
    closed = collections.Counter(pine_id.split('\0')[2] for pine_id in run['accepted_closes'])
    assert closed == {'tp_partial': 1, 'trail_partial': 1}
    errors = _held_partial_bracket_errors(caplog)
    assert len(errors) == 1 and tp_closes[-1] in errors[0]
    assert second['quarantined'] and second['owed'] == []


def __test_a_restart_holds_a_partial_close_until_the_plugin_journal_answers__(
        tmp_path, caplog):
    """The plugin's row of a close the dead process sent still waits for the venue.

    The leg stays held while the row is ``submitted`` (the plugin's resolver
    owns that answer): no second close, no quarantine, one ERROR report. Once
    the row is resolved as refused, the leg re-arms and its next cross sends a
    close under a fresh client order id, never the refused one.
    """
    caplog.set_level(logging.WARNING)

    def refuse(ctx) -> None:
        coid = next(row.client_order_id for row in ctx.iter_live_orders()
                    if (row.extras or {}).get('kind') == 'close')
        ctx.set_order_state(coid, 'rejected')
        ctx.close_order(coid)

    held_run = _run_partial_bracket_fault_scenario(
        tmp_path / 'held', None, crash_after_tp_close=True, close_journal='pending')
    assert held_run['crashed'] and held_run['raised'] == []
    tp_closes = _tp_close_coids(held_run)
    assert len(tp_closes) == len(set(tp_closes)) == 2
    second = held_run['second']
    assert second['legs'] == second['leg_rows']
    assert [leg[1] for leg in second['legs']].count(_LEG_STATE_TRIGGERING) == 1
    assert not second['quarantined']
    errors = _held_partial_bracket_errors(caplog)
    assert len(errors) == 1 and tp_closes[-1] in errors[0]

    caplog.clear()
    refused_run = _run_partial_bracket_fault_scenario(
        tmp_path / 'refused', None, crash_after_tp_close=True, close_journal='pending',
        after_first_restart_bar=refuse)
    assert refused_run['raised'] == []
    assert [leg[1] for leg in refused_run['held']['legs']].count(_LEG_STATE_TRIGGERING) == 1
    tp_closes = _tp_close_coids(refused_run)
    assert len(tp_closes) == len(set(tp_closes)) == 3
    second = refused_run['second']
    assert second['legs'] == second['leg_rows']
    assert _LEG_STATE_TRIGGERING not in [leg[1] for leg in second['legs']]
    assert not second['quarantined'] and second['owed'] == []


def __test_a_partial_close_whose_answer_was_lost_is_held_in_process_and_across_a_restart__(
        tmp_path, caplog):
    """The venue executed the TP's close, but its answer was lost.

    The dispatch parks with an unknown disposition and the plugin's row stays
    ``disposition_unknown``. The leg is held on the close's client order id:
    the TP keeps crossing on the later syncs of the same process and after a
    restart, yet no second close goes out, under that id or a new one, and its
    SL sibling neither triggers nor cascades. Once the plugin's journal shows
    the close executed, the restarted run settles the leg (``triggered``, the
    sibling cascaded) without a close and without quarantine.
    """
    caplog.set_level(logging.WARNING)

    def executed(ctx) -> None:
        coid = next(row.client_order_id for row in ctx.iter_live_orders()
                    if (row.extras or {}).get('kind') == 'close')
        ctx.upsert_order(coid, state='confirmed', filled_qty=0.5)
        ctx.close_order(coid)

    run = _run_partial_bracket_fault_scenario(
        tmp_path, None, close_journal='lost_ack', after_first_restart_bar=executed)
    assert run['tp_ack_lost'] and run['raised'] == []
    tp_closes = _tp_close_coids(run)
    # The refused first send and the send whose answer was lost.
    assert len(tp_closes) == len(set(tp_closes)) == 2
    assert run['first']['legs'] == run['first']['leg_rows']
    assert [leg[1] for leg in run['first']['legs']].count(_LEG_STATE_TRIGGERING) == 1
    assert [leg[1] for leg in run['held']['legs']].count(_LEG_STATE_TRIGGERING) == 1
    assert not run['held']['quarantined']
    # Reported once by each process that holds it.
    errors = _held_partial_bracket_errors(caplog)
    assert len(errors) == 2 and all(tp_closes[-1] in error for error in errors)
    second = run['second']
    assert second['legs'] == second['leg_rows']
    assert _LEG_STATE_TRIGGERING not in [leg[1] for leg in second['legs']]
    closed = collections.Counter(pine_id.split('\0')[2] for pine_id in run['accepted_closes'])
    assert closed == {'tp_partial': 1, 'trail_partial': 1}
    assert second['owed'] == [] and not second['quarantined']


def __test_a_partial_close_the_plugin_journal_failed_to_record_re_arms_without_a_hold__(
        tmp_path, caplog):
    """The plugin's persist-first write of the TP's close fails before its venue call.

    The Core recorded the close's client order id on the leg first, but the
    plugin raised :class:`~pynecore.core.broker.exceptions.JournalWriteError`
    and no row of the close exists, so nothing was sent. The leg is not held:
    it re-arms, the next tick sends the close under the same unused id, and
    the run ends as without the failure, with no hold reported and no
    quarantine.
    """
    caplog.set_level(logging.WARNING)
    base = _run_partial_bracket_fault_scenario(tmp_path / 'base', None)
    run = _run_partial_bracket_fault_scenario(
        tmp_path / 'failed', None, close_journal='journal_fail')
    failed_coid = run['journal_failed']
    assert failed_coid is not None
    tp_closes = _tp_close_coids(run)
    assert len(tp_closes) == len(set(tp_closes))
    # The unsent id is the one the next send goes out under.
    assert tp_closes[0] == failed_coid
    assert _held_partial_bracket_errors(caplog) == []
    closed = collections.Counter(pine_id.split('\0')[2] for pine_id in run['accepted_closes'])
    assert closed == collections.Counter(
        pine_id.split('\0')[2] for pine_id in base['accepted_closes'])
    for key in ('first', 'second'):
        assert run[key]['legs'] == run[key]['leg_rows'] == base[key]['legs'], key
        assert run[key]['owed'] == [], key
    assert not run['second']['quarantined']


def __test_a_partial_close_whose_fan_out_journal_failed_after_a_sent_leg_stays_held__(
        tmp_path, caplog):
    """The journal write fails after a hedging fan-out already sent a leg of the close.

    The failure is a :class:`~pynecore.core.broker.exceptions.JournalWriteError`
    too, but the journal holds the close-leg row of the leg that went out, so
    the close may be on the venue: the leg is held on its client order id, no
    second TP close goes out, the hold is reported once and the bot is
    quarantined (alive) until the evidence or the operator settles it.
    """
    caplog.set_level(logging.WARNING)
    run = _run_partial_bracket_fault_scenario(
        tmp_path, None, close_journal='journal_fail_fanned')
    failed_coid = run['journal_failed']
    assert failed_coid is not None
    assert failed_coid not in _tp_close_coids(run)
    assert [pine_id for pine_id in run['accepted_closes'] if '\0tp_partial' in pine_id] == []
    second = run['second']
    assert second['legs'] == second['leg_rows']
    assert [leg[1] for leg in second['legs']].count(_LEG_STATE_TRIGGERING) == 1
    errors = _held_partial_bracket_errors(caplog)
    assert len(errors) == 2 and all(failed_coid in error for error in errors)
    assert second['quarantined'] and second['owed'] == []


def _held_close_evidence_double(tmp_path, *, port=None, acknowledged=()):
    """An engine double whose held-close evidence reads a real store; ``(ctx, outcome_of)``."""
    store = BrokerStore(tmp_path / 'broker.sqlite', plugin_name='testbroker')
    ctx = store.open_run(RunIdentity(strategy_id='held', symbol='BTCUSDT', timeframe='60',
                                     account_id='test', label=None),
                         script_source='src', script_path='t.py')
    engine = SimpleNamespace(
        _store_ctx=ctx, _broker=SimpleNamespace(position_port=port),
        _acknowledged_trigger_closes=set(acknowledged), _run_async_read=asyncio.run)
    engine._held_order_close_outcome = (
        lambda coid: OrderSyncEngine._held_order_close_outcome(engine, coid))
    engine._held_fan_close_outcome = (
        lambda coid, p: OrderSyncEngine._held_fan_close_outcome(engine, coid, p))
    # The venue cannot answer for the close, and the fan's leg settlement is
    # recorded only (both are covered apart).
    engine._venue_close_outcome = lambda coid: None
    replayed: list[str] = []
    engine._replay_held_fan_close = lambda coid, _port: replayed.append(coid)

    def outcome_of(coid):
        return OrderSyncEngine._held_trigger_close_outcome(engine, coid)

    outcome_of.replayed = replayed  # type: ignore[attr-defined]
    return ctx, outcome_of


@pytest.mark.parametrize(('absent', 'expected'), [(True, 'unknown'), (False, 'refused')],
                         ids=['rejected_on_absence', 'venue_refusal'])
def __test_a_close_rejected_only_on_its_absence_settles_nothing__(tmp_path, absent, expected):
    """A held close rejected only for its absence at the venue settles nothing.

    A held close whose row the parked-dispatch resolver rejected because the venue lookups
    did not find it is no proof the close executed nothing (it can still show up executed),
    so the leg is not re-armed: ``'unknown'`` (quarantine, the operator decides). A refusal
    the venue stated is proof: ``'refused'`` (the leg re-arms).
    """
    ctx, outcome_of = _held_close_evidence_double(tmp_path)
    ctx.upsert_order('close-1', symbol='BTCUSDT', side='sell', qty=0.5, state=_STATE_REJECTED,
                     extras={_EXTRAS_KEY_REJECTED_ON_ABSENCE: True} if absent else {})
    ctx.close_order('close-1')
    evidence = outcome_of('close-1')
    assert evidence.outcome == expected
    assert not evidence.replay_owed
    ctx.close()


class _FanPort:
    """A position port that answers ``close_leg_executed`` from a table (``None``: not yet)."""

    def __init__(self, executed: dict[str, int | None]) -> None:
        self.executed = executed
        self.asked: list[tuple[str, tuple[str, ...]]] = []

    async def close_leg_executed(self, symbol, leg_id, client_order_ids, since_ms):
        self.asked.append((leg_id, tuple(client_order_ids)))
        answer = self.executed[leg_id]
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.mark.parametrize(('executed', 'expected', 'fraction'), [
    ({'L1': 100, 'L2': 300}, 'sent', None),
    ({'L1': 0, 'L2': 0}, 'refused', None),
    ({'L1': 100, 'L2': 0}, 'partial', 0.25),
    ({'L1': 100, 'L2': None}, 'working', None),
    ({'L1': 100, 'L2': ConnectionError('down')}, 'working', None),
], ids=['all', 'none', 'mixed', 'not_answered', 'read_failed'])
def __test_a_held_fan_close_settles_from_what_each_leg_close_executed__(
        tmp_path, executed, expected, fraction):
    """A held fan close settles from what each leg close executed.

    On a hedging venue the held close is the fan's per-leg closes: the venue's answer for
    every send of every leg decides it, in broker-grid volume. A leg it cannot answer for
    yet, or a failed read, decides nothing.
    """
    port = _FanPort(executed)
    ctx, outcome_of = _held_close_evidence_double(tmp_path, port=port)
    for leg_id, volume in (('L1', 100), ('L2', 300)):
        _create_close_leg_row(ctx, coid=f'close-1:{leg_id}', symbol='BTCUSDT', side='sell',
                              qty=volume / 1000, intent_key='X', pine_entry_id='X',
                              parent_close_coid='close-1', leg_id=leg_id, leg_volume=volume,
                              leg_pre_volume=volume)
        _finish_close_leg_row(ctx, f'close-1:{leg_id}')
    evidence = outcome_of('close-1')
    assert evidence.outcome == expected
    if fraction is not None:
        assert evidence.executed_fraction == pytest.approx(fraction)
    assert ('L1', ('close-1:L1',)) in port.asked
    ctx.close()


@pytest.mark.parametrize(('acknowledged', 'expected', 'replay_owed'), [
    (True, 'pending', False), (False, 'unknown', True),
], ids=['this_process', 'inherited'])
def __test_a_fan_leg_whose_send_is_unsettled_leaves_the_close_to_the_emulator__(
        tmp_path, acknowledged, expected, replay_owed):
    """A fan leg whose send is unsettled leaves the close to the emulator.

    A close-leg row still pending is the emulator's to settle: in a fan this process
    completed the close is ``'pending'``; otherwise it is ``'unknown'`` with the emulator's
    leg settlement owed, which the bot runs itself in this process
    (:meth:`OrderSyncEngine._replay_held_fan_close`), not at a restart.
    """
    port = _FanPort({'L1': 100})
    ctx, outcome_of = _held_close_evidence_double(
        tmp_path, port=port, acknowledged=('close-1',) if acknowledged else ())
    _create_close_leg_row(ctx, coid='close-1:L1', symbol='BTCUSDT', side='sell', qty=0.1,
                          intent_key='X', pine_entry_id='X', parent_close_coid='close-1',
                          leg_id='L1', leg_volume=100, leg_pre_volume=100)
    evidence = outcome_of('close-1')
    assert (evidence.outcome, evidence.replay_owed) == (expected, replay_owed)
    assert outcome_of.replayed == (['close-1'] if replay_owed else [])
    assert port.asked == []
    ctx.close()


def __test_a_held_fan_close_without_any_leg_row_is_unknown__(tmp_path):
    """No close-leg row of the close: nothing tells what it executed."""
    ctx, outcome_of = _held_close_evidence_double(tmp_path, port=_FanPort({}))
    assert outcome_of('close-1').outcome == 'unknown'
    ctx.close()


@pytest.mark.parametrize(('executed', 'expected', 'fraction'), [
    (100, 'partial', 0.25), (0, 'refused', None),
], ids=['first_leg_filled', 'first_leg_unfilled'])
def __test_a_held_fan_close_that_stopped_before_its_last_leg_is_not_complete__(
        tmp_path, executed, expected, fraction):
    """A held fan close that stopped before its last leg is never complete.

    A fan of two legs (100 + 300) that stopped after the first send (a crash between the
    sends, a plugin skip that ended the fan) left one row. The unreached leg never went out
    and executed nothing: the first leg filling in full is a partial close of the whole fan,
    never the whole close.
    """
    port = _FanPort({'L1': executed})
    ctx, outcome_of = _held_close_evidence_double(tmp_path, port=port)
    _create_close_leg_row(ctx, coid='close-1:L1', symbol='BTCUSDT', side='sell', qty=0.1,
                          intent_key='X', pine_entry_id='X', parent_close_coid='close-1',
                          leg_id='L1', leg_volume=100, leg_pre_volume=100,
                          extra_payload={_EXTRAS_KEY_CLOSE_FAN_VOLUME: 400})
    _finish_close_leg_row(ctx, 'close-1:L1')
    evidence = outcome_of('close-1')
    assert evidence.outcome == expected
    if fraction is not None:
        assert evidence.executed_fraction == pytest.approx(fraction)
    ctx.close()


@pytest.mark.parametrize(('requested', 'fan', 'executed', 'expected', 'fraction'), [
    (200, 300, 100, 'partial', 0.5),
    (200, 300, 200, 'sent', None),
    (200, 300, 300, 'sent', None),
    (400, 100, 100, 'partial', 0.25),
], ids=['widened_part', 'widened_request_met', 'widened_whole', 'clipped'])
def __test_a_held_fan_close_measures_execution_against_its_request__(
        tmp_path, requested, fan, executed, expected, fraction):
    """A held fan close measures its execution against the requested volume.

    The close's execution is measured against the volume it was asked for, capped at it. A
    whole-leg plan widened a 200 close to a 300 send: 100 executed is half of the close (so
    the leg re-arms for the other half, not for more), and 200 or more completes it. A plan
    clipped to 100 of a 400 request stays partial when its one leg fills.
    """
    port = _FanPort({'L1': executed})
    ctx, outcome_of = _held_close_evidence_double(tmp_path, port=port)
    _create_close_leg_row(ctx, coid='close-1:L1', symbol='BTCUSDT', side='sell',
                          qty=fan / 1000, intent_key='X', pine_entry_id='X',
                          parent_close_coid='close-1', leg_id='L1', leg_volume=fan,
                          leg_pre_volume=fan,
                          extra_payload={_EXTRAS_KEY_CLOSE_FAN_VOLUME: fan,
                                         _EXTRAS_KEY_CLOSE_REQUESTED_VOLUME: requested})
    _finish_close_leg_row(ctx, 'close-1:L1')
    evidence = outcome_of('close-1')
    assert evidence.outcome == expected
    if fraction is not None:
        assert evidence.executed_fraction == pytest.approx(fraction)
    ctx.close()


@pytest.mark.parametrize(('new_state', 'reanchored'), [
    ('cascaded_cancel', True), ('triggered', False),
], ids=['cascaded', 'settled'])
def __test_a_held_leg_a_cascade_ends_re_anchors_its_close__(new_state, reanchored):
    """A held leg a cascade ends re-anchors its synthetic close's retry id.

    A held leg (``triggering`` on a recorded close) that a cascade ends never reaches its
    settlement, so the engine bumps the synthetic close's retry anchor itself: a later leg
    of the same exit, entry and kind never sends under the spent client order id. A leg its
    settlement ends (``triggered``) is retired by the settlement.
    """
    reanchors: list[str] = []
    engine = SimpleNamespace(
        _acknowledged_trigger_closes={'close-1'}, _trigger_closes_taking_parent={'close-1'},
        _reanchor_envelope_after_reject=reanchors.append,
        _recompute_native_failsafe_for_parent=lambda *_a, **_k: None)
    leg = PartialBracketLeg(
        coid="leg-tp", symbol=SYMBOL, pine_id="L-X1", from_entry="L",
        leg_kind=_LEG_KIND_TP_PARTIAL, leg_state=new_state, side='sell',
        qty=0.4, intent_key=f"L-X1{INTENT_KEY_SEP}L", parent_pine_entry_id="L",
        parent_entry_dispatch_ref="ref-L", intent_partial_qty=0.4,
        trigger_level=50_200.0, oca_group=None, oca_type=None, close_attempt_coid='close-1',
    )
    OrderSyncEngine._on_partial_bracket_leg_state_change(  # type: ignore[arg-type]
        engine, leg, _LEG_STATE_TRIGGERING, new_state)
    assert reanchors == ([f"__pyne_partial_trigger__L-X1\0L\0{_LEG_KIND_TP_PARTIAL}"]
                         if reanchored else [])
    assert (engine._acknowledged_trigger_closes == set()) is reanchored


def __test_a_held_close_of_the_whole_parent_leaves_its_native_stop_once_it_fills__(tmp_path):
    """A held whole-parent close leaves its deal's native stop alone once it fills.

    A close for the parent's whole position that the venue acknowledged without a fill is
    held; by the time its fill settles it, the book holds nothing under the parent any more.
    Whether it takes the whole parent was judged at the acknowledgement, so the settlement's
    sibling cascade does not move the native stop of the deal the close took.
    """
    store = BrokerStore(tmp_path / 'broker.sqlite', plugin_name='testbroker')
    ctx = store.open_run(RunIdentity(strategy_id='t025', symbol=SYMBOL, timeframe='60',
                                     account_id='testbroker-demo', label=None),
                         script_source='src', script_path='t.py')
    b = MockBroker()
    engine, pos = _mk_engine(b, store_ctx=ctx)
    pos.record_fill(_fill_event('sell', 0.01, 75_600.0, pine_id="S", xchg_id="seed-S"))
    ref = "ref-S"
    engine._native_failsafe_manager.register_parent(  # type: ignore[attr-defined]
        parent_entry_dispatch_ref=ref, symbol=SYMBOL, parent_side='short', mintick=1.0,
    )
    sent: list = []
    engine.set_native_bracket_dispatcher(sent.append)
    partial_engine = engine._partial_bracket_engine  # type: ignore[attr-defined]
    for kind, level in ((_LEG_KIND_TP_PARTIAL, 75_400.0), (_LEG_KIND_SL_PARTIAL, 76_000.0)):
        _create_engine_trigger_partial_leg_row(
            ctx, coid=f"leg-{kind}", symbol=SYMBOL, side="buy", qty=0.01,
            intent_key=f"S-X2{INTENT_KEY_SEP}S", pine_entry_id="S-X2", from_entry="S",
            leg_kind=kind, leg_state=_LEG_STATE_ARMED, parent_pine_entry_id="S",
            parent_entry_dispatch_ref=ref, intent_partial_qty=0.01, trigger_level=level,
            oca_group="S-X2-oca", oca_type=OcaType.CANCEL.value,
        )
    partial_engine.restart_replay()
    engine._recompute_native_failsafe_for_parent(ref)  # type: ignore[attr-defined]
    engine.drive_native_failsafe(now_ms=1.0)
    assert [snapshot.stop_level for snapshot in sent] == [76_000.0]

    tp = partial_engine.get_leg(("S-X2", "S", _LEG_KIND_TP_PARTIAL))
    assert tp is not None
    partial_engine._transition(tp, _LEG_STATE_TRIGGERING, close_row=False)
    engine._dispatch_partial_bracket_close(tp)  # type: ignore[attr-defined]
    assert len(b.close_calls) == 1
    held = engine._partial_bracket_engine.get_leg(tp.key)  # type: ignore[attr-defined]
    assert held is not None and held.leg_state == _LEG_STATE_TRIGGERING
    close_coid = held.close_attempt_coid
    assert close_coid is not None

    pos.record_fill(_fill_event('buy', 0.01, 75_400.0, pine_id="S", leg=LegType.CLOSE,
                                xchg_id="close-S"))
    ctx.upsert_order(close_coid, symbol=SYMBOL, side='buy', qty=0.01, state='confirmed',
                     filled_qty=0.01)
    ctx.close_order(close_coid)
    engine._settle_held_partial_bracket_closes()  # type: ignore[attr-defined]
    engine.drive_native_failsafe(now_ms=2.0)
    assert engine._partial_bracket_engine.get_leg(tp.key) is None  # type: ignore[attr-defined]
    assert sent[1:] == []
    ctx.close()
    store.close()
