"""
Store and sync engine: restart round-trip and run ownership

End-to-end integration of :class:`OrderSyncEngine` with :class:`BrokerStore`:

- After a restart, the same ``client_order_id`` is produced for a live
  intent (by reading back the persisted ``bar_ts_ms`` anchor).
- ``record_complete`` actually drops the persisted row — a cancelled
  intent does not resurrect.
- A one-way venue's net is adopted only for the run that owns it.

Unit tests for the ``BrokerStore`` API itself live in
``test_029_broker_store.py``; here we only exercise the cooperation of
the two layers.
"""
import logging
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from pynecore import lib
from pynecore.core.broker.exceptions import OrderDispositionUnknownError
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.exceptions import OrderSkippedByPlugin
from pynecore.core.broker.models import (
    CapabilityLevel,
    DispatchEnvelope,
    ExchangeCapabilities,
    ExchangeOrder,
    ExchangePosition,
    ExitIntent,
    OrderStatus,
    OrderType,
)
from pynecore.core.broker.software_partial_bracket_engine import (
    PartialBracketLeg,
)
from pynecore.core.broker.store_helpers import LEG_KIND_SL_PARTIAL, LEG_STATE_ARMED
from pynecore.lib.strategy import Order, _order_type_entry
from pynecore.types.strategy import (
    ADOPTED_STARTUP_EXTRA_KEY,
    JOURNAL_EXPOSURE_RETIRED_EXTRA_KEY,
)

from .._store_engine_harness import BAR_TS, _mk_engine, _MockBroker, _open_ctx, PLUGIN, SYMBOL


@pytest.fixture(autouse=True)
def _stub_script():
    prev = lib._script
    lib._script = SimpleNamespace(initial_capital=1_000_000.0)
    try:
        yield
    finally:
        lib._script = prev


def __test_restart_filled_entry_redeclaration_respects_pyramiding_cap__(
        tmp_path: Path,
) -> None:
    """A filled same-id entry is adopted, while spare pyramiding can add."""
    db = tmp_path / "broker.sqlite"
    identity = RunIdentity(
        strategy_id="integration", symbol=SYMBOL, timeframe="60",
        account_id="test-account", label=None,
    )
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        first = store.open_run(identity, script_source="// integration test")
        first.upsert_order(
            "entry-coid", symbol=SYMBOL, side="buy", qty=1.0,
            filled_qty=1.0, state="confirmed", intent_key="L",
            pine_entry_id="L", exchange_order_id="filled-1",
        )
        first.close()
        restarted = store.open_run(
            identity, script_source="// integration test"
        )
        broker = _MockBroker()
        engine, position = _mk_engine(broker, restarted)
        position.size = 1.0
        position.sign = 1.0
        position.avg_price = 100.0
        position.reconstruct_parent_trade(
            entry_id="L", size=1.0, entry_price=100.0
        )
        position.entry_orders["L"] = Order(
            "L", 1.0, order_type=_order_type_entry
        )

        lib._script.pyramiding = 1
        engine.sync(BAR_TS)
        assert broker.entry_calls == []

        # Negative boundary: an explicit spare pyramiding slot remains a
        # legitimate fresh entry and must not be swallowed by restart adoption.
        broker2 = _MockBroker()
        engine2, position2 = _mk_engine(broker2, restarted)
        position2.size = 1.0
        position2.sign = 1.0
        position2.avg_price = 100.0
        position2.reconstruct_parent_trade(
            entry_id="L", size=1.0, entry_price=100.0
        )
        position2.entry_orders["L"] = Order(
            "L", 1.0, order_type=_order_type_entry
        )
        lib._script.pyramiding = 2
        engine2.sync(BAR_TS + 60_000)
        assert len(broker2.entry_calls) == 1


# === Core restart round-trip ==============================================


def __test_restart_regenerates_same_client_order_id_for_live_intent__(
        tmp_path: Path,
) -> None:
    """Restart → the first dispatch produces the same CO-ID.

    Without persistence the post-restart engine would anchor on a fresh
    ``bar_ts_ms`` and emit a brand-new ``client_order_id`` — the broker
    would treat it as a new order, not a duplicate. The BrokerStore
    reads the previous anchor back, so the retry's CO-ID stays
    unchanged.
    """
    db = tmp_path / "broker.sqlite"

    broker_a = _MockBroker()
    with BrokerStore(db, plugin_name=PLUGIN) as store_a:
        ctx_a = _open_ctx(store_a)
        engine_a, pos_a = _mk_engine(broker_a, ctx_a)
        pos_a.entry_orders["L"] = Order(
            "L", 1.0, order_type=_order_type_entry, limit=50_000.0,
        )
        engine_a.sync(BAR_TS)
        coid_first = broker_a.entry_calls[0].client_order_id('e')
        ctx_a.close()  # happy-path run teardown

    # Process-restart simulation: new BrokerStore + new run on the same
    # identity. The previous run is already closed — the collision
    # check lets it through.
    broker_b = _MockBroker()
    with BrokerStore(db, plugin_name=PLUGIN) as store_b:
        ctx_b = _open_ctx(store_b)
        engine_b, pos_b = _mk_engine(broker_b, ctx_b)
        pos_b.entry_orders["L"] = Order(
            "L", 1.0, order_type=_order_type_entry, limit=50_000.0,
        )
        # Delayed "new" bar — without replay the CO-ID would differ.
        engine_b.sync(BAR_TS + 60_000)
        coid_second = broker_b.entry_calls[0].client_order_id('e')

    assert coid_first == coid_second, (
        "post-restart dispatch must use the persisted bar_ts_ms anchor "
        "so the CO-ID stays stable"
    )


def __test_restart_completed_intent_does_not_replay__(tmp_path: Path) -> None:
    """An intent closed before the restart does not resurrect.

    ``record_complete`` deletes the ``envelopes`` row, so a fresh
    engine that no longer sees the Pine-side order does not anchor on
    a stale ``bar_ts_ms``.
    """
    db = tmp_path / "broker.sqlite"

    broker_a = _MockBroker()
    with BrokerStore(db, plugin_name=PLUGIN) as store_a:
        ctx_a = _open_ctx(store_a)
        engine_a, pos_a = _mk_engine(broker_a, ctx_a)
        pos_a.entry_orders["L"] = Order(
            "L", 1.0, order_type=_order_type_entry, limit=50_000.0,
        )
        engine_a.sync(BAR_TS)
        # Pine cancel: the diff engine emits a cancel + complete pair.
        pos_a.entry_orders.clear()
        engine_a.sync(BAR_TS + 1)
        assert len(broker_a.cancel_calls) == 1
        ctx_a.close()

    with BrokerStore(db, plugin_name=PLUGIN) as store_b:
        ctx_b = _open_ctx(store_b)
        envelopes, pending = ctx_b.replay()
        assert envelopes == {}
        assert pending == {}


def __test_restart_recovers_parked_dispatch_via_get_open_orders__(
        tmp_path: Path,
) -> None:
    """A dispatch parked before restart is re-registered without re-dispatch.

    A dispatch parked before restart is re-registered on the next
    sync via the open-orders view, without a re-dispatch.
    """
    db = tmp_path / "broker.sqlite"

    broker_a = _MockBroker()
    # The CO-ID is deterministic — the engine produces the same one on
    # both the A and B sides as long as run_tag is identical (which it
    # is, thanks to the persisted identity).
    expected_envelope = DispatchEnvelope(
        intent=SimpleNamespace(pine_id="L"),  # type: ignore[arg-type]
        run_tag="",  # placeholder for CO-ID derivation; real tag comes from ctx
        bar_ts_ms=BAR_TS,
        retry_seq=0,
    )
    # Compute the expected CO-ID from the A-side tag after the run opens.

    with BrokerStore(db, plugin_name=PLUGIN) as store_a:
        ctx_a = _open_ctx(store_a)
        expected_envelope = DispatchEnvelope(
            intent=SimpleNamespace(pine_id="L"),  # type: ignore[arg-type]
            run_tag=ctx_a.run_tag,
            bar_ts_ms=BAR_TS,
            retry_seq=0,
        )
        expected_coid = expected_envelope.client_order_id('e')

        broker_a.raise_on_next_entry = OrderDispositionUnknownError(
            "simulated network timeout",
            client_order_id=expected_coid,
            cause=TimeoutError("simulated network timeout"),
        )

        engine_a, pos_a = _mk_engine(broker_a, ctx_a)
        pos_a.entry_orders["L"] = Order(
            "L", 1.0, order_type=_order_type_entry, limit=50_000.0,
        )
        engine_a.sync(BAR_TS)
        assert expected_coid in engine_a.pending_verification, "park did not happen"
        ctx_a.close()

    # Restart. On the broker side the order is present with the pending CO-ID.
    broker_b = _MockBroker()
    broker_b.open_orders = [
        ExchangeOrder(
            id="xchg-from-restart",
            symbol=SYMBOL,
            side="buy",
            order_type=OrderType.LIMIT,
            qty=1.0,
            filled_qty=0.0,
            remaining_qty=1.0,
            price=50_000.0,
            stop_price=None,
            average_fill_price=None,
            status=OrderStatus.OPEN,
            timestamp=0.0,
            fee=0.0,
            fee_currency="",
            client_order_id=expected_coid,
        ),
    ]
    with BrokerStore(db, plugin_name=PLUGIN) as store_b:
        ctx_b = _open_ctx(store_b)
        engine_b, pos_b = _mk_engine(broker_b, ctx_b)
        pos_b.entry_orders["L"] = Order(
            "L", 1.0, order_type=_order_type_entry, limit=50_000.0,
        )
        engine_b.sync(BAR_TS + 60_000)

        # No re-dispatch occurred: the engine adopted the pending dispatch.
        assert len(broker_b.entry_calls) == 0, (
            "post-restart engine must not dispatch a parked entry "
            "while the broker already has it"
        )
        assert "xchg-from-restart" in engine_b.order_mapping["L"]

        # The persisted park is consumed; the envelope is still alive
        # (the entry has not been filled yet).
        envelopes, pending = ctx_b.replay()
        assert pending == {}
        assert "L" in envelopes


def __test_reconcile_cancels_a_journal_owned_reduce_leg_no_intent_maps__(
        tmp_path: Path,
) -> None:
    """A run-owned reduce leg with no intent is cancelled against a flat venue.

    The cross-script adoption shape (bybit-spot cycle 90): the prior run's
    protective leg survives only as a live journal row — no intent, no
    Pine order-book slot — and rests on the venue against inventory the
    account no longer holds. The reduce-coverage pass judges the venue
    view: a sell resting for a flat holding is excess, the journal proves
    the leg is ours, so it is cancelled by raw ref, its row closed and its
    id marked as an engine-owned cancel for the follow-up push.
    """
    db = tmp_path / "broker.sqlite"
    broker = _MockBroker()
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, pos = _mk_engine(broker, ctx)
        engine.sync(BAR_TS)
        assert pos.size == 0.0

        coid = "adopted-prior-run-tp"
        ctx.upsert_order(
            coid, symbol=SYMBOL, side="sell", qty=0.00999, state="live",
            intent_key="L-X\0L", exchange_order_id="xchg-orphan",
            from_entry="L", pine_entry_id="L-X", tp_level=2492.0,
        )
        broker.open_orders = [ExchangeOrder(
            id="xchg-orphan", symbol=SYMBOL, side="sell",
            order_type=OrderType.LIMIT, qty=0.00999, filled_qty=0.0,
            remaining_qty=0.00999, price=2492.0, stop_price=None,
            average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="", client_order_id=coid,
        )]
        broker.position = None

        engine.reconcile()

        assert broker.cancel_broker_order_calls == ["xchg-orphan"]
        assert not [
            row for row in ctx.iter_live_orders()
            if row.client_order_id == coid
        ], "the cancelled leg's journal row must be closed"
        assert "xchg-orphan" in engine._strategy_cancel_expected_ids  # type: ignore[attr-defined]
        ctx.close()


def __test_reconcile_counts_an_orphan_bracket_once_against_the_held_size__(
        tmp_path: Path,
) -> None:
    """An orphan exit's TP and SL are one coverage, so neither leg is cancelled.

    The cross-script adoption shape of bybit-inverse cycle 337: the prior
    run's bracket (TP and SL of one exit, both journal rows of that exit)
    rests on the venue for the position the next script adopts, while no
    intent of the new script maps either leg. The two legs are alternatives
    covering the same held size once; summing them read as a 2x excess and
    cancelled the stop, leaving the position unprotected.
    """
    db = tmp_path / "broker.sqlite"
    broker = _MockBroker()
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, _pos = _mk_engine(broker, ctx)
        engine.sync(BAR_TS)

        legs = (("prior-tp", "xchg-tp", 2_100.0, None),
                ("prior-sl", "xchg-sl", None, 1_900.0))
        for coid, xid, tp, sl in legs:
            ctx.upsert_order(
                coid, symbol=SYMBOL, side="sell", qty=0.002, state="live",
                intent_key="L-X\0L", exchange_order_id=xid, from_entry="L",
                pine_entry_id="L-X", tp_level=tp, sl_level=sl,
            )
        broker.open_orders = [ExchangeOrder(
            id=xid, symbol=SYMBOL, side="sell",
            order_type=OrderType.LIMIT if tp is not None else OrderType.STOP,
            qty=0.002, filled_qty=0.0, remaining_qty=0.002, price=tp,
            stop_price=sl, average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="", client_order_id=coid,
        ) for coid, xid, tp, sl in legs]
        broker.position = ExchangePosition(
            symbol=SYMBOL, side="long", size=0.002, entry_price=2_000.0,
            unrealized_pnl=0.0, liquidation_price=None,
            leverage=1.0, margin_mode="isolated",
        )

        engine.reconcile()

        assert broker.cancel_broker_order_calls == [], (
            "one orphan exit's TP and SL cover the held size once"
        )
        ctx.close()


def __test_reconcile_cancels_a_journal_owned_stray_entry_no_intent_manages__(
        tmp_path: Path,
) -> None:
    """A run-owned OPENING order with no intent is cancelled on sight.

    A prior run's resting entry (or an adoption the restart replay could not
    place) survives only as a live journal row: nothing manages it, yet its
    fill would open exposure with no bracket and no close. Unlike a reduce
    leg it is not weighed against the held size — it goes at once.
    """
    db = tmp_path / "broker.sqlite"
    broker = _MockBroker()
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, pos = _mk_engine(broker, ctx)
        engine.sync(BAR_TS)

        coid = "prior-run-resting-entry"
        ctx.upsert_order(
            coid, symbol=SYMBOL, side="buy", qty=1.0, state="live",
            intent_key="Z", exchange_order_id="xchg-stray",
            pine_entry_id="Z",
        )
        broker.open_orders = [ExchangeOrder(
            id="xchg-stray", symbol=SYMBOL, side="buy",
            order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.0,
            remaining_qty=1.0, price=49_000.0, stop_price=None,
            average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="", client_order_id=coid,
        )]
        broker.position = None

        engine.reconcile()

        assert broker.cancel_broker_order_calls == ["xchg-stray"]
        assert not [
            row for row in ctx.iter_live_orders()
            if row.client_order_id == coid
        ]
        assert "xchg-stray" in engine._strategy_cancel_expected_ids  # type: ignore[attr-defined]
        ctx.close()


def __test_reconcile_leaves_a_row_owned_by_a_live_intent_alone__(
        tmp_path: Path,
) -> None:
    """A journal row whose intent is active is ours and live, not a stray."""
    db = tmp_path / "broker.sqlite"
    broker = _MockBroker()
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, pos = _mk_engine(broker, ctx)
        pos.entry_orders["L"] = Order("L", 1.0, order_type=_order_type_entry, limit=49_000.0)
        engine.sync(BAR_TS)
        assert "L" in engine.active_intents
        # The venue lists the resting entry under an id the mapping does not
        # carry (the shape of emulator-owned legs): the row's intent is live.
        ctx.upsert_order(
            "leg-row", symbol=SYMBOL, side="buy", qty=1.0, state="live",
            intent_key="L", exchange_order_id="xchg-unmapped", pine_entry_id="L",
        )
        broker.open_orders = [ExchangeOrder(
            id="xchg-unmapped", symbol=SYMBOL, side="buy",
            order_type=OrderType.LIMIT, qty=1.0, filled_qty=0.0,
            remaining_qty=1.0, price=49_000.0, stop_price=None,
            average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="", client_order_id="leg-row",
        )]
        broker.position = None

        engine.reconcile()

        assert broker.cancel_broker_order_calls == []
        ctx.close()


# === Run-ownership isolation on a one-way (netting) venue ==================


@dataclass
class _PositionMockBroker(_MockBroker):
    """``_MockBroker`` variant that serves a venue net position snapshot."""
    position: ExchangePosition | None = None

    async def get_position(self, symbol):
        return self.position


def __test_startup_does_not_adopt_a_concurrent_runs_venue_net__(
        tmp_path: Path,
) -> None:
    """A fresh run must not adopt another run's account+symbol exposure.

    Two independent runs share one account+symbol on a one-way venue: run A
    holds a 0.01 long, then run B starts. B's durable order journal has no
    rows for the symbol, so B owns nothing of the shared venue net — startup
    adoption must leave B flat rather than copying A's 0.01 into
    ``_position.size`` (which later mis-reports A's close as B's external
    close).
    """
    db = tmp_path / "broker.sqlite"
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx_b = _open_ctx(store)
        broker_b = _PositionMockBroker(
            position=ExchangePosition(
                symbol=SYMBOL, side="long", size=0.01, entry_price=1_900.0,
                unrealized_pnl=0.0, liquidation_price=None,
                leverage=1.0, margin_mode="isolated",
            ),
        )
        engine_b, pos_b = _mk_engine(broker_b, ctx_b)

        engine_b.reconcile()  # startup adoption

        assert pos_b.size == 0.0, (
            "run B owns none of the shared venue net — it must stay flat"
        )
        assert pos_b.sign == 0.0
        assert pos_b.open_trades == []
        ctx_b.close()


def __test_startup_adopts_own_open_position_across_restart__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A genuine single-run restart still adopts its own venue net in full.

    The run left a 0.01 long open in a prior process; its durable entry row
    survives with a ``filled_qty`` cursor covering the position. On restart
    the run owns the whole venue net, so the ownership clamp is a no-op and
    adoption proceeds exactly as before. Resuming its own position is the
    restart protocol, so it is logged at INFO, never as a size mismatch.
    """
    db = tmp_path / "broker.sqlite"
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        # Durable evidence of this run's own open long: a filled entry row.
        ctx.upsert_order(
            "own-entry", symbol=SYMBOL, side="buy", qty=0.01,
            state="confirmed", pine_entry_id="L", filled_qty=0.01,
        )
        broker = _PositionMockBroker(
            position=ExchangePosition(
                symbol=SYMBOL, side="long", size=0.01, entry_price=1_900.0,
                unrealized_pnl=0.0, liquidation_price=None,
                leverage=1.0, margin_mode="isolated",
            ),
        )
        engine, pos = _mk_engine(broker, ctx)

        caplog.clear()
        with caplog.at_level(logging.INFO):
            engine.reconcile()  # startup adoption

        assert pos.size == 0.01, "the run owns its whole venue net — adopt it"
        assert pos.sign == 1.0
        assert len(pos.open_trades) == 1
        assert pos.open_trades[0].size == 0.01
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("resuming this run's open position" in r.getMessage()
                   for r in caplog.records if r.levelno == logging.INFO)
        ctx.close()


def __test_startup_ownership_excludes_adopted_startup_rows__(
        tmp_path: Path,
) -> None:
    """A leg adopted for bookkeeping must not count as run-owned exposure.

    Regression for the Capital.com concurrent-run double count: a plugin
    seeds a confirmed ``position`` row (flagged ``adopted_startup``) for
    every *untracked* live venue leg so the local close paths have a row to
    route against. On a one-way (netting) account those adopted rows are
    another run's slice folded into the one shared venue net. If startup
    ownership reconstruction counted their ``filled_qty`` it would re-inflate
    the clamp and copy the foreign exposure into ``_position`` — exactly the
    aggregate double count (2x100 seen as 400) the clamp exists to stop.

    Run B owns a 0.01 long via its own filled entry row and has *also*
    adopted a foreign 0.02 leg. The venue net is 0.03, but B must adopt only
    its own 0.01.
    """
    db = tmp_path / "broker.sqlite"
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        # This run's own open long — a genuine filled entry row.
        ctx.upsert_order(
            "own-entry", symbol=SYMBOL, side="buy", qty=0.01,
            state="confirmed", pine_entry_id="L", filled_qty=0.01,
        )
        # A foreign leg this run merely adopted for close-routing bookkeeping.
        ctx.upsert_order(
            "__pyne_adopted__foreign", symbol=SYMBOL, side="buy", qty=0.02,
            state="confirmed", filled_qty=0.02,
            extras={"kind": "position", ADOPTED_STARTUP_EXTRA_KEY: True},
        )
        broker = _PositionMockBroker(
            position=ExchangePosition(
                symbol=SYMBOL, side="long", size=0.03, entry_price=1_900.0,
                unrealized_pnl=0.0, liquidation_price=None,
                leverage=1.0, margin_mode="isolated",
            ),
        )
        engine, pos = _mk_engine(broker, ctx)

        engine.reconcile()  # startup adoption

        assert pos.size == 0.01, (
            "only the run's own filled slice is owned — the adopted foreign "
            "leg must not inflate the ownership clamp"
        )
        assert pos.sign == 1.0
        ctx.close()


def __test_startup_ownership_subtracts_retired_journal_exposure__(
        tmp_path: Path,
) -> None:
    """A partially closed entry owns only its venue-remaining slice.

    Some venues execute a close under their OWN close order id — never a
    journal row of the run — so the plugin books the closed quantity into the
    entry row's ``journal_exposure_retired`` extras counter instead of
    touching the monotone ``filled_qty`` execution watermark. Ownership
    reconstruction must subtract that counter (clamped into
    ``[0, filled_qty]``), or a restart over a partially closed position
    re-adopts exposure the venue no longer holds.
    """
    db = tmp_path / "broker.sqlite"
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        ctx.upsert_order(
            "own-entry", symbol=SYMBOL, side="buy", qty=0.02,
            state="confirmed", pine_entry_id="L", filled_qty=0.02,
            extras={"kind": "position",
                    JOURNAL_EXPOSURE_RETIRED_EXTRA_KEY: 0.01},
        )
        # An overshooting counter clamps to zero contribution, never flips
        # the row's sign in the owned sum.
        ctx.upsert_order(
            "over-retired", symbol=SYMBOL, side="sell", qty=0.03,
            state="confirmed", pine_entry_id="S", filled_qty=0.03,
            extras={"kind": "position",
                    JOURNAL_EXPOSURE_RETIRED_EXTRA_KEY: 0.05},
        )
        broker = _PositionMockBroker(
            position=ExchangePosition(
                symbol=SYMBOL, side="long", size=0.01, entry_price=1_900.0,
                unrealized_pnl=0.0, liquidation_price=None,
                leverage=1.0, margin_mode="isolated",
            ),
        )
        engine, pos = _mk_engine(broker, ctx)

        engine.reconcile()  # startup adoption

        assert pos.size == 0.01, (
            "the retired slice was already closed on the venue — only the "
            "remaining 0.01 is owned"
        )
        assert pos.sign == 1.0
        ctx.close()


def __test_owned_size_ignores_provider_vs_venue_symbol_domain__(
        tmp_path: Path,
) -> None:
    """Ownership reconstruction must not filter the journal by symbol.

    The engine's ``symbol`` is the provider ticker (``BTCUSDT.P`` for a
    perp), while plugins journal order rows under the venue wire symbol
    (``BTCUSDT``). A symbol-filtered journal query would match zero rows
    and wrongly report the restarting run as owning nothing.
    """
    db = tmp_path / "broker.sqlite"
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        ctx.upsert_order(
            "own-entry", symbol=SYMBOL, side="buy", qty=0.01,
            state="confirmed", pine_entry_id="L", filled_qty=0.01,
        )
        broker = _PositionMockBroker(
            position=ExchangePosition(
                symbol=SYMBOL, side="long", size=0.01, entry_price=1_900.0,
                unrealized_pnl=0.0, liquidation_price=None,
                leverage=1.0, margin_mode="isolated",
            ),
        )
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=broker,  # type: ignore[arg-type]
            position=pos,
            symbol=SYMBOL + ".P",
            run_tag=ctx.run_tag,
            mintick=1.0,
            store_ctx=ctx,
        )

        engine.reconcile()  # startup adoption

        assert pos.size == 0.01, (
            "the provider '.P' ticker must not hide the run's own "
            "venue-symbol journal rows from ownership reconstruction"
        )
        ctx.close()


def __test_startup_reconstructs_per_entry_trades_across_restart__(
        tmp_path: Path,
) -> None:
    """Adoption seeds one parent trade per real entry id (hedged multi-leg).

    Regression for the cTrader hedged over-close: two separately-opened
    1000-unit long legs (entry ids ``A`` / ``B``, one broker leg each) are
    adopted after a restart. The engine adopts the broker NET (2000) as one
    scalar; without per-entry reconstruction it seeds a single aggregate
    parent trade, so ``strategy.close("A")`` would size off the whole 2000 and
    flatten B's leg too. The durable order ledger keeps each entry's
    ``pine_entry_id`` + ``filled_qty`` across the restart, so adoption must
    rebuild two distinct 1000-unit trades keyed ``A`` and ``B``.
    """
    db = tmp_path / "broker.sqlite"
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        ctx.upsert_order(
            "entry-a", symbol=SYMBOL, side="buy", qty=1000.0,
            state="confirmed", pine_entry_id="A", filled_qty=1000.0,
        )
        ctx.upsert_order(
            "entry-b", symbol=SYMBOL, side="buy", qty=1000.0,
            state="confirmed", pine_entry_id="B", filled_qty=1000.0,
        )
        broker = _PositionMockBroker(
            position=ExchangePosition(
                symbol=SYMBOL, side="long", size=2000.0, entry_price=1.14232,
                unrealized_pnl=0.0, liquidation_price=None,
                leverage=1.0, margin_mode="cross",
            ),
        )
        engine, pos = _mk_engine(broker, ctx)

        engine.reconcile()  # startup adoption

        assert pos.size == 2000.0
        assert pos.sign == 1.0
        by_id = {t.entry_id: t.size for t in pos.open_trades}
        assert by_id == {"A": 1000.0, "B": 1000.0}, (
            "each entry id must own its own 1000-unit trade so a keyed "
            "close(id) reduces only that leg — got %r" % (by_id,)
        )
        ctx.close()


def __test_startup_pyramided_same_id_collapses_to_one_trade__(
        tmp_path: Path,
) -> None:
    """Two rows sharing one entry id adopt as a single summed parent trade.

    ``reconstruct_parent_trade`` de-dups by entry id, so the per-entry
    reconstruction must aggregate pyramided same-id rows into one trade whose
    size equals the adopted net — never drop the second row and undercount.
    """
    db = tmp_path / "broker.sqlite"
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        ctx.upsert_order(
            "entry-l1", symbol=SYMBOL, side="buy", qty=1000.0,
            state="confirmed", pine_entry_id="L", filled_qty=1000.0,
        )
        ctx.upsert_order(
            "entry-l2", symbol=SYMBOL, side="buy", qty=1000.0,
            state="confirmed", pine_entry_id="L", filled_qty=1000.0,
        )
        broker = _PositionMockBroker(
            position=ExchangePosition(
                symbol=SYMBOL, side="long", size=2000.0, entry_price=1.14232,
                unrealized_pnl=0.0, liquidation_price=None,
                leverage=1.0, margin_mode="cross",
            ),
        )
        engine, pos = _mk_engine(broker, ctx)

        engine.reconcile()  # startup adoption

        assert pos.size == 2000.0
        assert len(pos.open_trades) == 1
        assert pos.open_trades[0].entry_id == "L"
        assert pos.open_trades[0].size == 2000.0
        ctx.close()


# === Replayed engine-trigger partial legs without a parent ================


def __test_replayed_partial_legs_without_parent_are_dropped_not_dispatched__(
        tmp_path: Path,
) -> None:
    """Cross-cycle replayed legs with no parent in this run must not crash.

    The lane rotation re-uses Pine entry ids across cycles: a crashed
    cycle's engine-trigger leg rows replay into a fresh run whose venue
    book is flat and whose ``from_entry`` has neither a live envelope nor
    a persisted anchor (``_resolve_parent_opening_ref`` returns ``None``).
    The stale-parent adoption branch must cancel the legs, drop the
    reconstructed exit slot and keep the run alive — dispatching a fresh
    bracket is impossible (there is no parent to arm it against) and used
    to abort the whole run with a raw RuntimeError.
    """
    db = tmp_path / "broker.sqlite"
    broker = _MockBroker(capabilities=ExchangeCapabilities(
        partial_qty_bracket_exit=CapabilityLevel.SOFTWARE,
    ))
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, pos = _mk_engine(broker, ctx)
        pbe = engine._partial_bracket_engine
        intent_key = "S-X1\x00S"
        # A replayed leg always has a durable row (restart_replay loads the
        # ledger FROM these rows); the stale-cancel closes it via upsert.
        ctx.upsert_order(
            "prev-leg-sl", symbol=SYMBOL, side="buy", qty=0.5,
            state="confirmed", pine_entry_id="S",
        )
        leg = PartialBracketLeg(
            coid="prev-leg-sl", symbol=SYMBOL, pine_id="S-X1",
            from_entry="S", leg_kind=LEG_KIND_SL_PARTIAL,
            leg_state=LEG_STATE_ARMED, side="buy", qty=0.5,
            intent_key=intent_key, parent_pine_entry_id="S",
            parent_entry_dispatch_ref="prev-run-parent-coid",
            intent_partial_qty=0.5, trigger_level=110.0,
        )
        pbe._legs[leg.key] = leg
        pbe._legs_by_parent.setdefault((SYMBOL, "S"), set()).add(leg.key)
        # What restart_replay does for a replayed leg group: re-install the
        # persistent ``strategy.exit`` slot so build_intents re-derives it.
        pos.reconstruct_exit_order(
            pine_id="S-X1", from_entry="S", side="buy", qty=0.5,
            tp_price=None, sl_price=110.0,
            trail_price=None, trail_offset=None,
        )

        engine.sync(BAR_TS)  # must not raise

        assert not pbe.has_active_legs_for_intent(intent_key), (
            "the replayed legs must be cancelled as stale"
        )
        assert ("S-X1", "S") not in pos.exit_orders, (
            "the reconstructed exit slot must be dropped — otherwise every "
            "later sync re-derives a parentless exit intent"
        )
        assert broker.entry_calls == [] and broker.cancel_calls == []
        assert intent_key not in engine._active_intents
        ctx.close()


def __test_partial_bracket_dispatch_without_parent_soft_skips__(
        tmp_path: Path,
) -> None:
    """The no-parent dispatch guard is a per-intent soft-skip, not a crash.

    ``OrderSkippedByPlugin`` is caught at every ``_dispatch_new`` call
    site, so only the single bracket intent is dropped; a raw
    RuntimeError would propagate and abort the whole sync loop (and the
    run) for a recoverable condition.
    """
    db = tmp_path / "broker.sqlite"
    broker = _MockBroker(capabilities=ExchangeCapabilities(
        partial_qty_bracket_exit=CapabilityLevel.SOFTWARE,
    ))
    with BrokerStore(db, plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine, _pos = _mk_engine(broker, ctx)
        intent = ExitIntent(
            pine_id="S-X1", from_entry="S", symbol=SYMBOL, side="buy",
            qty=0.5, sl_price=110.0, is_partial_qty_bracket=True,
        )

        with pytest.raises(OrderSkippedByPlugin) as exc_info:
            engine._dispatch_engine_trigger_partial_bracket(intent)

        assert exc_info.value.reason == "partial_bracket_parent_untracked"
        assert not engine._partial_bracket_engine.has_active_legs_for_intent(
            intent.intent_key,
        )
        ctx.close()
