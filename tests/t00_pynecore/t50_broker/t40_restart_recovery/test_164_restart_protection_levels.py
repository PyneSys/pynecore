"""
The bot's own protection across a restart and an operator resume.

A restart must never judge a level the bot itself left on the venue as
someone else's edit (a false quarantine stops a healthy unattended bot), and
an operator resume accepts the venue as the operator left it — after which
the bot re-asserts its own exits once. Covers the broker-native fail-safe
stop (cTrader / Capital.com partial brackets) and the re-assert of the
strategy's persistent exits.
"""
import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from pynecore import lib
from pynecore.core.broker.exceptions import (
    ClientOrderIdSpentError,
    ExchangeOrderRejectedError,
)
from pynecore.core.broker.idempotency import (
    KIND_CLOSE,
    KIND_EXIT_SL,
    KIND_EXIT_TP,
    build_client_order_id,
)
from pynecore.core.broker.models import (
    CANCEL_REASON_VENUE_REDUCE_ONLY,
    DispatchEnvelope,
    ExchangeCapabilities,
    ExchangeOrder,
    ExchangePosition,
    ExitIntent,
    INTENT_KEY_SEP,
    OrderEvent,
    OrderStatus,
    OrderType,
    PositionLeg,
    QuarantineKind,
)
from pynecore.core.broker.native_failsafe_manager import (
    NATIVE_FAILSAFE_LEVELS_EXTRA,
    FailsafeHealth,
    FailsafeOwner,
    NativeBracketSnapshot,
)
from pynecore.core.broker.one_way_emulator import OneWayEmulator
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.protection_guard import ProtectionLevelGuard, ProtectionLevels
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.software_partial_bracket_engine import PartialBracketLeg
from pynecore.core.broker.storage import BrokerStore, RunContext
from pynecore.core.broker.store_helpers import LEG_KIND_SL_PARTIAL, LEG_STATE_ARMED
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.types.strategy import JOURNAL_WIRE_QTY_ANCHOR_EXTRA_KEY

SYMBOL = "EURUSD"
PLUGIN = "Mock"
BAR_TS = 1_700_000_000_000
PARENT = "parent-L"


@pytest.fixture(autouse=True)
def _stub_script():
    prev = lib._script
    lib._script = SimpleNamespace(initial_capital=1_000_000.0)
    try:
        yield
    finally:
        lib._script = prev


@dataclass
class _Broker:
    client_order_id_max_len = 30
    on_unexpected_cancel = "stop"
    position: ExchangePosition | None = None
    open_orders: list[ExchangeOrder] = field(default_factory=list)
    modify_exit_calls: list[tuple[DispatchEnvelope, DispatchEnvelope]] = field(
        default_factory=list)
    cancel_calls: list[DispatchEnvelope] = field(default_factory=list)
    exit_calls: list[DispatchEnvelope] = field(default_factory=list)
    modify_exit_errors: list[Exception] = field(default_factory=list)
    exit_errors: list[Exception | None] = field(default_factory=list)
    """Outcome of each next ``execute_exit``, in order: raised, or ``None`` to land."""
    cancel_settles: bool = True
    calls: list[str] = field(default_factory=list)
    """The order of the ``execute_exit`` / ``execute_cancel`` calls."""

    @staticmethod
    def get_capabilities() -> ExchangeCapabilities:
        return ExchangeCapabilities()

    async def get_position(self, symbol):
        return self.position

    async def get_open_orders(self, symbol=None) -> list[ExchangeOrder]:
        return list(self.open_orders)

    async def modify_exit(self, old, new):
        self.modify_exit_calls.append((old, new))
        if self.modify_exit_errors:
            raise self.modify_exit_errors.pop(0)
        return []

    async def execute_exit(self, envelope):
        self.exit_calls.append(envelope)
        if self.exit_errors and (error := self.exit_errors.pop(0)) is not None:
            raise error
        return []

    async def execute_cancel(self, envelope):
        self.calls.append("cancel")
        self.cancel_calls.append(envelope)
        return self.cancel_settles


def _open_ctx(store: BrokerStore) -> RunContext:
    return store.open_run(
        RunIdentity(strategy_id="t164", symbol=SYMBOL, timeframe="60",
                    account_id="test-account", label=None),
        script_source="// t164",
    )


def _engine(ctx: RunContext, broker: _Broker | None = None) -> OrderSyncEngine:
    return OrderSyncEngine(
        broker=broker or _Broker(),  # type: ignore[arg-type]
        position=BrokerPosition(), symbol=SYMBOL, run_tag=ctx.run_tag, mintick=0.0001,
        store_ctx=ctx,
    )


def _resume_previous_run(store: BrokerStore) -> None:
    """A previous process latched an intervention; the operator resumed it."""
    ctx = _open_ctx(store)
    engine = _engine(ctx)
    engine.record_quarantine("operator moved the fail-safe stop",
                             kind=QuarantineKind.EXTERNAL_INTERVENTION)
    assert engine.quarantine_id is not None
    store.request_quarantine_resume(ctx.run_id, engine.quarantine_id)
    ctx.close()


def _seed_parent(ctx: RunContext, saved: dict | None) -> None:
    extras: dict = {"kind": "position"}
    if saved is not None:
        extras[NATIVE_FAILSAFE_LEVELS_EXTRA] = saved
    ctx.upsert_order(PARENT, symbol=SYMBOL, side="buy", qty=1.0, filled_qty=1.0,
                     state="confirmed", pine_entry_id="L", extras=extras)


def _rehydrate(engine: OrderSyncEngine, puts: list[NativeBracketSnapshot] | None) -> None:
    """What the first post-restart sync does for a replayed partial-bracket SL leg.

    :param puts: Collects the native fail-safe PUTs; ``None`` runs without an
        actuator (a plugin that places no native fail-safe).
    """
    leg = PartialBracketLeg(
        coid="leg-sl", symbol=SYMBOL, pine_id="L-X1", from_entry="L",
        leg_kind=LEG_KIND_SL_PARTIAL, leg_state=LEG_STATE_ARMED, side="sell", qty=0.5,
        intent_key=f"L-X1{INTENT_KEY_SEP}L", parent_pine_entry_id="L",
        parent_entry_dispatch_ref=PARENT, intent_partial_qty=0.5, trigger_level=1.0970,
    )
    pbe = engine._partial_bracket_engine  # noqa: SLF001
    pbe._legs[leg.key] = leg  # noqa: SLF001
    pbe._legs_by_parent.setdefault((SYMBOL, "L"), set()).add(leg.key)  # noqa: SLF001
    if puts is not None:
        engine.set_native_bracket_dispatcher(puts.append)
    engine._current_bar_ts_ms = BAR_TS  # noqa: SLF001
    engine._rehydrate_native_failsafe_from_replayed_legs()  # noqa: SLF001


def _observe(engine: OrderSyncEngine, stop: float | None) -> None:
    engine.enqueue_native_bracket_observed(PARENT, stop_level=stop, profit_level=None,
                                           trailing_stop=None)


def _events(ctx: RunContext, kind: str) -> list[dict]:
    return list(ctx.iter_events_by_kind_since(kind, 0))


# --- native fail-safe -------------------------------------------------------------


def __test_a_restart_without_a_native_actuator_never_blocks_entries__(tmp_path: Path) -> None:
    """A restart on a venue without a fail-safe actuator stays healthy and never blocks entries."""
    # Measured on Bybit (no native fail-safe actuator) after a rotation with
    # an open partial bracket, 2026-10-17/18: the replayed parent started
    # DEGRADING, nothing could confirm it, and 30 s later DEGRADED dropped
    # every entry signal until the position was gone.
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        _seed_parent(ctx, None)
        engine = _engine(ctx)
        _rehydrate(engine, None)
        manager = engine._native_failsafe_manager  # noqa: SLF001
        state = manager.get_state(PARENT)
        assert state is not None and state.health is FailsafeHealth.HEALTHY
        engine.drive_native_failsafe(now_ms=BAR_TS + 3_600_000)
        assert state.health is FailsafeHealth.HEALTHY
        assert not manager.block_new_entry(symbol=SYMBOL, pine_id="L", bar_ts_ms=BAR_TS)

    with BrokerStore(tmp_path / "actuated.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        _seed_parent(ctx, None)
        engine = _engine(ctx)
        _rehydrate(engine, [])
        state = engine._native_failsafe_manager.get_state(PARENT)  # noqa: SLF001
        assert state is not None and state.health is FailsafeHealth.DEGRADING


@pytest.mark.parametrize("observed_first", [True, False],
                         ids=["observed-before-the-put", "observed-after-the-put"])
def __test_a_resume_accepts_the_operators_fail_safe_level_and_re_asserts_the_bots__(
        tmp_path: Path, observed_first: bool,
) -> None:
    """A resume accepts the operator's fail-safe level, whenever seen, and re-asserts the bot's."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        _resume_previous_run(store)
        ctx = _open_ctx(store)
        _seed_parent(ctx, {'levels': [[None, None, None], [1.0970, None, None]],
                           'confirmed': [1.0970, None, None]})
        engine = _engine(ctx)
        assert engine.resumed_from_quarantine
        puts: list[NativeBracketSnapshot] = []
        _rehydrate(engine, puts)

        if observed_first:
            _observe(engine, 1.0900)  # polled before the first live sync
        engine.drive_native_failsafe(now_ms=float(BAR_TS))
        if not observed_first:
            _observe(engine, 1.0900)  # a snapshot older than the PUT
            engine.drive_native_failsafe(now_ms=float(BAR_TS + 1_000))

        assert [p.stop_level for p in puts] == [pytest.approx(1.0970)]
        assert not engine.quarantined
        state = engine._native_failsafe_manager.get_state(PARENT)  # noqa: SLF001
        assert state is not None and state.owner is FailsafeOwner.ENGINE_FAILSAFE
        assert len(_events(ctx, 'native_failsafe_resume_level_accepted')) == 1

        _observe(engine, 1.0970)
        engine.drive_native_failsafe(now_ms=float(BAR_TS + 2_000))
        assert state.health is FailsafeHealth.HEALTHY
        ctx.close()


def __test_a_resume_whose_process_stopped_before_its_first_sync_is_not_lost__(
        tmp_path: Path,
) -> None:
    """The restarted process's connect failed: the next start still resumes."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        _resume_previous_run(store)
        died = _open_ctx(store)
        _seed_parent(died, {'levels': [[None, None, None], [1.0970, None, None]],
                            'confirmed': [1.0970, None, None]})
        assert _engine(died).resumed_from_quarantine
        died.close()

        ctx = _open_ctx(store)
        engine = _engine(ctx)
        assert engine.resumed_from_quarantine
        puts: list[NativeBracketSnapshot] = []
        _rehydrate(engine, puts)
        _observe(engine, 1.0900)
        engine.drive_native_failsafe(now_ms=float(BAR_TS))

        assert not engine.quarantined, "the operator's level was accepted by the resume"
        assert len(_events(ctx, 'native_failsafe_resume_level_accepted')) == 1
        ctx.close()


def __test_a_plain_restart_accepts_an_older_own_level_but_quarantines_a_foreign_one__(
        tmp_path: Path,
) -> None:
    """A plain restart accepts an older own fail-safe level but quarantines a foreign one."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        # The previous process sent 1.0950, then ratcheted to 1.0960 and died
        # before that PUT was answered.
        _seed_parent(ctx, {'levels': [[1.0950, None, None], [1.0960, None, None]],
                           'confirmed': [1.0950, None, None]})
        engine = _engine(ctx)
        puts: list[NativeBracketSnapshot] = []
        _rehydrate(engine, puts)

        _observe(engine, 1.0960)
        engine.drive_native_failsafe(now_ms=float(BAR_TS))
        assert not engine.quarantined, "the bot's own older level is never an edit"
        assert [p.stop_level for p in puts] == [pytest.approx(1.0970)]

        _observe(engine, 1.0800)
        engine.drive_native_failsafe(now_ms=float(BAR_TS + 1_000))
        assert engine.quarantined
        assert engine.quarantine_kind is QuarantineKind.EXTERNAL_INTERVENTION
        ctx.close()


def __test_a_plain_restart_without_a_record_reports_but_never_quarantines__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A plain restart without an own level record reports the level but never quarantines."""
    import logging

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        _seed_parent(ctx, None)
        engine = _engine(ctx)
        puts: list[NativeBracketSnapshot] = []
        _rehydrate(engine, puts)

        _observe(engine, 1.0900)
        engine.drive_native_failsafe(now_ms=float(BAR_TS))

        assert not engine.quarantined
        assert len(_events(ctx, 'native_failsafe_restart_unverified_level')) == 1
        assert any(r.levelno == logging.ERROR and "no own record" in r.getMessage()
                   for r in caplog.records)
        ctx.close()


def __test_every_fail_safe_put_is_recorded_before_it_is_sent__(tmp_path: Path) -> None:
    """Every fail-safe PUT is persisted on the parent row before it is sent."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        _seed_parent(ctx, None)
        engine = _engine(ctx)
        seen_on_record: list[list] = []

        def _dispatcher(snapshot: NativeBracketSnapshot) -> None:
            row = ctx.get_order(PARENT)
            assert row is not None
            seen_on_record.append(row.extras[NATIVE_FAILSAFE_LEVELS_EXTRA]['levels'])
            raise ConnectionError("the process dies before the answer")

        _rehydrate(engine, [])
        engine.set_native_bracket_dispatcher(_dispatcher)
        engine.drive_native_failsafe(now_ms=float(BAR_TS))

        assert seen_on_record and [1.097, None, None] in [
            [round(v, 4) if v is not None else None for v in triple]
            for triple in seen_on_record[0]]
        ctx.close()


def __test_a_failed_fail_safe_record_keeps_the_put_queued_for_the_next_sync__(
        tmp_path: Path,
) -> None:
    """A record that fails before its PUT sends nothing and keeps the snapshot queued."""
    import sqlite3

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        _seed_parent(ctx, None)
        engine = _engine(ctx)
        puts: list[NativeBracketSnapshot] = []
        _rehydrate(engine, puts)
        real_upsert = ctx.upsert_order
        failures = [sqlite3.OperationalError("disk I/O error")]

        def _upsert(*args, **kwargs):
            if failures:
                raise failures.pop()
            return real_upsert(*args, **kwargs)

        ctx.upsert_order = _upsert  # type: ignore[method-assign]
        with pytest.raises(sqlite3.OperationalError):
            engine.drive_native_failsafe(now_ms=float(BAR_TS))
        assert puts == []
        engine.drive_native_failsafe(now_ms=float(BAR_TS) + 1_000.0)
        assert len(puts) == 1
        row = ctx.get_order(PARENT)
        assert row is not None and row.extras[NATIVE_FAILSAFE_LEVELS_EXTRA]['levels']
        ctx.upsert_order = real_upsert  # type: ignore[method-assign]
        ctx.close()


# --- re-assert of the strategy's persistent exits after a resume --------------------


def _long(size: float) -> ExchangePosition:
    return ExchangePosition(
        symbol=SYMBOL, side="long", size=size, entry_price=1.1000,
        unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
    )


def _adopted_exit_run(store: BrokerStore, *, resumed: bool, mapping: list[str] | None,
                      ) -> tuple[RunContext, OrderSyncEngine, _Broker]:
    """A restarted run whose venue carries the exit the diff will adopt (``mapping``)."""
    from pynecore.lib.strategy import Order, _order_type_close

    if resumed:
        _resume_previous_run(store)
    ctx = _open_ctx(store)
    ctx.upsert_order("row-l", symbol=SYMBOL, side="buy", qty=1.0, filled_qty=1.0,
                     state="confirmed", pine_entry_id="L", extras={"kind": "position"})
    broker = _Broker(position=_long(1.0))
    engine = _engine(ctx, broker)
    engine.reconcile()
    engine._position.exit_orders[("L-X", "L")] = Order(  # noqa: SLF001
        "L", -1.0, order_type=_order_type_close, exit_id="L-X",
        limit=1.1200, stop=1.0900,
    )
    if mapping is not None:
        engine._order_mapping[f"L-X{INTENT_KEY_SEP}L"] = list(mapping)  # noqa: SLF001
    return ctx, engine, broker


def __test_a_resume_re_arms_an_adopted_order_based_exit_on_fresh_ids__(tmp_path: Path) -> None:
    """The operator may have moved or cancelled a leg: the bot restores its own bracket.

    The fresh bracket goes out in the same sync as the cancel, so the position
    is never left without the bot's levels until the next bar.
    """
    key = f"L-X{INTENT_KEY_SEP}L"
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True, mapping=["xchg-sl"])

        engine.sync(BAR_TS, last_price=1.1000)
        assert [c.intent.pine_id for c in broker.cancel_calls] == ["L-X"]
        assert len(broker.exit_calls) == 1, "re-armed in the same sync"
        rearmed = broker.exit_calls[0]
        assert isinstance(rearmed.intent, ExitIntent)
        assert (rearmed.intent.tp_price, rearmed.intent.sl_price) == (1.1200, 1.0900)
        cancelled = broker.cancel_calls[0]
        assert (rearmed.client_order_id(KIND_EXIT_SL)
                != cancelled.client_order_id(KIND_EXIT_SL)), \
            "fresh client order ids for the new bracket"
        assert key in engine.active_intents
        assert len(list(ctx.iter_events_by_kind_since('resume_exit_reasserted', 0))) == 1

        engine.sync(BAR_TS + 60_000, last_price=1.1000)
        engine.sync(BAR_TS + 120_000, last_price=1.1000)
        assert len(broker.exit_calls) == 1 and len(broker.cancel_calls) == 1, "once only"
        ctx.close()


def __test_a_re_arm_whose_cancel_did_not_settle_waits_for_it__(tmp_path: Path) -> None:
    """The old and the new legs must never rest together."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True, mapping=["xchg-sl"])
        broker.cancel_settles = False

        engine.sync(BAR_TS, last_price=1.1000)
        assert len(broker.cancel_calls) == 1
        assert broker.exit_calls == []

        broker.cancel_settles = True
        engine.sync(BAR_TS + 60_000, last_price=1.1000)
        assert len(broker.cancel_calls) == 2, "the parked cancel is retried first"
        assert len(broker.exit_calls) == 1, "then the bracket is re-armed"
        ctx.close()


def __test_a_resume_amends_an_adopted_position_attached_bracket_in_place__(
        tmp_path: Path) -> None:
    """A resume re-asserts an adopted position-attached bracket by amending it in place."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True,
                                                mapping=["bracket:pos-1"])
        engine.sync(BAR_TS, last_price=1.1000)

        assert broker.cancel_calls == []
        assert len(broker.modify_exit_calls) == 1
        old, new = broker.modify_exit_calls[0]
        assert old.intent == new.intent
        assert (new.intent.tp_price, new.intent.sl_price) == (1.1200, 1.0900)
        ctx.close()


@pytest.mark.parametrize(("resumed", "mapping"), [
    (False, ["xchg-sl"]),
    (True, None),
], ids=["plain-restart", "fresh-dispatch"])
def __test_no_re_assert_without_a_resume_or_for_a_freshly_dispatched_exit__(
        tmp_path: Path, resumed: bool, mapping: list[str] | None) -> None:
    """No re-assert happens on a plain restart or for an exit the restart dispatched afresh."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=resumed, mapping=mapping)
        engine.sync(BAR_TS, last_price=1.1000)
        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert broker.cancel_calls == [] and broker.modify_exit_calls == []
        assert len(broker.exit_calls) == (0 if mapping else 1)
        ctx.close()


def __test_an_interrupted_re_assert_is_retried_on_the_next_sync__(tmp_path: Path) -> None:
    """A re-assert cut short by a connection fault is sent again, and audited, on the next sync."""
    from pynecore.core.broker.exceptions import ExchangeConnectionError

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True,
                                                mapping=["bracket:pos-1"])
        broker.modify_exit_errors.append(ExchangeConnectionError("socket reset"))
        engine.sync(BAR_TS, last_price=1.1000)
        assert len(broker.modify_exit_calls) == 1
        assert list(ctx.iter_events_by_kind_since('resume_exit_reasserted', 0)) == []

        engine.sync(BAR_TS + 60_000, last_price=1.1000)
        assert len(broker.modify_exit_calls) == 2
        events = list(ctx.iter_events_by_kind_since('resume_exit_reasserted', 0))
        assert len(events) == 1

        engine.sync(BAR_TS + 120_000, last_price=1.1000)
        assert len(broker.modify_exit_calls) == 2
        ctx.close()


def __test_a_software_partial_bracket_is_not_re_asserted__(tmp_path: Path) -> None:
    """Its venue stop is the native fail-safe, which the restart handles on its own."""
    key = f"L-X{INTENT_KEY_SEP}L"
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True, mapping=["leg-tp"])
        leg = PartialBracketLeg(
            coid="leg-tp", symbol=SYMBOL, pine_id="L-X", from_entry="L",
            leg_kind=LEG_KIND_SL_PARTIAL, leg_state=LEG_STATE_ARMED, side="sell", qty=1.0,
            intent_key=key, parent_pine_entry_id="L", parent_entry_dispatch_ref="row-l",
            intent_partial_qty=1.0, trigger_level=1.0900,
        )
        pbe = engine._partial_bracket_engine  # noqa: SLF001
        pbe._legs[leg.key] = leg  # noqa: SLF001
        pbe._legs_by_parent.setdefault((SYMBOL, "L"), set()).add(leg.key)  # noqa: SLF001
        engine._resume_reassert = {key: ("leg-tp",)}  # noqa: SLF001
        engine._active_intents[key] = ExitIntent(  # noqa: SLF001
            pine_id="L-X", from_entry="L", symbol=SYMBOL, side="sell", qty=1.0,
            tp_price=1.1200, sl_price=1.0900,
        )

        engine._reassert_exits_after_resume()  # noqa: SLF001

        assert broker.cancel_calls == [] and broker.modify_exit_calls == []
        assert engine._resume_reassert == {}  # noqa: SLF001
        assert list(ctx.iter_events_by_kind_since('resume_exit_reasserted', 0)) == []
        ctx.close()


def __test_a_re_arm_waiting_for_its_cancel_is_not_reported_as_re_asserted__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The venue carries no bot level until the parked cancel lands."""
    import logging

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True, mapping=["xchg-sl"])
        broker.cancel_settles = False
        caplog.clear()

        engine.sync(BAR_TS, last_price=1.1000)

        assert broker.exit_calls == []
        assert not [r for r in caplog.records if "re-asserted after" in r.getMessage()]
        assert any(r.levelno == logging.WARNING and "not applied (rearm_deferred)"
                   in r.getMessage() for r in caplog.records)
        events = list(ctx.iter_events_by_kind_since('resume_exit_reasserted', 0))
        assert [e['mode'] for e in events] == ['rearm_deferred']
        ctx.close()


def __test_an_amend_the_plugin_skips_is_not_reported_as_re_asserted__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A re-assert amend the plugin skips is audited as skipped and dispatched afresh next sync."""
    from pynecore.core.broker.exceptions import OrderSkippedByPlugin

    key = f"L-X{INTENT_KEY_SEP}L"
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True,
                                                mapping=["bracket:pos-1"])
        broker.modify_exit_errors.append(
            OrderSkippedByPlugin("below min size", intent_key=key, reason="below_min_size"))
        caplog.clear()

        engine.sync(BAR_TS, last_price=1.1000)

        assert len(broker.modify_exit_calls) == 1
        assert not [r for r in caplog.records if "re-asserted after" in r.getMessage()]
        events = list(ctx.iter_events_by_kind_since('resume_exit_reasserted', 0))
        assert [e['mode'] for e in events] == ['amend_skipped']
        assert key not in engine.active_intents, "the next sync dispatches it afresh"
        ctx.close()


def __test_the_resumed_latch_ends_once_the_re_assert_went_out__(tmp_path: Path) -> None:
    """The resumed latch stays open until the owed re-assert went out, then ends as resumed."""
    from pynecore.core.broker.exceptions import ExchangeConnectionError

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True,
                                                mapping=["bracket:pos-1"])
        open_ids = [row.quarantine_id for row in store.open_quarantines()]
        assert len(open_ids) == 1
        broker.modify_exit_errors.append(ExchangeConnectionError("socket reset"))

        engine.sync(BAR_TS, last_price=1.1000)
        assert [row.quarantine_id for row in store.open_quarantines()] == open_ids, \
            "the re-assert is still owed"

        engine.sync(BAR_TS + 60_000, last_price=1.1000)
        assert store.open_quarantines() == []
        row = ctx.get_quarantine(open_ids[0])
        assert row is not None and row.end_reason == 'operator_resume'
        ctx.close()


# --- re-assert of a journaled exit the restarted diff dispatches again ---------------


@dataclass
class _JournalingBroker(_Broker):
    """A venue that answers an exit dispatch with ``refs`` and records closes."""

    refs: tuple[str, ...] = ("xchg-sl",)
    close_calls: list[DispatchEnvelope] = field(default_factory=list)
    journal: RunContext | None = None
    """Journals the exit's TP / SL leg rows the way a native-bracket plugin does."""
    leg_keys: bool = False
    """The leg rows name their leg after the exit key, as Capital.com's do."""
    trailing: bool = False
    leg_qty: float | None = None
    """The qty the venue rounded the legs to, as Bybit spot's lot step does."""
    wire_symbol: str = SYMBOL
    """The venue's spelling of the instrument the leg rows are journaled under."""

    async def execute_exit(self, envelope):
        self.calls.append("exit")
        self.exit_calls.append(envelope)
        if self.exit_errors and (error := self.exit_errors.pop(0)) is not None:
            raise error
        intent = envelope.intent
        if self.journal is not None and isinstance(intent, ExitIntent):
            for kind, leg, tp, sl in ((KIND_EXIT_TP, "TP", intent.tp_price, None),
                                      (KIND_EXIT_SL, "SL", None, intent.sl_price)):
                self.journal.upsert_order(
                    envelope.client_order_id(kind), symbol=self.wire_symbol, side=intent.side,
                    qty=intent.qty if self.leg_qty is None else self.leg_qty,
                    state="confirmed",
                    intent_key=(f"{intent.intent_key}{INTENT_KEY_SEP}{leg}"
                                if self.leg_keys else intent.intent_key),
                    from_entry=intent.from_entry, tp_level=tp, sl_level=sl,
                    trailing_stop=self.trailing and kind == KIND_EXIT_SL,
                    extras={"kind": "exit_leg"})
        return [ExchangeOrder(
            id=ref, symbol=SYMBOL, side="sell", order_type=OrderType.STOP, qty=1.0,
            filled_qty=0.0, remaining_qty=1.0, price=None, stop_price=1.0900,
            average_fill_price=None, status=OrderStatus.OPEN, timestamp=0.0, fee=0.0,
            fee_currency="", client_order_id=envelope.client_order_id(KIND_EXIT_SL),
        ) for ref in self.refs]

    async def execute_close(self, envelope):
        self.close_calls.append(envelope)
        return ExchangeOrder(
            id=f"close-{len(self.close_calls)}", symbol=SYMBOL, side="sell",
            order_type=OrderType.MARKET, qty=1.0, filled_qty=0.0, remaining_qty=1.0,
            price=None, stop_price=None, average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="",
            client_order_id=envelope.client_order_id(KIND_CLOSE),
        )

    @staticmethod
    def get_residual_orders_after_bracket_attach_reject(_context) -> list[str]:
        return []

    async def cancel_broker_order_ref(self, ref) -> None:
        raise AssertionError(f"unexpected residual cancel of {ref}")


def _strategy_exit(engine: OrderSyncEngine) -> None:
    """The strategy's persistent exit, as the script declares it on every start."""
    from pynecore.lib.strategy import Order, _order_type_close

    engine._position.exit_orders[("L-X", "L")] = Order(  # noqa: SLF001
        "L", -1.0, order_type=_order_type_close, exit_id="L-X",
        limit=1.1200, stop=1.0900,
    )


def _restart_with_a_journaled_exit(
        store: BrokerStore, *, refs: tuple[str, ...], resumed: bool, declared: bool = True,
        leg_keys: bool = False, trailing: bool = False, leg_qty: float | None = None,
        cancelled: str | None = None, wire_qty: float | None = None,
        forget_envelope: bool = False, spent: str | None = None, wire_symbol: str = SYMBOL,
) -> tuple[RunContext, OrderSyncEngine, _JournalingBroker, DispatchEnvelope]:
    """The previous process dispatched the exit; the next one starts over it.

    Nothing seeds the restarted engine's order mapping: what it does with the
    exit is what a real restart does.

    :param declared: The restarted script declares the exit again. A script
        that places it only on its signal bar does not.
    :param cancelled: The leg kind of the order the operator cancelled: its
        leg row is closed in the previous process. A cancelled take-profit is
        closed after the take-profit row of an earlier dispatch of the exit.
    :param wire_qty: The entry row is journaled in this venue wire unit
        quantity (inverse contracts), not in the position's base unit.
    :param forget_envelope: The exit's dispatch anchor is gone from the
        journal while its legs still rest on the venue.
    :param spent: The take-profit leg filled; ``"stop-cancelled"`` closes the
        stop leg too, ``"stop-live"`` leaves it resting. The exit's dispatch
        anchor stays journaled.
    :param wire_symbol: The plugin journals the entry and leg rows under this
        venue spelling of the engine's chart ticker.
    """
    first = _open_ctx(store)
    entry_qty = 1.0 if wire_qty is None else wire_qty
    entry_extras: dict = {"kind": "position"}
    if wire_qty is not None:
        entry_extras[JOURNAL_WIRE_QTY_ANCHOR_EXTRA_KEY] = "1.1"
    first.upsert_order("row-l", symbol=wire_symbol, side="buy", qty=entry_qty,
                       filled_qty=entry_qty,
                       state="confirmed", pine_entry_id="L", extras=entry_extras)
    previous_broker = _JournalingBroker(position=_long(1.0), refs=refs, journal=first,
                                        leg_keys=leg_keys, trailing=trailing,
                                        leg_qty=leg_qty, wire_symbol=wire_symbol)
    previous = _engine(first, previous_broker)
    # An earlier dispatch of the same exit, released no sooner than the cancelled leg
    earlier = build_client_order_id(run_tag=first.run_tag, pine_id="L-X",
                                    bar_ts_ms=BAR_TS - 60_000, kind=KIND_EXIT_TP)
    if cancelled == KIND_EXIT_TP:
        first.upsert_order(earlier, symbol=wire_symbol, side="sell", qty=1.0, state="confirmed",
                           intent_key=f"L-X{INTENT_KEY_SEP}L", from_entry="L",
                           tp_level=1.1500, extras={"kind": "exit_leg"})
    previous.reconcile()
    _strategy_exit(previous)
    previous.sync(BAR_TS, last_price=1.1000)
    assert len(previous_broker.exit_calls) == 1
    journaled = previous_broker.exit_calls[0]
    if cancelled is not None:
        first.close_order(journaled.client_order_id(cancelled))
    if cancelled == KIND_EXIT_TP:
        first.close_order(earlier)
    if forget_envelope:
        first.record_complete(f"L-X{INTENT_KEY_SEP}L")
    if spent is not None:
        tp_coid = journaled.client_order_id(KIND_EXIT_TP)
        first.upsert_order(tp_coid, symbol=SYMBOL, side="sell", qty=1.0, filled_qty=1.0,
                           state="confirmed", intent_key=f"L-X{INTENT_KEY_SEP}L",
                           from_entry="L", tp_level=1.1200, extras={"kind": "exit_leg"})
        first.close_order(tp_coid)
        if spent == "stop-cancelled":
            first.close_order(journaled.client_order_id(KIND_EXIT_SL))
    if resumed:
        previous.record_quarantine("operator moved the stop-loss",
                                   kind=QuarantineKind.EXTERNAL_INTERVENTION)
        assert previous.quarantine_id is not None
        store.request_quarantine_resume(first.run_id, previous.quarantine_id)
    first.close()

    ctx = _open_ctx(store)
    broker = _JournalingBroker(position=_long(1.0), refs=refs)
    engine = _engine(ctx, broker)
    engine.reconcile()
    if declared:
        _strategy_exit(engine)
    return ctx, engine, broker, journaled


def __test_a_resume_re_arms_a_journaled_order_based_exit_the_restart_dispatched_again__(
        tmp_path: Path) -> None:
    """The same client order id may come back as the operator left it: re-arm on fresh ids."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-sl",), resumed=True)

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        redispatched, rearmed = broker.exit_calls
        assert (redispatched.client_order_id(KIND_EXIT_SL)
                == journaled.client_order_id(KIND_EXIT_SL))
        assert [c.intent.pine_id for c in broker.cancel_calls] == ["L-X"]
        assert (rearmed.client_order_id(KIND_EXIT_SL)
                != journaled.client_order_id(KIND_EXIT_SL))
        assert isinstance(rearmed.intent, ExitIntent)
        assert (rearmed.intent.tp_price, rearmed.intent.sl_price) == (1.1200, 1.0900)
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == ['rearm']
        assert store.open_quarantines() == []
        assert not engine.quarantined

        engine.sync(BAR_TS + 120_000, last_price=1.1000)
        assert len(broker.exit_calls) == 2 and len(broker.cancel_calls) == 1, "once only"
        ctx.close()


def __test_a_resume_amends_a_journaled_position_attached_exit_the_restart_dispatched_again__(
        tmp_path: Path) -> None:
    """A resume amends a journaled position-attached exit the restart dispatched again."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, _journaled = _restart_with_a_journaled_exit(
            store, refs=("bracket:pos-1",), resumed=True)

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert len(broker.exit_calls) == 1
        assert broker.cancel_calls == []
        assert len(broker.modify_exit_calls) == 1
        old, new = broker.modify_exit_calls[0]
        assert old.intent == new.intent
        assert (new.intent.tp_price, new.intent.sl_price) == (1.1200, 1.0900)
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == ['amend']
        assert store.open_quarantines() == []
        ctx.close()


@pytest.mark.parametrize("refs", [("xchg-sl",), ("bracket:pos-1",)],
                         ids=["order-based", "position-attached"])
def __test_a_plain_restart_never_re_asserts_a_journaled_exit__(
        tmp_path: Path, refs: tuple[str, ...]) -> None:
    """A plain restart never re-asserts a journaled exit, order-based or position-attached."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, _journaled = _restart_with_a_journaled_exit(
            store, refs=refs, resumed=False)

        engine.sync(BAR_TS + 60_000, last_price=1.1000)
        engine.sync(BAR_TS + 120_000, last_price=1.1000)

        assert len(broker.exit_calls) == 1
        assert broker.cancel_calls == [] and broker.modify_exit_calls == []
        assert _events(ctx, 'resume_exit_reasserted') == []
        ctx.close()


@pytest.mark.parametrize(("refs", "leg_keys"), [
    (("xchg-tp", "xchg-sl"), False),
    (("pos-1:tp", "pos-1:sl"), True),
], ids=["order-legs", "legs-keyed-by-leg"])
def __test_a_resume_re_arms_a_journaled_exit_the_restarted_script_does_not_declare__(
        tmp_path: Path, refs: tuple[str, ...], leg_keys: bool) -> None:
    """The exit was placed on a signal bar of the previous process: the journal rebuilds it.

    Measured live: Capital.com cycle 300 -- the operator removed the stop-loss,
    resumed, and the position stayed without the bot's stop for the rest of the
    round.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=refs, resumed=True, declared=False, leg_keys=leg_keys)

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        redispatched, rearmed = broker.exit_calls
        assert (redispatched.client_order_id(KIND_EXIT_SL)
                == journaled.client_order_id(KIND_EXIT_SL))
        assert [c.intent.pine_id for c in broker.cancel_calls] == ["L-X"]
        assert isinstance(rearmed.intent, ExitIntent)
        assert (rearmed.intent.tp_price, rearmed.intent.sl_price) == (1.1200, 1.0900)
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == ['rearm']
        assert store.open_quarantines() == []
        ctx.close()


def __test_a_resume_restores_the_cancelled_leg_of_an_undeclared_exit_over_the_full_trade__(
        tmp_path: Path) -> None:
    """The operator cancelled the take-profit order; the venue rounded the legs' qty.

    Measured live: Bybit spot cycle 316 -- the cancelled take-profit's leg row
    was closed, the rebuilt exit came back without it, and its lot-rounded qty
    made it a partial exit armed beside the stop the venue still held.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=True, declared=False,
            leg_qty=0.999, cancelled=KIND_EXIT_TP)

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        redispatched, rearmed = broker.exit_calls
        assert (redispatched.client_order_id(KIND_EXIT_SL)
                == journaled.client_order_id(KIND_EXIT_SL))
        assert isinstance(rearmed.intent, ExitIntent)
        assert (rearmed.intent.tp_price, rearmed.intent.sl_price) == (1.1200, 1.0900)
        assert rearmed.intent.qty == 1.0
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == ['rearm']
        assert store.open_quarantines() == []
        ctx.close()


def __test_a_resume_restores_the_cancelled_stop_of_an_entry_journaled_in_wire_units__(
        tmp_path: Path) -> None:
    """The adopted trade keeps its entry id when the journal's qty is in venue contracts.

    Measured live: Bybit inverse cycle 311 -- the operator cancelled the stop,
    resumed, and the adoption seeded the position under the synthetic entry id
    (the contracts could not be summed against the base-unit net), so the
    journal rebuild found no trade of ``L`` and the stop never came back.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=True, declared=False,
            cancelled=KIND_EXIT_SL, wire_qty=110_000.0)

        assert [t.entry_id for t in engine._position.open_trades] == ["L"]  # noqa: SLF001
        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        redispatched, rearmed = broker.exit_calls
        assert (redispatched.client_order_id(KIND_EXIT_TP)
                == journaled.client_order_id(KIND_EXIT_TP))
        assert isinstance(rearmed.intent, ExitIntent)
        assert (rearmed.intent.tp_price, rearmed.intent.sl_price) == (1.1200, 1.0900)
        assert rearmed.intent.qty == 1.0
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == ['rearm']
        assert store.open_quarantines() == []
        ctx.close()


def __test_a_resume_restores_the_cancelled_take_profit_of_legs_journaled_in_the_venue_spelling__(
        tmp_path: Path) -> None:
    """The plugin journals under the venue's symbol, the engine trades the chart ticker.

    Measured live: Bybit inverse cycle 319 -- the operator removed the
    take-profit and resumed; the journal rebuild looked for ``BTCUSD.P`` rows
    while the plugin had journaled the exit legs under ``BTCUSD``, so the
    take-profit stayed off the venue until the script declared the exit afresh.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=True, declared=False,
            cancelled=KIND_EXIT_TP, wire_qty=110_000.0, wire_symbol="EUR/USD")

        assert [t.entry_id for t in engine._position.open_trades] == ["L"]  # noqa: SLF001
        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        redispatched, rearmed = broker.exit_calls
        assert (redispatched.client_order_id(KIND_EXIT_SL)
                == journaled.client_order_id(KIND_EXIT_SL))
        assert isinstance(rearmed.intent, ExitIntent)
        assert (rearmed.intent.tp_price, rearmed.intent.sl_price) == (1.1200, 1.0900)
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == ['rearm']
        assert store.open_quarantines() == []
        ctx.close()


@pytest.mark.parametrize("cancelled", [None, KIND_EXIT_SL], ids=["as-armed", "trail-cancelled"])
def __test_a_resume_leaves_an_undeclared_trailing_exit_as_the_venue_shows_it__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture, cancelled: str | None) -> None:
    """The leg rows keep no activation level, so no faithful trailing exit can be rebuilt.

    Nor can it from its take-profit leg once the operator cancelled the trailing stop.
    """
    import logging

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, _journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-sl",), resumed=True, declared=False, trailing=True,
            cancelled=cancelled)
        caplog.clear()

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert broker.exit_calls == [] and broker.cancel_calls == []
        assert any(r.levelno == logging.WARNING and "trailing exit" in r.getMessage()
                   for r in caplog.records)
        ctx.close()


@pytest.mark.parametrize("settles", [True, False], ids=["cancel-settles", "cancel-pending"])
def __test_an_exit_declared_afresh_after_a_restart_replaces_the_legs_its_earlier_dispatch_left__(
        tmp_path: Path, settles: bool) -> None:
    """The old legs are cancelled first; the new bracket never rests beside them.

    Measured live: Bybit inverse cycle 312 -- the previous cycle's take-profit
    of ``L-X`` still rested when the restarted script declared ``L-X`` again on
    a new signal; the fresh take-profit went out beside it, the venue
    truncated the reduce-only leg to zero and the parent was closed
    defensively.
    """
    from pynecore.lib.strategy import Order, _order_type_close

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, _journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=False, declared=False,
            forget_envelope=True)
        broker.cancel_settles = settles
        engine.sync(BAR_TS + 60_000, last_price=1.1000)
        assert broker.calls == []

        engine._position.exit_orders[("L-X", "L")] = Order(  # noqa: SLF001
            "L", -1.0, order_type=_order_type_close, exit_id="L-X",
            limit=1.1300, stop=1.0950,
        )
        engine.sync(BAR_TS + 120_000, last_price=1.1000)

        assert [c.intent.pine_id for c in broker.cancel_calls] == ["L-X"]
        if not settles:
            assert broker.calls == ["cancel"], "no fresh bracket beside the live legs"
            ctx.close()
            return
        assert broker.calls == ["cancel", "exit"]
        fresh = broker.exit_calls[0].intent
        assert isinstance(fresh, ExitIntent)
        assert (fresh.tp_price, fresh.sl_price) == (1.1300, 1.0950)
        assert fresh.qty == 1.0
        assert not engine.quarantined

        engine.sync(BAR_TS + 180_000, last_price=1.1000)
        assert broker.calls == ["cancel", "exit"], "once only"
        ctx.close()


@pytest.mark.parametrize("spent", ["stop-cancelled", "stop-live"])
def __test_an_exit_declared_afresh_after_its_journaled_dispatch_was_spent_mints_fresh_ids__(
        tmp_path: Path, spent: str) -> None:
    """A filled leg spends the dispatch: its ids must not go out again.

    Measured live: bybit-spot cycle 374 -- the previous cycle's take-profit
    filled at startup and its stop was cancelled; the restarted script's
    ``L-X`` on a new signal reused the journaled ids, the venue handed back
    the filled take-profit and refused the stop as spent, and the parent's
    defensive close shrank to an unplaceable dust size: halt. A stop leg of
    the spent dispatch still resting is cancelled before the fresh bracket.
    """
    from pynecore.lib.strategy import Order, _order_type_close

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=False, declared=False, spent=spent)
        engine._position.exit_orders[("L-X", "L")] = Order(  # noqa: SLF001
            "L", -1.0, order_type=_order_type_close, exit_id="L-X",
            limit=1.1300, stop=1.0950,
        )
        engine.sync(BAR_TS + 120_000, last_price=1.1000)

        assert broker.calls == (["exit"] if spent == "stop-cancelled" else ["cancel", "exit"])
        fresh = broker.exit_calls[0]
        for kind in (KIND_EXIT_TP, KIND_EXIT_SL):
            assert fresh.client_order_id(kind) != journaled.client_order_id(kind)
        assert isinstance(fresh.intent, ExitIntent)
        assert (fresh.intent.tp_price, fresh.intent.sl_price) == (1.1300, 1.0950)
        ctx.close()


@pytest.mark.parametrize("cancelled", [KIND_EXIT_TP, KIND_EXIT_SL],
                         ids=["take-profit-removed", "stop-removed"])
@pytest.mark.parametrize("settles", [True, False], ids=["cancel-settles", "cancel-pending"])
def __test_a_leg_id_spent_by_the_operator_never_doubles_the_leg_still_resting__(
        tmp_path: Path, settles: bool, cancelled: str) -> None:
    """The venue refuses the removed leg's id: the other leg goes before the fresh pair.

    Measured live: bybit-inverse cycle 557 -- the operator removed the
    take-profit of a position resumed over a restart, the re-asserted exit went
    out under its journaled ids, the venue refused the take-profit's id as
    spent before the stop was sent, and the fresh pair put a second stop beside
    the one the previous process had left resting.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=True, declared=False,
            cancelled=cancelled)
        live, kind = (("sl", KIND_EXIT_SL) if cancelled == KIND_EXIT_TP
                      else ("tp", KIND_EXIT_TP))
        ctx.upsert_order(journaled.client_order_id(kind), exchange_order_id=f"xchg-{live}")
        _rest_journaled_legs(broker, journaled)
        broker.open_orders = [o for o in broker.open_orders if o.id == f"xchg-{live}"]
        broker.exit_errors = [ClientOrderIdSpentError("orderLinkId is spent")]
        broker.refs = ("xchg-tp-2", "xchg-sl-2")
        broker.cancel_settles = settles

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert (broker.exit_calls[0].client_order_id(cancelled)
                == journaled.client_order_id(cancelled))
        if not settles:
            assert broker.calls == ["exit", "cancel"], "no fresh bracket beside the live leg"
            assert not engine.quarantined
            broker.cancel_settles = True
            engine.sync(BAR_TS + 120_000, last_price=1.1000)
        assert broker.calls == ["exit", *["cancel"] * (1 if settles else 2), "exit"]
        fresh = broker.exit_calls[-1]
        for kind in (KIND_EXIT_TP, KIND_EXIT_SL):
            assert fresh.client_order_id(kind) != journaled.client_order_id(kind)
        assert isinstance(fresh.intent, ExitIntent)
        assert (fresh.intent.tp_price, fresh.intent.sl_price) == (1.1200, 1.0900)

        engine._route_event(_leg_cancelled(live, journaled))  # noqa: SLF001
        assert not engine.quarantined
        assert _intervention_quarantines(store) == []
        ctx.close()


def __test_a_leg_the_plugin_rolled_back_after_a_spent_id_is_no_intervention__(
        tmp_path: Path) -> None:
    """The plugin cancelled the resting sibling itself: its push is the bot's own cancel."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=True, declared=False,
            cancelled=KIND_EXIT_SL)
        _rest_journaled_legs(broker, journaled)
        broker.open_orders = [o for o in broker.open_orders if o.id == "xchg-tp"]
        broker.exit_errors = [ClientOrderIdSpentError("orderLinkId is spent")]
        broker.refs = ("xchg-tp-2", "xchg-sl-2")
        rolled_back = journaled.client_order_id(KIND_EXIT_TP)
        place = broker.execute_exit

        async def roll_back_and_refuse(envelope):
            if envelope.client_order_id(KIND_EXIT_TP) == rolled_back:
                ctx.close_order(rolled_back)
            return await place(envelope)

        broker.execute_exit = roll_back_and_refuse  # type: ignore[method-assign]
        engine.sync(BAR_TS + 60_000, last_price=1.1000)
        assert broker.calls == ["exit", "exit"]

        engine._route_event(_leg_cancelled("tp", journaled))  # noqa: SLF001
        assert not engine.quarantined
        assert _intervention_quarantines(store) == []
        ctx.close()


def __test_a_plain_restart_rebuilds_no_undeclared_journaled_exit__(tmp_path: Path) -> None:
    """Without a resume the next cycle's script owns the book: the legs stay journal-only."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, _journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-sl",), resumed=False, declared=False)

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert broker.exit_calls == [] and broker.cancel_calls == []
        assert ("L-X", "L") not in engine._position.exit_orders  # noqa: SLF001
        ctx.close()


def _rest_journaled_legs(broker: _Broker, journaled: DispatchEnvelope) -> None:
    """The venue still lists both legs of the journaled exit among its open orders."""
    broker.open_orders = [ExchangeOrder(
        id=f"xchg-{leg}", symbol=SYMBOL, side="sell", order_type=order_type, qty=1.0,
        filled_qty=0.0, remaining_qty=1.0, price=price, stop_price=stop,
        average_fill_price=None, status=OrderStatus.OPEN, timestamp=0.0, fee=0.0,
        fee_currency="", reduce_only=True, client_order_id=journaled.client_order_id(kind),
    ) for leg, kind, order_type, price, stop in (
        ("tp", KIND_EXIT_TP, OrderType.LIMIT, 1.1200, None),
        ("sl", KIND_EXIT_SL, OrderType.STOP, None, 1.0900),
    )]


def _leg_cancelled(leg: str, journaled: DispatchEnvelope, *,
                   reason: str | None = None) -> OrderEvent:
    """The venue's ``cancelled`` push for one leg of the journaled exit."""
    kind = KIND_EXIT_TP if leg == "tp" else KIND_EXIT_SL
    return OrderEvent(
        order=ExchangeOrder(
            id=f"xchg-{leg}", symbol=SYMBOL, side="sell", order_type=OrderType.STOP, qty=1.0,
            filled_qty=0.0, remaining_qty=1.0, price=None, stop_price=None,
            average_fill_price=None, status=OrderStatus.CANCELLED, timestamp=0.0, fee=0.0,
            fee_currency="", reduce_only=True, client_order_id=journaled.client_order_id(kind),
        ),
        event_type="cancelled", fill_price=None, fill_qty=None, timestamp=0.0,
        pine_id="L-X", from_entry="L", cancel_reason=reason,
    )


def _intervention_quarantines(store: BrokerStore) -> list:
    return [q for q in store.open_quarantines()
            if q.kind == QuarantineKind.EXTERNAL_INTERVENTION]


def __test_a_cancel_of_a_resumed_positions_journaled_leg_after_a_plain_restart_is_an_intervention__(
        tmp_path: Path) -> None:
    """The restart binds the legs it resumes the position with: their cancel is judged.

    Measured live: bybit-inverse cycle 390 -- the previous cycle armed ``L-X``
    on its signal bar, the supervisor restarted the bot over the position, and
    the intruder cancelled the take-profit. The restarted engine had no id of
    the legs, logged the push as an anonymous external cancel, and no
    quarantine latched over the bot's removed protection.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=False, declared=False)
        _rest_journaled_legs(broker, journaled)
        engine.sync(BAR_TS + 60_000, last_price=1.1000)
        assert broker.exit_calls == [] and broker.cancel_calls == []

        engine._route_event(_leg_cancelled("tp", journaled))  # noqa: SLF001

        assert engine.quarantined
        assert len(_intervention_quarantines(store)) == 1
        ctx.close()


def __test_the_bots_own_sweep_of_a_journaled_leg_after_a_plain_restart_is_no_intervention__(
        tmp_path: Path) -> None:
    """The parent closed, the bot cancels the legs it left: their pushes echo its own cancel."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=False, declared=False)
        _rest_journaled_legs(broker, journaled)
        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        engine._cleanup_position_tracking("L")  # noqa: SLF001
        assert [c.intent.pine_id for c in broker.cancel_calls] == ["L-X"]
        for leg in ("tp", "sl"):
            engine._route_event(_leg_cancelled(leg, journaled))  # noqa: SLF001

        assert not engine.quarantined
        assert _intervention_quarantines(store) == []
        ctx.close()


def __test_a_venue_driven_cancel_of_a_journaled_leg_after_a_plain_restart_is_no_intervention__(
        tmp_path: Path) -> None:
    """A venue's reduce-only cancel of a journaled leg after a restart is no intervention."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=False, declared=False)
        _rest_journaled_legs(broker, journaled)
        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        engine._route_event(  # noqa: SLF001
            _leg_cancelled("tp", journaled, reason=CANCEL_REASON_VENUE_REDUCE_ONLY))

        assert not engine.quarantined
        assert _intervention_quarantines(store) == []
        ctx.close()


def __test_an_exit_declared_afresh_over_bound_journaled_legs_replaces_them_as_its_own__(
        tmp_path: Path) -> None:
    """The replaced legs' cancel pushes are the bot's own, not an intervention."""
    from pynecore.lib.strategy import Order, _order_type_close

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-tp", "xchg-sl"), resumed=False, declared=False,
            forget_envelope=True)
        _rest_journaled_legs(broker, journaled)
        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        broker.refs = ("xchg-tp-2", "xchg-sl-2")
        engine._position.exit_orders[("L-X", "L")] = Order(  # noqa: SLF001
            "L", -1.0, order_type=_order_type_close, exit_id="L-X",
            limit=1.1300, stop=1.0950,
        )
        engine.sync(BAR_TS + 120_000, last_price=1.1000)
        assert broker.calls == ["cancel", "exit"]
        for leg in ("tp", "sl"):
            engine._route_event(_leg_cancelled(leg, journaled))  # noqa: SLF001

        assert not engine.quarantined
        assert _intervention_quarantines(store) == []
        ctx.close()


def __test_a_re_assert_over_a_crossed_level_closes_the_parent_at_market__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The bot's own stop is already crossed after the resume: Pine's exit, not 'not applied'."""
    import logging

    from pynecore.core.broker.exceptions import ExchangeOrderRejectedError

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, _journaled = _restart_with_a_journaled_exit(
            store, refs=("bracket:pos-1",), resumed=True)
        broker.modify_exit_errors.append(
            ExchangeOrderRejectedError("stop above the market", level_crossed=True))
        caplog.clear()

        engine.sync(BAR_TS + 60_000, last_price=1.0850)

        assert len(broker.modify_exit_calls) == 1
        assert len(broker.close_calls) == 1
        close = broker.close_calls[0].intent
        assert getattr(close, 'synthetic_kind', None) == 'defensive_close'
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == [
            'crossed_close']
        assert not [r for r in caplog.records if "not applied" in r.getMessage()]
        assert any(r.levelno == logging.WARNING and "closed at market" in r.getMessage()
                   for r in caplog.records)
        assert not engine.quarantined
        ctx.close()


@pytest.mark.parametrize(("crossed", "level_name"), [(True, "WARNING"), (False, "ERROR")],
                         ids=["crossed", "refused"])
def __test_a_replay_refusal_over_a_crossed_level_is_explained_on_a_plain_restart__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture, crossed: bool, level_name: str,
) -> None:
    """The market crossing the journaled level explains the refusal; nothing else does."""
    import logging

    from pynecore.core.broker.exceptions import ExchangeOrderRejectedError
    from pynecore.core.broker.one_way_emulator import BracketReplayRefusal

    key = f"L-X{INTENT_KEY_SEP}L"
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        engine = _engine(ctx)
        engine._one_way_emulator._replay_refusals.append(BracketReplayRefusal(  # noqa: SLF001
            intent_key=key, leg_id="10", tp_price=1.1200, sl_price=1.0900,
            error=ExchangeOrderRejectedError("stop above the market", level_crossed=crossed),
        ))
        caplog.clear()

        engine._note_bracket_replay_refusals()  # noqa: SLF001

        records = [r for r in caplog.records
                   if "refused to re-assert bracket" in r.getMessage()]
        assert [r.levelno for r in records] == [getattr(logging, level_name)]
        events = _events(ctx, 'bracket_replay_refused')
        assert [(e['level_crossed'], e['resumed']) for e in events] == [(crossed, False)]
        ctx.close()


# --- a refused, declined or unconfirmed re-assert ------------------------------------


def __test_a_re_assert_declined_by_a_closed_market_is_retried_before_the_resume_ends__(
        tmp_path: Path) -> None:
    """A re-assert a closed market declined is retried, and only then does the resume end."""
    from pynecore.core.broker.exceptions import MarketClosedError

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True,
                                                mapping=["bracket:pos-1"])
        open_ids = [row.quarantine_id for row in store.open_quarantines()]
        broker.modify_exit_errors.append(MarketClosedError("market closed"))

        engine.sync(BAR_TS, last_price=1.1000)
        assert len(broker.modify_exit_calls) == 1
        assert _events(ctx, 'resume_exit_reasserted') == []
        assert [row.quarantine_id for row in store.open_quarantines()] == open_ids, \
            "the re-assert is still owed"

        engine.sync(BAR_TS + 60_000, last_price=1.1000)
        assert len(broker.modify_exit_calls) == 2, "sent again once the market reopens"
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == ['amend']
        assert store.open_quarantines() == []
        ctx.close()


def __test_a_re_assert_amend_the_venue_refuses_is_dispatched_fresh_at_once__(
        tmp_path: Path) -> None:
    """The levels the operator left are not the bot's: a refusal never keeps them silently."""
    from pynecore.core.broker.exceptions import ExchangeOrderRejectedError

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, _journaled = _restart_with_a_journaled_exit(
            store, refs=("bracket:pos-1",), resumed=True)
        broker.modify_exit_errors.append(ExchangeOrderRejectedError("venue rule"))

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert len(broker.modify_exit_calls) == 1
        assert len(broker.exit_calls) == 2, "the restart's dispatch, then the fresh re-assert"
        fresh = broker.exit_calls[1].intent
        assert isinstance(fresh, ExitIntent)
        assert (fresh.tp_price, fresh.sl_price) == (1.1200, 1.0900)
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == ['amend']
        assert store.open_quarantines() == []
        assert not engine.quarantined
        ctx.close()


def __test_a_re_assert_the_venue_refuses_twice_closes_the_parent_defensively__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A re-assert the venue refuses twice closes the parent defensively and blocks entries."""
    from pynecore.core.broker.exceptions import ExchangeOrderRejectedError

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, _journaled = _restart_with_a_journaled_exit(
            store, refs=("bracket:pos-1",), resumed=True)
        broker.modify_exit_errors.append(ExchangeOrderRejectedError("venue rule"))
        # The restart dispatches the journaled exit again, then the re-assert's fresh one.
        broker.exit_errors.extend([None, ExchangeOrderRejectedError("venue rule")])
        caplog.clear()

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert len(broker.close_calls) == 1
        assert getattr(broker.close_calls[0].intent, 'synthetic_kind', None) == \
            'defensive_close'
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == [
            'defensive_close']
        assert not [r for r in caplog.records if "re-asserted after" in r.getMessage()]
        assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
        ctx.close()


def __test_a_re_arm_the_venue_refuses_twice_is_audited_as_a_defensive_close__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A re-arm the venue refuses twice is closed defensively and audited as such."""
    from pynecore.core.broker.exceptions import ExchangeOrderRejectedError

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, _journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-sl",), resumed=True)
        # The restart dispatches the journaled exit again; the re-arm is refused twice.
        broker.exit_errors.extend([None, ExchangeOrderRejectedError("venue rule"),
                                   ExchangeOrderRejectedError("venue rule")])
        caplog.clear()

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert len(broker.close_calls) == 1
        assert getattr(broker.close_calls[0].intent, 'synthetic_kind', None) == \
            'defensive_close'
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == [
            'defensive_close']
        assert any("closed defensively" in r.getMessage() for r in caplog.records)
        assert not [r for r in caplog.records
                    if "re-asserted after" in r.getMessage()
                    or "the next sync arms the exit" in r.getMessage()]
        assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
        ctx.close()


def __test_a_re_arm_whose_outcome_is_unknown_is_not_reported_as_re_asserted__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A re-arm of unknown outcome is audited as unconfirmed, never as re-asserted."""
    import logging

    from pynecore.core.broker.exceptions import OrderDispositionUnknownError

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker, _journaled = _restart_with_a_journaled_exit(
            store, refs=("xchg-sl",), resumed=True)
        broker.exit_errors.extend([
            None, OrderDispositionUnknownError("timed out", client_order_id="rearm-coid")])
        caplog.clear()

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert len(broker.exit_calls) == 2, "the re-arm went out"
        assert not [r for r in caplog.records if "re-asserted after" in r.getMessage()]
        assert any(r.levelno == logging.WARNING and "(rearm_unconfirmed)" in r.getMessage()
                   for r in caplog.records)
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == [
            'rearm_unconfirmed']
        ctx.close()


def __test_a_re_assert_whose_outcome_is_unknown_is_not_reported_as_re_asserted__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A re-assert amend of unknown outcome is audited as unconfirmed, never as re-asserted."""
    import logging

    from pynecore.core.broker.exceptions import OrderDispositionUnknownError

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True,
                                                mapping=["bracket:pos-1"])
        broker.modify_exit_errors.append(
            OrderDispositionUnknownError("timed out", client_order_id="amend-coid"))
        caplog.clear()

        engine.sync(BAR_TS, last_price=1.1000)

        assert not [r for r in caplog.records if "re-asserted after" in r.getMessage()]
        assert any(r.levelno == logging.WARNING and "(amend_unconfirmed)" in r.getMessage()
                   for r in caplog.records)
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == [
            'amend_unconfirmed']
        ctx.close()


def __test_a_re_assert_waits_for_an_earlier_amend_of_unknown_outcome__(
        tmp_path: Path) -> None:
    """A re-assert behind an amend without a verdict stays queued instead of ending the run."""
    from pynecore.core.broker.exceptions import (
        ExchangeConnectionError,
        OrderDispositionUnknownError,
    )

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True,
                                                mapping=["bracket:pos-1"])
        broker.modify_exit_errors.extend([
            ExchangeConnectionError("socket reset"),
            OrderDispositionUnknownError("timed out", client_order_id="amend-coid"),
        ])
        engine.sync(BAR_TS, last_price=1.1000)
        (order,) = engine._position.exit_orders.values()  # noqa: SLF001
        order.stop = 1.0950

        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert len(broker.modify_exit_calls) == 2, "the script's amend went out, no re-assert"
        assert engine._resume_reassert  # noqa: SLF001
        assert _events(ctx, 'resume_exit_reasserted') == []

        engine._pending_verification.clear()  # noqa: SLF001
        engine.sync(BAR_TS + 120_000, last_price=1.1000)

        assert len(broker.modify_exit_calls) == 3
        assert broker.modify_exit_calls[-1][1].intent.sl_price == 1.0950
        assert [e['mode'] for e in _events(ctx, 'resume_exit_reasserted')] == ['amend']
        ctx.close()


def __test_an_amend_the_plugin_skips_is_dispatched_afresh_on_the_next_sync__(
        tmp_path: Path) -> None:
    """Not adopted back from the venue: the operator's bracket is not the bot's exit."""
    from pynecore.core.broker.exceptions import OrderSkippedByPlugin

    key = f"L-X{INTENT_KEY_SEP}L"
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx, engine, broker = _adopted_exit_run(store, resumed=True,
                                                mapping=["bracket:pos-1"])
        broker.modify_exit_errors.append(
            OrderSkippedByPlugin("below min size", intent_key=key, reason="below_min_size"))

        engine.sync(BAR_TS, last_price=1.1000)
        assert broker.exit_calls == []
        engine.sync(BAR_TS + 60_000, last_price=1.1000)

        assert len(broker.exit_calls) == 1
        assert (broker.exit_calls[0].intent.tp_price,
                broker.exit_calls[0].intent.sl_price) == (1.1200, 1.0900)
        ctx.close()


# --- a resume applied again, a resumed entry block, a failed completion -------------


def _resume_after_a_bracket(store: BrokerStore) -> None:
    """The bot held a guarded bracket, an intervention latched, the operator resumed it."""
    ctx = _open_ctx(store)
    ctx.upsert_order("leg-1", symbol=SYMBOL, side="sell", qty=1.0, state="confirmed",
                     extras={})
    guard = ProtectionLevelGuard(lambda reason, context: None, store_ctx=ctx)
    guard.expect("p1", _BOT_LEVELS, row_coid="leg-1")
    guard.settle("p1", _BOT_LEVELS)
    ctx.close()
    _resume_previous_run(store)


_BOT_LEVELS = ProtectionLevels(stop=1.0900, limit=1.1200)
_OPERATOR_LEVELS = ProtectionLevels(stop=1.0800, limit=None)
_DOWNTIME_LEVELS = ProtectionLevels(stop=1.0700, limit=None)


def _guard_reports(ctx: RunContext) -> tuple[ProtectionLevelGuard, list[str]]:
    reports: list[str] = []
    return ProtectionLevelGuard(lambda reason, context: reports.append(reason),
                                store_ctx=ctx), reports


@pytest.fixture
def _wall_clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A wall clock the test moves, so two processes never share a millisecond."""
    import time

    clock = SimpleNamespace(now=1_000.0)
    monkeypatch.setattr(time, "time", lambda: clock.now)
    return clock


def __test_a_resume_applied_again_judges_what_changed_after_the_first_process_judged__(
        tmp_path: Path, _wall_clock: SimpleNamespace) -> None:
    """The first post-resume process adopted the operator's stop, then stopped early.

    Someone moved the stop while no process ran: the next process applies the
    resume again but keeps the baseline the first one adopted, so the move is
    an intervention, and the resume boundary stays the first application's.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        _resume_after_a_bracket(store)
        first = _open_ctx(store)
        first_engine = _engine(first)
        assert first_engine.resumed_from_quarantine
        guard, reports = _guard_reports(first)
        assert not guard.observe("p1", _OPERATOR_LEVELS, tick=0.0001, immediate=True)
        assert reports == []
        first.close()  # stopped before its first sync: the resume is not completed

        _wall_clock.now += 3_600.0
        again = _open_ctx(store)
        engine = _engine(again)
        assert engine.resumed_from_quarantine
        assert engine.operator_resume_ts_ms == first_engine.operator_resume_ts_ms
        payloads = [p for _k, _c, _x, p in again.iter_events_by_kind_for_run_id(
            'quarantine_resumed')]
        assert [p['again'] for p in payloads] == [False, True]
        guard, reports = _guard_reports(again)
        assert guard.observe("p1", _DOWNTIME_LEVELS, tick=0.0001, immediate=True)
        assert len(reports) == 1
        again.close()


def __test_a_resume_applied_again_still_accepts_what_no_process_judged__(
        tmp_path: Path) -> None:
    """The first post-resume process stopped before its guard saw the venue."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        _resume_after_a_bracket(store)
        first = _open_ctx(store)
        assert _engine(first).resumed_from_quarantine
        first.close()

        again = _open_ctx(store)
        assert _engine(again).resumed_from_quarantine
        guard, reports = _guard_reports(again)
        assert not guard.observe("p1", _OPERATOR_LEVELS, tick=0.0001, immediate=True)
        assert reports == []
        again.close()


def __test_a_resume_applied_again_keeps_the_order_acceptance_the_first_one_settled__(
        tmp_path: Path, _wall_clock: SimpleNamespace) -> None:
    """A resume applied again keeps the order acceptance and missing windows the first one set."""
    from pynecore.core.broker.disappearance import MISSING_ACCEPTED_BY_RESUME_EXTRA

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        seed = _open_ctx(store)
        for coid in ("seen", "unseen", "stamped"):
            seed.upsert_order(coid, symbol=SYMBOL, side="sell", qty=1.0,
                              state="confirmed", extras={})
        seed.close()
        _resume_previous_run(store)

        first = _open_ctx(store)
        _engine(first)
        # The first process saw "seen" on the venue (its acceptance is gone) and
        # stamped "stamped" missing after its window (judged as usual).
        seen = first.get_order("seen")
        assert seen is not None and seen.extras[MISSING_ACCEPTED_BY_RESUME_EXTRA]
        first.upsert_order("seen", extras={})
        stamped = first.get_order("stamped")
        assert stamped is not None
        first.upsert_order("stamped", extras={**stamped.extras,
                                              'missing_pending_since': 1_500.0})
        first.close()

        _wall_clock.now = 9_000.0
        again = _open_ctx(store)
        _engine(again)
        rows = {coid: (again.get_order(coid).extras or {})  # type: ignore[union-attr]
                for coid in ("seen", "unseen", "stamped")}
        assert MISSING_ACCEPTED_BY_RESUME_EXTRA not in rows["seen"]
        assert rows["unseen"]['missing_resumed_at'] == 9_000.0, \
            "a row no process judged gets a fresh window"
        assert rows["stamped"]['missing_resumed_at'] == 1_000.0, \
            "a stamp of the first process keeps its window"
        again.close()


@pytest.mark.parametrize(("observed", "intervention"), [(1.0900, False), (1.0800, True)],
                         ids=["the-accepted-level", "moved-while-no-process-ran"])
def __test_a_resume_applied_again_judges_a_fail_safe_level_the_first_process_accepted__(
        tmp_path: Path, _wall_clock: SimpleNamespace, observed: float, intervention: bool,
) -> None:
    """A resume applied again accepts the level the first process accepted, not a later move."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        _resume_previous_run(store)
        first = _open_ctx(store)
        _seed_parent(first, {'levels': [[None, None, None], [1.0970, None, None]],
                             'confirmed': [1.0970, None, None]})
        engine = _engine(first)
        _rehydrate(engine, [])
        _observe(engine, 1.0900)  # the operator's level, accepted
        engine.drive_native_failsafe(now_ms=float(BAR_TS))
        assert not engine.quarantined
        first.close()  # stopped before the resume completed

        _wall_clock.now += 3_600.0
        again = _open_ctx(store)
        engine = _engine(again)
        assert engine.resumed_from_quarantine
        _rehydrate(engine, [])
        _observe(engine, observed)
        engine.drive_native_failsafe(now_ms=float(BAR_TS + 1_000))
        assert engine.quarantined is intervention
        again.close()


def __test_a_fail_safe_stop_removed_after_one_confirmed_put_is_an_intervention__(
        tmp_path: Path) -> None:
    """A confirmation leaves only the confirmed level on record as the bot's own."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        _seed_parent(ctx, None)
        engine = _engine(ctx)
        puts: list[NativeBracketSnapshot] = []
        _rehydrate(engine, puts)
        engine.drive_native_failsafe(now_ms=float(BAR_TS))
        assert [p.stop_level for p in puts] == [pytest.approx(1.0970)]
        _observe(engine, 1.0970)
        engine.drive_native_failsafe(now_ms=float(BAR_TS + 1_000))
        row = ctx.get_order(PARENT)
        assert row is not None
        saved = row.extras[NATIVE_FAILSAFE_LEVELS_EXTRA]
        assert saved['levels'] == [] and saved['confirmed'][0] == pytest.approx(1.0970)
        ctx.close()

        restarted = _open_ctx(store)
        engine = _engine(restarted)
        puts = []
        _rehydrate(engine, puts)
        _observe(engine, None)  # removed while the bot was down
        engine.drive_native_failsafe(now_ms=float(BAR_TS + 60_000))
        assert engine.quarantine_kind is QuarantineKind.EXTERNAL_INTERVENTION
        assert puts == [], "the bot never puts back what someone else removed"
        restarted.close()


def __test_a_resumed_entry_block_is_a_plain_restart__(tmp_path: Path) -> None:
    """Lifting an entry block accepts no venue change: a stop moved meanwhile is judged."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        ctx.upsert_order("leg-1", symbol=SYMBOL, side="sell", qty=1.0, state="confirmed",
                         extras={})
        guard = ProtectionLevelGuard(lambda reason, context: None, store_ctx=ctx)
        guard.expect("p1", _BOT_LEVELS, row_coid="leg-1")
        guard.settle("p1", _BOT_LEVELS)
        engine = _engine(ctx)
        engine.record_quarantine("protective_exit_rejected", cause="protective_exit_rejected:L")
        assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
        quarantine_id = engine.quarantine_id
        assert quarantine_id is not None
        assert store.request_quarantine_resume(ctx.run_id, quarantine_id) is not None
        ctx.close()

        restarted = _open_ctx(store)
        engine = _engine(restarted)
        assert not engine.resumed_from_quarantine
        assert engine.operator_resume_ts_ms is None
        assert store.open_quarantines() == []
        row = restarted.get_quarantine(quarantine_id)
        assert row is not None and row.end_reason == 'operator_resume'
        guard, reports = _guard_reports(restarted)
        assert guard.observe("p1", _OPERATOR_LEVELS, tick=0.0001, immediate=True)
        assert len(reports) == 1
        restarted.close()


def __test_a_failed_resume_completion_never_fails_a_new_intervention_latch__(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture) -> None:
    """A failed resume completion never fails a new intervention latch, which survives a restart."""
    import logging
    import sqlite3

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        _resume_previous_run(store)
        ctx = _open_ctx(store)
        engine = _engine(ctx)
        assert engine.resumed_from_quarantine
        resumed_id = store.open_quarantines()[0].quarantine_id
        real_end = ctx.end_quarantine

        def _locked(*_args, **_kwargs) -> None:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(ctx, "end_quarantine", _locked)
        caplog.clear()

        assert engine.record_quarantine("operator moved the stop again",
                                        kind=QuarantineKind.EXTERNAL_INTERVENTION)

        assert engine.quarantine_kind is QuarantineKind.EXTERNAL_INTERVENTION
        assert any(r.levelno == logging.ERROR
                   and "kind=external_intervention" in r.getMessage()
                   for r in caplog.records), "the quarantine record is logged"
        monkeypatch.setattr(ctx, "end_quarantine", real_end)
        new_id = engine.quarantine_id
        ctx.close()

        restarted = _open_ctx(store)
        engine = _engine(restarted)
        assert engine.quarantined and engine.quarantine_id == new_id
        row = restarted.get_quarantine(resumed_id)
        assert row is not None and row.end_reason == 'operator_resume'
        restarted.close()


# --- a bracket the venue refuses to re-assert at a restart ------------------------


@dataclass
class _HedgedBroker(_Broker):
    """A hedged account: its per-leg brackets go through ``position_port``."""
    position_port: object | None = None


@dataclass
class _BracketPort:
    """A hedged account's port: one leg; bracket amends raise ``refusals`` first."""
    legs: list[PositionLeg]
    refusals: list[Exception] = field(default_factory=list)
    amended: list[tuple[str, float | None, float | None]] = field(default_factory=list)

    async def fetch_raw_positions(self, symbol: str) -> list[PositionLeg]:
        return list(self.legs)

    async def get_volume_quantizer(self, symbol: str):
        return lambda units: int(units * 100)

    async def amend_bracket(self, symbol, leg_id, *, side, tp_price, sl_price,
                            trail_offset, qty, coid) -> None:
        if self.refusals:
            raise self.refusals.pop(0)
        self.amended.append((leg_id, tp_price, sl_price))


@pytest.mark.parametrize("resumed", [False, True], ids=["plain-restart", "after-resume"])
def __test_a_bracket_refused_at_restart_never_kills_the_run_and_is_re_armed__(
        tmp_path: Path, caplog: pytest.LogCaptureFixture, resumed: bool,
) -> None:
    """A bracket the venue refuses to re-assert at restart is logged and re-armed by the diff."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name=PLUGIN) as store:
        ctx = _open_ctx(store)
        ctx.upsert_order("row-l", symbol=SYMBOL, side="buy", qty=1.0, state="confirmed",
                         pine_entry_id="L", filled_qty=1.0, extras={"kind": "position"})
        port = _BracketPort([PositionLeg(leg_id="10", symbol=SYMBOL, side="buy", qty=1.0,
                                         entry_price=50_000.0, open_time=0.0)])
        exit_intent = ExitIntent(pine_id="L-X", from_entry="L", symbol=SYMBOL, side="sell",
                                 qty=1.0, tp_price=60_000.0, sl_price=45_000.0)
        asyncio.run(OneWayEmulator(store_ctx=ctx).run_exit_bracket(
            DispatchEnvelope(intent=exit_intent, run_tag=ctx.run_tag, bar_ts_ms=1),
            port))
        if resumed:
            engine = _engine(ctx)
            engine.record_quarantine("operator moved the stop",
                                     kind=QuarantineKind.EXTERNAL_INTERVENTION)
            quarantine_id = engine.quarantine_id
            assert quarantine_id is not None
            store.request_quarantine_resume(ctx.run_id, quarantine_id)
        ctx.close()

        restarted = _open_ctx(store)
        port.amended.clear()
        port.refusals = [ExchangeOrderRejectedError("stop above the market")]
        engine = _engine(restarted, _HedgedBroker(position=_long(1.0), position_port=port))
        assert engine.resumed_from_quarantine is resumed
        engine.reconcile()
        caplog.clear()
        engine.sync(1_700_000_000_000)  # must not raise

        key = f"L-X{INTENT_KEY_SEP}L"
        refused = [r for r in caplog.records if "refused to re-assert bracket" in r.getMessage()]
        assert len(refused) == 1
        assert refused[0].levelno == (logging.WARNING if resumed else logging.ERROR)
        assert len(_events(restarted, 'bracket_replay_refused')) == 1
        # The diff re-armed the exit through the regular dispatch.
        assert port.amended == [("10", 60_000.0, 45_000.0)]
        assert key in engine.active_intents
        assert engine.order_mapping[key] == ["bracket:10"]
        assert engine._position.size == pytest.approx(1.0)
        restarted.close()
