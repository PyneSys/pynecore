"""
Tests for the startup-time :func:`validate_plugin_contract` probe.

Unlike the duck-typed mocks in the runner tests, every plugin here is a REAL
:class:`BrokerPlugin` subclass — the probe works by method-identity comparison
against the base class, so only genuine overrides count. The abstract surface
is stubbed minimally; nothing is ever connected or executed.

The base class's own defaults are pinned here too: the stdlib mapping of
``_map_exception`` and the defensive-close hooks a plugin may leave alone.
"""
import asyncio

import pytest

from pynecore.core.broker.models import (
    BracketAttachRejectContext,
    CancelDispositionOutcome,
    CapabilityLevel,
    DispatchEnvelope,
    EntryIntent,
    ExchangeCapabilities,
    ExitIntent,
    OrderType,
)
from pynecore.core.broker.disappearance import MISSING_PENDING_EXTRA, OWN_CANCEL_EXTRA
from pynecore.core.broker.exceptions import ExchangeConnectionError, VenueWritesQuarantinedError
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.validation import validate_plugin_contract, validate_plugin_ports
from pynecore.core.plugin.broker import BrokerPlugin


def _caps(**overrides) -> ExchangeCapabilities:
    """A conforming capability set (Capital.com-shaped), tweakable per test."""
    base = dict(
        stop_order=CapabilityLevel.NATIVE,
        trailing_stop=CapabilityLevel.NATIVE,
        tp_sl_bracket=CapabilityLevel.NATIVE,
        partial_qty_bracket_exit=CapabilityLevel.SOFTWARE,
        partial_qty_bracket_exit_pyramiding=CapabilityLevel.SOFTWARE,
        oca_cancel=CapabilityLevel.SOFTWARE,
        amend_order=CapabilityLevel.SOFTWARE,
        cancel_all=CapabilityLevel.SOFTWARE,
        reduce_only=CapabilityLevel.SOFTWARE,
        watch_orders=CapabilityLevel.SOFTWARE,
        fetch_position=CapabilityLevel.NATIVE,
        idempotency=CapabilityLevel.SOFTWARE,
    )
    base.update(overrides)
    return ExchangeCapabilities(**base)


class _ConformingPlugin(BrokerPlugin):
    """Minimal plugin that passes the contract probe with zero findings."""

    capabilities: ExchangeCapabilities = _caps()

    # --- ProviderPlugin abstracts (never called by the probe) ---

    @classmethod
    def to_tradingview_timeframe(cls, timeframe):
        return timeframe

    @classmethod
    def to_exchange_timeframe(cls, timeframe):
        return timeframe

    def get_list_of_symbols(self, *args, **kwargs):
        return []

    def update_symbol_info(self):
        raise AssertionError("not used by the contract probe")

    def download_ohlcv(self, time_from, time_to, on_progress=None,
                       limit=None, with_extra=False):
        raise AssertionError("not used by the contract probe")

    # --- LiveProviderPlugin abstracts ---

    async def connect(self):
        pass

    async def disconnect(self):
        pass

    @property
    def is_connected(self) -> bool:
        return False

    async def watch_ohlcv(self, symbol, timeframe):
        raise AssertionError("not used by the contract probe")

    async def backfill_closed_bars(self, symbol, timeframe, since_ms):
        raise AssertionError("not used by the contract probe")

    # --- BrokerPlugin abstracts + contract overrides ---

    async def execute_entry(self, envelope):
        return []

    async def execute_exit(self, envelope):
        return []

    async def execute_close(self, envelope):
        raise AssertionError("not used by the contract probe")

    async def execute_cancel(self, envelope):
        return True

    async def execute_cancel_with_outcome(self, envelope):
        return CancelDispositionOutcome.UNKNOWN

    async def get_open_orders(self, symbol=None):
        return []

    async def get_position(self, symbol):
        return None

    async def get_balance(self):
        return {}

    async def fetch_order_execution(self, order_id, client_order_id):
        return None

    async def watch_orders(self):
        return
        # noinspection PyUnreachableCode
        yield  # pragma: no cover — makes this an async generator

    def get_capabilities(self) -> ExchangeCapabilities:
        return self.capabilities


class _CompletePort:
    """Object carrying the full PositionPort surface."""

    async def fetch_raw_positions(self, symbol):
        return []

    async def get_volume_quantizer(self, symbol):
        return lambda v: int(v)

    async def close_leg(self, symbol, leg_id, volume, coid):
        pass

    async def close_leg_executed(self, symbol, leg_id, coids, since_ms):
        return 0

    async def reject_out_of_range(self, envelope, qty):
        pass

    async def place_leg(self, envelope, qty):
        return []

    async def amend_bracket(self, symbol, leg_id, *, side, tp_price,
                            sl_price, trail_offset, qty, coid):
        pass

    async def bracket_matches(self, symbol, leg_id, *, side, tp_price,
                              sl_price, trail_offset, qty):
        return True


# === Conforming baseline ===


def __test_conforming_plugin_is_clean__():
    """The baseline plugin produces zero errors and zero warnings."""
    errors, warnings = validate_plugin_contract(_ConformingPlugin())
    assert errors == []
    assert warnings == []


def __test_ensure_venue_writes_allowed_follows_the_engine_latch__():
    """The transport gate is open without a hook and closes while the hook reports a latch."""
    plugin = _ConformingPlugin()
    plugin.ensure_venue_writes_allowed()
    latched = [False]
    plugin.venue_writes_blocked = lambda: latched[0]
    plugin.ensure_venue_writes_allowed()
    latched[0] = True
    with pytest.raises(VenueWritesQuarantinedError, match="POST /v5/order/create blocked"):
        plugin.ensure_venue_writes_allowed("POST /v5/order/create")


def __test_fill_recovery_pending_follows_the_disappearance_stamps__(tmp_path):
    """A recovery is pending by default while a live row of an entry is stamped missing.

    Its disappearance confirmation has not concluded yet.
    """
    plugin = _ConformingPlugin()
    assert plugin.fill_recovery_pending({"L"}) is False
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="Conforming") as store:
        ctx = store.open_run(RunIdentity(strategy_id="s", symbol="EURUSD", timeframe="60",
                                         account_id="a"), script_source="// s")
        plugin.store_ctx = ctx
        ctx.upsert_order("c1", symbol="EURUSD", side="buy", qty=1.0, filled_qty=1.0,
                         state="confirmed", pine_entry_id="L", extras={})
        assert plugin.fill_recovery_pending({"L"}) is False
        ctx.upsert_order("c1", extras={MISSING_PENDING_EXTRA: 1_000.0})
        assert plugin.fill_recovery_pending({"L"}) is True
        assert plugin.fill_recovery_pending({"S"}) is False
        ctx.close_order("c1")
        assert plugin.fill_recovery_pending({"L"}) is False
        ctx.close()


@pytest.mark.parametrize("method,from_entry", [("modify_entry", None), ("modify_exit", "L")])
def __test_the_default_modify_notes_its_own_cancel_first__(tmp_path, method, from_entry):
    """The default cancel-and-replace names the order as its own cancel before asking the venue."""
    noted: list[bool] = []

    class _Watching(_ConformingPlugin):
        async def execute_cancel(self, envelope):
            row = self.store_ctx.get_order("c1")
            noted.append(OWN_CANCEL_EXTRA in row.extras)
            return True

    plugin = _Watching()
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="Conforming") as store:
        ctx = store.open_run(RunIdentity(strategy_id="s", symbol="EURUSD", timeframe="60",
                                         account_id="a"), script_source="// s")
        plugin.store_ctx = ctx
        ctx.upsert_order("c1", symbol="EURUSD", side="buy", qty=1.0, filled_qty=0.0,
                         state="confirmed", pine_entry_id="X", from_entry=from_entry, extras={})
        if from_entry is None:
            intent = EntryIntent(pine_id="X", symbol="EURUSD", side="buy", qty=1.0,
                                 order_type=OrderType.LIMIT, limit=1.1)
        else:
            intent = ExitIntent(pine_id="X", from_entry=from_entry, symbol="EURUSD",
                                side="sell", qty=1.0, tp_price=1.2)
        envelope = DispatchEnvelope(intent=intent, run_tag="test", bar_ts_ms=1_700_000_000_000)
        asyncio.run(getattr(plugin, method)(envelope, envelope))
        ctx.close()
    assert noted == [True]


# === Capability declaration ===


def __test_bool_capability_field_rejected__():
    """A bool capability value (classic new-author mistake) is an error."""
    class _BoolCaps(_ConformingPlugin):
        capabilities = _caps()

    plugin = _BoolCaps()
    # Dataclasses don't validate field types — smuggle the bool in the same
    # way an untyped call site would.
    object.__setattr__(plugin.capabilities, 'stop_order', True)
    errors, _ = validate_plugin_contract(plugin)
    assert any('stop_order' in e and 'CapabilityLevel' in e for e in errors)


def __test_idempotency_unsupported_rejected__():
    """idempotency=UNSUPPORTED must refuse live trading."""
    class _NoIdem(_ConformingPlugin):
        capabilities = _caps(idempotency=CapabilityLevel.UNSUPPORTED)

    errors, _ = validate_plugin_contract(_NoIdem())
    assert any('idempotency' in e for e in errors)


# === Client-id budget ===


def __test_short_budget_at_wire_floor_is_clean__():
    """A venue budget at the wire floor (20) is a supported declaration."""
    class _ShortBudget(_ConformingPlugin):
        client_order_id_max_len = 20

    errors, warnings = validate_plugin_contract(_ShortBudget())
    assert errors == []
    assert warnings == []


def __test_budget_below_wire_floor_rejected__():
    """A budget below the wire floor cannot stay deterministic — error."""
    class _TinyBudget(_ConformingPlugin):
        client_order_id_max_len = 19

    errors, _ = validate_plugin_contract(_TinyBudget())
    assert any('client_order_id_max_len' in e for e in errors)


def __test_non_int_budget_rejected__():
    """A non-int budget declaration (e.g. bool or str) is an error."""
    class _BoolBudget(_ConformingPlugin):
        client_order_id_max_len = True

    errors, _ = validate_plugin_contract(_BoolBudget())
    assert any('client_order_id_max_len' in e for e in errors)


# === Fill report grace ===


@pytest.mark.parametrize("grace", [None, 5, 2.5, 120.0])
def __test_fill_report_grace_valid_declarations_are_clean__(grace):
    """``None`` (engine default) or a positive number of seconds is accepted."""
    class _Grace(_ConformingPlugin):
        fill_report_grace_s = grace

    errors, _ = validate_plugin_contract(_Grace())
    assert errors == []


@pytest.mark.parametrize("grace", [0, -1.0, float('inf'), float('nan'), True, "5"])
def __test_fill_report_grace_invalid_declarations_rejected__(grace):
    """Zero, negative, non-finite, bool or non-numeric graces are errors."""
    class _Grace(_ConformingPlugin):
        fill_report_grace_s = grace

    errors, _ = validate_plugin_contract(_Grace())
    assert any('fill_report_grace_s' in e for e in errors)


def __test_watch_orders_declared_but_not_overridden__():
    """A supported watch_orders declaration needs the method overridden."""
    class _NoStream(_ConformingPlugin):
        watch_orders = BrokerPlugin.watch_orders

    errors, _ = validate_plugin_contract(_NoStream())
    assert any('watch_orders' in e for e in errors)


def __test_missing_watch_orders_only_warns_when_undeclared__():
    """UNSUPPORTED watch_orders without override is legal but warned about."""
    class _PollOnly(_ConformingPlugin):
        capabilities = _caps(watch_orders=CapabilityLevel.UNSUPPORTED)
        watch_orders = BrokerPlugin.watch_orders

    errors, warnings = validate_plugin_contract(_PollOnly())
    assert errors == []
    assert any('disappearance' in w for w in warnings)


def __test_amend_declared_without_modify_override__():
    """NATIVE/PARTIAL_NATIVE amend_order needs a modify_* override."""
    class _AmendClaim(_ConformingPlugin):
        capabilities = _caps(amend_order=CapabilityLevel.PARTIAL_NATIVE)

    errors, _ = validate_plugin_contract(_AmendClaim())
    assert any('amend_order' in e for e in errors)

    class _AmendWired(_AmendClaim):
        async def modify_exit(self, old, new):
            return []

    errors, _ = validate_plugin_contract(_AmendWired())
    assert errors == []


@pytest.mark.parametrize("level", [CapabilityLevel.NATIVE, CapabilityLevel.PARTIAL_NATIVE])
def __test_entry_stop_declared_without_its_removal__(level):
    """A stop sent with the entry needs clear_attached_stop overridden."""
    class _StopClaim(_ConformingPlugin):
        capabilities = _caps(market_entry_stop=level)

    class _Clearing(_StopClaim):
        async def clear_attached_stop(self, client_order_id):
            return True

    errors, _ = validate_plugin_contract(_StopClaim())
    assert len(errors) == 1 and 'clear_attached_stop' in errors[0]
    assert validate_plugin_contract(_Clearing()) == ([], [])


# === Override pairs ===


def __test_residual_override_requires_cancel_ref__():
    """Overriding the residual enumerator without cancel_broker_order_ref fails."""
    class _ResidualOnly(_ConformingPlugin):
        def get_residual_orders_after_bracket_attach_reject(self, context):
            return ["broker-ref-1"]

    errors, _ = validate_plugin_contract(_ResidualOnly())
    assert any('cancel_broker_order_ref' in e for e in errors)

    class _ResidualPair(_ResidualOnly):
        async def cancel_broker_order_ref(self, ref):
            pass

    errors, _ = validate_plugin_contract(_ResidualPair())
    assert errors == []


def __test_default_cancel_with_outcome_warns__():
    """Keeping the UNKNOWN-only cancel outcome default is a warning."""
    class _NoOutcome(_ConformingPlugin):
        execute_cancel_with_outcome = BrokerPlugin.execute_cancel_with_outcome

    errors, warnings = validate_plugin_contract(_NoOutcome())
    assert errors == []
    assert any('execute_cancel_with_outcome' in w for w in warnings)


# === PositionPort surface ===


def __test_position_port_surface_checked__():
    """A partial PositionPort object is rejected with the missing methods named."""
    class _HalfPort:
        async def fetch_raw_positions(self, symbol):
            return []

    plugin = _ConformingPlugin()
    plugin.position_port = _HalfPort()
    errors, _ = validate_plugin_contract(plugin)
    assert any('close_leg' in e and 'amend_bracket' in e for e in errors)

    plugin.position_port = _CompletePort()
    errors, _ = validate_plugin_contract(plugin)
    assert errors == []


def __test_port_set_after_the_startup_probe_is_checked_by_the_engine__():
    """A port wired after the startup probe is probed by the engine when it first sees it.

    A plugin wires its ports in ``connect()``, after the startup probe ran: the engine
    probes a port the first time it sees it, and only then.

    A port that fails the probe leaves the bot alive but inert: the probe
    answers ``False``, the engine latches the port-contract cause, and every
    later sync probes again until a sound port ends the cause.
    """
    class _HalfPort:
        async def fetch_raw_positions(self, symbol):
            return []

    class _Engine:
        _check_plugin_ports = OrderSyncEngine._check_plugin_ports

        def __init__(self, broker):
            self._broker = broker
            self._checked_ports = (None, None)
            self._ports_unsound = False
            self.recorded: list[tuple[str, str | None]] = []
            self.ended: list[str] = []

        def record_quarantine(self, reason, context=None, *, cause=None, **_kw):
            self.recorded.append((reason, cause))

        def end_quarantine_cause(self, cause, _why):
            self.ended.append(cause)

    plugin = _ConformingPlugin()
    assert validate_plugin_contract(plugin)[0] == []      # no port yet at startup
    engine = _Engine(plugin)
    assert engine._check_plugin_ports() is True

    plugin.position_port = _HalfPort()
    assert any('close_leg' in e for e in validate_plugin_ports(plugin))
    assert engine._check_plugin_ports() is False
    assert engine._ports_unsound is True
    [(reason, cause)] = engine.recorded
    assert 'close_leg' in reason and cause == 'plugin_port_contract'
    assert engine._check_plugin_ports() is False          # probed again, latched once
    assert len(engine.recorded) == 1

    plugin.position_port = _CompletePort()
    assert engine._check_plugin_ports() is True
    assert engine._ports_unsound is False
    assert engine.ended == ['plugin_port_contract']

    sound = _Engine(plugin)
    sound._check_plugin_ports()
    calls = []
    plugin.get_capabilities = lambda: calls.append(1) or _caps()
    sound._check_plugin_ports()                           # same port: not probed again
    assert calls == []


# === Live feed declarations ===


def __test_inherited_backfill_closed_bars_rejected__():
    """The inherited history query answers "no bar" for every missed close."""
    class _NoHistory(_ConformingPlugin):
        backfill_closed_bars = BrokerPlugin.backfill_closed_bars

    errors, _ = validate_plugin_contract(_NoHistory())
    assert len(errors) == 1 and 'backfill_closed_bars' in errors[0]


@pytest.mark.parametrize('lag', [0, -1.0, float('nan'), float('inf'), None, True, '10'])
def __test_history_publish_lag_invalid_declarations_rejected__(lag):
    """An invalid ``history_publish_lag`` declaration is a contract error."""
    plugin = _ConformingPlugin()
    plugin.history_publish_lag = lag
    errors, _ = validate_plugin_contract(plugin)
    assert len(errors) == 1 and 'history_publish_lag' in errors[0]


@pytest.mark.parametrize('idle', [None, 1, 'yes'])
def __test_history_has_idle_bars_must_be_a_bool__(idle):
    """A non-bool ``history_has_idle_bars`` declaration is a contract error."""
    plugin = _ConformingPlugin()
    plugin.history_has_idle_bars = idle
    errors, _ = validate_plugin_contract(plugin)
    assert len(errors) == 1 and 'history_has_idle_bars' in errors[0]


@pytest.mark.parametrize('attribute', ['history_revises_before_lag',
                                       'stream_closes_match_history'])
@pytest.mark.parametrize('value', [None, 1, 'yes'])
def __test_history_source_declarations_must_be_bools__(attribute, value):
    """Non-bool history-source declarations are contract errors."""
    plugin = _ConformingPlugin()
    setattr(plugin, attribute, value)
    errors, _ = validate_plugin_contract(plugin)
    assert len(errors) == 1 and attribute in errors[0]


@pytest.mark.parametrize('bars', [0, -3, 2.5, True])
def __test_feed_timeout_bars_invalid_declarations_rejected__(bars):
    """An invalid ``feed_timeout_bars`` declaration is a contract error."""
    plugin = _ConformingPlugin()
    plugin.feed_timeout_bars = bars
    errors, _ = validate_plugin_contract(plugin)
    assert len(errors) == 1 and 'feed_timeout_bars' in errors[0]


def __test_feed_watchdog_may_be_disabled__():
    """A ``feed_timeout_bars`` of None disables the feed watchdog without a contract error."""
    plugin = _ConformingPlugin()
    plugin.feed_timeout_bars = None
    assert validate_plugin_contract(plugin)[0] == []


# === SpotInventoryPort surface ===


def __test_spot_inventory_port_surface_checked__():
    """A partial SpotInventoryPort is rejected; missing attrs are named too."""
    from decimal import Decimal

    class _HalfSpotPort:
        product_id = "BTC-USD"
        base_asset = "BTC"

        async def fetch_executions(self, cursor):
            return None

    plugin = _ConformingPlugin()
    plugin.spot_inventory_port = _HalfSpotPort()
    errors, _ = validate_plugin_contract(plugin)
    assert any(
        'fetch_base_balance' in e and 'quote_asset' in e
        and 'base_tolerance' in e for e in errors
    )

    class _FullSpotPort(_HalfSpotPort):
        quote_asset = "USD"
        cursor_scope = "product"
        base_tolerance = Decimal("0.00000001")
        settlement_grace_s = 30.0
        position_dust_threshold = Decimal("0.00000001")

        async def fetch_base_balance(self):
            return Decimal(0)

        async def min_sellable_base(self):
            return Decimal(0)

    plugin.spot_inventory_port = _FullSpotPort()
    errors, _ = validate_plugin_contract(plugin)
    assert errors == []

    # The narrowed inventory-conflict policy set is enforced when the
    # spot port opts in.
    plugin.on_inventory_conflict = "re_place"
    errors, _ = validate_plugin_contract(plugin)
    assert any('on_inventory_conflict' in e for e in errors)


def __test_spot_port_excludes_short_selling_capability__():
    """A spot inventory port declaring supported short selling is contradictory.

    The spot ledger models long-only exposure.
    """
    from decimal import Decimal

    class _SpotPort:
        product_id = "BTC-USD"
        base_asset = "BTC"
        quote_asset = "USD"
        cursor_scope = "product"
        base_tolerance = Decimal("0.00000001")
        settlement_grace_s = 30.0
        position_dust_threshold = Decimal("0.00000001")

        async def fetch_executions(self, cursor):
            return None

        async def fetch_base_balance(self):
            return Decimal(0)

    class _ShortingSpotPlugin(_ConformingPlugin):
        capabilities = _caps(short_selling=CapabilityLevel.NATIVE)

    plugin = _ShortingSpotPlugin()
    plugin.spot_inventory_port = _SpotPort()
    errors, _ = validate_plugin_contract(plugin)
    assert any('short_selling' in e for e in errors)

    # Without the spot port the same declaration is fine (margin venue).
    plugin.spot_inventory_port = None
    errors, _ = validate_plugin_contract(plugin)
    assert errors == []


# === Lifecycle ===


def __test_account_id_required_on_broker_path__():
    """require_account_id=True rejects the "default" sentinel, and only that."""
    plugin = _ConformingPlugin()

    errors, _ = validate_plugin_contract(plugin, require_account_id=True)
    assert any('account_id' in e for e in errors)

    errors, _ = validate_plugin_contract(plugin, require_account_id=False)
    assert errors == []

    plugin._account_id = "testbroker-demo-123"
    errors, _ = validate_plugin_contract(plugin, require_account_id=True)
    assert errors == []


# === BrokerPlugin._map_exception default behaviour ===
#
# The base implementation does not touch ``self``, so the tests exercise it
# as an unbound method — avoiding the full abstract-method + LiveProvider
# implementation surface a real subclass would require.

def _map(raw: Exception):
    return BrokerPlugin._map_exception(None, raw)  # type: ignore[arg-type]


def __test_map_exception_maps_connection_error__():
    """``_map_exception`` maps a stdlib ``ConnectionError`` to ``ExchangeConnectionError``."""
    mapped = _map(ConnectionError("peer closed"))
    assert isinstance(mapped, ExchangeConnectionError)
    assert "peer closed" in str(mapped)


def __test_map_exception_returns_none_for_unknown__():
    """``_map_exception`` returns None for an unrecognised exception type."""
    assert _map(ValueError("no idea")) is None


def __test_map_exception_connection_error_without_message__():
    """A message-less ``ConnectionError`` maps to a "Connection lost" ExchangeConnectionError."""
    mapped = _map(ConnectionError())
    assert isinstance(mapped, ExchangeConnectionError)
    assert str(mapped) == "Connection lost"


# === Base-class defaults of the defensive-close contract ===

def __test_broker_plugin_default_residuals_is_empty_list__():
    """Default get_residual_orders_after_bracket_attach_reject returns [].

    Plugins that never raise BracketAttachAfterFillRejectedError
    (or do but have no residuals to cancel — Capital.com's
    full-row position-attached bracket) inherit a no-op default."""
    ctx = BracketAttachRejectContext(
        intent_key='k', position_coid='c',
        position_side='buy', qty=1.0, symbol='S',
    )
    result = BrokerPlugin.get_residual_orders_after_bracket_attach_reject(
        None, ctx,  # type: ignore[arg-type]
    )
    assert result == []


def __test_broker_plugin_default_cancel_broker_order_ref_raises__():
    """Default ``cancel_broker_order_ref`` raises NotImplementedError.

    The default ``cancel_broker_order_ref`` raises NotImplementedError
    — plugins that return non-empty residual lists MUST override."""
    try:
        asyncio.run(BrokerPlugin.cancel_broker_order_ref(  # type: ignore[arg-type]
            None, 'broker-ref-1',
        ))
    except NotImplementedError as exc:
        assert "cancel_broker_order_ref" in str(exc)
    else:
        raise AssertionError("expected NotImplementedError")
