"""
Integration tests for :class:`ScriptRunner` in broker (live trading) mode.

These tests construct a ScriptRunner with a :class:`MockBrokerPlugin` and
drive a minimal ``@pyne`` strategy through it, verifying the contract between
the Pine order book, the :class:`OrderSyncEngine` and the position tracker:

- Startup capability validation rejects incompatible scripts.
- ``script.position`` is swapped to a :class:`BrokerPosition`.
- ``strategy.entry`` / ``strategy.close`` route to ``execute_*`` calls.
- :class:`OrderEvent` fills update :class:`BrokerPosition`.

No live thread, no real exchange — the engine runs with
``event_loop=None`` (one-shot ``asyncio.run`` per broker call).
"""
from __future__ import annotations

import asyncio
import sys
import textwrap
import threading
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import pytest

from pynecore.core.broker.models import (
    CancelIntent,
    CapabilityLevel,
    CloseIntent,
    EntryIntent,
    ExchangeCapabilities,
    ExchangeOrder,
    ExchangePosition,
    ExitIntent,
    OrderEvent,
    OrderStatus,
    OrderType,
    LegType,
    QuarantineKind,
)
from pynecore.core.broker.exceptions import (
    AuthenticationError,
    BrokerManualInterventionError,
    ExchangeConnectionError,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.plugin.broker import BrokerPlugin
from pynecore.core import script_runner as script_runner_mod
from pynecore.core.script_runner import LIVE_TRANSITION, ScriptRunner
from pynecore.core.syminfo import SymInfo
from pynecore.errorcodes import ProviderUnavailableError
from pynecore.types.ohlcv import OHLCV


# === Synthetic bars + syminfo ===


def _make_syminfo() -> SymInfo:
    """Minimal SymInfo for a crypto-like instrument."""
    return SymInfo(
        prefix="TEST",
        ticker="BTCUSDT",
        description="Test",
        currency="USDT",
        basecurrency="BTC",
        period="1D",
        type="crypto",
        mintick=0.01,
        pricescale=100.0,
        pointvalue=1.0,
        mincontract=0.00001,
        timezone="UTC",
        volumetype="base",
        opening_hours=[],
        session_starts=[],
        session_ends=[],
    )


def _make_bars(count: int, start_price: float = 50_000.0) -> list[OHLCV]:
    """A monotonically increasing, closed-bar sequence."""
    bars: list[OHLCV] = []
    for i in range(count):
        price = start_price + i * 100.0
        bars.append(OHLCV(
            timestamp=1_700_000_000 + i * 86_400,
            open=price, high=price + 50.0, low=price - 50.0,
            close=price, volume=1.0,
        ))
    return bars


# === Mock BrokerPlugin ===


@dataclass
class MockBrokerPlugin:
    """Duck-typed stand-in for :class:`BrokerPlugin` — matches only the
    methods :class:`ScriptRunner` and :class:`OrderSyncEngine` call."""
    client_order_id_max_len = 30  # BrokerPlugin contract attribute
    capabilities: ExchangeCapabilities = field(default_factory=ExchangeCapabilities)
    entry_calls: list[EntryIntent] = field(default_factory=list)
    exit_calls: list[ExitIntent] = field(default_factory=list)
    close_calls: list[CloseIntent] = field(default_factory=list)
    cancel_calls: list[CancelIntent] = field(default_factory=list)
    auth_error: AuthenticationError | None = None
    account_id: str = "default"
    startup_position: ExchangePosition | None = None
    startup_open_orders: list[ExchangeOrder] = field(default_factory=list)
    _next_id: int = 0

    def get_capabilities(self) -> ExchangeCapabilities:
        return self.capabilities

    def _mk_order(self, envelope) -> ExchangeOrder:
        self._next_id += 1
        intent = getattr(envelope, 'intent', envelope)
        return ExchangeOrder(
            id=f"xchg-{self._next_id}",
            symbol=getattr(intent, 'symbol', 'BTCUSDT'),
            side=getattr(intent, 'side', 'buy'),
            order_type=OrderType.MARKET,
            qty=getattr(intent, 'qty', 0.0),
            filled_qty=0.0,
            remaining_qty=getattr(intent, 'qty', 0.0),
            price=None, stop_price=None, average_fill_price=None,
            status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="",
            client_order_id=envelope.client_order_id('e')
            if hasattr(envelope, 'client_order_id') else None,
        )

    async def execute_entry(self, envelope):
        self.entry_calls.append(envelope.intent)
        return [self._mk_order(envelope)]

    async def execute_exit(self, envelope):
        self.exit_calls.append(envelope.intent)
        return [self._mk_order(envelope)]

    async def execute_close(self, envelope):
        self.close_calls.append(envelope.intent)
        return self._mk_order(envelope)

    async def execute_cancel(self, envelope):
        self.cancel_calls.append(envelope.intent)
        return True

    async def modify_entry(self, _old, new):
        return [self._mk_order(new)]

    async def modify_exit(self, _old, new):
        return [self._mk_order(new)]

    async def get_open_orders(self, _symbol=None):
        return list(self.startup_open_orders)

    async def get_position(self, _symbol):
        return self.startup_position

    async def get_balance(self):
        if self.auth_error is not None:
            raise self.auth_error
        return {"USDT": 1000.0}


# === Script templates ===


_MARKET_ENTRY_SCRIPT = '''\
"""
@pyne
"""
from pynecore.lib import script, strategy, bar_index

@script.strategy("MarketEntry")
def main():
    if bar_index == 0:
        strategy.entry("L", strategy.long, qty=1.0)
'''


_LIMIT_EXIT_BRACKET_SCRIPT = '''\
"""
@pyne
"""
from pynecore.lib import script, strategy, bar_index

@script.strategy("LimitBracket")
def main():
    if bar_index == 0:
        strategy.entry("L", strategy.long, qty=1.0)
        strategy.exit("TP", from_entry="L", limit=51_000.0, stop=49_000.0)
'''


_ENTRY_AND_CLOSE_SCRIPT = '''\
"""
@pyne
"""
from pynecore.lib import script, strategy, bar_index

@script.strategy("EntryClose")
def main():
    if bar_index == 0:
        strategy.entry("L", strategy.long, qty=1.0)
    if bar_index == 1:
        strategy.close("L")
'''


__test_helper_script_counter = [0]


def __test_helper_write_script(tmp_path: Path, code: str) -> Path:
    """Write the script to a uniquely-named file.

    Each test gets a fresh filename so Python's module cache doesn't
    serve a sibling test's script when the same tmp_path is recycled.
    """
    __test_helper_script_counter[0] += 1
    p = tmp_path / f"strategy_test_{__test_helper_script_counter[0]}.py"
    p.write_text(code)
    return p


# === Tests ===


def __test_broker_mode_swaps_position_to_broker_position__(tmp_path):
    """Broker mode swaps ``script.position`` to ``BrokerPosition`` and wires the sync engine."""
    plugin = MockBrokerPlugin(capabilities=ExchangeCapabilities())
    script_path = __test_helper_write_script(tmp_path, _MARKET_ENTRY_SCRIPT)

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(1),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )

    assert isinstance(runner.script.position, BrokerPosition)
    assert runner._order_sync_engine is not None


@pytest.mark.parametrize("resumed", [False, True], ids=["plain-start", "after-resume"])
def __test_the_plugin_gets_the_operator_resume_boundary_before_it_connects__(
        tmp_path, resumed: bool,
):
    """The plugin's own intervention judges accept what changed before a resume."""
    from pynecore.core.broker.models import QuarantineKind
    from pynecore.core.broker.run_identity import RunIdentity
    from pynecore.core.broker.storage import BrokerStore

    script_path = __test_helper_write_script(tmp_path, _MARKET_ENTRY_SCRIPT)
    identity = RunIdentity(strategy_id="t026", symbol="BTCUSDT", timeframe="1",
                           account_id="test-account", label=None)
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="mock") as store:
        if resumed:
            ctx = store.open_run(identity, script_source="// t026")
            ctx.record_quarantine("q1", kind=str(QuarantineKind.EXTERNAL_INTERVENTION),
                                  reason="SL moved", intent_key=None, context={},
                                  entered_ts_ms=1)
            store.request_quarantine_resume(ctx.run_id, "q1")
            ctx.close()
        ctx = store.open_run(identity, script_source="// t026")
        plugin = MockBrokerPlugin(capabilities=ExchangeCapabilities())
        runner = ScriptRunner(
            script_path=script_path,
            ohlcv_iter=_make_bars(1),
            syminfo=_make_syminfo(),
            broker_plugin=plugin,  # type: ignore[arg-type]
            broker_store_ctx=ctx,
        )
        engine = runner._order_sync_engine
        assert engine is not None
        assert plugin.operator_resume_ts_ms == engine.operator_resume_ts_ms
        assert (plugin.operator_resume_ts_ms is not None) is resumed
        ctx.close()


def __test_startup_reconcile_seeds_broker_position_from_exchange__(tmp_path):
    """Startup reconcile adopts a pre-existing exchange position into ``BrokerPosition``.

    A pre-existing exchange position is adopted into ``BrokerPosition``
    before the script runs, so a flat-only entry condition does NOT re-fire
    and double up. Without the startup reconcile call, the script sees
    ``position_size == 0`` after a process restart and dispatches a fresh
    entry alongside the live one.
    """
    plugin = MockBrokerPlugin(
        capabilities=ExchangeCapabilities(),
        startup_position=ExchangePosition(
            symbol="BTCUSDT", side="long", size=1.5, entry_price=50_000.0,
            unrealized_pnl=123.45, liquidation_price=None,
            leverage=1.0, margin_mode="cross",
        ),
    )
    script_path = __test_helper_write_script(tmp_path, _MARKET_ENTRY_SCRIPT)

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(1),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )
    runner.start_broker()

    pos = runner.script.position
    assert isinstance(pos, BrokerPosition)
    assert pos.size == 1.5
    assert pos.sign == 1.0
    assert pos.avg_price == 50_000.0
    assert pos.openprofit == 123.45
    assert runner.broker_position_snapshot is plugin.startup_position


@dataclass
class _FlakyStartupReadPlugin(MockBrokerPlugin):
    """A venue whose first position reads cannot yet produce a consistent snapshot."""

    position_read_faults: int = 0
    position_reads: int = 0

    async def get_position(self, _symbol):
        self.position_reads += 1
        if self.position_read_faults > 0:
            self.position_read_faults -= 1
            raise ExchangeConnectionError("execution index remained behind order truth")
        return self.startup_position


def __test_startup_reconcile_rides_out_a_transient_venue_read_fault__(tmp_path, monkeypatch):
    """A transient read fault at startup delays the first bar instead of ending the run.

    A resting entry of the previous process filled during the restart; the venue's
    execution index lagged the order truth for a moment, so the plugin's adoption
    read raised a retryable fault and the whole run died before its first bar
    (bybit cycle 383). The startup reconcile retries until the venue answers and
    then adopts the position as usual.
    """
    monkeypatch.setattr(script_runner_mod, "STARTUP_RECONCILE_RETRY_BASE_S", 0.0)
    plugin = _FlakyStartupReadPlugin(
        capabilities=ExchangeCapabilities(),
        startup_position=ExchangePosition(
            symbol="BTCUSDT", side="short", size=0.01, entry_price=2239.72,
            unrealized_pnl=0.0, liquidation_price=None,
            leverage=1.0, margin_mode="cross",
        ),
        position_read_faults=2,
    )
    script_path = __test_helper_write_script(tmp_path, _MARKET_ENTRY_SCRIPT)
    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(1),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )
    runner.start_broker()

    assert plugin.position_reads == 3
    pos = runner.script.position
    assert isinstance(pos, BrokerPosition)
    assert pos.size == -0.01


@dataclass
class _EquityReadingStartupPlugin(MockBrokerPlugin):
    """A venue whose startup position read happens while the run books its downtime."""

    runner: ScriptRunner | None = None
    equity_at_startup: list[float] = field(default_factory=list)

    async def get_position(self, _symbol):
        assert self.runner is not None
        self.equity_at_startup.append(float(self.runner.script.position.equity))
        return self.startup_position


def __test_the_startup_reconcile_reads_the_strategy_equity__(tmp_path):
    """The startup reconcile runs with the script bound, so its bookkeeping reads the equity.

    A close that ran on the venue while no process ran reaches the run during
    its startup reconcile, before the first bar. Booking it closes restored
    trades, and closing a trade reads ``strategy.equity``, which needs the
    script's initial capital. A fresh process had no script bound then: every
    start died before its first bar on the close it could not book
    (capitalcom cycles 584-587).
    """
    plugin = _EquityReadingStartupPlugin(capabilities=ExchangeCapabilities())
    script_path = __test_helper_write_script(tmp_path, _MARKET_ENTRY_SCRIPT)
    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(1),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )
    plugin.runner = runner
    runner.start_broker()

    assert plugin.equity_at_startup
    assert set(plugin.equity_at_startup) == {float(runner.script.initial_capital)}


def __test_startup_validation_rejects_incompatible_script__(tmp_path):
    """Script uses TP+SL bracket, plugin declares no tp_sl_bracket."""
    plugin = MockBrokerPlugin(capabilities=ExchangeCapabilities())
    script_path = __test_helper_write_script(tmp_path, _LIMIT_EXIT_BRACKET_SCRIPT)

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(2),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )
    with pytest.raises(ProviderUnavailableError) as excinfo:
        list(runner.run_iter())
    assert "TP+SL" in str(excinfo.value)


def __test_startup_validation_accepts_compatible_script__(tmp_path):
    """A bracket script runs without raising when the plugin declares all required capabilities."""
    # The bracket script needs tp_sl_bracket, stop_order AND reduce_only —
    # the last one because strategy.exit implies reduce-only semantics.
    plugin = MockBrokerPlugin(
        capabilities=ExchangeCapabilities(
            tp_sl_bracket=CapabilityLevel.NATIVE,
            stop_order=CapabilityLevel.NATIVE,
            reduce_only=CapabilityLevel.NATIVE,
        ),
    )
    script_path = __test_helper_write_script(tmp_path, _LIMIT_EXIT_BRACKET_SCRIPT)

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(2),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )
    # Must not raise.
    list(runner.run_iter())
    assert runner.broker_balance == {"USDT": 1000.0}


def __test_market_entry_dispatches_execute_entry__(tmp_path):
    """A market ``strategy.entry`` dispatches one ``execute_entry`` with matching side/qty/type."""
    plugin = MockBrokerPlugin(capabilities=ExchangeCapabilities())
    script_path = __test_helper_write_script(tmp_path, _MARKET_ENTRY_SCRIPT)

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(2),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )
    list(runner.run_iter())

    assert len(plugin.entry_calls) == 1
    call = plugin.entry_calls[0]
    assert call.pine_id == "L"
    assert call.side == "buy"
    assert call.qty == 1.0
    assert call.order_type is OrderType.MARKET


def __test_broker_connection_error_parks_dispatch_no_crash__(tmp_path):
    """A recoverable ``ExchangeConnectionError`` from dispatch parks the cycle, no crash.

    When the broker plugin exhausts its in-band recovery (e.g. a mid-session
    account-auth loss it cannot re-win) it surfaces ``ExchangeConnectionError``.
    The runner must swallow it, log a warning and continue to the next bar — the
    COID-idempotent diff re-dispatches once the connection recovers — rather
    than letting it tear the run loop down.
    """
    class _DisconnectingPlugin(MockBrokerPlugin):
        async def execute_entry(self, envelope):
            self.entry_calls.append(envelope.intent)
            raise ExchangeConnectionError("account authorization lost")

    plugin = _DisconnectingPlugin(capabilities=ExchangeCapabilities())
    script_path = __test_helper_write_script(tmp_path, _MARKET_ENTRY_SCRIPT)

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(3),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )

    # Must NOT raise — the connection error is parked, the whole run completes.
    list(runner.run_iter())

    # The entry reached the (failing) exchange call and was parked, not crashed.
    assert len(plugin.entry_calls) >= 1
    assert isinstance(runner.script.position, BrokerPosition)
    assert runner.script.position.size == 0.0


def __test_close_dispatches_execute_close__(tmp_path):
    """``strategy.close`` dispatches ``execute_close`` only after a real fill opens the position.

    ``strategy.close`` only emits an order when there is an open position;
    in broker mode that requires a real exchange fill first."""
    # ``strategy.close`` triggers the ``exit_orders`` requirement, which the
    # validator pairs with ``caps.reduce_only``.
    plugin = MockBrokerPlugin(
        capabilities=ExchangeCapabilities(reduce_only=CapabilityLevel.NATIVE),
    )
    # 3-bar script: enter on bar 0, hold, close on bar 2 once filled.
    script_path = __test_helper_write_script(tmp_path, textwrap.dedent('''\
        """
        @pyne
        """
        from pynecore.lib import script, strategy, bar_index

        @script.strategy("EntryClose")
        def main():
            if bar_index == 0:
                strategy.entry("L", strategy.long, qty=1.0)
            if bar_index == 2:
                strategy.close("L")
    '''))

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(5),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )

    it = iter(runner.run_iter())
    next(it)  # bar 0 — entry created (Pine), not yet dispatched
    next(it)  # bar 1 — sync dispatches entry; we now inject a fill

    assert len(plugin.entry_calls) == 1
    engine = runner._order_sync_engine
    assert engine is not None
    exch_id = engine._order_mapping["L"][0]
    engine.on_order_event(OrderEvent(
        order=ExchangeOrder(
            id=exch_id, symbol="BTCUSDT", side="buy",
            order_type=OrderType.MARKET, qty=1.0, filled_qty=1.0,
            remaining_qty=0.0, price=None, stop_price=None,
            average_fill_price=50_000.0, status=OrderStatus.FILLED,
            timestamp=0.0, fee=0.0, fee_currency="",
        ),
        event_type='filled', fill_price=50_000.0, fill_qty=1.0,
        timestamp=0.0, pine_id="L", leg_type=LegType.ENTRY,
    ))
    # Mirror the fill on the mock exchange so per-sync reconcile sees a
    # consistent ``/positions`` snapshot — production plugins surface the
    # same fill in both ``/history/activity`` and ``/positions`` within the
    # same poll cycle.
    plugin.startup_position = ExchangePosition(
        symbol="BTCUSDT", side="long", size=1.0, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )

    next(it)  # bar 2 — sync drains fill, script calls close (now allowed)
    next(it)  # bar 3 — sync dispatches the close order

    assert len(plugin.close_calls) == 1
    assert plugin.close_calls[0].pine_id == "L"
    assert plugin.close_calls[0].side == "sell"


def __test_order_event_fill_updates_broker_position__(tmp_path):
    """A filled ``OrderEvent`` updates ``BrokerPosition`` size and records the open trade."""
    plugin = MockBrokerPlugin(capabilities=ExchangeCapabilities())
    script_path = __test_helper_write_script(tmp_path, _MARKET_ENTRY_SCRIPT)

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(5),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )

    # Bar-by-bar drive. Sync runs BEFORE the script on each bar, so the
    # entry created on bar 0 is dispatched only on bar 1's sync.
    it = iter(runner.run_iter())
    next(it)  # bar 0 — script creates the entry order
    next(it)  # bar 1 — sync dispatches execute_entry

    assert len(plugin.entry_calls) == 1

    # Simulate the exchange filling the order.
    engine = runner._order_sync_engine
    assert engine is not None
    exch_id = engine._order_mapping["L"][0]
    fill = OrderEvent(
        order=ExchangeOrder(
            id=exch_id, symbol="BTCUSDT", side="buy",
            order_type=OrderType.MARKET, qty=1.0, filled_qty=1.0,
            remaining_qty=0.0, price=None, stop_price=None,
            average_fill_price=50_000.0, status=OrderStatus.FILLED,
            timestamp=0.0, fee=0.0, fee_currency="",
        ),
        event_type='filled', fill_price=50_000.0, fill_qty=1.0,
        timestamp=0.0, pine_id="L", leg_type=LegType.ENTRY,
    )
    engine.on_order_event(fill)
    # Mirror the fill on the mock exchange so per-sync reconcile sees a
    # consistent ``/positions`` snapshot.
    plugin.startup_position = ExchangePosition(
        symbol="BTCUSDT", side="long", size=1.0, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )

    next(it)  # bar 2 — sync drains the fill, updates BrokerPosition

    pos = runner.script.position
    assert isinstance(pos, BrokerPosition)
    assert pos.size == 1.0
    assert len(pos.open_trades) == 1
    assert pos.open_trades[0].entry_price == 50_000.0


def __test_unchanged_intent_not_redispatched__(tmp_path):
    """A pending limit entry re-emitted every bar dispatches execute_entry only once.

    A pending limit entry that Pine re-emits bar-after-bar must not
    trigger repeated execute_entry calls."""
    plugin = MockBrokerPlugin(capabilities=ExchangeCapabilities())
    script_path = __test_helper_write_script(tmp_path, textwrap.dedent('''\
        """
        @pyne
        """
        from pynecore.lib import script, strategy, bar_index

        @script.strategy("PendingLimit")
        def main():
            strategy.entry("L", strategy.long, qty=1.0, limit=48_000.0)
    '''))

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(5),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )
    list(runner.run_iter())

    # Pine re-creates the same order every bar; the engine must see it as
    # unchanged from bar 2 onwards.
    assert len(plugin.entry_calls) == 1


def __test_live_intra_bar_sync_dispatches_on_next_tick__(tmp_path):
    """With ``calc_on_every_tick=True`` in broker+live mode, an intra-bar order fires next tick.

    With ``calc_on_every_tick=True`` in broker+live mode, an order queued
    on intra-bar tick N must dispatch via the sync engine on tick N+1, not
    only at bar close.

    Without the intra-bar sync, broker ``execute_entry`` would only be called
    at bar-close, leaving the exchange blind to the order mid-bar. This also
    implies async fills from ``watch_orders`` become visible to the script on
    the very next tick instead of one bar late.
    """
    plugin = MockBrokerPlugin(capabilities=ExchangeCapabilities())
    script_path = __test_helper_write_script(tmp_path, textwrap.dedent('''\
        """
        @pyne
        """
        from pynecore.lib import script, strategy

        @script.strategy("IntraBarEntry")
        def main():
            strategy.entry("L", strategy.long, qty=1.0, limit=49_000.0)
    '''))

    # One historical bar (strategy suppressed, warmup only), then three live
    # updates for the same bar timestamp: open tick, intra-bar tick, close.
    historical = _make_bars(1)
    live_ts = historical[-1].timestamp + 86_400
    live = [
        OHLCV(timestamp=live_ts, open=50_000.0, high=50_050.0, low=49_950.0,
              close=50_000.0, volume=1.0, is_closed=False),   # tick 1 (open)
        OHLCV(timestamp=live_ts, open=50_000.0, high=50_050.0, low=49_800.0,
              close=49_900.0, volume=1.0, is_closed=False),   # tick 2 (intra)
        OHLCV(timestamp=live_ts, open=50_000.0, high=50_100.0, low=49_800.0,
              close=50_050.0, volume=1.0, is_closed=True),    # tick 3 (close)
    ]

    observations: list[tuple[str, int]] = []

    def observing_iter():
        # Historical phase.
        for h in historical:
            yield h
        yield LIVE_TRANSITION
        # Live tick 1: runner will process it on the next advance.
        yield live[0]
        # Resumes AFTER tick 1 was processed.
        observations.append(('after_tick_1', len(plugin.entry_calls)))
        yield live[1]
        observations.append(('after_tick_2', len(plugin.entry_calls)))
        yield live[2]
        observations.append(('after_tick_3', len(plugin.entry_calls)))

    for key in [script_path.stem]:
        sys.modules.pop(key, None)

    # Live mode runs the historical suppression and live transition paths as in production.
    # The clock reads the live bar's close: the bars sit far in the past, and on the
    # system clock the closing tick would be a catch-up bar, which does not sync.
    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=observing_iter(),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
        live=True,
        live_clock=lambda: live_ts + 86_400_000,
    )
    runner.script.calc_on_every_tick = True

    # Drain the generator.
    list(runner.run_iter())

    obs = dict(observations)
    # Tick 1 opens the bar; script queues the limit entry. Sync ran before
    # the script, so no dispatch yet.
    assert obs['after_tick_1'] == 0, \
        f"entry should not be dispatched on bar-open tick, got {obs['after_tick_1']}"
    # Tick 2 is the decisive assertion: sync must run before the script on
    # each intra-bar tick, so the entry queued on tick 1 now dispatches.
    assert obs['after_tick_2'] == 1, \
        f"entry must dispatch on next intra-bar tick, got {obs['after_tick_2']}"
    # Bar close keeps the dispatch idempotent.
    assert obs['after_tick_3'] == 1, \
        f"entry should not re-dispatch at bar close, got {obs['after_tick_3']}"


def __test_live_broker_marks_open_trade_before_each_tick__(tmp_path):
    """The script sees current open-trade percent on live open, middle and close ticks."""
    plugin = MockBrokerPlugin(capabilities=ExchangeCapabilities())
    script_path = __test_helper_write_script(tmp_path, textwrap.dedent('''\
        """
        @pyne
        """
        from pynecore.lib import barstate, plot, script, strategy
        from pynecore.types import IBPersistent

        @script.strategy("LiveOpenTradeProfit")
        def main():
            tick_count: IBPersistent[int] = 0
            open_percent: IBPersistent[float] = 0.0
            middle_percent: IBPersistent[float] = 0.0
            close_percent: IBPersistent[float] = 0.0
            saw_loss: IBPersistent[int] = 0
            if barstate.isnew:
                tick_count = 0
                saw_loss = 0
            tick_count += 1
            current_percent = strategy.opentrades.profit_percent(0)
            if tick_count == 1:
                open_percent = current_percent
            elif tick_count == 2:
                middle_percent = current_percent
            else:
                close_percent = current_percent
            if current_percent < -1.0:
                saw_loss = 1
            plot(open_percent, "open_percent")
            plot(middle_percent, "middle_percent")
            plot(close_percent, "close_percent")
            plot(saw_loss, "saw_loss")
    '''))

    historical = _make_bars(1, start_price=100.0)
    live_ts = historical[-1].timestamp + 86_400
    live = [
        OHLCV(timestamp=live_ts, open=100.0, high=110.0, low=100.0,
              close=110.0, volume=1.0, is_closed=False),
        OHLCV(timestamp=live_ts, open=100.0, high=110.0, low=90.0,
              close=90.0, volume=1.0, is_closed=False),
        OHLCV(timestamp=live_ts, open=100.0, high=110.0, low=90.0,
              close=105.0, volume=1.0, is_closed=True),
    ]

    runner: ScriptRunner

    def observing_iter():
        yield from historical
        yield LIVE_TRANSITION

        position = runner.script.position
        assert isinstance(position, BrokerPosition)
        position.record_fill(OrderEvent(
            order=ExchangeOrder(
                id="manual-entry", symbol="BTCUSDT", side="buy",
                order_type=OrderType.MARKET, qty=2.0, filled_qty=2.0,
                remaining_qty=0.0, price=None, stop_price=None,
                average_fill_price=100.0, status=OrderStatus.FILLED,
                timestamp=0.0, fee=2.0, fee_currency="USDT",
            ),
            event_type="filled", fill_price=100.0, fill_qty=2.0,
            timestamp=0.0, pine_id="L", leg_type=LegType.ENTRY,
            fee=2.0, fee_currency="USDT",
        ))
        plugin.startup_position = ExchangePosition(
            symbol="BTCUSDT", side="long", size=2.0, entry_price=100.0,
            unrealized_pnl=0.0, liquidation_price=None,
            leverage=1.0, margin_mode="isolated",
        )
        yield from live

    sys.modules.pop(script_path.stem, None)

    # The clock reads the live bar's close: the bars sit far in the past, and on the
    # system clock the closing tick would be a catch-up bar
    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=observing_iter(),
        syminfo=_make_syminfo(),
        broker_plugin=cast(BrokerPlugin, plugin),
        live=True,
        live_clock=lambda: live_ts + 86_400_000,
    )
    runner.script.calc_on_every_tick = True

    results = []
    for _candle, plot_data, _trades in runner.run_iter():
        results.append(dict(plot_data))
    final_plot = results[-1]
    entry_cost = 2.0 * 100.0 + 2.0
    assert final_plot["open_percent"] == pytest.approx(18.0 / entry_cost * 100.0)
    assert final_plot["middle_percent"] == pytest.approx(-22.0 / entry_cost * 100.0)
    assert final_plot["close_percent"] == pytest.approx(8.0 / entry_cost * 100.0)
    assert final_plot["saw_loss"] == 1


# === Startup authentication check (WS3) ===


def __test_live_intraday_loss_counts_from_the_day_open__(tmp_path):
    """A loss made inside the day's first live bar closes the position at that bar's close."""
    plugin = MockBrokerPlugin(
        capabilities=ExchangeCapabilities(reduce_only=CapabilityLevel.NATIVE),
    )
    script_path = __test_helper_write_script(tmp_path, textwrap.dedent('''\
        """
        @pyne
        """
        from pynecore.lib import script, strategy, bar_index

        @script.strategy("IntradayLoss")
        def main():
            strategy.risk.max_intraday_loss(1000, strategy.cash)
            if bar_index == 1:
                strategy.entry("L", strategy.long, qty=1.0)
    '''))
    historical = _make_bars(1)
    day = 86_400_000
    first_ts = historical[-1].timestamp + day

    def bar(index: int, open_: float, close: float) -> OHLCV:
        return OHLCV(timestamp=first_ts + index * day, open=open_, high=max(open_, close),
                     low=min(open_, close), close=close, volume=1.0, is_closed=True)

    closes: list[int] = []

    def feed():
        yield from historical
        yield LIVE_TRANSITION
        yield bar(0, 50_000.0, 50_000.0)
        engine = runner._order_sync_engine
        assert engine is not None
        fill = _entry_fill(engine._order_mapping["L"][0])
        fill.timestamp = (first_ts + day) / 1000.0
        engine.on_order_event(fill)
        plugin.startup_position = ExchangePosition(
            symbol="BTCUSDT", side="long", size=1.0, entry_price=50_000.0,
            unrealized_pnl=0.0, liquidation_price=None,
            leverage=1.0, margin_mode="isolated",
        )
        yield bar(1, 50_000.0, 50_500.0)
        closes.append(len(plugin.close_calls))
        yield bar(2, 50_500.0, 49_400.0)
        closes.append(len(plugin.close_calls))

    sys.modules.pop(script_path.stem, None)
    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=feed(),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
        live=True,
        live_clock=lambda: first_ts,
    )
    list(runner.run_iter())

    assert closes == [0, 1]
    assert runner.script.position.risk_halt_trading is True


def __test_startup_rejects_script_on_authentication_failure__(tmp_path):
    """Bad credentials on ``get_balance()`` abort startup with a coded error, no order sent.

    The plugin's AuthenticationError is the cause of the R0049 the runner raises, before any
    order is sent.
    """
    plugin = MockBrokerPlugin(
        capabilities=ExchangeCapabilities(),
        auth_error=AuthenticationError("Invalid API key", reason="invalid key"),
    )
    script_path = __test_helper_write_script(tmp_path, _MARKET_ENTRY_SCRIPT)

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(2),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
    )
    with pytest.raises(ProviderUnavailableError) as excinfo:
        list(runner.run_iter())
    # The runner reports it with its code, the plugin's own error as the cause
    assert isinstance(excinfo.value.__cause__, AuthenticationError)
    assert excinfo.value.__cause__.reason == "invalid key"
    assert "authentication failed at startup (invalid key)" in str(excinfo.value)
    # No orders should have been dispatched.
    assert plugin.entry_calls == []


# === Trade CSV export (WS: closed-trade rows) ===


def _read_trade_rows(trade_path: Path) -> list[list[str]]:
    """Return the trades CSV data rows (header stripped)."""
    import csv
    if not trade_path.exists():
        return []
    with trade_path.open(newline="") as f:
        rows = list(csv.reader(f))
    return rows[1:] if rows else []


_ENTRY_THEN_CLOSE_SCRIPT = '''\
"""
@pyne
"""
from pynecore.lib import script, strategy, bar_index

@script.strategy("EntryThenClose")
def main():
    if bar_index == 0:
        strategy.entry("L", strategy.long, qty=1.0)
    if bar_index == 2:
        strategy.close("L")
'''


def _drive_entry_and_close(runner: ScriptRunner, plugin: MockBrokerPlugin) -> Generator:
    """Enter on bar 0, fill it, close on bar 2, fill the close, then let the
    run continue. Returns after the close fill has been recorded."""
    it = cast(Generator, runner.run_iter())
    next(it)  # bar 0 — entry created
    next(it)  # bar 1 — sync dispatches execute_entry

    engine = runner._order_sync_engine
    assert engine is not None
    exch_id = engine._order_mapping["L"][0]
    engine.on_order_event(OrderEvent(
        order=ExchangeOrder(
            id=exch_id, symbol="BTCUSDT", side="buy",
            order_type=OrderType.MARKET, qty=1.0, filled_qty=1.0,
            remaining_qty=0.0, price=None, stop_price=None,
            average_fill_price=50_000.0, status=OrderStatus.FILLED,
            timestamp=0.0, fee=0.0, fee_currency="",
        ),
        event_type='filled', fill_price=50_000.0, fill_qty=1.0,
        timestamp=0.0, pine_id="L", leg_type=LegType.ENTRY,
    ))
    plugin.startup_position = ExchangePosition(
        symbol="BTCUSDT", side="long", size=1.0, entry_price=50_000.0,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )

    next(it)  # bar 2 — drain entry fill, script issues close
    next(it)  # bar 3 — sync dispatches execute_close

    assert len(plugin.close_calls) == 1
    # Fill the close on the exchange and flatten the mirrored position.
    engine.on_order_event(OrderEvent(
        order=ExchangeOrder(
            id="xchg-close", symbol="BTCUSDT", side="sell",
            order_type=OrderType.MARKET, qty=1.0, filled_qty=1.0,
            remaining_qty=0.0, price=None, stop_price=None,
            average_fill_price=50_400.0, status=OrderStatus.FILLED,
            timestamp=0.0, fee=0.0, fee_currency="",
        ),
        event_type='filled', fill_price=50_400.0, fill_qty=1.0,
        timestamp=0.0, pine_id="L", leg_type=LegType.CLOSE,
    ))
    plugin.startup_position = None
    return it


def __test_broker_closed_trade_written_once_no_duplication__(tmp_path):
    """A trade closed on a bar produces exactly one entry+exit CSV pair.

    ``BrokerPosition.new_closed_trades`` is append-only (session-wide log), so
    the per-bar trades writer must emit only the newly-appended tail. Otherwise
    every bar after the close re-writes the already-exported trade."""
    plugin = MockBrokerPlugin(
        capabilities=ExchangeCapabilities(reduce_only=CapabilityLevel.NATIVE),
    )
    script_path = __test_helper_write_script(tmp_path, _ENTRY_THEN_CLOSE_SCRIPT)
    trade_path = tmp_path / "trades.csv"

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(8),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
        trade_path=trade_path,
    )

    it = _drive_entry_and_close(runner, plugin)
    # Drain the remaining bars (bar 4 records the close, bars 5..7 must NOT
    # re-write the already-exported trade).
    for _ in it:
        pass

    pos = runner.script.position
    assert len(pos.closed_trades) == 1

    rows = _read_trade_rows(trade_path)
    types = [r[2] for r in rows]
    assert types == ["Entry long", "Exit long"], \
        f"expected exactly one entry+exit pair, got {types}"


def __test_broker_intrabar_close_flushed_on_shutdown__(tmp_path):
    """A trade that closes on an intra-bar tick still lands in the trades CSV.

    The per-bar writer runs only on closed bars. When a live trade closes on an
    intra-bar update and the run stops before the next bar close, the shutdown
    path must flush the closed trade — otherwise ``closed_trades == 1`` while the
    CSV has zero rows (the BYBIT-006 symptom)."""
    plugin = MockBrokerPlugin(
        capabilities=ExchangeCapabilities(reduce_only=CapabilityLevel.NATIVE),
    )
    script_path = __test_helper_write_script(tmp_path, _ENTRY_THEN_CLOSE_SCRIPT)
    trade_path = tmp_path / "trades.csv"

    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(8),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
        trade_path=trade_path,
    )

    it = _drive_entry_and_close(runner, plugin)
    # Record the close fill NOW (as an intra-bar drain would), before any
    # further closed-bar write, then stop the run immediately — mirroring a
    # graceful shutdown right after an intra-bar close.
    engine = runner._order_sync_engine
    assert engine is not None
    engine.apply_async_events()
    pos = runner.script.position
    assert len(pos.closed_trades) == 1
    # Terminate the generator (GeneratorExit -> finally export path). No further
    # closed bar is processed, so only the shutdown flush can emit the rows.
    it.close()

    rows = _read_trade_rows(trade_path)
    types = [r[2] for r in rows]
    assert types == ["Entry long", "Exit long"], \
        f"intra-bar-closed trade must be flushed on shutdown, got {types}"


def _stopped_after_entry_dispatch(tmp_path: Path, settle_s: float):
    """A broker run whose market entry is dispatched on bar 1 and still waits
    for its fill; returns the runner, its generator and the trades path."""
    plugin = MockBrokerPlugin(
        capabilities=ExchangeCapabilities(reduce_only=CapabilityLevel.NATIVE),
    )
    script_path = __test_helper_write_script(tmp_path, _ENTRY_THEN_CLOSE_SCRIPT)
    trade_path = tmp_path / "trades.csv"
    runner = ScriptRunner(
        script_path=script_path,
        ohlcv_iter=_make_bars(8),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
        trade_path=trade_path,
        broker_stop_settle_s=settle_s,
    )
    it = cast(Generator, runner.run_iter())
    next(it)  # bar 0 — entry created
    next(it)  # bar 1 — sync dispatches execute_entry
    engine = runner._order_sync_engine
    assert engine is not None and engine.awaiting_market_fills()
    return runner, it, trade_path


def _entry_fill(exch_id: str) -> OrderEvent:
    return OrderEvent(
        order=ExchangeOrder(
            id=exch_id, symbol="BTCUSDT", side="buy",
            order_type=OrderType.MARKET, qty=1.0, filled_qty=1.0,
            remaining_qty=0.0, price=None, stop_price=None,
            average_fill_price=50_000.0, status=OrderStatus.FILLED,
            timestamp=0.0, fee=0.0, fee_currency="",
        ),
        event_type='filled', fill_price=50_000.0, fill_qty=1.0,
        timestamp=0.0, pine_id="L", leg_type=LegType.ENTRY,
    )


def __test_stop_waits_for_the_fill_before_the_teardown__(tmp_path):
    """A stop right after a market dispatch ingests the fill arriving after the stop.

    A stop right after a market dispatch ingests the fill that arrives AFTER the stop, while
    the event stream and the trade output are still open: the position and the trades CSV
    own what the venue executed.
    """
    runner, it, trade_path = _stopped_after_entry_dispatch(tmp_path, 5.0)
    engine = runner._order_sync_engine
    assert engine is not None
    exch_id = engine._order_mapping["L"][0]
    late_fill = threading.Timer(0.05, engine.on_order_event, args=(_entry_fill(exch_id),))
    late_fill.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            it.throw(KeyboardInterrupt)
    finally:
        late_fill.cancel()
        late_fill.join()

    assert runner.broker_stop_settled is True
    assert not engine.awaiting_market_fills()
    assert runner.script.position.size == pytest.approx(1.0)
    assert [r[2] for r in _read_trade_rows(trade_path)][:1] == ["Entry long"]


def __test_a_plugin_report_keeps_the_run_alive__(tmp_path):
    """A plugin's manual-intervention report never ends the run.

    A manual-intervention report of the plugin, arriving async next to a queued fill, never
    ends the run: the engine latches an ``entry_block`` quarantine, every bar still runs,
    the fill is booked and the strategy's close still reaches the venue.
    """
    runner, it, trade_path = _stopped_after_entry_dispatch(tmp_path, 0.0)
    engine = runner._order_sync_engine
    assert engine is not None
    engine.on_order_event(_entry_fill(engine._order_mapping["L"][0]))
    engine._quarantine_intervention(BrokerManualInterventionError("reported by the plugin"))
    for _ in it:
        pass
    assert engine.quarantined
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert not engine.venue_writes_blocked
    assert [r[2] for r in _read_trade_rows(trade_path)][:1] == ["Entry long"]
    assert cast(MockBrokerPlugin, runner._broker_plugin).close_calls


def __test_stop_gives_up_when_no_fill_arrives__(tmp_path):
    """No fill within the wait: the stop reports it and the teardown proceeds."""
    runner, it, _ = _stopped_after_entry_dispatch(tmp_path, 0.05)
    with pytest.raises(KeyboardInterrupt):
        it.throw(KeyboardInterrupt)
    assert runner.broker_stop_settled is False


def __test_stop_settled_by_the_live_stream_is_not_settled_again__(tmp_path):
    """A stop the live stream already settled is not settled again at teardown.

    The live stream settles a stop before its teardown; the run's own unwinding from the
    same stop then waits for nothing.
    """
    runner, it, _ = _stopped_after_entry_dispatch(tmp_path, 5.0)
    engine = runner._order_sync_engine
    assert engine is not None
    engine.on_order_event(_entry_fill(engine._order_mapping["L"][0]))
    runner.settle_broker_stop()
    assert runner.broker_stop_settled is True
    calls: list[float] = []
    engine.settle_in_flight_fills = lambda timeout_s: calls.append(timeout_s) or False
    with pytest.raises(KeyboardInterrupt):
        it.throw(KeyboardInterrupt)
    assert calls == []
    assert runner.broker_stop_settled is True


def __test_stop_settle_survives_a_lost_broker_connection__(tmp_path):
    """A connection loss while the stop settles ends the wait instead of crashing.

    A connection loss while the stop settles (a follow-up write on a closed wire) ends the
    wait instead of escaping the stop as a crash.
    """
    runner, it, _ = _stopped_after_entry_dispatch(tmp_path, 5.0)
    engine = runner._order_sync_engine
    assert engine is not None

    def lost(_timeout_s: float) -> bool:
        raise ExchangeConnectionError("live connection not established")

    engine.settle_in_flight_fills = lost
    with pytest.raises(KeyboardInterrupt):
        it.throw(KeyboardInterrupt)
    assert runner.broker_stop_settled is False


def __test_stop_without_a_settle_wait_does_not_wait__(tmp_path):
    """No wait asked for: the stop unwinds at once and reports nothing."""
    runner, it, _ = _stopped_after_entry_dispatch(tmp_path, 0.0)
    with pytest.raises(KeyboardInterrupt):
        it.throw(KeyboardInterrupt)
    assert runner.broker_stop_settled is None


# === Broker task teardown ===


@dataclass
class _StreamPlugin(MockBrokerPlugin):
    """A plugin whose order stream awaits a cleanup step when it is closed."""
    cleaned: bool = False

    async def watch_orders(self):
        try:
            await asyncio.Event().wait()
            yield
        finally:
            await asyncio.sleep(0)
            self.cleaned = True


def __test_stopping_the_broker_tasks_lets_the_stream_clean_up__(tmp_path, broker_loop):
    """The stream task is cancelled once: a second cancel would cut its cleanup short."""
    plugin = _StreamPlugin()
    runner = ScriptRunner(
        script_path=__test_helper_write_script(tmp_path, _MARKET_ENTRY_SCRIPT),
        ohlcv_iter=_make_bars(1),
        syminfo=_make_syminfo(),
        broker_plugin=plugin,  # type: ignore[arg-type]
        broker_event_loop=broker_loop,
    )
    runner.start_broker()
    runner._stop_broker_tasks()
    assert plugin.cleaned
