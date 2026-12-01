"""
The venue clock decision of a live broker run's startup, and its wiring.

:meth:`~pynecore.core.script_runner.ScriptRunner.start_broker` measures the
local clock against the venue's beside the startup reconcile and decides after
it: a run with nothing on the venue does not start with a clock proven beyond
the bound, a run restarting into its own venue state starts with new entries
blocked, and an unproven clock only warns. The venue is a duck-typed mock plugin
whose clock runs a set offset ahead of the local one; nothing sleeps, and the
round trip of a mock call is far below the bound.
"""
import asyncio
import concurrent.futures
import logging
import math
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from pynecore.core import script_runner as script_runner_mod
from pynecore.core.broker import clock_guard as clock_guard_mod
from pynecore.core.broker.clock_guard import (
    CLOCK_DRIFT_MARGIN_MS,
    CLOCK_OFFSET_CAUSE,
    CLOCK_OFFSET_MAX_MS,
    CLOCK_STARTUP_SAMPLES,
)
from pynecore.core.broker.exceptions import ExchangeConnectionError
from pynecore.core.broker.models import (
    CapabilityLevel,
    EntryIntent,
    ExchangeCapabilities,
    ExchangeOrder,
    ExchangePosition,
    OrderStatus,
    OrderType,
    QuarantineKind,
    VenueTime,
)
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.script_runner import ScriptRunner
from pynecore.core.syminfo import SymInfo
from pynecore.errorcodes import VENUE_CLOCK_OFFSET, VenueClockOffsetError
from pynecore.types.ohlcv import OHLCV

BOUND_MS = CLOCK_OFFSET_MAX_MS + CLOCK_DRIFT_MARGIN_MS

_LONG = ExchangePosition(
    symbol="BTCUSDT", side="long", size=1.5, entry_price=50_000.0,
    unrealized_pnl=0.0, liquidation_price=None, leverage=1.0, margin_mode="cross",
)

_SCRIPT = '''\
"""
@pyne
"""
from pynecore.lib import script, strategy, bar_index

@script.strategy("ClockGuard", pyramiding=2)
def main():
    if bar_index == 0:
        strategy.entry("L2", strategy.long, qty=1.0)
    if bar_index == 1:
        strategy.close_all()
'''


def _syminfo() -> SymInfo:
    return SymInfo(
        prefix="TEST", ticker="BTCUSDT", description="Test", currency="USDT",
        basecurrency="BTC", period="1D", type="crypto", mintick=0.01,
        pricescale=100.0, pointvalue=1.0, mincontract=0.00001, timezone="UTC",
        volumetype="base", opening_hours=[], session_starts=[], session_ends=[],
    )


def _bars(count: int) -> list[OHLCV]:
    return [OHLCV(timestamp=1_700_000_000 + i * 86_400, open=50_000.0, high=50_050.0,
                  low=49_950.0, close=50_000.0, volume=1.0) for i in range(count)]


@dataclass
class _ClockPlugin:
    """Duck-typed broker plugin whose venue clock runs ``offset_ms`` ahead of ours."""
    client_order_id_max_len = 30
    plugin_name = "Mock"
    capabilities: ExchangeCapabilities = field(default_factory=lambda: ExchangeCapabilities(
        reduce_only=CapabilityLevel.NATIVE))
    account_id: str = "default"
    position: ExchangePosition | None = None
    offset_ms: float = 0.0
    resolution_ms: int = 1
    time_faults: list[Exception] = field(default_factory=list)
    time_calls: int = 0
    entry_calls: list[EntryIntent] = field(default_factory=list)
    close_calls: list = field(default_factory=list)
    # The hook the runner wires in
    venue_clock_bound_ms: Callable[[int, int], int | None] | None = None

    def get_capabilities(self) -> ExchangeCapabilities:
        return self.capabilities

    async def fetch_venue_time(self) -> VenueTime | None:
        self.time_calls += 1
        if self.time_faults:
            raise self.time_faults.pop(0)
        return VenueTime(server_ms=int(time.time() * 1000 + self.offset_ms),
                         resolution_ms=self.resolution_ms)

    @staticmethod
    def _order(envelope, qty: float) -> ExchangeOrder:
        return ExchangeOrder(
            id=f"x-{envelope.client_order_id('e')}", symbol="BTCUSDT", side="sell",
            order_type=OrderType.MARKET, qty=qty, filled_qty=0.0, remaining_qty=qty,
            price=None, stop_price=None, average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="", client_order_id=None,
        )

    async def execute_entry(self, envelope):
        self.entry_calls.append(envelope.intent)
        return [self._order(envelope, envelope.intent.qty)]

    async def execute_exit(self, envelope):
        return [self._order(envelope, envelope.intent.qty)]

    async def execute_close(self, envelope):
        self.close_calls.append(envelope.intent)
        return self._order(envelope, envelope.intent.qty)

    async def execute_cancel(self, envelope):
        return True

    async def get_open_orders(self, _symbol=None):
        return []

    async def get_position(self, _symbol):
        return self.position

    async def get_balance(self):
        return {"USDT": 1000.0}

    def watch_orders(self):
        raise NotImplementedError


@dataclass
class _NoClockPlugin(_ClockPlugin):
    """A plugin whose venue gives no time."""

    async def fetch_venue_time(self) -> VenueTime | None:
        self.time_calls += 1
        return None


class _UnreadablePlugin(_ClockPlugin):
    """A plugin whose venue time read fails for good."""

    async def fetch_venue_time(self) -> VenueTime | None:
        self.time_calls += 1
        raise ValueError("garbled time answer")


__test_helper_counter = [0]


def __test_helper_runner(tmp_path: Path, plugin: _ClockPlugin, *, loop=None, bars: int = 1,
                         store_ctx=None) -> ScriptRunner:
    __test_helper_counter[0] += 1
    path = tmp_path / f"clock_guard_{__test_helper_counter[0]}.py"
    path.write_text(_SCRIPT)
    return ScriptRunner(script_path=path, ohlcv_iter=_bars(bars), syminfo=_syminfo(),
                        broker_plugin=plugin,  # type: ignore[arg-type]
                        broker_event_loop=loop, broker_store_ctx=store_ctx)


@pytest.fixture
def broker_loop() -> Iterator[asyncio.AbstractEventLoop]:
    """A broker event loop on its own thread, as a live run has one."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5.0)
    loop.close()


def __test_helper_now_window() -> tuple[int, int]:
    """A span of local time that starts after every sample taken so far and has passed."""
    start = math.ceil(time.time() * 1000)
    # The guard vouches only for a span that has passed: let it pass (about a millisecond)
    while time.time() * 1000 < start + 1:
        pass
    return start, start + 1


# === The startup decision ===


def __test_a_flat_start_with_a_violated_clock_is_refused__(tmp_path):
    plugin = _ClockPlugin(offset_ms=3_000.0)
    runner = __test_helper_runner(tmp_path, plugin)
    with pytest.raises(VenueClockOffsetError) as excinfo:
        runner.start_broker()
    assert excinfo.value.code is VENUE_CLOCK_OFFSET
    message = str(excinfo.value)
    assert "behind the Mock clock" in message
    assert "enable NTP" in message
    # One warm-up read, then the counted samples
    assert plugin.time_calls == 1 + CLOCK_STARTUP_SAMPLES


def __test_a_refused_start_stops_the_broker_tasks__(tmp_path, broker_loop):
    plugin = _ClockPlugin(offset_ms=-3_000.0)
    runner = __test_helper_runner(tmp_path, plugin, loop=broker_loop)
    with pytest.raises(VenueClockOffsetError, match="ahead of the Mock clock"):
        runner.start_broker()
    assert runner._quarantine_resume_watch_future is None
    assert runner._engine_event_stream_future is None
    assert runner._clock_watch_future is None


def __test_a_restart_into_a_position_with_a_violated_clock_blocks_entries__(tmp_path):
    """Entries are blocked under the clock cause; the strategy's close still goes out."""
    plugin = _ClockPlugin(offset_ms=3_000.0, position=_LONG)
    runner = __test_helper_runner(tmp_path, plugin, bars=4)
    runner.start_broker()
    engine = runner._order_sync_engine
    assert engine is not None
    assert engine.quarantined
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert CLOCK_OFFSET_CAUSE in engine._entry_block_causes
    list(runner.run_iter())
    assert plugin.entry_calls == []
    assert len(plugin.close_calls) == 1
    assert engine.quarantined


def __test_a_holding_clock_starts_without_a_quarantine__(tmp_path, caplog):
    plugin = _ClockPlugin(offset_ms=0.0, position=_LONG)
    runner = __test_helper_runner(tmp_path, plugin)
    with caplog.at_level(logging.INFO):
        runner.start_broker()
    engine = runner._order_sync_engine
    assert engine is not None and not engine.quarantined
    assert plugin.venue_clock_bound_ms is not None
    assert plugin.venue_clock_bound_ms(*__test_helper_now_window()) == BOUND_MS
    assert any("Mock clock" in r.getMessage() and r.levelno == logging.INFO
               for r in caplog.records)


def __test_a_plugin_without_the_capability_starts_with_a_warning__(tmp_path, caplog):
    plugin = _NoClockPlugin()
    runner = __test_helper_runner(tmp_path, plugin)
    with caplog.at_level(logging.WARNING):
        runner.start_broker()
    engine = runner._order_sync_engine
    assert engine is not None and not engine.quarantined
    assert plugin.time_calls == 1
    assert [r.getMessage() for r in caplog.records
            if "clock not verified" in r.getMessage()]
    assert plugin.venue_clock_bound_ms is not None
    assert plugin.venue_clock_bound_ms(*__test_helper_now_window()) is None


def __test_a_transient_venue_time_fault_is_retried__(tmp_path, monkeypatch):
    monkeypatch.setattr(script_runner_mod, "STARTUP_RECONCILE_RETRY_BASE_S", 0.0)
    faults: list[Exception] = [ExchangeConnectionError("venue down")
                               for _ in range(CLOCK_STARTUP_SAMPLES + 2)]
    plugin = _ClockPlugin(offset_ms=0.0, time_faults=faults)
    runner = __test_helper_runner(tmp_path, plugin)
    runner.start_broker()
    assert plugin.time_calls == 2 * (1 + CLOCK_STARTUP_SAMPLES)
    engine = runner._order_sync_engine
    assert engine is not None and not engine.quarantined


def __test_a_clock_read_outage_does_not_hold_a_position_hostage__(tmp_path, monkeypatch):
    """With something on the venue the run starts at once, entries blocked until the clock reads."""
    monkeypatch.setattr(script_runner_mod, "STARTUP_RECONCILE_RETRY_BASE_S", 0.0)
    faults: list[Exception] = [ExchangeConnectionError("time endpoint down")
                               for _ in range(1 + CLOCK_STARTUP_SAMPLES)]
    plugin = _ClockPlugin(offset_ms=0.0, position=_LONG, time_faults=faults)
    runner = __test_helper_runner(tmp_path, plugin, bars=4)
    runner.start_broker()
    assert plugin.time_calls == 1 + CLOCK_STARTUP_SAMPLES
    engine = runner._order_sync_engine
    assert engine is not None
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert CLOCK_OFFSET_CAUSE in engine._entry_block_causes
    list(runner.run_iter())
    assert plugin.entry_calls == []
    assert len(plugin.close_calls) == 1


@dataclass
class _SteppingPlugin(_ClockPlugin):
    """A plugin whose startup reconcile sees the local clock step ``step_ms`` forward."""
    step_ms: float = 0.0
    shift_ms: list[float] = field(default_factory=lambda: [0.0])

    async def get_position(self, _symbol):
        self.shift_ms[0] = self.step_ms
        return self.position


@pytest.mark.parametrize("position", [None, _LONG], ids=["flat", "position"])
def __test_a_clock_step_during_the_reconcile_is_measured_again__(tmp_path, position):
    """The startup decision rests on a measurement of the clock the run starts with."""
    plugin = _SteppingPlugin(offset_ms=0.0, position=position, step_ms=3_000.0)
    runner = __test_helper_runner(tmp_path, plugin)
    guard = runner._clock_guard
    assert guard is not None
    guard._wall_ms = lambda: time.time() * 1000.0 + plugin.shift_ms[0]
    if position is None:
        with pytest.raises(VenueClockOffsetError, match="ahead of the Mock clock"):
            runner.start_broker()
    else:
        runner.start_broker()
        engine = runner._order_sync_engine
        assert engine is not None
        assert CLOCK_OFFSET_CAUSE in engine._entry_block_causes
    assert plugin.time_calls == 2 * (1 + CLOCK_STARTUP_SAMPLES)


@dataclass
class _SteppingReadPlugin(_ClockPlugin):
    """A plugin during whose ``step_at``-th venue time read the local clock steps."""
    step_at: int = 0
    step_ms: float = 0.0
    shift_ms: list[float] = field(default_factory=lambda: [0.0])

    async def fetch_venue_time(self) -> VenueTime | None:
        answer = await super().fetch_venue_time()
        if self.time_calls == self.step_at:
            self.shift_ms[0] = self.step_ms
        return answer


@pytest.mark.parametrize("position", [None, _LONG], ids=["flat", "position"])
def __test_a_clock_step_during_the_startup_series_is_measured_again__(tmp_path, position):
    """A series the step split proves nothing: the decision waits for one after it."""
    plugin = _SteppingReadPlugin(offset_ms=0.0, position=position, step_at=2,
                                 step_ms=3_000.0)
    runner = __test_helper_runner(tmp_path, plugin)
    guard = runner._clock_guard
    assert guard is not None
    guard._wall_ms = lambda: time.time() * 1000.0 + plugin.shift_ms[0]
    if position is None:
        with pytest.raises(VenueClockOffsetError, match="ahead of the Mock clock"):
            runner.start_broker()
    else:
        runner.start_broker()
        engine = runner._order_sync_engine
        assert engine is not None
        assert CLOCK_OFFSET_CAUSE in engine._entry_block_causes
    assert plugin.time_calls == 2 * (1 + CLOCK_STARTUP_SAMPLES)


def __test_a_clock_step_during_the_retried_startup_series_is_measured_again__(tmp_path,
                                                                             monkeypatch):
    """The series that rides out a venue outage is checked for a step like the first one."""
    monkeypatch.setattr(script_runner_mod, "STARTUP_RECONCILE_RETRY_BASE_S", 0.0)
    series = 1 + CLOCK_STARTUP_SAMPLES
    plugin = _SteppingReadPlugin(
        offset_ms=0.0, step_at=series + 2, step_ms=3_000.0,
        time_faults=[ExchangeConnectionError("venue down") for _ in range(series)])
    runner = __test_helper_runner(tmp_path, plugin)
    guard = runner._clock_guard
    assert guard is not None
    guard._wall_ms = lambda: time.time() * 1000.0 + plugin.shift_ms[0]
    with pytest.raises(VenueClockOffsetError, match="ahead of the Mock clock"):
        runner.start_broker()
    assert plugin.time_calls == 3 * series


@pytest.mark.parametrize("position", [None, _LONG], ids=["flat", "position"])
def __test_a_clock_that_keeps_stepping_leaves_the_startup_undecided__(tmp_path, caplog,
                                                                      position):
    """Once the measurements run out, a stale verdict decides nothing: the run starts unverified.

    The local clock steps right after every series, between 3 s ahead and right:
    the last series proves it 3 s ahead, but it is right again by the decision.
    """
    plugin = _ClockPlugin(offset_ms=0.0, position=position)
    shift_ms = [3_000.0]
    runner = __test_helper_runner(tmp_path, plugin)
    guard = runner._clock_guard
    assert guard is not None
    guard._wall_ms = lambda: time.time() * 1000.0 + shift_ms[0]
    report = guard.report

    def report_then_step(measurement):
        verdict = report(measurement)
        shift_ms[0] = 3_000.0 - shift_ms[0]
        return verdict

    guard.report = report_then_step  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        runner.start_broker()
    engine = runner._order_sync_engine
    assert engine is not None and not engine.quarantined
    assert plugin.time_calls == 3 * (1 + CLOCK_STARTUP_SAMPLES)
    assert any("clock not verified" in r.getMessage() and "kept stepping" in r.getMessage()
               for r in caplog.records)


class _CancelAwareStalledPlugin(_ClockPlugin):
    """A plugin whose venue time read never answers, and that notes its cancellation."""

    def __init__(self) -> None:
        super().__init__()
        self.read_entered = threading.Event()
        self.read_cancelled = threading.Event()

    async def fetch_venue_time(self) -> VenueTime | None:
        self.time_calls += 1
        self.read_entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.read_cancelled.set()
            raise
        return None


def __test_an_interrupted_startup_wait_cancels_the_clock_probe__(tmp_path, broker_loop,
                                                                 monkeypatch):
    """An operator interrupt while the start waits for the clock leaves no read behind."""
    plugin = _CancelAwareStalledPlugin()
    runner = __test_helper_runner(tmp_path, plugin, loop=broker_loop)

    def interrupted_wait(*_args, **_kwargs):
        assert plugin.read_entered.wait(timeout=2.0)
        raise KeyboardInterrupt

    monkeypatch.setattr(script_runner_mod.concurrent.futures, "wait", interrupted_wait)
    try:
        with pytest.raises(KeyboardInterrupt):
            runner.start_broker()
        # Long before the read's own timeout would cancel it
        assert plugin.read_cancelled.wait(timeout=2.0)
    finally:
        runner._stop_broker_tasks()


def __test_an_interrupted_startup_retry_cancels_the_clock_probe__(tmp_path, broker_loop,
                                                                  monkeypatch):
    """The same holds for the retry that rides out a venue outage."""
    plugin = _CancelAwareStalledPlugin()
    runner = __test_helper_runner(tmp_path, plugin, loop=broker_loop)

    retrying = [False]

    def unanswered(_runner, probe, _started_s, _holds):
        # The first probe times out and is cancelled, as a real one would be
        probe.cancel()
        assert plugin.read_cancelled.wait(timeout=2.0)
        plugin.read_cancelled.clear()
        plugin.read_entered.clear()
        retrying[0] = True
        return None, None, "the Mock time did not answer"

    monkeypatch.setattr(ScriptRunner, "_venue_clock_probe_result", unanswered)
    original_result = concurrent.futures.Future.result
    calls = [0]

    def interrupted_result(self, timeout=None):
        if timeout is not None and retrying[0]:
            calls[0] += 1
            assert plugin.read_entered.wait(timeout=2.0)
            raise KeyboardInterrupt
        return original_result(self, timeout)

    monkeypatch.setattr(concurrent.futures.Future, "result", interrupted_result)
    try:
        with pytest.raises(KeyboardInterrupt):
            runner.start_broker()
        assert calls[0] == 1
        assert plugin.read_cancelled.wait(timeout=2.0)
    finally:
        monkeypatch.undo()
        runner._stop_broker_tasks()


@dataclass
class _StalledClockPlugin(_ClockPlugin):
    """A plugin whose first ``stalls`` venue time reads are accepted and never answered."""
    stalls: int = 0
    time_calls_at_reconcile: int | None = None

    async def fetch_venue_time(self) -> VenueTime | None:
        if self.time_calls < self.stalls:
            self.time_calls += 1
            await asyncio.Event().wait()
        return await super().fetch_venue_time()

    async def get_position(self, _symbol):
        if self.time_calls_at_reconcile is None:
            self.time_calls_at_reconcile = self.time_calls
        return self.position


@pytest.mark.parametrize("position", [None, _LONG], ids=["flat", "position"])
def __test_a_stalled_venue_time_does_not_hold_up_the_reconcile__(tmp_path, broker_loop,
                                                                 monkeypatch, position):
    """The startup reconcile runs while the clock is measured, never behind it.

    A run that holds something then waits for the measurement no longer than
    one read may take, and starts with its new entries blocked.
    """
    timeout_s = 0.4
    monkeypatch.setattr(clock_guard_mod, "CLOCK_SAMPLE_TIMEOUT_S", timeout_s)
    monkeypatch.setattr(script_runner_mod, "CLOCK_SAMPLE_TIMEOUT_S", timeout_s)
    monkeypatch.setattr(script_runner_mod, "STARTUP_RECONCILE_RETRY_BASE_S", 0.0)
    plugin = _StalledClockPlugin(offset_ms=0.0, position=position,
                                 stalls=1 + CLOCK_STARTUP_SAMPLES)
    runner = __test_helper_runner(tmp_path, plugin, loop=broker_loop)
    started = time.monotonic()
    try:
        runner.start_broker()
        elapsed = time.monotonic() - started
        engine = runner._order_sync_engine
        assert engine is not None
        # The reconcile read the venue before the clock series got past its first read
        assert plugin.time_calls_at_reconcile is not None
        assert plugin.time_calls_at_reconcile <= 1
        if position is None:
            # Nothing to protect: the run waits until the clock answers, and it holds
            assert not engine.quarantined
            assert plugin.time_calls == 2 * (1 + CLOCK_STARTUP_SAMPLES)
        else:
            assert elapsed < 3 * timeout_s
            assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
            assert CLOCK_OFFSET_CAUSE in engine._entry_block_causes
    finally:
        runner._stop_broker_tasks()


def __test_an_undecided_clock_starts_without_a_block__(tmp_path, caplog):
    """An offset right at the bound: every sample's interval straddles it."""
    plugin = _ClockPlugin(offset_ms=float(CLOCK_OFFSET_MAX_MS))
    runner = __test_helper_runner(tmp_path, plugin)
    with caplog.at_level(logging.WARNING):
        runner.start_broker()
    engine = runner._order_sync_engine
    assert engine is not None and not engine.quarantined
    assert any(r.levelno == logging.WARNING and "venue clock" in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize("position", [None, _LONG], ids=["flat", "position"])
def __test_an_unreadable_venue_time_is_judged_like_a_violation__(tmp_path, position):
    plugin = _UnreadablePlugin(position=position)
    runner = __test_helper_runner(tmp_path, plugin)
    if position is None:
        with pytest.raises(VenueClockOffsetError, match="could not be read") as excinfo:
            runner.start_broker()
        # The clock was not found off: the action is about the connection, not NTP
        assert "enable NTP" not in str(excinfo.value)
        assert "check the connection" in str(excinfo.value)
        return
    runner.start_broker()
    engine = runner._order_sync_engine
    assert engine is not None
    assert CLOCK_OFFSET_CAUSE in engine._entry_block_causes


# === What the bot holds on the venue ===


@pytest.mark.parametrize("held", ["nothing", "position", "order_mapping", "parked_send"])
def __test_holds_venue_footprint__(tmp_path, held):
    """The book's position, a tracked order and a parked send of unknown outcome count."""
    plugin = _ClockPlugin(position=_LONG if held == "position" else None)
    runner = __test_helper_runner(tmp_path, plugin)
    engine = runner._order_sync_engine
    assert engine is not None
    engine.reconcile()
    if held == "order_mapping":
        engine._order_mapping["L"] = ["x-1"]
    elif held == "parked_send":
        engine._persisted_pending_anchors["coid-1"] = object()  # type: ignore[assignment]
    assert engine.holds_venue_footprint() is (held != "nothing")


@pytest.mark.parametrize("live_row", [False, True], ids=["no-row", "live-row"])
def __test_a_live_order_row_is_a_venue_footprint__(tmp_path, live_row):
    """A live journal row counts, an inherited one of an earlier process included."""
    identity = RunIdentity(strategy_id="t209", symbol="BTCUSDT", timeframe="1D",
                           account_id="default", label=None)
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="mock") as store:
        ctx = store.open_run(identity, script_source="// t209")
        runner = __test_helper_runner(tmp_path, _ClockPlugin(), store_ctx=ctx)
        engine = runner._order_sync_engine
        assert engine is not None
        engine.reconcile()
        if live_row:
            ctx.upsert_order("coid-2", symbol="BTCUSDT", side="buy", qty=1.0, state="open")
        assert engine.holds_venue_footprint() is live_row
        ctx.close()


def __test_another_runs_venue_position_is_no_footprint__(tmp_path):
    """Exposure the run's own journal does not account for is not this run's."""
    identity = RunIdentity(strategy_id="t209", symbol="BTCUSDT", timeframe="1D",
                           account_id="default", label=None)
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="mock") as store:
        ctx = store.open_run(identity, script_source="// t209")
        runner = __test_helper_runner(tmp_path, _ClockPlugin(position=_LONG), store_ctx=ctx)
        engine = runner._order_sync_engine
        assert engine is not None
        engine.reconcile()
        assert not engine.holds_venue_footprint()
        ctx.close()


# === The wiring ===


def __test_the_plugin_gets_the_clock_bound_hook__(tmp_path):
    plugin = _ClockPlugin()
    runner = __test_helper_runner(tmp_path, plugin)
    assert runner._clock_guard is not None
    assert plugin.venue_clock_bound_ms == runner._clock_guard.bound


def __test_a_backtest_has_no_clock_guard__(tmp_path):
    path = tmp_path / "clock_guard_backtest.py"
    path.write_text(_SCRIPT)
    runner = ScriptRunner(script_path=path, ohlcv_iter=_bars(1), syminfo=_syminfo())
    assert runner._clock_guard is None


def __test_restricted_mode_gives_no_narrow_bound__(tmp_path):
    plugin = _ClockPlugin(offset_ms=3_000.0, position=_LONG)
    runner = __test_helper_runner(tmp_path, plugin)
    runner.start_broker()
    assert plugin.venue_clock_bound_ms is not None
    assert plugin.venue_clock_bound_ms(*__test_helper_now_window()) is None


def __test_the_clock_watch_runs_on_the_broker_loop_until_teardown__(tmp_path, broker_loop):
    plugin = _ClockPlugin(offset_ms=0.0)
    runner = __test_helper_runner(tmp_path, plugin, loop=broker_loop)
    runner.start_broker()
    future = runner._clock_watch_future
    assert future is not None and not future.done()
    runner._stop_broker_tasks()
    assert runner._clock_watch_future is None
    concurrent.futures.wait([future], timeout=5.0)
    assert future.cancelled()


@dataclass
class _StreamPlugin(_ClockPlugin):
    """A plugin whose order stream awaits a cleanup step when it is closed."""
    cleaned: bool = False

    async def watch_orders(self):  # type: ignore[override]
        try:
            await asyncio.Event().wait()
            yield
        finally:
            await asyncio.sleep(0)
            self.cleaned = True


def __test_stopping_the_broker_tasks_lets_the_stream_clean_up__(tmp_path, broker_loop):
    """The stream task is cancelled once: a second cancel would cut its cleanup short."""
    plugin = _StreamPlugin(offset_ms=0.0)
    runner = __test_helper_runner(tmp_path, plugin, loop=broker_loop)
    runner.start_broker()
    runner._stop_broker_tasks()
    assert plugin.cleaned


def __test_a_plugin_without_the_capability_gets_no_clock_watch__(tmp_path, broker_loop):
    plugin = _NoClockPlugin()
    runner = __test_helper_runner(tmp_path, plugin, loop=broker_loop)
    runner.start_broker()
    assert runner._clock_watch_future is None
    runner._stop_broker_tasks()
