"""
Live runner connection, reconnection and feed status reporting.
"""
import asyncio
import time
from datetime import UTC, datetime, time as datetime_time, timedelta

from pynecore.core.live_runner import FeedStatus, live_ohlcv_generator
from pynecore.core.syminfo import SymInfo, SymInfoInterval
from pynecore.types.ohlcv import OHLCV

from ._live_helpers import _drain, _make_ohlcv, _make_syminfo, MockLiveProvider


# --- Reconnect behavior tests ---

class ReconnectTrackingProvider(MockLiveProvider):
    """Provider that records connect/disconnect call order and fails once."""

    def __init__(self, bar_updates: list[OHLCV], fail_at_index: int = 1):
        super().__init__(bar_updates)
        self._fail_at_index = fail_at_index
        self._failed = False
        self.call_log: list[str] = []

    async def connect(self):
        self.call_log.append('connect')
        self._connected = True

    async def disconnect(self):
        self.call_log.append('disconnect')
        self._connected = False

    async def watch_ohlcv(self, symbol: str, timeframe: str) -> OHLCV:
        if not self._failed and self._index == self._fail_at_index:
            self._failed = True
            raise ConnectionError("Simulated connection loss")
        return await super().watch_ohlcv(symbol, timeframe)


def __test_reconnect_calls_disconnect_before_connect__():
    """Reconnect path calls disconnect() before connect() to prevent resource leaks"""
    updates = [
        _make_ohlcv(1000, is_closed=True, close=100.0),
        _make_ohlcv(2000, is_closed=True, close=200.0),
        _make_ohlcv(3000, is_closed=True, close=300.0),
    ]

    provider = ReconnectTrackingProvider(updates, fail_at_index=1)
    _, bars = _drain(provider, "BTC/USDT", "1D")

    # Should have: connect, [fail], disconnect, connect, ..., disconnect (shutdown)
    assert provider.call_log[0] == 'connect'

    # Find the reconnect sequence: after the first connect, there should be
    # disconnect followed by connect before the final shutdown disconnect
    post_initial = provider.call_log[1:]
    assert 'disconnect' in post_initial
    disc_idx = post_initial.index('disconnect')
    assert disc_idx + 1 < len(post_initial)
    assert post_initial[disc_idx + 1] == 'connect'

    # Data should still come through after reconnect
    assert len(bars) >= 1


def __test_reconnect_retries_indefinitely_and_recovers__():
    """Reconnect has no attempt cap and the stream resumes once the provider recovers.

    An outage longer than any fixed limit is ridden out.

    A live bot must never give up on a network outage — the historical
    behaviour (raise after ``max_reconnect_attempts``, default 10) killed
    the run ~17 minutes into a router restart. 15 consecutive failures
    here is comfortably past that old cap, so passing proves the limit is
    gone, and the final real bar proves the stream survives the outage.
    """

    class FlakyProvider(MockLiveProvider):
        def __init__(self, fail_count: int):
            super().__init__([_make_ohlcv(1000, is_closed=True, close=100.0)])
            self.reconnect_delay = 0.001
            self.max_reconnect_delay = 0.002
            self.connect_calls = 0
            self._remaining_failures = fail_count

        async def connect(self):
            self.connect_calls += 1
            self._connected = True

        async def watch_ohlcv(self, symbol: str, timeframe: str) -> OHLCV:
            if self._remaining_failures > 0:
                self._remaining_failures -= 1
                raise ConnectionError("Simulated long outage")
            return await super().watch_ohlcv(symbol, timeframe)

    provider = FlakyProvider(fail_count=15)
    _, bars = _drain(provider, "BTC/USDT", "1D")

    assert len(bars) == 1
    assert bars[0].close == 100.0
    # Initial connect + one reconnect per failed watch call.
    assert provider.connect_calls >= 15


def __test_feed_status_reports_connect_live_and_stop__():
    """on_feed_status sees the connection come up and the stream end"""
    statuses: list[FeedStatus] = []
    provider = MockLiveProvider([_make_ohlcv(1000, is_closed=True)])
    _drain(provider, "BTC/USDT", "1D", on_feed_status=statuses.append)

    assert [s.state for s in statuses] == ['connecting', 'live', 'stopped']


def __test_feed_status_reports_each_reconnect_attempt_and_recovery__():
    """An outage reports every reconnect attempt, then the restored feed"""
    statuses: list[FeedStatus] = []
    updates = [
        _make_ohlcv(1000, is_closed=True, close=100.0),
        _make_ohlcv(2000, is_closed=True, close=200.0),
    ]
    provider = ReconnectTrackingProvider(updates, fail_at_index=1)
    _drain(provider, "BTC/USDT", "1D", on_feed_status=statuses.append)

    states = [s.state for s in statuses]
    assert states == ['connecting', 'live', 'reconnecting', 'live', 'stopped']
    reconnecting = statuses[2]
    assert reconnecting.attempt == 1
    assert reconnecting.error == "Simulated connection loss"


def __test_feed_status_hook_failure_does_not_stop_the_feed__():
    """A raising hook is logged, the bars still arrive"""
    def _broken(_status: FeedStatus) -> None:
        raise RuntimeError("front end gone")

    provider = MockLiveProvider([_make_ohlcv(1000, is_closed=True)])
    _, bars = _drain(provider, "BTC/USDT", "1D", on_feed_status=_broken)

    assert len(bars) == 1

# --- Initial connect retry tests ---

class InitialConnectFlakyProvider(MockLiveProvider):
    """Provider whose first ``connect()`` calls fail with a transient error.

    Reproduces a startup socket/TLS reset — the raw ``ConnectionResetError``
    ([Errno 54]) that killed the live run before the handshake. The initial
    connect must ride it out on the backoff path and only then stream.
    """

    def __init__(self, bar_updates: list[OHLCV], fail_count: int,
                 exc: BaseException | None = None):
        super().__init__(bar_updates)
        self.reconnect_delay = 0.001
        self.max_reconnect_delay = 0.002
        self.connect_calls = 0
        self._remaining_failures = fail_count
        self._exc = exc or ConnectionResetError(54, "Connection reset by peer")

    async def connect(self):
        self.connect_calls += 1
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise self._exc
        self._connected = True


def __test_initial_connect_retries_transient_reset__():
    """A transient reset on the first connect is ridden out, not fatal.

    Before the fix, a ``ConnectionResetError`` out of the initial
    ``provider.connect()`` propagated raw and killed the run with a traceback
    and ``exit 1``. It must now be classified transient and retried on the
    startup backoff path so the stream survives and delivers its bars.
    """
    provider = InitialConnectFlakyProvider(
        [_make_ohlcv(1000, is_closed=True, close=100.0)], fail_count=3)
    _, bars = _drain(provider, "BTC/USDT", "1D")

    assert provider.connect_calls == 4  # 3 transient failures + 1 success
    assert len(bars) == 1
    assert bars[0].close == 100.0


def __test_initial_connect_permanent_error_fails_fast__():
    """A permanent (non-transient) initial connect error is not retried.

    A misconfiguration (bad symbol / credentials) surfaces as a plain
    ``ValueError`` here — not ``OSError``-derived and not a retryable
    ``ProviderError`` — so it must be raised on the first attempt instead of
    looping. With ``raise_on_connect_failure`` the real cause surfaces to the
    constructing caller.
    """
    import pytest

    provider = InitialConnectFlakyProvider(
        [_make_ohlcv(1000, is_closed=True, close=100.0)], fail_count=99,
        exc=ValueError("unknown symbol"))

    with pytest.raises(ValueError, match="unknown symbol"):
        list(live_ohlcv_generator(
            provider, "BTC/USDT", "1D", raise_on_connect_failure=True))

    assert provider.connect_calls == 1


def __test_initial_connect_uses_provider_timeout_and_cancels_stalled_attempt__():
    """A provider-specific startup bound cancels a connect that never returns."""
    import pytest

    class StalledProvider(MockLiveProvider):
        initial_connect_timeout = 0.05

        async def connect(self):
            await asyncio.Event().wait()

    provider = StalledProvider([])
    started = time.monotonic()

    with pytest.raises(
        TimeoutError,
        match="initial provider connection exceeded its timeout",
    ):
        list(
            live_ohlcv_generator(
                provider,
                "BTC/USDT",
                "1D",
                raise_on_connect_failure=True,
            )
        )

    assert time.monotonic() - started < 1.0
    assert not provider.is_connected


def __test_initial_connect_timeout_ignores_a_swallowed_cancellation__():
    """A connect that suppresses its cancellation is still a startup failure.

    The deadline is decided on "did ``connect()`` finish in time", not on how it
    reacted to the cancellation — otherwise a provider that catches the
    ``CancelledError`` and returns would be reported as connected long after the
    bound, and the broker would start trading against it.
    """
    import pytest

    class CancellationSwallowingProvider(MockLiveProvider):
        initial_connect_timeout = 0.05

        async def connect(self):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                pass

    provider = CancellationSwallowingProvider([])
    started = time.monotonic()

    with pytest.raises(
        TimeoutError,
        match="initial provider connection exceeded its timeout",
    ):
        list(
            live_ohlcv_generator(
                provider,
                "BTC/USDT",
                "1D",
                raise_on_connect_failure=True,
            )
        )

    assert time.monotonic() - started < 1.0
    assert not provider.is_connected


# --- Connection error from listener death tests ---

class ListenerDeathProvider(MockLiveProvider):
    """Provider that simulates WebSocket listener dying mid-stream."""

    def __init__(self, bar_updates: list[OHLCV], die_at_index: int = 2):
        super().__init__(bar_updates)
        self._die_at_index = die_at_index
        self._died = False
        self._reconnected = False

    async def watch_ohlcv(self, symbol: str, timeframe: str) -> OHLCV:
        if not self._died and self._index == self._die_at_index:
            self._died = True
            raise ConnectionError("WebSocket listener disconnected")
        if self._died and not self._reconnected:
            self._reconnected = True
        return await super().watch_ohlcv(symbol, timeframe)


def __test_connection_error_triggers_reconnect__():
    """ConnectionError from watch_ohlcv triggers reconnect and resumes streaming"""
    updates = [
        _make_ohlcv(1000, is_closed=True, close=100.0),
        _make_ohlcv(2000, is_closed=True, close=200.0),
        _make_ohlcv(3000, is_closed=True, close=300.0),
        _make_ohlcv(4000, is_closed=True, close=400.0),
    ]

    provider = ListenerDeathProvider(updates, die_at_index=2)
    _, bars = _drain(provider, "BTC/USDT", "1D")

    # Should get bars from before and after the simulated death
    assert len(bars) >= 2
    assert provider._reconnected


class _ReconnectHookFailureProvider(MockLiveProvider):
    """Fails the first reconnect hook while keeping the connection marked live."""

    def __init__(self):
        super().__init__([_make_ohlcv(1_000, is_closed=True)])
        self.reconnect_delay = 0.0
        self.max_reconnect_delay = 0.0
        self.connect_calls = 0
        self.reconnect_calls = 0
        self.watch_calls = 0
        self.watch_before_success = False
        self.reconnect_succeeded = False

    async def connect(self):
        self.connect_calls += 1
        self._connected = True

    async def on_reconnect(self):
        self.reconnect_calls += 1
        if self.reconnect_calls == 1:
            raise ConnectionError("history handshake incomplete")
        self.reconnect_succeeded = True

    async def watch_ohlcv(self, symbol: str, timeframe: str) -> OHLCV:
        self.watch_calls += 1
        if self.watch_calls == 1:
            raise ConnectionError("feed dropped")
        if not self.reconnect_succeeded:
            self.watch_before_success = True
            raise AssertionError("watch resumed before reconnect handshake")
        return await super().watch_ohlcv(symbol, timeframe)


def __test_reconnect_hook_failure_forces_fresh_connection_before_watch__():
    """A failed reconnect hook invalidates that connection before streaming resumes."""
    provider = _ReconnectHookFailureProvider()

    _, bars = _drain(provider, "BTC/USDT", "1D")

    assert [bar.timestamp for bar in bars] == [1_000]
    assert provider.connect_calls == 3
    assert provider.reconnect_calls == 2
    assert not provider.watch_before_success


class _ReconnectHookSessionBoundaryProvider(_ReconnectHookFailureProvider):
    """Moves through close and reopen after the first reconnect hook fails."""

    def __init__(
        self,
        syminfo: SymInfo,
        closed_hours: list[SymInfoInterval],
        open_hours: list[SymInfoInterval],
    ):
        super().__init__()
        self.syminfo = syminfo
        self.closed_hours = list(closed_hours)
        self.open_hours = list(open_hours)
        self.reopen_fired = False
        self.reconnect_before_reopen = False

    def _reopen(self, _timer_arg: object | None = None) -> None:
        self.syminfo.opening_hours[:] = self.open_hours
        self.reopen_fired = True

    async def on_reconnect(self):
        self.reconnect_calls += 1
        if self.reconnect_calls == 1:
            self.syminfo.opening_hours[:] = self.closed_hours
            asyncio.get_running_loop().call_later(0.005, self._reopen, None)
            raise ConnectionError("history handshake incomplete at session close")
        if not self.reopen_fired:
            self.reconnect_before_reopen = True
        self.reconnect_succeeded = True


def __test_failed_reconnect_generation_survives_neither_close_nor_reopen__():
    """A failed handshake remains quarantined across a close→reopen boundary."""
    open_hours = [
        SymInfoInterval(
            day=day,
            start=datetime_time(0, 0),
            end=datetime_time(23, 59, 59),
        )
        for day in range(7)
    ]
    now = datetime.now(UTC)
    closed_start = now + timedelta(hours=12)
    closed_end = closed_start + timedelta(minutes=5)
    closed_hours = [
        SymInfoInterval(
            day=day,
            start=closed_start.time().replace(tzinfo=None),
            end=closed_end.time().replace(tzinfo=None),
        )
        for day in range(7)
    ]
    syminfo = _make_syminfo(open_hours, timezone="UTC")
    provider = _ReconnectHookSessionBoundaryProvider(
        syminfo,
        closed_hours,
        open_hours,
    )

    from pynecore.core import live_runner as _live_runner_mod
    original_closed_wait = _live_runner_mod._CLOSED_WINDOW_SLEEP_S
    _live_runner_mod._CLOSED_WINDOW_SLEEP_S = 0.01
    try:
        _, bars = _drain(provider, "TEST", "1D", syminfo=syminfo)
    finally:
        _live_runner_mod._CLOSED_WINDOW_SLEEP_S = original_closed_wait

    assert [bar.timestamp for bar in bars] == [1_000]
    assert provider.reopen_fired
    assert provider.connect_calls == 3
    assert provider.reconnect_calls == 2
    assert not provider.reconnect_before_reopen
    assert not provider.watch_before_success
