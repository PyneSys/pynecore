"""
Tests for the live runner async/sync bridge.
"""
import asyncio
import logging
import threading
import time

import pytest

from pynecore.core.live_runner import FeedStatus, live_ohlcv_generator, LiveBarStreamer
from pynecore.core.script_runner import LIVE_TRANSITION
from pynecore.types.ohlcv import OHLCV

from ._live_helpers import _drain, _make_ohlcv, MockLiveProvider


def __test_live_generator_yields_all_bar_updates__():
    """live_ohlcv_generator yields both intra-bar and closed bar updates after the transition"""
    updates = [
        _make_ohlcv(1000, is_closed=False, close=100.0),
        _make_ohlcv(1000, is_closed=True, close=101.0),
        _make_ohlcv(2000, is_closed=False, close=102.0),
        _make_ohlcv(2000, is_closed=True, close=103.0),
    ]

    provider = MockLiveProvider(updates)
    _, bars = _drain(provider, "BTC/USDT", "1D")

    assert len(bars) == 4
    assert not bars[0].is_closed
    assert bars[0].close == 100.0
    assert bars[1].is_closed
    assert bars[1].close == 101.0
    assert not bars[2].is_closed
    assert bars[3].is_closed


def __test_live_generator_filters_old_bars__():
    """live_ohlcv_generator skips bars strictly older than last_historical_timestamp.

    A bar at exactly ``last_historical_timestamp`` MUST pass through —
    that's the close of the still-open last-warmup bar (e.g.
    Capital.com's REST history includes the currently-forming bar, and
    the WS push for its close has the same timestamp). The script_runner
    live loop recognises the same-timestamp first live update as a
    continuation of the last warmup bar.
    """
    updates = [
        _make_ohlcv(1000, is_closed=True, close=100.0),
        _make_ohlcv(2000, is_closed=True, close=200.0),
        _make_ohlcv(3000, is_closed=True, close=300.0),
    ]

    provider = MockLiveProvider(updates)
    _, bars = _drain(provider, "BTC/USDT", "1D",
                     last_historical_timestamp=2000)

    assert len(bars) == 2
    assert bars[0].timestamp == 2000
    assert bars[0].close == 200.0
    assert bars[1].timestamp == 3000
    assert bars[1].close == 300.0


def __test_live_generator_yields_ohlcv_objects__():
    """live_ohlcv_generator yields OHLCV objects directly"""
    updates = [
        _make_ohlcv(1000, is_closed=True),
    ]

    provider = MockLiveProvider(updates)
    _, bars = _drain(provider, "BTC/USDT", "1D")

    assert len(bars) == 1
    assert isinstance(bars[0], OHLCV)
    assert bars[0].is_closed is True


def __test_live_generator_connects_and_disconnects__():
    """live_ohlcv_generator calls connect on start and disconnect on finish"""
    updates = [
        _make_ohlcv(1000, is_closed=True),
    ]

    provider = MockLiveProvider(updates)
    list(live_ohlcv_generator(provider, "BTC/USDT", "1D"))

    assert not provider.is_connected


def __test_live_generator_propagates_interrupt_after_teardown__():
    """An interrupt landing inside the iterator tears down AND propagates.

    A signalled stop (Ctrl-C / SIGTERM translated to KeyboardInterrupt) must
    reach the CLI so the run is reported as interrupted; the live lab saw
    five bots stopped by one signal all logged as ``completed`` because the
    iterator swallowed it."""
    provider = MockLiveProvider([_make_ohlcv(1000, is_closed=True)])
    gen = live_ohlcv_generator(provider, "BTC/USDT", "1D")
    next(gen)
    assert provider.is_connected
    with pytest.raises(KeyboardInterrupt):
        gen.throw(KeyboardInterrupt)
    assert not provider.is_connected


def __test_live_generator_runs_on_interrupt_before_the_teardown__():
    """An interrupt in the iterator runs ``on_interrupt`` before the provider teardown.

    An interrupt landing inside the iterator runs ``on_interrupt`` while the provider is
    still connected, then tears down and propagates.

    Broker mode settles its in-flight fills in the hook; with a provider that is
    also the broker the fills and the protective follow-up writes travel on the
    connection the teardown closes (measured live: ctrader cycle 335, the
    rotation stop left a filled entry without its exit)."""
    provider = MockLiveProvider([_make_ohlcv(1000, is_closed=True)])
    connected_at_hook: list[bool] = []
    gen = live_ohlcv_generator(
        provider, "BTC/USDT", "1D",
        on_interrupt=lambda: connected_at_hook.append(provider.is_connected),
    )
    next(gen)
    with pytest.raises(KeyboardInterrupt):
        gen.throw(KeyboardInterrupt)
    assert connected_at_hook == [True]
    assert not provider.is_connected


def __test_live_generator_empty_stream__():
    """live_ohlcv_generator emits LIVE_TRANSITION even for an empty stream"""
    provider = MockLiveProvider([])
    items = list(live_ohlcv_generator(provider, "BTC/USDT", "1D"))
    assert items == [LIVE_TRANSITION]


def __test_live_generator_emits_transition_sentinel__():
    """live_ohlcv_generator yields one LIVE_TRANSITION sentinel between catch-up and live."""
    updates = [_make_ohlcv(1000, is_closed=True), _make_ohlcv(2000, is_closed=True)]
    provider = MockLiveProvider(updates)

    items = list(live_ohlcv_generator(provider, "BTC/USDT", "1D"))
    transitions = [i for i, x in enumerate(items) if x is LIVE_TRANSITION]
    assert len(transitions) == 1, f"expected exactly one LIVE_TRANSITION, got {len(transitions)}"


class _QuietAfterFirstBar(MockLiveProvider):
    """Delivers one bar, then waits for data that never comes."""

    async def watch_ohlcv(self, symbol: str, timeframe: str) -> OHLCV:
        if self._index == 0:
            self._index += 1
            return self._bar_updates[0]
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


def __test_live_stop_ends_a_waiting_stream__():
    """A stop set from another thread ends the iterator blocked on a silent feed"""
    from pynecore.core.live_runner import LiveStop

    stop = LiveStop()
    statuses: list[FeedStatus] = []
    # The current day's bar: no idle bar is due before the stop
    day_ms = 86_400_000
    today = int(time.time() * 1000) // day_ms * day_ms
    provider = _QuietAfterFirstBar([_make_ohlcv(today, is_closed=True)])
    stream = live_ohlcv_generator(provider, "BTC/USDT", "1D", on_feed_status=statuses.append,
                                  stop=stop, shutdown_timeout=5.0)
    items = []
    for item in stream:
        items.append(item)
        if item is not LIVE_TRANSITION:
            # The bar lands before or after the transition, depending on the race
            # between the provider thread and the first pull
            break
    timer = threading.Timer(0.1, stop.set)
    timer.start()
    started = time.monotonic()
    items.extend(stream)
    timer.join()

    assert time.monotonic() - started < 5.0
    assert LIVE_TRANSITION in items
    assert [b.timestamp for b in items if b is not LIVE_TRANSITION] == [today]
    assert not provider.is_connected
    assert statuses[-1].state == 'stopped'


def __test_live_stop_set_before_the_first_pull__():
    """A stop requested before the consumer starts yields nothing"""
    from pynecore.core.live_runner import LiveStop

    stop = LiveStop()
    stop.set()
    provider = MockLiveProvider([_make_ohlcv(1000, is_closed=True)])
    assert list(live_ohlcv_generator(provider, "BTC/USDT", "1D", stop=stop)) == []
    assert not provider.is_connected


# --- Queue overflow tests ---

class FloodProvider(MockLiveProvider):
    """Provider that generates a burst of intra-bar updates, then closed bars."""

    def __init__(self, intra_bar_count: int, closed_bars: list[OHLCV]):
        all_updates: list[OHLCV] = []
        # Generate many intra-bar updates (same timestamp, is_closed=False)
        for i in range(intra_bar_count):
            all_updates.append(_make_ohlcv(1000, is_closed=False, close=100.0 + i * 0.01))
        # Then the actual closed bars
        all_updates.extend(closed_bars)
        super().__init__(all_updates)


def __test_queue_overflow_preserves_closed_bars__():
    """When queue is full, intra-bar updates may be dropped but closed bars are never lost"""
    closed_bars = [
        _make_ohlcv(1000, is_closed=True, close=150.0),
        _make_ohlcv(2000, is_closed=True, close=250.0),
    ]

    # 200 intra-bar updates will overflow the 100-item queue
    provider = FloodProvider(intra_bar_count=200, closed_bars=closed_bars)
    _, bars = _drain(provider, "BTC/USDT", "1D")

    # All closed bars must be present
    closed_received = [b for b in bars if b.is_closed]
    assert len(closed_received) == 2
    assert closed_received[0].close == 150.0
    assert closed_received[1].close == 250.0


class _BurstProvider(MockLiveProvider):
    """Delivers every bar at once and flags when the stream is exhausted."""

    def __init__(self, bar_updates: list[OHLCV]):
        super().__init__(bar_updates)
        self.delivered = threading.Event()

    async def watch_ohlcv(self, symbol: str, timeframe: str) -> OHLCV:
        if self._index >= len(self._bar_updates):
            self.delivered.set()
            raise asyncio.CancelledError()
        bar = self._bar_updates[self._index]
        self._index += 1
        return bar


def _drain_with_stalled_consumer(provider: _BurstProvider) -> list:
    """Hold the consumer after its first item until the producer queued every bar."""
    gen = live_ohlcv_generator(provider, "BTC/USDT", "1")
    items = [next(gen)]
    assert provider.delivered.wait(10.0)
    items.extend(gen)
    return [item for item in items if item is not LIVE_TRANSITION]


def _backpressure_warnings(caplog) -> list:
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING and 'bar_queue backpressure' in r.getMessage()]


def __test_bar_queue_backpressure_is_reported_once_per_episode__(caplog):
    """A consumer that falls behind live bars is reported once, not per bar."""
    caplog.set_level(logging.INFO)
    now_ms = int(time.time() * 1000)
    bars = [_make_ohlcv(now_ms + i * 60_000) for i in range(120)]
    received = _drain_with_stalled_consumer(_BurstProvider(bars))
    assert len(received) == 120
    assert len(_backpressure_warnings(caplog)) == 1


def __test_bar_queue_catch_up_burst_is_not_backpressure__(caplog):
    """Bars re-delivered after an outage queue up in one burst: no lag warning."""
    caplog.set_level(logging.INFO)
    start_ms = int(time.time() * 1000) - 3 * 3600 * 1000
    bars = [_make_ohlcv(start_ms + i * 60_000) for i in range(120)]
    received = _drain_with_stalled_consumer(_BurstProvider(bars))
    assert len(received) == 120
    assert _backpressure_warnings(caplog) == []


# --- normalize_symbol tests ---

class NormalizingProvider(MockLiveProvider):
    """Provider that tracks which symbol was passed to watch_ohlcv."""

    def __init__(self, bar_updates: list[OHLCV]):
        super().__init__(bar_updates)
        self.received_symbols: list[str] = []

    def normalize_symbol(self, symbol: str) -> str:
        # Strip "exchange:" prefix
        if ':' in symbol:
            return symbol.split(':', 1)[1]
        return symbol

    async def watch_ohlcv(self, symbol: str, timeframe: str) -> OHLCV:
        self.received_symbols.append(symbol)
        return await super().watch_ohlcv(symbol, timeframe)


def __test_normalize_symbol_applied_to_watch_ohlcv__():
    """Framework calls normalize_symbol() before passing symbol to watch_ohlcv"""
    updates = [_make_ohlcv(1000, is_closed=True)]
    provider = NormalizingProvider(updates)

    list(live_ohlcv_generator(provider, "binance:BTC/USDT", "1D"))

    assert all(s == "BTC/USDT" for s in provider.received_symbols)


def _drain_streamer(bars) -> LiveBarStreamer:
    """Drive a LiveBarStreamer's drain loop synchronously over a fixed bar list.

    Injects ``bars`` as the generator and calls ``_drain`` directly (no thread),
    so the queue and developing slot reflect the full sequence deterministically.
    The provider is never used here (``_gen`` is overridden), so an idle mock
    satisfies the constructor's type.
    """
    streamer = LiveBarStreamer(provider=MockLiveProvider([]), symbol="X", timeframe="3")
    streamer._gen = (_b for _b in bars)
    streamer._drain()
    return streamer


def __test_streamer_exposes_developing_bar__():
    """Forming bars feed the developing slot; closed bars go to the queue."""
    bars = [
        _make_ohlcv(0, close=100.0, is_closed=False),    # forming intrabar 0
        _make_ohlcv(0, close=101.0, is_closed=False),    # forming update
        _make_ohlcv(0, close=101.0, is_closed=True),     # intrabar 0 closes
        _make_ohlcv(180, close=102.0, is_closed=False),  # forming intrabar 1
    ]
    streamer = _drain_streamer(bars)

    closed = streamer.pop_new_closed_bars()
    assert len(closed) == 1
    assert closed[0].timestamp == 0 and closed[0].is_closed

    dev = streamer.peek_developing_bar()
    assert dev is not None
    assert dev.timestamp == 180 and not dev.is_closed
    assert dev.close == 102.0


def __test_streamer_clears_developing_on_close__():
    """A close supersedes the forming slot — peek returns None afterwards."""
    bars = [
        _make_ohlcv(0, close=100.0, is_closed=False),
        _make_ohlcv(0, close=100.5, is_closed=False),
        _make_ohlcv(0, close=100.5, is_closed=True),
    ]
    streamer = _drain_streamer(bars)

    assert streamer.peek_developing_bar() is None
    assert len(streamer.pop_new_closed_bars()) == 1


def __test_streamer_developing_peek_does_not_consume__():
    """peek_developing_bar is idempotent — repeated reads return the same bar."""
    bars = [_make_ohlcv(60, close=50.0, is_closed=False)]
    streamer = _drain_streamer(bars)

    first = streamer.peek_developing_bar()
    second = streamer.peek_developing_bar()
    assert first is not None and second is not None
    assert first.timestamp == second.timestamp == 60
    assert streamer.pop_new_closed_bars() == []
