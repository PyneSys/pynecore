"""
Live runner startup-gap backfill and the shared history/socket cursor.
"""
import asyncio
import threading
import time

import pytest

from pynecore.core.live_runner import ClosedBarBackfill, live_ohlcv_generator
from pynecore.core.script_runner import LIVE_TRANSITION
from pynecore.types.ohlcv import OHLCV

from ._live_helpers import _drain, _make_ohlcv, MockLiveProvider


class _BackfillProvider(MockLiveProvider):
    """Provider that reports the bars which closed while it was subscribing."""

    def __init__(self, bar_updates: list[OHLCV], recovered: list[OHLCV],
                 failure: Exception | None = None):
        super().__init__(bar_updates)
        self._recovered = recovered
        self._failure = failure
        self.backfill_calls: list[tuple[str, str, int]] = []

    async def backfill_closed_bars(self, symbol: str, timeframe: str,
                                   since_ms: int) -> list[OHLCV]:
        self.backfill_calls.append((symbol, timeframe, since_ms))
        if self._failure is not None:
            raise self._failure
        return self._recovered


def __test_startup_gap_bars_are_spliced_before_the_live_stream__():
    """Bars that closed during subscribe reach the script, in order, once.

    The warmup download ends at ``last_historical_timestamp`` and the stream
    starts from whenever the subscription came up; without this recovery the
    bars in between are lost to both.
    """
    recovered = [_make_ohlcv(2000, close=200.0), _make_ohlcv(3000, close=300.0)]
    provider = _BackfillProvider([_make_ohlcv(4000, close=400.0)], recovered)

    catchup, live = _drain(provider, "BTC/USDT", "1D",
                           last_historical_timestamp=1000)

    assert [bar.timestamp for bar in catchup + live] == [2000, 3000, 4000]
    # One startup query; the later ones ask for the overdue slots after the cursor
    assert provider.backfill_calls[0] == ("BTC/USDT", "1D", 1000)
    assert all(since >= 3000 for _, _, since in provider.backfill_calls[1:])


def __test_startup_gap_drops_stale_and_unclosed_recovered_bars__():
    """A provider may over-answer; only genuinely new closed bars are accepted."""
    recovered = [
        _make_ohlcv(500, close=50.0),                    # older than the warmup
        _make_ohlcv(1000, close=100.0),                  # the warmup's own bar
        _make_ohlcv(2000, close=200.0, is_closed=False),  # still forming
        _make_ohlcv(3000, close=300.0),                  # the only real gap bar
    ]
    provider = _BackfillProvider([_make_ohlcv(4000, close=400.0)], recovered)

    catchup, live = _drain(provider, "BTC/USDT", "1D",
                           last_historical_timestamp=1000)

    assert [bar.timestamp for bar in catchup + live] == [3000, 4000]


class _FlakyBackfillProvider(_BackfillProvider):
    """Provider whose history query fails a number of times before it answers."""

    def __init__(self, bar_updates: list[OHLCV], recovered: list[OHLCV], failing_calls: int):
        super().__init__(bar_updates, recovered, failure=RuntimeError("history down"))
        self._failing_calls = failing_calls

    async def backfill_closed_bars(self, symbol: str, timeframe: str,
                                   since_ms: int) -> list[OHLCV]:
        if len(self.backfill_calls) >= self._failing_calls:
            self._failure = None
        return await super().backfill_closed_bars(symbol, timeframe, since_ms)


def __test_startup_gap_failure_is_retried_before_the_live_stream__():
    """A failed history query is retried; no live bar goes on over the unanswered gap"""
    provider = _FlakyBackfillProvider(
        [_make_ohlcv(4000, close=400.0)], [_make_ohlcv(2000, close=200.0)], failing_calls=2,
    )

    catchup, live = _drain(provider, "BTC/USDT", "1D",
                           last_historical_timestamp=1000)

    assert [bar.timestamp for bar in catchup + live] == [2000, 4000]
    # Three startup queries; the later ones ask for the overdue slots after the cursor
    assert provider.backfill_calls[:3] == [("BTC/USDT", "1D", 1000)] * 3
    assert all(since >= 2000 for _, _, since in provider.backfill_calls[3:])


def __test_startup_gap_skipped_when_no_full_bar_could_have_closed__():
    """No query is made when the warmup already reaches the current bar."""
    now_ms = int(time.time() * 1000)
    provider = _BackfillProvider([_make_ohlcv(now_ms + 60_000, close=400.0)], [])

    _drain(provider, "BTC/USDT", "1D", last_historical_timestamp=now_ms)

    assert provider.backfill_calls == []


class _StalledBackfillProvider(_BackfillProvider):
    """Provider whose startup history query never answers."""

    def __init__(self, bar_updates: list[OHLCV]):
        super().__init__(bar_updates, [])
        self.backfill_started = threading.Event()

    async def backfill_closed_bars(self, symbol: str, timeframe: str,
                                   since_ms: int) -> list[OHLCV]:
        await super().backfill_closed_bars(symbol, timeframe, since_ms)
        self.backfill_started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


def __test_live_stop_abandons_a_stalled_startup_backfill__():
    """A stop during a pending startup history query disconnects at once"""
    from pynecore.core.live_runner import LiveStop

    stop = LiveStop()
    provider = _StalledBackfillProvider([_make_ohlcv(4000, close=400.0)])
    stream = live_ohlcv_generator(provider, "BTC/USDT", "1D", last_historical_timestamp=1000,
                                  stop=stop, shutdown_timeout=5.0)

    def _stop_once_backfill_runs() -> None:
        provider.backfill_started.wait(timeout=5.0)
        stop.set()

    stopper = threading.Thread(target=_stop_once_backfill_runs)
    stopper.start()
    started = time.monotonic()
    items = list(stream)
    stopper.join()

    assert provider.backfill_calls == [("BTC/USDT", "1D", 1000)]
    assert time.monotonic() - started < 5.0
    assert [item for item in items if item is not LIVE_TRANSITION] == []
    assert not provider.is_connected


# --- One closed-bar cursor for history and socket bars ---------------------

def _splice_slots() -> tuple[int, int, int, int]:
    """Four consecutive one-minute slots, the third of them forming now.

    Taken when the test starts, so the slot the stream awaits is not overdue while
    the test runs: the missed-close probe and the boundary watchdog stay out of the
    picture.
    """
    minute = (int(time.time() * 1000) // 60_000) * 60_000
    s0, s1, s2, s3 = (minute - 120_000 + i * 60_000 for i in range(4))
    return s0, s1, s2, s3


class _SplicedVenue(MockLiveProvider):
    """A venue whose socket and history the test drives one event at a time.

    :meth:`push_and_settle` returns once the stream has processed the pushed bar
    (it is waiting for the next one); with ``hold_history`` the history query
    answers only when :meth:`release_history` is called.
    """

    def __init__(self, answer: list[OHLCV], *, hold_history: bool = False):
        super().__init__([])
        self.feed_timeout_bars = None
        self.answer = answer
        self.history_calls: list[int] = []
        self.history_called = threading.Event()
        self._hold_history = hold_history
        self._gate: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._socket: asyncio.Queue | None = None
        self._cond = threading.Condition()
        self._delivered = 0
        self._waiting_after = -1

    async def connect(self):
        self._loop = asyncio.get_running_loop()
        self._socket = asyncio.Queue()
        self._gate = asyncio.Event()
        self._connected = True

    async def watch_ohlcv(self, symbol: str, timeframe: str) -> OHLCV:
        assert self._socket is not None
        with self._cond:
            self._waiting_after = self._delivered
            self._cond.notify_all()
        bar = await self._socket.get()
        with self._cond:
            self._delivered += 1
        return bar

    async def backfill_closed_bars(self, _symbol: str, _timeframe: str,
                                   since_ms: int) -> list[OHLCV]:
        self.history_calls.append(since_ms)
        self.history_called.set()
        if self._hold_history:
            assert self._gate is not None
            await self._gate.wait()
        return list(self.answer)

    def push(self, bar: OHLCV) -> None:
        assert self._loop is not None and self._socket is not None
        self._loop.call_soon_threadsafe(self._socket.put_nowait, bar)

    def push_and_settle(self, bar: OHLCV) -> None:
        with self._cond:
            expected = self._delivered + 1
        self.push(bar)
        with self._cond:
            assert self._cond.wait_for(lambda: self._waiting_after >= expected, timeout=5.0)

    def release_history(self) -> None:
        assert self._loop is not None and self._gate is not None
        self._loop.call_soon_threadsafe(self._gate.set)


def _closed_until(stream, end_ts: int) -> list[OHLCV]:
    """The closed bars a stream yields up to and including the one opening at ``end_ts``"""
    closed: list[OHLCV] = []
    for item in stream:
        if item is LIVE_TRANSITION or not item.is_closed:
            continue
        closed.append(item)
        if item.timestamp == end_ts:
            break
    stream.close()
    return closed


# History answers and expected closes as (slot index in ``_splice_slots``, close)
_REST_BOTH = [(1, 901.0), (2, 902.0)]
_REST_LATER = [(2, 902.0)]


def _slot_bars(slots: tuple[int, ...], closes: list[tuple[int, float]]) -> list[OHLCV]:
    """Closed bars of the indexed slots"""
    return [_make_ohlcv(slots[index], close=close) for index, close in closes]


def _slot_keys(slots: tuple[int, ...], closes: list[tuple[int, float]]) -> list[tuple[int, float]]:
    """Timestamp and close of the indexed slots"""
    return [(slots[index], close) for index, close in closes]


@pytest.mark.parametrize("order, answer, expected", [
    # The history answers first: its bars are the slots' closes
    pytest.param(("rest", "s1", "s2"), _REST_BOTH, [(1, 901.0), (2, 902.0)],
                 id="history_first"),
    pytest.param(("s1", "rest", "s2"), _REST_BOTH, [(1, 101.0), (2, 902.0)],
                 id="history_between"),
    pytest.param(("s1", "s2", "rest"), _REST_BOTH, [(1, 101.0), (2, 102.0)],
                 id="history_last"),
    # The history skips S1: once S2 is handed on, S1 can no longer follow it
    pytest.param(("rest", "s1", "s2"), _REST_LATER, [(2, 902.0)],
                 id="history_without_s1_first"),
    pytest.param(("s1", "rest", "s2"), _REST_LATER, [(1, 101.0), (2, 902.0)],
                 id="history_without_s1_between"),
    pytest.param(("s1", "s2", "rest"), _REST_LATER, [(1, 101.0), (2, 102.0)],
                 id="history_without_s1_last"),
])
def __test_requested_fill_and_socket_share_one_cursor__(order, answer, expected):
    """A requested history fill and the socket's closes, in every arrival order

    The consumer gets strictly ascending closes, each slot once; whichever close
    of a slot arrives first is the one handed on.
    """
    s0, s1, s2, s3 = slots = _splice_slots()
    provider = _SplicedVenue(_slot_bars(slots, answer))
    backfill = ClosedBarBackfill()
    stream = live_ohlcv_generator(provider, "BTC/USDT", "1", backfill=backfill)
    socket_bars = {"s1": _make_ohlcv(s1, close=101.0), "s2": _make_ohlcv(s2, close=102.0)}
    for event in order:
        if event == "rest":
            fill = backfill.request(s0)
            assert fill is not None
            fill.result(timeout=5.0)
        else:
            provider.push_and_settle(socket_bars[event])
    provider.push(_make_ohlcv(s3, close=103.0))

    closed = _closed_until(stream, s3)

    stamps = [bar.timestamp for bar in closed]
    assert stamps == sorted(set(stamps)), "out of order or duplicated"
    assert [(bar.timestamp, bar.close) for bar in closed] == (
        _slot_keys(slots, expected) + [(s3, 103.0)])
    assert backfill.request(s0) is None, "the fill outlived its stream"


def __test_requested_fill_starts_after_the_stream_cursor__():
    """The query asks after the newest close the stream already handed on"""
    s0, s1, s2, _s3 = _splice_slots()
    provider = _SplicedVenue([])
    backfill = ClosedBarBackfill()
    stream = live_ohlcv_generator(provider, "BTC/USDT", "1", backfill=backfill)
    provider.push_and_settle(_make_ohlcv(s1, close=101.0))
    fill = backfill.request(s0)
    assert fill is not None and fill.result(timeout=5.0) == 0
    provider.push(_make_ohlcv(s2, close=102.0))
    _closed_until(stream, s2)
    assert provider.history_calls == [s1]


@pytest.mark.parametrize("socket_during_query", [True, False])
@pytest.mark.parametrize("answer, expected", [
    pytest.param(_REST_BOTH, [(1, 901.0), (2, 902.0)], id="history_has_both_slots"),
    pytest.param([(1, 901.0)], [(1, 901.0), (2, 102.0)], id="history_has_first_slot_only"),
])
def __test_startup_gap_and_socket_share_one_cursor__(socket_during_query, answer, expected):
    """The startup gap fill with socket closes of the same slots, early or late

    Socket bars that arrive while the startup query runs wait in the socket until
    the fill is spliced; either way each slot reaches the consumer once, in order.
    """
    s0, s1, s2, s3 = slots = _splice_slots()
    provider = _SplicedVenue(_slot_bars(slots, answer), hold_history=True)
    stream = live_ohlcv_generator(provider, "BTC/USDT", "1", last_historical_timestamp=s0 - 60_000)
    assert provider.history_called.wait(5.0)
    socket_bars = [_make_ohlcv(s1, close=101.0), _make_ohlcv(s2, close=102.0)]
    if socket_during_query:
        for bar in socket_bars:
            provider.push(bar)
        provider.release_history()
    else:
        provider.release_history()
        for bar in socket_bars:
            provider.push_and_settle(bar)
    provider.push(_make_ohlcv(s3, close=103.0))

    closed = _closed_until(stream, s3)

    stamps = [bar.timestamp for bar in closed]
    assert stamps == sorted(set(stamps)), "out of order or duplicated"
    assert [(bar.timestamp, bar.close) for bar in closed] == (
        _slot_keys(slots, expected) + [(s3, 103.0)])
    assert provider.history_calls == [s0 - 60_000]


def __test_late_ticks_of_a_history_settled_slot_are_dropped__():
    """A forming tick of a slot the history already closed never reaches the consumer"""
    s0, s1, s2, _s3 = _splice_slots()
    provider = _SplicedVenue([_make_ohlcv(s1, close=901.0)])
    backfill = ClosedBarBackfill()
    stream = live_ohlcv_generator(provider, "BTC/USDT", "1", backfill=backfill)
    fill = backfill.request(s0)
    assert fill is not None and fill.result(timeout=5.0) == 1

    # The fill queues its bar before its count resolves, so the consumer drains it as
    # catch-up and reaches the transition before any tick is pushed. A forming update
    # still queued at the transition is dropped by that catch-up drain: it would hide
    # the forming tick of s2, and drop the late tick of s1 in place of the stream.
    seen: list[tuple[int, bool]] = []
    for item in stream:
        if item is LIVE_TRANSITION:
            break
        seen.append((item.timestamp, item.is_closed))

    provider.push(_make_ohlcv(s1, close=950.0, is_closed=False))
    provider.push(_make_ohlcv(s2, close=102.0, is_closed=False))
    provider.push(_make_ohlcv(s2, close=102.0))
    for item in stream:
        seen.append((item.timestamp, item.is_closed))
        if item.timestamp == s2 and item.is_closed:
            break
    stream.close()

    assert seen == [(s1, True), (s2, False), (s2, True)]
