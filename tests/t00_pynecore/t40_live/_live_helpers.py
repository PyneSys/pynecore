"""
Shared mock provider and helpers of the live runner tests.
"""
import asyncio

from pynecore.core.live_runner import live_ohlcv_generator
from pynecore.core.script_runner import LIVE_TRANSITION
from pynecore.core.syminfo import SymInfo
from pynecore.types.ohlcv import OHLCV


def _make_ohlcv(timestamp: int, close: float = 100.0, is_closed: bool = True) -> OHLCV:
    return OHLCV(timestamp=timestamp, open=close, high=close + 1,
                 low=close - 1, close=close, volume=1000.0, is_closed=is_closed)


def _drain(provider, *args, **kwargs) -> tuple[list[OHLCV], list[OHLCV]]:
    """Consume the live iterator and split out the pre/post LIVE_TRANSITION halves.

    Returns ``(catchup_bars, live_bars)`` — the warmup catch-up batch
    (empty in tests where the producer hasn't queued anything by the
    time the consumer hits its first ``get_nowait``) and everything
    yielded after the in-band transition sentinel. Tests typically only
    care about ``live_bars``; the split makes the boundary explicit.
    """
    catchup: list[OHLCV] = []
    live: list[OHLCV] = []
    seen_transition = False
    for item in live_ohlcv_generator(provider, *args, **kwargs):
        if item is LIVE_TRANSITION:
            seen_transition = True
            continue
        if seen_transition:
            live.append(item)
        else:
            catchup.append(item)
    return catchup, live


class MockLiveProvider:
    """Mock LiveProviderPlugin for testing the bridge."""

    def __init__(self, bar_updates: list[OHLCV]):
        self._bar_updates = bar_updates
        self._index = 0
        self._connected = False
        self.reconnect_delay = 0.01
        self.max_reconnect_delay = 0.05
        self.feed_timeout_bars = 3

    async def connect(self):
        self._connected = True

    async def disconnect(self):
        self._connected = False

    @property
    def is_connected(self):
        return self._connected

    async def watch_ohlcv(self, symbol: str, timeframe: str) -> OHLCV:
        if self._index >= len(self._bar_updates):
            raise asyncio.CancelledError()

        bar = self._bar_updates[self._index]
        self._index += 1
        await asyncio.sleep(0.001)
        return bar

    def normalize_symbol(self, symbol: str) -> str:
        return symbol

    async def on_disconnect(self):
        pass

    async def on_reconnect(self):
        pass

    async def can_shutdown(self):
        return True


def _make_syminfo(opening_hours, timezone: str = "UTC"):
    """Build a minimal SymInfo with the given opening_hours + timezone.

    Only the fields read by ``live_ohlcv_generator``'s session gate are
    populated meaningfully; the rest get throw-away values.
    """
    return SymInfo(
        prefix="TEST",
        description="test",
        ticker="TEST",
        currency="USD",
        period="1",
        type="forex",
        mintick=0.0001,
        pricescale=10000,
        minmove=1,
        pointvalue=1.0,
        mincontract=1.0,
        opening_hours=opening_hours,
        session_starts=[],
        session_ends=[],
        timezone=timezone,
    )
