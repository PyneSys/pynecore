"""
Shared OHLCV v2 file builders and assertions of the OHLCV storage tests.
"""
import struct
from pathlib import Path

from pynecore.core.ohlcv import OHLCVWriter
from pynecore.types.ohlcv import OHLCV

_MAGIC = b"\x89PYN\r\n\x1a\n"
_HEADER = struct.Struct("<8sHHIIHHQqqIB3xII")
_DESCRIPTOR = struct.Struct("<BBBxH18s")
_HEADER_SIZE = 64 + 6 * 24


def _write_candles(
    path: Path,
    candles: list[OHLCV],
    period: str = "1",
    *,
    minmove: int | None = None,
    pricescale: int | None = None,
) -> None:
    with OHLCVWriter(
        path, period, minmove=minmove, pricescale=pricescale, truncate=True
    ) as writer:
        for candle in candles:
            writer.write(candle)


def _header(
    path: Path,
) -> tuple[bytes, int, int, int, int, int, int, int, int, int, int, int, int, int]:
    return _HEADER.unpack(path.read_bytes()[:64])


def _record_size(path: Path) -> int:
    return _header(path)[4]


def _assert_candle_close(actual: OHLCV, expected: OHLCV, mintick: float) -> None:
    assert actual.timestamp == expected.timestamp
    assert actual.open == expected.open
    assert actual.volume == expected.volume
    for actual_price, expected_price in zip(actual[2:5], expected[2:5], strict=True):
        assert abs(actual_price - expected_price) < mintick / 2


def _mutate(path: Path, offset: int, replacement: bytes) -> None:
    data = bytearray(path.read_bytes())
    data[offset : offset + len(replacement)] = replacement
    path.write_bytes(data)
