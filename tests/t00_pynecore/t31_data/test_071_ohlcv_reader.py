"""
OHLCV v2 reader addressing, bisection and snapshot state.
"""
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pynecore.core.ohlcv import OHLCVReader, OHLCVWriter
from pynecore.types.ohlcv import OHLCV

from ._ohlcv_helpers import _header, _write_candles


@pytest.mark.parametrize(
    ("name", "period", "timestamps", "target_index"),
    [
        pytest.param(
            "dst",
            "1D",
            [0, 86_400_000, 169_200_000, 255_600_000],
            2,
            id="dst",
        ),
        pytest.param(
            "partial_close",
            "30",
            [0, 1_800_000, 2_700_000, 86_400_000],
            2,
            id="partial_close",
        ),
        pytest.param(
            "calendar_month",
            "1M",
            [
                int(datetime(2024, month, 1, tzinfo=UTC).timestamp() * 1000)
                for month in range(1, 5)
            ],
            2,
            id="calendar_month",
        ),
        pytest.param(
            "bist_half_slot",
            "60",
            [0, 3_600_000, 59_400_000, 63_000_000],
            2,
            id="bist_half_slot",
        ),
    ],
)
def __test_off_grid_addressing_uses_exact_timestamps__(
    tmp_path: Path,
    name: str,
    period: str,
    timestamps: list[int],
    target_index: int,
):
    """Bisect finds real bars across DST, partial, monthly, and half-slot gaps."""
    path = tmp_path / f"{name}.ohlcv"
    candles = [OHLCV(ts, 10.0 + index, 11.0 + index, 9.0 + index, 10.5 + index, 1.0)
               for index, ts in enumerate(timestamps)]
    _write_candles(path, candles, period)
    target = candles[target_index]

    with OHLCVReader(path) as reader:
        assert reader.get_positions(target.timestamp, target.timestamp) == (
            target_index,
            target_index + 1,
        )
        assert list(reader.read_from(target.timestamp, target.timestamp)) == [target]
        assert reader.read(target_index) == target


def __test_bisect_boundaries_on_irregular_series__(tmp_path: Path):
    """Inclusive bounds handle exact, between, outside, and reversed windows."""
    path = tmp_path / "bounds.ohlcv"
    candles = [
        OHLCV(1_000, 1.0, 2.0, 0.0, 1.5, 1.0),
        OHLCV(2_500, 2.0, 3.0, 1.0, 2.5, 1.0),
        OHLCV(10_000, 3.0, 4.0, 2.0, 3.5, 1.0),
    ]
    _write_candles(path, candles, "1S")

    with OHLCVReader(path) as reader:
        assert reader.get_positions(2_500, 2_500) == (1, 2)
        assert reader.get_positions(1_500, 9_000) == (1, 2)
        assert reader.get_positions(-1, 999) == (0, 0)
        assert reader.get_positions(10_001, 20_000) == (3, 3)
        assert reader.get_positions(9_000, 2_000) == (2, 2)
        assert reader.get_size(9_000, 2_000) == 0
        assert list(reader.read_from(9_000, 2_000)) == []
        assert list(reader.read_from(2_500)) == candles[1:]


def __test_single_record_bisect_needs_no_inferred_interval__(tmp_path: Path):
    """A one-record file supports timestamp addressing without a special case."""
    path = tmp_path / "single.ohlcv"
    candle = OHLCV(5_000, 1.0, 2.0, 0.0, 1.5, 1.0)
    _write_candles(path, [candle], "1M")

    with OHLCVReader(path) as reader:
        assert reader.get_positions() == (0, 1)
        assert reader.get_positions(5_000, 5_000) == (0, 1)
        assert reader.get_positions(4_999, 4_999) == (0, 0)
        assert reader.get_positions(5_001, 5_001) == (1, 1)
        assert list(reader.read_from(5_000)) == [candle]
        assert not reader.dense


def __test_empty_file_boundaries_and_datetimes__(tmp_path: Path):
    """An empty snapshot has stable zero bounds and no endpoint datetimes."""
    path = tmp_path / "empty.ohlcv"
    _write_candles(path, [], "01")

    with OHLCVReader(path) as reader:
        assert reader.period == "1"
        assert reader.size == 0
        assert reader.get_positions() == (0, 0)
        assert reader.get_positions(1, 2) == (0, 0)
        assert reader.get_size() == 0
        assert list(reader) == []
        assert list(reader.read_from(0)) == []
        assert reader.start_timestamp is None
        assert reader.end_timestamp is None
        with pytest.raises(AssertionError):
            _ = reader.start_datetime
        with pytest.raises(AssertionError):
            _ = reader.end_datetime


def __test_dense_flag_is_verified_from_all_boundaries__(tmp_path: Path):
    """DENSE becomes true only for a complete fixed grid and never recovers after a hole."""
    dense_path = tmp_path / "dense.ohlcv"
    dense = [
        OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0),
        OHLCV(60_000, 2.0, 3.0, 1.0, 2.5, 1.0),
        OHLCV(120_000, 3.0, 4.0, 2.0, 3.5, 1.0),
    ]
    _write_candles(dense_path, dense)
    assert _header(dense_path)[6] == 1
    with OHLCVReader(dense_path) as reader:
        assert reader.dense

    sparse_path = tmp_path / "sparse.ohlcv"
    sparse = dense[:2] + [
        OHLCV(180_000, 3.0, 4.0, 2.0, 3.5, 1.0),
        OHLCV(240_000, 4.0, 5.0, 3.0, 4.5, 1.0),
    ]
    _write_candles(sparse_path, sparse)
    assert _header(sparse_path)[6] == 0
    with OHLCVReader(sparse_path) as reader:
        assert not reader.dense

    monthly_path = tmp_path / "monthly.ohlcv"
    _write_candles(monthly_path, dense[:2], "1M")
    with OHLCVReader(monthly_path) as reader:
        assert not reader.dense


def __test_reader_snapshot_ignores_tail_and_later_growth__(tmp_path: Path):
    """An open reader maps only its original committed extent and never follows growth."""
    path = tmp_path / "snapshot.ohlcv"
    first = OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0)
    second = OHLCV(60_000, 2.0, 3.0, 1.0, 2.5, 2.0)
    _write_candles(path, [first])
    with path.open("ab") as file:
        file.write(b"ignored-tail")

    with OHLCVReader(path) as snapshot:
        assert snapshot.size == 1
        with OHLCVWriter(path, "1") as writer:
            writer.write(second)
        assert snapshot.size == 1
        assert list(snapshot) == [first]

    with OHLCVReader(path) as current:
        assert current.size == 2
        assert list(current) == [first, second]


def __test_read_error_priority_and_idempotent_reader_state__(tmp_path: Path):
    """Range checking precedes open-state checking and reader open/close are idempotent."""
    path = tmp_path / "reader_state.ohlcv"
    candle = OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0)
    _write_candles(path, [candle])
    reader = OHLCVReader(path)

    with pytest.raises(IndexError):
        reader.read(-1)
    with pytest.raises(IndexError):
        reader.read(1)
    reader.open()
    reader.close()
    with pytest.raises(RuntimeError, match="not open"):
        reader.read(0)
    assert reader.open() is reader
    assert reader.open() is reader
    assert reader.read(0) == candle
    reader.close()
    reader.close()


def __test_failed_reader_open_can_be_retried__(tmp_path: Path):
    """A validation failure closes the handle so the same reader can open a repaired file."""
    path = tmp_path / "retry.ohlcv"
    path.write_bytes(b"broken")
    reader = OHLCVReader(path)
    with pytest.raises(ValueError):
        reader.open()

    candle = OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0)
    _write_candles(path, [candle])
    assert reader.open() is reader
    assert reader.read(0) == candle
    reader.close()
