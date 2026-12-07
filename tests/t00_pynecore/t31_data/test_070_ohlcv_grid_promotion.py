"""
OHLCV v2 tick-grid stamping and price-column promotion.
"""
import math
from pathlib import Path

import pytest

import pynecore.core.ohlcv as ohlcv
from pynecore.core.ohlcv import OHLCVReader, OHLCVWriter
from pynecore.types.ohlcv import OHLCV

from ._ohlcv_helpers import (_assert_candle_close, _DESCRIPTOR, _header, _HEADER_SIZE, _record_size,
                             _write_candles)


def __test_grid_stamp_snaps_delta_prices_to_full_precision__(tmp_path: Path):
    """A header tick grid restores on-grid f32-delta prices exactly; off-grid stays put."""
    candles = [
        OHLCV(1_735_689_600_000, 65_400.0, 65_412.34, 65_399.99, 65_401.01, 1.0),
        OHLCV(1_735_689_660_000, 65_401.0, 65_402.5, 65_398.765432, 65_400.01, 1.0),
    ]
    gridded = tmp_path / "gridded.ohlcv"
    _write_candles(gridded, candles, minmove=1, pricescale=100)
    assert _header(gridded)[12:14] == (1, 100)
    with OHLCVReader(gridded) as reader:
        assert reader.minmove == 1
        assert reader.pricescale == 100
        first = reader.read(0)
        assert (first.high, first.low, first.close) == (65_412.34, 65_399.99, 65_401.01)
        second = reader.read(1)
        # An off-grid price (split-adjusted style) must not be pulled onto the grid.
        assert abs(second.low - 65_398.765432) < 0.001
        assert abs(second.low - 65_398.77) > 0.004
        assert second.close == 65_400.01

    plain = tmp_path / "plain.ohlcv"
    _write_candles(plain, candles[:1])
    with OHLCVReader(plain) as reader:
        assert reader.minmove is None
        assert reader.pricescale is None
        # Without a declared grid the f32 delta noise stays visible.
        assert reader.read(0).low != 65_399.99


def __test_grid_stamp_snaps_the_base_price_too__(tmp_path: Path):
    """A base one f64 ulp off the grid snaps like the deltas, so the bar stays valid.

    A feed can answer the four prices from four separate requests and hand back an
    ``open`` one ulp above a ``high`` the bar actually opened at. The delta-decoded
    high/low/close land on the grid; an unsnapped base then reads back ABOVE its own
    high and the file no longer round-trips through the writer's OHLC check.
    """
    off_grid_open = 39.796440000000004  # one f64 ulp above the 1e-5 grid point
    candle = OHLCV(1_751_308_200_000, off_grid_open, off_grid_open,
                   39.7875, 39.79071, 44.0)
    path = tmp_path / "base_snap.ohlcv"
    _write_candles(path, [candle], minmove=1, pricescale=100_000)
    with OHLCVReader(path) as reader:
        stored = reader.read(0)
    assert stored.open == 39.79644
    assert stored.high == 39.79644
    assert stored.high >= max(stored.open, stored.close)
    assert stored.low <= min(stored.open, stored.close)
    # The read-back bar must be writable again — the writer validates the relation.
    _write_candles(tmp_path / "rewritten.ohlcv", [stored], minmove=1, pricescale=100_000)


def __test_grid_stamp_leaves_a_genuinely_off_grid_base_alone__(tmp_path: Path):
    """Only f64 dust snaps: a split-adjusted base keeps its own value."""
    adjusted_open = 74.53253179
    candle = OHLCV(1_751_308_200_000, adjusted_open, 74.6, 74.4, 74.5, 1.0)
    path = tmp_path / "adjusted_base.ohlcv"
    _write_candles(path, [candle], minmove=1, pricescale=100)
    with OHLCVReader(path) as reader:
        assert reader.read(0).open == adjusted_open


def __test_grid_finer_than_the_price_spacing_never_moves_it__(tmp_path: Path):
    """A price whose f64 spacing exceeds the tick reads back as the feed's own double."""
    # GLASSNODE:BTC_MARKETCAP on its 0.0001 tick: one f64 ulp there is 0.000244, so
    # the double already is the nearest grid point; snapping it moved .5586 to .5583.
    flat = 1917673027873.5586
    candles = [
        OHLCV(1_735_776_000_000, flat, flat, flat, flat, math.nan),
        OHLCV(1_735_862_400_000, 1942612673779.0698, 1942612673901.4126,
              1942612673650.0503, 1942612673779.0698, math.nan),
    ]
    path = tmp_path / "huge_values.ohlcv"
    _write_candles(path, candles, minmove=1, pricescale=10_000)
    with OHLCVReader(path) as reader:
        for index, candle in enumerate(candles):
            stored = reader.read(index)
            assert (stored.open, stored.high, stored.low, stored.close) == (
                candle.open, candle.high, candle.low, candle.close)


def __test_set_tick_info_stamps_header_and_append_adopts_it__(tmp_path: Path):
    """A late grid declaration re-stamps the open file and survives grid-less reopens."""
    path = tmp_path / "late_grid.ohlcv"
    with OHLCVWriter(path, "1", truncate=True) as writer:
        writer.write(OHLCV(0, 65_400.0, 65_412.34, 65_399.99, 65_401.01, 1.0))
        assert writer.minmove is None and writer.pricescale is None
        writer.set_tick_info(1, 100)
        writer.set_tick_info(None, None)
    assert _header(path)[12:14] == (1, 100)
    with OHLCVReader(path) as reader:
        assert reader.read(0).low == 65_399.99

    with OHLCVWriter(path, "1") as writer:
        assert writer.minmove == 1
        assert writer.pricescale == 100
        writer.write(OHLCV(60_000, 65_401.0, 65_402.02, 65_400.0, 65_401.5, 1.0))
    assert _header(path)[12:14] == (1, 100)


def __test_f64_fallback_and_default_no_mintick_guard__(tmp_path: Path):
    """Economics-scale prices promote only when a mintick requests resolution checking."""
    candle = OHLCV(
        1_735_689_600_000,
        5_000_000_000_000.0,
        5_001_000_000_000.0,
        4_999_000_000_000.0,
        5_000_500_000_000.0,
        1.0,
    )
    promoted_path = tmp_path / "promoted.ohlcv"
    _write_candles(promoted_path, [candle], "1D", minmove=1, pricescale=100)
    assert _record_size(promoted_path) == 48
    descriptors = [
        _DESCRIPTOR.unpack_from(promoted_path.read_bytes(), 64 + index * 24)
        for index in range(6)
    ]
    assert [(dtype, base, offset) for _, dtype, base, offset, _ in descriptors] == [
        (2, 255, 0),
        (6, 255, 8),
        (6, 255, 16),
        (6, 255, 24),
        (6, 255, 32),
        (6, 255, 40),
    ]
    assert promoted_path.read_bytes()[208:] == bytes.fromhex(
        "007c291f94010000000040e59c309242000068508b319242"
        "0000187aae2f92420000d41a14319242000000000000f03f"
    )
    with OHLCVReader(promoted_path) as reader:
        assert reader.read(0) == candle

    default_path = tmp_path / "default.ohlcv"
    _write_candles(default_path, [candle], "1D")
    assert _record_size(default_path) == 36


def __test_selective_promotion_uses_a_mixed_physical_layout__(tmp_path: Path):
    """Only failing price columns widen, preserving literal OHLCV field order."""
    path = tmp_path / "selective.ohlcv"
    candle = OHLCV(0, 0.0, 1_000_000_000.0, -0.01, 0.01, 1.0)
    _write_candles(path, [candle], minmove=1, pricescale=100)

    raw = path.read_bytes()
    descriptors = [_DESCRIPTOR.unpack_from(raw, 64 + index * 24) for index in range(6)]
    assert _record_size(path) == 40
    assert [(dtype, base, offset) for _, dtype, base, offset, _ in descriptors] == [
        (2, 255, 0),
        (6, 255, 8),
        (6, 255, 16),
        (5, 1, 24),
        (5, 1, 28),
        (6, 255, 32),
    ]
    assert raw[208:] == bytes.fromhex(
        "000000000000000000000000000000000000000065cdcd41"
        "0ad723bc0ad7233c000000000000f03f"
    )
    with OHLCVReader(path) as reader:
        _assert_candle_close(reader.read(0), candle, 0.01)


def __test_late_promotion_rebuilds_without_losing_data__(tmp_path: Path):
    """A reopened default file widens on a later failing delta without losing data."""
    path = tmp_path / "late.ohlcv"
    first = OHLCV(0, 5_000_000_000_000.0, 5_000_000_000_000.1,
                  4_999_999_999_999.9, 5_000_000_000_000.05, 1.0)
    second = OHLCV(60_000, 5_000_000_000_000.0, 5_001_000_000_000.0,
                   4_999_000_000_000.0, 5_000_500_000_000.0, 2.0)

    with OHLCVWriter(path, "1", minmove=1, pricescale=100, truncate=True) as writer:
        writer.write(first)
        assert _record_size(path) == 36
    with OHLCVWriter(path, "1", minmove=1, pricescale=100) as writer:
        writer.write(second)
        assert writer.size == 2
    assert _record_size(path) == 48
    assert list(tmp_path.glob(".late.ohlcv.*.tmp")) == []
    with OHLCVReader(path) as reader:
        assert reader.dense
        _assert_candle_close(reader.read(0), first, 0.01)
        assert reader.read(1) == second

    third = OHLCV(120_000, 10.0, 11.0, 9.0, 10.5, 3.0)
    with OHLCVWriter(path, "1") as writer:
        writer.write(third)
    assert _record_size(path) == 48


def __test_late_promotion_preserves_an_open_reader_snapshot__(tmp_path: Path):
    """A reader keeps the old inode while late promotion publishes a new one."""
    path = tmp_path / "late_snapshot.ohlcv"
    first = OHLCV(
        0,
        5_000_000_000_000.0,
        5_000_000_000_000.1,
        4_999_999_999_999.9,
        5_000_000_000_000.05,
        1.0,
    )
    second = OHLCV(
        60_000,
        5_000_000_000_000.0,
        5_001_000_000_000.0,
        4_999_000_000_000.0,
        5_000_500_000_000.0,
        2.0,
    )
    with OHLCVWriter(path, "1", minmove=1, pricescale=100, truncate=True) as writer:
        writer.write(first)
        with OHLCVReader(path) as snapshot:
            writer.write(second)
            assert snapshot.size == 1
            _assert_candle_close(snapshot.read(0), first, 0.01)
            with OHLCVReader(path) as current:
                assert current.size == 2
                assert current.read(1) == second

    assert _record_size(path) == 48


def __test_failed_late_promotion_keeps_writer_open__(tmp_path: Path, monkeypatch):
    """A pre-publication replace failure leaves the writer attached to the old file."""
    path = tmp_path / "failed_late_replace.ohlcv"
    first = OHLCV(
        0,
        5_000_000_000_000.0,
        5_000_000_000_000.1,
        4_999_999_999_999.9,
        5_000_000_000_000.05,
        1.0,
    )
    second = OHLCV(
        60_000,
        5_000_000_000_000.0,
        5_001_000_000_000.0,
        4_999_000_000_000.0,
        5_000_500_000_000.0,
        2.0,
    )
    third = OHLCV(
        60_000,
        5_000_000_000_000.0,
        5_000_000_000_000.1,
        4_999_999_999_999.9,
        5_000_000_000_000.05,
        3.0,
    )
    writer = OHLCVWriter(path, "1", minmove=1, pricescale=100, truncate=True).open()
    writer.write(first)

    def fail_replace(source: str | Path, destination: str | Path) -> None:
        raise PermissionError(f"injected replace failure: {source} -> {destination}")

    monkeypatch.setattr(ohlcv, "replace_file", fail_replace)
    with pytest.raises(PermissionError, match="injected replace failure"):
        writer.write(second)
    assert writer.size == 1
    writer.write(third)
    assert writer.size == 2
    writer.close()

    with OHLCVReader(path) as reader:
        assert reader.size == 2
        _assert_candle_close(reader.read(0), first, 0.01)
        _assert_candle_close(reader.read(1), third, 0.01)


def __test_late_promotion_keeps_extra_fields__(tmp_path: Path):
    """A widening rebuild works while the sidecar holds the new bar's provisional row.

    The sidecar row of the bar being appended is written before the record is
    published, so during the rebuild it is deliberately one row ahead of the binary.
    The rebuild copies binary records only and must not validate that alignment.
    """
    path = tmp_path / "late_extra.ohlcv"
    first = OHLCV(0, 5_000_000_000_000.0, 5_000_000_000_000.1,
                  4_999_999_999_999.9, 5_000_000_000_000.05, 1.0,
                  extra_fields={"sig": 1.5})
    second = OHLCV(60_000, 5_000_000_000_000.0, 5_001_000_000_000.0,
                   4_999_000_000_000.0, 5_000_500_000_000.0, 2.0,
                   extra_fields={"sig": 2.5})

    with OHLCVWriter(path, "1", minmove=1, pricescale=100, truncate=True) as writer:
        writer.write(first)
        assert _record_size(path) == 36
    with OHLCVWriter(path, "1", minmove=1, pricescale=100) as writer:
        writer.write(second)
        assert writer.size == 2
    assert _record_size(path) == 48

    with OHLCVReader(path) as reader:
        assert reader.size == 2
        assert reader.read(0).extra_fields == {"sig": 1.5}
        assert reader.read(1).extra_fields == {"sig": 2.5}


def __test_promotion_syncs_extra_rows_before_replacing__(tmp_path: Path, monkeypatch):
    """A promoting append makes its sidecar row durable before the file is replaced."""
    path = tmp_path / "promotion_sync.ohlcv"
    first = OHLCV(0, 5_000_000_000_000.0, 5_000_000_000_000.1,
                  4_999_999_999_999.9, 5_000_000_000_000.05, 1.0,
                  extra_fields={"sig": 1.5})
    second = OHLCV(60_000, 5_000_000_000_000.0, 5_001_000_000_000.0,
                   4_999_000_000_000.0, 5_000_500_000_000.0, 2.0,
                   extra_fields={"sig": 2.5})
    _write_candles(path, [first], minmove=1, pricescale=100)

    events: list[str] = []
    real_sync_extra = OHLCVWriter._sync_extra_csv  # noqa
    real_replace = ohlcv.replace_file

    def tracking_sync_extra(self) -> None:
        events.append("sync-extra")
        real_sync_extra(self)

    def tracking_replace(source, target) -> None:
        events.append("replace")
        real_replace(source, target)

    monkeypatch.setattr(OHLCVWriter, "_sync_extra_csv", tracking_sync_extra)
    monkeypatch.setattr(ohlcv, "replace_file", tracking_replace)
    with OHLCVWriter(path, "1", minmove=1, pricescale=100) as writer:
        writer.write(second)
    monkeypatch.undo()

    assert "replace" in events
    assert "sync-extra" in events[: events.index("replace")]
    with OHLCVReader(path) as reader:
        assert reader.size == 2
        assert reader.read(1).extra_fields == {"sig": 2.5}


def __test_promotion_sync_failure_keeps_the_old_file__(tmp_path: Path, monkeypatch):
    """A sidecar sync failure aborts the promoting append before the file is replaced."""
    path = tmp_path / "promotion_sync_fail.ohlcv"
    first = OHLCV(0, 5_000_000_000_000.0, 5_000_000_000_000.1,
                  4_999_999_999_999.9, 5_000_000_000_000.05, 1.0,
                  extra_fields={"sig": 1.5})
    second = OHLCV(60_000, 5_000_000_000_000.0, 5_001_000_000_000.0,
                   4_999_000_000_000.0, 5_000_500_000_000.0, 2.0,
                   extra_fields={"sig": 2.5})
    _write_candles(path, [first], minmove=1, pricescale=100)

    def failing_sync_extra(self) -> None:
        raise OSError("simulated sidecar sync failure")

    with OHLCVWriter(path, "1", minmove=1, pricescale=100) as writer:
        monkeypatch.setattr(OHLCVWriter, "_sync_extra_csv", failing_sync_extra)
        with pytest.raises(OSError, match="simulated sidecar sync failure"):
            writer.write(second)
        monkeypatch.undo()
        assert writer.size == 1

    assert _record_size(path) == 36
    with OHLCVReader(path) as reader:
        assert reader.size == 1
        assert reader.read(0).extra_fields == {"sig": 1.5}


@pytest.mark.parametrize("target_offset", [0, 64, _HEADER_SIZE, _HEADER_SIZE + 48])
def __test_promotion_retries_short_replacement_writes__(
    tmp_path: Path, monkeypatch, target_offset: int
):
    """Short replacement header, schema, and record writes resume at the correct offset."""
    path = tmp_path / f"replacement_short_{target_offset}.ohlcv"
    first = OHLCV(0, 5_000_000_000_000.0, 5_000_000_000_000.1,
                  4_999_999_999_999.9, 5_000_000_000_000.05, 1.0)
    second = OHLCV(60_000, 5_000_000_000_000.0, 5_001_000_000_000.0,
                   4_999_000_000_000.0, 5_000_500_000_000.0, 2.0)
    _write_candles(path, [first], minmove=1, pricescale=100)
    real_named_temporary_file = ohlcv.tempfile.NamedTemporaryFile

    class ShortWriteProxy:
        def __init__(self, file):
            self._file = file
            self._shortened = False

        @property
        def name(self):
            return self._file.name

        def __enter__(self):
            self._file.__enter__()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return self._file.__exit__(exc_type, exc_value, traceback)

        def write(self, data: bytes) -> int:
            if self._file.tell() == target_offset and not self._shortened:
                self._shortened = True
                return self._file.write(data[:-1])
            return self._file.write(data)

        def __getattr__(self, name):
            return getattr(self._file, name)

    def short_named_temporary_file(*args, **kwargs):
        return ShortWriteProxy(real_named_temporary_file(*args, **kwargs))

    monkeypatch.setattr(ohlcv.tempfile, "NamedTemporaryFile", short_named_temporary_file)
    with OHLCVWriter(path, "1", minmove=1, pricescale=100) as writer:
        writer.write(second)
        assert writer.size == 2

    assert _record_size(path) == 48
    with OHLCVReader(path) as reader:
        assert reader.size == 2
        assert reader.read(1) == second


def __test_post_replace_failure_keeps_writer_on_current_inode__(tmp_path: Path, monkeypatch):
    """A directory fsync error leaves subsequent writes attached to the replaced path."""
    path = tmp_path / "post_replace_failure.ohlcv"
    first = OHLCV(0, 5_000_000_000_000.0, 5_000_000_000_000.1,
                  4_999_999_999_999.9, 5_000_000_000_000.05, 1.0)
    second = OHLCV(60_000, 5_000_000_000_000.0, 5_001_000_000_000.0,
                   4_999_000_000_000.0, 5_000_500_000_000.0, 2.0)
    third = OHLCV(120_000, 10.0, 11.0, 9.0, 10.5, 3.0)
    writer = OHLCVWriter(path, "1", minmove=1, pricescale=100, truncate=True).open()
    writer.write(first)

    def fail_directory_fsync(directory: Path) -> None:
        raise OSError(f"injected directory fsync failure: {directory}")

    monkeypatch.setattr(ohlcv, "_fsync_directory", fail_directory_fsync)
    with pytest.raises(OSError, match="injected directory fsync failure"):
        writer.write(second)
    assert writer.size == 2
    writer.write(third)
    writer.close()

    with OHLCVReader(path) as reader:
        assert reader.size == 3
        assert reader.read(1) == second
        assert reader.read(2) == third


def __test_post_replace_failure_keeps_committed_extra_row__(tmp_path: Path, monkeypatch):
    """A post-publication rebuild error keeps the extra fields of the committed bar."""
    path = tmp_path / "post_replace_failure_extra.ohlcv"
    first = OHLCV(0, 5_000_000_000_000.0, 5_000_000_000_000.1,
                  4_999_999_999_999.9, 5_000_000_000_000.05, 1.0,
                  extra_fields={"tag": "one"})
    second = OHLCV(60_000, 5_000_000_000_000.0, 5_001_000_000_000.0,
                   4_999_000_000_000.0, 5_000_500_000_000.0, 2.0,
                   extra_fields={"tag": "two"})
    third = OHLCV(120_000, 10.0, 11.0, 9.0, 10.5, 3.0, extra_fields={"tag": "three"})
    writer = OHLCVWriter(path, "1", minmove=1, pricescale=100, truncate=True).open()
    writer.write(first)

    def fail_directory_fsync(directory: Path) -> None:
        raise OSError(f"injected directory fsync failure: {directory}")

    monkeypatch.setattr(ohlcv, "_fsync_directory", fail_directory_fsync)
    with pytest.raises(OSError, match="injected directory fsync failure"):
        writer.write(second)
    assert writer.size == 2
    monkeypatch.undo()
    writer.write(third)
    writer.close()

    with OHLCVReader(path) as reader:
        assert reader.size == 3
        assert reader.read(0).extra_fields == {"tag": "one"}
        assert reader.read(1).extra_fields == {"tag": "two"}
        assert reader.read(2).extra_fields == {"tag": "three"}


def __test_f32_resolution_and_promotion_boundaries__(tmp_path: Path):
    """Resolution measurement covers deltas, signed values, overflow, NaN, and equality."""
    assert ohlcv._f32_resolution(0.0) == 2.0**-149
    assert ohlcv._f32_resolution(-0.0) == 2.0**-149
    assert ohlcv._f32_resolution(1.0) == 2.0**-23
    assert ohlcv._f32_resolution(-1.0) == 2.0**-23
    assert ohlcv._f32_resolution(math.nan) is None
    assert ohlcv._f32_resolution(math.inf) is None
    assert ohlcv._f32_resolution(1e100) is None

    exactly_half_tick = OHLCV(0, 0.0, 1.0, -1.0, 1.0, 1.0)
    resolution = ohlcv._f32_resolution(1.0)
    assert resolution is not None
    # mintick == 2 * resolution, expressed as an exact power-of-two grid.
    roles = ohlcv._failing_delta_roles(exactly_half_tick, 1, 1 << 22)
    assert roles == frozenset({2, 3, 4})
    assert ohlcv._failing_delta_roles(exactly_half_tick, 0, 0) == frozenset()

    stable_deltas = OHLCV(
        0,
        100_000.0,
        100_000.01,
        99_999.99,
        100_000.01,
        1.0,
    )
    assert ohlcv._failing_delta_roles(stable_deltas, 1, 100) == frozenset()
    stable_path = tmp_path / "stable_deltas.ohlcv"
    _write_candles(stable_path, [stable_deltas], minmove=1, pricescale=100)
    assert _record_size(stable_path) == 36

    # An off-grid price promotes even when the f32 delta could resolve it: only
    # exact grid multiples may pass through the read-time snap.
    off_grid = OHLCV(0, 100_000.0, 100_000.01, 99_999.99, 100_000.005, 1.0)
    assert ohlcv._failing_delta_roles(off_grid, 1, 100) == frozenset({4})
    off_grid_path = tmp_path / "off_grid.ohlcv"
    _write_candles(off_grid_path, [off_grid], minmove=1, pricescale=100)
    assert _record_size(off_grid_path) == 40
    with OHLCVReader(off_grid_path) as reader:
        assert reader.read(0).close == 100_000.005

    nan_target = OHLCV(0, 1.0, math.nan, 0.0, 1.0, 1.0)
    assert 2 not in ohlcv._failing_delta_roles(nan_target, 1, 100)
    nan_open = OHLCV(0, math.nan, 2.0, math.nan, 1.0, 1.0)
    assert ohlcv._failing_delta_roles(nan_open, 1, 100) == frozenset({2, 4})
