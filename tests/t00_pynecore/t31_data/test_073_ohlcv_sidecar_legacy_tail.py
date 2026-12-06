"""
OHLCV extra-column sidecar, legacy v1 files, record_count and copy_ohlcv_tail.
"""
import math
import struct
from pathlib import Path

import pytest

import pynecore.core.ohlcv as ohlcv
from pynecore.core.ohlcv import OHLCVReader, OHLCVWriter, copy_ohlcv_tail, record_count
from pynecore.types.ohlcv import OHLCV

from ._ohlcv_helpers import _HEADER_SIZE, _MAGIC, _mutate, _write_candles


def __test_public_reader_transparently_reads_legacy_v1__(tmp_path: Path):
    """The public reader selects v1 once and exposes millisecond timestamps."""
    path = tmp_path / "legacy.ohlcv"
    first_seconds = 1_700_000_000
    records = (
        struct.pack("Ifffff", first_seconds, 1.0, 2.0, 0.5, 1.5, 10.0),
        struct.pack("Ifffff", first_seconds + 60, 1.5, 2.5, 1.0, 2.0, 20.0),
    )
    path.write_bytes(b"".join(records))

    with OHLCVReader(path) as reader:
        assert reader.period is None
        assert reader.dense is None
        assert reader.size == 2
        assert reader.start_timestamp == first_seconds * 1000
        assert reader.end_timestamp == (first_seconds + 60) * 1000
        assert [candle.timestamp for candle in reader] == [
            first_seconds * 1000,
            (first_seconds + 60) * 1000,
        ]
        assert [candle.close for candle in reader.read_from(first_seconds * 1000)] == [1.5, 2.0]


def __test_writer_keeps_extra_sidecar_position_aligned__(tmp_path: Path):
    """Extra fields round-trip through a sidecar holding one row per committed record."""
    path = tmp_path / "extra.ohlcv"
    sidecar = path.with_suffix(".extra.csv")

    # The first two bars carry nothing, so they must be back-padded once the third
    # bar introduces the columns; otherwise row N would describe the wrong record.
    candles = [
        OHLCV(60_000 * index, 1.0 + index, 2.0 + index, 0.5, 1.5 + index, 10.0,
              extra_fields={"ask": 1.25 + index, "note": f"n{index}"} if index >= 2 else None)
        for index in range(4)
    ]
    _write_candles(path, candles)

    assert sidecar.read_text().splitlines() == [
        "ask,note", ",", ",", "3.25,n2", "4.25,n3",
    ]

    appended = OHLCV(240_000, 5.0, 6.0, 4.0, 5.5, 10.0,
                     extra_fields={"ask": 9.5, "note": "n4"})
    with OHLCVWriter(path, "1") as writer:
        writer.write(appended)

    with OHLCVReader(path) as reader:
        assert reader.size == 5
        assert reader.read(3).extra_fields == {"ask": 4.25, "note": "n3"}
        assert reader.read(4).extra_fields == {"ask": 9.5, "note": "n4"}
        empty = reader.read(0).extra_fields
        assert empty is not None and math.isnan(empty["ask"]) and empty["note"] == ""


def __test_failed_sidecar_write_commits_nothing__(tmp_path: Path):
    """A bar whose sidecar row cannot be written stays uncommitted and retryable."""
    path = tmp_path / "sidecar_fail.ohlcv"
    candles = [
        OHLCV(60_000 * index, 1.0, 2.0, 0.5, 1.5, 10.0, extra_fields={"sig": float(index)})
        for index in range(3)
    ]

    with OHLCVWriter(path, "1", truncate=True) as writer:
        writer.write(candles[0])
        writer.write(candles[1])
        # Break the open sidecar so the next row write fails after the record bytes
        # have already been laid down.
        assert writer._extra_file is not None
        writer._extra_file.close()
        with pytest.raises(ValueError):
            writer.write(candles[2])
        assert writer.size == 2
        # The bar was never published, so the very same one can be written again.
        writer.write(candles[2])

    with OHLCVReader(path) as reader:
        assert reader.size == 3
        assert [candle.extra_fields for candle in reader] == [
            {"sig": 0.0}, {"sig": 1.0}, {"sig": 2.0},
        ]


def __test_writer_truncate_drops_the_extra_sidecar__(tmp_path: Path):
    """A sidecar cannot outlive the records it describes, in either truncation path."""
    path = tmp_path / "stale.ohlcv"
    sidecar = path.with_suffix(".extra.csv")
    candle = OHLCV(0, 1.0, 2.0, 0.5, 1.5, 10.0, extra_fields={"ask": 1.25})
    _write_candles(path, [candle])
    assert sidecar.exists()

    with OHLCVWriter(path, "1") as writer:
        writer.truncate()
    assert not sidecar.exists()

    _write_candles(path, [candle])
    assert sidecar.exists()
    OHLCVWriter(path, "1", truncate=True).open().close()
    assert not sidecar.exists()

    # A stale sidecar would otherwise make the reader reject the pair outright.
    with OHLCVReader(path) as reader:
        assert reader.size == 0


def __test_writer_rejects_appending_to_legacy_v1_file__(tmp_path: Path):
    """Appending to v1 is refused and leaves the file untouched."""
    path = tmp_path / "legacy_write.ohlcv"
    legacy_data = struct.pack("Ifffff", 1_700_000_000, 1.0, 2.0, 0.5, 1.5, 10.0)
    path.write_bytes(legacy_data)

    with pytest.raises(ValueError, match="legacy v1 file, which cannot be appended to"):
        OHLCVWriter(path, "1").open()
    assert path.read_bytes() == legacy_data


def __test_writer_truncation_replaces_legacy_v1_file__(tmp_path: Path):
    """Truncation replaces any existing file, which is how v1 data is re-downloaded."""
    path = tmp_path / "legacy_replace.ohlcv"
    path.write_bytes(struct.pack("Ifffff", 1_700_000_000, 1.0, 2.0, 0.5, 1.5, 10.0))

    candle = OHLCV(1_700_000_000_000, 1.0, 2.0, 0.5, 1.5, 10.0)
    with OHLCVWriter(path, "1", truncate=True) as writer:
        writer.write(candle)

    with OHLCVReader(path) as reader:
        assert reader.period == "1"
        assert list(reader) == [candle]


def __test_record_count_matches_v2_reader_size__(tmp_path: Path):
    """A v2 probe reports the reader's committed count without opening a reader."""
    path = tmp_path / "count_v2.ohlcv"
    candles = [
        OHLCV(60_000 * index, 1.0 + index, 2.0 + index, float(index), 1.5 + index, 1.0)
        for index in range(5)
    ]
    _write_candles(path, candles)

    with OHLCVReader(path) as reader:
        assert record_count(path) == reader.size == 5

    empty_path = tmp_path / "count_v2_empty.ohlcv"
    _write_candles(empty_path, [])
    with OHLCVReader(empty_path) as reader:
        assert record_count(empty_path) == reader.size == 0


def __test_record_count_matches_legacy_v1_reader_size__(tmp_path: Path):
    """A legacy v1 probe reports the reader's count derived from the v1 record size."""
    path = tmp_path / "count_v1.ohlcv"
    first_seconds = 1_700_000_000
    path.write_bytes(
        b"".join(
            struct.pack("Ifffff", first_seconds + index * 60, 1.0, 2.0, 0.5, 1.5, 10.0)
            for index in range(3)
        )
    )

    with OHLCVReader(path) as reader:
        assert record_count(path) == reader.size == 3


def __test_record_count_returns_zero_for_unusable_files__(tmp_path: Path):
    """Absent, empty, truncated, corrupt, and non-record files all probe as zero."""
    assert record_count(tmp_path / "absent.ohlcv") == 0

    empty_path = tmp_path / "empty_bytes.ohlcv"
    empty_path.write_bytes(b"")
    assert record_count(empty_path) == 0

    magic_only_path = tmp_path / "magic_only.ohlcv"
    magic_only_path.write_bytes(_MAGIC)
    assert record_count(magic_only_path) == 0

    corrupt_path = tmp_path / "corrupt_version.ohlcv"
    _write_candles(corrupt_path, [OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0)])
    _mutate(corrupt_path, 8, struct.pack("<H", 3))
    assert record_count(corrupt_path) == 0

    csv_path = tmp_path / "actually_a_csv.ohlcv"
    csv_path.write_text(
        "time,open,high,low,close,volume\n2025-01-01T00:00:00Z,1,2,0.5,1.5,100\n",
        encoding="utf-8",
    )
    # Not a whole multiple of the legacy v1 record stride, so it cannot be read as one.
    assert csv_path.stat().st_size % ohlcv._LEGACY_RECORD_SIZE != 0
    assert record_count(csv_path) == 0


def __test_record_count_ignores_uncommitted_v2_tail__(tmp_path: Path):
    """The header count wins over the byte-derived count on a partially written file."""
    path = tmp_path / "count_tail.ohlcv"
    candles = [
        OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0),
        OHLCV(60_000, 2.0, 3.0, 1.0, 2.5, 2.0),
    ]
    _write_candles(path, candles)
    committed_size = path.stat().st_size
    with path.open("ab") as file:
        file.write(struct.pack("<qdfffd", 120_000, 3.0, 1.0, -1.0, 0.5, 3.0))

    assert path.stat().st_size == committed_size + 36
    assert (path.stat().st_size - _HEADER_SIZE) // 36 == 3
    assert record_count(path) == 2
    with OHLCVReader(path) as reader:
        assert reader.size == 2


def __test_copy_ohlcv_tail_reads_back_every_kept_bar_exactly__(tmp_path: Path):
    """A v2 tail copy keeps the stored bytes of every kept bar.

    Every bar, extra field and the tick grid read back as from the source, under a
    header rebuilt for the kept records.
    """
    source = tmp_path / "source.ohlcv"
    candles = [OHLCV(i * 60_000, 100.0 + i, 100.25 + i, 99.75 + i, 100.1 + i, 0.1 * i,
                     extra_fields={"tag": f"bar{i}"}) for i in range(6)]
    _write_candles(source, candles, minmove=1, pricescale=100)

    target = tmp_path / "tail.ohlcv"
    assert copy_ohlcv_tail(source, target, 4) == 2

    with OHLCVReader(source) as full, OHLCVReader(target) as tail:
        assert tail.size == 2
        assert tail.period == full.period
        assert (tail.minmove, tail.pricescale) == (full.minmove, full.pricescale)
        assert tail.start_timestamp == 4 * 60_000
        assert tail.end_timestamp == full.end_timestamp
        assert [tail.read(i) for i in range(2)] == [full.read(i) for i in range(4, 6)]
        assert [tail.read(i).extra_fields for i in range(2)] == [{"tag": "bar4"}, {"tag": "bar5"}]

    copy_ohlcv_tail(source, target, 5)
    with OHLCVReader(target) as tail:
        assert tail.size == 1
        assert tail.dense is False
    with pytest.raises(ValueError, match="outside"):
        copy_ohlcv_tail(source, target, 6)


def __test_copy_ohlcv_tail_slices_a_legacy_v1_file__(tmp_path: Path):
    """A legacy v1 file is a bare record array, so its tail copy is a plain slice."""
    source = tmp_path / "legacy_source.ohlcv"
    records = [struct.pack("Ifffff", 1_700_000_000 + 60 * i, 1.0, 2.0, 0.5, 1.5, float(i))
               for i in range(3)]
    source.write_bytes(b"".join(records))

    target = tmp_path / "legacy_tail.ohlcv"
    assert copy_ohlcv_tail(source, target, 1) == 2
    assert target.read_bytes() == b"".join(records[1:])
    assert not target.with_suffix(".extra.csv").exists()
