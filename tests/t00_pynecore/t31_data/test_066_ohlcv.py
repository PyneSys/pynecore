"""OHLCV v2 binary storage tests."""

import json
import math
import struct
from datetime import UTC, datetime
from pathlib import Path

import pytest

import pynecore.core.ohlcv as ohlcv
from pynecore.core.ohlcv import OHLCVReader, OHLCVWriter
from pynecore.types.ohlcv import OHLCV

from ._ohlcv_helpers import (_assert_candle_close, _DESCRIPTOR, _HEADER, _MAGIC, _mutate,
                             _record_size, _write_candles)

_DTYPE_SIZE = {2: 8, 5: 4, 6: 8}


def _raw_descriptor(
    role: int, dtype: int, base: int, byte_offset: int, name: str
) -> tuple[int, int, int, int, str]:
    return role, dtype, base, byte_offset, name


def _write_raw_file(
    path: Path,
    columns: tuple[tuple[int, int, int, int, str], ...],
    records: list[bytes],
    *,
    interval_value: int = 1,
    interval_unit: int = 2,
    flags: int = 0,
) -> None:
    header_size = 64 + len(columns) * 24
    record_size = sum(_DTYPE_SIZE[column[1]] for column in columns)
    timestamp_offset = next(column[3] for column in columns if column[0] == 0)
    first_timestamp = (
        struct.unpack_from("<q", records[0], timestamp_offset)[0] if records else 0
    )
    last_timestamp = (
        struct.unpack_from("<q", records[-1], timestamp_offset)[0] if records else 0
    )
    header = _HEADER.pack(
        _MAGIC,
        2,
        0,
        header_size,
        record_size,
        len(columns),
        flags,
        len(records),
        first_timestamp,
        last_timestamp,
        interval_value,
        interval_unit,
        0,
        0,
    )
    descriptors = b"".join(
        _DESCRIPTOR.pack(role, dtype, base, offset, name.encode("ascii").ljust(18, b"\0"))
        for role, dtype, base, offset, name in columns
    )
    path.write_bytes(header + descriptors + b"".join(records))


@pytest.mark.parametrize(
    ("name", "mintick", "candles"),
    [
        pytest.param(
            "btc",
            0.01,
            [
                OHLCV(1_735_689_600_000, 100_000.0, 100_123.45, 99_876.54, 100_050.01, 12.5),
                OHLCV(1_735_689_660_000, 100_050.0, 100_200.02, 99_999.99, 100_111.11, 13.5),
            ],
            id="btc",
        ),
        pytest.param(
            "eurusd",
            0.00001,
            [
                OHLCV(1_735_689_600_000, 1.08, 1.08123, 1.07987, 1.08045, 1_000_000.0),
                OHLCV(1_735_689_660_000, 1.08045, 1.08234, 1.08001, 1.08111, 900_000.0),
            ],
            id="eurusd",
        ),
        # All-zero records pack to all-ASCII bytes; the v2 magic dispatch never lets the
        # legacy reader's text probe see them
        pytest.param(
            "zero",
            0.01,
            [OHLCV(1_735_689_600_000 + i * 60_000, 0.0, 0.0, 0.0, 0.0, 0.0) for i in range(4)],
            id="zero",
        ),
    ],
)
def __test_default_profile_round_trip__(
    tmp_path: Path, name: str, mintick: float, candles: list[OHLCV]
):
    """The 36-byte default profile preserves realistic prices within half a tick."""
    path = tmp_path / f"{name}.ohlcv"
    _write_candles(path, candles)

    assert _record_size(path) == 36
    with OHLCVReader(path) as reader:
        assert reader.period == "1"
        assert reader.size == len(candles)
        assert reader.dense
        for actual, expected in zip(reader, candles, strict=True):
            _assert_candle_close(actual, expected, mintick)


def __test_byte_exact_default_layout__(tmp_path: Path):
    """Header, descriptors, and record bytes pin the little-endian packed wire layout."""
    path = tmp_path / "layout.ohlcv"
    candle = OHLCV(1_000, 100.0, 101.5, 98.0, 100.25, 10.0)
    _write_candles(path, [candle])
    raw = path.read_bytes()

    assert raw[:8] == b"\x89PYN\r\n\x1a\n"
    assert raw[8:64] == bytes.fromhex(
        "02000100d00000002400000006000000"
        "0100000000000000e803000000000000"
        "e8030000000000000100000002000000"
        "0000000000000000"
    )
    assert len(raw) == 208 + 36

    descriptors = [
        _DESCRIPTOR.unpack_from(raw, 64 + index * 24) for index in range(6)
    ]
    assert [(role, dtype, base, offset) for role, dtype, base, offset, _ in descriptors] == [
        (0, 2, 255, 0),
        (1, 6, 255, 8),
        (2, 5, 1, 16),
        (3, 5, 1, 20),
        (4, 5, 1, 24),
        (5, 6, 255, 28),
    ]
    assert [name.rstrip(b"\0") for *_, name in descriptors] == [
        b"timestamp",
        b"open",
        b"high",
        b"low",
        b"close",
        b"volume",
    ]

    record = raw[208:]
    assert record == bytes.fromhex(
        "e8030000000000000000000000005940"
        "0000c03f000000c00000803e0000000000002440"
    )
    assert struct.unpack("<qdfffd", record) == (1_000, 100.0, 1.5, -2.0, 0.25, 10.0)


def __test_period_and_tick_grid_validation__(tmp_path: Path):
    """Periods canonicalize strictly and the tick-grid pair is validated as a whole."""
    assert OHLCVWriter(tmp_path / "minutes", "001").period == "1"
    assert OHLCVWriter(tmp_path / "days", "01D").period == "1D"
    for period in ("", "0", "0D", "1H", "d", "D", "-1", "4294967296"):
        with pytest.raises(ValueError):
            OHLCVWriter(tmp_path / "invalid", period)
    with pytest.raises(ValueError, match="given together"):
        OHLCVWriter(tmp_path / "invalid_tick", "1", minmove=1)
    with pytest.raises(ValueError, match="given together"):
        OHLCVWriter(tmp_path / "invalid_tick", "1", pricescale=100)
    for minmove, pricescale in ((0, 100), (1, 0), (-1, 100), (1, -100), (1 << 32, 100)):
        with pytest.raises(ValueError, match="positive|32 bits"):
            OHLCVWriter(tmp_path / "invalid_tick", "1", minmove=minmove, pricescale=pricescale)


def __test_hour_interval_is_read_as_minutes__(tmp_path: Path):
    """A valid unit-3 fixture canonicalizes hours to TradingView minute notation."""
    columns = ohlcv._make_default_columns()
    raw_columns = tuple(
        _raw_descriptor(column.role, column.dtype, column.base, column.byte_offset, column.name)
        for column in columns
    )
    record = struct.pack("<qdfffd", 1_000, 1.0, 1.0, -1.0, 0.5, 2.0)
    path = tmp_path / "hours.ohlcv"
    _write_raw_file(path, raw_columns, [record], interval_value=4, interval_unit=3)

    with OHLCVReader(path) as reader:
        assert reader.period == "240"


def __test_timestamp_i64_boundaries__(tmp_path: Path):
    """Signed i64 endpoints are accepted and values outside the range are rejected."""
    low_path = tmp_path / "low.ohlcv"
    _write_candles(low_path, [OHLCV(-(1 << 63), 1.0, 2.0, 0.0, 1.5, 1.0)], "1S")
    with OHLCVReader(low_path) as reader:
        assert reader.start_timestamp == -(1 << 63)

    high_path = tmp_path / "high.ohlcv"
    _write_candles(high_path, [OHLCV((1 << 63) - 1, 1.0, 2.0, 0.0, 1.5, 1.0)], "1S")
    with OHLCVReader(high_path) as reader:
        assert reader.end_timestamp == (1 << 63) - 1

    for timestamp in (-(1 << 63) - 1, 1 << 63):
        path = tmp_path / f"outside_{timestamp}.ohlcv"
        with OHLCVWriter(path, "1S", truncate=True) as writer:
            with pytest.raises(ValueError, match="outside the signed 64-bit range"):
                writer.write(OHLCV(timestamp, 1.0, 2.0, 0.0, 1.5, 1.0))


def __test_nan_encoding_and_infinity_rejection__(tmp_path: Path):
    """NaNs use canonical bit patterns and infinities are rejected for every value field."""
    path = tmp_path / "nan.ohlcv"
    candle = OHLCV(1_000, math.nan, math.nan, math.nan, math.nan, math.nan)
    _write_candles(path, [candle])
    record = path.read_bytes()[208:244]
    assert record[8:16] == bytes.fromhex("000000000000f87f")
    assert record[16:20] == bytes.fromhex("0000c07f")
    assert record[20:24] == bytes.fromhex("0000c07f")
    assert record[24:28] == bytes.fromhex("0000c07f")
    assert record[28:36] == bytes.fromhex("000000000000f87f")
    with OHLCVReader(path) as reader:
        actual = reader.read(0)
        assert all(math.isnan(value) for value in actual[1:6])

    finite = [1.0, 2.0, 0.0, 1.5, 1.0]
    for index in range(5):
        values = finite.copy()
        values[index] = math.inf if index % 2 == 0 else -math.inf
        invalid = OHLCV(2_000, *values)
        with OHLCVWriter(tmp_path / f"inf_{index}.ohlcv", "1", truncate=True) as writer:
            with pytest.raises(ValueError, match="infinite"):
                writer.write(invalid)


def __test_nan_gates_ohlc_checks_and_negative_volume_is_allowed__(tmp_path: Path):
    """NaN price relations are omitted and negative finite volume remains representable."""
    path = tmp_path / "nan_gate.ohlcv"
    candles = [
        OHLCV(1_000, math.nan, math.nan, math.nan, math.nan, -1.0),
        OHLCV(2_000, 1.0, math.nan, 0.0, 2.0, -2.0),
        OHLCV(3_000, 1.0, -100.0, math.nan, math.nan, -3.0),
    ]
    _write_candles(path, candles)
    with OHLCVReader(path) as reader:
        assert reader.size == 3
        assert [item.volume for item in reader] == [-1.0, -2.0, -3.0]


@pytest.mark.parametrize(
    ("name", "candle"),
    [
        pytest.param("nan_base", OHLCV(0, math.nan, 12.0, 8.0, 11.0, 7.0), id="nan_base"),
        pytest.param(
            "overflowing_subtraction",
            OHLCV(0, 1e308, 1.7e308, -1e308, 0.0, 1.0),
            id="overflowing_subtraction",
        ),
        pytest.param("f32_overflow", OHLCV(0, 0.0, 1e308, -1e308, 0.0, 1.0), id="f32_overflow"),
    ],
)
def __test_unrepresentable_default_deltas_are_rejected__(
    tmp_path: Path, name: str, candle: OHLCV
):
    """Finite prices must not become NaN, infinity, or overflowed f32 deltas."""
    path = tmp_path / f"unrepresentable_{name}.ohlcv"
    with OHLCVWriter(path, "1", truncate=True) as writer:
        with pytest.raises(ValueError, match="delta|storage range"):
            writer.write(candle)
        assert writer.size == 0
    with OHLCVReader(path) as reader:
        assert reader.size == 0


def __test_toml_sidecar_does_not_affect_layout__(tmp_path: Path):
    """A neighboring TOML cannot supply mintick or otherwise alter the binary schema."""
    path = tmp_path / "sidecar.ohlcv"
    path.with_suffix(".toml").write_text("mintick = 0.01\nperiod = \"1D\"\n", encoding="utf-8")
    candle = OHLCV(0, 5e12, 5.001e12, 4.999e12, 5.0005e12, 1.0)
    _write_candles(path, [candle], "1")

    assert _record_size(path) == 36
    with OHLCVReader(path) as reader:
        assert reader.period == "1"


def __test_datetime_properties_and_exports__(tmp_path: Path):
    """Endpoint datetimes and CSV/JSON exports use UTC millisecond timestamps."""
    path = tmp_path / "export.ohlcv"
    candle = OHLCV(1_735_689_600_123, 1.0, 2.0, 0.0, 1.5, math.nan)
    _write_candles(path, [candle])
    csv_path = tmp_path / "out.csv"
    csv_datetime_path = tmp_path / "out_datetime.csv"
    json_path = tmp_path / "out.json"
    json_datetime_path = tmp_path / "out_datetime.json"

    with OHLCVReader(path) as reader:
        expected_datetime = datetime(2025, 1, 1, 0, 0, 0, 123_000, tzinfo=UTC)
        assert reader.start_datetime == expected_datetime
        assert reader.end_datetime == expected_datetime
        reader.save_to_csv(csv_path)
        reader.save_to_csv(csv_datetime_path, as_datetime=True)
        reader.save_to_json(json_path)
        reader.save_to_json(json_datetime_path, as_datetime=True)

    assert csv_path.read_text().splitlines()[0] == "timestamp,open,high,low,close,volume"
    assert csv_path.read_text().splitlines()[1].startswith("1735689600123,")
    assert csv_datetime_path.read_text().splitlines()[0] == "time,open,high,low,close,volume"
    assert csv_datetime_path.read_text().splitlines()[1].startswith("2025-01-01 00:00:00.123000+00:00,")
    assert json.loads(json_path.read_text())[0]["timestamp"] == candle.timestamp
    datetime_entry = json.loads(json_datetime_path.read_text())[0]
    assert datetime_entry["time"] == "2025-01-01T00:00:00.123000+00:00"
    assert "timestamp" not in datetime_entry
    assert "NaN" in json_path.read_text()


def __test_generic_reader_supports_delta_chains_and_extra_columns__(tmp_path: Path):
    """The generic decoder follows acyclic delta chains while the append writer stays strict."""
    columns = (
        _raw_descriptor(0, 2, 255, 0, "timestamp"),
        _raw_descriptor(1, 6, 255, 8, "open"),
        _raw_descriptor(4, 5, 1, 16, "close"),
        _raw_descriptor(2, 5, 4, 20, "high"),
        _raw_descriptor(3, 5, 1, 24, "low"),
        _raw_descriptor(5, 6, 255, 28, "volume"),
        _raw_descriptor(255, 6, 255, 36, "spread"),
    )
    record = struct.pack("<qdfffdd", 1_000, 100.0, 0.5, 1.5, -1.0, 10.0, 0.25)
    path = tmp_path / "generic.ohlcv"
    _write_raw_file(path, columns, [record])

    with OHLCVReader(path) as reader:
        assert reader.read(0) == OHLCV(1_000, 100.0, 102.0, 99.0, 100.5, 10.0)
    with pytest.raises(ValueError, match="standard OHLCV profile"):
        OHLCVWriter(path, "1").open()


def __test_schema_validation_rules__():
    """Column roles, names, bases, timestamp, and packed ranges reject malformed schemas."""
    column = ohlcv._Column
    valid = list(ohlcv._make_default_columns())

    with pytest.raises(ValueError, match="column role"):
        ohlcv._validate_columns((column(14, 2, 255, 0, "bad"),), 8)
    invalid_dtype = valid.copy()
    invalid_dtype[1] = column(1, 3, 255, 8, "open")
    with pytest.raises(ValueError, match="column dtype"):
        ohlcv._validate_columns(tuple(invalid_dtype), 36)
    invalid_base = valid.copy()
    invalid_base[2] = column(2, 5, 14, 16, "high")
    with pytest.raises(ValueError, match="delta base"):
        ohlcv._validate_columns(tuple(invalid_base), 36)
    duplicate_role = valid.copy()
    duplicate_role[1] = column(0, 6, 255, 8, "open")
    with pytest.raises(ValueError, match="Duplicate OHLCV column role"):
        ohlcv._validate_columns(tuple(duplicate_role), 36)

    custom_columns = tuple(valid) + (
        column(255, 6, 255, 36, "extra"),
        column(255, 6, 255, 44, "extra"),
    )
    with pytest.raises(ValueError, match="Duplicate custom"):
        ohlcv._validate_columns(custom_columns, 52)

    missing_base = valid.copy()
    missing_base[2] = column(2, 5, 6, 16, "high")
    with pytest.raises(ValueError, match="missing or ambiguous"):
        ohlcv._validate_columns(tuple(missing_base), 36)
    cycle = valid.copy()
    cycle[1] = column(1, 6, 2, 8, "open")
    cycle[2] = column(2, 5, 1, 16, "high")
    with pytest.raises(ValueError, match="cycle"):
        ohlcv._validate_columns(tuple(cycle), 36)

    missing_timestamp = tuple(valid[1:])
    with pytest.raises(ValueError, match="exactly one timestamp"):
        ohlcv._validate_columns(missing_timestamp, 28)
    bad_timestamp = valid.copy()
    bad_timestamp[0] = column(0, 6, 255, 0, "timestamp")
    with pytest.raises(ValueError, match="absolute i64"):
        ohlcv._validate_columns(tuple(bad_timestamp), 36)
    gap = valid.copy()
    gap[1] = column(1, 6, 255, 9, "open")
    with pytest.raises(ValueError, match="without gaps"):
        ohlcv._validate_columns(tuple(gap), 36)
    with pytest.raises(ValueError, match="do not match record_size"):
        ohlcv._validate_columns(tuple(valid), 40)


def __test_column_name_and_descriptor_validation__():
    """Column names require unique nonempty ASCII bytes with canonical NUL padding."""
    assert ohlcv._column_name(b"close" + b"\0" * 13) == "close"
    for raw_name, message in (
        (b"\0" * 18, "cannot be empty"),
        (b"x\0y" + b"\0" * 15, "NUL padding"),
        (b"\xff" + b"\0" * 17, "ASCII"),
    ):
        with pytest.raises(ValueError, match=message):
            ohlcv._column_name(raw_name)

    for name in ("", "a" * 19, "a\0b"):
        with pytest.raises(ValueError, match="Invalid OHLCV column name"):
            ohlcv._pack_descriptor(ohlcv._Column(255, 6, 255, 0, name))
    with pytest.raises(ValueError, match="Invalid OHLCV column name"):
        ohlcv._pack_descriptor(ohlcv._Column(255, 6, 255, 0, "ár"))


@pytest.mark.parametrize(
    ("offset", "replacement", "message"),
    [
        pytest.param(0, b"BADMAGIC", "invalid OHLCV v2 magic", id="bad_magic"),
        pytest.param(8, struct.pack("<H", 3), "major version", id="major_version"),
        pytest.param(10, struct.pack("<H", 2), "minor version", id="minor_version"),
        pytest.param(
            56, struct.pack("<I", 1), "zero or positive together", id="minmove_without_pricescale"
        ),
        pytest.param(22, struct.pack("<H", 2), "header flags", id="unknown_flag"),
        pytest.param(20, struct.pack("<H", 0), "schema cannot be empty", id="no_columns"),
        pytest.param(12, struct.pack("<I", 64), "header_size", id="header_size"),
        pytest.param(16, struct.pack("<I", 0), "record_size", id="record_size"),
        pytest.param(48, struct.pack("<I", 0), "interval_value", id="interval_value"),
        pytest.param(52, b"\x07", "interval unit", id="interval_unit"),
        pytest.param(
            24, struct.pack("<Q", 2), "missing data committed", id="record_count_past_file_end"
        ),
        pytest.param(32, struct.pack("<q", 999), "header timestamps", id="first_timestamp"),
        pytest.param(40, struct.pack("<q", 999), "header timestamps", id="last_timestamp"),
    ],
)
def __test_corrupt_headers_are_rejected__(
    tmp_path: Path, offset: int, replacement: bytes, message: str
):
    """Independent header invariants reject corrupt files before mmap exposure."""
    path = tmp_path / f"corrupt_{offset}_{replacement.hex()}.ohlcv"
    _write_candles(path, [OHLCV(1_000, 1.0, 2.0, 0.0, 1.5, 1.0)])
    _mutate(path, offset, replacement)

    with pytest.raises(ValueError, match=message):
        ohlcv._V2OHLCVReader(path).open()


def __test_header_length_and_dense_edge_corruption__(tmp_path: Path):
    """Short headers, oversized descriptor declarations, and impossible DENSE states fail."""
    short_path = tmp_path / "short.ohlcv"
    short_path.write_bytes(_MAGIC)
    with pytest.raises(ValueError, match="too short"):
        OHLCVReader(short_path).open()

    declared_path = tmp_path / "declared.ohlcv"
    _write_candles(declared_path, [])
    _mutate(declared_path, 12, struct.pack("<I", 232))
    _mutate(declared_path, 20, struct.pack("<H", 7))
    with pytest.raises(ValueError, match="shorter than its declared header"):
        OHLCVReader(declared_path).open()

    empty_dense = tmp_path / "empty_dense.ohlcv"
    _write_candles(empty_dense, [])
    _mutate(empty_dense, 22, struct.pack("<H", 1))
    with pytest.raises(ValueError, match="empty OHLCV files cannot be marked DENSE"):
        OHLCVReader(empty_dense).open()

    empty_timestamp = tmp_path / "empty_timestamp.ohlcv"
    _write_candles(empty_timestamp, [])
    _mutate(empty_timestamp, 32, struct.pack("<q", 1))
    with pytest.raises(ValueError, match="zero first and last"):
        OHLCVReader(empty_timestamp).open()

    one_dense = tmp_path / "one_dense.ohlcv"
    _write_candles(one_dense, [OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0)])
    _mutate(one_dense, 22, struct.pack("<H", 1))
    with pytest.raises(ValueError, match="one-record"):
        OHLCVReader(one_dense).open()


def __test_corrupt_descriptor_names_are_rejected__(tmp_path: Path):
    """Descriptor names reject empty, non-ASCII, and nonzero bytes after the first NUL."""
    cases = [
        (b"\0" * 18, "cannot be empty"),
        (b"\xff" + b"\0" * 17, "ASCII"),
        (b"ts\0x" + b"\0" * 14, "NUL padding"),
    ]
    for index, (raw_name, message) in enumerate(cases):
        path = tmp_path / f"descriptor_name_{index}.ohlcv"
        _write_candles(path, [])
        _mutate(path, 64 + 6, raw_name)
        with pytest.raises(ValueError, match=message):
            OHLCVReader(path).open()
