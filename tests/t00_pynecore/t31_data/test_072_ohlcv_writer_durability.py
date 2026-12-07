"""
OHLCV v2 writer appends, publication order and crash durability.
"""
import os
from pathlib import Path

import pytest

import pynecore.core.ohlcv as ohlcv
from pynecore.core.ohlcv import OHLCVReader, OHLCVWriter, record_count
from pynecore.types.ohlcv import OHLCV

from ._ohlcv_helpers import _header, _HEADER_SIZE, _write_candles


def __test_truncated_tail_is_ignored_and_recovered_on_append__(tmp_path: Path):
    """A partial uncommitted record is ignored by readers and removed by append-open."""
    path = tmp_path / "truncated.ohlcv"
    candles = [
        OHLCV(1_000, 1.0, 2.0, 0.0, 1.5, 1.0),
        OHLCV(2_000, 2.0, 3.0, 1.0, 2.5, 2.0),
    ]
    _write_candles(path, candles, "1S")
    committed_size = path.stat().st_size
    with path.open("ab") as file:
        file.write(b"power-cut-tail")

    with OHLCVReader(path) as reader:
        assert reader.size == 2
        assert list(reader) == candles
    assert path.stat().st_size == committed_size + len(b"power-cut-tail")

    appended = OHLCV(3_000, 3.0, 4.0, 2.0, 3.5, 3.0)
    with OHLCVWriter(path, "1S") as writer:
        assert path.stat().st_size == committed_size
        writer.write(appended)
    assert path.stat().st_size == committed_size + 36
    with OHLCVReader(path) as reader:
        assert list(reader) == candles + [appended]


def __test_append_updates_authoritative_header__(tmp_path: Path):
    """Reopening for append publishes the new count and actual last timestamp."""
    path = tmp_path / "append.ohlcv"
    first = OHLCV(1_000, 1.0, 2.0, 0.0, 1.5, 1.0)
    second = OHLCV(8_000, 2.0, 3.0, 1.0, 2.5, 2.0)
    _write_candles(path, [first], "1S")

    with OHLCVWriter(path, "1S") as writer:
        writer.write(second)
        assert writer.size == 2
        assert writer.start_timestamp == first.timestamp
        assert writer.end_timestamp == second.timestamp

    header = _header(path)
    assert header[7] == 2
    assert header[8] == first.timestamp
    assert header[9] == second.timestamp
    with OHLCVReader(path) as reader:
        assert list(reader) == [first, second]


@pytest.mark.parametrize(
    ("candle", "message"),
    [
        pytest.param(
            OHLCV(999, 1.0, 2.0, 0.0, 1.5, 1.0), "the timestamp 999 follows 1000",
            id="timestamp_goes_back",
        ),
        pytest.param(
            OHLCV(1_000, 1.0, 2.0, 0.0, 1.5, 1.0), "the timestamp 1000 is there twice",
            id="timestamp_repeats",
        ),
        pytest.param(
            OHLCV(2_000, 10.0, 9.0, 8.0, 10.0, 1.0), "is below its open or close",
            id="high_below_body",
        ),
        pytest.param(
            OHLCV(2_000, 10.0, 11.0, 10.5, 10.0, 1.0), "is above its open or close",
            id="low_above_body",
        ),
    ],
)
def __test_invalid_append_is_rejected__(tmp_path: Path, candle: OHLCV, message: str):
    """Timestamp ordering and OHLC invariants reject malformed appends."""
    path = tmp_path / "reject.ohlcv"
    first = OHLCV(1_000, 1.0, 2.0, 0.0, 1.5, 1.0)
    _write_candles(path, [first], "1S")

    with OHLCVWriter(path, "1S") as writer:
        with pytest.raises(ValueError, match=message):
            writer.write(candle)
        assert writer.size == 1
    with OHLCVReader(path) as reader:
        assert list(reader) == [first]


def __test_writer_state_machine_and_one_shot_truncate__(tmp_path: Path):
    """Closed operations fail, open/close are idempotent, and truncate-on-open is one-shot."""
    path = tmp_path / "state.ohlcv"
    path.write_bytes(b"not an OHLCV file")
    writer = OHLCVWriter(path, "1", truncate=True)
    with pytest.raises(RuntimeError, match="not open"):
        writer.write(OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0))
    with pytest.raises(RuntimeError, match="not open"):
        writer.truncate()

    assert writer.open() is writer
    assert writer.open() is writer
    writer.write(OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0))
    writer.close()
    writer.close()
    assert writer.open() is writer
    assert writer.size == 1
    writer.truncate()
    assert writer.size == 0
    writer.close()

    with OHLCVReader(path) as reader:
        assert reader.size == 0


def __test_failed_initial_writer_open_closes_and_can_retry__(tmp_path: Path, monkeypatch):
    """A failed empty-file fsync releases the handle and preserves create-on-retry state."""
    path = tmp_path / "writer_retry.ohlcv"
    writer = OHLCVWriter(path, "1")
    real_fsync = os.fsync
    failed = False

    def fail_once(fd: int) -> None:
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("injected fsync failure")
        real_fsync(fd)

    monkeypatch.setattr(ohlcv.os, "fsync", fail_once)
    with pytest.raises(OSError, match="injected fsync failure"):
        writer.open()

    assert writer.open() is writer
    writer.close()
    with OHLCVReader(path) as reader:
        assert reader.size == 0


def __test_period_mismatch_rejects_append_without_modifying_file__(tmp_path: Path):
    """Append requires the exact canonical period declared by the file header."""
    path = tmp_path / "period_mismatch.ohlcv"
    _write_candles(path, [OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0)], "1")
    before = path.read_bytes()

    writer = OHLCVWriter(path, "5")
    with pytest.raises(ValueError, match="the file holds 1 bars, not 5"):
        writer.open()
    writer.close()
    assert path.read_bytes() == before


def __test_record_and_header_publication_order__(tmp_path: Path, monkeypatch):
    """A record fsync completes before the authoritative header count is published."""
    path = tmp_path / "order.ohlcv"
    writer = OHLCVWriter(path, "1", truncate=True).open()
    events: list[str] = []
    real_pwrite = ohlcv._pwrite
    real_fsync = os.fsync

    def tracking_pwrite(fd: int, data: bytes, offset: int) -> int:
        events.append("record" if offset == _HEADER_SIZE else "header")
        return real_pwrite(fd, data, offset)

    def tracking_fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    monkeypatch.setattr(ohlcv, "_pwrite", tracking_pwrite)
    monkeypatch.setattr(ohlcv.os, "fsync", tracking_fsync)
    writer.write(OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0))
    assert events == ["record", "fsync", "header", "fsync"]
    writer.close()


def __test_positional_io_fallback_round_trip__(tmp_path: Path, monkeypatch):
    """The seek-based Windows fallback covers writing, probing, and reading."""
    path = tmp_path / "positional_fallback.ohlcv"
    candles = [
        OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0),
        OHLCV(60_000, 2.0, 3.0, 1.0, 2.5, 2.0),
    ]
    monkeypatch.setattr(ohlcv, "_HAS_POSITIONAL_IO", False)

    _write_candles(path, candles)
    assert record_count(path) == 2
    with OHLCVReader(path) as reader:
        assert list(reader) == candles


def __test_short_record_write_is_never_published__(tmp_path: Path, monkeypatch):
    """A short record pwrite leaves both in-memory and on-disk record counts unchanged."""
    path = tmp_path / "short_record.ohlcv"
    writer = OHLCVWriter(path, "1", truncate=True).open()
    real_pwrite = ohlcv._pwrite

    def short_record(fd: int, data: bytes, offset: int) -> int:
        if offset == _HEADER_SIZE:
            return len(data) - 1
        return real_pwrite(fd, data, offset)

    monkeypatch.setattr(ohlcv, "_pwrite", short_record)
    with pytest.raises(OSError, match="complete OHLCV record"):
        writer.write(OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0))
    assert writer.size == 0
    writer.close()
    with OHLCVReader(path) as reader:
        assert reader.size == 0


def __test_short_header_write_leaves_record_as_uncommitted_tail__(tmp_path: Path, monkeypatch):
    """A short header pwrite cannot expose the already durable record bytes."""
    path = tmp_path / "short_header.ohlcv"
    writer = OHLCVWriter(path, "1", truncate=True).open()
    real_pwrite = ohlcv._pwrite

    shortened = False

    def short_header(fd: int, data: bytes, offset: int) -> int:
        nonlocal shortened
        if offset == 0 and len(data) == 64 and not shortened:
            shortened = True
            return real_pwrite(fd, data[:-1], offset)
        return real_pwrite(fd, data, offset)

    monkeypatch.setattr(ohlcv, "_pwrite", short_header)
    with pytest.raises(OSError, match="complete OHLCV header"):
        writer.write(OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0))
    assert writer.size == 0
    writer.close()
    assert path.stat().st_size == _HEADER_SIZE + 36
    with OHLCVReader(path) as reader:
        assert reader.size == 0


def __test_partial_header_rollback_preserves_the_previous_commit__(tmp_path: Path, monkeypatch):
    """A real 32-byte header prefix is rolled back to the prior committed metadata."""
    path = tmp_path / "partial_header_rollback.ohlcv"
    first = OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0)
    second = OHLCV(60_000, 2.0, 3.0, 1.0, 2.5, 2.0)
    _write_candles(path, [first])
    writer = OHLCVWriter(path, "1").open()
    real_pwrite = ohlcv._pwrite
    shortened = False

    def short_header(fd: int, data: bytes, offset: int) -> int:
        nonlocal shortened
        if offset == 0 and len(data) == 64 and not shortened:
            shortened = True
            return real_pwrite(fd, data[:32], offset)
        return real_pwrite(fd, data, offset)

    monkeypatch.setattr(ohlcv, "_pwrite", short_header)
    with pytest.raises(OSError, match="complete OHLCV header"):
        writer.write(second)
    assert writer.size == 1
    writer.close()
    with OHLCVReader(path) as reader:
        assert list(reader) == [first]


def __test_batched_publishes_once_at_the_end__(tmp_path: Path):
    """Inside the block the file still names the records it named before it."""
    path = tmp_path / "batched.ohlcv"
    candles = [OHLCV(i * 60_000, 1.0, 2.0, 0.0, 1.5, 1.0) for i in range(4)]
    with OHLCVWriter(path, "1", truncate=True) as writer:
        writer.write(candles[0])
        assert record_count(path) == 1

        with writer.batched():
            for candle in candles[1:]:
                writer.write(candle)
            # The records are on disk, but the header still counts only the first
            assert writer.size == 4
            assert record_count(path) == 1

        assert record_count(path) == 4

    with OHLCVReader(path) as reader:
        assert reader.size == 4
        assert [candle.timestamp for candle in reader] == [0, 60_000, 120_000, 180_000]


def __test_batched_publishes_what_a_failed_block_wrote__(tmp_path: Path):
    """A block left through an exception still commits the bars it managed to write."""
    path = tmp_path / "batched_raise.ohlcv"
    with OHLCVWriter(path, "1", truncate=True) as writer:
        with pytest.raises(ValueError):
            with writer.batched():
                writer.write(OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0))
                writer.write(OHLCV(60_000, 1.0, 2.0, 0.0, 1.5, 1.0))
                # Not strictly increasing — rejected before anything is written
                writer.write(OHLCV(60_000, 1.0, 2.0, 0.0, 1.5, 1.0))

        assert record_count(path) == 2

    with OHLCVReader(path) as reader:
        assert reader.size == 2


def __test_long_batch_publishes_in_slices__(tmp_path: Path, monkeypatch):
    """A batch publishes every full slice of pending records, not only at its end."""
    monkeypatch.setattr(ohlcv, "_BATCH_PUBLISH_RECORDS", 3)
    path = tmp_path / "batch_slices.ohlcv"
    with OHLCVWriter(path, "1", truncate=True) as writer:
        with writer.batched():
            for i in range(7):
                writer.write(OHLCV(i * 60_000, 1.0, 2.0, 0.0, 1.5, 1.0))
                assert record_count(path) == (i + 1) // 3 * 3
        assert record_count(path) == 7


def __test_reopen_drops_an_unpublished_batch_tail__(tmp_path: Path, monkeypatch):
    """A crash mid-batch leaves a tail the next open truncates away."""
    path = tmp_path / "batch_tail.ohlcv"
    with OHLCVWriter(path, "1", truncate=True) as writer:
        writer.write(OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0))

    published_size = path.stat().st_size

    writer = OHLCVWriter(path, "1")
    with writer:
        # Stands in for the power loss: the records reach the file, the header
        # naming them never does.
        monkeypatch.setattr(OHLCVWriter, "_publish", lambda self: None)
        with writer.batched():
            writer.write(OHLCV(60_000, 1.0, 2.0, 0.0, 1.5, 1.0))
            writer.write(OHLCV(120_000, 1.0, 2.0, 0.0, 1.5, 1.0))

    assert path.stat().st_size > published_size
    assert record_count(path) == 1

    monkeypatch.undo()
    with OHLCVWriter(path, "1") as reopened:
        assert reopened.size == 1
    assert path.stat().st_size == published_size


def __test_failed_header_sync_restores_the_published_count__(tmp_path: Path, monkeypatch):
    """A header that reaches the disk but cannot be synced is rolled back."""
    path = tmp_path / "header_sync.ohlcv"
    with OHLCVWriter(path, "1", truncate=True) as writer:
        writer.write(OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0, extra_fields={"tag": "one"}))

    real_pwrite = ohlcv._pwrite  # noqa
    real_fsync = os.fsync
    header_written: list[int] = []
    failed: list[int] = []

    def tracking_pwrite(fd: int, data: bytes, offset: int) -> int:
        written = real_pwrite(fd, data, offset)
        if offset == 0:
            header_written.append(fd)
        return written

    def failing_fsync(fd: int) -> None:
        # Only the sync that would make the freshly written header durable fails;
        # the sidecar, the record bytes and the restoring write all sync normally.
        if header_written and not failed:
            failed.append(fd)
            raise OSError("simulated header sync failure")
        real_fsync(fd)

    with OHLCVWriter(path, "1") as writer:
        monkeypatch.setattr(ohlcv, "_pwrite", tracking_pwrite)
        monkeypatch.setattr(ohlcv.os, "fsync", failing_fsync)
        with pytest.raises(OSError, match="simulated header sync failure"):
            writer.write(OHLCV(60_000, 1.0, 2.0, 0.0, 1.5, 1.0, extra_fields={"tag": "two"}))
        monkeypatch.undo()
        assert failed
        assert writer.size == 1
        assert record_count(path) == 1

    assert record_count(path) == 1
    with OHLCVReader(path) as reader:
        assert reader.size == 1
        assert reader.read(0).extra_fields == {"tag": "one"}


def __test_failed_header_restore_keeps_the_committed_pair__(tmp_path: Path, monkeypatch):
    """When the previous header cannot be restored, nothing is disowned or trimmed."""
    path = tmp_path / "header_restore.ohlcv"
    with OHLCVWriter(path, "1", truncate=True) as writer:
        writer.write(OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0, extra_fields={"tag": "one"}))

    real_pwrite = ohlcv._pwrite  # noqa
    real_fsync = os.fsync
    header_written: list[int] = []

    def tracking_pwrite(fd: int, data: bytes, offset: int) -> int:
        written = real_pwrite(fd, data, offset)
        if offset == 0:
            header_written.append(fd)
        return written

    def failing_fsync(fd: int) -> None:
        # Every sync after the first header write fails, so the restoring write is
        # not durable either.
        if header_written:
            raise OSError("simulated persistent sync failure")
        real_fsync(fd)

    with OHLCVWriter(path, "1") as writer:
        monkeypatch.setattr(ohlcv, "_pwrite", tracking_pwrite)
        monkeypatch.setattr(ohlcv.os, "fsync", failing_fsync)
        with pytest.raises(OSError, match="simulated persistent sync failure"):
            writer.write(OHLCV(60_000, 1.0, 2.0, 0.0, 1.5, 1.0, extra_fields={"tag": "two"}))
        monkeypatch.undo()
        # The header may still name the second bar, so its sidecar row stays with it.
        assert writer.size == 2
        with pytest.raises(RuntimeError, match="could not be restored"):
            writer.write(OHLCV(120_000, 1.0, 2.0, 0.0, 1.5, 1.0))

    extra_rows = (tmp_path / "header_restore.extra.csv").read_text().splitlines()
    assert len(extra_rows) == 3
    assert extra_rows[-1].endswith("two")


def __test_extra_rows_are_synced_before_the_header__(tmp_path: Path, monkeypatch):
    """The sidecar rows are durable before the header names the records they describe."""
    path = tmp_path / "extra_sync.ohlcv"
    real_fsync = os.fsync
    synced: list[int] = []

    def recording_fsync(fd: int) -> None:
        synced.append(fd)
        real_fsync(fd)

    with OHLCVWriter(path, "1", truncate=True) as writer:
        writer.write(OHLCV(0, 1.0, 2.0, 0.0, 1.5, 1.0, extra_fields={"tag": "one"}))
        monkeypatch.setattr(ohlcv.os, "fsync", recording_fsync)
        writer.write(OHLCV(60_000, 1.0, 2.0, 0.0, 1.5, 1.0, extra_fields={"tag": "two"}))
        monkeypatch.undo()
        binary_fd = writer._file.fileno()  # noqa
        extra_fd = writer._extra_file.fileno()  # noqa

    assert extra_fd in synced
    assert binary_fd in synced
    assert synced.index(extra_fd) < synced.index(binary_fd)
