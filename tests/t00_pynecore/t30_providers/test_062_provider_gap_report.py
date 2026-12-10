"""
Tests for ``pyne run`` provider-mode bar-count coverage reporting.

When a ``-N bars`` download cannot reach the requested count, the retry loop
must localize the shortfall precisely: distinguish a venue history-horizon
limit from in-session holes (incomplete pagination / omitted ticks) and name
the missing intervals, instead of a vague sparse-coverage count.
"""
from datetime import date, datetime, time, UTC
from types import SimpleNamespace

from pynecore.core.provider_download import (
    _MAX_LISTED_INTERVALS,
    _missing_slots,
    _classify_missing_slots,
    _coverage_report,
    _merge_intervals,
    _format_missing_report,
)
from pynecore.core.syminfo import SymInfoInterval


TF = 60  # one-minute grid


def _ts(y, mo, d, h, mi) -> int:
    return int(datetime(y, mo, d, h, mi, tzinfo=UTC).timestamp())


def __test_missing_slots_finds_interior_hole__():
    """A single absent slot on the real-bar grid is reported, aligned to phase."""
    anchor = _ts(2025, 1, 6, 10, 4)
    real = [anchor - 4 * TF, anchor - 3 * TF, anchor - 1 * TF, anchor]
    missing = _missing_slots(real, anchor - 4 * TF, anchor + TF, TF)
    assert missing == [anchor - 2 * TF]


def __test_missing_slots_finds_trailing_closed_slots__():
    """Slots that closed after the newest real bar are missing; the still-open one is not."""
    newest = _ts(2025, 1, 6, 10, 4)
    real = [newest - 2 * TF, newest - TF, newest]
    # The window ends 30 s into the 10:07 slot: 10:05 and 10:06 closed without a bar.
    end = newest + 3 * TF + 30
    missing = _missing_slots(real, newest - 2 * TF, end, TF)
    assert missing == [newest + TF, newest + 2 * TF]


def __test_missing_slots_empty_without_real_bars__():
    """No real bars → grid phase unknown → nothing reported."""
    assert _missing_slots([], 0, 1000, TF) == []


def __test_classify_24x7_all_in_session__():
    """A symbol with no opening_hours treats every hole as an anomaly."""
    syminfo = SimpleNamespace(opening_hours=[], timezone="UTC", session_corrections={})
    slots = [_ts(2025, 1, 6, 3, 0), _ts(2025, 1, 6, 10, 0)]
    in_session, closed = _classify_missing_slots(slots, syminfo, TF)
    assert in_session == slots
    assert closed == []


def __test_classify_splits_by_session__():
    """Holes inside a session are anomalies; out-of-hours holes are expected."""
    # Monday 09:00-17:00 UTC session.
    syminfo = SimpleNamespace(
        opening_hours=[SymInfoInterval(day=0, start=time(9, 0), end=time(17, 0))],
        timezone="UTC",
        session_corrections={},
    )
    in_slot = _ts(2025, 1, 6, 10, 0)   # Monday 10:00 — open
    out_slot = _ts(2025, 1, 6, 3, 0)   # Monday 03:00 — closed
    in_session, closed = _classify_missing_slots([out_slot, in_slot], syminfo, TF)
    assert in_session == [in_slot]
    assert closed == [out_slot]


def __test_classify_session_boundaries_use_half_open_slots__():
    """A slot ending at open is closed; the first slot starting at open is live."""
    syminfo = SimpleNamespace(
        opening_hours=[SymInfoInterval(day=0, start=time(9, 0), end=time(17, 0))],
        timezone="UTC",
        session_corrections={},
    )
    pre_open = _ts(2025, 1, 6, 8, 59)
    first_open = _ts(2025, 1, 6, 9, 0)
    last_open = _ts(2025, 1, 6, 16, 59)
    first_closed = _ts(2025, 1, 6, 17, 0)

    in_session, closed = _classify_missing_slots(
        [pre_open, first_open, last_open, first_closed], syminfo, TF,
    )

    assert in_session == [first_open, last_open]
    assert closed == [pre_open, first_closed]


def __test_merge_intervals_coalesces_runs__():
    """Consecutive grid slots collapse into half-open ``[start, end)`` runs."""
    base = _ts(2025, 1, 6, 10, 0)
    slots = [base, base + TF, base + 5 * TF]
    assert _merge_intervals(slots, TF) == [
        (base, base + 2 * TF),
        (base + 5 * TF, base + 6 * TF),
    ]


def __test_format_reports_horizon__():
    """The horizon case names the oldest available bar and the count deficit."""
    oldest = _ts(2025, 1, 6, 9, 0)
    msg = _format_missing_report(
        bar_count=1500, real_bars=1473, oldest_ts=oldest,
        in_session=[], closed=[], tf_seconds=TF, horizon_reached=True,
    )
    assert "1500" in msg and "1473" in msg
    assert "horizon" in msg.lower()
    assert "2025-01-06 09:00" in msg


def __test_format_reports_in_session_gap__():
    """In-session holes surface as a distinct, exact-interval anomaly line."""
    slot = _ts(2025, 1, 6, 10, 0)
    msg = _format_missing_report(
        bar_count=1500, real_bars=1499, oldest_ts=slot,
        in_session=[slot], closed=[], tf_seconds=TF, horizon_reached=False,
    )
    assert "in-session" in msg.lower()
    assert "2025-01-06 10:00" in msg


def __test_classify_honours_session_corrections__():
    """A holiday correction turns an in-session hole into an expected closed gap."""
    syminfo = SimpleNamespace(
        opening_hours=[SymInfoInterval(day=0, start=time(9, 0), end=time(17, 0))],
        timezone="UTC",
        # Monday 2025-01-06 closes early at 12:00.
        session_corrections={
            date(2025, 1, 6): (SymInfoInterval(day=0, start=time(9, 0), end=time(12, 0)),),
        },
    )
    morning = _ts(2025, 1, 6, 10, 0)
    afternoon = _ts(2025, 1, 6, 14, 0)
    in_session, closed = _classify_missing_slots([morning, afternoon], syminfo, TF)
    assert in_session == [morning]
    assert closed == [afternoon]


def __test_coverage_report_horizon_skips_slots_before_oldest_bar__():
    """At the history horizon, slots older than the oldest real bar are not reported."""
    hour = 3600
    syminfo = SimpleNamespace(opening_hours=[], timezone="UTC", session_corrections={})
    window_from = _ts(2025, 1, 6, 0, 0)
    oldest = _ts(2025, 1, 7, 0, 0)
    hole = _ts(2025, 1, 7, 12, 0)
    real_ms = [ts * 1000 for ts in range(oldest, oldest + 24 * hour, hour) if ts != hole]

    def report(horizon_reached: bool) -> str:
        return _coverage_report(
            bar_count=48, real_ts=real_ms, window_from_ts=window_from * 1000,
            window_to_ts=(oldest + 24 * hour) * 1000, syminfo=syminfo,
            tf_seconds=hour, horizon_reached=horizon_reached,
        )

    at_horizon = report(True)
    assert "horizon reached" in at_horizon and "2025-01-07 00:00Z" in at_horizon
    assert "1 in-session slot(s) missing" in at_horizon
    assert "2025-01-07 12:00..2025-01-07 13:00Z" in at_horizon
    # The interior hole is not attributed to the horizon as well.
    assert "24 of the 25 missing bar(s) predate" in at_horizon
    assert "2025-01-06" not in at_horizon

    # Without the horizon the slots before the oldest bar stay unexplained holes.
    retries_exhausted = report(False)
    assert "horizon" not in retries_exhausted.lower()
    assert "25 in-session slot(s) missing" in retries_exhausted
    assert "2025-01-06 00:00..2025-01-07 00:00Z" in retries_exhausted


def __test_format_caps_listed_intervals__():
    """Each interval list stops after the cap and counts the intervals it leaves out."""
    base = _ts(2025, 1, 6, 10, 0)
    # Every other slot missing: each missing slot is an interval of its own.
    exact = [base + 2 * i * TF for i in range(_MAX_LISTED_INTERVALS)]
    msg = _format_missing_report(
        bar_count=100, real_bars=90, oldest_ts=base,
        in_session=exact, closed=[], tf_seconds=TF, horizon_reached=False,
    )
    assert "more interval" not in msg
    assert msg.count("..") == _MAX_LISTED_INTERVALS

    extra = 7
    over = [base + 2 * i * TF for i in range(_MAX_LISTED_INTERVALS + extra)]
    msg = _format_missing_report(
        bar_count=100, real_bars=90, oldest_ts=base,
        in_session=[], closed=over, tf_seconds=TF, horizon_reached=False,
    )
    assert f"{len(over)} slot(s) fall in known-closed sessions" in msg
    assert f"... and {extra} more interval(s)" in msg
    assert "2025-01-06 10:00..2025-01-06 10:01Z" in msg
    assert "2025-01-06 10:08..2025-01-06 10:09Z" in msg
    assert "2025-01-06 10:10" not in msg  # the sixth interval is summarized, not listed


def __test_format_stays_short_for_a_long_request__():
    """A 20000-slot shortfall in 10000 separate holes still yields a short warning."""
    base = _ts(2025, 1, 6, 0, 0)
    slots = [base + 2 * i * TF for i in range(10000)]
    msg = _format_missing_report(
        bar_count=20000, real_bars=10000, oldest_ts=base,
        in_session=slots, closed=slots, tf_seconds=TF, horizon_reached=False,
    )
    assert "... and 9995 more interval(s)" in msg
    assert len(msg) < 800
