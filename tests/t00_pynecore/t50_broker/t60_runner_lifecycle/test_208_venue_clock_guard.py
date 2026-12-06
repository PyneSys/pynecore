"""
The venue clock guard of a live broker run, without network and without sleeping.

A live bot needs a local clock that agrees with the venue's: a broker plugin
judges which side of a write a stop fill fell on by the venue's timestamps.
:class:`~pynecore.core.broker.clock_guard.VenueClockGuard` measures the local
clock against the venue's time a plugin reads
(:meth:`~pynecore.core.plugin.broker.BrokerPlugin.fetch_venue_time`), keeps
the stretches of local time in which the offset was proven small, and gives
the plugin the narrow bound only inside them. These tests drive it with an
injected wall and monotonic clock, an injected sleeper that only moves that
clock, and a scripted venue.
"""
import asyncio
import logging
import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import pytest

from pynecore.core.broker.clock_guard import (
    CLOCK_BOUND_FRESH_S,
    CLOCK_CHECK_INTERVAL_S,
    CLOCK_CONFIRM_SAMPLES,
    CLOCK_DRIFT_MARGIN_MS,
    CLOCK_FRAME_TICK_S,
    CLOCK_OFFSET_CAUSE,
    CLOCK_OFFSET_MAX_MS,
    CLOCK_OUTAGE_REMINDER_S,
    CLOCK_STARTUP_SAMPLES,
    ClockMeasurement,
    ClockVerdict,
    VenueClockGuard,
    VenueTimeUnreadableError,
    judge,
)
from pynecore.core.broker.exceptions import ExchangeConnectionError
from pynecore.core.broker.models import QuarantineKind, VenueTime
from pynecore.core.plugin.broker import BrokerPlugin

#: The narrow bound the guard hands the plugin inside a proven stretch
BOUND_MS = CLOCK_OFFSET_MAX_MS + CLOCK_DRIFT_MARGIN_MS


class _Clock:
    """A local wall and monotonic clock that move only when told to."""

    def __init__(self) -> None:
        self.wall_ms = 1_764_000_000_000.0
        self.mono_s = 5_000.0
        self.sleeps: list[float] = []

    def wall(self) -> float:
        return self.wall_ms

    def mono(self) -> float:
        return self.mono_s

    def advance(self, seconds: float) -> None:
        """Both clocks move on together, as time passes."""
        self.wall_ms += seconds * 1000.0
        self.mono_s += seconds

    def step(self, ms: float) -> None:
        """Only the wall clock jumps (an NTP step, a manual set)."""
        self.wall_ms += ms

    async def sleep(self, seconds: float) -> None:
        """The guard's pacing sleep: time passes, nothing waits."""
        self.sleeps.append(seconds)
        self.advance(seconds)


#: One scripted venue answer: ``(offset_ms, rtt_ms, resolution_ms)``, an
#: exception to raise, or ``None`` (the plugin cannot read the venue time)
_Answer = tuple[float, float, int] | BaseException | None


class _Venue:
    """A venue whose clock runs ``offset_ms`` ahead of the local one.

    Each answer takes ``rtt_ms`` of local time; the venue stamps it at the
    middle of the round trip and truncates the stamp to its resolution.
    The last answer repeats once the script is used up.
    """

    def __init__(self, clock: _Clock, answers: list[_Answer]) -> None:
        self.clock = clock
        self.answers = answers
        self.calls = 0

    async def fetch(self) -> VenueTime | None:
        self.calls += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, BaseException):
            raise answer
        if answer is None:
            return None
        offset_ms, rtt_ms, resolution_ms = answer
        self.clock.advance(rtt_ms / 2000.0)
        venue_ms = self.clock.wall_ms + offset_ms
        server_ms = int(math.floor(venue_ms / resolution_ms) * resolution_ms)
        self.clock.advance(rtt_ms / 2000.0)
        return VenueTime(server_ms=server_ms, resolution_ms=resolution_ms)


class _Engine:
    """Records the quarantine requests the guard makes."""

    def __init__(self) -> None:
        self.latched: list[tuple[str, dict | None, QuarantineKind, str | None]] = []
        self.released: list[tuple[str, str]] = []

    def record_quarantine(self, reason: str, context: dict | None = None, *,
                          kind: QuarantineKind = QuarantineKind.ENTRY_BLOCK,
                          cause: str | None = None) -> bool:
        self.latched.append((reason, context, kind, cause))
        return True

    def end_quarantine_cause(self, cause: str, resolution: str) -> bool:
        self.released.append((cause, resolution))
        return True


def __test_helper_guard(answers: list[_Answer]) -> tuple[VenueClockGuard, _Clock, _Venue, _Engine]:
    clock = _Clock()
    venue = _Venue(clock, answers)
    engine = _Engine()
    guard = VenueClockGuard(
        venue.fetch, venue="Mock", quarantine_sink=engine.record_quarantine,
        release_sink=engine.end_quarantine_cause, wall_ms=clock.wall, mono_s=clock.mono,
        sleep=clock.sleep,
    )
    return guard, clock, venue, engine


def __test_helper_measure(guard: VenueClockGuard, samples: int) -> ClockMeasurement:
    measurement = asyncio.run(guard.measure(samples))
    assert measurement is not None
    return measurement


def __test_helper_start(guard: VenueClockGuard) -> float:
    """Measure and record a holding one-sample series; return where its stretch starts (wall ms)."""
    measurement = __test_helper_measure(guard, 1)
    assert guard.record(measurement) is ClockVerdict.HOLDS
    return measurement.wall_ms


def __test_helper_answers(verdicts: str) -> list[_Answer]:
    """Answers by letter: ``h`` holds, ``v`` violated, ``c`` connection fault.

    Every series begins with a warm-up read whose answer is thrown away, so a
    series of ``n`` samples takes ``n + 1`` letters.
    """
    table: dict[str, Callable[[], _Answer]] = {
        'h': lambda: (5.0, 20.0, 1),
        'v': lambda: (3_000.0, 20.0, 1),
        'c': lambda: ExchangeConnectionError("venue down"),
    }
    return [table[letter]() for letter in verdicts]


# === The capability ===


def __test_the_base_plugin_reads_no_venue_time__():
    """A plugin that does not override the capability reports the venue time unknown."""
    plugin = cast(BrokerPlugin, SimpleNamespace())
    assert asyncio.run(BrokerPlugin.fetch_venue_time(plugin)) is None
    assert BrokerPlugin.venue_clock_bound_ms is None


def __test_venue_time_defaults_to_millisecond_resolution__():
    """A venue time without a stated resolution is read at millisecond resolution."""
    assert VenueTime(server_ms=1).resolution_ms == 1


# === Measurement ===


def __test_a_series_intersects_its_sample_intervals__():
    """Each sample bounds the offset by its round trip; the series keeps the common part."""
    guard, _, venue, _ = __test_helper_guard([
        (0.0, 0.0, 1), (100.0, 300.0, 1), (100.0, 20.0, 1), (100.0, 100.0, 1),
    ])
    measurement = __test_helper_measure(guard, 3)
    assert venue.calls == 1 + 3
    # The 20 ms sample is the tightest: [100 - 10, 100 + 10 + 1]
    assert measurement.lo_ms == pytest.approx(90.0)
    assert measurement.hi_ms == pytest.approx(111.0)


def __test_the_warm_up_read_is_not_counted__():
    """A cold connection's slow, biased first answer never enters the series."""
    guard, _, venue, _ = __test_helper_guard([(2_000.0, 900.0, 1), (5.0, 20.0, 1)])
    measurement = __test_helper_measure(guard, 2)
    assert venue.calls == 1 + 2
    assert measurement.lo_ms == pytest.approx(-5.0)
    assert measurement.hi_ms == pytest.approx(16.0)


def __test_a_failed_warm_up_read_does_not_fail_the_series__():
    """A failed warm-up read does not fail the measurement series."""
    guard, _, _, _ = __test_helper_guard([ExchangeConnectionError("cold"), (5.0, 20.0, 1)])
    assert __test_helper_measure(guard, 2).verdict is ClockVerdict.HOLDS


def __test_inconsistent_samples_leave_an_empty_interval__():
    """Samples that share no offset (a clock step inside the series) decide nothing."""
    guard, _, _, _ = __test_helper_guard([
        (0.0, 0.0, 1), (100.0, 20.0, 1), (400.0, 20.0, 1),
    ])
    measurement = __test_helper_measure(guard, 2)
    assert measurement.empty
    assert measurement.verdict is ClockVerdict.UNDECIDED


def __test_a_local_step_inside_a_series_proves_nothing__():
    """Samples taken on both sides of a local step are never intersected into a false proof.

    The venue's clock agrees with the local one until the local clock steps
    900 ms forward after the first counted read. Intersected as they are, the
    1000 ms round trips would leave [-500, -400]: a false HOLDS of a clock that
    is now 900 ms ahead.
    """
    clock = _Clock()
    venue = _Venue(clock, [(0.0, 1000.0, 1), (0.0, 1000.0, 1), (-900.0, 1000.0, 1)])
    engine = _Engine()

    async def fetch() -> VenueTime | None:
        answer = await venue.fetch()
        if venue.calls == 2:
            clock.step(900.0)
        return answer

    guard = VenueClockGuard(
        fetch, venue="Mock", quarantine_sink=engine.record_quarantine,
        release_sink=engine.end_quarantine_cause, wall_ms=clock.wall, mono_s=clock.mono,
        sleep=clock.sleep,
    )
    measurement = __test_helper_measure(guard, CLOCK_STARTUP_SAMPLES)
    assert measurement.verdict is ClockVerdict.UNDECIDED
    assert guard.record(measurement) is ClockVerdict.UNDECIDED
    now = int(clock.wall_ms)
    assert guard.bound(now - 1, now) is None


def __test_a_millisecond_source_is_read_back_to_back__():
    """A millisecond venue clock is sampled back to back, without sleeping."""
    guard, clock, _, _ = __test_helper_guard([(5.0, 20.0, 1)])
    __test_helper_measure(guard, CLOCK_STARTUP_SAMPLES)
    assert clock.sleeps == []


def __test_a_coarse_source_is_paced_across_its_resolution__():
    """Samples of a whole-second source fall on different sub-second phases."""
    guard, clock, _, _ = __test_helper_guard([(37.0, 20.0, 1000)])
    __test_helper_measure(guard, 5)
    assert clock.sleeps == [pytest.approx(0.2)] * 4


@pytest.mark.parametrize("offset_ms, verdict", [
    (37.0, ClockVerdict.HOLDS),
    (-260.0, ClockVerdict.HOLDS),
    (3_000.0, ClockVerdict.VIOLATED),
    (-3_000.0, ClockVerdict.VIOLATED),
])
def __test_a_paced_coarse_series_proves_a_narrow_verdict__(offset_ms, verdict):
    """One whole-second sample proves nothing small; five paced ones narrow it to ~200 ms."""
    guard, _, _, _ = __test_helper_guard([(offset_ms, 20.0, 1000)])
    single = __test_helper_measure(guard, 1)
    assert single.hi_ms - single.lo_ms >= 1000.0
    series = __test_helper_measure(guard, 5)
    assert series.hi_ms - series.lo_ms <= 1000.0 / 5 + 2 * 20.0 + 1e-6
    assert series.lo_ms <= offset_ms <= series.hi_ms
    assert series.verdict is verdict


def __test_a_single_coarse_sample_is_undecided__():
    """One sample of a coarse (1 s) venue clock leaves the verdict undecided."""
    guard, _, _, _ = __test_helper_guard([(0.0, 20.0, 1000)])
    assert __test_helper_measure(guard, 1).verdict is ClockVerdict.UNDECIDED


def __test_a_plugin_without_the_capability_measures_nothing__():
    """A plugin whose venue gives no time yields no measurement after one read."""
    guard, _, venue, _ = __test_helper_guard([None])
    assert asyncio.run(guard.measure(5)) is None
    assert venue.calls == 1


def __test_failed_samples_are_skipped_when_another_one_answers__():
    """Failed samples are skipped and the bound comes from the samples that answered."""
    guard, _, _, _ = __test_helper_guard([
        (0.0, 0.0, 1), ExchangeConnectionError("blip"), ValueError("garbled"), (50.0, 10.0, 1),
    ])
    measurement = __test_helper_measure(guard, 3)
    assert measurement.lo_ms == pytest.approx(45.0)
    assert measurement.hi_ms == pytest.approx(56.0)


def __test_only_transient_faults_raise_a_connection_error__():
    """A series whose reads all fail transiently raises a connection error."""
    guard, _, _, _ = __test_helper_guard([ExchangeConnectionError("venue down")])
    with pytest.raises(ExchangeConnectionError):
        asyncio.run(guard.measure(3))


@pytest.mark.parametrize("failure", [
    ValueError("garbled"),
    VenueTime(server_ms=-5),
    VenueTime(server_ms=1_764_000_000_000, resolution_ms=0),
], ids=["exception", "negative-time", "zero-resolution"])
def __test_any_other_failure_makes_the_venue_time_unreadable__(failure):
    """An exception other than a connection fault, or an invalid answer, is no sample."""
    clock = _Clock()
    engine = _Engine()

    async def fetch() -> VenueTime | None:
        if isinstance(failure, BaseException):
            raise failure
        return failure

    guard = VenueClockGuard(fetch, venue="Mock", quarantine_sink=engine.record_quarantine,
                            release_sink=engine.end_quarantine_cause,
                            wall_ms=clock.wall, mono_s=clock.mono, sleep=clock.sleep)
    with pytest.raises(VenueTimeUnreadableError):
        asyncio.run(guard.measure(2))


@pytest.mark.parametrize("translated", [OSError("socket closed"),
                                        ExchangeConnectionError("connection reset"),
                                        None],
                         ids=["os-error", "connection-error", "valid-time"])
@pytest.mark.parametrize("stall_at", [1, 2], ids=["warm-up", "counted"])
def __test_a_cancelled_series_stops_even_when_the_plugin_hides_the_cancellation__(
        translated, stall_at):
    """A cancelled series stops even when the plugin hides the cancellation.

    A plugin that turns the cancellation of its read into an error, or swallows it and
    answers, ends the series there.
    """
    clock = _Clock()
    engine = _Engine()
    calls = [0]

    async def fetch() -> VenueTime | None:
        calls[0] += 1
        if calls[0] == stall_at:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if translated is None:
                    return VenueTime(server_ms=int(clock.wall_ms))
                raise translated
        return VenueTime(server_ms=int(clock.wall_ms))

    guard = VenueClockGuard(fetch, venue="Mock", quarantine_sink=engine.record_quarantine,
                            release_sink=engine.end_quarantine_cause,
                            wall_ms=clock.wall, mono_s=clock.mono, sleep=clock.sleep)

    async def scenario() -> None:
        task = asyncio.create_task(guard.measure(CLOCK_STARTUP_SAMPLES))
        while calls[0] < stall_at:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert calls[0] == stall_at


# === The verdict ===


@pytest.mark.parametrize("lo_ms, hi_ms, verdict", [
    (-CLOCK_OFFSET_MAX_MS, CLOCK_OFFSET_MAX_MS, ClockVerdict.HOLDS),
    (0.0, 10.0, ClockVerdict.HOLDS),
    (-CLOCK_OFFSET_MAX_MS - 1, 0.0, ClockVerdict.UNDECIDED),
    (0.0, CLOCK_OFFSET_MAX_MS + 1, ClockVerdict.UNDECIDED),
    (CLOCK_OFFSET_MAX_MS, CLOCK_OFFSET_MAX_MS + 10, ClockVerdict.UNDECIDED),
    (CLOCK_OFFSET_MAX_MS + 1, CLOCK_OFFSET_MAX_MS + 10, ClockVerdict.VIOLATED),
    (-CLOCK_OFFSET_MAX_MS - 10, -CLOCK_OFFSET_MAX_MS, ClockVerdict.UNDECIDED),
    (-CLOCK_OFFSET_MAX_MS - 10, -CLOCK_OFFSET_MAX_MS - 1, ClockVerdict.VIOLATED),
    (10.0, 0.0, ClockVerdict.UNDECIDED),
])
def __test_the_three_verdicts_at_their_bounds__(lo_ms, hi_ms, verdict):
    """Proven within, proven beyond, or not decided by this interval (an empty one included)."""
    assert judge(lo_ms, hi_ms) is verdict


# === The bound the plugin gets ===


def __test_no_bound_before_the_first_holding_measurement__():
    """No narrow bound is given before the first measurement that holds."""
    guard, clock, _, _ = __test_helper_guard([(5.0, 20.0, 1)])
    now = int(clock.wall_ms)
    assert guard.bound(now - 1000, now) is None


def __test_the_bound_holds_inside_the_proven_stretch_only__():
    """The narrow bound is given only for windows inside the proven stretch of local time."""
    guard, clock, _, _ = __test_helper_guard([(5.0, 20.0, 1)])
    start = __test_helper_start(guard)
    fresh_ms = CLOCK_BOUND_FRESH_S * 1000.0
    clock.advance(CLOCK_BOUND_FRESH_S + 1.0)
    assert guard.bound(int(start) + 1, int(start) + 500) == BOUND_MS
    assert guard.bound(int(start) - 1, int(start) + 500) is None
    assert guard.bound(int(start) + 1, int(start + fresh_ms)) == BOUND_MS
    assert guard.bound(int(start) + 1, int(start + fresh_ms) + 1) is None


def __test_a_span_reaching_past_now_gets_no_bound__():
    """The guard vouches only for what it measured: a span ending after now is not proven."""
    guard, clock, _, _ = __test_helper_guard([(5.0, 20.0, 1)])
    start = __test_helper_start(guard)
    clock.advance(1.0)
    now = int(clock.wall_ms)
    assert guard.bound(int(start) + 1, now) == BOUND_MS
    assert guard.bound(int(start) + 1, now + 1) is None


def __test_the_bound_lapses_without_a_fresh_measurement__():
    """Without a fresh measurement the bound lapses for new windows, not for proven ones."""
    guard, clock, _, _ = __test_helper_guard([(5.0, 20.0, 1)])
    start = __test_helper_start(guard)
    clock.advance(CLOCK_BOUND_FRESH_S + 1.0)
    now = int(clock.wall_ms)
    assert guard.bound(now - 10, now) is None
    # A window inside the stretch is still answered
    assert guard.bound(int(start) + 1, int(start) + 1000) == BOUND_MS


def __test_two_failed_checks_keep_the_bound__():
    """The freshness window outlasts two missed periodic checks."""
    assert CLOCK_BOUND_FRESH_S > 2 * CLOCK_CHECK_INTERVAL_S
    guard, clock, _, _ = __test_helper_guard(__test_helper_answers('hh' + 'c'))
    __test_helper_start(guard)
    for _ in range(2):
        clock.advance(CLOCK_CHECK_INTERVAL_S)
        asyncio.run(guard.tick())
    now = int(clock.wall_ms)
    assert guard.bound(now - 10, now) == BOUND_MS


def __test_a_new_measurement_extends_the_stretch__():
    """A new holding measurement extends the proven stretch."""
    guard, clock, _, _ = __test_helper_guard([(5.0, 20.0, 1)])
    start = __test_helper_start(guard)
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    __test_helper_start(guard)
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    assert guard.bound(int(start) + 1, int(clock.wall_ms)) == BOUND_MS


def __test_a_violation_ends_the_stretch_at_its_last_proof__():
    """A violation ends the proven stretch at its last holding measurement."""
    guard, clock, _, _ = __test_helper_guard([(5.0, 20.0, 1), (5.0, 20.0, 1),
                                              (3_000.0, 20.0, 1)])
    start = __test_helper_start(guard)
    clock.advance(30.0)
    measurement = __test_helper_measure(guard, 1)
    assert guard.record(measurement) is ClockVerdict.VIOLATED
    assert guard.bound(int(start), int(start)) == BOUND_MS
    assert guard.bound(int(start), int(start) + 1) is None


@pytest.mark.parametrize("step_ms", [+200.0, -200.0], ids=["forward", "backward"])
def __test_a_local_step_drops_every_stretch__(step_ms):
    """After a step the local times are not comparable to the earlier ones."""
    guard, clock, _, _ = __test_helper_guard([(5.0, 20.0, 1)])
    start = __test_helper_start(guard)
    clock.advance(2.0)
    assert guard.bound(int(start) + 1, int(start) + 1000) == BOUND_MS
    clock.step(step_ms)
    # The hook checks the frame itself: None before the watcher even ticks
    assert guard.bound(int(start) + 1, int(start) + 1000) is None
    asyncio.run(guard.tick())
    # The out-of-turn measurement holds again: only the new stretch counts
    new_start = clock.wall_ms
    clock.advance(1.0)
    assert guard.bound(int(start) + 1, int(start) + 1000) is None
    assert guard.bound(int(new_start), int(clock.wall_ms)) == BOUND_MS


def __test_a_step_during_the_watchers_read_drops_every_stretch__():
    """A step between the watcher's frame check and its series is not absorbed into the stretch."""
    clock = _Clock()
    venue = _Venue(clock, [(5.0, 20.0, 1)])
    engine = _Engine()
    step_at_call: list[int] = []

    async def fetch() -> VenueTime | None:
        if venue.calls in step_at_call:
            clock.step(200.0)
        return await venue.fetch()

    guard = VenueClockGuard(
        fetch, venue="Mock", quarantine_sink=engine.record_quarantine,
        release_sink=engine.end_quarantine_cause, wall_ms=clock.wall, mono_s=clock.mono,
        sleep=clock.sleep,
    )
    start = __test_helper_start(guard)
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    # The watcher's warm-up read: its frame check has already passed
    step_at_call.append(venue.calls)
    asyncio.run(guard.tick())
    assert guard.bound(int(start) + 1, int(start) + 1000) is None
    new_start = clock.wall_ms
    clock.advance(1.0)
    assert guard.bound(int(new_start), int(clock.wall_ms)) == BOUND_MS


def __test_a_drift_within_the_frame_tolerance_is_no_step__():
    """A local drift within the frame tolerance is no clock step and measures nothing."""
    guard, clock, venue, _ = __test_helper_guard([(5.0, 20.0, 1)])
    start = __test_helper_start(guard)
    clock.advance(1.0)
    clock.step(20.0)
    calls = venue.calls
    asyncio.run(guard.tick())
    assert venue.calls == calls
    assert guard.bound(int(start) + 1, int(start) + 500) == BOUND_MS


# === The periodic watcher ===


def __test_the_watcher_checks_the_venue_once_per_interval__():
    """The watcher measures the venue clock once per check interval, not every tick."""
    guard, clock, venue, _ = __test_helper_guard([(5.0, 20.0, 1)])
    __test_helper_start(guard)
    calls = venue.calls
    clock.advance(CLOCK_FRAME_TICK_S)
    asyncio.run(guard.tick())
    assert venue.calls == calls
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    asyncio.run(guard.tick())
    assert venue.calls == calls + 1 + 1


def __test_a_violation_latches_the_entry_block_once__():
    """A confirmed violation latches one clock-offset entry block and withdraws the bound."""
    guard, clock, _, engine = __test_helper_guard(__test_helper_answers('hh' + 'v' * 20))
    __test_helper_start(guard)
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    asyncio.run(guard.tick())
    assert len(engine.latched) == 1
    reason, _, kind, cause = engine.latched[0]
    assert kind is QuarantineKind.ENTRY_BLOCK
    assert cause == CLOCK_OFFSET_CAUSE
    assert "behind" in reason
    assert guard.latched
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    asyncio.run(guard.tick())
    assert len(engine.latched) == 1
    now = int(clock.wall_ms)
    assert guard.bound(now - 10, now) is None


def __test_one_slow_answer_does_not_latch__():
    """A non-holding single check is confirmed by a series before it latches."""
    guard, clock, venue, engine = __test_helper_guard(
        __test_helper_answers('hh' + 'vv' + 'h' * (1 + CLOCK_CONFIRM_SAMPLES)))
    __test_helper_start(guard)
    calls = venue.calls
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    asyncio.run(guard.tick())
    assert venue.calls == calls + (1 + 1) + (1 + CLOCK_CONFIRM_SAMPLES)
    assert engine.latched == []


def __test_a_violating_check_ends_the_stretch_without_its_confirmation__():
    """A sample proven beyond the bound ends the narrow bound even when its confirmation fails.

    Only the entry block waits for the confirming series.
    """
    guard, clock, _, engine = __test_helper_guard(__test_helper_answers('hh' + 'vv' + 'c'))
    start = __test_helper_start(guard)
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    asyncio.run(guard.tick())
    assert engine.latched == []
    now = int(clock.wall_ms)
    assert guard.bound(now - 10, now) is None
    assert guard.bound(int(start), int(start)) == BOUND_MS


def __test_a_holding_measurement_releases_the_latch__():
    """A holding measurement releases the clock-offset latch and gives the bound again."""
    guard, clock, _, engine = __test_helper_guard(
        __test_helper_answers('hh' + 'v' * (2 + 1 + CLOCK_CONFIRM_SAMPLES) + 'h'))
    __test_helper_start(guard)
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    asyncio.run(guard.tick())
    assert guard.latched
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    asyncio.run(guard.tick())
    assert not guard.latched
    assert [cause for cause, _ in engine.released] == [CLOCK_OFFSET_CAUSE]
    clock.advance(1.0)
    now = int(clock.wall_ms)
    assert guard.bound(now - 500, now) == BOUND_MS


def __test_the_startup_latch_is_released_by_the_watcher__():
    """The startup's clock-offset latch is released by the watcher's next holding check."""
    guard, clock, _, engine = __test_helper_guard(__test_helper_answers('h'))
    guard.latch("the local clock is 3.0 s behind the Mock clock (± 11 ms)")
    assert len(engine.latched) == 1
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    asyncio.run(guard.tick())
    assert not guard.latched
    assert [cause for cause, _ in engine.released] == [CLOCK_OFFSET_CAUSE]


def __test_a_local_step_measures_out_of_turn__():
    """A local clock step triggers a measurement out of turn, with its confirm samples."""
    guard, clock, venue, _ = __test_helper_guard(__test_helper_answers('h'))
    __test_helper_start(guard)
    clock.advance(CLOCK_FRAME_TICK_S)
    clock.step(500.0)
    calls = venue.calls
    asyncio.run(guard.tick())
    assert venue.calls == calls + 1 + CLOCK_CONFIRM_SAMPLES


def __test_an_unreachable_venue_does_not_block_entries__(caplog):
    """The narrow bound lapses; a WARNING at first, then an ERROR every reminder period."""
    guard, clock, _, engine = __test_helper_guard(__test_helper_answers('hh' + 'c'))
    start = __test_helper_start(guard)
    with caplog.at_level(logging.WARNING):
        clock.advance(CLOCK_CHECK_INTERVAL_S)
        asyncio.run(guard.tick())
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "venue clock" in warnings[0].getMessage()
        elapsed = CLOCK_CHECK_INTERVAL_S
        while elapsed < CLOCK_OUTAGE_REMINDER_S + CLOCK_CHECK_INTERVAL_S:
            clock.advance(CLOCK_CHECK_INTERVAL_S)
            asyncio.run(guard.tick())
            elapsed += CLOCK_CHECK_INTERVAL_S
    assert engine.latched == []
    assert not guard.latched
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
    now = int(clock.wall_ms)
    assert guard.bound(now - 10, now) is None
    assert guard.bound(int(start) + 1, int(start) + 1000) == BOUND_MS


def __test_an_undecided_measurement_does_not_block_entries__():
    """An undecided measurement does not block entries."""
    guard, clock, _, engine = __test_helper_guard([(5.0, 20.0, 1), (5.0, 20.0, 1),
                                                   (CLOCK_OFFSET_MAX_MS, 20.0, 1)])
    __test_helper_start(guard)
    clock.advance(CLOCK_CHECK_INTERVAL_S)
    asyncio.run(guard.tick())
    assert engine.latched == []


def __test_an_empty_interval_is_logged__(caplog):
    """Samples whose offsets do not intersect are logged as disagreeing, nothing is latched."""
    guard, clock, _, engine = __test_helper_guard([
        (5.0, 20.0, 1), (5.0, 20.0, 1),
        (0.0, 0.0, 1), (3_000.0, 20.0, 1),
        (0.0, 0.0, 1), (100.0, 20.0, 1), (400.0, 20.0, 1),
    ])
    __test_helper_start(guard)
    with caplog.at_level(logging.WARNING):
        clock.advance(CLOCK_CHECK_INTERVAL_S)
        asyncio.run(guard.tick())
    assert engine.latched == []
    assert any("disagree" in r.getMessage() for r in caplog.records)
