"""
The venue clock guard of a live broker run.

A live bot needs an NTP-synchronised clock. A broker plugin decides with the
venue's timestamps on which side of its own write a venue event fell (a stop
that fired around a protection update), and with an unknown offset between the
two clocks it can only use the widest bound the venue's protocol proves. The
guard measures the local clock against the venue's time the plugin reads
(:meth:`~pynecore.core.plugin.broker.BrokerPlugin.fetch_venue_time`), refuses or
restricts a run whose clock is proven off, and tells the plugin through
:attr:`~BrokerPlugin.venue_clock_bound_ms` where in
local time the offset is proven small.

One sample is one call timed on the broker loop: the local wall time right
before it (``wall0``), and ``wall1 = wall0 + rtt`` with the round trip taken from
the monotonic clock. A series reads the wall clock once, at its start, and
places every sample by the monotonic clock's progress since then; a wall clock
that stepped during the series (checked at its end) makes it prove nothing,
since samples on the two sides of a step do not share an offset. The venue
stamped its answer somewhere inside the round trip and truncated the stamp to
its resolution, so the offset (venue minus
local) lies in ``[server_ms - wall1, server_ms + resolution_ms - wall0]``. A
measurement is a series of samples, and the offset lies in the intersection of
their intervals: a slow answer (a thread switch, a queued request) only widens
its own interval and never moves the result the wrong way. For a millisecond
source the intersection is the tightest sample. For a coarse source the
samples are spaced by ``resolution_ms / samples`` so their sub-second phases
differ, and the intersection is what makes a narrow verdict possible at all. A
throw-away read before each series warms the connection up: a cold one doubles
the round trip and biases the offset. A measurement is judged against
:data:`CLOCK_OFFSET_MAX_MS` (:func:`judge`): proven within, proven beyond, or
undecided, so a noisy network never blocks a run falsely; an empty
intersection (samples that disagree, as across a clock step) is undecided.

A proven stretch runs from the end of its first holding measurement to
:data:`CLOCK_BOUND_FRESH_S` after the end of its last one. A measurement beyond the bound
ends it at its last proof; a step of the local wall clock against the monotonic
one (an NTP step, a manual set) drops every stretch, since local times before and
after a backward step are not comparable. The plugin gets the narrow bound,
:data:`CLOCK_OFFSET_MAX_MS` plus :data:`CLOCK_DRIFT_MARGIN_MS`, only for a span
that lies wholly inside one stretch. The margin covers what the clocks can
drift apart unnoticed between two measurements: an NTP slew of at most 500 ppm
over the freshness window, plus the step detector's tolerance.

The values are fixed for every run (the requirement is the same for everyone)
and kept here, in one place.
"""
import asyncio
import math
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from enum import StrEnum

from pynecore.core.broker.exceptions import ExchangeConnectionError
from pynecore.core.broker.models import QuarantineKind, VenueTime
from pynecore.lib.log import broker_debug, broker_error, broker_info, broker_warning

__all__ = [
    'CLOCK_OFFSET_MAX_MS',
    'CLOCK_DRIFT_MARGIN_MS',
    'CLOCK_STARTUP_SAMPLES',
    'CLOCK_STARTUP_REMEASURES',
    'CLOCK_CONFIRM_SAMPLES',
    'CLOCK_CHECK_INTERVAL_S',
    'CLOCK_BOUND_FRESH_S',
    'CLOCK_FRAME_TICK_S',
    'CLOCK_FRAME_TOLERANCE_MS',
    'CLOCK_OUTAGE_REMINDER_S',
    'CLOCK_SAMPLE_TIMEOUT_S',
    'CLOCK_STRETCHES_KEPT',
    'CLOCK_OFFSET_CAUSE',
    'ClockVerdict',
    'ClockMeasurement',
    'VenueTimeUnreadableError',
    'VenueClockGuard',
    'judge',
    'describe_offset',
]

#: The largest offset of the local clock from the venue's a live run accepts, in ms
CLOCK_OFFSET_MAX_MS = 500
#: What the two clocks can drift apart unnoticed between two measurements, in ms
CLOCK_DRIFT_MARGIN_MS = 150
#: Samples of the startup measurement (each series also sends one uncounted warm-up read)
CLOCK_STARTUP_SAMPLES = 5
#: How often the startup measures again after the local clock stepped during or after its
#: measurement; a clock still stepping then leaves the startup measurement undecided
CLOCK_STARTUP_REMEASURES = 2
#: Samples of the series that confirms a periodic check that did not hold
CLOCK_CONFIRM_SAMPLES = 5
#: Seconds between two periodic venue checks (one sample each)
CLOCK_CHECK_INTERVAL_S = 60.0
#: Seconds a holding measurement keeps the narrow bound alive: two failed
#: periodic checks in a row (a congested venue) must not drop it
CLOCK_BOUND_FRESH_S = 180.0
#: Seconds between two local step checks (no network)
CLOCK_FRAME_TICK_S = 1.0
#: How far the wall clock may move apart from the monotonic one before it counts as a step, ms
CLOCK_FRAME_TOLERANCE_MS = 50.0
#: Seconds between two ERROR reminders while the venue clock stays unverified
CLOCK_OUTAGE_REMINDER_S = 600.0
#: Seconds one venue time read may take before it counts as a transient fault
CLOCK_SAMPLE_TIMEOUT_S = 10.0
#: Proven stretches kept for the plugin's queries; an older span gets the wide bound
CLOCK_STRETCHES_KEPT = 1000
#: The ``ENTRY_BLOCK`` cause key of a clock proven beyond the bound
CLOCK_OFFSET_CAUSE = 'clock_offset'


class ClockVerdict(StrEnum):
    """What one measurement proves about the offset."""
    #: Proven within :data:`CLOCK_OFFSET_MAX_MS`
    HOLDS = 'holds'
    #: Proven beyond :data:`CLOCK_OFFSET_MAX_MS`
    VIOLATED = 'violated'
    #: The uncertainty is too large to prove either
    UNDECIDED = 'undecided'


@dataclass(frozen=True)
class ClockMeasurement:
    """The offset interval a series of timed venue reads proved.

    :ivar lo_ms: The lower end of the offset (the venue's clock minus the local
        one; negative when the local clock is ahead), ms.
    :ivar hi_ms: The upper end, ms. Below :attr:`lo_ms` when the samples
        disagree (:attr:`empty`).
    :ivar samples: How many samples the interval intersects.
    :ivar wall_ms: The local wall clock at the end of the series, epoch ms.
    :ivar mono_s: The monotonic clock at the same moment, seconds.
    :ivar stepped: Whether the local wall clock stepped during the series, or
        right after it before the run could decide on it
        (:meth:`~ClockMeasurement.voided`); the interval is then empty.
    """
    lo_ms: float
    hi_ms: float
    samples: int
    wall_ms: float
    mono_s: float
    stepped: bool = False

    @property
    def empty(self) -> bool:
        """Whether the samples share no offset (a clock step inside the series)."""
        return self.lo_ms > self.hi_ms

    @property
    def verdict(self) -> ClockVerdict:
        """The interval judged against :data:`CLOCK_OFFSET_MAX_MS` (:func:`judge`)."""
        return judge(self.lo_ms, self.hi_ms)

    def voided(self) -> 'ClockMeasurement':
        """This measurement once a step of the local clock voided it.

        :return: A copy marked :attr:`~ClockMeasurement.stepped`, its interval empty.
        """
        return replace(self, lo_ms=math.inf, hi_ms=-math.inf, stepped=True)


class VenueTimeUnreadableError(Exception):
    """No sample of a measurement could be taken, and not only for a transient fault.

    The plugin raised something other than
    :class:`~pynecore.core.broker.exceptions.ExchangeConnectionError`, or its
    answer was not a valid time.
    """


def judge(lo_ms: float, hi_ms: float) -> ClockVerdict:
    """Judge an offset interval against :data:`CLOCK_OFFSET_MAX_MS`.

    :param lo_ms: The interval's lower end, ms.
    :param hi_ms: Its upper end, ms.
    :return: :attr:`ClockVerdict.HOLDS` when the whole interval is within the
        bound, :attr:`ClockVerdict.VIOLATED` when the whole interval is beyond
        it, :attr:`ClockVerdict.UNDECIDED` otherwise, an empty interval
        (``lo_ms > hi_ms``) included.
    """
    limit = CLOCK_OFFSET_MAX_MS
    if lo_ms > hi_ms:
        return ClockVerdict.UNDECIDED
    if -limit <= lo_ms and hi_ms <= limit:
        return ClockVerdict.HOLDS
    if hi_ms < -limit or lo_ms > limit:
        return ClockVerdict.VIOLATED
    return ClockVerdict.UNDECIDED


def _format_ms(ms: float) -> str:
    """A duration for a log line: whole ms below a second, tenths of a second above."""
    if abs(ms) < 1000.0:
        return f"{abs(ms):.0f} ms"
    return f"{abs(ms) / 1000.0:.1f} s"


def describe_offset(measurement: ClockMeasurement, venue: str) -> str:
    """Describe a measurement for the operator.

    For example ``the local clock is 2.3 s ahead of the Bybit clock (± 12 ms)``:
    the middle of the interval and its half width.

    :param measurement: The measurement.
    :param venue: The venue's name as the log shows it.
    """
    if measurement.stepped:
        return (f"the local clock stepped during or right after the series of "
                f"{measurement.samples} {venue} clock samples, which proves nothing")
    if measurement.empty:
        return (f"the {measurement.samples} samples of the {venue} clock disagree "
                f"(no offset fits them all; did a clock step during the series?)")
    offset_ms = (measurement.lo_ms + measurement.hi_ms) / 2.0
    direction = "behind" if offset_ms > 0 else "ahead of"
    return (f"the local clock is {_format_ms(offset_ms)} {direction} the {venue} "
            f"clock (± {_format_ms((measurement.hi_ms - measurement.lo_ms) / 2.0)})")


def _wall_clock_ms() -> float:
    """The local wall clock, epoch milliseconds."""
    return time.time() * 1000.0


def _end_if_cancelled(cause: BaseException | None = None) -> None:
    """End a series whose task is being cancelled.

    A plugin may turn the cancellation of its read into an error of its own (a
    closed socket, a connection error), or swallow it and answer; a series must
    end there, not read on.

    :param cause: The error the plugin raised instead, ``None`` when it answered.
    :raises asyncio.CancelledError: When the running task is being cancelled.
    """
    task = asyncio.current_task()
    if task is not None and task.cancelling() > 0:
        raise asyncio.CancelledError from cause


def _check_answer(answer: VenueTime) -> None:
    """Refuse an answer that is no valid venue time.

    :raises ValueError: For a time that is not a positive finite number or a
        resolution below one millisecond.
    """
    if not (math.isfinite(answer.server_ms) and answer.server_ms > 0
            and math.isfinite(answer.resolution_ms) and answer.resolution_ms >= 1):
        raise ValueError(f"invalid venue time {answer!r}")


@dataclass
class _Stretch:
    """A span of local wall time in which the offset is proven within the bound."""
    #: End of the first holding measurement, epoch ms
    start_ms: float
    #: End of the last holding measurement, epoch ms
    last_ms: float
    #: Where a measurement beyond the bound ended it, epoch ms
    end_ms: float | None = None

    def until(self) -> float:
        """The last local moment the stretch covers, epoch ms."""
        fresh_ms = self.last_ms + CLOCK_BOUND_FRESH_S * 1000.0
        return fresh_ms if self.end_ms is None else min(self.end_ms, fresh_ms)


class VenueClockGuard:
    """Measures the local clock against the venue's, and keeps the proven stretches.

    The runner creates one per broker run and wires :meth:`bound` into the
    plugin's :attr:`~BrokerPlugin.venue_clock_bound_ms`.
    At startup it takes a measurement (:meth:`measure`, :meth:`report`,
    :meth:`record`) and may restrict the run (:meth:`latch`); then :meth:`run`
    keeps watching on the
    broker loop, one :meth:`tick` per :data:`CLOCK_FRAME_TICK_S`.

    :param fetch_venue_time: The plugin's venue time read, ``None`` when the
        plugin has none.
    :param venue: The venue's name as the log shows it.
    :param quarantine_sink: The engine's
        :meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.record_quarantine`.
    :param release_sink: The engine's
        :meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.end_quarantine_cause`.
    :param wall_ms: The local wall clock, epoch ms.
    :param mono_s: The local monotonic clock, seconds.
    :param sleep: The pacing sleep of a series and of the watcher.
    """

    def __init__(
            self,
            fetch_venue_time: Callable[[], Awaitable[VenueTime | None]] | None,
            *,
            venue: str,
            quarantine_sink: Callable[..., bool | None],
            release_sink: Callable[[str, str], bool],
            wall_ms: Callable[[], float] = _wall_clock_ms,
            mono_s: Callable[[], float] = time.monotonic,
            sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._fetch = fetch_venue_time
        self._venue = venue
        self._quarantine_sink = quarantine_sink
        self._release_sink = release_sink
        self._wall_ms = wall_ms
        self._mono_s = mono_s
        self._sleep = sleep
        # Guards the stretches, the frame anchor and the check schedule: the
        # plugin asks :meth:`bound` from any thread
        self._lock = threading.Lock()
        self._stretches: deque[_Stretch] = deque(maxlen=CLOCK_STRETCHES_KEPT)
        # (wall ms, monotonic s) at the end of the last holding measurement
        self._anchor: tuple[float, float] | None = None
        self._next_check_s = -math.inf
        self._latched = False
        self._unverified_since_s: float | None = None
        self._unverified_reminded_s = 0.0

    @property
    def latched(self) -> bool:
        """Whether this guard holds the run's :data:`CLOCK_OFFSET_CAUSE` entry block."""
        return self._latched

    async def measure(self, samples: int) -> ClockMeasurement | None:
        """Measure the offset with a series of timed reads of the venue's clock.

        Runs on the broker loop, so the timing does not include a thread switch.
        One uncounted warm-up read opens the connection first. The counted reads
        follow back to back for a millisecond source; for a coarser one they are
        spaced by ``resolution_ms / samples``, so their sub-second phases differ.
        A cancelled series ends at once, even when the plugin turns the
        cancellation of its read into an error of its own or swallows it and
        answers.

        :param samples: How many counted reads to take (at least one).
        :return: The intersection of the reads' offset intervals, or ``None``
            when the plugin reads no venue time.
        :raises ExchangeConnectionError: When every counted read failed with a
            transient fault (a connection error or a read slower than
            :data:`CLOCK_SAMPLE_TIMEOUT_S`).
        :raises VenueTimeUnreadableError: When no counted read gave a sample and
            at least one failed otherwise.
        """
        fetch = self._fetch
        if fetch is None:
            return None
        try:
            warm_up = await asyncio.wait_for(fetch(), CLOCK_SAMPLE_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 -- the warm-up read decides nothing
            _end_if_cancelled(exc)
            broker_debug("venue clock warm-up read failed (%r); the series reads again", exc)
        else:
            _end_if_cancelled()
            if warm_up is None:
                return None
        lo_ms = -math.inf
        hi_ms = math.inf
        taken = 0
        resolution_ms = 1
        transient: Exception | None = None
        failure: Exception | None = None
        # Every sample's wall times come from one reading of the wall clock and
        # the monotonic clock's progress since it, so a step of the wall clock
        # inside the series cannot split the samples into two frames; the
        # series is checked against a step once it ends.
        frame_wall_ms = self._wall_ms()
        frame_mono_s = self._mono_s()
        for index in range(samples):
            if index and resolution_ms > 1:
                await self._sleep(resolution_ms / samples / 1000.0)
            mono0_s = self._mono_s()
            wall0_ms = frame_wall_ms + (mono0_s - frame_mono_s) * 1000.0
            try:
                answer = await asyncio.wait_for(fetch(), CLOCK_SAMPLE_TIMEOUT_S)
            except (ExchangeConnectionError, TimeoutError) as exc:
                _end_if_cancelled(exc)
                transient = exc
                continue
            except Exception as exc:  # noqa: BLE001 -- any other fault is a failed read
                _end_if_cancelled(exc)
                failure = exc
                continue
            mono1_s = self._mono_s()
            _end_if_cancelled()
            if answer is None:
                return None
            try:
                _check_answer(answer)
            except (AttributeError, TypeError, ValueError) as exc:
                failure = exc
                continue
            resolution_ms = answer.resolution_ms
            wall1_ms = wall0_ms + (mono1_s - mono0_s) * 1000.0
            lo_ms = max(lo_ms, answer.server_ms - wall1_ms)
            hi_ms = min(hi_ms, answer.server_ms + resolution_ms - wall0_ms)
            taken += 1
        if taken:
            end_wall_ms = self._wall_ms()
            end_mono_s = self._mono_s()
            drift_ms = end_wall_ms - (frame_wall_ms + (end_mono_s - frame_mono_s) * 1000.0)
            stepped = abs(drift_ms) > CLOCK_FRAME_TOLERANCE_MS
            if stepped:
                # The wall clock stepped during the series: its samples straddle
                # two frames and prove nothing
                lo_ms, hi_ms = math.inf, -math.inf
            return ClockMeasurement(lo_ms=lo_ms, hi_ms=hi_ms, samples=taken,
                                    wall_ms=end_wall_ms, mono_s=end_mono_s, stepped=stepped)
        if failure is not None:
            raise VenueTimeUnreadableError(
                f"the {self._venue} time could not be read ({failure!r})") from failure
        fault = str(transient) or f"no answer within {CLOCK_SAMPLE_TIMEOUT_S:g}s"
        raise ExchangeConnectionError(
            f"the {self._venue} time could not be read ({fault})") from transient

    def record(self, measurement: ClockMeasurement) -> ClockVerdict:
        """Apply a measurement to the proven stretches.

        A holding measurement extends the open stretch, or opens a new one when
        there is none or the open one is no longer fresh, and anchors the step
        check. One taken after the wall clock stepped against the anchor (a step
        the watcher's own frame check came too early to see) drops every
        stretch first. One beyond the bound ends the open stretch at its last
        proof. An undecided one changes nothing: the stretch lapses by itself.

        :param measurement: The measurement.
        :return: Its verdict.
        """
        verdict = measurement.verdict
        with self._lock:
            self._next_check_s = measurement.mono_s + CLOCK_CHECK_INTERVAL_S
            stretches = self._stretches
            if verdict is ClockVerdict.HOLDS:
                drift_ms = self._frame_drift_ms(measurement.wall_ms, measurement.mono_s)
                if drift_ms is not None and abs(drift_ms) > CLOCK_FRAME_TOLERANCE_MS:
                    stretches.clear()
            current = stretches[-1] if stretches and stretches[-1].end_ms is None else None
            if verdict is ClockVerdict.HOLDS:
                end_ms = measurement.wall_ms
                if current is not None and current.last_ms <= end_ms <= current.until():
                    current.last_ms = end_ms
                else:
                    if current is not None:
                        current.end_ms = current.until()
                    stretches.append(_Stretch(start_ms=end_ms, last_ms=end_ms))
                self._anchor = (end_ms, measurement.mono_s)
            elif verdict is ClockVerdict.VIOLATED and current is not None:
                current.end_ms = current.last_ms
        return verdict

    def report(self, measurement: ClockMeasurement) -> ClockVerdict:
        """Log the startup measurement as soon as it is taken.

        Records nothing: the runner records the measurement (:meth:`record`)
        once it decides on it, after the startup reconcile.

        :param measurement: The startup measurement.
        :return: Its verdict.
        """
        verdict = measurement.verdict
        text = describe_offset(measurement, self._venue)
        if verdict is ClockVerdict.HOLDS:
            broker_info("venue clock: %s, within the %d ms bound", text, CLOCK_OFFSET_MAX_MS)
        elif verdict is ClockVerdict.VIOLATED:
            broker_warning("venue clock: %s, beyond the %d ms bound a live bot accepts",
                           text, CLOCK_OFFSET_MAX_MS)
        else:
            self._note_unverified(self._undecided(measurement))
        return verdict

    def latch(self, why: str) -> None:
        """Block the run's new entries for a clock proven off (or unreadable).

        Requests an ``ENTRY_BLOCK`` quarantine with the :data:`CLOCK_OFFSET_CAUSE`
        cause, once; a holding measurement of the watcher ends it.

        :param why: What the measurement found, for the operator.
        """
        if self._latched:
            return
        self._latched = True
        broker_warning("venue clock: %s — new entries are blocked until a measurement proves "
                       "the clock within %d ms; exits and closes keep running",
                       why, CLOCK_OFFSET_MAX_MS)
        self._quarantine_sink(
            f"{why}; a live bot needs an NTP-synchronised clock",
            {'venue': self._venue},
            kind=QuarantineKind.ENTRY_BLOCK,
            cause=CLOCK_OFFSET_CAUSE,
        )

    def stepped_since(self, measurement: ClockMeasurement) -> bool:
        """Whether the wall clock stepped against the monotonic one during or since a measurement.

        A measurement taken before such a step does not describe the local
        clock any more, whatever it proved; one a step split proves nothing.

        :param measurement: The measurement.
        """
        if measurement.stepped:
            return True
        drift_ms = ((self._wall_ms() - measurement.wall_ms)
                    - (self._mono_s() - measurement.mono_s) * 1000.0)
        return abs(drift_ms) > CLOCK_FRAME_TOLERANCE_MS

    def bound(self, from_ms: int, to_ms: int) -> int | None:
        """The proven bound of the offset over a span of local wall time.

        The plugin's :attr:`~BrokerPlugin.venue_clock_bound_ms`.

        :param from_ms: The span's first local moment, epoch ms.
        :param to_ms: The span's last local moment, epoch ms.
        :return: :data:`CLOCK_OFFSET_MAX_MS` plus :data:`CLOCK_DRIFT_MARGIN_MS`
            when the whole span lies in one proven stretch, has passed already
            (a span reaching past now is not proven: a later measurement may
            still end the stretch), and the wall clock has not stepped since
            the last holding measurement; ``None`` otherwise.
        """
        wall_ms = self._wall_ms()
        mono_s = self._mono_s()
        if to_ms < from_ms or to_ms > wall_ms:
            return None
        with self._lock:
            drift_ms = self._frame_drift_ms(wall_ms, mono_s)
            if drift_ms is None or abs(drift_ms) > CLOCK_FRAME_TOLERANCE_MS:
                return None
            for stretch in reversed(self._stretches):
                if stretch.start_ms <= from_ms and to_ms <= stretch.until():
                    return CLOCK_OFFSET_MAX_MS + CLOCK_DRIFT_MARGIN_MS
        return None

    async def tick(self) -> None:
        """One step of the watcher: check the local frame, measure when due, act.

        A step of the wall clock against the monotonic one drops every stretch
        and measures at once with :data:`CLOCK_CONFIRM_SAMPLES` samples.
        Otherwise the venue is read once per :data:`CLOCK_CHECK_INTERVAL_S`, and
        a read that does not hold is confirmed by a series of
        :data:`CLOCK_CONFIRM_SAMPLES` before it blocks anything; a read proven
        beyond the bound ends the narrow bound at once, as it disproves it
        already. A clock proven
        beyond the bound blocks new entries (:meth:`latch`), one proven within
        it ends that block. A venue that does not answer, or answers too
        coarsely, blocks nothing: the narrow bound lapses after
        :data:`CLOCK_BOUND_FRESH_S`, with a WARNING at first and an ERROR every
        :data:`CLOCK_OUTAGE_REMINDER_S`.
        """
        wall_ms = self._wall_ms()
        mono_s = self._mono_s()
        with self._lock:
            drift_ms = self._frame_drift_ms(wall_ms, mono_s)
            stepped = drift_ms is not None and abs(drift_ms) > CLOCK_FRAME_TOLERANCE_MS
            if stepped:
                self._stretches.clear()
                self._anchor = None
            elif mono_s < self._next_check_s:
                return
            self._next_check_s = mono_s + CLOCK_CHECK_INTERVAL_S
        if stepped:
            assert drift_ms is not None
            broker_warning("venue clock: the local clock stepped %s %s against the monotonic "
                           "clock — the narrow clock bound is dropped; measuring the %s clock "
                           "again", _format_ms(drift_ms),
                           "forward" if drift_ms > 0 else "backward", self._venue)
        measurement, why = await self._try_measure(CLOCK_CONFIRM_SAMPLES if stepped else 1)
        if not stepped and (measurement is None
                            or measurement.verdict is not ClockVerdict.HOLDS):
            if measurement is not None and measurement.verdict is ClockVerdict.VIOLATED:
                # One sample proven beyond the bound already disproves the
                # narrow one: the stretch ends now, only the entry block waits
                # for the confirming series
                self.record(measurement)
            measurement, why = await self._try_measure(CLOCK_CONFIRM_SAMPLES)
        if measurement is None:
            self._note_unverified(why)
            return
        verdict = self.record(measurement)
        if verdict is ClockVerdict.UNDECIDED:
            self._note_unverified(self._undecided(measurement))
            return
        self._note_verified()
        text = describe_offset(measurement, self._venue)
        if verdict is ClockVerdict.VIOLATED:
            self.latch(text)
        elif self._latched:
            self._latched = False
            self._release_sink(CLOCK_OFFSET_CAUSE,
                               f"{text}, within the {CLOCK_OFFSET_MAX_MS} ms bound again")

    async def run(self) -> None:
        """Run :meth:`tick` every :data:`CLOCK_FRAME_TICK_S` until cancelled.

        Long-lived task on the broker event loop; the runner cancels it at
        teardown.
        """
        while True:
            # Pacing tick of the watcher, not a wait for a condition
            await self._sleep(CLOCK_FRAME_TICK_S)
            try:
                await self.tick()
            except Exception as exc:  # noqa: BLE001 -- the watcher outlives a failed tick
                broker_error("venue clock watch tick failed (%r); the next tick tries again",
                             exc)

    def _frame_drift_ms(self, wall_ms: float, mono_s: float) -> float | None:
        """How far the wall clock moved apart from the monotonic one since the anchor, ms.

        ``None`` without an anchor. Called under :attr:`~VenueClockGuard._lock`.
        """
        if self._anchor is None:
            return None
        anchor_wall_ms, anchor_mono_s = self._anchor
        return (wall_ms - anchor_wall_ms) - (mono_s - anchor_mono_s) * 1000.0

    async def _try_measure(self, samples: int) -> tuple[ClockMeasurement | None, str]:
        """:meth:`measure`, with a failure turned into its description."""
        try:
            measurement = await self.measure(samples)
        except (ExchangeConnectionError, VenueTimeUnreadableError) as exc:
            return None, str(exc)
        if measurement is None:
            return None, f"the {self._venue} plugin reads no venue time"
        return measurement, ''

    def _undecided(self, measurement: ClockMeasurement) -> str:
        """Why an undecided measurement proved nothing, for the operator."""
        text = describe_offset(measurement, self._venue)
        if measurement.empty:
            return text
        return f"{text}, too uncertain to prove the {CLOCK_OFFSET_MAX_MS} ms bound"

    def _note_unverified(self, why: str) -> None:
        """Log a measurement that proved nothing: a WARNING first, then a periodic ERROR."""
        now_s = self._mono_s()
        if self._unverified_since_s is None:
            self._unverified_since_s = now_s
            self._unverified_reminded_s = now_s
            broker_warning("venue clock not verified: %s — entries go on; the narrow clock "
                           "bound lapses %.0fs after the last good measurement",
                           why, CLOCK_BOUND_FRESH_S)
        elif now_s - self._unverified_reminded_s >= CLOCK_OUTAGE_REMINDER_S:
            self._unverified_reminded_s = now_s
            broker_error("venue clock not verified for %.0f min: %s — the plugin keeps to its "
                         "wide clock bounds; check the connection to %s and that NTP runs",
                         (now_s - self._unverified_since_s) / 60.0, why, self._venue)

    def _note_verified(self) -> None:
        """End an unverified streak once a measurement decided."""
        if self._unverified_since_s is None:
            return
        self._unverified_since_s = None
        broker_info("venue clock verified again")
