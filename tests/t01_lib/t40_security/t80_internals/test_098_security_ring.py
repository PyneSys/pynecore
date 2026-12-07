"""
@pyne

Security result ring
"""
import multiprocessing as mp

import pytest

from pynecore.core.security_shm import (
    FRONTIER_INF, RingBlock, RingReader, RingWriter, SyncBlock, create_ring_conditions,
)

# The spawned-child test below uses a module-local target function, which is
# not importable in spawn-mode children (the tests/ directory isn't on
# sys.path inside the spawned interpreter). Fork mode reuses the parent's
# import state, sidestepping that. Windows has no fork start method, so the
# test is skipped there — the ring itself is platform-independent and the
# production children reach `security_process_main` through the installed
# pynecore package.
_FORK_AVAILABLE = 'fork' in mp.get_all_start_methods()


def _make(sec_ids: list[str]) -> tuple[SyncBlock, dict]:
    """Create a SyncBlock plus one Condition per security id."""
    return SyncBlock(sec_ids), create_ring_conditions(sec_ids)


def __test_ring_append_and_read_by_close__(log):
    """Entries are appended in close order and looked up by as-of instant."""
    sb, conds = _make(["prod", "cons"])
    w = RingWriter("prod", sb, conds["prod"], capacity=8)
    r = RingReader("prod", sb, conds["prod"])
    try:
        assert r.last_close_at_or_before(1000) is None
        assert r.count() == 0

        w.append(0, 100, "a", frontier_close=199)
        w.append(100, 200, "b", frontier_close=299)
        w.append(200, 300, ["c", 1, 2], frontier_close=399)

        assert r.count() == 3
        assert r.last_close_at_or_before(99) is None
        assert r.last_close_at_or_before(100) == (0, 100, "a")
        assert r.last_close_at_or_before(150) == (0, 100, "a")
        assert r.last_close_at_or_before(300) == (200, 300, ["c", 1, 2])
        assert r.last_close_at_or_before(10_000) == (200, 300, ["c", 1, 2])

        assert r.has_close(200) is True
        assert r.has_close(250) is False

        # start < close <= end
        assert [e[1] for e in r.range_by_close(100, 300)] == [200, 300]
        assert [e[1] for e in r.range_by_close(0, 300)] == [100, 200, 300]
        assert r.range_by_close(300, 400) == []
    finally:
        r.close()
        w.close()
        w.unlink()
        sb.close()
        sb.unlink()


def __test_first_of_tied_closes__(log):
    """``first_of_ties`` answers the first entry appended at the latest close.

    The developing batch's shape on a weekly-on-daily chart: the bar ending the
    week publishes its developing record at the period's close, and the NEXT
    chart bar publishes the period's closing record at that same close. A read
    for the first bar must get its own record whether or not the second one is
    already in the ring.
    """
    sb, conds = _make(["prod"])
    w = RingWriter("prod", sb, conds["prod"], capacity=8)
    r = RingReader("prod", sb, conds["prod"])
    try:
        w.append(0, 100, "dev a", frontier_close=100)
        w.append(0, 200, "dev b", frontier_close=200)
        assert r.last_close_at_or_before(200, first_of_ties=True) == (0, 200, "dev b")
        w.append(0, 200, "closed", frontier_close=250)
        w.append(200, 300, "dev c", frontier_close=300)
        assert r.last_close_at_or_before(200, first_of_ties=True) == (0, 200, "dev b")
        assert r.last_close_at_or_before(200) == (0, 200, "closed")
        assert r.last_close_at_or_before(250, first_of_ties=True) == (0, 200, "dev b")
        assert r.last_close_at_or_before(300, first_of_ties=True) == (200, 300, "dev c")
        assert r.last_close_at_or_before(150, first_of_ties=True) == (0, 100, "dev a")
        assert r.last_close_at_or_before(99, first_of_ties=True) is None
    finally:
        r.close()
        w.close()
        w.unlink()
        sb.close()
        sb.unlink()


def __test_ring_frontier_semantics__(log):
    """frontier_close rises monotonically; finish() publishes the +inf sentinel."""
    sb, conds = _make(["prod"])
    w = RingWriter("prod", sb, conds["prod"])
    r = RingReader("prod", sb, conds["prod"])
    try:
        assert r.frontier_close() == 0

        w.append(0, 100, 1.0, frontier_close=199)
        assert r.frontier_close() == 199

        # A lower frontier never moves it back
        w.set_frontier_close(50)
        assert r.frontier_close() == 199
        w.append(100, 200, 2.0, frontier_close=100)
        assert r.frontier_close() == 199

        w.set_frontier_close(299)
        assert r.frontier_close() == 299

        # Waiting is satisfied either by an exact close or by the frontier
        assert r.wait_for_close(200, timeout=1.0) is True
        assert r.wait_for_close(250, timeout=1.0) is True
        assert r.wait_for_close(500, timeout=0.3) is False

        w.finish()
        assert r.frontier_close() == FRONTIER_INF
        assert r.wait_for_close(10 ** 15, timeout=1.0) is True
    finally:
        r.close()
        w.close()
        w.unlink()
        sb.close()
        sb.unlink()


def __test_developing_entry_does_not_cover_a_later_tick__(log):
    """A developing round publishes only as far as its own tick instant.

    One chart bar can run several live ticks. The producer appends the
    developing bar at the round's tick and its frontier stops there, so a
    consumer running on a LATER tick keeps waiting for that tick's round
    instead of passing the wait and reading the previous tick's value. The
    chart releases it when it settles a round it decided not to launch.
    """
    sb, conds = _make(["prod", "cons"])
    w = RingWriter("prod", sb, conds["prod"])
    r = RingReader("prod", sb, conds["prod"])
    try:
        bar_open, tick1, tick2 = 0, 1_000, 2_000

        # Tick 1: the developing bar enters the ring AT the tick, and that is
        # exactly how far the frontier goes.
        w.append(bar_open, tick1, 1.0, frontier_close=tick1)
        assert r.frontier_close() == tick1
        assert r.wait_for_close(tick1, timeout=1.0) is True
        assert r.last_close_at_or_before(tick1) == (bar_open, tick1, 1.0)

        # Tick 2 is not covered: the consumer must wait for the producer's own
        # round rather than be answered with tick 1's value.
        assert r.wait_for_close(tick2, timeout=0.3) is False

        # Either the producer runs the round...
        w.append(bar_open, tick2, 2.0, frontier_close=tick2)
        assert r.wait_for_close(tick2, timeout=1.0) is True
        assert r.last_close_at_or_before(tick2) == (bar_open, tick2, 2.0)

        # ...or the chart settles a round it did not launch, which releases the
        # consumer with the last value the producer did publish.
        tick3 = 3_000
        assert r.wait_for_close(tick3, timeout=0.3) is False
        w.set_frontier_close(tick3)
        assert r.wait_for_close(tick3, timeout=1.0) is True
        assert r.last_close_at_or_before(tick3) == (bar_open, tick2, 2.0)
    finally:
        r.close()
        w.close()
        w.unlink()
        sb.close()
        sb.unlink()


def __test_closed_frontier_stays_inside_its_round__(log):
    """A closed round may not claim the window its developing rounds publish in.

    The bar grid alone would let a closed bar claim everything up to the next
    scheduled close — but the developing rounds of that next period append AT
    their round's tick, which lies inside exactly that window. Since the
    frontier only rises, the wide claim would release a consumer of a later
    tick before that tick's round is published. The producer therefore caps a
    closed round's frontier at its own round's as-of.
    """
    sb, conds = _make(["prod", "cons"])
    w = RingWriter("prod", sb, conds["prod"])
    r = RingReader("prod", sb, conds["prod"])
    try:
        # Hourly producer: the 00:00 bar closes at 01:00, the next one at 02:00.
        bar_open, bar_close, next_close = 0, 3_600_000, 7_200_000
        # The closed round runs on a chart bar whose tick is 01:00.
        round_tick = bar_close
        grid_frontier = next_close - 1
        capped = min(grid_frontier, round_tick)

        w.append(bar_open, bar_close, 1.0, frontier_close=capped)
        assert r.wait_for_close(round_tick, timeout=1.0) is True

        # A LATER chart bar's developing tick falls inside the grid window but
        # above the cap, so the consumer waits for that tick's own round.
        later_tick = bar_close + 60_000
        assert later_tick < grid_frontier
        assert r.wait_for_close(later_tick, timeout=0.3) is False

        w.append(bar_close, later_tick, 2.0, frontier_close=later_tick)
        assert r.wait_for_close(later_tick, timeout=1.0) is True
        assert r.last_close_at_or_before(later_tick) == (bar_close, later_tick, 2.0)
    finally:
        r.close()
        w.close()
        w.unlink()
        sb.close()
        sb.unlink()


def __test_intermediate_step_frontier_stays_below_the_round_tick__(log):
    """A step with a pending developing append may not advertise through the tick.

    One chart bar can queue several rounds for the same context — a prefill
    and/or a closed bar, then the developing bar — and they all carry the SAME
    round tick. The developing round appends AT that tick, so an intermediate
    step advertising the tick itself would release a consumer of that tick with
    the earlier entry, and the dependent form would diverge from the nested one.
    The producer therefore keeps a non-final step strictly below the tick and
    only the chart bar's LAST step publishes it.
    """
    sb, conds = _make(["multi", "mcons"])
    w = RingWriter("multi", sb, conds["multi"])
    r = RingReader("multi", sb, conds["multi"])
    try:
        # Hourly producer on a chart bar whose round tick is 02:00: the 00:00
        # period closes here AND the 02:00 period opens as a developing bar.
        bar_open, bar_close = 0, 3_600_000
        round_tick = 7_200_000

        # Step 1 of 2 — the closed bar. Its own grid frontier would reach past
        # the tick, and even the round's as-of cap would land exactly ON it.
        w.append(bar_open, bar_close, 1.0, frontier_close=round_tick - 1)
        # A consumer of the tick is NOT released by it.
        assert r.wait_for_close(round_tick, timeout=0.3) is False
        # Anything strictly before the tick still passes immediately.
        assert r.wait_for_close(round_tick - 1, timeout=1.0) is True
        assert r.last_close_at_or_before(round_tick - 1) == (bar_open, bar_close, 1.0)

        # Step 2 of 2 — the developing bar appends at the tick and publishes it.
        w.append(bar_close, round_tick, 2.0, frontier_close=round_tick)
        assert r.wait_for_close(round_tick, timeout=1.0) is True
        assert r.last_close_at_or_before(round_tick) == (bar_close, round_tick, 2.0)
    finally:
        r.close()
        w.close()
        w.unlink()
        sb.close()
        sb.unlink()


def __test_ring_gc_keeps_last_entry_at_or_below_watermark__(log):
    """A full ring drops consumed entries but keeps the last one <= watermark."""
    sb, conds = _make(["gcprod", "gccons"])
    prod_idx = sb.index_of("gcprod")
    cons_idx = sb.index_of("gccons")
    w = RingWriter("gcprod", sb, conds["gcprod"], capacity=4)
    r = RingReader("gcprod", sb, conds["gcprod"])
    try:
        sb.set_watermark(cons_idx, prod_idx, 300)
        assert sb.min_watermark(prod_idx, [cons_idx]) == 300

        for i in range(4):
            w.append(i * 100, (i + 1) * 100, f"v{i}", consumer_indexes=[cons_idx])
        assert r.count() == 4
        version_before = sb.get_ring_version("gcprod")

        # Ring is full -> GC runs; closes 100 and 200 are below the watermark,
        # 300 is the last entry at or below it and must survive.
        w.append(400, 500, "v4", consumer_indexes=[cons_idx])
        assert sb.get_ring_version("gcprod") == version_before, "GC must not grow the ring"
        assert [e[1] for e in r.range_by_close(0, 10 ** 9)] == [300, 400, 500]

        # The kept entry still answers an as-of above every dropped close
        assert r.last_close_at_or_before(350) == (200, 300, "v2")
        log.info("after gc: count=%d", r.count())
    finally:
        r.close()
        w.close()
        w.unlink()
        sb.close()
        sb.unlink()


def __test_ring_growth_bumps_version_and_reader_reopens__(log):
    """A ring nothing can be GC'd from doubles, bumping the version."""
    sb, conds = _make(["growprod", "growcons"])
    cons_idx = sb.index_of("growcons")
    w = RingWriter("growprod", sb, conds["growprod"], capacity=4, arena_size=256)
    r = RingReader("growprod", sb, conds["growprod"])
    try:
        # Watermark 0: nothing is consumed, so the GC can free nothing
        for i in range(4):
            w.append(i * 100, (i + 1) * 100, f"v{i}", consumer_indexes=[cons_idx])
        assert r.last_close_at_or_before(400) == (300, 400, "v3")
        assert r.version == 0
        assert sb.get_ring_version("growprod") == 0

        w.append(400, 500, "v4", consumer_indexes=[cons_idx])
        assert sb.get_ring_version("growprod") == 1
        assert w.capacity == 8

        # The reader notices the version change and re-attaches
        assert [e[1] for e in r.range_by_close(0, 10 ** 9)] == [100, 200, 300, 400, 500]
        assert r.version == 1
        assert r.last_close_at_or_before(500) == (400, 500, "v4")

        # A payload larger than the whole arena also forces growth
        big = list(range(5000))
        w.append(500, 600, big, consumer_indexes=[cons_idx])
        assert sb.get_ring_version("growprod") == 2
        assert r.last_close_at_or_before(600) == (500, 600, big)
        assert r.last_close_at_or_before(100) == (0, 100, "v0")
    finally:
        r.close()
        w.close()
        w.unlink()
        sb.close()
        sb.unlink()


def __test_watermark_matrix__(log):
    """Watermark matrix get/set by index pair and the per-producer minimum."""
    sb, _ = _make(["a", "b", "c"])
    try:
        ia, ib, ic = sb.index_of("a"), sb.index_of("b"), sb.index_of("c")

        # Every cell starts at zero and no consumer at all means +inf
        assert sb.get_watermark(ia, ib) == 0
        assert sb.min_watermark(ic, []) == FRONTIER_INF

        sb.set_watermark(ia, ic, 500)
        sb.set_watermark(ib, ic, 300)
        assert sb.get_watermark(ia, ic) == 500
        assert sb.get_watermark(ib, ic) == 300
        assert sb.min_watermark(ic, [ia, ib]) == 300
        assert sb.min_watermark(ic, [ia]) == 500

        # Rows are independent: a's watermark for b is untouched
        assert sb.get_watermark(ia, ib) == 0
        assert sb.min_watermark(ib, [ia, ic]) == 0

        # A finished consumer needs nothing any more
        sb.set_watermark(ib, ic, FRONTIER_INF)
        assert sb.min_watermark(ic, [ia, ib]) == 500

        with pytest.raises(IndexError):
            sb.get_watermark(0, 3)
    finally:
        sb.close()
        sb.unlink()


def __test_round_context_and_rounds_done__(log):
    """Round context fields and the rounds_done counter are per slot."""
    sb, _ = _make(["r0", "r1"])
    try:
        assert sb.get_round_context("r0") == (0, 0)
        assert sb.get_rounds_done("r0") == 0

        sb.set_round_context("r0", 1_700_000_000_000, 1_700_000_600_000)
        assert sb.get_round_context("r0") == (1_700_000_000_000, 1_700_000_600_000)
        assert sb.get_round_context("r1") == (0, 0)

        assert sb.increment_rounds_done("r0") == 1
        assert sb.increment_rounds_done("r0") == 2
        assert sb.get_rounds_done("r0") == 2
        assert sb.get_rounds_done("r1") == 0

        sb.set_rounds_done("r1", 7)
        assert sb.get_rounds_done("r1") == 7

        # The new fields must not alias the existing slot fields
        sb.set_target_time("r0", 12345)
        sb.set_result_meta("r0", version=3, result_size=99)
        sb.set_flags("r0", 0x21)
        sb.set_ltf_period_start("r0", 777)
        sb.set_frontier_close("r0", 888)
        sb.set_ring_state("r0", count=4, head=2, used=64)
        sb.set_ring_version("r0", 5)
        assert sb.get_slot("r0") == (3, 99, 12345, 0x21)
        assert sb.get_ltf_period_start("r0") == 777
        assert sb.get_frontier_close("r0") == 888
        assert sb.get_ring_state("r0") == (4, 2, 64)
        assert sb.get_ring_version("r0") == 5
        assert sb.get_round_context("r0") == (1_700_000_000_000, 1_700_000_600_000)
        assert sb.get_rounds_done("r0") == 2
    finally:
        sb.close()
        sb.unlink()


def _child_appender(sec_id, sync_name, sec_ids, condition, n, error_queue):
    """Child process: appends ``n`` bars, then finishes the ring."""
    try:
        sb = SyncBlock(sec_ids, create=False, name=sync_name)
        w = RingWriter(sec_id, sb, condition, capacity=4, arena_size=64)
        for i in range(n):
            w.append(i * 100, (i + 1) * 100, ("bar", i), frontier_close=(i + 1) * 100 + 99)
        sb.increment_rounds_done(sec_id)
        w.finish()
        w.close()
        sb.close()
    except Exception as exc:  # pragma: no cover - propagated to the parent
        error_queue.put(repr(exc))


# Under pytest-xdist the worker process runs execnet's I/O thread, and Python warns
# that forking a multi-threaded process may deadlock the child. The child only runs
# the target function and never touches that thread's locks.
@pytest.mark.filterwarnings('ignore:.*multi-threaded, use of fork:DeprecationWarning')
@pytest.mark.skipif(
    not _FORK_AVAILABLE,
    reason="the child target function is module-local; spawn-mode children "
           "cannot import it. Fork start method required.",
)
def __test_ring_child_process_append_parent_waits__(log):
    """A real child appends while the parent blocks on the per-sid Condition."""
    sec_ids = ["childprod"]
    # The OS names the block, as in a real run, so parallel workers cannot collide
    sb = SyncBlock(sec_ids, create=True)
    sync_name = sb.name
    conds = create_ring_conditions(sec_ids)
    cond = conds["childprod"]

    ctx = mp.get_context("fork")
    error_queue = ctx.Queue()
    n = 40
    proc = ctx.Process(
        target=_child_appender,
        args=("childprod", sync_name, sec_ids, cond, n, error_queue),
        daemon=True,
    )
    reader = RingReader("childprod", sb, cond)
    try:
        proc.start()

        # Block on the condition until the last bar's close is published —
        # no sleep-based polling anywhere.
        published = reader.wait_for_close(n * 100, timeout=30.0)
        if published:
            assert reader.last_close_at_or_before(n * 100) == (
                (n - 1) * 100, n * 100, ("bar", n - 1))
            # The ring grew and/or was compacted in the child; the parent follows
            assert reader.version >= 1

        # The last append wakes the parent before the child bumps rounds-done and
        # finishes the ring, so those are only settled once the child has exited
        proc.join(timeout=10)
        errors = []
        while not error_queue.empty():
            errors.append(error_queue.get_nowait())
        assert not errors, f"child errors: {errors}"
        assert published, "child never published"
        assert not proc.is_alive(), "child did not exit"
        assert proc.exitcode == 0
        assert sb.get_rounds_done("childprod") == 1
        assert reader.frontier_close() == FRONTIER_INF
        log.info("child ring: count=%d version=%d", reader.count(), reader.version)
    finally:
        if proc.is_alive():
            proc.terminate()
        last_version = sb.get_ring_version("childprod")
        reader.close()
        stale = RingBlock("childprod", create=False, version=last_version,
                          prefix=sb.block_prefix("childprod"))
        stale.close()
        stale.unlink()
        sb.close()
        sb.unlink()
