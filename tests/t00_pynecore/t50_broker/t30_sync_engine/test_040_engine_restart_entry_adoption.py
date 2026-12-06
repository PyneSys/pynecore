"""
Restart: entry anchors, COID adoption of live entry orders
"""
import pytest

from pynecore.core.broker.exceptions import (
    ExchangeConnectionError,
    ExchangeOrderRejectedError,
    OrderDispositionUnknownError,
)
from pynecore.core.broker.idempotency import (
    KIND_ENTRY,
    KIND_ENTRY_TRIGGERED,
    build_client_order_id,
    encode_wire_client_order_id,
)
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.plugin import TransientProviderError

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    MockBroker,
    _entry_order,
    _live_working_order,
    _restart_identity,
)


def __test_entry_reject_same_bar_retry_bumps_retry_seq_with_store__(tmp_path):
    """Store-backed same-bar reject retry still mints ``retry_seq=1`` despite replay re-seed."""
    # Same as ``__test_entry_reject_same_bar_retry_bumps_retry_seq__`` but with
    # a persisted ``store_ctx`` configured — the normal live mode. The bumped
    # reject anchor is intentionally never journaled (a restart must
    # re-evaluate fresh), so the start-of-cycle ``store_ctx.replay()`` cannot
    # reconstruct it. Without an explicit re-seed step the second same-bar
    # ``sync`` would wipe the in-memory bump and rebuild ``retry_seq=0`` with
    # the rejected bar's ``bar_ts_ms``, colliding with the spent COID. This
    # regression guards that the same-bar retry still mints a FRESH COID
    # (``retry_seq=1``) on the store-backed path.

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025",
                symbol=SYMBOL,
                timeframe="60",
                account_id="testbroker-demo",
                label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        b = MockBroker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos,
            symbol=SYMBOL,
            run_tag=RUN_TAG,
            mintick=1.0,
            store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        b.raise_on_next_entry = ExchangeOrderRejectedError(
            "Capital confirm REJECTED: RISK_CHECK"
        )

        engine.sync(BAR_TS)
        engine.sync(BAR_TS)

        assert len(b.entry_calls) == 2
        rejected, retried = b.entry_calls
        assert rejected.bar_ts_ms == retried.bar_ts_ms == BAR_TS
        assert rejected.retry_seq == 0
        assert retried.retry_seq == 1


def __test_entry_reject_later_bar_reemit_mints_fresh_anchor_with_store__(tmp_path):
    """Store-backed later-bar re-emit prunes the stale bump and stamps the current bar."""
    # Store-backed twin of
    # ``__test_entry_reject_later_bar_reemit_mints_fresh_anchor__``: once the
    # bar advances, the re-seed step must prune the stale bump (memory +
    # journal) so the later-bar re-emit is stamped with the CURRENT bar and
    # ``retry_seq=0``, not the rejected bar's identity.

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025",
                symbol=SYMBOL,
                timeframe="60",
                account_id="testbroker-demo",
                label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        b = MockBroker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos,
            symbol=SYMBOL,
            run_tag=RUN_TAG,
            mintick=1.0,
            store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        b.raise_on_next_entry = ExchangeOrderRejectedError(
            "Capital confirm REJECTED: RISK_CHECK"
        )

        engine.sync(BAR_TS)
        assert "L" not in engine.active_intents

        next_bar = BAR_TS + 60_000
        engine.sync(next_bar)

        assert len(b.entry_calls) == 2
        rejected, reemit = b.entry_calls
        assert rejected.bar_ts_ms == BAR_TS
        assert reemit.bar_ts_ms == next_bar
        assert reemit.retry_seq == 0
        assert engine.active_intents.keys() == {"L"}


@pytest.mark.parametrize('retry_lands', [
    pytest.param(True, id='materialised'),
    pytest.param(False, id='parked'),
])
def __test_entry_reject_then_materialized_retry_survives_restart__(tmp_path, retry_lands):
    """A materialised or parked ``retry_seq=1`` entry persists its anchor so a restart rebuilds its COID."""
    # A same-bar retry after an exchange reject mints retry_seq=1. The bumped
    # anchor is deliberately NOT journaled at build time (a non-materialised
    # retry must re-evaluate fresh after a restart). But once the retry
    # MATERIALISES — execute_entry succeeds and the order is live under the
    # retry_seq=1 COID — that identity MUST survive a restart: after replay,
    # _resolve_parent_opening_ref and every modify/cancel rebuild the parent
    # COID from _persisted_envelope_anchors. Without the materialisation-time
    # persistence, a restart reconstructs retry_seq=0 and targets the wrong COID
    # for the live order (native fail-safe retire / amend / cancel all miss).
    #
    # The same holds for the unknown-disposition (park) path: the same-bar
    # retry's execute_entry ends with OrderDispositionUnknownError, so the order
    # MAY be live at the broker under the retry_seq=1 COID. record_park persists
    # only the literal COID into pending_verifications, not the anchor that
    # _resolve_parent_opening_ref rebuilds from, so the bumped anchor must also
    # be journaled at park time.

    identity = RunIdentity(
        strategy_id="t025", symbol=SYMBOL, timeframe="60",
        account_id="testbroker-demo", label=None,
    )
    bumped_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=1,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(identity, script_source="src", script_path="t025.py")
        b = MockBroker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        b.raise_on_next_entry = ExchangeOrderRejectedError(
            "Capital confirm REJECTED: RISK_CHECK"
        )

        engine.sync(BAR_TS)   # reject -> bump to retry_seq=1
        if not retry_lands:
            b.raise_on_next_entry = OrderDispositionUnknownError(
                "simulated timeout", client_order_id=bumped_coid,
            )
        engine.sync(BAR_TS)   # same-bar retry -> retry_seq=1 materialises or parks

        assert len(b.entry_calls) == 2
        assert b.entry_calls[1].retry_seq == 1
        if retry_lands:
            assert engine.active_intents.keys() == {"L"}
        else:
            assert bumped_coid in engine.pending_verification

        # Simulate a process restart: end the live run instance, re-open the
        # same logical run_id, and build a fresh engine that replays the store.
        ctx.close()
        ctx2 = store.open_run(identity, script_source="src", script_path="t025.py")
        engine2 = OrderSyncEngine(
            broker=MockBroker(),  # type: ignore[arg-type]
            position=BrokerPosition(), symbol=SYMBOL,
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx2,
        )

        anchor = engine2._persisted_envelope_anchors.get("L")  # type: ignore[attr-defined]
        assert anchor is not None
        assert anchor.retry_seq == 1
        assert anchor.bar_ts_ms == BAR_TS

        # The real consumer: the parent COID rebuilt from the replayed anchor
        # carries the bumped retry_seq, matching the live order's identity.
        assert engine2._resolve_parent_opening_ref("L") == bumped_coid  # type: ignore[attr-defined]


def __test_restart_adopts_live_entry_coid_when_anchor_missing__(tmp_path):
    """On restart with no journal anchor, the scan adopts the live entry order's COID."""
    # The crash window Option C closes: a same-bar reject DELETEs the
    # retry_seq=0 journal row, the bumped retry_seq=1 materialises at the
    # broker, then the process crashes BEFORE the bump is journaled. On
    # restart the journal holds NO anchor for "L", but the working order is
    # live under the retry_seq=1 COID. Without adoption the engine would mint
    # a fresh retry_seq=0 id and double-open. The startup scan must instead
    # BIND the live working order to the re-declared entry intent so the diff
    # adopts it and dispatches NO fresh order — even when the script re-emits
    # the entry on a LATER bar than the one the order was placed on — while the
    # recovered anchor is still journaled so a modify/cancel rebuilds the exact
    # live COID.

    bumped_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=1,
    )
    later_bar = BAR_TS + 60_000
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b = MockBroker()
        b.open_orders = [_live_working_order(bumped_coid)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        engine.sync(later_bar)  # script re-emits "L" on a later bar

        # The live order is adopted, not re-dispatched: no duplicate is sent.
        assert len(b.entry_calls) == 0
        assert engine._order_mapping["L"] == ["live-1"]  # type: ignore[attr-defined]

        # The adoption journaled the recovered anchor — a second restart keeps it.
        ctx.close()
        ctx2 = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        engine2 = OrderSyncEngine(
            broker=MockBroker(),  # type: ignore[arg-type]
            position=BrokerPosition(), symbol=SYMBOL,
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx2,
        )
        anchor = engine2._persisted_envelope_anchors.get("L")  # type: ignore[attr-defined]
        assert anchor is not None
        assert anchor.bar_ts_ms == BAR_TS
        assert anchor.retry_seq == 1


def __test_re_entry_over_a_consumed_same_side_anchor_mints_a_fresh_coid__(tmp_path):
    """A replayed entry anchor whose fill is already closed is spent.

    The journal keeps an entry's envelope anchor so a restart rebuilds the
    exact live COID for modify/cancel and for the bracket legs. Once the
    durable row under that anchor is fully FILLED and CLOSED, the position
    the entry opened is gone: the anchor names an order the venue already
    consumed. A same-side re-entry on a later bar must therefore mint a
    fresh current-bar COID — rebuilding the old one hands a dedup-adopting
    venue's dead order back as the "dispatch" (no fill, no position, every
    bracket attach rejected). Live shape: bybit-inverse cycle 85, where the
    previous bot's filled entry anchor survived an exchange-position
    adoption and a reversal, and the re-entry went out under the spent id.
    """

    spent_coid = build_client_order_id(
        run_tag="prev", pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    later_bar = BAR_TS + 60_000
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        ctx.record_envelope(key="L", bar_ts_ms=BAR_TS, retry_seq=0, run_tag="prev")
        ctx.upsert_order(
            spent_coid, symbol=SYMBOL, side="buy", qty=1.0, filled_qty=1.0,
            state="confirmed", intent_key="L", pine_entry_id="L",
            exchange_order_id="xchg-prev",
        )
        ctx.close_order(spent_coid)
        b = MockBroker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0)

        engine.sync(later_bar)

        assert len(b.entry_calls) == 1
        envelope = b.entry_calls[0]
        assert envelope.client_order_id(KIND_ENTRY) != spent_coid
        assert (envelope.run_tag, envelope.bar_ts_ms, envelope.retry_seq) == (
            RUN_TAG, later_bar, 0)
        # The journal now carries the fresh anchor, not the consumed one.
        replayed, _ = ctx.replay()
        assert (replayed["L"].run_tag, replayed["L"].bar_ts_ms) == (RUN_TAG, later_bar)


def __test_re_entry_over_an_anchor_consumed_by_an_earlier_instance_mints_a_fresh_coid__(
        tmp_path):
    """An entry anchor spent by an EARLIER process instance is spent too.

    The journal's envelope anchors are scoped to the logical run, so they
    outlive a restart, while a restart re-homes only the LIVE order rows: a
    parent row filled and closed by an earlier instance stays with that
    instance. A re-entry under the same Pine id in a later instance must still
    see that row and mint a fresh current-bar COID. Measured live:
    capitalcom cycle 450, where the ``S3`` anchor of cycle 442 (its parent
    closed defensively) went out again two days later; the startup replay had
    seeded that COID into the late-parent-ENTRY cache, so the new ``S3`` fill
    was dropped and every later opposite entry deferred on it.
    """

    spent_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    later_bar = BAR_TS + 2 * 86_400_000
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        earlier = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        earlier.record_envelope(key="L", bar_ts_ms=BAR_TS, retry_seq=0, run_tag=RUN_TAG)
        earlier.upsert_order(
            spent_coid, symbol=SYMBOL, side="buy", qty=1.0, filled_qty=1.0,
            state="confirmed", intent_key="L", pine_entry_id="L",
            exchange_order_id="xchg-prev",
        )
        earlier.close_order(spent_coid)
        earlier.close()
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        assert ctx.run_instance_id != earlier.run_instance_id
        assert ctx.get_order(spent_coid) is None
        b = MockBroker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0)

        engine.sync(later_bar)

        assert len(b.entry_calls) == 1
        envelope = b.entry_calls[0]
        assert envelope.client_order_id(KIND_ENTRY) != spent_coid
        assert (envelope.run_tag, envelope.bar_ts_ms, envelope.retry_seq) == (
            RUN_TAG, later_bar, 0)
        replayed, _ = ctx.replay()
        assert (replayed["L"].run_tag, replayed["L"].bar_ts_ms) == (RUN_TAG, later_bar)
        ctx.close()


def __test_same_bar_re_entry_over_a_consumed_anchor_bumps_the_retry__(tmp_path):
    """On the anchor's own bar the consumed same-side anchor bumps instead.

    A fresh ``retry_seq=0`` mint on the same bar would rebuild the identical
    COID, so the spent anchor takes the reject-bump path: same bar, next
    retry — a distinct id the venue has never seen.
    """

    spent_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        ctx.record_envelope(key="L", bar_ts_ms=BAR_TS, retry_seq=0, run_tag=RUN_TAG)
        ctx.upsert_order(
            spent_coid, symbol=SYMBOL, side="buy", qty=1.0, filled_qty=1.0,
            state="confirmed", intent_key="L", pine_entry_id="L",
            exchange_order_id="xchg-prev",
        )
        ctx.close_order(spent_coid)
        b = MockBroker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0)

        engine.sync(BAR_TS)

        assert len(b.entry_calls) == 1
        envelope = b.entry_calls[0]
        assert envelope.client_order_id(KIND_ENTRY) != spent_coid
        assert (envelope.bar_ts_ms, envelope.retry_seq) == (BAR_TS, 1)


def __test_restart_adopted_entry_is_cancelled_not_duplicated__(tmp_path):
    """Restart binds the live entry order and a later cancel retires it.

    Reproduces the Capital.com / cTrader restart-adoption incident: phase A
    leaves a live entry working order; phase B re-declares the SAME entry. The
    first post-restart diff must ADOPT the live order (no second dispatch — the
    duplicate the venues created because they do not dedup working orders by
    client id), and when the script later drops the entry (``strategy.cancel``)
    the adopted order is retired instead of stranded.
    """

    live_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=0,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b = MockBroker()
        b.open_orders = [_live_working_order(live_coid, order_id="wo-1")]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        # First post-restart sync: adopt the live order, dispatch NOTHING.
        engine.sync(BAR_TS + 60_000)

        assert len(b.entry_calls) == 0
        assert engine._order_mapping["L"] == ["wo-1"]  # type: ignore[attr-defined]
        assert "L" in engine._active_intents  # type: ignore[attr-defined]

        # strategy.cancel(): the script stops declaring the entry.
        del pos.entry_orders["L"]
        engine.sync(BAR_TS + 120_000)

        # The adopted order is cancelled at the venue; still no duplicate entry.
        assert len(b.entry_calls) == 0
        assert len(b.cancel_calls) == 1
        assert "L" not in engine._order_mapping  # type: ignore[attr-defined]
        assert "L" not in engine._active_intents  # type: ignore[attr-defined]


def __test_clean_restart_equal_journal_anchor_adopts_not_duplicates__(tmp_path):
    """A CLEAN restart with journal and live order in agreement adopts, never duplicates.

    The exact reported incident shape (capitalcom.md / ctrader.md): phase A
    dispatches the entry THROUGH the engine, so the journal holds the
    retry_seq=0 envelope anchor; the process stops cleanly; phase B restarts
    with the working order still live under that same COID and the journal
    intact. Journal anchor == live anchor (same bar, retry 0 vs 0) — the two
    stores agree it is the SAME dispatch, so the first post-restart diff must
    bind the live order to the re-declared intent and dispatch NOTHING, and a
    later ``strategy.cancel`` must retire the adopted order.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        # --- Phase A: normal run dispatches the entry, journaling its envelope.
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b = MockBroker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)
        engine.sync(BAR_TS)
        assert len(b.entry_calls) == 1
        live_coid = b.entry_calls[0].client_order_id(KIND_ENTRY)
        ctx.close()  # clean stop

        # --- Phase B: restart — journal intact, working order live at the venue.
        ctx2 = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b2 = MockBroker()
        b2.open_orders = [_live_working_order(live_coid, order_id="wo-1")]
        pos2 = BrokerPosition()
        engine2 = OrderSyncEngine(
            broker=b2,  # type: ignore[arg-type]
            position=pos2, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx2,
        )
        pos2.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        engine2.sync(BAR_TS + 60_000)

        # No duplicate entry is dispatched; the live order is bound as the
        # active intent.
        assert len(b2.entry_calls) == 0
        assert engine2._order_mapping["L"] == ["wo-1"]  # type: ignore[attr-defined]
        assert "L" in engine2._active_intents  # type: ignore[attr-defined]

        # strategy.cancel(): the adopted order is retired, still no duplicate.
        del pos2.entry_orders["L"]
        engine2.sync(BAR_TS + 120_000)

        assert len(b2.entry_calls) == 0
        assert len(b2.cancel_calls) == 1
        assert "L" not in engine2._order_mapping  # type: ignore[attr-defined]
        assert "L" not in engine2._active_intents  # type: ignore[attr-defined]


def __test_restart_does_not_adopt_foreign_run_or_brand_new_entry__(tmp_path):
    """The restart scan ignores a foreign run_tag order and mints fresh for a brand-new entry."""
    # A live order from a DIFFERENT run_tag must be ignored, and a brand-new
    # entry with no live order must mint a fresh current-bar retry_seq=0 — the
    # scan only adopts this run's own entry orders.

    foreign = build_client_order_id(
        run_tag="zzzz", pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=3,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b = MockBroker()
        b.open_orders = [_live_working_order(foreign)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        engine.sync(BAR_TS)

        assert len(b.entry_calls) == 1
        assert b.entry_calls[0].bar_ts_ms == BAR_TS
        assert b.entry_calls[0].retry_seq == 0


def __test_restart_skips_ambiguous_live_entry_orders__(tmp_path):
    """Two live entry orders with distinct ``(bar, retry_seq)`` are ambiguous, so no adoption."""
    # Two live orders for the same entry pid_hash with DISTINCT
    # (bar_ts_ms, retry_seq) tuples are ambiguous — the engine never produces
    # two live working orders for one entry, so adoption is skipped and the
    # entry mints fresh rather than guessing.

    coid_a = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=1,
    )
    coid_b = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS + 60_000,
        kind=KIND_ENTRY, retry_seq=2,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b = MockBroker()
        b.open_orders = [
            _live_working_order(coid_a, order_id="live-a"),
            _live_working_order(coid_b, order_id="live-b"),
        ]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        engine.sync(BAR_TS)

        assert len(b.entry_calls) == 1
        assert b.entry_calls[0].retry_seq == 0
        assert b.entry_calls[0].bar_ts_ms == BAR_TS


def __test_restart_collapses_both_set_entry_legs_to_one_anchor__(tmp_path):
    """Both-set entry legs share one ``(bar, retry_seq)`` tuple, so the anchor is adopted."""
    # A both-set entry's KIND_ENTRY (LIMIT) and KIND_ENTRY_TRIGGERED (MARKET) legs
    # share the SAME pinned (bar_ts_ms, retry_seq), so two live legs collapse
    # to one distinct tuple and are NOT treated as ambiguous — the anchor is
    # adopted.

    coid_limit = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=1,
    )
    coid_stop = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY_TRIGGERED, retry_seq=1,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b = MockBroker()
        b.open_orders = [
            _live_working_order(coid_limit, order_id="live-e"),
            _live_working_order(coid_stop, order_id="live-b"),
        ]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        engine.sync(BAR_TS + 60_000)

        # Both live legs are bound to the entry intent; nothing is re-dispatched.
        assert len(b.entry_calls) == 0
        assert sorted(engine._order_mapping["L"]) == ["live-b", "live-e"]  # type: ignore[attr-defined]


def __test_restart_adopts_wire_form_live_entry_coid__(tmp_path):
    """A short-budget venue echoes wire ids; adoption forward-hash matches them."""
    # Same crash window as the canonical adoption test, but the venue's
    # client-id budget (20) forces the wire form: the echoed id carries
    # run/bar/kind raw and hides pid/retry in the hash tail, so the scan
    # snapshots the order whole and the builder recovers (bar, retry) by
    # rebuilding candidate canonical ids and comparing the re-encoded wire
    # form. The re-dispatch must be byte-identical to the live order's id.

    wire_coid = encode_wire_client_order_id(
        build_client_order_id(
            run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
            kind=KIND_ENTRY, retry_seq=1,
        ),
        20,
    )
    assert len(wire_coid) == 20
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b = MockBroker()
        b.client_order_id_max_len = 20
        b.open_orders = [_live_working_order(wire_coid)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        engine.sync(BAR_TS + 60_000)  # script re-emits "L" on a later bar

        # The wire-form live order is bound to the intent and adopted, not
        # re-dispatched; the recovered anchor is still journaled below.
        assert len(b.entry_calls) == 0
        assert engine._order_mapping["L"] == ["live-1"]  # type: ignore[attr-defined]

        # The adoption journaled the recovered anchor — a restart keeps it.
        ctx.close()
        ctx2 = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        engine2 = OrderSyncEngine(
            broker=MockBroker(),  # type: ignore[arg-type]
            position=BrokerPosition(), symbol=SYMBOL,
            run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx2,
        )
        anchor = engine2._persisted_envelope_anchors.get("L")  # type: ignore[attr-defined]
        assert anchor is not None
        assert anchor.bar_ts_ms == BAR_TS
        assert anchor.retry_seq == 1


def __test_restart_ignores_foreign_wire_form_order__(tmp_path):
    """A wire id from a different run_tag is ignored; the entry mints fresh."""

    foreign_wire = encode_wire_client_order_id(
        build_client_order_id(
            run_tag="zzzz", pine_id="L", bar_ts_ms=BAR_TS,
            kind=KIND_ENTRY, retry_seq=3,
        ),
        20,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b = MockBroker()
        b.client_order_id_max_len = 20
        b.open_orders = [_live_working_order(foreign_wire)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        engine.sync(BAR_TS)

        assert len(b.entry_calls) == 1
        assert b.entry_calls[0].bar_ts_ms == BAR_TS
        assert b.entry_calls[0].retry_seq == 0


@pytest.mark.parametrize('fault', [
    pytest.param(ExchangeConnectionError("broker down"), id='exchange_connection_error'),
    pytest.param(TransientProviderError("broker link dropped"), id='raw_transient_provider_error'),
])
def __test_restart_scan_connection_error_skips_sync_and_retries__(tmp_path, fault):
    """A scan ``get_open_orders`` failure skips the sync and retries adoption next sync."""
    # If get_open_orders fails transiently during the scan, the sync is
    # skipped (no fresh dispatch can mint a colliding COID) and the scan flag
    # stays unset so the next sync retries. Once the broker recovers and the
    # live order is visible, adoption proceeds. A raw retryable ProviderError
    # the plugin did not translate is mapped by the read backstop and parks
    # the same way as an explicit ExchangeConnectionError, instead of crashing.

    bumped_coid = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=1,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        b = MockBroker()
        b.raise_on_next_get_open_orders = fault
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        engine.sync(BAR_TS)  # scan hits the transient fault -> sync skipped, no crash

        assert len(b.entry_calls) == 0
        assert engine._restart_entry_scan_done is False  # type: ignore[attr-defined]

        b.open_orders = [_live_working_order(bumped_coid)]
        engine.sync(BAR_TS)  # broker recovered -> scan + adoption

        assert engine._restart_entry_scan_done is True  # type: ignore[attr-defined]
        # Once the live order is visible it is adopted, not re-dispatched.
        assert len(b.entry_calls) == 0
        assert engine._order_mapping["L"] == ["live-1"]  # type: ignore[attr-defined]


def __test_restart_adopts_higher_same_bar_retry_over_journal_anchor__(tmp_path):
    """A higher same-bar live retry is adopted over a lower journaled anchor."""
    # Double-bump crash: the journal holds retry_seq=1, but a SECOND same-bar
    # reject bumped to retry_seq=2 and that order ACKed at the broker before
    # the crash. The same-bar higher live retry is authoritative over the
    # journal anchor.

    coid2 = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS,
        kind=KIND_ENTRY, retry_seq=2,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        ctx.record_envelope(key="L", bar_ts_ms=BAR_TS, retry_seq=1, run_tag=RUN_TAG)
        b = MockBroker()
        b.open_orders = [_live_working_order(coid2)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        engine.sync(BAR_TS)

        # The higher same-bar live order is bound and adopted, not re-dispatched.
        assert len(b.entry_calls) == 0
        assert engine._order_mapping["L"] == ["live-1"]  # type: ignore[attr-defined]


def __test_restart_keeps_journal_anchor_on_cross_bar_live_retry__(tmp_path):
    """A cross-bar higher live retry is an orphan; the journal anchor stays authoritative."""
    # A higher live retry on a DIFFERENT bar than the journal anchor is a shape
    # the engine never produces (a bar advance resets retry to 0). It is treated
    # as an orphan: the journal anchor stays authoritative, no adoption.

    cross_bar = build_client_order_id(
        run_tag=RUN_TAG, pine_id="L", bar_ts_ms=BAR_TS + 60_000,
        kind=KIND_ENTRY, retry_seq=2,
    )
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t025.py")
        ctx.record_envelope(key="L", bar_ts_ms=BAR_TS, retry_seq=1, run_tag=RUN_TAG)
        b = MockBroker()
        b.open_orders = [_live_working_order(cross_bar)]
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos, symbol=SYMBOL, run_tag=RUN_TAG,
            mintick=1.0, store_ctx=ctx,
        )
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=50_000.0)

        engine.sync(BAR_TS)

        assert len(b.entry_calls) == 1
        assert b.entry_calls[0].bar_ts_ms == BAR_TS
        assert b.entry_calls[0].retry_seq == 1


def __test_refresh_anchors_after_orphan_retire_drops_stale_envelope__(tmp_path):
    """Engine in-memory anchor cache must be refreshable after retire.

    Reproduces the live-trade crash where ``_retire_startup_orphans``
    deletes a stale ``envelopes`` row via ``record_complete`` AFTER the
    engine has already loaded the anchor into
    ``_persisted_envelope_anchors`` in ``__init__``. Without
    ``refresh_anchors_from_store`` the next ``_build_envelope`` would
    pop the stale ``bar_ts_ms`` and emit a ``client_order_id`` that
    collides with the just-retired (and closed_ts_ms-stamped) order
    row — the row stays invisible to ``iter_live_orders`` and the
    next ``execute_exit`` raises ``no confirmed entry row``.
    """

    stale_bar_ts = 1_700_000_000_000  # represents an earlier-run anchor
    fresh_bar_ts = 1_700_000_060_000  # the bar the new sync is processing

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025",
                symbol=SYMBOL,
                timeframe="60",
                account_id="testbroker-demo",
                label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.record_envelope(key='L', bar_ts_ms=stale_bar_ts, retry_seq=0, run_tag=RUN_TAG)

        b = MockBroker()
        pos = BrokerPosition()
        engine = OrderSyncEngine(
            broker=b,  # type: ignore[arg-type]
            position=pos,
            symbol=SYMBOL,
            run_tag=RUN_TAG,
            mintick=1.0,
            store_ctx=ctx,
        )
        assert 'L' in engine._persisted_envelope_anchors
        assert engine._persisted_envelope_anchors['L'].bar_ts_ms == stale_bar_ts

        # Simulate the plugin's startup orphan retire: SQLite envelope row
        # gone, but the engine's in-memory cache is still stale.
        ctx.record_complete('L')
        assert 'L' in engine._persisted_envelope_anchors

        # The fix: refresh re-reads from the store.
        engine.refresh_anchors_from_store()
        assert 'L' not in engine._persisted_envelope_anchors

        # Sanity: a subsequent dispatch builds the envelope from
        # ``_current_bar_ts_ms`` (set by ``sync``) — not the stale anchor.
        pos.entry_orders['L'] = _entry_order('L', 1.0, limit=50_000.0)
        engine.sync(fresh_bar_ts)
        assert len(b.entry_calls) == 1
        assert b.entry_calls[0].bar_ts_ms == fresh_bar_ts
