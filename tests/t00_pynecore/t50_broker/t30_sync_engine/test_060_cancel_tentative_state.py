"""
Cancel-tentative state machine of partial bracket legs

Covers the two-level (leg-state + envelope/intent shadow map) design
that protects partial bracket pending legs against ambiguous broker
cancel dispositions (``OrderDispositionUnknownError`` swallowed by
:meth:`OrderSyncEngine._dispatch_cancel`). See the cancel-tentative
state design dossier for the full specification.

Engine-isolated tests exercise the
:class:`SoftwarePartialBracketEngine` API directly without a sync
engine or broker. Sync-engine integration tests wire a minimal
:class:`_MockBroker` that controls the cancel-pathway return values
deterministically.
"""
import logging
import sqlite3
import time

import pytest

from pynecore.core.broker.exceptions import (
    OrderDispositionUnknownError,
)
from pynecore.core.broker.models import (
    BrokerEvent,
    CancelDispositionOutcome,
    CancelIntent,
    DispatchEnvelope,
    EntryDeferredCancelDispositionPendingEvent,
    EntryIntent,
    ExitIntent,
    OrderType,
    PartialBracketCancelTentativeDegradedEvent,
    PartialBracketCancelTentativeResolvedEvent,
    PartialBracketCancelTentativeStartedEvent,
    QuarantineEnteredEvent,
    QuarantineKind,
)
from pynecore.core.broker.native_failsafe_manager import FailsafeHealth
from pynecore.core.broker import software_partial_bracket_engine as spbe_mod
from pynecore.core.broker.software_partial_bracket_engine import (
    SoftwarePartialBracketEngine,
    _leg_from_row,
)
from pynecore.core.broker.storage import BrokerStore, OrderRow
from pynecore.core.broker.store_helpers import (
    EXTRAS_KEY_CANCEL_TENTATIVE_SINCE_TS_MS,
    EXTRAS_KEY_INTENT_PARTIAL_QTY,
    EXTRAS_KEY_LEG_KIND,
    EXTRAS_KEY_LEG_STATE,
    EXTRAS_KEY_PARENT_ENTRY_DISPATCH_REF,
    EXTRAS_KEY_PARENT_PINE_ENTRY_ID,
    EXTRAS_KEY_TRIGGER_OFFSET,
    LEG_KIND_SL_PARTIAL,
    LEG_KIND_TP_PARTIAL,
    LEG_KIND_TRAIL_PARTIAL,
    LEG_STATE_ABORTED_PARENT_GONE,
    LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED,
    LEG_STATE_ARMED,
    LEG_STATE_CANCEL_TENTATIVE,
    LEG_STATE_PENDING_ENTRY,
    STATE_PARTIAL_BRACKET_LEG,
)
from pynecore.core.broker.sync_engine import OrderSyncEngine, _CancelTentativeMeta
from pynecore.lib.strategy import Trade

from .._cancel_tentative_harness import (
    BAR_TS,
    _ct_order_event,
    _mk_engine,
    _mk_leg,
    _MockBroker,
    _run_identity,
    RUN_TAG,
    _seed_parent_intent_and_leg,
    SYMBOL,
)


def _mk_engine_only() -> SoftwarePartialBracketEngine:
    """Engine instance without storage — extras-only persistence."""
    return SoftwarePartialBracketEngine(store_ctx=None)


# === Engine-isolated ======================================================


def __test_cancel_tentative_marks_pending_entry_legs__():
    """``mark_legs_cancel_tentative`` flips PENDING_ENTRY → CANCEL_TENTATIVE."""
    engine = _mk_engine_only()
    leg = _mk_leg()
    engine.register_leg(leg)
    flipped = engine.mark_legs_cancel_tentative(
        'parent', reason='broker_timeout', now_ms=BAR_TS,
    )
    assert len(flipped) == 1
    assert leg.leg_state == LEG_STATE_CANCEL_TENTATIVE
    assert leg.extras[EXTRAS_KEY_CANCEL_TENTATIVE_SINCE_TS_MS] == BAR_TS
    assert leg.extras['cancel_tentative_reason'] == 'broker_timeout'
    assert engine.has_cancel_tentative_legs('parent') is True


def __test_cancel_tentative_does_not_affect_armed_legs__():
    """Armed legs MUST NOT be flipped by ``mark_legs_cancel_tentative``."""
    engine = _mk_engine_only()
    leg = _mk_leg(leg_state=LEG_STATE_ARMED)
    engine.register_leg(leg)
    flipped = engine.mark_legs_cancel_tentative(
        'parent', reason='broker_timeout', now_ms=BAR_TS,
    )
    assert flipped == []
    assert leg.leg_state == LEG_STATE_ARMED
    assert EXTRAS_KEY_CANCEL_TENTATIVE_SINCE_TS_MS not in leg.extras


def __test_iter_cancel_tentative_parents_dedups_trio__():
    """A TP+SL+TRAIL trio under one parent yields ONE parent key, not three."""
    engine = _mk_engine_only()
    for kind in (LEG_KIND_TP_PARTIAL, LEG_KIND_SL_PARTIAL, LEG_KIND_TRAIL_PARTIAL):
        engine.register_leg(_mk_leg(
            coid=f'leg-{kind}', pine_id=f'exit_{kind}', leg_kind=kind,
        ))
    engine.mark_legs_cancel_tentative(
        'parent', reason='broker_timeout', now_ms=BAR_TS,
    )
    parents = engine.iter_cancel_tentative_parents()
    assert parents == {'parent'}


def __test_restore_cancel_tentative_parent_filled_returns_armed__():
    """``restore(parent_filled=True)`` → leg armed."""
    engine = _mk_engine_only()
    leg = _mk_leg()
    engine.register_leg(leg)
    engine.mark_legs_cancel_tentative(
        'parent', reason='r', now_ms=BAR_TS,
    )
    restored = engine.restore_legs_from_cancel_tentative(
        'parent', parent_filled=True, reason='already_filled',
    )
    assert len(restored) == 1
    assert leg.leg_state == LEG_STATE_ARMED
    assert leg.extras[EXTRAS_KEY_CANCEL_TENTATIVE_SINCE_TS_MS] is None
    assert engine.has_cancel_tentative_legs('parent') is False


def __test_restore_cancel_tentative_parent_pending_returns_pending_entry__():
    """``restore(parent_filled=False)`` → leg pending_entry."""
    engine = _mk_engine_only()
    leg = _mk_leg()
    engine.register_leg(leg)
    engine.mark_legs_cancel_tentative(
        'parent', reason='r', now_ms=BAR_TS,
    )
    engine.restore_legs_from_cancel_tentative(
        'parent', parent_filled=False, reason='still_pending',
    )
    assert leg.leg_state == LEG_STATE_PENDING_ENTRY


def __test_confirm_cancel_tentative_marks_aborted_and_closes__():
    """``confirm_cancel_tentative`` → ABORTED_PARENT_NEVER_ARRIVED + evicted."""
    engine = _mk_engine_only()
    leg = _mk_leg()
    engine.register_leg(leg)
    engine.mark_legs_cancel_tentative(
        'parent', reason='r', now_ms=BAR_TS,
    )
    confirmed = engine.confirm_cancel_tentative('parent', reason='confirmed')
    assert len(confirmed) == 1
    assert leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED
    # Evicted from in-memory ledger (close_row=True).
    assert engine.get_leg(leg.key) is None
    assert engine.has_cancel_tentative_legs('parent') is False


def __test_idempotent_restore_after_confirm_is_noop__():
    """Restore after confirm: idempotent no-op (no exception, empty list)."""
    engine = _mk_engine_only()
    leg = _mk_leg()
    engine.register_leg(leg)
    engine.mark_legs_cancel_tentative(
        'parent', reason='r', now_ms=BAR_TS,
    )
    engine.confirm_cancel_tentative('parent', reason='confirmed')
    # A late event-driven restore arrives after the reconcile-driven confirm.
    result = engine.restore_legs_from_cancel_tentative(
        'parent', parent_filled=True, reason='late_event',
    )
    assert result == []


# === Sync-engine integration =============================================


def __test_dispatch_cancel_unknown_disposition_enters_cancel_tentative__():
    """``_dispatch_cancel`` swallows the unknown disposition → shadow-map populated + leg flipped.

    Mapping and envelope are RETAINED (the reconcile retry needs them);
    the diff-loop's adoption check sees the tentative flag and defers.
    """
    events: list[BrokerEvent] = []
    broker = _MockBroker(
        raise_on_cancel=[OrderDispositionUnknownError(
            "cancel timed out", client_order_id='xchg-parent',
        )],
    )
    engine = _mk_engine(broker, events=events)
    intent = _seed_parent_intent_and_leg(engine)
    wall_before_ms = int(time.time() * 1000)
    engine._dispatch_cancel(intent)
    wall_after_ms = int(time.time() * 1000)
    assert intent.intent_key in engine._cancel_disposition_pending
    meta = engine._cancel_disposition_pending[intent.intent_key]
    # The stale-grace deadline is anchored on wall-clock time, NOT
    # the bar timestamp — a seconds-based grace must age in real time
    # so it does not depend on the chart timeframe. See
    # :meth:`OrderSyncEngine._cancel_tentative_now_ms`.
    assert wall_before_ms <= meta.since_ts_ms <= wall_after_ms
    assert meta.since_ts_ms != BAR_TS
    assert intent.intent_key in engine._order_mapping  # retained
    assert intent.intent_key in engine._envelopes  # retained
    # Started-event emitted exactly once.
    started = [e for e in events
               if isinstance(e, PartialBracketCancelTentativeStartedEvent)]
    assert len(started) == 1
    assert started[0].intent_key == intent.intent_key
    # Leg in CANCEL_TENTATIVE.
    legs = list(engine._partial_bracket_engine.iter_legs())
    assert len(legs) == 1
    assert legs[0].leg_state == LEG_STATE_CANCEL_TENTATIVE


def __test_dispatch_cancel_strict_remains_unaffected__():
    """``_dispatch_cancel_strict`` still raises and sets no cancel-tentative state.

    ``_dispatch_cancel_strict`` continues to raise
    ``OrderDispositionUnknownError`` — no cancel-tentative state set."""
    broker = _MockBroker(
        raise_on_cancel=[OrderDispositionUnknownError(
            "strict cancel timed out", client_order_id='xchg-parent',
        )],
    )
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    with pytest.raises(OrderDispositionUnknownError):
        engine._dispatch_cancel_strict(intent)
    # Strict path did NOT mark cancel-tentative.
    assert engine._cancel_disposition_pending == {}


def __test_diff_loop_defers_reissue_while_cancel_tentative__():
    """A fresh EntryIntent on a tentative parent defers with an audit event and no broker dispatch.

    A fresh EntryIntent on a tentative parent ⇒ defer + audit event,
    no broker dispatch."""
    events: list[BrokerEvent] = []
    broker = _MockBroker()
    engine = _mk_engine(broker, events=events)
    # Seed shadow map directly so the test doesn't depend on
    # _dispatch_cancel's plumbing.
    from pynecore.core.broker.sync_engine import _CancelTentativeMeta
    engine._cancel_disposition_pending['parent'] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._current_bar_ts_ms = BAR_TS
    new_intent = EntryIntent(
        pine_id='parent', symbol=SYMBOL, side='buy', qty=1.0,
        order_type=OrderType.MARKET,
    )
    engine._diff_and_dispatch([new_intent])
    # Refuse-and-defer: not adopted, not dispatched.
    assert 'parent' not in engine._active_intents
    # Audit event emitted.
    deferred = [e for e in events
                if isinstance(e, EntryDeferredCancelDispositionPendingEvent)]
    assert len(deferred) == 1
    assert deferred[0].intent_key == 'parent'


def __test_reconcile_cancel_confirmed_resolves_and_clears__():
    """``reconcile()`` retry → CANCEL_CONFIRMED → leg aborted, state cleared."""
    events: list[BrokerEvent] = []
    broker = _MockBroker(
        cancel_outcomes=[CancelDispositionOutcome.CANCEL_CONFIRMED],
    )
    engine = _mk_engine(broker, events=events)
    intent = _seed_parent_intent_and_leg(engine)
    from pynecore.core.broker.sync_engine import _CancelTentativeMeta
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    # Drive the cancel-retry-loop directly (skip the full reconcile
    # pre-amble that would need a stocked broker).
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)
    assert engine._cancel_disposition_pending == {}
    assert intent.intent_key not in engine._order_mapping
    assert intent.intent_key not in engine._envelopes
    assert intent.intent_key not in engine._active_intents
    # Resolved-event emitted with the correct outcome.
    resolved = [e for e in events
                if isinstance(e, PartialBracketCancelTentativeResolvedEvent)]
    assert len(resolved) == 1
    assert resolved[0].outcome is CancelDispositionOutcome.CANCEL_CONFIRMED
    assert resolved[0].via == 'reconcile_retry'


@pytest.mark.parametrize('outcome', [
    CancelDispositionOutcome.CANCEL_CONFIRMED,
    CancelDispositionOutcome.TOO_LATE_TO_CANCEL,
    CancelDispositionOutcome.STILL_OPEN,
])
def __test_the_venue_echo_after_a_retry_confirmed_cancel_is_the_bots_own__(caplog, outcome):
    """A ``cancelled`` push arriving after the retry confirmed the cancel is not external.

    The retry's answer can beat the venue's push: its teardown drops the
    order's mapping, so the late push matches no intent any more.
    """
    engine = _mk_engine(_MockBroker(cancel_outcomes=[outcome]))
    intent = _seed_parent_intent_and_leg(engine)
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)
    assert intent.intent_key not in engine._order_mapping

    with caplog.at_level(logging.INFO, logger="pyne_core_logger"):
        engine._route_event(_ct_order_event('cancelled', filled_qty=0.0, fill_qty=None))

    messages = " ".join(rec.getMessage() for rec in caplog.records)
    assert "strategy cancel confirmed" in messages
    assert "external cancel observed" not in messages
    assert 'xchg-parent' not in engine._strategy_cancel_expected_ids
    assert engine.quarantined is False


def __test_a_cancelled_event_resolving_the_tentative_leaves_no_expected_id__():
    """The push that resolves the cancel is consumed: no id stays marked as expected."""
    engine = _mk_engine(_MockBroker())
    intent = _seed_parent_intent_and_leg(engine)
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._route_event(_ct_order_event('cancelled', filled_qty=0.0, fill_qty=None))
    assert engine._cancel_disposition_pending == {}
    assert 'xchg-parent' not in engine._strategy_cancel_expected_ids


@pytest.mark.parametrize('open_qty', [0.0, 1.0], ids=['flat', 'position-open'])
def __test_a_retry_confirmed_cancel_ends_the_failsafe_of_a_flat_parent_only__(open_qty):
    """The retry's teardown retires the parent's fail-safe unless a position is open under it.

    A state a restart restored as ``DEGRADING`` would otherwise outlive the
    cancelled entry and block every new entry of a flat symbol. A position
    held under the same entry id keeps its fail-safe.
    """
    engine = _mk_engine(_MockBroker(
        cancel_outcomes=[CancelDispositionOutcome.CANCEL_CONFIRMED]))
    intent = _seed_parent_intent_and_leg(engine)
    (leg,) = list(engine._partial_bracket_engine.iter_legs())
    ref = leg.parent_entry_dispatch_ref
    assert ref is not None
    manager = engine._native_failsafe_manager
    manager.register_parent(
        parent_entry_dispatch_ref=ref, symbol=SYMBOL, parent_side='long',
        mintick=engine._mintick, minmove=engine._minmove, pricescale=engine._pricescale,
        pending_confirmation=True, now_ms=float(BAR_TS),
    )
    assert manager.entry_block_cause(SYMBOL) == 'degrading'
    engine._parent_open_exposure = (  # type: ignore[method-assign]
        lambda _from_entry: (open_qty, 1.0 if open_qty else 0.0))
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)

    assert engine._cancel_disposition_pending == {}
    assert manager.entry_block_cause(SYMBOL) == ('degrading' if open_qty else None)


def _degraded(engine: OrderSyncEngine, key: str) -> bool:
    """The parent is degraded: an entry block holds under its cause, and the
    entry stays tentative so the probe goes on."""
    return (engine.quarantined
            and engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
            and engine._entry_block_causes.get(f"cancel_disposition:{key}")
            == 'partial_bracket_cancel_disposition_unresolved'
            and key in engine._cancel_disposition_pending)


def __test_reconcile_stale_grace_promotes_to_a_degraded_entry_block__():
    """Stale-grace expiry after an in-session retry degrades into an entry block.

    Stale-grace expiry after an in-session retry ⇒ degraded: new entries are blocked, the
    process stays alive and the entry stays tentative.

    ``retry_count=1`` records that one ``execute_cancel_with_outcome``
    attempt already ran in this session — the precondition the
    degradation requires (a zero-retry expired entry gets probed first,
    see ``__test_stale_anchor_restart_probes_before_degrading__``).
    """
    events: list[BrokerEvent] = []
    broker = _MockBroker()
    engine = _mk_engine(broker, events=events,
                       cancel_tentative_stale_grace_s=1.0)
    intent = _seed_parent_intent_and_leg(engine)
    from pynecore.core.broker.sync_engine import _CancelTentativeMeta
    # Anchor 5s in the past — well beyond the 1s stale grace.
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS - 5_000, reason='broker_timeout', retry_count=1,
    )
    engine._drive_cancel_tentative(now_ms=BAR_TS)
    # Degraded: entry block latched under its own cause.
    assert _degraded(engine, intent.intent_key)
    # Degraded-event emitted.
    degraded = [e for e in events
                if isinstance(e, PartialBracketCancelTentativeDegradedEvent)]
    assert len(degraded) == 1
    assert degraded[0].intent_key == intent.intent_key
    # The quarantine is entered once, with the stable reason.
    entered = [e for e in events if isinstance(e, QuarantineEnteredEvent)]
    assert len(entered) == 1
    assert entered[0].reason == 'partial_bracket_cancel_disposition_unresolved'
    assert entered[0].kind is QuarantineKind.ENTRY_BLOCK


def __test_degraded_cancel_disposition_keeps_probing_and_ends_its_entry_block__():
    """A degraded parent is probed until the venue answers, which ends the entry block.

    A degraded parent is probed on with the venue re-read backoff, never abandoned: the
    venue's definite answer resolves it, and the next reconcile ends the entry block by
    itself.
    """
    events: list[BrokerEvent] = []
    broker = _MockBroker(cancel_outcomes=[
        CancelDispositionOutcome.UNKNOWN, CancelDispositionOutcome.CANCEL_CONFIRMED,
    ])
    engine = _mk_engine(broker, events=events, cancel_tentative_stale_grace_s=1.0)
    intent = _seed_parent_intent_and_leg(engine)
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS - 5_000, reason='broker_timeout', retry_count=1,
    )
    engine._mark_reads_confirmed()
    engine._drive_cancel_tentative(now_ms=BAR_TS)
    assert _degraded(engine, intent.intent_key)
    assert broker.cancel_with_outcome_calls == []
    # Within the first backoff delay nothing is asked.
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)
    assert broker.cancel_with_outcome_calls == []
    # Past it the venue is asked again; an UNKNOWN keeps the entry degraded.
    engine._drive_cancel_tentative(now_ms=BAR_TS + 6_000)
    assert len(broker.cancel_with_outcome_calls) == 1
    assert _degraded(engine, intent.intent_key)
    # The delay doubled: the next probe waits 10 s, then the venue answers.
    engine._drive_cancel_tentative(now_ms=BAR_TS + 12_000)
    assert len(broker.cancel_with_outcome_calls) == 1
    engine._drive_cancel_tentative(now_ms=BAR_TS + 17_000)
    assert len(broker.cancel_with_outcome_calls) == 2
    assert intent.intent_key not in engine._cancel_disposition_pending
    assert len([e for e in events
                if isinstance(e, PartialBracketCancelTentativeDegradedEvent)]) == 1
    engine._resolve_entry_block_causes(now_ms=BAR_TS + 18_000)
    assert not engine.quarantined
    assert not engine._stale_cancel_dispositions


def __test_stale_grace_waits_while_broker_reads_unconfirmed__():
    """A REST outage must not turn cancel-tentative into a halt.

    With the broker view unconfirmed every probe answers ``UNKNOWN``
    because the venue is unreachable, not because it is ambiguous: the
    loop keeps probing, never promotes, and drops the retry count so the
    halt needs one fresh in-session ``UNKNOWN`` once reads recover.
    """
    events: list[BrokerEvent] = []
    broker = _MockBroker()
    engine = _mk_engine(broker, events=events,
                        cancel_tentative_stale_grace_s=1.0)
    intent = _seed_parent_intent_and_leg(engine)
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS - 5_000, reason='broker_timeout', retry_count=1,
    )
    engine._mark_reads_unconfirmed()
    engine._drive_cancel_tentative(now_ms=BAR_TS)
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)
    # Grace expired with an in-session retry, yet no halt: the venue is down.
    assert engine.quarantined is False
    assert len(broker.cancel_with_outcome_calls) == 2
    meta = engine._cancel_disposition_pending[intent.intent_key]
    assert meta.retry_count == 0
    assert not [e for e in events
                if isinstance(e, PartialBracketCancelTentativeDegradedEvent)]
    # Reads recover: the first pass probes again (fresh evidence), the
    # second pass halts on the persistent UNKNOWN.
    engine._mark_reads_confirmed()
    engine._drive_cancel_tentative(now_ms=BAR_TS + 2_000)
    assert engine.quarantined is False
    assert len(broker.cancel_with_outcome_calls) == 3
    assert meta.retry_count == 1
    engine._drive_cancel_tentative(now_ms=BAR_TS + 3_000)
    assert _degraded(engine, intent.intent_key)
    assert len(broker.cancel_with_outcome_calls) == 3


def __test_transport_failure_on_cancel_probe_is_not_venue_evidence__():
    """A cancel probe that never reached the venue must not feed the halt.

    A flaky link can refuse individual requests while the periodic reads
    still succeed, so the broker view stays confirmed. Each refused probe
    raises ``OrderDispositionUnknownError`` from the plugin; the loop keeps
    the entry armed, resets the retry count (no answer is no evidence), and
    never promotes on those alone. Only a probe the venue answered with
    ``UNKNOWN`` counts, and the pass after it halts.
    """
    events: list[BrokerEvent] = []
    broker = _MockBroker(raise_on_cancel_with_outcome=[
        OrderDispositionUnknownError("refused", client_order_id='xchg-parent'),
        OrderDispositionUnknownError("refused", client_order_id='xchg-parent'),
        OrderDispositionUnknownError("refused", client_order_id='xchg-parent'),
    ])
    engine = _mk_engine(broker, events=events,
                        cancel_tentative_stale_grace_s=1.0)
    intent = _seed_parent_intent_and_leg(engine)
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS - 5_000, reason='broker_timeout',
    )
    engine._mark_reads_confirmed()
    for step in range(1, 4):
        engine._drive_cancel_tentative(now_ms=BAR_TS + step * 1_000)
    meta = engine._cancel_disposition_pending[intent.intent_key]
    assert engine.quarantined is False
    assert len(broker.cancel_with_outcome_calls) == 3
    assert meta.retry_count == 0
    assert meta.last_retry_outcome is CancelDispositionOutcome.UNKNOWN
    assert not [e for e in events
                if isinstance(e, PartialBracketCancelTentativeDegradedEvent)]
    # The venue answers UNKNOWN once the link is back: that probe is the
    # first real evidence, and the next pass halts on it.
    engine._drive_cancel_tentative(now_ms=BAR_TS + 4_000)
    assert engine.quarantined is False
    assert len(broker.cancel_with_outcome_calls) == 4
    assert meta.retry_count == 1
    engine._drive_cancel_tentative(now_ms=BAR_TS + 5_000)
    assert _degraded(engine, intent.intent_key)
    assert len(broker.cancel_with_outcome_calls) == 4


def __test_dispatch_cancel_unknown_preserves_entry_envelope__():
    """Cancel-tentative entry keeps the original ``EntryIntent`` envelope in ``_envelopes``.

    Cancel-tentative entry must KEEP the original ``EntryIntent`` envelope
    in ``_envelopes``. A later ALREADY_FILLED resolution recovers the
    parent and downstream dispatchers (e.g.
    ``_dispatch_engine_trigger_partial_bracket``) compute the deterministic
    ``KIND_ENTRY`` ``client_order_id`` from this envelope; replacing it
    with a ``CancelIntent`` envelope at the cancel bar would yield a wrong
    COID. The reconcile retry loop builds its own ``CancelIntent``
    envelope on the fly for each retry."""
    broker = _MockBroker(
        raise_on_cancel=[OrderDispositionUnknownError(
            "cancel timed out", client_order_id='xchg-parent',
        )],
    )
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    engine._dispatch_cancel(intent)
    # Envelope under the parent's intent_key is STILL the EntryIntent.
    stored = engine._envelopes[intent.intent_key]
    assert isinstance(stored.intent, EntryIntent)
    assert stored.intent.intent_key == intent.intent_key


def __test_reconcile_rebuilds_cancel_envelope_when_missing__():
    """Cancel-retry rebuilds a ``CancelIntent`` envelope when only the original intent was retained.

    If the retained envelope is the original (non-cancel) intent — the
    case after restart-replay rehydrate, which repopulates the shadow map
    from leg extras but never the ``_envelopes`` map — the cancel-retry
    loop must rebuild a ``CancelIntent`` envelope on the fly rather than
    forwarding the wrong intent type to the plugin."""
    broker = _MockBroker(
        cancel_outcomes=[CancelDispositionOutcome.CANCEL_CONFIRMED],
    )
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    # Simulate post-rehydrate state: shadow map populated, but the
    # envelope slot still holds the original EntryIntent (or any non-
    # CancelIntent envelope).
    from pynecore.core.broker.sync_engine import _CancelTentativeMeta
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='rehydrated_from_replay',
    )
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)
    # The plugin saw a CancelIntent, not the EntryIntent we seeded.
    assert len(broker.cancel_with_outcome_calls) == 1
    seen = broker.cancel_with_outcome_calls[0]
    assert isinstance(seen.intent, CancelIntent)
    assert seen.intent.pine_id == intent.pine_id


def __test_reconcile_resolved_drops_child_partial_exit_slots__():
    """CANCEL_CONFIRMED retires every child partial-exit ``ExitIntent`` slot tied to the parent.

    When a parent cancel-tentative resolves as CANCEL_CONFIRMED, every
    child partial-exit ``ExitIntent`` slot tied to that parent's
    ``from_entry`` must be retired alongside the parent. Otherwise a
    later same-id entry sees the stale exit as already active and skips
    the partial-bracket dispatch, landing the position without TP/SL
    protection."""
    broker = _MockBroker(
        cancel_outcomes=[CancelDispositionOutcome.CANCEL_CONFIRMED],
    )
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    # Register a partial-exit ExitIntent with its own intent_key that
    # carries the parent's intent_key as its ``from_entry``.
    child = ExitIntent(
        pine_id='exit_tp', from_entry=intent.intent_key, symbol=SYMBOL,
        side='sell', qty=0.5, tp_price=110.0,
        is_partial_qty_bracket=True,
    )
    engine._active_intents[child.intent_key] = child
    engine._order_mapping[child.intent_key] = ['xchg-child']
    engine._envelopes[child.intent_key] = DispatchEnvelope(
        intent=child, run_tag=RUN_TAG, bar_ts_ms=BAR_TS, retry_seq=0,
    )
    from pynecore.core.broker.sync_engine import _CancelTentativeMeta
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)
    # Parent slot retired.
    assert intent.intent_key not in engine._active_intents
    # Child partial-exit slot also retired across all three maps.
    assert child.intent_key not in engine._active_intents
    assert child.intent_key not in engine._order_mapping
    assert child.intent_key not in engine._envelopes


def __test_leg_from_row_accepts_cancel_tentative_state__():
    """``_leg_from_row`` loads ``cancel_tentative`` rows so restart-replay rebuilds them.

    ``_leg_from_row`` MUST load ``cancel_tentative`` rows so that
    :meth:`SoftwarePartialBracketEngine.restart_replay` rebuilds them
    in the in-memory ledger after a process restart.

    Without this, the post-restart engine would observe the persisted
    tentative rows from
    :func:`iter_active_engine_trigger_partial_legs` but ``_leg_from_row``
    would return ``None`` (the older ``LEG_STATE_ACTIVE``-only gate
    excluded ``cancel_tentative``), so the rehydrate guard
    (``_rehydrate_cancel_tentative_from_replayed_legs``) and the
    ledger-based ``iter_cancel_tentative_parents`` would never see them
    — the ambiguous parent cancel could be reissued or adopted
    incorrectly on the next bar.
    """
    row = OrderRow(
        client_order_id='leg-coid-1',
        plugin_name='test',
        intent_key='exit_tp\x00parent',
        exchange_order_id=None,
        symbol=SYMBOL,
        side='sell',
        qty=1.0,
        filled_qty=0.0,
        state=STATE_PARTIAL_BRACKET_LEG,
        from_entry='parent',
        pine_entry_id='exit_tp',
        sl_level=None,
        tp_level=None,
        trailing_stop=False,
        trailing_distance=None,
        created_ts_ms=BAR_TS,
        updated_ts_ms=BAR_TS,
        closed_ts_ms=None,
        extras={
            EXTRAS_KEY_LEG_KIND: LEG_KIND_TP_PARTIAL,
            EXTRAS_KEY_LEG_STATE: LEG_STATE_CANCEL_TENTATIVE,
            EXTRAS_KEY_PARENT_PINE_ENTRY_ID: 'parent',
            EXTRAS_KEY_PARENT_ENTRY_DISPATCH_REF: 'parent-coid',
            EXTRAS_KEY_INTENT_PARTIAL_QTY: 1.0,
            EXTRAS_KEY_TRIGGER_OFFSET: 5.0,
            EXTRAS_KEY_CANCEL_TENTATIVE_SINCE_TS_MS: BAR_TS,
            'cancel_tentative_reason': 'broker_timeout',
        },
    )
    leg = _leg_from_row(row)
    assert leg is not None
    assert leg.leg_state == LEG_STATE_CANCEL_TENTATIVE
    assert leg.from_entry == 'parent'
    assert leg.trigger_offset == 5.0
    assert leg.extras[EXTRAS_KEY_CANCEL_TENTATIVE_SINCE_TS_MS] == BAR_TS


def __test_clear_already_filled_resolves_trigger_level_via_open_trades__():
    """ALREADY_FILLED promotes legs via ``pending_entry`` → ``armed`` so ``trigger_level`` resolves.

    ALREADY_FILLED resolution from the reconcile-retry path must
    promote tentative legs through the normal ``pending_entry`` → ``armed``
    promotion so ``trigger_level`` is resolved from ``trigger_offset``
    against the parent's fill price.

    The bug fixed here: previously
    :meth:`OrderSyncEngine._clear_intent_cancel_disposition_pending`
    restored the legs directly to ``armed`` via
    ``restore_legs_from_cancel_tentative(parent_filled=True)``. For
    pending-parent tentative legs whose trigger came from
    ``profit_ticks`` / ``loss_ticks`` / ``trail_points_ticks``,
    ``trigger_level`` was ``None`` at mark time and was never resolved
    — the leg ended up armed but inert (the WATCH tick skips
    ``trigger_level=None`` legs).
    """
    events: list[BrokerEvent] = []
    broker = _MockBroker(
        cancel_outcomes=[CancelDispositionOutcome.ALREADY_FILLED],
    )
    engine = _mk_engine(broker, events=events)
    intent = _seed_parent_intent_and_leg(engine)
    # Override the seeded leg to carry trigger_offset only — mirrors a
    # pending-parent partial bracket where the absolute level is resolved
    # from ticks at parent-fill time.
    seeded_leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    seeded_leg.trigger_level = None
    seeded_leg.trigger_offset = 5.0
    # Simulate the parent fill having been recorded by a prior event
    # (the reconcile-retry path runs after the broker confirms the
    # cancel as ALREADY_FILLED — by that point the parent fill must
    # have landed for the broker to report this outcome).
    parent_trade = Trade(
        size=1.0,  # long, +1.0 contracts
        entry_id=intent.intent_key,
        entry_bar_index=0,
        entry_time=BAR_TS,
        entry_price=100.0,  # parent fill price
        commission=0.0,
    )
    engine._position.open_trades.append(parent_trade)
    # Enter cancel-tentative.
    from pynecore.core.broker.sync_engine import _CancelTentativeMeta
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )
    assert seeded_leg.leg_state == LEG_STATE_CANCEL_TENTATIVE
    # Drive the cancel-retry loop — the mock broker returns ALREADY_FILLED.
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)
    # Leg is now armed AND its trigger_level was resolved from
    # trigger_offset against the parent's entry_price.
    # TP leg, long parent (side='sell'): trigger_level = fill + offset = 105.0.
    assert seeded_leg.leg_state == LEG_STATE_ARMED
    assert seeded_leg.trigger_level == 105.0
    # Shadow map cleared, resolved event emitted.
    assert engine._cancel_disposition_pending == {}
    resolved = [e for e in events
                if isinstance(e, PartialBracketCancelTentativeResolvedEvent)]
    assert len(resolved) == 1
    assert resolved[0].outcome is CancelDispositionOutcome.ALREADY_FILLED


@pytest.mark.parametrize(
    ("with_actuator", "leg_kind", "trigger_level"),
    [
        (False, LEG_KIND_TP_PARTIAL, 110.0),
        (False, LEG_KIND_SL_PARTIAL, 90.0),
        (True, LEG_KIND_TP_PARTIAL, 110.0),
        (True, LEG_KIND_SL_PARTIAL, 90.0),
    ],
    ids=["state-only-tp", "state-only-sl", "actuator-tp", "actuator-sl"],
)
def __test_clear_already_filled_awaits_a_confirmation_only_when_one_can_come__(
        with_actuator: bool, leg_kind: str, trigger_level: float,
):
    """The restored parent waits for a broker confirmation only when one can come.

    A confirmation needs a native fail-safe actuator AND an SL / trail leg
    seeding a worst-SL: without either no PUT is ever sent and no
    observation confirms anything, so a ``DEGRADING`` start would escalate
    to ``DEGRADED`` and block every entry on the symbol until the position
    is gone (a Bybit lane after a rotation, 2026-10-18).
    """
    broker = _MockBroker(cancel_outcomes=[CancelDispositionOutcome.ALREADY_FILLED])
    engine = _mk_engine(broker)
    if with_actuator:
        engine.set_native_bracket_dispatcher(lambda _snapshot: None)
    intent = _seed_parent_intent_and_leg(engine, with_leg=False)
    leg = _mk_leg(from_entry=intent.intent_key, leg_kind=leg_kind,
                  trigger_level=trigger_level)
    engine._partial_bracket_engine.register_leg(leg)
    engine._position.open_trades.append(Trade(
        size=1.0, entry_id=intent.intent_key, entry_bar_index=0, entry_time=BAR_TS,
        entry_price=100.0, commission=0.0,
    ))
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)
    manager = engine._native_failsafe_manager
    state = manager.get_state(leg.parent_entry_dispatch_ref)
    assert state is not None
    expects_confirmation = with_actuator and leg_kind == LEG_KIND_SL_PARTIAL
    expected = FailsafeHealth.DEGRADING if expects_confirmation else FailsafeHealth.HEALTHY
    assert state.health is expected
    if not expects_confirmation:
        engine.drive_native_failsafe(now_ms=BAR_TS + 3_600_000)
        assert state.health is FailsafeHealth.HEALTHY
        assert not manager.block_new_entry(symbol=SYMBOL, pine_id='next', bar_ts_ms=BAR_TS)


def __test_clear_already_filled_leaves_pending_when_parent_not_in_open_trades__():
    """ALREADY_FILLED keeps legs in ``pending_entry`` while the parent fill is not in open_trades.

    Reconcile-retry ALREADY_FILLED resolution must NOT leave the legs
    in armed-without-trigger_level when the parent fill event has not
    yet been routed. Instead the legs stay in ``pending_entry`` so the
    subsequent FILL event's natural
    :meth:`OrderSyncEngine._promote_pending_partial_bracket_legs` call
    can complete the promotion with the event's ``fill_price``.
    """
    broker = _MockBroker(
        cancel_outcomes=[CancelDispositionOutcome.ALREADY_FILLED],
    )
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    seeded_leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    seeded_leg.trigger_level = None
    seeded_leg.trigger_offset = 5.0
    # No parent trade in open_trades — simulates the race where the
    # broker reports ALREADY_FILLED but the FILL event has not yet been
    # processed by ``_route_event``.
    assert engine._position.open_trades == []
    from pynecore.core.broker.sync_engine import _CancelTentativeMeta
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)
    # Leg restored to pending_entry (NOT armed-with-None-level): the
    # next FILL event will promote it properly.
    assert seeded_leg.leg_state == LEG_STATE_PENDING_ENTRY
    assert seeded_leg.trigger_level is None
    # Shadow map cleared regardless.
    assert engine._cancel_disposition_pending == {}


# === Parent-level restart durability (journal rows) =====================


def __test_cancel_tentative_legless_survives_restart_from_journal__(tmp_path):
    """A leg-less parent's unresolved cancel disposition survives a restart.

    An EntryIntent WITHOUT partial-bracket legs enters cancel-tentative
    on an ambiguous cancel: the leg flip inside the mark is a no-op, so
    the durable ``dispatch_kind='cancel_tentative'`` journal row is the
    only restart-persistent trace. The row must be the atomically
    CONVERTED forced-cancel pre-park (one row, kind flipped — no
    delete+insert window, no forced-cancel residue), and a restart must
    re-arm the shadow map from it with the ORIGINAL stale-grace anchor
    so the retry loop resolves the disposition instead of the
    obligation silently vanishing.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker = _MockBroker(
            raise_on_cancel=[OrderDispositionUnknownError(
                "cancel timed out", client_order_id='xchg-parent',
            )],
        )
        engine = _mk_engine(broker, store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._dispatch_cancel(intent)
        meta = engine._cancel_disposition_pending[intent.intent_key]
        assert meta.park_coid is not None
        # Atomic ownership transfer: exactly ONE journal row for the key,
        # already 'cancel_tentative' — the speculative forced-cancel
        # pre-park was converted in place, not deleted and re-inserted.
        _, pending = ctx.replay()
        rows = [r for r in pending.values() if r.key == intent.intent_key]
        assert len(rows) == 1
        assert rows[0].dispatch_kind == 'cancel_tentative'
        assert rows[0].coid == meta.park_coid
        assert rows[0].parked_ts_ms == meta.since_ts_ms
        assert rows[0].order_ids == ['xchg-parent']
        # Cancel-tentative owns the ambiguity — no forced-cancel double-drive.
        assert engine._forced_cancel_pending == {}
        ctx.close()

        # --- Restart: no legs exist, the journal row alone re-arms. ---
        ctx2 = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker2 = _MockBroker(
            cancel_outcomes=[CancelDispositionOutcome.CANCEL_CONFIRMED],
        )
        engine2 = _mk_engine(broker2, store_ctx=ctx2)
        assert intent.intent_key in engine2._cancel_disposition_pending
        meta2 = engine2._cancel_disposition_pending[intent.intent_key]
        assert meta2.since_ts_ms == meta.since_ts_ms  # original anchor, no slip
        assert meta2.park_coid == meta.park_coid
        # Event routing re-seeded from the row's order_ids snapshot.
        assert engine2._order_mapping.get(intent.intent_key) == ['xchg-parent']
        assert engine2._forced_cancel_pending == {}  # no phantom forced cancel
        # The retry loop resolves the disposition; the confirm-cancel
        # teardown purges the journal row (record_complete by key).
        engine2._drive_cancel_tentative(now_ms=meta.since_ts_ms + 1_000)
        assert engine2._cancel_disposition_pending == {}
        assert engine2.quarantined is False
        assert len(broker2.cancel_with_outcome_calls) == 1
        _, pending2 = ctx2.replay()
        assert pending2 == {}


def _seed_parent_sell_intent(
        engine: OrderSyncEngine, *, intent_key: str = 'parent', qty: float = 5.0,
) -> EntryIntent:
    """Seed a SELL parent EntryIntent as if it had been dispatched (active slot,
    mapping, envelope). Mirrors :func:`_seed_parent_intent_and_leg` but on the
    sell side and without registering a leg — the short-gate reservation only
    depends on the parent entry."""
    intent = EntryIntent(
        pine_id=intent_key, symbol=SYMBOL, side='sell', qty=qty,
        order_type=OrderType.MARKET,
    )
    engine._active_intents[intent.intent_key] = intent
    engine._order_mapping[intent.intent_key] = ['xchg-parent']
    engine._envelopes[intent.intent_key] = DispatchEnvelope(
        intent=intent, run_tag=RUN_TAG, bar_ts_ms=BAR_TS,
    )
    engine._current_bar_ts_ms = BAR_TS
    return intent


def __test_short_gate_counts_in_session_cancel_tentative_sell__():
    """The short gate reserves an in-session cancel-tentative sell that still rests.

    F3 regression (in-session): a SOFTWARE partial-bracket parent SELL whose cancel did not
    land is moved into ``_cancel_disposition_pending`` — out of ``_active_intents`` — while
    the cancel branch deliberately KEEPS its envelope and the order rests live at the
    broker. ``_parked_working_sell_qty`` must fold the preserved-envelope working residual
    into the short-gate reservation; pre-fix the aggregation ignored
    ``_cancel_disposition_pending`` entirely, so a different sell was admitted against the
    same inventory and both could oversell.
    """
    broker = _MockBroker()  # spot default: short_selling UNSUPPORTED
    engine = _mk_engine(broker)
    intent = EntryIntent(
        pine_id='P', symbol=SYMBOL, side='sell', qty=5.0,
        order_type=OrderType.MARKET,
    )
    # The diff loop popped 'P' from _active_intents; the cancel branch marked it
    # cancel-tentative and preserved the envelope (never added to active here).
    engine._envelopes['P'] = DispatchEnvelope(
        intent=intent, run_tag=RUN_TAG, bar_ts_ms=BAR_TS,
    )
    engine._cancel_disposition_pending['P'] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='parent_cancel_did_not_land',
    )
    assert 'P' not in engine._active_intents
    # Pre-fix this returned 0.0 (only _forced_cancel_pending was scanned).
    assert engine._parked_working_sell_qty() == 5.0


def __test_short_gate_recovers_restart_stranded_cancel_tentative_sell__(tmp_path):
    """The short gate reserves a restart-stranded cancel-tentative sell from the journal.

    F3 regression (restart-stranded): a cancel-tentative parent SELL re-armed from the
    journal has NO in-memory envelope, but its resting order is still live at the broker.
    The short-gate reservation recovers the working residual from the authoritative
    ``orders`` table (side + qty + filled_qty) so a different sell cannot be admitted
    against the same inventory.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        # A real plugin persisted the parent SELL entry order row; seed it so the
        # recovery has an authoritative residual to read after the restart.
        ctx.upsert_order(
            'xchg-parent', symbol=SYMBOL, side='sell', qty=5.0,
            state='confirmed', intent_key='parent', filled_qty=0.0,
        )
        broker = _MockBroker(
            raise_on_cancel=[OrderDispositionUnknownError(
                "cancel timed out", client_order_id='xchg-parent',
            )],
        )
        engine = _mk_engine(broker, store_ctx=ctx)
        intent = _seed_parent_sell_intent(engine)
        engine._dispatch_cancel(intent)  # -> cancel-tentative + journal row
        assert intent.intent_key in engine._cancel_disposition_pending
        ctx.close()

        # Restart: the journal re-arms _cancel_disposition_pending, but the
        # in-memory envelope did not survive.
        ctx2 = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker2 = _MockBroker()
        engine2 = _mk_engine(broker2, store_ctx=ctx2)
        assert 'parent' in engine2._cancel_disposition_pending
        assert 'parent' not in engine2._envelopes
        # Pre-fix: no scan of _cancel_disposition_pending and no envelope to read
        # -> 0.0. The orders-table recovery now reads the live resting sell.
        assert engine2._parked_working_sell_qty() == 5.0


def __test_cancel_tentative_already_filled_purges_journal_row__(tmp_path):
    """ALREADY_FILLED deletes the journal row without touching the envelope.

    The ALREADY_FILLED resolution RETAINS the envelope (the parent is
    live and filled), so the wholesale ``record_complete`` purge is not
    available — the targeted ``record_unpark`` via ``meta.park_coid``
    must delete the ``cancel_tentative`` row, and a subsequent restart
    must NOT phantom-re-arm the already-resolved disposition.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker = _MockBroker(
            raise_on_cancel=[OrderDispositionUnknownError(
                "cancel timed out", client_order_id='xchg-parent',
            )],
            cancel_outcomes=[CancelDispositionOutcome.ALREADY_FILLED],
        )
        engine = _mk_engine(broker, store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._dispatch_cancel(intent)
        meta = engine._cancel_disposition_pending[intent.intent_key]
        engine._drive_cancel_tentative(now_ms=meta.since_ts_ms + 1_000)
        assert engine._cancel_disposition_pending == {}
        # Envelope retained (parent filled) — only the row was deleted.
        assert intent.intent_key in engine._envelopes
        _, pending = ctx.replay()
        assert pending == {}
        ctx.close()

        ctx2 = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        engine2 = _mk_engine(_MockBroker(), store_ctx=ctx2)
        assert engine2._cancel_disposition_pending == {}
        assert engine2._forced_cancel_pending == {}


def __test_filled_and_closed_resolves_without_restore_booking_or_halt__():
    """FILLED_AND_CLOSED resolves the tentative like a confirmed cancel.

    The order filled before the cancel and its position has closed since,
    both booked already: the resolution restores nothing (no pending or
    armed leg, no fail-safe registration), books no fill, fires no OCA
    cascade, retires the parent's and its partial exits' state, and the
    expired stale grace never halts the bot.
    """
    events: list[BrokerEvent] = []
    broker = _MockBroker(
        raise_on_cancel=[OrderDispositionUnknownError(
            "cancel timed out", client_order_id='xchg-parent',
        )],
        cancel_outcomes=[CancelDispositionOutcome.FILLED_AND_CLOSED],
    )
    engine = _mk_engine(broker, events=events, cancel_tentative_stale_grace_s=1.0)
    intent = _seed_parent_intent_and_leg(engine)
    child = ExitIntent(
        pine_id='exit_tp', from_entry=intent.intent_key, symbol=SYMBOL,
        side='sell', qty=0.5, tp_price=110.0, is_partial_qty_bracket=True,
    )
    engine._active_intents[child.intent_key] = child
    engine._order_mapping[child.intent_key] = ['xchg-child']
    cascades: list[str] = []
    engine._cascade_oca_cancel_for_key = cascades.append  # type: ignore[method-assign]
    closed_before = len(engine._position.closed_trades)
    engine._dispatch_cancel(intent)
    meta = engine._cancel_disposition_pending[intent.intent_key]
    legs = list(engine._partial_bracket_engine.iter_legs())
    assert [leg.leg_state for leg in legs] == [LEG_STATE_CANCEL_TENTATIVE]

    engine._drive_cancel_tentative(now_ms=meta.since_ts_ms + 5_000)
    engine._drive_cancel_tentative(now_ms=meta.since_ts_ms + 6_000)

    assert engine.quarantined is False
    assert len(broker.cancel_with_outcome_calls) == 1
    assert engine._cancel_disposition_pending == {}
    assert [leg.leg_state for leg in legs] == [LEG_STATE_ABORTED_PARENT_GONE]
    assert list(engine._partial_bracket_engine.iter_legs()) == []
    assert engine._native_failsafe_manager.get_state(legs[0].parent_entry_dispatch_ref) is None
    for key in (intent.intent_key, child.intent_key):
        assert key not in engine._order_mapping
        assert key not in engine._envelopes
        assert key not in engine._active_intents
    assert engine._position.open_trades == []
    assert len(engine._position.closed_trades) == closed_before
    assert cascades == []
    # A filled order gets no cancelled push to expect.
    assert 'xchg-parent' not in engine._strategy_cancel_expected_ids
    resolved = [e for e in events
                if isinstance(e, PartialBracketCancelTentativeResolvedEvent)]
    assert [(e.outcome, e.via) for e in resolved] == [
        (CancelDispositionOutcome.FILLED_AND_CLOSED, 'reconcile_retry'),
    ]
    assert not [e for e in events
                if isinstance(e, PartialBracketCancelTentativeDegradedEvent)]


@pytest.mark.parametrize('outcome,leg_state', [
    (CancelDispositionOutcome.CANCEL_CONFIRMED, LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED),
    (CancelDispositionOutcome.FILLED_AND_CLOSED, LEG_STATE_ABORTED_PARENT_GONE),
    (CancelDispositionOutcome.ALREADY_FILLED, LEG_STATE_PENDING_ENTRY),
])
def __test_a_resolution_a_leg_write_failure_ended_is_finished_with_its_verdict__(
        monkeypatch, outcome, leg_state):
    """A storage failure while a resolution writes its legs never strands the parent.

    The parent stays pending with the verdict it got, its leg as the store
    holds it, and the next cancel-retry pass finishes the same resolution
    without probing the venue again.
    """
    events: list[BrokerEvent] = []
    broker = _MockBroker(
        raise_on_cancel=[OrderDispositionUnknownError(
            "cancel timed out", client_order_id='xchg-parent',
        )],
        cancel_outcomes=[outcome],
    )
    engine = _mk_engine(broker, events=events)
    intent = _seed_parent_intent_and_leg(engine)
    engine._dispatch_cancel(intent)
    meta = engine._cancel_disposition_pending[intent.intent_key]
    (leg,) = list(engine._partial_bracket_engine.iter_legs())
    written: list[str] = []
    failures = [sqlite3.OperationalError("disk I/O error")]

    def _write(_store_ctx, *, new_leg_state, **_kwargs):
        if failures:
            raise failures.pop()
        written.append(new_leg_state)

    engine._partial_bracket_engine._store_ctx = object()  # type: ignore[assignment]
    monkeypatch.setattr(spbe_mod, 'update_engine_trigger_partial_leg_state', _write)

    with pytest.raises(sqlite3.OperationalError):
        engine._drive_cancel_tentative(now_ms=meta.since_ts_ms + 1_000)
    assert engine._cancel_disposition_pending[intent.intent_key] is meta
    assert leg.leg_state == LEG_STATE_CANCEL_TENTATIVE
    assert written == []

    engine._drive_cancel_tentative(now_ms=meta.since_ts_ms + 2_000)
    assert len(broker.cancel_with_outcome_calls) == 1
    assert engine._cancel_disposition_pending == {}
    assert written == [leg_state]
    assert leg.leg_state == leg_state
    assert (intent.intent_key in engine._envelopes) is (
        outcome is CancelDispositionOutcome.ALREADY_FILLED)
    resolved = [e for e in events
                if isinstance(e, PartialBracketCancelTentativeResolvedEvent)]
    assert [e.outcome for e in resolved] == [outcome]


def __test_filled_and_closed_after_a_restart_is_not_re_armed__(tmp_path):
    """A restart resolving FILLED_AND_CLOSED retires the durable row for good.

    The cancel was left unsettled by the earlier process, which also booked
    the order's fill and its close. The restarted run probes once with the
    stale grace long expired, resolves without a halt and drops the
    ``cancel_tentative`` row, so a further restart re-arms nothing and
    probes nothing.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker = _MockBroker(
            raise_on_cancel=[OrderDispositionUnknownError(
                "cancel timed out", client_order_id='xchg-parent',
            )],
        )
        engine = _mk_engine(broker, store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._dispatch_cancel(intent)
        meta = engine._cancel_disposition_pending[intent.intent_key]
        ctx.close()

        ctx2 = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker2 = _MockBroker(
            cancel_outcomes=[CancelDispositionOutcome.FILLED_AND_CLOSED],
        )
        engine2 = _mk_engine(broker2, store_ctx=ctx2, cancel_tentative_stale_grace_s=1.0)
        assert intent.intent_key in engine2._cancel_disposition_pending
        engine2._drive_cancel_tentative(now_ms=meta.since_ts_ms + 1_200_000)
        engine2._drive_cancel_tentative(now_ms=meta.since_ts_ms + 1_201_000)
        assert engine2.quarantined is False
        assert engine2._cancel_disposition_pending == {}
        assert intent.intent_key not in engine2._order_mapping
        assert intent.intent_key not in engine2._envelopes
        assert len(broker2.cancel_with_outcome_calls) == 1
        _, pending2 = ctx2.replay()
        assert pending2 == {}
        ctx2.close()

        ctx3 = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker3 = _MockBroker()
        engine3 = _mk_engine(broker3, store_ctx=ctx3, cancel_tentative_stale_grace_s=1.0)
        assert engine3._cancel_disposition_pending == {}
        assert engine3._forced_cancel_pending == {}
        assert intent.intent_key not in engine3._order_mapping
        engine3._drive_cancel_tentative(now_ms=meta.since_ts_ms + 1_300_000)
        assert broker3.cancel_with_outcome_calls == []
        assert engine3.quarantined is False


def __test_cancel_tentative_stale_grace_degrades_again_after_restart__(tmp_path):
    """Stale-grace expiry keeps the journal row: a restart probes, then degrades again.

    Expiry degrades the entry (new entries blocked) and deliberately KEEPS
    the ``cancel_tentative`` row. A restart re-arms the entry with the
    original (already expired) anchor; the retry loop must then probe
    the venue at least once IN THE NEW SESSION before it may degrade again —
    a definite outcome resolves the entry, only a persistent ``UNKNOWN``
    degrades it again. Deleting the row would let a leg-less parent's
    unresolved disposition silently vanish across the restart instead.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker = _MockBroker(
            raise_on_cancel=[OrderDispositionUnknownError(
                "cancel timed out", client_order_id='xchg-parent',
            )],
        )
        engine = _mk_engine(
            broker, store_ctx=ctx, cancel_tentative_stale_grace_s=1.0,
        )
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._dispatch_cancel(intent)
        meta = engine._cancel_disposition_pending[intent.intent_key]
        # First drive past the grace: probes once (UNKNOWN), not degraded yet.
        engine._drive_cancel_tentative(now_ms=meta.since_ts_ms + 5_000)
        assert engine.quarantined is False
        assert len(broker.cancel_with_outcome_calls) == 1
        # Second drive: retry already ran, grace still expired — degraded.
        engine._drive_cancel_tentative(now_ms=meta.since_ts_ms + 6_000)
        assert _degraded(engine, intent.intent_key)
        # The obligation must not vanish across a restart: row kept.
        _, pending = ctx.replay()
        kinds = [r.dispatch_kind for r in pending.values()]
        assert kinds == ['cancel_tentative']
        ctx.close()

        ctx2 = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker2 = _MockBroker()
        engine2 = _mk_engine(
            broker2, store_ctx=ctx2, cancel_tentative_stale_grace_s=1.0,
        )
        assert intent.intent_key in engine2._cancel_disposition_pending
        # Fresh session: the expired anchor alone must NOT degrade — the
        # venue is probed once first (persistent UNKNOWN here).
        engine2._drive_cancel_tentative(now_ms=meta.since_ts_ms + 10_000)
        assert engine2.quarantined is False
        assert len(broker2.cancel_with_outcome_calls) == 1
        engine2._drive_cancel_tentative(now_ms=meta.since_ts_ms + 11_000)
        assert _degraded(engine2, intent.intent_key)


def __test_stale_anchor_restart_probes_before_degrading__(tmp_path):
    """Restart with a long-expired anchor resolves via the venue, no entry block.

    Regression for the bybit-spot cycle 18-66 restart churn (measured
    2026-08-22): a rotation shutdown stranded a cancel-tentative parent,
    and every restarted run re-armed the entry with the original anchor,
    saw the 10s grace long expired with ``retry_count == 0`` and promoted
    straight to the degraded state — no venue probe ever ran, so the loop
    could never terminate even though ``execute_cancel_with_outcome``
    resolves the disposition authoritatively on the first attempt.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker = _MockBroker(
            raise_on_cancel=[OrderDispositionUnknownError(
                "cancel timed out", client_order_id='xchg-parent',
            )],
        )
        engine = _mk_engine(broker, store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)
        engine._dispatch_cancel(intent)
        meta = engine._cancel_disposition_pending[intent.intent_key]
        ctx.close()

        # Restart 20 minutes later — far beyond the 10s stale grace.
        ctx2 = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker2 = _MockBroker(
            cancel_outcomes=[CancelDispositionOutcome.CANCEL_CONFIRMED],
        )
        engine2 = _mk_engine(broker2, store_ctx=ctx2)
        assert intent.intent_key in engine2._cancel_disposition_pending
        engine2._drive_cancel_tentative(now_ms=meta.since_ts_ms + 1_200_000)
        assert engine2.quarantined is False
        assert engine2._cancel_disposition_pending == {}
        assert len(broker2.cancel_with_outcome_calls) == 1
        # The resolved obligation purged its journal row.
        _, pending2 = ctx2.replay()
        assert pending2 == {}


# === Pre-park crash-window durability (cancel_probe rows) ================


def __test_cancel_probe_crash_window_rehydrates_via_outcome_not_bool_retry__(
        tmp_path,
):
    """A crash before a cancel disposition lands rehydrates through the outcome machine.

    The pre-park of a SOFTWARE partial-bracket parent-entry cancel writes a
    ``dispatch_kind='cancel_probe'`` row BEFORE the broker round-trip. If the
    process dies before the disposition lands (here: the cancel times out,
    then the mark that would convert the row crashes), the ``cancel_probe``
    row is the only durable trace. A restart MUST re-arm it through the
    cancel-tentative machine (``execute_cancel_with_outcome``, which tells an
    ALREADY_FILLED parent from a confirmed cancel), NOT the bool-only
    ``_retry_forced_cancels`` — the latter reads the benign no-op ``True`` of
    a parent that filled during the window as a confirmed cancel and retires
    the live position's partial protection. Driving ALREADY_FILLED after the
    restart must RESTORE the protection (envelope kept), not retire it.
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker = _MockBroker(
            raise_on_cancel=[OrderDispositionUnknownError(
                "cancel timed out", client_order_id='xchg-parent',
            )],
        )
        engine = _mk_engine(broker, store_ctx=ctx)
        intent = _seed_parent_intent_and_leg(engine, with_leg=False)

        # Crash the mark that would convert the pre-park to cancel_tentative,
        # simulating a process death inside the disposition-unknown window.
        def _crash_mark(*_args, **_kwargs):
            raise RuntimeError("simulated crash before cancel-tentative mark")
        engine._mark_intent_cancel_disposition_pending = (  # type: ignore[method-assign]
            _crash_mark
        )
        with pytest.raises(RuntimeError, match="simulated crash"):
            engine._dispatch_cancel(intent)

        # The stranded durable trace is a single ``cancel_probe`` row (the
        # speculative pre-park) — NOT a resolved cancel_tentative, NOT a
        # forced_cancel.
        _, pending = ctx.replay()
        rows = [r for r in pending.values() if r.key == intent.intent_key]
        assert len(rows) == 1
        assert rows[0].dispatch_kind == 'cancel_probe'
        assert rows[0].parked_ts_ms > 0
        assert rows[0].order_ids == ['xchg-parent']
        ctx.close()

        # --- Restart: the probe row re-arms the OUTCOME-based machine. ---
        ctx2 = store.open_run(
            _run_identity(), script_source="src", script_path="t027.py",
        )
        broker2 = _MockBroker(
            cancel_outcomes=[CancelDispositionOutcome.ALREADY_FILLED],
        )
        engine2 = _mk_engine(broker2, store_ctx=ctx2)
        # Rehydrated into cancel-tentative, NOT the bool-only forced-cancel
        # retry that cannot tell ALREADY_FILLED from a confirmed cancel.
        assert intent.intent_key in engine2._cancel_disposition_pending
        assert engine2._forced_cancel_pending == {}
        meta2 = engine2._cancel_disposition_pending[intent.intent_key]
        assert meta2.since_ts_ms == rows[0].parked_ts_ms  # original probe anchor
        assert meta2.park_coid == rows[0].coid
        # Event routing re-seeded from the row's order_ids snapshot.
        assert engine2._order_mapping.get(intent.intent_key) == ['xchg-parent']

        # Drive the retry: the broker reports the parent filled during the
        # window. Resolution went through the OUTCOME path
        # (``execute_cancel_with_outcome``), NOT the bool-only strict retry
        # (``execute_cancel``) that would have retired the protection on a
        # benign no-op ``True``.
        engine2._drive_cancel_tentative(now_ms=meta2.since_ts_ms + 1_000)
        assert len(broker2.cancel_with_outcome_calls) == 1
        assert broker2.cancel_calls == []  # never took the bool-only retry
        assert engine2._cancel_disposition_pending == {}
        assert engine2.quarantined is False
        # Row purged by the ALREADY_FILLED targeted record_unpark.
        _, pending2 = ctx2.replay()
        assert pending2 == {}


def __test_cancel_probe_rehydrate_flips_pending_entry_legs__():
    """The leg-side rehydrate flips a re-armed parent's still-pending legs.

    A ``cancel_probe`` row re-arms the shadow map from the journal in
    ``__init__`` — before ``restart_replay`` loads the leg ledger — and its
    legs were never flipped to ``cancel_tentative`` (the mark never ran). The
    leg-side rehydrate must flip any ``pending_entry`` leg under a re-armed
    parent so a later CANCEL_CONFIRMED resolution
    (:meth:`SoftwarePartialBracketEngine.confirm_cancel_tentative`, which acts
    only on cancel_tentative legs) does not orphan it. The anchor comes from
    the shadow map, keeping the persisted stale-grace deadline in one epoch.
    """
    broker = _MockBroker()
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine, with_leg=True)
    # Emulate the __init__ absorption of a cancel_probe row: the shadow map
    # is re-armed, but the leg is still pending_entry (the mark never flipped
    # it, and this parent was NOT re-armed from a cancel_tentative leg row).
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS,
        reason='rehydrated_from_probe',
    )
    legs = list(engine._partial_bracket_engine.iter_legs())
    assert len(legs) == 1
    assert legs[0].leg_state == LEG_STATE_PENDING_ENTRY  # precondition

    engine._rehydrate_cancel_tentative_from_replayed_legs()

    legs = list(engine._partial_bracket_engine.iter_legs())
    assert legs[0].leg_state == LEG_STATE_CANCEL_TENTATIVE
    assert legs[0].extras.get(EXTRAS_KEY_CANCEL_TENTATIVE_SINCE_TS_MS) == BAR_TS


def __test_dispatch_cancel_false_on_software_parent_enters_cancel_tentative__():
    """A ``False`` cancel on a SOFTWARE parent resolves via the OUTCOME machine.

    ``execute_cancel`` returning ``False`` (its "cancel did not land, still
    pending" signal) for a SOFTWARE partial-bracket parent entry must route the
    key into the OUTCOME-based cancel-tentative machine — NOT the bool-only
    forced-cancel retry. A ``False`` proves the parent live only at THIS
    instant; a resting parent can fill before a later retry, whose bool-only
    ``execute_cancel`` cannot distinguish a confirmed cancel from the benign
    no-op ``True`` a filled parent returns. Routing to cancel-tentative lets a
    subsequent ``execute_cancel_with_outcome`` see ALREADY_FILLED and RESTORE
    the live position's partial protection instead of retiring it.
    """
    broker = _MockBroker(cancel_returns=[False])
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine, with_leg=True)

    engine._dispatch_cancel(intent)

    # Cancel-tentative owns the ambiguity; the bool-only forced retry does NOT.
    assert intent.intent_key in engine._cancel_disposition_pending
    assert intent.intent_key not in engine._forced_cancel_pending
    # The PENDING_ENTRY leg was flipped to CANCEL_TENTATIVE and the parent's
    # mapping / envelope are retained for the outcome-based retry loop.
    legs = list(engine._partial_bracket_engine.iter_legs())
    assert len(legs) == 1
    assert legs[0].leg_state == LEG_STATE_CANCEL_TENTATIVE
    assert engine._order_mapping.get(intent.intent_key) == ['xchg-parent']
    assert engine._envelopes.get(intent.intent_key) is not None

    # The parent then fills: the OUTCOME-based retry sees ALREADY_FILLED and
    # RESTORES the partial protection (leg preserved as PENDING_ENTRY, re-armed
    # with the fill price by ``on_parent_entry_filled``). The pre-fix bool-only
    # path would instead have ABORTED the leg on a benign no-op ``True``,
    # stripping the now-live position's protection.
    broker.cancel_outcomes = [CancelDispositionOutcome.ALREADY_FILLED]
    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)

    assert len(broker.cancel_with_outcome_calls) == 1  # outcome-driven, not bool
    assert intent.intent_key not in engine._cancel_disposition_pending
    assert engine.quarantined is False
    legs = list(engine._partial_bracket_engine.iter_legs())
    assert len(legs) == 1
    # Preserved, NOT ``aborted_parent_never_arrived`` — the protection survives.
    assert legs[0].leg_state == LEG_STATE_PENDING_ENTRY


@pytest.mark.parametrize('order', ['cancel_first', 'fill_first'])
def __test_a_cancelled_partly_executed_tentative_parent_keeps_its_legs__(order):
    """The cancel of a partly executed tentative parent keeps the legs for what filled.

    The venue cancels the unfilled remainder of an order that executed 0.4:
    whichever of the cancellation and the execution it delivers first, the
    partial-bracket leg ends armed against the booked 0.4, never as
    ``parent_never_arrived``.
    """
    broker = _MockBroker()
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    # The leg was dispatched against the live parent envelope.
    leg.parent_entry_dispatch_ref = sorted(engine._parent_dispatch_refs('parent'))[0]
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )
    cancelled = _ct_order_event('cancelled', filled_qty=0.4, fill_qty=None)
    fill = _ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1')
    sequence = [cancelled, fill] if order == 'cancel_first' else [fill, cancelled]

    for event in sequence:
        engine._route_event(event)

    assert engine._cancel_disposition_pending == {}
    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED
    assert engine._partial_bracket_engine.get_leg(leg.key) is leg
    assert intent.intent_key not in engine._order_mapping
    assert intent.intent_key in engine._envelopes
    assert engine.quarantined is False


def __test_a_retried_partly_executed_cancel_resolution_drops_the_dead_mapping__():
    """A storage failure midway through the partial-cancel resolution keeps its whole verdict.

    The cancellation of a partly executed tentative parent resolves as filled
    and drops the dead remainder's mapping. A leg write failing midway leaves
    the verdict for the cancel-retry pass, which finishes it: the mapping is
    gone (the cancelled order is never adopted as a working one), the
    envelope stays, and the execution arriving afterwards arms the leg.
    """
    import sqlite3
    broker = _MockBroker()
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    leg = next(iter(engine._partial_bracket_engine.iter_legs()))
    leg.parent_entry_dispatch_ref = sorted(engine._parent_dispatch_refs('parent'))[0]
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )
    partial_engine = engine._partial_bracket_engine
    real_restore = partial_engine.restore_legs_from_cancel_tentative
    failed: list[str] = []

    def restore_once(*args, **kwargs):
        if not failed:
            failed.append(args[0])
            raise sqlite3.OperationalError("disk I/O error")
        return real_restore(*args, **kwargs)

    partial_engine.restore_legs_from_cancel_tentative = restore_once  # type: ignore[method-assign]
    with pytest.raises(sqlite3.OperationalError):
        engine._route_event(_ct_order_event('cancelled', filled_qty=0.4, fill_qty=None))
    assert failed == [intent.intent_key]
    assert intent.intent_key in engine._cancel_disposition_pending

    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)

    assert engine._cancel_disposition_pending == {}
    assert intent.intent_key not in engine._order_mapping
    assert intent.intent_key in engine._envelopes
    assert broker.cancel_with_outcome_calls == []
    engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-1'))
    assert engine._position.size == pytest.approx(0.4)
    assert leg.leg_state == LEG_STATE_ARMED
    assert engine.quarantined is False


def __test_a_retried_partial_fill_resolution_still_cancels_the_remainder__():
    """The residual cancel of a partial-fill resolution survives a storage failure midway.

    A ``partial`` event of a tentative parent resolves it as filled and ends
    with the one-shot cancel of the unfilled remainder still working at the
    venue. When a leg write fails midway, the cancel-retry pass finishes the
    resolution from the saved verdict and sends that cancel, once.
    """
    import sqlite3
    broker = _MockBroker()
    engine = _mk_engine(broker)
    intent = _seed_parent_intent_and_leg(engine)
    engine._cancel_disposition_pending[intent.intent_key] = _CancelTentativeMeta(
        since_ts_ms=BAR_TS, reason='broker_timeout',
    )
    engine._partial_bracket_engine.mark_legs_cancel_tentative(
        intent.intent_key, reason='broker_timeout', now_ms=BAR_TS,
    )
    partial_engine = engine._partial_bracket_engine
    real_restore = partial_engine.restore_legs_from_cancel_tentative
    failed: list[str] = []

    def restore_once(*args, **kwargs):
        if not failed:
            failed.append(args[0])
            raise sqlite3.OperationalError("disk I/O error")
        return real_restore(*args, **kwargs)

    partial_engine.restore_legs_from_cancel_tentative = restore_once  # type: ignore[method-assign]
    with pytest.raises(sqlite3.OperationalError):
        engine._route_event(_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4,
                                            fill_id='x-1'))
    assert broker.cancel_calls == []

    engine._drive_cancel_tentative(now_ms=BAR_TS + 1_000)

    assert engine._cancel_disposition_pending == {}
    assert len(broker.cancel_calls) == 1
    assert broker.cancel_with_outcome_calls == []
    engine._drive_cancel_tentative(now_ms=BAR_TS + 2_000)
    assert len(broker.cancel_calls) == 1
