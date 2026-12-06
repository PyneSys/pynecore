"""
The fill-evidence hold matrix

Every state of the fill-evidence hold crossed with what arrives next, what
the strategy does on the next sync, the partial-bracket mode, whether the
arrival is still queued when the diff runs, and a crash point.
"""
import contextlib
import dataclasses
import heapq
import itertools
import sqlite3
import time
from dataclasses import dataclass

import pytest

from pynecore.core.broker.models import (
    CANCEL_REASON_VENUE_POSITION_CLEARED,
    CapabilityLevel,
    CloseIntent,
    DispatchEnvelope,
    EntryIntent,
    ExchangeCapabilities,
    ExchangeOrder,
    ExchangePosition,
    ExitIntent,
    OrderExecution,
    OrderStatus,
    OrderType,
    QuarantineKind,
)
from pynecore.core.broker.intent_builder import build_intents
from pynecore.core.broker.software_partial_bracket_engine import PartialBracketLeg
from pynecore.core.broker.storage import (
    ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND,
    ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND,
    BrokerStore,
    EnvelopeRecord,
)
from pynecore.core.broker.store_helpers import (
    EXTRAS_KEY_INTENT_PARTIAL_QTY,
    EXTRAS_KEY_LEG_KIND,
    EXTRAS_KEY_LEG_STATE,
    EXTRAS_KEY_PARENT_ENTRY_DISPATCH_REF,
    EXTRAS_KEY_PARENT_PINE_ENTRY_ID,
    EXTRAS_KEY_TRIGGER_LEVEL,
    LEG_KIND_TP_PARTIAL,
    LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED,
    LEG_STATE_ARMED,
    LEG_STATE_PENDING_ENTRY,
    STATE_PARTIAL_BRACKET_LEG,
)
from pynecore.core.broker.sync_engine import (
    _VENUE_RECOVERY_CAP_S,
    OrderSyncEngine,
    _CancelTentativeMeta,
)

from .._cancel_tentative_harness import (
    BAR_TS,
    _ct_order_event,
    _ct_unknown_execution,
    _hold_positive_terminal,
    _matrix_sibling_event,
    _MATRIX_SIBLING_ORDER,
    _mk_engine,
    _MockBroker,
    _recover,
    _run_identity,
    RUN_TAG,
    _seed_parent_intent_and_leg,
    SYMBOL,
)


# === The fill-evidence hold matrix =====================================
#
# Every state of the hold (:class:`~pynecore.core.broker.sync_engine._FillEvidenceHold`)
# crossed with what arrives next, what the strategy does on the next sync,
# the partial-bracket mode, whether the arrival is still queued when the diff
# runs, and a crash (a storage error in the routing, one restart, two).

_MATRIX_EXECUTED = 0.4
_MATRIX_STATES = ('held', 'tentative', 'restarted', 'received', 'parked', 'awaiting',
                  'awaiting_sibling', 'reported_sibling', 'rising_sibling', 'terminal',
                  'terminal_sibling', 'tentative_cancelled', 'tentative_rejected')


_MATRIX_SIBLING_BOOKED = 0.5
#: What the sibling's own terminal event reports executed in the
#: ``reported_sibling`` state, none of it booked yet: its fill arrives last.
_MATRIX_SIBLING_REPORTED = 0.2
#: In the ``rising_sibling`` state the sibling's report is a lower bound: its
#: first 0.2 slice shows this much executed, and a 0.1 slice follows a sync later.
_MATRIX_SIBLING_RISEN = 0.3
_MATRIX_AWAITING_STATES = ('received', 'parked', 'awaiting', 'awaiting_sibling',
                           'reported_sibling', 'rising_sibling')
#: States entered by a terminal event reporting the execution ahead of its
#: fills, with no hold before it: of the active entry, or of a cancel-tentative
#: parent (its venue ``cancelled`` / ``rejected``).
_MATRIX_UNHELD_STATES = ('terminal', 'terminal_sibling', 'tentative_cancelled',
                         'tentative_rejected')
_MATRIX_ARRIVALS = ('slice', 'cum_slice', 'cum_rise', 'terminal_rise', 'queued_rise',
                    'queued_cum', 'queued_cum_bound', 'stale_restart', 'fill', 'zero', 'positive', 'unknown', 'duplicate',
                    'nothing')
#: A restart of the bot inside an arrival's sequence, before what was received
#: is drained.
_MATRIX_RESTART = 'restart'
#: ``reverse``: a market stop-and-reverse under another id (a 1.0 sell) next to
#: the kept entry; ``close_all``: a ``strategy.close_all`` sized from the book.
#: Both act on the venue (:class:`_MatrixVenueBroker`).
_MATRIX_ACTIONS = ('keep', 'remove', 'qty', 'price', 'readd', 'close', 'oca_cancel',
                   'oca_reduce', 'close_sweep', 'reverse', 'close_all')
#: The actions that write to the matrix venue, and what each sibling state's
#: sibling order executed there (the fills its arrivals deliver).
_MATRIX_VENUE_ACTIONS = ('reverse', 'close_all')
_MATRIX_SIBLING_VENUE = {'reported_sibling': _MATRIX_SIBLING_REPORTED,
                         'rising_sibling': _MATRIX_SIBLING_RISEN}
_MATRIX_MODES = ('software', 'native')
_MATRIX_TIMINGS = ('drained', 'queued')
#: ``torn``: the process dies right after the first store write of the
#: routing that enters the state (an unheld state) or of the arrival's sync
#: (a held one) landed, and the bot restarts.
_MATRIX_CRASHES = ('none', 'storage_error', 'restart', 'restart2', 'resume', 'torn')


class _ProcessDeath(BaseException):
    """The process died: nothing after it runs or reaches the store."""


def _matrix_truths(state: str, arrival: str) -> tuple[float, ...]:
    """The executed quantities of the held order the case is consistent with."""
    if state in _MATRIX_AWAITING_STATES + _MATRIX_UNHELD_STATES:
        return () if arrival == 'zero' else (_MATRIX_EXECUTED,)
    if arrival == 'zero':
        return (0.0,)
    if arrival in ('slice', 'cum_slice', 'cum_rise', 'terminal_rise', 'queued_rise',
                   'queued_cum', 'queued_cum_bound', 'stale_restart', 'fill', 'positive'):
        return (_MATRIX_EXECUTED,)
    return (0.0, _MATRIX_EXECUTED)


def _matrix_combinations() -> list[tuple]:
    """Every consistent ``(state, arrival, action, mode, timing, crash, truth)`` case."""
    combinations = []
    for state, arrival, action, mode, timing, crash in itertools.product(
            _MATRIX_STATES, _MATRIX_ARRIVALS, _MATRIX_ACTIONS, _MATRIX_MODES,
            _MATRIX_TIMINGS, _MATRIX_CRASHES):
        if state.startswith('tentative') and mode != 'software':
            # Only a SOFTWARE entry's cancel becomes a cancel-tentative probe.
            continue
        for truth in _matrix_truths(state, arrival):
            combinations.append((state, arrival, action, mode, timing, crash, truth))
    return combinations


def _matrix_pairwise_slice(combinations: list[tuple]) -> set[tuple]:
    """A deterministic subset in which every value pair of any two dimensions occurs.

    Greedy set cover: the next case taken is the one covering the most value
    pairs no case taken before covers, ties broken by generation order. The
    gains only shrink, so a heap of stale gains re-scores just the popped
    case (lazy greedy). The slice exercises every state against every
    arrival, action, mode, timing, crash and truth at a small fraction of
    the full product.
    """
    case_pairs = [frozenset((i, case[i], j, case[j])
                            for i, j in itertools.combinations(range(len(case)), 2))
                  for case in combinations]
    uncovered = set().union(*case_pairs)
    heap = [(-len(pairs), index) for index, pairs in enumerate(case_pairs)]
    heapq.heapify(heap)
    taken: set[tuple] = set()
    while uncovered:
        _, index = heapq.heappop(heap)
        gain = len(case_pairs[index] & uncovered)
        if gain == 0:
            continue
        if heap and (-gain, index) > heap[0]:
            heapq.heappush(heap, (-gain, index))
            continue
        uncovered -= case_pairs[index]
        taken.add(combinations[index])
    return taken


def _matrix_cases() -> list:
    """The matrix cases; all but the pairwise slice carry the ``exhaustive`` marker.

    The default run (``-m "not live and not exhaustive"``) takes the slice
    only. ``-m exhaustive`` runs the rest; see "Exhaustive tests" in
    ``docs/development/testing-system.md`` for when the full product is due.
    """
    combinations = _matrix_combinations()
    default_slice = _matrix_pairwise_slice(combinations)
    cases = []
    for case in combinations:
        state, arrival, action, mode, timing, crash, truth = case
        cases.append(pytest.param(
            *case,
            id=f"{state}-{arrival}-{action}-{mode}-{timing}-{crash}-x{truth}",
            marks=() if case in default_slice else pytest.mark.exhaustive))
    return cases


@dataclass
class _MatrixVenueBroker(_MockBroker):
    """The matrix venue of the ``reverse`` and ``close_all`` actions.

    It holds the position the venue executed (:attr:`_MatrixRun.venue`, which
    survives the bot's restarts), closes reduce-only, never past flat, and
    reports each close and entry it executes as a fill on the engine's event
    queue. It closes a ``held_execution_close`` by its venue quantity.
    """
    run: '_MatrixRun | None' = None
    supports_held_execution_close: bool = True

    def _write(self, kind: str, envelope: DispatchEnvelope, executed: float):
        from pynecore.core.broker.models import ExchangeOrder, LegType, OrderEvent
        run = self.run
        assert run is not None and run.engine is not None
        intent = envelope.intent
        run.venue_writes += 1
        order_id = f"xchg-v{run.venue_writes}"
        order = ExchangeOrder(
            id=order_id, symbol=SYMBOL, side=intent.side, order_type=OrderType.MARKET,
            qty=intent.qty, filled_qty=0.0, remaining_qty=intent.qty, price=None,
            stop_price=None, average_fill_price=None, status=OrderStatus.OPEN,
            timestamp=BAR_TS / 1000.0, fee=0.0, fee_currency='USDT')
        if executed > 0.0:
            filled = dataclasses.replace(
                order, filled_qty=executed, remaining_qty=0.0, average_fill_price=100.0,
                status=OrderStatus.FILLED)
            run.engine.on_order_event(OrderEvent(
                order=filled, event_type='filled', fill_price=100.0, fill_qty=executed,
                timestamp=BAR_TS / 1000.0, pine_id=intent.pine_id,
                from_entry=intent.pine_id if kind == 'close' else None,
                leg_type=LegType.CLOSE if kind == 'close' else LegType.ENTRY,
                fill_id=f"v-{run.venue_writes}", journal_fill_qty=executed))
        return order

    async def get_position(self, symbol: str) -> ExchangePosition | None:
        run = self.run
        assert run is not None
        if abs(run.venue) <= 1e-12:
            return None
        return ExchangePosition(
            symbol=SYMBOL, side='long' if run.venue > 0.0 else 'short', size=abs(run.venue),
            entry_price=100.0, unrealized_pnl=0.0, liquidation_price=None, leverage=1.0,
            margin_mode='cross')

    async def execute_entry(self, envelope: DispatchEnvelope):
        run = self.run
        assert run is not None
        run.on_venue_write('entry', envelope.intent)
        intent = envelope.intent
        run.venue = round(run.venue + (intent.qty if intent.side == 'buy' else -intent.qty), 12)
        return [self._write('entry', envelope, intent.qty)]

    async def execute_close(self, envelope: DispatchEnvelope):
        run = self.run
        assert run is not None
        run.on_venue_write('close', envelope.intent)
        intent = envelope.intent
        closes_long = intent.side == 'sell'
        held = run.venue if closes_long else -run.venue
        executed = round(min(intent.qty, max(held, 0.0)), 12)
        run.venue = round(run.venue - executed if closes_long else run.venue + executed, 12)
        return self._write('close', envelope, executed)


class _MatrixRun:
    """One generated case: the engines it runs and what they did on the entry's key."""

    def __init__(self, store, mode: str, action: str):
        self.store = store
        self.mode = mode
        self.action = action
        self.ctx = None
        self.engine: OrderSyncEngine | None = None
        self.broker: _MockBroker | None = None
        self.history: list = []
        self.fills: dict[str, float] = {}
        self.violations: list[str] = []
        self.writes: list[tuple[str, object]] = []
        self.leg: PartialBracketLeg | None = None
        self.intent: EntryIntent | None = None
        self.consumed_here = False
        self.restarts = 0
        self.seeded = 0.0
        self.swept_resolved = False
        #: The most executed the venue reported of the order on any event.
        self.reported = 0.0
        #: Whether the entry maps a sibling order.
        self.sibling = False
        #: What the book held of the sibling when it was mapped.
        self.sibling_seeded = 0.0
        #: The sibling's fills delivered, by fill id.
        self.sibling_fills: dict[str, float] = {}
        #: The most executed the venue reported of the sibling on any event.
        self.sibling_reported = 0.0
        #: Whether the sibling's first slice shows more executed than its
        #: terminal event reported (:data:`_MATRIX_SIBLING_RISEN`).
        self.sibling_rises = False
        #: The venue position of the venue actions (:class:`_MatrixVenueBroker`),
        #: and how many writes it took.
        self.venue = 0.0
        self.venue_writes = 0
        #: Whether a venue action went out while the book held less of the held
        #: order than it executed with no hold standing: a slice the venue had
        #: not announced (the evidence settles the hold on what it shows).
        self.sized_short = False

    # --- engines

    def _broker(self) -> _MockBroker:
        broker = (_MatrixVenueBroker(run=self) if self.action in _MATRIX_VENUE_ACTIONS
                  else _MockBroker())
        broker.capabilities = ExchangeCapabilities(
            partial_qty_bracket_exit=(CapabilityLevel.SOFTWARE if self.mode == 'software'
                                      else CapabilityLevel.NATIVE),
            short_selling=CapabilityLevel.NATIVE)
        return broker

    def on_venue_write(self, kind: str, intent) -> None:
        """Judge a write of a venue action against the hold, when it reaches the venue."""
        engine = self.engine
        assert engine is not None
        holds = engine._unresolved_execution_holds()
        expired = any(hold.expired for hold in holds.values())
        held_close = getattr(intent, 'synthetic_kind', None) == 'held_execution_close'
        if kind == 'entry' and intent.pine_id == 'short' and engine.quarantined:
            self.violations.append(f"the reversal's new side opened under the quarantine: {intent}")
        if not holds and engine._position.fill_cursor(['xchg-parent']) < self.truth - 1e-9:
            self.sized_short = True
        if held_close and not expired:
            self.violations.append(f"a venue close over a hold that did not expire: {intent}")
        elif holds and not held_close and not expired:
            self.violations.append(
                f"{kind} sized from the book while the execution is unresolved: {intent}")

    def start(self) -> None:
        self.ctx = self.store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        self.broker = self._broker()
        self.engine = _mk_engine(self.broker, store_ctx=self.ctx)
        oca = None
        if self.action == 'oca_cancel':
            oca = 'cancel'
        elif self.action == 'oca_reduce':
            oca = 'reduce'
        intent = _seed_parent_intent_and_leg(self.engine, with_leg=self.mode == 'software')
        if oca is not None:
            intent = dataclasses.replace(intent, oca_name='grp', oca_type=oca)
            self.engine._active_intents[intent.intent_key] = intent
            self.engine._envelopes[intent.intent_key] = dataclasses.replace(
                self.engine._envelopes[intent.intent_key], intent=intent)
        self.intent = intent
        if self.mode == 'software':
            self.leg = next(iter(self.engine._partial_bracket_engine.iter_legs()))
            self.leg.parent_entry_dispatch_ref = self.engine._resolve_parent_opening_ref('parent')
            # The entry's pending partial-bracket leg, as the journal persisted it.
            self.ctx.upsert_order(
                'leg-1', symbol=SYMBOL, side='sell', qty=1.0, filled_qty=0.0,
                state=STATE_PARTIAL_BRACKET_LEG, intent_key='exit_tp\x00parent',
                from_entry='parent', pine_entry_id='exit_tp',
                extras={
                    EXTRAS_KEY_LEG_KIND: LEG_KIND_TP_PARTIAL,
                    EXTRAS_KEY_LEG_STATE: LEG_STATE_PENDING_ENTRY,
                    EXTRAS_KEY_PARENT_PINE_ENTRY_ID: 'parent',
                    EXTRAS_KEY_PARENT_ENTRY_DISPATCH_REF: self.leg.parent_entry_dispatch_ref,
                    EXTRAS_KEY_INTENT_PARTIAL_QTY: 1.0,
                    EXTRAS_KEY_TRIGGER_LEVEL: self.leg.trigger_level,
                },
            )
            # The script's strategy.exit bracket of the entry.
            self.engine._seed_partial_bracket_exit_from_legs('exit_tp\x00parent', [self.leg])
        self._probe()

    def restart(self) -> None:
        assert self.ctx is not None and self.engine is not None
        # The journal's envelope anchor of the entry (its dispatch row).
        envelope = self.engine._envelopes.get('parent')
        anchor = (EnvelopeRecord(key='parent', bar_ts_ms=envelope.bar_ts_ms,
                                 retry_seq=envelope.retry_seq, run_tag=RUN_TAG)
                  if envelope is not None
                  else self.engine._persisted_envelope_anchors.get('parent'))
        self.ctx.close()
        self.restarts += 1
        self.leg = None
        self.consumed_here = False
        self.ctx = self.store.open_run(_run_identity(), script_source="src", script_path="t027.py")
        self.broker = self._broker()
        self.engine = _mk_engine(self.broker, store_ctx=self.ctx)
        self.engine._current_bar_ts_ms = BAR_TS
        if anchor is not None:
            self.engine._persisted_envelope_anchors.setdefault('parent', anchor)
        if self.engine._pending_cancel_tentative_rehydrate:
            # The first sync re-arms the cancel-tentative state of replayed legs.
            self.engine._pending_cancel_tentative_rehydrate = False
            self.engine._rehydrate_cancel_tentative_from_replayed_legs()
        legs = list(self.engine._partial_bracket_engine.iter_legs())
        self.leg = legs[0] if legs else None
        if legs and not self.engine._position.exit_orders:
            # The script's strategy.exit bracket, issued again after the restart.
            self.engine._seed_partial_bracket_exit_from_legs('exit_tp\x00parent', legs)
        journaled = sum(self.fills.values())
        self.seeded = journaled
        if journaled > 0.0:
            # The startup takes in the fills the plugin journaled.
            self.engine._position.seed_fill_cursors({'xchg-parent': journaled})
        sibling_journaled = self.sibling_seeded + sum(self.sibling_fills.values())
        if self.sibling and sibling_journaled > 0.0:
            self.engine._position.seed_fill_cursors({_MATRIX_SIBLING_ORDER: sibling_journaled})
        self._probe()

    def add_sibling(self, booked: float = _MATRIX_SIBLING_BOOKED) -> None:
        """Map the sibling order to the entry, ``booked`` of it taken in by the book."""
        engine = self.engine
        assert engine is not None
        self.sibling = True
        self.sibling_seeded = booked
        engine._order_mapping['parent'].append(_MATRIX_SIBLING_ORDER)
        if booked > 0.0:
            engine._position.seed_fill_cursors({_MATRIX_SIBLING_ORDER: booked})

    def resume(self) -> None:
        """The hold expires, the operator resumes the quarantine, the bot restarts.

        A resume states nothing about the entry: the restarted bot keeps the
        hold and recovers the execution from the venue itself.
        """
        engine, ctx = self.engine, self.ctx
        assert engine is not None and ctx is not None
        engine._expire_fill_evidence_holds(now_ms=int(time.time() * 1000) + 10 ** 9)
        engine._flush_owed_store_writes()
        quarantine_id = engine.quarantine_id
        if quarantine_id is not None:
            self.store.request_quarantine_resume(ctx.run_id, quarantine_id)
        self.restart()

    def arm_death(self) -> None:
        """Kill the process right after its next store write landed.

        From the death on no store span opens, so nothing the dying process
        runs afterwards lands.
        """
        store = self.store
        dead: list[bool] = []
        depth: list[int] = [0]

        @contextlib.contextmanager
        def transaction():
            if dead:
                raise _ProcessDeath
            depth[0] += 1
            try:
                with BrokerStore.transaction(store) as conn:
                    yield conn
            finally:
                depth[0] -= 1
            if depth[0] == 0:
                dead.append(True)

        store.transaction = transaction  # type: ignore[method-assign]

    def revive(self) -> None:
        """The dead process's bot starts again on the store it left."""
        vars(self.store).pop('transaction', None)
        self.restart()

    def unresolved(self) -> bool:
        """Whether the entry's execution is unknown, or reported and not booked."""
        engine = self.engine
        assert engine is not None
        return ('parent' in engine._entries_awaiting_fill_evidence
                or 'parent' in engine._settled_fill_evidence
                or 'parent' in engine._positive_evidence_awaiting_intent
                or engine._entry_execution_awaiting_booking('parent'))

    def _probe(self) -> None:
        engine = self.engine
        broker = self.broker
        assert engine is not None and broker is not None

        def write(kind: str, intent) -> None:
            if intent.intent_key != 'parent':
                return
            self.writes.append((kind, intent))
            if self.unresolved():
                self.violations.append(f"{kind} of the held entry: {intent}")
            elif (kind in ('new', 'modify') and engine._position.fill_cursor(['xchg-parent'])
                    < self.reported - 1e-9):
                self.violations.append(
                    f"{kind} while {self.reported} reported executed is not all booked: {intent}")
            elif (kind in ('new', 'modify')
                    and engine._position.fill_cursor([_MATRIX_SIBLING_ORDER])
                    < self.sibling_reported - 1e-9):
                self.violations.append(
                    f"{kind} while the sibling's reported {self.sibling_reported} is not all "
                    f"booked: {intent}")
            elif (kind == 'new' and self.consumed_here and isinstance(intent, EntryIntent)
                    and intent == self.intent and self.action == 'keep'):
                self.violations.append(f"resend of the executed entry: {intent}")

        real_new = engine._dispatch_new
        real_modify = engine._dispatch_modify

        def reaches_venue(intent) -> bool:
            # The venue actions' own intents and the closes the engine makes
            # for them; the entry and its bracket stay recorded only.
            return self.action in _MATRIX_VENUE_ACTIONS and (
                intent.intent_key in ('short', '')
                or getattr(intent, 'synthetic_kind', None) is not None)

        def venue_new(intent, **kwargs) -> None:
            write('new', intent)
            if reaches_venue(intent):
                real_new(intent, **kwargs)

        def venue_modify(old, new) -> None:
            write('modify', new)
            if reaches_venue(new):
                real_modify(old, new)

        engine._dispatch_new = venue_new  # type: ignore[method-assign]
        engine._dispatch_modify = venue_modify  # type: ignore[method-assign]
        real_cancel = broker.execute_cancel
        real_cancel_outcome = broker.execute_cancel_with_outcome

        async def execute_cancel(envelope):
            write('cancel', envelope.intent)
            return await real_cancel(envelope)

        async def execute_cancel_with_outcome(envelope):
            # The cancel-tentative probe is the venue query that resolves a
            # tentative parent; it is not a write that changes the order.
            self.writes.append(('cancel_probe', envelope.intent))
            return await real_cancel_outcome(envelope)

        broker.execute_cancel = execute_cancel  # type: ignore[method-assign]
        broker.execute_cancel_with_outcome = execute_cancel_with_outcome  # type: ignore[method-assign]
        real_retire = engine._retire_native_failsafe_for_entry

        def retire(key, *args, **kwargs):
            if key == 'parent' and self.truth > 0.0 and self.unresolved():
                self.violations.append("native fail-safe retired for an executed entry")
            return real_retire(key, *args, **kwargs)

        engine._retire_native_failsafe_for_entry = retire  # type: ignore[method-assign]

    truth: float = 0.0

    # --- venue and strategy

    def deliver(self, events: list) -> None:
        """Hand ``events`` to the engine.

        A ``None`` drains what was handed so far, :data:`_MATRIX_RESTART`
        restarts the bot with what it received still undrained.
        """
        assert self.engine is not None
        for event in events:
            if event is None:
                try:
                    self.engine._drain_events()
                except sqlite3.Error:
                    # The event stays queued for the next sync's drain.
                    pass
                continue
            if event == _MATRIX_RESTART:
                self.engine._flush_owed_store_writes()
                self.restart()
                continue
            self.history.append(event)
            sibling = event.order.id == _MATRIX_SIBLING_ORDER
            if sibling:
                self.sibling_reported = max(self.sibling_reported, event.order.filled_qty)
            else:
                self.reported = max(self.reported, event.order.filled_qty)
            if (event.fill_qty or 0.0) > 0.0 and event.fill_id is not None:
                (self.sibling_fills if sibling else self.fills)[event.fill_id] = event.fill_qty
            self.engine.on_order_event(event)

    def intents(self, step: int) -> list:
        """The script's intents on sync ``step``: the action's entry, and its bracket."""
        engine = self.engine
        assert engine is not None
        exits = [exit_intent for exit_intent in build_intents(
            {}, engine._position.exit_orders, SYMBOL, engine._position.bindings)
            if isinstance(exit_intent, ExitIntent)]
        return self._entry_intents(step) + exits

    def _entry_intents(self, step: int) -> list:
        intent = self.intent
        assert intent is not None
        action = self.action
        if action == 'keep':
            return [intent]
        if action in ('remove', 'oca_cancel', 'oca_reduce', 'close_sweep'):
            return [intent] if step == 0 else []
        if action == 'qty':
            return [dataclasses.replace(intent, qty=1.1)]
        if action == 'price':
            return [dataclasses.replace(intent, order_type=OrderType.LIMIT, limit=99.0)]
        if action == 'readd':
            return [] if step == 0 else [intent]
        if action == 'reverse':
            return [intent, EntryIntent(pine_id='short', symbol=SYMBOL, side='sell', qty=1.0,
                                        order_type=OrderType.MARKET)]
        if action == 'close_all':
            assert self.engine is not None
            booked = self.engine._position.size
            if booked <= 0.0:
                # Pine closes nothing of a flat book.
                return [intent]
            return [intent, CloseIntent(pine_id='', symbol=SYMBOL, side='sell', qty=booked)]
        assert action == 'close'
        return [CloseIntent(pine_id='parent', symbol=SYMBOL, side='sell', qty=1.0)]

    def strategy_side_effect(self) -> None:
        """The OCA sibling's fill and the close sweep of the action's first sync."""
        engine = self.engine
        assert engine is not None
        if self.action in ('oca_cancel', 'oca_reduce'):
            sibling = EntryIntent(pine_id='sib', symbol=SYMBOL, side='buy', qty=1.0,
                                  order_type=OrderType.LIMIT, limit=95.0, oca_name='grp',
                                  oca_type='cancel' if self.action == 'oca_cancel' else 'reduce')
            engine._active_intents['sib'] = sibling
            if self.action == 'oca_cancel':
                engine._cascade_oca_cancel_for_key('sib')
            else:
                event = dataclasses.replace(
                    _ct_order_event('partial', filled_qty=0.3, fill_qty=0.3, fill_id='s-1'),
                    pine_id='sib')
                engine._cascade_oca_reduce(event)
            engine._active_intents.pop('sib', None)
        elif self.action == 'close_sweep':
            # Once the execution is booked the sweep may retire the protection
            # (this test sweeps an open position).
            self.swept_resolved = not self.unresolved()
            engine._cleanup_position_tracking('parent')

    def sync(self, step: int, *, queued: bool = False, side_effect: bool = False) -> None:
        engine = self.engine
        assert engine is not None
        for _attempt in range(3):
            try:
                if not queued:
                    engine._drain_events()
                engine._retry_forced_cancels()
                # The cancel-retry probe, past its stale grace.
                engine._drive_cancel_tentative(now_ms=int(time.time() * 1000) + 120_000)
                engine._diff_and_dispatch(self.intents(step))
                if side_effect:
                    self.strategy_side_effect()
                    side_effect = False
                engine._drain_events()
                # The engine's reconcile: the expiry, the bot's own recovery
                # and the end of the causes resolved.
                now_ms = int(time.time() * 1000)
                engine._expire_fill_evidence_holds(now_ms=now_ms)
                engine._recover_held_executions(now_ms=now_ms)
                engine._resolve_entry_block_causes(now_ms=now_ms)
                engine._flush_owed_store_writes()
                break
            except sqlite3.Error:
                queued = False
        self.check_protection()
        if (self.truth > 0.0 and isinstance(engine._active_intents.get('parent'), EntryIntent)
                and 'parent' in engine._truncated_entries):
            self.consumed_here = True

    def check_protection(self) -> None:
        engine = self.engine
        assert engine is not None
        booked = engine._position.fill_cursor(['xchg-parent'])
        if booked > self.truth + 1e-9:
            self.violations.append(f"booked {booked} of an execution of {self.truth}")
        if self.leg is not None and self.truth > 0.0:
            if self.leg.leg_state == LEG_STATE_ABORTED_PARENT_NEVER_ARRIVED:
                self.violations.append("the executed entry's leg aborted as never arrived")

    def finish_evidence(self) -> list:
        """The venue's remaining evidence of what the order executed."""
        if self.truth <= 0.0:
            return [dataclasses.replace(
                _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None),
                cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)]
        remaining = round(self.truth - sum(self.fills.values()), 12)
        if remaining <= 0.0:
            return []
        return [_ct_order_event('partial', filled_qty=self.truth, fill_qty=remaining,
                                fill_id='x-rest')]

    def finish_sibling_evidence(self) -> list:
        """The sibling's remaining fill, delivered a sync after the held order's.

        A rising sibling first delivers a 0.2 slice showing
        :data:`_MATRIX_SIBLING_RISEN` executed, then the rest a sync later.
        """
        if self.sibling_rises and not self.sibling_fills:
            return [_matrix_sibling_event('partial', filled_qty=_MATRIX_SIBLING_RISEN,
                                          fill_qty=_MATRIX_SIBLING_REPORTED,
                                          fill_id='sib-1')]
        remaining = round(self.sibling_reported - sum(self.sibling_fills.values()), 12)
        if remaining <= 0.0:
            return []
        return [_matrix_sibling_event('partial', filled_qty=self.sibling_reported,
                                      fill_qty=remaining, fill_id='sib-rest')]


def _matrix_arrival(run: _MatrixRun, arrival: str) -> list:
    if arrival == 'slice':
        return [_ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1')]
    if arrival == 'cum_slice':
        # A 0.2 slice whose order already shows 0.4 executed: the other slice
        # is still to come.
        return [_ct_order_event('partial', filled_qty=0.4, fill_qty=0.2, fill_id='x-1')]
    if arrival == 'cum_rise':
        # Two 0.1 slices whose order shows more executed each time (0.2, then
        # 0.4): the second raises what the book must hold.
        return [_ct_order_event('partial', filled_qty=0.2, fill_qty=0.1, fill_id='x-1'),
                _ct_order_event('partial', filled_qty=0.4, fill_qty=0.1, fill_id='x-2')]
    if arrival == 'terminal_rise':
        # A terminal event reporting 0.2 as a lower bound of the executed
        # quantity, routed before the venue's next terminal event reports 0.4,
        # then a 0.2 slice: the second report raises what the book must hold
        # after the first unmapped the order.
        lower = dataclasses.replace(
            _hold_positive_terminal('rejected'),
            order=dataclasses.replace(_hold_positive_terminal('rejected').order,
                                      filled_qty=0.2, filled_qty_known=False))
        return [lower, None, _hold_positive_terminal('rejected'),
                _ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1')]
    if arrival == 'queued_rise':
        # The same lower bound of 0.2 routed, then a 0.2 slice and the venue's
        # next terminal event reporting 0.4 received together, in that order:
        # the slice reaches what the hold awaits before the higher report is
        # routed.
        lower = dataclasses.replace(
            _hold_positive_terminal('rejected'),
            order=dataclasses.replace(_hold_positive_terminal('rejected').order,
                                      filled_qty=0.2, filled_qty_known=False))
        return [lower, None,
                _ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1'),
                _hold_positive_terminal('rejected')]
    if arrival in ('queued_cum', 'queued_cum_bound'):
        # A 0.2 slice showing 0.2 executed and a 0.1 slice showing 0.4
        # executed received together, behind the lower bound of 0.2 routed
        # first (``queued_cum_bound``) or with nothing reported: the first
        # slice reaches everything routed so far, the second one shows more
        # executed than the two slices book (the rest comes a sync later).
        slices = [_ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1'),
                  _ct_order_event('partial', filled_qty=0.4, fill_qty=0.1, fill_id='x-2')]
        if arrival == 'queued_cum':
            return slices
        lower = dataclasses.replace(
            _hold_positive_terminal('rejected'),
            order=dataclasses.replace(_hold_positive_terminal('rejected').order,
                                      filled_qty=0.2, filled_qty_known=False))
        return [lower, None, *slices]
    if arrival == 'stale_restart':
        # The same lower bound of 0.2 routed, then the venue's terminal event
        # reporting 0.4 and a stale repeat of the 0.2 lower bound received
        # together; the bot restarts before draining them, then a 0.2 slice
        # arrives: the restart must still await the 0.4.
        lower = dataclasses.replace(
            _hold_positive_terminal('rejected'),
            order=dataclasses.replace(_hold_positive_terminal('rejected').order,
                                      filled_qty=0.2, filled_qty_known=False))
        return [lower, None, _hold_positive_terminal('rejected'), lower, _MATRIX_RESTART,
                _ct_order_event('partial', filled_qty=0.2, fill_qty=0.2, fill_id='x-1')]
    if arrival == 'fill':
        return [_ct_order_event('partial', filled_qty=0.4, fill_qty=0.4, fill_id='x-full')]
    if arrival == 'zero':
        return [dataclasses.replace(
            _ct_order_event('cancelled', filled_qty=0.0, fill_qty=None),
            cancel_reason=CANCEL_REASON_VENUE_POSITION_CLEARED)]
    if arrival == 'positive':
        return [_hold_positive_terminal()]
    if arrival == 'unknown':
        return [_ct_unknown_execution(_ct_order_event('cancelled', filled_qty=0.0, fill_qty=None))]
    if arrival == 'duplicate':
        return list(run.history)
    return []


def _matrix_enter_state(run: _MatrixRun, state: str, crash: str) -> None:
    engine = run.engine
    assert engine is not None
    if state in _MATRIX_UNHELD_STATES:
        if state == 'terminal_sibling':
            run.add_sibling()
        elif state != 'terminal':
            # The strategy's cancel of the entry timed out, its grace spent.
            engine._cancel_disposition_pending['parent'] = _CancelTentativeMeta(
                since_ts_ms=int(time.time() * 1000) - 3_600_000, reason='broker_timeout',
                retry_count=1)
            engine._partial_bracket_engine.mark_legs_cancel_tentative(
                'parent', reason='broker_timeout', now_ms=BAR_TS)
        run.deliver([_hold_positive_terminal(
            'rejected' if state == 'tentative_rejected' else 'cancelled')])
        if state in ('terminal', 'terminal_sibling'):
            run.consumed_here = True
        if crash == 'torn':
            run.arm_death()
            try:
                engine._drain_events()
                engine._flush_owed_store_writes()
            except _ProcessDeath:
                pass
            run.revive()
            return
        engine._drain_events()
        engine._flush_owed_store_writes()
        return
    if state == 'awaiting_sibling':
        run.add_sibling()
    elif state in ('reported_sibling', 'rising_sibling'):
        run.add_sibling(booked=0.0)
        run.sibling_rises = state == 'rising_sibling'
    unknown = _ct_unknown_execution(_ct_order_event('cancelled', filled_qty=0.0, fill_qty=None))
    run.history.append(unknown)
    engine._route_event(unknown)
    assert 'parent' in engine._entries_awaiting_fill_evidence
    if state == 'restarted':
        run.restart()
    elif state == 'tentative':
        # The strategy's cancel of the entry timed out before the venue's
        # cancellation arrived: HELD and cancel-tentative, its grace spent.
        engine._cancel_disposition_pending['parent'] = _CancelTentativeMeta(
            since_ts_ms=int(time.time() * 1000) - 3_600_000, reason='broker_timeout',
            retry_count=1)
        engine._partial_bracket_engine.mark_legs_cancel_tentative(
            'parent', reason='broker_timeout', now_ms=BAR_TS)
    elif state == 'received':
        run.deliver([_hold_positive_terminal()])
    elif state == 'parked':
        run.restart()
        run.deliver([_hold_positive_terminal()])
        run.engine._drain_events()
        assert 'parent' in run.engine._positive_evidence_awaiting_intent
    elif state in ('reported_sibling', 'rising_sibling'):
        # Both orders of the entry end at the venue reporting executions the
        # book holds none of: 0.2 of the sibling, 0.4 of the held order.
        run.deliver([_matrix_sibling_event('cancelled', filled_qty=_MATRIX_SIBLING_REPORTED,
                                           fill_qty=None),
                     _hold_positive_terminal()])
        engine._drain_events()
        engine._flush_owed_store_writes()
        assert engine._entry_execution_awaiting_booking('parent')
        run.consumed_here = True
    elif state in ('awaiting', 'awaiting_sibling'):
        run.deliver([_hold_positive_terminal()])
        engine._drain_events()
        engine._flush_owed_store_writes()
        assert engine._entry_execution_awaiting_booking('parent')
        run.consumed_here = True


def _matrix_self_recovery(run: '_MatrixRun', truth: float) -> None:
    """The bot gets out of an expired hold by itself: it reads the held order from the venue.

    The venue's order history shows what the order executed (``truth``). The
    hold ends with no human: the execution is booked exactly once (or the
    entry is released as unexecuted), the book never goes short, and the
    hold's quarantine cause ends exactly when the venue holds what the book
    holds.
    """
    engine = run.engine
    assert engine is not None
    order = ExchangeOrder(
        id='xchg-parent', symbol=SYMBOL, side='buy', order_type=OrderType.MARKET, qty=1.0,
        filled_qty=truth, remaining_qty=round(1.0 - truth, 12), price=None, stop_price=None,
        average_fill_price=100.0 if truth > 0.0 else None, status=OrderStatus.CANCELLED,
        timestamp=BAR_TS / 1000.0, fee=0.0, fee_currency='USDT')

    async def fetch_order_execution(order_id, client_order_id):
        return OrderExecution(order=order)

    run.broker.fetch_order_execution = fetch_order_execution  # type: ignore[attr-defined]
    now = int(time.time() * 1000)
    for step in range(3):
        _recover(engine, now + step * int(_VENUE_RECOVERY_CAP_S * 1000))
    assert not engine._entry_execution_unresolved('parent'), "the bot did not end its own hold"
    assert engine._position.fill_cursor(['xchg-parent']) == pytest.approx(truth)
    assert engine._position.size >= -1e-9
    venue = run.venue if isinstance(run.broker, _MatrixVenueBroker) else 0.0
    matches = abs(venue - engine._position.size) <= 1e-9
    if engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK or not engine.quarantined:
        assert ('fill_evidence:parent' in engine._entry_block_causes) is not matches, (
            f"venue {venue}, book {engine._position.size}")


@pytest.mark.parametrize('state,arrival,action,mode,timing,crash,truth', _matrix_cases())
def __test_the_fill_evidence_hold_matrix__(
        tmp_path, state, arrival, action, mode, timing, crash, truth):
    """The fill-evidence hold over state x arrival x strategy x mode x timing x crash.

    Invariants, whatever the combination: no order is sent, amended or
    cancelled on the entry's key while its execution is unknown or reported
    and not booked; the executed quantity is booked exactly once; the
    pending protection of an executed entry is never aborted as never
    arrived and its native fail-safe never retired; an executed entry the
    strategy keeps is never sent again; the hold ends with the evidence
    applied (no hold, settlement, parked event or awaited execution in
    memory, no hold or arrival row in the store) or in the expiry
    quarantine, never in a halt.

    The venue actions (a market reversal under another id, a close_all)
    reach the venue only against the true book: nothing is closed or opened
    while the execution is unresolved and the hold stands; once the evidence
    settles the reversal ends 1.0 short (TradingView) and the close_all flat.
    Over an expired hold a close the strategy requested is never left open by
    the quarantine (the venue is flat after the next sync), the reversal's
    new side never opens under it, and the book never goes short. The bot
    then gets out of the expired hold by itself (:func:`_matrix_self_recovery`).
    """
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        run = _MatrixRun(store, mode, action)
        run.truth = truth
        # What the venue executed: the held order's truth and the sibling's fills.
        run.venue = round(truth + _MATRIX_SIBLING_VENUE.get(state, 0.0), 12)
        run.start()
        _matrix_enter_state(run, state, crash)
        engine = run.engine
        assert engine is not None

        if crash == 'storage_error':
            real_route = engine._route_order_event
            raised: list[bool] = []

            def route_once(event):
                if not raised:
                    raised.append(True)
                    raise sqlite3.OperationalError("disk I/O error")
                real_route(event)

            engine._route_order_event = route_once  # type: ignore[method-assign]

        run.deliver(_matrix_arrival(run, arrival))
        if crash == 'torn' and state not in _MATRIX_UNHELD_STATES:
            run.arm_death()
            try:
                run.sync(0, queued=timing == 'queued', side_effect=True)
            except _ProcessDeath:
                pass
            run.revive()
        else:
            run.sync(0, queued=timing == 'queued', side_effect=True)
        if crash in ('restart', 'restart2'):
            run.restart()
        elif crash == 'resume':
            run.resume()
        run.sync(1)

        finish = run.finish_evidence()
        run.deliver(finish)
        if crash == 'restart2':
            run.restart()
        for step in range(2, 5):
            run.sync(step)
            if step in (2, 3):
                run.deliver(run.finish_sibling_evidence())

        engine = run.engine
        assert engine is not None
        ctx = run.ctx
        assert not run.violations, run.violations
        booked = engine._position.fill_cursor(['xchg-parent'])
        assert booked == pytest.approx(truth), f"booked {booked} of {truth}"
        clean = (engine._entries_awaiting_fill_evidence == {}
                 and engine._settled_fill_evidence == {}
                 and engine._fill_evidence_awaiting_execution == {}
                 and engine._positive_evidence_awaiting_intent == {}
                 and ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND) == {}
                 and ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND) == {})
        if not clean:
            assert 'parent' in engine._entries_awaiting_fill_evidence, (
                "the hold neither ended nor stands for its expiry",
                engine._settled_fill_evidence, engine._fill_evidence_awaiting_execution,
                list(engine._positive_evidence_awaiting_intent),
                ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_HOLD_EVENT_KIND),
                list(ctx.keyed_events_for_run_id(ENTRY_FILL_EVIDENCE_ARRIVAL_EVENT_KIND)))
            engine._expire_fill_evidence_holds(now_ms=int(time.time() * 1000) + 10 ** 9)
            assert engine.quarantined, "a standing hold did not quarantine at its expiry"
            if action in _MATRIX_VENUE_ACTIONS:
                # The strategy keeps asking to close or reverse over the expired
                # hold: the quarantine must not leave that position open.
                asked = action == 'reverse' or engine._position.size > 0.0
                run.sync(5)
                assert not run.violations, run.violations
                if asked and not engine.venue_writes_blocked:
                    assert abs(run.venue) <= 1e-9, (
                        f"a close the strategy requested is left open by the quarantine: "
                        f"the venue holds {run.venue}")
                assert engine._position.size >= -1e-9, "the book went short over the hold"
            _matrix_self_recovery(run, truth)
        elif crash != 'resume' or truth == 0.0:
            # An executed entry's expired hold re-quarantines after the resume
            # and its cause ends once the venue matches the book (the matrix
            # venue of the non-venue actions holds nothing).
            assert not engine.quarantined
        # A new cycle of the entry the strategy changed after the evidence was
        # applied re-binds the bracket to it.
        new_cycle = (any(kind == 'new' for kind, _intent in run.writes)
                     or run.swept_resolved
                     # A venue action that closed the position retires its protection.
                     or (action in _MATRIX_VENUE_ACTIONS and engine._position.size <= 1e-9))
        if (run.leg is not None and truth > 0.0 and booked > run.seeded + 1e-9
                and not new_cycle):
            # The engine that routed the execution armed its protection.
            assert run.leg.leg_state == LEG_STATE_ARMED
        if run.leg is not None and truth > 0.0 and not new_cycle:
            assert run.leg.leg_state in (LEG_STATE_ARMED, LEG_STATE_PENDING_ENTRY)
        if (clean and action in _MATRIX_VENUE_ACTIONS and state not in _MATRIX_SIBLING_VENUE
                and crash in ('none', 'storage_error')):
            # (The harness's restart rebuilds no book from the venue, so the
            # venue is compared only within one process.) The book tracks the
            # venue; once the evidence settled, the request went out against
            # the true book: a reversal ends 1.0 short (TradingView), only
            # closed under a quarantine that blocks its new side; a close_all
            # ends flat. A slice the venue never announced can only be booked
            # when it arrives, after the request went out.
            assert engine._position.size == pytest.approx(run.venue), (
                f"book {engine._position.size}, venue {run.venue}")
            if not run.sized_short:
                expected = -1.0 if action == 'reverse' and not engine.quarantined else 0.0
                assert engine._position.size == pytest.approx(expected), (
                    f"book {engine._position.size}, venue {run.venue}")
