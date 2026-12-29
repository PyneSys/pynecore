"""
Data models for the broker plugin system.

These classes form the protocol between Pine Script, the Order Sync Engine,
and a concrete :class:`~pynecore.core.plugin.broker.BrokerPlugin`. Intent
objects describe what the script wants; Event objects describe what the
exchange actually did; Exchange* objects are snapshots of exchange state.

See ``docs/pynecore/plugin-system/broker-plugin-plan.md`` for the full design.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from pynecore.core.broker.idempotency import (
    CLIENT_ORDER_ID_MAX_LEN,
    build_client_order_id,
    encode_wire_client_order_id,
)

if TYPE_CHECKING:
    from pynecore.core.broker.exceptions import BracketAttachAfterFillRejectedError

__all__ = [
    'FENCE_CAUSE_PREFIX',
    'OrderStatus',
    'OrderType',
    'LegType',
    'OcaType',
    'OcaPartialFillPolicy',
    'CapabilityLevel',
    'QuarantineKind',
    'ExchangeOrder',
    'OrderEvent',
    'FEE_EVENT_TYPE',
    'CANCEL_REASON_VENUE_REDUCE_ONLY',
    'CANCEL_REASON_VENUE_OCA',
    'CANCEL_REASON_VENUE_POSITION_CLEARED',
    'CANCEL_REASON_VENUE_REJECTED',
    'VENUE_DRIVEN_CANCEL_REASONS',
    'ExchangePosition',
    'OrderExecution',
    'PositionLeg',
    'Quote',
    'VenueTime',
    'ExchangeCapabilities',
    'AttachedStop',
    'EntryIntent',
    'ExitIntent',
    'CloseIntent',
    'CancelIntent',
    'BracketAttachRejectContext',
    'PendingDefensiveClose',
    'DispatchEnvelope',
    'ScriptRequirements',
    'InterceptorResult',
    'BrokerEvent',
    'AuthenticationFailedEvent',
    'BracketRegisteredEvent',
    'LegPartialRepairedEvent',
    'LegRepairFailedEvent',
    'BracketReconstructedEvent',
    'QuarantineEnteredEvent',
    'QuarantineResumedEvent',
    'QuarantineEndedEvent',
    'ProtectionDegradedEvent',
    'ProtectionRearmedUnverifiedEvent',
    'UnattributedPositionChangeEvent',
    'NativeFailsafeStateTransitionEvent',
    'NativeFailsafeWithheldEvent',
    'PartialBracketBlockedDegradedFailsafeEvent',
    'EntryBlockedDegradedFailsafeEvent',
    'EntrySkippedDueToDegradedFailsafeEvent',
    'BrokerNativeFailsafeUnavailableEvent',
    'BrokerNativeFailsafeExternalEditEvent',
    'BrokerNativeFailsafeFullCloseEvent',
    'CancelDispositionOutcome',
    'PartialBracketCancelTentativeStartedEvent',
    'PartialBracketCancelTentativeResolvedEvent',
    'PartialBracketCancelTentativeDegradedEvent',
    'EntryDeferredCancelDispositionPendingEvent',
    'INTENT_KEY_SEP',
    'format_intent_key',
]


# Field separator inside a compound intent_key (``pine_id<SEP>from_entry`` for
# ExitIntent / CancelIntent). NUL can never appear in a Pine identifier, so the
# split back to (pine_id, from_entry) is unambiguous — but it renders as an ugly
# ``\x00`` in logs, so user-facing messages route the key through
# :func:`format_intent_key`.
INTENT_KEY_SEP = "\0"
# Readable separator substituted for :data:`INTENT_KEY_SEP` in log output.
_INTENT_KEY_DISPLAY_SEP = "|"


def format_intent_key(key: str | None) -> str | None:
    """Render an ``intent_key`` for a human-readable log line.

    A compound exit / cancel key is ``pine_id<NUL>from_entry``; the raw NUL
    prints as ``\\x00`` and clutters operator logs. Swap it for a readable
    separator. Keys without the separator (entry / close intents, plain pine
    ids) pass through unchanged, and ``None`` passes through too, so this is
    safe to apply to any logged key — including the optional keys carried by
    error/context objects.

    :param key: The ``intent_key`` (or any id) about to be logged, or ``None``.
    :return: The key with :data:`INTENT_KEY_SEP` replaced by a readable glyph,
        or ``None`` unchanged.
    """
    if key is None:
        return None
    return key.replace(INTENT_KEY_SEP, _INTENT_KEY_DISPLAY_SEP)


class OrderStatus(StrEnum):
    PENDING = "pending"
    OPEN = "open"
    PARTIALLY_FILLED = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    TRAILING_STOP = "trailing_stop"


class QuarantineKind(StrEnum):
    """What a latched quarantine still lets the bot do on the venue.

    ``ENTRY_BLOCK``: the bot's own venue-side trouble (a protective exit or
    a close the venue keeps refusing, a spot inventory conflict). Nobody
    touched the account, so protection keeps working: exits, closes and
    cancels flow, only new exposure is blocked. Every request names its
    cause, and the bot ends the latch by itself once each cause's condition
    is gone; no operator action is needed.

    ``EXTERNAL_INTERVENTION``: someone else (the operator or another bot)
    changed a bot-owned order or position. The operator knows something the
    bot does not, so the bot writes NOTHING to the venue: no entry, exit,
    close, cancel, amend or protection re-arm. Ingestion and booking keep
    running. The latch is persisted and survives restarts; only an explicit
    operator resume (``pyne broker resume``) clears it.
    """
    ENTRY_BLOCK = "entry_block"
    EXTERNAL_INTERVENTION = "external_intervention"


#: Prefix of an ``ENTRY_BLOCK`` cause that also forbids every venue write of
#: the process while it is held: the cause of a process that must not write at
#: all, such as a fenced zombie whose replacement instance owns the account.
#: In memory only, like every ``ENTRY_BLOCK`` latch: it never reaches another
#: process or a restart.
FENCE_CAUSE_PREFIX = 'fence:'


class LegType(StrEnum):
    ENTRY = "entry"
    TAKE_PROFIT = "tp"
    STOP_LOSS = "sl"
    TRAILING_STOP = "trail"
    CLOSE = "close"


class OcaType(StrEnum):
    """Canonical OCA semantics for the sync engine.

    The Pine-level literal values (``strategy.oca.cancel`` / ``.reduce`` /
    ``.none``) are plain strings for script compatibility; this enum is the
    single authority the sync engine and intent builder match against. Adding
    a new OCA semantic therefore requires exactly one source edit, not a
    scattered grep across the intent-builder / sync-engine / validator.
    """
    CANCEL = "cancel"
    REDUCE = "reduce"
    NONE = "none"


class OcaPartialFillPolicy(StrEnum):
    """How the sync engine treats a *partial* fill for OCA-cancel cascading.

    On a full fill the behaviour is unambiguous: sibling orders in the same
    OCA-cancel group must be cancelled. Partial fills are the grey zone — some
    exchanges re-fill the remainder at a better price (risking sibling fills
    too), others do not. The policy lets the user pick:

    - :data:`FILL_CANCELS` (default): a partial fill already commits the script
      to this side, so sibling cancel triggers immediately. Matches the
      Pine backtester, where the first touch on any leg wins.
    - :data:`FULL_FILL_ONLY`: wait until the leg is fully filled. Useful when
      the user prefers siblings to stay live in case the first leg partial is
      followed by a same-bar reversal that would otherwise lock in a
      sub-optimal entry.
    """
    FILL_CANCELS = "fill_cancels"
    FULL_FILL_ONLY = "full_fill_only"


class CapabilityLevel(StrEnum):
    """Tri-tone declaration of how a plugin upholds a single capability.

    The plugin advertises *what it can deliver end-to-end* (not raw exchange
    support). The four levels are an at-a-glance summary the runner, sync
    engine, validator and CLI can all consume:

    - :data:`UNSUPPORTED` — neither the exchange nor the plugin can uphold the
      semantics; :func:`~pynecore.core.broker.validation.validate_at_startup`
      rejects scripts that need it. Default so a missing field never silently
      advertises a capability.
    - :data:`SOFTWARE` — upheld in the plugin / sync engine without any
      exchange-side primitive (e.g. polling order state, software OCA cascade,
      netting-based reduce-only). Validation passes; latency / failure
      semantics are the plugin's responsibility.
    - :data:`PARTIAL_NATIVE` — the exchange supports a *subset* of the
      semantics natively, the plugin fills the rest in software. Used when a
      capability has axes the exchange covers some but not all of (e.g.
      Capital.com ``amend_order``: level / SL / TP amendable, ``size`` is not
      and needs cancel+recreate). Validation passes; PARTIAL_NATIVE is a
      diagnostic flag, not a stricter contract — the sync engine treats it
      the same as SOFTWARE for fallback decisions.
    - :data:`NATIVE` — single atomic exchange call delivers the full
      semantics (e.g. Bybit attached TP/SL, exchange-side OCA group, native
      reduce-only flag). The sync engine may suppress its software fallback
      paths on this level (see :class:`~pynecore.core.broker.sync_engine.OrderSyncEngine`).

    The string values are stable and safe to log / persist (e.g. SQLite
    columns, ``pyne plugin info`` output).
    """
    UNSUPPORTED = "unsupported"
    SOFTWARE = "software"
    PARTIAL_NATIVE = "partial_native"
    NATIVE = "native"

    @property
    def is_supported(self) -> bool:
        """``True`` for every level except :data:`UNSUPPORTED`.

        The validator uses this to decide whether to reject a script — a
        SOFTWARE-level capability is just as valid as NATIVE, only the cost /
        latency / failure profile differs.
        """
        return self is not CapabilityLevel.UNSUPPORTED


# === Exchange state snapshots ===

@dataclass
class ExchangeOrder:
    """An order as it exists on the exchange.

    **filled_qty_known says whether filled_qty is the venue's word.** ``True``
    (the default) means ``filled_qty`` is the order's cumulative executed
    quantity as the venue (or the plugin's own record of the venue's
    executions) reports it, so a ``0.0`` proves that nothing executed. A
    plugin sets ``False`` when the venue did not report the executed quantity
    for this order state (a push without the cumulative field, an unparsable
    value): ``filled_qty`` is then only a lower bound, what the plugin has
    seen executed so far, usually ``0.0``. A positive value still proves that
    much executed.

    It matters on terminal events (``cancelled`` / ``rejected``
    :class:`OrderEvent`): the sync engine ends an entry's partial-bracket
    protection, retires its native fail-safe or confirms a cancel-tentative
    parent as cancelled only on a PROVEN zero. A terminal event of an entry
    with ``filled_qty_known=False`` and nothing seen executed changes nothing:
    the order stays mapped, its legs stay pending and a cancel-tentative parent
    stays tentative (its cancel-retry probe,
    :meth:`~pynecore.core.plugin.broker.BrokerPlugin.execute_cancel_with_outcome`,
    resolves it). The plugin delivers the terminal event again once the
    executed quantity is known (an order-history read, a
    :class:`~pynecore.core.broker.disappearance.DisappearanceTracker`
    confirmation), and the engine acts on that one. Never report a zero the
    venue did not send as known.
    """
    id: str
    symbol: str
    side: str  # "buy" | "sell"
    order_type: OrderType
    qty: float
    filled_qty: float
    remaining_qty: float
    price: float | None  # Limit price
    stop_price: float | None  # Trigger price
    average_fill_price: float | None
    status: OrderStatus
    timestamp: float  # Creation time (unix seconds)
    fee: float
    fee_currency: str
    reduce_only: bool = False
    # Exchange-side clientOrderId (our allocation, echoed back by the exchange).
    # Required for post-restart bracket reconstruction — without it, open TP/SL
    # legs left on the exchange cannot be mapped back to Pine identity.
    client_order_id: str | None = None
    # Whether ``filled_qty`` is the venue-reported cumulative execution; a
    # ``False`` makes it a lower bound (see the class docstring).
    filled_qty_known: bool = True

    @property
    def proven_unexecuted(self) -> bool:
        """Whether the venue's word proves that nothing of this order executed."""
        return self.filled_qty_known and self.filled_qty <= 0.0


#: Venue-side cancel reasons a plugin may stamp on a ``cancelled``
#: :class:`OrderEvent` when the venue itself terminated the order as a
#: deterministic consequence of the position / sibling orders it protects, or
#: refused it itself — never an operator or foreign actor. The sync engine
#: trims such an exit leg, retires such an entry or close order, and keeps
#: running; an unclassified cancel of a bot-owned order still routes through
#: the ``on_unexpected_cancel`` policy.
CANCEL_REASON_VENUE_REDUCE_ONLY = 'venue_reduce_only'
"""A reduce-only order shrunk to nothing because the net position it could
reduce fell below the summed reduce-only quantity (Bybit
``CancelByReduceOnly``)."""
CANCEL_REASON_VENUE_OCA = 'venue_oca'
"""The sibling leg of a venue-linked TP/SL pair triggered."""
CANCEL_REASON_VENUE_POSITION_CLEARED = 'venue_position_cleared'
"""Position-attached protection dropped because the position was cleared."""
CANCEL_REASON_VENUE_REJECTED = 'venue_rejected'
"""The venue rejected the order itself, e.g. a triggered conditional order the
matching engine refused. Only the venue can reject an order; an operator's
cancel never ends in this state."""
VENUE_DRIVEN_CANCEL_REASONS = frozenset({
    CANCEL_REASON_VENUE_REDUCE_ONLY,
    CANCEL_REASON_VENUE_OCA,
    CANCEL_REASON_VENUE_POSITION_CLEARED,
    CANCEL_REASON_VENUE_REJECTED,
})


#: ``OrderEvent.event_type`` of a fee that arrives without its fill (see
#: :class:`OrderEvent`).
FEE_EVENT_TYPE = 'fee'


@dataclass
class OrderEvent:
    """
    A normalized fill/status event reported by a BrokerPlugin.

    The plugin is responsible for mapping exchange-level events back to
    Pine-level identity. A single Pine exit intent may become multiple
    exchange orders (e.g. Bybit Partial TP/SL pairs), and only the plugin
    knows the mapping.

    **fill_qty is INCREMENTAL.** It is the quantity of *this* fill event,
    not a running total. :meth:`BrokerPosition.record_fill` *adds* it to the
    position (it never diffs against the cumulative ``order.filled_qty``), so
    a plugin that reported ``fill_qty`` cumulatively across partials would
    over-apply. The cumulative-on-the-order total lives in
    :attr:`ExchangeOrder.filled_qty`; the per-event slice lives here.

    **fill_id is the canonical idempotency key.** The sync engine drops a
    fill whose ``fill_id`` it has already taken, as a final defence against
    a broker delivering the same execution twice (live-push/dispatch-response
    replay, poll+stream race, reconnect, a restart): within a process by a
    bounded seen-set, across processes of the run by its durable receipt
    (:class:`~pynecore.core.broker.storage.FillReceipt`, readable through
    :meth:`~pynecore.core.broker.storage.RunContext.fill_delivered`). For
    this gate to work the invariant is: *the same real
    broker execution MUST carry the same ``fill_id`` across every path that
    can surface it.* Use the broker-native execution/deal id whenever one
    exists. ``fill_id`` may be ``None`` only when the plugin has no
    broker-native execution id for that path (e.g. a cumulative-only
    reconcile/bridge emission); in that case the plugin MUST guarantee via
    its persisted ``filled_qty`` cursor that no other path re-emits the same
    execution. A ``None`` ``fill_id`` is a no-op for the gate (applied as-is),
    so it must never be used for a path that a duplicate could also reach.

    **journal_fill_qty is the same slice in the journal's own unit.** The
    quantity this execution adds to the ``filled_qty`` of its order's row in
    the plugin's journal (:class:`~pynecore.core.broker.storage.OrderRow`),
    measured the way the plugin journals it: gross of a base-coin fee where
    ``fill_qty`` is fee-net, in contracts where ``fill_qty`` is converted to
    base units. The engine sums it per order (the binding book's fill cursor,
    :meth:`~BrokerPosition.fill_cursor`), and a restart resumes the stored
    book only when no journal row shows more ``filled_qty`` than that sum,
    so both sides of the comparison are in one unit on every venue. A plugin
    sets it on every fill event (``fill_qty`` set), whether or not the order
    has a journal row; where the journal unit is the position unit it equals
    ``fill_qty``. ``None`` on a fill is a contract violation: the fill is
    booked, but its order's cursor does not move, so a restart cannot vouch
    for the book and adopts the position from the journal.

    **A fill a restart already holds is delivered again with
    journaled_before_restart.** A restart starts from the venue position and
    the journal (the startup adoption), so a fill an earlier process of the
    run journaled is already in the position this process starts with,
    whether or not that process's engine booked it before it ended. A plugin
    that delivers such a fill again (from its own record of fills it
    journaled, when :meth:`~pynecore.core.broker.storage.RunContext.fill_delivered`
    is ``False`` for it) sets ``journaled_before_restart``: the engine then
    records its receipt and moves no position (a fill whose receipt exists
    is ignored either way). It books only what the strategy statistics the
    restart restored lack, since they hold exactly the receipted fills: an
    entry fill opens its trade at its own ``fill_price``, ``timestamp`` and
    ``fee`` (less what a fee event of it already accounted), in place of
    what the startup took over at the venue's average price, also when a
    later fill closed it before the restart (deliver them in the order the
    venue executed them); an exit-leg fill closes the restored
    trades the venue no longer holds (its ``from_entry``'s first) at its
    ``fill_price`` with that fee, on the bar its ``timestamp`` falls in,
    booking the realized profit. Nothing is booked when the restored
    statistics hold no trade for the fill. A fill whose exposure the
    journal does NOT hold (its rows still own the exposure the fill removed,
    e.g. a close whose retirement the earlier process never wrote) is
    delivered as an ordinary fill. Never set the flag on a fill this process journaled: the engine
    would not book it.

    **A terminal event proves "nothing executed" only with a known quantity.**
    On a ``cancelled`` or ``rejected`` event, ``order.filled_qty`` is the
    order's cumulative executed quantity, and the engine reads a ``0.0`` as
    proof that the entry never filled (its legs end as
    ``parent_never_arrived``, a cancel-tentative parent resolves as
    cancelled) only while :attr:`ExchangeOrder.filled_qty_known` is ``True``.
    A plugin whose venue omitted the executed quantity sets it ``False``: the
    engine then keeps the entry's order, legs and tentative state as they are
    and waits for the same terminal event with the venue's quantity (see
    :class:`ExchangeOrder`).

    **event_type "fee" carries a fee without a fill.** For a commission that
    arrives without its fill event, or after it (a fill booked from a
    snapshot that carried no fee): ``fill_id`` names the fill the fee belongs
    to (mandatory), ``fee`` is that fill's TOTAL commission as now known (not
    an increment), ``fill_qty`` / ``fill_price`` are ``None``, and
    ``pine_id`` / ``from_entry`` / ``leg_type`` / ``order`` identify the fill
    as its fill event would. The engine books the difference between ``fee``
    and the commission it already accounted the fill id with (its receipt's
    :attr:`~FillReceipt.fee`) onto the trades
    the fill opened or closed, so delivering it again, before or after a
    restart, books nothing; a later fill event of the same ``fill_id`` is
    booked with only the part of its fee not yet accounted, and one with a
    ``fee`` of ``0.0`` counts as carrying no commission data (the total a fee
    event reported stands). It never creates
    a trade nor moves the position.
    """
    order: ExchangeOrder
    # "created" | "amended" | "filled" | "partial" | "cancelled" | "rejected" | "fee"
    event_type: str
    fill_price: float | None
    fill_qty: float | None  # INCREMENTAL qty of THIS event (see class docstring)
    timestamp: float
    # Pine-level identity (filled by the plugin, used by sync engine + BrokerPosition)
    pine_id: str | None = None  # Pine order ID (entry id or exit id)
    from_entry: str | None = None  # Which entry this fill belongs to (for exits)
    leg_type: LegType | None = None  # Which leg of a bracket filled
    fee: float = 0.0
    fee_currency: str = ""
    # Stable broker-native execution/deal id (see class docstring). Canonical
    # across every path that can surface the same execution; the sync engine's
    # duplicate-fill gate keys on it. ``None`` => no-op for the gate.
    fill_id: str | None = None
    # This fill's quantity in the unit of its order's journal row
    # ``filled_qty`` (see class docstring). Set on every fill event.
    journal_fill_qty: float | None = None
    # The fill was journaled by an earlier process of the run, so the position
    # this process started with already holds it (see class docstring).
    journaled_before_restart: bool = False
    # Set only on ``cancelled`` events synthesised by the
    # :class:`~pynecore.core.broker.disappearance.DisappearanceTracker` after
    # it has already applied the ``on_unexpected_cancel`` policy for the
    # disappearance. The sync engine's WS-push handler applies the SAME policy
    # for venue-pushed external cancels (``False`` here), so this flag gates
    # the handler OFF for the tracker's own events — re-applying would double
    # the audit / sibling sweep and raise the ``halt`` from the wrong place.
    from_disappearance_tracker: bool = False
    # Why the venue terminated the order, when the plugin can tell and the
    # cause is one of :data:`VENUE_DRIVEN_CANCEL_REASONS`; ``None`` for an
    # engine-requested cancel or an unclassified one. Only meaningful on
    # ``cancelled`` events.
    cancel_reason: str | None = None

    def __str__(self) -> str:
        parts = [
            self.event_type.upper(),
            f"id={self.order.id}",
            f"side={self.order.side}",
            f"qty={self.order.qty}",
            f"filled={self.order.filled_qty}",
        ]
        if self.fill_price is not None:
            parts.append(f"price={self.fill_price}")
        if self.pine_id:
            parts.append(f"pine={self.pine_id!r}")
        if self.from_entry:
            parts.append(f"from={self.from_entry!r}")
        if self.leg_type is not None:
            parts.append(f"leg={self.leg_type.value}")
        return " ".join(parts)


@dataclass
class ExchangePosition:
    """Current position on the exchange — the engine's read-side view.

    Venue-agnostic. On futures/margin venues it mirrors the broker's
    native position object. On spot venues no such object exists, so the
    plugin synthesizes it from its own fill ledger: ``side`` long/flat,
    ``size`` = net base inventory, ``entry_price`` = ledger VWAP,
    ``unrealized_pnl`` = (mark − VWAP) × size, ``leverage=1.0``,
    ``liquidation_price=None``, ``margin_mode="cash"``.

    The engine's reconcile consumes ``size``, ``side``, ``entry_price``
    and ``unrealized_pnl``; the remaining fields are informational.
    """
    symbol: str
    side: str  # "long" | "short" | "flat"
    size: float
    entry_price: float
    unrealized_pnl: float
    liquidation_price: float | None
    leverage: float
    margin_mode: str  # "cross" | "isolated" | "cash" (spot)


@dataclass(frozen=True)
class OrderExecution:
    """What the venue holds of one order's execution, read again on demand.

    Returned by
    :meth:`~pynecore.core.plugin.broker.BrokerPlugin.fetch_order_execution`
    when the engine recovers an execution the plugin's stream never delivered
    (an entry whose terminal event did not carry the executed quantity, or a
    close whose outcome no record shows).

    :ivar order: The venue's record of the order: its status,
        ``filled_qty`` (journal unit, cumulative) with ``filled_qty_known``,
        ``average_fill_price``, ``fee`` (cumulative) and ``fee_currency``.
        ``None`` when the venue proves it holds no order under the ids asked
        for (it never reached the venue, so nothing of it executed); a venue
        that cannot prove that answers ``None`` for the whole read instead.
    :ivar fills: Every execution of the order as the fill events the plugin's
        stream reports (``event_type`` ``'partial'`` / ``'filled'``, the
        stream's ``fill_id``, ``fill_qty``, ``journal_fill_qty``,
        ``fill_price``, ``fee``), oldest first; ``None`` when the venue keeps
        only the order's totals. The engine books the fills it has not taken
        yet: the same ``fill_id`` a later stream delivery carries is taken once.
    :ivar fee_reported: Whether the venue reports the order's commission.
        ``False``: ``order.fee`` (and the fills' ``fee``) mean nothing, and the
        engine books the execution with the fee marked unreported.
    """
    order: 'ExchangeOrder | None'
    fills: 'tuple[OrderEvent, ...] | None' = None
    fee_reported: bool = True


@dataclass(frozen=True)
class Quote:
    """A venue's current top of book for one symbol.

    :ivar bid: Best bid.
    :ivar ask: Best ask.
    """
    bid: float
    ask: float


@dataclass(frozen=True)
class VenueTime:
    """The venue's clock, read once by
    :meth:`~pynecore.core.plugin.broker.BrokerPlugin.fetch_venue_time`.

    :ivar server_ms: The venue's time when it answered, epoch milliseconds, as
        the venue truncates it.
    :ivar resolution_ms: The granularity of ``server_ms`` as the venue
        truncates it, in milliseconds: ``1`` for a millisecond stamp, ``1000``
        for a seconds-only source (an HTTP ``Date`` header, a ``timeSecond``
        field). The venue's true time lies in
        ``[server_ms, server_ms + resolution_ms)``: the core uses it as the
        upper end of each sample's offset interval, and spaces the samples of a
        coarse source across its resolution.
    """
    server_ms: int
    resolution_ms: int = 1


@dataclass
class PositionLeg:
    """One raw open position ("leg") on a hedging-capable exchange.

    A hedging account can hold several simultaneous positions for the same
    symbol — each its own broker position id, opened by a single order. Pine
    Script sees only one net one-way position per symbol, so the core
    :mod:`~pynecore.core.broker.emulator` aggregates these legs for reads and
    selects among them (oldest first) for reduce / close / reversal operations.

    A plugin that opts into one-way emulation returns these via its
    ``fetch_raw_positions`` transport primitive and performs ZERO aggregation
    itself: on a hedging account it returns one leg per open broker position;
    on a netting account it returns at most one.

    :ivar leg_id: Broker-native position identifier (e.g. cTrader
        ``positionId`` as a string), used to address the leg in ``close_leg``.
    :ivar symbol: The Pine symbol this leg belongs to.
    :ivar side: Direction that opened the leg — ``"buy"`` (long) or
        ``"sell"`` (short). Matches :class:`ExchangeOrder` side wording.
    :ivar qty: Open size in Pine units (always positive; ``side`` carries the
        direction).
    :ivar entry_price: Volume-weighted open price of the leg.
    :ivar open_time: Leg open time (unix seconds). The FIFO close order is
        derived from this, so it MUST be a stable, broker-reported value
        (not a local wall clock) for replay determinism.
    :ivar unrealized_pnl: Broker-reported mark-to-market P&L for this leg.
    :ivar entry_id: The Pine entry id (``strategy.entry(id=...)`` /
        ``strategy.order(id=...)``) whose order opened this leg, or ``None``
        when the plugin cannot attribute the leg to exactly one entry. The
        core uses it to replicate a ``strategy.exit(from_entry=...)`` bracket
        onto that entry's own legs only, so each pyramided entry keeps its own
        take-profit / stop-loss levels on a venue that holds one leg per entry.
        Set it only from the bot's own records of the order that opened the
        leg (the entry's dispatch, matched to the leg through the fill or the
        position id the venue returned), never from a guess. Leave it ``None``
        for a leg that aggregates several entries (a netting or one-leg-per-side
        account), for a leg the bot did not open itself (manual, adopted, or
        opened by a previous run whose records are gone), and whenever the
        mapping is uncertain. A ``None`` leg is covered by every exit of its
        side, with the levels merged; a wrong id makes an exit protect the
        wrong leg.
    :ivar venue_qty: The size of the venue position this leg lives in, when
        that is larger than ``qty``: the venue holds exposure on the same
        position that this run does not own (another run or a manual trade
        sharing a one-leg-per-side position), and ``qty`` is this run's share
        only. ``None`` when the venue position is exactly ``qty``. A
        position-attribute bracket fires on the whole venue position, so the
        core never lets one stand in for a protection of ``qty`` alone: it
        asks for a sized bracket where the venue has one
        (:attr:`ExchangeCapabilities.sized_leg_bracket`), and guards the leg
        in software otherwise.
    """
    leg_id: str
    symbol: str
    side: str  # "buy" (long) | "sell" (short)
    qty: float
    entry_price: float
    open_time: float
    unrealized_pnl: float = 0.0
    entry_id: str | None = None
    venue_qty: float | None = None


@dataclass
class ExchangeCapabilities:
    """
    What the plugin can deliver end-to-end for the script, not raw exchange
    support. Declared once at startup. Each capability is a
    :class:`CapabilityLevel` — :data:`~CapabilityLevel.UNSUPPORTED` (default)
    rejects scripts that need it via
    :func:`~pynecore.core.broker.validation.validate_at_startup`; any other
    level passes the validator. The level distinction
    (NATIVE / PARTIAL_NATIVE / SOFTWARE) is a diagnostic — the sync engine
    treats NATIVE as "exchange owns this; suppress my software fallback"
    for the fields it explicitly checks (``oca_cancel``, ``tp_sl_bracket``),
    and everything else as "engine still runs the fallback path". Plugins
    that can guarantee end-to-end atomic delivery should declare NATIVE so
    the engine can skip its emulation.
    """
    # === Order types ===
    # NATIVE = exchange has the order type as a first-class primitive.
    # SOFTWARE = plugin emulates it (e.g. a poll loop that converts a
    # client-side trigger price into a market submit). UNSUPPORTED rejects
    # scripts that use the corresponding Pine parameter.
    #
    stop_order: CapabilityLevel = CapabilityLevel.UNSUPPORTED
    # A Pine order placed with both ``stop`` and ``limit`` is ONE stop-limit
    # order: nothing can fill before the stop triggers, then it is a plain
    # LIMIT at the limit price. NATIVE = the plugin places it as the venue's
    # own stop-limit order (it receives the entry with both prices set), with
    # a limit on either side of the stop and a triggered order that rests at
    # its limit when it cannot fill at once. Anything else: the engine
    # emulates it (:class:`~pynecore.core.broker.software_stop_limit_engine.SoftwareStopLimitEngine`)
    # and the plugin only ever sees plain LIMIT entries.
    stop_limit_order: CapabilityLevel = CapabilityLevel.UNSUPPORTED
    # NATIVE = server-side trailing stop (e.g. Capital.com
    # ``trailingStop=true, stopDistance``). SOFTWARE = plugin tracks the
    # last extreme and amends the SL each tick / bar.
    trailing_stop: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # === Exit bracket (TP+SL with OCA reduce semantics) ===
    # NATIVE = single atomic exchange call attaches both legs (Bybit V5
    # attached TP/SL, Capital.com position-attribute bracket). The sync
    # engine's partial-fill bracket-amend path is suppressed at this level.
    # PARTIAL_NATIVE = the exchange takes one leg natively but the other
    # requires a follow-up call (rare — e.g. SL on the position but TP only
    # as a separate working order). Engine fallback stays active.
    # SOFTWARE = the plugin issues two reduce-only orders and runs the
    # OCA-reduce / cascade-cancel logic itself.
    tp_sl_bracket: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # Mechanism the plugin uses to deliver a partial-qty exit bracket
    # (``strategy.exit(qty=N, from_entry="L", ...)`` with ``N`` less than
    # the full row qty entered under ``"L"``).
    # NATIVE = the exchange supports partial-qty bracket inside a single
    # position as a first-class primitive (placeholder; no current broker
    # delivers this).
    # SOFTWARE = the plugin delivers the bracket without a single native
    # call. The engine drives an in-memory leg state machine per
    # ``strategy.exit`` and dispatches a partial close through the plugin's
    # ``execute_close`` route when the trigger level is crossed. Used by
    # per-deal CFD brokers (Capital.com, IG, OANDA).
    # UNSUPPORTED = the validator rejects such scripts at startup rather
    # than silently covering the whole row.
    partial_qty_bracket_exit: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # Companion to :attr:`partial_qty_bracket_exit`: the level at which the
    # plugin routes a partial-qty bracket correctly when multiple parent
    # positions share one Pine ``entry_id`` "L" — the script's
    # ``pyramiding > 1``, or ``strategy.order()`` (which can open multiple
    # same-id rows even at ``pyramiding = 1``).
    # NATIVE = the exchange routes the multi-row reduction as a first-class
    # primitive (placeholder; no current broker delivers this).
    # SOFTWARE = the plugin delivers it without a single native call — the
    # engine drives one delta close against the summed parent and the
    # exchange reduces the rows itself (e.g. Capital.com: server-side FIFO
    # reduction, no client-side per-``dealId`` routing — §9 #13).
    # UNSUPPORTED = the validator rejects ``pyramiding > 1`` /
    # ``strategy.order()`` scripts that need partial-qty bracket support,
    # rather than silently routing against just the latest row's quantity.
    partial_qty_bracket_exit_pyramiding: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # === OCA cancel groups ===
    # NATIVE = the exchange tracks the OCA group and cancels siblings on
    # fill (Bybit bracket, OKX algo orders). The sync engine SUPPRESSES its
    # cascade-cancel logic — exchange is authoritative.
    # SOFTWARE = the engine emits CancelIntent dispatches itself when a
    # leg fills (the default for the vast majority of exchanges, including
    # Capital.com — its position-attribute bracket is a separate capability
    # under ``tp_sl_bracket``, not OCA).
    # UNSUPPORTED = the plugin cannot deliver OCA-cancel semantics at all
    # — scripts using ``oca_type='cancel'`` are rejected at startup.
    oca_cancel: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # === Order management ===
    # NATIVE = the exchange amends every parameter (price, size, SL/TP).
    # PARTIAL_NATIVE = some axes are amendable, others (commonly ``size``)
    # require cancel+recreate (Capital.com is exactly this case — level /
    # SL / TP fields amend in-place, ``size`` does not).
    # SOFTWARE = no in-place amend; plugin always cancel+recreate.
    amend_order: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # NATIVE = single batch call (e.g. Binance ``DELETE /openOrders``).
    # SOFTWARE = plugin iterates per-id cancel under the hood.
    cancel_all: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # NATIVE = exchange honours an explicit reduce-only flag on the order.
    # SOFTWARE = upheld via netting / one-way mode (plugin maps an
    # opposite-side order onto the existing position so it cannot flip).
    # UNSUPPORTED = scripts using ``strategy.exit`` / ``strategy.close`` are
    # rejected at startup.
    # The engine relies on it: an exit-leg fill never opens or grows venue
    # exposure, so one that would not reduce the book is settled against
    # ``get_position()`` instead of booked (see ``is_non_reducing_exit``).
    reduce_only: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # === Streaming & position ===
    # NATIVE = a real WebSocket order channel.
    # SOFTWARE = plugin emulates the stream by polling REST endpoints and
    # diffing snapshots (Capital.com ``GET /workingorders`` +
    # ``GET /positions`` cadence).
    watch_orders: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # NATIVE = a single REST/WS read returns the position state.
    # SOFTWARE = plugin reconstructs by aggregating fills locally.
    # The distinction is mostly informational — both deliver the same
    # contract.
    fetch_position: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # === Idempotency ===
    # NATIVE = the exchange accepts a client-supplied order id, echoes it
    # back on subsequent reads, AND rejects duplicate submissions of the
    # same id (Binance/Bybit/OKX). The sync engine and recovery path can
    # rely on the exchange to dedup retries after a timeout / restart.
    # PARTIAL_NATIVE = the exchange echoes the client id but does NOT dedup
    # duplicates; the plugin must dedup client-side before each dispatch
    # (Interactive Brokers, Deribit).
    # SOFTWARE = the exchange generates the id (Capital.com server-side
    # ``dealReference``); the plugin dedups in its own SQLite store using
    # :attr:`DispatchEnvelope.client_order_id` as the local key.
    # Restart-safe recovery still works, just without exchange-side
    # enforcement.
    # UNSUPPORTED = neither echo nor dedup — restart/timeout retries are
    # unsafe; live scripts are rejected at startup.
    idempotency: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # === Short selling ===
    # NATIVE = the venue holds a signed position natively (margin / futures /
    # CFD — selling more than the current long flips the book short).
    # SOFTWARE = the plugin delivers short exposure through its own borrow /
    # margin mechanism while the venue itself is spot-settled (placeholder;
    # no current broker delivers this).
    # UNSUPPORTED = the venue cannot hold a negative base position (spot).
    # Scripts whose detected requirements include ``may_go_short`` are
    # rejected at startup, and the sync engine arms its projected-position
    # runtime gate: any dispatch that would take the aggregate signed
    # position below zero halts the engine (graceful stop, never a silent
    # skip). Mutually exclusive with a declared spot inventory port — the
    # spot ledger models long-only exposure.
    short_selling: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # === Sized leg bracket (one-way emulation) ===
    # Read only for a plugin that exposes a ``position_port``: can the
    # protective bracket of ONE leg (``PositionPort.amend_bracket``) be limited
    # to a quantity below the size of the venue position it is written on?
    # The core needs that for a leg an opposing leg partly offsets (a bracket
    # on the whole leg would flip the net position when it fires) and for a
    # leg whose venue position also holds exposure the run does not own
    # (``PositionLeg.venue_qty``).
    # NATIVE = ``amend_bracket`` honours a ``qty`` below the venue position
    # size: the protection it writes closes at most ``qty`` when it fires.
    # SOFTWARE / UNSUPPORTED = the venue bracket always covers the whole
    # position. The core then never writes a venue bracket on such a leg: its
    # software leg guard watches the price and closes exactly the protected
    # quantity with ``PositionPort.close_leg``. That protection lives only
    # while the bot runs. A plugin whose venue cannot size the bracket declares
    # SOFTWARE; the default UNSUPPORTED is handled the same way, so a port
    # that never declares the field is still safe.
    sized_leg_bracket: CapabilityLevel = CapabilityLevel.UNSUPPORTED

    # === Stop attached to the entry order ===
    # Can a MARKET entry carry the script's stop loss itself
    # (:attr:`EntryIntent.attached_stop`), so that the position is protected
    # from its fill on instead of from the exit's own write?
    # NATIVE = the stop belongs to the position this entry opens and to
    # nothing else (one venue position per entry): every market entry may
    # carry one.
    # PARTIAL_NATIVE = the venue keeps one stop for the whole position, so an
    # add would move the stop of what is already held: only an entry that
    # opens a position from flat, with no other entry under way, carries one.
    # SOFTWARE / UNSUPPORTED = the core never attaches a stop.
    # A plugin that declares it journals the stop with the entry row before the
    # send (``create_entry_order_row(attached_stop=...)``), tells its
    # protection guard about it, implements
    # ``BrokerPlugin.clear_attached_stop`` and reports a refusal the stop
    # caused with ``ExchangeOrderRejectedError(attached_stop_refused=True)``.
    market_entry_stop: CapabilityLevel = CapabilityLevel.UNSUPPORTED


# === Pine Script intents ===

@dataclass(frozen=True)
class AttachedStop:
    """The stop loss an entry order carries until the script's exit replaces it.

    :ivar exit_id: The ``strategy.exit`` id the stop was taken from; a fire of
        the stop is booked as that exit.
    :ivar level: The stop price.
    :ivar reference: The price the entry was expected to fill at when the stop
        was chosen.
    :ivar distance: The distance from the fill price, when the script gave the
        stop in ticks (``loss=``); ``None`` when it gave a price. A venue that
        measures the stop from the fill keeps the distance exactly; one that
        takes a price gets ``level``.
    """
    exit_id: str
    level: float
    reference: float
    distance: float | None = None


@dataclass(frozen=True)
class EntryIntent:
    """What the script wants: open or add to a position."""
    pine_id: str  # strategy.entry(id=...) or strategy.order(id=...)
    symbol: str
    side: str  # "buy" | "sell"
    qty: float
    order_type: OrderType
    limit: float | None = None  # Limit price
    stop: float | None = None  # Trigger/activation price
    oca_name: str | None = None  # OCA group name (strategy.entry/order oca_name param)
    oca_type: str | None = None  # "reduce" | "cancel" | "none" (strategy.oca.*)
    comment: str | None = None
    alert_message: str | None = None
    is_strategy_order: bool = False  # True if from strategy.order() (no pyramiding limit)
    # ``True`` only on an order the engine sends for an entry whose trigger
    # fired: the LIMIT of a software stop-limit whose stop triggered (see
    # :class:`~pynecore.core.broker.software_stop_limit_engine.SoftwareStopLimitEngine`),
    # or the MARKET of a single-level entry the venue refused as already
    # crossed. The plugin uses it to pick
    # :data:`~pynecore.core.broker.idempotency.KIND_ENTRY_TRIGGERED` — a
    # client-order-id distinct from the entry's own
    # :data:`~pynecore.core.broker.idempotency.KIND_ENTRY` — so the two never
    # share an idempotency key. The engine sends it with the quantity of the
    # resting order it stands for, so the market stop-and-reverse fold and the
    # opposite-entry wait stay out. ``compare=False`` keeps it out of the diff
    # equality: it is a dispatch route selector derived by the engine, not
    # Pine-level state the diff needs to sync.
    triggered_entry: bool = field(default=False, compare=False)
    # ``True`` when the Pine ``Order`` behind this intent re-placed an unfilled
    # same-bar entry under the same id. TradingView modifies the standing order
    # with the RAW quantity — the reversal flip the replaced order carried is not
    # computed again — so the MARKET stop-and-reverse fold in
    # :meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine._dispatch_new`
    # must be skipped for it, exactly as ``strategy.entry`` skips it in the
    # simulator. ``compare=False`` for the same reason as above: it is a dispatch
    # route selector, and letting it flip the diff would re-dispatch an entry the
    # broker already holds.
    skip_flip: bool = field(default=False, compare=False)
    # The part of ``qty`` that closes the opposite position (a price-based
    # stop-and-reverse: ``strategy.entry`` adds the position it reads at
    # creation, ``Order.flip_extra``). The rest of ``qty`` opens the entry's
    # side. A dispatch the engine held back until the book was true sizes this
    # part from the position at dispatch instead
    # (:meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine._resize_waited_dispatch`).
    # ``compare=False``: ``qty`` already carries it.
    flip_qty: float = field(default=0.0, compare=False)
    # The stop loss to send on the entry order itself, chosen by the sync engine
    # at the moment of the send (:func:`~pynecore.core.broker.attached_stop.choose_attached_stop`)
    # and only for a plugin that declares
    # :attr:`ExchangeCapabilities.market_entry_stop`. ``compare=False``: the
    # script's exit is the state the diff syncs, this is a stand-in for it.
    attached_stop: AttachedStop | None = field(default=None, compare=False)

    @property
    def intent_key(self) -> str:
        """Stable diff key for the sync engine."""
        return self.pine_id

    def __str__(self) -> str:
        parts = [
            f"ENTRY {self.side.upper()} id={self.pine_id!r}",
            f"qty={self.qty}",
            f"type={self.order_type.value}",
        ]
        if self.limit is not None:
            parts.append(f"limit={self.limit}")
        if self.stop is not None:
            parts.append(f"stop={self.stop}")
        return " ".join(parts)


@dataclass(frozen=True)
class ExitIntent:
    """What the script wants: reduce/close a position via TP/SL bracket."""
    pine_id: str  # strategy.exit(id=...)
    from_entry: str  # strategy.exit(from_entry=...)
    symbol: str
    side: str  # Exit side ("sell" for long TP/SL, "buy" for short TP/SL)
    qty: float
    tp_price: float | None = None  # Take-profit limit price
    sl_price: float | None = None  # Stop-loss trigger price
    trail_price: float | None = None  # Trailing stop activation price
    trail_offset: float | None = None  # Trailing stop offset (price units)
    # Raw tick values — used when exit is against a pending (unfilled) entry,
    # so absolute prices cannot be calculated yet. The Order Sync Engine
    # converts these to tp_price/sl_price after the entry fills.
    profit_ticks: float | None = None
    loss_ticks: float | None = None
    trail_points_ticks: float | None = None
    oca_name: str | None = None  # OCA group name (auto: __exit_{id}_{from_entry}_oca__)
    oca_type: str | None = None  # "reduce" | "cancel" | "none" (default: reduce for exits)
    comment: str | None = None
    comment_profit: str | None = None
    comment_loss: str | None = None
    comment_trailing: str | None = None
    alert_message: str | None = None
    # One-way Pine semantics: every strategy.exit is reduce-only by definition.
    # A manual position close while the exit is pending must not flip the
    # book back to the other side. The plugin must pass this to the exchange
    # (Binance/Bybit/OKX ``reduceOnly``, Capital.com force-close, etc.).
    # ``False`` is rejected at construction — a future ``HedgeBrokerPlugin``
    # subclass will introduce a separate hedge-aware intent rather than flip
    # this flag.
    reduce_only: bool = True
    # ``True`` when the script asked for a TP/SL/trailing bracket on a
    # *fraction* of the parent entry's declared quantity
    # (``strategy.exit(qty=N, from_entry='L', tp=...)`` with ``N`` strictly
    # less than the declared total under ``'L'``). The intent builder
    # fills this from ``position.entry_orders[from_entry].size`` — the
    # script's declaration, not the broker's actual fill — falling back
    # to the ``open_trades`` aggregate when the entry Order has been
    # cancelled / cleared. The order sync engine dispatches on this flag
    # together with ``caps.partial_qty_bracket_exit`` to pick between the
    # native bracket path (NATIVE) and the engine-side trigger state
    # machine (SOFTWARE). A bracket on the whole row keeps this ``False``
    # and falls back to the existing full-row path.
    #
    # ``compare=False`` deliberately excludes the flag from
    # :meth:`__eq__` / :meth:`__hash__`: it is a *route selector* derived
    # from the intent, not state that needs to be diff-synced to the
    # broker. The sync engine caps a whole-row exit's qty at the held
    # exposure (``OrderSyncEngine._whole_row_exit_qty``), so the same Pine
    # exit can reach the diff at different quantities as the parent fills;
    # including the derived flag in equality would let a re-derivation
    # flip it and trigger a spurious second ``modify_exit`` dispatch even though
    # nothing the broker needs to know has changed.
    is_partial_qty_bracket: bool = field(default=False, compare=False)

    def __post_init__(self) -> None:
        if not self.reduce_only:
            raise ValueError(
                "ExitIntent.reduce_only must be True — one-way Pine semantics. "
                "Hedge-mode intents belong on a future HedgeBrokerPlugin subclass."
            )

    @property
    def intent_key(self) -> str:
        """
        Stable diff key for the sync engine.

        Cannot be just pine_id — strategy.exit(id="TP") can create separate
        exit orders for different from_entry values (e.g. "Long" and "Short").
        The (pine_id, from_entry) tuple is the unique key.
        """
        return f"{self.pine_id}{INTENT_KEY_SEP}{self.from_entry}"

    @property
    def has_unresolved_ticks(self) -> bool:
        """True if tick-based prices need entry fill price to resolve."""
        return (self.profit_ticks is not None or self.loss_ticks is not None
                or self.trail_points_ticks is not None)

    def __str__(self) -> str:
        parts = [
            f"EXIT id={self.pine_id!r}",
            f"from={self.from_entry!r}",
            f"qty={self.qty}",
        ]
        if self.tp_price is not None:
            parts.append(f"tp={self.tp_price}")
        if self.sl_price is not None:
            parts.append(f"sl={self.sl_price}")
        if self.trail_price is not None or self.trail_offset is not None:
            parts.append(f"trail={self.trail_price}/{self.trail_offset}")
        return " ".join(parts)


@dataclass(frozen=True)
class CloseIntent:
    """
    What the script wants: close position with market order.

    The ``immediately`` flag mirrors TradingView backtest semantics: without
    it, a close waits for the next bar's open. With ``calc_on_every_tick``
    a non-immediate close can delay execution by an entire bar in live
    trading, which is why the flag exists.
    """
    pine_id: str  # strategy.close(id=...) or strategy.close_all()
    symbol: str
    side: str  # "sell" to close long, "buy" to close short
    qty: float
    immediately: bool = False
    comment: str | None = None
    alert_message: str | None = None
    # Same invariant as :attr:`ExitIntent.reduce_only` — a close can never
    # flip the book to the other side in one-way Pine mode.
    reduce_only: bool = True
    # Engine-owned routing provenance. ``None`` means a script close;
    # synthetic close producers set this explicitly so broker plugins never
    # infer authority from a Pine-controlled string prefix.
    synthetic_kind: str | None = None
    target_entry_id: str | None = None
    target_position_coid: str | None = None
    target_exchange_id: str | None = None
    # A close of one hedge leg — a defensive close (the leg the venue refused
    # to protect) or a fired software leg guard (``leg_guard``): the one-way
    # emulator reduces this leg and no other, so a leg that already closed or
    # shrank never makes it liquidate a sibling leg.
    target_leg_id: str | None = None

    def __post_init__(self) -> None:
        if not self.reduce_only:
            raise ValueError(
                "CloseIntent.reduce_only must be True — one-way Pine semantics."
            )
        if self.synthetic_kind is None:
            if (self.target_entry_id is not None
                    or self.target_position_coid is not None
                    or self.target_exchange_id is not None
                    or self.target_leg_id is not None):
                raise ValueError(
                    "CloseIntent synthetic targets require synthetic_kind."
                )
            return
        if self.synthetic_kind not in {
            'partial_trigger', 'marketable_exit', 'defensive_close',
            'reversal_close', 'leg_guard', 'held_execution_close',
        }:
            raise ValueError(
                f"CloseIntent.synthetic_kind is invalid: {self.synthetic_kind!r}"
            )
        if self.synthetic_kind == 'held_execution_close':
            # The close the engine sends when an entry's execution evidence
            # never arrived and the strategy asked to close or reverse the
            # exposure it covers. ``qty`` is the venue position the engine
            # read right before, which includes an execution the book does
            # not hold, so the close is sized against the VENUE, not the
            # journal: a plugin reduces the symbol's venue position by
            # ``qty`` in a form that cannot open opposite exposure (a native
            # reduce-only order, a close of the venue position by its own
            # quantity), even where no journal row owns that execution.
            # Symbol-wide, no targets. A netting plugin opts in with
            # ``BrokerPlugin.supports_held_execution_close``; on a hedging
            # account the core's one-way emulator closes the venue legs.
            if (self.target_entry_id is not None
                    or self.target_position_coid is not None
                    or self.target_exchange_id is not None
                    or self.target_leg_id is not None):
                raise ValueError(
                    "CloseIntent held_execution_close is symbol-wide and takes no targets."
                )
            return
        if self.synthetic_kind == 'reversal_close':
            # The close leg of a MARKET stop-and-reverse consumes the WHOLE
            # symbol position (every Pine entry id, pyramids included), so
            # it is symbol-wide by design and takes no targets. Plugins must
            # dispatch it in a form that cannot open opposite exposure — a
            # targeted position close or an exchange-native reduce-only
            # order — because the engine deliberately does NOT wait for the
            # old position's protective legs to confirm-cancel first.
            if (self.target_entry_id is not None
                    or self.target_position_coid is not None
                    or self.target_exchange_id is not None
                    or self.target_leg_id is not None):
                raise ValueError(
                    "CloseIntent reversal_close is symbol-wide and takes no targets."
                )
            return
        if self.synthetic_kind == 'leg_guard':
            # A fired software leg guard closes the protected quantity of ONE
            # leg. The fill settles ``target_entry_id`` when every exit that
            # owned the leg protects the same entry, and walks the book
            # unbound otherwise.
            if (not self.target_leg_id
                    or self.target_position_coid is not None
                    or self.target_exchange_id is not None):
                raise ValueError(
                    "CloseIntent leg_guard requires target_leg_id and takes no "
                    "position COID or exchange id."
                )
            return
        if self.synthetic_kind in {'partial_trigger', 'marketable_exit'}:
            if (not self.target_entry_id
                    or self.target_position_coid is not None
                    or self.target_exchange_id is not None
                    or self.target_leg_id is not None):
                raise ValueError(
                    f"CloseIntent {self.synthetic_kind} requires target_entry_id only."
                )
        elif (not self.target_position_coid
              or self.target_entry_id is not None):
            raise ValueError(
                "CloseIntent defensive_close requires position COID and no entry target."
            )

    @property
    def intent_key(self) -> str:
        return self.pine_id

    def __str__(self) -> str:
        return (
            f"CLOSE id={self.pine_id!r} side={self.side} qty={self.qty}"
        )


@dataclass(frozen=True)
class CancelIntent:
    """
    What the script wants: cancel a pending order.

    ``strategy.cancel(id)`` cancels ALL orders matching that id. For exits
    this means every (pine_id, from_entry) pair with that pine_id. The
    Order Sync Engine resolves the affected intent_keys and may send
    multiple CancelIntents (one per from_entry), or a single one with
    ``from_entry=None`` meaning "cancel all exits with this pine_id".
    """
    pine_id: str
    symbol: str
    from_entry: str | None = None

    @property
    def intent_key(self) -> str:
        if self.from_entry is not None:
            return f"{self.pine_id}{INTENT_KEY_SEP}{self.from_entry}"
        return self.pine_id

    def __str__(self) -> str:
        tail = f" from={self.from_entry!r}" if self.from_entry else ""
        return f"CANCEL id={self.pine_id!r}{tail}"


# === Recovery contracts ===

@dataclass(frozen=True)
class BracketAttachRejectContext:
    """Recovery context for a bracket attach reject after a parent fill.

    Built by the sync engine when a plugin raises
    :class:`~pynecore.core.broker.exceptions.BracketAttachAfterFillRejectedError`
    and threaded into
    :meth:`~pynecore.core.plugin.broker.BrokerPlugin.get_residual_orders_after_bracket_attach_reject`
    so the plugin can enumerate any broker-side orders the engine must
    cancel as part of defensive recovery.

    Separation of concerns: the exception carries transport + debug info
    (chained cause, message), this context carries the recovery contract
    (what the engine needs to settle the defensive close and rebuild
    state on restart). Frozen + hashable so it can live inside a
    :class:`PendingDefensiveClose` marker that is persisted across
    restarts via the BrokerStore extras column.

    :ivar intent_key: Diff key of the original (rejected) intent — used
        to correlate the defensive close with its trigger in the audit log.
    :ivar position_coid: Client-order-id of the unprotected open position
        (the parent ENTRY row in BrokerStore). Universal recovery key
        across plugins.
    :ivar position_side: Side of the OPEN position (``"buy"`` for long,
        ``"sell"`` for short). The defensive close picks the opposite.
    :ivar qty: Quantity of the unprotected position the close must
        flatten.
    :ivar symbol: Trading symbol of the unprotected position.
    :ivar position_deal_id: Exchange-side identifier of the unprotected
        position when the plugin can supply one. Broker-specific
        (Capital.com deal id, IB permId, Bybit orderId, ...); recovery
        logic must not rely on it for correctness — use ``position_coid``
        for cross-broker lookups.
    :ivar from_entry: Pine ``strategy.entry`` id when the rejected
        bracket originated from a ``strategy.exit``. Populated by
        :meth:`from_exception` from the exception or — as a fallback —
        from the triggering intent.
    :ivar exit_id: Pine ``strategy.exit`` id when applicable.
    :ivar filled_qty: Quantity already filled on the parent at the time
        of the reject. ``None`` falls back to ``qty`` (conservative).
    :ivar error_code: Plugin-supplied exchange-side error code, if any.
    :ivar error_message: Plugin-supplied exchange-side error message.
    :ivar position_leg_qty: Open size of the venue leg ``position_deal_id``
        names (:attr:`PositionLeg.qty` summed over the rows carrying that
        :attr:`PositionLeg.leg_id`), read by the engine before the defensive
        close dispatches. The baseline the grace probe measures that leg's
        reduction against; ``None`` when the plugin has no
        :class:`~pynecore.core.plugin.broker.PositionPort`, the context names
        no leg, or the read failed or did not list the leg. Held in memory
        only: :meth:`to_dict` leaves it out, so a context rebuilt by
        :meth:`from_dict` after a restart has none, since nothing durable
        could tell whether the book has moved past it.
    """
    intent_key: str
    position_coid: str
    position_side: str
    qty: float
    symbol: str
    position_deal_id: str | None = None
    from_entry: str | None = None
    exit_id: str | None = None
    filled_qty: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    position_leg_qty: float | None = None

    @classmethod
    def from_exception(
            cls,
            e: 'BracketAttachAfterFillRejectedError',
            intent: 'EntryIntent | ExitIntent | CloseIntent | CancelIntent',
    ) -> 'BracketAttachRejectContext':
        """Build a context from a raised exception + its triggering intent.

        ``from_entry`` is taken from the exception when present;
        otherwise it falls back to ``intent.from_entry`` for an
        :class:`ExitIntent` or ``intent.pine_id`` for an
        :class:`EntryIntent`. The optional plugin-supplied fields are
        read via :func:`getattr` so plugins can adopt them at their own
        pace without breaking the contract.
        """
        from_entry = e.from_entry
        if from_entry is None:
            if isinstance(intent, ExitIntent):
                from_entry = intent.from_entry
            elif isinstance(intent, EntryIntent):
                from_entry = intent.pine_id
        return cls(
            intent_key=intent.intent_key,
            position_coid=e.position_coid,
            position_side=e.position_side,
            qty=e.qty,
            symbol=e.symbol,
            position_deal_id=e.position_deal_id,
            from_entry=from_entry,
            exit_id=getattr(e, 'exit_id', None),
            filled_qty=getattr(e, 'filled_qty', None),
            error_code=getattr(e, 'error_code', None),
            error_message=getattr(e, 'error_message', None),
        )

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dict for BrokerStore extras."""
        return {
            'intent_key': self.intent_key,
            'position_coid': self.position_coid,
            'position_side': self.position_side,
            'qty': self.qty,
            'symbol': self.symbol,
            'position_deal_id': self.position_deal_id,
            'from_entry': self.from_entry,
            'exit_id': self.exit_id,
            'filled_qty': self.filled_qty,
            'error_code': self.error_code,
            'error_message': self.error_message,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'BracketAttachRejectContext':
        """Rebuild from a previously serialized ``to_dict`` payload.

        Raises :class:`ValueError` if required fields are missing or
        not of the expected primitive type — callers (startup replay)
        catch this and log+skip the malformed extras row instead of
        crashing the engine.
        """
        if not isinstance(data, dict):
            raise ValueError(
                f"BracketAttachRejectContext payload must be a dict, "
                f"got {type(data).__name__}"
            )
        try:
            intent_key = data['intent_key']
            position_coid = data['position_coid']
            position_side = data['position_side']
            qty = data['qty']
            symbol = data['symbol']
        except KeyError as exc:
            raise ValueError(
                f"BracketAttachRejectContext payload missing required "
                f"field {exc.args[0]!r}: {data!r}"
            ) from exc
        if not (isinstance(intent_key, str) and isinstance(position_coid, str)
                and isinstance(position_side, str) and isinstance(symbol, str)):
            raise ValueError(
                f"BracketAttachRejectContext required string fields have "
                f"wrong type: {data!r}"
            )
        if not isinstance(qty, (int, float)):
            raise ValueError(
                f"BracketAttachRejectContext.qty must be numeric: {data!r}"
            )
        filled_qty_raw = data.get('filled_qty')
        if filled_qty_raw is not None and not isinstance(filled_qty_raw, (int, float)):
            raise ValueError(
                f"BracketAttachRejectContext.filled_qty must be numeric or "
                f"None: {data!r}"
            )
        return cls(
            intent_key=intent_key,
            position_coid=position_coid,
            position_side=position_side,
            qty=float(qty),
            symbol=symbol,
            position_deal_id=data.get('position_deal_id'),
            from_entry=data.get('from_entry'),
            exit_id=data.get('exit_id'),
            filled_qty=(
                float(filled_qty_raw)
                if filled_qty_raw is not None else None
            ),
            error_code=data.get('error_code'),
            error_message=data.get('error_message'),
        )


@dataclass(frozen=True)
class PendingDefensiveClose:
    """Engine-side marker for an in-flight defensive close.

    Set by :meth:`OrderSyncEngine._handle_bracket_attach_after_fill_reject`
    BEFORE the defensive close dispatches; cleared by the engine's FILL
    handler when the close lands. While the marker lives, the entry
    intent stays in ``_active_intents`` so a same-bar
    :meth:`OrderSyncEngine.reconcile` cannot mistakenly classify the
    flat broker snapshot as an external flatten — see the
    ``defensive-close-pending-lifecycle`` design doc.

    Persisted to the parent entry's BrokerStore row under
    ``extras['defensive_close_pending']`` so a process restart between
    dispatch and FILL can replay the marker; the engine's startup
    replay then either drops the marker (FILL already recorded) or
    re-arms residual cancel handling.

    :ivar entry_id: Pine entry id this marker belongs to.
    :ivar close_intent_key: Diff key of the synthetic defensive close.
    :ivar close_order_ref: Broker-side order ref of the close, when the
        plugin returned one. ``None`` if dispatch ran but the plugin did
        not surface a ref (e.g. position-attached close on Capital.com).
    :ivar close_client_order_id: Canonical ``client_order_id`` of the
        synthetic close dispatch (derived from the close envelope). Set
        as soon as the dispatch is parked or returns — used to match the
        eventual FILL via :attr:`OrderEvent.order.client_order_id` when
        ``pine_id`` is absent and the parked order never appeared in
        :meth:`~pynecore.core.plugin.broker.BrokerPlugin.get_open_orders`
        (so :meth:`OrderSyncEngine._maybe_attach_defensive_close_ref`
        never backfilled :attr:`close_order_ref`). Also used to drop the
        parked pending row from
        :attr:`OrderSyncEngine._pending_verification` (and the persisted
        ``record_park`` row) once the close settles.
    :ivar pending_since: ``time.time()`` at marker creation. Drives the
        :meth:`OrderSyncEngine.reconcile` stale-pending grace check.
    :ivar reject_context: Frozen snapshot of the
        :class:`BracketAttachRejectContext` that produced the close —
        used by startup replay to re-derive residual orders without
        rebuilding the exception.
    :ivar residual_cleanup_pending: ``True`` when the dispatch-time
        residual-cancel call hit a transient
        :class:`~pynecore.core.broker.exceptions.ExchangeConnectionError` /
        :class:`~pynecore.core.broker.exceptions.OrderDispositionUnknownError` and could not finish
        cancelling parent/TP/SL/partial-remainder orders. The next
        :meth:`OrderSyncEngine.reconcile` replays
        :meth:`OrderSyncEngine._cancel_bracket_reject_residuals` so the
        residuals do not stay live until the FILL eventually arrives;
        cleared once the retry finishes (or on FILL-time settlement,
        whichever happens first).
    :ivar fill_observed: ``True`` once
        :meth:`OrderSyncEngine._route_defensive_close_fill` has matched
        the defensive-close FILL event (and seeded the in-memory
        duplicate-fill caches) but the final residual-cancel + audit
        sequence has not yet completed. Persisted so that a crash in
        the post-FILL settlement window does NOT lose the only record
        that the close already filled — startup replay re-seeds the
        duplicate-fill caches and routes the marker through the
        FILL-side branch of
        :meth:`OrderSyncEngine._retry_residual_cleanup_after_transient_fill`
        rather than waiting for a FILL that will never re-arrive.
    :ivar partial_filled_qty: Cumulative ``fill_qty`` already applied
        to :attr:`OrderSyncEngine._position.size` by no-FIFO
        defensive-close ``partial`` events. Set to zero on marker
        creation; accumulates as partials arrive. Used by the terminal
        ``filled`` event's missing/zero ``fill_qty`` fallback to derive
        the remaining close qty (``reject_context.qty -
        partial_filled_qty``) instead of re-applying the full marker
        qty (which would double-subtract the partial slices already
        accounted for).
    :ivar unapplied_partial_qty: Cumulative ``fill_qty`` from no-FIFO
        defensive-close events that the engine could NOT apply to
        :attr:`OrderSyncEngine._position.size` because the parent ENTRY
        fill had not yet arrived (``_position.size == 0.0``) — every
        ``partial``, plus the terminal event of a leg that leaves a
        fanned close INCOMPLETE (that parent is not neutralised, so its
        fill still has to be booked and reduced).
        Tracked separately from :attr:`partial_filled_qty` so
        the terminal computation does not believe the slice was
        already booked. When the parent ENTRY ``filled`` / ``partial``
        event finally routes through
        :meth:`OrderSyncEngine._route_event`, the engine subtracts the
        signed accumulated qty from :attr:`_position.size` and moves
        it onto :attr:`partial_filled_qty` so the terminal close FILL
        sees a consistent state. ``0.0`` on marker creation and after
        every drain.
    :ivar fill_exchange_order_id: Broker-side ``order.id`` of the
        actual FILL event observed by
        :meth:`OrderSyncEngine._route_defensive_close_fill`. Persisted
        alongside :attr:`fill_observed` so that startup replay can
        re-seed :attr:`OrderSyncEngine._settled_defensive_close_order_refs`
        with the fill id when the FILL arrived with an id different
        from :attr:`close_order_ref` (polled-orders fallback / broker
        rekey). Without persisting it, a delayed WS / polled-orders
        replay of the same FILL post-restart whose
        ``event.order.id`` differs from ``close_order_ref`` and does
        not echo ``close_client_order_id`` would slip past
        :meth:`OrderSyncEngine._is_duplicate_defensive_close_fill` and
        be re-applied to ``BrokerPosition``. ``None`` until the FILL
        is observed (or when the FILL event carried no ``order``).
    :ivar pre_close_position_size: Signed
        :attr:`OrderSyncEngine._position.size` captured at marker
        creation, before the defensive close dispatched. Used by
        startup replay to distinguish a broker snapshot that still
        reports the pre-close aggregate (close has not landed yet)
        from one that already reflects the close (close landed before
        crash but the FILL was not observed by the prior process —
        ``fill_observed`` would otherwise stay ``False``). Without it,
        the post-restart reconcile cannot safely adopt the broker's
        reduced-but-not-flat size into :attr:`_position.size` because
        the no-FIFO settle branch would treat the adopted size as
        pre-close and over-reduce when the delayed FILL routes.
        ``None`` only for markers persisted by an older schema; the
        replay path falls back to the conservative "skip adoption"
        behaviour in that case.
    :ivar spent_entry_ids: Snapshot of the entry ids whose bindings
        :meth:`~pynecore.core.broker.position.BrokerPosition.record_fill` spent
        for this defensive close, accumulated across every ``partial`` /
        terminal ``filled`` event of the close sequence. The close is bound to
        ``entry_id``, so it settles that entry's bindings first and only what
        they cannot absorb walks the rest of the book. The ``t == 'partial'``
        branch in :meth:`OrderSyncEngine._route_event` merges each partial's
        spent entries here, and
        :meth:`OrderSyncEngine._route_defensive_close_fill` merges the
        terminal slice on top BEFORE the residual-cancel attempt, so every
        entry the sequence spent is persisted, not only the terminal's.
        Persisted so that
        :meth:`OrderSyncEngine._retry_residual_cleanup_after_transient_fill`
        can run the same binding-keyed
        :meth:`OrderSyncEngine._cleanup_position_tracking` walk as the
        in-flight FILL path even when intervening
        :meth:`~pynecore.core.broker.position.BrokerPosition.record_fill` calls have
        overwritten the engine's per-fill snapshot. Empty when the FILL spent no
        binding (no-FIFO / degenerate path); the retry path falls back to
        ``marker.entry_id`` in that case.
    :ivar expected_close_qty: Total quantity the close was actually
        dispatched for when the one-way emulator fanned it across more
        than one hedge leg, in PINE units (``CloseFanResult`` reports it
        as ``dispatched_qty``; its ``legs`` volumes sit on the broker's
        integer grid and are not comparable with fill quantities) and
        already net of a broker-holds-less shortfall. Each leg is
        a separate broker order with its own terminal event, so the
        first leg FILL proves nothing about its siblings: while
        :attr:`applied_close_qty` is short of this value the marker
        stays armed (and the shared parent identities stay out of the
        settled-duplicate caches) so a sibling that is later rejected
        still escalates. ``None`` for a single-order close — the
        marker then settles on its one terminal FILL as before.
    :ivar applied_close_qty: Cumulative close quantity the broker has
        reported against this marker — the single authoritative counter
        for fan completion. Every booked slice is credited when it is
        observed: ``partial`` events (which carry a leg's intermediate
        segments), terminal ``filled`` events, and slices deferred on
        :attr:`unapplied_partial_qty` while the parent entry fill is
        still missing (the later drain does NOT credit them again). A
        slice the engine drops without booking anything (the
        ``record_fill`` gate of positive qty AND price on the FIFO path,
        a zero-qty event on the no-FIFO path) is NOT credited, so a short
        total keeps the marker armed.
    :ivar settled_leg_order_ids: Broker-side ``order.id`` of every fan
        leg whose FILL was already applied to this marker. Only
        populated for a fanned close (``expected_close_qty is not
        None``), where the shared parent identities must stay OUT of the
        settled-duplicate caches until the last leg lands — so the only
        durable per-leg dedup identity is the leg's own order id.
        Startup replay seeds
        :attr:`OrderSyncEngine._settled_defensive_close_order_refs` from
        this tuple for an incomplete fan, keeping a delayed WS /
        polled-orders replay of an already-applied leg out of
        :meth:`BrokerPosition.record_fill` while the remaining legs are
        still outstanding.
    :ivar expected_leg_count: Number of legs the fan actually dispatched
        (``len(CloseFanResult.legs)``), ``0`` for a single-order close.
        A second, quantity-independent completion signal for
        :attr:`expected_close_qty`: that value is the PINE-unit plan sum,
        while the broker executes the plan snapped to its own integer
        volume grid, so the fills can total slightly less than the plan
        (a floor-style quantizer drops the sub-grid remainder). The
        quantity check alone would then never be satisfied and the marker
        would stay armed to the stale grace even though every dispatched
        leg filled. Once :attr:`settled_leg_order_ids` reaches this count
        every dispatched leg has reported its terminal FILL, so the fan is
        complete regardless of the residual quantity difference.
    :ivar booked_leg_count: How many fan legs have reported a terminal
        event that actually BOOKED quantity against this marker. Compared
        with :attr:`expected_leg_count` by
        :meth:`OrderSyncEngine._is_defensive_close_fan_incomplete`. Legs
        whose terminal event carried no quantity are deliberately NOT
        counted: they say nothing about the outstanding sibling quantity
        the marker exists to protect.
    :ivar dropped_close_qty: Cumulative close quantity the broker reported
        but the engine could NOT book — a ``partial`` slice with positive
        ``fill_qty`` and a missing/zero ``fill_price``, which
        :meth:`BrokerPosition.record_fill` discards. Such a slice makes the
        local view short of the broker's real execution, and the leg-count
        completion signal cannot see it (every leg may still report
        terminally). While this is non-zero
        :meth:`OrderSyncEngine._is_defensive_close_fan_incomplete` therefore
        ignores :attr:`booked_leg_count` and falls back to the quantity
        signal, keeping the marker armed so the stale grace or the next
        reconcile escalates the divergence instead of silently retiring it.
        Only STILL-UNRESOLVED drops are counted: a corrected redelivery of
        the same execution subtracts its quantity again (see
        :attr:`dropped_fill_slices`).
    :ivar dropped_fill_slices: The still-unresolved drops behind
        :attr:`dropped_close_qty`, as ``(fill_id, qty)`` pairs. A dropped
        slice is NOT necessarily permanent: the engine deliberately keeps
        an unbookable fill's id out of
        :attr:`OrderSyncEngine._seen_fill_ids`
        (:meth:`OrderSyncEngine._is_duplicate_fill`) so the broker can
        redeliver the same execution with a corrected price, and that
        redelivery books the quantity after all. When it arrives, the
        matching pair is removed here and its quantity is subtracted from
        :attr:`dropped_close_qty`, re-arming the leg-count completion
        signal — without this the aggregate would stay positive forever
        and keep a fully settled off-grid fan armed to the stale grace.
        Slices dropped without a ``fill_id`` cannot be discharged (nothing
        identifies their redelivery) and are counted in the aggregate
        only, which stays conservative. The pairs also make the drop
        bookkeeping idempotent: a redelivered price-less slice with an
        already-recorded id is not counted twice.
    """
    entry_id: str
    close_intent_key: str
    close_order_ref: str | None
    pending_since: float
    reject_context: BracketAttachRejectContext
    close_client_order_id: str | None = None
    residual_cleanup_pending: bool = False
    fill_observed: bool = False
    partial_filled_qty: float = 0.0
    fill_exchange_order_id: str | None = None
    pre_close_position_size: float | None = None
    spent_entry_ids: tuple[str, ...] = ()
    unapplied_partial_qty: float = 0.0
    expected_close_qty: float | None = None
    applied_close_qty: float = 0.0
    settled_leg_order_ids: tuple[str, ...] = ()
    expected_leg_count: int = 0
    booked_leg_count: int = 0
    dropped_close_qty: float = 0.0
    dropped_fill_slices: tuple[tuple[str, float], ...] = ()

    def to_extras_dict(self) -> dict:
        """Serialize to a JSON-compatible dict for ``extras`` storage."""
        return {
            'entry_id': self.entry_id,
            'close_intent_key': self.close_intent_key,
            'close_order_ref': self.close_order_ref,
            'close_client_order_id': self.close_client_order_id,
            'pending_since': self.pending_since,
            'reject_context': self.reject_context.to_dict(),
            'residual_cleanup_pending': self.residual_cleanup_pending,
            'fill_observed': self.fill_observed,
            'partial_filled_qty': self.partial_filled_qty,
            'fill_exchange_order_id': self.fill_exchange_order_id,
            'pre_close_position_size': self.pre_close_position_size,
            'spent_entry_ids': list(self.spent_entry_ids),
            'unapplied_partial_qty': self.unapplied_partial_qty,
            'expected_close_qty': self.expected_close_qty,
            'applied_close_qty': self.applied_close_qty,
            'settled_leg_order_ids': list(self.settled_leg_order_ids),
            'expected_leg_count': self.expected_leg_count,
            'booked_leg_count': self.booked_leg_count,
            'dropped_close_qty': self.dropped_close_qty,
            'dropped_fill_slices': [
                [fill_id, qty] for fill_id, qty in self.dropped_fill_slices
            ],
        }

    @classmethod
    def from_extras_dict(cls, data: dict) -> 'PendingDefensiveClose':
        """Rebuild from a previously serialized ``to_extras_dict`` payload.

        Raises :class:`ValueError` on malformed input — the startup
        replay catches this and logs + skips the row.
        """
        if not isinstance(data, dict):
            raise ValueError(
                f"PendingDefensiveClose payload must be a dict, "
                f"got {type(data).__name__}"
            )
        try:
            entry_id = data['entry_id']
            close_intent_key = data['close_intent_key']
            pending_since = data['pending_since']
            ctx_payload = data['reject_context']
        except KeyError as exc:
            raise ValueError(
                f"PendingDefensiveClose payload missing required "
                f"field {exc.args[0]!r}: {data!r}"
            ) from exc
        if not (isinstance(entry_id, str) and isinstance(close_intent_key, str)):
            raise ValueError(
                f"PendingDefensiveClose required string fields have "
                f"wrong type: {data!r}"
            )
        if not isinstance(pending_since, (int, float)):
            raise ValueError(
                f"PendingDefensiveClose.pending_since must be numeric: "
                f"{data!r}"
            )
        close_order_ref = data.get('close_order_ref')
        if close_order_ref is not None and not isinstance(close_order_ref, str):
            raise ValueError(
                f"PendingDefensiveClose.close_order_ref must be str or "
                f"None: {data!r}"
            )
        close_client_order_id = data.get('close_client_order_id')
        if (close_client_order_id is not None
                and not isinstance(close_client_order_id, str)):
            raise ValueError(
                f"PendingDefensiveClose.close_client_order_id must be str "
                f"or None: {data!r}"
            )
        residual_cleanup_pending = bool(
            data.get('residual_cleanup_pending', False),
        )
        fill_observed = bool(data.get('fill_observed', False))
        partial_filled_qty_raw = data.get('partial_filled_qty', 0.0)
        if not isinstance(partial_filled_qty_raw, (int, float)):
            raise ValueError(
                f"PendingDefensiveClose.partial_filled_qty must be "
                f"numeric: {data!r}"
            )
        partial_filled_qty = float(partial_filled_qty_raw)
        if partial_filled_qty < 0.0:
            raise ValueError(
                f"PendingDefensiveClose.partial_filled_qty must be "
                f"non-negative: {data!r}"
            )
        fill_exchange_order_id = data.get('fill_exchange_order_id')
        if (fill_exchange_order_id is not None
                and not isinstance(fill_exchange_order_id, str)):
            raise ValueError(
                f"PendingDefensiveClose.fill_exchange_order_id must be "
                f"str or None: {data!r}"
            )
        pre_close_position_size_raw = data.get('pre_close_position_size')
        if pre_close_position_size_raw is None:
            pre_close_position_size: float | None = None
        elif isinstance(pre_close_position_size_raw, (int, float)):
            pre_close_position_size = float(pre_close_position_size_raw)
        else:
            raise ValueError(
                f"PendingDefensiveClose.pre_close_position_size must be "
                f"numeric or None: {data!r}"
            )
        spent_entry_ids_raw = data.get('spent_entry_ids', [])
        if not isinstance(spent_entry_ids_raw, (list, tuple)):
            raise ValueError(
                f"PendingDefensiveClose.spent_entry_ids must be "
                f"a list or tuple: {data!r}"
            )
        spent_entry_ids_list: list[str] = []
        for entry in spent_entry_ids_raw:
            if not isinstance(entry, str):
                raise ValueError(
                    f"PendingDefensiveClose.spent_entry_ids items "
                    f"must be strings: {data!r}"
                )
            spent_entry_ids_list.append(entry)
        unapplied_partial_qty_raw = data.get('unapplied_partial_qty', 0.0)
        if not isinstance(unapplied_partial_qty_raw, (int, float)):
            raise ValueError(
                f"PendingDefensiveClose.unapplied_partial_qty must be "
                f"numeric: {data!r}"
            )
        unapplied_partial_qty = float(unapplied_partial_qty_raw)
        if unapplied_partial_qty < 0.0:
            raise ValueError(
                f"PendingDefensiveClose.unapplied_partial_qty must be "
                f"non-negative: {data!r}"
            )
        expected_close_qty_raw = data.get('expected_close_qty')
        if expected_close_qty_raw is None:
            expected_close_qty: float | None = None
        elif isinstance(expected_close_qty_raw, (int, float)):
            expected_close_qty = float(expected_close_qty_raw)
            if expected_close_qty <= 0.0:
                raise ValueError(
                    f"PendingDefensiveClose.expected_close_qty must be "
                    f"positive or None: {data!r}"
                )
        else:
            raise ValueError(
                f"PendingDefensiveClose.expected_close_qty must be "
                f"numeric or None: {data!r}"
            )
        applied_close_qty_raw = data.get('applied_close_qty', 0.0)
        if not isinstance(applied_close_qty_raw, (int, float)):
            raise ValueError(
                f"PendingDefensiveClose.applied_close_qty must be "
                f"numeric: {data!r}"
            )
        applied_close_qty = float(applied_close_qty_raw)
        if applied_close_qty < 0.0:
            raise ValueError(
                f"PendingDefensiveClose.applied_close_qty must be "
                f"non-negative: {data!r}"
            )
        settled_leg_order_ids_raw = data.get('settled_leg_order_ids', [])
        if not isinstance(settled_leg_order_ids_raw, (list, tuple)):
            raise ValueError(
                f"PendingDefensiveClose.settled_leg_order_ids must be "
                f"a list or tuple: {data!r}"
            )
        settled_leg_order_ids_list: list[str] = []
        for leg_order_id in settled_leg_order_ids_raw:
            if not isinstance(leg_order_id, str):
                raise ValueError(
                    f"PendingDefensiveClose.settled_leg_order_ids items "
                    f"must be strings: {data!r}"
                )
            settled_leg_order_ids_list.append(leg_order_id)
        expected_leg_count_raw = data.get('expected_leg_count', 0)
        if isinstance(expected_leg_count_raw, bool) or not isinstance(
                expected_leg_count_raw, int,
        ):
            raise ValueError(
                f"PendingDefensiveClose.expected_leg_count must be "
                f"an int: {data!r}"
            )
        if expected_leg_count_raw < 0:
            raise ValueError(
                f"PendingDefensiveClose.expected_leg_count must be "
                f"non-negative: {data!r}"
            )
        booked_leg_count_raw = data.get('booked_leg_count', 0)
        if isinstance(booked_leg_count_raw, bool) or not isinstance(
                booked_leg_count_raw, int,
        ):
            raise ValueError(
                f"PendingDefensiveClose.booked_leg_count must be "
                f"an int: {data!r}"
            )
        if booked_leg_count_raw < 0:
            raise ValueError(
                f"PendingDefensiveClose.booked_leg_count must be "
                f"non-negative: {data!r}"
            )
        dropped_close_qty_raw = data.get('dropped_close_qty', 0.0)
        if not isinstance(dropped_close_qty_raw, (int, float)):
            raise ValueError(
                f"PendingDefensiveClose.dropped_close_qty must be "
                f"numeric: {data!r}"
            )
        dropped_close_qty = float(dropped_close_qty_raw)
        if dropped_close_qty < 0.0:
            raise ValueError(
                f"PendingDefensiveClose.dropped_close_qty must be "
                f"non-negative: {data!r}"
            )
        dropped_fill_slices_raw = data.get('dropped_fill_slices', [])
        if not isinstance(dropped_fill_slices_raw, (list, tuple)):
            raise ValueError(
                f"PendingDefensiveClose.dropped_fill_slices must be "
                f"a list or tuple: {data!r}"
            )
        dropped_fill_slices_list: list[tuple[str, float]] = []
        for slice_payload in dropped_fill_slices_raw:
            if (not isinstance(slice_payload, (list, tuple))
                    or len(slice_payload) != 2):
                raise ValueError(
                    f"PendingDefensiveClose.dropped_fill_slices items must "
                    f"be (fill_id, qty) pairs: {data!r}"
                )
            slice_fill_id, slice_qty = slice_payload
            if not isinstance(slice_fill_id, str):
                raise ValueError(
                    f"PendingDefensiveClose.dropped_fill_slices fill ids "
                    f"must be strings: {data!r}"
                )
            if isinstance(slice_qty, bool) or not isinstance(
                    slice_qty, (int, float),
            ):
                raise ValueError(
                    f"PendingDefensiveClose.dropped_fill_slices quantities "
                    f"must be numeric: {data!r}"
                )
            if slice_qty < 0.0:
                raise ValueError(
                    f"PendingDefensiveClose.dropped_fill_slices quantities "
                    f"must be non-negative: {data!r}"
                )
            dropped_fill_slices_list.append((slice_fill_id, float(slice_qty)))
        return cls(
            entry_id=entry_id,
            close_intent_key=close_intent_key,
            close_order_ref=close_order_ref,
            pending_since=float(pending_since),
            reject_context=BracketAttachRejectContext.from_dict(ctx_payload),
            close_client_order_id=close_client_order_id,
            residual_cleanup_pending=residual_cleanup_pending,
            fill_observed=fill_observed,
            partial_filled_qty=partial_filled_qty,
            fill_exchange_order_id=fill_exchange_order_id,
            pre_close_position_size=pre_close_position_size,
            spent_entry_ids=tuple(spent_entry_ids_list),
            unapplied_partial_qty=unapplied_partial_qty,
            expected_close_qty=expected_close_qty,
            applied_close_qty=applied_close_qty,
            settled_leg_order_ids=tuple(settled_leg_order_ids_list),
            expected_leg_count=expected_leg_count_raw,
            booked_leg_count=booked_leg_count_raw,
            dropped_close_qty=dropped_close_qty,
            dropped_fill_slices=tuple(dropped_fill_slices_list),
        )


# === Dispatch envelope ===

@dataclass(frozen=True)
class DispatchEnvelope:
    """Broker dispatch envelope — an intent plus idempotency metadata.

    The :class:`~pynecore.core.broker.sync_engine.OrderSyncEngine` wraps every
    intent in a fresh envelope before handing it to the
    :class:`~pynecore.core.plugin.broker.BrokerPlugin`. Plugins call
    :meth:`client_order_id` for each exchange order they place; the result is
    deterministic, so a retry or restart regenerates the same id and the exchange dedups
    the duplicate.

    :ivar intent: The Pine-level intent this dispatch carries.
    :ivar run_tag: 4-char base36 session tag (see
        :meth:`~pynecore.core.broker.run_identity.RunIdentity.make_run_tag`).
    :ivar bar_ts_ms: Bar open timestamp (ms since Unix epoch).
    :ivar retry_seq: Bumped by the recovery path only when a prior attempt is
        deliberately abandoned — defaults to ``0``.
    :ivar coid_max_len: The venue's client-id budget (the plugin's
        :attr:`~BrokerPlugin.client_order_id_max_len`).
        When the canonical id exceeds it, :meth:`client_order_id` emits the
        deterministic wire form instead (see
        :mod:`pynecore.core.broker.idempotency`). The default keeps the
        canonical id untouched.
    """
    intent: 'EntryIntent | ExitIntent | CloseIntent | CancelIntent'
    run_tag: str
    bar_ts_ms: int
    retry_seq: int = 0
    coid_max_len: int = CLIENT_ORDER_ID_MAX_LEN

    def client_order_id(self, kind: str) -> str:
        """Allocate the client-order-id for a given leg kind.

        Canonical form, shortened to the venue's wire form when
        :attr:`coid_max_len` demands it — deterministic either way.

        :param kind: One of the ``KIND_*`` constants from
            :mod:`pynecore.core.broker.idempotency`.
        """
        return encode_wire_client_order_id(
            build_client_order_id(
                run_tag=self.run_tag,
                pine_id=self._coid_identity(),
                bar_ts_ms=self.bar_ts_ms,
                kind=kind,
                retry_seq=self.retry_seq,
            ),
            self.coid_max_len,
        )

    def _coid_identity(self) -> str:
        """Return the identity string hashed into the client-order-id.

        For an :class:`EntryIntent` / :class:`CloseIntent` the Pine id alone
        uniquely identifies the dispatch. An :class:`ExitIntent` (and a
        per-entry :class:`CancelIntent`) shares one exit ``pine_id`` across
        every entry a global ``strategy.exit`` fans out to, so the id must
        also fold in ``from_entry`` — otherwise two distinct protective
        brackets on a pyramided position collapse onto the same
        deterministic coid, the venue dedups the second create, and half the
        position is left unprotected.
        """
        from_entry = getattr(self.intent, 'from_entry', None)
        if from_entry is not None:
            return f"{self.intent.pine_id}{INTENT_KEY_SEP}{from_entry}"
        return self.intent.pine_id


# === Compile-time detected script requirements ===

@dataclass
class ScriptRequirements:
    """Broker capabilities needed by this script. Detected via AST analysis."""
    market_orders: bool = False
    limit_orders: bool = False
    stop_orders: bool = False
    tp_sl_bracket: bool = False  # strategy.exit() with BOTH limit+stop or profit+loss
    trailing_stop: bool = False
    strategy_order: bool = False  # strategy.order() — no pyramiding limit
    # True if the script calls any of ``strategy.exit`` / ``strategy.close`` /
    # ``strategy.close_all``. Every such call requires the exchange to honour
    # reduce-only semantics — a manual position close otherwise lets the
    # still-pending exit flip the book the other way. The validator turns
    # this into a hard reject when ``caps.reduce_only=False``.
    exit_orders: bool = False
    # True if the script calls ``strategy.exit(qty=N, from_entry="L", ...)``
    # with ``N < total qty entered under "L"`` AND includes any bracket-leg
    # parameters (``limit=``/``stop=``/``profit=``/``loss=``/``trail_*=``).
    # The validator rejects the script at startup when
    # ``caps.partial_qty_bracket_exit=False`` — position-attribute bracket
    # exchanges (Capital.com) can only attach bracket to the whole row, not
    # a partial quantity, and silently covering the full qty would be a
    # safety violation.
    partial_qty_bracket_exit: bool = False
    # True if any ``strategy.entry`` / ``strategy.order`` call passes a
    # syntactically constant ``strategy.short`` direction (raw, ``lib.``-
    # normalized, or ``strategy.direction.short`` spelled out). The validator
    # rejects the script at startup when ``caps.short_selling`` is
    # UNSUPPORTED. A dynamic direction (variable, conditional expression)
    # cannot be proven at compile time and leaves the flag ``False`` — the
    # detection is advisory only; the sync engine's projected-position gate
    # is the authoritative runtime guard on short-incapable venues.
    may_go_short: bool = False


# === Interceptor (Order Sync Engine extension point) ===

# === Broker events (observability) =======================================

@dataclass
class BrokerEvent:
    """Base class for structured broker-side events.

    The plugin emits these via an injected callback so the runner can
    surface them in logs, metrics, and the user-facing event stream
    without the plugin coupling to any specific sink.
    """


@dataclass
class AuthenticationFailedEvent(BrokerEvent):
    """Emitted when the plugin's credentials are rejected by the exchange.

    ``reason`` is the short human-readable cause (``AuthenticationError.reason``);
    the runner surfaces the event to observability sinks and then performs a
    graceful stop — reconnect cannot gain access with wrong credentials.
    """
    reason: str


@dataclass
class BracketRegisteredEvent(BrokerEvent):
    pine_id: str
    from_entry: str
    tp_order_id: str | None
    sl_order_id: str | None


@dataclass
class LegPartialRepairedEvent(BrokerEvent):
    pine_id: str
    from_entry: str
    leg: str  # "tp" | "sl"
    generation: int
    old_qty: float
    new_qty: float


@dataclass
class LegRepairFailedEvent(BrokerEvent):
    pine_id: str
    from_entry: str
    leg: str  # "tp" | "sl"
    reason: str
    action_taken: str  # "degraded" | "retry" | ...


@dataclass
class BracketReconstructedEvent(BrokerEvent):
    pine_id: str
    from_entry: str
    source: str  # "open_orders" | "position_snapshot" | ...


@dataclass
class ProtectionDegradedEvent(BrokerEvent):
    """The bracket can no longer be maintained with OCA reduce semantics.

    ``reason`` is human-readable / diagnostic; ``policy_action`` names the
    manager's chosen follow-up (``"degraded"`` → bracket left in place but
    unsupervised; ``"terminal"`` → bracket closed out).
    """
    pine_id: str
    from_entry: str
    reason: str
    policy_action: str


@dataclass
class ProtectionRearmedUnverifiedEvent(BrokerEvent):
    """A missing stop was re-armed although nobody could say why it vanished.

    The stop-coverage guard re-arms a stop leg only when its disappearance is
    explained (the bot's own cancel, a venue-driven cancel, or a dispatch that
    never landed); a stop someone else removed quarantines the bot instead.
    When the venue never delivers a verdict — the cancel event was lost and the
    order history cannot be read — the guard waits for
    :data:`~pynecore.core.broker.sync_engine.STOP_FATE_VERDICT_CEILING_S` and
    then re-arms anyway, because a position left without its stop is the
    larger risk. The event is emitted when the guard commits to the re-arm:
    the exit's surviving legs are cancelled and the next sync dispatches its
    full bracket again. It tells the operator that the bot may be overriding a
    manual change.
    """
    intent_key: str
    from_entry: str
    reason: str


@dataclass
class UnattributedPositionChangeEvent(BrokerEvent):
    """The venue position shrank or vanished and no fill explains it.

    A manual close, a liquidation, an auto-deleverage, a stop-out or an own
    fill the venue never reported all look the same from the position alone,
    so the engine does not quarantine: it adopts the venue size into the book
    and reports the change loudly. A plugin that can tell a manual close apart
    reports it itself (:meth:`~pynecore.core.plugin.broker.BrokerPlugin.report_external_intervention`).

    :ivar symbol: The chart symbol.
    :ivar change: ``'flatten'`` (the venue is flat) or ``'reduce'``.
    :ivar book_size: Signed book size before the adoption.
    :ivar venue_size: Absolute venue size the book adopted.
    """
    symbol: str
    change: str
    book_size: float
    venue_size: float


@dataclass
class QuarantineEnteredEvent(BrokerEvent):
    """Emitted when the sync engine latches (or escalates) its quarantine.

    Quarantine stops trading without stopping the bot: the process stays a
    live observer of its open exposure. What it still does on the venue
    depends on ``kind`` (see :class:`QuarantineKind`). An
    ``ENTRY_BLOCK`` latch ends by itself once every cause it holds for is gone
    (:class:`QuarantineEndedEvent`); an ``EXTERNAL_INTERVENTION`` latch only by
    the operator's ``pyne broker resume <run_id> <quarantine_id>``.
    """
    reason: str
    intent_key: str | None = None
    context: dict | None = None
    quarantine_id: str = ''
    kind: QuarantineKind = QuarantineKind.ENTRY_BLOCK


@dataclass
class QuarantineResumedEvent(BrokerEvent):
    """Emitted when an operator resume request cleared the quarantine latch."""
    quarantine_id: str
    kind: QuarantineKind


@dataclass
class QuarantineEndedEvent(BrokerEvent):
    """Emitted when the bot ended an ``ENTRY_BLOCK`` quarantine by itself.

    Every cause the latch held for was resolved by the bot
    (:meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.end_quarantine_cause`);
    the process keeps running and dispatches entries again.
    """
    quarantine_id: str
    kind: QuarantineKind
    resolution: str


@dataclass
class NativeFailsafeStateTransitionEvent(BrokerEvent):
    """The §2.6.7 ``NativeStopState`` for ``parent_entry_dispatch_ref`` changed
    health state.

    Emitted on every ``healthy ↔ degrading ↔ degraded ↔ retired`` transition so
    observability sinks see the full lifecycle, not only terminal failures.
    """
    parent_entry_dispatch_ref: str
    symbol: str
    from_state: str  # 'healthy' | 'degrading' | 'degraded' | 'retired'
    to_state: str
    reason: str


@dataclass
class NativeFailsafeWithheldEvent(BrokerEvent):
    """The plugin started (``withheld=True``) or stopped withholding the
    native fail-safe stop of ``parent_entry_dispatch_ref`` on purpose.

    A withheld parent has no venue stop while its ``health`` may read
    ``healthy``: new entries on its symbol are blocked until the plugin's
    set no longer names it (see
    :meth:`~pynecore.core.broker.native_failsafe_manager.NativeFailsafeManager.set_withheld`).
    No quarantine: the plugin re-arms the stop by itself.
    """
    parent_entry_dispatch_ref: str
    symbol: str
    withheld: bool


@dataclass
class PartialBracketBlockedDegradedFailsafeEvent(BrokerEvent):
    """A new SOFTWARE partial-qty bracket dispatch was rejected because
    the parent's ``NativeStopState`` is ``degrading`` / ``degraded``.

    The engine still services *close* and *intermediate-leg* dispatches for the
    same parent — only *new* partial brackets are blocked while the broker-native
    fail-safe cannot be verified present.
    """
    parent_entry_dispatch_ref: str
    symbol: str
    pine_id: str
    from_entry: str
    health: str  # 'degrading' | 'degraded'


@dataclass
class EntryBlockedDegradedFailsafeEvent(BrokerEvent):
    """A new ``strategy.entry`` on a symbol that has at least one
    ``degrading`` / ``degraded`` ``NativeStopState``, or one whose stop the
    plugin withholds, was rejected (§2.6.7).

    The script's signal is dropped rather than queued — see
    :class:`EntrySkippedDueToDegradedFailsafeEvent` for the replay-policy
    consequence.
    """
    symbol: str
    pine_id: str
    health: str  # 'degrading' | 'degraded' | 'withheld'


@dataclass
class EntrySkippedDueToDegradedFailsafeEvent(BrokerEvent):
    """Drop-semantics counterpart of
    :class:`EntryBlockedDegradedFailsafeEvent`: the entry signal is NOT
    queued and will NOT be replayed when the failsafe recovers (§2.6.7).
    """
    symbol: str
    pine_id: str
    bar_ts_ms: int


@dataclass
class BrokerNativeFailsafeUnavailableEvent(BrokerEvent):
    """The native fail-safe stop on ``parent_entry_dispatch_ref`` has dropped
    to ``degraded`` — the PUT retry budget is exhausted or the stale window
    expired (§2.6). Until a user reset / ``set_risk`` arrives, the engine
    will not re-issue native bracket amends for this parent.
    """
    parent_entry_dispatch_ref: str
    symbol: str
    reason: str


@dataclass
class BrokerNativeFailsafeExternalEditEvent(BrokerEvent):
    """Snapshot diff detected ``actual_level != desired_level`` with no
    pending PUT in flight (§2.6.7). Owner flipped to ``unknown`` and the
    engine applies the plugin's ``on_unexpected_cancel`` policy: someone else
    moved the stop, so under ``stop`` the external-intervention quarantine
    leaves the venue as they set it.
    """
    parent_entry_dispatch_ref: str
    symbol: str
    desired_level: float | None
    actual_level: float | None


@dataclass
class BrokerNativeFailsafeFullCloseEvent(BrokerEvent):
    """The broker-native worst-SL stop on the parent fired and closed the
    full residual (§3.4 cascade). Every remaining engine-trigger partial
    leg under this parent is cascaded into ``cascaded_cancel_by_native_sl``
    (snapshot-driven, idempotent on ``dealId + generation``).
    """
    parent_entry_dispatch_ref: str
    symbol: str
    actual_level: float | None


class CancelDispositionOutcome(StrEnum):
    """Normalized outcome of a broker-side cancel attempt.

    Returned by :meth:`BrokerPlugin.execute_cancel_with_outcome` and used by
    the sync engine's ``reconcile()`` cancel-retry-loop to drive the
    cancel-tentative state machine forward. The six outcomes encode the
    only decision-relevant disposition categories — broker-specific status
    strings, HTTP codes, and exception types are normalized into these by
    each plugin's override.

    See the cancel-tentative state design dossier §2.6 for the resolution
    table that maps each outcome to a leg state transition.
    """
    # Broker explicitly confirmed the cancel landed (live order →
    # cancelled, no fill). Sync engine: confirm-cancel-tentative,
    # flip legs to ``aborted_parent_never_arrived``, drop mapping.
    CANCEL_CONFIRMED = 'cancel_confirmed'
    # Broker explicitly reported that the order had already filled
    # before / during the cancel attempt (race lost). Sync engine:
    # restore legs from ``cancel_tentative``, re-register parent.
    ALREADY_FILLED = 'already_filled'
    # Broker explicitly reported that the order can no longer be
    # cancelled (e.g., past its execution window) AND that no fill
    # occurred. Treated as ``CANCEL_CONFIRMED`` by the sync engine —
    # the disposition is unambiguous, only the wording differs.
    TOO_LATE_TO_CANCEL = 'too_late_to_cancel'
    # A fresh ``execute_cancel`` round succeeded (i.e., the order was
    # in fact still live and is now cancelled — distinct from
    # CANCEL_CONFIRMED in that the *previous* attempt's disposition
    # was unknown; this one is unambiguous). Treated as
    # ``CANCEL_CONFIRMED`` by the sync engine.
    STILL_OPEN = 'still_open'
    # Broker journal proves that the order filled before the cancel AND
    # that the position it opened has closed since (a fill and its close
    # both booked by an earlier process or session). Sync engine:
    # resolution, never a restore: legs flip to ``aborted_parent_gone``;
    # mapping, envelope, active_intents and the durable cancel-tentative
    # row are dropped like on a confirmed cancel; no fill is booked and no
    # OCA cascade fires (the book already holds the fill and its close).
    FILLED_AND_CLOSED = 'filled_and_closed'
    # Plugin could not disambiguate (404 / not-found / timeout /
    # ambiguous response). Sync engine: leg stays
    # ``cancel_tentative``, retry on next reconcile until stale-grace.
    UNKNOWN = 'unknown'


@dataclass
class PartialBracketCancelTentativeStartedEvent(BrokerEvent):
    """A pending-entry partial bracket leg entered ``cancel_tentative``
    because :meth:`BrokerPlugin.execute_cancel` raised
    :class:`~pynecore.core.broker.exceptions.OrderDispositionUnknownError`.

    The sync engine retains the order mapping and envelope; the
    ``reconcile()`` cancel-retry-loop drives the leg to resolution within
    the stale-grace window. See the cancel-tentative state design dossier.
    """
    intent_key: str
    reason: str
    since_ts_ms: int


@dataclass
class PartialBracketCancelTentativeResolvedEvent(BrokerEvent):
    """A ``cancel_tentative`` leg has been resolved — either confirmed
    cancelled (leg ``aborted_parent_never_arrived``) or restored (leg
    back to ``pending_entry`` / ``armed``) following a broker disposition
    outcome or a late parent fill event.

    ``outcome`` reflects the resolution reason; ``via`` indicates which
    code path delivered it (``reconcile_retry`` or ``order_event``).
    """
    intent_key: str
    outcome: CancelDispositionOutcome
    via: str  # 'reconcile_retry' | 'order_event'
    duration_ms: int


@dataclass
class PartialBracketCancelTentativeDegradedEvent(BrokerEvent):
    """The stale-grace deadline (default 10s) for a ``cancel_tentative``
    intent expired without resolution.

    The parent dispatch is degraded: new entries are blocked by an
    ``entry_block`` quarantine while the engine keeps probing the venue with
    backoff, and the quarantine cause ends by itself once the disposition
    resolves.
    """
    intent_key: str
    symbol: str
    since_ts_ms: int
    stale_grace_ms: int


@dataclass
class EntryDeferredCancelDispositionPendingEvent(BrokerEvent):
    """The diff-loop's adoption path saw a fresh ``EntryIntent`` whose
    ``intent_key`` is currently in ``cancel_disposition_pending``.

    The new intent is NOT dispatched and NOT adopted — the prior
    dispatch's disposition is still unresolved, and an in-flight broker
    state would create a double-life. The script's signal will retry on
    the next ``sync()`` once the cancel disposition is resolved.
    """
    intent_key: str
    pine_id: str
    symbol: str
    since_ts_ms: int


@dataclass
class InterceptorResult:
    """
    Interceptor decision on an intent — modifiable before execution.

    Intent objects are frozen, so modifications are expressed as override
    fields on this result rather than by mutating the intent in place.
    """
    intent: EntryIntent | ExitIntent | CloseIntent | CancelIntent
    rejected: bool = False
    reject_reason: str = ""
    modified_qty: float | None = None
    modified_limit: float | None = None
    modified_stop: float | None = None
