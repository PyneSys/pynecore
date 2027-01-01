"""
:class:`BrokerPlugin` — high-level order execution layer.

A broker plugin receives Pine Script *intents* (entry, exit bracket, close,
cancel) and translates them to exchange-specific orders.  The plugin author
decides HOW: native brackets, separate orders with software monitoring,
``reduce_only`` flags, editOrder vs cancel-and-replace, etc.

Intents carry full Pine Script identity (``pine_id``, ``from_entry``,
``oca_name``) so the plugin can track order lifecycle and the sync engine
can route :class:`OrderEvent` fills back to the correct Pine trade.

See ``docs/pynecore/plugin-system/broker-plugin-plan.md`` for the full
design, in particular the rationale for the high-level intent API.
"""
from __future__ import annotations

import logging
import sqlite3
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Sequence
from typing import TYPE_CHECKING, Protocol, TypeVar

from pynecore.core.plugin.live_provider import LiveProviderConfig, LiveProviderPlugin
from pynecore.core.broker.exceptions import (
    BrokerError,
    ExchangeCapabilityError,
    ExchangeConnectionError,
    OrderDispositionUnknownError,
    VenueWritesQuarantinedError,
)
from pynecore.core.broker.disappearance import (
    MISSING_PENDING_EXTRA,
    note_own_cancel,
    resolve_unexpected_cancel_policy,
)
from pynecore.core.broker.idempotency import CLIENT_ORDER_ID_MAX_LEN
from pynecore.core.broker.models import (
    CancelDispositionOutcome,
    CancelIntent,
    DispatchEnvelope,
    QuarantineKind,
)

if TYPE_CHECKING:
    from pynecore.core.broker.native_failsafe_manager import NativeBracketSnapshot
    from pynecore.core.broker.spot_inventory import SpotInventoryPort
    from pynecore.core.broker.storage import RunContext
    from pynecore.core.broker.models import (
        BracketAttachRejectContext,
        ExchangeOrder,
        ExchangePosition,
        ExchangeCapabilities,
        OrderEvent,
        OrderExecution,
        PositionLeg,
        Quote,
        VenueTime,
    )

__all__ = ['BrokerPlugin', 'PositionPort']

logger = logging.getLogger(__name__)


class PositionPort(Protocol):
    """Thin transport a one-way-emulating broker plugin exposes to core.

    A hedging-mode account holds several broker positions ("legs") per symbol;
    Pine sees a single *one-way* position. A plugin that opts into core one-way
    emulation sets :attr:`BrokerPlugin.position_port` to an object (usually
    ``self``) implementing these primitives. The core
    :class:`~pynecore.core.broker.one_way_emulator.OneWayEmulator` owns all
    netting / FIFO / crash-replay logic and drives the plugin purely through
    this surface — each method sends or reads exactly ONE broker entity.
    Plugins that do not emulate (netting-native, or hedging-rejecting) leave
    ``position_port`` ``None`` and the engine uses the regular ``execute_*``
    path unchanged.

    The surface grows per emulation feature (close, then reversal, then bracket
    replication); only the methods a wired feature needs are required.

    Optional capability attribute — read via ``getattr``, absence means
    ``True``:

    * ``supports_partial_leg_close`` — ``False`` when the venue cannot reduce
      a single leg by a partial volume (e.g. Capital.com, whose position
      DELETE is full-row only). The emulator then widens every partial leg
      slice of a close / reversal plan to the whole leg, with a warning: a
      close that cannot be met exactly is met in full, never dropped.
    """

    async def fetch_raw_positions(self, symbol: str) -> list[PositionLeg]:
        """All open legs for ``symbol`` (any direction), oldest first. No
        aggregation — the core emulator nets them.

        Each leg carries :attr:`~PositionLeg.entry_id`
        when the plugin knows from its own records which Pine entry opened it,
        ``None`` otherwise. The bracket replication of :meth:`amend_bracket`
        is targeted with it: an exit bound to a ``from_entry`` covers that
        entry's legs plus every unattributed leg, an exit without one covers
        all net-survivor legs.

        A leg living in a venue position that also holds exposure this run does
        not own reports the run's share as ``qty`` and the venue position's
        size as :attr:`~PositionLeg.venue_qty`.
        """
        ...

    async def get_volume_quantizer(self, symbol: str) -> Callable[[float], int]:
        """A sync ``Pine-units -> broker-grid-int`` quantizer for ``symbol``.

        Returned as a closure so the emulator can snap per-leg volumes in a
        tight loop without an await each call; the plugin owns the broker unit
        (e.g. cTrader centi-units snapped to ``stepVolume``).
        """
        ...

    async def close_leg(
            self, symbol: str, leg_id: str, volume: int, coid: str,
    ) -> None:
        """Send ONE reduce/close of ``volume`` (broker-grid units) on broker
        leg ``leg_id`` under client-order-id ``coid``. The resulting fill
        arrives on the regular order-event stream; this just dispatches.

        A crash can leave a close's outcome unknown, so the restart replay
        never re-sends one under a ``coid`` it already used: it asks
        :meth:`close_leg_executed` what the earlier sends executed and sends
        only the part still open, under a new ``coid``."""
        ...

    async def close_leg_executed(
            self, symbol: str, leg_id: str, coids: Sequence[str], since_ms: int,
    ) -> int | None:
        """How much of leg ``leg_id`` the closes sent under ``coids`` executed.

        The core asks this for a close whose outcome is unknown (a crash, a
        timeout, a guard re-firing on the same close), while the leg is still
        open, before it re-sends anything: ``coids`` are every client-order-id
        the core recorded for that close, oldest first, and ``since_ms`` (epoch
        ms, local clock) is when the first of them was about to be sent. A
        ``coid`` is recorded BEFORE :meth:`close_leg` is called, so a crash can
        leave one that never reached the plugin or the venue. The core re-sends
        at most the requested volume minus the answer, so the answer must come
        from venue evidence, never from an assumption. There are exactly three
        answers:

        * a positive ``int`` — the broker-grid volume (the unit of
          :meth:`close_leg`'s ``volume``) these closes provably executed, once
          none of them can execute any more.
        * ``0`` — the venue proves none of them executed and none can execute
          any more. A ``coid`` the venue provably never received (a crash
          between recording the send and transmitting it) must become ``0``
          once the venue's records are complete for ``since_ms``; answering
          ``None`` for it forever leaves the close undecidable.
        * ``None`` — cannot tell yet: a close still working, a read that
          failed, timed out or came back incomplete, or an empty read made
          before the venue's own indexing or publish delay for ``since_ms`` has
          passed. The core sends nothing and asks again on its next sync; the
          leg keeps its protection meanwhile.

        Judge every ``coid`` by what the venue holds, never only by the
        plugin's own records: the send may belong to an earlier run instance
        of the bot, or the plugin's local row for it may already be gone to
        retention, and neither makes it a send the venue never received. An
        empty venue read is evidence of absence only once the venue's indexing
        or publish delay has passed and the read covers ``since_ms``.

        When the records cannot tell these closes' executions from another
        reduction of the same leg after ``since_ms``, count that reduction as
        theirs: an over-count leaves the leg less reduced than the script
        asked, which the reconcile settles against the venue, while an
        under-count would close the leg twice.

        Called on the engine's async path; it may read the venue.
        """
        ...

    async def reject_out_of_range(
            self, envelope: 'DispatchEnvelope', qty: float,
    ) -> None:
        """Raise the broker's non-halting volume-bounds skip
        (:class:`~pynecore.core.broker.exceptions.OrderSkippedByPlugin`) when
        ``qty`` (Pine units) is below the minimum or above the maximum tradable
        size; return ``None`` when it is in range.

        The core emulator calls this BEFORE a reversal's leg closes so an
        out-of-range residual skips the whole reversal while that is still true,
        never leaving the book half-reduced.
        """
        ...

    async def place_leg(
            self, envelope: 'DispatchEnvelope', qty: float,
    ) -> list[ExchangeOrder]:
        """Open ONE order of ``qty`` (Pine units) for the envelope's
        :class:`~pynecore.core.broker.models.EntryIntent` — the residual leg of a
        reversal, or a plain add. Returns the resulting :class:`ExchangeOrder`(s)."""
        ...

    async def amend_bracket(
            self, symbol: str, leg_id: str, *,
            side: str,
            tp_price: float | None,
            sl_price: float | None,
            trail_offset: float | None,
            qty: float,
            coid: str,
    ) -> bool | None:
        """Replicate (or clear) a protective bracket on ONE broker leg.

        Sets the take-profit / stop-loss / trailing levels of the exit's bracket
        on broker leg ``leg_id`` under client-order-id ``coid``. Levels are in
        PINE UNITS (absolute prices for ``tp_price`` / ``sl_price``, a price
        distance for ``trail_offset``), exactly as the
        :class:`~pynecore.core.broker.models.ExitIntent` carries them — the plugin owns
        the conversion to its broker grid and any broker-specific reduction (e.g.
        cTrader has no numeric trailing offset, so the plugin seeds an absolute
        trailing anchor and a trailing flag).
        ``side`` is the exit side, supplied because a trail-only bracket needs it
        to place the initial anchor on the correct side.

        ``qty`` (Pine units) is the quantity the bracket protects: what it may
        close when it fires. It is the size of the leg's venue position unless
        the plugin declares
        :attr:`~ExchangeCapabilities.sized_leg_bracket` ``NATIVE``; only then can it be smaller (a leg an opposing leg partly
        offsets, or a venue position shared with exposure the run does not
        own), and the protection written must close at most ``qty``. A plugin
        that does not declare ``NATIVE`` never receives a smaller ``qty``: the
        core keeps the venue bracket off such a leg and guards it in software.

        Every call carries the WHOLE protection the leg must hold afterwards:
        several exits can own the same leg (a TP-only and an SL-only exit, or
        several exits on an unattributed leg), and the core sends the merge of
        all their levels, never one exit's levels alone. The plugin writes the
        levels it receives as a full replacement and must not merge them with
        what the leg carried before.

        Passing ``tp_price`` / ``sl_price`` / ``trail_offset`` all ``None``
        CLEARS the bracket on that one leg: on venues like cTrader the protection
        is a single position attribute that an amend overwrites wholesale, so an
        empty amend wipes it. The core emulator drives this per leg from its
        ownership index: when an exit is cancelled, each leg it owned is amended
        to the merged levels of the exits that still own it, and only a leg left
        with no owner is cleared (never the whole position side).

        A fixed ``sl_price`` and a ``trail_offset`` in the same call may come
        from two different exits (one asks for a fixed stop, another for a
        trailing stop on the same leg). Write the pair the way the venue
        defines it (on Capital.com the trail replaces the stop, on cTrader the
        trail is anchored at the stop); the core reports the combination at
        WARNING, since neither exit's stop is then carried exactly as asked.

        ``coid`` is the attach coid of the exit whose attach decided the levels,
        or the cancel coid of the exit whose retirement did (also when the
        remaining owners' levels are re-asserted, which is not all ``None``); a
        retirement's cancel coid is persisted on the retiring ownership row
        (``bracket_own_clear_coid``) before the call. The coid is a
        CORRELATION id only (logs, the venue's client reference): a retry, a
        per-sync drain or a restart replay can send DIFFERENT levels under a
        coid already used (the leg's owners changed in between), so a plugin
        must never dedup or skip an amend because its coid was seen before —
        always write the levels it receives. A re-amend with the levels the
        leg already holds must be harmless (a broker no-op, or a benign return
        when the venue answers "nothing to amend"); the core itself skips an
        amend whose levels equal the ones it last confirmed on the leg, and
        asks :meth:`bracket_matches` first whenever the leg's position may have
        closed or opened since (a leg read showing the leg changed, a close it
        sent, a fill of the run): a venue with one position per side reuses
        the leg id for its next position, which must not inherit the earlier
        one's protection.

        Must NOT halt the bot on a leg-already-gone race: a ``*_NOT_FOUND`` or
        "no position" answer returns ``False``. A genuine rejection propagates
        as :class:`~pynecore.core.broker.exceptions.ExchangeOrderRejectedError`
        for the caller to surface.

        The outcome decides whether the core may write the leg again, so it
        must be reported truthfully:

        * a normal return (``None``) — the venue confirmed that the requested
          levels now stand on the position the leg id holds;
        * ``False`` — the answer does not confirm that the requested levels
          now stand on the leg id's current position. Typical cases: the leg
          held no position (nothing was written); the position the write was
          sent for closed while it was out (the answer may belong to an
          earlier position on the leg id); or the venue took the write but did
          not establish the requested protection (a trail-only bracket that
          needs a quote the plugin has not seen yet, an anchor looser than the
          trailing stop the leg already holds, a quote side missing). Nothing
          is cached: the core records no protection on the leg id, and its
          settle pass reads the leg again on a later sync and, while it is
          open, re-drives it with the protection its exits ask for (one write
          per leg per settle pass, until a write is confirmed or the leg
          closes). A write that retires a cancelled exit's levels stays
          unfinished on ``False``, since the retired levels may still stand:
          the core retries it every sync until it is confirmed or a read
          shows the leg closed;
        * :class:`~pynecore.core.broker.exceptions.ExchangeOrderRejectedError`
          (or a subclass), :class:`~pynecore.core.broker.exceptions.ExchangeRateLimitError`
          — the venue answered and did NOT apply the write;
        * :class:`~pynecore.core.broker.exceptions.ExchangeConnectionError` —
          the request never left the client;
        * :class:`~pynecore.core.broker.exceptions.OrderDispositionUnknownError`
          — the request may have reached the venue and no answer came back (a
          timeout, a dropped link, a server-side failure with no verdict).
          Never report this case as a rejection.

        After an unknown outcome the write can still take effect later, and it
        would then replace a newer protection. The core therefore sends the
        leg nothing else until the write's fate is known, and settles it by
        asking :meth:`bracket_matches` on its following syncs.
        """
        ...

    async def bracket_matches(
            self, symbol: str, leg_id: str, *,
            side: str,
            tp_price: float | None,
            sl_price: float | None,
            trail_offset: float | None,
            qty: float,
    ) -> bool | None:
        """Does broker leg ``leg_id`` hold exactly the protection this amend writes?

        Reads the leg's protection from the venue (a fresh read, not a cache
        the plugin's own writes feed) and compares it with what
        :meth:`amend_bracket` would have written for the same arguments, after
        the plugin's own conversion to the broker grid. The core calls it to
        learn the fate of an :meth:`amend_bracket` whose outcome was unknown,
        and before it skips an amend whose levels equal the ones it last
        confirmed on the leg while the leg id may name a newer position:

        * ``True`` — that write (or an identical one) is in effect;
        * ``False`` — the leg holds a different protection;
        * ``None`` — the read cannot tell: the leg holds a protection the
          write may or may not have produced, and the venue returns nothing
          that tells them apart (a trailing stop whose distance the venue
          does not report, with every level it does report equal). Answer
          ``None`` only for that case, never to avoid a comparison the read
          can make.

        All-``None`` levels ask whether the leg carries no protection at all.
        A trailing stop the venue has moved since it was written still
        matches: compare what identifies the write (the trailing flag or
        distance, the take-profit), not the stop price the venue trails. A leg
        that is no longer open matches nothing — return ``False``.

        A failed read raises like :meth:`fetch_raw_positions`; it must never
        be answered with a guess.
        """
        ...


BrokerConfigT = TypeVar('BrokerConfigT', bound=LiveProviderConfig)


class BrokerPlugin(LiveProviderPlugin[BrokerConfigT], ABC):
    """
    High-level order execution layer.

    Subclasses implement the ``execute_*`` methods in whatever way their
    exchange supports. The Order Sync Engine only calls these methods and
    routes back the :class:`OrderEvent` objects they produce — it never
    reaches into exchange-specific APIs itself.

    **Bot-owned-order disappearance detection is a plugin responsibility.**
    The engine deliberately does not diff its in-memory order mapping
    against :meth:`get_open_orders`, because the resource namespaces are
    broker-specific: a Pine entry may live as a working order, an open
    position, or a position-attached bracket on different exchanges, and
    ``get_open_orders`` only covers one of those namespaces. The plugin must
    therefore detect manual closes / broker-side liquidations / silent
    cancels itself (typically a per-poll snapshot of *all* relevant
    namespaces, with a small grace window to absorb in-flight races) and
    report disappearance through :meth:`watch_orders` — either by emitting
    a synthesised ``cancelled`` :class:`OrderEvent` (the engine's event
    router cleans it out of internal tracking) or by raising
    :class:`~pynecore.core.broker.exceptions.UnexpectedCancelError`
    according to the configured :attr:`on_unexpected_cancel` policy. See
    the Capital.com plugin's ``_reconcile_snapshot`` +
    ``_emit_unexpected_cancellations`` for the reference implementation.

    **Transient-fault contract.** A plugin classifies connectivity faults into
    the broker taxonomy: :class:`~pynecore.core.broker.exceptions.ExchangeConnectionError`
    for a drop the engine recovers from by reconnecting, and
    :class:`~pynecore.core.broker.exceptions.OrderDispositionUnknownError` for a
    write whose acknowledgement was lost in flight (the engine parks it and
    matches against :meth:`get_open_orders`). The Order Sync Engine adds a central
    safety net for a plugin that lets a *raw* transient escape — a retryable
    :class:`~pynecore.core.plugin.ProviderError` (transient wire faults should
    subclass it) or a stdlib :class:`ConnectionError` / :class:`TimeoutError`. The
    net behaves differently on a read than on a write:

    - On a per-bar state read (:meth:`get_position` / :meth:`get_open_orders`)
      the untranslated transient — retryable ``ProviderError``,
      ``ConnectionError`` or ``TimeoutError`` — is treated as
      ``ExchangeConnectionError`` and parked: reads are idempotent, so the
      retry-next-bar is always safe. The one-shot startup :meth:`get_balance`
      auth probe is outside this net (it runs before the per-bar engine loop, so
      there is no cycle to park onto); a raw transient there aborts startup.
    - On a direct order write (``execute_*`` / ``modify_*`` /
      :meth:`cancel_broker_order_ref`) the engine cannot tell a never-sent
      request from a landed one, so an untranslated retryable ``ProviderError``,
      ``ConnectionError`` or ``TimeoutError`` (and a write still unresolved past
      the bridge's classification grace) is taken as an
      :class:`~pynecore.core.broker.exceptions.OrderDispositionUnknownError`:
      the dispatch is parked for verification, never sent again blindly. The
      contract violation also latches an ``entry_block`` quarantine that ends
      by itself once a reconcile passes without another one and the venue
      holds what the book holds.

    The net only catches contract violations; a plugin SHOULD still classify
    explicitly, which keeps the recoverable read path parking and the ambiguous
    write path parked-for-verification without blocking entries.
    """

    client_order_id_max_len: int = CLIENT_ORDER_ID_MAX_LEN
    """
    The venue's client-order-id length budget, in characters.

    The default (30) is the canonical
    :mod:`~pynecore.core.broker.idempotency` width and fits every currently
    supported exchange. A plugin for a venue with a shorter client-id field
    (some FIX implementations cap ``ClOrdID`` at 20) overrides this with the
    venue's actual limit; the engine then mints deterministic wire-form ids
    of exactly this length (see the idempotency module docstring). Must be
    at least ``WIRE_CLIENT_ORDER_ID_MIN_LEN`` (20) — the startup contract
    probe (:func:`~pynecore.core.broker.validation.validate_plugin_contract`)
    rejects anything lower.
    """

    defensive_close_resolution_grace_s: float | None = None
    """
    Grace window (seconds) for a defensive close FILL to settle after
    :meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine._handle_bracket_attach_after_fill_reject`
    dispatches it. A marker that survives this window has the venue
    position probed: a venue that shows the close done settles the marker,
    otherwise the marker stays armed and the engine blocks new entries until
    the close settles (it never sends the close again blindly).

    ``None`` (default) uses the engine's built-in default
    (``DEFENSIVE_CLOSE_RESOLUTION_GRACE_S``, currently 30 seconds).
    Plugins on slow venues with multi-minute post-trade reporting
    latency may override.
    """

    fill_report_grace_s: float | None = None
    """
    Longest time, in seconds, a position change can show in :meth:`get_position`
    before the fill event that explains it arrives through :meth:`watch_orders`,
    while the stream is healthy: the venue's own publication lag plus the
    plugin's poll or backfill cadence for that fill.

    The engine waits this long before it treats a venue position that differs
    from the book as unexplained by fills of its own: an external flatten or
    reduction, and the settlement of a held exit fill. A window shorter than the
    real worst case lets the engine book a change that a late fill then books a
    second time; a longer one only delays the reaction.

    ``None`` (default) uses the engine's conservative built-in value
    (``EXTERNAL_FLATTEN_CONFIRM_GRACE_S``, currently 120 seconds). A plugin that
    knows its venue's worst case declares it.
    """

    supports_held_execution_close: bool = False
    """
    Whether :meth:`execute_close` honours a ``held_execution_close``
    :class:`~pynecore.core.broker.models.CloseIntent` on a netting account.

    The engine sends that close when an entry's execution evidence never
    arrived within :attr:`fill_report_grace_s` and the strategy asked to close
    or reverse the exposure the entry is on. Its ``qty`` is the venue position
    the engine read from :meth:`get_position` right before, which can include
    an execution no journal row of the plugin owns (the entry's order ended
    without the venue's executed quantity). A plugin that sets this to ``True``
    reduces the symbol's venue position by ``intent.qty`` in a form that cannot
    open or grow opposite exposure (a native reduce-only market order, a close
    of the venue position by its own quantity), whatever its journal rows
    hold, journals the close under ``envelope.client_order_id(KIND_CLOSE)`` and
    reports its fills as ``LegType.CLOSE`` fills of that order.

    ``False`` (default): the engine closes only what the book holds, with the
    symbol-wide ``reversal_close``, and tells the operator what is left on the
    venue. A hedging account (:attr:`position_port`) needs no opt-in: the
    core's one-way emulator closes the venue legs itself.
    """

    on_unexpected_cancel: str = "stop"
    """
    Policy for bot-owned orders that disappear without the bot cancelling them.

    One of ``"stop"`` (external-intervention quarantine: the bot leaves the
    venue untouched, the process stays alive as a live observer — default),
    ``"re_place"`` (auto-replace protective orders) or ``"ignore"``
    (continue). No policy ends the process: the bot runs unattended and
    stays alive in every outcome.  The class-level default is the quarantining fallback used by
    test paths that construct plugins without the CLI.  In production
    the value comes from the cross-broker ``workdir/config/brokers.toml``
    via :class:`~pynecore.core.broker.defaults.BrokerDefaults` — the
    ``pyne run --broker`` entry point loads it once and assigns it as
    an instance attribute on the plugin before the script runner
    starts.  The policy is broker-agnostic by design, so plugins do
    not declare it in their own ``Config`` dataclasses.
    """

    _account_id: str | None = None
    """Plugin-qualified broker account identifier.

    Subclasses populate this during the authentication flow
    (``connect()`` / ``create_session()``), e.g.
    ``self._account_id = f"capitalcom-demo-{preferred_account}"``.  The
    :meth:`account_id` property reads from here and falls back to
    ``"default"`` when the plugin has not been authenticated — keeps tests
    and backtest-only paths working without mandating an identity.

    The value is used by the :class:`~pynecore.core.broker.run_identity.RunIdentity`
    to derive the ``run_id`` and ``run_tag``.  It is fixed at run-creation
    time — if the user switches accounts at the broker UI mid-run, the bot
    must be restarted so a new ``run_instance_id`` is allocated.  That is
    the intended safety boundary, not a limitation.
    """

    @property
    def account_id(self) -> str:
        """Plugin-qualified broker account identifier.

        Sync property (not async) by design: the identity must be fixed
        before the broker storage opens a run, and the storage layer is
        sync.  Authentication (which **is** network I/O) populates
        ``self._account_id`` once; the property reads it back without
        making any further calls.

        :return: The populated identifier, or ``"default"`` when the plugin
            has not yet authenticated.  Returning a sentinel rather than
            raising keeps test paths (mock brokers, backtests) simple.
        """
        return self._account_id or "default"

    store_ctx: 'RunContext | None' = None
    """Optional per-run :class:`RunContext` from the unified broker storage.

    The :class:`~pynecore.core.script_runner.ScriptRunner` sets this on the
    plugin after :meth:`~pynecore.core.broker.storage.BrokerStore.open_run`
    returns, so plugin code can perform ``add_ref`` / ``find_by_ref`` /
    ``upsert_order`` / ``log_event`` calls without receiving the context
    as a parameter on every broker API.  ``None`` during test paths or
    when persistence is off; plugin methods should guard accordingly.
    """

    native_failsafe_observed_sink: Callable[..., None] | None = None
    """Optional §2.6.7 broker-native fail-safe recovery feed.

    The :class:`~pynecore.core.script_runner.ScriptRunner` installs a closure
    that routes one broker-observed bracket triple into the Order Sync Engine's
    :meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.record_native_bracket_observed`
    (it supplies the engine's bar-clock ``now_ms``, so every fail-safe timestamp
    stays on one clock). A plugin's reconcile pass calls this once per live
    position so a parent stuck in ``DEGRADING`` (restart-replayed, or after a
    PUT retry whose success report could not be confirmed directly) flips back
    to ``HEALTHY`` once the broker is observed carrying the desired worst-SL.
    Without the feed the stale-window timer escalates ``DEGRADING -> DEGRADED``,
    blocking new entries / partial brackets; the bot then re-arms the stop with
    a backoff (:meth:`~pynecore.core.broker.native_failsafe_manager.NativeFailsafeManager.heal_degraded`),
    and only this feed's confirmation of the re-armed stop lifts the block.

    The callee is keyed by ``parent_entry_dispatch_ref`` (the entry order's
    ``client_order_id``) and the engine no-ops for refs it does not track, so
    the plugin may feed every live position blindly without consulting the
    fail-safe state. ``None`` when persistence is off or the runner has not
    wired it (state-only test paths); the plugin must guard accordingly.

    Signature: ``sink(parent_entry_dispatch_ref, *, stop_level, profit_level,
    trailing_stop)`` — pass ``None`` for fields the broker is not carrying.
    """

    native_failsafe_withheld_sink: Callable[[Collection[str]], None] | None = None
    """Optional §2.6.7 signal: the parents whose native fail-safe stop the plugin withholds.

    A plugin that may keep a parent's stop off the venue on purpose (Bybit: a
    position that also holds exposure the run does not own cannot carry a
    whole-position stop without closing that exposure too) publishes here the
    COMPLETE set of such ``parent_entry_dispatch_ref`` values, every time the
    set changes and again on its reconcile cadence. Each call replaces the
    previous set; an empty set lifts every parent. The
    :class:`~pynecore.core.script_runner.ScriptRunner` wires it to
    :meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.set_native_failsafe_withheld`,
    which is thread-safe, so the plugin may call it from its event loop.

    While a parent on a symbol is in the set, new entries on that symbol are
    dropped (reason ``native_failsafe_withheld_entry``) even when its
    fail-safe reads ``healthy``: the venue carries no stop for it. Closes,
    exits and reversal closes go out as usual, the new partial-bracket gate is
    unaffected, and nothing is quarantined: the plugin re-arms the stop by
    itself once the venue can carry it, and the gate opens when the parent
    leaves the set. Remove a parent only once the venue is known to carry its
    stop again, or the parent no longer needs one (its position is gone, or it
    has no live stop leg left). The gate decides at admission time: an entry
    the engine already admitted can still reach the venue if the plugin
    withholds a stop while that entry is on its way, so a plugin that must
    close that window checks its withheld state on its own submit path.

    Publish committed state only: a set derived from a journal write that
    rolls back must not reach the engine, or a gate opens while the journal
    still says the stop is withheld. The engine keeps nothing across a
    restart: publish the set restored from the plugin's journal on the first
    pass of the new process. Refs the engine does not track are ignored.

    A plugin that never withholds a stop leaves this alone. ``None`` when the
    runner has not wired it (state-only test paths); guard accordingly.
    """

    quarantine_sink: Callable[..., bool | None] | None = None
    """Optional quarantine latch into the Order Sync Engine.

    The :class:`~pynecore.core.script_runner.ScriptRunner` wires this to
    :meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.record_quarantine`.
    The plugin's disappearance tracking (typically a
    :class:`~pynecore.core.broker.disappearance.DisappearanceTracker`
    constructed with this as its ``request_quarantine`` hook) calls it when
    the ``stop`` policy fires: trading stops while the process — including
    the plugin's own event stream — keeps running, so the bot stays a live
    observer of its open exposure instead of dying on a live market. A
    detected external intervention (someone else changed a bot-owned order
    or position) passes ``kind=QuarantineKind.EXTERNAL_INTERVENTION``: from
    then on the engine and the plugin's transport refuse every venue write
    (see :attr:`venue_writes_blocked`). The default ``ENTRY_BLOCK`` kind only
    blocks new exposure. ``None`` when the runner has not wired it
    (state-only test paths); the tracker then falls back to raising
    :class:`~pynecore.core.broker.exceptions.UnexpectedCancelError`, which
    the engine answers with the same quarantine: fail-safe, never
    fail-open, and never a process exit.

    An ``ENTRY_BLOCK`` request is the bot's own trouble, and the bot must get
    out of it by itself: pass ``cause`` (a key unique to the condition, e.g.
    ``'vanished_order:<order id>'``) and call :attr:`quarantine_release_sink`
    with it once the condition is gone (the plugin closed what it had to, or
    the venue's records proved the outcome); the latch ends with its last
    cause. ``cause`` is mandatory for an ``ENTRY_BLOCK``: a request without
    one latches nothing and raises :class:`ValueError`, since nothing could
    ever end it. A cause that
    starts with :data:`~pynecore.core.broker.models.FENCE_CAUSE_PREFIX` also
    forbids every venue write of this process while it is held, exits and
    closes included (a process that must not write at all, such as a fenced
    zombie whose replacement instance owns the account).

    Signature: ``sink(reason: str, context: dict | None = None, *,
    kind: QuarantineKind = QuarantineKind.ENTRY_BLOCK,
    cause: str | None = None) -> bool``. It returns
    ``False`` only when the request repeats an intervention already recorded
    under the held latch (the caller skips its own audit event), ``True``
    otherwise.

    Returning proves the latch holds in THIS process, not that it survives a
    restart: the engine latches in memory first and retries a failed store
    write on its own, and an ``ENTRY_BLOCK`` latch never survives a restart.
    A plugin that retires state on the strength of an
    ``EXTERNAL_INTERVENTION`` latch (a row whose retirement only the latch
    guards) requests it through :meth:`request_durable_intervention_quarantine`
    and retires only on ``True``.
    """

    quarantine_release_sink: Callable[[str, str], bool] | None = None
    """Optional release of an ``ENTRY_BLOCK`` quarantine cause the plugin latched.

    The :class:`~pynecore.core.script_runner.ScriptRunner` wires this to
    :meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.end_quarantine_cause`.
    Signature: ``sink(cause, resolution) -> bool``: ``cause`` is the key the
    plugin passed to :attr:`quarantine_sink`, ``resolution`` says what
    resolved it (logged); it returns whether the latch ended. A cause not held
    is a no-op, so a plugin may release on every pass that finds the condition
    gone. Thread-safe. ``None`` when the runner has not wired it.
    """

    venue_writes_blocked: Callable[[], bool] | None = None
    """Optional read hook: does an external-intervention quarantine forbid venue writes?

    The :class:`~pynecore.core.script_runner.ScriptRunner` wires this to the
    engine's :attr:`~pynecore.core.broker.sync_engine.OrderSyncEngine.venue_writes_blocked`.
    Every plugin calls :meth:`ensure_venue_writes_allowed` at its transport
    chokepoint, before any order-mutating request leaves the client (create,
    amend, cancel, close, position SL/TP). That covers the plugin's own
    background writes too, which never pass through the engine. ``None``
    (state-only test paths) allows every write.
    """

    operator_resume_ts_ms: int | None = None
    """Wall-clock time (ms) at which an operator resume this process applies was first applied.

    ``None`` without a resume. A process that applies the same resume again
    (the previous one stopped before it completed it) gets the same time, so
    a change made while no process ran is judged, not accepted.

    The :class:`~pynecore.core.script_runner.ScriptRunner` copies it from
    :attr:`~pynecore.core.broker.sync_engine.OrderSyncEngine.operator_resume_ts_ms`
    before :meth:`connect`. The operator accepted the venue as it stood, so a
    change the venue made before this moment is no external intervention any
    more: a close a startup pass or an activity catch-up finds, an order
    quantity amended while the bot was quarantined. The core already applies
    the boundary to the protection guard (the first observation after the
    resume is the baseline) and to the disappearance tracker. A judge of the
    plugin's own must apply it too: pass the change's venue time as
    ``changed_at_ms`` to :meth:`report_external_intervention`, which accepts
    a change dated before the boundary instead of applying the policy; a
    judge that has no change time takes its first view after the resume as
    its new baseline, kept on a journal row so a process applying the resume
    again judges against it.
    """

    venue_clock_bound_ms: Callable[[int, int], int | None] | None = None
    """Optional read hook: how far apart the local and the venue clock can be, proven.

    The :class:`~pynecore.core.script_runner.ScriptRunner` wires this to
    :meth:`~pynecore.core.broker.clock_guard.VenueClockGuard.bound`. Signature:
    ``bound(from_ms, to_ms) -> int | None``, both local wall-clock epoch
    milliseconds. It returns a bound ``B`` in milliseconds when every local
    moment of ``[from_ms, to_ms]`` lies in a stretch the core proved by
    measurement against :meth:`fetch_venue_time`: there the venue time of a
    local moment ``t`` is within ``t ± B``. It returns ``None`` otherwise:
    before the first proving measurement, after a measurement found the offset
    beyond the bound (the run's new entries are then blocked), after the local
    clock stepped, once the last proof is older than the freshness window, for
    a span reaching past now (not proven yet), and for every plugin whose venue
    gives no time. ``None`` means the plugin keeps
    to its own wide bounds, the ones its venue's protocol proves.

    Ask for the whole local span a judgement covers (a write's send to its
    answer, the moment a row was written and released), never a single moment
    of it. Answers are for this process only: a write an earlier process made
    is judged with the wide bounds. The hook does no I/O and is thread-safe.
    ``None`` when the runner has not wired it (state-only test paths); guard
    accordingly.
    """

    native_cancel_all_expected_sink: Callable[..., None] | None = None
    """Optional expected-cancel registration for a native bulk cancel.

    The :class:`~pynecore.core.script_runner.ScriptRunner` wires this to
    :meth:`~pynecore.core.broker.sync_engine.OrderSyncEngine.enqueue_native_cancel_all_expected`.
    A plugin that implements :meth:`execute_cancel_all` with a single native
    bulk-cancel endpoint (e.g. Bybit ``POST /v5/order/cancel-all``) bypasses
    the engine's per-order :class:`~pynecore.core.broker.models.CancelIntent`
    dispatch, so the subsequent broker-pushed ``CANCELLED`` events for the
    orders it removed would otherwise be misread as EXTERNAL cancels and trip
    the :attr:`on_unexpected_cancel` quarantine. The plugin MUST call this
    sink BEFORE issuing the venue bulk-cancel so the engine registers every
    currently-mapped order id as expected-to-cancel; the marker is FIFO-ordered
    ahead of the ``CANCELLED`` pushes it precedes. ``None`` when the runner has
    not wired it (state-only test paths); the plugin must guard accordingly.

    Signature: ``sink(symbol: str | None = None)``.
    """

    publish_native_failsafe_sl: 'Callable[[NativeBracketSnapshot], Awaitable[None]] | None' = None
    """Optional actuator of the native fail-safe stop; a plugin defines it as a method.

    A venue whose protection is a position attribute
    (``tp_sl_bracket=NATIVE``) cannot carry one stop per partial exit, so
    partial-quantity brackets run in the engine
    (``partial_qty_bracket_exit=SOFTWARE``) and are only as alive as the bot
    is. The
    :class:`~pynecore.core.broker.native_failsafe_manager.NativeFailsafeManager`
    therefore keeps one worst-case stop for the whole position on the venue,
    and this coroutine writes it: ``async def publish_native_failsafe_sl(self,
    snapshot)`` sets the position's protection to the snapshot (full
    replacement) and returns, or raises when the venue did not take it. The
    engine records a normal return as a successful write and any exception as
    a failed one; the method must not report the outcome any other way.

    The :class:`~pynecore.core.script_runner.ScriptRunner` wires it into the
    engine when the plugin defines it. Left ``None``, the fail-safe is
    state-only: nothing protects the position on the venue while the bot is
    down. The write changes protection levels, so it follows the protection
    guard's rules like any other.
    """

    on_inventory_conflict: str = "quarantine"
    """
    Policy for a confirmed spot balance-invariant conflict.

    Only meaningful for plugins that opt into the core spot inventory
    layer (:attr:`spot_inventory_port`). ``"quarantine"`` (default)
    latches the engine's quarantine — trading stops, the process stays
    alive as an observer. It is the only policy. Deliberately narrower than
    :attr:`on_unexpected_cancel`: ``re_place`` would buy back an
    operator's withdrawal and ``ignore`` would trade on corrupt books,
    so neither applies to an attribution conflict. In production the
    value comes from ``workdir/config/brokers.toml`` via
    :class:`~pynecore.core.broker.defaults.BrokerDefaults`, injected
    like :attr:`on_unexpected_cancel`.
    """

    spot_inventory_port: 'SpotInventoryPort | None' = None
    """Optional spot-venue inventory surface.

    A spot plugin (no venue position object; pooled balances) sets this
    (typically to ``self``) so the core
    :class:`~pynecore.core.broker.spot_inventory.SpotInventoryManager`
    can own the execution ledger, the balance-invariant reconciliation
    and the position synthesis. Stays ``None`` for margin/CFD venues.
    The startup contract probe
    (:func:`~pynecore.core.broker.validation.validate_plugin_contract`)
    verifies the full port surface when set.
    """

    position_port: 'PositionPort | None' = None
    """Optional one-way emulation transport (hedging-mode accounts).

    When non-``None``, the Order Sync Engine routes reducing / closing and
    reversing intents for this plugin through the core
    :class:`~pynecore.core.broker.one_way_emulator.OneWayEmulator` instead of
    the plugin's ``execute_close`` / ``execute_entry``, so the per-leg FIFO
    fan-out and its persist-first crash/replay live in core. The plugin sets
    this (typically to ``self``) once it knows the account is hedging-mode; it
    stays ``None`` for netting accounts and for plugins that do not emulate,
    leaving their existing dispatch path untouched.
    """

    def fill_recovery_pending(self, entry_ids: Collection[str]) -> bool:
        """Whether fills that may explain a venue position change are still being recovered.

        The engine asks this once a venue position that differs from the book
        has outlasted :attr:`fill_report_grace_s`: while it answers ``True`` it
        holds the verdict of an external flatten or reduction, for at most
        :data:`~pynecore.core.broker.sync_engine.FILL_RECOVERY_HOLD_S` beyond
        the grace, so a close the plugin recovers from the venue's history
        after an outage is booked as the bot's own exit.

        The default answers from the disappearance tracker's journal: a live
        row of one of the entries stamped missing
        (:data:`~pynecore.core.broker.disappearance.MISSING_PENDING_EXTRA`)
        is under a confirmation that has not concluded yet. A plugin whose
        recovery the stamp does not cover (one that judges a venue change
        before stamping it, or a shrink of a position still open) answers from
        its own evidence.

        Called on the engine's thread: it reads state, never the venue.

        :param entry_ids: The Pine entry ids of the book's open trades.
        :return: ``True`` while a recovery for one of them is unresolved.
        """
        store = self.store_ctx
        if store is None or not entry_ids:
            return False
        return any(
            row.pine_entry_id in entry_ids and MISSING_PENDING_EXTRA in (row.extras or {})
            for row in store.iter_live_orders())

    def ensure_venue_writes_allowed(self, what: str = "venue write") -> None:
        """Refuse an order-mutating request while the quarantine forbids venue writes.

        Call it at the transport chokepoint, before the request leaves the
        client. The raised error is an
        :class:`~pynecore.core.broker.exceptions.ExchangeConnectionError`, so
        every caller keeps its state and retries after the operator resume.

        :param what: Short description of the refused request, for the log.
        :raises VenueWritesQuarantinedError: While :attr:`venue_writes_blocked`
            reports a latched external-intervention quarantine.
        """
        hook = self.venue_writes_blocked
        if hook is not None and hook():
            raise VenueWritesQuarantinedError(what)

    def request_durable_intervention_quarantine(
            self, reason: str, context: dict | None = None,
    ) -> bool:
        """Latch the external-intervention quarantine; whether it will still block after a restart.

        Requests the ``EXTERNAL_INTERVENTION`` latch through
        :attr:`quarantine_sink`, then asks the store whether a latch that
        survives a restart is held
        (:meth:`~pynecore.core.broker.storage.RunContext.intervention_latch_stored`).
        ``False`` means the latch holds in this process only (its store write
        failed and the engine keeps retrying it) or nothing latched: state
        whose retirement only the latch guards stays live, and the caller asks
        again on a later pass. Called outside every store transaction, so the
        latch write commits on its own.

        :param reason: The quarantine reason, shown to the operator.
        :param context: Structured details for the quarantine record.
        :return: ``True`` when the latch is stored, or when the run has no
            store (nothing of the run survives a restart); ``False`` without
            a wired sink, when the sink raised, or when the latch is not
            stored yet.
        """
        sink = self.quarantine_sink
        if sink is None:
            return False
        # noinspection PyBroadException
        try:
            sink(reason, context, kind=QuarantineKind.EXTERNAL_INTERVENTION)
        except Exception:
            logger.exception("the external-intervention quarantine could not be requested")
            return False
        store_ctx = self.store_ctx
        if store_ctx is None:
            return True
        return store_ctx.intervention_latch_stored()

    def request_execution_hold(self, client_order_id: str, order_id: str) -> bool:
        """Hand an entry whose execution the stream will not report to the engine.

        Call it when the plugin proved that an entry's order reached the venue
        as ``order_id`` and ended there, and the stream can never deliver that
        order's execution: the order, or the position it opened, is closed
        since, and the venue does not list it any more. It applies to a live
        entry row
        (:meth:`~pynecore.core.broker.storage.RunContext.execution_hold_applies`)
        of two kinds:

        - a dispatch whose outcome waits for the venue's answer (parked with
          an unknown disposition, or left pending by an earlier process): the
          engine's verification promotes only an order the venue still lists
          open, so without this the dispatch stays pending and the intent's
          entry stays held for the whole run;
        - a taken-over working order (its row has its venue order id) that
          executed while no process of the run was watching: no fill of it
          reaches the engine, and after a restart nothing maps the order to
          its entry.

        The request is stored
        (:meth:`~pynecore.core.broker.storage.RunContext.request_execution_hold`)
        and the engine takes it at its next sync: a pending row gets
        ``order_id`` and the ``confirmed`` state (nothing is sent again), a park
        of the row is retired, and the entry is held for its execution over
        ``order_id``, with or without its Pine intent active; a re-declared
        entry adopts the held order instead of being sent afresh. From then on
        the held-execution recovery owns it: new entries are blocked (cause
        ``fill_evidence:<intent key>``), the engine reads the order's execution
        with :meth:`fetch_order_execution` (``order_id``, no client order id)
        until it can book it, with no deadline, and the block ends once the
        book holds what the order executed and the venue holds what the book
        holds. A close or reversal the strategy asks for over the entry
        meanwhile closes the venue position as read from the venue, never more.

        The plugin owes the close of the position the execution opened: its
        ``CLOSE`` fills, labelled with the entry (``pine_id`` or
        ``from_entry``), with the venue's figures, whenever it knows them (one
        that arrives before the execution is booked waits for it). Without
        them the engine closes the handed-over exposure the venue no longer
        holds out by itself after the fill-report grace, at the entries'
        average price (commission-only, approximate P&L; audited as
        ``held_execution_close_adopted``), and a close fill delivered later
        re-prices that close.

        Called outside every store transaction, so the request commits on its
        own. Asking again for the same row replaces the request.

        :param client_order_id: The entry row's client order id.
        :param order_id: The venue order id the execution is read under
            (:meth:`fetch_order_execution` gets it, with no client order id).
        :return: ``True`` once the request is stored; ``False`` without a store,
            when the row is no live entry row the hold applies to (it was
            settled meanwhile, logged), or when the store write failed
            (logged; ask again on a later pass).
        """
        store_ctx = self.store_ctx
        if store_ctx is None:
            return False
        try:
            store_ctx.request_execution_hold(client_order_id, order_id)
        except ValueError as exc:
            logger.warning("execution hold not requested: %s", exc)
            return False
        except sqlite3.Error as exc:
            logger.warning("execution hold of %s on venue order %s not stored (%s: %s); "
                           "ask again", client_order_id, order_id, type(exc).__name__, exc)
            return False
        return True

    def report_external_intervention(
            self,
            reason: str,
            context: dict | None = None,
            *,
            client_order_id: str | None = None,
            exchange_order_id: str | None = None,
            changed_at_ms: int | None = None,
    ) -> None:
        """Report that someone else changed a bot-owned order or position.

        Call it when the venue proves an intervention the bot did not make: a
        moved or removed SL/TP, a manual close of a bot position. Venue-caused
        changes (a TP/SL fill, a stop-out, a liquidation, a reduce-only
        squeeze) and the bot's own writes must never be reported. The
        configured :attr:`on_unexpected_cancel` policy decides the reaction,
        exactly as for an unexpected cancel: ``stop`` latches the
        external-intervention quarantine through :attr:`quarantine_sink`,
        ``ignore`` / ``re_place`` only write an ``external_intervention_*``
        audit event, and ``stop`` without a working sink raises the
        fail-safe signal the engine latches the same quarantine on.

        A change the venue dates at or before :attr:`operator_resume_ts_ms` was
        accepted by the operator's resume: it is logged as a WARNING and
        audited (``external_intervention_accepted_by_resume``), and no policy
        applies. The boundary is local wall-clock time, so a change made within
        the clock skew of the resume is judged by the venue's own clock.

        :param reason: Human-readable description, shown to the operator.
        :param context: Structured details for the quarantine record.
        :param client_order_id: The affected row's COID, for the audit event.
        :param exchange_order_id: The affected venue ref, for the audit event.
        :param changed_at_ms: The venue's time of the change (Unix ms), when
            known.
        :raises UnexpectedCancelError: When ``stop`` could not latch the
            quarantine through :attr:`quarantine_sink`.
        """
        store_ctx = self.store_ctx
        resume_ts_ms = self.operator_resume_ts_ms if changed_at_ms is not None else None
        if (changed_at_ms is not None and resume_ts_ms is not None
                and changed_at_ms <= resume_ts_ms):
            logger.warning(
                "external intervention dated %s, before the operator resume at %s, "
                "accepted: %s", changed_at_ms, resume_ts_ms, reason,
            )
            if store_ctx is not None:
                # noinspection PyBroadException
                try:
                    store_ctx.log_event(
                        'external_intervention_accepted_by_resume',
                        client_order_id=client_order_id,
                        exchange_order_id=exchange_order_id,
                        payload={'reason': reason, 'changed_at_ms': changed_at_ms,
                                 'resume_ts_ms': resume_ts_ms,
                                 'context': dict(context or {})},
                    )
                except Exception:
                    logger.exception("audit of an intervention accepted by the resume failed")
            return
        halt = resolve_unexpected_cancel_policy(
            self.on_unexpected_cancel,
            reason=reason,
            context={**(context or {}), 'policy': self.on_unexpected_cancel},
            request_quarantine=self.quarantine_sink,
            log_event=store_ctx.log_event if store_ctx is not None else None,
            client_order_id=client_order_id,
            exchange_order_id=exchange_order_id,
            audit_prefix='external_intervention',
        )
        if halt is not None:
            raise halt

    # === High-level order intents ===
    #
    # Every execute_* method takes a :class:`DispatchEnvelope` rather than a
    # bare intent.  The envelope carries the idempotency metadata the plugin
    # needs to allocate stable ``client_order_id`` values via
    # :meth:`DispatchEnvelope.client_order_id`.  The wrapped intent is on
    # ``envelope.intent`` with its original Pine-level fields intact.

    @abstractmethod
    async def execute_entry(self, envelope: 'DispatchEnvelope') -> list['ExchangeOrder']:
        """
        Open or add to a position.

        Maps to ``strategy.entry()`` and ``strategy.order()``. ``envelope.intent``
        is the :class:`~pynecore.core.broker.models.EntryIntent`. Use
        ``envelope.client_order_id(KIND_ENTRY)`` for the exchange-side client id.

        | Pine params         | order_type   | limit    | stop     |
        |---------------------|--------------|----------|----------|
        | no limit, no stop   | MARKET       | None     | None     |
        | limit only          | LIMIT        | price    | None     |
        | stop only           | STOP         | None     | trigger  |

        | stop and limit      | LIMIT        | price    | trigger  |

        The last row is a stop-limit order: nothing fills before the stop
        triggers, then it is a plain LIMIT. A plugin receives it only when it
        declares :attr:`~ExchangeCapabilities.stop_limit_order`
        ``NATIVE``; on any other venue the engine watches the stop itself and
        sends the plain LIMIT (``triggered_entry``) when it triggers.
        """

    @abstractmethod
    async def execute_exit(self, envelope: 'DispatchEnvelope') -> list['ExchangeOrder']:
        """
        Exit (reduce) a position.  OCA REDUCE semantics expected.

        Maps to ``strategy.exit()``. ``envelope.intent`` is the
        :class:`~pynecore.core.broker.models.ExitIntent`. Allocate per-leg client ids via
        ``envelope.client_order_id(KIND_EXIT_TP)`` and
        ``envelope.client_order_id(KIND_EXIT_SL)``.

        The plugin decides HOW to implement the TP+SL bracket on its exchange:
        native bracket orders, separate orders with monitoring, etc.

        MUST handle: partial fill on one leg adjusts the other.  If the
        exchange cannot support a required combination, raise
        :class:`ExchangeCapabilityError`.
        """

    @abstractmethod
    async def execute_close(self, envelope: 'DispatchEnvelope') -> 'ExchangeOrder':
        """
        Close a position with a market order.

        Maps to ``strategy.close()`` / ``strategy.close_all()``. Use
        ``envelope.client_order_id(KIND_CLOSE)`` for the exchange-side id.

        Return the order as the venue answered it: ``FILLED`` only when the
        answer reports the close executed. A software partial-bracket close
        (``synthetic_kind='partial_trigger'``) answered otherwise is held by
        the engine and settled from the journal under that client order id:
        a filled row or a ``confirmed`` event (executed), the
        :data:`~pynecore.core.broker.store_helpers.CLOSE_ENDED_PARTIALLY_EVENT`
        mark with the executed quantity, the uniform "ended with zero fill"
        mark :data:`~pynecore.core.broker.store_helpers.CLOSE_ENDED_UNFILLED_EVENT`
        (the venue's own final executed quantity is zero; the row keeps its
        state), or a venue refusal
        (:func:`~pynecore.core.broker.store_helpers.is_proven_refusal`).
        Journal each ending once, from the venue's terminal figures.
        """

    @abstractmethod
    async def execute_cancel(self, envelope: 'DispatchEnvelope') -> bool:
        """
        Cancel pending order(s).  Returns ``True`` if cancelled.

        ``envelope.intent`` is the :class:`CancelIntent`. The canonical cancel
        id (``envelope.client_order_id(KIND_CANCEL)``) is primarily useful for
        audit and retry correlation — the actual exchange call typically
        references the existing order by its exchange-side id.
        """

    async def execute_cancel_with_outcome(
            self, envelope: 'DispatchEnvelope',
    ) -> CancelDispositionOutcome:
        """
        Cancel pending order(s) and return a normalized disposition outcome.

        Used by the sync engine's cancel-tentative state machine to drive
        ``reconcile()``'s idempotent cancel-retry loop forward without
        making broker-specific assumptions (e.g., what HTTP 404 means).
        Each plugin override classifies its exchange-side responses into
        the six :class:`CancelDispositionOutcome` categories.

        The default implementation maps the existing :meth:`execute_cancel`
        contract conservatively to
        :attr:`CancelDispositionOutcome.UNKNOWN`:

        - ``execute_cancel`` returns ``True`` →
          :attr:`CancelDispositionOutcome.UNKNOWN`
        - ``execute_cancel`` returns ``False`` →
          :attr:`CancelDispositionOutcome.UNKNOWN`
        - ``execute_cancel`` raises
          :class:`~pynecore.core.broker.exceptions.OrderDispositionUnknownError` →
          :attr:`CancelDispositionOutcome.UNKNOWN`
        - Any other exception propagates.

        Both boolean outcomes collapse to ``UNKNOWN`` because the bool-only
        :meth:`execute_cancel` contract cannot disambiguate the four terminal
        cancel dispositions safely:

        - ``True`` can mean a confirmed cancel OR a benign no-op (no live row
          matched: the parent may have already filled, leaving an open
          position the engine must keep tracking). Mapping ``True`` to
          :attr:`CancelDispositionOutcome.CANCEL_CONFIRMED` would let the
          sync engine abort the partial-bracket legs of a freshly filled
          parent — exactly the opposite of the intended safety behaviour.
        - ``False`` means *"cancel did not land"* (still pending), the
          opposite of the ``STILL_OPEN`` enum semantic, which the sync
          engine treats like a confirmed cancel (legs aborted, mapping
          dropped).

        ``UNKNOWN`` keeps the cancel-tentative armed; the engine retries on
        the next ``reconcile()`` (or resolves via a broker-pushed FILL /
        CANCEL event in the meantime), so progress still happens.

        ``CANCEL_CONFIRMED``, ``ALREADY_FILLED``, ``TOO_LATE_TO_CANCEL``,
        ``STILL_OPEN`` and ``FILLED_AND_CLOSED`` outcomes are reachable ONLY
        via plugin override — the default cannot disambiguate them from the
        bool-only contract. Plugins that can read the exchange's post-cancel
        disposition (activity history, position diff) SHOULD override and
        emit the more precise outcome.

        :attr:`CancelDispositionOutcome.ALREADY_FILLED` tells the engine the
        order filled into a position that is still open: it restores the
        partial-bracket protection onto that position. An order that filled
        and whose position has closed since — both the fill and the close
        already booked, typically by an earlier process — has no open
        position to protect: report
        :attr:`CancelDispositionOutcome.FILLED_AND_CLOSED`, which the engine
        resolves like a confirmed cancel (nothing restored, nothing booked,
        no restart re-arm). Report it only when the plugin's own records
        prove both the fill and the close; anything less stays
        :attr:`CancelDispositionOutcome.UNKNOWN`.

        :param envelope: Dispatch envelope around the
            :class:`CancelIntent`; ``envelope.intent`` is the cancel
            request, ``envelope.client_order_id(KIND_CANCEL)`` is the
            audit-correlation id.
        :return: Normalized cancel disposition outcome.
        """
        try:
            await self.execute_cancel(envelope)
        except OrderDispositionUnknownError:
            return CancelDispositionOutcome.UNKNOWN
        return CancelDispositionOutcome.UNKNOWN

    async def execute_cancel_all(self, symbol: str | None = None) -> int:
        """Cancel all open orders.  Returns the count cancelled."""
        raise ExchangeCapabilityError("Bulk cancel not supported")

    # === Defensive-close recovery (bracket attach reject) ===

    def get_residual_orders_after_bracket_attach_reject(
            self, context: 'BracketAttachRejectContext',
    ) -> list[str]:
        """Enumerate broker-side orders the engine must cancel as part of
        defensive recovery after a bracket attach reject.

        Called by the engine's defensive-close path (see
        :class:`~pynecore.core.broker.exceptions.BracketAttachAfterFillRejectedError`
        and the ``defensive-close-pending-lifecycle`` design dossier)
        after the engine has dispatched the defensive close. The returned
        broker-side refs are passed back one-by-one to
        :meth:`cancel_broker_order_ref`.

        Default implementation returns an empty list. Plugins that
        raise :class:`~pynecore.core.broker.exceptions.BracketAttachAfterFillRejectedError`
        MUST override this method when their execution model can leave residual
        cancellable orders, namely:

        - Residual unfilled portion of a partial-fill parent entry that
          is NOT auto-cancelled by the exchange when the bracket attach
          fails.
        - Separate TP/SL order entities (when the exchange does not use
          position-attached protective levels).

        Implementations MUST be safe to call repeatedly with the same
        context — startup replay invokes it again so terminal orders may
        legitimately drop out of the list between calls.

        :param context: Recovery context built from the raised
            :class:`~pynecore.core.broker.exceptions.BracketAttachAfterFillRejectedError`.
        :return: List of exchange-native order refs to cancel. Empty by
            default; the engine treats an empty list as "no residual
            cleanup required".
        """
        return []

    async def cancel_broker_order_ref(self, ref: str) -> None:
        """Cancel a broker-side order by its raw exchange ref.

        Used by engine-internal recovery flows that operate on refs
        outside the Pine intent system — currently the defensive-close
        residual-cancel loop after a
        :class:`~pynecore.core.broker.exceptions.BracketAttachAfterFillRejectedError`.

        **Idempotency contract** (MUST be honoured by every plugin that
        overrides this method):

        - "not found" / "already cancelled" / "already filled" responses
          from the exchange MUST be normalized to a successful no-op
          return (NO exception).
        - Transient connectivity failures MUST raise
          :class:`~pynecore.core.broker.exceptions.ExchangeConnectionError`
          or
          :class:`~pynecore.core.broker.exceptions.OrderDispositionUnknownError`
          so the engine can retry on the next reconcile / restart.
        - Any other exchange-side rejection (e.g.
          :class:`~pynecore.core.broker.exceptions.ExchangeOrderRejectedError`)
          MUST propagate — the engine keeps the cleanup pending, retries it
          on the next reconcile and blocks new entries until it is done.

        The default implementation raises :class:`NotImplementedError`
        — plugins that return non-empty lists from
        :meth:`get_residual_orders_after_bracket_attach_reject` MUST
        also override this method.
        """
        raise NotImplementedError(
            "cancel_broker_order_ref() must be overridden by plugins that "
            "return non-empty lists from "
            "get_residual_orders_after_bracket_attach_reject()"
        )

    async def clear_attached_stop(self, client_order_id: str) -> bool:
        """Remove the stop loss an entry order carried from the position it opened.

        The engine calls it when the script withdrew the exit the stop came from
        before that exit reached the venue. Repeating it is harmless: a stop or a
        position that is already gone counts as removed.

        :param client_order_id: The id the entry was sent under; its journal row
            holds the stop (:func:`~pynecore.core.broker.attached_stop.attached_stop_of`).
        :return: ``True`` once the position is seen without the stop, ``False``
            to be asked again on the next sync.
        :raises NotImplementedError: Unless overridden. A plugin that declares
            :attr:`~ExchangeCapabilities.market_entry_stop` must override it.
        """
        raise NotImplementedError(
            "clear_attached_stop() must be overridden by plugins that declare "
            "market_entry_stop"
        )

    def note_own_cancel_sent(
            self, intent: CancelIntent | None = None, *, refs: Collection[str] = (),
    ) -> None:
        """Note on the journal that the plugin is about to cancel bot orders itself.

        The sync engine notes the cancels it dispatches, and the default
        :meth:`modify_entry` / :meth:`modify_exit` note theirs. A plugin calls
        this right before every other cancel it sends on its own account (its
        own cancel-and-replace, the rollback of a half-placed bracket), so that
        a cancel whose answer is lost is never taken for someone else's
        (:func:`~pynecore.core.broker.disappearance.note_own_cancel`). A failed
        store write is logged and does not hold the cancel back.

        :param intent: The cancel intent, when there is one.
        :param refs: Client or venue order ids of the orders being cancelled.
        """
        if self.store_ctx is None:
            return
        try:
            note_own_cancel(self.store_ctx, intent=intent, refs=refs)
        except sqlite3.Error:
            logger.exception("the own cancel of %s could not be noted", intent or list(refs))

    # === Modify (upsert/replace) ===

    async def modify_entry(
            self, old: 'DispatchEnvelope', new: 'DispatchEnvelope',
    ) -> list['ExchangeOrder']:
        """
        Modify an existing entry order (price/qty changed).

        Default implementation: cancel + execute.  Plugin authors SHOULD
        override with an atomic amend when the exchange supports it.
        """
        cancel_envelope = DispatchEnvelope(
            intent=CancelIntent(
                pine_id=old.intent.pine_id,
                symbol=old.intent.symbol,
            ),
            run_tag=new.run_tag,
            bar_ts_ms=new.bar_ts_ms,
            retry_seq=new.retry_seq,
            coid_max_len=new.coid_max_len,
        )
        assert isinstance(cancel_envelope.intent, CancelIntent)
        self.note_own_cancel_sent(cancel_envelope.intent)
        await self.execute_cancel(cancel_envelope)
        return await self.execute_entry(new)

    async def modify_exit(
            self, old: 'DispatchEnvelope', new: 'DispatchEnvelope',
    ) -> list['ExchangeOrder']:
        """
        Modify an existing exit bracket (TP/SL price changed).

        Default: cancel + new.  This opens a window without protection —
        plugin authors SHOULD override with an atomic amend when the
        exchange supports it (``editOrder``, Bybit amend, etc.).
        """
        old_exit = old.intent
        cancel_envelope = DispatchEnvelope(
            intent=CancelIntent(
                pine_id=old_exit.pine_id,
                symbol=old_exit.symbol,
                from_entry=getattr(old_exit, 'from_entry', None),
            ),
            run_tag=new.run_tag,
            bar_ts_ms=new.bar_ts_ms,
            retry_seq=new.retry_seq,
            coid_max_len=new.coid_max_len,
        )
        assert isinstance(cancel_envelope.intent, CancelIntent)
        self.note_own_cancel_sent(cancel_envelope.intent)
        await self.execute_cancel(cancel_envelope)
        return await self.execute_exit(new)

    # === State queries ===

    @abstractmethod
    async def get_open_orders(self, symbol: str | None = None) -> list['ExchangeOrder']:
        """Fetch all open orders from the exchange."""

    @abstractmethod
    async def get_position(self, symbol: str) -> 'ExchangePosition | None':
        """Fetch the current position for ``symbol``.

        ``None`` means "no position exists for this symbol" and the engine
        treats it as an **authoritative flat**: the startup ``reconcile``
        adopts it unconditionally (a restart over ``None`` starts flat), and
        the periodic ``reconcile`` reads a held-position → ``None``
        transition as an external flatten. Returning ``None`` merely because
        the venue has no native position *object* is therefore wrong — after
        a restart the engine would forget the open exposure and double-open
        on the first entry signal.

        Spot venues MUST synthesize an :class:`ExchangePosition` from the
        plugin's own persisted fill ledger (net base inventory as ``size``,
        ledger VWAP as ``entry_price``, mark-to-market ``unrealized_pnl``,
        ``leverage=1.0``) and may return ``None`` only when the bot's net
        inventory is genuinely flat.
        """

    @abstractmethod
    async def get_balance(self) -> dict[str, float]:
        """Get available balance per currency."""

    @abstractmethod
    async def fetch_order_execution(
            self, order_id: str | None, client_order_id: str | None,
    ) -> 'OrderExecution | None':
        """Read what the venue executed of one order, from its order and execution history.

        The engine's own recovery, with no human involved: it calls this,
        with a backoff capped at a few minutes and no deadline, for an order
        whose execution the stream never delivered:

        - an entry whose terminal event did not carry the executed quantity,
          or whose reported execution was never followed by its fill (the
          fill-evidence hold, ``OrderSyncEngine._recover_held_executions``);
        - a partial-bracket close whose outcome no journal record shows
          (looked up by ``client_order_id`` only).

        Return the venue's record (:class:`~pynecore.core.broker.models.OrderExecution`):
        the order with its cumulative ``filled_qty`` (``filled_qty_known``
        ``True``), ``average_fill_price`` and cumulative ``fee``, and, when the
        venue keeps them, every execution as the fill events the stream would
        have delivered, with the SAME ``fill_id`` the stream uses (the engine
        takes a fill id once, so a late stream delivery of the same execution
        is not booked twice). A venue that keeps only totals returns
        ``fills=None``: the engine then books an order nothing of which is
        booked yet at the venue's average price, and only that (a partly
        booked order needs the executions; the average alone does not give
        the price of the rest). ``journal_fill_qty`` must be in the unit
        ``filled_qty`` is in; a plugin whose position unit differs from it
        (a fee-net spot fill, an inverse contract) returns the executions.
        Set ``fee_reported=False`` when the venue does not report the
        commission: the engine books the execution with the fee marked
        unreported, never as a silent zero.

        Return ``OrderExecution(order=None)`` only when the venue proves no
        order exists under the ids (it never reached the venue). Return
        ``None`` when the venue cannot answer now (the engine asks again
        later). Raise to report a failed read (the engine asks again later).

        Read-only: never write to the venue here. Called on the engine's
        thread through the plugin's event loop, under every quarantine kind.

        Every plugin implements it: it is the bot's only way out of a lost
        execution without a human.

        :param order_id: The venue order id, ``None`` when only the client
            order id is known.
        :param client_order_id: The client order id the order was sent with,
            ``None`` when unknown.
        :return: The venue's record, or ``None`` when it cannot answer now.
        """

    async def get_quote(self, symbol: str) -> 'Quote | None':
        """Read the venue's current bid and ask for ``symbol``, fresh.

        The engine reads it before it sends a limit entry the venue refused as
        marketable at market: the market order may only go while the quote is
        still on the limit's good side (a buy's ask at or below the limit, a
        sell's bid at or above it), as a limit never fills beyond its price.

        A plugin whose venue refuses a marketable limit order implements it as
        a fresh read, not a cached stream value. The default ``None`` means the
        quote is unknown: the engine then never sends such an entry at market.
        """
        return None

    async def fetch_venue_time(self) -> 'VenueTime | None':
        """Read the venue's clock once, fresh.

        The core measures the local clock against it at startup and
        periodically while the run lasts
        (:class:`~pynecore.core.broker.clock_guard.VenueClockGuard`): a live bot
        needs an NTP-synchronised clock, and a bot whose clock is off is refused
        or kept from new entries. The core times the call itself and calls it
        several times in a row (one uncounted warm-up read first, then the
        counted ones), so make one request and return its answer: no cache, no
        stream value, no retry, no write. Use an unsigned request where the
        venue has one, so the read works with a skewed clock too. Set
        :attr:`~VenueTime.resolution_ms` to the granularity the venue truncates
        its time to (``1000`` for a seconds-only source); never round the time
        yourself.

        Raise :class:`~pynecore.core.broker.exceptions.ExchangeConnectionError`
        for a transient fault (a startup that holds nothing on the venue waits
        until the venue answers, one that holds something starts with its new
        entries blocked); any other exception counts as a failed read. The default ``None`` means
        the venue gives no time: the run starts with a WARNING that its clock is
        not verified, and :attr:`venue_clock_bound_ms` always answers ``None``.
        """
        return None

    # === Live order stream ===

    def watch_orders(self) -> AsyncIterator['OrderEvent']:
        """
        Stream order status updates.

        If not implemented, the framework polls :meth:`get_open_orders` on
        each bar.  Return an async iterator of :class:`OrderEvent` objects;
        the plugin is responsible for filling in the Pine identity fields
        (``pine_id``, ``from_entry``, ``leg_type``) on each event.

        The stream is the only channel through which the engine learns
        about broker-side state transitions, and the plugin is free to
        emit *synthesised* events alongside any native exchange feed:

        - A ``cancelled`` event for a bot-owned order the plugin itself
          observed disappearing (e.g. via an internal ``/positions`` +
          ``/workingorders`` poll past a grace window) — the engine's
          event router pops the matching ``_order_mapping`` entry exactly
          as it would for a native cancel.
        - Recovery events that backfill state missed during a network
          drop or restart, before the native stream catches up.

        Events may therefore arrive late or out of order. An exit-leg fill
        (close, TP, SL, trailing) that would not reduce the booked position is
        never booked as a new one: exit legs are reduce-only on the venue
        (:attr:`ExchangeCapabilities.reduce_only`), so the engine settles such
        a fill against :meth:`get_position` instead. A fill that opened
        exposure must carry ``LegType.ENTRY``.

        A plugin whose quarantine hook could not latch a confirmed
        disappearance raises
        :class:`~pynecore.core.broker.exceptions.UnexpectedCancelError`
        from the same generator: the engine latches the external-intervention
        quarantine on the broker thread and reopens the stream, and the
        process stays alive.
        """
        raise NotImplementedError

    # === Exception mapping ===

    def _map_exception(self, raw: Exception) -> BrokerError | None:
        """Translate a raw exchange-SDK exception into the broker taxonomy.

        Utility hook for plugin authors — **not** called by the sync engine
        directly. Plugin ``execute_*`` implementations wrap their SDK calls in
        try/except and delegate classification here so exchange-specific
        knowledge stays in one place. Default implementation only handles
        stdlib exceptions common to every plugin: a concrete plugin should
        override to layer in its SDK's error types (``ccxt.AuthenticationError``,
        IB ``errorCode``, etc.) and return ``None`` for anything it doesn't
        recognise so the caller re-raises the original.

        :returns: A :class:`BrokerError` subclass instance if ``raw`` can be
            classified, or ``None`` if the plugin should re-raise as-is.
        """
        if isinstance(raw, ConnectionError):
            return ExchangeConnectionError(str(raw) or "Connection lost")
        return None

    # === Quantity grid ===

    def least_tradable_qty(self, price: float) -> float:
        """Smallest quantity one venue order can trade at ``price``.

        In the units the plugin reports fills in (the engine's base units).
        The position book never leaves a partially closed trade a remainder
        below it while another trade is open: no order could close that
        remainder on its own, so it is spread over the open trades and no exit
        is ever resized to it. Called synchronously while a fill is booked, so
        it must not do I/O.

        :param price: The price the quantity would trade at.
        :return: The least tradable quantity; ``0.0`` (the default) keeps
            every remainder where it is.
        """
        return 0.0

    # === Capabilities ===

    @abstractmethod
    def get_capabilities(self) -> 'ExchangeCapabilities':
        """
        Declare what the exchange supports.

        Called once at startup for validation against script requirements
        (see :func:`~pynecore.core.broker.validation.validate_at_startup`).

        Each field is a :class:`~pynecore.core.broker.models.CapabilityLevel`:
        ``UNSUPPORTED`` (rejects scripts that need it),
        ``SOFTWARE`` / ``PARTIAL_NATIVE`` / ``NATIVE`` (all pass validation,
        the level is a diagnostic). The sync engine reads ``NATIVE`` as
        "exchange is authoritative; suppress my fallback" for ``oca_cancel``
        and ``tp_sl_bracket``.
        """
