"""
Position tracking for live broker trading.

:class:`BrokerPosition` extends :class:`~pynecore.lib.strategy.PositionBase`
with no simulation logic — the exchange is the source of truth for fills,
prices, fees, and margin state.
"""
from __future__ import annotations

import copy
import json
import math
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

from pynecore import lib
from pynecore.core.broker.intent_builder import CLOSE_ALL_EXIT_ID, CLOSE_EXIT_ID_PREFIX
from pynecore.core.broker.models import (
    ExchangeOrder,
    LegType,
    OrderEvent,
    OrderStatus,
    OrderType,
)
from pynecore.core.broker.strategy_state import (
    STRATEGY_STATE_VERSION,
    BarIndexRemap,
    closed_trade_stats_from_payload,
    closed_trade_stats_to_payload,
    decode_float,
    decode_int,
    encode_float,
    trade_anchor_of_payload,
    trade_from_payload,
    trade_to_payload,
)
from pynecore.core import closed_trade_stats as _trade_stats
from pynecore.core.closed_trade_stats import ClosedTradeStats
from pynecore.lib.log import broker_error as _blog_error
from pynecore.lib.log import broker_info as _blog_info
from pynecore.lib.log import broker_warning as _blog_warning
from pynecore.lib.strategy import PositionBase, Trade
# noinspection PyProtectedMember
from pynecore.lib.strategy import _EntryBinding
from pynecore.types.na import na_float
from pynecore.types.strategy import ADOPTED_STARTUP_ENTRY_ID

if TYPE_CHECKING:
    from pynecore.lib.strategy import direction
    # noinspection PyProtectedMember
    from pynecore.lib.strategy import Order, _ExitOrderKey
    from pynecore.types.strategy import QtyType

__all__ = ['BrokerPosition', 'CloseExcess', 'EntryBookSnapshot', 'ProvisionalClose',
           'RecoveredExecution']

#: How many fills the position remembers the trades of, for a fee reported
#: after them (:meth:`BrokerPosition.book_fill_fee`). A fee arrives close
#: behind its fill, so fills thousands old need no exact attribution.
_FEE_TARGETS_CAP = 8192

# Legs that only ever reduce exposure: the plugin contract requires reduce-only
# delivery for them (``ExchangeCapabilities.reduce_only``)
_EXIT_LEG_TYPES = frozenset((
    LegType.CLOSE, LegType.TAKE_PROFIT, LegType.STOP_LOSS, LegType.TRAILING_STOP,
))
# The legs of a ``strategy.exit`` bracket: a fill settles the bindings of the
# leg's ``from_entry``
_BOUND_LEG_TYPES = frozenset((
    LegType.TAKE_PROFIT, LegType.STOP_LOSS, LegType.TRAILING_STOP,
))

# The aggregates of the strategy statistics a restart restores
# (:meth:`BrokerPosition.strategy_state_payload`), by type. The size, the average
# price, the open profit and the open commission are not among them: the venue
# and the open trades give those.
_STATE_FLOAT_FIELDS = (
    'netprofit', 'grossprofit', 'grossloss',
    'max_drawdown', 'max_drawdown_percent', 'max_runup', 'max_runup_percent',
    'max_equity', 'min_equity',
    'max_contracts_held_long', 'max_contracts_held_short',
    'sum_profit_ratio', 'sum_win_profit_ratio', 'sum_loss_profit_ratio',
    'risk_last_day_equity', 'risk_intraday_start_equity',
)
_STATE_INT_FIELDS = (
    'eventrades', 'wintrades', 'losstrades', 'closed_trades_count',
    'risk_cons_loss_days', 'risk_last_trading_day', 'risk_intraday_filled_orders',
    'risk_halt_day',
)
# The aggregates the mark-to-market moves on every price, written at most once a
# bar unless a fill changed the statistics too.
_STATE_MARK_FIELDS = frozenset((
    'max_drawdown', 'max_drawdown_percent', 'max_runup', 'max_runup_percent',
    'max_equity', 'min_equity',
))
# A NaN or infinity is stored as ``null``: what it reads back as.
_STATE_MISSING = {'max_equity': -float("inf"), 'min_equity': float("inf")}
# The trade fields the mark-to-market moves.
_TRADE_MARK_FIELDS = ('profit', 'profit_percent', 'bar_anchor')


def _bar_index_at(time_ms: int) -> int | None:
    """The index of the bar of this run that ``time_ms`` (epoch ms) falls in.

    The last bar that opened at or before it, among the recent bars whose open
    times the runner keeps (``lib._bar_opens``). ``None`` when no bar ran yet,
    the time is in the current bar or later, or it is older than the bars
    kept: the current bar then stands for it.
    """
    # noinspection PyProtectedMember
    if int(lib._time) <= 0 or time_ms >= int(lib._time):
        return None
    current = int(getattr(lib, 'bar_index', 0))
    # noinspection PyProtectedMember
    opens, size = lib._bar_opens, lib._BAR_OPENS_SIZE
    for index in range(current - 1, max(-1, current - size), -1):
        opened = opens[index % size]
        if 0 < opened <= time_ms:
            return index
    return None


@dataclass(frozen=True, slots=True)
class EntryBookSnapshot:
    """A binding book read back from the store (:meth:`BrokerPosition.parse_entry_book_snapshot`).

    :ivar size: The position size the book was written for.
    :ivar entry_seq: The binding sequence counter at the time.
    :ivar faithful: Whether every binding was opened by a fill
        (:attr:`~BrokerPosition.book_faithful`).
    :ivar written_ms: Wall-clock time of the write, epoch milliseconds.
    :ivar bindings: The open bindings, oldest first.
    :ivar order_bindings: Venue order id -> index into :attr:`bindings` of the
        binding a further slice of that order grows.
    :ivar fill_cursors: Client / venue order id -> the most the book had
        taken in of that order (:meth:`BrokerPosition.fill_cursor`).
    :ivar close_excess: The parts of venue closes the book could not take in
        yet (:meth:`BrokerPosition.note_close_excess`).
    :ivar recovered_executions: The executions booked from the venue's order
        totals whose own fills the stream may still deliver
        (:meth:`BrokerPosition.note_recovered_execution`).
    """
    size: float
    entry_seq: int
    faithful: bool
    written_ms: int
    bindings: tuple[_EntryBinding, ...]
    order_bindings: dict[str, int]
    fill_cursors: dict[str, float]
    close_excess: tuple[CloseExcess, ...]
    recovered_executions: tuple['RecoveredExecution', ...]


@dataclass(slots=True)
class RecoveredExecution:
    """An execution the book took from the venue's order totals, not from its own fills.

    The sync engine read an entry's order from the venue after its stream
    never delivered the execution, and booked the order's executed quantity
    as one fill at the venue's average price. The stream may still deliver the
    order's own fills, under other fill ids: each takes up this quantity
    instead of being booked again (:meth:`BrokerPosition.absorb_recovered_execution`).

    :ivar order_ids: The order's client and venue order ids.
    :ivar qty: The quantity (journal unit) a later fill of the order still
        takes up, positive.
    :ivar timestamp: When the totals were booked, epoch seconds; a record
        older than :data:`RECOVERED_EXECUTION_KEEP_S` is dropped.
    """
    order_ids: tuple[str, ...]
    qty: float
    timestamp: float


#: How long the book keeps a :class:`RecoveredExecution` for a late stream
#: fill of its order: a week, far beyond any delivery lag.
RECOVERED_EXECUTION_KEEP_S = 7 * 24 * 3600.0


@dataclass(slots=True)
class CloseExcess:
    """The part of a venue close that closed more than the book held.

    An entry's order ended at the venue without the venue's executed quantity,
    so the book does not hold all of what it executed, and the venue close the
    sync engine sent over it closed that execution too. The book books the
    close only up to what it holds; the rest waits here and closes the entry's
    own late fill when it arrives (:meth:`BrokerPosition.take_close_excess`),
    at the venue close's price, so the round trip is booked with both real
    prices and the book never goes past flat.

    :ivar order_ids: The venue order ids of the entries whose execution the
        close took; a fill of any of them takes from this excess.
    :ivar qty: The quantity still to close, positive.
    :ivar price: The venue close's fill price.
    :ivar fee: The part of the venue close's fee that belongs to :attr:`qty`.
    :ivar timestamp: The venue close's fill time, epoch seconds.
    """
    order_ids: tuple[str, ...]
    qty: float
    price: float
    fee: float
    timestamp: float


@dataclass(slots=True)
class _FeeTarget:
    """The trades one booked fill charged its fee to (:meth:`BrokerPosition.book_fill_fee`).

    :ivar trades: Each trade the fill opened or closed, with the share of the
        fill's fee it took and whether the fill opened it (an entry, or the
        new side of a reversal) rather than closed it, in the order the fill
        booked them. A trade the fill opened that a later fill closes in part
        is split here as well (:meth:`BrokerPosition._split_fee_targets`), so
        the closed piece keeps its share.
    :ivar close_profit: The realized profit the closing fill is counted with
        in the win / loss counters; ``None`` for a fill that closed nothing.
    """
    trades: list[tuple[Trade, float, bool]] = field(default_factory=list)
    close_profit: float | None = None


@dataclass(slots=True)
class ProvisionalClose:
    """A close booked at an estimated price, with no fill of its own.

    The sync engine books a venue reduction nobody reported this way
    (:meth:`BrokerPosition.record_provisional_close`). A late fill that turns
    out to be that reduction moves the booked trades to its own price
    (:meth:`BrokerPosition.reprice_provisional_closes`).

    :ivar price: The estimated exit price the close was booked at.
    :ivar trades: The closed trades it booked, FIFO order.
    :ivar unpriced: Per trade, the quantity still booked at :attr:`price`.
    :ivar entry_commissions: Per trade, its entry commission (the close itself
        carries no fee).
    :ivar profit: The realized profit the close is counted with in the win /
        loss counters, re-priced parts included.
    :ivar count_base: :attr:`BrokerPosition.closed_trades_count` before the close.
    :ivar booked_ms: When the close was booked. A re-priced trade takes the
        fill's time as its exit time, this stays.
    """
    price: float
    trades: list[Trade]
    unpriced: list[float]
    entry_commissions: list[float]
    profit: float
    count_base: int
    booked_ms: int


class BrokerPosition(PositionBase):
    """
    Position state tracker for live broker trading.

    The exchange determines fills, prices, fees, and margin state;
    :meth:`record_fill` consumes :class:`OrderEvent` objects emitted by a
    :class:`~pynecore.core.plugin.broker.BrokerPlugin` and updates the
    local view of the position accordingly.

    Trades are tracked FIFO: the first entry filled is the first closed
    when the position is reduced, matching TradingView default semantics.

    Beside the trade rows the position keeps the simulator's binding book
    (:attr:`~BrokerPosition._entry_book`, see
    :class:`~pynecore.lib.strategy._EntryBinding`): one binding per entry fill,
    settled by the origin of each closing fill rather than FIFO. Its bound
    quantities add up to the position size.

    Note: margin, liquidation price, and fee currency conversion are all
    handled by the exchange. This class only records what the exchange
    tells it.
    """

    __slots__ = (
        'size', 'sign', 'avg_price',
        'netprofit', 'openprofit', 'grossprofit', 'grossloss',
        'open_commission',
        'eventrades', 'wintrades', 'losstrades',
        'closed_trades_count', '_closed_trade_stats',
        'max_drawdown', 'max_drawdown_percent', 'max_runup', 'max_runup_percent',
        'max_equity', 'min_equity',
        'max_contracts_held_long', 'max_contracts_held_short',
        'sum_profit_ratio', 'sum_win_profit_ratio', 'sum_loss_profit_ratio',
        'open_trades', 'closed_trades', 'new_closed_trades',
        'entry_orders', 'exit_orders',
        # The binding book (see :class:`~pynecore.lib.strategy._EntryBinding`):
        '_entry_book', '_entry_seq', '_order_bindings', 'last_spent_entry_ids',
        'book_faithful', '_fill_cursors', '_fill_places', '_fill_place_seq', 'book_moves',
        # Venue-close parts waiting for the late fill they close (see
        # :meth:`note_close_excess`):
        '_close_excess',
        # Executions booked from venue totals (see :meth:`note_recovered_execution`):
        '_recovered_executions',
        # Fill id -> the trades its fee went to (see :meth:`book_fill_fee`):
        '_fee_targets',
        # Per-evaluation set of close keys already seen this script run, so a
        # second same-key ``strategy.close()`` THIS evaluation nets onto the
        # first while a next-tick re-issue (calc_on_every_tick) replaces it.
        '_closes_this_eval',
        # Script cancels recorded while a restart has not rebuilt the book yet
        # (see :attr:`~BrokerPosition.restart_cancels`).
        'restart_cancels',
        # === Risk management state (mirrors SimPosition) ===
        # Configuration set by ``strategy.risk.*`` setters:
        'risk_allowed_direction',
        'risk_max_drawdown_value', 'risk_max_drawdown_type', 'risk_max_drawdown_alert',
        'risk_max_intraday_loss_value', 'risk_max_intraday_loss_type',
        'risk_max_intraday_loss_alert',
        'risk_max_cons_loss_days', 'risk_max_cons_loss_days_alert',
        'risk_max_intraday_filled_orders', 'risk_max_intraday_filled_orders_alert',
        'risk_max_position_size',
        # Runtime counters / day-rollover tracking:
        'risk_cons_loss_days', 'risk_last_trading_day', 'risk_last_day_equity',
        'risk_intraday_filled_orders', 'risk_intraday_start_equity',
        # The first bar of the current trading day (:meth:`_note_trading_day`):
        '_day_open',
        '_current_price',
        'least_tradable_qty',
        # === Strategy statistics persistence ===
        # The lowest closed-trade number changed since the last store write
        # (see :meth:`closed_trade_rows`):
        '_closed_dirty_from',
        # Restored trades the venue no longer holds, oldest first (see
        # :meth:`book_restart_held_close`), and whether the startup adoption may
        # still claim them (:meth:`reconstruct_parent_trade`):
        '_restored_held', '_restore_claims_open', '_restored_rank',
        # The stored open trades among them (:meth:`resume_restored_trades`):
        '_restored_open',
        # The restored trades whose bar indexes wait for the new numbering:
        'bar_remap',
        # The closed trades no longer listed in :attr:`closed_trades` that a
        # later fee or re-price may still change, oldest first, and the
        # statistics of every closed trade before them (see
        # :meth:`_rebuild_closed_trade_stats`):
        '_evicted', '_stats_base',
        # id(trade) -> the fill ids whose fee target holds the trade:
        '_fee_refs',
        # Restored trades closed out at their entry price, waiting for the
        # close fill that re-prices them, oldest first and no longer than
        # ``retention_ms`` (see :meth:`close_out_restored_held`):
        '_held_closed_out',
        # How long a closed trade stays listed after it closed (ms), ``None``
        # for ever (see :meth:`observe_bar`):
        'retention_ms',
    )

    def __init__(self) -> None:
        self.size: float = 0.0
        self.sign: float = 0.0
        self.avg_price = na_float

        self.netprofit: float = 0.0
        self.openprofit: float = 0.0
        self.grossprofit: float = 0.0
        self.grossloss: float = 0.0
        self.open_commission: float = 0.0

        self.eventrades: int = 0
        self.wintrades: int = 0
        self.losstrades: int = 0
        self.closed_trades_count: int = 0
        self._closed_trade_stats = ClosedTradeStats()
        self.max_drawdown: float = 0.0
        self.max_drawdown_percent: float = 0.0
        self.max_runup: float = 0.0
        self.max_runup_percent: float = 0.0
        self.max_contracts_held_long: float = 0.0
        self.max_contracts_held_short: float = 0.0
        self.sum_profit_ratio: float = 0.0
        self.sum_win_profit_ratio: float = 0.0
        self.sum_loss_profit_ratio: float = 0.0
        # Mark-to-market peak equity, used by ``_peak_equity`` for the
        # ``max_drawdown(percent_of_equity)`` threshold. Updated on every
        # :meth:`update_unrealized_pnl` and :meth:`record_fill` call.
        self.max_equity: float = -float("inf")
        # Mark-to-market trough, the run-up's low-water mark.
        self.min_equity: float = float("inf")

        self.open_trades: list[Trade] = []
        self.closed_trades: deque[Trade] = deque(maxlen=_trade_stats.STRATEGY_CLOSED_TRADES_LIMIT)
        self.new_closed_trades: list[Trade] = []
        # The binding book, one binding per entry fill, oldest first. The trade
        # rows above settle FIFO; a binding settles by the origin of the closing
        # fill (see :meth:`~BrokerPosition._settle_bindings`).
        self._entry_book: list[_EntryBinding] = []
        self._entry_seq: int = 0
        # Venue order id -> the binding its fills opened, so a further slice of
        # the same entry order grows that binding instead of adding one.
        self._order_bindings: dict[str, _EntryBinding] = {}
        # Entry ids of the bindings the last booked fill spent, oldest first.
        self.last_spent_entry_ids: list[str] = []
        # Whether every open binding was opened by a fill. A binding seeded
        # without one (an adopted parent, a rebuild from the trade rows) is
        # attributed FIFO, not by origin, so a missing binding proves nothing
        # about an entry until the book is flat again.
        self.book_faithful: bool = True
        # Client order id / venue order id -> the most a fill booked into
        # the book reported filled of that order (see
        # :meth:`~BrokerPosition.fill_cursor`): what a restart compares the
        # journal's fill cursors with to prove the stored book saw every fill.
        self._fill_cursors: dict[str, float] = {}
        # Client order id / venue order id -> the order's place in the order
        # the book opened its bindings in (see :meth:`~BrokerPosition.fill_places`),
        # and the last place given. Unlike the binding sequence it counts on
        # across processes of a run: the engine seeds it from the store.
        self._fill_places: dict[str, int] = {}
        self._fill_place_seq: int = 0
        # The parts of venue closes that closed an execution the book did not
        # hold yet, oldest first (see :meth:`note_close_excess`).
        self._close_excess: list[CloseExcess] = []
        # Executions booked from the venue's order totals whose own fills the
        # stream may still deliver (see :meth:`note_recovered_execution`).
        self._recovered_executions: list[RecoveredExecution] = []
        # How many times a booked fill or an unbooked reduction moved the
        # book in this process: a reading of the venue taken at one count is
        # comparable with the book only while the count stays the same.
        self.book_moves: int = 0
        # Fill id -> the trades the booked fill charged its fee to, newest
        # last, so a fee reported after the fill lands where the fill's own
        # fee did (:meth:`book_fill_fee`). Bounded by :data:`_FEE_TARGETS_CAP`.
        self._fee_targets: OrderedDict[str, _FeeTarget] = OrderedDict()
        # The venue's least tradable quantity at a price, in the book's units
        # (``BrokerPlugin.least_tradable_qty``); ``None`` keeps every remainder.
        self.least_tradable_qty: Callable[[float], float] | None = None

        self.entry_orders: dict[str | None, 'Order'] = {}
        # Composite key ``(exit_id, from_entry)`` mirrors
        # :class:`~pynecore.lib.strategy.SimPosition.exit_orders`. Single-field
        # keys collide on partial-TP fan-out (multiple exits for one entry)
        # and on ``from_entry=na`` fan-out (one exit_id, many per-entry rows).
        self.exit_orders: dict['_ExitOrderKey', 'Order'] = {}

        # Close keys (``(exit_id, order_id)``) already issued in the current
        # script evaluation; reset by :meth:`begin_evaluation`. See
        # :meth:`_add_order` for the same-eval netting it drives.
        self._closes_this_eval: set['_ExitOrderKey'] = set()
        # The ids a script cancelled (``None`` for ``strategy.cancel_all``)
        # while a restart has not rebuilt the persistent orders of the previous
        # process into this book yet, so the cancel finds nothing to remove.
        # ``None`` when nothing is recorded: the sync engine switches recording
        # on for a fresh process and, once it rebuilds the book, applies the
        # recorded cancels to the rebuilt orders and switches it off.
        self.restart_cancels: set[str | None] | None = None

        # === Risk management state ===
        # Configuration (filled by the ``strategy.risk.*`` setters via
        # ``__init__.py``'s shared lib-property bridge):
        self.risk_allowed_direction: 'direction.Direction | None' = None
        self.risk_max_drawdown_value: float | None = None
        self.risk_max_drawdown_type: 'QtyType | None' = None
        self.risk_max_drawdown_alert: str | None = None
        self.risk_max_intraday_loss_value: float | None = None
        self.risk_max_intraday_loss_type: 'QtyType | None' = None
        self.risk_max_intraday_loss_alert: str | None = None
        self.risk_max_cons_loss_days: int | None = None
        self.risk_max_cons_loss_days_alert: str | None = None
        self.risk_max_intraday_filled_orders: int | None = None
        self.risk_max_intraday_filled_orders_alert: str | None = None
        self.risk_max_position_size: float | None = None
        # Runtime counters / day-rollover tracking:
        self.risk_cons_loss_days: int = 0
        self.risk_last_trading_day: int = -1
        self.risk_last_day_equity: float = 0.0
        self.risk_intraday_filled_orders: int = 0
        self.risk_intraday_start_equity: float = 0.0
        self.risk_halt_trading: bool = False
        self.risk_halt_day: int = -1
        # ``(trading day, bar open time in epoch ms, open price)``
        self._day_open: tuple[int, int, float] | None = None

        self._current_price: float = 0.0

        # === Strategy statistics persistence ===
        self._closed_dirty_from: int | None = None
        self._restored_held: list[Trade] = []
        self._restore_claims_open: bool = False
        self._restored_open: tuple[Trade, ...] = ()
        # id(trade) -> its place among the restored trades, oldest first.
        self._restored_rank: dict[int, int] = {}
        self.bar_remap: BarIndexRemap | None = None
        self._evicted: deque[Trade] = deque()
        self._stats_base = ClosedTradeStats()
        self._fee_refs: dict[int, list[str]] = {}
        self._held_closed_out: list[ProvisionalClose] = []
        self.retention_ms: int | None = None

    # === Pine API compatibility shims ======================================
    # Pine strategy.* functions read ``position.c`` / ``.o`` / ``.h`` / ``.l``
    # for the simulator's creation-time margin check. In broker mode those
    # attributes are served from the live OHLCV module; the exchange enforces
    # margin for real, so the Pine-level check still acts as a safety net
    # on script-side state without a separate simulator update path.

    @property
    def c(self) -> float:
        try:
            v = lib.close
        except AttributeError:
            return self._current_price or 0.0
        try:
            return float(v) if v is not None else self._current_price or 0.0
        except (TypeError, ValueError):
            return self._current_price or 0.0

    @property
    def o(self) -> float:
        try:
            return float(lib.open)
        except (AttributeError, TypeError, ValueError):
            return self.c

    @property
    def h(self) -> float:
        try:
            return float(lib.high)
        except (AttributeError, TypeError, ValueError):
            return self.c

    @property
    def l(self) -> float:  # noqa: E743 — mirrors the Pine attribute name
        try:
            return float(lib.low)
        except (AttributeError, TypeError, ValueError):
            return self.c

    # === Pine-side order book ===

    def begin_evaluation(self) -> None:
        """Mark the start of a fresh script evaluation (one ``main()`` run).

        Called by the runner before the libraries / ``main`` execute, in broker
        mode only. It clears the per-evaluation close-key set so that two
        ``strategy.close()`` calls issued in the SAME evaluation net onto one
        order, while the SAME close re-issued on the next ``calc_on_every_tick``
        evaluation replaces the pending order instead of doubling it. There is
        no other per-evaluation order-book reset in live mode (the Pine order
        book is purely event-driven), so this is the netting's idempotency
        anchor.
        """
        self._closes_this_eval.clear()

    def _add_order(self, order: 'Order') -> None:
        """Register an order locally (the sync engine forwards it to the exchange).

        Pre-submit risk gates run before the order is enqueued — same policy
        as :meth:`SimPosition.fill_order` enforces at fill time, but applied
        at the submit boundary because the broker fill is asynchronous.
        Rejected entry/normal orders are silently dropped (matching the sim
        ``_remove_order`` behavior on cap/direction violation); the
        :attr:`risk_halt_trading` flag is set out-of-band by
        :meth:`_enforce_post_bar_risk`.
        """
        order.bar_index = int(lib.bar_index)
        # noinspection PyProtectedMember
        from pynecore.lib.strategy import (
            _exit_order_key, _order_type_close, _order_type_entry, _order_type_normal,
        )
        if order.order_type in (_order_type_entry, _order_type_normal):
            if self._is_intraday_filled_cap_reached():
                return
            adjusted = self._adjust_for_max_position_size(float(order.size), order.sign)
            if adjusted is None:
                return
            order.size = adjusted
            if self.size == 0.0 and not self._is_direction_allowed(order.sign):
                return
        if order.order_type == _order_type_close:
            key = _exit_order_key(order)
            existing = self.exit_orders.get(key)
            # Netting is for market closes only (``strategy.close(id)`` /
            # ``strategy.close_all()``), identified by their reserved exit-id
            # patterns. A sticky ``strategy.exit`` bracket re-issued in the SAME
            # evaluation must still REPLACE: summing its size would dispatch an
            # oversized protective order and the first leg's stale limit/stop/
            # trailing levels would survive (netting only carries metadata).
            exit_id = order.exit_id
            is_market_close = exit_id == CLOSE_ALL_EXIT_ID or (
                exit_id is not None and exit_id.startswith(CLOSE_EXIT_ID_PREFIX)
            )
            if is_market_close and key in self._closes_this_eval and existing is not None:
                # Second+ same-key close THIS evaluation: net the slices into
                # one reduce-only market close. Both ``strategy.close`` qty
                # expressions are evaluated against the same ``position.size``
                # (no fill lands mid-evaluation), so the slices simply sum; the
                # over-close cap is applied later by the sync engine. Metadata
                # is last-wins, matching the prior overwrite behaviour for this
                # collision class. A NEXT-evaluation re-issue takes the ``else``
                # branch (``begin_evaluation`` cleared the key) and replaces the
                # pending order, keeping calc_on_every_tick idempotent.
                existing.size += order.size
                existing.reserved_size = abs(existing.size)
                existing.comment = order.comment
                existing.alert_message = order.alert_message
            else:
                self._closes_this_eval.add(key)
                self.exit_orders[key] = order
        else:
            self.entry_orders[order.order_id] = order

    def _remove_order(self, order: 'Order') -> None:
        """Cancel an order locally."""
        order.cancelled = True
        # noinspection PyProtectedMember
        from pynecore.lib.strategy import _exit_order_key, _order_type_close
        if order.order_type == _order_type_close:
            self.exit_orders.pop(_exit_order_key(order), None)
        else:
            self.entry_orders.pop(order.order_id, None)

    def _remove_order_by_id(self, order_id: str) -> None:
        # TV-verified semantics: ``strategy.cancel(id)`` matches an exit by
        # its ``exit_id`` and an entry by its entry id; no cross-matching.
        if self.restart_cancels is not None:
            self.restart_cancels.add(order_id)
        for exit_order in list(self.exit_orders.values()):
            if exit_order.exit_id == order_id:
                self._remove_order(exit_order)
        entry = self.entry_orders.get(order_id)
        if entry is not None:
            self._remove_order(entry)

    def apply_restart_cancels(self, rebuilt: 'Iterable[Order]') -> list['Order']:
        """Apply the recorded restart cancels to the orders a restart rebuilt.

        Removes each of ``rebuilt`` that is still in the book (the same object,
        so an order the script placed later under the same key is spared) and
        that a recorded cancel names (:attr:`~BrokerPosition.restart_cancels`):
        an exit by its exit id, an entry by its entry id, every order for a
        ``strategy.cancel_all``. Recording stops here.

        :param rebuilt: The orders the restart rebuild put into the book.
        :return: The removed orders.
        """
        cancels = self.restart_cancels or set()
        self.restart_cancels = None
        removed: list['Order'] = []
        if not cancels:
            return removed
        for order in rebuilt:
            if any(held is order for held in self.exit_orders.values()):
                order_id = order.exit_id
            elif any(held is order for held in self.entry_orders.values()):
                order_id = order.order_id
            else:
                continue
            if None in cancels or order_id in cancels:
                self._remove_order(order)
                removed.append(order)
        return removed

    def _cancel_all_orders(self) -> None:
        # No ``orderbook`` attribute — that lives on ``SimPosition`` and drives
        # the simulator's price-keyed fill loop, which has no analog in live
        # trading. Clearing the two Pine-side dicts is enough; the next
        # ``OrderSyncEngine.sync()`` diffs against ``_active_intents`` and
        # dispatches a per-id cancel for every previously tracked intent.
        if self.restart_cancels is not None:
            self.restart_cancels.add(None)
        self.entry_orders.clear()
        self.exit_orders.clear()

    # === Restart-time Pine-side reconstruction ===

    def reconstruct_exit_order(
            self,
            *,
            pine_id: str,
            from_entry: str,
            side: str,
            qty: float,
            tp_price: float | None,
            sl_price: float | None,
            trail_price: float | None,
            trail_offset: float | None,
            oca_name: str | None = None,
            oca_type: str | None = None,
    ) -> None:
        """Re-install a persistent ``strategy.exit`` bracket order after a restart.

        Pine ``strategy.exit`` orders are persistent: once placed they live in
        :attr:`exit_orders` across bars (the script need not re-emit them) until
        they fill or are cancelled. A fresh process starts with empty order
        dicts, so the bracket the previous run armed is invisible to
        :func:`~pynecore.core.broker.intent_builder.build_intents` until it is
        rebuilt here from the durable broker-side ledger (the one-way
        bracket-ownership rows or the engine-trigger partial-leg ledger). The
        :class:`~pynecore.core.broker.sync_engine.OrderSyncEngine` calls this
        once at startup so the diff sees the same exit it saw before the crash
        and adopts (rather than tears down) the live broker protection.

        ``side`` is the CLOSE side (``"buy"``/``"sell"``); the stored
        :class:`~pynecore.lib.strategy.Order` carries the opposite-of-position
        signed size so ``build_intents`` re-derives the same side. Tick fields
        are left ``None`` — the ledger persists resolved absolute prices, never
        the original tick distances.

        :param pine_id: The ``strategy.exit(id=...)`` value (the exit id).
        :param from_entry: The parent entry id the exit protects.
        :param side: The exit (close) side, ``"buy"`` or ``"sell"``.
        :param qty: Exit quantity magnitude.
        :param tp_price: Absolute take-profit price, or ``None``.
        :param sl_price: Absolute stop-loss price, or ``None``.
        :param trail_price: Absolute trailing-stop activation price, or ``None``.
        :param trail_offset: Trailing-stop offset (price units), or ``None``.
        :param oca_name: OCA group name, or ``None``.
        :param oca_type: OCA type string (``"reduce"`` / ``"cancel"`` /
            ``"none"``), or ``None`` for rows persisted before the OCA fields
            existed. Restored so ``build_intents`` re-derives the same group the
            exit was emitted under and the cross-bracket OCA-cancel cascade keeps
            firing across the restart.
        """
        # noinspection PyProtectedMember
        from pynecore.lib.strategy import Order, _exit_order_key, _order_type_close, oca as _oca
        signed_size = qty if side == "buy" else -qty
        order = Order(
            from_entry,
            signed_size,
            order_type=_order_type_close,
            exit_id=pine_id,
            limit=tp_price,
            stop=sl_price,
            trail_price=trail_price,
            trail_offset=trail_offset,
            oca_name=oca_name,
            oca_type=_oca.Oca(oca_type) if oca_type is not None else None,
        )
        self.exit_orders[_exit_order_key(order)] = order

    def reconstruct_entry_order(
            self,
            *,
            pine_id: str,
            side: str,
            qty: float,
            limit: float | None,
            stop: float | None,
    ) -> None:
        """Re-install a persistent ``strategy.entry`` working order after a restart.

        Pine ``strategy.entry`` / ``strategy.order`` working orders are
        persistent: once placed a pending LIMIT / STOP entry lives in
        :attr:`entry_orders` across bars (the script need not re-emit it) until
        it fills or is cancelled. A fresh process starts with empty order dicts,
        so a first-bar ``strategy.cancel`` after a restart would operate on an
        empty book (a silent no-op) and the live broker working order would be
        stranded — neither adopted nor cancelled. The
        :class:`~pynecore.core.broker.sync_engine.OrderSyncEngine` rebuilds the
        entry here, once, from the live broker snapshot so the first post-restart
        script sees the same order it placed: a ``strategy.cancel`` removes it and
        the diff retires the live order, while leaving it standing (or re-emitting
        it) adopts the live order without a duplicate dispatch.

        ``side`` is the entry side (``"buy"``/``"sell"``); the stored
        :class:`~pynecore.lib.strategy.Order` carries the matching signed size so
        :func:`~pynecore.core.broker.intent_builder.build_intents` re-derives the
        same intent. Tick fields are left ``None`` — the venue reports resolved
        absolute prices, never the original tick distances.

        :param pine_id: The ``strategy.entry(id=...)`` value (the entry id).
        :param side: The entry side, ``"buy"`` or ``"sell"``.
        :param qty: Entry quantity magnitude.
        :param limit: Absolute limit price, or ``None`` (STOP entry).
        :param stop: Absolute stop trigger price, or ``None`` (LIMIT entry).
        """
        # noinspection PyProtectedMember
        from pynecore.lib.strategy import Order, _order_type_entry
        signed_size = qty if side == "buy" else -qty
        order = Order(
            pine_id,
            signed_size,
            order_type=_order_type_entry,
            limit=limit,
            stop=stop,
        )
        self.entry_orders[pine_id] = order

    def reconstruct_parent_trade(
            self,
            *,
            entry_id: str,
            size: float,
            entry_price: float,
            commission: float = 0.0,
    ) -> None:
        """Seed one open :class:`~pynecore.lib.strategy.Trade` for an adopted parent.

        Startup adoption restores :attr:`size`/:attr:`avg_price` but leaves
        :attr:`open_trades` empty. A partial-quantity bracket needs the parent's
        open qty to classify
        :attr:`~ExitIntent.is_partial_qty_bracket`
        consistently across bars (``build_intents`` derives the parent total
        from :attr:`open_trades`); without it the exit would be misclassified as
        a whole-row bracket and adopted on the wrong dispatch path. The trade is
        inert until a real broker fill routes through :meth:`record_fill` (the
        sole :attr:`open_trades` mutator), so seeding it cannot emit an intent or
        re-open anything. The parent also gets its binding, so the binding book
        keeps adding up to the adopted size; the book is then no longer
        faithful (:attr:`~BrokerPosition.book_faithful`): the adoption
        attributes the exposure FIFO, not by the origin of its fills.

        :param entry_id: The parent entry id (``from_entry``).
        :param size: Signed parent open size (positive long, negative short).
        :param entry_price: Parent average entry price.
        :param commission: The entry commission the parent's open exposure
            paid in earlier processes; it reaches the trade's profit when the
            trade closes, like the commission of an entry this process booked.

        While a restart's restored trades are open to claims
        (:meth:`restore_strategy_state` until :meth:`finish_restore_claims`),
        the parent is made of the restored open trades of ``entry_id`` on its
        side, newest first (the venue closed the oldest ones FIFO), with their
        entry prices, times, bar indexes and commissions; only what they do not
        cover becomes a trade at ``entry_price``, with the part of
        ``commission`` they do not carry.
        """
        if self.size > self.max_contracts_held_long:
            self.max_contracts_held_long = self.size
        elif -self.size > self.max_contracts_held_short:
            self.max_contracts_held_short = -self.size
        if any(t.entry_id == entry_id for t in self.open_trades):
            return
        claimed, missing = self._claim_restored(entry_id, size)
        self.open_trades.extend(claimed)
        if claimed:
            # The restored trades carry their own entry commission.
            commission = max(0.0, commission - sum(t.commission for t in claimed))
        if missing > 1e-12 * max(1.0, abs(size)):
            # ``entry_equity`` stays 0.0: the parent opened in a prior process so
            # its true entry equity is unknowable, and startup adoption runs in
            # ``start_broker`` before the script is attached (``self.equity`` reads
            # ``lib._script``, not yet set). The broker close path never divides by
            # a trade's entry equity, so the placeholder is inert.
            self.open_trades.append(Trade(
                size=math.copysign(missing, size),
                entry_id=entry_id,
                entry_bar_index=int(getattr(lib, 'bar_index', 0)),
                entry_time=0,
                entry_price=entry_price,
                commission=commission,
                entry_equity=0.0,
            ))
        self.open_commission = float(sum(t.commission for t in self.open_trades))
        if not any(binding.entry_id == entry_id for binding in self._entry_book):
            self._bind_fill(entry_id, None, size, entry_price)
            self.book_faithful = False

    # === Exchange-side state updates ===

    def is_non_reducing_exit(self, event: 'OrderEvent') -> bool:
        """
        Whether an exit-leg fill would not reduce the booked position.

        The plugin contract delivers exit legs reduce-only, so on the venue such a
        fill reduced exposure the book no longer holds on that side: the book is
        flat or holds the fill's own side. :meth:`record_fill` does not book it.

        :param event: A fill event with ``fill_qty`` populated.
        :return: ``True`` for an exit leg (close, TP, SL, trailing) whose fill
            would open or grow a position in the book.
        """
        if event.leg_type not in _EXIT_LEG_TYPES:
            return False
        fill_qty = event.fill_qty or 0.0
        signed_delta = fill_qty if event.order.side == "buy" else -fill_qty
        return not self.size * signed_delta < 0.0

    def record_fill(self, event: 'OrderEvent', *, close_entry_id: str | None = None) -> bool:
        """
        Record an exchange fill.

        An entry fill opens a binding (a further slice of the same venue order
        grows it). A closing fill settles the trade rows FIFO and, apart from
        them, the binding book by its origin (see :meth:`_settle_bindings`): a
        take-profit, stop-loss or trailing leg settles the bindings of its
        ``from_entry`` (of its ``pine_id`` when the venue labels the leg with
        the parent entry's own id and no ``from_entry``); a close the caller
        attributes through ``close_entry_id`` settles that id's bindings; every
        other reduction walks the whole book. The entry ids of the bindings it
        spent are left in :attr:`~BrokerPosition.last_spent_entry_ids`.

        :param event: An :class:`OrderEvent` with ``fill_qty`` and
            ``fill_price`` populated, plus Pine identity fields
            (``pine_id``, ``from_entry``, ``leg_type``) filled by the plugin.
        :param close_entry_id: The entry id a closing fill other than a
            take-profit, stop-loss or trailing leg is bound to: the id of a
            ``strategy.close(id)``, of an engine-made close aimed at one entry,
            or the owner of a venue's per-position protective close. ``None``
            books the fill as an unbound reduction.
        :return: ``True`` if the position side changed as a result of this fill.
        """
        self.last_spent_entry_ids = []
        self._keep_book_in_step()
        fill_qty = event.fill_qty or 0.0
        fill_price = event.fill_price or 0.0
        if fill_qty <= 0.0 or fill_price <= 0.0:
            # A zero-or-missing qty/price means the broker plugin emitted a
            # fill event without resolving the actual fill quantity / price.
            # Without a warning the silent skip leaves ``position.size``
            # stuck at zero — the script keeps thinking it is flat and
            # re-fires the entry next bar.  Surface the offending event so
            # the operator can spot the broker-side data hole instead of
            # debugging by guesswork.
            _blog_warning(
                "ignoring fill with zero qty/price (qty=%s price=%s pine=%r leg=%s) "
                "— position.size NOT updated",
                fill_qty, fill_price,
                event.pine_id, event.leg_type,
            )
            return False

        signed_delta = fill_qty if event.order.side == "buy" else -fill_qty
        old_sign = self.sign
        new_size = self.size + signed_delta

        # A late or out-of-order exit fill must not open or grow a position the
        # venue may not hold: the diff engine could then "close" it with a real
        # order. The sync engine settles such a fill against the venue position.
        if self.is_non_reducing_exit(event):
            return False
        self._advance_fill_cursor(event)
        self.book_moves += 1

        # Commission bookkeeping — realized fee becomes part of net P&L at close
        fee = event.fee

        # Risk management: count every filled order toward the intraday cap,
        # matching ``SimPosition._fill_order``. The counter is read by the
        # pre-submit gate in :meth:`_add_order` and the post-bar halt in
        # :meth:`_enforce_post_bar_risk`.
        self.risk_intraday_filled_orders += 1

        if self.size == 0.0 or (old_sign * signed_delta) > 0.0:
            # Opening or adding to an existing position (same direction)
            new_abs = abs(new_size)
            old_abs = abs(self.size)
            if old_abs == 0.0 or not (self.avg_price == self.avg_price):
                self.avg_price = fill_price
            else:
                self.avg_price = (self.avg_price * old_abs + fill_price * fill_qty) / new_abs
            self.size = new_size
            self.sign = 1.0 if new_size > 0.0 else (-1.0 if new_size < 0.0 else 0.0)
            if self.size > self.max_contracts_held_long:
                self.max_contracts_held_long = self.size
            elif -self.size > self.max_contracts_held_short:
                self.max_contracts_held_short = -self.size

            trade = Trade(
                size=signed_delta,
                entry_id=event.pine_id,
                entry_bar_index=int(getattr(lib, 'bar_index', 0)),
                entry_time=int(event.timestamp * 1000.0),
                entry_price=fill_price,
                commission=fee,
                entry_comment=None,
                entry_equity=self.equity,
            )
            self.open_trades.append(trade)
            self._note_fee_target(event, _FeeTarget([(trade, 1.0, True)]))
            if self._bind_fill(event.pine_id, event.order.id, signed_delta, fill_price):
                self._place_fill(event)
            self.open_commission += fee
            # The entry Order stays in ``entry_orders`` for intent stability, but
            # its filled slice now lives in ``open_trades``. Record how much of it
            # has filled so ``strategy.exit``'s bound-size reservation does not
            # count the same quantity twice (issue BYBIT-001).
            entry_order = self.entry_orders.get(event.pine_id)
            if entry_order is not None:
                entry_order.filled_qty += fill_qty
            return False

        # Reducing or flipping — FIFO close of existing trades
        reduced = min(fill_qty, abs(self.size))
        remaining = fill_qty
        closed_profit = 0.0
        closed_fee = 0.0
        fee_target = _FeeTarget()
        while remaining > 0.0 and self.open_trades:
            trade = self.open_trades[0]
            trade_abs = abs(trade.size)
            if trade_abs <= remaining + 1e-12:
                # Close this trade fully
                self._close_trade(trade, fill_price, event, fee_share=fee * (trade_abs / fill_qty))
                fee_target.trades.append((trade, trade_abs / fill_qty, False))
                closed_profit += trade.profit
                closed_fee += trade.commission
                remaining -= trade_abs
            else:
                # Partial close: split the trade
                residue = trade_abs - remaining
                floor = self._untradable_floor(residue, fill_price, len(self.open_trades))
                absorb = floor is not None
                closed_piece = Trade(
                    size=trade.sign * remaining,
                    entry_id=trade.entry_id,
                    entry_bar_index=trade.entry_bar_index,
                    entry_time=trade.entry_time,
                    entry_price=trade.entry_price,
                    commission=(trade.commission if absorb
                                else trade.commission * (remaining / trade_abs)),
                    entry_comment=trade.entry_comment,
                    entry_equity=trade.entry_equity,
                )
                closed_entry_commission = closed_piece.commission
                self._close_trade(
                    closed_piece, fill_price, event,
                    fee_share=fee * (remaining / fill_qty),
                )
                fee_target.trades.append((closed_piece, remaining / fill_qty, False))
                closed_profit += closed_piece.profit
                if absorb:
                    self.open_trades.remove(trade)
                    self._spread_residue(trade, residue, floor)
                    self._split_fee_targets(trade, closed_piece, 1.0)
                else:
                    # Shrink the remaining open trade
                    trade.size -= closed_piece.size
                    trade.commission -= closed_entry_commission
                    self._split_fee_targets(trade, closed_piece, remaining / trade_abs)
                remaining = 0.0
        # A trade within 1e-12 of the remainder closes in full, so the
        # subtraction can leave float residue behind: no leftover exposure
        # (measured live: 8.7e-19 after an inverse close, bybit-inverse cycle 249).
        if remaining < 1e-12:
            remaining = 0.0

        self.size += signed_delta
        # Clamp tiny residuals to zero
        if abs(self.size) < 1e-12:
            self.size = 0.0
            self.sign = 0.0
            self.avg_price = na_float
        else:
            self.sign = 1.0 if self.size > 0.0 else -1.0

        if event.leg_type in _BOUND_LEG_TYPES and (event.from_entry or event.pine_id):
            # A venue with position-attached brackets (Capital.com) labels the
            # leg's fill with the parent entry's own ``pine_id`` and no
            # ``from_entry``.
            bound_entry_id: str | None = event.from_entry or event.pine_id
            if not any(binding.entry_id == bound_entry_id for binding in self._entry_book):
                _blog_warning(
                    "%s fill (pine=%r from_entry=%r qty=%s) names no open binding "
                    "of its entry — settled against the oldest bindings instead",
                    event.leg_type, event.pine_id, event.from_entry, reduced,
                )
        else:
            bound_entry_id = close_entry_id
        self._settle_bindings(bound_entry_id, reduced, fill_price)

        # If there is leftover qty after closing all open_trades → side flip.
        # On a one-way account only an ENTRY leg may legitimately open the
        # opposite side (stop-and-reverse). A reduce-only/exit leg (close, TP,
        # SL, trailing) must NEVER flip: leftover qty means the local FIFO
        # under-counted exposure (e.g. a restart adopted the net size without
        # seeding open_trades). The authoritative net is already in ``self.size``
        # (``self.size += signed_delta`` above), so two cases split apart:
        #   * the net kept its original sign → the exit only PARTIALLY reduced;
        #     the leftover is a stale FIFO row shortfall, NOT an over-close.
        #     Keep the (already-correct) residual size — clamping to flat would
        #     drop live broker exposure and let the script re-fire the entry.
        #   * the net reached or crossed zero → the exit closed at least the
        #     whole position; reconcile toward flat instead of fabricating an
        #     opposite position the diff engine could then "close" with a real
        #     reversing order.
        if remaining > 0.0:
            if event.leg_type in _EXIT_LEG_TYPES:
                if old_sign * self.size > 0.0:
                    # Partial reduce-only fill against an under-counted FIFO:
                    # the residual already in ``self.size`` is authoritative.
                    _blog_warning(
                        "exit fill (leg=%s qty=%s) under-counted FIFO exposure "
                        "by %s — keeping residual size %s (partial reduce, "
                        "not an over-close)",
                        event.leg_type, fill_qty, remaining, self.size,
                    )
                else:
                    _blog_warning(
                        "exit fill (leg=%s qty=%s) exceeded known FIFO exposure "
                        "by %s — clamping to flat instead of opening an opposite "
                        "position",
                        event.leg_type, fill_qty, remaining,
                    )
                    self.size = 0.0
                    self.sign = 0.0
                    self.avg_price = na_float
            else:
                new_size = self.sign * remaining if self.sign != 0.0 else signed_delta
                self.size = new_size
                self.sign = 1.0 if new_size > 0.0 else (-1.0 if new_size < 0.0 else 0.0)
                if self.size > self.max_contracts_held_long:
                    self.max_contracts_held_long = self.size
                elif -self.size > self.max_contracts_held_short:
                    self.max_contracts_held_short = -self.size
                self.avg_price = fill_price
                # The fill's fee is shared by quantity: the closed trades took
                # the closed part's share, the new side takes the rest.
                opened_share = remaining / fill_qty
                flipped = Trade(
                    size=new_size,
                    entry_id=event.pine_id,
                    entry_bar_index=int(getattr(lib, 'bar_index', 0)),
                    entry_time=int(event.timestamp * 1000.0),
                    entry_price=fill_price,
                    commission=fee * opened_share,
                    entry_comment=None,
                    entry_equity=self.equity,
                )
                self.open_trades.append(flipped)
                fee_target.trades.append((flipped, opened_share, True))
                # Every trade row is closed, so the flipped trade is the whole
                # position and its binding the whole book.
                self.clear_entry_book()
                if self._bind_fill(event.pine_id, event.order.id, new_size, fill_price):
                    self._place_fill(event)

        if self.size == 0.0:
            self.clear_entry_book()

        self._count_close_profit(closed_profit, 1)
        if fee_target.trades:
            fee_target.close_profit = closed_profit
            self._note_fee_target(event, fee_target)

        self.open_commission = float(sum(t.commission for t in self.open_trades))

        return self.sign != old_sign

    def _note_fee_target(self, event: 'OrderEvent', target: _FeeTarget) -> None:
        """Remember the trades a booked fill charged its fee to, by its fill id.

        :param event: The booked fill; one without a ``fill_id`` is not remembered.
        :param target: The trades and their shares.
        """
        if not event.fill_id:
            return
        old = self._fee_targets.get(event.fill_id)
        if old is not None:
            self._unindex_fee_target(event.fill_id, old)
        self._fee_targets[event.fill_id] = target
        self._fee_targets.move_to_end(event.fill_id)
        self._index_fee_target(event.fill_id, target)
        while len(self._fee_targets) > _FEE_TARGETS_CAP:
            evicted_id, evicted = self._fee_targets.popitem(last=False)
            self._unindex_fee_target(evicted_id, evicted)
        self._fold_evicted()

    def _index_fee_target(self, fill_id: str, target: _FeeTarget) -> None:
        """Record in :attr:`_fee_refs` that ``fill_id``'s fee target holds its trades."""
        for trade, _share, _opened in target.trades:
            refs = self._fee_refs.setdefault(id(trade), [])
            if fill_id not in refs:
                refs.append(fill_id)

    def _unindex_fee_target(self, fill_id: str, target: _FeeTarget) -> None:
        """Drop ``fill_id`` from the :attr:`_fee_refs` of its fee target's trades."""
        for trade, _share, _opened in target.trades:
            refs = self._fee_refs.get(id(trade))
            if refs is None:
                continue
            if fill_id in refs:
                refs.remove(fill_id)
            if not refs:
                del self._fee_refs[id(trade)]

    def _split_fee_targets(self, trade: Trade, closed_piece: Trade, closed_share: float) -> None:
        """Hand the closed piece of a split open trade its share of the fees aimed at the trade.

        A partial close splits an open trade into a closed piece and the open
        remainder, and moves ``closed_share`` of the trade's commission onto
        the piece. A fee of a fill that opened the trade, reported after the
        split, is shared the same way: the piece takes ``closed_share`` of the
        trade's part, the remainder keeps the rest, so the commission does not
        depend on whether the fee came before or after the close.

        :param trade: The open trade that was split (``closed_share`` of 1
            when it is gone and the piece took its whole commission).
        :param closed_piece: The closed piece.
        :param closed_share: The share of the trade's commission the piece took.
        """
        for fill_id in list(self._fee_refs.get(id(trade), ())):
            target = self._fee_targets[fill_id]
            self._unindex_fee_target(fill_id, target)
            split: list[tuple[Trade, float, bool]] = []
            for held, share, opened in target.trades:
                if held is not trade:
                    split.append((held, share, opened))
                    continue
                split.append((closed_piece, share * closed_share, opened))
                if closed_share < 1.0:
                    split.append((trade, share * (1.0 - closed_share), opened))
            target.trades = split
            self._index_fee_target(fill_id, target)

    def book_fill_fee(self, fill_id: str, amount: float, *, entry_id: str | None,
                      opening: bool) -> bool:
        """Book a commission of an already booked fill that arrived without the fill.

        The fee goes where the fill's own fee went, in the same shares: when
        this process booked the fill, onto the trades it opened or closed; a
        trade still open carries it into its profit when it closes, like an
        entry commission, and a trade already closed takes it at once (its
        commission, profit, profit percent, exit equity and those of every
        trade closed after it, the net profit, the gross profit or loss and
        the percent sums move with it). A fill this process did not book (a
        restart, or a fill the plugin booked under another id or none) falls
        back to the trades of ``entry_id``: for an opening fill its open
        trades by size (its latest closed trade when none is open), for a
        closing fill its latest closed trade (the latest closed trade of all
        with no ``entry_id``). A closed trade the fee reached that the fill
        itself did not close (one in the fallback, or a trade the fill opened
        that a later fill closed, whole or in part) moves the realized profit
        of the fill that closed it, while that fill is remembered
        (:meth:`_closing_fee_target`): the fill's net, gross and win / loss
        counters are re-counted with the new profit, as if the fee had come
        before the close. A trade whose closing fill is not remembered moves
        the gross profit or loss by the trade's own profit, and the counters
        stay as they are. The closed-trade statistics are rebuilt when every
        closed trade is still kept.

        Nothing else moves: no trade is created, the position size, the
        binding book and the fill cursors stay as they are.

        :param fill_id: The fill the fee belongs to.
        :param amount: The commission to add (negative for a rebate).
        :param entry_id: The fill's entry id (``pine_id`` of an entry,
            ``from_entry`` of an exit), for the fallback.
        :param opening: Whether the fill opened exposure (an entry leg), for
            the fallback.
        :return: ``False`` when no trade can take the fee: nothing was booked.
        """
        target = self._fee_targets.get(fill_id)
        if target is not None:
            parts = [(trade, amount * share, opened) for trade, share, opened in target.trades]
        else:
            parts = [(trade, part, opening)
                     for trade, part in self._fallback_fee_parts(amount, entry_id, opening)]
        if not parts:
            return False
        closed_amount = 0.0
        counted: list[tuple[_FeeTarget, float]] = []
        for trade, part, opened in parts:
            if any(open_trade is trade for open_trade in self.open_trades):
                trade.commission += part
                continue
            closed_amount += part
            self._charge_closed_trade(trade, part, entry_fee=opened)
            closing = (target if target is not None and target.close_profit is not None
                       and not opened else self._closing_fee_target(trade))
            if closing is not None:
                # Its profit is in the counter of the fill that closed it.
                counted.append((closing, part))
                continue
            self.netprofit -= part
            if trade.profit + part > 0.0:
                self.grossprofit -= part
            else:
                self.grossloss -= part
        for closing in {id(closing): closing for closing, _part in counted}.values():
            assert closing.close_profit is not None
            amount_for = sum(part for held, part in counted if held is closing)
            self._count_close_profit(closing.close_profit, -1)
            closing.close_profit -= amount_for
            self._count_close_profit(closing.close_profit, 1)
            # Its stored trades carry the fill's close profit too.
            self._mark_trades_dirty(held for held, _share, _opened in closing.trades)
        if closed_amount:
            self._rebuild_closed_trade_stats()
        self.open_commission = float(sum(t.commission for t in self.open_trades))
        return True

    def _closing_fee_target(self, trade: Trade) -> _FeeTarget | None:
        """The remembered fill that closed ``trade``, whose counter holds its profit.

        :param trade: A closed trade.
        :return: The closing fill's target, ``None`` when it is not remembered
            any more (or the trade was closed without a fill of its own).
        """
        for target in reversed(self._fee_targets.values()):
            if target.close_profit is None:
                continue
            if any(held is trade and not opened for held, _share, opened in target.trades):
                return target
        return None

    def _fallback_fee_parts(self, amount: float, entry_id: str | None,
                            opening: bool) -> list[tuple[Trade, float]]:
        """The trades a fee of a fill the position did not book goes to (:meth:`book_fill_fee`).

        For an opening fill, the entry's open trades by size; when a restart
        restored some of them from the store (:meth:`restore_strategy_state`),
        only the others: the restored ones carry the commission of every fill
        the store holds, so a fill it does not hold opened the rest.
        """
        if opening:
            held = [trade for trade in self.open_trades if trade.entry_id == entry_id]
            unrestored = [trade for trade in held if id(trade) not in self._restored_rank]
            if unrestored and len(unrestored) < len(held):
                held = unrestored
            total = sum(abs(trade.size) for trade in held)
            if held and total > 0.0:
                return [(trade, amount * abs(trade.size) / total) for trade in held]
        for trade in reversed(self.closed_trades):
            if entry_id is None and not opening or trade.entry_id == entry_id:
                return [(trade, amount)]
        return []

    def _charge_closed_trade(self, trade: Trade, part: float, *, entry_fee: bool) -> None:
        """Add a commission to a closed trade: its profit, percent and the exit equities after it.

        :param trade: A closed trade.
        :param part: The commission to add.
        :param entry_fee: Whether it is an entry commission, which is part of
            the trade's entry cost (the percent's denominator).
        """
        if trade.profit_percent:
            entry_cost = trade.profit / (trade.profit_percent / 100.0)
        else:
            entry_cost = abs(trade.size) * trade.entry_price + trade.commission
        if entry_fee:
            entry_cost += part
        self._book_profit_ratio(trade, -1)
        trade.commission += part
        trade.profit -= part
        trade.profit_percent = (trade.profit / entry_cost * 100.0) if entry_cost else 0.0
        self._book_profit_ratio(trade, 1)
        shifting = False
        first_no = self._first_kept_no()
        for i, closed in enumerate(self._kept_closed()):
            if closed is trade:
                shifting = True
                self._mark_closed_dirty(first_no + i)
            if shifting:
                closed.exit_equity -= part

    def _rebuild_closed_trade_stats(self) -> None:
        """Rebuild the cumulative closed-trade statistics after a closed trade changed.

        Exact without the whole trade list: the statistics of the trades
        folded away (:attr:`_stats_base`) plus every trade still kept, in
        closing order (:attr:`_evicted`, then :attr:`closed_trades`). A trade a
        later fee or re-price can still reach is never folded
        (:meth:`_fold_evicted`).
        """
        stats = copy.deepcopy(self._stats_base)
        for trade in self._evicted:
            stats.add(trade)
        for trade in self.closed_trades:
            stats.add(trade)
        self._closed_trade_stats = stats

    def _kept_closed(self) -> list[Trade]:
        """Every closed trade still kept, oldest first: :attr:`_evicted`, :attr:`closed_trades`."""
        return [*self._evicted, *self.closed_trades]

    def _first_kept_no(self) -> int:
        """The trade number (1-based) of the oldest closed trade still kept."""
        return self.closed_trades_count - len(self._evicted) - len(self.closed_trades) + 1

    def _fold_evicted(self) -> None:
        """Fold the oldest evicted trades nothing can change any more into :attr:`_stats_base`.

        An evicted trade stays kept while a fee target holds it
        (:attr:`_fee_refs`), a closed-out restored trade waits for its
        re-price (:attr:`_held_closed_out`), or its bar indexes wait for the
        restart's remap (:attr:`bar_remap`).
        """
        if not self._evicted:
            return
        pending = {id(trade) for close in self._held_closed_out for trade in close.trades}
        remap = self.bar_remap
        while self._evicted:
            trade = self._evicted[0]
            if (id(trade) in self._fee_refs or id(trade) in pending
                    or (remap is not None and remap.waits_timed(trade))):
                return
            self._stats_base.add(self._evicted.popleft())

    def _age_out_closed(self, cutoff_ms: int) -> None:
        """Unlist the oldest listed closed trades that closed before ``cutoff_ms``.

        They move to :attr:`_evicted`, unchanged, so every total stays; the
        ones nothing can change any more fold into :attr:`_stats_base` and
        their stored rows go with the next write (:meth:`_fold_evicted`).
        A trade closed out before the cutoff stops waiting for its close fill
        (:attr:`~BrokerPosition._held_closed_out`): the store's journal reaches
        back no further, so none will come, and waiting on would keep every
        trade closed after it from folding.

        :param cutoff_ms: The retention cutoff (epoch ms).
        """
        if self._held_closed_out and self._held_closed_out[0].booked_ms < cutoff_ms:
            self._held_closed_out = [close for close in self._held_closed_out
                                     if close.booked_ms >= cutoff_ms]
            self._fold_evicted()
        closed = self.closed_trades
        if not closed or closed[0].exit_time >= cutoff_ms:
            return
        while closed and closed[0].exit_time < cutoff_ms:
            self._evicted.append(closed.popleft())
        self._fold_evicted()

    def _mark_trades_dirty(self, trades: Iterable[Trade]) -> None:
        """Note that some closed trades changed (:meth:`_mark_closed_dirty`)."""
        ids = {id(trade) for trade in trades}
        first_no = self._first_kept_no()
        for i, trade in enumerate(self._kept_closed()):
            if id(trade) in ids:
                self._mark_closed_dirty(first_no + i)
                return

    def _untradable_floor(self, residue: float, price: float, holders: int) -> float | None:
        """The venue's least tradable quantity, when a remainder falls below it.

        A partially closed trade's remainder below the venue's least tradable
        quantity can never be closed by an order of its own: its exit could
        only be resized to a quantity the venue rounds to nothing. Pyramid legs
        that open with the same venue quantity book slightly different base
        quantities on an inverse contract (whole USD contracts converted at
        each fill's price), so a FIFO close of one leg leaves such a remainder
        on another. The remainder moves only when another trade stays open to
        take it; the last trade keeps it for the flat-book dust handling. A
        partially settled binding's remainder follows the same rule.

        :param residue: What the trade would keep, unsigned.
        :param price: The closing fill's price; ``0.0`` when the reduction has
            no price, which keeps every remainder.
        :param holders: The open trades (or bindings) the remainder is one of.
        :return: The least tradable quantity when ``residue`` is below it and
            another trade can take it, otherwise ``None``.
        """
        if (residue <= 0.0 or holders < 2 or price <= 0.0
                or self.least_tradable_qty is None):
            return None
        floor = self.least_tradable_qty(price)
        return floor if residue < floor else None

    def _spread_residue(self, source: Trade, residue: float, floor: float) -> None:
        """Spread a trade's untradable remainder over the other open trades.

        Each open trade takes a share in proportion to its size, so the trades
        still add up to the venue position. A trade's entry price becomes the
        volume-weighted price of its own quantity and its share, so the share
        keeps the source trade's entry cost and the later closes book the P&L
        of the fills.

        :param source: The trade the remainder came from, already removed
            from :attr:`open_trades`.
        :param residue: The remainder, unsigned.
        :param floor: The least tradable quantity it fell below.
        """
        total = sum(abs(trade.size) for trade in self.open_trades)
        given = 0.0
        last = len(self.open_trades) - 1
        for i, trade in enumerate(self.open_trades):
            share = residue - given if i == last else residue * abs(trade.size) / total
            given += share
            held = abs(trade.size)
            trade.entry_price = ((trade.entry_price * held + source.entry_price * share)
                                 / (held + share))
            trade.size += source.sign * share
        _blog_info(
            "closing fill left %s of entry %r below the least tradable %s — "
            "spread over the open trades",
            residue, source.entry_id, floor,
        )

    # === Binding book ===

    @property
    def bindings(self) -> Sequence[_EntryBinding]:
        """The open bindings, oldest first; read-only for callers."""
        return self._entry_book

    def bound_exposure(self, entry_id: str | None) -> tuple[float, float]:
        """Open bound quantity and side of an entry id's bindings.

        What an exit or close of the id may still take off the position: the
        id's own bound quantity, not its trade rows, which a fill of another
        entry may already have consumed FIFO.

        :param entry_id: The entry id.
        :return: ``(qty, sign)``: the summed bound quantity of the id's
            bindings (:class:`~pynecore.lib.strategy._EntryBinding`), unsigned, and
            ``+1.0`` long / ``-1.0`` short; ``(0.0, 0.0)`` once every binding
            of the id is spent.
        """
        qty = 0.0
        sign = 0.0
        if entry_id is None:
            return qty, sign
        for binding in self._entry_book:
            if binding.entry_id == entry_id:
                qty += binding.bound
                sign = binding.sign
        return qty, sign

    def open_entry_count(self) -> int:
        """Entries counted against ``pyramiding``: one per open binding.

        An entry keeps its slot until its own bound quantity is spent, even
        after a fill of another entry consumed its trade rows FIFO.
        """
        return self._pyramid_count()

    def bound_qty_of_orders(self, order_ids: Iterable[str]) -> float:
        """The open bound quantity of the bindings the venue orders ``order_ids`` opened.

        Each open binding counts once, however many of the ids it was opened
        or grown under; a binding a close already spent counts what is left
        of it.

        :param order_ids: Venue order ids of entry fills.
        :return: The summed bound quantity, unsigned.
        """
        seen: set[int] = set()
        qty = 0.0
        for order_id in order_ids:
            binding = self._order_bindings.get(order_id)
            if binding is None or binding.seq in seen or binding not in self._entry_book:
                continue
            seen.add(binding.seq)
            qty += binding.bound
        return round(qty, 12)

    def _keep_book_in_step(self) -> None:
        """Rebuild the binding book from the trade rows when it no longer adds up.

        Every fill and every reduction the position takes moves the bindings by
        the same quantity as the trade rows and the size, so the bound
        quantities add up to the position size up to float noise. The venue's
        least tradable quantity governs single remainders, which move onto
        the other bindings without changing the sum (:meth:`_reduce_binding`).
        A larger difference is an invariant breach: a change of the rows and
        the size reached the position without its bindings. It is reported,
        and while the rows still add up to the size the book is rebuilt from
        them, one binding per row, so every held quantity keeps an entry its
        exits and closes are bound to (FIFO, like the rows) instead of being
        judged unprotected exposure. The rebuilt book is FIFO-shaped, so it is
        no longer faithful (:attr:`~BrokerPosition.book_faithful`). Rows that
        do not add up to the size either (an adopted size the rows were not
        seeded for) are left alone.
        """
        size = abs(self.size)
        tolerance = 1e-9 * max(size, 1.0)
        bound = sum(binding.bound for binding in self._entry_book)
        if abs(bound - size) <= tolerance:
            return
        held = sum(abs(trade.size) for trade in self.open_trades)
        if abs(held - size) > tolerance:
            return
        _blog_warning(
            "binding book invariant breached: the bindings hold %s, the "
            "position %s and its %d open trade rows %s — rebuilt from the rows",
            bound, self.size, len(self.open_trades), held,
        )
        self._entry_book.clear()
        self._order_bindings.clear()
        self.book_faithful = False
        for trade in self.open_trades:
            self._entry_seq += 1
            self._entry_book.append(_EntryBinding(
                self._entry_seq, trade.entry_id, trade.size, trade.entry_price,
            ))

    def _bind_fill(self, entry_id: str | None, order_id: str | None,
                   size: float, price: float) -> bool:
        """Book an entry fill in the binding book.

        A further slice of an entry order whose binding is still open grows
        that binding: one entry order is one binding however many fills the
        venue reports for it. Every other fill opens a new binding.

        :param entry_id: The entry id the fill opened.
        :param order_id: The venue order id of the fill, or ``None`` when it
            has none (an adopted parent).
        :param size: The signed quantity the fill opened.
        :param price: The fill price.
        :return: Whether the fill opened a new binding.
        """
        binding = self._order_bindings.get(order_id) if order_id is not None else None
        if (binding is not None and binding in self._entry_book
                and binding.entry_id == entry_id and binding.sign * size > 0.0):
            qty = abs(size)
            binding.entry_price = ((binding.entry_price * binding.init_size + price * qty)
                                   / (binding.init_size + qty))
            binding.init_size += qty
            binding.bound += qty
            return False
        self._entry_seq += 1
        binding = _EntryBinding(self._entry_seq, entry_id, size, price)
        self._entry_book.append(binding)
        if order_id is not None:
            self._order_bindings[order_id] = binding
        return True

    def _place_fill(self, event: 'OrderEvent') -> None:
        """Give the order of a fill that opened a binding the next place in the fill order.

        :param event: The booked entry fill.
        """
        order = event.order
        keys = [key for key in (order.client_order_id, order.id) if key]
        if not keys:
            return
        self._fill_place_seq += 1
        for key in keys:
            self._fill_places[key] = self._fill_place_seq

    def _settle_bindings(self, entry_id: str | None, qty: float, price: float) -> None:
        """Settle a closing fill's quantity against the binding book.

        The fill settles the bindings of ``entry_id`` oldest first; an unbound
        fill (``entry_id`` ``None``) walks the whole book oldest first. What a
        bound fill finds no binding of its id for still reduces the position
        on the venue, so it walks the rest of the book oldest first and the
        bound quantities keep adding up to the position size.

        :param entry_id: The entry id the fill is bound to, or ``None``.
        :param qty: The quantity the fill took off the position, unsigned.
        :param price: The fill price.
        """
        if entry_id is not None:
            for binding in list(self._entry_book):
                if qty <= 1e-12:
                    return
                if binding.entry_id == entry_id:
                    qty = self._reduce_binding(binding, qty, price)
        for binding in list(self._entry_book):
            if qty <= 1e-12:
                return
            qty = self._reduce_binding(binding, qty, price)

    def _reduce_binding(self, binding: _EntryBinding, qty: float, price: float) -> float:
        """Take up to ``qty`` off one binding; return what it could not absorb.

        A binding whose remainder falls below the venue's least tradable
        quantity is spent as well: the remainder moves onto the other bindings
        in proportion to their bound quantity, the way
        :meth:`_spread_residue` moves a trade row's.

        :param binding: The binding to reduce.
        :param qty: The quantity to take, unsigned.
        :param price: The closing fill's price.
        :return: The part of ``qty`` the binding could not absorb.
        """
        take = min(binding.bound, qty)
        binding.bound -= take
        if binding.bound <= 1e-12:
            self._drop_binding(binding)
            return qty - take
        floor = self._untradable_floor(binding.bound, price, len(self._entry_book))
        if floor is not None:
            residue = binding.bound
            self._drop_binding(binding)
            total = sum(b.bound for b in self._entry_book)
            given = 0.0
            last = len(self._entry_book) - 1
            for i, other in enumerate(self._entry_book):
                share = residue - given if i == last else residue * other.bound / total
                given += share
                other.bound += share
        return qty - take

    def _drop_binding(self, binding: _EntryBinding) -> None:
        """Retire a spent binding and note its entry id in :attr:`~BrokerPosition.last_spent_entry_ids`."""
        self._entry_book.remove(binding)
        for order_id in [k for k, v in self._order_bindings.items() if v is binding]:
            del self._order_bindings[order_id]
        entry_id = binding.entry_id
        if entry_id is not None and entry_id not in self.last_spent_entry_ids:
            self.last_spent_entry_ids.append(entry_id)

    def clear_entry_book(self) -> list[str]:
        """Spend every binding: the position holds nothing they could be bound to.

        Their entry ids are added to
        :attr:`~BrokerPosition.last_spent_entry_ids` as well. The empty book is
        faithful again (:attr:`~BrokerPosition.book_faithful`).

        :return: The distinct entry ids of the bindings spent, oldest first.
        """
        spent: list[str] = []
        for binding in list(self._entry_book):
            self._drop_binding(binding)
            if binding.entry_id is not None and binding.entry_id not in spent:
                spent.append(binding.entry_id)
        self._order_bindings.clear()
        self.book_faithful = True
        return spent

    def settle_unbooked_reduction(self, qty: float, *, entry_id: str | None = None,
                                  price: float = 0.0) -> list[str]:
        """Settle a reduction the trade rows took without a booked fill.

        A reduction the caller applies to the rows or the size by itself (a
        close the venue settled while no trade rows were held, a correction a
        snapshot proved) settles the binding book the way
        :meth:`record_fill` settles a closing fill, so the bound quantities
        keep adding up to the position size.

        :param qty: The quantity taken off the position, unsigned.
        :param entry_id: The entry id the reduction is bound to; ``None``
            walks the whole book oldest first.
        :param price: The reduction's price; ``0.0`` when it has none.
        :return: The entry ids of the bindings it spent, oldest first (also
            left in :attr:`~BrokerPosition.last_spent_entry_ids`).
        """
        self.last_spent_entry_ids = []
        if qty > 0.0:
            self.book_moves += 1
            self._settle_bindings(entry_id, qty, price)
        return list(self.last_spent_entry_ids)

    def take_in_fill(self, event: 'OrderEvent') -> None:
        """Count a fill the book takes in without booking it (a netting close).

        A close that nets a hedging account's two sides moves no Pine
        position, yet the plugin journals it on its order like any fill: the
        fill cursor of its order counts it, so a restart does not read it as
        a fill the book never saw (:meth:`_advance_fill_cursor`).

        :param event: The fill, with the journal quantity the book takes in.
        """
        self._advance_fill_cursor(event)

    def _advance_fill_cursor(self, event: 'OrderEvent') -> None:
        """Note how much of the fill's order the book has now taken in.

        Kept under the order's client order id and its venue order id: the
        sum of the booked fills' :attr:`~OrderEvent.journal_fill_qty`,
        whichever of its ids each one carried. That is the quantity in the
        unit the plugin journals the order's ``filled_qty`` in, so a restart
        compares the cursor with the journal like with like even where the
        position moves by a different figure (a fee-net spot fill, a
        contract-quantity inverse fill). Only the slices the book applied
        count, never the cumulative filled quantity the plugin reports on the
        order: that snapshot can already include a slice whose own event is
        not booked yet, and a cursor credited with it would let a restart
        judge a book that missed the slice as complete. A fill without a
        journal quantity leaves the cursor where it was: the book cannot say
        how much of the journal row it covers.

        :param event: The fill being booked.
        """
        journal_qty = event.journal_fill_qty
        if journal_qty is None:
            return
        order = event.order
        keys = [key for key in (order.client_order_id, order.id) if key]
        booked = max((self._fill_cursors.get(key, 0.0) for key in keys),
                     default=0.0) + journal_qty
        for key in keys:
            self._fill_cursors[key] = booked

    def fill_cursor(self, keys: Sequence[str | None]) -> float:
        """The most the book took in of an order known by any of ``keys``.

        :param keys: The order's client order id and venue order ids.
        :return: ``0.0`` when no fill of it was booked.
        """
        return max((self._fill_cursors.get(key, 0.0) for key in keys if key), default=0.0)

    def seed_fill_cursors(self, cursors: dict[str, float]) -> None:
        """Count the given orders as taken in up to the given quantities.

        For a book built from the journal rather than from fills (a startup
        adoption): it accounts for every quantity the journal shows at the
        time, so only a fill journaled later is one the book has not seen.

        :param cursors: Client / venue order id -> filled quantity.
        """
        for key, qty in cursors.items():
            if qty > self._fill_cursors.get(key, 0.0):
                self._fill_cursors[key] = qty

    def note_close_excess(self, order_ids: Iterable[str], qty: float, price: float,
                          fee: float, timestamp: float) -> None:
        """Keep the part of a venue close the book could not book against its position.

        The caller booked the close up to what the book held. ``qty`` more was
        closed at the venue: the execution of the held entries ``order_ids``
        that the book has not taken in. Their late fill opens a binding as
        usual and is closed at once by this excess (:meth:`take_close_excess`),
        so the book holds the round trip with the entry's real fill price and
        the close's real price. Part of the book and its snapshot
        (:meth:`entry_book_snapshot`).

        :param order_ids: The held entries' venue order ids.
        :param qty: The excess, positive.
        :param price: The venue close's fill price.
        :param fee: The venue close's fee share of the excess.
        :param timestamp: The venue close's fill time, epoch seconds.
        """
        if qty <= 0.0:
            return
        self.book_moves += 1
        self._close_excess.append(CloseExcess(tuple(order_ids), qty, price, fee, timestamp))

    def take_close_excess(self, order_ids: Sequence[str | None],
                          qty: float) -> list[CloseExcess]:
        """Take up to ``qty`` of the excesses waiting for a fill of ``order_ids``.

        :param order_ids: The booked entry fill's client and venue order ids.
        :param qty: The entry fill's quantity.
        :return: The taken parts, oldest first, each with its own price and its
            fee share; empty when no excess waits for the order.
        """
        keys = {key for key in order_ids if key}
        taken: list[CloseExcess] = []
        remaining = qty
        for excess in list(self._close_excess):
            if remaining <= 1e-12:
                break
            if not keys.intersection(excess.order_ids):
                continue
            part = min(excess.qty, remaining)
            share = part / excess.qty
            taken.append(CloseExcess(excess.order_ids, part, excess.price,
                                     excess.fee * share, excess.timestamp))
            remaining -= part
            excess.qty -= part
            excess.fee -= excess.fee * share
            if excess.qty <= 1e-12:
                self._close_excess.remove(excess)
        if taken:
            self.book_moves += 1
        return taken

    def drop_close_excess(self, order_ids: Iterable[str]) -> float:
        """Drop the excesses waiting for a fill of ``order_ids``; nothing is booked.

        For a hold that ended without that fill (the operator's statement that
        the entry did not execute, or a fill that booked less): the venue
        position is closed and the book is flat, so nothing is left to close.

        :param order_ids: The held entries' venue order ids.
        :return: The quantity dropped.
        """
        keys = set(order_ids)
        dropped = [excess for excess in self._close_excess
                   if keys.intersection(excess.order_ids)]
        for excess in dropped:
            self._close_excess.remove(excess)
        if dropped:
            self.book_moves += 1
        return sum(excess.qty for excess in dropped)

    def close_excess_qty(self, order_ids: Iterable[str]) -> float:
        """The excess quantity still waiting for a fill of ``order_ids``."""
        keys = set(order_ids)
        return sum(excess.qty for excess in self._close_excess
                   if keys.intersection(excess.order_ids))

    def note_recovered_execution(self, order_ids: Iterable[str], qty: float,
                                 timestamp: float) -> None:
        """Keep an execution just booked from the venue's order totals.

        Part of the book and its snapshot (:meth:`entry_book_snapshot`), so it
        is written with the booking itself. Records older than
        :data:`RECOVERED_EXECUTION_KEEP_S` are dropped here.

        :param order_ids: The order's client and venue order ids.
        :param qty: The booked quantity (journal unit).
        :param timestamp: The booking time, epoch seconds.
        """
        self._recovered_executions = [
            record for record in self._recovered_executions
            if timestamp - record.timestamp < RECOVERED_EXECUTION_KEEP_S]
        ids = tuple(order_id for order_id in order_ids if order_id)
        if qty <= 0.0 or not ids:
            return
        self.book_moves += 1
        self._recovered_executions.append(RecoveredExecution(ids, qty, timestamp))

    def absorb_recovered_execution(self, order_ids: Sequence[str | None], qty: float) -> float:
        """Take up to ``qty`` of the venue-totals execution of an order a stream fill repeats.

        :param order_ids: The fill's client and venue order ids.
        :param qty: The fill's quantity (journal unit).
        :return: The quantity taken up; ``0.0`` when nothing of the order was
            booked from its totals.
        """
        keys = {key for key in order_ids if key}
        remaining = qty
        for record in list(self._recovered_executions):
            if remaining <= 1e-12:
                break
            if not keys.intersection(record.order_ids):
                continue
            part = min(record.qty, remaining)
            record.qty -= part
            remaining -= part
            if record.qty <= 1e-12:
                self._recovered_executions.remove(record)
        taken = qty - remaining
        if taken > 0.0:
            self.book_moves += 1
        return taken

    def fill_cursor_keys(self) -> frozenset[str]:
        """The order ids (client and venue) the book keeps a fill cursor for."""
        return frozenset(self._fill_cursors)

    def drop_fill_cursors(self, keys: Iterable[str]) -> None:
        """Drop the fill cursors of the given order ids; unknown ids are ignored.

        :param keys: Client / venue order ids.
        """
        for key in keys:
            self._fill_cursors.pop(key, None)

    def fill_places(self) -> dict[str, int]:
        """Every entry order's place in the order the book opened its bindings, by order id.

        A booked fill that opens a binding (an order's first fill, or a fill
        after a close spent its binding) gives its order the next place, under
        its client order id and its venue order id; a further slice that grows
        the open binding keeps it. The binding book settles a close that names
        no entry oldest binding first, so this is the order such a close
        settles the entries in. The places count on across the processes of a
        run (:meth:`seed_fill_places`); the binding sequence numbers do not.

        :return: A copy: client / venue order id -> place, larger is later.
        """
        return dict(self._fill_places)

    def seed_fill_places(self, places: dict[str, int]) -> None:
        """Take over places an earlier process of the run gave; later ones go after them.

        A place this process already gave wins over a seeded one.

        :param places: Client / venue order id -> place.
        """
        for key, place in places.items():
            self._fill_places.setdefault(key, place)
        self._fill_place_seq = max([self._fill_place_seq, *places.values()])

    def drop_fill_places(self, keys: Iterable[str]) -> None:
        """Drop the places of the given order ids; unknown ids are ignored.

        :param keys: Client / venue order ids.
        """
        for key in keys:
            self._fill_places.pop(key, None)

    def entry_book_snapshot(self) -> dict[str, Any]:
        """The whole binding book as a JSON-serializable dict.

        What a restart needs to resume the book exactly
        (:meth:`restore_entry_book`) and to judge whether it saw every fill:
        every open binding with the venue order ids whose further slices grow
        it, the binding sequence counter, the position size the book belongs
        to, whether the book is faithful
        (:attr:`~BrokerPosition.book_faithful`), and the fill cursors
        (:meth:`fill_cursor`).

        :return: ``{'size', 'entry_seq', 'faithful', 'bindings',
            'fill_cursors', 'close_excess', 'recovered_executions'}``; each
            binding is ``{'seq', 'entry_id', 'init_size', 'bound', 'sign',
            'entry_price', 'order_ids'}``, oldest first, each close excess
            (:meth:`note_close_excess`) ``{'order_ids', 'qty', 'price', 'fee',
            'timestamp'}``, and each recovered execution
            (:meth:`note_recovered_execution`) ``{'order_ids', 'qty',
            'timestamp'}``.
        """
        order_ids: dict[int, list[str]] = {}
        for order_id, binding in self._order_bindings.items():
            order_ids.setdefault(binding.seq, []).append(order_id)
        return {
            'size': float(self.size),
            'entry_seq': self._entry_seq,
            'faithful': self.book_faithful,
            'bindings': [
                {'seq': binding.seq, 'entry_id': binding.entry_id,
                 'init_size': binding.init_size, 'bound': binding.bound,
                 'sign': binding.sign, 'entry_price': float(binding.entry_price),
                 'order_ids': order_ids.get(binding.seq, [])}
                for binding in self._entry_book
            ],
            'fill_cursors': dict(self._fill_cursors),
            'close_excess': [
                {'order_ids': list(excess.order_ids), 'qty': excess.qty,
                 'price': excess.price, 'fee': excess.fee, 'timestamp': excess.timestamp}
                for excess in self._close_excess
            ],
            'recovered_executions': [
                {'order_ids': list(record.order_ids), 'qty': record.qty,
                 'timestamp': record.timestamp}
                for record in self._recovered_executions
            ],
        }

    @staticmethod
    def parse_entry_book_snapshot(payload: dict[str, Any]) -> EntryBookSnapshot | None:
        """Read back a book written by :meth:`entry_book_snapshot`.

        The payload also carries ``written_ms``, the wall-clock time of the
        write. Every number must be finite, every binding's initial size and
        bound quantity positive, and binding sequence numbers and venue order
        ids unique. The bound quantity may exceed the initial size: a spent
        binding's untradable remainder moves onto the other bindings
        (:meth:`_reduce_binding`) without changing their initial sizes.

        :param payload: The stored dict.
        :return: The parsed snapshot, or ``None`` when a field is missing, of
            the wrong type or out of range.
        """
        def number(value: Any) -> float | None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            value = float(value)
            return value if math.isfinite(value) else None

        def integer(value: Any) -> int | None:
            return None if isinstance(value, bool) or not isinstance(value, int) else value

        size = number(payload.get('size'))
        entry_seq = integer(payload.get('entry_seq'))
        written_ms = integer(payload.get('written_ms'))
        faithful = payload.get('faithful')
        rows = payload.get('bindings')
        raw_cursors = payload.get('fill_cursors')
        raw_excess = payload.get('close_excess')
        raw_recovered = payload.get('recovered_executions')
        if (size is None or entry_seq is None or written_ms is None
                or not isinstance(faithful, bool) or not isinstance(rows, list)
                or not isinstance(raw_cursors, dict) or not isinstance(raw_excess, list)
                or not isinstance(raw_recovered, list)):
            return None
        recovered: list[RecoveredExecution] = []
        for raw in raw_recovered:
            if not isinstance(raw, dict):
                return None
            record_ids = raw.get('order_ids')
            record_qty = number(raw.get('qty'))
            record_ts = number(raw.get('timestamp'))
            if (not isinstance(record_ids, list) or not record_ids
                    or not all(isinstance(order_id, str) for order_id in record_ids)
                    or record_qty is None or record_qty <= 0.0 or record_ts is None):
                return None
            recovered.append(RecoveredExecution(tuple(record_ids), record_qty, record_ts))
        close_excess: list[CloseExcess] = []
        for raw in raw_excess:
            if not isinstance(raw, dict):
                return None
            excess_ids = raw.get('order_ids')
            excess_qty = number(raw.get('qty'))
            excess_price = number(raw.get('price'))
            excess_fee = number(raw.get('fee'))
            excess_ts = number(raw.get('timestamp'))
            if (not isinstance(excess_ids, list) or not excess_ids
                    or not all(isinstance(order_id, str) for order_id in excess_ids)
                    or excess_qty is None or excess_qty <= 0.0
                    or excess_price is None or excess_price <= 0.0
                    or excess_fee is None or excess_ts is None):
                return None
            close_excess.append(CloseExcess(tuple(excess_ids), excess_qty, excess_price,
                                            excess_fee, excess_ts))
        fill_cursors: dict[str, float] = {}
        for key, raw in raw_cursors.items():
            qty = number(raw)
            if not isinstance(key, str) or qty is None or qty < 0.0:
                return None
            fill_cursors[key] = qty
        bindings: list[_EntryBinding] = []
        order_bindings: dict[str, int] = {}
        seqs: set[int] = set()
        for row in rows:
            if not isinstance(row, dict):
                return None
            seq = integer(row.get('seq'))
            entry_id = row.get('entry_id')
            init_size = number(row.get('init_size'))
            bound = number(row.get('bound'))
            sign = number(row.get('sign'))
            entry_price = number(row.get('entry_price'))
            order_ids = row.get('order_ids')
            if (seq is None or seq in seqs
                    or not (entry_id is None or isinstance(entry_id, str))
                    or init_size is None or init_size <= 0.0
                    or bound is None or bound <= 0.0 or sign not in (1.0, -1.0)
                    or entry_price is None or not isinstance(order_ids, list)
                    or not all(isinstance(order_id, str) and order_id not in order_bindings
                               for order_id in order_ids)
                    or len(set(order_ids)) != len(order_ids)):
                return None
            seqs.add(seq)
            binding = _EntryBinding(seq, entry_id, sign * init_size, entry_price)
            binding.bound = bound
            binding.sign = sign
            for order_id in order_ids:
                order_bindings[order_id] = len(bindings)
            bindings.append(binding)
        return EntryBookSnapshot(
            size=size, entry_seq=entry_seq, faithful=faithful, written_ms=written_ms,
            bindings=tuple(bindings), order_bindings=order_bindings,
            fill_cursors=fill_cursors, close_excess=tuple(close_excess),
            recovered_executions=tuple(recovered),
        )

    def restore_entry_book(self, snapshot: EntryBookSnapshot) -> None:
        """Replace the binding book with a stored one, verbatim.

        The bindings, the venue order ids whose further slices grow them, the
        sequence counter, the fill cursors, the close excesses
        (:meth:`note_close_excess`), the recovered executions
        (:meth:`note_recovered_execution`) and
        :attr:`~BrokerPosition.book_faithful` come back as they were written;
        the trade rows and the size are left alone. Whether the stored book
        fits the position is the caller's to judge.

        :param snapshot: The book :meth:`parse_entry_book_snapshot` read back.
        """
        self._entry_book = list(snapshot.bindings)
        self._order_bindings = {
            order_id: snapshot.bindings[index]
            for order_id, index in snapshot.order_bindings.items()
        }
        self._entry_seq = max(
            [snapshot.entry_seq, *(binding.seq for binding in snapshot.bindings)])
        self._fill_cursors = dict(snapshot.fill_cursors)
        self._close_excess = [copy.copy(excess) for excess in snapshot.close_excess]
        self._recovered_executions = [copy.copy(record)
                                      for record in snapshot.recovered_executions]
        self.book_faithful = snapshot.faithful

    def record_provisional_close(self, event: 'OrderEvent') -> ProvisionalClose:
        """
        Record a closing fill whose price is only an estimate.

        Booked like :meth:`record_fill`; the returned record lets
        :meth:`reprice_provisional_closes` move it to a real fill's price later.

        :param event: A fee-free closing fill at the estimated price.
        :return: The booked close.
        :raises ValueError: When the event carries a fee.
        """
        if event.fee:
            raise ValueError("a provisional close carries no fee")
        count_base = self.closed_trades_count
        closed_before = len(self.new_closed_trades)
        self.record_fill(event)
        trades = self.new_closed_trades[closed_before:]
        return ProvisionalClose(
            price=event.fill_price or 0.0, trades=trades,
            unpriced=[abs(trade.size) for trade in trades],
            entry_commissions=[trade.commission for trade in trades],
            profit=sum(trade.profit for trade in trades),
            count_base=count_base, booked_ms=int(event.timestamp * 1000.0),
        )

    def reprice_provisional_closes(
            self, closes: list[ProvisionalClose], qty: float, event: 'OrderEvent',
    ) -> float:
        """
        Move ``qty`` of provisionally booked closes to the price of ``event``'s fill.

        The trades keep their FIFO attribution, which is what the same fill
        reported on time books as well. Walked oldest first, each trade takes
        the fill's price, exit id, exit time and its share of the fill's fee,
        and the P&L, the win / loss counters, the percent sums and the exit
        equity of every later closed trade move with it; the closed-trade
        statistics are rebuilt from the state before the oldest close. A trade
        the fill explains only in part stays one record whose exit price is
        the quantity-weighted blend of the fill's and the estimate.

        :param closes: The provisional closes, oldest first.
        :param qty: The quantity of ``event``'s fill the closes contain.
        :param event: The fill, its ``fill_qty`` the whole fill its fee is for.
        :return: The quantity re-priced (less than ``qty`` when the closes
            hold less still at their estimate).
        """
        fill_qty = event.fill_qty or 0.0
        fill_price = event.fill_price or 0.0
        if qty <= 0.0 or fill_qty <= 0.0 or fill_price <= 0.0 or not closes:
            return 0.0
        fee_rate = event.fee / fill_qty
        remaining = qty
        shifts: dict[int, float] = {}
        changed: list[tuple[Trade, float]] = []
        for close in closes:
            if remaining <= 1e-12:
                break
            old_profit = close.profit
            for i, trade in enumerate(close.trades):
                if remaining <= 1e-12:
                    break
                unpriced = close.unpriced[i]
                if unpriced <= 1e-12:
                    continue
                part = unpriced if unpriced <= remaining + 1e-12 else remaining
                trade_profit = trade.profit
                base_equity = trade.exit_equity - trade_profit
                self._book_profit_ratio(trade, -1)
                trade.exit_price += (fill_price - close.price) * part / abs(trade.size)
                trade.exit_id = event.pine_id or ""
                trade.exit_time = int(event.timestamp * 1000.0)
                trade.commission += fee_rate * part
                changed.append((trade, fee_rate * part))
                trade.profit = (trade.exit_price - trade.entry_price) * trade.size - trade.commission
                entry_cost = abs(trade.size) * trade.entry_price + close.entry_commissions[i]
                trade.profit_percent = (trade.profit / entry_cost * 100.0) if entry_cost else 0.0
                self._book_profit_ratio(trade, 1)
                trade.exit_equity = base_equity + trade.profit
                shifts[id(trade)] = trade.profit - trade_profit
                close.profit += trade.profit - trade_profit
                close.unpriced[i] = round(unpriced - part, 12)
                remaining = round(remaining - part, 12)
            if close.profit != old_profit:
                self._count_close_profit(old_profit, -1)
                self._count_close_profit(close.profit, 1)
        if shifts:
            self._replay_closed_since(closes[0], shifts, changed)
        return round(qty - max(remaining, 0.0), 12)

    def _replay_closed_since(self, close: ProvisionalClose, shifts: dict[int, float],
                             changed: Sequence[tuple[Trade, float]]) -> None:
        """Carry re-priced profits into the trades closed since ``close`` and the statistics.

        :param close: The oldest provisional close.
        :param shifts: The profit change of each re-priced trade, by ``id``.
        :param changed: Each re-priced trade with the commission it took.
        """
        since = self.closed_trades_count - close.count_base
        kept = self._kept_closed()
        tail = kept[-since:] if since > 0 else []
        self._mark_closed_dirty(close.count_base + 1)
        kept_ids = {id(trade) for trade in kept}
        folded = [(trade, commission) for trade, commission in changed
                  if id(trade) not in kept_ids]
        for trade, commission in folded:
            # Folded already (nothing held it any more): its change moves the base.
            self._stats_base.amend(trade, shifts[id(trade)], commission)
        if folded:
            _blog_warning(
                "re-priced %d closed trade(s) already folded into the statistics: their "
                "sums and counts move, the streaks and the largest trades stay as they "
                "were", len(folded),
            )
        shift = 0.0
        for trade in tail:
            trade.exit_equity += shift
            shift += shifts.get(id(trade), 0.0)
        self._rebuild_closed_trade_stats()

    def _count_close_profit(self, profit: float, sign: int) -> None:
        """Book (``sign`` 1) or unbook (-1) a closing fill's realized profit and its counter."""
        self.netprofit += sign * profit
        if profit > 0.0:
            self.grossprofit += sign * profit
            self.wintrades += sign
        elif profit < 0.0:
            self.grossloss += sign * profit
            self.losstrades += sign
        else:
            self.eventrades += sign

    def _book_profit_ratio(self, trade: Trade, sign: int) -> None:
        """Book (``sign`` 1) or unbook (-1) a closed trade in the percent sums."""
        ratio = trade.profit_percent / 100.0
        self.sum_profit_ratio += sign * ratio
        if trade.profit > 0.0:
            self.sum_win_profit_ratio += sign * ratio
        elif trade.profit < 0.0:
            self.sum_loss_profit_ratio += sign * ratio

    def flatten_nontradable_dust(
            self, fill_price: float, event: 'OrderEvent',
    ) -> list[str]:
        """Book every remaining open trade closed as non-tradable dust.

        Called by the sync engine when a closing fill leaves the aggregate
        below the venue's minimum tradable quantity: order quantities are
        grid-quantized, so no venue order can ever close the residual.
        Keeping the slice open would also keep its entry out of the
        closed-entry cleanup, leaving the entry's full-size protective
        legs resting against inventory the account no longer holds.

        The bindings still open are spent with it and added to
        :attr:`~BrokerPosition.last_spent_entry_ids`, after those of the closing
        fill.

        :param fill_price: Exit price the dust slices are booked at (the
            closing fill's own price).
        :param event: The closing :class:`OrderEvent` whose fill left the
            sub-step residual.
        :return: The distinct entry ids the flatten consumed, oldest first.
        """
        self.clear_entry_book()
        consumed: list[str] = []
        for trade in list(self.open_trades):
            self._close_trade(trade, fill_price, event, fee_share=0.0)
            profit = trade.profit
            self.netprofit += profit
            if profit > 0.0:
                self.grossprofit += profit
                self.wintrades += 1
            elif profit < 0.0:
                self.grossloss += profit
                self.losstrades += 1
            else:
                self.eventrades += 1
            if trade.entry_id is not None and trade.entry_id not in consumed:
                consumed.append(trade.entry_id)
        self.size = 0.0
        self.sign = 0.0
        self.avg_price = na_float
        self.openprofit = 0.0
        self.open_commission = 0.0
        return consumed

    def update_unrealized_pnl(self, current_price: float) -> None:
        """Mark open trades and :attr:`openprofit` at the given price.

        Per-trade returns include the exchange-reported entry fees;
        :attr:`openprofit` tracks the aggregate gross unrealized profit.

        Also rolls the :attr:`~BrokerPosition.max_equity` peak forward and the
        :attr:`max_drawdown` running maximum off the live price — these feed
        :meth:`_peak_equity` and :meth:`_is_max_drawdown_breached` so the
        broker risk gates see real-time equity, not just realized P&L.
        """
        self._current_price = current_price
        if not self.open_trades or current_price <= 0.0:
            self.openprofit = 0.0
        else:
            total = 0.0
            for trade in self.open_trades:
                gross_profit = (current_price - trade.entry_price) * trade.size
                trade.profit = gross_profit - trade.commission
                entry_cost = abs(trade.size) * trade.entry_price + trade.commission
                trade.profit_percent = trade.profit / entry_cost * 100.0 if entry_cost else 0.0
                total += gross_profit
            self.openprofit = total
        eq = float(self.equity)
        if eq > self.max_equity:
            self.max_equity = eq
        if eq < self.min_equity:
            self.min_equity = eq
        # Drawdown is measured from the running peak, run-up from the running
        # trough — the same metrics the sim fields track, just sourced from
        # mark-to-market: a live account has no bar path to walk. Each percent
        # divides by its excursion's HIGHER endpoint, like the sim's.
        if self.max_equity > -float("inf"):
            dd = self.max_equity - eq
            if dd > self.max_drawdown:
                self.max_drawdown = dd
            if self.max_equity > 0.0:
                dd_percent = dd / self.max_equity * 100.0
                if dd_percent > self.max_drawdown_percent:
                    self.max_drawdown_percent = dd_percent
        if self.min_equity < float("inf"):
            ru = eq - self.min_equity
            if ru > self.max_runup:
                self.max_runup = ru
            if eq > 0.0:
                ru_percent = ru / eq * 100.0
                if ru_percent > self.max_runup_percent:
                    self.max_runup_percent = ru_percent

    def _peak_equity(self) -> float:
        """Reference equity for ``max_drawdown(percent_of_equity)``.

        Falls back to initial capital before the first
        :meth:`update_unrealized_pnl` (or fill) primes ``max_equity``.
        """
        # noinspection PyProtectedMember
        initial = float(lib._script.initial_capital)
        if self.max_equity == -float("inf"):
            return initial
        return max(initial, float(self.max_equity))

    # === Risk management hooks (called by the runner once per bar) =========

    def _note_trading_day(self, bar_time: int) -> int | None:
        """Remember the current bar as its trading day's first one, if it is.

        The daily loss limit counts from the day's open, while the rollover runs
        at a bar close, and later than the day's first bar when that one was a
        warmup or a catch-up bar. So every new bar passes here
        (:meth:`observe_bar`).

        :param bar_time: The current bar's open time (epoch ms).
        :return: The bar's trading day, ``None`` when it is not known.
        """
        try:
            # Statically a value (module_property), at runtime still the function
            trading_day = int(lib.time_tradingday())
        except (AttributeError, TypeError, ValueError):
            return None
        if self._day_open is None or self._day_open[0] != trading_day:
            self._day_open = trading_day, bar_time, self.o
        return trading_day

    def _equity_at_open(self, open_time: int, open_price: float) -> float:
        """The equity as it stood at a past bar's open.

        What was booked since is left out: the profit of a trade closed after the
        open, and every trade entered after it. A trade held at the open is marked
        at the open price, also when it has been closed since.

        :param open_time: The bar's open time (epoch ms).
        :param open_price: The bar's open price.
        :return: The equity at that open.
        """
        held = [t for t in self.open_trades if t.entry_time < open_time]
        # noinspection PyProtectedMember
        equity = float(lib._script.initial_capital) + float(self.netprofit)
        for trade in self.closed_trades:
            if trade.exit_time >= open_time:
                equity -= trade.profit
                if trade.entry_time < open_time:
                    held.append(trade)
        for trade in held:
            equity += (open_price - trade.entry_price) * trade.size
        return equity

    def _handle_bar_open_risk(self) -> None:
        """Day-rollover bookkeeping, run at each bar's close before the script.

        Mirrors the rollover block in
        :meth:`SimPosition._process_at_bar_open`: on a new trading day,
        update ``risk_cons_loss_days`` from the prior-day equity delta,
        reset the intraday anchors, and immediately halt if the
        consecutive-loss-day cap is breached so the script cannot queue a new
        entry. Distinct name from the sim hook because the
        sim variant takes an ``ohlc`` argument and runs additional
        simulator-specific work — the broker version only does
        risk-related rollover.

        The daily loss counts from the equity at the day's open
        (:meth:`_equity_at_open`), the consecutive loss days from the equity at
        this close.
        """
        # noinspection PyProtectedMember
        bar_time = int(lib._time)
        current_trading_day = self._note_trading_day(bar_time)
        if current_trading_day is None:
            return
        # A ``max_intraday_loss`` halt expires with its day — release it before
        # the permanent-halt gate below, or the run would never trade again.
        self._release_intraday_halt(current_trading_day)
        if self.risk_halt_trading:
            return
        if current_trading_day == self.risk_last_trading_day:
            return
        current_equity = float(self.equity)
        day_open_time, day_open_price = bar_time, self.o
        # On the very first bar there is no prior day to compare against —
        # initialise the trailing-equity anchor without touching the counter.
        if self.risk_last_trading_day != -1:
            if current_equity < self.risk_last_day_equity:
                self.risk_cons_loss_days += 1
            else:
                self.risk_cons_loss_days = 0
            # A run that only starts now counts from its first bar instead: it
            # held nothing earlier in the day.
            if self._day_open is not None:
                day_open_time, day_open_price = self._day_open[1:]
        self.risk_last_day_equity = current_equity
        self.risk_intraday_start_equity = self._equity_at_open(day_open_time, day_open_price)
        self.risk_last_trading_day = current_trading_day
        self.risk_intraday_filled_orders = 0
        if self._is_max_cons_loss_days_breached():
            self._trigger_risk_halt("Max consecutive loss days reached")

    def _enforce_post_bar_risk(self) -> None:
        """Run the post-bar ``strategy.risk.*`` checks.

        Called by the runner after the script executes and before the next
        :meth:`OrderSyncEngine.sync` so the queued risk-close goes out in
        the same dispatch cycle. The first triggered rule wins.
        """
        if self.risk_halt_trading:
            return
        if self._is_max_drawdown_breached():
            self._trigger_risk_halt("Max drawdown reached")
            return
        if self._is_max_intraday_loss_breached():
            self._trigger_risk_halt("Max intraday loss reached", until_day_end=True)
            return
        if self._is_max_cons_loss_days_breached():
            self._trigger_risk_halt("Max consecutive loss days reached")

    def _trigger_risk_halt(self, reason: str, *, until_day_end: bool = False) -> None:
        """Cancel pending orders, queue a market close, set the halt flag.

        Differs from :meth:`SimPosition._trigger_risk_halt` in two ways: no
        synthetic fill (the exchange owns fills, not the position), and no
        OHLC arguments (the close is a plain market order, the broker
        decides the fill price). The close is the order ``strategy.close_all()``
        books: under any other exit id the sync engine takes it for a
        ``strategy.exit`` bracket, and one without price levels closes nothing.
        The next :meth:`OrderSyncEngine.sync` observes the cleared books plus
        the queued close and dispatches accordingly.

        :param reason: Rule name embedded in the queued close's comment.
        :param until_day_end: Stamp the halt with the current trading day so
            :meth:`_release_intraday_halt` lifts it at the next rollover —
            ``max_intraday_loss`` blocks the rest of the day, not the run.
        """
        # noinspection PyProtectedMember
        from pynecore.lib.strategy import Order, _order_type_close
        self.entry_orders.clear()
        self.exit_orders.clear()
        if self.size != 0.0:
            close_order = Order(
                None, -self.size,
                exit_id=CLOSE_ALL_EXIT_ID,
                order_type=_order_type_close,
                comment=f"Close Position ({reason})",
            )
            self._add_order(close_order)
        self.risk_halt_trading = True
        self.risk_halt_day = self.risk_last_trading_day if until_day_end else -1

    def record_liquidation(self, event: 'OrderEvent') -> None:
        """Record an exchange-initiated liquidation — close all open trades and bindings."""
        if not self.open_trades:
            return
        self.last_spent_entry_ids = []
        self.clear_entry_book()
        fill_price = event.fill_price or 0.0
        for trade in list(self.open_trades):
            self._close_trade(trade, fill_price, event, fee_share=event.fee / max(len(self.open_trades), 1))
            self.netprofit += trade.profit
            if trade.profit > 0.0:
                self.grossprofit += trade.profit
                self.wintrades += 1
            elif trade.profit < 0.0:
                self.grossloss += trade.profit
                self.losstrades += 1
            else:
                self.eventrades += 1
        self.size = 0.0
        self.sign = 0.0
        self.avg_price = na_float
        self.openprofit = 0.0
        self.open_commission = 0.0

    # === Strategy statistics persistence ===

    @property
    def bar_remap_pending(self) -> bool:
        """Whether restored trades still wait for bars of this process (:meth:`observe_bar`)."""
        return self.bar_remap is not None

    def _mark_closed_dirty(self, trade_no: int) -> None:
        """Note that closed trade ``trade_no`` (1-based) changed, and with it every later one."""
        if self._closed_dirty_from is None or trade_no < self._closed_dirty_from:
            self._closed_dirty_from = trade_no

    def _bar_anchor_of(self, trade: Trade) -> tuple[int, int] | None:
        """The bar a trade's stored bar indexes count against (:func:`trade_to_payload`)."""
        remap = self.bar_remap
        if remap is not None:
            anchor = remap.trade_anchors.get(id(trade))
            if anchor is not None:
                return anchor
            if remap.waits_timed(trade):
                return None
        # noinspection PyProtectedMember
        bar_time = int(lib._time)
        if bar_time <= 0:
            return None
        return int(getattr(lib, 'bar_index', 0)), bar_time

    def strategy_state_payload(self) -> tuple[dict[str, Any], str, str]:
        """The strategy statistics a restart restores (:meth:`restore_strategy_state`).

        The aggregates every ``strategy.*`` total derives from, the cumulative
        closed-trade statistics and those of the trades folded away
        (:attr:`_stats_base`), the open trades, the restored trades the venue
        no longer holds (:meth:`book_restart_held_close`) and the restored
        trades closed out at their entry price (:meth:`close_out_restored_held`);
        the closed trades themselves are stored row by row
        (:meth:`closed_trade_rows`). A trade carries the fee targets that hold
        it (``fee_refs``), so a fee reported after a restart lands where it
        would have without one (:meth:`book_fill_fee`).

        :return: The record; its key without what the mark-to-market moves on
            every price, which changes only when a fill, a fee or a bar's risk
            bookkeeping changed the statistics; and its key without the bar
            anchors, which changes when any statistic did.
        """
        aggregates: dict[str, Any] = {}
        for name in _STATE_FLOAT_FIELDS:
            aggregates[name] = encode_float(getattr(self, name))
        for name in _STATE_INT_FIELDS:
            aggregates[name] = int(getattr(self, name))
        aggregates['risk_halt_trading'] = bool(self.risk_halt_trading)
        first_no = self._first_kept_no()
        kept_no = {id(trade): first_no + i for i, trade in enumerate(self._kept_closed())}
        payload: dict[str, Any] = {
            'version': STRATEGY_STATE_VERSION,
            'aggregates': aggregates,
            'closed_trade_stats': closed_trade_stats_to_payload(self._closed_trade_stats),
            'stats_base': closed_trade_stats_to_payload(self._stats_base),
            'closed_kept_from': first_no,
            'open_trades': [self._trade_record(t) for t in self.open_trades],
            'held_trades': [self._trade_record(t) for t in self._restored_held],
            'held_closed_out': [
                {'trade_no': kept_no[id(close.trades[0])], 'price': encode_float(close.price),
                 'unpriced': encode_float(close.unpriced[0]),
                 'entry_commission': encode_float(close.entry_commissions[0]),
                 'profit': encode_float(close.profit), 'booked_ms': close.booked_ms}
                for close in self._held_closed_out if id(close.trades[0]) in kept_no
            ],
        }
        held = [{name: value for name, value in trade.items() if name != 'bar_anchor'}
                for trade in payload['held_trades']]
        key = {
            **payload,
            'aggregates': {name: value for name, value in aggregates.items()
                           if name not in _STATE_MARK_FIELDS},
            'open_trades': [{name: value for name, value in trade.items()
                             if name not in _TRADE_MARK_FIELDS}
                            for trade in payload['open_trades']],
            'held_trades': held,
        }
        mark_key = {
            **payload,
            'open_trades': [{name: value for name, value in trade.items()
                             if name != 'bar_anchor'}
                            for trade in payload['open_trades']],
            'held_trades': held,
        }
        return payload, json.dumps(key, sort_keys=True), json.dumps(mark_key, sort_keys=True)

    def _trade_record(self, trade: Trade) -> dict[str, Any]:
        """A trade's stored record: :func:`trade_to_payload` plus the fee targets holding it.

        ``fee_refs`` lists ``[fill id, share, opened, close profit]`` for every
        fee target (:attr:`_fee_targets`) that holds the trade.
        """
        record = trade_to_payload(trade, self._bar_anchor_of(trade))
        refs: list[list[Any]] = []
        for fill_id in self._fee_refs.get(id(trade), ()):
            target = self._fee_targets[fill_id]
            for held, share, opened in target.trades:
                if held is trade:
                    refs.append([fill_id, share, opened, target.close_profit])
        record['fee_refs'] = refs
        return record

    def closed_trade_rows(self) -> tuple[dict[int, tuple[int, dict[str, Any]]], int, int | None]:
        """The closed trades changed since the last store write, as store rows.

        A newly closed trade, a fee booked onto a closed trade (which moves the
        exit equity of every later one too) and a re-priced close mark their
        trade and every later one. The store keeps the rows of every trade
        still kept (:meth:`_kept_closed`): :attr:`closed_trades` (the newest
        :data:`~pynecore.core.closed_trade_stats.STRATEGY_CLOSED_TRADES_LIMIT`,
        at most) and the evicted trades a later change may still reach.

        :return: Trade number -> ``(exit time in epoch ms, record)`` of the
            changed trades still kept, the lowest trade number the store keeps,
            and the change mark to hand to :meth:`closed_trade_rows_written`
            once the rows landed.
        """
        mark = self._closed_dirty_from
        keep_from = self._first_kept_no()
        if mark is None:
            return {}, keep_from, None
        kept = self._kept_closed()
        rows: dict[int, tuple[int, dict[str, Any]]] = {}
        for i in range(max(0, mark - keep_from), len(kept)):
            trade = kept[i]
            rows[keep_from + i] = (int(trade.exit_time), self._trade_record(trade))
        return rows, keep_from, mark

    def closed_trade_rows_written(self, mark: int | None) -> None:
        """The rows of :meth:`closed_trade_rows` taken with ``mark`` are stored."""
        if mark is not None and self._closed_dirty_from == mark:
            self._closed_dirty_from = None

    @staticmethod
    def stored_closed_trades_count(payload: dict[str, Any]) -> int:
        """The closed-trade count of a stored record of :meth:`strategy_state_payload`.

        :raises ValueError: When the record holds no valid count.
        """
        aggregates = payload.get('aggregates')
        if not isinstance(aggregates, dict):
            raise ValueError("the strategy state holds no aggregates")
        return decode_int(aggregates.get('closed_trades_count'))

    @staticmethod
    def stored_closed_kept_from(payload: dict[str, Any]) -> int:
        """The lowest trade number a stored :meth:`strategy_state_payload` record keeps a row of.

        :raises ValueError: When the record holds no valid number.
        """
        return decode_int(payload.get('closed_kept_from'))

    def restore_strategy_state(self, payload: dict[str, Any],
                               closed_rows: Sequence[tuple[int, dict[str, Any]]],
                               since_ms: int) -> str:
        """Restore the strategy statistics a previous process of the run stored.

        Called once by the sync engine on a fresh position, before it books
        anything. The aggregates and the cumulative closed-trade statistics
        come back as they were stored, and so do those of the trades folded
        away (:attr:`_stats_base`). The closed trades come back from the rows
        (every kept trade, from the stored ``closed_kept_from`` to the stored
        count): the newest
        :data:`~pynecore.core.closed_trade_stats.STRATEGY_CLOSED_TRADES_LIMIT`
        that closed at or after ``since_ms`` are listed (:attr:`closed_trades`), the older
        ones are evicted (:attr:`_evicted`) and folded into the base unless a
        fee target or a close-out still holds them (:meth:`_fold_evicted`).
        The fee targets come back from the trades' ``fee_refs``. The stored
        open trades, and the restored trades a previous restart still held,
        wait in :attr:`_restored_held` (oldest first) until the startup
        adoption takes back the ones the venue still holds
        (:meth:`resume_restored_trades`, :meth:`reconstruct_parent_trade`) or
        a fill an earlier process
        journaled closes them (:meth:`book_restart_held_close`). Every restored
        trade waits for the bar-index remap (:attr:`bar_remap`).

        :param payload: A record of :meth:`strategy_state_payload`.
        :param closed_rows: ``(trade number, record)`` of the stored closed
            trades from ``closed_kept_from`` on, in trade-number order.
        :param since_ms: The retention cutoff (epoch ms): an older trade is
            not listed.
        :return: A summary for the log.
        :raises ValueError: When the record is malformed, of another version,
            or its rows do not run without a gap from ``closed_kept_from`` to
            the count; nothing is restored then.
        """
        if payload.get('version') != STRATEGY_STATE_VERSION:
            raise ValueError(f"unknown strategy state version {payload.get('version')!r}")
        aggregates = payload.get('aggregates')
        if not isinstance(aggregates, dict):
            raise ValueError("the strategy state holds no aggregates")
        values: dict[str, Any] = {}
        try:
            for name in _STATE_FLOAT_FIELDS:
                values[name] = decode_float(aggregates[name], _STATE_MISSING.get(name, na_float))
            for name in _STATE_INT_FIELDS:
                values[name] = decode_int(aggregates[name])
            halted = aggregates['risk_halt_trading']
        except KeyError as exc:
            raise ValueError(f"strategy state field {exc} is missing") from exc
        if not isinstance(halted, bool):
            raise ValueError(f"risk_halt_trading is not a bool: {halted!r}")
        stats_payload = payload.get('closed_trade_stats')
        if not isinstance(stats_payload, dict):
            raise ValueError("the strategy state holds no closed-trade statistics")
        stats = closed_trade_stats_from_payload(stats_payload)
        base_payload = payload.get('stats_base')
        if not isinstance(base_payload, dict):
            raise ValueError("the strategy state holds no base statistics")
        base = closed_trade_stats_from_payload(base_payload)
        refs: list[tuple[Trade, list[Any]]] = []

        def restored(record: Any, where: str) -> tuple[Trade, tuple[int, int] | None]:
            if not isinstance(record, dict):
                raise ValueError(f"a record of {where} is not an object")
            trade = trade_from_payload(record)
            fee_refs = record.get('fee_refs', [])
            if not isinstance(fee_refs, list):
                raise ValueError(f"the fee_refs of a record of {where} are not a list")
            refs.append((trade, fee_refs))
            return trade, trade_anchor_of_payload(record)

        count = values['closed_trades_count']
        kept_from = self.stored_closed_kept_from(payload)
        kept: list[tuple[Trade, tuple[int, int] | None]] = []
        for trade_no, record in closed_rows:
            if trade_no > count:
                continue
            if trade_no != kept_from + len(kept):
                raise ValueError(f"stored closed trade #{kept_from + len(kept)} is missing")
            kept.append(restored(record, f"closed trade #{trade_no}"))
        if kept_from + len(kept) != count + 1:
            raise ValueError(f"stored closed trades end at #{kept_from + len(kept) - 1}, "
                             f"the count is {count}")
        held: list[tuple[Trade, tuple[int, int] | None]] = []
        starts: dict[str, int] = {}
        for key in ('held_trades', 'open_trades'):
            records = payload.get(key)
            if not isinstance(records, list):
                raise ValueError(f"the strategy state holds no {key}")
            starts[key] = len(held)
            held.extend(restored(record, key) for record in records)
        closed_out_records = payload.get('held_closed_out')
        if not isinstance(closed_out_records, list):
            raise ValueError("the strategy state holds no held_closed_out")
        closed_out: list[ProvisionalClose] = []
        for record in closed_out_records:
            if not isinstance(record, dict):
                raise ValueError("a record of held_closed_out is not an object")
            index = decode_int(record.get('trade_no')) - kept_from
            if not 0 <= index < len(kept):
                raise ValueError("a closed-out trade is not among the kept ones")
            trade = kept[index][0]
            closed_out.append(ProvisionalClose(
                price=decode_float(record.get('price')), trades=[trade],
                unpriced=[decode_float(record.get('unpriced'))],
                entry_commissions=[decode_float(record.get('entry_commission'))],
                profit=decode_float(record.get('profit')), count_base=kept_from + index - 1,
                booked_ms=decode_int(record.get('booked_ms', trade.exit_time)),
            ))
        targets: OrderedDict[str, _FeeTarget] = OrderedDict()
        for trade, fee_refs in refs:
            for ref in fee_refs:
                if (not isinstance(ref, list) or len(ref) != 4 or not isinstance(ref[0], str)
                        or not isinstance(ref[2], bool)):
                    raise ValueError(f"malformed fee ref {ref!r}")
                target = targets.setdefault(ref[0], _FeeTarget())
                target.trades.append((trade, decode_float(ref[1]), ref[2]))
                target.close_profit = None if ref[3] is None else decode_float(ref[3])
        while len(targets) > _FEE_TARGETS_CAP:
            targets.popitem(last=False)
        listed = min(len(kept), _trade_stats.STRATEGY_CLOSED_TRADES_LIMIT)
        while listed > 0 and kept[len(kept) - listed][0].exit_time < since_ms:
            listed -= 1

        for name, value in values.items():
            setattr(self, name, value)
        self.risk_halt_trading = halted
        self._closed_trade_stats = stats
        self._stats_base = base
        self._evicted = deque(trade for trade, _anchor in kept[:len(kept) - listed])
        self.closed_trades = deque((trade for trade, _anchor in kept[len(kept) - listed:]),
                                   maxlen=_trade_stats.STRATEGY_CLOSED_TRADES_LIMIT)
        self._fee_targets = targets
        self._fee_refs = {}
        for fill_id, target in targets.items():
            self._index_fee_target(fill_id, target)
        self._held_closed_out = closed_out
        self._restored_held = [trade for trade, _anchor in held]
        self._restored_rank = {id(trade): rank for rank, (trade, _anchor) in enumerate(held)}
        self._restored_open = tuple(trade for trade, _anchor in held[starts['open_trades']:])
        self._restore_claims_open = True
        self._closed_dirty_from = None
        # Folded before the remap: a folded trade's two bar indexes still count
        # in one numbering, so its bar length is right.
        self.bar_remap = None
        self._fold_evicted()
        folded = len(kept) - listed - len(self._evicted)
        remap = BarIndexRemap()
        for trade, anchor in (*kept[folded:], *held):
            if anchor is None:
                remap.add_timed(trade)
            else:
                remap.add_anchored(trade, anchor)
        self.bar_remap = None if remap.done else remap
        return (f"{count} closed trade(s), {listed} of them listed, "
                f"{len(held)} open trade(s), net profit {self.netprofit}")

    def resume_restored_trades(self, size: float) -> bool:
        """Take the stored open trades back as they were, when they make up ``size``.

        For a startup that found nothing changed since the last book write:
        the position is then exactly the trades the earlier process held, in
        its own order and split. They need not match the order journal per
        entry id: the trade rows settle FIFO while the binding book settles a
        bracket fill by its origin, so with several entries open the two may
        hold different ids, and a journal in a venue wire unit names no
        base quantity per entry. The binding book is left to the caller.

        :param size: The adopted signed size.
        :return: Whether the trades were taken back; ``False`` changes nothing.
        """
        trades = self._restored_open
        if not self._restore_claims_open or not trades or size == 0.0:
            return False
        sign = 1.0 if size > 0.0 else -1.0
        held = sum(float(trade.size) for trade in trades)
        if (any(trade.sign != sign for trade in trades)
                or abs(held - size) > 1e-9 * max(abs(size), 1.0)):
            return False
        resumed = {id(trade) for trade in trades}
        self._restored_held = [t for t in self._restored_held if id(t) not in resumed]
        self.open_trades[:] = trades
        self.open_commission = float(sum(t.commission for t in trades))
        return True

    def _claim_restored(self, entry_id: str, size: float) -> tuple[list[Trade], float]:
        """Take the restored trades of ``entry_id`` that hold ``size``, newest first.

        :param entry_id: The adopted parent's entry id.
        :param size: The parent's signed size.
        :return: The claimed trades, oldest first, and the quantity they do
            not cover. A restored trade larger than what is still needed is
            split: its newer part is claimed, the older part stays restored.
        """
        need = abs(size)
        if not self._restore_claims_open or not self._restored_held or need <= 0.0:
            return [], need
        sign = 1.0 if size > 0.0 else -1.0
        claimed: list[Trade] = []
        for i in range(len(self._restored_held) - 1, -1, -1):
            if need <= 1e-12 * max(1.0, abs(size)):
                break
            trade = self._restored_held[i]
            if trade.entry_id != entry_id or trade.sign != sign:
                continue
            held = abs(trade.size)
            if held <= need + 1e-12 * max(1.0, need):
                del self._restored_held[i]
                claimed.insert(0, trade)
                need -= held
                continue
            older = self._split_restored(trade, held - need)
            self._restored_held[i] = older
            claimed.insert(0, trade)
            need = 0.0
        return claimed, max(0.0, need)

    def _split_restored(self, trade: Trade, qty: float) -> Trade:
        """Split ``qty`` off a restored trade into a new piece, the commission by quantity.

        :return: The piece; ``trade`` keeps the rest.
        """
        held = abs(trade.size)
        piece = copy.copy(trade)
        piece.size = trade.sign * qty
        piece.commission = trade.commission * (qty / held)
        trade.size -= piece.size
        trade.commission -= piece.commission
        self._split_fee_targets(trade, piece, qty / held)
        self._restored_rank[id(piece)] = self._restored_rank.get(id(trade), 0)
        if self.bar_remap is not None:
            self.bar_remap.follow(trade, piece)
        return piece

    def finish_restore_claims(self) -> None:
        """End the startup adoption's claims of restored trades (:meth:`reconstruct_parent_trade`).

        The claimed trades take the order they were stored in, ahead of the
        trades the adoption made at the venue's price, so later closes walk
        them FIFO as the previous process would have. What stays restored is
        what the venue no longer holds (:meth:`book_restart_held_close`).
        No-op once the claims ended.
        """
        if not self._restore_claims_open:
            return
        self._restore_claims_open = False
        self._restored_open = ()
        rank = self._restored_rank
        last = len(rank)
        self.open_trades.sort(key=lambda trade: rank.get(id(trade), last))
        self.open_commission = float(sum(t.commission for t in self.open_trades))
        if self._restored_held:
            _blog_info(
                "startup: %d restored trade(s) (%s) are no longer held by the venue — a "
                "close an earlier process journaled books their profit when it is "
                "delivered", len(self._restored_held),
                ", ".join(f"{t.entry_id}={t.size}" for t in self._restored_held),
            )

    def book_restart_held_close(self, event: 'OrderEvent', fee: float) -> bool:
        """Close restored trades with a closing fill an earlier process journaled.

        The fill (:attr:`~pynecore.core.broker.models.OrderEvent.journaled_before_restart`)
        is in the position this process started with, so nothing of the
        position, the binding book or the fill cursors moves. What it closed
        are restored trades the venue no longer holds
        (:attr:`_restored_held`): those of the fill's ``from_entry`` (of its
        ``pine_id`` for a bracket leg labelled with the parent's own id), any
        on the closed side when none of the entry is held, oldest first. A trade
        entered after the fill, or closed out before it, is not one it closed. Each
        piece closes at the fill's price with its share of ``fee``, on the bar
        the fill's time falls in (the current bar when that bar is beyond the
        runner's reach, see :func:`_bar_index_at`), and the
        profit is booked like a closing fill's (:meth:`record_fill`): the net
        profit, the win / loss counters, the percent sums, the closed-trade
        statistics. A later fee of the fill goes to the same trades
        (:meth:`book_fill_fee`). What no restored trade holds re-prices the
        restored trades already closed out at their entry price
        (:meth:`close_out_restored_held`), the same way: their exit price, fee
        and profit become the fill's.

        :param event: The closing fill.
        :param fee: The part of the fill's commission not accounted yet.
        :return: Whether a restored trade was closed or re-priced.
        """
        fill_qty = event.fill_qty or 0.0
        fill_price = event.fill_price or 0.0
        if (fill_qty <= 0.0 or fill_price <= 0.0
                or not (self._restored_held or self._held_closed_out)):
            return False
        closed_sign = -1.0 if event.order.side == 'buy' else 1.0
        entry_id = event.from_entry or (
            event.pine_id if event.leg_type in _BOUND_LEG_TYPES else None)
        time_ms = int(event.timestamp * 1000.0)
        held = [t for t in self._restored_held
                if t.sign == closed_sign and t.entry_time <= time_ms]
        candidates = [t for t in held if entry_id is None or t.entry_id == entry_id] or held
        target = _FeeTarget()
        remaining = self._close_held(candidates, event, fee, target)
        if target.trades:
            self._note_fee_target(event, target)
        repriced = 0.0
        if remaining > 1e-12 * max(1.0, fill_qty) and self._held_closed_out:
            closed_out = [close for close in self._held_closed_out
                          if close.trades[0].sign == closed_sign
                          and close.trades[0].entry_time <= time_ms <= close.booked_ms]
            closes = [close for close in closed_out if entry_id is None
                      or close.trades[0].entry_id == entry_id] or closed_out
            if closes:
                repriced = self.reprice_provisional_closes(
                    closes, remaining, replace(event, fee=fee))
                remaining -= repriced
                self._held_closed_out = [close for close in self._held_closed_out
                                         if any(qty > 1e-12 for qty in close.unpriced)]
                self._fold_evicted()
        if not target.trades and repriced <= 0.0:
            return False
        if remaining > 1e-12 * max(1.0, fill_qty):
            _blog_warning(
                "journaled close %s (qty=%s) closed only %s of restored trades — the rest "
                "closed exposure the restored statistics do not hold, its profit is not "
                "booked", event.fill_id, fill_qty, fill_qty - remaining,
            )
        return True

    def _close_held(self, candidates: list[Trade], event: 'OrderEvent', fee: float,
                    target: _FeeTarget) -> float:
        """Close restored trades the venue no longer holds with a fill, in the given order.

        :param candidates: Trades of :attr:`~BrokerPosition._restored_held` the fill closed.
        :param event: The fill; its ``fill_qty`` and ``fill_price`` are positive.
        :param fee: The fill's commission, shared by quantity.
        :param target: Takes the closed trades and their profit.
        :return: The fill's quantity the trades do not cover.
        """
        fill_qty = event.fill_qty or 0.0
        remaining = fill_qty
        profit = 0.0
        exit_bar = _bar_index_at(int(event.timestamp * 1000.0))
        for trade in candidates:
            if remaining <= 1e-12 * max(1.0, fill_qty):
                break
            held = abs(trade.size)
            if held <= remaining + 1e-12 * max(1.0, remaining):
                self._restored_held.remove(trade)
                piece, part = trade, held
            else:
                piece, part = self._split_restored(trade, remaining), remaining
                if self.bar_remap is not None:
                    self.bar_remap.forget(piece)
            self._close_trade(piece, event.fill_price or 0.0, event,
                              fee_share=fee * (part / fill_qty), exit_bar_index=exit_bar)
            target.trades.append((piece, part / fill_qty, False))
            profit += piece.profit
            remaining -= part
        if target.trades:
            self._count_close_profit(profit, 1)
            target.close_profit = profit
        return remaining

    def book_restart_held_entry(self, event: 'OrderEvent', fee: float) -> None:
        """Make the trade of an entry fill an earlier process journaled but never booked.

        The fill (:attr:`~OrderEvent.journaled_before_restart`)
        is in the position this process started with, or was in it until a
        later fill closed it, so nothing of the position, the binding book or
        the fill cursors moves. No stored trade holds it: the stored
        statistics hold exactly the fills with a receipt.

        A fill against restored trades of the other side the venue no longer
        holds closed them first, like any entry that turns the position
        around. The rest opened a trade at the fill's own price and time:

        - Before the startup adoption claimed the restored trades, it joins
          them (:attr:`~BrokerPosition._restored_held`) as the newest one, and the adoption or
          a closing fill takes it from there like the others.
        - Afterwards the adoption has already made a trade at the venue's
          average price for what it could not explain: the fill's trade takes
          its place. What is not among those the venue has closed since. It
          closed the oldest trades of the entry first, so the fill's trade
          takes the place of older open ones, and those (without any, the
          fill's own rest) wait in :attr:`~BrokerPosition._restored_held` for the close.

        Only the fee is booked when this process closed an adopted trade of
        the entry before the fill arrived.

        :param event: The entry fill, with a positive quantity and price.
        :param fee: The part of the fill's commission not accounted yet.
        """
        fill_qty = event.fill_qty or 0.0
        dust = 1e-12 * max(1.0, fill_qty)
        sign = 1.0 if event.order.side == 'buy' else -1.0
        time_ms = int(event.timestamp * 1000.0)
        if any(t.entry_id == event.pine_id and t.entry_time == 0 and t.exit_time >= time_ms
               for t in self.closed_trades):
            # This process closed the adopted trade before the fill came: the fill
            # may be in it, and only its fee is certainly missing.
            self.book_fill_fee(event.fill_id or '', fee, entry_id=event.pine_id, opening=True)
            return
        target = _FeeTarget()
        left = self._close_held([t for t in self._restored_held if t.sign != sign],
                                event, fee, target)
        opened = left

        def fill_trade(qty: float, carried: float = 0.0) -> Trade:
            bar = _bar_index_at(time_ms)
            made = Trade(
                size=sign * qty, entry_id=event.pine_id,
                entry_bar_index=int(getattr(lib, 'bar_index', 0)) if bar is None else bar,
                entry_time=time_ms, entry_price=event.fill_price or 0.0,
                commission=carried + fee * (qty / fill_qty), entry_equity=0.0,
            )
            made.init_size = sign * opened
            if self.bar_remap is not None:
                self.bar_remap.add_timed(made)
            target.trades.append((made, qty / fill_qty, True))
            return made

        if left > dust and not self._restore_claims_open:
            left = self._place_restart_held_entry(event.pine_id, sign, time_ms, left, fill_trade)
        if left > dust:
            self._restored_held.append(fill_trade(left))
        self._note_fee_target(event, target)
        self.open_commission = float(sum(t.commission for t in self.open_trades))

    def _place_restart_held_entry(self, entry_id: str | None, sign: float, time_ms: int,
                                  qty: float, fill_trade: Callable[[float, float], Trade],
                                  ) -> float:
        """Put the trade of a journaled entry fill among the adopted open ones.

        :param entry_id: The fill's entry id.
        :param sign: The fill's side.
        :param time_ms: The fill's time.
        :param qty: The quantity the fill opened.
        :param fill_trade: Makes the fill's trade of a quantity and a commission it
            carries over.
        :return: The quantity the venue holds no more: the rest of the fill.
        """
        dust = 1e-12 * max(1.0, qty)
        # A trade the adoption could not explain has no entry time.
        guessed = [t for t in self.open_trades if t.sign == sign and t.entry_time == 0
                   and id(t) not in self._restored_rank
                   and t.entry_id in (entry_id, ADOPTED_STARTUP_ENTRY_ID)]
        left = qty
        at: int | None = None
        carried = 0.0
        for trade in guessed:
            if left <= dust:
                break
            held = abs(trade.size)
            index = next(i for i, t in enumerate(self.open_trades) if t is trade)
            at = index if at is None else at
            if held <= left + dust:
                del self.open_trades[index]
                carried += trade.commission
                left -= held
                continue
            share = trade.commission * (left / held)
            trade.size -= sign * left
            trade.init_size = trade.size
            trade.commission -= share
            carried += share
            left = 0.0
        if left > dust:
            for trade in [t for t in self.open_trades if t.sign == sign
                          and t.entry_id == entry_id and 0 < t.entry_time <= time_ms]:
                if left <= dust:
                    break
                held = abs(trade.size)
                if held <= left + dust:
                    self.open_trades[:] = [t for t in self.open_trades if t is not trade]
                    closed = trade
                else:
                    closed = self._split_restored(trade, left)
                self._restored_held.append(closed)
                left -= abs(closed.size)
        placed = qty - max(0.0, left)
        if placed > dust:
            if at is None:
                at = sum(1 for t in self.open_trades if t.entry_time <= time_ms)
            self.open_trades.insert(at, fill_trade(placed, carried))
        return max(0.0, left)

    @staticmethod
    def _held_close_event(trade: Trade, price: float, timestamp: float,
                          exit_id: str | None = None) -> OrderEvent:
        """The fee-less closing fill a restored trade is booked closed with.

        :param trade: The restored trade, closed whole.
        :param price: The exit price.
        :param timestamp: The exit time (epoch seconds).
        :param exit_id: The exit's id, when known.
        """
        qty = abs(trade.size)
        order = ExchangeOrder(
            id='', symbol='', side='sell' if trade.sign > 0.0 else 'buy',
            order_type=OrderType.MARKET, qty=qty, filled_qty=qty, remaining_qty=0.0,
            price=None, stop_price=None, average_fill_price=price,
            status=OrderStatus.FILLED, timestamp=timestamp, fee=0.0, fee_currency='',
        )
        return OrderEvent(order=order, event_type='filled', fill_price=price, fill_qty=qty,
                          timestamp=timestamp, pine_id=exit_id, leg_type=LegType.CLOSE,
                          from_entry=trade.entry_id)

    def book_restored_dust(self, below: Decimal) -> list[Trade]:
        """Close what a booked close left of the restored trades the venue no longer holds.

        A spot close is floored to the venue's quantity grid, so a sale made
        while no bot ran leaves a remainder no order can trade and no fill will
        report. It closes with the last close of its trade: at that price, bar
        and time, without a fee, like the remainder of a close this process
        books (:meth:`~BrokerPosition.flatten_nontradable_dust`). The booking is final: nothing
        waits to re-price it. A restored trade without a booked close is left
        alone, however small. Nothing of the position moves.

        :param below: The least quantity the venue can trade.
        :return: The remainders closed.
        """
        closed: list[Trade] = []
        for trade in list(self._restored_held):
            if Decimal(str(abs(trade.size))) >= below:
                continue
            last = next((c for c in reversed(self._kept_closed())
                         if c.entry_id == trade.entry_id and c.entry_time == trade.entry_time
                         and c.entry_price == trade.entry_price and c.sign == trade.sign), None)
            if last is None:
                continue
            self._restored_held.remove(trade)
            event = self._held_close_event(
                trade, last.exit_price, last.exit_time / 1000.0, last.exit_id)
            self._close_trade(trade, last.exit_price, event, fee_share=0.0,
                              exit_bar_index=last.exit_bar_index)
            self._count_close_profit(trade.profit, 1)
            closed.append(trade)
        return closed

    def close_out_restored_held(self, timestamp: float) -> list[Trade]:
        """Close out the restored trades the venue no longer holds that no close consumed.

        The sync engine calls it once the venue has stayed on the book's size
        for the fill-report grace after the restart with no close evidence for
        them (:meth:`OrderSyncEngine._close_out_restored_held`): their close
        happened while no bot ran and no plugin delivered it. Each closes at its
        own entry price with no fee, so its realized profit is its entry
        commission only (approximate), and waits in :attr:`_held_closed_out`
        for the real close fill, which re-prices it to its own price and fee
        (:meth:`book_restart_held_close`). Nothing of the position moves.

        :param timestamp: The close-out's time (epoch seconds), its exit time.
        :return: The trades closed out.
        """
        closed: list[Trade] = []
        for trade in list(self._restored_held):
            self._restored_held.remove(trade)
            count_base = self.closed_trades_count
            entry_commission = trade.commission
            qty = abs(trade.size)
            event = self._held_close_event(trade, float(trade.entry_price), timestamp)
            self._close_trade(trade, float(trade.entry_price), event, fee_share=0.0)
            self._count_close_profit(trade.profit, 1)
            self._held_closed_out.append(ProvisionalClose(
                price=float(trade.entry_price), trades=[trade], unpriced=[qty],
                entry_commissions=[entry_commission], profit=trade.profit,
                count_base=count_base, booked_ms=int(timestamp * 1000.0),
            ))
            closed.append(trade)
        return closed

    @property
    def restored_held(self) -> Sequence[Trade]:
        """The restored trades the venue no longer holds, oldest first; read-only for callers."""
        return self._restored_held

    @property
    def restore_claims_open(self) -> bool:
        """Whether the startup adoption may claim restored trades (:meth:`finish_restore_claims`)."""
        return self._restore_claims_open

    def observe_bar(self, bar_index: int, bar_time: int) -> None:
        """Show a new bar of this process to the closed-trade window and the bar-index remap.

        Called by the runner on every new bar, before the bar's script runs.
        The first bar of a trading day is remembered for the daily loss limit
        (:meth:`_note_trading_day`). The listed closed trades that closed longer
        than :attr:`retention_ms` ago leave :attr:`closed_trades`
        (:meth:`_age_out_closed`), so a run that never stopped lists the same
        trades on every bar as one a restart restored
        (:meth:`restore_strategy_state` applies the same cut).
        While :attr:`bar_remap_pending`, the bar also goes to the restored
        trades' remap (see :class:`BarIndexRemap`): a closed trade whose exit
        index is placed now gets its bar length in the closed-trade
        statistics, and its stored row is written again. Once nothing waits
        the remap ends.

        :param bar_index: The bar's index (``bar_index`` of the script).
        :param bar_time: The bar's open time (epoch ms).
        """
        self._note_trading_day(bar_time)
        if self.retention_ms is not None:
            self._age_out_closed(int(time.time() * 1000) - self.retention_ms)
        remap = self.bar_remap
        if remap is None:
            return
        placed = remap.observe(bar_index, bar_time)
        if placed:
            placed_ids = {id(trade) for trade in placed}
            first_no = self._first_kept_no()
            for i, trade in enumerate(self._kept_closed()):
                if id(trade) in placed_ids:
                    self._closed_trade_stats.add_bar_length(trade)
                    self._mark_closed_dirty(first_no + i)
        if remap.done:
            self.bar_remap = None
            self._fold_evicted()
            _blog_info(
                "restored trades renumbered to this run's bars%s",
                " (some placed by the bar period: their bars predate this run's history "
                "or are missing from it)" if remap.approximate else "",
            )

    # === Internals ===

    def _close_trade(self, trade: Trade, fill_price: float,
                     event: 'OrderEvent', fee_share: float,
                     exit_bar_index: int | None = None) -> None:
        """Move a (possibly split) Trade from open_trades to closed_trades.

        While a restart's bar-index remap waits (:attr:`bar_remap`), no bar of
        this process ran yet: the trade takes the indexes of the bars its entry
        and exit times fall in once the runner shows them, and its bar length
        reaches the closed-trade statistics then (:meth:`observe_bar`).

        :param exit_bar_index: The exit's bar, when it is not the current one.
        """
        trade.exit_id = event.pine_id or ""
        if self.bar_remap is not None:
            trade.exit_bar_index = -1
        elif exit_bar_index is not None:
            trade.exit_bar_index = exit_bar_index
        else:
            trade.exit_bar_index = int(getattr(lib, 'bar_index', 0))
        trade.exit_time = int(event.timestamp * 1000.0)
        trade.exit_price = fill_price
        trade.exit_comment = ''
        entry_commission = trade.commission
        trade.commission += fee_share
        trade.profit = (fill_price - trade.entry_price) * trade.size - trade.commission
        trade.exit_equity = self.equity + trade.profit
        # Total entry cost, position value plus the fee paid to open — the
        # denominator TradingView divides by (see SimPosition's fill loop).
        entry_cost = abs(trade.size) * trade.entry_price + entry_commission
        profit_ratio = (trade.profit / entry_cost) if entry_cost else 0.0
        trade.profit_percent = profit_ratio * 100.0
        # The win/loss counters are booked by the three callers, but the percent
        # sums behind ``strategy.avg_*_trade_percent`` are booked here: this is
        # the single funnel every closing path goes through, so no caller can
        # forget one. The predicate is the callers' own — classify on the
        # after-fee profit.
        self.sum_profit_ratio += profit_ratio
        if trade.profit > 0.0:
            self.sum_win_profit_ratio += profit_ratio
        elif trade.profit < 0.0:
            self.sum_loss_profit_ratio += profit_ratio
        if trade in self.open_trades:
            self.open_trades.remove(trade)
        if self.bar_remap is not None:
            self.bar_remap.add_timed(trade)
        if len(self.closed_trades) == self.closed_trades.maxlen:
            self._evicted.append(self.closed_trades[0])
        self.closed_trades.append(trade)
        self.new_closed_trades.append(trade)
        self.closed_trades_count += 1
        self._closed_trade_stats.add(trade)
        self._mark_closed_dirty(self.closed_trades_count)
        self._fold_evicted()
