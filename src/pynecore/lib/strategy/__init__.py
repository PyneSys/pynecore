from typing import TYPE_CHECKING, Literal, TypeAlias
from typing import TypeAlias as _TypeAlias  # underscore-aliased: kept out of the module-property registry
from collections.abc import (  # underscore-aliased, as above
    Callable as _Callable, Iterable as _Iterable, Iterator as _Iterator)

import logging as _logging  # underscore-aliased: kept out of the module-property registry
import sys as _sys  # underscore-aliased: kept out of the module-property registry
import math
from abc import ABC, abstractmethod
from datetime import datetime, UTC
from decimal import Decimal, Context, ROUND_FLOOR, ROUND_HALF_UP
from decimal import (DivisionByZero as _DivisionByZero,  # underscore-aliased, as above
                     InvalidOperation as _InvalidOperation)
from collections import deque, defaultdict
from copy import copy
from bisect import insort, bisect_left

from ...core import closed_trade_stats as _trade_stats  # underscore-aliased, as above
from ...core.closed_trade_stats import ClosedTradeStats as _ClosedTradeStats
from ...core.module_property import module_property
from ... import lib
from .. import request, syminfo

from ...types.strategy import QtyType, ADOPTED_STARTUP_ENTRY_ID
from ...types.base import IntEnum
from ...types.na import na_float, na_str
from ...types import PyneFloat, PyneInt, PyneStr
from ...types.pine_types import pine_int

from . import direction as direction
from . import commission as _commission
from . import oca as _oca
from . import spread as _spread

from . import closedtrades, opentrades

# Deliberately not the Pine ``log.*`` stream (``pyne_core_logger``): that one carries
# script output and is compared against TradingView logs.
_logger = _logging.getLogger(__name__)

__all__ = [
    "fixed", "cash", "percent_of_equity",
    "long", "short", 'direction',

    'Trade', 'Order', 'PositionBase', 'SimPosition',
    "cancel", "cancel_all", "close", "close_all", "convert_to_account", "convert_to_symbol",
    "default_entry_qty", "entry", "exit", "order",

    "closedtrades", "opentrades",
]

#
# Function-and-namespace modules — the IDE-facing rebinding; at runtime the AST
# transformer routes bare reads and calls to the module's self-named function
#

from ...types.ohlcv import OHLCV, AskOHLC as _AskOHLC  # underscore-aliased: kept out of the module-property registry
from ...errorcodes import (DecimalInvalidError as _DecimalInvalidError,  # underscore-aliased, as above
                           InvalidOptionError as _InvalidOptionError)

if TYPE_CHECKING:
    from ...core import script as _core_script
    from .closedtrades import closedtrades
    from .opentrades import opentrades
    # Static-only public aliases: at runtime the submodule import above already
    # sets these attributes on the package; the underscore aliases keep them out
    # of the module-property registry.
    from . import commission as commission, oca as oca, spread as spread


#
# Types
#

class _OrderType(IntEnum):
    """ Order type """


#
# Constants
#

fixed = QtyType("fixed")
cash = QtyType("cash")
percent_of_equity = QtyType("percent_of_equity")

long = direction.long
short = direction.short


class _EntryFlip:
    """
    Turns entries of a backtest into the opposite direction, for a robustness test.

    While :data:`_entry_flip` holds one, ``strategy.entry`` asks it which entries
    to flip. A flipped entry keeps its moment and price: a stop entry becomes a
    limit entry at the same level and the other way round. The exits bound to it
    are mirrored around its fill price (see :func:`_exit_leg`).

    The decision is kept for the latest entry order of every id and, from its
    fill on, for the filled entry itself, so the exits of an open trade and of a
    pending order under the same id each mirror with their own entry.

    The script keeps seeing the side it asked for: ``strategy.position_size``,
    ``strategy.opentrades.size()`` and ``strategy.closedtrades.size()`` carry the
    sign of the entry the script placed, so a bracket it derives from that sign
    (``position_size > 0`` means long) is the one it would place unflipped, and the
    mirroring applies to it. Money (profit, equity) and prices stay the real ones.
    """

    __slots__ = ('_decide', '_flipped', '_filled', '_flipped_fills', 'stop_limit_entries',
                 'order_calls')

    def __init__(self, decide: _Callable[[str, int], bool]):
        """
        :param decide: Called with the entry id and the bar index for every new
            entry order; True flips it
        """
        self._decide = decide
        self._flipped: dict[str, bool] = {}
        self._filled: dict[int, bool] = {}
        self._flipped_fills: set[int] = set()
        self.stop_limit_entries = 0
        """Stop-limit entries met: they have no mirror image and stay unflipped."""
        self.order_calls = 0
        """``strategy.order`` calls met: they are not flipped."""

    def flip(self, entry_id: str, pending: bool, open_seq: int | None, stop_limit: bool) -> bool:
        """
        Whether an entry call goes in the opposite direction.

        A call made while the id still has a pending entry order keeps the decision
        of that order, as a resting order does not change side. A call made while
        a trade of the id is open, with no order pending, stays in the direction of
        the latest open trade it repeats.

        A stop-limit entry has no mirror image and is never flipped, so its order
        and the fill it makes stay unflipped, also when it replaces a pending
        flipped order or reverses an open flipped trade of the same id.

        :param entry_id: The entry id
        :param pending: True when an entry order with this id is still pending
        :param open_seq: The entry sequence of the latest open entry under this
            id, or None when the id has none
        :param stop_limit: True for an entry with both a limit and a stop price
        :return: True to flip the entry
        """
        if stop_limit:
            self.stop_limit_entries += 1
            self._flipped[entry_id] = False
            return False
        if pending and entry_id in self._flipped:
            return self._flipped[entry_id]
        if open_seq is not None and open_seq in self._filled:
            decision = self._filled[open_seq]
        else:
            decision = self._decide(entry_id, int(lib.bar_index))
        self._flipped[entry_id] = decision
        return decision

    def filled(self, entry_id: str | None, entry_seq: int, fill_seq: int) -> None:
        """
        Bind the decision of the entry order of an id to the entry it just filled.

        :param entry_id: The id of the filled entry order
        :param entry_seq: The entry sequence of the fill
        :param fill_seq: The fill the entry's trade opened at (``Trade.entry_fill_seq``)
        """
        decision = entry_id is not None and self._flipped.get(entry_id, False)
        if entry_id is not None and entry_id in self._flipped:
            self._filled[entry_seq] = decision
        if decision:
            self._flipped_fills.add(fill_seq)
        else:
            self._flipped_fills.discard(fill_seq)

    def script_size(self, trade: 'Trade') -> float:
        """
        :param trade: An open or closed trade
        :return: Its signed size as the script placed it: negated for a flipped entry
        """
        return -trade.size if trade.entry_fill_seq in self._flipped_fills else trade.size

    def script_position_size(self, position: 'PositionBase') -> float:
        """
        :param position: The position of the run
        :return: Its signed size as the script placed its entries
        """
        size = position.size
        if size == 0.0:
            return size
        trades = position.open_trades
        flipped = sum(1 for t in trades if t.entry_fill_seq in self._flipped_fills)
        if flipped == 0:
            return size
        if flipped == len(trades):
            return -size
        total = 0.0
        for trade in trades:
            total = _size_add(total, self.script_size(trade))
        return total

    def is_flipped(self, entry_id: str | None, entry_seq: int | None) -> bool:
        """
        :param entry_id: An entry id
        :param entry_seq: The filled entry an exit is bound to, or None for the
            pending entry order of the id
        :return: True when that entry was flipped
        """
        if entry_seq is not None:
            return self._filled.get(entry_seq, False)
        return self._flipped.get(entry_id or '', False)


_entry_flip: _EntryFlip | None = None
"""The entry flipper of a direction robustness test; None in every other run."""

_orders_blocked: bool = False
"""True while a timing robustness test drives the position instead of the script."""

# Possible order types
_order_type_normal = _OrderType()
_order_type_entry = _OrderType()
_order_type_close = _OrderType()

# The level of an order the price has reached
_Trigger: TypeAlias = Literal['stop', 'limit', 'trailing']
# What ``Order.filled_by_type`` records for each of them
_fill_kinds: dict[_Trigger, Literal['profit', 'loss', 'trailing']] = {
    'stop': 'loss', 'limit': 'profit', 'trailing': 'trailing'}

# Trailing-stop walk results (see ``SimPosition._process_trailing_stop``)
_trail_filled = 0
_trail_deferred = 1
_trail_pending = 2

# Per-node spread of a bar walked without one (see ``SimPosition._set_bar_spread``)
_NO_SPREAD = (0.0, 0.0, 0.0, 0.0)

# Order-book dict key shapes. A sticky ``strategy.exit`` leg carries the
# ``entry_seq`` of the single filled entry it is bound to, so two pyramid adds
# sharing a ``from_entry`` id get one leg each. A close placed by
# ``strategy.close()`` / ``strategy.close_all()`` in BACKTEST carries a unique
# call-site stamp in ``book_seq`` so that same-bar partial closes on one entry
# STACK per statement instead of colliding on a shared key. Both elements are None
# for the orders that use neither, which keeps their dedup-by-id semantics intact.
_ExitOrderKey: _TypeAlias = (tuple[str | None, str | None]
                             | tuple[str | None, str | None, int]
                             | tuple[str | None, str | None, int | None, int | str])
_MarketOrderKey: _TypeAlias = tuple[_OrderType, str | None, str | None, int | None, int | str | None]

#
# Imports after constants
#

if True:
    # We need to import this here to avoid circular imports
    from . import risk


#
# Helpers
#

# Compatibility call sites for untransformed Python and dynamic callable values.
# Transformed direct calls pass a source stamp and never consult this registry.
# Keeping the code object alive prevents its identity from being recycled.
_close_call_sites: dict[tuple[object, int], int] = {}

# The one ``book_seq`` every ``strategy.close()`` of a ``close_by_id`` script shares.
# Call-site numbers start at 1, so it never meets a real statement's stamp.
_CLOSE_BY_ID_SLOT = 0


def _close_call_site(frame) -> int:
    """Identify the ``strategy.close()``/``close_all()`` STATEMENT that is running.

    MEASURED — TradingView gives every close statement its own order-book slot:
    two statements placed on one bar both fill, whether they sit side by side,
    live in one function body, or in two different functions. But ONE statement
    executed twice on a bar (the same helper called from two sites, or a loop)
    only MODIFIES its pending order — the last call wins, exactly like a repeated
    ``strategy.entry`` under one id. The statement is the call instruction inside
    the frame that reached us, so the code object plus its offset is the identity;
    the caller's own call site is deliberately NOT part of it.

    Direct transformed calls use a baked source stamp instead of this fallback.

    :param frame: The calling frame, i.e. ``sys._getframe(1)`` at the call site.
    :return: A small stable integer for this statement, for ``Order.book_seq``.
    """
    key = (frame.f_code, frame.f_lasti)
    seq = _close_call_sites.get(key)
    if seq is None:
        seq = len(_close_call_sites) + 1
        _close_call_sites[key] = seq
    return seq


def _exit_key(exit_id: str | None, order_id: str | None,
              entry_seq: int | None = None, book_seq: int | str | None = None) -> '_ExitOrderKey':
    """Build an exit/close order-book key. THE single construction rule.

    Trailing Nones are dropped, so an order that uses neither discriminator keeps
    the bare ``(exit_id, order_id)`` key and its dedup-by-id semantics.

    ``entry_seq`` is the individual filled entry a sticky ``strategy.exit`` leg is
    bound to: TradingView issues ONE leg per entry, not per ``from_entry`` id, so
    two pyramid adds sharing an id each get their own leg and each is consumed on
    its own. It stays None for a leg still waiting on a pending entry order, for
    every id-bound close, and on the live broker path, which has no binding book.

    ``book_seq`` is the baked source stamp of a transformed close, or the integer
    from :func:`_close_call_site` for a raw call. Same-bar closes from different
    statements get distinct keys and STACK, while a repeated statement evicts
    its own earlier order.
    """
    if book_seq is not None:
        return exit_id, order_id, entry_seq, book_seq
    if entry_seq is not None:
        return exit_id, order_id, entry_seq
    return exit_id, order_id


def _exit_order_key(order_: 'Order') -> '_ExitOrderKey':
    """Order-book key of an exit/close order (see :func:`_exit_key`).

    Insert and pop sites MUST both route through this helper so they never drift.
    """
    return _exit_key(order_.exit_id, order_.order_id, order_.entry_seq, order_.book_seq)


def _market_order_key(order_: 'Order') -> '_MarketOrderKey':
    """Market-orders key, carrying the same discriminators as :func:`_exit_order_key`.

    Two sticky legs of one ``strategy.exit`` bound to different pyramid adds gap
    through the bar open together; without their ``entry_seq`` the second would
    evict the first from the market book and only one trade would close.
    MEASURED on TradingView (CAPITALCOM:BTCUSD 30m, probe "COOF stepwise"): both
    legs fill at the open.
    """
    return order_.order_type, order_.order_id, order_.exit_id, order_.entry_seq, order_.book_seq


def _trail_walk_order(orders: list['Order'], *, rising: bool) -> list['Order']:
    """Trailing legs in the order one path segment reaches their trigger levels.

    Their fills are booked in the order they are walked, and TradingView books
    them in path time: a descending segment reaches the highest stop first, an
    ascending one the lowest. The level is the leg's armed stop where it has
    one and its activation otherwise. Legs sharing a level keep their activation
    slot order.
    """
    def _key(order_: 'Order') -> tuple[float, int]:
        level = order_.trail_stop
        if not order_.trail_triggered or level is None:
            level = order_.trail_price or 0.0
        return (level if rising else -level), order_.trail_seq

    return sorted(orders, key=_key)


#
# Classes
#

class Order:
    """
    Represents an order
    """

    __slots__ = (
        "order_id", "size", "sign", "order_type", "limit", "stop", "exit_id", "oca_name", "oca_type",
        "stop_limit",  # Limit price of a stop-limit order whose stop has not triggered yet
        "triggered_stop",  # Stop price a stop-limit order already triggered at (it now rests as a limit)
        "comment", "alert_message",
        "comment_profit", "comment_loss", "comment_trailing",
        "alert_profit", "alert_loss", "alert_trailing",
        "trail_price", "trail_offset",
        "trail_price_issued",  # ``trail_price`` exactly as the script passed it, before tick rounding
        "trail_triggered", "trail_stop",
        "trail_hit",  # Level the running leg of the bar fills the trail at (see _reach_trail)
        "trail_moved",  # (bar, node) of the bar walk whose path last moved ``trail_stop``
        "profit_ticks", "loss_ticks", "trail_points_ticks",  # Store tick values for later calculation
        "ticks_resolved",  # Tick offsets already turned into levels off the entry fill price
        "issued_levels",  # (limit, stop, trail_price) as issued, once tick offsets resolved over them
        "is_market_order",  # Flag to check if this is a market order
        "cancelled",  # Flag to mark order as cancelled by OCA
        "gap_committed",  # Exit leg locked into the current bar-open gap batch
        "detached",  # Exit leg withdrawn by a rejected reversal until the position next changes
        "deferred_qty",  # Default-sized entry: quantity re-resolves at the actual fill price
        "budget_money",  # Money budget of a default-sized entry frozen at (last) placement
        "budget_pv",  # Account point value (quote->account rate) frozen with it
        "budget_price",  # Would-execute price at that placement: the level, or the close past it
        "oca_reduced",  # Quantity oca.reduce fills took off a default-sized entry before it resolved
        "filled_qty",  # Live: quantity of this entry order already reflected in open_trades
        #               (its full size once the venue completed it, net of a base-coin fee)
        "flip_extra",  # Reversal flip magnitude frozen at creation (added back on deferred re-size)
        "skip_flip",  # Market entry re-placed on the same bar: it keeps its raw qty, no flip augmentation
        "bar_index",  # Bar index when the order was placed
        "filled_by_type",  # Type of execution: 'profit', 'loss', 'trailing', or None
        "from_entry_na",  # True if exit was created without explicit from_entry (applies to any position)
        "named_entry",  # True if the strategy.exit call named its entry (explicit from_entry)
        "reserved_size",  # Exit-leg slice of the entry this leg's call holds
        "bound_size",  # Live: size of everything bound to the entry when this leg reserved its slice
        "rest_leg",  # Exit leg with no explicit qty/qty_percent: closes the WHOLE bound entry
        "consumed",  # True once an exit leg fired its slice while its entry is still open
        "entry_seq",  # The single filled entry this sticky exit leg is bound to (_EntryBinding)
        "book_seq",  # Call site of the strategy.close()/close_all() statement that placed this
                     # (backtest only); None for non-stacking sticky-exit / risk / live orders
        "comm_booking",  # Commission pool shared by the two legs of a reversal (see _fill_order)
        "placed_fill_seq",  # Fills processed before this order was booked
        "placed_rank",  # Place of the order among everything the script stated (see _place_no)
        "act_seq",  # Activation slot: the order's place in a simultaneous-trigger batch
        "stop_seq",  # The same for its stop side, kept apart: each side holds its own place
        "trail_seq",  # The same for its trailing side
        "call_no",  # Place of this leg's strategy.exit call among the calls for LATER entries
        "issue_seq",  # When the script last stated the order, on the scale of ``act_seq``
        "base_seq",  # Slot the order got when it was placed, whatever cut or moved it since
        "issue_args",  # strategy.exit arguments as stated, for the legs later adds inherit
        "call_rank",  # Place of this leg's strategy.exit call among the calls on its entry
        "mirror_levels",  # Exit levels to mirror around the entry fill, once it fills (_EntryFlip)
        "spawn_spent",  # An entry of this strategy.exit call is closed: later adds inherit nothing
        "placed_funds",  # Pyramid add: (equity, held margin, held size) at placement, for the fill check
        "target_trade",  # The one open trade this close fills against (margin call under ANY)
        "close_group",  # Bindings a strategy.close() of 2+ live entries was sized from (seqs)
        "outlived_position",  # Market close whose position a same-batch fill already closed
        "settled",  # Market order whose quantity its batch has settled (see _settle_market_orders)
    )

    def __init__(
            self,
            order_id: str | None,
            size: PyneFloat,
            *,
            order_type: _OrderType = _order_type_normal,
            exit_id: str | None = None,
            limit: float | None = None,
            stop: float | None = None,
            oca_name: str | None = None,
            oca_type: _oca.Oca | None = _oca.none,
            comment: PyneStr | None = None,
            alert_message: PyneStr | None = None,
            comment_profit: str | None = None,
            comment_loss: str | None = None,
            comment_trailing: str | None = None,
            alert_profit: str | None = None,
            alert_loss: str | None = None,
            alert_trailing: str | None = None,
            trail_price: float | None = None,
            trail_offset: float | None = None,
            profit_ticks: float | None = None,
            loss_ticks: float | None = None,
            trail_points_ticks: float | None = None
    ):
        self.order_id = order_id
        self.size = size
        self.sign = 0.0 if size == 0.0 else 1.0 if size > 0.0 else -1.0
        self.limit = limit
        self.stop = stop
        # A backtest stop-limit order rests as a plain stop order with its limit
        # held here; the stop's trigger turns it into a plain limit order (see
        # SimPosition._trigger_stop_limit).
        self.stop_limit: float | None = None
        self.triggered_stop: float | None = None
        self.order_type = order_type

        self.exit_id = exit_id

        self.target_trade: Trade | None = None
        self.close_group: tuple[int, ...] | None = None
        self.outlived_position = False
        self.settled = False
        # Where this order stands among the orders triggering at one instant. A
        # fresh order takes the next slot when it reaches the book; a re-issue
        # that leaves the resting order's levels and quantity alone keeps that
        # order's slot, one that changes them takes a new one; a sticky exit
        # leg issued against a still-pending entry takes its slot only when that
        # entry fills, because it did not exist as an order before (see
        # ``SimPosition._add_order`` / ``_bind_entry``).
        self.act_seq = 0
        self.trail_seq = 0
        self.call_no = 0
        self.stop_seq = 0
        self.placed_rank = 0
        self.issue_seq = 0
        self.base_seq = 0

        # A na string is the empty string, and a typeless na is falsy too: either
        # one leaves the name or text unset -- an empty oca name groups nothing
        self.oca_name = oca_name or None
        self.oca_type = oca_type if oca_type is not None else _oca.none

        self.comment = comment or None
        self.alert_message = alert_message or None
        self.comment_profit = comment_profit or None
        self.comment_loss = comment_loss or None
        self.comment_trailing = comment_trailing or None
        self.alert_profit = alert_profit or None
        self.alert_loss = alert_loss or None
        self.alert_trailing = alert_trailing or None

        self.trail_price = trail_price
        self.trail_offset = trail_offset or 0  # in ticks
        # The unrounded activation level of the call: a re-issue keeps the armed
        # trail only while THIS value repeats (see ``_exit_leg``)
        self.trail_price_issued: float | None = None
        self.trail_triggered = False
        self.trail_stop: float | None = None  # active trailing-stop level once triggered
        self.trail_hit: float | None = None
        self.trail_moved: tuple[int, int] | None = None

        self.profit_ticks = profit_ticks
        self.loss_ticks = loss_ticks
        self.trail_points_ticks = trail_points_ticks
        self.ticks_resolved = False
        self.issued_levels: tuple[float | None, float | None, float | None] | None = None

        # Check if this is a market order (no limit, stop, trail, or tick-based prices)
        self.is_market_order = (self.limit is None and self.stop is None
                                and self.trail_price is None
                                and self.profit_ticks is None
                                and self.loss_ticks is None
                                and self.trail_points_ticks is None)

        self.cancelled = False
        # True while this exit leg sits in a simultaneous-trigger batch: the
        # bar-open gap batch, or one price level of the intrabar walk (see
        # SimPosition._walk_leg). MEASURED on TradingView (BINANCE:BTCUSDT 30m,
        # 6/6 events): when a stop entry that reverses the position and a
        # strategy.exit stop BOTH gap through the same open, both fill there --
        # the exit is not cancelled by the reversal that filled a moment earlier.
        # It sells its own quantity a second time and opens a fresh position
        # under its own exit id. Only a batch behaves this way: an exit level
        # first reached inside the bar after a reversal at ANOTHER level (18/18
        # events) and one outlived by a MARKET reversal (6/6) are cancelled unfilled.
        self.gap_committed = False
        self.detached = False
        self.deferred_qty = False
        self.budget_money: float | None = None
        self.budget_pv: float | None = None
        self.budget_price: float | None = None
        self.oca_reduced = 0.0
        # Live-only fill accounting: how much of this retained entry order has
        # already been recorded as an open trade. The simulator removes a
        # market entry order on fill, so it stays 0.0 there; the live broker
        # keeps the entry Order in ``entry_orders`` for intent stability, so the
        # bound-size reservation must not double-count the filled slice.
        self.filled_qty: float = 0.0
        self.flip_extra = 0.0
        self.skip_flip = False
        self.bar_index = -1  # Will be set when order is added to position
        self.filled_by_type: Literal['profit', 'loss', 'trailing'] | None = None  # Will be set when order fills
        self.from_entry_na = False
        self.named_entry = False
        self.reserved_size = abs(size)
        self.bound_size = 0.0
        self.rest_leg = False
        self.consumed = False
        # The single filled entry a sticky strategy.exit leg is bound to (see
        # _EntryBinding); None while the leg still waits on a pending entry order
        # and for every id-bound close.
        self.entry_seq: int | None = None
        # Stamped only by strategy.close()/close_all() in backtest (see _close_call_site);
        # left None everywhere else so the order-book key keeps its bare shape.
        self.book_seq: int | str | None = None
        # ``[Decimal qty_total, booked, leg_qtys, order_qty]`` commission pool, set only
        # where one TradingView order is executed as two PyneCore fills (the
        # reversal split in _process_order).
        self.placed_fill_seq = -1
        self.comm_booking: list | None = None
        # ``(limit, stop, trail_price, qty, qty_percent, oca_name)`` exactly as
        # ``strategy.exit`` issued them, before the tick offsets resolved into
        # levels. A pyramid add that fills while the call is still live inherits
        # a leg built from this (see ``SimPosition._cover_entry``); it
        # stays empty on every other order, which is what keeps a broker-restored
        # or non-exit order from spawning anything.
        self.issue_args: tuple = ()
        # The calls on one entry are served in this order (see ``SimPosition._deal_exit_legs``)
        self.call_rank = 0
        # ``(limit, stop, trail_price)`` of an exit bound to a flipped entry that
        # had not filled yet: the levels the entry's fill price mirrors (see
        # ``SimPosition._resolve_tick_exit``). None on every other order.
        self.mirror_levels: tuple[float | None, float | None, float | None] | None = None
        # Set on every leg of a ``strategy.exit`` call once ONE of them fires: the
        # call stops covering pyramid adds until the script issues it again.
        self.spawn_spent = False
        self.placed_funds: tuple[float, float, float] | None = None

    def __repr__(self):
        return f"Order(order_id={self.order_id}; exit_id={self.exit_id}; size={self.size}; type: {self.order_type}; " \
               f"limit={self.limit}; stop={self.stop}; " \
               f"trail_price={self.trail_price}; trail_offset={self.trail_offset}; " \
               f"oca_name={self.oca_name}; comment={self.comment}; book_seq={self.book_seq}; " \
               f"bar_index={self.bar_index})"


class Trade:
    """
    Represents a trade
    """

    __slots__ = (
        "size", "init_size", "sign", "entry_id", "entry_bar_index", "entry_time", "entry_price", "entry_comment",
        "entry_equity", "entry_fill_node", "entry_fill_seq",
        "exit_id", "exit_bar_index", "exit_time", "exit_price", "exit_comment", "exit_equity",
        "commission", "max_drawdown", "max_drawdown_percent", "max_runup", "max_runup_percent",
        "profit", "profit_percent", "cum_profit", "cum_profit_percent",
        "cum_max_drawdown", "cum_max_runup"
    )

    # noinspection PyShadowingNames
    def __init__(self, *, size: PyneFloat, entry_id: str | None, entry_bar_index: int, entry_time: int,
                 entry_price: PyneFloat,
                 commission: PyneFloat, entry_comment: PyneStr | None = None,
                 entry_equity: PyneFloat = 0.0, entry_fill_node: int = -1,
                 entry_fill_seq: int = -1):
        self.size: PyneFloat = size
        # Original entry quantity, frozen — partial exits shrink ``size`` but
        # qty_percent / no-qty "rest" exit legs reserve off this value.
        self.init_size: PyneFloat = size
        self.sign = 0.0 if size == 0.0 else 1.0 if size > 0.0 else -1.0

        self.entry_id: str | None = entry_id
        self.entry_bar_index: int = entry_bar_index
        self.entry_time: int = entry_time
        self.entry_price: PyneFloat = entry_price
        self.entry_equity: PyneFloat = entry_equity
        self.entry_comment: PyneStr | None = entry_comment
        # Which point of the intrabar walk this trade's entry filled at, and how many
        # fills the run had processed before it.
        self.entry_fill_node: int = entry_fill_node
        self.entry_fill_seq: int = entry_fill_seq

        self.exit_id: str | None = ""
        self.exit_bar_index: int = -1
        self.exit_time: int = -1
        self.exit_price: PyneFloat = 0.0
        self.exit_comment: PyneStr = ''
        self.exit_equity: PyneFloat = na_float

        self.commission: PyneFloat = commission

        self.max_drawdown: PyneFloat = 0.0
        self.max_drawdown_percent: PyneFloat = 0.0
        self.max_runup: PyneFloat = 0.0
        self.max_runup_percent: PyneFloat = 0.0
        self.profit: PyneFloat = 0.0
        self.profit_percent: PyneFloat = 0.0

        self.cum_profit: PyneFloat = 0.0
        self.cum_profit_percent: PyneFloat = 0.0
        self.cum_max_drawdown: PyneFloat = 0.0
        self.cum_max_runup: PyneFloat = 0.0

    def __repr__(self):
        return f"Trade(entry_id={self.entry_id}; size={self.size}; entry_bar_index: {self.entry_bar_index}; " \
               f"entry_price={self.entry_price}; exit_price={self.exit_price}; commission={self.commission}; " \
               f"entry_equity={self.entry_equity}; exit_equity={self.exit_equity}"

    #
    # Support csv.DictWriter
    #

    def keys(self):
        return self.__dict__.keys()

    def get(self, key: str, default=None):
        v = getattr(self, key, default)
        if key in ('entry_time', 'exit_time') and isinstance(v, (int, float)):
            v = datetime.fromtimestamp(v / 1000.0, tz=UTC)
        elif isinstance(v, float):
            v = round(v, 10)
        return v


class _EntryBinding:
    """One filled entry, in the book the pyramiding limit counts.

    TradingView keeps TWO views of an open position and they drift apart. The
    trade rows -- and with them ``strategy.opentrades``, ``opentrades.size()``
    and ``position_avg_price`` -- settle FIFO across the whole position, oldest
    entry first, no matter which entry the filling order belonged to. Every
    exit/close order, meanwhile, settles against the entry it was BOUND to, and
    an entry keeps its pyramiding slot until its OWN bound quantity is spent --
    even after the FIFO view already consumed its rows under another entry's
    fill.

    Measured on BINANCE:BTCUSDT 30m (359 cycles per variant): with A(1u, id 'A')
    and B(3u, id 'B') open under ``pyramiding=2``, shedding exactly 1 unit lands
    the reported book on ``opentrades=1`` / ``position_size=3`` whichever way it
    is shed -- yet a third entry is REJECTED when the unit went through an order
    bound to B (``strategy.exit('X','B',qty=1)`` or ``strategy.close('B',qty=1)``,
    which FIFO-consume A's row) and ACCEPTED when it went through an order bound
    to A, or through an unbound reduction (``strategy.order``) that settles both
    books FIFO.

    ``init_size`` is frozen at the fill: a qty_percent exit leg reserves off the
    entry's ORIGINAL quantity, not off what is left of it.
    """

    __slots__ = ('seq', 'entry_id', 'init_size', 'bound', 'sign', 'entry_price', 'fill_seq', 'stated')

    def __init__(self, seq: int, entry_id: str | None, size: PyneFloat, entry_price: PyneFloat,
                 fill_seq: int = -1):
        self.seq: int = seq
        self.entry_id: str | None = entry_id
        self.init_size: float = abs(size)
        self.bound: float = abs(size)
        self.sign: float = 0.0 if size == 0.0 else 1.0 if size > 0.0 else -1.0
        self.entry_price: PyneFloat = entry_price
        # The fill that opened it, the same as its trade's ``Trade.entry_fill_seq``.
        self.fill_seq: int = fill_seq
        self.stated = 0

    @property
    def size(self) -> float:
        """Signed open bound quantity: positive long, negative short."""
        return self.sign * self.bound

    def __repr__(self):
        return (f"_EntryBinding(seq={self.seq}; entry_id={self.entry_id}; "
                f"init_size={self.init_size}; bound={self.bound})")


class _IdleExit:
    """A live ``strategy.exit`` call that has no order on an entry it covers.

    The calls before it hold the whole entry, an OCA fill took its order away, or a partial
    close of another entry of the id withdrew it. The call keeps its place and its slice,
    and gets an order as soon as its slice changes or the entry is dealt again (see
    :meth:`~SimPosition._deal_exit_legs`). A withdrawn trailing leg is kept whole, so it
    comes back with the trail it has followed since (see
    :meth:`~SimPosition._return_moved_trails`).
    """

    __slots__ = ('exit_id', 'order_id', 'entry_seq', 'named_entry', 'call_rank', 'reserved_size',
                 'issue_args', 'spawn_spent', 'withdrawn', 'trail', 'call_no')

    def __init__(self, exit_id: str | None, order_id: str | None, entry_seq: int | None,
                 named_entry: bool, call_rank: int, reserved_size: float, issue_args: tuple,
                 spawn_spent: bool = False, withdrawn: bool = False, call_no: int = 0):
        self.exit_id = exit_id
        self.order_id = order_id
        self.entry_seq = entry_seq
        self.named_entry = named_entry
        self.call_rank = call_rank
        # The slice of the entry the call holds without an order: 0.0 when none was left
        self.reserved_size = reserved_size
        self.issue_args = issue_args
        self.spawn_spent = spawn_spent
        # A partial close of another entry took the order away: the next deal brings it back
        self.withdrawn = withdrawn
        # Place of the call among the calls for LATER entries (see ``Order.call_no``)
        self.call_no = call_no
        # The trailing leg itself, kept while its order is withdrawn
        self.trail: Order | None = None


# noinspection PyProtectedMember,PyShadowingNames
class _StatedPosition:
    """The position the market orders of one instant leave, taken in the order they were stated.

    Quantities and refusals are decided on it, whatever order the fills then come in (see
    :meth:`~SimPosition._fill_instant`).
    """

    __slots__ = ('size', 'equity', 'entries', 'start_size', 'start_equity', 'closed', 'entry_sign',
                 '_gone', '_was_flat', '_marked')

    def __init__(self, position: 'SimPosition'):
        self.size: float = position.size
        self.equity: float = float(position.equity)
        # Sequence number, id and quantity of every open entry, oldest first
        self.entries: list[tuple[int | None, str | None, float]] = [
            (binding.seq, binding.entry_id, binding.bound) for binding in position._entry_book]
        self.start_size: float = self.size
        self.start_equity: float = self.equity
        # A close has filled at this instant
        self.closed: bool = False
        # Side a market entry of this instant put the position on, 0.0 without one
        self.entry_sign: float = 0.0
        # Ids that had an entry before and have none left
        self._gone: set[str | None] = set()
        self._was_flat: bool = self.size == 0.0
        self._marked: bool = False

    def follow(self, position: 'SimPosition') -> None:
        """Take over what the fills have left so far."""
        self.size = position.size
        self.equity = float(position.equity)
        self.entries = [(binding.seq, binding.entry_id, binding.bound)
                        for binding in position._entry_book]

    def _take(self, qty: float, reached: _Callable[[int | None, str | None], bool]) -> None:
        """Take a quantity off the entries a closing order reaches, oldest first."""
        entries = []
        for seq, entry_id, bound in self.entries:
            if qty > 0.0 and reached(seq, entry_id):
                taken = min(bound, qty)
                qty -= taken
                bound -= taken
            if _size_round(bound) > 0.0:
                entries.append((seq, entry_id, bound))
            else:
                self._gone.add(entry_id)
        self.entries = entries
        self._gone.difference_update(entry_id for _seq, entry_id, _bound in entries)

    def meet(self, order: Order) -> bool:
        """Settle a market close against the position it meets.

        A close whose own entries an order stated before it closed lives on: it closes
        whatever it meets, of any id, oldest first, and at most that. It dies against a flat
        position or one on its own side. MEASURED on CAPITALCOM:EURUSD 60 (v5 and v6 alike,
        short 3 open, one bar of market orders): long 1 + short 5 + close -> short 2; the
        same with the re-entry under another id, with ``close(qty=2)`` (short 3 left), with
        ``close_all()``, and against a ``strategy.order`` short 2 (flat); a re-entry of 1
        against the close of 3 ends flat, not long 2; the close placed before the re-entry,
        or with no re-entry, dies (long 1 left). The mirror (long 3, short 1 + long 5 under
        another id + close) leaves long 2. The wild `PPO Bull/Bear Divergence to High/Low
        Strategy` reference (BINANCE:BTCUSDT 30m, 2026-09-17 15:00) hits it.

        A close sized from two or more entries, all of them gone, lives on only against at
        least as many entries as it was sized from. MEASURED on CAPITALCOM:BTCUSD 30m
        (pyramiding=5, 1000 cycles per probe): with the id's entries closed by a reversal or
        by a ``strategy.order`` and the id re-entered ahead of the close in the same body,
        the close sheds the new entry when it was sized from ONE entry (one qty=2 entry
        included), and leaves it open when it was sized from TWO (a binding whose trade row
        an earlier FIFO close consumed counts as one); with only one of two spent, it sheds
        its full quantity, the new entry included. On CAPITALCOM:EURUSD 60 (2026-12-16)
        ``slowS`` entered 2, 3 or 4 times, then one body of long ``fastL`` 1 (the reversal
        spends them all), 0-3 short entries under other ids and short ``slowS`` 30, then
        ``close("slowS")``: sized from 2 it closes against 2 and against 3 open entries,
        sized from 3 against 3, from 4 against 4, and dies against fewer. The wild `20 years
        old Turtles strategy` reference (CAPITALCOM:EURUSD 30m) closes on 2026-05-20 14:30
        (2 entries, 2 open) and not on 2026-01-09 14:00 (3 entries, 2 open).

        :param order: The close; its quantity is cut to the position
        :return: False when it dies
        """
        group, entry_seq, order_id = order.close_group, order.entry_seq, order.order_id
        seqs = {seq for seq, _entry_id, _bound in self.entries}
        if group is not None and seqs.isdisjoint(group):
            if len(self.entries) < len(group):
                return False
            outlived = True
        elif entry_seq is not None:
            outlived = entry_seq not in seqs
        elif order_id is not None:
            outlived = order_id in self._gone
        else:
            outlived = self._was_flat
        if self.size * order.size >= 0.0:
            return False
        if abs(order.size) > abs(self.size):
            order.size = -self.size
        order.outlived_position = outlived
        if outlived or order_id is None:
            self._take(abs(order.size), lambda _seq, _entry_id: True)
        elif entry_seq is not None:
            self._take(abs(order.size), lambda seq, _entry_id: seq == entry_seq)
        else:
            self._take(abs(order.size), lambda _seq, entry_id: entry_id == order_id)
        return True

    def fill(self, order: Order, price: float, position: 'SimPosition', base: float) -> None:
        """Move the position on by an order that fills.

        :param order: The order, its quantity settled
        :param price: Its fill price
        :param position: The position the instant started from
        :param base: The price of the instant
        """
        script = lib._script
        pv = _account_point_value()
        if not self._marked:
            self._marked = True
            if self.size:
                self.equity += self.size * (base - position.avg_price) * pv - position.openprofit
        qty = abs(order.size)
        self.equity -= qty * abs(price - base) * pv
        if script.commission_value:
            kind = script.commission_type
            self.equity -= script.commission_value * (
                1.0 if kind == _commission.cash_per_order
                else qty * price * pv * 0.01 if kind == _commission.percent else qty)
        held = self.size
        size = _size_add(held, order.size)
        if _size_round(size) == 0.0:
            size = 0.0
        self.size = size
        if order.order_type is _order_type_close:
            self.closed = True
        else:
            if order.order_type is _order_type_entry:
                self.entry_sign = order.sign
            if held * order.size < 0.0:
                self._take(qty, lambda _seq, _entry_id: True)
            if size * order.size > 0.0:
                self.entries.append((None, order.order_id,
                                     abs(size) if held * order.size < 0.0 else qty))
                self._gone.discard(order.order_id)
        if held * size <= 0.0:
            self._was_flat = True


def _move_trail(trail: Order, stop: float | None, node: int = -1) -> None:
    """Set the trailing stop of an armed leg.

    :param trail: The armed trailing leg
    :param stop: Its stop from here on
    :param node: Node of the bar walk whose path set the stop, -1 off the walk
    """
    if stop != trail.trail_stop:
        trail.trail_stop = stop
        trail.trail_moved = (int(lib.bar_index), node)


def _fill_comment(order_: Order) -> PyneStr | None:
    """The comment a fill leaves on the trade it closes or opens.

    :param order_: The filling order
    :return: The comment of the level that filled it, else its general comment
    """
    kind = order_.filled_by_type
    if kind is not None:
        comment = (order_.comment_profit if kind == 'profit' else order_.comment_loss
                   if kind == 'loss' else order_.comment_trailing)
        if comment:
            return comment
    return order_.comment


def _keep_places(resting: Order, issued: Order) -> None:
    """Hand the queue places of a resting order on to the order re-issued over it.

    The limit side, the stop side and the trailing side of an order each hold their own
    place among the orders resting on one level. A re-issue with the same quantity keeps
    the place of every side whose own level it leaves alone; another quantity queues the
    whole order anew. MEASURED on CAPITALCOM:EURUSD 30m, 2026-12-30: an exit re-issued
    with its limit moved and its stop unchanged still fills its stop before a stop order
    placed in between, and one whose trail level moved keeps the place of its fixed stop.

    :param resting: The order in the book
    :param issued: The order the script states over it
    """
    if resting.size != issued.size or resting.mirror_levels != issued.mirror_levels:
        return
    limit, stop, trail_price = (resting.issued_levels
                                or (resting.limit, resting.stop, resting.trail_price))
    if resting.stop_limit != issued.stop_limit:
        return
    if (limit == issued.limit and resting.profit_ticks == issued.profit_ticks
            and (issued.stop_limit is None or stop == issued.stop)):
        issued.act_seq = resting.act_seq
    if stop == issued.stop and resting.loss_ticks == issued.loss_ticks:
        issued.stop_seq = resting.stop_seq
    if (trail_price == issued.trail_price and resting.trail_offset == issued.trail_offset
            and resting.trail_points_ticks == issued.trail_points_ticks):
        issued.trail_seq = resting.trail_seq
        issued.base_seq = resting.base_seq


class PriceOrderBook:
    """
    Price-based sorted order storage.
    An order can appear multiple times at different prices.
    """

    __slots__ = ('price_levels', 'orders_at_price', 'order_prices', 'levels_added')

    def __init__(self):
        self.price_levels: list[float] = []  # Sorted list of prices
        self.levels_added = 0  # Counts the levels ever inserted
        # Plain dict, NOT defaultdict: a stray read must never auto-create an
        # empty bucket. ``price_levels`` (what the intrabar walk iterates) and
        # the keys of ``orders_at_price`` must stay in lock-step; an orphan
        # empty key would make ``add_order`` skip registering a level, silently
        # dropping that leg from the walk. Reads use ``.get(price, ())``.
        self.orders_at_price: dict[float, list[Order]] = {}  # price -> [Order]
        self.order_prices: defaultdict[Order, set[float]] = defaultdict(set)  # Order -> {prices}

    def _index_price(self, order_: Order, price: float, existing: set) -> None:
        """Register ``order_`` at ``price`` in both the level list and the bucket.

        The level-list insertion is gated on ``price_levels`` itself (the
        structure the walk reads), not on ``orders_at_price``, so the two can
        never desync into a dropped level.
        """
        if price in existing:
            return
        if price not in self.price_levels:
            insort(self.price_levels, price)
            self.levels_added += 1
        self.orders_at_price.setdefault(price, []).append(order_)
        existing.add(price)

    def add_order(self, order_: Order):
        """Add order to all its relevant price levels.

        Idempotent per (order, price): callers that re-invoke after materializing
        an additional side (e.g. close-pass / `_process_at_bar_open` resolving
        `loss_ticks` on an exit that already had an explicit `limit`) won't
        double-index the side that was already in the book. `remove_order`
        only removes one occurrence per price level, so a duplicate could
        otherwise survive past `_remove_order` and re-fill on the next bar.
        """
        existing = self.order_prices[order_]
        if order_.stop is not None:
            self._index_price(order_, order_.stop, existing)
        if order_.limit is not None:
            self._index_price(order_, order_.limit, existing)
        if order_.trail_price is not None:
            self._index_price(order_, order_.trail_price, existing)

    def add_trail_hit(self, order_: Order, price: float):
        """Rest a trailing leg at the level the running leg of the bar fills it at."""
        self._index_price(order_, price, self.order_prices[order_])

    def drop_trail_hit(self, order_: Order):
        """Take the level of :meth:`add_trail_hit` off the book again."""
        self.remove_order(order_)
        self.add_order(order_)

    def remove_order(self, order_: Order):
        """Remove order from all price levels"""
        for price in list(self.order_prices[order_]):
            bucket = self.orders_at_price.get(price)
            if bucket is not None:
                if order_ in bucket:
                    bucket.remove(order_)
                if not bucket:
                    idx = bisect_left(self.price_levels, price)
                    if idx < len(self.price_levels) and self.price_levels[idx] == price:
                        del self.price_levels[idx]
                    del self.orders_at_price[price]
        del self.order_prices[order_]

    def _range_levels(self, desc: bool, min_price: float | None, max_price: float | None) -> list[float]:
        """Price levels a walk covers, in walk order.

        Always a copy of the level list: fills remove levels from the book while
        the walk is in flight.
        """
        if min_price is not None and max_price is not None:
            # Range query - ascending from min to max (or descending when desc=True,
            # e.g. the open->low price walk, where the level nearest the open is
            # reached first in time).
            min_idx = bisect_left(self.price_levels, min_price)
            max_idx = bisect_left(self.price_levels, max_price)
            # Include max_price if it matches exactly
            if max_idx < len(self.price_levels) and self.price_levels[max_idx] == max_price:
                max_idx += 1
            levels = self.price_levels[min_idx:max_idx]
            if desc:
                levels.reverse()
            return levels

        if min_price is not None:
            # Ascending from min_price
            min_idx = bisect_left(self.price_levels, min_price)
            return self.price_levels[min_idx:]

        if max_price is not None:
            # Descending from max_price
            max_idx = bisect_left(self.price_levels, max_price)
            # Include max_price if it matches exactly
            if max_idx < len(self.price_levels) and self.price_levels[max_idx] == max_price:
                max_idx += 1
            levels = self.price_levels[:max_idx]
            levels.reverse()
            return levels

        levels = list(self.price_levels)
        if desc:
            levels.reverse()
        return levels

    def iter_orders(self, *, desc=False, min_price: float | None = None, max_price: float | None = None):
        """
        Iterate over orders within price range.

        Examples:
            iter_orders()  # All orders, ascending
            iter_orders(desc=True)  # All orders, descending
            iter_orders(min_price=50.0)  # 50, 51, 52, ... (ascending)
            iter_orders(max_price=60.0)  # 60, 59, 58, ... (descending)
            iter_orders(min_price=50.0, max_price=60.0)  # 50, 51, ..., 60 (ascending)

        Within a level the insertion order is preserved, so same-price ties keep
        their sequence.

        :param desc: If True, iterate in descending order, only if no min_price or max_price is set
        :param min_price: If set, iterate from this price upward (ascending)
        :param max_price: If set, iterate from this price downward (descending)
        :return: Generator yielding Order objects
        """
        for p in self._range_levels(desc, min_price, max_price):
            # Create a copy to avoid iteration issues when orders are removed during iteration
            yield from list(self.orders_at_price.get(p, ()))

    def iter_levels(self, *, desc=False, min_price: float | None = None, max_price: float | None = None):
        """Walk the same range as :meth:`iter_orders`, one price level at a time.

        The intrabar price walk needs the level it currently stands on: a fill
        can materialize new levels (a tick-based bracket whose entry just
        filled), and the walk has to resume at that level to keep the new ones
        in chronological order.

        :param desc: If True, iterate in descending order, only if no min_price or max_price is set
        :param min_price: If set, iterate from this price upward (ascending)
        :param max_price: If set, iterate from this price downward (descending)
        :return: Generator yielding ``(price, orders_at_that_price)`` pairs
        """
        for p in self._range_levels(desc, min_price, max_price):
            # Create a copy to avoid iteration issues when orders are removed during iteration
            yield p, list(self.orders_at_price.get(p, ()))

    def clear(self):
        """Clear all orders"""
        self.price_levels.clear()
        self.orders_at_price.clear()
        self.order_prices.clear()


# noinspection PyProtectedMember,PyShadowingNames
class PositionBase(ABC):
    """
    Abstract base class for position tracking.

    Both backtest simulation (:class:`SimPosition`) and live broker trading
    (:class:`pynecore.core.broker.position.BrokerPosition`) subclass this.
    The ``strategy.*`` API surface — ``strategy.position_size``,
    ``strategy.opentrades``, ``strategy.netprofit``, ``strategy.equity``,
    etc. — reads the attributes declared here, so concrete subclasses MUST
    initialize all of them in ``__init__``.
    """
    # ``_release_intraday_halt`` writes the halt pair from here, so the base owns
    # those two slots; everything else below is declared for documentation and
    # type-checking only and slotted by the concrete subclasses.
    __slots__ = ('risk_halt_trading', 'risk_halt_day')

    # Attribute surface (declared for documentation and type-checking only —
    # concrete subclasses declare these in ``__slots__`` and initialize them).
    size: float
    sign: float
    avg_price: PyneFloat
    netprofit: PyneFloat
    openprofit: PyneFloat
    grossprofit: PyneFloat
    grossloss: PyneFloat
    open_commission: float
    # Current-bar OHLC the order-fill checks read off the position
    # (sim tracks them as slots; broker serves them from the live feed).
    c: float
    h: float
    l: float
    eventrades: int
    wintrades: int
    losstrades: int
    closed_trades_count: int
    _closed_trade_stats: _ClosedTradeStats
    max_drawdown: float
    max_drawdown_percent: float
    max_runup: float
    max_runup_percent: float
    # Running peaks of the POSITION size per direction — what
    # ``strategy.max_contracts_held_*`` reports (see there).
    max_contracts_held_long: float
    max_contracts_held_short: float
    # Running sums of the closed trades' own profit RATIOS (profit divided by
    # total entry cost, without the percent scaling), in close order. The
    # ``strategy.avg_*_trade_percent`` means scale by 100 only after dividing —
    # that is where TradingView applies it, and summing pre-scaled percents
    # lands an ULP away (measured, see ``avg_trade_percent``).
    sum_profit_ratio: PyneFloat
    sum_win_profit_ratio: PyneFloat
    sum_loss_profit_ratio: PyneFloat
    open_trades: list['Trade']
    closed_trades: 'deque[Trade]'
    new_closed_trades: list['Trade']
    entry_orders: dict[str | None, 'Order']
    exit_orders: dict['_ExitOrderKey', 'Order']
    risk_halt_trading: bool
    risk_halt_day: int
    # The binding book, one binding per filled entry, oldest first: what the
    # pyramiding limit counts and an exit or close settles against, apart from
    # the FIFO trade rows above (see :class:`_EntryBinding`).
    _entry_book: list['_EntryBinding']

    def _pyramid_count(self) -> int:
        """Entries counted against ``pyramiding`` — the binding book, not the FIFO one."""
        return len(self._entry_book)

    def _bound_qty(self, entry_id: str | None) -> float:
        """Open bound quantity across every live binding of an entry id."""
        return sum(b.bound for b in self._entry_book if b.entry_id == entry_id)

    def begin_evaluation(self) -> None:
        """Hook fired once per script evaluation; overridden in broker mode.

        :class:`~pynecore.core.broker.position.BrokerPosition` uses it to reset
        its per-evaluation close-netting scope so two same-bar ``strategy.close``
        calls net into one live order. The simulator dispatches nothing live and
        needs no reset, so the base implementation is a no-op.
        """

    # Risk management state shared by Sim and Broker positions. Setters
    # in :mod:`pynecore.lib.strategy.risk` populate the ``risk_max_*`` fields;
    # the ``risk_*`` runtime counters are updated by the concrete subclass.
    risk_allowed_direction: 'direction.Direction | None'
    risk_max_drawdown_value: float | None
    risk_max_drawdown_type: 'QtyType | None'
    risk_max_drawdown_alert: str | None
    risk_max_intraday_loss_value: float | None
    risk_max_intraday_loss_type: 'QtyType | None'
    risk_max_intraday_loss_alert: str | None
    risk_max_cons_loss_days: int | None
    risk_max_cons_loss_days_alert: str | None
    risk_max_intraday_filled_orders: int | None
    risk_max_intraday_filled_orders_alert: str | None
    risk_max_position_size: float | None
    risk_intraday_start_equity: float
    risk_intraday_filled_orders: int
    risk_cons_loss_days: int

    @property
    def equity(self) -> PyneFloat:
        """The current equity (initial capital + realized + unrealized P&L)."""
        return lib._script.initial_capital + self.netprofit + self.openprofit

    # === Risk-rule predicates (shared by Sim and Broker positions) ===

    def _peak_equity(self) -> float:
        """Reference equity for ``max_drawdown(..., percent_of_equity)``.

        TradingView measures drawdown from the running peak equity, so the
        percent threshold scales with the high-water mark — a strategy that
        grows from $10k to $20k and is configured with ``max_drawdown(30%)``
        tolerates a $6k drawdown from $20k, not $3k from initial capital.

        Subclasses that track a peak (``SimPosition.max_equity``) override
        this; the base falls back to initial capital, which matches the
        first-bar value before any equity history exists.
        """
        return float(lib._script.initial_capital)

    def _is_max_drawdown_breached(self) -> bool:
        if self.risk_max_drawdown_value is None:
            return False
        if self.risk_max_drawdown_type == percent_of_equity:
            threshold = self._peak_equity() * self.risk_max_drawdown_value * 0.01
        else:
            threshold = float(self.risk_max_drawdown_value)
        return self.max_drawdown >= threshold > 0.0

    def _is_max_intraday_loss_breached(self, equity: float | None = None) -> bool:
        """``max_intraday_loss`` breach test against the day's opening equity.

        :param equity: Mark-to-market equity to test; defaults to the current
            bar-close equity. The intra-bar walk passes the equity at a path
            price so the rule can fire — and close — at the same node
            TradingView does.
        """
        if self.risk_max_intraday_loss_value is None:
            return False
        anchor = self.risk_intraday_start_equity
        # MEASURED on TradingView: the rule is enforced only while the day's
        # OPENING equity is positive. A strategy whose equity has gone negative
        # keeps every position open through arbitrarily large intraday losses
        # and the rule re-arms on the first day that opens back above zero —
        # measured over 109 trades of a wild strategy plus a 226-trade probe
        # (BINANCE:BTCUSDT), where the split is exact: every trade entered on a
        # positive-anchor day closes on the rule, every trade entered on a
        # negative-anchor day survives until a later day opens positive.
        if anchor <= 0.0:
            return False
        # Per TV docs: percent_of_equity for max_intraday_loss is measured
        # against the start-of-day equity (the same anchor used for the loss
        # delta), so the threshold scales with the day's opening capital
        # rather than the initial-bar capital.
        if self.risk_max_intraday_loss_type == percent_of_equity:
            threshold = anchor * self.risk_max_intraday_loss_value * 0.01
        else:
            threshold = float(self.risk_max_intraday_loss_value)
        if equity is None:
            equity = float(self.equity)
        return anchor - equity >= threshold > 0.0

    def _release_intraday_halt(self, current_trading_day: int) -> None:
        """Lift a ``max_intraday_loss`` halt once its trading day is over.

        ``max_intraday_loss`` prohibits trading only for the REST OF THE DAY
        (TV docs; measured — a wild strategy fires the rule on 98 separate
        days of one run), unlike ``max_drawdown`` / ``max_cons_loss_days``,
        which stop the strategy for good. Those leave :attr:`risk_halt_day`
        at ``-1`` and are never released here.

        :param current_trading_day: The trading day the caller just rolled into.
        """
        if self.risk_halt_day < 0 or current_trading_day == self.risk_halt_day:
            return
        self.risk_halt_day = -1
        self.risk_halt_trading = False

    def _is_max_cons_loss_days_breached(self) -> bool:
        if self.risk_max_cons_loss_days is None:
            return False
        return self.risk_cons_loss_days >= self.risk_max_cons_loss_days > 0

    # === Pre-fill / pre-submit gates (shared by sim fill loop and broker submit) ===
    # These mirror the inline checks in :meth:`SimPosition.fill_order` so that
    # :class:`~pynecore.core.broker.position.BrokerPosition` can enforce the
    # same policy at its pre-submit boundary (``_add_order``) without
    # duplicating the logic. Sim and broker hit the same predicate at
    # different points in the order lifecycle — sim at fill time, broker at
    # submit time — but the rule body is identical.

    def _is_intraday_filled_cap_reached(self) -> bool:
        """``risk_max_intraday_filled_orders`` already at/above the cap.

        Caller rejects the new entry/normal order when this returns True.
        Mirrors the sim ``is not None`` check; a stored cap of ``0`` is
        treated as "all orders blocked" by both sites — the
        :mod:`~pynecore.lib.strategy.risk` setter is responsible for
        normalizing the no-limit sentinel.
        """
        cap = self.risk_max_intraday_filled_orders
        if cap is None:
            return False
        return self.risk_intraday_filled_orders >= cap

    def _adjust_for_max_position_size(
            self, intent_size: float, intent_sign: float, held: float | None = None,
    ) -> float | None:
        """Honor ``risk_max_position_size``; trim the order or reject it.

        :param intent_size: Signed order size requested by the caller.
        :param intent_sign: ``+1.0`` for buy intents, ``-1.0`` for sell.
        :param held: The signed position the order meets; the current one by default.
        :return: Possibly trimmed signed size (caller proceeds with this),
                 the original ``intent_size`` if no cap is set or no trim
                 needed, or ``None`` if the cap is already met and the order
                 must be rejected.
        """
        cap = self.risk_max_position_size
        if cap is None:
            return intent_size
        if held is None:
            held = self.size
        new_position_size = abs(held + intent_size)
        if new_position_size <= cap:
            return intent_size
        max_allowed_size = cap - abs(held)
        if max_allowed_size <= 0:
            return None
        return max_allowed_size * intent_sign

    def _is_direction_allowed(self, intent_sign: float) -> bool:
        """``risk_allowed_direction`` permits an entry/flip in this direction.

        The caller decides *when* to consult this (sim only checks on
        ``size == 0``; broker checks at every submit). The helper itself is
        stateless w.r.t. current position size — it only inspects the
        configured allowed direction.
        """
        allowed = self.risk_allowed_direction
        if allowed is None:
            return True
        # Tested against the OPPOSITE direction: the third value, ``strategy.direction.all``,
        # is neither ``long`` nor ``short``, so an equality test against the intended side
        # rejects every entry of a strategy that passes it (the default of every
        # direction-filter input).
        if intent_sign > 0:
            return allowed != short
        if intent_sign < 0:
            return allowed != long
        return True

    def _seed_trail_at_issue(self, order: 'Order') -> None:
        """Sim-only hook: start a freshly issued trailing exit's water mark at
        the issue bar's close.

        This is a backtest price-walk concern. The live broker path tracks the
        trailing stop through the exchange / order-sync engine, so the base
        implementation is a no-op; :class:`SimPosition` overrides it with the
        backtest behaviour.
        """
        return None

    def _size_flippable_by_entry(self) -> float:
        """Signed position size a new price-based entry would flip.

        The base implementation is the position itself; :class:`SimPosition`
        nets the market closes already placed on this bar (see its override).
        """
        return self.size

    def _pyramid_sign_for_entry(self) -> float:
        """Direction the pyramiding gate sees when a new entry is placed.

        The base implementation is the position's own sign; :class:`SimPosition`
        applies the market orders already placed on this bar (see its override).
        """
        return self.sign

    def _pyramid_count_for_entry(self) -> int:
        """Entries the pyramiding gate counts when a new entry is placed.

        The base implementation is the whole binding book; :class:`SimPosition`
        settles the market closes already placed on this bar (see its override).
        """
        return self._pyramid_count()

    @abstractmethod
    def _add_order(self, order: 'Order') -> None:
        """Register an order with this position."""

    @abstractmethod
    def _remove_order(self, order: 'Order') -> None:
        """Cancel/remove an order from this position."""

    @abstractmethod
    def _remove_order_by_id(self, order_id: str) -> None:
        """Remove an order by its id (searches both exit and entry books)."""

    @abstractmethod
    def _cancel_all_orders(self) -> None:
        """Cancel every pending entry/exit order tracked by this position."""


# noinspection PyProtectedMember,PyShadowingNames,DuplicatedCode
class SimPosition(PositionBase):
    """
    Backtest simulation of position and trade state.

    Covers OHLC-based fill detection, synthetic slippage, margin-call emulation,
    gap-through logic, OCA reduce/cancel handling, trailing-stop tracking, etc.

    Live broker trading uses :class:`~pynecore.core.broker.position.BrokerPosition`
    instead — exchange fills override all of the simulator logic below.
    """

    __slots__ = (
        'h', 'l', 'c', 'o',
        'openprofit', 'grossprofit', 'grossloss',
        'entry_orders', 'exit_orders', 'market_orders', 'orderbook',
        'open_trades', 'closed_trades', 'new_closed_trades',
        'closed_trades_count', '_closed_trade_stats', 'wintrades', 'eventrades', 'losstrades',
        'size', 'sign', 'avg_price',
        'min_equity', 'max_realized_equity',
        'drawdown_summ', 'runup_summ', 'max_drawdown', 'max_drawdown_percent',
        'max_runup', 'max_runup_percent',
        'max_contracts_held_long', 'max_contracts_held_short',
        'sum_profit_ratio', 'sum_win_profit_ratio', 'sum_loss_profit_ratio',
        'open_commission',
        'risk_allowed_direction', 'risk_max_cons_loss_days', 'risk_max_cons_loss_days_alert',
        'risk_max_drawdown_value', 'risk_max_drawdown_type', 'risk_max_drawdown_alert',
        'risk_max_intraday_filled_orders', 'risk_max_intraday_filled_orders_alert',
        'risk_max_intraday_loss_value', 'risk_max_intraday_loss_type', 'risk_max_intraday_loss_alert',
        'risk_max_position_size',
        'risk_cons_loss_days', 'risk_last_trading_day', 'risk_last_day_equity', '_dd_halt_price',
        'risk_intraday_filled_orders', 'risk_intraday_start_equity', '_intraday_loss_due',
        '_mc_follow_up', '_mc_refused', '_mc_ghosts', '_bar_start_size', '_bar_start_equity',
        '_fill_counter', '_last_fill_price', '_stops_waiting', '_instant_seq', '_tick_seq',
        '_open_exits', '_idle_exits', '_call_rank',
        '_entry_book', '_entry_seq', '_act_counter', '_walk_price', '_trail_span', '_trail_hits',
        '_deferred_immediate_closes', '_coof_cursor', '_market_fill_price',
        '_raw_o', '_raw_h', '_raw_l', '_raw_c',
        '_walk_node', '_path_node', '_leg_start', '_place_no', '_spawned_trail_legs', '_triggered_stop_limits',
        '_spread_nodes', '_spread_at_close', '_spread_opposite',
        'exit_listener', 'entry_listener'
    )

    def __init__(self):
        # Called with every exit order the position books, the moment it is booked:
        # the initial-stop recording of a robustness test (analysis.TradeRecorder)
        # sees this way the stops a calc_on_order_fills re-execution places and
        # fills within one bar. None in every other run.
        self.exit_listener: _Callable[[Order], None] | None = None
        # Called with the binding of every entry that fills, once the entry has the exit
        # legs standing on it: the same recording reads the trade's first stop off them.
        # None in every other run.
        self.entry_listener: _Callable[['_EntryBinding'], None] | None = None

        # OHLC values
        self.h: float = 0.0
        self.l: float = 0.0
        self.c: float = 0.0
        self.o: float = 0.0
        # The same prices before tick rounding: a trail follows these (see _trail_mark)
        self._raw_o: float = 0.0
        self._raw_h: float = 0.0
        self._raw_l: float = 0.0
        self._raw_c: float = 0.0

        # Profit/loss tracking
        self.openprofit: PyneFloat = 0.0
        self.grossprofit: PyneFloat = 0.0
        self.grossloss: PyneFloat = 0.0

        # Order books
        self.market_orders: dict[_MarketOrderKey, Order] = {}  # Market orders from strategy.market()
        self.entry_orders: dict[str | None, Order] = {}  # Entry orders from strategy.entry()
        # Exit orders from strategy.exit(), strategy.close(), etc.
        # Key is (exit_id, from_entry) — both partial-TP fan-out (same from_entry,
        # different ids) and from_entry_na fan-out (same id, different from_entry)
        # must coexist; only repeated calls with both fields equal modify-in-place.
        # A backtest strategy.close()/close_all() order additionally carries a
        # book_seq stamp appended as a 3rd key element, so same-bar partial closes
        # on one entry stack instead of evicting each other (see _add_order).
        self.exit_orders: dict[_ExitOrderKey, Order] = {}
        self.orderbook = PriceOrderBook()

        # Trades
        self.open_trades: list[Trade] = []
        self.closed_trades: deque[Trade] = deque(maxlen=_trade_stats.STRATEGY_CLOSED_TRADES_LIMIT)
        self.new_closed_trades: list[Trade] = []
        # The binding book: one live entry per FILL, oldest first. It drives the
        # exit-order lifecycle and the pyramiding limit, while ``open_trades``
        # above is the FIFO view TradingView reports (see _EntryBinding).
        self._entry_book: list[_EntryBinding] = []
        self._entry_seq: int = 0
        # Trailing legs a pyramid add inherited mid-walk: they were not in the
        # bar's awaiting set, so the fill that created them hands them over (see
        # _cover_entry / _activate_trails_on_fill).
        self._place_no = 0
        self._spawned_trail_legs: list[Order] = []
        # Stop-limit orders whose stop triggered during this bar's walk without
        # filling: the first leg's ones still get the stretch back to the open
        # (see _walk_triggered_stop_limits).
        self._triggered_stop_limits: list[Order] = []
        self._act_counter: int = 0
        # Bid-side price of the level the running leg walk stands at, None off it
        self._walk_price: float | None = None
        # Bid-side range of the leg walk that follows the running trail walk, None when
        # none does, and the trailing legs that wait for their level in it
        self._trail_span: tuple[float, float] | None = None
        self._trail_hits: list[Order] = []

        # Trade statistics
        self.closed_trades_count: int = 0
        self._closed_trade_stats = _ClosedTradeStats()
        self.wintrades: int = 0
        self.eventrades: int = 0
        self.losstrades: int = 0
        self.size: float = 0.0
        self.sign: float = 0.0
        self.avg_price: PyneFloat = na_float
        self.min_equity: PyneFloat = float("inf")
        self.max_realized_equity: PyneFloat = -float("inf")
        self.drawdown_summ: float = 0.0
        self.runup_summ: float = 0.0
        self.max_drawdown: float = 0.0
        self.max_drawdown_percent: float = 0.0
        self.max_runup: float = 0.0
        self.max_runup_percent: float = 0.0
        self.max_contracts_held_long: float = 0.0
        self.max_contracts_held_short: float = 0.0
        self.sum_profit_ratio: PyneFloat = 0.0
        self.sum_win_profit_ratio: PyneFloat = 0.0
        self.sum_loss_profit_ratio: PyneFloat = 0.0
        self.open_commission: float = 0.0

        # Risk management settings
        self.risk_allowed_direction: direction.Direction | None = None
        self.risk_max_cons_loss_days: int | None = None
        self.risk_max_cons_loss_days_alert: str | None = None
        self.risk_max_drawdown_value: float | None = None
        self.risk_max_drawdown_type: QtyType | None = None
        self.risk_max_drawdown_alert: str | None = None
        self.risk_max_intraday_filled_orders: int | None = None
        self.risk_max_intraday_filled_orders_alert: str | None = None
        self.risk_max_intraday_loss_value: float | None = None
        self.risk_max_intraday_loss_type: QtyType | None = None
        self.risk_max_intraday_loss_alert: str | None = None
        self.risk_max_position_size: float | None = None

        # Risk management state tracking
        self.risk_cons_loss_days: int = 0
        self.risk_last_trading_day: int = -1
        self.risk_last_day_equity: float = 0.0
        self.risk_intraday_filled_orders: int = 0
        self.risk_intraday_start_equity: float = 0.0
        self.risk_halt_trading: bool = False
        self.risk_halt_day: int = -1
        # Close price of a ``max_drawdown`` halt a strategy fill triggered and the
        # walk has not carried out yet: the price of the path node that fill's
        # leg runs to (see :meth:`_check_drawdown_at_fill`).
        self._dd_halt_price: float | None = None
        # A fill at the last bar's close reached ``max_intraday_loss``: the position closes
        # at the next open (see :meth:`_check_intraday_loss`).
        self._intraday_loss_due: bool = False

        # Follow-up order of a fired margin call: (bar_index, for_short, quantity), filled
        # at the bar's next margin checkpoint (see _arm_follow_up_call).
        self._mc_follow_up: tuple[int, bool, float] | None = None
        # Margin call of a short refused at the last checkpoint: (bar_index, quantity,
        # quantity it leaves, equity). One the bar close refused is tried once more at
        # the next open (see _fill_refused_margin_call).
        self._mc_refused: tuple[int, float, float, float] | None = None
        # Live margin-call orders under close_entries_rule='ANY': (size, trades
        # already cut) per fired margin call, cleared when the position goes flat
        # (see _apply_mc_ghosts).
        self._mc_ghosts: list[tuple[float, set[Trade]]] = []
        # Position size and equity before the bar's first fill (see _process_at_bar_open)
        self._bar_start_size: float = 0.0
        self._bar_start_equity: float = 0.0
        self._fill_counter: int = 0
        # Price of the most recent fill — the broker emulator's "current price"
        # for a calc_on_order_fills body run (see _mark_to_last_fill).
        self._last_fill_price: float = 0.0
        # Node of the bar's assumed path a calc_on_order_fills re-execution stands
        # at, -1 outside one. Set by the runner's COOF loop; picks both the price
        # the body is marked at and the one its market orders fill at.
        self._coof_cursor: int = -1
        # Price a market order fills at in this pass — the bar open outside a COOF
        # re-execution, a later point of the bar's assumed path inside one.
        self._market_fill_price: float = 0.0
        # Step of the tick source the walk currently stands at, and the step the
        # most recent fill happened at. On the assumed intrabar path a step is a
        # node of it: 0 the open, 1 the extreme nearest it, 2 the other extreme,
        # 3 the close (see _path_price). Under the bar magnifier the sub-bars are
        # the tick source, so a step is a sub-bar index instead.
        self._walk_node: int = 0
        self._path_node: int = 0
        # ``strategy(spread_type=...)`` other than ``none``: the spread at each node of
        # the bar being walked, ``(open, near extreme, far extreme, close)`` in the
        # order of :meth:`_path_price`; ``None`` when no spread is charged. The close
        # pass prices at the close node whatever node the walk last stood on.
        self._spread_nodes: tuple[float, float, float, float] | None = None
        self._spread_at_close = False
        # ``strategy.spread.opposite``: stop orders are triggered by the side they
        # do not trade on (see :meth:`_trigger_shift`).
        self._spread_opposite = False
        # Price the leg being walked starts at: a limit or stop already on the
        # wrong side of it fills there (see _walk_leg).
        self._leg_start: float = 0.0
        # ``id()`` of every stop triggered at the instant being filled that has not had
        # its turn yet (see _reduce_oca_group).
        self._stops_waiting: set[int] = set()
        # Sequence number the first entry of the running bar open or close pass gets;
        # past every entry outside of them (see _fill_instant).
        self._instant_seq: float = math.inf
        self._tick_seq: int = 1
        # Arguments of every live ``strategy.exit`` call without a ``from_entry``, by
        # exit id: each entry filling while the call lives gets a leg off it (see
        # :meth:`~SimPosition._cover_entry`).
        self._open_exits: dict[str, tuple] = {}
        # Live ``strategy.exit`` calls without an order on an entry they cover, under the
        # key their order would have in ``exit_orders``.
        self._idle_exits: dict[_ExitOrderKey, _IdleExit] = {}
        # Last ``Order.call_rank`` given out.
        self._call_rank: int = 0
        # FIFO buffer of strategy.close/close_all(immediately=True) orders enqueued
        # during the body; drained by settle_immediate_closes() right after the body
        # so position series stay constant for the rest of the bar (TV semantics).
        self._deferred_immediate_closes: list[Order] = []

    @property
    def netprofit(self) -> PyneFloat:
        """Realized net profit, derived from the gross P&L totals."""
        # TV keeps NO running netprofit accumulator: it derives netprofit from
        # the gross totals, with an open position's entry commissions still
        # pending in ``open_commission`` (the public ``grossloss()`` getter adds
        # them back, so netprofit = grossprofit - grossloss on the published
        # numbers). Measured on BINANCE:SHIBUSDT 1h (npacc probe, 1119 closed
        # trades): the derived form reproduces every plotted netprofit bit-exact
        # (23144/23144), while a running ``+= profit`` accumulator drifts by ULPs
        # after the 6th close and matches only 1211/23144.
        # The subtraction is over the PUBLISHED grossloss -- one subtraction, not
        # two: measured on the wild "Built-in Kelly ratio" (currency=USD on
        # BINANCE:BTCUSDT 30m), ``netprofit == grossprofit - grossloss`` holds
        # bit-exact on all 28782 plotted bars, while peeling the two terms off
        # one at a time misses 10461 of them by an ULP.
        return self.grossprofit - (self.grossloss + self.open_commission)

    def _recalc_avg_price(self):
        """
        Re-derive the average entry price from the open trades.
        """
        # The cost basis is summed over the open trades oldest-first on every
        # fill; the divisor is the running position size, NOT the sum of the
        # leg sizes (the two differ by ULPs once a leg is partially closed).
        # Measured on BINANCE:BTCUSDT 30m (pyramiding 2, TP cascade): this form
        # reproduces position_avg_price on all 19581 in-position bars, while a
        # cost accumulator carried across fills (cost -= closed_price *
        # closed_size) only matches the 14888 where no leg is a partial
        # remainder, and dividing by the summed leg sizes matches 17739.
        size = abs(self.size)
        if size == 0.0:
            self.avg_price = na_float
            return
        summ = 0.0
        for trade in self.open_trades:
            summ += trade.entry_price * abs(trade.size)
        self.avg_price = summ / size

    def _size_flippable_by_entry(self) -> float:
        """Signed position size a new price-based entry would flip.

        A price-based ``strategy.entry`` freezes its reversal augmentation when
        the script places it, and keeps that quantity however the position moves
        before the fill (MEASURED: an order created against a 0.04 long still
        opened 0.03 short after a 50% close, and 0.03 short after the position
        was flattened entirely). But the freeze reads the position as the market
        orders ALREADY PLACED on this bar leave it, walked in placement order:
        with ``strategy.close(qty_percent=100)`` called before the entry the flip
        is zero (0.01 short), with the same close called after it the flip is the
        full position (0.05 short) — the two probes differ only in script order.
        A pending market ENTRY counts the same way: it is the position the
        price-based order will actually meet. MEASURED on the wild
        `Combined Strategy Trading Bot (RSI ADX 20SMA)` reference
        (BINANCE:BTCUSDT 30m, 2025-03-03 00:30, 2025-09-10 17:00,
        2025-09-29 02:00): a market reversal placed ahead of the stop entry makes
        that stop a reversal of the NEW side, so it fills on the very bar the
        market order flips the position — reading the raw position instead
        freezes the stop at size 0 and it silently sits out the bar. A pending
        market ``strategy.order`` counts as well: MEASURED on CAPITALCOM:EURUSD 60
        (``pyramiding=1``), with short 3 open, ``strategy.order`` long 3 followed by
        a short entry under another id opens that entry (short 5) instead of
        rejecting it as a pyramid add.
        """
        if not self.market_orders:
            return self.size
        size = self.size
        for order in self.market_orders.values():
            if order.cancelled:
                continue
            if order.order_type is _order_type_close:
                # A close only ever shrinks the position, an over-close lands flat,
                # and one meeting a flat position or one on its own side dies (see
                # _StatedPosition.meet).
                if size * order.size < 0.0:
                    remaining = size + order.size
                    size = remaining if remaining * size > 0.0 else 0.0
            elif order.order_type is _order_type_entry:
                # A reversal entry carries only its OPENING size until processing
                # adds the flip, so its own size is where the position ends up.
                size = size + order.size if size * order.size >= 0.0 else order.size
            elif order.is_market_order:
                # A market ``strategy.order`` nets into the position as it is.
                size += order.size
        return size

    def _pyramid_sign_for_entry(self) -> float:
        """Direction the pyramiding gate sees when a new entry is placed.

        The gate reads the position as the market orders ALREADY PLACED on this
        bar leave it: a close hands its slot over (a ``close_all`` ahead of a
        same-id re-entry is what lets that entry through under ``pyramiding=1``),
        and a pending reversal entry makes the next opposite-direction entry a
        reversal of its own instead of a pyramid add (MEASURED on the
        "Pivot Extension Strategy" reference, whose long and short entries are
        placed on the same bar, in that order). That is the same walk the flip
        quantity reads, so both come off :meth:`_size_flippable_by_entry`.
        """
        size = self._size_flippable_by_entry()
        return 0.0 if size == 0.0 else 1.0 if size > 0.0 else -1.0

    def _pyramid_count_for_entry(self) -> int:
        """Entries the pyramiding gate counts when a new entry is placed.

        Like the direction (see :meth:`_pyramid_sign_for_entry`), the count reads
        the binding book as the market closes ALREADY PLACED on this bar leave it,
        each settling the bindings it is bound to the way its fill will (see
        :meth:`_settle_entry_book`): a ``strategy.close(id)`` ahead of the entry
        frees that id's slots, one placed after it does not. MEASURED on the wild
        `20 years old Turtles strategy` reference (BINANCE:BTCUSDT 30m,
        ``pyramiding=5``), whose body closes "fast L" before it enters "slow L":
        on a bar with five entries open, three of them "fast L", TradingView fills
        the "slow L" entry at the very open the close fills at.
        """
        closes = [order for order in self.market_orders.values()
                  if not order.cancelled and (order.order_type is _order_type_close or (
                      order.order_type is _order_type_normal and order.sign == -self.sign))]
        if not closes:
            return len(self._entry_book)
        bound = {binding.seq: binding.bound for binding in self._entry_book}
        for order in closes:
            qty = abs(order.size)
            binding = self._binding(order.entry_seq)
            if binding is not None:
                candidates = [binding]
            else:
                bound_id = order.order_id if order.order_type is _order_type_close else None
                if order.target_trade is not None:
                    bound_id = order.target_trade.entry_id
                candidates = [b for b in self._target_first(order)
                              if bound_id is None or b.entry_id == bound_id]
            for candidate in candidates:
                if qty <= 0.0:
                    break
                take = min(bound[candidate.seq], qty)
                bound[candidate.seq] -= take
                qty -= take
        return sum(1 for left in bound.values() if _size_round(left) > 0.0)

    def _add_order(self, order: Order):
        """ Add an order to the strategy """
        # Set the bar_index when the order is placed
        order.bar_index = int(lib.bar_index)
        if order.placed_rank == 0:
            self._place_no += 1
            order.placed_rank = self._place_no
        # How many fills the run had processed when this order reached the book: the
        # trade analysis tells by it which script execution booked an exit.
        order.placed_fill_seq = self._fill_counter
        if self.exit_listener is not None and order.order_type is _order_type_close:
            self.exit_listener(order)

        # Add market order to market orders dict. Key on exit_id too: two
        # brackets sharing the same from_entry (order_id) would otherwise
        # collide on the same key, so a second gap-through exit would evict
        # the first and only one of them would fill on the gap bar. A stacked
        # partial close additionally keys on book_seq (see _market_order_key).
        if order.is_market_order:
            market_key = _market_order_key(order)
            previous = self.market_orders.get(market_key)
            if previous is not None and (previous.bar_index != order.bar_index
                                         or previous.size != order.size):
                # The key is reused (same close call site, same entry id) but the
                # order sitting on it is a leftover from an earlier bar. Plain
                # assignment would hand the fresh order that stale INSERTION SLOT,
                # and the market book fills in insertion order, so this bar's close
                # would jump ahead of orders the script placed before it. Drop the
                # key first to queue the new order where it was actually placed.
                del self.market_orders[market_key]
            self.market_orders[market_key] = order

        # Check if an order with this ID already exists and remove it first
        if order.order_type == _order_type_close:
            exit_key = _exit_order_key(order)
            existing_order = self.exit_orders.get(exit_key)
            self.exit_orders[exit_key] = order
        else:
            # Both entry and normal orders are stored in entry_orders dict
            existing_order = self.entry_orders.get(order.order_id)
            self.entry_orders[order.order_id] = order
            # A queued market order replaced by a price-based one of the same id
            # must leave the market book too, or it would still fill at the next
            # open, beyond the reach of a cancel of that id.
            if existing_order is not None and existing_order.is_market_order:
                previous_key = _market_order_key(existing_order)
                if self.market_orders.get(previous_key) is existing_order:
                    del self.market_orders[previous_key]

        # Remove existing order from order book before adding new one. A re-issue
        # that leaves the price levels and the quantity alone modifies the resting
        # order in place and keeps its activation slot; one that moves a level or
        # changes the quantity replaces it with a NEW order, slotted behind
        # everything already resting. MEASURED on TradingView (BINANCE:BTCUSDT
        # 30m, a reversing stop entry and a `strategy.exit` stop leg on ONE
        # level): re-placing the entry every bar unchanged (probe 11), or with
        # only its comment changing (probe 13b), still fills it before the leg
        # issued after it, and the leg re-issued unchanged every bar still fills
        # before the entry placed after it (probe 12); re-placing the entry with
        # a different quantity (probe 13a) or moving its stop away and back
        # (probe 13c) puts it behind the leg.
        if existing_order is not None:
            self.orderbook.remove_order(existing_order)
            # MEASURED (BINANCE:BTCUSDT 30m, 2026-10-02, probes sl2/sl3): a
            # stop-limit re-issued every bar with the same prices keeps its
            # triggered stop -- the trade list is byte-identical to issuing it
            # once.
            if (existing_order.triggered_stop is not None
                    and order.stop_limit is not None
                    and order.stop == existing_order.triggered_stop
                    and order.stop_limit == existing_order.limit):
                order.triggered_stop = order.stop
                order.limit = order.stop_limit
                order.stop = None
                order.stop_limit = None
            _keep_places(existing_order, order)
        self._act_counter += 1
        order.issue_seq = self._act_counter
        if order.act_seq == 0:
            order.act_seq = self._act_counter
        if order.stop_seq == 0:
            order.stop_seq = self._act_counter
        if order.trail_seq == 0:
            order.trail_seq = order.base_seq = self._act_counter

        # Add order to order book (automatically adds to all relevant prices)
        self.orderbook.add_order(order)

    def _remove_order(self, order: Order):
        """ Remove an order from the strategy """
        order.cancelled = True
        if order.order_type == _order_type_close:
            self.exit_orders.pop(_exit_order_key(order), None)
        else:
            # Both entry and normal orders are stored in entry_orders dict
            self.entry_orders.pop(order.order_id, None)
        # Remove market order from market orders dict
        if order.is_market_order:
            self.market_orders.pop(_market_order_key(order), None)
        # Remove order from order book
        self.orderbook.remove_order(order)

    def _remove_order_by_id(self, order_id: str):
        """ Remove order by id """
        # TV-verified semantics (FX:EURUSD 60min, 2026-05-04): cancel matches an exit
        # by its exit_id only, and an entry by its entry id. NO cross-matching —
        # cancel(entry_id) does not cascade to exits that referenced it via from_entry.
        # What the cancelled exit held goes to the other calls on the entry.
        freed: list[int | None] = []
        for exit_order in list(self.exit_orders.values()):
            if exit_order.exit_id == order_id and exit_order.consumed:
                exit_order.spawn_spent = True
                freed.append(exit_order.entry_seq)
            elif exit_order.exit_id == order_id:
                self._remove_order(exit_order)
                freed.append(exit_order.entry_seq)
        for key, idle in list(self._idle_exits.items()):
            if idle.exit_id == order_id:
                del self._idle_exits[key]
                freed.append(idle.entry_seq)
        self._open_exits.pop(order_id, None)
        if freed:
            for entry_seq, *_ in _exit_filled_targets(self, None):
                if entry_seq in freed:
                    self._deal_exit_legs(entry_seq)

        order = self.entry_orders.get(order_id)
        if order:
            self._remove_order(order)
            # TV-verified (BINANCE:ETHUSDT.P 15min, 2026-12-04): cancelling a member
            # of an oca.cancel group cancels the rest of the group, just as its
            # fill would. A cancelled oca.reduce or oca.none member leaves the
            # others untouched.
            if order.oca_name and order.oca_type == _oca.cancel:
                self._cancel_oca_group(order.oca_name, order)

    def _cancel_all_orders(self) -> None:
        # Market orders live in their own dict too, so clearing the books alone
        # would leave a same-bar market entry to fill at the next bar's open.
        for book in (self.entry_orders, self.exit_orders):
            for order in book.values():
                order.cancelled = True
                if order.is_market_order:
                    self.market_orders.pop(_market_order_key(order), None)
        self.entry_orders.clear()
        self.exit_orders.clear()
        self.orderbook.clear()
        self._open_exits.clear()
        self._idle_exits.clear()

    # TV-verified (BINANCE:ETHUSDT.P 15min, 2026-12-04): an OCA group is the pair
    # of name and type. Orders that share the name but not the type are separate
    # groups, so the helpers below never touch them: an oca.cancel fill or cancel
    # leaves same-name oca.none, oca.reduce and strategy.exit orders alone, and an
    # oca.reduce fill (an exit leg included) leaves same-name oca.cancel orders.

    def _cancel_oca_group(self, oca_name: str, executed_order: Order):
        """Cancel all orders of the oca.cancel group except the executed one"""
        # Cancel entry orders in the same OCA group
        for order in list(self.entry_orders.values()):
            if (order.oca_name == oca_name and order.oca_type == _oca.cancel
                    and order != executed_order):
                self._remove_order(order)

        # Cancel exit orders in the same OCA group (consumed tombstones are
        # retired — they keep their reservation until the entry fully closes)
        for order in list(self.exit_orders.values()):
            if (order.oca_name == oca_name and order.oca_type == _oca.cancel
                    and order != executed_order and not order.consumed):
                self._remove_order(order)

    def _reduce_oca_group(self, oca_name: str, filled_size: PyneFloat, executed_order: Order):
        """Reduce the size of all orders of the oca.reduce group except the executed one.

        A reduced order moves behind everything already resting, as one re-issued with
        a new quantity does (see :meth:`~SimPosition._add_order`). MEASURED on
        CAPITALCOM:EURUSD 30m: orders A (2) and B (1) on one level, A issued first; once
        a 0.5 stop or limit order of A's group has filled, B fills before A's 1.5.

        STOPS that trigger at the instant of the fill keep their quantity, limits are
        reduced as usual: two ``strategy.exit`` legs of 1 and 2 with one ``oca_name``
        close 1 and 2 on a shared stop level, 1 and 1 on a shared limit level, and 2
        then 1 close 2 and 1 against 2 and nothing (same feed, 2980 stop and 3116 limit
        events, bar-open gaps included; ``strategy.order`` the same, 2748 and 2641).

        The reduction takes nothing off the slice an exit call holds, also when it leaves
        the call no order: MEASURED on the same feed, exits X (3000), Y (3000) and Z (the
        rest) of an entry of 10000 in one group: once X has filled, Z issued again closes
        4000 and Y issued again 3000, in either order (138 of 138 cycles each).
        """
        reduction = abs(filled_size)

        # Reduce entry orders
        for order in list(self.entry_orders.values()):
            if (order.oca_name == oca_name and order.oca_type == _oca.reduce
                    and order is not executed_order
                    and not order.cancelled and id(order) not in self._stops_waiting):
                new_size = abs(order.size) - reduction
                if new_size <= 0:
                    # Mark order as cancelled if size would be 0 or negative
                    self._remove_order(order)
                else:
                    # Keep original sign
                    order.size = new_size * order.sign
                    self._act_counter += 1
                    order.act_seq = order.stop_seq = order.trail_seq = self._act_counter
                    # A default-sized entry re-resolves its quantity at the
                    # fill, so the reduction is also kept to come off that.
                    if order.deferred_qty:
                        order.oca_reduced += reduction

        # Reduce exit orders (skip consumed tombstones: a leg that fired its
        # slice is retired and keeps its reservation until the entry closes)
        for order in list(self.exit_orders.values()):
            if (order.oca_name == oca_name and order.oca_type == _oca.reduce
                    and order is not executed_order
                    and not order.cancelled and not order.consumed
                    and id(order) not in self._stops_waiting):
                new_size = abs(order.size) - reduction
                if new_size <= 0:
                    if order.entry_seq is None:
                        self._remove_order(order)
                    else:
                        self._idle_leg(order, order.reserved_size)
                else:
                    order.size = new_size * order.sign
                    self._requeue_leg(order)

    def _rebind_exit(self, exit_order: Order, entry_seq: int | None) -> None:
        """Move an exit leg to another binding, re-keying it in every book it sits in.

        The market book fills in insertion order, so a leg queued there keeps its
        place under the new key.
        """
        self.exit_orders.pop(_exit_order_key(exit_order), None)
        market_key = _market_order_key(exit_order) if exit_order.is_market_order else None
        exit_order.entry_seq = entry_seq
        self.exit_orders[_exit_order_key(exit_order)] = exit_order
        if market_key is not None and market_key in self.market_orders:
            rekeyed = _market_order_key(exit_order)
            queued = [(rekeyed if key == market_key else key, order)
                      for key, order in self.market_orders.items()]
            self.market_orders.clear()
            self.market_orders.update(queued)

    def _bind_entry(self, entry_id: str | None, size: PyneFloat,
                    entry_price: PyneFloat) -> None:
        """Open a binding for a just-filled entry and give it its exit legs.

        :param entry_id: Id the entry is held under
        :param size: Signed quantity the fill opened
        :param entry_price: The fill price
        """
        self._entry_seq += 1
        binding = _EntryBinding(self._entry_seq, entry_id, size, entry_price, self._fill_counter)
        self._entry_book.append(binding)
        if _entry_flip is not None:
            _entry_flip.filled(entry_id, binding.seq, self._fill_counter)
        if entry_id is not None and (self.exit_orders or self._open_exits or self._idle_exits):
            self._cover_entry(binding)
        if self.entry_listener is not None:
            self.entry_listener(binding)

    def _cover_entry(self, binding: '_EntryBinding') -> None:
        """Give a new entry the legs of the live ``strategy.exit`` calls that cover it.

        A leg issued while the entry order was still pending carries no ``entry_seq``
        yet; it belongs to the fill that order just produced and is re-keyed onto the
        new binding. Every other call that covers the entry issues a leg here.

        A ``strategy.exit`` order stands on its ``from_entry`` id, not on the one
        entry that was open when the script issued it: an entry filling LATER
        gets its own leg off the same call, priced from its OWN fill, and the
        script never re-states anything. MEASURED on TradingView
        (CAPITALCOM:EURUSD 60m, probe ``pyr2``): long 1 at 1.03349, one
        ``strategy.exit("X", "E", trail_points=1000)`` five bars later, long 3
        the next day -- TV fills two trailing exits, 1 at 1.04349 and 3 at
        1.05276, each exactly 1000 ticks above its own entry price. A call whose
        leg is already spent spawns nothing (probe ``pyr3``: the same add placed
        after the exit had filled and flattened the position stayed open to the
        end of the data), which falls out of :meth:`~SimPosition._drop_binding`
        retiring the legs with their binding.

        A call WITHOUT ``from_entry`` covers every entry that fills while it lives,
        whatever its id and side, also one ordered after the call, and also once legs
        of the call have fired. It ends when the position is flat (see
        :meth:`~SimPosition._end_open_exits`); before the first entry it waits, also
        when the order it was issued for is cancelled or rejected. MEASURED on
        CAPITALCOM:EURUSD 30m, 2026-12-29, on over 30 probe variants (``qty``,
        ``qty_percent``, tick distances, a trail, several calls, adds of the same and
        of another id, market and stop entries).

        The calls with a ``from_entry`` are served first and the others after them, each
        kind in the order the calls were first issued, and the entry's legs keep that
        order from here on. Each call takes its quantity off what the ones before it
        left of the entry's ACTUAL size, whatever its order was issued for, and the legs
        queue in that order too. MEASURED on CAPITALCOM:EURUSD 30m, 2026-12-30, 138
        cycles per variant: X (4000), Y with ``from_entry`` (3000) and Z (the rest),
        issued in that order beside the pending entry of 10000, close Y 3000, X 4000 and
        Z 3000 on one level; a pending order of 6000 or 15000 that fills as 10000 gives
        the same legs; a call that waited since an earlier entry order was cancelled is
        served before one issued on the entry's own bar.
        """
        entry_id = binding.entry_id
        waiting: dict[str | None, Order] = {}
        named: dict[str | None, tuple[int, tuple]] = {}
        for call in (*self.exit_orders.values(), *self._idle_exits.values()):
            if call.order_id != entry_id or not call.issue_args:
                continue
            if call.entry_seq is None:
                assert isinstance(call, Order)
                waiting[call.exit_id] = call
                if not call.named_entry:
                    continue
            elif not call.named_entry or call.spawn_spent:
                continue
            else:
                # A leg locked into the batch of a reversal outlives its entry; it covers
                # no add, and the position the reversal opened under the same id gets no
                # leg before the script's next call (CAPITALCOM:EURUSD 30m, 2026-12-29).
                held = self._binding(call.entry_seq)
                if held is None or held.sign != binding.sign:
                    continue
            first = named.get(call.exit_id)
            if first is None or call.call_no < first[0]:
                named[call.exit_id] = call.call_no, call.issue_args
        calls = [(exit_id, args, True) for exit_id, (_, args)
                 in sorted(named.items(), key=lambda item: item[1][0])]
        calls.extend((exit_id, args, False) for exit_id, args in self._open_exits.items()
                     if exit_id not in named)
        for exit_id, args, is_named in calls:
            leg = waiting.get(exit_id)
            if leg is not None:
                self._hand_over_leg(leg, binding)
                continue
            _exit_leg(self, exit_id or "", entry_id or "", binding.seq, binding.sign,
                      binding.init_size, *args, named=is_named, at_fill=True)
            key = _exit_key(exit_id, entry_id, binding.seq)
            leg = self.exit_orders.get(key)
            if is_named and exit_id in named:
                (leg if leg is not None else self._idle_exits[key]).call_no = named[exit_id][0]
            if leg is not None:
                leg.from_entry_na = not is_named
                if leg.trail_price is not None or leg.trail_points_ticks is not None:
                    self._spawned_trail_legs.append(leg)

    def _hand_over_leg(self, leg: Order, binding: '_EntryBinding') -> None:
        """Bind a leg issued for a pending entry order to the entry that order opened.

        The leg comes to life with this fill: it takes its activation slot here (a batch
        it shares with an order placed while it was still waiting runs that order first)
        and its quantity off the actual fill. The order it was issued for may have been
        of another size, and a price-based reversal opens more than its own quantity when
        part of its frozen flip finds nothing left to close (an exit leg of the old
        position got there first). MEASURED on TradingView (BINANCE:BTCUSDT 30m, probe
        8): long 1 + long 2, a stop leg on the second long and a reversing short stop of
        2 on ONE level -- the leg closes 2, the short closes 1 and opens 4, and its
        pending-bound no-qty leg then closes all 4.
        """
        self._rebind_exit(leg, binding.seq)
        self._call_rank += 1
        leg.call_rank = self._call_rank
        leg.bar_index = int(lib.bar_index)
        self._act_counter += 1
        leg.act_seq = leg.stop_seq = leg.trail_seq = leg.base_seq = self._act_counter
        share = _exit_share(leg.issue_args[0], leg.issue_args[1], binding.init_size,
                            self._left_for_call(binding.seq, leg.call_rank, binding.bound))
        leg.reserved_size = share
        leg.sign = -binding.sign
        leg.size = share * leg.sign
        if share <= 0.0:
            self._idle_leg(leg, 0.0)

    def _left_for_call(self, entry_seq: int | None, rank: int, held: float) -> float:
        """What the calls before a ``strategy.exit`` call leave it of an entry.

        :param entry_seq: The entry the call covers
        :param rank: Place of the call among the calls on the entry
        :param held: Quantity the entry still holds
        :return: The quantity left, never negative
        """
        for order in self.exit_orders.values():
            if (order.entry_seq == entry_seq and order.call_rank < rank
                    and order.issue_args and not order.consumed):
                held -= order.reserved_size
        if self._idle_exits:
            for idle in self._idle_exits.values():
                if idle.entry_seq == entry_seq and idle.call_rank < rank:
                    held -= idle.reserved_size
        return max(held, 0.0)

    def _deal_exit_legs(self, entry_seq: int | None, anew: bool = False) -> None:
        """Deal what an entry still holds out to the ``strategy.exit`` calls covering it.

        The calls are served in the order of their :attr:`~Order.call_rank`: each takes
        its ``qty``, its ``qty_percent`` of the entry's ORIGINAL size, or, stating
        neither, everything the ones before it left. A leg that has filled takes no part:
        its quantity is gone from the entry. The entry is dealt anew whenever its
        quantity or one of the calls changes: a partial close, a margin call, a
        ``strategy.order``, an exit issued with another quantity or cancelled. A leg
        whose slice changes gets the whole new slice and moves behind everything resting,
        as a re-issue with a new quantity does (see :meth:`~SimPosition._add_order`), an
        unchanged one is left alone with what an OCA fill took off it, and a call left
        with nothing keeps its place and comes back when quantity frees up.

        MEASURED on CAPITALCOM:EURUSD 30m, 2026-12-30, an entry of 10000 in 130 probe
        variants of 88 to 138 cycles each, every cycle reproduced. With X (4000) issued
        before Y (the rest): X issued again with 7000 cuts Y to 3000 and with 2000 grows
        it to 8000, though the script never issues Y again; 3000 or 5000 sold by
        ``strategy.order`` or ``strategy.close`` come off Y; X with 9000 after Y has
        closed 3000 gets the 7000 left. With X (the rest) first, Y gets no order until X
        is cancelled or issued with a smaller quantity. A leg of 6000 an OCA fill cut to
        3000 closes 5000 once the entry holds only that.

        A close that walks the book is felt on the bar it happens: How to use Leverage
        and Margin in PineScript (CAPITALCOM:EURUSD 30m, 2025-01-29 07:00 UTC) -- a
        margin call at the bar's high cuts 668.4 off the oldest short, whose take-profit
        leg fills later on the same bar for the 780952.5 left. A leg locked into the
        running batch keeps its batch-start quantity (see
        :meth:`~SimPosition._commit_leg`): the reduction comes from inside the batch, too
        late to shrink it. On one level the cut leg fills last: long 3 + long 1.5 under
        one id and 0.5 shed off the first, the 1.5 leg goes first and the 2.5 left of the
        other after it (CAPITALCOM:EURUSD 30m).

        A call whose order was withdrawn gets it back here, a trailing one with the stop
        it has followed since.

        :param entry_seq: The entry to deal out; one that is not open is ignored
        :param anew: A fill cut the entry: every leg queues behind everything resting, in
                     the order of the calls, the unchanged ones too
        """
        binding = self._binding(entry_seq)
        if binding is None:
            return
        calls: list[Order | _IdleExit] = [
            order for order in self.exit_orders.values()
            if order.entry_seq == entry_seq and order.issue_args and not order.consumed]
        if self._idle_exits:
            calls.extend(idle for idle in self._idle_exits.values() if idle.entry_seq == entry_seq)
        if len(calls) > 1:
            calls.sort(key=lambda call_: call_.call_rank)
        left = binding.bound
        for call in calls:
            args = call.issue_args
            share = _exit_share(args[0], args[1], binding.init_size, left)
            left = max(left - share, 0.0)
            if share == call.reserved_size and not (isinstance(call, _IdleExit) and call.withdrawn):
                if anew and not isinstance(call, _IdleExit) and not call.gap_committed:
                    self._requeue_leg(call)
                continue
            if isinstance(call, _IdleExit):
                if share <= 0.0:
                    call.reserved_size = 0.0
                    continue
                kept = call.trail
                if kept is not None:
                    key = _exit_order_key(kept)
                    del self._idle_exits[key]
                    kept.cancelled = False
                    kept.reserved_size = share
                    kept.size = math.copysign(share, kept.size)
                    self.exit_orders[key] = kept
                    self.orderbook.add_order(kept)
                    self._requeue_leg(kept)
                    continue
                _exit_leg(self, call.exit_id or "", call.order_id or "", entry_seq, binding.sign,
                          binding.init_size, *args, named=call.named_entry)
                leg = self.exit_orders.get(_exit_key(call.exit_id, call.order_id, entry_seq))
                if leg is not None:
                    leg.spawn_spent = call.spawn_spent
                    leg.call_no = call.call_no
            elif call.gap_committed:
                continue
            elif share <= 0.0:
                self._idle_leg(call, 0.0)
            else:
                call.reserved_size = share
                if abs(call.size) != share:
                    call.size = math.copysign(share, call.size)
                    self._requeue_leg(call)

    def _idle_leg(self, leg: Order, reserved: float, withdrawn: bool = False) -> None:
        """Take the order of a ``strategy.exit`` call off its entry and keep the call live.

        :param leg: The bound exit leg to remove
        :param reserved: The slice of the entry the call goes on holding
        :param withdrawn: The call keeps its slice and only its order is gone, until the
                          entry is dealt again (see :meth:`~SimPosition._drop_untouched_legs`)
        """
        self._remove_order(leg)
        idle = _IdleExit(leg.exit_id, leg.order_id, leg.entry_seq, leg.named_entry, leg.call_rank,
                         reserved, leg.issue_args, leg.spawn_spent, withdrawn, leg.call_no)
        if withdrawn and leg.trail_price is not None:
            idle.trail = leg
        self._idle_exits[_exit_order_key(leg)] = idle

    def _return_moved_trails(self, price: float, raw: float, node: int) -> list[Order]:
        """Bring back the withdrawn trailing legs whose trail arms or moves at this price.

        A trailing leg whose order was withdrawn goes on following the price, and the
        moment its trail arms or its stop moves it has an order again, in the place it
        held among the trails. MEASURED on CAPITALCOM:EURUSD 30m, 2026-12-30: with the
        legs of an older entry withdrawn, a later low that arms the trail closes that
        entry first and the newer entries after it, all on the one moved stop, and a
        fixed-level leg withdrawn with it stays out until the script's next exit call.

        :param price: The price the walk stands at
        :param raw: The same price before tick rounding
        :param node: The node of the bar walk it belongs to
        :return: The legs that are back in the book
        """
        back: list[Order] = []
        for key, idle in list(self._idle_exits.items()):
            leg = idle.trail
            if leg is None or leg.trail_price is None:
                continue
            shift = self._trail_shifts(leg)[0][node]
            stop = leg.trail_stop if leg.trail_triggered else None
            moved = self._trail_stop_at(leg, price + shift, raw + shift, stop is not None)
            if moved is None or (stop is not None and (
                    (moved <= stop) if leg.sign < 0 else (moved >= stop))):
                continue
            del self._idle_exits[key]
            leg.cancelled = False
            self.exit_orders[key] = leg
            self.orderbook.add_order(leg)
            back.append(leg)
        return back

    def _end_open_exits(self) -> None:
        """End the ``strategy.exit`` calls without ``from_entry``: the position is flat.

        Their legs for entries that have not filled yet go with them. MEASURED on
        CAPITALCOM:EURUSD 30m, 2026-12-29: once the call's own leg, a ``from_entry``
        exit of another call, a ``strategy.order`` or ``close_all`` has taken the
        position to flat, an entry filling later has no exit until the script issues
        the call again, whether its order was pending at the call or not. An entry
        filling at the very instant the position went flat, on the bar open or on one
        price level, is still covered.
        """
        if not self._open_exits:
            return
        for exit_order in list(self.exit_orders.values()):
            if (exit_order.entry_seq is None and exit_order.book_seq is None
                    and not exit_order.named_entry
                    and exit_order.exit_id in self._open_exits):
                self._remove_order(exit_order)
        self._open_exits.clear()

    def _binding(self, seq: int | None) -> '_EntryBinding | None':
        """The live binding with this sequence number, or None once it is spent."""
        if seq is None:
            return None
        for binding in self._entry_book:
            if binding.seq == seq:
                return binding
        return None

    def _bound_init_qty(self, entry_id: str | None) -> float:
        """Original quantity of every live binding of an entry id."""
        return sum(b.init_size for b in self._entry_book if b.entry_id == entry_id)

    def _has_bound(self, entry_id: str | None) -> bool:
        """True while any binding of this entry id still holds quantity."""
        for binding in self._entry_book:
            if binding.entry_id == entry_id:
                return True
        return False

    def _drop_binding(self, binding: '_EntryBinding') -> None:
        """Retire a spent binding and cancel the exit legs that were bound to it.

        The ``strategy.exit`` calls naming the entry's id are spent with it: issued again,
        they count as new calls for the entries that fill later (see
        :meth:`~SimPosition._cover_entry`).
        """
        try:
            self._entry_book.remove(binding)
        except ValueError:
            return
        for exit_order in list(self.exit_orders.values()):
            if exit_order.order_id == binding.entry_id:
                exit_order.spawn_spent = True
            if exit_order.gap_committed or exit_order.settled or exit_order.cancelled:
                continue
            if (exit_order.entry_seq == binding.seq
                    or (exit_order.entry_seq is None
                        and exit_order.order_id == binding.entry_id
                        and not self._has_bound(binding.entry_id))):
                self._remove_order(exit_order)
        for key, idle in list(self._idle_exits.items()):
            if idle.order_id == binding.entry_id:
                idle.spawn_spent = True
            if idle.entry_seq == binding.seq:
                del self._idle_exits[key]

    def _reduce_binding(self, binding: '_EntryBinding', qty: float) -> float:
        """Take up to ``qty`` off one binding; return what it could not absorb."""
        take = min(binding.bound, qty)
        binding.bound -= take
        if _size_round(binding.bound) <= 0.0:
            self._drop_binding(binding)
        return qty - take

    def _settle_entry_book(self, order: Order, qty: float) -> None:
        """Settle a closing fill against the entries it was bound to.

        A sticky ``strategy.exit`` leg is bound to ONE fill and settles exactly
        that one. An id-bound ``strategy.close`` settles that id's entries
        oldest-first. Everything unbound (``close_all``, a reversal, a margin
        call, ``strategy.order``) walks the whole book oldest-first, mirroring the
        trade rows. Only when a binding's quantity is exhausted are its remaining
        exit legs cancelled — a bracket survives its own trade rows being consumed
        FIFO by another entry's close, and conversely dies once its entry's
        quantity is spent even while those rows still sit open under other entries.
        """
        if qty <= 0.0:
            return
        binding = self._binding(order.entry_seq)
        if binding is not None:
            self._reduce_binding(binding, qty)
            return
        bound_id = (order.order_id if order.order_type == _order_type_close
                    and not order.outlived_position else None)
        if order.target_trade is not None:
            bound_id = order.target_trade.entry_id
        bound_before = {b.seq: b.bound for b in self._entry_book}
        for candidate in self._target_first(order):
            if qty <= 0.0:
                break
            if bound_id is not None and candidate.entry_id != bound_id:
                continue
            qty = self._reduce_binding(candidate, qty)
            if candidate in self._entry_book:
                self._deal_exit_legs(candidate.seq, not (order.is_market_order
                                                         and candidate.stated > order.placed_rank))
        # A ``strategy.close`` of part of an id withdraws the exit orders of the entries
        # it did not reach, as a margin call does (see _fill_margin_call and
        # _drop_untouched_legs for what brings them back). Legs of other ids
        # stay. MEASURED on CAPITALCOM:EURUSD 30m, two or three entries of one id with
        # their legs on one level: long 1 + long 4 less 0.5, 1 or 10%, long 3 + long 1.5
        # less 0.5 or 1 and long 1 + 2 + 3 less 1.5 keep only the leg of the entry the
        # close stopped in; long 1 + long 4 less 1.2 keeps the second entry's leg.
        if order.book_seq is not None and bound_id is not None and order.target_trade is None:
            self._drop_untouched_legs(bound_before, bound_id, order.placed_rank)

    def _target_first(self, order: Order) -> list['_EntryBinding']:
        """The entry book in settling order for a close: oldest first, except that
        the binding of the one trade the close was aimed at (``Order.target_trade``)
        comes first.

        Pyramided entries share an id, so walking that id oldest-first debits the
        wrong binding when the close cut a younger trade; the next resting no-qty
        leg is then capped off the wrong entry. MEASURED on the wild `Turtle Trader
        Strategy` (BINANCE:BTCUSDT 30m, 2025-01-09 14:00): an ANY margin call cuts
        0.00032 off the pyramid add filled on that bar, and TradingView then
        closes the older add's 0.00057 in one row.
        """
        book = list(self._entry_book)
        trade = order.target_trade
        if trade is None:
            return book
        for i, binding in enumerate(book):
            if binding.fill_seq == trade.entry_fill_seq and binding.entry_id == trade.entry_id:
                if i:
                    book.insert(0, book.pop(i))
                break
        return book

    def _requeue_leg(self, leg: Order) -> None:
        """Move a cut exit leg behind everything resting (see :meth:`_deal_exit_legs`).

        A trailing leg whose stop the running leg of the bar moves stays where it is: the
        trails walk each leg ahead of the price levels, and the price is still to move the
        stop from here, which queues it anew. MEASURED on CAPITALCOM:EURUSD 30m, a sell
        limit that cuts the first of two armed trailing exits: that one still fills first
        on 1632 of 1632 cycles where the bar moves the stops, and second on 68 of 68 where
        an earlier bar had been higher.
        """
        if (self._walk_price is not None
                and leg.trail_moved == (int(lib.bar_index), self._walk_node)):
            return
        self._act_counter += 1
        leg.act_seq = leg.stop_seq = leg.trail_seq = self._act_counter

    def _queue_moved_trails(self, orders: list[Order], node: int) -> None:
        """Move the trailing legs whose stop one stretch of the path moved behind all others.

        They keep the order they were placed in, whatever cut one of them had taken before.
        MEASURED on CAPITALCOM:EURUSD 30m: of two trailing exits on one stop the first
        placed fills first, also where a sell order cut it before the trails armed or moved
        (13 of 13 variants), and an exit with a fixed stop placed after a trailing one fills
        before it once the trail has moved onto that stop (48 of 48 cycles).

        :param orders: The trailing legs just walked
        :param node: The node of the bar walk they were walked to
        """
        here = int(lib.bar_index), node
        moved = [order for order in orders if order.trail_moved == here]
        if len(moved) > 1:
            moved.sort(key=lambda order_: order_.base_seq)
        for order in moved:
            self._act_counter += 1
            order.trail_seq = self._act_counter

    def _fill_order(self, order: Order, price: PyneFloat,
                    counts_as_filled_order: bool = True):
        """
        Fill an order (actually)

        :param order: The order to fill
        :param price: The price to fill at
        :param counts_as_filled_order: Whether this fill increments the
                                       ``max_intraday_filled_orders`` counter.
                                       ``False`` for the open half of a
                                       position-reversing order, whose close
                                       half already counted it once — TV treats
                                       a reversal as a single filled order.
        """
        # Every booked fill sits on the symbol's tick grid (see _tick_snap): the
        # trigger price computed by the intrabar walk is the level, the price the
        # broker records is that level snapped to a tick.
        price = _tick_snap(price)

        # Close orders cannot fill when no position exists -- except a leg locked
        # into a simultaneous-trigger batch, which opens what it could not close
        # under its own exit id (see _commit_leg).
        if (order.order_type == _order_type_close and self.size == 0.0
                and not (order.gap_committed and order.exit_id is not None)):
            return

        self._fill_counter += 1
        self._last_fill_price = price
        self._path_node = self._walk_node

        # Save the original order size before any modifications
        filled_size = abs(order.size)

        # The fill of a MARKET order leaves its group alone. MEASURED on
        # CAPITALCOM:EURUSD 30m: strategy.order and strategy.entry market orders sharing
        # an oca.cancel or oca.reduce group with a resting stop, limit or strategy.exit
        # leg cancel and reduce nothing, on the bar the resting order was issued as well
        # as a bar later; the same order stated with a stop or limit does both, also
        # where the bar open gaps through its level (``is_market_order`` is set there).
        oca_type = (order.oca_type if order.oca_name and not (
            order.limit is None and order.stop is None and order.trail_price is None) else None)
        # A closing fill reduces its group before the exit legs are cut to what their
        # entries still hold, so a leg both would shrink shrinks once. MEASURED on
        # CAPITALCOM:EURUSD 30m, a sell order of 1 in the group of the exit that closes
        # an entry of 4: 3 are left for the exit, 1261 of 1261 cycles with a stop, 926 of
        # 926 and 1700 of 1700 with a trailing exit.
        group_reduced = (oca_type == _oca.reduce and self.size != 0.0
                         and order.sign != self.sign)
        if group_reduced and order.oca_name:
            self._reduce_oca_group(order.oca_name, filled_size, order)

        script = lib._script
        commission_type = script.commission_type
        commission_value = script.commission_value
        # TradingView books ONE commission per order, rounded once — not one per
        # closed leg. Measured on Acrypto - Weighted Strategy (BINANCE:BTCUSDT 30m,
        # currency.USD): its 2025-01-02 17:00 reversal charges
        # round10(0.02058 * 97229.76 * rate * 0.00075) = 1.497574781, where the two
        # separately rounded legs give 1.4975747813 and put netprofit 3e-10 off for
        # the rest of the run. The pool accumulates the leg quantities and books the
        # DIFFERENCE between the rounded running total and what was booked already,
        # so a single-leg order is bit-identical to rounding it on its own. A
        # reversal executes as two fills here but is one TradingView order, so its
        # pool is created at the split and shared by both legs.
        comm_booking = order.comm_booking
        if comm_booking is None:
            comm_booking = [Decimal(0), 0.0, [], 0.0]
        # Account-currency value of a 1.0-point move on 1 contract: the futures point
        # value scaled by this bar's symbol-to-account rate. Every money amount below
        # rides it, so each is booked at the rate of the bar it is booked on.
        pv = _account_point_value()

        new_closed_trades = []
        closed_trade_size = 0.0

        # Close order - if it is an exit order or a normal order
        if self.size and order.sign != self.sign:
            delete = False

            # Check list of open trades.
            # close_entries_rule='ANY': an entry-bound close consumes only its
            # own entry's trades. FIFO (TV default): a closing fill consumes
            # open trades oldest-first regardless of the from_entry binding —
            # the binding only sizes the order and gates its activation.
            close_any = (order.order_type == _order_type_close and order.order_id is not None
                         and not order.outlived_position
                         and script.close_entries_rule == 'ANY')
            target_trade = order.target_trade
            new_open_trades = []
            for trade in self.open_trades:
                if (order.size != 0.0 and (not close_any or trade.entry_id == order.order_id)
                        and (target_trade is None or trade is target_trade)):
                    delete = True

                    size = order.size if abs(order.size) <= abs(trade.size) else -trade.size
                    pnl = -size * (price - trade.entry_price) * pv

                    # Copy and modify actual trade, because it can be partially filled
                    closed_trade = copy(trade)

                    size_ratio = 1 + size / closed_trade.size
                    # The closed part takes its share of the entry fee on the cash
                    # grid, and the open remainder keeps the decimal difference (see
                    # _commission_share).
                    closed_trade.commission = _commission_share(
                        trade.commission, abs(size), abs(trade.size))
                    trade.commission = _cash_sub(trade.commission, closed_trade.commission)
                    if closed_trade.size != -size:
                        # Modify drawdown and runup
                        trade.max_drawdown *= size_ratio
                        trade.max_runup *= size_ratio
                        closed_trade.max_drawdown *= (1 - size_ratio)
                        closed_trade.max_runup *= (1 - size_ratio)

                    closed_trade.size = -size
                    closed_trade.exit_id = order.exit_id if order.exit_id is not None else order.order_id
                    closed_trade.exit_bar_index = int(lib.bar_index)
                    closed_trade.exit_time = lib._time
                    closed_trade.exit_price = price
                    closed_trade.profit = pnl

                    # Add to closed trade
                    new_closed_trades.append(closed_trade)
                    self.closed_trades.append(closed_trade)
                    self.closed_trades_count += 1

                    closed_trade.exit_comment = _fill_comment(order) or ''

                    # Commission summ
                    self.open_commission -= closed_trade.commission

                    # cash_per_order is a flat fee per order: defer realization
                    # until the order is removed so it can be split across all
                    # closed trades it actually filled (see delete block below).
                    # The entry leg's own fee, before the exit leg is added on
                    # top — the profit percent divides by it (see below).
                    entry_commission = closed_trade.commission

                    if commission_type == _commission.cash_per_order:
                        closed_trade_size += abs(size)
                    else:
                        # Calculate exit commission based on commission type
                        if commission_type == _commission.percent:
                            commission = _book_commission(comm_booking, abs(size), price,
                                                          commission_value, True)
                        else:
                            # cash_per_contract: size-proportional, charged per leg
                            commission = _book_commission(comm_booking, abs(size), price,
                                                          commission_value, False)

                        # TV takes the two commission legs off the gross P&L ONE
                        # AT A TIME; folding them into a single sum first lands a
                        # few ULP away once the two legs convert at different
                        # account rates. Measured on the wild "Built-in Kelly
                        # ratio" (currency=USD on BINANCE:BTCUSDT 30m, trade #1
                        # entered 2025-01-01 and closed 2025-01-03, so the legs
                        # carry different daily USDT/USD rates): TV's plotted
                        # grossprofit is 240.37221009390822, which is exactly
                        # ``gross - entry_comm - exit_comm``, while
                        # ``gross - (entry_comm + exit_comm)`` gives
                        # ...825. Trades whose legs share one rate agree either
                        # way, which is why this only surfaces on a converted
                        # account.
                        closed_trade.profit -= closed_trade.commission
                        closed_trade.commission += commission
                        closed_trade.profit -= commission

                    # Profit percent — both profit and the entry cost are in USD.
                    # TradingView divides by the trade's TOTAL ENTRY COST: the
                    # position value PLUS the fee paid to open it, not the bare
                    # position value. Measured on BINANCE:BTCUSDT 30m against
                    # closedtrades.profit_percent in all three commission modes,
                    # bit-exact in each: percent 0.05% (1 BTC entered at
                    # 93761.90000000001 reports 0.03838998826686757, which is
                    # 36.01317999999651 / (93761.90000000001 + 46.88095)),
                    # cash_per_contract 7.5 (denominator +7.5) and
                    # cash_per_order 25 (denominator +25, the whole flat entry
                    # fee). Dividing by the bare value overstates every percent
                    # by the fee ratio — 5e-4 relative at 0.05% commission.
                    entry_cost = abs(closed_trade.size) * closed_trade.entry_price * pv + entry_commission
                    try:
                        # Use closed_trade.profit which includes commission, not pnl which doesn't
                        profit_ratio = closed_trade.profit / entry_cost
                    except ZeroDivisionError:
                        profit_ratio = 0.0
                    closed_trade.profit_percent = profit_ratio * 100.0

                    # Modify sizes
                    self.size = _size_add(self.size, size)
                    # Handle too small sizes because of floating point inaccuracy and rounding
                    position_flat = _size_round(self.size) == 0.0
                    if position_flat:
                        size -= self.size
                        self.size = 0.0
                        self._mc_ghosts.clear()
                    self.sign = 0.0 if self.size == 0.0 else 1.0 if self.size > 0.0 else -1.0
                    # Keep the residual open-trade size on the unit grid with
                    # the position: a snapped position with a dirty trade
                    # residue would leave ±1e-18 dust open after the final close
                    # and export a ghost 0-qty trade.
                    trade.size = _size_add(trade.size, size)
                    if position_flat:
                        # `size` already absorbed the position residual above, so the
                        # trade that flattened the position is fully closed. Snap off
                        # float epsilon so it is removed from open_trades instead of
                        # lingering as a ~0-size ghost trade — a stale leg would force
                        # avg_price to NA and poison equity (and every subsequent
                        # percent-of-equity sizing) on later bars.
                        trade.size = 0.0
                    # The unfilled remainder feeds the next FIFO leg's closed-trade
                    # size, so it must stay on the long lot ledger like the
                    # position itself (see ``_size_add``).
                    order.size = _size_add(order.size, -size)

                    # Gross P/L and counters. Every commission mode classifies
                    # win/loss on the after-fee profit: cash_per_order fees are
                    # only apportioned in the delete block below, so its trades
                    # are classified there once their final profit is known.
                    if commission_type != _commission.cash_per_order:
                        self.sum_profit_ratio += profit_ratio
                        if closed_trade.profit == 0.0:
                            self.eventrades += 1
                        elif closed_trade.profit > 0.0:
                            self.wintrades += 1
                            self.grossprofit += closed_trade.profit
                            self.sum_win_profit_ratio += profit_ratio
                        else:
                            self.losstrades += 1
                            self.grossloss -= closed_trade.profit
                            self.sum_loss_profit_ratio += profit_ratio
                        # TV's trade list reports the ledger netprofit at the exit
                        # instant as the cumulative profit, so the entry commission of
                        # every trade still open at that moment is in it, while an
                        # entry this same fill opens afterwards (a reversal) is not.
                        # Measured on the wild (IK) Grid Script (pyramiding 14, 0.1%
                        # commission, currency USD on BINANCE:DOGEUSDT 30m): after every
                        # one of its 68 closes, TV's cumulative equals the closed-profit
                        # sum minus the converted entry commission of each trade still
                        # open, back to the plain sum whenever the position is flat.
                        closed_trade.cum_profit = self.netprofit

                    # Average entry price
                    self._recalc_avg_price()
                    if self.size:
                        # Unrealized P&L
                        self.openprofit = self.size * (_tick_snap(self.c) - self.avg_price) * pv
                    else:
                        # If position has just closed
                        self.openprofit = 0.0

                    # Exit equity
                    closed_trade.exit_equity = self.equity

                    # Remove from open trades if it is fully filled
                    if trade.size == 0.0:
                        continue

                new_open_trades.append(trade)

            self.open_trades = new_open_trades

            # Settle the closed quantity against the binding book, which the FIFO
            # trade rows above have no say over (see _settle_entry_book).
            closed_qty = filled_size - abs(order.size)
            if closed_qty > 0.0:
                self._settle_entry_book(order, closed_qty)

            if new_closed_trades and self.size == 0.0:
                self._end_open_exits()

            if delete:
                # A partial-exit leg that fired its whole slice while its entry's
                # bound quantity is still open becomes a tombstone: kept in
                # exit_orders (so its reservation still counts against sibling
                # "rest" legs and a per-bar strategy.exit() re-call cannot
                # resurrect it) and only pulled from the order books. It is purged
                # when the entry's bound quantity is exhausted (_drop_binding).
                # Left in the market book, it would re-fill every later bar: a
                # zero-size fill that still counts as one, re-running a
                # calc_on_order_fills body at the open of a bar with no real fill.
                if (order.order_type == _order_type_close and order.order_id is not None
                        and _size_round(order.size) == 0.0 and not order.outlived_position
                        and (self._binding(order.entry_seq) is not None
                             if order.entry_seq is not None
                             else self._bound_qty(order.order_id) > 0.0)):
                    order.consumed = True
                    if order.is_market_order:
                        self.market_orders.pop(_market_order_key(order), None)
                    self.orderbook.remove_order(order)
                else:
                    self._remove_order(order)

                if commission_type == _commission.cash_per_order:
                    # This leg's share of the order's single flat fee: a reversal
                    # is one TradingView order, so its closing leg only carries
                    # the part proportional to the quantity it closed.
                    leg_commission = _book_flat_commission(comm_booking, closed_trade_size,
                                                           commission_value)
                    for trade in new_closed_trades:
                        commission = (leg_commission * abs(trade.size)) / closed_trade_size
                        entry_commission = trade.commission
                        trade.commission += commission
                        # The percent/cash_per_contract path subtracts the trade's
                        # total commission (entry leg carried on the open trade +
                        # exit leg) from its profit before profit_percent is
                        # computed; the deferred cash_per_order split must do the
                        # same, otherwise the trade list reports raw P&L while
                        # netprofit already includes the fees.
                        trade.profit -= trade.commission
                        # Same total-entry-cost denominator as the fill-loop path
                        # above; for a flat per-order fee the entry leg carries
                        # the whole 25 of a 25-per-order setting.
                        entry_cost = abs(trade.size) * trade.entry_price * pv + entry_commission
                        try:
                            profit_ratio = trade.profit / entry_cost
                        except ZeroDivisionError:
                            profit_ratio = 0.0
                        trade.profit_percent = profit_ratio * 100.0
                        # Deferred Gross P/L and counters (skipped in the fill
                        # loop above): classify on the after-fee profit, exactly
                        # like the percent/cash_per_contract path does.
                        self.sum_profit_ratio += profit_ratio
                        if trade.profit == 0.0:
                            self.eventrades += 1
                        elif trade.profit > 0.0:
                            self.wintrades += 1
                            self.grossprofit += trade.profit
                            self.sum_win_profit_ratio += profit_ratio
                        else:
                            self.losstrades += 1
                            self.grossloss -= trade.profit
                            self.sum_loss_profit_ratio += profit_ratio
                        # The ledger netprofit at the exit instant, as in the fill loop.
                        trade.cum_profit = self.netprofit

            self.new_closed_trades.extend(new_closed_trades)
            for closed_trade in new_closed_trades:
                self._closed_trade_stats.add(closed_trade)

            # close_all overshoot: when a margin call reduced position, close_all
            # captures original size and overshoots → create opposite position.
            # The leftover must be a real lot: a reversal's closing leg ends on a
            # sub-lot float residue (the position is snapped to the grid before it
            # can be absorbed into the last fill), and opening that as a trade
            # leaves a ~1e-18 ghost holding a pyramiding slot the next entry needs.
            if (order.order_id is None and _size_round(order.size) != 0.0 and
                    order.order_type == _order_type_close):
                entry_id = order.exit_id
                overshoot_trade = Trade(
                    size=order.size,
                    entry_id=entry_id, entry_bar_index=int(lib.bar_index),
                    entry_time=lib._time, entry_price=price,
                    commission=0.0, entry_comment=_fill_comment(order),
                    entry_equity=self.equity, entry_fill_node=self._walk_node,
                    entry_fill_seq=self._fill_counter
                )
                self.open_trades.append(overshoot_trade)
                self._bind_entry(entry_id, overshoot_trade.size, price)
                self.size = _size_add(self.size, overshoot_trade.size)
                self.sign = 1.0 if self.size > 0.0 else -1.0 if self.size < 0.0 else 0.0
                if self.size > self.max_contracts_held_long:
                    self.max_contracts_held_long = self.size
                elif -self.size > self.max_contracts_held_short:
                    self.max_contracts_held_short = -self.size
                self._recalc_avg_price()
                self.openprofit = self.size * (_tick_snap(self.c) - self.avg_price) * pv
                # The flip's opening leg re-anchors the run-up at the realized
                # equity: the position was flat the instant before it filled.
                entry_mark = float(lib._script.initial_capital) + self.netprofit
                if entry_mark < self.min_equity:
                    self.min_equity = entry_mark

        # New trade. A gap-committed leg opens under its own exit id only while it
        # still has size: opening a zero-size leg would leave a 0-size ghost trade
        # holding a pyramiding slot — and divide by zero the next time a closing
        # fill walks it.
        elif (order.order_type != _order_type_close
              or (order.gap_committed and _size_round(order.size) != 0.0)):
            # Calculate commission
            if commission_value:
                if commission_type == _commission.cash_per_order:
                    commission = _book_flat_commission(comm_booking, abs(order.size),
                                                       commission_value)
                elif commission_type == _commission.percent:
                    commission = _book_commission(comm_booking, abs(order.size), price,
                                                  commission_value, True)
                elif commission_type == _commission.cash_per_contract:
                    commission = _book_commission(comm_booking, abs(order.size), price,
                                                  commission_value, False)
                else:
                    raise _InvalidOptionError(
                        option='commission_type',
                        why=f"`{commission_type}` is not a `strategy.commission` value")
            else:
                commission = 0.0

            before_equity = self.equity

            # Realize commission: the entry fee sits in open_commission until the
            # trade closes, and the derived netprofit subtracts it from there.
            self.open_commission += commission

            # Low-water mark behind ``strategy.max_runup``: the equity AT the
            # fill -- the position already held, marked at the fill price, with
            # this entry's fee already taken. Measured on BINANCE:BTCUSDT 30m: a
            # second long leg added at 94802.99 on top of one leg from 94711.84
            # anchors the run-up at 994705.330255, the 91.15 the first leg was
            # ahead by, and not at the realized equity below it.
            entry_mark = float(lib._script.initial_capital) + self.netprofit
            if self.size:
                open_mark = self.size * (price - self.avg_price) * pv
                if open_mark > 0.0:
                    entry_mark += open_mark
            if entry_mark < self.min_equity:
                self.min_equity = entry_mark

            # A close_all overshoot and a gap-committed exit leg that outlived
            # the position it was bound to both open under their own exit id.
            entry_id = (order.exit_id
                        if order.order_type == _order_type_close or order.order_id is None
                        else order.order_id)

            trade = Trade(
                size=order.size,
                entry_id=entry_id, entry_bar_index=int(lib.bar_index),
                entry_time=lib._time, entry_price=price,
                commission=commission, entry_comment=_fill_comment(order),
                entry_equity=before_equity, entry_fill_node=self._walk_node,
                entry_fill_seq=self._fill_counter
            )

            self.open_trades.append(trade)
            self._bind_entry(entry_id, order.size, price)
            self.size = _size_add(self.size, trade.size)
            self.sign = 0.0 if self.size == 0.0 else 1.0 if self.size > 0.0 else -1.0
            # ``max_contracts_held_*`` peaks on the POSITION, not on a single
            # trade: measured on BINANCE:BTCUSDT 30m with pyramiding 3, two long
            # legs of 1 and 2 report 3 (not 2) and two short legs of 4 and 3
            # report 7 (not 4), on all 28837 bars. Only a fill can raise it, so
            # the reduce path never needs to look.
            if self.size > self.max_contracts_held_long:
                self.max_contracts_held_long = self.size
            elif -self.size > self.max_contracts_held_short:
                self.max_contracts_held_short = -self.size

            # Average entry price (see _recalc_avg_price). Measured on
            # BINANCE:BTCUSDT 30m (pyramiding 3, 22720 in-position bars): an
            # incremental re-weighting of the previous average -- algebraically
            # the same -- only reproduces the 13440 single-leg bars.
            self._recalc_avg_price()
            # Unrealized P&L
            self.openprofit = self.size * (_tick_snap(self.c) - self.avg_price) * pv

            # Remove order
            self._remove_order(order)

        # If position has just closed
        if not self.open_trades:
            # Reset position variables. ``open_commission`` is NOT one of them:
            # TradingView never clears that accumulator, so what the share
            # roundings of the closed trades left in it (see _commission_share)
            # stays in the published grossloss and netprofit for the rest of the
            # run. Measured on the wild "Acrypto - Weighted Strategy"
            # (currency=USD on BINANCE:BTCUSDT 30m, 666 trades): with the
            # accumulator kept, grossprofit, grossloss and netprofit reproduce on
            # 33679 of 33679 bars; cleared here, grossloss runs 3e-11 short from
            # the 2025-10-21 close on, and folded into grossloss first, 965 bars
            # land one ULP off (the sum rounds differently on near-ties).
            self.avg_price = na_float
            self.openprofit = 0.0
            self._entry_book.clear()
            self._idle_exits.clear()

            # Cancel all exit orders when position is closed (TradingView behavior)
            # Skip exits that have a pending entry (needed during position flips)
            exit_orders_to_remove = list(self.exit_orders.values())
            for exit_order in exit_orders_to_remove:
                if exit_order.order_id in self.entry_orders or (
                        exit_order.entry_seq is None and exit_order.named_entry):
                    continue
                # A leg already committed to this bar-open gap batch survives the
                # flat moment between a reversal's two legs (see gap_committed).
                if exit_order.gap_committed or exit_order.settled:
                    continue
                self._remove_order(exit_order)

        # Count this fill toward strategy.risk.max_intraday_filled_orders.
        # TradingView counts every filled order (entry, exit, normal) toward the
        # limit, but a position-reversing order is a SINGLE filled order even
        # though the sim executes it as a close followed by an open — the open
        # half passes counts_as_filled_order=False so the reversal counts once.
        if counts_as_filled_order:
            self.risk_intraday_filled_orders += 1

        # Handle OCA groups after order execution
        # This is done here to avoid code duplication in fill_order().
        if oca_type and order.oca_name and not group_reduced:
            if oca_type == _oca.cancel:
                self._cancel_oca_group(order.oca_name, order)
            elif oca_type == _oca.reduce:
                # Use the saved original filled_size from the beginning of this method
                self._reduce_oca_group(order.oca_name, filled_size, order)

    def fill_order(self, order: Order, price: float) -> bool:
        """
        Fill an order

        A fill that closes trades is the moment ``strategy.risk.max_drawdown`` is
        judged (see :meth:`_check_drawdown_at_fill`).

        :param order: The order to fill
        :param price: The price to fill at, on the bid side of the bar
        :return: True if the side of the position has changed
        """
        if self.risk_max_drawdown_value is None:
            return self._fill_strategy_order(order, price)
        closed_before = len(self.new_closed_trades)
        flipped = self._fill_strategy_order(order, price)
        if len(self.new_closed_trades) > closed_before:
            self._check_drawdown_at_fill()
        return flipped

    def _fill_strategy_order(self, order: Order, price: float) -> bool:
        """
        Fill an order of the script, applying the pre-fill risk gates

        :param order: The order to fill
        :param price: The price to fill at, on the bid side of the bar
        :return: True if the side of the position has changed
        """
        price += self._buy_spread(order)
        close_only = False
        # Apply risk management only to entry orders, not normal orders from strategy.order()
        if order.order_type == _order_type_entry or order.order_type == _order_type_normal:
            # A default-sized order settles its quantity at the actual fill
            # price, except a limit that was already past the close when
            # placed: the open stepped away from it and it fills later at its
            # level, but it is sized at the placement close. TV-verified
            # (NASDAQ:TSLA 15min, 2026-12-05) on every such fill of the probe.
            if order.deferred_qty:
                if order.triggered_stop is not None:
                    sizing_price = _stop_limit_sizing_price(order, price)
                elif (order.stop is None and order.budget_price is not None
                        and order.budget_price != order.limit):
                    sizing_price = order.budget_price
                else:
                    sizing_price = price
                self._resolve_deferred_qty(order, sizing_price)
                if order.size == 0.0:
                    self._remove_order(order)
                    return False
            # Pre-fill risk gates — shared with BrokerPosition pre-submit so
            # the same policy applies regardless of execution mode.
            if self._is_intraday_filled_cap_reached():
                self._remove_order(order)
                return False
            if not order.settled and not self._admit_exposure(
                    order, price, self.size, None, self._bar_start_size, self._bar_start_equity):
                self._remove_order(order)
                return False

        # If position direction is about to change, we split it into two separate orders
        # This is necessary to create a new average entry price
        # Note: The flip quantity is already calculated in entry() for entry orders
        # A reversal order carries the old position as its flip component, so what
        # is left after the closing leg is the entry quantity itself -- an exact lot
        # multiple. Deriving it by subtraction loses an ULP (-0.01616 + 0.03206 =
        # 0.015899999999999997), and `strategy.close(qty = position_size/100*rate)`
        # decimal-floors that one lot low for the whole TP cascade that follows.
        # The tolerant floor returns the exact lot value, so this is a re-derivation,
        # not a correction.
        new_size = _size_round(self.size + order.size)
        new_sign = 0.0 if new_size == 0.0 else 1.0 if new_size > 0.0 else -1.0
        if self.size != 0.0 and new_sign != self.sign and new_size != 0.0:
            # Exit orders never reverse the position direction, only entry orders open
            # or reverse: an exit larger than what an earlier fill of its bar left
            # closes just the rest. TV opens the overshoot of a close whose position a
            # margin call cut at the close of the bar that placed it; that is a
            # TradingView bug and is not copied.
            if order.order_type == _order_type_close or close_only:
                if order.gap_committed and order.exit_id is not None:
                    # A leg locked into a simultaneous-trigger batch runs its
                    # batch-start quantity out (see _commit_leg): the closing
                    # part settles its binding under the exit id, and the rest
                    # opens under that id. One TradingView order, one commission.
                    order.comm_booking = [Decimal(0), 0.0, [], abs(order.size)]
                    order.size = -self.size
                    self._fill_order(order, price)
                    order.size = new_size
                    self._fill_order(order, price, counts_as_filled_order=False)
                    order.comm_booking = None
                    return True
                # Limit the exit order size to just close the position
                order.size = -self.size
                self._fill_order(order, price)
                return False

            # Check if new direction is allowed by risk management
            # According to Pine Script docs: "long exit trades will be made instead of reverse trades"
            new_direction_sign = 1.0 if new_size > 0.0 else -1.0
            direction_allowed = order.settled or self._is_direction_allowed(new_direction_sign)

            # Both legs are one TradingView order, so they share one commission
            # booking and its single rounding (see _book_commission). The whole
            # order quantity goes in too: a flat cash_per_order fee is size
            # independent, so its closing leg can only size its share against it.
            # When risk management suppresses the opening leg the order executes
            # as a plain close, so the closing quantity is the whole order and it
            # carries the entire flat fee.
            order_qty = _size_add(abs(self.size), abs(new_size) if direction_allowed else 0.0)
            order.comm_booking = [Decimal(0), 0.0, [], order_qty]

            # Create a copy for closing existing position
            order1 = copy(order)
            order1.order_type = _order_type_close
            order1.size = -self.size
            # Set order_id to None so it will close any open trades
            order1.order_id = None
            # The exit_id will be the order_id of the original order
            order1.exit_id = order.order_id
            # Fill the closing order first
            self._fill_order(order1, price)

            if not direction_allowed:
                # Direction not allowed - convert entry to exit only
                # Don't open new position in restricted direction
                self._remove_order(order)
                return False

            # Modify the original order to open a position in the new direction
            order.size = new_size
            # Fill the entry order. The close half above already counted this
            # reversal toward the intraday filled-orders cap, so the open half
            # must not count it a second time.
            self._fill_order(order, price, counts_as_filled_order=False)
            order.comm_booking = None
            # A reversal that hits the cap is flattened too — same as the
            # non-flip path. Without this the cap-close never fires for a
            # position-reversing strategy, the common TradingView idiom.
            if self._is_intraday_filled_cap_reached() and self.size != 0.0:
                self._close_position_at_intraday_cap(order, price)
            return True

        # If position direction is not about to change, we can fill the order directly
        else:
            self._fill_order(order, price)

            # After filling, close the position if this fill hit the intraday cap
            # (TradingView flattens for the rest of the day; the counter blocks
            # new entries until it resets next day).
            if self._is_intraday_filled_cap_reached() and self.size != 0.0:
                self._close_position_at_intraday_cap(order, price)

            return False

    def _admit_exposure(self, order: Order, price: float, held: float, equity: float | None,
                        start_size: float, start_equity: float) -> bool:
        """Apply the risk rules, and the margin rule of ``strategy.order``, to an order.

        A ``strategy.order`` knows no pyramiding limit, but it is margined
        like any other order: TV rejects it whole when the position it would
        leave behind cannot be margined -- from flat, stacked on a position,
        and as a net flip alike, with no closing leg carried out (unlike a
        ``strategy.entry`` reversal). MEASURED (BINANCE:BTCUSDT 30m, 512
        cycles each): a 5x-equity buy from flat never fills, a 0.7x buy on
        a 0.5x long never fills, a 1.2x sell against a 0.5x long flips to
        0.7x short every time while a 1.6x sell leaves the long untouched,
        market and limit alike. An order that only reduces is not judged.
        Nor is one that fits against the bar-start position: a stop sell
        filling right after a same-bar exit flattened a 0.99x long fills at
        1.02x and 1.8x of equity (246/246 each) and the margin call trims
        it, while 2.5x never fills (275/275), nor 1.8x from a flat bar start
        (MEASURED, BINANCE:BTCUSDT 30m, 2026-10-02, mc8 probes).

        :param order: The entry or ``strategy.order`` order; ``max_position_size`` trims it
        :param price: Its fill price
        :param held: The signed position it meets
        :param equity: The equity it is margined against; the current one by default
        :param start_size: The signed position at the bar start
        :param start_equity: The equity at the bar start
        :return: False when the order must not fill
        """
        adjusted = self._adjust_for_max_position_size(float(order.size), order.sign, held)
        if adjusted is None:
            return False
        order.size = adjusted
        if held == 0.0 and not self._is_direction_allowed(order.sign):
            return False
        return (order.order_type != _order_type_normal
                or not self._order_opens_exposure(order, held)
                or not self._entry_exceeds_margin_after_fill(order, price, held, equity)
                or (held != start_size and not self._entry_exceeds_margin_after_fill(
                    order, price, base_size=start_size, base_equity=start_equity)))

    def _max_drawdown_reference(self) -> float:
        """Peak equity for ``max_drawdown``: the realized (closed-equity) high-water mark.

        TradingView's ``strategy.risk.max_drawdown`` measures the drop from the
        largest value among the initial capital and the equity recorded at each
        closed trade — a *realized* peak that open-position paper profit never
        lifts. ``max_realized_equity`` tracks exactly that; before the first bar
        priming it, the initial capital is the reference.
        """
        initial = float(lib._script.initial_capital)
        if self.max_realized_equity == -float("inf"):
            return initial
        return max(initial, float(self.max_realized_equity))

    def _is_max_drawdown_breached(self, equity: float | None = None) -> bool:
        """Sim ``max_drawdown`` breach test: realized-peak reference, mark-to-market drop.

        The drawdown is ``realized_peak - mark_to_market_equity`` — the numerator
        includes the open position's floating loss, but the peak is realized-only
        (see :meth:`_max_drawdown_reference`), and it already holds what the fills
        of this bar realized so far. Enforcement is gated on close fills in
        :meth:`_check_drawdown_at_fill`. Measured against TV on ``BINANCE:BTCUSDT``
        30m: a single long carried to a 50% floating drawdown never halts (no close
        order), while the same position force-closes the instant any reducing
        order fills while the drop is past the threshold.

        :param equity: Mark-to-market equity to test; defaults to the current
            equity. A fill passes the equity marked at its own price.
        """
        if self.risk_max_drawdown_value is None:
            return False
        peak = max(self._max_drawdown_reference(),
                   float(lib._script.initial_capital) + self.netprofit)
        if self.risk_max_drawdown_type == percent_of_equity:
            threshold = peak * self.risk_max_drawdown_value * 0.01
        else:
            threshold = float(self.risk_max_drawdown_value)
        drawdown = peak - float(self.equity if equity is None else equity)
        return drawdown >= threshold > 0.0

    def _equity_at(self, price: float) -> float:
        """Equity with the open position marked at ``price``.

        :param price: Price to mark the open position to.
        :return: Initial capital plus net profit plus the open profit at ``price``.
        """
        if not self.open_trades:
            return lib._script.initial_capital + self.netprofit
        # Account-currency value of a 1.0-point move on 1 contract — same
        # identity latch the margin-call checkpoint uses.
        pv = (syminfo.pointvalue if _conv_identity_script is lib._script
              else _account_point_value())
        open_profit = (price - self.avg_price) * abs(self.size) * pv
        if self.sign < 0:
            open_profit = -open_profit
        return lib._script.initial_capital + self.netprofit + open_profit

    def _check_drawdown_at_fill(self) -> None:
        """Judge ``strategy.risk.max_drawdown`` at a strategy fill that closed trades.

        MEASURED on TradingView (CAPITALCOM:EURUSD 60m, 2026-12-03 probes, a 50000
        unit long, no commission): the rule is judged the moment a closing fill
        books, with the equity marked at that FILL price, and the forced close is a
        market order that executes at the next node of the bar's assumed path — the
        node the fill's leg runs to:

        - A 2500-unit limit exit at 1.11805 on the low -> high leg of a bar
          (O 1.11711, L 1.11705, H 1.11901, C 1.11868) fired a 50 cash limit on a
          55.00 drop and closed the rest at the high 1.11901. Marked at the high
          (9.40) or at the close (25.08) the drop would not have fired it.
        - A 2500-unit limit exit at 1.10149 on an open -> high leg did not fire on
          its 40.00 drop, though the bar close marked the account 55.20 down.
        - A limit exit filling at 1.08878 on an open -> high leg closed the rest
          at the high 1.08915, neither at its own price nor at the open or close.
        - A market close filling at the bar open closes the rest at the open (wild
          `RSI-VWAP Indicator %`, BINANCE:BTCUSDT 30m, 2025-11-19 04:00).

        The halt itself is carried out by :meth:`_apply_drawdown_halt`, at the
        node the walk reaches next.
        """
        if self.risk_halt_trading or self._dd_halt_price is not None:
            return
        if not self._is_max_drawdown_breached(self._equity_at(self._last_fill_price)):
            return
        self._dd_halt_price = self.c if self._spread_at_close else self._path_price(self._walk_node)

    def _apply_drawdown_halt(self) -> bool:
        """Carry out the ``max_drawdown`` halt a fill triggered, at its node's price.

        :return: True when a halt was carried out.
        """
        price = self._dd_halt_price
        if price is None:
            return False
        self._dd_halt_price = None
        self._trigger_risk_halt("Max drawdown reached", price)
        return True

    def _trigger_risk_halt(self, reason: str, price: float, *,
                           until_day_end: bool = False) -> None:
        """Cancel pending orders, close any open position at ``price``, halt trading.

        ``reason`` is embedded in the synthetic close order's comment so the
        backtest log identifies which ``strategy.risk.*`` rule fired. Once
        :attr:`~PositionBase.risk_halt_trading` is set, ``strategy.entry`` / ``strategy.order``
        early-return, ``process_orders`` short-circuits, and the strategy stays
        flat.

        :param reason: Rule name embedded in the synthetic close's comment.
        :param price: Fill price of the synthetic close.
        :param until_day_end: Stamp the halt with the current trading day so
            :meth:`~PositionBase._release_intraday_halt` lifts it at the next rollover —
            ``max_intraday_loss`` blocks the rest of the day, not the run.
        """
        self.entry_orders.clear()
        self.exit_orders.clear()
        self.orderbook.clear()
        self._idle_exits.clear()
        if self.size != 0.0:
            close_order = Order(
                None, -self.size,
                exit_id='Risk management close',
                order_type=_order_type_close,
                comment=f"Close Position ({reason})",
            )
            self._fill_order(close_order, price + self._buy_spread(close_order))
        self.risk_halt_trading = True
        self.risk_halt_day = self.risk_last_trading_day if until_day_end else -1

    def _close_position_at_intraday_cap(self, order: Order, price: float) -> None:
        """Flatten the position when ``max_intraday_filled_orders`` is reached.

        TradingView closes the open position the moment the daily filled-orders
        cap is hit, tagging the exit ``Close Position (Max number of filled
        orders in one day)``. Unlike :meth:`_trigger_risk_halt` this does NOT
        set :attr:`~PositionBase.risk_halt_trading`: the cap is a per-day limit, and the
        intraday counter (already at the cap) blocks any further entry fills
        until it resets at the next day rollover, so trading resumes by itself
        the following day. The forced close is not itself a strategy order, so
        it does not count toward the cap.

        The exit price mirrors TradingView's broker emulation. When the
        cap-triggering fill is a market/stop *entry* that fired intra-bar — past
        the bar open on the favorable side (a long stop above the open, a short
        stop below it) — TV traces the bar path to that extreme and closes there
        (bar high for a long, bar low for a short), not at the entry trigger
        price. Fills that landed at the open (gaps, plain market entries) and
        non-entry fills close at the triggering fill price.
        """
        self.entry_orders.clear()
        self.exit_orders.clear()
        self.orderbook.clear()
        self._idle_exits.clear()
        if self.size != 0.0:
            # ``self.h`` / ``self.l`` are the full current-bar extremes; the ``h`` / ``l``
            # arguments threaded through :meth:`fill_order` are truncated to the stop
            # trigger as the intra-bar path is walked, so they cannot stand in for the
            # bar's reached extreme here.
            cap_close_price = price
            if order.order_type == _order_type_entry or order.order_type == _order_type_normal:
                if self.size > 0.0 and price > self.o:
                    cap_close_price = self.h
                elif self.size < 0.0 and price < self.o:
                    cap_close_price = self.l
            close_order = Order(
                None, -self.size,
                exit_id='Risk management close',
                order_type=_order_type_close,
                comment="Close Position (Max number of filled orders in one day)",
            )
            self._fill_order(close_order, cap_close_price + self._buy_spread(close_order),
                             counts_as_filled_order=False)

    def _enforce_post_bar_risk(self) -> None:
        """Run the post-bar ``strategy.risk.*`` checks that depend on bar-end P&L.

        ``max_intraday_filled_orders`` is enforced inline in :meth:`fill_order`
        because it is fill-count driven, and ``max_drawdown`` is judged at the
        closing fills (:meth:`_check_drawdown_at_fill`); a drawdown halt still
        pending here is carried out first. ``max_intraday_loss`` is judged at the nodes of
        the walk and at the close, after the script (:meth:`_check_intraday_loss`).
        ``max_cons_loss_days`` needs the realised equity of the day and therefore runs
        after :meth:`_finalize_bar_pnl`. The first triggered rule wins: a halt closes all
        positions and clears pending orders.
        """
        if self.risk_halt_trading:
            return
        # ``max_drawdown`` is judged at the fills themselves (see
        # ``_check_drawdown_at_fill``); a halt one of them triggered is carried out
        # by the walk, this only catches a pass that has no walk after the fill.
        if self._apply_drawdown_halt():
            return
        # The bar is over: the synthetic close uses the bar-close price.
        if self._is_max_cons_loss_days_breached():
            self._trigger_risk_halt("Max consecutive loss days reached", self.c)

    def _check_already_filled(self, order: Order) -> Literal['stop', 'limit'] | None:
        """
        Check if a stop or limit order would be immediately fillable due to a gap.
        This is called during process_orders when we have the current bar's OHLC values.

        When there's a gap, orders that would normally wait for price movement
        should execute immediately at the open price.

        :param order: The order to check
        :return: The leg the gap triggered, or None if the order stays pending
        """
        ref = self._market_fill_price
        # Check stop orders with gaps
        if order.stop is not None:
            # Long stop order (size > 0): triggers if open gaps above stop level
            # Short stop order (size < 0): triggers if open gaps below stop level
            trigger = self._stop_trigger(order)
            if (ref >= trigger) if order.size > 0 else (ref <= trigger):
                if order.stop_limit is not None:
                    return 'limit' if self._trigger_stop_limit(order, ref) else None
                return 'stop'

        # Check limit orders with gaps
        if order.limit is not None:
            trigger = self._limit_trigger(order)
            # Long limit order (size > 0): triggers if open gaps below limit level
            if order.size > 0 and ref <= trigger:
                return 'limit'
            # Short limit order (size < 0): triggers if open gaps above limit level
            if order.size < 0 and ref >= trigger:
                return 'limit'

        return None

    def _trail_gapped(self, order: Order) -> bool:
        """True if the bar opens at or beyond the stop an armed trailing leg carries."""
        stop = order.trail_stop
        if stop is None or self._coof_cursor > 0 or self._exit_awaits_entry(order):
            return False
        price = self.o + self._trail_shifts(order)[0][0]
        return price <= stop if order.size < 0 else price >= stop

    def _trigger_stop_limit(self, order: Order, price: float) -> bool:
        """Trigger the stop of a stop-limit order: from here on it is a plain limit order.

        MEASURED (BINANCE:BTCUSDT 30m, 2026-10-02, probe sl1): ``strategy.entry``
        and ``strategy.order`` with both ``stop`` and ``limit`` place ONE
        stop-limit order, not two independent legs. A buy with its stop already
        passed and the limit below the market waits for the limit (fills there ten
        bars later, not at the next open); a buy with stop < limit above the
        market, never reached, never fills; a short and a ``strategy.order`` buy
        whose limit is marketable when the stop is hit fill at the stop.

        :param order: The stop-limit order whose stop the price reached
        :param price: The price the stop triggered at (its level, or a gapping open)
        :return: True if the limit is marketable at ``price``, so the order fills there
        """
        limit = order.stop_limit
        assert limit is not None
        self.orderbook.remove_order(order)
        order.triggered_stop = order.stop
        order.stop = None
        order.limit = limit
        order.stop_limit = None
        self.orderbook.add_order(order)
        trigger = self._limit_trigger(order)
        if (trigger >= price) if order.size > 0 else (trigger <= price):
            return True
        self._triggered_stop_limits.append(order)
        return False

    def _walk_triggered_stop_limits(self, start: float, end: float) -> None:
        """Walk the stretch from the first extreme back to the open for triggered stop-limits.

        The level walks are anchored at the bar open (see
        :meth:`_walk_activated_brackets`), so a stop-limit the first leg triggered
        with its limit between the open and that extreme would otherwise skip the
        way back. MEASURED (BINANCE:BTCUSDT 30m, 2026-10-02, probe sl2,
        2025-05-12 13:30, an open -> high -> low -> close bar): a buy stop-limit
        triggers at its stop on the way up and fills at its limit -- above the
        open -- on the descent that follows.

        :param start: The extreme the first leg reached
        :param end: The bar open, where the anchored second-leg walk takes over
        """
        falling = start > end
        hits: list[tuple[float, Order]] = []
        for o in self._triggered_stop_limits:
            if o.cancelled or o.limit is None or (o.size > 0) != falling:
                continue
            trigger = self._limit_trigger(o)
            # A verified limit reached right at the open is reached on the way
            # back, at its level: the walk from the open would take it for a gap.
            if self._limit_pass(o):
                reached = (end <= trigger <= start) if falling else (start <= trigger <= end)
            else:
                reached = (end < trigger <= start) if falling else (start <= trigger < end)
            if reached:
                hits.append((trigger, o))
        self._triggered_stop_limits.clear()
        # Chronological: the level nearest the extreme the stretch starts at.
        hits.sort(key=lambda h: h[0], reverse=falling)
        for trigger, order in hits:
            if order.cancelled:
                continue
            order.filled_by_type = 'profit'
            self.fill_order(order, self._limit_level(order))
            activated: list[Order] = []
            self._resolve_filled_entry_exits()
            self._activate_brackets_on_fill(self._entry_seq, activated)
            if activated:
                self._walk_activated_brackets(activated, trigger, end)

    def _commit_leg(self, leg: Order) -> None:
        """Lock an exit leg into the simultaneous-trigger batch that is starting.

        The leg fills with the quantity it had when the batch started, whatever
        the batch's earlier fills do to its binding: TradingView sizes an exit
        leg off its entry's remaining quantity (a partial ``strategy.close`` of
        the entry shrinks the leg, probe 10), but a close from INSIDE the batch
        comes too late to shrink it. So the size is capped to the binding here,
        once, and :meth:`fill_order` then lets a committed leg run that size out
        past flat, opening the remainder under its own exit id. MEASURED on the
        wild `PercentX Trend Follower [Trendoscope]` reference (BINANCE:BTCUSDT
        30m, 2025-01-13 00:30): a long stop entry of 0.10612 placed BEFORE the
        leg closes that much of the short 0.21532, and the leg then closes the
        remaining 0.1092 and opens long 0.10612 under `ExitShort`.
        """
        leg.gap_committed = True
        binding = self._binding(leg.entry_seq)
        cap = binding.bound if binding is not None else abs(self.size)
        if abs(leg.size) > cap:
            leg.size = math.copysign(cap, leg.size)

    def _fill_ahead_of_stops(self, order: Order, fill: _Callable[[], object],
                             stops: list[Order], outlasting: set[int]) -> None:
        """Fill a market order without touching the triggered stop legs stated after it.

        The orders of a bar take effect in the order the script stated them, so such a
        leg is there only once the market order has filled: it is neither cut nor
        dropped with its entry, and closes what is left of the position when its own
        turn comes (see :meth:`~SimPosition._lock_stops`). A leg last stated before the
        market order is cut as usual, and one that merely repeats a resting leg loses
        its place to the cut all the same. MEASURED on CAPITALCOM:EURUSD 30m,
        2026-12-29: a market ``strategy.order`` or ``strategy.close`` before or after
        the ``strategy.exit`` stops of two entries, triggered at the next open or at the
        closing pass, 28 variants of 2204 to 2444 cycles; the repeated legs 7 of 7
        cycles in each of 6 variants.

        :param order: The market order about to fill
        :param fill: Fills it
        :param stops: The exit legs a stop level triggered at this instant
        :param outlasting: Collects the ids of the legs the fill was kept from touching
        """
        shielded = [leg for leg in stops
                    if leg.issue_seq > order.issue_seq
                    and not leg.cancelled and not leg.gap_committed]
        for leg in shielded:
            leg.gap_committed = True
        fills = self._fill_counter
        fill()
        for leg in shielded:
            leg.gap_committed = False
        if self._fill_counter == fills:
            return
        shielded.sort(key=lambda leg_: leg_.issue_seq)
        for leg in shielded:
            outlasting.add(id(leg))
            if leg.stop_seq < order.issue_seq:
                binding = self._binding(leg.entry_seq)
                if binding is None or abs(leg.size) > _size_round(binding.bound):
                    self._requeue_leg(leg)

    def _lock_stops(self, stops: list[Order], outlasting: set[int]) -> None:
        """Lock the triggered stop legs into the batch once its market orders are done.

        :param stops: The exit legs a stop level triggered at this instant
        :param outlasting: Ids of the legs a market order's fill was kept from touching
        """
        for leg in stops:
            if leg.cancelled:
                continue
            if id(leg) not in outlasting:
                self._commit_leg(leg)
                continue
            left = -leg.sign * self.size
            if left <= 0.0:
                self._remove_order(leg)
                continue
            leg.gap_committed = True
            if abs(leg.size) > left:
                leg.size = math.copysign(left, leg.size)

    def _leg_locked_into_batch(self, order: Order) -> bool:
        """True if this exit leg may be locked into the current level batch.

        Only a leg standing on its OWN live binding qualifies. A sibling issued
        against an entry order that has not filled yet (``entry_seq`` still None)
        shares the ``from_entry`` id with a live binding but protects nothing, and
        arming it would let it open a position of its own once the batch's reversal
        flattens what the OTHER leg was bound to.

        A leg of an exit without ``from_entry`` stands on the entry it was dealt and
        qualifies like a named one. The wild `Two Take Profit Strategy` reference
        (CAPITALCOM:EURUSD 30m), where a half-size `Exit1` leg and a full-size
        `Exit2` share one stop level, keeps its 1229 trades with it.
        """
        if order.order_id is None:
            return False
        return order.entry_seq is not None and self._binding(order.entry_seq) is not None

    def _exit_awaits_entry(self, order: Order) -> bool:
        """True while an exit leg bound to a ``from_entry`` has no open trade to act on.

        TradingView activates a ``strategy.exit`` bracket only after its bound
        entry fills. Until then (entry pending, cancelled or rejected) the leg
        must not trigger: a fill would cancel its sibling OCA legs and count
        toward the filled-order caps even though there is nothing it can close.
        """
        if order.detached:
            return True
        if order.order_type != _order_type_close or order.order_id is None:
            return False
        # A leg locked into the current simultaneous-trigger batch was active when
        # that batch started (the arming point checks it here). A fill from INSIDE
        # the batch — the reversal that just spent its binding — does not deactivate
        # it: TradingView fills it too, opening under its own exit id (see
        # ``Order.gap_committed`` and the level batch in :meth:`_walk_leg`).
        if order.gap_committed:
            return False
        # A leg issued for a pending entry waits for THAT fill, which re-keys it
        # (see _bind_entry); older entries of the id have legs of their own, and one
        # whose entry was cancelled never acts on them. MEASURED on CAPITALCOM:EURUSD
        # 30m: two filled entries and a pending one under one id, the pending one
        # cancelled by an OCA fill -- each filled entry's quantity closes once.
        return order.entry_seq is None or not self._has_bound(order.order_id)

    def _entry_fill_price(self, entry_id: str | None,
                          entry_seq: int | None = None) -> float | None:
        """Fill price the entry an exit leg is bound to was opened at.

        A leg carrying an ``entry_seq`` prices off THAT entry, so two pyramid adds
        sharing a ``from_entry`` id resolve their tick offsets from their own fill
        instead of both from the oldest one. A leg issued against a still-PENDING
        entry order has no price yet: it must wait for THAT order to fill, even when
        an older trade shares the id — pricing it off the older entry freezes the
        level a bar early (``ticks_resolved`` is one-shot) and the bracket then sits
        at the wrong distance for the whole life of the new entry. MEASURED on the
        wild `How to use Leverage and Margin in PineScript` reference
        (BINANCE:BTCUSDT 30m, 2025-01-27 08:00): TV fills `tp_long` at
        `fill + 100 ticks` of the entry that just opened, on the very bar it opened.
        Only a leg with neither a binding nor a pending entry order falls back to
        the first open trade under the id.

        :param entry_id: The ``from_entry`` an exit leg is bound to
        :param entry_seq: The bound entry, when the leg already has one
        :return: The entry price, or None while the entry has no open trade
        """
        binding = self._binding(entry_seq)
        if binding is not None:
            return binding.entry_price
        if entry_seq is None and entry_id is not None and entry_id in self.entry_orders:
            return None
        for trade in self.open_trades:
            if trade.entry_id == entry_id:
                return trade.entry_price
        return None

    def _resolve_tick_exit(self, order: Order, entry_price: float) -> bool:
        """Turn an exit's tick offsets into concrete price levels.

        ``strategy.exit(profit=/loss=/trail_points=)`` states its levels as tick
        distances from the entry price, so they cannot exist before the entry
        fills. Resolving them also indexes the order in ``PriceOrderBook``:
        without a level the order sits in no price bucket at all, and no leg of
        the intrabar walk can ever yield it.

        A tick offset and its absolute counterpart (``profit``/``limit``,
        ``loss``/``stop``, ``trail_points``/``trail_price``) are BOTH live and
        the one the price path reaches first wins. MEASURED (probes ``ep6_C``
        to ``ep6_M``, BINANCE:BTCUSDT 30m, 28915 bars): with the absolute level
        farther out the trades are bit-identical to the same script written
        without it at all, and with the absolute level nearer the exits move
        onto it -- 30/140 for ``limit``, 36/141 for ``stop``, the rest fired
        from the tick offset because the absolute argument evaluated to ``na``
        on the bar whose order was live when the entry filled. Both levels of a
        pair sit on the same side of the entry, so "reached first" is simply the
        lower of the two on the way up and the higher on the way down.

        Pine made this change in v6; a v4/v5 source means the ABSOLUTE level
        alone, and PyneComp writes that meaning out (``converter/semantics.py``)
        rather than the runtime carrying two rules.

        :param order: The exit order carrying the tick offsets
        :param entry_price: Fill price of the entry the exit is bound to
        :return: True when a level was created or moved — False once resolved
        """
        if order.ticks_resolved:
            return False
        order.ticks_resolved = True
        direction = 1.0 if order.size < 0 else -1.0  # Exit order size is negative of position
        changed = False
        # A tick offset that undercuts an absolute level leaves the old, farther
        # level indexed: ``add_order`` only ever adds, so the book is rebuilt.
        moved = False

        # The levels of a flipped entry's exit, reflected through the fill (see _exit_leg)
        if order.mirror_levels is not None:
            mirror_limit, mirror_stop, mirror_trail = order.mirror_levels
            order.mirror_levels = None
            if mirror_limit is not None:
                order.limit = _price_round(2.0 * entry_price - mirror_limit, direction)
                changed = True
            if mirror_stop is not None:
                order.stop = _price_round(2.0 * entry_price - mirror_stop, -direction)
                changed = True
            if mirror_trail is not None:
                order.trail_price = _price_round(2.0 * entry_price - mirror_trail, -direction)
                changed = True

        if (order.profit_ticks is not None or order.loss_ticks is not None
                or order.trail_points_ticks is not None):
            order.issued_levels = (order.limit, order.stop, order.trail_price)

        if order.profit_ticks is not None:
            level = _price_round(
                entry_price + direction * syminfo.mintick * order.profit_ticks, direction)
            if order.limit is None:
                order.limit = level
                changed = True
            elif (level < order.limit) if direction > 0 else (level > order.limit):
                order.limit = level
                changed = moved = True

        if order.loss_ticks is not None:
            level = _price_round(
                entry_price - direction * syminfo.mintick * order.loss_ticks, -direction)
            if order.stop is None:
                order.stop = level
                changed = True
            elif (level > order.stop) if direction > 0 else (level < order.stop):
                order.stop = level
                changed = moved = True

        if order.trail_points_ticks is not None:
            level = _price_round(
                entry_price + direction * syminfo.mintick * order.trail_points_ticks, direction)
            if order.trail_price is None:
                order.trail_price = level
                changed = True
            elif (level < order.trail_price) if direction > 0 else (level > order.trail_price):
                order.trail_price = level
                changed = moved = True

        # Update orderbook only when prices were actually calculated
        if changed:
            if moved:
                self.orderbook.remove_order(order)
            self.orderbook.add_order(order)
        return changed

    def _resolve_filled_entry_exits(self) -> bool:
        """Resolve every tick-based exit whose bound entry already has an open trade.

        :return: True when at least one exit gained a price level it did not have
        """
        if not self.exit_orders:
            return False
        resolved = False
        for order in self.exit_orders.values():
            # A leg of an unfilled entry has no entry price (see _exit_awaits_entry)
            if order.entry_seq is None and order.order_id is not None:
                continue
            entry_price = self._entry_fill_price(order.order_id, order.entry_seq)
            if entry_price is not None and self._resolve_tick_exit(order, entry_price):
                resolved = True
        return resolved

    def _activate_trails_on_fill(self, ohlc: bool, rising: bool,
                                 awaiting: set[Order], next_leg: list[Order]) -> None:
        """Start the trailing legs an entry fill just activated, at the fill price.

        A trailing leg bound to a ``from_entry`` cannot act before that entry
        fills, so the trailing pre-walk in :meth:`_process_limit_stop_orders`
        passes over it. An entry filling INTRABAR activates it partway through
        the bar, and TradingView runs it from there over the rest of the assumed
        path — including the same-bar fill that usually follows.

        :param ohlc: The bar's intra-bar leg order (see :meth:`process_orders`)
        :param rising: True when the entry filled on an open -> high leg
        :param awaiting: Trailing legs still waiting for their entry; one started
            here is dropped, so a later fill of the same entry cannot restart it
        :param next_leg: Collects the legs left pending, for the next leg of the bar
        """
        # A leg this very fill created for a pyramid add (see _cover_entry)
        # never reached the bar's awaiting set, and starts here like any other.
        if self._spawned_trail_legs:
            awaiting.update(self._spawned_trail_legs)
            self._spawned_trail_legs.clear()
        if not awaiting:
            return
        binding = self._binding(self._entry_seq)
        if binding is None:
            return
        entry_price = _snap_to_tick(float(binding.entry_price))
        # With a spread charged, each trail starts at the node of the activating
        # fill, and the leg walk carries on from there after them
        fill_node = self._walk_node if self._spread_nodes is not None else None
        legs = [o for o in awaiting if o.entry_seq == self._entry_seq]
        awaiting.difference_update(legs)
        legs = [o for o in legs if not o.cancelled and o.filled_by_type is None
                and o.trail_price is not None]
        if not legs:
            return
        node = self._walk_node if 0 <= self._walk_node <= 3 else 0
        self._tick_seq = self._entry_seq
        first_tick = entry_price - (self._node_spread() if legs[0].sign < 0 else 0.0)
        self._tick_trails(legs, first_tick, first_tick, node)
        for order in _trail_walk_order(legs, rising=rising):
            if order.cancelled or order.filled_by_type is not None:
                continue
            if fill_node is not None:
                self._walk_node = fill_node
            # An entry on the first leg leaves the rest of it here and the second to the
            # walk of all trails; one on the second leg has the closing leg ahead only
            if self._process_trailing_stop(
                    order, ohlc, start=entry_price, rising=rising,
                    phase=0 if rising == ohlc else None) == _trail_pending:
                next_leg.append(order)
        self._queue_moved_trails(legs, node)
        if fill_node is not None:
            self._walk_node = fill_node

    def _activate_brackets_on_fill(self, entry_id: str | None,
                                   activated: list['Order'] | None) -> None:
        """Start the exit legs an entry fill just bound, at the fill price.

        ``strategy.exit`` re-states its levels every bar, so the leg an intrabar
        entry activates can already sit on the wrong side of the fill price: a
        long's protective stop ABOVE it, a profit limit already in the money.
        TradingView triggers such a leg the moment the entry opens the trade and
        fills it right there, at the entry's own price -- the intrabar form of
        the immediate fill :meth:`process_orders` gives a leg whose entry filled
        at the bar open. MEASURED on the wild `robotrading ZZ-8 fractals`
        reference (BINANCE:BTCUSDT 30m, 10/10 events, e.g. 2025-02-06 20:30):
        the stop entry fills at the fractal high while the exit stop still
        carries the previous bar's higher fractal low, and TV closes the trade
        at the entry price for a pure double-commission loss.

        A leg that survives keeps the rest of the assumed path ahead of it and
        is collected for :meth:`_walk_activated_brackets`.

        :param entry_id: ``from_entry`` id of the entry that just filled
        :param activated: Collects the legs the fill left live
        """
        if not self.exit_orders:
            return
        binding = self._binding(entry_id)
        if binding is None:
            return
        entry_price = _snap_to_tick(float(binding.entry_price))
        first_seq = entry_id
        # The bid at the entry fill: a long's entry paid the spread on top of it
        legs = [(order, entry_price - self._node_spread() if order.size < 0 else entry_price)
                for order in self.exit_orders.values()
                if not (order.is_market_order or order.cancelled
                        or order.filled_by_type is not None
                        or order.entry_seq != entry_id)]
        if activated is None:
            self._fill_triggered_legs(legs, first_seq, stops_only=True)
            return
        activated.extend(order for order in self._fill_triggered_legs(legs, first_seq)
                         if order.stop is not None or order.limit is not None)

    def _fill_triggered_legs(self, legs: list[tuple[Order, float]],
                             first_seq: int, stops_only: bool = False) -> list[Order]:
        """Fill the exit legs whose level the price they start at is already beyond.

        They fill at that price in the order of the bar-open gap batch (see
        :meth:`~SimPosition._process_at_bar_open`): stops first, then limits, each kind
        from the level nearest the price outwards, one level in activation order.
        MEASURED on CAPITALCOM:EURUSD 30m, 2026-12-29, two exits of one entry whose fill
        is beyond both levels, issued in either order: 17720 of 17720 market entries at
        the bar open and 17740 of 17740 stop entries inside the bar.

        A leg with several levels beyond the price fills by its stop, then by its trail,
        then by its limit. A trail the entry's fill price activates starts from that price, so
        with no offset, or one within the slippage the entry paid, its stop is already reached
        and it fills there too, ahead of every farther stop.
        MEASURED on CAPITALCOM:EURUSD 30m, 2026-12-30, 14 variants of 67 to 138 cycles,
        market entries at the bar open and stop entries inside the bar: stop + limit,
        stop + trail and all three fill by the stop, trail + limit by the trail, and a
        trailing exit fills before the stop or the limit of another exit, issued before or
        after it.

        :param legs: Exit legs with the price each starts at
        :param first_seq: The oldest entry this instant opened: the price is the first tick
            the trails of it and of the later ones see
        :return: The legs that price does not trigger
        """
        triggered, waiting = self._triggered_legs(legs, first_seq)
        if stops_only:
            triggered = [hit for hit in triggered if hit[2] != 'limit']
        if not triggered:
            return waiting
        slippage = lib._script.slippage
        self._stops_waiting |= {id(order) for order, _, kind in triggered if kind != 'limit'}
        for order, price, kind in triggered:
            self._stops_waiting.discard(id(order))
            if order.cancelled:
                continue
            if kind != 'limit' and slippage > 0:
                price += syminfo.mintick * slippage * order.sign
            order.filled_by_type = _fill_kinds[kind]
            self.fill_order(order, price)
        return waiting

    def _triggered_legs(self, legs: list[tuple[Order, float]], first_seq: int
                        ) -> tuple[list[tuple[Order, float, _Trigger]], list[Order]]:
        """Split exit legs by whether the price they start at is already beyond a level.

        :param legs: Exit legs with the price each starts at
        :param first_seq: The oldest entry this instant opened
        :return: The triggered legs in filling order, each with its price and the level that
            triggered it, and the legs that wait
        """
        waiting: list[Order] = []
        triggered: list[tuple[tuple[bool, float, float, int], Order, float, _Trigger]] = []
        node = self._walk_node if 0 <= self._walk_node <= 3 else 0
        for order, price in legs:
            limit, stop, trail = order.limit, order.stop, order.trail_price
            if stop is not None and (
                    (order.size > 0 and price >= self._stop_trigger(order))
                    or (order.size < 0 and price <= self._stop_trigger(order))):
                triggered.append(((False, abs(price - stop), stop, order.stop_seq),
                                  order, price, 'stop'))
                continue
            if (trail is not None
                    and order.entry_seq is not None and order.entry_seq >= first_seq):
                shift = self._trail_shifts(order)[0][node]
                fill = self._entry_fill_tick(order)
                start = price if fill is None else fill
                level = self._trail_stop_at(order, start + shift, start + shift, False)
                if level is not None:
                    level -= shift
                    if (price >= level) if order.size > 0 else (price <= level):
                        triggered.append(((False, abs(price - level), level, order.trail_seq),
                                          order, price, 'trailing'))
                        continue
            if limit is not None and (
                    (order.size > 0 and price <= self._limit_trigger(order))
                    or (order.size < 0 and price >= self._limit_trigger(order))):
                triggered.append(((True, abs(price - limit), limit, order.act_seq),
                                  order, price, 'limit'))
                continue
            waiting.append(order)
        triggered.sort(key=lambda t: t[0])
        return [(order, price, kind) for _, order, price, kind in triggered], waiting

    def _walk_activated_brackets(self, activated: list['Order'], start: float,
                                 end: float) -> None:
        """Walk the segment that runs from the first extreme back to the open.

        The level walks are anchored at the bar OPEN in both directions, so the
        stretch between the open and the extreme the first leg reached is only
        ever travelled outward. That is enough for an order resting since the
        previous bar -- a level on the far side of the open gapped through and
        filled at the open before any walk started -- but not for a bracket an
        entry activated mid-bar: its trade exists only from the fill on, and the
        path still carries it back across that stretch. MEASURED on the wild
        `robotrading ZZ-8 fractals` reference (BINANCE:BTCUSDT 30m, 2026-01-16
        15:00): the stop entry fills at 95569.0 on the way to the high, and TV
        closes the trade at the exit stop 95261.43 -- above the bar's open --
        on the descent that follows, not at the next bar.

        :param activated: Legs an entry fill activated on the first leg
        :param start: The extreme the first leg reached
        :param end: The bar open, where the anchored second-leg walk takes over
        """
        falling = start > end
        slippage = lib._script.slippage
        hits: list[tuple[float, Order, Literal['profit', 'loss']]] = []
        for order in activated:
            if order.cancelled or order.filled_by_type is not None:
                continue
            if not self._has_bound(order.order_id):
                continue
            # A falling segment reaches sell stops and buy limits, a rising one
            # buy stops and sell limits -- the sides the anchored walks check.
            hit: tuple[float, Literal['profit', 'loss']] | None = None
            if order.stop is not None and ((order.size < 0) == falling):
                hit = self._stop_trigger(order), 'loss'
            if order.limit is not None and ((order.size > 0) == falling):
                # Both legs stand in the segment: the one the path reaches first
                limit_trigger = self._limit_trigger(order)
                if hit is None or ((limit_trigger > hit[0]) != falling):
                    hit = limit_trigger, 'profit'
            if hit is None:
                continue
            level, leg = hit
            # A verified limit reached right at the open is reached on the way
            # back, at its level: the walk from the open would take it for a gap.
            if leg == 'profit' and self._limit_pass(order):
                reached = (end <= level <= start) if falling else (start <= level <= end)
            else:
                reached = (end < level <= start) if falling else (start <= level < end)
            if reached:
                hits.append((level, order, leg))
        if not hits:
            return
        # Chronological: the level nearest the extreme the segment starts at.
        hits.sort(key=lambda h: h[0], reverse=falling)
        for level, order, leg in hits:
            if order.cancelled or order.filled_by_type is not None:
                continue
            if not self._has_bound(order.order_id):
                continue
            p = level if leg == 'loss' else self._limit_level(order)
            if slippage > 0:
                p += syminfo.mintick * slippage * order.sign
            order.filled_by_type = leg
            self.fill_order(order, p)

    def _walk_levels(self, start: float, end: float,
                     rising: bool) -> _Iterable[tuple[float, list[Order]]]:
        """The book's levels a leg reaches, keyed by the bid-side price that triggers them.

        Without a spread a level triggers at its own price, and this is the
        book's own walk. With one, an order the ask triggers is reached one
        spread below its level (see :meth:`_trigger_shift`), so the levels are
        regrouped by trigger price. An order a fill removed from the book before
        the walk reaches its level is dropped, as the book's own walk drops it.

        :param start: Price the leg starts at
        :param end: The extreme the leg runs to
        :param rising: True for a rising leg
        :return: ``(trigger price, orders)`` pairs in the order the leg reaches them
        """
        book = self.orderbook
        verify_ticks = lib._script.backtest_fill_limits_assumption
        # One tick of slack: the range bounds are float sums, the triggers below
        # are checked exactly
        verify = syminfo.mintick * (verify_ticks + 1) if verify_ticks else 0.0
        if self._spread_nodes is None and not verify:
            if rising:
                return book.iter_levels(min_price=start, max_price=end)
            return book.iter_levels(max_price=start, min_price=end, desc=True)
        low, high = (start, end) if rising else (end, start)
        grouped: dict[float, list[tuple[float, Order]]] = {}
        # A shift only lowers a trigger, by at most the bar's widest spread, so the
        # levels that far above the range can still trigger inside it. A verified
        # limit triggers past its level (see :meth:`_limit_pass`), so the levels
        # up to that far outside the range can trigger inside it too.
        widest = max(self._spread_nodes) if self._spread_nodes is not None else 0.0
        for price, orders in book.iter_levels(min_price=low - verify,
                                              max_price=high + widest + verify):
            for order in orders:
                is_stop = price == order.stop or price == order.trail_hit
                shift = self._trigger_shift(order, is_stop)
                trigger = price - shift
                if shift > 0.0:
                    # The shift is the spread of the node the leg runs to. When the
                    # spread changes along the leg, a level the ask crosses can shift
                    # behind the leg start: it is reached right there.
                    trigger = max(trigger, low) if rising else min(trigger, high)
                if not is_stop:
                    trigger = self._verified(order, trigger)
                if low <= trigger <= high:
                    grouped.setdefault(trigger, []).append((price, order))
        return self._iter_grouped_levels(grouped, rising)

    def _iter_grouped_levels(self, grouped: dict[float, list[tuple[float, Order]]],
                             rising: bool) -> _Iterator[tuple[float, list[Order]]]:
        """Yield the regrouped levels of :meth:`_walk_levels`, still in the book at yield time."""
        book = self.orderbook
        for trigger in sorted(grouped, reverse=not rising):
            orders = [order for price, order in grouped[trigger]
                      if order in book.orders_at_price.get(price, ())]
            if orders:
                yield trigger, orders

    def _walk_leg(self, start: float, leg_end: float, rising: bool, ohlc: bool,
                  trail_awaiting: set[Order], trail_next: list[Order],
                  activated: list[Order]) -> None:
        """Walk one leg of the assumed intrabar path, level by level.

        A tick-based bracket has no price level until its entry fills, so an
        entry filling mid-leg materializes levels the walk in flight can never
        yield: :meth:`PriceOrderBook.iter_levels` snapshots the level list
        before its first yield. When that happens the walk resumes at the level
        it stopped on, so the fresh bracket takes its chronological place among
        the levels still ahead of the price instead of being appended after the
        whole leg — a later entry level between the two would otherwise be
        reached while the bracket's own trade is still open.

        Orders already offered at the resume level are skipped, so each
        (order, level) pair gets exactly one shot per leg, as it does without a
        resume. A bracket stated as an explicit ``limit=`` / ``stop=`` price
        needs none of this: it was indexed before the walk started.

        :param start: Price the leg starts at: the bar open, or the extreme a
            ``calc_on_order_fills`` re-execution stands at
        :param leg_end: The extreme this leg runs to (the bar's high or low)
        :param rising: True for an open -> high leg, False for an open -> low leg
        :param ohlc: The bar's intra-bar leg order (see :meth:`process_orders`)
        :param trail_awaiting: Trailing legs whose entry has not filled yet
        :param trail_next: Collects trailing legs left for the next leg of the bar
        :param activated: Collects the exit legs an entry fill activated here
        """
        self._leg_start = start
        self._trail_span = None
        close_any = lib._script.close_entries_rule == 'ANY'
        resume = start
        # Orders of the resume level already offered before the walk stopped there
        offered: tuple[Order, ...] = ()
        # Ids of the entries the running level filled ahead of other orders: a leg such
        # a fill triggers at once queues behind them. MEASURED on CAPITALCOM:EURUSD 30m
        # (2250/2250 cycles, 2026-12-29): the target of an open entry on the level of a
        # stop entry placed before it fills before the target of the entry just filled.
        late: list[int] = []
        late_price = start
        while True:
            resumed = False
            for price, orders in self._walk_levels(resume, leg_end, rising):
                if late and price != late_price:
                    self._walk_price = late_price
                    if len(late) > 1:
                        for entry_id in late:
                            self._activate_brackets_on_fill(entry_id, None)
                    for entry_id in late:
                        self._activate_brackets_on_fill(entry_id, activated)
                    late.clear()
                self._walk_price = price
                # Everything resting at ONE price triggers at the same instant, so a
                # level is a batch just like the bar-open gap batch: it runs in
                # ACTIVATION order (``Order.act_seq``) -- the order that reached the
                # book first, a re-issue keeping its slot, a leg bound to a pending
                # entry slotted at that entry's fill. An entry is not privileged
                # over an exit leg: a leg activated before the reversing entry
                # closes what it is bound to before that entry ever sees it. A leg
                # activated after the entry is not cancelled by a fill from inside
                # the batch -- it fills too, with its batch-start quantity, and
                # opens what it cannot close under its own exit id.
                # MEASURED on TradingView (BINANCE:BTCUSDT 30m, `strategy.exit`
                # stop leg and a reversing stop entry on ONE level):
                #   leg issued BEFORE the entry, bound to one layer of a larger
                #     position -> the leg closes its own quantity, then the entry
                #     closes the rest and opens its frozen-flip excess plus its
                #     own quantity (both under the ENTRY's id) -- the layer the
                #     leg is bound to may sit BEHIND another one (probe 8);
                #   leg still unbound when the entry is issued (its entry fills
                #     only later, so the leg activates after) -> the reversal
                #     closes the position and the leg opens under its own id;
                #   leg placed a bar earlier -> the leg closes and the entry opens
                #     from flat, one open trade;
                #   re-issuing either order unchanged every bar changes nothing
                #     (probes 11 and 12); a re-issue that moves a level or the
                #     quantity re-slots the order (see ``_add_order``).
                # The stops of the level go before its limits, whichever was placed
                # first, and only a stop is locked in. A limit runs at its own turn: a
                # fill ahead of it cuts a leg to what its entry still holds and queues
                # it behind the others, and a leg whose entry is gone dies. MEASURED on
                # CAPITALCOM:EURUSD 30m, 2026-12-29: a sell limit placed before a buy
                # stop of one cancel group (2274 of 2296 cycles tell them apart, the
                # stop fills), a sell limit order ahead of the limit exits of two
                # entries (1928 of 2444) and a reversing limit entry ahead of the limit
                # exit of the position it closed (2010 of 4454).
                if len(orders) > 1:
                    orders = sorted(orders, key=lambda o: (
                        (o.size > 0) != rising,
                        o.trail_seq if o.trail_hit is not None
                        else o.stop_seq if (o.size > 0) == rising else o.act_seq))
                    committed = []
                    behind_entry = False
                    for o in orders:
                        if (o.size > 0) != rising:
                            break
                        if not self._stop_reached(o, price, rising):
                            continue
                        if o.order_type != _order_type_close:
                            behind_entry = True
                        elif behind_entry and o.exit_id is not None \
                                and self._leg_locked_into_batch(o):
                            committed.append(o)
                    for leg in committed:
                        self._commit_leg(leg)
                else:
                    committed = ()
                # Under close_entries_rule='ANY' a locked-in leg whose own trades
                # the batch already closed runs after the legs that still have
                # trades to close. MEASURED on the wild `Turtle Trader Strategy`
                # (BINANCE:BTCUSDT 30m, 6/6 events): a strategy.order buy closes
                # a short entry and part of a pyramid add; the add's leg closes
                # the rest of the add and opens the part the order took, then the
                # spent entry's leg opens its whole quantity.
                spent = []
                self._stops_waiting = ({id(o) for o in orders
                                        if self._stop_reached(o, price, rising)}
                                       if len(orders) > 1 else set())
                born = 0
                for i, order in enumerate(orders):
                    if born < len(late) and not self._stop_reached(order, price, rising):
                        for entry_id in late[born:]:
                            self._activate_brackets_on_fill(entry_id, None)
                        born = len(late)
                    self._stops_waiting.discard(id(order))
                    if order in offered or order.cancelled:
                        continue
                    if close_any and order.gap_committed and not any(
                            t.entry_id == order.order_id for t in self.open_trades):
                        spent.append(order)
                        continue
                    levels_added = self.orderbook.levels_added
                    seq = self._entry_seq
                    filled = self._fill_at_level(order, price, rising)
                    if filled and i + 2 < len(orders):
                        orders[i + 1:] = sorted(
                            orders[i + 1:], key=lambda o: (
                                (o.size > 0) != rising,
                                o.trail_seq if o.trail_hit is not None
                                else o.stop_seq if (o.size > 0) == rising else o.act_seq))
                    # An entry fill can activate a bracket bound to it: resolving
                    # indexes it at a level this generator cannot reach, and its
                    # trailing leg starts here, at the fill price. A closing fill
                    # never opens a trade, so it can activate nothing.
                    if filled and order.order_type != _order_type_close:
                        self._resolve_filled_entry_exits()
                        if self._entry_seq == seq:
                            pass
                        elif late or i + 1 < len(orders):
                            late.append(self._entry_seq)
                            late_price = price
                        else:
                            self._activate_brackets_on_fill(self._entry_seq, activated)
                        self._trail_span = (price, leg_end) if rising else (leg_end, price)
                        self._activate_trails_on_fill(ohlc, rising, trail_awaiting, trail_next)
                        self._trail_span = None
                    if filled and self.orderbook.levels_added != levels_added:
                        resume, offered = price, tuple(o for o in orders[:i + 1]
                                                       if o not in spent)
                        resumed = True
                        break
                if not resumed:
                    for order in spent:
                        self._fill_at_level(order, price, rising)
                    if len(late) > 1:
                        for entry_id in late:
                            self._activate_brackets_on_fill(entry_id, None)
                    for entry_id in late:
                        self._activate_brackets_on_fill(entry_id, activated)
                    late.clear()
                self._stops_waiting = set()
                for leg in committed:
                    leg.gap_committed = False
                if resumed:
                    break
            self._walk_price = None
            # Every resume consumes at least one still-unresolved tick offset, so
            # the loop is bounded by the number of pending bracket legs.
            if not resumed:
                for entry_id in late:
                    self._activate_brackets_on_fill(entry_id, activated)
                self._end_trail_hits()
                return

    def _check_high_stop(self, order: Order) -> bool:
        """ Check high stop and trailing trigger """
        if order.stop is None:
            return False
        if self._exit_awaits_entry(order):
            return False
        # Stop order (size > 0) triggers when price rises to stop level
        if order.size > 0 and (trigger := self._stop_trigger(order)) <= self.h:
            p = max(trigger, self._leg_start)
            if order.stop_limit is not None:
                if not self._trigger_stop_limit(order, p):
                    return False
                order.filled_by_type = 'profit'
                self.fill_order(order, p)
                return True
            slippage = lib._script.slippage
            if slippage > 0:
                p += syminfo.mintick * slippage
            order.filled_by_type = 'loss'
            self.fill_order(order, p)
            return True
        return False

    def _check_high(self, order: Order) -> bool:
        """ Check high limit """
        if order.limit is not None:
            if self._exit_awaits_entry(order):
                return False
            # Short limit order (size < 0) triggers when price rises to limit level
            if order.size < 0 and (trigger := self._limit_trigger(order)) <= self.h:
                p = self._limit_fill_from(order, self._leg_start, trigger)
                order.filled_by_type = 'profit'
                self.fill_order(order, p)
                return True
        return False

    def _check_close_leg_up(self, order: Order) -> bool:
        """Fill on the closing ascent (low -> close) of the intrabar walk.

        Only an order that became active mid-bar can still be pending here — an
        exit whose entry filled on an earlier leg. The segment starts at the
        bar's low, so fills land exactly at the level (no open-gap
        clamp like :meth:`_check_high` applies).
        """
        if self._exit_awaits_entry(order):
            return False
        # Short limit (sell back) triggers when price rises to the limit level
        if (order.limit is not None and order.size < 0
                and self._verified(order, level := self._close_leg_trigger(order, False, True))
                <= self.c):
            order.filled_by_type = 'profit'
            self.fill_order(order, level)
            return True
        # Buy stop triggers when price rises to the stop level
        if (order.stop is not None and order.size > 0
                and (trigger := self._close_leg_trigger(order, True, True)) <= self.c):
            p = trigger
            if order.stop_limit is not None:
                if not self._trigger_stop_limit(order, p):
                    return False
                order.filled_by_type = 'profit'
                self.fill_order(order, p)
                return True
            slippage = lib._script.slippage
            if slippage > 0:
                p += syminfo.mintick * slippage
            order.filled_by_type = 'loss'
            self.fill_order(order, p)
            return True
        return False

    def _process_trailing_stop(self, order: Order, ohlc: bool, close_leg: bool = False,
                               start: float | None = None, rising: bool = False,
                               phase: int | None = None) -> int:
        """Process a trailing-stop exit for the current bar (TradingView model).

        TradingView's broker emulator moves the market price along the assumed
        intrabar path (``open -> high -> low -> close`` or
        ``open -> low -> high -> close``, see :meth:`process_orders`) and the
        trailing stop follows it tick by tick: the high/low-water mark advances
        on every favorable segment of the path — including the current bar's own
        extreme — and the stop sits ``trail_offset`` ticks behind it. The trail
        arms when the path touches ``order.trail_price`` (``entry ±
        trail_points``) and can fill on the SAME bar once the path retraces
        ``trail_offset`` ticks from the watermark reached after arming: a bar
        that pierces the activation level, runs on to its extreme and pulls back
        fills at ``extreme -/+ offset``, not at the activation level. With
        ``trail_offset == 0`` the stop sits on the watermark itself, so the fill
        lands at the activation tick (or at the open of a bar opening beyond the
        carried watermark).

        A bar that opens beyond a CARRIED stop (inter-bar gap) fills at the
        open; within the bar the path is assumed gapless, so fills land exactly
        at the trailed stop level. When the same order also carries a hard
        ``stop=`` leg that the path reaches earlier in intrabar time — before
        the trail arms, or at a less favorable level on the same falling
        segment — the trail defers to the price walk so the hard stop wins.
        Likewise a take-profit ``limit=`` leg reached on a favorable segment
        fires before any trailing fill on a later retrace, so the trail defers
        to the price walk there too (verified against TradingView references
        on BINANCE:ETHUSDT.P — TV fills the limit at its level, not the
        trailing stop at ``watermark -/+ offset``); only an offset-0 arming
        fill at a not-stricter activation level precedes the limit on the same
        segment.

        The walk is two-phase so it interleaves with the intrabar margin-call
        checkpoints in :meth:`_process_limit_stop_orders`: the default call
        handles the open tick and the legs up to the second extreme, persists
        the armed/water-mark state on the order and reports ``_trail_pending``;
        a ``close_leg=True`` call resumes from the second extreme and walks the
        final (extreme -> close) segment. A fill on that closing leg happens
        chronologically after a margin call at the adverse extreme, which may
        have already trimmed the position by then.

        A bracket its own entry activates partway through the bar starts at
        ``start`` -- the entry's fill price -- instead of the bar open, and only
        the segments still ahead of that point are walked. The water mark starts
        there too: an extreme the bar reached BEFORE the fill belongs to a
        stretch the trail was not live for.

        :param order: The exit order carrying ``trail_price``.
        :param ohlc: The bar's intra-bar leg order (see :meth:`process_orders`).
        :param close_leg: If True, walk only the closing (second extreme ->
            close) segment, resuming the state a prior default call persisted.
        :param start: Price the walk begins at when the order was activated
            mid-bar; None starts it at the bar open.
        :param rising: With ``start``, True when the entry filled on an
            open -> high leg -- it selects the segments still ahead.
        :param phase: Walk only ONE of the two pre-close segments -- 0 for
            open -> first extreme, 1 for first extreme -> second extreme,
            resuming the state phase 0 persisted. Several trailing legs on one
            bar fill in the order the path reaches their stops, so the caller
            walks the whole book through phase 0 before phase 1 instead of
            running each leg over both segments in turn. None walks both.
        :return: ``_trail_filled`` if the order filled or waits for its level in the leg
            walk that follows (see :meth:`_reach_trail`), ``_trail_deferred`` if
            the walk defers to the price walk (or cannot act this bar),
            ``_trail_pending`` if the closing leg is still outstanding.
        """
        if order.trail_price is None:
            return _trail_deferred
        if self._exit_awaits_entry(order):
            return _trail_deferred
        round_to_tick = lib.math._round_to_tick_grid
        offset_price = syminfo.mintick * order.trail_offset
        slippage = lib._script.slippage
        # The walk's first tick: the bar open, or the fill price that activated
        # this bracket mid-bar.
        # The leg follows the side that triggers its stop, the bid or the ask one
        # spread above it: its prices below are on that side, and ``shift`` takes
        # one back to the bid the walk fills at, per node.
        shift, limit_shift = self._trail_shifts(order)
        # The take-profit leg is reached where it is verified (see _limit_pass)
        limit_at = self._verified(order, order.limit) if order.limit is not None else 0.0
        # The bar open is the open node; a mid-bar activation stands where the walk does
        node = 0 if start is None else (self._walk_node if 0 <= self._walk_node <= 3 else 0)
        if start is None:
            start_tick = self.o + shift[node]
        else:
            # The bid at the entry fill: a long's entry paid the spread on top of it
            start_tick = (start - (self._node_spread() if order.sign < 0 else 0.0)
                          + shift[node])
        high = self.h + shift[1 if ohlc else 2]
        low = self.l + shift[2 if ohlc else 1]
        # The same ticks as the trail follows them (see _trail_mark); an entry fill
        # price is on the tick grid already
        sign = order.sign
        start_mark = (_trail_mark(self._raw_o + shift[node], sign) if start is None
                      else start_tick)
        high_mark = _trail_mark(self._raw_h + shift[1 if ohlc else 2], sign)
        low_mark = _trail_mark(self._raw_l + shift[2 if ohlc else 1], sign)

        if order.sign < 0:
            # Long position: trailing sell-stop riding under the high-water mark.
            armed = order.trail_triggered
            stop = order.trail_stop if armed else None

            if not close_leg and phase != 1 and armed and stop is not None:
                # A carried stop already passed at the first tick fills there --
                # an inter-bar gap through the stop, or an entry filling past it.
                if start_tick <= stop:
                    p = start_tick
                    if slippage > 0:
                        p -= syminfo.mintick * slippage
                    order.filled_by_type = 'trailing'
                    self.fill_order(order, p - shift[node])
                    return _trail_filled
                # The first tick advances the water mark; with trail_offset == 0
                # the stop lands on that tick itself and fills there.
                new_stop = round_to_tick(start_mark - offset_price)
                if new_stop > stop:
                    stop = new_stop
                    if start_tick <= stop:
                        p = stop
                        if slippage > 0:
                            p -= syminfo.mintick * slippage
                        order.filled_by_type = 'trailing'
                        self.fill_order(order, p - shift[node])
                        return _trail_filled
            elif not close_leg and phase != 1 and not armed and start_tick >= order.trail_price:
                # The walk starts beyond the activation level: the trail arms on
                # its first tick with that tick as its water mark.
                armed = True
                stop = round_to_tick(max(start_mark, order.trail_price) - offset_price)
                if start_tick <= stop:
                    p = stop
                    if slippage > 0:
                        p -= syminfo.mintick * slippage
                    order.filled_by_type = 'trailing'
                    self.fill_order(order, p - shift[node])
                    return _trail_filled

            # Walk the assumed intrabar path: rising segments arm the trail and
            # ratchet the water mark, a falling segment fills at the trailed
            # stop when it reaches it.
            if close_leg:
                prev, prev_node, prev_mark = (low, 2, low_mark) if ohlc else (high, 2, high_mark)
                path: tuple[tuple[float, int, float], ...] = (
                    (self.c + shift[3], 3, _trail_mark(self._raw_c + shift[3], sign)),)
            else:
                prev, prev_node, prev_mark = start_tick, node, start_mark
                path = (((high, 1, high_mark), (low, 2, low_mark)) if ohlc
                        else ((low, 1, low_mark), (high, 2, high_mark)))
                if start is not None and rising != ohlc:
                    # Activated on the path's SECOND leg: that leg's own extreme is
                    # behind the fill already, only the other one is still ahead.
                    # Measured on CAPITALCOM:EURUSD 30m with a buy-limit entry (the
                    # fill lands on a descending leg, so the high can precede it):
                    # on open -> high -> low -> close bars TV closed 0 of 2063 trades
                    # on the entry bar -- the pre-fill high never enters the water
                    # mark -- while on open -> low -> high -> close bars it closed
                    # 1497 of 1526, every one at exactly `high - trail_offset`.
                    path = path[1:]
                elif phase == 1:
                    prev, prev_node, prev_mark = path[0]
                    path = path[1:]
                elif phase == 0:
                    path = path[:1]
            for nxt, nxt_node, mark in path:
                self._walk_node = nxt_node
                if nxt > prev or mark > prev_mark:
                    if order.limit is not None and nxt >= (
                            limit_at + shift[nxt_node] - limit_shift[nxt_node]) and not (
                            not armed and offset_price <= 0
                            and order.trail_price < order.limit
                            and nxt >= order.trail_price):
                        # The take-profit limit leg is reached on this rising
                        # segment, earlier in intrabar time than any trailing
                        # fill on a later retrace: defer to the price walk so
                        # the limit wins, carrying the trail state ratcheted
                        # so far. Only an offset-0 arming fill at a not-higher
                        # activation level precedes it.
                        order.trail_triggered = armed
                        if armed:
                            _move_trail(order, stop, self._walk_node)
                        return _trail_deferred
                    if not armed and nxt >= order.trail_price:
                        armed = True
                        stop = round_to_tick(order.trail_price - offset_price)
                        if order.trail_price <= stop:
                            # trail_offset == 0: the stop sits on the activation
                            # level and the arming tick itself fills it.
                            order.trail_triggered = True
                            _move_trail(order, stop, nxt_node)
                            self._reach_trail(order, stop, shift[nxt_node])
                            return _trail_filled
                    if armed:
                        new_stop = round_to_tick(mark - offset_price)
                        if stop is None or new_stop > stop:
                            stop = new_stop
                else:
                    if order.limit is not None and prev >= (
                            limit_at + shift[prev_node] - limit_shift[prev_node]):
                        # The take-profit limit became marketable earlier on
                        # the path (at the open tick or on a prior rising
                        # segment): defer to the price walk so the limit wins.
                        order.trail_triggered = armed
                        if armed:
                            _move_trail(order, stop, self._walk_node)
                        return _trail_deferred
                    if order.stop is not None and nxt <= order.stop and (
                            not armed or stop is None or order.stop > stop):
                        # The hard stop leg is reached earlier in intrabar time:
                        # defer to the price walk, carrying the trail state
                        # ratcheted so far.
                        order.trail_triggered = armed
                        if armed:
                            _move_trail(order, stop, self._walk_node)
                        return _trail_deferred
                    if armed and stop is not None and nxt <= stop:
                        order.trail_triggered = True
                        _move_trail(order, stop, nxt_node)
                        self._reach_trail(order, stop, shift[nxt_node])
                        return _trail_filled
                prev, prev_node, prev_mark = nxt, nxt_node, mark

            # No fill: persist the ratcheted state — the default call hands it
            # to the closing-leg call, which in turn carries it into the next bar.
            if armed:
                order.trail_triggered = True
                _move_trail(order, stop, self._walk_node)
            return _trail_pending

        if order.sign > 0:
            # Short position: trailing buy-stop riding above the low-water mark.
            armed = order.trail_triggered
            stop = order.trail_stop if armed else None

            if not close_leg and phase != 1 and armed and stop is not None:
                # A carried stop already passed at the first tick fills there --
                # an inter-bar gap through the stop, or an entry filling past it.
                if start_tick >= stop:
                    p = start_tick
                    if slippage > 0:
                        p += syminfo.mintick * slippage
                    order.filled_by_type = 'trailing'
                    self.fill_order(order, p - shift[node])
                    return _trail_filled
                # The first tick advances the water mark; with trail_offset == 0
                # the stop lands on that tick itself and fills there.
                new_stop = round_to_tick(start_mark + offset_price)
                if new_stop < stop:
                    stop = new_stop
                    if start_tick >= stop:
                        p = stop
                        if slippage > 0:
                            p += syminfo.mintick * slippage
                        order.filled_by_type = 'trailing'
                        self.fill_order(order, p - shift[node])
                        return _trail_filled
            elif not close_leg and phase != 1 and not armed and start_tick <= order.trail_price:
                # The walk starts beyond the activation level: the trail arms on
                # its first tick with that tick as its water mark.
                armed = True
                stop = round_to_tick(min(start_mark, order.trail_price) + offset_price)
                if start_tick >= stop:
                    p = stop
                    if slippage > 0:
                        p += syminfo.mintick * slippage
                    order.filled_by_type = 'trailing'
                    self.fill_order(order, p - shift[node])
                    return _trail_filled

            # Walk the assumed intrabar path: falling segments arm the trail and
            # ratchet the water mark, a rising segment fills at the trailed stop
            # when it reaches it.
            if close_leg:
                prev, prev_node, prev_mark = (low, 2, low_mark) if ohlc else (high, 2, high_mark)
                path = ((self.c + shift[3], 3, _trail_mark(self._raw_c + shift[3], sign)),)
            else:
                prev, prev_node, prev_mark = start_tick, node, start_mark
                path = (((high, 1, high_mark), (low, 2, low_mark)) if ohlc
                        else ((low, 1, low_mark), (high, 2, high_mark)))
                if start is not None and rising != ohlc:
                    # Second-leg activation drops the extreme already behind the
                    # fill -- see the mirrored comment in the long branch.
                    path = path[1:]
                elif phase == 1:
                    prev, prev_node, prev_mark = path[0]
                    path = path[1:]
                elif phase == 0:
                    path = path[:1]
            for nxt, nxt_node, mark in path:
                self._walk_node = nxt_node
                if nxt < prev or mark < prev_mark:
                    if order.limit is not None and nxt <= (
                            limit_at + shift[nxt_node] - limit_shift[nxt_node]) and not (
                            not armed and offset_price <= 0
                            and order.trail_price > order.limit
                            and nxt <= order.trail_price):
                        # The take-profit limit leg is reached on this falling
                        # segment, earlier in intrabar time than any trailing
                        # fill on a later rebound: defer to the price walk so
                        # the limit wins, carrying the trail state ratcheted
                        # so far. Only an offset-0 arming fill at a not-lower
                        # activation level precedes it.
                        order.trail_triggered = armed
                        if armed:
                            _move_trail(order, stop, self._walk_node)
                        return _trail_deferred
                    if not armed and nxt <= order.trail_price:
                        armed = True
                        stop = round_to_tick(order.trail_price + offset_price)
                        if order.trail_price >= stop:
                            # trail_offset == 0: the stop sits on the activation
                            # level and the arming tick itself fills it.
                            order.trail_triggered = True
                            _move_trail(order, stop, nxt_node)
                            self._reach_trail(order, stop, shift[nxt_node])
                            return _trail_filled
                    if armed:
                        new_stop = round_to_tick(mark + offset_price)
                        if stop is None or new_stop < stop:
                            stop = new_stop
                else:
                    if order.limit is not None and prev <= (
                            limit_at + shift[prev_node] - limit_shift[prev_node]):
                        # The take-profit limit became marketable earlier on
                        # the path (at the open tick or on a prior falling
                        # segment): defer to the price walk so the limit wins.
                        order.trail_triggered = armed
                        if armed:
                            _move_trail(order, stop, self._walk_node)
                        return _trail_deferred
                    if order.stop is not None and nxt >= order.stop and (
                            not armed or stop is None or order.stop < stop):
                        # The hard stop leg is reached earlier in intrabar time:
                        # defer to the price walk, carrying the trail state
                        # ratcheted so far.
                        order.trail_triggered = armed
                        if armed:
                            _move_trail(order, stop, self._walk_node)
                        return _trail_deferred
                    if armed and stop is not None and nxt >= stop:
                        order.trail_triggered = True
                        _move_trail(order, stop, nxt_node)
                        self._reach_trail(order, stop, shift[nxt_node])
                        return _trail_filled
                prev, prev_node, prev_mark = nxt, nxt_node, mark

            # No fill: persist the ratcheted state — the default call hands it
            # to the closing-leg call, which in turn carries it into the next bar.
            if armed:
                order.trail_triggered = True
                _move_trail(order, stop, self._walk_node)
            return _trail_pending

        return _trail_deferred

    def _reach_trail(self, order: Order, level: float, shift: float) -> None:
        """Fill a trailing leg at the level its path reaches, in turn with the price levels.

        The stop of a trail stands still while the price runs towards it, so the leg rests
        there among the fixed levels of the leg walk that follows, which reaches them all
        in path order and runs one level as one batch. MEASURED on CAPITALCOM:EURUSD 30m,
        2026-12-29: a sell stop, or the fixed stop of another exit, above the stop of a
        trailing exit fills before it (1107 of 1107 cycles each), and a sell stop on that
        level runs in queue order with it (557 of 557). A level outside the walk, on the
        way back to the open, fills right away.

        :param order: The armed trailing leg
        :param level: Its stop, or the activation level that is its stop
        :param shift: The spread the leg triggers below its level
        """
        span = self._trail_span
        if span is not None and span[0] <= level - shift <= span[1]:
            order.trail_hit = level
            self.orderbook.add_trail_hit(order, level)
            self._trail_hits.append(order)
            return
        self._fill_trail(order, level - shift)

    def _fill_trail(self, order: Order, price: float) -> None:
        """Fill a trailing leg at a bid-side price, slipped against it."""
        slippage = lib._script.slippage
        if slippage > 0:
            price += syminfo.mintick * slippage * order.sign
        order.filled_by_type = 'trailing'
        self.fill_order(order, price)

    def _end_trail_hits(self) -> None:
        """Close the wait of the trailing legs for their level once the leg walk is over."""
        self._trail_span = None
        if not self._trail_hits:
            return
        hits, self._trail_hits = self._trail_hits, []
        for order in hits:
            level, order.trail_hit = order.trail_hit, None
            if level is None or order.cancelled or order.filled_by_type is not None:
                continue
            self.orderbook.drop_trail_hit(order)
            self._fill_trail(order, level - self._trigger_shift(order, True))

    def _stop_reached(self, order: Order, price: float, rising: bool) -> bool:
        """True if a stop of the order, trailing or fixed, triggers at or before ``price``."""
        if (order.size > 0) != rising:
            return False
        for level in (order.stop, order.trail_hit):
            if level is not None:
                trigger = level - self._trigger_shift(order, True)
                if (trigger <= price) if rising else (trigger >= price):
                    return True
        return False

    def _fill_at_level(self, order: Order, price: float, rising: bool) -> bool:
        """Fill an order at the level the leg walk stands at.

        A trailing leg is in the book at its activation level too, where it has nothing
        to fill.
        """
        if order.trail_hit is not None:
            trigger = order.trail_hit - self._trigger_shift(order, True)
            if (trigger > price) if rising else (trigger < price):
                return False
            order.trail_hit = None
            self._fill_trail(order, trigger)
            return True
        if (order.trail_price is not None and not self._stop_reached(order, price, rising)
                and (order.limit is None or (
                    (self._limit_trigger(order) > price) if rising
                    else (self._limit_trigger(order) < price)))):
            return False
        if rising:
            return self._check_high_stop(order) or self._check_high(order)
        return self._check_low_stop(order) or self._check_low(order)

    def _tick_trails(self, orders: list[Order], price: float, raw: float, node: int) -> None:
        """Arm and move the trailing legs by the first tick they see together.

        The tick moves every trail before one of them fills on it, so their stops and
        places are the moved ones when it comes to their order. MEASURED on
        CAPITALCOM:EURUSD 30m: two trailing exits with ``trail_offset=0`` and a sell order
        that cut the first, where a higher open fills the first one first (1197 of 1197
        cycles) and an open through both stops the second one (1247 of 1247); two exits
        the open arms with offsets of 5 and 8 ticks fill the nearer stop first (16 of 16).

        The first tick of a trail whose entry fills at this very instant is the price that entry
        filled at, slippage included, and not the market price before it. MEASURED on
        NASDAQ:AAPL 30m, 2027-01-02, trails issued with the entry: without slippage a long
        filled at 74.68 on an open of 74.675 has a stop one tick behind at 74.67, and with a
        slippage of 3 ticks and an offset of 7 one filled at 74.71 has it at 74.64. The
        same holds for an entry ``process_orders_on_close`` fills at the close.

        :param orders: The trailing legs about to be walked
        :param price: The bar open, or the entry fill that activated them, on the bid side
        :param raw: The same price before tick rounding
        :param node: The node of the bar walk the price stands at
        """
        for order in orders:
            if order.trail_price is None or self._exit_awaits_entry(order):
                continue
            shift = self._trail_shifts(order)[0][node]
            stop = order.trail_stop if order.trail_triggered else None
            opened = order.entry_seq is not None and order.entry_seq >= self._tick_seq
            fill = self._entry_fill_tick(order) if opened else None
            tick, mark = (price, raw) if fill is None else (fill, fill)
            moved = self._trail_stop_at(order, tick + shift, mark + shift, stop is not None)
            if moved is None or (stop is not None and (
                    (moved <= stop) if order.sign < 0 else (moved >= stop))):
                continue
            order.trail_triggered = True
            if opened:
                order.trail_stop = moved
            else:
                _move_trail(order, moved, node)
        self._queue_moved_trails(orders, node)

    def _entry_fill_tick(self, order: Order) -> float | None:
        """The price the entry of an exit leg filled at, on the bid side.

        :param order: An exit leg whose entry fills at the instant the walk stands at
        :return: The fill price, slippage included, less the spread a long's entry paid on top
            of the bid; None if the leg has no live entry
        """
        binding = self._binding(order.entry_seq)
        if binding is None:
            return None
        price = _snap_to_tick(float(binding.entry_price))
        return price - self._node_spread() if order.sign < 0 else price

    @staticmethod
    def _trail_stop_at(order: Order, tick: float, raw: float, armed: bool) -> float | None:
        """The stop of a trailing leg at one tick, None if the tick does not arm it.

        :param order: The trailing leg
        :param tick: The price on the side that triggers the stop, on the tick grid
        :param raw: The same price before tick rounding
        :param armed: If False, the tick has to reach the activation level first
        :return: The stop ``trail_offset`` ticks behind the whole tick the trail follows
            the price at, and no farther than that behind the level that arms it
        """
        level: float = order.trail_price or 0.0
        mark = _trail_mark(raw, order.sign)
        offset = syminfo.mintick * order.trail_offset
        if order.sign < 0:
            if not armed:
                if tick < level:
                    return None
                mark = max(mark, level)
            return lib.math._round_to_tick_grid(mark - offset)
        if not armed:
            if tick > level:
                return None
            mark = min(mark, level)
        return lib.math._round_to_tick_grid(mark + offset)

    def _trail_shifts(self, order: Order) -> tuple[tuple[float, float, float, float],
                                                    tuple[float, float, float, float]]:
        """Per-node trigger shifts of a trailing exit's stop and limit levels.

        :param order: The trailing exit order.
        :return: The spread its stop and its limit level trigger below, at each
            node of the bar (see :meth:`_trigger_shift`).
        """
        nodes = self._spread_nodes
        if nodes is None:
            return _NO_SPREAD, _NO_SPREAD
        return (nodes if (order.size > 0.0) != self._spread_opposite else _NO_SPREAD,
                nodes if order.size > 0.0 else _NO_SPREAD)

    def _seed_trail_at_issue(self, order: Order) -> None:
        """Seed a freshly (re-)issued trailing exit's high/low-water mark.

        ``process_orders`` runs before the script body, so an exit issued in the
        script on bar N -- e.g. one gated on ``strategy.position_size``, which is
        only known once the entry has filled -- is first evaluated on bar N+1.
        The water mark still has to exist by then: TradingView arms such a leg on
        its issue bar and carries the armed stop into the next bar's walk.

        MEASURED (BINANCE:BTCUSDT 30m, 222 trades of a probe entering every 97th
        bar and issuing ``strategy.exit(trail_points=50, trail_offset=10)`` from
        inside ``if strategy.position_size > 0``): the mark anchors to the issue
        bar's CLOSE tick, NOT to its extreme. Folding the entry-fill bar's H/L in
        puts the stop above the next bar's open, which then gaps through and fills
        at that open -- 106 of the 222 exits land on the wrong price that way,
        zero with the close anchor. The same anchor was already verified for a
        changed-params re-issue (per-bar ``atr*mult`` trail): a long re-issue
        filled at ``next open - offset`` (open above close, mark advanced) and a
        short re-issue at ``close + offset`` (open above close, mark kept).

        Exits placed on the entry SIGNAL bar (entry still pending, so no bound
        trade is open yet) are skipped: ``process_orders`` seeds those on their
        fill bar from the fill price onward (``_activate_trails_on_fill``).

        An identical re-issue of an armed leg keeps the mark it carries: the walk has
        already taken it over the part of this bar the leg was live for. The bar's own
        extreme can lie before the entry fill, so it is not folded in here.

        :param order: The freshly (re-)issued trailing exit order.
        """
        if order.trail_triggered or (
                order.trail_points_ticks is None and order.trail_price is None):
            return
        # The leg's OWN entry, not the oldest FIFO row under the id: two pyramid
        # adds sharing a ``from_entry`` arm at their own activation levels, and
        # pricing a later add's leg off the first entry arms it on a level the
        # path passed long ago (it then carries a stop from the issue bar's close
        # instead of waiting for its own activation).
        entry_price = self._entry_fill_price(order.order_id, order.entry_seq)
        if entry_price is None:
            return  # entry still pending -- seeded later on the fill bar

        direction = 1.0 if order.size < 0 else -1.0
        # Same activation level ``_resolve_tick_exit`` settles, computed without
        # its side effects: whichever of the pair the path reaches first.
        trail_price = order.trail_price
        if order.trail_points_ticks is not None:
            level = _price_round(
                entry_price + direction * syminfo.mintick * order.trail_points_ticks, direction)
            if trail_price is None or ((level < trail_price) if direction > 0
                                       else (level > trail_price)):
                trail_price = level
        if trail_price is None:
            return

        round_to_tick = lib.math._round_to_tick_grid
        offset_price = syminfo.mintick * order.trail_offset
        # The water mark is on the side that triggers the stop (see _trail_shifts)
        shift = self._trail_shifts(order)[0]
        # The close counts as its nearest tick here, for the mark as well as for the arming,
        # unlike the prices the walk follows (see _trail_mark). MEASURED on NASDAQ:AAPL 30m,
        # 2027-01-02: a long issued at a close of 94.4375 with no offset has its stop at 94.44
        # and fills there when the next bar opens at 94.4375.
        close = self.c + shift[3]
        # Arming on the issue (entry-fill) bar is gated on the bar CLOSE, not its
        # intrabar extreme: TradingView only carries a trailing stop out of the
        # entry-fill bar when that bar closes past the activation level. A bar
        # whose extreme pierces the activation level but closes back inside it does
        # NOT arm here -- it arms later, intrabar, in the normal price walk, which
        # fills on its arming bar too. Only a leg first issued AFTER the fill gets
        # here in that state: one that already existed during the entry-fill bar's
        # walk armed (and possibly filled) inside it, from the fill price onward --
        # see ``_activate_trails_on_fill`` -- so it reaches this gate already
        # triggered. On every later bar a close past the level implies the high
        # already pierced it, so process_orders has already armed the carried order
        # and this gate never fires there. A close exactly ON the level has reached
        # it, as a path tick on the level arms the walk. MEASURED on
        # CAPITALCOM:EURUSD 30m with ``trail_price=close`` issued from the
        # entry-fill bar: 1211/1211 long and 1211/1211 short trades match with
        # this inclusive gate, a strict one missed 639 and 604 (TradingView fills
        # at the next bar's open when that open is already past the level).
        if order.sign < 0:
            # Long position: trailing sell-stop riding under the high-water mark.
            if close < trail_price:
                return
            order.trail_triggered = True
            _move_trail(order, round_to_tick(close - offset_price))
        elif order.sign > 0:
            # Short position: trailing buy-stop riding above the low-water mark.
            if close > trail_price:
                return
            order.trail_triggered = True
            _move_trail(order, round_to_tick(close + offset_price))

    def _check_intraday_loss(self, check_price: float) -> bool:
        """Enforce ``max_intraday_loss`` at one price node of the bar walk.

        MEASURED on TradingView, NASDAQ:AAPL 30m, 2027-01-02, five probes of 304 to 1727
        trades with commission and slippage, and on BINANCE:BTCUSDT before:

        - The loss of the day is counted from the equity at the day's OPEN, the position
          carried over marked at that open and the orders waiting for it already filled. An
          overnight gap is therefore no loss of the day, nor is the cost of a fill there.
        - It is judged only while a position is open, at every node the walk reaches, after
          the fills that lead there: the open, both extremes and the close. The position
          closes at the node that reached the limit, whole, ahead of a margin call due
          there. At the close that happens after the script, which still sees the position.
        - A limit passed while the account is flat blocks nothing. The next entry fills, and
          closes at once at the price it filled from.
        - A fill at the bar's close (``process_orders_on_close``) is judged at that close, and
          the position closes at the next open. The day of that close is the blocked one.

        Not reproduced, a TradingView bug: a fill that leaves the account flat is judged
        there without the profit it has just booked. A winning trade closed during the day
        then stops trading for the day when its open profit at the day's open was at least
        the limit.

        :param check_price: Path price to mark the open position to.
        :return: True when the rule fired and flattened the position.
        """
        if not self._is_intraday_loss_reached(check_price):
            return False
        self._close_at_intraday_loss(check_price)
        return True

    def _is_intraday_loss_reached(self, check_price: float) -> bool:
        """Whether the open position, marked at a price, has reached ``max_intraday_loss``.

        :param check_price: Path price to mark the open position to.
        :return: True when the rule has to close the position.
        """
        if (self.risk_max_intraday_loss_value is None or self.risk_halt_trading
                or not self.open_trades):
            return False
        return self._is_max_intraday_loss_breached(self._equity_at(check_price))

    def _close_at_intraday_loss(self, price: float) -> None:
        """Flatten the position for ``max_intraday_loss`` and block the rest of the day.

        :param price: Path price the position closes at, before slippage.
        """
        # The breach is judged at the raw path price, but the forced close is a
        # market order and prints slipped AGAINST the position, like a margin
        # call: measured on a wild strategy, all 98 rule closes land on
        # the extreme -/+ ``slippage`` ticks (long low - slip, short high + slip).
        slippage_amount = syminfo.mintick * lib._script.slippage
        self._trigger_risk_halt(
            "Max intraday loss reached",
            price + slippage_amount if self.sign < 0 else price - slippage_amount,
            until_day_end=True)

    def _check_margin_call(self, check_price: float, *, for_short: bool,
                           fill_mark: float | None = None) -> None:
        """
        Run one margin checkpoint: the margin call itself, then the live
        margin-call orders of earlier liquidations (``close_entries_rule='ANY'``).

        :param check_price: The price to check margin at
        :param for_short: If True, check short positions. If False, check long positions.
        :param fill_mark: The price of the last fill of the leg that ends at this
            checkpoint, None if the leg filled nothing
        """
        fills = self._fill_counter
        self._margin_call_at(check_price, for_short)
        if fill_mark is not None and self._fill_counter == fills:
            # The account is also judged at the moment of the leg's fill: when the
            # position fits at this checkpoint but did not at its fill price, the
            # liquidation is sized at the fill price and executed here. MEASURED
            # (BINANCE:BTCUSDT 30m, 2026-10-02, mc8 probe: a sell stop filling on
            # the descending leg right after a same-bar exit of a long): with the
            # account short of margin at the low, TV sizes the cut at the low
            # (230/230); with the low in surplus but the fill price short of
            # margin, it sizes the cut at the fill price and fills it at L+slip
            # (16/16). A shortfall below one lot at the fill price liquidates
            # nothing here (Turtle Trader Strategy 2025-01-19 09:00, 0.85 lot: the
            # bar-close check trims the position instead).
            self._margin_call_at(check_price, for_short, mark_price=fill_mark)
        if self._mc_ghosts and self.sign != 0.0 and (self.sign < 0.0) == for_short:
            self._apply_mc_ghosts(check_price, for_short)

    def _leg_fill_mark(self, leg_fills: int) -> float | None:
        """
        The price of the last fill of the leg that started at fill count ``leg_fills``.

        :param leg_fills: The fill counter when the leg started
        :return: The last fill price, None if the leg filled nothing
        """
        return self._last_fill_price if self._fill_counter != leg_fills else None

    def _margin_call_at(self, check_price: float, for_short: bool,
                        mark_price: float | None = None) -> None:
        """
        Judge the account at one price and execute the margin call it needs.

        The liquidation fills at the checked price, four times the lots that would
        cover the shortfall. A shortfall below one lot takes the smallest amount: one
        lot of a whole-lot symbol, one contract of a fractional-lot one.

        :param check_price: The price to check margin at
        :param for_short: If True, check short positions. If False, check long positions.
        :param mark_price: The price the position is marked and the liquidation
            sized at, when it differs from ``check_price`` (the fill price base);
            a shortfall below one lot at this price liquidates nothing
        """
        if not self.open_trades:
            return

        if for_short and self.sign >= 0:
            return
        if not for_short and self.sign <= 0:
            return

        script = lib._script
        margin_percent = script.margin_short if for_short else script.margin_long

        if margin_percent <= 0:
            return

        follow_up = self._mc_follow_up
        if follow_up is not None:
            self._mc_follow_up = None
            if follow_up[0] == int(lib.bar_index) and follow_up[1] == for_short:
                self._fill_margin_call(min(follow_up[2], abs(self.size)),
                                       _margin_fill_price(check_price, for_short))
                self._reattach_exits(check_price)
                return

        quantity = abs(self.size)
        # Convert price * quantity to account-currency for margin/equity comparisons.
        # Identity latch of ``_account_point_value`` inlined: this runs up to four
        # times a bar on an open position, and a non-converting run is the norm.
        pv = (syminfo.pointvalue if _conv_identity_script is lib._script
              else _account_point_value())

        money_spent = quantity * self.avg_price * pv
        mark = check_price if mark_price is None else mark_price
        mvs = quantity * mark * pv

        open_profit = mvs - money_spent
        if self.sign < 0:
            open_profit = -open_profit

        equity = script.initial_capital + self.netprofit + open_profit
        margin_ratio = margin_percent / 100.0
        margin = mvs * margin_ratio
        # The money grid moves the margin by at most 5e-10 of itself
        if equity - margin > margin * 1e-9:
            return
        shortfall = _margin_shortfall(equity, margin)
        if shortfall is None:
            return

        # One contract is worth `mark * pv` in account currency. Work in
        # lot units (1 / _size_round_factor): whole-lot symbols (stocks) keep
        # TV's integer-contract truncation, while fractional-lot symbols
        # (crypto) liquidate fractional amounts the way TV does instead of
        # force-closing a minimum of one whole contract.
        # TV truncates the fractional cover amount, however close it lands
        # to the next lot. MEASURED on the wild corpus (26 strategies with
        # margin calls, BINANCE:BTCUSDT): `RCI Strategy [PineIndicators]`
        # 2018-01-04 20:00 covers 15863 lots from 15863.99994, and
        # `Hybrid: RSI + Breakout + Dashboard` 2025-11-14 06:30 covers
        # 103482 lots from 103482.99931.
        rfactor = syminfo._size_round_factor  # noqa
        cover_lots = _margin_cover_lots(shortfall, margin_ratio, mark, pv)
        if cover_lots == 0 and mark_price is not None:
            return
        if cover_lots == 0 and rfactor > 1:
            # Fractional-lot symbol with a sub-lot shortfall: TradingView closes
            # one whole contract, capped by the current position size. This holds
            # at the open AND intrabar, regardless of position size
            # (BINANCE:BTCUSDT 30m Gaussian Channel corpus: 43 margin calls that
            # trim exactly 1.0 from 8+ contract positions — longs at the
            # entry-fill open price, shorts at a high one tick above the open).
            margin_call_size = min(1.0, quantity)
        else:
            margin_call_size = max(1, cover_lots * 4) / rfactor

        if margin_call_size > quantity:
            margin_call_size = quantity

        # One lot goes at the extreme too, also when the close leaves the account short.
        # MEASURED on NASDAQ:AAPL 30m (2027-01-01): 95 of 95 such margin calls of two
        # strategies and a probe (13 longs at the low, 82 shorts at the high) fill there,
        # none at the close.
        #
        # The margin call is an order like any other: TV refuses it when the position
        # it leaves cannot be margined at its fill price. A sell always passes, a
        # buy's slippage raises that margin above what a small cover frees. MEASURED
        # on CAPITALCOM:EURUSD 30m with deficits of 0.004 to 6 USD at the bar's worst
        # price: 2243 of 2243 positions over slippages of 1 and 3 ticks, margins of 10
        # and 25% and three account sizes; without slippage every deficit is covered.
        fill_price = _margin_fill_price(check_price, for_short)
        if for_short:
            left = quantity - margin_call_size
            if _fill_margin_refused(equity, left * fill_price * pv * margin_ratio):
                self._mc_refused = (int(lib.bar_index), margin_call_size, left, equity)
                return

        self._fill_margin_call(margin_call_size, fill_price)
        self._reattach_exits(check_price)

    def _fill_margin_call(self, margin_call_size: float, fill_price: float) -> None:
        """
        Book a margin-call liquidation of ``margin_call_size`` contracts.

        Under the default FIFO ``close_entries_rule`` one order closes the position
        oldest-first. Under ``'ANY'`` the margin-call size comes off EVERY open
        trade, each capped at the trade's own size, as one order per trade.

        :param margin_call_size: The liquidation size, in contracts
        :param fill_price: The liquidation price, slippage included
        """
        sign = self.sign
        if lib._script.close_entries_rule == 'ANY':
            # MEASURED (BINANCE:BTCUSDT 30m, 2026-10-02, two-entry long pyramid at
            # 2x leverage): with FIFO a margin call cutting 8 lots closes them from
            # the oldest trade only, with ANY the same bar cuts 8 lots from EACH
            # trade (579/579 events); two trades of one entry id are cut separately
            # (460/460), and a trade smaller than the cut closes whole.
            orders = []
            for trade in self.open_trades:
                order = Order(None, -sign * min(margin_call_size, abs(trade.size)),
                              order_type=_order_type_close, comment='Margin call')
                order.target_trade = trade
                orders.append(order)
            self._mc_ghosts.append((margin_call_size, set(self.open_trades)))
        else:
            orders = [Order(None, -sign * margin_call_size,
                            order_type=_order_type_close, comment='Margin call')]
        bar_index = int(lib.bar_index)
        bound_before = {b.seq: b.bound for b in self._entry_book}
        closed_before = len(self.new_closed_trades)
        netprofit = self.netprofit
        quantity = abs(self.size)
        cost = quantity * self.avg_price
        for order in orders:
            order.is_market_order = False
            order.bar_index = bar_index
            self._fill_margin_call_order(order, fill_price)
        # The orders of the exit calls on every entry the margin call left untouched
        # are withdrawn (_drop_untouched_legs); the legs of an entry it cut stay,
        # dealt what is left of it (_deal_exit_legs). MEASURED on TradingView
        # (CAPITALCOM:EURUSD 30m, 10% margin, a long of 4x the equity plus an add
        # of 5.5x, 5.95x or 5.99x, FIFO margin calls cutting the first entry only,
        # the take-profit issued once before the fills or once after the add):
        # all four trade lists reproduced (1359, 1462, 1470 and 1812 trades), and
        # How to use Leverage and Margin in PineScript (the call re-issued every
        # bar) 4188 of 4188 trades.
        self._drop_untouched_legs(bound_before)
        if self.open_trades:
            self._arm_follow_up_call(closed_before, netprofit, cost, quantity)

    def _fill_margin_call_order(self, order: Order, fill_price: float) -> None:
        """
        Fill one margin-call order and count the trades it closes for the report.

        :param order: The liquidating order
        :param fill_price: The liquidation price, slippage included; the spread is added here
        """
        ledger = self._closed_trade_stats
        side = ledger.long if self.sign > 0.0 else ledger.short
        closed_before = self.closed_trades_count
        self._fill_order(order, fill_price + self._buy_spread(order))
        side.margin_calls += self.closed_trades_count - closed_before

    def _drop_untouched_legs(self, bound_before: dict[int, float],
                             entry_id: str | None = None, placed: int = 1 << 60) -> None:
        """Withdraw the exit orders of the entries a close left at their full quantity.

        The calls keep their place and their slice of the entry; the orders come back
        with the next ``strategy.exit`` call that covers the entry, whatever its id and
        also when it states nothing new, with the cancel of such a call, with a fill that
        cuts the entry, and a trailing one the moment its trail arms or moves (see
        :meth:`~SimPosition._return_moved_trails`). The close acts where the script states
        it: an entry an exit was stated for after the close is left alone. MEASURED on
        CAPITALCOM:EURUSD 30m, 2026-12-30, 1000-cycle random probes with and without
        ``process_orders_on_close``.

        :param bound_before: Bound quantity per binding ``seq`` before the close
        :param entry_id: Only entries of this id are judged; None judges all of them
        :param placed: Place of the close among the orders the script stated
        """
        untouched = {b.seq for b in self._entry_book
                     if bound_before.get(b.seq) == b.bound and b.seq < self._instant_seq
                     and b.stated <= placed
                     and (entry_id is None or b.entry_id == entry_id)}
        if untouched:
            for exit_order in list(self.exit_orders.values()):
                if (exit_order.entry_seq in untouched and not exit_order.consumed
                        and not exit_order.gap_committed
                        and exit_order.book_seq is None):
                    self._idle_leg(exit_order, exit_order.reserved_size, True)

    def _apply_mc_ghosts(self, check_price: float, for_short: bool) -> None:
        """
        Cut the trades opened since each live margin-call order fired.

        Under ``close_entries_rule='ANY'`` a margin call stays a live order until
        the position goes flat: every trade opened after it loses the margin-call
        size (capped at the trade's own size) at the first margin checkpoint that
        sees it, at that checkpoint's price plus slippage — whatever the account's
        margin state. Each live order cuts a trade once, and runs after the margin
        call of the same checkpoint.

        :param check_price: The checkpoint price
        :param for_short: True when the position is short
        """
        # MEASURED (BINANCE:BTCUSDT 30m, 2026-10-02, mc6 probe: long pyramid A+B
        # liquidated, then C, D, a second C, a partial close of A and E): each
        # later entry is cut by the margin-call size at its first checkpoint (the
        # bar open for a market entry), across pyramid adds and partial closes,
        # until a close_all flattens the position.
        fill_price = _margin_fill_price(check_price, for_short)
        sign = self.sign
        bar_index = int(lib.bar_index)
        cut = False
        for size, done in tuple(self._mc_ghosts):
            for trade in tuple(self.open_trades):
                if trade in done:
                    continue
                done.add(trade)
                if not self.open_trades:
                    break
                order = Order(None, -sign * min(size, abs(trade.size)),
                              order_type=_order_type_close, comment='Margin call')
                order.target_trade = trade
                order.is_market_order = False
                order.bar_index = bar_index
                self._fill_margin_call_order(order, fill_price)
                cut = True
        if cut:
            self._reattach_exits(check_price)

    def _arm_follow_up_call(self, closed_before: int, netprofit: float, cost: float,
                            quantity: float) -> None:
        """
        Judge the account again after a margin call and arm its follow-up order.

        TV judges the remaining position after EACH trade row the fill closed, the
        partial last one included, at the row's own fill price (slippage included)
        and with a net profit that still lacks the gain of the row just closed: it is
        booked one row late. The last row with a shortfall of at least one lot leaves
        an order of 4 times the cover, which fills at the bar's next checkpoint
        whatever the account looks like there. A follow-up can arm the next one.

        :param closed_before: Length of ``new_closed_trades`` before the margin call
        :param netprofit: Net profit before the margin call
        :param cost: Entry value of the position before the margin call (quantity * price)
        :param quantity: Size of the position before the margin call
        """
        # MEASURED on CAPITALCOM:EURUSD 30m at 10% margin: 8531 of 8531 trades over 18
        # probes (one to eight entries, tiny first entries, slippages of 0, 1, 3 and 10
        # ticks, a 0.001% commission, FIFO and ANY). With one trade cut, the cause of
        # the shortfall is the slippage alone. BINANCE:BTCUSDT 30m (Rocket Grid
        # Algorithm, 100% margin, no slippage) measured the same rule on 848 of 848
        # margin-call bars, where it reads as a walk over the entry costs.
        for_short = self.sign < 0.0
        margin_ratio = (lib._script.margin_short if for_short else lib._script.margin_long) / 100.0
        pv = _account_point_value()
        rfactor = syminfo._size_round_factor  # noqa
        capital = lib._script.initial_capital
        cover_lots = 0
        for trade in self.new_closed_trades[closed_before:]:
            size = abs(trade.size)
            quantity -= size
            cost -= size * trade.entry_price
            price = trade.exit_price
            value = quantity * price * pv
            profit = cost * pv - value if for_short else value - cost * pv
            shortfall = _margin_shortfall(capital + netprofit + profit, value * margin_ratio)
            if shortfall is not None:
                cover_lots = (_margin_cover_lots(shortfall, margin_ratio, price, pv)
                              or cover_lots)
            netprofit = trade.cum_profit
        if cover_lots:
            self._mc_follow_up = (int(lib.bar_index), for_short, cover_lots * 4 / rfactor)

    def _fill_refused_margin_call(self) -> None:
        """
        Give the margin call the last bar close refused its second turn, at the bar open.

        TV judges it once more by the account of that close, only the fill price is
        the open's, so it passes when the slipped open is low enough. It fills after
        the market orders of the open and covers what they left of the short; the margin
        check at the open follows.
        """
        # MEASURED on CAPITALCOM:EURUSD 30m, slippage 1 and 3, shorts whose bar closes on
        # its high, held or behind a close_all, a 50% close or a reversal. Once those
        # closed the short, TV fills it all the same and opens a long named "Margin
        # call"; that is a TradingView bug and is not copied.
        refused = self._mc_refused
        self._mc_refused = None
        if refused is None or refused[0] != int(lib.bar_index) - 1 or self.sign >= 0.0:
            return
        _, size, left, equity = refused
        fill_price = _margin_fill_price(self.o, True)
        margin_ratio = lib._script.margin_short / 100.0
        if _fill_margin_refused(equity, left * fill_price * _account_point_value() * margin_ratio):
            return
        self._fill_margin_call(min(size, abs(self.size)), fill_price)
        self._reattach_exits(self.o)

    def process_margin_call_at_close(self):
        """
        Check ``max_intraday_loss``, then the margin, at the bar close.

        Called from script_runner after the user script's main() completes.
        Liquidation is booked on the current bar at the close price, sized in lot
        units like the intrabar checkpoints.
        """
        # Margin is evaluated at every bar close: without this check the same
        # liquidation only fires at the next bar's open — one bar late, and at the
        # open price on gapped data (Hybrid 2026-05-07 02:00: TV trims 1.0 contract
        # at C=80898.0 on the 02:00 bar while the O/H/L walk points all pass the
        # margin comparison). Sized in lot units like every other checkpoint: a
        # sub-lot shortfall (the Hybrid case) trims one whole contract, a larger
        # one 4x its lots (MEASURED, BINANCE:BTCUSDT 30m, 2026-10-02, mc8 probe:
        # an 11-lot shortfall at C trims 44 lots, not the whole position).
        prev_count = len(self.new_closed_trades)
        self._mc_refused = None

        if self.open_trades and not self._check_intraday_loss(self.c):
            self._check_margin_call(self.c, for_short=self.sign < 0)

        initial_capital = lib._script.initial_capital
        for closed_trade in self.new_closed_trades[prev_count:]:
            try:
                closed_trade.cum_profit_percent = (
                                                          closed_trade.cum_profit / initial_capital) * 100.0
            except ZeroDivisionError:
                closed_trade.cum_profit_percent = 0.0

    @staticmethod
    def _resolve_deferred_qty(order: Order, fill_price: float) -> None:
        """Finalize a default-sized entry's quantity at its actual fill price.

        TradingView resolves percent_of_equity / cash default sizing of
        price-based (limit/stop) orders when the order EXECUTES, dividing the
        order's money budget by the per-unit cost at the real fill price. The
        budget itself — the money AND the quote-to-account rate that turns the
        fill price into an account-currency unit cost — is FROZEN at the close of
        the bar where the order was (last) placed or modified: an order resting
        for many bars keeps the placement-close equity, it is not re-marked at
        fill (measured on the
        Trendoscope corpus fork: a buy stop placed 12 bars before its fill
        sized off the placement bar's equity, reproduced one-shot by probe;
        an order re-placed every bar degenerates to prev-close equity, which
        is what earlier fill-time measurements saw). For those the
        placement-time size was only the margin-check estimate. A stop or a
        limit the open gapped through, and a limit already marketable when
        placed, is not re-priced: its caller passes the would-execute price
        frozen at placement (``Order.budget_price``). Market entries never defer:
        they keep the placement-close size computed in ``entry``
        (TV-probe-verified). The reversal flip component stays frozen from
        creation (TV computes the flip quantity at order creation time).

        MEASURED on the wild-corpus strategy "Breakout Trend Follower"
        (BINANCE:BTCUSDT 30m, a USD account on a USDT-quoted symbol, so the daily
        COINBASE:USDTUSD rate steps at every 00:00 bar): 12 of 580 entries sized
        one lot off while the FILL bar's rate converted the unit cost, ten of them
        on a 00:00 bar. Converting with the PLACEMENT bar's rate instead makes all
        580 exact — the rate rides with the frozen money, not with the fill.
        """
        order.deferred_qty = False
        budget = _default_entry_budget(float(fill_price), order.budget_pv)
        if budget is None:
            qty = lib._script.default_qty_value
        else:
            money = order.budget_money if order.budget_money is not None else budget[0]
            qty = money / budget[1]
        if not (0.0 < qty < math.inf):  # unsizable_qty
            order.size = 0.0
            return
        # TV-verified (BINANCE:ETHUSDT.P 15min, 2026-12-05): the quantity that
        # oca.reduce fills took off the order while it rested comes off the
        # quantity resolved here, at the fill, and off the WHOLE order: a
        # reduction larger than the money-sized part eats into the reversal
        # flip part instead of cancelling the order.
        # The reductions are fills, whole lots, so they come off in lot counts
        # after the money-sized part is floored: subtracting them from the raw
        # quotient first would let float dirt cost a lot that is still there.
        flip_extra = order.flip_extra
        if order.oca_reduced > 0.0:
            rfactor = syminfo._size_round_factor  # noqa
            money_lots = int(qty * rfactor) - round(order.oca_reduced * rfactor)
            flip_lots = round(flip_extra * rfactor)
            if money_lots < 0:
                flip_lots += money_lots
                money_lots = 0
            if money_lots + flip_lots <= 0:
                order.size = 0.0
                return
            unit = 1.0 / rfactor
            size = _size_units((money_lots + flip_lots) * unit * order.sign)
        else:
            size = _size_floor((qty + flip_extra) * order.sign)
        order.size = size

    def _entry_exceeds_margin_after_fill(self, order: Order, fill_price: float,
                                         base_size: float | None = None,
                                         base_equity: float | None = None) -> bool:
        """
        Check whether an entry's resulting position is affordable at its fill price.

        TV rejects the entry before filling when the position that would remain after
        the fill cannot be margined. Once an entry has filled, later open/high/low
        margin breaches are handled by the margin-call path.

        ``base_size``/``base_equity`` override the position size the fill adds to and
        the equity it is margined against (both default to the current values).
        Passing the bar-start size AND equity tests whether the order would have been
        affordable on its own — an over-margin caused only by a prior same-bar fill
        (which also shifts ``self.equity`` via its open P&L) is handled by the
        margin-call path, not a hard reject.
        """
        script = lib._script
        margin_percent = script.margin_short if order.sign < 0 else script.margin_long
        if margin_percent <= 0:
            return False

        pv = _account_point_value()
        margin_ratio = margin_percent / 100.0

        if base_size is None:
            base_size = self.size
        new_qty = abs(base_size + order.size)
        if new_qty == 0.0:
            return False

        equity = self.equity if base_equity is None else base_equity
        margin_needed = new_qty * fill_price * pv * margin_ratio
        # A pyramid add is judged against the account as it stood when the script
        # placed it: the equity and the held position's margin at that close, plus
        # the add's own margin at the fill price. MEASURED on TradingView
        # (CAPITALCOM:EURUSD 30m, 100% margin, 4 x 4080 market adds sized 0 to
        # 1.2 USD under the placement-close limit, longs and shorts, 1e5 and 5e3
        # capital): this law decides 16320/16320; the whole position at the fill
        # price against the equity there decides the shorts 2968/4080 and
        # 4068/4080 (their margin and their loss both grow with the price).
        # In the tick regime the comparison goes through the same money grid
        # (inference: the measured slack was at least 0.2 USD, wider than the grid).
        placed = order.placed_funds
        if (placed is not None and base_size == self.size and self.sign == order.sign
                and abs(self.size) == placed[2]):
            equity = placed[0]
            margin_needed = placed[1] + abs(order.size) * fill_price * pv * margin_ratio
        # In the tick regime (see _in_tick_regime) TV decides the fill on the
        # 10-significant-digit money grid, on the PERMISSIVE side (see
        # _fill_margin_refused): a shortfall inside the grid fills and the
        # margin-call path then trims the position (a sub-lot shortfall
        # liquidates one whole contract). Measured on BINANCE:BTCUSDT 30m, where
        # the grid unit is one tick from 1e7 USD: Hybrid 2025-06-12 22:30
        # (shortfall 0.0076 USD, 0.76 tick) FILLED + 1-contract MC at the open,
        # while one-shot initial_capital replicas 1.00 and 1.81 ticks short both
        # REJECTED. Measured on BYBIT:WIFUSDT.P 30m (mintick 1e-4, equity 1e6
        # USD = 1e10 ticks, grid unit 10 ticks): all ten entries the
        # creation-time gate admitted with the equity 0.1 to 1.9 ticks under the
        # cost filled at an open equal to the close; a one-tick comparison
        # refuses the 1.9-tick one, the float comparison all ten.
        # Below the tick regime TV rejects on a strict "margin exceeds equity":
        # a percent_of_equity entry sized at the signal close fills at the next
        # open, so a positive shortfall means the fill price rose above the
        # sizing price and the position no longer fits — TV rejects it (there is
        # no legitimate positive-shortfall fill; only the fill-price move can
        # create one). The tolerance is float noise only. Measured on
        # BINANCE:BTCUSDT 30m: Master Trend 2025-04-17 05:00 rejected at a
        # +0.00045 USD / 4.7e-10 relative shortfall (a 1-tick fill-open move
        # eating the mincontract rounding buffer), tighter than the earlier
        # corpus rejects at 1.75e-9..1.06e-7; the accumulated netprofit float
        # error over a full run stays ~1e-13 relative, so 1e-11 separates real
        # overages from noise.
        mintick = syminfo.mintick
        if _in_tick_regime(equity, mintick):
            return _fill_margin_refused(equity, margin_needed)
        return margin_needed - equity > abs(equity) * 1e-11

    def _cancel_same_bar_reversal_closes(self, entry_order: Order,
                                         stated: '_StatedPosition') -> None:
        """
        Cancel market closes made redundant by a same-bar opposite entry.

        A reversing ``strategy.entry`` is itself the close request for the current
        position. If that entry is rejected at its fill, TV does not then fill a
        same-bar ``strategy.close`` for the old position as a fallback.
        """
        if stated.size * entry_order.sign >= 0.0:
            return

        open_entry_ids = {entry_id for _seq, entry_id, _bound in stated.entries}
        for close_order in list(self.market_orders.values()):
            if close_order.order_type != _order_type_close:
                continue
            if close_order.bar_index != entry_order.bar_index:
                continue
            if close_order.sign != entry_order.sign:
                continue
            if close_order.order_id is None or close_order.order_id in open_entry_ids:
                self._remove_order(close_order)

    @staticmethod
    def _order_opens_exposure(order: Order, held: float) -> bool:
        """
        Tell whether filling ``order`` leaves a position that needs new margin.

        :param order: The order about to fill
        :param held: The signed position it meets
        :return: True if the fill opens, grows or flips the position
        """
        new_size = held + order.size
        if new_size == 0.0:
            return False
        if held == 0.0 or (new_size > 0.0) != (held > 0.0):
            return True
        return abs(new_size) > abs(held)

    def _detach_reversed_position_exits(self, entry_order: Order, held: float,
                                        gap_batch: list[Order]) -> None:
        """
        Withdraw the exit orders of a position whose reversal was rejected at its fill.

        A reversing market entry that was affordable when placed but can no longer
        be margined at its fill price is rejected whole: the old position stays
        open, yet TV has already withdrawn that position's ``strategy.exit``
        orders. They come back with the position's next margin call (see
        :meth:`_reattach_exits`) or when the script issues them again. MEASURED
        (BINANCE:BTCUSDT 30m, 100 % percent_of_equity, a long with a stop/limit
        bracket and a short entry three bars later): in 4 of 497 cycles the next
        open sits above the placement close by more than the lot-floor slack, the
        short never opens, and the long then rides through its own take-profit
        level to the cycle's ``strategy.close_all`` -- with and without
        ``from_entry`` on the bracket. The wild `VWAP Breakout Strategy + EMAs`
        long of 2025-03-04 05:30 likewise survives a bar whose low is below its
        stop and leaves at the levels the next signal sets.

        A bracket the same open gapped through is withdrawn too: it was queued
        behind the reversal as a market order, so it goes back to resting.

        :param entry_order: The rejected reversing entry
        :param held: The signed position it met
        :param gap_batch: The exit and entry orders this bar's open gapped through
        """
        if held * entry_order.sign >= 0.0:
            return
        for exit_order in self.exit_orders.values():
            if not self._has_bound(exit_order.order_id):
                continue
            if exit_order.is_market_order:
                if exit_order not in gap_batch:
                    continue
                self.market_orders.pop(_market_order_key(exit_order), None)
                exit_order.is_market_order = False
            exit_order.detached = True

    def _reattach_exits(self, price: float) -> None:
        """
        Bring withdrawn exit orders back after a margin call changed the position.

        A stop the price has already passed fills on the spot, at the margin
        call's own price. MEASURED on the wild `VWAP Breakout Strategy + EMAs`
        (BINANCE:BTCUSDT 30m, 2025-04-09 13:30): a short whose reversal was
        rejected two bars earlier walks through its 77235.97 stop untouched, is
        margin-called for 0.02688 at the bar high 77875.46, and "Exit Short"
        closes the remaining 1.39667 at that same 77875.46.

        :param price: The price the margin call was checked at
        """
        if not self.exit_orders:
            return
        slippage_amount = syminfo.mintick * lib._script.slippage
        for exit_order in list(self.exit_orders.values()):
            if not exit_order.detached:
                continue
            exit_order.detached = False
            stop = exit_order.stop
            if stop is None or self.size == 0.0 or exit_order.sign == self.sign:
                continue
            if (price >= stop) if self.sign < 0 else (price <= stop):
                exit_order.filled_by_type = 'loss'
                self.fill_order(exit_order, price - self.sign * slippage_amount)

    def _check_low_stop(self, order: Order) -> bool:
        """ Check low stop """
        if order.stop is None:
            return False
        if self._exit_awaits_entry(order):
            return False
        # Stop order (size < 0) triggers when price falls to stop level
        if order.size < 0 and (trigger := self._stop_trigger(order)) >= self.l:
            p = min(self._leg_start, trigger)
            if order.stop_limit is not None:
                if not self._trigger_stop_limit(order, p):
                    return False
                order.filled_by_type = 'profit'
                self.fill_order(order, p)
                return True
            slippage = lib._script.slippage
            if slippage > 0:
                p -= syminfo.mintick * slippage
            order.filled_by_type = 'loss'
            self.fill_order(order, p)
            return True
        return False

    def _check_low(self, order: Order) -> bool:
        """ Check low limit """
        if order.limit is not None:
            if self._exit_awaits_entry(order):
                return False
            # Long limit order (size > 0) triggers when price falls to limit level
            if order.size > 0 and (trigger := self._limit_trigger(order)) >= self.l:
                p = self._limit_fill_from(order, self._leg_start, trigger)
                order.filled_by_type = 'profit'
                self.fill_order(order, p)
                return True
        return False

    def _check_close_leg_down(self, order: Order) -> bool:
        """Fill on the closing descent (high -> close) of the intrabar walk.

        Only an order that became active mid-bar can still be pending here — an
        exit whose entry filled on an earlier leg. The segment starts at the
        bar's high, so fills land exactly at the level (no open-gap
        clamp like :meth:`_check_low` applies).
        """
        if self._exit_awaits_entry(order):
            return False
        # Long limit (buy back) triggers when price falls to the limit level
        if (order.limit is not None and order.size > 0
                and self._verified(order, level := self._close_leg_trigger(order, False, False))
                >= self.c):
            order.filled_by_type = 'profit'
            self.fill_order(order, level)
            return True
        # Sell stop triggers when price falls to the stop level
        if (order.stop is not None and order.size < 0
                and (trigger := self._close_leg_trigger(order, True, False)) >= self.c):
            p = trigger
            if order.stop_limit is not None:
                if not self._trigger_stop_limit(order, p):
                    return False
                order.filled_by_type = 'profit'
                self.fill_order(order, p)
                return True
            slippage = lib._script.slippage
            if slippage > 0:
                p -= syminfo.mintick * slippage
            order.filled_by_type = 'loss'
            self.fill_order(order, p)
            return True
        return False

    def _set_bar_spread(self, ask: _AskOHLC | None) -> None:
        """Price the spread at the nodes of the bar (or sub-bar) about to be walked.

        A node's spread is the ask minus the bid at that point of the bar: the
        feed's quoted ask side where the bar has one, ``syminfo.avg_spread`` on
        every node otherwise. Called after :attr:`~SimPosition.o` .. :attr:`~SimPosition.c`
        hold the bar's tick-rounded prices, which are the bid side.

        :param ask: The bar's ask side, or ``None`` when it is not quoted.
        """
        spread_type = lib._script.spread_type
        if spread_type == _spread.none:
            self._spread_nodes = None
            return
        self._spread_opposite = spread_type == _spread.opposite
        # Optional: set only when the provider supplies it
        avg = getattr(syminfo, 'avg_spread', None)
        fallback = float(avg) if isinstance(avg, (int, float)) and avg > 0.0 else 0.0
        if ask is None or ask.close != ask.close:
            self._spread_nodes = (fallback, fallback, fallback, fallback) if fallback else None
            return
        o, h, l, c = self.o, self.h, self.l, self.c
        # A missing ask node takes the fallback; a crossed quote charges nothing.
        s_open = max(ask.open - o, 0.0) if ask.open == ask.open else fallback
        s_high = max(ask.high - h, 0.0) if ask.high == ask.high else fallback
        s_low = max(ask.low - l, 0.0) if ask.low == ask.low else fallback
        s_close = max(ask.close - c, 0.0)
        near, far = (s_high, s_low) if h - o < o - l else (s_low, s_high)
        self._spread_nodes = (s_open, near, far, s_close)

    def _node_spread(self) -> float:
        """Spread at the node of the bar the walk stands on.

        Between two nodes the spread is not known, so a leg takes the spread of
        the node it runs to. The close pass prices at the close node, whatever
        node the walk last stood on.

        :return: The ask minus the bid there, zero when no spread is charged.
        """
        nodes = self._spread_nodes
        if nodes is None:
            return 0.0
        node = 3 if self._spread_at_close else self._walk_node
        return nodes[node] if 0 <= node <= 3 else nodes[0]

    def _trigger_shift(self, order: Order, stop: bool) -> float:
        """How far below its own price an order triggers on the bid-side path.

        The walk follows the bid. An order the ask triggers reaches its price
        when the bid is one spread lower. Limit orders are triggered by the side
        they trade on: a buy limit by the ask, a sell limit by the bid. Stop
        orders follow ``spread_type``: ``trade`` triggers them on the side they
        trade on like limits, ``opposite`` on the other side, so a buy stop by
        the bid and a sell stop by the ask.

        :param order: The order whose level is checked.
        :param stop: True for the order's stop level, False for its limit level.
        :return: The spread to subtract from the level, zero when the bid triggers it.
        """
        if self._spread_nodes is None:
            return 0.0
        if (order.size > 0.0) == (stop and self._spread_opposite):
            return 0.0
        return self._node_spread()

    def _stop_trigger(self, order: Order) -> float:
        """Bid-side price at which the stop level of ``order`` triggers."""
        stop = order.stop
        assert stop is not None
        return stop - self._trigger_shift(order, True)

    @staticmethod
    def _limit_pass(order: Order) -> float:
        """How far the price must trade past a limit level before the limit fills.

        ``backtest_fill_limits_assumption = N`` makes a limit fill only once the
        market moved N ticks past its level in the favourable direction.
        MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-16, N = 0..3,
        8122 one-bar limit orders each, entries and ``strategy.exit`` take-profits,
        no exception): with T the level moved N ticks in the favourable direction,
        an open at or past T fills at the open, a path reaching T (T included)
        fills at the limit level, and a price past the level by fewer than N
        ticks fills nothing -- an open 1..N-1 ticks past the level is no gap
        fill, the path must still reach T.

        :param order: A limit order (or an order with a limit leg).
        :return: The signed offset from the level to T: negative for a buy limit,
            positive for a sell limit, zero when the assumption is off.
        """
        ticks = lib._script.backtest_fill_limits_assumption
        if not ticks:
            return 0.0
        offset = syminfo.mintick * ticks
        return -offset if order.size > 0.0 else offset

    def _verified(self, order: Order, price: float) -> float:
        """The price at which a limit whose level sits at ``price`` is verified.

        The level moved by :meth:`_limit_pass`, back on the tick grid when it
        lands within 1e-4 tick of it (the bar prices are grid prices, so a level
        exactly N ticks from the low is reached, as TradingView reaches it in
        every measured case; see :func:`_price_round` for the 1e-4 width).

        :param order: The limit order.
        :param price: Its bid-side level (or a price in the same space).
        :return: The verification threshold, ``price`` itself when the
            assumption is off.
        """
        offset = self._limit_pass(order)
        if not offset:
            return price
        return _snap_to_tick(price + offset)

    def _limit_level(self, order: Order) -> float:
        """Bid-side price a limit fills at when the path reaches its trigger."""
        limit = order.limit
        assert limit is not None, "only an order with a limit reaches its limit level"
        return limit - self._trigger_shift(order, False)

    def _limit_trigger(self, order: Order) -> float:
        """Bid-side price at which the limit level of ``order`` triggers.

        It is the level itself unless ``backtest_fill_limits_assumption`` asks
        for verification (see :meth:`_limit_pass`); the fill price stays the
        level (:meth:`_limit_level`) or a gapping open (:meth:`_limit_fill_from`).
        """
        return self._verified(order, self._limit_level(order))

    def _limit_fill_from(self, order: Order, start: float, trigger: float) -> float:
        """Fill price of a limit the leg starting at ``start`` reached at ``trigger``.

        A leg that starts at or past the trigger (the bar or sub-bar open gapped
        through it) fills at its start; otherwise the limit fills at its level.
        Without verification this is the start clamped to the level.

        :param order: The limit order that triggered.
        :param start: Price the leg started at.
        :param trigger: The order's :meth:`_limit_trigger`.
        :return: The bid-side fill price.
        """
        if (start <= trigger) if order.size > 0.0 else (start >= trigger):
            return start
        return self._limit_level(order)

    def _close_leg_trigger(self, order: Order, stop: bool, rising: bool) -> float:
        """Bid-side trigger price of an order on the closing leg of the walk.

        The closing leg prices at the close node. When the spread there differs
        from the spread at the extreme the leg starts at, a level the ask crosses
        can shift behind the leg start: the order triggers right there, at the
        bar's low on a rising leg, at its high on a falling one.

        :param order: The order whose level is checked.
        :param stop: True for the order's stop level, False for its limit level.
        :param rising: True for the closing ascent (low -> close).
        :return: The bid-side price the order fills at on this leg.
        """
        level = order.stop if stop else order.limit
        assert level is not None
        shift = self._trigger_shift(order, stop)
        trigger = level - shift
        if shift > 0.0:
            return max(trigger, self.l) if rising else min(trigger, self.h)
        return trigger

    def _buy_spread(self, order: Order) -> float:
        """Spread a buy fill pays on top of the bid-side price the walk found.

        Every price the walk fills at is a bid. A buy trades on the ask, one
        spread higher. A buy limit or a buy stop the ask triggers was found one
        spread below its level, so it fills at its level. A sell fills on the
        bid side as it is.

        :param order: The order about to fill.
        :return: The spread at the node the walk stands on, zero when none applies.
        """
        if order.size <= 0.0:
            return 0.0
        return self._node_spread()

    def _path_price(self, node: int) -> float:
        """Price of a node of the bar's assumed path.

        The emulator walks open -> the extreme nearest it -> the other extreme ->
        close, and a calc_on_order_fills re-execution sees it standing on one of
        those nodes: the one :attr:`~SimPosition._coof_cursor` names.

        Measured 2026-08-15 on BINANCE:BTCUSDT 30m with a body whose only way
        into a position is a stop placed 0.3% off the close — so its fill is
        provably never at the open. All 1087 entries, both sides, no exception:
        the pass the fill triggers marks the open position at the extreme that
        ends the leg the stop filled on (the high for a buy stop, the low for a
        sell stop), NOT at the bar open and NOT at the stop price itself. Where
        the cursor goes from there is decided by the runner's COOF loop.
        """
        if node <= 0:
            return self.o
        if node >= 3:
            return self.c
        near, far = (self.h, self.l) if self._raw_h - self._raw_o < self._raw_o - self._raw_l else (self.l, self.h)
        return near if node == 1 else far

    def _raw_path_price(self, node: int) -> float:
        """The price of :meth:`_path_price` before tick rounding."""
        if node <= 0:
            return self._raw_o
        if node >= 3:
            return self._raw_c
        rising = self._raw_h - self._raw_o < self._raw_o - self._raw_l
        return self._raw_h if rising == (node == 1) else self._raw_l

    def _mark_to_last_fill(self, price: float | None = None) -> None:
        """Reprice the emulator for a calc_on_order_fills re-execution.

        A COOF body execution sees the broker emulator AT THE POINT OF THE BAR
        IT HAS REACHED, not at the bar close: a default-sized market entry it
        places is sized — and the equity it reads is marked — there. Measured
        2026-08-13 on SUPERTREND ATR WITH TRAILING STOP LOSS (BINANCE:BTCUSDT
        30m), whose 2026-06-24 11:30 COOF re-entry sizes at 62382.48 where the
        bar close 62921.19 gives one lot step less; and 2026-08-15 on Hull
        Moving Average Swing Trader, where the entry a pass places is sized at
        the very price that pass fills it at. Which point of the bar that is,
        is decided by :attr:`~SimPosition._coof_cursor` and :meth:`_path_price`.
        ``process_orders`` re-anchors ``c`` and the open P&L to the bar close at
        the start of the next pass, so nothing needs undoing.

        On the magnified path real sub-bars replace the assumed one and there is
        no cursor: a fill-triggered pass marks at the last fill, while a
        ``calc_on_every_history_tick`` pass — which owes nothing to a fill —
        passes the sub-bar it stands at the end of as ``price``.

        :param price: Explicit mark price, overriding both the cursor's path
            node and the last fill.
        """
        self.c = (price if price is not None
                  else self._path_price(self._coof_cursor) if self._coof_cursor >= 0
                  else self._last_fill_price)
        self._raw_c = (self._raw_path_price(self._coof_cursor)
                       if price is None and self._coof_cursor >= 0 else self.c)
        if self.size != 0.0:
            self.openprofit = self.size * (_tick_snap(self.c) - self.avg_price) * _account_point_value()

    def process_orders(self, coof: bool = False):
        """
        Process orders

        :param coof: This pass belongs to a ``calc_on_order_fills`` bar, which
            re-runs the body after every fill: the walk stops at the end of the
            first leg that fills anything (see :meth:`_process_limit_stop_orders`),
            so the next pass stands where TradingView's re-execution does.
        """
        # We need to round to the nearest tick to get the same results as in TradingView.
        # ``lib.math._round_to_tick_grid`` is inlined here (this preamble runs every bar):
        # OHLC are always plain floats at this point.
        # The expression shape must stay ``int(x / mintick + 0.5) * minmove / pricescale``
        # (left to right) — see the bit-parity note in ``lib/math.py``.
        mintick = syminfo.mintick
        minmove = syminfo.minmove
        pricescale = syminfo.pricescale
        self._raw_o, self._raw_h, self._raw_l, self._raw_c = lib.open, lib.high, lib.low, lib.close
        self.o = int(lib.open / mintick + 0.5) * minmove / pricescale
        self.h = int(lib.high / mintick + 0.5) * minmove / pricescale
        self.l = int(lib.low / mintick + 0.5) * minmove / pricescale
        self.c = int(lib.close / mintick + 0.5) * minmove / pricescale
        self._set_bar_spread(lib._ask_bar)

        # The path walk restarts with the bar; the COOF passes of one bar share it.
        if self._coof_cursor < 0:
            self._path_node = 0

        self.drawdown_summ = self.runup_summ = 0.0
        self.new_closed_trades.clear()
        # Undo any immediate close a COOF trial body run enqueued (position-side
        # analog of the restored ``var`` state); no-op in the common case.
        self._discard_deferred_immediate_closes()

        # Idle fast path: with no open position and no pending orders every phase
        # below is a provable no-op (each loop iterates an empty container, every
        # ``_check_margin_call`` early-returns on ``not open_trades``) except the
        # trading-day rollover and the post-bar risk rules — run just those two.
        if (not self.open_trades and not self.entry_orders and not self.exit_orders
                and not self.market_orders and not self.orderbook.price_levels
                and self._mc_refused is None):
            if self._roll_trading_day():
                return
            if (self.risk_max_drawdown_value is not None
                    or self.risk_max_cons_loss_days is not None):
                self._enforce_post_bar_risk()
            return

        # If the order is open → high → low → close or open → low → high → close. The prices
        # before tick rounding decide. MEASURED on NASDAQ:AAPL 30m, 2027-01-01: an open of
        # 70.21, a high of 70.385 and a low of 70.02625 run to the high first, though the
        # rounded high and low are both 18 ticks away.
        ohlc = self._raw_h - self._raw_o < self._raw_o - self._raw_l

        # A calc_on_order_fills re-execution does not get the bar open again: the
        # emulator has already walked part of the bar, so the market order it
        # placed fills at the node the walk has reached — the same node the body
        # is marked at, see ``_path_price``. Measured on the wild script
        # `Hull Moving Average Swing Trader` (BINANCE:BTCUSDT 30m), whose body
        # closes and re-enters on every pass, over all 590 of its four-entry bars
        # with no exception: the four in-bar fill moments price at
        # ``open, open, near, far`` — where ``near`` is the extreme the path
        # visits first, the same one ``ohlc`` above selects. (The orders the
        # definitive execution places fill at the NEXT bar's open, which is what
        # already happens.)
        self._walk_node = self._coof_cursor if self._coof_cursor > 0 else 0
        self._market_fill_price = (self._path_price(self._coof_cursor)
                                   if self._coof_cursor >= 0 else self.o)

        cursor = self._coof_cursor
        if coof:
            fills = self._fill_counter
            self._process_at_bar_open()
            self._process_limit_stop_orders(
                ohlc, first_leg=cursor + 1,
                last_leg=cursor + 1 if self._fill_counter != fills else 3,
                coof=True)
        else:
            self._process_at_bar_open()
            # A ``calc_on_every_history_tick`` pass walks its own leg again
            self._process_limit_stop_orders(ohlc, first_leg=cursor if cursor > 1 else 1)
        # A halt a fill on the closing leg triggered closes at the close
        self._apply_drawdown_halt()
        self._finalize_bar_pnl()
        if (self.risk_max_drawdown_value is not None
                or self.risk_max_cons_loss_days is not None):
            self._enforce_post_bar_risk()
        self._finalize_new_closed_trades()

    def _roll_trading_day(self) -> bool:
        """Roll the intraday risk anchors when the bar enters a new trading day.

        ``time_tradingday`` is session-aware: for overnight sessions (forex,
        futures) the day rolls at the session open (e.g. 17:00 ET), not at
        calendar midnight — matching TradingView's intraday risk reset. For
        24/7 crypto and intraday stock sessions it collapses to the calendar
        day in the exchange timezone, so those symbols are unaffected.

        :return: True when the ``max_cons_loss_days`` halt fired — the caller
            must stop processing the bar's orders.
        """
        # Statically a value (module_property), at runtime still the function
        current_trading_day = int(lib.time_tradingday())
        self._release_intraday_halt(current_trading_day)
        if current_trading_day == self.risk_last_trading_day:
            return False
        current_equity = float(self.equity)
        # Roll over consecutive-loss-day count for ``strategy.risk.max_cons_loss_days``.
        # On the very first bar we have no prior day to compare against — initialise
        # the trailing-equity anchor without touching the loss-day counter.
        if self.risk_last_trading_day != -1:
            if current_equity < self.risk_last_day_equity:
                self.risk_cons_loss_days += 1
            else:
                self.risk_cons_loss_days = 0
        self.risk_last_day_equity = current_equity
        # Anchor for ``strategy.risk.max_intraday_loss``, captured at every day's open; the
        # orders filling there move it once more (see _process_at_bar_open).
        self.risk_intraday_start_equity = self._equity_at(self.o)
        self.risk_last_trading_day = current_trading_day
        self.risk_intraday_filled_orders = 0
        # ``max_cons_loss_days`` becomes known the moment the day rolls
        # over — halt now rather than at bar end so the new day's queued
        # entries cannot fill at this bar's open.
        if self._is_max_cons_loss_days_breached() and not self.risk_halt_trading:
            self._trigger_risk_halt(
                "Max consecutive loss days reached", self.o,
            )
            return True
        return False

    def _settle_market_orders(self, market: list[Order], stated: _StatedPosition, base: float,
                              at_open: bool, gapped: list[Order]) -> None:
        """Settle the quantities of the market orders of one instant, and refuse what cannot fill.

        :param market: The market orders, in the order they were stated
        :param stated: The position they meet, moved on by each of them
        :param base: The price of the instant
        :param at_open: The bar open; False for the close pass
        :param gapped: The orders a level of theirs triggered at the same instant
        """
        script = lib._script
        slippage = syminfo.mintick * script.slippage
        both_sides = len(market) > 1 and len({order.sign for order in market}) > 1
        for order in market:
            if order.cancelled or order.detached:
                continue
            price = base + slippage * order.sign
            if order.order_type is _order_type_close:
                if not stated.meet(order):
                    self._remove_order(order)
                    continue
                order.gap_committed = both_sides
            else:
                if self._is_intraday_filled_cap_reached():
                    self._remove_order(order)
                    continue
                if (order.order_type is _order_type_entry
                        and order.limit is None and order.stop is None):
                    if stated.size * order.sign > 0.0:
                        if script.pyramiding <= len(stated.entries):
                            self._remove_order(order)
                            continue
                    elif stated.size != 0.0 and not order.skip_flip:
                        order.size -= stated.size
                    if order.size == 0.0:
                        # Closing-leg-only reversal marker whose opposite position
                        # is already gone: nothing left to close.
                        self._remove_order(order)
                        continue
                if (order.order_type is _order_type_entry
                        and self._refuse_entry(order, price, stated, at_open, gapped)):
                    continue
                if not self._admit_exposure(order, price + self._buy_spread(order), stated.size,
                                            stated.equity, stated.start_size,
                                            stated.start_equity):
                    self._remove_order(order)
                    continue
                size = stated.size + order.size
                if stated.size * size < 0.0 and not self._is_direction_allowed(
                        1.0 if size > 0.0 else -1.0):
                    # "long exit trades will be made instead of reverse trades"
                    order.size = -stated.size
            order.settled = True
            stated.fill(order, price, self, base)

    def _refuse_entry(self, order: Order, price: float, stated: _StatedPosition, at_open: bool,
                      gapped: list[Order]) -> bool:
        """Remove an entry the account cannot margin at its fill price.

        :param order: The entry order
        :param price: Its fill price
        :param stated: The position it meets
        :param at_open: The bar open; False for the close pass
        :param gapped: The orders a level of theirs triggered at the same instant
        :return: True if the order was removed
        """
        size = stated.size
        # Same-bar opposite entry reversing a position OPENED earlier in
        # this same bar-open cycle: TV margins BOTH legs at once (the
        # closing leg's margin is not freed before the opening leg is
        # gated), so the reversing entry is rejected -- the first entry's
        # position is kept -- when old + new margin exceeds equity.
        # Verified with a live TradingView probe on BINANCE:BTCUSDT: a
        # same-bar 0.9 BTC pair (~55% equity each leg) rejects the flip,
        # while a PRIOR-bar reversal at the same size fills (its close
        # frees margin first -- the normal net check below handles that).
        if at_open and size * stated.entry_sign > 0.0 and order.sign == -stated.entry_sign:
            script = lib._script
            pv = _account_point_value()
            ratio_old = (script.margin_short if size < 0 else script.margin_long) / 100.0
            ratio_new = (script.margin_short if order.sign < 0 else script.margin_long) / 100.0
            old_margin = abs(size) * price * pv * ratio_old
            new_margin = abs(size + order.size) * price * pv * ratio_new
            if (old_margin + new_margin) - stated.equity > abs(stated.equity) * 1e-11:
                self._cancel_same_bar_reversal_closes(order, stated)
                self._remove_order(order)
                return True
        if not self._entry_exceeds_margin_after_fill(order, price, size, stated.equity):
            return False
        if at_open:
            # The new leg of a reversal -- an opposite-direction entry processed after a
            # same-bar close has already flattened the previous position -- is NOT rejected:
            # TV fills it and lets the bar-open margin call trim the over-margin excess to a
            # viable remainder.
            if stated.closed and order.sign * stated.start_size < 0.0:
                return False
            # A same-direction entry that fits against the bar-start position
            # and only over-margins because a prior same-bar entry already
            # filled (a pyramid stack) is likewise filled + margin-call trimmed,
            # not hard-rejected: it cleared its placement-time margin check.
            if size != stated.start_size and not self._entry_exceeds_margin_after_fill(
                    order, price, base_size=stated.start_size, base_equity=stated.start_equity):
                return False
            self._cancel_same_bar_reversal_closes(order, stated)
            self._detach_reversed_position_exits(order, size, gapped)
        self._remove_order(order)
        return True

    def _fill_instant(self, market: list[Order], triggered: list[tuple[Order, _Trigger]],
                      base: float, at_open: bool,
                      rescan: _Callable[[], list[tuple[Order, _Trigger]]]) -> None:
        """Fill everything that executes at one price: the bar open, or the close of the bar.

        :param market: The market orders, in the order they were stated
        :param triggered: The orders the price triggered, with the level it reached
        :param base: The price of the instant
        :param at_open: The bar open; False for the close pass
        :param rescan: Finds the exit legs triggered once something has filled
        """
        stated = _StatedPosition(self)
        gapped = [order for order, _trigger in triggered]
        if market:
            self._settle_market_orders(market, stated, base, at_open, gapped)
        kinds: dict[int, _Trigger] = {}
        stops: dict[float, list[Order]] = {1.0: [], -1.0: []}
        limits: list[Order] = []
        known: list[Order] = []
        self._stops_waiting = waiting = set()
        self._instant_seq = self._entry_seq + 1

        def _queue(order: Order, trigger: _Trigger) -> None:
            kinds[id(order)] = trigger
            known.append(order)
            if trigger == 'limit':
                limits.append(order)
            else:
                stops[order.sign].append(order)
                waiting.add(id(order))

        def _place(order: Order) -> tuple[float, float, int]:
            """Where a triggered order stands among those of its kind, as of now."""
            trigger = kinds[id(order)]
            level = (order.limit if trigger == 'limit' else order.stop if trigger == 'stop'
                     else order.trail_stop if order.trail_triggered else base) or 0.0
            return abs(base - level), level, (
                order.trail_seq if trigger == 'trailing' else order.stop_seq
                if trigger == 'stop' else order.act_seq)

        def _gather() -> None:
            for leg, trigger in rescan():
                if id(leg) in kinds:
                    continue
                _queue(leg, trigger)
                if trigger != 'limit' and leg.order_id is not None:
                    self._commit_leg(leg)

        for order, trigger in triggered:
            _queue(order, trigger)
        carried = {side: [leg for leg in stops[side]
                          if leg.exit_id is not None and leg.order_id is not None
                          and not leg.detached] for side in stops}
        slippage = syminfo.mintick * lib._script.slippage
        outlasting: set[int] = set()
        fills = self._fill_counter
        while True:
            for side in (1.0, -1.0):
                legs = carried[side]
                for order in market:
                    if order.sign != side or order.cancelled or order.detached:
                        continue
                    if order.gap_committed and self._is_intraday_filled_cap_reached():
                        order.gap_committed = False
                    price = base + slippage * side
                    if legs:
                        self._fill_ahead_of_stops(
                            order, lambda o=order, p=price: self.fill_order(o, p), legs, outlasting)
                    else:
                        self.fill_order(order, price)
                if legs:
                    self._lock_stops(legs, outlasting)
                    carried[side] = []
                queue = stops[side]
                while queue:
                    order = min(queue, key=_place)
                    queue.remove(order)
                    waiting.discard(id(order))
                    self._fill_triggered(order, kinds[id(order)], base, stated, at_open, gapped)
                if self._fill_counter != fills:
                    fills = self._fill_counter
                    _gather()
            market = []
            if stops[1.0] or stops[-1.0]:
                continue
            if not limits:
                break
            batch, limits = limits, []
            while batch:
                order = min(batch, key=_place)
                batch.remove(order)
                self._fill_triggered(order, 'limit', base, stated, at_open, gapped)
            if self._fill_counter != fills:
                fills = self._fill_counter
                _gather()
        self._stops_waiting = set()
        self._instant_seq = math.inf
        for order in self.exit_orders.values():
            order.gap_committed = False

    def _fill_triggered(self, order: Order, trigger: _Trigger, base: float,
                        stated: _StatedPosition, at_open: bool, gapped: list[Order]) -> None:
        """Fill an order one of its levels triggered at the price of the instant.

        :param order: The order
        :param trigger: The level the price reached
        :param base: The price of the instant
        :param stated: The account as the bar started, for the margin rules
        :param at_open: The bar open; False for the close pass
        :param gapped: The orders a level of theirs triggered at the same instant
        """
        if order.cancelled or order.detached:
            return
        script = lib._script
        # A gap-triggered stop is slipped against the order direction; a gap-triggered limit
        # is not. Being filled here as a market order does not cost a limit its price
        # guarantee: it fills at its own level or better, clamped to the open, exactly like
        # the intrabar `_check_high` / `_check_low` walk it never reached.
        # Measured on CME_MINI:ES1! 30m over 30575 bars with slippage 0 vs 1:
        # all 3057 gapped exits and 3058 gapped entries landed on the bar open
        # and the setting moved none of them.
        price = base
        if trigger != 'limit':
            price += syminfo.mintick * script.slippage * order.sign
        elif at_open and order.limit is not None:
            limit = self._limit_level(order)
            price = max(limit, base) if order.size < 0 else min(limit, base)

        # Settle a default-sized order's quantity at its fill price first,
        # so the entry margin check below judges the real fill, not the
        # estimate. A stop the open gapped through is the exception: it is
        # sized at the price it would have executed at when placed -- its
        # stop level, or the placement close when that was already past
        # the level -- slipped, not at the open it fills at. MEASURED
        # (CAPITALCOM:BTCUSD 60, slippage 3, ~7800 trades per probe), the
        # same for strategy.entry and strategy.order: stop one tick above
        # close, gapped fills -> stop+slip in every case, 1128 of them fit
        # nothing else; stop below close -> close+slip in every case,
        # stop+slip in 2.
        # A limit the open gapped through, or one already past the close
        # when placed, is sized the same way without slippage: at its limit
        # level, or at the placement close. TV-verified (2026-12-05), with
        # strategy.entry and strategy.order, long and short, with and
        # without an OCA group: BINANCE:ETHUSDT.P 15min, 398/398 marketable
        # limits at the placement close (100 of them off the open);
        # NASDAQ:TSLA 15min, 50/50 overnight gaps through the level at the
        # level, never at the open.
        # A stop-limit is sized at that frozen price wherever it fills (see
        # ``_stop_limit_sizing_price``).
        if at_open and order.deferred_qty:
            sizing_price = price
            if order.triggered_stop is not None:
                sizing_price = _stop_limit_sizing_price(order, price)
            elif order.budget_price is not None and trigger == 'limit':
                sizing_price = order.budget_price
            elif trigger == 'stop' and order.limit is None and order.budget_price is not None:
                sizing_price = order.budget_price + syminfo.mintick * script.slippage * order.sign
            self._resolve_deferred_qty(order, sizing_price)
            if order.size == 0.0:
                self._remove_order(order)
                return
        if order.order_type is _order_type_entry:
            stated.follow(self)
            if self._refuse_entry(order, price, stated, at_open, gapped):
                return
        order.filled_by_type = _fill_kinds[trigger]
        fills = self._fill_counter
        self.fill_order(order, price)
        if self._fill_counter != fills and order.order_type is _order_type_close:
            stated.closed = True

    def _process_at_bar_open(self):
        """Phase 1: Process orders at bar open — gap detection, market fills, margin."""
        self._tick_seq = self._entry_seq + 1
        previous_day = self.risk_last_trading_day
        if self._roll_trading_day():
            return
        if self._intraday_loss_due:
            self._intraday_loss_due = False
            if self.open_trades and not self.risk_halt_trading:
                self._close_at_intraday_loss(self.o)
                # The day of the close that reached the limit is the one that is over
                self.risk_halt_day = previous_day
                self._release_intraday_halt(self.risk_last_trading_day)

        # Drop an exit leg left behind by an entry order that never opened. A leg
        # issued against a PENDING entry carries no ``entry_seq``; once that order
        # is gone -- cancelled, or margin-rejected -- it has nothing to close, and
        # TradingView does not let it reach the position an OLDER entry of the same
        # id still holds. MEASURED on the wild `How to use Leverage and Margin in
        # PineScript` reference (BINANCE:BTCUSDT 30m, 2025-04-02 08:30): TV closes
        # the single open trade in ONE fill while the orphan leg split it in two.
        # A call without ``from_entry`` outlives the leg and covers the next entry with
        # a new one (see _cover_entry); the leg of a call with ``from_entry`` stays and
        # waits for the next entry of that id, until the script cancels it.
        if self.exit_orders:
            for order in list(self.exit_orders.values()):
                if (order.is_market_order or order.entry_seq is not None or order.named_entry
                        or order.order_id in self.entry_orders):
                    continue
                self._remove_order(order)

        # Skip market exit order processing if there's no open position (TradingView behavior)
        if not self.open_trades and self.exit_orders:
            # Remove orphan exit orders when position is flat. An exit is orphan
            # when its ``order_id`` (the ``from_entry`` it was bound to) no longer
            # has a pending entry — the entry was cancelled, margin-rejected, or
            # never existed. Pending entries (limit/stop/market) keep their exits
            # alive so the stop/limit fires once the entry fills.
            for order in list(self.exit_orders.values()):
                if not order.is_market_order:
                    if order.order_id in self.entry_orders or (
                            order.entry_seq is None and order.named_entry):
                        continue
                    self._remove_order(order)

        # For exit orders, calculate limit/stop from entry price if ticks are specified
        self._resolve_filled_entry_exits()

        # Check for stop/limit orders that should be converted to market orders.
        # The leg that the gap triggered decides how the fill is priced below, so
        # it is carried over to the market loop instead of being re-derived there.
        triggered: list[tuple[Order, _Trigger]] = []
        # Everything already in the dict was queued on an EARLIER bar
        market = list(self.market_orders.values()) if self.market_orders else []
        # An empty book yields nothing, so the generator is skipped rather than
        # created and immediately exhausted — every bar of an open position with
        # no resting order passes here.
        scanned: set[int] = set()
        for order in (self.orderbook.iter_orders() if self.orderbook.price_levels else ()):
            # An order resting at two levels is yielded once per level, and a
            # triggered stop-limit can reappear at its limit level: judge it once.
            if id(order) in scanned:
                continue
            scanned.add(id(order))
            # Check if the order would be filled immediately (e.g. due to a gap)
            gap_trigger = self._check_already_filled(order)
            # A gapped trail is a stop: it goes before the limit of its own leg, and of two
            # gapped stops the one nearer the last price fills. MEASURED on
            # CAPITALCOM:EURUSD 30m, 2026-12-30, an exit with a trail and a limit behind the
            # market: by the trail in the 41 cycles whose open is at or beyond the trail's
            # stop, by the limit in the other 47.
            if order.trail_triggered and self._trail_gapped(order):
                stop, trail = order.stop, order.trail_stop
                if gap_trigger != 'stop' or stop is None or trail is None or (
                        (trail > stop) if order.size < 0 else (trail < stop)):
                    gap_trigger = 'trailing'
            if gap_trigger is not None:
                if order.detached:
                    continue
                if order.exit_id is not None:
                    # A leg issued against an entry order that has not filled yet
                    # protects nothing, even while older trades share its
                    # ``from_entry`` id (they carry legs of their own): it waits for
                    # its own entry like the level batch's ``_leg_locked_into_batch``.
                    # MEASURED on the wild `PercentX Trend Follower [Trendoscope]`
                    # reference (CAPITALCOM:EURUSD 30m, 2026-09-07 21:00): a reversing
                    # stop entry and three `ExitLong` legs gap through one level, and
                    # only the two legs of filled entries reopen under `ExitLong`.
                    if order.entry_seq is None:
                        continue
                    # Exit order gaps through — check if its bound entry still
                    # has open quantity on the ledger (the FIFO fill may have
                    # consumed its trade rows while the binding stays live)
                    has_open_trade = self._has_bound(order.order_id)
                    if not has_open_trade:
                        associated_entry = self.entry_orders.get(order.order_id)
                        if associated_entry is not None:
                            # Pending entry exists — defer exit, will fill after entry
                            continue
                        self._remove_order(order)
                        continue

                triggered.append((order, gap_trigger))

        for order, _trigger in triggered:
            order.is_market_order = True
            self.market_orders[_market_order_key(order)] = order

        self._bar_start_size = self.size
        self._bar_start_equity = float(self.equity)
        if market or triggered:
            first_seq = self._entry_seq + 1

            def _rescan() -> list[tuple[Order, _Trigger]]:
                """The exit legs the open triggers now that something has filled there."""
                self._resolve_filled_entry_exits()
                return [(leg, kind) for leg, _price, kind in self._triggered_legs([
                    (leg_, self._market_fill_price) for leg_ in self.exit_orders.values()
                    if not leg_.is_market_order and not self._exit_awaits_entry(leg_)],
                    first_seq)[0]]

            self._fill_instant(market, triggered, self._market_fill_price, True, _rescan)
            # Convert tick-based exit prices for entries that just filled this bar
            self._resolve_filled_entry_exits()

        if self.risk_max_intraday_loss_value is not None:
            if self.risk_last_trading_day != previous_day:
                # The day's anchor is taken once the orders waiting for its open have filled
                self.risk_intraday_start_equity = self._equity_at(self.o)
            elif self._check_intraday_loss(self._market_fill_price):
                return

        # Margin call check at OPEN — sized exactly like the intrabar (H/L)
        # liquidations: 4x the shortfall in lot units, and only when the
        # shortfall truncates below one lot does it fall back to closing a
        # single whole contract (the ``cover_lots == 0`` branch in the callee).
        # A sub-lot open overshoot (fill price a tick above the sizing price)
        # therefore still trims exactly 1.0 contract, while a multi-lot
        # overshoot trims the fractional cover TV's exported trades show
        # (BINANCE:BTCUSDT 30m RCI Strategy: a 90-lot open shortfall trims
        # 0.0038 BTC, not a whole contract). The sign gates mirror the callee's
        # own direction guards (a liquidation never reverses the position, so
        # the second direction stays a no-op after the first fires).
        if self._mc_refused is not None:
            self._fill_refused_margin_call()
        if self.sign < 0:
            self._check_margin_call(self.o, for_short=True)
        elif self.sign > 0:
            self._check_margin_call(self.o, for_short=False)

    def _walk_second_segment_trails(self, second_segment: list[Order], ohlc: bool,
                                    trail_close_leg: list[Order]) -> bool:
        """
        Walk the trailing legs still pending at the first extreme over the
        second segment (first extreme -> second extreme).

        Runs after the first extreme's margin-call checkpoints: a liquidation
        there trims the position before a trailing exit further along the path
        closes the rest.

        :param second_segment: The legs the first segment left pending, in the
            order the first segment walked them
        :param ohlc: The bar walks open -> high -> low -> close
        :param trail_close_leg: Collects the legs still pending after the
            second segment, for the closing-leg pass
        :return: True when a fill of the segment triggered a ``max_drawdown``
            halt, which closed the rest at that fill's node
        """
        if not second_segment:
            return False
        # Each trail walks the bar on its own (see the first segment's walk); the
        # path node the level walks stand on is theirs again afterwards
        spread = self._spread_nodes is not None
        node = self._walk_node
        for order in _trail_walk_order(second_segment, rising=not ohlc):
            if order.cancelled or order.filled_by_type is not None:
                continue
            if spread:
                self._walk_node = 0
            if self._process_trailing_stop(order, ohlc, phase=1) == _trail_pending:
                trail_close_leg.append(order)
        self._queue_moved_trails(second_segment, 2)
        self._walk_node = node
        return self._apply_drawdown_halt()

    def _process_limit_stop_orders(self, ohlc: bool, first_leg: int = 1, last_leg: int = 3,
                                   coof: bool = False):
        """Phase 2: Process limit/stop/trailing orders with margin checks at H/L.

        The bar's path has three legs: leg 1 runs from the open to the nearer
        extreme, leg 2 on to the other extreme, leg 3 (the closing leg) to the
        close. Leg ``k`` ends at path node ``k``.

        :param ohlc: True when the emulator walks open -> high -> low -> close.
        :param first_leg: First leg walked. A ``calc_on_order_fills``
            re-execution stands at a path node, and the legs up to it are
            history: an order the re-run body placed cannot fill on a price the
            bar reached before it. Measured on `Donchian Breakout Strategy`
            (BINANCE:BTCUSDT 30m, 2025-01-24 14:30, an open -> low -> high ->
            close bar): the stop entry fills on the rising leg, the re-run
            re-issues its ``strategy.exit`` stop at the completed bar's lower
            Donchian band, and TradingView KEEPS the position because the low is
            already past. Measured on `No Nonsense NNFX VP Strategy`
            (BINANCE:BTCUSDT 30m, 2025-01-06 02:00): a limit exit re-issued by
            the pass standing at the high does not fill on the rising leg that
            led there, TradingView keeps the trade to the next bar.
        :param last_leg: Last leg walked. A re-execution whose own market
            orders filled at its node walks only the leg ahead of it: that fill
            re-runs the body at the next node, before anything further along
            the path can fill.
        :param coof: The walk belongs to a ``calc_on_order_fills`` pass.

            It ends with the first leg that fills anything: TradingView re-runs
            the body after every fill, so the next re-execution stands at the
            end of that leg and the orders it places compete for the rest of
            the path. Measured on `No Nonsense NNFX VP Strategy` (2025-01-06
            02:00, an open -> low -> high -> close bar): the market entries the
            pass at the open places fill there, the pass at the low enters
            again, a limit exit then fills on the rising leg against the trades
            opened so far, and only then does the pass at the high enter.

            A pass standing at the nearer extreme walks the second leg from
            that extreme, not from the open: an order it places between the
            open and that extreme is still ahead of the price. Measured on
            CAPITALCOM:BTCUSD 30m (probe "COOF stepwise", 2025-12-02 05:00, an
            open -> high -> low -> close bar): a short entered at the high is
            covered by a buy limit above the open, and TradingView fills that
            limit at its own level on the way down.
        """
        # The order-book walks are gated on ``price_levels`` at each walk site
        # (re-checked, not hoisted — margin fills and trailing stops mutate the
        # book between walks); an empty book makes every walk yield nothing, so
        # skipping the generator is exactly behaviour-preserving. The margin
        # checks are gated on the position sign, mirroring the callee's own
        # direction guards — a mismatched direction is a guaranteed ``False``.
        # Trailing stops walk the assumed intrabar path themselves (arming,
        # water-mark ratchet and fill in chronological order), so they are
        # processed here rather than inside the level-indexed walk — but only
        # up to the first extreme. A fill on a later segment happens
        # chronologically AFTER the margin-call checkpoints at the extremes
        # before it, so the legs still pending at the first extreme walk the
        # second segment after that extreme's checkpoints
        # (:meth:`_walk_second_segment_trails`), and the ones still pending
        # after it are resumed at the closing-leg site below; walking them to
        # completion here would flatten the position before a margin call TV
        # fires at the adverse extreme. MEASURED on the wild `Hybrid: RSI +
        # Breakout + Dashboard` (CAPITALCOM:EURUSD 30m, 2025-01-08 08:00, an
        # open -> high -> low bar): a short entered at the open is liquidated
        # by 550 contracts at the high, and its near-zero trailing exit closes
        # the rest one tick below the open on the way down (343/343 such bars).
        # A closing fill at the open (or at the node a re-execution stands on) that
        # triggered a ``max_drawdown`` halt closes the rest right there, before
        # anything further along the path can fill.
        if self._apply_drawdown_halt():
            return
        trail_close_leg: list[Order] = []
        self._trail_hits.clear()
        # Trailing legs still waiting for their entry cannot be walked here: a
        # tick-based one has no ``trail_price`` to be indexed at yet, and an
        # explicit one is in the book but inactive. An entry filling intrabar
        # activates them mid-walk instead (see ``_activate_trails_on_fill``).
        trail_awaiting: set[Order] = set()
        # Anything spawned before the walk (a market entry filling at the open) is
        # already resolved and indexed, so the pre-walk below covers it.
        self._spawned_trail_legs.clear()
        self._triggered_stop_limits.clear()
        # Exit legs an entry fill activates on the FIRST leg: the walk that
        # follows is anchored at the open, so the stretch between the open and
        # the extreme just reached is theirs alone (see
        # :meth:`_walk_activated_brackets`).
        activated: list[Order] = []
        for order in (self.exit_orders.values() if self.exit_orders else ()):
            if ((order.trail_price is not None or order.trail_points_ticks is not None)
                    and not order.cancelled and self._exit_awaits_entry(order)):
                trail_awaiting.add(order)
        # Iterate a snapshot since fills mutate the order book; an order indexed at
        # several price levels is yielded once per level, so dedupe by identity.
        # The order the legs are walked in is the order their fills are BOOKED
        # in, and the book's price buckets say nothing about that: TradingView
        # settles them in the order the assumed path reaches their stops. So the
        # whole book is walked SEGMENT BY SEGMENT (open -> first extreme, then
        # first extreme -> second extreme) instead of each leg over both segments
        # in turn, with the activation slot ordering the legs a single segment
        # fills. MEASURED on the wild `MTF stochastic strategy` reference
        # (BINANCE:BTCUSDT 30m): 2025-02-16 12:00 fills two ratcheted short legs
        # at the open tick and a third at its own activation on the way down,
        # while 2025-05-13 18:00 fills the NEWER pyramid add's leg first, at the
        # low, and the older one at the high after it.
        second_segment: list[Order] = []
        if self._idle_exits:
            self._return_moved_trails(self.o, self._raw_o, 0)
            if first_leg <= 1 <= last_leg:
                self._return_moved_trails(*((self.h, self._raw_h) if ohlc else (self.l, self._raw_l)), 1)
        if self.orderbook.price_levels:
            seen: set[Order] = set()
            walk: list[Order] = []
            for order in self.orderbook.iter_orders():
                if order in seen or order.cancelled or order.trail_price is None:
                    continue
                seen.add(order)
                walk.append(order)
            # Each trail walks the bar on its own: with a spread charged, its open
            # tick fills at the open node, not where the previous trail stopped
            spread = self._spread_nodes is not None
            extreme = self.h if ohlc else self.l
            self._trail_span = ((min(self.o, extreme), max(self.o, extreme))
                                if first_leg <= 1 <= last_leg else None)
            # The trails of a ``calc_on_order_fills`` pass walk the legs of the pass like
            # every other order: they start at the node it stands on, and the legs after
            # the one that filled something are left to the next pass. MEASURED on
            # NASDAQ:AAPL 30m, 2027-01-02, trails issued with a market entry: 7725 trades.
            node = first_leg - 1 if coof and first_leg > 1 else 0
            if walk:
                self._tick_trails(walk, *((self._path_price(node), self._raw_path_price(node))
                                          if node else (self.o, self._raw_o)), node)
            if coof and not node:
                at_open = [order for order in walk
                           if order.trail_triggered and self._trail_gapped(order)]
                fills = self._fill_counter
                for order in at_open:
                    self._process_trailing_stop(order, ohlc, phase=0)
                if self._fill_counter != fills:
                    last_leg = 0
            if node == 1:
                second_segment.extend(walk)
            elif node == 2:
                trail_close_leg.extend(walk)
            elif last_leg >= 1:
                for order in _trail_walk_order(walk, rising=ohlc):
                    if spread:
                        self._walk_node = 0
                    if self._process_trailing_stop(order, ohlc, phase=0) == _trail_pending:
                        second_segment.append(order)
                self._queue_moved_trails(walk, 1)

        # Process orders: open → high → low → close
        if ohlc:
            # open -> high
            self._walk_node = 1
            leg_fills = self._fill_counter
            if self.orderbook.price_levels and first_leg <= 1 <= last_leg:
                fills = self._fill_counter
                self._walk_leg(self.o, self.h, rising=True, ohlc=ohlc,
                               trail_awaiting=trail_awaiting, trail_next=second_segment,
                               activated=activated)
                if coof and self._fill_counter != fills:
                    last_leg = 1
            # A ``max_drawdown`` halt a fill of this leg triggered closes at the high
            if self._apply_drawdown_halt():
                return

            # ``max_intraday_loss`` closes at the node that reached it, ahead of a margin call
            # there: for a short its unfavorable extreme, for a long the leg that filled
            # its entry
            if self._check_intraday_loss(self.h):
                return
            if self.sign < 0:
                self._check_margin_call(self.h, for_short=True)
            if self.sign > 0:
                # The favorable extreme is checked AFTER this leg's fills
                # too: pyramid stop entries filling on the way up can push
                # the long past its margin at H — the mirror of the
                # down-walk's post-leg check below. Measured against TV on
                # Rocket Grid Algorithm 2026-08-25 02:30 (an up-walk bar):
                # TV liquidates at H-slip right after the rising leg's
                # fills, then fills the follow-up order at the low.
                self._check_margin_call(self.h, for_short=False,
                                        fill_mark=self._leg_fill_mark(leg_fills))
            self._trail_span = ((self.l, self.h if coof and first_leg == 2 else self.o)
                                if first_leg <= 2 <= last_leg else None)
            if self._idle_exits and first_leg <= 2 <= last_leg:
                second_segment.extend(self._return_moved_trails(
                    *((self.l, self._raw_l) if ohlc else (self.h, self._raw_h)), 2))
            if last_leg >= 2 and self._walk_second_segment_trails(
                    second_segment, ohlc, trail_close_leg):
                return
            # The checkpoint at the position's FAVORABLE extreme runs
            # before this leg's fills. Under the float trigger it is a
            # no-op (available funds only improve toward the favorable
            # side at margin <= 100%), but the tick-regime integer trigger
            # can trip there: TV liquidated one contract of a LONG at
            # H=120300 (Hybrid 2025-10-02 16:00) before the exit limit at
            # 120290.7 — lower on the same leg — filled the rest.
            self._walk_node = 2
            if self.sign < 0:
                self._check_margin_call(self.l, for_short=True)

            # high -> open: the stretch only a mid-bar activation can reach
            if activated:
                self._walk_activated_brackets(activated, self.h, self.o)
                activated.clear()
            if self._triggered_stop_limits:
                self._walk_triggered_stop_limits(self.h, self.o)

            # open -> low (descending: the level nearest the open fills first)
            leg_fills = self._fill_counter
            if self.orderbook.price_levels and first_leg <= 2 <= last_leg:
                fills = self._fill_counter
                self._walk_leg(self.h if coof and first_leg == 2 else self.o, self.l,
                               rising=False, ohlc=ohlc,
                               trail_awaiting=trail_awaiting, trail_next=trail_close_leg,
                               activated=activated)
                if coof and self._fill_counter != fills:
                    last_leg = 2
            if self._apply_drawdown_halt():
                return

            if self._check_intraday_loss(self.l):
                return
            if self.sign > 0:
                self._check_margin_call(self.l, for_short=False)
            elif self.sign < 0:
                # A short the descending leg opened is checked at the low it
                # reached, after the leg's fills — the mirror of the long's
                # second favorable checkpoint in the OLHC branch. MEASURED
                # (BINANCE:BTCUSDT 30m, 2026-10-02, mc8 probes): a sell stop
                # filling right after a same-bar exit of a long is liquidated
                # at L+slip, not at the close.
                self._check_margin_call(self.l, for_short=True,
                                        fill_mark=self._leg_fill_mark(leg_fills))

            # Trailing fills on the closing leg — chronologically after both
            # margin-call checkpoints, so a partial liquidation at the extreme
            # trims the position the trailing exit then closes.
            self._trail_span = (self.l, self.c) if last_leg >= 3 else None
            if self._idle_exits and last_leg >= 3:
                trail_close_leg.extend(self._return_moved_trails(self.c, self._raw_c, 3))
            if last_leg >= 3:
                for order in _trail_walk_order(trail_close_leg, rising=ohlc):
                    if order.cancelled or order.filled_by_type is not None:
                        continue
                    self._process_trailing_stop(order, ohlc, close_leg=True)
                self._queue_moved_trails(trail_close_leg, 3)

            # low -> close (ascending): the walk's closing leg. Orders that
            # became active mid-bar — an exit whose entry filled on an
            # earlier leg — get the path's final segment, like TV does.
            self._walk_node = 3
            if self.orderbook.price_levels and last_leg >= 3:
                for price, orders in self.orderbook.iter_levels(
                        min_price=self.l, max_price=self.c + self._node_spread()):
                    self._walk_price = price if self._spread_nodes is None else None
                    for order in orders:
                        if order.cancelled:
                            continue
                        if order.trail_hit is None:
                            self._check_close_leg_up(order)
                        elif order.trail_hit == price:
                            order.trail_hit = None
                            self._fill_trail(
                                order, price - self._trigger_shift(order, True))
                self._walk_price = None
            self._end_trail_hits()

        # Process orders: open → low → high → close
        else:
            # open -> low (descending: the level nearest the open fills first)
            self._walk_node = 1
            leg_fills = self._fill_counter
            if self.orderbook.price_levels and first_leg <= 1 <= last_leg:
                fills = self._fill_counter
                self._walk_leg(self.o, self.l, rising=False, ohlc=ohlc,
                               trail_awaiting=trail_awaiting, trail_next=second_segment,
                               activated=activated)
                if coof and self._fill_counter != fills:
                    last_leg = 1
            # A ``max_drawdown`` halt a fill of this leg triggered closes at the low
            if self._apply_drawdown_halt():
                return

            # See the OHLC branch
            if self._check_intraday_loss(self.l):
                return
            if self.sign > 0:
                self._check_margin_call(self.l, for_short=False)
            if self.sign < 0:
                # A short is checked at the low after the descending leg's
                # fills too (see the OHLC branch): MEASURED on the mc8
                # probes, a sell stop filling on this leg is liquidated at
                # L+slip, not at the high.
                self._check_margin_call(self.l, for_short=True,
                                        fill_mark=self._leg_fill_mark(leg_fills))
            self._trail_span = ((self.l if coof and first_leg == 2 else self.o, self.h)
                                if first_leg <= 2 <= last_leg else None)
            if self._idle_exits and first_leg <= 2 <= last_leg:
                second_segment.extend(self._return_moved_trails(
                    *((self.l, self._raw_l) if ohlc else (self.h, self._raw_h)), 2))
            if last_leg >= 2 and self._walk_second_segment_trails(
                    second_segment, ohlc, trail_close_leg):
                return
            # Favorable-extreme checkpoint before this leg's fills — see
            # the mirrored comment in the OHLC branch (TV-verified on the
            # Hybrid 2025-10-02 16:00 long margin call at the high).
            self._walk_node = 2
            if self.sign > 0:
                self._check_margin_call(self.h, for_short=False)

            # low -> open: the stretch only a mid-bar activation can reach
            if activated:
                self._walk_activated_brackets(activated, self.l, self.o)
                activated.clear()
            if self._triggered_stop_limits:
                self._walk_triggered_stop_limits(self.l, self.o)

            # open -> high
            leg_fills = self._fill_counter
            if self.orderbook.price_levels and first_leg <= 2 <= last_leg:
                fills = self._fill_counter
                self._walk_leg(self.l if coof and first_leg == 2 else self.o, self.h,
                               rising=True, ohlc=ohlc,
                               trail_awaiting=trail_awaiting, trail_next=trail_close_leg,
                               activated=activated)
                if coof and self._fill_counter != fills:
                    last_leg = 2
            if self._apply_drawdown_halt():
                return

            if self._check_intraday_loss(self.h):
                return
            if self.sign < 0:
                self._check_margin_call(self.h, for_short=True)
            elif self.sign > 0:
                # The favorable extreme is checked a SECOND time, now with
                # what the leg filled: an entry that fills on the way up
                # raises the long's margin requirement above what the
                # pre-leg checkpoint could see. Measured against TV on
                # Rocket Grid Algorithm 2025-11-11 01:00, where two pyramid
                # stop entries fill on the rising leg and TV then liquidates
                # 0.51464 of the grown 0.79946-contract position at H-slip
                # (107499.95) -- more than the whole pre-leg position.
                self._check_margin_call(self.h, for_short=False,
                                        fill_mark=self._leg_fill_mark(leg_fills))

            # Trailing fills on the closing leg — chronologically after both
            # margin-call checkpoints, so a partial liquidation at the extreme
            # trims the position the trailing exit then closes.
            self._trail_span = (self.c, self.h) if last_leg >= 3 else None
            if self._idle_exits and last_leg >= 3:
                trail_close_leg.extend(self._return_moved_trails(self.c, self._raw_c, 3))
            if last_leg >= 3:
                for order in _trail_walk_order(trail_close_leg, rising=ohlc):
                    if order.cancelled or order.filled_by_type is not None:
                        continue
                    self._process_trailing_stop(order, ohlc, close_leg=True)
                self._queue_moved_trails(trail_close_leg, 3)

            # high -> close (descending): the walk's closing leg. Orders that
            # became active mid-bar — an exit whose entry filled on an
            # earlier leg — get the path's final segment, like TV does.
            self._walk_node = 3
            if self.orderbook.price_levels and last_leg >= 3:
                for price, orders in self.orderbook.iter_levels(
                        max_price=self.h + self._node_spread(), min_price=self.c, desc=True):
                    self._walk_price = price if self._spread_nodes is None else None
                    for order in orders:
                        if order.cancelled:
                            continue
                        if order.trail_hit is None:
                            self._check_close_leg_down(order)
                        elif order.trail_hit == price:
                            order.trail_hit = None
                            self._fill_trail(
                                order, price - self._trigger_shift(order, True))
                self._walk_price = None
            self._end_trail_hits()

    def _finalize_bar_pnl(self):
        """Phase 3: Calculate P&L, drawdown, runup, and cumulative stats."""
        # Calculate average entry price, unrealized P&L, drawdown and runup...
        if self.open_trades:
            # Account-currency value of a 1.0-point move on 1 contract. Re-read every bar,
            # so an open position's unrealized P&L and its run-up/draw-down extremes are
            # marked at the rate of the bar they occur on. Identity latch inlined as in
            # ``_check_margin_call`` — every bar with an open position lands here.
            pv = (syminfo.pointvalue if _conv_identity_script is lib._script
                  else _account_point_value())

            # Unrealized P&L. The mark rides the FILL tick grid (``_tick_snap``),
            # not the OHLC quantization ``self.c`` carries: measured on the wild
            # "Built-in Kelly ratio" (currency=USD on BINANCE:BTCUSDT 30m), the
            # snapped close reproduces all 10892 in-position bars of
            # ``strategy.openprofit`` bit-exact, while ``self.c`` itself misses
            # 1378 of them. The two forms are algebraically equal and differ by
            # one ULP of the price (94208.43 against 94208.43000000001), which
            # the position size scales into a ~1.5e-12 offset that never washes
            # out -- ``strategy.equity`` is built on it.
            self.openprofit = self.size * (_tick_snap(self.c) - self.avg_price) * pv

            # Estimate an exit at the current mark. A flat order fee stays whole
            # even when a partial close reduced the trade's remaining entry fee.
            commission_type = lib._script.commission_type
            commission_value = lib._script.commission_value
            exit_commission_rate = (self.c * pv * commission_value * 0.01
                                    if commission_type == _commission.percent else commission_value)
            flat_commission = commission_type == _commission.cash_per_order

            # Calculate open drawdowns and runups
            for trade in self.open_trades:
                # Profit of trade
                exit_commission = (exit_commission_rate if flat_commission
                                   else abs(trade.size) * exit_commission_rate)
                trade.profit = (trade.size * (self.c - trade.entry_price) * pv
                                - trade.commission - exit_commission)

                # P/L from high/low to calculate drawdown and runup. The
                # POSITION-level summation below measures every open leg against
                # the position average — that is what reproduces
                # ``strategy.max_drawdown``.
                hprofit = trade.size * (self.h - self.avg_price) * pv
                lprofit = trade.size * (self.l - self.avg_price) * pv
                drawdown = -min(hprofit, lprofit, 0.0)
                runup = max(hprofit, lprofit, 0.0)

                # The PER-TRADE excursion is a different quantity: measured from
                # the trade's OWN entry price, with the entry fee counted into
                # it. Measured on BINANCE:BTCUSDT 30m (pyramiding 3, 0.05%
                # commission): trade 0 (long 1 at 93761.90000000001, worst low
                # 93500.0, best high 94509.42) reports max_drawdown 308.78095 =
                # (93761.9 - 93500.0) + 46.88095 and max_runup 700.63905 =
                # (94509.42 - 93761.9) - 46.88095; trade 1 (long 2 at
                # 94098.90000000001) reports 1291.8989 = 2*(94098.9 - 93500.0) +
                # 94.0989 and a max_runup of 0 (it never traded above its own
                # entry). Against the position average both go wrong the moment
                # a second leg shifts it.
                t_hprofit = trade.size * (self.h - trade.entry_price) * pv - trade.commission
                t_lprofit = trade.size * (self.l - trade.entry_price) * pv - trade.commission
                t_drawdown = -min(t_hprofit, t_lprofit, 0.0)
                if t_drawdown > trade.max_drawdown:
                    trade.max_drawdown = t_drawdown
                t_runup = max(t_hprofit, t_lprofit, 0.0)
                if t_runup > trade.max_runup:
                    trade.max_runup = t_runup

                # The percentages divide by the trade's TOTAL ENTRY COST --
                # position value plus the fee paid to open it -- exactly like
                # ``profit_percent`` (see the fill loop). ``trade.commission``
                # still holds the entry leg alone while the trade is open.
                entry_cost = abs(trade.size) * trade.entry_price * pv + trade.commission
                trade.profit_percent = trade.profit / entry_cost * 100.0 if entry_cost else 0.0
                if entry_cost > 0:
                    trade.max_drawdown_percent = trade.max_drawdown / entry_cost * 100.0
                    trade.max_runup_percent = trade.max_runup / entry_cost * 100.0

                # Drawdown summ runup summ
                self.drawdown_summ += drawdown
                self.runup_summ += runup

        # Max drawdown and runup. Both excursions run between a REALIZED equity
        # endpoint and a mark-to-market one: the drop is measured from the
        # realized high-water mark down to the worst mark of the path, the rise
        # from the run-up anchor (see the entry-fill branch) up to the best
        # mark. Open paper profit never lifts the high-water mark -- measured on
        # BINANCE:BTCUSDT 30m (pyramiding 3, 0.05% commission), a bar whose
        # intrabar mark peaked at 1000700.63905 still reports the next drawdown
        # against 1000000.0. The summs carry the GROSS mark, commission-free:
        # every fee is already inside netprofit through open_commission, so
        # charging it per leg would book it twice.
        initial = float(lib._script.initial_capital)
        realized_equity = initial + self.netprofit
        # The high-water mark takes this bar's own realized equity first: the
        # closes that moved it happened DURING the bar, so the rest of the path
        # is measured against the level they left behind.
        if realized_equity > self.max_realized_equity:
            self.max_realized_equity = realized_equity

        peak = self._max_drawdown_reference()
        equity_drawdown = peak - realized_equity + self.drawdown_summ
        if equity_drawdown > self.max_drawdown:
            self.max_drawdown = equity_drawdown
        trough = float(self.min_equity)
        equity_runup = realized_equity + self.runup_summ - trough
        if equity_runup > self.max_runup:
            self.max_runup = equity_runup
        # The percentages are NOT the currency maxima over the initial capital:
        # each excursion is expressed against its HIGHER endpoint -- the peak it
        # fell from, the top it rose to -- so a percent maximum can be set on a
        # different bar than the currency one (measured: a 634150.6465686325
        # drawdown reports 60.7912228982302%, not 63.415%).
        if peak > 0.0:
            drawdown_percent = equity_drawdown / peak * 100.0
            if drawdown_percent > self.max_drawdown_percent:
                self.max_drawdown_percent = drawdown_percent
        top = trough + equity_runup
        if top > 0.0:
            runup_percent = equity_runup / top * 100.0
            if runup_percent > self.max_runup_percent:
                self.max_runup_percent = runup_percent

    def _finalize_new_closed_trades(self) -> None:
        """Apply cumulative stats to every trade closed on this bar.

        Split out from :meth:`_finalize_bar_pnl` so it runs **after**
        :meth:`_enforce_post_bar_risk` — otherwise a synthetic close
        emitted by a risk-rule halt would be appended to
        ``new_closed_trades`` after this loop has finished, ship out with
        default ``cum_max_drawdown`` / ``cum_max_runup`` / ``cum_profit_percent``
        values, and never be revisited. (``cum_profit`` itself is set at the
        fill, see :meth:`_fill_order`.)
        """
        if not self.new_closed_trades:
            return
        initial_capital = lib._script.initial_capital
        for closed_trade in self.new_closed_trades:
            closed_trade.cum_max_drawdown = self.max_drawdown
            closed_trade.cum_max_runup = self.max_runup

            # Cumulative profit percent
            try:
                closed_trade.cum_profit_percent = (closed_trade.cum_profit / initial_capital) * 100.0
            except ZeroDivisionError:
                closed_trade.cum_profit_percent = 0.0

    def process_orders_at_close(self):
        """
        Optional post-script pass that fills current-bar-submitted orders at the bar's
        CLOSE — enabled by `script.process_orders_on_close=True`.

        When the flag is set, orders placed during the strategy's bar calculation get
        an additional fill attempt at the bar close, instead of waiting for the next
        bar's open. This covers BOTH:
          - Market orders: trivially executable at close.
          - Limit/stop orders: executable when the close has reached/crossed the trigger
            price. (Non-current-bar limit/stop orders already had their fair shake in
            `_process_limit_stop_orders` during the H/L walk.)
          - Trailing legs armed by the bar's script: executable when the close has
            reached their stop (a carried leg whose re-issue moved the stop, or a
            leg the re-issue armed at this close).
        Tick-based exit orders submitted on the current bar (`strategy.exit(profit=...,
        loss=...)`) still carry raw `profit_ticks` / `loss_ticks` when their entry has
        not filled yet, so the close pass resolves them through `_resolve_tick_exit`
        first — the trigger check needs concrete `limit` / `stop` prices.

        Fill price in every case is `self.c` — price-based orders fill where their
        limit or stop price is hit on the close, with no trigger-price snap on the
        close pass. Slippage matches the rest of the engine: applied to market and
        stop-triggered fills, NOT to limit-triggered fills, which are guaranteed to
        fill at the limit price or better. `filled_by_type` is set on the
        triggering order so `_fill_order` can attach the right exit comment.

        Bookkeeping note: `_finalize_bar_pnl()` already ran in `process_orders()` for the
        same bar. Re-running it here would re-roll the cumulative stats of already-settled
        `new_closed_trades`. Instead, we only settle cumulative stats for trades that
        close DURING this pass (`_settle_close_pass_trades`). For positions opened right
        at the close, the bar has no remaining H/L range — their per-trade `profit` /
        `max_drawdown_percent` are intentionally left for the next bar's
        `_finalize_bar_pnl()` to compute, when there will actually be a range to attribute.
        """
        current_bar = int(lib.bar_index)
        close = self.c

        # Collect current-bar candidates: market orders (trivially eligible) and
        # limit/stop orders whose trigger condition is already met by the close.
        # Each entry carries the trigger kind so slippage / `filled_by_type` mirror
        # the regular fill paths (`_check_high_stop` etc.).
        # Use id() as the dedup key — order objects may live in multiple dicts.
        candidates: list[tuple[Order, _Trigger | Literal['market']]] = []
        seen: set[int] = set()

        def _add_market(order: Order):
            oid = id(order)
            if oid in seen or order.cancelled or order.bar_index != current_bar:
                return
            seen.add(oid)
            candidates.append((order, 'market'))

        def _close_trigger(order: Order) -> _Trigger | None:
            """Which price level of `order` the close has already reached, if any."""
            # A trailing leg armed when the bar's script ran fills at the close once
            # the close has reached its stop, at the close and not at the next open.
            # MEASURED on CAPITALCOM:EURUSD 30m with ``process_orders_on_close``: a
            # carried leg re-issued with a smaller ``trail_offset`` (offset
            # alternating 25 / 10 ticks, 428/428 trades; a strict comparison missed
            # 4, closes exactly ON the stop), and a leg re-armed at the close with
            # ``trail_price=close, trail_offset=0`` (2448/2448 trades, every one
            # filled at its issue bar's close; carrying it to the next open matched
            # none).
            # Of a trail and a fixed stop the close is both beyond, the one the falling
            # (or rising) price met first fills, as at the bar open.
            trail = order.trail_stop if order.trail_triggered else None
            if trail is not None and not (
                    (close >= trail) if order.sign > 0 else (close <= trail)):
                trail = None
            if order.stop is not None:
                trigger = self._stop_trigger(order)
                if (close >= trigger) if order.sign > 0 else (close <= trigger):
                    if order.stop_limit is not None:
                        return 'limit' if self._trigger_stop_limit(order, close) else None
                    if trail is None or (
                            (trail > order.stop) if order.sign > 0 else (trail < order.stop)):
                        return 'stop'
            if trail is not None:
                return 'trailing'
            if order.limit is not None:
                trigger = self._limit_trigger(order)
                if order.sign > 0 and close <= trigger:
                    return 'limit'
                if order.sign < 0 and close >= trigger:
                    return 'limit'
            return None

        def _arm_exit(order: Order) -> bool:
            """Whether an exit leg may act on the close, resolving its tick offsets."""
            if self._exit_awaits_entry(order):
                return False
            # Exits submitted during this bar's main() still carry raw tick
            # offsets — the trigger check needs concrete price levels.
            entry_price = self._entry_fill_price(order.order_id, order.entry_seq)
            if entry_price is not None:
                self._resolve_tick_exit(order, entry_price)
            return True

        def _add_trigger(order: Order):
            oid = id(order)
            if oid in seen or order.cancelled or order.bar_index != current_bar:
                return
            if order.is_market_order:
                return
            if order.order_type == _order_type_close and not _arm_exit(order):
                return
            trigger = _close_trigger(order)
            if trigger is not None:
                seen.add(oid)
                candidates.append((order, trigger))

        closed_before = len(self.new_closed_trades)
        fills = self._fill_counter
        # The pass triggers and fills at the close node, whatever node the bar's
        # walk ended on
        self._spread_at_close = True
        try:
            for order in list(self.market_orders.values()):
                _add_market(order)
            for order in list(self.entry_orders.values()):
                _add_trigger(order)
            for order in list(self.exit_orders.values()):
                _add_trigger(order)

            self._tick_seq = first_seq = self._entry_seq + 1
            started: set[int] = set()

            def _rescan() -> list[tuple[Order, _Trigger]]:
                """The exit legs the close triggers now that something has filled there.

                An entry filled in the pass gives its tick offsets a price, and
                ``_cover_entry`` gives it a leg of every live call, whenever that call was
                issued. The close is the first tick the trails of the entry see.
                """
                self._resolve_filled_entry_exits()
                fresh = [leg for leg in self.exit_orders.values()
                         if leg.entry_seq is not None and leg.entry_seq >= first_seq
                         and id(leg) not in started]
                if fresh:
                    started.update(id(leg) for leg in fresh)
                    self._tick_trails(fresh, close, self._raw_c, 3)
                candidates.clear()
                for leg in list(self.exit_orders.values()):
                    _add_trigger(leg)
                return [(leg, trigger) for leg, trigger in candidates if trigger != 'market']

            market = [order for order, trigger in candidates if trigger == 'market']
            triggered: list[tuple[Order, _Trigger]] = [
                (order, trigger) for order, trigger in candidates if trigger != 'market']
            self._fill_instant(market, triggered, close, False, _rescan)
            # A live margin-call order cuts an entry of this pass at the close it filled
            # at, although the margin of that entry is first judged at the next open.
            # MEASURED on CAPITALCOM:EURUSD 30m, 592 of 592 trades with a slippage of 0
            # and 3 ticks.
            if self._mc_ghosts and self.sign != 0.0:
                self._apply_mc_ghosts(close, self.sign < 0.0)
            # A closing fill of this pass that triggered ``max_drawdown`` closes
            # the rest at the close
            self._apply_drawdown_halt()
            if self._fill_counter != fills and self._is_intraday_loss_reached(close):
                self._intraday_loss_due = True
        finally:
            self._spread_at_close = False

        # Incrementally settle only the trades that closed during the close pass;
        # everything settled by `process_orders()` earlier in this bar stays untouched.
        if len(self.new_closed_trades) > closed_before:
            self._settle_close_pass_trades(closed_before)

    def _settle_close_pass_trades(self, closed_before: int):
        """
        Apply cumulative bookkeeping for trades that closed during `process_orders_at_close`.

        Mirrors the per-closed-trade cumulative-stats tail of `_finalize_bar_pnl()`,
        but only for new_closed_trades appended after the close pass started — the
        earlier entries were already settled when `process_orders()` ran for this same
        bar. Position-level max_drawdown / max_runup is intentionally NOT re-rolled
        here: the bar's H/L drawdown_summ / runup_summ contribution was already booked
        by `_finalize_bar_pnl()` against the open trades, which include the trades that
        close here since they were opened on this same bar.
        """
        initial_capital = lib._script.initial_capital
        for closed_trade in self.new_closed_trades[closed_before:]:
            closed_trade.cum_max_drawdown = self.max_drawdown
            closed_trade.cum_max_runup = self.max_runup
            try:
                closed_trade.cum_profit_percent = (closed_trade.cum_profit / initial_capital) * 100.0
            except ZeroDivisionError:
                closed_trade.cum_profit_percent = 0.0

    def settle_immediate_closes(self):
        """
        Fill the strategy.close/close_all(immediately=True) orders enqueued during
        this bar's body, at the bar close.

        Runs right AFTER the body (before the bar's output/equity bookkeeping), so
        the whole position stays coherent — fully open — for the rest of the bar and
        every ``strategy.*`` series (``position_size``, ``position_avg_price``,
        ``netprofit``, ``equity``, ``opentrades`` …) reads its pre-close value —
        the same as in broker mode, where an immediate close does not take effect
        until after the script.

        The fill is a market order at the bar close, so the synthetic slippage
        applies against the position and the SLIPPED price is what the trade
        carries — TradingView's trade list exports it too, and its P&L is exactly
        that price's arithmetic (measured on the Triple CCI and Bollinger Bands
        Enhanced references, BINANCE:BTCUSDT 240, slippage 5: every immediate
        close exports ``close - 5 * mintick`` for a long).
        """
        orders = self._deferred_immediate_closes
        if not orders:
            return
        self._deferred_immediate_closes = []  # drain-once / re-entrancy guard
        for order in orders:
            if self.exit_orders.get(_exit_order_key(order)) is not order:
                # A later close on the same slot replaced this order (or it was
                # cancelled): only the order the book still holds may fill. The key
                # now belongs to the replacement, so the order is left as it is.
                continue
            if self.size == 0.0:
                # An earlier buffered close already flattened. TV treats a close
                # against a zero position as a no-op; drop the order so it cannot
                # zombie-fill on a later bar — ``_fill_order`` early-returns on a
                # zero-size close WITHOUT removing it from the order books.
                self._remove_order(order)
                continue
            closed_before = len(self.new_closed_trades)
            price = self.c
            slippage = lib._script.slippage
            if slippage > 0:
                # Closing a long sells (worse = lower), closing a short buys
                # (worse = higher).
                price += -syminfo.mintick * slippage if self.sign > 0 \
                    else syminfo.mintick * slippage
            self.fill_order(order, price)
            self._settle_close_pass_trades(closed_before)

    def _discard_deferred_immediate_closes(self):
        """
        Cancel immediate closes left buffered by a throwaway COOF trial body run.

        Called at the top of ``process_orders``/``process_orders_magnified``. In
        steady state the buffer is already empty (``settle_immediate_closes``
        drained it after the previous body); this only fires between
        ``calc_on_order_fills`` re-executions, where a trial run's enqueued close
        must be undone — the position-side analog of the restored ``var`` state —
        before the next order-processing pass could wrongly fill it at the bar open.
        """
        if not self._deferred_immediate_closes:
            return
        for order in self._deferred_immediate_closes:
            # A replaced or cancelled order no longer owns its slot; removing it
            # would pop the replacement that now holds the same key.
            if self.exit_orders.get(_exit_order_key(order)) is order:
                self._remove_order(order)
        self._deferred_immediate_closes = []

    def process_orders_magnified(self, sub_bars: list[OHLCV], aggregated: OHLCV,
                                 start: int = 0):
        """
        Process orders using bar magnifier — check fills against each sub-bar's OHLC.

        Phase 1 (at-open) runs once using first sub-bar.
        Phase 2 (limit/stop) runs on each sub-bar sequentially.
        Phase 3 (P&L) runs once using aggregated bar values.

        :param sub_bars: The chart bar's lower-timeframe bars, in time order.
        :param aggregated: The chart bar itself, for the P&L phase.
        :param start: Sub-bar to resume the walk at. A calc_on_order_fills
            re-execution passes the sub-bar its triggering fill happened in, so
            the orders it places are offered the rest of the bar and not the
            sub-bars that are already behind them. :attr:`~SimPosition._path_node` carries
            that index — the same bookkeeping the assumed path uses for its own
            nodes, over sub-bar indexes here.
        """
        # ``lib.math._round_to_tick_grid`` inlined — sub-bar OHLC are plain floats, and
        # this runs per sub-bar. Expression shape must stay left-to-right (see the
        # bit-parity note in ``lib/math.py``).
        mintick = syminfo.mintick
        minmove = syminfo.minmove
        pricescale = syminfo.pricescale
        self.drawdown_summ = self.runup_summ = 0.0
        self.new_closed_trades.clear()
        # Undo any immediate close a COOF trial body run enqueued (position-side
        # analog of the restored ``var`` state); no-op in the common case.
        self._discard_deferred_immediate_closes()

        if start <= 0:
            self._path_node = 0
            # Setup from first sub-bar (= chart bar open)
            first = sub_bars[0]
            self._raw_o, self._raw_h, self._raw_l = first.open, first.high, first.low
            self._raw_c = aggregated.close
            self.o = int(first.open / mintick + 0.5) * minmove / pricescale
            self.h = int(first.high / mintick + 0.5) * minmove / pricescale
            self.l = int(first.low / mintick + 0.5) * minmove / pricescale
            self.c = int(aggregated.close / mintick + 0.5) * minmove / pricescale
            # Only the open node is read before the sub-bar walk below re-prices it
            self._set_bar_spread(first.ask)

            # Phase 1: at-open processing (gap detection, market orders, margin at open)
            # Real sub-bars replace the assumed intrabar path, so a COOF pass claims
            # no path point here — a market order fills at the sub-bar open like any
            # other. The chart bar's open is behind a resuming pass, which is why
            # this whole phase belongs to the first one only.
            self._market_fill_price = self.o
            self._walk_node = 0
            self._process_at_bar_open()

        # Phase 2: process limit/stop orders on each sub-bar
        for idx in range(max(start, 0), len(sub_bars)):
            sub_bar = sub_bars[idx]
            self._walk_node = idx
            if idx > 0:
                # The entries filled so far have seen their first tick
                self._tick_seq = self._entry_seq + 1
            self._raw_o, self._raw_h = sub_bar.open, sub_bar.high
            self._raw_l, self._raw_c = sub_bar.low, sub_bar.close
            self.o = int(sub_bar.open / mintick + 0.5) * minmove / pricescale
            self.h = int(sub_bar.high / mintick + 0.5) * minmove / pricescale
            self.l = int(sub_bar.low / mintick + 0.5) * minmove / pricescale
            self.c = int(sub_bar.close / mintick + 0.5) * minmove / pricescale
            self._set_bar_spread(sub_bar.ask)
            ohlc = self._raw_h - self._raw_o < self._raw_o - self._raw_l
            self._process_limit_stop_orders(ohlc)
        # A halt a fill on the last sub-bar's closing leg triggered closes at its close
        self._apply_drawdown_halt()

        # Phase 3: P&L update using aggregated bar values
        self._raw_h, self._raw_l, self._raw_c = aggregated.high, aggregated.low, aggregated.close
        self.h = int(aggregated.high / mintick + 0.5) * minmove / pricescale
        self.l = int(aggregated.low / mintick + 0.5) * minmove / pricescale
        self.c = int(aggregated.close / mintick + 0.5) * minmove / pricescale
        self._finalize_bar_pnl()
        if (self.risk_max_drawdown_value is not None
                or self.risk_max_cons_loss_days is not None):
            self._enforce_post_bar_risk()
        self._finalize_new_closed_trades()

    def process_orders_live_tick(self, prev: OHLCV | None, update: OHLCV) -> None:
        """
        Fill orders on one live update of the forming bar (paper trading).

        On realtime bars every update from the feed is a tick the emulator can fill
        on, and an order a script places on a tick fills on the next available one.
        Each update is therefore processed as soon as it arrives, before the body
        runs on it, so the body sees the fills of this tick and the orders it places
        compete only for prices that come after it.

        A live update carries the forming bar so far (open, the extremes reached
        since the open, the latest price), so the stretch of the path that belongs
        to this tick alone is rebuilt from the previous update:

        - The first update of a bar is walked whole: the bar opens at its ``open``,
          and the orders queued at the previous bar's close fill there.
        - A later update opens and closes at its latest price, the price of the
          tick. An extreme the update moved past the previous one was reached
          since the previous tick, so the walk visits it too. A price-based order
          whose level the price stepped over between two ticks fills at the tick
          price, the same rule a gap between two bars follows.

        The update is walked as one sub-bar by :meth:`process_orders_magnified`.
        Trades closed on the earlier ticks of the same bar are kept in
        ``new_closed_trades``, so it holds the whole bar's closes when the bar
        closes, the same as after a bar-close pass.

        :param prev: The previous live update, or ``None`` at the first update.
        :param update: The live update to fill on.
        """
        same_bar = prev is not None and prev.timestamp == update.timestamp
        if not same_bar:
            self.process_orders_magnified([update], update)
            return

        assert prev is not None
        price = update.close
        high = update.high if update.high > prev.high else price
        low = update.low if update.low < prev.low else price
        ask = update.ask
        if ask is not None:
            ask_price = ask.close
            prev_ask = prev.ask
            ask_high = ask.high if prev_ask is not None and ask.high > prev_ask.high else ask_price
            ask_low = ask.low if prev_ask is not None and ask.low < prev_ask.low else ask_price
            ask = _AskOHLC(open=ask_price, high=max(ask_high, ask_price),
                           low=min(ask_low, ask_price), close=ask_price)
        tick = update._replace(open=price, high=max(high, price), low=min(low, price),
                               ask=ask)

        closed_earlier = list(self.new_closed_trades)
        self.process_orders_magnified([tick], tick)
        if closed_earlier:
            self.new_closed_trades[:0] = closed_earlier


#
# Functions
#

# Decimal context of TV's cash rounding. Ten significant digits, half-up,
# applied to the double's shortest repr — see _round_cash.
_CASH_CTX = Context(prec=10, rounding=ROUND_HALF_UP)
# Exact multiply for the split shares: two shortest doubles are at most 17
# digits each, so 40 digits keeps the product unrounded (the thread context's
# 28 would clip it).
_SPLIT_CTX = Context(prec=40)
_DEC_CENT = Decimal('0.01')

# The ``why`` of a decimal error
_WHY_SPECIAL = "an infinite or NaN operand"
_WHY_DIVISION_BY_ZERO = "division by zero"
_WHY_INFINITY_TIMES_ZERO = "infinity times zero"

#: The entry points a decimal error of the strategy is reported under, by code object,
#: filled on the first error
_DEC_ENTRY_POINTS: dict[object, str] = {}


def _decimal_error(function: str, why: str) -> _DecimalInvalidError:
    """
    The ``R0034`` error of a trapped decimal signal in a strategy kernel.

    The error is reported under the outermost entry point it passes on the way out.
    The kernel cannot see its callers, so the stack is walked once, on the error path:
    the outermost entry point on it gives the name.

    :param function: The kernel's own name, used when no entry point is on the stack
    :param why: The reason
    :return: The error to raise
    """
    if not _DEC_ENTRY_POINTS:
        _DEC_ENTRY_POINTS.update({
            entry.__code__: 'strategy.entry',
            exit.__code__: 'strategy.exit',
            order.__code__: 'strategy.order',
            close.__code__: 'strategy.close',
            close_all.__code__: 'strategy.close_all',
            default_entry_qty.__code__: 'strategy.default_entry_qty',
            # A module property reads as its value to a type checker
            getattr(margin_liquidation_price, '__code__'): 'strategy.margin_liquidation_price',
            SimPosition.process_orders.__code__: 'process_orders',
            SimPosition.process_orders_at_close.__code__: 'process_orders_at_close',
            SimPosition.settle_immediate_closes.__code__: 'settle_immediate_closes',
            SimPosition.process_orders_magnified.__code__: 'process_orders_magnified',
            SimPosition.process_margin_call_at_close.__code__: 'process_margin_call_at_close',
            SimPosition._mark_to_last_fill.__code__: 'mark_to_last_fill',  # noqa
        })
    frame = _sys._getframe(1)  # noqa
    while frame is not None:
        name = _DEC_ENTRY_POINTS.get(frame.f_code)
        if name is not None:
            function = name
        frame = frame.f_back
    return _DecimalInvalidError(function=function, why=why)


def _round_cash(amount: float) -> float:
    """
    Round a booked cash flow to ten significant digits.

    :param amount: The raw cash amount
    :return: The amount rounded half-up to 10 significant digits
    """
    # TV books each commission cash flow rounded HALF-UP to TEN SIGNIFICANT
    # DIGITS; realized gross P&L stays raw. Measured on SuperTrend STRATEGY
    # d6fba11d (BINANCE:BTCUSDT 30m): netprofit after the first entry is
    # exactly -1499.774913 (raw commission 1499.7749132048700), all 186
    # entry/exit netprofit steps reproduce to sub-ULP, and the 2025-08-06 step
    # lands exactly one unit below the half-even result, pinning half-up.
    # The digit count — not a fixed 1e-6 grid — is what Acrypto - Weighted
    # Strategy pins: with currency.USD on a USDT-quoted symbol its first
    # commission is 0.750695772375 USDT * 0.99789 = 0.7491118042952888, and TV
    # books exactly 0.7491118043. A 1e-6 grid would give 0.749112 and a grid in
    # the symbol's own currency 0.74911203144; both are wrong, and at the
    # SuperTrend magnitude ten digits coincide with the 1e-6 grid.
    # The rounding operates on the double's shortest decimal repr, BigDecimal
    # style: a 2830/2830 bit-exact single-order probe run (CommProbe3,
    # BINANCE:BTCUSDT 30m) pins that exact-half raws resolve by the repr tail,
    # which a float floor(x*scale + 0.5) misrounds on either side.
    if amount == 0.0 or not math.isfinite(amount):
        return amount
    return float(_CASH_CTX.create_decimal(repr(amount)))


# noinspection PyProtectedMember
def _book_commission(booking: list, qty: float, price: float,
                     commission_value: float, is_percent: bool) -> float:
    """
    Add a fill leg to an order's commission pool and return the amount to realize now.

    :param booking: The order's ``[Decimal qty_total, booked_total, leg_qtys]`` pool
    :param qty: The absolute quantity of this leg
    :param price: The order's fill price
    :param commission_value: The strategy's commission value
    :param is_percent: True for percent commission, False for cash per contract
    :return: The incremental amount to book, so the pool's total stays rounded
    """
    # TV charges ONE commission per order over the order's total quantity — a
    # reversal executes as two PyneCore fills but is one TV order, and an exit
    # covering several pyramided trades is likewise one order. Probe-measured
    # on CommProbe1/3/4 (BINANCE:BTCUSDT 30m, 2830 single orders bit-exact,
    # 2818/2829 reversals): the percent rate is the fill price times the rate
    # in EXACT DECIMAL arithmetic, converted to a double, and the order total
    # is round_cash(rate * qty_total) with qty_total the DECIMAL sum of the leg
    # quantities (float sums lose the lot grid: 0.01333 + 0.0137 != 0.02703).
    # The account-currency conversion multiplies the double product afterwards
    # (measured net-positive, zero regressions, on Acrypto - Weighted Strategy).
    # The rounded total is then SPLIT back over the legs in qty proportion and
    # each share is re-rounded on its own scale; what netprofit sees is the sum
    # of the shares, which sits one grid step off the rounded total whenever
    # the share roundings do not cancel (CommProbe4 pins the split on 2819/2829
    # reversals via the per-trade commission fields). The pool books the
    # DIFFERENCE between that running target and what was booked already, so a
    # single-leg order rounds exactly on its own.
    # The order's own quantity is the split base whenever it is known ahead of
    # the fills (booking[3], stamped for a reversal). Splitting over the running
    # leg sum instead prices the first leg as if it were the whole order and
    # dumps the difference on the last one: measured on the wild "Built-in Kelly
    # ratio" (currency=USD on BINANCE:BTCUSDT 30m), the 2025-01-05 22:00
    # reversal books its closing leg round10(rate * 0.00723) = 0.7121963641
    # where TV's share of the full 0.02038 order is 0.7121963643, and the 2e-10
    # lands on the opening leg -- which is trade #6's entry fee, so TV's plotted
    # grossprofit runs 2.0003e-10 ahead from that trade on. The order total and
    # the sum of the shares are the same either way, so only the per-leg
    # attribution -- what each closed trade reports as its own fee -- moves.
    booking[0] += Decimal(repr(qty))
    booking[2].append(qty)
    qty_total = booking[3] or float(booking[0])
    if is_percent:
        # The account-currency conversion happens on the PRICE, and a converted
        # rate is plain double arithmetic: ``price * fx * (pct / 100)``, rounded
        # to the cash grid. Measured on the wild "Acrypto - Weighted Strategy"
        # (currency=USD on BINANCE:BTCUSDT 30m): the commission each of its 686
        # order bars takes out of TV's plotted netprofit is this law on 686 of
        # 686. Its 2026-08-01 20:00 order pins the doubles: 62529.82 * 0.999 *
        # 0.00075 is the exact decimal tie 46.850467635, the double chain lands
        # on 46.850467635 and rounds half-up to 46.85046764, while a decimal
        # product over the converted price's repr (62467.290179999996) falls
        # under the tie and books 1e-10 less. Decimal placements of the rate
        # (over the price, or over price and fx) miss one or two orders, and
        # ``price * fx * pct / 100`` misses four.
        # Without conversion the rate is the double of the exact decimal
        # price*pct product and takes no rounding of its own (CommProbe1/3/4).
        # The price in that product is the fill's TICK COUNT in decimal (see
        # _commission_price), not the materialized double's repr.
        # The caller sampled pv on this bar, but a non-converting run takes the
        # identity latch in _account_point_value and never refreshes _conv_safe --
        # in a process running several scripts that global can still hold the rate
        # another, converting script sampled. The latch itself is the authority:
        # when it holds this script, this run does not convert and fx IS 1.0.
        fx = 1.0 if _conv_identity_script is lib._script else _conv_safe
        if fx != 1.0:
            rate = price * fx * (commission_value / 100.0)
        else:
            try:
                rate = float(_commission_price(price) * Decimal(repr(commission_value))
                             * _DEC_CENT)
            except _InvalidOperation:
                raise _decimal_error('_book_commission', _WHY_INFINITY_TIMES_ZERO) from None
        pointvalue = syminfo.pointvalue
        if pointvalue != 1.0:
            rate *= pointvalue
        if fx != 1.0:
            rate = _round_cash(rate)
        total = _round_cash(rate * qty_total)
    else:
        total = _round_cash(commission_value * qty_total)
    return _apply_booking(booking, total, qty_total)


def _commission_price(price: float) -> Decimal:
    """
    The decimal value of a fill price that a percent commission rate is taken of.

    :param price: The fill price
    :return: The price's tick count times the mintick, in decimal, when the price is a
             snapped tick price; otherwise the double's shortest repr
    """
    # TV books a fill as a tick count (see _tick_snap) and prices its percent
    # commission on that count's decimal value. A snapped double can sit an ULP
    # off its shortest decimal: CAPITALCOM:EURUSD 1.0509 plus one tick of
    # slippage is 105093 * 0.00001 = 1.0509300000000001, whose repr carries the
    # dirt into the rate (0.0007881975000000001). Measured on the wild "Acrypto
    # - Weighted Strategy" (CAPITALCOM:EURUSD 30m, percent commission 0.075,
    # one tick of slippage): its 2025-02-26 08:30 reversal of 1881 contracts at
    # that price books 0.0007881975 * 1881 = 1.4825994974999999 -> 1.482599497
    # on TV, while the dirty rate lands on the tie 1.4825994975 and rounds up
    # to 1.482599498. With the tick decimal and the double split of
    # _apply_booking, TV's plotted netprofit, grossprofit and grossloss reproduce
    # on 24381 of 24381 bars (1893, 3041 and 1893 with the repr; the split alone
    # does not move them). A price read straight from the bars is already its
    # shortest decimal, and an off-grid price keeps its repr.
    mintick = syminfo.mintick
    if mintick > 0.0 and math.isfinite(price):
        ticks = math.floor(price / mintick + 0.5)
        if ticks * mintick == price:
            return Decimal(ticks) * Decimal(repr(mintick))
    return Decimal(repr(price))


def _book_flat_commission(booking: list, qty: float, commission_value: float) -> float:
    """
    Add a fill leg to a ``cash_per_order`` commission pool and return the amount to realize now.

    :param booking: The order's ``[Decimal qty_total, booked_total, leg_qtys, order_qty]`` pool
    :param qty: The absolute quantity of this leg
    :param commission_value: The strategy's flat per-order fee
    :return: The incremental amount to book, so the pool's total stays rounded
    """
    # A flat fee is charged ONCE per TradingView order, independent of the
    # quantity — so a reversal, which is one TV order executed here as two
    # fills, pays it once and splits it over the two legs in qty proportion.
    # Probe-measured on CommCashOrderProbe (BINANCE:BTCUSDT 30m, fee 10,
    # 1-contract long -> short -> long -> close_all): netprofit steps by
    # -10 per reversal (total commission 40 over 4 orders), and the closed
    # trades report 15 / 10 / 15 — the two reversals each split their single
    # fee 5/5 between the closing and the opening leg.
    # Unlike the size-proportional modes, the total does not grow with the legs,
    # so the closing leg cannot derive its share from its own quantity: the pool
    # carries the whole order's quantity (booking[3]), stamped at the split.
    booking[0] += Decimal(repr(qty))
    booking[2].append(qty)
    qty_total = booking[3] or float(booking[0])
    return _apply_booking(booking, _round_cash(commission_value), qty_total)


def _split_lots(leg_qtys: list, qty_total: float) -> tuple[list, Decimal]:
    """
    Express an order's leg quantities and its total as exact lot counts.

    :param leg_qtys: The booked leg quantities in contracts
    :param qty_total: The order's total quantity in contracts
    :return: ``(leg lot counts, total lot count)``, or the shortest reprs when
             the counts are not recoverable
    """
    # The split ratio is a ratio of LOT COUNTS, not of the materialized doubles:
    # TV carries every quantity as an integer count of 1e-8 units (see
    # ``_size_units``), so a reversal that closes and opens the same size splits
    # its fee exactly in half however the doubles landed. Measured on the wild
    # "Built-in Kelly ratio" (currency=USD on BINANCE:BTCUSDT 30m): its
    # 2025-02-16 07:30 reversal is 14000 units against 14000, whose exact half
    # 0.013529148375 rounds UP to 0.01352914838 per leg -- while the contract
    # doubles give 0.00014000000000000001 / 0.00028000000000000003, a quotient a
    # hair under one half that rounds the tie down and leaves grossprofit 1e-11
    # short for the rest of the run.
    rfactor = syminfo._size_round_factor  # noqa
    if rfactor <= 1e8:
        units = [q / 1e-8 for q in leg_qtys]
        total_units = qty_total / 1e-8
        if (all(abs(u) < 9.223372036854776e18 for u in units)
                and abs(total_units) < 9.223372036854776e18):
            return [Decimal(round(u)) for u in units], Decimal(round(total_units))
    return [Decimal(repr(q)) for q in leg_qtys], Decimal(repr(qty_total))


def _apply_booking(booking: list, total: float, qty_total: float) -> float:
    """
    Split an order's rounded commission over its legs and return what is still unbooked.

    :param booking: The order's ``[Decimal qty_total, booked_total, leg_qtys, order_qty]`` pool
    :param total: The order's rounded total commission
    :param qty_total: The quantity the total is spread over
    :return: The incremental amount to book
    """
    if len(booking[2]) == 1 and booking[2][0] == qty_total:
        target = total
    else:
        # A leg's share is the DOUBLE ``total * (leg_lots / total_lots)`` over the
        # legs' exact lot counts (see _split_lots), rounded to the cash grid; the
        # shares add up in decimal. The lot ratio comes first, so a half-half
        # reversal scales by exactly 0.5 and keeps a split-half tie a tie (Acrypto
        # - Weighted Strategy on BINANCE:BTCUSDT 30m, 2026-06-30). Measured on the
        # same script on CAPITALCOM:EURUSD 30m: the 2025-03-20 09:30 reversal of
        # 8753 + 8831 lots splits 1.429671516 into the exact decimal ties
        # 0.71166485325 and 0.71800666275, and TV books 0.7116648533 and
        # 0.7180066627, which is what the doubles 0.7116648532500001 and
        # 0.7180066627499999 round to. A decimal split rounds both up and leaves
        # grossloss 1e-10 high for the rest of the run; ``total * leg / total``
        # misses the BTC half-half tie and breaks from 2025-01-29.
        legs_dec, qty_dec = _split_lots(booking[2], qty_total)
        if qty_dec.is_zero():
            raise _decimal_error('_apply_booking', _WHY_DIVISION_BY_ZERO)
        total_lots = float(qty_dec)
        target_dec = Decimal(0)
        for leg_dec in legs_dec:
            share = total * (float(leg_dec) / total_lots)
            if share != share and total == total:
                raise _decimal_error('_apply_booking', _WHY_INFINITY_TIMES_ZERO)
            target_dec += Decimal(repr(_round_cash(share)))
        target = float(target_dec)
    # The increment is a decimal difference: a double one leaves dirt past the
    # cash grid (0.7487854999000001) that the next share rounding trips over.
    amount = _cash_sub(target, booking[1])
    booking[1] = target
    return amount


def _cash_sub(amount: float, part: float) -> float:
    """
    Subtract one booked cash amount from another in exact decimal arithmetic.

    :param amount: The amount to take from
    :param part: The amount to take
    :return: The decimal difference as a double
    """
    if not (math.isfinite(amount) and math.isfinite(part)):
        return amount - part
    return float(Decimal(repr(amount)) - Decimal(repr(part)))


def _commission_share(entry_fee: float, qty: float, qty_total: float) -> float:
    """
    The part of an open trade's entry commission that a close realizes.

    :param entry_fee: The entry commission the open trade still carries
    :param qty: The absolute quantity being closed
    :param qty_total: The absolute quantity of the open trade before the close
    :return: The closed part's share, on the cash grid
    """
    # TV rounds the entry fee a closed trade reports to the cash grid, half-up,
    # over the exact lot counts, and the open remainder keeps the DECIMAL
    # difference. A remainder can therefore carry an eleventh digit, which its
    # own close rounds again; the rounding error is never handed to another
    # trade and stays in ``open_commission``. Measured on the wild "Acrypto -
    # Weighted Strategy" (currency=USD on BINANCE:BTCUSDT 30m, partial
    # take-profits): its 2025-01-17 15:00 take-profit moves exactly
    # 0.1020872538 out of the published grossloss where the plain proportion
    # is 0.10208725384629, and on 2026-03-04 a remainder of 0.42822377985
    # closes as 0.4282237799. With these shares TV's plotted grossprofit
    # reproduces on 33679 of 33679 bars; a double proportion matches 13744.
    legs_dec, qty_dec = _split_lots([qty], qty_total)
    try:
        share = _SPLIT_CTX.multiply(Decimal(repr(entry_fee)), legs_dec[0])
    except _InvalidOperation:
        raise _decimal_error('_commission_share', _WHY_INFINITY_TIMES_ZERO) from None
    try:
        return float(_CASH_CTX.divide(share, qty_dec))
    except (_DivisionByZero, _InvalidOperation):
        raise _decimal_error('_commission_share', _WHY_DIVISION_BY_ZERO if qty_dec.is_zero()
                             else _WHY_SPECIAL) from None


def _tick_snap(price: float) -> float:
    """
    Snap a fill price onto the symbol's tick grid.

    :param price: The raw fill price
    :return: The price rounded half-up to the nearest tick
    """
    # TV books a fill as a tick count scaled back into price units, so the
    # stored price can sit an ULP away from the raw trigger price. Measured on
    # BINANCE:BTCUSDT 30m (mintick 0.01): 3408 of 3408 opentrades.entry_price
    # and 2840 of 2840 closedtrades.exit_price values reproduce with
    # `round(price / mintick) * mintick`, and closedtrades.profit is exactly
    # `size * (exit - entry)` on those snapped prices. The algebraically equal
    # `ticks * minmove / pricescale` form (what `lib.math._round_to_tick_grid` uses) misses
    # 438 of the 3408.
    if not (price == price):  # is_na_arg
        return price
    mintick = syminfo.mintick
    return math.floor(price / mintick + 0.5) * mintick


_explicit_qty_grid: tuple[float, Decimal] | None = None


def _size_units(qty: PyneFloat) -> PyneFloat:
    """
    Materialize a quantity on TradingView's 1e-8 unit grid.

    :param qty: The quantity in contracts
    :return: The quantity as an exact multiple of 1e-8
    """
    # TV carries every quantity as an integer count of 1e-8 units and hands out
    # ``units * 1e-8``. Measured on BINANCE:BTCUSDT 30m (pyramiding 2, full TP
    # cascade): all 19581 in-position bars report position_size and every
    # opentrades.size as an exact unit multiple -- including the ones that
    # differ from the shortest decimal (104 lots of 1e-5 is
    # 0.0010400000000000001, not the 0.00104 that 104 / 1e5 yields). The run's
    # 91 distinct lot counts pin the materialization to this grid alone: no
    # ``n / 10**k`` or ``n * 10**-k`` pairing reproduces the whole table, and
    # the grid also explains the position/open-trade sums, which are integer
    # unit arithmetic. It is not a crypto quirk: CAPITALCOM:EURUSD (lot step
    # 0.1), CAPITALCOM:US500 (0.1) and OANDA:XAUUSD (0.01) report the same grid
    # on every one of their 141940 in-position quantities, 13-15% of which the
    # lot grid gets wrong (TV says 5294.900000000001, not 5294.9). On a
    # whole-contract symbol every quantity is an integer, which is always an
    # exact unit multiple, so this is a no-op there.
    #
    # The trip to units is a DIVISION by 1e-8, not a multiplication by 1e8: the
    # two differ because ``fl(1e-8)`` is not the reciprocal of ``fl(1e8)``.
    # Below 2**53 units both forms agree, but on BINANCE:SHIBUSDT 1h (lot step
    # 1e-3, explicit quantities from 4.5e7 to 2.3e10, so 4.5e15..2.3e18 units)
    # only the division reproduces TV: it is exact on all 1158 fresh legs and
    # all 70366 reported quantities, while ``* 1e8`` drifts by +-1 ULP on 12% of
    # them. Above 2**53 the round() is a no-op -- the double already is an
    # integer -- so the grid keeps working all the way to the long range TV's
    # own unit counter is bounded by; past that the quantity is left alone.
    rfactor = syminfo._size_round_factor  # noqa
    if rfactor > 1e8:
        return qty
    units = qty / 1e-8
    if not (abs(units) < 9.223372036854776e18):  # NaN or beyond TV's long range
        return qty
    return round(units) * 1e-8


def _size_add(qty_a: PyneFloat, qty_b: PyneFloat) -> PyneFloat:
    """
    Combine two on-grid quantities the way TradingView's long lot ledger does.

    :param qty_a: First quantity in contracts (an exact lot multiple)
    :param qty_b: Second quantity in contracts (an exact lot multiple)
    :return: The sum as an exact multiple of the lot step
    """
    # TV books every position change as a LONG count of lots and materializes
    # ``lots * mincontract``. Measured on BINANCE:SHIBUSDT 1h (explicit
    # quantities up to 2.3e10 contracts, so far beyond 2**53 units): the
    # partial-close remainders, the second-generation remainders and every
    # position_size reproduce 7899/7899 ONLY from the exact lot difference --
    # the double subtraction of the materialized sizes drifts +-1 ULP on ~40%
    # of them, and summing the materialized per-trade doubles gets
    # position_size wrong on ~45% (TV materializes the TOTAL lot count
    # instead). Below 2**53 units the double sum snapped by ``_size_units``
    # lands on the same grid point, so this is inert there. Both inputs are
    # exact lot multiples (every fill goes through ``_size_round`` /
    # ``_explicit_qty_round``), which makes the lot counts recoverable from
    # the doubles as long as they fit the 2**53 integer range; past that the
    # recovery itself would lose lots, so fall back to the snapped double sum.
    rfactor = syminfo._size_round_factor  # noqa
    if rfactor > 1e8:
        return qty_a + qty_b
    lots_a = qty_a * rfactor
    lots_b = qty_b * rfactor
    if not (abs(lots_a) < 9007199254740992.0 and abs(lots_b) < 9007199254740992.0):
        return _size_units(qty_a + qty_b)  # NaN or beyond exact lot recovery
    return _size_units((round(lots_a) + round(lots_b)) * (1.0 / rfactor))


def _size_floor(qty: PyneFloat) -> PyneFloat:
    """
    Plain lot floor for a money-derived (default-sized) quantity.

    :param qty: The quantity in contracts, fresh from the budget division
    :return: The quantity floored to the lot grid
    """
    # A default-sized entry floors the budget division with NO near-integer
    # snap: TV divides the sig10-quantized budget by the unit cost in double
    # and truncates whatever comes out, so a quotient one ULP below a whole
    # lot count loses that lot (BINANCE:SHIBUSDT bar 14041: 10328.61155 /
    # 1.285e-05 / 0.001 = 803782999999.9999, TV sizes 803782999999 lots).
    # ``_size_round``'s snap exists for internally derived sizes that are
    # already lot-exact and only dirtied by the scaling multiply; the budget
    # quotient is not one of those.
    if not (qty == qty):  # is_na_arg
        return na_float
    rfactor = syminfo._size_round_factor  # noqa
    lots = int(abs(qty) * rfactor)
    if lots == 0:
        return 0.0
    sign = 1 if qty > 0 else -1
    return _size_units(sign * lots * (1.0 / rfactor))


def _explicit_qty_round(qty: PyneFloat) -> PyneFloat:
    """
    Quantize a user-supplied order quantity down to the mincontract grid.

    :param qty: The requested quantity in contracts (positive, finite)
    :return: The quantity floored to the lot grid
    """
    # TV parses an explicit qty argument through its shortest round-trip
    # decimal (Double.toString) and floors that decimal on the mincontract
    # grid — no float-space snap. Measured on Trend Trader-Remastered
    # (BINANCE:BTCUSDT 30m, 1150 TP/RE partial closes, 2026-08-13):
    # (0.0109/100)*10 = 0.0010899999999999998 closes 108 lots (float
    # rounding gives 109), 150.9 closes 150, while a value whose shortest
    # decimal lands on or above a lot multiple (0.00121, or a dirty
    # position's 0.0011600000000000002) keeps the full amount. The float
    # snap in ``_size_round`` stays for internally derived sizes, where the
    # value is already lot-exact and only the scaling multiply dirties it.
    # Known gap: TV's compiler folds constant qty expressions in exact
    # decimal ((0.0109/100)*10 passed literally arrives clean), PyneCore
    # evaluates them at runtime — only const-expression qty args differ.
    global _explicit_qty_grid
    rfactor = syminfo._size_round_factor  # noqa
    mincontract = 1.0 / rfactor
    cached_grid = _explicit_qty_grid
    if cached_grid is None or cached_grid[0] != mincontract:
        cached_grid = (mincontract, Decimal(repr(mincontract)))
        _explicit_qty_grid = cached_grid
    grid = cached_grid[1]
    lots = int((Decimal(repr(abs(qty))) / grid).to_integral_value(rounding=ROUND_FLOOR))
    sign = 1 if qty > 0 else -1
    return _size_units(sign * lots * mincontract)


def _size_round(qty: PyneFloat) -> PyneFloat:
    """
    Round a size down to the nearest tradable lot (``1 / _size_round_factor``).

    :param qty: The quantity to round
    :return: The rounded quantity
    """
    if not (qty == qty):  # is_na_arg
        return na_float
    rfactor = syminfo._size_round_factor  # noqa
    # Floor to the lot step (1 / rfactor). The float64 product can land an exact
    # lot multiple a hair below the integer (e.g. 173.432 * 1e4 ->
    # 1734319.9999999998); snap values within a few ULPs of an integer up before
    # the floor so an exact multiple is not truncated a whole lot down.
    # Do NOT widen this tolerance to chase a single TV fill: the hair-below
    # razor ties (~2e-4 of boundary entries; the Gaussian Channel extra trade
    # is one) are NOT reachable by any snap width. One-shot TV probes with
    # injected equity proved the up-vs-floor outcome is a deterministic
    # function of (equity, close) following a money-tick grid law (snap up
    # iff floor(money_ticks/G) >= floor(cost_ticks(N0+1)/G), G scale-
    # dependent: 0.05 ticks near 1e6 money, 0.002 near 5e5; 615/618 probe
    # razors reproduced). The law belongs in the money-sizing path, not in
    # this generic lot floor — implementing it here as a tolerance breaks
    # ordinary fills.
    scaled = abs(qty) * rfactor
    nearest = round(scaled)
    # The snap width is a few ULPs of the scaled value: the float dirt it
    # guards against is 1-2 ULPs, while a fixed relative width (the old
    # 1e-12) grows to a third of a LOT at SHIB-scale counts (3.2e11 lots)
    # and swallows the real 0.77-lot fraction of a qty_percent close that
    # TradingView floors (BINANCE:SHIBUSDT probe, bar 9: TV closes
    # ...248.554 lots from 867052023.121 * 0.37, the wide snap closed .555).
    lots = nearest if abs(scaled - nearest) <= 8.0 * math.ulp(scaled) + 1e-9 else int(scaled)
    if lots == 0:
        return 0.0
    sign = 1 if qty > 0 else -1
    # The lot count is scaled UP by the lot step, not divided by the factor: the
    # two land on different unit-grid points once the quantity passes 2**53 units
    # (BINANCE:SHIBUSDT, lot step 1e-3). See ``_size_units``.
    return _size_units(sign * lots * (1.0 / rfactor))


def _qty_percent_round(qty: float, cap: float) -> float:
    """
    Round a ``qty_percent``-derived close size down to the lot grid, keeping at least one lot.

    :param qty: The signed quantity (a percentage of an open, lot-exact size)
    :param cap: The size the share is taken from; only a cap of at least one lot
                yields the one-lot minimum (a sibling-reserved remainder is float
                dirt, not a lot)
    :return: The floored quantity, or one signed lot where the floor is zero
    """
    # MEASURED (BINANCE:BTCUSDT 30m, 2026-10-02, minlot probes): a qty_percent
    # share below one lot still closes ONE lot -- strategy.close and
    # strategy.exit legs alike, long and short (50 lots at 1% -> 1, 19 at 5%
    # -> 1, 1 at 99% -> 1) -- while larger shares floor as usual (32 at 5% ->
    # 1, 3 at 40% -> 1, 12 at 20% -> 2).
    rounded = _size_round(qty)
    if rounded == 0.0 and qty != 0.0 and _size_round(abs(cap)) != 0.0:
        return _size_units((1.0 if qty > 0 else -1.0) / syminfo._size_round_factor)  # noqa
    return rounded


def _snap_to_tick(price: float) -> float:
    """Put a price that lies within 1e-4 tick of the tick grid exactly on it.

    The grid price is built as ``ticks * minmove / pricescale``, the form the bar
    prices are rounded to, so the two compare equal; a price farther off the grid
    is returned unchanged.

    :param price: The price to snap.
    :return: The grid price, or ``price`` itself.
    """
    pricescale = syminfo.pricescale
    minmove = syminfo.minmove
    tick_count = price * pricescale / minmove
    ticks = round(tick_count)
    if abs(tick_count - ticks) < 1e-4:
        return ticks * minmove / pricescale
    return price


def _trail_mark(price: float, side: float) -> float:
    """The whole tick a trailing stop follows a bar price at.

    TradingView moves a trail tick by tick, so a bar price between two ticks takes it to
    the last whole tick the price has reached: down for the sell stop of a long, up for
    the buy stop of a short. Everything else at that price uses the nearest tick: the
    fill, the trigger of the stop and the arming, after which the stop is never farther
    than the offset behind the activation level.

    MEASURED on NASDAQ:AAPL 30m, whose split-adjusted history has prices on half and
    quarter ticks, 2027-01-01: every exit of two probes matches, 7590 trades with
    ``trail_offset=1`` and 7590 with 0, where a trail following the nearest tick misses
    361 and 93. With no offset, a long whose trail an open of 343.565 arms has its stop at
    343.56, below the 343.57 the open counts as, so the open does not fill it and the
    trail rides on.

    :param price: A bar price on the side that triggers the stop, not tick rounded
    :param side: The sign of the exit order, negative for the exit of a long
    :return: The price on the tick grid
    """
    return _price_round(price, side)


def _price_round(price: PyneFloat, side: int | float) -> PyneFloat:
    """
    Round price to the nearest tick (floor if side < 0, ceil otherwise)

    Uses `minmove / pricescale` (matches `lib.math._round_to_tick_grid`), so symbols
    with `minmove != 1` (e.g. QM1!: pricescale=1000, minmove=25, tick=0.025) snap
    to the actual tick grid instead of `1 / pricescale`.

    :param price: The price to round
    :param side: Rounding side: negative floors, otherwise ceils
    :return: The rounded price
    """
    if not (price == price):  # is_na_arg
        return na_float
    pricescale = syminfo.pricescale
    minmove = syminfo.minmove
    tick_count = price * pricescale / minmove
    # A level within 1e-4 of a tick counts as ON that tick. MEASURED on
    # TradingView (BINANCE:BTCUSDT 30m, 66 short-stop and 55 long-stop events,
    # plus BINANCE:ADAUSDT at mintick 1e-4): a short's stop 9.63e-5 ticks above
    # the grid fills AT the grid point while 1.005e-4 above fills one tick
    # higher, and a long's stop 9e-5 ticks below fills at the grid point while
    # 1.5e-4 below fills one tick lower. The width is in TICKS -- not in price
    # units and not in ULPs: the same 1e-4 separates the two outcomes whether
    # the tick count is 5e3 or 8.7e6.
    if side < 0:
        return math.floor(tick_count + 1e-4) * minmove / pricescale
    return math.ceil(tick_count - 1e-4) * minmove / pricescale


# noinspection PyShadowingBuiltins,PyProtectedMember
def cancel(id: str):
    """
    Cancels a pending or unfilled order with a specific identifier

    :param id: The identifier of the order to cancel
    """
    if lib._lib_semaphore or lib._strategy_suppressed or _orders_blocked:
        return

    position = lib._script.position
    position._remove_order_by_id(id)


# noinspection PyProtectedMember
def cancel_all():
    """
    Cancels all pending or unfilled orders
    """
    if lib._lib_semaphore or lib._strategy_suppressed or _orders_blocked:
        return
    lib._script.position._cancel_all_orders()


# noinspection PyProtectedMember,PyShadowingBuiltins,PyShadowingNames,unused-parameter
def close(id: str, comment: PyneStr = na_str, qty: PyneFloat = na_float,
          qty_percent: PyneFloat = na_float, alert_message: PyneStr = na_str,
          immediately: bool = False, disable_alert: bool = False, *,
          _call_site: str | None = None):
    """
    Creates an order to exit from the part of a position opened by entry orders with a specific identifier.

    :param id: The identifier of the entry order to close
    :param comment: Additional notes on the filled order
    :param qty: The number of contracts/lots/shares/units to close when an exit order fills
    :param qty_percent: A value between 0 and 100 representing the percentage of the open trade
                        quantity to close when an exit order fills
    :param alert_message: Custom text for the alert that fires when an order fills.
    :param immediately: If true, the closing order executes on the same tick when the strategy places it
    :param disable_alert: If true, the strategy does not trigger an alert when the order fills
    :param _call_site: Source stamp of the calling statement, baked in by the transformer;
        None derives it from the caller's frame (see :func:`_close_call_site`)
    """
    if lib._lib_semaphore or lib._strategy_suppressed or _orders_blocked:
        return

    position = lib._script.position

    if position.size == 0.0:
        return

    # MEASURED (BINANCE:BTCUSDT 30m, 2026-10-02, minlot probes): a runtime
    # negative qty closes its absolute value, and a qty that floors to zero lots
    # (0, or 0.5 / 0.99 of a lot, long or short) closes like an omitted qty --
    # the whole entry. The lot floor is backtest-only (see below), so a broker
    # position only treats an exact zero that way.
    if qty == qty:
        qty = abs(qty)
        if isinstance(position, SimPosition):
            no_lots = _explicit_qty_round(qty) == 0.0
        else:
            no_lots = qty == 0.0
        if no_lots:
            qty = na_float

    # TV closes only the part of the position opened by entries with this id.
    # Under the default FIFO close_entries_rule the FILL may consume older
    # trades first, but the amount closed is still the bound entry's open size
    # — sizing off the whole position would flatten unrelated entries.
    # noinspection PyProtectedMember
    bound_size = position.sign * position._bound_qty(id)
    if bound_size == 0.0 and not isinstance(position, SimPosition):
        # Startup adoption seeds the open position under a synthetic (or
        # ``None``) parent id because the real ``strategy.entry`` ids from the
        # prior process are unknown, so a keyed ``close(id)`` matches no open
        # binding. Bind it to the adopted exposure instead of dropping the close
        # (early ``size == 0.0`` return) — otherwise the script could never
        # flatten an adopted position by entry id. ``_clamp_close_intents``
        # caps this to the residual position size before dispatch.
        # noinspection PyProtectedMember
        bound_size = position.sign * (position._bound_qty(None)
                                      + position._bound_qty(ADOPTED_STARTUP_ENTRY_ID))

    if not (qty == qty):  # is_na_arg
        if qty_percent == qty_percent:
            if isinstance(position, SimPosition) and lib._script.close_entries_rule == 'ANY':
                # MEASURED (BINANCE:BTCUSDT 30m, 2026-10-02, mc7 probes: entry A,
                # margin calls, then two closes of A at qty_percent=10): under ANY
                # both closes take 10% of A's ORIGINAL quantity (217/217 each),
                # under FIFO 10% of what is still open (586/586).
                # noinspection PyProtectedMember
                size = -position.sign * min(position._bound_init_qty(id) * (qty_percent * 0.01),
                                            abs(bound_size))
            else:
                size = -bound_size * (qty_percent * 0.01)
        else:
            size = -bound_size
    else:
        size = -position.sign * min(qty, abs(bound_size))

    # The Pine-side lot floor is a backtest-only quantization, as with
    # strategy.entry/order. Broker positions can be smaller than syminfo.mincontract
    # after venue-domain conversion (notably inverse contracts), so preserve the raw
    # close size and let the plugin quantize it onto the venue grid.
    if isinstance(position, SimPosition):
        if qty == qty and qty < abs(bound_size):
            size = -position.sign * _explicit_qty_round(qty)
        elif qty_percent == qty_percent and not (qty == qty):  # is_na_arg
            size = _qty_percent_round(size, bound_size)
        else:
            size = _size_round(size)

    if size == 0.0:
        return

    exit_id = f"Close entry(s) order {id}"
    close_by_id = isinstance(position, SimPosition) and lib._script.close_by_id
    if close_by_id:
        # MEASURED (CAPITALCOM:EURUSD 60, v5) — the quantity is sized against what
        # the id's pending close of this bar leaves open, and only then does the
        # call replace that order: qty 3 then a full close shed 7, a full close then
        # qty 3 leaves the full close alone, qty 5 then qty 8 sheds 5.
        pending = position.exit_orders.get(_exit_key(exit_id, id, None, _CLOSE_BY_ID_SLOT))
        if (pending is not None and pending.bar_index == lib.bar_index
                and not pending.consumed):
            room = _size_round(abs(bound_size) - abs(pending.size))
            if room <= 0.0:
                return
            if abs(size) > room:
                size = -position.sign * room

    order = Order(id, size, exit_id=exit_id, order_type=_order_type_close,
                  comment=comment, alert_message=alert_message)

    # Stamp the call site so several same-bar partial closes on this entry stack
    # when they come from DIFFERENT statements and collapse when they come from
    # the same one (see _close_call_site). Backtest only — the live broker
    # close-dispatch path is handled separately and stays None.
    # MEASURED (CAPITALCOM:EURUSD 60) — Pine v4/v5 keys the slot by the entry id
    # alone: three close statements of one id on a bar leave only the last one's
    # order, while closes of two different ids both fill. One shared stamp
    # reproduces that, since the key already carries the id.
    if isinstance(position, SimPosition):
        if isinstance(position, SimPosition):
            position._place_no += 1
            order.placed_rank = position._place_no
        order.book_seq = (_CLOSE_BY_ID_SLOT if close_by_id
                          else _call_site if _call_site is not None
                          else _close_call_site(_sys._getframe(1)))
        # A close sized from two or more live entries is bound to them as a group
        # (see the market-order pass in SimPosition.process_orders).
        # noinspection PyProtectedMember
        group = tuple(b.seq for b in position._entry_book if b.entry_id == id)
        if len(group) > 1:
            order.close_group = group

    # Add order to position (this will handle orderbook and exit_orders)
    position._add_order(order)
    # Same-tick fill is a backtest concept; in broker mode the order is already
    # enqueued by ``_add_order`` and the sync engine forwards it to the exchange.
    if immediately and isinstance(position, SimPosition):
        # Deferred immediate settle: fill after the body (settle_immediate_closes)
        # so position series stay at their pre-close values for the rest of the
        # bar — matching TradingView and PyneCore's broker mode.
        position._deferred_immediate_closes.append(order)


# noinspection PyProtectedMember,PyShadowingNames,unused-parameter
def close_all(comment: PyneStr = na_str, alert_message: PyneStr = na_str, immediately: bool = False,
              disable_alert: bool = False, *, _call_site: str | None = None):
    """
    Creates an order to close an open position completely, regardless of the identifiers of the entry
    orders that opened or added to it.

    :param comment: Additional notes on the filled order
    :param alert_message: Custom text for the alert that fires when an order fills
    :param immediately: If true, the closing order executes on the same tick when the strategy places it
    :param disable_alert: If true, the strategy does not trigger an alert when the order fills
    :param _call_site: Source stamp of the calling statement, baked in by the transformer;
        None derives it from the caller's frame (see :func:`_close_call_site`)
    """
    if lib._lib_semaphore or lib._strategy_suppressed or _orders_blocked:
        return

    position = lib._script.position
    if position.size == 0.0:
        return

    exit_id = 'Close position order'
    order = Order(None, -position.size, exit_id=exit_id, order_type=_order_type_close,
                  comment=comment, alert_message=alert_message)

    # Stamp the call site so a close_all stacked behind a same-bar partial close
    # fills too (backtest only; live close-dispatch handled separately, stays None).
    if isinstance(position, SimPosition):
        order.book_seq = (_call_site if _call_site is not None
                          else _close_call_site(_sys._getframe(1)))

    # Add order to position (this will handle orderbook and exit_orders)
    position._add_order(order)
    # Same-tick fill is a backtest concept; in broker mode the order is already
    # enqueued by ``_add_order`` and the sync engine forwards it to the exchange.
    if immediately and isinstance(position, SimPosition):
        # Deferred immediate settle: fill after the body (settle_immediate_closes)
        # so position series stay at their pre-close values for the rest of the
        # bar — matching TradingView and PyneCore's broker mode.
        position._deferred_immediate_closes.append(order)


#
# Account-currency conversion
#
# TradingView converts a strategy's money at the CASH-FLOW level: every amount is
# multiplied by the rate of the day it is booked on, and nothing re-marks afterwards.
# Measured on BINANCE:BTCUSDT against currency.JPY (18.4% rate amplitude): a closed
# trade's profit is gross * rate(exit) - percent_commission_entry * rate(entry) -
# percent_commission_exit * rate(exit), 274/274 trades, worst 1.1e-7 relative.
#
# Every money quantity in this engine is `<something> * syminfo.pointvalue`, so folding
# the rate into the point value reproduces that automatically -- the entry commission is
# computed on the entry bar and the exit legs on the exit bar, each with its own rate,
# with no per-trade rate stored anywhere. It also keeps the percent metrics right: they
# divide two converted amounts, so the rate cancels, exactly as TradingView reports.
#
# The two exceptions are deliberate and measured:
# * cash_per_contract / cash_per_order amounts are already in the account currency and
#   are booked verbatim (584/584 each) -- they carry no point value, so they are
#   untouched by construction.
# * initial_capital is declared in the account currency, so it is never converted.

# The rate is a daily series but every money expression reads it, so it is sampled once
# per bar. Three forms are kept: the raw value the Pine builtins must return (na when
# there is no rate data), the safe multiplier the ledger uses (an unusable rate degrades
# to 1.0, which leaves an unconverted run bit-identical), and the scaled point value.
_conv_script: '_core_script.Script | None' = None
_conv_bar: int = -1
_conv_rate: float = 1.0
_conv_safe: float = 1.0
_conv_pv: float = 0.0
_conv_warned: bool = False
# The script whose account currency was found to be the symbol's own. Whether a run
# converts at all is fixed by the script and the symbol, never by the bar, so the
# first sample latches it here and every later point value is one identity test away
# from ``syminfo.pointvalue`` — no bar memo, no resample. Holding the script object
# rather than a flag keeps the multi-script guard below in the same single test.
_conv_identity_script: '_core_script.Script | None' = None


def _reset_currency_state() -> None:
    """Drop the per-bar account-rate memo between script runs."""
    global _conv_script, _conv_bar, _conv_rate, _conv_safe, _conv_pv, _conv_warned
    global _conv_identity_script
    _conv_script = None
    _conv_bar = -1
    _conv_rate = 1.0
    _conv_safe = 1.0
    _conv_pv = 0.0
    _conv_warned = False
    _conv_identity_script = None


# noinspection PyProtectedMember
def _sample_account_currency() -> float:
    """
    Sample the symbol-to-account rate for the current bar and refresh the memo.

    :return: The point value scaled into the account currency
    """
    global _conv_script, _conv_bar, _conv_rate, _conv_safe, _conv_pv, _conv_warned
    global _conv_identity_script

    script: '_core_script.Script | None' = lib._script
    symbol_cur = syminfo.currency
    # With no script the account is the symbol's own currency, so nothing converts --
    # and so does an undeclared ``strategy(currency=...)``, which Pine spells NONE.
    # Folding both into the symbol's own currency here leaves ONE comparison to decide
    # whether this run converts at all.
    account = (symbol_cur if script is None or script.currency == 'NONE'
               else script.currency)
    rate = 1.0
    if account != symbol_cur:
        rate = request.currency_rate(symbol_cur, account)
    else:
        _conv_identity_script = script

    # A zero or negative rate can only come from a damaged feed, and a sign flip would
    # invert the whole ledger, so it degrades the same way na does.
    safe = rate if (rate == rate and rate > 0.0) else 1.0
    if safe != rate and not _conv_warned:
        _conv_warned = True
        _logger.warning(
            "strategy(currency=%s) needs a %s to %s rate, but no rate data is available; "
            "profits stay in %s. Supply the pair as an OHLCV file with a sibling TOML "
            "declaring its basecurrency and currency.",
            account, symbol_cur, account, symbol_cur,
        )

    _conv_script = script
    _conv_bar = lib.bar_index
    _conv_rate = rate
    _conv_safe = safe
    _conv_pv = syminfo.pointvalue * safe
    return _conv_pv


# noinspection PyProtectedMember
def _account_point_value() -> float:
    """
    Point value of one contract for the current bar, in the account currency.

    :return: ``syminfo.pointvalue`` scaled by the symbol-to-account rate
    """
    # A run whose account currency IS the symbol's own has no rate to sample on any
    # bar, so it skips the memo and the resample entirely. The test doubles as the
    # multi-script guard below: the latch holds the script it was decided for.
    if _conv_identity_script is lib._script:
        return syminfo.pointvalue
    # The script identity is part of the key, not just the bar: PyneAPI runs several
    # scripts in one process and re-applies syminfo every bar, so a bar_index-only memo
    # could hand one script the rate sampled for another. A realtime bar skips the memo
    # because the chart-pair rate source reads lib.close, which moves within the bar.
    if (_conv_script is lib._script and _conv_bar == lib.bar_index
            and not lib.barstate.isrealtime):
        return _conv_pv
    return _sample_account_currency()


def _account_rate() -> float:
    """
    Exchange rate from the symbol's quote currency to the strategy's account currency.

    :return: The rate, 1.0 when no conversion applies, na when no rate data is available
    """
    _account_point_value()  # refreshes the memo when it is stale
    return _conv_rate


def convert_to_account(value: PyneFloat) -> PyneFloat:
    """
    Converts the value from the currency of the chart symbol to the currency of the strategy account.

    :param value: The value to convert, in the symbol's quote currency
    :return: The value expressed in the account currency
    """
    if not (value == value):  # is_na_arg
        return na_float
    rate = _account_rate()
    if not (rate == rate):  # is_na_arg
        return na_float
    return value * rate


def convert_to_symbol(value: PyneFloat) -> PyneFloat:
    """
    Converts the value from the currency of the strategy account to the currency of the chart symbol.

    :param value: The value to convert, in the account currency
    :return: The value expressed in the symbol's quote currency
    """
    # Measured on TradingView (FX:EURUSD 1D, currency=currency.EUR):
    # convert_to_symbol(1.0) = 1.161710037175 is exactly 1 / 0.8608, the reciprocal of
    # convert_to_account(1.0) — TV keeps ONE symbol->account rate and divides by it here,
    # so the two directions stay exactly reciprocal.
    if not (value == value):  # is_na_arg
        return na_float
    rate = _account_rate()
    if not (rate == rate) or rate == 0.0:  # is_na_arg
        return na_float
    return value / rate


# noinspection PyProtectedMember
def _default_entry_budget(price: float, pv: float | None = None) -> tuple[float, float] | None:
    """Money amount and per-unit cost of a default-sized entry at ``price``.

    Returns ``(money, unit_cost)`` so that the raw quantity is
    ``money / unit_cost``, or None for fixed sizing (not money-based).

    TradingView rounds two amounts half-up to 10 significant decimal digits
    (:func:`_sig10_money`) before it divides and floors to the lot: the budget,
    before a cash-per-order fee comes off it, and the unit cost that carries a
    percent commission. A unit cost without one, or with a cash-per-contract
    fee, is used as it is, however many digits an account rate gives it. The
    price is the double of its own tick product.

    MEASURED on TradingView, 39997 of 39997 entries whose budget lay within
    about one unit of a lot boundary (30m, fifteen probes, 9e5 to 1.3e8 of
    equity): CAPITALCOM:EURUSD with 0.015% and 0.037% commission, none, both
    cash fees, slippage, limit entries, ``strategy.cash`` and 33.3% of equity;
    BINANCE:BTCUSDT with 0.015% and none, in a USD and in an EUR account. With the
    unit cost left unrounded 0.015% on EURUSD at 1e7 USD scores 1868 of 2186.

    Both sides are in the account currency: the budget because equity and
    ``default_qty_value`` are, the unit cost because the point value carries the rate.
    Measured on TradingView with a JPY account on BINANCE:BTCUSDT --
    ``strategy.cash`` sizes 584/584 at ``(cash / rate) / price`` and
    ``percent_of_equity`` 581/584 at ``floor_mc((equity / rate) / price)``, which is the
    same thing as dividing an account-currency budget by an account-currency unit cost.

    ``pv`` overrides the current bar's account point value with the one frozen at
    a resting order's placement: the quote->account rate is part of the frozen
    budget, not of the fill (see :meth:`SimPosition._resolve_deferred_qty`).
    """
    script = lib._script
    default_qty_type = script.default_qty_type
    if default_qty_type == fixed:
        return None

    if pv is None:
        pv = _account_point_value()

    if syminfo.mintick > 0.0 and -math.inf < price < math.inf:
        price = _tick_snap(price)

    if default_qty_type == percent_of_equity:
        target_investment = _sig10_money(
            script.position.equity * script.default_qty_value * 0.01)
        if script.commission_type == _commission.percent and script.commission_value != 0.0:
            commission_multiplier = 1.0 + script.commission_value * 0.01
            return target_investment, _sig10_money(price * pv * commission_multiplier)
        if script.commission_type == _commission.cash_per_contract:
            # The cash fee is already in the account currency, so it is added unscaled.
            return target_investment, price * pv + script.commission_value
        if script.commission_type == _commission.cash_per_order:
            return max(0.0, target_investment - script.commission_value), price * pv
        # No commission
        return target_investment, price * pv

    if default_qty_type == cash:
        return _sig10_money(script.default_qty_value), price * pv

    raise _InvalidOptionError(option='default_qty_type',
                              why=f"`{default_qty_type}` is not a `strategy` quantity type")


# noinspection PyProtectedMember
def _default_entry_qty(price: float) -> float:
    """Contracts a default-sized (no explicit ``qty``) entry buys at ``price``.

    TradingView calculates the position size so that the total investment
    (position value + commission) equals the specified percentage of equity:

    - percent commission: ``total_cost = qty * price * (1 + commission_rate)``
    - cash per contract: ``total_cost = qty * price + qty * commission_value``

    We want ``total_cost = equity * percent``, so
    ``qty = (equity * percent) / (price * (1 + commission_factor))``.

    The price-based types (percent_of_equity, cash) resolve when the order
    EXECUTES — the caller passes the actual fill price at fill time, and only
    an executable-price estimate at placement (for margin checks).
    """
    budget = _default_entry_budget(price)
    if budget is None:
        return lib._script.default_qty_value
    money, unit_cost = budget
    if unit_cost == 0.0:
        # A price that snaps to zero leaves no unit cost to divide the budget by.
        # An unsizable order is dropped by the callers' finite-qty gate.
        return na_float
    return money / unit_cost


def default_entry_qty(fill_price: PyneFloat) -> PyneFloat:
    """
    Calculates the default quantity, in units, of an entry order from ``strategy.entry`` or
    ``strategy.order`` if it were to fill at the given price.

    :param fill_price: The fill price to evaluate
    :return: The default order quantity in contracts, 0 when it cannot be sized
    """
    # Measured on TradingView (BINANCE:BTCUSDT 30m, mintick 0.01, lot step 1e-5).
    # The price argument is SNAPPED to the tick grid before sizing: 100.007 and
    # 100.01 both return 23.0707 while 100.003 and 100.0 both return 23.07301,
    # and 0.005 sizes off 0.01 where 0.004 snaps to zero. The quantity is then
    # FLOORED on the lot grid, never rounded -- 7777.77 / 93825.86 =
    # 0.08289580 returns 0.08289, and a fixed default_qty_value of 3.1234567
    # returns 3.12345. ``strategy.fixed`` ignores the price entirely (na, zero
    # and a negative price all return the same floored value), while a
    # money-based size with nothing to divide by (na price, or a price snapping
    # to zero) returns 0. An open position is not considered: the value is the
    # order's own quantity, not the reversal amount.
    qty = _default_entry_qty(_tick_snap(fill_price))
    if not (-math.inf < qty < math.inf):  # is_na_arg or infinite
        return 0.0
    return _size_floor(qty)


def _sig10_money(money: float) -> float:
    """Quantize an account-currency amount to 10 significant decimal digits.

    :param money: The amount in account currency
    :return: The amount rounded half-up to 10 significant decimals
    """
    # TV keeps money on this grid in default sizing (see _default_entry_budget)
    # and in the margin checks of the tick regime (see _in_tick_regime). First
    # measured on BINANCE:SHIBUSDT 1h flat-cycle probes at five percent levels (9,
    # 22.5, 45, 67.5, 90) whose 1e-3 lots on ~1e9 contracts resolve ~1e-8 of the
    # budget: 5777/5785 sizing events reproduce exactly, while the raw budget
    # scores under 30/5785.
    if not (money > 0.0):
        return money
    dec = Decimal(repr(money))
    try:
        return float(dec.quantize(Decimal(1).scaleb(dec.adjusted() - 9), rounding=ROUND_HALF_UP))
    except _InvalidOperation:
        raise _decimal_error('_sig10_money', _WHY_SPECIAL) from None


# noinspection PyShadowingNames
def _margin_shortfall(equity: float, margin: float) -> float | None:
    """What the equity lacks to the required margin, on TradingView's money grid.

    The shortfall is the margin rounded half-up to 10 significant decimal digits less
    the raw equity, and the difference is rounded the same way. From 1e9 equity ticks
    upward (see :func:`_in_tick_regime`) that rounded margin also decides whether the
    margin is covered, even where the raw difference is still a surplus; below that the
    raw amounts do.

    :param equity: The raw equity in account currency
    :param margin: The raw required margin in account currency
    :return: The shortfall in account currency, None when the margin is covered
    """
    # Trigger, MEASURED on CAPITALCOM:EURUSD 30m, trigger bar and price of 237 of 237
    # positions: 90 of SuperTrend STRATEGY and 2 of a probe tuned to a surplus of a few
    # grid units at 1e7 USD (grid 0.01 USD), 112 of the probe at 1e6 USD (0.001 USD) and
    # 33 at 1e5 USD (0.0001 USD). Three of the last sit exactly on half a unit
    # (88056.6 * 1.14075 = 100450.56645), which goes UP. On BINANCE:BTCUSDT 30m the grid
    # was first seen as one tick (Hybrid 2025-10-02 16:00, +0.0047 USD at every bar
    # price, liquidated at H=120300) and 10 ticks (Hybrid 2026-02-28 20:30, +0.0132 USD
    # at the bar low).
    # Shortfall, MEASURED by the lots it covers (2027-01-01): 5604 of 5604 margin calls of
    # two probes, BINANCE:SHIBUSDT 30m at 5 USD and NASDAQ:AAPL 30m at 20000 USD. Unrounded,
    # the margin gives 429833 lots where TradingView has 429832 (SHIBUSDT 2025-10-31 11:30),
    # and the float noise of the running sums 0 where it has 1 (AAPL 2020-08-05 19:30, an
    # equity of 13049.22 against 13104.28). Above 1e9 ticks the same rule holds on 4861 of
    # 4861 margin calls of the Wild corpus.
    rounded = _sig10_money(margin)
    if equity >= (rounded if _in_tick_regime(equity, syminfo.mintick) else margin):
        return None
    return max(_sig10_money(rounded - equity), 0.0)


def _margin_cover_lots(shortfall: float, margin_ratio: float, price: float, pv: float) -> int:
    """The whole lots whose margin covers a shortfall, truncated.

    :param shortfall: What the equity lacks (see :func:`_margin_shortfall`)
    :param margin_ratio: The margin rate as a fraction
    :param price: The price the position is marked at
    :param pv: The point value in account currency
    :return: The number of lots, 0 when less than one covers it
    """
    # The price is the double of its own tick product, as in default sizing.
    # MEASURED on BINANCE:SHIBUSDT 30m: 5604 of 5604 margin calls of two probes, one of
    # them (2025-12-25 14:00 UTC, 7.2e-06, a cover of exactly 805123 lots) 805122.
    if syminfo.mintick > 0.0:
        price = _tick_snap(price)
    return int(shortfall / margin_ratio / (price * pv) * syminfo._size_round_factor)  # noqa


def _margin_fill_price(check_price: float, for_short: bool) -> float:
    """The price a margin call fills at: the checkpoint price, slipped against the position."""
    slippage = lib._script.slippage  # noqa
    if slippage <= 0:
        return check_price
    slippage_amount = syminfo.mintick * slippage
    return check_price + slippage_amount if for_short else check_price - slippage_amount


def _in_tick_regime(money: float, mintick: float) -> bool:
    """Tell whether TV judges an account-currency amount on the integer tick grid.

    TV's big-money checks switch from float comparisons to integer tick counts
    at an equity of 1e9 ticks or 1e7 account units; on BINANCE:BTCUSDT 30m
    (mintick 0.01), where the switch was bracketed in (9.0e8, 1.01e9] ticks, the
    two readings coincide. CAPITALCOM:EURUSD 30m (mintick 1e-5, 1e5 USD is
    already 1e10 ticks) separates them for two checks, both of which switch on
    TICKS:

    - the creation-time margin check: UT Bot v2 - ATR Trailing Stop,
      2026-02-19 15:00 UTC, refused a reversal's opening leg whose float cost
      stayed 3.7e-5 USD inside the equity (cost 10909734336 ticks, rounded to
      10909734340 on the 10-tick grid, equity 10909734339.7 ticks; see
      :func:`_tick_gate_admits`);
    - the margin-call trigger (:func:`_margin_shortfall`).

    The fill-time check switches with them (:func:`_fill_margin_refused`). Default
    sizing has no threshold (:func:`_default_entry_budget`).

    :param money: The amount in account currency
    :param mintick: The instrument's tick size
    :return: True when the amount reaches 1e9 ticks
    """
    return mintick > 0.0 and money / mintick >= 1e9


# noinspection PyShadowingNames
def _tick_gate_admits(equity: float, lots: int, rfactor: float, point_value: float,
                      margin_ratio: float, mintick: float, close: float,
                      exec_price: float) -> bool:
    """Judge an entry against TV's creation-time margin gate of the tick regime.

    TV works on 10 significant decimal digits (the grid of
    :func:`_sig10_money`) and admits the entry when the raw equity reaches the
    larger of two thresholds, both inclusive:

    - the required margin at the CLOSE, rounded half-up to its grid unit;
    - the position value at the EXECUTION price (the close plus the slippage
      of a market order), moved by half of that price's own
      10-significant-digit unit per contract, floored to its grid, plus half a
      grid unit, and only then multiplied by the margin ratio.

    The move is upward when the execution price is not the double of its own
    tick product (``round(price / mintick) * mintick != price``) and downward
    when it is. So without slippage, on a tick-product close an entry fills
    with an equity below its cost whenever the cost's grid residue is under
    half a unit and under the move, and needs half a unit more when the
    residue lies between the move and half a unit. With slippage a long is
    judged by the second threshold alone, and a short by the first, which the
    equity of a short sized for its own execution price never reaches.

    Measured on TradingView with market entries of an explicit qty, 4697 of
    4697 attempts over fourteen probes:

    - CAPITALCOM:EURUSD 30m (mintick 1e-5, prices 1.02 to 1.18), 100% margin:
      2530 attempts over value decades 1e9, 1e10 and 1e11 ticks, the last 375
      predicted before they ran;
    - the same chart at 50% margin, longs and shorts (329), and with a
      slippage of 3 ticks (336: the execution price is the correctly rounded
      decimal of close plus slippage, not their float sum);
    - BINANCE:DOGEUSDT 30m (mintick 1e-5, prices 0.05 to 0.25, two price
      decades, 0.001 lots): 288;
    - BINANCE:BTCUSDT 30m (mintick 0.01): 284 below 1e5 and 313 above it;
    - predicted before they ran: BYBIT:WIFUSDT.P 30m (mintick 1e-4, prices
      0.1 to 0.27) 212, BINANCE:LTCUSDT 30m (prices 31 to 75) 191 and
      BINANCE:ETHUSDT 30m (prices 1280 to 2800) 214.

    Not measured: a point value other than 1 (taken as part of the value),
    margin ratios other than 1 and 0.5, and resting orders.

    :param equity: The raw equity in account currency
    :param lots: Entry size in lot units
    :param rfactor: Lots per contract (``syminfo._size_round_factor``)
    :param point_value: Account-currency value of one contract per unit of price
    :param margin_ratio: Required margin as a fraction of the position value
    :param mintick: Tick size
    :param close: The bar close the order is placed on
    :param exec_price: The price the order would execute at now
    :return: True when the entry may open
    """
    qty = lots / rfactor
    exec_tick = round(exec_price / mintick) * mintick
    margin = qty * (round(close / mintick) * mintick * (point_value * margin_ratio))
    value = qty * (exec_tick * point_value)
    if not (0.0 < margin < math.inf and 0.0 < value < math.inf):
        return equity >= margin
    cost = Decimal(repr(margin))
    rounded = cost.quantize(Decimal(1).scaleb(cost.adjusted() - 9), rounding=ROUND_HALF_UP)
    worth = Decimal(repr(value))
    grid_exp = worth.adjusted() - 9
    move = (Decimal(repr(qty)) * Decimal(repr(point_value))
            * Decimal(5).scaleb(Decimal(repr(exec_tick)).adjusted() - 10))
    moved = worth + move if exec_tick != exec_price else worth - move
    raised = ((moved.quantize(Decimal(1).scaleb(grid_exp), rounding=ROUND_FLOOR)
               + Decimal(5).scaleb(grid_exp - 1)) * Decimal(repr(margin_ratio)))
    return equity >= max(float(rounded), float(raised))


# noinspection PyShadowingNames
def _gate_exec_price(close: float, slippage_ticks: float, mintick: float) -> float:
    """Price a market order would execute at now, for :func:`_tick_gate_admits`.

    It is the DECIMAL sum of the close and the slippage. Their float sum can
    sit one ulp off the double TV holds, which flips the gate's tick-product
    test: on CAPITALCOM:EURUSD 30m with a slippage of 3 ticks the float sum
    misjudges 9 of 168 long attempts the decimal sum gets right.

    :param close: The bar close
    :param slippage_ticks: Signed slippage in ticks (positive for a long)
    :param mintick: Tick size
    :return: The correctly rounded double of the decimal sum
    """
    return float(Decimal(repr(close)) + Decimal(repr(slippage_ticks)) * Decimal(repr(mintick)))


# noinspection PyShadowingNames
def _fill_margin_refused(equity: float, margin: float) -> bool:
    """Whether TradingView refuses a fill whose position needs ``margin``, in the tick regime.

    Both sides go to the grid of the margin's 10th significant digit, the equity
    rounded half up and the margin floored: the fill is refused only when the
    equity is a whole grid unit short.

    :param equity: The equity the fill is margined against
    :param margin: The margin the position needs after the fill
    :return: True when the fill is refused
    """
    if not (0.0 < equity < margin < math.inf):
        return margin > equity
    need = Decimal(repr(margin))
    unit = Decimal(1).scaleb(need.adjusted() - 9)
    return (Decimal(repr(equity)).quantize(unit, rounding=ROUND_HALF_UP)
            < need.quantize(unit, rounding=ROUND_FLOOR))


# noinspection PyProtectedMember,PyShadowingNames,PyShadowingBuiltins,unused-parameter,DuplicatedCode
def entry(id: str, direction: direction.Direction, qty: int | PyneFloat = na_float,
          limit: int | float | None = None, stop: int | float | None = None,
          oca_name: str | None = None, oca_type: _oca.Oca | None = None,
          comment: str | None = None, alert_message: str | None = None,
          disable_alert: bool = False):
    """
    Creates a new order to open or add to a position. If an order with the same id already exists
    and is unfilled, this command will modify that order.

    :param id: The identifier of the order
    :param direction: The direction of the order (long or short)
    :param qty: The number of contracts/lots/shares/units to buy or sell
    :param limit: The price at which the order is filled
    :param stop: The price at which the order is filled
    :param oca_name: The name of the order cancel/replace group
    :param oca_type: The type of the order cancel/replace group
    :param comment: Additional notes on the filled order
    :param alert_message: Custom text for the alert that fires when an order fills
    :param disable_alert: If true, the strategy does not trigger an alert when the order fills
    """
    if lib._lib_semaphore or lib._strategy_suppressed or _orders_blocked:
        return

    script = lib._script
    position = script.position

    if _entry_flip is not None:
        open_seq: int | None = None
        if isinstance(position, SimPosition):
            for binding in position._entry_book:
                if binding.entry_id == id:
                    open_seq = binding.seq
        if _entry_flip.flip(id, id in position.entry_orders, open_seq,
                            limit is not None and stop is not None
                            and limit == limit and stop == stop):
            # The opposite side at the same moment and price: a level the price
            # reaches from below triggers a buy stop or a sell limit alike
            direction = short if direction == long else long
            limit, stop = stop, limit

    # Risk management: Check if trading is halted
    if position.risk_halt_trading:
        return

    # Intraday-cap freeze gate: once ``strategy.risk.max_intraday_filled_orders``
    # is reached for the current day, TradingView blocks all subsequent entry
    # placements until the next trading day. Dropping only the fill is not
    # enough — an entry placed on a latched bar would survive the day rollover
    # and fire a phantom entry at the new day's open, where the counter has
    # already reset. Block the placement itself, matching TV's broker emulator.
    if position._is_intraday_filled_cap_reached():
        return

    # We need a signed size instead of qty, the sign is the direction
    direction_sign: float = (-1.0 if direction == short else 1.0)

    if not (limit == limit):  # is_na_arg
        limit = None
    elif limit is not None:
        # We need negative direction for entry limit orders - NOTE: it is tested
        limit = _price_round(limit, -direction_sign)
    if not (stop == stop):  # is_na_arg
        stop = None
    elif stop is not None:
        stop = _price_round(stop, direction_sign)

    # A default-sized (no explicit qty) price-based order resolves its
    # quantity at the actual fill price; for those the size computed here is
    # only the placement estimate used for the margin check and order
    # bookkeeping. A MARKET entry keeps this size: TV sizes it from the
    # mark-to-market equity and close of the placement bar (probe-verified on
    # BINANCE:BTCUSDT 30m: flat entries 13281/13281, reversal flips
    # 26560/26561 exact). The sizing price is the price the order would
    # execute at NOW — the current price when immediately executable, the
    # limit/stop price while it rests. "Would execute at" includes slippage:
    # a market entry is sized at the placement close pushed the adverse way
    # for its direction (measured 2026-08-13, Triple CCI BINANCE:BTCUSDT
    # 240m, slippage=5: close+signed-slip fits 47/47 sized entries, raw
    # close only 44/47 — the misses are all one lot step high).
    deferred_default = not (qty == qty)  # is_na_arg
    exec_price = 0.0  # only meaningful when deferred_default
    if deferred_default:
        exec_price = position.c
        if stop is not None:
            exec_price = max(stop, exec_price) if direction_sign > 0 else min(stop, exec_price)
        if limit is not None:
            # A stop-limit executes at its stop price capped by its limit
            exec_price = min(limit, exec_price) if direction_sign > 0 else max(limit, exec_price)
        if limit is None and stop is None:
            slippage = lib._script.slippage
            if slippage > 0 and isinstance(position, SimPosition):
                exec_price = float(exec_price) + direction_sign * syminfo.mintick * slippage
        qty = _default_entry_qty(exec_price)

    # qty must be a positive FINITE number. The range test also drops NaN and
    # infinity, which a plain ``qty <= 0.0`` test lets through: default sizing
    # hands back NaN when it has nothing to compute from (an na
    # ``default_qty_value``, or an equity gone NaN), and both non-finite values
    # then blow up the integer conversion inside ``_size_round``, halting the
    # whole script. An unsizable order is dropped like a zero-sized one below.
    # This is PyneCore robustness, not a TradingView rule: ``default_qty_value``
    # is a const float that rejects na at compile time (CE10034 on a TV probe),
    # so a compiled script cannot reach this state -- hand-written Pyne code can.
    # An explicit qty of exactly 0 is NOT dropped here: TradingView treats it as
    # a quantity that snaps to zero lots (see below), so it still reverses an
    # opposite position and still removes the pending order of the same id.
    # MEASURED on CAPITALCOM:EURUSD 60m (102 cycles per case): a stop entry
    # re-issued from flat with qty 0 never fills; with a long open, a qty 0
    # short closes the long and opens nothing. A live broker has no zero order
    # to send, so it keeps dropping the call.
    if not (0.0 <= qty < math.inf):  # unsizable_qty
        return
    if qty == 0.0 and not isinstance(position, SimPosition):
        return

    size = qty * direction_sign

    # Re-placing an entry under an id that already has an unfilled order from this
    # same bar MODIFIES that order. For a market entry the modification carries the
    # raw qty only: the reversal flip the replaced order was built with is not
    # computed again. One re-placed with a limit or a stop is built with its flip.
    # Measured on TradingView (BINANCE:BTCUSDT 30m): with a 10-contract long open,
    # one strategy.entry(short, 4) reverses to 4 short, while the SAME call issued
    # twice on one bar sells only 4 and leaves 6 long.
    existing_entry = position.entry_orders.get(id)
    skip_flip = (existing_entry is not None and not existing_entry.cancelled
                 and limit is None and stop is None
                 and existing_entry.bar_index == int(lib.bar_index))

    # The Pine-side lot floor is a backtest-only quantization: TV silently
    # snaps a sub-lot size to zero and drops the order. In broker mode the
    # exchange owns the quantity grid — the plugin quantizes onto the venue
    # step and emits an explicit below-minimum skip. Flooring here would
    # instead drop a below-grid signal silently, before the order is ever
    # built, hiding an invalid live signal from the operator. Keep the raw
    # requested qty in broker mode so the sync engine dispatches it and the
    # plugin's quantity preflight reports the skip.
    if isinstance(position, SimPosition):
        size = _size_floor(size) if deferred_default \
            else direction_sign * _explicit_qty_round(float(qty))
        # A quantity that snaps to zero lots still REVERSES: TV closes the
        # opposite position and opens nothing. Measured on BINANCE:BTCUSDT 30m
        # (mincontract 1e-5): a 9e-6 short against a 0.001 long books the closed
        # trade and leaves the position flat, while the same 1.9e-5 short from
        # flat opens exactly one lot. The zero size nets to a pure close through
        # the reversal flip below for a price-based order, and through the
        # zero-size closing leg the market path already builds; an order with
        # nothing to close is dropped outright.
        # Dropping it still MODIFIES the pending order of the same id: that order
        # is gone, not left resting at its old qty and price. Measured on
        # CAPITALCOM:EURUSD 30m (mincontract 0.1): a resting 0.1 buy limit
        # re-issued with qty 0.05 on a later bar never fills afterwards (0 fills
        # vs 285 without the re-issue), with the position flat, with a long
        # already open, on the placing bar itself, and for a default-sized
        # re-issue that floors to zero lots.
        if size == 0.0 and (skip_flip or position.size == 0.0
                            or position.sign == direction_sign):
            if existing_entry is not None:
                position._remove_order(existing_entry)
            return

    # Creation-time margin check for entry orders (TradingView backtest behavior).
    # TV cancels an entry order it cannot open: required margin is evaluated at
    # the CURRENT price (the "LastPrice" of its margin formula), with the order
    # sized at the price it would execute at now. A resting buy limit below the
    # market at 100% percent_of_equity sizing therefore never opens (required =
    # equity * price / limit > equity), while a resting sell limit above the
    # market and any immediately executable order fit within equity.
    # Skip in broker mode: the exchange enforces margin authoritatively, and the script's
    # equity view can drift from the exchange (funding, fees, transfers) — making the
    # local check a source of silent false positives rather than a safety net.
    placed_funds: tuple[float, float, float] | None = None
    if isinstance(position, SimPosition):
        margin_percent = (script.margin_short if direction_sign < 0
                          else script.margin_long)
        if margin_percent > 0:
            margin_ratio = margin_percent / 100.0
            if limit is None and stop is None:
                slippage_amount = script.slippage * syminfo.mintick
                check_price = position.c + slippage_amount * direction_sign
            else:
                check_price = position.c
            equity = script.initial_capital + position.netprofit + position.openprofit
            # Margin/equity are in account currency — convert via pointvalue.
            pv = _account_point_value()
            margin_needed = abs(size) * check_price * pv * margin_ratio
            # An entry ADDING to an open position of its own side is judged with the
            # margin of the whole resulting position: the held part valued at the
            # close, without slippage. MEASURED on CAPITALCOM:EURUSD 30m, both
            # regimes: How to use Leverage and Margin in PineScript (3000% sizing at
            # 1.667% margin) admits 106 and refuses 503 pyramid adds, 609/609 against
            # the whole position and 106/609 against the new order alone; a long add
            # sized between "held at the close" and "held at its entry price" fills
            # on 2006/2013 (100k capital, tick regime) and 2012/2013 (5k, float)
            # attempts, the rest refused at the fill by an open that gapped up.
            held = (abs(position.size)
                    if position.size != 0.0 and position.sign == direction_sign else 0.0)
            if held:
                held_margin = held * position.c * pv * margin_ratio
                margin_needed += held_margin
                placed_funds = (equity, held_margin, held)
            # From 1e9 equity ticks upward (see _in_tick_regime) TV runs this
            # creation-time check as a quantized gate (see _tick_gate_admits):
            # the order is cancelled unless the equity reaches the grid
            # threshold of the required margin. At 100% of equity a budget that
            # rounded up can buy a size the raw equity does not cover, which is
            # refused here. A price-based order is judged on its placement
            # estimate and re-sized at the fill.
            # Measured on BINANCE:BTCUSDT 30m: Hybrid 2025-08-25 05:00
            # (equity 18.58M, surplus 0.19 tick) was rejected on TV and
            # refilled one bar later; MAB corpus entries at 1.06M/1.32M
            # equity fill despite the same tick geometry.
            # The tick grid below divides an account-currency equity by the SYMBOL's
            # mintick. That was measured on a chart whose quote currency is the account
            # currency, so the mismatch never showed; with an account rate != 1 the grid's
            # unit is undefined. Converted accounts are left as measured rather than
            # guessed at.
            mintick = syminfo.mintick
            if _in_tick_regime(equity, mintick):
                rfactor = syminfo._size_round_factor  # noqa
                lots = round(abs(size) * rfactor)
                if lots > 0:
                    gate_price = position.c
                    if script.slippage and limit is None and stop is None:
                        gate_price = _gate_exec_price(
                            position.c, script.slippage * direction_sign, mintick)
                    # The held lots join the gate as part of one position. Measured
                    # without slippage only; with slippage the held part is valued
                    # at the execution price too (inference, no witness).
                    lots += round(held * rfactor)
                    if not _tick_gate_admits(equity, lots, rfactor, pv, margin_ratio,
                                             mintick, position.c, gate_price):
                        # The gate refuses to OPEN, which for a reversal is not
                        # the same as cancelling: the closing leg lives on.
                        _suppress_opening_leg(position, id, direction_sign,
                                              oca_name, oca_type, comment,
                                              alert_message)
                        return
            elif margin_needed > equity:
                # Below the gate the refusal to open is the same refusal: a market
                # reversal still closes the opposite position. MEASURED
                # (BINANCE:BTCUSDT 30m): a short entry of 1.0002x, 1.02x and 5x the
                # equity against an open long closes that long at the next open in
                # 498 of 498 cycles (exit named after the entry) and opens nothing.
                if limit is None and stop is None:
                    _suppress_opening_leg(position, id, direction_sign, oca_name,
                                          oca_type, comment, alert_message)
                return

    # The pyramiding limit is judged when the command RUNS, against the position
    # the body sees — a rejected entry is gone for good, it does not wait for the
    # next open to be reconsidered. MEASURED on BINANCE:BTCUSDT 240 (pyramiding=1,
    # probe "PYR probe 1/2"): a second entry placed while the position is open
    # never fills, whether that position is flattened by a same-body
    # ``strategy.close(immediately=true)`` or by an ordinary close order filling at
    # the very open the entry would have used, and regardless of the entry id.
    # Market orders are re-checked at processing time as well, for the entries
    # queued together in one body that only fill one after another.
    # What the gate reads is the position as the market orders already placed on
    # this bar leave it (see _pyramid_sign_for_entry and _pyramid_count_for_entry),
    # not the raw position.
    # A call that MODIFIES this bar's unfilled order under the same id (see
    # skip_flip) adds no entry, so the limit has nothing to judge -- rejecting it
    # would leave the order it was meant to rewrite standing. MEASURED on the wild
    # `Strategy for UT Bot Alerts indicator` reference (BINANCE:BTCUSDT 30m), whose
    # two near-identical blocks issue the same entry twice per signal bar: TV takes
    # the second call's flip-free quantity, reversing a 28.20314 long into a
    # 2.10875 short rather than the 30.31189 the first call's flip would open.
    # The flip quantity stays price-order-only: a market order gets it at
    # processing time.
    # This is the only pyramiding gate a price-based entry passes: one placed while
    # the limit still had room fills whenever it triggers, even after a sibling has
    # opened the position. A rejected call still MODIFIES the pending order of the
    # same id: that order is gone, not left resting. MEASURED on CAPITALCOM:EURUSD
    # 30m (pyramiding=1, probe "PYR fill probe", 1191 cycles): of two long stops A
    # and B placed together while flat, B fills when it triggers on a later bar
    # with A open (529/529), and never fills once the same strategy.entry("B")
    # call is repeated on A's fill bar (0/529).
    flip_extra = 0.0
    if not skip_flip and position._pyramid_sign_for_entry() == direction_sign:
        # Check pyramiding limit for entry orders adding to existing position
        if lib._script.pyramiding <= position._pyramid_count_for_entry():
            # Pyramiding limit reached - don't add the order
            if existing_entry is not None:
                position._remove_order(existing_entry)
            return
        # A market entry placed as an ADD stays one: it is never given a flip at
        # processing, even when the reversal ahead of it on this bar is refused at
        # its fill and the position it meets is still the opposite one. It then
        # nets into that position: it closes it and opens only what is left.
        # MEASURED on CAPITALCOM:EURUSD 30m (pyramiding=10, 100% equity, two
        # same-direction market entries under different ids against an open
        # position): when the first, reversing entry is refused at the next open,
        # the second closes the position and opens `qty - |position|`, 541/541
        # longs and 568/568 shorts.
        if (limit is None and stop is None and position.size != 0.0
                and position.sign != direction_sign):
            skip_flip = True

    elif limit is not None or stop is not None:
        if not skip_flip:
            # TradingView calculates the flip quantity at order creation time,
            # not at execution time. If we have an opposite direction position,
            # we need to add the position size to the order size to flip it.
            # This means the order will first close the existing position,
            # then open a new one in the opposite direction.
            # The position it reads is the one the market closes already placed
            # on this bar leave behind (see _size_flippable_by_entry).
            flippable = position._size_flippable_by_entry()
            size -= flippable  # Subtract because the position has the opposite sign
            flip_extra = abs(flippable)

    order = Order(id, size, order_type=_order_type_entry, limit=limit, stop=stop, oca_name=oca_name,
                  oca_type=oca_type, comment=comment, alert_message=alert_message)
    if size == 0.0:
        # It only closes an opposite position; the constructor reads no sign off a zero size
        order.sign = direction_sign
    _rest_as_stop_limit(position, order)
    order.skip_flip = skip_flip
    order.flip_extra = flip_extra
    order.placed_funds = placed_funds
    # Only price-based orders re-size at execution; a market entry keeps its
    # placement-time (signal close) quantity — TV rejects it at the next open
    # when that quantity can no longer be margined, rather than re-sizing.
    # The money budget is frozen now, at placement — the fill only supplies
    # the per-unit cost (see _resolve_deferred_qty).
    if deferred_default and (limit is not None or stop is not None):
        order.deferred_qty = True
        budget = _default_entry_budget(float(exec_price))
        if budget is not None:
            order.budget_money = budget[0]
            order.budget_pv = _account_point_value()
            order.budget_price = float(exec_price)
    # Store in entry_orders dict
    position._add_order(order)


def _stop_limit_sizing_price(order_: Order, fill_price: float) -> float:
    """The price a default-sized stop-limit order is sized at when it fills.

    MEASURED: TradingView sizes it at the price it would have executed at when
    placed -- the stop path capped by the limit, ``min(max(stop, close), limit)``
    for a buy -- with no slippage, wherever it fills. Probe sl8 (BINANCE:BTCUSDT
    30m, slippage 5): 2775/2775 entries exact, gapped fills at the open included,
    while sizing at the fill price, or with slippage either way, leaves 24-87
    one-lot misses. The wild `Volume Difference Delta Cycle Oscillator`
    (BINANCE:ETHUSDT 240) separates it from fill-price sizing even without
    slippage: a buy stop-limit placed at a 608.31 close with its stop passed and
    its limit at 609.42 rests past a 609.84 open, fills at 609.42 inside the bar,
    and is sized at 608.31 (2020-12-21 16:00).

    :param order_: The triggered stop-limit order
    :param fill_price: The price it fills at, the fallback without a frozen price
    :return: The sizing price
    """
    return order_.budget_price if order_.budget_price is not None else fill_price


def _rest_as_stop_limit(position: PositionBase, order_: Order) -> None:
    """Make a backtest order placed with both ``stop`` and ``limit`` a stop-limit order.

    It rests as a plain stop order until the stop triggers (see
    ``SimPosition._trigger_stop_limit``). A broker order keeps both prices: the
    plugin places the stop-limit order on the venue.

    :param position: The position the order is placed on
    :param order_: The freshly built entry or ``strategy.order`` order
    """
    if order_.limit is not None and order_.stop is not None and isinstance(position, SimPosition):
        order_.stop_limit = order_.limit
        order_.limit = None


# noinspection PyShadowingBuiltins,PyProtectedMember
def _suppress_opening_leg(position: PositionBase, id: str, direction_sign: float,
                          oca_name: str | None, oca_type: _oca.Oca | None,
                          comment: str | None, alert_message: str | None) -> None:
    """Keep an entry TradingView refuses to open alive as a reversal's closing leg.

    :param position: The simulated position the order belongs to
    :param id: The entry's id
    :param direction_sign: +1 for a long entry, -1 for a short one
    :param oca_name: OCA group name of the original order
    :param oca_type: OCA type of the original order
    :param comment: Comment of the original order
    :param alert_message: Alert message of the original order
    """
    # A refusal to open is not a cancellation when the entry also reverses: TV
    # closes the opposite position at the next open and suppresses the opening
    # leg only. Measured on the wild corpus script
    # `Hybrid: RSI + Breakout + Dashboard` (BINANCE:BTCUSDT 30m, 100%
    # percent_of_equity) at 2026-05-14 15:00, where the short closes at the bar
    # open and the long first fills a bar later, from the re-issued and
    # re-judged entry. The zero size nets to a pure close through the reversal
    # flip at order processing.
    if position.size == 0.0 or position.sign == direction_sign:
        return
    closing_leg = Order(id, 0.0, order_type=_order_type_entry, oca_name=oca_name,
                        oca_type=oca_type, comment=comment,
                        alert_message=alert_message)
    closing_leg.sign = direction_sign
    position._add_order(closing_leg)


def _exit_book_slot_stable(orderbook: PriceOrderBook, order_: Order) -> bool:
    """True if re-indexing ``order_`` in the price book would be a pure no-op.

    :meth:`PriceOrderBook.remove_order` followed by :meth:`~PriceOrderBook.add_order`
    appends the order at the BACK of every bucket it sits in, and the bucket order
    is what the closing-leg walks read (they iterate the book directly instead of
    sorting by ``Order.act_seq``). The pair is therefore
    unobservable only while the order is alone at each of its levels -- the level
    is then dropped and re-inserted at the same sorted position, and its bucket
    and price set come back identical.

    :param orderbook: The price book the order rests in.
    :param order_: The resting order an unchanged re-issue would re-index.
    :return: True if the re-index can be skipped without changing the book.
    """
    prices = orderbook.order_prices.get(order_)
    if prices is None:
        return False
    stop_ = order_.stop
    limit_ = order_.limit
    if stop_ is None:
        expected = () if limit_ is None else (limit_,)
    elif limit_ is None or limit_ == stop_:
        expected = (stop_,)
    else:
        expected = (stop_, limit_)
    if len(prices) != len(expected):
        return False
    buckets = orderbook.orders_at_price
    for price in expected:
        bucket = buckets.get(price)
        if bucket is None or len(bucket) != 1 or bucket[0] is not order_:
            return False
    return True


def _exit_share(qty: PyneFloat, qty_percent: PyneFloat, init_size: float, left: float) -> float:
    """Quantity a ``strategy.exit`` call takes off an entry in the simulator.

    MEASURED on live TradingView (BINANCE:BTCUSDT 30m probes): a late ``qty_percent=50``
    or ``qty=1`` exit issued while a no-qty exit holds the entry never creates an order
    (553/553 cycles), and against a ``qty_percent=75`` exit the same call is reduced to
    the remaining 25%.

    :param qty: The ``qty`` argument of the call
    :param qty_percent: The ``qty_percent`` argument of the call
    :param init_size: ORIGINAL size of the entry
    :param left: What the calls served before this one left of the entry
    :return: The lot-exact quantity, 0.0 when nothing is left
    """
    if qty == qty:  # is_na_arg
        # MEASURED (BINANCE:BTCUSDT 30m, 2026-10-02, minlot probes): an explicit qty
        # that floors to zero lots (0, or half a lot) closes the rest: beside a 20-lot
        # sibling of a 50-lot entry it closes the other 30.
        asked = _explicit_qty_round(qty)
        if asked == 0.0:
            return _size_round(left)
        return asked if qty < left else _size_round(left)
    if qty_percent == qty_percent:  # is_na_arg
        return _qty_percent_round(min(init_size * (qty_percent * 0.01), left), left)
    return _size_round(left)


# noinspection PyProtectedMember,PyShadowingNames
def _exit_leg(position: PositionBase, exit_id: str, from_entry: str,
              entry_seq: int | None, direction: float, init_size: float,
              qty: PyneFloat, qty_percent: PyneFloat,
              profit: PyneFloat, limit: PyneFloat, loss: PyneFloat, stop: PyneFloat,
              trail_price: PyneFloat, trail_points: PyneFloat, trail_offset: PyneFloat,
              oca_name: PyneStr,
              comment: PyneStr, comment_profit: PyneStr, comment_loss: PyneStr,
              comment_trailing: PyneStr,
              alert_message: PyneStr, alert_profit: PyneStr, alert_loss: PyneStr,
              alert_trailing: PyneStr, named: bool = False, at_fill: bool = False) -> bool:
    """Issue ONE sticky exit leg of a ``strategy.exit`` call.

    A resting leg the call would rebuild unchanged is kept as it is; any other
    call replaces the leg with a new order. In the simulator a call that finds nothing left
    of its entry has no order, only its place among the calls (see :class:`_IdleExit`).

    :param position: The position the leg is placed on.
    :param exit_id: The ``id`` argument of the ``strategy.exit`` call.
    :param from_entry: The entry id this leg binds to.
    :param entry_seq: The filled entry the leg binds to, or None while its entry is pending.
    :param direction: Sign of the position (or pending entry) the leg closes.
    :param init_size: ORIGINAL size of the entry the leg reserves its slice off.
    :param qty: The ``qty`` argument of the call.
    :param qty_percent: The ``qty_percent`` argument of the call.
    :param profit: The take-profit distance in ticks.
    :param limit: The take-profit price.
    :param loss: The stop-loss distance in ticks.
    :param stop: The stop-loss price.
    :param trail_price: The trailing stop activation price.
    :param trail_points: The trailing stop activation distance in ticks.
    :param trail_offset: The trailing stop offset in ticks.
    :param oca_name: The OCA group name, or na for the per-leg default group.
    :param comment: Comment of the filled order.
    :param comment_profit: Comment of a take-profit fill.
    :param comment_loss: Comment of a stop-loss fill.
    :param comment_trailing: Comment of a trailing-stop fill.
    :param alert_message: Alert text of the filled order.
    :param alert_profit: Alert text of a take-profit fill.
    :param alert_loss: Alert text of a stop-loss fill.
    :param alert_trailing: Alert text of a trailing-stop fill.
    :param named: The call states a ``from_entry``.
    :param at_fill: The fill of its entry issues the leg, not the script: a trail starts
        at the fill price (see :meth:`~SimPosition._activate_trails_on_fill`).
    :return: Whether the slice of the entry the call holds changed, so what it leaves the
        later calls did too (simulator only).
    """

    # Sticky bracket (TV semantics): a leg is identified by (id, from_entry,
    # entry_seq) — TradingView issues one leg per FILLED ENTRY, so two pyramid
    # adds sharing a from_entry id get a leg each and each is consumed on its
    # own. ``entry_seq`` is None only while the leg still waits on a pending
    # entry order; :meth:`SimPosition._bind_entry` hands it over on the fill.
    # Re-issuing it every bar updates its prices, but a leg that already fired
    # its slice must not be resurrected (the ``consumed`` tombstone). The
    # reservation is recomputed on every issue: ``init_size`` is the ORIGINAL size
    # of the entry the leg is bound to, frozen at the fill, or, for a leg still
    # waiting on an entry order, that order's CURRENT size, until the fill settles
    # it (see :meth:`SimPosition._hand_over_leg`).
    exit_key = _exit_key(exit_id, from_entry, entry_seq)
    existing = position.exit_orders.get(exit_key)
    sim = position if isinstance(position, SimPosition) else None
    # Kept as stated: an entry filling later gets a leg off this call without the
    # script re-stating it (see SimPosition._cover_entry).
    issue_args = (qty, qty_percent, profit, limit, loss, stop, trail_price, trail_points,
                  trail_offset, oca_name, comment, comment_profit, comment_loss,
                  comment_trailing, alert_message, alert_profit, alert_loss, alert_trailing)
    if existing is not None and existing.consumed:
        existing.issue_args = issue_args
        if existing.spawn_spent and sim is not None:
            sim._call_rank = existing.call_rank = existing.call_no = sim._call_rank + 1
        existing.spawn_spent = False
        return False

    # A leg of a flipped entry is the mirror image of the leg the script states:
    # each level is reflected through the entry's fill price, which keeps its
    # distance and moves it to the other side. Before the fill the levels wait in
    # ``mirror_levels`` and resolve with the fill (SimPosition._resolve_tick_exit).
    mirror_levels: tuple[float | None, float | None, float | None] | None = None
    if (_entry_flip is not None and sim is not None
            and _entry_flip.is_flipped(from_entry, entry_seq)):
        fill = sim._entry_fill_price(from_entry, entry_seq)
        if fill is not None:
            if limit == limit:  # is_na_arg
                limit = 2.0 * fill - limit
            if stop == stop:  # is_na_arg
                stop = 2.0 * fill - stop
            if trail_price == trail_price:  # is_na_arg
                trail_price = 2.0 * fill - trail_price
        elif limit == limit or stop == stop or trail_price == trail_price:  # is_na_arg
            mirror_levels = (limit if limit == limit else None,  # is_na_arg
                             stop if stop == stop else None,  # is_na_arg
                             trail_price if trail_price == trail_price else None)  # is_na_arg
            limit = stop = trail_price = na_float

    # A call whose price/tick args ALL resolve to na arms no trigger -- e.g.
    # brackets computed from a flat position_avg_price (na) on a bar before the
    # entry fills. It is not a level-less market close that fires at the next
    # open: it replaces the resting leg of the same id with an order that can
    # never fill. MEASURED on TradingView (CAPITALCOM:EURUSD 60): after a
    # trailing exit, a same-id ``strategy.exit(id, from_entry, stop = na)``
    # yields the trade list of ``strategy.cancel(id)`` byte for byte (33 trades
    # where keeping the leg gives 34), with or without ``qty_percent``, while an
    # entry order of the same id stays pending.
    # The level-less order still HOLDS its slice of the entry, both against a
    # filled entry and against a pending one, and a later call with levels
    # re-arms it. MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 10-lot long,
    # legs A = 80% and B = 50% on one limit, A issued first each bar): B issued
    # once with ``limit = na`` beforehand fills 5 + 5 instead of A's 8 + 2, and
    # with a pending entry the legs issued AFTER the entry call on its bar --
    # all-na, as a flat position_avg_price makes them -- take the entry before
    # the legs issued above the call (probes xb/xc, 4 x ~135 cycles each).
    # A live broker gets no such order: the plugin would dispatch a level-less
    # exit as a market close, so there the call only cancels the resting leg.
    dormant = mirror_levels is None and not (
            limit == limit or stop == stop or profit == profit or loss == loss
            or trail_price == trail_price or trail_points == trail_points)  # is_na_arg
    if dormant and sim is None:
        if existing is not None:
            position._remove_order(existing)
        return False

    is_rest_leg = not (qty == qty) and not (qty_percent == qty_percent)  # is_na_arg
    bound = abs(init_size)
    rank = call_no = 0
    if sim is not None:
        # The place of the call on the entry stays the one of its first issue
        idle = sim._idle_exits.pop(exit_key, None) if sim._idle_exits else None
        holder = existing or idle
        if holder is not None:
            rank = holder.call_rank
            call_no = holder.call_no
            if holder.spawn_spent:
                sim._call_rank = call_no = sim._call_rank + 1
        else:
            sim._call_rank = call_no = rank = sim._call_rank + 1
        held_before = holder.reserved_size if holder is not None else 0.0
        binding = sim._binding(entry_seq)
        if binding is not None and not at_fill:
            sim._place_no += 1
            binding.stated = sim._place_no
        reserved = _exit_share(qty, qty_percent, bound, sim._left_for_call(
            entry_seq, rank, bound if binding is None else binding.bound))
        # A withdrawn order of the entry comes back with this call, so the entry is dealt
        # again even when the call's own slice is the same
        changed = reserved != held_before or (bool(sim._idle_exits) and any(
            other.withdrawn and other.entry_seq == entry_seq for other in sim._idle_exits.values()))
        # A leg waiting on a PENDING entry is issued even when that order has nothing
        # bindable yet -- a reversal re-issued with qty 0 only closes, but the part of its
        # frozen flip that finds nothing left to close still opens under the entry's id.
        # MEASURED on CAPITALCOM:EURUSD 60m (127-128 cycles per case; long 1 closed by a
        # market close at the open, short stop entry filling right after it and opening
        # 1): a stop leg issued only while the entry had qty 0 fires on the entry's fill
        # bar; a leg first issued at a level that triggers at once and re-issued at a far
        # level while the entry had qty 0 does NOT fire there (the re-issue moved it), and
        # the reverse order fires.
        if reserved <= 0.0 and entry_seq is not None:
            if existing is not None:
                sim._remove_order(existing)
            sim._idle_exits[exit_key] = _IdleExit(
                exit_id, from_entry, entry_seq, named, rank, 0.0, issue_args, call_no=call_no)
            return changed
    else:
        changed = False
        if qty == 0.0:
            is_rest_leg = not (qty_percent == qty_percent)  # is_na_arg
            qty = na_float
        # Sibling legs reserve slices of the SAME entry first-come-first-served
        # (consumed siblings keep their reservation until the entry fully closes). Only
        # sticky exit legs (book_seq is None) count as siblings; a stacked
        # strategy.close()/close_all() partial (book_seq set) is an immediate market
        # close, not a reservation against this leg.
        # A sibling that reserved its slice against a DIFFERENT bound size holds a
        # stale share: the entry order it waits on was re-placed at a smaller size.
        # It re-derives its own slice the next time the script issues it, so it must
        # not block this leg in the meantime -- otherwise a shrunk bracket stays
        # frozen at its first size and stops tracking the stop level the script
        # keeps moving.
        # A leg restored by ``BrokerPosition.reconstruct_exit_order`` after a restart
        # carries no basis at all (``bound_size`` stays 0.0; an issued leg with a zero
        # bound waits on a pending entry and reserves nothing, so counting it adds
        # nothing). It still holds a real live broker reservation, so it counts until
        # the script re-issues it and stamps its own basis; skipping it would let the
        # reissued sibling reserve the whole entry and protect more exposure than the
        # script allocated.
        unreserved = bound
        for o in position.exit_orders.values():
            if (o.entry_seq == entry_seq and o.order_id == from_entry
                    and o is not existing
                    and o.book_seq is None
                    and (o.bound_size == bound or o.bound_size == 0.0)):
                unreserved -= o.reserved_size
        # A venue position can be smaller than syminfo.mincontract after the
        # conversion to its own units, so the raw reservation goes to the plugin,
        # which quantizes it.
        if qty == qty:  # is_na_arg
            reserved = min(abs(qty), unreserved)
        elif qty_percent == qty_percent:  # is_na_arg
            reserved = min(bound * (qty_percent * 0.01), unreserved)
        else:
            reserved = unreserved
        if reserved <= 0.0:
            return False
    size = -direction * reserved

    # Store tick values for later calculation when entry price is known
    profit_ticks: float | None = profit if profit == profit else None  # is_na_arg
    loss_ticks: float | None = loss if loss == loss else None  # is_na_arg
    trail_points_ticks: float | None = trail_points if trail_points == trail_points else None  # is_na_arg
    # TradingView truncates a fractional ``trail_offset`` tick count to
    # whole ticks (like its qty precision). Verified against a TV
    # reference (BINANCE:BTCUSDT 30m, ``trail_points=trail_offset=
    # atr*mult``): TV's trailing fills land at ``water mark -/+
    # floor(offset_ticks) * mintick``, while fractional ticks would round
    # half the fills one tick further. ``trail_points`` stays fractional:
    # the activation price resolves with directional tick-rounding
    # (bracket trail probe 91, ``trail_points=atr``, matches TV that way).
    # A negative offset trails like an offset of 0. MEASURED on CAPITALCOM:EURUSD
    # 30m (623 long and 616 short trades, ``trail_price=`` and ``trail_points=``
    # forms): ``trail_offset=-5`` produces the trade list of ``trail_offset=0``
    # trade for trade -- the stop never sits beyond the water mark.
    _trail_offset = trail_offset if trail_offset == trail_offset else None  # is_na_arg
    if _trail_offset is not None:
        _trail_offset = max(float(int(_trail_offset)), 0.0)
    _trail_price = trail_price if trail_price == trail_price else None  # is_na_arg
    _trail_price_issued = _trail_price

    # A missing ``trail_offset`` does NOT disable the trailing leg. TradingView's
    # compile rule only requires the offset when the trailing pair is the
    # exit's SOLE trigger; alongside ``stop``/``limit`` the call compiles, and the
    # TV reference exports (pynecomp bracket trail probes 88-91) prove the trailing
    # stop arms with an offset of 0 ticks. The offset-0 default is applied at
    # ``Order`` construction.

    _limit = limit if limit == limit else None  # is_na_arg
    if _limit is not None:
        _limit = _price_round(_limit, direction)
    _stop = stop if stop == stop else None  # is_na_arg
    if _stop is not None:
        _stop = _price_round(_stop, -direction)
    # The activation level is a level the price must REACH, like the limit: it
    # rounds away from the position (up for a long's exit, down for a short's),
    # the same way a ``trail_points`` level resolves. MEASURED on
    # CAPITALCOM:EURUSD 30m, ``trail_price=avg*(1+-0.0007)``, offset 0: TV's
    # activation fills land on the rounded-away tick on 623/623 long and
    # 615/616 short trades (the last one sits on a bar TV served differently in
    # two fetches); rounding toward the position missed 507 and 510.
    if _trail_price is not None:
        _trail_price = _price_round(_trail_price, direction)

    # A na string is the empty string: either one leaves the text unset
    _comment = comment or None
    _alert_message = alert_message or None
    _comment_profit = comment_profit or None
    _comment_loss = comment_loss or None
    _comment_trailing = comment_trailing or None
    _alert_profit = alert_profit or None
    _alert_loss = alert_loss or None
    _alert_trailing = alert_trailing or None

    # Default OCA settings for strategy.exit() - matches TradingView behavior.
    # Pine's strategy.exit() has no oca_type parameter: its legs always form a
    # reduce group. If no oca_name is specified, create a default one. It is
    # per ENTRY as well as per exit id: the legs TradingView issues for two
    # pyramid adds are independent, so one add's fill must not reduce the
    # other's leg. The name is built into a local -- assigning the caller's
    # ``oca_name`` would leak the first entry's group onto every later leg.
    # A na name -- the empty string or a typeless na -- names no group
    _oca_name = oca_name or f"__exit_{exit_id}_{from_entry}_{entry_seq}_oca__"

    # Unchanged re-issue: the resting leg already IS the order this call would
    # build, so replacing it is pure cost. ``SimPosition._add_order`` would
    # re-stamp ``bar_index``/``placed_fill_seq``, hand the new order the resting
    # one's queue places (``_keep_places`` keeps them all -- every field it
    # compares is required equal here) and re-index it in the price book; the
    # two stamps are reproduced in place and the re-index is skipped only where
    # :func:`_exit_book_slot_stable` proves it cannot move the leg inside a
    # bucket. ``_seed_trail_at_issue`` returns on its first line for a leg with
    # no trailing pair, which is why the whole early-out is gated on one.
    # Every remaining slot of a fresh ``Order`` is either compared above or
    # required to still hold its construction default, so nothing an earlier
    # bar mutated (a gap-committed or consumed leg, a spawn-spent call, a
    # bound-entry regrow) can slip through unreset. ``ticks_resolved`` is the
    # one latch left alone: the early-out only takes calls that state no tick
    # offset at all, and ``_resolve_tick_exit`` then moves no level and
    # re-indexes nothing, so the latch's value is unobservable.
    if (existing is not None and sim is not None
            and _trail_price is None and trail_points_ticks is None
            and profit_ticks is None and loss_ticks is None
            and existing.trail_price is None and existing.trail_points_ticks is None
            and not existing.trail_triggered and existing.trail_stop is None
            and existing.size == size and existing.reserved_size == reserved
            and existing.limit == _limit and existing.stop == _stop
            and existing.profit_ticks == profit_ticks
            and existing.loss_ticks == loss_ticks
            and existing.trail_offset == (_trail_offset or 0)
            and existing.bound_size == bound and existing.rest_leg == is_rest_leg
            and existing.oca_type is _oca.reduce and existing.act_seq != 0
            and mirror_levels is None and existing.mirror_levels is None
            and existing.oca_name == _oca_name
            and existing.comment == _comment
            and existing.alert_message == _alert_message
            and existing.comment_profit == _comment_profit
            and existing.comment_loss == _comment_loss
            and existing.comment_trailing == _comment_trailing
            and existing.alert_profit == _alert_profit
            and existing.alert_loss == _alert_loss
            and existing.alert_trailing == _alert_trailing
            and not existing.detached
            and existing.filled_by_type is None and existing.comm_booking is None
            and existing.budget_money is None and existing.filled_qty == 0.0
            and existing.flip_extra == 0.0
            and not (existing.cancelled or existing.gap_committed
                     or existing.spawn_spent
                     or existing.is_market_order or existing.from_entry_na
                     or existing.skip_flip or existing.deferred_qty)
            and _exit_book_slot_stable(sim.orderbook, existing)):
        existing.bar_index = int(lib.bar_index)
        existing.placed_fill_seq = sim._fill_counter
        existing.issue_args = issue_args
        existing.named_entry = named
        return False

    # Add order
    order = Order(
        from_entry, size, exit_id=exit_id, order_type=_order_type_close,
        limit=_limit, stop=_stop,
        trail_price=_trail_price, trail_offset=_trail_offset,
        profit_ticks=profit_ticks, loss_ticks=loss_ticks, trail_points_ticks=trail_points_ticks,
        oca_name=_oca_name, oca_type=_oca.reduce,
        comment=_comment,
        alert_message=_alert_message,
        comment_profit=_comment_profit,
        comment_loss=_comment_loss,
        comment_trailing=_comment_trailing,
        alert_profit=_alert_profit,
        alert_loss=_alert_loss,
        alert_trailing=_alert_trailing
    )
    if size == 0.0:
        # A zero-sized leg gets its quantity when its entry fills; the constructor reads
        # no sign off a zero size.
        order.sign = -direction
    if dormant:
        # No level to index it at and no market fill: it only holds its slice.
        order.is_market_order = False
    if mirror_levels is not None:
        # Its levels come with the flipped entry's fill; until then it is no market close
        order.mirror_levels = mirror_levels
        order.is_market_order = False

    # Sticky bracket (TV semantics): a re-issued live trailing leg keeps its
    # activated high/low-water mark ONLY while its ACTIVATION is unchanged.
    # TradingView carries ONE logical trailing stop across such re-issues -- a
    # fresh Order must inherit the ratcheted ``trail_stop`` instead of re-arming
    # at the bare activation level every bar, which would leave the stop
    # permanently one or more bars behind the carried water mark. A re-issue
    # that moves the activation (a per-bar recomputed atr-based trail, a
    # stricter activation rebased on a pyramid add, ...) is a cancel+replace:
    # the armed state and the carried water mark are dropped and the replaced
    # leg re-arms from the issue bar's CLOSE tick (see ``_seed_trail_at_issue``);
    # the prior bars' extremes stay out of its water mark. Verified against a TV
    # reference (BINANCE:BTCUSDT 30m, per-bar ``trail_points=atr*mult``): TV's
    # re-armed stop anchored to the issue bar's close instead of carrying the
    # prior high-water mark.
    #
    # The activation is compared in the form the script gave it: the entry-
    # anchored ``trail_points`` form by its tick count, ``trail_price`` by the
    # UNROUNDED value. MEASURED on CAPITALCOM:EURUSD 30m (probe re-issuing
    # ``trail_price = avg * 0.9992`` with a constant ``trail_offset`` of 17 every
    # bar, 428 trades): a fill booked on the tick grid (``k * mintick``) can sit
    # one ulp off the close it filled at, so the first re-issue after the fill
    # states a raw level one ulp off the one issued on the entry bar while both
    # round to the same tick. TradingView then re-armed from the close (2 of 2
    # such trades whose outcome tells the two apart); comparing the rounded
    # level carried the old water mark on both.
    #
    # A changed ``trail_offset`` alone moves the stop, not the water mark: the
    # carried leg stays armed and its stop is set the new offset behind the
    # same mark, LOOSER as well as tighter. MEASURED on CAPITALCOM:EURUSD 30m
    # (probe alternating ``trail_offset`` 10 / 25 ticks every bar,
    # ``process_orders_on_close``, 428 trades): 428/428 trade for trade, with the
    # close-pass fill of ``process_orders_at_close``. Without that fill, dropping
    # the armed state on the change missed 78 trades and a stop that only ever
    # tightens missed 70, against 50 for this rule. Without
    # ``process_orders_on_close`` the same probe matches 428/428 too, where the
    # old rule (re-arm on any offset change) matched 353. Integer and fractional
    # offsets (10 / 25 against 10.6 / 25.3, 17 against 17.7) gave TradingView
    # identical trade lists: the offset is truncated before it is compared.
    if existing is not None and (
            existing.trail_price is not None or existing.trail_points_ticks is not None):
        trail_unchanged = (
                (order.trail_points_ticks is not None
                 and existing.trail_points_ticks == order.trail_points_ticks)
                or (order.trail_points_ticks is None
                    and existing.trail_points_ticks is None
                    and existing.trail_price_issued == _trail_price_issued))
        if trail_unchanged and existing.trail_triggered:
            order.trail_triggered = True
            order.trail_stop = existing.trail_stop
            if existing.trail_stop is not None and existing.trail_offset != order.trail_offset:
                move = (existing.trail_offset - order.trail_offset) * syminfo.mintick
                order.trail_stop = lib.math._round_to_tick_grid(
                    existing.trail_stop + (move if order.sign < 0 else -move))
    order.trail_price_issued = _trail_price_issued

    order.rest_leg = is_rest_leg
    order.bound_size = bound
    order.entry_seq = entry_seq
    order.issue_args = issue_args
    order.named_entry = named
    order.call_rank = rank
    order.call_no = call_no
    position._add_order(order)
    if at_fill:
        return changed
    # A brand-new leg (first issue, or trailing added to a live bracket) and a
    # changed-params re-issue both start from the issue bar's CLOSE tick.
    position._seed_trail_at_issue(order)
    return changed


def _entry_id_places(entry_ids: list[str]) -> dict[str, int]:
    """Rank of each entry id in the leg order of a ``strategy.exit`` without ``from_entry``.

    TradingView walks the ids in the iteration order of a Java ``HashMap`` and the
    entries of one id oldest first: ids sort by bucket, ids sharing a bucket by first
    appearance. MEASURED on CAPITALCOM:EURUSD 30m, two entries closed on one level, 8 of
    8 id pairs: P before B, a before B, "Buy 2" before "Buy 1", L2 before L10, Long before
    Short, E before F, B before E and B before Z, whichever entry filled first.

    :param entry_ids: Entry ids in fill order, repetitions allowed
    :return: Rank by entry id
    """
    ids = list(dict.fromkeys(entry_ids))
    if len(ids) < 2:
        return dict.fromkeys(ids, 0)
    buckets = 16
    while len(ids) > buckets * 0.75:
        buckets *= 2

    def bucket(entry_id: str) -> int:
        code = 0
        units = entry_id.encode('utf-16-be', 'surrogatepass')
        for i in range(0, len(units), 2):
            code = (31 * code + (units[i] << 8 | units[i + 1])) & 0xFFFFFFFF
        return (code ^ code >> 16) & (buckets - 1)

    return {entry_id: place for place, entry_id in enumerate(sorted(ids, key=bucket))}


# noinspection PyProtectedMember
def _exit_filled_targets(
        position: PositionBase,
        entry_id: str | None) -> list[tuple[int | None, str, float, float]]:
    """``(entry_seq, entry_id, sign, ORIGINAL size)`` per entry an exit binds to.

    TradingView issues ONE leg per FILLED ENTRY, so two pyramid adds sharing a
    ``from_entry`` id each get their own leg reserved off their own entry size
    — and each is consumed on its own, which is why a bracket can fire again
    for a later add after it already fired for the first. A live broker keys
    every leg of one ``strategy.exit`` id and entry id under a single order, so
    it keeps the pre-fan-out shape: one target per entry id with an open
    binding, reserved off the original size of that id's open bindings. An
    entry whose bindings are spent gets no target, even while a fill of
    another entry left its trade rows open.

    :param position: The position whose entry book is scanned.
    :param entry_id: The ``from_entry`` to bind to, or None for all entries
    :return: One ``(entry_seq, entry_id, sign, original size)`` tuple per target.
    """
    if isinstance(position, SimPosition):
        book = [b for b in position._entry_book
                if entry_id is None or b.entry_id == entry_id]
        if entry_id is None:
            places = _entry_id_places([b.entry_id or "" for b in book])
            book.sort(key=lambda b: places[b.entry_id or ""])
        return [(b.seq, b.entry_id or "", b.sign, b.init_size) for b in book]
    grouped: dict[str, list[float]] = {}
    for binding in position._entry_book:
        binding_id = binding.entry_id or ""
        if entry_id is not None and binding.entry_id != entry_id:
            continue
        slot = grouped.setdefault(binding_id, [0.0, 0.0])
        slot[0] = binding.sign
        slot[1] += binding.init_size
    return [(None, binding_id, slot[0], slot[1]) for binding_id, slot in grouped.items()]


def _fold_live_pending_into_target(
        position: PositionBase, targets: list[tuple[int | None, str, float, float]],
        entry_id: str, sign: float, size: float) -> bool:
    """Fold a still-pending entry into the filled target of the same id on a live broker.

    The backtest binds a leg to every filled entry and one more to the pending
    entry order, each under its own ``entry_seq``. On a live broker every leg of
    one ``strategy.exit`` id and entry id shares a single order key, so a
    separate pending leg would replace the leg covering the filled holding. Here the filled target grows by the pending size instead,
    and its one leg reserves off both -- the holding plus the add once it
    fills, the same pre-fan-out shape the filled targets already have. A
    pending entry on the opposite side (a same-id reversal) is not folded.

    :param position: The position the exit is issued on.
    :param targets: The ``(entry_seq, entry_id, sign, size)`` filled targets, updated in place.
    :param entry_id: The pending entry order's id.
    :param sign: Sign of the pending entry order.
    :param size: Bindable size of the pending entry order.
    :return: Whether the pending size was folded into a filled target.
    """
    if isinstance(position, SimPosition):
        return False
    for i, (entry_seq, target_id, target_sign, target_size) in enumerate(targets):
        if target_id == entry_id and target_sign == sign:
            targets[i] = (entry_seq, target_id, target_sign, target_size + size)
            return True
    return False


# noinspection PyProtectedMember
def _exit_pending_size(position: PositionBase, entry_id: str) -> tuple[float, float]:
    """Sign and bindable size of a still-pending entry order, at its CURRENT size.

    A leg issued against it carries no ``entry_seq`` until the order fills;
    :meth:`SimPosition._cover_entry` then hands it to the entry it produced.

    :param position: The position whose entry order book is read.
    :param entry_id: The entry id to look up.
    :return: The order's sign and its bindable size; ``(0.0, 0.0)`` with no such order.
    """
    sign = 0.0
    total = 0.0
    pending = position.entry_orders.get(entry_id)
    if pending is not None:
        sign = pending.sign
        # Only the not-yet-filled remainder of the entry order counts. The
        # backtest simulator removes a market entry order on fill, so
        # ``filled_qty`` stays 0.0 and this is simply ``abs(pending.size)``.
        # The live broker keeps the entry Order in ``entry_orders`` for
        # intent stability while ``record_fill`` moves the filled slice into
        # ``open_trades``; counting the full order size there would
        # double-count the fill and over-reserve the exit (issue BYBIT-001).
        # A market entry that adds to a same-direction position is re-checked
        # against the pyramiding limit when it is processed and dropped there
        # without ever reaching the position, so it must not enlarge the slice
        # this leg reserves. The inflated reservation would also be sticky: on
        # the next bar the sibling leg finds nothing unreserved left and keeps
        # its own oversized share, so a qty_percent leg goes on closing the
        # whole position. TradingView keeps such an exit at half the position
        # that actually exists -- measured on the CAPITALCOM:EURUSD 30m
        # reference of the "TradingView Alerts to MT4 MT5" strategy, whose
        # ``GoShort`` fires again while the short is already open.
        rejected_pyramid = (pending.limit is None and pending.stop is None
                            and position.sign == pending.sign
                            and lib._script.pyramiding <= position._pyramid_count())
        unfilled = 0.0 if rejected_pyramid else abs(pending.size) - pending.filled_qty
        # Only the part of a reversal order that actually OPENS is bindable: the
        # rest closes the opposite position, which carries its own bracket. A
        # market order whose flip is still added at processing already carries
        # the openable size; an order that has the flip baked in (a price-based
        # entry, or one whose flip was consumed by the order it replaced) does
        # not. Counting the closing leg here reserved half of the ORDER instead
        # of half of the position, so a sibling leg then found nothing left and
        # the whole sticky bracket stopped re-issuing its updated stop.
        flip_pending = (pending.limit is None and pending.stop is None
                        and not pending.skip_flip)
        if not flip_pending and position.size != 0.0 and position.sign != pending.sign:
            # A price-based entry FROZE its augmentation at placement time
            # (``_size_flippable_by_entry``), so only that much of the order
            # closes the opposite position — reading the live position instead
            # subtracts a close the order never carries. It reads zero whenever
            # the script flattens with its own ``strategy.close`` before placing
            # the entry, and the whole sticky bracket then bound nothing and
            # never armed. A market order that skipped its flip keeps carrying
            # the live position.
            priced = pending.limit is not None or pending.stop is not None
            unfilled -= pending.flip_extra if priced else abs(position.size)
        if unfilled > 0.0:
            total += unfilled
    return sign, total


# noinspection PyShadowingBuiltins,PyProtectedMember,PyShadowingNames,unused-parameter
def exit(id: str, from_entry: str = "",
         qty: PyneFloat = na_float, qty_percent: PyneFloat = na_float,
         profit: PyneFloat = na_float, limit: PyneFloat = na_float,
         loss: PyneFloat = na_float, stop: PyneFloat = na_float,
         trail_price: PyneFloat = na_float, trail_points: PyneFloat = na_float,
         trail_offset: PyneFloat = na_float,
         oca_name: PyneStr = na_str,
         comment: PyneStr = na_str, comment_profit: PyneStr = na_str,
         comment_loss: PyneStr = na_str, comment_trailing: PyneStr = na_str,
         alert_message: PyneStr = na_str, alert_profit: PyneStr = na_str,
         alert_loss: PyneStr = na_str, alert_trailing: PyneStr = na_str,
         disable_alert: bool = False):
    """
    Creates an order to exit from a position. If an order with the same id already exists and is unfilled,

    :param id: The identifier of the order
    :param from_entry: The identifier of the entry order to close
    :param qty: The number of contracts/lots/shares/units to close when an exit order fills
    :param qty_percent: A value between 0 and 100 representing the percentage of the open trade quantity to close
    :param profit: The take-profit distance, expressed in ticks
    :param limit: The take-profit price
    :param loss: The stop-loss distance, expressed in ticks
    :param stop: The stop-loss price
    :param trail_price: The price of the trailing stop activation level
    :param trail_points: The trailing stop activation distance, expressed in ticks
    :param trail_offset: The trailing stop offset
    :param oca_name: The name of the order cancel/replace group
    :param comment: Additional notes on the filled order
    :param comment_profit: Additional notes on the filled order
    :param comment_loss: Additional notes on the filled order
    :param comment_trailing: Additional notes on the filled order
    :param alert_message: Custom text for the alert that fires when an order fills
    :param alert_profit: Custom text for the alert that fires when an order fills
    :param alert_loss: Custom text for the alert that fires when an order fills
    :param alert_trailing: Custom text for the alert that fires when an order fills
    :param disable_alert: If true, the alert will not fire when the order fills
    """
    if lib._lib_semaphore or lib._strategy_suppressed or _orders_blocked:
        return

    script = lib._script
    position = script.position

    if qty < 0.0:
        return

    # Find direction and size
    if from_entry:
        # One leg per filled entry, plus one for a still-pending entry order.
        # The position should be open, or an entry order should exist.
        targets = _exit_filled_targets(position, from_entry)
        pending_direction, pending_size = _exit_pending_size(position, from_entry)
        if pending_direction and _fold_live_pending_into_target(
                position, targets, from_entry, pending_direction, pending_size):
            pending_direction = 0.0
        elif targets and isinstance(position, SimPosition):
            # A pending order gets no leg of its own while its id is open: its fill
            # inherits one off this call (see SimPosition._cover_entry), and
            # none once an entry of the id is closed. MEASURED on CAPITALCOM:EURUSD 30m
            # with two filled entries and a pending one under one id: a leg kept for
            # the pending order closed the other entry after an OCA fill had cancelled
            # that order, and covered an add that filled after the first entry was
            # closed; TradingView does neither.
            pending_direction = 0.0
        for entry_seq, _target_id, target_direction, target_size in targets:
            if _exit_leg(position, id, from_entry, entry_seq, target_direction, target_size,
                         qty, qty_percent, profit, limit, loss, stop,
                         trail_price, trail_points, trail_offset, oca_name,
                         comment, comment_profit, comment_loss, comment_trailing,
                         alert_message, alert_profit, alert_loss, alert_trailing, named=True):
                assert isinstance(position, SimPosition)
                position._deal_exit_legs(entry_seq)
        if pending_direction:
            _exit_leg(position, id, from_entry, None, pending_direction, pending_size,
                      qty, qty_percent, profit, limit, loss, stop,
                      trail_price, trail_points, trail_offset, oca_name,
                      comment, comment_profit, comment_loss, comment_trailing,
                      alert_message, alert_profit, alert_loss, alert_trailing, named=True)

    else:
        targets = _exit_filled_targets(position, None)
        in_position = bool(targets)
        # A still-pending entry order is a target too -- but only one that OPENS
        # from flat or ADDS in the position's own direction, so its bracket is
        # already live on the bar it fills. The opposite leg of a REVERSAL is not:
        # that exit covers the position being reversed out of, and the position
        # the reversal opens gets its own bracket from the NEXT bar's script run,
        # so its stop cannot fire on the bar the reversal filled.
        # MEASURED on TradingView (CAPITALCOM:EURUSD 60, "Technical Ratings
        # Strategy", 580 trades). Of the entries whose stop level was breached on
        # their own fill bar, all 5 that were opened from FLAT exited on that bar,
        # and the 1 opened by a reversal held -- a clean 6/6 split.
        # Binding pending entries first also left the position being reversed out
        # of with no bracket at all for the length of that bar.
        # The same-direction ADD is measured on BINANCE:BTCUSDT 30m (the "MACD
        # Strategy with trailing ATR stop" reference): its from_entry-less
        # qty_percent leg fires on the pyramid add's OWN fill bar, exactly like
        # the from_entry-bound leg beside it.
        pending: list[tuple[str, float, float]] = []
        for order in list(position.entry_orders.values()):
            if in_position and order.sign != position.sign:
                continue
            pending_id = order.order_id or ""
            pending_direction, pending_size = _exit_pending_size(position, pending_id)
            if not pending_direction:
                continue
            if _fold_live_pending_into_target(position, targets, pending_id,
                                              pending_direction, pending_size):
                continue
            pending.append((pending_id, pending_direction, pending_size))
        for entry_seq, target_id, target_direction, target_size in targets:
            if _exit_leg(position, id, target_id, entry_seq, target_direction, target_size,
                         qty, qty_percent, profit, limit, loss, stop,
                         trail_price, trail_points, trail_offset, oca_name,
                         comment, comment_profit, comment_loss, comment_trailing,
                         alert_message, alert_profit, alert_loss, alert_trailing):
                assert isinstance(position, SimPosition)
                position._deal_exit_legs(entry_seq)

        for pending_id, pending_direction, pending_size in pending:
            # Only mark as from_entry_na on first creation (not replacement)
            exit_key = _exit_key(id, pending_id)
            had_existing_exit = exit_key in position.exit_orders
            _exit_leg(position, id, pending_id, None, pending_direction, pending_size,
                      qty, qty_percent, profit, limit, loss, stop,
                      trail_price, trail_points, trail_offset, oca_name,
                      comment, comment_profit, comment_loss, comment_trailing,
                      alert_message, alert_profit, alert_loss, alert_trailing)
            if not had_existing_exit:
                exit_order = position.exit_orders.get(exit_key)
                if exit_order is not None:
                    exit_order.from_entry_na = True
        if (targets or pending) and isinstance(position, SimPosition):
            position._open_exits[id] = (
                qty, qty_percent, profit, limit, loss, stop, trail_price, trail_points,
                trail_offset, oca_name, comment, comment_profit, comment_loss,
                comment_trailing, alert_message, alert_profit, alert_loss, alert_trailing)


# noinspection PyProtectedMember,PyShadowingNames,PyShadowingBuiltins,unused-parameter,DuplicatedCode
def order(id: str, direction: direction.Direction, qty: int | PyneFloat = na_float,
          limit: int | float | None = None, stop: int | float | None = None,
          oca_name: str | None = None, oca_type: _oca.Oca | None = None,
          comment: str | None = None, alert_message: str | None = None,
          disable_alert: bool = False):
    """
    Creates a new order to open, add to, or exit from a position. If an unfilled order with
    the same id exists, a call to this command modifies that order.

    Unlike strategy.entry, orders from this command are not affected by the pyramiding parameter
    of the strategy declaration. Strategies can open any number of trades in the same direction
    with calls to this function.

    This command does not automatically reverse open positions. For example, if there is an open
    long position of five shares, an order from this command with a qty of 5 and a direction
    of strategy.short triggers the sale of five shares, which closes the position.

    :param id: The identifier of the order
    :param direction: The direction of the trade (strategy.long or strategy.short)
    :param qty: The number of contracts/shares/lots/units to trade when the order fills
    :param limit: The limit price of the order. With ``stop`` set too, the order is a stop-limit order
    :param stop: The stop price of the order. With ``limit`` set too, the order is a stop-limit order
    :param oca_name: The name of the One-Cancels-All (OCA) group
    :param oca_type: Specifies how an unfilled order behaves when another order in the same OCA group executes
    :param comment: Additional notes on the filled order
    :param alert_message: Custom text for the alert that fires when an order fills
    :param disable_alert: If true, the strategy does not trigger an alert when the order fills
    """
    if lib._lib_semaphore or lib._strategy_suppressed or _orders_blocked:
        return
    if _entry_flip is not None:
        _entry_flip.order_calls += 1

    script = lib._script
    position = script.position

    # Risk management: Check if trading is halted
    # TODO: investigate if it should be checked here
    if position.risk_halt_trading:
        return

    # We need a signed size instead of qty, the sign is the direction
    direction_sign: float = (-1.0 if direction == short else 1.0)

    # Rounded like strategy.entry: a buy limit and a sell stop down, a sell limit
    # and a buy stop up. MEASURED (BINANCE:BTCUSDT 30m, 2026-10-02, off-grid levels
    # of all four kinds): 2644/2644 fills match TradingView.
    if not (limit == limit):  # is_na_arg
        limit = None
    elif limit is not None:
        limit = _price_round(limit, -direction_sign)
    if not (stop == stop):  # is_na_arg
        stop = None
    elif stop is not None:
        stop = _price_round(stop, direction_sign)

    # A default-sized order resolves its quantity at the actual fill price
    # (TradingView sizes percent_of_equity / cash when the order executes).
    # The size computed here is the placement estimate, taken at the price the
    # order would execute at NOW — the current price when immediately
    # executable (including slippage, see strategy.entry), the limit/stop
    # price while it rests.
    deferred_default = not (qty == qty)  # is_na_arg
    exec_price = 0.0  # only meaningful when deferred_default
    if deferred_default:
        exec_price = float(lib.close)
        if stop is not None:
            exec_price = max(stop, exec_price) if direction_sign > 0 else min(stop, exec_price)
        if limit is not None:
            # A stop-limit executes at its stop price capped by its limit
            exec_price = min(limit, exec_price) if direction_sign > 0 else max(limit, exec_price)
        if limit is None and stop is None:
            slippage = lib._script.slippage
            if slippage > 0 and isinstance(position, SimPosition):
                exec_price += direction_sign * syminfo.mintick * slippage
        qty = _default_entry_qty(exec_price)

    # qty must be a non-negative finite number; an unsizable NaN or infinite qty
    # is dropped with the negative ones. An explicit 0 goes on as a zero-lot
    # order, which removes the pending order of the same id (see strategy.entry).
    if not (0.0 <= qty < math.inf):  # unsizable_qty
        return
    if qty == 0.0 and not isinstance(position, SimPosition):
        return

    size = qty * direction_sign

    # NOTE: Unlike strategy.entry, strategy.order is NOT affected by pyramiding limit
    # This is a key difference - strategy.order can open unlimited trades in the same direction
    # It uses _order_type_normal to distinguish it from entry/exit orders

    # The Pine-side lot floor is a backtest-only quantization (see strategy.entry):
    # in broker mode the venue owns the quantity grid, so keep the raw requested
    # qty and let the plugin's preflight report a below-minimum skip instead of
    # silently dropping a live signal here.
    if isinstance(position, SimPosition):
        size = _size_floor(size) if deferred_default \
            else direction_sign * _explicit_qty_round(float(qty))
        # A zero-lot re-issue removes the pending order of the same id, exactly
        # as for strategy.entry (measured on the same probe with strategy.order).
        if size == 0.0:
            existing_order = position.entry_orders.get(id)
            if existing_order is not None:
                position._remove_order(existing_order)
            return

    # Create the order with _order_type_normal
    # This is a "normal" order that simply adds to or subtracts from position
    # It doesn't follow entry/exit rules and can freely modify positions
    order = Order(id, size, order_type=_order_type_normal, limit=limit, stop=stop,
                  oca_name=oca_name, oca_type=oca_type, comment=comment,
                  alert_message=alert_message)
    _rest_as_stop_limit(position, order)
    # Only price-based orders re-size at execution (see strategy.entry);
    # the money budget is frozen at placement (see _resolve_deferred_qty)
    if deferred_default and (limit is not None or stop is not None):
        order.deferred_qty = True
        budget = _default_entry_budget(float(exec_price))
        if budget is not None:
            order.budget_money = budget[0]
            order.budget_pv = _account_point_value()
            order.budget_price = float(exec_price)
    position._add_order(order)


#
# Properties
#

# Strategy state accessors below return inert defaults when invoked in a
# security child process: there `lib._script` is None because no
# ScriptRunner.run_iter() ever ran. Pine itself rejects strategy.* state
# reads inside any request.*() argument at compile time (CE10059), so the
# values are never consumed by the chart anyway — this only prevents the
# child from crashing when the chart-context body references them.

# noinspection PyProtectedMember
@module_property
def account_currency() -> PyneStr:
    """
    The currency of the strategy account, in which the monetary strategy values are expressed.

    :return: The account currency code (e.g. "USD")
    """
    # Measured on TradingView (FX:EURUSD 1D): with the default currency=currency.NONE the
    # account currency is the symbol's quote currency ("USD" on EURUSD); with
    # currency=currency.EUR it is "EUR".
    if not lib._script:
        return na_str
    cur = str(lib._script.currency)
    if cur == 'NONE':
        return syminfo.currency
    return cur


# noinspection PyProtectedMember
@module_property
def avg_losing_trade() -> PyneFloat:
    # Divides the PUBLISHED gross loss -- open commission included, like the
    # ``grossloss`` getter -- and reports it POSITIVE, even though
    # ``avg_losing_trade_percent`` is negative. Measured on BINANCE:BTCUSDT 30m:
    # with one losing trade of 602.310640000007 booked and a short leg open at
    # 186.8205 commission, TradingView reports 789.13114; the raw field alone
    # answers 602.31064 and drifts on 14410 of 28840 bars.
    if not lib._script:
        return 0.0
    position = lib._script.position
    if position.losstrades == 0:
        return na_float
    return (position.grossloss + position.open_commission) / position.losstrades


# noinspection PyProtectedMember
@module_property
def avg_losing_trade_percent() -> PyneFloat:
    if not lib._script:
        return 0.0
    position = lib._script.position
    if position.losstrades == 0:
        return na_float
    return position.sum_loss_profit_ratio / position.losstrades * 100.0


# noinspection PyProtectedMember
@module_property
def avg_trade() -> PyneFloat:
    if not lib._script:
        return 0.0
    position = lib._script.position
    if position.closed_trades_count == 0:
        return na_float
    return position.netprofit / position.closed_trades_count


# noinspection PyProtectedMember
@module_property
def avg_trade_percent() -> PyneFloat:
    # NOT ``netprofit_percent / closedtrades``: TradingView averages the closed
    # trades' OWN percentages, each measured against that trade's entry cost.
    # Measured on BINANCE:BTCUSDT 30m (initial capital 1e6, ~1 BTC legs, so the
    # two forms differ by an order of magnitude): after 4 trades TV reports
    # -0.41167387332462313 where the capital-relative form gives -0.13109, and
    # ``avg_trade_percent * closedtrades`` equals
    # ``avg_winning_trade_percent * wintrades + avg_losing_trade_percent *
    # losstrades`` on all 28837 bars.
    if not lib._script:
        return 0.0
    position = lib._script.position
    if position.closed_trades_count == 0:
        return na_float
    return position.sum_profit_ratio / position.closed_trades_count * 100.0


# noinspection PyProtectedMember
@module_property
def avg_winning_trade() -> PyneFloat:
    if not lib._script:
        return 0.0
    position = lib._script.position
    if position.wintrades == 0:
        return na_float
    return position.grossprofit / position.wintrades


# noinspection PyProtectedMember
@module_property
def avg_winning_trade_percent() -> PyneFloat:
    if not lib._script:
        return 0.0
    position = lib._script.position
    if position.wintrades == 0:
        return na_float
    return position.sum_win_profit_ratio / position.wintrades * 100.0


# noinspection PyProtectedMember
@module_property
def equity() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.equity


# noinspection PyProtectedMember
@module_property
def eventrades() -> PyneInt:
    if not lib._script:
        return pine_int(0)
    return pine_int(lib._script.position.eventrades)


# noinspection PyProtectedMember
@module_property
def initial_capital() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.initial_capital


# noinspection PyProtectedMember
@module_property
def grossloss() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.grossloss + lib._script.position.open_commission


# noinspection PyProtectedMember
@module_property
def grossloss_percent() -> PyneFloat:
    # Percent of the INITIAL CAPITAL, over the same grossloss the plain
    # property reports -- open commission included, so a position that is
    # still open already shows a loss percent (measured: one open 1 BTC leg at
    # 0.05% commission reports 0.004688095 against a 1e6 capital).
    if not lib._script:
        return 0.0
    initial = lib._script.initial_capital
    if initial == 0.0:
        return 0.0
    position = lib._script.position
    return (position.grossloss + position.open_commission) / initial * 100.0


# noinspection PyProtectedMember
@module_property
def grossprofit() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.grossprofit


# noinspection PyProtectedMember
@module_property
def grossprofit_percent() -> PyneFloat:
    if not lib._script:
        return 0.0
    initial = lib._script.initial_capital
    if initial == 0.0:
        return 0.0
    return lib._script.position.grossprofit / initial * 100.0


# noinspection PyProtectedMember
@module_property
def losstrades() -> PyneInt:
    if not lib._script:
        return pine_int(0)
    return pine_int(lib._script.position.losstrades)


# noinspection PyProtectedMember
@module_property
def margin_liquidation_price() -> PyneFloat:
    """
    The price at which the margin call of the open position occurs.

    :return: The margin call price, na while flat, when the position's side requires no
             margin, or in live broker mode (the exchange owns the margin state)
    """
    # Measured on TradingView (BINANCE:BTCUSDT 1D and FX:EURUSD 1D, margin_long=25,
    # margin_short=30): the value solves ``equity(P) = margin(P)`` with
    # ``equity(P) = initial_capital + netprofit + sign * qty * pv * (P - avg_price)`` and
    # ``margin(P) = margin% * qty * pv * P`` — the same balance ``_check_margin_call``
    # compares — then snaps to the tick grid DIRECTIONALLY: a long position floors toward
    # -inf (4933.3866 -> 4933.38 and -255066.6133 -> -255066.62, refuting both
    # nearest-rounding and trunc-toward-zero), a short position ceils
    # (160805.9538 -> 160805.96, 1.1935384 -> 1.19354). TV happily reports a negative
    # price for an unreachable long liquidation. Flat bars and a zero margin percent on
    # the position's side give na (margin_long=0 with an open long is na even while
    # margin_short=30). The pointvalue factor follows the engine's other monetary
    # values; the probe symbols have pointvalue 1.
    script = lib._script
    if not script:
        return 0.0
    position = script.position
    if not isinstance(position, SimPosition):
        # Live broker mode: the exchange owns collateral, leverage and
        # maintenance-margin tiers — strategy.margin_long/short and
        # initial_capital + netprofit below do not describe them, so the
        # backtest formula would fabricate an unrelated price.
        return na_float
    sign = position.sign
    if sign == 0:
        return na_float
    margin_percent = script.margin_short if sign < 0 else script.margin_long
    if margin_percent <= 0:
        return na_float
    margin_ratio = margin_percent / 100.0
    qpv = abs(position.size) * _account_point_value()
    capital = script.initial_capital + position.netprofit
    if sign > 0:
        denom = qpv * (1.0 - margin_ratio)
        if denom == 0.0:
            return na_float
        price = (qpv * position.avg_price - capital) / denom
    else:
        denom = qpv * (1.0 + margin_ratio)
        price = (capital + qpv * position.avg_price) / denom
    # Directional tick snap on the minmove/pricescale grid (same grid as _price_round,
    # but with a true floor for longs — _price_round truncates toward zero instead).
    pricescale = syminfo.pricescale
    minmove = syminfo.minmove
    tick_count = round(price * pricescale / minmove, 7)
    if sign > 0:
        return math.floor(tick_count) * minmove / pricescale
    return math.ceil(tick_count) * minmove / pricescale


# noinspection PyProtectedMember
@module_property
def max_contracts_held_all() -> PyneFloat:
    if not lib._script:
        return 0.0
    position = lib._script.position
    long_peak = position.max_contracts_held_long
    short_peak = position.max_contracts_held_short
    return long_peak if long_peak > short_peak else short_peak


# noinspection PyProtectedMember
@module_property
def max_contracts_held_long() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.max_contracts_held_long


# noinspection PyProtectedMember
@module_property
def max_contracts_held_short() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.max_contracts_held_short


# noinspection PyProtectedMember
@module_property
def max_drawdown() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.max_drawdown


# noinspection PyProtectedMember
@module_property
def max_drawdown_percent() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.max_drawdown_percent


# noinspection PyProtectedMember
@module_property
def max_runup() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.max_runup


# noinspection PyProtectedMember
@module_property
def max_runup_percent() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.max_runup_percent


# noinspection PyProtectedMember
@module_property
def netprofit() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.netprofit


# noinspection PyProtectedMember
@module_property
def netprofit_percent() -> PyneFloat:
    if not lib._script:
        return 0.0
    initial = lib._script.initial_capital
    if initial == 0.0:
        return 0.0
    return lib._script.position.netprofit / initial * 100.0


# noinspection PyProtectedMember
@module_property
def openprofit() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.openprofit


# noinspection PyProtectedMember
@module_property
def openprofit_percent() -> PyneFloat:
    if not lib._script:
        return 0.0
    initial = lib._script.initial_capital
    if initial == 0.0:
        return 0.0
    return lib._script.position.openprofit / initial * 100.0


# noinspection PyProtectedMember
@module_property
def position_size() -> PyneFloat:
    if not lib._script:
        return 0.0
    if _entry_flip is not None:
        return _entry_flip.script_position_size(lib._script.position)
    return lib._script.position.size


# noinspection PyProtectedMember
@module_property
def position_avg_price() -> PyneFloat:
    if not lib._script:
        return 0.0
    return lib._script.position.avg_price


# noinspection PyProtectedMember
@module_property
def position_entry_name() -> PyneStr:
    if not lib._script:
        return na_str
    open_trades = lib._script.position.open_trades
    if not open_trades:
        return na_str
    # MEASURED (probe m600, BINANCE:BTCUSDT 30m): the id of the OLDEST still-open
    # entry, not the latest one -- with A and B pyramided it stays "A", and only
    # after `strategy.close("A")` does it become "B". A reversal leaves the
    # flipping entry as the sole open trade, so it names that one. Flat is `na`.
    entry_id_ = open_trades[0].entry_id
    return entry_id_ if entry_id_ is not None else na_str


# noinspection PyProtectedMember
@module_property
def wintrades() -> PyneInt:
    if not lib._script:
        return pine_int(0)
    return pine_int(lib._script.position.wintrades)
