"""A netting venue kept in a file, so it outlives the bot processes trading on it.

A restart scenario needs a venue that goes on while no bot runs. The bot's
plugin and the scenario open the same :class:`FileVenue`: the plugin places and
cancels orders on it, and the scenario fills, reduces or closes them between two
bot processes. The two never write at the same time, so the file needs no lock;
every change replaces it as a whole, so a killed process leaves no half of one.
"""

import json
import os
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

__all__ = ["FileVenue", "VenueExecution", "WorkingOrder"]

_EPS = 1e-9


@dataclass
class WorkingOrder:
    """One order as the venue holds it.

    :ivar kind: ``"market"``, ``"limit"`` or ``"stop"``.
    :ivar group: Orders of one group are one-cancels-other: what one of them
        fills, the others shrink by.
    :ivar status: ``"open"``, ``"filled"`` or ``"cancelled"``.
    :ivar cancelled_by: ``"owner"`` or ``"venue"``.
    :ivar stop: The stop loss the order carries: what it opens is protected at
        this price from its execution on.
    :ivar parent: On such a stop, the id of the order that carried it.
    """

    id: str
    client_id: str | None
    side: str
    qty: float
    kind: str
    price: float | None = None
    reduce_only: bool = False
    group: str | None = None
    filled: float = 0.0
    status: str = "open"
    cancelled_by: str | None = None
    ts_ms: int = 0
    stop: float | None = None
    parent: str | None = None

    @property
    def remaining(self) -> float:
        """What the order can still execute."""
        return self.qty - self.filled if self.status == "open" else 0.0


@dataclass
class VenueExecution:
    """One execution, as the venue reports it."""

    id: str
    order_id: str
    client_id: str | None
    side: str
    qty: float
    price: float
    fee: float
    ts_ms: int


@dataclass
class _Book:
    orders: list[WorkingOrder] = field(default_factory=list)
    executions: list[VenueExecution] = field(default_factory=list)
    position: float = 0.0
    entry_price: float = 0.0
    serial: int = 0


class FileVenue:
    """The venue behind one file; every read sees what the last write left.

    :param path: The venue's file; it is created with the first write.
    :param fee_per_unit: The commission of one executed unit.
    """

    def __init__(self, path: Path, *, fee_per_unit: float = 0.0) -> None:
        self.path = path
        self.fee_per_unit = fee_per_unit

    def _read(self) -> _Book:
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return _Book()
        return _Book(
            orders=[WorkingOrder(**order) for order in stored["orders"]],
            executions=[VenueExecution(**execution) for execution in stored["executions"]],
            position=stored["position"], entry_price=stored["entry_price"],
            serial=stored["serial"])

    def _write(self, book: _Book) -> None:
        fresh = self.path.with_suffix(".new")
        fresh.write_text(json.dumps(asdict(book)), encoding="utf-8")
        os.replace(fresh, self.path)

    # === What the venue shows ===

    @property
    def position(self) -> float:
        """The net position, signed."""
        return self._read().position

    @property
    def entry_price(self) -> float:
        """The position's average entry price; ``0.0`` while flat."""
        return self._read().entry_price

    def orders(self) -> list[WorkingOrder]:
        """Every order, oldest first."""
        return self._read().orders

    def open_orders(self) -> list[WorkingOrder]:
        """The resting orders, oldest first."""
        return [order for order in self.orders() if order.status == "open"]

    def executions(self) -> list[VenueExecution]:
        """Every execution, oldest first."""
        return self._read().executions

    def unprotected(self) -> float:
        """How much of the position no resting stop would close."""
        book = self._read()
        side = "sell" if book.position > 0.0 else "buy"
        covered = sum(order.remaining for order in book.orders
                      if order.kind == "stop" and order.reduce_only and order.side == side)
        return max(0.0, abs(book.position) - covered)

    # === What the owner of the account does ===

    def place(self, orders: Iterable[WorkingOrder]) -> list[WorkingOrder]:
        """Take new orders; the venue gives them their ids. All rest or none does."""
        book = self._read()
        placed = list(orders)
        for order in placed:
            book.serial += 1
            order.id = f"o{book.serial}"
            order.ts_ms = int(time.time() * 1000)
            book.orders.append(order)
        self._write(book)
        return placed

    def cancel(self, client_ids: Iterable[str]) -> list[str]:
        """Cancel the resting orders with these client ids and name them."""
        book, wanted, cancelled = self._read(), set(client_ids), []
        for order in book.orders:
            if order.status == "open" and order.client_id in wanted:
                order.status, order.cancelled_by = "cancelled", "owner"
                cancelled.append(str(order.client_id))
        self._write(book)
        return cancelled

    def drop_carried_stop(self, client_id: str) -> None:
        """Take the stop off the position the order with this client id opened."""
        book = self._read()
        carriers = {order.id for order in book.orders if order.client_id == client_id}
        for order in book.orders:
            if order.status == "open" and order.parent in carriers:
                order.status, order.cancelled_by = "cancelled", "owner"
        self._write(book)

    # === What the market does ===

    def execute(self, order_id: str, price: float, qty: float | None = None) -> VenueExecution:
        """Execute a resting order, all that is left of it unless ``qty`` says less."""
        book = self._read()
        order = next(order for order in book.orders if order.id == order_id)
        left = order.remaining
        if order.reduce_only:
            against = -book.position if order.side == "buy" else book.position
            left = min(left, max(0.0, against))
        taken = left if qty is None else min(qty, left)
        if taken <= _EPS:
            raise ValueError(f"order {order_id} has nothing to execute")
        execution = self._book(book, order, taken, price)
        self._write(book)
        return execution

    def trade_foreign(self, side: str, qty: float, price: float) -> VenueExecution:
        """Execute a market order somebody else sent on the same account."""
        book = self._read()
        book.serial += 1
        order = WorkingOrder(id=f"o{book.serial}", client_id=None, side=side, qty=qty,
                             kind="market", ts_ms=int(time.time() * 1000))
        book.orders.append(order)
        execution = self._book(book, order, qty, price)
        self._write(book)
        return execution

    def trigger(self, kind: str, *, first: bool = False, share: float = 1.0) -> int:
        """Let the market reach the resting exits of one kind, each at its own price.

        :param kind: ``"stop"`` or ``"limit"``.
        :param first: Only the oldest of them.
        :param share: The part of each that executes.
        :return: How many executed.
        """
        reached = [order for order in self.open_orders() if order.kind == kind and order.reduce_only]
        executed = 0
        for order in reached[:1] if first else reached:
            if order.price is None or self.position == 0.0:
                continue
            self.execute(order.id, order.price, order.remaining * share)
            executed += 1
        return executed

    def _book(self, book: _Book, order: WorkingOrder, qty: float, price: float) -> VenueExecution:
        book.serial += 1
        execution = VenueExecution(
            id=f"x{book.serial}", order_id=order.id, client_id=order.client_id, side=order.side,
            qty=qty, price=price, fee=qty * self.fee_per_unit, ts_ms=int(time.time() * 1000))
        book.executions.append(execution)
        order.filled += qty
        if order.qty - order.filled <= _EPS:
            order.status = "filled"
        signed = qty if order.side == "buy" else -qty
        before, after = book.position, book.position + signed
        if abs(after) <= _EPS:
            book.position, book.entry_price = 0.0, 0.0
        else:
            if before * after <= 0.0:
                book.entry_price = price
            elif abs(after) > abs(before):
                book.entry_price = (abs(before) * book.entry_price + qty * price) / abs(after)
            book.position = after
        self._settle_siblings(book, order, qty)
        if order.stop is not None and book.position * signed > 0.0:
            book.serial += 1
            book.orders.append(WorkingOrder(
                id=f"o{book.serial}", client_id=None,
                side="sell" if order.side == "buy" else "buy",
                qty=min(qty, abs(book.position)), kind="stop", price=order.stop,
                reduce_only=True, ts_ms=execution.ts_ms, parent=order.id))
        return execution

    @staticmethod
    def _settle_siblings(book: _Book, executed: WorkingOrder, qty: float) -> None:
        """One-cancels-other within a group, and no exit without a position."""
        for order in book.orders:
            if order is executed or order.status != "open":
                continue
            if order.group is not None and order.group == executed.group:
                order.qty -= qty
            if order.remaining <= _EPS or (order.reduce_only and book.position == 0.0):
                order.status, order.cancelled_by = "cancelled", "venue"
