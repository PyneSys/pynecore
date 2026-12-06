"""
Run, intent and fake-hook builders of the dispatch journal tests
"""
import asyncio
import json
from collections.abc import Awaitable
from dataclasses import dataclass, field
from typing import Any

from pynecore.core.broker.journal import (
    CancelOutcome,
    CloseOutcome,
    ModifyEntryOutcome,
    ModifyExitOutcome,
)
from pynecore.core.broker.models import (
    CancelIntent,
    CloseIntent,
    EntryIntent,
    ExchangeOrder,
    ExitIntent,
    OrderStatus,
    OrderType,
)
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import BrokerStore, OrderRow, RunContext
from pynecore.core.broker.store_helpers import STATE_CONFIRMED


PLUGIN = "TestBroker"
SCRIPT_SOURCE = "// dispatch journal extended path tests\n"


# === Helpers ===============================================================

def _run(coro: Awaitable[Any]) -> Any:
    return asyncio.run(coro)


def _open_run(store: BrokerStore) -> RunContext:
    return store.open_run(
        RunIdentity(
            strategy_id="dj_ext_test", symbol="EURUSD", timeframe="60",
            account_id="testbroker-demo", label=None,
        ),
        script_source=SCRIPT_SOURCE,
        script_path="strategies/dj_ext_test.py",
    )


def _coid(ctx: RunContext, pine_id: str, kind_char: str = 'c') -> str:
    """Build a deterministic COID for these tests."""
    return f"{ctx.run_instance_id}:{kind_char}:{pine_id}"


def _make_close_intent(*, symbol: str = 'EURUSD', side: str = 'sell',
                       qty: float = 1.0, pine_id: str = 'Long') -> CloseIntent:
    return CloseIntent(
        pine_id=pine_id, symbol=symbol, side=side, qty=qty,
    )


def _make_cancel_intent(*, symbol: str = 'EURUSD', pine_id: str = 'Long',
                       from_entry: str | None = None) -> CancelIntent:
    return CancelIntent(
        pine_id=pine_id, symbol=symbol, from_entry=from_entry,
    )


def _make_entry_intent(*, pine_id: str = 'Long', symbol: str = 'EURUSD',
                       side: str = 'buy', qty: float = 1.0,
                       order_type: OrderType = OrderType.LIMIT,
                       limit: float | None = 1.10,
                       stop: float | None = None) -> EntryIntent:
    return EntryIntent(
        pine_id=pine_id, symbol=symbol, side=side, qty=qty,
        order_type=order_type, limit=limit, stop=stop,
    )


def _make_exit_intent(*, pine_id: str = 'TP_SL', from_entry: str = 'Long',
                     symbol: str = 'EURUSD', side: str = 'sell',
                     qty: float = 1.0,
                     tp: float | None = 1.15, sl: float | None = 1.05,
                     trail: float | None = None) -> ExitIntent:
    return ExitIntent(
        pine_id=pine_id, from_entry=from_entry, symbol=symbol, side=side,
        qty=qty, tp_price=tp, sl_price=sl, trail_offset=trail,
    )


def _read_events(ctx: RunContext, coid: str) -> list[tuple[str, dict | None]]:
    """Return the (event_kind, payload) list for one COID in order."""
    rows = ctx._store._conn.execute(  # type: ignore[attr-defined]
        "SELECT kind, payload FROM events "
        "WHERE run_instance_id = ? AND client_order_id = ? "
        "ORDER BY ts_ms ASC, id ASC",
        (ctx.run_instance_id, coid),
    ).fetchall()
    out: list[tuple[str, dict | None]] = []
    for r in rows:
        payload = json.loads(r['payload']) if r['payload'] else None
        out.append((r['kind'], payload))
    return out


def _seed_target_row(ctx: RunContext, *, coid: str, symbol: str = 'EURUSD',
                     side: str = 'buy', qty: float = 1.0,
                     state: str = STATE_CONFIRMED,
                     exchange_order_id: str | None = 'DEAL-1',
                     pine_entry_id: str = 'Long',
                     intent_key: str = 'Long',
                     kind_extra: str = 'position') -> OrderRow:
    ctx.upsert_order(
        coid,
        symbol=symbol, side=side, qty=qty, state=state,
        intent_key=intent_key, pine_entry_id=pine_entry_id,
        exchange_order_id=exchange_order_id,
        extras={'kind': kind_extra},
    )
    return ctx.get_order(coid)  # type: ignore[return-value]


# === Fake hooks ============================================================

@dataclass
class _FakeFullCloseHooks:
    """Fake :class:`CloseDispatchHooks` returning canned full-close outcomes."""
    full_outcome: CloseOutcome | None = None
    full_exc: BaseException | None = None
    calls: list[str] = field(default_factory=list)

    async def submit_full_close(
            self, *, coid: str, intent: CloseIntent,
            targets: list[OrderRow],
    ) -> CloseOutcome:
        self.calls.append(f"full:{coid}:{len(targets)}")
        if self.full_exc is not None:
            raise self.full_exc
        assert self.full_outcome is not None
        return self.full_outcome

    async def submit_partial_close(
            self, *, coid: str, intent: CloseIntent,
    ) -> CloseOutcome:  # pragma: no cover — defensive
        raise RuntimeError("submit_partial_close not expected in full tests")

    def exchange_order_from_state(
            self, *, row: OrderRow, intent: CloseIntent,
            outcome: CloseOutcome,
    ) -> ExchangeOrder:
        return ExchangeOrder(
            id=outcome.exchange_id or '',
            symbol=intent.symbol, side=intent.side,
            order_type=OrderType.MARKET,
            qty=intent.qty, filled_qty=outcome.filled_qty,
            remaining_qty=max(0.0, intent.qty - outcome.filled_qty),
            price=None, stop_price=None,
            average_fill_price=outcome.fill_price,
            status=OrderStatus.FILLED, timestamp=0.0,
            fee=0.0, fee_currency='',
            reduce_only=True, client_order_id=row.client_order_id,
        )


@dataclass
class _FakePartialCloseHooks:
    partial_outcome: CloseOutcome | None = None
    partial_exc: BaseException | None = None
    calls: list[str] = field(default_factory=list)

    async def submit_full_close(
            self, *, coid: str, intent: CloseIntent,
            targets: list[OrderRow],
    ) -> CloseOutcome:  # pragma: no cover — defensive
        raise RuntimeError("submit_full_close not expected in partial tests")

    async def submit_partial_close(
            self, *, coid: str, intent: CloseIntent,
    ) -> CloseOutcome:
        self.calls.append(f"partial:{coid}")
        if self.partial_exc is not None:
            raise self.partial_exc
        assert self.partial_outcome is not None
        return self.partial_outcome

    def exchange_order_from_state(
            self, *, row: OrderRow, intent: CloseIntent,
            outcome: CloseOutcome,
    ) -> ExchangeOrder:
        return ExchangeOrder(
            id=outcome.exchange_id or '',
            symbol=intent.symbol, side=intent.side,
            order_type=OrderType.MARKET,
            qty=intent.qty, filled_qty=outcome.filled_qty,
            remaining_qty=max(0.0, intent.qty - outcome.filled_qty),
            price=None, stop_price=None,
            average_fill_price=outcome.fill_price,
            status=OrderStatus.FILLED, timestamp=0.0,
            fee=0.0, fee_currency='',
            reduce_only=True, client_order_id=row.client_order_id,
        )


@dataclass
class _FakeCancelHooks:
    outcome: CancelOutcome | None = None
    exc: BaseException | None = None
    calls: list[str] = field(default_factory=list)

    async def submit_cancel(
            self, *, coid: str, intent: CancelIntent,
            targets: list[OrderRow],
    ) -> CancelOutcome:
        self.calls.append(f"cancel:{coid}:{len(targets)}")
        if self.exc is not None:
            raise self.exc
        assert self.outcome is not None
        return self.outcome

    def exchange_order_from_state(
            self, *, row: OrderRow, intent: CancelIntent,
            outcome: CancelOutcome,
    ) -> ExchangeOrder:
        return ExchangeOrder(
            id='', symbol=intent.symbol, side=row.side,
            order_type=OrderType.MARKET,
            qty=row.qty, filled_qty=0.0, remaining_qty=row.qty,
            price=None, stop_price=None,
            average_fill_price=None,
            status=OrderStatus.CANCELLED, timestamp=0.0,
            fee=0.0, fee_currency='',
            reduce_only=False, client_order_id=row.client_order_id,
        )


@dataclass
class _FakeModifyEntryHooks:
    outcome: ModifyEntryOutcome | None = None
    exc: BaseException | None = None
    calls: list[str] = field(default_factory=list)

    async def submit_amend(
            self, *, coid: str, target_coid: str,
            old_intent: EntryIntent, new_intent: EntryIntent,
    ) -> ModifyEntryOutcome:
        self.calls.append(f"amend_entry:{coid}->{target_coid}")
        if self.exc is not None:
            raise self.exc
        assert self.outcome is not None
        return self.outcome

    def exchange_order_from_state(
            self, *, row: OrderRow, new_intent: EntryIntent,
            outcome: ModifyEntryOutcome,
    ) -> list[ExchangeOrder]:
        return [
            ExchangeOrder(
                id='', symbol=new_intent.symbol, side=new_intent.side,
                order_type=new_intent.order_type,
                qty=row.qty, filled_qty=0.0, remaining_qty=row.qty,
                price=outcome.new_level, stop_price=None,
                average_fill_price=None,
                status=OrderStatus.OPEN, timestamp=0.0,
                fee=0.0, fee_currency='',
                reduce_only=False, client_order_id=row.client_order_id,
            ),
        ]


@dataclass
class _FakeModifyExitHooks:
    outcome: ModifyExitOutcome | None = None
    exc: BaseException | None = None
    calls: list[str] = field(default_factory=list)
    mirror_calls: list[str] = field(default_factory=list)

    async def submit_amend(
            self, *, coid: str, target_coid: str,
            old_intent: ExitIntent, new_intent: ExitIntent,
    ) -> ModifyExitOutcome:
        self.calls.append(f"amend_exit:{coid}->{target_coid}")
        if self.exc is not None:
            raise self.exc
        assert self.outcome is not None
        return self.outcome

    def mirror_bracket_legs(
            self, *, target_row: OrderRow, new_intent: ExitIntent,
            outcome: ModifyExitOutcome,
    ) -> None:
        self.mirror_calls.append(target_row.client_order_id)

    def exchange_order_from_state(
            self, *, row: OrderRow, new_intent: ExitIntent,
            outcome: ModifyExitOutcome,
    ) -> list[ExchangeOrder]:
        return []


def _fail_event_once(ctx: RunContext, event_kind: str, *, times: int = 1) -> None:
    """Make the next ``times`` ``log_event`` calls of ``event_kind`` raise a storage error."""
    import sqlite3
    real = ctx.log_event
    state = {'left': times}

    def log_event(kind: str, *args: Any, **fields: Any) -> Any:
        if state['left'] and kind == event_kind:
            state['left'] -= 1
            raise sqlite3.OperationalError("disk I/O error")
        return real(kind, *args, **fields)

    ctx.log_event = log_event  # type: ignore[method-assign]
