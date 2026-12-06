"""
Run, fill, fake spot port and manager builders of the spot inventory tests
"""
import asyncio
from decimal import Decimal
from typing import Any, Coroutine

from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.spot_inventory import (
    SpotExecution,
    SpotExecutionBatch,
    SpotInventoryManager,
)
from pynecore.core.broker.storage import BrokerStore, RunContext


PLUGIN = "TestSpotBroker"
ACCOUNT = "testspot-demo-001"
SCRIPT_SOURCE = "// spot inventory test\n"

T0_MS = 1_000_000_000


def _run(coro: Coroutine[Any, Any, Any]) -> Any:
    return asyncio.run(coro)


def _open_run(store: BrokerStore, *, label: str | None = None) -> RunContext:
    return store.open_run(
        RunIdentity(
            strategy_id="spot_test", symbol="BTCUSD", timeframe="60",
            account_id=ACCOUNT, label=label,
        ),
        script_source=SCRIPT_SOURCE,
        script_path="strategies/spot_test.py",
    )


def _fill(
        fid: str, *,
        side: str = 'buy',
        base: str = '1',
        quote: str | None = None,
        price: str = '100',
        fee: str = '0',
        fee_ccy: str = 'USD',
        ts_ms: int = T0_MS,
        coid: str | None = None,
        venue_seq: int | None = None,
) -> SpotExecution:
    base_d = Decimal(base)
    quote_d = Decimal(quote) if quote is not None else -(base_d * Decimal(price))
    return SpotExecution(
        fill_id=fid, side=side,
        base_delta=base_d, quote_delta=quote_d,
        price=Decimal(price),
        fee_amount=Decimal(fee), fee_currency=fee_ccy,
        ts_ms=ts_ms,
        client_order_id=coid if coid is not None else f"c-{fid}",
        venue_seq=venue_seq,
    )


class FakeSpotPort:
    """Scriptable venue surface.

    ``batches`` maps a cursor value to the batch (or exception) that
    ``fetch_executions`` serves for it; unknown cursors get an empty
    conclusive batch that anchors/keeps the cursor.
    """

    product_id = "BTC-USD"
    base_asset = "BTC"
    quote_asset = "USD"
    cursor_scope = "product"
    base_tolerance = Decimal("0.000000005")
    settlement_grace_s = 30.0
    position_dust_threshold = Decimal(0)

    def __init__(self, *, balance: Decimal = Decimal(0)) -> None:
        self.balance = balance
        self.balance_error: Exception | None = None
        self.batches: dict[str | None, SpotExecutionBatch | Exception] = {}
        self.fetch_calls: list[str | None] = []
        self.balance_calls = 0
        self.min_sellable: Decimal | None = None
        self.min_sellable_error: Exception | None = None

    async def fetch_executions(self, cursor: str | None) -> SpotExecutionBatch:
        self.fetch_calls.append(cursor)
        entry = self.batches.get(cursor)
        if isinstance(entry, Exception):
            raise entry
        if entry is not None:
            return entry
        return SpotExecutionBatch(next_cursor=cursor or "anchor-0")

    async def fetch_base_balance(self) -> Decimal:
        self.balance_calls += 1
        if self.balance_error is not None:
            raise self.balance_error
        return self.balance

    async def min_sellable_base(self) -> Decimal | None:
        if self.min_sellable_error is not None:
            raise self.min_sellable_error
        return self.min_sellable


def _manager(
        ctx: RunContext,
        port: FakeSpotPort,
        *,
        hook: Any = None,
        release: Any = None,
        policy: str = 'quarantine',
) -> SpotInventoryManager:
    return SpotInventoryManager(
        ctx, port,
        account_id=ACCOUNT,
        symbol="BTCUSD",
        request_quarantine=hook,
        release_quarantine=release,
        on_inventory_conflict=policy,
    )


class _Latch:
    """The engine's quarantine sinks, recording what the manager requested and released."""

    def __init__(self) -> None:
        self.requested: list[tuple[str, Any, Any]] = []
        self.released: list[tuple[str, str]] = []

    def request(self, reason: str, _context: dict, **kw: Any) -> bool:
        self.requested.append((reason, kw.get('kind'), kw.get('cause')))
        return True

    def release(self, cause: str, resolution: str) -> bool:
        self.released.append((cause, resolution))
        return True


def _read_events(ctx: RunContext, kind: str) -> list[dict]:
    rows = ctx._store._conn.execute(  # type: ignore[attr-defined]
        "SELECT payload FROM events WHERE kind = ? ORDER BY id",
        (kind,),
    ).fetchall()
    import json
    return [json.loads(r['payload']) if r['payload'] else {} for r in rows]


def _bot_holding_one(store: BrokerStore, *, foreign: str) -> None:
    """A run that bought 1 base on top of ``foreign`` base, then stopped."""
    ctx = _open_run(store)
    port = FakeSpotPort(balance=Decimal(foreign))
    mgr = _manager(ctx, port)
    assert not _run(mgr.startup()).quarantined
    port.balance = Decimal(foreign) + 1
    mgr.record_live_fill(_fill("own-1", base='1', price='100'))
    _run(mgr.reconcile(T0_MS))
    assert not mgr.quarantined
    ctx.close()


def _inconclusive_restart(store: BrokerStore, port: FakeSpotPort, *,
                          hook: Any = None, policy: str = 'quarantine',
                          ) -> tuple[RunContext, SpotInventoryManager, Any]:
    """Restart on a venue whose execution history read stays inconclusive."""
    ctx = _open_run(store)
    port.batches["anchor-0"] = SpotExecutionBatch(conclusive=False)
    mgr = _manager(ctx, port, hook=hook, policy=policy)
    return ctx, mgr, _run(mgr.startup())
