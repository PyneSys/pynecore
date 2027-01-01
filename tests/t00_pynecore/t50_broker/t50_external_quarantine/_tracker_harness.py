"""
Store rows, confirm hooks and tracker builders of the disappearance tests
"""
import asyncio
import json
from typing import Any, Awaitable, Callable, Coroutine

from pynecore.core.broker.disappearance import (
    DisappearanceTracker,
    MissingConfirmation,
    MissingResolution,
)
from pynecore.core.broker.models import OrderEvent, QuarantineKind
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import BrokerStore, OrderRow, RunContext
from pynecore.core.broker.store_helpers import STATE_CONFIRMED

PLUGIN = "TestBroker"
SCRIPT_SOURCE = "// disappearance tracker behavior-matrix test\n"

#: Stamp / grace anchors used across the tests. The tracker takes
#: explicit ``now_ts`` values, so the clock is fully deterministic.
T0 = 1_000.0
GRACE = 10.0
T_EXPIRED = T0 + GRACE + 1.0


def _run(coro: Coroutine[Any, Any, Any]) -> Any:
    return asyncio.run(coro)


def _open_run(store: BrokerStore) -> RunContext:
    return store.open_run(
        RunIdentity(
            strategy_id="dt_test", symbol="EURUSD", timeframe="60",
            account_id="testbroker-demo", label=None,
        ),
        script_source=SCRIPT_SOURCE,
        script_path="strategies/dt_test.py",
    )


def _seed_row(
        ctx: RunContext, coid: str, *,
        eoid: str | None = "D1", qty: float = 1.0, filled: float = 0.0,
        extras: dict | None = None,
) -> None:
    ctx.upsert_order(
        coid, symbol="EURUSD", side="buy", qty=qty, filled_qty=filled,
        state=STATE_CONFIRMED, intent_key="Long", pine_entry_id="Long",
        exchange_order_id=eoid, extras=extras if extras is not None else {},
    )


def _read_events(ctx: RunContext, kind: str) -> list[tuple[str | None, dict | None]]:
    """Return (client_order_id, payload) tuples for an event kind."""
    rows = ctx._store._conn.execute(  # type: ignore[attr-defined]
        "SELECT client_order_id, payload FROM events "
        "WHERE run_instance_id = ? AND kind = ? ORDER BY ts_ms, id",
        (ctx.run_instance_id, kind),
    ).fetchall()
    return [(r['client_order_id'],
             json.loads(r['payload']) if r['payload'] else None)
            for r in rows]


def _confirm_const(
        confirmation: MissingConfirmation,
) -> Callable[[OrderRow], Awaitable[MissingConfirmation]]:
    async def _confirm(_row: OrderRow) -> MissingConfirmation:
        return confirmation
    return _confirm


def _storing_sink(
        ctx: RunContext, record: Callable[[str, dict, QuarantineKind], None],
) -> Callable[..., None]:
    """A quarantine sink that stores the latch in ``ctx``, as the engine's sink does.

    ``record`` receives every request; the latch is written with
    :meth:`~pynecore.core.broker.storage.RunContext.record_quarantine`, so
    :meth:`~pynecore.core.broker.storage.RunContext.intervention_latch_stored`
    answers ``True`` after the first request.
    """
    def _sink(reason: str, context: dict, *, kind: QuarantineKind) -> None:
        record(reason, context, kind)
        ctx.record_quarantine(
            "dt-test-quarantine", kind=str(kind), reason=reason, intent_key=None,
            context=context, entered_ts_ms=int(T0 * 1000),
        )
    return _sink


def _make_tracker(
        ctx: RunContext, *,
        policy: str = 'stop',
        confirm: Callable[[OrderRow], Awaitable[MissingConfirmation]] | None = None,
        **kwargs: Any,
) -> DisappearanceTracker:
    return DisappearanceTracker(
        ctx, grace_s=GRACE, policy=policy,
        tracked_refs=lambda row: (
            {('working', row.exchange_order_id)}
            if row.exchange_order_id else set()
        ),
        confirm_missing=confirm or _confirm_const(
            MissingConfirmation(MissingResolution.CANCELLED)),
        **kwargs,
    )


async def _drain(
        tracker: DisappearanceTracker,
        present: dict[str, set[str] | None],
        now_ts: float,
) -> list[OrderEvent]:
    return [ev async for ev in tracker.observe(present, now_ts)]
