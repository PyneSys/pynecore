"""
Mock broker, run context and engine builders of the store and sync-engine integration tests
"""
from dataclasses import dataclass, field
from types import SimpleNamespace

from pynecore.core.broker.exceptions import OrderDispositionUnknownError
from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.storage import BrokerStore, RunContext
from pynecore.core.broker.sync_engine import OrderSyncEngine
from pynecore.core.broker.models import (
    CapabilityLevel,
    DispatchEnvelope,
    ExchangeCapabilities,
    ExchangeOrder,
    ExchangePosition,
    OrderStatus,
    OrderType,
)
from pynecore.core.broker.store_helpers import (
    ENTRY_KIND_POSITION,
    STATE_DISPOSITION_UNKNOWN,
    create_entry_order_row,
)
from pynecore.lib.strategy import Order, _order_type_entry


SYMBOL = "BTCUSDT"
BAR_TS = 1_700_000_000_000
PLUGIN = "Mock"


@dataclass
class _MockBroker:
    """Duck-typed broker for integration scenarios."""
    client_order_id_max_len = 30  # BrokerPlugin contract attribute
    on_unexpected_cancel = "stop"  # BrokerPlugin contract attribute
    entry_calls: list[DispatchEnvelope] = field(default_factory=list)
    modify_entry_calls: list[tuple[DispatchEnvelope, DispatchEnvelope]] = field(
        default_factory=list,
    )
    cancel_calls: list[DispatchEnvelope] = field(default_factory=list)
    open_orders: list[ExchangeOrder] = field(default_factory=list)
    cancel_broker_order_calls: list[str] = field(default_factory=list)
    position: ExchangePosition | None = None
    raise_on_next_entry: Exception | None = None
    raise_on_next_modify_entry: Exception | None = None
    capabilities: ExchangeCapabilities = field(default_factory=ExchangeCapabilities)
    _next_id: int = 0

    def get_capabilities(self) -> ExchangeCapabilities:
        return self.capabilities

    def _mk_order(self, envelope: DispatchEnvelope) -> ExchangeOrder:
        self._next_id += 1
        intent = envelope.intent
        return ExchangeOrder(
            id=f"xchg-{self._next_id}",
            symbol=getattr(intent, 'symbol', SYMBOL),
            side=getattr(intent, 'side', 'buy'),
            order_type=OrderType.LIMIT,
            qty=getattr(intent, 'qty', 0.0),
            filled_qty=0.0,
            remaining_qty=getattr(intent, 'qty', 0.0),
            price=None, stop_price=None, average_fill_price=None,
            status=OrderStatus.OPEN,
            timestamp=0.0, fee=0.0, fee_currency="",
            client_order_id=envelope.client_order_id('e'),
        )

    async def execute_entry(self, envelope):
        self.entry_calls.append(envelope)
        if self.raise_on_next_entry is not None:
            err = self.raise_on_next_entry
            self.raise_on_next_entry = None
            raise err
        return [self._mk_order(envelope)]

    async def execute_exit(self, envelope):  # pragma: no cover — unused
        return [self._mk_order(envelope)]

    async def execute_close(self, envelope):  # pragma: no cover — unused
        return self._mk_order(envelope)

    async def execute_cancel(self, envelope):
        self.cancel_calls.append(envelope)
        return True

    async def cancel_broker_order_ref(self, ref):
        self.cancel_broker_order_calls.append(ref)

    async def modify_entry(self, old, new):
        self.modify_entry_calls.append((old, new))
        if self.raise_on_next_modify_entry is not None:
            err = self.raise_on_next_modify_entry
            self.raise_on_next_modify_entry = None
            raise err
        return [self._mk_order(new)]

    async def modify_exit(self, old, new):  # pragma: no cover — unused
        return [self._mk_order(new)]

    async def get_open_orders(self, symbol=None):
        return list(self.open_orders)

    async def get_position(self, symbol):
        return self.position

    def watch_orders(self):  # pragma: no cover — unused
        raise NotImplementedError


def _open_ctx(store: BrokerStore) -> RunContext:
    identity = RunIdentity(
        strategy_id="integration", symbol=SYMBOL, timeframe="60",
        account_id="test-account", label=None,
    )
    return store.open_run(identity, script_source="// integration test")


def _mk_engine(
        broker: _MockBroker, ctx: RunContext | None,
) -> tuple[OrderSyncEngine, BrokerPosition]:
    pos = BrokerPosition()
    run_tag = ctx.run_tag if ctx is not None else "test"
    engine = OrderSyncEngine(
        broker=broker,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=run_tag,
        mintick=1.0,
        store_ctx=ctx,
    )
    return engine, pos


def _park_entry(broker: _MockBroker, ctx: RunContext) -> tuple[
        OrderSyncEngine, BrokerPosition, str]:
    """Park a single entry and return (engine, position, parked_coid).

    Helper for the resolution tests below. It parks the entry the way an unknown
    submit disposition does in the sync engine (see
    ``t30_sync_engine/test_027_engine_venue_io_faults.py``), so the parked state
    precisely matches what production would produce.
    """
    expected = DispatchEnvelope(
        intent=SimpleNamespace(pine_id="L"),  # type: ignore[arg-type]
        run_tag=ctx.run_tag, bar_ts_ms=BAR_TS, retry_seq=0,
    )
    expected_coid = expected.client_order_id('e')
    broker.raise_on_next_entry = OrderDispositionUnknownError(
        "simulated timeout", client_order_id=expected_coid,
    )
    engine, pos = _mk_engine(broker, ctx)
    pos.entry_orders["L"] = Order(
        "L", 1.0, order_type=_order_type_entry, limit=50_000.0,
    )
    engine.sync(BAR_TS)
    assert expected_coid in engine.pending_verification
    return engine, pos, expected_coid


def _crashed_send(store: BrokerStore, *, park: bool) -> str:
    """An earlier process sent entry ``L`` and crashed before the venue answered.

    The persist-first row stays pending and the envelope anchor stays. With
    ``park`` the dispatch reported its unknown disposition and was parked
    before the crash.

    :return: The client order id of that send.
    """
    ctx = _open_ctx(store)
    coid = DispatchEnvelope(
        intent=SimpleNamespace(pine_id="L"),  # type: ignore[arg-type]
        run_tag=ctx.run_tag, bar_ts_ms=BAR_TS, retry_seq=0,
    ).client_order_id('e')
    ctx.record_envelope("L", BAR_TS, 0)
    create_entry_order_row(ctx, coid=coid, symbol=SYMBOL, side="buy", qty=1.0,
                           intent_key="L", pine_entry_id="L",
                           kind=ENTRY_KIND_POSITION, order_type="market")
    if park:
        ctx.set_order_state(coid, STATE_DISPOSITION_UNKNOWN)
        ctx.record_park(coid, "L")
    ctx.close()
    return coid


def _engine_after_restart(
        ctx: RunContext, idempotency: CapabilityLevel,
) -> tuple[OrderSyncEngine, _MockBroker]:
    broker = _MockBroker(capabilities=ExchangeCapabilities(idempotency=idempotency))
    engine, pos = _mk_engine(broker, ctx)
    pos.entry_orders["L"] = Order("L", 1.0, order_type=_order_type_entry)
    return engine, broker
