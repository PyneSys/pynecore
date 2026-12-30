"""
An in-place amend whose answer was lost: the resting order proves nothing, the amend is repeated
"""
from dataclasses import dataclass, field, replace

import pytest

from pynecore.core.broker.exceptions import (
    ExchangeConnectionError,
    OrderDispositionUnknownError,
)
from pynecore.core.broker.models import EntryIntent, ExchangeOrder, ExitIntent, OrderType
from pynecore.core.broker.storage import BrokerStore

from ._harness import (
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _fill_event,
    _mk_engine,
    _restart_identity,
)

BAR_MS = 60_000


@dataclass
class _AmendingBroker(MockBroker):
    """A venue that amends leg by leg and may lose the link after any of them."""

    two_leg_exits: bool = True
    #: The orders at the venue, by venue id.
    resting: dict[str, ExchangeOrder] = field(default_factory=dict)
    #: The link drops once this many legs were amended; ``None``: it holds.
    lose_after: int | None = None
    #: An amend travels under an id of its own, not under the order's.
    own_amend_id: bool = False
    down: bool = False

    async def get_open_orders(self, symbol=None):
        return list(self.resting.values())

    async def execute_entry(self, envelope):
        orders = await super().execute_entry(envelope)
        return [self._rest(order, envelope.intent) for order in orders]

    async def execute_exit(self, envelope):
        orders = await super().execute_exit(envelope)
        return [self._rest(order, envelope.intent) for order in orders]

    def _rest(self, order: ExchangeOrder, intent) -> ExchangeOrder:
        coid = order.client_order_id
        assert coid is not None
        if isinstance(intent, EntryIntent):
            order = replace(order, order_type=intent.order_type,
                            price=intent.limit, stop_price=intent.stop)
        elif coid.endswith('-t0'):
            order = replace(order, order_type=OrderType.LIMIT, price=intent.tp_price)
        else:
            order = replace(order, order_type=OrderType.STOP, stop_price=intent.sl_price)
        if not isinstance(intent, EntryIntent) or intent.order_type is not OrderType.MARKET:
            self.resting[order.id] = order
        return order

    async def _amend(self, old, new, kinds: str) -> list[ExchangeOrder]:
        if self.down:
            raise ExchangeConnectionError("link down")
        amended = []
        for done, kind in enumerate(kinds):
            coid = old.client_order_id(kind)
            if self.lose_after == done:
                self._lose(new.client_order_id('n') if self.own_amend_id else coid)
            order = next(o for o in self.resting.values() if o.client_order_id == coid)
            amended.append(self._rest(order, new.intent))
            if self.lose_after == done + 1:
                self._lose(new.client_order_id('n') if self.own_amend_id else coid)
        return amended

    def _lose(self, coid: str) -> None:
        self.lose_after = None
        raise OrderDispositionUnknownError(
            "answer lost", client_order_id=coid, predecessor_cancel_ids=())

    async def modify_entry(self, old, new):
        self.modify_entry_calls.append((old, new))
        return await self._amend(old, new, 'e')

    async def modify_exit(self, old, new):
        self.modify_exit_calls.append((old, new))
        return await self._amend(old, new, 'ts')

    def levels(self) -> tuple[float | None, float | None]:
        """The resting take-profit and stop."""
        tp, sl = None, None
        for order in self.resting.values():
            tp, sl = order.price or tp, order.stop_price or sl
        return tp, sl


def _set_exit(pos, tp: float, sl: float) -> None:
    pos.exit_orders[("X", "L")] = _exit_order("L", -1.0, "X", limit=tp, stop=sl)


def _held_bracket():
    """An engine holding a long whose two exit legs rest at 51000 / 49000."""
    broker = _AmendingBroker()
    engine, pos = _mk_engine(broker)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS)
    engine._route_event(_fill_event('buy', 1.0, 50_000.0, pine_id="L"))
    _set_exit(pos, 51_000.0, 49_000.0)
    engine.sync(BAR_TS + BAR_MS)
    assert broker.levels() == (51_000.0, 49_000.0)
    return broker, engine, pos


@pytest.mark.parametrize('legs_amended', [0, 1, 2])
def __test_lost_exit_amend_is_repeated_until_both_legs_have_it__(legs_amended):
    """Whichever leg the link dropped at, both legs end at the new levels, with one repeat.

    Measured live (bybit-spot cycle 630): the take-profit was amended, the answer was lost and
    the stop's amend was never sent. The resting take-profit passed for the whole amend, so the
    stop stayed at its old level.
    """
    broker, engine, pos = _held_bracket()
    broker.lose_after = legs_amended
    _set_exit(pos, 50_800.0, 49_500.0)
    engine.sync(BAR_TS + 2 * BAR_MS)
    assert len(engine.pending_verification) == 1
    engine.sync(BAR_TS + 3 * BAR_MS)
    assert broker.levels() == (50_800.0, 49_500.0)
    assert not engine.pending_verification
    engine.sync(BAR_TS + 4 * BAR_MS)
    assert len(broker.modify_exit_calls) == 2
    assert len(broker.exit_calls) == 1


def __test_repeat_of_a_lost_amend_may_lose_its_answer_too__():
    """A repeat that loses its answer is parked and repeated like the amend itself."""
    broker, engine, pos = _held_bracket()
    broker.lose_after = 1
    _set_exit(pos, 50_800.0, 49_500.0)
    engine.sync(BAR_TS + 2 * BAR_MS)
    broker.lose_after = 0
    engine.sync(BAR_TS + 3 * BAR_MS)
    assert broker.levels() == (50_800.0, 49_000.0)
    engine.sync(BAR_TS + 4 * BAR_MS)
    assert broker.levels() == (50_800.0, 49_500.0)


def __test_levels_the_script_took_back_replace_a_lost_amend__():
    """An amend that landed unseen is undone when the script returns to the old levels."""
    broker, engine, pos = _held_bracket()
    broker.lose_after = 2
    _set_exit(pos, 50_800.0, 49_500.0)
    engine.sync(BAR_TS + 2 * BAR_MS)
    _set_exit(pos, 51_000.0, 49_000.0)
    engine.sync(BAR_TS + 3 * BAR_MS)
    engine.sync(BAR_TS + 4 * BAR_MS)
    assert broker.levels() == (51_000.0, 49_000.0)
    assert len(broker.modify_exit_calls) == 2


def __test_repeat_waits_for_the_link__():
    """A repeat that cannot be sent stays owed."""
    broker, engine, pos = _held_bracket()
    broker.lose_after = 1
    _set_exit(pos, 50_800.0, 49_500.0)
    engine.sync(BAR_TS + 2 * BAR_MS)
    broker.down = True
    with pytest.raises(ExchangeConnectionError):
        engine.sync(BAR_TS + 3 * BAR_MS)
    broker.down = False
    engine.sync(BAR_TS + 4 * BAR_MS)
    assert broker.levels() == (50_800.0, 49_500.0)


def __test_withdrawn_exit_is_not_amended_again__():
    """An exit the script withdrew while its amend was parked gets no repeat."""
    broker, engine, pos = _held_bracket()
    broker.lose_after = 1
    _set_exit(pos, 50_800.0, 49_500.0)
    engine.sync(BAR_TS + 2 * BAR_MS)
    pos.exit_orders.clear()
    engine.sync(BAR_TS + 3 * BAR_MS)
    engine.sync(BAR_TS + 4 * BAR_MS)
    assert len(broker.modify_exit_calls) == 1
    assert not engine._amends_to_repeat


@pytest.mark.parametrize('own_amend_id', [False, True])
@pytest.mark.parametrize('arrived', [False, True])
def __test_lost_entry_amend_is_repeated_only_when_the_order_lacks_it__(own_amend_id, arrived):
    """The resting entry shows its price: only an amend that did not arrive is sent again."""
    broker = _AmendingBroker(own_amend_id=own_amend_id)
    engine, pos = _mk_engine(broker)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_000.0)
    engine.sync(BAR_TS)
    broker.lose_after = int(arrived)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_500.0)
    engine.sync(BAR_TS + BAR_MS)
    engine.sync(BAR_TS + 2 * BAR_MS)
    engine.sync(BAR_TS + 3 * BAR_MS)
    (order,) = broker.resting.values()
    assert order.price == 49_500.0
    assert not engine.pending_verification
    assert len(broker.modify_entry_calls) == (1 if arrived else 2)
    assert len(broker.entry_calls) == 1


def __test_lost_size_change_of_an_entry_is_repeated__():
    """The price alone does not prove an amend that changed the size too."""
    broker = _AmendingBroker()
    engine, pos = _mk_engine(broker)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_000.0)
    engine.sync(BAR_TS)
    broker.lose_after = 0
    pos.entry_orders["L"] = _entry_order("L", 2.0, limit=49_000.0)
    engine.sync(BAR_TS + BAR_MS)
    engine.sync(BAR_TS + 2 * BAR_MS)
    assert [new.intent.qty for _old, new in broker.modify_entry_calls] == [2.0, 2.0]


def __test_amend_the_plugin_journals_is_left_to_its_verdict__(tmp_path):
    """An amend command with a journal row waits for the plugin, not for the resting order."""
    broker = _AmendingBroker(own_amend_id=True)
    with BrokerStore(tmp_path / 'broker.sqlite', plugin_name='Mock') as store, \
            store.open_run(_restart_identity(), script_source='s') as ctx:
        engine, pos = _mk_engine(broker, store_ctx=ctx)
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_000.0)
        engine.sync(BAR_TS)
        broker.lose_after = 0
        pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_500.0)
        engine.sync(BAR_TS + BAR_MS)
        (coid,) = engine.pending_verification
        ctx.upsert_order(coid, symbol='BTCUSDT', side='buy', qty=1.0, state='disposition_unknown')
        engine.sync(BAR_TS + 2 * BAR_MS)
        assert coid in engine.pending_verification
        assert len(broker.modify_entry_calls) == 1


def __test_lost_exit_amend_is_repeated_after_a_restart__(tmp_path):
    """The park survives the process: the next one sends the amend the script still asks for."""
    broker = _AmendingBroker()
    with BrokerStore(tmp_path / 'broker.sqlite', plugin_name='Mock') as store:
        with store.open_run(_restart_identity(), script_source='s') as ctx:
            engine, pos = _mk_engine(broker, store_ctx=ctx)
            pos.entry_orders["L"] = _entry_order("L", 1.0)
            engine.sync(BAR_TS)
            engine._route_event(_fill_event('buy', 1.0, 50_000.0, pine_id="L"))
            _set_exit(pos, 51_000.0, 49_000.0)
            engine.sync(BAR_TS + BAR_MS)
            broker.lose_after = 1
            _set_exit(pos, 50_800.0, 49_500.0)
            engine.sync(BAR_TS + 2 * BAR_MS)
        with store.open_run(_restart_identity(), script_source='s') as ctx:
            engine, pos = _mk_engine(broker, store_ctx=ctx)
            engine._route_event(_fill_event('buy', 1.0, 50_000.0, pine_id="L"))
            _set_exit(pos, 50_800.0, 49_500.0)
            engine.sync(BAR_TS + 3 * BAR_MS)
            engine.sync(BAR_TS + 4 * BAR_MS)
            assert isinstance(broker.modify_exit_calls[-1][1].intent, ExitIntent)
    assert broker.levels() == (50_800.0, 49_500.0)
    assert len(broker.exit_calls) == 1
