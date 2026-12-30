"""
Stop loss attached to the market entry: what is sent, the re-send, and how it ends
"""
from dataclasses import dataclass, field

import pytest

from pynecore import lib
from pynecore.core.broker.attached_stop import (
    ATTACHED_STOP_CLEARED,
    ATTACHED_STOP_REPLACED,
    ATTACHED_STOP_SENT,
    AttachedStopRecord,
    attached_stop_of,
)
from pynecore.core.broker.exceptions import (
    ExchangeConnectionError,
    ExchangeOrderRejectedError,
    OrderDispositionUnknownError,
)
from pynecore.core.broker.models import (
    AttachedStop,
    CapabilityLevel,
    EntryIntent,
    ExchangeCapabilities,
    InterceptorResult,
    LegType,
)
from pynecore.core.broker.storage import BrokerStore, RunContext
from pynecore.core.broker.store_helpers import ENTRY_KIND_POSITION, create_entry_order_row
from pynecore.lib.strategy import _order_type_normal, Order

from tests.t00_pynecore.t50_broker.t30_sync_engine._harness import (
    BAR_TS,
    MockBroker,
    _dispatched_close,
    _entry_order,
    _exit_order,
    _fill_event,
    _mk_engine,
    _restart_identity,
    _reversal_close_fill,
)

PRICE = 50_000.0


@dataclass
class _StopBroker(MockBroker):
    """A mock that journals its entries and holds the stops they carry."""

    level: CapabilityLevel = CapabilityLevel.NATIVE
    partial_exit: CapabilityLevel = CapabilityLevel.UNSUPPORTED
    store: RunContext | None = None
    #: The attached stop each entry's journal row held when the entry was sent.
    journaled: list[AttachedStopRecord | None] = field(default_factory=list)
    clear_calls: list[str] = field(default_factory=list)
    raise_on_next_clear: Exception | None = None

    def get_capabilities(self) -> ExchangeCapabilities:
        return ExchangeCapabilities(
            short_selling=CapabilityLevel.NATIVE, market_entry_stop=self.level,
            partial_qty_bracket_exit=self.partial_exit)

    async def execute_entry(self, envelope):
        intent = envelope.intent
        if self.store is not None:
            create_entry_order_row(
                self.store, coid=envelope.client_order_id('e'), symbol=intent.symbol,
                side=intent.side, qty=intent.qty, intent_key=intent.intent_key,
                pine_entry_id=intent.pine_id, kind=ENTRY_KIND_POSITION,
                order_type=intent.order_type.value, attached_stop=intent.attached_stop)
            row = self.store.get_order(envelope.client_order_id('e'))
            assert row is not None
            self.journaled.append(attached_stop_of(row))
        return await super().execute_entry(envelope)

    async def clear_attached_stop(self, client_order_id: str) -> bool:
        self.clear_calls.append(client_order_id)
        if self.raise_on_next_clear is not None:
            error, self.raise_on_next_clear = self.raise_on_next_clear, None
            raise error
        return True


@pytest.fixture
def ctx(tmp_path):
    """An open run of a fresh store."""
    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        yield store.open_run(_restart_identity(), script_source="// attached stop")


def _engine(ctx, level: CapabilityLevel = CapabilityLevel.NATIVE, **kwargs):
    broker = _StopBroker(level=level, store=ctx, **kwargs)
    engine, pos = _mk_engine(broker, store_ctx=ctx)
    return broker, engine, pos


def _place(pos, side: str = 'buy', qty: float = 1.0, entry: str = "L", **stop) -> None:
    signed = qty if side == 'buy' else -qty
    pos.entry_orders[entry] = _entry_order(entry, signed)
    pos.exit_orders[("X", entry)] = _exit_order(entry, -signed, "X", **stop)


def _sent(broker, index: int = -1) -> AttachedStop | None:
    intent = broker.entry_calls[index].intent
    assert isinstance(intent, EntryIntent)
    return intent.attached_stop


def _row(ctx, broker, index: int = -1):
    return ctx.get_order(broker.entry_calls[index].client_order_id('e'))


def _state(ctx, broker, index: int = -1) -> str:
    record = attached_stop_of(_row(ctx, broker, index))
    assert record is not None
    return record.state


def _fill(ctx, broker, engine, side: str = 'buy', qty: float = 1.0, entry: str = "L",
          price: float = PRICE) -> None:
    ctx.set_filled(broker.entry_calls[-1].client_order_id('e'), qty)
    engine._route_event(_fill_event(
        side, qty, price, pine_id=entry, xchg_id=engine._order_mapping[entry][0]))


# === What goes out ===

@pytest.mark.parametrize("side, stop, level, distance", [
    pytest.param('buy', {'stop': 49_000.0}, 49_000.0, None, id='long_price'),
    pytest.param('sell', {'stop': 51_000.0}, 51_000.0, None, id='short_price'),
    pytest.param('buy', {'loss_ticks': 700.0}, 49_300.0, 700.0, id='long_ticks'),
    pytest.param('sell', {'loss_ticks': 700.0}, 50_700.0, 700.0, id='short_ticks'),
])
def __test_market_entry_carries_the_stop_of_its_exit__(ctx, side, stop, level, distance):
    """A market entry goes out with its exit's stop, journaled before the send."""
    broker, engine, pos = _engine(ctx)
    _place(pos, side, **stop)
    engine.sync(BAR_TS, last_price=PRICE)
    expected = AttachedStop(exit_id="X", level=level, reference=PRICE, distance=distance)
    assert _sent(broker) == expected
    assert broker.journaled == [AttachedStopRecord(expected, ATTACHED_STOP_SENT)]


@pytest.mark.parametrize("stop, price", [
    pytest.param({'stop': 50_000.0}, PRICE, id='stop_at_the_price'),
    pytest.param({'stop': 50_100.0}, PRICE, id='stop_on_the_wrong_side'),
    pytest.param({'limit': 51_000.0}, PRICE, id='target_only'),
    pytest.param({'trail_price': 51_000.0, 'trail_offset': 10.0}, PRICE, id='trailing_only'),
    pytest.param({'stop': 49_000.0}, None, id='no_price_known'),
])
def __test_entry_goes_out_bare_without_a_usable_stop__(ctx, stop, price):
    """An entry is sent without a stop when the script gave none that can be sent."""
    broker, engine, pos = _engine(ctx)
    _place(pos, **stop)
    engine.sync(BAR_TS, last_price=price)
    assert len(broker.entry_calls) == 1
    assert _sent(broker) is None
    assert broker.journaled == [None]


@pytest.mark.parametrize("quantities, level", [
    pytest.param((1.0, 1.0), 48_000.0, id='all_covered_farthest_wins'),
    pytest.param((1.0, 0.5), None, id='a_part_has_no_stop'),
])
def __test_stops_must_cover_the_whole_entry__(ctx, quantities, level):
    """Several stops together cover the entry, and the farthest is sent; else none is."""
    broker, engine, pos = _engine(ctx)
    pos.entry_orders["L"] = _entry_order("L", 2.0)
    for name, qty, stop in zip(("X1", "X2"), quantities, (49_000.0, 48_000.0)):
        pos.exit_orders[(name, "L")] = _exit_order("L", -qty, name, stop=stop)
    engine.sync(BAR_TS, last_price=PRICE)
    stop = _sent(broker)
    assert (None if stop is None else stop.level) == level


@pytest.mark.parametrize("level, stored", [
    pytest.param(CapabilityLevel.UNSUPPORTED, True, id='plugin_without_the_capability'),
    pytest.param(CapabilityLevel.NATIVE, False, id='run_without_a_store'),
])
def __test_no_stop_is_attached_without_capability_or_journal__(ctx, level, stored):
    """The plugin must declare the capability, and the journal must hold what is sent."""
    broker, engine, pos = _engine(ctx if stored else None, level)
    _place(pos, stop=49_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    assert len(broker.entry_calls) == 1
    assert _sent(broker) is None


def __test_resting_entry_goes_out_without_a_stop__(ctx):
    """A LIMIT entry carries no stop: the capability is about market entries."""
    broker, engine, pos = _engine(ctx)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=49_500.0)
    pos.exit_orders[("X", "L")] = _exit_order("L", -1.0, "X", stop=49_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    assert len(broker.entry_calls) == 1
    assert _sent(broker) is None


def __test_interceptor_has_the_last_word_on_the_attached_stop__(ctx):
    """The stop sent is the one the interceptors left, not the script's own."""
    broker, engine, pos = _engine(ctx)
    engine.register_interceptor(lambda intent: InterceptorResult(
        intent, modified_stop=None if isinstance(intent, EntryIntent) else 48_500.0))
    _place(pos, stop=49_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    stop = _sent(broker)
    assert stop is not None and stop.level == 48_500.0


@pytest.mark.parametrize("level, expected", [
    pytest.param(CapabilityLevel.NATIVE, 48_000.0, id='own_position_per_entry'),
    pytest.param(CapabilityLevel.PARTIAL_NATIVE, None, id='one_stop_per_position'),
])
def __test_add_to_a_position_carries_a_stop_only_when_it_is_its_own__(ctx, level, expected):
    """On a venue with one stop per position an add must not move the stop already there."""
    broker, engine, pos = _engine(ctx, level)
    _place(pos, stop=49_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    first = _sent(broker)
    assert first is not None and first.level == 49_000.0
    _fill(ctx, broker, engine)
    _place(pos, entry="L2", stop=48_000.0)
    engine.sync(BAR_TS + 60_000, last_price=PRICE)
    assert len(broker.entry_calls) == 2
    stop = _sent(broker)
    assert (None if stop is None else stop.level) == expected


def __test_exit_of_another_entry_lends_no_stop__(ctx):
    """Only the exits of the entry itself decide its stop."""
    broker, engine, pos = _engine(ctx)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("X", "L2")] = _exit_order("L2", -1.0, "X", stop=49_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    assert len(broker.entry_calls) == 1
    assert _sent(broker) is None


@pytest.mark.parametrize("exit_qty, expected", [
    pytest.param(2.0, AttachedStop("X", 50_400.0, 51_000.0, 600.0), id='covers_both'),
    pytest.param(1.0, None, id='covers_only_one'),
])
def __test_same_id_add_counts_what_the_id_holds_and_measures_from_its_own_price__(
        ctx, monkeypatch, exit_qty, expected):
    """An add under the same id needs an exit for the whole id; ticks count from the add."""
    monkeypatch.setattr(lib._script, "pyramiding", 2, raising=False)
    broker, engine, pos = _engine(ctx)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS, last_price=PRICE)
    _fill(ctx, broker, engine)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    pos.exit_orders[("X", "L")] = _exit_order("L", -exit_qty, "X", loss_ticks=600.0)
    engine.sync(BAR_TS + 60_000, last_price=51_000.0)
    assert len(broker.entry_calls) == 2
    assert _sent(broker) == expected


def __test_shared_stop_is_withheld_on_a_position_no_entry_order_explains__(ctx):
    """With one stop per position, a position held since before the start blocks it too."""
    broker, engine, pos = _engine(ctx, CapabilityLevel.PARTIAL_NATIVE)
    engine._route_event(_fill_event('buy', 1.0, PRICE, pine_id="L"))
    assert pos.size == 1.0 and not engine._active_intents
    _place(pos, entry="L2", stop=48_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    assert broker.entry_calls[-1].intent.pine_id == "L2"
    assert _sent(broker) is None


def __test_shared_stop_is_withheld_while_another_entry_is_under_way__(ctx):
    """With one stop per position, neither of two entries of one bar carries its stop."""
    broker, engine, pos = _engine(ctx, CapabilityLevel.PARTIAL_NATIVE)
    _place(pos, stop=49_000.0)
    _place(pos, entry="L2", stop=48_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    assert [_sent(broker, 0), _sent(broker, 1)] == [None, None]


def __test_shared_stop_is_withheld_while_another_entry_has_an_unknown_outcome__(ctx):
    """With one stop per position, an entry sent without an answer keeps the next one bare."""
    broker, engine, pos = _engine(ctx, CapabilityLevel.PARTIAL_NATIVE)
    broker.raise_on_next_entry = OrderDispositionUnknownError("lost", client_order_id="x")
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    engine.sync(BAR_TS, last_price=PRICE)
    _place(pos, entry="L2", stop=48_000.0)
    engine.sync(BAR_TS + 60_000, last_price=PRICE)
    assert broker.entry_calls[-1].intent.pine_id == "L2"
    assert _sent(broker) is None


@pytest.mark.parametrize("partial_exit, answer", [
    (CapabilityLevel.UNSUPPORTED, 'still_resting'),
    (CapabilityLevel.SOFTWARE, 'still_resting'),
    (CapabilityLevel.SOFTWARE, 'lost'),
    (CapabilityLevel.SOFTWARE, 'held'),
])
def __test_shared_stop_is_withheld_while_the_cancel_of_an_entry_is_not_confirmed__(
        ctx, monkeypatch, partial_exit, answer):
    """With one stop per position, a withdrawn entry that may fill keeps the next one bare.

    The venue left it resting, did not answer the cancel, or owes what it executed.
    """
    broker, engine, pos = _engine(ctx, CapabilityLevel.PARTIAL_NATIVE,
                                  partial_exit=partial_exit)
    pos.entry_orders["L"] = _entry_order("L", 1.0, limit=40_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    if answer == 'still_resting':
        broker.false_on_next_cancel = True
    elif answer == 'lost':
        broker.raise_on_next_cancel = OrderDispositionUnknownError("lost", client_order_id="x")
    else:
        monkeypatch.setattr(engine, '_hold_entry_awaiting_fill_evidence', lambda *_: True)
    del pos.entry_orders["L"]
    _place(pos, entry="L2", stop=48_000.0)
    engine.sync(BAR_TS + 60_000, last_price=PRICE)
    assert broker.entry_calls[-1].intent.pine_id == "L2"
    assert _sent(broker) is None


def __test_capability_is_read_when_the_entry_is_sent__(ctx):
    """A plugin that learns its account type at the connection is asked after it."""
    broker, engine, pos = _engine(ctx, CapabilityLevel.UNSUPPORTED)
    broker.level = CapabilityLevel.NATIVE
    _place(pos, stop=49_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    assert _sent(broker) is not None


def __test_order_reducing_the_opposite_position_carries_no_stop__(ctx):
    """A ``strategy.order`` that only reduces opens nothing its stop could protect."""
    broker, engine, pos = _engine(ctx)
    pos.entry_orders["L"] = _entry_order("L", 3.0)
    engine.sync(BAR_TS, last_price=PRICE)
    _fill(ctx, broker, engine, qty=3.0)
    pos.entry_orders["S"] = Order("S", -1.0, order_type=_order_type_normal)
    pos.exit_orders[("X", "S")] = _exit_order("S", 1.0, "X", stop=51_000.0)
    engine.sync(BAR_TS + 60_000, last_price=PRICE)
    assert broker.entry_calls[-1].intent.pine_id == "S"
    assert _sent(broker) is None


@pytest.mark.parametrize("level", [CapabilityLevel.NATIVE, CapabilityLevel.PARTIAL_NATIVE])
def __test_reversal_entry_carries_its_stop_when_it_is_sent__(ctx, level):
    """The parked side of a reversal opens with its own stop once the old side is closed."""
    broker, engine, pos = _engine(ctx, level)
    _place(pos, stop=49_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    _fill(ctx, broker, engine)
    engine.sync(BAR_TS + 60_000, last_price=PRICE)
    _place(pos, 'sell', entry="S", stop=51_000.0)
    engine.sync(BAR_TS + 120_000, last_price=PRICE)
    assert len(broker.entry_calls) == 1
    close = _dispatched_close(broker.close_calls[-1])
    engine._route_event(_reversal_close_fill(close, 1.0, PRICE))
    assert broker.entry_calls[-1].intent.pine_id == "S"
    stop = _sent(broker)
    assert stop is not None and (stop.exit_id, stop.level) == ("X", 51_000.0)


# === Refusals ===

def __test_entry_refused_for_its_stop_is_sent_once_more_without_it__(ctx):
    """A refusal the stop caused costs one re-send under a fresh id, not the entry."""
    broker, engine, pos = _engine(ctx, raise_on_next_entry=ExchangeOrderRejectedError(
        "stop too close", attached_stop_refused=True))
    _place(pos, stop=49_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    assert len(broker.entry_calls) == 2
    assert _sent(broker, 0) is not None and _sent(broker, 1) is None
    ids = {call.client_order_id('e') for call in broker.entry_calls}
    assert len(ids) == 2
    assert broker.journaled[1] is None
    assert engine._order_mapping["L"] == ["xchg-1"]


@pytest.mark.parametrize("error", [
    pytest.param(ExchangeOrderRejectedError("no funds"), id='refused_for_another_reason'),
    pytest.param(OrderDispositionUnknownError("timeout", client_order_id="?"), id='unknown'),
])
def __test_entry_is_not_sent_again_unless_the_stop_was_refused__(ctx, error):
    """Another refusal stays one, and an unknown outcome is never sent a second time."""
    broker, engine, pos = _engine(ctx, raise_on_next_entry=error)
    _place(pos, stop=49_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    assert len(broker.entry_calls) == 1


# === How it ends ===

def __test_exit_reaching_the_venue_replaces_the_attached_stop__(ctx):
    """The script's exit takes over; nothing is removed for it."""
    broker, engine, pos = _engine(ctx)
    _place(pos, loss_ticks=1000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    assert _state(ctx, broker) == ATTACHED_STOP_SENT
    _fill(ctx, broker, engine)
    engine.sync(BAR_TS + 60_000, last_price=PRICE)
    assert len(broker.exit_calls) == 1
    assert _state(ctx, broker) == ATTACHED_STOP_REPLACED
    assert broker.clear_calls == []


def __test_software_exits_replace_the_attached_stop_only_with_the_failsafe__(ctx):
    """Software legs stand on no venue: the stop stays until the fail-safe's was taken."""
    broker, engine, pos = _engine(ctx, partial_exit=CapabilityLevel.SOFTWARE)
    stops: list[float | None] = []
    link_up = False

    def dispatch(snapshot):
        if not link_up:
            raise ExchangeConnectionError("link down")
        stops.append(snapshot.stop_level)

    engine.set_native_bracket_dispatcher(dispatch)
    pos.entry_orders["L"] = _entry_order("L", 1.0)
    for name in ("X1", "X2"):
        pos.exit_orders[(name, "L")] = _exit_order("L", -0.5, name, stop=49_000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    exits = [key for key in engine._active_intents if key != "L"]
    assert len(exits) == 2 and all(engine._order_mapping[key] for key in exits)
    assert _state(ctx, broker) == ATTACHED_STOP_SENT
    _fill(ctx, broker, engine)
    engine.sync(BAR_TS + 60_000, last_price=PRICE)
    assert _state(ctx, broker) == ATTACHED_STOP_SENT
    link_up = True
    engine.sync(BAR_TS + 120_000, last_price=PRICE)
    assert stops == [49_000.0]
    assert _state(ctx, broker) == ATTACHED_STOP_REPLACED
    assert broker.clear_calls == []


def __test_attached_stop_stays_while_its_exit_has_an_unknown_outcome__(ctx):
    """An exit that may not have landed does not end the stop that protects meanwhile."""
    broker, engine, pos = _engine(ctx, raise_on_next_exit=OrderDispositionUnknownError(
        "timeout", client_order_id="exit-coid"))
    _place(pos, loss_ticks=1000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    _fill(ctx, broker, engine)
    engine.sync(BAR_TS + 60_000, last_price=PRICE)
    assert _state(ctx, broker) == ATTACHED_STOP_SENT
    assert broker.clear_calls == []


def _withdraw(ctx, **kwargs):
    broker, engine, pos = _engine(ctx, **kwargs)
    _place(pos, loss_ticks=1000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    del pos.exit_orders[("X", "L")]
    engine._deferred_exits.clear()
    engine.sync(BAR_TS, last_price=PRICE)
    assert broker.clear_calls == []
    _fill(ctx, broker, engine)
    engine.sync(BAR_TS + 60_000, last_price=PRICE)
    return broker, engine


def __test_withdrawn_exit_takes_the_attached_stop_with_it__(ctx):
    """An exit cancelled before the fill leaves no stop on the position it opens."""
    broker, engine = _withdraw(ctx)
    assert broker.clear_calls == [broker.entry_calls[0].client_order_id('e')]
    assert _state(ctx, broker) == ATTACHED_STOP_CLEARED
    engine.sync(BAR_TS + 120_000, last_price=PRICE)
    assert len(broker.clear_calls) == 1


def __test_failed_removal_of_the_attached_stop_is_tried_again__(ctx):
    """A removal that did not get through is repeated on the next sync."""
    broker, engine = _withdraw(ctx, raise_on_next_clear=ExchangeConnectionError("link down"))
    assert _state(ctx, broker) == ATTACHED_STOP_SENT
    engine.sync(BAR_TS + 120_000, last_price=PRICE)
    assert len(broker.clear_calls) == 2
    assert _state(ctx, broker) == ATTACHED_STOP_CLEARED


def __test_restarted_bot_keeps_an_attached_stop_whose_exit_it_never_saw__(ctx):
    """A script that placed its exit once, before the restart, did not withdraw it."""
    broker, engine, pos = _engine(ctx)
    _place(pos, loss_ticks=1000.0)
    engine.sync(BAR_TS, last_price=PRICE)
    ctx.set_filled(broker.entry_calls[-1].client_order_id('e'), 1.0)

    restarted, engine, pos = _engine(ctx)
    engine._route_event(_fill_event('buy', 1.0, PRICE, pine_id="L", leg=LegType.ENTRY))
    assert pos.size == 1.0
    engine.sync(BAR_TS + 60_000, last_price=PRICE)
    assert restarted.clear_calls == []
    assert _state(ctx, broker) == ATTACHED_STOP_SENT
