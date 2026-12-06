"""
Fill-time netting of a resting reversal on a hedging account
"""
from dataclasses import replace

import pytest

from pynecore.core.broker.idempotency import (
    KIND_ENTRY,
    build_client_order_id,
    encode_wire_client_order_id,
)
from pynecore.core.broker.models import (
    QuarantineKind,
    ExchangePosition,
    OrderEvent,
    OrderType,
    LegType,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.store_helpers import (
    EXTRAS_KEY_BRACKET_OWN_LEG_ID as _EXTRAS_KEY_BRACKET_OWN_LEG_ID,
    create_close_leg_row as _create_close_leg_row,
    EXTRAS_KEY_NETTING_EXPECTED,
    absorb_netting_fills as _absorb,
    netting_absorbed_row_coid,
)

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _restart_identity,
)
from ._storage_scenarios import _hedge_venue, _NettingHedgeBroker, _netting_leg


def _run_resting_reversal(tmp_path, *, hedging: bool, old: float = 2.0,
                          slices: tuple[float, ...] = (1.0,), old_legs: tuple[float, ...] = (),
                          whole_legs: bool = False, close_fee: float = 0.0,
                          entry_fee: float = 0.0, deliver_close_fills: bool = True,
                          protect: bool = False, label: str = "",
                          fill_ids: bool = True) -> dict:
    """A long ``old``, then a resting short ``S`` (limit) that fills in ``slices``.

    ``old_legs`` splits the long into venue legs, oldest first (one leg of
    ``old`` by default). On a hedging account (``hedging``) the short rests
    as a leg of its own; each fill slice adds to it, the engine nets the two
    sides, and the venue's close fills are delivered back. Without
    ``hedging`` the same fills reach a one-way account's engine: the
    reference books. With ``protect`` both entries carry a stop exit. Without
    ``fill_ids`` the short's and the closes' fills carry no execution id, the
    way a plugin that keeps single delivery by its fill cursor reports them.
    """
    out: dict = {}
    path = tmp_path / f"net-{hedging}-{old}-{slices}-{old_legs}-{whole_legs}-{label}.sqlite"
    with BrokerStore(path, plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = _NettingHedgeBroker(close_fee=close_fee, whole_legs=whole_legs, fill_ids=fill_ids)
        if hedging:
            b.position_port = b
        engine, pos = _mk_engine(b, store_ctx=ctx)
        engine.reconcile()
        ts = BAR_TS

        def deliver(event: OrderEvent) -> None:
            engine.on_order_event(event)
            engine.apply_async_events()

        def bar() -> None:
            nonlocal ts
            ts += 60_000
            for _ in range(3):
                engine.sync(ts)
                while deliver_close_fills and b.close_fills:
                    deliver(b.close_fills.pop(0))

        legs = [_netting_leg(f"7{i}", 'buy', qty, open_time=float(i), entry_id="L")
                for i, qty in enumerate(old_legs or (old,))]
        _hedge_venue(b, legs if hedging else [])
        if not hedging:
            b.position = ExchangePosition(
                symbol=SYMBOL, side='long', size=old, entry_price=100.0, unrealized_pnl=0.0,
                liquidation_price=None, leverage=1.0, margin_mode='cross')
        deliver(replace(_fill_event('buy', old, 100.0, pine_id="L", xchg_id="x-L",
                                    fill_id="f-L"), journal_fill_qty=old))
        if protect:
            pos.exit_orders[("L-X", "L")] = _exit_order("L", -old, "L-X", stop=90.0)
        pos.entry_orders["S"] = _entry_order("S", -sum(slices), limit=101.0)
        if protect:
            pos.exit_orders[("S-X", "S")] = _exit_order("S", sum(slices), "S-X", stop=120.0)
        bar()
        s_key = next(key for key in engine._order_mapping  # type: ignore[attr-defined]
                     if 'S' in str(key) and 'X' not in str(key))
        s_order = engine._order_mapping[s_key][0]  # type: ignore[attr-defined]
        filled = 0.0
        for n, qty in enumerate(slices):
            filled += qty
            if hedging:
                _hedge_venue(b, [*[leg for leg in b.raw_legs if leg.side == 'buy'],
                                 *[leg for leg in b.raw_legs if leg.side == 'sell'],
                                 _netting_leg(f"8{n}", 'sell', qty, open_time=10.0 + n,
                                              entry_id="S")])
            else:
                net = old - filled
                b.position = None if net == 0.0 else ExchangePosition(
                    symbol=SYMBOL, side='long' if net > 0 else 'short', size=abs(net),
                    entry_price=100.0, unrealized_pnl=0.0, liquidation_price=None,
                    leverage=1.0, margin_mode='cross')
            event = replace(
                _fill_event('sell', qty, 101.0, pine_id="S", xchg_id=s_order,
                            fill_id=f"f-S{n}" if fill_ids else None, filled_qty=filled,
                            event_type='filled' if n == len(slices) - 1 else 'partial'),
                journal_fill_qty=qty, fee=entry_fee)
            deliver(event)
            bar()
        bar()
        out['size'] = pos.size
        out['netprofit'] = pos.netprofit
        out['closed'] = [(t.entry_id, t.size, t.exit_price, round(t.commission, 9))
                         for t in pos.closed_trades]
        out['open'] = [(t.entry_id, t.size, round(t.commission, 9)) for t in pos.open_trades]
        out['legs'] = sorted((leg.leg_id, leg.side, leg.qty) for leg in b.raw_legs)
        out['sent_closes'] = list(b.sent_closes)
        out['nettings_live'] = engine._one_way_emulator.netting_in_flight()  # type: ignore[attr-defined]
        out['brackets'] = dict(b.leg_brackets)
        out['ownership'] = sorted(
            (row.intent_key or "", (row.extras or {}).get(_EXTRAS_KEY_BRACKET_OWN_LEG_ID))
            for row in engine._one_way_emulator.iter_bracket_ownerships())  # type: ignore[attr-defined]
        out['guards'] = sorted(
            leg_id for (_symbol, leg_id) in
            engine._one_way_emulator._software_guards)  # type: ignore[attr-defined]
        out['engine'] = engine
        ctx.close()
    return out


def _net_legs(legs: list[tuple[str, str, float]]) -> float:
    return sum(qty if side == 'buy' else -qty for _leg_id, side, qty in legs)


@pytest.mark.parametrize('old,slices', [
    (2.0, (1.0,)), (2.0, (2.0,)), (1.0, (3.0,)), (3.0, (1.0, 1.0)), (1.0, (1.0, 2.0)),
], ids=['smaller', 'equal', 'larger', 'partial-fills', 'partial-flip'])
def __test_a_resting_reversal_fill_nets_the_hedging_account_to_the_one_way_books__(
        tmp_path, old, slices):
    """The hedging account ends one-sided and the books are the one-way account's.

    A long ``old`` and a resting short filled in ``slices``: the one-way
    account's engine closes the long with the fill and opens only what is
    left. The hedging account's engine nets each slice (the long's leg and
    the short's leg close by the quantity the slice closed in the book), and
    those close fills move no book: the size, the closed and open trades and
    the net profit are the one-way run's, and the venue holds the same net
    on one side only.
    """
    one_way = _run_resting_reversal(tmp_path, hedging=False, old=old, slices=slices)
    hedged = _run_resting_reversal(tmp_path, hedging=True, old=old, slices=slices)
    for key in ('size', 'netprofit', 'closed', 'open'):
        assert hedged[key] == one_way[key], key
    net = old - sum(slices)
    assert _net_legs(hedged['legs']) == pytest.approx(net)
    assert len({side for _leg_id, side, _qty in hedged['legs']}) <= 1, hedged['legs']
    assert not hedged['nettings_live']
    assert len(hedged['sent_closes']) == len({coid for coid, _l, _v in hedged['sent_closes']})


@pytest.mark.parametrize('old,slices', [
    (2.0, (1.0,)), (2.0, (2.0,)), (3.0, (1.0, 1.0)), (1.0, (1.0, 2.0)),
], ids=['smaller', 'equal', 'partial-fills', 'partial-flip'])
def __test_a_resting_reversal_fill_without_an_execution_id_is_netted__(tmp_path, old, slices):
    """A fill slice without a ``fill_id`` is netted by its slice id like one with an id."""
    one_way = _run_resting_reversal(tmp_path, hedging=False, old=old, slices=slices,
                                    label="noid")
    hedged = _run_resting_reversal(tmp_path, hedging=True, old=old, slices=slices,
                                   label="noid", fill_ids=False)
    for key in ('size', 'netprofit', 'closed', 'open'):
        assert hedged[key] == one_way[key], key
    assert _net_legs(hedged['legs']) == pytest.approx(old - sum(slices))
    assert len({side for _leg_id, side, _qty in hedged['legs']}) <= 1, hedged['legs']
    assert not hedged['nettings_live']
    assert not hedged['engine'].quarantined


def __test_a_resting_fill_without_any_id_is_netted_by_its_own_content__():
    """A resting fill on a hedging account with no id of its own is netted all the same.

    Nothing of the venue names the slice, so its netting record is keyed by
    the event's content: the bot nets the two sides itself instead of being
    quarantined until an operator nets them on the venue.
    """
    b = _NettingHedgeBroker()
    b.position_port = b
    engine, pos = _mk_engine(b)
    engine.on_order_event(replace(_fill_event('buy', 2.0, 100.0, pine_id="L", xchg_id="x-L",
                                              fill_id="f-L"), journal_fill_qty=2.0))
    engine.apply_async_events()
    event = _fill_event('sell', 1.0, 101.0, pine_id="S", xchg_id="", fill_id=None)
    event = replace(event, order=replace(event.order, order_type=OrderType.LIMIT))

    engine.on_order_event(event)
    engine.apply_async_events()

    assert not engine.quarantined
    assert engine._one_way_emulator.netting_in_flight()  # type: ignore[attr-defined]


def __test_the_netting_closes_book_their_fees_and_no_trade__(tmp_path):
    """Each netting close's commission lands on the closed trade; no trade is added."""
    one_way = _run_resting_reversal(tmp_path, hedging=False, old=2.0, slices=(1.0,),
                                    entry_fee=0.1, label="fee")
    hedged = _run_resting_reversal(tmp_path, hedging=True, old=2.0, slices=(1.0,),
                                   entry_fee=0.1, close_fee=0.05, label="fee")
    assert [t[:3] for t in hedged['closed']] == [t[:3] for t in one_way['closed']]
    assert hedged['open'] == one_way['open']
    assert hedged['closed'][0][3] == pytest.approx(one_way['closed'][0][3] + 2 * 0.05)
    assert hedged['netprofit'] == pytest.approx(one_way['netprofit'] - 2 * 0.05)


def __test_a_netting_closes_several_opposing_legs_oldest_first_in_the_engine__(tmp_path):
    """A hedged netting closes opposing legs oldest first and books like one-way.

    Size, net profit, closed and open trades match the one-way run.
    """
    hedged = _run_resting_reversal(tmp_path, hedging=True, old=3.0, slices=(2.0,),
                                   old_legs=(1.0, 2.0), label="fifo")
    one_way = _run_resting_reversal(tmp_path, hedging=False, old=3.0, slices=(2.0,),
                                    label="fifo")
    assert sorted((leg_id, volume) for _coid, leg_id, volume in hedged['sent_closes']) == [
        ("70", 1), ("71", 1), ("80", 2)]
    assert hedged['legs'] == [("71", "buy", 1.0)]
    for key in ('size', 'netprofit', 'closed', 'open'):
        assert hedged[key] == one_way[key], key


@pytest.mark.parametrize('old,slices,old_legs,net_after', [
    (2.0, (1.0,), (1.0, 1.0), 1.0),
    (3.0, (1.0,), (2.0, 1.0), 1.0),
    (1.0, (2.0,), (), 0.0),
    (2.0, (2.0,), (), 0.0),
], ids=['exact-legs', 'oldest-leg-larger', 'fill-larger', 'equal'])
def __test_a_whole_leg_port_nets_without_ever_holding_more_than_the_books__(
        tmp_path, old, slices, old_legs, net_after):
    """A port that closes only whole legs nets with whole legs; the books follow the venue.

    Where the one-way net needs a partial close the port cannot do, the
    risk-reducing side is widened: the venue ends smaller than the one-way
    net, and the close fill beyond the netted quantity moves the book like
    any close, so the book holds what the venue holds.
    """
    hedged = _run_resting_reversal(tmp_path, hedging=True, old=old, slices=slices,
                                   old_legs=old_legs, whole_legs=True, label="whole")
    assert _net_legs(hedged['legs']) == pytest.approx(net_after)
    assert len({side for _leg_id, side, _qty in hedged['legs']}) <= 1, hedged['legs']
    assert hedged['size'] == pytest.approx(net_after)
    assert abs(net_after) <= abs(old - sum(slices)) + 1e-9
    assert not hedged['nettings_live']


def __test_a_netting_close_fill_is_told_from_other_closes_by_its_close_id__():
    """A close fill is a netting fill only when it can be one of the netting's closes.

    A resting short nets a long leg (the record expects a sell and a buy close
    fill of 1). A strategy close of the long goes out meanwhile on the sell
    side and its fill arrives first: its client order id names it, so the
    netting does not take it. The netting's own fills are the record's by
    their ids, also once the record's wait is over. A fill without a known id
    is taken by its side only where no other close shared that side; where one
    did, it is booked as an ordinary close and the run is quarantined.
    """
    b = _NettingHedgeBroker()
    b.position_port = b
    engine, _pos = _mk_engine(b)
    emulator = engine._one_way_emulator  # type: ignore[attr-defined]
    journal = emulator._close_journal  # type: ignore[attr-defined]
    record = emulator.record_netting(
        entry_coid='S-coid', fill_key='f-S0', symbol=SYMBOL, side='sell', qty=1.0,
        intent_key='S', entry_id='S', fill_grace_s=120.0)
    assert record is not None
    row = journal.get_order(record)
    journal.upsert_order(record, extras={**(row.extras or {}),
                                         EXTRAS_KEY_NETTING_EXPECTED: {'buy': 1.0, 'sell': 1.0}})
    for parent, leg_id, side in ((f"{record}:p1a", '70', 'sell'),
                                 (f"{record}:p1b", '80', 'buy'),
                                 ('cl-L', '70', 'sell')):
        _create_close_leg_row(journal, coid=f"{parent}:{leg_id}", symbol=SYMBOL, side=side,
                              qty=1.0, intent_key='k', pine_entry_id='L',
                              parent_close_coid=parent, leg_id=leg_id, leg_volume=1,
                              leg_pre_volume=1)
    emulator._mark_netting_contention(SYMBOL, 'sell', 'cl-L')  # type: ignore[attr-defined]
    emulator._mark_netting_contention(SYMBOL, 'sell', f"{record}:p1a")  # type: ignore[attr-defined]
    assert emulator.netting_contended_sides(record) == {'sell'}

    def close_fill(side: str, coid: str | None) -> OrderEvent:
        event = _fill_event(side, 1.0, 105.0, pine_id='L', leg=LegType.CLOSE,
                            xchg_id='x', fill_id=f"fc-{coid}")
        return replace(event, order=replace(event.order, client_order_id=coid))

    assert engine._netting_share(close_fill('sell', 'cl-L:70')) == {}  # type: ignore[attr-defined]
    assert engine._netting_share(  # type: ignore[attr-defined]
        close_fill('sell', f"{record}:p1a:70#r1")) == {record: 1.0}
    assert engine._netting_share(close_fill('buy', None)) == {record: 1.0}  # type: ignore[attr-defined]
    assert not engine.quarantined

    journal.close_order(record)
    assert engine._netting_share(  # type: ignore[attr-defined]
        close_fill('buy', f"{record}:p1b:80")) == {record: 1.0}
    assert engine._netting_share(close_fill('buy', None)) == {}  # type: ignore[attr-defined]
    journal.reopen_order(record)

    assert engine._netting_share(close_fill('sell', None)) == {}  # type: ignore[attr-defined]
    assert engine.quarantined
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK


def __test_a_close_in_flight_before_the_netting_record_contends_its_side__():
    """A close sent before the netting record was written contends the record's side.

    An ordinary sell close of the long goes out and stays in flight (its
    close-leg row live); then a resting short fills and its netting record is
    written. The sell fill that comes back without a client order id cannot be
    told from the netting's own sell close: it is booked as an ordinary close
    and the run is quarantined, never silently taken as netting. A finished
    close (its row closed longer than the fill-report grace ago, here a grace
    of zero) or a netting half contends nothing.
    """
    b = _NettingHedgeBroker()
    b.position_port = b
    engine, _pos = _mk_engine(b)
    emulator = engine._one_way_emulator  # type: ignore[attr-defined]
    journal = emulator._close_journal  # type: ignore[attr-defined]
    for parent, leg_id, side in (('cl-L', '70', 'sell'), ('cl-done', '71', 'buy')):
        _create_close_leg_row(journal, coid=f"{parent}:{leg_id}", symbol=SYMBOL, side=side,
                              qty=1.0, intent_key='k', pine_entry_id='L',
                              parent_close_coid=parent, leg_id=leg_id, leg_volume=1,
                              leg_pre_volume=1)
    journal.close_order('cl-done:71')

    record = emulator.record_netting(
        entry_coid='S-coid', fill_key='f-S0', symbol=SYMBOL, side='sell', qty=1.0,
        intent_key='S', entry_id='S', fill_grace_s=0.0)
    assert record is not None
    assert emulator.netting_contended_sides(record) == {'sell'}
    row = journal.get_order(record)
    journal.upsert_order(record, extras={**(row.extras or {}),
                                         EXTRAS_KEY_NETTING_EXPECTED: {'buy': 1.0, 'sell': 1.0}})
    _create_close_leg_row(journal, coid=f"{record}:p1a:70", symbol=SYMBOL, side='sell',
                          qty=1.0, intent_key='k', pine_entry_id='S',
                          parent_close_coid=f"{record}:p1a", leg_id='70', leg_volume=1,
                          leg_pre_volume=1)

    def close_fill(side: str) -> OrderEvent:
        event = _fill_event(side, 1.0, 105.0, pine_id='L', leg=LegType.CLOSE,
                            xchg_id='x', fill_id=f"fc-{side}")
        return replace(event, order=replace(event.order, client_order_id=None))

    assert engine._netting_share(close_fill('buy')) == {record: 1.0}  # type: ignore[attr-defined]
    assert not engine.quarantined
    assert engine._netting_share(close_fill('sell')) == {}  # type: ignore[attr-defined]
    assert engine.quarantined
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK

    other = emulator.record_netting(
        entry_coid='S2-coid', fill_key='f-S1', symbol=SYMBOL, side='sell', qty=1.0,
        intent_key='S2', entry_id='S2', fill_grace_s=0.0)
    assert other is not None
    # The netting half of the first record is in flight, the ordinary close too.
    assert emulator.netting_contended_sides(other) == {'sell'}
    journal.close_order('cl-L:70')
    third = emulator.record_netting(
        entry_coid='S3-coid', fill_key='f-S2', symbol=SYMBOL, side='sell', qty=1.0,
        intent_key='S3', entry_id='S3', fill_grace_s=0.0)
    assert third is not None
    assert emulator.netting_contended_sides(third) == set()


def __test_a_close_settled_before_the_netting_record_contends_its_side_within_the_grace__():
    """A close whose row closed before the netting record still contends the side for the grace.

    An ordinary sell close of the long went out and the position read already
    showed the leg shrink, which closed its close-leg row; its fill report has
    not arrived yet. A resting short then fills and its netting record is
    written. Within the fill-report grace the ordinary close's fill can still
    come, so the record is contended on the sell side: the ordinary fill
    arriving without a client order id is booked as an ordinary close and the
    run is quarantined, never taken as the netting's own sell close.
    """
    b = _NettingHedgeBroker()
    b.position_port = b
    engine, _pos = _mk_engine(b)
    emulator = engine._one_way_emulator  # type: ignore[attr-defined]
    journal = emulator._close_journal  # type: ignore[attr-defined]
    _create_close_leg_row(journal, coid="cl-L:70", symbol=SYMBOL, side='sell',
                          qty=1.0, intent_key='k', pine_entry_id='L',
                          parent_close_coid='cl-L', leg_id='70', leg_volume=1,
                          leg_pre_volume=1)
    journal.close_order('cl-L:70')

    record = emulator.record_netting(
        entry_coid='S-coid', fill_key='f-S0', symbol=SYMBOL, side='sell', qty=1.0,
        intent_key='S', entry_id='S', fill_grace_s=120.0)
    assert record is not None
    assert emulator.netting_contended_sides(record) == {'sell'}
    row = journal.get_order(record)
    journal.upsert_order(record, extras={**(row.extras or {}),
                                         EXTRAS_KEY_NETTING_EXPECTED: {'buy': 1.0, 'sell': 1.0}})

    event = _fill_event('sell', 1.0, 105.0, pine_id='L', leg=LegType.CLOSE, xchg_id='x',
                        fill_id='fc-sell')
    event = replace(event, order=replace(event.order, client_order_id=None))
    assert engine._netting_share(event) == {}  # type: ignore[attr-defined]
    assert engine.quarantined
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK


@pytest.mark.parametrize('reference', ['entry_row', 'minted', 'minted_wire'])
def __test_a_close_fill_naming_an_entry_is_never_taken_as_netting__(reference):
    """A close fill under an entry's client order id moves the book as an ordinary close.

    The Capital.com shape: a close the plugin cannot attribute to a leg close
    of the run (a manual close of the entry's position) comes back under the
    entry's own client order id. A netting record expecting a sell close fill
    is open, and nothing contends its side. The id names an order of the run
    that is no close-leg row: an entry row of the journal, or, on a run whose
    entries have no row there, an id the run minted (canonical or wire form):
    the fill is no netting fill and the run is not quarantined. A fill under a
    foreign id is still taken by its side.
    """
    b = _NettingHedgeBroker()
    b.position_port = b
    engine, _pos = _mk_engine(b)
    emulator = engine._one_way_emulator  # type: ignore[attr-defined]
    journal = emulator._close_journal  # type: ignore[attr-defined]
    record = emulator.record_netting(
        entry_coid='S-coid', fill_key='f-S0', symbol=SYMBOL, side='sell', qty=1.0,
        intent_key='S', entry_id='S', fill_grace_s=120.0)
    assert record is not None
    row = journal.get_order(record)
    journal.upsert_order(record, extras={**(row.extras or {}),
                                         EXTRAS_KEY_NETTING_EXPECTED: {'buy': 1.0, 'sell': 1.0}})
    entry_coid = build_client_order_id(run_tag=RUN_TAG, pine_id='L', bar_ts_ms=BAR_TS,
                                       kind=KIND_ENTRY)
    if reference == 'entry_row':
        entry_coid = 'L-entry-row'
        journal.upsert_order(entry_coid, symbol=SYMBOL, side='buy', qty=1.0,
                             state='confirmed', pine_entry_id='L')
    elif reference == 'minted_wire':
        entry_coid = encode_wire_client_order_id(entry_coid, 20)

    def close_fill(coid: str) -> OrderEvent:
        event = _fill_event('sell', 1.0, 105.0, pine_id='L', leg=LegType.CLOSE,
                            xchg_id='x', fill_id=f"fc-{coid}")
        return replace(event, order=replace(event.order, client_order_id=coid))

    assert engine._netting_share(close_fill(entry_coid)) == {}  # type: ignore[attr-defined]
    assert not engine.quarantined
    assert engine._netting_share(close_fill('manual-42')) == {record: 1.0}  # type: ignore[attr-defined]


def __test_a_netting_close_fill_keeps_its_identity_across_a_restart__(tmp_path):
    """A netting close fill that names its close is the record's after a restart too.

    The first process wrote the record and its two halves, took the sell
    half's fill as netting and then closed the record and every row (its wait
    ran out without the buy fill). A restart moves only live rows, so the
    restarted process finds none of them by its own lookups. The buy half's
    fill arriving then still names the netting's close: it is the record's,
    the count continues from the one the first process left (in a closed row
    of the new process), and nothing more is expected afterwards.
    """
    b = _NettingHedgeBroker()
    b.position_port = b
    with BrokerStore(tmp_path / "netting-restart.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        engine, _pos = _mk_engine(b, store_ctx=ctx)
        emulator = engine._one_way_emulator  # type: ignore[attr-defined]
        record = emulator.record_netting(
            entry_coid='S-coid', fill_key='f-S0', symbol=SYMBOL, side='sell', qty=1.0,
            intent_key='S', entry_id='S', fill_grace_s=120.0)
        assert record is not None
        row = ctx.get_order(record)
        assert row is not None
        ctx.upsert_order(record, extras={**(row.extras or {}),
                                         EXTRAS_KEY_NETTING_EXPECTED: {'buy': 1.0, 'sell': 1.0}})
        legs = ((f"{record}:p1a", '70', 'sell'), (f"{record}:p1b", '80', 'buy'))
        for parent, leg_id, side in legs:
            _create_close_leg_row(ctx, coid=f"{parent}:{leg_id}", symbol=SYMBOL, side=side,
                                  qty=1.0, intent_key='k', pine_entry_id='L',
                                  parent_close_coid=parent, leg_id=leg_id, leg_volume=1,
                                  leg_pre_volume=1)
        _absorb(ctx, {record: {'sell': 1.0}})
        for coid in (record, netting_absorbed_row_coid(record),
                     *(f"{parent}:{leg_id}" for parent, leg_id, _side in legs)):
            ctx.close_order(coid)
        ctx.close()

        ctx2 = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        engine2, _pos2 = _mk_engine(b, store_ctx=ctx2)
        assert ctx2.get_order(record) is None
        emulator2 = engine2._one_way_emulator  # type: ignore[attr-defined]

        def close_fill(side: str, coid: str) -> OrderEvent:
            event = _fill_event(side, 1.0, 105.0, pine_id='L', leg=LegType.CLOSE,
                                xchg_id='x', fill_id=f"fc-{coid}")
            return replace(event, order=replace(event.order, client_order_id=coid))

        assert emulator2.netting_close_owner(f"{record}:p1b:80") == (True, record)
        assert engine2._netting_share(  # type: ignore[attr-defined]
            close_fill('buy', f"{record}:p1b:80")) == {record: 1.0}
        assert engine2._netting_share(  # type: ignore[attr-defined]
            close_fill('sell', f"{record}:p1a:70")) == {}
        _absorb(ctx2, {record: {'buy': 1.0}})
        assert emulator2.netting_expectation_of(record) == {'buy': 0.0, 'sell': 0.0}
        counted = ctx2.get_order(netting_absorbed_row_coid(record))
        assert counted is not None and counted.closed_ts_ms is not None
        assert not engine2.quarantined
        ctx2.close()


def __test_a_replayed_fill_does_not_recreate_a_closed_netting_record__(tmp_path):
    """A netting record an earlier process closed is the slice's pass, after a restart too.

    The first process wrote the netting record of a fill slice and closed it
    (its netting done) while the fill's receipt was never written. The fill
    is delivered again after the restart: the record of the same fill id is
    found in the earlier process instance, so no live record is written again
    (nothing would net the two sides a second time).
    """
    b = _NettingHedgeBroker()
    b.position_port = b
    with BrokerStore(tmp_path / "netting-replay.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        engine, _pos = _mk_engine(b, store_ctx=ctx)
        record = engine._one_way_emulator.record_netting(  # type: ignore[attr-defined]
            entry_coid='S-coid', fill_key='f-S0', symbol=SYMBOL, side='sell', qty=1.0,
            intent_key='S', entry_id='S', fill_grace_s=120.0)
        assert record is not None
        ctx.close_order(record)
        ctx.close()

        ctx2 = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        engine2, _pos2 = _mk_engine(b, store_ctx=ctx2)
        emulator2 = engine2._one_way_emulator  # type: ignore[attr-defined]
        assert ctx2.get_order(record) is None
        assert emulator2.record_netting(
            entry_coid='S-coid', fill_key='f-S0', symbol=SYMBOL, side='sell', qty=1.0,
            intent_key='S', entry_id='S', fill_grace_s=120.0) is None
        assert ctx2.get_order(record) is None
        assert emulator2.netting_expectations() == []
        ctx2.close()


def __test_a_netting_hands_the_protection_to_the_surviving_leg__(tmp_path):
    """No protection is left on a netted-away leg; the surviving exposure stays protected."""
    hedged = _run_resting_reversal(tmp_path, hedging=True, old=1.0, slices=(2.0,),
                                   protect=True, label="protect")
    assert hedged['legs'] == [("80", "sell", 1.0)]
    assert hedged['size'] == -1.0
    owners = hedged['ownership']
    assert all(leg_id == "80" for _key, leg_id in owners), owners
    assert any(leg_id == "80" for _key, leg_id in owners), "the short's leg is protected"
    assert "70" not in hedged['guards'] and "80" not in hedged['guards'], hedged['guards']
    assert hedged['brackets'].get("80") == (None, 120.0, None)
