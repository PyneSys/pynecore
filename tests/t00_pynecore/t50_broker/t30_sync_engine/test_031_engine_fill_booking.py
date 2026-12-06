"""
Fill booking: duplicate fill ids, bounded id caches, fee events
"""
from dataclasses import replace

import pytest

from pynecore.core.broker.sync_engine import (
    _SEEN_FILL_IDS_CAP,
    _SETTLED_DEFENSIVE_CLOSE_IDS_CAP,
    _BoundedIdSet,
)
from pynecore.core.broker.models import ExchangePosition, OrderEvent, LegType
from pynecore.core.broker.storage import BrokerStore
from pynecore.types.strategy import JOURNAL_EXPOSURE_RETIRED_EXTRA_KEY

from ._harness import SYMBOL, BAR_TS, MockBroker, _mk_engine, _fill_event, _restart_identity
from ._storage_scenarios import _run_storage_fault_scenario


# === Duplicate-fill idempotency gate ===


def __test_duplicate_fill_id_applied_once__():
    """A redelivered fill carrying an already-applied ``fill_id`` is dropped.

    A broker can deliver the same execution twice (poll+stream race,
    reconnect replay, a cTrader correlated dispatch-response colliding with
    its uncorrelated push copy). The engine drops the second delivery on its
    broker-native ``fill_id`` BEFORE ``record_fill`` runs, so the position is
    not over-applied and the intraday risk counter is not double-counted.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)

    first = _fill_event("buy", qty=1.0, price=50_000.0, pine_id="L",
                        leg=LegType.ENTRY, fill_id="deal-1")
    engine._route_event(first)
    assert pos.size == 1.0
    assert len(pos.open_trades) == 1
    assert pos.risk_intraday_filled_orders == 1

    # Exact redelivery (same fill_id) — dropped, no mutation.
    dup = _fill_event("buy", qty=1.0, price=50_000.0, pine_id="L",
                      leg=LegType.ENTRY, fill_id="deal-1")
    engine._route_event(dup)
    assert pos.size == 1.0
    assert len(pos.open_trades) == 1
    assert pos.risk_intraday_filled_orders == 1


def __test_distinct_fill_ids_same_order_id_both_apply__():
    """Two genuine partials of ONE order (shared ``order.id``) both apply.

    ``order.id`` is per-ORDER and shared across an order's partial fills, so
    it must NOT be the dedupe key. Two slices with distinct broker ``fill_id``
    values but the same ``order.id`` are both legitimate and must both apply —
    a naive order-id seen-set would wrongly drop the second partial.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)

    p1 = _fill_event("buy", qty=1.0, price=50_000.0, pine_id="L",
                     leg=LegType.ENTRY, xchg_id="ord-1", fill_id="deal-1",
                     event_type='partial', filled_qty=1.0, remaining_qty=1.0)
    p2 = _fill_event("buy", qty=1.0, price=50_000.0, pine_id="L",
                     leg=LegType.ENTRY, xchg_id="ord-1", fill_id="deal-2",
                     event_type='partial', filled_qty=2.0, remaining_qty=0.0)
    engine._route_event(p1)
    engine._route_event(p2)
    assert pos.size == 2.0
    assert pos.risk_intraday_filled_orders == 2


def __test_fill_id_none_applies_every_time__():
    """``fill_id=None`` is a gate no-op — fills apply exactly as before.

    Cumulative-only reconcile emissions (no broker-native execution id) and
    the paper-trading simulator leave ``fill_id`` unset; the gate must not
    silently swallow such fills — those paths guarantee single delivery via
    their own persisted ``filled_qty`` cursor, not via this gate.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)

    e1 = _fill_event("buy", qty=1.0, price=50_000.0, pine_id="L",
                     leg=LegType.ENTRY, fill_id=None)
    e2 = _fill_event("buy", qty=1.0, price=50_000.0, pine_id="L",
                     leg=LegType.ENTRY, fill_id=None)
    engine._route_event(e1)
    engine._route_event(e2)
    assert pos.size == 2.0
    assert pos.risk_intraday_filled_orders == 2


def __test_malformed_fill_does_not_burn_id_for_corrected_redelivery__():
    """A malformed fill does not burn its fill_id for a corrected redelivery.

    A first delivery with qty or price <= 0 is ignored by record_fill.

    The gate only remembers a fill it will actually apply (mirrors record_fill's
    qty>0/price>0 gate), so a corrected event carrying the same id still applies.
    """
    b = MockBroker()
    engine, pos = _mk_engine(b)

    # Malformed: zero qty -> record_fill ignores it AND the gate must not
    # remember the id.
    malformed = _fill_event("buy", qty=0.0, price=50_000.0, pine_id="L",
                            leg=LegType.ENTRY, fill_id="deal-1")
    engine._route_event(malformed)
    assert pos.size == 0.0

    # Corrected redelivery with the SAME id -> applied (not dropped).
    corrected = _fill_event("buy", qty=1.0, price=50_000.0, pine_id="L",
                            leg=LegType.ENTRY, fill_id="deal-1")
    engine._route_event(corrected)
    assert pos.size == 1.0


def __test_seen_fill_ids_ring_evicts_oldest_at_cap__():
    """The seen-set is a bounded FIFO ring capped at ``_SEEN_FILL_IDS_CAP``.

    Within the cap a known id is a duplicate; once the cap is exceeded the
    oldest id is evicted and treated as new again — the documented bound.
    Duplicates always arrive close behind the original, so an id thousands of
    fills old can never reappear in practice.
    """
    b = MockBroker()
    engine, _ = _mk_engine(b)

    def _ev(fid: str) -> OrderEvent:
        return _fill_event("buy", qty=1.0, price=1.0, pine_id="L",
                           leg=LegType.ENTRY, fill_id=fid)

    for i in range(_SEEN_FILL_IDS_CAP):
        assert engine._is_duplicate_fill(_ev(f"f{i}")) is False
    # f1 is still in the ring -> duplicate (a True check does not mutate).
    assert engine._is_duplicate_fill(_ev("f1")) is True
    # One past the cap -> evicts the oldest (f0).
    assert engine._is_duplicate_fill(_ev(f"f{_SEEN_FILL_IDS_CAP}")) is False
    # f0 was evicted -> treated as new again.
    assert engine._is_duplicate_fill(_ev("f0")) is False
    # Bounded.
    assert len(engine._seen_fill_ids) == _SEEN_FILL_IDS_CAP


def __test_settled_defensive_close_caches_are_bounded__():
    """The settled-defensive-close identity caches are bounded FIFO rings.

    Re-adding a known id is a no-op (keeps its ring position); exceeding
    the cap evicts the oldest id. Guards the leak fix: a long-lived live
    session must not grow these caches without bound.
    """
    b = MockBroker()
    engine, _ = _mk_engine(b)

    for cache in (engine._settled_defensive_close_pine_ids,
                  engine._settled_defensive_close_order_refs,
                  engine._settled_defensive_close_client_order_ids):
        assert isinstance(cache, _BoundedIdSet)

    ring = _BoundedIdSet(3)
    ring.add("a")
    ring.add("b")
    ring.add("a")  # no-op re-add: "a" keeps its slot as the oldest entry
    ring.add("c")
    assert len(ring) == 3 and "a" in ring
    ring.add("d")  # evicts "a" (oldest), not "b"
    assert len(ring) == 3
    assert "a" not in ring
    assert "b" in ring and "c" in ring and "d" in ring
    assert _SETTLED_DEFENSIVE_CLOSE_IDS_CAP > 0


def __test_a_fee_event_books_only_the_fee_and_its_fill_only_the_rest__(tmp_path):
    """A fee event moves no position and opens no trade; a later fill of its id books the rest.

    The fee of a fill this process has not booked (yet) goes to the open
    trades of its entry; the fill event that follows with the same id and its
    whole fee books only what the fee event did not. A fee event without a
    fill id is not booked. The receipts land with the next book write; a fee
    alone does not make the fill delivered.
    """
    with BrokerStore(tmp_path / "fee.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        engine, pos = _mk_engine(b, store_ctx=ctx)
        engine.reconcile()

        def deliver(event: OrderEvent) -> None:
            engine.on_order_event(event)
            engine.apply_async_events()

        deliver(replace(_fill_event('buy', 1.0, 100.0, pine_id="L", fill_id="f-1"),
                        journal_fill_qty=1.0))
        fee = replace(_fill_event('buy', 1.0, 100.0, pine_id="L", fill_id="f-2"),
                      event_type='fee', fill_qty=None, fill_price=None, fee=0.4)
        deliver(fee)
        deliver(replace(fee, fill_id=None, fee=9.0))
        assert pos.size == 1.0 and len(pos.open_trades) == 1
        assert pos.open_commission == pytest.approx(0.4)
        receipt = ctx.fill_receipt("f-2")
        assert receipt is not None and receipt.fee == pytest.approx(0.4)
        assert not ctx.fill_delivered("f-2")
        deliver(replace(_fill_event('buy', 1.0, 101.0, pine_id="L", fill_id="f-2"),
                        journal_fill_qty=1.0, fee=0.4))
        deliver(fee)
        assert pos.size == 2.0
        assert [trade.commission for trade in pos.open_trades] == pytest.approx([0.4, 0.0])
        assert ctx.fill_delivered("f-2") and ctx.fill_delivered("f-1")
        ctx.close()


def __test_a_fill_without_fee_data_keeps_the_commission_a_fee_event_reported__(tmp_path):
    """A fill event of ``fee`` 0.0 after a fee event of its id carries no commission data.

    The fee event booked 0.4 onto the entry's open trade; the fill that
    follows from a fee-less source books its trade with nothing more and
    reverses nothing, and its receipt keeps the 0.4 total.
    """
    with BrokerStore(tmp_path / "fee-less.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        engine, pos = _mk_engine(b, store_ctx=ctx)
        engine.reconcile()

        def deliver(event: OrderEvent) -> None:
            engine.on_order_event(event)
            engine.apply_async_events()

        deliver(replace(_fill_event('buy', 1.0, 100.0, pine_id="L", fill_id="f-1"),
                        journal_fill_qty=1.0))
        deliver(replace(_fill_event('buy', 1.0, 100.0, pine_id="L", fill_id="f-2"),
                        event_type='fee', fill_qty=None, fill_price=None, fee=0.4))
        deliver(replace(_fill_event('buy', 1.0, 101.0, pine_id="L", fill_id="f-2"),
                        journal_fill_qty=1.0))
        assert pos.size == 2.0
        assert [trade.commission for trade in pos.open_trades] == pytest.approx([0.4, 0.0])
        assert pos.open_commission == pytest.approx(0.4)
        engine.sync(BAR_TS)
        receipt = ctx.fill_receipt("f-2")
        assert receipt is not None and receipt.booked and receipt.fee == pytest.approx(0.4)
        ctx.close()


def _run_late_fee_books(tmp_path, *, entry_fee_on: str, label: str,
                        reverse: bool = False, entry_fee: float = 2.0) -> dict:
    """An entry ``L`` of 2 with a commission of ``entry_fee``, then a close of 1 (or a reversal).

    ``entry_fee_on`` is where the commission is reported: ``'fill'`` on the
    entry fill itself, ``'fee_before'`` on a fee event before the close,
    ``'fee_after'`` on a fee event after it. With ``reverse`` the second fill
    is a short entry ``S`` of 3 with a commission of 3 (reported the same
    way) that closes the long and opens a short of 1.
    """
    with BrokerStore(tmp_path / f"late-fee-{label}.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        engine, pos = _mk_engine(b, store_ctx=ctx)
        engine.reconcile()

        def deliver(event: OrderEvent) -> None:
            engine.on_order_event(event)
            engine.apply_async_events()

        def fee_event(fill: OrderEvent, fee: float) -> OrderEvent:
            return replace(fill, event_type='fee', fill_qty=None, fill_price=None,
                           journal_fill_qty=None, fee=fee)

        on_fill = entry_fee_on == 'fill'
        entry = replace(_fill_event('buy', 2.0, 100.0, pine_id="L", xchg_id="x-L",
                                    fill_id="f-L"), journal_fill_qty=2.0)
        if reverse:
            second = replace(_fill_event('sell', 3.0, 101.0, pine_id="S", xchg_id="x-S",
                                         fill_id="f-S"), journal_fill_qty=3.0)
            second_fee = 3.0
        else:
            second = replace(_fill_event('sell', 1.0, 101.0, pine_id="L", leg=LegType.CLOSE,
                                         xchg_id="x-C", fill_id="f-C"),
                             from_entry="L", journal_fill_qty=1.0)
            second_fee = 0.0
        deliver(replace(entry, fee=entry_fee) if on_fill else entry)
        if entry_fee_on == 'fee_before':
            deliver(fee_event(entry, entry_fee))
        deliver(replace(second, fee=second_fee) if on_fill or not second_fee else second)
        if entry_fee_on == 'fee_after':
            deliver(fee_event(entry, entry_fee))
        if not on_fill and second_fee:
            deliver(fee_event(second, second_fee))
        out = {
            'netprofit': pos.netprofit,
            'open_commission': pos.open_commission,
            'closed': [(t.entry_id, t.size, round(t.commission, 9)) for t in pos.closed_trades],
            'open': [(t.entry_id, t.size, round(t.commission, 9)) for t in pos.open_trades],
            'gross': (round(pos.grossprofit, 9), round(pos.grossloss, 9)),
            'counters': (pos.wintrades, pos.losstrades, pos.eventrades),
        }
        ctx.close()
    return out


@pytest.mark.parametrize('reverse', [False, True], ids=['partial_close', 'reversal'])
def __test_a_fee_ends_the_books_alike_whenever_it_is_reported__(tmp_path, reverse):
    """Where a fill's commission ends does not depend on when it was reported.

    A partial close splits the entry's trade: an entry commission reported
    after the split is shared by the closed piece and the open remainder as
    the on-time commission was. A reversal's commission is shared by the
    closed trade and the new side by quantity; reported later through the fee
    channel it lands the same way.
    """
    runs = {when: _run_late_fee_books(tmp_path, entry_fee_on=when, reverse=reverse,
                                      label=f"{when}-{reverse}")
            for when in ('fill', 'fee_before', 'fee_after')}
    reference = runs['fill']
    if reverse:
        assert reference['closed'] == [("L", 2.0, pytest.approx(2.0 + 2.0))]
        assert reference['open'] == [("S", -1.0, pytest.approx(1.0))]
    else:
        assert reference['closed'] == [("L", 1.0, pytest.approx(1.0))]
        assert reference['open'] == [("L", 1.0, pytest.approx(1.0))]
    for when, run in runs.items():
        assert run['closed'] == reference['closed'], when
        assert run['open'] == reference['open'], when
        assert run['netprofit'] == pytest.approx(reference['netprofit']), when
        assert run['open_commission'] == pytest.approx(reference['open_commission']), when


def __test_a_late_entry_fee_that_turns_a_win_into_a_loss_recounts_the_close__(tmp_path):
    """A late entry fee re-counts the fill that closed the trade, like an on-time fee.

    The close of 1 makes 1 before the entry commission of 4 and loses 1 after
    its half of it: reported after the close, the fee moves the close from the
    wins and the gross profit to the losses and the gross loss.
    """
    runs = {when: _run_late_fee_books(tmp_path, entry_fee_on=when, entry_fee=4.0,
                                      label=f"sign-{when}")
            for when in ('fill', 'fee_before', 'fee_after')}
    reference = runs['fill']
    assert reference['counters'] == (0, 1, 0)
    for when, run in runs.items():
        assert run['counters'] == reference['counters'], when
        assert run['gross'] == pytest.approx(reference['gross']), when
        assert run['netprofit'] == pytest.approx(reference['netprofit']), when
        assert run['closed'] == reference['closed'], when


def __test_a_redelivered_entry_fill_books_its_fee_onto_the_adopted_trade_only__(tmp_path):
    """The fee of a fill the restart holds goes to the entry's adopted open trade, once.

    An earlier process journaled the long's two entry fills and a partial
    close, then died before its engine took them: the restart adopts the
    long 1.5 with no commission. The plugin delivers the three fills again
    with ``journaled_before_restart``. The entry fills' fees are booked onto
    the adopted trade; the close fill's fee belonged to a trade of the dead
    process and is booked nowhere. Delivering the fills, or a fee event of
    them, again books nothing, and the receipts carry the fees.
    """
    with BrokerStore(tmp_path / "fee-restart.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        ctx.upsert_order("coid-L", symbol=SYMBOL, side="buy", qty=2.0, state="confirmed",
                         intent_key="L", pine_entry_id="L", exchange_order_id="x-L",
                         filled_qty=1.5, extras={'kind': 'position'})
        ctx.close()
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        b.position = ExchangePosition(
            symbol=SYMBOL, side='long', size=1.5, entry_price=100.0, unrealized_pnl=0.0,
            liquidation_price=None, leverage=1.0, margin_mode='cross',
        )
        engine, pos = _mk_engine(b, store_ctx=ctx)
        engine.reconcile()
        assert [(t.entry_id, t.size, t.commission) for t in pos.open_trades] == [("L", 1.5, 0.0)]

        def deliver(event: OrderEvent) -> None:
            engine.on_order_event(event)
            engine.apply_async_events()

        fills = [
            replace(_fill_event('buy', 1.0, 100.0, pine_id="L", xchg_id="x-L", fill_id="f-1"),
                    journal_fill_qty=1.0, fee=0.3, journaled_before_restart=True),
            replace(_fill_event('buy', 1.0, 100.0, pine_id="L", xchg_id="x-L", fill_id="f-2"),
                    journal_fill_qty=1.0, fee=0.2, journaled_before_restart=True),
            replace(_fill_event('sell', 0.5, 101.0, pine_id="L", leg=LegType.CLOSE,
                                xchg_id="x-C", fill_id="f-3"),
                    from_entry="L", journal_fill_qty=0.5, fee=0.4,
                    journaled_before_restart=True),
        ]
        for event in fills:
            deliver(event)
        assert pos.size == 1.5 and pos.open_commission == pytest.approx(0.5)
        for event in fills:
            deliver(event)
            deliver(replace(event, event_type='fee', fill_qty=None, fill_price=None,
                            journal_fill_qty=None, journaled_before_restart=False))
        assert pos.size == 1.5 and pos.open_commission == pytest.approx(0.5)
        assert len(pos.closed_trades) == 0 and pos.netprofit == 0.0
        engine.sync(BAR_TS)
        assert [(fill_id, receipt.booked, receipt.fee) for fill_id in ("f-1", "f-2", "f-3")
                if (receipt := ctx.fill_receipt(fill_id)) is not None] == [
            ("f-1", True, 0.3), ("f-2", True, 0.2), ("f-3", True, 0.4)]
        ctx.close()


def _run_adopted_commission_restart(tmp_path, *, receipted: tuple[str, ...],
                                    venue: float, retired: float = 0.0) -> dict:
    """An entry ``L`` of two fills (``f-1`` fee 0.3, ``f-2`` fee 0.2), then a restart.

    The first process journals both fills on the entry's row (2.0 filled) and
    takes the ``receipted`` ones (its engine books them, their receipts land
    with the book write); it dies before taking the others. The plugin nets
    ``retired`` off the row for a close the dead process booked. The restart
    adopts the venue's ``venue`` long, then the plugin delivers every fill
    again (a taken one as it was, any other with ``journaled_before_restart``),
    and the adopted trade is closed at 101.
    """
    out: dict = {}
    with BrokerStore(tmp_path / f"adopt-{'-'.join(receipted)}-{venue}-{retired}.sqlite",
                     plugin_name="testbroker") as store:
        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        engine, pos = _mk_engine(b, store_ctx=ctx)
        engine.reconcile()
        ctx.upsert_order("coid-L", symbol=SYMBOL, side="buy", qty=2.0, state="confirmed",
                         intent_key="L", pine_entry_id="L", exchange_order_id="x-L",
                         filled_qty=2.0, extras={'kind': 'position'})
        fills = [
            replace(_fill_event('buy', 1.0, 100.0, pine_id="L", xchg_id="x-L", fill_id=fill_id),
                    journal_fill_qty=1.0, fee=fee)
            for fill_id, fee in (("f-1", 0.3), ("f-2", 0.2))
        ]
        for event in fills:
            if event.fill_id in receipted:
                engine.on_order_event(event)
                engine.apply_async_events()
        engine.sync(BAR_TS)
        if retired:
            ctx.upsert_order("coid-L", extras={'kind': 'position',
                                               JOURNAL_EXPOSURE_RETIRED_EXTRA_KEY: retired})
        ctx.close()

        ctx = store.open_run(_restart_identity(), script_source="src", script_path="t.py")
        b = MockBroker()
        b.position = ExchangePosition(
            symbol=SYMBOL, side='long', size=venue, entry_price=100.0, unrealized_pnl=0.0,
            liquidation_price=None, leverage=1.0, margin_mode='cross',
        )
        engine, pos = _mk_engine(b, store_ctx=ctx)
        engine.reconcile()
        out['adopted'] = [(t.entry_id, t.size, t.commission) for t in pos.open_trades]
        for event in fills:
            taken = ctx.fill_delivered(event.fill_id or '')
            engine.on_order_event(event if taken
                                  else replace(event, journaled_before_restart=True))
            engine.on_order_event(replace(event, event_type='fee', fill_qty=None,
                                          fill_price=None, journal_fill_qty=None))
            engine.apply_async_events()
        out['open_commission'] = pos.open_commission
        engine.on_order_event(replace(
            _fill_event('sell', venue, 101.0, pine_id="L", leg=LegType.CLOSE, xchg_id="x-C",
                        fill_id="f-C"), from_entry="L", journal_fill_qty=venue))
        engine.apply_async_events()
        out['netprofit'] = pos.netprofit
        out['closed'] = [(t.entry_id, t.size, t.commission) for t in pos.closed_trades]
        ctx.close()
    return out


def __test_a_clean_restart_keeps_the_entry_commission_of_the_adopted_trade__(tmp_path):
    """The adopted trades carry the receipted entry fees, and the closed trades' profit nets them.

    Both entry fills were taken before the restart: the adoption takes the
    two trades they opened back from the stored strategy statistics, each
    with its own fee, a redelivery of the fills or of fee events books
    nothing on top, and the closed trades' net profit is the 2.0 gain less
    the 0.5 entry commission.
    """
    run = _run_adopted_commission_restart(tmp_path, receipted=("f-1", "f-2"), venue=2.0)
    assert run['adopted'] == [("L", 1.0, pytest.approx(0.3)), ("L", 1.0, pytest.approx(0.2))]
    assert run['open_commission'] == pytest.approx(0.5)
    assert run['closed'] == [("L", 1.0, pytest.approx(0.3)), ("L", 1.0, pytest.approx(0.2))]
    assert run['netprofit'] == pytest.approx(2.0 - 0.5)


def __test_a_crash_before_a_receipt_ends_at_the_clean_restart_commission__(tmp_path):
    """A fill the dead process journaled but never took adds its fee on the flagged redelivery.

    The restart restores the receipted ``f-1``'s trade with its 0.3, the
    rest of the venue position is adopted without commission, and the
    flagged ``f-2`` brings its 0.2 to that rest: the same trades and the same
    0.5 as a clean restart, booked once.
    """
    clean = _run_adopted_commission_restart(tmp_path, receipted=("f-1", "f-2"), venue=2.0)
    crashed = _run_adopted_commission_restart(tmp_path, receipted=("f-1",), venue=2.0)
    assert crashed['adopted'] == [("L", 1.0, pytest.approx(0.3)), ("L", 1.0, 0.0)]
    assert crashed['open_commission'] == pytest.approx(clean['open_commission'])
    assert crashed['netprofit'] == pytest.approx(clean['netprofit'])
    assert crashed['closed'] == clean['closed']
    nothing = _run_adopted_commission_restart(tmp_path, receipted=(), venue=2.0)
    assert nothing['adopted'] == [("L", 2.0, 0.0)]
    assert nothing['open_commission'] == pytest.approx(clean['open_commission'])


@pytest.mark.parametrize('retired,venue,adopted', [
    (0.5, 1.5, [("L", 0.5, 0.15), ("L", 1.0, 0.2)]),
    (0.0, 1.0, [("L", 1.0, 0.2)]),
], ids=['netted-by-the-plugin', 'trimmed-by-the-adoption'])
def __test_an_adopted_entry_closed_in_part_keeps_its_share_of_the_commission__(
        tmp_path, retired, venue, adopted):
    """The part of the entry an earlier process closed took its share of the fee with it.

    The fills ``f-1`` (1.0, fee 0.3) and ``f-2`` (1.0, fee 0.2) opened one
    trade each; the adoption holds ``venue`` of them (the plugin netted the
    rest off the row, or the adoption trims a reduction no fill attributes).
    The venue closed FIFO, oldest trade first, as the earlier process would
    have booked it: what stays open is the newest ``venue`` of the restored
    trades, each with the commission of its own part.
    """
    run = _run_adopted_commission_restart(tmp_path, receipted=("f-1", "f-2"), venue=venue,
                                          retired=retired)
    assert run['adopted'] == [(entry, size, pytest.approx(fee)) for entry, size, fee in adopted]
    commission = sum(fee for _entry, _size, fee in adopted)
    assert run['open_commission'] == pytest.approx(commission)
    assert run['netprofit'] == pytest.approx(venue * 1.0 - commission)


def __test_a_fee_reported_without_its_fill_books_like_the_fill_carrying_it__(tmp_path):
    """Fees on fee events end the books where the same fees on the fill events do.

    The hedging scenario (:func:`_run_storage_fault_scenario`) once with the
    commissions of its partial close and its short entry on their fill
    events, once with fee-free fills and the commissions on fee events
    delivered twice, and again after the restart. The net profit, every
    trade's commission, the restarted books and the receipts match: the fee
    event was booked once, where the fill's own fee goes, created no trade
    and moved no position.
    """
    baseline = _run_storage_fault_scenario(tmp_path, None, fees_on_fills=True)
    run = _run_storage_fault_scenario(tmp_path, None)
    assert baseline['raised'] == [] and run['raised'] == []
    assert baseline['first']['netprofit'] == pytest.approx(-0.25)
    assert baseline['first']['commissions'] == ([0.25, 0.0], [0.1])
    for key in ('size', 'avg', 'closed', 'open', 'owed'):
        assert run['first'][key] == baseline['first'][key], key
    assert run['first']['netprofit'] == pytest.approx(baseline['first']['netprofit'])
    assert run['first']['commissions'] == baseline['first']['commissions']
    assert run['second'] == baseline['second']
    assert run['redelivered_size'] == run['restart_size'] == -1.0
