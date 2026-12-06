"""
Defensive close markers: fan-out settlement, grace, startup replay
"""
import logging
from dataclasses import replace
import time as _time

from pynecore.core.broker.position import BrokerPosition
from pynecore.core.broker.sync_engine import OrderSyncEngine, DEFENSIVE_CLOSE_RESOLUTION_GRACE_S
from pynecore.core.broker.models import (
    BracketAttachRejectContext,
    QuarantineKind,
    CloseIntent,
    ExchangeOrder,
    ExchangePosition,
    OrderEvent,
    OrderStatus,
    OrderType,
    LegType,
    PendingDefensiveClose,
)
from pynecore.core.broker.storage import BrokerStore
from pynecore.core.broker.run_identity import RunIdentity
from pynecore.core.broker.one_way_emulator import CloseFanResult

from ._harness import (
    SYMBOL,
    RUN_TAG,
    BAR_TS,
    MockBroker,
    _entry_order,
    _exit_order,
    _mk_engine,
    _fill_event,
    _bracket_reject_error,
)


def __test_emulated_leg_close_fill_settles_the_defensive_close_marker__():
    """A per-leg composed coid FILL must settle the marker, not starve it.

    The one-way emulator fans a defensive close across hedge legs under
    composed ids (``{parent_coid}:{leg_id}``; Bybit's wire charset maps
    the colon to an underscore), with no ``pine_id`` on the resulting
    fill. The marker stores the PARENT coid — an exact-match-only lookup
    never recognises the leg fill, the marker starves, and the
    stale-pending grace halts a run whose close DID fill (measured on
    the Bybit demo lane, 2026-08-16, cycle 25).
    """

    for wire_sep in (':', '_'):
        b = MockBroker()
        engine, pos = _mk_engine(b)
        pos.record_fill(_fill_event('buy', 1.0, 50_000.0, pine_id="Long",
                                    xchg_id="seed-Long"))
        engine._pending_defensive_close['Long'] = PendingDefensiveClose(
            entry_id='Long',
            close_intent_key='__pyne_defensive_close__coid-1',
            close_order_ref=None,
            pending_since=_time.time(),
            reject_context=BracketAttachRejectContext(
                intent_key='Bracket\0Long', position_coid='coid-1',
                position_side='buy', qty=1.0, symbol=SYMBOL,
            ),
            close_client_order_id='CLOSE-COID-1',
        )
        fill = _fill_event('sell', 1.0, 50_000.0, pine_id="",
                           leg=LegType.CLOSE, xchg_id="xchg-leg",
                           fill_id=f"leg-{wire_sep}")
        fill = replace(
            fill,
            pine_id=None,
            order=replace(fill.order,
                          client_order_id=f'CLOSE-COID-1{wire_sep}1'),
        )
        engine._route_event(fill)  # type: ignore[attr-defined]
        assert 'Long' not in engine._pending_defensive_close, \
            f"leg fill with separator {wire_sep!r} did not settle the marker"


def __test_close_leg_fill_naming_the_close_as_from_entry_settles_the_marker__():
    """A one-way close-leg fill names its close in ``from_entry`` only.

    Measured live (ctrader cycle 254, 2026-10-12): the defensive close's hedge
    leg filled at once, but its fill carried no ``pine_id`` and no coid — just
    ``from_entry`` set to the close's synthetic id — so the marker stayed
    armed until the stale-grace snapshot settle.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.record_fill(_fill_event('buy', 1.0, 50_000.0, pine_id="Long",
                                xchg_id="seed-Long"))
    engine._pending_defensive_close['Long'] = PendingDefensiveClose(  # noqa
        entry_id='Long',
        close_intent_key='__pyne_defensive_close__coid-1',
        close_order_ref=None,
        pending_since=_time.time(),
        reject_context=BracketAttachRejectContext(
            intent_key='Bracket\0Long', position_coid='coid-1',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
        close_client_order_id='CLOSE-COID-1',
    )
    fill = _fill_event('sell', 1.0, 50_000.0, pine_id="",
                       leg=LegType.CLOSE, xchg_id="xchg-leg", fill_id="leg-1")
    fill = replace(fill, pine_id=None,
                   from_entry='__pyne_defensive_close__coid-1')

    engine._route_event(fill)  # noqa

    assert 'Long' not in engine._pending_defensive_close  # noqa
    assert pos.size == 0.0


def __test_a_foreign_coid_fill_does_not_settle_the_marker__():
    """Only the marker's own coid (exact or leg-composed) may settle it."""

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    engine._pending_defensive_close['Long'] = PendingDefensiveClose(
        entry_id='Long',
        close_intent_key='__pyne_defensive_close__coid-1',
        close_order_ref=None,
        pending_since=_time.time(),
        reject_context=BracketAttachRejectContext(
            intent_key='Bracket\0Long', position_coid='coid-1',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
        close_client_order_id='CLOSE-COID-1',
    )
    for foreign in ('CLOSE-COID-1X', 'CLOSE-COID-2_1', 'CLOSE-COID-'):
        fill = _fill_event('sell', 1.0, 50_000.0, pine_id="",
                           leg=LegType.CLOSE, xchg_id="xchg-leg",
                           fill_id=f"f-{foreign}")
        fill = replace(
            fill,
            pine_id=None,
            order=replace(fill.order, client_order_id=foreign),
        )
        engine._route_event(fill)  # type: ignore[attr-defined]
    assert 'Long' in engine._pending_defensive_close


def _mk_fanned_defensive_close_engine(expected_close_qty: float | None,
                                      with_fifo: bool = True):
    """Engine holding a long 2.0 with a (possibly fanned) close marker.

    ``with_fifo=False`` reproduces the adopted-position state (size
    without ``open_trades``) that routes close FILLs through the no-FIFO
    branch of ``_route_event``.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    if with_fifo:
        pos.record_fill(_fill_event('buy', 2.0, 50_000.0, pine_id="Long",
                                    xchg_id="seed-Long"))
    else:
        pos.size = 2.0
    engine._pending_defensive_close['Long'] = PendingDefensiveClose(
        entry_id='Long',
        close_intent_key='__pyne_defensive_close__coid-1',
        close_order_ref=None,
        pending_since=_time.time(),
        reject_context=BracketAttachRejectContext(
            intent_key='Bracket\0Long', position_coid='coid-1',
            position_side='buy', qty=2.0, symbol=SYMBOL,
        ),
        close_client_order_id='CLOSE-COID-1',
        expected_close_qty=expected_close_qty,
    )
    return engine, pos


def _leg_close_fill(leg: int, qty: float):
    """A per-leg defensive-close FILL under a composed child coid."""
    fill = _fill_event('sell', qty, 50_000.0, pine_id="",
                       leg=LegType.CLOSE, xchg_id=f"xchg-leg-{leg}",
                       fill_id=f"leg-fill-{leg}")
    return replace(
        fill,
        pine_id=None,
        order=replace(fill.order, client_order_id=f'CLOSE-COID-1:{leg}'),
    )


def __test_fanned_defensive_close_survives_its_first_leg_fill__():
    """One leg of a fanned close must not settle the whole close.

    The one-way emulator fans a defensive close across several hedge
    legs, each its own broker order with its own terminal event. Retiring
    the marker on the first child would leave a sibling that is still
    working (or later rejected) without any must-settle record — the
    unprotected remainder of the position would then stay open silently.
    """
    engine, _pos = _mk_fanned_defensive_close_engine(2.0)

    engine._route_event(_leg_close_fill(1, 1.0))  # type: ignore[attr-defined]
    marker = engine._pending_defensive_close.get('Long')
    assert marker is not None, "first leg fill retired the whole close"
    assert marker.applied_close_qty == 1.0
    # The shared parent identities must stay out of the settled cache —
    # they are carried by every child, so caching them would make the
    # next leg's FILL look like a replay and drop its quantity.
    assert ('__pyne_defensive_close__coid-1'
            not in engine._settled_defensive_close_pine_ids)

    engine._route_event(_leg_close_fill(2, 1.0))  # type: ignore[attr-defined]
    assert 'Long' not in engine._pending_defensive_close, \
        "the completing leg did not settle the close"


def __test_fanned_defensive_close_leg_reject_after_a_filled_leg_queues_a_retry__():
    """A sibling leg rejected after another filled queues the close again.

    The rejected leg leaves part of the position open and unprotected: the
    marker is dropped, the close is queued for the next reconcile and new
    entries are blocked under the entry's defensive-close cause.
    """
    engine, _pos = _mk_fanned_defensive_close_engine(2.0)
    engine._route_event(_leg_close_fill(1, 1.0))  # type: ignore[attr-defined]

    reject = replace(
        _leg_close_fill(2, 1.0), event_type='rejected', fill_qty=0.0,
        fill_price=0.0, fill_id="leg-reject-2",
    )
    engine._route_event(reject)  # type: ignore[attr-defined]

    assert 'Long' not in engine._pending_defensive_close
    assert 'coid-1' in engine._defensive_close_retries  # type: ignore[attr-defined]
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert 'defensive_close:Long' in engine._entry_block_causes  # type: ignore[attr-defined]


def __test_single_order_defensive_close_still_settles_on_its_fill__():
    """Without a fan-out the one terminal FILL settles the marker."""
    engine, _pos = _mk_fanned_defensive_close_engine(None)

    engine._route_event(_leg_close_fill(1, 2.0))  # type: ignore[attr-defined]

    assert 'Long' not in engine._pending_defensive_close


def __test_fanned_close_leg_without_qty_neither_settles_nor_over_reduces__():
    """A quantity-less leg terminal must not stand in for the whole fan.

    On the no-FIFO (adopted position) path a terminal ``filled`` without
    per-segment qty falls back to the marker's recorded close qty. For a
    fanned close that qty covers ALL legs: applying it on the first
    child would over-reduce the in-memory position by the siblings'
    share, and settling the marker on it would drop must-settle
    protection while those siblings are still working.
    """
    engine, pos = _mk_fanned_defensive_close_engine(2.0, with_fifo=False)

    blank = replace(_leg_close_fill(1, 1.0), fill_qty=0.0, fill_price=0.0)
    engine._route_event(blank)  # type: ignore[attr-defined]

    marker = engine._pending_defensive_close.get('Long')
    assert marker is not None, "a qty-less leg fill settled the whole fan"
    assert marker.applied_close_qty == 0.0
    assert pos.size == 2.0, "the fan's parent close qty was applied on one leg"


def __test_fanned_close_completes_across_partial_and_terminal_slices__():
    """Partial slices count toward the fan's applied total.

    A leg that fills in several segments reports only its remainder on
    the terminal ``filled`` event. Without crediting the ``partial``
    slices the cumulative total could never reach ``expected_close_qty``,
    so a fully completed close would stay armed until stale-grace.
    """
    engine, _pos = _mk_fanned_defensive_close_engine(2.0)

    engine._route_event(replace(  # type: ignore[attr-defined]
        _leg_close_fill(1, 0.6), event_type='partial',
        fill_id='leg-partial-1',
    ))
    engine._route_event(replace(  # type: ignore[attr-defined]
        _leg_close_fill(1, 0.4), fill_id='leg-fill-1b',
    ))

    marker = engine._pending_defensive_close.get('Long')
    assert marker is not None, "leg 1 settled the whole fan"
    assert marker.applied_close_qty == 1.0

    engine._route_event(_leg_close_fill(2, 1.0))  # type: ignore[attr-defined]
    assert 'Long' not in engine._pending_defensive_close, \
        "the completing leg did not settle the close"


def _parent_entry_fill():
    """The parent ENTRY fill of the defensive close, carrying its COID."""
    fill = _fill_event('buy', 2.0, 50_000.0, pine_id='Long',
                       xchg_id='xchg-parent', fill_id='parent-fill')
    return replace(fill, order=replace(fill.order, client_order_id='coid-1'))


def __test_incomplete_fan_leg_keeps_the_parent_entry_fill_alive__():
    """A mid-fan leg must not neutralise the whole parent ENTRY fill.

    The neutralisation cache is identity-keyed, so it drops the parent's
    ENTRY fill WHOLE. Seeding it on the first leg of a two-leg fan would
    discard a legitimate fill while the sibling's share is still open at
    the broker — the engine would run flat against a live position. The
    leg's quantity is deferred instead and drained onto the parent fill
    when it arrives.
    """
    engine, pos = _mk_fanned_defensive_close_engine(2.0, with_fifo=False)
    pos.size = 0.0  # the parent ENTRY fill has not routed yet

    engine._route_event(_leg_close_fill(1, 1.0))  # type: ignore[attr-defined]
    marker = engine._pending_defensive_close.get('Long')
    assert marker is not None, "one leg settled the whole fan"
    assert 'coid-1' not in engine._neutralised_parent_entry_coids, \
        "an incomplete fan neutralised the parent entry"
    assert marker.unapplied_partial_qty == 1.0
    assert marker.applied_close_qty == 1.0

    # The delayed parent fill is applied, then reduced by the leg that
    # already closed part of it: broker holds 1.0, so must the engine.
    engine._route_event(_parent_entry_fill())  # type: ignore[attr-defined]
    assert pos.size == 1.0

    engine._route_event(_leg_close_fill(2, 1.0))  # type: ignore[attr-defined]
    assert pos.size == 0.0
    assert 'Long' not in engine._pending_defensive_close, \
        "the completing leg did not settle the close"


def __test_completing_fan_leg_neutralises_the_parent_entry_fill__():
    """Once the fan is whole the late parent fill must still be dropped.

    The neutralisation contract is unchanged for a COMPLETE fan: every
    leg landed, so the broker is flat and a delayed parent ENTRY fill
    would open a phantom trade.
    """
    engine, pos = _mk_fanned_defensive_close_engine(2.0, with_fifo=False)
    pos.size = 0.0

    engine._route_event(_leg_close_fill(1, 1.0))  # type: ignore[attr-defined]
    engine._route_event(_leg_close_fill(2, 1.0))  # type: ignore[attr-defined]
    assert 'Long' not in engine._pending_defensive_close
    assert 'coid-1' in engine._neutralised_parent_entry_coids

    engine._route_event(_parent_entry_fill())  # type: ignore[attr-defined]
    assert pos.size == 0.0, "a late parent fill opened a phantom position"


def __test_fan_expected_qty_is_recorded_in_pine_units__():
    """The fan's target must be comparable with the fills that come back.

    ``CloseFanResult.legs`` carries BROKER-grid volumes (centi-units on a
    cTrader-like venue, lot-step counts on Capital.com) while
    ``applied_close_qty`` accumulates Pine-unit fill quantities. Recording
    the summed leg volumes would leave a fully filled fan permanently
    short of its target — armed until stale-grace, blocking cleanup and
    risking a false manual-intervention halt.
    """

    engine, _pos = _mk_fanned_defensive_close_engine(None)
    intent = CloseIntent(pine_id='__pyne_defensive_close__coid-1',
                         symbol=SYMBOL, side='sell', qty=2.0)
    # A 2-unit close on a centi-unit grid: legs report 100+100, the fills
    # will report 1.0+1.0.
    fan = CloseFanResult(legs=(("1", 100), ("2", 100)), dispatched_qty=2.0,
                         shortfall=0.0, skipped=False)
    engine._record_defensive_close_fan(intent, fan)  # type: ignore[attr-defined]
    assert engine._pending_defensive_close['Long'].expected_close_qty == 2.0

    engine._route_event(_leg_close_fill(1, 1.0))  # type: ignore[attr-defined]
    assert 'Long' in engine._pending_defensive_close, \
        "the first leg settled the fan"
    engine._route_event(_leg_close_fill(2, 1.0))  # type: ignore[attr-defined]
    assert 'Long' not in engine._pending_defensive_close, \
        "Pine-unit fills never reached a broker-grid expected quantity"


def __test_deferred_fan_qty_is_applied_across_parent_entry_slices__():
    """A sliced parent ENTRY fill must not over-apply the deferred close.

    The delayed parent entry can arrive in partials. Draining the whole
    deferred close quantity against the FIRST slice would push
    ``_position.size`` past zero into a phantom opposite-side position,
    empty ``open_trades``, and discard the excess — the later slices then
    rebuild ``open_trades`` to a total that no longer matches ``size``.
    Only the currently available parent-side exposure may be applied; the
    rest stays deferred for the next slice.
    """
    engine, pos = _mk_fanned_defensive_close_engine(2.0, with_fifo=False)
    pos.size = 0.0  # the parent ENTRY fill has not routed yet

    engine._route_event(_leg_close_fill(1, 1.0))  # type: ignore[attr-defined]
    marker = engine._pending_defensive_close['Long']
    assert marker.unapplied_partial_qty == 1.0

    # First parent slice: only 0.5 of the deferred 1.0 can be applied.
    slice_1 = _fill_event('buy', 0.5, 50_000.0, pine_id='Long',
                          xchg_id='xchg-parent', fill_id='parent-slice-1',
                          event_type='partial', remaining_qty=1.5)
    slice_1 = replace(
        slice_1, order=replace(slice_1.order, client_order_id='coid-1'),
    )
    engine._route_event(slice_1)  # type: ignore[attr-defined]
    assert pos.size == 0.0, "the drain pushed the position past flat"
    assert not pos.open_trades, "a phantom trade survived the drain"
    marker = engine._pending_defensive_close['Long']
    assert marker.unapplied_partial_qty == 0.5, \
        "the un-appliable remainder was discarded instead of deferred"

    # Second parent slice completes the entry; the deferred remainder is
    # applied against it, so the engine matches the 1.0 the broker holds.
    slice_2 = _fill_event('buy', 1.5, 50_000.0, pine_id='Long',
                          xchg_id='xchg-parent', fill_id='parent-slice-2')
    slice_2 = replace(
        slice_2, order=replace(slice_2.order, client_order_id='coid-1'),
    )
    engine._route_event(slice_2)  # type: ignore[attr-defined]
    assert pos.size == 1.0
    assert sum(t.size for t in pos.open_trades) == 1.0, \
        "open_trades diverged from position.size across the slices"
    assert engine._pending_defensive_close['Long'].unapplied_partial_qty == 0.0

    engine._route_event(_leg_close_fill(2, 1.0))  # type: ignore[attr-defined]
    assert pos.size == 0.0
    assert 'Long' not in engine._pending_defensive_close


def __test_fan_settles_when_grid_snapped_fills_undershoot_the_plan__():
    """A floor-style volume grid makes the fills total less than the plan.

    ``dispatched_qty`` is the PINE-unit close plan, but the broker
    executes it snapped to its integer volume grid: a floor-style
    quantizer drops the sub-grid remainder, so the fills legitimately
    total slightly LESS than the plan. Comparing quantities alone would
    keep a fully filled fan armed until the stale grace, blocking cleanup
    and risking a false manual-intervention halt. The dispatched leg
    COUNT settles it.
    """

    engine, _pos = _mk_fanned_defensive_close_engine(None)
    intent = CloseIntent(pine_id='__pyne_defensive_close__coid-1',
                         symbol=SYMBOL, side='sell', qty=2.0)
    # Plan slices 0.504 + 0.505; a floor x100 grid dispatches 50 + 50,
    # so the fills come back as 0.50 + 0.50 == 1.00, never 1.009.
    fan = CloseFanResult(legs=(("1", 50), ("2", 50)), dispatched_qty=1.009,
                         shortfall=0.0, skipped=False)
    engine._record_defensive_close_fan(intent, fan)  # type: ignore[attr-defined]
    marker = engine._pending_defensive_close['Long']
    assert marker.expected_close_qty == 1.009
    assert marker.expected_leg_count == 2

    engine._route_event(_leg_close_fill(1, 0.5))  # type: ignore[attr-defined]
    assert 'Long' in engine._pending_defensive_close, \
        "the first leg settled the fan"
    engine._route_event(_leg_close_fill(2, 0.5))  # type: ignore[attr-defined]
    assert 'Long' not in engine._pending_defensive_close, \
        "a fully filled fan stayed armed on the sub-grid remainder"


def __test_a_qty_less_fan_leg_does_not_complete_the_leg_count__():
    """Only legs that BOOKED quantity may count toward the fan's legs.

    A terminal leg event that applied nothing says nothing about the
    outstanding sibling quantity — counting it would settle a short fan.
    """
    engine, pos = _mk_fanned_defensive_close_engine(2.0)
    engine._pending_defensive_close['Long'] = replace(
        engine._pending_defensive_close['Long'], expected_leg_count=2,
    )

    engine._route_event(_leg_close_fill(1, 1.0))  # type: ignore[attr-defined]
    assert 'Long' in engine._pending_defensive_close
    zero_leg = replace(_leg_close_fill(2, 1.0), fill_qty=0.0, fill_price=0.0)
    engine._route_event(zero_leg)  # type: ignore[attr-defined]
    assert 'Long' in engine._pending_defensive_close, \
        "a leg that booked nothing completed the fan's leg count"
    assert pos.size == 1.0


def __test_a_dropped_price_less_slice_disarms_the_fan_leg_count__():
    """An unbookable slice must not be papered over by the leg count.

    ``record_fill`` discards a slice whose ``fill_price`` is missing even
    though the broker really executed it, so the local view is short of
    the real execution. Every leg can still report terminally afterwards
    — if the leg count settled the fan on that, the marker would retire
    with the dropped quantity left as phantom exposure. The drop is
    recorded and disarms the leg-count signal, so the quantity check
    keeps the marker armed for the stale grace / next reconcile.
    """
    engine, pos = _mk_fanned_defensive_close_engine(2.0)
    engine._pending_defensive_close['Long'] = replace(
        engine._pending_defensive_close['Long'], expected_leg_count=2,
    )

    # Leg 1 reports 0.5 without a fill price: nothing may be booked.
    price_less = replace(
        _leg_close_fill(1, 0.5), event_type='partial', fill_price=0.0,
        fill_id='leg-partial-1',
    )
    engine._route_event(price_less)  # type: ignore[attr-defined]
    marker = engine._pending_defensive_close['Long']
    assert marker.applied_close_qty == 0.0, "a price-less slice was booked"
    assert marker.dropped_close_qty == 0.5
    assert pos.size == 2.0

    # Both legs now report terminally with valid prices: 0.5 + 1.0 = 1.5
    # applied against a 2.0 fan, but two of two legs booked quantity.
    engine._route_event(  # type: ignore[attr-defined]
        replace(_leg_close_fill(1, 0.5), fill_id='leg-fill-1b'),
    )
    engine._route_event(_leg_close_fill(2, 1.0))  # type: ignore[attr-defined]

    assert 'Long' in engine._pending_defensive_close, \
        "the leg count settled a fan with an unbooked slice"
    assert engine._pending_defensive_close['Long'].applied_close_qty == 1.5


def __test_a_corrected_redelivery_discharges_the_dropped_slice__():
    """A price-less slice redelivered with a price must re-arm the fan.

    An unbookable fill's id is deliberately kept OUT of the seen-set so
    the broker can redeliver the same execution with a corrected price.
    Once that redelivery books the quantity, nothing is missing any more:
    the drop ledger has to be discharged, otherwise the leg-count signal
    stays disabled forever and an off-grid fan (grid-snapped fills total
    less than the Pine-unit plan) never settles.
    """

    engine, pos = _mk_fanned_defensive_close_engine(None)
    intent = CloseIntent(pine_id='__pyne_defensive_close__coid-1',
                         symbol=SYMBOL, side='sell', qty=2.0)
    # Off-grid plan: the fills can only ever total 1.0 against a 1.009 plan.
    fan = CloseFanResult(legs=(("1", 50), ("2", 50)), dispatched_qty=1.009,
                         shortfall=0.0, skipped=False)
    engine._record_defensive_close_fan(intent, fan)  # type: ignore[attr-defined]

    # Leg 1 reports 0.25 without a fill price: nothing may be booked.
    price_less = replace(
        _leg_close_fill(1, 0.25), event_type='partial', fill_price=0.0,
        fill_id='leg-1-slice-a',
    )
    engine._route_event(price_less)  # type: ignore[attr-defined]
    marker = engine._pending_defensive_close['Long']
    assert marker.dropped_close_qty == 0.25
    assert marker.dropped_fill_slices == (('leg-1-slice-a', 0.25),)

    # The very same slice is redelivered price-less once more: it must not
    # be counted twice.
    engine._route_event(price_less)  # type: ignore[attr-defined]
    marker = engine._pending_defensive_close['Long']
    assert marker.dropped_close_qty == 0.25, \
        "a redelivered price-less slice was ledgered twice"

    # Now the corrected redelivery arrives with the same fill id.
    corrected = replace(price_less, fill_price=50_000.0)
    engine._route_event(corrected)  # type: ignore[attr-defined]
    marker = engine._pending_defensive_close['Long']
    assert marker.applied_close_qty == 0.25
    assert marker.dropped_close_qty == 0.0, \
        "the corrected redelivery left the drop ledger armed"
    assert marker.dropped_fill_slices == ()

    # Leg 1's remainder and leg 2 report terminally: 1.0 of the 1.009 plan
    # is applied, but both legs booked — the leg count settles the fan.
    engine._route_event(  # type: ignore[attr-defined]
        replace(_leg_close_fill(1, 0.25), fill_id='leg-1-slice-b'),
    )
    engine._route_event(_leg_close_fill(2, 0.5))  # type: ignore[attr-defined]
    assert 'Long' not in engine._pending_defensive_close, \
        "a fully booked off-grid fan stayed armed on a discharged drop"
    assert pos.size == 1.0


def __test_restart_between_fan_legs_keeps_the_defensive_close_armed__(tmp_path):
    """A crash between fan legs must not settle the whole close.

    ``fill_observed`` is flipped by the FIRST leg's FILL, so replay must
    not classify the marker as a settled close: seeding the SHARED parent
    identities would drop the outstanding sibling's FILL as a replay, and
    the residual-cleanup retry would retire the marker (losing the
    sibling-reject escalation) while real close quantity is still in
    flight.
    """

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-1', symbol=SYMBOL, side='buy', qty=2.0,
            state='confirmed', pine_entry_id='Long', filled_qty=2.0,
            extras={'kind': 'position'},
        )
        marker = PendingDefensiveClose(
            entry_id='Long',
            close_intent_key='__pyne_defensive_close__coid-1',
            close_order_ref=None,
            pending_since=_time.time(),
            reject_context=BracketAttachRejectContext(
                intent_key='Bracket\0Long', position_coid='coid-1',
                position_side='buy', qty=2.0, symbol=SYMBOL,
            ),
            close_client_order_id='CLOSE-COID-1',
            fill_observed=True,
            fill_exchange_order_id='xchg-leg-1',
            expected_close_qty=2.0,
            applied_close_qty=1.0,
            settled_leg_order_ids=('xchg-leg-1',),
        )
        row = ctx.get_order('coid-1')
        extras = dict(row.extras or {}) if row is not None else {}
        extras['defensive_close_pending'] = marker.to_extras_dict()
        ctx.upsert_order('coid-1', extras=extras)

        b = MockBroker()
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(),  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0, store_ctx=ctx,
        )
        engine._replay_pending_defensive_closes()

        assert engine.pending_defensive_close.get('Long') is not None, \
            "replay retired a fan whose sibling legs are still outstanding"
        assert ('__pyne_defensive_close__coid-1'
                not in engine._settled_defensive_close_pine_ids)
        assert ('CLOSE-COID-1'
                not in engine._settled_defensive_close_client_order_ids)
        # The leg that already filled stays deduped; its sibling does not.
        assert engine._is_duplicate_defensive_close_fill(_leg_close_fill(1, 1.0))
        assert not engine._is_duplicate_defensive_close_fill(_leg_close_fill(2, 1.0))

        # The post-FILL finalization must not retire the marker either.
        engine._retry_residual_cleanup_after_transient_fill()
        assert 'Long' in engine.pending_defensive_close


def __test_reconcile_pending_defensive_close_within_grace_does_not_halt__():
    """A fresh pending marker within the grace window does NOT halt — the close FILL is in flight.

    A fresh pending marker (pending_since within the grace window)
    must NOT halt — the close FILL is legitimately in flight."""
    b = MockBroker()
    b.position = None
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    engine._pending_defensive_close['Long'] = PendingDefensiveClose(
        entry_id='Long',
        close_intent_key='__pyne_defensive_close__coid-1',
        close_order_ref='xchg-2',
        pending_since=_time.time(),  # fresh
        reject_context=BracketAttachRejectContext(
            intent_key='Bracket\0Long', position_coid='coid-1',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
    )
    engine.reconcile()
    assert not engine.quarantined


def __test_reconcile_pending_defensive_close_past_grace_blocks_entries__():
    """A past-grace pending marker blocks new entries when the broker still reports the position open.

    A pending marker older than the grace window, with the broker still
    reporting the position open, means the FILL may not come and the close
    was not silently completed server-side. Its outcome is unknown, so it is
    not sent again: the marker stays armed, new entries are blocked under the
    entry's defensive-close cause, and every reconcile reads the venue
    again. The run goes on."""

    b = MockBroker()
    # Broker still shows the position open — the close did NOT happen
    # silently on the server, this is a genuine stuck-pending close.
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1.0, entry_price=1.0,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    engine._pending_defensive_close['Long'] = PendingDefensiveClose(
        entry_id='Long',
        close_intent_key='__pyne_defensive_close__coid-1',
        close_order_ref='xchg-2',
        pending_since=_time.time() - (DEFENSIVE_CLOSE_RESOLUTION_GRACE_S + 60.0),
        reject_context=BracketAttachRejectContext(
            intent_key='Bracket\0Long', position_coid='coid-1',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
    )
    engine.reconcile()
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert 'defensive_close:Long' in engine._entry_block_causes
    assert 'Long' in engine._pending_defensive_close
    assert b.close_calls == [], "a close of unknown outcome was sent again"
    # The next reconcile reads the venue again; once it shows the close
    # done (flat), the marker settles, and the reconcile after it (whose
    # cause pass runs before the probe) ends the block by itself.
    b.position = None
    pos.size = 0.0
    engine.reconcile()
    assert 'Long' not in engine._pending_defensive_close
    engine.reconcile()
    assert 'defensive_close:Long' not in engine._entry_block_causes
    assert not engine.quarantined


def __test_reconcile_pending_defensive_close_past_grace_settles_when_flat__():
    """A past-grace pending marker does NOT block when the broker snapshot already shows flat.

    A pending marker past the grace window does NOT block when the
    broker snapshot already shows the position flat — the close did
    settle, only the FILL event has not yet been queued (long restart
    gap, poll-based broker)."""

    b = MockBroker()
    b.position = None  # broker is flat — close already happened
    engine, pos = _mk_engine(b)
    pos.size = 0.0  # reconcile-startup will adopt flat snapshot
    engine._pending_defensive_close['Long'] = PendingDefensiveClose(
        entry_id='Long',
        close_intent_key='__pyne_defensive_close__coid-1',
        close_order_ref='xchg-2',
        close_client_order_id='coid-close-1',
        pending_since=_time.time() - (DEFENSIVE_CLOSE_RESOLUTION_GRACE_S + 60.0),
        reject_context=BracketAttachRejectContext(
            intent_key='Bracket\0Long', position_coid='coid-1',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
    )
    engine.reconcile()
    assert not engine.quarantined
    # Marker is settled — duplicate caches seeded, marker dropped.
    assert 'Long' not in engine._pending_defensive_close
    assert (
        '__pyne_defensive_close__coid-1'
        in engine._settled_defensive_close_pine_ids
    )
    assert 'xchg-2' in engine._settled_defensive_close_order_refs
    assert (
        'coid-close-1'
        in engine._settled_defensive_close_client_order_ids
    )


def __test_reconcile_every_stale_defensive_close_blocks_under_its_own_cause__():
    """Every stale marker blocks new entries under a cause of its own entry.

    Each cause ends by itself once its own entry's close settles, so one
    stuck close never holds the block for another."""

    b = MockBroker()
    # Broker still shows the position open — both stale markers are
    # genuinely stuck waiting for a FILL that did not arrive.
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=2.0, entry_price=1.0,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    older = _time.time() - (DEFENSIVE_CLOSE_RESOLUTION_GRACE_S + 120.0)
    newer = _time.time() - (DEFENSIVE_CLOSE_RESOLUTION_GRACE_S + 30.0)
    engine._pending_defensive_close['LongA'] = PendingDefensiveClose(
        entry_id='LongA',
        close_intent_key='__pyne_defensive_close__coid-A',
        close_order_ref='xchg-A',
        pending_since=newer,
        reject_context=BracketAttachRejectContext(
            intent_key='B\0LongA', position_coid='coid-A',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
    )
    engine._pending_defensive_close['LongB'] = PendingDefensiveClose(
        entry_id='LongB',
        close_intent_key='__pyne_defensive_close__coid-B',
        close_order_ref='xchg-B',
        pending_since=older,
        reject_context=BracketAttachRejectContext(
            intent_key='B\0LongB', position_coid='coid-B',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
    )
    engine.reconcile()
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert {'defensive_close:LongA', 'defensive_close:LongB'} <= set(engine._entry_block_causes)
    assert set(engine._pending_defensive_close) == {'LongA', 'LongB'}


def __test_reconcile_pending_defensive_close_past_grace_settles_when_pyramiding_reduced__():
    """Past-grace marker settles when pyramiding-reduced broker size matches pre-close minus qty.

    With pyramiding/multi-entry, a successful defensive close for one
    entry reduces — but does not flatten — the netted aggregate position.
    The stale-grace path must accept "broker matches engine's pre-close
    view minus the closed entry's qty" as proof the close filled, instead
    of falsely blocking because the aggregate is not zero."""

    b = MockBroker()
    # Two long entries totalled 2.0; defensive close for one (qty=1.0)
    # has filled silently, broker now reports the remaining 1.0 long.
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1.0, entry_price=1.0,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)
    # Engine still has the pre-close view (FILL not yet routed).
    pos.size = 2.0
    engine._pending_defensive_close['LongB'] = PendingDefensiveClose(
        entry_id='LongB',
        close_intent_key='__pyne_defensive_close__coid-B',
        close_order_ref='xchg-B',
        close_client_order_id='coid-close-B',
        pending_since=_time.time() - (DEFENSIVE_CLOSE_RESOLUTION_GRACE_S + 60.0),
        reject_context=BracketAttachRejectContext(
            intent_key='B\0LongB', position_coid='coid-B',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
    )
    # Should NOT block: broker_signed=+1.0 matches expected
    # (pos.size 2.0 minus marker qty 1.0 on the buy side).
    engine.reconcile()
    assert not engine.quarantined
    assert 'LongB' not in engine._pending_defensive_close
    assert (
        '__pyne_defensive_close__coid-B'
        in engine._settled_defensive_close_pine_ids
    )
    # Engine view must track the broker snapshot we just used to prove
    # settlement. Without this catch-up the engine would stay at the
    # pre-close aggregate (2.0) while the broker is at 1.0 — periodic
    # reconcile's adopt-mismatch branch only acts on startup, so the
    # drift would survive until restart.
    assert pos.size == 1.0
    assert pos.sign == 1.0


def __test_reconcile_pending_defensive_close_pyramiding_mismatch_still_blocks__():
    """Pyramiding still blocks when the broker's leftover qty mismatches the aggregate marker qty.

    Pyramiding extension must NOT accept arbitrary leftover qty. If
    the broker's reduction does not match the stale markers' aggregate
    qty, the close is not settled and new entries stay blocked — the
    deviation could mean the close did not fill or an unrelated fill
    arrived."""

    b = MockBroker()
    # Engine view: 2.0 long. Marker says close qty 1.0. Broker reports
    # 1.5 long — no clean match (off by 0.5) — must block.
    b.position = ExchangePosition(
        symbol=SYMBOL, side="long", size=1.5, entry_price=1.0,
        unrealized_pnl=0.0, liquidation_price=None,
        leverage=1.0, margin_mode="isolated",
    )
    engine, pos = _mk_engine(b)
    pos.size = 2.0
    engine._pending_defensive_close['LongB'] = PendingDefensiveClose(
        entry_id='LongB',
        close_intent_key='__pyne_defensive_close__coid-B',
        close_order_ref='xchg-B',
        pending_since=_time.time() - (DEFENSIVE_CLOSE_RESOLUTION_GRACE_S + 60.0),
        reject_context=BracketAttachRejectContext(
            intent_key='B\0LongB', position_coid='coid-B',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
    )
    engine.reconcile()
    assert engine.quarantine_kind is QuarantineKind.ENTRY_BLOCK
    assert 'defensive_close:LongB' in engine._entry_block_causes
    assert 'LongB' in engine._pending_defensive_close
    assert pos.size == 2.0


def __test_no_fifo_defensive_close_fill_preserves_pyramiding_size__():
    """No-FIFO defensive-close FILL on an adopted aggregate shrinks the position by qty, not flat.

    When the engine has an adopted aggregate position (size != 0, no
    open_trades) — for example pyramiding after a restart — and a
    defensive close FILL for one entry arrives via the no-FIFO routing
    branch, the in-memory position must shrink by the close's qty rather
    than fully flatten. Otherwise the engine would think the position is
    closed while the broker still has the other entries open.
    """

    b = MockBroker()
    engine, pos = _mk_engine(b)
    # Adopted-position state: two long entries netted to 2.0, no FIFO
    # rows (typical of post-restart reconcile that adopted size but did
    # not reconstruct ``open_trades``).
    pos.size = 2.0
    pos.sign = 1.0
    pos.open_trades.clear()
    engine._pending_defensive_close['LongB'] = PendingDefensiveClose(
        entry_id='LongB',
        close_intent_key='__pyne_defensive_close__coid-B',
        close_order_ref='xchg-B',
        close_client_order_id='coid-close-B',
        pending_since=0.0,
        reject_context=BracketAttachRejectContext(
            intent_key='B\0LongB', position_coid='coid-B',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
    )
    # Defensive close FILL for LongB, qty 1.0, sell side.
    engine.on_order_event(_fill_event(
        'sell', qty=1.0, price=50_000.0,
        pine_id="__pyne_defensive_close__coid-B",
        leg=LegType.CLOSE,
        xchg_id='xchg-B',
    ))
    engine.apply_async_events()
    # Engine must track broker reality: 2.0 - 1.0 = 1.0 remaining long.
    assert pos.size == 1.0
    assert pos.sign == 1.0
    # Marker was settled.
    assert 'LongB' not in engine._pending_defensive_close


def __test_no_fifo_defensive_close_fill_flattens_single_entry__():
    """Single-entry no-FIFO defensive close FILL still flattens the position to zero.

    The original single-entry no-FIFO defensive close path must still
    flatten the position. With ``pos.size == 1.0`` and a 1.0 close FILL,
    the signed-delta logic naturally lands at zero (regression guard for
    the historic flatten behaviour)."""

    b = MockBroker()
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    pos.sign = 1.0
    pos.open_trades.clear()
    engine._pending_defensive_close['Long'] = PendingDefensiveClose(
        entry_id='Long',
        close_intent_key='__pyne_defensive_close__coid-1',
        close_order_ref='xchg-2',
        close_client_order_id='coid-close-1',
        pending_since=0.0,
        reject_context=BracketAttachRejectContext(
            intent_key='B\0Long', position_coid='coid-1',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
    )
    engine.on_order_event(_fill_event(
        'sell', qty=1.0, price=50_000.0,
        pine_id="__pyne_defensive_close__coid-1",
        leg=LegType.CLOSE,
        xchg_id='xchg-2',
    ))
    engine.apply_async_events()
    assert pos.size == 0.0
    assert pos.sign == 0.0
    assert 'Long' not in engine._pending_defensive_close


def __test_reconcile_plugin_override_grace_window__():
    """A plugin can extend the grace window via ``defensive_close_resolution_grace_s``.

    A plugin can extend the grace window via the
    ``defensive_close_resolution_grace_s`` class attribute — useful for
    slow venues with multi-minute post-trade reporting latency."""

    b = MockBroker()
    # Wider than default — the marker we install would halt under the
    # default 30 s grace but stays under 5 minutes.
    b.defensive_close_resolution_grace_s = 600.0  # type: ignore[attr-defined]
    b.position = None
    engine, pos = _mk_engine(b)
    pos.size = 1.0
    engine._pending_defensive_close['Long'] = PendingDefensiveClose(
        entry_id='Long',
        close_intent_key='__pyne_defensive_close__coid-1',
        close_order_ref='xchg-2',
        pending_since=_time.time() - (DEFENSIVE_CLOSE_RESOLUTION_GRACE_S + 60.0),
        reject_context=BracketAttachRejectContext(
            intent_key='Bracket\0Long', position_coid='coid-1',
            position_side='buy', qty=1.0, symbol=SYMBOL,
        ),
    )
    engine.reconcile()
    assert not engine.quarantined


def _bracket_reject_scenario(tmp_path, mock_broker=None):
    """Set up an engine that has just dispatched a defensive close —
    pending marker is armed, parent state intact, and a defensive close
    FILL event has not yet arrived. Used as a fixture by the FILL-handler
    regression tests below.
    """

    store = BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker")
    ctx = store.open_run(
        RunIdentity(
            strategy_id="t025",
            symbol=SYMBOL,
            timeframe="60",
            account_id="testbroker-demo",
            label=None,
        ),
        script_source="src",
        script_path="t025.py",
    )
    ctx.upsert_order(
        'coid-entry',
        symbol=SYMBOL, side='buy', qty=1.0, state='confirmed',
        exchange_order_id='deal-L',
        pine_entry_id='Long',
        filled_qty=1.0,
        extras={'kind': 'position'},
    )

    b = mock_broker if mock_broker is not None else MockBroker()
    b.raise_on_next_exit = _bracket_reject_error()
    pos = BrokerPosition()
    engine = OrderSyncEngine(
        broker=b,  # type: ignore[arg-type]
        position=pos,
        symbol=SYMBOL,
        run_tag=RUN_TAG,
        mintick=1.0,
        store_ctx=ctx,
    )

    pos.entry_orders["Long"] = _entry_order("Long", 1.0, limit=50_000.0)
    pos.exit_orders[("Bracket", "Long")] = _exit_order(
        "Long", -1.0, "Bracket", limit=51_000.0, stop=49_000.0,
    )

    engine.sync(BAR_TS)
    return store, ctx, engine, pos, b


def __test_defensive_close_fill_runs_deferred_cleanup__(tmp_path):
    """A defensive close FILL via the WS path runs the deferred parent-entry cleanup.

    When the defensive close FILL arrives via the WS path (pine_id
    matches the synthetic close_intent_key), the engine runs the
    deferred parent-entry cleanup that the dispatch-time path now
    skips."""
    store, ctx, engine, pos, b = _bracket_reject_scenario(tmp_path)
    try:
        # Defensive close FILL arrives — synthetic pine_id carries the
        # close_intent_key.
        engine.on_order_event(_fill_event(
            'sell', qty=1.0, price=50_000.0,
            pine_id="__pyne_defensive_close__coid-entry",
            leg=LegType.CLOSE,
            xchg_id='xchg-2',
        ))
        engine.apply_async_events()

        # Parent entry + bracket exit + Pine order book all cleared
        # NOW (FILL-time), not at dispatch time.
        assert "Long" not in engine.active_intents
        assert "Long" not in pos.entry_orders
        assert ("Bracket", "Long") not in pos.exit_orders
        # Marker dropped both in-memory and from extras.
        assert "Long" not in engine.pending_defensive_close
        row = ctx.get_order('coid-entry')
        assert row is not None
        assert 'defensive_close_pending' not in row.extras
    finally:
        store.close()


def __test_defensive_close_fill_matched_by_order_ref__(tmp_path):
    """Polled FILL without ``pine_id`` routes to defensive-close cleanup via ``close_order_ref``.

    A polled-orders FILL event without ``pine_id`` still routes to
    the defensive-close cleanup via ``close_order_ref`` match."""
    store, ctx, engine, pos, b = _bracket_reject_scenario(tmp_path)
    try:
        # FILL with pine_id=None, but order.id matches the captured
        # close_order_ref (xchg-2 from the mock's defensive close
        # dispatch).
        exch = ExchangeOrder(
            id='xchg-2', symbol=SYMBOL, side='sell',
            order_type=OrderType.MARKET, qty=1.0, filled_qty=1.0,
            remaining_qty=0.0, price=None, stop_price=None,
            average_fill_price=50_000.0, status=OrderStatus.FILLED,
            timestamp=0.0, fee=0.0, fee_currency="",
        )
        engine.on_order_event(OrderEvent(
            order=exch, event_type='filled', fill_price=50_000.0,
            fill_qty=1.0, timestamp=0.0, pine_id=None, leg_type=LegType.CLOSE,
        ))
        engine.apply_async_events()

        assert "Long" not in engine.active_intents
        assert "Long" not in engine.pending_defensive_close
    finally:
        store.close()


def __test_late_parent_entry_fill_sharing_the_close_ref_books_the_trade__(tmp_path, caplog):
    """A parent ENTRY fill that arrives AFTER the attach reject is not the close.

    Capital.com closes a position under the position's own deal id, so the
    defensive close's order ref equals the parent ENTRY's order id (live:
    capitalcom c380, 2026-11-06). The parent fill landing after the reject
    must book the trade, and the close fill then closes it — matching the
    entry fill as the close would settle the marker on the wrong event and
    drop the real close as a duplicate, losing the trade."""
    store, ctx, engine, pos, b = _bracket_reject_scenario(tmp_path)
    try:
        marker = engine._pending_defensive_close['Long']
        engine._pending_defensive_close['Long'] = replace(
            marker, close_order_ref='xchg-1',
        )
        assert not pos.open_trades
        caplog.set_level(logging.WARNING)
        engine.on_order_event(_fill_event(
            'buy', qty=1.0, price=50_000.0, pine_id='Long',
            leg=LegType.ENTRY, xchg_id='xchg-1', fill_id='f-entry',
        ))
        engine.apply_async_events()
        assert 'Long' in engine.pending_defensive_close
        assert [t.entry_id for t in pos.open_trades] == ['Long']

        engine.on_order_event(_fill_event(
            'sell', qty=1.0, price=49_900.0, pine_id='Long',
            leg=LegType.CLOSE, xchg_id='xchg-1', fill_id='f-close',
        ))
        engine.apply_async_events()

        assert 'Long' not in engine.pending_defensive_close
        assert pos.size == 0.0
        assert [(t.entry_id, round(t.profit, 6)) for t in pos.closed_trades] == [
            ('Long', -100.0),
        ]
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING
                    and 'defensive-close' in r.getMessage()]
    finally:
        store.close()


def __test_settle_in_flight_fills_waits_for_the_defensive_close_fill__(tmp_path):
    """A stop right after a defensive close waits for that close's FILL.

    The defensive close is dispatched outside ``_active_intents`` and lives
    only as a pending marker; settling must still count it, or the stopped
    run would report success while the close FILL is unrecorded.
    """
    store, ctx, engine, pos, b = _bracket_reject_scenario(tmp_path)
    try:
        assert "Long" in engine.pending_defensive_close
        assert engine.awaiting_market_fills()
        assert not engine.settle_in_flight_fills(0.05)

        engine.on_order_event(_fill_event(
            'sell', qty=1.0, price=50_000.0,
            pine_id="__pyne_defensive_close__coid-entry",
            leg=LegType.CLOSE,
            xchg_id='xchg-2',
        ))
        assert engine.settle_in_flight_fills(5.0)
        assert "Long" not in engine.pending_defensive_close
        assert not engine.awaiting_market_fills()
    finally:
        store.close()


def __test_defensive_close_fill_writes_audit_event__(tmp_path):
    """A defensive close FILL writes a ``'defensive_close_filled'`` audit event to the events table.

    A ``'defensive_close_filled'`` audit event lands in the events
    table on FILL — startup replay uses it to detect that a marker has
    already settled after a process restart."""
    store, ctx, engine, pos, b = _bracket_reject_scenario(tmp_path)
    try:
        engine.on_order_event(_fill_event(
            'sell', qty=1.0, price=50_000.0,
            pine_id="__pyne_defensive_close__coid-entry",
            leg=LegType.CLOSE,
            xchg_id='xchg-2',
        ))
        engine.apply_async_events()

        rows = list(store._conn.execute(
            "SELECT kind, intent_key, client_order_id FROM events "
            "WHERE kind = 'defensive_close_filled'"
        ))
        assert len(rows) == 1
        kind, intent_key, client_order_id = rows[0]
        assert kind == 'defensive_close_filled'
        assert intent_key == "__pyne_defensive_close__coid-entry"
        assert client_order_id == 'coid-entry'
    finally:
        store.close()


def __test_defensive_close_fill_is_idempotent__(tmp_path):
    """A second defensive close FILL finds no marker and is a no-op (idempotent re-delivery).

    A second FILL event for the same close finds no marker and is a
    no-op — covers re-delivery scenarios (WS replay, manual FILL
    injection in tests, polled-orders cycle racing the WS path)."""
    store, ctx, engine, pos, b = _bracket_reject_scenario(tmp_path)
    try:
        fill = _fill_event(
            'sell', qty=1.0, price=50_000.0,
            pine_id="__pyne_defensive_close__coid-entry",
            leg=LegType.CLOSE,
            xchg_id='xchg-2',
        )
        engine.on_order_event(fill)
        engine.apply_async_events()
        assert "Long" not in engine.pending_defensive_close

        # Replay the same FILL — marker is already gone, helper is a no-op.
        engine.on_order_event(fill)
        engine.apply_async_events()

        rows = list(store._conn.execute(
            "SELECT COUNT(*) FROM events WHERE kind = 'defensive_close_filled'"
        ))
        # Exactly one audit event (the second FILL did not write a duplicate).
        assert rows[0][0] == 1
    finally:
        store.close()


def _seed_pending_marker_in_store(
        ctx, *, position_coid: str, entry_id: str,
        close_intent_key: str, close_order_ref: str | None,
        pending_since: float,
        residual_refs: list[str] | None = None,
) -> None:
    """Write a fully-formed defensive_close_pending payload onto the
    parent entry row's extras column — used to simulate a marker that
    survived from a prior process instance."""
    marker = PendingDefensiveClose(
        entry_id=entry_id,
        close_intent_key=close_intent_key,
        close_order_ref=close_order_ref,
        pending_since=pending_since,
        reject_context=BracketAttachRejectContext(
            intent_key='Bracket\0' + entry_id,
            position_coid=position_coid,
            position_side='buy',
            qty=1.0,
            symbol=SYMBOL,
        ),
    )
    row = ctx.get_order(position_coid)
    extras = dict(row.extras or {}) if row is not None else {}
    extras['defensive_close_pending'] = marker.to_extras_dict()
    ctx.upsert_order(position_coid, extras=extras)


def __test_startup_replay_settled_drops_marker__(tmp_path):
    """Startup replay drops a marker without re-arming when a matching settled audit event exists.

    When a 'defensive_close_filled' audit event exists for the
    marker's close_intent_key, startup replay drops the marker without
    re-arming — the FILL settled in the prior instance, current
    instance has nothing to wait on."""

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry', symbol=SYMBOL, side='buy', qty=1.0,
            state='confirmed', pine_entry_id='Long', filled_qty=1.0,
            extras={'kind': 'position'},
        )
        _seed_pending_marker_in_store(
            ctx, position_coid='coid-entry', entry_id='Long',
            close_intent_key='__pyne_defensive_close__coid-entry',
            close_order_ref='xchg-2',
            pending_since=_time.time(),
        )
        # Prior-instance audit event proving the FILL already settled.
        ctx.log_event(
            kind='defensive_close_filled',
            intent_key='__pyne_defensive_close__coid-entry',
            client_order_id='coid-entry',
            payload={'entry_id': 'Long'},
        )

        b = MockBroker()
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(),  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0,
            store_ctx=ctx,
        )
        engine._replay_pending_defensive_closes()

        # Marker dropped both from memory and from extras.
        assert 'Long' not in engine.pending_defensive_close
        row = ctx.get_order('coid-entry')
        assert 'defensive_close_pending' not in row.extras


def __test_startup_replay_unsettled_rearms_marker_and_runs_residual_cancel__(
        tmp_path,
):
    """Startup replay re-arms an unsettled marker in-memory and re-runs the residual cancel loop.

    A marker without a matching audit event is re-armed in-memory
    AND the residual cancel loop is re-run via the plugin idempotency
    contract — covers crashes between dispatch and FILL."""

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry', symbol=SYMBOL, side='buy', qty=1.0,
            state='confirmed', pine_entry_id='Long', filled_qty=1.0,
            extras={'kind': 'position'},
        )
        pending_since = _time.time() - 5.0  # fresh enough to skip the timeout halt
        _seed_pending_marker_in_store(
            ctx, position_coid='coid-entry', entry_id='Long',
            close_intent_key='__pyne_defensive_close__coid-entry',
            close_order_ref='xchg-2',
            pending_since=pending_since,
        )

        b = MockBroker()
        b.residual_refs_for_reject = ['residual-tp', 'residual-sl']
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(),  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0,
            store_ctx=ctx,
        )
        engine._replay_pending_defensive_closes()

        # Marker re-armed in-memory with the same fields.
        marker = engine.pending_defensive_close.get('Long')
        assert marker is not None
        assert marker.close_intent_key == '__pyne_defensive_close__coid-entry'
        assert marker.pending_since == pending_since

        # Residual cancel loop replayed — both refs cancelled.
        assert b.cancel_broker_order_calls == ['residual-tp', 'residual-sl']

        # Extras marker still present (replay does not clear unsettled markers).
        row = ctx.get_order('coid-entry')
        assert 'defensive_close_pending' in row.extras


def __test_startup_replay_idempotent_second_invocation__(tmp_path):
    """A second replay re-runs the residual cancel but does not double-register the marker.

    A second invocation on the same state runs the residual cancel
    again (idempotent by plugin contract) but does not double-register
    the marker — supports the runner calling replay twice during
    startup quirks (e.g. a manual mid-startup pause)."""

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry', symbol=SYMBOL, side='buy', qty=1.0,
            state='confirmed', pine_entry_id='Long', filled_qty=1.0,
            extras={'kind': 'position'},
        )
        _seed_pending_marker_in_store(
            ctx, position_coid='coid-entry', entry_id='Long',
            close_intent_key='__pyne_defensive_close__coid-entry',
            close_order_ref='xchg-2',
            pending_since=_time.time() - 5.0,
        )

        b = MockBroker()
        b.residual_refs_for_reject = ['residual-tp']
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(),  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0,
            store_ctx=ctx,
        )
        engine._replay_pending_defensive_closes()
        engine._replay_pending_defensive_closes()

        assert len(engine.pending_defensive_close) == 1
        # Residual cancelled twice — plugin contract guarantees this is safe.
        assert b.cancel_broker_order_calls == ['residual-tp', 'residual-tp']


def __test_startup_replay_drops_malformed_payload__(tmp_path):
    """Startup replay logs and drops a malformed extras payload instead of crashing.

    A malformed extras payload (manual DB tampering, schema-skew
    after a bad migration) is logged + removed; the engine keeps going
    instead of crashing on a deserialize error."""

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry', symbol=SYMBOL, side='buy', qty=1.0,
            state='confirmed', pine_entry_id='Long', filled_qty=1.0,
            extras={
                'kind': 'position',
                'defensive_close_pending': {'garbage': True},  # malformed
            },
        )

        b = MockBroker()
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(),  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0,
            store_ctx=ctx,
        )
        engine._replay_pending_defensive_closes()

        assert engine.pending_defensive_close == {}
        row = ctx.get_order('coid-entry')
        assert 'defensive_close_pending' not in row.extras


def __test_startup_replay_parked_unresolved_defers_residual_cancel__(tmp_path):
    """A parked-unresolved marker defers the residual cancel to the runtime parked-recovery path.

    Parked-unresolved markers (close_order_ref=None, no fill, no audit)
    must DEFER the residual cancel to the runtime parked-recovery path.

    Cancelling residual TP/SL/partial-remainder orders during replay —
    BEFORE :meth:`_verify_pending_dispatches` confirms the parked
    defensive close actually landed on the exchange — would create an
    unprotected-position window across restart. The dispatch-time path
    explicitly gates residual cancel on ``dispatch_succeeded == True``;
    replay must mirror that gate."""

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry', symbol=SYMBOL, side='buy', qty=1.0,
            state='confirmed', pine_entry_id='Long', filled_qty=1.0,
            extras={'kind': 'position'},
        )
        _seed_pending_marker_in_store(
            ctx, position_coid='coid-entry', entry_id='Long',
            close_intent_key='__pyne_defensive_close__coid-entry',
            close_order_ref=None,  # parked-unresolved
            pending_since=_time.time() - 5.0,
        )

        b = MockBroker()
        b.residual_refs_for_reject = ['residual-tp', 'residual-sl']
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(),  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0,
            store_ctx=ctx,
        )
        engine._replay_pending_defensive_closes()

        # Marker re-armed in memory.
        marker = engine.pending_defensive_close.get('Long')
        assert marker is not None
        assert marker.close_order_ref is None
        # Residual cancel DEFERRED — no cancel calls during replay.
        assert b.cancel_broker_order_calls == []
        # Persisted marker untouched (no stamp of residual_cleanup_pending).
        row = ctx.get_order('coid-entry')
        payload = row.extras['defensive_close_pending']
        assert payload.get('residual_cleanup_pending') in (False, None)


def __test_startup_replay_parked_with_cleanup_pending_runs_residual_cancel__(
        tmp_path,
):
    """A parked marker with ``residual_cleanup_pending=True`` runs the residual cancel on replay.

    A parked marker stamped ``residual_cleanup_pending=True`` by a
    prior instance still runs the residual cancel on replay — the prior
    instance already confirmed cleanup was due (the flag is only stamped
    AFTER a known dispatch / recovery), so the replay must finish the
    retry instead of stalling until the FILL lands."""

    with BrokerStore(tmp_path / "broker.sqlite", plugin_name="testbroker") as store:
        ctx = store.open_run(
            RunIdentity(
                strategy_id="t025", symbol=SYMBOL, timeframe="60",
                account_id="testbroker-demo", label=None,
            ),
            script_source="src",
            script_path="t025.py",
        )
        ctx.upsert_order(
            'coid-entry', symbol=SYMBOL, side='buy', qty=1.0,
            state='confirmed', pine_entry_id='Long', filled_qty=1.0,
            extras={'kind': 'position'},
        )
        # Manually construct a marker with residual_cleanup_pending=True —
        # the helper does not expose the field.
        marker = PendingDefensiveClose(
            entry_id='Long',
            close_intent_key='__pyne_defensive_close__coid-entry',
            close_order_ref=None,
            pending_since=_time.time() - 5.0,
            reject_context=BracketAttachRejectContext(
                intent_key='Bracket\0Long',
                position_coid='coid-entry',
                position_side='buy',
                qty=1.0,
                symbol=SYMBOL,
            ),
            residual_cleanup_pending=True,
        )
        row = ctx.get_order('coid-entry')
        extras = dict(row.extras or {})
        extras['defensive_close_pending'] = marker.to_extras_dict()
        ctx.upsert_order('coid-entry', extras=extras)

        b = MockBroker()
        b.residual_refs_for_reject = ['residual-tp']
        engine = OrderSyncEngine(
            broker=b, position=BrokerPosition(),  # type: ignore[arg-type]
            symbol=SYMBOL, run_tag=RUN_TAG, mintick=1.0,
            store_ctx=ctx,
        )
        engine._replay_pending_defensive_closes()

        # Residual cancel executed — the prior-instance flag overrides
        # the parked-unresolved deferral.
        assert b.cancel_broker_order_calls == ['residual-tp']
