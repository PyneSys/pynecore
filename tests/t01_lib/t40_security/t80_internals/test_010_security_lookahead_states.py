"""Lookahead modes in the security state setup and the confirmed-period rule."""
from datetime import datetime
from zoneinfo import ZoneInfo

from pynecore.core.htf_aggregator import HTFAggregator
from pynecore.core.resampler import Resampler
from pynecore.core.security import (
    Lookahead, SecurityState, _get_confirmed_time, create_chart_protocol,
    setup_security_states,
)
from pynecore.core.security_shm import write_result
from pynecore.lib import barmerge as bm


def __test_get_confirmed_time_targets_the_closed_period__(log):
    """``_get_confirmed_time`` always targets the CLOSED period, in every mode.

    Stepping into the containing (developing) period is the job of the
    developing-bar transport in ``__sec_signal__``, which handles same-symbol
    ``Lookahead.ON`` in BOTH live and historical mode and returns before the
    closed-only flow ever calls this function. Letting the function step into
    the containing period as well would make the subprocess read that period's
    already-complete bar from its own data file — the future leak PyneCore does
    not reproduce.

    So every state that reaches here targets the most recent period CLOSED by
    the chart bar's close instant: the HTF period's last chart bar confirms it
    (TV ``lookahead_off``). That includes cross-symbol ``Lookahead.ON``, which
    has no aggregator and is the only ON flavour still routed through here.
    """
    utc = ZoneInfo('UTC')
    tf = '60'
    chart_off = 15 * 60 * 1000 - 1  # 15-minute chart bars

    def _ms(year, month, day, hour, minute=0):
        return int(datetime(year, month, day, hour, minute, tzinfo=utc).timestamp() * 1000)

    curr_chart = _ms(2026, 5, 21, 10, 45)  # last chart bar of 10:00-11:00 HTF
    expected_current_period = _ms(2026, 5, 21, 10, 0)
    expected_prev_period = _ms(2026, 5, 21, 9, 0)
    curr_chart_boundary = _ms(2026, 5, 21, 11, 5)

    # Same-symbol ``Lookahead.ON`` (an aggregator exists) never reaches this
    # function in production — the developing transport returns first, in live
    # AND historical mode. Called directly it must NOT step into the containing
    # period: the 10:45 bar closes at 11:00, exactly when the 10:00-11:00 HTF
    # bar closes, so that period is confirmed here, and the 11:05 bar (closing
    # 11:20) is still inside the 11:00 period, which has NOT closed yet.
    for label, is_live in (('live', True), ('historical', False)):
        state_on = SecurityState(
            sec_id=f's1_{label}', timeframe=tf, gaps_on=False, same_timeframe=False,
            resampler=Resampler.get_resampler(tf), tz=utc,
            lookahead=Lookahead.ON,
            htf_aggregator=HTFAggregator(tf, utc),
            is_live=is_live,
            last_confirmed=expected_prev_period, chart_off=chart_off,
        )
        assert _get_confirmed_time(state_on, curr_chart) == expected_current_period, label
        assert _get_confirmed_time(state_on, curr_chart_boundary) == \
            expected_current_period, label

    # Cross-symbol HTF + Lookahead.ON has no aggregator (the chart OHLCV would
    # be the wrong instrument). Even after LIVE_TRANSITION the subprocess must
    # advance on closed-bar boundaries — the documented ``close[1]`` idiom
    # delivers the just-closed cross-symbol HTF close, not the developing one.
    state_on_live_no_agg = SecurityState(
        sec_id='s4', timeframe=tf, gaps_on=False, same_timeframe=False,
        resampler=Resampler.get_resampler(tf), tz=utc,
        lookahead=Lookahead.ON,
        htf_aggregator=None,  # cross-symbol: no chart-side aggregator
        na_on_developing=True,
        is_live=True,
        last_confirmed=0, chart_off=chart_off,
    )
    # Mid-period chart bar (10:15, closing 10:30): the function returns the
    # closed 09:00 period, NOT the developing 10:00 one.
    assert _get_confirmed_time(state_on_live_no_agg, _ms(2026, 5, 21, 10, 15)) == \
        expected_prev_period
    # Past the HTF boundary (11:05 bar): still the just-closed 10:00 period,
    # NOT the developing 11:00 one.
    assert _get_confirmed_time(state_on_live_no_agg, curr_chart_boundary) == \
        expected_current_period


def __test_cross_symbol_lookahead_on_sec_read_returns_na__(log):
    """Cross-symbol HTF + ``Lookahead.ON``: ``__sec_read__`` reads ``na`` mid-period.

    Cross-symbol HTF + ``Lookahead.ON``: the chart-side ``__sec_read__``
    returns ``na`` (= the default passed in) while the containing HTF bar
    is open. On the first chart bar of a fresh HTF period (``new_period``
    flag set by ``__sec_signal__``) the read returns the just-closed
    cross-symbol HTF close — preserving the TV ``lookahead_on + close[1]``
    idiom at the period boundary. Behaviour is identical in historical and
    live mode; nothing live could not deliver leaks into the backtest.
    """
    contexts = {
        'cross_on': {
            'symbol': 'MSFT', 'timeframe': '60',
            'gaps': bm.gaps_off, 'lookahead': bm.lookahead_on,
        },
    }
    states, sync_block, result_blocks = setup_security_states(
        contexts, chart_timeframe='1', tz=ZoneInfo('UTC'),
        chart_symbol='AAPL',
    )
    try:
        st = states['cross_on']
        assert st.na_on_developing is True
        assert st.htf_aggregator is None

        _signal, _write, sec_read, _wait, cleanup, _, _, _ = create_chart_protocol(
            states, sync_block, result_blocks=result_blocks,
        )
        try:
            # Sentinel for ``lib.na`` — sec_read returns ``default`` verbatim
            # when the developing-bar mask fires.
            NA = object()

            # The child has already published the just-closed HTF close.
            write_result(result_blocks['cross_on'], sync_block, 42.0)

            # Chart bar inside an open cross-symbol HTF period: the mask hides
            # the published value.
            st.new_period = False
            st.data_ready.set()
            assert sec_read('cross_on', NA) is NA, \
                "developing chart bar must return na (the default)"

            # Chart bar at the start of a fresh HTF period: sec_read falls
            # through to the result reader and returns the published close.
            st.new_period = True
            st.data_ready.set()
            assert sec_read('cross_on', NA) == 42.0, \
                "fresh-period chart bar must return the just-closed HTF close"
        finally:
            cleanup()
    finally:
        for rb in result_blocks.values():
            rb.close()
            rb.unlink()
        sync_block.close()
        sync_block.unlink()


def __test_live_htf_transport_covers_all_lookahead_modes__(log):
    """Same-symbol HTF gets an ``HTFAggregator`` for every lookahead mode; cross-symbol does not.

    All lookahead modes (OFF / LAST_CLOSED / ON) get an ``HTFAggregator``
    on same-symbol HTF contexts — the live closed-bar transport drives every
    HTF security context, not just ``Lookahead.ON``. Cross-symbol HTF stays
    aggregator-less (chart OHLCV would be the wrong instrument); cross-symbol
    HTF + ``Lookahead.ON`` additionally flags ``na_on_developing`` so the
    chart-side read returns ``na`` while the containing HTF bar is open.
    """
    contexts = {
        'sec_off': {
            'symbol': 'AAPL', 'timeframe': '60',
            'gaps': bm.gaps_off, 'lookahead': bm.lookahead_off,
        },
        'sec_lc': {
            'symbol': 'AAPL', 'timeframe': '60',
            'gaps': bm.gaps_off, 'lookahead': bm.lookahead_last_closed,
        },
        'sec_on': {
            'symbol': 'AAPL', 'timeframe': '60',
            'gaps': bm.gaps_off, 'lookahead': bm.lookahead_on,
        },
        'sec_cross_off': {  # cross-symbol HTF + OFF — no aggregator, no na_only
            'symbol': 'MSFT', 'timeframe': '60',
            'gaps': bm.gaps_off, 'lookahead': bm.lookahead_off,
        },
        'sec_cross_on': {  # cross-symbol HTF + ON — na_on_developing
            'symbol': 'MSFT', 'timeframe': '60',
            'gaps': bm.gaps_off, 'lookahead': bm.lookahead_on,
        },
        'sec_same_tf': {  # same-TF cross-symbol — no aggregator (different branch)
            'symbol': 'MSFT', 'timeframe': '1',
            'gaps': bm.gaps_off, 'lookahead': bm.lookahead_off,
        },
    }
    states, sync_block, result_blocks = setup_security_states(
        contexts, chart_timeframe='1', tz=ZoneInfo('UTC'),
        chart_symbol='AAPL',
    )
    try:
        assert states['sec_off'].lookahead is Lookahead.OFF
        assert states['sec_off'].htf_aggregator is not None
        assert states['sec_off'].na_on_developing is False

        assert states['sec_lc'].lookahead is Lookahead.LAST_CLOSED
        assert states['sec_lc'].htf_aggregator is not None
        assert states['sec_lc'].na_on_developing is False

        assert states['sec_on'].lookahead is Lookahead.ON
        assert states['sec_on'].htf_aggregator is not None
        assert states['sec_on'].na_on_developing is False
        assert states['sec_on'].is_live is False  # historical until LIVE_TRANSITION

        # Cross-symbol HTF + OFF: aggregator-less, but value flows from .ohlcv
        assert states['sec_cross_off'].htf_aggregator is None
        assert states['sec_cross_off'].na_on_developing is False

        # Cross-symbol HTF + ON: developing bar unknown → chart-side returns na
        assert states['sec_cross_on'].htf_aggregator is None
        assert states['sec_cross_on'].na_on_developing is True

        # Same-TF (cross-symbol): different code path, never gets aggregator
        assert states['sec_same_tf'].same_timeframe is True
        assert states['sec_same_tf'].htf_aggregator is None
        assert states['sec_same_tf'].na_on_developing is False
    finally:
        for rb in result_blocks.values():
            rb.close()
            rb.unlink()
        sync_block.close()
        sync_block.unlink()
