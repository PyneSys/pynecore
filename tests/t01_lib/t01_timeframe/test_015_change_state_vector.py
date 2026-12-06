"""
Unit tests for ``timeframe.change`` driven on a directly instantiated state vector.

The ``@pyne`` port (``lib/_timeframe_change.py``) carries a ``__pyne_layout__``;
the tests instantiate the state vector and drive the bars manually on a synthetic
24/7 UTC chart.
"""
from contextlib import contextmanager
from datetime import datetime, time, timedelta, UTC

from pynecore import lib
from pynecore.core.instance_state import _make_state
from pynecore.core.syminfo import SymInfoInterval, SymInfoSession
from pynecore.lib import syminfo


@contextmanager
def _synthetic_chart(period: str):
    """A 24/7 UTC exchange with daily sessions starting at midnight."""
    saved = (syminfo.period, syminfo.timezone, syminfo._session_starts,
             syminfo._opening_hours, getattr(syminfo, 'session_anchors', None),
             lib.bar_index, lib._datetime)
    syminfo.period = period
    # Explicit anchors a previous script run installed would override the template's
    syminfo.session_anchors = None
    syminfo.timezone = 'UTC'
    syminfo._session_starts = [SymInfoSession(d, time(0, 0)) for d in range(7)]
    syminfo._opening_hours = [SymInfoInterval(d, time(0, 0), time(23, 59, 59)) for d in range(7)]
    lib.bar_index = 0
    try:
        yield
    finally:
        (syminfo.period, syminfo.timezone, syminfo._session_starts,
         syminfo._opening_hours, syminfo.session_anchors,
         lib.bar_index, lib._datetime) = saved


### timeframe.change ###

def __test_timeframe_change_intraday__():
    """On an hourly 24/7 chart ``change('240')`` fires every 4 hours, never on bar 0.

    On an hourly 24/7 chart, change('240') fires every 4 hours from the
    session anchor (and never on bar 0) """
    with _synthetic_chart('60'):
        state = _make_state(lib.timeframe.change.__pyne_layout__)
        start = datetime(2026, 1, 5, tzinfo=UTC)  # Monday
        fired = []
        for i in range(48):
            lib._datetime = start + timedelta(hours=i)
            lib.bar_index = i
            if lib.timeframe.change(state, '240'):
                fired.append(i)
        assert fired == [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]


def __test_timeframe_change_daily__():
    """``change('D')`` fires on the first candle of each new session.

    change('D') fires on the first candle of each new session; the
    first-bar anchor replay (host helper) sets up the cycle state """
    with _synthetic_chart('60'):
        state = _make_state(lib.timeframe.change.__pyne_layout__)
        start = datetime(2026, 1, 5, tzinfo=UTC)  # Monday
        fired = []
        for i in range(72):
            lib._datetime = start + timedelta(hours=i)
            lib.bar_index = i
            if lib.timeframe.change(state, 'D'):
                fired.append(i)
        assert fired == [24, 48]


def __test_timeframe_change_smaller_tf_false__():
    """ A timeframe below the chart timeframe never signals """
    with _synthetic_chart('60'):
        state = _make_state(lib.timeframe.change.__pyne_layout__)
        lib._datetime = datetime(2026, 1, 5, tzinfo=UTC)
        lib.bar_index = 5
        assert lib.timeframe.change(state, '1') is False
