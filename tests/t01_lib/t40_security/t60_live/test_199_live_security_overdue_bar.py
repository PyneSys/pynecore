"""
Live security bar that arrives after its round

What the chart does when a context's process reports that a round ended without the
round's target bar: the value stays, and the target is asked for again on the next
chart bar, so the bar is taken over as soon as the stream delivers it.
"""
import pytest

from pynecore import lib
from pynecore.core.security import (LiveBarGrid, cleanup_shared_memory, create_chart_protocol,
                                    setup_security_states)
from pynecore.core.security_shm import FLAG_ROUND_EMPTY, FLAG_ROUND_SHORT, write_result
from pynecore.lib import barmerge, barstate

from ._stock_market import NEW_YORK, ny, stock_syminfo


class _Chart:
    """The chart's side of one started 2-minute context on a one-minute chart.

    :meth:`bar` plays the context's process: it answers the bar's round, if there is one.
    """

    def __init__(self, gaps):
        self.states, self.sync, self.results = setup_security_states(
            {'ctx': {'symbol': 'EXCH:STK', 'timeframe': '2', 'gaps': gaps}},
            chart_timeframe='1', tz=NEW_YORK, chart_symbol='CHART',
            chart_syminfo=stock_syminfo('CHART', '1'))
        self.state = self.states['ctx']
        self.state.live_grid = LiveBarGrid.of(stock_syminfo('STK', '2'), '2', NEW_YORK)
        self.state.started = True
        (self._signal, _write, self._read, self._wait, self._cleanup, _rates,
         self._begin_bar, self._end_bar) = create_chart_protocol(
            self.states, self.sync, result_blocks=self.results)

    def close(self):
        self._cleanup()
        cleanup_shared_memory(self.sync, self.results)

    def bar(self, open_ms: int, *, value: float | None = None, flags: int = 0,
            ) -> tuple[int | None, float | None]:
        """Run one chart bar.

        :param value: What the process writes in the bar's round, ``None`` for no bar run.
        :param flags: What it reports about the round.
        :return: The target of the bar's round, ``None`` without one, and the value read.
        """
        lib._time = open_ms
        launched = self.state.rounds_launched
        self._begin_bar(open_ms, 0, True)
        self._signal('ctx')
        target = None
        if self.state.rounds_launched > launched:
            target = self.sync.get_target_time('ctx')
            if value is not None:
                write_result(self.results['ctx'], self.sync, value)
            self.sync.set_flags('ctx', self.sync.get_flags('ctx') | flags)
            self.sync.increment_rounds_done('ctx')
            self.state.data_ready.set()
            self.state.done_event.set()
        read = self._read('ctx', None)
        self._wait('ctx')
        self._end_bar()
        return target, read


@pytest.fixture
def _chart(request, monkeypatch):
    monkeypatch.setattr(lib, '_time', 0)
    monkeypatch.setattr(barstate, 'isconfirmed', True)
    chart = _Chart(request.param)
    yield chart
    chart.close()


_MISSING = FLAG_ROUND_EMPTY | FLAG_ROUND_SHORT


@pytest.mark.parametrize('_chart, kept', [pytest.param(barmerge.gaps_off, 1558.0, id='gaps_off'),
                                          pytest.param(barmerge.gaps_on, None, id='gaps_on')],
                         indirect=['_chart'])
def __test_overdue_bar_is_asked_for_until_it_arrives__(_chart, kept):
    """A target whose bar is late is asked for on every chart bar, and read once it is there.

    Until then ``gaps_off`` keeps the last value and ``gaps_on`` gives ``na``.
    """
    late = ny(15, 9, 30)
    assert _chart.bar(ny(14, 15, 59), value=1558.0) == (ny(14, 15, 58), 1558.0)
    assert _chart.bar(ny(15, 9, 30)) == (None, kept)
    assert _chart.bar(ny(15, 9, 31), flags=_MISSING) == (late, kept)
    assert _chart.bar(ny(15, 9, 32), value=930.0) == (late, 930.0)


@pytest.mark.parametrize('_chart', [pytest.param(barmerge.gaps_off, id='gaps_off')], indirect=True)
def __test_period_without_trades_is_asked_for_once__(_chart):
    """A target that a later bar proved empty keeps the value and starts no further round"""
    assert _chart.bar(ny(14, 15, 59), value=1558.0) == (ny(14, 15, 58), 1558.0)
    assert _chart.bar(ny(15, 9, 31), flags=FLAG_ROUND_EMPTY) == (ny(15, 9, 30), 1558.0)
    assert _chart.bar(ny(15, 9, 32)) == (None, 1558.0)
