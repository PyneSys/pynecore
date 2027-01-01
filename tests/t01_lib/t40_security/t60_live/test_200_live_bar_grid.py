"""
Bar grid of a live security context

Which bar of a streamed context closed last by an instant, and which one opened last,
taken from the symbol's trading hours alone.
"""
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from pynecore.core.security import LiveBarGrid
from pynecore.core.syminfo import SymInfoInterval, SymInfoSession

from ._stock_market import NEW_YORK, ny, stock_syminfo


def _forex():
    """Sunday 17:00 to Friday 17:00 New York"""
    info = stock_syminfo('FX', '60')
    info.type = 'forex'
    days = (6, 0, 1, 2, 3)
    info.opening_hours = [SymInfoInterval(day=d, start=time(17), end=time(17)) for d in days]
    info.session_starts = [SymInfoSession(day=d, time=time(17)) for d in days]
    info.session_ends = [SymInfoSession(day=(d + 1) % 7, time=time(17)) for d in days]
    return info


def _half_day():
    """The stock with a 13:00 close on Wednesday the 15th"""
    info = stock_syminfo('STK', '60')
    info.session_corrections = {
        date(2025, 1, 15): (SymInfoInterval(day=2, start=time(9, 30), end=time(13)),)}
    return info


def _wednesday(start, end):
    """The stock trading ``start`` to ``end`` on Wednesday the 15th only"""
    info = stock_syminfo('STK', '60')
    info.session_corrections = {
        date(2025, 1, 15): (SymInfoInterval(day=2, start=start, end=end),)}
    return info


def _long_day():
    return _wednesday(time(9, 30), time(18))


def _early_day():
    return _wednesday(time(8), time(18))


def _late_day():
    return _wednesday(time(11), time(16))


def _long_month_end():
    """The stock with an 18:00 close on Friday the 31st"""
    info = stock_syminfo('STK', '60')
    info.session_corrections = {
        date(2025, 1, 31): (SymInfoInterval(day=4, start=time(9, 30), end=time(18)),)}
    return info


def _suspended():
    """The stock with no session from the 6th to the 24th"""
    info = stock_syminfo('STK', '60')
    info.session_corrections = {date(2025, 1, 6) + timedelta(days=i): () for i in range(19)}
    return info


def _stock():
    return stock_syminfo('STK', '60')


@pytest.mark.parametrize('info, timeframe, asof, expected', [
    pytest.param(_stock, '60', ny(15, 9, 31), ny(14, 15, 30), id='first_minute'),
    pytest.param(_stock, '60', ny(15, 10, 30), ny(15, 9, 30), id='first_hour_closed'),
    pytest.param(_stock, '60', ny(15, 15, 59), ny(15, 14, 30), id='before_the_close'),
    pytest.param(_stock, '60', ny(15, 16), ny(15, 15, 30), id='half_hour_bar_at_the_close'),
    pytest.param(_stock, '2', ny(13, 3), ny(10, 15, 58), id='weekend'),
    pytest.param(_stock, '1D', ny(15, 15, 59), ny(14, 9, 30), id='day_open'),
    pytest.param(_stock, '1D', ny(15, 16), ny(15, 9, 30), id='day_closed'),
    pytest.param(_half_day, '60', ny(15, 15), ny(15, 12, 30), id='after_an_early_close'),
    pytest.param(_long_day, '1D', ny(15, 17), ny(14, 9, 30), id='longer_day_after_usual_close'),
    pytest.param(_long_day, '1D', ny(15, 18), ny(15, 9, 30), id='longer_day_closed'),
    pytest.param(_long_day, '1D', ny(16, 9, 31), ny(15, 9, 30), id='day_after_a_longer_day'),
    pytest.param(_early_day, '1D', ny(15, 8, 30), ny(14, 9, 30), id='early_day_before_usual_open'),
    pytest.param(_early_day, '1D', ny(15, 18), ny(15, 9, 30), id='early_day_closed'),
    pytest.param(_late_day, '1D', ny(15, 15), ny(14, 9, 30), id='late_day_open'),
    pytest.param(_late_day, '1D', ny(15, 16), ny(15, 11), id='late_day_closed'),
    pytest.param(_late_day, '60', ny(15, 11, 15), ny(14, 15, 30), id='late_day_first_hour'),
    pytest.param(_late_day, '60', ny(15, 11, 30), ny(15, 10, 30), id='late_day_usual_hour'),
    pytest.param(_late_day, '60', ny(15, 12), ny(15, 11), id='late_day_hour_from_its_open'),
    pytest.param(_late_day, '60', ny(15, 12, 30), ny(15, 11, 30), id='late_day_usual_second_hour'),
    pytest.param(_late_day, '60', ny(15, 16), ny(15, 15, 30), id='late_day_last_hour'),
    pytest.param(_late_day, '5', ny(15, 11, 5), ny(15, 11), id='late_day_open_on_the_usual_grid'),
    pytest.param(_early_day, '60', ny(15, 9), ny(15, 8), id='early_day_hour_from_its_open'),
    pytest.param(_long_month_end, '1W', ny(31, 18), ny(27, 9, 30), id='week_ends_longer'),
    pytest.param(_long_month_end, '1M', ny(31, 18), ny(1, 9, 30), id='month_ends_longer'),
    pytest.param(_suspended, '2', ny(27, 9, 30), ny(3, 15, 58), id='long_closure'),
    pytest.param(_suspended, '1D', ny(27, 9, 31), ny(3, 9, 30), id='long_closure_daily'),
    pytest.param(_forex, '60', ny(12, 17, 30), ny(10, 16), id='forex_weekend'),
    pytest.param(_forex, '60', ny(15, 0, 30), ny(14, 23), id='forex_midnight'),
])
def __test_last_closed_bar_follows_the_trading_hours__(info, timeframe, asof, expected):
    """The last closed bar is one that traded: none lies in a night, a weekend or a half-day"""
    grid = LiveBarGrid.of(info(), timeframe, NEW_YORK)
    assert datetime.fromtimestamp(grid.last_closed(asof) / 1000, NEW_YORK) \
        == datetime.fromtimestamp(expected / 1000, NEW_YORK)


def __test_last_opened_bar_of_a_closed_market_is_the_last_session_one__():
    """In the night the last opened bar is the evening's, in the session the running one"""
    grid = LiveBarGrid.of(_stock(), '60', NEW_YORK)
    assert grid.last_opened(ny(15, 3)) == ny(14, 15, 30)
    assert grid.last_opened(ny(15, 9, 45)) == ny(15, 9, 30)


def __test_only_the_slot_before_a_corrected_open_is_uncertain__():
    """A feed may have no 10:30 bar on a day that opens at 11:00; every other bar is certain"""
    grid = LiveBarGrid.of(_late_day(), '60', NEW_YORK)
    assert not grid.is_certain(ny(15, 10, 30))
    assert all(grid.is_certain(ms) for ms in (ny(14, 15, 30), ny(15, 11), ny(15, 11, 30)))
    assert LiveBarGrid.of(_late_day(), '1D', NEW_YORK).is_certain(ny(15, 11))


@pytest.mark.parametrize('forming, expected', [
    pytest.param(None, None, id='no_forming_bar'),
    pytest.param(ny(14, 15, 30), None, id='bar_of_the_day_before'),
    pytest.param(ny(15, 10, 30), True, id='the_bar_itself'),
    pytest.param(ny(15, 11, 30), True, id='next_bar_of_the_usual_grid'),
    pytest.param(ny(15, 11), False, id='bar_from_the_late_open'),
    pytest.param(ny(15, 12), False, id='second_bar_from_the_late_open'),
])
def __test_forming_bar_tells_whether_the_uncertain_slot_is_due__(forming, expected):
    """The bar a feed is forming shows its grid, and so whether its 10:30 bar will come"""
    grid = LiveBarGrid.of(_late_day(), '60', NEW_YORK)
    assert grid.is_due(ny(15, 10, 30), forming) is expected
    assert grid.is_due(ny(15, 11, 30), forming) is True


def _forex_tuesday(start, end):
    """Forex opening at 17:05, with the evening session of Tuesday the 14th corrected"""
    info = _forex()
    info.opening_hours = [h._replace(start=time(17, 5)) for h in info.opening_hours]
    info.session_starts = [s._replace(time=time(17, 5)) for s in info.session_starts]
    info.session_corrections = {date(2025, 1, 14): (SymInfoInterval(day=1, start=start, end=end),)}
    return info


def __test_early_close_leaves_a_usual_open_off_the_grid_alone__():
    """A 17:05 open on the 17:00 grid stays a certain bar on a day that only closes early"""
    grid = LiveBarGrid.of(_forex_tuesday(time(17, 5), time(13)), '60', NEW_YORK)
    assert grid.last_closed(ny(14, 18, 10)) == ny(14, 17)
    assert grid.is_certain(ny(14, 17))


def __test_slot_before_a_late_evening_open_is_uncertain__():
    """The 17:00 four-hour slot of an evening that opens at 18:00 starts in the closed market"""
    grid = LiveBarGrid.of(_forex_tuesday(time(18), time(17)), '240', NEW_YORK)
    assert grid.last_closed(ny(14, 21)) == ny(14, 17)
    assert not grid.is_certain(ny(14, 17))
    assert grid.last_closed(ny(14, 22)) == ny(14, 18)


def __test_last_opened_bar_of_a_late_day_holds_on_both_grids__():
    """The later of the bar on the usual grid and the one counted from the day's open"""
    grid = LiveBarGrid.of(_late_day(), '60', NEW_YORK)
    assert grid.last_opened(ny(15, 11)) == ny(15, 11)
    assert grid.last_opened(ny(15, 11, 45)) == ny(15, 11, 30)


def __test_symbol_without_a_schedule_keeps_the_clock_grid__():
    """Without trading hours every slot of the clock counts as a bar"""
    grid = LiveBarGrid.of(None, '60', ZoneInfo('UTC'))
    assert grid.last_closed(ny(15, 9, 31)) == ny(15, 8)
    assert grid.last_closed(ny(15, 9)) == ny(15, 8)
