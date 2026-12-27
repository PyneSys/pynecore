"""
@pyne

Weekly session tables: joining what a venue or an older saved file cut at midnight
"""
from datetime import date, datetime, time, timedelta

from pynecore.core.resampler import overnight_opens, trading_day
from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
from pynecore.core.week_sessions import DAY_SECONDS, join_cut_sessions, week_to_sessions

__test_helper_DAY_END = time(23, 59, 59)


def main():
    pass


def __test_helper_cut_forex():
    """Forex hours as earlier provider versions saved them: cut at UTC and local midnight."""
    rows = [(6, time(17, 0), time(18, 59, 59)), (6, time(19, 0), __test_helper_DAY_END)]
    for day in range(4):
        rows += [(day, time(0, 0), time(16, 59, 50)), (day, time(17, 5), time(18, 59, 59)),
                 (day, time(19, 0), __test_helper_DAY_END)]
    rows.append((4, time(0, 0), time(16, 59, 50)))
    return [SymInfoInterval(*row) for row in rows]


__test_helper_FOREX = [SymInfoInterval(day, time(17, 5), time(16, 59, 50)) for day in range(4)] + [
    SymInfoInterval(6, time(17, 0), time(16, 59, 50))]


def __test_helper_info(hours, corrections=None):
    return SymInfo(
        prefix='X', description='X', ticker='X', currency='USD', basecurrency=None, period='60',
        type='forex', volumetype='tick', mintick=0.1, pricescale=10, minmove=1, pointvalue=1.0,
        mincontract=1.0, opening_hours=hours, session_starts=[], session_ends=[],
        session_corrections=corrections or {}, timezone='America/New_York')


def __test_cut_evening_sessions_are_joined__():
    """A session cut at midnight is one row again, and its evening is the next day's."""
    joined = join_cut_sessions(__test_helper_cut_forex())
    assert joined is not None
    hours, starts, ends = joined
    assert sorted(hours) == __test_helper_FOREX
    assert SymInfoSession(6, time(17, 0)) in starts and SymInfoSession(4, time(16, 59, 50)) in ends
    monday_evening = datetime(2026, 11, 16, 20, 0).astimezone().timestamp()
    assert trading_day(monday_evening, None, overnight_opens(hours)) == date(2026, 11, 17)


def __test_tables_without_a_cut_stay__():
    """Tables without an evening session cut at midnight are left as they are.

    A whole table, a market that never closes, full weekdays, and a day session that
    closes after midnight.
    """
    full = [SymInfoInterval(day, time(0, 0), __test_helper_DAY_END) for day in range(7)]
    late = [row for day in range(5) for row in (
        SymInfoInterval(day, time(9, 0), __test_helper_DAY_END),
        SymInfoInterval(day + 1, time(0, 0), time(2, 0)))]
    for hours in (__test_helper_FOREX, full, full[:5], late, []):
        assert join_cut_sessions(hours) is None


def __test_pauseless_cut_week__():
    """A week without a pause is cut into days at the time it opens at."""
    hours = [SymInfoInterval(6, time(17, 0), __test_helper_DAY_END),
             *(SymInfoInterval(day, time(0, 0), __test_helper_DAY_END) for day in range(4)),
             SymInfoInterval(4, time(0, 0), time(17, 0))]
    joined = join_cut_sessions(hours)
    assert joined is not None
    assert sorted(joined[0]) == [SymInfoInterval(day, time(17, 0), time(17, 0)) for day in (0, 1, 2, 3, 6)]


def __test_saved_file_loads_joined__(tmp_path):
    """Loading joins a saved table and restates its dated exceptions.

    An exception moves to the date its session opens on: Wednesday 25th closes at 13:00,
    Thursday 26th trades nothing, so Friday's session opens at midnight.
    """
    early = date(2026, 11, 25)
    corrections = {
        early: (SymInfoInterval(2, time(0, 0), time(13, 0)),),
        early + timedelta(days=1): (),
    }
    path = tmp_path / 'x.toml'
    __test_helper_info(__test_helper_cut_forex(), corrections).save_toml(path)
    loaded = SymInfo.load_toml(path)
    assert sorted(loaded.opening_hours) == __test_helper_FOREX
    assert loaded.session_corrections == {
        date(2026, 11, 24): (SymInfoInterval(1, time(17, 5), time(13, 0)),),
        date(2026, 11, 25): (),
        date(2026, 11, 26): (),
        date(2026, 11, 27): (SymInfoInterval(4, time(0, 0), time(16, 59, 50)),),
    }

    # A joined table is saved and loaded as it is
    loaded.save_toml(path)
    again = SymInfo.load_toml(path)
    assert again.opening_hours == loaded.opening_hours
    assert again.session_corrections == loaded.session_corrections


def __test_week_to_sessions_joins_the_venue_pieces__():
    """Pieces cut at the venue's midnight and at the turn of its week are one session."""
    pieces = [(0, 22 * 3600), (22 * 3600 + 300, DAY_SECONDS), (DAY_SECONDS, DAY_SECONDS + 22 * 3600),
              (6 * DAY_SECONDS + 22 * 3600, 7 * DAY_SECONDS)]
    monday = datetime(2026, 11, 16)
    hours, _starts, _ends = week_to_sessions(
        pieces, lambda a, b: (monday + timedelta(seconds=a), monday + timedelta(seconds=b)))
    assert sorted(hours) == [SymInfoInterval(0, time(22, 5), time(22, 0)),
                             SymInfoInterval(6, time(22, 0), time(22, 0))]
