"""
The corporate event file of a stock: what it stores and what it refuses
"""
from datetime import UTC, date, datetime, time

import pytest

from pynecore.core.corporate_events import (
    BarSpan, CorporateEvents, Dividend, Earning, EventSource, Split, events_path, load_events,
    save_events
)
from pynecore.errorcodes import InvalidDataError

__test_helper_source = EventSource('yahoo', 'AAPL', datetime(2027, 1, 1, 13, 15, tzinfo=UTC))

__test_helper_file = '''version = 1
ticker = "NASDAQ:AAPL"
timezone = "America/New_York"
currency = "USD"
open = 09:30:00

[source.dividends]
provider = "yahoo"
symbol = "AAPL"
updated = 2027-01-01T13:15:00Z

[events]
dividends = [
    { date = 2026-05-11, gross = 0.27 },
    { date = 2026-08-10, gross = 0.27, net = 0.2295 },
]
splits = []
earnings = [
    { date = 2026-07-30, time = 16:30:00, actual = 1.57, estimate = 1.43 },
    { date = 2026-10-29, when = "after_close", actual = 1.85 },
]
'''


def __test_helper_events(**changes):
    """The events of ``__test_helper_file``, given out of order.

    :param changes: Constructor arguments to replace
    :return: The events
    """
    return CorporateEvents('NASDAQ:AAPL', 'America/New_York', **{
        'currency': 'USD', 'session_open': time(9, 30),
        'sources': {'dividends': __test_helper_source},
        'events': {
            'dividends': [Dividend(date(2026, 8, 10), 0.27, 0.2295), Dividend(date(2026, 5, 11), 0.27)],
            'splits': [],
            'earnings': [Earning(date(2026, 7, 30), time(16, 30), actual=1.57, estimate=1.43),
                         Earning(date(2026, 10, 29), when='after_close', actual=1.85)],
        }, **changes})


def __test_event_file_layout__(tmp_path):
    """The file of a stock is named after its ticker and has a fixed, readable layout"""
    path = save_events(tmp_path, __test_helper_events())
    assert path == tmp_path / 'NASDAQ_AAPL.toml'
    assert path.read_text(encoding='utf-8') == __test_helper_file
    assert [p.name for p in tmp_path.glob('*.part')] == []


def __test_event_file_is_read_back__(tmp_path):
    """Reading a stored file gives the same events, oldest first"""
    events_path(tmp_path, 'NASDAQ:AAPL').write_text(__test_helper_file, encoding='utf-8')
    events = load_events(events_path(tmp_path, 'NASDAQ:AAPL'), 'NASDAQ:AAPL')
    assert events is not None
    expected = __test_helper_events()
    assert events.events == expected.events
    assert events.events['dividends'][0].date == date(2026, 5, 11)
    assert events.sources == expected.sources
    assert (events.timezone, events.currency, events.open) == ('America/New_York', 'USD', time(9, 30))


def __test_missing_event_file__(tmp_path):
    """A stock nobody downloaded events for has no file, which is not an error here"""
    assert load_events(events_path(tmp_path, 'NASDAQ:AAPL'), 'NASDAQ:AAPL') is None


@pytest.mark.parametrize(('old', 'new', 'why'), [
    pytest.param('version = 1', 'version = 2', 'format version', id='other_version'),
    pytest.param('"NASDAQ:AAPL"', '"NASDAQ:MSFT"', 'belongs to NASDAQ:MSFT', id='other_ticker'),
    pytest.param('America/New_York', 'America/Nowhere', 'Nowhere', id='unknown_timezone'),
    pytest.param('gross = 0.27 }', 'gross = "0.27" }', 'not a number', id='text_amount'),
    pytest.param('gross = 0.27 }', 'gros = 0.27 }', 'not a key', id='misspelled_key'),
    pytest.param('date = 2026-05-11', 'day = 2026-05-11', 'no `date`', id='no_date'),
    pytest.param('"after_close"', '"evening"', 'evening', id='unknown_part_of_day'),
    pytest.param('"after_close"', '"unknown"', 'session `open`', id='open_needed'),
    pytest.param('splits = []', 'splits = [{ date = 2020-08-31, numerator = 4.0 }]', 'denominator',
                 id='half_split'),
    pytest.param('splits = []', 'split = []', 'not a kind', id='misspelled_kind'),
    pytest.param('splits = []', 'splits = [', 'line', id='broken_toml'),
])
def __test_malformed_event_file__(tmp_path, old, new, why):
    """A hand-edited file with a mistake is refused with the reason, never half read"""
    assert old in __test_helper_file
    content = __test_helper_file.replace(old, new)
    if why == 'session `open`':
        content = content.replace('open = 09:30:00\n', '')
    path = events_path(tmp_path, 'NASDAQ:AAPL')
    path.write_text(content, encoding='utf-8')
    with pytest.raises(InvalidDataError) as error:
        load_events(path, 'NASDAQ:AAPL')
    assert why in error.value.message
    assert str(path) in error.value.message


def __test_second_source_keeps_the_other_kinds__(tmp_path):
    """A download replaces only the kinds it brings"""
    save_events(tmp_path, __test_helper_events())
    other = EventSource('other', 'AAPL.US', datetime(2027, 1, 2, tzinfo=UTC))
    path = save_events(tmp_path, CorporateEvents(
        'NASDAQ:AAPL', 'America/New_York', sources={'splits': other},
        events={'splits': [Split(date(2020, 8, 31), 4, 1)]}))
    events = load_events(path, 'NASDAQ:AAPL')
    assert events is not None
    before = __test_helper_events()
    assert events.events == {**before.events, 'splits': [Split(date(2020, 8, 31), 4.0, 1.0)]}
    assert events.sources == {'dividends': __test_helper_source, 'splits': other}
    assert (events.currency, events.open) == ('USD', time(9, 30))


@pytest.mark.parametrize(('new', 'why'), [
    pytest.param(CorporateEvents('NASDAQ:AAPL', 'America/New_York', events={'dividends': []}),
                 'gave no dividends', id='empty_answer'),
    pytest.param(CorporateEvents('NASDAQ:AAPL', 'Europe/London',
                                 events={'splits': [Split(date(2020, 8, 31), 4, 1)]}),
                 'timezone', id='other_timezone'),
    pytest.param(CorporateEvents('NASDAQ:AAPL', 'America/New_York', currency='EUR',
                                 events={'splits': [Split(date(2020, 8, 31), 4, 1)]}),
                 'currency', id='other_currency'),
])
def __test_contradicting_download_is_refused__(tmp_path, new, why):
    """A download that would spoil the stored events leaves the file as it was"""
    path = save_events(tmp_path, __test_helper_events())
    with pytest.raises(InvalidDataError, match=why):
        save_events(tmp_path, new)
    assert path.read_text(encoding='utf-8') == __test_helper_file


def __test_field_the_source_does_not_tell__():
    """A field no event carries is unknown, while a stock without events has an answer"""
    events = __test_helper_events(events={
        'dividends': [Dividend(date(2026, 8, 10), 0.27)], 'splits': []})
    assert events.has_field('dividends', 'gross')
    assert not events.has_field('dividends', 'net')
    assert events.has_field('splits', 'numerator')
    assert not events.has_field('earnings', 'actual')


# Measured on TradingView (2026-12-31) on the 12M chart of NASDAQ:AAPL, except the two split
# fields, which follow the same pattern
@pytest.mark.parametrize(('kind', 'field', 'expected'), [
    ('earnings', 'actual', 1.0), ('earnings', 'estimate', 4.0), ('earnings', 'standardized', 9.0),
    ('dividends', 'gross', 0.4), ('dividends', 'net', 0.1),
    ('splits', 'numerator', 2.0), ('splits', 'denominator', 1.0),
])
def __test_events_of_one_long_bar__(kind, field, expected):
    """Each field reads several events of one long bar its own way"""
    events = __test_helper_events(events={
        'earnings': [Earning(date(2025, 12, 1), time(8), 'unknown', 0.5, 0.5, 0.5),
                     Earning(date(2026, 1, 1), time(8), 'unknown', 2.0, 4.0, 8.0),
                     Earning(date(2026, 4, 1), time(8), 'unknown', 1.0, 3.0, 7.0),
                     Earning(date(2026, 7, 1), time(8), 'unknown', 3.0, 5.0, 9.0)],
        'dividends': [Dividend(date(2025, 12, 1), 0.05, 0.05), Dividend(date(2026, 1, 1), 0.3, 0.2),
                      Dividend(date(2026, 4, 1), 0.5, 0.1), Dividend(date(2026, 7, 1), 0.4, 0.3)],
        'splits': [Split(date(2025, 12, 1), 9, 9), Split(date(2026, 1, 1), 7, 1),
                   Split(date(2026, 7, 1), 2, 3)],
    })
    year_end = datetime(2026, 12, 31, 21, tzinfo=UTC).timestamp() * 1000
    span = BarSpan(year_end, year_end - 365 * 86_400_000)
    found = events.lookup(kind, field, span, gaps=True, period_of=lambda day: day.year)
    assert found == (expected, date(2026, 7, 1))
