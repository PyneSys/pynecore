"""
Market data files of any maker: columns, dates and numbers
"""
import json
import logging
import math
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from pynecore.core.aggregator import aggregate_ohlcv
from pynecore.core.data_converter import DataConverter
from pynecore.core.ohlcv import OHLCVReader, OHLCVWriter
from pynecore.core.ohlcv_fields import TimestampReader, find_columns, parse_number
from pynecore.core.ohlcv_importers import (
    infer_csv_period,
    infer_json_period,
    infer_txt_period,
    load_from_csv,
    load_from_json,
    load_from_txt,
)
from pynecore.core.syminfo import SymInfo
from pynecore.errorcodes import InvalidDataError


def __test_helper_iso(timestamp: int) -> str:
    text = (datetime(1970, 1, 1) + timedelta(milliseconds=timestamp)).isoformat(" ", "minutes")
    return text.removesuffix(" 00:00")


def __test_helper_bars(tmp_path, text: str, *, load=load_from_csv, name: str = "bars.csv"):
    """Import a file and return its bars: the time in ISO form, then the five values"""
    source_path = tmp_path / name
    source_path.write_text(text, encoding="utf-8")
    output_path = tmp_path / "bars.ohlcv"
    with OHLCVWriter(output_path, "1", truncate=True) as writer:
        load(writer, source_path, tz="UTC")
    with OHLCVReader(output_path) as reader:
        return [(__test_helper_iso(bar.timestamp), *bar[1:6]) for bar in reader]


def __test_helper_times(*texts: str, timezone=UTC) -> list[str]:
    reader = TimestampReader(texts, None, timezone)
    return [__test_helper_iso(reader.read(text)[0]) for text in texts]


def __test_helper_days(first: int, last: int, form: str) -> list[str]:
    """Numbered days (or months), each written in one form"""
    return [form.format(f"{day:02}") for day in range(first, last + 1)]


@pytest.mark.parametrize("text, expected", [
    pytest.param(
        "DATE,OPEN,HIGH,LOW,CLOSE\n"
        "12/23/2026,17.260000,17.500000,15.680000,15.680000\n"
        "12/24/2026,15.680000,15.690000,14.690000,14.820000\n",
        [("2026-12-23", 17.26, 17.5, 15.68, 15.68, 0), ("2026-12-24", 15.68, 15.69, 14.69, 14.82, 0)],
        id="cboe_without_volume",
    ),
    pytest.param(
        "Date,Close/Last,Volume,Open,High,Low\n"
        "12/24/2026,$394.40,1200,$390.00,$395.10,$389.50\n"
        "12/23/2026,$390.10,1100,$388.00,$391.00,$387.00\n",
        [("2026-12-23", 388, 391, 387, 390.1, 1100), ("2026-12-24", 390, 395.1, 389.5, 394.4, 1200)],
        id="nasdaq_newest_first",
    ),
    pytest.param(
        '"Date","Price","Open","High","Low","Vol.","Change %"\n'
        '"12/24/2026","7,434.47","7,400.00","7,440.10","7,390.00","1.23M","0.47%"\n',
        [("2026-12-24", 7400, 7440.1, 7390, 7434.47, 1230000)],
        id="investing_com",
    ),
    pytest.param(
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2026.12.24\t09:30:00\t1.1\t1.3\t1.0\t1.2\t55\t0\t3\n",
        [("2026-12-24 09:30", 1.1, 1.3, 1, 1.2, 55)],
        id="metatrader_5",
    ),
    pytest.param(
        "<TICKER>,<PER>,<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>,<OPENINT>\n"
        "AAPL.US,D,20261224,000000,1,3,1,2,9,0\n",
        [("2026-12-24", 1, 3, 1, 2, 9)],
        id="stooq",
    ),
    pytest.param(
        "Local time,Open,High,Low,Close,Volume\n24.12.2026 01:00:00.000 GMT+0100,1,3,1,2,9\n",
        [("2026-12-24", 1, 3, 1, 2, 9)],
        id="dukascopy",
    ),
    pytest.param(
        "unix,date,symbol,open,high,low,close,Volume BTC,Volume USD\n"
        "1798070400000,2026-12-24 00:00:00,BTC/USD,1,3,1,2,9,18\n",
        [("2026-12-24", 1, 3, 1, 2, 9)],
        id="cryptodatadownload",
    ),
    pytest.param(
        "Date;Open;High;Low;Close;Volume\n2026. 12. 24.;7 400,00;7 440,10;7.390,00;7434,47;12\n",
        [("2026-12-24", 7400, 7440.1, 7390, 7434.47, 12)],
        id="hungarian_excel",
    ),
    pytest.param(
        "observation_date,DGS10\n2026-12-24,5.06\n2026-12-25,\n2026-12-28,5.07\n",
        [("2026-12-24", 5.06, 5.06, 5.06, 5.06, 0), ("2026-12-28", 5.07, 5.07, 5.07, 5.07, 0)],
        id="fred_one_value_and_a_holiday",
    ),
    pytest.param(
        "snapped_at,price,market_cap,total_volume\n2026-12-24 00:00:00 UTC,2,9,7\n",
        [("2026-12-24", 2, 2, 2, 2, 7)],
        id="coingecko",
    ),
    pytest.param(
        "Time,Open,High,Low,Last,Volume\n2026-12-23,1,3,1,2,9\n"
        "\"Downloaded from a broker as of 12-27-2026\"\n",
        [("2026-12-23", 1, 3, 1, 2, 9)],
        id="note_at_the_end",
    ),
    pytest.param(
        "date,time,open,high,low,close,volume\n2026-12-24,1798070400,1,3,1,2,9\n",
        [("2026-12-24", 1, 3, 1, 2, 9)],
        id="time_column_with_whole_timestamps",
    ),
])
def __test_csv_import_reads_the_files_of_many_makers__(tmp_path, text, expected):
    """A CSV import reads the columns, dates and numbers of each maker's files as they are."""
    bars = __test_helper_bars(tmp_path, text)
    assert [bar[0] for bar in bars] == [bar[0] for bar in expected]
    for bar, wanted in zip(bars, expected, strict=True):
        assert bar[1:] == pytest.approx(wanted[1:], rel=1e-6)


def __test_txt_and_json_import_take_the_same_forms__(tmp_path):
    """TXT and JSON imports take the columns, dates and numbers a CSV import takes."""
    wanted = [("2026-12-23", 1.5, 3.5, 1.5, 2.5, 0), ("2026-12-24", 2.5, 4.5, 2.5, 3.5, 1200)]
    text = ("Date;Open;High;Low;Last;Vol.\n"
            "24/12/2026;2,5;4,5;2,5;3,5;1,2K\n23/12/2026;1,5;3,5;1,5;2,5;\n")
    assert __test_helper_bars(tmp_path, text, load=load_from_txt, name="bars.txt") == wanted
    assert infer_txt_period(tmp_path / "bars.txt") == "1D"
    # A tab at the end of a line is an empty last cell, not a missing one
    tabbed = text.replace(";", "\t")
    assert __test_helper_bars(tmp_path, tabbed, load=load_from_txt, name="bars.txt") == wanted

    records = [
        {"Date": "12/24/2026", "Open": "2.5", "High": 4.5, "Low": 2.5, "Last": 3.5, "Vol.": "1.2K"},
        {"Date": "12/23/2026", "Open": "1.5", "High": 3.5, "Low": 1.5, "Last": 2.5},
    ]
    assert __test_helper_bars(tmp_path, json.dumps(records), load=load_from_json) == wanted
    assert infer_json_period(tmp_path / "bars.csv") == "1D"


def __test_newest_first_import_keeps_the_extra_rows_aligned__(tmp_path):
    """A file with its newest row first is turned around together with its extra columns."""
    source_path = tmp_path / "bars.csv"
    source_path.write_text("Date,Open,High,Low,Close,Signal\n"
                           "12/24/2026,2,4,2,3,sell\n12/23/2026,1,3,1,2,buy\n")
    assert infer_csv_period(source_path) == "1D"
    with OHLCVWriter(tmp_path / "bars.ohlcv", "1D", truncate=True) as writer:
        load_from_csv(writer, source_path, tz="UTC", extra_csv_path=tmp_path / "bars.extra.csv")
    with OHLCVReader(tmp_path / "bars.ohlcv") as reader:
        assert [(bar.open, bar.extra_fields) for bar in reader] == [
            (1, {"Signal": "buy"}), (2, {"Signal": "sell"}),
        ]


def __test_nan_cells_stay_nan__(tmp_path):
    """A `nan` cell is the value PyneCore exports, so it is kept, not taken as no value."""
    bars = __test_helper_bars(tmp_path, "time,open,high,low,close,volume\n"
                                        "2026-12-23,nan,nan,nan,nan,nan\n2026-12-24,1,3,1,2,nan\n")
    assert len(bars) == 2
    assert all(math.isnan(value) for value in bars[0][1:])
    assert bars[1][1:5] == (1, 3, 1, 2) and math.isnan(bars[1][5])


def __test_bars_outside_their_range_are_imported_as_they_are__(tmp_path, caplog):
    """A high or low that is not the extreme is kept, and one warning counts such bars.

    The rows are from Cboe's own history of the VIX, which holds 47 of them.
    """
    source_path = tmp_path / "VIX.csv"
    source_path.write_text("DATE,OPEN,HIGH,LOW,CLOSE\n"
                           "02/07/2006,13.140000,13.670000,13.040000,13.590000\n"
                           "02/08/2006,41.600000,13.610000,12.760000,12.830000\n"
                           "02/09/2006,12.590000,13.250000,12.690000,13.120000\n")
    with caplog.at_level(logging.WARNING):
        DataConverter().convert_to_ohlcv(source_path)
    assert [record.getMessage() for record in caplog.records] == [
        "VIX.csv: bars whose high or low is not the extreme of their prices, imported as they "
        "are: 2, the first is row 3 (02/08/2006)"]
    with OHLCVReader(tmp_path / "VIX.ohlcv") as reader:
        assert [bar[1:5] for bar in reader] == [
            (13.14, 13.67, 13.04, 13.59), (41.6, 13.61, 12.76, 12.83), (12.59, 13.25, 12.69, 13.12)]


@pytest.mark.parametrize("target", ["1W", "2D"])
def __test_bars_outside_their_range_can_be_aggregated__(tmp_path, target):
    """An imported bar outside its range opens a longer bar without stopping the aggregation."""
    __test_helper_bars(tmp_path, "date,open,high,low,close\n2026-12-21,41.6,13.61,12.76,12.83\n"
                                 "2026-12-22,12.59,13.25,12.69,13.12\n")
    assert aggregate_ohlcv(tmp_path / "bars.ohlcv", tmp_path / "long.ohlcv", target)[1] == 1
    with OHLCVReader(tmp_path / "long.ohlcv") as reader:
        assert [bar[1:5] for bar in reader] == [pytest.approx((41.6, 13.61, 12.69, 13.12))]


@pytest.mark.parametrize("row, message", [
    pytest.param("2026-12-24,1,x,1,2,9", r"row 3`.*the high 'x' is not a number", id="price"),
    pytest.param("2026-12-24,1,,1,2,9", r"row 3`.*the high '' is not a number", id="empty_price"),
    pytest.param("2026-12-24,1,3,1,2,x", r"row 3`.*the volume 'x' is not a number", id="volume"),
    pytest.param("2026-02-30,1,3,1,2,9", r"row 3`.*invalid timestamp '2026-02-30'", id="no_such_day"),
    pytest.param("2026-12-22,1,3,1,2,9\n2026-12-25,1,3,1,2,9", r"row 3`.*follows", id="unordered"),
])
def __test_csv_import_names_the_row_it_cannot_read__(tmp_path, row, message):
    """A cell the import cannot read is an error that names the row and the cell."""
    with pytest.raises(InvalidDataError, match=message):
        source = f"time,open,high,low,close,volume\n2026-12-23,1,3,1,2,9\n{row}\n"
        (tmp_path / "bars.csv").write_text(source)
        infer_csv_period(tmp_path / "bars.csv", tz="UTC")
        __test_helper_bars(tmp_path, source)


def __test_columns_a_file_cannot_do_without__():
    """A file needs a time column and either four prices or one value a row."""
    with pytest.raises(ValueError, match="Timestamp column not found"):
        find_columns(["open", "high", "low", "close"])
    with pytest.raises(ValueError, match="Missing required column: high"):
        find_columns(["time", "open", "low", "close"])
    with pytest.raises(ValueError, match="Missing required column: open"):
        find_columns(["time", "symbol", "value"])
    columns = find_columns(["time", "open", "high", "low", "close", "Volume Weighted Average"])
    assert columns.volume is None


def __test_an_exact_column_name_goes_before_a_loose_one__():
    """`close` is the close even after a column that only reads like it."""
    columns = find_columns(["time", "<close>", "last", "vol", "open", "high", "low", "close", "volume"])
    assert columns.prices == (4, 5, 6, 7)
    assert columns.volume == 8


@pytest.mark.parametrize("text", [
    "2026-12-24", "2026/12/24", "2026.12.24", "2026. 12. 24.", "20261224", "12/24/2026",
    "24/12/2026", "24.12.2026", "24-12-2026", "Dec 24, 2026", "December 24 2026", "24 Dec 2026",
    "24-DEC-26", "2026-Dec-24", "12/24/26", "1798070400", "1798070400000", "1798070400000000",
    "1798070400000000000", "2026-12-24T00:00:00Z", "2026-12-24T01:00:00+01:00",
    "2026-12-24 00:00:00+00", "20261224000000", "2026-12-24T00:00:00.000000000Z",
])
def __test_forms_of_a_date__(text):
    """Every form of a date reads as the same day."""
    assert __test_helper_times(text) == ["2026-12-24"]


@pytest.mark.parametrize("text", [
    "2026-12-24 21:30", "2026-12-24T21:30:00.000Z", "12/24/2026 9:30 PM",
    "12/24/2026 09:30:00 p.m.", "20261224 213000", "20261224 2130", "20261224T213000Z",
    "2026-12-24 16:30:00-0500", "24.12.2026 22:30:00.000 GMT+0100",
])
def __test_forms_of_a_date_and_time__(text):
    """Every form of a date and time reads as the same instant."""
    assert __test_helper_times(text) == ["2026-12-24 21:30"]


@pytest.mark.parametrize("text", [
    "n/a", "31/31/2026", "2026-13-01", "2026-02-30", "2026-12-24 25:00", "12/24/2026 13:00 PM",
    "2026-12-24 noon", "2026-12-24 09:30 EST",
])
def __test_what_is_no_date_is_refused__(text):
    """A text that is no date, or names a time zone that is not the data's, is refused."""
    with pytest.raises(ValueError):
        __test_helper_times(text)


def __test_digits_are_dates_only_when_every_row_reads_as_one__():
    """Digits such as 2026 are a year only in a file where every row reads so."""
    assert __test_helper_times("2025", "2026") == ["2025-01-01", "2026-01-01"]
    assert __test_helper_times("2026-11", "2026-12") == ["2026-11-01", "2026-12-01"]
    # Minutes from the epoch: 1920, 1980 and 2040 seconds are among them
    reader = TimestampReader([str(second) for second in range(0, 3600, 60)], None, UTC)
    assert reader.read("1980") == (1_980_000, 1_980_000)


@pytest.mark.parametrize("texts", [
    pytest.param(("20251112000100", "20251112000200", "20251112000300"), id="minutes"),
    pytest.param(("20251112235900", "20251113000000", "20251113000100"), id="minutes_over_midnight"),
    pytest.param(("20251112", "20251113"), id="days"),
    pytest.param(("2025", "2026"), id="years"),
])
def __test_dates_of_digits_tell_which_row_is_the_newest__(texts):
    """A file of digit dates with the newest row first is seen as one, a minute apart too."""
    assert not TimestampReader(texts, None, UTC).newest_first
    assert TimestampReader(texts[::-1], None, UTC).newest_first


def __test_all_rows_together_tell_the_month_from_the_day__():
    """The order of month and day is the one that gives every row a date and small gaps."""
    days = __test_helper_days
    january = days(1, 31, "2026-01-{}")
    assert __test_helper_times(*days(1, 31, "01/{}/2026")) == january
    assert __test_helper_times(*days(1, 31, "{}/01/2026")) == january
    # No day above 12: the reading with the rows closest to each other
    assert __test_helper_times(*days(5, 9, "01/{}/2026")) == january[4:9]
    assert __test_helper_times(*days(5, 9, "{}/01/2026")) == january[4:9]
    assert __test_helper_times(*days(5, 9, "{}/01/2026")[::-1]) == january[4:9][::-1]
    assert __test_helper_times(*days(5, 9, "26/01/{}")) == january[4:9]
    # Months over more than a year
    months = [f"{year}-{month:02}-01" for year in (2025, 2026) for month in range(1, 13)]
    assert __test_helper_times(*(f"{day[5:7]}/01/{day[:4]}" for day in months)) == months
    assert __test_helper_times(*(f"01/{day[5:7]}/{day[:4]}" for day in months)) == months
    # Nothing tells: the month first
    assert __test_helper_times("03/04/2026 09:30", "03/04/2026 09:31") == [
        "2026-03-04 09:30", "2026-03-04 09:31"]
    # One file, one order
    with pytest.raises(ValueError, match="order"):
        __test_helper_times("12/24/2026", "25/12/2026")


def __test_dots_mean_the_day_comes_first__():
    """Monthly rows of one year written with dots are months, not the first days of January."""
    assert __test_helper_times(*__test_helper_days(1, 12, "01.{}.2026")) == \
           __test_helper_days(1, 12, "2026-{}-01")
    assert __test_helper_times("12.24.2026") == ["2026-12-24"]


def __test_a_time_zone_is_the_one_written_or_the_one_of_the_data__():
    """A written zone wins; without one, the time is read in the timezone of the data."""
    new_york = ZoneInfo("America/New_York")
    assert __test_helper_times("2026-12-24 09:30", timezone=new_york) == ["2026-12-24 14:30"]
    assert __test_helper_times("2026-12-24 09:30 UTC", timezone=new_york) == ["2026-12-24 09:30"]
    # The hour the clocks repeat
    assert __test_helper_times("2026-11-01 01:30 EDT", "2026-11-01 01:30 EST", timezone=new_york) \
        == ["2026-11-01 05:30", "2026-11-01 06:30"]
    reader = TimestampReader(["2026-12-24 09:30-05:00"], None, UTC)
    timestamp, wall_clock = reader.read("2026-12-24 09:30-05:00")
    assert timestamp - wall_clock == 5 * 3_600_000


@pytest.mark.parametrize("cell, delimiter, expected", [
    ("394.4", ",", 394.4), ("-1.5e-3", ",", -0.0015), ("1,234", ",", 1234),
    ("1,234,567.8", ",", 1234567.8), ("345.6K", ",", 345600), ("2.01B", ",", 2010000000),
    ("1.23M", ",", 1230000), ("$394.40", ",", 394.4), ("1,234", ";", 1.234),
    ("15,68", ";", 15.68), ("1.234.567,8", ";", 1234567.8), ("1,234,567", ";", 1234567),
    pytest.param("7\u00a0434,47", ";", 7434.47, id="no_break_space"),
])
def __test_forms_of_a_number__(cell, delimiter, expected):
    """A number is read with its currency, thousands separators and scale letter."""
    assert parse_number(cell, delimiter) == expected


@pytest.mark.parametrize("cell", ["empty", "x", "M", "15,68", "0,123", "1.2.3"])
def __test_what_is_no_number_is_refused__(cell):
    """A comma that separates neither thousands nor, between commas, decimals is refused."""
    with pytest.raises(ValueError, match="is not a number"):
        parse_number("" if cell == "empty" else cell, ",")


def __test_a_year_at_the_end_is_no_utc_offset__(tmp_path):
    """The year of `24-12-2026` is not taken for the timezone of the symbol."""
    source_path = tmp_path / "AAPL.csv"
    source_path.write_text("Date,Open,High,Low,Close\n23-12-2026,1,3,1,2\n24-12-2026,2,4,2,3\n")
    DataConverter().convert_to_ohlcv(source_path)
    syminfo = SymInfo.load_toml(tmp_path / "AAPL.toml")
    assert (syminfo.timezone, syminfo.period) == ("UTC", "1D")
    with OHLCVReader(tmp_path / "AAPL.ohlcv") as reader:
        assert [__test_helper_iso(bar.timestamp) for bar in reader] == ["2026-12-23", "2026-12-24"]


@pytest.mark.parametrize("delimiter", [pytest.param(",", id="comma"), pytest.param(";", id="semicolon")])
def __test_converter_takes_the_timezone_from_the_offsets__(tmp_path, delimiter):
    """The symbol's timezone comes from the offsets written, whatever separates the cells."""
    source_path = tmp_path / "AAPL.csv"
    source_path.write_text("time,open,high,low,close\n2026-12-23 09:30:00-05:00,1,3,1,2\n"
                           "2026-12-23 10:30:00-05:00,2,4,2,3\n".replace(",", delimiter))
    DataConverter().convert_to_ohlcv(source_path)
    assert SymInfo.load_toml(tmp_path / "AAPL.toml").timezone == "US/Eastern"
