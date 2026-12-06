"""
Chart-bar state installers shared by the ``time()`` timeframe and bar-offset argument tests.
"""
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo

import pynecore.lib as lib
from pynecore.lib import syminfo
from pynecore.core.syminfo import SymInfoInterval, SymInfoSession

__test_helper_NY = ZoneInfo("America/New_York")


def __test_helper_ny(y: int, mo: int, d: int, h: int, mi: int = 0) -> int:
    """Epoch milliseconds of a New York wall-clock time"""
    return int(datetime(y, mo, d, h, mi, tzinfo=__test_helper_NY).timestamp() * 1000)


def __test_helper_bar(monkeypatch, period: str, bar_ms: int, sym_type: str,
                      session_days: tuple[int, ...], start: dt_time, end: dt_time) -> None:
    """Install the state the script runner sets for one chart bar of a New York symbol"""
    monkeypatch.setattr(lib, "_script_timeframe", None)
    monkeypatch.setattr(lib, "_main_timeframe", None)
    monkeypatch.setattr(lib, "_time", bar_ms)
    monkeypatch.setattr(lib, "_datetime", datetime.fromtimestamp(bar_ms / 1000, __test_helper_NY))
    # The multi-period grid tracker is fed by the runner; without data it resolves arithmetically
    monkeypatch.setattr(lib, "_dg_mode", "")
    monkeypatch.setattr(lib, "_dg_tz", __test_helper_NY)
    monkeypatch.setattr(lib, "_dg_day", None)
    monkeypatch.setattr(syminfo, "period", period)
    monkeypatch.setattr(syminfo, "type", sym_type)
    monkeypatch.setattr(syminfo, "timezone", "America/New_York")
    monkeypatch.setattr(syminfo, "session_corrections", None, raising=False)
    # Fresh lists on every call: lib caches its per-template tables by list identity
    monkeypatch.setattr(syminfo, "_opening_hours", [
        SymInfoInterval(day=d, start=start, end=end) for d in session_days])
    monkeypatch.setattr(syminfo, "_session_starts", [
        SymInfoSession(day=d, time=start) for d in session_days])


def __test_helper_eurusd(monkeypatch, period: str, bar_ms: int) -> None:
    """CAPITALCOM:EURUSD: 17:00 -> 17:00, opening Sunday to Thursday"""
    __test_helper_bar(monkeypatch, period, bar_ms, "forex", (6, 0, 1, 2, 3),
                      dt_time(17), dt_time(17))


def __test_helper_btcusd(monkeypatch, period: str, bar_ms: int) -> None:
    """CAPITALCOM:BTCUSD: 17:00 -> 17:00, opening every day"""
    __test_helper_bar(monkeypatch, period, bar_ms, "crypto", (0, 1, 2, 3, 4, 5, 6),
                      dt_time(17), dt_time(17))


def __test_helper_gold(monkeypatch, period: str, bar_ms: int) -> None:
    """CAPITALCOM:GOLD: 18:00 -> 17:00, opening Sunday to Thursday"""
    __test_helper_bar(monkeypatch, period, bar_ms, "cfd", (6, 0, 1, 2, 3),
                      dt_time(18), dt_time(17))


def __test_helper_aapl(monkeypatch, period: str, bar_ms: int) -> None:
    """CAPITALCOM:AAPL: 09:30-16:00, Monday to Friday"""
    __test_helper_bar(monkeypatch, period, bar_ms, "stock", (0, 1, 2, 3, 4),
                      dt_time(9, 30), dt_time(16))
