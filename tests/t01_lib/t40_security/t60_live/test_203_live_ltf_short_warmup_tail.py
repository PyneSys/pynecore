"""
@pyne

Live lower timeframe started after a short last bar

A live run started within the nominal span of a session's shortened last intrabar, which
has closed with the session.
"""
from pynecore.lib import array, close, plot, request, script


@script.indicator(title="Live LTF short tail", shorttitle="LLST")
def main():
    vals = request.security_lower_tf("EXCH:STK", "60", close)
    plot(array.size(vals), "n")
    plot(array.last(vals), "last")


def __test_closed_short_last_intrabar_of_the_warmup_stays__(script_path, module_key, tmp_path):
    """A warmup's last intrabar that closed with its session is in the array at once.

    The session ended a minute before the start with a five-minute stub of an hourly bar.
    By its nominal hour the stub looked unfinished, left the warmup, and the chart waited
    for the stream to send it again.
    """
    from datetime import datetime, timedelta, UTC
    from pynecore.core.syminfo import SymInfoInterval, SymInfoSession
    from ._stock_market import SHORTEST_WAIT_SECONDS, run, stock_syminfo

    session_end = datetime.now(UTC).replace(second=0, microsecond=0) - timedelta(minutes=1)
    # The offset that puts the session around noon, so that it never crosses a midnight
    offset = 12 - session_end.hour
    local_end = session_end + timedelta(hours=offset)
    local_start = local_end - timedelta(hours=1, minutes=5)

    def info_of(ticker, period):
        info = stock_syminfo(ticker, period)
        info.timezone = f"UTC{offset:+d}"
        info.opening_hours = [SymInfoInterval(day=d, start=local_start.time(),
                                              end=local_end.time()) for d in range(7)]
        info.session_starts = [SymInfoSession(day=d, time=local_start.time()) for d in range(7)]
        info.session_ends = [SymInfoSession(day=d, time=local_end.time()) for d in range(7)]
        return info

    today = int((session_end - timedelta(hours=1, minutes=5)).timestamp() * 1000)
    hour, day = 3_600_000, 86_400_000
    rows, took = run(
        script_path, module_key, tmp_path, live=True, chart=info_of("CHART", "1D"),
        chart_opens=[today - day, today], history=2, warmup_until=today + day,
        syminfo_of=info_of,
        feeds={"STK:60": {today - day: 1.0, today - day + hour: 2.0,
                          today: 3.0, today + hour: 4.0}})

    assert [(r["n"], r["last"]) for r in rows] == [(2, 2.0), (2, 4.0)]
    assert took < SHORTEST_WAIT_SECONDS
