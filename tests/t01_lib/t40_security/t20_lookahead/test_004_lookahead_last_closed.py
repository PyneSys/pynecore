"""
@pyne

Lookahead modes on a same-timeframe context
"""
from pynecore.lib import barmerge, close, format, plot, request, script, syminfo, timeframe


@script.indicator(title="Lookahead Modes Test", shorttitle="LM",
                  format=format.price, precision=6)
def main():
    sec_off = request.security(syminfo.ticker, timeframe.period, close)
    sec_last_closed = request.security(
        syminfo.ticker, timeframe.period, close,
        lookahead=barmerge.lookahead_last_closed,
    )
    sec_on = request.security(
        syminfo.ticker, timeframe.period, close,
        lookahead=barmerge.lookahead_on,
    )
    plot(sec_off, title="SecOff")
    plot(sec_last_closed, title="SecLastClosed")
    plot(sec_on, title="SecOn")


def __test_lookahead_modes_historical_equivalence__(csv_reader, runner, log):
    """Off / last_closed / on agree on ``close`` for a SAME-timeframe security.

    The security here is requested at ``timeframe.period`` (same TF as the
    chart), so there is no separate HTF period to step into — every lookahead
    mode resolves to the current bar's own value. This equivalence is
    lookahead-independent and holds in TradingView too. (For a genuine HTF,
    ``lookahead_on`` steps into the containing period and diverges from
    ``off`` — see ``test_018_htf_lookahead_on_containing``.)
    """
    from pynecore import lib

    compared = 0
    with csv_reader('advance_decline_ratio.csv', subdir="data") as cr:
        r = runner(
            cr,
            syminfo_override=dict(timezone="US/Eastern"),
        )
        for i, (candle, plot_values) in enumerate(r.run_iter()):
            off_val = plot_values.get('SecOff')
            llc_val = plot_values.get('SecLastClosed')
            on_val = plot_values.get('SecOn')
            off_is_na = off_val is None or isinstance(off_val, type(lib.na))
            llc_is_na = llc_val is None or isinstance(llc_val, type(lib.na))
            on_is_na = on_val is None or isinstance(on_val, type(lib.na))
            assert off_is_na == llc_is_na == on_is_na, (
                f"bar {i}: na-ness mismatch — "
                f"SecOff={off_val!r}, SecLastClosed={llc_val!r}, SecOn={on_val!r}"
            )
            if not off_is_na:
                assert off_val == llc_val == on_val, (
                    f"bar {i}: SecOff={off_val} != "
                    f"SecLastClosed={llc_val} != SecOn={on_val}"
                )
                compared += 1

    assert compared > 0, "every bar was na, so no lookahead mode was compared"
    log.info("lookahead_off / lookahead_last_closed / lookahead_on agree historically")
