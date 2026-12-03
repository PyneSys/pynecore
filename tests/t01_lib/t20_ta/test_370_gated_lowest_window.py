"""
@pyne

A gated ``ta.lowest`` answers over the values of its own last calls, not the last bars.

MEASURED on TradingView (BINANCE:BTCUSDT 30m and 1D, 2026-12-03): every call site keeps
the values its calls received, one entry per chart bar, and the window is the last
``length`` of them. A bar that skips the call adds nothing, so after a gap longer than
the window the first calls still see the values from before it -- values a plain
``length``-bar window could never return. (References fetched before 2026-12 follow
TradingView's earlier ``length + 1`` ring addressed by the chart bar instead, the law
the wild-corpus script "Twin Range Filter Algo" was measured on.)

The synthetic feed here has that shape: the call is skipped for a run of bars longer
than the window, and the first calls after the gap must serve values from before it.
"""
from pynecore.lib import script, ta, bar_index, low

# A long descent, a gap-spanning plateau, then a climb: the pre-gap lows are far
# below everything the post-gap window can see on its own.
__test_helper_LOWS = [100.0 - bar for bar in range(12)] + [200.0 + bar for bar in range(24)]

# The call is skipped on these bars -- a run of 12, longer than the window itself.
SKIPPED = (12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)  # a literal, so main() stays Edge code

LENGTH = 4


@script.indicator(title="Gated lowest")
def main():
    gated = -1.0
    if bar_index not in SKIPPED:
        gated = ta.lowest(low, LENGTH)
    return {"gated": gated, "free": ta.lowest(low, LENGTH)}


def __test_helper_rows():
    from datetime import datetime, UTC
    from pynecore.types.ohlcv import OHLCV

    base_ts = int(datetime.fromisoformat("2025-01-01T00:00:00").replace(tzinfo=UTC).timestamp())
    return [OHLCV(timestamp=base_ts + bar * 1800, open=lo + 5.0, high=lo + 10.0, low=lo,
                  close=lo + 5.0, volume=10.0)
            for bar, lo in enumerate(__test_helper_LOWS)]


def __test_helper_expected_gated() -> list[float]:
    """The measured machine, spelled out independently of the implementation."""
    calls: list[float] = []
    out: list[float] = []
    for bar, lo in enumerate(__test_helper_LOWS):
        if bar in SKIPPED:
            out.append(-1.0)
            continue
        calls.append(lo)
        if bar < LENGTH - 1:
            out.append(float("nan"))
            continue
        out.append(min(calls[-LENGTH:]))
    return out


def __test_gated_lowest_reads_its_last_calls__(runner):
    """ After the gap the window still holds the lows of the last calls before it """
    expected = __test_helper_expected_gated()
    for bar, (_candle, plot) in enumerate(runner(iter(__test_helper_rows())).run_iter()):
        value = plot["gated"]
        want = expected[bar]
        if want != want:
            assert value != value, f"bar {bar}: expected na, got {value}"
            continue
        assert value == want, f"bar {bar}: expected {want}, got {value}"


def __test_gap_serves_values_no_plain_window_could__(runner):
    """ The pre-gap calls are the whole point: the ungated call never sees them """
    differed = 0
    for bar, (_candle, plot) in enumerate(runner(iter(__test_helper_rows())).run_iter()):
        if bar in SKIPPED:
            continue
        gated, free = plot["gated"], plot["free"]
        if gated == gated and free == free and gated != free:
            differed += 1
            assert gated < free, f"bar {bar}: a pre-gap low can only be lower here"
    assert differed >= LENGTH - 1, f"the gap must colour at least the next window ({differed})"


def __test_ungated_lowest_is_the_plain_window__(runner):
    """ Control: with no gate the window is exactly the last ``length`` bars """
    for bar, (_candle, plot) in enumerate(runner(iter(__test_helper_rows())).run_iter()):
        value = plot["free"]
        if bar < LENGTH - 1:
            assert value != value, f"bar {bar}: expected na, got {value}"
            continue
        assert value == min(__test_helper_LOWS[bar - LENGTH + 1:bar + 1]), f"bar {bar}: {value}"
