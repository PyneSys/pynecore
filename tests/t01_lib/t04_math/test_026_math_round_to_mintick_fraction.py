"""
``math.round_to_mintick`` below a mintick of 1 rounds like ``math.round`` with a precision.

TradingView keeps the integer part and rounds only the fraction to the tick grid on the
scale ``1 / mintick``, dividing by that scale last: ``i + round(f * scale) / scale``. At
mintick 1e-5 the scale is 99999.99999999999, so the result is often one ulp off the
nearest double of the tick price. From a mintick of 1 up the whole number goes to the
grid. Measured on 2026-12-16 with runtime-built values (probes rtm1..rtm5, every column
bit-identical): CAPITALCOM:EURUSD, BINANCE:BTCUSDT, NSE:NIFTY, CME:BTC1! (all 30m). The
strategy engine's trailing stop keeps the whole-number grid at every mintick.
"""
from pynecore.lib import math, syminfo


def __test_helper_tick_pair(minmove: int, pricescale: int):
    syminfo.mintick = minmove / pricescale
    syminfo.minmove = minmove
    syminfo.pricescale = pricescale


def __test_a_five_decimal_tick_divides_by_the_reciprocal_last__():
    """At mintick 1e-5 the fraction's grid point is divided by 99999.99999999999"""
    __test_helper_tick_pair(1, 100000)
    # CAPITALCOM:EURUSD 30m: the stop levels of Gold Breakout 15M (Wild) and probe rtm1
    assert math.round_to_mintick(1.1532213) == 1.1532200000000001
    assert math.round_to_mintick(1.0606212000000002) == 1.0606200000000001
    assert math.round_to_mintick(0.3830573) == 0.38306000000000007
    assert math.round_to_mintick(0.012734067) == 0.012730000000000002
    assert math.round_to_mintick(-1.0465216) == -1.0465200000000001


def __test_the_integer_part_is_kept_apart__():
    """The integer part is added back to the rounded fraction, not rounded with it"""
    __test_helper_tick_pair(1, 100)
    # BINANCE:BTCUSDT 30m, probe rtm4: 1 + 0.57 is not the double nearest to 1.57
    assert math.round_to_mintick(1.56789918) == 1.5699999999999998
    assert math.round_to_mintick(-1.56789918) == -1.5699999999999998


def __test_a_minmove_other_than_one_uses_the_mintick_scale__():
    """With minmove 5 the fraction goes to the 0.05 grid on the scale 20"""
    __test_helper_tick_pair(5, 100)
    # NSE:NIFTY 30m, probe rtm3; `round(x / 5, 2) * 5` gives 12080.699999999999
    assert math.round_to_mintick(12080.7225) == 12080.7
    assert math.round_to_mintick(0.5272808275) == 0.55
    assert math.round_to_mintick(12202.775000000001) == 12202.8
    assert math.round_to_mintick(-12202.775000000001) == -12202.8


def __test_the_engine_tick_grid_rounds_the_whole_number__():
    """The engine's trailing-stop grid stays units * minmove / pricescale below mintick 1"""
    __test_helper_tick_pair(1, 100000)
    # TradingView's trailing stops on CAPITALCOM:EURUSD lose four Wild strategies' exact
    # quantities when rounded like the builtin
    assert math._round_to_tick_grid(1.1532213) == 1.15322
    assert math._round_to_tick_grid(-1.0465216) == -1.04652
    assert math.round_to_mintick(1.1532213) != math._round_to_tick_grid(1.1532213)


def __test_a_mintick_of_one_or_more_rounds_the_whole_number__():
    """From a mintick of 1 up the whole number goes to the grid"""
    __test_helper_tick_pair(5, 1)
    # CME:BTC1! 30m, probe rtm5
    assert math.round_to_mintick(12.3) == 10.0
    assert math.round_to_mintick(17.6) == 20.0
    assert math.round_to_mintick(95152.5) == 95155.0
    assert math.round_to_mintick(95152.4) == 95150.0
