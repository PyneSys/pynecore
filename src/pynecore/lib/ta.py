"""
@pyne lib
"""
from typing import TypeVar, cast, TYPE_CHECKING

if TYPE_CHECKING:
    from pynecore.types.type_checker import *

import builtins
import math
import heapq

from collections import deque

from ..types import (Series, Persistent, IBPersistent, NA, PyneFloat, PyneInt, PyneBool,
                     na_float)
from ..types.na import na_int
from ..errorcodes import (ArgumentNegativeError as _ArgumentNegativeError,
                     ArgumentNotPositiveError as _ArgumentNotPositiveError,
                     PercentageOutOfRangeError as _PercentageOutOfRangeError)
from ..core.module_property import module_property, module_function_property
from pynecore.core.overload import overload

from ..core import safe_convert
from ..core.series import SeriesImpl as _SeriesImpl
# Pine's absolute comparison tolerance. Only the builtins MEASURED to compare
# tolerantly use it (see core/pine_compare.py); the bit-exact ones must not.
from ..core.pine_compare import EPSILON as _EPSILON

# We need to use this kind of import to make transformer work. ``_last_close`` is
# deliberately outside ``lib.__all__``: that list is the public Pine surface, and this
# is a runner internal, like ``_time`` or ``_script``.
# noinspection PyProtectedMember
from pynecore.lib import (open, high, low, close, volume, hl2, hlc3, bar_index, array, session,
                          max_bars_back, math as lib_math, _last_close)

TFIB = TypeVar('TFIB', float, int, bool)
TFI = TypeVar('TFI', float, int)

__all__ = [
    "accdist",
    "alma",
    "atr",
    "barssince",
    "bb",
    "bbw",
    "cci",
    "change",
    "cmo",
    "cog",
    "correlation",
    "cross",
    "crossover",
    "crossunder",
    "cum",
    "dev",
    "dmi",
    "ema",
    "falling",
    "highest",
    "highestbars",
    "hma",
    "iii",
    "kc",
    "kcw",
    "linreg",
    "lowest",
    "lowestbars",
    "macd",
    "max",
    "median",
    "mfi",
    "min",
    "mode",
    "mom",
    "nvi",
    "obv",
    "percentile_linear_interpolation",
    "percentile_nearest_rank",
    "percentrank",
    "pivot_point_levels",
    "pivothigh",
    "pivotlow",
    "pvi",
    "pvt",
    "range",
    "rci",
    "rising",
    "rma",
    "roc",
    "rsi",
    "sar",
    "sma",
    "stdev",
    "stoch",
    "supertrend",
    "swma",
    "tr",
    "tsi",
    "valuewhen",
    "variance",
    "vwap",
    "vwma",
    "wad",
    "wma",
    "wpr",
    "wvad"
]

#
# Helper functions
#

#
# Indicators
#

@module_property
def accdist() -> PyneFloat:
    """
    Accumulation/Distribution index
    A/D = ((Close - Low) - (High - Close)) / (High - Low) * Volume + Previous A/D

    :return: Accumulation/Distribution index
    """
    ad: Persistent[float] = 0.0

    mfm = ((close - low) - (high - close)) / (high - low)
    mfv = mfm * volume
    if mfv == mfv:
        ad += mfv

    return ad


def alma(series: Series[float], length: int, offset: float = 0.85, sigma: float = 6.0, floor=False) \
        -> PyneFloat:
    """
    Calculate the Arnaud Legoux Moving Average (ALMA) of the source series with the given length.

    Fun fact: ALMA means "soul" in latin and Spanish, and Portugese.
              It means "apple" in Hungarian, Finnish, and Estonian.
              It means "take it" in Turkish.
              It means "water" in Arabic.
              It means "apple tree" in Georgian.
              ...

    :param series: The source series
    :param length: The length of the ALMA
    :param offset: The offset of the ALMA
    :param sigma: The sigma value of the ALMA
    :param floor:  Specifies whether the offset calculation is floored before ALMA is calculated. Default value is false
    :return: The ALMA of the source series
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.alma', parameter='length', value=length)
    if not (series == series):  # is_na_arg
        return na_float
    length = int(length)

    # Use persistent weights to avoid recalculation
    weights: Persistent[list[float]] = []

    # Calculate weights only once. TradingView PREMULTIPLIES: each Gaussian weight
    # is divided by the norm up front, and the dot product accumulates oldest
    # sample first with NO final division (probe ``alma_probe``, BINANCE:BTCUSDT
    # 30m, 28774 bars: this form is bit-exact on all four measured parameter sets
    # — lengths 3/9/21/5, floored offset included — while the sum-then-divide form
    # and every summation-order variant of it miss thousands of bars by 1-3 ULP).
    # The Gaussian is Pine's runtime ``math.exp``, the JVM intrinsic, not the
    # platform's ``exp``: an impulse source prints every normalized weight, and
    # all 275 of 11 parameter sets match it bit for bit (probe ``almapm``,
    # CAPITALCOM:EURUSD 60), where the platform's missed 28 of them.
    if not weights:
        m = offset * (length - 1) if not floor else math.floor(offset * (length - 1))
        s = length / sigma
        weights = [lib_math.exp(-1 * ((i - m) * (i - m)) / (2 * (s * s))) for i in builtins.range(length)]
        norm = 0.0
        for w in weights:
            norm += w
        weights = [w / norm for w in weights]

    summ = 0.0
    for i, w in enumerate(weights):
        summ += series[length - i - 1] * w
    return summ


def atr(length: int) -> PyneFloat:
    """
    Calculate Average True Range (ATR) of the source series with the given length.

    :param length: The length of the ATR
    :return: The ATR of the source series
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.atr', parameter='length', value=length)
    return rma(tr(True), length)


def barssince(condition: bool) -> PyneInt:
    """
    Calculate the number of bars since the condition was true.

    :param condition: The condition to check
    :return: The number of bars since the condition was true
    """
    counter: Persistent[int] = -1
    if condition:
        counter = 0
    elif counter == -1:
        return na_int
    else:
        counter += 1
    # A Pine int is a double at runtime
    return cast(PyneInt, float(counter))


def bb(series: float, length: int, mult: float | int) -> tuple[PyneFloat, PyneFloat, PyneFloat]:
    """
    Calculate the Bollinger Bands (BB) of the source series with the given length and multiplier.

    :param series: The source series
    :param length: The length of the BB
    :param mult: The multiplier of the BB
    :return: The Bollinger Bands (BB) of the source series
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.bb', parameter='length', value=length)
    if not mult > 0:
        raise _ArgumentNotPositiveError(function='ta.bb', parameter='mult', value=mult)

    std_dev = stdev(series, length)

    middle = sma(series, length)

    if not (middle == middle):
        return na_float, na_float, na_float
    std_dev *= mult
    return middle, middle + std_dev, middle - std_dev


def bbw(series: float, length: int, mult: float | int) -> PyneFloat:
    """
    Calculate the Bollinger Bands Width (BBW) of the source series with the given length and multiplier.

    :param series: The source series
    :param length: The length of the BBW
    :param mult: The multiplier of the BBW
    :return: The Bollinger Bands Width (BBW) of the source series
    """
    b, h, l = bb(series, length, mult)
    if not (b == b) or b == 0.0:
        return na_float
    return ((h - l) / b) * 100


def cci(source: float, length: int) -> PyneFloat:
    """
    Calculate the Commodity Channel Index (CCI) of the source series with the given length.

    :param source: The source series
    :param length: The length of the CCI
    :return: The Commodity Channel Index (CCI) of the source series
    """
    mean = sma(source, length)
    mdev = dev(source, length, _mean=mean)
    if not (mdev == mdev):
        return na_float
    return (source - mean) / (0.015 * mdev)


def change(source: Series[TFIB], length: int = 1) -> TFIB:
    """
    Calculate a simple change with respect to the given bar offset.

    :param source: The source series
    :param length: The offset in bars
    :return: The change from source to source[length]
    """
    # The difference is exact: TradingView subtracts the raw doubles and does not
    # quantize the result (probe m554, measured at a base small enough for a 1e-15
    # step to be representable -- ``ta.change`` reproduced it bit for bit). Dust
    # below Pine's 1e-10 comparison tolerance is absorbed by the comparison
    # operators, not by this function.
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.change', parameter='length', value=length)
    length = int(length)
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK
    first_bar: Persistent[int] = -1
    # Grow the buffer so ``source[length]`` stays addressable for lengths beyond the
    # per-series default max_bars_back (500); otherwise it reads na and the change is na.
    # The resize is monotonic: a series ``length`` that dips low must not shrink the
    # buffer, or the history a later increase needs would already be gone.
    if length > capacity:
        capacity = length
        max_bars_back(source, capacity)
    if first_bar < 0:
        first_bar = int(bar_index)

    prev_val = source[length]  # noqa

    if not (source == source):  # is_na_arg
        # type(source) would be the NA class itself — keep the source sentinel's type
        return source
    if not (prev_val == prev_val):
        return NA(type(source))
    if isinstance(source, bool):
        # A bool history reads the bool na before the bar exists, and under the
        # two-state bool that na is a plain false no na test can tell from a
        # stored false. The missing bars are counted instead: TradingView
        # answers false (v6) and na (v5) until ``source`` has ``length`` bars
        # of history (measured, CAPITALCOM:EURUSD 60). The history is one
        # entry per bar from the first call on, filled through skipped bars,
        # so the bar distance is exactly the series' depth.
        if int(bar_index) - first_bar < length:
            return NA(bool)
        return source != prev_val
    return cast(TFIB, source - prev_val)  # noqa


def cmo(series: float, length: int) -> PyneFloat:
    """
    Calculate the Chande Momentum Oscillator (CMO) of the source series with the given length.

    The momentum sign test is tolerant: a momentum below the float comparison
    tolerance in magnitude lands in the up bucket, so a sub-tolerance zig-zag
    collapses both sums to zero and the result is na.

    :param series: The source series
    :param length: The length of the CMO
    :return: The Chande Momentum Oscillator (CMO) of the source series
    """
    momentum = change(series)
    if not (momentum == momentum):
        return na_float
    # Tolerant sign test, measured on TradingView (probe m548)
    rising_momentum = momentum >= -_EPSILON
    sum1 = lib_math.sum(momentum if rising_momentum else 0.0, length)
    sum2 = lib_math.sum(0.0 if rising_momentum else -momentum, length)
    total = sum1 + sum2
    if total == 0.0:
        # Both buckets empty (a flat window, or a sub-tolerance zig-zag that
        # cancels): TradingView's 0/0 is nan, so the oscillator is na
        return na_float
    return 100 * (sum1 - sum2) / total


def cog(source: Series[float], length: int) -> PyneFloat:
    """
    Calculate the Center of Gravity (COG) of the source series with the given length.

    :param source: The source series
    :param length: The length of the COG
    :return: The Center of Gravity (COG) of the source series
    """
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``.
    length = int(length)
    count: Persistent[int] = 0
    val: Persistent[float] = na_float
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK

    # MEASURED (2026-10-29, CAPITALCOM:BTCUSD 5m, 20871 bars bit-exact): the
    # denominator is the rolling ``math.sum`` machine and the numerator is a plain
    # newest-first loop ``sum(source[i] * (i + 1))`` over the window, the reference
    # implementation of the Pine documentation; carrying the numerator as a rolling
    # recurrence instead lands one ulp away on nearly every bar. The machine must
    # advance on every bar, na bars included, so it runs before any early return.
    summ = lib_math.sum(source, length)

    if not (source == source):  # is_na_arg
        # An NA bar leaves the window unchanged; hold the last full value
        # (still NA while warming up)
        return na_float if count < length else val

    # NA values are NOT stored in the buffer, only skipped, so ``src[i]`` indexes
    # past NA gaps to the true values still inside the window.
    src: Series[float] = source
    # Grow the na-compacted buffer so ``src[length - 1]`` stays addressable for
    # lengths beyond the per-series default max_bars_back (500). The resize is
    # monotonic: a series ``length`` that dips low must not shrink the buffer, or
    # the history a later increase needs would already be gone.
    if length > capacity:
        capacity = length
        max_bars_back(src, capacity)

    # Warming up phase — only non-NA samples advance the window
    if count < length:
        count += 1
        if count < length:
            return na_float

    num = 0.0
    for i in builtins.range(length):
        num += src[i] * (i + 1)
    val = -num / summ
    return val


def correlation(source1: Series[float], source2: Series[float], length: int) -> PyneFloat:
    """
    Calculate the correlation of the source series with the given length.

    A covariance within the float comparison tolerance of zero makes the result 0.0, even
    for otherwise strongly correlated sources. The same tolerance decides the degenerate
    cases: a constant source stays na, while ``length == 1`` is 0.0 from the first bar.

    :param source1: The first source series
    :param source2: The second source series
    :param length: The length of the correlation
    :return: The correlation of the source series
    """
    # Measured law (probes m557, 27.8k bars each, real, synthetic and
    # catastrophic-cancellation sources, na gaps, lengths 1/2/3/5/14/20, every
    # displayed bar bit-identical): with the exact rolling-sum machine over both
    # sources, their product and their squares, TradingView computes
    #   cov = sxy / length - mx * my
    #   vx  = max(0, sx2 / length - mx * mx), likewise vy -- the clamp ``variance`` uses
    #   cov / sqrt(vx * vy), ONE square root over the product; two separate roots
    #   differ by one ulp on roughly 40% of the bars.
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.correlation', parameter='length',
                                        value=length)
    length = int(length)

    # All five rolling machines must advance on every bar (na bars included), so
    # they run before any early return.
    sx = lib_math.sum(source1, length)
    sy = lib_math.sum(source2, length)
    sxy = lib_math.sum(source1 * source2, length)
    sx2 = lib_math.sum(source1 * source1, length)
    sy2 = lib_math.sum(source2 * source2, length)
    if not (sx == sx and sy == sy and sxy == sxy and sx2 == sx2 and sy2 == sy2):
        return na_float

    mx = sx / length
    my = sy / length
    cov = sxy / length - mx * my
    # Measured on scaled-down sources: a pair correlated at 0.95 still reports 0.0
    # once its covariance is scaled below the tolerance, and the switch sits exactly
    # at that bound (0.0 up to 9.99999e-11, a real value from 1.00001e-10). This is
    # also why ``length == 1`` is 0.0 -- there the covariance cancels exactly.
    if -_EPSILON <= cov <= _EPSILON:
        return 0.0

    # A constant source clamps its variance to zero, so the quotient stays na
    var_product = (builtins.max(0.0, sx2 / length - mx * mx)
                   * builtins.max(0.0, sy2 / length - my * my))
    if var_product == 0.0:
        return na_float
    return cov / math.sqrt(var_product)


# noinspection PyUnusedLocal
def cross(source1: float, source2: float) -> PyneBool:
    """
    Check if the source series crossed over or under the given series.

    :param source1: The first source series
    :param source2: The second source series
    :return: True if the source series crossed over the given series
    """
    # Measured: ``ta.cross`` is NOT ``crossover or crossunder``. It remembers the
    # last TOLERANTLY-unequal relation in a three-state armed flag and fires only on
    # a STRICT jump out of it. Unlike crossover/crossunder, whose armed state starts
    # engaged (they fire on the first jump out of a from-the-start equality plateau),
    # cross starts UNARMED: with no prior strict relation there is no direction to
    # cross, so a from-the-start equality plateau never fires either way. An equality
    # run (|diff| <= EPSILON) preserves the armed direction, so a strict relation
    # before the plateau still arms the jump after it. Probes U/D/E/F/G/H/I on
    # BINANCE:BTCUSDT 30m, 2026-08.
    armed: Persistent[int] = 0  # 0 unarmed, -1 last strictly below, +1 last strictly above
    # A bar with an na source is a bool na (false under the two-state bool) and
    # leaves the state alone: TV compares against the last bar where both sources
    # were defined, so na gaps must not reset it
    if not (source1 == source1 and source2 == source2):
        return NA(bool)
    res = (armed < 0 and source1 > source2) or (armed > 0 and source1 < source2)
    diff = source1 - source2
    if diff < -_EPSILON:
        armed = -1
    elif diff > _EPSILON:
        armed = 1
    return res


# noinspection PyUnusedLocal
def crossover(source1: float, source2: float) -> PyneBool:
    """
    Check if the source series crossed over the given series.

    :param source1: The first source series
    :param source2: The second source series
    :return: True if the source series crossed over the given series
    """
    # Measured EXACT rule (no tolerance, immediate previous bar only): fire when
    # source1 was at or below source2 on the last bar where both were defined and
    # is STRICTLY above now -- a 5e-11 step at the previous bar both fires and
    # blocks, so the comparison is raw, not tolerant. A from-the-start equality
    # plateau AND an equality run entered from above both arm the jump (probes
    # S1-S9 on BINANCE:BTCUSDT 30m, 2026-08); crossover has no armed direction to
    # lose, unlike ta.cross. With no previous relation to compare against there is
    # no cross, so the first defined bar yields false.
    was_le: Persistent[bool] = False
    # A bar with an na source is a bool na (false under the two-state bool) and
    # leaves the state alone: TV compares against the last bar where both sources
    # were defined, so na gaps must not reset it
    if not (source1 == source1 and source2 == source2):
        return NA(bool)
    res = source1 > source2 and was_le
    was_le = source1 <= source2
    return res


# noinspection PyUnusedLocal
def crossunder(source1: float, source2: float) -> PyneBool:
    """
    Check if the source series crossed under the given series.

    :param source1: The first source series
    :param source2: The second source series
    :return: True if the source series crossed under the given series
    """
    # Measured EXACT rule, the mirror of crossover: fire when source1 was at or
    # above source2 on the last defined bar and is STRICTLY below now.
    was_ge: Persistent[bool] = False
    if not (source1 == source1 and source2 == source2):
        return NA(bool)
    res = source1 < source2 and was_ge
    was_ge = source1 >= source2
    return res


def cum(source: Series[float | int]) -> PyneFloat:
    """
    Calculate the cumulative sum of the source series.

    :param source: The source series
    :return: The cumulative sum of the source series
    """
    if not (source == source):  # is_na_arg
        return na_float
    var: Persistent[float] = 0.0
    var += source
    return var


# The slice + ``oldest`` read on ``source`` looks ill-typed only because
# ``Series[T]`` erases to ``T`` for the IDE; it is a series under the transform.
# noinspection PyUnresolvedReferences,PyTypeChecker
def dev(source: Series[float], length: int, _mean: PyneFloat | None = None) -> PyneFloat:
    """
    Calculate the Mean Absolute Deviation (MAD) of the source series with the given length.

    :param source: The source series
    :param length: The length of the MAD calculation
    :param _mean: The mean value of the source series, if it is already calculated
    :return: The mean absolute deviation of the source series
    """
    # Bit-exact with Pine (measured, probes m556): TradingView computes the plain
    # newest-first loop ``sum(abs(source[i] - sma)) / length`` -- exactly the shape
    # below with the exact rolling-sum sma.
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.dev', parameter='length', value=length)
    if length == 1:
        return 0.0
    length = int(length)
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK
    # The loop below reads ``source[length - 1]``; grow the buffer so that index
    # stays addressable for lengths beyond the per-series default max_bars_back. The
    # resize is monotonic: a series ``length`` that dips low must not shrink the
    # buffer, or the history a later increase needs would already be gone.
    if length > capacity:
        capacity = length
        max_bars_back(source, capacity)

    mean = _mean if _mean is not None else sma(source, length)
    if not (mean == mean):
        return na_float

    # Newest-first walk over the raw window list: bit-identical to per-element
    # ``source[i]`` reads, but the list walk is several times cheaper -- the
    # ``__getitem__`` call, not the arithmetic, dominates here.
    summ = 0.0
    for y in builtins.reversed(source[0:length].oldest):
        summ += abs(y - mean)

    return summ / length


# noinspection PyPep8Naming
def dmi(diLength: int, adxSmoothing: int) -> tuple[PyneFloat, PyneFloat, PyneFloat]:
    """
    Calculate the Directional Movement Index (DMI) of the source series with the given DI length and ADX smoothing.

    :param diLength: The length of the DI
    :param adxSmoothing: The smoothing of the ADX
    :return: Tuple of three DMI series:
             - Positive Directional Movement (+DI)
             - Negative Directional Movement (-DI)
             - Average Directional Movement Index (ADX)
    """
    if not diLength > 0:
        raise _ArgumentNotPositiveError(function='ta.dmi', parameter='diLength', value=diLength)
    if not adxSmoothing > 0:
        raise _ArgumentNotPositiveError(function='ta.dmi', parameter='adxSmoothing',
                                        value=adxSmoothing)
    up = change(high)
    down = -change(low)
    # All three rolling averages must be entered on EVERY bar, the first one
    # included. ``tr`` carries the previous close in its own per-call-site slot,
    # so a bar it is not called on is a bar it never sees: entering it first at
    # bar 1 leaves that slot na and the true range there degrades to high - low,
    # which then seeds the average. MEASURED on TradingView (CAPITALCOM:EURUSD 60,
    # 22396 bars): the denominator of ``ta.dmi`` is ``rma`` over a true range that
    # is na on the first bar and exact from the second on -- ``tr()``, not
    # ``tr(true)``, so it differs from ``ta.atr(diLength)`` for the whole run
    # (240 bars still above 1e-12 apart). The directional movements stay na on
    # that bar for the same reason ``ta.change`` is na there.
    input_na = not (up == up) or not (down == down)
    a = rma(tr(), diLength)
    # The directional-movement selection compares TOLERANTLY, like Pine's own
    # operators: MEASURED on TradingView (CAPITALCOM:EURUSD 60), a bar whose high
    # and low moved by the same quantized amount produces no directional movement
    # at all, even though the two differences land ~1e-18 apart in float. A strict
    # ``>`` picks a movement there and the smoothed result stays off for hundreds
    # of bars (1324 of 22396 above 1e-12).
    plus_dm = na_float if input_na else (up if (up - down > _EPSILON and up > _EPSILON) else 0.0)
    minus_dm = na_float if input_na else (down if (down - up > _EPSILON and down > _EPSILON) else 0.0)
    p = rma(plus_dm, diLength)
    m = rma(minus_dm, diLength)
    if not (a == a) or not (p == p) or not (m == m) or a == 0.0:
        return na_float, na_float, na_float
    p = 100 * p / a
    m = 100 * m / a
    summ = p + m
    adx = rma(abs(p - m) / (summ if summ != 0.0 else 1.0), adxSmoothing) * 100
    return p, m, adx


def ema(source: PyneFloat, length: int) -> PyneFloat:
    """
    Calculate the Exponential Moving Average (EMA) of the source series with the given length.

    The average is seeded with :func:`sma` over the same length. na bars are skipped
    whole: the result is na there and the state does not advance, so the average always
    sees the last ``length`` non-na values. Length 1 is not the identity: it still runs the
    step, so a source much smaller than the previous value comes back rounded.

    :param source: The source series
    :param length: The length of the EMA
    :return: The Exponential Moving Average (EMA) of the source series
    """
    # Measured law (probes m558, 27.8k bars each, lengths 2/5/9/14/21/50/200, every
    # displayed bar bit-identical): alpha = 2 / (length + 1) and the step is
    # ``prev + alpha * (source - prev)``. The algebraically equal
    # ``alpha * source + (1 - alpha) * prev`` drifts from TradingView on more than half
    # of the bars, and so does ``alpha * source + prev - alpha * prev``. The seed is the
    # na-compacted sma on the bar where that sma first exists.
    # Length 1 runs the same step, it is NOT the identity: ``prev + 1.0 * (source - prev)``
    # loses bits when ``|source|`` is much smaller than ``prev``, and TradingView keeps that
    # loss (measured on CAPITALCOM:EURUSD 30: after 1e20 a source of 1.0 gives 0.0).
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.ema', parameter='length', value=length)
    length = int(length)

    if not (source == source):  # is_na_arg
        return na_float

    alpha: Persistent[float] = 2 / (length + 1)
    last_val: Persistent[float] = na_float

    # Use SMA at warming stage
    if not (last_val == last_val):
        last_val = sma(source, length)
        return last_val

    # Warmed result
    last_val = last_val + alpha * (source - last_val)
    return last_val


# noinspection PyUnusedLocal
def falling(source: float, length: int) -> bool:
    """
    Test if the source series is now falling for length bars long.

    The fall test is tolerant: a step smaller than the float comparison tolerance
    does not count as falling.

    :param source: The source series
    :param length: The length of the falling test
    :return: True if the source series is falling for length bars long
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.falling', parameter='length', value=length)
    length = int(length)

    last_val: Persistent[float] = na_float
    counter: Persistent[int] = 0

    if not (last_val == last_val):
        last_val = source
        return False

    # Tolerant step test, measured on TradingView (probe m547)
    if last_val - source > _EPSILON:
        counter += 1
    else:
        counter = 0

    last_val = source
    return counter >= length


# A window reaching this far back is longer than any chart history TradingView
# serves, so trimming beyond it never changes a result; it only keeps a live feed
# from growing the buffer without bound.
_SERIES_WINDOW_HISTORY = 100_000


# The IDE findings here are ``@pyne`` transform artifacts: ``Persistent`` writes
# look unused because they are read on the NEXT call.
# noinspection PyUnusedLocal
def _series_window_extreme(source: float, length: int, is_max: bool, _bars: bool, _tuple: bool,
                           _check_eq: bool) -> PyneFloat:
    """
    The ``ta.highest`` / ``ta.lowest`` machine for a ``series`` length.

    MEASURED LAW (BINANCE:BTCUSDT 30m, probes over 30657 bars, every value matched):
    TradingView sizes the ``length + 1`` ring of ``highest``/``lowest`` only when the
    length is known before the first bar -- a const, input or simple value. A
    ``series`` length takes the generic series path instead: one slot per chart
    bar, a bar that skips the call FORWARD-FILLS the value of the last call, and the
    whole history stays readable, so a length growing from 10 to 10000 on bar 25000
    answers over the true 10000 bars. The qualifier is the switch, not the value: a
    series length that is 8 on every bar still forward-fills. An na input resets the
    window exactly like the ring machine does.

    :param source: The value of this call
    :param length: The window length
    :param is_max: True for ``highest``, False for ``lowest``
    :param _bars: Return the bar offset of the extreme instead of its value
    :param _tuple: Return ``(value, offset)``
    :param _check_eq: Keep the NEWEST of equal extremes (pivot detection)
    :return: The extreme, its offset, or both
    """
    bi = int(bar_index)
    history: Persistent[list[float]] = []
    first_bar: Persistent[int] = 0
    last_bar: Persistent[int] = -1
    reset_bar: Persistent[int] = -1
    kept: Persistent[float] = na_float
    kept_bar: Persistent[int] = -1
    prev_length: Persistent[int] = 0

    if last_bar < 0:
        first_bar = bi
        history.append(source)
    elif bi > last_bar:
        carried = history[-1]
        for _ in builtins.range(bi - last_bar - 1):
            history.append(carried)
        history.append(source)
        if len(history) > 2 * _SERIES_WINDOW_HISTORY:
            dropped = len(history) - _SERIES_WINDOW_HISTORY
            del history[:dropped]
            first_bar += dropped
    else:
        # Another call on the same bar (a loop) rewrites the bar's slot
        history[-1] = source
    last_bar = bi

    if not (source == source):
        reset_bar = bi
        kept = na_float
        kept_bar = -1
        if bi < length - 1:
            return na_float if not _tuple else (na_float, na_float)  # type: ignore[return-value]
        if _bars:
            return 0.0
        if _tuple:
            return na_float, 0.0  # type: ignore[return-value]
        return na_float

    if (not (kept == kept) or (source > kept if is_max else source < kept)
            or (_check_eq and kept == source)):
        kept = source
        kept_bar = bi

    oldest = bi - length + 1
    if oldest <= reset_bar:
        oldest = reset_bar + 1
    if oldest < first_bar:
        oldest = first_bar
    grown = length > prev_length
    prev_length = length
    if kept_bar < oldest or grown:
        kept = source
        kept_bar = bi
        for b in builtins.range(bi - 1, oldest - 1, -1):
            s = history[b - first_bar]
            if s > kept if is_max else s < kept:
                kept = s
                kept_bar = b
            elif not _check_eq and s == kept:
                kept_bar = b

    if bi < length - 1:
        return na_float if not _tuple else (na_float, na_float)  # type: ignore[return-value]
    if _bars:
        return float(kept_bar - bi)
    if _tuple:
        return kept, float(kept_bar - bi)  # type: ignore[return-value]
    return kept


# noinspection PyUnusedLocal,DuplicatedCode
@overload
def highest(source: Series[float], length: int, _bars: bool = False, _tuple: bool = False, _check_eq: bool = False,
            _series_length: bool | None = False) -> PyneFloat:
    """
    Calculate the highest value of the source series with the given length.

    :param source: The source series
    :param length: The length of the highest value
    :param _bars: If true, return the number of bars since the highest value, internal use only
    :param _tuple: If true, return a tuple of the highest value and the number of bars since the highest value,
                   internal use only
    :param _check_eq: If true, check for equality too, internal use only
    :param _series_length: True when ``length`` is a ``series`` value (passed by the
                           type pass from its qualifier), which selects ``_series_window_extreme``;
                           False or None (the entry of an instance created with no vector,
                           e.g. through a cross-module call) runs the ring
    :return: The highest value of the source series
    """
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``.
    length = int(length)
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.highest', parameter='length', value=length)
    if _series_length:
        return _series_window_extreme(source, length, True, _bars, _tuple, _check_eq)
    # The bar clock addresses the ring: a Python int inside the machine
    bi = int(bar_index)
    capacity: Persistent[int] = 0
    window: Persistent[list[float]] = []
    # MEASURED LAW — every CALL SITE owns a window buffer of ``length + 1`` slots
    # addressed by the CHART BAR (``bi % capacity``) and written only on the
    # bars the call actually runs. A bar that skips the call leaves its slot holding
    # what was written a whole capacity earlier, and the extreme is then taken over
    # that stale value; a bar that calls it many times rewrites one slot. Probed on
    # the wild-corpus script "Twin Range Filter Algo", whose ``ta.lowest(low, 10)``
    # sits behind a position-state ``if``: over 28827 bars (BINANCE:BTCUSDT 30m)
    # this addressing reproduces every value TradingView returns, while reading the
    # source's own bar history misses 872 of them. This is the machine of a length
    # known before the first bar (const, input, simple); a ``series`` length runs
    # ``_series_window_extreme`` instead. A slot no call has written yet holds 0.0,
    # not na: a ``ta.lowest(low, 6)`` called on 5 bars out of every 37 returns 0.0
    # on the calls whose window still reaches such a slot (probe ``qual``,
    # BINANCE:BTCUSDT 30m). The buffer only grows, and a growth remaps each slot
    # onto the bar it was written on so a stale value keeps its age. The resize
    # runs before this bar's write, so every slot still holds a bar BEFORE ``bi``
    # -- the one sharing ``bi``'s slot is ``bi - capacity``.
    if length >= capacity:
        new_capacity = length + 1
        new_window: list[float] = [0.0] * new_capacity
        for j in builtins.range(capacity):
            b = bi - 1 - ((bi - 1 - j) % capacity)
            new_window[b % new_capacity] = window[j]
        window = new_window
        capacity = new_capacity

    last_max: Persistent[float] = na_float
    last_max_index: Persistent[int] = 0
    last_bar: Persistent[int] = -1
    avail: Persistent[int] = 0
    prev_length: Persistent[int] = 0

    # The kept extreme ages in BARS, not in calls. A conditionally called window only
    # takes a stale slot into account when its rescan fires, so both halves of the
    # measurement have to hold together: with the bar-aged index over a ``length + 1``
    # ring, ``ta.lowest(low, 40)`` inside the else branch of the wild-corpus script
    # "Leledc levels (IS)" reproduces TradingView on all 28302 bars it runs on, while
    # call-aging misses 257 of them. The same law binds the opposite case — a window
    # read from inside a ``for`` loop, called many times on ONE bar (probe
    # ``hiloop_probe``, BINANCE:BTCUSDT 30m): the age advances once per bar no matter
    # how many calls land on it, and each call merely rewrites the newest ring slot.
    # Aging per call instead misses 5991 of 143815 returned values there.
    # ``avail`` moves with the same bar clock: it counts how many older slots the
    # window may trust — everything before the last na reset is out of bounds.
    gap = bi - last_bar
    if last_bar >= 0 and gap > 0:
        last_max_index += gap
        avail += gap
        # Bounded by the RING, not by the current length: slots the ring still holds
        # stay trustworthy across a dip in a varying length, so the rescan below can
        # reach the whole window the very bar the length grows back. With a fixed
        # length ``capacity - 1`` IS ``length``, so nothing else moves.
        if avail > capacity - 1:
            avail = capacity - 1
    last_bar = bi
    window[bi % capacity] = source

    # A na input RESETS the machine: the window and the kept extreme are forgotten,
    # and the next non-na call starts a fresh window (probes ``hina_probe`` and
    # ``hina2_probe``, BINANCE:BTCUSDT 30m, 28775 bars: the reset model matches
    # TradingView on every bar for loop AND straight-line sites, while skipping na
    # or keeping the window diverges from the first na on). The value form returns
    # na on the na bar; the bars form returns 0 (measured, subject to the same
    # warmup gate as any other bar). The na call still takes its length: a site
    # whose first call is na must not read the next call as a growth from 0 and
    # rescan the never-written slots (probe ``late``, BINANCE:BTCUSDT 30m).
    if not (source == source):
        last_max = na_float
        last_max_index = 0
        avail = 0
        prev_length = length
        if bi < length - 1:
            return na_float if not _tuple else (na_float, na_float)  # type: ignore[return-value]
        if _bars:
            return 0.0
        if _tuple:
            return na_float, 0.0  # type: ignore[return-value]
        return na_float

    if last_max < source or not (last_max == last_max) or (_check_eq and last_max == source):
        last_max = source
        last_max_index = 0

    # MEASURED LAW — a GROWING length re-reads the whole window. The kept extreme
    # only expires on age, so a value evicted while the length was short would stay
    # forgotten once the length reaches back over it again; TradingView returns it.
    # Probed on the wild script "Ichimoku Kinko hyo" (BINANCE:BTCUSDT 30m), whose
    # adaptive Senkou length dips to 50 and climbs back: rescanning on every growth
    # reproduces all 29075 bars of both its ``ta.highest`` and ``ta.lowest``, 24 and
    # 154 of which the age-only rescan missed. A SHRINKING length needs nothing --
    # an extreme still inside the smaller window is the extreme of that subset too.
    grown = length > prev_length
    prev_length = length
    if last_max_index >= length or grown:
        last_max = source
        last_max_index = 0
        for i in builtins.range(1, length if avail >= length else avail + 1):
            s = window[(bi - i) % capacity]
            # MEASURED LAW — the rescan stops at the slot an na call wrote: that is
            # where the reset started the window. A skipped bar can leave that slot
            # INSIDE the bar-counted reach, and walking past it reads values from
            # before the reset (probe ``qual``, BINANCE:BTCUSDT 30m: a
            # ``ta.highest(na-or-high, 7)`` called on two bars of every three matches
            # TradingView on all 20438 calls this way, 818 differ without the stop).
            if not (s == s):
                break
            if s > last_max:
                last_max = s
                last_max_index = i
            elif not _check_eq and s == last_max:
                # For normal highest: update index for equal values
                last_max_index = i
            # For pivot detection (_check_eq=True): don't update index for equal values

    max_index = last_max_index

    if bi < length - 1:
        return na_float if not _tuple else (na_float, na_float)  # type: ignore[return-value]

    if _bars:
        return float(-max_index)
    if _tuple:
        return last_max, float(-max_index)  # type: ignore[return-value]
    return last_max


@overload
def highest(length: int, _series_length: bool | None = False) -> PyneFloat:
    return highest(high, length, _series_length=_series_length)


# The kept extreme advances once per CALL on TradingView — a loop iteration
# that writes a lower value into the newest slot still reads the higher
# extreme an earlier iteration of the same bar established, while the index
# ages once per bar (probe ``hiloop_probe``, BINANCE:BTCUSDT 30m: this
# machine with no same-bar rollback reproduces all 143815 loop-read values
# bit-exactly; a bar-start rollback misses 43746 of them). The flag shields
# it from the shared loop site's rollback; the layouts are reached through
# the dispatcher's registered implementations, because the dispatcher itself
# carries no layout.
for _impl in getattr(highest, '__pyne_impls__'):
    getattr(_impl.func, '__pyne_layout__')['per_call'] = True


@overload
def highestbars(source: Series[float], length: int, _series_length: bool | None = False) -> PyneInt:
    """
    Calculate the number of bars since the highest value of the source series with the given length.

    :param source: The source series
    :param length: The length of the highest value
    :param _series_length: True when ``length`` is a ``series`` value, False or None for the
                           ring, internal use only
    :return: The number of bars since the highest value of the source series
    """
    # The bars form of ``highest`` yields the offset, an int; the annotation
    # of the shared machine says what the VALUE form yields
    return cast(PyneInt, highest(source, length, _bars=True, _series_length=_series_length))


@overload
def highestbars(length: int, _series_length: bool | None = False) -> PyneInt:
    return cast(PyneInt, highest(high, length, _bars=True, _series_length=_series_length))


def hma(source: float, length: int) -> PyneFloat:
    """
    Calculate the Hull Moving Average (HMA) of the source series with the given length.

    :param source: The source series
    :param length: The length of the HMA
    :return: The Hull Moving Average (HMA) of the source series
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.hma', parameter='length', value=length)
    if not (source == source):  # is_na_arg
        return na_float
    length = int(length)

    ma_np2 = wma(source, length // 2)
    ma = wma(source, length)
    if not (ma == ma) or not (ma_np2 == ma_np2):
        return na_float
    return wma(2 * ma_np2 - ma, int(length ** 0.5))


@module_property
def iii() -> PyneFloat:
    """
    Intraday Intensity Index.

    :return: Intraday Intensity Index
    """
    return (2 * close - high - low) / ((high - low) * volume)


# noinspection PyPep8Naming
def kc(series: float, length: int, mult: float | int, useTrueRange: bool = True) \
        -> tuple[PyneFloat, PyneFloat, PyneFloat]:
    """
    Calculate the Keltner Channels (KC) of the source series with the given length and multiplier.

    :param series: The source series
    :param length: The length of the KC
    :param mult: The multiplier of the KC
    :param useTrueRange: Specifies whether to use True Range for KC calculation
    :return: The Keltner Channels (KC) of the source series
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.kc', parameter='length', value=length)
    if not mult > 0:
        raise _ArgumentNotPositiveError(function='ta.kc', parameter='mult', value=mult)

    base = ema(series, length)
    span = tr(False) if useTrueRange else (high - low)
    range_ma = ema(span, length)
    if not (base == base):
        return na_float, na_float, na_float
    if not (range_ma == range_ma):
        return base, na_float, na_float
    range_ma *= mult
    return base, base + range_ma, base - range_ma


# noinspection PyPep8Naming
def kcw(series: float, length: int, mult: float | int, useTrueRange: bool = True) -> PyneFloat:
    """
    Calculate the Keltner Channels Width (KCW) of the source series with the given length and multiplier.

    :param series: The source series
    :param length: The length of the KCW
    :param mult: The multiplier of the KCW
    :param useTrueRange: Specifies whether to use True Range for KCW calculation
    :return: The Keltner Channels Width (KCW) of the source series
    """
    b, h, l = kc(series, length, mult, useTrueRange)
    if not (b == b) or b == 0.0:
        return na_float
    return (h - l) / b


def _linreg_fit(ys: list[float], length: int, offset: int, sum_x: float, denom: float) -> float:
    """
    The regression line of one oldest-first window, evaluated at ``length - offset``.

    :param ys: The window, oldest value first
    :param length: The window length
    :param offset: Number of bars to shift the result
    :param sum_x: ``1 + 2 + ... + length``, summed in that order
    :param denom: ``length * sum(x^2) - sum_x^2`` from the same loop
    :return: The regression value, na when the window holds an na
    """
    # TradingView recomputes the whole window every bar: its distance from the
    # exact rational result stays flat over 22k bars (probe m567), while a rolling
    # update of the two sums drifts to 1e-11 on the same data. The x-axis runs
    # 1..length from the oldest bar.
    sum_y = 0.0
    sum_xy = 0.0
    per = 0.0
    for y in ys:
        if not (y == y):
            return na_float
        per = per + 1.0
        sum_y = sum_y + y
        sum_xy = sum_xy + y * per

    # The line is anchored one step short of the evaluation point: the intercept
    # carries an extra ``+ slope`` and the shift is ``length - 1 - offset``. The
    # algebraically equal ``intercept + slope * (length - offset)`` rounds
    # differently and misses TradingView on a quarter to a half of the bars
    # (probes m567/m568, eleven length/offset configurations over 22k bars each,
    # zero mismatches this way). ``slope * sum_x / length`` is left to right --
    # ``slope * (sum_x / length)`` costs another handful of bars.
    slope = (length * sum_xy - sum_x * sum_y) / denom
    average = sum_y / length
    intercept = average - slope * sum_x / length + slope
    return intercept + slope * (length - 1 - offset)


def _linreg_x_sums(length: int) -> tuple[float, float]:
    """
    The x-side sums of a ``length`` window: ``sum_x`` and the denominator.

    :param length: The window length
    :return: ``(sum_x, denom)``
    """
    # Accumulated with the same sequential loop TV runs, so a cached copy is
    # bit-identical to a per-bar recompute
    sx = 0.0
    sx2 = 0.0
    for i in builtins.range(1, length + 1):
        per = builtins.float(i)
        sx = sx + per
        sx2 = sx2 + per * per
    return sx, length * sx2 - sx * sx


# The IDE findings here are ``@pyne`` transform artifacts: ``Persistent`` writes
# look unused because they are read on the NEXT call.
# noinspection PyUnusedLocal
def _series_linreg(source: float, length: int, offset: int) -> PyneFloat:
    """
    The ``ta.linreg`` machine for a ``series`` length.

    MEASURED LAW (BINANCE:BTCUSDT 30m, probes ``lrna``/``lrnb`` over 30657 bars, every
    value bit-exact): the same split as ``_series_window_extreme``. A ``series`` length
    reads one slot per chart bar, a bar that skips the call FORWARD-FILLS the value of
    the last call, a bar before the first call is na, and the whole history stays
    readable for a growing length. A window holding an na answers na.

    :param source: The value of this call
    :param length: The window length
    :param offset: Number of bars to shift the result
    :return: The regression value
    """
    bi = int(bar_index)
    history: Persistent[list[float]] = []
    first_bar: Persistent[int] = 0
    last_bar: Persistent[int] = -1
    const_len: Persistent[int] = 0
    sum_x: Persistent[float] = 0.0
    denom: Persistent[float] = 0.0

    if last_bar < 0:
        first_bar = bi
        history.append(source)
    elif bi > last_bar:
        carried = history[-1]
        for _ in builtins.range(bi - last_bar - 1):
            history.append(carried)
        history.append(source)
        if len(history) > 2 * _SERIES_WINDOW_HISTORY:
            dropped = len(history) - _SERIES_WINDOW_HISTORY
            del history[:dropped]
            first_bar += dropped
    else:
        # Another call on the same bar (a loop) rewrites the bar's slot
        history[-1] = source
    last_bar = bi

    oldest = bi - length + 1
    if oldest < first_bar:
        return na_float

    if const_len != length:
        const_len = length
        sum_x, denom = _linreg_x_sums(length)
    return _linreg_fit(history[oldest - first_bar:], length, offset, sum_x, denom)


# The IDE findings here are ``@pyne`` transform artifacts: ``Persistent`` writes look
# unused because they are read on the NEXT bar.
# noinspection PyUnusedLocal
def linreg(source: Series[float], length: int, offset: int, _series_length: bool | None = False) -> PyneFloat:
    """
    Computes the linear regression value of the source series over a given period.

    :param source: Input series
    :param length: Number of bars to calculate regression
    :param offset: Number of bars to shift the result
    :param _series_length: True when ``length`` is a ``series`` value (passed by the
                           type pass from its qualifier), which selects ``_series_linreg``;
                           False or None (the entry of an instance created with no vector,
                           e.g. through a cross-module call) runs the ring
    :return: Linear regression value
    """
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``. It
    # precedes both the domain check and the single-bar shortcut, because the
    # regression runs on the truncated length: a 1.5 IS a 1, and a 0.5 IS an
    # invalid 0 rather than a value that passes ``> 0`` and then divides by zero.
    length = int(length)
    offset = int(offset)
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.linreg', parameter='length', value=length)
    if length == 1:
        return source
    if _series_length:
        return _series_linreg(source, length, offset)

    # MEASURED LAW (BINANCE:BTCUSDT 30m, probes ``lrna``/``lrnb`` over 30657 bars,
    # every value bit-exact): a const, input or simple length runs the ``ta.highest``
    # ring -- ``length + 1`` slots addressed by the CHART BAR, written only on the bars
    # the call runs, a never-written slot holding 0.0. A conditional call therefore
    # regresses over the stale values a skipped bar left in its slot (``linreg(close,
    # 8)`` on two bars of every three: the ring matches all 20434 calls, the source's
    # own bar history none of them). An na is stored like any value, and a window
    # holding one answers na: the window is bar-counted, so a single na blanks the
    # next ``length`` bars rather than being skipped. The warmup gate is the chart
    # bar too. The buffer only grows, remapped like the ``highest`` ring.
    bi = int(bar_index)
    capacity: Persistent[int] = 0
    window: Persistent[list[float]] = []
    const_len: Persistent[int] = 0
    sum_x: Persistent[float] = 0.0
    denom: Persistent[float] = 0.0

    if length >= capacity:
        new_capacity = length + 1
        new_window: list[float] = [0.0] * new_capacity
        for j in builtins.range(capacity):
            b = bi - 1 - ((bi - 1 - j) % capacity)
            new_window[b % new_capacity] = window[j]
        window = new_window
        capacity = new_capacity
    window[bi % capacity] = source

    if bi < length - 1:
        return na_float

    if const_len != length:
        const_len = length
        sum_x, denom = _linreg_x_sums(length)
    start = (bi - length + 1) % capacity
    end = start + length
    ys = window[start:end] if end <= capacity else window[start:] + window[:end - capacity]
    return _linreg_fit(ys, length, offset, sum_x, denom)


# noinspection PyUnusedLocal,DuplicatedCode
@overload
def lowest(source: Series[float], length: int,
           _bars: bool = False, _tuple: bool = False, _check_eq: bool = False,
           _series_length: bool | None = False) \
        -> PyneFloat:
    """
    Calculate the lowest value of the source series with the given length.

    :param source: The source series
    :param length: The length of the lowest value
    :param _bars: If true, return the number of bars since the lowest value, internal use only
    :param _tuple: If true, return a tuple of the lowest value and the number of bars since the lowest value,
                   Internal use only
    :param _check_eq: If true, check for equality too, internal use only
    :param _series_length: True when ``length`` is a ``series`` value (passed by the
                           type pass from its qualifier), which selects ``_series_window_extreme``;
                           False or None (the entry of an instance created with no vector,
                           e.g. through a cross-module call) runs the ring
    :return: The lowest value of the source series
    """
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``.
    length = int(length)
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.lowest', parameter='length', value=length)
    if _series_length:
        return _series_window_extreme(source, length, False, _bars, _tuple, _check_eq)
    # The bar clock addresses the ring: a Python int inside the machine
    bi = int(bar_index)
    capacity: Persistent[int] = 0
    window: Persistent[list[float]] = []
    # See ``highest`` for the measured window law: a per-call-site buffer of
    # ``length + 1`` slots addressed by the chart bar, written only when the call
    # runs, so a skipped bar serves the value from one capacity back.
    if length >= capacity:
        new_capacity = length + 1
        new_window: list[float] = [0.0] * new_capacity
        for j in builtins.range(capacity):
            b = bi - 1 - ((bi - 1 - j) % capacity)
            new_window[b % new_capacity] = window[j]
        window = new_window
        capacity = new_capacity

    last_min: Persistent[float] = na_float
    last_min_index: Persistent[int] = 0
    last_bar: Persistent[int] = -1
    avail: Persistent[int] = 0
    prev_length: Persistent[int] = 0

    # The kept extreme ages in BARS, not in calls: a bar that skips the call still
    # moves the window on, and a bar that calls it many times moves it only once, so
    # the rescan that lets a stale slot in fires on the same bar TradingView fires it
    # (see ``highest``). ``avail`` bounds the rescan to the slots since the last na
    # reset, on the same bar clock.
    gap = bi - last_bar
    if last_bar >= 0 and gap > 0:
        last_min_index += gap
        avail += gap
        # See ``highest``: the ring's own reach bounds this, so a length that grows
        # back after a dip answers over the whole window immediately.
        if avail > capacity - 1:
            avail = capacity - 1
    last_bar = bi
    window[bi % capacity] = source

    # A na input resets the machine — window forgotten, next non-na call starts
    # fresh (see ``highest`` for the measured law).
    if not (source == source):
        last_min = na_float
        last_min_index = 0
        avail = 0
        prev_length = length
        if bi < length - 1:
            return na_float if not _tuple else (na_float, na_float)  # type: ignore[return-value]
        if _bars:
            return 0.0
        if _tuple:
            return na_float, 0.0  # type: ignore[return-value]
        return na_float

    if last_min > source or not (last_min == last_min) or (_check_eq and last_min == source):
        last_min = source
        last_min_index = 0

    # See ``highest``: a growing length re-reads the whole window, a shrinking one
    # keeps its extreme.
    grown = length > prev_length
    prev_length = length
    if last_min_index >= length or grown:
        last_min = source
        last_min_index = 0
        for i in builtins.range(1, length if avail >= length else avail + 1):
            s = window[(bi - i) % capacity]
            # See ``highest``: the rescan stops at the slot an na call wrote
            if not (s == s):
                break
            if s < last_min:
                last_min = s
                last_min_index = i
            elif not _check_eq and s == last_min:
                # For normal lowest: update index for equal values
                last_min_index = i
            # For pivot detection (_check_eq=True): don't update index for equal values

    min_index = last_min_index

    if bi < length - 1:
        return na_float if not _tuple else (na_float, na_float)  # type: ignore[return-value]

    if _bars:
        return float(-min_index)
    if _tuple:
        return last_min, float(-min_index)  # type: ignore[return-value]
    return last_min


@overload
def lowest(length: int, _series_length: bool | None = False) -> PyneFloat:
    return lowest(low, length, _series_length=_series_length)


# Per-call machine like ``highest`` (same measured law, opposite extreme).
for _impl in getattr(lowest, '__pyne_impls__'):
    getattr(_impl.func, '__pyne_layout__')['per_call'] = True


@overload
def lowestbars(source: Series[float], length: int, _series_length: bool | None = False) -> PyneInt:
    """
    Calculate the number of bars since the lowest value of the source series with the given length.

    :param source: The source series
    :param length: The length of the lowest value
    :param _series_length: True when ``length`` is a ``series`` value, False or None for the
                           ring, internal use only
    :return: The number of bars since the lowest value of the source series
    """
    return cast(PyneInt, lowest(source, length, _bars=True, _series_length=_series_length))


@overload
def lowestbars(length: int, _series_length: bool | None = False) -> PyneInt:
    return cast(PyneInt, lowest(low, length, _bars=True, _series_length=_series_length))


def macd(source: float, fastlen: int, slowlen: int, siglen: int) \
        -> tuple[PyneFloat, PyneFloat, PyneFloat]:
    """
    Calculate the Moving Average Convergence Divergence (MACD) of the source series with the given
    fast, slow, and signal lengths.

    :param source: The source series
    :param fastlen: The length of the fast EMA
    :param slowlen: The length of the slow EMA
    :param siglen: The length of the signal EMA
    :return: Tuple of three MACD series:
             - MACD Line
             - Signal Line
             - Histogram
    """
    if not fastlen > 0:
        raise _ArgumentNotPositiveError(function='ta.macd', parameter='fastlen', value=fastlen)
    if not slowlen > 0:
        raise _ArgumentNotPositiveError(function='ta.macd', parameter='slowlen', value=slowlen)
    if not siglen > 0:
        raise _ArgumentNotPositiveError(function='ta.macd', parameter='siglen', value=siglen)
    fast = ema(source, fastlen)
    slow = ema(source, slowlen)
    if not (fast == fast) or not (slow == slow):
        return na_float, na_float, na_float
    macd_val = fast - slow
    signal = ema(macd_val, siglen)
    if not (signal == signal):
        return macd_val, na_float, na_float
    return macd_val, signal, macd_val - signal


# noinspection PyShadowingBuiltins
def max(source: Series[float]) -> PyneFloat:
    """
    Calculate the maximum value of the source series.

    :param source: The source series
    :return: The maximum value of the source series
    """
    max_val: Persistent[float] = na_float
    if max_val < source or not (max_val == max_val):
        max_val = source
    return max_val


# The IDE findings below are ``@pyne`` transform artifacts: ``Persistent``
# assignments look dead because their value is read on the NEXT bar, and ``src``
# looks possibly-unbound because it is a series whose storage outlives the ``if``
# that feeds it.
# noinspection PyUnusedLocal,PyUnboundLocalVariable
def median(source: Series[TFI], length: int) -> TFI:
    """
    Calculate the median of the source series over a given period.

    :param source: Input series of values
    :param length: Number of bars to calculate over
    :return: The median value or na during warmup
    """
    # Store heaps and window
    heap_low: Persistent[list[TFI]] = []  # Max heap (negative values)
    heap_high: Persistent[list[TFI]] = []  # Min heap
    window: Persistent[list[TFI]] = []  # Recent values for removal
    prev_length: Persistent[int] = 0
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK

    source_na = not (source == source)  # is_na_arg
    if not source_na:
        # The window drops na bars, so the rebuild below has to read a history
        # that drops them too: this second buffer is na-compacted (only non-na
        # bars reach the assignment), so ``src[k]`` is the k-th most recent
        # non-na value. It is fed ahead of every length guard below, because the
        # bars those return early on are still part of the history a later
        # rebuild has to see.
        src: Series[TFI] = source

    # na length is an all-na series here, not an error; see
    # ``percentile_linear_interpolation`` for the measured family law.
    if not (length == length):  # is_na_arg
        # The window is frozen while the length is na; ``-1`` marks it for a
        # rebuild so a valid length coming back does not inherit a short window.
        prev_length = -1
        return NA(cast(type[TFI], type(source)))  # type: ignore
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``. It
    # precedes the domain check, because a 1.5 IS a 1 and a 0.5 IS an invalid 0
    # rather than a value that passes ``> 0`` and then indexes an empty heap.
    length = int(length)
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.median', parameter='length', value=length)
    # History is only read on a mid-run length change (window rebuild); keep the
    # buffer large enough for that. The resize is monotonic and floored at the
    # series' own default: a series ``length`` that dips low must not shrink the
    # buffer, or the history a later increase needs would already be gone.
    if length > capacity:
        capacity = length
        max_bars_back(src, capacity)

    if source_na:
        # An na bar is not part of the window at all, so it must not touch the
        # length bookkeeping either: the next non-na bar still has to see the
        # length change this bar may have carried. The ANSWER still comes from
        # the window as it stands — measured: TradingView keeps answering across
        # an na bar (a window of [2,3,4,5,6] answers 4 on the na bar that
        # follows it), it does not blank the series there.
        if len(window) < length:
            # type(source) would be the NA class itself — keep the sentinel's type
            return source
        if len(heap_low) > len(heap_high):
            return -heap_low[0]
        # An int-typed median keeps the .5 of an even window (a Pine int is a double);
        # pyright needs the cast to the source type
        # noinspection PyUnnecessaryCast
        return cast(TFI, (-heap_low[0] + heap_high[0]) / 2)

    if length != prev_length and prev_length != 0:
        # ``length`` is a series value and changed: rebuild the window and both
        # heaps from the source history, oldest first, without the current bar.
        # Without this a shrinking length would never evict more than one value
        # per bar and the machine would keep answering from the older, wider
        # window. The buffer is na-compacted, so an na only comes back where the
        # history ends — deepest first, which is where the skip belongs.
        window = []
        heap_low = []
        heap_high = []
        for i in builtins.range(length - 1, 0, -1):
            old_value = src[i]
            if old_value == old_value:  # is_na_arg
                window.append(old_value)
                heapq.heappush(heap_low, -old_value)
                heapq.heappush(heap_high, -heapq.heappop(heap_low))
                if len(heap_low) < len(heap_high):
                    heapq.heappush(heap_low, -heapq.heappop(heap_high))
    prev_length = length

    if length == 1:  # Shortcut
        return source

    # Add new value and balance heaps
    value = source
    window.append(value)
    heapq.heappush(heap_low, -value)
    heapq.heappush(heap_high, -heapq.heappop(heap_low))

    if len(heap_low) < len(heap_high):
        heapq.heappush(heap_low, -heapq.heappop(heap_high))

    # Remove old value if window full
    if len(window) > length:
        old = window.pop(0)

        # Remove from correct heap
        if old <= -heap_low[0]:
            heap_low.remove(-old)
            heapq.heapify(heap_low)
        else:
            heap_high.remove(old)
            heapq.heapify(heap_high)

        # Rebalance if needed
        if len(heap_low) < len(heap_high):
            heapq.heappush(heap_low, -heapq.heappop(heap_high))
        elif len(heap_low) > len(heap_high) + 1:
            heapq.heappush(heap_high, -heapq.heappop(heap_low))

    # Return na during warmup
    if len(window) < length:
        return NA(cast(type[TFI], type(source)))  # type: ignore

    # Return median based on heap sizes
    if len(heap_low) > len(heap_high):
        return -heap_low[0]  # Max heap root
    # MEASURED: an int source gets the mean of the two middle values too (1.5 for 0,1,2,3)
    # noinspection PyUnnecessaryCast
    return cast(TFI, (-heap_low[0] + heap_high[0]) / 2)


def mfi(series: float, length: int) -> PyneFloat:
    """
    Calculate the Money Flow Index (MFI) of the source series with the given length.

    The money-flow direction test is tolerant: a price change below the float
    comparison tolerance in magnitude counts as neither inflow nor outflow. With
    both sums zero the result is 100, not na.

    :param series: The source series
    :param length: The length of the MFI
    :return: The Money Flow Index (MFI) of the source series
    """
    # Tolerant direction test measured on TradingView (probes m548/m549); the empty
    # case was measured separately (probe m550) on an exactly flat source, where the
    # tolerance plays no part.
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.mfi', parameter='length', value=length)
    if not (series == series):  # is_na_arg
        return na_float
    length = int(length)

    chg = change(series)
    chg_na = not (chg == chg)
    upper = lib_math.sum(volume * (0.0 if not chg_na and chg <= _EPSILON else series), length)
    lower = lib_math.sum(volume * (0.0 if not chg_na and chg >= -_EPSILON else series), length)
    if not (upper == upper) or not (lower == lower):
        return na_float
    # A side made of pure accumulation dust counts as an exact zero: the rolling
    # sums do not return to zero when their whole window is zero, and Pine's
    # comparison tolerance swallows the residue (measured on probe m566).
    if -_EPSILON <= upper <= _EPSILON:
        upper = 0.0
    if -_EPSILON <= lower <= _EPSILON:
        lower = 0.0
    if lower == 0.0:  # Includes the empty case, where the upper sum is zero too
        return 100.0
    # The money ratio is formed first and the whole result derived from it; the
    # algebraically equal ``100 - 100 * lower / (upper + lower)`` rounds differently
    # and misses TV on 38% of the bars.
    return 100.0 - (100.0 / (1.0 + upper / lower))


# noinspection PyShadowingBuiltins
def min(source: Series[float]) -> PyneFloat:
    """
    Calculate the minimum value of the source series.

    :param source: The source series
    :return: The minimum value of the source series
    """
    min_val: Persistent[float] = na_float
    if min_val > source or not (min_val == min_val):
        min_val = source
    return min_val


# The na-compacted history buffer is written under a guard; see ``median``
# noinspection PyUnboundLocalVariable
def mode(source: Series[TFI], length: int) -> TFI:
    """
    Returns the mode of the series. If there are several values with the same frequency,
    it returns the smallest value.

    :param source: Series of values to process
    :param length: Number of bars (length)
    :return: The most frequently occurring value from the source. If none exists, returns
             the smallest value instead. Returns na during warm-up period.
    """
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK

    source_na = not (source == source)  # is_na_arg
    if not source_na:
        # The window drops na bars, so the history it is read from has to drop
        # them too: this buffer is na-compacted (only non-na bars reach the
        # assignment), which makes ``src[k]`` the k-th most recent NON-NA value.
        # Fed ahead of every guard below, because a bar returning early is still
        # part of the history a later bar reads. See ``median``, same law.
        src: Series[TFI] = source

    if not (length == length):  # is_na_arg
        return cast(TFI, NA(builtins.type(source)))
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``. It
    # precedes both the domain check and the warmup guard, because the whole
    # function runs on the truncated length: a 1.5 IS a 1, and a 0.5 IS an
    # invalid 0 rather than a value that passes ``> 0`` and then returns na.
    length = int(length)
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.mode', parameter='length', value=length)
    if length > capacity:
        capacity = length
        max_bars_back(src, capacity)

    # Measured (BINANCE:BTCUSDT 30m, a source that is na on every 7th bar): an
    # na bar neither enters the window nor blanks the answer — the machine keeps
    # answering from the non-na values it already holds — and the warm-up lasts
    # until ``length`` NON-NA values exist, not until bar ``length - 1``.
    values = [src[i] for i in builtins.range(length)]
    if not (values[-1] == values[-1]):  # is_na_arg
        return cast(TFI, NA(builtins.type(source)))

    # Find mode - sort values to handle equal frequencies
    values.sort()  # Ensure we pick the smallest value when frequencies are equal
    mode_val = values[0]
    current_val = values[0]
    max_freq = curr_freq = 1

    # Single pass through sorted values
    for i in builtins.range(1, len(values)):
        if values[i] == current_val:
            curr_freq += 1
            if curr_freq > max_freq:
                max_freq = curr_freq
                mode_val = current_val
        else:
            current_val = values[i]
            curr_freq = 1

    return mode_val


def mom(source: float, length: int) -> PyneFloat:
    """
    Calculate the Momentum of the source series with the given length.

    :param source: The source series
    :param length: The length of the Momentum
    :return: The Momentum of the source series
    """
    # It is exactly the same as change function
    return change(source, length)


# noinspection PyUnusedLocal
@module_property
def nvi() -> PyneFloat:
    """
    Negative Volume Index.

    :return: Negative Volume Index
    """
    prev_close: Persistent[float] = 0.0
    prev_volume: Persistent[float] = 0.0
    prev_nvi: Persistent[float] = 1.0

    if close == 0.0 or prev_close == 0.0:
        _nvi = prev_nvi
    else:
        _nvi = prev_nvi + ((close - prev_close) / prev_close) * prev_nvi if volume < prev_volume else prev_nvi

    prev_close = close
    prev_volume = volume
    prev_nvi = _nvi

    return _nvi


@module_property
def obv() -> PyneFloat:
    """
    On Balance Volume.

    :return: On Balance Volume
    """
    chg = change(close)
    if not (chg == chg):
        return na_float
    if chg > 0:
        chg = 1.0
    elif chg < 0:
        chg = -1.0
    else:
        chg = 0.0
    return cum(volume * chg)


def _rank_insert_pos(ranks: list[float], value: float) -> int:
    """
    Slot a value takes in a rolling window's rank order.

    The order is the tolerant one (a new value goes in front of the values it
    ties with), with one measured addition: an na rank never holds a value back.
    The search steps PAST an na, and an na being inserted steps past everything —
    so a warm-up na stays at the front (every later value passes it) while an na
    arriving into a filled window lands at the back.

    Measured on TradingView (probe rank readout, BINANCE:BTCUSDT 30m, length 5,
    ``ta.percentile_nearest_rank`` at 20/40/60/80/100 % reading the ranks
    directly): a source that is na for its first bars ranks as
    ``[na, na, na, 3, 4]``, while an na arriving after the window filled ranks as
    ``[3, 4, 5, 6, na]`` and one evicted down the window keeps its slot
    (``[4, 5, 6, na, 8]``). TradingView's own order is not a plain sorted vector
    there — the linear and the nearest-rank machines can hold the SAME window in
    different orders (bar 10 of the scattered-na probe) — so the na-transparent
    search is the model, not a reconstruction of that internal structure.

    :param ranks: The window in rank order, na elements included
    :param value: The value to insert
    :return: The insertion point
    """
    lo = 0
    hi = len(ranks)
    # ``not (x == x)`` and not ``x != x``: a window holds BOTH na representations
    # (a native nan from the bar history, an ``NA`` object from a na source), and
    # an ``NA`` answers False to ``!=`` just as it does to ``==``
    value_na = not (value == value)
    while lo < hi:
        mid = (lo + hi) // 2
        other = ranks[mid]
        if value_na or not (other == other) or other - value < -_EPSILON:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _rank_remove_pos(ranks: list[float], value: float) -> int:
    """
    Slot an evicted value occupies in a rolling window's rank order.

    The mirror of :func:`_rank_insert_pos`: an na is transparent to the search,
    and an evicted na takes the oldest na slot — the front of the run a warm-up
    left behind.

    :param ranks: The window in rank order, na elements included
    :param value: The value leaving the window
    :return: The slot to delete
    """
    if not (value == value):  # is_na_arg
        for i, other in enumerate(ranks):
            if not (other == other):
                return i
        return 0
    lo = 0
    hi = len(ranks)
    while lo < hi:
        mid = (lo + hi) // 2
        other = ranks[mid]
        # Tolerant equality is not transitive, so a long enough chain of ties can
        # drift until nothing is left within tolerance of the evicted value; the
        # first slot is then the closest match left.
        if not (other == other) or value - other >= -_EPSILON:
            lo = mid + 1
        else:
            hi = mid
    pos = lo - 1
    if 0 <= pos < len(ranks):
        other = ranks[pos]
        if other == other and -_EPSILON <= value - other <= _EPSILON:
            return pos
    # The search steps past na slots, so on a window that holds one it can walk
    # off the evicted value's own slot. Locate it directly then — the last of
    # its ties, which is where the binary search lands without na in the way.
    found = -1
    for i, other in enumerate(ranks):
        if other == other and -_EPSILON <= value - other <= _EPSILON:
            found = i
    if found >= 0:
        return found
    # Tolerant equality is not transitive, so a long enough chain of ties can
    # drift until nothing is left within tolerance of the evicted value; the
    # first slot is then the closest match left.
    return pos if pos > 0 else 0


def _rank_linear(ranks: list[float], percentage: float) -> float:
    """
    Linear-interpolation percentile over a rolling window's rank order.

    Unlike the array face (``array._select_linear_interpolation``), where the na
    elements sort to the end and an exact rank answers past them, the window's
    na elements sit at their own slots and the interpolation is evaluated
    unconditionally: an na neighbour poisons the result even at a zero fraction
    (measured — window ``[4, 5, 6, na, 8]`` answers na at 50 %, where rank 3 is
    the numeric 6 and only rank 4 is na).

    :param ranks: The window in rank order, na elements included
    :param percentage: Percentile (0-100)
    :return: The interpolated value, or na
    :raises PercentageOutOfRangeError: If percentage is not in [0, 100]
    """
    if not (percentage == percentage):  # is_na_arg
        return na_float
    if not (0 <= percentage <= 100):
        raise _PercentageOutOfRangeError(function='ta.percentile_linear_interpolation', parameter='percentage',
                                         value=percentage)
    n = len(ranks)
    # 1-based interpolation position over the full window length
    pos = n * percentage / 100.0 + 0.5
    # Snap to an exact integer rank when floating-point noise leaves us just shy
    nearest = builtins.round(pos)
    if builtins.abs(pos - nearest) < 1e-9:
        pos = float(nearest)
    if pos <= 1:
        return ranks[0]
    if pos >= n:
        return ranks[n - 1]
    lower = math.floor(pos)  # 1-based lower rank
    frac = pos - lower
    # Weighted average of the two ranks, not the ``lo + frac * (hi - lo)`` form:
    # the two are algebraically equal but round differently, and TradingView
    # follows this one (probe m580, 22k bars, zero mismatches).
    return ranks[lower - 1] * (1 - frac) + ranks[lower] * frac


def _rank_nearest(ranks: list[float], percentage: float) -> float:
    """
    Nearest-rank percentile over a rolling window's rank order.

    An na percentage answers what 0 answers, which is rank 1 — the window's
    first slot, na included (measured: a warm-up window answers na there, not
    its smallest numeric value).

    :param ranks: The window in rank order, na elements included
    :param percentage: Percentile (0-100), na counts as 0
    :return: The value at the nearest rank, or na if that rank holds one
    :raises PercentageOutOfRangeError: If percentage is not in [0, 100]
    """
    if not (percentage == percentage):  # is_na_arg
        percentage = 0
    if not (0 <= percentage <= 100):
        raise _PercentageOutOfRangeError(function='ta.percentile_nearest_rank', parameter='percentage',
                                         value=percentage)
    n = len(ranks)
    rank = math.ceil(percentage * n / 100)
    rank = builtins.max(1, builtins.min(rank, n))
    return ranks[rank - 1]


def percentile_linear_interpolation(source: Series[float], length: int, percentage: int | float) \
        -> PyneFloat:
    """
    Calculates percentile using method of linear interpolation between the two nearest ranks.

    :param source: The source series
    :param length: The length of the percentile
    :param percentage: The percentage of the percentile
    :return: The percentile of the source series
    """
    # Rolling state and its tolerant ordering are ``percentile_nearest_rank``'s;
    # see there for the measurement. Confirmed for this form too (probe m580, four
    # length/percentage configurations, 22k bars each, zero mismatches), where an
    # exact order misses TradingView on up to 44% of the bars.
    window: Persistent[deque[float]] = deque()
    ranks: Persistent[list[float]] = []
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK

    # The percentile machines are the only rolling ``ta`` functions that accept an
    # na length: TradingView returns na for the whole series instead of raising
    # (probe sweep on BINANCE:BTCUSDT 30m -- ``percentile_nearest_rank``,
    # ``percentile_linear_interpolation``, ``median`` and ``mode`` all export an
    # all-na plot, while sma/stdev/wma/linreg/change/highest/percentrank and the
    # rest raise RE10003 "must not be na"). A length of exactly 0 raises RE10001
    # in this family too, so only the na case is let through. A na-length call
    # leaves the machine untouched (measured on a shared loop call site: the
    # next valid-length call continues the very same window).
    if not (length == length):  # is_na_arg
        return na_float
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``. It
    # precedes the domain check, because a 1.5 IS a 1 and a 0.5 IS an invalid 0
    # rather than a value that passes ``> 0`` and then answers na forever.
    length = int(length)
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.percentile_linear_interpolation', parameter='length',
                                        value=length)
    # The underfull top-up below reads up to ``length - 1`` bars of history; keep
    # the buffer large enough for that. Done before the warmup guard so the oldest
    # candles are kept from the first bar on. The resize is monotonic and floored
    # at the series' own default: a series ``length`` that dips low must not
    # shrink the buffer, or the history a later increase needs would already be
    # gone by the time the length comes back up.
    if length > capacity:
        capacity = length
        max_bars_back(source, capacity)

    window.append(source)
    ranks.insert(_rank_insert_pos(ranks, source), source)
    if len(window) < length:
        # Underfull window — the first bars, a longer length arriving on a
        # shared call-site machine, or a resume after na-length calls:
        # TradingView tops the window up to ``length`` from the source's BAR
        # history (``source[i]`` for ``i = len(window)..length - 1``, na beyond
        # the buffer), prepended as older entries that PERSIST in the window —
        # they are evicted like ordinary pushes, never replaced. See
        # ``percentile_nearest_rank`` for the measurement.
        fills = []
        for i in builtins.range(len(window), length):
            fills.append(source[i])
        for v in fills:
            window.appendleft(v)
        for v in fills:
            # A top-up entry is OLDER than everything already in the window, so
            # an na one takes the front of the rank order — the slot a warm-up
            # na would hold. Inserting it by the na rule instead would put it
            # behind the values already there, and the search of every later
            # value would step past it and land past them too.
            ranks.insert(0 if not (v == v) else _rank_insert_pos(ranks, v), v)
    while len(window) > length:
        old = window.popleft()
        del ranks[_rank_remove_pos(ranks, old)]

    if bar_index < length - 1:
        return na_float

    # An na bar does NOT short-circuit the answer: the window holds it like any
    # other element and the rank order decides (measured — a window whose newest
    # bar is na still answers its lower percentiles).
    return _rank_linear(ranks, percentage)


# TradingView advances this machine once per EXECUTION of its call site — loop
# iterations share it AND each one steps it further (measured: a [5,9] /
# [5,na,9] length loop reproduces every exported value bit-exactly on the
# shared per-call machine, while per-iteration instances miss 83% of the
# bars). Not the family-wide builtin law: ``ta.ema``/``ta.sma`` share their
# call-site state too but re-derive every same-bar execution from bar-start
# state (see ``_FAST_SHARED`` in the function_isolation transformer). The
# attribute marker skips the loop form's same-bar rollback at a direct loop
# call site; the layout flag shields the machine from a rollback of an
# enclosing callee's subtree (``_collect_builtins``).
percentile_linear_interpolation.__pyne_shared_call_site__ = True
getattr(percentile_linear_interpolation, '__pyne_layout__')['per_call'] = True


def percentile_nearest_rank(source: Series[float], length: int, percentage: int | float) \
        -> PyneFloat:
    """
    Calculates percentile using the nearest rank method.

    :param source: The source series
    :param length: The length of the percentile
    :param percentage: The percentage of the percentile
    :return: The percentile of the source series
    """
    # Rolling state: the chronological window plus its rank order, maintained
    # incrementally (insert/remove per bar instead of a full re-sort of the
    # window). The rank order carries the na elements too, at slots of their own
    # — see ``_rank_insert_pos`` for that measured law.
    #
    # Measured law (probes m577-m579, twelve length/percentage configurations over
    # 22k bars each, zero mismatches): the order is the tolerant one, a new value
    # goes in front of the values it ties with and an evicted value takes the last
    # of its ties with it. That is what makes the builtin depend on the order the
    # window was filled in and not only on its contents -- an exact order misses
    # TradingView on up to 43% of the bars once the window holds ties. The window
    # is where the divergence lives: a tie needs the two values to be within the
    # comparison tolerance of each other, which a spacing sweep confirmed at the
    # expected 1e-10 (1e-11 apart still ties, 1e-10 apart no longer does).
    #
    # The machine is shared by every execution of the call site — loop
    # iterations included — and each call advances it once: push the current
    # value, top an underfull window up from the source's bar history, evict
    # while over the CURRENT call's length. Measured (BINANCE:BTCUSDT 30m,
    # min/median/max order statistics on a bar_index-coded source): a loop over
    # lengths [5,9] / [9,5] / [5,na,9] / [14,28,42,84,98,na,na] reproduces
    # every window boundary and rank bit-exactly under this law, while
    # per-iteration instances, a rebuild-on-length-change and every trim-only
    # variant miss by thousands of bars. The top-up entries persist as ordinary
    # window elements (two consecutive top-ups leave two separate history
    # blocks with a one-bar gap between them — observed, not an artifact).
    window: Persistent[deque[float]] = deque()
    ranks: Persistent[list[float]] = []
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK

    # na length is an all-na series here, not an error; see
    # ``percentile_linear_interpolation`` for the measured family law. The
    # machine stays untouched (measured: on a shared loop call site the next
    # valid-length call continues the very same window).
    if not (length == length):  # is_na_arg
        return na_float
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``. It
    # precedes the domain check, because a 1.5 IS a 1 and a 0.5 IS an invalid 0
    # rather than a value that passes ``> 0`` and then answers na forever.
    length = int(length)
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.percentile_nearest_rank', parameter='length',
                                        value=length)
    # The underfull top-up reads up to ``length - 1`` bars of history; keep the
    # buffer large enough for that. Done before the warmup guard so the oldest
    # candles are kept from the first bar on. The resize is monotonic and floored
    # at the series' own default: a series ``length`` that dips low must not
    # shrink the buffer, or the history a later increase needs would already be
    # gone by the time the length comes back up.
    if length > capacity:
        capacity = length
        max_bars_back(source, capacity)

    window.append(source)
    ranks.insert(_rank_insert_pos(ranks, source), source)
    if len(window) < length:
        # Top the window up to ``length`` with the source's bar history —
        # ``source[i]`` for ``i = len(window)..length - 1``, na beyond the
        # buffer — prepended as older entries, nearest bar innermost, so the
        # deque stays chronological.
        fills = []
        for i in builtins.range(len(window), length):
            fills.append(source[i])
        for v in fills:
            window.appendleft(v)
        for v in fills:
            # A top-up entry is OLDER than everything already in the window, so
            # an na one takes the front of the rank order — the slot a warm-up
            # na would hold. Inserting it by the na rule instead would put it
            # behind the values already there, and the search of every later
            # value would step past it and land past them too.
            ranks.insert(0 if not (v == v) else _rank_insert_pos(ranks, v), v)
    while len(window) > length:
        old = window.popleft()
        del ranks[_rank_remove_pos(ranks, old)]

    if bar_index < length - 1:
        return na_float

    # An na bar does NOT short-circuit the answer; see
    # ``percentile_linear_interpolation``. The rank
    # ``ceil(percentage * length / 100)`` is TradingView's own (probes
    # m552/m554, measured with a percentage sweep over separated values).
    return _rank_nearest(ranks, percentage)


# Shared per-call-site machine on TradingView, advancing once per EXECUTION —
# see the docstring's measured law and ``percentile_linear_interpolation``'s
# matching markers.
percentile_nearest_rank.__pyne_shared_call_site__ = True
getattr(percentile_nearest_rank, '__pyne_layout__')['per_call'] = True


def percentrank(source: Series[float], length: int) -> PyneFloat:
    """
    Percent rank is the percents of how many previous values was less than or equal to the current
    value of given series.

    :param source: The source series
    :param length: Number of bars back to include in the calculation
    :return: The percentage of values less than or equal to the current value
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.percentrank', parameter='length',
                                        value=length)
    length = int(length)
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK
    # The final slice reads ``length + 1`` candles of history; a buffer of
    # ``max_bars_back == length`` (capacity ``length + 1``) holds exactly that.
    # Done before the warmup guard so the oldest candles are kept from bar 0. The
    # resize is monotonic: a series ``length`` that dips low must not shrink the
    # buffer, or the slice a later increase needs would run off its end.
    if length > capacity:
        capacity = length
        max_bars_back(source, capacity)
    if not (source == source):  # is_na_arg
        return na_float

    if bar_index < length:
        return na_float

    return array.percentrank(source[:length + 1], 0)  # type: ignore


# noinspection PyUnusedLocal,PyShadowingBuiltins
def pivot_point_levels(type: str, anchor: bool, developing: bool = False) -> list[PyneFloat]:
    """
    Calculate pivot point levels based on the specified calculation type.

    Returns an array of 11 float values representing pivot point levels:
    [P, R1, S1, R2, S2, R3, S3, R4, S4, R5, S5]

    :param type: Pivot calculation type: "Traditional", "Fibonacci", "Woodie",
                 "Classic", "DM", or "Camarilla"
    :param anchor: Condition that triggers recalculation of pivot levels
                   (e.g., timeframe.change("D"))
    :param developing: If true, values recalculate on each bar using current OHLC;
                      if false (default), values remain constant until the next anchor
    :return: Array of 11 float values: [P, R1, S1, R2, S2, R3, S3, R4, S4, R5, S5]
             Not all types support all levels - unsupported ones return na_float
    """
    # Persistent state for anchor-based calculation
    # These store the COMPLETED previous period's values (used when developing=False)
    prev_period_high: Persistent[float] = na_float
    prev_period_low: Persistent[float] = na_float
    prev_period_close: Persistent[float] = na_float
    prev_period_open: Persistent[float] = na_float

    # These accumulate values for the CURRENT period (will become prev_period on next anchor)
    curr_period_high: Persistent[float] = na_float
    curr_period_low: Persistent[float] = na_float
    curr_period_open: Persistent[float] = na_float
    is_first_bar_of_period: Persistent[bool] = True

    levels: Persistent[list[PyneFloat]] = [na_float] * 11
    had_anchor: Persistent[bool] = False

    # Normalize type to lowercase for case-insensitive comparison
    type_lower = type.lower() if isinstance(type, str) else ""

    # On anchor, finalize the previous period and start a new one
    if anchor:
        # Save the accumulated current period values as the previous period
        prev_period_high = curr_period_high
        prev_period_low = curr_period_low
        prev_period_close = close[1] if bar_index > 0 else close  # Last close of prev period
        prev_period_open = curr_period_open

        # Reset current period accumulators for the new period
        curr_period_high = high
        curr_period_low = low
        curr_period_open = open
        is_first_bar_of_period = False
        had_anchor = True
    else:
        # Accumulate OHLC extremes for current period
        if is_first_bar_of_period or not (curr_period_high == curr_period_high):
            curr_period_high = high
            curr_period_low = low
            curr_period_open = open
            is_first_bar_of_period = False
        else:
            if high == high and high > curr_period_high:
                curr_period_high = high
            if low == low and low < curr_period_low:
                curr_period_low = low

    # If no anchor has occurred yet, return all NA values
    if not had_anchor:
        return [na_float] * 11

    # Determine which OHLC values to use
    if developing:
        # Use current accumulated values for developing mode
        h = curr_period_high
        l = curr_period_low
        c = close  # Current close for developing
        o = curr_period_open
    else:
        # Use previous period's OHLC (fixed after anchor)
        h = prev_period_high
        l = prev_period_low
        c = prev_period_close
        o = prev_period_open

    # Check for NA values
    if not (h == h) or not (l == l) or not (c == c):
        return [na_float] * 11

    # Calculate range
    rng = h - l

    # Calculate levels based on type
    if type_lower in ("traditional", "classic"):
        # Traditional/Classic Pivot Points
        p = (h + l + c) / 3
        r1 = 2 * p - l
        s1 = 2 * p - h
        r2 = p + rng
        s2 = p - rng
        r3 = r1 + rng
        s3 = s1 - rng
        levels = [p, r1, s1, r2, s2, r3, s3, na_float, na_float, na_float, na_float]

    elif type_lower == "fibonacci":
        # Fibonacci Pivot Points
        p = (h + l + c) / 3
        r1 = p + 0.382 * rng
        s1 = p - 0.382 * rng
        r2 = p + 0.618 * rng
        s2 = p - 0.618 * rng
        r3 = p + 1.000 * rng
        s3 = p - 1.000 * rng
        levels = [p, r1, s1, r2, s2, r3, s3, na_float, na_float, na_float, na_float]

    elif type_lower == "woodie":
        # Woodie Pivot Points
        # Note: Woodie uses current period's OPEN (not prev period's close) for the "close" component
        # This makes Woodie more responsive to current price action
        woodie_c = curr_period_open if not developing else close
        if not (woodie_c == woodie_c):
            return [na_float] * 11
        p = (h + l + 2 * woodie_c) / 4
        r1 = 2 * p - l
        s1 = 2 * p - h
        r2 = p + rng
        s2 = p - rng
        r3 = r1 + rng
        s3 = s1 - rng
        levels = [p, r1, s1, r2, s2, r3, s3, na_float, na_float, na_float, na_float]

    elif type_lower == "dm":
        # DeMark Pivot Points
        if not (o == o):
            return [na_float] * 11

        if c < o:
            x = h + 2 * l + c
        elif c > o:
            x = 2 * h + l + c
        else:  # c == o
            x = h + l + 2 * c

        p = x / 4
        r1 = x / 2 - l
        s1 = x / 2 - h
        # DM only has P, R1, S1
        levels = [p, r1, s1, na_float, na_float, na_float, na_float,
                  na_float, na_float, na_float, na_float]

    elif type_lower == "camarilla":
        # Camarilla Pivot Points
        p = (h + l + c) / 3
        r1 = c + rng * 1.1 / 12
        s1 = c - rng * 1.1 / 12
        r2 = c + rng * 1.1 / 6
        s2 = c - rng * 1.1 / 6
        r3 = c + rng * 1.1 / 4
        s3 = c - rng * 1.1 / 4
        r4 = c + rng * 1.1 / 2
        s4 = c - rng * 1.1 / 2
        # Camarilla has P, R1-R4, S1-S4 (no R5, S5)
        levels = [p, r1, s1, r2, s2, r3, s3, r4, s4, na_float, na_float]

    else:
        # Unknown type - return all NA
        levels = [na_float] * 11

    return levels


@overload
def pivothigh(source: float, leftbars: int, rightbars: int) -> PyneFloat:
    """
    This function returns price of the pivot high point. It returns 'NaN', if there was no pivot high point.

    :param source: The source series
    :param leftbars: Left strength
    :param rightbars: Right strength.
    :return: Price of the pivot high point, or NaN if no pivot
    """
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``. The
    # strength checks run on the truncated values, since those are the ones the
    # pivot window is built from.
    #
    # A zero strength is legal on that side: TradingView rejects only a NEGATIVE
    # strength (RE10001, "must be >= 0"), and measured on BINANCE:BTCUSDT 30m
    # ``ta.pivothigh(high, 0, 0)`` reports every bar's own high, ``(high, 5, 0)``
    # confirms a pivot on the bar that makes it, and ``(high, 0, 5)`` reports the
    # bar five back once nothing beat it.
    leftbars = int(leftbars)
    rightbars = int(rightbars)
    if not leftbars >= 0:
        raise _ArgumentNegativeError(function='ta.pivothigh', parameter='leftbars', value=leftbars)
    if not rightbars >= 0:
        raise _ArgumentNegativeError(function='ta.pivothigh', parameter='rightbars',
                                     value=rightbars)

    if not (source == source):  # is_na_arg
        return na_float

    pivotrange = leftbars + rightbars + 1
    ph, pi = cast(tuple[float, int], highest(source, pivotrange, _tuple=True, _check_eq=True))

    if pi == -rightbars:
        return ph

    return na_float


@overload
def pivothigh(leftbars: int, rightbars: int) -> PyneFloat:
    """
    This function returns price of the pivot high point. It returns 'NaN', if there was no pivot high point.

    :param leftbars: Left strength
    :param rightbars: Right strength.
    :return: Price of the pivot high point, or NaN if no pivot
    """
    try:
        # Declared, so the type pass reads the source as a float and pins the call
        source: float = safe_convert.safe_float(high)
        return pivothigh(source, leftbars, rightbars)  # type: ignore
    except TypeError:
        if not (high == high):
            return na_float
        else:
            raise


@overload
def pivotlow(source: float, leftbars: int, rightbars: int) -> PyneFloat:
    """
    This function returns price of the pivot low point. It returns 'NaN', if there was no pivot low point.

    :param source: The source series
    :param leftbars: Left strength
    :param rightbars: Right strength.
    :return: Price of the pivot low point, or NaN if no pivot
    """
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``. The
    # strength checks run on the truncated values, since those are the ones the
    # pivot window is built from.
    #
    # A zero strength is legal on that side: TradingView rejects only a NEGATIVE
    # strength (RE10001, "must be >= 0"), and measured on BINANCE:BTCUSDT 30m
    # ``ta.pivotlow(low, 5, 0)`` confirms a pivot on the bar that makes the low
    # and ``(low, 0, 5)`` reports the bar five back once nothing undercut it.
    leftbars = int(leftbars)
    rightbars = int(rightbars)
    if not leftbars >= 0:
        raise _ArgumentNegativeError(function='ta.pivotlow', parameter='leftbars', value=leftbars)
    if not rightbars >= 0:
        raise _ArgumentNegativeError(function='ta.pivotlow', parameter='rightbars',
                                     value=rightbars)

    if not (source == source):  # is_na_arg
        return na_float

    pivotrange = leftbars + rightbars + 1
    pl, pi = cast(tuple[float, int], lowest(source, pivotrange, _tuple=True, _check_eq=True))
    if pi == -rightbars:
        return pl

    return na_float


@overload
def pivotlow(leftbars: int, rightbars: int) -> PyneFloat:
    """
    This function returns price of the pivot low point. It returns 'NaN', if there was no pivot low point.

    :param leftbars: Left strength
    :param rightbars: Right strength.
    :return: Price of the pivot low point, or NaN if no pivot
    """
    try:
        # Declared, so the type pass reads the source as a float and pins the call
        source: float = safe_convert.safe_float(low)
        return pivotlow(source, leftbars, rightbars)  # type: ignore
    except TypeError:
        if not (low == low):
            return na_float
        else:
            raise


# noinspection PyUnusedLocal
@module_property
def pvi() -> PyneFloat:
    """
    Positive Volume Index.

    :return: Positive Volume Index
    """
    prev_close: Persistent[float] = 0.0
    prev_volume: Persistent[float] = 0.0
    prev_pvi: Persistent[float] = 1.0

    _pvi = prev_pvi + ((close - prev_close) / prev_close) * prev_pvi if volume > prev_volume else prev_pvi
    # na() predicate semantics: a division by zero (prev_close warmup 0.0) gives
    # inf, which is na on TV — not just nan, so the guard must be isfinite-based.
    if isinstance(_pvi, NA) or not math.isfinite(_pvi):
        _pvi = prev_pvi

    prev_close = close
    prev_volume = volume
    prev_pvi = _pvi

    return _pvi


# noinspection PyUnusedLocal
@module_property
def pvt() -> PyneFloat:
    """
    Price Volume Trend.

    :return: Price Volume Trend
    """
    prev_close: Persistent[float] = na_float
    chg = close - prev_close
    res = cum((chg / prev_close) * volume)
    prev_close = close
    return res


# noinspection PyShadowingBuiltins
def range(source: Series[TFI], length: int) -> TFI:
    """
    Returns the difference between the max and min values in a series.

    :param source: The source series
    :param length: Number of bars
    :return: The range of the source series
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.range', parameter='length', value=length)
    # The result has the source's type; pyright needs the casts, PyCharm does not
    if not (source == source):  # is_na_arg
        # noinspection PyUnnecessaryCast
        return cast(TFI, na_float)
    length = int(length)

    # Declared, so the type pass reads the window as a float one and pins both calls:
    # each group takes a source only as a float series, an int one included
    values: float = source
    # noinspection PyUnnecessaryCast
    return cast(TFI, highest(values, length) - lowest(values, length))


def rci(source: Series[float], length: int) -> PyneFloat:
    """
    Calculate Rank Correlation Index (RCI).

    :param source: Series of values to calculate RCI for
    :param length: Length of RCI calculation period
    :return: RCI value between -100 and 100, or na during warmup
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.rci', parameter='length', value=length)
    length = int(length)
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK
    # The slice below reads ``length`` candles of history; grow the source
    # buffer to fit it (the per-series default may be smaller). Done before the
    # warmup guard so the oldest candles are kept from the first bar on. The resize
    # is monotonic: a series ``length`` that dips low must not shrink the buffer, or
    # the slice a later increase needs would run off its end.
    if length > capacity:
        capacity = length
        max_bars_back(source, capacity)
    if not (source == source):  # is_na_arg
        return na_float

    if bar_index < length:
        return na_float

    # Collect values for performance (newest-first window)
    values = cast(list[float], source[:length])  # type: ignore

    # TV-exact pipeline (validated bit-for-bit on 333k synthetic windows across
    # lengths 2..14, 27.7k real BTCUSDT windows including ties, and dedicated
    # tie-threshold probes): values are grouped into rank-ties by ascending
    # sweep — a group collects every value closer than 1e-10 to the group's
    # smallest member (transitive, min-anchored clustering, NOT pairwise
    # epsilon comparison). Groups get 0-based average ranks (descending by
    # value), then moment-form variances (E[r^2] - mean^2), covariance from
    # deviation products, and the final (100*cov)/(sd_x*sd_y) scaling.
    # Every operation order below matters for bit-exactness — do not reorder.
    n = float(length)
    order = sorted(builtins.range(length), key=lambda k: values[k])
    ranks: list[float] = [0.0] * length
    pos = 0
    i = 0
    while i < length:
        anchor = values[order[i]]
        j = i
        while j < length and values[order[j]] - anchor < 1e-10:
            j += 1
        avg_rank = (length - 1) - (pos + pos + (j - i) - 1) / 2.0
        for t in builtins.range(i, j):
            ranks[order[t]] = avg_rank
        pos += j - i
        i = j
    sum_x = sum_y = sum_x2 = sum_y2 = 0.0
    for i in builtins.range(length):
        y = ranks[i]
        x = float(i)
        sum_x += x
        sum_y += y
        sum_x2 += x * x
        sum_y2 += y * y
    mean_x = sum_x / n
    mean_y = sum_y / n
    var_x = sum_x2 / n - mean_x * mean_x
    var_y = sum_y2 / n - mean_y * mean_y
    if var_x <= 0 or var_y <= 0:
        return na_float
    cov = 0.0
    for i in builtins.range(length):
        cov += (float(i) - mean_x) * (ranks[i] - mean_y)
    cov /= n
    return (100.0 * cov) / (math.sqrt(var_x) * math.sqrt(var_y))


# noinspection PyUnusedLocal
def rising(source: float, length: int) -> bool:
    """
    Test if the source series is now rising for length bars long.

    The rise test is tolerant: a step smaller than the float comparison tolerance
    does not count as rising, unlike ``ta.crossover`` or ``ta.highest``, which are
    exact.

    :param source: The source series
    :param length: The length of the rising test
    :return: True if the source series is rising for length bars long
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.rising', parameter='length', value=length)
    length = int(length)

    last_val: Persistent[float] = na_float
    counter: Persistent[int] = 0

    if not (last_val == last_val):
        last_val = source
        return False

    # Tolerant step test, measured on TradingView (probe m547)
    if source - last_val > _EPSILON:
        counter += 1
    else:
        counter = 0

    last_val = source
    return counter >= length


def rma(source: PyneFloat, length: int) -> PyneFloat:
    """
    Calculate the RMA (Running Moving Average, Wilder's smoothing) of the source series with
    the given length.

    Seed, warmup bar and na handling are :func:`ema`'s.

    :param source: The source series
    :param length: The length of the RMA
    :return: The RMA of the source series
    """
    # Measured law (probes m558): the step is ``(prev * (length - 1) + source) / length``.
    # This is NOT ``ema`` with alpha = 1 / length -- both alpha shapes drift from
    # TradingView on the majority of bars, so rma runs its own machine.
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.rma', parameter='length', value=length)
    length = int(length)
    if length == 1:  # Shortcut
        return source

    if not (source == source):  # is_na_arg
        return na_float

    last_val: Persistent[float] = na_float

    # Use SMA at warming stage
    if not (last_val == last_val):
        last_val = sma(source, length)
        return last_val

    # Warmed result
    last_val = (last_val * (length - 1) + source) / length
    return last_val


def roc(source: Series[float], length: int) -> PyneFloat:
    """
    Calculate the Rate of Change (ROC) of the source series with the given length.

    :param source: The source series
    :param length: The length of the ROC
    :return: The Rate of Change (ROC) of the source series
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.roc', parameter='length', value=length)
    if not (source == source):  # is_na_arg
        return na_float
    length = int(length)
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK
    # Grow the buffer so ``source[length]`` stays addressable for lengths beyond the
    # per-series default max_bars_back (500); otherwise it reads na and the roc is na.
    # The resize is monotonic: a series ``length`` that dips low must not shrink the
    # buffer, or the history a later increase needs would already be gone.
    if length > capacity:
        capacity = length
        max_bars_back(source, capacity)

    prev_val = source[length]
    chg = change(source, length)

    if not (prev_val == prev_val):
        return na_float

    return 100 * chg / prev_val


# noinspection PyUnusedLocal
def rsi(source: float, length: int) -> PyneFloat:
    """
    Calculate the Relative Strength Index (RSI) of the source series with the given length.

    :param source: The source series
    :param length: The length of the RSI
    :return: The Relative Strength Index (RSI) of the source series
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.rsi', parameter='length', value=length)
    if not (source == source):  # is_na_arg
        return na_float

    prev_src: Persistent[float] = na_float
    if not (prev_src == prev_src):
        prev_src = source
        return na_float

    rma_u = rma(builtins.max(source - prev_src, 0.0), length)
    rma_d = rma(builtins.max(prev_src - source, 0.0), length)
    prev_src = source

    # MEASURED (probe ``rsiconst_probe``, BINANCE:BTCUSDT 30m, 28519 bars): the
    # documented ``100 - 100/(1 + rma_u/rma_d)`` is only what the reference
    # snippet computes — the native machine first ZEROES each side under the
    # language's 1e-10 absolute tolerance, and a zeroed side SATURATES the
    # result instead of dividing. A weekly ``fixnan`` source held constant for
    # days decays ``rma_d`` to ~1e-11 while ``rma_u`` stays at ~10, where the
    # quotient form returns 99.99999999915303 and TradingView returns exactly
    # 100. The down side is tested FIRST, so a doubly zeroed pair (both sides
    # dormant) is 100, not 0 and not na — measured on 322 such bars.
    if rma_d <= 1e-10:
        return 100.0
    if rma_u <= 1e-10:
        return 0.0

    return 100 - 100 / (1 + rma_u / rma_d)


# noinspection PyShadowingBuiltins,PyUnusedLocal,PyShadowingNames
def sar(start: float = 0.02, inc: float = 0.02, max: float = 0.2) -> PyneFloat:
    """
    Parabolic SAR (Stop and Reverse) - method devised by J. Welles Wilder, Jr.,
    to find potential reversals in the market price direction of traded goods.

    :param start: Starting value for acceleration factor
    :param inc: Acceleration factor increment
    :param max: Maximum acceleration factor value
    :return: SAR value for current bar
    """
    # MEASURED (probes ``sar_probe``/``sar_probe2``, BINANCE:BTCUSDT 30m, 28915 bars):
    # TradingView validates NONE of the three arguments -- it runs the recurrence with
    # whatever it is given. ``start`` above ``max`` is a distinct series from both
    # ``max = start`` and ``start = max`` (so neither side is clamped to the other),
    # ``max`` of 0.9 / 0.7 / 0.5 stay distinct once ``inc`` is large enough to reach
    # them (so there is no 0.5 ceiling), and a zero, negative or zero-increment
    # acceleration factor computes rather than errors (an overflowing one runs into an
    # infinite value, which TradingView plots -- and ``na()`` reports -- as na). An
    # acceleration factor large enough to place the projected stop exactly ON the bar's
    # extreme also settles the tie: a bar whose high equals the short stop (or whose low
    # equals the long stop) does NOT reverse -- the level is merely carried forward by
    # the two-bar clip. ``ta.sar(0.25, 0.25, 0.13)`` puts 11 such bars in the window.
    #
    # MEASURED (probes ``sar/p1``, ``sar/p2``, ``sar/scan``, ``sar/scan2``, 2026-10-29): the
    # builtin IS the reference implementation published in the Pine manual, bit for bit --
    # including its warmup. Ten parameter sets (the defaults, ``(0.5, 0.5, 0.9)``,
    # ``(0.25, 0.25, 0.13)``, negative / zero start, increment and maximum, start above
    # maximum) agreed with a hand-written copy of it on every bar of CAPITALCOM:BTCUSD 5m
    # (20898 bars), CAPITALCOM:EURUSD 60m (23820) and 1m (26592), BINANCE:BTCUSDT 30m (31997)
    # and NASDAQ:AAPL 1D (11557); two parameter sets agreed on the first bars of 65 daily
    # ``request.security`` series that start inside a BITSTAMP:BTCUSD 1D chart (IPOs, coin
    # listings, stablecoins) and on every bar of the 64 of them that reach the chart's last
    # bar -- 70 different first bars in all. The warmup law:
    #
    # - the initial trend is decided on bar 1 by ``close > close[1]``, and a tie starts
    #   SHORT (COINBASE:USDCEUR, whose first two closes are both 0.831). It is not decided
    #   by ``high[1] > high``: that rule picks the other trend on 21 of the 70 first bars
    #   (CAPITALCOM:BTCUSD 5m among them: TV gives 62936.5 = low of bar 0 on bar 1, a long
    #   start, while high[1] > high would start short at 62976.35);
    # - bar 1 is NOT returned as the bare start value: the full step runs on it -- the
    #   projection, the reversal test (a large enough factor reverses already on bar 1,
    #   ``(0.5, 0.5, 0.9)`` on CAPITALCOM:BTCUSD 5m gives 62976.35 there, not 62936.5) and the
    #   one-bar clip -- with the acceleration factor left unchanged on that bar;
    # - the two-bar clip reads ``low[2]`` / ``high[2]`` only from bar 2 on.
    #
    # Every comparison is Pine's TOLERANT one (``core/pine_compare.py``), as in the
    # reference script: a projected stop within EPSILON of the bar's extreme does not
    # reverse. Exact tests miss TradingView on 8 of those 50 series -- e.g. CAPITALCOM:EURUSD
    # 1m, ``(0.5, 0.5, 0.9)``, bar 179: the short stop 1.12479 + 0.5 * (1.12463 - 1.12479)
    # rounds to 1.1247099999999999, one ulp below the high 1.12471, and TradingView keeps
    # the short there (strict tests: 3021 wrong bars over the five charts; tolerant: none).
    # Only the two reversal tests are observable -- the trend and extreme-point tests
    # compare two prices, which never sit closer than EPSILON without being equal.

    # Persistent states
    result: Persistent[float] = na_float
    max_min: Persistent[float] = na_float  # Extreme point
    acceleration: Persistent[float] = na_float
    is_below: Persistent[bool] = False  # SAR below the price, i.e. long
    is_first_trend_bar = False

    # Unlike ``tr``, the previous bars here are read from this function's OWN window,
    # which advances per CALL -- measured (probe m571): a ta.sar() inside an `if` is na
    # on TradingView for the whole run, even when only every 100th bar is skipped,
    # while a gated ta.atr() in the same block keeps producing values. The first gated
    # call has no history yet, so ``close[1]`` / ``high[1]`` are na (and a first call after
    # bar 1 never initializes at all); the recurrence below carries that na forward for
    # good, which is exactly what TradingView shows.
    # Reading the runner's global ``lib._last_*`` windows instead would invent values there.
    # ``result`` stays the FIRST argument of every min/max below, so an na result keeps
    # propagating the way Pine's ``math.min`` / ``math.max`` propagate it.

    if bar_index == 1:
        if close - close[1] > _EPSILON:
            is_below = True
            max_min = high
            result = low[1]
        else:
            is_below = False
            max_min = low
            result = high[1]
        is_first_trend_bar = True
        acceleration = start

    result = result + acceleration * (max_min - result)

    if is_below:
        if result - low > _EPSILON:
            is_first_trend_bar = True
            is_below = False
            result = builtins.max(high, max_min)
            max_min = low
            acceleration = start
    else:
        if result - high < -_EPSILON:
            is_first_trend_bar = True
            is_below = True
            result = builtins.min(low, max_min)
            max_min = high
            acceleration = start

    if not is_first_trend_bar:
        if is_below:
            if high - max_min > _EPSILON:
                max_min = high
                acceleration = builtins.min(acceleration + inc, max)
        else:
            if low - max_min < -_EPSILON:
                max_min = low
                acceleration = builtins.min(acceleration + inc, max)

    # Clip to the previous two bars' extremes
    if is_below:
        result = builtins.min(result, low[1])
        if bar_index > 1:
            result = builtins.min(result, low[2])
    else:
        result = builtins.max(result, high[1])
        if bar_index > 1:
            result = builtins.max(result, high[2])

    return result


def sma(source: Series[float], length: int) -> PyneFloat:
    """
    Calculate Simple Moving Average (SMA)

    :param source: The source series
    :param length: The length of the moving average
    :return: The Simple Moving Average (SMA)
    """
    # The divisor is the TRUNCATED length, not the argument: Pine's ``int / int``
    # keeps its fraction while staying int-typed, and ``ta.sma(close, R / 8)``
    # with R = 14 is ``ta.sma(close, 1)`` on TradingView, not a division by 1.75.
    # ``lib_math.sum`` truncates its own window the same way.
    length = int(length)
    # No decimal rounding here: ``lib_math.sum`` reproduces Pine's compensated
    # accumulator bit-for-bit, so the plain quotient IS TradingView's value.
    # Rounding to 15 decimals sits above the ulp for typical price magnitudes
    # and would perturb the last bits (measured: it breaks the match on 17451
    # of 22282 EURUSD 60m bars).
    return lib_math.sum(source, length) / length


def stdev(source: float, length: int, biased=True) -> PyneFloat:
    """
    Calculate the standard deviation of the source series with the given length.

    It is the square root of :func:`variance`, whose clamp applies here too, so
    cancellation regimes give 0.0, not na.

    :param source: The source series
    :param length: The length of the standard deviation
    :param biased: Specifies whether the biased or unbiased standard deviation is calculated
    :return: The standard deviation of the source series
    """
    # Measured (probes m556, 27.8k bars per configuration, zero mismatches):
    # TradingView's stdev is exactly sqrt of its variance on both paths.
    try:
        return math.sqrt(variance(source, length, biased))
    except TypeError:
        return na_float


# noinspection PyShadowingNames
def stoch(source: float | Series[float], high: float | Series[float], low: float | Series[float],
          length: int) -> PyneFloat:
    """
    Calculate the Stochastic Oscillator of the source series with the given length.

    The result is not clamped to ``[0, 100]``: a source that leaves the window range
    of ``high``/``low`` scales freely beyond it, and rounding can push an in-range
    source a hair above 100.

    :param source: The source series
    :param high: Series of high values
    :param low: Series of low values
    :param length: The length of the Stochastic Oscillator
    :return: The Stochastic Oscillator of the source series
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.stoch', parameter='length', value=length)
    if not (source == source and high == high and low == low):
        return na_float
    length = int(length)

    highs: Series[float] = high
    lows: Series[float] = low
    hmax = highest(highs, length)
    lmin = lowest(lows, length)

    if bar_index < length - 1:
        return na_float

    # Measured law (probes m561): the bare ratio with the multiplication done
    # FIRST, and without any clamping. Feeding a source three ranges below the
    # window low and three above it, TradingView reported the full -300..+400
    # span, and every one of the 22289 bars matched ``(100 * dl) / hl`` bit for
    # bit. That leading multiplication also rounds before the division, so a
    # source sitting exactly on the window high can come out as
    # 100.00000000000001 — clamping to 100.0 was the last divergence left in
    # the stochastic RSI chain.
    return 100 * (source - lmin) / (hmax - lmin)  # type: ignore


# noinspection PyUnusedLocal,PyShadowingNames,PyPep8Naming
def supertrend(factor: float | int, atrPeriod: int) -> tuple[PyneFloat, PyneFloat]:
    """
    Calculate Supertrend indicator.

    :param factor: ATR multiplier
    :param atrPeriod: ATR period length
    :return: Tuple of (supertrend value, direction). Direction: 1=down, -1=up
    """
    # The band comparisons below stay exact, bounded the same way as ``sar``: over 49k
    # bars the smallest non-zero band-to-band margin was 1.5e-9 and the smallest
    # close-to-band margin 2.0e-5, with nothing in the (0, 1e-10) band (probe m555). A
    # sub-tolerance perturbation of a band could not flip a direction decision either,
    # since those margins stay four decades above it.
    if not atrPeriod > 0:
        raise _ArgumentNotPositiveError(function='ta.supertrend', parameter='atrPeriod',
                                        value=atrPeriod)

    # Store persistent state
    prev_lower: Persistent[float] = na_float
    prev_upper: Persistent[float] = na_float
    prev_close: Persistent[float] = na_float
    prev_direction: Persistent[int] = na_int
    prev_supertrend: Persistent[float] = na_float

    # Calculate base values
    src = hl2
    atr_val = atr(atrPeriod)

    # This is a strange bug in Pine Script, but we need to replicate it
    if bar_index == 0:
        return 0.0, 1

    if not (src == src) or not (atr_val == atr_val):
        return na_float, prev_direction if prev_direction == prev_direction else 1

    # Calculate bands
    upper = src + factor * atr_val
    lower = src - factor * atr_val

    # First value initialization
    if not (prev_direction == prev_direction):
        direction = 1
        supertrend = upper
        prev_direction = direction
        prev_supertrend = supertrend
        prev_lower = lower
        prev_upper = upper
        prev_close = close
        return supertrend, direction

    # Adjust bands based on previous values
    if lower > prev_lower or prev_close < prev_lower:
        curr_lower = lower
    else:
        curr_lower = prev_lower

    if upper < prev_upper or prev_close > prev_upper:
        curr_upper = upper
    else:
        curr_upper = prev_upper

    # Calculate direction
    if prev_supertrend == prev_upper:
        direction = -1 if close > curr_upper else 1
    else:
        direction = 1 if close < curr_lower else -1

    # Calculate supertrend value
    supertrend = curr_upper if direction == 1 else curr_lower

    # Store values for next iteration
    prev_direction = direction
    prev_supertrend = supertrend
    prev_lower = curr_lower
    prev_upper = curr_upper
    prev_close = close

    return supertrend, direction


def swma(source: Series[float]) -> PyneFloat:
    """
    Symmetrically weighted moving average with fixed length: 4. Weights: [1/6, 2/6, 2/6, 1/6].

    :param source: The source series
    :return: The SWWMA of the source series
    """
    if not (source == source):  # is_na_arg
        return na_float

    return (source + 2 * source[1] + 2 * source[2] + source[3]) / 6


@module_function_property
def tr(handle_na: bool = False) -> PyneFloat:
    """
    Calculate True Range (TR)

    :param handle_na: If true, and previous day's close is NaN then tr would be calculated as
                      current day high-low. Otherwise (if false) tr would return NaN in such cases
    :return: True Range (TR)
    """
    # The runner's window, not this function's own state: TradingView reads close[1]
    # here, which advances on every bar, while a tr() inside a conditional branch runs
    # only on some of them. Measured on the "Follow Line Indicator" corpus script,
    # whose atr() calls sit in `if` branches: the accumulating rma stays per-call-site
    # and call-gated, only the previous close is global.
    prev_close = _last_close

    if not (prev_close == prev_close):
        val = (high - low) if handle_na else na_float
    else:
        val = builtins.max(high - low, abs(high - prev_close), abs(low - prev_close))

    return val  # type: ignore


def tsi(source: Series[float], short_length: int, long_length: int) -> PyneFloat:
    """
    True strength index. It uses moving averages of the underlying momentum
    of a financial instrument.

    :param source: Source series
    :param short_length: Short length
    :param long_length: Long length
    :return: True strength index between -1 and 1
    """
    if not short_length > 0:
        raise _ArgumentNotPositiveError(function='ta.tsi', parameter='short_length',
                                        value=short_length)
    if not long_length > 0:
        raise _ArgumentNotPositiveError(function='ta.tsi', parameter='long_length',
                                        value=long_length)
    if not (source == source):  # is_na_arg
        return na_float

    # Calculate momentum
    momentum = change(source)
    if not (momentum == momentum):
        return na_float

    # First smooth both momentum and abs(momentum)
    momentum_ema = ema(momentum, long_length)
    abs_momentum_ema = ema(abs(momentum), long_length)

    if not (momentum_ema == momentum_ema) or not (abs_momentum_ema == abs_momentum_ema):
        return na_float

    # Second smooth
    tsi_value = ema(momentum_ema, short_length)
    abs_value = ema(abs_momentum_ema, short_length)

    if not (abs_value == abs_value):
        return na_float

    return tsi_value / abs_value


def variance(source: Series[float],
             length: int,
             biased: bool = True) -> PyneFloat:
    """
    Calculate the rolling variance of the source series.

    The result is clamped at zero: under catastrophic cancellation the raw expression
    goes negative and comes back as 0.0. An unbiased variance with ``length == 1`` is na.

    :param source: The source series.
    :param length: The length of the rolling window.
    :param biased: If True, calculates biased variance; otherwise, calculates unbiased variance.
    :return: The variance of the source series.
    """
    # Measured law (probes m556, 27.8k bars each, synthetic full-mantissa,
    # catastrophic-cancellation and real close sources, lengths 1/2/5/9/14/20, every
    # displayed bar bit-identical): with p = math.sum(source, length),
    # q = math.sum(source * source, length) and m = p / length, TradingView computes
    #   biased:   max(0, q / length - m * m)
    #   unbiased: max(0, q / (length - 1) - p * m / (length - 1))
    # The unbiased subtraction is distributed over the division exactly as written --
    # visible whenever ``length - 1`` is not a power of two.
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.variance', parameter='length', value=length)
    length = int(length)

    # Both rolling machines must advance on every bar (na bars included), so
    # they run before any early return.
    p = lib_math.sum(source, length)
    q = lib_math.sum(source * source, length)
    if not (p == p) or not (q == q):
        return na_float
    if not biased and length == 1:
        return na_float

    m = p / length
    if biased:
        var = q / length - m * m
    else:
        var = q / (length - 1) - p * m / (length - 1)
    return builtins.max(0.0, var)


def valuewhen(condition: bool, source: TFIB, occurrence: int) -> TFIB:
    """
    Returns the value of the source series when the condition is true for the given occurrence.

    :param condition: The condition series
    :param source: The source series
    :param occurrence: The occurrence of the condition
    :return: The value of the source series when the condition is true for the given occurrence
    """
    # An int-typed Pine value can still carry a fraction (``int / int``); the
    # truncation happens where an integer is required — see ``_check_type``. The
    # domain check runs on the truncated value, which is the occurrence actually
    # looked up: a -0.5 IS occurrence 0, not an out-of-domain argument.
    occurrence = int(occurrence)
    if not occurrence >= 0:
        raise _ArgumentNegativeError(function='ta.valuewhen', parameter='occurrence',
                                     value=occurrence)

    # The remembered value survives every bar the condition is false, so a na
    # source on such a bar must not blank the result. A na source ON a condition
    # bar is recorded verbatim: it still consumes an occurrence and is returned
    # as na. Both measured on TradingView (CAPITALCOM:EURUSD 30m, condition
    # ``bar_index % 3 == 0`` over a source na on even bars): occurrence 1 read
    # from a condition bar whose source was na came back na while occurrence 2
    # reached past it to the older value, and a always-defined source held its
    # last value across the false bars.
    # MEASURED LAW — the occurrence ring is filled ONCE PER EXECUTION of the
    # body, and a discarded re-execution never gives its push back. On a
    # ``calc_on_order_fills`` bar where the condition is true and one order
    # fills, the current bar's value therefore occupies two slots; with two
    # fills, three (CAPITALCOM:EURUSD 30m, condition ``bar_index % 10 == 0``,
    # entry placed one bar earlier so it fills at the cond bar's open: with one
    # fill occurrences 0 and 1 both read the current bar and occurrence 2 the
    # previous cond bar, with a second intrabar fill 0/1/2 read the current bar
    # and 3 the previous one; the same script with COOF off reads the clean
    # 0/1/2 = current/previous/one-before ring). The shift stays for good — the
    # duplicate ages out of the ring like any other occurrence. ``var``
    # assignments and ``ta.cum`` are rolled back on the same bars, so this is
    # the ring itself living outside the rollback, which is ``varip``.
    values: IBPersistent[deque[TFIB]] = deque(maxlen=occurrence + 1)

    if condition:
        values.append(source)

    if len(values) == occurrence + 1:
        return values[0]
    # The numeric na stands in for the source's own type; pyright needs the cast
    # noinspection PyUnnecessaryCast
    return cast(TFIB, na_float)


@module_function_property
def vwap(source: Series[float] | None = None, anchor: bool | None = None,
         stdev_mult: float | None = None) -> PyneFloat | tuple[PyneFloat, PyneFloat, PyneFloat]:
    """
    Volume weighted average price.

    Referenced bare (``ta.vwap``) this is the variable form: the VWAP of ``hlc3``
    anchored to the session. Passing an explicit ``source`` selects the function
    form ``ta.vwap(source)``.

    :param source: The source series; defaults to ``hlc3`` for the bare variable form
    :param anchor: The condition that triggers the reset of VWAP calculation
    :param stdev_mult: If specified, the function will calculate the standard deviation bands based on the main VWAP
    :return: The VWAP value or tuple of (vwap, upper_band, lower_band) if stdev_mult is specified
    """
    src = hlc3 if source is None else source
    if not (src == src):
        return na_float if stdev_mult is None else (na_float, na_float, na_float)

    # Persistent variables for calculation
    sum_vol: Persistent[float] = 0.0
    sum_pv: Persistent[float] = 0.0
    sum_ppv: Persistent[float] = 0.0
    had_anchor: Persistent[bool] = False

    if anchor is None:
        anchor = session.isfirstbar

    # Reset calculations if anchor condition is met
    if anchor is not None and anchor:
        sum_vol = volume
        sum_pv = src * volume
        sum_ppv = 0.0
        had_anchor = True
    # Only accumulate after first anchor
    elif had_anchor:
        sum_vol += volume
        sum_pv += src * volume
    else:  # There was no anchor yet
        return na_float if stdev_mult is None else (na_float, na_float, na_float)

    # Calculate VWAP
    vwap_value = sum_pv / sum_vol
    if not (vwap_value == vwap_value):
        return na_float if stdev_mult is None else (na_float, na_float, na_float)

    # If stdev_mult is specified, calculate bands
    if had_anchor and stdev_mult is not None:
        sum_ppv += src * src * volume
        std = math.sqrt(builtins.max(0.0, sum_ppv / sum_vol - vwap_value * vwap_value))
        band_width = std * stdev_mult
        # Return tuple of (vwap, upper_band, lower_band)
        return vwap_value, vwap_value + band_width, vwap_value - band_width

    return vwap_value


def vwma(source: float, length: int) -> PyneFloat:
    return sma(source * volume, length) / sma(volume, length)


# noinspection PyUnusedLocal
@module_property
def wad() -> PyneFloat:
    """
    Williams Accumulation/Distribution.

    :return: Williams Accumulation/Distribution
    """
    prev_close: Persistent[float] = na_float
    true_high = builtins.max(high, prev_close)
    true_low = builtins.min(low, prev_close)
    momentum = close - prev_close
    gain = (close - true_low) if momentum > 0.0 else ((close - true_high) if momentum < 0.0 else 0.0)
    prev_close = close
    return cum(gain)


# The IDE findings here are ``@pyne`` transform artifacts: ``Persistent`` writes look
# unused because they are read on the NEXT bar, and the slice + ``oldest`` read
# on ``ff`` look ill-typed because ``Series[T]`` erases to ``T`` for the IDE.
# noinspection PyUnusedLocal,PyUnresolvedReferences,PyTypeChecker
def wma(source: Series[float], length: int) -> PyneFloat:
    """
    Calculate the Weighted Moving Average (WMA) of the source series with the given length.

    Unlike the other rolling averages this one does not compact the window: an na bar
    carries the previous value forward, so the average runs over the last ``length``
    bars, not over the last ``length`` non-na values. The na bar itself returns na.

    :param source: The source series
    :param length: The length of the WMA
    :return: The WMA of the source series
    """
    # Measured law (probes m560): Pine re-sums the whole window on every bar, OLDEST
    # first, weighting ``source[i]`` with ``length - i``. The order matters: summing
    # newest-first, or weighting with ``(length - i) * length`` the way the reference
    # pseudocode does, drifts on more than half of the bars. Being a full re-sum this
    # cannot be kept incremental -- an O(1) rolling update gives different last bits.
    # The forward-filled window was measured on scattered, consecutive and leading
    # gaps at every length.
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.wma', parameter='length', value=length)
    length = int(length)

    count: Persistent[int] = 0
    last: Persistent[float] = na_float
    const_len: Persistent[int] = 0
    norm: Persistent[float] = 0.0
    capacity: Persistent[int] = _SeriesImpl.DEFAULT_MAX_BARS_BACK

    source_na = not (source == source)  # is_na_arg
    if not source_na:
        count += 1
        last = builtins.float(source)

    # The forward-filled window must advance on every bar, na ones included.
    ff: Series[float] = last
    # Grow the buffer so the deepest read stays addressable for lengths beyond the
    # per-series default max_bars_back (500), which would otherwise return na. The
    # resize is monotonic and floored at the series' own default: a series ``length``
    # that dips low must not shrink the buffer, or the window a later increase needs
    # would already be gone (and the oldest-first walk would run off its end).
    if length > capacity:
        capacity = length
        max_bars_back(ff, capacity)

    if source_na or count < length:
        return na_float

    # The weight sum depends only on ``length``; accumulated with the same
    # sequential loop TV runs, but only when the length changes.
    if const_len != length:
        const_len = length
        n = 0.0
        for i in builtins.range(1, length + 1):
            n = n + builtins.float(i)
        norm = n

    # Fresh oldest-first walk every bar over the raw window list: bit-identical
    # to per-element ``ff[i]`` reads (the two accumulators are independent, so
    # hoisting the weight sum does not change either sequence), but several
    # times cheaper -- the ``__getitem__`` call dominates, not the arithmetic.
    summ = 0.0
    weight = 0.0
    for y in ff[0:length].oldest:
        weight = weight + 1.0
        summ = summ + y * weight

    return summ / norm


def wpr(length: int) -> PyneFloat:
    """
    Williams %R indicator.

    :param length: Length of the indicator
    :return: Williams %R value
    """
    if not length > 0:
        raise _ArgumentNotPositiveError(function='ta.wpr', parameter='length', value=length)
    length = int(length)

    if length == 1:
        return close

    hmax = highest(high, length)
    lmin = lowest(low, length)

    return 100 * (close - hmax) / (hmax - lmin)


@module_property
def wvad() -> PyneFloat:
    """
    Weighted Volume Accumulation/Distribution.

    :return: Weighted Volume Accumulation/Distribution
    """
    return (close - open) / (high - low) * volume
