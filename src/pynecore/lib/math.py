from typing import Any, TypeVar, cast, overload
import builtins
import math

from ..core import fdlibm, pine_math
from ..errorcodes import EmptyCollectionError as _EmptyCollectionError
from ..types.na import NA, na_float, na_int
from ..types import PyneFloat, PyneInt
from ..types.pine_types import pine_int

from . import syminfo
from ._math_stateful import random, sum

TFI = TypeVar('TFI', float, int)
# Result-side twin of TFI: int FIRST, so an argument of unknown type keeps the
# Pine int, and spelled with the Pyne aliases, which PyCharm resolves to its
# indexable int/float
TIF = TypeVar('TIF', PyneInt, PyneFloat)

__all__ = [
    'e', 'pi', 'phi', 'rphi',
    'abs', 'acos', 'asin', 'atan', 'avg', 'ceil', 'cos', 'exp', 'floor',
    'log', 'log10', 'max', 'min', 'pow', 'random', 'round', 'round_to_mintick',
    'sign', 'sin', 'sqrt', 'sum', 'tan', 'todegrees', 'toradians'
]

# Constants
e: PyneFloat = math.e
pi: PyneFloat = math.pi
phi: PyneFloat = (1 + math.sqrt(5)) / 2
rphi: PyneFloat = 1 / phi

# `0.5 - 1e-10` as an exact fraction, the tie threshold round() compares against
_ROUND_TIE_SCALE = 10 ** 10
_ROUND_TIE_HALF = 5 * 10 ** 9 - 1
# round() uses a precision above this as this
_ROUND_MAX_PRECISION = 16.0
# From here up every double is an integer
_ROUND_INT_LIMIT = 2.0 ** 52

# noinspection PyShadowingBuiltins
def abs(number: TIF | NA[TIF]) -> TIF:
    """
    Returns the absolute value of a number.

    :param number: A number.
    :return: The absolute value of the number, of the number's own type.
    """
    if not (number == number):  # is_na_arg
        # The numeric na is the na of both int and float; pyright needs the cast
        # noinspection PyUnnecessaryCast
        return cast(TIF, na_float)
    return cast(TIF, builtins.abs(number))


def acos(angle: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns the arc cosine of a value.

    :param angle: A value.
    :return: The arc cosine of the value.
    """
    if not (angle == angle):  # is_na_arg
        return na_float
    # TV's JVM has no JIT intrinsic for acos/asin: their runtime is StrictMath (fdlibm)
    return fdlibm.acos(angle)


def asin(angle: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns the arc sine of a value.

    :param angle: A value.
    :return: The arc sine of the value.
    """
    if not (angle == angle):  # is_na_arg
        return na_float
    return fdlibm.asin(angle)


def atan(angle: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns the arc tangent of a value.

    :param angle: A value.
    :return: The arc tangent of the value.
    """
    if not (angle == angle):  # is_na_arg
        return na_float
    return fdlibm.atan(angle)


def avg(*numbers: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns the average of the numbers.

    :param numbers: Numbers.
    :return: The average of the numbers.
    """
    # Measured law (probes m569-m576): TradingView runs two different sums here.
    # Up to two arguments the terms are added plainly -- a compensated sum was
    # rejected on 4188 bars where the two disagree, with zero counter-examples.
    # From three arguments on, the terms go through a Kahan compensated sum whose
    # pending correction is flushed back into the total before the division; that
    # flush was confirmed on every bar where it decides the last bit, and a plain
    # sum misses TradingView on up to a quarter of the bars once the terms differ
    # in magnitude.
    if not numbers:
        raise _EmptyCollectionError(function='math.avg')

    count = len(numbers)
    for n in numbers:
        if not (n == n):
            return na_float

    if count <= 2:
        summ = 0.0
        for n in numbers:
            summ = summ + n
        return summ / count

    summ = 0.0
    compensation = 0.0
    for n in numbers:
        y = n - compensation
        t = summ + y
        compensation = (t - summ) - y
        summ = t

    return (summ - compensation) / count


def ceil(number: TFI | NA[TFI]) -> PyneInt:
    """
    Returns the smallest integer greater than or equal to a number.

    :param number: A number.
    :return: The smallest integer greater than or equal to the number.
    """
    if not (number == number):  # is_na_arg
        return na_int
    return pine_int(math.ceil(number))


def cos(angle: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns the cosine of an angle.

    :param angle: An angle in radians.
    :return: The cosine of the angle.
    """
    if not (angle == angle):  # is_na_arg
        return na_float
    # TV's JIT evaluates runtime cos/sin/exp with the Intel-LIBM intrinsics,
    # which pine_math ports bit-exactly (parse-time constants fold with
    # fdlibm instead -- see transformers/const_fold.py)
    return pine_math.cos(angle)


def exp(number: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns e raised to the power of a number.

    :param number: A number.
    :return: e raised to the power of the number.
    """
    if not (number == number):  # is_na_arg
        return na_float
    return pine_math.exp(number)


def floor(number: TFI | NA[TFI]) -> PyneInt:
    """
    Returns the largest integer less than or equal to a number.

    :param number: A number.
    :return: The largest integer less than or equal to the number.
    """
    if not (number == number):  # is_na_arg
        return na_int
    # int() truncates toward zero; Pine's floor is a true floor (floor(-1.2) == -2).
    return pine_int(math.floor(number))


def log(number: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns the natural logarithm of a number.

    :param number: A number.
    :return: The natural logarithm of the number.
    """
    if not (number == number):  # is_na_arg
        return na_float
    return pine_math.log(number)


def log10(number: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns the base-10 logarithm of a number.

    :param number: A number.
    :return: The base-10 logarithm of the number.
    """
    if not (number == number):  # is_na_arg
        return na_float
    return pine_math.log10(number)


def _na_of_operands(numbers: tuple[Any, ...]) -> Any:
    """
    Return the na matching the operands' numeric contract: the typeless na when
    no operand carries a type at all, the numeric na otherwise.

    Pine's int is a static type only, so an int-typed na and a float-typed na
    are the same native nan at runtime; only the typeless ``na`` (an ``NA``
    with no type) is distinct, and it must stay typeless so it does not push
    a contract on the caller.
    """
    for n in numbers:
        if n == n or not isinstance(n, NA) or n.__pyne_na_type__ is not None:
            return na_float
    return NA(None)


# noinspection PyShadowingBuiltins
@overload
def max(*numbers: int) -> PyneInt: ...
# PyCharm cannot match a TypeVar-constrained overload against the implementation;
# pyright checks this set and finds it consistent
# noinspection PyShadowingBuiltins,PyOverloads
@overload
def max(*numbers: TIF | NA[TIF]) -> TIF: ...


# noinspection PyShadowingBuiltins
def max(*numbers: TIF | NA[TIF]) -> TIF:
    """
    Returns the largest number.

    :param numbers: Numbers.
    :return: The largest number.
    """
    if not numbers:
        raise _EmptyCollectionError(function='math.max')

    # The na scan is a plain loop, not ``any(... for n in numbers)``: the generator
    # object the comprehension allocates on every call is pure overhead here, and
    # these two are among the most-called builtins in a script (a rolling
    # min/max loop reaches them once per window element per bar).
    for n in numbers:
        if not (n == n):  # is_na_arg
            return _na_of_operands(numbers)

    return builtins.max(cast(list[TIF], numbers))


# noinspection PyShadowingBuiltins
@overload
def min(*numbers: int) -> PyneInt: ...
# See max: a PyCharm limitation, not an inconsistency
# noinspection PyShadowingBuiltins,PyOverloads
@overload
def min(*numbers: TIF | NA[TIF]) -> TIF: ...


# noinspection PyShadowingBuiltins
def min(*numbers: TIF | NA[TIF]) -> TIF:
    """
    Returns the smallest number.

    :param numbers: Numbers.
    :return: The smallest number.
    """
    if not numbers:
        raise _EmptyCollectionError(function='math.min')

    # Plain loop instead of ``any(... for n in numbers)`` -- see :func:`max`.
    for n in numbers:
        if not (n == n):  # is_na_arg
            return _na_of_operands(numbers)

    return builtins.min(cast(list[TIF], numbers))


# noinspection PyShadowingBuiltins
def pow(base: TFI | NA[TFI], exponent: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns a number raised to the power of another number.

    :param base: The base number.
    :param exponent: The exponent number.
    :return: The base number raised to the power of the exponent number.
    """
    # One self-comparison per operand is the whole na test: a numeric na is a nan,
    # and no NA object compares equal to itself either (the three-state bool na
    # answers ``==`` with itself, a falsy NA). An inlined ``math.pow(x, 2)`` is
    # therefore a single compare in front of ``x * x``.
    if not (base == base) or not (exponent == exponent):  # is_na_arg
        return na_float

    # A runtime pow on TradingView is the JVM's x86 Math.pow intrinsic, which
    # pine_math ports bit-exactly. Its first shortcut is repeated here so that
    # an inlined ``math.pow(x, 2)`` stays a bare ``x * x``; pine_math keeps the
    # rest (``pow(x, 0.5)`` is ``sqrt(x)``, but ``pow(x, -1)`` is not ``1 / x``
    # and ``pow(x, 3)`` is not ``x * x * x``).
    b = cast(float, base)
    if exponent == 2:
        return b * b
    return pine_math.pow(b, exponent)


# PyCharm cannot match a TypeVar-constrained overload against the implementation, nor
# see an int result as a float one; pyright checks this set and finds it consistent
# noinspection PyShadowingBuiltins,PyOverloads
@overload
def round(number: TFI | NA[TFI]) -> PyneInt: ...
# noinspection PyShadowingBuiltins,PyOverloads
@overload
def round(number: TFI | NA[TFI], precision: PyneInt) -> PyneFloat: ...


# noinspection PyShadowingBuiltins
def round(number: TFI | NA[TFI], precision: PyneInt = na_int) -> PyneFloat | PyneInt:
    """
    Returns a number rounded to a specified number of decimal places, ties going
    away from zero.

    Without a precision, or with a precision of zero or less, the number is
    rounded to an integer. A positive precision keeps the integer part of the
    number and rounds only its fractional part to ``precision`` decimals; a
    fractional precision is used as it is, and a precision above 16 acts as 16.

    :param number: A number.
    :param precision: The number of decimal places to round to.
    :return: The rounded number.
    """
    # The two overloads are told apart by the PRESENCE of a precision, never by
    # its Python type: an int-TYPED Pine expression can arrive as a float
    # (``math.round(x, 4 / 2)``), and an ``isinstance(precision, int)`` test
    # silently took that for "no precision given" and dropped the rounding.
    has_precision = precision == precision  # is_na_arg (inverted)
    if not (number == number):  # is_na_arg
        # No precision means the int contract (first overload), so an int-typed na
        return na_float if has_precision else na_int
    if not math.isfinite(number):
        # Pine has no non-finite values (1/0 is na); the precision overload keeps
        # builtins.round() behavior (returns the float unchanged), but the
        # one-argument overload must honor its int contract, so it yields an int na
        return cast(float, number) if has_precision else na_int
    negative = number < 0.0
    magnitude = -number if negative else number
    if not has_precision or precision <= 0.0:
        # Half away from zero, compared EXACTLY: a value below the tie rounds down
        # however close it sits (452523.49999999994 -> 452523 at 5.8e-11), an exact
        # tie goes away from zero (2.5 -> 3, -2.5 -> -3). MEASURED on
        # BINANCE:BTCUSDT@30 and FX:EURUSD@60 (probes roundprobe, mr2, mr3, mr10).
        # A negative precision does NOT round to tens or hundreds: it is the same
        # integer rounding (1234.5678 @ -2 -> 1235, 2.5 @ -3 -> 3, mr2/mr3).
        # The fraction is compared, not ``magnitude + 0.5`` floored: that sum
        # rounds 0.49999999999999994 up to 1.0, where TV answers 0 at every
        # precision <= 0 (CAPITALCOM:EURUSD@60, probe roundrt: the value built at
        # runtime, as a literal is embedded rounded to 16 places). From 2**52 up
        # every double is an integer.
        if magnitude >= _ROUND_INT_LIMIT:
            return cast(float, number)
        units = math.floor(magnitude)
        if magnitude - units >= 0.5:
            units += 1
        # A Pine int is a double at runtime: the integral result travels as a float
        return float(-units if negative else units)
    # TV splits the number into its integer part and its fraction and scales ONLY
    # the fraction: ``i + round(f * scale) / scale``. That is why a fractional
    # precision gives 2.34567 @ 0.25 -> 2.5623413251903493 (= 2 + 10**-0.25)
    # rather than anything near the input. The scale is the reciprocal of
    # ``10**-precision``, not ``10**precision`` -- the two differ by 1 ulp at
    # precision 0.75, 1.75, 2.5 and 3.5 and the reciprocal reproduces every
    # measurement; the very same double is the divisor. MEASURED on FX:EURUSD@60
    # (probes mr1-mr14: 448/448 at precision <= 15, plus mrp1/mrp2 for the tie
    # rule and the precision cap below).
    # Above 16 the precision is clamped: every measured value at 16.001 .. 400 is
    # bit-identical to the one at 16 (mrp2), while at 15.8 .. 16 TV's own last
    # bit is not fully modelled (67/78 there) -- that noise is inherited by the
    # clamped range.
    # ``10**-p`` is the runtime ``Math.pow`` (pine_math), not the platform's: at the
    # 26 fractional precisions <= 16 where the two disagree, CAPITALCOM:EURUSD@60
    # (probe roundpm, 620100 values) misses 1256 with it, all at p >= 13.1 where
    # every variant misses, and 43352 with the platform's.
    p = precision if precision <= _ROUND_MAX_PRECISION else _ROUND_MAX_PRECISION
    scale = 1.0 / pine_math.pow(10.0, -p)
    fraction = math.fmod(magnitude, 1.0)
    scaled = fraction * scale
    units = math.floor(scaled)
    offset = scaled - units - 0.5
    # The tie is decided on the EXACT product of the two doubles with the same
    # 1e-10 tolerance the relational operators and round_to_mintick carry: the
    # double product cannot tell 13.887175 @ 5 (exact product 9.7e-11 short, TV
    # rounds up) from 63.986275 @ 5 (1.02e-10 short, TV rounds down) -- both
    # scale to the same 88717.4999999999 -- yet the exact product does (mrp1:
    # 59/59 where the double product misses 4), and the threshold sits at
    # 1e-10 to within 1e-16 (0.266741911488056 @ 0.75 up at 9.99981e-11,
    # 0.14999999999 @ 1 down at 1.0000e-10). Only a near-tie is worth the exact
    # product; the window covers the double's own error (8 ulp) at any magnitude.
    slack = 1e-9 + scaled * 1.8e-15
    if -slack < offset < slack:
        numerator, denominator = fraction.as_integer_ratio()
        scale_numerator, scale_denominator = scale.as_integer_ratio()
        numerator *= scale_numerator
        denominator *= scale_denominator
        remainder = numerator - units * denominator
        if remainder * _ROUND_TIE_SCALE >= _ROUND_TIE_HALF * denominator:
            units += 1
    elif offset > 0.0:
        units += 1
    value = magnitude - fraction + units / scale
    # ``0.0 - value``: a negative fraction rounded away to nothing is 0, not -0
    # (-7.12675179601e-05 @ 2.5 -> 0 in mr10; TV prints -0 as "0" anyway).
    return 0.0 - value if negative else value


def _round_fraction(magnitude: float, scale: float) -> float:
    """
    Round the fractional part of a non-negative finite number to the grid ``1 / scale``,
    keeping its integer part: ``i + round(f * scale) / scale``, ties going up.

    :func:`round_to_mintick` below a mintick of 1 (``scale`` is the reciprocal of the
    mintick). It is :func:`round`'s precision branch, which keeps its own inlined copy
    because ``math.round`` runs on the per-bar path (a call costs it about 7%): change the
    two together.

    :param magnitude: A non-negative finite number.
    :param scale: The reciprocal of the grid step.
    :return: The rounded number.
    """
    fraction = math.fmod(magnitude, 1.0)
    scaled = fraction * scale
    units = math.floor(scaled)
    offset = scaled - units - 0.5
    # The exact tie decision of `round()`, see there.
    slack = 1e-9 + scaled * 1.8e-15
    if -slack < offset < slack:
        numerator, denominator = fraction.as_integer_ratio()
        scale_numerator, scale_denominator = scale.as_integer_ratio()
        numerator *= scale_numerator
        denominator *= scale_denominator
        remainder = numerator - units * denominator
        if remainder * _ROUND_TIE_SCALE >= _ROUND_TIE_HALF * denominator:
            units += 1
    elif offset > 0.0:
        units += 1
    return magnitude - fraction + units / scale


@overload
def round_to_mintick(number: float | int) -> float: ...
# The Pyne-typed face for PyCharm, whose indexable Pyne classes the builtin overload
# above does not return; PyCharm then calls it unreachable behind that one
# noinspection PyOverloads
@overload
def round_to_mintick(number: PyneFloat | PyneInt) -> PyneFloat: ...

def round_to_mintick(number: PyneFloat | PyneInt) -> PyneFloat:
    """
    Returns value rounded to symbol's mintick, ties going away from zero.
    """
    if not (number == number):  # is_na_arg
        return na_float
    minmove = syminfo.minmove
    pricescale = syminfo.pricescale
    if minmove < pricescale:
        # Below 1 the mintick rounds like `round()` with a precision: the integer part
        # is kept and only the fraction goes to the grid, on the scale `1 / mintick`,
        # whose quotient is the last operation. MEASURED (probes rtm1..rtm4, 2026-12-16,
        # every column 100%): CAPITALCOM:EURUSD 30m (mintick 1e-5, 438804 values; the
        # scale is 99999.99999999999, so 1.1532213 -> 1.1532200000000001, not the
        # nearest double), NSE:NIFTY 30m (0.05, minmove 5), NSE:NIFTY1! 30m (0.1) and
        # BINANCE:BTCUSDT 30m (0.01: 1.56789918 -> 1.5699999999999998).
        negative = number < 0.0
        value = _round_fraction(-number if negative else number, 1.0 / (minmove / pricescale))
        return 0.0 - value if negative else value
    # From a mintick of 1 up the whole number goes to the grid: CME:BTC1! 30m (mintick
    # 5, probe rtm5: 12.3 -> 10, 17.6 -> 20, 95152.5 -> 95155).
    return _round_to_tick_grid(number)


def _round_to_tick_grid(number: float) -> float:
    """
    Round a number to the symbol's tick grid as a whole, ties going away from zero:
    ``units * minmove / pricescale``.

    :func:`round_to_mintick` from a mintick of 1 up, and the strategy engine's trailing
    stop at every mintick: TradingView rounds a trailing stop this way even where the Pine
    builtin keeps the integer part apart (CAPITALCOM:EURUSD 30m: four trailing strategies
    lose their exact quantities and net profit with the builtin's rule).

    :param number: A number, not na.
    :return: The number on the tick grid.
    """
    # `mintick = minmove / pricescale` (Pine syminfo), so the position on the grid is
    # `number * pricescale / minmove`, reconstructed from the int pair, not divided by the
    # double mintick. TV decides a tie on the EXACT value of that product with the same
    # 1e-10 tolerance `round()` carries. MEASURED on BINANCE:BTCUSDT 30m: 19999.585, whose
    # product falls 8.7e-11 short of the tie, rounds UP, while 16384.245 at 1.0e-10 short
    # rounds DOWN -- yet both products are the very same exactly representable `.5` as a
    # double, so no double-precision model can separate them. Negatives are symmetric
    # (-1.075 -> -1.08, -94130.045 -> -94130.04).
    minmove = syminfo.minmove
    pricescale = syminfo.pricescale
    negative = number < 0.0
    magnitude = -number if negative else number
    scaled = magnitude * pricescale / minmove
    units = builtins.int(scaled)
    offset = scaled - units - 0.5
    # Only a near-tie is worth the exact product; elsewhere the double decides. The
    # window covers the double's own error (8 ulp) at any magnitude.
    slack = 1e-6 + scaled * 1.8e-15
    if -slack < offset < slack:
        numerator, denominator = float(magnitude).as_integer_ratio()
        # The tick pair is a Pine int (a double); the exact product needs the native ints
        numerator *= builtins.int(pricescale)
        denominator *= builtins.int(minmove)
        units, remainder = divmod(numerator, denominator)
        if remainder * _ROUND_TIE_SCALE >= _ROUND_TIE_HALF * denominator:
            units += 1
    elif offset > 0.0:
        units += 1
    return (-units if negative else units) * minmove / pricescale


def sign(number: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns the sign of a number.

    :param number: A number.
    :return: The sign of the number.
    """
    if not (number == number):  # is_na_arg
        return na_float
    if number == 0.0:
        return 0.0
    if number > 0.0:
        return 1.0
    return -1.0


def sin(angle: float | int | NA) -> PyneFloat:
    """
    Returns the sine of an angle.

    :param angle: An angle in radians.
    :return: The sine of the angle.
    """
    if not (angle == angle):  # is_na_arg
        return na_float
    return pine_math.sin(angle)


def sqrt(number: float | int | NA) -> PyneFloat:
    """
    Returns the square root of a number.

    :param number: A number.
    :return: The square root of the number.
    """
    if not (number == number):  # is_na_arg
        return na_float
    if number < 0.0:
        return na_float
    return math.sqrt(number)


def tan(angle: TFI | NA[TFI]) -> PyneFloat:
    """
    Returns the tangent of an angle.

    :param angle: An angle in radians.
    :return: The tangent of the angle.
    """
    if not (angle == angle):  # is_na_arg
        return na_float
    return pine_math.tan(angle)


def todegrees(radians: TFI | NA[TFI]) -> PyneFloat:
    """
    Converts an angle from radians to degrees.

    :param radians: An angle in radians.
    :return: The angle in degrees.
    """
    if not (radians == radians):  # is_na_arg
        return na_float
    return math.degrees(radians)


def toradians(degrees: TFI | NA[TFI]) -> PyneFloat:
    """
    Converts an angle from degrees to radians.

    :param degrees: An angle in degrees.
    :return: The angle in radians.
    """
    if not (degrees == degrees):  # is_na_arg
        return na_float
    return math.radians(degrees)
