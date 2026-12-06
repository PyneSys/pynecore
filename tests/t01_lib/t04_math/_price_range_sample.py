"""
The deterministic sample of the price range that the logarithm ulp tests check by default.

The full sweep (every argument of a ``1.0000313`` geometric walk from ``1e-6`` to ``1e9``,
about 1.1 million) runs only under ``-m exhaustive``: its cost is the 50-digit ``Decimal``
oracle, not the kernel. The venue's ``log``/``log10`` kernels can only drift from the
exact logarithm in a few structured ways, and the sample puts its points where each of
them shows:

- the exponent term: every binade of the range, both of its edges included;
- the reduction table: 256 evenly spaced mantissas per binade reach every one of the 129
  rows the reciprocal picks in every binade the sweep reaches it (checked against the
  sweep); their phase moves by the golden ratio from binade to binade, so together they
  also visit all 4096 reciprocal bins, and the mantissas carry every bit;
- the series and the reciprocal's row choice: these only reach the last bit where the
  result is small, within a few percent of 1, so ``[7/8, 17/16)`` is checked at the
  sweep's own density (``2**-15``);
- the result's own binade: just below a power of two of the result its ulp halves, so a
  128-argument cluster at the sweep's density surrounds every argument whose logarithm
  is a power of two.

Fault injection into the pure-Python kernels (every table row's tail, every series
coefficient, the ``log(2)`` split, every reciprocal bin moved to the neighbouring row)
backs this: the sample catches every table and coefficient fault the full sweep catches,
and about as many reciprocal-bin faults (each catches a few the other misses).
"""
import math

__test_helper_GOLDEN = 0.6180339887498949
__test_helper_PER_BINADE = 256
__test_helper_NEAR_ONE_STEP = 2.0 ** -15
__test_helper_CLUSTER = 128


def __test_helper_price_range_sample(base: float, tight: tuple[float, ...]) -> list[float]:
    """
    The sample of ``[1e-6, 1e9)`` for the logarithm of ``base``.

    :param base: The logarithm's base (``math.e`` or ``10.0``), which places the arguments
                 whose result is a power of two.
    :param tight: Arguments of the full sweep where the venue already sits an ulp from the
                  exact logarithm, so any further ulp there fails.
    :return: The arguments, inside the swept range.
    """
    xs = [1e-6, math.nextafter(1e9, 0.0)]
    xs.extend(tight)

    for e in range(-20, 30):
        xs.append(math.ldexp(1.0, e))
        xs.append(math.nextafter(math.ldexp(1.0, e + 1), 0.0))
        phase = (e * __test_helper_GOLDEN) % 1.0
        for i in range(__test_helper_PER_BINADE):
            xs.append(math.ldexp(1.0 + (i + phase) / __test_helper_PER_BINADE, e))

    i = 0
    while True:
        x = 0.875 + (i + __test_helper_GOLDEN) * __test_helper_NEAR_ONE_STEP
        if x >= 1.0625:
            break
        xs.append(x)
        i += 1

    half = __test_helper_CLUSTER // 2
    for j in range(-6, 5):
        for sign in (1.0, -1.0):
            center = base ** (sign * 2.0 ** j)
            for i in range(__test_helper_CLUSTER):
                xs.append(center * (1.0 + (i + __test_helper_GOLDEN - half)
                                    * __test_helper_NEAR_ONE_STEP))

    return [x for x in xs if 1e-6 <= x < 1e9]
