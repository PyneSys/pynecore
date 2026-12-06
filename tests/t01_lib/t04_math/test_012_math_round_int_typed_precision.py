"""
``math.round`` tells its two overloads apart by the PRESENCE of a precision.

Pine's ``int`` is a static type only, so an int-TYPED precision reaches PyneCore
as a Python float whenever it came out of a division: ``R / 14`` is int-typed
with the value 1.0. Discriminating on ``isinstance(precision, int)`` read that
as "no precision given" and dropped the rounding -- a silent wrong result rather
than a crash, and reachable from any divided precision.

MEASURED on TradingView (FX:EURUSD@60, ``math.round(2.34567 + z, ...)``,
``R = input.int(14)``, ``z = bar_index >= 0 ? 0 : 1``):

| precision expression   | value | TradingView  |
|------------------------|-------|--------------|
| `(R + z) / 14`         | 1.0   | 2.3          |
| `(R + z) / 14 + 1`     | 2.0   | 2.35         |
| `2` (literal)          | 2     | 2.35         |
| `1 + z`                | 1     | 2.3          |
| `(R + z) / 8`          | 1.75  | 2.3378730879 |
| `(R + z) * 199 / 1400` | 1.99  | 2.3479196174 |

The last two rows use the fractional precision continuously; the formula behind
them is pinned in ``test_085_math_round_tv``.
"""
from pynecore.lib import math


def __test_integral_float_precision_rounds__():
    """A precision carried as a float rounds exactly like the same int"""
    assert math.round(2.34567, 1.0) == math.round(2.34567, 1) == 2.3
    assert math.round(2.34567, 2.0) == math.round(2.34567, 2) == 2.35
    assert math.round(2.34567, 0.0) == math.round(2.34567, 0) == 2.0
    # The int-typed division that produced the divergence in the first place
    assert math.round(2.34567, 14 / 14) == 2.3
    assert math.round(2.34567, 14 / 14 + 1) == 2.35
