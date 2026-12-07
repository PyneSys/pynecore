"""
@pyne

Formatting a non-finite number must never raise.

``safe_div`` returns a native ``inf`` on division by zero, and a Pine script
routinely feeds that straight into ``str.tostring`` (``(close - entry) / entry``
before the first entry is set). Infinity used to fall through to the digit
patterns, where ``round()`` raises ``OverflowError`` and ``Decimal`` raises
``InvalidOperation`` -- a formatting call killed the whole run.

The expected strings below are measured TradingView output, not inference. TV
runs two different number formatters: ``str.tostring`` uses the chart's number
formatter (``NaN`` everywhere except ``format.mintick``, which stringifies the
raw double), while ``str.format`` is Java DecimalFormat (the infinity symbol
carries the pattern's prefix and suffix, NaN does not).
"""
import pytest

from pynecore.lib import format as _format
# noinspection PyProtectedMember
from pynecore.lib.string import _format_number

INF = float('inf')
NEG_INF = float('-inf')
NAN = float('nan')


def main():
    """Dummy main to satisfy the @pyne script loader."""
    pass


@pytest.mark.parametrize("value,fmt_type,expected", [
    (INF, _format.mintick, "Infinity"),
    (NEG_INF, _format.mintick, "-Infinity"),
    (NAN, _format.mintick, "NaN"),
    pytest.param(INF, '', "NaN", id='inf-no_format-NaN'),
    (INF, _format.percent, "NaN%"),
    (INF, _format.volume, "NaNT"),
    (INF, _format.price, "NaN"),
    (INF, _format.inherit, "NaN"),
    (NAN, _format.percent, "NaN%"),
    (NAN, _format.volume, "NaN"),
])
def __test_tostring_non_finite__(value: float, fmt_type: str, expected: str):
    """str.tostring's chart formatter never raises on inf/nan"""
    assert _format_number(value, fmt_type=fmt_type) == expected


@pytest.mark.parametrize("value,fmt_type,precision,expected", [
    pytest.param(INF, '', '#.###', "∞", id="inf"),
    pytest.param(NEG_INF, '', '#.###', "-∞", id="neg_inf"),
    pytest.param(NAN, '', '#.###', "NaN", id="nan"),
    pytest.param(INF, 'integer', '#.###', "∞", id="inf_integer"),
    pytest.param(INF, 'currency', '#.###', "$∞", id="inf_currency"),
    pytest.param(INF, _format.percent, '#.###', "∞%", id="inf_percent"),
    pytest.param(INF, '', '+#.##;-#.##', "+∞", id="inf_signed_pattern"),
    pytest.param(NAN, 'currency', '#.###', "NaN", id="nan_currency"),
])
def __test_format_non_finite__(value: float, fmt_type: str, precision: str, expected: str):
    """str.format's DecimalFormat affixes the infinity symbol but not NaN"""
    assert _format_number(value, fmt_type=fmt_type, precision=precision,
                          decimal_format=True) == expected
