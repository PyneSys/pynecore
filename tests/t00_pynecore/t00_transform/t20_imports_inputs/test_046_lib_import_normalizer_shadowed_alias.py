"""
@pyne

Import normalizer: a lib-module alias rebound later in the module

A lib-module alias rebound later in the module denotes that binding from
there on: the uses before the rebinding are rewritten to the lib path, the
uses after it are left alone.
"""
import pynecore.lib.ta as ta
import pynecore.lib.ta as x
from pynecore.lib import close, plot, script


def smoothed():
    return ta.sma(close, 3)


def first():
    return x.sma(close, 2)


import pynecore.lib.math as x  # noqa: E402


def second():
    return x.max(close, 2.0)


def ta():
    return 1.0


@script.indicator("shadowed alias")
def main():
    plot(smoothed() + ta() + first() + second(), 'x')


def __test_import_normalizer_shadowed_alias__(ast_transformed_code):
    """A lib alias is rewritten up to its rebinding and kept after a foreign rebinding.

    The alias is rewritten before its rebinding and kept after a foreign one;
    ``x`` is ta before its second import and math after it
    """
    assert ast_transformed_code.count('lib.ta.sma(') == 2
    assert 'lib.ta()' not in ast_transformed_code
    assert 'def ta():' in ast_transformed_code
    # ``x.max`` resolved to ``lib.math.max``, which the call-inlining pass then
    # copied into the site -- its na helper is the proof the path was math's
    assert '__inl·math_na_of_operands__' in ast_transformed_code
    assert 'lib.math.sma(' not in ast_transformed_code
