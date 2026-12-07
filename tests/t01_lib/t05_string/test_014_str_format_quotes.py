"""
@pyne

How str.format reads its pattern.

Every expected string below is measured TradingView output, not inference. The
pattern is scanned the way Java's MessageFormat does it: single quotes open a
literal section in which braces lose their meaning, ``''`` is one literal quote,
an unterminated quote makes the rest of the pattern literal, and an unquoted
``}`` outside a placeholder is literal as well -- only ``{`` opens one. This is
what lets a webhook script carry a JSON body through str.format:
``"'{'\\"stop\\": {0}'}'"`` prints real braces around a formatted number.

Inside a placeholder the segments are handed on almost untouched. The argument
index is parsed strictly (``{0 ,number,#}`` is an error on TradingView, not
index 0) but an index nobody passed an argument for is echoed rather than raised,
so a misnumbered placeholder does not stop the script. The type and any style
KEYWORD are matched trimmed and lowercased, while a style that is a DecimalFormat
pattern keeps its spaces and quotes -- so ``{0, number, #.#}`` prints a leading
space and ``'#'.##`` a leading hash.
"""
import pytest

from pynecore.lib.string import format as str_format


def main():
    """Dummy main to satisfy the @pyne script loader."""
    pass


@pytest.mark.parametrize("fmt,args,expected", [
    # Quoting in the literal text
    pytest.param("{0}", (1,), "1", id="plain_placeholder"),
    pytest.param("'{'", (1,), "{", id="quoted_open_brace"),
    pytest.param("'}'", (1,), "}", id="quoted_close_brace"),
    pytest.param("'{0}'", (1,), "{0}", id="quoted_placeholder"),
    pytest.param("'{'0'}'", (1,), "{0}", id="quoted_braces_around_index"),
    pytest.param("'{{ticker}}'", (1,), "{{ticker}}", id="quoted_double_braces"),
    pytest.param("a'{'b'}'c", (1,), "a{b}c", id="quoted_braces_inside_text"),
    pytest.param("'abc'", (1,), "abc", id="quoted_text"),
    pytest.param("''", (1,), "'", id="doubled_quote"),
    pytest.param("it''s {0}", (1,), "it's 1", id="doubled_quote_in_text"),
    pytest.param("'{'''}'", (1,), "{'}", id="doubled_quote_inside_quote"),
    pytest.param("'{0}' {0}", (1,), "{0} 1", id="quoted_then_real_placeholder"),
    pytest.param("'{0}'{0}'{0}'", (1,), "{0}1{0}", id="quotes_around_real_placeholder"),
    # An unterminated quote runs to the end of the pattern
    pytest.param("{0} 'unterminated {0}", (1,), "1 unterminated {0}", id="unterminated_quote"),
    pytest.param("x'", (1,), "x", id="trailing_quote"),
    # Arguments are never rescanned for quotes
    pytest.param("{0}", ("a'b",), "a'b", id="quote_in_argument"),
    # The whole webhook idiom the wild corpus runs into
    pytest.param("'{'\"price\": {0,number,#.##}, \"tag\": '\"{{ticker}}\"}'", (1.234,),
                 '{"price": 1.23, "tag": "{{ticker}}"}', id="webhook_json"),
    # An index with no argument behind it prints as its own placeholder
    pytest.param("{1}", (1,), "{1}", id="missing_argument"),
    pytest.param("{0} {2}", (1, 2), "1 {2}", id="missing_argument_after_present"),
])
def __test_format_quoting__(fmt: str, args: tuple, expected: str):
    """str.format resolves quotes the way TradingView does"""
    assert str_format(fmt, *args) == expected


@pytest.mark.parametrize("fmt,args,expected", [
    # A style keyword is matched trimmed and lowercased ...
    pytest.param("{0,NUMBER,#.#}", (1.234,), "1.2", id="uppercase_keyword"),
    pytest.param("{0, number, integer}", (1.34,), "1", id="integer_keyword_with_spaces"),
    pytest.param("{0, number, currency}", (1340000,), "$1,340,000.00",
                 id="currency_keyword_with_spaces"),
    pytest.param("{0, number, percent}", (0.1,), "10%", id="percent_keyword_with_spaces"),
    # ... but a DecimalFormat pattern keeps every character it was given
    pytest.param("{0, number, #.#}", (1.234,), " 1.2", id="pattern_keeps_leading_space"),
    pytest.param("{0,number,#.# }", (1.234,), "1.2 ", id="pattern_keeps_trailing_space"),
    pytest.param("{0, number, #.# }", (1.234,), " 1.2 ", id="pattern_keeps_both_spaces"),
    pytest.param("{0} != {0, number, #.#}", (1.34,), "1.34 !=  1.3",
                 id="spaced_pattern_after_plain_placeholder"),
    pytest.param("{0,number,#.#}", (1.34,), "1.3", id="plain_pattern"),
    # ... including its own quoted literals
    pytest.param("{0,number,'#'.##}", (1.234,), "#1.23", id="pattern_quoted_literal"),
])
def __test_format_style_segment__(fmt: str, args: tuple, expected: str):
    """str.format trims a style keyword but not a number pattern"""
    assert str_format(fmt, *args) == expected


@pytest.mark.parametrize("fmt,args", [
    pytest.param("a{", (1,), id="unmatched_brace"),
    # The index segment reads "{0}"
    pytest.param("{{0}}", (1,), id="doubled_braces"),
    # The index segment reads "0 ", and is not trimmed
    pytest.param("{0 ,number,#.#}", (1.234,), id="space_after_index"),
])
def __test_format_rejects_malformed__(fmt: str, args: tuple):
    """str.format raises where TradingView raises"""
    with pytest.raises(ValueError):
        str_format(fmt, *args)
