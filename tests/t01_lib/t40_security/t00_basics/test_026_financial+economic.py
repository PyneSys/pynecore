"""``request.financial`` and ``request.economic`` without a data feed.

PyneCore has neither data source, so a request fails loudly unless the script asks for
``na`` with ``ignore_invalid_symbol``.
"""
from math import isnan

import pytest

from pynecore.lib import barmerge, request


@pytest.mark.parametrize(("operation", "args"), [
    pytest.param(request.financial, ("NASDAQ:AAPL", "TOTAL_REVENUE", "FQ"), id="financial"),
    pytest.param(request.economic, ("US", "GDP"), id="economic"),
])
def __test_ignore_invalid_symbol_decides_between_na_and_an_error__(operation, args):
    """The request is ``na`` with ``ignore_invalid_symbol``, by name or position, else an error."""
    assert isnan(operation(*args, ignore_invalid_symbol=True))
    assert isnan(operation(*args, barmerge.gaps_off, True))
    with pytest.raises(NotImplementedError):
        operation(*args)
    with pytest.raises(NotImplementedError):
        operation(*args, barmerge.gaps_off, False)
