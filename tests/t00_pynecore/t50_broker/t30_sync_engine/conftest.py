"""
Fixtures of the order sync engine tests.

The autouse :func:`_stub_script` stubs ``lib._script.initial_capital`` so
:attr:`~BrokerPosition.equity` stays well-defined.
"""
from types import SimpleNamespace

import pytest

from pynecore import lib
from pynecore.lib import syminfo


@pytest.fixture(autouse=True)
def _stub_script():
    prev = lib._script
    lib._script = SimpleNamespace(initial_capital=1_000_000.0)
    try:
        yield
    finally:
        lib._script = prev


@pytest.fixture
def _live_strategy_calls():
    """Let the test call ``strategy.*`` against a broker position."""
    prev = (lib._lib_semaphore, lib._strategy_suppressed,
            getattr(lib, "bar_index", 0), syminfo.pricescale, syminfo.minmove,
            syminfo.mintick, getattr(syminfo, "_size_round_factor", None))
    lib._lib_semaphore = False
    lib._strategy_suppressed = False
    lib.bar_index = 5
    syminfo.pricescale = 1
    syminfo.minmove = 1
    syminfo.mintick = 1.0
    syminfo._size_round_factor = 1000
    try:
        yield
    finally:
        (lib._lib_semaphore, lib._strategy_suppressed, lib.bar_index,
         syminfo.pricescale, syminfo.minmove, syminfo.mintick,
         syminfo._size_round_factor) = prev
