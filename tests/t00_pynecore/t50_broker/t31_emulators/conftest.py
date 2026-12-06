"""
Fixtures of the emulator tests
"""
from collections.abc import Iterator

import pytest

from ._one_way_harness import _Journal


@pytest.fixture(params=["store", "memory"])
def journal(request, tmp_path) -> Iterator[_Journal]:
    j = _Journal(request.param, tmp_path)
    yield j
    j.close()
