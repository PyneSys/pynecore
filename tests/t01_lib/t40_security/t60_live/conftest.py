"""
Fixtures of the live runner tests.
"""
import pytest

from pynecore.core import live_runner


@pytest.fixture(autouse=True)
def _short_live_wait_cap(monkeypatch):
    """Shrink the live loop's longest single wait from the production 2 s to 0.2 s.

    The loop notices a stop request only when its wait for the next socket update
    ends, so every stream teardown would otherwise spend up to the full cap. Every
    deadline, probe and watchdog of the loop already shortens the wait below the
    cap. The shrunk cap stays four times the loop's 0.05 s floor, so a test can still
    tell a watchdog spinning at the floor from the regular cadence.
    """
    monkeypatch.setattr(live_runner, "_LIVE_WAIT_CAP_S", 0.2)
