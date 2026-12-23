"""
Fixtures of the runner lifecycle tests
"""
import asyncio
import threading
from collections.abc import Iterator

import pytest

from pynecore import lib


@pytest.fixture(autouse=True)
def _fresh_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """No script is bound to the lib before the runner binds its own.

    A real run starts in a new process. A script left bound by an earlier test
    of the same process would hide a step of the startup that needs one before
    the runner has bound it.
    """
    monkeypatch.setattr(lib, '_script', None)


@pytest.fixture
def broker_loop() -> Iterator[asyncio.AbstractEventLoop]:
    """A broker event loop on its own thread, as a live run has one."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5.0)
    loop.close()
