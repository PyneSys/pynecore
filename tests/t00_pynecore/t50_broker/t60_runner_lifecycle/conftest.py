"""
Fixtures of the runner lifecycle tests
"""
import asyncio
import threading
from collections.abc import Iterator

import pytest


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
