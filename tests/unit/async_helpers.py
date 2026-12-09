"""Run coroutines in offline tests without weakening the network guard (Task 16/17).

asyncio's Windows event loop connects a local socket pair to itself. That is not network traffic, so
only loop creation may use the real ``connect``, and only for loopback addresses. The guard in
``tests/conftest.py`` captured here at import time (before it patches sockets for a test) stays in
force for every other call.
"""

import asyncio
import socket
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
from typing import Any

_REAL_SOCKET_CONNECT = socket.socket.connect
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


@contextmanager
def local_socketpair_allowed() -> Iterator[None]:
    guarded = socket.socket.connect

    def loopback_only(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) else address
        if host not in LOOPBACK_HOSTS:
            return guarded(self, address)  # still the offline guard: raises
        return _REAL_SOCKET_CONNECT(self, address)

    socket.socket.connect = loopback_only  # type: ignore[method-assign]
    try:
        yield
    finally:
        socket.socket.connect = guarded  # type: ignore[method-assign]


def run_async(coroutine: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine on a fresh event loop under the offline guard."""
    with local_socketpair_allowed():
        loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coroutine)
    finally:
        loop.close()
