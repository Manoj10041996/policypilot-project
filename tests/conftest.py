"""Shared pytest configuration.

Offline network guard: every test that is not marked ``live`` runs with Python-level socket
connections and DNS lookups disabled, so an accidental call to an external service fails loudly.

Limitations (it is a safety net, not a sandbox):
- It patches the Python ``socket`` module in the test process only; subprocesses started by a test
  are not guarded.
- Native code that opens sockets without going through Python's ``socket`` module (for example
  some C extensions, or asyncio's Windows Proactor ``ConnectEx`` path) is not intercepted.
- Loopback connections are blocked too; tests that need a local service (for example Neo4j in
  Docker) must be marked ``live`` or use a fake.
"""

import socket
from collections.abc import Iterator
from typing import NoReturn

import pytest

BLOCKED_SOCKET_FUNCTIONS = ("create_connection", "getaddrinfo")
BLOCKED_SOCKET_METHODS = ("connect", "connect_ex")


def _blocked(*args: object, **kwargs: object) -> NoReturn:
    raise RuntimeError(
        "network access is blocked in offline tests; mark the test @pytest.mark.live to allow it"
    )


@pytest.fixture(autouse=True)
def offline_network_guard(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    if request.node.get_closest_marker("live") is None:
        for name in BLOCKED_SOCKET_FUNCTIONS:
            monkeypatch.setattr(socket, name, _blocked)
        for name in BLOCKED_SOCKET_METHODS:
            monkeypatch.setattr(socket.socket, name, _blocked)
    yield
