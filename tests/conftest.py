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

import os
import socket
from collections.abc import Iterator
from pathlib import Path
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


@pytest.fixture
def isolated_settings_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Remove every PolicyPilot setting from the environment and work in an empty directory.

    Settings then see only what a test sets explicitly, and the default ``.env`` lookup resolves
    inside ``tmp_path``, so the developer's real ``.env`` is never read.
    """
    from app.core.config import (
        SETTING_NAMES,
    )  # imported lazily: the network guard needs no app code

    for name in list(os.environ):
        upper = name.upper()
        if upper.startswith("POLICYPILOT_") or upper in SETTING_NAMES:
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    return tmp_path
