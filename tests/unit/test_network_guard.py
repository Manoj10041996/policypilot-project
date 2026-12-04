"""The offline network guard in tests/conftest.py blocks sockets unless a test is marked live."""

import socket
from collections.abc import Callable
from pathlib import Path

import pytest

CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"


@pytest.mark.parametrize(
    "attempt",
    [
        # Loopback-only targets: even if the guard regressed, these tests never leave the machine.
        lambda: socket.create_connection(("127.0.0.1", 9), timeout=1),
        lambda: socket.getaddrinfo("127.0.0.1", 9),
        lambda: socket.socket().connect(("127.0.0.1", 9)),
        lambda: socket.socket().connect_ex(("127.0.0.1", 9)),
    ],
    ids=["create_connection", "getaddrinfo", "connect", "connect_ex"],
)
def test_guard_blocks_network_in_offline_tests(attempt: Callable[[], object]) -> None:
    with pytest.raises(RuntimeError, match="network access is blocked"):
        attempt()


def test_live_tests_are_exempt_and_offline_tests_are_guarded(pytester: pytest.Pytester) -> None:
    # Run the real conftest in a separate pytest process so this session's guard cannot interfere.
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makeini("[pytest]\nmarkers =\n    live: network allowed\n")
    pytester.makepyfile(
        """
        import socket
        import pytest

        ORIGINAL_GETADDRINFO = socket.getaddrinfo

        def test_offline_is_guarded():
            assert socket.getaddrinfo is not ORIGINAL_GETADDRINFO

        @pytest.mark.live
        def test_live_is_not_guarded():
            assert socket.getaddrinfo is ORIGINAL_GETADDRINFO
        """
    )

    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")

    result.assert_outcomes(passed=2)
