"""The live smoke test's cleanup rules, offline (Task 17): scope, safety, retries, honesty."""

import asyncio
import textwrap
from types import SimpleNamespace
from typing import Any

import pytest

from tests.integration import pinecone_cleanup as cleanup_rules
from tests.unit.async_helpers import run_async

pytest_plugins = ["pytester"]


class StubIndex:
    def __init__(self, existing: set[str]) -> None:
        self.existing = set(existing)
        self.deleted: list[str] = []
        self.delete_failures: dict[str, int] = {}
        self.listing_fails = False
        self.swallow = False

    async def list_namespaces(self, *, prefix: str | None = None) -> Any:
        if self.listing_fails:
            raise RuntimeError("listing down")
        names = sorted(n for n in self.existing if prefix is None or n.startswith(prefix))
        yield SimpleNamespace(namespaces=[SimpleNamespace(name=n) for n in names])

    async def delete_namespace(self, *, name: str) -> None:
        self.deleted.append(name)
        if self.delete_failures.get(name, 0) > 0:
            self.delete_failures[name] -= 1
            raise RuntimeError("transient")
        if not self.swallow:
            self.existing.discard(name)


async def no_sleep(_: float) -> None:
    return None


def mine(workspace: str) -> set[str]:
    return {f"{workspace}.{n}" for n in cleanup_rules.LOGICAL_NAMESPACES}


def test_generated_workspaces_match_the_smoke_pattern() -> None:
    names = cleanup_rules.owned_namespaces([cleanup_rules.new_workspace()])
    assert len(names) == 3 and all(cleanup_rules.OWNED_NAME.fullmatch(n) for n in names)


@pytest.mark.parametrize("workspace", ["prod", "smoke", "smoke1234567", "smokeXYZ12345", "a.b"])
def test_workspaces_outside_the_pattern_are_refused(workspace: str) -> None:
    with pytest.raises(ValueError, match="smoke pattern"):
        cleanup_rules.owned_namespaces([workspace])


def test_cleanup_deletes_only_the_namespaces_this_test_owns() -> None:
    ours, other = "smokeaaaaaaaa", "smokebbbbbbbb"
    keep = {"production.chunks", "smoke.chunks", *mine(other)}
    index = StubIndex(mine(ours) | keep)
    leftovers = run_async(cleanup_rules.cleanup(index, [ours], sleep=no_sleep))
    assert leftovers == []
    assert set(index.deleted) == mine(ours)
    assert index.existing == keep, "everything else is untouched"


def test_cleanup_is_a_no_op_when_nothing_was_created() -> None:
    index = StubIndex({"production.chunks"})
    assert run_async(cleanup_rules.cleanup(index, ["smokecccccccc"], sleep=no_sleep)) == []
    assert index.deleted == []


def test_cleanup_retries_transient_failures() -> None:
    ours = "smokedddddddd"
    index = StubIndex(mine(ours))
    index.delete_failures[f"{ours}.chunks"] = 2
    assert run_async(cleanup_rules.cleanup(index, [ours], attempts=3, sleep=no_sleep)) == []
    assert index.existing == set()


def test_cleanup_reports_what_it_could_not_remove_instead_of_claiming_success() -> None:
    ours = "smokeeeeeeeee"
    index = StubIndex(mine(ours))
    index.swallow = True  # the delete "succeeds" but the namespace is still listed
    leftovers = run_async(cleanup_rules.cleanup(index, [ours], attempts=2, sleep=no_sleep))
    assert leftovers == sorted(mine(ours))


def test_cleanup_still_deletes_when_listing_fails_and_then_cannot_verify() -> None:
    ours = "smokeffffffff"
    index = StubIndex(mine(ours))
    index.listing_fails = True
    leftovers = run_async(cleanup_rules.cleanup(index, [ours], attempts=1, sleep=no_sleep))
    assert set(index.deleted) == mine(ours)
    assert leftovers == sorted(mine(ours)), "unverifiable cleanup is reported, never assumed"


def test_the_test_refuses_to_start_if_a_generated_name_already_exists() -> None:
    ours = "smoke00000000"
    index = StubIndex({f"{ours}.chunks"})
    with pytest.raises(RuntimeError, match="already exist"):
        run_async(cleanup_rules.require_unused(index, [ours]))
    assert index.deleted == []


def test_a_module_fixture_cleans_up_even_when_a_test_fails(pytester: pytest.Pytester) -> None:
    """The live fixture is `try: yield / finally: cleanup`; pytest runs it after test failures."""
    pytester.makepyfile(
        textwrap.dedent(
            """
            import pytest
            ran = []

            @pytest.fixture(scope="module")
            def workspaces():
                try:
                    yield "smoke12345678"
                finally:
                    ran.append("cleanup")

            def test_fails(workspaces):
                assert False, "simulated assertion failure"

            def test_errors_in_api_call(workspaces):
                raise RuntimeError("simulated API failure")

            def test_zz_cleanup_ran_only_after_the_module():
                assert ran == []  # still running: the module-scoped cleanup has not happened yet
            """
        )
    )
    pytester.makeconftest(
        textwrap.dedent(
            """
            def pytest_sessionfinish(session):
                import sys
                mod = sys.modules.get("test_a_module_fixture_cleans_up_even_when_a_test_fails")
                if mod is not None:
                    print("CLEANUP_RAN", mod.ran)
            """
        )
    )
    result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "-s")
    result.assert_outcomes(passed=1, failed=2)
    assert "CLEANUP_RAN ['cleanup']" in result.stdout.str()


def test_run_async_available() -> None:
    assert asyncio.iscoroutinefunction(cleanup_rules.cleanup)
