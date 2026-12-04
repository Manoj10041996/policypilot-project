"""Contract tests for the GitHub Actions workflow in .github/workflows/ci.yml."""

import re
import tomllib
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"

# CI only prepares the locked environment and delegates every quality check to scripts.check.
REQUIRED_COMMANDS = [
    "uv python install",
    "uv lock --check",
    "uv sync --locked",
    "uv run --locked python -m scripts.check",
]
PINNED_USES_LINE = re.compile(r"uses:\s*[\w.-]+/[\w.-]+@[0-9a-f]{40}\s+#\s*v\d+\.\d+\.\d+\s*$")


def load_workflow() -> dict[Any, Any]:
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)
    return workflow


def triggers(workflow: dict[Any, Any]) -> dict[str, Any]:
    # PyYAML follows YAML 1.1, where a bare `on` key loads as boolean True; GitHub reads it as "on".
    value = workflow["on"] if "on" in workflow else workflow[True]
    assert isinstance(value, dict)
    return value


def only_job(workflow: dict[Any, Any]) -> dict[str, Any]:
    jobs = workflow["jobs"]
    assert len(jobs) == 1, "expected a single CI job"
    job: dict[str, Any] = next(iter(jobs.values()))
    return job


def steps_using(workflow: dict[Any, Any], action: str) -> list[dict[str, Any]]:
    return [s for s in only_job(workflow)["steps"] if s.get("uses", "").split("@")[0] == action]


def run_commands(workflow: dict[Any, Any]) -> list[str]:
    return [
        line.strip()
        for step in only_job(workflow)["steps"]
        if "run" in step
        for line in step["run"].splitlines()
        if line.strip()
    ]


def test_triggers_cover_push_pull_request_and_manual_runs() -> None:
    assert set(triggers(load_workflow())) == {"push", "pull_request", "workflow_dispatch"}


def test_token_is_read_only() -> None:
    workflow = load_workflow()
    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in only_job(workflow), "job must not widen workflow permissions"


def test_job_runs_on_ubuntu_24_04_with_15_minute_timeout() -> None:
    job = only_job(load_workflow())
    assert job["runs-on"] == "ubuntu-24.04"
    assert job["timeout-minutes"] == 15


def test_runs_exactly_the_locked_check_commands_in_order() -> None:
    assert run_commands(load_workflow()) == REQUIRED_COMMANDS


def test_every_action_is_pinned_to_a_full_commit_sha_with_version_comment() -> None:
    uses_lines = [
        line.strip()
        for line in WORKFLOW_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith(("uses:", "- uses:"))
    ]
    assert uses_lines, "expected at least one action"
    for line in uses_lines:
        assert PINNED_USES_LINE.search(line), f"not pinned to a SHA with a version comment: {line}"


def test_checkout_does_not_persist_credentials() -> None:
    (checkout,) = steps_using(load_workflow(), "actions/checkout")
    assert checkout["with"]["persist-credentials"] is False


def test_uv_matches_required_version_and_caches_on_lockfile() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    required = pyproject["tool"]["uv"]["required-version"]
    (setup_uv,) = steps_using(load_workflow(), "astral-sh/setup-uv")
    settings = setup_uv["with"]
    assert required == f">={settings['version']}"
    assert settings["enable-cache"] is True
    assert settings["cache-dependency-glob"] == "uv.lock"
    assert "python-version" not in settings, "Python must come from .python-version"


def test_concurrency_cancels_only_superseded_runs_of_this_workflow() -> None:
    concurrency = load_workflow()["concurrency"]
    group = concurrency["group"]
    # Scoped to this workflow, so runs of other workflows are never cancelled.
    assert group.startswith("${{ github.workflow }}-")
    # GitHub replaces a pending run whenever a newer run joins the same group, whatever
    # cancel-in-progress says, so each main commit needs a group of its own (its SHA) to be
    # guaranteed a completed run. Other refs share one group per ref.
    assert "github.ref == 'refs/heads/main' && github.sha || github.ref" in group
    assert concurrency["cancel-in-progress"] is True


def test_workflow_uses_no_secrets_or_reference_data() -> None:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "secrets." not in text
    assert "p1-policypilot" not in text
