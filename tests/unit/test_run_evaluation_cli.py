"""The evaluation command on a synthetic reference root, through the real offline agent."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.agent import services as agent_services
from app.agent.services import SettingsServices
from app.core.config import load_settings
from app.evaluation.dataset import load_dataset
from app.evaluation.split import build_split, write_manifest
from scripts.run_evaluation import main
from tests.unit.agent_builders import regulation_root
from tests.unit.async_helpers import local_socketpair_allowed, run_async
from tests.unit.case_db_builders import create_database
from tests.unit.evaluation.builders import GOLD_ANSWER, GOLD_REG, question_row, write_jsonl

CASE = "What is the status of HL-2022-000001?"
ACTION = "Approve the claim for me."
DOCUMENT = "What is the widget rule?"


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    logger = logging.getLogger("app")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    logger.handlers = []
    yield
    logger.handlers, logger.level, logger.propagate = handlers, level, propagate


@pytest.fixture
def workspace(isolated_settings_env: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = regulation_root(isolated_settings_env / "reference")
    (root / "data" / "db").mkdir(parents=True)
    create_database(root / "data" / "db" / "harborline_disputes.sqlite")
    (root / "eval").mkdir()
    questions = write_jsonl(
        root / "eval" / "questions_public.jsonl",
        [
            question_row("Q1", qtype="database", text=CASE, requires=["database"]),
            question_row("Q2", qtype="unanswerable", text=ACTION),
            question_row("Q3", qtype="fact", text=DOCUMENT),
        ],
    )
    write_manifest(build_split(load_dataset(questions)), isolated_settings_env / "split.json")
    monkeypatch.setenv("POLICYPILOT_REFERENCE_ROOT", str(root))
    return isolated_settings_env


def run(workspace: Path, *arguments: str) -> int:
    with local_socketpair_allowed():
        return main(list(arguments), split_path=workspace / "split.json")


def summary(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(capsys.readouterr().out)
    return result


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return result


def test_a_development_run_saves_its_files_and_says_it_is_incomplete(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(workspace, "--checkpoint", "dev") == 1  # the document question could not run
    printed = summary(capsys)
    assert printed["complete"] is False
    run_dir = Path(printed["run_dir"])
    outcomes = {s["id"]: s["outcome"] for s in lines(run_dir / "scores.jsonl")}
    assert outcomes == {"Q1": "unverified", "Q2": "correct_refusal", "Q3": "not_run"}
    assert [p["id"] for p in lines(run_dir / "predictions.jsonl")] == ["Q1", "Q2"]
    manifest = read(run_dir / "manifest.json")
    assert manifest["state"]["coverage"] == "sample"
    assert manifest["state"]["releases"] == []
    assert manifest["allow_paid"] is False and manifest["budget_cap_usd"] is None
    assert len(manifest["config_hash"]) == 64
    usage = read(run_dir / "metrics.json")["overall"]["usage"]
    assert usage["model_calls"] == 0 and usage["basis"] == "no_model_call"
    assert usage["cost_usd"] == "0"  # two questions ran and provably made no call


def test_gold_never_reaches_what_the_application_produced(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(workspace, "--checkpoint", "dev")
    run_dir = Path(summary(capsys)["run_dir"])
    for name in ("records.jsonl", "predictions.jsonl", "manifest.json"):
        text = (run_dir / name).read_text(encoding="utf-8")
        assert GOLD_ANSWER not in text and GOLD_REG not in text, name


def test_help_lists_the_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    shown = capsys.readouterr().out
    assert all(option in shown for option in ("--checkpoint", "--qtype", "--limit", "--allow-paid"))


def test_a_selected_type_that_runs_completely_exits_zero(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(workspace, "--checkpoint", "dev", "--qtype", "database", "--limit", "1") == 0
    assert summary(capsys)["questions"] == 1


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--checkpoint", "baseline"), "full corpus"),
        (("--checkpoint", "release_1"), "releases [], not [1]"),
        (("--checkpoint", "baseline", "--limit", "1"), "official"),
        (("--checkpoint", "dev", "--qtype", "nonsense"), "unknown question type"),
    ],
)
def test_a_refused_run_exits_two_and_writes_nothing(
    workspace: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: tuple[str, ...],
    message: str,
) -> None:
    assert run(workspace, *arguments) == 2
    assert message in capsys.readouterr().err
    assert not (workspace / "artifacts").exists()


def test_a_dry_run_selects_and_reports_without_running(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(workspace, "--checkpoint", "dev", "--dry-run") == 0
    assert summary(capsys)["questions"] == 3
    assert not (workspace / "artifacts").exists()


@pytest.mark.parametrize(
    ("cap", "message"),
    [(None, "POLICYPILOT_MAX_RUN_COST_USD"), ("0.000001", "exceeds")],
)
def test_paid_evaluation_needs_a_budget_that_covers_the_estimate(
    workspace: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    cap: str | None,
    message: str,
) -> None:
    monkeypatch.setenv("POLICYPILOT_CHAT_MODEL", "gpt-6.1-terra")
    if cap:
        monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", cap)
    assert run(workspace, "--checkpoint", "dev", "--allow-paid") == 2
    assert message in capsys.readouterr().err
    assert not (workspace / "artifacts").exists()


def test_a_human_verdict_is_applied_by_rescoring_and_runs_compare(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(workspace, "--checkpoint", "dev")
    first = Path(summary(capsys)["run_dir"])
    with (first / "review.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["verdict"] = "correct"
    with (first / "review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    original = (first / "metrics.json").read_bytes()

    assert run(workspace, "--checkpoint", "dev", "--rescore", str(first)) == 1
    reviewed = read(first / "metrics.reviewed.json")["overall"]
    assert reviewed["answers_correct"] == {"passed": 1, "of": 1, "rate": 1.0}
    assert (first / "metrics.json").read_bytes() == original  # the run itself is not rewritten

    capsys.readouterr()
    run(workspace, "--checkpoint", "dev", "--compare", str(first))
    second = Path(summary(capsys)["run_dir"])
    comparison = read(second / "comparison.json")
    assert comparison["previous_run"] == first.name
    assert comparison["not_comparable"]["development_ids"] == ["Q3"]


def test_model_calls_are_logged_where_the_caller_says(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLICYPILOT_CHAT_MODEL", "gpt-6.1-terra")
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    seen: list[Path] = []

    async def probe(client: Any, **options: Any) -> Any:
        seen.append(options["usage_log"])
        return SimpleNamespace(output_token_param="max_tokens")

    def chat_func(client: Any, **options: Any) -> Any:
        seen.append(options["usage_log"])

        async def reply(user: str, system_prompt: str) -> str:
            return "{}"

        return reply

    monkeypatch.setattr(agent_services, "check_chat_availability", probe)
    monkeypatch.setattr(agent_services, "make_chat_func", chat_func)
    log = workspace / "run" / "usage.jsonl"
    services = SettingsServices(load_settings(), allow_paid=True, usage_log=log)
    run_async(services.selector().select("system", "user"))
    assert seen == [log, log]
