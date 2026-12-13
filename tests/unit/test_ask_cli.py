"""The ask command, and the gates that keep it from spending money by accident (Phase 6)."""

import json
import logging
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest

from app.agent.index import IndexSelection
from app.agent.services import ModelAccessError, SettingsServices
from app.core.config import BudgetNotConfiguredError, load_settings
from app.generation.rule_quotes import LONGER_PERIOD_WORDING, NEW_ACCOUNT_WORDING, RULE_WORDING
from app.tools.verified_rules import REQUIRED_PHRASES
from scripts.ask import main
from tests.unit.agent_builders import regulation_root
from tests.unit.async_helpers import local_socketpair_allowed, run_async
from tests.unit.case_db_builders import create_database

REGULATION_QUESTION = "What does 12 CFR 1005.11 say about written confirmation?"


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    """``main`` configures the app logger on a captured stream that closes after the test."""
    logger = logging.getLogger("app")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    logger.handlers = []
    yield
    logger.handlers, logger.level, logger.propagate = handlers, level, propagate


@pytest.fixture
def reference(isolated_settings_env: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = regulation_root(isolated_settings_env / "reference")
    (root / "data" / "db").mkdir(parents=True)
    create_database(root / "data" / "db" / "harborline_disputes.sqlite")
    monkeypatch.setenv("POLICYPILOT_REFERENCE_ROOT", str(root))
    return root


def run(*arguments: str) -> int:
    with local_socketpair_allowed():
        return main(list(arguments))


def test_a_case_question_prints_the_structured_response(
    reference: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("--question", "What is the status of HL-2022-000001?") == 0
    response = json.loads(capsys.readouterr().out)
    assert response["refused"] is False
    assert response["as_of_source"] == "case_notice_date"
    assert response["tool_evidence"][0]["tool"] == "case_database"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--question", REGULATION_QUESTION, "--as-of", "2022-01-01"), "--allow-paid"),
        (
            ("--question", REGULATION_QUESTION, "--as-of", "2022-01-01", "--allow-paid"),
            "POLICYPILOT_MAX_RUN_COST_USD",
        ),
        (("--question", "What is the provisional credit target?"), "scripts.build_catalog"),
        (("--question", "Anything?", "--as-of", "2022-13-01"), "as_of"),
    ],
)
def test_refused_commands_exit_2_and_say_why(
    reference: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: tuple[str, ...],
    message: str,
) -> None:
    assert run(*arguments) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err


def test_no_paid_or_live_object_is_built_without_permission(
    reference: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1")
    monkeypatch.setenv("POLICYPILOT_CHAT_MODEL", "gpt-6.1-terra")
    services = SettingsServices(load_settings(None))
    with pytest.raises(ModelAccessError):
        services.selector()
    paid_sample = IndexSelection("task19samplev2", (), "the sample", Path("manifest.json"))
    monkeypatch.setattr(services, "_index", lambda: (None, [], paid_sample))
    with pytest.raises(ModelAccessError):
        run_async(services.document_evidence("question", date(2024, 1, 1)))


def test_paid_calls_need_a_budget_even_when_allowed(reference: Path) -> None:
    with pytest.raises(BudgetNotConfiguredError):
        SettingsServices(load_settings(None), allow_paid=True).selector()


def test_every_quoted_rule_wording_is_wording_the_rule_check_requires() -> None:
    for regulation, section in (("reg-e", "1005.11"), ("reg-z", "1026.13")):
        required = " ".join(REQUIRED_PHRASES[(regulation, section)])
        assert all(phrase in required for phrase in RULE_WORDING[regulation].values())
    required = " ".join(REQUIRED_PHRASES[("reg-e", "1005.11")])
    assert NEW_ACCOUNT_WORDING in required and LONGER_PERIOD_WORDING in required


def test_help_runs(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    assert "--allow-paid" in capsys.readouterr().out
