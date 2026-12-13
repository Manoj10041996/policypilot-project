"""POST /ask: the CLI's agent path over HTTP, with a safe error contract.

Driven in-process through ``httpx2.ASGITransport``, so it runs on Windows as well: only event-loop
creation touches a socket (see ``tests/unit/async_helpers.py``).
"""

import io
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest

from app.agent.runtime import answer_question
from app.api.factory import create_app
from app.core.config import Settings, load_settings
from app.core.structured_logging import configure_logging
from app.retrieval.openai_models import BudgetExceededError
from app.schemas.query import AskRequest
from tests.unit.agent_builders import FixtureServices, regulation_root
from tests.unit.async_helpers import run_async
from tests.unit.case_db_builders import create_database

pytestmark = pytest.mark.usefixtures("isolated_settings_env")

CASE = "What is the status of HL-2022-000001?"
REGULATION = "What does 12 CFR 1005.11 say about written confirmation?"
SECRET = "SENSITIVE-DETAIL-0000"


def call(app: Any, method: str, path: str, **options: Any) -> httpx2.Response:
    async def scenario() -> httpx2.Response:
        transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx2.AsyncClient(transport=transport, base_url="http://app") as client:
            return await client.request(method, path, **options)

    response: httpx2.Response = run_async(scenario())
    return response


def ask(app: Any, body: Any) -> httpx2.Response:
    return call(app, "POST", "/ask", json=body)


@pytest.fixture
def settings(isolated_settings_env: Path) -> Settings:
    return load_settings(env_file=None)


@pytest.fixture
def local(tmp_path: Path, settings: Settings) -> Any:
    services = FixtureServices(tmp_path)
    return create_app(settings, services=services)


@pytest.fixture
def reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A synthetic reference root for the real ``SettingsServices``."""
    root = regulation_root(tmp_path / "reference")
    (root / "data" / "db").mkdir(parents=True)
    create_database(root / "data" / "db" / "harborline_disputes.sqlite")
    monkeypatch.setenv("POLICYPILOT_REFERENCE_ROOT", str(root))
    yield root


def test_a_case_question_is_answered_exactly_as_the_cli_path_answers_it(
    tmp_path: Path, settings: Settings
) -> None:
    services = FixtureServices(tmp_path)
    response = ask(create_app(settings, services=services), {"question": CASE})
    direct = run_async(answer_question(AskRequest(question=CASE), services, today=date.today()))
    assert response.status_code == 200
    assert response.json() == direct.model_dump(mode="json")
    assert response.json()["as_of_source"] == "case_notice_date"
    assert response.headers["X-Request-ID"]


def test_the_requested_date_is_honoured(local: Any) -> None:
    body = ask(local, {"question": CASE, "as_of": "2022-05-01"}).json()
    assert (body["as_of"], body["as_of_source"]) == ("2022-05-01", "explicit")


def test_a_refusal_is_a_successful_response_that_says_so(local: Any) -> None:
    response = ask(local, {"question": "Approve the claim for me."})
    assert response.status_code == 200
    assert (response.json()["refused"], response.json()["refusal_reason"]) == (
        True,
        "out_of_scope",
    )


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({}, "question"),
        ({"question": "   "}, "question"),
        ({"question": "q" * 4001}, "question"),
        ({"question": SECRET, "as_of": "01/02/2024"}, "as_of"),
        ({"question": SECRET, "case_id": "123"}, "case_id"),
        ({"question": SECRET, "allow_paid": True}, "allow_paid"),  # never the client's choice
    ],
    ids=["missing", "blank", "too-long", "date", "case-id", "unknown-field"],
)
def test_an_invalid_request_names_the_field_and_never_repeats_the_input(
    local: Any, body: dict[str, Any], field: str
) -> None:
    response = ask(local, body)
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert field in response.json()["fields"]
    assert SECRET not in response.text and "q" * 50 not in response.text


def test_a_body_that_is_not_json_is_refused_the_same_way(local: Any) -> None:
    response = call(
        local,
        "POST",
        "/ask",
        content=f"{{{SECRET}",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422 and SECRET not in response.text


def test_paid_calls_are_off_unless_the_server_enables_them(
    reference: Path, settings: Settings
) -> None:
    app = create_app(load_settings(env_file=None))
    response = ask(app, {"question": REGULATION, "as_of": "2022-01-01"})
    assert response.status_code == 503
    assert response.json()["error"] == "paid_calls_disabled"
    # a question that needs no model still works on the same server
    assert ask(app, {"question": CASE}).status_code == 200


def test_enabled_paid_calls_still_need_a_budget(
    reference: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLICYPILOT_API_ALLOW_PAID", "true")
    response = ask(
        create_app(load_settings(env_file=None)),
        {"question": REGULATION, "as_of": "2022-01-01"},
    )
    assert response.status_code == 503
    assert response.json()["error"] == "not_configured"
    assert "POLICYPILOT_MAX_RUN_COST_USD" in response.json()["detail"]


def test_one_set_of_services_and_so_one_budget_serves_the_whole_process(
    reference: Path,
) -> None:
    app = create_app(load_settings(env_file=None))
    assert app.state.services is None  # nothing is created until a question arrives
    assert call(app, "GET", "/health").status_code == 200 and app.state.services is None
    ask(app, {"question": CASE})
    first = app.state.services
    ask(app, {"question": CASE})
    assert app.state.services is first is not None


class Failing(FixtureServices):
    def __init__(self, tmp_path: Path, error: Exception) -> None:
        super().__init__(tmp_path)
        self.error = error

    async def document_evidence(self, question: str, as_of: date) -> Any:
        raise self.error


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (BudgetExceededError(f"spent {SECRET}"), 503, "budget_exhausted"),
        (RuntimeError(SECRET), 500, "internal_error"),
    ],
)
def test_a_failure_is_reported_without_its_detail(
    tmp_path: Path, settings: Settings, error: Exception, status: int, code: str
) -> None:
    app = create_app(settings, services=Failing(tmp_path, error))
    log = io.StringIO()
    configure_logging(settings.log_level, stream=log)
    response = ask(app, {"question": "What is the widget rule?"})
    assert (response.status_code, response.json()["error"]) == (status, code)
    assert SECRET not in response.text and SECRET not in log.getvalue()
    assert "widget" not in log.getvalue()  # the question is never logged
    if status == 500:
        logged = [json.loads(line) for line in log.getvalue().splitlines()]
        assert [r["error_type"] for r in logged if r["event"] == "ask.failed"] == ["RuntimeError"]


def test_the_contract_is_published(local: Any) -> None:
    schema = json.loads(call(local, "GET", "/openapi.json").text)
    post = schema["paths"]["/ask"]["post"]
    assert {"200", "422", "500", "503"} <= set(post["responses"])
    assert "AnswerResponse" in json.dumps(post["responses"]["200"])
    assert "ErrorResponse" in json.dumps(post["responses"]["503"])
