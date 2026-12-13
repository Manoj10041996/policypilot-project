"""Readiness of the server's local dependencies, and a model budget that survives restarts."""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx2
import pytest

from app.agent.services import SettingsServices
from app.api.factory import create_app
from app.core.config import Settings, load_settings
from tests.unit import release_builders
from tests.unit.async_helpers import run_async
from tests.unit.case_db_builders import create_database
from tests.unit.test_business_days import write_reference

pytestmark = pytest.mark.usefixtures("isolated_settings_env")


def get(app: Any, path: str) -> httpx2.Response:
    async def scenario() -> httpx2.Response:
        transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx2.AsyncClient(transport=transport, base_url="http://app") as client:
            return await client.get(path)

    response: httpx2.Response = run_async(scenario())
    return response


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A reference root with a case database and calendar, and a catalog."""
    monkeypatch.chdir(tmp_path)
    catalog = release_builders.build_baseline(tmp_path)
    root = tmp_path / "reference"
    write_reference(root)
    (root / "data" / "db").mkdir(parents=True)
    create_database(root / "data" / "db" / "harborline_disputes.sqlite")
    monkeypatch.setenv("POLICYPILOT_REFERENCE_ROOT", str(root))
    monkeypatch.setenv("POLICYPILOT_CATALOG_PATH", str(catalog))
    return tmp_path


def settings() -> Settings:
    return load_settings(env_file=None)


def test_a_server_with_its_local_data_is_ready_without_keys_or_stores(world: Path) -> None:
    response = get(create_app(settings()), "/health/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "components": {
            "case_database": "ok",
            "calendar": "ok",
            "catalog": "ok",
            "document_index": "unavailable",  # reported, not required
            "graph_store": "not_configured",
        },
    }


@pytest.mark.parametrize(
    ("component", "setting"),
    [("catalog", "POLICYPILOT_CATALOG_PATH"), ("case_database", "POLICYPILOT_REFERENCE_ROOT")],
)
def test_a_missing_requirement_makes_it_not_ready_without_saying_where(
    world: Path, monkeypatch: pytest.MonkeyPatch, component: str, setting: str
) -> None:
    monkeypatch.setenv(setting, str(world / "SECRET-LOCATION"))
    response = get(create_app(settings()), "/health/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready" and body["components"][component] == "unavailable"
    assert "SECRET-LOCATION" not in response.text


def test_readiness_creates_nothing(world: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLICYPILOT_CATALOG_PATH", str(world / "absent.sqlite"))
    app = create_app(settings())
    get(app, "/health/ready")
    assert not (world / "absent.sqlite").exists() and app.state.services is None


# --- the server's budget -------------------------------------------------------------------


@pytest.fixture
def paid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1")


def ledger(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"estimated_cost": "0.9", "actual_cost": "0.9"}) + "\n", encoding="utf-8"
    )
    return path


def test_a_persistent_budget_counts_what_earlier_processes_spent(
    paid: None, tmp_path: Path
) -> None:
    log = ledger(tmp_path / "usage.jsonl")
    persistent = SettingsServices(settings(), allow_paid=True, usage_log=log, persist_budget=True)
    assert persistent._paid()[1].spent == Decimal("0.9")
    one_run = SettingsServices(settings(), allow_paid=True, usage_log=log)
    assert one_run._paid()[1].spent == Decimal("0")


def test_the_api_keeps_its_own_ledger_and_a_persistent_budget(world: Path) -> None:
    app = create_app(settings())
    get(app, "/health")
    from app.api.ask import _services

    services = _services(app)
    assert isinstance(services, SettingsServices)
    assert services._persist_budget is True
    assert services._usage_log == Path("artifacts/api/usage.jsonl")
