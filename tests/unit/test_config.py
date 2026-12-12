"""Settings: defaults, dotenv and environment precedence, validation, unknown names and secrecy."""

from decimal import Decimal
from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import ValidationError

from app.core.config import (
    SETTING_NAMES,
    BudgetNotConfiguredError,
    ConfigurationError,
    Settings,
    load_settings,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
# Synthetic value shaped like a credential; never a real secret.
FAKE_SECRET = "FAKE-SECRET-VALUE-for-tests-only-0000"

pytestmark = pytest.mark.usefixtures("isolated_settings_env")


def write_dotenv(directory: Path, text: str, name: str = "test.env") -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_need_no_credentials_or_budget() -> None:
    settings = load_settings(env_file=None)

    assert settings.reference_root == Path("p1-policypilot")
    assert settings.ocr_transcript_dir == Path("artifacts/ocr")
    assert settings.ocr_reference_dir == Path("artifacts/ocr_reference")
    assert settings.catalog_path == Path("artifacts/catalog/catalog.sqlite")
    assert settings.openai_api_key is None
    assert settings.chat_model is None
    assert settings.embedding_model is None
    assert settings.pinecone_api_key is None
    assert settings.pinecone_index_name is None
    assert settings.pinecone_cloud is None
    assert settings.pinecone_region is None
    assert settings.neo4j_uri == "bolt://localhost:7687"
    assert settings.neo4j_username == "neo4j"
    assert settings.neo4j_password is None
    assert settings.neo4j_database == "neo4j"
    assert settings.lightrag_dir == Path("artifacts/lightrag")
    assert settings.lightrag_workspace == "policypilot"
    assert settings.case_db_max_rows == 100
    assert settings.case_db_timeout_seconds == 5
    assert settings.allow_live_regulation_apis is False
    assert settings.regulation_cache_dir == Path("artifacts/regulation_cache")
    assert settings.max_agent_steps == 8
    assert settings.max_retries == 2
    assert settings.request_timeout_seconds == 60
    assert settings.max_run_cost_usd is None
    assert settings.log_level == "INFO"


def test_env_example_lists_exactly_the_known_settings() -> None:
    names = {name.upper() for name in dotenv_values(REPO_ROOT / ".env.example")}
    assert names == SETTING_NAMES


def test_env_example_template_loads_with_documented_defaults() -> None:
    from_template = load_settings(env_file=REPO_ROOT / ".env.example")
    assert from_template == load_settings(env_file=None)


def test_default_dotenv_is_dot_env_in_working_directory(isolated_settings_env: Path) -> None:
    write_dotenv(isolated_settings_env, "POLICYPILOT_MAX_RETRIES=5\n", name=".env")
    assert load_settings().max_retries == 5


def test_environment_overrides_dotenv(
    isolated_settings_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv = write_dotenv(isolated_settings_env, "POLICYPILOT_MAX_AGENT_STEPS=3\n")
    monkeypatch.setenv("POLICYPILOT_MAX_AGENT_STEPS", "4")
    assert load_settings(env_file=dotenv).max_agent_steps == 4


def test_empty_values_count_as_unset(
    isolated_settings_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv = write_dotenv(
        isolated_settings_env, "POLICYPILOT_CHAT_MODEL=\nPOLICYPILOT_MAX_RUN_COST_USD=\n"
    )
    monkeypatch.setenv("OPENAI_API_KEY", "")
    settings = load_settings(env_file=dotenv)
    assert settings.chat_model is None
    assert settings.max_run_cost_usd is None
    assert settings.openai_api_key is None


def test_valid_values_are_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "POLICYPILOT_REFERENCE_ROOT": "some/other/root",
        "POLICYPILOT_CHAT_MODEL": "example-chat-model",
        "POLICYPILOT_EMBEDDING_MODEL": "example-embedding-model",
        "PINECONE_INDEX_NAME": "example-index",
        "PINECONE_CLOUD": "aws",
        "PINECONE_REGION": "us-east-1",
        "NEO4J_URI": "neo4j+s://graph.example.test:7687",
        "NEO4J_USERNAME": "reader",
        "NEO4J_DATABASE": "graph.store-2",
        "POLICYPILOT_LIGHTRAG_DIR": "some/lightrag",
        "POLICYPILOT_LIGHTRAG_WORKSPACE": "corpus_2026",
        "POLICYPILOT_MAX_AGENT_STEPS": "50",
        "POLICYPILOT_MAX_RETRIES": "0",
        "POLICYPILOT_REQUEST_TIMEOUT_SECONDS": "30.5",
        "POLICYPILOT_MAX_RUN_COST_USD": "12.50",
        "POLICYPILOT_LOG_LEVEL": "DEBUG",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    settings = load_settings(env_file=None)
    assert settings.reference_root == Path("some/other/root")
    assert settings.chat_model == "example-chat-model"
    assert settings.pinecone_cloud == "aws"
    assert settings.pinecone_region == "us-east-1"
    assert settings.neo4j_uri == "neo4j+s://graph.example.test:7687"
    assert settings.neo4j_database == "graph.store-2"
    assert settings.lightrag_dir == Path("some/lightrag")
    assert settings.lightrag_workspace == "corpus_2026"
    assert settings.max_agent_steps == 50
    assert settings.max_retries == 0
    assert settings.request_timeout_seconds == 30.5
    assert settings.max_run_cost_usd == Decimal("12.50")
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("POLICYPILOT_MAX_AGENT_STEPS", "0"),
        ("POLICYPILOT_MAX_AGENT_STEPS", "51"),
        ("POLICYPILOT_MAX_AGENT_STEPS", "8.5"),
        ("POLICYPILOT_MAX_AGENT_STEPS", "eight"),
        ("POLICYPILOT_MAX_RETRIES", "-1"),
        ("POLICYPILOT_MAX_RETRIES", "11"),
        ("POLICYPILOT_REQUEST_TIMEOUT_SECONDS", "0"),
        ("POLICYPILOT_REQUEST_TIMEOUT_SECONDS", "-5"),
        ("POLICYPILOT_REQUEST_TIMEOUT_SECONDS", "601"),
        ("POLICYPILOT_REQUEST_TIMEOUT_SECONDS", "nan"),
        ("POLICYPILOT_REQUEST_TIMEOUT_SECONDS", "inf"),
        ("POLICYPILOT_MAX_RUN_COST_USD", "0"),
        ("POLICYPILOT_MAX_RUN_COST_USD", "-1"),
        ("POLICYPILOT_MAX_RUN_COST_USD", "NaN"),
        ("POLICYPILOT_MAX_RUN_COST_USD", "Infinity"),
        ("POLICYPILOT_MAX_RUN_COST_USD", "-inf"),
        ("POLICYPILOT_MAX_RUN_COST_USD", "ten dollars"),
        ("NEO4J_URI", "http://localhost:7474"),
        ("NEO4J_URI", "localhost:7687"),
        ("NEO4J_URI", "bolt://"),
        ("NEO4J_DATABASE", "Neo4j"),
        ("NEO4J_DATABASE", "db"),
        ("NEO4J_DATABASE", "1graph"),
        ("NEO4J_DATABASE", "graph_store"),
        ("NEO4J_DATABASE", "two words"),
        ("POLICYPILOT_LIGHTRAG_WORKSPACE", "PPGraph"),
        ("POLICYPILOT_LIGHTRAG_WORKSPACE", "1corpus"),
        ("POLICYPILOT_LIGHTRAG_WORKSPACE", "a/b"),
        ("POLICYPILOT_LIGHTRAG_WORKSPACE", "has-dash"),
        ("POLICYPILOT_LOG_LEVEL", "VERBOSE"),
        ("POLICYPILOT_CHAT_MODEL", "two words"),
        ("PINECONE_INDEX_NAME", " padded "),
        ("PINECONE_CLOUD", "moon"),
        ("PINECONE_REGION", "two words"),
    ],
)
def test_invalid_values_are_rejected_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError, match=name):
        load_settings(env_file=None)


def test_unknown_policypilot_name_in_environment_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POLICYPILOT_MAX_AGENT_STEP", FAKE_SECRET)  # typo: missing S
    with pytest.raises(ConfigurationError, match="POLICYPILOT_MAX_AGENT_STEP") as caught:
        load_settings(env_file=None)
    assert FAKE_SECRET not in str(caught.value)


def test_unknown_policypilot_name_in_dotenv_is_rejected(isolated_settings_env: Path) -> None:
    dotenv = write_dotenv(isolated_settings_env, f"POLICYPILOT_LOGLEVEL={FAKE_SECRET}\n")
    with pytest.raises(ConfigurationError, match="POLICYPILOT_LOGLEVEL") as caught:
        load_settings(env_file=dotenv)
    assert FAKE_SECRET not in str(caught.value)


def test_unrelated_variables_are_ignored(
    isolated_settings_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UNRELATED_TOOL_SETTING", "1")
    dotenv = write_dotenv(isolated_settings_env, "ANOTHER_TOOL_SETTING=value\n")
    assert load_settings(env_file=dotenv) == load_settings(env_file=None)


def test_secret_values_are_never_displayed(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "PINECONE_API_KEY", "NEO4J_PASSWORD"):
        monkeypatch.setenv(name, FAKE_SECRET)
    settings = load_settings(env_file=None)

    for rendered in (repr(settings), str(settings), settings.model_dump_json()):
        assert FAKE_SECRET not in rendered
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == FAKE_SECRET


def test_validation_errors_never_echo_input_values(monkeypatch: pytest.MonkeyPatch) -> None:
    # A secret pasted into the wrong variable must not be echoed back in the error.
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", FAKE_SECRET)
    with pytest.raises(ConfigurationError) as caught:
        load_settings(env_file=None)
    assert "POLICYPILOT_MAX_RUN_COST_USD" in str(caught.value)
    assert FAKE_SECRET not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__

    # Constructing Settings directly also hides the input.
    with pytest.raises(ValidationError) as raw:
        Settings(_env_file=None)
    assert FAKE_SECRET not in str(raw.value)


def test_paid_runs_require_an_explicit_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(BudgetNotConfiguredError, match="POLICYPILOT_MAX_RUN_COST_USD"):
        load_settings(env_file=None).require_run_budget()

    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "2.75")
    assert load_settings(env_file=None).require_run_budget() == Decimal("2.75")


def test_settings_are_immutable() -> None:
    settings = load_settings(env_file=None)
    with pytest.raises(ValidationError):
        settings.max_retries = 3  # type: ignore[misc]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("POLICYPILOT_CASE_DB_MAX_ROWS", "0"),
        ("POLICYPILOT_CASE_DB_MAX_ROWS", "1001"),
        ("POLICYPILOT_CASE_DB_TIMEOUT_SECONDS", "0"),
        ("POLICYPILOT_CASE_DB_TIMEOUT_SECONDS", "61"),
        ("POLICYPILOT_CASE_DB_TIMEOUT_SECONDS", "nan"),
    ],
)
def test_case_database_limits_are_validated(
    isolated_settings_env: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError) as excinfo:
        load_settings()
    assert name.lower() in str(excinfo.value).lower() or "case_db" in str(excinfo.value)
