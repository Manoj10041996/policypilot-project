"""The local passage selector: free, loopback only, same contract as the paid one."""

from pathlib import Path
from typing import Any

import pytest

import app.agent.services as services_module
from app.agent.services import SettingsServices
from app.core.config import Settings
from app.evaluation import runner
from app.retrieval.local_models import (
    SELECTOR_MODEL,
    LocalModelError,
    LocalSelector,
    ollama_url,
)
from app.retrieval.openai_models import CHAT_PRICES, chat_cost
from tests.unit.async_helpers import run_async

pytestmark = pytest.mark.usefixtures("isolated_settings_env")


class Obj:
    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)


class Client:
    def __init__(self, content: str | Exception = '{"span_ids": ["S1"]}') -> None:
        self.content = content
        self.requests: list[dict[str, Any]] = []
        self.chat = Obj(completions=Obj(create=self.create))

    async def create(self, **options: Any) -> Any:
        self.requests.append(options)
        if isinstance(self.content, Exception):
            raise self.content
        return Obj(choices=[Obj(message=Obj(content=self.content))])


def test_it_sends_the_same_two_messages_to_the_local_model_with_thinking_off() -> None:
    client = Client()
    assert run_async(LocalSelector(client, timeout=5).select("rules", "passages")) == (
        '{"span_ids": ["S1"]}'
    )
    (request,) = client.requests
    assert request["model"] == SELECTOR_MODEL and request["reasoning_effort"] == "none"
    assert [m["content"] for m in request["messages"]] == ["rules", "passages"]
    assert request["temperature"] == 0
    assert chat_cost(SELECTOR_MODEL, 9_000, 500, prices=CHAT_PRICES) == 0


def test_a_local_failure_is_an_error_and_never_becomes_a_paid_call() -> None:
    with pytest.raises(LocalModelError):
        run_async(LocalSelector(Client(ConnectionError("down")), timeout=5).select("a", "b"))


def test_a_prompt_that_would_not_fit_the_context_is_refused_not_truncated() -> None:
    client = Client()
    with pytest.raises(LocalModelError, match="too long"):
        run_async(LocalSelector(client, timeout=5).select("rules", "x" * 60_000))
    assert client.requests == []


def test_the_local_selector_needs_no_paid_permission_and_no_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    services = SettingsServices(Settings(_env_file=None, POLICYPILOT_SELECTOR="local"))
    assert isinstance(services.selector(), LocalSelector)
    assert services.selector() is services.selector()
    assert services_module.LocalSelector is LocalSelector


def test_a_local_run_has_no_cost_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        _env_file=None, POLICYPILOT_SELECTOR="local", POLICYPILOT_DOCUMENT_INDEX="corpuslocal"
    )
    monkeypatch.setattr(
        runner, "select_index", lambda s: Obj(embedding_model="stella_en_400M_v5-ffeb2b7")
    )
    assert runner.estimate_ceiling(settings, 117) == 0


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://host.docker.internal:11434"])
def test_the_host_of_a_container_counts_as_this_machine(url: str) -> None:
    assert ollama_url(url) == f"{url}/v1"
