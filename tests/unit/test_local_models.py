"""Local models: pinned identities, no download, no network, no fallback."""

from typing import Any

import numpy as np
import pytest

from app.retrieval import local_models
from app.retrieval.local_models import (
    STELLA_DIM,
    STELLA_MODEL,
    STELLA_REVISION,
    StellaEmbedder,
    local_extraction_func,
    no_extraction,
    ollama_url,
    stella_embedding_func,
)
from app.retrieval.openai_models import CHAT_PRICES, EMBEDDING_PRICES, chat_cost, embedding_cost
from tests.unit.async_helpers import run_async


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], str | None]] = []

    def encode(self, texts: list[str], *, prompt_name: str | None = None, **_: Any) -> Any:
        self.calls.append((list(texts), prompt_name))
        return np.ones((len(texts), STELLA_DIM), dtype=np.float32)


def embedder() -> tuple[StellaEmbedder, FakeModel]:
    model = FakeModel()
    return StellaEmbedder(loader=lambda: model), model


def test_the_identity_names_the_pinned_revision() -> None:
    assert STELLA_REVISION.startswith("ffeb2b7") and STELLA_MODEL.endswith(STELLA_REVISION[:7])


def test_passages_use_no_prompt_and_a_query_uses_the_query_prompt() -> None:
    stella, model = embedder()
    assert stella.passages(["a", "b"]).shape == (2, STELLA_DIM)
    assert len(stella.query("how long?")) == STELLA_DIM
    assert model.calls == [(["a", "b"], None), (["how long?"], "s2p_query")]


def test_the_model_is_loaded_once_and_only_when_first_needed() -> None:
    loads: list[int] = []

    def loader() -> FakeModel:
        loads.append(1)
        return FakeModel()

    stella = StellaEmbedder(loader=loader)
    assert loads == []
    stella.passages(["a"])
    stella.query("b")
    assert loads == [1]


def test_the_lightrag_embedding_function_embeds_passages() -> None:
    stella, model = embedder()
    func = stella_embedding_func(stella)
    assert (func.embedding_dim, func.model_name) == (STELLA_DIM, STELLA_MODEL)
    assert run_async(func.func(["x"])).shape == (1, STELLA_DIM)
    assert model.calls == [(["x"], None)]


def test_local_models_are_priced_at_zero() -> None:
    assert embedding_cost(STELLA_MODEL, 10_000, prices=EMBEDDING_PRICES) == 0
    assert chat_cost(local_models.EXTRACTION_MODEL, 10_000, 3000, prices=CHAT_PRICES) == 0


def test_no_extraction_answers_without_calling_anything() -> None:
    assert run_async(no_extraction("prompt", system_prompt="s")) == "<|COMPLETE|>"


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434"])
def test_only_a_loopback_endpoint_is_accepted(url: str) -> None:
    assert ollama_url(url) == f"{url}/v1"


@pytest.mark.parametrize(
    "url", ["https://api.openai.com/v1", "http://10.0.0.5:11434", "http://127.0.0.1.evil.test", ""]
)
def test_a_remote_endpoint_is_refused(url: str) -> None:
    with pytest.raises(ValueError, match="loopback"):
        ollama_url(url)


def test_a_failed_local_call_is_reported_and_never_sent_elsewhere() -> None:
    class Down:
        def __init__(self) -> None:
            self.calls = 0

        class _Chat:
            def __init__(self, outer: "Down") -> None:
                self.completions = outer

        @property
        def chat(self) -> Any:
            return Down._Chat(self)

        async def create(self, **_: Any) -> Any:
            self.calls += 1
            raise ConnectionError("ollama is not running")

    client = Down()
    extract = local_extraction_func(client, timeout=1)
    with pytest.raises(local_models.LocalModelError, match="local extraction failed"):
        run_async(extract("text", system_prompt="s"))
    assert client.calls == 1


class Flaky:
    """A local server that fails a few times (it restarts after running out of GPU memory)."""

    def __init__(self, failures: int) -> None:
        self.failures, self.calls = failures, 0

    @property
    def chat(self) -> Any:
        outer = self

        class Completions:
            async def create(self, **_: Any) -> Any:
                outer.calls += 1
                if outer.calls <= outer.failures:
                    raise ConnectionError("server error")
                message = type("M", (), {"content": "<|COMPLETE|>"})()
                return type("R", (), {"choices": [type("C", (), {"message": message})()]})()

        return type("Chat", (), {"completions": Completions()})()


def test_a_passing_local_failure_is_retried_a_bounded_number_of_times() -> None:
    client = Flaky(failures=2)
    extract = local_extraction_func(client, timeout=1, retries=2, backoff=0)
    assert run_async(extract("text")) == "<|COMPLETE|>" and client.calls == 3

    down = Flaky(failures=99)
    with pytest.raises(local_models.LocalModelError):
        run_async(local_extraction_func(down, timeout=1, retries=2, backoff=0)("text"))
    assert down.calls == 3
