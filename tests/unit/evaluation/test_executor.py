from decimal import Decimal

import numpy as np
import pytest

from app.evaluation.embedding.budget import BudgetExceededError, BudgetGuard
from app.evaluation.embedding.cache import EmbeddingCache, native_identity
from app.evaluation.embedding.client import (
    EgressLedger,
    EgressText,
    EmbeddingError,
    EmbeddingFailedError,
    EmbeddingRequest,
    EmbeddingResponse,
)
from app.evaluation.embedding.executor import embed_texts
from app.evaluation.embedding.fake import FakeEmbeddingClient

MODEL = "text-embedding-3-small"
DIMS = {MODEL: 8}


def _texts(n: int, kind: str = "chunk") -> list[EgressText]:
    return [EgressText(kind, f"passage number {i} about widgets and gaskets") for i in range(n)]  # type: ignore[arg-type]


def _run(tmp_path, texts, client, *, cap="1.00", batch_size=100, retries=2, ledger=None):  # type: ignore[no-untyped-def]
    cache = EmbeddingCache(tmp_path / "cache")
    guard = BudgetGuard(Decimal(cap), max_retries=retries)
    ledger = ledger or EgressLedger()
    result = embed_texts(
        texts,
        identity=native_identity("openai", MODEL, 8),
        client=client,
        cache=cache,
        guard=guard,
        ledger=ledger,
        batch_size=batch_size,
        sleep=lambda seconds: None,
    )
    return result, cache, guard, ledger


def test_texts_are_split_into_batches_and_identical_texts_are_embedded_once(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS)
    texts = _texts(250) + _texts(3)  # three exact repeats
    result, _, _, _ = _run(tmp_path, texts, client, batch_size=100)
    assert [len(r.inputs) for r in client.requests] == [100, 100, 50]
    assert len(result.vectors) == 250
    assert all(r.model == MODEL and r.dimensions is None for r in client.requests)


def test_vectors_come_back_in_a_lookup_by_text(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS)
    texts = _texts(5)
    result, _, _, _ = _run(tmp_path, texts, client)
    for text in texts:
        assert result.vector(text.text).shape == (8,)
        assert np.linalg.norm(result.vector(text.text)) == pytest.approx(1.0, abs=1e-6)


def test_a_second_run_is_served_entirely_from_the_cache(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS)
    texts = _texts(30)
    first, _, first_guard, _ = _run(tmp_path, texts, client)
    calls = len(client.requests)
    second, _, second_guard, _ = _run(tmp_path, texts, client)
    assert len(client.requests) == calls  # no new request
    assert second.cache_hits == 30 and second.api_texts == 0
    assert second_guard.spent == 0 and first_guard.spent > 0
    assert np.allclose(first.vector(texts[0].text), second.vector(texts[0].text), atol=1e-6)


def test_only_cache_misses_are_sent(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS)
    _run(tmp_path, _texts(10), client)
    client.requests.clear()
    result, _, _, _ = _run(tmp_path, _texts(14), client)
    assert [len(r.inputs) for r in client.requests] == [4]
    assert result.cache_hits == 10 and result.api_texts == 4


def test_spend_follows_the_usage_the_provider_reports(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS, token_multiplier=2.0)  # provider reports twice the estimate
    texts = _texts(10)
    result, _, guard, _ = _run(tmp_path, texts, client)
    assert result.tokens == 2 * sum((len(t.text) + 3) // 4 for t in texts)
    assert guard.spent == Decimal(result.tokens) * Decimal("0.02") / Decimal(1_000_000)


def test_transient_failures_are_retried_and_every_attempt_is_charged(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS, fail_calls={0, 1})
    texts = _texts(10)
    result, _, guard, _ = _run(tmp_path, texts, client, retries=2)
    assert len(client.requests) == 3 and guard.attempts == 3
    estimate = sum((len(t.text) + 3) // 4 for t in texts)
    # two failed attempts stay charged at their estimate, the success at the reported usage
    assert guard.spent == Decimal(2 * estimate + result.tokens) * Decimal("0.02") / Decimal(
        1_000_000
    )


def test_retries_are_bounded(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS, fail_calls=set(range(100)))
    with pytest.raises(EmbeddingFailedError, match="after 3 attempts"):
        _run(tmp_path, _texts(5), client, retries=2)
    assert len(client.requests) == 3  # one attempt plus two retries, then stop


def test_each_batch_gets_its_own_retry_allowance(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS, fail_calls={0, 2})  # first attempt of batch 1 and of batch 2
    _, _, guard, _ = _run(tmp_path, _texts(150), client, batch_size=100, retries=1)
    assert len(client.requests) == 4 and guard.attempts == 4


def test_the_budget_stops_the_run_before_the_next_request(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS)
    texts = _texts(300)
    two_batches = sum((len(t.text) + 3) // 4 for t in texts[:200])
    cap = Decimal(two_batches) * Decimal("0.02") / Decimal(1_000_000)  # exactly two batches
    with pytest.raises(BudgetExceededError):
        _run(tmp_path, texts, client, cap=str(cap), batch_size=100)
    assert len(client.requests) == 2  # the third was never sent


def test_a_zero_dollar_budget_sends_nothing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS)
    with pytest.raises(BudgetExceededError):
        _run(tmp_path, _texts(5), client, cap="0.0000000001")
    assert client.requests == []


def test_malformed_provider_responses_are_rejected_and_not_cached(tmp_path) -> None:  # type: ignore[no-untyped-def]
    class Short:
        is_fake = True

        def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
            return EmbeddingResponse(model=request.model, vectors=np.ones((1, 8)), total_tokens=5)

    with pytest.raises(EmbeddingError, match="count"):
        _run(tmp_path, _texts(3), Short())
    assert not list((tmp_path / "cache").rglob("*.npy"))

    class WrongModel(FakeEmbeddingClient):
        def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
            good = super().embed(request)
            return EmbeddingResponse(
                model="other", vectors=good.vectors, total_tokens=good.total_tokens
            )

    with pytest.raises(EmbeddingError, match="model"):
        _run(tmp_path, _texts(3), WrongModel(DIMS))

    class WrongDims(FakeEmbeddingClient):
        def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
            good = super().embed(request)
            return EmbeddingResponse(
                model=request.model, vectors=good.vectors[:, :4], total_tokens=1
            )

    with pytest.raises(EmbeddingError, match="dimension"):
        _run(tmp_path, _texts(3), WrongDims(DIMS))


def test_the_ledger_records_categories_and_counts_never_content(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeEmbeddingClient(DIMS)
    ledger = EgressLedger()
    _run(tmp_path, _texts(7), client, ledger=ledger)
    _run(tmp_path, [EgressText("question", "a question about widgets")], client, ledger=ledger)
    summary = ledger.summary()
    assert summary["texts_sent"] == {"chunk": 7, "question": 1}
    assert summary["requests"] == 2
    assert "widgets" not in repr(summary)
