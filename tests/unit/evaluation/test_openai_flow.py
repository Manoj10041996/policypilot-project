"""The executor, budget guard, ledger and cache around the real client with mocked transport."""

import json
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest

from app.evaluation.embedding.budget import BudgetGuard, Calibration, CalibrationError
from app.evaluation.embedding.cache import EmbeddingCache, native_identity
from app.evaluation.embedding.client import (
    EgressLedger,
    EgressText,
    EmbeddingFailedError,
    InvalidResponseError,
    RetryDeferredError,
)
from app.evaluation.embedding.executor import embed_texts
from app.evaluation.embedding.spend import SpendLedger
from tests.unit.evaluation.openai_mock import MockOpenAI, body, error_response

MODEL = "text-embedding-3-small"
PRICES = {MODEL: Decimal("1000000")}  # one dollar per token
EXPERIMENT = "a" * 64


def _texts(n: int) -> list[EgressText]:
    return [EgressText("chunk", f"passage number {i} of the corpus") for i in range(n)]


def _run(
    tmp_path: Path,
    mock: MockOpenAI,
    texts: list[EgressText],
    *,
    retries: int = 2,
    cap: str = "1000000",
    sleeps=None,
    **kw,
):  # type: ignore[no-untyped-def]
    ledger = SpendLedger.create(tmp_path / "exp", EXPERIMENT)
    guard = BudgetGuard(Decimal(cap), prices=PRICES, max_retries=retries, ledger=ledger)
    try:
        batch = embed_texts(
            texts,
            identity=native_identity("openai", MODEL, 12),
            client=mock.client(),
            cache=EmbeddingCache(tmp_path / "cache"),
            guard=guard,
            ledger=EgressLedger(),
            batch_size=100,
            sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
            **kw,
        )
        return batch, guard, ledger
    except BaseException:
        ledger.close()
        raise


def test_two_server_errors_then_success_are_exactly_three_http_requests(tmp_path: Path) -> None:
    def handler(request: httpx2.Request, call: int) -> httpx2.Response:
        return error_response(500) if call < 2 else MockOpenAI().ok(request, call)

    mock = MockOpenAI(handler)
    batch, guard, ledger = _run(tmp_path, mock, _texts(3))
    ledger.close()
    assert len(mock.requests) == 3  # not 3 x 3: the SDK adds none
    assert guard.attempts == 3 and ledger.attempts() == 3
    assert batch.api_texts == 3


def test_exhausted_retries_stop_after_one_plus_retries_requests(tmp_path: Path) -> None:
    mock = MockOpenAI(lambda r, c: error_response(503))
    with pytest.raises(EmbeddingFailedError, match="after 3 attempts"):
        _run(tmp_path, mock, _texts(2), retries=2)
    assert len(mock.requests) == 3


def test_retry_after_within_the_limit_is_honoured_as_the_minimum_delay(tmp_path: Path) -> None:
    def handler(request: httpx2.Request, call: int) -> httpx2.Response:
        if call == 0:
            return error_response(429, headers={"retry-after": "20"})
        return MockOpenAI().ok(request, call)

    sleeps: list[float] = []
    _, _, ledger = _run(tmp_path, MockOpenAI(handler), _texts(2), sleeps=sleeps)
    ledger.close()
    assert sleeps == [20.0]  # longer than the default backoff of 1 s


def test_retry_after_beyond_the_limit_defers_instead_of_retrying_early(tmp_path: Path) -> None:
    mock = MockOpenAI(lambda r, c: error_response(429, headers={"retry-after": "120"}))
    sleeps: list[float] = []
    with pytest.raises(RetryDeferredError, match="stopped instead of retrying"):
        _run(tmp_path, mock, _texts(2), sleeps=sleeps, max_retry_after=60.0)
    assert len(mock.requests) == 1 and sleeps == []


def test_billed_usage_of_an_unusable_response_is_recorded_not_the_estimate(tmp_path: Path) -> None:
    mock = MockOpenAI(
        lambda r, c: httpx2.Response(
            200,
            json=body(
                json.loads(r.content), scale=1.5, usage={"prompt_tokens": 40, "total_tokens": 40}
            ),
        )
    )
    ledger = SpendLedger.create(tmp_path / "exp", EXPERIMENT)
    guard = BudgetGuard(Decimal("1000000"), prices=PRICES, ledger=ledger)
    with pytest.raises(InvalidResponseError):
        embed_texts(
            _texts(2),
            identity=native_identity("openai", MODEL, 12),
            client=mock.client(),
            cache=EmbeddingCache(tmp_path / "cache"),
            guard=guard,
            ledger=EgressLedger(),
            batch_size=10,
        )
    ledger.close()
    assert guard.spent == Decimal(40) * Decimal("1")  # billed usage (40 tokens), not the estimate
    assert not list((tmp_path / "cache").rglob("*.npy"))  # an unusable response is never cached


def test_unknown_usage_keeps_the_conservative_reservation(tmp_path: Path) -> None:
    mock = MockOpenAI(
        lambda r, c: httpx2.Response(
            200,
            json=body(
                json.loads(r.content), scale=1.5, usage={"prompt_tokens": 0, "total_tokens": 0}
            ),
        )
    )
    ledger = SpendLedger.create(tmp_path / "exp", EXPERIMENT)
    guard = BudgetGuard(Decimal("1000000"), prices=PRICES, ledger=ledger)
    texts = _texts(2)
    with pytest.raises(InvalidResponseError):
        embed_texts(
            texts,
            identity=native_identity("openai", MODEL, 12),
            client=mock.client(),
            cache=EmbeddingCache(tmp_path / "cache"),
            guard=guard,
            ledger=EgressLedger(),
            batch_size=10,
        )
    ledger.close()
    estimate = sum(-(-len(t.text) // 4) for t in texts)
    assert guard.spent == Decimal(estimate)  # still charged at the reservation


def test_http_errors_without_usage_stay_charged_at_their_estimate(tmp_path: Path) -> None:
    mock = MockOpenAI(lambda r, c: error_response(500))
    texts = _texts(2)
    with pytest.raises(EmbeddingFailedError):
        _run(tmp_path, mock, texts, retries=1)
    ledger = SpendLedger.open(tmp_path / "exp", EXPERIMENT)
    estimate = sum(-(-len(t.text) // 4) for t in texts)
    assert ledger.total() == Decimal(2 * estimate)  # both failed attempts remain charged
    ledger.close()


def test_the_first_batch_calibrates_the_token_estimate_and_stops_a_bad_one(tmp_path: Path) -> None:
    mock = MockOpenAI(
        lambda r, c: httpx2.Response(
            200,
            json=body(
                json.loads(r.content),
                usage={"prompt_tokens": 9999, "total_tokens": 9999},  # far above the estimate
            ),
        )
    )
    texts = _texts(150)
    with pytest.raises(CalibrationError, match="stopped before the next batch"):
        _run(tmp_path, mock, texts, calibration=Calibration())
    assert len(mock.requests) == 1  # the second batch was never sent


def test_a_good_estimate_passes_calibration_and_the_first_batch_reserves_extra(
    tmp_path: Path,
) -> None:
    mock = MockOpenAI()
    texts = _texts(150)
    batch, guard, ledger = _run(tmp_path, mock, texts, calibration=Calibration())
    ledger.close()
    assert len(mock.requests) == 2 and batch.api_texts == 150
    reserved = json.loads(
        (tmp_path / "exp" / "spend.jsonl").read_text(encoding="utf-8").splitlines()[1]
    )["data"]["est_tokens"]
    first_batch = sum(-(-len(t.text) // 4) for t in texts[:100])
    assert reserved == -(-first_batch * 3 // 2)  # 1.5x for the first batch only
