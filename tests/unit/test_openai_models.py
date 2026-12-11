"""Budget enforcement, egress validation, retries and usage recording for real OpenAI calls used
by production indexing (Task 19). Everything here runs against fakes; no network, no SDK call.
"""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.retrieval.openai_models import (
    CHAT_PRICES,
    ApprovedText,
    AvailabilityCheckError,
    BudgetError,
    BudgetExceededError,
    BudgetUnknownError,
    EgressError,
    IncompleteChatResponseError,
    RunBudget,
    TransientAPIError,
    UsageRecord,
    append_usage_record,
    approved_chunk_text,
    build_extraction_prompt,
    call_with_retries,
    chat_cost,
    check_chat_availability,
    embedding_cost,
    estimate_tokens,
    load_total_spent,
    make_chat_func,
    make_embedding_func,
)
from tests.unit.async_helpers import run_async

FAKE_EMBED_PRICE = {"fake-embed": Decimal("1.00")}  # USD per 1M tokens, test-only
FAKE_CHAT_PRICE = {"fake-chat": (Decimal("1.00"), Decimal("2.00"))}  # (input, output) per 1M


def test_estimate_tokens_is_a_conservative_heuristic() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 9) == 3


def test_embedding_cost_is_computed_from_the_price_table() -> None:
    assert embedding_cost("fake-embed", 1_000_000, prices=FAKE_EMBED_PRICE) == Decimal("1.00")
    assert embedding_cost("fake-embed", 500_000, prices=FAKE_EMBED_PRICE) == Decimal("0.50")


def test_embedding_cost_refuses_an_unpriced_model() -> None:
    with pytest.raises(BudgetUnknownError, match="unverified-model"):
        embedding_cost("unverified-model", 100, prices=FAKE_EMBED_PRICE)


def test_chat_cost_prices_input_and_output_separately() -> None:
    cost = chat_cost("fake-chat", 1_000_000, 500_000, prices=FAKE_CHAT_PRICE)
    assert cost == Decimal("1.00") + Decimal("1.00")  # 1.00/M input + 2.00/M * 0.5M output


def test_chat_cost_refuses_an_unpriced_model() -> None:
    with pytest.raises(BudgetUnknownError, match="gpt-6.1-terra"):
        chat_cost("gpt-6.1-terra", 100, 100, prices=FAKE_CHAT_PRICE)


def test_run_budget_reserves_before_the_cap_and_refuses_over_it() -> None:
    budget = RunBudget(cap=Decimal("1.00"))
    budget.reserve(Decimal("0.40"))
    budget.reserve(Decimal("0.40"))
    assert budget.spent == Decimal("0.80")
    with pytest.raises(BudgetExceededError):
        budget.reserve(Decimal("0.21"))
    assert budget.spent == Decimal("0.80")  # the refused reservation never lands


def test_run_budget_settle_adjusts_from_the_estimate_to_the_actual_cost() -> None:
    budget = RunBudget(cap=Decimal("1.00"))
    budget.reserve(Decimal("0.50"))
    budget.settle(reserved=Decimal("0.50"), actual=Decimal("0.30"))
    assert budget.spent == Decimal("0.30")


def test_run_budget_settle_flags_a_post_hoc_overrun() -> None:
    budget = RunBudget(cap=Decimal("1.00"))
    budget.reserve(Decimal("0.90"))
    with pytest.raises(BudgetExceededError, match="after"):
        budget.settle(reserved=Decimal("0.90"), actual=Decimal("1.50"))
    assert budget.spent == Decimal("1.50")  # already billed; recorded, not hidden


def test_approved_chunk_text_accepts_only_a_verbatim_substring() -> None:
    canonical = "Policy text about disputes and deadlines."
    approved = approved_chunk_text("disputes and deadlines", canonical, "POL-1@v1")
    assert approved.text == "disputes and deadlines"
    assert approved.origin_version_key == "POL-1@v1"
    with pytest.raises(EgressError, match="verbatim"):
        approved_chunk_text("disputes and MONEY", canonical, "POL-1@v1")


def test_build_extraction_prompt_only_ever_embeds_approved_text() -> None:
    approved = ApprovedText(
        text="A sentence from the approved document.", origin_version_key="X@v1"
    )
    prompt = build_extraction_prompt(approved)
    assert approved.text in prompt
    assert prompt != approved.text  # the fixed template wraps it; nothing else is injected


def test_call_with_retries_retries_only_transient_errors_up_to_the_bound() -> None:
    attempts = {"n": 0}

    async def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TransientAPIError("rate limited")
        return "ok"

    result = run_async(call_with_retries(flaky, max_retries=2, description="test"))
    assert result == "ok"
    assert attempts["n"] == 3


def test_call_with_retries_exhausts_and_raises_the_last_error() -> None:
    async def always_fails() -> str:
        raise TransientAPIError("still down")

    with pytest.raises(TransientAPIError):
        run_async(call_with_retries(always_fails, max_retries=2, description="test"))


def test_call_with_retries_never_retries_a_non_transient_error() -> None:
    attempts = {"n": 0}

    async def broken() -> str:
        attempts["n"] += 1
        raise ValueError("not transient")

    with pytest.raises(ValueError):
        run_async(call_with_retries(broken, max_retries=5, description="test"))
    assert attempts["n"] == 1


def test_append_usage_record_writes_one_json_line(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    record = UsageRecord(
        timestamp="2026-12-10T00:00:00+00:00",
        kind="embedding",
        model="fake-embed",
        input_tokens=10,
        output_tokens=None,
        estimated_cost=Decimal("0.001"),
        actual_cost=Decimal("0.001"),
        version_keys=("X@v1",),
        note=None,
    )
    append_usage_record(path, record)
    append_usage_record(path, record)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed = json.loads(lines[0])
    assert parsed["model"] == "fake-embed"
    assert parsed["estimated_cost"] == "0.001"


class FakeEmbeddingResponse:
    def __init__(self, vectors: list[list[float]], total_tokens: int) -> None:
        self.data = [type("D", (), {"embedding": v}) for v in vectors]
        self.usage = type("U", (), {"total_tokens": total_tokens})


class FakeEmbeddingsAPI:
    def __init__(self, response: Any, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeOpenAIClient:
    def __init__(self, embeddings_api: Any = None, chat_api: Any = None) -> None:
        self.embeddings = embeddings_api
        self.chat = type("Chat", (), {"completions": chat_api})() if chat_api else None


def test_make_embedding_func_reserves_budget_before_calling_the_client(tmp_path: Path) -> None:
    api = FakeEmbeddingsAPI(FakeEmbeddingResponse([[0.1, 0.2]], total_tokens=10))
    client = FakeOpenAIClient(embeddings_api=api)
    budget = RunBudget(cap=Decimal("0.0000001"))  # far too small for even one call
    usage_path = tmp_path / "unused.jsonl"
    func = make_embedding_func(
        client,
        model="fake-embed",
        dimensions=2,
        budget=budget,
        max_retries=0,
        timeout=5.0,
        usage_log=usage_path,
        prices=FAKE_EMBED_PRICE,
    )
    with pytest.raises(BudgetExceededError):
        run_async(func(["some approved text"]))
    assert api.calls == []  # refused before any request was sent


def test_make_embedding_func_settles_actual_cost_and_records_usage(tmp_path: Path) -> None:
    api = FakeEmbeddingsAPI(FakeEmbeddingResponse([[0.1, 0.2, 0.3]], total_tokens=5))
    client = FakeOpenAIClient(embeddings_api=api)
    budget = RunBudget(cap=Decimal("1.00"))
    usage_path = tmp_path / "usage.jsonl"
    func = make_embedding_func(
        client,
        model="fake-embed",
        dimensions=3,
        budget=budget,
        max_retries=0,
        timeout=5.0,
        usage_log=usage_path,
        prices=FAKE_EMBED_PRICE,
        version_keys=("X@v1",),
    )
    result = run_async(func(["hello"]))
    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 3)
    assert api.calls[0]["model"] == "fake-embed"
    assert api.calls[0]["dimensions"] == 3
    assert budget.spent > Decimal("0")
    lines = usage_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["kind"] == "embedding"


class FakeChatMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChatChoice:
    def __init__(self, content: str) -> None:
        self.message = FakeChatMessage(content)


class FakeChatResponse:
    def __init__(self, content: str, prompt_tokens: int, completion_tokens: int) -> None:
        self.choices = [FakeChatChoice(content)]
        self.usage = type(
            "U", (), {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
        )


class FakeChatAPI:
    def __init__(self, response: Any, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


def test_make_chat_func_reserves_worst_case_before_calling_the_client(tmp_path: Path) -> None:
    api = FakeChatAPI(FakeChatResponse("entity<|#|>X<|#|>a<|#|>b", 10, 10))
    client = FakeOpenAIClient(chat_api=api)
    budget = RunBudget(cap=Decimal("0.0000001"))
    func = make_chat_func(
        client,
        model="fake-chat",
        budget=budget,
        max_retries=0,
        timeout=5.0,
        max_output_tokens=50,
        usage_log=tmp_path / "unused.jsonl",
        prices=FAKE_CHAT_PRICE,
    )
    with pytest.raises(BudgetExceededError):
        run_async(func("extract entities from this approved text"))
    assert api.calls == []


def test_make_chat_func_settles_and_records_usage(tmp_path: Path) -> None:
    api = FakeChatAPI(
        FakeChatResponse("the extraction result", prompt_tokens=20, completion_tokens=8)
    )
    client = FakeOpenAIClient(chat_api=api)
    budget = RunBudget(cap=Decimal("1.00"))
    usage_path = tmp_path / "usage.jsonl"
    func = make_chat_func(
        client,
        model="fake-chat",
        budget=budget,
        max_retries=0,
        timeout=5.0,
        max_output_tokens=50,
        usage_log=usage_path,
        prices=FAKE_CHAT_PRICE,
        version_keys=("X@v1",),
    )
    result = run_async(func("extract entities"))
    assert result == "the extraction result"
    assert budget.spent > Decimal("0")
    lines = usage_path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["kind"] == "chat"


def test_run_budget_reservations_stay_exact_under_concurrent_coroutines() -> None:
    """``reserve``/``settle`` contain no ``await``, so under asyncio's cooperative scheduling
    many concurrent coroutines racing for the last of the cap can never corrupt the total or let
    it exceed the cap -- proven here, not just argued."""
    budget = RunBudget(cap=Decimal("1.00"))

    async def reserve_one() -> bool:
        try:
            budget.reserve(Decimal("0.05"))
            return True
        except BudgetExceededError:
            return False

    async def scenario() -> list[bool]:
        import asyncio

        return await asyncio.gather(*(reserve_one() for _ in range(30)))

    results = run_async(scenario())
    accepted = sum(results)
    assert accepted == 20  # exactly cap // 0.05, never more, never fewer
    assert budget.spent == Decimal("1.00")


def test_make_embedding_func_reserves_the_full_retry_multiplier_up_front(
    tmp_path: Path,
) -> None:
    """A retried attempt is a new billable request: the reservation must cover every attempt
    ``1 + max_retries`` could make, not just one, before the first request is ever sent."""
    api = FakeEmbeddingsAPI(FakeEmbeddingResponse([[0.1]], total_tokens=10))
    client = FakeOpenAIClient(embeddings_api=api)
    # a 40-char input estimates to 10 tokens; at this price one attempt costs 10.00 (fits under
    # the 20.00 cap) but three attempts (max_retries=2) would cost 30.00 (over it)
    budget = RunBudget(cap=Decimal("20.00"))
    func = make_embedding_func(
        client,
        model="fake-embed",
        dimensions=1,
        budget=budget,
        max_retries=2,
        timeout=5.0,
        usage_log=tmp_path / "unused.jsonl",
        prices={"fake-embed": Decimal("1000000")},
    )
    with pytest.raises(BudgetExceededError):
        run_async(func(["x" * 40]))
    assert api.calls == []  # refused before any request, even though one attempt alone would fit


def test_make_chat_func_reserves_the_full_retry_multiplier_up_front(tmp_path: Path) -> None:
    api = FakeChatAPI(FakeChatResponse("result", prompt_tokens=10, completion_tokens=0))
    client = FakeOpenAIClient(chat_api=api)
    # a 40-char prompt estimates to 10 input tokens; with max_output_tokens=10, one attempt
    # costs 20.00 (fits under the 50.00 cap) but three attempts (max_retries=2) cost 60.00
    budget = RunBudget(cap=Decimal("50.00"))
    func = make_chat_func(
        client,
        model="fake-chat",
        budget=budget,
        max_retries=2,
        timeout=5.0,
        max_output_tokens=10,
        usage_log=tmp_path / "unused.jsonl",
        prices={"fake-chat": (Decimal("1000000"), Decimal("1000000"))},
    )
    with pytest.raises(BudgetExceededError):
        run_async(func("x" * 40))
    assert api.calls == []


def test_embedding_and_chat_funcs_refuse_a_client_with_sdk_level_retries_enabled(
    tmp_path: Path,
) -> None:
    """The real ``openai`` client retries some errors internally by default; each such retry is
    a billable request this module's own reservation would never account for unless the SDK's
    own retries are off. A client whose ``max_retries`` is anything but 0 must be refused."""

    class ClientWithSdkRetries:
        max_retries = 3
        embeddings = FakeEmbeddingsAPI(FakeEmbeddingResponse([[0.1]], total_tokens=1))
        chat = type("Chat", (), {"completions": FakeChatAPI(FakeChatResponse("x", 1, 1))})()

    client = ClientWithSdkRetries()
    budget = RunBudget(cap=Decimal("10"))
    embed = make_embedding_func(
        client,
        model="fake-embed",
        dimensions=1,
        budget=budget,
        max_retries=0,
        timeout=5.0,
        usage_log=tmp_path / "unused.jsonl",
        prices=FAKE_EMBED_PRICE,
    )
    with pytest.raises(BudgetError, match="max_retries"):
        run_async(embed(["x"]))

    chat = make_chat_func(
        client,
        model="fake-chat",
        budget=budget,
        max_retries=0,
        timeout=5.0,
        max_output_tokens=1,
        usage_log=tmp_path / "unused.jsonl",
        prices=FAKE_CHAT_PRICE,
    )
    with pytest.raises(BudgetError, match="max_retries"):
        run_async(chat("x"))

    assert client.embeddings.calls == []
    assert client.chat.completions.calls == []


def test_a_client_with_sdk_retries_explicitly_disabled_is_accepted(tmp_path: Path) -> None:
    client = FakeOpenAIClient(embeddings_api=FakeEmbeddingsAPI(FakeEmbeddingResponse([[0.1]], 1)))
    client.max_retries = 0  # the real openai client's own convention: 0 disables its retries
    budget = RunBudget(cap=Decimal("10"))
    func = make_embedding_func(
        client,
        model="fake-embed",
        dimensions=1,
        budget=budget,
        max_retries=0,
        timeout=5.0,
        usage_log=tmp_path / "unused.jsonl",
        prices=FAKE_EMBED_PRICE,
    )
    run_async(func(["x"]))  # does not raise


def test_load_total_spent_is_zero_for_a_missing_log(tmp_path: Path) -> None:
    assert load_total_spent(tmp_path / "does-not-exist.jsonl") == Decimal("0")


def test_load_total_spent_sums_every_recorded_actual_cost(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    for cost in (Decimal("0.01"), Decimal("0.02"), Decimal("0.001")):
        append_usage_record(
            path,
            UsageRecord(
                timestamp="2026-12-10T00:00:00+00:00",
                kind="embedding",
                model="fake-embed",
                input_tokens=1,
                output_tokens=None,
                estimated_cost=cost,
                actual_cost=cost,
                version_keys=(),
                note=None,
            ),
        )
    assert load_total_spent(path) == Decimal("0.031")


def test_load_total_spent_falls_back_to_the_estimate_for_an_unsettled_record(
    tmp_path: Path,
) -> None:
    """A reservation whose call never completed (the process was killed before settling) must
    still count -- at its estimate -- so an in-flight spend is never silently dropped."""
    path = tmp_path / "usage.jsonl"
    append_usage_record(
        path,
        UsageRecord(
            timestamp="2026-12-10T00:00:00+00:00",
            kind="chat",
            model="fake-chat",
            input_tokens=100,
            output_tokens=None,
            estimated_cost=Decimal("0.05"),
            actual_cost=None,
            version_keys=(),
            note=None,
        ),
    )
    assert load_total_spent(path) == Decimal("0.05")


def test_gpt_6_1_terra_has_the_user_verified_price() -> None:
    """User-verified (2026-12-10) from OpenAI's own published model page: $1.00/1M input,
    $5.00/1M output tokens. Approved for the local price table only (Task 19 decision 2)."""
    input_price, output_price = CHAT_PRICES["gpt-6.1-terra"]
    assert input_price == Decimal("1.00")
    assert output_price == Decimal("5.00")
    assert chat_cost("gpt-6.1-terra", 1_000_000, 1_000_000) == Decimal("6.00")


def test_make_chat_func_uses_a_non_default_output_token_param(tmp_path: Path) -> None:
    api = FakeChatAPI(FakeChatResponse("result", prompt_tokens=10, completion_tokens=1))
    client = FakeOpenAIClient(chat_api=api)
    budget = RunBudget(cap=Decimal("10"))
    func = make_chat_func(
        client,
        model="fake-chat",
        budget=budget,
        max_retries=0,
        timeout=5.0,
        max_output_tokens=5,
        usage_log=tmp_path / "unused.jsonl",
        prices=FAKE_CHAT_PRICE,
        output_token_param="max_completion_tokens",
    )
    run_async(func("x"))
    assert "max_completion_tokens" in api.calls[0]
    assert "max_tokens" not in api.calls[0]
    assert api.calls[0]["max_completion_tokens"] == 5


class ParamSensitiveChatAPI:
    """A fake whose ``create`` succeeds only for a configured set of output-token kwarg names --
    exactly the shape a real "Unsupported parameter: 'max_tokens'..." response has."""

    def __init__(self, accepts: set[str], response: Any) -> None:
        self.accepts = accepts
        self.response = response
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        sent = "max_tokens" if "max_tokens" in kwargs else "max_completion_tokens"
        if sent not in self.accepts:
            raise RuntimeError(
                f"Unsupported parameter: '{sent}' is not supported with this model. "
                "Use 'max_completion_tokens' instead."
            )
        return self.response


def test_check_chat_availability_accepts_max_tokens_on_the_first_try(tmp_path: Path) -> None:
    api = ParamSensitiveChatAPI({"max_tokens"}, FakeChatResponse("OK", 8, 1))
    client = FakeOpenAIClient(chat_api=api)
    budget = RunBudget(cap=Decimal("10"))
    usage_path = tmp_path / "usage.jsonl"
    result = run_async(
        check_chat_availability(
            client,
            model="fake-chat",
            budget=budget,
            timeout=5.0,
            usage_log=usage_path,
            prices=FAKE_CHAT_PRICE,
        )
    )
    assert result.output_token_param == "max_tokens"
    assert result.response_text == "OK"
    assert len(api.calls) == 1
    assert budget.spent == result.actual_cost
    records = [json.loads(line) for line in usage_path.read_text(encoding="utf-8").splitlines()]
    assert records[0]["kind"] == "availability_check"
    assert records[0]["note"] == "output_token_param=max_tokens"


def test_check_chat_availability_falls_back_to_max_completion_tokens(tmp_path: Path) -> None:
    api = ParamSensitiveChatAPI({"max_completion_tokens"}, FakeChatResponse("OK", 8, 1))
    client = FakeOpenAIClient(chat_api=api)
    budget = RunBudget(cap=Decimal("10"))
    usage_path = tmp_path / "usage.jsonl"
    result = run_async(
        check_chat_availability(
            client,
            model="fake-chat",
            budget=budget,
            timeout=5.0,
            usage_log=usage_path,
            prices=FAKE_CHAT_PRICE,
        )
    )
    assert result.output_token_param == "max_completion_tokens"
    assert len(api.calls) == 2  # max_tokens rejected, then max_completion_tokens accepted
    assert budget.spent == result.actual_cost  # both reservations settle down to the real cost
    records = [json.loads(line) for line in usage_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1  # only the final, successful attempt is recorded as usage
    assert records[0]["note"] == "output_token_param=max_completion_tokens"


def test_check_chat_availability_raises_when_neither_param_works(tmp_path: Path) -> None:
    api = ParamSensitiveChatAPI(set(), FakeChatResponse("OK", 8, 1))
    client = FakeOpenAIClient(chat_api=api)
    budget = RunBudget(cap=Decimal("10"))
    with pytest.raises(AvailabilityCheckError, match="neither"):
        run_async(
            check_chat_availability(
                client,
                model="fake-chat",
                budget=budget,
                timeout=5.0,
                usage_log=tmp_path / "unused.jsonl",
                prices=FAKE_CHAT_PRICE,
            )
        )
    assert len(api.calls) == 2  # both were genuinely tried


def test_check_chat_availability_never_blindly_retries_a_non_parameter_error(
    tmp_path: Path,
) -> None:
    """A rate limit or timeout is not a parameter problem: this never reinterprets it as one, and
    never burns a second billable attempt guessing at a different parameter name."""
    api = FakeChatAPI(FakeChatResponse("x", 1, 1), error=RuntimeError("rate limited, try later"))
    client = FakeOpenAIClient(chat_api=api)
    budget = RunBudget(cap=Decimal("10"))
    with pytest.raises(AvailabilityCheckError, match="other than"):
        run_async(
            check_chat_availability(
                client,
                model="fake-chat",
                budget=budget,
                timeout=5.0,
                usage_log=tmp_path / "unused.jsonl",
                prices=FAKE_CHAT_PRICE,
            )
        )
    assert len(api.calls) == 1


def test_check_chat_availability_raises_on_an_unexpected_response_shape(tmp_path: Path) -> None:
    class ShapelessResponse:
        usage = type("U", (), {"prompt_tokens": 1, "completion_tokens": 1})

    api = FakeChatAPI(ShapelessResponse())
    client = FakeOpenAIClient(chat_api=api)
    budget = RunBudget(cap=Decimal("10"))
    with pytest.raises(AvailabilityCheckError, match="expected shape"):
        run_async(
            check_chat_availability(
                client,
                model="fake-chat",
                budget=budget,
                timeout=5.0,
                usage_log=tmp_path / "unused.jsonl",
                prices=FAKE_CHAT_PRICE,
            )
        )


def test_check_chat_availability_refuses_a_client_with_sdk_retries_enabled(
    tmp_path: Path,
) -> None:
    class ClientWithSdkRetries:
        max_retries = 3
        chat = type("Chat", (), {"completions": FakeChatAPI(FakeChatResponse("x", 1, 1))})()

    client = ClientWithSdkRetries()
    budget = RunBudget(cap=Decimal("10"))
    with pytest.raises(BudgetError, match="max_retries"):
        run_async(
            check_chat_availability(
                client,
                model="fake-chat",
                budget=budget,
                timeout=5.0,
                usage_log=tmp_path / "unused.jsonl",
                prices=FAKE_CHAT_PRICE,
            )
        )
    assert client.chat.completions.calls == []


class _FakeCompletionTokensDetails:
    def __init__(self, reasoning_tokens: int | None) -> None:
        self.reasoning_tokens = reasoning_tokens


class _FakePromptTokensDetails:
    def __init__(self, cached_tokens: int | None) -> None:
        self.cached_tokens = cached_tokens


class _FakeDetailedUsage:
    def __init__(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        reasoning_tokens: int | None = None,
        cached_tokens: int | None = None,
    ) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.completion_tokens_details = _FakeCompletionTokensDetails(reasoning_tokens)
        self.prompt_tokens_details = _FakePromptTokensDetails(cached_tokens)


class _FakeDetailedChoice:
    def __init__(self, content: str | None, finish_reason: str) -> None:
        self.message = FakeChatMessage(content)  # type: ignore[arg-type]
        self.finish_reason = finish_reason


class _FakeDetailedChatResponse:
    """A fake carrying everything the real SDK exposes: finish_reason, the reasoning/cached
    token breakdowns, and content that can be ``None`` -- exactly what ``make_chat_func`` must
    now inspect (Task 19 correction, 2026-12-10)."""

    def __init__(
        self,
        content: str | None,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        finish_reason: str = "stop",
        reasoning_tokens: int | None = None,
        cached_tokens: int | None = None,
    ) -> None:
        self.choices = [_FakeDetailedChoice(content, finish_reason)]
        self.usage = _FakeDetailedUsage(
            prompt_tokens,
            completion_tokens,
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
        )


class _FakeDetailedChatAPI:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


_EXTRACTION_SYSTEM_PROMPT = "...use <|COMPLETE|> exactly as instructed..."
_SUMMARIZATION_SYSTEM_PROMPT = "Synthesize the descriptions into one summary."


def _chat_func_over(response: Any, *, usage_log: Path, cap: str = "10") -> tuple[Any, RunBudget]:
    api = _FakeDetailedChatAPI(response)
    client = FakeOpenAIClient(chat_api=api)
    budget = RunBudget(cap=Decimal(cap))
    func = make_chat_func(
        client,
        model="fake-chat",
        budget=budget,
        max_retries=0,
        timeout=5.0,
        max_output_tokens=1500,
        usage_log=usage_log,
        prices=FAKE_CHAT_PRICE,
    )
    return func, budget


def test_make_chat_func_rejects_a_truncated_response_even_with_nonempty_content(
    tmp_path: Path,
) -> None:
    """finish_reason='length' is rejected on its own -- non-empty content is not enough to call
    it a complete answer (user requirement: fixing the empty-content case alone is not enough)."""
    usage_log = tmp_path / "usage.jsonl"
    response = _FakeDetailedChatResponse(
        "a few words before the cutoff",
        prompt_tokens=2000,
        completion_tokens=1500,
        finish_reason="length",
        reasoning_tokens=1480,
    )
    func, budget = _chat_func_over(response, usage_log=usage_log)
    with pytest.raises(IncompleteChatResponseError, match="truncated"):
        run_async(func("extract entities", system_prompt=_EXTRACTION_SYSTEM_PROMPT))
    # the real cost is still settled and recorded, never dropped because the answer was bad
    assert budget.spent > Decimal("0")
    records = [json.loads(line) for line in usage_log.read_text(encoding="utf-8").splitlines()]
    assert records[0]["finish_reason"] == "length"
    assert records[0]["reasoning_tokens"] == 1480
    assert records[0]["actual_cost"] is not None
    assert "truncated" in records[0]["note"]


def test_make_chat_func_rejects_an_extraction_response_missing_the_completion_delimiter(
    tmp_path: Path,
) -> None:
    usage_log = tmp_path / "usage.jsonl"
    response = _FakeDetailedChatResponse(
        "entity<|#|>X<|#|>a<|#|>b",  # well-formed-looking but never completes
        prompt_tokens=2000,
        completion_tokens=200,
        finish_reason="stop",
    )
    func, budget = _chat_func_over(response, usage_log=usage_log)
    with pytest.raises(IncompleteChatResponseError, match="delimiter"):
        run_async(func("extract entities", system_prompt=_EXTRACTION_SYSTEM_PROMPT))
    assert budget.spent > Decimal("0")


def test_make_chat_func_does_not_require_a_delimiter_for_a_non_extraction_call(
    tmp_path: Path,
) -> None:
    """A summarization (or any other non-extraction) call has no delimiter contract: the same
    missing-delimiter content that fails extraction must succeed here."""
    usage_log = tmp_path / "usage.jsonl"
    response = _FakeDetailedChatResponse(
        "A plain-text summary with no delimiter at all.",
        prompt_tokens=500,
        completion_tokens=50,
        finish_reason="stop",
    )
    func, budget = _chat_func_over(response, usage_log=usage_log)
    result = run_async(
        func("summarize these descriptions", system_prompt=_SUMMARIZATION_SYSTEM_PROMPT)
    )
    assert result == "A plain-text summary with no delimiter at all."
    assert budget.spent > Decimal("0")


def test_make_chat_func_rejects_empty_content_regardless_of_call_kind(tmp_path: Path) -> None:
    usage_log = tmp_path / "usage.jsonl"
    response = _FakeDetailedChatResponse(
        None,
        prompt_tokens=500,
        completion_tokens=50,
        finish_reason="stop",
    )
    func, budget = _chat_func_over(response, usage_log=usage_log)
    with pytest.raises(IncompleteChatResponseError, match="empty"):
        run_async(func("summarize these descriptions", system_prompt=_SUMMARIZATION_SYSTEM_PROMPT))
    assert budget.spent > Decimal("0")


def test_make_chat_func_succeeds_and_still_records_full_diagnostics_on_a_clean_response(
    tmp_path: Path,
) -> None:
    usage_log = tmp_path / "usage.jsonl"
    response = _FakeDetailedChatResponse(
        "entity<|#|>X<|#|>a<|#|>b\n<|COMPLETE|>",
        prompt_tokens=2000,
        completion_tokens=120,
        finish_reason="stop",
        reasoning_tokens=40,
        cached_tokens=1800,
    )
    func, budget = _chat_func_over(response, usage_log=usage_log)
    result = run_async(func("extract entities", system_prompt=_EXTRACTION_SYSTEM_PROMPT))
    assert "<|COMPLETE|>" in result
    records = [json.loads(line) for line in usage_log.read_text(encoding="utf-8").splitlines()]
    assert records[0]["note"] is None
    assert records[0]["finish_reason"] == "stop"
    assert records[0]["reasoning_tokens"] == 40
    assert records[0]["cached_tokens"] == 1800
    # cached tokens are recorded, never used to reduce the conservative, already-settled cost
    assert Decimal(records[0]["actual_cost"]) == chat_cost(
        "fake-chat", 2000, 120, prices=FAKE_CHAT_PRICE
    )


class _FakeSequencedChatAPI:
    """Returns a different response per call, in order -- for proving the adaptive fallback
    makes exactly the attempts it should, no more, no fewer."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.responses[len(self.calls) - 1]


def _adaptive_chat_func(
    responses: list[Any],
    *,
    usage_log: Path,
    fallback_max_output_tokens: int | None = 6000,
    known_large_chunk_texts: frozenset[str] = frozenset(),
) -> tuple[Any, RunBudget, _FakeSequencedChatAPI]:
    api = _FakeSequencedChatAPI(responses)
    client = FakeOpenAIClient(chat_api=api)
    budget = RunBudget(cap=Decimal("10"))
    func = make_chat_func(
        client,
        model="fake-chat",
        budget=budget,
        max_retries=0,
        timeout=5.0,
        max_output_tokens=3000,
        usage_log=usage_log,
        prices=FAKE_CHAT_PRICE,
        fallback_max_output_tokens=fallback_max_output_tokens,
        known_large_chunk_texts=known_large_chunk_texts,
    )
    return func, budget, api


def test_adaptive_fallback_succeeds_at_the_escalated_limit_after_one_truncation(
    tmp_path: Path,
) -> None:
    usage_log = tmp_path / "usage.jsonl"
    truncated = _FakeDetailedChatResponse(
        "entity<|#|>X<|#|>a<|#|>cut off",
        prompt_tokens=2000,
        completion_tokens=3000,
        finish_reason="length",
    )
    complete = _FakeDetailedChatResponse(
        "entity<|#|>X<|#|>a<|#|>b\n<|COMPLETE|>",
        prompt_tokens=2000,
        completion_tokens=4100,
        finish_reason="stop",
    )
    func, budget, api = _adaptive_chat_func([truncated, complete], usage_log=usage_log)
    result = run_async(func("extract entities", system_prompt=_EXTRACTION_SYSTEM_PROMPT))
    assert "<|COMPLETE|>" in result
    assert len(api.calls) == 2
    assert api.calls[0]["max_tokens"] == 3000
    assert api.calls[1]["max_tokens"] == 6000  # the one escalated fallback attempt
    records = [json.loads(line) for line in usage_log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2  # both real, billed attempts are individually recorded
    assert records[0]["finish_reason"] == "length"
    assert records[1]["finish_reason"] == "stop"
    assert budget.spent == Decimal(records[0]["actual_cost"]) + Decimal(records[1]["actual_cost"])


def test_adaptive_fallback_raises_with_no_further_escalation_when_it_also_truncates(
    tmp_path: Path,
) -> None:
    truncated_1 = _FakeDetailedChatResponse(
        "entity<|#|>X", prompt_tokens=2000, completion_tokens=3000, finish_reason="length"
    )
    truncated_2 = _FakeDetailedChatResponse(
        "entity<|#|>X<|#|>a<|#|>longer but still cut",
        prompt_tokens=2000,
        completion_tokens=6000,
        finish_reason="length",
    )
    func, budget, api = _adaptive_chat_func(
        [truncated_1, truncated_2], usage_log=tmp_path / "usage.jsonl"
    )
    with pytest.raises(IncompleteChatResponseError, match="truncated"):
        run_async(func("extract entities", system_prompt=_EXTRACTION_SYSTEM_PROMPT))
    assert len(api.calls) == 2  # exactly the fallback, never a third attempt
    assert api.calls[1]["max_tokens"] == 6000


def test_adaptive_fallback_is_never_attempted_for_a_missing_delimiter_not_a_truncation(
    tmp_path: Path,
) -> None:
    """Only finish_reason=='length' triggers the fallback -- a 'stop' response that simply
    forgot the delimiter is rejected immediately; more tokens would not have fixed that."""
    usage_log = tmp_path / "usage.jsonl"
    stopped_but_malformed = _FakeDetailedChatResponse(
        "entity<|#|>X<|#|>a<|#|>b (no delimiter)",
        prompt_tokens=2000,
        completion_tokens=50,
        finish_reason="stop",
    )
    func, budget, api = _adaptive_chat_func([stopped_but_malformed], usage_log=usage_log)
    with pytest.raises(IncompleteChatResponseError, match="delimiter"):
        run_async(func("extract entities", system_prompt=_EXTRACTION_SYSTEM_PROMPT))
    assert len(api.calls) == 1  # no fallback attempt for this failure mode


def test_known_large_chunk_text_goes_straight_to_the_fallback_limit(tmp_path: Path) -> None:
    usage_log = tmp_path / "usage.jsonl"
    complete_at_6000 = _FakeDetailedChatResponse(
        "entity<|#|>X<|#|>a<|#|>b\n<|COMPLETE|>",
        prompt_tokens=2000,
        completion_tokens=5000,
        finish_reason="stop",
    )
    large_chunk_text = "this is the known large chunk's exact text"
    func, budget, api = _adaptive_chat_func(
        [complete_at_6000],
        usage_log=usage_log,
        known_large_chunk_texts=frozenset({large_chunk_text}),
    )
    prompt = f"Excerpt:\n{large_chunk_text}"
    result = run_async(func(prompt, system_prompt=_EXTRACTION_SYSTEM_PROMPT))
    assert "<|COMPLETE|>" in result
    assert len(api.calls) == 1  # straight to the escalated limit, no wasted first attempt
    assert api.calls[0]["max_tokens"] == 6000


def test_without_a_fallback_configured_truncation_still_raises_on_the_first_attempt(
    tmp_path: Path,
) -> None:
    """Regression: fallback_max_output_tokens=None (the default) preserves the exact
    pre-adaptive behavior -- one attempt, reject on truncation, no second call."""
    usage_log = tmp_path / "usage.jsonl"
    truncated = _FakeDetailedChatResponse(
        "entity<|#|>X", prompt_tokens=2000, completion_tokens=3000, finish_reason="length"
    )
    func, budget, api = _adaptive_chat_func(
        [truncated], usage_log=usage_log, fallback_max_output_tokens=None
    )
    with pytest.raises(IncompleteChatResponseError, match="truncated"):
        run_async(func("extract entities", system_prompt=_EXTRACTION_SYSTEM_PROMPT))
    assert len(api.calls) == 1
