from decimal import Decimal
from pathlib import Path

import pytest

from app.core.config import BudgetNotConfiguredError, load_settings
from app.evaluation.embedding.budget import (
    DEFAULT_PRICES,
    MAX_INPUT_TOKENS,
    BudgetError,
    BudgetExceededError,
    BudgetGuard,
    BudgetUnknownError,
    PlannedRequest,
    estimate_tokens,
    plan_confirmation_stage,
    plan_development_stage,
    plan_requests,
    token_cost,
)

LARGE = "text-embedding-3-large"
SMALL = "text-embedding-3-small"


def test_token_estimate_is_one_per_four_characters_rounded_up_and_never_zero() -> None:
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("a") == 1
    assert estimate_tokens("x" * 4000) == 1000


def test_cost_uses_the_price_table_and_decimal_arithmetic() -> None:
    assert token_cost(LARGE, 1_000_000) == Decimal("0.13")
    assert token_cost(SMALL, 1_000_000) == Decimal("0.02")
    assert token_cost(LARGE, 5000) == Decimal("0.00065")
    assert set(DEFAULT_PRICES) == {LARGE, SMALL}


def test_unknown_model_means_the_budget_cannot_be_checked() -> None:
    with pytest.raises(BudgetUnknownError):
        token_cost("some-other-model", 10)


def test_oversized_single_input_is_refused_at_planning() -> None:
    with pytest.raises(BudgetError, match="too long"):
        plan_requests("chunks", LARGE, ["x" * (4 * MAX_INPUT_TOKENS + 10)], batch_size=100)


def test_plan_counts_texts_tokens_and_batches() -> None:
    planned = plan_requests("chunks", LARGE, ["a" * 400] * 250, batch_size=100)
    assert planned == PlannedRequest("chunks", LARGE, texts=250, tokens=25_000, batches=3)


def test_development_plan_covers_chunks_questions_and_validation_for_both_models() -> None:
    plan = plan_development_stage(
        chunk_texts=["c" * 400] * 250,
        question_texts=["q" * 80] * 30,
        validation_texts=["v" * 400] * 20,
        models=(LARGE, SMALL),
        batch_size=100,
    )
    assert [(p.label, p.model) for p in plan] == [
        ("chunks", LARGE),
        ("questions", LARGE),
        ("validation", LARGE),
        ("chunks", SMALL),
        ("questions", SMALL),
        ("validation", SMALL),
    ]
    assert [p.batches for p in plan[:3]] == [3, 1, 1]
    assert sum(p.tokens for p in plan) == 2 * (25_000 + 600 + 2_000)


def test_confirmation_plan_is_only_the_held_out_questions_of_the_chosen_model() -> None:
    plan = plan_confirmation_stage(["q" * 80] * 10, model=SMALL, batch_size=100)
    assert [(p.label, p.model, p.texts) for p in plan] == [("held-out questions", SMALL, 10)]


def _plan(tokens: int) -> list[PlannedRequest]:
    return [PlannedRequest("chunks", LARGE, texts=1, tokens=tokens, batches=1)]


def test_preflight_charges_every_bounded_retry_in_the_worst_case() -> None:
    guard = BudgetGuard(Decimal("1.00"), max_retries=2)
    estimate = guard.preflight(_plan(1_000_000))
    assert estimate.nominal == Decimal("0.13")
    assert estimate.worst_case == Decimal("0.39")  # 1 attempt + 2 retries
    assert estimate.cap == Decimal("1.00")


def test_preflight_passes_at_the_cap_and_fails_just_above_it() -> None:
    plan = _plan(1_000_000)  # worst case 0.39 with two retries
    BudgetGuard(Decimal("0.39"), max_retries=2).preflight(plan)
    with pytest.raises(BudgetExceededError, match="worst case"):
        BudgetGuard(Decimal("0.38"), max_retries=2).preflight(plan)


def test_preflight_fails_for_a_model_without_a_price() -> None:
    bad = [PlannedRequest("chunks", "mystery", texts=1, tokens=10, batches=1)]
    with pytest.raises(BudgetUnknownError):
        BudgetGuard(Decimal("1")).preflight(bad)


def test_reserve_blocks_a_request_that_would_cross_the_cap_without_spending_it() -> None:
    guard = BudgetGuard(Decimal("0.001"))
    guard.reserve(LARGE, 5000)  # 0.00065
    assert guard.spent == Decimal("0.00065")
    with pytest.raises(BudgetExceededError, match="would exceed"):
        guard.reserve(LARGE, 5000)  # would be 0.0013
    assert guard.spent == Decimal("0.00065")


def test_settle_replaces_the_estimate_with_the_reported_usage() -> None:
    guard = BudgetGuard(Decimal("1"))
    guard.reserve(LARGE, 5000)
    guard.settle(LARGE, estimated_tokens=5000, actual_tokens=4000)
    assert guard.spent == Decimal("0.00052")


def test_an_unsettled_failed_attempt_stays_charged_at_its_estimate() -> None:
    guard = BudgetGuard(Decimal("1"))
    guard.reserve(LARGE, 5000)  # the request failed; no usage was reported
    guard.reserve(LARGE, 5000)  # the retry
    assert guard.spent == Decimal("0.0013")
    assert guard.attempts == 2


@pytest.mark.parametrize("cap", [Decimal("0"), Decimal("-1")])
def test_non_positive_caps_and_negative_retries_are_rejected(cap: Decimal) -> None:
    with pytest.raises(ValueError, match="cap"):
        BudgetGuard(cap)
    with pytest.raises(ValueError, match="retries"):
        BudgetGuard(Decimal("1"), max_retries=-1)


def test_guard_requires_the_configured_budget(
    isolated_settings_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(BudgetNotConfiguredError):
        BudgetGuard.from_settings(load_settings(env_file=None))
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    monkeypatch.setenv("POLICYPILOT_MAX_RETRIES", "1")
    guard = BudgetGuard.from_settings(load_settings(env_file=None))
    assert guard.cap == Decimal("1.00") and guard.max_retries == 1


def test_batches_attempts_and_cost_by_model_are_reconciled() -> None:
    from app.evaluation.embedding.budget import estimate_plan

    plan = [
        PlannedRequest("chunks", LARGE, texts=250, tokens=1_000_000, batches=3),
        PlannedRequest("validation", LARGE, texts=20, tokens=0, batches=1),
        PlannedRequest("chunks", SMALL, texts=250, tokens=1_000_000, batches=3),
    ]
    estimate = estimate_plan(plan, max_retries=2)
    assert estimate.api_batches == 7 and estimate.max_attempts == 21
    assert estimate.by_model() == {LARGE: Decimal("0.13"), SMALL: Decimal("0.02")}
    assert estimate.to_dict()["api_batches"] == 7
