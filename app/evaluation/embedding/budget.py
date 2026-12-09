"""Cost estimation and budget enforcement for paid embedding calls.

Token counts before a call are an estimate (one token per four characters, rounded up, never
below one); after a call the provider's reported usage replaces the estimate. List prices are
provisional and must be confirmed on the provider's pricing page before an approval. The cap is
enforced here; the provider offers no hard cap that this code could promise.

* ``preflight`` runs before any request: the planned requests, every validation sample and every
  held-out question included, are priced and multiplied by ``1 + max_retries`` (the worst case in
  which every batch is repeated for every allowed retry). The run is refused if that exceeds the
  cap.
* ``reserve`` runs before each attempt: an attempt that would push the running total over the cap is
  refused and nothing is sent. A failed attempt stays charged at its estimate (the provider may
  have billed it); a successful one is settled at the reported usage.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import ceil
from typing import Final, Self

from app.core.config import Settings

DEFAULT_PRICES: Final[Mapping[str, Decimal]] = {
    "text-embedding-3-large": Decimal("0.13"),  # USD per 1M tokens, provisional list price
    "text-embedding-3-small": Decimal("0.02"),
}
MAX_INPUT_TOKENS: Final = 8191  # the provider's limit for one embedding input
_MILLION: Final = Decimal(1_000_000)


class BudgetError(Exception):
    """The budget cannot be checked or the plan is unusable."""


class BudgetExceededError(BudgetError):
    """The estimate or the running total would exceed the configured cap."""


class BudgetUnknownError(BudgetError):
    """The cost cannot be computed (for example a model without a known price)."""


def estimate_tokens(text: str) -> int:
    return max(1, ceil(len(text) / 4))


def token_cost(model: str, tokens: int, prices: Mapping[str, Decimal] = DEFAULT_PRICES) -> Decimal:
    price = prices.get(model)
    if price is None:
        raise BudgetUnknownError(
            f"no price known for model {model!r}; the budget cannot be checked"
        )
    return Decimal(tokens) * price / _MILLION


@dataclass(frozen=True)
class PlannedRequest:
    label: str
    model: str
    texts: int
    tokens: int
    batches: int


def plan_requests(
    label: str, model: str, texts: Sequence[str], *, batch_size: int
) -> PlannedRequest:
    if batch_size < 1:
        raise BudgetError("batch size must be positive")
    tokens = 0
    for text in texts:
        count = estimate_tokens(text)
        if count > MAX_INPUT_TOKENS:
            raise BudgetError(f"an input is too long for one embedding ({count} tokens)")
        tokens += count
    return PlannedRequest(label, model, len(texts), tokens, ceil(len(texts) / batch_size))


def plan_development_stage(
    *,
    chunk_texts: Sequence[str],
    question_texts: Sequence[str],
    validation_texts: Sequence[str],
    models: Sequence[str],
    batch_size: int,
) -> list[PlannedRequest]:
    plan: list[PlannedRequest] = []
    for model in models:
        plan.append(plan_requests("chunks", model, chunk_texts, batch_size=batch_size))
        plan.append(plan_requests("questions", model, question_texts, batch_size=batch_size))
        plan.append(plan_requests("validation", model, validation_texts, batch_size=batch_size))
    return plan


def plan_confirmation_stage(
    question_texts: Sequence[str], *, model: str, batch_size: int
) -> list[PlannedRequest]:
    return [plan_requests("held-out questions", model, question_texts, batch_size=batch_size)]


@dataclass(frozen=True)
class BudgetEstimate:
    nominal: Decimal
    worst_case: Decimal
    cap: Decimal | None
    max_retries: int
    requests: tuple[PlannedRequest, ...]

    @property
    def api_batches(self) -> int:
        """API requests if nothing fails: every request group is sent in batches."""
        return sum(r.batches for r in self.requests)

    @property
    def max_attempts(self) -> int:
        """API requests in the worst case: every batch attempted ``1 + max_retries`` times."""
        return self.api_batches * (1 + self.max_retries)

    def by_model(self, prices: Mapping[str, Decimal] = DEFAULT_PRICES) -> dict[str, Decimal]:
        costs: dict[str, Decimal] = {}
        for r in self.requests:
            costs[r.model] = costs.get(r.model, Decimal(0)) + token_cost(r.model, r.tokens, prices)
        return costs

    def to_dict(self) -> dict[str, object]:
        return {
            "api_batches": self.api_batches,
            "max_attempts": self.max_attempts,
            "nominal": float(self.nominal),
            "worst_case": float(self.worst_case),
            "cap": None if self.cap is None else float(self.cap),
            "max_retries": self.max_retries,
            "request_groups": [
                {
                    "label": r.label,
                    "model": r.model,
                    "texts": r.texts,
                    "tokens": r.tokens,
                    "batches": r.batches,
                }
                for r in self.requests
            ],
        }


def estimate_plan(
    plan: Sequence[PlannedRequest],
    *,
    max_retries: int,
    prices: Mapping[str, Decimal] = DEFAULT_PRICES,
    cap: Decimal | None = None,
) -> BudgetEstimate:
    """Price a plan without any cap check; the worst case repeats every batch for every retry."""
    nominal = sum((token_cost(r.model, r.tokens, prices) for r in plan), start=Decimal(0))
    return BudgetEstimate(nominal, nominal * (1 + max_retries), cap, max_retries, tuple(plan))


class BudgetGuard:
    def __init__(
        self,
        cap: Decimal,
        *,
        prices: Mapping[str, Decimal] = DEFAULT_PRICES,
        max_retries: int = 2,
    ) -> None:
        if cap <= 0:
            raise ValueError("the budget cap must be a positive amount")
        if max_retries < 0:
            raise ValueError("retries cannot be negative")
        self.cap = cap
        self.max_retries = max_retries
        self._prices = prices
        self.spent = Decimal(0)
        self.attempts = 0

    @classmethod
    def from_settings(
        cls, settings: Settings, *, prices: Mapping[str, Decimal] = DEFAULT_PRICES
    ) -> Self:
        return cls(settings.require_run_budget(), prices=prices, max_retries=settings.max_retries)

    def preflight(self, plan: Sequence[PlannedRequest]) -> BudgetEstimate:
        estimate = estimate_plan(
            plan, max_retries=self.max_retries, prices=self._prices, cap=self.cap
        )
        if estimate.worst_case > self.cap:
            raise BudgetExceededError(
                f"the worst case ({estimate.worst_case} USD with {self.max_retries} retries) "
                f"exceeds the cap ({self.cap} USD); nothing was sent"
            )
        return estimate

    def reserve(self, model: str, estimated_tokens: int) -> None:
        cost = token_cost(model, estimated_tokens, self._prices)
        if self.spent + cost > self.cap:
            raise BudgetExceededError(
                f"the next request would exceed the cap ({self.spent + cost} > {self.cap} USD); "
                "nothing further was sent"
            )
        self.spent += cost
        self.attempts += 1

    def settle(self, model: str, *, estimated_tokens: int, actual_tokens: int) -> None:
        self.spent += token_cost(model, actual_tokens, self._prices) - token_cost(
            model, estimated_tokens, self._prices
        )
