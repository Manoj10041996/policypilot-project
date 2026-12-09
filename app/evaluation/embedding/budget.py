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

import base64
import hashlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import ceil
from pathlib import Path
from typing import Final, Self

import tiktoken

from app.core.config import Settings
from app.evaluation.embedding.gate import CL100K_SHA256
from app.evaluation.embedding.spend import SpendLedger

DEFAULT_PRICES: Final[Mapping[str, Decimal]] = {
    "text-embedding-3-large": Decimal("0.13"),  # USD per 1M tokens, provisional list price
    "text-embedding-3-small": Decimal("0.02"),
}
MAX_INPUT_TOKENS: Final = 8191  # the provider's limit for one embedding input
_MILLION: Final = Decimal(1_000_000)


class BudgetError(Exception):
    """The budget cannot be checked or the plan is unusable."""


class TokenizerUnavailableError(BudgetError):
    """The verified tokenizer vocabulary is missing or does not match; nothing is downloaded."""


class BudgetExceededError(BudgetError):
    """The estimate or the running total would exceed the configured cap."""


class BudgetUnknownError(BudgetError):
    """The cost cannot be computed (for example a model without a known price)."""


def estimate_tokens(text: str) -> int:
    return max(1, ceil(len(text) / 4))


DEFAULT_VOCAB: Final = Path("artifacts/embedding_eval/tokenizer/cl100k_base.tiktoken")
CL100K_PATTERN: Final = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+"""
    r"""|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
)


def exact_token_counter(
    vocab_path: Path = DEFAULT_VOCAB, expected_sha256: str = CL100K_SHA256
) -> Callable[[str], int]:
    """Exact ``cl100k_base`` token counts from a local, hash-verified vocabulary file.

    The one-time download is a separate, approved step. This function reads the local file only,
    refuses on a missing file or a hash mismatch, and never touches the network (it builds the
    encoding itself instead of letting ``tiktoken`` fetch anything).
    """
    try:
        data = vocab_path.read_bytes()
    except OSError as error:
        raise TokenizerUnavailableError(
            f"the tokenizer vocabulary {vocab_path.name} is not available locally"
        ) from error
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise TokenizerUnavailableError(f"{vocab_path.name} does not match the verified SHA-256")
    ranks = {
        base64.b64decode(token): int(rank)
        for token, rank in (line.split() for line in data.splitlines() if line)
    }
    encoding = tiktoken.Encoding(
        name="cl100k_base", pat_str=CL100K_PATTERN, mergeable_ranks=ranks, special_tokens={}
    )
    return lambda text: max(1, len(encoding.encode(text)))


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
    label: str,
    model: str,
    texts: Sequence[str],
    *,
    batch_size: int,
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> PlannedRequest:
    if batch_size < 1:
        raise BudgetError("batch size must be positive")
    tokens = 0
    for text in texts:
        count = count_tokens(text)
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
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> list[PlannedRequest]:
    plan: list[PlannedRequest] = []
    for model in models:
        for label, texts in (
            ("chunks", chunk_texts),
            ("questions", question_texts),
            ("validation", validation_texts),
        ):
            plan.append(
                plan_requests(label, model, texts, batch_size=batch_size, count_tokens=count_tokens)
            )
    return plan


def plan_confirmation_stage(
    question_texts: Sequence[str],
    *,
    model: str,
    batch_size: int,
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> list[PlannedRequest]:
    return [
        plan_requests(
            "held-out questions",
            model,
            question_texts,
            batch_size=batch_size,
            count_tokens=count_tokens,
        )
    ]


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


class CalibrationError(BudgetError):
    """The first batch showed that the token estimate is too low to continue safely."""


class Calibration:
    """Reserve extra for the first batch of each model and stop if the estimate was too low.

    The reservation is ``first_batch_factor`` times the estimate; if the reported usage then exceeds
    the estimate by more than ``max_ratio`` the run stops before the next batch, so the remaining
    plan can be re-estimated and re-approved. Exact local token counting is the proper fix.
    """

    def __init__(
        self, first_batch_factor: Decimal = Decimal("1.5"), max_ratio: Decimal = Decimal("1.3")
    ):
        self.first_batch_factor = first_batch_factor
        self.max_ratio = max_ratio
        self._observed: dict[str, Decimal] = {}

    def reserve_tokens(self, model: str, estimated: int) -> int:
        if model in self._observed:
            return estimated
        return int(
            (Decimal(estimated) * self.first_batch_factor).to_integral_value(
                rounding="ROUND_CEILING"
            )
        )

    def observe(self, model: str, estimated: int, actual: int) -> None:
        if model in self._observed or estimated <= 0:
            return
        ratio = Decimal(actual) / Decimal(estimated)
        self._observed[model] = ratio
        if ratio > self.max_ratio:
            raise CalibrationError(
                f"the first {model} batch used {actual} tokens against an estimate of {estimated} "
                f"(ratio {ratio:.2f} > {self.max_ratio}); stopped before the next batch, "
                "re-estimate and request approval again"
            )


class BudgetGuard:
    """Enforces the cumulative cap (and an optional per-stage cap) before every attempt.

    With a ``SpendLedger`` the running total is the ledger's, so it is cumulative across stages and
    resumed runs and survives restarts; without one it is in memory (offline tests, dry runs).
    """

    def __init__(
        self,
        cap: Decimal,
        *,
        prices: Mapping[str, Decimal] = DEFAULT_PRICES,
        max_retries: int = 2,
        ledger: SpendLedger | None = None,
        stage: str = "run",
        stage_cap: Decimal | None = None,
    ) -> None:
        if cap <= 0:
            raise ValueError("the budget cap must be a positive amount")
        if max_retries < 0:
            raise ValueError("retries cannot be negative")
        if stage_cap is not None and stage_cap <= 0:
            raise ValueError("the stage cap must be a positive amount")
        self.cap = cap
        self.max_retries = max_retries
        self.stage = stage
        self.stage_cap = stage_cap
        self._prices = prices
        self._ledger = ledger
        self._spent = Decimal(0)
        self._stage_spent = Decimal(0)
        self._attempts = 0
        self._kinds: Counter[str] = Counter()
        self._last_attempt: int | None = None

    @classmethod
    def from_settings(
        cls, settings: Settings, *, prices: Mapping[str, Decimal] = DEFAULT_PRICES
    ) -> Self:
        return cls(settings.require_run_budget(), prices=prices, max_retries=settings.max_retries)

    @property
    def spent(self) -> Decimal:
        return self._ledger.total() if self._ledger else self._spent

    @property
    def stage_spent(self) -> Decimal:
        return self._ledger.stage_total(self.stage) if self._ledger else self._stage_spent

    @property
    def attempts(self) -> int:
        return self._attempts

    @property
    def ledger_seq(self) -> int:
        """The ledger's latest record number (0 without a ledger), noted in the run journal."""
        return self._ledger.seq if self._ledger else 0

    def preflight(self, plan: Sequence[PlannedRequest]) -> BudgetEstimate:
        estimate = estimate_plan(
            plan, max_retries=self.max_retries, prices=self._prices, cap=self.cap
        )
        if self.spent + estimate.worst_case > self.cap:
            raise BudgetExceededError(
                f"the worst case ({estimate.worst_case} USD with {self.max_retries} retries) plus "
                f"{self.spent} USD already spent exceeds the cap ({self.cap} USD); nothing was sent"
            )
        if self.stage_cap is not None and self.stage_spent + estimate.worst_case > self.stage_cap:
            raise BudgetExceededError(
                f"the worst case ({estimate.worst_case} USD) exceeds the {self.stage} stage cap "
                f"({self.stage_cap} USD); nothing was sent"
            )
        return estimate

    def attempts_by_kind(self) -> dict[str, int]:
        """Attempts made by this guard, e.g. ``{"embedding": 4, "lookup": 2}``."""
        return dict(self._kinds)

    def reserve(self, model: str, estimated_tokens: int, kind: str = "embedding") -> int:
        """Charge one attempt at its estimate *before* it is sent; returns the attempt id."""
        cost = token_cost(model, estimated_tokens, self._prices)
        if self.spent + cost > self.cap:
            raise BudgetExceededError(
                f"the next request would exceed the cap ({self.spent + cost} > {self.cap} USD); "
                "nothing further was sent"
            )
        if self.stage_cap is not None and self.stage_spent + cost > self.stage_cap:
            raise BudgetExceededError(
                f"the next request would exceed the {self.stage} stage cap "
                f"({self.stage_spent + cost} > {self.stage_cap} USD); nothing further was sent"
            )
        if self._ledger is not None:
            attempt = self._ledger.reserve(self.stage, model, estimated_tokens, cost, kind)
        else:
            self._spent += cost
            self._stage_spent += cost
            attempt = self._attempts + 1
        self._attempts += 1
        self._kinds[kind] += 1
        self._last_attempt = attempt
        return attempt

    def settle(
        self,
        model: str,
        *,
        estimated_tokens: int,
        actual_tokens: int,
        attempt: int | None = None,
    ) -> None:
        """Replace an attempt's estimate with the usage the provider reported."""
        actual = token_cost(model, actual_tokens, self._prices)
        if self._ledger is not None:
            target = attempt if attempt is not None else self._last_attempt
            if target is None:
                raise BudgetError("there is no attempt to settle")
            self._ledger.settle(target, actual_tokens, actual)
        else:
            delta = actual - token_cost(model, estimated_tokens, self._prices)
            self._spent += delta
            self._stage_spent += delta
