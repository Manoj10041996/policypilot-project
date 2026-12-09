"""The pre-registered decision rule. It recommends; it never selects by default.

Thresholds are provisional and fixed before any run. Differences are in percentage points of
Recall@10 on the development split; ``Interval`` is the seeded paired-bootstrap 95% interval.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from app.evaluation.embedding.metrics import Interval

MEANINGFUL_IMPROVEMENT_PP: Final = 3.0
ACCEPTABLE_LOSS_PP: Final = 2.0
HELDOUT_DROP_TRIGGER_PP: Final = 10.0
WEAK_RECALL20: Final = 0.85


class Verdict(StrEnum):
    B_BETTER = "small_meaningfully_better"
    B_ACCEPTABLE = "small_within_acceptable_loss"
    A_BETTER = "large_meaningfully_better"
    INCONCLUSIVE = "inconclusive"


class DimensionVerdict(StrEnum):
    MEANINGFUL_LOSS = "meaningful_loss"
    ACCEPTABLE = "acceptable"
    INCONCLUSIVE = "inconclusive"

    @property
    def escalate(self) -> bool:
        return self is not DimensionVerdict.ACCEPTABLE


def classify_small_vs_large(delta: Interval) -> Verdict:
    """``delta`` is mean(B) - mean(A): the small model minus the large one, both at 1024."""
    if delta.point_pp >= MEANINGFUL_IMPROVEMENT_PP and delta.lower_pp > 0:
        return Verdict.B_BETTER
    if delta.point_pp <= -ACCEPTABLE_LOSS_PP and delta.upper_pp < 0:
        return Verdict.A_BETTER
    if delta.lower_pp >= -ACCEPTABLE_LOSS_PP:
        return Verdict.B_ACCEPTABLE
    return Verdict.INCONCLUSIVE


def classify_dimension_loss(gain_from_full_dimensions: Interval) -> DimensionVerdict:
    """The interval is mean(full-dimension model) - mean(its 1024-dimension version)."""
    gain = gain_from_full_dimensions
    if gain.point_pp >= ACCEPTABLE_LOSS_PP and gain.lower_pp > 0:
        return DimensionVerdict.MEANINGFUL_LOSS
    if gain.upper_pp < ACCEPTABLE_LOSS_PP:
        return DimensionVerdict.ACCEPTABLE
    return DimensionVerdict.INCONCLUSIVE


def weak_retrieval(recall20: Mapping[str, float]) -> bool:
    return all(value < WEAK_RECALL20 for value in recall20.values())


def heldout_investigation_needed(development_recall10: float, heldout_recall10: float) -> bool:
    return round((development_recall10 - heldout_recall10) * 100, 9) > HELDOUT_DROP_TRIGGER_PP


@dataclass(frozen=True)
class Recommendation:
    candidate: str | None
    text: str


def recommend(verdict: Verdict) -> Recommendation:
    if verdict is Verdict.B_BETTER:
        return Recommendation("B", "Small at 1024 is meaningfully better: recommend B.")
    if verdict is Verdict.B_ACCEPTABLE:
        return Recommendation(
            "B",
            "Small at 1024 is within the acceptable loss margin of large: recommend the cheaper B.",
        )
    if verdict is Verdict.A_BETTER:
        return Recommendation("A", "Large at 1024 is meaningfully better: recommend A.")
    return Recommendation(
        None,
        "Inconclusive: the interval is too wide to show that small is better or acceptably close. "
        "The large model is not selected by default; report this and decide with the user.",
    )
