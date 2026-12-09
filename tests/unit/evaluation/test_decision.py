import pytest

from app.evaluation.embedding.decision import (
    ACCEPTABLE_LOSS_PP,
    HELDOUT_DROP_TRIGGER_PP,
    MEANINGFUL_IMPROVEMENT_PP,
    WEAK_RECALL20,
    DimensionVerdict,
    Verdict,
    classify_dimension_loss,
    classify_small_vs_large,
    heldout_investigation_needed,
    recommend,
    weak_retrieval,
)
from app.evaluation.embedding.metrics import Interval


def _i(point: float, lower: float, upper: float) -> Interval:
    return Interval(point=point, lower=lower, upper=upper, n=77, resamples=1000)


def test_preregistered_thresholds() -> None:
    assert (MEANINGFUL_IMPROVEMENT_PP, ACCEPTABLE_LOSS_PP) == (3.0, 2.0)
    assert HELDOUT_DROP_TRIGGER_PP == 10.0 and WEAK_RECALL20 == 0.85


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        (_i(0.03, 0.001, 0.06), Verdict.B_BETTER),  # +3 pp exactly, interval above zero
        (_i(0.0299, 0.001, 0.06), Verdict.B_ACCEPTABLE),  # below +3: not meaningfully better
        (_i(0.05, 0.0, 0.10), Verdict.B_ACCEPTABLE),  # interval touches zero: not "better"
        (_i(0.0, -0.02, 0.02), Verdict.B_ACCEPTABLE),  # lower bound exactly -2 pp
        (_i(0.0, -0.0201, 0.02), Verdict.INCONCLUSIVE),  # lower bound just under -2 pp
        (_i(-0.03, -0.06, -0.001), Verdict.A_BETTER),  # at least 2 pp worse, upper < 0
        (_i(-0.03, -0.06, 0.0), Verdict.INCONCLUSIVE),  # upper bound reaches zero
        (_i(-0.01, -0.05, 0.03), Verdict.INCONCLUSIVE),  # too wide to say
    ],
)
def test_small_versus_large_classification(interval: Interval, expected: Verdict) -> None:
    assert classify_small_vs_large(interval) is expected


@pytest.mark.parametrize(
    ("gain", "expected"),
    [
        (_i(0.02, 0.001, 0.05), DimensionVerdict.MEANINGFUL_LOSS),
        (_i(0.02, 0.0, 0.05), DimensionVerdict.INCONCLUSIVE),  # interval includes zero
        (_i(0.005, -0.01, 0.0199), DimensionVerdict.ACCEPTABLE),  # upper bound below 2 pp
        (_i(0.005, -0.01, 0.02), DimensionVerdict.INCONCLUSIVE),  # upper bound exactly 2 pp
        (_i(0.0, -0.01, 0.01), DimensionVerdict.ACCEPTABLE),
    ],
)
def test_dimension_loss_classification_and_escalation(
    gain: Interval, expected: DimensionVerdict
) -> None:
    verdict = classify_dimension_loss(gain)
    assert verdict is expected
    assert verdict.escalate is (expected is not DimensionVerdict.ACCEPTABLE)


def test_weak_retrieval_needs_every_candidate_below_the_bar() -> None:
    assert weak_retrieval({"A": 0.8, "B": 0.84, "C": 0.8, "D": 0.8})
    assert not weak_retrieval({"A": 0.8, "B": 0.85, "C": 0.8, "D": 0.8})


def test_heldout_drop_is_an_investigation_trigger_only_beyond_ten_points() -> None:
    assert heldout_investigation_needed(0.80, 0.6999)
    assert not heldout_investigation_needed(0.80, 0.70)
    assert not heldout_investigation_needed(0.80, 0.95)


def test_recommendation_never_selects_by_default() -> None:
    assert recommend(Verdict.B_BETTER).candidate == "B"
    assert recommend(Verdict.B_ACCEPTABLE).candidate == "B"
    assert recommend(Verdict.A_BETTER).candidate == "A"
    inconclusive = recommend(Verdict.INCONCLUSIVE)
    assert inconclusive.candidate is None and "inconclusive" in inconclusive.text.lower()
    assert "not" in inconclusive.text.lower() and "large" in inconclusive.text.lower()
