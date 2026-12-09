import numpy as np
import pytest

from app.evaluation.embedding.derivation import (
    MIN_COSINE,
    NORM_TOLERANCE,
    RANK_TIE_TOLERANCE,
    RANK_TOP_K,
    VALIDATION_SAMPLE_SIZE,
    DerivationError,
    DerivationValidationError,
    rank_neighbours,
    require_validated,
    select_validation_sample,
    shorten,
    validate_derivation,
)


def test_preregistered_tolerances() -> None:
    assert MIN_COSINE == 0.999
    assert NORM_TOLERANCE == 1e-3
    assert RANK_TOP_K == 5
    assert RANK_TIE_TOLERANCE == 1e-4
    assert VALIDATION_SAMPLE_SIZE == 20


def test_shorten_keeps_the_first_values_and_normalises() -> None:
    vector = np.array([3.0, 4.0, 12.0, 84.0])
    short = shorten(vector, 2)
    assert short == pytest.approx([0.6, 0.8])
    assert np.linalg.norm(short) == pytest.approx(1.0)


def test_shorten_normalises_even_when_the_input_was_already_unit_length() -> None:
    unit = np.array([1.0, 2.0, 2.0, 4.0]) / 5.0
    short = shorten(unit, 3)
    assert np.linalg.norm(short) == pytest.approx(1.0)
    assert short == pytest.approx(np.array([1.0, 2.0, 2.0]) / 3.0)


@pytest.mark.parametrize(
    "vector",
    [np.zeros(4), np.array([0.0, 0.0, 0.0, 1.0]), np.array([np.nan, 1, 1, 1]), np.ones(2)],
)
def test_shorten_rejects_unusable_input(vector: np.ndarray) -> None:
    with pytest.raises(DerivationError):
        shorten(vector, 3)


def test_validation_sample_is_deterministic_deduplicated_and_order_independent() -> None:
    texts = [f"text number {n}" for n in range(40)] + ["text number 3"]
    first = select_validation_sample(texts, 20)
    assert len(first) == 20 and len(set(first)) == 20
    assert first == select_validation_sample(list(reversed(texts)), 20)
    assert select_validation_sample(texts[:5], 20) == select_validation_sample(texts[:5], 5)


def _planar(angle_degrees: float) -> np.ndarray:
    radians = np.radians(angle_degrees)
    return np.array([np.cos(radians), np.sin(radians), 0.0])


def test_identical_vectors_pass_every_criterion() -> None:
    rng = np.random.default_rng(0)
    derived = rng.normal(size=(8, 16))
    derived /= np.linalg.norm(derived, axis=1, keepdims=True)
    result = validate_derivation(tuple(f"t{n}" for n in range(8)), derived, derived.copy(), top_k=3)
    assert result.passed and result.min_cosine == pytest.approx(1.0)
    assert result.ranking_mismatches == 0 and result.max_norm_error < 1e-12


def test_a_low_cosine_fails_the_cosine_criterion() -> None:
    derived = np.array([_planar(0), _planar(40), _planar(80)])
    api = np.array([_planar(0), _planar(40), _planar(100)])  # last one 20 degrees off: cos ~0.94
    result = validate_derivation(("a", "b", "c"), derived, api, top_k=2)
    assert not result.cosine_ok and not result.passed
    assert result.min_cosine < MIN_COSINE


def test_a_wrong_norm_fails_the_norm_criterion() -> None:
    derived = np.array([_planar(0), _planar(40), _planar(80)])
    api = derived.copy()
    api[1] *= 1.002  # norm error 0.002 > 0.001, cosine unchanged
    result = validate_derivation(("a", "b", "c"), derived, api, top_k=2)
    assert result.cosine_ok and not result.norm_ok and not result.passed


def test_a_real_ranking_change_fails_even_when_every_cosine_is_high() -> None:
    # query at 0 degrees; neighbours at 2.56 and 3.62 degrees (cosine 0.999 and 0.998 with the
    # query) swap order in the API vectors; each vector still has cosine > 0.999 with its twin.
    derived = np.array([_planar(0), _planar(2.56), _planar(3.62)])
    api = np.array([_planar(0), _planar(3.62), _planar(2.56)])
    result = validate_derivation(("q", "n1", "n2"), derived, api, top_k=2)
    assert result.ranking_mismatches >= 1 and not result.ranking_ok
    assert not result.passed


def test_a_swap_between_near_tied_neighbours_is_accepted() -> None:
    derived = np.array([_planar(0), _planar(10.0000), _planar(10.0040)])
    api = np.array([_planar(0), _planar(10.0040), _planar(10.0000)])
    # similarities to the query differ by ~1e-5 (< RANK_TIE_TOLERANCE): a tie, not a change
    result = validate_derivation(("q", "n1", "n2"), derived, api, top_k=2)
    assert result.ranking_ok


def test_ties_are_broken_by_identifier_not_by_input_position() -> None:
    sims = np.array([0.5, 0.9, 0.9, 0.9, 0.1])
    ids = ("e", "d", "b", "c", "a")
    assert rank_neighbours(sims, ids, 4) == ("b", "c", "d", "e")


def test_require_validated_stops_and_asks_for_approval() -> None:
    derived = np.array([_planar(0), _planar(40), _planar(80)])
    bad = np.array([_planar(0), _planar(40), _planar(100)])
    failing = validate_derivation(("a", "b", "c"), derived, bad, top_k=2, model="m")
    with pytest.raises(DerivationValidationError, match="approval.*1024|1024.*approval"):
        require_validated([failing])
    ok = validate_derivation(("a", "b", "c"), derived, derived.copy(), top_k=2, model="m")
    require_validated([ok])


def test_shape_mismatch_is_rejected() -> None:
    with pytest.raises(DerivationError):
        validate_derivation(("a", "b"), np.ones((2, 3)), np.ones((3, 3)), top_k=1)
