"""Local shortening of embeddings (first values, then L2 normalisation) and its validation.

OpenAI documents manual shortening followed by normalisation as equivalent to requesting fewer
dimensions. Before trusting that, 20 texts per model are also embedded through the API with
``dimensions=1024`` and compared. The acceptance criteria are fixed here, before any run:

1. cosine(derived, API) >= ``MIN_COSINE`` for every sampled text (the minimum is reported);
2. both vectors have a norm within ``NORM_TOLERANCE`` of 1;
3. ranking consistency: using each sampled text as a query against the other texts, the top
   ``RANK_TOP_K`` neighbours (similarity rounded to 9 decimals, ties broken by text id) must agree
   in order, except that two neighbours whose API similarities differ by less than
   ``RANK_TIE_TOLERANCE`` count as tied and may swap.

If any criterion fails the run stops and approval is sought for direct 1024-dimensional requests.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

MIN_COSINE: Final = 0.999
NORM_TOLERANCE: Final = 1e-3
RANK_TOP_K: Final = 5
RANK_TIE_TOLERANCE: Final = 1e-4
VALIDATION_SAMPLE_SIZE: Final = 20
DERIVATION_VERSION: Final = "truncate-normalise/v1"
_Matrix = npt.NDArray[np.float64]


class DerivationError(Exception):
    """A vector cannot be shortened or compared."""


class DerivationValidationError(Exception):
    """The locally derived vectors disagree with the API's own shortened vectors."""


def shorten(vector: npt.ArrayLike, dimensions: int) -> npt.NDArray[np.float64]:
    values = np.asarray(vector, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] < dimensions or dimensions < 1:
        raise DerivationError(f"cannot shorten a vector of shape {values.shape} to {dimensions}")
    head = values[:dimensions]
    if not np.all(np.isfinite(head)):
        raise DerivationError("the vector holds non-finite values")
    norm = float(np.linalg.norm(head))
    if norm == 0.0:
        raise DerivationError("the shortened vector has zero length and cannot be normalised")
    return head / norm


def select_validation_sample(texts: Sequence[str], size: int = VALIDATION_SAMPLE_SIZE) -> list[str]:
    """Distinct texts in SHA-256 order: independent of input order, identical on every run."""
    unique = sorted(set(texts), key=lambda t: (hashlib.sha256(t.encode()).hexdigest(), t))
    return unique[:size]


def rank_neighbours(similarities: _Matrix, ids: Sequence[str], top_k: int) -> tuple[str, ...]:
    rounded = np.round(np.asarray(similarities, dtype=np.float64), 9)
    order = sorted(range(len(ids)), key=lambda i: (-float(rounded[i]), ids[i]))
    return tuple(ids[i] for i in order[:top_k])


@dataclass(frozen=True)
class DerivationValidation:
    model: str
    samples: int
    min_cosine: float
    max_norm_error: float
    ranking_mismatches: int
    cosine_ok: bool
    norm_ok: bool
    ranking_ok: bool

    @property
    def passed(self) -> bool:
        return self.cosine_ok and self.norm_ok and self.ranking_ok

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "samples": self.samples,
            "min_cosine": self.min_cosine,
            "max_norm_error": self.max_norm_error,
            "ranking_mismatches": self.ranking_mismatches,
            "cosine_ok": self.cosine_ok,
            "norm_ok": self.norm_ok,
            "ranking_ok": self.ranking_ok,
            "passed": self.passed,
        }


def validate_derivation(
    ids: Sequence[str],
    derived: npt.ArrayLike,
    api: npt.ArrayLike,
    *,
    top_k: int = RANK_TOP_K,
    model: str = "",
) -> DerivationValidation:
    left = np.asarray(derived, dtype=np.float64)
    right = np.asarray(api, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2 or left.shape[0] != len(ids):
        raise DerivationError("derived and API vectors must be matching (texts x dimensions)")
    count = left.shape[0]
    norms_left, norms_right = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
    cosines = np.sum(left * right, axis=1) / (norms_left * norms_right)
    norm_error = float(max(np.abs(norms_left - 1).max(), np.abs(norms_right - 1).max()))
    sims_left = (left / norms_left[:, None]) @ (left / norms_left[:, None]).T
    sims_right = (right / norms_right[:, None]) @ (right / norms_right[:, None]).T
    k = min(top_k, count - 1)
    mismatches = 0
    for row in range(count):
        others = [i for i in range(count) if i != row]
        other_ids = [ids[i] for i in others]
        by_derived = rank_neighbours(sims_left[row, others], other_ids, k)
        by_api = rank_neighbours(sims_right[row, others], other_ids, k)
        api_similarity = {ids[i]: sims_right[row, i] for i in others}
        for chosen, expected in zip(by_derived, by_api, strict=True):
            if chosen != expected and (
                abs(api_similarity[chosen] - api_similarity[expected]) >= RANK_TIE_TOLERANCE
            ):
                mismatches += 1
                break
    min_cosine = float(cosines.min())
    return DerivationValidation(
        model=model,
        samples=count,
        min_cosine=min_cosine,
        max_norm_error=norm_error,
        ranking_mismatches=mismatches,
        cosine_ok=min_cosine >= MIN_COSINE,
        norm_ok=norm_error <= NORM_TOLERANCE,
        ranking_ok=mismatches == 0,
    )


def require_validated(results: Sequence[DerivationValidation]) -> None:
    failed = [r for r in results if not r.passed]
    if failed:
        detail = "; ".join(
            f"{r.model or 'model'}: min cosine {r.min_cosine:.6f}, norm error "
            f"{r.max_norm_error:.2e}, ranking mismatches {r.ranking_mismatches}"
            for r in failed
        )
        raise DerivationValidationError(
            f"Derived 1024-dimension vectors failed validation ({detail}). Stop: seek approval for "
            "direct 1024-dimensional API requests."
        )
