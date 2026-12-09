"""Run configuration: candidates, the two paid embedding runs and the fixed parameters."""

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Final

from app.evaluation.embedding.chunking import (
    CHUNKER_VERSION,
    DEFAULT_OVERLAP_CHARS,
    DEFAULT_TARGET_CHARS,
)
from app.evaluation.embedding.derivation import (
    DERIVATION_VERSION,
    RANK_TOP_K,
    VALIDATION_SAMPLE_SIZE,
)
from app.evaluation.embedding.labels import LABEL_VERSION

LARGE: Final = "text-embedding-3-large"
SMALL: Final = "text-embedding-3-small"


IDENTITY_EXCLUDED: Final = ("direct_models", "direct_fallback_models")


def execution_hash_of(config: dict[str, object]) -> str:
    """Hash of the *whole* configuration, including the fields the identity hash leaves out."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def generation_for(config: dict[str, object], candidate_id: str) -> str:
    """How a candidate's vectors are produced: ``native``, ``direct`` (API at the index dimension)
    or ``derived`` (shortened locally). Works on a recorded configuration dictionary."""
    candidates = {c["id"]: c for c in config["candidates"]}  # type: ignore[attr-defined]
    runs = {r["model"]: r["native_dimensions"] for r in config["runs"]}  # type: ignore[attr-defined]
    candidate = candidates[candidate_id]
    if candidate["dimensions"] == runs[candidate["model"]]:
        return "native"
    indexed = candidate_id in config["index_candidate_ids"]  # type: ignore[operator]
    if indexed and candidate["model"] in config["direct_models"]:  # type: ignore[operator]
        return "direct"
    return "derived"


@dataclass(frozen=True)
class RunSpec:
    """A paid embedding run: one model at its native dimension."""

    model: str
    native_dimensions: int


@dataclass(frozen=True)
class Candidate:
    id: str
    model: str
    dimensions: int


@dataclass(frozen=True)
class RunConfig:
    provider: str = "openai"
    runs: tuple[RunSpec, ...] = (RunSpec(LARGE, 3072), RunSpec(SMALL, 1536))
    candidates: tuple[Candidate, ...] = (
        Candidate("A", LARGE, 1024),
        Candidate("B", SMALL, 1024),
        Candidate("C", LARGE, 3072),
        Candidate("D", SMALL, 1536),
    )
    index_candidate_ids: tuple[str, ...] = ("A", "B")  # the candidates that fit the 1024 index
    # Plan revision 2 (user approval after the derivation check failed for the large model): the
    # index candidates of these models are requested from the API with ``dimensions=1024`` and
    # scored from those vectors. The derivation check is still run and reported.
    direct_models: tuple[str, ...] = (LARGE,)
    # Direct requests only if the derivation check of that model fails (never otherwise).
    direct_fallback_models: tuple[str, ...] = (SMALL,)
    chunk_target_chars: int = DEFAULT_TARGET_CHARS
    chunk_overlap_chars: int = DEFAULT_OVERLAP_CHARS
    batch_size: int = 100
    top_k: int = 20
    validation_size: int = VALIDATION_SAMPLE_SIZE
    validation_top_k: int = RANK_TOP_K
    bootstrap_resamples: int = 1000
    bootstrap_seed: int = 20261209

    def native_dimensions(self, model: str) -> int:
        for run in self.runs:
            if run.model == model:
                return run.native_dimensions
        raise KeyError(model)

    def to_dict(self) -> dict[str, object]:
        return {
            **asdict(self),
            "chunker_version": CHUNKER_VERSION,
            "label_version": LABEL_VERSION,
            "derivation_version": DERIVATION_VERSION,
        }

    def execution_hash(self) -> str:
        return execution_hash_of(self.to_dict())

    def generation(self, candidate_id: str) -> str:
        return generation_for(self.to_dict(), candidate_id)

    def config_hash(self) -> str:
        """Identity hash. The two direct-request fields are excluded on purpose: they change how
        index candidates are obtained, not what is compared, and the experiment identity (ledger,
        journal, cache) must stay the same across the plan revision. The revision is bound by the
        approval's plan, recorded in the manifest and disclosed in the report."""
        data = self.to_dict()
        for key in IDENTITY_EXCLUDED:
            del data[key]
        blob = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()


DEFAULT_CONFIG: Final = RunConfig()
