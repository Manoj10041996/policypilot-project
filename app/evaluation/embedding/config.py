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

    def config_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()


DEFAULT_CONFIG: Final = RunConfig()
