"""A deterministic offline embedding client for tests and dry runs. It makes no network calls.

Each text becomes the normalised sum of pseudo-random per-token vectors (seeded by model and
token), so texts that share words are close; this is enough to exercise retrieval and metrics.
Asking for fewer dimensions truncates and renormalises, exactly the derivation being validated;
``drift`` deliberately breaks that for failure tests. Results from this client are never system
scores.
"""

import hashlib
import re
from collections.abc import Mapping
from math import ceil

import numpy as np
import numpy.typing as npt

from app.evaluation.embedding.budget import estimate_tokens
from app.evaluation.embedding.client import (
    EmbeddingRequest,
    EmbeddingResponse,
    TransientEmbeddingError,
)

_TOKEN = re.compile(r"[a-z0-9]+")


def _seed(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256("\0".join(parts).encode()).digest()[:8], "big")


def _unit(vector: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return vector / np.linalg.norm(vector)


class FakeEmbeddingClient:
    is_fake = True

    def __init__(
        self,
        native_dimensions: Mapping[str, int],
        *,
        token_multiplier: float = 1.0,
        fail_calls: set[int] | None = None,
        drift: float = 0.0,
    ) -> None:
        self.native_dimensions = dict(native_dimensions)
        self.token_multiplier = token_multiplier
        self.fail_calls = fail_calls or set()
        self.drift = drift
        self.requests: list[EmbeddingRequest] = []

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        call = len(self.requests)
        self.requests.append(request)
        if call in self.fail_calls:
            raise TransientEmbeddingError("injected transient failure")
        native = self.native_dimensions[request.model]
        vectors = [
            self._vector(request.model, text, native, request.dimensions) for text in request.inputs
        ]
        tokens = ceil(sum(estimate_tokens(t) for t in request.inputs) * self.token_multiplier)
        return EmbeddingResponse(request.model, np.array(vectors), tokens)

    def _vector(
        self, model: str, text: str, native: int, dimensions: int | None
    ) -> npt.NDArray[np.float64]:
        tokens = _TOKEN.findall(text.lower()) or [text]
        total = np.zeros(native)
        for token in tokens:
            total += np.random.default_rng(_seed(model, token)).normal(size=native)
        vector = _unit(total)
        if dimensions is None:
            return vector
        shortened = _unit(vector[:dimensions])
        if self.drift:
            noise = np.random.default_rng(_seed(model, text, "drift")).normal(size=dimensions)
            shortened = _unit(shortened + self.drift * _unit(noise))
        return shortened
