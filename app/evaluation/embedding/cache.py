"""Embedding cache with explicit identities.

An entry is addressed by the identity (provider, model as returned, requested and returned
dimension, encoding format, parameters, derivation) and the SHA-256 of the exact input text. The
text itself is never written. Native vectors, locally derived vectors and API-shortened validation
vectors have different identities and live in different directories.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from app.evaluation.embedding.derivation import DERIVATION_VERSION


class CacheError(Exception):
    """A cache entry is corrupt or does not fit its identity."""


@dataclass(frozen=True)
class EmbeddingIdentity:
    provider: str
    model: str
    requested_dimensions: int | None
    returned_dimensions: int
    encoding_format: str = "float"
    parameters: tuple[tuple[str, str], ...] = ()
    derivation: str = "native"

    def canonical(self) -> str:
        return json.dumps(
            {
                "provider": self.provider,
                "model": self.model,
                "requested_dimensions": self.requested_dimensions,
                "returned_dimensions": self.returned_dimensions,
                "encoding_format": self.encoding_format,
                "parameters": sorted(self.parameters),
                "derivation": self.derivation,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def digest(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()


def text_key(text: str) -> str:
    """The cache key of an input: its SHA-256 (the text itself is never stored)."""
    return hashlib.sha256(text.encode()).hexdigest()


def native_identity(provider: str, model: str, dimensions: int) -> EmbeddingIdentity:
    return EmbeddingIdentity(provider, model, None, dimensions, derivation="native")


def api_identity(provider: str, model: str, dimensions: int) -> EmbeddingIdentity:
    return EmbeddingIdentity(provider, model, dimensions, dimensions, derivation="api")


def derived_identity(source: EmbeddingIdentity, dimensions: int) -> EmbeddingIdentity:
    return EmbeddingIdentity(
        source.provider,
        source.model,
        None,
        dimensions,
        source.encoding_format,
        source.parameters,
        f"{DERIVATION_VERSION}:{source.digest()[:16]}",
    )


class EmbeddingCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, identity: EmbeddingIdentity, text: str) -> Path:
        return self._path_for_key(identity, text_key(text))

    def _path_for_key(self, identity: EmbeddingIdentity, key: str) -> Path:
        return self.root / identity.digest() / key[:2] / f"{key}.npy"

    def load_key(self, identity: EmbeddingIdentity, key: str) -> npt.NDArray[np.float64] | None:
        """The vector for an input's SHA-256, or None if absent. Corrupt entries raise."""
        path = self._path_for_key(identity, key)
        if not path.is_file():
            return None
        return self._read(path, identity)

    def get(self, identity: EmbeddingIdentity, text: str) -> npt.NDArray[np.float64] | None:
        return self.load_key(identity, text_key(text))

    def _read(self, path: Path, identity: EmbeddingIdentity) -> npt.NDArray[np.float64]:
        try:
            vector: npt.NDArray[np.float64] = np.asarray(
                np.load(path, allow_pickle=False), dtype=np.float64
            )
        except (OSError, ValueError, EOFError) as error:
            raise CacheError(f"corrupt cache entry {path.name}") from error
        if vector.shape != (identity.returned_dimensions,):
            raise CacheError(f"cache entry {path.name} has the wrong dimension {vector.shape}")
        if not np.all(np.isfinite(vector)):
            raise CacheError(f"cache entry {path.name} holds non-finite values")
        return vector

    def put(self, identity: EmbeddingIdentity, text: str, vector: npt.ArrayLike) -> None:
        values = np.asarray(vector, dtype=np.float32)
        if values.shape != (identity.returned_dimensions,):
            raise CacheError(
                f"vector has dimension {values.shape}, identity says {identity.returned_dimensions}"
            )
        path = self._path(identity, text)
        path.parent.mkdir(parents=True, exist_ok=True)
        marker = path.parents[1] / "identity.json"
        if not marker.exists():
            marker.write_text(identity.canonical(), encoding="utf-8")
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.save(handle, values, allow_pickle=False)
        os.replace(temporary, path)
