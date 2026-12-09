import dataclasses
from pathlib import Path

import numpy as np
import pytest

from app.evaluation.embedding.cache import (
    CacheError,
    EmbeddingCache,
    EmbeddingIdentity,
    api_identity,
    derived_identity,
    native_identity,
)

NATIVE = native_identity("openai", "text-embedding-3-large", 3072)


def test_identity_digest_is_stable_and_changes_with_every_element() -> None:
    assert NATIVE.digest() == native_identity("openai", "text-embedding-3-large", 3072).digest()
    variants = [
        dataclasses.replace(NATIVE, provider="other"),
        dataclasses.replace(NATIVE, model="text-embedding-3-small"),
        dataclasses.replace(NATIVE, requested_dimensions=3072),
        dataclasses.replace(NATIVE, returned_dimensions=1536),
        dataclasses.replace(NATIVE, encoding_format="base64"),
        dataclasses.replace(NATIVE, parameters=(("user", "x"),)),
        dataclasses.replace(NATIVE, derivation="other"),
    ]
    digests = {v.digest() for v in variants} | {NATIVE.digest()}
    assert len(digests) == len(variants) + 1


def test_native_derived_and_api_1024_vectors_never_share_an_identity() -> None:
    api = api_identity("openai", "text-embedding-3-large", 1024)
    derived = derived_identity(NATIVE, 1024)
    assert len({NATIVE.digest(), api.digest(), derived.digest()}) == 3
    assert derived.returned_dimensions == api.returned_dimensions == 1024
    assert derived.derivation.startswith("truncate-normalise/")
    assert api.derivation == "api"
    assert NATIVE.derivation == "native"


def test_parameters_are_order_insensitive() -> None:
    a = dataclasses.replace(NATIVE, parameters=(("a", "1"), ("b", "2")))
    b = dataclasses.replace(NATIVE, parameters=(("b", "2"), ("a", "1")))
    assert a.digest() == b.digest()


def test_round_trip_miss_and_dimension_check(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "cache")
    identity = native_identity("openai", "m", 4)
    assert cache.get(identity, "hello") is None
    cache.put(identity, "hello", np.array([0.5, 0.5, 0.5, 0.5]))
    assert cache.get(identity, "hello") == pytest.approx([0.5, 0.5, 0.5, 0.5])
    assert cache.get(identity, "other text") is None
    with pytest.raises(CacheError, match="dimension"):
        cache.put(identity, "bad", np.ones(3))


def test_entries_of_other_identities_are_invisible(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "cache")
    a = native_identity("openai", "m", 4)
    cache.put(a, "hello", np.ones(4))
    assert cache.get(dataclasses.replace(a, model="n"), "hello") is None
    assert cache.get(api_identity("openai", "m", 4), "hello") is None


def test_cache_never_stores_the_input_text(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "cache")
    identity = native_identity("openai", "m", 4)
    secret = "a distinctive passage of corpus text"
    cache.put(identity, secret, np.ones(4))
    for file in (tmp_path / "cache").rglob("*"):
        if file.is_file():
            assert secret.encode() not in file.read_bytes()
    assert (tmp_path / "cache" / identity.digest() / "identity.json").is_file()


def test_corrupt_entry_is_an_error_not_a_miss(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "cache")
    identity = native_identity("openai", "m", 4)
    cache.put(identity, "hello", np.ones(4))
    entry = next((tmp_path / "cache").rglob("*.npy"))
    entry.write_bytes(b"garbage")
    with pytest.raises(CacheError):
        cache.get(identity, "hello")


def test_writes_leave_no_temporary_files(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "cache")
    cache.put(native_identity("openai", "m", 4), "hello", np.ones(4))
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_identity_is_immutable() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        NATIVE.model = "x"  # type: ignore[misc]
    assert isinstance(NATIVE, EmbeddingIdentity)
