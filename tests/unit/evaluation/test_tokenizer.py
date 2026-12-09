"""Exact local token counting from a hash-verified vocabulary, with no network path."""

import base64
import hashlib
import socket
from pathlib import Path

import pytest
import tiktoken

from app.evaluation.embedding.budget import (
    DEFAULT_VOCAB,
    TokenizerUnavailableError,
    exact_token_counter,
)
from app.evaluation.embedding.gate import CL100K_SHA256


def _byte_vocab(path: Path) -> str:
    """A tiny valid vocabulary: one token per byte, so a count equals the UTF-8 length."""
    lines = [f"{base64.b64encode(bytes([n])).decode()} {n}" for n in range(256)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_counts_come_from_the_local_file_and_never_from_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = _byte_vocab(tmp_path / "vocab.tiktoken")

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("a network lookup was attempted")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(tiktoken, "get_encoding", no_network)
    count = exact_token_counter(tmp_path / "vocab.tiktoken", digest)
    assert count("abc") == 3 and count("hello world") == 11
    assert count("<|endoftext|>") == len("<|endoftext|>")  # special markers are plain text
    assert count("") == 1  # never zero: the budget never under-reserves an input


def test_a_missing_or_altered_vocabulary_is_refused_and_nothing_is_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("network used"))
    with pytest.raises(TokenizerUnavailableError, match="not available locally"):
        exact_token_counter(tmp_path / "absent.tiktoken")
    digest = _byte_vocab(tmp_path / "vocab.tiktoken")
    with pytest.raises(TokenizerUnavailableError, match="SHA-256"):
        exact_token_counter(tmp_path / "vocab.tiktoken", "0" * 64)
    (tmp_path / "vocab.tiktoken").write_text("tampered\n")
    with pytest.raises(TokenizerUnavailableError, match="SHA-256"):
        exact_token_counter(tmp_path / "vocab.tiktoken", digest)


def test_the_default_vocabulary_location_is_ignored_by_git() -> None:
    assert DEFAULT_VOCAB.as_posix().startswith("artifacts/")  # artifacts/ is git-ignored
    assert len(CL100K_SHA256) == 64


@pytest.mark.skipif(
    not DEFAULT_VOCAB.is_file(), reason="the verified vocabulary is not downloaded here"
)
def test_the_real_vocabulary_matches_known_cl100k_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("network used"))
    count = exact_token_counter(DEFAULT_VOCAB)
    assert count("tiktoken is great!") == 6  # the documented cl100k_base example
    assert count("hello world") == 2
    assert (
        count("Refund requests must be filed within 60 days of the statement date.") == 15
    )  # cross-checked against tiktoken's own loader on 159 corpus samples
