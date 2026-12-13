"""Which index document answers come from.

By default the two-version sample. ``POLICYPILOT_DOCUMENT_INDEX`` names a workspace that a
full-corpus run of ``scripts.ingest`` made; only the versions that run recorded as ``processed``
are answered from. Nothing falls back: an unusable selection is an error.

Eligibility is still decided from the whole catalog, so an index that lacks a document's newest
version cannot make an older one look current.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from app.core.config import ConfigurationError, Settings

SAMPLE_VERSIONS: Final = ("CPS-SOP-211@v1", "CPS-SOP-211@v2")
SAMPLE_WORKSPACE: Final = "task19samplev2"
SAMPLE_MANIFEST: Final = Path("artifacts/task19/manifest_v2.json")
# Written by ``scripts.ingest --all --execute``; a test keeps the two in step.
CORPUS_STATE_DIR: Final = Path("artifacts/ingest")
CORPUS_MARKER: Final = "workspace.json"
PAID_EMBEDDING_MODEL: Final = "text-embedding-3-large"  # what older indexes were built with


@dataclass(frozen=True)
class IndexSelection:
    workspace: str
    keys: tuple[str, ...]
    scope: str  # said when nothing eligible covers a question
    manifest: Path
    embedding_model: str = PAID_EMBEDDING_MODEL
    pinecone_index: str | None = None  # None: the configured one


def select_index(settings: Settings) -> IndexSelection:
    if settings.document_index is None:
        return _sample(settings)
    return _corpus(settings, settings.document_index)


def _processed(manifest: Path) -> set[str]:
    if not manifest.is_file():
        return set()
    entries: dict[str, Any] = json.loads(manifest.read_text(encoding="utf-8"))
    return {key for key, entry in entries.items() if entry.get("status") == "processed"}


def _sample(settings: Settings) -> IndexSelection:
    if (
        not set(SAMPLE_VERSIONS) <= _processed(SAMPLE_MANIFEST)
        or not (settings.lightrag_dir / SAMPLE_WORKSPACE).is_dir()
    ):
        raise ConfigurationError(
            "the sample index is missing: see the README's sample-index prerequisite"
        )
    return IndexSelection(
        SAMPLE_WORKSPACE, SAMPLE_VERSIONS, "the CPS-SOP-211 procedure", SAMPLE_MANIFEST
    )


def _corpus(settings: Settings, workspace: str) -> IndexSelection:
    state = CORPUS_STATE_DIR / workspace
    manifest = state / "manifest.json"
    try:
        keys = sorted(_processed(manifest))
    except (OSError, ValueError, AttributeError):
        raise ConfigurationError(
            f"the indexing record of workspace {workspace!r} cannot be read"
        ) from None
    if (
        not (state / CORPUS_MARKER).is_file()
        or not (settings.lightrag_dir / workspace).is_dir()
        or not keys
    ):
        raise ConfigurationError(
            f"workspace {workspace!r} holds no finished full-corpus index; run "
            "`python -m scripts.ingest --all` for it or unset POLICYPILOT_DOCUMENT_INDEX"
        )
    built = json.loads((state / CORPUS_MARKER).read_text(encoding="utf-8"))
    return IndexSelection(
        workspace,
        tuple(keys),
        f"the {len(keys)} indexed document versions",
        manifest,
        embedding_model=built.get("embedding_model", PAID_EMBEDDING_MODEL),
        pinecone_index=built.get("pinecone_index"),
    )
