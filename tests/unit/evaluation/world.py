"""A small synthetic world for runner tests: documents, questions, a catalog and a split."""

import dataclasses
from decimal import Decimal
from pathlib import Path

from app.evaluation.dataset import Dataset, load_dataset
from app.evaluation.embedding.budget import BudgetGuard
from app.evaluation.embedding.cache import EmbeddingCache
from app.evaluation.embedding.client import EmbeddingClient
from app.evaluation.embedding.config import DEFAULT_CONFIG, Candidate, RunConfig, RunSpec
from app.evaluation.embedding.pool import PoolText, build_pool, load_pool_texts
from app.evaluation.embedding.runner import DevelopmentResult, run_development
from app.evaluation.split import SplitManifest, build_split
from tests.unit.evaluation.builders import (
    GOLD_ANSWER,
    GOLD_NOTES,
    GOLD_REG,
    cite,
    make_catalog,
    question_row,
    write_jsonl,
)

ALPHA, BETA, GAMMA, NONE = "qt_alpha", "qt_beta", "qt_gamma", "qt_none"
OCR_SENTINEL = "UNVERIFIED-OCR-SENTINEL scanned text that must never leave the machine"
NATIVE = {"text-embedding-3-large": 256, "text-embedding-3-small": 128}


def paragraph(doc: int, p: int) -> str:
    return (
        f"Section {p} of DOC-{doc:02d} covers topic{doc:02d}p{p}alpha topic{doc:02d}p{p}beta "
        f"topic{doc:02d}p{p}gamma and general words about handling procedures and review steps."
    )


def document_text(doc: int) -> str:
    return "\n\n".join(paragraph(doc, p) for p in range(5))


def question_text(doc: int, p: int) -> str:
    return f"What do the rules say about topic{doc:02d}p{p}alpha and topic{doc:02d}p{p}beta?"


@dataclasses.dataclass
class World:
    tmp: Path
    dataset: Dataset
    manifest: SplitManifest
    pool_texts: tuple[PoolText, ...]
    config: RunConfig
    rows: list[dict[str, object]]

    @property
    def native_dimensions(self) -> dict[str, int]:
        return dict(NATIVE)

    def cache(self) -> EmbeddingCache:
        return EmbeddingCache(self.tmp / "cache")

    def run_development(
        self, client: EmbeddingClient, *, cap: str = "1.00", retries: int = 2
    ) -> DevelopmentResult:
        return run_development(
            dataset=self.dataset,
            manifest=self.manifest,
            pool_texts=self.pool_texts,
            client=client,
            cache=self.cache(),
            guard=BudgetGuard(Decimal(cap), max_retries=retries),
            config=self.config,
        )

    # --- what the tests may legitimately expect to be sent, or never sent ------------------
    def chunk_texts(self) -> set[str]:
        pool = build_pool(
            self.pool_texts,
            chunk_target_chars=self.config.chunk_target_chars,
            chunk_overlap_chars=self.config.chunk_overlap_chars,
        )
        return {c.text for c in pool.chunks}

    def _question_texts(self, ids: set[str], *, evaluable: bool | None = None) -> set[str]:
        out = set()
        for row in self.rows:
            if row["id"] in ids:
                has_label = bool(row["citations"]) and "absent" not in str(row["citations"])
                if evaluable is None or evaluable == has_label:
                    out.add(str(row["question"]))
        return out

    def development_question_texts(self) -> set[str]:
        return self._question_texts(set(self.manifest.development_ids), evaluable=True)

    def heldout_question_texts(self) -> set[str]:
        return self._question_texts(set(self.manifest.heldout_ids))

    def unevaluable_question_texts(self) -> set[str]:
        return self._question_texts(
            set(self.manifest.development_ids) | set(self.manifest.heldout_ids), evaluable=False
        )

    def all_question_ids(self) -> set[str]:
        return {str(row["id"]) for row in self.rows}

    def gold_sentinels(self) -> set[str]:
        out = {OCR_SENTINEL[:20]}
        for row in self.rows:
            out |= {str(row["answer"]), str(row["notes"]), *map(str, row["reg_refs"])}  # type: ignore[call-overload]
            out.add(str(row["qtype"]))
        return out | {GOLD_ANSWER, GOLD_NOTES, GOLD_REG}

    def relevant_chunk_ids(self) -> set[str]:
        return {f"DOC-{d:02d}@v1#" for d in range(1, 13)}  # every chunk id prefix

    def excluded_texts(self) -> set[str]:
        return {OCR_SENTINEL}


def make_world(tmp: Path, *, seed: int = 11) -> World:
    rows: list[dict[str, object]] = []
    for doc in range(1, 13):  # twelve answerable alpha questions, one per document
        quote = paragraph(doc, 1)
        rows.append(
            question_row(
                f"{ALPHA}-{doc:02d}",
                qtype=ALPHA,
                text=question_text(doc, 1),
                citations=[cite(f"DOC-{doc:02d}", 1, quote)],
            )
        )
    for doc in range(1, 9):  # eight beta questions about another paragraph
        rows.append(
            question_row(
                f"{BETA}-{doc:02d}",
                qtype=BETA,
                text=question_text(doc, 3),
                citations=[cite(f"DOC-{doc:02d}", 1, paragraph(doc, 3))],
            )
        )
    for n in range(2):  # citations whose version is absent from the pool: not evaluable
        rows.append(
            question_row(
                f"{GAMMA}-{n}",
                qtype=GAMMA,
                text=question_text(n + 1, 2),
                citations=[cite(f"DOC-{n + 1:02d}", 9, "absent version quote")],
            )
        )
    for n in range(2):  # unanswerable
        rows.append(
            question_row(f"{NONE}-{n}", qtype=NONE, text=f"Is there a rule about zeppelin{n}?")
        )
    dataset = load_dataset(write_jsonl(tmp / "questions.jsonl", rows))
    manifest = build_split(dataset, seed=seed)

    catalog_rows = [(f"DOC-{d:02d}", 1, document_text(d), "source_text") for d in range(1, 13)]
    catalog_rows.append(
        ("DOC-01", 2, document_text(1).replace("handling", "processing"), "source_text")
    )
    catalog_rows.append(("OCR-01", 1, OCR_SENTINEL, "recognized_only"))
    catalog = make_catalog(tmp / "catalog.sqlite", catalog_rows)
    pool_texts, _ = load_pool_texts(catalog)

    config = dataclasses.replace(
        DEFAULT_CONFIG,
        runs=(
            RunSpec("text-embedding-3-large", 256),
            RunSpec("text-embedding-3-small", 128),
        ),
        candidates=(
            Candidate("A", "text-embedding-3-large", 128),
            Candidate("B", "text-embedding-3-small", 64),
            Candidate("C", "text-embedding-3-large", 256),
            Candidate("D", "text-embedding-3-small", 128),
        ),
        direct_models=(),  # the derived path; direct requests have their own tests
        direct_fallback_models=(),
        chunk_target_chars=300,
        chunk_overlap_chars=30,
        batch_size=20,
        validation_size=8,
        validation_top_k=3,
        bootstrap_resamples=200,
    )
    return World(tmp, dataset, manifest, pool_texts, config, rows)
