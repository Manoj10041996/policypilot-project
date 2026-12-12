"""The real CPS-SOP-211 v1 text: its posting target reaches the model when its chunk ranks last.

Uses the locally built version catalog and the chunker the sample index was built with; the
vector store and the model are fakes. Skipped where the catalog has not been built (CI).
"""

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from app.agent.documents import DocumentEvidence, retrieve_documents
from app.ingestion.chunking import ChunkConfig, chunk_blocks
from app.ingestion.models import ParsedDocument
from app.lifecycle.baseline import derive_family_facts, read_family_inventory
from app.storage.catalog import VersionCatalog
from tests.unit.agent_builders import Catalog, FixtureServices, ask, picking

CATALOG = Path(__file__).resolve().parents[2] / "artifacts" / "catalog" / "catalog.sqlite"
pytestmark = pytest.mark.skipif(not CATALOG.is_file(), reason="needs the built version catalog")

QUOTE = (
    "Harborline's internal target is to decide and post provisional credit by the 7th business "
    "day after the notice of error."
)
QUESTION = (
    "How many business days after the notice of error does Harborline's internal target give "
    "to decide and post provisional credit?"
)
# Six chunks in rank order; chunk 0 holds the quote and comes last. Together they hold 138
# passages, the most any six chunks of this version give, and the quote is the 137th.
RANKED_CHUNKS = (1, 3, 6, 8, 10, 0)


@pytest.fixture(autouse=True)
def isolated(isolated_settings_env: Path) -> None:
    """No test here may read the developer's .env."""


class RankedStore:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    async def query(
        self, query: str, top_k: int, query_embedding: list[float] | None = None
    ) -> list[dict[str, Any]]:
        return self.records[:top_k]


class CorpusServices(FixtureServices):
    store: RankedStore

    async def document_evidence(self, question: str, as_of: date) -> DocumentEvidence:
        return await retrieve_documents(
            self.store, Catalog(self.documents), self.facts, question, as_of
        )


def test_the_v1_posting_target_is_offered_when_its_chunk_ranks_last(tmp_path: Path) -> None:
    with VersionCatalog.open(CATALOG) as catalog:
        facts = list(derive_family_facts(read_family_inventory(catalog, "CPS-SOP-211")).facts)
        documents: dict[str, ParsedDocument] = {
            key: catalog.document(key) for key in ("CPS-SOP-211@v1", "CPS-SOP-211@v2")
        }
    chunks = chunk_blocks(
        documents["CPS-SOP-211@v1"], ChunkConfig(target_chars=1500, overlap_chars=150)
    )
    assert [n for n in RANKED_CHUNKS if QUOTE in chunks[n].text] == [0]
    services = CorpusServices(
        tmp_path, picking("7th business day"), documents=documents, facts=facts
    )
    services.store = RankedStore(
        [
            {
                "id": f"chunk-{number}",
                "full_doc_id": "CPS-SOP-211@v1",
                "content": chunks[number].text,
                "distance": 0.9 - rank / 100,
            }
            for rank, number in enumerate(RANKED_CHUNKS)
        ]
    )

    response = ask(services, QUESTION, as_of="2024-06-01")

    assert QUOTE in [passage["text"] for passage in services.model.calls[0]]
    assert [(c.doc_id, c.version, c.quote) for c in response.citations] == [
        ("CPS-SOP-211", 1, QUOTE)
    ]
