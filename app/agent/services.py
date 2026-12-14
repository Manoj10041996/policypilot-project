"""What the workflow needs from outside, and the configured implementation of it.

Case and deadline questions use local files only. A regulation question needs a paid model call,
and a document question also needs a paid query embedding and the live sample index, so both are
refused unless the caller allowed paid calls, whatever keys and budget the settings hold.
"""

import asyncio
import re
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Protocol

from neo4j import GraphDatabase

from app.agent.documents import DocumentEvidence, retrieve_documents
from app.agent.index import IndexSelection, select_index
from app.core.config import ConfigurationError, Settings
from app.ingestion.models import ParsedDocument
from app.knowledge_graph.lineage import extract_lineage
from app.knowledge_graph.lineage_store import linked_versions
from app.knowledge_graph.models import TargetKind
from app.lifecycle.apply import STATE_FILE, state_dir
from app.lifecycle.baseline import derive_baseline_facts, read_baseline_inventory
from app.lifecycle.facts import Checkpoint, LifecycleFact
from app.lifecycle.release_facts import state_checkpoint, state_facts
from app.prompts.select_spans import PROMPT_VERSION
from app.retrieval.lightrag_app import build_sample_lightrag
from app.retrieval.local_models import (
    STELLA_MODEL,
    LocalSelector,
    StellaEmbedder,
    ollama_url,
    stella_embedding_func,
)
from app.retrieval.openai_models import (
    CHAT_PRICES,
    EMBEDDING_PRICES,
    BudgetError,
    RunBudget,
    chat_cost,
    check_chat_availability,
    embedding_cost,
    load_total_spent,
    make_chat_func,
    make_embedding_func,
)
from app.retrieval.pp_graph import LINKED_VERSIONS, graph_records, named_documents
from app.storage.catalog import VersionCatalog
from app.storage.lightrag_stores import (
    GraphStorageError,
    initialize_storages,
    prepare_neo4j_environment,
)
from app.tools.business_days import FederalReserveCalendar, load_federal_reserve_calendar
from app.tools.case_db import CASE_DB_RELATIVE_PATH, CaseDatabase
from app.tools.case_schema import INTERNAL_IDENTIFIER_PATTERN, MASK
from app.tools.deadline_rules import RuleProvider
from app.tools.regulation_retrieval import RegulationRetriever
from app.tools.regulations import LocalRegulations
from app.tools.verified_rules import VerifiedRuleProvider

SAMPLE_EMBEDDING_MODEL: Final = "text-embedding-3-large"
SAMPLE_EMBEDDING_DIM: Final = 1024
USAGE_LOG: Final = Path("artifacts/ask/usage.jsonl")
MAX_SELECTION_TOKENS: Final = 500
GRAPH_SEED_HITS: Final = 3  # documents of the nearest chunks also seed the graph
GRAPH_CHUNKS: Final = 12  # linked chunks considered before the date filter


class ModelAccessError(ConfigurationError):
    """A paid call was needed and the caller did not allow it."""


class ToolFailureError(Exception):
    """A tool or store failed. The detail stays in the cause, never in an answer."""


class SpanSelector(Protocol):
    async def select(self, system: str, user: str) -> str: ...


class Services(Protocol):
    settings: Settings

    def case_database(self) -> CaseDatabase: ...

    def calendar(self) -> FederalReserveCalendar: ...

    def rules(self) -> RuleProvider: ...

    def local_regulations(self) -> LocalRegulations: ...

    def regulations(self) -> RegulationRetriever: ...

    async def prepare(self) -> None: ...

    async def document_evidence(self, question: str, as_of: date) -> DocumentEvidence: ...

    def selector(self) -> SpanSelector: ...


class _Documents:
    """Canonical text of the indexed versions only, read once from the catalog."""

    def __init__(
        self,
        documents: dict[str, ParsedDocument],
        supersedes: frozenset[tuple[str, str]] = frozenset(),
        authority: dict[str, str] | None = None,
        known_documents: frozenset[str] = frozenset(),
    ) -> None:
        self._documents = documents
        self.supersedes = supersedes
        self.authority = authority or {}
        self.known_documents = known_documents  # every document the catalog knows

    def holds(self, key: str) -> bool:
        return key in self._documents

    def document(self, key: str) -> ParsedDocument:
        return self._documents[key]


def _stated_supersessions(
    texts: dict[str, ParsedDocument], versions: frozenset[str], documents: frozenset[str]
) -> set[tuple[str, str]]:
    """``(superseding, superseded)`` pairs from each version's own "Replaces"/"Supersedes" row,
    checked against the catalog. A link to a whole document covers each of its indexed versions.
    """
    pairs: set[tuple[str, str]] = set()
    for key, document in texts.items():
        for link in extract_lineage(key, document, versions, documents).links:
            targets = (
                [link.target_key]
                if link.target_kind is TargetKind.VERSION
                else [k for k in texts if k.partition("@")[0] == link.target_key]
            )
            pairs.update((key, target) for target in targets)
    return pairs


class _OpenAiSelector:
    def __init__(
        self, client: Any, model: str, budget: RunBudget, timeout: float, usage_log: Path
    ) -> None:
        self._client = client
        self._model = model
        self._budget = budget
        self._timeout = timeout
        self._usage_log = usage_log
        self._chat: Any = None

    async def select(self, system: str, user: str) -> str:
        if self._chat is None:
            # A probe establishes which output-token parameter the model accepts (Task 19).
            available = await check_chat_availability(
                self._client,
                model=self._model,
                budget=self._budget,
                timeout=self._timeout,
                usage_log=self._usage_log,
                strict=True,
            )
            self._chat = make_chat_func(
                self._client,
                model=self._model,
                budget=self._budget,
                max_retries=0,  # the workflow owns retries, so each attempt is counted once
                timeout=self._timeout,
                max_output_tokens=MAX_SELECTION_TOKENS,
                usage_log=self._usage_log,
                output_token_param=available.output_token_param,
                reasoning_effort="none",
                version_keys=(PROMPT_VERSION,),
                strict=True,  # failed attempts are charged; input is bounded by its bytes
            )
        reply: str = await self._chat(user, system_prompt=system)
        return reply


class SettingsServices:
    def __init__(
        self,
        settings: Settings,
        *,
        allow_paid: bool = False,
        usage_log: Path = USAGE_LOG,
        persist_budget: bool = False,
        use_graph: bool = True,
    ) -> None:
        self.settings = settings
        self._allow_paid = allow_paid
        self._usage_log = usage_log
        # A long-lived server keeps one ledger, so a restart must not reset what it may spend.
        self._persist_budget = persist_budget
        self._use_graph = use_graph  # off only to measure what the graph adds
        self._budget: RunBudget | None = None
        self._client: Any = None
        self._selector: SpanSelector | None = None
        self._facts: list[LifecycleFact] | None = None  # derived once: it reads the whole corpus
        self._documents: tuple[IndexSelection, _Documents] | None = None
        self._embedder: StellaEmbedder | None = None

    # --- local tools --------------------------------------------------------------------------

    def case_database(self) -> CaseDatabase:
        if not (self.settings.reference_root / CASE_DB_RELATIVE_PATH).is_file():
            raise ConfigurationError("the case database is missing under the reference root")
        return CaseDatabase.from_settings(self.settings)

    def calendar(self) -> FederalReserveCalendar:
        return load_federal_reserve_calendar(self.settings.reference_root)

    def rules(self) -> RuleProvider:
        return VerifiedRuleProvider(self.local_regulations())

    def local_regulations(self) -> LocalRegulations:
        return LocalRegulations(self.settings.reference_root)

    def regulations(self) -> RegulationRetriever:
        return RegulationRetriever.from_settings(self.settings)

    # --- paid and live ------------------------------------------------------------------------

    def _paid(self) -> tuple[Any, RunBudget]:
        if not self._allow_paid:
            raise ModelAccessError(
                "this question needs paid model calls (and, for documents, the live sample "
                "index); re-run with --allow-paid"
            )
        cap = self.settings.require_run_budget()
        if self.settings.openai_api_key is None:
            raise ConfigurationError("OPENAI_API_KEY must be set for paid calls")
        if self._budget is None:
            from openai import AsyncOpenAI

            spent = load_total_spent(self._usage_log) if self._persist_budget else Decimal("0")
            self._budget = RunBudget(cap=cap, spent=spent)
            self._client = AsyncOpenAI(
                api_key=self.settings.openai_api_key.get_secret_value(), max_retries=0
            )
        return self._client, self._budget

    def selector(self) -> SpanSelector:
        if self._selector is None and self.settings.selector == "local":
            from openai import AsyncOpenAI

            local = AsyncOpenAI(
                base_url=ollama_url(self.settings.ollama_url), api_key="ollama", max_retries=0
            )
            self._selector = LocalSelector(local, timeout=self.settings.request_timeout_seconds)
        if self._selector is None:
            client, budget = self._paid()
            model = self.settings.chat_model
            if model is None:
                raise ConfigurationError("POLICYPILOT_CHAT_MODEL must be set")
            chat_cost(model, 1, 1, prices=CHAT_PRICES)  # refuses an unpriced model
            self._selector = _OpenAiSelector(
                client, model, budget, self.settings.request_timeout_seconds, self._usage_log
            )
        return self._selector

    def _state_catalog(self) -> Path:
        release = self.settings.release
        if release == 0:
            if not self.settings.catalog_path.is_file():
                raise ConfigurationError(
                    "the version catalog is missing: run `python -m scripts.build_catalog`"
                )
            return self.settings.catalog_path
        state = state_dir(self.settings.release_dir, release) / STATE_FILE
        if not state.is_file():
            raise ConfigurationError(
                f"release {release} has not been applied: run `python -m scripts.apply_changes` "
                "for each release up to it"
            )
        return state

    def _index(self) -> tuple[_Documents, list[Any], IndexSelection]:
        """The offline prerequisites of a document question: catalog and indexing record.

        The index may hold versions a later release added. The state being answered does not
        know them, so they are left out here and dropped from any search result.
        """
        path = self._state_catalog()
        selection = select_index(self.settings)
        release = self.settings.release
        with VersionCatalog.open(path) as catalog:
            if self._facts is None:
                if release == 0:
                    facts = derive_baseline_facts(read_baseline_inventory(catalog)).facts
                else:
                    if state_checkpoint(catalog).sequence != release:
                        raise ConfigurationError(
                            f"the state in {path.parent.name} is not release {release}"
                        )
                    facts = state_facts(catalog)
                self._facts = list(facts)
            if self._documents is None or self._documents[0] != selection:
                texts = {}
                links: set[tuple[str, str]] = set()
                tiers: dict[str, str] = {}
                for key in selection.keys:
                    version = catalog.version(key)
                    if version is not None and version.text_id is not None:
                        texts[key] = catalog.text_document(version.text_id)
                        links.update((x.from_key, x.to_key) for x in catalog.lineage(key))
                        tiers[key] = version.record.classification.authority_tier.value
                every = catalog.versions()
                known = frozenset(v.record.doc_id for v in every)
                links |= _stated_supersessions(
                    texts, frozenset(v.key for v in every if v.text_id is not None), known
                )
                self._documents = (
                    selection,
                    _Documents(texts, frozenset(links), tiers, known),
                )
        return self._documents[1], self._facts, selection

    async def _graph_evidence(
        self,
        rag: Any,
        source: _Documents,
        selection: IndexSelection,
        question: str,
        vector: list[float],
    ) -> list[dict[str, Any]]:
        """Chunks the code-built graph points to, from the documents the question names and
        those of the nearest chunks. A workspace with no built graph yields nothing."""
        if not self._use_graph:
            return []
        hits = await rag.chunks_vdb.query(question, GRAPH_SEED_HITS, vector)
        seeds = set(named_documents(question, source.known_documents))
        seeds |= {str(h.get("full_doc_id", "")).partition("@")[0] for h in hits} - {""}

        def read() -> tuple[str, ...]:
            password = self.settings.neo4j_password
            assert password is not None
            with GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_username, password.get_secret_value()),
            ) as driver:
                return linked_versions(
                    driver,
                    self.settings.neo4j_database,
                    selection.workspace,
                    sorted(seeds),
                    limit=LINKED_VERSIONS,
                )

        versions = await asyncio.to_thread(read)
        held = [key for key in versions if source.holds(key)]
        return await graph_records(rag, held, vector, limit=GRAPH_CHUNKS)

    def _local_embedder(self) -> StellaEmbedder:
        if self._embedder is None:
            self._embedder = StellaEmbedder()  # loaded once per process
        return self._embedder

    async def prepare(self) -> None:
        """What only the first document question pays for: the corpus facts, read once, and the
        local embedding model."""
        _, _, selection = self._index()
        if selection.embedding_model == STELLA_MODEL:
            self._local_embedder().load()

    async def document_evidence(self, question: str, as_of: date) -> DocumentEvidence:
        source, facts, selection = self._index()
        local = selection.embedding_model == STELLA_MODEL
        client, budget = (None, None) if local else self._paid()
        settings = self.settings
        if selection.pinecone_index:  # each embedding model has its own index
            settings = settings.model_copy(update={"pinecone_index_name": selection.pinecone_index})
        if settings.pinecone_api_key is None or settings.neo4j_password is None:
            raise ConfigurationError("PINECONE_API_KEY and NEO4J_PASSWORD must be set")
        if local:
            embed = stella_embedding_func(self._local_embedder())
        else:
            if settings.embedding_model not in (None, SAMPLE_EMBEDDING_MODEL):
                raise ConfigurationError(f"the index was built with {SAMPLE_EMBEDDING_MODEL}")
            assert budget is not None
            embedding_cost(SAMPLE_EMBEDDING_MODEL, 1, prices=EMBEDDING_PRICES)
            embed = make_embedding_func(
                client,
                model=SAMPLE_EMBEDDING_MODEL,
                dimensions=SAMPLE_EMBEDDING_DIM,
                budget=budget,
                max_retries=settings.max_retries,
                timeout=settings.request_timeout_seconds,
                usage_log=self._usage_log,
                strict=True,
            )
        masked = re.sub(INTERNAL_IDENTIFIER_PATTERN, MASK, question)

        async def no_chat(*_: Any, **__: Any) -> str:
            raise RuntimeError("retrieval makes no chat call")

        try:
            from app.storage.pinecone_vector import register_pinecone_adapter

            register_pinecone_adapter()
            prepare_neo4j_environment(settings)  # never leave LightRAG to guess a database
            rag = build_sample_lightrag(
                workspace=selection.workspace,
                working_dir=settings.lightrag_dir / selection.workspace,
                embedding_func=embed,
                llm_model_func=no_chat,
                llm_model_name="retrieval-only",
            )
            await initialize_storages(rag, settings)
            try:
                if local:
                    assert self._embedder is not None
                    vector = self._embedder.query(masked)  # a query has its own prompt
                else:
                    vector = [float(x) for x in (await embed.func([masked]))[0]]
                linked = await self._graph_evidence(rag, source, selection, masked, vector)
                found = await retrieve_documents(
                    rag.chunks_vdb,
                    source,
                    facts,
                    masked,
                    as_of,
                    linked=linked,
                    query_embedding=vector,
                    checkpoint=Checkpoint(settings.release),
                )
                return replace(
                    found,
                    scope=selection.scope,
                    supersedes=source.supersedes,
                    authority=source.authority,
                )
            finally:
                await rag.finalize_storages()
        except (ConfigurationError, BudgetError):
            raise
        except GraphStorageError as error:  # a setup problem; the message carries no secret
            raise ConfigurationError(str(error)) from None
        except Exception as error:  # the live stores raise many types; report one, without detail
            raise ToolFailureError("the document index could not be queried") from error
