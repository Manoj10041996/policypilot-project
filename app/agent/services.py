"""What the workflow needs from outside, and the configured implementation of it.

Case and deadline questions use local files only. A regulation question needs a paid model call,
and a document question also needs a paid query embedding and the live sample index, so both are
refused unless the caller allowed paid calls, whatever keys and budget the settings hold.
"""

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Final, Protocol

from app.agent.documents import DocumentEvidence, retrieve_documents
from app.core.config import ConfigurationError, Settings
from app.ingestion.models import ParsedDocument
from app.lifecycle.baseline import derive_baseline_facts, read_baseline_inventory
from app.lifecycle.facts import LifecycleFact
from app.prompts.select_spans import PROMPT_VERSION
from app.retrieval.lightrag_app import build_sample_lightrag
from app.retrieval.openai_models import (
    CHAT_PRICES,
    EMBEDDING_PRICES,
    BudgetError,
    RunBudget,
    chat_cost,
    check_chat_availability,
    embedding_cost,
    make_chat_func,
    make_embedding_func,
)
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

# The only indexed documents: the Task 19 sample (CPS-SOP-211 versions 1 and 2).
SAMPLE_VERSIONS: Final = ("CPS-SOP-211@v1", "CPS-SOP-211@v2")
SAMPLE_WORKSPACE: Final = "task19samplev2"
SAMPLE_MANIFEST: Final = Path("artifacts/task19/manifest_v2.json")
SAMPLE_EMBEDDING_MODEL: Final = "text-embedding-3-large"
SAMPLE_EMBEDDING_DIM: Final = 1024
USAGE_LOG: Final = Path("artifacts/ask/usage.jsonl")
MAX_SELECTION_TOKENS: Final = 500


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

    async def document_evidence(self, question: str, as_of: date) -> DocumentEvidence: ...

    def selector(self) -> SpanSelector: ...


class _Documents:
    """Canonical text of the sample versions only, read once from the catalog."""

    def __init__(self, documents: dict[str, ParsedDocument]) -> None:
        self._documents = documents

    def document(self, key: str) -> ParsedDocument:
        return self._documents[key]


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
            )
        reply: str = await self._chat(user, system_prompt=system)
        return reply


class SettingsServices:
    def __init__(
        self, settings: Settings, *, allow_paid: bool = False, usage_log: Path = USAGE_LOG
    ) -> None:
        self.settings = settings
        self._allow_paid = allow_paid
        self._usage_log = usage_log
        self._budget: RunBudget | None = None
        self._client: Any = None
        self._selector: SpanSelector | None = None
        self._facts: list[LifecycleFact] | None = None  # derived once: it reads the whole corpus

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

            self._budget = RunBudget(cap=cap)
            self._client = AsyncOpenAI(
                api_key=self.settings.openai_api_key.get_secret_value(), max_retries=0
            )
        return self._client, self._budget

    def selector(self) -> SpanSelector:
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

    def _sample(self) -> tuple[_Documents, list[Any]]:
        """The offline prerequisites of a document question: catalog and sample-index record."""
        if not self.settings.catalog_path.is_file():
            raise ConfigurationError(
                "the version catalog is missing: run `python -m scripts.build_catalog`"
            )
        indexed: dict[str, Any] = (
            json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))
            if SAMPLE_MANIFEST.is_file()
            else {}
        )
        if any(indexed.get(key, {}).get("status") != "processed" for key in SAMPLE_VERSIONS) or (
            not (self.settings.lightrag_dir / SAMPLE_WORKSPACE).is_dir()
        ):
            raise ConfigurationError(
                "the sample index is missing: see the README's sample-index prerequisite"
            )
        with VersionCatalog.open(self.settings.catalog_path) as catalog:
            if self._facts is None:
                inventory = read_baseline_inventory(catalog)
                self._facts = list(derive_baseline_facts(inventory).facts)
            documents = {key: catalog.document(key) for key in SAMPLE_VERSIONS}
        return _Documents(documents), self._facts

    async def document_evidence(self, question: str, as_of: date) -> DocumentEvidence:
        source, facts = self._sample()
        client, budget = self._paid()
        settings = self.settings
        if settings.pinecone_api_key is None or settings.neo4j_password is None:
            raise ConfigurationError("PINECONE_API_KEY and NEO4J_PASSWORD must be set")
        if settings.embedding_model not in (None, SAMPLE_EMBEDDING_MODEL):
            raise ConfigurationError(f"the sample index was built with {SAMPLE_EMBEDDING_MODEL}")
        embedding_cost(SAMPLE_EMBEDDING_MODEL, 1, prices=EMBEDDING_PRICES)
        embed = make_embedding_func(
            client,
            model=SAMPLE_EMBEDDING_MODEL,
            dimensions=SAMPLE_EMBEDDING_DIM,
            budget=budget,
            max_retries=settings.max_retries,
            timeout=settings.request_timeout_seconds,
            usage_log=self._usage_log,
        )
        masked = re.sub(INTERNAL_IDENTIFIER_PATTERN, MASK, question)

        async def no_chat(*_: Any, **__: Any) -> str:
            raise RuntimeError("retrieval makes no chat call")

        try:
            from app.storage.pinecone_vector import register_pinecone_adapter

            register_pinecone_adapter()
            prepare_neo4j_environment(settings)  # never leave LightRAG to guess a database
            rag = build_sample_lightrag(
                workspace=SAMPLE_WORKSPACE,
                working_dir=settings.lightrag_dir / SAMPLE_WORKSPACE,
                embedding_func=embed,
                llm_model_func=no_chat,
                llm_model_name="retrieval-only",
            )
            await initialize_storages(rag, settings)
            try:
                vector = [float(x) for x in (await embed.func([masked]))[0]]
                return await retrieve_documents(
                    rag.chunks_vdb, source, facts, masked, as_of, query_embedding=vector
                )
            finally:
                await rag.finalize_storages()
        except (ConfigurationError, BudgetError):
            raise
        except GraphStorageError as error:  # a setup problem; the message carries no secret
            raise ConfigurationError(str(error)) from None
        except Exception as error:  # the live stores raise many types; report one, without detail
            raise ToolFailureError("the sample index could not be queried") from error
