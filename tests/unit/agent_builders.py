"""Isolated fixtures for the agent: a synthetic case database, regulation root, documents and a
fake model and vector store. The SQL, deadline, rule-verification and eligibility code is real.
"""

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from app.agent.documents import DocumentEvidence, retrieve_documents
from app.agent.runtime import answer_question
from app.agent.services import SpanSelector
from app.core.config import Settings
from app.ingestion.models import ParsedDocument
from app.lifecycle.facts import EndCause, LifecycleFact
from app.schemas.answer import AnswerResponse
from app.schemas.query import AskRequest
from app.tools.business_days import FederalReserveCalendar
from app.tools.case_db import CaseDatabase
from app.tools.deadline_rules import RuleProvider
from app.tools.regulation_retrieval import RegulationRetriever
from app.tools.regulations import LocalRegulations
from app.tools.verified_rules import VerifiedRuleProvider
from tests.unit import lifecycle_builders as lifecycle
from tests.unit.async_helpers import run_async
from tests.unit.case_db_builders import create_database
from tests.unit.deadline_builders import CALENDAR
from tests.unit.metadata_builders import document, para
from tests.unit.regulation_builders import Root, pins

TODAY = date(2024, 1, 15)

OPENING = (
    "(c)(1) *Ten-day period.* It shall determine whether an error occurred within 10 business days "
    "of receiving a notice of error. It shall report the results within three business days after "
    "completing its investigation and correct the error within one business day after determining "
    "that an error occurred."
)
NOTICE_RULE = (
    "(b)(1)(i) The notice is received no later than 60 days after the institution sends the "
    "periodic statement."
)
CONFIRMATION_RULE = (
    "(2) *Written confirmation.* A financial institution may require written confirmation within 10"
    " business days of an oral notice."
)
LONG_PERIOD = (
    "(2) It may take up to 45 days from receipt of a notice of error, provided it does the "
    "following:"
)
CREDIT_RULE = (
    "(i) Provisionally credits the account within 10 business days of receiving the error notice. "
    "It need not if it requires but does not receive written confirmation within 10 business days "
    "of an oral notice of error."
)
CREDIT_NOTICE_RULE = (
    "(ii) Informs the consumer, within two business days after the provisional crediting, of the "
    "amount and date."
)
NEW_ACCOUNT_RULE = (
    "(i) The applicable time is 20 business days in place of 10 business days for a transfer within"
    " 30 days after the first deposit to the account was made."
)
FOREIGN_RULE = (
    "(ii) The applicable time is 90 days in place of 45 days for a transfer that was not initiated "
    "within a state or was a point-of-sale debit card transaction."
)
REG_E_PARAGRAPHS = (
    NOTICE_RULE,
    CONFIRMATION_RULE,
    OPENING,
    LONG_PERIOD,
    CREDIT_RULE,
    CREDIT_NOTICE_RULE,
    NEW_ACCOUNT_RULE,
    FOREIGN_RULE,
)
REG_Z_PARAGRAPHS = (
    (
        "(b) A billing error notice is a written notice received no later than 60 days after the "
        "creditor transmitted the first periodic statement."
    ),
    ("(c)(1) The creditor shall acknowledge within 30 days of receiving a billing error notice."),
    ("(2) It shall resolve within 2 complete billing cycles (but in no event later than 90 days)."),
)


def regulation_root(path: Path) -> Path:
    root = Root(path)
    for effective, following, marker in (
        ("2017-01-01", "2019-04-01", "Earlier wording."),
        ("2019-04-01", None, "Current wording."),
    ):
        body = "\n\n".join(("# § 1005.11", marker, *REG_E_PARAGRAPHS)) + "\n"
        root.version("reg-e", "1005.11", effective, following, body)
    root.version("reg-z", "1026.13", "2017-01-01", None, "\n\n".join(REG_Z_PARAGRAPHS) + "\n")
    return root.write()


class FakeSelector:
    """Stands in for the model: replies come from ``reply``, and every call is recorded."""

    def __init__(self, reply: Callable[[list[dict[str, str]]], str] | str) -> None:
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    async def select(self, system: str, user: str) -> str:
        passages = json.loads(user)["passages"]
        self.calls.append(passages)
        return self.reply if isinstance(self.reply, str) else self.reply(passages)


def picking(*fragments: str) -> FakeSelector:
    """A model that chooses every passage containing any of ``fragments``."""
    return FakeSelector(
        lambda passages: json.dumps(
            {"span_ids": [p["id"] for p in passages if any(f in p["text"] for f in fragments)][:6]}
        )
    )


class Catalog:
    def __init__(self, documents: dict[str, ParsedDocument]) -> None:
        self.documents = documents

    def document(self, key: str) -> ParsedDocument:
        return self.documents[key]


class VectorStore:
    def __init__(self, documents: dict[str, ParsedDocument]) -> None:
        self.records = [
            {
                "id": f"chunk-{key}",
                "full_doc_id": key,
                "content": parsed.canonical_text,
                "distance": 0.9 - index / 100,
            }
            for index, (key, parsed) in enumerate(documents.items())
        ]

    async def query(
        self, query: str, top_k: int, query_embedding: list[float] | None = None
    ) -> list[dict[str, Any]]:
        return self.records[:top_k]


def document_of(*sentences: str) -> ParsedDocument:
    return document(*(para(sentence) for sentence in sentences))


def version_facts(
    doc_id: str, version: int, valid_from: date, ends_on: date | None = None
) -> list[LifecycleFact]:
    key = lifecycle.key(doc_id, version)
    facts = lifecycle.recorded(doc_id, version) + [lifecycle.start(key, valid_from)]
    facts.append(
        lifecycle.open_end(key)
        if ends_on is None
        else lifecycle.end(key, EndCause.RETIRED, ends_on)
    )
    return facts


class FixtureServices:
    def __init__(
        self,
        tmp_path: Path,
        selector: FakeSelector | None = None,
        *,
        documents: dict[str, ParsedDocument] | None = None,
        facts: list[LifecycleFact] | None = None,
        account_type: str = "deposit",
        **settings: object,
    ) -> None:
        self.settings = Settings(_env_file=None, **settings)  # type: ignore[arg-type]
        self.model = selector or FakeSelector('{"span_ids": []}')
        self.documents = documents or {}
        self.facts = facts or []
        self.supersedes: frozenset[tuple[str, str]] = frozenset()  # recorded lineage
        self.authority: dict[str, str] = {}  # version key -> the catalog's authority tier
        self.database_path = create_database(
            tmp_path / "cases.sqlite",
            extra_sql=(
                f"UPDATE accounts SET account_type = '{account_type}', "
                "first_deposit_date = '2021-06-01'",
            ),
        )
        self.root = regulation_root(tmp_path / "reference")

    def case_database(self) -> CaseDatabase:
        return CaseDatabase(self.database_path)

    def calendar(self) -> FederalReserveCalendar:
        return CALENDAR

    def rules(self) -> RuleProvider:
        return VerifiedRuleProvider(self.local_regulations(), pins(self.root))

    def local_regulations(self) -> LocalRegulations:
        return LocalRegulations(self.root)

    def regulations(self) -> RegulationRetriever:
        return RegulationRetriever(self.local_regulations())

    async def prepare(self) -> None:
        return None

    async def document_evidence(self, question: str, as_of: date) -> DocumentEvidence:
        found = await retrieve_documents(
            VectorStore(self.documents), Catalog(self.documents), self.facts, question, as_of
        )
        return replace(found, supersedes=self.supersedes, authority=self.authority)

    def selector(self) -> SpanSelector:
        return self.model


def ask(services: Any, question: str, *, today: date = TODAY, **fields: object) -> AnswerResponse:
    request = AskRequest.model_validate({"question": question, **fields})
    result: AnswerResponse = run_async(answer_question(request, services, today=today))
    return result
