"""The paid embedding step sends only chunk and question text, within the approved cap."""

import json
from pathlib import Path
from typing import Any

import pytest

import scripts.compare_retrieval as compare
from app.evaluation.dataset import load_dataset
from app.evaluation.split import build_split, write_manifest
from app.retrieval.openai_models import load_total_spent
from tests.unit import release_builders as build
from tests.unit.async_helpers import local_socketpair_allowed

pytestmark = pytest.mark.usefixtures("isolated_settings_env")

SECRET_ANSWER = "REFERENCE-ANSWER-0000"
QUESTION = "What does the policy text say?"


class Obj:
    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)


class Client:
    max_retries = 0
    sent: list[str] = []

    def __init__(self, **_: Any) -> None:
        self.embeddings = Obj(create=self.create)

    async def create(self, *, input: list[str], **_: Any) -> Any:
        Client.sent.extend(input)
        return Obj(
            data=[Obj(embedding=[1.0] * 1024) for _ in input],
            usage=Obj(total_tokens=len(input)),
        )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    catalog = build.build_baseline(tmp_path)
    questions = tmp_path / "reference" / "eval" / "questions_public.jsonl"
    questions.parent.mkdir(parents=True)
    row = {
        "id": "T1",
        "question": QUESTION,
        "as_of": "2024-01-01",
        "qtype": "fact",
        "answer": SECRET_ANSWER,
        "citations": [{"doc_id": "POL-900", "version": 1, "quote": "Policy text."}],
    }
    questions.write_text(json.dumps(row) + "\n", encoding="utf-8")
    split = tmp_path / "split.json"
    write_manifest(build_split(load_dataset(questions)), split)
    monkeypatch.setattr(compare, "SPLIT_PATH", split)
    # pytest closes each test's captured stream, which the app's log handler would still hold
    monkeypatch.setattr(compare, "configure_logging", lambda level: None)
    monkeypatch.setattr("openai.AsyncOpenAI", Client)
    monkeypatch.setenv("POLICYPILOT_CATALOG_PATH", str(catalog))
    monkeypatch.setenv("POLICYPILOT_REFERENCE_ROOT", str(tmp_path / "reference"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    Client.sent = []
    return tmp_path


def run(action: str) -> int:
    with local_socketpair_allowed():
        return compare.main([action])


def test_only_corpus_and_question_text_is_sent_and_only_once(
    world: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "0.5")
    assert run("openai") == 0, capsys.readouterr().err
    pool = {
        c.text
        for c in compare.production_pool(compare.load_settings().catalog_path, compare.CHUNKING)[
            0
        ].chunks
    }
    assert set(Client.sent) == pool | {QUESTION}
    assert not any(SECRET_ANSWER in text for text in Client.sent)
    spent = load_total_spent(compare.LEDGER)
    assert 0 < spent < compare.measurement_cap(compare.load_settings().max_run_cost_usd)

    before = len(Client.sent)
    assert run("openai") == 0
    assert len(Client.sent) == before and load_total_spent(compare.LEDGER) == spent


def test_without_a_budget_nothing_is_sent(world: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run("openai") == 2
    assert Client.sent == [] and "POLICYPILOT_MAX_RUN_COST_USD" in capsys.readouterr().err


def test_the_report_needs_the_cached_vectors_first(
    world: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("report") == 2
    assert "openai" in capsys.readouterr().err
