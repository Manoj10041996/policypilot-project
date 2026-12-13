"""Which index document answers come from: the two-version sample, or a full-corpus workspace."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.agent.index import SAMPLE_VERSIONS, SAMPLE_WORKSPACE, select_index
from app.core.config import ConfigurationError, Settings, load_settings
from app.evaluation import runner
from scripts import ingest

pytestmark = pytest.mark.usefixtures("isolated_settings_env")

WS = "corpusv1"


def manifest(path: Path, statuses: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({key: {"status": status} for key, status in statuses.items()}),
        encoding="utf-8",
    )


def settings(workspace: str | None = None) -> Settings:
    values = {} if workspace is None else {"POLICYPILOT_DOCUMENT_INDEX": workspace}
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def in_a_scratch_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def corpus_run(statuses: dict[str, str], *, marker: bool = True, graph: bool = True) -> None:
    state = Path("artifacts/ingest") / WS
    manifest(state / "manifest.json", statuses)
    if marker:
        (state / "workspace.json").write_text(json.dumps({"workspace": WS}), encoding="utf-8")
    if graph:
        (Path("artifacts/lightrag") / WS).mkdir(parents=True)


def test_the_default_is_the_two_version_sample() -> None:
    manifest(
        Path("artifacts/task19/manifest_v2.json"),
        {"CPS-SOP-211@v1": "processed", "CPS-SOP-211@v2": "processed"},
    )
    (Path("artifacts/lightrag") / SAMPLE_WORKSPACE).mkdir(parents=True)
    selection = select_index(settings())
    assert (selection.workspace, selection.keys) == (
        SAMPLE_WORKSPACE,
        ("CPS-SOP-211@v1", "CPS-SOP-211@v2"),
    )
    assert "CPS-SOP-211" in selection.scope


def test_a_corpus_workspace_offers_only_what_finished_indexing() -> None:
    corpus_run({"B@v1": "processed", "A@v1": "processed", "C@v1": "started"})
    selection = select_index(settings(WS))
    assert (selection.workspace, selection.keys) == (WS, ("A@v1", "B@v1"))
    assert "2 indexed document versions" in selection.scope


@pytest.mark.parametrize(
    ("statuses", "options"),
    [
        ({"A@v1": "processed"}, {"marker": False}),  # not made by a full-corpus run
        ({"A@v1": "processed"}, {"graph": False}),
        ({"A@v1": "started"}, {}),
        ({}, {}),
    ],
    ids=["no-marker", "no-graph-folder", "nothing-finished", "empty"],
)
def test_an_unusable_workspace_fails_closed(
    statuses: dict[str, str], options: dict[str, bool]
) -> None:
    corpus_run(statuses, **options)
    with pytest.raises(ConfigurationError, match=WS):
        select_index(settings(WS))


def test_a_damaged_record_is_a_configuration_error() -> None:
    corpus_run({"A@v1": "processed"})
    (Path("artifacts/ingest") / WS / "manifest.json").write_text("{", encoding="utf-8")
    with pytest.raises(ConfigurationError, match=WS):
        select_index(settings(WS))


@pytest.mark.parametrize("name", ["../corpus", "Corpus", "a b", ""])
def test_a_workspace_name_cannot_leave_its_folder(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLICYPILOT_DOCUMENT_INDEX", name)
    if name:
        with pytest.raises((ValidationError, ConfigurationError)):
            load_settings(env_file=None)
    else:  # an empty value means unset
        assert load_settings(env_file=None).document_index is None


def test_the_agent_reads_where_ingestion_writes() -> None:
    from app.agent import index

    assert index.CORPUS_STATE_DIR == ingest.DEFAULT_INGEST_DIR
    assert index.CORPUS_MARKER == ingest.CORPUS_MARKER


def test_without_a_selection_evaluation_reports_the_sample() -> None:
    assert runner.answer_scope(settings()) == ("sample", SAMPLE_VERSIONS)


@pytest.mark.parametrize(
    ("indexable", "coverage"),
    [(("A@v1", "B@v1"), "full"), (("A@v1", "B@v1", "C@v1"), "sample")],
    ids=["every-indexable-version", "a-pilot"],
)
def test_only_an_index_of_every_indexable_version_counts_as_full(
    indexable: tuple[str, ...], coverage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_run({"A@v1": "processed", "B@v1": "processed"})
    selected = settings(WS)
    selected.catalog_path.parent.mkdir(parents=True, exist_ok=True)
    selected.catalog_path.touch()
    asked: list[bool] = []

    def versions(_: Path, *, include_provisional: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
        asked.append(include_provisional)
        return indexable, ()

    monkeypatch.setattr(runner, "served_versions", versions)
    assert runner.answer_scope(selected) == (coverage, ("A@v1", "B@v1"))
    assert asked == [True]  # provisional versions are part of the corpus


def test_a_corpus_index_without_a_catalog_is_not_full() -> None:
    corpus_run({"A@v1": "processed"})
    assert runner.answer_scope(settings(WS)) == ("sample", ("A@v1",))
