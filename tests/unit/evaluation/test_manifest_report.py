import json
from pathlib import Path

import pytest

from app.evaluation.embedding.fake import FakeEmbeddingClient
from app.evaluation.embedding.report import ReportExistsError, write_development_report
from tests.unit.evaluation.world import World, make_world


@pytest.fixture
def written(tmp_path: Path) -> tuple[World, Path]:
    world = make_world(tmp_path)
    client = FakeEmbeddingClient(world.native_dimensions)
    result = world.run_development(client)
    out = tmp_path / "artifacts" / "run"
    write_development_report(
        out,
        result,
        world.config,
        offline_fake=True,
        command="pytest",
        environment={"git_commit": "abc", "git_dirty": True},
    )
    return world, out


def test_a_run_writes_a_manifest_a_json_report_and_a_markdown_report(written) -> None:  # type: ignore[no-untyped-def]
    _, out = written
    assert sorted(p.name for p in out.iterdir()) == ["manifest.json", "report.json", "report.md"]


def test_the_manifest_records_everything_needed_to_reproduce_the_run(written) -> None:  # type: ignore[no-untyped-def]
    world, out = written
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert {
        "run_id",
        "git_commit",
        "git_dirty",
        "config_hash",
        "config",
        "chunker_version",
        "chunk_set_sha256",
        "dataset_sha256",
        "split_digest",
        "split_algorithm",
        "split_seed",
        "label_version",
        "label_counts",
        "candidates",
        "bootstrap_seed",
        "library_versions",
        "command",
        "tokens",
        "cost_usd",
        "estimate_usd",
        "egress",
        "offline_fake",
        "stage",
    } <= set(manifest)
    assert manifest["dataset_sha256"] == world.dataset.sha256
    assert manifest["config_hash"] == world.config.config_hash()
    assert manifest["offline_fake"] is True and manifest["stage"] == "development"
    assert manifest["git_dirty"] is True


def test_the_report_is_labelled_offline_lists_n_and_every_exclusion(written) -> None:  # type: ignore[no-untyped-def]
    world, out = written
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "OFFLINE" in text and "not a system score" in text.lower()
    assert "unanswerable" in text and "version_absent" in text
    assert "B − A" in text or "B - A" in text
    assert "95%" in text and "n =" in text


def test_reports_contain_no_gold_no_question_text_and_no_held_out_ids(written) -> None:  # type: ignore[no-untyped-def]
    world, out = written
    blob = "\n".join(p.read_text(encoding="utf-8") for p in out.iterdir())
    for sentinel in world.gold_sentinels():
        if not sentinel.startswith("qt_"):  # question types are legitimately reported by type
            assert sentinel not in blob
    for text in world.heldout_question_texts() | world.development_question_texts():
        assert text not in blob
    for qid in world.manifest.heldout_ids:
        assert qid not in blob


def test_an_existing_run_directory_is_never_overwritten(written, tmp_path) -> None:  # type: ignore[no-untyped-def]
    world, out = written
    result = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    with pytest.raises(ReportExistsError):
        write_development_report(
            out,
            result,
            world.config,
            offline_fake=True,
            command="again",
            environment={},
        )


def test_git_state_is_collected_from_a_repository_or_reported_as_unknown(tmp_path: Path) -> None:
    from app.evaluation.embedding.report import collect_git_state

    state = collect_git_state(Path(__file__).resolve().parents[3])
    assert set(state) == {"git_commit", "git_dirty"} and state["git_commit"]
    unknown = collect_git_state(tmp_path)  # not a repository
    assert unknown == {"git_commit": None, "git_dirty": None}
