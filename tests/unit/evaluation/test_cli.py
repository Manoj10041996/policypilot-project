import json
from pathlib import Path

import pytest

from scripts import run_embedding_eval
from tests.unit.evaluation.builders import typed_rows, write_jsonl
from tests.unit.evaluation.world import World, make_world


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = run_embedding_eval.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize("command", [[], ["split"], ["dry-run"], ["run"]])
def test_help_works_for_the_tool_and_every_subcommand(
    command: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_embedding_eval.main([*command, "--help"])
    assert exit_info.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_split_write_then_check_then_detect_a_changed_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = write_jsonl(tmp_path / "q.jsonl", typed_rows({"fact": 10, "as_of": 5}))
    manifest = tmp_path / "split.json"
    common = ["--dataset", str(dataset), "--manifest", str(manifest)]
    code, out, _ = _run(capsys, "split", *common, "--write")
    assert code == 0 and json.loads(out)["written"] is True
    assert _run(capsys, "split", *common, "--check")[0] == 0
    assert _run(capsys, "split", *common, "--write")[0] == 2  # never overwritten
    write_jsonl(dataset, typed_rows({"fact": 11, "as_of": 5}))
    code, _, err = _run(capsys, "split", *common, "--check")
    assert code == 3 and "dataset" in err.lower()


def test_split_output_lists_counts_and_hashes_not_questions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = write_jsonl(tmp_path / "q.jsonl", typed_rows({"fact": 10}))
    code, out, _ = _run(
        capsys,
        "split",
        "--dataset",
        str(dataset),
        "--manifest",
        str(tmp_path / "s.json"),
        "--write",
    )
    summary = json.loads(out)
    assert code == 0 and summary["development"] + summary["heldout"] == 10
    assert "widgets" not in out and len(summary["dataset_sha256"]) == 64


def test_dry_run_reports_pool_chunks_labels_and_cost_with_no_network_call(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    isolated_settings_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world: World = make_world(tmp_path)
    from app.evaluation.split import write_manifest

    manifest_path = tmp_path / "split.json"
    write_manifest(world.manifest, manifest_path)
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    code, out, _ = _run(
        capsys,
        "dry-run",
        "--dataset",
        str(tmp_path / "questions.jsonl"),
        "--catalog",
        str(tmp_path / "catalog.sqlite"),
        "--manifest",
        str(manifest_path),
    )
    report = json.loads(out)
    assert code == 0 and report["network_calls"] == 0
    assert report["pool"]["included"] == 13 and report["pool"]["excluded_recognized_only"] == 1
    assert report["chunks"] >= 13 and len(report["chunk_set_sha256"]) == 64
    assert report["labels"]["evaluable"] > 0 and report["split"]["scope"] == "development"
    assert report["estimate_usd"]["worst_case"] > 0 and report["within_cap"] is True
    for qid in world.manifest.heldout_ids:  # held-out data is not touched by a dry run
        assert qid not in out
    assert not list(tmp_path.rglob("*.npy"))


def test_dry_run_without_a_budget_reports_it_cannot_be_checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], isolated_settings_env: Path
) -> None:
    world = make_world(tmp_path)
    from app.evaluation.split import write_manifest

    write_manifest(world.manifest, tmp_path / "split.json")
    code, out, _ = _run(
        capsys,
        "dry-run",
        "--dataset",
        str(tmp_path / "questions.jsonl"),
        "--catalog",
        str(tmp_path / "catalog.sqlite"),
        "--manifest",
        str(tmp_path / "split.json"),
    )
    assert code == 0 and json.loads(out)["within_cap"] is None  # cannot be checked: not "fine"


def test_dry_run_needs_a_registered_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], isolated_settings_env: Path
) -> None:
    make_world(tmp_path)
    code, _, err = _run(
        capsys,
        "dry-run",
        "--dataset",
        str(tmp_path / "questions.jsonl"),
        "--catalog",
        str(tmp_path / "catalog.sqlite"),
        "--manifest",
        str(tmp_path / "none.json"),
    )
    assert code == 2 and "manifest" in err.lower()


def test_run_requires_a_stage_and_previews_offline_by_default(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    isolated_settings_env: Path,
) -> None:
    with pytest.raises(SystemExit):
        run_embedding_eval.main(["run"])  # --stage is required
    capsys.readouterr()
    from app.evaluation.split import write_manifest

    world = make_world(tmp_path)
    write_manifest(world.manifest, tmp_path / "split.json")
    code, out, _ = _run(
        capsys,
        "run",
        "--stage",
        "availability",
        "--dataset",
        str(tmp_path / "questions.jsonl"),
        "--catalog",
        str(tmp_path / "catalog.sqlite"),
        "--manifest",
        str(tmp_path / "split.json"),
    )
    preview = json.loads(out)
    assert code == 0 and preview["mode"].startswith("preview (offline)")
    assert preview["stage"] == "availability" and len(preview["experiment_id"]) == 64


def _dry_run_args(tmp_path: Path) -> list[str]:
    return [
        "dry-run",
        "--dataset",
        str(tmp_path / "questions.jsonl"),
        "--catalog",
        str(tmp_path / "catalog.sqlite"),
        "--manifest",
        str(tmp_path / "split.json"),
    ]


def test_dry_run_writes_reproducible_artifacts_through_the_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    isolated_settings_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.evaluation.split import write_manifest

    world = make_world(tmp_path)
    write_manifest(world.manifest, tmp_path / "split.json")
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    out = tmp_path / "artifacts" / "dry"
    code, stdout, _ = _run(capsys, *_dry_run_args(tmp_path), "--out", str(out))
    assert code == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == ["cost_estimate.json", "dry_run.json", "pool_stats.json", "run_manifest.json"]
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["network_calls"] == 0 and manifest["stage"] == "dry_run_offline"
    assert manifest["split"]["development"] + manifest["split"]["heldout"] == 24
    assert "dry-run" in manifest["command"] and "git_commit" in manifest
    assert json.loads((out / "dry_run.json").read_text(encoding="utf-8")) == json.loads(stdout)
    blob = "\n".join(p.read_text(encoding="utf-8") for p in out.iterdir())
    for qid in world.manifest.heldout_ids:  # no held-out id, evidence or text in any artifact
        assert qid not in blob
    for text in world.heldout_question_texts():
        assert text not in blob
    code, _, err = _run(capsys, *_dry_run_args(tmp_path), "--out", str(out))
    assert code == 2 and "exists" in err  # a run directory is never overwritten


def test_request_accounting_explains_groups_batches_and_retries(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    isolated_settings_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.evaluation.split import write_manifest

    world = make_world(tmp_path)
    write_manifest(world.manifest, tmp_path / "split.json")
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    monkeypatch.setenv("POLICYPILOT_MAX_RETRIES", "2")
    _, stdout, _ = _run(capsys, *_dry_run_args(tmp_path))
    report = json.loads(stdout)
    groups = report["estimate_usd"]["request_groups"]
    assert [(g["label"], g["model"].split("-")[-1]) for g in groups] == [
        ("chunks", "large"),
        ("questions", "large"),
        ("validation", "large"),
        ("chunks", "small"),
        ("questions", "small"),
        ("validation", "small"),
    ]
    accounting = report["request_accounting"]
    assert accounting["development"]["request_groups"] == 6
    assert accounting["development"]["api_batches"] == sum(g["batches"] for g in groups)
    assert (
        accounting["development"]["worst_case_attempts"]
        == 3 * accounting["development"]["api_batches"]
    )
    assert accounting["confirmation"]["request_groups"] == 1
    assert accounting["total_api_batches"] == (
        accounting["development"]["api_batches"] + accounting["confirmation"]["api_batches"]
    )
    assert accounting["total_worst_case_attempts"] == 3 * accounting["total_api_batches"]
    total = report["total_estimate_usd"]
    assert total["worst_case"] == pytest.approx(
        report["estimate_usd"]["worst_case"] + report["confirmation_estimate_usd"]["worst_case"]
    )
    assert report["labels"]["evaluable_all_tiers"] >= report["labels"]["evaluable_if_exact_only"]
