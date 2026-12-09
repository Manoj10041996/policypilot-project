"""Run manifest and reports. Run directories are written once and never overwritten.

Reports hold counts, metrics and intervals only: no question text, no gold, no held-out ids. A run
that used the fake client is labelled as offline and is never a system score.
"""

import json
import platform
import subprocess
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from app.evaluation.embedding.chunking import CHUNKER_VERSION
from app.evaluation.embedding.config import RunConfig
from app.evaluation.embedding.derivation import DERIVATION_VERSION
from app.evaluation.embedding.labels import LABEL_VERSION, Exclusion
from app.evaluation.embedding.runner import DevelopmentResult


class ReportExistsError(Exception):
    """The run directory already exists; runs are immutable."""


def collect_git_state(repo: Path) -> dict[str, object]:
    def git(*args: str) -> str:
        done = subprocess.run(  # noqa: S603 - fixed argument list, no shell
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, timeout=30
        )
        return done.stdout.strip()

    try:
        return {
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}


def write_development_report(
    out_dir: Path,
    result: DevelopmentResult,
    config: RunConfig,
    *,
    offline_fake: bool,
    command: str,
    environment: Mapping[str, object],
) -> None:
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ReportExistsError(f"{out_dir.name} exists; a run is never overwritten") from error
    manifest = {
        "run_id": result.run_id,
        "stage": "development",
        "git_commit": environment.get("git_commit"),
        "git_dirty": environment.get("git_dirty"),
        "config_hash": result.config_hash,
        "config": config.to_dict(),
        "chunker_version": CHUNKER_VERSION,
        "chunk_set_sha256": result.chunk_set_sha256,
        "dataset_sha256": result.dataset_sha256,
        "split_digest": result.split_digest,
        "split_algorithm": result.split_algorithm,
        "split_seed": result.split_seed,
        "label_version": LABEL_VERSION,
        "label_counts": result.labels.counts(),
        "derivation_version": DERIVATION_VERSION,
        "candidates": [
            {"id": c.id, "model": c.model, "dimensions": c.dimensions} for c in config.candidates
        ],
        "bootstrap_seed": config.bootstrap_seed,
        "library_versions": {"python": platform.python_version(), "numpy": np.__version__},
        "command": command,
        "tokens": result.tokens,
        "cost_usd": float(result.spent),
        "estimate_usd": result.estimate.to_dict(),
        "egress": result.egress,
        "offline_fake": offline_fake,
    }
    _write(out_dir / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _write(out_dir / "report.json", json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n")
    _write(out_dir / "report.md", render_markdown(result, offline_fake=offline_fake))


def _write(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def render_markdown(result: DevelopmentResult, *, offline_fake: bool) -> str:
    lines = [f"# Embedding comparison, development stage (run {result.run_id})", ""]
    if offline_fake:
        lines += [
            "> **OFFLINE RUN WITH A FAKE EMBEDDING CLIENT.** This exercises the code only; it is "
            "not a system score and says nothing about the real models.",
            "",
        ]
    counts = result.labels
    lines += [
        "## Questions",
        f"- Development questions: {counts.questions_total}; evaluable (n = {counts.evaluable}); "
        f"partially labelled: {counts.partial}; ambiguous citations: {counts.ambiguous_citations}.",
        "- Excluded, with reasons (a missing label is never counted as a success):",
        *[f"  - {e.value}: {counts.exclusions.get(e.value, 0)}" for e in Exclusion],
        "- Citation matching: "
        + ", ".join(f"{k}: {v}" for k, v in sorted(counts.citation_statuses.items())),
        "",
        "## Derivation validation (shortened locally vs. API-shortened)",
        "| Model | Samples | Min cosine | Max norm error | Ranking mismatches | Passed |",
        "|:--|--:|--:|--:|--:|:--|",
        *[
            f"| {v.model} | {v.samples} | {v.min_cosine:.6f} | {v.max_norm_error:.2e} | "
            f"{v.ranking_mismatches} | {'yes' if v.passed else 'NO'} |"
            for v in result.validation
        ],
        "",
        f"## Candidates (n = {result.n_scored} questions)",
        "| Candidate | Recall@10 | Recall@20 | MRR@20 | nDCG@10 | Version confusion@10 |",
        "|:--|--:|--:|--:|--:|--:|",
        *[
            f"| {cid} | {m['recall@10']:.3f} | {m['recall@20']:.3f} | {m['mrr@20']:.3f} | "
            f"{m['ndcg@10']:.3f} | {m['confusion@10']:.3f} |"
            for cid, m in sorted(result.candidates.items())
        ],
        "",
        "## Paired differences in Recall@10 (percentage points, 95% bootstrap interval)",
        *[
            f"- {name.replace('_minus_', ' − ')}: {i.point_pp:+.1f} "
            f"[{i.lower_pp:+.1f}, {i.upper_pp:+.1f}], n = {i.n}"
            for name, i in result.comparisons.items()
        ],
        "",
        f"- Small vs. large at 1024 (B − A): **{result.small_vs_large.value}**",
        f"- Cost of 1024 dimensions, large (C − A): **{result.dimension_loss['large'].value}**; "
        f"small (D − B): **{result.dimension_loss['small'].value}**",
        f"- Embeddings alone weak (every Recall@20 below 0.85): {result.weak_retrieval}",
        f"- Recommendation: {result.recommendation.text}",
        "",
        "## Cost and data sent",
        f"- Estimate {result.estimate.nominal} USD, worst case with retries "
        f"{result.estimate.worst_case} USD; spent {result.spent} USD; tokens {result.tokens}.",
        f"- Texts sent: {result.egress['texts_sent']}; requests: {result.egress['requests']}.",
        "",
        "## Limitations",
        "- Small samples give wide intervals; many comparisons will be inconclusive.",
        "- Provisional chunker; embedding-only retrieval, no graph or eligibility filter.",
        "- Held-out data is not part of this report.",
        "",
    ]
    return "\n".join(lines)
