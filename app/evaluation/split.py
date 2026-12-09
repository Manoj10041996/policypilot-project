"""The frozen development / held-out split.

Algorithm ``sha256-rank-stratified-qtype/v1``: within each question type, order the question ids
by ``sha256(f"{seed}:{id}")`` (ties by id); the first ``(3n + 5) // 10`` of ``n`` questions
(30%, rounded half up, at least 1 when n >= 2, none when n == 1) are held out, the rest are
development data. The result depends only on the ids, their types and the seed, never on file
order. The committed manifest holds ids, the dataset SHA-256, the algorithm and the seed only.
"""

import hashlib
import json
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from app.evaluation.dataset import Dataset

ALGORITHM: Final = "sha256-rank-stratified-qtype/v1"
DEFAULT_SEED: Final = 20261209


class SplitError(Exception):
    """The split manifest is missing, altered, or no longer matches the dataset."""


class SplitManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    algorithm: str
    seed: int
    dataset_sha256: str
    development_ids: tuple[str, ...]
    heldout_ids: tuple[str, ...]

    def digest(self) -> str:
        return hashlib.sha256(_canonical(self.model_dump(mode="json")).encode()).hexdigest()


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _heldout_count(n: int) -> int:
    return 0 if n < 2 else max(1, (3 * n + 5) // 10)


def build_split(dataset: Dataset, seed: int = DEFAULT_SEED) -> SplitManifest:
    by_type: dict[str, list[str]] = {}
    for record in dataset.gold.values():
        by_type.setdefault(record.qtype, []).append(record.id)
    development: list[str] = []
    heldout: list[str] = []
    for ids in by_type.values():
        ranked = sorted(ids, key=lambda i: (hashlib.sha256(f"{seed}:{i}".encode()).hexdigest(), i))
        cut = _heldout_count(len(ranked))
        heldout += ranked[:cut]
        development += ranked[cut:]
    return SplitManifest(
        algorithm=ALGORITHM,
        seed=seed,
        dataset_sha256=dataset.sha256,
        development_ids=tuple(sorted(development)),
        heldout_ids=tuple(sorted(heldout)),
    )


def verify_manifest(manifest: SplitManifest, dataset: Dataset) -> None:
    if manifest.dataset_sha256 != dataset.sha256:
        raise SplitError("the question file changed: manifest dataset hash does not match")
    if manifest.algorithm != ALGORITHM:
        raise SplitError(f"unknown split algorithm {manifest.algorithm!r}")
    if build_split(dataset, manifest.seed) != manifest:
        raise SplitError("the manifest differs from the split recomputed from the dataset")


def write_manifest(manifest: SplitManifest, path: Path) -> None:
    payload = {**manifest.model_dump(mode="json"), "digest": manifest.digest()}
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    except FileExistsError as error:
        raise SplitError(f"{path.name} exists; a registered split is never overwritten") from error


def read_manifest(path: Path) -> SplitManifest:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        digest = raw.pop("digest")
        manifest = SplitManifest.model_validate(raw)
    except (OSError, ValueError, KeyError, ValidationError) as error:
        raise SplitError(
            f"cannot read split manifest {path.name}: {type(error).__name__}"
        ) from error
    if manifest.digest() != digest:
        raise SplitError(f"{path.name}: digest mismatch, the manifest was altered")
    return manifest
