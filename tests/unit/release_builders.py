"""A synthetic reference root and synthetic change releases for the release-processing tests.

The corpus is a few small HTML pages recorded by the real baseline builder, so the releases run
against a real catalog. Nothing is read from the supplied corpus. The baseline holds:

- ``CPS-SOP-900`` v1 and v2 (v2 supersedes v1), v2 at the live path;
- ``WI-900`` v1, a wiki page with no status;
- ``DOP-900`` v2 twice, as two different copies (an identity collision);
- ``POL-900`` v1, which no release touches.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from app.ingestion import catalog_build
from app.ingestion.inventory import CORPUS_RELATIVE_PATH, REGISTRY_COLUMNS, REGISTRY_RELATIVE_PATH

SOP = "CPS-SOP-900"
SOP_PATH = "wiki/lib/sop.html"
SOP_V1_PATH = "wiki/lib/_Versions/sop-v1.html"
WIKI = "WI-900"
WIKI_PATH = "wiki/OpsWiki/referring.html"
DOP = "DOP-900"
DOP_OFFICIAL = "wiki/archive/dop-v2.html"
DOP_COPY = "shared-drive/legacy/dop FINAL.html"
POLICY_PATH = "wiki/lib/pol.html"
BULLETIN = "OB-900"
BULLETIN_PATH = "wiki/lib/bulletin.html"


def page(
    doc_id: str,
    version: int,
    body: str,
    *,
    effective: str | None = None,
    status: str | None = "Active",
    supersedes: str | None = None,
) -> bytes:
    rows = [("Document ID", doc_id), ("Version", f"{version}.0")]
    if status:
        rows.append(("Status", status))
    if effective:
        rows.append(("Effective Date", effective))
    if supersedes:
        rows.append(("Supersedes", supersedes))
    table = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return (
        f"<html><head><title>{doc_id}</title></head><body><h1>{doc_id}</h1>"
        "<h2>Document Control</h2><table><tr><th>Field</th><th>Value</th></tr>"
        f"{table}</table><h2>Purpose</h2><p>{body}</p></body></html>"
    ).encode()


BASELINE_PAGES: dict[str, tuple[bytes, str, str, str, str]] = {
    # path: (bytes, doc_id, version, status, effective date)
    SOP_V1_PATH: (
        page(SOP, 1, "Old steps.", effective="2023-06-05"),
        SOP,
        "1",
        "superseded",
        "2023-06-05",
    ),
    SOP_PATH: (
        page(
            SOP,
            2,
            "Current steps.",
            effective="2025-01-15",
            supersedes=f"{SOP} v1.0 dated 2023-06-05",
        ),
        SOP,
        "2",
        "active",
        "2025-01-15",
    ),
    WIKI_PATH: (
        page(WIKI, 1, "Send fraud referrals here.", effective="2020-05-01", status=None),
        WIKI,
        "1",
        "",
        "2020-05-01",
    ),
    DOP_OFFICIAL: (
        page(DOP, 2, "Official legacy text.", effective="2021-09-01", status=None),
        DOP,
        "2",
        "",
        "2021-09-01",
    ),
    DOP_COPY: (
        page(DOP, 2, "Edited unofficial text.", effective="2021-09-01", status=None),
        DOP,
        "2",
        "",
        "2021-09-01",
    ),
    POLICY_PATH: (
        page("POL-900", 1, "Policy text.", effective="2024-01-01"),
        "POL-900",
        "1",
        "active",
        "2024-01-01",
    ),
}


def write_reference_root(root: Path) -> None:
    rows = [",".join(REGISTRY_COLUMNS)]
    for path, (data, doc_id, version, status, effective) in BASELINE_PAGES.items():
        target = root / CORPUS_RELATIVE_PATH / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        rows.append(f"{path},PolicyHub,{doc_id},Title,{version},{status},{effective},A,2025-02-18")
    registry = root / REGISTRY_RELATIVE_PATH
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text("\n".join(rows) + "\n", encoding="utf-8")


def build_baseline(tmp_path: Path) -> Path:
    """A baseline catalog of the synthetic corpus, built by the production builder."""
    root = tmp_path / "reference"
    write_reference_root(root)
    catalog = tmp_path / "catalog.sqlite"
    catalog_build.build_catalog(root, catalog, transcript_dir=root / "no-ocr")
    return catalog


def upsert(
    event_id: str,
    doc_id: str,
    version: int,
    effective: str,
    path: str,
    data: bytes,
    *,
    supersedes: tuple[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "emitted_at": "2026-11-25T09:00:00-05:00",
        "source_system": "PolicyHub",
        "action": "UPSERT",
        "doc_id": doc_id,
        "version": version,
        "title": f"{doc_id} v{version}",
        "effective_from": effective,
        "file": f"files/{path}",
        "target_path": path,
        "sha256": hashlib.sha256(data).hexdigest(),
        "supersedes": None
        if supersedes is None
        else {"doc_id": supersedes[0], "version": supersedes[1]},
        "comment": "synthetic",
        "_data": data,
    }


def retire(event_id: str, doc_id: str, version: int, effective: str, path: str) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "emitted_at": "2026-11-27T14:30:00-05:00",
        "source_system": "OpsWiki",
        "action": "RETIRE",
        "doc_id": doc_id,
        "version": version,
        "title": "retire",
        "effective_from": effective,
        "target_path": path,
        "comment": "synthetic",
    }


def delete(event_id: str, effective: str, path: str) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "emitted_at": "2026-11-27T14:30:00-05:00",
        "source_system": "Shared drive",
        "action": "DELETE",
        "doc_id": None,
        "version": None,
        "title": "delete",
        "effective_from": effective,
        "target_path": path,
        "comment": "synthetic",
    }


def write_release(parent: Path, name: str, events: Sequence[Mapping[str, Any]]) -> Path:
    """Write ``events.jsonl`` and the payload files of one release directory."""
    directory = parent / name
    directory.mkdir(parents=True, exist_ok=True)
    lines = []
    for event in events:
        record = {k: v for k, v in event.items() if k != "_data"}
        if "_data" in event:
            target = directory / record["file"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(event["_data"])
        lines.append(json.dumps(record))
    (directory / "events.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def release_one(parent: Path) -> Path:
    return write_release(
        parent,
        "release-01_2026-11-25",
        [
            upsert(
                "evt_1",
                SOP,
                3,
                "2026-12-01",
                SOP_PATH,
                page(SOP, 3, "New steps.", effective="2026-12-01"),
                supersedes=(SOP, 2),
            ),
            upsert(
                "evt_2",
                BULLETIN,
                1,
                "2026-11-25",
                BULLETIN_PATH,
                page(BULLETIN, 1, "Threshold raised."),
            ),
        ],
    )


def release_two(parent: Path) -> Path:
    return write_release(
        parent,
        "release-02_2026-11-27",
        [
            upsert(
                "evt_3",
                BULLETIN,
                2,
                "2026-11-27",
                BULLETIN_PATH,
                page(BULLETIN, 2, "Scope corrected."),
                supersedes=(BULLETIN, 1),
            ),
            retire("evt_4", WIKI, 1, "2026-11-27", WIKI_PATH),
            delete("evt_5", "2026-11-27", DOP_COPY),
        ],
    )


def release_three(parent: Path) -> Path:
    return write_release(
        parent,
        "release-03_2026-11-28",
        [
            upsert(
                "evt_6",
                BULLETIN,
                3,
                "2026-11-28",
                BULLETIN_PATH,
                page(BULLETIN, 3, "Date corrected."),
                supersedes=(BULLETIN, 2),
            )
        ],
    )
