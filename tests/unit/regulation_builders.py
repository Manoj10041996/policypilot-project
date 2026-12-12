"""A synthetic reference root with versioned regulation files, an index and a manifest.

The section texts are written for these tests (they contain the phrases the rule provider checks,
with the same numbers as the real rules); nothing is copied from the supplied data.
"""

import hashlib
import json
from pathlib import Path

GENERATED = "2024-06-30T12:00:00+00:00"  # the snapshot date: coverage ends here
SNAPSHOT_DATE = "2024-06-30"

REG_E_TEXT = """# § 1005.11 Procedures for resolving errors.

(b)(1)(i) Is received by the institution no later than 60 days after the institution sends the
periodic statement. (2) A financial institution may require written confirmation within 10
business days of an oral notice.
(c)(1) It shall determine whether an error occurred within 10 business days of receiving a notice
of error, report the results within three business days after completing its investigation and
correct the error within one business day after determining that an error occurred.
(2) It may take up to 45 days from receipt of a notice of error, provided it provisionally credits
the account within 10 business days of receiving the error notice. The institution requires but
does not receive written confirmation within 10 business days of an oral notice of error. It
informs the consumer, within two business days after the provisional crediting.
(3) The applicable time is 20 business days in place of 10 business days for a transfer within 30
days after the first deposit to the account was made. The applicable time is 90 days in place of
45 days if the transfer: was not initiated within a state; resulted from a point-of-sale debit
card transaction.
"""

REG_Z_TEXT = """# § 1026.13 Billing error resolution.

(b) A billing error notice is a written notice that is received no later than 60 days after the
creditor transmitted the first periodic statement that reflects the alleged billing error.
(c)(1) The creditor shall acknowledge within 30 days of receiving a billing error notice. (2) It
shall resolve within 2 complete billing cycles (but in no event later than 90 days).
"""


def front_matter(body: str, effective: str, next_date: str | None) -> str:
    return (
        "---\n"
        f'version_effective_date: "{effective}"\n'
        f"next_version_date: {json.dumps(next_date)}\n"
        "---\n\n"
        f"{body}"
    )


class Root:
    """Builds the files; ``write`` produces the index and manifest."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.real = path / "data" / "real"
        self.rows: list[dict[str, str]] = []

    def version(
        self,
        regulation: str,
        section: str,
        effective: str,
        next_date: str | None,
        body: str,
        *,
        removed: str = "False",
    ) -> None:
        relative = f"regulations/{regulation}/{section}/{effective}.md"
        target = self.real / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(front_matter(body, effective, next_date).encode("utf-8"))
        self.rows.append(
            {
                "regulation": regulation,
                "part": "1005" if regulation == "reg-e" else "1026",
                "section_id": section,
                "title": f"Section {section}",
                "version_effective_date": effective,
                "next_version_date": next_date or "",
                "substantive": "True",
                "removed_flag_in_ecfr": removed,
                "file": relative,
                "chars": str(len(body)),
                "source_url": f"https://www.ecfr.gov/{regulation}/{section}/{effective}",
            }
        )

    def write(self) -> Path:
        columns = list(self.rows[0])
        lines = [",".join(columns)]
        lines += [",".join(row[c] for c in columns) for row in self.rows]
        index = self.real / "regulations" / "versions_index.csv"
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        files = [
            {
                "path": row["file"],
                "sha256": hashlib.sha256((self.real / row["file"]).read_bytes()).hexdigest(),
            }
            for row in self.rows
        ]
        manifest = {"generated_utc": GENERATED, "files": files}
        (self.real / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
        return self.path


def standard_root(path: Path) -> Path:
    """Reg E 1005.11 (two versions), Reg Z 1026.13 (one) and a later-added section."""
    root = Root(path)
    root.version("reg-e", "1005.11", "2017-01-01", "2019-04-01", "OLD TEXT\n" + REG_E_TEXT)
    root.version("reg-e", "1005.11", "2019-04-01", None, REG_E_TEXT)
    root.version("reg-z", "1026.13", "2017-01-01", None, REG_Z_TEXT)
    root.version("reg-e", "1005.99", "2020-01-01", None, "Added later.\n")
    return root.write()


def pins(root: Path) -> dict[tuple[str, str], dict[str, str]]:
    """The verified-version table for a synthetic root: the two rule sections' real hashes."""
    manifest = json.loads((root / "data" / "real" / "MANIFEST.json").read_text(encoding="utf-8"))
    table: dict[tuple[str, str], dict[str, str]] = {}
    for entry in manifest["files"]:
        _, regulation, section, name = entry["path"].split("/")
        if section in {"1005.11", "1026.13"}:
            table.setdefault((regulation, section), {})[name.removesuffix(".md")] = entry["sha256"]
    return table
