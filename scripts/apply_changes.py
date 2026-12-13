"""Apply one change release to a new, staged state; the baseline catalog is never written to.

Usage:
    uv run python -m scripts.apply_changes --release p1-policypilot/changes/<release-directory>
    uv run python -m scripts.apply_changes --build-baseline-index
    uv run python -m scripts.apply_changes --release <directory> --offline-index

All logic lives in ``app.lifecycle.apply``; this module only parses arguments and prints.
"""

import argparse
import asyncio
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from app.core.config import ConfigurationError, load_settings
from app.ingestion.sample_indexing import IndexingNeedsAttentionError, JournalCorruptError
from app.lifecycle.apply import ApplyError, apply_release, build_baseline_index
from app.lifecycle.release_index import open_offline_index
from app.lifecycle.releases import ReleaseError
from app.storage.catalog import CatalogError

DESCRIPTION = """\
Apply a change release to a copy of the previous state and publish it as
<state-dir>/release_N (state.sqlite, report.json and, when indexed, index/). Release 1 starts from
the baseline catalog, release N from state N-1; releases apply in order. Every event, path and
payload hash is checked first, and a release is published whole or not at all. Running a published
release again changes nothing. The baseline catalog and the earlier states are only read.

--offline-index keeps a file-backed LightRAG index inside each state, with hash "embeddings" and
no extraction model. It shows that the right versions are added and removed, but it
cannot answer questions. It needs --build-baseline-index once. No command here makes a model or
network call.

exit codes: 0 applied or unchanged, 2 unusable input or configuration (nothing published),
3 the index could not be brought to a confirmed state (nothing published)
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.apply_changes",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--release", type=Path, help="one release-NN_YYYY-MM-DD directory")
    action.add_argument(
        "--build-baseline-index",
        action="store_true",
        help="index the baseline versions offline into <state-dir>/baseline",
    )
    parser.add_argument(
        "--offline-index", action="store_true", help="also update the state's offline index"
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="where states are published (default: POLICYPILOT_RELEASE_DIR)",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="baseline catalog, read only (default: POLICYPILOT_CATALOG_PATH)",
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        state_root: Path = args.state_dir or settings.release_dir
        catalog: Path = args.catalog or settings.catalog_path
        result: BaseModel
        if args.build_baseline_index:
            result = asyncio.run(
                build_baseline_index(
                    state_root=state_root, baseline_catalog=catalog, index=open_offline_index
                )
            )
        else:
            result = asyncio.run(
                apply_release(
                    args.release,
                    state_root=state_root,
                    baseline_catalog=catalog,
                    index=open_offline_index if args.offline_index else None,
                )
            )
    except IndexingNeedsAttentionError as error:
        print(f"apply_changes: {error}", file=sys.stderr)
        return 3
    except (
        ApplyError,
        CatalogError,
        ConfigurationError,
        JournalCorruptError,
        ReleaseError,
        ValueError,
        OSError,
        sqlite3.Error,
    ) as error:
        print(f"apply_changes: {error}", file=sys.stderr)
        return 2

    print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
