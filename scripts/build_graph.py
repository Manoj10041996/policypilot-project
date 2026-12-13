"""Build the code-derived knowledge graph of a corpus state in Neo4j.

Usage:
    uv run python -m scripts.build_graph --workspace corpuslocal             # counts only
    uv run python -m scripts.build_graph --workspace corpuslocal --execute   # write
    uv run python -m scripts.build_graph --workspace corpuslocal --release 1 --execute

No model and no network beyond the local Neo4j. Writes are idempotent and scoped to the
workspace; versions a release deleted are removed from it.
exit codes: 0 success, 2 unusable input or configuration
"""

import argparse
import collections
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from neo4j import GraphDatabase

from app.core.config import (
    LIGHTRAG_WORKSPACE_PATTERN,
    ConfigurationError,
    Settings,
    load_settings,
)
from app.knowledge_graph.build import build_corpus_graph
from app.knowledge_graph.lineage_store import delete_version, write_edges, write_links
from app.knowledge_graph.regulation_links import RegulationIndex
from app.lifecycle.apply import STATE_FILE, state_dir
from app.lifecycle.release_facts import served_versions
from app.storage.catalog import CatalogError, VersionCatalog

REGULATION_INDEX: Final = Path("data") / "real" / "regulations" / "versions_index.csv"
EMPTY_REGULATIONS: Final = RegulationIndex(frozenset(), frozenset())
_RESERVED: Final = ("task19", "smoke")


def _regulations(root: Path) -> RegulationIndex:
    return RegulationIndex.from_csv(root / REGULATION_INDEX)


def _driver(settings: Settings) -> Any:
    if settings.neo4j_password is None:
        raise ConfigurationError("NEO4J_PASSWORD must be set")
    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password.get_secret_value()),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.build_graph",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--release", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        workspace = args.workspace
        if not LIGHTRAG_WORKSPACE_PATTERN.fullmatch(workspace) or workspace.startswith(_RESERVED):
            raise ConfigurationError("choose a lowercase workspace that is not the sample's")
        path = settings.catalog_path
        if args.release:
            path = state_dir(settings.release_dir, args.release) / STATE_FILE
        if not path.is_file():
            raise ConfigurationError("the catalog of this state is missing")
        with VersionCatalog.open(path) as catalog:
            graph = build_corpus_graph(catalog, _regulations(settings.reference_root))
        _, deleted = served_versions(path, include_provisional=True)
        report: dict[str, Any] = {
            "mode": "execute" if args.execute else "dry-run",
            "workspace": workspace,
            "release": args.release,
            "edges": dict(sorted(collections.Counter(e.relation for e in graph.edges).items())),
            "links": len(graph.links),
            "link_relations": dict(
                sorted(collections.Counter(x.relation.value for x in graph.links).items())
            ),
            "unresolved_references": graph.unresolved,
            "removed_versions": list(deleted),
        }
        if args.execute:
            driver = _driver(settings)
            try:
                for key in deleted:
                    delete_version(driver, settings.neo4j_database, workspace, key)
                kept = tuple(e for e in graph.edges if e.source_key not in deleted)
                write_edges(driver, settings.neo4j_database, workspace, kept)
                write_links(
                    driver,
                    settings.neo4j_database,
                    workspace,
                    tuple(x for x in graph.links if x.source_key not in deleted),
                )
            finally:
                driver.close()
    except (ConfigurationError, CatalogError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
