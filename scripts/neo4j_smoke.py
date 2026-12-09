"""Check that the Neo4j container is reachable with the configured credentials (Task 15).

Usage: ``uv run python -m scripts.neo4j_smoke``

Prints the server version and edition as JSON. Exit codes: 0 connected; 1 the check failed (server
unreachable, wrong credentials or missing password); 2 the configuration is invalid.
"""

import argparse
import json
import sys
from collections.abc import Sequence

from app.core.config import ConfigurationError, load_settings
from app.storage.neo4j_check import Neo4jCheckError, check_connection

DESCRIPTION = """\
Connect to Neo4j with NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD from the environment or .env,
run a read-only version query and print the result. Timeouts and retries are bounded by
POLICYPILOT_REQUEST_TIMEOUT_SECONDS (capped at 10 s per step) and POLICYPILOT_MAX_RETRIES.
The password is never printed.

exit codes: 0 connected, 1 check failed, 2 invalid configuration
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.neo4j_smoke",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.parse_args(argv)
    try:
        status = check_connection(load_settings())
    except ConfigurationError as error:
        print(f"configuration error: {error}", file=sys.stderr)
        return 2
    except Neo4jCheckError as error:
        print(f"neo4j check failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"uri": status.uri, "version": status.version, "edition": status.edition}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
