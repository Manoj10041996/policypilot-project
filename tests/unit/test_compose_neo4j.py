"""Static contract for the ``neo4j`` service in ``compose.yaml`` (Task 15).

These tests only read the file; they never start Docker. They protect the decisions that matter:
a pinned image, persistent storage, a health check, localhost-only ports, credentials taken from
the environment (never written in the file), APOC off, and no change to the OCR service or to
commands that do not use Neo4j.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE_TEXT = (ROOT / "compose.yaml").read_text(encoding="utf-8")
COMPOSE: dict[str, Any] = yaml.safe_load(COMPOSE_TEXT)
NEO4J: dict[str, Any] = COMPOSE["services"]["neo4j"]
PINNED_IMAGE = re.compile(r"^neo4j:\d+\.\d+\.\d+-community@sha256:[0-9a-f]{64}$")


DOCKERFILE = (ROOT / "docker" / "neo4j" / "Dockerfile").read_text(encoding="utf-8")


def test_service_builds_the_local_image_from_the_dockerfile() -> None:
    assert NEO4J["image"] == "policypilot-neo4j:5.26.34"
    assert NEO4J["build"]["dockerfile"] == "docker/neo4j/Dockerfile"
    assert (ROOT / NEO4J["build"]["dockerfile"]).is_file()


def test_dockerfile_uses_the_pinned_official_image() -> None:
    from_lines = [ln for ln in DOCKERFILE.splitlines() if ln.startswith("FROM ")]
    assert len(from_lines) == 1
    assert PINNED_IMAGE.fullmatch(from_lines[0].removeprefix("FROM ")), from_lines[0]
    assert "latest" not in from_lines[0]


def test_dockerfile_copies_nothing_and_takes_no_credentials() -> None:
    instructions = {ln.split()[0] for ln in DOCKERFILE.splitlines() if ln and ln[0].isalpha()}
    assert instructions <= {"FROM", "LABEL"}, instructions
    code = "\n".join(ln for ln in DOCKERFILE.splitlines() if not ln.lstrip().startswith("#"))
    assert "PASSWORD" not in code.upper()
    assert "SECRET" not in code.upper()


def test_data_lives_in_a_declared_named_volume() -> None:
    data_mounts = [v for v in NEO4J["volumes"] if str(v).endswith(":/data")]
    assert len(data_mounts) == 1
    volume_name = str(data_mounts[0]).split(":")[0]
    assert not volume_name.startswith((".", "/", "~")), "must be a named volume, not a bind mount"
    assert volume_name in COMPOSE["volumes"]


def test_health_check_is_bounded() -> None:
    check = NEO4J["healthcheck"]
    assert "cypher-shell" in " ".join(check["test"])
    for key in ("interval", "timeout", "retries", "start_period"):
        assert key in check, key


def test_ports_are_published_on_loopback_only() -> None:
    assert NEO4J["ports"], "Bolt must be reachable from the host"
    for port in NEO4J["ports"]:
        assert str(port).startswith("127.0.0.1:"), port


def test_credentials_come_from_the_environment_not_the_file() -> None:
    script = " ".join(NEO4J["entrypoint"])
    assert "NEO4J_AUTH" in script
    environment = NEO4J["environment"]
    assert environment["PP_GRAPH_USER"] == "${NEO4J_USERNAME:-neo4j}"
    assert environment["PP_GRAPH_PASSWORD"] == "${NEO4J_PASSWORD:-}"
    # The container refuses to start without a password (the start script checks it).
    assert "exit 1" in script


def test_apoc_is_disabled() -> None:
    settings_text = " ".join(f"{k}={v}" for k, v in NEO4J["environment"].items()).lower()
    assert "apoc" not in settings_text
    assert "NEO4J_PLUGINS" not in NEO4J["environment"]
    assert not any("plugins" in str(v) for v in NEO4J["volumes"])


def test_no_required_interpolation_so_other_services_keep_working() -> None:
    # `${VAR:?message}` makes every compose command fail when VAR is unset, including OCR runs.
    assert ":?" not in COMPOSE_TEXT


def test_ocr_service_is_unchanged() -> None:
    ocr = COMPOSE["services"]["ocr"]
    assert ocr["network_mode"] == "none"
    assert ocr["read_only"] is True
    assert ocr["profiles"] == ["ocr"]
    assert ocr["image"] == "policypilot-ocr:1"
    assert "neo4j" not in " ".join(ocr.get("depends_on", []))


@pytest.mark.parametrize("name", ["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"])
def test_env_example_documents_the_credential_variables(name: str) -> None:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert re.search(rf"^{name}=", text, re.MULTILINE)
    if name == "NEO4J_PASSWORD":
        assert re.search(r"^NEO4J_PASSWORD=$", text, re.MULTILINE), "template must stay empty"
