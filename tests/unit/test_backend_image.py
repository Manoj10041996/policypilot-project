"""Static contract for the backend image and its Compose service. Reads files only."""

import re
import tomllib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE: dict[str, Any] = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
BACKEND: dict[str, Any] = COMPOSE["services"]["backend"]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
INSTRUCTIONS = "\n".join(
    ln for ln in DOCKERFILE.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
)
IGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()


def test_the_base_image_is_pinned_by_digest() -> None:
    froms = [ln for ln in INSTRUCTIONS.splitlines() if ln.startswith("FROM ")]
    assert froms and all(re.search(r"@sha256:[0-9a-f]{64}( AS \w+)?$", ln) for ln in froms)


def test_dependencies_come_from_the_lock_without_development_tools() -> None:
    assert "uv sync --locked --no-dev" in INSTRUCTIONS


def test_it_runs_unprivileged_on_the_application_only() -> None:
    users = [ln.split()[1] for ln in INSTRUCTIONS.splitlines() if ln.startswith("USER ")]
    assert users and users[-1] not in {"root", "0"}
    assert "app.main:app" in INSTRUCTIONS


def test_no_secret_data_or_environment_file_can_enter_the_image() -> None:
    assert IGNORE[[ln.startswith("*") for ln in IGNORE].index(True)] == "*"  # an allowlist
    allowed = {ln[1:] for ln in IGNORE if ln.startswith("!")}
    assert not any(name.startswith((".env", "p1-", "artifacts", ".git")) for name in allowed)
    assert not re.search(r"(?i)(api_key|password|secret)\s*=", INSTRUCTIONS)


def test_the_service_is_local_read_only_and_waits_for_the_graph() -> None:
    assert BACKEND["ports"] == ["127.0.0.1:8000:8000"]
    assert BACKEND["read_only"] is True
    assert BACKEND["depends_on"]["neo4j"]["condition"] == "service_healthy"
    volumes = [str(v) for v in BACKEND["volumes"]]
    assert "./p1-policypilot:/reference:ro" in volumes
    assert "./artifacts:/opt/project/artifacts" in volumes
    assert BACKEND["environment"]["NEO4J_URI"] == "bolt://neo4j:7687"
    assert "healthcheck" in BACKEND


def test_credentials_come_from_the_environment_and_are_never_written_here() -> None:
    for name, value in BACKEND["environment"].items():
        assert not re.search(r"(?i)key|password", name) or str(value).startswith("${"), name
    assert BACKEND["env_file"] == [{"path": ".env", "required": False}]


def test_linux_gets_the_cpu_build_of_torch_and_windows_the_gpu_build() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    sources = {s["marker"]: s["index"] for s in project["tool"]["uv"]["sources"]["torch"]}
    assert sources == {
        "sys_platform == 'win32'": "pytorch-cu128",
        "sys_platform == 'linux'": "pytorch-cpu",
    }
    assert all(index["explicit"] for index in project["tool"]["uv"]["index"])


def test_the_image_can_embed_questions_without_downloading_anything() -> None:
    assert "uv sync --locked --no-dev --group local" in INSTRUCTIONS
    environment = BACKEND["environment"]
    assert environment["HF_HUB_OFFLINE"] == "1" and environment["HF_HOME"] == "/models"
    assert environment["HF_MODULES_CACHE"].startswith("/tmp/")  # the only writable place
    assert any(str(v).endswith(":/models:ro") for v in BACKEND["volumes"])


def test_the_local_model_server_is_the_host_machine_only() -> None:
    assert BACKEND["environment"]["POLICYPILOT_OLLAMA_URL"] == (
        "http://host.docker.internal:11434"
    )
    assert BACKEND["extra_hosts"] == ["host.docker.internal:host-gateway"]
