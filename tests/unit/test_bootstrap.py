"""Bootstrap checks: interpreter, package installation and environment-file hygiene."""

import importlib.metadata
import platform
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DISTRIBUTION_NAME = "policypilot-project"

# Keys whose values are credentials and must never carry a value in the example file.
SECRET_KEY_SUFFIXES = ("_API_KEY", "_PASSWORD", "_SECRET", "_TOKEN")
# Keys that must stay unset until explicitly configured (model choice, paid-run budget).
MUST_BE_UNSET = (
    "POLICYPILOT_CHAT_MODEL",
    "POLICYPILOT_EMBEDDING_MODEL",
    "POLICYPILOT_MAX_RUN_COST_USD",
)
# Shapes of real credentials from the providers this project uses.
CREDENTIAL_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),  # OpenAI
    re.compile(r"pcsk_[A-Za-z0-9_]{20,}"),  # Pinecone
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY"),
)


def project_version() -> str:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return pyproject["project"]["version"]


def read_env_example() -> dict[str, str]:
    entries: dict[str, str] = {}
    for line_number, raw in enumerate(
        (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines(), 1
    ):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        assert separator, f"line {line_number} is not KEY=VALUE"
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", key), f"line {line_number} has an invalid key"
        assert key not in entries, f"{key} is defined twice"
        entries[key] = value.strip()
    return entries


def test_interpreter_matches_python_version_file() -> None:
    pinned = (REPO_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert platform.python_version() == pinned


def test_app_imports_with_version_from_pyproject() -> None:
    import app

    assert app.__version__ == project_version()


def test_app_is_installed_in_environment() -> None:
    assert importlib.metadata.version(DISTRIBUTION_NAME) == project_version()


def test_app_imports_outside_project_root(tmp_path: Path) -> None:
    # -I (isolated mode) drops the current directory and PYTHON* variables from the import path,
    # so the import can only succeed through the installed project.
    result = subprocess.run(
        [sys.executable, "-I", "-c", "import app; print(app.__version__); print(app.__file__)"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    version, module_file = result.stdout.splitlines()
    assert version == project_version()
    assert Path(module_file).resolve() == REPO_ROOT / "app" / "__init__.py"


def test_env_example_contains_only_placeholders() -> None:
    entries = read_env_example()
    assert entries, ".env.example defines no settings"
    for key, value in entries.items():
        if key.endswith(SECRET_KEY_SUFFIXES) or key in MUST_BE_UNSET:
            assert value == "", f"{key} must be empty in .env.example"
        for pattern in CREDENTIAL_PATTERNS:
            assert not pattern.search(value), f"{key} looks like a real credential"
    assert any(key.endswith(SECRET_KEY_SUFFIXES) for key in entries), (
        "expected credential placeholders"
    )
    assert set(MUST_BE_UNSET) <= entries.keys()


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        (".env", True),
        (".env.local", True),
        ("config/production.env", True),
        (".env.example", False),
    ],
)
def test_env_files_ignore_rules(path: str, ignored: bool) -> None:
    # --no-index checks the .gitignore rules only, whether or not the file exists or is tracked.
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", path],
        cwd=REPO_ROOT,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr
    assert (result.returncode == 0) is ignored
