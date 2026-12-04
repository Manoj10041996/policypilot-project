"""Offline smoke test: the quality-check entry point starts in a fresh process, no services."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_check_command_starts_offline() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "scripts.check", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "ruff format --check ." in result.stdout
    assert "pytest -m not live" in result.stdout
