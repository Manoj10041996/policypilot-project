"""One real eCFR request. Never runs by default: it needs network access and separate approval.

Run only when approved:
``RUN_ECFR_LIVE_SMOKE=1 uv run pytest tests/integration/test_live_regulations_smoke.py -m live``
"""

import os
from datetime import date
from pathlib import Path

import pytest

from app.tools.live_regulations import LiveRegulationClient
from app.tools.regulations import RegulationEvidence

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("RUN_ECFR_LIVE_SMOKE") != "1",
        reason="set RUN_ECFR_LIVE_SMOKE=1 (approval required) to call eCFR",
    ),
]


def test_one_dated_section_from_ecfr(tmp_path: Path) -> None:
    client = LiveRegulationClient(tmp_path, timeout_seconds=30, max_retries=1)
    result = client.section("reg-e", "1005.11", date(2024, 1, 15))
    assert isinstance(result, RegulationEvidence), result
    assert result.version_effective_date <= date(2024, 1, 15)
    assert "notice of error" in result.text.lower()
