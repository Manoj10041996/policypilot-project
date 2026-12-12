"""Local regulation text first; the live API only when necessary and authorized (slice 3).

Live is considered only when the local snapshot cannot answer because the date is after its
coverage, the section is not in its index, or it has no version for the date. It is never used
to replace a damaged local file or to reach before eCFR history, and a failed live lookup never
falls back to other local text.
"""

from datetime import date
from typing import Final

from app.core.config import Settings
from app.tools.live_regulations import LiveRegulationClient
from app.tools.regulations import (
    LocalRegulations,
    RegulationEvidence,
    RegulationUnavailable,
    UnavailableReason,
)

NOT_AUTHORIZED: Final = "not_authorized"
_LIVE_MAY_HELP: Final = frozenset(
    {
        UnavailableReason.BEYOND_COVERAGE,
        UnavailableReason.SECTION_UNKNOWN,
        UnavailableReason.NO_VERSION,
    }
)


class RegulationRetriever:
    def __init__(
        self,
        local: LocalRegulations,
        *,
        live: LiveRegulationClient | None = None,
        allow_live: bool = False,
    ) -> None:
        self._local = local
        self._live = live
        self._allow_live = allow_live

    @classmethod
    def from_settings(cls, settings: Settings) -> "RegulationRetriever":
        live = None
        if settings.allow_live_regulation_apis:
            live = LiveRegulationClient(
                settings.regulation_cache_dir,
                timeout_seconds=settings.request_timeout_seconds,
                max_retries=settings.max_retries,
            )
        return cls(
            LocalRegulations(settings.reference_root),
            live=live,
            allow_live=settings.allow_live_regulation_apis,
        )

    @property
    def live_enabled(self) -> bool:
        return self._allow_live and self._live is not None

    def retrieve(
        self, regulation: str, section: str, as_of: date
    ) -> RegulationEvidence | RegulationUnavailable:
        found = self._local.lookup(regulation, section, as_of)
        if isinstance(found, RegulationEvidence) or found.reason not in _LIVE_MAY_HELP:
            return found
        if not self._allow_live or self._live is None:
            return RegulationUnavailable(found.reason, NOT_AUTHORIZED)
        result = self._live.section(regulation, section, as_of)
        if isinstance(result, RegulationEvidence):
            return result
        return RegulationUnavailable(found.reason, result.reason.value)
