"""The eCFR / Federal Register client and local-first retrieval, with a fake transport.

No test here reaches the network (the offline guard would fail it if one tried). The response
bodies are hand-made to the documented shapes.
"""

import gzip
import json
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from app.core.config import load_settings
from app.tools.live_regulations import (
    FinalRule,
    HttpResponse,
    LiveReason,
    LiveRegulationClient,
    LiveUnavailable,
    TransportError,
    UrllibTransport,
)
from app.tools.regulation_retrieval import RegulationRetriever
from app.tools.regulations import (
    LocalRegulations,
    RegulationEvidence,
    RegulationUnavailable,
    UnavailableReason,
)
from tests.unit.regulation_builders import standard_root

TODAY = date(2026, 1, 15)
AS_OF = date(2025, 3, 10)

VERSIONS = {
    "content_versions": [
        {"date": "2019-04-01", "identifier": "1005.11", "issue_date": "2019-04-01"},
        {"date": "2024-07-01", "identifier": "1005.11", "issue_date": "2024-07-01"},
        {"date": "2025-06-01", "identifier": "1005.11", "issue_date": "2025-06-01"},
        {"date": "2024-07-01", "identifier": "1005.12", "issue_date": "2024-07-01"},
    ]
}
XML = (
    b'<DIV8 N="1005.11" TYPE="SECTION"><HEAD>\xc2\xa7 1005.11 Procedures for resolving errors.'
    b"</HEAD><P>(a) <I>Definition of error</I>.</P><P>(b) Notice.</P></DIV8>"
)


def response(body: bytes, status: int = 200, **headers: str) -> HttpResponse:
    return HttpResponse(status=status, headers=headers, body=body)


class FakeTransport:
    """Answers by path; records every request. ``script`` overrides answers in order."""

    def __init__(
        self, script: list[HttpResponse | Exception] | None = None, xml: bytes = XML
    ) -> None:
        self.calls: list[tuple[str, Mapping[str, str], float]] = []
        self.script = list(script or [])
        self.xml = xml

    def get(self, url: str, headers: Mapping[str, str], timeout: float) -> HttpResponse:
        self.calls.append((url, headers, timeout))
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        path = urlsplit(url).path
        if "/versions/" in path:
            return response(json.dumps(VERSIONS).encode())
        return response(self.xml)


class Clock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock() -> Clock:
    return Clock()


def make_client(
    tmp_path: Path,
    transport: FakeTransport,
    clock: Clock,
    *,
    max_retries: int = 2,
    today: Callable[[], date] = lambda: TODAY,
) -> LiveRegulationClient:
    return LiveRegulationClient(
        tmp_path / "cache",
        transport=transport,
        timeout_seconds=12.5,
        max_retries=max_retries,
        today=today,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )


def section(client: LiveRegulationClient, as_of: date = AS_OF) -> RegulationEvidence:
    result = client.section("reg-e", "1005.11", as_of)
    assert isinstance(result, RegulationEvidence), result
    return result


def failure(client: LiveRegulationClient, as_of: date = AS_OF) -> LiveReason:
    result = client.section("reg-e", "1005.11", as_of)
    assert isinstance(result, LiveUnavailable), result
    return result.reason


# --- the date-specific request ---


def test_requests_the_requested_date_with_the_documented_headers(
    tmp_path: Path, clock: Clock
) -> None:
    transport = FakeTransport()
    item = section(make_client(tmp_path, transport, clock))
    versions_url, full_url = (call[0] for call in transport.calls)
    assert versions_url == (
        "https://www.ecfr.gov/api/versioner/v1/versions/title-12.json?part=1005"
    )
    assert full_url == (
        "https://www.ecfr.gov/api/versioner/v1/full/2025-03-10/title-12.xml"
        "?part=1005&section=1005.11"
    )
    for _, headers, timeout in transport.calls:
        assert headers["Accept-Encoding"] == "gzip"
        assert headers["User-Agent"].startswith("PolicyPilot")
        assert "@" not in headers["User-Agent"]  # no personal contact details
        assert timeout == 12.5
    assert item.origin == "live_ecfr"
    assert item.source_url == full_url
    assert item.as_of == AS_OF
    assert item.coverage_through is None
    assert item.reg_ref == "12 CFR 1005.11"
    assert "(a) Definition of error." in item.text and "(b) Notice." in item.text


def test_the_version_in_force_and_the_next_one_come_from_the_listing(
    tmp_path: Path, clock: Clock
) -> None:
    item = section(make_client(tmp_path, FakeTransport(), clock))
    assert item.version_effective_date == date(2024, 7, 1)
    assert item.next_version_date == date(2025, 6, 1)


def test_a_version_starting_on_the_requested_date_applies(tmp_path: Path, clock: Clock) -> None:
    item = section(make_client(tmp_path, FakeTransport(), clock), date(2025, 6, 1))
    assert item.version_effective_date == date(2025, 6, 1)
    assert item.next_version_date is None


def test_a_date_before_every_listed_version_is_not_answered(tmp_path: Path, clock: Clock) -> None:
    client = make_client(tmp_path, FakeTransport(), clock)
    assert failure(client, date(2018, 1, 1)) is LiveReason.NO_VERSION


def test_appendix_names_are_url_encoded(tmp_path: Path, clock: Clock) -> None:
    listing = {
        "content_versions": [{"date": "2019-04-01", "identifier": "Appendix A to Part 1005"}]
    }
    xml = b'<DIV9 N="Appendix A"><HEAD>Appendix A to Part 1005 - Model</HEAD><P>text</P></DIV9>'
    transport = FakeTransport([response(json.dumps(listing).encode()), response(xml)])
    result = make_client(tmp_path, transport, clock).section("reg-e", "appendix-a", AS_OF)
    assert isinstance(result, RegulationEvidence)
    assert transport.calls[1][0].endswith("part=1005&appendix=Appendix%20A%20to%20Part%201005")


def test_unsupported_sections_make_no_request(tmp_path: Path, clock: Clock) -> None:
    transport = FakeTransport()
    client = make_client(tmp_path, transport, clock)
    for regulation, name in (
        ("reg-z", "supplement-i-1026.13"),
        ("reg-q", "1.1"),
        ("reg-e", "../x"),
    ):
        result = client.section(regulation, name, AS_OF)
        assert result == LiveUnavailable(LiveReason.UNSUPPORTED)
    assert transport.calls == []


@pytest.mark.parametrize(
    ("as_of", "reason"),
    [
        (date(2026, 1, 16), LiveReason.DATE_IN_FUTURE),
        (date(2016, 12, 31), LiveReason.BEFORE_HISTORY),
    ],
)
def test_impossible_dates_make_no_request(
    tmp_path: Path, clock: Clock, as_of: date, reason: LiveReason
) -> None:
    transport = FakeTransport()
    assert failure(make_client(tmp_path, transport, clock), as_of) is reason
    assert transport.calls == []


# --- responses are checked ---


def test_gzip_responses_are_decompressed(tmp_path: Path, clock: Clock) -> None:
    transport = FakeTransport(
        [
            response(gzip.compress(json.dumps(VERSIONS).encode()), **{"Content-Encoding": "gzip"}),
            response(gzip.compress(XML), **{"content-encoding": "gzip"}),
        ]
    )
    assert "Notice." in section(make_client(tmp_path, transport, clock)).text


@pytest.mark.parametrize(
    "xml",
    [
        b"<html>Service unavailable</html>",
        b'<DIV8 N="1005.12"><HEAD>\xc2\xa7 1005.12 Other.</HEAD><P>x</P></DIV8>',
        b'<DIV8 N="1005.1"><HEAD>\xc2\xa7 1005.1 Authority.</HEAD><P>x</P></DIV8>',
    ],
)
def test_a_response_for_another_section_is_refused(
    tmp_path: Path, clock: Clock, xml: bytes
) -> None:
    client = make_client(tmp_path, FakeTransport(xml=xml), clock)
    assert failure(client) is LiveReason.IDENTITY_MISMATCH


@pytest.mark.parametrize(
    "xml",
    [b"not xml <", b'<!DOCTYPE x [<!ENTITY a "b">]><DIV8><HEAD>&a;</HEAD></DIV8>', b""],
)
def test_malformed_or_entity_bearing_xml_is_refused(
    tmp_path: Path, clock: Clock, xml: bytes
) -> None:
    client = make_client(tmp_path, FakeTransport(xml=xml), clock)
    assert failure(client) is LiveReason.BAD_RESPONSE


def test_a_bad_versions_listing_is_refused(tmp_path: Path, clock: Clock) -> None:
    transport = FakeTransport([response(b'{"unexpected": 1}')])
    assert failure(make_client(tmp_path, transport, clock)) is LiveReason.BAD_RESPONSE


def test_a_rejected_response_is_not_cached(tmp_path: Path, clock: Clock) -> None:
    bad = FakeTransport(xml=b"<html>nope</html>")
    assert failure(make_client(tmp_path, bad, clock)) is LiveReason.IDENTITY_MISMATCH
    good = FakeTransport()
    section(make_client(tmp_path, good, clock))
    assert any("/full/" in call[0] for call in good.calls)


# --- cache ---


def test_a_second_request_is_served_from_the_cache(tmp_path: Path, clock: Clock) -> None:
    first = FakeTransport()
    section(make_client(tmp_path, first, clock))
    second = FakeTransport()
    item = section(make_client(tmp_path, second, clock))
    assert second.calls == []
    assert "Notice." in item.text


def test_the_cache_key_includes_the_date_and_section(tmp_path: Path, clock: Clock) -> None:
    transport = FakeTransport()
    client = make_client(tmp_path, transport, clock)
    section(client, date(2025, 3, 10))
    section(client, date(2025, 3, 11))
    full = [call[0] for call in transport.calls if "/full/" in call[0]]
    assert len(full) == 2 and full[0] != full[1]


def test_the_versions_listing_is_refetched_on_a_later_day(tmp_path: Path, clock: Clock) -> None:
    transport = FakeTransport()
    section(make_client(tmp_path, transport, clock))
    section(make_client(tmp_path, transport, clock, today=lambda: date(2026, 1, 16)))
    listings = [call for call in transport.calls if "/versions/" in call[0]]
    fulls = [call for call in transport.calls if "/full/" in call[0]]
    assert len(listings) == 2 and len(fulls) == 1  # dated text does not change


def test_a_corrupted_cache_entry_is_refetched(tmp_path: Path, clock: Clock) -> None:
    section(make_client(tmp_path, FakeTransport(), clock))
    for body in (tmp_path / "cache").glob("*.body"):
        body.write_bytes(b"corrupted")
    again = FakeTransport()
    assert "Notice." in section(make_client(tmp_path, again, clock)).text
    assert len(again.calls) == 2


# --- rate limit, retries, timeouts ---


def test_calls_are_spaced_half_a_second_apart(tmp_path: Path, clock: Clock) -> None:
    section(make_client(tmp_path, FakeTransport(), clock))  # two requests back to back
    assert clock.sleeps == [pytest.approx(0.5)]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retryable_statuses_are_retried_with_backoff(
    tmp_path: Path, clock: Clock, status: int
) -> None:
    transport = FakeTransport([response(b"", status)])
    section(make_client(tmp_path, transport, clock))
    assert len(transport.calls) == 3  # failed listing, listing, full text
    assert any(s >= 1.0 for s in clock.sleeps)


def test_retries_are_bounded_and_reported(tmp_path: Path, clock: Clock) -> None:
    transport = FakeTransport([response(b"", 429)] * 10)
    client = make_client(tmp_path, transport, clock, max_retries=2)
    assert failure(client) is LiveReason.RATE_LIMITED
    assert len(transport.calls) == 3


def test_timeouts_and_network_errors_are_retried_then_reported(
    tmp_path: Path, clock: Clock
) -> None:
    transport = FakeTransport([TransportError("timeout")] * 10)
    client = make_client(tmp_path, transport, clock, max_retries=1)
    assert failure(client) is LiveReason.NETWORK
    assert len(transport.calls) == 2


def test_a_client_error_is_not_retried(tmp_path: Path, clock: Clock) -> None:
    transport = FakeTransport([response(b"", 404)])
    assert failure(make_client(tmp_path, transport, clock)) is LiveReason.HTTP_STATUS
    assert len(transport.calls) == 1


def test_retry_after_is_honoured_but_bounded(tmp_path: Path, clock: Clock) -> None:
    transport = FakeTransport([response(b"", 429, **{"Retry-After": "7"})])
    section(make_client(tmp_path, transport, clock))
    assert 7.0 in clock.sleeps
    big = FakeTransport([response(b"", 429, **{"Retry-After": "86400"})])
    section(make_client(tmp_path / "b", big, clock))
    assert max(clock.sleeps) <= 30.0


def test_the_default_transport_only_talks_to_the_two_official_hosts() -> None:
    transport = UrllibTransport()
    for url in ("http://www.ecfr.gov/x", "https://example.com/x", "file:///etc/passwd"):
        with pytest.raises(TransportError):
            transport.get(url, {}, 1.0)


# --- Federal Register ---


def test_final_rules_uses_the_documented_query_and_filters_results(
    tmp_path: Path, clock: Clock
) -> None:
    results = {
        "results": [
            {
                "document_number": "2024-1",
                "title": "Final",
                "publication_date": "2024-05-01",
                "effective_on": "2024-10-01",
                "action": "Final rule.",
                "cfr_references": [{"title": 12, "part": 1005}],
                "body_html_url": "https://www.federalregister.gov/a",
            },
            {
                "document_number": "2024-2",
                "title": "Proposed",
                "publication_date": "2024-06-01",
                "action": "Proposed rule.",
                "cfr_references": [{"title": 12, "part": "1005"}],
            },
            {
                "document_number": "2024-3",
                "title": "Other part",
                "publication_date": "2024-06-02",
                "action": "Final rule; correction.",
                "cfr_references": [{"title": 12, "part": "1026"}],
            },
        ]
    }
    transport = FakeTransport([response(json.dumps(results).encode())])
    found = make_client(tmp_path, transport, clock).final_rules("1005", date(2020, 1, 1))
    assert found == (
        FinalRule(
            document_number="2024-1",
            title="Final",
            publication_date=date(2024, 5, 1),
            effective_on=date(2024, 10, 1),
            action="Final rule.",
            body_html_url="https://www.federalregister.gov/a",
        ),
    )
    url = transport.calls[0][0]
    query = parse_qs(urlsplit(url).query)
    assert urlsplit(url).netloc == "www.federalregister.gov"
    assert query["conditions[cfr][title]"] == ["12"]
    assert query["conditions[cfr][part]"] == ["1005"]
    assert query["conditions[type][]"] == ["RULE"]
    assert query["conditions[agencies][]"] == ["consumer-financial-protection-bureau"]
    assert query["conditions[publication_date][gte]"] == ["2020-01-01"]
    assert query["per_page"] == ["1000"]
    assert "action" in query["fields[]"] and "cfr_references" in query["fields[]"]


def test_final_rules_reports_a_truncated_result_set(tmp_path: Path, clock: Clock) -> None:
    body = {"results": [], "next_page_url": "https://www.federalregister.gov/next"}
    transport = FakeTransport([response(json.dumps(body).encode())])
    result = make_client(tmp_path, transport, clock).final_rules("1005", date(2020, 1, 1))
    assert result == LiveUnavailable(LiveReason.INCOMPLETE)


# --- local first; live only when necessary and authorized ---


@pytest.fixture
def local(tmp_path: Path) -> LocalRegulations:
    return LocalRegulations(standard_root(tmp_path / "ref"))  # covers up to 2024-06-30


def retriever(
    local: LocalRegulations, tmp_path: Path, transport: FakeTransport, clock: Clock, *, allow: bool
) -> RegulationRetriever:
    return RegulationRetriever(
        local, live=make_client(tmp_path, transport, clock), allow_live=allow
    )


def test_an_available_local_version_never_calls_the_api(
    local: LocalRegulations, tmp_path: Path, clock: Clock
) -> None:
    transport = FakeTransport()
    result = retriever(local, tmp_path, transport, clock, allow=True).retrieve(
        "reg-e", "1005.11", date(2020, 1, 1)
    )
    assert isinstance(result, RegulationEvidence) and result.origin == "local_snapshot"
    assert transport.calls == []


def test_live_is_used_only_when_authorized(
    local: LocalRegulations, tmp_path: Path, clock: Clock
) -> None:
    transport = FakeTransport()
    denied = retriever(local, tmp_path, transport, clock, allow=False).retrieve(
        "reg-e", "1005.11", AS_OF
    )
    assert denied == RegulationUnavailable(UnavailableReason.BEYOND_COVERAGE, "not_authorized")
    assert transport.calls == []
    allowed = retriever(local, tmp_path, transport, clock, allow=True).retrieve(
        "reg-e", "1005.11", AS_OF
    )
    assert isinstance(allowed, RegulationEvidence) and allowed.origin == "live_ecfr"
    assert allowed.version_effective_date == date(2024, 7, 1)


def test_a_failed_live_lookup_never_falls_back_to_local_text(
    local: LocalRegulations, tmp_path: Path, clock: Clock
) -> None:
    transport = FakeTransport([TransportError("down")] * 10)
    result = retriever(local, tmp_path, transport, clock, allow=True).retrieve(
        "reg-e", "1005.11", AS_OF
    )
    assert result == RegulationUnavailable(UnavailableReason.BEYOND_COVERAGE, "network")


def test_live_cannot_help_before_history_or_replace_a_damaged_file(
    tmp_path: Path, clock: Clock
) -> None:
    root = standard_root(tmp_path / "ref")
    target = root / "data" / "real" / "regulations" / "reg-e" / "1005.11" / "2019-04-01.md"
    target.write_bytes(b"damaged")
    transport = FakeTransport()
    service = retriever(LocalRegulations(root), tmp_path, transport, clock, allow=True)
    for as_of, reason in (
        (date(2016, 1, 1), UnavailableReason.BEFORE_COVERAGE),
        (date(2020, 1, 1), UnavailableReason.INTEGRITY),
    ):
        assert service.retrieve("reg-e", "1005.11", as_of) == RegulationUnavailable(reason)
    assert transport.calls == []


def test_without_a_client_the_live_path_is_not_available(local: LocalRegulations) -> None:
    result = RegulationRetriever(local, live=None, allow_live=True).retrieve(
        "reg-e", "1005.11", AS_OF
    )
    assert result == RegulationUnavailable(UnavailableReason.BEYOND_COVERAGE, "not_authorized")


# --- settings: live access is off unless explicitly allowed ---


def test_live_access_is_off_by_default(tmp_path: Path, isolated_settings_env: Path) -> None:
    standard_root(isolated_settings_env / "p1-policypilot")
    service = RegulationRetriever.from_settings(load_settings(env_file=None))
    assert service.live_enabled is False
    result = service.retrieve("reg-e", "1005.11", AS_OF)
    assert result == RegulationUnavailable(UnavailableReason.BEYOND_COVERAGE, "not_authorized")


def test_live_access_needs_the_explicit_setting(
    isolated_settings_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    standard_root(isolated_settings_env / "p1-policypilot")
    monkeypatch.setenv("POLICYPILOT_ALLOW_LIVE_REGULATION_APIS", "true")
    assert RegulationRetriever.from_settings(load_settings(env_file=None)).live_enabled is True
