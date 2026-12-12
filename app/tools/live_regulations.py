"""Date-specific eCFR text and Federal Register rule search (Phase 5, slice 3).

Follows ``p1-policypilot/docs/LIVE_APIS.md``: eCFR only answers compressed requests, so
``Accept-Encoding: gzip`` is sent; a clear generic ``User-Agent`` (no personal contact details);
about half a second between calls; responses cached on disk. Requests carry only a part number,
a section name and a date: never case or customer data.

Dated full text does not change, so it is cached indefinitely; listings (versions, rules) are
cached per day. A response is cached only after it has been checked. Retries are bounded and
only for network errors, 429 and 5xx.

Limitation: the full-text response carries no date of its own. That it is the text for the
requested date rests on the dated request URL and on the versions listing; the section identity
is checked from the response heading.
"""

import gzip
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from http.client import HTTPException
from pathlib import Path
from typing import Any, Final, Protocol
from urllib.parse import quote, urlencode, urlsplit
from xml.etree import ElementTree

from app.tools.regulations import (
    ECFR_HISTORY_START,
    REGULATION_PARTS,
    RegulationEvidence,
    reg_ref,
)

ECFR_BASE: Final = "https://www.ecfr.gov/api/versioner/v1"
FEDERAL_REGISTER_URL: Final = "https://www.federalregister.gov/api/v1/documents.json"
ALLOWED_HOSTS: Final = frozenset({"www.ecfr.gov", "www.federalregister.gov"})
USER_AGENT: Final = "PolicyPilot/0.1 (regulatory research tool)"
MAX_RESPONSE_BYTES: Final = 20 * 1024 * 1024
MAX_BACKOFF_SECONDS: Final = 30.0
_NUMBERED_SECTION = re.compile(r"(?P<part>\d{3,4})\.\d{1,3}")
_APPENDIX = re.compile(r"appendix-(?P<letter>[a-z])")
_FEDERAL_REGISTER_FIELDS: Final = (
    "document_number",
    "title",
    "publication_date",
    "effective_on",
    "action",
    "cfr_references",
    "body_html_url",
)


class LiveReason(StrEnum):
    UNSUPPORTED = "unsupported"
    BEFORE_HISTORY = "before_history"
    DATE_IN_FUTURE = "date_in_future"
    NO_VERSION = "no_version"
    NETWORK = "network"
    RATE_LIMITED = "rate_limited"
    HTTP_STATUS = "http_status"
    BAD_RESPONSE = "bad_response"
    IDENTITY_MISMATCH = "identity_mismatch"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True, slots=True)
class LiveUnavailable:
    reason: LiveReason


class _Failed(Exception):
    def __init__(self, reason: LiveReason) -> None:
        super().__init__(reason.value)
        self.reason = reason


class TransportError(Exception):
    """A network failure, timeout or refused address."""


@dataclass(frozen=True, slots=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes

    def header(self, name: str) -> str | None:
        wanted = name.lower()
        return next((v for k, v in self.headers.items() if k.lower() == wanted), None)


class Transport(Protocol):
    def get(self, url: str, headers: Mapping[str, str], timeout: float) -> HttpResponse: ...


@dataclass(frozen=True, slots=True)
class FinalRule:
    document_number: str
    title: str
    publication_date: date
    effective_on: date | None
    action: str
    body_html_url: str | None


def _require_allowed(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in ALLOWED_HOSTS:
        raise TransportError("only the official https API hosts are allowed")


class _SameHostsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        _require_allowed(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class UrllibTransport:
    def get(self, url: str, headers: Mapping[str, str], timeout: float) -> HttpResponse:
        _require_allowed(url)
        request = urllib.request.Request(url, headers=dict(headers))
        opener = urllib.request.build_opener(_SameHostsOnly)
        try:
            with opener.open(request, timeout=timeout) as reply:
                body = reply.read(MAX_RESPONSE_BYTES + 1)
                return HttpResponse(reply.status, dict(reply.headers), body)
        except urllib.error.HTTPError as error:
            return HttpResponse(error.code, dict(error.headers or {}), b"")
        except (urllib.error.URLError, HTTPException, OSError) as error:
            raise TransportError(type(error).__name__) from None


class LiveRegulationClient:
    def __init__(
        self,
        cache_dir: Path,
        *,
        transport: Transport | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        min_interval_seconds: float = 0.5,
        today: Callable[[], date] = date.today,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._cache_dir = cache_dir
        self._transport = transport or UrllibTransport()
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._min_interval = min_interval_seconds
        self._today = today
        self._monotonic = monotonic
        self._sleep = sleep
        self._last_call: float | None = None

    # --- eCFR -----------------------------------------------------------------------------

    def section(
        self, regulation: str, section: str, as_of: date
    ) -> RegulationEvidence | LiveUnavailable:
        """The text of one section or appendix as eCFR shows it for ``as_of``."""
        try:
            return self._section(regulation, section, as_of)
        except _Failed as failure:
            return LiveUnavailable(failure.reason)

    def _section(self, regulation: str, section: str, as_of: date) -> RegulationEvidence:
        part = REGULATION_PARTS.get(regulation)
        parameter, identifier = _identifier(part, section)
        if part is None or parameter is None:
            raise _Failed(LiveReason.UNSUPPORTED)
        if as_of < ECFR_HISTORY_START:
            raise _Failed(LiveReason.BEFORE_HISTORY)
        if as_of > self._today():
            raise _Failed(LiveReason.DATE_IN_FUTURE)

        listing_url = f"{ECFR_BASE}/versions/title-12.json?" + urlencode({"part": part})
        entries = self._fetch_checked(
            listing_url, self._today().isoformat(), lambda body: _versions(body, identifier)
        )
        in_force = [d for d, _ in entries if d <= as_of]
        if not in_force:
            raise _Failed(LiveReason.NO_VERSION)
        effective = max(in_force)
        later = [d for d, _ in entries if d > as_of]

        query = urlencode(
            {"part": part, parameter: section if parameter == "section" else identifier},
            quote_via=quote,
        )
        url = f"{ECFR_BASE}/full/{as_of.isoformat()}/title-12.xml?{query}"
        title, text, digest = self._fetch_checked(
            url, "", lambda body: _full_text(body, parameter, identifier)
        )
        return RegulationEvidence(
            regulation=regulation,
            part=part,
            section=section,
            reg_ref=reg_ref(regulation, section),
            title=title,
            as_of=as_of,
            version_effective_date=effective,
            next_version_date=min(later, default=None),
            coverage_from=ECFR_HISTORY_START,
            coverage_through=None,
            origin="live_ecfr",
            text=text,
            sha256=digest,
            source_url=url,
            locator=f"cache:{_cache_key(url, '')}",
            removed_flag=any(removed for d, removed in entries if d == effective),
        )

    # --- Federal Register -----------------------------------------------------------------

    def final_rules(
        self, part: str, published_on_or_after: date
    ) -> tuple[FinalRule, ...] | LiveUnavailable:
        """CFPB final rules that amended one 12 CFR part."""
        if part not in REGULATION_PARTS.values():
            return LiveUnavailable(LiveReason.UNSUPPORTED)
        params = [
            ("per_page", "1000"),
            ("conditions[cfr][title]", "12"),
            ("conditions[cfr][part]", part),
            ("conditions[type][]", "RULE"),
            ("conditions[agencies][]", "consumer-financial-protection-bureau"),
            ("conditions[publication_date][gte]", published_on_or_after.isoformat()),
            ("order", "oldest"),
        ]
        params += [("fields[]", name) for name in _FEDERAL_REGISTER_FIELDS]
        url = f"{FEDERAL_REGISTER_URL}?{urlencode(params)}"
        try:
            return self._fetch_checked(
                url, self._today().isoformat(), lambda body: _final_rules(body, part)
            )
        except _Failed as failure:
            return LiveUnavailable(failure.reason)

    # --- fetching, caching, pacing --------------------------------------------------------

    def _fetch_checked[T](self, url: str, key_extra: str, check: Callable[[bytes], T]) -> T:
        """Return ``check(body)`` from the cache, else from the API; cache only checked bodies."""
        key = _cache_key(url, key_extra)
        cached = self._read_cache(key)
        if cached is not None:
            return check(cached)
        body = self._request(url)
        result = check(body)
        self._write_cache(key, url, body)
        return result

    def _request(self, url: str) -> bytes:
        headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
        for attempt in range(self._max_retries + 1):
            last_attempt = attempt == self._max_retries
            self._pace()
            try:
                reply = self._transport.get(url, headers, self._timeout)
            except TransportError:
                if last_attempt:
                    raise _Failed(LiveReason.NETWORK) from None
                self._sleep(float(2**attempt))
                continue
            if reply.status == 200:
                return _decode(reply)
            retryable = reply.status == 429 or 500 <= reply.status < 600
            if not retryable or last_attempt:
                reason = LiveReason.RATE_LIMITED if reply.status == 429 else None
                raise _Failed(reason or LiveReason.HTTP_STATUS)
            self._sleep(_backoff(reply, attempt))
        raise _Failed(LiveReason.NETWORK)  # unreachable: the loop always returns or raises

    def _pace(self) -> None:
        if self._last_call is not None:
            wait = self._min_interval - (self._monotonic() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = self._monotonic()

    def _read_cache(self, key: str) -> bytes | None:
        try:
            meta = json.loads((self._cache_dir / f"{key}.json").read_text(encoding="utf-8"))
            body = (self._cache_dir / f"{key}.body").read_bytes()
            return body if hashlib.sha256(body).hexdigest() == meta["sha256"] else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _write_cache(self, key: str, url: str, body: bytes) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "url": url,
            "sha256": hashlib.sha256(body).hexdigest(),
            "retrieved_on": self._today().isoformat(),
        }
        (self._cache_dir / f"{key}.body").write_bytes(body)
        (self._cache_dir / f"{key}.json").write_text(json.dumps(meta), encoding="utf-8")


def _cache_key(url: str, extra: str) -> str:
    return hashlib.sha256(f"{url}|{extra}".encode()).hexdigest()


def _identifier(part: str | None, section: str) -> tuple[str | None, str]:
    """The eCFR query parameter and identifier for a section name, or ``(None, "")``."""
    if part is None:
        return None, ""
    numbered = _NUMBERED_SECTION.fullmatch(section)
    if numbered and numbered["part"] == part:
        return "section", section
    appendix = _APPENDIX.fullmatch(section)
    if appendix:
        return "appendix", f"Appendix {appendix['letter'].upper()} to Part {part}"
    if section == "supplement-i":
        return "appendix", f"Supplement I to Part {part}"
    return None, ""


def _decode(reply: HttpResponse) -> bytes:
    body = reply.body
    if (reply.header("Content-Encoding") or "").lower() == "gzip":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
                body = stream.read(MAX_RESPONSE_BYTES + 1)
        except (OSError, EOFError, zlib.error):
            raise _Failed(LiveReason.BAD_RESPONSE) from None
    if len(body) > MAX_RESPONSE_BYTES:
        raise _Failed(LiveReason.BAD_RESPONSE)
    return body


def _backoff(reply: HttpResponse, attempt: int) -> float:
    retry_after = reply.header("Retry-After")
    if retry_after and retry_after.isdigit():
        return min(float(retry_after), MAX_BACKOFF_SECONDS)
    return min(float(2**attempt), MAX_BACKOFF_SECONDS)


def _json_object(body: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(body)
    except ValueError:
        raise _Failed(LiveReason.BAD_RESPONSE) from None
    if not isinstance(parsed, dict):
        raise _Failed(LiveReason.BAD_RESPONSE)
    return parsed


def _versions(body: bytes, identifier: str) -> list[tuple[date, bool]]:
    """``(date, removed)`` of every listed version of one section."""
    listing = _json_object(body).get("content_versions")
    if not isinstance(listing, list):
        raise _Failed(LiveReason.BAD_RESPONSE)
    try:
        return [
            (date.fromisoformat(entry["date"]), bool(entry.get("removed", False)))
            for entry in listing
            if entry["identifier"] == identifier
        ]
    except (KeyError, TypeError, ValueError, AttributeError):
        raise _Failed(LiveReason.BAD_RESPONSE) from None


def _full_text(body: bytes, parameter: str, identifier: str) -> tuple[str, str, str]:
    """``(heading, text, sha256)`` of a section response, after checking it is that section."""
    upper = body.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise _Failed(LiveReason.BAD_RESPONSE)
    try:
        root = ElementTree.fromstring(body)
    except ElementTree.ParseError:
        raise _Failed(LiveReason.BAD_RESPONSE) from None
    head = root.find("HEAD")
    title = "" if head is None else " ".join("".join(head.itertext()).split())
    if parameter == "section":
        matches = re.search(rf"(?<![\d.]){re.escape(identifier)}(?!\d)", title) is not None
    else:
        matches = identifier in title
    if not matches:
        raise _Failed(LiveReason.IDENTITY_MISMATCH)
    blocks = (" ".join("".join(child.itertext()).split()) for child in root)
    text = "\n\n".join(block for block in blocks if block)
    return title, text, hashlib.sha256(body).hexdigest()


def _final_rules(body: bytes, part: str) -> tuple[FinalRule, ...]:
    document = _json_object(body)
    if document.get("next_page_url"):
        raise _Failed(LiveReason.INCOMPLETE)
    results = document.get("results", [])
    if not isinstance(results, list):
        raise _Failed(LiveReason.BAD_RESPONSE)
    rules: list[FinalRule] = []
    try:
        for item in results:
            action = item.get("action") or ""
            if "final rule" not in action.lower():
                continue
            references = item.get("cfr_references") or []
            if not any(str(ref.get("part")) == part for ref in references):
                continue
            effective = item.get("effective_on")
            rules.append(
                FinalRule(
                    document_number=item["document_number"],
                    title=item["title"],
                    publication_date=date.fromisoformat(item["publication_date"]),
                    effective_on=date.fromisoformat(effective) if effective else None,
                    action=action,
                    body_html_url=item.get("body_html_url"),
                )
            )
    except (KeyError, TypeError, ValueError, AttributeError):
        raise _Failed(LiveReason.BAD_RESPONSE) from None
    return tuple(rules)
