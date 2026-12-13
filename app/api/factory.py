"""Application factory and request logging.

``create_app`` takes validated settings, so tests can build an app without reading ``.env``.
It creates no external-service clients: those are made, if at all, when a question first needs
them.
"""

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Final
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.telemetry import TelemetryConfig

from app import __version__
from app.agent.services import Services
from app.api import ask, readiness
from app.api.health import router as health_router
from app.core.config import Settings
from app.core.structured_logging import configure_logging

REQUEST_ID_HEADER: Final = "X-Request-ID"
KNOWN_METHODS: Final = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
UNMATCHED_ROUTE: Final = "unmatched"

# FastAPI's built-in OpenTelemetry instrumentation stays off (including environment-driven
# exporter setup) until observability is added deliberately.
TELEMETRY_OFF: Final[TelemetryConfig] = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}

logger = logging.getLogger(__name__)


def create_app(settings: Settings, *, services: Services | None = None) -> FastAPI:
    configure_logging(settings.log_level)
    app = FastAPI(title="PolicyPilot", version=__version__, telemetry=TELEMETRY_OFF)
    app.state.settings = settings
    app.include_router(health_router)
    app.include_router(readiness.router)
    ask.install(app, services)
    app.middleware("http")(log_request)
    return app


async def log_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Tag the response with a server-generated request ID and log one safe record.

    Incoming ``X-Request-ID`` headers are ignored. The record holds the route template (never the
    raw path or query string), the method, the status code and the duration.
    """
    request_id = uuid4().hex
    started = time.perf_counter()
    status_code = 500  # logged if the application raises
    try:
        response = await call_next(request)
        status_code = response.status_code
    finally:
        logger.info(
            "http.request",
            extra={
                "request_id": request_id,
                "method": request.method if request.method in KNOWN_METHODS else "OTHER",
                "route": _route_template(request),
                "status_code": status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            },
        )
    response.headers[REQUEST_ID_HEADER] = request_id
    return response


def _route_template(request: Request) -> str:
    path = getattr(request.scope.get("route"), "path", None)
    return path if isinstance(path, str) else UNMATCHED_ROUTE
