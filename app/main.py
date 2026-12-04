"""ASGI entry point: ``uv run uvicorn app.main:app``.

Importing this module loads settings from the environment and ``.env`` and fails fast on invalid
configuration. Tests use ``app.api.factory.create_app`` with explicit settings instead.
"""

import logging

from app.api.factory import create_app
from app.core.config import load_settings

# Uvicorn's access log line contains the raw path and query string. The application's structured
# ``http.request`` record replaces it with allowlisted fields only.
logging.getLogger("uvicorn.access").disabled = True

app = create_app(load_settings())
