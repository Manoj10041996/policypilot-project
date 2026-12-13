"""``GET /health/ready``: whether the server's local dependencies can be used.

It reads only: nothing is created, no model or hosted service is called, and the response names
components and never paths or errors. The case database, calendar and catalog are required; the
document index and graph store are reported because only document questions need them. Pinecone
and the model provider are not contacted.
"""

from collections.abc import Callable
from typing import Final, Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict

from app.agent.index import select_index
from app.core.config import Settings
from app.lifecycle.apply import STATE_FILE, state_dir
from app.storage.catalog import VersionCatalog
from app.storage.neo4j_check import check_connection
from app.tools.business_days import load_federal_reserve_calendar
from app.tools.case_db import CaseDatabase

router = APIRouter(tags=["health"])

ComponentState = Literal["ok", "unavailable", "not_configured"]
_NO_SUCH_CASE: Final = "HL-0000-000000"  # any query proves the file and its schema


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ready", "not_ready"]
    components: dict[str, ComponentState]


def _case_database(settings: Settings) -> None:
    CaseDatabase.from_settings(settings).get_case_facts(_NO_SUCH_CASE)


def _calendar(settings: Settings) -> None:
    load_federal_reserve_calendar(settings.reference_root)


def _catalog(settings: Settings) -> None:
    path = settings.catalog_path
    if settings.release:
        path = state_dir(settings.release_dir, settings.release) / STATE_FILE
    if not path.is_file():  # opening a missing catalog would create one
        raise FileNotFoundError(path.name)
    with VersionCatalog.open(path) as catalog:
        catalog.releases()


def _document_index(settings: Settings) -> None:
    select_index(settings)


def _neo4j(settings: Settings) -> None:
    check_connection(settings)


REQUIRED: Final[dict[str, Callable[[Settings], None]]] = {
    "case_database": _case_database,
    "calendar": _calendar,
    "catalog": _catalog,
}


def _state(check: Callable[[Settings], None], settings: Settings) -> ComponentState:
    try:
        check(settings)
    except Exception:  # noqa: BLE001 - a probe: any failure means unavailable, without detail
        return "unavailable"
    return "ok"


def _graph_store(settings: Settings) -> ComponentState:
    if settings.neo4j_password is None:
        return "not_configured"
    once = settings.model_copy(update={"max_retries": 0})
    return _state(_neo4j, once)


@router.get("/health/ready", responses={503: {"model": ReadinessResponse}})
def ready(request: Request, response: Response) -> ReadinessResponse:
    settings: Settings = request.app.state.settings
    components = {name: _state(check, settings) for name, check in REQUIRED.items()}
    usable = all(state == "ok" for state in components.values())
    components["document_index"] = _state(_document_index, settings)
    components["graph_store"] = _graph_store(settings)
    if not usable:
        response.status_code = 503
    return ReadinessResponse(status="ready" if usable else "not_ready", components=components)
