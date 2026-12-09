"""Validated application settings.

Variable names are exactly those documented in ``.env.example``. Precedence, highest first:

1. keyword arguments passed to ``Settings`` (tests only),
2. operating-system environment variables,
3. the dotenv file (default ``.env`` in the current working directory; ``None`` disables it),
4. the defaults below.

Empty values count as unset. Unknown ``POLICYPILOT_*`` names in the environment or the dotenv file
are rejected so that typos fail loudly; unrelated variables are ignored. Error messages name the
variable and the rule, never the value, and credentials are ``SecretStr`` so they are never
displayed. Nothing here contacts an external service.
"""

import os
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Final, Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

DEFAULT_ENV_FILE: Final = Path(".env")
POLICYPILOT_PREFIX: Final = "POLICYPILOT_"
NEO4J_SCHEMES: Final = frozenset({"bolt", "bolt+s", "bolt+ssc", "neo4j", "neo4j+s", "neo4j+ssc"})

# Model IDs and index names: one token without whitespace.
Identifier = Annotated[str, Field(min_length=1, max_length=200, pattern=r"^\S+$")]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
PineconeCloud = Literal["aws", "gcp", "azure"]


class ConfigurationError(ValueError):
    """Invalid configuration. The message names variables and rules, never their values."""


class BudgetNotConfiguredError(ConfigurationError):
    """A paid operation was requested without an explicit positive run budget."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
        validate_default=True,
    )

    reference_root: Path = Field(
        Path("p1-policypilot"), validation_alias="POLICYPILOT_REFERENCE_ROOT"
    )
    # OCR transcripts of the scanned PDFs (written by the OCR container) and the reference
    # transcriptions used to measure OCR accuracy; both are ignored runtime state.
    ocr_transcript_dir: Path = Field(
        Path("artifacts/ocr"), validation_alias="POLICYPILOT_OCR_TRANSCRIPT_DIR"
    )
    ocr_reference_dir: Path = Field(
        Path("artifacts/ocr_reference"), validation_alias="POLICYPILOT_OCR_REFERENCE_DIR"
    )
    # SQLite version catalog (document versions, provenance, path history, canonical text);
    # ignored runtime state, built by ``scripts.build_catalog``.
    catalog_path: Path = Field(
        Path("artifacts/catalog/catalog.sqlite"), validation_alias="POLICYPILOT_CATALOG_PATH"
    )

    openai_api_key: SecretStr | None = Field(None, validation_alias="OPENAI_API_KEY")
    chat_model: Identifier | None = Field(None, validation_alias="POLICYPILOT_CHAT_MODEL")
    embedding_model: Identifier | None = Field(None, validation_alias="POLICYPILOT_EMBEDDING_MODEL")

    pinecone_api_key: SecretStr | None = Field(None, validation_alias="PINECONE_API_KEY")
    pinecone_index_name: Identifier | None = Field(None, validation_alias="PINECONE_INDEX_NAME")
    # Only for explicitly approved index provisioning; the vector adapter itself never creates an
    # index and does not read these.
    pinecone_cloud: PineconeCloud | None = Field(None, validation_alias="PINECONE_CLOUD")
    pinecone_region: Identifier | None = Field(None, validation_alias="PINECONE_REGION")

    neo4j_uri: str = Field("bolt://localhost:7687", validation_alias="NEO4J_URI")
    neo4j_username: Identifier = Field("neo4j", validation_alias="NEO4J_USERNAME")
    neo4j_password: SecretStr | None = Field(None, validation_alias="NEO4J_PASSWORD")

    max_agent_steps: int = Field(8, ge=1, le=50, validation_alias="POLICYPILOT_MAX_AGENT_STEPS")
    max_retries: int = Field(2, ge=0, le=10, validation_alias="POLICYPILOT_MAX_RETRIES")
    request_timeout_seconds: float = Field(
        60.0,
        gt=0,
        le=600,
        allow_inf_nan=False,
        validation_alias="POLICYPILOT_REQUEST_TIMEOUT_SECONDS",
    )
    max_run_cost_usd: Annotated[Decimal, Field(gt=0, allow_inf_nan=False)] | None = Field(
        None, validation_alias="POLICYPILOT_MAX_RUN_COST_USD"
    )

    log_level: LogLevel = Field("INFO", validation_alias="POLICYPILOT_LOG_LEVEL")

    @field_validator("neo4j_uri")
    @classmethod
    def _check_neo4j_uri(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in NEO4J_SCHEMES or not parts.hostname:
            schemes = ", ".join(sorted(NEO4J_SCHEMES))
            raise ValueError(f"must be <scheme>://<host>[:port] with scheme one of {schemes}")
        return value

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Runs on every construction, after any `_env_file` override has been applied.
        _reject_unknown_prefixed_names(os.environ, "the environment")
        if isinstance(dotenv_settings, DotEnvSettingsSource):
            for path in _dotenv_paths(dotenv_settings.env_file):
                values = dotenv_values(path, encoding=dotenv_settings.env_file_encoding)
                _reject_unknown_prefixed_names(values, f"dotenv file {path.name}")
        return init_settings, env_settings, dotenv_settings, file_secret_settings

    def require_run_budget(self) -> Decimal:
        """Return the paid-run budget, or fail if none is configured."""
        if self.max_run_cost_usd is None:
            raise BudgetNotConfiguredError(
                "POLICYPILOT_MAX_RUN_COST_USD must be set to a positive USD amount before paid "
                "indexing or evaluation"
            )
        return self.max_run_cost_usd


SETTING_NAMES: Final = frozenset(
    field.validation_alias.upper()
    for field in Settings.model_fields.values()
    if isinstance(field.validation_alias, str)
)


def _dotenv_paths(env_file: object) -> list[Path]:
    """Existing dotenv files named by a pydantic-settings ``env_file`` value."""
    if env_file is None:
        return []
    candidates = env_file if isinstance(env_file, list | tuple) else [env_file]
    paths = [Path(item) for item in candidates if isinstance(item, str | os.PathLike)]
    return [path for path in paths if path.is_file()]


def _reject_unknown_prefixed_names(names: Iterable[str], origin: str) -> None:
    unknown = sorted(
        name
        for name in names
        if name.upper().startswith(POLICYPILOT_PREFIX) and name.upper() not in SETTING_NAMES
    )
    if unknown:
        known = ", ".join(sorted(n for n in SETTING_NAMES if n.startswith(POLICYPILOT_PREFIX)))
        raise ConfigurationError(
            f"Unknown setting(s) in {origin}: {', '.join(unknown)}. Known {POLICYPILOT_PREFIX}* "
            f"settings: {known}"
        )


def load_settings(env_file: Path | str | None = DEFAULT_ENV_FILE) -> Settings:
    """Load and validate settings; raise ``ConfigurationError`` with sanitized messages."""
    try:
        return Settings(_env_file=env_file)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors(include_url=False, include_context=False, include_input=False)
        )
        raise ConfigurationError(f"Invalid configuration: {problems}") from None
