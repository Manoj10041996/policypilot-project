# PolicyPilot backend: the FastAPI application and its locked runtime dependencies.
#
#   docker compose up -d --build --wait backend     # also starts Neo4j
#
# The image holds code and dependencies only. Data and state are mounted at run time (the
# reference clone read-only, artifacts/ for ledgers and indexes), and credentials arrive as
# environment variables. The build context is an allowlist (.dockerignore), so .env never enters.
FROM python:3.13.12-slim-bookworm@sha256:a58daefb915e1e03ad48f3ca4df8832065412c5c35cacb9d39f4229184de12b6 AS build

COPY --from=ghcr.io/astral-sh/uv:0.11.4@sha256:5164bf84e7b4e2e08ce0b4c66b4a8c996a286e6959f72ac5c6e0a3c80e8cb04a /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1
WORKDIR /opt/project
COPY pyproject.toml uv.lock .python-version README.md ./
COPY app ./app
COPY scripts ./scripts
RUN uv sync --locked --no-dev --group local
# LightRAG's tokenizer vocabulary is fetched now, so the running container needs no download.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN .venv/bin/python -c "from lightrag.utils import TiktokenTokenizer; TiktokenTokenizer('gpt-4o-mini')"

FROM python:3.13.12-slim-bookworm@sha256:a58daefb915e1e03ad48f3ca4df8832065412c5c35cacb9d39f4229184de12b6
LABEL org.opencontainers.image.title="policypilot-backend"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    PATH=/opt/project/.venv/bin:$PATH
WORKDIR /opt/project
COPY --from=build /opt/project /opt/project
COPY --from=build /opt/tiktoken /opt/tiktoken
RUN useradd --system --uid 10001 --no-create-home pilot
USER 10001
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
