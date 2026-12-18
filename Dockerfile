# syntax=docker/dockerfile:1
# AskFauxdesk API image. Stages:
#   deps    -> third-party packages only (rebuilt only when pyproject.toml / uv.lock change)
#   models  -> embedding + reranker weights downloaded once, at build time. Independent of
#              `deps` (only the Hugging Face downloader), so changing our packages never
#              re-downloads the 1.2 GB of weights; only changing a model name does.
#   builder -> deps + this project's code
#   runtime -> slim final image: venv, code, migrations, models; runs as a non-root user
# Build: docker compose build   (or: docker build -t askfauxdesk-api .)

ARG PYTHON_VERSION=3.11

# --------------------------------------------------------------------------- deps
FROM python:${PYTHON_VERSION}-slim AS deps
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3 \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# --frozen: install exactly uv.lock (CPU-only torch on Linux, see pyproject.toml).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# --------------------------------------------------------------------------- models
FROM python:${PYTHON_VERSION}-slim AS models
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /bin/uv
# Keep in step with EMBEDDING_MODEL in .env and rerank.DEFAULT_RERANK_MODEL.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANK_MODEL=BAAI/bge-reranker-base
# Same version as uv.lock, so the cache layout matches what the app reads.
ARG HF_HUB_VERSION=2.7.0
ENV HF_HOME=/models UV_PYTHON_DOWNLOADS=never
# Only the files sentence-transformers loads (configs, tokenizer, safetensors weights);
# skips the duplicate pytorch_model.bin and onnx/ copies of the same weights.
RUN uv run --no-project --with "huggingface-hub==${HF_HUB_VERSION}" python -c "\
from huggingface_hub import snapshot_download; \
allow = ['*.json', '*.safetensors', '*.txt', '*.model', '*.md']; \
[snapshot_download(m, allow_patterns=allow) for m in ('${EMBEDDING_MODEL}', '${RERANK_MODEL}')]"

# --------------------------------------------------------------------------- builder
FROM deps AS builder
COPY src ./src
# Editable install (uv's default): the code stays in /app/src, next to /app/migrations,
# which is where store.MIGRATIONS_DIR looks for them.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# --------------------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim AS runtime
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home --home-dir /app app
WORKDIR /app
# Code and packages stay root-owned: the app user can read them, not change them.
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY migrations /app/migrations
COPY --from=models --chown=app:app /models /models
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    XDG_CACHE_HOME=/tmp/cache
USER app
EXPOSE 8000
# One worker: each worker would load its own copy of the models (~1.5 GB RAM).
CMD ["uvicorn", "askfauxdesk.api:app", "--host", "0.0.0.0", "--port", "8000"]
