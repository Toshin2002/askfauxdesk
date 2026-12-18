.PHONY: install lint format test check db-up db-check migrate inspect chunks ingest eval eval-retrieval eval-answers serve up down docker-index

install:
	uv sync

lint:
	uv run ruff check .

format:
	uv run ruff format .

test:
	uv run pytest

check: lint test

# Only Postgres (for local development with `uv run`).
db-up:
	docker compose up -d --wait db

db-check:
	uv run --env-file .env python scripts/db_check.py

migrate:
	uv run --env-file .env askfauxdesk migrate

inspect:
	uv run askfauxdesk inspect

chunks:
	uv run askfauxdesk chunks

ingest:
	uv run --env-file .env askfauxdesk index

# Both evaluations + results/REPORT.md. Name the run: make eval TAG=baseline
TAG ?= dev
eval:
	uv run --env-file .env askfauxdesk eval --tag $(TAG)

eval-retrieval:
	uv run --env-file .env askfauxdesk eval-retrieval

eval-answers:
	uv run --env-file .env askfauxdesk eval-answers

# Placeholder: implemented in a later step
# Models load once at startup (~10-40 s); no --reload, which would reload them on every edit.
serve:
	uv run --env-file .env uvicorn askfauxdesk.api:app --host 127.0.0.1 --port 8000

# Whole stack in Docker: Postgres, migrations, API; returns once the API is healthy.
up:
	docker compose up -d --build --wait

down:
	docker compose down

# One-off indexing inside the API image (only changed documents are re-embedded).
docker-index:
	docker compose run --rm api askfauxdesk index
