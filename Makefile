.PHONY: install lint format test check db-up db-check migrate inspect chunks ingest eval eval-retrieval eval-answers serve

install:
	uv sync

lint:
	uv run ruff check .

format:
	uv run ruff format .

test:
	uv run pytest

check: lint test

db-up:
	docker compose up -d --wait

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
