.PHONY: install lint format test check db-up db-check migrate inspect chunks ingest eval serve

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

# Placeholders: implemented in later steps
eval:
	@echo "eval: not implemented yet"

serve:
	@echo "serve: not implemented yet"
