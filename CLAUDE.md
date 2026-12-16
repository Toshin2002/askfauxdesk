# AskFauxdesk

## Goal
A production-style RAG (Retrieval-Augmented Generation) assistant that answers questions
over a synthetic document corpus for a fictional company (Fauxdesk). The project exists to
learn RAG end to end: ingestion, chunking, embeddings, vector storage, retrieval with
access control, grounded generation, and evaluation.

## Stack
| Layer | Choice | Status |
|---|---|---|
| Language / env | Python 3.11, managed with **uv** | in place |
| Lint / test | ruff, pytest | in place |
| Vector store | Postgres 16 + pgvector, in Docker | DB container, schema migrations, `index` command in place |
| Embeddings | sentence-transformers, `BAAI/bge-small-en-v1.5` (384-dim) by default | in place |
| API | FastAPI | planned |
| LLM | Groq (free tier), `openai/gpt-oss-120b` by default; `LLM_PROVIDER`/`LLM_MODEL`/`LLM_API_KEY` in `.env` | in place |

## Layout
```
src/askfauxdesk/
  ingest.py       parse corpus files (md/html/pdf/docx/csv) + attach metadata.json
  cli.py          `askfauxdesk` command (inspect, chunks, migrate, index, search, ask, eval,
                  eval-retrieval, eval-answers)
  chunking.py     split documents into chunks
  embeddings.py   text -> vectors
  store.py        Postgres/pgvector persistence (connect, migration runner, incremental
                  indexing keyed on content_hash)
  retrieval.py    query -> relevant chunks (vector_search; role-based filtering planned)
  generation.py   grounded prompt + thin LLMClient + [doc_id] citation parsing
  evaluation.py   score against the eval set (retrieval: recall@k, MRR@k; answers: LLM judge
                  for correctness + faithfulness, with an on-disk LLM reply cache)
  api.py          FastAPI app
tests/            pytest tests
scripts/          utility scripts (db_check.py: connect + enable pgvector)
migrations/       plain SQL schema migrations (001_init.sql, ...), applied in order;
                  never edit an applied file, add a new numbered one instead. If `index`
                  must fill a new column, bump store.INDEX_FORMAT_VERSION too
docker-compose.yml  Postgres 16 + pgvector, credentials from .env
Context-folder/   the corpus (also referred to as data/fauxdesk/)
  corpus/         the ONLY folder to ingest (md, html, pdf, docx, csv)
  metadata.json   per-document access roles, dates, version, status
  eval/           43 eval questions (evaluation only)
  answer_key/     ground truth (never read)
.env.example      config template; real values go in .env (git-ignored)
Makefile          shortcuts for the commands below
```

## Commands
GNU make 4.4 is installed; `make <target>` and the `uv`/`docker` commands are equivalent.

| Task | Command | make |
|---|---|---|
| Install / sync deps | `uv sync` | `make install` |
| Test | `uv run pytest` | `make test` |
| Test, skipping model-loading tests | `uv run pytest -m "not slow"` | |
| Test incl. database tests (`db` marker) | `uv run --env-file .env pytest` | |
| Lint | `uv run ruff check .` | `make lint` |
| Format | `uv run ruff format .` | `make format` |
| Lint + test | | `make check` |
| Start Postgres + pgvector | `docker compose up -d --wait` | `make db-up` |
| Check DB + pgvector | `uv run --env-file .env python scripts/db_check.py` | `make db-check` |
| Create / update DB schema | `uv run --env-file .env askfauxdesk migrate` | `make migrate` |
| Parse corpus + print summary | `uv run askfauxdesk inspect` | `make inspect` |
| Chunk stats / one doc's chunks | `uv run askfauxdesk chunks [--doc D07] [--chunk-size N --overlap N]` | `make chunks` |
| Index corpus into Postgres (only changed docs re-embedded) | `uv run --env-file .env askfauxdesk index` | `make ingest` |
| Vector search (top-k chunks, no role filter yet) | `uv run --env-file .env askfauxdesk search "refund window" [-k 5]` | |
| Answer a question with citations (calls the LLM) | `uv run --env-file .env askfauxdesk ask "What is the refund window?" [-k 5]` | |
| Full eval: both evals + `results/REPORT.md` (and `REPORT_<tag>.md`) | `uv run --env-file .env askfauxdesk eval --tag baseline` | `make eval TAG=baseline` |
| Retrieval eval (recall@5, MRR@5; saves `results/retrieval_<timestamp>.json`) | `uv run --env-file .env askfauxdesk eval-retrieval [-k 5]` | `make eval-retrieval` |
| Answer eval (LLM judge; cached in `results/llm_cache.json`; saves `results/answers_<timestamp>.json`) | `uv run --env-file .env askfauxdesk eval-answers [--limit N] [--no-cache]` | `make eval-answers` |
| Serve | not implemented yet | `make serve` |

Add dependencies with `uv add <pkg>` (dev-only: `uv add --dev <pkg>`). Never use `pip install`:
it bypasses `pyproject.toml` and `uv.lock`.

## Rules
- **Small steps only.** One step per change; do not build ahead of the current step.
- **Explain before coding.** Give a short plan (at most 5 bullets) and wait for approval
  before writing code.
- **Keep answers out of ingestion.** Never read `Context-folder/answer_key/` or
  `Context-folder/eval/` during ingestion. Ingest only `Context-folder/corpus/`.
  `eval/` is used only by evaluation code; `answer_key/` is never read.
- **Never hardcode secrets.** API keys, DB URLs and passwords come from environment
  variables (`.env`); add new settings to `.env.example` with placeholder values only.
- **Metadata is metadata.** Use `metadata.json` to attach roles, dates and status to chunks;
  do not embed it as document text.
