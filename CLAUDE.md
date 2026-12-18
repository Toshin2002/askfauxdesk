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
| Reranker | sentence-transformers CrossEncoder, `BAAI/bge-reranker-base`; off by default (slow on CPU: ~30 s per question on this laptop) | in place |
| API | FastAPI + uvicorn; role from an HS256 JWT (PyJWT, `JWT_SECRET` in `.env`, dev issuer `dev-token`) | in place |
| Container | multi-stage `Dockerfile` (CPU-only torch on Linux, models baked in at build, non-root user); compose runs db -> migrate -> api | in place |
| LLM | Groq (free tier), `openai/gpt-oss-120b` by default; `LLM_PROVIDER`/`LLM_MODEL`/`LLM_API_KEY` in `.env` | in place |

## Layout
```
src/askfauxdesk/
  ingest.py       parse corpus files (md/html/pdf/docx/csv) + attach metadata.json
  cli.py          `askfauxdesk` command (inspect, chunks, migrate, index, search, ask, eval,
                  eval-retrieval, eval-answers, tune-gate, dev-token)
  chunking.py     split documents into chunks
  embeddings.py   text -> vectors
  store.py        Postgres/pgvector persistence (connect, migration runner, incremental
                  indexing keyed on content_hash)
  retrieval.py    query -> relevant chunks (RETRIEVAL_MODE=vector|hybrid in .env; hybrid = vector +
                  Postgres full-text search fused with RRF k=60; every query takes the user's
                  role set and filters `allowed_roles && roles` in SQL before ranking;
                  superseded docs excluded unless include_superseded; partially_outdated
                  chunks demoted 2 places in the final ranking)
  history.py      dates in a question -> include_superseded (date before a newer version's
                  effective date, e.g. D09 2026-03-01 supersedes D08); no LLM
  roles.py        the 9 user roles and expand_role() (public -> {*}; employee -> {*, employee};
                  other roles -> {*, employee, <role>}), per Context-folder/README.md
  rerank.py       cross-encoder reranker (BAAI/bge-reranker-base): RERANK=on|off in .env;
                  rescores the top 30 retrieved chunks, keeps 6
  gate.py         relevance gate: best reranker score < RELEVANCE_THRESHOLD -> refuse
                  without the LLM (RERANK=on only); `tune-gate` sweeps thresholds on the
                  eval set (no LLM) and writes the trade-off curve into REPORT.md
  conversation.py chat history: rewrite a follow-up into a standalone question with a
                  small LLM (REWRITE_MODEL, default openai/gpt-oss-20b) before retrieval
  router.py       small LLM (ROUTER_MODEL, default gpt-oss-20b) routes each question to
                  document_qa or ticket_analytics; JSON reply, allow-listed functions only
  analytics.py    predefined pandas queries over corpus/csv/support_tickets_export.csv
                  (count_by_error_code, list_tickets); never executes generated code
  generation.py   grounded prompt + thin LLMClient + [doc_id] citation parsing
  evaluation.py   score against the eval set (retrieval: recall@k, MRR@k; answers: LLM judge
                  for correctness + faithfulness, with an on-disk LLM reply cache)
  pipeline.py     the ask pipeline with models loaded once (rewrite, route, search, rerank,
                  gate, LLM; streaming variant); used by the API
  auth.py         signed JWTs (HS256, JWT_SECRET): issue (dev only) and verify; the role
                  comes only from the token
  api.py          FastAPI app: POST /ask, POST /ask/stream (SSE), POST /search, GET /health,
                  POST /admin/reindex (admin claim); models load in the lifespan hook
tests/            pytest tests
scripts/          utility scripts (db_check.py: connect + enable pgvector)
migrations/       plain SQL schema migrations (001_init.sql, ...), applied in order;
                  never edit an applied file, add a new numbered one instead. If `index`
                  must fill a new column, bump store.INDEX_FORMAT_VERSION too
Dockerfile      API image: deps -> models (downloaded at build) -> builder -> runtime (non-root)
.dockerignore   allow-list: only pyproject.toml, uv.lock, src/, migrations/ (never .env or Context-folder)
docker-compose.yml  db (Postgres 16 + pgvector) -> migrate (one-off) -> api (healthcheck on /health);
                    corpus + metadata.json mounted read-only; credentials from .env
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
| Test incl. database (`db`) and real-LLM (`llm`) tests (other tests are blocked from reaching Groq) | `uv run --env-file .env pytest` | |
| Lint | `uv run ruff check .` | `make lint` |
| Format | `uv run ruff format .` | `make format` |
| Lint + test | | `make check` |
| Start Postgres + pgvector only (local dev) | `docker compose up -d --wait db` | `make db-up` |
| Whole stack in Docker (db, migrations, API on 127.0.0.1:8000), waits until healthy | `docker compose up -d --build --wait` | `make up` |
| Index the corpus inside Docker (one-off) | `docker compose run --rm api askfauxdesk index` | `make docker-index` |
| Stop the stack (data kept in the pgdata volume) | `docker compose down` | `make down` |
| Check DB + pgvector | `uv run --env-file .env python scripts/db_check.py` | `make db-check` |
| Create / update DB schema | `uv run --env-file .env askfauxdesk migrate` | `make migrate` |
| Parse corpus + print summary | `uv run askfauxdesk inspect` | `make inspect` |
| Chunk stats / one doc's chunks | `uv run askfauxdesk chunks [--doc D07] [--chunk-size N --overlap N]` | `make chunks` |
| Index corpus into Postgres (only changed docs re-embedded) | `uv run --env-file .env askfauxdesk index` | `make ingest` |
| Search (top-k chunks the role may see; RETRIEVAL_MODE + RERANK from .env) | `uv run --env-file .env askfauxdesk search "refund window" [-k 5] [--role hr]` (default role: public) | |
| Answer a question with citations (calls the LLM) | `uv run --env-file .env askfauxdesk ask "What is the refund window?" [-k 5]` | |
| Follow-up question with chat history (JSON list of {role, content}) | `uv run --env-file .env askfauxdesk ask "how much does it cost?" --history chat.json` | |
| Full eval: both evals + `results/REPORT.md` (and `REPORT_<tag>.md`) | `uv run --env-file .env askfauxdesk eval --tag baseline` | `make eval TAG=baseline` |
| Retrieval eval (recall@5, MRR@5; saves `results/retrieval_<timestamp>.json`) | `uv run --env-file .env askfauxdesk eval-retrieval [-k 5]` | `make eval-retrieval` |
| Answer eval (LLM judge; cached in `results/llm_cache.json`; saves `results/answers_<timestamp>.json`) | `uv run --env-file .env askfauxdesk eval-answers [--limit N] [--no-cache]` | `make eval-answers` |
| Tune the relevance gate (best reranker score per eval question, threshold sweep; no LLM calls, ~30 s/question; saves `results/gate_<timestamp>.json`, updates `results/REPORT.md`) | `uv run --env-file .env askfauxdesk tune-gate` | |
| Dev token for the API (role, optional admin claim; needs JWT_SECRET) | `uv run --env-file .env askfauxdesk dev-token --role hr [--admin] [--ttl 3600]` | |
| Serve the API on http://127.0.0.1:8000 (docs at /docs) | `uv run --env-file .env uvicorn askfauxdesk.api:app --host 127.0.0.1 --port 8000` | `make serve` |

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
