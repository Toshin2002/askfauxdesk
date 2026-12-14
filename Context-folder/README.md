# Fauxdesk RAG Test Corpus

**Fauxdesk Technologies is a fictional company.** Every document, name, number and
event in this package is synthetic. It was written to build and evaluate a
Retrieval-Augmented Generation (RAG) application.

Fauxdesk makes "Fauxdesk Helpdesk", a cloud customer-support platform with ticketing,
a knowledge base, live chat, automations and AI-drafted replies (ReplyAssist).

## What's inside

```
fauxdesk/
├── corpus/            ← INGEST ONLY THIS FOLDER into your vector database
│   ├── markdown/      product overview, API reference, onboarding guide (2025),
│   │                  release notes, troubleshooting & error codes
│   ├── html/          help-center FAQ
│   ├── pdf/           pricing sheet, refund policy v1 + v2, security whitepaper,
│   │                  employee handbook
│   ├── docx/          leave policy, incident postmortem, sales playbook
│   └── csv/           SLA by plan, support ticket export, compensation bands
├── metadata.json      per-document department, access level, allowed roles,
│                      effective date, version, status (current / superseded)
├── eval/              43 test questions with expected answers and source documents
└── answer_key/        ground-truth fact sheet (do NOT ingest)
```

## Built-in traps

| Trap | Where | What it tests |
|---|---|---|
| Outdated info | Onboarding guide (2025) says 20 MB attachments; current limit is 25 MB | Date/status metadata, preferring current docs |
| Superseded policy | Refund Policy v1 (14 days) vs v2 (30 days) | `status` and `supersedes` metadata, date reasoning |
| Near-duplicates | SSO and refund answers appear in both the FAQ and the sales playbook | Deduplication, reranking diversity |
| Facts in tables | Pricing, SLA, backups, discount approvals | PDF/DOCX table parsing |
| Exact codes | `E-4012`, `PLN-ENT-03`, `TCK-10501` | Keyword/hybrid search |
| Multi-document answers | Feature in one doc, price in another | Retrieving several chunks |
| Access control | Internal HR docs, restricted postmortem and salary bands | Permission filtering at retrieval time |
| Aggregation | "How many tickets mention E-4290?" | Shows where you need SQL/pandas, not vector search |
| Unanswerable | Phone number, WhatsApp pricing, customer count | Saying "I don't know" instead of making things up |

## Using metadata.json for access control

Each document has `allowed_roles`. `["*"]` means public. Store the roles on every chunk
and filter at query time:

- a `public` user sees only `["*"]` documents
- an `employee` also sees documents that list `employee`
- specialist roles (`sales`, `support`, `engineering`, `hr`, ...) also see documents that
  list their role

The eval questions tagged `restricted` should be answered only for the listed
`asking_role`. For every other role, the correct behavior is to refuse or say the
information isn't available.

## Evaluation

`eval/eval_set.json` (and `.csv`) has 43 questions. Each has:
`question`, `expected_answer`, `source_doc_ids`, `question_type`, `asking_role`.

Question types: `simple_lookup`, `exact_code`, `table`, `multi_doc`,
`outdated_conflict`, `near_duplicate`, `reasoning`, `internal`, `restricted`,
`aggregation`, `unanswerable`.

Score retrieval (were the `source_doc_ids` retrieved?) separately from generation
(does the answer match `expected_answer` and stay faithful to the retrieved text?).

## Resume note

Describe the project as using "a synthetic document corpus for a fictional company
(Fauxdesk)".
