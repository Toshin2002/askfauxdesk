# Fauxdesk — Ground-Truth Fact Sheet (answer key, do NOT ingest)

> Fauxdesk is a **fictional company**. Every name, number and event here is synthetic,
> created to test a Retrieval-Augmented Generation (RAG) pipeline.

This file is the single source of truth used to write every document in `corpus/`
and every answer in `eval/`. Keep it out of your vector database.

## Company
- Name: Fauxdesk Technologies Pvt. Ltd. (product: **Fauxdesk Helpdesk**)
- Founded: 2019, HQ: Pune, India; offices in Pune and Dublin (EU)
- CEO: Meera Kulkarni (fictional); CTO: Daniel Okafor (fictional)
- Employees: ~240 (2026)
- Domain used everywhere: `fauxdesk.example` (reserved, non-routable)

## Product modules
- Ticketing (email + web forms) — all plans
- Knowledge Base — all plans
- Live Chat widget — Growth and Enterprise
- Automations (rules, SLAs, routing) — Growth and Enterprise
- ReplyAssist (AI-drafted replies) — Growth (500 drafts / agent / month), Enterprise (unlimited); GA in v3.1
- SSO (SAML 2.0) and audit logs — Enterprise only
- Data residency: US and EU on all plans; India (IN) region added in v3.2 — Enterprise only
- No phone/voice channel. No on-premise version. (Unanswerable-question traps.)

## Plans and pricing (effective 1 Jan 2026, USD per agent per month)
| Plan | SKU | Annual billing | Monthly billing | Agent limit |
|---|---|---|---|---|
| Starter | PLN-STR-01 | $12 | $15 | max 3 agents |
| Growth | PLN-GRW-02 | $29 | $35 | unlimited |
| Enterprise | PLN-ENT-03 | $59 | not offered (annual only) | unlimited, min 10 agents |
- 14-day free trial of Growth, no card required.
- Nonprofit discount: 20% on annual plans.

## API
- Base URL: `https://api.fauxdesk.example/v2`; auth: Bearer API token (Settings → Developer → API tokens)
- Rate limits (requests/minute): Starter 60, Growth 300, Enterprise 1,200
- Pagination: cursor-based, `limit` max 100 (default 25)
- API v1 deprecated in v3.2 (Sep 2026); **sunset 31 Jan 2027**
- Webhook signature header: `X-Fauxdesk-Signature` (HMAC-SHA256)

## Limits
- Attachment size: **25 MB** (since v3.1, Apr 2026). Previously **20 MB** (onboarding guide 2025 still says 20 MB — outdated trap).

## Error codes
- E-1003 SSO assertion expired (clock skew > 5 min)
- E-2207 Attachment too large (> 25 MB)
- E-3150 Email forwarding loop detected
- E-4012 Webhook signature mismatch
- E-4290 API rate limit exceeded (retry after `Retry-After` header seconds)

## Releases
- v3.0 — 20 Jan 2026: new agent workspace, Automations v2
- v3.1 — 14 Apr 2026: ReplyAssist GA, attachment limit 20 → 25 MB
- v3.2 — 8 Sep 2026: India data residency (Enterprise), API v1 deprecated, CSAT surveys in chat

## Refund policy
- 2024 version (v1, effective 1 Feb 2024, SUPERSEDED): annual plans refundable within **14 days**; monthly non-refundable.
- 2026 version (v2, effective 1 Mar 2026, CURRENT): annual plans full refund within **30 days** of purchase; after that, unused months as **account credit** (not cash); monthly non-refundable; refunds processed in 7–10 business days.

## SLA (by plan)
| Plan | Uptime | P1 first response | P2 first response | Support channel | Service credit if uptime missed |
|---|---|---|---|---|---|
| Starter | 99.5% | 24 business hours | 48 business hours | email | none |
| Growth | 99.9% | 4 hours | 12 hours | email + chat | 10% |
| Enterprise | 99.95% | 1 hour | 4 hours | email + chat + dedicated CSM | 25% |

## Security
- SOC 2 Type II (fictional audit, report dated 30 Jun 2026); ISO 27001 certified
- AES-256 at rest; TLS 1.2+ in transit
- Backups every 6 hours, retained 35 days; RPO 6 h, RTO 4 h
- Annual third-party penetration test

## HR (internal)
- Hybrid: 3 days/week in office; core hours 11:00–16:00 IST
- Probation 6 months; notice period 60 days (30 days during probation)
- Learning budget ₹50,000 per employee per year
- Leave: 24 annual leave days, 12 sick days, carry-forward max 10 days; parental leave 26 weeks primary caregiver, 6 weeks secondary caregiver
- Expense: client dinners up to ₹4,000 per person without pre-approval

## Sales (internal)
- Discount: up to 15% by Account Executive; up to 25% with VP Sales approval; above 25% needs CFO
- Enterprise deals need security questionnaire answered within 5 business days

## Incident (restricted)
- INC-2026-0714, 14 Jul 2026: EU email ingestion outage, 2 h 17 min (09:42–11:59 UTC)
- Root cause: expired TLS certificate on EU mail relay
- Affected: Growth and Enterprise customers in EU region; ~1,870 accounts
- Remediation: automated cert-expiry monitoring (alert at 30 days), runbook update
- Service credits issued per SLA

## Compensation bands 2026 (restricted, ₹ lakh per annum)
- Software Engineer I: 12–18; II: 18–28; Senior: 28–45; Staff: 45–65
- Support Specialist: 5–8; Support Team Lead: 9–14
- Account Executive: 10–16 base
