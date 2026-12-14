---
title: Fauxdesk Release Notes
company: Fauxdesk Technologies (fictional company, synthetic document)
department: Product
access: public
last_updated: 2026-09-08
---

# Fauxdesk Release Notes

Newest releases first.

---

## v3.2 — 8 September 2026

### New
- **India data residency.** Enterprise customers can now store their data in our new
  India (IN) region. New Enterprise accounts can pick IN at signup; existing accounts
  can request a migration.
- **CSAT surveys in Live Chat.** Customers can rate a chat (1–5 stars) when it ends.
  Results appear in the Satisfaction report.

### Changed
- **API v1 is deprecated.** API v1 will be switched off on **31 January 2027**. All
  integrations should move to API v2 (`https://api.fauxdesk.example/v2`).
- The audit log now records API token creation and revocation.

### Fixed
- Fixed SSO logins failing with `E-1003` for identity providers whose clocks drift by
  a few minutes; allowed clock skew is now 5 minutes.

---

## v3.1 — 14 April 2026

### New
- **ReplyAssist is generally available.** AI-drafted reply suggestions based on your
  knowledge base and past solved tickets. Growth plans include 500 drafts per agent per
  month; Enterprise is unlimited.

### Changed
- **Attachment limit raised from 20 MB to 25 MB** per file.
- Knowledge base search now ranks recently updated articles higher.

### Fixed
- Webhook retries no longer send duplicate `ticket.created` events.

---

## v3.0 — 20 January 2026

### New
- **New agent workspace.** A redesigned three-pane layout with the customer timeline
  always visible.
- **Automations v2.** A visual rule builder with conditions, actions and test mode.

### Changed
- Starter plan agent limit set to 3 agents.
- Priorities renamed from Urgent/High/Normal/Low to P1–P4.

### Removed
- The legacy "classic" agent view has been removed.
