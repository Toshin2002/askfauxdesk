---
title: Troubleshooting & Error Codes
company: Fauxdesk Technologies (fictional company, synthetic document)
department: Support
access: public
last_updated: 2026-09-10
---

# Troubleshooting & Error Codes

This guide lists the error codes you may see in the Fauxdesk app, API responses or
admin logs, what causes them and how to fix them.

## Error code reference

| Code | Name | Where you see it |
|---|---|---|
| E-1003 | SSO assertion expired | Login page (Enterprise SSO) |
| E-2207 | Attachment too large | Ticket editor, API |
| E-3150 | Email forwarding loop detected | Admin → Channels → Email |
| E-4012 | Webhook signature mismatch | Admin → Developer → Webhook logs |
| E-4290 | API rate limit exceeded | API responses (HTTP 429) |

---

## E-1003 — SSO assertion expired

**Cause:** The SAML assertion from your identity provider arrived outside the allowed
time window. This almost always means the identity provider's clock is out of sync.
Fauxdesk allows up to **5 minutes** of clock skew.

**Fix:**
1. Check that your identity provider's server time is synced via NTP.
2. Ask the user to sign in again (assertions are single-use).
3. If it keeps happening, send the SAML trace to support.

## E-2207 — Attachment too large

**Cause:** A file is larger than the **25 MB** per-file limit.

**Fix:** Compress the file, split it, or share it as a link. The limit applies to each
file, not the total size of a ticket.

## E-3150 — Email forwarding loop detected

**Cause:** Fauxdesk received the same message more than 10 times in 5 minutes, usually
because a Fauxdesk notification was forwarded back into the support mailbox.

**Fix:**
1. Remove the rule that forwards Fauxdesk notifications to your support address.
2. In **Admin → Channels → Email**, click **Resume processing**.

## E-4012 — Webhook signature mismatch

**Cause:** Your endpoint computed a different signature from the
`X-Fauxdesk-Signature` header. The most common reasons are:
- Signing a parsed or re-serialised JSON body instead of the **raw** request body.
- Using an old webhook secret after rotating it.
- A proxy that modifies the body (for example, changing whitespace or encoding).

**Fix:** Compute HMAC-SHA256 over the exact raw bytes received, using the current
secret, and compare the hex digests with a constant-time comparison.

## E-4290 — API rate limit exceeded

**Cause:** Your account sent more requests per minute than your plan allows
(Starter 60, Growth 300, Enterprise 1,200).

**Fix:** Wait for the number of seconds in the `Retry-After` header, then retry. Use
exponential backoff, cache results and use `limit=100` on list endpoints to reduce the
number of calls.

---

## Other common issues

**Customers say they never receive replies.** Check that your sending domain has SPF
and DKIM records set up (Admin → Channels → Email → Domain verification).

**Chat widget does not appear.** Make sure the widget snippet is placed before the
closing `</body>` tag and that your Content Security Policy allows
`widget.fauxdesk.example`.
