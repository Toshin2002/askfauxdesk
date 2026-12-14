---
title: Fauxdesk REST API Reference (v2)
company: Fauxdesk Technologies (fictional company, synthetic document)
department: Engineering
access: public
last_updated: 2026-09-08
version: v2
---

# Fauxdesk REST API Reference (v2)

The Fauxdesk API lets you create and manage tickets, contacts and webhooks
programmatically. All requests and responses use JSON.

## Base URL

```
https://api.fauxdesk.example/v2
```

> **API v1 is deprecated** as of release v3.2 (8 September 2026) and will be switched
> off on **31 January 2027**. Migrate all integrations to v2 before that date.

## Authentication

Create an API token in **Settings → Developer → API tokens**. Only admins can create
tokens. Send the token as a Bearer token:

```http
GET /v2/tickets HTTP/1.1
Host: api.fauxdesk.example
Authorization: Bearer fdx_live_3f9a...c21
```

Tokens do not expire automatically, but they can be revoked at any time. Treat them like
passwords.

## Rate limits

Limits are applied per account, per minute:

| Plan | Requests per minute |
|---|---|
| Starter | 60 |
| Growth | 300 |
| Enterprise | 1,200 |

When you exceed the limit the API returns HTTP `429` with error code `E-4290` and a
`Retry-After` header giving the number of seconds to wait.

## Pagination

List endpoints use cursor-based pagination.

| Parameter | Description |
|---|---|
| `limit` | Items per page. Default 25, maximum 100. |
| `cursor` | Opaque cursor returned as `next_cursor` in the previous response. |

When `next_cursor` is `null` you have reached the last page.

## Tickets

### List tickets
`GET /v2/tickets?status=open&limit=50`

### Create a ticket
`POST /v2/tickets`

```json
{
  "subject": "Cannot reset password",
  "description": "Customer reports the reset email never arrives.",
  "requester_email": "asha@customer.example",
  "priority": "P2",
  "tags": ["login", "email"]
}
```

Attachments are uploaded with `POST /v2/tickets/{id}/attachments` as
`multipart/form-data`. The maximum attachment size is 25 MB; larger files return
`E-2207`.

### Update a ticket
`PATCH /v2/tickets/{id}` — any of `status`, `priority`, `assignee_id`, `tags`.

Valid statuses: `open`, `pending`, `on_hold`, `solved`, `closed`.

## Contacts

- `GET /v2/contacts` — list contacts
- `POST /v2/contacts` — create a contact (`email` is required and must be unique)
- `GET /v2/contacts/{id}/tickets` — tickets raised by a contact

## Webhooks

Register a webhook with `POST /v2/webhooks`:

```json
{
  "url": "https://hooks.yourapp.example/fauxdesk",
  "events": ["ticket.created", "ticket.solved"],
  "secret": "whsec_..."
}
```

Every delivery includes an `X-Fauxdesk-Signature` header: the HMAC-SHA256 of the raw
request body, signed with your webhook secret and hex-encoded. Verify it before trusting
the payload. A mismatch is logged on our side as `E-4012`.

Failed deliveries (non-2xx responses) are retried 5 times with exponential backoff over
roughly 2 hours.

## Errors

Errors return a JSON body:

```json
{ "error": { "code": "E-4290", "message": "Rate limit exceeded", "retry_after": 12 } }
```

See the Troubleshooting & Error Codes guide for the full list of error codes.
