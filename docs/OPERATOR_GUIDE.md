# Operator guide

## Dashboard

The control dashboard is served by the Collector API under `/dashboard`. It shows live
campaigns, the attack-matrix plate, the analysis, a run's timeline, the provider keys and
the audit log. It starts and stops nothing by itself: every button calls the same campaign
service as `labctl campaign`.

### Signing in and roles

* Behind Caddy, the proxy authenticates the user and forwards the name in `X-Auth-User`
  (change the header with `LAB_DASHBOARD_USER_HEADER`). The dashboard believes that header
  only from the addresses in `LAB_DASHBOARD_TRUSTED_PROXIES` (default `127.0.0.1,::1`).
* Without Caddy, put users in `$LAB_ROOT/secrets/dashboard-users` (scrypt hashes, made with
  `PasswordTable.line_for`) and sign in on `/dashboard/login`.
* Roles come from `LAB_DASHBOARD_ROLES` (`user:role,user:role`); everyone else gets
  `LAB_DASHBOARD_DEFAULT_ROLE` (default `viewer`, never `admin`).
  * `viewer`: read campaigns, analysis and runs.
  * `operator`: also start, pause, resume and stop campaigns, plan waves, set budgets, run
    the self-test and smoke checks, read the audit log and the key status.
  * `admin`: also set and clear provider keys.

### What protects it

* Every route checks sign-in, role and a rate limit. Every state change also checks that the
  request comes from the same origin and carries the session's CSRF token (the forms send it
  as `csrf_token`; scripts send `X-CSRF-Token`).
* Every response, errors and static files included, carries a strict Content-Security-Policy
  (`default-src 'none'`, scripts and styles only from the dashboard itself), no framing and
  no caching.
* Provider keys are write-only: the pages show a masked tail and a fingerprint, never the key.
* Each state change, and each refused attempt, is appended to the audit log
  (`$LAB_ROOT/state/dashboard-audit.jsonl`, hash-chained).

### Pages

| Page | Path | Who |
|---|---|---|
| Campaigns | `/dashboard/` | viewer |
| Live campaign and plate | `/dashboard/campaigns/<id>` | viewer |
| Analysis | `/dashboard/campaigns/<id>/analysis` | viewer |
| Run detail | `/dashboard/runs/<run id>` | viewer |
| New campaign | `/dashboard/new` | operator |
| Provider keys | `/dashboard/keys` | operator (read), admin (change) |
| Audit log | `/dashboard/audit` | operator |

The live page follows the campaign over server-sent events
(`/dashboard/campaigns/<id>/events`); ask for JSON on the same address to poll instead.
