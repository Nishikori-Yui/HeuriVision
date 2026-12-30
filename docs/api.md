# Local HTTP API

Launch uv run hv serve. See /openapi.json for request schemas. Paths below are relative to /api. Supply Content-Type application/json for bodies and the header X-HV with value local on mutations. The header guards browser cross-origin writes. Any local client can operate this instance.

| Method | Path | Result |
| --- | --- | --- |
| GET | /catalog | Defaults, saved profiles, benchmarks, global ledger |
| PUT / DELETE | /profiles/{name} | Upsert a Provider object or delete a profile |
| GET | /runs | Newest summaries first |
| POST | /runs | Config object → created ID |
| GET | /runs/{id} | Snapshot with logs, pending work, islands, usage, versions, ranking and Pareto IDs |
| POST | /runs/{id}/{action} | start, pause, resume or cancel |
| GET | /runs/{id}/diff?a=A&b=B | JSON string with unified diff |
| GET | /runs/{id}/export | ZIP, optionally filtered with cid |
| GET | /runs/{id}/research | Internal development experiment records |
| POST | /runs/{id}/evaluate/{cid} | Independent report with stage=development, selection or final |

Start and resume enqueue background execution. Poll the detail endpoint for completion. A missing record returns 404, invalid state returns 409 and schema errors return 422.

```sh
curl -H 'X-HV: local' -H 'Content-Type: application/json' -d '{"limits":{"worker":"subprocess"}}' http://127.0.0.1:8765/api/runs
```
