# Acceptance record

Python 3.12.13 on macOS ARM64, Docker via Colima on Linux ARM64, and a local Chromium headless shell. The locked uv suite completed with 21 passed in 7.29 seconds. Both HV_TEST_BROWSER and HV_TEST_DOCKER were enabled. The React production build passed TypeScript checking and Vite bundling.

- tests/test_core.py exercises the CLI, HTTP API, both proposal modes, multi-island scheduling, migration, persistence, pause and restart, interrupted reservations, cross-run accounting, split gates, Pareto comparison, limits, rollback and artifact validation.
- tests/test_accounting.py exercises the compatible HTTP contract via MockTransport, monetary admission, error redaction and in-flight cancellation.
- tests/test_browser.py drives a real loopback server with Chromium, saves a mock profile, creates and controls runs, views metrics, Pareto candidates, diffs, lineage and logs, and downloads an archive.
- The Docker check verifies loopback-only networking, absence of a host environment marker and read-only fixture access. It also runs a full one-candidate synthetic job.

No live inference endpoint, paid tokens, formal dataset or vision research task was used. Linux x86-64 and vendor-specific billing behavior remain unverified.
