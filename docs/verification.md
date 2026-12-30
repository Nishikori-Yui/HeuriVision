# Verification record

The current verification run used Python 3.12.13 on the local macOS ARM64 host. Framework checks use deterministic integer fixtures, Mock Providers, Mock Agents and synthetic benchmark splits. No formal vision dataset or research workload was used.

## Automated checks

| Check | Result |
| --- | --- |
| Locked pytest suite | 52 passed, 3 skipped |
| Ruff check | Passed |
| Ruff format check | Passed |
| git diff --check | Passed |
| React TypeScript and Vite production build | Passed |
| Chromium Dashboard integration | 1 passed in 6.52 seconds |
| Docker isolation and timeout cleanup | 2 passed |
| Mock bounded Agent acceptance | Passed |

The pytest suite remains offline by default. Its conditional skips cover the separately invoked browser and Docker checks. The browser test exercised connection profiles, experiment creation, start, pause, resume, candidate metrics, source diff, lineage, logs, cancellation and archive download. The Docker checks exercised a read-only public mount, disabled networking, environment and key isolation, and cleanup after a timed-out worker.

The bounded Agent acceptance test uses a predetermined synthetic source for each candidate. The Mock HTTP provider drives a persistent session through workspace manifest reading, a missing-file recovery observation, source writing, development evaluation, experiment result reading, finding recording, artifact storage and explicit submission. The test verifies tool journals, hashes, memory, budget totals, export contents and final evaluation isolation.

The candidate registry now persists the Agent tool result journal alongside the candidate record. This keeps tool trajectory data available after submission instead of depending on the removed pending-job record. The bounded acceptance uses the fixture-only subprocess worker and does not require a Docker daemon.

Live provider checks are intentionally excluded from this public verification record. They use user-supplied credentials, remain opt-in, and are performed locally with the synthetic fixture drivers described in the provider guide.

The repository contains only deterministic local verification evidence. Provider responses, account-specific diagnostics, token usage, cost estimates and run archives remain outside the public source tree.


## Known limits

Subprocess execution is suitable for the deterministic built-in fixture and is not a security boundary for arbitrary generated code. Docker provides the local isolation features tested above. Remote workers, GPU execution and optional external Agent SDK adapters remain extension points.
