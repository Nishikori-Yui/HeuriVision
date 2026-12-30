# Operating HeuriVision

## Configuration

Copy examples/mock.yaml. Use hv validate PATH to expand defaults, then hv create PATH. The printed ID identifies the frozen config. YAML overlays use HV__ plus a double underscore path. For example HV__BUDGET__TOKENS=240 and HV__PROVIDERS__0__MODEL=local change existing fields on CLI load. Dashboard creation accepts the same expanded object as JSON.

Set HV_HOME to an absolute local state directory before launching clients. Its SQLite database stores profiles, runs, agent histories, active reservations and the shared ledger. The storage key names a subdirectory containing per-run JSON outputs and isolated session files. Back up the complete directory with workers stopped. Set HV_GLOBAL_TOKENS before creating the database. The initial cap defaults to 1000000 and persists across restarts.

## Lifecycle

Run `uv run hv doctor CONFIG` before creating an experiment to check local provider credentials, the Docker socket and worker image without sending a model request. Use `uv run hv` before each command below. Replace ID with a run ID and A and B with candidate IDs.

| Command | Behavior |
| --- | --- |
| providers / benchmarks / list | Show installed providers, tasks or runs |
| start ID | Queue and execute in the foreground |
| pause ID | Stop admission and checkpoint at the current inner-step boundary |
| status ID / budget ID | Inspect island generations, worker IDs, reservations and spend |
| resume ID | Continue a paused, failed or interrupted scheduler after its lock is released |
| stop ID | Cancel dispatch and interrupt outstanding calls |
| candidates ID / candidates ID A | Rank candidates or inspect a version |
| experiments ID | Inspect internal development experiment records |
| compare ID A B | Compare metrics and unified source diff |
| rollback ID A | Restore the originating island's population and context to A while drained |
| evaluate ID A --stage development | Repeat development scoring while idle |
| evaluate ID A --stage selection | Repeat selection scoring while idle |
| evaluate ID A --stage final | Score a closed run on the isolated test split |
| export ID run.zip | Export snapshot, reports, candidate sources, internal experiments and artifacts |
| export ID one.zip --cid A | Include just A's files with the full experiment manifest |

Use a second terminal for foreground control. Each generation schedules one attempt per island in bounded batches. An elite and optionally a second seeded parent provide the variation request. Migration shares elites around a ring at migration_interval, with zero disabling migration. The ordered objectives define lexicographic survivor priority. Pareto membership separately compares all valid versions. Targets stop after a candidate meets every specified objective threshold. Constraints impose numeric upper bounds. A completed generation counts attempts, including invalid outputs. Inspect logs and valid candidate count.

Each admission writes a checkpoint. Recovery resumes proposal, inner-loop or selection phases from the stored session and source. Rollback preserves the global generation counter, spent resources and historical archive while restoring candidate session context. Closed runs retain their terminal state. Reserve extra evaluations for manual reports. Exhaustion stops dispatch and persists the state. A new run can use a revised budget.

Budget accounting tracks experiment, Island, Agent and research-loop records. Every model request reserves its current prompt and maximum output, then settles the reported usage. Completed replies are checkpointed for reuse. A request whose response cannot be confirmed retains its reservation. Global wall time, tokens, cost, candidate count, formal evaluations, internal experiment count and CPU admission are enforced. Scoped token, cost, CPU and active wall-time admission are also checked. Pauses stop scoped clocks. Interrupted evaluation reservations are released and charged conservatively. Local workers reject GPU requests. Remote Worker adapters can report GPU seconds through the Worker contract.

## Dashboard

Choose New experiment, edit the snapshot, create it and press Start. Model connections stores named connection objects. Loading a profile copies it into the draft and selects Docker. Use Ranking, Pareto front or Lineage to open a candidate and compare its source against another. Logs and usage refresh every second. The chart follows successful registrations in completion order with settled cumulative tokens.

## Boundaries and next steps

- The trusted controller runs installed benchmark and adapter code. Only install reviewed extensions. The runtime model receives text and development feedback. It has no controller shell. Keep secrets out of config, goals and public mounts.
- Local fixtures run in an isolated Python process with a minimal environment, CPU limit and deadline. Host filesystem and network isolation require Docker. macOS subprocess memory accounting is observational. Docker applies a memory limit, CPU quota, process cap, non-root user, disabled networking, a read-only root and temporary scratch space. Only explicitly public data may be mounted.
- Host wall time includes startup and transport. Latency and peak RSS come from the worker and can be distorted by hostile code. Use external resource instrumentation before relying on adversarial performance rankings. Output size measures the serialized worker response. Algorithms are single Python source units.
- Budget charges use configured rates. Input reservation estimates UTF-8 bytes plus framing, and output uses the requested maximum. Provider-specific accounting can exceed an estimate. Set upstream billing limits for hard monetary enforcement. Manual reports use their own worker timeout and consume evaluation slots.
- Per-run JSON snapshots and pairwise Pareto comparison target small local runs. Scale by normalizing history and indexing metrics, then add shared worker quotas across runs. Concurrency is currently scoped to one run. The supported development target is the local macOS ARM64 host. Docker worker isolation is checked separately when the local Docker engine is available.
