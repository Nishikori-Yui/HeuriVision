# HeuriVision architecture

HeuriVision is a modular Python application with a local SQLite store. The CLI and FastAPI application call the same configuration, store and scheduler APIs. The React dashboard uses FastAPI. Workers execute candidate programs through a replaceable backend interface. Provider and Agent adapters are independent of the worker host.

```mermaid
flowchart LR
  CLI[CLI] --> Core[Config + Store + Scheduler]
  UI[React Dashboard] --> API[FastAPI]
  API --> Core
  Core --> Budget[Budget and checkpoint ledger]
  Core --> Outer[Outer Evolution Loop]
  Outer --> Islands[Island sessions and population]
  Islands --> Inner[Inner Research Loop]
  Inner --> Runtime[Agent Runtime adapter]
  Runtime --> Provider[LLM Provider adapter]
  Inner --> Tools[Configured Tool Registry]
  Tools --> Dev[Development Evaluator]
  Outer --> Selection[Selection Evaluator]
  Core --> Final[Final Evaluator]
  Dev --> Worker[Worker protocol]
  Selection --> Worker
  Final --> Worker
  Worker --> Local[Subprocess or Docker]
  Core --> Registry[Candidates, experiments, artifacts and lineage]
  Registry --> DB[(SQLite)]
```

## Dual loop

The outer evolution loop owns candidate admission, selection evaluation, population updates, parent selection, elitism, migration and the Pareto archive. One outer iteration can run one proposal request and several inner research steps. The inner loop owns the Agent session, configured tools, development experiments, research memory and final candidate submission for that outer iteration. Stateless mode uses one proposal and does not retain Agent research state. Agentic mode restores per-island sessions and allows bounded multi-turn tool use.

Agent adapters implement proposal, extraction and session restoration. Provider adapters return normalized usage for every request. Provider credentials stay in the controller process. Agent and Provider adapters do not execute candidate code. Candidate code reaches only the Worker interface.

## Evaluation boundaries

Development evaluation is available to inner research tools and uses the `dev` split. Selection evaluation is controlled by the outer loop and uses the `selection` split. Final evaluation runs only against the `test` split after the run is closed. Final reports are stored separately and are not added to candidate metrics, island history or research memory. Evaluation configuration and scoring stay in the trusted controller.

Each stage can override worker limits. Dataset implementations receive the selected split through the Benchmark protocol. The synthetic benchmark generates distinct deterministic samples for each split.

## Persistence and budgets

SQLite stores run configuration snapshots, outer pending jobs, candidate metadata, island state, reports, usage and internal research experiment records. Source and evaluator artifacts are stored under the run artifact directory and checked by SHA-256 on export. Pending work records its phase and accumulated Provider usage so a restart can resume evaluation without repeating a completed proposal request.

Request journals and settled_usage are additive checkpoint fields. When loading a legacy inner checkpoint, the scheduler settles its accumulated usage before reserving another turn. Legacy evaluation checkpoints mark their existing counters as settled. A regression test covers this conversion. An old checkpoint with an unjournaled in-flight API request has no reliable response record to reconstruct.

The budget ledger admits a candidate with its first request reservation. Each later inner request reserves its own current prompt and output limit before contacting a provider. Response text, raw vendor usage, normalized counters and settlement are persisted together. Completed replies can be replayed locally. Unconfirmed dispatched requests retain their reservation and require inspection before retrying. Cache and reasoning counters are subsets of input and output respectively. Internal development and selection evaluations reserve and release CPU capacity across their experiment, island, Agent and loop records.

The schema exposes scoped token, cost, wall-time, evaluation, internal experiment, CPU and GPU limits. Admission checks and active-time clocks cover experiment, Island, Agent and research-loop scopes. Pauses stop scoped clocks. Interrupted evaluations release reservations and conservatively charge the reserved execution time. Local subprocess and Docker workers reject positive GPU requests because they are CPU-only. Remote Worker adapters may report GPU telemetry through the same contract.

## Isolation and workers

Subprocess execution is intended for deterministic built-in fixtures and is not a security boundary for arbitrary candidate code. Docker workers disable networking, mount the root filesystem read-only, drop capabilities, and apply memory, CPU, process and wall-time limits. Public data mounts are read-only. The Worker protocol is an extension point for future remote Linux, ARM or GPU workers. The current controller remains local and does not provide remote scheduling.

## Extension points

Install Python entry points in `heurivision.agents`, `heurivision.providers`, `heurivision.benchmarks` and `heurivision.workers`. The core stays a single process with SQLite and asyncio. ShinkaEvolve, OpenEvolve, OpenHands SDK, LiteLLM and pymoo remain optional integration choices rather than required runtime dependencies.
## Development plan

1. Add provider-specific adapters when a concrete channel requires a wire format beyond the current compatible and Responses protocols.
2. Exercise custom Worker entry points and stage-specific dataset and resource configuration.
3. Keep remote execution, GPU telemetry and optional Agent SDK adapters behind their current protocols until a concrete integration is needed.
