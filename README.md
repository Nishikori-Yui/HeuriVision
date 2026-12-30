# HeuriVision

A local framework for managing non-neural vision program discovery. Python 3.12, asyncio, SQLite, FastAPI, React and TypeScript. No GPU dependency. The only bundled task is an integer fixture. Creating an experiment stores its validated snapshot. Starting it is a separate action.

Licensed under the [MIT License](LICENSE).

## Quick start

From the repository root on macOS or Linux with uv installed:

```sh
uv sync --locked --python 3.12
uv run hv validate examples/mock.yaml
uv run hv doctor examples/mock.yaml
RUN_ID=$(uv run hv create examples/mock.yaml)
uv run hv start "$RUN_ID"
uv run hv candidates "$RUN_ID"
uv run hv export "$RUN_ID" result.zip
```

This smoke test uses three islands, five generations, a maximum of two simultaneous workers and 180 simulated tokens. The default state directory is .hv under the working directory. Use the same HV_HOME for CLI and web.

## Local dashboard

Install Node 22.12+ and npm, then run:

```sh
npm --prefix web ci
npm --prefix web run build
uv run hv serve
```

Open [the dashboard](http://127.0.0.1:8765) or [interactive API docs](http://127.0.0.1:8765/docs). The server serves the checkout's web/dist. It is a trusted, single-user loopback application. Run the CLI directly for headless use.

## Worker deployment

Build on the target machine with its native Docker engine. The base image contains Python standard library support. Package any additional inference dependencies in a reviewed derivative image and set limits.image. Set limits.worker to docker for generated code. The subprocess worker accepts only the exact bundled fixture.

```sh
docker build -t heurivision-worker:local .
```

## Verification

```sh
uv run ruff check
uv run pytest -q
uv run playwright install chromium
HV_TEST_DOCKER=1 HV_TEST_BROWSER=1 uv run pytest -q
```

Build the UI and worker before the last command. HV_CHROMIUM can point to an installed Chromium executable. Optional tests need a running Docker daemon and a checkout visible to Docker. The suite intercepts the compatible HTTP request in memory. No provider credentials or research data are required.

## Authorized live integration checks

The opt-in live drivers use fixed synthetic programs and require explicit authorization for provider charges. Save the configured credential in the controller environment or an ignored .env.local file. Credential files are read without shell evaluation.

    uv run python scripts/verify_live.py --live

It checks Chat Completions, Responses JSON, Responses SSE, two concurrent Island sessions, development tools, pause and resume, frozen final evaluation and exports. The local worker checks every source against the trusted fixture before execution. Reports and archives are saved under .hv/live. The configured cost rates use the official peak prices and can exceed off-peak billing. See the provider guide and acceptance record for the measured results.

The bounded Agent acceptance driver exercises persistent tool use, workspace recovery, development evaluation, structured memory, research artifacts and candidate submission. It is finite and synthetic. Candidate evaluation uses the fixture-only subprocess worker and does not require a Docker daemon.

    uv run python scripts/verify_agent.py --live --config examples/deepseek.yaml

For an OpenAI-compatible channel configured through BASE_URL and API_KEY, set --channel and select the protocol supported by that channel.

    uv run python scripts/verify_agent.py --live --channel --model gpt-6.1-sol --protocol compatible --islands 1 --generations 1

For the OpenAI API, configure the Responses endpoint and set OPENAI_API_KEY in the controller environment or ignored .env.local file. The driver checks the available model list before sending an inference request.

    uv run python scripts/verify_agent.py --live --config examples/openai.yaml --islands 1 --generations 1

The acceptance driver uses the fixed Agent runtime. It performs the synthetic validation tools in a controller-defined order, then submits the candidate. The fixed sequence is memory_search, workspace_read for the manifest, workspace_read for the expected missing file, workspace_write, dev_evaluate, experiment_results, record, artifact_store and candidate submission. The model supplies the fixed candidate source while the Scheduler exercises the real Tool Registry, Evaluator, Store, export and final evaluation contracts.

To type the key into the local terminal without echoing it or saving it, add --prompt-api-key. The available model listing runs before any inference request.

    uv run python scripts/verify_agent.py --live --config examples/openai.yaml --prompt-api-key --islands 1 --generations 1

## Guides

- [Operations, budgets and limitations](docs/operations.md)
- [Architecture, references and development plan](docs/architecture.md)
- [Dual-loop synthetic configuration](examples/dual-loop.yaml)
- [API](docs/api.md)
- [Benchmark development](docs/benchmarks.md)
- [Agent adapters](docs/agents.md)
- [Provider configuration and development](docs/providers.md)
- [OpenAI Responses API example](examples/openai.yaml)
- [Local Responses API example](examples/responses.yaml)
- [DeepSeek fixture integration configuration](examples/deepseek.yaml)
- [Acceptance record](docs/verification.md)
- [Test fixture configuration](examples/mock.yaml)
- [Development boundaries](AGENTS.md)
