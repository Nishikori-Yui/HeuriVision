# HeuriVision

A local framework for managing non-neural vision program discovery. Python 3.12, asyncio, SQLite, FastAPI, React and TypeScript. No GPU dependency. The only bundled task is an integer fixture. Creating an experiment stores its validated snapshot. Starting it is a separate action.

## Quick start

From the repository root on macOS or Linux with uv installed:

```sh
uv sync --locked --python 3.12
uv run hv validate examples/mock.yaml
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

## Guides

- [Operations, budgets and limitations](docs/operations.md)
- [Architecture, references and development plan](docs/architecture.md)
- [API](docs/api.md)
- [Benchmark development](docs/benchmarks.md)
- [Agent adapters](docs/agents.md)
- [Provider configuration and development](docs/providers.md)
- [Test fixture configuration](examples/mock.yaml)
- [Development boundaries](AGENTS.md)
