"""Opt-in bounded tool-use acceptance with predetermined synthetic programs."""

import argparse
import asyncio
import copy
import getpass
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import httpx

from heurivision.config import Config, load
from heurivision.fixtures import fixture
from heurivision.provider import auth
from heurivision.scheduler import reevaluate, run
from heurivision.store import Store, digest
from scripts.verify_live import load_keys


class AuthorizationCheckError(RuntimeError):
    pass


def acceptance_config(cfg, islands=2, generations=2):
    sources = {
        str(seed): fixture(seed)
        for seed in range(cfg.seed, cfg.seed + islands * generations)
    }
    goal = (
        "Perform a bounded framework tool integration check. Copy supplied source "
        "exactly, without algorithm design or optimization. When asked for Python, "
        "return the source for the supplied seed from this table: "
        + json.dumps(sources)
        + " Before submitting, complete this mandatory checklist in any order: "
        "memory_search, workspace_read acceptance.json, workspace_read retired.py, "
        "workspace_write draft.py, dev_evaluate, experiment_results, record a finding, "
        "and artifact_store evidence-SEED.txt. Every checklist tool must return before "
        "you submit. A missing retired.py is an expected recovery observation. Do not "
        "submit until artifact_store reports success. After record returns, your next "
        "response must be exactly one JSON tool action for artifact_store with name "
        "evidence-SEED.txt and text containing the development result. Do not return "
        "prose, source code, or a submit action at that point."
        "your workspace for the manifest. Choose the tool order yourself. Check "
        "the manifest's stale_path with workspace_read and recover from its "
        "missing-file error using the manifest source. Write draft.py with the "
        "current exact source, evaluate that source on development data, read "
        "experiment_results, record a finding mentioning the current seed and "
        "development result, and save a text evidence artifact named evidence-SEED.txt. "
        "Search persistent memory for earlier findings in every loop. Submit the "
        "exact current source after satisfying these criteria. Do not create the "
        "stale file. Repeat the criteria for each new candidate, using its seed. "
        "Use tool arguments exactly as described by the schemas."
    )
    data = cfg.model_dump(mode="json")
    data.update(
        name=f"Bounded tool acceptance {cfg.providers[0].model}",
        goal=goal,
        agent="fixed",
        benchmark="synthetic",
        dataset={"size": 8},
        mode="agentic",
        islands=islands,
        concurrency=islands,
        generations=generations,
        population=2,
        migration_interval=0,
        crossover=False,
        targets={},
        constraints={},
        research={
            "max_steps": 9,
            "context_chars": 12000,
            "memory_sharing": "private",
            "tools": [
                "workspace_read",
                "workspace_write",
                "record",
                "memory_search",
                "dev_evaluate",
                "experiment_results",
                "artifact_store",
                "submit_candidate",
            ],
            "required_tools": [
                "memory_search",
                "workspace_read",
                "workspace_write",
                "dev_evaluate",
                "experiment_results",
                "record",
                "artifact_store",
            ],
        },
        limits={"worker": "subprocess", "seconds": 10},
        evaluation={},
        budget={
            "tokens": 2000000,
            "agent_tokens": 1000000,
            "cost": 100,
            "seconds": 1200,
            "candidates": islands * generations,
            "evaluations": islands * generations + 4,
            "internal_experiments": islands * generations * 3,
            "cpu_seconds": 300,
            "scopes": {
                "research_loop": {
                    "tokens": 500000,
                    "seconds": 600,
                    "internal_experiments": 3,
                    "cpu_seconds": 60,
                }
            },
        },
    )
    return Config.model_validate(data)


async def verify_authorized_model(provider):
    endpoint = "openai-response" if provider.wire_api == "responses" else "openai"
    url = str(provider.base_url).rstrip("/") + "/models"
    async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
        response = await client.get(
            url,
            params={"scope": "authorized", "kind": "text", "endpoint": endpoint},
            headers={
                **auth(provider),
                "Accept": "application/json",
                "User-Agent": "HeuriVision/0.1",
            },
        )
    if not response.is_success:
        try:
            error = response.json().get("error", {})
        except (ValueError, AttributeError):
            error = {}
        code = error.get("code") if isinstance(error, dict) else None
        request_id = response.headers.get("x-request-id") or response.headers.get(
            "request-id"
        )
        details = [f"HTTP {response.status_code}"]
        if code:
            details.append(f"error.code={code}")
        if request_id:
            details.append(f"request_id={request_id}")
        raise AuthorizationCheckError(
            "Authorized model lookup failed for "
            + endpoint
            + " ("
            + ", ".join(details)
            + ")"
        )
    payload = response.json()
    model_ids = {
        item.get("id") for item in payload.get("data", []) if isinstance(item, dict)
    }
    if provider.model not in model_ids:
        raise ValueError(
            f"Model {provider.model} is not authorized for endpoint {endpoint}"
        )
    return endpoint


def check_candidate(candidate, cfg):
    source = fixture(candidate["seed"])
    assert candidate["source"] == source
    assert candidate["sha256"] == digest(source.encode())
    calls = list(candidate.get("tool_results", {}).values())
    if not calls:
        raise AssertionError(
            "Agent submitted the candidate without completing the configured tool acceptance steps"
        )
    names = {call["tool"] for call in calls}
    assert set(cfg.research.tools) - {"submit_candidate"} <= names
    assert any(
        call["tool"] == "workspace_read"
        and call["arguments"].get("path") == "retired.py"
        and call["value"].get("error") == "FileNotFoundError"
        for call in calls
    ), "The Agent did not recover from the stale manifest pointer"
    assert any(
        call["tool"] == "workspace_write"
        and call["arguments"] == {"path": "draft.py", "text": source}
        for call in calls
    )
    assert any(
        call["tool"] == "dev_evaluate" and "metrics" in call["value"] for call in calls
    )
    assert any(
        call["tool"] == "record"
        and call["arguments"].get("kind") == "finding"
        and str(candidate["seed"]) in call["arguments"].get("text", "")
        for call in calls
    )
    if candidate["generation"] > 1:
        assert any(
            call["tool"] == "memory_search"
            and any(item["kind"] == "finding" for item in call["value"])
            for call in calls
        ), "Persistent memory was not retrieved in a later generation"


async def verify(cfg, destination, cost_basis, pause=True):
    store = Store(destination)
    run_id = store.create(cfg)
    state = store.get(run_id)
    for island in range(cfg.islands):
        workspace = store.directory(state) / "sessions" / str(island)
        workspace.mkdir(parents=True)
        manifest = {
            "purpose": "Fixed synthetic framework acceptance",
            "stale_path": "retired.py",
            "sources": {
                str(cfg.seed + generation * cfg.islands + island): fixture(
                    cfg.seed + generation * cfg.islands + island
                )
                for generation in range(cfg.generations)
            },
        }
        (workspace / "acceptance.json").write_text(json.dumps(manifest, indent=2))
    store.control(run_id, "start")
    task = asyncio.create_task(run(store, run_id))
    paused = False
    previous_progress = None
    try:
        while not task.done():
            state = store.get(run_id)
            progress = (
                state["status"],
                len(state["usage"]["requests"]),
                len(state["candidates"]),
            )
            if progress != previous_progress:
                print(
                    json.dumps(
                        dict(
                            run_id=run_id,
                            status=progress[0],
                            requests=progress[1],
                            candidates=progress[2],
                        )
                    ),
                    flush=True,
                )
                previous_progress = progress
            if (
                pause
                and not paused
                and state["usage"]["internal_experiments"]
                and state["status"] == "running"
            ):
                store.control(run_id, "pause")
                paused = True
            if paused and state["status"] == "paused" and not state["pending"]:
                break
            await asyncio.sleep(0.05)
        await task
        if paused:
            assert store.get(run_id)["status"] == "paused"
            store.control(run_id, "resume")
            await run(Store(store.root), run_id)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    state = store.get(run_id)
    assert state["status"] == "completed", {
        "status": state["status"],
        "reason": state["reason"],
        "logs": state["logs"][-5:],
    }
    assert len(state["candidates"]) == cfg.islands * cfg.generations, {
        "status": state["status"],
        "reason": state["reason"],
        "candidates": len(state["candidates"]),
        "stopped_jobs": {
            key: {"error": value.get("error"), "phase": value.get("phase")}
            for key, value in state.get("stopped_jobs", {}).items()
        },
        "logs": state["logs"][-8:],
    }
    for candidate in state["candidates"].values():
        check_candidate(candidate, cfg)
    assert all(
        item["status"] == "completed" for item in state["research_experiments"].values()
    )
    assert len(state["research_artifacts"]) >= len(state["candidates"])
    requests = state["usage"]["requests"]
    assert all(item["status"] == "completed" for item in requests)
    for field in ("input", "output", "cached", "reasoning", "tokens"):
        assert state["usage"][field] == sum(item["usage"][field] for item in requests)
    assert abs(state["usage"]["cost"] - sum(item["cost"] for item in requests)) < 1e-9
    assert store.ledger()["used"] == state["usage"]["tokens"]
    ledgers = [state["usage"]] + [
        record
        for group in state["usage"]["scopes"].values()
        for record in group.values()
    ]
    assert all(not item.get("cpu_reserved", 0) for item in ledgers)
    frozen = {
        key: copy.deepcopy(state[key])
        for key in (
            "candidates",
            "islands",
            "research_experiments",
            "research_artifacts",
        )
    }
    cid = next(iter(state["candidates"]))
    await reevaluate(store, run_id, cid, "test")
    final = store.get(run_id)
    assert all(final[key] == value for key, value in frozen.items())
    assert final["usage"]["requests"] == requests
    exported = store.export(run_id)
    with ZipFile(io.BytesIO(exported)) as archive:
        for name in archive.namelist():
            content = archive.read(name)
            for provider in cfg.providers:
                if provider.key_env:
                    assert os.environ[provider.key_env].encode() not in content
        for artifact in state["research_artifacts"].values():
            name = "research-artifacts/" + artifact["id"] + "/" + artifact["name"]
            assert digest(archive.read(name)) == artifact["sha256"]
    export_path = store.root / f"{run_id}.zip"
    export_path.write_bytes(exported)
    report = {
        "run_id": run_id,
        "model": cfg.providers[0].model,
        "protocol": cfg.providers[0].kind,
        "status": final["status"],
        "islands": cfg.islands,
        "generations": cfg.generations,
        "worker": cfg.limits.worker,
        "pause_resume": paused,
        "final_report_isolated": True,
        "candidates": len(state["candidates"]),
        "internal_experiments": len(state["research_experiments"]),
        "requests": len(requests),
        "usage": {
            key: state["usage"][key]
            for key in (
                "input",
                "output",
                "cached",
                "reasoning",
                "tokens",
                "cost",
                "cpu_seconds",
            )
        },
        "cost_basis": cost_basis,
        "export": str(export_path),
    }
    (store.root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--config", type=Path, default=Path("examples/deepseek.yaml"))
    parser.add_argument("--env-file", type=Path, default=Path(".env.local"))
    parser.add_argument(
        "--channel", action="store_true", help="Load BASE_URL and API_KEY"
    )
    parser.add_argument(
        "--prompt-api-key",
        action="store_true",
        help="Read API_KEY securely from the interactive terminal",
    )
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument(
        "--protocol", choices=["responses", "compatible"], default="responses"
    )
    parser.add_argument("--islands", type=int, choices=[1, 2], default=2)
    parser.add_argument("--generations", type=int, choices=[1, 2], default=2)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".hv/live")
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-agent"),
    )
    args = parser.parse_args()
    cfg = load(args.config)
    if args.channel:
        if args.prompt_api_key:
            os.environ["API_KEY"] = getpass.getpass("Provider API key: ")
        load_keys(args.env_file, {"BASE_URL"})
        provider = dict(
            kind=args.protocol,
            base_url=os.environ["BASE_URL"].rstrip("/"),
            key_env="API_KEY",
            auth_file=None,
            model=args.model,
            wire_api="responses" if args.protocol == "responses" else "chat",
            requires_openai_auth=True,
            max_tokens=2048,
            parameters={"reasoning_effort": "none"},
            input_per_million=10,
            output_per_million=100,
        )
        cfg = cfg.model_copy(update={"providers": [type(cfg.providers[0])(**provider)]})
        cost_basis = "Bookkeeping reference rates only: input USD 10/M, output USD 100/M. Channel billing rates are unknown."
    else:
        load_keys(args.env_file, {p.key_env for p in cfg.providers if p.key_env})
        cost_basis = "Configured provider rates. Actual invoice not queried."
    cfg = acceptance_config(cfg, args.islands, args.generations)
    if args.channel:
        try:
            endpoint = asyncio.run(verify_authorized_model(cfg.providers[0]))
        except AuthorizationCheckError as exc:
            raise SystemExit(str(exc)) from None
        print(
            json.dumps(
                {"authorized_model": cfg.providers[0].model, "endpoint": endpoint}
            ),
            flush=True,
        )
    asyncio.run(verify(cfg, args.output, cost_basis))


if __name__ == "__main__":
    main()
