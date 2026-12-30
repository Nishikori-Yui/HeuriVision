"""Opt-in live protocol checks using exact, trusted synthetic fixtures."""

import argparse
import asyncio
import copy
import io
import json
import os
import shlex
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

from heurivision.config import Config, load
from heurivision.fixtures import fixture
from heurivision.scheduler import reevaluate, run
from heurivision.store import Store


def load_keys(path, names):
    """Read only requested credential variables without evaluating shell code."""
    if path.is_file():
        for line in path.read_text().splitlines():
            name, separator, value = line.partition("=")
            name = name.strip()
            if separator and name in names and not os.environ.get(name):
                words = shlex.split(value, comments=True)
                if len(words) != 1 or not words[0]:
                    raise ValueError(f"Invalid credential assignment for {name}")
                os.environ[name] = words[0]
    if any(not os.environ.get(name) for name in names):
        raise ValueError("Configure the credential environment variables first")


async def check(store, cfg, label, pause):
    run_id = store.create(cfg)
    store.control(run_id, "start")
    task = asyncio.create_task(run(store, run_id))
    paused = False
    try:
        if pause:
            while not task.done():
                state = store.get(run_id)
                if (
                    state["usage"]["internal_experiments"]
                    and state["status"] == "running"
                ):
                    store.control(run_id, "pause")
                    paused = True
                    break
                await asyncio.sleep(0.01)
        await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    if pause:
        assert paused, "The live inner loop never reached its pause boundary"
        assert store.get(run_id)["status"] == "paused"
        store.control(run_id, "resume")
        await run(Store(store.root), run_id)
    state = store.get(run_id)
    assert state["status"] == "completed", {
        "status": state["status"],
        "reason": state["reason"],
        "logs": state["logs"][-4:],
    }
    assert not state["pending"]
    assert len(state["candidates"]) == cfg.islands
    for candidate in state["candidates"].values():
        assert candidate["source"] == fixture(candidate["seed"])
    if cfg.mode == "agentic":
        assert len(state["research_experiments"]) == cfg.islands
        assert all(
            item["status"] == "completed"
            for item in state["research_experiments"].values()
        )
    requests = state["usage"]["requests"]
    assert all(
        item["status"] == "completed" and "raw_usage" in item for item in requests
    )
    expected = cfg.islands * (cfg.research.max_steps if cfg.mode == "agentic" else 1)
    assert len(requests) == expected
    for field in ("input", "output", "cached", "reasoning", "tokens"):
        assert state["usage"][field] == sum(item["usage"][field] for item in requests)
    assert abs(state["usage"]["cost"] - sum(item["cost"] for item in requests)) < 1e-10
    assert state["usage"]["cpu_reserved"] == 0
    assert all(
        item.get("cpu_reserved", 0) == 0
        for group in state["usage"]["scopes"].values()
        for item in group.values()
    )
    frozen_candidates = copy.deepcopy(state["candidates"])
    frozen_islands = copy.deepcopy(state["islands"])
    cid = next(iter(state["candidates"]))
    await reevaluate(store, run_id, cid, "selection")
    await reevaluate(store, run_id, cid, "test")
    final = store.get(run_id)
    assert final["candidates"] == frozen_candidates
    assert final["islands"] == frozen_islands
    assert final["usage"]["requests"] == requests
    exported = store.export(run_id)
    with ZipFile(io.BytesIO(exported)) as archive:
        assert (
            len([name for name in archive.namelist() if name.endswith("candidate.py")])
            >= cfg.islands
        )
        for name in archive.namelist():
            content = archive.read(name)
            for provider in cfg.providers:
                if provider.key_env:
                    assert os.environ[provider.key_env].encode() not in content
    export_path = store.root / f"{run_id}.zip"
    export_path.write_bytes(exported)
    usage = state["usage"]
    result = {
        "protocol": label,
        "run_id": run_id,
        "status": final["status"],
        "requests": len(requests),
        "tokens": usage["tokens"],
        "input": usage["input"],
        "output": usage["output"],
        "cached": usage["cached"],
        "reasoning": usage["reasoning"],
        "estimated_cost_usd": usage["cost"],
        "pause_resume": paused,
        "final_report_isolated": True,
        "candidates": len(state["candidates"]),
        "internal_experiments": len(state["research_experiments"]),
        "export": str(export_path),
    }
    print(json.dumps(result), flush=True)
    return result


async def verify(cfg, destination):
    store = Store(destination)
    results = []
    for label, kind, stream, agentic in (
        ("chat-completions", "compatible", False, False),
        ("responses-json", "responses", False, False),
        ("responses-sse-agentic", "responses", True, True),
    ):
        data = cfg.model_dump(mode="json")
        data["name"] = f"Live fixed-fixture check {label}"
        data["providers"] = [data["providers"][0]]
        data["providers"][0]["kind"] = kind
        data["providers"][0]["parameters"] = (
            {"thinking": {"type": "disabled"}}
            if kind == "compatible"
            else {"reasoning_effort": "none", "stream": stream}
        )
        data.update(
            mode="agentic" if agentic else "stateless",
            islands=2 if agentic else 1,
            concurrency=2 if agentic else 1,
            generations=1,
        )
        results.append(await check(store, Config.model_validate(data), label, agentic))
    report = {
        "model": cfg.providers[0].model,
        "base_url": str(cfg.providers[0].base_url),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "runs": results,
        "requests": sum(item["requests"] for item in results),
        "tokens": sum(item["tokens"] for item in results),
        "estimated_cost_usd": sum(item["estimated_cost_usd"] for item in results),
        "cost_basis": "Configured peak rates. Actual provider billing may use off-peak rates.",
    }
    assert store.ledger()["used"] == report["tokens"]
    report_path = store.root / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "report": str(report_path),
                **{
                    key: report[key]
                    for key in ("requests", "tokens", "estimated_cost_usd")
                },
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="Explicitly enable billable model requests",
    )
    parser.add_argument("--config", type=Path, default=Path("examples/deepseek.yaml"))
    parser.add_argument("--env-file", type=Path, default=Path(".env.local"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".hv/live")
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    )
    args = parser.parse_args()
    cfg = load(args.config)
    load_keys(
        args.env_file,
        {provider.key_env for provider in cfg.providers if provider.key_env},
    )
    asyncio.run(verify(cfg, args.output))


if __name__ == "__main__":
    main()
