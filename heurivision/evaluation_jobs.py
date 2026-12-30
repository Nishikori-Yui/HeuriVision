"""Durable evaluation dispatch, resource settlement and replay."""

import asyncio
import hashlib
import json
import os
import time
import uuid

from .budget import BudgetExceeded, adjust, check_scopes, overrun, remaining_time
from .evaluator import cleanup
from .store import digest, transition


async def execute(
    store,
    run_id,
    cfg,
    source,
    seed,
    stage,
    evaluator,
    *,
    internal=False,
    island=None,
    loop_id=None,
    evaluation_id=None,
    counted=False,
):
    evaluation_id = evaluation_id or uuid.uuid4().hex
    limits = stage.limits or cfg.limits
    with store.edit(run_id) as (state, _):
        jobs = state.setdefault("evaluation_jobs", {})
        previous = jobs.get(evaluation_id)
        fingerprint = digest(
            json.dumps(
                {
                    "source": source,
                    "seed": seed,
                    "split": stage.split,
                    "dataset": cfg.dataset if stage.dataset is None else stage.dataset,
                    "limits": limits.model_dump(mode="json"),
                    "constraints": cfg.constraints
                    if stage.constraints is None
                    else stage.constraints,
                },
                sort_keys=True,
            ).encode()
        )
        if previous and previous["fingerprint"] != fingerprint:
            raise ValueError("Evaluation identity changed")
        if previous and previous["status"] == "running":
            raise ValueError("Evaluation is already running")
        if previous and previous["status"] == "completed":
            path = store.directory(state) / previous["artifact"]
            artifact = path.read_bytes()
            if digest(artifact) != previous["artifact_sha256"]:
                raise ValueError("Evaluation artifact digest mismatch")
            return previous["metrics"], artifact
        left, reason = remaining_time(state, cfg, island, loop_id)
        if left <= 0:
            raise BudgetExceeded("Evaluation wall-clock budget exhausted", reason)
        effective = min(limits.seconds, left)
        cpu_hold = effective * limits.cpus
        gpu_hold = limits.gpu_seconds
        changes = {
            "cpu_seconds": cpu_hold,
            "gpu_seconds": gpu_hold,
            "internal_experiments": int(internal),
            "evaluations": int(not internal and not counted),
        }
        usage = state["usage"]
        for field, limit in (
            ("internal_experiments", cfg.budget.internal_experiments),
            ("evaluations", cfg.budget.evaluations),
            ("cpu_seconds", cfg.budget.cpu_seconds),
            ("gpu_seconds", cfg.budget.gpu_seconds),
        ):
            reserved = (
                usage.get(field.replace("_seconds", "_reserved"), 0)
                if field.endswith("_seconds")
                else 0
            )
            if (
                limit is not None
                and usage.get(field, 0) + reserved + changes[field] > limit
            ):
                raise BudgetExceeded(f"{field} budget exhausted", field)
        check_scopes(state, cfg, island, loop_id, changes)
        adjust(
            state,
            island,
            loop_id,
            {
                "cpu_reserved": cpu_hold,
                "gpu_reserved": gpu_hold,
                "internal_experiments": int(internal),
                "evaluations": int(not internal and not counted),
            },
        )
        attempt = len((previous or {}).get("attempts", [])) + 1
        worker_name = (
            "hv-"
            + hashlib.sha256(
                f"{run_id}:{evaluation_id}:{attempt}".encode()
            ).hexdigest()[:24]
        )
        directory = store.directory(state) / "evaluations" / evaluation_id
        directory.mkdir(parents=True, exist_ok=True)
        process_record = directory / "process.json"
        job = {
            "id": evaluation_id,
            "fingerprint": fingerprint,
            "island": island,
            "loop_id": loop_id,
            "split": stage.split,
            "internal": internal,
            "status": "running",
            "started_at": time.time(),
            "cpu_reserved": cpu_hold,
            "gpu_reserved": gpu_hold,
            "worker": limits.worker,
            "worker_name": worker_name,
            "process_record": str(process_record),
            "attempts": (previous or {}).get("attempts", []),
        }
        jobs[evaluation_id] = job
    started = time.monotonic()
    metrics = None
    failure = None
    artifact = None
    try:
        configured = cfg.model_copy(
            update={
                "limits": limits.model_copy(
                    update={
                        "seconds": effective,
                        "execution_id": worker_name,
                        "process_record": str(process_record),
                    }
                ),
                "dataset": cfg.dataset if stage.dataset is None else stage.dataset,
                "constraints": cfg.constraints
                if stage.constraints is None
                else stage.constraints,
            }
        )
        async with asyncio.timeout(effective):
            metrics, artifact = await evaluator(configured, source, seed, stage.split)
        temporary = directory / "output.tmp"
        temporary.write_bytes(artifact)
        os.replace(temporary, directory / "output.json")
        return metrics, artifact
    except BaseException as exc:
        failure = exc
        if isinstance(exc, TimeoutError) and effective < limits.seconds:
            raise BudgetExceeded(
                "Evaluation wall-clock budget exhausted", reason
            ) from exc
        raise
    finally:
        cpu = (
            metrics.get("cpu_seconds", cpu_hold)
            if metrics
            else min(cpu_hold, max(0, time.monotonic() - started) * limits.cpus)
        )
        gpu = metrics.get("gpu_seconds", gpu_hold) if metrics else gpu_hold
        with store.edit(run_id) as (state, _):
            saved = state["evaluation_jobs"][evaluation_id]
            adjust(
                state,
                island,
                loop_id,
                {
                    "cpu_reserved": -cpu_hold,
                    "gpu_reserved": -gpu_hold,
                    "cpu_seconds": cpu,
                    "gpu_seconds": gpu,
                },
            )
            saved.update(cpu_reserved=0, gpu_reserved=0, completed_at=time.time())
            if failure is None and metrics is not None:
                saved.update(
                    status="completed",
                    metrics=metrics,
                    artifact=str(
                        (directory / "output.json").relative_to(store.directory(state))
                    ),
                    artifact_sha256=digest(artifact),
                )
            else:
                saved.update(
                    status="cancelled"
                    if isinstance(failure, asyncio.CancelledError)
                    else "failed",
                    error=type(failure).__name__,
                )
            saved["attempts"].append(
                {
                    "status": saved["status"],
                    "cpu_seconds": cpu,
                    "gpu_seconds": gpu,
                    "started_at": saved["started_at"],
                    "completed_at": saved["completed_at"],
                    "estimated": metrics is None,
                }
            )
            reason = overrun(state, cfg, island, loop_id)
            if reason and state["status"] == "running":
                transition(state, "exhausted", reason)


async def recover(store, run_id):
    """Clean orphan workers and conservatively charge interrupted reservations."""
    state = store.get(run_id)
    pending = [
        job
        for job in state.get("evaluation_jobs", {}).values()
        if job["status"] == "running"
    ]
    for job in pending:
        await cleanup(job["worker"], job["worker_name"], job.get("process_record"))
        with store.edit(run_id) as (state, _):
            saved = state["evaluation_jobs"][job["id"]]
            cpu = saved["cpu_reserved"]
            gpu = saved["gpu_reserved"]
            adjust(
                state,
                saved["island"],
                saved["loop_id"],
                {
                    "cpu_reserved": -cpu,
                    "gpu_reserved": -gpu,
                    "cpu_seconds": cpu,
                    "gpu_seconds": gpu,
                },
            )
            saved["attempts"].append(
                {
                    "status": "interrupted",
                    "cpu_seconds": cpu,
                    "gpu_seconds": gpu,
                    "estimated": True,
                    "started_at": saved["started_at"],
                    "completed_at": time.time(),
                }
            )
            saved.update(status="interrupted", cpu_reserved=0, gpu_reserved=0)
            state["logs"].append(f"Recovered interrupted evaluation {saved['id']}")
            for experiment in state.get("research_experiments", {}).values():
                if (
                    experiment.get("evaluation_id") == saved["id"]
                    and experiment["status"] == "running"
                ):
                    experiment["status"] = "interrupted"
    with store.edit(run_id) as (state, _):
        usage = state["usage"]
        # Legacy snapshots stored aggregate reservations without evaluation journals.
        if usage.get("cpu_reserved", 0) or usage.get("gpu_reserved", 0):
            for field in ("cpu", "gpu"):
                reserved = usage.get(field + "_reserved", 0)
                usage[field + "_seconds"] = usage.get(field + "_seconds", 0) + reserved
                usage[field + "_reserved"] = 0
            for group in usage.get("scopes", {}).values():
                for record in group.values():
                    for field in ("cpu", "gpu"):
                        record[field + "_seconds"] = record.get(
                            field + "_seconds", 0
                        ) + record.get(field + "_reserved", 0)
                        record[field + "_reserved"] = 0
            state["logs"].append(
                "Reconciled legacy evaluation reservations conservatively"
            )
