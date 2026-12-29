import asyncio
import sys
import time
import uuid

from .agent import MockAgent, Tools, runtimes
from .benchmark import registry
from .budget import admit, settle
from .config import Config
from .evaluator import evaluate
from .evolution import advance, insert, reached, select
from .provider import charge, providers, reservation
from .store import digest, elapsed, transition


def build_agent(cfg, index):
    provider = cfg.providers[index % len(cfg.providers)]
    if provider.kind == "mock" and cfg.agent == "builtin":
        return MockAgent()
    return runtimes()[cfg.agent]()


def prepare(store, id, cfg, index, agent=None):
    with store.edit(id) as (s, db):
        slot = s["islands"][index]
        if (
            s["status"] != "running"
            or slot["generation"] != s["generation"]
            or slot["worker"]
        ):
            return
        generation = slot["generation"] + 1
        seed = cfg.seed + (generation - 1) * cfg.islands + index
        p = cfg.providers[index % len(cfg.providers)]
        workspace = store.directory(s) / "sessions" / str(index)
        if cfg.mode == "stateless":
            workspace = workspace / str(generation)
        workspace.mkdir(parents=True, exist_ok=True)
        parents = select(s, cfg, index, seed)
        tools = Tools(workspace, parents)
        agent = agent or build_agent(cfg, index)
        task = (
            registry()[cfg.benchmark]().description
            + " "
            + cfg.goal
            + f" Objectives: {cfg.objectives}"
        )
        prompt = agent.prompt(task, slot["history"], tools, seed)
        estimate = reservation(p, prompt)
        cost = charge(p, estimate)
        if not admit(s, db, cfg, slot, estimate["tokens"], cost):
            return
        cid = uuid.uuid4().hex[:12]
        slot["worker"] = cid
        job = dict(
            id=cid,
            experiment=id,
            generation=generation,
            island=index,
            parents=[c["id"] for c in parents],
            seed=seed,
            tokens=estimate["tokens"],
            cost=cost,
        )
        s["pending"][cid] = job
        s["logs"].append(f"Island {index} dispatched {cid}")
        return (
            job,
            p,
            agent,
            prompt,
            workspace,
            store.directory(s),
            cfg.budget.seconds - elapsed(s),
        )


async def attempt(store, id, cfg, prepared):
    job, p, agent, prompt, workspace, directory, remaining = prepared
    cid = job["id"]
    actual = None
    error = None
    started = time.monotonic()
    try:
        async with asyncio.timeout(max(0, remaining)):
            reply, actual = await providers[p.kind]().complete(p, prompt, job["seed"])
            source = agent.extract(reply)
            if len(source.encode()) > cfg.limits.source_bytes:
                raise ValueError("Oversized proposal")
            (workspace / "proposal.py").write_text(source)
            metrics, raw = await evaluate(cfg, source, job["seed"])
            artifact = cid + ".json"
            (directory / artifact).write_bytes(raw)
    except asyncio.CancelledError:
        error = "Cancelled"
    except Exception as exc:
        error = type(exc).__name__
    with store.edit(id) as (s, db):
        slot = s["islands"][job["island"]]
        slot["worker"] = None
        s["pending"].pop(cid)
        if actual is not None:
            job["cost"] = settle(s, db, slot, job, actual, p)
            job["tokens"] = actual["tokens"]
        if error:
            if cfg.mode == "agentic" and actual is not None:
                slot["history"].append(
                    dict(id=cid, error=error, generation=job["generation"])
                )
            s["logs"].append(f"{cid} failed: {error}")
            if s["status"] == "running":
                if elapsed(s) >= cfg.budget.seconds:
                    transition(s, "exhausted", "seconds")
                elif actual is None or error in {
                    "OSError",
                    "FileNotFoundError",
                    "PermissionError",
                }:
                    transition(s, "failed", error)
                else:
                    slot["generation"] += 1
                    advance(s, cfg)
            return
        if s["status"] == "cancelled":
            return
        event = dict(
            id=cid,
            metrics=metrics,
            parents=job["parents"],
            generation=job["generation"],
        )
        trajectory = slot["history"] + [event]
        if cfg.mode == "agentic":
            slot["history"] = trajectory
        slot["generation"] += 1
        record = dict(
            **job,
            source=source,
            sha256=digest(source.encode()),
            artifact=artifact,
            artifact_sha256=digest(raw),
            metrics=metrics,
            trajectory=trajectory,
            usage=actual,
            seconds=time.monotonic() - started,
            dependencies=cfg.limits.image
            if cfg.limits.worker == "docker"
            else sys.version,
            logs=["Development evaluation passed"],
            prompt=prompt,
            cumulative_tokens=s["usage"]["tokens"]
            - sum(item["tokens"] for item in s["pending"].values()),
        )
        s["candidates"][cid] = record
        insert(s, cfg, slot["id"], cid)
        advance(s, cfg)
        s["logs"].append(f"Registered {cid} on island {slot['id']}")
        if s["status"] == "running" and not s["pending"] and reached(s, cfg):
            transition(s, "completed", "target")


async def run(store, id):
    state = store.get(id)
    cfg = Config.model_validate(state["config"])
    with store.lock(id):
        with store.edit(id) as (s, _):
            if s["status"] != "queued":
                return
            if s["pending"]:
                s["logs"].append("Interrupted reservations retained at upper bound")
                for slot in s["islands"]:
                    slot["worker"] = None
                s["pending"].clear()
            transition(s, "running")
        try:
            agents = (
                {i: build_agent(cfg, i) for i in range(cfg.islands)}
                if cfg.mode == "agentic"
                else {}
            )
            while True:
                state = store.get(id)
                if state["status"] != "running":
                    return
                if state["generation"] >= cfg.generations or reached(state, cfg):
                    with store.edit(id) as (s, _):
                        if s["status"] == "running":
                            transition(
                                s,
                                "completed",
                                "target" if reached(s, cfg) else "generations",
                            )
                    return
                async with asyncio.TaskGroup() as group:
                    tasks = []
                    for index in range(cfg.islands):
                        prepared = prepare(store, id, cfg, index, agents.get(index))
                        if prepared:
                            tasks.append(
                                group.create_task(attempt(store, id, cfg, prepared))
                            )
                            if len(tasks) == cfg.concurrency:
                                break
                    while tasks:
                        _, tasks = await asyncio.wait(tasks, timeout=0.1)
                        if tasks and store.get(id)["status"] == "cancelled":
                            for task in tasks:
                                task.cancel()
                            break
        except BaseException as exc:
            with store.edit(id) as (s, _):
                if s["status"] == "running":
                    transition(s, "failed", type(exc).__name__)
            raise


async def reevaluate(store, id, cid, split):
    with store.edit(id) as (s, _):
        cfg = Config.model_validate(s["config"])
        candidate = s["candidates"][cid]
        if digest(candidate["source"].encode()) != candidate["sha256"]:
            raise ValueError("Digest mismatch")
        if (
            split not in {"dev", "test"}
            or s["pending"]
            or s["status"] in {"queued", "running"}
        ):
            raise ValueError("Wait for pending work to finish")
        if split == "test" and s["status"] not in {
            "completed",
            "exhausted",
            "cancelled",
        }:
            raise ValueError("Final evaluation requires a closed run")
        if s["usage"]["evaluations"] >= cfg.budget.evaluations:
            raise ValueError("Evaluation budget exhausted")
        s["usage"]["evaluations"] += 1
    metrics, _ = await evaluate(cfg, candidate["source"], candidate["seed"], split)
    report = dict(id=cid, split=split, metrics=metrics)
    with store.edit(id) as (s, _):
        s["reports"].append(report)
    return report
