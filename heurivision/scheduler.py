import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

from .agent import (
    MockAgent,
    ResearchMemory,
    Tools,
    install_tool_plugins,
    merge_memory,
    runtimes,
)
from .benchmark import registry
from .budget import (
    BudgetExceeded,
    admit,
    clock_start,
    clock_stop,
    overrun,
    remaining_time,
    settle,
)
from .config import Config
from .evaluation_jobs import execute as execute_evaluation
from .evaluation_jobs import recover as recover_evaluations
from .evaluator import evaluate
from .evolution import advance, insert, reached, select
from .provider import charge, providers, reservation
from .store import digest, elapsed, transition


async def evaluate_stage(
    store,
    id,
    cfg,
    source,
    seed,
    stage,
    *,
    internal=False,
    island=None,
    loop_id=None,
    evaluation_id=None,
    counted=False,
):
    return await execute_evaluation(
        store,
        id,
        cfg,
        source,
        seed,
        stage,
        evaluate,
        internal=internal,
        island=island,
        loop_id=loop_id,
        evaluation_id=evaluation_id,
        counted=counted,
    )


def build_agent(cfg, index):
    provider = cfg.providers[index % len(cfg.providers)]
    if provider.kind == "mock" and cfg.agent == "builtin":
        return MockAgent()
    return runtimes()[cfg.agent]()


class UncertainRequest(RuntimeError):
    """A dispatched request without a saved response cannot be replayed safely."""


async def complete_request(store, run_id, cfg, job, provider, prompt, phase, turn=0):
    key = f"{phase}:{turn}"
    with store.edit(run_id) as (state, db):
        pending = state["pending"][job["id"]]
        cache = pending.setdefault("request_cache", {})
        previous = cache.get(key)
        if previous:
            job.update(pending)
            if previous["status"] == "completed":
                return previous["reply"], previous["usage"]
            raise UncertainRequest("Inspect the saved request before retrying")
        estimate = reservation(provider, prompt)
        if phase != "proposal":
            cost = charge(provider, estimate)
            admit(
                state,
                db,
                cfg,
                state["islands"][job["island"]],
                estimate["tokens"],
                cost,
                job["id"],
                request_only=True,
            )
            pending["tokens"] += estimate["tokens"]
            pending["cost"] += cost
        event = {
            "id": uuid.uuid4().hex[:16],
            "candidate_id": job["id"],
            "island": job["island"],
            "generation": job["generation"],
            "phase": phase,
            "turn": turn,
            "provider": provider.kind,
            "model": provider.model,
            "started_at": time.time(),
            "reserved_tokens": estimate["tokens"],
            "status": "in_flight",
        }
        state["usage"]["requests"].append(event)
        pending.setdefault("usage_events", []).append(event["id"])
        cache[key] = {"id": event["id"], "status": "in_flight"}
        job.update(pending)

    def finish(usage, reply=None, error=None):
        with store.edit(run_id) as (state, db):
            pending = state["pending"][job["id"]]
            saved = pending["request_cache"][key]
            record = next(
                item for item in state["usage"]["requests"] if item["id"] == saved["id"]
            )
            record["elapsed_seconds"] = max(0, time.time() - record["started_at"])
            status = (
                "unknown" if usage is None else ("failed" if error else "completed")
            )
            record["status"] = saved["status"] = status
            if usage is not None:
                aggregate = dict(pending.get("settled_usage", {}))
                for field in ("input", "output", "cached", "reasoning", "tokens"):
                    aggregate[field] = aggregate.get(field, 0) + usage[field]
                settle(
                    state,
                    db,
                    state["islands"][job["island"]],
                    pending,
                    aggregate,
                    provider,
                )
                pending["usage"] = aggregate
                saved["usage"] = record["usage"] = dict(usage)
                record["raw_usage"] = getattr(usage, "raw", dict(usage))
                record["cost"] = charge(provider, usage)
                reason = overrun(state, cfg, job["island"], job["id"])
                if reason and state["status"] == "running":
                    transition(state, "exhausted", reason)
            if error:
                record["error"] = type(error).__name__
                if isinstance(error, ValueError):
                    record["detail"] = str(error)[:500]
            else:
                saved["reply"] = reply
            job.update(pending)

    try:
        reply, usage = await providers[provider.kind]().complete(
            provider, prompt, job["seed"]
        )
    except BaseException as exc:
        finish(getattr(exc, "usage", None), error=exc)
        raise
    finish(usage, reply)
    return reply, usage


def prepare(store, id, cfg, index, agent=None):
    with store.edit(id) as (s, db):
        slot = s["islands"][index]
        if (
            s["status"] != "running"
            or slot["generation"] != s["generation"]
            or slot["worker"]
        ):
            return
        existing = next(
            (j for j in s["pending"].values() if j["island"] == index), None
        )
        outer_candidate_id = existing.get("id") if existing else None
        generation = existing["generation"] if existing else slot["generation"] + 1
        seed = cfg.seed + (generation - 1) * cfg.islands + index
        p = cfg.providers[index % len(cfg.providers)]
        workspace = store.directory(s) / "sessions" / str(index)
        if cfg.mode == "stateless":
            workspace = workspace / str(generation)
        workspace.mkdir(parents=True, exist_ok=True)
        parents = select(s, cfg, index, seed)
        tools = Tools(workspace, parents)
        if cfg.mode == "agentic" and cfg.research.memory_sharing == "shared":
            slot["memory"] = merge_memory(
                [item.get("memory", []) for item in s["islands"]],
                cfg.research.memory_capacity,
            )
        memory = ResearchMemory(
            slot.get("memory", []) if cfg.mode == "agentic" else [],
            cfg.research.memory_capacity,
        )
        tools.memory = memory
        tools.registry.enabled = set(cfg.research.tools)
        tools.registry.register(
            "record",
            lambda args: (
                memory.add(
                    args["kind"], args["text"], candidate_id=args.get("candidate_id")
                )
                or {"recorded": True}
            ),
            "Persist a structured research hypothesis, result, failure, finding, direction or candidate.",
        )
        tools.registry.register(
            "memory_search",
            lambda args: memory.search(args.get("query", ""), args.get("limit", 5)),
            "Search compact structured research memory.",
        )
        tools.registry.register(
            "submit_candidate",
            lambda args: {"source": args["source"]},
            "Submit source code as the island's proposed candidate.",
        )
        tools.registry.register(
            "experiment_results",
            lambda args: [
                item
                for item in store.get(id).get("research_experiments", {}).values()
                if item.get("island") == index
            ][-args.get("limit", 10) :],
            "Read prior internal experiment results and findings.",
        )

        def save_artifact(args):
            name = args["name"]
            if Path(name).name != name:
                raise ValueError("Artifact name must be a single file name")
            if len(args["text"].encode()) > cfg.limits.output_bytes:
                raise ValueError("Artifact size limit exceeded")
            artifact_id = args.get("_call_id") or uuid.uuid4().hex[:16]
            artifact_dir = store.directory(s) / "research-artifacts" / artifact_id
            artifact_dir.mkdir(parents=True, exist_ok=True)
            path = artifact_dir / name
            path.write_text(args["text"])
            result = {
                "id": artifact_id,
                "name": name,
                "path": str(path.relative_to(store.directory(s))),
                "sha256": digest(args["text"].encode()),
                "island": index,
                "candidate_id": outer_candidate_id,
            }
            with store.edit(id) as (state, _):
                state.setdefault("research_artifacts", {})[artifact_id] = result
            return result

        tools.registry.register(
            "artifact_store",
            save_artifact,
            "Store a text artifact in the experiment research directory.",
        )
        install_tool_plugins(tools)

        async def development_evaluate(args):
            source = agent.extract(args["source"])
            call_id = args.get("_call_id")
            existing_experiment = next(
                (
                    item
                    for item in store.get(id).get("research_experiments", {}).values()
                    if call_id and item.get("call_id") == call_id
                ),
                None,
            )
            if existing_experiment and existing_experiment["status"] == "completed":
                return {
                    "id": existing_experiment["id"],
                    "metrics": existing_experiment["metrics"],
                }
            experiment_id = (existing_experiment or {}).get("id") or uuid.uuid4().hex[
                :12
            ]
            stage = cfg.evaluation.development
            experiment_dir = store.directory(store.get(id)) / "research" / experiment_id
            experiment_dir.mkdir(parents=True, exist_ok=True)
            source_path = experiment_dir / "candidate.py"
            source_path.write_text(source)
            with store.edit(id) as (state, _):
                state.setdefault("research_experiments", {})[experiment_id] = {
                    "id": experiment_id,
                    "call_id": call_id,
                    "outer_candidate_id": outer_candidate_id,
                    "candidate_id": outer_candidate_id,
                    "parent_ids": [candidate["id"] for candidate in parents],
                    "island": index,
                    "generation": generation,
                    "seed": seed,
                    "evaluation_id": experiment_id,
                    "split": stage.split,
                    "source": str(source_path.relative_to(store.directory(state))),
                    "source_sha256": digest(source.encode()),
                    "parameters": p.model_dump(mode="json"),
                    "environment": {
                        "worker": (stage.limits or cfg.limits).worker,
                        "python": sys.version,
                    },
                    "started_at": time.time(),
                    "research_memory": list(memory.entries),
                    "status": "running",
                }
            try:
                metrics, artifact = await evaluate_stage(
                    store,
                    id,
                    cfg,
                    source,
                    seed,
                    stage,
                    internal=True,
                    island=index,
                    loop_id=outer_candidate_id,
                    evaluation_id=experiment_id,
                )
            except BaseException as exc:
                with store.edit(id) as (state, _):
                    state["research_experiments"][experiment_id].update(
                        status="cancelled"
                        if isinstance(exc, asyncio.CancelledError)
                        else "failed",
                        error=type(exc).__name__,
                    )
                memory.add("failure", f"{experiment_id}: {type(exc).__name__}")
                raise
            artifact_name = "output.json"
            artifact_path = experiment_dir / artifact_name
            artifact_path.write_bytes(artifact)
            with store.edit(id) as (state, _):
                state["research_experiments"][experiment_id].update(
                    status="completed",
                    metrics=metrics,
                    completed_at=time.time(),
                    cpu_seconds=metrics.get("cpu_seconds"),
                    artifact=str(artifact_path.relative_to(store.directory(state))),
                    artifact_sha256=digest(artifact),
                )
            memory.add(
                "experiment",
                json.dumps({"id": experiment_id, "metrics": metrics}, sort_keys=True),
                candidate_id=outer_candidate_id,
            )
            return {"id": experiment_id, "metrics": metrics}

        tools.registry.register(
            "dev_evaluate",
            development_evaluate,
            "Evaluate a source program on the development split.",
        )
        tools.registry.register(
            "code_execute",
            development_evaluate,
            "Execute and score candidate source in the configured development worker.",
        )
        agent = agent or build_agent(cfg, index)
        task = (
            registry()[cfg.benchmark]().description
            + " "
            + cfg.goal
            + f" Objectives: {cfg.objectives}"
        )
        if existing:
            job = existing
            if job.get("usage") and "settled_usage" not in job:
                if job["phase"] == "evaluation":
                    job["settled_usage"] = dict(job["usage"])
                else:
                    settle(s, db, slot, job, job["usage"], p)
            prompt = job["prompt"]
        else:
            prompt = agent.prompt(task, slot["history"], tools, seed)
            estimate = reservation(p, prompt)
            cid = uuid.uuid4().hex[:12]
            cost = charge(p, estimate)
            if not admit(s, db, cfg, slot, estimate["tokens"], cost, cid):
                return
            job = dict(
                id=cid,
                experiment=id,
                generation=generation,
                island=index,
                parents=[c["id"] for c in parents],
                seed=seed,
                tokens=estimate["tokens"],
                cost=cost,
                phase="proposal",
                prompt=prompt,
                session=slot.get("session", {}),
            )
            s["pending"][cid] = job
            outer_candidate_id = cid
            s["logs"].append(f"Island {index} dispatched {cid}")
        slot["worker"] = job["id"]
        clock_start(s, index, job["id"])
        remaining, job["deadline_reason"] = remaining_time(s, cfg, index, job["id"])
        return (
            job,
            p,
            agent,
            prompt,
            workspace,
            store.directory(s),
            remaining,
            tools,
        )


async def attempt(store, id, cfg, prepared):
    job, p, agent, prompt, workspace, directory, remaining, tools = prepared
    memory = tools.memory
    cid = job["id"]
    actual = job.get("usage")
    error = None
    budget_reason = None
    session = None
    started = time.monotonic()
    deadline = asyncio.timeout(max(0, remaining))
    try:
        async with deadline:
            if job["phase"] in {"proposal", "inner"}:
                if job["phase"] == "proposal":
                    reply, actual = await complete_request(
                        store, id, cfg, job, p, prompt, "proposal"
                    )
                    source = agent.extract(reply)
                    if len(source.encode()) > cfg.limits.source_bytes:
                        raise ValueError("Oversized proposal")
                else:
                    source = job["source"]
                try:
                    aggregate = dict(job.get("usage") or actual or {})
                except Exception as exc:
                    actual = getattr(exc, "usage", None)
                    raise
                aggregate = aggregate or None
                if cfg.mode == "agentic" and cfg.research.max_steps > 1:
                    session = agent.restore(job.get("session", {}))
                    if job["phase"] == "inner" and hasattr(session, "resume"):
                        await session.resume()
                    with store.edit(id) as (state, _):
                        pending = state["pending"].get(cid)
                        if pending is None:
                            return
                        pending.update(
                            phase="inner",
                            source=source,
                            usage=aggregate,
                        )

                    async def complete(turn_prompt):
                        nonlocal aggregate, actual
                        call_count = job.setdefault("inner_requests", 0)
                        if call_count >= cfg.research.max_steps - 1:
                            raise BudgetExceeded(
                                "Agent request budget exhausted", "research_steps"
                            )
                        with store.edit(id) as (state, _):
                            pending = state["pending"][cid]
                            pending["session"] = getattr(session, "state", {})
                            pending["inner_requests"] = call_count
                        text, usage = await complete_request(
                            store, id, cfg, job, p, turn_prompt, "inner", call_count
                        )
                        job["inner_requests"] = call_count + 1
                        aggregate = dict(job["usage"])
                        actual = aggregate
                        return text

                    direct_calls = 0

                    async def dispatch_tool(name, arguments):
                        nonlocal direct_calls
                        public_arguments = {
                            key: value
                            for key, value in arguments.items()
                            if key != "_call_id"
                        }
                        call_id = arguments.get("_call_id")
                        direct = call_id is None
                        if direct:
                            position = (
                                f"{cid}:{job.get('inner_steps', 0)}:{direct_calls}"
                            )
                            call_id = digest(position.encode())[:16]
                            direct_calls += 1
                        action = {
                            "tool": name,
                            "arguments": dict(arguments),
                            "call_id": call_id,
                            "direct": direct,
                        }
                        with store.edit(id) as (state, _):
                            pending = state["pending"][cid]
                            saved = pending.setdefault("tool_results", {}).get(call_id)
                            if saved is not None:
                                if (
                                    saved["tool"] != name
                                    or saved.get("arguments", public_arguments)
                                    != public_arguments
                                ):
                                    raise ValueError(
                                        "Tool replay changed its arguments"
                                    )
                                pending.pop("waiting_tool", None)
                                pending["next_message"] = json.dumps(
                                    saved["value"], default=str
                                )
                                if (
                                    name == "submit_candidate"
                                    and "source" in saved["value"]
                                ):
                                    pending["submitted_source"] = saved["value"][
                                        "source"
                                    ]
                                return saved["value"]
                            pending.update(
                                phase="inner",
                                source=source,
                                session=getattr(session, "state", {}),
                                waiting_tool=action,
                                usage=aggregate,
                                inner_requests=job.get("inner_requests", 0),
                            )
                            state["islands"][job["island"]]["session"] = pending[
                                "session"
                            ]
                        args = {**arguments, "_call_id": call_id}
                        try:
                            value = await tools.registry.execute(name, args)
                        except (ValueError, KeyError, TypeError, OSError) as exc:
                            if isinstance(exc, BudgetExceeded):
                                raise
                            value = {
                                "error": type(exc).__name__,
                                "tool": name,
                                "message": "Check the tool argument schema and development source, then retry.",
                            }
                        with store.edit(id) as (state, _):
                            pending = state["pending"][cid]
                            pending.setdefault("tool_results", {})[call_id] = {
                                "tool": name,
                                "arguments": public_arguments,
                                "value": value,
                            }
                            pending.pop("waiting_tool", None)
                            pending["next_message"] = json.dumps(value, default=str)
                            state["islands"][job["island"]]["memory"] = list(
                                memory.entries
                            )
                            if not direct:
                                pending["inner_steps"] = job.get("inner_steps", 0) + 1
                            if name == "submit_candidate" and "source" in value:
                                pending["submitted_source"] = value["source"]
                        return value

                    def missing_required_tools():
                        current = store.get(id)["pending"].get(cid, job)
                        completed = {
                            item["tool"]
                            for item in current.get("tool_results", {}).values()
                            if "error" not in item.get("value", {})
                        }
                        return sorted(set(cfg.research.required_tools) - completed)

                    tools.registry.dispatcher = dispatch_tool

                    async def invoke_tool(action):
                        if action.get("state") is not None and hasattr(
                            session, "state"
                        ):
                            session.state = action["state"]
                        arguments = dict(action.get("arguments") or {})
                        call = json.dumps(
                            [
                                cid,
                                job.get("inner_requests", 0),
                                action["tool"],
                                arguments,
                            ],
                            sort_keys=True,
                            default=str,
                        )
                        arguments["_call_id"] = (
                            action.get("call_id") or digest(call.encode())[:16]
                        )
                        value = await dispatch_tool(action["tool"], arguments)
                        return json.dumps(value, default=str)

                    submitted = job.get("submitted_source") is not None
                    if submitted:
                        source = job["submitted_source"]
                    if job.get("waiting_tool") and not job["waiting_tool"].get(
                        "direct"
                    ):
                        last_message = await invoke_tool(job["waiting_tool"]) or ""
                        if job["waiting_tool"][
                            "tool"
                        ] == "submit_candidate" and "source" in json.loads(
                            last_message
                        ):
                            source = json.loads(last_message)["source"]
                            submitted = True
                        job["waiting_tool"] = None
                        job["next_message"] = last_message
                    else:
                        last_message = job.get("next_message", "")

                    for step in range(
                        job.get("inner_steps", 0), cfg.research.max_steps
                    ):
                        if submitted:
                            break
                        if store.get(id)["status"] != "running":
                            break
                        direct_calls = 0
                        if hasattr(session, "state"):
                            session.state = json.loads(json.dumps(session.state))
                        result = await session.step(
                            {
                                "task": prompt,
                                "proposal": source,
                                "memory": memory.entries,
                                "complete": complete,
                                "message": last_message,
                                "loop_id": cid,
                                "context_chars": cfg.research.context_chars,
                                "missing_required_tools": missing_required_tools(),
                            },
                            tools.registry,
                        )
                        action = result.get("kind")
                        if action == "tool":
                            tool_name = result["tool"]
                            tool_result = await invoke_tool(result)
                            if tool_result is None:
                                return
                            if (
                                tool_name == "submit_candidate"
                                and "source" in json.loads(tool_result)
                            ):
                                missing = missing_required_tools()
                                if missing:
                                    result = {
                                        "kind": "continue",
                                        "message": (
                                            "Submission is blocked until these required tools "
                                            "complete successfully: "
                                            + ", ".join(missing)
                                        ),
                                        "state": getattr(session, "state", {}),
                                    }
                                    action = "continue"
                                else:
                                    source = json.loads(tool_result)["source"]
                                    submitted = True
                                    break
                            result = {
                                "kind": "continue",
                                "message": tool_result,
                                "state": getattr(session, "state", {}),
                            }
                            action = "continue"
                        if action == "submit":
                            if "submit_candidate" not in {
                                item["name"] for item in tools.registry.describe()
                            }:
                                raise ValueError(
                                    "Candidate submission tool is disabled"
                                )
                            missing = missing_required_tools()
                            if missing:
                                result = {
                                    "kind": "continue",
                                    "message": (
                                        "Submission is blocked until these required tools "
                                        "complete successfully: " + ", ".join(missing)
                                    ),
                                    "state": getattr(session, "state", {}),
                                }
                                action = "continue"
                            else:
                                source = result.get("source", source)
                                submitted = True
                                break
                        if action != "continue":
                            raise ValueError("Invalid Agent session action")
                        with store.edit(id) as (state, _):
                            pending = state["pending"].get(cid)
                            if pending is None:
                                return
                            pending["session"] = result.get(
                                "state", getattr(session, "state", {})
                            )
                            pending["usage"] = aggregate
                            pending["inner_requests"] = job.get("inner_requests", 0)
                            pending["inner_steps"] = job["inner_steps"] = step + 1
                            pending["next_message"] = str(result.get("message", ""))
                            state["islands"][job["island"]]["session"] = pending[
                                "session"
                            ]
                            state["islands"][job["island"]]["memory"] = memory.entries
                        if result.get("message"):
                            last_message = str(result["message"])
                    loop_status = store.get(id)["status"]
                    if loop_status == "cancelled":
                        raise asyncio.CancelledError
                    if loop_status == "paused":
                        if hasattr(session, "pause"):
                            await session.pause()
                        with store.edit(id) as (state, _):
                            pending = state["pending"].get(cid)
                            if pending is not None:
                                pending.update(
                                    phase="inner",
                                    source=source,
                                    session=getattr(session, "state", {}),
                                    usage=aggregate,
                                    inner_requests=job.get("inner_requests", 0),
                                    next_message=last_message,
                                    submitted_source=source if submitted else None,
                                )
                                state["islands"][job["island"]]["session"] = pending[
                                    "session"
                                ]
                                state["islands"][job["island"]]["memory"] = (
                                    memory.entries
                                )
                                state["islands"][job["island"]]["worker"] = None
                                clock_stop(state, job["island"], cid)
                        return
                    if not submitted:
                        raise BudgetExceeded(
                            "Agent loop ended without candidate submission",
                            "research_steps",
                        )
                    source = agent.extract(source)
                    if len(source.encode()) > cfg.limits.source_bytes:
                        raise ValueError("Oversized proposal")
                    with store.edit(id) as (state, _):
                        pending = state["pending"].get(cid)
                        if pending is None:
                            return
                        pending.update(
                            session=getattr(
                                session, "state", pending.get("session", {})
                            ),
                            usage=aggregate,
                            submitted_source=source,
                        )
                        state["islands"][job["island"]]["session"] = pending["session"]
                        state["islands"][job["island"]]["memory"] = memory.entries
                with store.edit(id) as (state, db):
                    pending = state["pending"].get(cid)
                    if not pending:
                        return
                    job = pending
                    actual = aggregate
                    if actual is not None:
                        job["cost"] = settle(
                            state, db, state["islands"][job["island"]], job, actual, p
                        )
                        job["tokens"] = actual["tokens"]
                        job["usage"] = actual
                    job.update(phase="evaluation", source=source)
                (workspace / "proposal.py").write_text(source)
            else:
                source = job["source"]
            stage = cfg.evaluation.selection
            selection_limits = stage.limits or cfg.limits
            metrics, raw = await evaluate_stage(
                store,
                id,
                cfg,
                source,
                job["seed"],
                stage,
                island=job["island"],
                loop_id=cid,
                evaluation_id=cid + "-selection",
                counted=True,
            )
            artifact = cid + ".json"
            (directory / artifact).write_bytes(raw)
    except asyncio.CancelledError:
        error = "Cancelled"
        if session is not None and hasattr(session, "terminate"):
            await session.terminate()
    except Exception as exc:
        error = type(exc).__name__
        budget_reason = getattr(exc, "reason", None)
        if isinstance(exc, TimeoutError) and deadline.expired():
            budget_reason = job.get("deadline_reason", "seconds")
    with store.edit(id) as (s, db):
        clock_stop(s, job["island"], cid)
        slot = s["islands"][job["island"]]
        slot["worker"] = None
        if error == "Cancelled" and s["status"] != "cancelled":
            slot["worker"] = None
            return
        if s["status"] != "cancelled" and (
            error == "UncertainRequest"
            or (
                error
                and any(
                    item["status"] in {"unknown", "in_flight"}
                    for item in job.get("request_cache", {}).values()
                )
            )
        ):
            if s["status"] == "running":
                transition(
                    s,
                    "exhausted" if budget_reason else "failed",
                    budget_reason or error,
                )
            return
        s["pending"].pop(cid, None)
        if error:
            s.setdefault("stopped_jobs", {})[cid] = job
            if session is not None:
                slot["session"] = getattr(session, "state", {})
            slot["memory"] = list(memory.entries)
        if (
            actual is not None
            and "request_cache" not in job
            and job.get("phase") in {"proposal", "inner"}
        ):
            job["cost"] = settle(s, db, slot, job, actual, p)
            job["tokens"] = actual["tokens"]
        if error:
            if cfg.mode == "agentic" and actual is not None:
                slot["history"].append(
                    dict(id=cid, error=error, generation=job["generation"])
                )
            s["logs"].append(f"{cid} failed: {error}")
            if s["status"] == "running":
                if budget_reason:
                    transition(s, "exhausted", budget_reason)
                elif elapsed(s) >= cfg.budget.seconds:
                    transition(s, "exhausted", "seconds")
                elif (
                    actual is None
                    or any(
                        item["status"] != "completed"
                        for item in job.get("request_cache", {}).values()
                    )
                    or error
                    in {
                        "OSError",
                        "FileNotFoundError",
                        "PermissionError",
                        "UncertainRequest",
                    }
                ):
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
            **{
                k: v
                for k, v in job.items()
                if k not in {"phase", "source", "usage", "prompt", "tool_results"}
            },
            source=source,
            sha256=digest(source.encode()),
            artifact=artifact,
            artifact_sha256=digest(raw),
            metrics=metrics,
            trajectory=trajectory,
            usage=actual,
            seconds=time.monotonic() - started,
            dependencies=selection_limits.image
            if selection_limits.worker == "docker"
            else sys.version,
            logs=["Selection evaluation passed"],
            prompt=prompt,
            tool_results=job.get("tool_results", {}),
            cumulative_tokens=s["usage"]["tokens"]
            - sum(item["tokens"] for item in s["pending"].values()),
        )
        s["candidates"][cid] = record
        if cfg.mode == "agentic":
            slot["memory"] = memory.entries
        slot["session"] = job.get("session", slot.get("session", {}))
        if cfg.mode == "agentic":
            memory.add("candidate", f"Registered {cid}", candidate_id=cid)
        record["research_memory"] = memory.entries
        record["provider"] = p.model_dump(mode="json")
        record["environment"] = {
            "worker": selection_limits.worker,
            "image": selection_limits.image,
            "python": sys.version,
        }
        insert(s, cfg, slot["id"], cid)
        advance(s, cfg)
        s["logs"].append(f"Registered {cid} on island {slot['id']}")
        if s["status"] == "running" and not s["pending"] and reached(s, cfg):
            transition(s, "completed", "target")


async def run(store, id):
    state = store.get(id)
    cfg = Config.model_validate(state["config"])
    with store.lock(id):
        await recover_evaluations(store, id)
        with store.edit(id) as (s, _):
            if s["status"] != "queued":
                return
            if s["pending"]:
                s["logs"].append("Recovering checkpointed island work")
                for slot in s["islands"]:
                    slot["worker"] = None
                for job in s["pending"].values():
                    clock_stop(s, job["island"], job["id"])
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
    with store.lock(id):
        await recover_evaluations(store, id)
        return await _reevaluate(store, id, cid, split)


async def _reevaluate(store, id, cid, split):
    with store.edit(id) as (s, _):
        cfg = Config.model_validate(s["config"])
        candidate = s["candidates"][cid]
        if digest(candidate["source"].encode()) != candidate["sha256"]:
            raise ValueError("Digest mismatch")
        if (
            split not in {"dev", "test", "selection"}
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
    stage = {
        "dev": cfg.evaluation.development,
        "selection": cfg.evaluation.selection,
        "test": cfg.evaluation.final,
    }[split]
    metrics, _ = await evaluate_stage(
        store, id, cfg, candidate["source"], candidate["seed"], stage
    )
    report = dict(id=cid, split=split, metrics=metrics)
    with store.edit(id) as (s, _):
        s["reports"].append(report)
    return report
