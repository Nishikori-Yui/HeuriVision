import inspect
import json
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class ToolSpec:
    name: str
    handler: Callable[[dict], Any]
    description: str
    parameters: dict


TOOL_ARGUMENTS = {
    "parents": ({}, []),
    "last_source": ({}, []),
    "workspace_read": ({"path": {"type": "string"}}, ["path"]),
    "workspace_write": (
        {"path": {"type": "string"}, "text": {"type": "string"}},
        ["path", "text"],
    ),
    "record": (
        {
            "kind": {
                "type": "string",
                "enum": [
                    "hypothesis",
                    "experiment",
                    "failure",
                    "finding",
                    "direction",
                    "candidate",
                ],
            },
            "text": {"type": "string"},
            "candidate_id": {"type": "string"},
        },
        ["kind", "text"],
    ),
    "memory_search": (
        {
            "query": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
        },
        [],
    ),
    "experiment_results": (
        {"limit": {"type": "integer", "minimum": 1, "maximum": 20}},
        [],
    ),
    "artifact_store": (
        {"name": {"type": "string"}, "text": {"type": "string"}},
        ["name", "text"],
    ),
    "dev_evaluate": ({"source": {"type": "string"}}, ["source"]),
    "code_execute": ({"source": {"type": "string"}}, ["source"]),
    "submit_candidate": ({"source": {"type": "string"}}, ["source"]),
}


class ToolRegistry:
    def __init__(self, enabled: set[str] | None = None):
        self.enabled = enabled
        self._tools: dict[str, ToolSpec] = {}
        self.dispatcher = None

    def register(
        self,
        name: str,
        handler: Callable[[dict], Any],
        description: str,
        parameters=None,
    ):
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        properties, required = TOOL_ARGUMENTS.get(name, ({}, []))
        schema = parameters or {
            "type": "object",
            "properties": properties,
            "required": required,
        }
        self._tools[name] = ToolSpec(name, handler, description, schema)

    def call(self, name: str, arguments: dict | None = None):
        if name not in self._tools or (
            self.enabled is not None and name not in self.enabled
        ):
            raise ValueError(f"Tool is unavailable: {name}")
        arguments = arguments or {}
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object")
        schema = self._tools[name].parameters
        if set(schema.get("required", [])) - arguments.keys():
            raise ValueError("Required tool arguments are missing")
        for key, spec in schema.get("properties", {}).items():
            if key not in arguments:
                continue
            value = arguments[key]
            valid_type = {
                "string": str,
                "integer": int,
                "object": dict,
                "array": list,
                "boolean": bool,
            }.get(spec.get("type"))
            if valid_type and type(value) is not valid_type:
                raise ValueError("Invalid tool argument type")
            if "enum" in spec and value not in spec["enum"]:
                raise ValueError("Invalid tool argument choice")
            if type(value) is int and not spec.get(
                "minimum", value
            ) <= value <= spec.get("maximum", value):
                raise ValueError("Tool argument is outside its allowed range")
        return self._tools[name].handler(arguments)

    async def acall(self, name: str, arguments: dict | None = None):
        if self.dispatcher is not None:
            return await self.dispatcher(name, arguments or {})
        return await self.execute(name, arguments)

    async def execute(self, name, arguments=None):
        result = self.call(name, arguments)
        return await result if inspect.isawaitable(result) else result

    def describe(self):
        return [
            {
                "name": item.name,
                "description": item.description,
                "parameters": item.parameters,
            }
            for item in self._tools.values()
            if self.enabled is None or item.name in self.enabled
        ]


class ResearchMemory:
    def __init__(self, entries: list[dict] | None = None, capacity: int = 32):
        self.entries = list(entries or [])
        self.capacity = capacity

    def add(self, kind: str, text: str, *, candidate_id: str | None = None):
        if kind not in {
            "hypothesis",
            "experiment",
            "failure",
            "finding",
            "direction",
            "candidate",
        }:
            raise ValueError("Unknown memory entry type")
        if not text.strip():
            raise ValueError("Memory text must not be empty")
        self.entries.append(
            {"kind": kind, "text": text[:4000], "candidate_id": candidate_id}
        )
        if len(self.entries) > self.capacity:
            compacted = self.entries[: -self.capacity + 1]
            summary = "\n".join(
                f"{entry['kind']}: {entry['text']}" for entry in compacted
            )
            recent = self.entries[-self.capacity + 1 :]
            self.entries[:] = [
                {"kind": "finding", "text": summary[-4000:], "candidate_id": None},
                *recent,
            ]

    def search(self, query: str, limit: int = 5):
        if not 1 <= limit <= 20:
            raise ValueError("Memory search limit must be between 1 and 20")
        terms = set(query.lower().split())
        ranked = sorted(
            self.entries,
            key=lambda item: sum(term in item["text"].lower() for term in terms),
            reverse=True,
        )
        return ranked[:limit]


def merge_memory(groups: list[list[dict]], capacity: int):
    merged = []
    seen = set()
    for group in groups:
        for entry in group:
            marker = (entry.get("kind"), entry.get("text"), entry.get("candidate_id"))
            if marker not in seen:
                seen.add(marker)
                merged.append(entry)
    return merged[-capacity:]


class Tools:
    def __init__(
        self, workspace: Path, parents: list, registry: ToolRegistry | None = None
    ):
        self.workspace = workspace
        self.parents = parents
        self.registry = registry or ToolRegistry()
        self.registry.register(
            "parents",
            lambda _: [
                {k: p[k] for k in ("source", "metrics", "id")} for p in self.parents
            ],
            "Read selected parent candidates.",
        )
        self.registry.register(
            "last_source",
            lambda _: self._last_source(),
            "Read the latest submitted source in this workspace.",
        )
        self.registry.register(
            "workspace_read",
            lambda args: self._read(args["path"]),
            "Read a file inside the island workspace.",
        )
        self.registry.register(
            "workspace_write",
            lambda args: self._write(args["path"], args["text"]),
            "Write a file inside the island workspace.",
        )

    def _path(self, name: str):
        path = (self.workspace / name).resolve()
        if (
            path != self.workspace.resolve()
            and self.workspace.resolve() not in path.parents
        ):
            raise ValueError("Workspace path escapes the island directory")
        return path

    def _read(self, name: str):
        path = self._path(name)
        if path.stat().st_size > 65536:
            raise ValueError("Workspace file is too large")
        return path.read_text()

    def _write(self, name: str, text: str):
        if len(text.encode()) > 65536:
            raise ValueError("Workspace file is too large")
        path = self._path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return {"path": name, "bytes": len(text.encode())}

    def _last_source(self):
        path = self._path("proposal.py")
        return self._read("proposal.py") if path.exists() else ""

    def call(self, name, arguments: dict | None = None):
        return self.registry.call(name, arguments)


class AgentSession(Protocol):
    async def step(self, context: dict, tools: ToolRegistry) -> dict: ...
    async def pause(self) -> None: ...
    async def resume(self) -> None: ...
    async def terminate(self) -> None: ...


class Runtime(Protocol):
    def prompt(self, task: str, history: list, tools: Tools, seed: int) -> str: ...
    def extract(self, reply: str) -> str: ...
    def restore(self, state: dict) -> AgentSession: ...


class BuiltinSession:
    def __init__(self, runtime, state=None):
        self.runtime = runtime
        self.state = dict(state or {})

    async def pause(self):
        self.state["lifecycle"] = "paused"

    async def resume(self):
        self.state["lifecycle"] = "active"

    async def terminate(self):
        self.state["lifecycle"] = "terminated"

    async def step(self, context, tools):
        messages = self.state.setdefault("messages", [])
        if not self.state.get("awaiting_response") and (
            len(messages) > 12
            or sum(len(item["content"]) for item in messages)
            > context.get("context_chars", 32000)
        ):
            keep = 2
            available = context.get("context_chars", 32000) - 5000
            retained = sum(len(item["content"]) for item in messages[-keep:])
            while (
                keep < min(10, len(messages))
                and retained + len(messages[-keep - 1]["content"]) <= available
            ):
                keep += 1
                retained += len(messages[-keep]["content"])
            dropped = messages[:-keep]
            prior = self.state.get("summary", "")
            compact = "\n".join(item.get("content", "") for item in dropped)
            self.state["summary"] = (prior + "\n" + compact)[-4000:]
            messages[:] = [
                {
                    "role": "system",
                    "content": "Earlier session summary\n" + self.state["summary"],
                },
                *messages[-keep:],
            ]
        new_loop = self.state.get("loop_id") != context.get("loop_id")
        if not self.state.get("awaiting_response") and (not messages or new_loop):
            self.state["loop_id"] = context.get("loop_id")
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Conduct one bounded research step. Return exactly one JSON object. "
                        'Use {"kind":"tool","tool":NAME,"arguments":{...}} '
                        'for an enabled tool, or {"kind":"submit","source":PYTHON_SOURCE} '
                        "to submit. Do not use markdown fences.\n"
                        + json.dumps(
                            {
                                "task": context["task"],
                                "candidate": context["proposal"],
                                "memory": context["memory"],
                                "summary": self.state.get("summary", ""),
                                "tools": tools.describe(),
                            }
                        )
                    ),
                }
            )
        elif not self.state.get("awaiting_response"):
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Continue the bounded research step. Latest observation follows.\n"
                        + str(context.get("message", "Continue."))
                        + "\nCurrent structured memory follows.\n"
                        + json.dumps(context.get("memory", []))
                        + "\nRequired tools still missing before submission.\n"
                        + json.dumps(context.get("missing_required_tools", []))
                        + "\nRe-read the task context below when choosing the next action.\n"
                        + context["task"]
                    ),
                }
            )
        self.state["awaiting_response"] = True
        reply = await context["complete"](json.dumps(messages))
        self.state["awaiting_response"] = False
        try:
            action = json.loads(reply)
        except json.JSONDecodeError:
            messages.append({"role": "assistant", "content": reply})
            return {
                "kind": "continue",
                "message": "Return one valid JSON tool or submit action.",
                "state": self.state,
            }
        if isinstance(action, dict) and "kind" not in action:
            if action.get("action") == "submit":
                action["kind"] = "submit"
            elif isinstance(action.get("tool"), str):
                action["kind"] = "tool"
        if not isinstance(action, dict) or action.get("kind") not in {"tool", "submit"}:
            messages.append({"role": "assistant", "content": reply})
            return {
                "kind": "continue",
                "message": "Use kind tool or submit in the JSON action.",
                "state": self.state,
            }
        valid = (
            isinstance(action.get("source"), str)
            if action["kind"] == "submit"
            else isinstance(action.get("tool"), str)
            and isinstance(action.get("arguments", {}), dict)
        )
        if not valid:
            messages.append({"role": "assistant", "content": reply})
            return {
                "kind": "continue",
                "message": "Submit requires string source. Tool requires string tool and object arguments.",
                "state": self.state,
            }
        messages.append({"role": "assistant", "content": reply})
        action["state"] = self.state
        return action


class Builtin:
    def prompt(self, task, history, tools, seed):
        enabled = {item["name"] for item in tools.registry.describe()}
        parents = tools.call("parents") if "parents" in enabled else []
        operation = ["initialize", "mutate", "cross over"][len(parents)]
        return (
            "Write a non-neural program. Return only Python defining predict(x). "
            "Use the supplied JSON task and development feedback.\n"
            + json.dumps(
                dict(
                    task=task,
                    operation=operation,
                    parents=parents,
                    history=history[-8:],
                    previous=tools.call("last_source")
                    if history and "last_source" in enabled
                    else None,
                    seed=seed,
                )
            )
        )

    def extract(self, reply):
        if reply.strip().startswith("```"):
            reply = "\n".join(reply.strip().splitlines()[1:-1])
        return reply.rstrip("\r\n") + "\n"

    def restore(self, state):
        return BuiltinSession(self, state)


class MockAgent(Builtin):
    def prompt(self, task, history, tools, seed):
        return "Fixture " + super().prompt(task, history, tools, seed)

    def restore(self, state):
        return PersistentMockSession(state)


class FixedSequenceSession:
    """Deterministic acceptance session that exercises the configured tool contract."""

    def __init__(self, state=None):
        self.state = dict(state or {})

    async def pause(self):
        self.state["lifecycle"] = "paused"

    async def resume(self):
        self.state["lifecycle"] = "active"

    async def terminate(self):
        self.state["lifecycle"] = "terminated"

    async def step(self, context, tools):
        step = self.state.get("step", 0)
        source = context["proposal"]
        seed = source.splitlines()[0].split()[-1]
        actions = [
            (
                "memory_search",
                {"query": f"earlier findings for seed {seed}", "limit": 20},
            ),
            ("workspace_read", {"path": "acceptance.json"}),
            ("workspace_read", {"path": "retired.py"}),
            ("workspace_write", {"path": "draft.py", "text": source}),
            ("dev_evaluate", {"source": source}),
            ("experiment_results", {"limit": 20}),
            (
                "record",
                {
                    "kind": "finding",
                    "text": f"Seed {seed} development result: {context.get('message', '')}",
                },
            ),
            (
                "artifact_store",
                {
                    "name": f"evidence-{seed}.txt",
                    "text": f"Synthetic acceptance evidence for seed {seed}. {context.get('message', '')}",
                },
            ),
        ]
        if step < len(actions):
            self.state["step"] = step + 1
            name, arguments = actions[step]
            return {
                "kind": "tool",
                "tool": name,
                "arguments": arguments,
                "state": self.state,
            }
        self.state["step"] = step + 1
        return {"kind": "submit", "source": source, "state": self.state}


class FixedSequenceAgent(Builtin):
    def restore(self, state):
        return FixedSequenceSession(state)


class PersistentMockSession:
    def __init__(self, state=None):
        self.state = dict(state or {})

    async def pause(self):
        self.state["lifecycle"] = "paused"

    async def resume(self):
        self.state["lifecycle"] = "active"

    async def terminate(self):
        self.state["lifecycle"] = "terminated"

    async def step(self, context, tools):
        step = self.state.get("step", 0) % 2
        if step == 0:
            await tools.acall(
                "record",
                {
                    "kind": "hypothesis",
                    "text": "Check the deterministic fixture baseline.",
                },
            )
            result = await tools.acall("dev_evaluate", {"source": context["proposal"]})
            self.state["step"] = 1
            return {
                "kind": "continue",
                "message": json.dumps(result, sort_keys=True),
                "state": self.state,
            }
        self.state["step"] = self.state.get("step", 0) + 1
        return {"kind": "submit", "source": context["proposal"], "state": self.state}


def install_tool_plugins(tools: Tools):
    for entry in entry_points(group="heurivision.tools"):
        entry.load()(tools)


def runtimes():
    return {
        **{p.name: p.load() for p in entry_points(group="heurivision.agents")},
        "builtin": Builtin,
        "mock": MockAgent,
        "fixed": FixedSequenceAgent,
    }
