import json
from importlib.metadata import entry_points
from pathlib import Path
from typing import Protocol


class Tools:
    def __init__(self, workspace: Path, parents: list):
        self.workspace = workspace
        self.parents = parents

    def call(self, name):
        if name == "parents":
            return [
                {k: p[k] for k in ("source", "metrics", "id")} for p in self.parents
            ]
        if name == "last_source":
            path = self.workspace / "proposal.py"
            return path.read_text() if path.exists() else ""
        raise ValueError("Unknown tool")


class Runtime(Protocol):
    def prompt(self, task: str, history: list, tools: Tools, seed: int) -> str: ...
    def extract(self, reply: str) -> str: ...


class Builtin:
    def prompt(self, task, history, tools, seed):
        parents = tools.call("parents")
        operation = ["initialize", "mutate", "cross over"][len(parents)]
        return (
            "Write a non-neural program. Return only Python defining predict(x). "
            "Use the supplied JSON task and development feedback.\n"
            + json.dumps(
                dict(
                    task=task,
                    operation=operation,
                    parents=parents,
                    history=history,
                    previous=tools.call("last_source") if history else None,
                    seed=seed,
                )
            )
        )

    def extract(self, reply):
        if reply.strip().startswith("```"):
            return "\n".join(reply.strip().splitlines()[1:-1]) + "\n"
        return reply


class MockAgent(Builtin):
    def prompt(self, task, history, tools, seed):
        return "Fixture " + super().prompt(task, history, tools, seed)


def runtimes():
    return {
        **{p.name: p.load() for p in entry_points(group="heurivision.agents")},
        "builtin": Builtin,
    }
