# Agent adapters

Implement the Runtime protocol in heurivision/agent.py. Install the package into the same environment and set agent to its entry point name. Custom adapters require Docker for candidate execution.

```toml
[project.entry-points."heurivision.agents"]
compact = "my_package.agent:Compact"
```

```python
from heurivision.agent import Builtin


class Compact(Builtin):
    def prompt(self, task, history, tools, seed):
        return super().prompt(task, history[-3:], tools, seed)
```

prompt receives the benchmark description, goal and objectives as task. The history contains development events for this island. tools.call("parents") exposes selected sources and scores. tools.call("last_source") reads the last proposal in this workspace. extract(reply) returns one Python module. Keep both methods local, deterministic and short. Model requests belong to the scheduler so admission can reserve usage. The built-in mock exercises the same tool boundary.

Agentic mode constructs one instance per island and restores context from the checkpoint and workspace on resume. Stateless mode constructs an instance and workspace per generation. Pause drains current calls, stop cancels them, and resume reconstructs instances. Persist essential state in the supplied session directory or derive it from history.

Adapter code runs on the trusted host. Do not execute model text or expose arbitrary file access through tools. For a full OpenHands integration, isolate the coding workspace, meter every model turn through the budget manager and expose only the candidate submission interface. No OpenHands dependency is required by the built-in adapter.
