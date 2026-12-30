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

Agentic mode constructs one instance per island and restores context from the checkpoint and workspace on resume. With research.max_steps greater than one, the adapter can request metered Provider turns, call enabled tools, inspect tool results and submit an updated candidate. Every tool action is checked against the configured Tool Registry. Stateless mode constructs an instance and workspace per generation and uses one proposal request. Pause checkpoints at an inner step boundary, stop cancels active work and resume reconstructs the session.

The default runtime uses a JSON action envelope for persistent turns. Return {"kind":"tool","tool":"dev_evaluate","arguments":{"source":"..."}} to invoke a configured tool, then use a later turn to respond to its result. Return {"kind":"submit","source":"..."} to finish the inner loop. The Provider request callback is supplied by the scheduler and accounts for every turn. The built-in mock adapter runs deterministic development evaluation and memory tools without external services.

Every outer iteration supplies its current task, proposal and memory to the persistent session. The built-in runtime preserves an awaiting-response marker so recovery can consume a checkpointed reply once. Tool actions and observations are checkpointed at boundaries. Invalid tool arguments return an error observation. Budget exhaustion ends the loop with a saved exhaustion reason. A loop must explicitly submit before selection evaluation. Source extraction normalizes the final line ending, including source returned by development tools.

Adapter code runs on the trusted host. Do not execute model text or expose arbitrary file access through tools. For a full OpenHands integration, isolate the coding workspace, meter every model turn through the budget manager and expose only the candidate submission interface. No OpenHands dependency is required by the built-in adapter.
