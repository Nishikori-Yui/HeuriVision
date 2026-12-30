import json
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    model_validator,
)


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Provider(Schema):
    kind: str = Field("mock", min_length=1)
    base_url: HttpUrl | None = None
    key_env: str | None = Field(None, pattern=r"^[A-Z][A-Z0-9_]*$")
    auth_file: str | None = None
    model: str = ""
    wire_api: Literal["responses", "chat"] | None = None
    requires_openai_auth: bool = False
    parameters: dict = {}
    max_tokens: PositiveInt = 2048
    input_per_million: NonNegativeFloat | None = None
    output_per_million: NonNegativeFloat | None = None
    cached_input_per_million: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def validate_connection(self):
        if self.base_url and (
            self.base_url.username
            or self.base_url.password
            or self.base_url.query
            or self.base_url.fragment
        ):
            raise ValueError("Base URL must be credential-free")
        if self.kind != "mock":
            if not self.model or not self.base_url:
                raise ValueError("Specify a model and credential-free base URL")
            if None in (self.input_per_million, self.output_per_million):
                raise ValueError(
                    "Specify both rates, including zero for free endpoints"
                )
        if self.kind == "responses":
            if self.wire_api not in {None, "responses"}:
                raise ValueError("Responses Provider requires wire_api=responses")
            if self.requires_openai_auth and not (self.key_env or self.auth_file):
                raise ValueError("OpenAI authentication requires a credential source")
            allowed = {"temperature", "top_p", "reasoning_effort", "stream"}
            if self.parameters.keys() - allowed:
                raise ValueError("Unsupported Responses parameter")
            if type(self.parameters.get("stream", False)) is not bool:
                raise ValueError("stream must be a boolean")
            effort = self.parameters.get("reasoning_effort")
            if effort is not None and (
                not isinstance(effort, str) or not effort.strip()
            ):
                raise ValueError("reasoning_effort must be a nonempty string")
        elif self.kind == "compatible" and self.parameters.keys() - {
            "temperature",
            "top_p",
            "seed",
            "reasoning_effort",
            "frequency_penalty",
            "presence_penalty",
            "thinking",
        }:
            raise ValueError("Unsupported model parameter")
        elif self.wire_api is not None and not (
            self.kind == "compatible" and self.wire_api == "chat"
        ):
            raise ValueError("wire_api is only supported by compatible Providers")
        if "thinking" in self.parameters and self.parameters["thinking"] not in (
            {"type": "enabled"},
            {"type": "disabled"},
        ):
            raise ValueError("thinking must specify type enabled or disabled")
        return self


class BudgetScope(Schema):
    tokens: PositiveInt | None = None
    cost: NonNegativeFloat | None = None
    seconds: PositiveFloat | None = None
    evaluations: PositiveInt | None = None
    internal_experiments: PositiveInt | None = None
    cpu_seconds: PositiveFloat | None = None
    gpu_seconds: PositiveFloat | None = None


class Budget(Schema):
    tokens: PositiveInt = 100000
    agent_tokens: PositiveInt = 50000
    cost: NonNegativeFloat = 1
    seconds: PositiveFloat = 600
    evaluations: PositiveInt = 100
    candidates: PositiveInt = 100
    internal_experiments: PositiveInt = 500
    cpu_seconds: PositiveFloat = 3600
    gpu_seconds: PositiveFloat | None = None
    scopes: dict[str, BudgetScope] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_scopes(self):
        if self.scopes.keys() - {"experiment", "island", "agent", "research_loop"}:
            raise ValueError("Unknown budget scope")
        return self


class Limits(Schema):
    worker: str = Field("docker", pattern=r"^[a-z][a-z0-9_-]*$")
    seconds: PositiveFloat = 10
    memory_mb: PositiveInt = 256
    cpus: PositiveInt = 1
    gpu_seconds: NonNegativeFloat = 0
    execution_id: str | None = Field(None, pattern=r"^hv-[a-f0-9-]+$")
    process_record: str | None = None
    source_bytes: PositiveInt = 65536
    output_bytes: PositiveInt = 1048576
    image: str = Field(
        "heurivision-worker:local", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9./:@_-]*$"
    )


class EvaluationStage(Schema):
    split: Literal["dev", "selection", "test"] = "dev"
    limits: Limits | None = None
    dataset: dict | None = None
    constraints: dict[str, float] | None = None


class EvaluationPlan(Schema):
    development: EvaluationStage = EvaluationStage(split="dev")
    selection: EvaluationStage = EvaluationStage(split="selection")
    final: EvaluationStage = EvaluationStage(split="test")

    @model_validator(mode="after")
    def isolated_splits(self):
        if (self.development.split, self.selection.split, self.final.split) != (
            "dev",
            "selection",
            "test",
        ):
            raise ValueError(
                "Evaluation stages require isolated dev, selection and test splits"
            )
        return self


class Research(Schema):
    max_steps: PositiveInt = 1
    memory_capacity: PositiveInt = Field(32, ge=2)
    context_chars: PositiveInt = Field(32000, ge=4000)
    memory_sharing: Literal["private", "migration", "shared"] = "private"
    tools: list[str] = Field(
        default_factory=lambda: [
            "parents",
            "last_source",
            "workspace_read",
            "workspace_write",
            "record",
            "memory_search",
            "dev_evaluate",
            "code_execute",
            "experiment_results",
            "artifact_store",
            "submit_candidate",
        ]
    )
    required_tools: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_tools(self):
        if len(self.tools) != len(set(self.tools)):
            raise ValueError("Research tools must be unique")
        if len(self.required_tools) != len(set(self.required_tools)):
            raise ValueError("Research required_tools must be unique")
        if set(self.required_tools) - set(self.tools):
            raise ValueError("Research required_tools must be enabled tools")
        return self


class Config(Schema):
    name: str = Field("Synthetic check", min_length=1, max_length=100)
    benchmark: str = "synthetic"
    dataset: dict = {}
    goal: str = ""
    agent: str = "builtin"
    providers: list[Provider] = Field(
        default_factory=lambda: [Provider()], min_length=1
    )
    mode: Literal["agentic", "stateless"] = "agentic"
    research: Research = Research()
    evaluation: EvaluationPlan = EvaluationPlan()
    islands: PositiveInt = 2
    population: PositiveInt = 3
    generations: PositiveInt = 4
    concurrency: PositiveInt = 2
    migration_interval: int = Field(2, ge=0)
    crossover: bool = True
    objectives: dict[str, Literal["max", "min"]] = Field(
        default={"score": "max", "source_bytes": "min"}, min_length=1
    )
    targets: dict[str, float] = {}
    constraints: dict[str, float] = {}
    seed: int = 42
    budget: Budget = Budget()
    limits: Limits = Limits()
    storage: str = Field("artifacts", pattern=r"^[a-zA-Z0-9_-]+$")

    @model_validator(mode="after")
    def check(self):
        workers = [
            stage.limits.worker if stage.limits else self.limits.worker
            for stage in (
                self.evaluation.development,
                self.evaluation.selection,
                self.evaluation.final,
            )
        ]
        if "subprocess" in workers and (
            self.agent not in {"builtin", "fixed"} or self.benchmark != "synthetic"
        ):
            raise ValueError("Subprocess accepts built-in synthetic fixtures only")
        if self.targets.keys() - self.objectives.keys():
            raise ValueError("Targets require matching objectives")
        for stage in (
            self.evaluation.development,
            self.evaluation.selection,
            self.evaluation.final,
        ):
            limits = stage.limits or self.limits
            if limits.execution_id or limits.process_record:
                raise ValueError(
                    "Worker execution identifiers are managed by the scheduler"
                )
            if limits.worker in {"subprocess", "docker"} and limits.gpu_seconds:
                raise ValueError(
                    "Local workers are CPU-only and require gpu_seconds zero"
                )
        return self


def load(path: Path):
    data = yaml.safe_load(path.read_text()) or {}
    for key, value in os.environ.items():
        if key.startswith("HV__"):
            *parts, last = key[4:].lower().split("__")
            node = data
            for part in parts:
                node = (
                    node[int(part)]
                    if isinstance(node, list)
                    else node.setdefault(part, {})
                )
            node[last] = yaml.safe_load(value)
    return Config.model_validate(json.loads(json.dumps(data, allow_nan=False)))
