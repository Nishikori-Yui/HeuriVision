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
    model: str = ""
    parameters: dict = {}
    max_tokens: PositiveInt = 2048
    input_per_million: NonNegativeFloat | None = None
    output_per_million: NonNegativeFloat | None = None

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
        if self.parameters.keys() - {
            "temperature",
            "top_p",
            "seed",
            "reasoning_effort",
            "frequency_penalty",
            "presence_penalty",
        }:
            raise ValueError("Unsupported model parameter")
        return self


class Budget(Schema):
    tokens: PositiveInt = 100000
    agent_tokens: PositiveInt = 50000
    cost: NonNegativeFloat = 1
    seconds: PositiveFloat = 600
    evaluations: PositiveInt = 100
    candidates: PositiveInt = 100


class Limits(Schema):
    worker: Literal["docker", "subprocess"] = "docker"
    seconds: PositiveFloat = 10
    memory_mb: PositiveInt = 256
    cpus: PositiveInt = 1
    source_bytes: PositiveInt = 65536
    output_bytes: PositiveInt = 1048576
    image: str = Field(
        "heurivision-worker:local", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9./:@_-]*$"
    )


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
        if self.limits.worker == "subprocess" and (
            any(p.kind != "mock" for p in self.providers)
            or self.agent != "builtin"
            or self.benchmark != "synthetic"
        ):
            raise ValueError("Subprocess accepts built-in synthetic fixtures only")
        if self.targets.keys() - self.objectives.keys():
            raise ValueError("Targets require matching objectives")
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
