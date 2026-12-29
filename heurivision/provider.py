import os
from importlib.metadata import entry_points
from typing import Protocol

import httpx

from .config import Provider
from .fixtures import fixture


def normalize(raw):
    inputs = raw.get("prompt_tokens", raw.get("input_tokens"))
    outputs = raw.get("completion_tokens", raw.get("output_tokens"))
    cached = (
        raw.get("prompt_tokens_details") or raw.get("input_tokens_details") or {}
    ).get("cached_tokens", 0)
    reasoning = (
        raw.get("completion_tokens_details") or raw.get("output_tokens_details") or {}
    ).get("reasoning_tokens", 0)
    if "cache_read_input_tokens" in raw or "cache_creation_input_tokens" in raw:
        cached = raw["cache_read_input_tokens"] + raw.get(
            "cache_creation_input_tokens", 0
        )
        inputs += cached
    total = raw.get("total_tokens") or inputs + outputs
    if (
        any(
            type(v) is not int or v < 0
            for v in (inputs, outputs, cached, reasoning, total)
        )
        or cached > inputs
        or reasoning > outputs
    ):
        raise ValueError("Invalid usage")
    return dict(
        input=inputs,
        output=outputs,
        cached=cached,
        reasoning=reasoning,
        tokens=max(total, inputs + outputs),
    )


def charge(p, usage):
    return (
        usage["input"] * (p.input_per_million or 0)
        + usage["output"] * (p.output_per_million or 0)
    ) / 1000000


class Completion(Protocol):
    async def complete(
        self, p: Provider, prompt: str, seed: int
    ) -> tuple[str, dict]: ...


class Mock:
    async def complete(self, p, prompt, seed):
        return fixture(seed), normalize({"input_tokens": 8, "output_tokens": 4})


class Compatible:
    async def complete(self, p, prompt, seed):
        headers = {}
        if p.key_env:
            headers["Authorization"] = "Bearer " + os.environ[p.key_env]
        async with httpx.AsyncClient(trust_env=False, timeout=90) as client:
            res = await client.post(
                str(p.base_url).rstrip("/") + "/chat/completions",
                headers=headers,
                json=dict(
                    model=p.model,
                    messages=[dict(role="user", content=prompt)],
                    max_tokens=p.max_tokens,
                    **p.parameters,
                ),
            )
            res.raise_for_status()
            data = res.json()
        return data["choices"][0]["message"]["content"], normalize(data["usage"])


providers = {
    **{ep.name: ep.load() for ep in entry_points(group="heurivision.providers")},
    "mock": Mock,
    "compatible": Compatible,
}


def reservation(p, prompt):
    if p.kind == "mock":
        return dict(input=8, output=4, tokens=12)
    count = len(prompt.encode()) + 128
    return dict(input=count, output=p.max_tokens, tokens=count + p.max_tokens)
