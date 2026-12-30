import json
import os
from importlib.metadata import entry_points
from pathlib import Path
from typing import Protocol

import httpx

from .config import Provider
from .fixtures import fixture
from .responses import ResponseError, assistant_text, read_response, request_body


class TokenUsage(dict):
    """Canonical counters with the original vendor usage available for auditing."""

    def __init__(self, values, raw):
        super().__init__(values)
        self.raw = raw


def normalize(raw):
    inputs = raw.get("prompt_tokens", raw.get("input_tokens"))
    outputs = raw.get("completion_tokens", raw.get("output_tokens"))
    cached = (
        raw.get("prompt_tokens_details") or raw.get("input_tokens_details") or {}
    ).get("cached_tokens", raw.get("prompt_cache_hit_tokens", 0))
    reasoning = (
        raw.get("completion_tokens_details") or raw.get("output_tokens_details") or {}
    ).get("reasoning_tokens", raw.get("reasoning_tokens", 0))
    if type(inputs) is not int or type(outputs) is not int:
        raise ValueError("Missing token counts")
    if "cache_read_input_tokens" in raw or "cache_creation_input_tokens" in raw:
        cached = raw.get("cache_read_input_tokens", 0)
        inputs += cached + raw.get("cache_creation_input_tokens", 0)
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
    return TokenUsage(
        dict(
            input=inputs,
            output=outputs,
            cached=cached,
            reasoning=reasoning,
            tokens=max(total, inputs + outputs),
        ),
        raw,
    )


def charge(p, usage):
    rate = p.input_per_million or 0
    cached_rate = (
        p.cached_input_per_million if p.cached_input_per_million is not None else rate
    )
    # Reserve at the highest possible input rate until actual usage is known.
    if "cached" not in usage:
        rate = max(rate, cached_rate)
    cached = usage.get("cached", 0)
    return (
        (usage["input"] - cached) * rate
        + cached * cached_rate
        + usage["output"] * (p.output_per_million or 0)
    ) / 1000000


class Completion(Protocol):
    async def complete(
        self, p: Provider, prompt: str, seed: int
    ) -> tuple[str, dict]: ...


class Mock:
    async def complete(self, p, prompt, seed):
        return fixture(seed), normalize({"input_tokens": 8, "output_tokens": 4})


def auth(p):
    key = os.environ.get(p.key_env) if p.key_env else None
    if not key and p.auth_file:
        try:
            data = json.loads(Path(p.auth_file).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            if p.requires_openai_auth:
                raise ValueError(
                    "OpenAI credential file is unavailable or invalid"
                ) from exc
            data = {}
        key = data.get("OPENAI_API_KEY") if isinstance(data, dict) else None
    if p.requires_openai_auth and not key:
        raise ValueError("OpenAI authentication credential is unavailable")
    return {"Authorization": "Bearer " + key} if key else {}


class Responses:
    async def complete(self, p, prompt, seed):
        url = str(p.base_url).rstrip("/") + "/responses"
        async with httpx.AsyncClient(trust_env=False, timeout=90) as client:
            async with client.stream(
                "POST",
                url,
                headers={
                    **auth(p),
                    "Accept": "application/json",
                    "User-Agent": "HeuriVision/0.1",
                },
                json=request_body(p, prompt),
            ) as response:
                response.raise_for_status()
                try:
                    data = await read_response(response)
                except ResponseError as exc:
                    if exc.usage is not None:
                        try:
                            exc.usage = normalize(exc.usage)
                        except ValueError:
                            exc.usage = None
                    raise
        try:
            usage = normalize(data["usage"])
        except (KeyError, ValueError) as exc:
            raise ValueError("Responses API returned invalid usage") from exc
        try:
            text = assistant_text(data)
        except ResponseError as exc:
            exc.usage = usage
            raise
        return text, usage


class Compatible:
    async def complete(self, p, prompt, seed):
        async with httpx.AsyncClient(trust_env=False, timeout=90) as client:
            res = await client.post(
                str(p.base_url).rstrip("/") + "/chat/completions",
                headers=auth(p),
                json=dict(
                    model=p.model,
                    messages=[dict(role="user", content=prompt)],
                    max_tokens=p.max_tokens,
                    **p.parameters,
                ),
            )
            res.raise_for_status()
            data = res.json()
        usage = normalize(data["usage"])
        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content")
        if choice.get("finish_reason", "stop") != "stop":
            raise ResponseError("Incomplete Chat Completions response", usage)
        if not isinstance(text, str) or not text.strip():
            raise ResponseError("Missing assistant text", usage)
        return text, usage


providers = {
    **{ep.name: ep.load() for ep in entry_points(group="heurivision.providers")},
    "mock": Mock,
    "responses": Responses,
    "compatible": Compatible,
}


def reservation(p, prompt):
    if p.kind == "mock":
        return dict(input=8, output=4, tokens=12)
    count = len(prompt.encode()) + 128
    return dict(input=count, output=p.max_tokens, tokens=count + p.max_tokens)
