"""Responses wire format. Only complete assistant text may reach the evaluator."""

import json


class ResponseError(ValueError):
    def __init__(self, reason, usage=None):
        super().__init__(reason)
        self.usage = usage


def request_body(p, prompt):
    if p.wire_api not in {None, "responses"}:
        raise ValueError("Responses Provider requires wire_api=responses")
    options = p.parameters.copy()
    effort = options.pop("reasoning_effort", None)
    stream = options.pop("stream", True)
    if effort:
        options["reasoning"] = {"effort": effort}
    return {
        "model": p.model,
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": prompt}]}
        ],
        "max_output_tokens": p.max_tokens,
        "store": False,
        "stream": stream,
        **options,
    }


async def events(response):
    event = {}
    data = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                payload = "\n".join(data)
                if payload != "[DONE]":
                    yield json.loads(payload)
            event = {}
            data = []
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif line.startswith("event:"):
            event["event"] = line[6:].strip()
    if data and data[0] != "[DONE]":
        yield json.loads("\n".join(data))


async def read_response(response):
    if "text/event-stream" not in response.headers.get("content-type", "").lower():
        return json.loads(await response.aread())
    parts = {}
    async for event in events(response):
        kind = event.get("type", event.get("event", ""))
        if kind == "response.output_text.delta":
            index = (event.get("output_index", 0), event.get("content_index", 0))
            parts.setdefault(index, []).append(event["delta"])
        elif kind == "response.completed":
            data = event["response"]
            if not data.get("output") and parts:
                data["output_text"] = "".join(
                    "".join(parts[key]) for key in sorted(parts)
                )
            return data
        elif kind in {
            "error",
            "response.failed",
            "response.incomplete",
            "response.cancelled",
        }:
            raise ResponseError(kind, (event.get("response") or {}).get("usage"))
    raise ResponseError("Interrupted stream")


def assistant_text(response):
    usage = response.get("usage")
    if response.get("status") != "completed" or response.get("error"):
        raise ResponseError("Unsuccessful response", usage)
    parts = []
    for item in response.get("output", []):
        if item.get("type") == "reasoning":
            continue
        if (
            item.get("type") != "message"
            or item.get("role") != "assistant"
            or item.get("status", "completed") != "completed"
        ):
            raise ResponseError("Unexpected output item", usage)
        if item.get("phase") == "commentary":
            continue
        for part in item["content"]:
            if part.get("type") != "output_text":
                raise ResponseError("Unexpected content", usage)
            parts.append(part["text"])
    text = "".join(parts) if response.get("output") else response.get("output_text", "")
    if not text.strip():
        raise ResponseError("Empty response", usage)
    return text
