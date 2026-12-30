import asyncio
import json
from pathlib import Path

import httpx
import pytest

from heurivision.config import load
from heurivision.fixtures import fixture
from scripts.verify_live import verify


def test_bounded_agent_acceptance_over_mock_http(tmp_path, monkeypatch):
    from heurivision.config import Config
    from scripts.verify_agent import acceptance_config
    from scripts.verify_agent import verify as verify_agent

    requests = []
    action_counts = {}

    def respond(request):
        body = json.loads(request.read())
        prompt = body["messages"][0]["content"]
        requests.append(body)
        if prompt.startswith("["):
            messages = json.loads(prompt)
            serialized = json.dumps(messages)
            import re

            seed = None
            for item in reversed(messages):
                content = item.get("content", "")
                marker = '{"task":'
                if marker not in content:
                    continue
                try:
                    context = json.loads(content[content.index(marker) :])
                except json.JSONDecodeError:
                    continue
                candidate = context.get("candidate")
                if isinstance(candidate, str) and candidate.startswith("# fixture "):
                    seed = int(candidate.splitlines()[0].split()[-1])
                    break
            if seed is None:
                seed = int(re.findall(r"# fixture (\d+)", serialized)[-1])
            source = fixture(seed)
            choices = [
                ("memory_search", {"query": "development"}),
                ("workspace_read", {"path": "acceptance.json"}),
                ("workspace_read", {"path": "retired.py"}),
                ("workspace_write", {"path": "draft.py", "text": source}),
                ("dev_evaluate", {"source": source}),
                ("experiment_results", {}),
                (
                    "record",
                    {
                        "kind": "finding",
                        "text": f"Seed {seed} development fixture passed",
                    },
                ),
                (
                    "artifact_store",
                    {"name": f"evidence-{seed}.txt", "text": "Synthetic acceptance"},
                ),
            ]
            turn = action_counts.get(seed, 0)
            action_counts[seed] = turn + 1
            if turn < len(choices):
                name, arguments = choices[turn]
                action = {"kind": "tool", "tool": name, "arguments": arguments}
            else:
                action = {"kind": "submit", "source": source}
            text = json.dumps(action)
        else:
            import re

            seed = int(re.findall(r'"seed": (\d+)', prompt)[-1])
            text = fixture(seed)
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": text}}],
                "usage": {
                    "prompt_tokens": 30,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 5},
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            },
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(respond), **kwargs),
    )
    monkeypatch.setenv("ACCEPTANCE_TEST_KEY", "synthetic-only-test-credential")
    cfg = acceptance_config(
        Config(
            providers=[
                {
                    "kind": "compatible",
                    "model": "fixture",
                    "base_url": "http://fixture.invalid",
                    "key_env": "ACCEPTANCE_TEST_KEY",
                    "input_per_million": 1,
                    "output_per_million": 2,
                }
            ]
        ),
        islands=1,
        generations=1,
    )
    cfg.limits.worker = "subprocess"
    report = asyncio.run(verify_agent(cfg, tmp_path, "Fixture rates", pause=False))
    assert report["requests"] == len(requests) == 1
    assert report["candidates"] == report["internal_experiments"] == 1
    assert report["usage"]["tokens"] == 40
    assert not report["pause_resume"]
    assert report["final_report_isolated"]


def test_authorized_model_check_uses_codex_endpoint_filter(monkeypatch):
    from heurivision.config import Provider
    from scripts.verify_agent import AuthorizationCheckError, verify_authorized_model

    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            200, json={"success": True, "data": [{"id": "gpt-6.1-sol"}]}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(respond), **kwargs),
    )
    monkeypatch.setenv("AUTH_LIST_TEST_KEY", "fixture-key")
    provider = Provider(
        kind="responses",
        base_url="https://fixture.invalid/v1",
        key_env="AUTH_LIST_TEST_KEY",
        model="gpt-6.1-sol",
        wire_api="responses",
        requires_openai_auth=True,
        input_per_million=0,
        output_per_million=0,
    )
    assert asyncio.run(verify_authorized_model(provider)) == "openai-response"
    assert requests[0].url.path == "/v1/models"
    assert dict(requests[0].url.params) == {
        "scope": "authorized",
        "kind": "text",
        "endpoint": "openai-response",
    }

    def unauthorized(request):
        return httpx.Response(401, json={"error": {"code": "invalid_key"}})

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            transport=httpx.MockTransport(unauthorized), **kwargs
        ),
    )
    with pytest.raises(AuthorizationCheckError, match="HTTP 401.*invalid_key"):
        asyncio.run(verify_authorized_model(provider))


def test_live_verification_driver_uses_mock_http(tmp_path, monkeypatch):
    requests = []

    def respond(request):
        body = json.loads(request.read())
        requests.append(request.url.path)
        is_chat = request.url.path == "/chat/completions"
        prompt = (
            body["messages"][0]["content"]
            if is_chat
            else body["input"][0]["content"][0]["text"]
        )
        if prompt.startswith("["):
            messages = json.loads(prompt)
            content = messages[0]["content"]
            context = json.loads(content[content.index('{"task":') :])
            source = context["candidate"].rstrip("\n")
            if len(messages) == 1:
                action = {
                    "kind": "tool",
                    "tool": "record",
                    "arguments": {
                        "kind": "finding",
                        "text": "Fixed fixture integration check",
                    },
                }
            elif len(messages) == 3:
                action = {
                    "kind": "tool",
                    "tool": "dev_evaluate",
                    "arguments": {"source": source},
                }
            else:
                action = {"kind": "submit", "source": source}
            text = json.dumps(action)
        else:
            context = json.loads(prompt[prompt.index('{"task":') :])
            text = fixture(context["seed"]).rstrip("\n")
        usage = {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "prompt_cache_hit_tokens": 3,
            "total_tokens": 15,
        }
        if is_chat:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": text}}
                    ],
                    "usage": usage,
                },
            )
        response = {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
            "usage": usage,
        }
        if body["stream"]:
            payload = json.dumps({"type": "response.completed", "response": response})
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"data: {payload}\n\n",
            )
        return httpx.Response(200, json=response)

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(respond), **kwargs),
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-key-for-live-test")
    cfg = load(Path(__file__).parents[1] / "examples" / "deepseek.yaml")
    asyncio.run(verify(cfg, tmp_path))
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["requests"] == len(requests) == 10
    assert report["tokens"] == 150
    assert report["runs"][-1]["pause_resume"] is True
    assert report["runs"][-1]["internal_experiments"] == 2
    assert all(item["final_report_isolated"] for item in report["runs"])
