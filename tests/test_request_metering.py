import asyncio

import httpx
import pytest

from heurivision import scheduler
from heurivision.agent import MockAgent
from heurivision.budget import BudgetExceeded
from heurivision.config import Config, Provider
from heurivision.fixtures import fixture
from heurivision.provider import Compatible, Mock, auth, charge, normalize
from heurivision.responses import ResponseError
from heurivision.store import Store


def test_deepseek_usage_preserves_cache_subsets():
    raw = {
        "prompt_tokens": 100,
        "completion_tokens": 30,
        "total_tokens": 130,
        "prompt_cache_hit_tokens": 80,
        "prompt_cache_miss_tokens": 20,
        "completion_tokens_details": {"reasoning_tokens": 10},
    }
    usage = normalize(raw)
    assert usage == {
        "input": 100,
        "output": 30,
        "cached": 80,
        "reasoning": 10,
        "tokens": 130,
    }
    assert usage.raw == raw
    provider = Provider(
        input_per_million=0.3, cached_input_per_million=0.006, output_per_million=1.2
    )
    assert charge(provider, usage) == pytest.approx(
        (20 * 0.3 + 80 * 0.006 + 30 * 1.2) / 1_000_000
    )


def test_openai_auth_reads_codex_auth_file_and_prefers_environment(
    tmp_path, monkeypatch
):
    auth_file = tmp_path / "auth.json"
    auth_file.write_text('{"auth_mode":"apikey","OPENAI_API_KEY":"file-key"}')
    provider = Provider(
        kind="responses",
        base_url="https://fixture.invalid/v1",
        model="fixture",
        key_env="HV_CODEX_TEST_KEY",
        auth_file=str(auth_file),
        requires_openai_auth=True,
        wire_api="responses",
        input_per_million=0,
        output_per_million=0,
    )
    assert auth(provider)["Authorization"].endswith("file-key")
    monkeypatch.setenv("HV_CODEX_TEST_KEY", "environment-key")
    assert auth(provider)["Authorization"].endswith("environment-key")


def test_incomplete_chat_response_keeps_billable_usage(monkeypatch):
    def respond(request):
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "length", "message": {"content": None}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            },
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(respond), **kwargs),
    )
    provider = Provider(
        kind="compatible",
        base_url="http://fixture.invalid",
        model="fixture",
        input_per_million=0,
        output_per_million=0,
    )
    with pytest.raises(ResponseError) as caught:
        asyncio.run(Compatible().complete(provider, "fixture", 42))
    assert caught.value.usage["tokens"] == 10


def test_request_replay_and_growing_prompt_admission(tmp_path, monkeypatch):
    calls = 0

    class Counted:
        async def complete(self, provider, prompt, seed):
            nonlocal calls
            calls += 1
            return "fixture reply", normalize({"input_tokens": 2, "output_tokens": 1})

    monkeypatch.setitem(scheduler.providers, "counted", Counted)
    cfg = Config(
        providers=[
            {
                "kind": "counted",
                "base_url": "http://fixture.invalid",
                "model": "fixture",
                "input_per_million": 1,
                "output_per_million": 2,
                "max_tokens": 8,
            }
        ],
        limits={"worker": "subprocess"},
        islands=1,
        generations=1,
        budget={"tokens": 5000, "candidates": 1},
    )
    store = Store(tmp_path)
    run_id = store.create(cfg)
    with store.edit(run_id) as (state, _):
        state["status"] = "running"
    job, provider, _, prompt, *_ = scheduler.prepare(store, run_id, cfg, 0)

    async def scenario():
        first = await scheduler.complete_request(
            store, run_id, cfg, job, provider, prompt, "proposal"
        )
        replay = await scheduler.complete_request(
            store, run_id, cfg, job, provider, prompt, "proposal"
        )
        assert replay == first
        await scheduler.complete_request(
            store, run_id, cfg, job, provider, "short", "inner", 0
        )
        with pytest.raises(BudgetExceeded) as caught:
            await scheduler.complete_request(
                store, run_id, cfg, job, provider, "x" * 6000, "inner", 1
            )
        assert caught.value.reason == "tokens"

    asyncio.run(scenario())
    state = store.get(run_id)
    assert calls == 2
    assert state["usage"]["tokens"] == store.ledger()["used"] == 6
    assert state["usage"]["input"] == 4
    assert state["usage"]["output"] == 2
    assert state["usage"]["evaluations"] == 1
    assert len(state["usage"]["requests"]) == 2
    assert state["usage"]["requests"][0]["raw_usage"]["input_tokens"] == 2


def test_uncertain_request_does_not_dispatch_again(tmp_path, monkeypatch):
    cfg = Config(limits={"worker": "subprocess"}, islands=1)
    store = Store(tmp_path)
    run_id = store.create(cfg)
    with store.edit(run_id) as (state, _):
        state["status"] = "running"
    job, provider, _, prompt, *_ = scheduler.prepare(store, run_id, cfg, 0)
    calls = 0

    async def fail(*args):
        nonlocal calls
        calls += 1
        raise RuntimeError("unreported usage")

    monkeypatch.setattr(Mock, "complete", fail)

    async def scenario():
        with pytest.raises(RuntimeError):
            await scheduler.complete_request(
                store, run_id, cfg, job, provider, prompt, "proposal"
            )
        with pytest.raises(scheduler.UncertainRequest):
            await scheduler.complete_request(
                store, run_id, cfg, job, provider, prompt, "proposal"
            )

    asyncio.run(scenario())
    assert calls == 1
    assert store.ledger()["used"] == 12
    assert store.get(run_id)["usage"]["requests"][0]["status"] == "unknown"


def test_legacy_inner_checkpoint_settles_once(tmp_path):
    cfg = Config(
        limits={"worker": "subprocess"},
        islands=1,
        generations=1,
        research={"max_steps": 2},
    )
    store = Store(tmp_path)
    run_id = store.create(cfg)
    with store.edit(run_id) as (state, _):
        state["status"] = "running"
    job = scheduler.prepare(store, run_id, cfg, 0)[0]
    with store.edit(run_id) as (state, db):
        pending = state["pending"][job["id"]]
        pending.update(
            phase="inner",
            source=fixture(job["seed"]),
            usage=dict(normalize({"input_tokens": 8, "output_tokens": 4})),
        )
        scheduler.admit(
            state, db, cfg, state["islands"][0], 12, 0, job["id"], request_only=True
        )
        pending["tokens"] += 12
    store.control(run_id, "resume")
    asyncio.run(scheduler.run(store, run_id))
    state = store.get(run_id)
    assert state["status"] == "completed"
    assert state["usage"]["tokens"] == store.ledger()["used"] == 12
    assert state["usage"]["input"] == 8
    assert state["usage"]["output"] == 4
    assert len(state["candidates"]) == 1


def test_inner_loop_requires_explicit_submission(tmp_path, monkeypatch):
    class ContinuingSession:
        state = {}

        async def step(self, context, tools):
            return {"kind": "continue", "state": {}}

    monkeypatch.setattr(MockAgent, "restore", lambda *_: ContinuingSession())
    cfg = Config(
        limits={"worker": "subprocess"},
        islands=1,
        generations=1,
        research={"max_steps": 2},
    )
    store = Store(tmp_path)
    run_id = store.create(cfg)
    store.control(run_id, "start")
    asyncio.run(scheduler.run(store, run_id))
    state = store.get(run_id)
    assert state["status"] == "exhausted"
    assert state["reason"] == "research_steps"
    assert not state["candidates"]
    assert not state["pending"]
