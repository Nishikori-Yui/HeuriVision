import asyncio
import io
import zipfile

import httpx
import pytest

from heurivision.config import Config, Provider
from heurivision.provider import Compatible, Mock
from heurivision.scheduler import reevaluate, run
from heurivision.store import Store


def test_http_contract(monkeypatch):
    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fixture"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "fixture"}}],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                },
            },
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(respond), **kw),
    )
    monkeypatch.setenv("HV_TEST_KEY", "fixture")
    p = Provider(
        kind="compatible",
        model="fixture",
        base_url="http://fixture.invalid/v1",
        key_env="HV_TEST_KEY",
        input_per_million=1,
        output_per_million=2,
    )
    reply, usage = asyncio.run(Compatible().complete(p, "fixture", 1))
    assert reply == "fixture" and usage["tokens"] == 10


@pytest.mark.parametrize("case", ["cost", "failure", "cancel"])
def test_stop_conditions(tmp_path, case, monkeypatch):
    db = Store(tmp_path)
    cfg = Config(
        limits={"worker": "subprocess"},
        providers=[{"kind": "mock", "input_per_million": 1}],
        budget={"cost": 0.000008},
    )
    id = db.create(cfg)
    db.control(id, "start")

    async def scenario():
        started = asyncio.Event()

        async def mock(self, *args):
            started.set()
            if case == "failure":
                raise RuntimeError("private error")
            await asyncio.Event().wait()

        if case != "cost":
            monkeypatch.setattr(Mock, "complete", mock)
        task = asyncio.create_task(run(db, id))
        if case == "cancel":
            await started.wait()
            db.control(id, "cancel")
        await asyncio.wait_for(task, 3)

    asyncio.run(scenario())
    state = db.get(id)
    assert bool(state["pending"]) == (case == "failure")
    assert state["usage"]["tokens"] == 12
    assert state["usage"]["cost"] == pytest.approx(0.000008)
    if case == "cost":
        assert state["reason"] == "cost"
    elif case == "failure":
        assert state["status"] == "failed"
        assert "private error" not in str(state)
    else:
        assert state["status"] == "cancelled"
        assert not state["candidates"]


def test_responses_stream_contract(monkeypatch):
    import json

    from heurivision.provider import Responses

    def respond(request):
        assert request.url.path == "/v1/responses"
        assert json.loads(request.read())["store"] is False
        delta = json.dumps(
            {
                "type": "response.output_text.delta",
                "delta": "def predict(x): return x\n",
            }
        )
        completed = json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "output": [],
                    "usage": {
                        "input_tokens": 9,
                        "output_tokens": 4,
                        "input_tokens_details": {"cached_tokens": 2},
                        "output_tokens_details": {"reasoning_tokens": 1},
                    },
                },
            }
        )
        stream = f"event: response.output_text.delta\ndata: {delta}\n\nevent: response.completed\ndata: {completed}\n\ndata: [DONE]\n\n"
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=stream
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(respond), **kw),
    )
    p = Provider(
        kind="responses",
        model="fixture",
        base_url="http://fixture.invalid/v1",
        input_per_million=0,
        output_per_million=0,
    )
    reply, usage = asyncio.run(Responses().complete(p, "return source", 2))
    assert reply == "def predict(x): return x\n"
    assert usage == {"input": 9, "output": 4, "cached": 2, "reasoning": 1, "tokens": 13}


def test_evaluation_checkpoint_does_not_call_provider(tmp_path, monkeypatch):
    import heurivision.scheduler as scheduler

    db = Store(tmp_path)
    cfg = Config(limits={"worker": "subprocess"}, islands=1, generations=1)
    run_id = db.create(cfg)
    with db.edit(run_id) as (state, _):
        state["status"] = "running"
    prepared = scheduler.prepare(db, run_id, cfg, 0)
    checkpoint = prepared[0]
    with db.edit(run_id) as (state, _):
        state["pending"][checkpoint["id"]].update(
            phase="evaluation", source="def predict(x): return x\n"
        )
    db.control(run_id, "resume")

    async def evaluate(*args):
        return {
            "score": 1.0,
            "source_bytes": 25,
            "elapsed_ms": 1.0,
        }, b"fixture artifact"

    async def unexpected(*args):
        raise AssertionError("checkpoint reran the provider")

    monkeypatch.setattr(scheduler, "evaluate", evaluate)
    monkeypatch.setattr(Mock, "complete", unexpected)
    asyncio.run(scheduler.run(db, run_id))
    state = db.get(run_id)
    assert state["status"] == "completed"
    assert checkpoint["id"] in state["candidates"]
    assert state["usage"]["tokens"] == 12


def test_persistent_inner_loop_and_memory(tmp_path):
    db = Store(tmp_path)
    cfg = Config(
        limits={"worker": "subprocess"},
        mode="agentic",
        islands=1,
        generations=1,
        research={"max_steps": 2},
    )
    run_id = db.create(cfg)
    db.control(run_id, "start")
    asyncio.run(run(db, run_id))
    state = db.get(run_id)
    assert state["status"] == "completed"
    assert state["usage"]["tokens"] == 12
    assert state["islands"][0]["session"]["step"] == 2
    assert state["islands"][0]["memory"][0]["kind"] == "hypothesis"
    assert state["usage"]["internal_experiments"] == 1
    assert state["usage"]["cpu_reserved"] == 0
    assert all(
        item.get("cpu_reserved", 0) == 0
        for group in state["usage"]["scopes"].values()
        for item in group.values()
    )
    assert state["usage"]["scopes"]["experiment"]["run"][
        "cpu_seconds"
    ] == pytest.approx(state["usage"]["cpu_seconds"])
    assert len(state["research_experiments"]) == 1
    assert next(iter(state["research_experiments"].values()))["status"] == "completed"
    candidate = next(iter(state["candidates"].values()))
    assert candidate["research_memory"][-1]["kind"] == "candidate"
    assert {item["tool"] for item in candidate["tool_results"].values()} == {
        "record",
        "dev_evaluate",
    }


def test_research_memory_compacts_and_tools_enforce_workspace(tmp_path):
    from heurivision.agent import ResearchMemory, Tools

    memory = ResearchMemory(capacity=2)
    memory.add("hypothesis", "first idea")
    memory.add("failure", "second idea")
    memory.add("finding", "third idea")
    assert len(memory.entries) == 2
    assert memory.entries[0]["kind"] == "finding"
    tools = Tools(tmp_path, [])
    with pytest.raises(ValueError, match="escapes"):
        tools.call("workspace_write", {"path": "../outside.txt", "text": "blocked"})


def test_multi_generation_inner_loops_and_final_report_isolation(tmp_path):
    db = Store(tmp_path)
    cfg = Config(
        limits={"worker": "subprocess"},
        mode="agentic",
        islands=1,
        generations=2,
        research={"max_steps": 2, "memory_sharing": "shared"},
    )
    run_id = db.create(cfg)
    db.control(run_id, "start")
    asyncio.run(run(db, run_id))
    state = db.get(run_id)
    assert state["status"] == "completed"
    assert state["usage"]["internal_experiments"] == 2
    assert len(state["research_experiments"]) == 2
    assert all(
        item["status"] == "completed" for item in state["research_experiments"].values()
    )
    candidate = next(iter(state["candidates"].values()))
    selection_metrics = candidate["metrics"]
    report = asyncio.run(reevaluate(db, run_id, candidate["id"], "test"))
    after = db.get(run_id)
    assert report["split"] == "test"
    assert after["candidates"][candidate["id"]]["metrics"] == selection_metrics
    assert all(
        item["split"] != "test" for item in after["research_experiments"].values()
    )
    from io import BytesIO
    from zipfile import ZipFile

    with ZipFile(BytesIO(db.export(run_id))) as archive:
        assert any(name.endswith("/candidate.py") for name in archive.namelist())
        assert any("experiment.json" in name for name in archive.namelist())
    with zipfile.ZipFile(io.BytesIO(db.export(run_id))) as archive:
        entries = archive.namelist()
        assert any(
            name.endswith("/candidate.py") and name.startswith("research/")
            for name in entries
        )
        assert any(
            name.endswith("/output.json") and name.startswith("research/")
            for name in entries
        )


def test_research_loop_budget_reserves_before_dispatch(tmp_path):
    db = Store(tmp_path)
    cfg = Config(
        limits={"worker": "subprocess"},
        islands=1,
        generations=1,
        research={"max_steps": 2},
        budget={"scopes": {"research_loop": {"tokens": 10}}},
    )
    run_id = db.create(cfg)
    db.control(run_id, "start")
    asyncio.run(run(db, run_id))
    state = db.get(run_id)
    assert state["status"] == "exhausted"
    assert state["reason"] == "research_loop_tokens"
    assert not state["pending"]
    assert state["usage"]["internal_experiments"] == 0


def test_builtin_runtime_uses_multiple_metered_provider_turns(tmp_path, monkeypatch):
    import json

    from heurivision import scheduler
    from heurivision.fixtures import fixture
    from heurivision.provider import normalize

    class ScriptedProvider:
        calls = 0

        async def complete(self, provider, prompt, seed):
            type(self).calls += 1
            if type(self).calls == 1:
                output = fixture(seed)
            elif type(self).calls == 2:
                output = json.dumps(
                    {
                        "kind": "tool",
                        "tool": "dev_evaluate",
                        "arguments": {"source": fixture(seed)},
                    }
                )
            else:
                output = json.dumps({"kind": "submit", "source": fixture(seed)})
            return output, normalize({"input_tokens": 1, "output_tokens": 1})

    monkeypatch.setitem(scheduler.providers, "scripted", ScriptedProvider)

    async def synthetic_evaluate(config, source, seed, split):
        return {
            "score": 1.0,
            "source_bytes": len(source.encode()),
            "cpu_seconds": 0.001,
        }, b"fixture"

    monkeypatch.setattr(scheduler, "evaluate", synthetic_evaluate)
    db = Store(tmp_path)
    cfg = Config(
        agent="builtin",
        providers=[
            {
                "kind": "scripted",
                "base_url": "http://fixture.invalid/v1",
                "model": "scripted",
                "input_per_million": 0,
                "output_per_million": 0,
                "max_tokens": 8,
            }
        ],
        islands=1,
        generations=1,
        research={"max_steps": 3},
    )
    run_id = db.create(cfg)
    db.control(run_id, "start")
    asyncio.run(run(db, run_id))
    state = db.get(run_id)
    assert ScriptedProvider.calls == 3
    assert state["status"] == "completed"
    assert state["usage"]["tokens"] == 6
    assert state["usage"]["internal_experiments"] == 1
    assert len(state["candidates"]) == 1


def test_evaluation_stage_split_isolation():
    with pytest.raises(ValueError, match="isolated"):
        Config(evaluation={"development": {"split": "test"}})
