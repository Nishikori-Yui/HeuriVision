import asyncio
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import httpx
import pytest
from typer.testing import CliRunner

from heurivision import scheduler
from heurivision.api import create_app
from heurivision.cli import app
from heurivision.config import Config, load
from heurivision.evaluator import command, evaluate
from heurivision.evolution import front
from heurivision.provider import Mock, normalize
from heurivision.store import Store, ranked


def config(**kwargs):
    return Config(limits={"worker": "subprocess"}, **kwargs)


def start(store, cfg):
    id = store.create(cfg)
    store.control(id, "start")
    asyncio.run(scheduler.run(store, id))
    return ranked(store.get(id))


@pytest.mark.parametrize("mode", ["stateless", "agentic"])
def test_end_to_end(tmp_path, mode):
    db = Store(tmp_path)
    state = start(db, config(mode=mode))
    assert state["status"] == "completed"
    assert len(state["ranking"]) == 8
    assert len(state["pareto"]) >= 1
    assert state["usage"]["tokens"] == 96
    assert all(len(s["population"]) == 3 for s in state["islands"])
    assert bool(state["islands"][0]["history"]) == (mode == "agentic")
    assert any("migration" in line for line in state["logs"])
    assert any(len(c["parents"]) == 2 for c in state["candidates"].values())
    id = state["id"]
    a, b = state["ranking"][:2]
    assert db.diff(id, a, b)
    assert Store(tmp_path).get(id)["candidates"] == state["candidates"]
    report = asyncio.run(scheduler.reevaluate(db, id, a, "test"))
    assert report["split"] == "test"
    assert db.get(id)["candidates"] == state["candidates"]
    with ZipFile(io.BytesIO(db.export(id))) as archive:
        assert len(archive.namelist()) == 17
        assert (
            archive.read(a + "/candidate.py").decode()
            == state["candidates"][a]["source"]
        )
    db.rollback(id, a)
    assert db.get(id)["islands"][state["candidates"][a]["island"]]["population"] == [a]


@pytest.mark.parametrize(
    ("budget", "reason", "count"),
    [
        ({"tokens": 25}, "tokens", 2),
        ({"agent_tokens": 12}, "agent_tokens", 2),
        ({"evaluations": 3}, "evaluations", 3),
        ({"candidates": 1}, "candidates", 1),
        ({"seconds": 0.000001}, "seconds", 0),
    ],
)
def test_limits(tmp_path, budget, reason, count):
    state = start(Store(tmp_path), config(budget=budget))
    assert state["reason"] == reason
    assert len(state["ranking"]) == count
    assert not state["pending"]


def test_pause_resume_and_concurrency(tmp_path, monkeypatch):
    db = Store(tmp_path)
    id = db.create(config(islands=3, concurrency=2, generations=2))
    original = Mock.complete
    active = peak = 0

    async def blocked(self, *args):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03)
        active -= 1
        return await original(self, *args)

    monkeypatch.setattr(Mock, "complete", blocked)

    async def scenario():
        db.control(id, "start")
        task = asyncio.create_task(scheduler.run(db, id))
        await asyncio.sleep(0.01)
        assert len(db.get(id)["pending"]) == 2
        Store(tmp_path).control(id, "pause")
        await task
        assert db.get(id)["status"] == "paused"
        assert len(db.get(id)["candidates"]) == 2
        with pytest.raises(ValueError):
            await scheduler.reevaluate(
                db, id, next(iter(db.get(id)["candidates"])), "test"
            )
        db.control(id, "resume")
        await scheduler.run(Store(tmp_path), id)
        assert len(db.get(id)["candidates"]) == 6
        assert peak == 2

    asyncio.run(scenario())


def test_shared_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("HV_GLOBAL_TOKENS", "36")
    db = Store(tmp_path)
    ids = [db.create(config()) for _ in range(2)]
    for id in ids:
        db.control(id, "start")

    async def both():
        await asyncio.gather(*(scheduler.run(db, id) for id in ids))

    asyncio.run(both())
    assert db.ledger()["used"] == 36
    assert all(db.get(id)["reason"] == "global_tokens" for id in ids)


def test_crash_recovery(tmp_path):
    db = Store(tmp_path)
    cfg = config(generations=1)
    id = db.create(cfg)
    with db.edit(id) as (s, _):
        s["status"] = "running"
    scheduler.prepare(db, id, cfg, 0)
    db.control(id, "resume")
    asyncio.run(scheduler.run(db, id))
    assert db.get(id)["status"] == "completed"
    assert db.ledger()["used"] == 24


def test_front_and_usage():
    rows = [
        {"id": i, "metrics": {"a": a, "b": b}}
        for i, (a, b) in enumerate([(3, 3), (2, 1), (2, 4)])
    ]
    assert front(rows, {"a": "max", "b": "min"}) == [0, 1]
    assert normalize(
        {
            "prompt_tokens": 9,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 7},
            "completion_tokens_details": {"reasoning_tokens": 4},
        }
    ) == {"input": 9, "output": 5, "reasoning": 4, "cached": 7, "tokens": 14}
    assert (
        normalize(
            {"input_tokens": 1, "output_tokens": 2, "cache_read_input_tokens": 4}
        )["tokens"]
        == 7
    )


def test_isolation():
    with pytest.raises(ValueError):
        asyncio.run(evaluate(config(), "def predict(x): return x", 42))
    args = command(Config().limits, "fixture")
    assert {"--read-only", "--network=none", "--cap-drop=ALL"} <= set(args)
    live_config = config(
        providers=[
            {
                "kind": "compatible",
                "base_url": "http://localhost",
                "model": "fixture",
                "input_per_million": 0,
                "output_per_million": 0,
            }
        ]
    )
    with pytest.raises(ValueError, match="verified fixtures"):
        asyncio.run(evaluate(live_config, "import os\ndef predict(x): return x", 42))


@pytest.mark.skipif(
    os.getenv("HV_TEST_DOCKER") != "1", reason="Requires local Docker image"
)
def test_docker(tmp_path, monkeypatch):
    monkeypatch.setenv("HV_PRIVATE_MARKER", "private")
    public = Path(__file__).parent / "fixtures"
    source = """import os, pathlib, socket
def predict(x):
    assert 'HV_PRIVATE_MARKER' not in os.environ
    assert not pathlib.Path('/runner-secrets').exists()
    assert pathlib.Path('/data/public').read_text().strip() == 'fixture'
    assert socket.if_nameindex() == [(1,'lo')]
    try:
        pathlib.Path('/data/public').write_text('changed')
    except OSError:
        return x
    raise AssertionError
"""
    cfg = Config(dataset={"public_mount": str(public)})
    metrics, _ = asyncio.run(evaluate(cfg, source, 1))
    assert metrics["score"] == 1
    assert (public / "public").read_text().strip() == "fixture"
    assert start(Store(tmp_path / "store"), Config(islands=1, generations=1))["ranking"]


def test_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("HV_HOME", str(tmp_path))
    monkeypatch.setenv("HV__GENERATIONS", "1")
    assert load(Path("examples/mock.yaml")).generations == 1
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(app, list(args))
        assert result.exit_code == 0, result.exception
        return result.stdout.strip()

    invoke("validate", "examples/mock.yaml")
    assert json.loads(invoke("doctor", "examples/mock.yaml"))["ready"]
    id = invoke("create", "examples/mock.yaml")
    assert "completed" in invoke("start", id)
    cid = json.loads(invoke("candidates", id))[0]["id"]
    assert "test" in invoke("evaluate", id, cid, "--final")
    invoke("export", id, str(tmp_path / "run.zip"), "--cid", cid)
    assert (tmp_path / "run.zip").is_file()
    assert json.loads(invoke("budget", id))["usage"]["tokens"] == 36


def test_api(tmp_path):
    async def scenario():
        transport = httpx.ASGITransport(app=create_app(Store(tmp_path)))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            assert (await client.post("/api/runs", json={})).status_code == 403
            client.headers["X-HV"] = "local"
            readiness = await client.post(
                "/api/preflight", json=config().model_dump(mode="json")
            )
            assert readiness.is_success and readiness.json()["ready"]
            assert (
                await client.put("/api/profiles/demo", json={"kind": "mock"})
            ).is_success
            assert "demo" in (await client.get("/api/catalog")).json()["profiles"]
            payload = config().model_dump(mode="json")
            id = (await client.post("/api/runs", json=payload)).json()["id"]
            path = "/api/runs/" + id
            await client.post(path + "/start")
            data = (await client.get(path)).json()
            assert data["status"] == "completed"
            assert (await client.get(path + "/export")).content.startswith(b"PK")
            assert (await client.post(path + "/start")).status_code == 409
            other = (await client.post("/api/runs", json=payload)).json()["id"]
            assert (
                await client.post("/api/runs/" + other + "/cancel")
            ).json() == "cancelled"

    asyncio.run(scenario())


def test_constraints_and_targets(tmp_path):
    db = Store(tmp_path)
    state = start(db, config(targets={"score": 1}))
    assert state["reason"] == "target"
    assert state["usage"]["candidates"] == 2
    state = start(db, config(constraints={"source_bytes": 1}, generations=1))
    assert not state["candidates"]
    assert state["islands"][0]["history"][0]["error"] == "ValueError"
    with pytest.raises(ValueError):
        db.create(config(objectives={"invalid": "min"}))
