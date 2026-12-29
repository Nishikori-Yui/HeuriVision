import asyncio

import httpx
import pytest

from heurivision.config import Config, Provider
from heurivision.provider import Compatible, Mock
from heurivision.scheduler import run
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
    assert not state["pending"]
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
