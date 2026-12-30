import asyncio
import json
import os
import subprocess
import sys
import time

import pytest

from heurivision import scheduler
from heurivision.budget import BudgetExceeded
from heurivision.config import Config
from heurivision.evaluation_jobs import recover
from heurivision.fixtures import fixture
from heurivision.provider import Mock
from heurivision.store import Store


@pytest.mark.parametrize("scope", ["experiment", "island", "agent", "research_loop"])
def test_internal_count_limits_apply_at_every_scope(tmp_path, monkeypatch, scope):
    cfg = Config(
        limits={"worker": "subprocess", "seconds": 0.1},
        islands=1,
        budget={"scopes": {scope: {"internal_experiments": 1}}},
    )
    store = Store(tmp_path)
    run_id = store.create(cfg)
    calls = 0

    async def evaluate(*args):
        nonlocal calls
        calls += 1
        return {"score": 1, "cpu_seconds": 0.001}, b"fixture"

    monkeypatch.setattr(scheduler, "evaluate", evaluate)

    async def scenario():
        kwargs = dict(internal=True, island=0, loop_id="loop")
        first = await scheduler.evaluate_stage(
            store,
            run_id,
            cfg,
            fixture(42),
            42,
            cfg.evaluation.development,
            evaluation_id="first",
            **kwargs,
        )
        replay = await scheduler.evaluate_stage(
            store,
            run_id,
            cfg,
            fixture(42),
            42,
            cfg.evaluation.development,
            evaluation_id="first",
            **kwargs,
        )
        assert first == replay
        with pytest.raises(BudgetExceeded) as caught:
            await scheduler.evaluate_stage(
                store,
                run_id,
                cfg,
                fixture(42),
                42,
                cfg.evaluation.development,
                evaluation_id="second",
                **kwargs,
            )
        assert caught.value.reason == scope + "_internal_experiments"

    asyncio.run(scenario())
    assert calls == 1
    assert store.get(run_id)["usage"]["internal_experiments"] == 1


@pytest.mark.parametrize("scope", ["experiment", "island", "agent", "research_loop"])
def test_active_scope_deadlines_interrupt_model_requests(tmp_path, monkeypatch, scope):
    cfg = Config(
        limits={"worker": "subprocess"},
        islands=1,
        generations=1,
        budget={"scopes": {scope: {"seconds": 0.04}}},
    )
    store = Store(tmp_path)
    run_id = store.create(cfg)

    async def blocked(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(Mock, "complete", blocked)
    store.control(run_id, "start")
    asyncio.run(asyncio.wait_for(scheduler.run(store, run_id), 2))
    state = store.get(run_id)
    assert state["status"] == "exhausted"
    assert state["reason"] == scope + "_seconds"
    assert state["usage"]["requests"][0]["status"] == "unknown"


def test_process_kill_recovers_evaluation_and_reuses_paid_reply(tmp_path):
    store = Store(tmp_path)
    cfg = Config(
        limits={"worker": "subprocess", "seconds": 1}, islands=1, generations=1
    )
    run_id = store.create(cfg)
    store.control(run_id, "start")
    code = """
import asyncio, sys
from pathlib import Path
from heurivision import scheduler
from heurivision.store import Store
async def blocked(*args):
    Path(sys.argv[3]).write_text('ready')
    await asyncio.Event().wait()
scheduler.evaluate = blocked
asyncio.run(scheduler.run(Store(sys.argv[1]), sys.argv[2]))
"""
    marker = tmp_path / "ready"
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path), run_id, str(marker)]
    )
    try:
        deadline = time.monotonic() + 5
        while (
            not marker.exists() and proc.poll() is None and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert marker.exists()
        proc.kill()
        proc.wait(timeout=3)
        interrupted = store.get(run_id)
        assert interrupted["usage"]["cpu_reserved"] == 1
        store.control(run_id, "resume")
        asyncio.run(scheduler.run(Store(tmp_path), run_id))
        state = store.get(run_id)
        assert state["status"] == "completed"
        assert state["usage"]["cpu_reserved"] == 0
        assert len(state["usage"]["requests"]) == 1
        job = next(iter(state["evaluation_jobs"].values()))
        assert [item["status"] for item in job["attempts"]] == [
            "interrupted",
            "completed",
        ]
        assert state["usage"]["cpu_seconds"] >= 1
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_orphan_subprocess_is_removed_by_identity(tmp_path):
    from heurivision.evaluator import cleanup

    name = "hv-" + "a" * 24
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", name],
        start_new_session=True,
    )
    record = tmp_path / "process.json"
    record.write_text(
        json.dumps({"pid": proc.pid, "name": name, "parent_pid": os.getpid()})
    )
    try:
        asyncio.run(cleanup("subprocess", name, str(record)))
        assert proc.wait(timeout=3) != 0
        assert not record.exists()
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, 9)
            proc.wait()


def test_process_kill_replays_completed_direct_tools(tmp_path):
    store = Store(tmp_path)
    cfg = Config(
        research={"max_steps": 2},
        limits={"worker": "subprocess"},
        islands=1,
        generations=1,
    )
    run_id = store.create(cfg)
    store.control(run_id, "start")
    code = """
import asyncio, sys
from pathlib import Path
from heurivision.agent import PersistentMockSession
from heurivision.scheduler import run
from heurivision.store import Store
original = PersistentMockSession.step
async def blocked(self, *args):
    result = await original(self, *args)
    Path(sys.argv[3]).write_text('tools completed')
    await asyncio.Event().wait()
PersistentMockSession.step = blocked
asyncio.run(run(Store(sys.argv[1]), sys.argv[2]))
"""
    marker = tmp_path / "ready"
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path), run_id, str(marker)]
    )
    try:
        deadline = time.monotonic() + 5
        while (
            not marker.exists() and proc.poll() is None and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert marker.exists()
        proc.kill()
        proc.wait(timeout=3)
        store.control(run_id, "resume")
        asyncio.run(scheduler.run(Store(tmp_path), run_id))
        state = store.get(run_id)
        assert state["status"] == "completed"
        assert len(state["research_experiments"]) == 1
        assert len(state["usage"]["requests"]) == 1
        assert (
            sum(item["kind"] == "hypothesis" for item in state["islands"][0]["memory"])
            == 1
        )
        candidate = next(iter(state["candidates"].values()))
        assert len(candidate["tool_results"]) == 2
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.parametrize("resource", ["cpu_seconds", "internal_experiments"])
def test_concurrent_evaluations_reserve_before_dispatch(
    tmp_path, monkeypatch, resource
):
    cfg = Config(limits={"worker": "subprocess", "seconds": 1}, budget={resource: 1})
    store = Store(tmp_path)
    run_id = store.create(cfg)
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocked(*args):
        started.set()
        await release.wait()
        return {"cpu_seconds": 0.01}, b"fixture"

    monkeypatch.setattr(scheduler, "evaluate", blocked)

    async def scenario():
        first = asyncio.create_task(
            scheduler.evaluate_stage(
                store,
                run_id,
                cfg,
                fixture(42),
                42,
                cfg.evaluation.development,
                internal=True,
                island=0,
                loop_id="first",
            )
        )
        await started.wait()
        try:
            with pytest.raises(BudgetExceeded) as caught:
                await scheduler.evaluate_stage(
                    store,
                    run_id,
                    cfg,
                    fixture(43),
                    43,
                    cfg.evaluation.development,
                    internal=True,
                    island=1,
                    loop_id="second",
                )
            assert caught.value.reason == resource
        finally:
            release.set()
            await first

    asyncio.run(scenario())
    state = store.get(run_id)
    assert state["usage"]["internal_experiments"] == 1
    assert state["usage"]["cpu_reserved"] == 0


def test_scope_clocks_accumulate_active_time_only(tmp_path, monkeypatch):
    from heurivision import budget

    store = Store(tmp_path)
    cfg = Config(budget={"scopes": {"agent": {"seconds": 10}}})
    run_id = store.create(cfg)
    now = 1000
    monkeypatch.setattr(budget.time, "time", lambda: now)
    with store.edit(run_id) as (state, _):
        budget.clock_start(state, 0, "loop")
        now += 2
        budget.clock_stop(state, 0, "loop")
        now += 100
        budget.clock_start(state, 0, "loop")
        now += 3
        assert budget.remaining_time(state, cfg, 0, "loop") == (5, "agent_seconds")
        budget.clock_stop(state, 0, "loop")
    assert store.get(run_id)["usage"]["scopes"]["agent"]["0"]["seconds"] == 5


def test_cancelled_evaluation_releases_every_reservation(tmp_path, monkeypatch):
    cfg = Config(limits={"worker": "subprocess"}, islands=1)
    store = Store(tmp_path)
    run_id = store.create(cfg)
    started = asyncio.Event()

    async def blocked(*args):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(scheduler, "evaluate", blocked)

    async def scenario():
        task = asyncio.create_task(
            scheduler.evaluate_stage(
                store,
                run_id,
                cfg,
                fixture(42),
                42,
                cfg.evaluation.development,
                internal=True,
                island=0,
                loop_id="loop",
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await recover(store, run_id)

    asyncio.run(scenario())
    state = store.get(run_id)
    assert state["usage"]["cpu_reserved"] == 0
    assert all(
        item["cpu_reserved"] == 0
        for group in state["usage"]["scopes"].values()
        for item in group.values()
    )
    assert next(iter(state["evaluation_jobs"].values()))["status"] == "cancelled"


@pytest.mark.skipif(os.getenv("HV_TEST_DOCKER") != "1", reason="Requires local Docker")
def test_docker_timeout_cleans_orphan(tmp_path):
    from heurivision.evaluator import evaluate

    cfg = Config(limits={"seconds": 0.8})
    with pytest.raises(TimeoutError):
        asyncio.run(evaluate(cfg, "def predict(x):\n    while True: pass\n", 42))
    result = subprocess.run(
        ["docker", "ps", "-q", "--filter", "label=heurivision.worker=true"],
        check=True,
        capture_output=True,
    )
    assert not result.stdout.strip()
