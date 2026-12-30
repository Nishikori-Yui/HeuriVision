import difflib
import fcntl
import hashlib
import io
import json
import os
import sqlite3
import time
import uuid
import zipfile
from contextlib import closing, contextmanager
from pathlib import Path

from .agent import runtimes
from .benchmark import registry
from .config import Config
from .evaluator import STATS, worker_registry
from .evolution import front, key
from .provider import providers

ACTIVE = {"queued", "running"}


def validate(cfg):
    stages = (
        cfg.evaluation.development,
        cfg.evaluation.selection,
        cfg.evaluation.final,
    )
    if any(
        (stage.limits or cfg.limits).worker not in worker_registry() for stage in stages
    ):
        raise ValueError("Unknown worker backend")
    if any(p.kind not in providers for p in cfg.providers):
        raise ValueError("Unknown provider")
    if cfg.benchmark not in registry() or cfg.agent not in runtimes():
        raise ValueError("Unknown benchmark or agent")
    if cfg.research.max_steps > 1 and not hasattr(runtimes()[cfg.agent](), "restore"):
        raise ValueError("Multi-step research requires a persistent Agent adapter")
    benchmark = registry()[cfg.benchmark]()
    if (cfg.objectives.keys() | cfg.constraints.keys()) - (benchmark.metrics | STATS):
        raise ValueError("Unknown objective")
    if cfg.benchmark == "synthetic":
        benchmark.samples(cfg.dataset, "dev", cfg.seed)
    return cfg


def digest(data):
    return hashlib.sha256(data).hexdigest()


def elapsed(s):
    return s["seconds"] + (max(0, time.time() - s["started"]) if s["started"] else 0)


def transition(s, status, reason=""):
    if status == "running":
        s["started"] = time.time()
    elif s["started"]:
        s["seconds"] = elapsed(s)
        s["started"] = None
    s.update(status=status, reason=reason)
    s["logs"].append(f"{status} {reason}".strip())


def ranked(s):
    candidates = list(s["candidates"].values())
    objectives = s["config"]["objectives"]
    s["ranking"] = [
        c["id"] for c in sorted(candidates, key=lambda c: key(c, objectives))
    ]
    s["pareto"] = front(candidates, objectives)
    s["elapsed"] = elapsed(s)
    for slot in s["islands"]:
        slot["status"] = (
            "working"
            if slot["worker"]
            else ("idle" if s["status"] == "running" else s["status"])
        )
    return s


class Store:
    def __init__(self, root=None):
        self.root = Path(root or os.getenv("HV_HOME", ".hv")).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.transaction() as db:
            db.execute(
                "create table if not exists runs(id text primary key, data text)"
            )
            db.execute(
                "create table if not exists ledger(id integer primary key, used integer, cap integer)"
            )
            db.execute(
                "insert or ignore into ledger values(1,0,?)",
                (int(os.getenv("HV_GLOBAL_TOKENS", "1000000")),),
            )
            db.execute(
                "create table if not exists profiles(name text primary key,data text)"
            )

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.root / "state.sqlite", timeout=30)) as db, db:
            db.execute("begin immediate")
            yield db

    def get(self, id):
        with self.transaction() as db:
            return self.read(db, id)

    def read(self, db, id):
        row = db.execute("select data from runs where id=?", (id,)).fetchone()
        if not row:
            raise KeyError(id)
        state = json.loads(row[0])
        usage = state.setdefault("usage", {})
        for field, default in {
            "input": 0,
            "output": 0,
            "cached": 0,
            "reasoning": 0,
            "cost": 0.0,
            "internal_experiments": 0,
            "cpu_seconds": 0.0,
            "cpu_reserved": 0.0,
            "gpu_seconds": 0.0,
            "gpu_reserved": 0.0,
            "scopes": {},
            "requests": [],
        }.items():
            usage.setdefault(field, default)
        for field in (
            "research_experiments",
            "research_artifacts",
            "evaluation_jobs",
            "stopped_jobs",
        ):
            state.setdefault(field, {})
        for slot in state["islands"]:
            slot.setdefault("memory", [])
            slot.setdefault("session", {})
            slot.setdefault("tokens", 0)
        return state

    @contextmanager
    def edit(self, id):
        with self.transaction() as db:
            state = self.read(db, id)
            yield state, db
            db.execute(
                "update runs set data=? where id=?",
                (json.dumps(state, allow_nan=False), id),
            )

    def create(self, cfg: Config):
        validate(cfg)
        id = uuid.uuid4().hex[:12]
        slots = [
            dict(
                id=i,
                generation=0,
                population=[],
                history=[],
                memory=[],
                session={},
                tokens=0,
                cost=0.0,
                evaluations=0,
                cpu_seconds=0.0,
                gpu_seconds=0.0,
                worker=None,
            )
            for i in range(cfg.islands)
        ]
        state = dict(
            id=id,
            config=cfg.model_dump(mode="json"),
            status="created",
            generation=0,
            reason="",
            islands=slots,
            candidates={},
            logs=["created"],
            started=None,
            seconds=0,
            reports=[],
            research_experiments={},
            pending={},
            usage=dict(
                tokens=0,
                input=0,
                output=0,
                cached=0,
                reasoning=0,
                cost=0.0,
                candidates=0,
                evaluations=0,
                internal_experiments=0,
                cpu_seconds=0.0,
                cpu_reserved=0.0,
                scopes={},
                requests=[],
            ),
        )
        with self.transaction() as db:
            db.execute("insert into runs values(?,?)", (id, json.dumps(state)))
        return id

    def listing(self):
        with self.transaction() as db:
            return [
                dict(id=i, name=n, status=s)
                for i, n, s in db.execute(
                    "select id,json_extract(data,'$.config.name'),json_extract(data,'$.status') from runs order by rowid desc"
                )
            ]

    def ledger(self):
        with self.transaction() as db:
            used, cap = db.execute("select used,cap from ledger").fetchone()
            return dict(used=used, cap=cap)

    def control(self, id, action):
        rules = {
            "start": ({"created"}, "queued"),
            "resume": ({"paused", "failed", "running", "queued"}, "queued"),
            "pause": (ACTIVE, "paused"),
            "cancel": (ACTIVE | {"created", "paused", "failed"}, "cancelled"),
        }
        with self.edit(id) as (s, _):
            if action not in rules or s["status"] not in rules[action][0]:
                raise ValueError("Invalid transition")
            if action == "resume":
                with self.lock(id):
                    pass
            if action == "cancel" and s["status"] not in ACTIVE:
                from .budget import clock_stop

                for job in s["pending"].values():
                    clock_stop(s, job["island"], job["id"])
                    s["islands"][job["island"]]["worker"] = None
                    s["islands"][job["island"]]["session"]["lifecycle"] = "terminated"
                    s["stopped_jobs"][job["id"]] = job
                s["pending"].clear()
            transition(s, rules[action][1])

    @contextmanager
    def lock(self, id):
        with (self.root / f"{id}.lock").open("a") as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("Scheduler already running") from exc
            yield

    def rollback(self, id, cid):
        with self.edit(id) as (s, _):
            if s["status"] in ACTIVE or s["pending"]:
                raise ValueError("Pause and drain first")
            candidate = s["candidates"][cid]
            slot = s["islands"][candidate["island"]]
            slot["population"] = [cid]
            slot["history"] = (
                candidate["trajectory"].copy()
                if s["config"]["mode"] == "agentic"
                else []
            )
            slot["memory"] = candidate.get("research_memory", []).copy()
            slot["session"] = candidate.get("session", {}).copy()
            if s["config"]["mode"] == "agentic":
                workspace = self.directory(s) / "sessions" / str(slot["id"])
                workspace.mkdir(parents=True, exist_ok=True)
                (workspace / "proposal.py").write_text(candidate["source"])
            s["logs"].append("Restored " + cid)

    def diff(self, id, a, b):
        items = self.get(id)["candidates"]
        return "".join(
            difflib.unified_diff(
                items[a]["source"].splitlines(True),
                items[b]["source"].splitlines(True),
                a,
                b,
            )
        )

    def directory(self, s):
        return self.root / s["config"]["storage"] / s["id"]

    def export(self, id, cid=None):
        state = ranked(self.get(id))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("experiment.json", json.dumps(state, indent=2))
            for item in (
                [state["candidates"][cid]] if cid else state["candidates"].values()
            ):
                source = item["source"].encode()
                raw = (self.directory(state) / item["artifact"]).read_bytes()
                if (
                    digest(raw) != item["artifact_sha256"]
                    or digest(source) != item["sha256"]
                ):
                    raise ValueError("Digest mismatch")
                archive.writestr(item["id"] + "/candidate.py", source)
                archive.writestr(item["id"] + "/output.json", raw)
            experiments = state.get("research_experiments", {}).values()
            for experiment in experiments:
                if cid and experiment.get("candidate_id") != cid:
                    continue
                prefix = "research/" + experiment["id"] + "/"
                archive.writestr(
                    prefix + "experiment.json", json.dumps(experiment, indent=2)
                )
                for field in ("source", "artifact"):
                    relative = experiment.get(field)
                    if not relative:
                        continue
                    path = (self.directory(state) / relative).resolve()
                    if self.directory(state).resolve() not in path.parents:
                        raise ValueError(
                            "Research artifact escapes the experiment directory"
                        )
                    raw = path.read_bytes()
                    if field == "source" and digest(raw) != experiment["source_sha256"]:
                        raise ValueError("Research source digest mismatch")
                    if (
                        field == "artifact"
                        and experiment.get("artifact_sha256")
                        and digest(raw) != experiment["artifact_sha256"]
                    ):
                        raise ValueError("Research artifact digest mismatch")
                    archive.writestr(
                        prefix
                        + ("candidate.py" if field == "source" else "output.json"),
                        raw,
                    )
            for item in state.get("research_artifacts", {}).values():
                if cid and item.get("candidate_id") != cid:
                    continue
                path = (self.directory(state) / item["path"]).resolve()
                if self.directory(state).resolve() not in path.parents:
                    raise ValueError("Artifact escapes the experiment directory")
                raw = path.read_bytes()
                if digest(raw) != item["sha256"]:
                    raise ValueError("Artifact digest mismatch")
                archive.writestr(
                    "research-artifacts/" + item["id"] + "/" + item["name"], raw
                )
        return buf.getvalue()
