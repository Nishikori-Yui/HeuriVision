import asyncio
import json
from pathlib import Path

import typer
import uvicorn

from .benchmark import registry
from .config import load
from .preflight import inspect_local
from .provider import providers
from .scheduler import reevaluate, run
from .store import Store, ranked, validate

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


def show(value):
    typer.echo(json.dumps(value, indent=2))


@app.command("validate")
def check(path: Path):
    show(validate(load(path)).model_dump(mode="json"))


@app.command()
def doctor(path: Path):
    result = inspect_local(load(path))
    show(result)
    if not result["ready"]:
        raise typer.Exit(1)


@app.command("providers")
def connections():
    show(list(providers))


@app.command("benchmarks")
def benchmarks():
    show({k: v().description for k, v in registry().items()})


@app.command()
def create(path: Path):
    typer.echo(Store().create(load(path)))


@app.command("list")
def listing():
    show(Store().listing())


def dispatch(id, action):
    store = Store()
    store.control(id, action)
    if action in {"start", "resume"}:
        asyncio.run(run(store, id))
    status(id)


@app.command()
def start(id: str):
    dispatch(id, "start")


@app.command()
def resume(id: str):
    dispatch(id, "resume")


@app.command()
def pause(id: str):
    dispatch(id, "pause")


@app.command()
def stop(id: str):
    dispatch(id, "cancel")


@app.command()
def status(id: str):
    s = Store().get(id)
    show(
        {
            k: s[k]
            for k in ("id", "status", "reason", "generation", "islands", "pending")
        }
    )


@app.command()
def budget(id: str):
    db = Store()
    s = db.get(id)
    show(
        dict(
            usage=s["usage"],
            limits=s["config"]["budget"],
            ledger=db.ledger(),
            pending=s["pending"],
        )
    )


@app.command()
def candidates(id: str, cid: str | None = None):
    s = ranked(Store().get(id))
    show(
        s["candidates"][cid]
        if cid
        else [
            dict(id=i, metrics=s["candidates"][i]["metrics"], pareto=i in s["pareto"])
            for i in s["ranking"]
        ]
    )


@app.command()
def compare(id: str, a: str, b: str):
    store = Store()
    items = store.get(id)["candidates"]
    show({i: items[i]["metrics"] for i in [a, b]})
    typer.echo(store.diff(id, a, b))


@app.command()
def rollback(id: str, cid: str):
    Store().rollback(id, cid)


@app.command()
def evaluate(
    id: str,
    cid: str,
    final: bool = False,
    stage: str | None = typer.Option(None, help="development, selection or final"),
):
    selected = stage or ("final" if final else "development")
    splits = {"development": "dev", "selection": "selection", "final": "test"}
    if selected not in splits:
        raise typer.BadParameter("Choose development, selection or final")
    show(asyncio.run(reevaluate(Store(), id, cid, splits[selected])))


@app.command()
def experiments(id: str):
    show(list(Store().get(id).get("research_experiments", {}).values()))


@app.command()
def export(id: str, path: Path, cid: str | None = None):
    path.write_bytes(Store().export(id, cid))


@app.command()
def serve(port: int = 8765):
    from .api import create_app

    uvicorn.run(create_app(), host="127.0.0.1", port=port)
