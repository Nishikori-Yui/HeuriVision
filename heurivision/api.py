from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .benchmark import registry
from .config import Config, Provider
from .preflight import inspect_local
from .scheduler import reevaluate, run
from .store import Store, ranked


def create_app(store=None):
    db = store or Store()
    app = FastAPI(title="HeuriVision")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )

    @app.middleware("http")
    async def local(request: Request, call_next):
        if request.method != "GET" and request.headers.get("x-hv") != "local":
            return Response(status_code=403)
        return await call_next(request)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": "Unknown record"}, 404)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, 409)

    @app.get("/api/catalog")
    def catalog():
        with db.transaction() as connection:
            profiles = {
                k: Provider.model_validate_json(v)
                for k, v in connection.execute("select name,data from profiles")
            }
        return dict(
            profiles=profiles,
            benchmarks=list(registry()),
            ledger=db.ledger(),
            defaults=Config(limits={"worker": "subprocess"}).model_dump(mode="json"),
        )

    @app.put("/api/profiles/{name}")
    def profile(name: str, provider: Provider):
        with db.transaction() as connection:
            connection.execute(
                "insert or replace into profiles values(?,?)",
                (name, provider.model_dump_json()),
            )
        return provider

    @app.delete("/api/profiles/{name}")
    def remove(name: str):
        with db.transaction() as connection:
            connection.execute("delete from profiles where name=?", (name,))

    @app.get("/api/runs")
    def listing():
        return db.listing()

    @app.post("/api/runs")
    def create(cfg: Config):
        return {"id": db.create(cfg)}

    @app.post("/api/preflight")
    def preflight(cfg: Config):
        return inspect_local(cfg)

    @app.get("/api/runs/{id}")
    def detail(id: str):
        return ranked(db.get(id))

    @app.post("/api/runs/{id}/{action}")
    def control(id: str, action: str, tasks: BackgroundTasks):
        if action in {"start", "resume"}:
            with db.lock(db.get(id)["id"]):
                pass
        db.control(id, action)
        if action in {"start", "resume"}:
            tasks.add_task(run, db, id)
        return db.get(id)["status"]

    @app.get("/api/runs/{id}/diff")
    def diff(id: str, a: str, b: str):
        return db.diff(id, a, b)

    @app.get("/api/runs/{id}/research")
    def research(id: str):
        return list(db.get(id).get("research_experiments", {}).values())

    @app.get("/api/runs/{id}/export")
    def export(id: str, cid: str | None = None):
        return Response(
            db.export(id, cid),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{id}.zip"'},
        )

    @app.post("/api/runs/{id}/evaluate/{cid}")
    async def evaluate(
        id: str, cid: str, final: bool = False, stage: str | None = None
    ):
        selected = stage or ("final" if final else "development")
        splits = {"development": "dev", "selection": "selection", "final": "test"}
        if selected not in splits:
            raise ValueError("Choose development, selection or final")
        return await reevaluate(db, id, cid, splits[selected])

    static = Path(__file__).resolve().parents[1] / "web" / "dist"
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True))
    return app
