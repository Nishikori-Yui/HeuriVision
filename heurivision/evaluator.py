import asyncio
import ctypes
import json
import math
import os
import signal
import sys
import tempfile
import time
import uuid
from importlib.metadata import entry_points
from pathlib import Path
from typing import Protocol

from .benchmark import registry
from .fixtures import fixture

STATS = {
    "source_bytes",
    "artifact_bytes",
    "elapsed_ms",
    "latency_ms",
    "peak_bytes",
    "cpu_seconds",
    "gpu_seconds",
}


class Worker(Protocol):
    async def execute(self, limits, payload: bytes, mount: str | None) -> bytes: ...


class LocalWorker:
    async def execute(self, limits, payload, mount):
        return await execute(limits, payload, mount)


def worker_registry():
    return {
        **{
            item.name: item.load() for item in entry_points(group="heurivision.workers")
        },
        "subprocess": LocalWorker,
        "docker": LocalWorker,
    }


def command(limits, name, mount=None):
    if limits.worker == "subprocess":
        return [
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).with_name("runner.py")),
            name,
        ]
    args = [
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "--name",
        name,
        "--label=heurivision.worker=true",
        "-i",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--pids-limit=32",
        "--tmpfs=/tmp:rw,noexec,nosuid,size=16m",
        f"--memory={limits.memory_mb}m",
        f"--cpus={limits.cpus}",
        "--log-driver=none",
    ]
    if mount:
        path = Path(mount).resolve(strict=True)
        if "," in str(path) or not path.is_dir():
            raise ValueError("Invalid public mount")
        args += ["--mount", f"type=bind,source={path},target=/data,readonly"]
    return args + [limits.image]


async def execute(limits, payload, mount):
    name = limits.execution_id or "hv-" + uuid.uuid4().hex
    env = {"PATH": os.defpath}
    if limits.worker == "docker":
        env = None
    with tempfile.TemporaryDirectory() as tmp:
        proc = await asyncio.create_subprocess_exec(
            *command(limits, name, mount),
            cwd=tmp,
            env=env,
            stdin=-1,
            stdout=-1,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        if limits.process_record:
            Path(limits.process_record).write_text(
                json.dumps({"pid": proc.pid, "name": name, "parent_pid": os.getpid()})
            )
        try:
            async with asyncio.timeout(limits.seconds):
                proc.stdin.write(payload)
                await proc.stdin.drain()
                proc.stdin.close()
                result = bytearray()
                while chunk := await proc.stdout.read(65536):
                    result.extend(chunk)
                    if len(result) > limits.output_bytes:
                        raise ValueError("Output limit exceeded")
                if await proc.wait():
                    if limits.worker == "docker" and proc.returncode in {125, 126, 127}:
                        raise OSError("Container startup failed")
                    raise ValueError("Worker failed")
                return bytes(result)
        finally:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
            if limits.worker == "docker":
                await cleanup("docker", name)
            if limits.process_record:
                Path(limits.process_record).unlink(missing_ok=True)


async def cleanup(worker, name, process_record=None):
    if worker == "docker":
        proc = await asyncio.create_subprocess_exec(
            "docker", "rm", "-f", name, stdout=-3, stderr=-3
        )
        async with asyncio.timeout(15):
            await proc.wait()
    if process_record and Path(process_record).is_file():
        record = json.loads(Path(process_record).read_text())
        pid = record["pid"]
        if sys.platform == "darwin":
            mib = (ctypes.c_int * 3)(1, 49, pid)
            size = ctypes.c_size_t(131072)
            buffer = ctypes.create_string_buffer(size.value)
            library = ctypes.CDLL(None, use_errno=True)
            result = library.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0)
            if result != 0:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    output = b""
                else:
                    raise PermissionError("Process identity inspection failed")
            else:
                output = buffer.raw[: size.value]
        else:
            path = Path(f"/proc/{pid}/cmdline")
            output = path.read_bytes() if path.exists() else b""
        if name.encode() in output and pid > 1:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        Path(process_record).unlink(missing_ok=True)


async def evaluate(config, source, seed, split="dev"):
    if split not in {"dev", "selection", "test"}:
        raise ValueError("Invalid split")
    bench = registry()[config.benchmark]()
    limits = config.limits
    worker_type = worker_registry().get(limits.worker)
    if worker_type is None:
        raise ValueError("Unknown worker backend")
    size = len(source.encode())
    if size > limits.source_bytes:
        raise ValueError("Source limit exceeded")
    if limits.worker == "subprocess" and source != fixture(seed):
        raise ValueError("Only verified fixtures may run locally")
    inputs, labels = bench.samples(config.dataset, split, config.seed)
    if not inputs:
        raise ValueError("Empty split")
    payload = json.dumps(
        dict(
            inputs=inputs,
            source=source,
            memory=limits.memory_mb,
            cpu=math.ceil(limits.seconds * limits.cpus),
        ),
        allow_nan=False,
    ).encode()
    start = time.monotonic()
    raw = await worker_type().execute(
        limits, payload, config.dataset.get("public_mount")
    )
    elapsed = (time.monotonic() - start) * 1000
    report = json.loads(raw)
    outputs = report["outputs"]
    if not isinstance(outputs, list) or len(outputs) != len(inputs):
        raise ValueError("Wrong prediction count")
    metrics = bench.score(outputs, labels)
    metrics.update(
        source_bytes=size,
        artifact_bytes=len(raw),
        elapsed_ms=elapsed,
        latency_ms=report["latency_ms"],
        peak_bytes=report["peak_bytes"],
        cpu_seconds=report.get("cpu_seconds", elapsed / 1000 * limits.cpus),
        gpu_seconds=report.get("gpu_seconds", 0.0),
    )
    if (
        config.objectives.keys() - metrics.keys()
        or any(
            type(x) not in (float, int) or not math.isfinite(x)
            for x in metrics.values()
        )
        or any(metrics[k] < 0 for k in STATS)
    ):
        raise ValueError("Invalid metrics")
    if any(metrics[k] > limit for k, limit in config.constraints.items()):
        raise ValueError("Evaluation constraint exceeded")
    return metrics, raw
