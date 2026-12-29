import asyncio
import json
import math
import os
import signal
import sys
import tempfile
import time
import uuid
from pathlib import Path

from .benchmark import registry
from .fixtures import fixture

STATS = {"source_bytes", "artifact_bytes", "elapsed_ms", "latency_ms", "peak_bytes"}


def command(limits, name, mount=None):
    if limits.worker == "subprocess":
        return [sys.executable, "-I", "-B", str(Path(__file__).with_name("runner.py"))]
    args = [
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "--name",
        name,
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
    name = "hv-" + uuid.uuid4().hex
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
                    cleanup = await asyncio.create_subprocess_exec(
                        "docker", "rm", "-f", name, stdout=-3, stderr=-3
                    )
                    await cleanup.wait()


async def evaluate(config, source, seed, split="dev"):
    if split not in {"dev", "test"}:
        raise ValueError("Invalid split")
    bench = registry()[config.benchmark]()
    limits = config.limits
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
    raw = await execute(limits, payload, config.dataset.get("public_mount"))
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
