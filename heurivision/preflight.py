"""Local readiness checks shared by the CLI, Dashboard and scheduler."""

import os
import platform
import subprocess

from .evaluator import command
from .store import validate


def docker(*args):
    result = subprocess.run(
        ["docker", *args], capture_output=True, text=True, check=True, timeout=5
    )
    return result.stdout.strip()


def inspect_local(cfg, *, require_model=True):
    validate(cfg)
    problems = []
    if require_model:
        for index, p in enumerate(cfg.providers[: cfg.islands]):
            if p.kind != "mock" and p.key_env and not os.getenv(p.key_env):
                problems.append(
                    f"Provider {index} needs environment variable {p.key_env}"
                )
    if cfg.limits.worker == "docker":
        try:
            command(cfg.limits, "probe", cfg.dataset.get("public_mount"))
        except (OSError, ValueError, TypeError):
            problems.append("Check dataset.public_mount directory")
        try:
            context = os.getenv("DOCKER_CONTEXT")
            host = os.getenv("DOCKER_HOST") or (
                docker(
                    "context",
                    "inspect",
                    context,
                    "--format",
                    '{{(index .Endpoints "docker").Host}}',
                )
                if context
                else docker(
                    "context",
                    "inspect",
                    "--format",
                    '{{(index .Endpoints "docker").Host}}',
                )
            )
            if not host.startswith("unix://"):
                problems.append("Select a local Docker socket")
            else:
                docker("image", "inspect", "--format", "{{.Id}}", cfg.limits.image)
        except (OSError, subprocess.SubprocessError):
            problems.append(f"Start local Docker and check image {cfg.limits.image}")
    return {
        "ready": not problems,
        "host": f"{platform.system()} {platform.machine()}",
        "worker": cfg.limits.worker,
        "providers": [p.kind for p in cfg.providers],
        "problems": problems,
    }
