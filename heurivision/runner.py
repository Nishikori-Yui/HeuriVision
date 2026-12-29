"""Standalone worker. Receives only a source string and unlabeled inputs."""

import json
import resource
import sys
import time

request = json.load(sys.stdin)
if sys.platform.startswith("linux"):
    memory = request["memory"] * 1024**2
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
cpu = request["cpu"]
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
namespace = {}
exec(request["source"], namespace)
predict = namespace["predict"]
outputs = []
start = time.perf_counter_ns()
for item in request["inputs"]:
    outputs.append(predict(item))
duration = time.perf_counter_ns() - start
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(
    json.dumps(
        dict(
            outputs=outputs,
            latency_ms=duration / 1e6 / len(outputs),
            peak_bytes=rss if sys.platform == "darwin" else rss * 1024,
        ),
        allow_nan=False,
    )
)
