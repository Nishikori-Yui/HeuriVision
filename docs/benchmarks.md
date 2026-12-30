# Benchmark development

Implement the Benchmark protocol in heurivision/benchmark.py in a trusted Python package. Register a zero-argument class in its pyproject.toml.

```toml
[project.entry-points."heurivision.benchmarks"]
my_task = "my_package.bench:Task"
```

Install with uv add --editable ../my_package and check uv run hv benchmarks. Restart the dashboard after installation. Synthetic in the protocol module is an executable reference. A minimal extension test can subclass Synthetic and override description before replacing its data and scoring methods.

1. Set description to a public task statement, the schema for one input, the output schema and allowed dependencies. Set metrics to the set of metric names from score. Reserve source_bytes, artifact_bytes, elapsed_ms, latency_ms and peak_bytes for the evaluator.
2. Implement samples(dataset, split, seed) returning a nonempty list of JSON inputs and a separate label object. Handle dev, selection and test independently. Read private data only inside trusted code. Use deterministic ordering and record the dataset revision in dataset. Inputs can contain multiple frames, pairs or encoded arrays. A public_mount path maps a public directory to /data read-only in Docker. It must exclude private splits and labels. Send private test inputs directly through the evaluator.
3. Each submitted Python module exposes predict(x). The worker imports it once and invokes it in order. A prediction must be JSON serializable. Configure output_bytes for the whole response. The host validates cardinality. Implement score(predictions, labels) to check structure, dimensions, types and correctness, returning finite numeric metrics. Raise ValueError on invalid output. Keep the scoring package out of the worker image.
4. Supply baseline() returning reference source implementing the same interface. It is available to the benchmark author for separate validation. The scheduler uses generated proposals for initialization.
5. Select the entry point in benchmark, set dataset, goal, objectives, optional targets and constraints, and use the Docker worker. Test split disjointness, malformed predictions and metric direction on tiny fixtures before user-initiated runs.

A final report stores only aggregate metrics. It never replaces development metrics or enters agent history, ranking or migration.
