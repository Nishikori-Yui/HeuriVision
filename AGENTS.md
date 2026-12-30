# HeuriVision
Build infrastructure for non-neural vision program discovery. Never act as a research agent during development. No research workloads, formal datasets or autonomous experiments. Automated tests use deterministic fixtures, mock agents and synthetic samples. Live provider integration checks require explicit user authorization and use fixed protocol tasks and verified synthetic fixtures. Keep those checks opt-in and report their actual usage separately from mock verification.

Keep Python 3.12 modules, TypeScript, comments and documentation in English. Route CLI and HTTP actions through the same storage and scheduler contracts. Keep scoring independent of providers. Treat generated Python as untrusted. Keep credentials, labels and scorer code outside workspaces. Reserve resources before dispatch. Preserve checkpoint compatibility or document migrations.

Keep the inner Agent research loop separate from the outer evolution loop. Inner tools may access only configured development data and must use the metered provider callback for model requests. Final test reports must never enter Agent context, candidate selection, island history or research memory. Persist internal experiments separately from submitted candidates. Preserve Provider, Agent, Benchmark and Worker adapter boundaries. Development verification must use mocks and synthetic fixtures only.

Run uv run pytest, uv run ruff check and npm --prefix web run build. Verify changes to the UI with the browser integration test. Never commit run state or keys.
