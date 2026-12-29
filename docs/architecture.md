# Architecture and development plan
1. Define validated snapshots, provider accounting, benchmark protocol and independent worker boundary.
2. Implement transactional admission and recovery, independent island sessions and deterministic selection.
3. Expose common operations through local CLI and FastAPI, then exercise React against a live fixture server.
4. Before multi-host deployments replace local locks and SQLite together. Validate each custom evaluator image and pricing contract independently.

[Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/) motivates keeping edit history and feedback. [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) motivates tracking executable artifacts and resource costs alongside quality. These reports inform interfaces only. [AgenticEvolve](https://arxiv.org/abs/2610.31326) motivates the distinction between one-shot variation and persistent island conversations.

[ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) exposes rich migration and parent policies. [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) offers MAP-Elites and model ensembles. Either could own an entire run. A small native loop keeps the accounting transaction and the private evaluation boundary under one controller. Selection is isolated from proposal and execution. Pairwise dominance works for small archives. Consider [pymoo](https://pymoo.org/algorithms/moo/nsga2.html) for larger populations requiring diversity pressure.

[OpenHands](https://github.com/OpenHands/software-agent-sdk) provides conversations and remote workspaces for general coding. Integrate through a restricted runtime with metered calls and isolated tools if full shell workflows are needed. The built-in runtime only handles candidate proposals and bounded tools. [LiteLLM](https://docs.litellm.ai/docs/) can sit behind the compatible HTTP endpoint to translate vendor protocols.

Local clients → SQLite queue → asyncio island pool → proposal → isolated Python worker → trusted host scoring → transactional checkpoint. A local OS lock gives one scheduler ownership per experiment. SQLite serializes cross-run budget reservations. The runtime sees development feedback only. Final reports stay outside selection and conversation history.
