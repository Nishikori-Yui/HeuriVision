# Model connections

The default mock provider uses 8 simulated input and 4 simulated output tokens per proposal. The Responses adapter accepts an OpenAI Responses API base URL on a local machine or remote server and appends /responses. The compatible adapter accepts a Chat Completions base URL or LiteLLM proxy and appends /chat/completions. Configure the controller process with the environment variable named by key_env. Omit key_env for unauthenticated local endpoints.

For the OpenAI API, use the Responses provider with https://api.openai.com/v1 and set key_env to OPENAI_API_KEY. The adapter uses standard Bearer authentication and sends the Responses request body. Credentials are resolved per request and are excluded from run snapshots, candidate records, artifacts and reports. The live verification driver checks the available model list before it sends an inference request.

The bounded acceptance driver uses the fixed Agent runtime. FixedSequenceAgent runs the synthetic tool contract in a deterministic order and is intended for framework verification. It is not a research strategy. It validates the same Scheduler, Tool Registry, Worker, Candidate Registry, Artifact Store and final evaluation paths used by other Agent runtimes.

For a one-off local check, scripts/verify_agent.py accepts --prompt-api-key. It reads the credential with terminal echo disabled and keeps it in process memory for the command lifetime. It does not save the value to a configuration or report.

Example fragment for a user-managed zero-cost local service:

```yaml
providers:
  - kind: responses
    base_url: http://127.0.0.1:8000/v1
    model: replace-with-served-name
    key_env: HV_MODEL_KEY
    parameters: {temperature: 0.2}
    max_tokens: 1024
    input_per_million: 0
    cached_input_per_million: 0
    output_per_million: 0
limits:
  worker: docker
```

Set both rates in USD per million tokens before using a paid endpoint. Provide a positive budget.cost for billed use. Multiple entries are assigned to islands by index modulo the provider count. The dashboard stores the provider object without the YAML list wrapper. Credentials are resolved per request. Never put literal keys in a profile. For Responses, allowed parameters are temperature, top_p, reasoning_effort and stream. Chat Completions additionally accepts seed, frequency_penalty and presence_penalty. Responses requests default to SSE streaming, set stream to false when an endpoint only supports JSON. Set a model seed explicitly when the selected protocol supports it.

Responses requests use input_text, max_output_tokens, store=false and optionally reasoning.effort. The adapter accepts JSON or SSE, returns only completed assistant output text and excludes reasoning and commentary. Usage is normalized from input_tokens, output_tokens, cached input and reasoning output counts. Chat Completions must include choices[0].message.content and usage. Input and output totals include cached and reasoning subsets for compatible responses. Separate cache read and creation counts are added when reported outside input. The ledger uses the larger of reported total and input plus output. Missing usage fails the attempt and retains the reservation. Billing uses configured input and output rates. Cached input can use cached_input_per_million, defaulting to the input rate. Reasoning tokens are included in output tokens. These estimates do not model provider-specific discounts.

## Additional transports

Register a class implementing Completion from heurivision/provider.py in an installed package.

```toml
[project.entry-points."heurivision.providers"]
custom = "my_package.transport:Transport"
```

Implement async complete(self, p, prompt, seed) returning (source_text, normalized_usage). Use normalize to translate usage or supply equivalent nonnegative integer input, output, cached, reasoning and tokens fields. Honor max_tokens and allow cancellation. Implement a single metered request per call. Configure kind as custom and supply the same model, URL and rate fields. Restart the controller and check hv providers. Use an in-memory transport for tests.

## DeepSeek official endpoint

The live fixture configuration uses kind compatible, base_url https://api.deepseek.com, model deepseek-flash and key_env DEEPSEEK_API_KEY. It sends Chat Completions requests. The same endpoint also accepts the existing Responses adapter. Responses supports JSON and SSE through the stream parameter. Current protocol and model details are published in the official documentation. [DeepSeek API documentation](https://api-docs.deepseek.com/quick_start/pricing)

An OpenAI-compatible channel can be configured without changing the core runtime. Put its credential-free base URL in BASE_URL and its credential in API_KEY, then use --channel with scripts/verify_agent.py. Select compatible for a /chat/completions channel and responses only when the channel implements /responses. The controller never writes these values into run configuration or workspaces.

For Chat Completions, parameters.thinking accepts an object with type enabled or disabled. Thinking mode can also set reasoning_effort to low. For Responses, reasoning_effort none disables thinking and low enables it. Provider reasoning content is excluded from candidate source and session messages. [Thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)

DeepSeek prompt_cache_hit_tokens is a subset of prompt_tokens. The normalizer records it as cached without adding it to input or total tokens. Reasoning tokens are a subset of completion tokens. Request events retain raw_usage alongside normalized counters and the configured cost estimate. The fixture example uses USD per million token rates of 0.3 for uncached input, 0.006 for cached input and 1.2 for output. These are the peak prices checked on December 30, 2026. Off-peak prices are half those rates. Update the configuration when pricing changes. [Official pricing](https://api-docs.deepseek.com/quick_start/pricing)

Each inner request reserves its own prompt and output allowance before dispatch. A completed response, usage settlement and reply checkpoint are saved together. Recovery reuses the saved reply. A dispatched request with unconfirmed usage retains its allowance and is not automatically sent again. Chat Completions truncation and missing assistant text fail with known usage attached when the endpoint supplies it.
