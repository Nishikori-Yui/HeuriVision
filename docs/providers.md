# Model connections

The default mock provider uses 8 simulated input and 4 simulated output tokens per proposal. The compatible adapter accepts a chat-completions base URL on a local machine, a remote server or a LiteLLM proxy. It appends /chat/completions. Configure the controller process with the environment variable named by key_env. Omit key_env for unauthenticated local endpoints.

Example fragment for a user-managed zero-cost local service:

```yaml
providers:
  - kind: compatible
    base_url: http://127.0.0.1:8000/v1
    model: replace-with-served-name
    key_env: HV_MODEL_KEY
    parameters: {temperature: 0.2}
    max_tokens: 1024
    input_per_million: 0
    output_per_million: 0
limits:
  worker: docker
```

Set both rates in USD per million tokens before using a paid endpoint. Provide a positive budget.cost for billed use. Multiple entries are assigned to islands by index modulo the provider count. The dashboard stores the provider object without the YAML list wrapper. Credentials are resolved per request. Never put literal keys in a profile. Allowed parameters are temperature, top_p, seed, reasoning_effort, frequency_penalty and presence_penalty. Set a model seed explicitly if supported.

The response must include choices[0].message.content and usage. Input and output totals include cached and reasoning subsets for compatible responses. Separate cache read and creation counts are added when reported outside input. The ledger uses the larger of reported total and input plus output. Missing usage fails the attempt and retains the reservation. Billing currently uses two flat rates including cached and reasoning tokens.

## Additional transports

Register a class implementing Completion from heurivision/provider.py in an installed package.

```toml
[project.entry-points."heurivision.providers"]
custom = "my_package.transport:Transport"
```

Implement async complete(self, p, prompt, seed) returning (source_text, normalized_usage). Use normalize to translate usage or supply equivalent nonnegative integer input, output, cached, reasoning and tokens fields. Honor max_tokens and allow cancellation. Implement a single metered request per call. Configure kind as custom and supply the same model, URL and rate fields. Restart the controller and check hv providers. Use an in-memory transport for tests.
