# Serving models with NXRT

For a local server, start with the [CLI](../../crates/nxrt-cli/README.md).
To build your own service, use the [Rust serving API](RUST_SERVING.md).
A direct SDK client can run a model without a server.

## Find a request contract

| Task | Guide |
| --- | --- |
| Select a model, manage cached files or configure presets | [Model management](MODEL_MANAGEMENT.md) |
| Send chat, completion, embedding or infill requests | [Request compatibility](LLAMA_CPP_COMPATIBILITY.md#request-compatibility) and [API keys](LLAMA_CPP_COMPATIBILITY.md#api-keys) |
| Transcribe a complete recording | [File transcription](TRANSCRIPTION.md) |
| Exchange audio and events over a WebSocket | [Realtime sessions](REALTIME.md) |
| Score documents or images against a query | [Reranking](RERANKING.md) |
| Evaluate a declared decision head | [SystemOne](SYSTEMONE.md) |
| Select adapters globally or per request | [LoRA serving](LORA_SERVING.md) |
| Interpret generated token scores | [Probability reporting](../genai/TOKEN_PROBABILITIES.md) |
| Compare video job and synchronous protocols | [Public usage contracts](../architecture/decisions/usage.md#one-model-several-protocols) |

## Follow a request

```mermaid
flowchart TD
  A["HTTP or WebSocket client"] --> B["nxrt-server route and protocol checks"]
  B --> C["nxrt-serving model and worker selection"]
  D["Custom Rust service"] --> C
  C --> E["Engine on its owner thread"]
  E --> F["Declared workflow or task execution"]
  F --> G["Outputs and committed state"]
  G --> H["Caller handles streaming, jobs or replies"]
```

This is the shared execution path for managed inference. Administrative
routes can return without executing a model. See [parallel serving](PARALLEL_SERVING.md)
for worker counts, [state management](../state/README.md) for histories,
and [health and release telemetry](RUST_SERVING.md#runtime-health-and-release-telemetry)
for diagnostics. The [Model Host design](../architecture/decisions/hosting.md)
covers the proposed extension to general SDK clients.

## Check llama.cpp compatibility

Use the [protocol guide](LLAMA_CPP_COMPATIBILITY.md) for current behavior
and [metrics](LLAMA_CPP_METRICS.md) for the Prometheus surface. The two
generated inventories answer different questions.

| Question | Evidence | Check from the repository root |
| --- | --- | --- |
| Is a handler registered for this pinned upstream route? | [Endpoint matrix](LLAMA_CPP_ENDPOINT_MATRIX.md) | `python3 scripts/audit_llama_server_routes.py --check` |
| Which assertions cover it and what remains untested? | [Behavior matrix](LLAMA_CPP_BEHAVIOR_MATRIX.md) | `python3 scripts/audit_llama_server_conformance.py --check` |

Both checks read source. A runtime claim needs a passing run for the
relevant revision and configuration. When changing the inventories, update
the inputs and regenerate with `--write`. Keep earlier milestones in the
[server archive](../archive/README.md#server).
