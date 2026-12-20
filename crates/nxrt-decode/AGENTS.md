# nxrt-decode

Follow the repository [rules](../../RULES.md).

## Owns
- Row snapshots, logits ownership and backend-independent proposal execution over injected graph executors. Resolve graph bindings through Mobius. Keep cache commit and rewind here.
- Shared incremental decode contracts and process-wide stage profiling for Native and reference executors.

## Does not own
- Session construction, backend selection, model recognition, HTTP transport or device kernels.

## Dependency boundary
- GenAI support library. Use the runtime configuration snapshot and the tracer clock. Keep executor implementations, ORT and Engine out of production dependencies.
