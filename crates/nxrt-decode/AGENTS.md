# nxrt-decode

Follow the repository [rules](../../RULES.md).

## Owns
- Shared incremental decode contracts and process-wide stage profiling for Native and reference executors.

## Does not own
- Session construction, backend selection, model recognition, HTTP transport or device kernels.

## Dependency boundary
- GenAI support library. Use the runtime configuration snapshot and the tracer clock. Keep executor implementations, ORT and Engine out of production dependencies.
