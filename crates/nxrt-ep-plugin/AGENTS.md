# nxrt-ep-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Run the provider’s preparation and custom passes on private proposals. Check executability and the source boundary before publishing a rewrite. Retain the last admitted graph when a later proposal fails admission.
- Outbound adapter projecting any nxrt `ExecutionProvider` through the standard ORT plugin-EP C ABI (plus versioned `nxrt` extensions) for dynamic cdylib loading.

## Does not own
- Concrete operator kernels, session orchestration, or GenAI policies.

## Dependency boundary
- EP ABI export layer; depends downward on `nxrt-ep-api`, `nxrt-ir`, `nxrt-memory-api`, `nxrt-optimizer`, `nxrt-shape-inference`, `nxrt-tracer` and `nxrt-api`. Must not depend on `nxrt-session` or `onnx-genai-*`.

## [Fusion target](../../docs/architecture/FUSION.md)

Bridge only explicitly offered fusion diagnostics. Negotiate the extension
version separately from normal EP loading. Scope controls and reports to the
correct instance and keep plugin-owned data within its documented lifetime.

Read the global fusion options key only when a fresh provider explicitly
declares it. Keep ordinary session options provider-prefixed. Never mutate
a factory-shared device context to install session-specific controls.

Require a private replacement and an unscoped graph kernel for packed
Device rewrites, including self-contained ONNX calls. Verify every source
overload, owned byte range and final operand route independently of any
Rust runtime artifact.

Rebind an already lowered owned Device call only on explicit EP opt-in.
Require the whole single-call boundary, original initializer routing and
an unscoped graph kernel. Keep staged partitions and source contractions
on their existing admission paths.

Allow an opted-in strict Device factory to declare a diagnostics catalog.
Own its registration in each fresh adapter. Discard capability stages and
publish accepted rewrites only after every partition and weight binding
in the Compile call succeeds.

## Module boundaries

Keep the compute callback orchestration separate from placement, input staging, scratch and output materialization. When adding a compute source, include it in `COMPUTE_SOURCES` so FFI accounting and scratch audits cover the same implementation. Keep the original callback names and calling conventions. Run both audits when moving code.
