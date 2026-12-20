# nxrt-ep-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Run the provider’s preparation and custom passes on private proposals. Check executability and the source boundary before publishing a rewrite. Retain the last admitted graph when a later proposal fails admission.
- Outbound adapter projecting any nxrt `ExecutionProvider` through the standard ORT plugin-EP C ABI (plus versioned `nxrt` extensions) for dynamic cdylib loading.

## Does not own
- Concrete operator kernels, session orchestration, or GenAI policies.

## Dependency boundary
- EP ABI export layer; depends downward on `nxrt-ep-api`, `nxrt-ir`, `nxrt-memory-api`, `nxrt-optimizer`, `nxrt-shape-inference`, `nxrt-tracer` and `nxrt-ort-sys`. Must not depend on `nxrt-session` or `onnx-genai-*`.
