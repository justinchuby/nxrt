# nxrt-ort

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- ReferenceSession for a selected graph. Own one ORT forward and cache rewind. Leave prompt rendering, token selection and generation loops to validation clients.
- Delegate device-side sampling to nxrt-cuda-sampling. Retain captured buffers through every synchronous reduction.
- Safe Rust adapter over ONNX Runtime (`nxrt-ort-sys`) for ORT-backed inference, I/O binding, and ORT allocator integration.
- Captured ORT input updates and transfer ordering; raw CUDA operations come from `nxrt-cuda-memory`.

## Does not own
- Workflow package loading and program orchestration. Test clients construct individual reference sessions and retain their environment.
- Shared provider descriptors. Use nxrt-runtime-config and check build support at the ORT append boundary.
- Workflow assets. Reference sessions supply port contracts to nxrt-model-io and retain their own execution resources.
- Batch protocols, proposal port defaults or draft state. Adapt reference sessions to the shared execution traits.
- Proposal head graph recognition. Use Mobius port contracts for reference runs.
- Package selection or discovery. Ingress clients use `onnx-model-package` directly.
- Stage timing and trace storage. Use the shared `nxrt-tracer` registry so reference and Native instrumentation have identical semantics.
- New GenAI product logic that duplicates `nxrt-engine` (sampling, speculative policies, memory governance should converge in shared crates rather than forking here).
- Native nxrt execution or graph optimization logic.

## Dependency boundary
- GenAI backend adapter; depends on `nxrt-ort-sys`, `nxrt-tracer`, `nxrt-decode`, `nxrt-mobius`, `nxrt-metadata`, `nxrt-model-io`, and memory APIs. Must not depend on `nxrt-engine`.
