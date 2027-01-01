# nxrt-serving

Follow the repository [rules](../../RULES.md), especially the layer boundaries in rule 7.

## Owns
- Host offline SDK selections on resident workers. Coordinate per-generation admission, cancellation and drain independently from HTTP and shared resource identity.
- Bind serving cache and download limits to the shared nxrt-hub repository admission rules.

- Admit self-contained managed workflows through the ordinary model registry and driver. Bind serving prompts, tool protocols and sampling contracts to the same selected assets that reach the owner.

- Create independent Native workers through the Engine factory. Share the server memory authority and keep mutable sessions on their owner threads.
- Transport-independent model discovery, cache publication, lazy loading, warmup, eviction and shutdown.
- Engine owner threads, worker selection, admission and backfill, session placement and leases, cancellation, streaming and execution snapshots.
- Select a local branch under leases for the destination, every intermediate and any live leaf. Keep the path in one registry on one worker. Keep exact local pins on the owner thread. Capture under the source lease. A pinned leaf needs no live lease. Release retained data on final drop or worker exit. Engine validates versions, ancestry and all state participants before publishing.
- Publish local forks on the worker holding the live lease or the retained pin. Keep the pin in its original registry. For a portable checkpoint fork, pass the source lease to the peer through private restore and publication. Keep registry decisions synchronous and release unpublished children before reporting refusal.
- Detach an idle session only under its live lease. A parked checkpoint owns the cut without reserving a name or worker. Resume through non-evicting publication. After model reload require the same key and funding domain, let Engine validate content and bind the new instance.
- Let Engine stage and restore portable session transfers. Keep source fencing, branch rights, binding publication, and retirement under serving leases.
- Publish recovery on the destination worker. Only the restored point follows placement, even if its caller disconnects. Across reloads require either a parked cut or the exact registered revision and proof that its worker failed and exited. Keep the same model key, funding and Engine identity checks.
- Shared generation defaults, request preparation, tool constraints, multimodal contracts and realtime state transitions.

## Does not own

- HTTP/JSON response envelopes, SSE, WebSocket framing, CLI flag parsing, authentication or deployment policy.
- Model format parsing, tensor execution or provider-specific device allocation. The cache owns file access and transfer quotas. Model I/O selects artifact roles and validates their contents.

## Dependency boundary

Use `onnx-model-package` directly for package selection and `nxrt-tracer` for profiling. Keep the serving layer independent of ORT execution and bindings.

Production dependencies flow down to Engine, Model I/O and shared policy crates. Applications consume this library through public Rust APIs. Keep HTTP fixtures behind test-only configuration. Leave deployment-specific provider selection with the caller.

Keep command and preset configuration Native. Expose device selection without a decoder switch. Run ORT comparisons in dedicated reference tests.

## Module boundaries

Keep registry loading, reload and shutdown transitions under the same registry owner. Group driver admission tests by lifecycle event, keeping worker, backpressure and delivery fixtures reusable. Keep transport details out of these modules.
