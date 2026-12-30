# nxrt-ep-mlx

Follow the repository [rules](../../RULES.md) and the [Metal verification instructions](README.md).

## Owns
- Apple Silicon MLX capability checks, private partition conversion to opset 29 and optimization, regional lowering, compilation, Metal kernels and execution. Implement only opset 29.
- The MLX side of Native arena, backing, synchronization and semantic-state contracts. Keep each claim valid for every execution path that can serve it.

## Dependency boundary
- Keep raw MLX bindings and native virtual function adapters in `nxrt-mlx-sys`. Implement custom primitives, shape rules, caches and scheduling in Rust. Store shader sources under `src/metal`.
- Use workspace API types, IR and tracing. Share operator semantics in `nxrt-ep-ops` and ABI contracts in `nxrt-ep-api`.
- Keep session policy, model loading and other providers outside this crate. `nxrt-session` and `nxrt-ep-cpu` are test dependencies only.
- Preserve upstream provenance and notices when updating MLX sources or the scoped allocator patch.

## [Fusion target](../../docs/architecture/FUSION.md)

Declare private rules locally and expose them only in diagnostic builds.
Register regional and packed selections before installing certificates.
Preserve grouped-weight certification when a rule is disabled. Decline unsafe
expansion. Keep diagnostics opt-in and isolate reports across plugin instances.
