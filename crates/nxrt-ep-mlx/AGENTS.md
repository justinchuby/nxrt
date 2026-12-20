# nxrt-ep-mlx

Follow the repository [rules](../../RULES.md) and the [Metal verification instructions](README.md).

## Owns
- Apple Silicon MLX capability checks, private partition conversion and optimization, regional lowering, compilation, Metal kernels and execution.
- The MLX side of Native arena, backing, synchronization and semantic-state contracts. Keep each claim valid for every execution path that can serve it.

## Dependency boundary
- Use workspace API types, IR and tracing. Share operator semantics in `nxrt-ep-ops` and ABI contracts in `nxrt-ep-api`.
- Keep session policy, model loading and other providers outside this crate. `nxrt-session` and `nxrt-ep-cpu` are test dependencies only.
- Preserve upstream provenance and notices when updating MLX sources or the scoped allocator patch.
