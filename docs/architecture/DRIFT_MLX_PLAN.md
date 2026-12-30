# Drift and MLX compilation and verification

This work starts at d2a5994f3. Both providers consume the shared ONNX
recognizers and registration protocol in [Fusion](FUSION.md). Each owns its
physical representation, schedule, compilation and diagnostics. Neither
provider depends on the other.

## P0. Capability inventory

| Problem | Drift source | MLX source | Transfer or constraint |
|---|---|---|---|
| Graph preparation | drift/graph/prepare.rs | plan_builder/optimize.rs | Finish private mutation before indexing the graph. |
| Ownership | nxrt-optimizer/src/selection.rs | plan_builder.rs and regional.rs | Reserve only closed regions. Stage diagnostics until acceptance. |
| Compilation | drift/builder.rs | compiled.rs and regional.rs | Separate plan construction from emission. Keep opaque library decisions opaque. |
| Packed projection, router and MoE | drift/graph/group.rs and operators/packed_matmul.rs | ops/quant.rs and plan_builder | Retain grouped certification, rounding boundaries and codec checks. A provider may reject an unsupported control. |
| Attention and cache | drift/graph/scatter_pairs.rs and operators/attention | ops/attention.rs and ops/paged_attention.rs | Check both index origin and visible range. Never infer alias rights from shape. |
| State lifetime | drift/graph/transfer.rs | shadow.rs and host_alias.rs | Reuse only with owner and completion evidence. An asynchronous path needs a separate lifetime proof. |
| Shape changes | SymbolicGraph | compiled.rs | Reuse specialization only when geometry, constants and boundary contracts agree. |

Paths are relative to each provider’s src directory except for shared optimizer files. Capabilities describe code paths, not comparative speed.

## P1. Drift

Split graph preparation, typed decisions, binding, emission, specialization
and tests. Preserve topological order and staged publication. Make the boundary
between selected regions and emission explicit. A choice dependent on an
emitted tensor remains conditional until the builder accepts it. Compare
terminal programs, exposed outputs, direct compiler controls and fallbacks.

## P2. MLX

Apply the same commit discipline to packed lowering and regional selection.
Record observable execution paths separately from the plan's operator list.
A prepared closure is insufficient evidence of execution. Fallback, rejected
compilation and unavailable observations must never justify a speedup.
Do not expose inferred internal MLX compiler kernels.

## P3. Cross-provider verification

Transfer mechanisms where contracts agree. Check the two providers separately
on the same device, build settings and inputs. Use the default tq queue, keep
tracing separate from timing and interleave warm candidate and baseline runs.
Check an unaffected control. Compare median changes to same-arm variation.
Report ambiguous measurements, unavailable assets and unsupported routes.
Cover single-token and multi-row projection, attention at short and long
contexts, grouped experts, convolution and audio. Qualify end-to-end dense
and Qwen4 workloads independently of operator fixtures. Require output parity
and active execution evidence before interpreting timings. Preserve existing
fast paths when a replacement lacks evidence.

## Implementation and regression checks

Drift now constructs a [LoweringPlan](../../crates/nxrt-ep-drift/src/drift/graph/plan.rs)
using one capability snapshot and one shared topological index. The plan owns
typed per-anchor decisions for projection, gate, recurrent, routed and state
patterns. Discovery cannot allocate an executable input or emit a shader.
The [emitter](../../crates/nxrt-ep-drift/src/drift/graph/emission.rs) visits
anchors in the original order. Each step dispatches its typed operation.
A physical layout check can still decline a specialization. The plan's selection guards also apply to
late upgrades. [Execution](../../crates/nxrt-ep-drift/src/drift/graph/execution.rs)
owns specialization buckets, retained mappings and calls to the backend.

MLX now reuses the regional producer map for packed deferral and host-shape
analysis, and skips construction of packed routing indexes on graphs without
a packed decoder. [ExecutionProof](../../crates/nxrt-ep-mlx/src/fusion.rs)
qualifies a partition's first successful invocation. A failed optimized
rewrite, an unused certificate or a region replayed eagerly is insufficient
to verify a compiler choice. A retry resets the recorded ranges and handlers.
The route describes the outer execution path. A region inside eager execution
also contributes its half-open node range. A fully compiled library closure
can conceal individual handler decisions. These remain unverified unless
the provider supplies direct evidence.

On Apple Silicon with the scoped MLX SDK and the Metal backend installed,
build the diagnostic CLI and plugin and run the positive and negative probes.

```sh
cargo build --release --locked -p nxrt-bench -p nxrt-ep-mlx \
  --features ablate-drift,nxrt-ep-mlx/fusion-ablation
tq run python3 scripts/check_fusion_registry.py \
  --bench target/release/nxrt-bench \
  --mlx-library "$PWD/target/release/libnxrt_ep_mlx.dylib"
tq run cargo test --locked -p nxrt-ep-mlx --features fusion-ablation \
  --lib -- --test-threads=1
tq run cargo test --locked -p nxrt-ep-drift --features fusion-ablation \
  --lib metal_direct_projection_reports_only_emitted_work -- --ignored
```

Set NXRT_ML_DRIFT_BACKEND_LIBRARY to the trusted Metal backend for the
last command. A pure Swish partition exercises the standard activation
rewrite and the inactive regional control. A mixed boundary fixture in
regional.rs verifies capture of the Add and Relu range on a real GPU.

## Ordered lowering follow-up

1. Move region legality, private input proofs, ownership and transactional
   upgrades into the optimizer. Keep kernel names, ordering and dispatch policy
   in the providers. Exercise the same constraints on the CPU attention
   normalizer and on MLX deferred packed chains with named, slotted inputs.
   Reuse boundary visibility for CUDA half-weight and residual RMS rewrites.
2. Keep tentative matches local to Drift discovery. Resolve compound matches
   before freezing one ordered stream of typed steps. Borrow the immutable
   prepared graph for ports. Separate binding layouts from per-step decisions.
3. Emit by operation, preserving late layout checks and reservations. Preserve
   a smaller plan when an upgrade loses. Propagate backend errors. Publish
   diagnostics only after compilation and qualify MLX choices on execution.
4. Compare release builds against 4afda009d in the default tq queue. Check
   output bytes, reported plans and both active and inactive controls. Exercise
   the same shapes in interleaved runs with one unaffected control. Investigate
   repeatable slowdowns before merging. Keep timing separate from tracing.
