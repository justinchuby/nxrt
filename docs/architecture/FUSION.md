# Fusion target architecture

**Status — design target.** This document defines ownership and acceptance
criteria. The table tracks implementation progress. For working commands and
current behavior, see [EP graph preparation](EP_GRAPH_PREPARATION.md#measuring-fusion-on-identical-graphs).

**Share the tools and the registration protocol. Keep each private rule
with its provider.** An execution provider (EP) chooses which transformations
to run, in what order and under which numerical and hardware constraints.
First-party EPs follow the same conventions. Third-party EPs can use any
compiler or decline all of these tools.

| Concern | Current implementation | Target |
| --- | --- | --- |
| Private rule identity | Local provider catalogs and a [shared descriptor macro](../../crates/nxrt-optimizer/src/ablation.rs) | Each EP declares its rules next to their implementations |
| Shared math | Shared activation, normalization, projection and gate proofs in the optimizer | One portable proof and rewrite for each equivalent standard expression |
| Compiler fusion | Drift separates graph preparation, ownership checks and paired cache discovery from emission | Typed matches, explicit conflicts and validated plans before emission |
| Discovery | Enabled adapters and a versioned plugin callback with session-scoped reports | A diagnostics-enabled provider advertises its own rules and controls |
| Verification | The [inventory check](../../scripts/check_fusion_registry.py) checks local descriptors, external C discovery and CPU parity | Validate local registrations, optional discovery and actual execution decisions |

## Ownership and data flow

```text
Mobius or external model
        |
        v
source graph after ingress --------------------> next provider on decline
        |
        v
EP-private graph and caller constraints
        |
        +-- EP chooses portable rewrites
        +-- EP discovers compound and backend candidates
        +-- EP validates and selects a compatible plan
        |
        v
executable region with the original observable boundary
        |
        v
session placement and execution
```

The diagram follows one candidate. A provider may fuse as it claims a
region, use a private graph compiler or execute nodes directly. The session
preserves the source for other providers. Each EP chooses its private
version conversion, normalization and fusion order. Required ingress lowering and existing
folding limits retain their [current contracts](EP_GRAPH_PREPARATION.md).

| Owner | Responsibility |
| --- | --- |
| `nxrt-ir` | Typed graphs, generic patterns, use and capture indexing, rewrite primitives and mutation invariants |
| `nxrt-optimizer` | Portable expression proofs, standard ONNX rewrites, reusable compound matches and composable rule tools |
| `nxrt-ep-ops` | Optional preparation helpers that compose the caller's choice of conversion, folding, rewrites and admission checks |
| Concrete EP | Local registration, ordering, permitted precision, shape specialization, layout, conflict resolution, kernel selection and dispatch |
| `nxrt-ep-api` and `nxrt-ep-plugin` | Optional diagnostics contract and plugin bridge respectively, independent of the optimizer's Rust implementation |
| `nxrt-session` | Provider orchestration, boundary validation, placement, fallback and execution |
| `nxrt-bench` | Capability discovery, experiment isolation, parity checks and measurement |
| Mobius | Author the simplest valid standard graph and audit it with shared read-only recognizers in tests |

An EP may depend on shared tools. The optimizer has no dependency on an
EP, no private rule identifiers and no provider switch. The EP contract
layer needs no optimizer dependency. Keep registration data local even
when a benchmark links multiple EPs into one binary.

## Choose how to execute a region

**The selection point.** Each provider can offer a different representation of the same source work. Only selected work executes.

```mermaid
flowchart TD
  G["Validated source graph and observable effects"] --> A["Provider A offers"]
  G --> B["Provider B offers"]
  A --> P["Select legal source coverage including boundary costs"]
  B --> P
  P --> V["Validate selected boundaries and effects"]
  V --> S["Standard op"]
  V --> O["Private op"]
  V --> R["Direct region binding"]
  V --> C["Compiled partition"]
  S --> K["Eligible kernels and workspace"]
  O --> K
  R --> K
  K --> X["Prepared executable and guards"]
  C --> X
  X --> F["Fresh frame per invocation"]
```

**A region is a unit of optimization and execution. A private operator is
one possible representation of that region.** Choose independently per
region. These alternatives describe the architectural contract. They do
not require every EP to offer every path.

```text
source MatMul → Add → SiLU     shared recognition and legality checks
    ├─ direct dispatch         ordinary calls for the original operations
    ├─ typed private call      rewrite a private graph, then select kernels
    ├─ direct region binding   preserve source, bind covered work in the plan
    └─ compiled partition      provider compiler produces an executable
```

A direct binding can call one handwritten fused kernel or a short sequence.
Keep the original subgraph as the semantic definition. Associate the plan
with the exact source revision, covered operations, ordered ports, captures,
effects and guards. Reserve the region before suppressing individual
dispatches. An intermediate read outside the region must still get the
promised value and rounding. Publish it, shrink the region or decline.
A graph mutation invalidates the old binding. Rebuild from source.

Use a typed call when a rewritten graph needs to carry the contraction
independently. An emitted private node still needs a self-contained
definition under the roadmap below. A direct binding cannot excuse missing
semantics in a serialized replacement. A compiled artifact separately needs
compatible target and binding evidence. No shared region IR is required.

### Prove the path that ran

For a direct binding, compare the unchanged graph with an execution trace.
Verify exactly one execution of the covered work, including side effects.
Disable the binding and verify ordinary dispatch or another declared legal
cover. Test a second reader, overlap, stale revision and failed pre-submit
guard. Recover a legal cover before effects. Never repeat a submitted state
write to recover from a failure. For private calls, discard matcher state
and test reload. For compiled artifacts test invalidation. Keep all paths
subject to parity, attribution and release measurement. See [execution
lifecycle](decisions/execution.md) and [#6928](https://github.com/justinchuby/nxrt/issues/6928).

## Where a rule belongs

1. **Standard ONNX expression.** If a standard operator preserves the
   expression under the caller's constraints, put the recognizer and rewrite
   in the optimizer. Examples include Swish, Gelu, RMSNormalization,
   RotaryEmbedding, Attention and eligible MatMul with channel bias as Gemm.
   Respect the effective operator version, attributes, broadcasting, shape,
   precision and observable intermediate values. An EP can defer a rewrite.
2. **Reusable compound match.** For structures such as gate and up
   projections feeding SwiGLU, share a typed result containing operands,
   outputs, attributes, matched nodes and proven private edges. Consumers
   can inspect the match without changing the graph. The EP decides whether
   a packed kernel or several ordinary operations best implement it.
3. **Target-specific lowering.** Keep workgroup dimensions, packing,
   alignment, register or memory limits, device synchronization and kernel
   emission with the EP. Expose a direct dispatch choice through the same
   rule protocol even when no ONNX node changes.

These are ownership boundaries. An EP can inspect compound candidates before
a smaller rewrite, or defer expression sharing that changes reader counts.
A standard rewrite must preserve downstream opportunities. Test authored
high-level ONNX and imported decompositions together.

### Worked example — SiLU and Swish

For a private sigmoid output and the **same SSA input** on both branches,
the shared recognizer accepts either operand order.

```text
s = Sigmoid(x)          s = Sigmoid(x)
y = Mul(x, s)     or    y = Mul(s, x)
                |
                v
        Swish(x, alpha=1)     when legal
```

Equal shapes alone do not prove equal inputs. Preserve any sigmoid result
that is a graph output, captured by a subgraph or needed by another reader.
Respect the allowed opset range. Standard Swish requires opset 24 or a
compatible later revision. An earlier import requires an admitted private
conversion or an alternative implementation.

- **CPU** runs the optimizer's `LocalSwish` after projection preparation.
  FP32 and FP64 use node-local Swish at version 24. FP16 and BF16 retain
  the intermediate sigmoid store. This preserves the two rounding points
  in a decomposed expression. Authored Swish remains a single operation.
- **CUDA** must distinguish a decomposed FP16 or BF16 product that rounds
  the sigmoid before multiplication from a single activation that rounds
  once. Share the match. Preserve the intermediate rounding in lowering
  unless the caller explicitly allows the numerical change.
- **Drift** also recognizes `Mul(Sigmoid(a), b)`. Different inputs describe
  a two-input gated product. Keep both operands and verify broadcasting.
  Never rewrite this case to unary Swish based on shape alone.

For a following multiplication by an up projection, check the entire chain.
A legal Swish rewrite should still allow the EP to recognize SwiGLU and
then a packed gate/up kernel. Validate the final kernel or dispatch plan.
A smaller graph alone cannot establish a performance improvement.

## Pattern audit and regression coverage

| Expression | Shared implementation | Provider decision |
| --- | --- | --- |
| Sigmoid product | [Activation proof](../../crates/nxrt-optimizer/src/expression.rs) and [standard rewrite](../../crates/nxrt-optimizer/src/standard_fusion.rs) | CPU and Drift request a local Swish. CUDA retains its two-store narrow kernel. Drift checks broadcasting for distinct operands. |
| Swish followed by Mul | [SwiGLU expression](../../crates/nxrt-optimizer/src/recognition.rs) and the shared Swish attribute reader | AMDGPU compiles the same expression with its ORT boundary policy. CPU, CUDA, AMDGPU and Drift check unit alpha for kernels that require it. |
| GELU with Erf and LayerNormalization with Pow | The [portable matcher](../../crates/nxrt-optimizer/src/fusion/matching.rs) reuses the standard rules | Constant, epsilon, shape and dtype checks remain mandatory for the chosen replacement. |
| CastLike with known types | [Type resolution](../../crates/nxrt-optimizer/src/expression.rs) | Drift admits the source version and cast attributes before specializing. |
| Packed GEMM, L2 and state updates | Shared structural facts where the same algebra applies | Storage layout, intermediate rounding, private epsilon markers, update ranges and synchronization belong to the provider. |

Run `uv run scripts/check_fusion_patterns.py` alongside the registration
audit. The gate parses Rust source, extracts literal expressions and format
templates and fingerprints procedural matchers. It normalizes local bindings
and simple commutative Add and Mul expressions while retaining attribute names,
string values and domains. It cannot prove semantic equivalence across
different algorithms or predict arbitrary runtime-generated graphs. For example,
two private weight formats can share a gate expression while requiring
different layout checks. The Drift flat projection test follows both input
orders through local Swish and standard SwiGLU into the compound matcher.

## Registration and selection

Each first-party rule declares its stable local ID, human-readable name,
optional family, role and supported controls beside its implementation.
Qualify local IDs by provider namespace. List the shared passes that the EP
can actually invoke in its registration header. A parent needed only for
family selection has the `family` role and no standalone exact arm. A shared semantic family can span
providers without listing its members in the optimizer. Keep display names
independent of identity. Reject duplicate qualified IDs and ambiguous
selectors with an actionable diagnostic.

Register ordered pass lists, nested rewrites and compiler selections using
the same descriptor. The execution path and the diagnostic entry must
refer to the same rule. A direct compiler matcher checks selection before
it consumes a producer, installs a certificate or publishes a dispatch.
A later compilation phase that rediscovers the pattern respects the same
instance policy. Required lowering, ordinary cleanup and opaque vendor
optimization remain outside optional ablation.

For example, a QDQ MatMul can be discovered at a weight consumer or at
the trailing quantizer. Give each path its own ID and a common family.
An exact experiment can disable one path while leaving its alternative
eligible. A family experiment disables all advertised alternatives in
the selected provider. Unrelated instances retain their own defaults.

## Provider execution evidence

See [Drift and MLX verification](#drift-and-mlx-verification).
The benchmark imports the dynamic plugin report after the first successful
execution of each arm. MLX can choose a different route at Compute time.
Its diagnostics report the host-visible route, applied region ranges and
instrumented handler selections. A library-internal kernel without an
observable selection remains opaque.

## Selection across providers

The optimizer supplies ownership checks over one immutable revision. Providers
supply the schedule, candidate members, published ports and an enable callback.
Selection checks dependencies and external readers before calling that callback.
Only a successful reservation changes ownership. Upgrades inherit the consumed
nodes and published values of both participants. Keep the same skipped set for
the life of a selection.

The CPU Attention normalizer keeps the Attention anchor and publishes the
reduction result. Its discarded score and optional cache ports must remain
private. MLX already has ordered descriptors. Its packed decoder uses
`ChainSelection` to walk backward from a specific consumer slot. A duplicate
reader, external output, nested capture or out-of-order producer stops the walk.
A region change invalidates the chain before any producer can be skipped.
CUDA half-weight pruning and residual RMS matching take a snapshot of the
boundary with `exposed_values`. They recheck ordinary uses on the live graph.
Provider-specific weight, dtype and kernel tests stay in the provider.

## Drift compilation plan

[Preparation](../../crates/nxrt-ep-drift/src/drift/graph/prepare.rs)
borrows an unchanged graph or returns a validated private revision.
[Selection](../../crates/nxrt-optimizer/src/selection.rs) checks
candidate ownership and schedule order on that revision.
[Discovery](../../crates/nxrt-ep-drift/src/drift/graph/plan.rs) constructs
a typed plan before [binding ports](../../crates/nxrt-ep-drift/src/drift/graph/bindings.rs).
[Emission](../../crates/nxrt-ep-drift/src/drift/graph/emission.rs) consumes it
in order and resolves remaining choices requiring concrete tensors.

Each discovery family owns temporary typed candidates. The schedule uses the
shared topological positions to place the winning payloads directly into a
vector. An ordinary node needs no kernel payload. Compound projections carry
their participants together. A private step refers to a real operator in the
derived revision. A compiler-local proof retains the source anchor and
physical binding choices only for this compilation. Layout maps describe physical
values and retained inputs. The emitter sees no family candidate tables.
A late contraction rechecks ownership and can suppress a later step.
A declined specialization keeps its smaller route. An emission error aborts
compilation and discards staged observations.

The anchor is the node at which the dispatch runs. Every additional result visible outside
the candidate must be explicitly published.
[Paired cache discovery](../../crates/nxrt-ep-drift/src/drift/graph/scatter_pairs.rs)
groups compatible updates without mutating the schedule. The later write
can own the pair only when no reader needs the earlier result before then.
QKV and router upgrades check both smaller plans before removing either.
Specialized layout decisions and emission still live in the
[whole-graph compiler](../../crates/nxrt-ep-drift/src/drift/graph.rs).
Closed matches, compound upgrades and terminal lowering choices share the
same per-compilation policy. Upgrades validate the union of the smaller
regions at the replacement dispatch. The valid-token gather can inline
its proved index offsets while a shared Add remains available elsewhere.
An unpaired multi-row transpose remains on the original MatMul path.
A deferred Resize counts as fused only when convolution emits that variant.

A diagnostic build stages the entire compilation. The builder records its
ordered primitive calls, shader fingerprints and output bindings. Successful
compilation publishes these with the counters. Failure discards them together.
Fingerprints compare two arms within one process and are not persistent cache
keys. They describe the program submitted to the backend, not driver internals.

Keep these invariants across regional and whole-graph lowering.

1. **Prepare.** Resolve versions and concrete shape facts in the private
   graph. Preserve physical ports, packed weight identities and state
   boundaries. Respect rules that need the original optional input arity.
2. **Discover.** Match against one immutable graph revision. Record each
   candidate's rule ID, inputs, outputs, consumed nodes, shared readers,
   layout constraints, state effects and fallback. Discard stale matches
   after mutation. Numeric node IDs alone cannot establish provenance
   across graph revisions.
3. **Select.** Reject illegal layouts, escaping values, conflicting writers,
   invalid device limits and dependency cycles. Two candidates may share
   a read-only input. They cannot both consume the same private producer.
   Use deterministic provider priorities initially. A measured cost model
   can later account for launches, intermediate traffic and workspace.
4. **Validate.** Check that every live output has one producer, all external
   uses survive and the planned schedule preserves data and state ordering.
   Retain the last admitted graph on decline. A disabled packed rule must
   never force an unsafe expansion of the expert bank.
5. **Emit.** Bind layouts, buffers and dispatches from the selected plan.
   Derive skipped views from its ownership information. Keep allocation and
   execution out of mathematical recognition.

For example, a packed gate/up candidate and a standalone activation can both
need the gate output. If the combined kernel wins, it owns the activation.
If the combined kernel fails an alignment check, the smaller candidate and
ordinary execution remain available. A rejected proposal must leave all
producers intact. A snapshot of the selected plan should explain the choice.

## Optional diagnostics

Normal builds execute fusion without diagnostic enumeration, report storage,
locks or callbacks. The base EP trait and production plugin ABI remain
usable without any fusion infrastructure. First-party EPs provide a separate
opt-in diagnostic build. Third-party plugins may implement the same optional
extension using their own internal rule representation.

The extension should support the following sequence.

1. Discover a compatible extension version and its capabilities. Distinguish
   an absent extension, an unsupported control and an available empty set.
   Missing diagnostics leave normal inference usable.
2. Enumerate the provider's available descriptors for its current
   configuration. Enumeration alone proves neither a graph match nor a
   usable device kernel.
3. Apply exact or family selection to a fresh instance before preparation.
   Avoid process-global switches. Include selection in plan-cache identity
   or isolate caches so a disabled arm cannot reuse the baseline plan.
4. Return an instance-scoped report after compilation. Keep attempts,
   proposals, skips, rejections and committed selections distinct. Preserve
   plugin ownership and lifetime across the boundary. Copy report data
   before releasing its owner. Do not exchange Rust trait objects over FFI.

The benchmark discovers capabilities at runtime. A new private rule requires
no optimizer or benchmark edit. A new provider can still require build or
loading configuration. Removing a provider removes its private catalog with
it. Provider-specific transport details stay behind the optional extension.

## Migration and acceptance

1. Introduce provider-neutral descriptors and local registration. Move each
   provider's declarations and its CI coverage together. Keep the existing
   catalog check passing until local discovery covers the same paths.
2. Move duplicate standard rewrites into the optimizer, starting with Swish.
   Preserve tests for narrow rounding, multiple readers, captured values,
   older opsets, mixed providers and downstream compound matches.
3. Keep Drift ownership changes inside Selection. Compare accepted and rejected
   plans for overlapping candidates, graph outputs, shared views and state
   writers. Exercise both region compilation and whole-graph rediscovery.
4. Switch the benchmark to optional discovery. Test a provider without the
   extension, a provider with an independently defined rule and two concurrent
   instances with different policies. Remove the central private inventory
   and per-provider diagnostics adapters once the replacement is verified.
5. Gate first-party registrations in CI. Check duplicate identities, missing
   descriptors, stale entries, exact and family controls, mandatory
   steps and ordinary builds with diagnostics off. Exercise a real positive
   and negative graph. A source scan alone cannot prove a rule took effect.

For every performance comparison, clone the same graph, weights and inputs,
hold placement and numerical policy fixed and verify a plan difference and
output parity before timing. Compiler rules additionally require a changed
committed partition in two nonempty reports. Identical plans always fail
verification even if a candidate counter changed. Report unverified or unsupported
arms without a speedup. Use the [shared queue and benchmark procedure](EP_GRAPH_PREPARATION.md#comparing-plans)
for local measurements. Scope claims to the hardware actually tested.

## Drift and MLX verification

### Ordered lowering plan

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
4. Compare release builds against the parent revision in the default tq queue. Check
   output bytes, reported plans and both active and inactive controls. Exercise
   the same shapes in interleaved runs with one unaffected control. Investigate
   repeatable slowdowns before merging. Keep timing separate from tracing.

### Provider contracts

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

### Regression procedure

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

## Private operators and kernel selection

### Migration plan

1. Share exclusive slot, visibility and region boundary proofs in
   `nxrt-optimizer::selection`. Use the smallest applicable proof for each
   provider. Preserve provider-specific numerical and placement constraints.
2. Keep the source revision immutable. Lower accepted Drift regions to
   opset 1 nodes in `pkg.nxrt._private.drift` before binding. Keep physical
   storage views in the emitter. Expose external inputs and published results,
   including secondary state outputs. Retain source operations on decline.
3. Resolve revisions before choosing among implementations. Keep a provider's
   registration order deterministic. A rejected capability may fall through
   to the next implementation. A construction or execution error is final.
4. Test duplicate readers, nested captures, observable results, overlapping
   regions, unsupported revisions and alternative kernels. Compare release
   plans and output bytes against 3d88c522b. Use the default tq queue for
   interleaved timing. Require active and inactive ablation controls and
   isolate tracing from timing. Report unsupported hardware separately.

### Typed lowering roadmap

- P0. Define a checked operator view and a portable layout contract in
  `nxrt-ir`. Keep the wire representation in ordinary nodes and graph
  attributes. Preserve absent interior slots and default attributes.
- P1. Bind analysis to the borrowed revision. Let Selection return a closed
  replacement with explicit ports and an independently numbered definition.
  Consume the analysis before mutation and reanalyse after a rewrite.
- P2. Couple each registration to its decoded operator type. Check layout
  admission before selecting an implementation.
- P3. Give every semantic Drift contraction a private schema or an explicit
  ONNX body. A graph-local source ID cannot define semantics. Reopen a private
  program without the producing match cache, validate it and lower again.
- P4. Apply these contracts to first-party providers. Keep physical tiling,
  runtime ownership, eligibility and cost policy local.
- P5. Exercise malformed declarations, graph mutation, round trips, execution
  parity, isolated ablation and paired release performance before landing.

### Execution roadmap after lowering

Track [#6928](https://github.com/justinchuby/nxrt/issues/6928) alongside
P0–P5. Start with CPU MatMul → Add → Relu in
[`fused_gemm_parity`](../../crates/nxrt-session/tests/fused_gemm_parity.rs).
Follow the actual winning call through dispatch, workspace and completion.
Record each result against a revision. An open item stays open until its
evidence is linked. Each phase can land independently.

| Phase | Production change or decision | Required evidence |
| --- | --- | --- |
| P6 | Select implementation and storage together. Compare packing, layout conversion, launches, copies, synchronization, scratch and reuse at the original boundary. Keep deterministic EP ordering and explicit restrictions. | Show which kernel ran. Vary rows, strides, layout, workspace and competing offers. Exercise an escaping intermediate. Check capacity, alignment, aliases, write authority and completed readers before overwriting. Only a capability decline allows another candidate. |
| P7 | Identify invariant work still repeated by warmed NodePlan dispatch. Reuse the smallest stable decision in the existing executor. Keep current buffers, output requests, positions and dependencies in the invocation. | Compare warmed execution with direct calls to the same production kernels and any proposed prepared path. Hold precision, allocation policy and workers fixed. Separate worker coordination. Test changed addresses, stale revisions with reused IDs, guard misses before effects and bounded variants. |
| P8 | Check portability and decide whether to generalize. Preserve dynamic steps at routing or shape boundaries. Keep placement in Session and publication in Engine. | Cover dynamic rows, independent owners, state cancellation, an image workload and an available accelerator. Check disabled and no-op controls, placement fallback and completion on failure. Distinguish source binding, private reload and target-specific artifact invalidation. Mark unavailable devices unverified. |

For each experiment record commands, revision, features, hardware, parity,
cold preparation, first invocation, interleaved warm distributions, application
latency or throughput, peak and retained storage, misses and variants. Separate
diagnostic runs from release timing. Divide extra preparation time by positive
per-call savings to estimate break-even for short and resident uses. Remove
losing paths. A measured decision to keep current dispatch is valid.

Direct binding preserves the source and its exact revision. It cannot replace
the independent reload test for a semantic Drift contraction. Verify coverage
exactly once, including effects, and restore a legal cover before submission on
a guard miss. After submission keep owners until completion, even on failure
or cancellation. Never replay a state change as part of a retry.

### CPU projection lifetime evidence (#6928)

Compare 43b309f99 with the benchmark files from c7ec738e3 against
c7ec738e3 ([#6976](https://github.com/justinchuby/nxrt/pull/6976)).
Build both with Rust 1.100.1, default features and
`cargo build --release -p nxrt-session --bench workspace_loan`.
Save the two executables as A and B. On Apple M5 Ultra (Virtual), macOS
arm64, run the following script under one default `tq run sh` reservation.
Use the Session build and first execution fields. Exclude process launch,
graph generation and the direct-kernel setup between these intervals.
Each shape starts a new Session. Only the first shape starts a fresh process.

```sh
set -eu
export RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in $(seq 1 12); do
  for binary in ./A ./B ./B ./A; do
    echo "$binary"
    "$binary" --projection --smoke
  done
done
```

Each entry is a median over 24 sessions per arm in microseconds.
Form the sum within each session before taking its median.

| M × K × N | Build A → B | First call A → B | Sum A → B |
| --- | ---: | ---: | ---: |
| 1 × 64 × 256 | 7188 → 6819 | 128 → 112 | 7323 → 6924 |
| 16 × 64 × 256 | 2333 → 2348 | 123 → 96 | 2462 → 2434 |
| 1 × 512 × 1024 | 2328 → 2502 | 1201 → 1238 | 3535 → 3773 |

The two smaller shapes have no median startup penalty to amortize.
For the largest case the extra 238 µs divided by the separate warm
Session median saving of 1.143 µs suggests 209 additional calls.
The warm ranges overlap and startup totals span 3215–4720 µs for A
and 3055–6334 µs for B. Do not use this estimate as a dispatch threshold.

For a separate memory diagnostic run one ABBA sequence without
`--smoke`. Read `ps -o rss= -p PID` after Session windows 2–4 and
`wait4` at exit. At the largest case all three samples per process
agreed. Warm resident sizes were 29408 and 29328 KiB for A and 29376
KiB twice for B. Process peaks in order were 30179328, 30146560,
30146560 and 30097408 bytes. The process holds both direct and Session
fixtures. These samples cannot isolate retained allocator bytes or
establish an RSS saving from removing the intermediate.

### Combined provider controls (#6928)

Combine #6976, #6978, #6987, #6982 and #6991 on eb29d25ec.
Use the virtual Apple host above and the Metal backend at a575efa02.
Build the release bench with `--no-default-features --features ablate-drift`
and each plugin with `--features fusion-ablation`. Set
`NXRT_ML_DRIFT_BACKEND_LIBRARY` to the Metal library. Set Rayon,
Accelerate and OpenMP thread limits to one. Run under the default queue
with the release directory in `B`.

```sh
tq run python3 scripts/check_cpu_ablation.py --bench "$B/nxrt-bench"
tq run python3 scripts/check_drift_ablation.py --bench "$B/nxrt-bench" --library "$B/libnxrt_ep_drift.dylib"
tq run python3 scripts/check_mlx_ablation.py --bench "$B/nxrt-bench" --library "$B/libnxrt_ep_mlx.dylib"
tq run python3 scripts/check_drift_spatial_ablation.py --bench "$B/nxrt-bench" --library "$B/libnxrt_ep_drift.dylib" --runs 151
```

CPU passed 16 controls with 21 reloaded outputs (max absolute
difference 7.75e-7). Drift passed 161 controls and reloaded 89 outputs
(max 9.54e-7). The original 51 models have three routes each. The two
distance and six packed-row models require a single private call as the
complete active plan. They have no separate physical selector. Disabling
the source rule must remove the call, while replay with the rule disabled
must retain it. Both distance variants stayed within 2.99e-8. All six
packed-row controls were exact with repeated indices, a partial final
block, 2/4/8-bit data and either implicit or explicit zero points.
The original host registry run covered those 59 fixtures without a device.
The [shared projection checks](#drift-q8-projection-pairs) add five fixtures.

MLX passed 19 controls across seven rules. For the extended sweep build
`cargo test -p nxrt-ep-mlx --features fusion-ablation --test strict_session --no-run`
and append `--strict-session` with that executable to the MLX command.
The encoded-consumer reload test passed. Including its source banks
gave 375 cases. All 343 numerical comparisons were exact. The other
cases checked 29 unsupported disabled grouped implementations and
three empty operations with no dispatch.

Repeat the spatial command five times. Enabled / disabled median times
in µs across processes were 339 / 342 for ResizeConv, 295 / 282 for
channels-last Conv, 307 / 300 for channels-last ConvTranspose and
316 / 321 for GroupSwish. A 15-run ConvTranspose pilot showed 888 / 384.
The longer repeats ranged over 285–356 / 286–354. All four ranges
overlapped between arms. These controls verify placement and arithmetic
on small images. They do not establish a speedup or measure a full
image generation pipeline.

### Independent numerical references (#6928)

The [CPU](../../scripts/check_cpu_ablation.py) and [Drift spatial](../../scripts/check_drift_spatial_ablation.py)
checks evaluate public ONNX graphs using ONNX ReferenceEvaluator on
the same input arrays that go to the bench. The
[helper](../../scripts/ablation_outputs.py) serializes each reference
as a named TensorProto with inline raw bytes. Supply one
`--reference-output file.pb` per output in graph order. The
[bench](../../crates/nxrt-bench/src/bin/ablate/inputs.rs) checks the
name, dtype, dimensions and byte length. Each path must agree with the
reference and with its counterpart before warm samples start.
`reference_max_abs` reports the two independent errors. Private source
operators use the independent fixture expansions below.

Using the commands above with ONNX 1.24.0, a debug bench based on
9733b3f81 and virtual Metal, nine standard CPU cases with 12 outputs
had maximum absolute error 9.54e-7. Seven CPU cases with custom source
operators retained their differential and reload checks. The CPU
verification command also rejects incomplete or reordered references,
conflicting encodings and a wrong second output.

For Drift the three convolution cases matched exactly. GroupNormalization
followed by Swish differed by at most 1.64e-7 in each arm. The four
public node pairs survive in both plans. Each physical selection commits
once in a single partition, skips once in the disabled control, and
commits once again after serialization and fresh compilation. Replay
checks the original plan and output bytes. This exercises recompilation
of a public graph. It does not establish private-call reload or reuse of
a compiled device artifact.

Append `--baseline-library "$A/libnxrt_ep_drift.dylib"` to the spatial
command to compare two plugins with a fixed bench. The two plugin builds
used for the combined provider checks passed all four ABBA comparisons
under tq with `--runs 1`. This short run tests eligibility only.

#### Packed and narrow reference coverage

On 79e4e8b75 plus the reference changes, the CPU check expands the
fixture variants of Q8_0 and four-bit MatMulNBits to dense MatMul
in a copy of the source graph. It reads signed coefficients and the
binary16 scale header for Q8_0. It unpacks low nibbles first and
subtracts the implicit midpoint for MatMulNBits. Scales vary by row
and block. All 16 CPU cases passed with 21 reloaded outputs and
maximum reference error 9.54e-7. Earlier constant-scale fixtures
have different inputs and cannot be paired with these results.

Run the [Drift check](../../scripts/check_drift_ablation.py) above
without a filter, then with each of `--immutable-calls`,
`--terminal-math` and `--region-calls`. The independent graph expands SumSquares,
PermutedGate and Snake to standard operators. For projection pairs
it accumulates the long FP32 products in FP64. For narrow projections
and gates it computes Gemm and the gate in FP32, rounding back after
each operator. This prevents overflow of the intermediate FP16
exponential in the reference. The actual model on disk stays unchanged.

On virtual Metal with ONNX 1.24.0, the original three suites passed 161, 5
and 2 controls with 89, 5 and 26 reloaded outputs respectively.
All narrow projection and split gate controls required exact agreement
between enabled and disabled outputs. Independent comparisons for
those fixtures allow one adjacent finite FP16 or BF16 value. For example
the FP16 values −341.75 and −342 are adjacent. The projected GeGLU
reference also allows absolute error 4e-6 near the polynomial erf tail.
This bound was selected after observing a maximum nonadjacent difference
of 3.82e-6 on these fixtures. It is not a general model error guarantee.
The remaining main-suite reference differences were at most 9.54e-7.
The bench reports the explicit policy as `reference_tolerance`.
Independent tolerances never affect the fusion comparison, exact
reload or paired digests. CI evaluates these reference graphs and
checks finite typed shapes during fixture generation. GPU comparisons
still require the Metal run.

#### MLX encoded weight references

The [MLX checks](../../scripts/check_mlx_ablation.py) read the exact
source model and input files used by the plugin. ONNX TensorProto
decodes packed four-bit inputs and float8 formats. For the five
`gguf:f8_e4m3` fixtures, ONNX 1.24 lacks that format name. The
reference graph reads the same unscaled bytes as FLOAT8E4M3FN and
casts them to FP32. The model passed to the plugin remains intact.

Run the portable check with a fresh directory and Python with NumPy
and ONNX 1.24.0. No plugin is loaded by the host test.

```sh
export NXRT_MLX_ABLATION_FIXTURES=$(mktemp -d)
cargo test --locked -p nxrt-ep-mlx --test weight_reference -- --ignored --exact export_weight_references
python3 scripts/check_mlx_ablation.py --check-host "$NXRT_MLX_ABLATION_FIXTURES"
```

[Host export](../../crates/nxrt-ep-mlx/tests/weight_reference.rs) and
[strict Metal replay](../../crates/nxrt-ep-mlx/tests/strict_session.rs)
share [graph and input generation](../../crates/nxrt-ep-mlx/tests/weight_cases/export.rs).
The host gate checks all 356 basis-vector results against the CPU
decoder or the fixture arithmetic. It also evaluates the 19 base
graphs and checks their finite output signatures. Missing format pairs
or any numerical disagreement fail the gate.

On virtual Metal, a debug bench based on a35bc3689 with the combined
provider MLX plugin ran the extended `--strict-session` command above.
All 356 exported graphs and their input files matched the portable
export byte for byte. Across 375 cases, 343 enabled and disabled
outputs matched the independent reference with zero tolerance.
All 29 packed grouped active outputs also matched. Disabling their
kernel left DequantizePacked unclaimed, so no disabled result or
speed ratio exists. Three empty cases checked shape and absence of
dispatch only. These are fixture results, with no model speed claim.

### Comparing outputs across builds (#6928)

Two builds can both report zero error against their own disabled paths
while computing different answers. The [paired checks](../../scripts/ablation_outputs.py)
compare enabled outputs to enabled outputs across all trials, and
disabled outputs to disabled outputs. Each qualification digest includes
the ONNX type, rank, dimensions and Host bytes in output order. Hashing
runs after the timed samples. A different digest excludes that case from
speed comparisons even if the within-build tolerance passes. Inspect such
a change separately for numerical acceptability. The digests cover the
qualifying calls only.

Both executables must support `ablate --output-digest`. Use the same
build settings and input files. Set A and B to the baseline and candidate
release directories and configure the Metal library as above.

```sh
tq run python3 scripts/check_cpu_ablation.py --bench "$B/nxrt-bench" --baseline-bench "$A/nxrt-bench" --runs 51
tq run python3 scripts/check_drift_ablation.py --bench "$B/nxrt-bench" --library "$B/libnxrt_ep_drift.dylib" --baseline-bench "$A/nxrt-bench" --baseline-library "$A/libnxrt_ep_drift.dylib" --runs 51
tq run python3 scripts/check_mlx_ablation.py --bench "$B/nxrt-bench" --library "$B/libnxrt_ep_mlx.dylib" --baseline-library "$A/libnxrt_ep_mlx.dylib" --runs 51
```

A debug harness smoke check on the virtual Apple host at 142848249
plus this change used one sample per trial. Same-build CPU controls
covered 16 cases and 21 outputs. Drift `--terminal-math` covered two
cases and 26 outputs using the same build on both sides. Two MLX
plugin builds passed 15 numerical cases with a common bench. Three
empty cases and one unsupported control produced no ratios. These
checks qualify the harness only. Earlier timings lack this additional
cross-build evidence.

### Implementing a contraction

Use [typed views](../../crates/nxrt-ir/src/operator.rs) for fixed signatures
such as Drift's transposed product. For variable regions, use
`Selection::replacement` to build positional inputs, observable outputs and a
flat ONNX GRAPH attribute named `body`. Weights cross the boundary as inputs.
A bypassed producer is reconstructed in the body and can still have external
readers. Interior omitted slots stay in the body. An indexed graph attribute
takes precedence over a load-time inline copy.

[Drift's typed dispatch](../../crates/nxrt-ep-drift/src/drift/graph/fixed.rs)
contracts disjoint winners together. The schedule stores the replacement
node, with weights and live state on explicit ports. The EP decodes that
signature again at emission. For instance, a routed expert retains its
packed bank metadata, and sparse attention carries the index tensor and key
count. Layout-dependent upgrades use the same signature checks. A shared
expert edge may disappear only when the producer and writeback jointly
internalize a private result. Device bindings and scratch stay local.

The migration batch includes rounded projections, split and projected GLU,
rotary layout and its paired form, affine banks, packed scores, routers,
stream readout and writeback, grouped experts, sparse attention, recurrent
state, causal convolution and spatial kernels. Coverage of the implementation
does not establish a speedup or successful replay. Record those separately.

Use [layout analysis](../../crates/nxrt-optimizer/src/layout.rs) to test
alternatives while borrowing the graph. Drop it before rewriting. Offers
are possibilities and do not imply alias rights. Check capacity and device
addresses at binding. [Kernel registration](../../crates/nxrt-ep-api/src/registry.rs)
supports static slices and dynamic tables. For example, a typed family decodes
the call once and tests each implementation against its device context.
A provider with a descriptor stream can use the same ordered probes after
its own decoding. Count work only after successful emission.

## Acceptance plan after #6859

The baseline is a5a7306fe. Registration, an enum tag and a serializable
fallback graph alone do not establish independent lowering. Leave an item open
until its production call site, executable check and observed result are linked.
Record the tested revision, feature set, backend and skipped cases. A passing
aggregate suite cannot substitute for a missing rule-level check.

| Stage | Required proof | Baseline gap |
| --- | --- | --- |
| P0 | Decode fixed and variadic signatures with slots, defaults, revisions, dtype and checked layout constraints. Test malformed and round-tripped calls. | Typed views exist but most private calls only check the boundary. |
| P1 | Rewrite closed disjoint regions transactionally. Reject stale matches after mutation. Test shared readers, capture, aliasing and changed layout alternatives. | A borrowed analysis alone cannot invalidate detached replacements. |
| P2 | Resolve typed calls against layout and device facts. Test competing kernels, rejection, fallback and construction failure. | A tag comparison with unit context cannot select a physical variant. |
| P3 | Lower every Drift semantic family before emission. Serialize the result, destroy the source and proof cache, reload and execute without invoking semantic discovery. Compare outputs and dispatch. | The first implementation expands bodies and matches again. |
| P4 | Apply the same semantic contract to first-party EP fusions. Keep physical choices local and test them against conflicting candidates and unsupported hardware. | Shared helpers alone do not demonstrate adoption. |
| P5 | Verify active and inactive controls, numerical parity, plan evidence, compile cost and warm execution against the same base. Check documentation and review the merged diff. | Existing fixture measurements do not cover every family. |

### Provider coverage

Generate the inventory from each provider's own declarations with
`scripts.check_fusion_registry.audit()`. Include imported portable passes.
With the combined #6928 controls the counts of local and total entries are
AMDGPU 8/17, ANE 3/3, CPU 16/53, CUDA 22/41, Drift 87/105, MLX 8/22
and QNN 11/11.
These are inventory counts only. For each entry distinguish a semantic rewrite,
physical selection, required conversion, cleanup or diagnostic family. Link
the observed enabled and disabled paths for optional work. Required work needs
a rejection test. Family entries need coverage of their members.

Keep evidence with the owning provider. Shared infrastructure must have no
private name inventory. Hardware unavailable on the test host remains unverified.

### MLX descriptor binding (P2–P5)

The [plan builder](../../crates/nxrt-ep-mlx/src/plan_builder.rs) resolves
each node after QDQ, Lookup4 and packed discovery, including nested bodies.
The [binding](../../crates/nxrt-ep-mlx/src/registry.rs) borrows immutable
registrations from the provider's `KernelTable`. It holds the original
entry, selected implementation, optional encoded signature and revision.
The original entry supplies semantic state. A source MatMul can therefore
run PackedMatMul and still use its MatMul translation on a legal decline.
A direct PackedMatMul has only its private implementation and reports
unsupported geometry. No binding crosses serialization.

The [eight encoded signatures](../../crates/nxrt-ep-mlx/src/ops/weight_call.rs)
are selected during preparation. A matching binding skips the registry
scan during translation. A changed op, domain, revision or weight family
invalidates it. Ad hoc and suffixed alias descriptors retain ordinary
versioned lookup. The handler still checks live tensor geometry, routing
and device eligibility. Tests iterate registry entries, change each key,
drop source graph owners, check reconstructed bindings and run the
reloaded calls on Metal.

Use the same release bench, MLX build and strict session executable for
both plugins. Build the baseline A at 0246b3321 and candidate B with
`cargo build --release --locked -p nxrt-ep-mlx --features fusion-ablation`.
Run the following with the strict session binary described in the weight
tests below.

```sh
tq run python3 scripts/check_mlx_ablation.py --bench "$bench" \
    --baseline-library "$A/libnxrt_ep_mlx.dylib" \
    --library "$B/libnxrt_ep_mlx.dylib" --strict-session "$strict" --runs 51
```

All 375 cases retained their plans and rule counts in ABBA order.
343 timed cases had zero maximum absolute error between active and
disabled outputs within each build. The 29 grouped bank controls refused
disabled execution and three empty cases had no dispatch. Neither class
contributes timings. Candidate to baseline median time ratios across
the 343 cases were 1.0005 enabled and 1.0015 disabled. The corresponding
95th percentiles were 1.0395 and 1.0425.
Repeat every case exceeding 1.05 in either arm with 151 runs in
BAABABBA order, comparing medians of four samples per build. Across
these 17 cases the largest ratios were 1.0285 enabled and 1.0210
disabled (rounded). These measurements cover short operator fixtures.
They do not establish a change in full-model throughput or startup cost.

### GGML required operands (P2, P4)

The CPU registry reads the v1 input count from the same ordered roles as
[normalization](../../crates/nxrt-ir/src/ai_ggml/normalization.rs) and
[reduction](../../crates/nxrt-ir/src/ai_ggml/reduction.rs) lowering.
RmsNormMul takes X and W, RmsNormBack takes DY and X, and CountEqual
takes A and B. The other nine calls take X. For all twelve, the CPU
registry test checks one through three slots with and without a trailing
hole. The integration test `ggml_normalization_cpu` executes weighted RMS
through the session. Run `cargo test -p nxrt-ep-drift --test ggml_projection`
alongside the CPU and IR library suites.

### Qwen4 checkpoint comparison (P5, open)

Use the [independent reference](../validation/2026-12-05-qwen4-full-native/README.md)
and verify the three original Q4_K_M shards against its receipt. Build
the plugins as above, then run the following with the first shard in
`MODEL`, a fresh output directory `OUT` and the release directory `B`.
Use `ml_drift mapped` for Drift and `mlx none` for MLX. Set `LIB` to the
corresponding absolute plugin path. The mapped-only MLX attempt failed
on an unprepared StepWorkspace. No result is attributed to that route.

```sh
cargo build --locked --release -p nxrt-bench --features checkpoint,ablate-drift \
    --example native_checkpoint_probe
export RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 RUST_MIN_STACK=16777216
tq run "$B/examples/native_checkpoint_probe" --plugin "$LIB" "$EP" "$RESOURCES" \
    "$MODEL" "$OUT/run" 51539607552 16 100 200 300 >"$OUT/stdout"
python3 scripts/compare_checkpoint_logits.py \
    --reference-dir docs/validation/2026-12-05-qwen4-full-native/reference \
    --native-prefix "$OUT/run" --native-stdout "$OUT/stdout" --out "$OUT/comparison.json"
```

The probe records the requested plugin and counts compiled partitions.
Inspect `run.plan.json` for actual boundaries. Neither field establishes
that every operation ran on the device. The comparator checks all 248,320
values at each position, including the continuation forced with token 300.
Keep both tolerances at 0.0002. A failed comparison writes its report and
returns a nonzero exit code. The independent greedy IDs are 74 and 220.

With the same probe and runtime, compare the saved 0246b3321 plugins
with the f1be96b95 tree using the default FP16 KV. Compare both
`run.step{0,1}.f32` files with `cmp` and the ordered `plugin_partitions`
arrays in the plans. Both rows and boundaries matched exactly within
each EP. Both builds failed the independent numerical comparison.

| Plugin | Partitions / claimed nodes | Greedy IDs | Maximum absolute errors | Values outside tolerance |
| --- | --- | --- | --- | --- |
| Drift | 1 / 5206 | 74, 220 | 0.000864, 0.001529 | 5017, 37369 |
| MLX | 324 / 4669 | 126, 220 | 1.604725, 2.531476 | 247894, 248102 |

In separate diagnostic runs put `--kv-storage float32` before `--plugin`.
MLX produced 74 and 86 with maximum errors 2.771761 and 2.491521.
Before the reader fix below, both Drift builds rejected overlapping dispatch buffers before completing
prefill with FP32 KV. With default storage and `--fixed-attention` instead,
both MLX rows matched the original MLX bytes, including the first token
disagreement. See the [arithmetic controls](#packed-arithmetic-and-qwen4-reference-parity)
below for the separate activation and KV comparisons.

### Drift fixed-cache reader contract

The [layout analysis](../../crates/nxrt-ep-drift/src/drift/graph/analysis.rs)
checks every use of each flat FP32 cache. A single reader must consume
it only at K or V, with no past append and one result. Parse Attention
at the actual opset. An omitted mask, an empty mask slot or external
`nonpad_kv_seqlen` can all be legal. A cache reused as a different
argument of the same node still disqualifies that cache.

[Symbolic alias admission](../../crates/nxrt-ep-drift/src/drift/graph/execution.rs)
uses the same reader proof before offering an FP32 in-place binding.
Otherwise the ordinary BHWC input could remain live against the exact same
output span. Keep the backend disjointness check. The concrete compiler
still checks the actual backing, dimensions, axis and index geometry
before omitting the old input port. Packed K/V keep their dense word
descriptors.

Run the [host matrix and Metal test](../../crates/nxrt-ep-drift/src/drift/graph/tests_fixed_cache.rs)
with the Metal backend selected as above.

```sh
cargo test --locked -p nxrt-ep-drift --lib --features fusion-ablation tests_fixed_cache
tq run cargo test --locked -p nxrt-ep-drift --lib --features fusion-ablation \
    tests_fixed_cache -- --ignored --test-threads=1
```

The registered Metal case uses two independent 4 KiB scratch owners for
paired TensorScatter. It writes three rows, then one more on the same
addresses. It checks every K/V word, including the unused suffix, and
compares the causal output with uniform prefix means. The host cases
cover unsupported versions, extra readers, past append and aliasing the
cache through a query, mask or length slot. The existing ScatterElements
test covers a four-input masked reader.

Repeat the checkpoint procedure above with `--kv-storage float32` before
`--plugin`. After this change Drift completed the same 5,166-node partition
that previously failed the span check. The two greedy IDs were 74 and 220.
All 496,640 values passed at the original tolerances, with maximum absolute
errors of 0.00003433 and 0.00002789. With default FP16 KV the 5,206-node
partition and both raw rows were byte-identical to the preceding build.
Its numerical discrepancies remain open. These runs do not measure speed.

With FP32 KV and `--rollback-check`, accepting zero or one of two draft
tokens gave the same cursor as clean execution (5 and 6 respectively).
For each case, both continuation rows matched clean replay bitwise across
496,640 finite logits.

### Packed arithmetic and Qwen4 reference parity

The FP32 reference holds both activation arithmetic and KV storage at
FP32. The engine's default Q8 preference and FP16 KV are different
conditions. Use the same checkpoint, plugin setup and comparison above
with a fresh output directory per case. Insert both flags before
`--plugin` and omit the plugin arguments entirely for CPU.

```sh
tq run "$B/examples/native_checkpoint_probe" --packed-activation-arithmetic float32 \
    --kv-storage float32 --plugin "$LIB" mlx none "$MODEL" "$OUT/run" \
    51539607552 16 100 200 300 >"$OUT/stdout"
```

Repeat with context 32, the 17 IDs and the
[second reference](../validation/2026-12-05-qwen4-full-native/README.md#compare-a-fresh-native-execution).
Read `gguf_packed_activation_preference` and `gguf_kv_storage` from the
receipt. Inspect `packed_operators[].attributes.activation_arithmetic`
in the plan, including multi-projection nodes. The preference belongs
to the import policy. It cannot certify a GPU kernel or its arithmetic.

On the short input, MLX compiled 324 partitions. With FP32 KV and the
default `q8_k,q8_0` preference, 120 packed Q8_K and 242 Q8_0 nodes
remained outside those partitions. Varying only the preference on the
previous implementation gave these maximum absolute errors.

| Preference | Prefill | Decode | Greedy IDs |
| --- | ---: | ---: | --- |
| q8_k,q8_0 | 2.771761 | 2.491521 | 74, 86 |
| q8_k | 1.766648 | 2.879853 | 74, 220 |
| q8_0 | 2.257792 | 1.828163 | 74, 220 |
| float32 | 0.001183 | 0.001983 | 74, 220 |

The remaining FP32 error also reproduced on CPU alone (0.001098 and
0.001657). The Arm Q8_0 projection and grouped Q4_K projection had
independent split-byte packers that rounded activations under the FP32
contract. Their [shared encoder](../../crates/nxrt-ep-cpu/src/kernels/exact_split.rs)
requires lossless reconstruction at a power-of-two scale. A rejected row
retains its original floats. Explicit Q8 arithmetic is unchanged. The
two Q8-preference rows with FP32 KV matched the prior build byte for byte.

After the fix both FP32 histories passed at the unchanged tolerance.
Each cell below covers a full 248,320-element vocabulary row.

| Provider | Prompt | Maximum prefill error | Maximum decode error | Greedy IDs |
| --- | --- | ---: | ---: | --- |
| Native CPU | 3 | 0.0000270 | 0.0000434 | 74, 220 |
| Native + MLX | 3 | 0.0000310 | 0.0000265 | 74, 220 |
| Native CPU | 17 with EOS | 0.0000262 | 0.0000205 | 2, 258 |
| Native + MLX | 17 with EOS | 0.0000278 | 0.0000238 | 2, 258 |

The MLX comparison used the same plugin binary before and after this
CPU change. FP32 activations with FP16 KV still exceeded the FP32
reference tolerance (maximum errors 0.000793 and 0.001518). The FP32
reference does not qualify numerical accuracy at reduced precision.

For the short input, add `--benchmark 1 2 8` before the other flags.
Use the same MLX binary and fresh processes. A is 681615d99 plus the probe
flag only. B adds reversible packing with a per-row floating fallback.
Run ABBA, alternating default then FP32 within each build. C is the final
shared-column implementation. Run two subsequent pairs, FP32 then default.
Each build and mode contributes four measured prefills and 32 decode steps.
Compare all 27 raw rows per process including warmup before interpreting
any timing. The short prompt and sequential C measurements limit inference.

| Mode | A prefill / decode ms | B prefill / decode ms | C prefill / decode ms |
| --- | --- | --- | --- |
| Default | 536.54 / 389.66 | 510.04 / 385.22 | 528.56 / 389.51 |
| Explicit FP32 | 388.82 / 381.14 | 631.45 / 390.35 | 450.95 / 396.16 |

These are medians, with decode reported per token. The default rows
matched A byte for byte throughout. The corrected FP32 rows matched
between B and C. A failed the independent FP32 comparison, so its
lower latency is not a valid equal-accuracy baseline. C reuses each
four-column weight group across tokens in one parallel dispatch for
floating-point prefill. Mixed batches keep the per-row selector to
preserve the arithmetic of a standalone row. Measured FP32 prefill fell
29% from B to C but still took 16% longer than A. Decode increased 3.9%
relative to A. There is no demonstrated speedup on the default path.

### Qwen4 repeated plugin checkpoints (#6928 P5)

The 17-token prompt crosses Drift's 16-token grouped Q4_K threshold.
On the original path all four trials chose the correct tokens (2, 258),
yet 43,727 prefill and 22,311 decode values per trial failed the existing
absolute and relative tolerances (both 0.0002). Changing only the grouped
tile selection to FP32 eliminated the discrepancies. The removed tensor
kernels rounded activations and reconstructed weights to half before
accumulating. Keep expert binning and the FP32 SIMD kernels. The Metal
test `metal_v5_q4k_grouped_prefill_matches_single_token_decode` now uses
the same normalized error bound of 1e-5 on every device.

Use the release probe and verified three-shard Qwen4-35B-A3B Q4_K_M
checkpoint above. Set B to the release directory and MODEL to shard one.
Use the Metal backend from #7129 via NXRT_ML_DRIFT_BACKEND_LIBRARY.
Set EP, MODE and LIB to ml_drift, mapped and the Drift plugin, or mlx,
none and the MLX plugin. Run each pair in a fresh output directory.

```sh
export RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
refs=docs/validation/2026-12-05-qwen4-full-native
check_prompt() {
    ref=$1
    shift
    out=$(mktemp -d)
    tq run "$B/examples/native_checkpoint_probe" --benchmark 1 3 1 \
        --packed-activation-arithmetic float32 --kv-storage float32 \
        --plugin "$LIB" "$EP" "$MODE" "$MODEL" "$out/run" 51539607552 "$@" \
        >"$out/stdout" || return 1
    python3 scripts/compare_checkpoint_logits.py --benchmark-plugin "$EP" \
        --reference-dir "$refs/$ref" --native-prefix "$out/run" \
        --native-stdout "$out/stdout" --out "$out/result.json"
}
check_prompt reference 16 100 200 300
check_prompt reference-17-eos 32 100 200 300 400 248044 500 600 700 800 900 \
    1000 1100 1200 1300 1400 1500 248044
```

On Apple M5 Ultra (Virtual), each row below passed all 248,320 logits
at both positions including warmup. The second input repeats the final
prompt ID. Per-position bytes repeated across all four runs. Wall
medians exclude load and warmup. Drift compiled one partition with
5,166 nodes. MLX compiled 324 with 4,629 nodes and left 362 packed
projection nodes outside. These are different placements.

| Plugin | Tokens | Max absolute error prefill / decode | Median ms prefill / decode |
| --- | ---: | --- | --- |
| Drift | 3 | 3.434e-5 / 2.790e-5 | 15.51 / 9.29 |
| Drift | 17 | 2.552e-5 / 1.652e-5 | 69.43 / 8.70 |
| MLX | 3 | 3.100e-5 / 2.647e-5 | 501.06 / 447.85 |
| MLX | 17 | 2.778e-5 / 2.385e-5 | 1271.88 / 465.00 |

Treat the errors as rounded upper bounds. The failed path cannot serve
as an equal-accuracy performance control. These two-step checks establish
neither sustained default throughput nor per-rule ablation.

### Drift Q8 prefill tile selection (#6928 P2 P5 P6)

For dense ungated Q8_0 prefill with FP32 activations, the Drift EP
checks subgroup support, a 128-thread workgroup, at least 64 rows and
16 columns, and absence of a head view. Its ordered `Q8PrefillTile`
table binds admission, grid geometry and shader together. With tensor
operations, select 32×32 below 256 tiles counted on a 64×64 grid and
64×64 otherwise. The SIMD implementation uses 64×32 from 96 rows.
When no tile qualifies, retain the smaller-row implementation.

Q8_0 still stores a half scale and 32 signed bytes per block. Convert
the scale to float before multiplication. Both tensor implementations
stage FP32 activations and reconstructed weights, then reuse that
storage for output. This increases the shared slab from 4 to 8 KiB
and from 8 to 16 KiB respectively. It adds no graph conversion.

On M5 Ultra (Virtual), the old presubmit tolerance of 0.005 on tensor
devices hid narrowing. The scalar FP32 fixture at K=128 measured the
following maximum absolute errors in a diagnostic run.

| M × N | Previous | FP32 staging |
| --- | ---: | ---: |
| 16 × 40 and 63 × 40 | 1.43e-6 | 1.43e-6 |
| 64 × 40 and 100 × 40 | 1.52e-3 | 7.15e-7 |
| 960 × 964 and 961 × 964 | 1.53e-3 | 9.54e-7 |

Run with the Drift Metal backend selected. The Metal CI job checks
these thresholds and the grouped Q4_K test alongside half projections.

```sh
cargo test --locked -p nxrt-ep-drift --lib q8_prefill_tiles_preserve_fp32
tq run cargo test --locked --release -p nxrt-ep-drift --lib -- \
    --ignored --test-threads=1 metal_v5_q8_prefill_gemm_matches_reference \
    metal_v5_q4k_grouped_prefill_matches_single_token_decode
```

The Q8_0 fixture requires finite values and absolute error below 1e-5
on all devices. The preceding 3- and 17-token model runs never reach
this dense tile threshold. These tests check physical kernel selection
and numerical correctness. Comparable throughput and occupancy with
the larger shared slab remain unverified.

### Small dense Engine checkpoints

[The dense check](../../scripts/check_dense_checkpoint.py) verifies the
Qwen3 and Gemma fixture hashes before adding an aligned seven-token
vocabulary to temporary copies. The original tensor table and payload
are unchanged. Tokenization is outside this check. For each model, run
the three complete prefixes from the golden file through the public
Engine with explicit token IDs. Compare the final prefill row to the
independent reference. The probe repeats the last ID on continuation,
so compare that output to Native CPU on the same history. Require
nonempty compiled partitions on each requested plugin and check every
logit and the selected token. The CPU arm runs in the registry workflow.

```sh
tq run python3 scripts/check_dense_checkpoint.py \
    --probe "$B/examples/native_checkpoint_probe" \
    --plugin "$B/libnxrt_ep_drift.dylib" ml_drift mapped \
    --plugin "$B/libnxrt_ep_mlx.dylib" mlx none
```

On Apple Silicon all 18 model, prefix and provider combinations passed.
The maximum absolute error was 2.325e-6 against independent prefill
and 1.431e-6 against CPU continuation. Drift compiled one partition
per case and MLX compiled one or three.

### Drift ggml projection reference checks (#6928 P5)

The [eight release checks](../validation/ai-ggml/README.md#verified-gate-up-and-down-replay)
passed on Apple virtual Metal with llama.cpp `d3178706` CPU FP32 references.
For the verified Qwen4 layer-zero banks, the largest absolute error divided by
`1 + abs(reference)` was below 5e-7 across gate, expert MLP, explicit SwiGLU,
down and weighted mixture outputs. The standard graph and direct Metal gate
and MLP arms agreed exactly. Each of the six timed arms reproduced its
checked warmup in all 20 trials. Mixed codecs exercised both whole-graph and
per-route validation with a successful same-session retry after invalid IDs.

This establishes projection correctness for fixed synthetic inputs. See the
separate skipped-route prefill/decode check below. Fusion ablation and
application performance still need independent evidence.

### Drift routed GGUF calls (#6928 P3 P5)

In a routed session the export graph contains source nodes. Match each
verified GGUF function to its assigned node ID and the corresponding
`execution_region` provider. Direct executors expose compiled plugin
artifacts instead. The dynamic-depth negative control must expand the
function. Check the two distinct routed operators rather than a count
of nodes with the GGUF domain.

The whole-graph route shader now accepts exactly signed −1 when
`skip_minus_one` is set. For INT64 both words must equal −1. Invalid
routes set the failure status and cannot address a bank. A skipped
expert contributes a zero vector before weighting. Q4_K binning omits
the row, so its reduction checks the route before reading scratch.
Local TopK and fused routers prove nonnegative indices and keep their
existing reduction inputs. Both down-mixture kernels round the number
of 256-element spans up and the codec clips the last span to live
blocks. Previously a 32-element Q8_0 projection processed zero blocks.

Use the `gguf_tests` array and plugin environment in
[Drift CI](../../.github/workflows/drift-ep.yml) with the release
`ggml_projection` integration test. On Metal the packed MLP rejected
−2, the expert count, 4294967295 and 4294967296, then accepted [0, −1]
on the same session and returned the expected 24 × SiLU(1). The ordinary
packed route test still rejects −1. No external weights are required.

### Drift routed kernel admission (#6928 P2 P6 P8)

[Gate and mixture selection](../../crates/nxrt-ep-drift/src/operators/packed_grouped/kernel.rs)
uses the current compilation device, including on private replay.
The EP owns the ordered alternatives. The semantic expert call stores
no tile or workgroup decision. A change of tile alone contributes no
fusion hit.

| Stage | Threadgroup requirement | Storage in bytes | Alternative |
| --- | --- | ---: | --- |
| Bin by expert | 256 threads along X | 4 × experts, at most 2,048 | Direct route lookup |
| Gate and up | 128 threads | 14,080 | Four or one subgroup, then general projection |
| Down tile | 128 threads | 13,440 | Per-route down projection |
| Weighted mixture | 32 threads per team | 16 × selected experts | Serial mixture in one subgroup |
| Shared down | One extra subgroup | One extra 16-byte vector | Preserve the separate projection at discovery |
| Fused router | At least one subgroup | 4 for the broadcast expert ID | Retain the standalone router |

The binned kernels run sequentially, so the largest slab governs admission.
The direct path can still use a parallel mixture when only the tile is too
large. An already fused shared call cannot discard its shared inputs on a
smaller device. Reject it before emission if that contract cannot be met.

Run `cargo test --locked -p nxrt-ep-drift --lib --features fusion-ablation --
grouped_prefill_checks grouped_shared_down_fuses topk_router_fuses` on macOS.
The host recorder counts the validation reduction as a separate dispatch.
At 16 tokens the 256-thread, 14,080-byte case emits six operations. Reducing
either limit by one or using 15 tokens emits four. With two selected experts
the shared call fits exactly 64 threads and 48 bytes. A 47-byte limit keeps
the separate projection. With zero bytes the router stays separate.

The Metal test below repeats ordinary and skipped routes with per-instance
test limits. At 14,079 bytes the direct path reached at most 3.049e-6
normalized error against scalar FP64. At zero bytes the serial mixture
reached at most 4.258e-6. Both match their own zero-coefficient controls
exactly. These are real Metal dispatches with reduced advertised limits,
not measurements on separate low-memory GPUs.

Run the two private replay checks with the built Metal backend.

```sh
tq run cargo test --locked -p nxrt-ep-drift --lib --features fusion-ablation -- \
  --ignored --test-threads=1 metal_v5_whole_graph_grouped_shared_down \
  metal_v5_whole_graph_router_packed_grouped
```

After serialization the SharedDown call rejected 47 bytes and RoutedExpert
rejected zero. Both executed on the unrestricted device. The separate
17-token Qwen4 ABBA procedure below compared the release plugin from
`7ec93bff7` to this selector on the same probe. All 96 complete rows
passed, including warmup, with identical bytes across both builds at each
position. The four runs kept the same 5,166-node partition. Pooled prefill
medians were 64.36 and 64.10 ms, decode 8.26 and 8.06 ms. This compares
the normal device path only. The final rejection message and private
negative tests were added after building the timing plugin.

### Drift Q4_K grouped accumulation (#6928 P5)

The 40-token fixture exposed cancellation at token 15, column 12 when
only one expert contributed. The scalar FP64 result was −238.79664742.
Binned prefill produced −238.79207 and single-token decode −238.79738.
This exceeded the 1e-5 cross-kernel bound even though each path matched
its own zero-coefficient control exactly.

The grouped SwiGLU shader now accumulates the low and high 32-value
sub-blocks of each Q4_K pair independently in FP32. This halves the
dependent matrix accumulation length. Add the two sums once before
the activation and leave the down projection and decode unchanged.
The existing Metal CI test
`metal_v5_q4k_grouped_prefill_matches_single_token_decode` unpacks
the blocks independently and computes both projections, SiLU, down
and weighted sum in scalar FP64. It checks all 2,880 values per case
against the same 1e-5 bound and retains both exact masking controls.

| Routes | Prefill vs decode | Prefill vs FP64 | Decode vs FP64 |
| --- | ---: | ---: | ---: |
| Ordinary | 1.525e-6 | 1.476e-6 | 7.422e-7 |
| Skipped | 5.346e-6 | 2.297e-6 | 3.049e-6 |

Values are upper bounds on maximum normalized error on virtual Apple
Metal. Reproduce with the Drift backend library set and tracing disabled.

```sh
tq run cargo test --locked --release -p nxrt-ep-drift --lib -- \
  --ignored --exact --nocapture \
  drift::tests::decoder_block::metal_v5_q4k_grouped_prefill_matches_single_token_decode
```

For the full Qwen4 checkpoint, repeat the 17-token command above with
`--benchmark 2 10 1` in A B B A order. Use release Drift libraries from
`35646fdae` (A) and the split accumulator change (B), the same Native
probe, mapped weights and a shared Metal pipeline cache. The 96 rows
including warmups all passed the independent 248,320-logit check with
matching argmax. Each arm repeated its own bytes at both positions.
All four processes claimed one 5,166-node partition.

| Arm | Prefill medians by process (ms) | Decode medians by process (ms) | Pooled prefill / decode (ms) | Max absolute error prefill / decode |
| --- | --- | --- | --- | --- |
| A | 64.14, 65.51 | 8.00, 8.24 | 64.85 / 8.19 | 2.552e-5 / 1.652e-5 |
| B | 64.52, 64.99 | 8.18, 8.01 | 64.80 / 8.05 | 2.909e-5 / 1.884e-5 |

Each pooled median uses 20 measured rows. The split fixes the synthetic
cancellation case. Full-model errors rose slightly within tolerance.
The direction of the timing difference reversed between pairs, so this
short prompt does not establish a speedup or long-context equivalence.

### Drift runtime registrations and direct replay (P2, P3, P5, P7)

[MetadataOp](../../crates/nxrt-ep-drift/src/registry.rs) pairs a domain and
revision predicate with admission, construction, dense port layouts and
device requirements. The backend supplies the target facts at each
callback. The registry borrows ordinary nodes and owns the projection
specialization for a canonical GGUF call. It retains the rank-two
activation requirement for a specialized expert call. Graph-free source
proposals need an explicit local revision. Runtime graph readers can
instead resolve revision 1 from the domain import.

| Call | Target guard | Evidence |
| --- | --- | --- |
| SampleLogits | Metal, 32-lane subgroup and at least 256 X threads | Reload the registered sampler and change the winning token on the next run. Separately compare greedy and stochastic sampling on 248,320 logits against CPU. |
| PackedMatMul and TransposedHalfMatMul | Metal | Compare Q8 bank source and reloaded projection results for one and multiple rows. Mixed Q8 and half projection tests cover compound selection. |
| ParallelPackedMatMul | Metal | Read two independent output widths and check both output buffers after reload. |
| Packed grouped projections | Metal | Check reordered Q8 expert rows, Q4_K mixture results and batch versus individual token agreement. Validate known packed byte lengths and mixture coefficient shapes. |
| HalfConv | 32-lane subgroup | The region matrix exercises both FP16 and BF16 filters with mapped weight support decided by the backend. |

The [registration tests](../../crates/nxrt-ep-drift/src/registry/tests.rs)
drop the authored graph before reading ONNX, check revision, overload,
layout counts and unsupported target facts, and execute each imported graph
in a fresh Native session on Metal with optional graph rewrites disabled
and no fallback EP. For the [compiler tests](../../crates/nxrt-ep-drift/src/drift/tests/decoder_block.rs),
the sampler, a single Q8 projection and a routed expert mixture enter
`plan::lowered` with no source discovery. The emitter still validates
bank spans and output geometry. Multi-node projections remain eligible for
shared banks, gate fusion and layout discovery. A prepared sampler checks
FP32 logits, the seven FP32 parameters, the two INT32 results and dense
storage before cache lookup. The compiler tests do not establish end-to-end
logits residency in an engine decode.

Run the four named `runtime_tests` in [Metal CI](../../.github/workflows/drift-ep.yml)
with a built Metal backend and `fusion-ablation`. Keep these checks separate
from the timed replay log, whose parser expects a fixed fixture inventory.

On Metal against `6776549ec`, the debug verification matrix passed 59
source, 51 compiler and 51 plugin controls with 89 reloaded outputs. For
release, use `scripts/check_drift_ablation.py` with paired bench binaries,
an isolated pipeline cache and the same backend. The table gives median
candidate / baseline latency ratios across fixtures in ABBABAAB order.

| In-process cases | Cases | Runs per arm per round | Default | Disabled |
| --- | ---: | ---: | ---: | ---: |
| Region calls | 7 | 151 | 1.0139 | 1.0158 |
| Terminal math | 2 | 151 | 0.9585 | 0.9559 |
| Immutable calls | 5 | 151 | 1.0005 | 0.9987 |
| Packed projections, rewrite and compiler | 30 | 51 | 1.0025 | 1.0048 |

For biased Q8 gated QKV, the disabled compiler ratio of 1.0509 fell to
0.9591 in reverse order with 151 runs. The disabled rewrite ratio moved
from 0.8546 to 1.0653. Neither direction reproduced. These timings cover
small fixtures only. Full decode and default pipeline cache shutdown
remain unverified by this comparison.

#### Drift dispatch and direct replay

[Private registration](../../crates/nxrt-ep-drift/src/drift/graph/fixed.rs)
generates the payload enum and wire-name dispatch from one declaration.
Each decoder checks the selected graph revision, so a local source index
cannot authorize a call in another graph. Overlapping names fail compilation.

[Direct selection](../../crates/nxrt-ep-drift/src/drift/graph/plan/direct.rs)
uses the EP kernel registry for Attention, LinearAttention,
CausalConvWithState and SampleLogits. A terminal call keeps its original
schema and carries the decoded specification into emission. Both compiler
entries derive attention limits from the live device. In a mixed graph,
independent FP32 attention calls may skip discovery when their inputs are
graph inputs and all results are terminal. Ordinary Attention requires
three live Q/K/V inputs and validates dense score geometry. LinearAttention
checks each declared state output. Internal readers leave the region
eligible for compound selection.

#### Drift terminal projection replay

A revision-1 PackedMatMul may feed a terminal standard Add, SampleLogits
or both in sequence. [Direct replay](../../crates/nxrt-ep-drift/src/drift/graph/plan/reload.rs)
checks the complete topological order and the actual connecting ports.
The projection shares the emitter's checked matrix geometry. The Add uses
standard broadcast validation and the sampler requires its original typed
contract and subgroup support. This path schedules the existing operations
individually. Independent packed heads may appear interleaved with private
calls. Each head must read an exclusive activation from a graph input or
a private producer. Shared activations, joined projections, gates and
half-weight bias opportunities still go through selection.

Run `cargo test -p nxrt-ep-drift --lib --features fusion-ablation -- graph::plan::reload::tests`
to check the serialized graphs, selected steps and refusal cases on Host.
These tests do not execute shaders or measure speed.

The host test `terminal_projection_replay_checks_all_ports_and_preserves_selection`
rejects short banks, inconsistent row counts and widths, bad bias or
parameter shapes, missing subgroups and incompatible runtime imports.
The existing Metal gate `metal_v5_whole_graph_q8_short_and_multirow_projection`
now covers all 16 combinations of four geometries, MatMul or Gemm source,
and optional bias. Reloaded results matched source bytes and stayed within
1e-5 of the Q8 reference. The four single-row cases also reloaded with
sampling and exported both logits and the greedy result. The ablation build
asserted no discovery during these compiles. This verifies a graph boundary,
not full-model token latency.

A packed head can also directly consume an admitted Drift private result.
Replay checks the prefix with the same typed kernels and validates the
entire tail in topological order. The whole-partition provider permits
an Int32 boundary only for a terminal SampleLogits token/status result.
The registered Metal subgroup and workgroup limits apply even in strict
mode. Subregion searches without a concrete target cannot claim sampling.

The Metal CI case `metal_private_activation_with_packed_head` contracts a
real Snake activation, drops the source, reloads the ONNX graph and checks
both Snake dispatch arms. It also claims the entire graph via the provider
and runs one kernel twice. Holding the activation and raw scores fixed
while changing bias moves the greedy token from 1 to 3. Both runs check
all four outputs, including the status word, with zero discovery entries.
The host test separately rejects missing target capabilities, Int32 feeds
and internal token consumers.

### Drift region controls and standalone dispatch (P2–P5)

The provider registers CastInt64View, CompareSelect and Region formation
separately, in that order. Disabling the outer pass leaves CompareSelect
executable through one typed four-port instruction. Repeated values retain
their original slots. Disabling only CompareSelect preserves Equal and Where
in the same fixture. The two enabled plans both end in Region v1, so the
enabled graph alone cannot establish which rule ran.

The [host matrix](../../crates/nxrt-ep-drift/src/registry/tests.rs) checks disabled
source bytes, enabled rule counts and actual ONNX reload without node-local
version hints. It checks incompatible imports, overloads and stale output
geometry. The [workflow](../../.github/workflows/fusion-registry.yml) runs
seven region cases, nine transposed products and ten narrow GroupNormSwish
cases in one fixture directory. On Metal use the
same backend and bench as the terminal math procedure below.

```sh
tq run python3 scripts/check_drift_ablation.py --region-calls --runs 51 \
    --bench "$B/nxrt-bench" --library "$B/libnxrt_ep_drift.dylib"
```

The matrix includes an INT64 view cast, both controls on a repeated-port
comparison, both operand orders of rank-five SigmoidMul and 3D Conv with
FP16 and BF16 filters. Lower-rank Sigmoid and Mul may already belong to
a Region. A missing target change must fail the specialized test.

An isolated six-element comparison took 0.411 ms with a Metal submission
and 0.044 ms with Drift's two compact host kernels in the initial debug
run. The source pass now leaves isolated compact pairs on the existing
host path. It uses the expanded output size and the same budget as
DynamicSelect. Connected pairs remain eligible for a larger region.
Both repeated-port controls use 33 × 33 results above the host threshold.

On Apple Silicon with a fresh Metal archive, all seven debug bench
cases reloaded one output each. Each pair agreed exactly. The maximum
absolute difference from the ONNX reference was below 7.46e-9. These
51-run medians measure each control on synthetic inputs. A release
comparison against the previous build remains separate.

| Fixture | Enabled ms | Disabled ms |
| --- | ---: | ---: |
| CastInt64View-insert | 0.410 | 0.455 |
| Region-repeated-port | 0.433 | 0.438 |
| CompareSelect-repeated-port | 0.446 | 0.882 |
| SigmoidMul-0 | 0.398 | 0.802 |
| SigmoidMul-1 | 0.394 | 0.797 |
| HalfConv-fp16 | 0.406 | 0.832 |
| HalfConv-bf16 | 0.407 | 0.837 |

#### Drift spatial CI (#6928 P3, P5)

[The fixture generator](../../scripts/check_drift_spatial_ablation.py)
covers 26 cases for five compiler rules. The four original cases remain
available by default. The other matrices cover nine ResizeConv tile and
precision cases, five GroupSwish layouts and eight stateful convolution
controls. Combined graphs have separate controls for each rule.

[Registry CI](../../.github/workflows/fusion-registry.yml) evaluates the
references without a GPU. Its [Rust test](../../crates/nxrt-ep-drift/src/drift/graph/spatial_matrix.rs)
uses a synthetic device descriptor, runs both policies and drops each
source before decoding the planned graph. It checks typed selection,
output order and types, the exact remaining public operators on disable
and the sibling winner in combined cases. Only fully contracted graphs
must bypass discovery. Run with NumPy and ONNX installed.

```sh
export NXRT_DRIFT_TEST_MODELS=$(mktemp -d)
python3 scripts/check_drift_spatial_ablation.py --fixtures "$NXRT_DRIFT_TEST_MODELS"
cargo test --locked -p nxrt-ep-drift --lib --features fusion-ablation -- \
  --ignored --exact drift::graph::spatial_matrix::planned_spatial_calls
```

[Drift desktop CI](../../.github/workflows/drift-ep.yml) exercises Metal
on scheduled and manual diagnostic runs with a device. The release bench
loads the plugin catalog dynamically. Set NXRT_ML_DRIFT_BACKEND_LIBRARY
to the Metal backend. Keep the diagnostic library separate from the wheel.

```sh
cargo build --locked --release -p nxrt-bench --features fusion-ablation --bin nxrt-bench
cargo build --locked --release -p nxrt-ep-drift --features fusion-ablation --lib
tq run python3 scripts/check_drift_spatial_ablation.py --all --runs 5 --repeat 2 \
  --bench target/release/nxrt-bench --library target/release/libnxrt_ep_drift.dylib
```

The artifact `spatial-ablation.jsonl` records the source operators,
partition instructions, rule counts and output digests per case.
A fresh process must reproduce the plans, counts and per-arm output
digests. Exact disable must change the compiled partition while retaining
the public graph. Public reload must recover the original plan. Five
warm calls per arm check prebinding and cache stability. Use the longer
paired series below for timing comparisons.

Local verification on Apple M5 Ultra (Virtual) used a generic bench
with only fusion-ablation and the #7129 Metal backend. The 26 cases
covered 46 output ports in each of two processes per case. Active
and disabled digests matched for every port. Maximum absolute error
against the independent references was 1.79e-7. All warm calls hit
prebound entries. This verifies the commands locally, without claiming
a hosted Linux or Metal workflow result.

#### Drift stateful convolution planning (#6928 P3, P5)

[Channel selection](../../crates/nxrt-ep-drift/src/drift/graph/plan/channel_convs.rs)
runs after token-major convolution and fused attention selection. A
single-token convolution may read a wider row directly, publish three
aligned channel ranges, or do both. The second proposal extends the
first through Selection. A refusal leaves the prefix intact. The
revision 1 ConvChannelParts signature records the prefix flag, ordered
part layouts and live history. Binding can request a physical reshape
but cannot add a call to the revision. Derive the paired normalization
shortcut from the typed consumer and exclusive Q/K ports on each load.

With the #7129 Metal backend and fusion-ablation, run the ignored
`metal_reloaded_conv_parts_preserve_slice_order` and
`metal_v5_whole_graph_causal_conv_state_stays_on_device` tests for
private replay. The former also checks both contractions together
with dilation 2 and a seven-buffer device limit that keeps only the
prefix. `metal_v5_whole_graph_conv_la_gated_rms` checks that exposing
raw Q prevents producer-side normalization when ConvLa is disabled.

The public matrix uses a separate ONNX Concat, depthwise Conv and
Slice reference for both output and state. Each combined case disables
one rule and requires its sibling to remain active. The three parts
have widths W, W and 2W and are published in V, Q, K order. Compare
release plugins with fusion-ablation at 0668e88f3 (A) and this change
(B), using one release nxrt-bench with ablate-drift. Exchange A and B
for the reverse sweep.

```sh
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=$(mktemp -d)
tq run python3 scripts/check_drift_spatial_ablation.py --channel-matrix \
  --bench "$BENCH" --baseline-library "$A" --library "$B" --runs 101
```

Apple M5 Ultra (Virtual), macOS 27.2, Rust 1.100.1. Each timing shows
A / B in ms. Use five warmups per arm. The 101-call columns report
medians of twelve process medians per build across three ABBA and
three BAAB sweeps. The 501-call columns use four per build from one
ABBA and one BAAB sweep. Single omits the sibling pattern. Both
retains it under exact disable of the listed rule.

| W | Control | Graph | Active 101 | Disabled 101 | Active 501 | Disabled 501 |
|---:|---|---|---:|---:|---:|---:|
| 4 | InputPrefix | Single | 0.4806 / 0.5493 | 0.5013 / 0.5576 | 0.3797 / 0.3773 | 0.3842 / 0.3826 |
| 4 | InputPrefix | Both | 0.4756 / 0.4636 | 0.4864 / 0.4741 | 0.3755 / 0.3775 | 0.3791 / 0.3800 |
| 4 | ChannelParts | Single | 0.4855 / 0.5352 | 0.5063 / 0.5532 | 0.3871 / 0.3878 | 0.3962 / 0.3952 |
| 4 | ChannelParts | Both | 0.4593 / 0.4669 | 0.4688 / 0.4798 | 0.3769 / 0.3929 | 0.3904 / 0.4052 |
| 128 | InputPrefix | Single | 0.4562 / 0.4468 | 0.4598 / 0.4538 | 0.3839 / 0.3847 | 0.3882 / 0.3868 |
| 128 | InputPrefix | Both | 0.4414 / 0.4410 | 0.4439 / 0.4365 | 0.3767 / 0.3766 | 0.3817 / 0.3791 |
| 128 | ChannelParts | Single | 0.4546 / 0.4718 | 0.4692 / 0.4803 | 0.3856 / 0.3854 | 0.3985 / 0.3972 |
| 128 | ChannelParts | Both | 0.4399 / 0.4556 | 0.4535 / 0.4595 | 0.3739 / 0.3727 | 0.3870 / 0.3860 |

All 256 process pairs matched the independent reference exactly and
returned identical digests across builds and arms. Prebind hits equaled
the run count with no misses, rebinds or evictions. The shortest
standalone prefix rose 14.29% in the short series and fell 0.63% in
the longer series. The largest active increase in the longer series
was 4.25% for W=4 with both patterns under ChannelParts control. The
disabled arm also rose 3.79%. The compiled plans and rule counts
matched across builds. The measurements leave application latency and
performance equivalence open.

#### Drift ResizeConv planning (#6928 P3, P5)

[Terminal selection](../../crates/nxrt-ep-drift/src/drift/graph/plan/terminal_regions.rs)
contracts a private nearest, asymmetric, floor 2× spatial Resize into its
Conv before binding. Check the device limits, filter representation and
[direct convolution geometry](../../crates/nxrt-ep-drift/src/region/spatial.rs)
before reserving either node. Keep both source operations on rejection.
The revision 1 private call retains the original image, logical filter,
optional bias and Conv attributes. Reload checks the doubled shape and
reconstructs eligible half filter bindings from the retained Cast.

Run `drift::graph::tests::metal_doubled_resize_checks_halos_and_fallback`
with fusion-ablation and the #7129 Metal backend. It checks private
reload for FP32, FP16, BF16 and FP32 with a BF16 filter, border taps,
12-channel fallback and insufficient workgroup memory. The public
matrix below separately checks partition changes on exact disable,
recompilation on reload and ONNX parity. Half references widen Conv
accumulation and round the output once.

Use release nxrt-ep-drift with fusion-ablation at 7893c09ee (A) and
this change (B), the same backend and release nxrt-bench with ablate-drift.
Run three times in each order, with the plugin paths exchanged for BAAB.

```sh
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=$(mktemp -d)
tq run python3 scripts/check_drift_spatial_ablation.py --resize-matrix \
  --bench "$BENCH" --baseline-library "$A" --library "$B" --runs 101
```

Apple M5 Ultra (Virtual), macOS 27.2, Rust 1.100.1. Inputs have shape
2×32×3×W with bias at W=12 only. Each cell shows A / B in ms, median
of twelve process medians per build from ABBA and BAAB. Each arm uses
five warmups and 101 measured calls.

| Precision | W | Active | Exact disabled |
|---|---:|---:|---:|
| FP32 | 4 | 0.4462 / 0.4422 | 0.4523 / 0.4447 |
| FP32 | 12 | 0.4963 / 0.4846 | 0.5144 / 0.4984 |
| FP32 | 16 | 0.5015 / 0.5108 | 0.5052 / 0.5191 |
| FP16 | 4 | 0.4520 / 0.4327 | 0.4609 / 0.4301 |
| FP16 | 12 | 0.4817 / 0.4662 | 0.4869 / 0.4781 |
| FP16 | 16 | 0.4734 / 0.4820 | 0.4841 / 0.4934 |
| BF16 | 4 | 0.4566 / 0.4410 | 0.4768 / 0.4481 |
| BF16 | 12 | 0.4822 / 0.4658 | 0.4904 / 0.4727 |
| BF16 | 16 | 0.4892 / 0.4891 | 0.5044 / 0.5003 |

Across 216 process pairs, both arms and builds matched each other
and the reference exactly. Every arm had 101 prebind hits, stable
entry counts and zero misses, rebinds or evictions. At W=16 FP32
and FP16 active medians rose 1.86% and 1.81%. Disabled medians rose
2.75% and 1.92%. Individual sweeps changed direction and varied by
up to 40%. These timings do not establish performance equivalence
or a speedup. Keep application performance verification open.

#### Drift FP32 GroupSwish planning (#6928 P3, P5)

[Terminal selection](../../crates/nxrt-ep-drift/src/drift/graph/plan/terminal_regions.rs)
reserves the private normalization edge and publishes the Swish output.
Freeze a revision 1 GroupSwish before input binding. The emitter accepts
the typed alpha and epsilon and never searches for a Swish consumer.
[Geometry validation](../../crates/nxrt-ep-drift/src/drift/graph/group.rs)
checks complete vectors and group size for both discovery and private
decode. NCW and NCTHW remain eligible inside an existing partition.
Only NCHW can start a partition on this pattern alone. A second reader,
output or lexical capture of the normalization result blocks contraction.

The Metal test `drift::graph::group::metal_spatial_group_matches_unfused_rounding`
checks typed selection before binding, then serializes the final program,
drops its source, reloads on a fresh device and checks discovery counts
with fusion-ablation enabled. Eight NCHW cases exercise this private path
at alpha 1. The same test checks shape equivalence and negative alpha.
The plugin test below instead recompiles the public graph. It requires
identical source nodes, a different partition under exact disable, and
the original instructions and counts on public reload.

Build release nxrt-ep-drift with fusion-ablation on 938b9faae (A) and
this change (B). Use the #7129 Metal backend and one release nxrt-bench
with ablate-drift. Set A and B to plugin paths. Run three times and
then three more with the library arguments exchanged.

```sh
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=$(mktemp -d)
tq run python3 scripts/check_drift_spatial_ablation.py --group-matrix \
  --bench "$BENCH" --baseline-library "$A" --library "$B" --runs 101
```

Apple M5 Ultra (Virtual), macOS 27.2, Rust 1.100.1. Each cell is A / B
in ms, median of 12 process medians per build after five warmups per
arm. Three ABBA and three BAAB sweeps gave 120 process pairs. Every
arm recorded 101 prebind hits with stable entries and no misses,
rebinds or evictions. Digests matched exactly across arms and builds.
Maximum absolute error against the public ONNX reference was 1.79e-7.

| NCHW | Groups | Alpha | Active | Exact disabled |
|---|---:|---:|---:|---:|
| 2×4×16×32 | 2 | 1 | 0.4225 / 0.4214 | 0.4285 / 0.4260 |
| 2×4×43×12 | 2 | −0.75 | 0.4147 / 0.4164 | 0.4198 / 0.4240 |
| 2×4×32×64 | 4 | 0.5 | 0.4120 / 0.4118 | 0.4179 / 0.4161 |
| 2×4×129×260 | 2 | −0.75 | 0.5586 / 0.5574 | 0.5666 / 0.5703 |
| 1×4×128×128 | 1 | 1 | 0.4506 / 0.4554 | 0.4535 / 0.4584 |

Active deltas ranged from −0.26% to +1.06%. Each shape changed direction
across sweeps. The largest pooled increase was on the tiled reduction,
where the disabled control also rose by 1.1%. This comparison found no
consistent latency effect. It does not measure application throughput.

#### Drift narrow GroupNormSwish (#6928 P3–P5)

The standalone DriftGroupNormSwish rewrite owns FP16 and, on capable
Metal devices, BF16. DriftGroupSwish controls a separate FP32 spatial
partition. Use optimizer Selection's exposed values to limit the narrow
rewrite at each observable edge. A subgraph reading the residual sum
keeps Add outside the private call. A reader of the normalization result
keeps both source operators. Reading the original input still permits
the full fusion. The residual geometry test checks these If captures on
the host. The measured graphs contain no If nodes.

Use the release ablate-drift bench at #7137 (A) and this change (B) with
the same #7129 backend in NXRT_ML_DRIFT_BACKEND_LIBRARY and the same
Drift library path. Only the linked provider runs here.

```sh
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=$(mktemp -d)
tq run python3 scripts/check_drift_ablation.py --group-swish --context-memory \
  --bench "$B/nxrt-bench" --library "$PLUGIN"
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=$(mktemp -d)
tq run python3 scripts/check_drift_ablation.py --group-swish --runs 101 \
  --bench "$B/nxrt-bench" --baseline-bench "$A/nxrt-bench" \
  --library "$PLUGIN" --baseline-library "$PLUGIN"
```

Require a single private call, an exact disabled plan matching every
authored node, and a fresh reload. The ONNX evaluator's default narrow
Swish differed by up to 0.0009765625 for FP16 and 0.0078125 for BF16.
Expand its ONNX function and evaluate only the interior of Sigmoid
in FP32. Retain narrow results at both multiplies and the Sigmoid
boundary. Both arms matched this independent reference at zero tolerance
on all 80 process pairs. Digests agreed across builds. No warmed cache
miss, rebind, eviction or entry count change occurred.

Apple M5 Ultra (Virtual), macOS 27.2, Rust 1.100.1. ABBABAAB per case,
five warmups and 101 timed calls per arm. Cells show active / disabled
medians in ms across four B processes. All eight processes per case
favored fusion. These comparisons measure the existing fusion benefit.
The capture change only affects graphs with relevant subgraphs.

| Residual | FP16 | BF16 | Intermediate bytes, active / disabled |
|---|---:|---:|---:|
| None | 0.3833 / 0.7612 | 0.3759 / 0.7629 | 2480 / 4928 |
| Dense | 0.3886 / 1.1495 | 0.3853 / 1.1632 | 2480 / 7376 |
| Channel | 0.3897 / 1.1718 | 0.3905 / 1.1728 | 2480 / 7376 |
| Channel first | 0.3898 / 1.1601 | 0.3895 / 1.1502 | 2480 / 7376 |
| Channel, long | 0.4433 / 1.2318 | 0.4317 / 1.1933 | 32 / 32 |

Both types used [2,4,9,17] or [2,4,1,16385] with two groups, epsilon
0.0001 and alpha 0.75. All ten reloads matched the active Metal context
counts and bytes. External ports and peak allocation are outside this
measurement.

#### Drift transposed products (#6928 P3–P5)

Use release nxrt-bench with ablate-drift, the fusion-ablation plugin and
the #7129 Metal backend. Set NXRT_ML_DRIFT_BACKEND_LIBRARY to that backend.
The host workflow generates --region-calls, --transposed-products and
--group-swish in NXRT_DRIFT_TEST_MODELS before running registry::tests::region_call_matrix.

```sh
for options in "--context-memory" "--repeat 5 --runs 101"; do
  export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=$(mktemp -d)
  tq run python3 scripts/check_drift_ablation.py --transposed-products $options \
    --bench "$B/nxrt-bench" --library "$B/libnxrt_ep_drift.dylib"
done
```

The linked provider replaces Transpose → MatMul with one FusedMatMul.
Disabling only TransposeMatMulFusion produces one Region. Require the
exact two plans, source attempt and skip counts and independent private
reload. The plugin receives the original two nodes. Its DriftDirectMatMul
control changes the compiled partition for unbatched single rows. Check
one proposal in each arm and different partition instructions. A linked
compiler control would miss because the standalone call already owns the
operation. The ignored Metal test metal_direct_projection_reports_only_emitted_work
covers the four-row decline separately.

On Apple M5 Ultra (Virtual), macOS 27.2, Rust 1.100.1, all 40 process
pairs matched the ONNX reference exactly using dyadic FP32 values. Output
digests agreed and warmed cache counts stayed fixed with no misses,
rebinds or evictions. All six linked calls reloaded with the same plan
and intermediate bytes. The table shows active / disabled medians of
five process medians in ms after five warmups. Separate diagnostics
report Metal context intermediate bytes, excluding driver allocations.
Active setup runs first and pays shared initialization, so setup timings
cannot establish independent cold-start differences.

| Fixture | Route | Warm ms | Intermediate bytes |
|---|---|---:|---:|
| 1×64×32 | rewrite | 0.3736 / 0.3945 | 8320 / 16384 |
| 1×64×32 | plugin | 0.3818 / 0.4033 | 8320 / 16384 |
| 1×67×31 | rewrite | 0.3795 / 0.4210 | 8832 / 17536 |
| 1×67×31 | plugin | 0.3881 / 0.4120 | 8832 / 17792 |
| 4×64×32 | rewrite | 0.4126 / 0.3929 | 17408 / 17408 |
| 3 batches, 1×67×31 | rewrite | 0.3710 / 0.4208 | 26752 / 52096 |
| 3 batches, shared RHS, 1×67×31 | rewrite | 0.3747 / 0.4189 | 9632 / 18048 |
| 2 batches, 4×67×31 | rewrite | 0.4416 / 0.4098 | 36864 / 36352 |

Single-row calls won in all five processes per route. Both four-row
cases lost in all five. Investigate the generic flat input remapping
before making a prefill performance claim. See the follow-up below. This is a within-build
comparison of rule settings on small products.

#### Drift matrix-shaped prefill (#6928 P2, P5–P7)

Keep FusedMatMul on the wire. For FP32 with unit scale, only the last
two RHS axes swapped, nonempty contraction and matching or fully shared
RHS batches, bind matrix-shaped ports and let the backend transpose
the RHS. Reuse the single-row batch proof. Multi-row dispatch needs
a backend transpose entry. Keep partial broadcasts, other storage and
missing transpose support on the generic mapping path.

On the same host and Metal backend, A used the release bench from
#7134 (production sources unchanged through #7136), B used this change.
Both used the same #7132 plugin as a control. Run the candidate script
twice with fresh pipeline directories, then run the context diagnostic
above separately.

```sh
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=$(mktemp -d)
tq run python3 scripts/check_drift_ablation.py --transposed-products --runs 101 \
  --baseline-bench "$A/nxrt-bench" --bench "$B/nxrt-bench" \
  --baseline-library "$PLUGIN" --library "$PLUGIN"
```

Each sweep uses ABBABAAB per fixture and route, five warmups per arm.
Each cell shows the pooled median of eight process medians in ms.
The last column compares active B to active A within each sweep.

| Rows × K × N | Active A / B | Disabled A / B | Change by sweep |
|---|---:|---:|---:|
| 4×64×32 | 0.4182 / 0.3958 | 0.3931 / 0.3946 | −4.2%, −4.8% |
| 2 batches, 4×67×31 | 0.4332 / 0.3917 | 0.4001 / 0.3936 | −7.2%, −8.0% |
| 3 batches, shared RHS, 4×67×31 | 0.4437 / 0.4081 | 0.4054 / 0.3962 | −9.4%, −6.3% |
| 32×256×128 | 0.4624 / 0.4422 | 0.4413 / 0.4416 | −4.9%, −3.9% |
| 128×512×256 | 0.6216 / 0.6208 | 0.6222 / 0.6192 | +0.2%, −0.5% |

All 176 process pairs matched the exact reference and both arms had
identical output digests across builds. No warm misses, rebinds,
evictions or entry count changes occurred. The six single-row controls
ranged from −0.7% to +1.3% pooled. The widest product showed no clear
benefit. Shared four-row RHS still cost 3.0% more than B's Region.
The two original four-row cases retained the same intermediate bytes
as before. Do not infer model speed or memory savings.

The host matrix checks nine products. The plan test rejects partial
broadcast and FP16 for this specialization. Metal tests
`metal_matrix_broadcast_reads_original_strides` and
`metal_direct_projection_reports_only_emitted_work` passed separately.

### Drift terminal math and Native admission (P2–P5)

The [single-node registry](../../crates/nxrt-ep-drift/src/drift/graph.rs)
and [partition admission](../../crates/nxrt-ep-drift/src/drift/graph/admission.rs)
consult the same typed private selector as replay. This removes a second
list of operator names that omitted Snake. A valid private kernel can
anchor a partition even when no standard matrix operation remains.
FusedMatMul retains its dedicated implementation. For SumSquares and
PermutedGate the [standalone adapter](../../crates/nxrt-ep-drift/src/drift/graph/standalone.rs)
copies only immutable INT64 recipes from inline initializers or Constant
outputs into the isolated graph. The original ABI includes these slots,
but only the distinct live tensor prefix reaches the inner kernel.
Validate parameter presence, dtype, rank, length, dense host storage and
contents before dispatch. A different binding fails before publication.
An omitted final gate target can be absent or explicitly empty.
Overridable initializer inputs do not establish immutable geometry.

The five independently authored fixtures use axes -1 and 3, and direct,
empty-slot and two-stage gate views. The registry workflow checks their
private selection without hardware, including rejection of dynamic
parameters and non-dense layouts. The Metal replay tests additionally
change each recipe, check untouched outputs and retry the original binding.

```sh
tq run python3 scripts/check_drift_ablation.py --immutable-calls --runs 51 \
    --bench "$B/nxrt-bench" --library "$B/libnxrt_ep_drift.dylib"
```

Apple Silicon Native session results in milliseconds (five warmups,
51 measured runs per arm, release). Each enabled control committed once,
each disabled control skipped once, and all five calls retained their
wire signature with distinct execution plans. Maximum absolute difference
was zero and all five reloaded outputs matched byte for byte.

| Standalone call | Enabled median | Disabled median |
| --- | ---: | ---: |
| SumSquares negative axis | 0.303875 | 0.308541 |
| SumSquares positive axis | 0.295750 | 0.295583 |
| PermutedGate direct | 0.304333 | 0.311792 |
| PermutedGate explicit empty | 0.299916 | 0.302750 |
| PermutedGate flat | 0.290709 | 0.295916 |

These short measurements compare physical choices within this build.
The earlier standalone path declined the private reduction, so there
is no equivalent before/after latency comparison.

[Terminal math](../../crates/nxrt-ep-drift/src/drift/graph/plan/terminal_math.rs)
admits chains of reductions, scans, Softmax and normalization rooted at
private results or graph boundaries. An intermediate may also be public.
Every reader must use it as the primary data operand only. Each node
checks adjacent edges without walking the whole chain, and direct planning
requires all nodes to qualify. An ordinary elementwise square feeding ReduceSum
still goes through discovery so the square and reduction can fuse. Replay and
emission use the same reduction axis planner, channel Softmax predicate,
LayerNormalization parameters and RMS decoder. Axes are immutable INT64
vectors for reductions and scalars for scans. Only unobservable literals
whose readers all use parameter slots may be omitted.

[Host and Metal checks](../../crates/nxrt-ep-drift/src/drift/graph/fixed/terminal_tests.rs)
cover ReduceSum, ReduceProd, ReduceMean, ReduceMin, ReduceMax,
ReduceSumSquare, ReduceL2, GlobalAveragePool, CumSum, CumProd, Softmax,
LayerNormalization, RMSNormalization, MatMul and Gemm. The Metal test compares all
15 public FP32 results with an independent reference after source
destruction, both directly and after a shared Softmax and CumSum prefix. It requires zero discovery invocations on reload and
distinct partitions with the Snake kernel enabled and disabled.
The additional FP16 and BF16 normalization and INT64 extrema and CumSum
port checks are host admission evidence only.

The product cases use FP32 banks available at entry. Gemm covers transposed
B, non-unit alpha and beta and a vector bias. Computed banks, computed bias
and projection forms eligible for specialized planning remain in discovery.
The direct compiler test exercises both standard calls. Native instead
wraps the singleton MatMul in a private Region v1 and retains Gemm.
Both ablation arms require that exact wire inventory. Region dispatch reads
the effective domain opset after reload and checks the attribute schema
before handing the program to the existing region compiler.

Use the Drift release bench and plugin from the family layout procedure
below. With the same Metal backend, run

```sh
tq run python3 scripts/check_drift_ablation.py --terminal-math --runs 151 \
    --bench "$B/nxrt-bench" --library "$B/libnxrt_ep_drift.dylib"
```

The saved 0246b3321 build and a compiler-only change both declined
the independently authored Snake at Native admission. With the typed
registry, both physical plans preserve the private call and the 13
standard operators. All 13 results were byte-identical on reload.
Maximum absolute error between the two kernels was zero. Warm medians
were 4.096 ms enabled and 4.137 ms disabled on this synthetic graph.
There is no old-version timing for the declined graph.

The later chain extension ran both fixtures on Apple Silicon using the
same command. With 151 runs per arm, direct fan-out took 3.631 / 3.644 ms
and the shared Softmax and CumSum prefix took 4.187 / 4.162 ms (Snake
enabled / disabled). Both retained all 13 outputs on reload with zero
maximum absolute error between arms. The different graphs do different
work. These timings measure the Snake toggle, not a chain replay speedup.

The 15-output extension passed on Apple Silicon Metal with a fresh
`NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR`. The direct test exited cleanly
cold and warm. A prior run with the existing archive passed assertions
then crashed in Metal binary archive teardown. See the indexed archive follow-up below.
With a debug bench and 51 runs per arm, the two Native graphs each
reloaded 15 results with zero error between arms. Maximum absolute
errors against the independent reference were 4.77e-7 and 7.16e-7 or
less. Direct and chained medians were respectively 7.082 / 7.161 ms
and 7.646 / 7.573 ms enabled / disabled. These debug observations do
not establish release performance or a consistent gain.

Use `--partitioned-only` to repeat the 51 shared fixtures with the saved 0246b3321 release as A.
All 1,224 trials matched plans, target counters and within-build errors.
408 reloads checked 648 outputs within builds. The medians of enabled
candidate to baseline ratios across fixtures were 1.0000 (rewrite),
0.9939 (compiler) and 0.9988 (plugin). Disabled medians were 0.9998,
0.9954 and 1.0027 respectively.
The two cases exceeding 1.05 on either arm were repeated in BAABABBA
order with 151 runs. ProjectionPair-1 compiler changed by +1.7% enabled
and +0.2% disabled. SplitGLU-bf16-GeGLU rewrite changed by -2.3% enabled
and -1.9% disabled. These short fixtures do not establish model throughput.

### Family layout admission (P2–P4)

[KernelSpec](../../crates/nxrt-ep-api/src/registry.rs) declares
`PORT_LAYOUT` once for the implementation family. For every present
input and output, the registry looks up the actual proposed value and
checks every common constraint. It performs this walk before decoding
the schema or probing an implementation. A detached proposal may share
an ID with a live source operator that has different ports. Optional
holes have no value to check and retain their positions for decoding.

The default empty list requires live values only. A family supporting
both strided and row-major variants must leave the stronger condition
to the individual variant. Declared alignment does not prove a bound
pointer or authorize aliasing. Physical geometry, device capability and
ownership checks remain local to the provider.

| Registration | Remaining provider responsibilities |
| --- | --- |
| [Drift](../../crates/nxrt-ep-drift/src/drift/graph/fixed.rs) | Source candidates before private import, codec and operand geometry, layout checks on residual standard nodes |
| [CUDA recorded pairs](../../crates/nxrt-ep-cuda/src/fixed_pair_replay.rs) and [standalone calls](../../crates/nxrt-ep-cuda/src/optimizer/private.rs) | Query profiles, eliminated views and immutable packed owners |
| [ANE pairs](../../crates/nxrt-ep-ane/src/prefill/chain.rs) and [residual boundaries](../../crates/nxrt-ep-ane/src/prefill/residual.rs) | Prefill shape, bank capacity, placement and operator profile |
| [AMDGPU cache](../../crates/nxrt-ep-amdgpu/src/cache_attention.rs), recurrent, Swish, phase and residual calls | Mask fanout, state roles, dense source metadata, device recording and submission |

`common_layout_precedes_decode_and_variant_probes` checks a detached
proposal with a hole and an extra bias. A bad stride or alignment at
any port leaves both counters at zero. Restoring the declarations
permits one decode and stops at the second implementation. The Drift
host matrix perturbs and restores each present port of each reloaded
winner, including optional biases, indices and secondary outputs.
Separate host tests do the same for SumSquares (including its axes),
27 pointwise cases and 14 view configurations.

Build each revision with `cargo build --locked --release -p nxrt-ep-drift
--features fusion-ablation` and then `cargo build --locked --release
-p nxrt-bench --features ablate-drift --bin nxrt-bench`. Keep separate
release directories A (d1acdb842) and B (candidate). With the same
`NXRT_ML_DRIFT_BACKEND_LIBRARY` for both builds, run

```sh
tq run python3 scripts/check_drift_ablation.py --partitioned-only --runs 51 \
    --baseline-bench "$A/nxrt-bench" --baseline-library "$A/libnxrt_ep_drift.dylib" \
    --bench "$B/nxrt-bench" --library "$B/libnxrt_ep_drift.dylib"
```

All 51 models × 3 routes × 8 trials (ABBABAAB) agreed on plans, target
rule counts and maximum absolute error. The 408 reloads compared 648
outputs byte for byte within their respective builds. Median candidate
to baseline time ratios across models were 1.0046 (rewrite), 0.9988
(compiler) and 0.9982 (plugin) with fusion enabled. Disabled ratios
were 1.0036, 0.9941 and 0.9981. Rechecking all 11 model/route pairs
above 1.05 in either arm with reversed build order and 151 runs
gave ratios at most 1.016 enabled and 1.017 disabled (rounded).
The largest original increase, FP16 ProjectedGLU GeGLU on the
plugin, went from 1.1405 to 0.965. These are short Metal fixtures.
They do not establish model throughput or device parity on other EPs.

### Declared layouts at selection (P0–P4)

[LayoutConstraint](../../crates/nxrt-ir/src/layout.rs) checks a single
tensor or all present ports of a proposed node. The graph supplies live
value metadata. Use the supplied node even when its provisional ID still
identifies a source operator. Row-major accepts implicit strides and
explicit strides equal to the checked product of trailing dimensions.
For example, strides `[21,3,1]` prove contiguity for `[B,7,3]` even with
an unknown batch. For `[7,B,3]`, the outer stride depends on B, so
selection declines. This proof establishes neither the total byte count
nor the shape required to launch a kernel. A layout predicate grants no authority
to write an alias or dereference a device pointer.

[LayoutAnalysis](../../crates/nxrt-optimizer/src/layout.rs) filters malformed
stride ranks even with an empty constraint list. A compatible alternative
can still be selected. Offering a layout cannot change a declared binding.
`alternatives_expire_before_mutation` exercises both cases and invalidation.

| Provider | Admission | Regression |
| --- | --- | --- |
| Drift | [Single dense kernel](../../crates/nxrt-ep-api/src/registry.rs) after typed Sparse, Expert, Conv, State and Spatial decoding. Stream operations check the same port constraint before their geometry checks | [Post-binding replay](../../crates/nxrt-ep-drift/src/drift/graph/replay.rs) corrupts each port in turn, requires rejection and restores the layout before compilation. `replay_checks_the_wire_contract` covers the four stream and visibility signatures on the host |
| CUDA | [Recorded profiles](../../crates/nxrt-ep-cuda/src/fixed_pair_replay.rs) check live candidate ports, including the scalar initializer, independently of source intermediates. Native arithmetic calls use the same constraint | `recorded_profiles_select_from_wire_and_recheck_ports` changes every port's dtype and strides separately |
| AMDGPU | Cache attention, rotary phases and recurrent writer roles share the contiguous predicate. Immutable literal ownership and packed formats retain their own checks | Host recurrent reload, cache attention and rotary tests in nxrt-ep-amdgpu |

The tests `declared_contiguity_checks_only_stored_suffix_products` and
`transpose_uses_known_strides_without_specializing_symbols` cover the IR
and optimizer contracts. Explicit views may be permuted even when a
dimension is unknown. Implicit views need every resulting stride to fit
in i64. The optimizer only offers such views for later binding.

The same dense check applies to AMDGPU declared operands, CUDA DFT,
STFT, NMS and Unique, shared device Gather and ML kernels, and ANE
prefill chains. See `dense_batch_strides_are_checked_on_both_residual_inputs`
and `symbolic_dft_checks_explicit_strides_before_device_access`. Static
MatMul geometry and CPU work estimates already have concrete extents
and use the same stride walk through `TensorLayout::is_contiguous`.

The follow-up based on 905deb782 added nxrt-ep-ops, nxrt-ep-ane and
nxrt-ep-cpu to the six-crate command below. It passed 5,541 tests with
451 ignored. The separate Metal run passed 215 of those ignored cases.
The CPU script reproduced all 16 control records. The Drift script
compared 21 models on three routes, verified 28 reloaded outputs and
reported maximum absolute error 1.50e-8 or less. These are correctness
checks. ANE device execution and CUDA and HIP measurements remain open.

The batch based on 80f182526 used `cargo test --locked --lib` with
`--features fusion-ablation` and `-p` for nxrt-ir, nxrt-optimizer,
nxrt-ep-api, nxrt-ep-drift, nxrt-ep-cuda and nxrt-ep-amdgpu. It passed
2,152 host tests with 290 ignored. The fixed operator Metal command
below passed 213 of those ignored tests. The debug Drift ablation
matrix passed 63 comparisons including 21 independent session reloads.
This qualifies correctness and layout rejection. CUDA and HIP device
execution and throughput remain unverified in this batch.

### Session replay evidence (P3–P5)

[Reload verification](../../crates/nxrt-bench/src/bin/ablate/reload.rs)
serializes the active graph after all ablation arms finish. The input
graph and its weight store are released, and only host copies of the
reference outputs survive the original session. The fresh provider
disables optional graph rewrites through its catalog. The check compares
top-level operator identities, overloads, effective opsets, ordered model
boundaries, reported partitions and all output shapes, types and bytes.
A fallback or a committed disabled rewrite fails the command.

The patch based on 00ba3ef38 ran both scripts below with the debug build
of nxrt-bench and `--features ablate-drift` in verification mode. Follow
the provider sections for library setup.

| Script | Observed comparisons | Serialized replay |
| --- | --- | --- |
| [CPU](../../scripts/check_cpu_ablation.py) | 16 private rules from the provider inventory, one fixture per rule | 16 active graphs, 21 outputs bitwise equal |
| [Drift](../../scripts/check_drift_ablation.py) | 51 models × rewrite, compiler and plugin routes on Metal | 51 in-process rewritten graphs, 81 outputs bitwise equal |

These checks cover the visible graph and reported execution plan.
They do not inspect opaque provider internals or count discovery calls.
Keep the dedicated Drift discovery-counter tests and separate release
timings. A rule with several patterns still needs per-pattern evidence.

### Fixed and variable ports (P0, P2 and P4)

[Ports](../../crates/nxrt-ir/src/operator.rs) reads a counted prefix
without flattening holes. It advances over a dense group only when every
member is present. Finish rejects leftover slots, including trailing holes
outside the declared signature. Fixed scalar and list signatures use the
same decoder. `counted_slots_and_atomic_groups` covers a huge count, holes,
repeated values, a truncated group and trailing optionals.

[Typed selection](../../crates/nxrt-ep-api/src/registry.rs) checks that
every present value resolves before a provider can read its facts.
`provisional_node_ids_are_allowed_but_dangling_ports_are_not` checks all
three port positions. This does not prove provenance across graph clones.
Proposal ownership remains a separate Selection check.

| Variable signature | Live consumer | Evidence |
| --- | --- | --- |
| RoutedExpert and SharedDown | [Expert](../../crates/nxrt-ep-drift/src/drift/graph/fixed/compound.rs) takes five or six base inputs and a complete shared triple when present | Drift planned Metal replay |
| LinearAttention | [State](../../crates/nxrt-ep-drift/src/drift/graph/fixed/sequence.rs) preserves parent holes and reads valid length, decay and RMS groups in schema order | Drift state and convolution replay |
| Recurrent writers and Q8PairedRecurrentLayer | [Shape roles](../../crates/nxrt-ep-amdgpu/src/recurrent_region/proof/writer.rs) consume one slot per new literal and validate repeated roles. The [paired call](../../crates/nxrt-ep-amdgpu/src/recurrent_region/proof/paired_q8/wire.rs) requires twelve fixed inputs and three outputs | `recurrent_writers_reconstruct_state_and_shared_literals_after_reload` and `paired_q8_survives_reload_and_rechecks_owned_ports` |

On the patch based on 9a16e897a, run the following host batch.

```sh
cargo test --locked --lib -p nxrt-ir -p nxrt-optimizer -p nxrt-ep-api \\
  -p nxrt-ep-drift -p nxrt-ep-amdgpu -p nxrt-ep-cpu -p nxrt-ep-cuda \\
  --features fusion-ablation --no-fail-fast
```

The batch passed 5,140 tests with 324 ignored. The separate Drift Metal
command in the fixed operator migration batch passed 213 of those ignored
tests. HIP and CUDA device execution and latency remain unverified.

### Evidence for the first P1 change

On the patch based on a5a7306fe, [Selection](../../crates/nxrt-optimizer/src/selection.rs)
owns call construction and rejects duplicate, unknown and consumed anchors.
Only the originating schedule can extend the batch. The Drift
[wire test](../../crates/nxrt-ep-drift/src/drift/graph/emission/private.rs)
checks these rejections, including a cloned graph with identical IDs, then
serializes the unaffected result. The [projection control](../../crates/nxrt-ep-drift/src/drift/graph/tests.rs)
uses the same batch API.

- `cargo test --locked --lib -p nxrt-optimizer -p nxrt-ep-drift --features fusion-ablation`
  passed 215 optimizer and 315 Drift tests.
- With the Metal backend selected, `tq run cargo test --locked --lib -p nxrt-ep-drift --features fusion-ablation -- --ignored --test-threads=1 drift::graph:: metal_v5_whole_graph metal_direct_projection_reports_only_emitted_work`
  selects the 119 passing hardware tests. The local run used the prebuilt
  test executable with these filters under tq.
- This evidence covers source ownership and the existing fallback. Direct
  reload without semantic discovery remains open.

### Atomic installation of closed replacements (P1)

[Graph::try_replace_node_groups](../../crates/nxrt-ir/src/graph/replacement.rs)
owns the reversible edit. The optimizer owns the selection policy. For
one-node contractions, [rewrite_batch](../../crates/nxrt-optimizer/src/selection/replacements.rs)
collects all winners on the same immutable revision. Shared attention,
quantized projections, Drift region, view and normalization passes, and
QNN partition installation also use the checked graph operation.

1. Reject incompatible imports, non-live or repeated members, competing
   producers and dropped outputs needed by a surviving or replacement
   reader. Check lexical captures separately from positional edges.
2. Move removed nodes, collected intermediates and indexed bodies into
   a journal. Keep initializer storage and unaffected graph objects in place.
3. Validate the combined graph. On failure, restore dropped values and
   reverse the node operations in arena order. Reconnect edges, return
   bodies to their owners and restore artifact ownership. On success,
   publish the requested import.

The transaction covers one batch. It does not undo earlier pass runs,
provider side effects, or direct edits outside that call. Compilation
on an isolated revision can still discard the entire candidate, including
multiple extensions, after checking the final graph. Providers remain
responsible for the numerical semantics of each replacement.

Run `cargo test --locked -p nxrt-ir --lib -- graph::tests::failed_group_validation graph::tests::checked_group_preserves graph::tests::replace_node_groups`.
The tests inject a cross-group cycle and a missing public result, compare
the original graph and subsequent allocations after failure, and retry on
the same graph. A nested reader keeps its captured input live even after
the ordinary edge moves. The sequential controls check successful removal,
orphan collection and ports shared by replacement groups.

The checked edit detaches every member of a group before collecting
orphan values. The unchecked edit preserves the sequential behavior
above. Run `cargo test --locked -p nxrt-optimizer --lib batch_preserves_live_ports`
to check that an unrelated slot is refused without consuming a reservation
and that a consumer can keep its slot while the group's two intermediate
values disappear. ANE tests also check the original placement IDs after
absorbing an upstream normalization.

Validation tracks written arena slots directly. For valid edges it checks
the consumer set without allocating a sorted list. Sort only a defective
set when emitting the complete diagnostics. The regression
`validation_keeps_every_defective_use_in_slot_order` covers repeated uses.

On Apple Silicon the release comparison below used c598f535b as the
control. The graph chains Sigmoid and Mul pairs. Contract every first,
fourth or sixteenth pair into one call. Each arm includes the import,
replacement and final graph validation. Timings exclude construction,
output checks and destruction. The default tq queue ran four warmup
and 31 measured ABBA cycles. Values are upper medians of 62 samples per
arm in microseconds.

| Source nodes | Calls installed | Original | Checked |
| ---: | ---: | ---: | ---: |
| 128 | 64 | 22.79 | 21.04 |
| 2048 | 64 | 169.79 | 107.67 |
| 2048 | 1024 | 356.58 | 332.17 |
| 8192 | 1024 | 933.17 | 778.58 |

These results apply to previously validated batches. They do not measure
passes that formerly skipped structural validation, model startup, or
steady-state inference.

The placement-slot follow-up compared checked installation against
1e69f3fc8 in the same release process. A chain of Sigmoid and Mul pairs
was replaced by Swish calls using every pair or a fixed interval. Three
runs of 31 measured ABBA rounds after four warmups yielded median
candidate/control time ratios of 1.041 for 128 nodes and 64 groups,
1.006 for 2,048 nodes and 64 groups, 1.001 for 2,048 nodes and 1,024
groups, and 0.974 for 8,192 nodes and 1,024 groups. The first case
cost about 0.8 µs more at installation. Each result was validated outside
the timed interval. The check exercises ordinary removal order, while
the ANE and optimizer tests exercise a retained consumer slot.

### Drift TransposeMatMulFusion evidence

[The rewrite and tests](../../crates/nxrt-ep-drift/src/drift/transpose_matmul.rs)
use the same [typed dense kernel](../../crates/nxrt-ep-drift/src/operators/fused_matmul.rs)
as graph admission. The input graph may still have a MatMul at the proposed
call ID. Probe the proposed node itself before committing. The host test
rejects a strided RHS both before and after rewriting. The existing graph
dispatch control also checks wrong dtype and incompatible inner dimensions.

Run `tq run cargo test --locked -p nxrt-ep-drift --lib --features fusion-ablation metal_reloaded_projection_dispatches_without_discovery -- --ignored`
with the native Metal backend selected. On Apple Silicon the test passed
with output [1, 5, 7] for the reloaded fixed-schema operator. A whole-graph
probe would panic. The whole-graph test below exercises a separate compiler entry.

### DriftDirectMatMul whole-graph evidence

[Selection](../../crates/nxrt-ep-drift/src/drift/graph/plan.rs) emits the
same fixed FusedMatMul schema. [Mixed rewrites](../../crates/nxrt-optimizer/src/selection.rs)
retain the other body calls in one transaction. The all-fixed compiler
entry does not run semantic discovery. Mixed graphs may still discover
patterns in the remaining standard nodes.

Run the above Metal command with filter
`metal_direct_projection_reports_only_emitted_work`. It passed after ONNX
reload with the selector enabled and disabled. The single-row case checks
zero discovery calls and the four-row control exercises standard discovery.
Both check the compiled plan, diagnostic counts and output values. The
119-test hardware selection above passed again, as did the 215 optimizer
and 315 Drift host tests. No latency conclusion follows from these checks.

### ANE activated projection pair

[The private schema and selector](../../crates/nxrt-ep-ane/src/prefill/chain.rs)
retain the packed attributes, optional bias and FP16 down bank. Revision 1
requires static contiguous tensors and constant banks. Selection checks
the closed region before mutation. The graph does not carry a Rust Region.
[Admission tests](../../crates/nxrt-ep-ane/src/prefill/admission.rs)
exercise enabled and disabled registration, encode and reload, claim and
typed selection. They reject exposed intermediates, missing activation,
insufficient program budget, incompatible versions, overridable weights
and strided down banks.

- `tq run cargo test --locked -p nxrt-ep-ane --lib --features fusion-ablation -- --test-threads=2`
  passed 280 tests with 126 ignored on macOS. The local run queued the
  prebuilt test executable. The enabled pass recorded one change and the
  disabled pass one skip.
- `tq run cargo test --locked -p nxrt-ep-ane --lib --features fusion-ablation reloaded_pair_matches_unfused_ane -- --ignored`
  requires a physical ANE. Both this test and the existing
  `half_prefill_uses_transposed_initializer_with_blockwise_enabled`
  control failed device detection on the virtual Mac. Numerical agreement,
  device dispatch counts and latency remain unverified.

### ANE packed projection boundaries

The [typed boundary selector](../../crates/nxrt-ep-ane/src/prefill/residual.rs)
preserves the runtime domain consumed by shape inference. Auxiliary slots
are checked before extracting the plain projection. Projection-to-RMS and
residual edges must be private at input slots zero and one respectively.

The same macOS command above passed 281 tests with 126 ignored after this
change. Two checks narrow the claim.

- `reloaded_boundary_matches_disabled_host_path` observed one change or
  one skip, reloaded both graphs and executed the one-row Host fallback.
  All 32 elements equaled the known projection plus the varying residual.
  No ANE dispatch was expected or observed.
- [`fold_post_rms_only_across_private_results`](../../crates/nxrt-ep-ane/src/prefill/norm.rs)
  checked admission after reload for packed linear and SwiGLU, including
  rejection of a malformed epsilon and an overridable scale. It does not
  measure device execution or cover every rotary and attention variant.

### CPU and CUDA MatMulNBits bias

[Shared selection and rewrite](../../crates/nxrt-optimizer/src/recognition.rs)
preserve the Add output ID and name, require a single private edge and
check compatible shapes, dtypes and optional slots. Each provider supplies
its own admission and lowering. The pass runs only by provider request.

- [CPU](../../crates/nxrt-ep-cpu/src/optimizer.rs) emits a revision 1
  `pkg.nxrt._private.cpu::MatMulNBitsBias`. The
  [kernel](../../crates/nxrt-ep-cpu/src/kernels/matmul_nbits.rs) defers
  folded bias until after the projection store conversion. An authored
  bias keeps its original arithmetic. The packed weight uses the existing
  NBits retention estimator.
- [CUDA](../../crates/nxrt-ep-cuda/src/optimizer.rs) emits
  `pkg.nxrt._private.cuda::FusedProjectionNBits` v1 in Native partitions.
  Asymmetric zero points survive. Group indices and overridable biases
  are declined. BF16 staging through FP16 cannot preserve the BF16
  projection store before Add, so that Add stays separate.

Run `cargo test --locked --lib -p nxrt-ep-cpu -p nxrt-ep-cuda --features fusion-ablation -- optimizer:: folded_bias_observes_the_narrow_projection_store dense_nbits_refusal_preserves_lower_precision_and_bias`.
The 21 CPU and 115 CUDA host tests passed. The two post-bias ablations
check change and skip counts. CPU checks wire reload and kernel creation.
A separate CPU kernel test distinguishes the FP16 and BF16 half-ULP
cancellation results for authored and folded bias. No CUDA hardware or
latency claim follows from these tests.

`cargo test --locked -p nxrt-session --test projection_fusion` passed all
six tests. The biased gate ran against a reference with an exposed projection
that forces the Add to survive. Native outputs matched byte for byte. The
two projections remain separate in both cases. The full diagnostic library
runs passed 3007 CPU tests (34 ignored), 953 CUDA host tests (67 ignored)
and 215 optimizer tests. The first run caught the missing CPU cache
classification and CUDA coverage entry. The counts are from the reruns
after fixing each issue.

### AMDGPU residual RMS and Swish product

[Closed selection](../../crates/nxrt-ep-amdgpu/src/closed.rs) reserves
multi-node regions with explicit result ports. The plugin validates the
partition again. The two revision 1 calls no longer carry a Rust artifact.

- [ResidualRms](../../crates/nxrt-ep-amdgpu/src/residual_rms.rs) fixes
  last-axis FP32 normalization. The wire test drops the original graph,
  restores both live results in the correct order, reads a nondefault
  epsilon and rejects malformed epsilon, shapes and revisions.
- [SwishMul](../../crates/nxrt-ep-amdgpu/src/swiglu.rs) decodes the
  ordered gate and multiplier for both source Mul orders. A stale replay
  binding with swapped operands is rejected. Standard single-node SwiGLU
  has a direct replay path. The adapter requires at least two members,
  so the pass no longer reports a one-node proposal it cannot apply.

On Apple Silicon, `cargo test --locked -p nxrt-ep-amdgpu --lib` and the
same command with `--features fusion-ablation` each passed eight tests.
The diagnostic cases observe one Device proposal or one skip per rule,
with zero applied changes during proposal generation. The Linux path
passed `cargo clippy --locked -p nxrt-ep-amdgpu --tests --features fusion-ablation --target x86_64-unknown-linux-gnu -- -D warnings`.
These checks leave HIP execution, actual captured launches, numerical
agreement and performance open.

### Drift fixed Snake and projection dispatch

The fixed program path in `drift/graph/fixed.rs` checks the typed call on
its actual revision. `Schedule::fixed` submits the complete signatures to
the same Selection batch as the remaining body definitions. A reloaded
`pkg.nxrt._private.drift::Snake(x, alpha, gain) -> y` requires contiguous
FP32 tensors and matching channel broadcast geometry. Its disabled kernel
uses separate multiply, sine, square, scale and residual operations.

Run `cargo test -p nxrt-ep-drift --lib --features fusion-ablation` and,
with the Metal backend configured, rerun with
`-- --ignored --test-threads=1 metal_reloaded_snake metal_snake_activation metal_direct_projection_reports_only_emitted_work metal_reloaded_projection_dispatches_without_discovery`.
The four Metal tests passed locally. The Snake wire test drops the producing
graph, checks zero discovery calls, distinct plans and exact hit/skip counts,
and compares both executions against a scalar oracle on two batches with
five-channel tails. An extra attribute rejects the call. The source test also
publishes the intermediate sine. This establishes replay and dispatch, with
no latency claim.

### Drift replay with standard consumers

A private call may feed standard ONNX operators. The terminal primitive
decoder in `graph/operators.rs` supplies the same unary, shader or binary
choice for replay and normal emission. Replay checks declared results,
including broadcast geometry. Standard GLU, activation and scan calls
reuse the math and activation validators. The direct path requires at
least one Drift call. A remaining sigmoid product or squared sine can
still participate in Swish or Snake fusion, so these graphs continue
through preparation. Other layout-dependent operators may also require
discovery.

`replay_checks_pointwise_ports_and_keeps_source_candidates` checks all
27 standard consumers, missing operands, output dtype and extent mismatches,
overloads and source candidates. The Metal test
`metal_reloaded_snake_with_standard_pointwise_consumers` serializes the
winner and drops its source. It runs with the Snake kernel enabled and
disabled, requires different emitted plans and zero new discoveries, and
compares all 27 outputs against independent scalar references. The scan
uses a singleton axis in this fixture. Longer scans have separate math
tests. The Drift Metal workflow checks the exact number of replay tests.

### Drift replay with static views

[View validation](../../crates/nxrt-ep-drift/src/drift/graph/views.rs)
keeps a private graph on the direct path when the surrounding FP32
transformations are fully determined. WordLayout checks Identity, Flatten,
Squeeze with explicit or implicit axes, Unsqueeze and Reshape. The
transpose and concat parsers validate permutation and concatenation
geometry. Static Gather, GatherND, Slice, Expand, Tile and Pad share
bounds and shape checks with emission.

The planner checks each parameter slot independently. Integer vector
parameters can come from immutable initializers or Constant nodes. A
Constant with an observable result or a runtime reader cannot be erased.
Scalar Gather needs an immutable initializer for the static route.
Overridable inputs, unresolved geometry and unsupported storage remain
on the preparation path. Existing checks for pending source fusions
still run before direct replay.

The [shared fixture](../../crates/nxrt-ep-drift/src/drift/graph/fixed/view_tests.rs)
covers 13 operators in 14 configurations. Run the host check with
`cargo test --locked -p nxrt-ep-drift --lib replay_requires_exact_view_shapes_slots_and_immutable_parameters`.
It validates initializer and serialized vector Constant inputs, missing
data, incorrect declared outputs, public literals and overridable
parameters. The Metal check starts from the standard Snake expression,
serializes the winning revision, drops the source graph and runs both
physical alternatives. Both must keep the discovery counter unchanged
and reproduce all 14 outputs exactly. The workflow includes the test in
the [exact Metal list](../../.github/workflows/drift-ep.yml).

The batch based on 84b4bbacb passed 324 host tests, the 51-model
host matrix and 216 selected Metal and fixture tests. For a regression
check, build the release benchmark and plugin as in the Drift source
matrix below. Keep both binaries from each build together. Run that
matrix under tq with five warmups and 51 pairs in base, candidate,
candidate, base order using the same Metal pipeline cache. All 612
comparisons passed with matching rule IDs, replay counts and maximum
absolute errors across builds. For each model divide the mean of its two
enabled candidate medians by the corresponding baseline mean. The median
ratios across 51 models were 1.012 for rewrite, 1.009 for compiler and
1.009 for plugin.

Three rewrite cases exceeded 5% in both pairs. A follow-up grouped the
two versions of each case together, including the largest mean increase
on the other two routes. In the matrix script call `check` for each
model and route with 151 pairs, alternating the benchmark and library
paths in ABBABAAB order and then BAABABBA (A is the base). The table
gives the median of eight enabled medians per build, base/candidate in
microseconds.

| Model | Rewrite | Compiler | Plugin |
| --- | ---: | ---: | ---: |
| TensorScatterPair-linear | 314.3/315.6 | 318.2/318.2 | 320.9/320.5 |
| ProjectedGLU-bf16-GeGLU | 313.7/301.7 | 324.6/323.0 | 305.9/305.2 |
| GatedRMS-sliced | 273.9/273.9 | 282.6/284.1 | 281.8/285.3 |
| ResidualAddRMS-dual | 285.5/286.5 | 287.2/285.9 | 299.7/298.7 |
| SplitGLU-bf16-SwiGLU | 287.6/281.2 | 280.4/280.1 | 284.9/284.2 |

All 240 follow-up comparisons passed. The three rewrite slowdowns did
not reproduce. The SplitGLU compiler median rose 3.7% in the first order
and fell 0.6% in the reverse order. Its private call alone has no terminal
view. The largest combined increase was 1.3% for the GatedRMS plugin.
These timings do not isolate a cause. This regression sample measures
existing workloads and excludes the new 14-output correctness fixture.
It does not establish end-to-end throughput parity.

### Drift SumSquares replay

The L2 pattern owns only the square and reduction. Its fixed call
`pkg.nxrt._private.drift::SumSquares(x, axes) -> sum` accepts contiguous
FP32 [1, 1, H, 128] input and [1, 1, H, 1] output with an immutable INT64
axis of 3 or -1. Epsilon addition, square root and division remain visible
standard nodes. Replay checks their ports, dtypes and broadcast shapes.
Disabling DriftL2Square selects multiply and reduction primitives.

Run the host test `replay_checks_reduction_axis_and_arithmetic_ports` and
the ignored Metal test `metal_reloaded_sum_squares_preserves_normalization`
with the same feature and backend as above. Both passed locally. The
Metal test reloads the selected program, checks enabled and disabled plans
without discovery and compares three heads (including an all-zero head)
to an FP32 reference within 1e-6. These checks cover this specific
geometry and do not measure latency.

### Drift ProjectionPair

`pkg.nxrt._private.drift::ProjectionPair(x, router, gate_weights) -> (scores, gate)`
computes the product with the transposed router and a sigmoid of the dot
product with the gate vector. The router has shape [N, K]. A [1, K] gate
row supports 1–16 activation rows. The direct [K, 1] variant requires one
activation row, K divisible by 32 and N divisible by four. Both paths
require contiguous FP32 values and at least four router columns.

Selection preserves the graph interface by ValueId even when producer
order and schema order differ. A static Reshape remains a logical operand.
The executing graph supplies the physical backing and the shader can read
flat aligned rows. Without the subgroup kernel, two products and a sigmoid
implement the same signature.

Run `cargo test -p nxrt-optimizer --lib fixed_ports_preserve` and the
Drift host test `paired_projection_reuses_only_a_private_column`. On Metal
use the fusion-ablation build with
`-- --ignored --test-threads=1 metal_reloaded_projection_pair metal_v5_paired_projection`.
The wire fixture publishes the gate first and checks both results against
scalar references in three cases, covering a column, a row with five
router outputs, and a reshaped bank. The same serialized winner runs with
and without the fused kernel. Neither execution may rediscover the source.

#### Provider ordering and release measurements

Run `DriftProjectionPair` ahead of `TransposeMatMulFusion`. On the parent
5a4f995c5 the two standalone products consumed both transposes. Disabling
only the singleton rewrite let regional fusion take over. Neither path
hit `DriftOrderedMatMuls`. The provider now uses the same Selection and
geometry checks as the graph compiler. Disabling the pair rewrite restores
two singleton products. Disabling just the compiler rule retains the pair
and emits separate matrix products and a sigmoid.

To reproduce, build `cargo build --release -p nxrt-bench --no-default-features
--features ablate-drift --bin nxrt-bench`. Use a static opset 29 FP32 graph
with inputs x [M,2048], w [128,2048], g [1,2048] in that order. Transpose w,
multiply x by the result, transpose g, multiply x by that result and apply
Sigmoid to the second product. Publish the sigmoid first and the first
product second. Supply intermediate shapes. Use the default benchmark
inputs and repeat for M=1 and M=8.

```sh
tq run nxrt-bench ablate --ep drift --library "$METAL" --model "$MODEL" \
  --fusion drift/DriftProjectionPair --exact --warmup 15 --runs 151
tq run nxrt-bench ablate --ep drift --library "$METAL" --model "$MODEL" \
  --fusion drift/DriftOrderedMatMuls --exact --verify-only
```

Apple Silicon Metal measurements in microseconds per session run, median
of four run medians per build. The interleaved order was ABBABAAB. A was
5a4f995c5 with TransposeMatMulFusion as its ablation target. B included
the earlier pair pass. The third column of measurements uses B's paired
control within each run.

| M | A default | B default | B pair rewrite off |
|---|---:|---:|---:|
| 1 | 793.23 | 305.48 | 794.65 |
| 8 | 1185.52 | 336.23 | 1120.17 |

Both B rules reported one change by default and one skip under their
respective exact controls. Both comparisons had maximum absolute error
zero. This measures only the described subgraphs on this machine.

For an independent correctness check, use Python `random.Random(6859)`
to generate little-endian FP32 uniform samples in [-0.25, 0.25] in order
w, g, x for one row, x for eight rows. Pass the files via `--input` with
`--exact --verify-only`. At M=1 and 8, maximum absolute errors were
6.86e-7 and 1.67e-6 for the rewrite and 1.20e-6 and 1.67e-6 for kernel
selection (rounded up). Both passed the default tolerances. The random
results do not establish bitwise agreement.

### Drift permuted sigmoid gate

`pkg.nxrt._private.drift::PermutedGate(source, data, target, flat?) -> output`
swaps group and channel axes of [1,1,G,C,W], applies the optional flat
reshape followed by the target reshape, and multiplies the sigmoid by
data. W must be positive and divisible by four. G and C must each be at
least two. The shape operands are immutable INT64 vectors. A Constant
used exclusively as a validated parameter needs no GPU dispatch. Replay
keeps observable constants out of that shortcut.

The gate can be absorbed into a larger gated RMS operation. Count the
proposal during selection and the change only at emission. Disabling
the standalone gate selects transpose, view, sigmoid and multiply primitives.
Check `folded_gate_requires_private_views` and
`replay_checks_reduction_axis_and_arithmetic_ports` on the host. With the
Metal backend and fusion-ablation feature, run
`-- --ignored --test-threads=1 metal_reloaded_permuted_gate metal_v5_whole_graph_sliced_permuted_gated_rms`.
The latter checks one proposed gate, zero emitted gate kernels and one
gated RMS change. The GatedRMS wire checks below cover replay of the larger operation.

### Compound dispatch accounting

An enabled proposal may lose its dispatch to a larger kernel. In the
fusion-ablation build, run the ignored Metal tests
`metal_v5_whole_graph_q8_half_pair_and_la_gated_rms` and
`metal_v5_whole_graph_swiglu_router_and_rotary_pair`. Both passed locally.
The first checks that linear attention absorbs gated RMS without counting
a standalone RMS dispatch. The second checks the combined router and
then separates the input edges while binding identical bytes. A standalone
SwiGLU appears after the first split. The ordered projection pair appears
only while the router and scalar gate still share an activation. Counts
for these compiler rules refer to emitted operations. Graph pass changes
are measured separately.

### Drift GatedRMS

`pkg.nxrt._private.drift::GatedRMS(input, scale, gate) -> output` computes
last-axis FP32 RMS normalization followed by multiplication with the
sigmoid of the gate. It preserves the intermediate FP32 rounding points.
The attributes are epsilon (default 1e-5), groups and offset (default 0).
With groups zero the gate has the activation shape and offset must be zero.
With G groups and H heads, C = H / G and output head h reads source head
(h mod G) × C + floor(h / G). The source is either [1,1,G,C,W] or a flat
bank starting at offset **elements**. The implementation checks range
and alignment before converting to float4 indices.

The provider and whole-graph planner share `gated_candidate`. The provider
leaves linear-attention readouts available for their compound kernel.
`Selection::rewrite_specialized` permits a validated constant parameter
to disappear only when the provider identifies every use inside the
region as encoded. This call handles static Slice and Reshape parameters.
The ordinary mixed rewrite still requires all inputs. The typed call
needs neither source nodes nor a saved body for its fallback.

Run `fixed_ports_preserve_value_identity_in_schema_order` in nxrt-optimizer
and `gated_rms_provider_preserves_observable_views_and_checks_layout` in
nxrt-ep-drift. In the Metal fusion-ablation build run
`-- --ignored --test-threads=1 metal_reloaded_gated_rms metal_v5_whole_graph_sliced_permuted_gated_rms metal_v5_whole_graph_q8_half_pair_and_la_gated_rms`.
The wire test covers direct, grouped and two sliced layouts. It rejects
an out-of-range offset and compares both policies to a scalar oracle after
dropping the source. The attention test checks the earlier pass leaves the
larger candidate intact.

#### Release evidence

Build nxrt-bench as in ProjectionPair. Use FP32 inputs x [1,1,32,128],
scale [128] and g. Apply Sigmoid to the prepared gate, RMSNormalization
to x with axis -1 and epsilon 1e-5, then multiply the results. Use opset
29 with static intermediate shapes. The direct gate has the shape of x.
For grouped storage transpose [1,1,4,8,128] with permutation [0,1,3,2,4]
and reshape to x's shape. For sliced storage take [4096,8192) on the
last axis of [1,1,8192] and reshape to grouped storage first. Use
constant INT64 vectors for all view parameters.

```sh
tq run nxrt-bench ablate --ep drift --library "$METAL" --model "$MODEL" \
  --fusion drift/DriftGatedRmsFusion --exact --warmup 15 --runs 151
tq run nxrt-bench ablate --ep drift --library "$METAL" --model "$MODEL" \
  --fusion drift/DriftGatedRms --exact --verify-only
```

On Apple Silicon Metal, A was the saved aa526dd07 release and B included
the typed gate and provider rewrite. The runs used ABBABAAB under one tq
lock. A used MLDriftFuseSigmoidMul for direct inputs and MLDriftFuseRegions
for both other cases as exact ablation targets. Values are medians of four
run medians in microseconds per synthetic session call.

| Gate | A default | B default | B rewrite off |
|---|---:|---:|---:|
| Direct | 594.50 | 276.12 | 596.65 |
| Grouped | 858.85 | 281.38 | 864.85 |
| Sliced | 1115.25 | 274.52 | 1130.21 |

All three default plans changed both rules once. Turning off the rewrite
restored the earlier graph. Turning off the kernel retained GatedRMS and
dispatched separate primitives. The maximum absolute error against the
rewrite control was below 6e-8 for default inputs and 9.54e-7 for random
inputs. The kernel controls matched exactly for these inputs. To reproduce
the random check, use Python random.Random(6859) for 4096, 128 and 8192
uniform samples in [-3,3] in input order, written as little-endian FP32
via `--input`. Use the first 4096 gate values for direct and grouped cases.
These timings do not measure model throughput.

### Drift packed SwiGLU and shared router

The Drift domain at version 1 now has two executable signatures.

- `PackedSwiGLU(x, gate_weights, up_weights) -> output` uses integer attribute
  `bits` equal to 4 or 8 for GGUF Q4_0 or Q8_0. Both banks store N rows of K
  elements in flat UINT8 buffers. The final dimensions of x and output
  define K and N. The call computes Swish(x @ gate_weights.T) multiplied
  by (x @ up_weights.T) with FP32 activations. Integer activation arithmetic
  is a separate contract and cannot be dropped.
- `Q8SwiGLURouter(x, gate_weights, up_weights, router, scalar_weights)`
  returns that Q8_0 product, router scores and sigmoid gate in that order.
  The last two products use the ProjectionPair contract. No workgroup size,
  bank address or source projection ID is serialized.

The provider probes closed projection replacements before parallel grouping.
Only the winning regions change. The router pass composes the typed calls
after ProjectionPair. The whole-graph compiler can also discover the compound
directly. A disabled router kernel can dispatch both smaller kernels. A
disabled packed kernel executes separate projections and elementwise ops.
The graph and compiler counters track different choices.

Run the following in the default benchmark queue with the built Metal library.
The packed and router tests in `drift/tests/decoder_block.rs` check provider
order, then encode the whole-graph winner, discard discovery and source state,
and compile the decoded graph with and without the corresponding kernel.
They compare all outputs to FP32 references. The Q4 case includes a tail
slice. Host tests cover observable projections, inherited versions and
integer activation rejection.

```sh
tq run env NXRT_ML_DRIFT_BACKEND_LIBRARY="$METAL" cargo test -p nxrt-ep-drift \
  --lib --features fusion-ablation -- --ignored --test-threads=1 \
  metal_v5_whole_graph_q4_0_swiglu_and_scalar_gate \
  metal_v5_whole_graph_q8_swiglu_and_scalar_gate \
  metal_v5_whole_graph_swiglu_router_and_rotary_pair
```

For release ablation use the ProjectionPair bench build. Use opset 29 and
declare intermediate shapes. Each bank goes through DequantizePacked with
shape [512,1024] and format `gguf:q4_0` or `gguf:q8_0`, Transpose and MatMul
with shared x [1,1,1024]. Feed gate then up to SwiGLU. Repeat with the two
chains each replaced by `pkg.nxrt._private::PackedMatMul` version 1. For the
Q8 router add MatMul(x,Transpose(wr)) and Sigmoid(MatMul(x,ws)) and publish
the three outputs in signature order. Supply raw inputs in order x, wg, wu,
then wr [64,1024] and ws [1024,1] for the router. Reset Python random.Random(6859)
per model. Use little-endian FP32 uniform(-0.125,0.125) for float inputs.
For each of 16384 blocks per bank write FP16 scale 1/256 then randbytes(16)
or randbytes(32) respectively.

```sh
tq run nxrt-bench ablate --ep drift --library "$METAL" --model "$MODEL" \
  --fusion "drift/$RULE" --exact --warmup 15 --runs 151 \
  --input x=x.raw --input wg=wg.raw --input wu=wu.raw
```

Append `--input wr=wr.raw --input ws=ws.raw` for the router. Use
`DriftPackedSwiGluFusion` or `DriftSwiGluRouterFusion` for the graph.
Remove the Fusion suffix for the corresponding kernel. Both input forms
passed all six exact controls with distinct plans and one skip per control.
Kernel maximum absolute differences were 4.66e-10, 3.58e-7 and zero.

| DequantizePacked source | Default µs | Graph rule off µs | Max absolute difference |
| --- | ---: | ---: | ---: |
| Q4_0 | 335.08 | 1023.88 | 6.99e-10 |
| Q8_0 | 396.69 | 774.96 | 4.77e-7 |
| Q8_0 with router | 453.42 | 845.54 | 0 |

These are medians of four process medians per graph on one Apple Silicon
Metal host. Disabling the router pass retains both smaller calls. These
micrographs do not establish end-to-end model throughput.

### Drift Q8 gated projections

`pkg.nxrt._private.drift::Q8GatedProjection(x, weights, gate) -> output`
version 1 uses the integer attribute `input_gate` to specify multiplication
order. The call rejects a missing mode. Both modes require FP32 arithmetic
and a flat UINT8 Q8_0 bank of exactly N × (K / 32) × 34 bytes.

- Mode 0 projects x first and multiplies by one supplied scalar per row.
  The gate has the same leading dimensions as x and final dimension 1.
  This path supports 1–8 rows. The scalar may already be a sigmoid output.
- Mode 1 flattens a single dense activation into the gate shape, multiplies
  it by the supplied vector, then projects it. The output width must be a
  multiple of four. A private head transpose can disappear only when it
  preserves element order. Resolve the actual Reshape target before dropping
  its immutable argument. An externally visible product stays in the graph.

The provider rewrite runs after packed projections and gated RMS. It leaves
stream writeback inputs available for the larger shared-down candidate.
The compiler can discover either mode independently. A serialized call runs
with the kernel disabled by emitting a plain packed projection and a separate
multiply in the specified order. The scalar gate counter changes only when
its kernel survives compound selection.

Run these tests with the same environment as the packed SwiGLU replay tests.
They check the production passes and separately discard the source graph
before decoding and executing the selected call. The host test also checks
an observable intermediate and a conflicting reshape target.

```sh
cargo test -p nxrt-ep-drift --lib --features fusion-ablation q8_fuses_vector_input_gate_after_head_views
tq run env NXRT_ML_DRIFT_BACKEND_LIBRARY="$METAL" cargo test -p nxrt-ep-drift \
  --lib --features fusion-ablation -- --ignored --test-threads=1 \
  metal_v5_whole_graph_q8_swiglu_and_scalar_gate \
  metal_v5_whole_graph_writeback_grouped_rms_and_q8_input_gate
```

Use the preceding release ablation command with inputs x, w, g. For the
scalar cases use x [1,M,1024], g [1,M,1] and M equal to 1 or 8. Decode w
as Q8_0 [512,1024], transpose it, run MatMul and multiply by g. For the head
case use x [1,8,1,128], Transpose with permutation [0,2,1,3], Reshape to
[1,1,1024] and multiply by g [1,1,1024] before MatMul. For each model reset
the same random generator and use the same input distributions as the
SwiGLU checks, drawing x and g first and then w. Set RULE to
`DriftQ8GateFusion` or to the independent compiler control
`DriftQ8ScalarGate` or `DriftQ8VectorGate`.

| Source | Default µs | Graph rule off µs | Max absolute difference |
| --- | ---: | ---: | ---: |
| One scalar | 280.48 | 544.79 | 1.12e-8 |
| Eight scalars | 325.13 | 670.15 | 4.10e-8 |
| Head view and vector | 294.23 | 579.58 | 2.24e-8 |

All six exact controls changed the plan and skipped the requested rule once.
Disabling only the kernel produced zero maximum absolute difference for all
three inputs. Times are medians of four process medians per graph with 15
warmups and 151 measured runs on Apple Silicon Metal. These micrographs
do not exercise grouped shared-down or establish model throughput.

### Drift Q8 projection pairs

`pkg.nxrt._private.drift::Q8ProjectionPair` version 1 takes one FP32
activation row, two flat Q8_0 banks and optional FP32 channel biases A and B.
It returns two independent FP32 products. The last activation and output
dimensions specify K and N. Both banks must contain N × (K / 32) × 34 bytes.
Both outputs preserve the input prefix. N is a multiple of four up to 1024.

The provider specializes exactly two equal-width Q8_0 banks after the
parallel grouping pass. A retained dependent stage stays intact. The
whole-graph compiler can select the same call directly from two projections.
It gives the larger QKV fusion priority and counts the pair only when its
shader runs. Selection verifies that each proposed bias is available at
the anchor and the raw projection has no other reader. If only the second
bank has a bias, the builder can swap the complete bank, bias and result
triples to keep optional inputs dense. Existing graph outputs retain their
original order and identities.

For Q8ProjectionPair, Q8QKVGatedProjection and Q8HalfPair, the same
read-only ONNX value may occupy multiple slots. Keep these edges through
serialization. [Standalone preparation](../../crates/nxrt-ep-drift/src/drift/graph/standalone.rs)
extracts unique graph inputs, then creates independent typed formal inputs
for repeated reads in slot order. It copies no tensor data. A caller may
change one weight or bias independently on the next invocation. Writable
state and optional holes do not gain alias permission.

Run `metal_shared_projection_ports_rebind_by_slot` with the same command
below to vary bank and bias separately on one reloaded kernel. The default
`scripts/check_drift_ablation.py` suite covers shared banks, biases and an
activation reused as the half projection bias. Use `--partitioned-only`
only for comparisons with the original 51-model baseline.

On virtual Apple Metal, with matching debug bench and plugin builds
based on 8ebbbfae6, the default verification run passed all 64 rewrite,
56 compiler and 56 plugin controls. It compared 103 reloaded outputs.
The maximum absolute difference between arms was 9.54e-7. These are
correctness checks. They do not measure release performance.

The host test `bias_selection_respects_producer_order_and_live_raw_results`
covers an earlier bias producer, a later one and a visible raw result.
Run the Metal regression with the backend selected as above.

```sh
tq run env NXRT_ML_DRIFT_BACKEND_LIBRARY="$METAL" cargo test -p nxrt-ep-drift \
  --lib --features fusion-ablation -- --ignored --test-threads=1 \
  metal_v5_whole_graph_q8_split_gate_and_kv_pair
```

That test checks one QKV change and zero separate pair changes, then
executes a standalone pair with and without an exposed raw K result.
It serializes the actual winner for the exposed case and runs it with
and without pairing after discarding source state. Biased K, biased V and
raw K must all match the scalar references within 1e-4. A bias with the
activation shape is rejected.

Use the preceding release benchmark procedure with two Q8_0 banks
[512,1024], each decoded, transposed and multiplied by x [1,1024].
For the biased graphs add a [512] vector to each product. Put the vector
first for V. Declare outputs [V,K], [biased V,biased K] or
[biased V,biased K,raw K]. Use the packed SwiGLU generation method in
order x, wk, bk, wv, bv, omitting bk and bv in the plain case.
Supply each array with its corresponding `--input`. Use exact selectors
`drift/DriftQ8PairFusion`, `drift/DriftParallelPacked` and, when applicable,
`drift/DriftPackedBias`. All eight controls changed plans. The bias controls
skipped two and one stores respectively and matched exactly. Maximum absolute
differences for disabling the graph and pair kernel were 3.58e-7 and 2.99e-7.

| Source | Default µs | Graph rule off µs |
| --- | ---: | ---: |
| Plain | 688.96 | 699.83 |
| Two biases | 590.08 | 1194.23 |
| Two biases with raw K visible | 890.04 | 928.96 |

These are medians of four process medians on Apple Silicon Metal with 15
warmups and 151 runs each. With both biases fused all four comparisons
favored the typed pair. Plain timings overlapped and reversed once. The
visible case retains a separate Add. Do not infer model throughput from
these timings.

### Drift grouped Q8 query and gate (P3 checkpoint)

The v1 private call `Q8SplitGate(x, wq) -> (q, gate)` encodes the group
count and a binary `sigmoid` attribute. The source projection has two
adjacent halves **per group**. Validate the actual Reshape target, both
unit-stride Slice intervals and the last axis before specializing. A
nonobservable INT64 Constant can lose its final reader in this rewrite.
The provider checks a temporary packed projection view and only commits
members selected for this call.

`Q8QKVGatedProjection(x, wq, wa, wb, bias_a?, bias_b?)` returns those
two results followed by the pair in bank order. Selection checks the
shared activation, available inputs and exposed results. Replay derives
matrix geometry from types and packed byte counts. Disabling the joint
kernel emits the component paths. Only surviving dispatches contribute
kernel changes.

Run the Drift library tests with `--features fusion-ablation` and run
`metal_v5_whole_graph_q8_split_gate_and_kv_pair` separately with
`--ignored` and the Metal backend configured. The test serializes the
selected calls, drops the source, checks discovery stays idle on reload
and compares both policies with an independent reference. It covers
reversed raw outputs, an activated flat gate, biased banks, a negative
Constant axis and malformed attributes.

For release Metal ablation use opset 29, IR 12, FP32 x [1,1,1024] and
DequantizePacked (gguf:q8_0) → Transpose → MatMul per bank. Reshape
2048 query columns to [1,1,8,256] and slice each half at 128. For four
outputs flatten the gate to [1,1,1024] before Sigmoid and add two
256-column banks, optionally with individual [256] Add inputs. Reverse
graph output order. Reset Python Random(6859) per model. Draw x then
Q, K, V, drawing each enabled bias immediately after its bank. Use
uniform floats in [-0.125,0.125] and blocks of FP16 scale 1/256 followed
by randbytes(32). Use little-endian raw inputs with nxrt-bench ablate
`--ep drift --exact --fusion drift/<rule>`.

Seven verify-only controls changed plans. Disable DriftQ8SplitFusion
and DriftQ8SplitGate individually on the split, DriftQ8QkvFusion and
DriftQkv individually on each joint graph, and DriftPackedBias on the
biased graph. The last skipped two stores with exact parity. Maximum
absolute difference across controls was 4.77e-7. The joint winner
counted one DriftQkv and zero component kernel changes.

| Graph | Disabled rule | Default µs | Disabled µs |
| --- | --- | ---: | ---: |
| Split | DriftQ8SplitFusion | 316.31 | 612.60 |
| Four outputs | DriftQ8SplitFusion | 333.58 | 628.54 |
| Four outputs | DriftQ8QkvFusion | 336.29 | 600.90 |
| Four outputs with biases | DriftQ8SplitFusion | 337.12 | 639.50 |
| Four outputs with biases | DriftQ8QkvFusion | 337.12 | 607.00 |

Each row reports the median of four process medians with 15 warmups
and 151 runs on Apple Silicon Metal. These comparisons isolate disabled
rules on synthetic graphs. They do not measure end-to-end model speed
or changes relative to the previous release.

### Drift mixed Q8 and half projections (P3 checkpoint)

The v1 private `Q8HalfPair(x, wa, wb, bias_a?, bias_b?) -> (ya, yb)`
encodes one Q8_0 bank and one FP16 or BF16 bank. The provider specializes
a plain two-bank ParallelPackedMatMul. It leaves larger groups and
dependent stages intact. The whole-graph compiler can also select two
independent projections before a provider pass. Both routes check one
FP32 row, exact storage extents, channel widths and layout. Both use the
same Selection checks for channel Add as the homogeneous pair.

Keep standalone slots dense. For a single half-bank bias move that bank,
bias and result to the first position. Selection restores Q8-first
shader bindings by dtype while preserving result IDs. A missing slot in
the middle otherwise reaches the runtime as an extra argument even
though compiler-only replay sees just the present values. The emitter
consumes validated matrices directly. Neither a source node ID nor a
late PackedBias rewrite is needed.

Run the Drift library tests with fusion-ablation, including the ignored
Metal test `metal_v5_whole_graph_q8_half_pair_and_la_gated_rms`. Host
checks cover a truncated Q8 buffer, a visible raw half result and dense
standalone admission. Both half types replay from serialized calls with
discovery idle, compare enabled and disabled kernels to the CPU oracle
and reject an FP32 bank substituted after reload.

Use the release ablation setup above with x [1,1,512], a [2048,512]
Q8_0 bank and a [16,512] half bank. Replace the latter dequantization
with Cast to FP32. Draw x and Q8 as above, then row-major half values
from randint(-9,9)/16, followed by any FP32 biases in Q8 then half
order. Use Add(bias, product) and expose the half result first. Disable
DriftQ8HalfFusion, DriftQ8HalfPair and, for biased graphs, DriftPackedBias
one at a time. All eight verify-only controls changed plans and reported
the matching skips. Bias controls matched exactly. Maximum absolute
differences were 2.99e-7 for graph and 1.79e-7 for kernel controls.

| Graph | Default / graph off µs | Default / kernel off µs |
| --- | ---: | ---: |
| BF16, half bias | 308.04 / 583.67 | 319.08 / 329.08 |
| FP16, no bias | 315.17 / 323.62 | 312.31 / 318.02 |
| FP16, both biases | 298.88 / 587.31 | 325.83 / 332.44 |

Each column is a separate four-process Metal comparison, with 15
warmups and 151 runs. Disabling the graph rule keeps the generic
parallel operation and any separate Adds. Disabling the kernel keeps
the private call and emits separate projections. The largest observed
difference was on biased graphs. These tests do not predict whole-model
throughput.

Cross-check against the retained #6904 release binary. Its default
plans matched all three graph-off plans. In separate batches its
medians were 543.27, 299.00 and 563.31 µs in table order. To investigate
the apparent plain FP16 regression, interleave old A and new B in
ABBA BAAB order with the same shared/ParallelPackedMatMulFusion control,
40 warmups and 501 runs each. Default process medians were 290.94 µs
for A (290.50–292.63) and 285.12 µs for B (282.08–307.83). The ranges
overlap. No consistent unbiased gain or regression was established.

### Drift stream normalization (P3 checkpoint)

The v1 private `FlatStreamRMS(input, scale)` normalizes each stream
independently and flattens the result. `ResidualAddRMS(a, b, other, scale)`
first computes the inner sum of a and b. It preserves the position of
the other operand via `other_first` and publishes the normalized result
plus an optional second result for the sum. Both carry stream count
and epsilon. Checked shapes determine token count and channel width.
Validate the actual Reshape targets before dropping their inputs.

The provider pass handles exposed boundaries before generic region
formation. Internal streams remain available for writeback and n-gram
selection in the compiler. Only the emitted shader increments its
kernel count. The residual fallback emits the two Adds and can reuse
the flat kernel. Disabling the flat kernel uses grouped views and
ordinary RMS normalization. The joint shader still produces both
physical values when the sum is private.

Run the Drift library with fusion-ablation, including the ignored
`metal_v5_flat_stream_rms_prefill_matches_reference` and
`metal_v5_whole_graph_prologue_fusions` tests. They exercise the actual
provider, round-trip the compiler winners without rediscovery, compare
against reference math with each kernel on and off and reject malformed
group counts and operand order. The host prologue test also checks a
stale shape operand and defaulted attributes.

For release nxrt-bench ablation use opset 29, IR 12 and FP32
[1,T,2048] inputs. Reshape to [1,T,4,512], apply RMSNormalization
(axis -1, epsilon 1e-6, scale [4,512]) and restore the original shape.
Use T=16 for the flat graph. For T=1 normalize c + (x + b), exposing
the sum first or leaving it private. Reset Python Random(6859) for
each model and draw uniform floats in [-1,1] for x, b and c when
present, then scale. Supply little-endian raw inputs, use
`--ep drift --exact --fusion drift/<rule>` and run verify-only first.

| Graph | Default / graph off µs | Default / kernel off µs |
| --- | ---: | ---: |
| Flat prefill | 276.67 / 809.23 | 276.38 / 289.92 |
| Residual with sum | 283.42 / 589.19 | 291.85 / 304.04 |
| Residual without sum | 274.19 / 580.79 | 275.40 / 286.29 |

Each column reports medians of four Metal processes with 15 warmups
and 151 runs. Disable DriftStreamRmsFusion for the graph comparison.
For the kernel comparison disable DriftFlatStreamRms on prefill and
DriftResidualAddRms on the residual graphs. All six changed plans with
corresponding skips and maximum absolute difference 3.58e-7. Both
residual kernel comparisons matched exactly. Most of the observed
difference comes from keeping the operations together in the runtime
plan. These are synthetic subgraph results.

### Drift conditioned n-gram gate (P3 checkpoint)

The v1 private call
`ConditionedNgramGate(keys, key_scale, query, values, output_scale, query_scale?)`
publishes a normalized stream and optionally the gated values. A residual
reader outside the region needs the second output even when the model
does not export it. The optional final scale selects local query
normalization. Omit it for an already normalized query. Epsilons, the
dot divisor and magnitude floor survive on the wire. Width comes from
the value vector. The four streams share that vector.

Test with the Drift library's host prologue and ignored Metal
`metal_v5_whole_graph_prologue_fusions` under fusion-ablation. Host
coverage includes graph-input overrides of the floor, divisor and both
axes, plus a two-call gate → residual chain. The Metal test reloads the
compiler-selected call without the source, rejects a zero divisor and
checks both policies against independent math for both query modes.
Only the fallback emits two (pre-normalized) or three (local) flat RMS
kernels. The fused shader still computes the raw value internally.

For release Metal ablation use the preceding stream setup with T=1,
four streams and width 512. Draw key, query, value, key scale, output
scale and optional query scale in that order. Value shape is [1,1,512].
Apply grouped RMS to the key and optionally the query. Multiply the
grouped rows and sum on axis -1 with keepdims. Divide by sqrt(512).
Multiply the sign by the square root of the absolute value floored at
1e-6, then apply Sigmoid. Multiply by the value expanded at -2, flatten
and apply grouped RMS again. Export raw then normalized, or only
normalized for the private raw case.

| Graph | Default / graph off µs | Default / kernel off µs |
| --- | ---: | ---: |
| Pre-normalized query | 290.96 / 1971.69 | 292.06 / 322.31 |
| Local query normalization | 300.90 / 2631.15 | 293.02 / 325.46 |
| Pre-normalized, private raw | 271.17 / 1896.10 | 274.98 / 301.96 |

Disable DriftNgramGateFusion or DriftConditionedNgramGate independently.
All six verify-only controls changed plans with corresponding skips and
maximum absolute difference 2.39e-7. Each column reports medians from
four processes with 15 warmups and 151 runs. Graph-off splits the
operations across runtime nodes. Kernel-off retains a single compiled
call. The graph comparison includes scheduling overhead. Neither
comparison measures full-model throughput.

### Drift token history and n-gram indices

`DriftNgramIndexFusion` specializes a single decode step into
`pkg.nxrt._private.drift::NgramIndex` v1. Inputs are INT64 history
[1, C] and current token [1, 1]. Outputs are indices [1, 1, H] and
optional shifted history [1, C]. The call stores eos_token and three
ordered INT64 lists. Multipliers include the current token followed by
C previous tokens, newest first. A previous EOS masks all older tokens.
Each order XORs the next wrapping product into the running value.
Each head then takes floor modulus by its positive head_vocab_sizes
entry and adds its head_offsets entry with wrapping arithmetic.

The IR owns list encoding. Drift checks C in 1–8, even H in 2–64,
equal head counts per order, table lengths and contiguous layouts.
Compact row lookup and Metal read the same schema. The indices-only
case emits no history dispatch and records no combined kernel hit.

Run `ngram_hash_fuses_history_and_indices` for source rejection and
compact lookup. With fusion-ablation and the Metal backend, run the
ignored `metal_v5_whole_graph_prologue_fusions` for serialized replay
without source discovery, both kernel policies and exact integer results.

For the two-output fixture above with history [7, 151645] and token
-5, run release `nxrt-bench ablate --ep drift --exact` separately for
`drift/DriftNgramIndexFusion` and `drift/DriftNgramHash`. Each control
changed the plan with one default hit, one disabled skip and zero
output error. Four processes per control with 15 warmups and 151 runs
gave median default / disabled times of 269.94 / 1067.29 µs for graph
specialization and 272.38 / 274.96 µs for combining dispatches.
Graph-off includes runtime scheduling. The small kernel difference
does not establish a model-level speedup.

### Drift dense SwiGLU projections

`DriftDenseSwiGluFusion` uses the same closed match and Selection
ownership checks as direct graph compilation. The v1 call
`pkg.nxrt._private.drift::DenseSwiGLU(x, gate, up)` computes
`Swish(x @ gate) * (x @ up)` with unit alpha. Both FP32 weights
have logical trailing dimensions [K, N]. The single-row implementation
requires K ≥ 256 divisible by 64 and N ≥ 128 divisible by 128.
The serialized call contains no MatMul IDs, tile choices or shader
bodies. Drift reconstructs flat bank bindings for single-use inputs.
`DriftFlatPair` selects paired tiles on a 32-lane capable subgroup.
Separate products implement the same call when that choice is disabled
or unavailable. A failed shader build propagates the error.

Run `only_closed_flat_unit_swish_pairs_fuse` for closure, shape and
device rejection. With the Metal backend and fusion-ablation, run the
ignored `metal_flat_swiglu_matches_dense_reference` to exercise both
provider controls and replay against a dense reference. For release
`nxrt-bench ablate --ep drift --exact`, use its input sequences and
disable each rule separately. The first fixture uses ONNX SwiGLU.
The second multiplies the up projection by Swish of the gate projection.

| K × N | Base default µs | Default / graph off µs | Default / kernel off µs |
| --- | ---: | ---: | ---: |
| 320 × 384 | 547.75 | 282.00 / 541.50 | 290.52 / 335.21 |
| 2112 × 128 | 844.98 | 300.44 / 844.92 | 307.02 / 444.19 |

Each cell reports the median of four release processes, 15 warmups and
151 runs per arm under the default tq queue on Apple Silicon. Alternate
base and candidate order. The b78440247 default used Region and did not
hit DriftFlatPair. Its plans matched graph-off exactly in every round.
Each candidate control changed the plan with one hit and one skip.
Maximum absolute difference was 1.50e-8 or less. The kernel control
retains the private call and changes only its implementation.

In a separate `NXRT_DRIFT_METAL_TIMING=1` verification run the four
default calls took 0.070–0.093 ms to lower and 2.034–2.460 ms in
builder compilation. Separate products took 0.196–0.204 ms and
2.303–2.440 ms respectively. These are individual partition timings.
They do not measure session startup, cold-cache costs or model throughput.

### Ablation evidence and startup costs (P5)

The [CLI report](EP_GRAPH_PREPARATION.md#measuring-fusion-on-identical-graphs)
separates provider creation, session construction, first use and warm
execution. The registry workflow runs the bench tests and verifies
untimed CPU controls. `scripts/check_fusion_registry.py --bench BIN
--mlx-library LIB` also checks active and inactive dynamic plugin reports.
A compiler control needs real emitted operations in both arms. Blank
entries do not qualify. A grouped control fails if a disabled member
reports a committed change.

On Apple Silicon the CPU and MLX Swish controls and the four Drift
dense SwiGLU controls passed with three warmups and eleven runs. All
six timed arms reported the expected observed rule, all three startup
intervals in both sessions and distinct plans. CPU exact Activation
alone left Swish in both plans because LocalSwish took over. That arm
returned unverified and omitted all timings. The CPU family control
removed both alternatives. QNN coverage here is catalog discovery only.

### Drift TensorScatter pairs

`pkg.nxrt._private.drift::TensorScatterPair` v1 takes past A, updates A,
past B, updates B and optional INT64 starts [batch]. It returns both
updated caches in that order. The axis is normalized and positive.
Circular mode is a 0/1 attribute. Omitted starts mean zero. Compatible
FP32 updates can narrow into FP16 or saturating E4M3FN storage. A
common geometry check covers the input ports, output sizes and vector
alignment. A chain where B reads A's result cannot use this signature.

`DriftTensorScatterFusion` rewrites terminal static outputs. Keep
symbolic alias negotiation and consumer-dependent layouts in the
partition compiler. It emits the same signature after specialization.
In-place dispatch needs two live binding proofs. Neither a serialized
attribute nor an old pointer authorizes mutation. Disabling
`DriftTensorScatterPair` retains the call with independent writers and
one shared bounds check. The narrow standard writer also works after
a one-node opset upgrade when ports, normalized axis and mode agree.

Run `tensor_pair_requires_independent_matching_writers` on host. With
fusion-ablation and the Metal backend run the ignored
`metal_reloaded_tensor_pair_checks_both_caches` and
`metal_v5_tensor_scatter_whole_graph_linear_circular_and_in_place_kv`.
These cover source-free replay with both kernel policies, rejection
in batch two, retry, high INT64 offsets, a chained update and symbolic
FP16 aliasing. The serialized replay itself uses independent outputs.

Release `nxrt-bench ablate --ep drift --exact` results on Apple Silicon.
Use two [2,2,128,64] caches and [2,2,3,64] updates at axis -2, opset 24.
The half case uses FP32 updates with Cast before each standard writer.

| Case and starts | Default / graph off µs | Default / kernel off µs |
| --- | ---: | ---: |
| FP32 implicit zero | 311.85 / 534.67 | 312.29 / 313.04 |
| FP32 linear [2,125] | 324.04 / 552.48 | 317.27 / 319.19 |
| FP32 circular [126,2³⁵+1] | 316.31 / 531.69 | 314.73 / 318.46 |
| FP16 linear [2,125] | 288.21 / 1047.23 | 287.21 / 293.56 |

Each cell uses four processes, 15 warmups and 151 runs. Timings used
the default tq queue and `NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=0` on both
arms after an initial process crashed during Metal binary archive teardown.
All eight default-cache verification reruns passed with zero maximum
absolute error. That rerun does not establish a fix for archive teardown.
Median session build time across the 16 graph comparisons was 2.761 ms
default and 2.554 ms disabled. Sessions share process caches. Graph-off
includes scheduling and any separate Cast work. The smaller kernel
differences do not establish a stable throughput gain.

### Drift ScatterElements pairs

`pkg.nxrt._private.drift::ScatterElementsPair` v1 consumes past A,
FP32 updates A, past B, FP32 updates B and shared INT64 positions.
It returns present A and B in order. Each position selects one complete
row on the normalized axis. All other position dimensions must be one.
Negative indices count from the end. The operation overwrites elements
and checks bounds, including the upper 32 bits. Cache storage may be
FP32, FP16 or E4M3FN. Narrow storage requires the corresponding Cast
semantics, including saturation for E4M3FN.

The graph pass contracts terminal static writers. The compiler also
checks reader order, shared view ownership and binding-dependent
specializations. A shared Expand remains available to other readers.
Selection checks the immutable shape input on the bypassed edge.
Two independent writers cannot consume one another's output.
The wire carries no permission to overwrite a binding. For a multi-row
call reloaded without donation, the paired shader scans the update
positions per output slice. This replay path trades throughput for
independent outputs. Live donated writes still visit only update rows.

On Apple Silicon, use the built Metal library and the Drift
`fusion-ablation` feature. Run the ignored
`metal_reloaded_elements_pair_checks_signed_positions`,
`metal_v5_scatter_in_place_host_alias_single_and_multi_row_matches_reference`
and `metal_scatter_packed_lanes_preserve_untouched_bits` tests under
the default tq queue. The first reloads both single and multi-row calls
and requires independent plans and correct results with pairing disabled.
The standalone overwrite kernel addresses each packed element separately
and requires whole words at both tensor boundaries.

For release ablation use opset 29, axis -2, two [2,2,128,64] caches
filled with -1 and -2, FP32 [2,2,1,64] updates with element i set to
(i mod 79)/16 plus 0 or 100, and INT64 [1,1,1,1] position -1.
Expand to update shape once or independently per writer. For FP16,
Cast each update to FP16 before scattering. Run `nxrt-bench ablate`
with `--ep drift --exact --warmup 15 --runs 151` and each of
`--fusion drift/DriftScatterElementsFusion` (graph) and
`--fusion drift/DriftScatterPair` (kernel). Each cell reports the
median across four processes with Metal disk caching disabled on both
arms. All comparisons changed plans with one hit, one skip and zero
maximum absolute error. All six default-cache verification reruns
also passed.

| Case | Default / graph off µs | Default / kernel off µs |
| --- | ---: | ---: |
| FP32 shared Expand | 313.27 / 537.15 | 311.75 / 314.58 |
| FP32 separate Expand | 310.75 / 536.06 | 316.15 / 317.65 |
| FP16 shared Expand | 288.10 / 1053.46 | 284.08 / 287.69 |

Graph-off includes partition scheduling, expansion and standalone
index processing. These measurements do not establish a stable
kernel-only improvement or a model-level speedup.

### Drift graph kernels across an ONNX boundary

Three graph passes previously needed provider-owned Rust objects. Their
version 1 calls in `pkg.nxrt._private.drift` now use the public operands
and attributes below. [GraphOp](../../crates/nxrt-ep-drift/src/registry.rs)
checks device capabilities at claim and preparation. The producer and the
decoder both require dense ports. An explicit incompatible stride prevents
contraction, including when the port is a result.

| Source control and call | Serialized contract | Reconstruction |
| --- | --- | --- |
| DriftPairwiseDistance → [PairwiseDistance](../../crates/nxrt-ep-drift/src/operators/pairwise_distance.rs) | FP32 [M,D] and [N,D] → [M,N]. The euclidean bit distinguishes ReduceL2 from ReduceSumSquare. | Require matching feature dimensions, Unsqueeze axes 1/0, Sub in operand order, reduction axis 2 and keepdims=0. Revalidate concrete widths on every rebind. |
| DriftPackedRows → [PackedRows](../../crates/nxrt-ep-drift/src/operators/packed_rows.rs) | UINT8 table, INT32/INT64 indices, FP32 scales, optional packed zero points → FP32 rows. Preserve bits, block_size and quantize_axis. | Static graph kernel. Require identical indices, exact scalar counts, contiguous ports and either packed zero points or the exact expanded midpoint. Replay checks logical row width even for scalar indices. |
| DriftGroupNormSwish → [GroupNormSwish](../../crates/nxrt-ep-drift/src/operators/layer_normalization.rs) | X, optional residual, scale, bias → Y. Retain the GroupNormalization attributes, norm_opset and Swish alpha. Residual modes 0, 1 and 2 mean absent, dense and per-channel. | Check affine convention, residual geometry, homogeneous FP16 or BF16 and output shape. Require Metal subgroups and tensor operations for BF16. |
| DriftIndexedAttention → [IndexedAttention](../../crates/nxrt-ep-drift/src/operators/attention/indexed.rs) | Q, K pool, V pool, optional mask, optional row bounds, optional lengths, live table → context and optional log normalizer. Carry attention_opset, context Attention attributes and four flags has_mask, has_bounds, has_lengths and repeat_key. | Reconstruct logical time from table columns and page size. Derive physical bindings from current ports and check mask broadcasting, signed bounds and output geometry. A one-column short mask and an explicitly repeated key have distinct semantics. Oversized scores and log normalizers require an eligible streaming kernel. |
| DriftComputePrefix → [ComputePrefix](../../crates/nxrt-ep-drift/src/drift/graph/prefix.rs) | A physical partition with an ONNX graph attribute named body. Formal inputs and outputs are positional. | Reapply inherited imports when needed, check types, shapes and body admission, and compile the partition. Inner value IDs need not equal outer IDs. The body intentionally retains computation for specialization. |

[Independent rewrites](../../crates/nxrt-ep-drift/src/drift/rewrite.rs)
use optimizer Selection before atomic installation, retaining each selected
slot. This covers cast views, compare/select, region formation, half
convolution, sigmoid products, activated normalization, prefixes and the
closed stream and transposed-matrix passes. IndexedAttention keeps a
joint IR transaction because several calls can bypass the same projected
page or mask. A shared producer can disappear only once and only when
every reader is accounted for.

Run `cargo test --locked -p nxrt-ep-drift --lib --features fusion-ablation`.
The three controls below check a single disabled skip with unchanged
ONNX bytes and a single active change. They drop the producing graph and
decode freshly loaded calls. Each present port is also tested with invalid
strides.

- `group_swish_only_replaces_private_supported_edges` checks FP16, BF16,
  FP32 rejection and a malformed residual declaration.
- `private_reads_keep_the_dynamic_table_across_reload` checks table type,
  missing roles and reconstructed attention geometry.
- `only_chain_before_value_sized_slice_is_hoisted` checks two outputs,
  a missing body and invalid arity.

The [Metal replay job](../../.github/workflows/drift-ep.yml) exercises
the four indexed tests for live table rebinding, masks, scalar expansion
and row bounds. It also runs `metal_group_conv_keeps_per_batch_conditioning`
and `metal_reloaded_prefix_binds_formal_inputs_by_position`. These compare
decoded execution with numerical expectations. The host controls check
source selection only. They do not time the original and disabled graphs
or establish a throughput improvement.

### Drift fixed operator migration batch

This batch removes the compiler proof enum and body expansion from Drift.
It keeps typed selection separate from the graph matcher. The executable
revision contains ports and attributes, including the live state results.
The binding phase may still extend a winner. The extension uses the original
selection and the same port validation as the initial batch.

| Area | Signature and admission | Evidence to reproduce |
| --- | --- | --- |
| Rounded Gemm, bias and residual | [RoundedProjection](../../crates/nxrt-ep-drift/src/drift/graph/fixed/rounded.rs) | `metal_residual_projection_keeps_both_rounding_points` |
| Split and projected GeGLU and SwiGLU | [GLU](../../crates/nxrt-ep-drift/src/drift/graph/math29/split/wire.rs) | `metal_projected_gate_preserves_both_rounding_points` |
| Partial rotary and paired RMS | [Rotary](../../crates/nxrt-ep-drift/src/drift/graph/fixed/rotary.rs) | `metal_v5_whole_graph_rms_rotary_and_scatter_pair` and `metal_v5_whole_graph_swiglu_router_and_rotary_pair` |
| Affine product and embedding, packed scores, normalized router | [Banks](../../crates/nxrt-ep-drift/src/drift/graph/fixed/banks.rs) | `metal_affine_projection`, `metal_affine_embedding`, `metal_v5_packed_rhs_prefill_lightning_indexer_matches_reference`, `metal_v5_whole_graph_router_preserves_ties_and_denominator_floor` |
| Stream tail and writeback | [Streams](../../crates/nxrt-ep-drift/src/drift/graph/fixed/streams.rs) | `metal_v5_stream_tail_preserves_shared_projection` and `metal_v5_whole_graph_writeback_grouped_rms_and_q8_input_gate` |
| Routed experts, shared down, sparse attention | [Compound](../../crates/nxrt-ep-drift/src/drift/graph/fixed/compound.rs) | `metal_v5_whole_graph_router_packed_grouped`, `metal_v5_whole_graph_grouped_shared_down`, `metal_v5_sparse_indexed_attention_decode_and_prefill_matches_reference` |
| Token-major convolution, channel parts, input prefix and linear attention | [State](../../crates/nxrt-ep-drift/src/drift/graph/fixed/sequence.rs) | `metal_v5_causal_conv_token_major_prefill_matches_reference`, `metal_reloaded_conv_parts_preserve_slice_order`, `metal_v5_whole_graph_causal_conv_state_stays_on_device`, `metal_v5_whole_graph_conv_la_gated_rms` |
| OHWI filters, doubled nearest resize and GroupSwish | [Spatial](../../crates/nxrt-ep-drift/src/drift/graph/fixed/spatial.rs) | `metal_spatial_group_matches_unfused_rounding`, `metal_channels_last_filter_matches_reference` and `metal_doubled_resize_checks_halos_and_fallback`. |

Run the host suites with `cargo test --lib -p nxrt-optimizer -p nxrt-ep-drift --features fusion-ablation`.
On Apple Silicon set `NXRT_ML_DRIFT_BACKEND_LIBRARY` to the trusted Metal
backend and run the ignored Drift suite through the machine queue.

```sh
tq run cargo test --lib -p nxrt-ep-drift --features fusion-ablation -- \
  --ignored --test-threads=1 --skip causal_conv::state::tests::probe:: \
  --skip whole_graph_original_gguf_q8_projection --skip source_ablation_matrix \
  --skip immutable_call_matrix
```

The first three rows exercise serialization, source destruction, reload,
direct compilation with a discovery counter and enabled/disabled execution.
The last five rows cover additional signatures in
[pre-binding replay](../../crates/nxrt-ep-drift/src/drift/graph/replay.rs).
With fusion-ablation enabled, the fixtures finish a separate plan before
physical binding, prune dead nodes for export, encode ONNX and release
the source and compiler state. They require the named private call in the
decoded model and check that compilation never enters source discovery.
Then each fixture runs the decoded graph against its numerical reference.
Run without the feature for the original source execution controls.

The private domain import supplies the schema version on reload. Only
the decoded expert call can reconstruct its packed bank version. The
resize call must recover the flat OIHW port from its own layout. Cache
casts can use the existing packed reader only for compatible, exclusive
attention inputs. Remaining unsupported mixed graphs still need planning.
Serialization and export pruning are test-only.

The [source control matrix](../../crates/nxrt-ep-drift/src/drift/graph/replay/controls.rs)
runs before serialization for all 17 private signatures. Each arm
compiles the same source with a fresh observed policy and the provider's
pass registry. Each of 19 optional rules must produce the declared change
count, zero changes when disabled, the corresponding skips and a distinct
compiled partition. LinearAttention checks four controls independently,
including two sum-of-squares dispatches. SparseAttention checks both
IndexVisibility and DriftSparseIndices. The required DriftAffineDecode
keeps its original dispatch and identical plan even when requested off
in the internal test policy.

| Source calls | Evidence in addition to the numerical replay fixture |
| --- | --- |
| ConvChannelParts, ConvInputPrefix, Filter, GroupSwish, LinearAttention, ResizeConv, StreamProjectionSlices, TokenMajorConv, Writeback | Compare every FP32 output in both plans with deterministic input data, using absolute and relative tolerance 1e-5. |
| NormalizedRouter | Compare weights with the same tolerance and INT64 routing indices bit for bit. |
| PackedRhsScores | Exercise FP8 E4M3FN, FP16 and FP32 keys with an INT64 mask, including a fully masked query and partial final workgroups. Require identical negative infinity for masked entries and absolute error below 1e-4 for finite entries. |
| RoutedExpert, SharedDown | Execute the actual packed expert banks. Require bitwise FP32 equality for routed output and absolute error below 1e-4 for shared down projection. |
| SparseAttention | Feed FP8 keys and values with duplicate, invalid and padded indices across 30 direct cases. Six more cases use group sizes 2, 4 and 32 at one and four queries. Check both packed cache reads and explicit widening on replay. Compare each control separately with absolute and relative tolerance 1e-5. |
| StreamTail | Check BF16, FP16 and Q8 projections with absolute error below 1e-5. |
| AffineEmbedding, AffineProjection | Execute the mandatory decoder under both policies and after reload. Check exact FP16/BF16 words against independent arithmetic. |

For all 15 optional calls compare every source output both with exact
disablement and with a fresh compile after ONNX reload. Rebuild physical
input spans from each executable's own slot and byte range. For mixed
ports use the [decoder fixtures](../../crates/nxrt-ep-drift/src/drift/tests/decoder_block.rs)
directly. The host adapter transports raw words without converting packed
values to floating point. For checked indexing, validate the backend status
word before reading the public results. Caller-specific references remain
independent of these cross-plan checks.

Run the exact `replay_tests` array in [Drift CI](../../.github/workflows/drift-ep.yml)
with the fusion-ablation release build and Metal backend. The [log gate](../../scripts/check_drift_replay.py)
reads the exact test names from that workflow. It requires one passing
suite, the expected controls per call and every narrow case with a
uniform run count. It checks completeness only. No performance threshold
is inferred from a shared CI runner.

#### Drift affine execution (#6928 P2 P3 P5)

The [affine fixtures](../../crates/nxrt-ep-drift/src/drift/graph/affine_projection.rs)
use typed GraphKernel bindings for every arm, including the requested-off
policy. Required decoding still commits exactly once. All source kernels
are dropped before the private ONNX round trip. The reloaded graph must
execute without another discovery pass. Selection on the compiling device
considers the 128-thread matrix kernel with a 4,096-byte slab, then a
32-thread subgroup and finally the scalar kernel. The 4,095-byte replay
excludes the matrix kernel even if tensor operations are available.

Both dtypes cover 2-, 4- and 8-bit unsigned codes. The 48 projection
cases check each output word and the padding guard, including separate
Mul and Add rounding. Six embedding cases cover positive and negative
indices and three invalid INT64 values followed by a successful retry.
Rejected calls must leave every destination word unchanged.

On virtual Apple Metal the complete 35-test release suite passed with
5 and 31 measured runs. The latter produced 210 affine records and
42 optional enabled/disabled pairs over 34 variants of 15 calls.
The affine rows below are medians of case medians in microseconds.
Each sample times synchronous GraphKernel execution after five warmups,
excluding feed preparation, output reset and reference checks. Only
the valid embedding indices [-1, 2, 4] are timed.

| Required call | Cases | Enabled | Requested off | Reload | Reload limited to 4,095 bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Embedding | 6 | 358.8 | 349.6 | 359.7 | n/a |
| Projection | 48 | 345.4 | 352.2 | 349.0 | 342.2 |

These arms run sequentially and all retain the decoder. The differences
do not measure fusion speedup. Use the command below with `runs=31` to
repeat the check. The CI smoke run sets `NXRT_DRIFT_REPLAY_RUNS=5`.

#### Post-binding Metal timings

Use the [test-only timing harness](../../crates/nxrt-ep-drift/src/drift/graph/replay/controls/timing.rs)
with the exact CI list. Run from the workspace root with a trusted
`NXRT_ML_DRIFT_BACKEND_LIBRARY` and Python with numpy and onnx installed.
The following Bash command assumes the shared machine queue is available.

```bash
set -eo pipefail
tests=()
while read -r name; do tests+=("$name"); done < <(
  sed -n '/^          replay_tests=(/,/^          )/p' .github/workflows/drift-ep.yml | grep '::'
)
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR="$(mktemp -d)"
for runs in 50 200; do
  tq run env NXRT_DRIFT_REPLAY_RUNS="$runs" cargo test --locked --release \
    -p nxrt-ep-drift --lib --features fusion-ablation -- --ignored --nocapture \
    --exact --test-threads=1 "${tests[@]}" 2>&1 | tee "replay-$runs.log"
  python3 scripts/check_drift_ablation.py --replay-log "replay-$runs.log"
done
```

Each optional drift-replay-ns row records the call, control, arm, sample count,
compile time, first call, warm median and nearest-rank p95 in nanoseconds.
The synchronous host call includes host transfers. Preparing input data,
allocating pointer arrays, resetting outputs and checking results are
outside that interval. Check each invocation against the original output.
After the first invocation use five warmups, then alternate which arm goes
first on each iteration. Run reload separately after dropping the original
graph and executables. Compile time includes planning and backend compilation
but excludes device opening, ONNX encoding and loading. Source compiles
also collect diagnostics. The first arm can populate caches for later arms.
These startup samples do not isolate the cost of matching.

Historical Apple Silicon release sample with 200 measured runs per arm following a
50-run sweep. The 29 tests passed in both runs. The 15 optional calls give
32 fixture variants and 40 exact disablements across 19 rules. Entries
are medians over variants in microseconds, in enabled / disabled / reload
order. Each variant reuses its enabled compile, first call and reload
across applicable controls. The last column shows the range of per-variant
warm median ratios (enabled divided by disabled).

| Rule | Cases | Compile µs | First µs | Warm µs | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| DriftChannelsLastFilter | 4 | 970.5 / 733.9 / 244.5 | 431.2 / 381.2 / 417.0 | 276.2 / 278.0 / 271.2 | 0.98–1.07 |
| DriftConvChannelParts | 1 | 800.8 / 795.8 / 217.3 | 530.0 / 436.1 / 464.2 | 292.9 / 301.8 / 290.4 | 0.97–0.97 |
| DriftConvInputPrefix | 1 | 267.0 / 226.8 / 238.2 | 399.8 / 435.6 / 445.4 | 260.0 / 262.1 / 258.0 | 0.99–0.99 |
| DriftConvLa | 2 | 1454.5 / 1217.7 / 941.0 | 729.7 / 672.5 / 1162.3 | 311.2 / 321.7 / 341.4 | 0.97–0.97 |
| DriftConvNorm | 2 | 1454.5 / 1248.1 / 941.0 | 729.7 / 829.0 / 1162.3 | 313.6 / 338.1 / 341.4 | 0.93–0.93 |
| DriftGroupSwish | 8 | 450.8 / 511.0 / 400.2 | 1065.7 / 649.5 / 660.8 | 327.8 / 332.0 / 324.9 | 0.98–1.00 |
| DriftGroupedSharedDown | 1 | 2111.8 / 1854.5 / 591.7 | 1284.3 / 724.2 / 1239.3 | 294.7 / 298.2 / 293.9 | 0.99–0.99 |
| DriftL2Square | 2 | 1454.5 / 1774.7 / 941.0 | 729.7 / 794.7 / 1162.3 | 315.3 / 348.2 / 341.4 | 0.90–0.91 |
| DriftLaGatedRms | 2 | 1454.5 / 1243.2 / 941.0 | 729.7 / 733.9 / 1162.3 | 314.3 / 326.6 / 341.4 | 0.96–0.96 |
| DriftPackedRhsMatMul | 1 | 1341.8 / 1980.7 / 237.5 | 441.1 / 479.3 / 820.2 | 269.2 / 292.1 / 260.7 | 0.92–0.92 |
| DriftResizeConv | 1 | 716.1 / 782.6 / 208.1 | 473.3 / 447.4 / 454.1 | 308.4 / 310.4 / 307.4 | 0.99–0.99 |
| DriftRouter | 4 | 759.4 / 530.2 / 144.7 | 370.8 / 406.9 / 378.5 | 244.2 / 276.9 / 249.5 | 0.84–0.89 |
| DriftRouterGrouped | 1 | 804.8 / 461.8 / 402.2 | 3173.6 / 2824.8 / 3678.8 | 485.0 / 488.6 / 490.8 | 0.99–0.99 |
| DriftSparseIndices | 2 | 1659.0 / 1661.9 / 559.8 | 4968.3 / 6168.5 / 8338.1 | 1847.2 / 2995.1 / 1803.9 | 0.57–0.94 |
| DriftStreamTail | 3 | 911.2 / 584.6 / 231.5 | 443.2 / 445.7 / 1120.2 | 252.0 / 252.3 / 250.0 | 0.97–1.00 |
| DriftTokenMajorConv | 1 | 1041.2 / 1180.8 / 298.5 | 511.1 / 401.7 / 434.6 | 259.7 / 282.3 / 270.0 | 0.92–0.92 |
| DriftWritebackRms | 1 | 916.5 / 668.7 / 242.6 | 441.2 / 393.5 / 408.6 | 245.2 / 254.7 / 247.8 | 0.96–0.96 |
| IndexVisibility | 2 | 1659.0 / 7165.7 / 559.8 | 4968.3 / 11025.7 / 8338.1 | 1949.9 / 4338.7 / 1803.9 | 0.43–0.55 |
| StreamProjectionSlices | 1 | 729.4 / 1421.8 / 139.8 | 391.5 / 1311.5 / 352.2 | 244.6 / 257.4 / 247.7 | 0.95–0.95 |

The first Filter fixture (ordinary Conv, batch 2, five input and three
output channels, 2×3 filter) was slower with channels-last fusion in
both sweeps. Three additional 500-run pairs gave 267.6 / 259.0,
305.1 / 288.5 and 275.5 / 269.8 µs. The other three filter variants
had lower enabled medians in all three repeats. This identifies a small
shape where the existing optimization costs time. It does not establish
a migration regression or justify a general layout cutoff. These fixtures
do not measure model throughput.

#### Stream and visibility replay

[Typed stream calls](../../crates/nxrt-ep-drift/src/drift/graph/fixed/streams.rs)
also cover the source rewrites `StreamProjectionSlices`, `StreamMix`,
`StreamWriteback` and `IndexVisibility`. Check these contracts before
considering larger regions. A projection must contain all four gate lanes
after its normalized head, even if allocation padding would hide a short
row. The mask stays internal to Drift. An explicit BOOL to FP32 Cast can
expose it through the floating point graph boundary.

[Combined tests](../../crates/nxrt-ep-drift/src/drift/graph/fixed/streams/tests.rs)
mutate serialized contracts and execute all four calls on Metal after
reload. The discovery counter must stay unchanged. The projection test
in `decoder_block.rs` also serializes the actual winner with Swish and
compares both outputs to a graph with an observable intermediate.
The combined fixture tests dispatch and values. Source rule hit counts
and latency require separate measurements.

#### Spatial controls

`metal_spatial_source_ablation` compiles the same FP32 source with and
without each rule. It checks one hit versus one skip, a different emitted
plan and pointwise absolute error at most 1e-5 on both executions.
The fixtures cover doubled resize, both directions of convolution with
a transposed filter and spatial GroupNormalization followed by Swish.
Once selection declines a filter fold, the transpose produces the
standard layout. Only an accepted private call may read OHWI.

In-process `nxrt-bench ablate` reported `unverified` for the three
two-node spatial fixtures. The session selected standalone operators.
Keep these separate from whole-graph compiler evidence. Do not report
a timing or a verified session hit for those runs.

#### Dynamic spatial controls

The Drift and MLX plugins each own an independent
[`Diagnostics`](../../crates/nxrt-optimizer/src/ablation/diagnostics.rs)
instance. Session creation installs an observed policy before optimization.
A registration guard removes the report when the EP drops. The optional
V1 query copies a complete catalog or report into caller storage.
A normal Drift build still uses its original shared factory and exposes
no fusion callback. Diagnostic Drift uses a fresh provider per session
so one arm cannot disable rules in another. The backend library stays
loaded and both arms use the same device capabilities.

The plugin route uses `--ep ml_drift --plugin --library PLUGIN`. The
in-process adapter uses `--ep drift --library BACKEND`. Their placement
paths differ. Only the former tests the plugin's partition compiler.
Default admission now recognizes the aligned FP32 GroupNormalization
and private Swish epilogue on subgroup devices. Smaller or unaligned
groups and visible intermediate results do not grant admission by
themselves. The disabled arm goes through the same placement decision.

To reproduce on Apple Silicon, set `NXRT_ML_DRIFT_BACKEND_LIBRARY` to the
trusted Metal runtime. Use a Python environment with onnx and numpy.
The script clears the whole-partition override for each subprocess.

```sh
cargo build --release --locked -p nxrt-bench --no-default-features --features fusion-ablation --bin nxrt-bench
cargo build --release --locked -p nxrt-ep-drift --features fusion-ablation
tq run python3 scripts/check_drift_spatial_ablation.py \
  --bench target/release/nxrt-bench --library target/release/libnxrt_ep_drift.dylib
```

Each case requires one changed dispatch, one skip in the disabled arm,
one nonempty executable partition per arm and different plans. The input
sequence repeats integers from -9 through 9 divided by 16. Check every
element with absolute tolerance 1e-5 and zero relative tolerance.

Release plugin measurements on Apple Silicon Metal used the global
`tq` queue, an isolated pipeline cache and the CLI built without its
in-process Drift adapter. With `--runs 80` and five warmups, the median
of three run medians was as follows. All twelve comparisons had zero
maximum absolute difference.

| Compiler rule | Inputs | Enabled µs | Disabled µs |
| --- | --- | ---: | ---: |
| DriftResizeConv | [2,32,3,12], [32,32,3,3] | 349.00 | 352.08 |
| DriftChannelsLastFilter, Conv | [2,5,4,9], [3,2,3,5] | 323.48 | 308.02 |
| DriftChannelsLastFilter, ConvTranspose | same inputs | 337.40 | 342.06 |
| DriftGroupSwish | [2,4,16,32], two groups | 349.92 | 352.63 |

The small forward Conv was slower with the fold in all three runs.
Keep profitability open. These are within-build comparisons including
session overhead. They do not bound changes between revisions.

#### Drift source rewrite and compiler matrix

The [matrix](../../scripts/check_drift_ablation.py) uses the same 51
opset 29 models in three independent comparisons. The dynamic plugin
receives the source graph and cannot verify in-process graph passes.
Each row checks the exact rule, the active change, the disabled skips
and the output of every arm. RoundedProjection, SplitGLU, ProjectedGLU,
the two scatter pairs and NgramIndex require exact numerical equality.
The rest allow 1e-6 absolute error with zero relative tolerance. Every
enabled rewrite must replay with bitwise equal outputs and the same plan.

| Wire operator | In-process rewrite | Compiler in both modes |
| --- | --- | --- |
| RoundedProjection | DriftRoundedProjectionFusion | DriftHalfBias |
| SplitGLU and ProjectedGLU | DriftSplitGluFusion | DriftSplitGate |
| DenseSwiGLU | DriftDenseSwiGluFusion | DriftFlatPair |
| ScatterElementsPair | DriftScatterElementsFusion | DriftScatterPair |
| TensorScatterPair | DriftTensorScatterFusion | DriftTensorScatterPair |
| PackedSwiGLU | DriftPackedSwiGluFusion | DriftPackedSwiGlu |
| Q8SwiGLURouter | DriftSwiGluRouterFusion | DriftSwiGluRouter |
| Q8GatedProjection | DriftQ8GateFusion | DriftQ8ScalarGate or DriftQ8VectorGate |
| Q8ProjectionPair | DriftQ8PairFusion | DriftParallelPacked |
| Q8HalfPair | DriftQ8HalfFusion | DriftQ8HalfPair |
| Q8SplitGate | DriftQ8SplitFusion | DriftQ8SplitGate |
| Q8QKVGatedProjection | DriftQ8QkvFusion | DriftQkv |
| ProjectionPair | DriftProjectionPair | DriftOrderedMatMuls |
| GatedRMS | DriftGatedRmsFusion | DriftGatedRms |
| RotaryLayout | DriftRotaryFusion | DriftRotaryLayout |
| RotaryRmsPair | DriftRotaryFusion | DriftRotaryRms |
| FlatStreamRMS | DriftStreamRmsFusion | DriftFlatStreamRms |
| ResidualAddRMS | DriftStreamRmsFusion | DriftResidualAddRms |
| ConditionedNgramGate | DriftNgramGateFusion | DriftConditionedNgramGate |
| NgramIndex | DriftNgramIndexFusion | DriftNgramHash |

The rewrite arm requires the expected private call to disappear when
disabled. The compiler arm keeps the graph unchanged and requires different
executable partitions. Disabling DriftHalfBias on the plugin's residual
source declines two candidates, the full chain followed by the shorter
bias epilogue. The in-process compiler sees one lowered call.

The [host CI check](../../.github/workflows/fusion-registry.yml) generates
the same models with `--fixtures`. Both arms run the provider's ordered
prerequisite passes before the target rule. For example, Q8SwiGLURouter
consumes an earlier PackedSwiGLU. The disabled rule must preserve those
bytes. The enabled rule must produce one typed winner, which the direct
planner must accept after serialization and reload. For Q8ProjectionPair
with visible raw K, the rewritten graph must also retain one Add to
publish biased K. This host check excludes execution.

Generate the source and immutable fixtures separately. The source test
requires an exact inventory and rejects extra files.

```sh
models="$(mktemp -d)"
python3 scripts/check_drift_ablation.py --fixtures "$models/source"
python3 scripts/check_drift_ablation.py --immutable-calls --fixtures "$models/immutable"
NXRT_DRIFT_TEST_MODELS="$models/source" cargo test --locked -p nxrt-ep-drift \
    --lib --features fusion-ablation source_ablation_matrix -- --ignored
NXRT_DRIFT_TEST_MODELS="$models/immutable" cargo test --locked -p nxrt-ep-drift \
    --lib --features fusion-ablation immutable_call_matrix -- --ignored
```

On an Apple Silicon Mac with the trusted Metal backend path in
`NXRT_ML_DRIFT_BACKEND_LIBRARY` and Python with numpy and onnx installed, run the matrix as follows.

```sh
cargo build --locked --release -p nxrt-bench --features ablate-drift --bin nxrt-bench
cargo build --locked --release -p nxrt-ep-drift --features fusion-ablation
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR="$(mktemp -d)"
for i in 1 2 3; do
  tq run python3 scripts/check_drift_ablation.py --bench target/release/nxrt-bench \
    --library "$PWD/target/release/libnxrt_ep_drift.dylib" --runs 51 || exit 1
done
```

The expanded matrix based on 00ba3ef38 passed all 153 comparisons in
both debug and release on Metal. It exercised 18 rewrite controls and
21 physical controls. In release the largest absolute differences were
9.54e-7 for rewrites and 5.97e-7 on both compiler routes. The 81 output
comparisons on fresh sessions were bitwise equal. The separate Drift
suite passed 323 host tests and 215 explicitly selected Metal tests.

On Apple Silicon the three release rounds passed 459 comparisons.
Each cell gives enabled/disabled microseconds per session run, the median
of three medians. Each comparison used five warmups and 51 alternating-order
pairs. The previous 21-model measurements are in the history at 00ba3ef38.

| Case | Rewrite | Compiler | Plugin |
| --- | ---: | ---: | ---: |
| RoundedProjection-fp16-bias | 340/660 | 356/358 | 363/367 |
| RoundedProjection-fp16-residual | 346/991 | 361/368 | 371/375 |
| SplitGLU-fp16-GeGLU | 307/653 | 313/344 | 331/352 |
| SplitGLU-fp16-SwiGLU | 313/315 | 318/333 | 325/344 |
| ProjectedGLU-fp16-GeGLU | 319/965 | 335/364 | 339/354 |
| ProjectedGLU-fp16-SwiGLU | 334/677 | 347/362 | 349/370 |
| RoundedProjection-bf16-bias | 351/707 | 364/368 | 366/373 |
| RoundedProjection-bf16-residual | 350/1006 | 367/377 | 369/375 |
| SplitGLU-bf16-GeGLU | 325/679 | 326/352 | 332/360 |
| SplitGLU-bf16-SwiGLU | 317/327 | 312/331 | 321/341 |
| ProjectedGLU-bf16-GeGLU | 323/980 | 347/367 | 352/362 |
| ProjectedGLU-bf16-SwiGLU | 335/671 | 339/356 | 349/368 |
| DenseSwiGLU-native | 331/627 | 340/433 | 340/362 |
| DenseSwiGLU-reverse | 348/1018 | 350/579 | 350/376 |
| ScatterElementsPair-shared | 383/626 | 385/393 | 383/386 |
| ScatterElementsPair-separate | 367/621 | 387/388 | 386/391 |
| ScatterElementsPair-half | 306/1133 | 318/327 | 331/336 |
| TensorScatterPair-zero | 360/598 | 366/372 | 370/375 |
| TensorScatterPair-linear | 371/614 | 373/381 | 369/371 |
| TensorScatterPair-circular | 369/603 | 370/377 | 376/376 |
| TensorScatterPair-half | 298/1099 | 334/345 | 338/344 |
| PackedSwiGLU-q4 | 307/894 | 310/324 | 320/330 |
| PackedSwiGLU-q8 | 317/597 | 315/328 | 332/337 |
| Q8SwiGLURouter-q8 | 348/640 | 349/361 | 354/365 |
| Q8GatedProjection-single | 303/603 | 310/313 | 323/320 |
| Q8GatedProjection-multi | 325/670 | 338/340 | 345/343 |
| Q8GatedProjection-heads | 291/560 | 305/312 | 320/327 |
| Q8ProjectionPair-plain | 332/337 | 331/334 | 330/338 |
| Q8ProjectionPair-biased | 330/636 | 331/338 | 337/350 |
| Q8ProjectionPair-visible | 576/591 | 571/564 | 333/339 |
| Q8HalfPair-fp16 | 335/346 | 339/344 | 343/350 |
| Q8HalfPair-bf16-bias | 336/640 | 341/346 | 343/357 |
| Q8HalfPair-both | 340/663 | 346/350 | 349/358 |
| Q8SplitGate-split | 335/652 | 353/368 | 352/367 |
| Q8QKVGatedProjection-four | 361/662 | 367/375 | 378/384 |
| Q8QKVGatedProjection-biased | 356/646 | 364/372 | 367/374 |
| ProjectionPair-1 | 347/881 | 345/511 | 351/403 |
| ProjectionPair-8 | 345/1089 | 357/676 | 350/588 |
| GatedRMS-direct | 302/650 | 317/323 | 308/317 |
| GatedRMS-grouped | 296/930 | 315/326 | 321/326 |
| GatedRMS-sliced | 287/1173 | 289/302 | 325/337 |
| RotaryLayout-partial | 299/329 | 302/325 | 304/332 |
| RotaryLayout-full | 297/320 | 311/323 | 302/317 |
| RotaryRmsPair-pair | 283/1196 | 291/298 | 294/299 |
| FlatStreamRMS-flat | 292/860 | 297/320 | 316/328 |
| ResidualAddRMS-dual | 309/648 | 324/336 | 328/338 |
| ResidualAddRMS-hidden | 305/662 | 324/332 | 323/330 |
| ConditionedNgramGate-pre | 301/1989 | 304/346 | 338/378 |
| ConditionedNgramGate-local | 305/2628 | 312/359 | 336/382 |
| ConditionedNgramGate-hidden | 278/1965 | 292/329 | 296/331 |
| NgramIndex-eos | 272/1099 | 285/294 | 288/296 |

Across 153 enabled sessions per route, median session construction took
1.87, 1.93, 58.13 ms respectively. Median first runs took
9.06, 9.05, 9.22 ms. Each process builds the enabled session first, so startup
includes different initialization and cache costs across arms. The script
reports both arms separately. Small steady-state differences can reflect
noise. These within-build comparisons do not establish parity across commits.

#### Release ablation sample

Use opset 29 and FP16 and BF16. For projection use X [1,129,128],
W [136,128], Gemm with transB=1, explicit vector Add, then optionally
add a residual in the output shape. For GLU use [1,128,128], optionally
project through a square Gemm with transB=1. Slice the last dimension at
64. Use ordinary order for SwiGLU and reversed order with a vector bias
before splitting for GeGLU. For each input use the flat sequence
`((i * 37 % 151) - 75) / 83` rounded to the storage type.

Run `nxrt-bench ablate --ep drift --exact --warmup 15 --runs 151` with
`--library`, `--model`, a raw `--input name=file` per port and
`--fusion drift/<rule>`. Disable the Metal disk cache for both arms.
The table gives the median ratio of default to disabled warmed latency
across four processes per shape and dtype. All 96 comparisons observed
one change, one skip, distinct plans and zero maximum absolute error.

| Rule | Comparisons | Median ratio |
| --- | ---: | ---: |
| DriftRoundedProjectionFusion | 16 | 0.429 |
| DriftHalfBias | 16 | 0.988 |
| DriftSplitGluFusion | 32 | 0.486 |
| DriftSplitGate | 32 | 0.951 |

Graph controls include partition overhead. The old build failed to report
a changed rule on the rounded projection fixture, so that cross-revision
comparison is excluded. These samples cannot establish model throughput,
a cross-revision regression bound, or coverage beyond these four controls.

The broader Metal run passed 210 tests, excluding four measurement probes
and the external GGUF fixture. The decoder-block test compares provider
and whole-graph binding results exactly. It retains the 1e-5 bound versus
serial FP32 arithmetic and requires exact K/V. The observed whole versus
serial maximum was 1.86e-9.

**Known cache issue.** The 24 new controls and 14 scatter controls passed
with the existing default disk cache. A separate DenseSwiGLU control emitted
verified output but the process crashed during Metal binary archive teardown.
Two earlier executables and the candidate each failed twice with the same
existing cache. With an isolated directory or disk caching disabled, all
42 controls passed (maximum absolute error 1.49e-8). Keep failed processes
out of timing results. No cache was deleted and this migration does not
change the native archive implementation.

### MLX cross-attention input reuse (P7)

The compiled function and its input values have independent lifetimes.
For every eligible host port, materialize any shadow and record the live
input range before comparing dtype, shape and all bytes with the evaluated
MLX copy. Release a stale copy before allocating the replacement. Keep one
snapshot per port per compiled slot. Device tensors use their current MLX
array directly. Starting with empty self past clears all three slots.

Run `bash crates/nxrt-ep-mlx/scripts/check_metal.sh` with the scoped SDK.
The [strict fixture](../../crates/nxrt-ep-mlx/tests/strict_session.rs)
uses EPContext preparation to preserve opset 18 and exercise the existing
compiled decoder ingress. Normal ingestion lowers this example to eager
standard Attention. The Metal check requires a decode miss and three hits
so the eager path cannot hide a regression.

On Apple Silicon, with the same test binary, the plugin from `68f404df3`
returned 1 instead of −2 on the first hit when only V changed. The fixed
plugin returned 1, −2, −2 and 3 across all 32 channels. The unit test
`cross_inputs_require_live_bytes_and_reset_all_slots` also changes V in
place, rebinds identical content, changes geometry and switches between
FP16 and BF16. Exact comparison reads the cached and live bytes on hits.
This is a correctness guard with linear read cost. No latency or device
residency improvement is claimed.

### MLX weight selection and producer lifetime

MLX counts a proposal at a proven consumer. A bank shared by two eligible
products yields two proposals. Scanning an unrelated partition yields none.
The diagnostic policy runs before installing each certificate. Handler
receipts from a successful attempt remain the evidence of execution.
A disabled packed grouped product must decline the region when a dense
fallback would expand the bank.

| Compiler controls | Verification with `nxrt-ep-mlx` and `fusion-ablation` |
| --- | --- |
| MlxQdq | `qdq_recognition_preserves_shared_results_and_domains` checks absent candidates, exact disable and shared outputs |
| MlxLut4 | `lookup_control_preserves_shared_and_observable_decoders` checks two matched products, disabled source preservation and an exported weight |
| MlxPackedMatMul, MlxPackedGather, MlxPackedGrouped, MlxPackedConv | `controls_apply_to_certified_consumers_only` checks both policies, including Gemm, transposed Conv filters and mandatory grouped refusal |

[Schedule liveness](../../crates/nxrt-optimizer/src/selection/liveness.rs)
retains transitive producers from provider-supplied roots. MLX supplies
ordinary and private reads from the selected descriptors. The same
[lexical capture walk](../../crates/nxrt-ep-mlx/src/engine.rs) protects
regional outputs, packed banks and LUT4 decoder pruning.
`regional_schedule_retains_private_dependencies_inside_nested_bodies`
checks a private QDQ operand that has no ordinary port in the nested body.

[Dynamic MLX checks](../../scripts/check_mlx_ablation.py) exercise the
release plugin on Apple Silicon. Build nxrt-bench with dynamic plugin
support and nxrt-ep-mlx with `fusion-ablation`. With NumPy and ONNX installed,
run the following command from the checkout.

```sh
tq run python3 scripts/check_mlx_ablation.py --bench target/release/nxrt-bench \
  --library "$PWD/target/release/libnxrt_ep_mlx.dylib" --runs 101
```

The regional case compares capture of DequantizePacked and Gemm against
eager replay. Weight cases set `ONNXRUNTIME_EP_MLX_NO_COMPILE=1` for both
arms so opaque capture cannot hide handler evidence. Each comparison
requires the exact rule to change once, skip once on disable and match
the output exactly. The dyadic inputs keep accumulation exact.

The table compares base f63598135 (A) with the eight-consumer change
(B) using the same release bench, script and Apple Silicon host. Each
entry is the median of four run medians, five warmups and 101 samples
per arm. The default queue ran A B B A B A A B. Delta compares enabled
B against enabled A. Lower times are better.

| Script fixture | A µs | B µs | B disabled µs | Delta |
| --- | ---: | ---: | ---: | ---: |
| regional | 399.96 | 388.54 | 385.96 | -2.9% |
| gemm | 401.42 | 389.54 | 400.92 | -3.0% |
| matmul | 401.31 | 408.44 | 413.85 | +1.8% |
| conv | 406.17 | 409.44 | 448.33 | +0.8% |
| gather | 382.71 | 381.77 | 403.44 | -0.2% |
| qdq | 394.73 | 394.23 | 401.15 | -0.1% |
| qdq_grouped | 433.77 | 440.23 | 418.88 | +1.5% |
| qdq_both | 386.10 | 382.69 | 417.29 | -0.9% |
| qdq_matmul | 409.96 | 401.17 | 407.13 | -2.1% |
| lut4 | 343.71 | 341.06 | 748.90 | -0.8% |
| lut4_fp16 | 341.96 | 346.27 | 788.67 | +1.3% |
| lut4_bf16 | 342.19 | 337.88 | 762.08 | -1.3% |
| lut4_transposed | 341.96 | 346.27 | 745.44 | +1.3% |
| lut4_transposed_fp16 | 349.88 | 338.83 | 755.52 | -3.2% |
| lut4_transposed_bf16 | 343.65 | 339.46 | 765.08 | -1.2% |

All 15 numerical pairs returned zero maximum absolute error in every
run. The packed grouped case requires a tiled dispatch and a declined
packed bank when disabled. It has no disabled timing or numerical
comparison. Three empty-work cases check Gather, Conv and LUT4 receipts.
A zero-row lookup can change the schedule without launching a kernel.

The small QDQ grouped case was slower with fusion in all four B runs.
Regional capture was also slightly slower at the median. Packed MatMul
had a higher B median than A, with variation across pairs (393/401,
413/395, 397/416 and 406/470 µs rounded). These figures include
invocation overhead. They establish neither a universal speedup nor a
model-level regression bound. Keep workload-dependent kernel policy
separate from replay correctness.

#### MLX Lookup4MatMul v1

The [MLX registration](../../crates/nxrt-ep-mlx/src/ops/lut4/wire.rs)
accepts `pkg.nxrt._private.mlx::Lookup4MatMul` at version 1. The three
ordered operands are X, immutable UINT8 packed bytes and immutable FP32
block scales. The result has X's dtype and leading dimensions. The
attributes `rows`, `cols` and `block_size` describe the stored matrix.
Each even-sized block uses one scale. The final block is padded to capacity.
Read high nibble first, index the sixteen unsigned FP32 bit patterns in
`codebook_bits`, multiply by the block scale and apply `round_to` (0,
10 for FP16 or 16 for BF16). Apply `transB` after rounding. The private
call owns no decoder and requires no source MatMul. Diagnostic builds
record whether the compiler actually proposed this rewrite.

The source and replay checks exercise different boundaries.

- `selected_lookup_replays_after_dropping_source_and_plan` exports the
  selected descriptor as ONNX, discards the source and compiled descriptor,
  rebuilds it through the graph ABI and executes on the MLX CPU stream.
- `lookup4_reloads_without_decoder_or_source_graph` loads six independently
  authored private graphs on the exclusive Metal plugin. Non-square
  weights, distinct nibbles, a padded block and non-dyadic values check
  orientation and rounding against a scalar reference. Run with
  `NXRT_MLX_PLUGIN_PATH` pointing to the release dylib and
  `cargo test -p nxrt-ep-mlx --test strict_session -- --ignored --test-threads=1`.
- The dynamic matrix checks both transpose settings for direct FP32
  Metal dispatch and for FP16/BF16 rounding followed by MLX GEMM.
  The latter launches a separate decode. The tests distinguish those
  receipts even when numerical outputs happen to coincide.

#### Encoded MLX consumers at version 1

[Weight signatures](../../crates/nxrt-ep-mlx/src/ops/weight_call.rs) define
eight operators in `pkg.nxrt._private.mlx`. Both the selected source
operation and the standalone node dispatch through the same private
registration. The plan builder compiles the ONNX fields into bound kernel
arguments once. The source plan retains logical operands when it can
fall back to the standard handler. A standalone call with unsupported
live geometry reports an error. It cannot refer back to a decoder.

| Operator | Ordered input slots |
| --- | --- |
| PackedMatMul | X, bank |
| PackedGemm | X, bank, optional C |
| PackedGroupedMatMul | X, bank, indices, optional bias |
| PackedGather | bank, indices |
| PackedConv | X, bank, optional bias |
| QdqMatMul | X, W codes, W scale, optional W zero, optional X scale, optional X zero |
| QdqGemm | QdqMatMul slots, optional C |
| QdqGroupedMatMul | QdqMatMul slots, indices, optional bias |

The [packed schema](../../crates/nxrt-ep-mlx/src/ops/packed/fusion/wire.rs)
uses a rank-one UINT8 bank. `bank_format` and `bank_shape` describe
DequantizePacked storage. `weight_shape` describes the final logical
operand. Each optional `weight_views` record stores rank, the dimensions
before a transpose and the permutation. Each reshape preserves element
count. Each axis occurs once. The compiler derives the strides.
PackedGather selects rows and PackedConv supports ungrouped pointwise
filters. PackedGroupedMatMul never expands the whole bank. Only a proof
from the local graph can authorize the device routing shortcut. Reloaded
calls validate live IDs.

The [QDQ schema](../../crates/nxrt-ep-mlx/src/ops/qdq/wire.rs) uses FP32
scales. X contains codes when X scale is present. Otherwise X contains
floating activations. Optional `w_axis`, `x_axis`, `w_block_size` and
`x_block_size` follow the respective DequantizeLinear operands.
`weight_transposed` applies after decoding and the output-precision cast,
before consumer attributes such as Gemm transB. Preserve holes before
later ports. Omitted trailing optional slots are accepted.

Reproduce with a release plugin built with `fusion-ablation` on Apple
Silicon. Run local GPU jobs through the shared default queue.

```sh
cargo build -p nxrt-ep-mlx --release --features fusion-ablation
tq run cargo test -p nxrt-ep-mlx --features fusion-ablation --lib -- --test-threads=1
tq run env NXRT_MLX_PLUGIN_PATH="$PWD/target/release/libnxrt_ep_mlx.dylib" cargo test -p nxrt-ep-mlx --features fusion-ablation --test strict_session -- --ignored --test-threads=1
```

- `all_weight_selections_run_after_source_destruction` selects all eight
  source graphs, exports the actual ports and attributes, drops the
  source plan and rebuilds each one-node model on a fresh Metal stream.
  The scalar oracle distinguishes row order, column order and experts.
- `encoded_consumers_reload_without_weight_producers` independently
  constructs each private graph and checks execution through an exclusive
  Native plugin. `encoded_consumers_decline_invalid_private_contracts`
  covers a rejected model per operator, including a forged route attribute.
- Both routes cover all 28 IR bank formats across five packed operators
  and eight weight-only QDQ types across three operators. The QDQ set
  includes signed and unsigned 4/8-bit integers and four FLOAT8 variants.
  The packed reader requires layout v1 and float32 activation arithmetic.
  Explicit integer activation contracts must go to a capable provider.
  Each QDQ operator also runs all 64 pairs of activation and weight
  formats. These fixtures verify individual operators. Mixed partition
  export and arbitrary parameter shapes remain outside this check.

Run the same fixtures through the dynamic plugin with source fusion enabled
and disabled. The script needs Python with NumPy and ONNX. Use a matching
build of nxrt-bench with the ablation command enabled.

```sh
strict=$(cargo test -p nxrt-ep-mlx --features fusion-ablation --test strict_session \
  --no-run --message-format=json | jq -r 'select(.target.name=="strict_session" and .executable!=null) | .executable')
tq run python3 scripts/check_mlx_ablation.py --bench target/release/nxrt-bench \
  --library "$PWD/target/release/libnxrt_ep_mlx.dylib" --strict-session "$strict" --runs 51
```

The weight-only Apple Silicon run produced 183 results including the 19 existing
controls. Among the 164 additional cases, 136 had exact output parity.
All 28 packed grouped cases showed a real kernel dispatch and a refusal
with fusion disabled. Their correctness evidence comes from the separate
CPU oracle. They have no disabled latency. With five warmups and 51 runs,
median ratios of enabled to disabled time across formats were 0.977 for
PackedMatMul, 0.984 for PackedGemm, 0.912 for PackedConv, 0.932 for
PackedGather, 0.956 for QdqMatMul, 0.955 for QdqGemm and 0.931 for
QdqGroupedMatMul. Thirteen individual pairs were slower with fusion,
up to 4.7% for PackedGemm IQ1_M. These small one-hot fixtures measure
dispatch and arithmetic together. Model throughput remains unverified.

The expanded gate checks 375 results. It adds 192 dual-quantized products.
The private call binds the X and W codes separately, including their scales
and optional zero points. Each FP8 operand uses its own scalar decoder.
Only integral pairs may use the bounded integer reduction. The ordinary
weight-only FP8 GEMV retains its vector reader. The dual path uses a
SIMD reduction with FP32 products and accumulation. Its consumer does
not require a dense activation from an upstream node.

All 192 dual cases showed exact enabled/disabled parity for the scaled
basis input and agreed with the independent oracle on reload. Signed
integer activations use −1, unsigned activations use +1 and FP8 uses
−1.5. The weight bytes span both sides of the INT8 sign boundary.
Median enabled/disabled ratios across pairs were 0.930 for MatMul, 0.934
for Gemm and 0.901 for GroupedMatMul. These are small static fixtures with
scalar scales. They do not establish a speedup against the prior release
or prove that every source graph elides its dequantization producers.

### QNN QDQ region selection and evidence

The QNN matcher returns a typed `QdqPath` and a validated vendor unit.
The same source rule can produce different packed implementations. Conversely,
both weight and activation rules can emit a vendor MatMul. The compiler
therefore carries the source rule through partitioning in diagnostic builds.

`lower_graph_candidates_in_order` reserves the full unit with optimizer
`Selection` at its last consumed node, where both partition builders emit it.
It publishes every ONNX result in the lowered outputs. Split must decline if
a reader of one result precedes the last quantizer. A disabled or illegal
proposal leaves its producers available. A change counts once per successful
partition compilation after finalization and kernel construction. Execution
and device performance require separate evidence.

Run `cargo test -p nxrt-ep-qnn --features fusion-ablation` for mock coverage.

| Local control | Evidence |
| --- | --- |
| QnnQdqMatMul | `qdq_int4_block32_fuses_directly_on_htp_and_falls_back_to_dq_matmul_on_gpu` checks finalized counts and quantized dot products |
| QnnQdqActivationMatMul | `runtime_qdq_matmul_preserves_physical_rhs_in_both_layouts` checks both layouts. `ablation_declines_qdq_without_claiming_its_producers` disables the parent |
| QnnQdqSplit | `qdq_regions_report_only_finalized_units` checks both results and rejects an interleaved reader |
| QnnQdqBinary, QnnQdqBias | Same matrix distinguishes two dequantized operands from a static bias |
| QnnQdqConcat, QnnQdqReshape, QnnQdqUnary | Same matrix covers axis-zero concatenation, constant shape and Relu |

The 13 matrix cases compile and execute the exact disabled path with
partial partitioning off. Each checks every graph result against the
same hand-computed codes as the active path. The disabled plan must
contain one Dequantize per data input, the expected vendor operation
and one Quantize per output. Twelve cases also exercise disabling their
parent (MatMul or Residual). Split has no parent. Each enabled case
checks failed preflight and successful retry. The separate INT4 block-32
case runs a two-operation control and compares all four FP32 columns.
The matrix checks local optional catalog coverage, including the
Residual family. The registry smoke test rejects exact requests for
family-only entries and requests for mandatory compilation or opaque
vendor optimization before a model or backend is needed. Mock compilation does not verify QAIRT numerical parity or latency on
HTP or Adreno. Vendor-internal rewrites remain opaque.

### QNN semantic export and fresh compilation

Use [`lowering::rewrite_qdq`](../../crates/nxrt-ep-qnn/src/lowering/mod.rs)
on a QNN-owned graph before the mandatory compilation pass. The regular
session path can consume the selection directly. The export path installs
the selected calls in one checked graph transaction. A shared DQ disappears
only if the transaction bypasses every consumer and no graph result or
lexical capture observes it. The private import is version 1 of
`pkg.nxrt._private.qnn`.

The [typed decoder](../../crates/nxrt-ep-qnn/src/lowering/qdq_fusion/wire.rs)
reads one data, scale and optional zero-point triple per input and one
scale and optional zero-point pair per result. The `axes` and `blocks`
vectors follow input then output order. Floating weight-projection
boundaries have empty scale and zero-point slots. Reshape targets and
bias tensors remain final inputs. The decoder checks the parameter
storage and shapes again before vendor validation. Device-specific
packing, temporary conversions and QNN handles never enter these calls.

| Control suffix after QnnQdq | Wire calls | Additional semantics |
| --- | --- | --- |
| MatMul | QdqWeightMatMul | Original coefficient table, compute dtype and transB |
| ActivationMatMul | QdqMatMul | Physical RHS orientation via transB |
| Binary | QdqAdd, QdqSub, QdqMul | Broadcast geometry |
| Bias | QdqBias | Immutable floating bias |
| Concat | QdqConcat | Axis |
| Reshape | QdqReshape | Target and allowzero |
| Unary | QdqRelu, QdqSigmoid, QdqGelu, QdqSoftmax, QdqTranspose | Softmax axis or transpose permutation where applicable |
| Split | QdqSplit | Axis and all output lengths in order |

A graph containing only these calls skips pattern discovery. Mixed graphs
can still discover ordinary regions. The provider verifies each lowered
call against the current runtime. [Weight replay](../../crates/nxrt-ep-qnn/src/lowering/qdq_fusion/wire/weight.rs)
shares physical selectors with source compilation. The final
`QnnCompiledGraph` still requires the owning provider's runtime artifact.

The mock matrix `qdq_regions_report_only_finalized_units` checks 13
non-weight signatures with the matching source rule disabled on reload.
It compares vendor operations, parameters, dimensions, types and encodings,
and rejects changed layout, malformed quantization vectors and NaN scales.
The source graph and its compilation state are dropped before loading
ONNX. Only the expected signature values are retained for comparison.
For all 13 signatures and INT4 block-32, the binary recovery test drops
the prior kernel and checks weak references to both its context and
runtime expire. It rejects an HTP binary on a mock GPU and a truncated
binary on a fresh mock HTP runtime. The intact binary plus owned port
metadata must reproduce all output bytes with exactly one successful
restore, no operator additions, no finalization and one execution.
Target rejection here models vendor behavior in the mock. A vendor
binary remains opaque to the production provider.
The mock reads the vendor permutation, split axis and split indices from
the ABI. A last-axis split checks both output ports. Gelu uses the Gaussian
CDF. These tests do not establish hardware accuracy or speed.
The separate INT4 block-32 test
compares output bytes on a fresh HTP mock and verifies a GPU mock selects
Dequantize followed by MatMul and executes it for the same serialized graph.
`replay_signed_blocks_and_live_rhs_without_source_matches` checks signed
INT4 and INT8 payloads and affine tables in both orientations plus live RHS
transpose selection. No QAIRT device latency or numerical equivalence on
real HTP or Adreno hardware is established.

### AMDGPU cooperating dispatches

All seven private passes use [closed::Planner](../../crates/nxrt-ep-amdgpu/src/closed.rs).
One immutable graph schedule covers each pass. The optimizer's
`Selection::commit_group` reserves fresh dispatches in order. A conflict
releases only members of that group, preserving previously accepted plans.
This decision covers proposal ownership. The Device adapter still checks
the actual partition and reports applied changes separately.

| AMD rule | Reservation and validation |
| --- | --- |
| ResidualRms and SwishMul | Single typed replacements with explicit result ports |
| RotaryPhase | Two typed results ordered cosine then sine even when graph outputs are reversed. DensePhase checks live INT64 positions, FP32 frequency and dense result shapes. Retained execution additionally checks immutable frequency and ordered consumers |
| F16CacheAttention | Publish context, key and value at the attention dispatch |
| GraphMaskedF16CacheAttention | Reserve the raw mask region or the conversion and every converted reader together |
| RecurrentRegion | Reserve convolution and readout together, including the optional terminal normalization |
| PairedRecurrentQ8 | Check the compound dispatch before handing the three packed members to the adapter |

Run `cargo test -p nxrt-optimizer -p nxrt-ep-amdgpu --lib --features fusion-ablation`.
The optimizer test `cooperating_dispatches_rollback_only_the_current_group`
covers overlap with a previous anchor, an earlier member and a skipped node.
On Apple Silicon and Linux, [the host matrix](../../crates/nxrt-ep-amdgpu/src/closed/controls.rs)
uses the provider's ordered pass lists. Governed sessions disable this
path. Aggregate takes precedence over masked-only, then HIPRTC.
The catalog must match the union of private passes across these modes.
For each rule, compare the active list with that exact rule disabled.
Check sibling order, source membership, ordered ports, proposal counts
and skips. Resolve overlaps separately for both arms because disabling
a rule may expose another candidate. Reload each arm from ONNX and
check public port order and the named inputs and outputs of every
surviving private call, including absent and repeated slots.
The paired Q8 FFN route needs the preceding residual calls, and shared
mask conversion needs both readers. Recheck the live revision and
operator contracts without runtime artifacts.

Cache attention uses the same mode restrictions during proposal,
graph claim and kernel binding. HIPRTC takes unmasked calls only.
Per-region recording accepts an exclusive raw mask or a shared
conversion with its readers. Aggregate recording accepts only the
converted form. A raw-only fixture must produce no aggregate proposal.
Mode eligibility still requires separate live tensor and fanout checks.

These fixtures count zero applied changes. Strict Device partition
admission, owned packed routing, HIP execution parity and steady-state
performance require separate evidence on ROCm.

The optional [strict Device diagnostics](EP_GRAPH_PREPARATION.md#measuring-fusion-on-identical-graphs)
bind an instance ID to each new adapter. The factory and HIP stream can
be shared. Capability checks apply the same exclusions in a disposable
stage. Compile tracks accepted source regions after overlap and packed
route checks. Only admitted rewrites receive change credit. Publish
partition order and counts together after the final compute info binds
its weights. A failed batch leaves the previous report intact.

Run `cargo test --locked -p nxrt-ep-plugin --features fusion-ablation --lib device_rewrite_`
for the two-session, discarded-stage and invalid-root controls.
The registry workflow compares the Linux library's V1 catalog with the
local descriptors without opening HIP. Execution on a real device needs
an independently runnable control and output comparison.

### AMDGPU cache and recurrent wire contracts

These revision 1 calls in `pkg.nxrt._private.amdgpu` decode through the EP
kernel registry. The private graph can be loaded without the source graph
or a Rust proof. HIP graph recording and device allocation remain local.

| Operator | Contract checked on reload |
| --- | --- |
| AttentionF16Cache | Causal, no window. Rank-3 FP32 Q/K/V, absent slot 3, FP16 past and present states. Positive `q_num_heads` and `kv_num_heads` with integral grouping. Omitted `scale` retains the runtime head-width default |
| MaskedFlashF16Cache | Same attention attributes with dense raw INT64 [B,T] mask in slot 3 and 64-wide K/V heads |
| FlashMaskConversion | Produce private BOOL [B,1,1,T] from INT64 [B,T]. At least two valid readers must consume it at slot 3. Public and captured masks are rejected |
| SharedMaskFlashF16Cache | Require the live conversion and validate all reader ports, shapes and attributes |
| RecurrentDepthwiseConv | SiLU, dilation one, immutable filter and exact reshape operand. History goes from input 3 to output 1. Only the readout can use the filtered scratch |
| RecurrentGatedDeltaReadout | Matrix state uses the same state port positions. Positive `key_heads` and `scale`, optional final-axis `rms_epsilon`. Derive value grouping and widths from the matrix shape. Check both writers together |

[Writer roles](../../crates/nxrt-ep-amdgpu/src/recurrent_region/proof/writer.rs)
derive slice, reduction and reshape literals from dimensions with checked
arithmetic. The `shape_inputs` list maps those roles to input slots in
first-use order. Multiple roles can reuse one slot when their values agree.
An unresolved literal still requires byte verification by the Device adapter.
The composed Q8 route has its own typed boundary described below.

Run `cargo test --locked -p nxrt-ep-amdgpu --lib` with and without
`--features fusion-ablation`. On Apple Silicon both variants passed 26 tests.
`cache_calls_reload_without_proof_and_validate_the_live_mask_fanout` covers
all three attention variants and the converter, including an exposed mask
and malformed attributes. `recurrent_writers_reconstruct_state_and_shared_literals_after_reload`
starts from standard ONNX for both value orders with and without terminal
RMS. It checks the restored specifications and rejects altered constants,
role indices, head counts and escaping scratch. Diagnostics check two writer
proposals and three shared mask proposals against exact disable. Applied
Device changes, ROCm numerical comparison and throughput remain unverified.

### AMDGPU paired Q8 recording

The source matcher emits Q8PairedRecurrentLayer with twelve fixed inputs,
deduplicated shape operands, a role-to-input map, scale and RMS epsilon.
The typed decoder in `recurrent_region/proof/paired_q8/wire.rs` derives
three Q8_0 layouts and two state writer specifications from live ports.
It checks the standalone graph signature or restores the complete residual
and FFN boundary. The Device adapter still verifies every original packed
member and its final binding at compile time. A graph kernel must claim the
replacement even when the private call carries no Rust artifact.

Run the two AMDGPU test configurations above and
`cargo test --locked -p nxrt-ep-plugin --lib`. The Apple Silicon runs passed
27 tests per AMDGPU configuration and 515 plugin tests.
`paired_q8_survives_reload_and_rechecks_owned_ports` starts from both full
source graphs, drops them after ONNX encoding and selects the recorder from
the loaded graph. It covers proposal disabling, truncated weights, mixed-up
ports, stale literals and incorrect output order.
`verified_packed_members_require_exact_declarations_and_final_routes`
checks the independent adapter requirements. Both AMDGPU configurations
also passed strict Clippy for x86_64 Linux. These checks establish host
selection and routing only. ROCm execution, applied hits, numerical parity
and throughput still require a device run.

### CUDA native arithmetic calls

The standalone provider accepts 15 revision 1 arithmetic calls in
`pkg.nxrt._private.cuda`. A [single declaration](../../crates/nxrt-ep-cuda/src/optimizer/private.rs)
supplies the name, required prefix, slot range, output count and workspace
policy to the decoder and exact Native registry. The [factory match](../../crates/nxrt-ep-cuda/src/kernels/mod.rs)
is exhaustive over those variants. ORT construction skips the entire group.

| Calls | Wire semantics |
| --- | --- |
| RoundedRsqrt, RoundedL2 | Preserve intermediate stores and explicit epsilon addition |
| FusedProjectionNBits | Post-round bias or residual and optional RMS prologue |
| GatedLinearAttention | Preserve source head geometry and the folded gate stores |
| DecomposedSilu | Keep the FP16 or BF16 store after Sigmoid |
| SiluMul | Two equal-shape operands and explicit Sigmoid rounding |
| GateUpQ4 | Shared activation, two block-32 int4 projections and the same rounding contract |
| HalfWeightMatMul | FP32 input and a stored FP16 or BF16 matrix in output-row order |
| FusedMatMulBias, FusedGemm | FP32 matrix product and vector bias, with ReLU for FusedGemm |
| BiasGelu, FastGelu | FP32 final-axis bias with exact or tanh GELU |
| SimplifiedLayerNormalization | Narrow FP16 or BF16 activation and result, last-axis FP32 reduction, FP32 scale and explicit epsilon |
| SkipSimplifiedLayerNormalization, ResidualRMSNormalizationF32 | Explicit epsilon and ordered state outputs for the BF16 and FP32 paths |

The private graph describes the operation. At graph admission the typed
decoder checks ordered ports, revision, shapes and dtypes. The kernel
checks dense layout before static dispatch and symbolic metadata sizing
diverge. Graph kernel construction checks the live node and ordered inputs
again. The ORT plugin does not advertise these native calls. Portable
export from source still requests the standard graph. Fixed replay retains its own resource owner.

Run `cargo test --locked -p nxrt-ep-cuda --lib` with and without
`--features fusion-ablation`. The test
`native_signatures_select_after_reload_and_reject_invalid_ports` encodes
the initial signatures and the narrow RMS call, drops the source graph and selects from reloaded metadata.
It also rejects stale output shapes, wrong revisions, unknown attributes,
missing operands and wrong output types. The source SiLU test also reloads
the graph before and after the SwiGLU rewrite.

Native SiluMul and GateUpQ4 use an explicit integer `round_sigmoid`
to distinguish direct SiLU from the intermediate narrow Sigmoid store.
ORT checkpoints keep their advertised operators and use transient
artifacts for decomposed SiLU, SwiGLU and paired projections. A public
Mul with similarly named attributes still performs multiplication.
GateUpQ4 validates both ordered weight and scale pairs. Optional RMS
gamma occupies slot 5 with an explicit epsilon. Two asymmetric zero
points occupy slots 6 and 7 even when gamma is absent. Reject mutable
packed inputs and truncated inline bytes. The registry reuses the existing
CUDA factories and sizes dynamic outputs from runtime input metadata.

`native_swiglu_preserves_asymmetric_ports_and_layout` covers both narrow
dtypes, symbolic rows and malformed weights. `gate_up_pass_chains_after_swiglu_fusion`
checks the full native pass list and reload. The RMS tests exercise both
sides of the existing reduction threshold.

#### CUDA source controls

Run `cargo test --locked -p nxrt-ep-cuda --lib --features fusion-ablation`
on a host without a GPU. The [source matrix](../../crates/nxrt-ep-cuda/src/optimizer/tests/source_ablation.rs)
compares the registered standalone pass list before and after each exact
disable request. Each of 26 source fixtures runs both arms in isolation
and again in provider order with no device capability override. These
104 host replays check the serialized operator inventory, ordered private
inputs and outputs, and public names, shapes and dtypes. Anonymous values
receive test names after rewriting so slot comparisons survive renumbering.

The matrix checks final selections separately from pass change counts.
The decomposed SiLU fixture ends in SiluMul in the full pipeline. Each
dense epilogue control keeps the other rule's two calls. Storage attention
must switch back to Attention when disabled. QKV concatenation must
switch from one projection and Split to three projections while retaining
GroupQueryAttention. Neither shared rewrite needs a CUDA-private result.
Required rules keep the same operator inventory in both arms.

Every registered CUDA arithmetic name must occur in the reloaded matrix.
Each call must pass typed selection and exact v1 lookup, then fail lookup
at revision 2 and with its required first operand missing. A host probe
substitutes for the factory to avoid allocating a CUDA runtime.

The full activation pipeline also runs with SiLU, SwiGLU or the paired
projection rule disabled one at a time. Each case keeps both projections.
Disabling the first stage preserves Sigmoid. Disabling the middle stage
preserves DecomposedSilu. Disabling the final stage preserves SiluMul.
The Native and ORT pipelines each prepare one matching session per stage,
select disjoint groups at the final producer and commit them together.

- All 15 optional local rules must produce a structural change when
  enabled and exactly one skip when disabled. The primary fixtures for
  13 rules select 16 typed CUDA calls after reload. Storage attention
  and QKV concatenation use shared operators. Additional input domains
  for the same rule do not count as distinct registrations.
- Five cleanup passes and the required GGUF arithmetic pass stay active
  in both arms. For opt-in passes the fixture explicitly enables the
  relevant policy under the shared environment guard.
  The normalization cleanup covers both the legacy skip input and
  cast-wrapped ONNX RMS. Only the latter selects a new private call.
  `narrow_rms_round_trip_keeps_residual_fusion` checks that reloading
  the narrow result still allows opt-in residual fusion. These checks
  cover host selection. Device parity and latency need a CUDA runner.
- The required fixed-pair pass proposes closed replacements separately.
  `recorded_profiles_select_from_wire_and_recheck_ports` checks a single
  proposal with no dispatch credit under an exact disable request, then
  reloads each of four graphs and tests all three profiles.

#### CUDA dense epilogue preparation

Each closed stage takes one immutable match snapshot and reserves disjoint
groups through Selection. A reversible batch retains each result producer
slot. Commit MatMul + Add + Relu first, then reconsider MatMul + Add on
the updated graph. An exposed sum blocks the longer contraction while
allowing the shorter one. GEMM remains opt-in to preserve capture.
Bias + Gelu rejects a malformed approximation attribute. ORT rounding
chains use the same stage helper and keep their transient shape checkpoints.
The Native rounding path continues to use the private-call batch API.

Run `tq run cargo test --locked -p nxrt-ep-cuda --lib --features fusion-ablation time_epilogue_selection -- --ignored --nocapture --test-threads=1`.
Copy that test alone to `95dc7ce23` for the control. Each block yields
FusedGemm, FusedMatMulBias and BiasGelu. The test checks all original
result slots and typed call admission outside the timed passes. In a
host debug ABBA run, five-sample process medians for 16 blocks fell
from 14.67–15.10 ms to 1.86–1.94 ms. For 64 blocks they fell from
221.30–222.80 ms to 7.40–7.50 ms. These measurements cover graph
preparation only. GPU numerics, capture and token latency require hardware.

#### CUDA activation preparation timing

Run `tq run cargo test --locked -p nxrt-ep-cuda --lib --features fusion-ablation bench_cuda_activation_stages -- --ignored --nocapture --test-threads=1`.
For comparison, copy just this ignored fixture to `a2365caea`. The fixture
runs the same three Native passes over independent FP16 chains with
block-32 int4 projections, K=96 and N=16. It checks public output IDs,
the paired call count, explicit narrow rounding and graph validity outside
the timer. One warmup precedes five samples per size and process.

Local Apple Silicon debug build, one queue reservation, ABBA order.
Each cell is a process median in milliseconds.

| Chains | Original | Batched | Batched | Original |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.190 | 0.163 | 0.159 | 0.176 |
| 32 | 62.147 | 4.316 | 4.237 | 64.356 |
| 128 | 993.070 | 17.249 | 19.229 | 949.456 |

The 128-chain batched samples ranged from 16.417 to 49.773 ms. The timer
excludes source construction, serialization and GPU work. These data
measure host preparation only. Release and inference timing remain open.

Normalization cast folding must bind each retained narrow result directly
to the original public or captured value. A captured FP32 result prevents
the fold. A captured FP32 input keeps its cast producer. Two independently
exposed narrow casts of one result cannot share a single output name.
The `normalization_cast_fold_` tests cover these cases and ordinary fanout.

These checks establish host rewrite and admission behavior. They do not
establish CUDA execution, numerical parity, capture or latency.

On CUDA hardware run `cuda_dynamic_decomposed_silu_executes_and_round_trips_portably`
in the session executor tests to compare native reload, portable reload
and direct execution at two dynamic lengths. Hardware parity, applied
ablation hits and timings are still pending.

### CPU leaf dispatch after selection

CPU registers private calls through `OpRegistry::register_exact`. The
registration owns the schema revision, input and output slot contract,
visibility, workspace policy and original kernel factory. The common
packed family derives its contract from `nxrt_ep_ops::ops::PrivateOp`.
Standard operators keep their existing version ranges.

The CPU provider uses `lookup_node` at claim, preparation, metadata and
creation. It rejects mismatched local revisions and overloads. For example,
a multi-projection call has one input activation and a weight/bias pair for
each output. Intermediate missing biases occupy explicit holes. Only the
last bias may be omitted. A missing weight invalidates the whole call.
Factories retain their dtype, attribute, geometry, stride, alias and device
checks. A detached node cannot establish graph membership or value liveness.
Graph rewrites still require selection before publication.

Run `cargo test -p nxrt-ep-cpu private_registrations_pin_revision_and_validate_calls`
to audit the full private inventory. Run `scripts/check_cpu_ablation.py`
against a fusion-ablation build of nxrt-bench to compare the selected,
disabled and reloaded plans. These checks cover CPU registrations and the
16 rule fixtures. They do not measure model throughput.

### CPU workspace and reproducibility

Changing the panel loan during a comparison can introduce rounding noise
independent of fusion. For a selected x86 FP32 NN dense plan with multiple
rows, Gemm and the shared MatMul operation use the same FMA sequence with
or without packing. The minimum tier reads the original operands in register
tiles and adds completed KC panels in order. The preferred path retains
the packed microkernel. This invariant applies within one selected plan.
Other backends and distinct graph rewrites can have different reductions.

Run on an AVX2/FMA host with
`NXRT_REQUIRE_SIMD_X86_TESTS=1 cargo test --locked -p nxrt-ep-cpu --lib -- dense_nn_grant_changes borrowed_nn_matches unfunded_nn_keeps`.
The grant test compares output bits at zero, preferred, one byte short
and zero again. Its inputs distinguish separate rounding. The portable
test exercises cancellation and the second panel without requiring x86.

### CPU selection boundaries

All 16 private entries in `nxrt-ep-cpu/src/fusion.rs` use optimizer
selection. The provider still owns recognition details, policy and kernels.
CPU uses three installation paths.

| CPU rule family | Path | Boundary |
| --- | --- | --- |
| ChannelGeluAndGuardedSwish, PairwiseDistance, Embedding, SegmentedAttention, ResidualNormalization | `optimizer::rewrite_closed` → `selection::rewrite_batch` | CPU prepares an ordered private call including any live residual |
| AttentionLogNormalizer | `optimizer/normalizer.rs` → `rewrite_batch` | Publish Y and log normalizer together, reject escaping scores and present tensors |
| BlockQuantized Bias, Epilogue, Sibling, SwiGlu, ShortConv | `packed_fp32_fusion.rs` → `rewrite_batch` | Preserve bias order, sibling port order, optional down projection and convolution state |
| MatMulNBitsBias | `recognition::rewrite_matmul_nbits_bias` → `rewrite_batch` | CPU selects its own domain. CUDA keeps its capture and group index checks |
| Projection, SiblingProjectionMerge, ConvBatchNormActivation | `optimizer.rs` → `selection::materialize_batch` | Reserve disjoint regions once and stream new literals one group at a time |
| StorageAttention | `recognition::rewrite_storage_attention` → `Selection::commit` | Reserve Attention with its narrowing stores. Shared load casts live through their last use. CUDA separately declines present shape observers |

A batch borrows a single graph revision. The provider offers complete
calls with explicit inputs and outputs. The selector checks provenance,
external readers, lexical captures, ownership, ordering and immutable
literals. It tries the latest legal producing anchor first. Member removal
order is independent of schema port order. Preparation errors discard the
batch before mutation. For single-call replacements the IR journal also
restores original slots and allocation order on structural validation errors.

For new weights and helper nodes, `materialize_batch` shares the same
reservation checks. Discovery retains IDs and dimensions only. Installation
preserves boundary IDs and metadata, creates fresh values, and removes
only unobserved literals. A missing or malformed literal declines its
own group before edits. A structural failure after installation is a
provider error and the caller must discard the graph. This streaming
path avoids retaining both sets of weights for every layer at once.
Packed gate/up concatenates borrowed slices directly into final buffers.
Sibling merges resolve each matrix once and reuse it across rows.
Convolution folding requires inference statistics and complete tensors.
The CPU oracle exercises two consecutive folds with shared parameters,
two dependent sibling groups and multiple packed pairs. The change/skip
counts describe pass invocations. The plan and reloaded output count
independently check the number of installed regions.

Storage attention separately proves and redirects shape readers. CPU
can still fold an exact sliding window and prune orphaned mask nodes.

#### CPU ConvRelu wire contract

`pkg.nxrt._private.cpu::ConvRelu` revision 1 computes FP32 convolution
followed by ReLU. The wire has X, W, optional vector B and one output.
NCL and NCHW use the standard Conv attributes for their spatial rank.
Private lowering requires static output extents or symbols supplied by
graph inputs. Derived spatial extents still need standard Conv shape
inference, so the CPU pass folds batch normalization and retains ReLU
separately in that case.
The [registry](../../crates/nxrt-ep-cpu/src/kernels/mod.rs) restricts
the private call to Native. It checks arity, revision and geometry.
The [factory](../../crates/nxrt-ep-cpu/src/kernels/conv_ref.rs) verifies
the actual rank and binding, then selects the ordinary Conv workspace
and epilogue. Folded weights remain graph initializers. No extra
transposed-weight cache is charged.

The current [producer](../../crates/nxrt-ep-cpu/src/optimizer.rs) folds
inference BatchNormalization with a constant 2D filter and folds ReLU
only on a private edge. Portable export and conflicting private imports
retain standard Relu. A plain Conv with an activation annotation fails
admission. A narrow intermediate retains its original rounding point.

Run `cargo test --locked -p nxrt-ep-cpu --test conv_native_reference`
for the f64 oracle and rejected signatures. In the CPU reload gate,
`CpuConvBatchNormActivationFusion` must yield one standard Conv and
one ConvRelu. Disabling the rule retains two Conv, two BatchNormalization
and one Relu. Both public outputs participate in the comparison.

For the wire change, run the candidate ConvBatchNormActivation fixture
against the previous materialization build and the new Native build.
Require the old active plan to contain two standard Conv calls, the new
plan to contain Conv and ConvRelu, and the disabled plan to stay identical.
Use `measure` with output digests, then `paired_timings` with two outputs
and order ABBABAAB. The regular cross-build gate continues to require
identical plans. On the virtual Apple host under tq (debug, one thread,
15 warmups and 301 measurements per process), the median of process
medians was 42.21 µs before and 42.00 µs after. The disabled result was
115.31 and 114.73 µs. Both arms retained their output bytes across the
change. Maximum absolute error against the independent reference was
9.54e-7 for the fold and zero for the disabled graph. The small difference
between builds does not establish a speedup.

#### Streaming CPU selection evidence

Build both binaries with `cargo build --locked -p nxrt-bench --no-default-features --features fusion-ablation`
using separate targets. A is `4de14b060`. B is the materialization branch
`d54a255e6` merged in #7063. Use the script from that branch before the
second Conv gained a trailing Relu. Limit Rayon, Accelerate
and OpenMP to one thread, then swap the paths for the second run.

```sh
tq run python3 scripts/check_cpu_ablation.py --bench "$B" --baseline-bench "$A" --projection-pairs 64 --runs 51
tq run python3 scripts/check_cpu_ablation.py --bench "$A" --baseline-bench "$B" --projection-pairs 64 --runs 51
```

In the virtual Apple host debug build, both orders passed all 16 rules
and 87 outputs per sweep. Each arm matched its corresponding output
digests across builds. For each process, measure Session creation once
and report median execution over 51 runs after 15 warmups. The table
gives medians across four processes per build, with the named rule on.

| Fixture | Session A / B (ms) | Execution A / B (ms) |
| --- | --- | --- |
| 64 packed projection pairs | 144.95 / 65.02 | 13.150 / 13.176 |
| Two shared-weight convolutions | 22.62 / 23.31 | 0.0390 / 0.0392 |
| Two dependent sibling groups | 23.28 / 22.94 | 0.1192 / 0.1149 |

Packed Session samples had disjoint ranges (143.55–149.44 and
62.80–77.69 ms). All three execution ranges overlap. These are host
preparation results. Release throughput needs a separate measurement.

#### Original single-region CPU measurements

Run the CPU, CUDA host and optimizer library suites with and without
`--features fusion-ablation`. The packed reload test checks registry
controls, serialized port order and CPU kernel construction. The CI script
also constructs a seeded model for each registered CPU rule and compares every output across
two native sessions. It checks the expected calls in the active plan,
a distinct disabled plan and exact change/skip counts. Run it with NumPy
and ONNX installed. Omit `--runs` for verification alone.

```sh
cargo build --locked --release -p nxrt-bench --features fusion-ablation --bin nxrt-bench
tq run python3 scripts/check_cpu_ablation.py --bench target/release/nxrt-bench --runs 1001
```

Release sample on Apple M5 Ultra (Virtual), default global tq queue,
order A B B A, A = 2193f8391 and B = this selection change. Each entry
reports two run medians, 15 warmups and 1,001 alternating measurements
per arm. Disabled means B with exactly the named rule disabled.
ProjectionFusion and SiblingProjectionMerge are enabled only for their
respective tests. The default policies are unchanged. All four runs
produced identical plan pairs and identical maximum active versus
disabled errors. Relative tolerance is zero. Q8 SwiGLU exceeds 1e-5
on both revisions and uses the CLI absolute default of 1e-4. Other
cases use 1e-5.

| CPU fixture | Previous µs | Candidate µs | Disabled µs | Max absolute difference |
| --- | ---: | ---: | ---: | ---: |
| BlockQuantizedBiasFusion | 6.00 / 5.96 | 5.83 / 6.00 | 5.96 / 6.12 | 0 |
| BlockQuantizedEpilogueFusion | 6.25 / 6.00 | 5.83 / 5.54 | 7.21 / 6.92 | 0 |
| BlockQuantizedSiblingFusion | 11.21 / 9.96 | 10.21 / 10.58 | 10.88 / 11.29 | 0 |
| BlockQuantizedSwiGluFusion | 18.79 / 18.29 | 18.12 / 18.62 | 16.04 / 16.33 | 3.08e-05 |
| BlockQuantizedShortConvFusion | 5.63 / 5.54 | 5.58 / 5.58 | 11.46 / 11.38 | 1.49e-08 |
| ChannelGeluAndGuardedSwishFusion | 1.54 / 1.54 | 1.50 / 1.54 | 1.83 / 1.83 | 0 |
| ResidualNormalizationFusion | 1.62 / 1.62 | 1.58 / 1.58 | 1.88 / 1.88 | 0 |
| PairwiseDistanceFusion | 1.29 / 1.25 | 1.21 / 1.17 | 3.08 / 3.00 | 0 |
| AttentionLogNormalizerFusion | 1.92 / 1.88 | 1.83 / 2.00 | 2.96 / 3.25 | 0 |
| StorageAttentionFusion | 1.79 / 1.75 | 1.75 / 1.79 | 2.29 / 2.29 | 5.96e-08 |
| SegmentedAttentionFusion | 2.29 / 2.25 | 2.12 / 2.17 | 10.04 / 10.21 | 5.96e-08 |
| EmbeddingFusion | 1.46 / 1.50 | 1.58 / 1.50 | 4.04 / 3.75 | 0 |
| ConvBatchNormActivationFusion | 3.12 / 3.08 | 3.17 / 3.21 | 4.79 / 4.75 | 4.77e-07 |
| MatMulNBitsBiasFusion | 2.46 / 2.62 | 2.50 / 2.46 | 2.79 / 2.75 | 0 |
| ProjectionFusion | 4.50 / 4.58 | 4.58 / 4.54 | 4.46 / 4.50 | 0 |
| SiblingProjectionMerge | 4.00 / 4.08 | 3.96 / 3.96 | 3.79 / 3.79 | 0 |

Median session construction across these fixtures in run order was
4.570, 4.530, 4.581 and 4.594 ms. First runs were 91, 94, 87 and 91 µs.
A shorter 151-sample sweep also found no consistent migration slowdown.
The Q8 SwiGLU fixture at width 256 is slower than its disabled path
which retains sibling fusion. Both optional projection merges also cost
more on these small shapes. Do not infer model throughput or general
profitability from these fixtures.

### ANE dynamic program reuse (P6–P8)

Each [dynamic kernel](../../crates/nxrt-ep-ane/src/dynamic.rs) owns two
separate lists, each bounded to two entries. Shape queries can populate
folded graphs without touching the order of executable programs. A cold
execution validates concrete Host inputs, immutable weights, lowered targets
and destination views before releasing the older program. Dense gathers stay
alive through compilation. A device compilation failure can cost the older
entry because IOSurface allocation must remain bounded. The most recent
successful program and the pending graph survive. A hit skips lowering,
validates current bindings in the partition and moves to the front only
after successful execution and readback.

Run `cargo test --locked -p nxrt-ep-ane --lib dynamic::tests` with default
features and again with `--features fusion-ablation`. The Host guard test
uses production execution with non-Host inputs, non-Host destinations and
an incorrect extent. It checks the rejection reason and untouched output.
The cache test uses the production cache with stand-in programs to inject
a failed guard, a failed warm invocation and a failed compilation, then
retries. For actual hardware use
`cargo test --locked -p nxrt-ep-ane --lib dynamic::tests::strict_cache_checks_each_concrete_shape_and_retries_misses -- --exact --ignored`.
Host checks alone do not establish NPU dispatch, parity or performance.

### ANE projection selection

Both ANE passes use [rewrite_batch](../../crates/nxrt-optimizer/src/selection/replacements.rs).
`FuseActivatedProjectionPair` offers the activated projection with its
FP16 consumer. [FusePackedProjectionBoundaries](../../crates/nxrt-ep-ane/src/prefill/residual.rs)
offers each complete projection with its eligible input RMS, output RMS
and residual. Selection sees both scales before committing any edit.
A one-row Host binding and an accelerated prefill share these signatures.

The estimated ANE bank budget is keyed by the original projection ID.
`offer_at` rejects a slot outside the group and retains that projection's
slot by placing it last in the removal order. The IR detaches all edges
before discarding intermediate values, including those produced by an
earlier RMS node. A reused ID conveys no permission to reuse stale analysis.
Head layout passes check closure again on the committed graph before
constructing view shapes. Each output bank can decline independently.

[Replay tests](../../crates/nxrt-ep-ane/src/prefill/replay.rs) compare
six revision-1 signatures after dropping the source graph, policy and
provider. The replacement provider disables both ANE passes. Each case
requires the registered pass to change the enabled source and skip the
disabled one. Invalid layouts on every present port, a conflicting
attribute, changed input extents and a wrong binding revision must fail.
The multi-bank fixture preserves the omitted bias between opposite Q4_0
banks. Its two outputs are checked separately. These six boundaries use
the runtime domain at revision 1 for shape inference. The activated pair
uses the ANE private domain at revision 1.

For each boundary, compare the prepared region's operator names and
domains to the reloaded graph. Both arms are checked against an FP64
calculation on two different inputs in the same session. For input x,
let v be x or the scaled RMS-normalized x (epsilon 1e-5). The diagonal
banks produce v for a linear projection, v and -v for the two-output
projection, and -v² times sigmoid(v) for SwiGLU. Residuals add x.
Opposite gate and up banks make a swapped input visible. The one-row
test requires zero device compilations, calls and processed rows.

Host admission also checks 128-row estimates for all twelve plans.
Each must identify the intended projection, charge two bytes per weight
for its one, two or three banks, and offer positive prefill savings
with zero decode savings under the test profile. These are modeled
costs. To check device execution on a machine with an ANE, run

```sh
tq run cargo test --locked -p nxrt-ep-ane --features fusion-ablation --lib -- \
  --ignored --exact --test-threads=1 \
  prefill::replay::full_tile_projection_boundaries_execute_on_ane \
  prefill::admission::tests::reloaded_pair_matches_unfused_ane \
  dynamic::tests::strict_cache_checks_each_concrete_shape_and_retries_misses
```

The full-tile test requires a positive dispatch delta, exactly 128
processed rows per invocation, no recompilation on the second input
and absolute error at most 0.01. The activated pair checks every
reversed output column against the Gaussian CDF GELU of the selected
input, including negative values. Its replay must reject a profile
whose program budget no longer admits the bank. All three device
probes reported no Neural Engine in the current macOS environment.

On Apple Silicon run
`cargo test --locked -p nxrt-ep-ane --features fusion-ablation --lib prefill::`.
The host cases cover private residuals, reload versus the disabled host
path, bank layout and sibling-dependent rotary cache rejection. Device
parity and performance require a separate ANE run, including the ignored
`reloaded_pair_matches_unfused_ane` test. At 1e69f3fc8 the masked context fixture
failed before device compilation because it requested Attention-24
directly from a current-only host. The [context compiler](../../crates/nxrt-ep-ane/src/prefill/context.rs)
now restores the recorded revision through the shared single-node
converter. `host_attention_replays_masked_rows_for_each_saved_revision`
checks alternating mask rows in four heads for every opset from 23 to 29.
The device rerun returned seven absent-engine probe errors and eight
hardware-unavailable compilation errors. Device parity remains open.

For the one-row Host path run

```sh
tq run cargo test --locked --release -p nxrt-ep-ane --features fusion-ablation --lib -- --ignored --exact prefill::replay::time_projection_boundaries --nocapture --test-threads=1
```

This compares sessions built from the two serialized graphs. Each input
is FP32 of shape `[1,32]` with Q4_0 diagonal weights. First check all
seven outputs at absolute tolerance 1e-6 on both input vectors. Then interleave off/on/on/off
batches of 256 calls, discard one warmup round and take the median of
16 batch means per path. Timing excludes startup and includes the session
call and output allocation. Both paths require zero ANE dispatches.

Three Apple Silicon runs at 1abeba4cc produced
the following medians of the three per-run results. Both arms use the
same new binary. These timings measure one-row Host fusion only.

| Reopened projection | Pass off, ns | Pass on, ns |
| --- | ---: | ---: |
| `BlockQuantizedMatMulResidual` | 1553 | 1410 |
| `BlockQuantizedSwiGLUResidual` | 2841 | 2605 |
| `RmsNormalizedBlockQuantizedMatMul` | 1681 | 1560 |
| `RmsNormalizedBlockQuantizedSwiGLU` | 2969 | 2851 |
| `RmsNormalizedBlockQuantizedSwiGLUResidual` | 3261 | 2874 |
| `RmsNormalizedBlockQuantizedMultiMatMul` | 2645 | 2520 |

#### ANE projection Host replay with independent values (#6928 P4–P5)

After separating the two SwiGLU banks, twelve fresh release processes
ran the Host timing test above on macOS arm64 under the default queue.
The first three runs had mixed signs, so nine additional processes ran
with the same settings. All twelve are included. Set VECLIB_MAXIMUM_THREADS,
RAYON_NUM_THREADS, OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to one.
Off and on are medians of per-process medians in nanoseconds. The ratio
is the median of within-process on/off ratios.

| Projection | Off | On | Ratio | Faster processes |
| --- | ---: | ---: | ---: | ---: |
| Linear + residual | 1768.5 | 1526 | 0.862 | 11/12 |
| SwiGLU + residual | 3408.5 | 3318 | 0.937 | 11/12 |
| RMS + linear | 1936 | 1785.5 | 0.934 | 10/12 |
| RMS + SwiGLU | 3398.5 | 3257 | 0.959 | 10/12 |
| RMS + SwiGLU + residual | 3633 | 3270.5 | 0.901 | 11/12 |
| RMS + multi | 2982.5 | 2892.5 | 0.962 | 10/12 |

The largest individual ratio was 1.398 for RMS + multi. These data
support a typical benefit on this Host fixture only. They do not
establish a cross-build speedup or any ANE hardware performance.

### CUDA rounded unary and reduction chains

The standalone registry admits these revision 1 calls in
`pkg.nxrt._private.cuda`. Each has one activation and one result with
identical dtype and shape (FP16, BF16 or FP32). Dynamic rows use input
metadata. Selection checks the loaded call, including its layout,
without matching a source subgraph.

| Source expression | Call | Arithmetic contract |
| --- | --- | --- |
| Reciprocal(Sqrt(x)) | RoundedRsqrt | Round the square root to storage precision before reciprocal |
| Div(x, Sqrt(ReduceSumSquare(x))) | RoundedL2, round_square = 0 | Preserve the reduction and square-root rounding points |
| Div(x, Sqrt(ReduceSum(Mul(x,x)))) | RoundedL2, round_square = 1 | Round the products before the reduction |
| Same with Add before Sqrt | RoundedL2, round_square = 1, epsilon present | Round the sum plus epsilon, including an explicit zero |

RoundedL2 stores a signed axis. A separately stored square requires a
static axis length of 1 to 256 to match the reduction tree. A finite
epsilon is valid only in that form. Overridable axes and epsilon values
stay outside the rewrite. Native passes share the immutable selection
batch. Portable export keeps the original expressions. ORT compilation
retains advertised unary shapes with in-memory arithmetic artifacts.
The standard factories no longer interpret private attributes on input
models.

Run `cargo test --locked -p nxrt-ep-cuda --features fusion-ablation --lib rounding_chains`
for reload, symbolic rows, observed intermediates, mutable literals,
portable export and exact pass controls. The controls verify host
selection after reload. For device execution run
`cargo test --locked -p nxrt-ep-cuda --features gpu-tests --test pointwise_gpu --test cuda_parity_batch10_gpu`
on CUDA. Check the rounded reciprocal against the two launches and
the BF16 normalization result against the independent golden. GPU
execution, timing and end-to-end model parity remain unverified here.

### P8 strict placement and resident rows (#6928)

Use the built plugin and matching backend from the Drift workflow.
Set `NXRT_ML_DRIFT_TEST_DEVICE=metal`, `NXRT_ML_DRIFT_TEST_PLUGIN` and
`NXRT_ML_DRIFT_BACKEND_LIBRARY`. Run the strict_session integration binary
through the default tq queue with
`--ignored --exact strict_recurrent_admission strict_packed_rows --test-threads=1`.
The Apple virtual Metal device passed both checks. The packed fixture
compares signed row IDs, partial groups, implicit and explicit zeros,
and retains three initializers or two when the table is a runtime input.
The broader strict_session test passed MatMulNBits with K=17 and
2/4/8-bit weights, mode-2 visible attention scores with four padding layouts
and symbolic KV lengths 2, 3, 2. It also exercised the verified ONNAX
pullbacks with nonfinite seeds, invalid external lengths, FP32 distance
subnormals, empty matrices and FP64 arithmetic on CPU. These checks
exercise the default Metal configuration. Other backends need their own runs.
The subword Expand and Slice paths use shared host storage. These are
correctness and residency observations, without a timing or GPU-only claim.

Run `cargo test -p nxrt-ep-drift --lib --features fusion-ablation packed_rows`
for the byte-preserving disabled control, changed count, escaping row
rejection and ONNX reload. Run the nxrt-session microsoft_lowering_parity
and executor tests for contiguous head grouping and omitted carries.
The full default Metal `strict_session` passed with CPU fallback disabled
for strict probes and explicit fallback for mixed-placement probes.
Run `cargo test -p nxrt-ep-drift --lib --features fusion-ablation pairwise_distance`
to check the independent distance control and wire replay. Boundary length
guards cover direct graph inputs. They do not validate graph-produced lengths.
Host ANE tests passed on the virtual machine. Device creation reported
no Neural Engine, so NPU execution and timing remain open.

### CUDA fixed-pair recorded attention

[FixedPairRecordedAttention v1](../../crates/nxrt-ep-cuda/src/fixed_pair_replay.rs)
in `pkg.nxrt._private.cuda` represents two linear axis-2 cache updates
followed by FP32 attention. Gather the first position as the start for
both updates. Query row i sees columns up to and including position i.
The two present caches are independently observable. The closed source
requires default attention scaling and an explicit position mask.

| Ports in order | Required tensors |
| --- | --- |
| Inputs 0–1 | FP16 past K and V, each [1,H,C,D] |
| Inputs 2–3 | FP16 new K and V, each [1,H,T,D] |
| Input 4 | FP32 query [1,Q,T,D], Q divisible by H |
| Inputs 5–6 | INT64 positions [1,T] and an immutable INT64 scalar zero |
| Outputs 0–2 | FP16 present K, FP16 present V and FP32 attention matching query shape |

The configured factory chooses the implementation. A static singleton
can use the ordinary or singleton Flash profile. Prefill checks its own
kernel limits. The transition profile requires a shared symbolic T and
checks 1 or 2 rows at invocation. No profile, source IDs or captured
CUDA resources are part of the wire format. Recording still validates
live addresses, device, layout, storage ranges and context.

The [Device adapter](../../crates/nxrt-ep-plugin/src/compile_optimizer.rs)
accepts a lowered call only when the EP opts in, owns the exact initializer
bindings and supplies a graph kernel through normal admission. Compile
checks the scalar value before upload. This is a Rust provider hook with
no change to the C ABI. The feature stays behind the configured Native
factory. It is a required execution route and has no optional fusion switch.

Run `cargo test --locked -p nxrt-ep-cuda -p nxrt-ep-plugin -p nxrt-ep-api --lib --features nxrt-ep-cuda/fusion-ablation`.
`recorded_profiles_select_from_wire_and_recheck_ports` serializes the
winning call, drops its source and checks every port, aliasing, layout
and version. The [driverless adapter test](../../crates/nxrt-ep-cuda/src/fixed_pair_replay/adapter_tests.rs)
exercises GetCapability and Compile without the source pass, including
the transition shape resolver. It checks five initializers for the original
graph and only the zero scalar on reload. This uses a stand-in kernel.
Actual CUDA graph capture, numerical comparison and timings on device
remain open.

### P6 CPU projection destination study (#6928)

Source at 43b309f99 plus the
[projection probe](../../crates/nxrt-session/benches/workspace_loan/projection.rs)
on both builds. Follow the [release commands](../../crates/nxrt-session/benches/README.md#cpu-projection-destination).
Apple M5 Ultra (Virtual), macOS arm64, Rust 1.100.1, default features,
one worker. One default tq reservation, baseline/candidate/candidate/baseline,
five measured 20 ms or longer windows per arm per process after window zero.
Exact output checks cover both sides of Relu. Session must reduce the
three-node source to one FusedGemm. The provider probe takes that same
call, binds constant W and bias and refines the live workspace requirement.

| FP32 M × K × N | Required bytes before → after | Direct median µs before → after | Session median µs before → after | Session wall range µs before → after |
| --- | ---: | ---: | ---: | --- |
| 1 × 64 × 256 | 1024 → 0 | 0.984 → 0.748 | 1.981 → 1.744 | 1.947–2.021 → 1.721–1.773 |
| 16 × 64 × 256 | 16384 → 0 | 10.774 → 2.200 | 12.384 → 3.479 | 12.319–12.456 → 3.400–3.589 |
| 1 × 512 × 1024 | 4096 → 0 | 22.149 → 21.313 | 23.475 → 22.332 | 22.863–23.916 → 21.816–22.939 |

Keep the shared channel epilogue and guarded destination. The combined
change removes the staged FP32 result and general per-element broadcast
indexing for this case. The larger single-row windows overlap. Cold builds
ranged from 2.07–5.29 ms before and 2.07–29.90 ms after. First runs ranged
from 70–570 µs before and 56–3348 µs after. Two processes per revision
cannot establish a cold-start benefit or a break-even count.

Reproduce correctness with `cargo test -p nxrt-ep-cpu --lib`,
`cargo test -p nxrt-executor --lib` and
`cargo test -p nxrt-session --test fused_gemm_parity --test projection_fusion --test standard_fusion_parity --test sibling_projection_merge_parity`.
The live bias overlap test forces a direct → staged decision on the same
kernel. Origin canaries exercise aligned and unaligned outputs. Session
compares fused against disabled execution. Kernel workspace excludes
output ownership, packs and peak process memory. This probe does not
measure plan misses, worker coordination or application throughput. The
remaining Session gap includes output allocation and retirement. It cannot
justify a second execution path. P7 and P8 remain open.

### P7 failure during variant replacement (#6928)

The [selected kernel cache](../../crates/nxrt-executor/src/selected/kernel_cache.rs)
prepares and checks a new kernel before retiring the device graph that
may reference the old workspace. At the per-node limit it retires the
exact registration before dropping the least recently used entry. Only
then can it publish the new key, miss count, readiness epoch and shared
constant owner. Selection scans this node's live keys and copies one
victim key. No warm lookup needs to sort variants.

On 2bf4ff252 a forced reset error at the default four-entry limit
left five visible entries and five misses. A retry could hit the new
entry without retrying retirement. The
[regression](../../crates/nxrt-executor/src/selected/tests/mod.rs)
fails retirement twice and checks the old key set, statistics and next
readiness epoch after each error. Recovery must retry the same
registration, publish once and evict only the coldest variant. This
tests the provider boundary through an injected failure. It does not
simulate device memory access after a driver error.

```sh
for cap in 1 2 4 9; do
  ONNX_RUNTIME_KERNEL_CACHE_VARIANTS_PER_NODE=$cap cargo test --locked -p nxrt-executor --lib failed_variant_retirement
done
```

### Drift retained input fills (#6928 P7)

A writable input callback alone promises access for one call. V5
capability `NXRT_DRIFT_FFI_RETAINED_FILL` additionally promises byte
preservation across consecutive successful filled runs of the same
executable on the same input port and span. No table or descriptor
size changes. Legacy backends keep receiving full writes. The Metal
implementation lends the external port's owned idle tensor under
the run lock. Other backends default to transient input.

The EP checks the device bit and function pointer together. Only
immutable banks can skip writes. Dense and parallel packed projections
and projected LinearAttention take the previous address out of the
cache before the call and publish it again only on synchronous success.
A decline invalidates it before ordinary execution. Routed projections
also match the expert IDs in each slot and invalidate their slot list
on failure. The compiled tile owns these records. They never cross
graph replacement or private serialization.

Run the host callback checks and the real filled projection separately.

```sh
cargo test --locked -p nxrt-ep-drift --lib weight_fill_reuse
cargo test --locked -p nxrt-ep-drift --lib expert_fill_checks
tq run cargo test --locked --release -p nxrt-ep-drift --lib -- \
    --ignored --exact packed_matmul::metal_retained_weight_fill --nocapture
```

On M5 Ultra (Virtual) the same Rust test loaded the pre-change Metal
backend and a rebuilt one, both using ML Drift a575efa02. For a 128 KiB
FP16 bank the old backend reported false and retained no address. The
new backend reported true and lent the same span three times. Changing
the activation to 1, 2 and −3 produced 256, 512 and −768 respectively
in every output column on both builds. Host tests poison a slot to
distinguish actual writes from reuse, including failed and unsupported
calls followed by retry. The real Metal run covers successful fills.
It does not inject GPU failure or measure an application speedup.

### P7 guarded CPU dispatch (#6928)

The selected executor already guards prebound calls by input shapes, shape
facts and entry lifetime. Workspace preparation can install a new binding
before dispatch. One invocation can therefore record both a miss and a
prebind hit. The static and dynamic tests in
[`decode_memo_and_capture`](../../crates/nxrt-executor/src/selected/tests/decode_memo_and_capture.rs)
check the exact executor, changed rows, rebound values and retained output.
Run `cargo test -p nxrt-executor --lib` and `cargo test -p nxrt-session --lib`.
The latter also checks cancellation during transfer and rejection of a
cancelled successor at a reused epoch.

Repeat the P6 protocol against c7ec738e3 with the domain lookup moved
to the binding miss path. The three warmed cases each held one variant,
one cumulative miss and zero evictions. The first candidate process ended
with 69,379 / 35,203 / 5,331 prebind hits respectively. Session medians
in µs were 1.692 → 1.720, 3.534 → 3.364 and 22.262 → 22.722. All three
wall ranges overlap and the direct control also moved. Keep the simpler
miss-only lookup. There is no measured case for another interpreter or
an additional replay cache on this projection. Worker scaling and
application-level performance remain unverified.

#### Measuring guarded reuse

The historical prebind totals above include workspace preparation. Current
`prebind_hits` counts successful dispatch lookups only. A workspace probe
can use a live binding (`workspace_prebind_hits`), resolve a full key or
install a new one. A memoized plan skips the probe entirely. Full-key
`hits` and `misses` include preparation. Successful `rebinds` are a subset
of misses, so a miss alone does not prove compilation. A dispatch lookup
does not establish successful execution or device residency.

Run `cargo test -p nxrt-session --test executor shape_keyed_cache_is_reused_across_runs`
to check the first two dispatches and one workspace probe, then repeated
dispatch without further probes. Run the CPU, Drift, Drift spatial and MLX
ablation scripts with `--runs 3` to inspect `kernel_cache`. Each timed arm
reports deltas after warmup and entry counts at both boundaries. Paired
reports preserve trial order with null for missing legacy observations.
These are Native counters. Provider-private caches need their own evidence.

On Apple Silicon the debug counter check used the same CPU binary on
both sides of ABBA (16 cases), MLX (15 timed and four verification only),
Drift (161) and Drift spatial (four). All 488 timed arms held their entry
counts with zero full-key hits, misses, rebinds, workspace probes and
evictions. Each arm had three dispatch prebind hits per live entry
(2,577 total). This checks attribution on those fixed fixtures only.

#### Dynamic expert programs and private projections (#6928 P7–P8)

The IR [expert body producer](../../crates/nxrt-ir/src/routed_moe/expert_body.rs)
exports affine weights as `pkg.nxrt._private::MatMulNBits` v1. The
[MLX registry](../../crates/nxrt-ep-mlx/src/ops/quant.rs) and
[Drift parser](../../crates/nxrt-ep-drift/src/operators/matmul_nbits.rs)
accept this revision under their existing packed geometry checks. Retain
the independent upstream domain. Do not remap unrelated domains by op name.

On Apple Silicon five of eight MLX cache fixtures originally failed to
claim all nodes. Dense and Q4_K controls worked. All eight passed with
the private registration, including external mapped weights, empty batches
and CPU misses. The selected and dense cases hold the number of live
Native entries constant across changes to rows or selection count. Each
change rebinds one kernel. The two-projection case rebinds two and leaves
ordinary shape specialization independent. The target compile counter
in the single-program cases stays at three (prototype plus two experts).
The repeated shape tests replace route weights or activations and compare
against source execution. Ordinary CPU fusion and independent private
reload only require stable reuse at identical shapes.

Run `cargo test -p nxrt-session --test affine_moe` and
`cargo test -p nxrt-executor --lib cache_selection::`. For Metal use
the following from the repository with the scoped MLX SDK and Drift
backend installed. Set the plugin paths to the corresponding built images.

```sh
export NXRT_HYBRID_MOE_TEST_PROVIDER=mlx NXRT_HYBRID_MOE_TEST_DEVICE=mlx
export NXRT_HYBRID_MOE_TEST_PLUGIN="$NXRT_MLX_PLUGIN_PATH"
tq run cargo test -p nxrt-executor --lib cache_selection:: -- --ignored --test-threads=1
for case in choose_cpu_without_body_compute choose_target_and_match_source cross_at_group_rows; do
  tq run env ONNXRUNTIME_EP_MLX_TRACE="$PWD/$case.trace" cargo test -p nxrt-executor --lib "funded_mlx_dynamic_costs_$case" -- --ignored --test-threads=1
done
tq run cargo test -p nxrt-ep-drift --test strict_session -- --ignored --test-threads=1 strict_private_matmul_nbits strict_rebind_gemm strict_projection_after_variable_slice_rebinds_rows
```

The three independent debug traces recorded 0, 4 and 2 MLX compute and
evaluation pairs respectively. The crossing case selected CPU, MLX, MLX,
CPU with fresh inputs. Drift Metal verified 2/4/8-bit projections with
a partial last block plus dynamic GEMM and slice-driven row changes.
This does not verify cached expert placement on Drift or other devices.

For existing MLX paths compare 241d6d8c0 and the registration change.
Build both plugins with `cargo build --locked --release -p nxrt-ep-mlx --features fusion-ablation`
and one `cargo build --locked --release -p nxrt-bench --features ablate-drift --bin nxrt-bench`.
Use `tq run python3 scripts/check_mlx_ablation.py --bench "$BENCH" --baseline-library "$A" --library "$B" --runs 201`
and swap A/B, keeping Rayon, OMP and Accelerate at one thread. All
19 cases passed their plan and output checks. Four were verification
only. For each timed case take the median of four process medians per
build across both orders. Over 15 cases the median candidate/base ratio
was 0.996 enabled (0.972–1.026) and 0.997 disabled (0.986–1.036).
MatMul was the slowest ratio in both. A preliminary 51-run MatMul
ratio of 1.142 reversed to 0.957 at 201 runs in reverse order.
These are short fixture timings, with no application speedup claim.

#### Native CUDA projection admission

The CUDA [standalone registry](../../crates/nxrt-ep-cuda/src/kernels/mod.rs)
registers the private projection at v1 only and leaves the upstream
plugin descriptor list unchanged. The [CUDA passes](../../crates/nxrt-ep-cuda/src/optimizer.rs)
use the same bias, gate/up, residual normalization and QKV recognition
for both spellings. Gate/up and QKV require one source domain. QKV
keeps that domain on the concatenated projection. Native bias and RMS
folds use a [revisioned projection call](../../crates/nxrt-ep-cuda/src/optimizer/projection.rs).
The shared projection keeps its six-slot limit. The CUDA call takes X,
packed weights, scales, optional zero points, an empty group-index slot,
optional bias or residual and optional gamma. Gamma requires a finite
nonnegative epsilon and the supported FP16 prologue geometry. With
`add_after_round=1`, the addition observes the projection store. With
zero, an authored bias is applied before the store. A call with neither
a post-round addition nor a prologue is invalid.

The RMS rewrite uses `Selection::commit_group` to reserve the residual
and every normalized consumer together. The bias rewrite can run first.
The combined call retains both the post-round addition and the epsilon.
The graph and registry paths validate the same holes, packed extents and
types. The kernel derives the dynamic output from X and N. Ordinary
MatMulNBits attributes cannot turn on the CUDA epilogue, prologue or
paired gate/up kernel. The ORT compile checkpoint uses a transient
artifact. Portable graph export leaves these folds to the target EP.

The source ablation matrix checks one bias call and two RMS calls after
reload for both input domains, and zero with the respective rule off.
`native_projection_reloads_ordered_stores_and_rechecks_slots` exercises
both passes together, drops the original graph, checks the factory's
arithmetic after reload and rejects invalid group, bias and gamma slots
and NaN epsilon.

Run `cargo test -p nxrt-ep-cuda --features fusion-ablation --lib`.
The host checks exercise exact registration with an unreachable factory,
toggle each rule, inspect changed and skipped counts, then serialize and
reload the fixture. These checks cannot establish CUDA device execution,
completion, workspace usage or latency. The private affine rounding flag
requires a separate store that the current CUDA path cannot guarantee.
MLX also declines additional private attributes. Its strict session test
runs the plain call first and checks the provider decline after adding
the rounding flag.

#### CUDA gated linear attention

The [v1 call](../../crates/nxrt-ep-cuda/src/kernels/linear_attention/gates.rs)
`pkg.nxrt._private.cuda::GatedLinearAttention` folds Sigmoid on beta,
the decay chain, or both. The decay form adds a bias vector at slot 6
and a coefficient at slot 7. The log flag requests Neg(Exp(coefficient))
with an intermediate store. Slot 3 stays optional. The two outputs are
the recurrent readout and present state. Trajectory requests stay unfused.

`standard_opset` preserves the head and state contract. Zero denotes the
contrib layout, including inverse GQA. Values 27 through 29 select ONNX
semantics, with separate value heads available at 29. Admission and dynamic
output sizing reuse the kernel's geometry calculation. Selection checks
the gate producers as one region before deleting them. ORT stores gate
choices in a transient artifact. Public attributes do not select the fold.

Run `cargo test -p nxrt-ep-cuda --lib --features fusion-ablation` for source
ablation, symbolic reload, missing past, mixed past/present storage relative
to Q, malformed ports and the ORT checkpoint. The source matrix requires
one selected private call after reload and zero with the rule disabled.
On CUDA run `cargo test -p nxrt-ep-cuda --features gpu-tests --test linear_attention_gpu gated_linear_attention_replays_gate_stores`.
It compares both outputs against separate device gate operations byte for
byte and checks the CPU recurrence with dtype-specific tolerance. This
device test has only been compiled locally. GPU parity and timing remain open.

#### Grouped expert projection scheduling (#6928 P6)

The CPU [grouped linear helper](../../crates/nxrt-ep-cpu/src/kernels/moe.rs)
receives an existing destination. Its [transposed-weight GEMM](../../crates/nxrt-ep-cpu/src/kernels/matmul.rs)
writes short products directly into that storage and avoids scheduling
workers. The serial bound counts
M × N × max(K, 1), including a store for each empty dot product. Keep
four-row x86 bands on the original path because the tiled reduction can
differ from the remainder dot. Larger projections keep their existing
parallel paths. An experiment writing single-row strips directly into
disjoint output slices did not show a consistent benefit and was removed.

Build `cargo test -p nxrt-ep-cpu --release --lib --no-run` and set
`EXE` to its reported test executable. Use the same build profile on both
sides. The resident-pool diagnostic times original strips, direct block
and live dispatch in alternating order. The two-worker six-row case
normally distributes rows, so compare dispatch across builds there.
Use the routed sweep as a separate correctness and cost check. Its time
includes fixtures and assertions.

```sh
tq run "$EXE" bench_expert_projection_dispatch --ignored --nocapture --test-threads=1
tq run env RAYON_NUM_THREADS=8 "$EXE" prefetch_matches_serial_across_routing_and_budget_sweep --test-threads=1
```

On Apple M5 Ultra (Virtual), compare c787e55f3 plus only the diagnostic
against the threshold change. Keep OMP and Accelerate at one thread.
Two and eight worker pools were explicit. Interleaving eight processes
in ABBABAAB order gave the following medians of per-process dispatch
medians in microseconds. The diagnostic checked every arm against the
same output, including exact equality on AArch64.

| M × K × N | 2 workers before → after | 8 workers before → after |
| --- | --- | --- |
| 1 × 32 × 64 | 0.379 → 0.170 | 73.06 → 0.161 |
| 2 × 64 × 32 | 0.464 → 0.316 | 120.69 → 0.384 |
| 6 × 32 × 64 | 0.994 → 0.566 | 133.08 → 0.533 |
| 1 × 128 × 128 | 3.66 → 1.77 | 187.87 → 1.71 |
| 1 × 256 × 128 | 7.63 → 4.47 | 241.99 → 4.32 |
| 1 × 256 × 256 | 12.45 → 8.07 | 298.47 → 8.13 |
| 1 × 512 × 512 | 39.59 → 39.19 | 363.15 → 320.11 |
| 1 × 1024 × 1024 | 103.08 → 102.53 | 475.70 → 493.89 |
| 1 × 2048 × 1536 | 298.02 → 297.46 | 540.16 → 578.17 |

The last three shapes retain the previous schedule. The last eight-worker
case ranged from 510–600 µs before and 507–594 µs after. An earlier
ABBA run interleaved with the routed sweep had a candidate outlier at
18.53 ms with its forced strip control at 20.35 ms. Large-shape timing
remains noisy. In that ABBA run the eight-worker routed sweep took
20.07, 0.90, 0.98 and 18.04 seconds, preserving serial versus prefetched
output and cache statistics. The new branch adds no preparation, packing
or retained allocation. These are virtual host fixture results. Bare
metal, x86 and application throughput still require separate verification.

#### Projection worker sensitivity

Use the projection protocol above and the
[worker override](../../crates/nxrt-session/benches/README.md#cpu-projection-destination).
On the virtual Apple machine the 1/4/4/1 run reported the requested
pool bounds. With window zero dropped per process (ten windows per arm),
the 1 × 64 × 256 and 16 × 64 × 256 Session medians in µs were
2.525 → 2.447 and 4.920 → 4.960 with overlapping ranges.
At 1 × 512 × 1024 the direct medians were 26.841 → 94.334 µs
and Session medians 28.719 → 120.417 µs. Four-worker Session windows
ranged from 66.824 to 6476.831 µs. Every case retained one entry, one
miss and zero evictions. A concurrent build and extreme dispersion
prevent isolating scheduler cost. This result warrants a quiet repeat
before changing a production worker threshold.

Repeating after the builds finished preserved the direction. In the same
order the three Session medians were 2.286 → 1.862, 4.413 → 4.304 and
26.972 → 100.253 µs. The first two ranges overlap. The last Session ranges
were 24.529–29.349 and 79.176–134.267 µs. Direct execution also slowed
from 24.632 to 86.486 µs, with no overlap. All twelve processes/cases
reported one entry and one miss with no evictions. Keep one worker for
this probe. The direct result locates a cost below Session but does not
identify the cost of the scheduling primitive alone. Leave production
thresholds unchanged pending data on physical CPUs.

#### CPU projection control plans

Run the existing CPU registry workflow command
`python3 scripts/check_cpu_ablation.py --bench target/debug/nxrt-bench`.
The private catalog still requires a one-to-one match. Two additional
portable cases check the effective CPU plan at 16 × 64 × 256 with FP32
inputs. The exact MatMul+Bias control restores MatMul and Add. Disabling
only MatMul+Bias+Relu must leave FusedMatMulBias and Relu. The active
FusedGemm and FusedMatMulBias plans must each survive serialization.

On the virtual Apple host the debug run based on 326223777 passed 18
controls with 27 reloaded outputs. Both shared rules had zero maximum
absolute error against the ONNX reference in both arms. The largest
difference between arms across the suite was 9.54e-7. These checks do
not measure application latency.

#### Projection fork/join isolation

Follow the [CPU protocol](../../crates/nxrt-session/benches/README.md#cpu-projection-forkjoin-control)
and repeat with 4/2/2/4. Base 326223777 with this probe, default features,
Rust 1.100.1 release, virtual Apple M5 Ultra, macOS arm64. The retained
FP32 transpose branch of `matmul_prepacked_into` can use
[`neon_gemv_col_parallel`](../../crates/nxrt-ep-cpu/src/kernels/accelerate_gemm.rs).
Its Rayon loop is shared with the marker and dot arms. The caller stays
outside the pool and checks that the persistent decode scope is inactive.
The 1 × 512 × 1024 product must equal 32 in every lane. Both marker arms
must write just the first lane of each chunk. All eight processes passed.

Wall µs per call, 20 measured windows per row and arm. Deltas are medians
of paired Rayon minus serial samples with full ranges. Serial and Rayon
dot columns show separate medians.

| Order | Workers | Marker delta | Serial dot | Rayon dot | Dot delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2442 | 2 | 30.985 [10.757, 42.211] | 25.075 | 59.838 | 36.490 [9.883, 72.139] |
| 2442 | 4 | 59.876 [15.296, 1190.634] | 25.291 | 105.152 | 79.536 [32.016, 133.468] |
| 4224 | 2 | 10.833 [3.411, 2496.502] | 45.722 | 53.937 | 8.404 [-5.990, 2786.969] |
| 4224 | 4 | 26.132 [7.937, 21672.932] | 30.130 | 138.051 | 111.936 [-7.417, 17303.061] |

Dispatching even minimal work costs tens of microseconds at four workers
here. Full parallel dot medians lost in both orders. The reverse run has
millisecond stalls and some individual paired wins. These measurements
cannot attribute a fixed fraction of Session time to scheduling or set a
portable crossover. Keep the one-worker comparison and existing production
policy. There is no evidence here to add a mandatory pool or change barriers.

### P8 cancellation at provider completion

A prepared call can complete successfully after its write ticket loses
authority. [Fixed steps](../../crates/nxrt-session/src/state/region/fixed/step.rs)
now recheck that ticket when constructing a ready successor. Both direct
staging and deferred finish used to return a private ready value in this
case. Publication already checked the ticket. Keep that last check because
cancellation can still win after completion. Caller-provided scratch can
contain private writes on error. Use the preserving variants to keep the
old ordinary outputs until state and outputs commit together.

Run `cargo test -p nxrt-session --lib`. The
[transition fixture](../../crates/nxrt-session/src/state/region/fixed/tests/transition.rs)
cancels from the provider after writing both private outputs, tests both
completion modes, then retries from the original pin through a reordered
bridge. Only the retry advances the epoch. A second case cancels after
the first write and fails the second. The provider error must survive.
Separate [resident plugin tests](../../crates/nxrt-session/src/state/feedback/resident/tests.rs)
exercise a replacement writer and quarantine after a failed fence.
These fixtures verify coordinator behavior independently of hardware.

At 35be64b5c plus this fix, 865 Session library tests passed, 52 ignored.
With `ORT_DYLIB_PATH=/nonexistent/nxrt-no-ort`, rerun the Session library
with filters `state::region::fixed::tests:: state::feedback::resident::tests::`
(188 passed, 17 ignored) and run
`cargo test -p nxrt-engine --lib -- original_position_history_native_post_forward_cancel native_precommit_channel_cancel`.
Both Engine tests passed. They independently verify Native generation
rollback after forward, clean retry token parity and withheld callbacks.
They do not imply that generation uses the fixed test provider.

The ANE Host test `failed_fence_refuses_candidate_and_returns_leases`
also passed. Its injected failure checks lease retirement. Real Neural
Engine delayed completion remains unverified.

#### CPU classifier application evidence (#6928 P6)

The [reproduction](../../crates/nxrt-session/benches/README.md#cpu-classifier-application)
uses a trained FP32 64 → 256 → 10 handwritten digit classifier with scores
and ArgMax. At 344ed293f with this harness on macOS arm64 Apple M5 Ultra,
Rust 1.100.1, NumPy 2.6.0, ONNX 1.24.0 and scikit-learn 1.10.0, seed 6928
split 1,477 training and 320 held-out images. The model got 309/320 right.
Smaller batches use prefixes of the same held-out set. The full batch
model SHA-256 was `5c5cd9f11d62e78ab93b891d143596faa4ac4b5e6ad8e26dcae01cf06e0619fd`.

Exact ablation replaces FusedGemm with FusedMatMulBias then Relu. Both
plans retain the second FusedMatMulBias and ArgMax. The active plan
reloaded, both outputs matched across arms byte for byte and maximum
absolute error against the ONNX reference was 1.20e-6 or less.
There were no kernel cache misses, rebinds or evictions during measurement.

Each pair is default / disabled. Two queued release sweeps each used 12
processes per shape, 20 warmups then 501 alternating-order runs per arm.
Warm values are medians of process medians for Session run and output drop.

| Images | Warm µs sweep 1 | Warm µs sweep 2 | Startup ms sweep 2 | Planned activation peak bytes |
|---:|---:|---:|---:|---:|
| 1 | 4.896 / 5.625 | 4.167 / 4.813 | 5.88 / 2.54 | 1064 / 2048 |
| 16 | 8.333 / 7.458 | 8.250 / 7.458 | 5.72 / 2.46 | 17024 / 32768 |
| 320 | 73.417 / 332.146 | 73.188 / 346.333 | 6.95 / 3.47 | 340480 / 655360 |

Startup sums provider creation, session construction and first run,
excluding parsing and input setup. Default runs first and pays shared
initialization. Charging the entire observed difference would require
13–18 additional calls at 320 and about 5,200–5,350 at one image.
Do not use this order-biased estimate for a short-lived dispatch cutoff.
Resident 320-image calls favor fusion. At 16 both sweeps favor the split
plan despite its larger activation peak. Keep this as a regression case
for shape-dependent selection. No runtime policy changes follow here.

A separate debug ledger run with a 1 MiB derived-weight budget saw zero
Host grants at construction. Both arms retained 75,776 bytes of derived
weights at one image after the first call and after 20 more calls, zero
at 16 and 320. Idle workspace trim reclaimed zero throughout. Every
session returned the ledger to zero on drop. These are provider grants,
excluding process RSS, model storage and transient allocations. The
application uses dense inputs and does not cover aliasing or competing EPs.

#### FP32 projection epilogue follow-up (#6928 P6)

The FusedGemm CPU kernel now applies Relu while writing the bias sum
when the output is FP32. No intermediate rounding is needed there.
Narrow destinations still round the Add before activation. Both plans
retain their original MatMul routes and storage admission. The fix
removes a pass over the output without a batch-specific threshold.

Run the [classifier protocol](../../crates/nxrt-session/benches/README.md#cpu-classifier-application)
with `--runs 1001 --trials 10` for each A B B A leg in one queue job.
A is the previous 344ed293f release binary with the #7097 driver.
B is c3f64c9c4 plus this epilogue. Same machine and thread settings as
above. Entries are medians of ten process medians in µs per batch,
each shown as active / exact disabled.

| Images | A1 | B1 | B2 | A2 |
|---:|---:|---:|---:|---:|
| 1 | 4.167 / 4.791 | 4.188 / 4.896 | 4.166 / 4.854 | 4.354 / 4.979 |
| 16 | 8.458 / 7.625 | 6.688 / 7.375 | 6.708 / 7.375 | 8.417 / 7.542 |
| 320 | 73.770 / 343.083 | 42.105 / 340.291 | 42.833 / 337.875 | 81.771 / 321.125 |

For 16 images B's active medians spanned 6.500–7.042 µs across
processes versus A's 8.333–8.833. The regression against disabling
fusion reversed in both B legs. At 320 the active ranges also separated.
Single-image ranges overlap. Model hashes and both output digests
matched across binaries for each size, with independent reference and
reload checks. These are local warm results only. The changed loop
combines arithmetic and stores, so timing cannot isolate the cost of
memory traffic alone.

Run `cargo test -p nxrt-ep-cpu --lib -- kernels::fused_gemm:: kernels::fused_matmul_bias:: kernels::relu:: kernels::matmul::`
for the strided 17-channel bias and staged broadcast, NaN, overlapping
rebinding, narrow rounding, activation and matrix controls.

#### CPU projection placement and rebinding (#6928 P6)

The [Session test](../../crates/nxrt-session/src/hetero/tests/projection_cover.rs)
uses the classifier's 64 → 256 projection geometry with runtime weights,
a transposed activation and a pinned Neg consumer. Two ordinary Host CPU
registrations compete for the unpinned prefix. The first wins. Inspect
the prepared executors for Transpose and FusedGemm at 1 and 16 rows.
Exposing the pre-activation sum at 16 rows must retain Relu and return
the raw sum. The original plan can be priced. Replacing its graph with
the same node IDs but opposite visibility, or substituting a different
CPU at the winning ID, must reject pricing.

An accepted consumer that fails compilation must fail sibling creation.
After retry, two owners start together with independent inputs and
opposite signs. Each rejects a wrong-rank feed between valid invocations,
then reproduces the per-element oracle. The consumer compilation count
stays fixed during replay. The barrier synchronizes entry, without
assuming OS scheduling or simultaneous kernel execution.

Session owns its outputs. Exercise overlapping storage directly at the
[CPU binding boundary](../../crates/nxrt-ep-cpu/src/kernels/fused_gemm.rs).
On one kernel, compare disjoint and overlapping bias, then rebind to
a transposed left operand and reversed bias at unchanged dimensions.
The alias must add at least one result buffer relative to identical
disjoint strides. The workspace tests additionally reject a one-byte
short loan before publication. These tests cover CPU registrations,
not cross-device choice or performance.

```sh
export ORT_DYLIB_PATH=/nonexistent/nxrt-no-ort
NXRT_HETERO=1 cargo test --locked -p nxrt-session --lib -- projection_cover host_ownership host_views host_retry
NXRT_HETERO=0 cargo test --locked -p nxrt-session --lib projection_cover
cargo test --locked -p nxrt-ep-cpu --lib -- kernels::fused_gemm:: kernels::matmul::result_workspace_tests::
```

#### CPU exact disabled plans and output variants (#6928 P5)

The [CPU CI sweep](../../scripts/check_cpu_ablation.py) now requires the
ordered domain and operator list after disabling each rule. The control
uses the authored graph except where a shorter fusion survives. Disabling
MatMul + bias + Relu retains FusedMatMulBias. Disabling packed SwiGLU
retains BlockQuantizedMultiMatMul on the two inputs. Check both plans,
the observed rule, its commit and skip, independent ONNX outputs and
active replay. The 16 registered CPU private rules have 27 cases.
Two shared rules bring the total to 29 graphs and 44 replayed outputs.
Each case passed in debug verification and release timing.

ResidualLayer1 through 4 respectively publish Y, Y and sum, Y with
mean and inverse standard deviation, or all four. The two even cases
also include pre-normalization bias. GuardedSwish uses alpha 0.75 and
a negative infinity sentinel. Only the masked intermediate may be
non-finite. The final output must agree with the Where oracle.

Use release nxrt-bench built with `--no-default-features --features fusion-ablation`.
On the same macOS arm64 M5 Ultra host, A was 344ed293f and B was
c3f64c9c4 with the #7098 FP32 epilogue. Run the current script twice
with interchanged arguments. The table reports B only, in µs per call,
as active / disabled. Each cell uses the median of the two process
medians for B, 15 warmups and 1001 calls per arm. Both orders agreed
on each arm's output digests across binaries. The error column is the
larger absolute error against the independent reference across arms.

```sh
export ORT_DYLIB_PATH=/nonexistent/nxrt-no-ort
export VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tq run python3 scripts/check_cpu_ablation.py --bench "$B" --baseline-bench "$A" --runs 1001
tq run python3 scripts/check_cpu_ablation.py --bench "$A" --baseline-bench "$B" --runs 1001
```

| Case | Outputs | ABBA | BAAB | Max error |
|---|---:|---:|---:|---:|
| Bias | 1 | 6.854 / 6.958 | 6.333 / 6.438 | 3.6e-07 |
| Epilogue | 1 | 6.062 / 7.208 | 6.167 / 7.375 | 4.2e-07 |
| Sibling | 2 | 11.416 / 11.791 | 10.917 / 11.396 | 4.8e-07 |
| SwiGlu | 1 | 20.083 / 18.166 | 19.646 / 18.354 | 1.8e-07 |
| ShortConv | 2 | 7.021 / 14.229 | 7.166 / 14.479 | 1.5e-08 |
| ChannelGeluAndGuardedSwish | 1 | 1.958 / 2.312 | 1.958 / 2.292 | 1.2e-07 |
| ResidualNormalization | 2 | 2.083 / 2.396 | 2.083 / 2.396 | 2.4e-07 |
| PairwiseDistance | 1 | 1.355 / 3.458 | 1.562 / 3.896 | 4.4e-16 |
| AttentionLogNormalizer | 2 | 2.458 / 3.833 | 2.437 / 3.896 | 1.2e-07 |
| StorageAttention | 1 | 2.292 / 2.959 | 2.270 / 2.959 | 6e-08 |
| SegmentedAttention | 1 | 2.687 / 12.604 | 2.708 / 12.750 | 6e-08 |
| Embedding | 1 | 1.875 / 4.750 | 1.875 / 4.688 | 0 |
| ConvBatchNormActivation | 2 | 5.479 / 9.021 | 5.334 / 8.917 | 9.5e-07 |
| MatMulNBitsBias | 1 | 3.208 / 3.604 | 3.229 / 3.583 | 2.4e-07 |
| Projection | 2 | 10.917 / 10.750 | 10.958 / 10.791 | 1.2e-07 |
| SiblingProjectionMerge | 4 | 9.146 / 8.667 | 9.208 / 8.688 | 1.9e-06 |
| MatMul+Bias | 1 | 3.458 / 3.792 | 3.500 / 3.833 | 0 |
| MatMul+Bias+Relu | 1 | 3.479 / 4.417 | 3.417 / 4.354 | 0 |
| PairwiseSquaredDistance | 1 | 1.583 / 3.916 | 1.396 / 3.479 | 8.9e-16 |
| ResidualRmsBias | 1 | 1.625 / 2.646 | 1.375 / 2.271 | 2.4e-07 |
| ResidualLayer1 | 1 | 1.688 / 2.021 | 1.938 / 2.312 | 2.4e-07 |
| ResidualLayer2 | 2 | 2.249 / 2.875 | 2.521 / 3.229 | 0 |
| ResidualLayer3 | 3 | 2.521 / 3.105 | 2.500 / 3.062 | 4.8e-07 |
| ResidualLayer4 | 4 | 3.501 / 4.354 | 3.521 / 4.354 | 0 |
| ChannelTanhGelu | 1 | 1.812 / 2.167 | 1.833 / 2.167 | 2.4e-07 |
| GuardedSwish | 1 | 1.500 / 2.625 | 1.708 / 2.979 | 6e-08 |
| EpilogueTanh | 1 | 6.021 / 7.146 | 5.833 / 7.042 | 4.2e-07 |
| EpilogueSwish | 1 | 6.167 / 7.396 | 5.833 / 7.084 | 4.9e-07 |
| SwiGluNoDown | 1 | 12.604 / 11.812 | 12.688 / 12.167 | 6.6e-07 |

Packed SwiGLU with and without down projection, Projection and
SiblingProjectionMerge were slower active in both orders at these
specific shapes. The latter two are explicitly enabled for the sweep.
Compare the packed path against the surviving sibling kernel before
changing defaults. These short fixtures establish neither model-level
throughput nor universal shape thresholds.

#### Q8 projection strips and Split metadata (#6928 P5)

On AArch64, a single-row FP32 Q8_0 strip may use the existing four-column
NEON path if K is block aligned, four decoded columns fit and at least
four columns remain at entry. Each vector lane computes one output. This
keeps the original sequential K reduction and separate multiply and add.
Substituting the standalone SDOT path would change the reduction. The
strip reuses the existing stack tile. Bias and partial tails keep their
own bounds. The test checks the NEON call counter at K=256 and 1024,
fallback at 1056, and seven-column strips against single columns with
strided output and optional bias.

The two opt-in projection passes materialize a Split after merging.
Split now borrows validated dense aligned Host INT64 parameters, snapshots
up to four sizes inline and checks each output shape without allocating a
copy on success. It still copies split *data* to distinct outputs. Other
parameter layouts keep the dense conversion. Overflow in the size sum
fails before publication. A test overwrites the size vector with output
zero, then rebinds a strided INT32 vector on the same kernel.

```sh
ORT_DYLIB_PATH=/nonexistent/nxrt-no-ort cargo test --locked -p nxrt-ep-cpu --lib -- \
    kernels::split:: kernels::slice:: kernels::block_quantized_matmul:: kernels::block_quantized_fused::
```

On the same arm64 host, use the preceding CPU protocol with 2001 calls
per arm. Compare A (the #7098 release binary) to B (2ced12166 with the
strip change only), then B to C (also change Split and Slice). Both
comparisons use the default native task width. Finally set
`NXRT_CPU_TASK_THREADS=1` and compare A to C. Rayon and BLAS settings
alone do not limit the native task runtime. Run each pair in both orders.
The 29 plans and both arms' digests for all 44 outputs agreed across
these six sweeps. Kernel tests passed 127 with one throughput test ignored.

Each triple is earlier active / later active / later disabled, in µs.
The disabled SwiGLU paths keep the sibling packed projection. The two
projection passes are explicitly enabled for their own cases.

| Comparison | Case | Forward | Reverse |
|---|---|---:|---:|
| A → B | SwiGLU | 28.458 / 18.437 / 18.625 | 20.625 / 15.500 / 18.541 |
| A → B | No down | 12.813 / 9.479 / 12.021 | 12.854 / 9.313 / 11.792 |
| B → C | SwiGLU | 15.062 / 15.042 / 18.292 | 14.979 / 15.020 / 18.084 |
| B → C | No down | 9.000 / 9.188 / 11.667 | 9.062 / 9.125 / 11.729 |
| B → C | Projection | 10.938 / 10.750 / 10.708 | 10.833 / 10.812 / 10.771 |
| B → C | SiblingProjectionMerge | 9.062 / 9.104 / 8.771 | 9.188 / 9.104 / 8.792 |
| A → C, one worker | SwiGLU | 85.958 / 54.916 / 19.895 | 80.230 / 49.667 / 17.979 |
| A → C, one worker | No down | 53.729 / 34.687 / 12.479 | 50.770 / 33.125 / 11.854 |
| A → C, one worker | Projection | 10.834 / 10.479 / 10.416 | 9.354 / 9.292 / 9.250 |
| A → C, one worker | SiblingProjectionMerge | 9.125 / 9.000 / 8.709 | 7.875 / 7.958 / 7.604 |

Keep both merge passes opt-in. The smaller metadata path improves
Projection slightly here and has mixed results for SiblingProjectionMerge.
Neither justifies enabling the pass on these small matrices. The Q8
strip improves both active cases, but with a single native worker the
sibling control is still substantially faster. The two implementations
have different reduction orders. A future selection policy must respect
the numerical contract and distinguish source fusion from reloading an
already emitted call. These numbers do not justify changing a serialized
operator's arithmetic based on thread count.

#### Q8 source selection by worker budget (#6928 P5)

On AArch64 with NEON FP16 and dot product, the CPU source pass leaves
standard unit SwiGLU to the sibling pass for 1–7 static rows with 1–2
native workers or 1–2 rows with 3–4 workers. The gate, up and any
foldable down projection must all use direct Q8_0 banks with FP32
arithmetic, K and N at least 128, K divisible by 32 and N divisible by 8.
The input must end in K. An unknown or overflowing row product keeps the
previous decision. Planning reads the native budget without starting the
pool. The policy is a heuristic derived from square fixtures. Wider pools
gave mixed results and the eight-row path benefited from the long kernel.

The new active plan runs BlockQuantizedMultiMatMul, standard SwiGLU and
the optional down projection. Disabling Sibling leaves two projections
in place of the first call. Outside the preference region, disabling the
long fusion exposes the sibling control. Reloading an emitted
BlockQuantizedSwiGLU always retains its original reduction order.
Different source plans can differ in FP32 rounding.

Build A at f371cc652 and B with the new policy using
`cargo build --locked --release -p nxrt-bench --no-default-features --features fusion-ablation --bin nxrt-bench`.
Save each executable separately. In a Python environment with ONNX and
NumPy run

```sh
export ORT_DYLIB_PATH=/nonexistent/nxrt-no-ort VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tq run python scripts/check_cpu_ablation.py --q8-selection \
  --baseline-bench "$A" --bench "$B" --runs 1001
```

The ordinary ARM registry sweep sets eight native workers for the two
long SwiGLU fixtures and reports this override. Use the separate sweep
above for explicit worker budgets.

On the M5 Ultra macOS VM, each case ran in ABBABAAB order, 15 warmups
and 1,001 runs per process. Values below are the median of four process
medians per active build in microseconds. Each cell shows A → B.

| Width | Rows | Workers | With down | Without down | Selected in B |
| ---: | ---: | ---: | ---: | ---: | --- |
| 96 | 1 | 1 | 10.92 → 10.58 | 8.42 → 7.38 | long |
| 128 | 1 | 1 | 15.33 → 8.60 | 11.31 → 5.35 | sibling |
| 256 | 1 | 1 | 46.38 → 16.88 | 32.56 → 11.54 | sibling |
| 512 | 1 | 1 | 174.06 → 53.02 | 116.56 → 38.40 | sibling |
| 256 | 2 | 1 | 135.42 → 29.54 | 88.06 → 19.21 | sibling |
| 256 | 1 | 2 | 35.92 → 20.21 | 22.02 → 10.65 | sibling |
| 256 | 7 | 2 | 212.48 → 70.38 | 128.69 → 37.27 | sibling |
| 256 | 8 | 2 | 55.88 → 53.38 | 40.33 → 39.02 | long |
| 256 | 2 | 4 | 58.08 → 20.83 | 44.77 → 15.75 | sibling |
| 128 | 4 | 4 | 21.54 → 18.71 | 14.10 → 14.79 | long |
| 256 | 1 | 8 | 17.92 → 17.83 | 12.06 → 11.69 | long |

All 14 changed cases matched the previous disabled output digest.
The eight unchanged cases preserved both plans and both digests.
Exact rule counters, independent ONNX reference checks (maximum absolute
error 1.20e-6 or less) and active reload passed across all 22 cases.
The ordinary 29-case sweep also passed. These are projection timings.
Application latency and other CPUs require separate measurements.

#### MLX public recompilation and private reload (#6928 P3–P5)

The [MLX sweep](../../scripts/check_mlx_ablation.py) derives the public
operator sequence from each authored model. It checks that sequence and
the entire ordered plugin partition in each arm. A regional capture must
fall back to packed matvec when capture is disabled. Disabling LUT4 must
restore the decoder chain. Empty LUT4 can still lower to Lookup4MatMul
but cannot report a dispatch. An unsupported grouped control has no
execution plan and receives no timing.

For every enabled graph, `--verify-reload` serializes the public model,
drops the original session and requires a
fresh compilation to reproduce the partition, target rule counts and
output bytes. MLX compiler selectors may run again. This check proves
public recompilation only.

The separate `--strict-session` step checks that all five named tests
exist before running them. It directly loads independently authored
private packed and QDQ calls without weight producers, exercises padded
LUT4 in both orientations with three rounding modes, rejects malformed
private contracts, checks extra affine rounding and retries live grouped IDs
after rejecting negative and out-of-bank routes. The strict tests
and the source sweep exercise distinct graphs. Neither proves persistence
of an opaque Metal executable.

Build the release bench with `fusion-ablation`, the release MLX plugin
with the same feature and the `nxrt-ep-mlx` strict_session integration
test with `cargo test --locked -p nxrt-ep-mlx --test strict_session --no-run`.
Use the emitted test binary as `STRICT` and the release directory as `B`.

```sh
export ORT_DYLIB_PATH=/nonexistent/nxrt-no-ort VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tq run python scripts/check_mlx_ablation.py --bench "$B/nxrt-bench" \
  --library "$B/libnxrt_ep_mlx.dylib" --strict-session "$STRICT" --runs 51
```

On macOS arm64 M5 Ultra, the release bench from #7106 and release
plugin from 164320249 ran 375 distinct cases under the shared queue.
All 343 comparable cases had zero maximum absolute error against the
independent reference in both arms, exact plans and byte-identical
public recompilation results. All 29 refused grouped controls and three
empty cases passed the enabled reference check only. The four strict
tests also passed separately and exported 356 distinct weight fixtures.

Five warmups preceded 51 samples per case. Each time below is the median
of case medians in microseconds. The final column counts cases where the
active median was lower than the disabled median.

| MLX rule | Pairs | Active | Disabled | Faster |
| --- | ---: | ---: | ---: | ---: |
| Regional | 1 | 829.79 | 893.62 | 1 |
| PackedMatMul | 58 | 802.58 | 803.15 | 38 |
| PackedConv | 29 | 815.17 | 870.37 | 22 |
| PackedGather | 29 | 742.62 | 795.25 | 27 |
| Qdq | 220 | 636.62 | 691.48 | 199 |
| Lut4 | 6 | 660.67 | 1449.04 | 6 |

This single-build comparison measures rule ablation. The 50 cases with
no observed improvement need repeated measurements before changing
selection. These data cannot establish cross-build regression bounds.

#### Repeatability of rule ablation (#6928 P5)

The CPU, Drift, Drift spatial and MLX Python gates accept
`--runs 100 --repeat 5` for single-build timing. Each repeat starts a
fresh bench process on identical feeds. The bench alternates which arm
runs first on each iteration, so even counts balance order. A process
reports each arm's median. The scripts retain those pairs and take the
median of the active/disabled ratios. Below one favors the active rule.
Do not divide medians from independently sorted arms. Each arm must
reproduce its own qualified output digests across processes and each
case must keep the same plans and counters. Cross-build mode retains
its own ordering. Use separate invocations for these two questions.

On the M5 Ultra macOS VM, repeat the 50 MLX cases from the preceding
sweep where active time was at least disabled time. Append one
`--case LABEL` per selected case to the strict command above, replacing
`--runs 51` with `--runs 100 --repeat 5`. For example, select labels from
a saved JSONL sweep with

```sh
jq -r 'select(has("default_ms") and .default_ms >= .disabled_ms) | .case' sweep.jsonl
```

Of the 50, 27 improved in all five processes and 46 had a median ratio
below one. PackedGemm iq1_s, PackedMatMul iq3_xxs and PackedMatMul q8_k
had median ratios 1.011, 1.010 and 1.007 with mixed signs. Only
`qdq_grouped` was slower in all five (ratios 1.065, 1.030, 1.043,
1.050 and 1.069). Both arms recorded 100 prebind hits per process.
This is a selected subset of one sweep. A single slow observation
does not establish a regression or justify changing dispatch.

To isolate routing geometry, run with the release bench and plugin,
omitting the bank exporter. The following sweep uses runtime INT8 codes,
scalar scale 1/32, FP32 X, K=256, N=128 and expert ID
`(row + selection) % experts`.

```sh
tq run python scripts/check_mlx_ablation.py --bench "$B/nxrt-bench" \
  --library "$B/libnxrt_ep_mlx.dylib" --grouped-sweep --runs 100 --repeat 5
```

With two experts and two selections, M=1, 2, 4, 8, 15, 16 and 32
gave median active/disabled ratios of 1.052, 1.062, 1.055, 1.064,
1.046, 1.059 and 1.093 respectively. One row and one selection gave
1.068. With eight experts and two selections, M=2, 8 and 32 gave
1.020, 1.004 and 1.056. All 55 process pairs matched the ONNX reference
exactly and passed public replay. 53 were slower with the tiled kernel.

This N-contiguous layout goes through the grouped tiled selector.
It validates live IDs, groups rows by expert and creates route, expert
and offset arrays. The slowdown also occurs at eight rows per expert
with a full tile. The sweep does not isolate metadata construction,
launch overhead or arithmetic, and does not cover persistent banks.
Do not extrapolate to larger banks or bypass route validation.

The CPU and Drift scripts also ran with `--runs 10 --repeat 2` using a
release bench built with `ablate-drift` at 2ac0c14ed. The 29 CPU cases
and four Drift spatial cases passed. The default Metal archive run of
the Drift main suite failed after TensorScatterPair-linear printed its
successful rewrite replay. The process exited with SIGBUS while
`BinaryArchiveEntry` released a Metal archive. The gate rejected that
process. With `NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=0`, the full 64-model
matrix passed (64 rewrite, 56 compiler and 56 plugin checks, maximum
absolute difference 9.54e-7). These short runs validate the harness.
The following archive change addresses this failure.

#### Ordered replay ports (#6928 P3–P5)

The [reload contract](EP_GRAPH_PREPARATION.md#comparing-plans) now
checks the live edges of the exported session graph. Exercise it with
the CPU matrix and four Drift suites on macOS arm64. Build the debug
bench with `ablate-drift`, the Drift plugin with `fusion-ablation`
and the Metal backend from the pinned checkout as described below.
Set `NXRT_ML_DRIFT_BACKEND_LIBRARY` to that build. An earlier local
library predating #7115 crashed in Metal archive teardown in three
processes and is excluded from the results.

```sh
python3 scripts/check_cpu_ablation.py --bench target/debug/nxrt-bench
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR="$(mktemp -d)"
for suite in '' --region-calls --immutable-calls --terminal-math; do
  tq run python3 scripts/check_drift_ablation.py $suite \
    --bench target/debug/nxrt-bench --library "$PWD/target/debug/libnxrt_ep_drift.dylib" || exit 1
done
```

| Debug suite | Verified pairs | Active graph reloads | Byte-identical replay outputs |
| --- | ---: | ---: | ---: |
| CPU | 29 | 29 | 44 |
| Drift standard | 176 | 64 | 103 |
| Drift region | 7 | 7 | 7 |
| Drift immutable | 5 | 5 | 5 |
| Drift terminal math | 2 | 2 | 30 |

All children exited cleanly with the rebuilt backend. The 56 compiler
and 56 plugin controls in the standard suite verify numerical behavior
and selection only. No latency samples were collected.

#### Drift Metal context retention (#6928 P5, P7–P8)

Repeat the four Drift commands above with `--context-memory` and a
fresh cache directory per sweep. Build the Metal backend from this
revision. Keep this flag out of timing runs. The script sets
`NXRT_DRIFT_METAL_CONTEXT_MEMORY` only on diagnostic children.

At successful compilation the independent inference context reports
its intermediate and constant sizes. In pinned ML Drift a575efa02,
`MemoryManager::GetIntermediateTensorsSize` sums the shared buffer and
texture pools after lifetime reuse. `InferenceContext::GetConstantTensorsSize`
adds task constant arguments to constant tensor sizes. These are logical
capacities. They exclude external ports, separate staging pools, pipeline
caches, driver overhead and allocations outside the context. A zero
does not establish that the operation needs no memory.

The [driver](../../scripts/check_drift_ablation.py) reads context events
and benchmark records from one pipe. It snapshots live contexts at the
first result, then attributes only new contexts at the control result.
The active set must remain unchanged. Reload requires disjoint contexts
and identical totals. Every context must retire after its last use.
The retirement event follows destruction of the inference context and
does not establish when the driver releases physical pages.

Two queued debug sweeps on macOS arm64 with the same fixtures as the
ordered replay check agreed for every arm of all 190 comparisons. The
78 independent reloads matched active context counts and both sizes.
Each cell gives counts with lower / equal / higher active bytes.

| Exact control | Pairs | Intermediate pool | Constants |
| --- | ---: | ---: | ---: |
| Source rewrite | 71 | 38 / 26 / 7 | 10 / 55 / 6 |
| Compiler | 63 | 32 / 25 / 6 | 4 / 59 / 0 |
| Plugin | 56 | 32 / 16 / 8 | 4 / 52 / 0 |

For TensorScatterPair-linear, source fusion retained 530,464 intermediate
bytes across one context versus 536,576 across two. Both physical controls
kept one context and compared 530,464 against 402,432 bytes. DenseSwiGLU-reverse
compared 34,304 against 2,164,224 for the rewrite, 2,163,200 for the compiler
and 17,920 for the plugin. Keep these distinct controls separate when
deciding which dispatches to retain. These first-call snapshots establish
neither application lifetime peaks nor latency savings.

#### Drift terminal scatter layouts (#6928 P3–P7)

An exclusive FP32 cache input and its terminal result can use the
writer's flat buffer layout at both boundaries. This avoids materializing
cache reshapes around the shader. Keep the ONNX shapes intact. Check
both sides independently, including single-use past, no result reader,
equal static rank-four geometry, four-lane alignment and bounded indexing.
Reject initializer pasts and graphs with subgraphs on this path. Recheck
the typed pair on the live graph. Use the same bindings for standard
writers and combined or separate dispatches after private replay.
Alias admission still needs its own live proof. This optimization
does not convert the out-of-place kernel into a row-only update.

Build A at 33927e509 and B with the layout change. For each build run
`cargo build --locked --release -p nxrt-bench --bin nxrt-bench --features ablate-drift`
and `cargo build --locked --release -p nxrt-ep-drift --features fusion-ablation`.
Copy the two release files to target/flat-A or target/flat-B. Use the
same #7129 Metal backend for both via `NXRT_ML_DRIFT_BACKEND_LIBRARY`.
Run from B with the Python dependencies for the source matrix.

```sh
for legs in "Am Bm A1 B1 B2 A2" "B3 A3 A4 B4"; do
  export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR="$(mktemp -d)"
  tq run bash -c '
    set -e
    for leg in $1; do
      dir="$PWD/target/flat-${leg:0:1}"
      case "$leg" in
        *m) opts=(--context-memory) ;;
        *[12]) opts=(--runs 101 --repeat 2) ;;
        *) opts=(--runs 151 --repeat 2) ;;
      esac
      python3 scripts/check_drift_ablation.py --scatter-only --bench "$dir/nxrt-bench" \
        --library "$dir/libnxrt_ep_drift.dylib" "${opts[@]}" >"scatter-$leg.jsonl"
    done' _ "$legs"
done
```

macOS 27.2, Apple M5 Ultra (Virtual), Rust 1.100.1. Each timed row used
five warmups and alternating run order. Across 336 fresh processes both
output hashes agreed between arms and builds for every case. The ONNX
reference error was zero. No warm kernel cache misses, rebinds, evictions
or entry count changes occurred. Each pair below is A / B, taking the
median of eight process medians per build. Startup sums provider, session
and first run for the active arm, which runs first.

| Fixture | Control | Active µs | Disabled µs | Active startup ms |
| --- | --- | ---: | ---: | ---: |
| ScatterElementsPair-shared | rewrite | 439.42 / 378.79 | 741.12 / 733.54 | 65.13 / 63.71 |
| ScatterElementsPair-shared | compiler | 436.50 / 376.77 | 435.44 / 386.27 | 64.23 / 63.07 |
| ScatterElementsPair-shared | plugin | 450.19 / 384.73 | 454.35 / 389.27 | 68.16 / 65.66 |
| ScatterElementsPair-separate | rewrite | 431.31 / 378.94 | 730.67 / 737.38 | 65.15 / 62.77 |
| ScatterElementsPair-separate | compiler | 432.48 / 378.73 | 433.92 / 386.90 | 64.46 / 61.75 |
| ScatterElementsPair-separate | plugin | 441.94 / 388.17 | 448.77 / 393.81 | 68.81 / 65.36 |
| ScatterElementsPair-half | rewrite | 390.17 / 386.94 | 1441.60 / 1423.77 | 63.61 / 62.82 |
| ScatterElementsPair-half | compiler | 391.60 / 386.67 | 397.13 / 395.58 | 61.44 / 62.31 |
| ScatterElementsPair-half | plugin | 394.35 / 390.52 | 402.90 / 399.23 | 66.30 / 66.95 |
| TensorScatterPair-zero | rewrite | 431.90 / 377.56 | 783.29 / 723.25 | 67.44 / 64.08 |
| TensorScatterPair-zero | compiler | 429.98 / 377.98 | 432.08 / 383.23 | 64.73 / 62.72 |
| TensorScatterPair-zero | plugin | 429.77 / 375.48 | 437.27 / 378.83 | 69.06 / 65.82 |
| TensorScatterPair-linear | rewrite | 436.04 / 407.96 | 800.42 / 772.00 | 65.76 / 65.58 |
| TensorScatterPair-linear | compiler | 440.81 / 389.54 | 444.33 / 396.54 | 65.75 / 64.58 |
| TensorScatterPair-linear | plugin | 441.33 / 391.17 | 443.02 / 398.75 | 67.87 / 68.03 |
| TensorScatterPair-circular | rewrite | 435.83 / 384.56 | 792.75 / 745.75 | 64.61 / 64.70 |
| TensorScatterPair-circular | compiler | 437.85 / 389.62 | 443.81 / 401.04 | 65.20 / 63.41 |
| TensorScatterPair-circular | plugin | 443.81 / 390.79 | 448.96 / 400.85 | 67.74 / 66.04 |
| TensorScatterPair-half | rewrite | 392.35 / 388.88 | 1439.79 / 1435.60 | 62.87 / 64.80 |
| TensorScatterPair-half | compiler | 391.44 / 402.60 | 402.48 / 408.19 | 63.26 / 64.45 |
| TensorScatterPair-half | plugin | 404.65 / 394.27 | 413.88 / 407.15 | 69.59 / 67.35 |

Keep the layout for FP32. All 15 pooled active medians improved by
6.4–14.5%. The shared ScatterElements rewrite lost 3.2% in the reverse
sweep alone and its disabled arm lost 17.2% there. The separate-index
rewrite control lost 0.9% pooled. FP16 kept its prior layout and active
changes ranged from 2.6% faster to 2.9% slower. These data support the
layout change, not a universal benefit from pairing writers.

At the observed medians the linear plugin and circular rewrite need
about four and two calls respectively to offset extra startup. The other
FP32 rows had no positive startup gap. These are rough estimates under
a shared archive, not cold application guarantees.

In separate release diagnostics, active intermediate pool capacity
dropped from 526,368 to 3,088 bytes for FP32 ScatterElements, and from
530,432–530,464 to 9,216 for FP32 TensorScatter. External buffers and
staging are excluded. Both physical controls now have identical pool
sizes to the active arm. The full 190-pair B matrix and 78 independent
reloads passed. Eleven pairs retained larger intermediate pools than
their controls, down from 21 before the change.

#### Drift state feedback (#6928 P5, P7–P8)

Use the release bench built with ablate-drift from this revision for
every leg. Keep the preceding Metal backend and plugin builds A and B
(B at 9af5783c6). Only the plugin route changes builds. The linked
rewrite and compiler routes provide coverage only. Run on an idle host
under the shared timing queue.

```sh
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=$(mktemp -d)
for leg in A1 B1 B2 A2; do
  python3 scripts/check_drift_ablation.py --scatter-only --feedback-steps 16 \
    --runs 15 --repeat 2 --bench target/release/nxrt-bench \
    --library "$PWD/target/flat-${leg%?}/libnxrt_ep_drift.dylib" > "feedback-$leg.jsonl"
done
export NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=$(mktemp -d)
python3 scripts/check_drift_ablation.py --scatter-only --feedback-steps 16 \
  --context-memory --bench target/release/nxrt-bench \
  --library "$PWD/target/flat-B/libnxrt_ep_drift.dylib"
```

Each sequence starts from the seed. Feed both actual cache outputs
into the next call. Compare every frame byte for byte against independent
NumPy writes, including revisits, negative indices and circular wrap.
The ONNX reference and output hashes cover the first frame. All 21
routes passed, including seven fresh rewrite reloads in the separate
diagnostic. Final Metal context counts and reported intermediate and
constant bytes matched the single-call B snapshots on every route.
This does not measure peak memory or prove in-place updates.

Apple M5 Ultra (Virtual), macOS 27.2, Rust 1.100.1. Each cell shows
A → B in ms, four processes per build per plugin fixture. Startup sums
active provider setup, session construction and first call. Steady
columns report the median of process medians after five warmup sequences
and 15 alternating-order samples per arm. Sum only the 16 session run
durations. Binding, output disposal and comparisons between calls are
outside the timer but can affect cache state.

| Pair | Startup | Active | Exact disabled |
|---|---:|---:|---:|
| ScatterElements shared | 77.029 → 70.948 | 7.296 → 6.940 | 7.318 → 6.999 |
| ScatterElements separate | 74.242 → 70.726 | 7.562 → 7.110 | 7.562 → 7.261 |
| ScatterElements half | 70.763 → 70.342 | 6.645 → 7.125 | 6.908 → 7.187 |
| TensorScatter zero | 73.020 → 70.871 | 7.309 → 6.601 | 7.450 → 6.673 |
| TensorScatter linear | 73.307 → 68.766 | 7.605 → 6.550 | 7.637 → 6.649 |
| TensorScatter circular | 74.562 → 68.632 | 7.581 → 6.559 | 7.726 → 6.760 |
| TensorScatter half | 73.315 → 68.290 | 7.300 → 6.683 | 7.378 → 6.895 |

Every timed plugin arm recorded 240 prebind hits per process. Across
all 84 route records, entry counts stayed fixed with no misses, rebinds
or evictions. Six active medians fell. ScatterElements half rose 7.2%
with leg medians 6.68, 7.70, 6.53 and 6.62 ms. This FP16 case lies
outside the FP32 layout change. Both directions occurred within the
same sweep and disabled times also shifted. Repeat before attributing
a regression or speedup to a rule. Full-model decode remains unmeasured
by these fixtures.

#### Drift Metal archive lifetime (#6928 P7–P8)

The default-cache failure in the preceding sweep occurred after the
TensorScatterPair-linear rewrite had reproduced both outputs. macOS
reported SIGBUS in Objective-C release while Metal deallocated binary
archive containers from the static registry destructor. The stack
locates the failure but does not identify the exact driver object.

Changing destructor order alone failed 12 routes. Isolating each
snapshot in a separate descriptor fixed the SplitGLU reproducer but
still failed nine TensorScatter routes. Bisection isolated one snapshot
from a DenseSwiGLU compilation. Querying it during a linear scatter run
gave zero hits, seven misses and a crash on release. This reproducer
rules out treating a successful output or an archive miss as proof
that teardown is safe.

Version 2 records a bounded list of pipeline keys after the serialized
Metal payload. Each key covers source, function, ordered macro pairs
and indirect mode. Only the matching snapshots are submitted to Metal,
one per descriptor. A key never authorizes execution. Metal still has
to return a pipeline for the real descriptor with
`MTLPipelineOptionFailOnBinaryArchiveMiss`. No match takes ordinary
compilation. Snapshot and writer references are released inside the
teardown autorelease pool. The per-device process writer still spans
sequential graphs and retains its original checkpoint budget.

The index and payload publish as a single atomic file. The last 16 bytes
hold a little-endian 64-bit count and `NXRTIDX2`, preceded by that many
64-bit keys (at most 4096). Missing and oversized indexes are rejected.
Staging must preserve all bytes. Existing v1 files are ignored for lookup
and still count toward directory pruning. The bridge ABI is unchanged.
Drivers that reject the indexed file fall back to compilation. Reuse on
other OS and GPU versions still requires device validation.

Build the backend with `crates/nxrt-ep-drift/native/build-backend.sh`
at the pinned ML Drift checkout. Set `NXRT_ML_DRIFT_BACKEND_LIBRARY`
to the resulting library. Under the default queue run

```sh
tq run python3 .github/scripts/check_drift_metal_archive.py "$DRIFT_TEST_BINARY"
tq run python scripts/check_drift_ablation.py --bench "$B/nxrt-bench" \
  --library "$B/libnxrt_ep_drift.dylib" --runs 10 --repeat 2
```

The Metal CI gate checks child exit status, one archive open and close,
matching final counters, cold publication, extensions, full-slot reuse
and rotation. On macOS arm64 the warm full-slot run had 31 hits and
zero misses. Three warm TensorScatterPair processes each had 12 hits
and zero misses. A separate replay of the original linear fixture
used 12 processes in a fresh directory (6 cold misses, 66 subsequent
hits) and 80 with default placement. All 92
exited cleanly with both replayed outputs and balanced open/close logs.

The default-cache sweep passed all 176 routes (64 rewrite, 56 compiler,
56 plugin), each in two processes. For both the active and disabled
arms all 176 output digests matched the cache-off sweep. Maximum
absolute error was 9.54e-7. The lock probe acquired the lock in all
six staging samples. The Engine state_kv_pages test
`replica::dispatch::probe::prepared::metal_pipeline_distribution`
verified four cold misses, four package replay hits with zero misses,
and four misses on an incompatible target. Its placement check inspects
the compiled whole region because the public graph retains source nodes.
These results cover correctness and process lifetime on the tested
device. They do not establish a timing improvement.

#### MLX grouped byte QDQ dispatch (#6928 P5)

The shared MLX weight selector can now choose `mlx_qdq_grouped_n`.
Each thread computes one output column in FP32, uses the validated live
expert ID and reuses the same weight reader for dequantization, including
scale and zero-point indexing. This avoids grouping rows on the host and
creating three Metal inputs for the route map, expert list and offsets.
The private ONNX call and its serialized attributes are unchanged.

Only weight-only INT8 or UINT8, row-major X, N-contiguous W, N at least
32 and K at most 256 qualify. The selector caps routes at 1024 and
logical weight reads at 32 MiB (routes × K × N bytes). This is a bound
on shader work, not a measurement of DRAM traffic. Device-only TopK
proofs, packed formats and FP8 retain their existing admission rules.

The grouped sweep above now includes M=33, 64, 128, 256, 512, 1024
and 2048 with two selections and two experts. On the same macOS arm64
host, exploratory direct-only and tiled-only builds gave the following
medians of five active/disabled ratios (100 runs per arm). These were
separate sweeps. Ratios below one favor the fused reader.

| Routes | Direct | Tiled |
| ---: | ---: | ---: |
| 66 | 0.986 | 1.081 |
| 256 | 0.987 | 1.103 |
| 512 | 1.000 | 1.079 |
| 1024 | 1.028 | 1.065 |
| 2048 | 1.069 | 1.020 |
| 4096 | 1.142 | 0.985 |

With final selection, two sweeps each ran 18 shapes in five processes
per shape and 100 runs per arm. All 180 pairs passed exact ONNX reference
parity and public recompilation. Both arms matched the corresponding
output digests from the tiled baseline across all shapes. On the
original 11 shapes, 41/55 and 44/55 pairs favored fusion. The medians
of the 11 per-shape ratios were 0.983 and 0.973. Pooling ten ratios per
shape, all 11 medians were below one (0.965–0.991). Individual processes
varied substantially, including a first-sweep median of 1.003 at M=16.
The expanded sweep still showed costs relative to disabling the rule
at 1024 and 2048 routes (pooled ratios 1.025 and 1.022). At 4096 the
ratio was 0.989. This does not measure whole-model throughput.

All nine ignored strict Metal tests passed, including INT8 and UINT8
private reload, negative and out-of-range ID refusal and same-session
retry with duplicate IDs. The full source gate again passed 343 paired
cases with exact parity and public replay, 29 unsupported controls and
three empty cases. Only the paired cases establish comparative parity.

### MLX active replay after control refusal (#6928 P4 P5)

Run the [MLX public and private suite](#mlx-public-recompilation-and-private-reload-6928-p3p5)
with `--runs 11`. The release run on Apple Silicon covered 375 enabled
public graphs. Each fresh session reproduced the ordered plan, target
statistics and exact output bytes. All enabled outputs matched their
independent references. The five separate private Metal tests also passed.

| Control outcome | Cases | What the gate requires |
| --- | ---: | --- |
| Changed execution | 343 | Exact agreement in both arms before timing |
| Grouped bank declined | 29 | Refusal at DequantizePacked without expanding the bank |
| Empty output | 3 | Zero dispatches and exact references for both arms |

For the last two rows, the script requires an enabled reload record,
no timing fields and a failing CLI exit for the explicit request.
The CPU registry smoke checks the same behavior for an unmatched rule
on a Swish graph. A successful public reload establishes reproducibility
of compilation. Only the first row supplies timing pairs, and this run
does not measure model throughput or compare revisions.
