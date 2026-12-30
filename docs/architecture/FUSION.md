# Fusion target architecture

**Status — design target.** This document defines ownership and acceptance
criteria. It introduces no API or Cargo feature. For working commands and
current behavior, see [EP graph preparation](EP_GRAPH_PREPARATION.md#measuring-fusion-on-identical-graphs).

**Share the tools and the registration protocol. Keep each private rule
with its provider.** An execution provider (EP) chooses which transformations
to run, in what order and under which numerical and hardware constraints.
First-party EPs follow the same conventions. Third-party EPs can use any
compiler or decline all of these tools.

| Concern | Current implementation | Target |
| --- | --- | --- |
| Private rule identity | The test-only [optimizer catalog](../../crates/nxrt-optimizer/src/ablation.rs) includes concrete EP names and looks up passes by name | Each EP declares its rules next to their implementations |
| Shared math | Some EPs share recognition but repeat rewrites | One portable proof and rewrite for each equivalent standard expression |
| Compiler fusion | Some selections directly mutate per-pattern maps during compilation | Typed matches, explicit conflicts and validated plans before emission |
| Discovery | The benchmark can list compiled catalog entries without loading the provider | A diagnostics-enabled provider advertises its own rules and controls |
| Verification | The [inventory check](../../scripts/check_fusion_registry.py) scans source and exercises a CPU fixture | Validate local registrations, optional discovery and actual execution decisions |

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

- **CPU** can retire its duplicate rewrite once shared handling covers the
  admitted dtypes, versions and fallback paths.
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

## Registration and selection

Each first-party rule declares its stable local ID, human-readable name,
optional family, role and supported controls beside its implementation.
Qualify local IDs by provider namespace. A shared semantic family can span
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

## Drift compilation plan

Move decision making out of the long
[whole-graph compilation routine](../../crates/nxrt-ep-drift/src/drift/graph.rs)
one group of related patterns at a time. Keep the same validation rules
for region and whole-graph compilation.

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
3. Migrate Drift selection incrementally. Compare accepted and rejected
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
hold placement and numerical policy fixed, verify the final plan or compiler
selection, then compare outputs before timing. Report unverified or unsupported
arms without a speedup. Use the [shared queue and benchmark procedure](EP_GRAPH_PREPARATION.md#comparing-plans)
for local measurements. Scope claims to the hardware actually tested.
