# EP-owned graph preparation

## Goal

A provider should be able to compile a single modern operator representation without requiring any other provider to accept its rewrites. The runtime loads and validates the graph, provides type and shape facts, coordinates placement and transfers, and manages execution, control flow, state and resources. Preserve ingress obligations such as lowering eligible Microsoft-domain nodes and restoring EPContext. Keep the resulting source graph available to providers that want it.

The source graph is the contract for partitioning and diagnostics. A provider may match source patterns first, prepare a private graph, then match more patterns. A provider with no preparation policy receives the source form. An explicit caller request for strict conversion remains a separate contract. Disabling conversion must preserve authored versions, and disabling optimization must skip optional rewrites.

## P0 — Establish ownership

Document these boundaries here and in the crate instructions. Inventory session construction, provider queries, heterogeneous fallback, plugins, nested graphs, shape replay and export. Keep schema interpretation and version changes in ONNX tooling, reusable passes in compiler libraries and provider policy in the EP. Keep the EP API independent of concrete providers.

## P1 — Canonicalize by schema

Expose independently usable, idempotent passes for optional inputs, optional outputs and static attribute defaults. Resolve the actual operator revision using the domain import and node-local override. Represent omitted optional slots as None, including trailing slots. Preserve positional holes, variadic lengths, captures and actual zero-length tensors. Never fabricate a required argument. Preserve unknown domains, function references, explicit values, dynamic defaults, and attributes whose absence has meaning. Test omitted, empty and explicit forms against one another.

## P2 — Share the pipeline and track origins

Allow providers to compose conversion, normalization, inference, bounded constant folding, dead code elimination and fusion. Keep domain targets independent (standard 29, ML 5). A target import resolves each operator to its own schema revision. Convert IR features separately from operator versions. Never upgrade by editing a version number alone. Support source matching before preparation. Keep optional rewrites such as axis resolution, constant normalization, commutative ordering, identity or cast elimination and function inlining conditional on semantic proof.

Track source node sets and boundary values through decomposition, helpers, folding and fusion. Use scope-local identities. Return claims in source coordinates. Reject partial decompositions and changed boundary contracts. Declined or failed speculative work cannot leak changes to another provider. Preserve weight backing and avoid graph copies during execution.

## P3 — Migrate CPU first

Use an explicit provider policy and the shared tools. Verify legacy Softmax, OneHot negative indices, reductions, Clip, Split, DFT, mixed types, string Equal, dynamic shapes and fusion parity. Retain a source path where conversion cannot preserve behavior or loses provider support. Keep strict, disabled and EPContext paths distinct.

## P4 — Migrate other providers

Exercise CUDA, Drift and other first-party providers with explicit choices. Keep unmodified third-party plugins on the source form. Match before lowering when the provider needs the original topology. Ensure a composite provider cannot impose a fallback's changes on its own claims. Test competing providers, control-flow captures, whole-graph claims and EPContext serialization.

## P5 — Remove default global rewrites

Remove session-owned automatic upgrades and global fusion. Keep public optimization settings as constraints on opted-in pipelines. Preserve required ingestion, structural validation, metadata inference, execution and explicit export contracts. Verify a no-op provider observes source imports, optional slots and attributes. Check that failed claims and retries see the same source.

## P6 — Retire duplication and verify

Remove obsolete checks and legacy paths only where every supported entry point has equivalent coverage, including eager calls and disabled conversion. Review the final dependency graph and documentation. Run focused tests at each stage, then native suites with ORT unavailable, formatting, lint and platform checks. Compare preparation time, execution, memory and fusion coverage against the source path. Serialize local performance runs through the default tq queue. Report skipped hardware checks separately. Record reviewed merges and remaining limitations here.

## Provider API

Use `onnx_std::pipeline::GraphPipeline` on a validated graph in its owning
scope. The source stays borrowed until a stage needs a private copy. Select
versions per domain and apply canonicalization only where the consuming
compiler accepts padded signatures. A provider can inspect the current graph
between stages and stop on any error.

```rust
let converter = onnx_std::VersionConverter::for_runtime();
let ready = onnx_std::pipeline::GraphPipeline::new(source)
    .convert(&converter, onnx_std::OpsetDomain::Standard, 29)?
    .canonicalize(onnx_std::canonical::Canonicalization::ALL)
    .infer_shapes()?
    .finish()?;
let source_region = ready.claim(&matched_node_ids)?;
```

An explicit `fuse` consumes a closed replacement. Each new node projects to
the union of its original nodes. A general `pass` accepts an IR optimization
pass and context, including constant folding. Such a pass can arbitrarily
recycle arena IDs. Treat its scope as indivisible and use `claim_whole` on
the selected partition, even if it folded entirely to initializers.
A source claim is a set of source nodes and SSA input/output IDs. Providers
must still validate executable support and order ports according to the
source ABI. Inline subgraphs must be indexed before partition projection.

`upgrade_ir` supports inference graphs from IR 3 through 13. Crossing IR 4
removes immutable initializer declarations from formal inputs. Modern
overridable defaults remain inputs. This API operates on private in-memory
graphs. It does not rewrite serialized model metadata or training graphs.
