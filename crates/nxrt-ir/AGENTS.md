# nxrt-ir

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Keep graph storage, mutation invariants and generic pattern machinery here. Shared optimization opportunities, value numbering and rewrite policy belong in `nxrt-optimizer`.
- Prove KV operand shapes through shape-preserving FP32 bias broadcasts. Never elide the producer based on geometry.
- Expose proven input constraints and concrete successor geometry from the same KV plan used for dispatch. Keep the admitted graph paired with its plan until lowering.
- Own state schemas, plan-local version dependencies, structural proofs, binding checks and exact tensor decomposition. Keep provider and lifetime policy out.
- Typed graph input and output declarations shared by ingress and execution adapters. Keep port interpretation with the caller.
- Typed operands and fixed payload order for the private `SampleLogits` operator. Sampling policy and random number generation stay with the caller.
- Represent caller limits in `PassContext`. Folding-only always pins imports. Detect conflicting node-local opsets through `Graph::conflicting_opset`. Keep provider decisions outside the IR.
- Own the graph mutation and rewrite contracts used by preparation, including `OptimizationPass`, closed replacements and capture indexing. Arena IDs are local to a graph. Never infer rewrite provenance from equal numeric IDs.
- Core typed ONNX graph IR (`Graph`, `Node`, `Value`, symbolic shapes, strided layouts, device annotations), invariant-preserving graph mutations, and declarative pattern rewriter.
- Pure shape transforms and portable graph decompositions shared by providers, conversion tooling, and symbolic inference.

## Does not own
- Execution, EP kernels, file/protobuf I/O, or production workspace dependencies.
- Unbounded growth of unrelated operator business logic or source-format specifics (keep op contracts minimal, canonical, and never duplicated in `ep-api`).

## Dependency boundary
- Graph foundation; zero production workspace dependencies (`[dev-dependencies]` may use conformance crates). Must remain pure, fast to compile, and completely free of EP, session, loader, or GenAI concepts.

## [Fusion target](../../docs/architecture/FUSION.md)

Keep generic matching, use and capture analysis, boundary proofs and graph
mutation here. Put reusable ONNX fusion patterns and their rewrite decisions in
`nxrt-optimizer`. Keep rule catalogs and observers outside the IR.

## Typed lowering

Keep typed views in `operator` independent of the provider catalog. Define
concrete schemas in the owning crate. Body ports are positional and body IDs
are local. Keep layout facts portable and check block size arithmetic.

Use the owned form of `define_operator!` for ordered ONNX list attributes.
Keep table lengths, value ranges and device constraints in the owning
schema or kernel. Preserve Copy for existing fixed scalar descriptors.

Use `operator::Ports` for positional input and output groups. Preserve
holes in a counted prefix, read required groups atomically and finish
the list explicitly. Keep the meaning of counts and tensor roles local
to each schema.

Keep layout predicates on declared tensor metadata. Check the ports of
the supplied candidate, including outputs and present optional inputs.
Neither an alternative layout nor a physical allocation is implicit.

Use `Graph::try_replace_node_groups` for fallible batch installation.
Preserve arena reuse order, repeated input slots, nested bodies and
artifact ownership on rollback. Keep the journal local to the edit.
Do not clone unrelated graphs or initializer data for recovery.

For explicit row-major strides, prove each stored suffix product without
allocating a concrete shape. A leading symbol does not affect a stride.
Keep element count, bounds and empty-tensor policy separate.

For checked grouped replacement, disconnect all members before collecting orphan
values. Preserve the final member's arena slot for the replacement and
restore the previous allocation order if validation fails.

Keep GGML normalization and reduction input roles in wire order on the
operator kind. Use the same contract for lowering and provider registration.
