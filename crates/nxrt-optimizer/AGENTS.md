# nxrt-optimizer

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Supply the original projection node to bias admission so providers can check arithmetic before redirecting the result. Keep provider-specific rounding decisions local.
- Require the provider to supply the target domain for nonstandard fusion outputs. Preserve standard operator identities where possible. Ingress must preserve accumulation, optional output slots and version constraints independently of optional fusion.
- Supply composable rule sets and typed match results. Keep diagnostics optional and preserve mandatory preparation under every selection.
- Verify broadcast targets from exact dataflow or static extents. Keep state writers and their index tensors explicit. Preserve private attention scales, rotary signs and normalization constants unless their values and use boundaries prove the standard replacement.
- Own read-only expression recognition shared with the Mobius authoring audit. Keep rewrite decisions, scope and scheduling separate from matching. Run compound fusions before sharing expressions that would change reader counts.
- Canonicalize closed FP32 linear projections with a channel Add into standard Gemm C. Respect the caller's opset limits and allow providers to defer MatMul bias to larger fusions. Keep low-precision intermediate rounding observable.
- Run caller-selected folding passes, preserve pinned versions and bound shape-driven repeats by node count. Callers supply shape inference so the optimizer stays independent of ONNX tooling.
- Expose reusable passes and their configuration. Keep the choice of portable fusions with the provider and the authorization of required ingress lowering with the caller.
- Device-independent graph-to-graph optimization passes over `nxrt-ir` (DCE, bounded constant folding, `com.microsoft` lowering for ingress and private candidates, structural rewrites).

For cooperating replacements, check producer and consumer ownership together.
An internalized edge must have exactly one reader and no external visibility.
Keep the arithmetic equivalence proof in the caller. Late extensions must
preserve the original selection identity and every live port.

For provider-owned schedules, keep liveness generic. Callers identify
required entries and enumerate the selected implementation's dependencies,
including hidden reads. Keep provider descriptors and capture policy local.

## Does not own
- EP-specific hardware fusions (those live inside each EP's claim/compile pass per Rule 2), execution, or source-format branching.

## Dependency boundary
- Graph compiler layer; depends downward only on `nxrt-ir` and `nxrt-tracer`.

## Fusion registration

Own portable rules and reusable registration, selection and observation tools.
A shared rule describes its own identity and family. Keep provider-private
identifiers, hardware predicates, ordering and dispatch with their provider.
Prefer one recognizer for standard ONNX rewrites and compound consumers.
Allow an EP to defer a rewrite when it would hide a larger match or change
rounding. Never infer a rule from a name suffix.

Keep `portable_rules!` limited to shared transformations. First-party EPs
use `fusion_rules!` in their own `src/fusion.rs` under `fusion-ablation`.
Keep `python3 scripts/check_fusion_registry.py` passing when changing IDs,
families or compiler selectors. Enumerate each EP's shared passes explicitly.
Run `uv run scripts/check_fusion_patterns.py` for declarative rules, templates
and procedural matches. Manually review equivalence beyond syntax.
Use the same expression with separate native and ORT boundary policies
when both callers need the same algebra.

When moving a rule, test standard and decomposed inputs. Check numerical
and state semantics, downstream compound matches and fallback. Review the
[current preparation pipeline](../../docs/architecture/EP_GRAPH_PREPARATION.md)
alongside the target architecture.

Own graph selection legality, private edge proofs and atomic upgrades in
`selection`. Keep schedules caller-supplied. Never register provider rules,
score kernels, or allocate backend objects here.

## Typed lowering

Use `private_use` for a single slot and `private_reader` for a whole reader.
Freeze region ports on the selected revision. Drop selections and layout
alternatives before changing a graph and recompute them on the new revision.
For a bypassed producer, check its inputs as part of the replacement
boundary. Allow an omitted immutable parameter only when the caller
attests every relevant use, including uses in retained producers.

Generate body calls with `Selection::rewrite_calls`. Keep the returned batch
tied to the originating selection, including binding-time extensions. Consume
it with `finish` before publishing the rewritten graph. Reject duplicate,
consumed and unknown anchors before touching the destination arena.

Keep source-domain expansion independent of provider registration. Test the
portable graph without recovery. Provider-selected recovery must prove the
actual standard operators, attributes, constant values and exposed results
even when a graph was authored without the source operator.

For fixed multi-output signatures, preserve every visible ValueId exactly once
in schema order. Keep graph output order independent of private port order.
Test reordered producers and reject missing, duplicated or foreign outputs.

Keep `rewrite_mixed` strict. Use `rewrite_specialized` only to encode
validated immutable operands in the fixed operator semantics. Check every
omitted use within the region. Never specialize an overridable default.

Use a registered diagnostics role for each shared rule. Keep the rule's
subject in its name. An unknown role prevents discovery of the entire
provider catalog. Exercise the shared catalog through nxrt-bench validation.

Keep the optional diagnostic report store safe Rust. Each provider supplies
its catalog and owns the store and registration lifetimes. Do not add a
global provider list or put ABI pointer handling in the optimizer.

Use Selection::commit_group for cooperating new dispatches. Check each
member against earlier reservations and restore the original owners and
skipped set on rejection. Keep upgrades of existing regions separate.

Use `selection::rewrite_batch` for provider-prepared replacements of
closed groups with one call each. Prepare on the borrowed source graph.
Keep the operator schema, literal interpretation and device decisions
in the provider. Check all published ports, including observable anchor
outputs, before reserving ownership. Use the IR transaction
to publish a batch and its import together.
Preparation and final validation errors must leave the source intact.
Keep candidate discovery on a single borrowed revision.

Use `selection::materialize_batch` when regions create fresh literals or
helper nodes. Share the lazy reservation index with single-call rewrites.
Finish fallible discovery before installing any group. Keep provider
arithmetic out of the selector and preserve every declared boundary ID.
Test overlap, discovery errors and a declined group beside an accepted one.

Reject malformed stride ranks even if selection requests no additional
constraints. Keep offered alternatives local to the borrowed revision.
Do not use an offered view as evidence of an existing physical binding.

Infer transpose candidates through `TensorLayout::transpose_declared`.
Check constraints in destination axis order. Leave symbols unresolved.

Use `Replacements::offer_at` only for an existing member whose placement
the provider proves remains valid. Preserve closure checks and rerun
analysis after committing even when a node ID stays the same.

## [Prepared execution](../../docs/architecture/FUSION.md#execution-roadmap-after-lowering)

Keep direct binding proofs tied to an immutable source revision, ordered boundaries, effects and complete coverage. Reject stale IDs after mutation. Leave kernel, storage and replay policy to consumers.

During contrib ingress distinguish packed key heads from recurrent state
heads. Preserve contiguous grouping and use standard LinearAttention
attributes when they express the mapping directly. Keep mandatory standard
results even when the source omitted a carry. Test numeric group order
independently of the provider and its subsequent fusion decisions.

## Module boundaries

Group constant folding tests by the proof a rewrite needs, including index semantics, complete overwrite, deterministic ordering and preserved output identities. Keep fixture construction shared and independent of provider-specific passes.
