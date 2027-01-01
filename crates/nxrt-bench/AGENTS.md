# nxrt-bench

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Snapshot each ablation arm after warmup and outside timed runs. Report cache deltas in trial order and preserve missing telemetry from older builds.
- Direct ORT benchmark loops and sampling configuration. Compare against Native through its public API.
- Criterion and decode-gap benchmark harness for `nxrt` and native runtime throughput/latency measurement.
- Native checkpoint probes, offline placement experiments and replay of calibrated plans.

## Does not own
- Shipped runtime/library code.

## Dependency boundary
- Dev/benchmark-only crate; may depend on workspace crates to benchmark them, but no shipped crate may depend on it.

## Fusion ablation

Gate linked GPU fixtures behind their explicit ablate-* feature. Use
dep: syntax to suppress implicit provider switches and weak forwarding
for toolkit versions. Keep the default and plugin-only binary independent
of linked GPU providers.

Discover rules and supported controls from the selected diagnostics-enabled
provider. Validate explicit controls before loading the model or running
the enabled arm. Only the all-rules sweep needs observed hits to form its
groups. Keep provider setup separate from rule discovery. Do not maintain
a private rule list here. Treat missing diagnostics as unsupported and keep
ordinary provider execution available. See the
[target protocol](../../docs/architecture/FUSION.md#optional-diagnostics).

Compare fresh sessions on identical graphs and inputs. Require different committed plans
and output parity before timing. Compiler counters alone cannot establish
a plan change. Require distinct, nonempty compiled partition reports. Report unverified arms
without speedups. Use `--verify-only` in CI and the default `tq run` queue for
local timings. The [current CLI guide](../../docs/architecture/EP_GRAPH_PREPARATION.md#measuring-fusion-on-identical-graphs)
describes provider discovery and the optional V1 plugin protocol.

Read each dynamic plugin's V1 report once, after the corresponding successful
qualification run and before timed samples. Preserve plugin instance identity
until then. Treat opaque or indistinguishable paths as unverified. See the
[Drift and MLX verification procedure](../../docs/architecture/FUSION.md#drift-and-mlx-verification).

Keep provider setup, session construction, first use and warm samples
separate. Reuse the qualifying first run for lazy providers. Publish startup
observations only on verified timed arms. Ignore blank partition evidence
and reject any control that still commits a disabled implementation.

Use `ablate --verify-reload` to qualify a serialized active graph after
the control runs. When a control declines compilation or shows no
verified change, still check the enabled graph on reload. Preserve
explicit control failure and omit timing fields for those arms. Check
every completed control against available references before reporting
an unverified change. Release the source session before loading its bytes.
Disable optional graph rewrites on a fresh provider, keep physical
selection active and require identical plans and all output bytes.
Compare the top-level wiring after decode and again after session execution.
Use encounter order for edge identity so generated names and arena
renumbering preserve repeated inputs, holes and fanout. Check boundary
tensor facts and initializer roles. Keep this stage outside warm and
startup timing.

For fixed-shape feedback, seed each sequence identically and bind only
that session's previous results. Never substitute a reference tensor.
Validate every output at every step, including warmups and fresh replay.
Report the sum of Session run times for a sequence separately from a
single call. Keep reference reads, comparison and binding outside timing.

Require committed changes for each credited rule, including grouped
controls. A proposal can be rejected even when a sibling changes the plan.
Keep strict Device plugin profiles exclusive in both arms.

For checkpoint comparisons, identify the requested plugin and report the
actual compiled partition count separately. Preserve the plan for inspection.
A nonempty claim alone cannot establish full-device execution. Compare every
logit on identical histories and record cross-reference failures even when
the selected tokens agree. For repeated two-step plugin checkpoints use
`compare_checkpoint_logits.py --benchmark-plugin PROVIDER`. Validate
warmups as well as measured steps. Exclude warmup time and withhold
timing summaries when any row fails.

For a GGUF FP32 reference, explicitly request both FP32 packed activation
arithmetic and FP32 KV storage. Record the requested policy separately
from the compiled projection attributes. A plugin may leave packed CPU
projections outside its partitions.

For paired build comparisons, qualify enabled and disabled outputs
independently across every trial. Compare ordered dtype, shape and byte
digests outside the timed region. Equal within-build errors alone can
hide a change shared by both arms. Withhold ratios if evidence is missing.

For independently executable standard graphs, qualify both enabled
and disabled outputs against the authored model before timing. Supply
all named TensorProto references in output order. Keep the evaluator
outside the benchmark process and distinguish public graph recompilation
from direct reload of private calls.

Keep reference arithmetic independent of EP kernels. For packed fixtures
decode the authored bytes, including per-block scales. Preserve every
declared output rounding boundary when widening a reference intermediate.
Report reference-only tolerances separately and never apply them to
enabled versus disabled comparisons, replay or cross-build digests.

Emit the independently checked enabled result before attempting a
disabled control. A refused control must retain its unsupported status
and cannot contribute a paired timing or disabled numerical result.

For repeated rule ablation, qualify each process against the independent
reference and compare like-arm output digests before reporting timing.
Preserve active/disabled pairings within each process. Keep these ratios
separate from cross-build order and never count refused controls as
timing samples.
