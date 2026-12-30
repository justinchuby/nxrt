# nxrt-bench

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Direct ORT benchmark loops and sampling configuration. Compare against Native through its public API.
- Criterion and decode-gap benchmark harness for `nxrt` and native runtime throughput/latency measurement.
- Native checkpoint probes, offline placement experiments and replay of calibrated plans.

## Does not own
- Shipped runtime/library code.

## Dependency boundary
- Dev/benchmark-only crate; may depend on workspace crates to benchmark them, but no shipped crate may depend on it.

## Fusion ablation

`nxrt-bench ablate` owns experiment selection, identical inputs, session
isolation, plan evidence, parity and timing. Use the optimizer registry for
names and grouping. Require a changed plan or a confirmed compiler choice
before reporting timings. Keep fixture checks on `--verify-only` and run
local measurements through the default `tq run` queue. See
[the graph preparation guide](../../docs/architecture/EP_GRAPH_PREPARATION.md).
