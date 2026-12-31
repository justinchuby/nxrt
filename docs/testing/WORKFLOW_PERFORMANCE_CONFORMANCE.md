# Checking workflow performance

The [conformance harness](../../crates/nxrt-engine/tests/workflow_performance_conformance.rs)
compares Native policy workflows with a direct reference composite.
The reference uses ONNX Runtime. A result for these synthetic graphs
does not establish decoder throughput or device coverage for a real model.

## Synthetic benchmark

Use a quiet benchmark host configured for the reference runtime. Run the
ignored performance case explicitly, separately from the real-model case.

```sh
NXRT_WORKFLOW_PERF_EP=cpu \
NXRT_WORKFLOW_PERF_ITERS=100 \
NXRT_WORKFLOW_PERF_SAMPLES=5 \
cargo test -p nxrt-engine --test workflow_performance_conformance \
  native_workflows_are_competitive_with_direct_composites -- --ignored --nocapture
```

## Acceptance

Check output agreement before interpreting timing. The default thresholds
are a median paired throughput ratio of at least 0.98 and warm time to first
token overhead of at most 250 ms. Report any threshold overrides explicitly.
Record the revision, provider and device, reference build, sample count,
cold startup, warm throughput and first-token times separately.

For an unexplained gap, inspect workflow counters, copies, synchronization
and provider traces. A graph node count cannot establish how many kernels
ran. Confirm capture and replay with the actual provider before claiming
that either occurred. See [execution choices](../architecture/decisions/execution.md)
and the [historical ORT workflow study](../archive/testing/WORKFLOW_PERFORMANCE_CONFORMANCE.md).
