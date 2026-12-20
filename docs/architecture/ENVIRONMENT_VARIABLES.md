# NXRT environment variables

Use `NXRT_*` in shell profiles, CI, service definitions and benchmark commands.
For example, use `NXRT_EP=cpu`, `NXRT_PROFILE=1` or `NXRT_TRACE=run.json`.
The runtime does not fall back to the former `ONNX_GENAI_*` prefix. For a
setting recorded in an old report, look up its suffix in the
[reader registry](../../.github/scripts/env_var_registry.json) before replaying it.
An earlier revision may have used a control that has since been removed.

## Namespace audit

After profiling and CUDA cleanup, the registry covers 174 distinct runtime
settings and 29 CUDA experiments. Eleven names have multiple package owners. The registry
counts each owner separately and excludes test fixtures and benchmark drivers.
Its `legacy` section freezes existing readers, including ones still in use.
New settings go in `registered` with an owner, purpose and default.

| Decision | Settings | Reason |
| --- | --- | --- |
| Keep one spelling | `NXRT_PLUGIN_PARTIAL_GPU_CLAIM` | The former `PLUGIN_CLAIM_MS_DOMAIN` alias enabled exactly the same mixed GPU/CPU partition policy. The gate stays off by default. |
| Share one value | `NXRT_ORT_LIB_DIR`, `NXRT_REQUIRE_CUDA` | Reference runtime discovery and the testkit use the same directory. The CUDA canary and runtime now accept the same truthy values. |
| Drop obsolete controls | CUDA VMM opt-in, decode memo enable, CPU GEBP/GEMV switches, work-stealing tile count and fixed CPU thresholds | The corresponding routes no longer read an override. Old measurement records retain the values they ran with. |
| Keep separate | `NXRT_CPU_PREFILL_CHUNK_SIZE`, `NXRT_PREFILL_CHUNK_SIZE` | CPU loading and Metal warmup use different chunking policies. |
| Keep shared | `NXRT_KV_CACHE_DIR`, `NXRT_WEIGHT_OFFLOAD`, `NXRT_QMOE_ROUTE_DUMP` | Multiple consumers need the same cache location, offload policy or routing diagnostics. |

## Profiling

`NXRT_PROFILE` takes a comma-separated list at startup. For example,
`NXRT_PROFILE=1,ops,mm` collects stage totals, operator dispatch times and
CPU prepack costs. CLI `--profile` and `--profile-json` enable stage totals
without replacing the list. `NXRT_TRACE` still selects a timeline output path.
Leave profiling unset for throughput measurements.

| Value | Measurement |
| --- | --- |
| `1` or `stages` | Aggregate stage timings only |
| `ops` | Per-operator host dispatch time |
| `ops-sync` | Per-operator time with device waits before and after each node |
| `ops-shapes` | Synchronized operator time grouped by first output shape |
| `phases` | Executor control flow and child graph setup |
| `mm`, `gqa`, `workers` | CPU prepack, attention phases (requires `gqa_phase_profile`), or decode worker timings |
| `dispatch` | Plugin dispatch phase timings (requires `dispatch_probe`) |
| `spec` | Speculative decoding phases |
| `cuda-steps`, `cuda-alloc` | CUDA decoder step accounting or raw allocation sites |

When several operator modes are selected, `ops-shapes` takes precedence over
`ops-sync`, then `ops`. Disable graph capture for synchronized measurements.
Use `NXRT_ACTIVATION_MEMORY_PLAN=1` explicitly for activation planning. Phase
profiling no longer triggers the extra planning pass.

## CUDA tuning audit

The automatic policies now own accuracy-4 GEMV warp counts, down-projection
width, attention row threads and split geometry, GQA split counts, FP16 GQA
warp counts and direct output for single splits. These paths use the same
decisions as the previous unset configuration.

The following overrides are confined to tests and `bench-tuning` builds.

* `NXRT_GATEUP_VEC`, `NXRT_GATEUP_OCC` and `NXRT_QMOE_OCC` select projection
  variants for paired kernel checks.
* `NXRT_GENERAL_SPLITK`, `NXRT_SCALES_F16_ZP_SPLITK` and
  `NXRT_ZP_SPLITK_PREFETCH` isolate split-K and prefetch variants.
* `NXRT_DECODE_GEMV_LOOP_MAX_M` and `NXRT_DEQUANT_F16_GEMM_MIN_M` let benchmarks
  sweep the small-batch GEMV and dequantized GEMM crossover.

Keep memory and placement controls separate. For example,
`NXRT_INTERLEAVE_DEQUANT` can require another resident weight copy and
`NXRT_DEQUANT_F16_GEMM_MAX_SCRATCH` limits workspace size. The
[registry](../../.github/scripts/env_var_registry.json) records the retirement
conditions for each remaining experiment.

Run `python3 .github/scripts/verify_documented_env_vars.py --base origin/main`
to check the documentation, reader ownership and legacy inventory.
