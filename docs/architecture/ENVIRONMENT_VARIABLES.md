# NXRT environment variables

Use `NXRT_*` in shell profiles, CI, service definitions and benchmark commands.
For example, use `NXRT_EP=cpu`, `NXRT_PROFILE=1` or `NXRT_TRACE=run.json`.
The runtime does not fall back to the former `ONNX_GENAI_*` prefix. For a
setting recorded in an old report, look up its suffix in the
[reader registry](../../.github/scripts/env_var_registry.json) before replaying it.
An earlier revision may have used a control that has since been removed.

## Namespace audit

At migration, the registry covered 199 distinct runtime settings and 21
CUDA experiments. Eleven names had multiple package owners. The registry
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

## Candidates for further reduction

* Review `NXRT_ACC4_WARPS`, `NXRT_DOWN_COLS`, `NXRT_GATEUP_VEC`,
  `NXRT_GATEUP_OCC`, `NXRT_CUDA_GQA_SPLITS` and `NXRT_CUDA_GQA_WARPS` first.
  These select low-level CUDA launch or kernel parameters in ordinary builds.
  Check production callers and device coverage before moving experimental
  overrides behind `bench-tuning`.
* Compare the fields emitted by `NXRT_PROFILE_MM`, `NXRT_PROFILE_GQA`,
  `NXRT_PROFILE_DISPATCH` and `NXRT_PROFILE_SPEC_PHASES` with the tracer.
  Remove a diagnostic only once its consumers can obtain the same measurements.
* The 14 CUDA fusion and kernel switches and seven GEMV switches already use
  [bench tuning](../../crates/nxrt-ep-cuda/src/bench_tuning.rs). Each has a
  retirement condition in the registry. Standard builds ignore these overrides.

Run `python3 .github/scripts/verify_documented_env_vars.py --base origin/main`
to check the documentation, reader ownership and legacy inventory.
