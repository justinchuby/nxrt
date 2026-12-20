---
name: ane-profiling
description: Profile nxrt Apple Neural Engine graph execution and compare it with Drift. Use for ONNX placement, ANE compilation, IOSurface reuse, attention tiling, concurrent lanes and diffusion latency.
---

# Profile ANE graph execution

Start with [measurement discipline](../../../.github/skills/measurement-discipline/SKILL.md) and the [ANE graph probes](../../../crates/nxrt-ep-ane/README.md). Use [Drift Metal profiling](../drift-metal-profiling/SKILL.md) to investigate Metal transfers, dispatches or GGUF decode.

## Prove which graph ran

- Keep the source ONNX and external weights intact. Record the original opset and any in-memory conversion through the repository converter. For an opset 29 target, verify converted semantics against the original graph. Preserve overridable initializers.
- Use the strict graph probe to locate unsupported shapes, dtypes or attributes. Then inspect actual session placement, fallback boundaries and transfers. A successful component probe proves only that component can execute directly. Count time and bytes across boundaries alongside node coverage.
- Keep specialization, layout, fusion and device constraints inside the provider. Match graph semantics and shapes. Exercise another architecture or generated graph with the same pattern and a nearby case that should decline. Leave model names and device policy out of engine and fleet APIs.

## Separate preparation from execution

- Measure loading, planning, native compilation, surface binding, first execution and repeated execution separately where observable. Label combined preparation timers accordingly. Repeat in fresh processes and report the spread. OS caches can persist across processes.
- Check [replica cache ownership](../../../crates/nxrt-ep-ane/src/replicas.rs). Keep one cache per hot component and reuse the same graph Arc and requested lane count. Alternating components in one cache evicts the entry. Verify a hit, a changed graph or lane request, and a failed replacement that leaves the previous entry usable.
- Trace mapped weight ownership, input staging, native bindings and output readback separately. Unified memory allows aliasing when layout, lifetime and access agree. Check for dtype conversion, padding and copies even when the backing allocation is shared.

## Test parallelism within a request

- Time identical ordered jobs on one lane, on available lanes with simultaneous launch, and with measured launch spacing. Compare wall time through completion for the entire wave. macOS selects engines. Lane count and fast submission alone cannot prove physical overlap.
- For classifier-free guidance, share identical dense latent and timestep views within the wave. Keep negative and positive contexts and output surfaces distinct. Check branch order before combining predictions. A 250 µs stagger helped one long M5 Ultra U-Net workload. Include zero delay and short graphs when tuning.
- Share the immutable executable. Validate the wave before submitting. Drain every accepted request on submission and completion errors before reusing surfaces. Exercise more jobs than lanes, a final singleton, repeated inputs and distinct inputs. See `cached_replicas_preserve_order_across_waves` and `failed_wave_drains_every_accepted_request`.
- For large unmasked attention, estimate score bytes per tile as batch × active heads × query rows × key length × bytes per score. Compare head and query splits including uneven tails. Keep all keys in each row's softmax reduction. Independent softmax over key chunks changes the answer. Check `uneven_query_tiles_keep_full_softmax_reduction` and measure compilation cost as tile count grows.

## Compare useful work

Run hardware measurements serially under the [shared Darwin lock](../../../scripts/bench_cpu_clocks.py). Keep builds and traces outside timed trials. Check that each test filter selected the intended tests.

For an optimistic time floor, take the larger of operations divided by applicable peak operations/s and compulsory bytes divided by peak bytes/s. Match precision and MAC accounting. Count both guidance branches, distinguish resident weights from bytes streamed each step, and count shared bandwidth once. Sum sequential stage bounds. Label measured sustainable rates separately from hardware peaks. If a run beats the bound, revisit units, reuse and timing boundaries.

For the [SD 1.5 comparison](https://github.com/justinchuby/nxrt/pull/4060), replay the same initial latent, token IDs and scheduler. The workload used 512×512, 20 Euler steps, guidance 7.5 and seed 1234. ANE used two FP16 invocations per step and Drift used FP32 batch two. Include CPU text encoding, denoising with host updates, VAE, I/O and PNG in wall time. Separate first image including preparation from the median and range of subsequent images. Choose equivalent boundaries for other workloads.

Compare finite raw outputs against each provider's own baseline before comparing providers. For scheduling-only changes check exact equality when deterministic. For arithmetic changes report tolerances, relative L2 and absolute error. Locate divergence with identical branch inputs, then test full feedback trajectories. Recheck relevant Drift fusions when changing shared graph preparation.
