---
name: inference-performance-triage
description: Prioritize inference optimizations when a model misses a latency or throughput target, trails a reference implementation, or shows little end-to-end gain after tuning. Use for paired A/B timing, Diffusers comparisons, choosing experiments and deciding whether to ship, pivot, or run a full benchmark across CPU, GPU and accelerator backends.
---

# Close an inference performance gap

Start with the user's unit of success. For a three-minute song in under three minutes, the budget is 180 wall seconds from request to usable output. For streaming, measure first playable audio and stalls separately. Keep memory savings, cold start and steady-state speed as separate results.

## Before changing code

1. Inspect the fastest relevant reference **early**. Pin its revision, read the actual execution path and inspect per-sample records. Compare stages, precision of both target and draft, cache layout, batch size, sampler, solver evaluations, output length, warmup, concurrency and timing boundaries. Flag unmatched settings. A published result on different hardware gives direction, not a controlled speedup.
2. Establish the ordinary path on the same machine. Confirm the built plugin, model variant, dispatched kernels and fallbacks. Reuse saved prompts or intermediate inputs to isolate stages. Keep a separate end-to-end control through the user's real entry point.
3. Rank opportunities by seconds recoverable on the critical path. For serial stages, a stage taking `t` seconds sped up by `s` saves `t × (1 − 1/s)`. For concurrent work, trace overlap and waits before attributing time. If removing a stage entirely still misses the target, identify what else must change.
4. Write one falsifiable prediction before implementing. State the bottleneck, expected wall-time saving, cheapest experiment that could disprove it, and what result would change direction.

## Find where the time goes

- For memory-bound decode, estimate the bandwidth ceiling from bytes actually required per step, including repeated layer visits, scales, KV reads and any materialization. Compare with measured sustainable bandwidth. Account for batching and weight reuse. Peak bandwidth alone cannot predict application speed.
- Benchmark the hot primitive at real shapes and dtypes. Test single-row GEMV and short verification GEMM separately. Check packed-weight consumption, copies, device waits, host round trips and command submissions. Count physical work after lowering. Graph node counts alone cannot establish dispatch cost.
- If kernels are fast but the stage is slow, time the gaps between kernels and graphs. If a kernel is slow, fix that path before tuning scheduling around it. Preserve public model semantics and put provider-specific optimizations in the provider.
- For speculative decoding, run **draft off first**, then the same target with draft enabled. Include proposal, sampling, verification, acceptance, KV commit or rollback and synchronization. Compare committed output tokens per elapsed second. Break even when average round cost is below ordinary time per token times committed tokens per round, over the same decode interval. Acceptance and proposals per second are diagnostics.

## Spend benchmark time deliberately

Start with a short representative replay. Include different prompt lengths and an additional architecture for a shared optimization where available. For long-context problems, replay a late window or prefill a long prefix. A tiny empty-cache test can miss the bottleneck.

### When decode rates disagree

- Recover the raw samples and actual invocation. Separate ordinary, fixed-depth and adaptive runs. Record tokenized input length, **reserved capacity**, generated count, stop reason, publication sizes, cache state, loop limit, prompt template, effective sampler and seeds. Match target and draft artifacts independently. Check the benchmark driver for overrides to the advertised recipe.
- Replay a short prompt at small and large capacity, then a long prompt at the same large capacity. Hold output budget fixed. The first pair isolates planning and allocation choices. The second also changes content, routes and possibly acceptance. Use fixed IDs or teacher forcing to isolate a kernel. Sweep immediately around graph thresholds and test unaligned tails.
- For multi-token streaming, time committed tokens after the first publication as `(total_tokens - first_batch_tokens) / (last_publication_s - first_publication_s)`. A single publication has no steady interval. Report first publication and total latency separately. Preserve per-seed and per-dispatch samples, including slow runs. Compare across versions within each cell before pooling.
- For deterministic proposals, record accepted prefix lengths by position. With two proposals and a bonus, expected progress before truncation is `1 + p1 + p1*p2` where p2 is conditional on accepting the first. Charge the next draft, wider verification and state repair against its marginal accepted tokens. Check which widths actually run after warmup, cooldown and tail handling. For sampled targets test history-sensitive penalties on accepted prefixes and after rejection.
- For NXRT Metal, follow the [decoder trace procedure](../drift-metal-profiling/SKILL.md#profile-ordinary-and-speculative-decode) and [worked comparisons](../../../docs/benchmarks/metal-decode-lessons.md).

### Balance alternating runs

- Warm both paths separately. For two resident sessions, record complete A–B–B–A blocks after warmup. Each path runs first and second once per block. Save the ordered samples, compare the two means within each block and report variation across blocks. Repeat with B–A–A–B if the result depends on order. Keep interrupted runs visible and repeat incomplete blocks.
- Inspect first and second positions separately when latency alternates. Seven measured rounds of A–B then B–A give one path four first positions and the other only three. With identical paths taking 620 ms first and 700 ms second, pooled medians falsely suggest a 13% regression. Complete the eighth round before drawing conclusions.
- Isolate competing workloads. If a benchmark hangs before its first sample, inspect the blocked stack and open lock descriptors. Let one harness own the host lock. Check for a local script shadowing a standard library module (for example, `queue.py` during a PyTorch import). Use `python -I` for standalone probes that need no local imports. Keep host serialization enabled.

### Match the work and the clock

Separate prefill from steady decode. Validate outputs, cache state and stopping behavior. For stochastic paths check the sampling distribution and quality even when seeds match.

Check causal attention before accepting a fast reference. Keep the sequence length and prefix fixed, change only the suffix, and compare hidden states at the unchanged positions. Disable dropout and reuse the same positions and mask. If the prefix changes beyond numerical noise, compare eager attention, fused attention and a CPU control on identical IDs. Record backend, dtype, sequence length and library version. A faulty reference encoder can change the entire generated sample even when denoising is correct.

For diffusion, replay the same saved initial noise across runtimes and verify its values, dtype and scaling. Match resolution, frames, conditioning, guidance, scheduler, sigma sequence and denoiser evaluations. Compare decoded pixels or frames at multiple sizes. Label checks on tiny fixtures separately from real checkpoint measurements.

For packaged image workflows, keep one HTTP owner alive. Replay sizes A, A, B, B, A, B with the same initial noise per size. Separate startup, first use of each shape and repeat requests including the return to A. Check that each repeat reproduces its own decoded output. Report HTTP transport and encoding alongside the timing boundaries used by each reference. In stable-diffusion.cpp, load the models once in DGL and repeat the sampling and decode calls. Check conditioning cache hits and report stage sums separately from total process time.

Use a fresh local `nxrt serve` process per placement with `--parallel 1`. Supply a float32 `noise` tensor per file in the package's native layout. From the repository root, run

```sh
scripts/hostlock.sh run --owner bench --reason diffusion -- uv run \
    scripts/bench_diffusers_http.py --port 8080 --prompt "mountain lake" \
    --case 512x512=a.safetensors --case 768x768=b.safetensors --output drift
```

Change the output directory for each run. Check request hashes across placements and compare the saved images. The script checks exact decoded pixels within a placement and times through the complete HTTP body, excluding client-side decoding. Raise `--rounds` for small differences. The minimum two warm samples per shape are a smoke test.

Record the attention implementation of each reference text encoder. If matched noise gives divergent pictures, rerun with only text encoder attention changed between SDPA and eager. Keep the default result and the controlled diagnostic separate. Compare pixel errors at both sizes before attributing divergence to the denoiser.

Report process wall time, model loading and warm workflow time separately. Check for lazy weight reads inside sampling, synchronize asynchronous devices before stopping the clock, and include decoding and file encoding consistently. Compare speed ratios only across equivalent boundaries. A warm OS file cache can still leave weight loading inside a fresh CLI run.

If repeated gains are within noise, or a proxy improves while the user's metric regresses, revisit the trace before adding more optimizations. Preserve a useful independent memory win under its own metric. Avoid changing defaults on an incomplete control.

Run the full suite to verify a promising change, investigate a long-only failure, establish a missing baseline or fulfill an explicit request. Include cold start, sustained performance, quality, peak memory and regression coverage relevant to the claim. Report measured before/after, remaining gap and next experiment. Commits, merged PRs and elapsed effort do not measure progress toward a speed target.

## Worked example from [nxrt #4721](https://github.com/justinchuby/nxrt/issues/4721)

A ten-song run took 2,985 s for 2,138 s of audio. Music decoding alone consumed 1,609 s. Even making the entire 855 s render stage free would leave roughly 2,130 s, barely real time. Investigate the LM immediately. In a short probe, a draft change raised codes per round from 2.10 to 2.65 while throughput fell from 40.7 to 38.4 codes/s. The ordinary control was interrupted. Finish that control before claiming speculative speedup. These historical measurements do not prescribe a universal draft width.
