# Qwen4 chat sampling on M5 Ultra

Run the same local release CLI test and Drift Metal plugin across all
rows. These measurements use NXRT 2a72f2827, the Q4_K_M target and
BF16 MTP weights from
[ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06)
and the Q8_0 [DFlash2 sidecar](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/tree/72c677e09a6ef2359ddab22ba2aa8c0cafcbfd66).
Use the first target shard. Keep tracing off and adaptive proposal
widths on. Set `NXRT_DEVICE_TOKEN_LOOP` to the cap for MTP and zero
otherwise. The connected MTP path remains opt-in.

## Workloads

Use [Qwen's recommended settings](https://huggingface.co/Qwen/Qwen4-35B-A3B)
with seed 42, top-k 20, min-p 0 and repetition penalty 1.
Both chat prompts ask the same CPU cache question. The rendered system
message specifies the reasoning effort and the disabled prompt closes
the thinking span. [Exact prompt and order of operations](device-verification.md#recommended-chat-sampling-profiles).

| Chat profile | Effort | Temperature | Top-p | Presence penalty | Context |
| --- | --- | ---: | ---: | ---: | ---: |
| Thinking | high | 1.0 | 0.95 | 0 | 256 |
| Non-thinking | off | 0.7 | 0.80 | 1.5 | 256 |

Greedy uses a separate raw completion, `The capital of France is`,
with context 128. Compare strategies **within** a profile. Matching the
sampling flags alone does not control for prompt rendering, quantization,
sampler ordering, token history, context, warmup or the timing interval.
No competing runtime was measured in this matrix.

## Results

Every request emitted 96 tokens including any reasoning. For each
configuration, discard one warmup pair and alternate 12 measured pairs
of Workflow Function and Inline dispatch. Each rate is the median of
95 tokens divided by the interval from first to last publication in
seconds. Only one token was published initially. Times are Function
medians in ms. Total includes prompt processing and publication,
excluding model load. This short run measures generation speed and
does not assess answer quality or time to a completed answer.

| Profile | Strategy | Draft cap | Accepted/proposed | Verifications | Function tok/s | Inline tok/s | First publication | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | Ordinary | — | — | 0 | 148.34 | 148.36 | 43.46 | 683.96 |
| Greedy | MTP | 2 | 56/73 | 39 | 156.62 | 156.46 | 49.36 | 655.88 |
| Greedy | MTP | 3 | 64/86 | 30 | 165.24 | 165.54 | 49.24 | 624.21 |
| Greedy | MTP | 4 | 67/101 | 28 | 139.61 | 139.09 | 49.40 | 729.90 |
| Greedy | DFlash2 | 4 | 44/109 | 47 | 96.75 | 96.52 | 46.37 | 1028.36 |
| Thinking | Ordinary | — | — | 0 | 138.11 | 137.93 | 90.41 | 778.35 |
| Thinking | MTP | 2 | 55/73 | 39 | 146.83 | 146.74 | 107.36 | 754.25 |
| Thinking | MTP | 3 | 56/97 | 39 | 130.38 | 130.36 | 107.89 | 836.35 |
| Thinking | MTP | 4 | 54/110 | 36 | 102.12 | 102.07 | 107.91 | 1038.01 |
| Thinking | DFlash2 | 4 | 44/116 | 47 | 93.66 | 93.75 | 97.96 | 1112.24 |
| Non-thinking | Ordinary | — | — | 0 | 135.44 | 135.52 | 90.96 | 792.46 |
| Non-thinking | MTP | 2 | 46/78 | 46 | 120.80 | 120.71 | 109.85 | 896.27 |
| Non-thinking | MTP | 3 | 61/92 | 34 | 142.17 | 142.34 | 108.74 | 776.76 |
| Non-thinking | MTP | 4 | 49/118 | 43 | 91.83 | 91.78 | 109.87 | 1144.48 |
| Non-thinking | DFlash2 | 4 | 47/122 | 48 | 89.17 | 89.19 | 99.59 | 1164.92 |

[All 360 warm samples](qwen4-sampling.csv) include first and last
publication times and elapsed request time in nanoseconds. The two
SHA-256 columns identify the emitted ID list and publication size list
from each cell's baseline. Hash the UTF-8 bytes of each list including
brackets and comma-space separators, without a newline. The CSV uses
`high` and `off` for the two chat profiles and zero for no draft.

The harness checks every generated ID, publication size and speculation
counter for equality across dispatches and repetitions. All greedy
configurations also agreed across strategies. The stochastic strategies
use different draw schedules, so their outputs may differ even with
the same seed.

Function and Inline medians differed by less than 0.4% in every cell.
DFlash2 at cap four was slower than ordinary decoding in all three
profiles. These observations apply to the tested weights and prompts.

## What changed with draft width

- Greedy reached 165.24 tok/s at cap three. Cap four saved two more
  verifications but raised total time from 624.21 to 729.90 ms.
- Thinking reached 146.83 tok/s at cap two. Cap three proposed 24
  additional tokens for one more acceptance and still ran 39 verifications.
- Non-thinking reached 142.17 tok/s at cap three. Compared with cap two
  it needed 34 instead of 46 verifications. Its first publication still
  took 17.78 ms longer than ordinary generation. The total saving over
  ordinary generation was only 15.70 ms for this 96-token request.

These results do not establish a universal best width. Even the fastest
greedy runs fall short of the lower targets by 31.66 tok/s for ordinary
decoding (180) and 34.76 tok/s for MTP (200). At fixed publication counts
that requires saving about 1.19 and 1.05 ms per generated token respectively.

See the [kernel experiments and connected-graph controls](device-verification.md)
for separate comparisons against the same proposal width with the
connection disabled. The Function and Inline columns here are two ways
to dispatch the same backend work.

## Connected chat profiles after the two-step sampling change

The [two-step presence sampler](device-verification.md#two-step-presence-sampling)
lets both recommended profiles use the same ordinary window. This rerun
uses the 6ee4c84a4 CLI and unchanged c38dcc6f4 Drift plugin. To reproduce
with the script below, select modes `high` and `off`, keep only plain
and MTP caps two and three, and set `NXRT_DEVICE_TOKEN_LOOP` to
`str(cap or 2)`. The draft cap is an upper bound. The ordinary window
does not generate drafts.

[All 144 warm samples](qwen4-sampling-window.csv) use the same columns
and timing interval as the original matrix. Each configuration reproduced
the original token and publication hashes and verification, proposal and
acceptance counts. First publication and total times are Function medians
in ms.

| Profile | Strategy | Draft cap | Accepted/proposed | Function tok/s | Inline tok/s | First publication | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | Ordinary | — | — | 144.46 | 144.42 | 95.27 | 753.56 |
| Thinking | MTP | 2 | 55/73 | 154.10 | 153.92 | 108.12 | 724.63 |
| Thinking | MTP | 3 | 56/97 | 137.55 | 137.61 | 108.06 | 798.74 |
| Non-thinking | Ordinary | — | — | 142.52 | 142.46 | 96.57 | 763.81 |
| Non-thinking | MTP | 2 | 46/78 | 126.92 | 126.96 | 109.79 | 858.34 |
| Non-thinking | MTP | 3 | 61/92 | 149.90 | 149.77 | 109.19 | 742.36 |

For this question and seed, Thinking at cap two saved 28.93 ms overall
despite publishing the first token 12.85 ms later. Non-thinking at cap
three saved 21.45 ms overall with a 12.62 ms delay to first publication.
At cap two, Non-thinking took 94.53 ms longer than ordinary decoding.
These comparisons do not establish a default cap for other prompts.

## Sensitivity to the sampling seed

Use the connected chat settings above and export
`NXRT_DECODER_BENCH_SEEDS='[42,43,44,45,46,47,48,49,50,51,52,53]'`
with the updated benchmark harness. Round zero warms both dispatches
with the original CLI seed. Each subsequent round runs both dispatches
once with the corresponding seed. Check IDs, publication sizes and
metrics within that pair. Leave the variable unset for the original
12 repetitions of a single seed.

The [72 Function samples](qwen4-sampling-seeds.csv) use one question
and one measured request per seed and configuration. Rates, first
publication and total times are medians across seeds. Acceptance counts
are sums. Each seed can produce a different continuation. Even a fixed
seed can lead to different draws across proposal schedules.

| Profile | Strategy | Draft cap | Accepted/proposed | Function tok/s | First publication ms | Total ms | Faster than ordinary |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | Ordinary | — | — | 143.86 | 96.65 | 757.41 | — |
| Thinking | MTP | 2 | 585/900 | 135.84 | 108.18 | 807.43 | 4/12 |
| Thinking | MTP | 3 | 656/1133 | 136.99 | 108.14 | 802.00 | 4/12 |
| Non-thinking | Ordinary | — | — | 141.70 | 97.16 | 767.70 | — |
| Non-thinking | MTP | 2 | 575/929 | 131.64 | 109.95 | 831.66 | 0/12 |
| Non-thinking | MTP | 3 | 618/1223 | 120.99 | 109.43 | 894.71 | 1/12 |

The final column counts seeds where Function throughput exceeded
ordinary decoding for the same profile. Non-thinking at cap three
reached 150.5 tok/s on seed 42, its only win. Neither cap beat the
ordinary median in either profile. A single seed can make a favorable
trajectory look like a general speedup.

The measurements use 7503afb9a with the seed loop added to the CLI
test. Seed 42 reproduced the previous hashes and all three counts in
the CSV. The single-forward verifier omitted the separate count of
steps accepting at least two drafts. For example, Thinking at cap three
accepted 56 drafts in 39 steps but reported zero multi-token accepts.
The fix shares the acceptance accounting used by the other verifiers.
The seed sweep does not use that field.

An experimental controller allowed an intermediate width of two
between one and three at cap three. Its medians were 117.41 tok/s
for Thinking and 110.01 for Non-thinking. It beat the existing ladder
on only one and two seeds respectively. In Non-thinking both policies
accepted 618 tokens in aggregate. The intermediate width required
1,184 proposals compared to 1,223, yet it was slower. Counts alone
cannot predict the cost of switching between verification shapes.
The runtime keeps the original ladder.

## Draft width after transient buffer reuse

Repeat the [seed sweep](#sensitivity-to-the-sampling-seed) at 0a5c98c58
on M5 Ultra with the pressure-reclaimable pool covering three sizes.
Use the two chat modes in the script below. Run plain with
`NXRT_DEVICE_TOKEN_LOOP=2` and MTP with caps one through four, setting
the loop limit to the cap. For the intermediate experiment only, rebuild
the CLI with the cap-three candidates in `DynamicDraftWidth::rungs` set
to `[1, 2, 3]` for both warmup and execution. The standard cap-three
controller moves directly between one and three.

The [144 Function measurements](qwen4-sampling-ladder.csv) include the
12 seeds per configuration. Compare rates and total request times by
median and count throughput wins against plain for the same seed.
Verification calls and accepted and proposed tokens are totals.
Different proposal schedules consume random draws differently, so
these comparisons include changes in generated content.

| Effort | Draft cap | Calls | Accepted/proposed | tok/s | Total ms | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| high | plain | 0 | — | 144.78 | 752.58 | — |
| high | 1 | 635 | 487/635 | 141.74 | 778.62 | 4/12 |
| high | 2 | 523 | 585/900 | 143.39 | 771.15 | 5/12 |
| high | 3 | 461 | 656/1133 | 144.86 | 764.64 | 7/12 |
| high | 3 intermediate | 480 | 633/1144 | 137.37 | 799.76 | 3/12 |
| high | 4 | 446 | 664/1321 | 128.92 | 845.26 | 2/12 |
| off | plain | 0 | — | 143.15 | 759.23 | — |
| off | 1 | 640 | 461/640 | 134.91 | 814.34 | 0/12 |
| off | 2 | 541 | 575/929 | 139.37 | 791.79 | 3/12 |
| off | 3 | 505 | 618/1223 | 129.75 | 842.14 | 1/12 |
| off | 3 intermediate | 493 | 618/1184 | 131.93 | 830.06 | 1/12 |
| off | 4 | 473 | 638/1409 | 120.50 | 898.57 | 0/12 |

The intermediate policy won three of 12 Thinking comparisons and
nine of 12 Non-thinking comparisons against standard cap three.
None of these 24 pairs emitted identical ID lists. Keep the standard
policy. Plain had the lowest median request time for both modes.
Thinking at cap three was within 0.1 tok/s of plain throughput.

At cap two, divide the sum of first-to-last publication intervals by
the sum of verification calls. This allocates all decode work, including
drafts and any unverified tail, across calls. The observed costs were
15.24 ms for Thinking and 15.29 ms for Non-thinking. At 200 tok/s,
12 requests with 95 timed tokens each allow 5,700 ms in aggregate.
With unchanged call counts this gives 10.90 and 10.54 ms per call,
respectively. Reaching 250 tok/s cuts those budgets to 8.72 and
8.43 ms. The separate GPU verification target of 10 ms alone cannot
ensure end-to-end throughput. Actual batches include multiple widths.

## Chat sampling after short projection and stream fusions

Use the same [12 seeds](#sensitivity-to-the-sampling-seed) and loop
settings as the [draft width comparison](#draft-width-after-transient-buffer-reuse).
Keep the CLI at 0a5c98c58 and use the release Metal plugin from the
private slice experiment in [#7255](https://github.com/justinchuby/nxrt/pull/7255).
That build preceded the final admission check cleanup. The M5 Ultra
used the same shaders. Compare the two recommended chat profiles
separately. Rates, first publication and total times are medians of
12 Function measurements. Wins count paired seeds where MTP had
higher throughput or lower total latency than plain decoding.

| Effort | Draft cap | tok/s | First ms | Total ms | Rate wins | Total wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| high | plain | 145.06 | 95.84 | 750.17 | — | — |
| high | 2 | 146.14 | 108.28 | 758.39 | 7/12 | 5/12 |
| high | 3 | 148.04 | 108.33 | 749.96 | 8/12 | 6/12 |
| off | plain | 143.44 | 96.19 | 758.41 | — | — |
| off | 2 | 141.52 | 109.91 | 781.54 | 5/12 | 3/12 |
| off | 3 | 132.50 | 109.69 | 826.86 | 1/12 | 1/12 |

All [72 samples](qwen4-sampling-stream.csv) matched the earlier standard
ladder's token and publication hashes, proposal counts, acceptances
and verification calls for the same mode, seed and cap. MTP can change
the sampled continuation compared with plain decoding. Each profile
uses one question. At 96 tokens the higher Thinking throughput with
cap three barely covered the extra first publication time. Plain
decoding had the lowest median total latency in Non-thinking.

## Separate GPU timing check

Repeat greedy MTP cap two with six generated tokens,
`NXRT_DRIFT_METAL_TIMING=1` and `NXRT_DEVICE_TOKEN_LOOP=0` to expose
individual calls. Group the Metal records by graph size and exclude
the first two requests. The percentiles below use linear interpolation
at (N − 1) × 0.95. GPU intervals exclude host work.

| Stage | Nodes | Warm calls | Median ms | p95 ms | Maximum ms | Above target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-token BF16 draft | 83 | 96 | 1.341 | 1.375 | 1.396 | 0/96 above 2 ms |
| Three-row verification | 1,444 | 48 | 9.945 | 10.031 | 10.050 | 9/48 above 10 ms |

Across all 26 requests including warmup, the verification median was
9.950 ms with 13/52 calls over 10 ms. The warm median meets the target
but 18.75% of warm calls exceeded it. These are measurements from
one short trace. They do not establish a latency guarantee.

With `NXRT_DEVICE_TOKEN_LOOP=2` the same trace reproduced IDs, boundaries
and counters. The connected graphs took 12.741 ms with no refresh
(1,618 nodes) and 13.031 ms with a refresh (1,646 nodes), each over 24
warm calls. These times include proposals and verification together.

## Where the greedy MTP time goes

Repeat the M5 Ultra greedy comparison with the same 0a5c98c58 CLI,
the 3c17a6cd3 Drift plugin and the existing native Metal backend.
Use the [reproduction script](#reproduce-the-comparison) with only the
greedy MTP cases and `NXRT_DRIFT_METAL_TIMING=1`. Override
`NXRT_DEVICE_TOKEN_LOOP` per row, keeping the draft cap independent.
Use a separate process and log for each row. A loop depth of two
permits connecting two proposals only when the negotiated width fits.

[Individual measurements](qwen4-mtp-timing.csv) contain 12 warm
Function samples per process. For each SAMPLE record, count Metal
graph invocations since the latest prefill (1,664 nodes in this
build), including prefill. Sum `gpu_ms` across command buffers using
the graph summaries once per invocation. Subtract this sum from
the full request duration to obtain the residual. It includes gaps
between submissions, publication, tracing and time outside the graph.
It cannot identify CPU time alone. Medians are taken independently.

| Cap | Loop | Graph runs | GPU after prefill ms | Residual ms | Total ms | tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 2 | 42 | 492.94 | 66.94 | 601.62 | 172.01 |
| 3 | 0 | 120 | 455.14 | 91.12 | 587.68 | 176.45 |
| 3 | 2 | 118 | 456.59 | 91.19 | 588.51 | 176.20 |
| 3 | 2 repeat | 118 | 455.97 | 91.58 | 589.58 | 175.87 |
| 3 | 3 | 34 | 464.99 | 59.58 | 565.90 | 183.86 |

Connecting the full three-proposal graph cut roughly 32 ms of
residual time compared with both loop-two runs, while adding 8–9 ms
of recorded GPU work. All cap-three runs accepted 64 of 86 proposals
in 30 verification steps and matched IDs and publication boundaries.
Turning off timing for cap three, loop three gave 184.31 tok/s,
49.14 ms to first publication and 564.75 ms overall. The 95 tokens
after first publication must fit in 475 ms to reach 200 tok/s, or
380 ms for 250 tok/s. The current traced interval is 516.69 ms.
The GPU work after prefill alone is already above the 250 tok/s
budget. Reducing host overhead alone cannot close that gap.

Repeat the six-token [standalone timing check](#separate-gpu-timing-check)
with the same plugin. Single-token BF16 draft calls (83 nodes, 96
warm calls) measured 1.342 ms median, 1.379 ms p95 and 1.426 ms
maximum. Three-row verification (1,283 nodes, 48 warm calls)
measured 9.427, 9.531 and 9.629 ms respectively. Both met their GPU
targets in this short trace. The first history refresh (94 nodes)
after prefill took 3.667 ms median in the run boundary, including
1.640 ms on GPU. Setting `NXRT_DRIFT_METAL_INTER_RUN_YIELD_MS=0`
for diagnosis removes the compositor cooldown after heavy prefill.
The same refresh then measured 1.951 ms at the run boundary and
1.640 ms on GPU. Keep the default for reported throughput.

Three ordinary greedy experiments did not beat both controls
(155.12 and 155.77 tok/s). Eight subgroups sharing router selection
gave 155.44 and 155.12. Placing half projections before Q8 in the
paired grid gave 154.69. Loading mixture coefficients before the
expert reduction gave 155.15 and a three-row GPU median of 9.465 ms.
All matched token IDs. Production kernels remain unchanged.

## Quantize only the draft output projection

On M5 Ultra, changing only the MTP sidecar's output matrix to Q8_0
raised raw greedy throughput from about 191 to 210 tok/s. This is
a different draft artifact. Keep the original BF16 sidecar as the
baseline. The target, embedding, draft experts, sampling settings,
runtime and Metal backend stay fixed. The runtime never converts a
weight implicitly.

Use the pinned GGUF files above and the 9a45ce233 CLI with the
a95e77316 plugin. The benchmark helper accepts a trusted standalone
little-endian GGUF, an unused destination on a filesystem supporting
hard links and an optional BF16 matrix name. It writes 32 signed
codes per block with a half scale. Codes use the unrounded FP32
scale (block maximum magnitude divided by 127), rounding ties to
even. Only the tensor type and subsequent offsets change in the
header. The Q8_0 output matrix uses 540,344,320 bytes in place of
1,017,118,720. Relative L2 error for this weight was 0.00557.

```sh
# MTP points to the original BF16 file. Use a new name for MTP_Q8.
export MTP_Q8="$PWD/mtp-output-q8.gguf"
uv run --python 3.12 scripts/benchmark_gguf_draft_q8.py "$MTP" "$MTP_Q8" --tensor output.weight
uv run --python 3.12 scripts/test_benchmark_gguf_draft_q8.py
shasum -a 256 "$MTP" "$MTP_Q8"
```

| Draft | SHA-256 |
| --- | --- |
| BF16 | `1897fef74c257e268b30741b90b53437ffeaaab75fc1b25edfb3aebbf67520b9` |
| Q8_0 output | `0bbaec190dc4c126ab827584764b0d1f3f6afa00e8a6e70bc8fe44209a60b168` |

Use the [comparison script](#reproduce-the-comparison) with only
`("mtp", 3)` and the ordinary 96-token measurement window. Change
`MTP` between processes. For greedy leave the seed sweep unset and
use BF16, Q8_0, Q8_0, BF16 in that order. For each chat profile set
`NXRT_DECODER_BENCH_SEEDS='[42,43,44,45,46,47,48,49,50,51,52,53]'`
and compare BF16 then Q8_0. See the [96 warm Function samples](qwen4-draft-q8.csv).
Each entry below is a median over 12 requests.

| Profile | Projection | tok/s | First publication ms | Total ms |
| --- | --- | ---: | ---: | ---: |
| Greedy | BF16 | 191.61 | 49.30 | 545.11 |
| Greedy | Q8_0 | 210.01 | 48.24 | 500.59 |
| Greedy repeat | Q8_0 | 209.84 | 48.22 | 500.84 |
| Greedy repeat | BF16 | 191.22 | 49.09 | 545.85 |
| Thinking | BF16 | 151.88 | 108.18 | 733.80 |
| Thinking | Q8_0 | 162.88 | 107.00 | 690.06 |
| Non-thinking | BF16 | 137.74 | 109.75 | 798.71 |
| Non-thinking | Q8_0 | 148.11 | 108.41 | 750.06 |

All greedy IDs, publication sizes and counters matched, including
64 of 86 proposals accepted over 30 verification calls. Within each
draft, Function and Inline agreed for every case. Across draft types
all 24 chat pairs improved throughput. Thinking accepted 656/1,133
proposals with BF16 and 658/1,127 with Q8_0. Seeds 42 and 49 produced
different token sequences. Non-thinking accepted 618/1,223 with
both drafts and matched IDs and publication boundaries on every seed.
These results cover one prompt per profile. They do not establish
distributional equivalence or a general quality bound.

Repeat the [separate GPU timing check](#separate-gpu-timing-check)
with cap two and the device loop off. Across 96 single-row draft
calls, GPU median and p95 fell from 1.340 and 1.379 ms to 0.893 and
0.906 ms. The 48 three-row target verification calls took 9.471 and
9.411 ms median respectively. The target computation is unchanged.

### How many proposals help with a Q8_0 draft head?

Repeat the two chat profiles above with the same Q8_0 artifact,
96 tokens and seeds 42–53. Set both `--spec-draft-max` and
`NXRT_DEVICE_TOKEN_LOOP` to the cap and leave adaptive widths enabled.
Run Thinking then Non-thinking for cap two, then repeat for cap four.
Use the [48 additional Function samples](qwen4-draft-q8-width.csv)
alongside the cap-three Q8_0 rows above. Times and throughput are
medians. Counts are totals across all 12 seeds per row.

| Profile | Cap | tok/s | First ms | Total ms | Accepted / proposed | Verifications |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | 2 | 160.65 | 106.97 | 698.29 | 586 / 901 | 522 |
| Thinking | 3 | 162.88 | 107.00 | 690.06 | 658 / 1,127 | 459 |
| Thinking | 4 | 146.99 | 107.03 | 753.47 | 664 / 1,321 | 446 |
| Non-thinking | 2 | 157.03 | 108.67 | 713.57 | 574 / 931 | 541 |
| Non-thinking | 3 | 148.11 | 108.41 | 750.06 | 618 / 1,223 | 505 |
| Non-thinking | 4 | 139.99 | 108.59 | 787.44 | 643 / 1,409 | 468 |

For Non-thinking, cap two made 36 more verification calls than cap
three but saved 292 proposals. It won 9/12 throughput pairs and saved
33.54 ms in median paired total time. Thinking favored cap three on
7/12 seeds. Cap four beat three on only one seed in each mode despite
the lower verification count. Function and Inline agreed within each
configuration. Different caps can change random draws and output tokens.
These single-prompt results guide the next comparison without changing
the runtime default.

## Reproduce the comparison

Build in a checkout of the revision above. Set `MODEL`, `MTP` and
`DFLASH` to absolute local file paths. Set `NXRT_ML_DRIFT_BACKEND_LIBRARY`
to the Metal backend library and `NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR`
to a writable cache directory shared across runs. Run from the repository
root on an otherwise idle host. Save the following Python block in
`/tmp/compare_sampling.py`. Each cell runs in its own process. Logs
include the baseline IDs, publication sizes, proposal counts and all
per-request measurements. The printed columns are the configuration,
Function tok/s, first publication ms and total ms.

For a paired plugin comparison, also set `NXRT_DECODER_BENCH_CANDIDATE`
to a second trusted plugin build with a different path. Both builds
must implement the same provider contract and fit in memory together.
The test loads two engines and holds dispatch at Function. Each engine
warms once, then they alternate which runs first. The test checks token
IDs, publication sizes and speculative counters on each pair. This mode
measures warm throughput. Use separate processes for cold loading and
peak memory. Repeat with the paths swapped to check for load-order
effects. Unset the variable to compare Inline and Function again.

```sh
bazelisk build -c opt //:_nxrt-cli-test //:nxrt-ep-drift-shared
export PLUGIN="$PWD/bazel-bin/libnxrt_ep_drift.dylib"
unset NXRT_DRIFT_METAL_TIMING NXRT_DRIFT_METAL_DISPATCHES_PER_RANGE NXRT_SPEC_DYNAMIC_K
scripts/hostlock.sh run --reason "Compare decoder sampling profiles" -- python3 /tmp/compare_sampling.py
```

```python
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

env = os.environ.copy()
out = Path(tempfile.mkdtemp(prefix="nxrt-compare-"))
print("Run logs", out, flush=True)
question = ("Explain how a CPU cache works. Include a concrete example and discuss "
            "the trade-offs between cache size, latency, and hit rate.")
for mode in ("greedy", "high", "off"):
    prompt = "The capital of France is"
    policy = ["--greedy", "--max-context", "128"]
    if mode != "greedy":
        prompt = (f"<|im_start|>system\nReasoning effort is set to {mode}.<|im_end|>\n"
                  f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>")
        temp, p, penalty = "1.0", "0.95", "0.0"
        if mode == "off":
            prompt += "</think>"
            temp, p, penalty = "0.7", "0.80", "1.5"
        policy = ["--no-greedy", "--max-context", "256", "--seed", "42",
                  "--top-k", "20", "--top-p", p, "--temperature", temp,
                  "--presence-penalty", penalty]
    for kind, cap in [("plain", 0), ("mtp", 2), ("mtp", 3), ("mtp", 4), ("dflash2", 4)]:
        key = f"{mode}-{kind}-{cap}"
        args = ["nxrt", "--profile-json", str(out / (key + ".json")),
                "generate", env["MODEL"], prompt, "--raw", "--stream",
                "--drift-metal", env["PLUGIN"], "--max-new-tokens", "96",
                "--host-ram-limit", "76GiB", *policy]
        if cap:
            args += ["--spec-type", kind, "--spec-draft-max", str(cap)]
            args += (["--mtp-model", env["MTP"]] if kind == "mtp"
                     else ["--dflash-model", env["DFLASH"]])
        env["NXRT_DEVICE_TOKEN_LOOP"] = str(cap if kind == "mtp" else 0)
        env["NXRT_DECODER_BENCH_ARGS"] = json.dumps(args)
        log = out / (key + ".txt")
        with log.open("w") as stream:
            subprocess.run(["bazel-bin/_nxrt-cli-test", "--ignored", "--exact",
                            "execution::compare_decoder_dispatch", "--nocapture",
                            "--test-threads=1"], env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        paired = "NXRT_DECODER_BENCH_CANDIDATE" in env
        labels = ("Control", "Candidate") if paired else ("Function",)
        samples = {label: {} for label in labels}
        for line in log.read_text().splitlines():
            if not line.startswith("SAMPLE,"):
                continue
            _, run, label, *fields = line.split(",")
            if label not in samples:
                continue
            n, first, start, end, total = map(int, fields)
            assert n == 96 and end > start and run not in samples[label]
            samples[label][run] = ((n-first)*1e9/(end-start), start/1e6, total/1e6)
        for label, rows in samples.items():
            seeds = json.loads(env.get("NXRT_DECODER_BENCH_SEEDS", "null"))
            count = len(seeds) if seeds is not None else 12
            assert set(rows) == {str(i) for i in range(1, count + 1)}
            print(key, label, *(round(median(c), 2) for c in zip(*rows.values())), flush=True)
        if paired:
            a, b = samples.values()
            assert a.keys() == b.keys()
            gains = [100 * (b[i][0] / a[i][0] - 1) for i in a]
            print(key, "paired median %", round(median(gains), 2),
                  "faster requests", sum(g > 0 for g in gains), flush=True)
```
