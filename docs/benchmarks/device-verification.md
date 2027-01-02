# Single-forward draft verification on a Host-visible GPU

For a guide to the experiments, see [Metal decode lessons](metal-decode-lessons.md).

The target can verify a block of deterministic proposals with a single ONNX
graph after its forward. The graph takes scores, proposed IDs and (for a
bounded stochastic distribution) explicit acceptance and resampling draws.
It returns two INT64 scalars, the accepted prefix length and the next token.
The final row uses an out-of-set proposal so it always supplies a bonus.
A stochastic **proposer** would need to supply its own distribution. This
contract only handles deterministic proposals, including when the target is
stochastic.

See the [M5 Ultra sampling comparison](qwen4-sampling.md) for the
matched ordinary, MTP and DFlash2 results, per-run samples and a
reproduction script at 2a72f2827.

## Measurement

Use the ignored CLI test `execution::compare_decoder_dispatch`. Set
`NXRT_DECODER_BENCH_ARGS` to the JSON array of command-line arguments,
including the executable name. The test alternates inline and function
dispatch in the same process, checks every token, publication boundary and
speculation counter, and measures 12 pairs after warmup. Compare the same
dispatch across revisions. Throughput excludes the first publication and
uses tokens published through the final callback. Enable
`NXRT_DRIFT_METAL_TIMING=1` only for separate diagnostic runs.

On an Apple M5 Ultra the model was Qwen4-35B-A3B Q4_K_M with its BF16 MTP
companion, revision `3491e7cd686ae33d406931faf76db98fc6cb9c06`. Use the
raw prompt `The capital of France is`, context 128, maximum 96 new tokens,
streaming, MTP draft cap two and a 76 GiB Host budget. Compare greedy and
`--no-greedy --temperature 0.75 --top-p 0.9 --top-k 32 --seed 42` separately.

## M5 Ultra comparison after 6df925054

The same release CLI test executable and Metal backend load the Drift
plugin from 6df925054. The CLI was built at 2a13e06e5. The intervening
changes affect the plugin and its tests, plus this document. For each
row use the [measurement protocol](#measurement) and the two
[recommended chat profiles](#recommended-chat-sampling-profiles).
Greedy uses the raw completion, so only compare strategies within a
profile. MTP uses the BF16 companion and DFlash2 the Q8_0 sidecar.
Use adaptive proposal widths and disable tracing for the table.

| Profile | Strategy | Cap | Accepted/proposed | Verify calls | Decode tok/s | First publication ms | Total ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | Ordinary | — | — | 0 | 146.53 | 43.55 | 691.87 |
| Greedy | MTP | 2 | 56/73 | 39 | 148.63 | 49.59 | 688.78 |
| Greedy | MTP | 3 | 64/86 | 30 | 158.68 | 49.53 | 648.22 |
| Greedy | DFlash2 | 4 | 44/109 | 47 | 96.15 | 46.68 | 1034.71 |
| Thinking | Ordinary | — | — | 0 | 136.30 | 90.69 | 787.55 |
| Thinking | MTP | 2 | 55/73 | 39 | 140.36 | 107.66 | 784.71 |
| Thinking | MTP | 3 | 56/97 | 39 | 123.38 | 107.31 | 877.63 |
| Thinking | DFlash2 | 4 | 44/116 | 47 | 93.02 | 98.35 | 1119.56 |
| Non-thinking | Ordinary | — | — | 0 | 128.34 | 92.43 | 832.59 |
| Non-thinking | MTP | 2 | 46/78 | 46 | 115.47 | 109.83 | 931.83 |
| Non-thinking | MTP | 3 | 61/92 | 34 | 136.85 | 109.26 | 804.08 |
| Non-thinking | DFlash2 | 4 | 47/122 | 48 | 88.92 | 99.99 | 1168.53 |

Each profile emitted 96 tokens. Each row reproduced its own earlier
token IDs, publication boundaries and speculation counters. The paired
inline run must agree with Function at the same seed and proposal cap.
The stochastic strategies consume random draws differently, so matches
across strategies are not required. This is a single-turn throughput
test including reasoning tokens. It does not measure answer quality or
time to a completed answer.

For each warm Function sample with first publication of N tokens,
divide (96 − N) by the interval in seconds between the first and last
publication. Take medians of that rate, first publication time and
request duration separately. Total time includes prompt processing and
publication, excluding model load. For MTP use `--spec-type mtp`,
`--mtp-model` and `--spec-draft-max` with the indicated cap. For DFlash2
substitute `--spec-type dflash2` and `--dflash-model`. Use neither set of
flags for ordinary generation.

In a separate six-token greedy MTP trace at cap two, overriding
`NXRT_DRIFT_METAL_DISPATCHES_PER_RANGE` to 64 or 256 changed the median
three-row command buffer count from 12 to 24 or 6 respectively. Median
GPU times were 10.221 and 10.137 ms over 52 calls each. Both runs
matched the adaptive trace. The small difference does not justify a
global scheduling change. The table uses adaptive scheduling.

All four greedy strategies emitted identical sequences. Ordinary
greedy at 146.53 tok/s is 18.6% below 180. MTP cap three at 158.68
tok/s is 20.7% below 200. Hitting those lower targets requires
reducing the measured intervals from 6.82 to 5.56 ms per published
token and from 6.30 to 5.00 ms respectively. For comparison, even if
every one of the 39 cap-two calls saved 0.194 ms, the total saving
would be under 8 ms per request.

## What the counters cover

For three rows of 248,320 FP32 scores, sharing the target output changed
Metal verifier Host input from 2,979,888 bytes to 48. Two rows went from
1,986,592 bytes to 32. One device packing operation remains. The measured
three-row greedy verification graph went from 15.859 ms median GPU time
with serial ArgMax and staged scores to 0.071 ms with parallel ArgMax and
shared scores. Both traces used one verifier command buffer per block.

These figures exclude target and proposer forward passes. The target still
performs a Host finite-value check. State commit, hidden-row refresh, and
publication still happen outside the graph. A single verifier submission
does not imply a single submission for a whole decode block.

| Target sampling | Host verification (tokens/s) | Device verification (tokens/s) | Accepted / proposed |
|---|---:|---:|---:|
| Greedy | 67.71 | 67.77 | 56 / 73 |
| TopK and TopP | 63.77 | 62.55 | 52 / 71 |

These are Function medians from separate processes. Both configurations
preserved all 96 token IDs and publication boundaries for each policy.
Greedy throughput was essentially unchanged. The stochastic run was about
2% slower. Reducing transfer volume alone did not yield a throughput gain.

## Dependent token transitions

For ordinary generation, omit the MTP arguments and run the same test with
`NXRT_DEVICE_TOKEN_LOOP=2` and with the variable unset. The whole-graph path
uses a two-step window for any enabled depth of at least two. It requires
fixed state shapes and an exclusive whole-graph claim. This expansion keeps
a second set of candidate state outputs and shares the initializer IDs. A
device predicate bounds publication to one token on EOS. A masked second
forward still consumes compute. The continuation checks its state version,
cursor, input token, sampling parameters and draw before taking that result.
A pause or cancellation never requires installing an unpublished suffix.

With the setup above, a six-token diagnostic run produced one prompt
invocation, two windows and a final one-row invocation. Each window had
1,631 Metal nodes for greedy selection or 1,677 for categorical selection.
The measured Host input was 48 or 56 bytes per window, down from 80 or 88
for two one-row calls. The paired call used a median of 13 or 14 command
buffers respectively, with one synchronous wait. Direct output storage
increased from 68,780,032 to 137,560,064 bytes per invocation. These are
output sizes, not peak process memory. Host downloads were 16,440 bytes
per pair, including hidden rows and the publication bound.

The 12 warm Function medians on this machine were 126.63 → 122.63
tokens/s greedy (96 tokens) and 124.28 → 114.38 stochastic (34 tokens).
All token IDs and publication boundaries matched. The two-step trace
showed 61 output copy dispatches versus zero in a single-row call. Keep
this mechanism opt-in while the cost of producing two independent state
versions outweighs the avoided synchronization.

## Connected proposal and verification

Use the same MTP setup with `NXRT_DEVICE_TOKEN_LOOP=2`. The deterministic
proposer consumes pending exact hidden rows with the anchor. The graph
sends the final hidden row and selected ID to a second invocation when the
negotiated draft width is two. It feeds the target both the input sequence
and a sentinel-terminated proposal vector. Only the first proposal state
through the anchor and the target candidate cross the graph boundary.
Prefix commit, publication, stop processing and preparation of the next
exact hidden rows still run on the Host. Wider drafts, incompatible state
geometry and declined graphs retain separate invocations.

In the short greedy trace, the prompt and sidecar prefill were separate.
Each subsequent verification used one provider call instead of three.
For two proposals without pending refresh, Host input fell from 65,704
bytes (two 32,792-byte calls and 120 bytes for verification) to 32,880
bytes. The stochastic case went from 65,728 to 32,904. Refresh adds one
activation row and a token and position per pending token. The greedy
window returned 3,326,000 bytes to Host and wrote 257,785,856 bytes into
shared outputs. These bytes include the target state trajectories used
to restore a partially accepted prefix. The model never publishes the
second proposal's tentative state as exact history.

The adaptive Metal scheduler used a median 125 command buffers for a
greedy window without refresh. Setting
`NXRT_DRIFT_METAL_DISPATCHES_PER_RANGE=128` reduced this to 19. The
corresponding GPU execution times were 30.09 and 30.24 ms. A command
buffer split does not imply a separate synchronous provider call.

With 12 warm Function measurements, connected versus separate proposal
calls changed greedy throughput from 66.72 to 63.28 tokens/s and categorical
throughput from 64.01 to 60.98 tokens/s. Both matched all 96 token IDs and
publication sizes. Greedy accepted 56/73 proposals over 39 verifications.
Categorical accepted 52/71 over 41. This comparison uses the joined target
verifier in both variants. The connected path stays opt-in.

## Shared verification traces

A second measurement kept the connected graph and bound the convolution
traces to the same transient shared pool as recurrent trajectories.
The trace buffers live through accepted-prefix recovery. The decoder
releases them before its next invocation. The physical history width and
the active verification length determine each extent.

| Connected block | Host download before (bytes) | Host download after (bytes) |
|---|---:|---:|
| Two proposals, no refresh | 3,326,000 | 278,576 |
| Two proposals, one refresh row | 3,358,768 | 311,344 |
| One proposal, no refresh | 2,228,264 | 196,648 |

For the first row, direct shared writes rose from 257,785,856 to
260,833,280 bytes. This is a change in destination, with the same total
output volume. On this unified-memory device Host access to a shared
allocation can still consume bandwidth. The counters distinguish direct
writes from explicit downloads. They do not measure off-chip bus traffic.

### Same-binary comparison

Each cell below is the median of 12 warm Function runs. Each configuration
also ran the inline body 12 times in alternating order. Both use the same
Native backend. Compare `NXRT_DEVICE_TOKEN_LOOP=0` with `=2` in separate
processes, using the same optimized CLI test binary and Metal plugin.
The disabled baseline already includes terminal selection and integrated
target verification. For each policy the runs check token IDs, publication
sizes and proposal statistics against the prior single-step result.

| Policy | Tokens | Off (tokens/s) | On (tokens/s) | Change | First publication off → on (ms) |
|---|---:|---:|---:|---:|---:|
| Ordinary greedy | 96 | 126.53 | 123.00 | −2.79% | 45.36 → 52.46 |
| Ordinary categorical | 34 | 123.96 | 115.05 | −7.19% | 45.66 → 52.79 |
| MTP greedy | 96 | 68.74 | 63.88 | −7.06% | 97.58 → 141.51 |
| MTP categorical | 96 | 64.61 | 60.01 | −7.12% | 97.87 → 138.03 |

The MTP runs again accepted 56/73 proposals for greedy and 52/71 for
categorical. All eight configurations matched their respective reference
sequences and publication boundaries. Across those configurations, paired
median Function versus Inline throughput differed by less than 0.4%.
On this workload, dispatch syntax alone offers little reason to add
a dedicated implementation. Keep the connected paths opt-in. Avoided
waits and fewer explicit downloads did not translate into faster delivery.
These measurements cover a short context, one model and one machine.

## Widen only selected expert rows

The BF16 draft contained three private casts of 268,435,456 elements
each. Every invocation wrote 3 GiB of FP32 weights before routing.
Drift now reads packed weights at the checked group offsets. A 32-lane
subgroup shares activation loads across four adjacent output columns
for aligned transposed BF16 banks. Both paths accumulate in FP32.
The subgroup changes summation order, so exact token agreement below
is an observation for this workload.

Reproduce with the M5 Ultra setup above, optimized Drift Metal plugin,
device windows unset and Function dispatch. Use the same CLI executable
and change only the plugin. Each entry is the median of 12 warm runs.
The intermediate build used scalar dot products with on-demand widening.

| MTP mode | Baseline tok/s | Scalar tok/s | Subgroup tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 68.74 | 99.68 | 104.41 | 97.58 → 51.52 | 1480 → 962 |
| Categorical | 64.61 | 87.41 | 91.99 | 97.87 → 51.71 | 1568 → 1084 |

Both builds reproduced all 96 IDs, publication boundaries and acceptance
counts for each mode. In separate six-token greedy traces, the median
single-row draft GPU time across 104 calls went from 8.15 to 2.44 to
1.53 ms. The three-row target still took 13.52 ms (13.46 ms baseline).
These GPU times exclude Host overhead.

For a second greedy proposer, replace the MTP options with
`--spec-type dflash2 --dflash-model <path> --spec-draft-max 4`.
Use `dflash2-Qwen4-35B-A3B-Q8_0.gguf` from
`foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` revision
`72c677e09a6ef2359ddab22ba2aa8c0cafcbfd66`. It reproduced the ordinary
greedy sequence with 44 of 109 proposals accepted over 47 verifications,
40.96 tok/s, 48.63 ms to first publication and 2368 ms total. This
short-context prompt favors ordinary greedy decoding (126.53 tok/s).

## Fuse attention over a live KV prefix

With the same prompt, settings and device, a single workgroup handled
scores, softmax and the value reduction for each query and head. A live
length bounds the cache reads. A causal query excludes the following
query rows. For the 128-position cache, the ordinary single-token graph
went from 776 to 746 nodes and the three-row target from 2146 to 2126.
The latter took 12.62 ms on the GPU in a separate six-token trace.

| Mode | Before tok/s | After tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: |
| Ordinary greedy | 126.53 | 137.64 | 45.27 | 736 |
| Ordinary categorical | 123.96 | 131.70 | 45.56 | 296 |
| MTP greedy | 104.41 | 107.19 | 51.60 | 938 |
| MTP categorical | 91.99 | 96.87 | 51.52 | 1032 |

The before column uses the earlier ordinary runs and the routed-bank
MTP runs above. These are separate runs, so small differences may
reflect system load. Each mode matched its earlier IDs, publication
boundaries and counters. Ordinary categorical stopped after 34 tokens.
The other runs produced 96. Results are specific to this prefix length
and prompt. A separate experiment pairing repeated routes in the Q4_K
gate raised three-row GPU time from 13.49 to 14.27 ms before attention
fusion. That experiment was discarded.

## Reuse transient outputs across alternating row counts

After the Q4_K scale extraction change, a CPU sample still showed
repeated zero filling during verification. A single spare per port
evicted the previous size whenever the row count changed. Keeping one
additional exact size per transient port with a pressure reclaimer
trades idle memory for fewer allocations. A larger backing with a
shorter view caused two-row downloads to rise from 163,872 to
128,024,608 bytes in a discarded experiment.

Using the same M5 Ultra setup and 12 warm Function runs per mode,
each 96-token result matched the corresponding baseline in IDs,
publication sizes and counters.

| Mode | Before tok/s | After tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: |
| MTP greedy | 111.82 | 128.73 | 51.39 | 789 |
| MTP categorical | 99.00 | 119.27 | 51.46 | 848 |
| DFlash2 greedy | 40.96 | 48.96 | 48.67 | 1989 |

DFlash2 uses the earlier baseline above, so its delta includes intervening
kernel changes. In separate full greedy MTP traces, three-row GPU time
changed little (12.82 to 12.77 ms). Downloads remained 245,792 bytes
for three rows and 163,872 for two. The saving is primarily on the host.

## Normalize query and key heads across multiple rows

The same 32-thread reduction now runs independently per row and head.
The three-row verification graph dropped from 2,126 to 1,976 nodes.
A separate short trace measured 12.40 ms on the GPU. This is still
2.40 ms above the 10 ms target. With the same 12-pair setup, greedy
MTP rose from 128.73 to 130.53 tokens/s (51.10 ms first publication,
779 ms total) and categorical MTP from 119.27 to 121.13 (51.11 ms,
836 ms). IDs, publication boundaries and counters matched in each
mode. The throughput differences are small enough to warrant
remeasurement on other prompts.

## Share rotary coefficient views

On the same M5 Ultra, preserving shared coefficient views at the fusion
boundary reduced ordinary dispatches from 746 to 596 and three-row
verification from 1,976 to 1,854. Separate short traces measured
5.84 ms ordinary, 1.42 ms single-row draft and 12.11 ms verification.
Changing the earlier 1,976-node verification to 64, 128 and 512
dispatches per submission measured 12.35, 12.16 and 12.33 ms. Keep
adaptive scheduling given the small differences.

These 12-pair results include all the changes above. Each mode matched
its original baseline IDs, publication sizes and counters. Ordinary
categorical reached EOS at 34 tokens and the other modes produced 96.
Differences across modes are prompt and length dependent. In particular,
MTP still trailed ordinary greedy on this prompt.

| Mode | Original tok/s | Current tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: |
| Ordinary greedy | 126.53 | 139.14 | 44.76 | 728 |
| Ordinary categorical | 123.96 | 144.27 | 45.03 | 274 |
| MTP greedy | 68.74 | 131.76 | 50.80 | 772 |
| MTP categorical | 64.61 | 122.47 | 50.95 | 827 |

## Project and mix multiple stream rows

On the same M5 Ultra, fusing adjacent slices per row took three-row
verification from 1,854 to 1,694 dispatches. Using the flat gated mean
for multi-row inputs reduced that to 1,532. Single-row projection-tail
selection is unchanged. Greedy and categorical MTP retained the original
IDs, publication boundaries and counters across 12 warm pairs.

| Mode | Previous tok/s | Slices tok/s | Both tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| MTP greedy | 131.76 | 134.98 | 137.43 | 50.00 | 741 |
| MTP categorical | 122.47 | 125.04 | 126.77 | 50.08 | 800 |

In separate short traces, three-row GPU time went from 12.11 to 11.86
to 11.46 ms. Across the full 96-token greedy trace, the median was
11.80 ms for three rows, 10.64 ms for two and 1.45 ms for one draft
row. Sum the Metal GPU times per run excluding the two prompt calls.
Discard the first sample containing warmups. Across the remaining 23
runs the median sum was 568 ms (39 target calls and 74 draft calls,
including state refresh). At 200 tok/s, 95 tokens after the first
publication allow 475 ms. At the measured acceptance rate, even with
zero Host overhead, serial GPU work must fall by at least 93 ms.

### Same-build comparison and draft cap

The following untraced rerun includes the final contiguity guard.
Each row is the median of 12 Function samples using the measurement
procedure above. Change only `--spec-draft-max` within MTP. The
controller may use fewer proposals. Counts refer to accepted/proposed
tokens in one request.

| Mode | Cap | Accepted | Verifications | tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary greedy | — | — | — | 144.90 | 43.83 | 700 |
| Ordinary categorical | — | — | — | 143.73 | 44.15 | 274 |
| DFlash2 greedy | 4 | 44/109 | 47 | 51.74 | 47.46 | 1884 |
| MTP greedy | 2 | 56/73 | 39 | 138.36 | 50.02 | 737 |
| MTP greedy | 3 | 64/86 | 30 | 147.30 | 49.80 | 695 |
| MTP greedy | 4 | 67/101 | 28 | 120.07 | 50.11 | 841 |
| MTP categorical | 2 | 52/71 | 41 | 128.04 | 50.05 | 792 |
| MTP categorical | 3 | 12/30 | 14 | 93.58 | 50.75 | 350 |

All greedy runs produced identical 96-token sequences. With the
same seed, categorical runs stopped after 34 tokens for ordinary
generation, 96 for cap two and 29 for cap three. Different decoding
schedules consume different draws. Only compare exact outputs within
a mode and cap. These runs check repeatability and dispatch parity,
not statistical equivalence of the distributions. The small greedy
lead at cap three on one prompt does not justify a global default.

A diagnostic trace splitting each single-row draft dispatch into its
own command buffer placed the BF16 vocabulary projection first
(0.89 ms median over 104 calls). It reads 248,320 × 2,048 two-byte
weights per row. Command buffer splitting changes scheduling, so
these isolated timings cannot be added to predict end-to-end latency.

## Recommended chat sampling profiles

Use both profiles from the [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
when comparing chat generation. Keep the raw completion above for
regression checks. These are benchmark settings, not runtime defaults.

| Profile | Reasoning effort | Temperature | Top-p | Top-k | Min-p | Presence penalty | Repetition penalty |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | high | 1.0 | 0.95 | 20 | 0 | 0 | 1 |
| Non-thinking | off | 0.7 | 0.80 | 20 | 0 | 1.5 | 1 |

For this single text turn with no tools, use the following rendered
GGUF prompt with `--raw`. Substitute the effort and append `</think>`
immediately after `<think>` only for off. Do not include a trailing newline.

```text
<|im_start|>system
Reasoning effort is set to {effort}.<|im_end|>
<|im_start|>user
Explain how a CPU cache works. Include a concrete example and discuss the trade-offs between cache size, latency, and hit rate.<|im_end|>
<|im_start|>assistant
<think>
```

Use the same model revision and measurement procedure as above with
`--stream --max-context 256 --max-new-tokens 96 --seed 42 --no-greedy --top-k 20`.
For high add `--temperature 1 --top-p 0.95 --presence-penalty 0`.
For off add `--temperature 0.7 --top-p 0.80 --presence-penalty 1.5`.
Min-p and repetition penalty use their neutral defaults. NXRT counts
prompt and generated history for presence, then applies top-k, top-p
and temperature. Match these conventions as well as the hardware,
precision and prompt when comparing other runtimes. Throughput counts
all generated tokens including reasoning, excluding the first publication.

### Before history-aware verification (8c9a33b55)

On the same M5 Ultra and Q4_K_M build, every profile emitted 96 tokens
per request. Thinking runs stayed inside the reasoning span. These are
generation rates, not times to a complete answer. Values are medians of
12 warm Function runs. The inline and function dispatches agreed on
token IDs, publication boundaries and speculation counters within each
configuration. Sampled outputs may differ between configurations.

| Profile | Requested MTP cap | Accepted/proposed | Verify calls | tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | — | — | 0 | 134.77 | 90.73 | 795.64 |
| Thinking | 2 | 55/73 | 39 | 128.96 | 107.88 | 844.83 |
| Thinking | 3 | 56/97 | 39 | 114.04 | 107.35 | 940.43 |
| Non-thinking | — | — | 0 | 127.95 | 92.37 | 834.60 |
| Non-thinking | 2 (fallback) | 0/0 | 0 | 126.25 | 94.96 | 847.44 |
| Non-thinking | 3 (fallback) | 0/0 | 0 | 126.33 | 94.87 | 846.35 |

With thinking enabled, cap three added 24 proposals and one acceptance
without removing a verification. With thinking off, both MTP requests
reproduced the ordinary IDs and publication boundaries with **zero**
proposals. Do not report these rows as speculative throughput.
`native_speculation_plan` required a device-sampleable processor chain
for stochastic verification. The history-dependent presence penalty
was outside the available device sampling transforms.

As a diagnostic only, changing just the off profile's presence penalty
to zero at cap two restored 45 verifications and 48/77 acceptances
(110.73 tok/s). This changes the sampled distribution and is outside
the recommended settings.

### Verification with a presence penalty

A deterministic proposer can now use stochastic verification with a
leading, full-history presence penalty. For row *r*, take the union of
the prompt, committed output and the first *r* proposed IDs. Subtract
the penalty once per unique ID before truncation and temperature
scaling. This includes every proposal for the bonus row. A rejection
discards all later rows and their tentative random draws.

The joined graph uses ONNX `ScatterElements` with additive reduction.
The host supplies padded INT64 indices and FP32 deltas. Three rows of
256 slots cost 9,216 input bytes. Keeping the slot count fixed avoids
creating additional decoder profiles as history grows. A prototype
with power-of-two buckets measured 54.36 tok/s at cap two while
alternating between two widths and two history buckets in a three-entry
cache. Both implementations produced identical IDs, boundaries and counts.

If history plus proposals exceeds 256 tokens or the provider declines
the joined graph, the engine applies the penalty to the returned logits
before verification. The initial token and ordinary steps still use the
host processor chain. Sliding windows and combinations with repetition
or frequency penalties remain outside this optimization.

Repeating the two profiles on the same machine and model with 12 warm
Function samples per configuration gave the following medians. Each
configuration again emitted 96 tokens and agreed with inline dispatch.

| Profile | MTP cap | Accepted/proposed | Verify calls | tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | — | — | 0 | 135.14 | 90.80 | 793.76 |
| Thinking | 2 | 55/73 | 39 | 125.36 | 108.10 | 865.70 |
| Thinking | 3 | 56/97 | 39 | 112.55 | 107.59 | 951.44 |
| Non-thinking | — | — | 0 | 124.90 | 92.27 | 853.06 |
| Non-thinking | 2 | 46/78 | 46 | 102.17 | 110.11 | 1040.16 |
| Non-thinking | 3 | 61/92 | 34 | 104.49 | 112.29 | 1031.09 |

Ordinary decoding and both thinking MTP runs reproduced their previous
IDs, publication boundaries and counters. With thinking off, the two
caps now exercised the proposer. The different draw schedules can yield
different samples. Compare throughput within each profile and include
the proposal counts when interpreting the result.

The first non-thinking MTP measurements overlapped local development
work. With builds and engine tests finished, a second set of 12 warm
runs reproduced the IDs, boundaries and counters. Cap two reached
103.70 tok/s (109.22 ms first publication, 1025.36 ms total), cap three
121.59 tok/s (109.37 ms, 890.65 ms). The first cap-three sample set had
a wide interquartile range of 97.74–112.88 tok/s. The repeat narrowed
to 121.45–121.68 tok/s. Neither set establishes an advantage over
ordinary decoding on this turn.

For a cap-two reference, locally decline the joined selection profile
for presence and bypass standalone device verification on the returned
rows. This keeps the target and draft forwards on Metal and runs the
penalty and stochastic verifier on the CPU. The reference reproduced all
96 IDs, publication boundaries and speculation counters at 107.39 tok/s.
The joined graph therefore saves a logits round trip but was slower
on this sample. In a separate eight-token Metal trace, the joined
three-row target used 9,360 Host input bytes and measured 13.05 ms median
GPU time across 52 calls. A single draft forward measured 1.44 ms.

## Wide boolean mask reductions

For a large contiguous FP32 vector produced by casting a boolean mask,
Drift can compute a maximum over complete tiles and then over their
maxima. The cast proves that every input is exactly zero or one, so the
extra reduction preserves the result. General FP32 maxima retain their
existing evaluation order.

Using the raw greedy completion and cap two above, a six-token timing
run reduced the median GPU duration of a single draft from 1.421 ms to
1.341 ms and three-row verification from 11.463 ms to 11.239 ms. Each
measurement covers 104 single drafts and 52 verification calls. The
96-token benchmark with timing disabled went from 137.96 to 140.09 tok/s
(738.55 to 728.07 ms total). IDs, publication boundaries and 56/73
acceptances over 39 verification calls matched. These small differences
do not establish a speedup across devices or prompts.

With the recommended chat sampling profiles and cap two, thinking
measured 130.27 tok/s and non-thinking 105.30 tok/s. Both reproduced
the earlier token IDs, publication boundaries and acceptance counts.

## Sharing scatter indices within an output slice

For last-axis FP32 ScatterElements with matching outer dimensions and
complete four-channel slices, Drift reads each index once per slice.
All four destinations share the index stream. The first slice in each
row reports invalid indices, so status storage takes four floats per
row regardless of row width. Updates to duplicate destinations retain
their order.

In the eight-token non-thinking cap-two trace, three-row verification
took 12.757 ms with the previous scatter, 12.465 ms with shared indices
and 12.261 ms with per-row status (52 calls per variant). These times
include the target forward and sampling. They do not measure scatter
in isolation. All three traces used 9,360 Host input bytes per block.

The 96-token non-thinking benchmark used the recommended settings above.
Each before/after pair reproduced token IDs, boundaries and proposal
counters. Values are medians of 12 warm Function runs.

| MTP cap | Accepted/proposed | Before tok/s | After tok/s | After first publication ms | After total ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 46/78 | 105.30 | 107.80 | 109.05 | 990.66 |
| 3 | 61/92 | 124.34 | 128.00 | 108.46 | 850.56 |

An ordinary decode control on the parent build measured 128.35 tok/s,
92.48 ms to first publication and 831.93 ms total. Its interquartile
range (127.90–128.77 tok/s) overlaps the optimized cap-three interval
(127.83–128.30 tok/s). The scatter change improved both speculative
configurations. Ordinary decoding still finished earlier on this turn.

## Paired FP32 projection

A wide transposed projection and a scalar sigmoid gate can share one
dispatch. Each subgroup computes either four wide outputs or one scalar.
The scalar used only eight lanes for loads. Using all 32 for independent
float4 dots and broadcasting them in increasing K order keeps its serial
sum. Unrolling the companion wide loop exposes additional loads while
retaining its lane-local accumulation order.

With individual dispatch timing enabled in a window of the three-row
graph, two sampled instances took 28 and 27 microseconds before the
change and 12 microseconds each after it. Changing only the scalar or
unrolling the wide loop by eight in isolation left both near 28
microseconds. Baking the inner extent into the shader was unnecessary.
Individual dispatch timing adds submission overhead and is excluded from
the throughput measurements.

For the raw greedy cap-two benchmark the parent and candidate both
accepted 56/73 proposals in 39 calls. Throughput rose from 139.90 to
145.95 tok/s and total time fell from 729.03 to 700.24 ms. The paired
kernel applies to multi-row verification. Ordinary decode can use a
different fusion and should be measured separately.

Without the per-dispatch instrumentation, the six-token greedy trace
measured 10.659 ms for the three-row target (52 calls) and 1.337 ms for
a single draft (104 calls). The chat runs used the recommended profiles,
96 new tokens and the same warm measurement protocol.

| Profile | MTP cap | Accepted/proposed | tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking | 2 | 55/73 | 135.45 | 107.63 | 808.77 |
| Thinking | 3 | 56/97 | 119.66 | 107.39 | 901.41 |
| Non-thinking | 2 | 46/78 | 111.48 | 109.82 | 961.89 |
| Non-thinking | 3 | 61/92 | 132.00 | 108.89 | 827.97 |

All four runs matched the IDs, publication boundaries and counters from
the corresponding earlier runs. At cap three the non-thinking result
exceeded the earlier ordinary rate by 2.8%, but total time improved by
only 3.96 ms because the first publication took longer. This comparison
is specific to one prompt, seed, model revision and device.

## Adaptive verification and ordinary cooldown

Keep a bounded cache of joined selection profiles for all adaptive
widths plus one ordinary step. At draft cap four the controller can
propose one, three or four tokens, requiring target profiles of two,
four and five rows. After repeated rejection the controller can run
a single row. A three-entry cache could evict a verifier on cooldown
and subsequently rebuild the decoder graph during generation.

Capacity now follows the controller's maximum number of distinct widths
plus one. A given session can retain one more compiled profile. Entries
are created lazily, still require state alias authorization, and can be
evicted when policies change. The cache does not reserve a dedicated
entry for a particular model. The extra retained memory depends on the
provider and graph. Peak memory was not measured.

For a same-build comparison of the three decode strategies, the
following measurements use the paired projection above. Greedy uses
the raw completion. The two chat profiles use their rendered prompts
and recommended sampling settings. Each cell is a separate run of 12
warm Function samples, in tok/s. For MTP use the indicated draft cap.
For DFlash2 use the Q8_0 sidecar above with cap four.

| Profile on bf42a4b18 (three cache entries) | Ordinary | MTP 2 | MTP 3 | DFlash2 4 |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 146.51 | 145.95 | 154.15 | 52.80 |
| Thinking | 136.53 | 135.45 | 119.66 | 35.46 |
| Non-thinking | 127.79 | 111.48 | 132.00 | 82.53 |

With the non-thinking profile the presence penalty routes ordinary
steps through the host chain, so the one-row joined profile does not
compete with verification. This provides a control for the cache
change. Greedy and thinking can both use joined ordinary selection.

With the same Drift build, increasing the joined profile bound from
three to four gave the following DFlash2 cap-four results. Each run
matched all 96 token IDs, publication boundaries and proposal counts
from its three-entry baseline. The non-thinking change is within run
variation. The greedy and thinking improvements are consistent with
avoiding graph recompilation. The measurements include all request work
and do not directly count compiler invocations.

| Profile | Accepted/proposed | Verify calls | Before tok/s | After tok/s | After first publication ms | Before total ms | After total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 44/109 | 47 | 52.80 | 91.68 | 47.77 | 1846.24 | 1084.07 |
| Thinking | 44/116 | 47 | 35.46 | 87.87 | 99.17 | 2779.32 | 1179.77 |
| Non-thinking | 47/122 | 48 | 82.53 | 82.77 | 101.31 | 1250.59 | 1248.94 |

## Balanced short Q8_0 projections

With five input rows, two four-row tiles previously computed eight
dot products per output column and discarded three. Two three-row
tiles compute six and discard one. This reuses the K-format projection
geometry, preserves the number of weight passes and leaves the FP32
accumulation order unchanged. The change affects five, six and nine
rows. One through four rows keep their existing geometry.

On the M5 Ultra with the same raw greedy prompt, use MTP cap four,
11 generated tokens and `NXRT_SPEC_DYNAMIC_K=0` to isolate full-width
verification. Across 78 five-row calls per build, median GPU time fell
from 15.678 ms on 2a13e06e5 to 14.217 ms. Two-row suffix calls went
from 9.645 to 9.692 ms (52 each). A prototype using a single five-row
tile for wide projections measured 14.294 ms. These diagnostics include
Metal timing and submission counts can vary across runs.

With adaptive width restored and timing disabled, the two three-row
tiles gave 130.28 tok/s versus 125.31 for greedy MTP cap four. Median
total time fell from 807.74 to 779.01 ms, with 67/101 accepted across
28 verification calls. Cap three remains faster on this prompt.

For adaptive DFlash2 cap four with the same Q8_0 sidecar, the results
below use 12 warm Function samples per profile. In all four adaptive
comparisons, the 96 token IDs, publication boundaries and counters
matched each profile's baseline. Small differences can reflect run
variation. These results do not predict a gain for narrower caps.

| Profile | Before tok/s | After tok/s | After first publication ms | After total ms |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 91.68 | 92.60 | 47.05 | 1075.03 |
| Thinking | 87.87 | 88.96 | 98.98 | 1166.84 |
| Non-thinking | 82.77 | 85.91 | 100.34 | 1206.40 |

## Separate gate and up subgroups for routed Q4_K

On multi-row projections outside the binned GEMM path, two 32-lane
subgroups can share one four-column output slice. One computes the gate
and the other computes the up projection. This halves the number of
live dot accumulators per lane at the cost of a second activation read,
one 16-byte shared vector and a barrier. Both subgroups have the same
route, including the skip decision. Only one lane writes a skipped slice.
The lane-to-weight assignment, FP32 accumulation and SwiGLU are unchanged.
At that revision, single-row execution kept both banks in each subgroup.

In a separate diagnostic with per-dispatch timing, two sampled routed
gate kernels took 42.5 and 41 microseconds on the combined path. A
split prototype measured 35 and 33.5 microseconds on the same kernels.
With only graph timing enabled, the six-token greedy cap-two trace
measured 10.381 ms per three-row verification (52 calls), down from
10.659 ms. The median single draft remained 1.337 ms (104 calls).
A separate trace of the combined path timed the vocabulary projection
at 0.469 ms for one row and 0.475 ms for three.

The following 96-token runs use the protocol above without timing
instrumentation. The baseline is the paired projection build with the
same widths. The intervening five-row optimization leaves these decode
widths unchanged. Prefill and cache behavior can still differ.

| Profile | Before tok/s | After tok/s | After first publication ms | After total ms |
| --- | ---: | ---: | ---: | ---: |
| Ordinary greedy | 146.51 | 146.64 | 43.56 | 691.34 |
| MTP 2 greedy | 145.95 | 148.67 | 49.40 | 688.39 |
| MTP 3 greedy | 154.15 | 156.73 | 49.62 | 655.86 |
| MTP 2 thinking | 135.45 | 137.38 | 108.02 | 799.89 |
| MTP 2 non-thinking | 111.48 | 108.51 | 109.91 | 985.89 |

Each run reproduced all token IDs, publication boundaries and counters
for its own baseline. Ordinary greedy is effectively unchanged. The
non-thinking result was lower, with a wide 107.87–113.32 tok/s
interquartile range.
A repeat with the same CLI and Q8_0 tile policy on both sides gave
110.76 tok/s combined and 108.62 split. Treat this as a possible
regression for this workload.

### Group adjacent recurrent state slices

Each 32-lane subgroup handles one four-channel value slice of the
recurrent state. Consecutive slices access neighboring vectors in the
same state row. In the greedy cap-two trace, changing the number of
subgroups per workgroup gave these median verification times across
52 calls per run.

| Subgroups | 1 | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three-row GPU ms | 10.538 | 10.381 | 10.223 | 10.166 | 10.165 |

The selected geometry uses up to eight subgroups, limited by the number
of value slices and device support for 256 threads. Devices supporting
only the existing 128-thread geometry use at most four. Each subgroup
still reduces over the same key lanes. The final build measured
10.194 ms per three-row verification and 1.333 ms per single draft.

With both subgroup changes the 96-token greedy MTP runs measured
146.40 tok/s at cap two and 155.98 at cap three. The interquartile
ranges were 142.60–149.93 and 151.86–156.08 tok/s. The cap-two chat
runs measured 138.23 tok/s thinking and 109.82 non-thinking. Each
matched the baseline IDs, publication boundaries and proposal counts.
The shorter three-row GPU time did not consistently translate to
higher end-to-end throughput than splitting the banks alone.

### Parallel TopK for short batches

For two to four rows with at least 65,536 effective columns and K in
4–64, use the same three-stage merge as for a single wide row. At four
rows the two first-stage buffers hold 256 KiB in total, up from 32 KiB.
The middle stage adds 16 KiB. Each row has its own keys and indices.

On the eight-token non-thinking cap-two diagnostic, time each dispatch
in the final 96 dispatches and sum the TopK stages within each call.
The median across 52 calls went from 342 microseconds with 16 splits
and two stages to 192 with 64 splits and three stages, and 142 with
128 splits and three stages. Each trace reproduced the baseline.
These measurements include profiling overhead. A separate scatter
prototype reduced that dispatch from 107 to 42 microseconds but
saved only 0.071 ms per verification in a graph trace. The following
runs retain the existing scatter implementation.

With all three changes enabled, the recommended chat profiles gave the
following results on MTP. Each row uses the same 96-token prompt setup
and 12 warm Function measurements as the earlier table. The comparison
uses the paired projection baseline. Before and after results are from
separate processes. All token IDs, publication boundaries and proposal
counts matched within each row.

| Profile | Cap | Accepted/proposed | Verify calls | Before tok/s | After tok/s | After first publication ms | After total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | 2 | 55/73 | 39 | 135.45 | 140.36 | 107.66 | 784.71 |
| Thinking | 3 | 56/97 | 39 | 119.66 | 123.38 | 107.31 | 877.63 |
| Non-thinking | 2 | 46/78 | 46 | 111.48 | 115.47 | 109.83 | 931.83 |
| Non-thinking | 3 | 61/92 | 34 | 132.00 | 136.85 | 109.26 | 804.08 |

On this turn the higher cap saved 12 verifications with thinking off.
With thinking on it saved none. This does not establish the best cap
for other prompts. Even the faster greedy trace remains 0.194 ms over
the 10 ms target for three rows.

## Reuse order keys in fused expert routing

The single-row Q4_K gate computes an ordered integer key for each
probability once and reuses it across ranks. After the subgroup chooses
the maximum key and lowest matching index, it clears that key and
assigns the slot an index beyond the last expert. That index keeps a
consumed slot behind any valid zero key. The arithmetic for probabilities
and normalized weights is unchanged.

With the same M5 Ultra setup and ordinary greedy completion, one run
measured 147.71 tok/s (interquartile range 147.52–147.76), followed by
146.31 (146.15–146.45) with the original shader. Total request times
were 686.74 and 692.88 ms respectively. A separate prototype that
stopped selecting after the workgroup found its own expert measured
142.01 and 142.49 tok/s in two runs. The early exit was discarded.

Both recommended ordinary chat runs reproduced the prior token IDs and
publication boundaries. Thinking measured 136.95 tok/s (90.69 ms first
publication, 784.43 ms total) and non-thinking 128.96 (92.18 ms,
828.53 ms). The baseline table uses a different process for each
measurement. These small differences may reflect system load.

The next greedy repeat with reused keys measured 147.34 tok/s
(147.30–147.42), 43.61 ms to first publication and 688.33 ms total.
Both greedy runs matched the original sequence and publication sizes.

## Read token-major heads directly in recurrent attention

The paired L2 kernel can read Q and K from separate token-major
buffers, including a mix of flat and already split heads. Linear
attention can also address V through a private head transpose and
reshape. The shader selects the physical head within each token.
These changes preserve the reduction order and keep exposed views
available to their other consumers.

With the same M5 Ultra setup, the six-token greedy MTP cap-two trace
gave these medians over 52 target and 104 single-draft calls. GPU time
excludes host work. None of these runs changed the proposal counts,
tokens or publication boundaries.

| Layout | Three-row graph nodes | Three-row GPU ms | Single draft GPU ms |
| --- | ---: | ---: | ---: |
| 0476027a1 | 1,534 | 10.224 | 1.332 |
| Direct Q and K | 1,474 | 9.952 | 1.340 |
| Direct Q, K and V | 1,444 | 9.918 | 1.328 |

The final trace meets the 10 ms and 2 ms GPU targets. The three-row
margin is only 0.082 ms. The difference between the two optimized
layouts is small enough that timing variation may explain some of it.

For 96-token generation, compare the earlier 6df925054 runs with each
layout in separate processes. All six cases reproduced their respective
token IDs, publication boundaries and proposal counters with both
layouts. First publication and total time are for the full change.

| Profile | MTP cap | Before tok/s | Q/K tok/s | Q/K/V tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 2 | 148.63 | 152.08 | 152.16 | 49.27 | 673.63 |
| Greedy | 3 | 158.68 | 157.29 | 160.82 | 49.31 | 640.15 |
| Thinking | 2 | 140.36 | 142.03 | 141.27 | 107.98 | 780.26 |
| Thinking | 3 | 123.38 | 123.51 | 124.68 | 107.71 | 870.02 |
| Non-thinking | 2 | 115.47 | 117.07 | 114.41 | 110.04 | 940.17 |
| Non-thinking | 3 | 136.85 | 138.03 | 138.11 | 109.08 | 796.54 |

The non-thinking cap-two run was slower than both comparisons. A
repeat with the same plugin and matching output measured 117.58 tok/s
(interquartile range 116.58–117.62), 109.78 ms to first publication
and 917.50 ms total. The first run had a 113.63–114.68 tok/s range.
Treat this case as variable. The best greedy result still falls 19.6%
short of 200 tok/s.

## Reuse the packed convolution input in single-token attention

The fused convolution and recurrent attention kernel reads only the
first Q/K/V channels from its input. For a private leading Slice and
unit-axis Transpose, bind the full projection directly. Keep the
convolution weights and history sized to the consumed prefix. The
single-token graph dropped from 598 to 568 nodes in a separate
instrumented six-token run.

The table compares ordinary generation at 0476027a1 with the packed
input change on top of 49680b99d. The earlier multi-row change can
also affect prompt processing. The prototype and final build differ
in validation of the wider input on replay. Each used the same
96-token protocol with tracing disabled. The last two columns refer
to the final build.

| Profile | Before tok/s | Prototype tok/s | Final tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 147.71 | 149.01 | 148.41 | 43.41 | 683.51 |
| Thinking | 136.95 | 138.15 | 137.53 | 90.42 | 781.26 |
| Non-thinking | 128.96 | 128.81 | 128.73 | 92.24 | 829.95 |

All three profiles matched their original tokens and publication
boundaries in both runs. The non-thinking interquartile ranges overlap
(128.46–129.40 before and 128.61–129.25 after). The dispatch reduction
gave a small improvement on greedy and thinking in these runs. Ordinary
greedy still needs to save about 1.18 ms per token to reach 180 tok/s.

## Ordinary decode latency budget at b3f418a07

Repeat the M5 Ultra greedy measurement without speculation. For a
diagnostic run only, set `NXRT_DRIFT_METAL_TIMING=1` and generate 32
tokens. Each of the 24 warm runs (12 pairs) has 31 single-token calls
after the prompt. Filter to the last 744 records for the 568-node
graph. The medians below combine both dispatch strategies.

| Scope | Median ms per call |
| --- | ---: |
| GPU execution | 5.808 |
| Metal encoding, including port binding | 0.258 |
| Port binding alone | 0.066 |
| Wait for completion | 5.848 |
| Readback | 0.018 |
| Drift graph run, excluding outer bind and publication | 6.172 |
| Outer Drift bind | 0.038 |
| Outer Drift publication | 0.001 |

Encoding can overlap execution. Waiting includes GPU work. Do not sum
these measurements. At 180 tok/s the entire interval must fit within
5.556 ms. In this trace GPU execution alone exceeds that by 0.252 ms.
Removing even all port binding would leave the GPU over budget.

With tracing disabled, restore 96 tokens and use the same raw prompt
and warm Function medians. Each variant matched the baseline tokens,
publication boundaries and counters. The fixed ranges use
`NXRT_DRIFT_METAL_DISPATCHES_PER_RANGE`. All shader experiments used
adaptive ranges.

| Experiment | Decode tok/s | Interquartile range |
| --- | ---: | ---: |
| Unmodified adaptive, repeat | 149.12 | 148.77–149.33 |
| Fixed 32 dispatches | 142.93 | 140.89–148.20 |
| Fixed 64 dispatches | 148.82 | 148.65–149.28 |
| Fixed 256 dispatches | 142.02 | 132.95–145.90 |
| Unroll the paired Q8 block loops by two | 147.89 | 147.64–148.16 |
| One subgroup per paired Q8 and half workgroup | 142.86 | 138.49–143.04 |
| Fused routing with two gate/up subgroup pairs | 149.47 | 149.37–149.55 |
| Fused routing with four gate/up subgroup pairs | 149.44 | 149.32–149.58 |

The last two variants broadcast one expert ID per workgroup and
exchange one FP32 vector per pair through shared memory. The baseline
computes both projections within each subgroup. The largest observed
gain was 0.35 tok/s, smaller than the difference between baseline
processes (148.41 and 149.12). Keep the existing single-token kernel
and adaptive scheduler. These experiments give no evidence about
changing the existing multi-row kernels.

### Output projection and split-K checks

On the same ordinary greedy setup, a separate six-token run isolated the
last 55 dispatches by submitting each individually. Across 130 calls
the final 2,048 by 248,320 Q8_0 projection took a median 0.469 ms. The
13 dispatches after it summed to 0.071 ms of individual medians.
Submission overhead and the different run length preclude subtracting
these numbers directly from the 32-token trace.

A narrow 8,192 by 260 projection took about 8 microseconds. Assigning
one scalar output to each 256-thread workgroup reduced this to about
7 microseconds. The prototype wrote through the raw output pointer.
It matched the model's 96 token IDs, boundaries and counts on greedy
and both recommended chat profiles but failed the biased MatMul
reference. Preserve the shader output write used by linked operations.

Two pairs of columns in a 512-thread workgroup with a vector write
passed the reference and measured 149.20 tok/s (148.78–149.29) on
ordinary greedy. The interval overlaps the earlier 149.12 tok/s
baseline. Keep the original kernel. To check future changes, run the
ignored Metal test `metal_v5_whole_graph_q8_short_and_multirow_projection`.
It compares against unpacked dots with and without bias, including
a partial split-K iteration and a padded final column slice.

### Connected proposals after the projection and recurrent fusions

Repeat the same-binary comparison after the kernel changes, using the
raw greedy prompt and both recommended chat profiles above. Set
`--spec-type mtp --spec-draft-max K` with the BF16 sidecar. Compare
`NXRT_DEVICE_TOKEN_LOOP=0` and `NXRT_DEVICE_TOKEN_LOOP=K` for each cap.
Keep adaptive width enabled. Each row uses two processes with the same
binary, 12 warm Function samples apiece, alternating with Inline.
Rates exclude the first publication. Times are medians in ms.

| Cap | Profile | Off → enabled (tok/s) | First publication | Total | Accepted |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2 | Greedy | 152.19 → 156.89 | 49.22 → 49.50 | 673.80 → 655.09 | 56/73 |
| 2 | Thinking | 142.44 → 147.20 | 107.42 → 108.05 | 774.90 → 753.28 | 55/73 |
| 2 | Non-thinking, fallback | 114.52 → 115.14 | 110.24 → 110.46 | 940.55 → 935.56 | 46/78 |
| 3 | Greedy | 161.15 → 166.61 | 49.17 → 49.25 | 638.68 → 619.43 | 64/86 |
| 3 | Thinking | 125.27 → 130.04 | 107.90 → 108.15 | 866.04 → 838.85 | 56/97 |
| 3 | Non-thinking, fallback | 138.37 → 138.65 | 109.02 → 109.14 | 795.53 → 793.66 | 61/92 |

All pairs matched 96 IDs, publication boundaries and proposal counts.
The cap-two Thinking baseline was repeated after a competing build
(112.76 tok/s, IQR 105.31–119.73). The isolated pair above had IQRs
141.95–142.72 and 147.05–147.41. At this revision both non-thinking
rows still used separate proposals because of presence processing.
Their small differences give no evidence for the connected path.
Cap three gained 3.39% on greedy and 3.81% on Thinking, where the
lower acceptance fraction still made cap two faster overall.

In a separate six-token greedy timing run, the three proposals plus
four-row verification ran in a single 1,703-node graph with 19 command
buffers and median GPU time 15.389 ms across 26 calls. This includes
proposal work. Compare standalone verification timings separately.
The graph shares proposal weights and exposes only the anchor state
and tentative IDs alongside target outputs. Keep this opt-in while
cold profile cost, memory pressure and longer contexts remain untested.

### Connected verification with a leading presence penalty

The same non-thinking profile can now run proposals and verification
together. The graph receives the unique history IDs once, plus one
row of flags per verification position and the penalty. It appends the
proposal IDs on device. Row r counts just the first r proposals, then
subtracts the penalty once per positive count. Padding at token zero
and the final sentinel have zero flags. The original limit of 256
history plus proposal tokens still applies.

Repeat the previous 96-token non-thinking comparison with Drift at
d923f2b5c and the connected presence graph. The count graph before
the shared-index change measured 117.45 tok/s at cap two and 137.26 at
cap three. That run used a separate CLI build before a verifier
placement refactor. The following pairs use the same binary and plugin.

| Cap | Off → connected (tok/s) | Off IQR | Connected IQR | First publication ms | Total ms | Accepted |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 117.49 → 120.73 | 117.32–117.62 | 120.67–120.86 | 109.66 → 109.38 | 918.20 → 896.33 | 46/78 |
| 3 | 138.34 → 142.43 | 137.80–138.54 | 142.23–142.56 | 108.77 → 108.87 | 795.95 → 776.02 | 61/92 |

Token IDs, publication boundaries and acceptance counters matched each
cap's separate baseline. Ordinary non-thinking measured 128.51 tok/s
and 831.18 ms total, so only cap three beat ordinary generation here.

In separate six-token runs, the 1,765-node graph covering three
proposals and verification took a median 16.020 ms of GPU time over
26 calls, down from 16.884 ms before the shared-index change. A variant
that used maximum instead of counting flags measured 16.033 ms with
the updated plugin. These short traces include scheduling changes.
They do not isolate the scatter kernel or measure standalone verification.

### Ordinary sampling with explicit history

Repeat both recommended profiles at 8d298ec04 and with the single-row
history binding. Use the same Drift plugin, `NXRT_DEVICE_TOKEN_LOOP=0`
and no speculation. The ordinary forward can bind the same full-history
presence transform with zero proposals. A single bonus row consumes
one draw. If the provider returns logits, apply the host chain to that
same row. The prompt and histories above 256 tokens retain host selection.

| Profile | Before → after tok/s | Before IQR | After IQR | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Non-thinking | 128.51 → 135.44 | 127.99–128.95 | 135.33–135.57 | 92.18 → 90.96 | 831.18 → 792.46 |
| Thinking | 137.95 → 138.11 | 137.91–138.17 | 138.03–138.26 | 90.48 → 90.41 | 779.16 → 778.35 |

Both matched their original 96 IDs and publication boundaries.
Non-thinking improved 5.39%. Thinking does not use the new path and
its interquartile ranges overlap. Separate six-token non-thinking
traces had 130 single-token calls each. Median GPU time increased from
5.965 to 6.354 ms, graph size from 556 to 612 nodes, and host input
from 40 to 3,128 bytes. Both had five median command submissions and
zero explicit output copies. The new path avoids host processing of
the full score row on eligible steps. This does not establish a
reduction in bus traffic on unified memory.

### Split K for medium-width Q8_0 projections

Use the [sampling benchmark](qwen4-sampling.md) at 5971641fd and
replace only the release Drift plugin. For a single tile of two to
four rows, allow split K up to 512 four-column slices. At 128 or more
32-element blocks, allow four subgroups across that range. Keep the
existing eight-subgroup choice for narrow, deep projections and check
the device thread limit before each split. Multiple tiles and wider
outputs expose more independent work. Single-row decoding is unchanged.
Changing the FP32 reduction order can affect rounding.

Reproduce the [separate GPU timing check](qwen4-sampling.md#separate-gpu-timing-check)
with the connected loop disabled. Each run measures 48 warm three-row
verification calls. In the initial sweep, reordering Q8 loads for reuse
measured 10.026 ms median and using two subgroups per workgroup for
unsplit projections measured 9.955 ms. Two routed Q4_K gate variants
using wider loads or vector shifts both exceeded 10.1 ms. Retaining
the old four-subgroup cutoff while expanding the two-subgroup range
measured 9.869 ms. Only the expanded multirow split with the higher
four-subgroup cutoff is included here.

| Plugin | Median ms | p95 ms | Maximum ms | Above 10 ms |
| --- | ---: | ---: | ---: | ---: |
| Before | 9.965 | 10.060 | 10.083 | 10 |
| After | 9.848 | 9.965 | 9.980 | 0 |
| After repeat | 9.800 | 9.890 | 9.924 | 0 |
| Before repeat | 9.928 | 10.011 | 10.055 | 5 |

For end-to-end measurements, restore 96 tokens, turn off tracing and
set the connected loop limit to the MTP cap. Compare the median of 12 warm Function
samples per configuration with the pinned baseline above. Each run
matched the corresponding IDs, publication sizes and proposal counters.

| Profile | Cap | Before → after tok/s | After first publication ms | After total ms |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 2 | 156.62 → 157.10 | 49.30 | 653.95 |
| Greedy | 3 | 165.24 → 169.30 | 49.12 | 610.13 |
| Thinking | 2 | 146.83 → 148.07 | 107.85 | 749.42 |
| Thinking | 3 | 130.38 → 132.33 | 107.25 | 825.22 |
| Non-thinking | 2 | 120.80 → 122.11 | 109.50 | 887.26 |
| Non-thinking | 3 | 142.17 → 145.04 | 108.90 | 763.54 |

### Distribute Q4_K down projections across a subgroup

Compare a1bd9386c with the updated release plugin using the
[sampling benchmark](qwen4-sampling.md). Each 32-lane subgroup
works on four columns for one selected expert at a time. Four adjacent
lanes read two code words each from the same pair of sub-blocks.
The new FP32 subgroup sum changes the reduction order. Shared Q8_0
work still uses its own subgroup and the final sum over experts keeps
the coefficient order. A smaller workgroup processes more selections
per subgroup.

For the [GPU timing check](qwen4-sampling.md#separate-gpu-timing-check)
use 48 warm three-row calls per process. The prototype used one
subgroup per expert without checking for smaller workgroups.
The final build applies the device limits.

| Down projection | Median ms | p95 ms | Maximum ms | Above 10 ms |
| --- | ---: | ---: | ---: | ---: |
| Original, eight lanes | 9.862 | 9.973 | 10.026 | 2 |
| Sixteen lanes | 9.819 | 9.929 | 9.959 | 0 |
| Full subgroup, prototype | 9.752 | 9.835 | 9.937 | 0 |
| Full subgroup, prototype repeat | 9.716 | 9.825 | 9.856 | 0 |
| Full subgroup, final | 9.747 | 9.864 | 9.929 | 0 |

A different mapping assigned eight lanes per column and kept the
original accumulation order. Its two runs had 14 and 2 calls above
10 ms. Applying the adjacent-lane mapping to the gate projection
instead gave 144.28 tok/s on ordinary greedy. The original measured
149.50. Separate experiments with concurrent Metal encoding, scalar
half-weight dots in the paired projection and splitting Q8_0 dots up
to 4,096 output columns measured 146.42, 148.91 and 149.01 tok/s.
None of these changes are included.

Use 96 tokens with tracing off for the end-to-end checks. Repeat
the a1bd9386c baseline for each configuration. Keep adaptive widths
on and set the connected loop limit to the MTP cap where applicable.
Each row shows warm Function medians. Compare exact token IDs,
publication sizes and counters within each row.

| Profile | MTP cap | Before → after tok/s | After first publication ms | After total ms |
| --- | ---: | ---: | ---: | ---: |
| Greedy | — | 151.05 → 151.49 | 43.06 | 670.26 |
| Greedy | 3 | 173.46 → 175.23 | 49.05 | 591.20 |
| Thinking | — | 139.89 → 140.56 | 89.99 | 765.84 |
| Thinking | 2 | 153.17 → 154.46 | 108.20 | 723.14 |
| Thinking | 3 | 136.88 → 136.46 | 108.20 | 804.54 |
| Non-thinking | — | 137.22 → 138.65 | 90.47 | 775.60 |
| Non-thinking | 2 | 127.36 → 127.25 | 109.68 | 856.51 |
| Non-thinking | 3 | 149.80 → 150.45 | 109.18 | 741.18 |

All eight comparisons matched the 96 IDs, publication boundaries
and counters. MTP chat varied from −0.31% to +0.84%. In particular,
the two slower configurations should not be counted as improvements.
System variation matters at this scale. The unchanged greedy MTP
baseline itself moved from 169.28 to 173.46 tok/s between processes.
In the separate final GPU trace, 96 warm single-token BF16 drafts
measured 1.344 ms median and 1.378 ms p95. At the observed greedy
rates, reaching 180 ordinary and 200 MTP tok/s would require saving
another 1.05 and 0.71 ms per generated token respectively.

### Published recurrent state with one downstream reader

Repeat the [dependent token transition](#dependent-token-transitions)
test on M5 Ultra. Compare 59cf8ff1f with the updated plugin.
Use the same [chat profiles and prompts](qwen4-sampling.md) without
speculation. Set `NXRT_DEVICE_TOKEN_LOOP=2` on both builds. A state
that is also a graph output can retain its flat layout if its sole
reader accepts that layout as the past state. Each transition still
has independent storage for its published state.

For the timing diagnostic set `NXRT_DRIFT_METAL_TIMING=1` and request
32 greedy tokens. Each of the 24 warm requests uses 15 two-step calls
and one final single-token call after the prompt. The table covers only
the 360 paired calls. GPU timing excludes host work. Graph run time
includes the wait for completion.

| Median per pair | Before | After |
| --- | ---: | ---: |
| Metal graph nodes | 1,214 | 1,153 |
| Output copy dispatches | 61 | 0 |
| Command submissions | 10 | 10 |
| GPU ms | 12.238 | 11.712 |
| Encoding ms | 0.561 | 0.473 |
| Graph run ms | 12.724 | 12.157 |

Turn off timing and restore 96 tokens. Report 12 warm Function medians
for each profile, alternating with Inline. Times are in ms.

| Profile | Before → after tok/s | First publication | Total |
| --- | ---: | ---: | ---: |
| Greedy | 147.43 → 154.11 | 50.13 → 48.31 | 694.86 → 664.65 |
| Thinking | 137.31 → 144.49 | 94.92 → 94.89 | 787.32 → 752.44 |
| Non-thinking | 138.18 → 138.10 | 90.48 → 90.46 | 778.28 → 778.35 |

Each profile matched its original IDs and publication sizes. In separate
12-token traces, thinking used 120 warm paired calls with no output copy
dispatches plus 24 single calls. Non-thinking with the presence penalty
used 264 single calls and no pairs. Its throughput difference was within
the variation of repeated samples.

With the updated plugin and the loop disabled, greedy measured 151.56
tok/s, 42.93 ms to first publication and 669.87 ms total. Pairing saved
5.22 ms overall but delayed first publication by 5.38 ms. The window
remains opt-in. A separate 32-token connected greedy MTP trace at cap
three still had five output copy dispatches on the 1,731-node graph.

### Two-step presence sampling

Repeat the preceding experiment with the release CLI rebuilt before
and after the engine change. Both builds use the c38dcc6f4 plugin.
Set `NXRT_DEVICE_TOKEN_LOOP=2`. For a leading full-history presence
penalty, share the prefix across both calls. Include the pending ID in
the membership counts. On step one it is already in the prefix. On
step two it is the safe token selected by the first call. Check counts
for positivity so a duplicate incurs the penalty just once. The second
result is provisional until its history, penalty, draw, policy, seed,
cursor and state version match. Both histories must fit 256 tokens.

With 12 non-thinking tokens and Metal timing enabled, 24 warm requests
went from 264 single forwards to 120 pairs and 24 final single calls.
The 1,217-node paired graph used ten median submissions and zero output
copy dispatches. Median GPU time was 12.702 ms per pair. The extra
history inputs and feedback were part of the claimed graph.

With timing disabled and 96 tokens, non-thinking improved from 138.04
to 142.52 tok/s (12 warm Function samples per process, interquartile
ranges 138.01–138.10 and 142.30–142.55). First publication took
90.47 → 96.57 ms. Total time fell from 778.64 to 763.81 ms.
The first build of this change measured 142.13 tok/s before a cache
predicate cleanup. Thinking, which already used the paired graph,
measured 144.46 tok/s compared with 144.49 in the previous section.
Both chat profiles reproduced their original 96 IDs, one-token
publication sizes and counters. These checks cover a single seed.

### Direct convolution history commit after partial acceptance

Repeat the [seed sweep](qwen4-sampling.md#sensitivity-to-the-sampling-seed)
with the f76cec046 release CLI and the updated build. Both use the
c38dcc6f4 Drift plugin. Run caps two then three for the baseline,
then three and two for the update. Use the two recommended chat
profiles, 96 generated tokens and the same 12 seeds. Disable tracing.

On partial acceptance the convolution history contains the retained
suffix of the checkpoint followed by the accepted input rows. Borrow
both sources and write directly to the exclusive state buffer. This
removes the temporary history vector, intermediate tensor and staged
copy for each convolution. The host still handles this commit.

| Profile | MTP cap | Function tok/s | First publication ms | Total ms | Median paired saving ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking | 2 | 135.15 → 142.45 | 108.37 → 108.35 | 811.24 → 775.15 | 34.63 |
| Thinking | 3 | 136.27 → 144.68 | 108.29 → 108.36 | 805.72 → 764.62 | 41.36 |
| Non-thinking | 2 | 130.95 → 138.61 | 109.80 → 109.78 | 835.09 → 795.56 | 41.02 |
| Non-thinking | 3 | 120.44 → 129.26 | 109.55 → 109.62 | 898.05 → 844.64 | 54.49 |

Function throughput increased for all [48 matched cases](conv-history-commit.csv).
The CSV records Function timings in ns and the first dispatch of each pair.
Each pair agreed on IDs, publication sizes and all speculation counts.
The final column takes the median of per-seed differences. To reduce
the effect of compiling new shapes, also compare only the second
dispatch for each seed, alternating Inline and Function. Median savings
in table order were 36.05, 41.03, 39.98 and 54.04 ms. These measurements
cover one question and do not establish a general advantage over
ordinary sampling.

Repeat the raw greedy completion at cap three with the seed sweep
disabled. The 12 warm Function samples measured 173.96 → 183.61 tok/s,
49.19 → 49.23 ms to first publication and 595.21 → 566.66 ms total.
Both builds accepted 64 of 86 proposals over 30 verifications and
matched all IDs, publication sizes and counters.

In a separate Thinking cap-three trace at seed 42, local wall timers
around the original single-forward phases measured 59.62 ms in commit
and 0.86 ms preparing shared outputs across the verification calls.
An experimental ONNX Gather and Where selected the accepted recurrent
plane in the connected graph. Even with flat trajectory outputs, the
extra GPU work largely offset host savings. This experiment was dropped.

### Subgroup TopK for small candidate lists

Repeat the [connected chat profiles](qwen4-sampling.md#connected-chat-profiles-after-the-two-step-sampling-change)
on M5 Ultra using the 723cb5f63 CLI, the c38dcc6f4 plugin and then the
updated plugin. With tracing disabled and seed 42, compare 12 warm
Function requests per configuration. Both ordinary and MTP use
`NXRT_DEVICE_TOKEN_LOOP=2` here. Each request generated 96 tokens.

| Profile | Strategy | Function tok/s | First publication ms | Total ms |
| --- | --- | ---: | ---: | ---: |
| Thinking | Ordinary | 143.73 → 145.34 | 95.43 → 95.95 | 756.46 → 749.42 |
| Non-thinking | Ordinary | 141.21 → 142.98 | 95.73 → 96.40 | 768.83 → 760.61 |
| Thinking | MTP 2 | 160.04 → 161.19 | 108.31 → 108.34 | 701.92 → 697.63 |
| Non-thinking | MTP 2 | 134.83 → 135.46 | 109.80 → 109.84 | 814.32 → 811.17 |

All four configurations reproduced their IDs, publication sizes and
speculation counts. The measured changes are small. The 32-lane sort
doubles the number of blocks in the first two stages to 256 and 16
while halving the number of ranks per block. Four rows still need
256 KiB and 16 KiB respectively for keys and indices. A prototype
with 512 first-stage blocks measured 145.29 tok/s for ordinary Thinking.

For a separate diagnostic, repeat the dispatch in
`metal_v5_topk_rolling_large_channels_matches_reference` 51 times with
248,320 unmasked columns, K of 20 and Metal timing enabled. Discard
the first call per shape. Across two runs per kernel the
single-row GPU medians fell from 170–189 to 120 microseconds. Three
rows took 326–328 versus 151–229 microseconds. Four rows varied from
179–181 to 120–247 microseconds, with no consistent improvement.

Repeat MTP at cap three with the [12-seed sweep](qwen4-sampling.md#sensitivity-to-the-sampling-seed)
and loop limit three, running the updated version first. All 24 pairs
matched IDs, publication sizes and counters. Thinking went from 144.98
to 145.17 tok/s with seven wins, too close to infer a stable improvement.
Non-thinking went from 129.20 to 129.74 tok/s with twelve wins. Median
paired total savings were 1.15 ms and 4.08 ms respectively. These rates
include verification calls with different row counts.

### Reuse all prewarmed verification widths

On M5 Ultra, compare 88c7b4c5e with a change to the Engine transient
output pool. Use the [chat sampling workloads](qwen4-sampling.md#workloads)
with the same release Drift Metal plugin, BF16 MTP, draft cap four and
`NXRT_DEVICE_TOKEN_LOOP=4`. Adaptive proposals of one, three and four
require two, four and five verification rows. Two spare sizes per
port can repeatedly displace the third. Keeping up to the width ladder
limit costs up to one extra idle backing per transient port. These
backings remain charged to the memory budget and reclaimable under
pressure. Persistent state and caller-owned outputs keep a single spare.

Run the baseline first with seed 42. Medians over 12 warm Function
requests of 96 tokens each include 95 tokens after first publication.

| Profile | Accepted/proposed | tok/s before → after | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: |
| Thinking | 54/110 | 110.88 → 128.01 | 108.26 → 108.30 | 964.81 → 850.34 |
| Non-thinking | 49/118 | 102.85 → 116.59 | 109.91 → 109.98 | 1033.67 → 925.05 |

Run the updated engine first for the [12-seed sweep](qwen4-sampling.md#sensitivity-to-the-sampling-seed).
Function medians rose from 117.73 to 128.92 tok/s for Thinking and
108.72 to 120.50 for Non-thinking. All 24 pairs improved, with median
paired request savings of 83.77 and 86.59 ms respectively. IDs,
publication sizes and speculation counts matched in both experiments.
Cap four still trailed the cap-three medians above. The extra spare
targets three distinct sizes and offers no expected gain when the
same two sizes alternate.

### Single-row router fusion ablation

Use 0a5c98c58 and the ordinary greedy workload above with
`NXRT_DEVICE_TOKEN_LOOP=2`. For the first release plugin build, skip
the single-token `matched_rg` discovery loop in `routed_experts.rs`
to keep the normalized TopK router separate from Q4_K SwiGLU. Reuse
the same CLI and native Metal backend for the standard plugin.

| Router | Function tok/s | Interquartile range | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: |
| Separate | 148.03 | 147.89–148.06 | 49.86 | 691.58 |
| Fused | 153.90 | 153.74–154.01 | 49.81 | 667.24 |

The two 12-request runs matched IDs, publication sizes and counters.
Despite repeating route selection across workgroups, the fused path
was 4.0% faster in this run. Keep it for eligible single-row projections.
This experiment does not cover multi-row verification.

### Tile projection and gated stream mean across short rows

Compare the release plugin at eeae6ab0f with the fused version using
the same M5 Ultra, CLI and native Metal backend. For private projections
into four streams with aligned depth up to 256, one 128-thread workgroup
now loads four columns per stream for up to four rows and reduces the
gated residuals directly. The intermediate FP32 projection no longer
needs a separate output. Four rows use 256 bytes of shared memory for
stream contributions. Observable projections stay separate.

Repeat the [six-token GPU check](qwen4-sampling.md#separate-gpu-timing-check).
Exclude the first two requests per configuration. Across 48 three-row
verification calls the dispatch count fell from 1,444 to 1,363 per call.
GPU median and p95 went from 9.781 and 9.891 ms to 9.629 and 9.798 ms.
An intermediate build fusing only half projections measured 9.743 ms
at 1,403 dispatches. The final single-row draft median was 1.342 ms
across 96 calls, unchanged to three decimal places.

For untraced runs use the [sampling workloads](qwen4-sampling.md#draft-width-after-transient-buffer-reuse).
Greedy uses 12 warm repetitions at cap three and a loop limit of three.
For each chat profile compare 12 seeds with the corresponding cap and
loop limit. Report Function medians and count throughput wins against
the same seed.

| Profile | Cap | tok/s before → after | Total ms before → after | Wins |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 3 | 183.27 → 184.54 | 567.46 → 563.83 | — |
| Thinking | 2 | 143.39 → 143.46 | 771.15 → 770.74 | 11/12 |
| Thinking | 3 | 144.86 → 146.33 | 764.64 → 757.63 | 11/12 |
| Non-thinking | 2 | 139.37 → 140.31 | 791.79 → 787.12 | 12/12 |
| Non-thinking | 3 | 129.75 → 130.97 | 842.14 → 835.37 | 11/12 |

Each configuration preserved IDs, publication sizes and speculation
counts. The chat baseline comes from the earlier width sweep, so
process-to-process variation can affect small differences. The greedy
interquartile ranges overlapped. These measurements preceded the final
workgroup admission check, which leaves the shader unchanged.
A repeat with that check enabled retained 1,363 dispatches and matched
the baseline outputs. Verification median and p95 were 9.624 and
9.728 ms, with a draft median of 1.343 ms.

### Read private stream slices in their consumers

For a short projection tile, the projection and writeback kernels
can each read their own part of the same row. The projection computes
the division and optional Swish in registers. Writeback reads the four
trailing gates from the current row. Keep the separate slice dispatch
for observable outputs or unused trailing columns.

Repeat the preceding M5 Ultra measurements using the preceding tile
results as the baseline. With the row fix at f55f2f6e4 and this fusion,
three-row verification dropped from 1,363 to 1,283 dispatches. Across
48 warm calls the GPU median fell from 9.624 to 9.437 ms and p95 from
9.728 to 9.537 ms. A variant caching the transformed inputs in
workgroup memory took 9.439 ms. Use the register implementation to
avoid the extra barrier. The single draft median remained 1.343 ms.

| Profile | MTP cap | Function tok/s before → after | Total ms before → after |
| --- | ---: | ---: | ---: |
| Greedy | 3 | 184.54 → 186.11 | 563.83 → 559.63 |
| Thinking | 2 | 143.46 → 146.14 | 770.74 → 758.39 |
| Thinking | 3 | 146.33 → 148.04 | 757.63 → 749.96 |
| Non-thinking | 2 | 140.31 → 141.52 | 787.12 → 781.54 |
| Non-thinking | 3 | 130.97 → 132.50 | 835.37 → 826.86 |

All 48 chat comparisons improved and each matched its earlier IDs,
publication sizes and counters, as did the 12-repeat greedy run.
The measurements use separate processes and a single prompt per mode.
Ordinary greedy with loop limit two measured 153.20 tok/s before and
153.12 after, with overlapping interquartile ranges of 152.54–153.29
and 152.98–153.21. The ordinary runs also matched outputs.

### Combining short mixed projections

For the same M5 Ultra setup, a prototype put the wide Q8_0 and narrow
half projections into one dispatch for two to four rows. It assigned
eight subgroups per workgroup, with each subgroup computing one Q8_0
slice or the entire group reducing one half slice. The three-row
verification graph dropped from 1,283 to 1,253 dispatches.

| Profile | MTP cap | Function tok/s before → after | Faster seeds |
| --- | ---: | ---: | ---: |
| Thinking | 2 | 146.14 → 146.75 | 10/12 |
| Thinking | 3 | 148.04 → 147.38 | 0/12 |
| Non-thinking | 2 | 141.52 → 141.23 | 6/12 |
| Non-thinking | 3 | 132.50 → 131.43 | 0/12 |

All 48 paired chat runs reproduced token IDs, publication boundaries
and speculative counters. Greedy cap three measured 186.11 versus
186.47 tok/s with overlapping interquartile ranges. The cap-three
regressions in both chat modes rule out adopting the fusion on this
evidence. Each configuration was measured in a separate process.

Repeat the six-token GPU timing check in baseline, fused, fused,
baseline order. The 48 warm three-row calls per process measured
9.415, 9.409, 9.377 and 9.413 ms at the median. The first pair
differed by just six microseconds. The dispatch reduction gave little
benefit even for that isolated workload.

Two other ordinary greedy variants also stayed out. Removing a
single-row projection barrier gave 153.26 tok/s versus 153.12 with
overlapping interquartile ranges. Giving four subgroups the work of
eight in the expert down projection measured 152.75 tok/s.

### Stop routing after the requested rank

Repeat the [ordinary router comparison](#single-row-router-fusion-ablation)
with the release plugin from the [chat sweep](qwen4-sampling.md#chat-sampling-after-short-projection-and-stream-fusions)
as the control. On M5 Ultra, the first workgroup of the first expert
still selects all ranks and publishes normalized coefficients and IDs.
The other groups can stop after finding the expert they project.
For eight routes that cuts the average number of rank searches from
eight to about 4.5 per group, excluding the one table writer.

| Ordinary greedy | Function tok/s | Interquartile range | Total ms |
| --- | ---: | ---: | ---: |
| Full selection | 152.96 | 152.49–153.09 | 670.62 |
| Full selection repeat | 152.50 | 151.97–152.55 | 672.95 |
| Early stop | 154.28 | 153.96–154.35 | 666.02 |
| Early stop repeat | 154.08 | 153.99–154.19 | 666.05 |
| Early stop with wider mixture admission | 153.72 | 153.68–153.81 | 667.07 |

Each row uses 12 warm Function samples. The first two early-stop runs
preceded the staging change for mixtures with more than eight routes.
All greedy runs matched tokens, publication boundaries and counters.
Selecting experts independently in each subgroup to avoid a barrier
measured 152.73 tok/s. Storing the winner separately and breaking
before updating the key array measured 153.59 tok/s.

Greedy connected MTP cap three went from 186.11 to 186.56 tok/s
(559.63 to 558.36 ms total), with the same 64 acceptances from
86 proposals and 30 verification calls. These small differences
come from separate processes on one prompt.

Use the same ordinary loop and the two recommended sampling policies
with seeds 42–53. All 24 pairs reproduced IDs and publication sizes.
The earlier prototype measured 145.28 and 143.34 tok/s respectively,
winning 8 and 4 seeds. Differences of a few tenths of a token per
second varied between processes.

| Final build | Function tok/s before → after | Total ms before → after | Faster seeds |
| --- | ---: | ---: | ---: |
| Thinking | 145.06 → 145.60 | 750.17 → 747.84 | 11/12 |
| Non-thinking | 143.44 → 143.83 | 758.41 → 756.18 | 10/12 |

Applying the nibble masks to whole Q4_K words before converting them
to byte vectors measured 153.75 tok/s (153.66–153.86) on ordinary
greedy. This overlaps the final build's range. Keep the byte masks.

### Read the previous recurrent state before convolution

In the single-step gated readout, the previous state addresses depend
only on the row, key position and value slice. Load those vectors before
the optional convolution and its workgroup barrier. The same registers
then hold decayed state. Keep the readout, updates and normalization
in FP32 and keep the original reduction order.

Repeat the preceding M5 Ultra comparison against 77e651d83 with the
same release CLI, prompt, loop settings and 96-token limit. Each chat
row compares 12 seeds using the recommended parameters. Greedy uses
12 warm Function samples. These figures precede the key-width check
cleanup, which does not change the model's tile counts.

| Mode | Function tok/s before → after | First ms before → after | Total ms before → after |
| --- | ---: | ---: | ---: |
| Ordinary greedy | 154.13 → 155.37 | 48.24 → 48.31 | 664.74 → 659.72 |
| Ordinary Thinking | 145.60 → 146.60 | 95.37 → 95.18 | 747.84 → 743.42 |
| Ordinary Non-thinking | 143.83 → 145.01 | 95.88 → 95.80 | 756.18 → 751.32 |
| Greedy MTP cap three | 186.56 → 186.83 | 49.25 → 49.13 | 558.36 → 557.59 |

All token IDs, publication sizes and speculative counts matched for
each workload. All 24 ordinary chat pairs improved. The MTP interquartile
ranges overlapped. In separate ordinary greedy processes, repeating
the early load gave 154.82 tok/s. Computing the per-head decay and
update factors once alongside convolution and broadcasting them via
workgroup memory gave 154.59 alone and 155.14 with the early load.
Keep only the independent state reads.

After unifying the width checks, ordinary greedy measured 155.07 tok/s
(IQR 154.90–155.17) with identical tokens. In a separate instrumented
six-token run without the device loop, time individual dispatches
144–223 of the 568-dispatch forward. Discard the first ten calls and
compare 120 calls at recurrent dispatches 144, 156, 168, 195, 207 and
219. Their median GPU times went from 13 µs each to 12, 11, 11, 12,
11 and 11 µs respectively. Separate submissions change scheduling,
so these timings only diagnose the kernel.

### Rank a short row of local indices directly

In ordinary sampled decoding the second TopK restores token order
before the inverse CDF. A single thread scanned 20 candidates for
each of 20 ranks. The surrounding INT64 to FP32 round trip was exact
under the existing bound, but cost two dispatches. Reuse the subgroup
sort on the low words of proven local indices and emit both INT64
outputs directly. Rows above 32 retain the previous implementation.

On M5 Ultra, repeat the preceding 96-token chat comparison against
the early-load control. The 12 Thinking seeds went from 146.60 to
147.23 tok/s (first 95.18 → 95.20 ms, total 743.42 → 740.55 ms).
Non-thinking went from 145.01 to 145.43 (first 95.80 → 95.87 ms,
total 751.32 → 749.27 ms). Throughput improved in 22 of 24 paired
Function runs. Tokens and publication boundaries matched throughout.

With individual dispatch timing on a separate six-token run, the
Thinking cast, sort and cast medians were 5, 16 and 5 µs and the
Non-thinking medians were 6, 17 and 5 µs. The integer sort took 6 µs
in both runs (130 observations each). Forward dispatch counts fell
from 591 to 589 and 612 to 610. A prototype parallelizing only the
FP32 sort took 8 and 7 µs for that operation and achieved 146.78 and
144.92 tok/s end to end. Keep the integer path only.

### Write token-major convolution results into channel slices

Repeat the [MTP comparison](qwen4-sampling.md#where-the-greedy-mtp-time-goes)
on M5 Ultra with the same CLI and native backend. Use the 3c17a6cd3
plugin as control. Compare 96-token connected cap three with timing
disabled and the separate six-token cap-two GPU trace. Chat uses
seeds 42–53 with the two recommended policies. Each throughput
figure is the median of 12 warm Function samples.

The convolution already writes a vector per token and channel slice.
When three aligned last-axis slices partition the private output,
select the destination and local offset at the write. Sort by channel
offset to preserve output bindings even if consumers occur in a
different order. Leave the history calculation and FP32 arithmetic
unchanged. Exposing the intermediate, adding a reader or overlapping
slices keeps the original graph boundary.

The first version used this layout at all lengths. Three-row
verification fell from 1,283 to 1,193 dispatches, 11 to 10 command
buffers and 9.427 to 9.301 ms median GPU time across 48 calls. The
95th percentile fell from 9.531 to 9.409 ms. The BF16 draft median
was 1.341 ms. In the same trace, 16-row prefill slowed from 41.551
to 42.265 ms. Connected greedy went from 184.31 to 187.65 tok/s
with first publication at 49.84 ms versus 49.14 and total time
556.08 ms versus 564.75.

With this layout at all lengths, Thinking went from 147.06 to
148.07 tok/s and Non-thinking from 132.16 to 132.86, improving
23 of 24 pairs. Tokens, publication boundaries and acceptance
counts matched throughout. These workloads have a longer prompt
than the greedy trace.

Swapping the token and channel thread axes still took 42.265 ms
for prefill and 9.360 ms for verification. Limit the new layout to
two through four rows. With this limit, prefill took 41.632 ms,
the draft 1.344 ms and three-row verification 9.284 ms (p95 9.434,
maximum 9.603 across 48 warm calls). The 90 fewer dispatches
come from three copies across each of 30 layers.

| Connected MTP | Control tok/s | Short slices tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 184.31 | 186.20 | 49.14 → 49.32 | 564.75 → 559.43 |
| Thinking | 147.06 | 148.24 | 108.42 → 108.26 | 754.43 → 749.41 |
| Non-thinking | 132.16 | 132.72 | 109.70 → 109.80 | 828.10 → 825.46 |

Greedy throughput IQR moved from 184.05–184.74 to 185.79–186.74.
The same 64 of 86 proposals were accepted across 30 steps.
Throughput improved in 12 of 12 Thinking pairs and 8 of 12
Non-thinking pairs. Token IDs, publication boundaries and counters
matched the control. The small Non-thinking difference warrants
remeasurement on other prompts.

### Copy independent recurrent planes in parallel

Repeat the preceding M5 Ultra connected cap-three runs, keeping the
77038ecb2 Drift plugin fixed. Use the earlier CLI as control. An
eight-second CPU sample during warm greedy completion caught 163
samples inside the serial recurrent trajectory copy. This happens
on partial acceptance when the live state must move to an earlier
row. A separate Q4_K experiment grouping two adjacent output slices
per gate workgroup left three-row GPU time at 9.284 ms. Keep the
existing gate.

Before changing any recurrent plane, borrow the accepted rows and
check the exclusive destinations. Keep the shared buffers and copy
the FP32 bytes directly. Use the existing CPU task runtime with a
minimum grain of 4 MiB based on the smallest plane. Small batches,
nested calls and single-worker execution stay serial. All copies
finish before state publication. This still moves data through the
CPU and does not affect ordinary decoding.

A prototype using four scoped threads gave 187.78 tok/s. Reuse the
runtime's worker budget to avoid creating threads per commit. Compare
the default with a separate process using `NXRT_CPU_TASK_THREADS=1`
on the same updated executable. This setting applies process-wide.

| Connected MTP | Control tok/s | Parallel tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 186.20 | 187.69 | 49.32 → 49.06 | 559.43 → 555.33 |
| Thinking | 148.24 | 149.28 | 108.26 → 108.55 | 749.41 → 744.98 |
| Non-thinking | 132.72 | 134.86 | 109.80 → 109.76 | 825.46 → 814.42 |

Each of the 24 paired chat runs improved throughput. Median paired
total savings were 4.39 ms for Thinking and 9.86 ms for Non-thinking.
Token IDs, publication boundaries and acceptance counts matched
throughout. These are 96-token requests on one prompt per profile.

The updated greedy executable measured 187.01 tok/s with one worker
(IQR 186.81–187.42), between the default runs at 187.69 (187.42–188.78)
and 188.53 (188.29–189.01). The gain over the earlier CLI includes
changes to how rows are prepared as well as run-to-run variation.

### Interleave short convolution histories in one pass

Repeat the preceding 96-token M5 Ultra connected MTP comparison with
the 741c91212 CLI as control. The same CPU sample caught 62 samples
in convolution history reconstruction, including 33 inside the copy
routine or its call stub. Partial acceptance retains a suffix of each
channel's checkpoint and appends accepted token rows in channel order.

For records up to 16 bytes, specialize on record width and the number
of appended words. Copy the retained suffix and transpose the updates
in a single pass over channels. Preserve FP32 bit patterns even for
unaligned destinations. Longer histories keep the original loops.
This changes host commit work only. The three-row GPU trace measures
a different part of the request.

| Profile | Control tok/s | Interleaved tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 187.69 | 189.88 | 49.06 → 49.18 | 555.33 → 549.62 |
| Thinking | 149.28 | 150.65 | 108.55 → 108.40 | 744.98 → 739.30 |
| Non-thinking | 134.86 | 135.94 | 109.76 → 109.83 | 814.42 → 808.70 |

Throughput improved in all 24 [paired chat cases](qwen4-history.csv).
The median of the paired total savings was 5.73 ms for Thinking
and 5.24 ms for Non-thinking. All token IDs, publication sizes and
speculation counters matched between the two MTP builds. A prototype
that copied retained columns individually gave 188.30 greedy tok/s.

A second greedy run gave 189.75 tok/s, followed by a control at
190.43. The repeat control for Thinking reached 151.03 and for
Non-thinking 135.37. Against this control the updated path won
9/12 and 7/12 pairs respectively, saving a median paired 1.88 and
0.19 ms in total time. The median of paired differences can disagree
with the difference of medians. These runs do not establish a
consistent end-to-end speedup. The CSV uses `control` and `repeat`
for the old CLI before and after the updated `interleaved` run.

To isolate the copy, compile the two loop bodies with Rust 1.100.1
and `-O` in separate non-inlined functions. Time 30 consecutive
layers of 8,192 channels and three history words, with disjoint
preallocated byte slices and the destination passed through
`std::hint::black_box`. Alternate order, discard two warmup pairs
and take the median of 40 pairs. For one, two and three accepted
rows the batch took 498 → 97, 564 → 64 and 177 → 48 µs respectively.
This excludes tensor validation and other state updates.

On the updated CLI, repeat ordinary decoding with loop limit two.
Use the same 96-token workload and seed schedule. Greedy matched
the MTP IDs. Changing the proposal schedule changes random draws
in sampled decoding, so the chat runs can generate different text.
Compare strategies on the same seeds without requiring equal outputs.

| Profile | Ordinary tok/s | MTP tok/s | Ordinary total ms | MTP total ms | MTP throughput wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 155.21 | 189.88 | 661.62 | 549.62 | — |
| Thinking | 146.90 | 150.65 | 742.78 | 739.30 | 8/12 |
| Non-thinking | 144.50 | 135.94 | 753.16 | 808.70 | 1/12 |

Ordinary first publication took 49.61, 96.07 and 95.67 ms respectively.
The Non-thinking workload still favors ordinary decoding at this cap.
The comparison covers one prompt per profile. At 189.88 tok/s the
95 tokens after first publication take about 500 ms. Reaching 200
requires saving another 25 ms in this interval.

### Filter sparse channel scatter indices across a subgroup

Use the [history comparison](qwen4-history.csv) CLI at 9a45ce233 and
the same M5 Ultra Metal backend. The leading presence penalty scatters
flags into a vocabulary-sized count tensor. In the three-row verifier,
259 shared indices address 248,320 channels per row. The old shader read
all 259 indices for every four channels.

When FP32 rows consist of complete 128-channel tiles and the device
supports 32-lane subgroups, each lane can check one index for the
whole tile. Start at 32 indices and limit the update length to one
eighth of the channel count. Each matching lane contributes a distinct
bit. Visit the bits from low to high to preserve the original order
for duplicate updates. Each lane still owns its four output channels.
Invalid indices participate in the error reduction without writing a
value. Shared indices still use separate update rows.

For a diagnostic, use eight generated tokens, Non-thinking seed 42,
cap two, loop two and Metal timing. In the profiling backend, submit
dispatches 336 through 405 individually in graphs over 1,000 nodes.
Use groups of 112 outside that window. Check shader source and serial
order at dispatch 362 of 1,427 and 385 of 1,450. Drop two warmups
per graph. Across 48 calls the scatter GPU median fell from 116 to
31 µs and p95 from 135 to 35 µs. Individual submissions add overhead.

Disable tracing for throughput. Use 96 tokens, seeds 42–53 and the
recommended chat settings. Compare the preceding CLI runs and a
second control with the original plugin, running ordinary then MTP
after the updated plugin ran MTP then ordinary. Each cell is the
median of 12 warm Function samples.

| Non-thinking | Original tok/s | Updated tok/s | Repeat control tok/s | Paired wins vs repeat | Median paired total saving vs repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 144.50 | 145.33 | 145.10 | 8/12 | 0.95 ms |
| MTP cap three | 135.94 | 137.21 | 136.72 | 11/12 | 4.36 ms |

After expanding test coverage and editing shader comments, the final
MTP run reached 137.74 tok/s for Non-thinking (109.75 ms to first
publication, 798.71 ms total). It beat the repeat control on 12/12
seeds. Thinking reached 151.88 tok/s versus the earlier 150.65, but
does not use this presence penalty. Treat that difference as evidence
of run variability. The end-to-end effect is small and Non-thinking
still favors ordinary decoding. All matched comparisons reproduced
IDs, publication boundaries and acceptance statistics.

### Ordinary decode time budget on M5 Ultra

Use the [sampling comparison](qwen4-sampling.md#reproduce-the-comparison)
with CLI 9a45ce233, plugin a95e77316 and the Qwen4-35B-A3B Q4_K_M target.
Select only ordinary greedy with 96 tokens, context 128 and the raw
capital prompt. Override the script's ordinary loop setting with
`NXRT_DEVICE_TOKEN_LOOP=2` and enable `NXRT_DRIFT_METAL_TIMING=1`.
Keep adaptive command buffer sizing. See the [12 warm Function
samples](qwen4-ordinary-timing.csv).

For each Function record, take the 47 two-step invocations (1,153 graph
nodes) and the final single step (568) since the preceding prefill
(1,626). Exclude the prefill. Compute wall time between first and last
publication. Sum `gpu_ms` across those 48 calls. For each call, subtract
`gpu_ms` from `encode_ms + wait_ms + read_ms` to estimate the remaining
Metal time. Subtract the entire timed Metal interval from wall time to
estimate the outside residual. GPU duration sums command buffer timings.
Encoding overlaps execution, so adding encoding directly to GPU time
would double count work. Residuals include tracing and scheduling costs.

| Interval | Median ms for 95 tokens |
| --- | ---: |
| First to last publication | 613.83 |
| GPU command buffers | 564.63 |
| Remaining Metal time | 20.02 |
| Outside timed Metal calls | 29.19 |

Medians are independent. The traced rate was 154.77 tok/s. Dividing 95
by the GPU time alone gives 168.25 tok/s with this dispatch schedule.
At 180 tok/s the same interval allows 527.78 ms. Even if all residual
time disappeared, the GPU portion would need to shrink by 36.85 ms.
With residuals unchanged the required saving is about 86 ms.

With tracing off, a Q4_K down projection prototype decoded one column's
scale and minimum per lane and exchanged four FP32 coefficients among
four neighboring lanes via `simd_shuffle`. It measured 154.84 tok/s
against 155.34 for the control. In the [separate timing check](qwen4-sampling.md#separate-gpu-timing-check)
with the Q8_0 draft head, 48 three-row verification calls measured
9.441 vs 9.399 ms median. A second experiment omitted column clamps
in aligned gate and down projections. Its ordinary greedy rates were
155.78, 156.07, 155.01 and 155.09 tok/s in control, prototype,
prototype, control order. Both experiments matched their controls on
greedy IDs, publication sizes and counters. Neither showed a repeatable
gain. Keep the original kernels.

### Parallelize fused residual writeback and grouped RMS normalization

At the maximum supported width of 2,048 FP32 values, the fused kernel
used 128 threads per stream. Each thread carried four vectors across
the reduction. A complete 512-vector tile can instead give each thread
one vector. Require support for 512 threads and 64 bytes of shared
memory for 16 subgroup sums. Smaller tiles and limited devices keep
the 128-thread traversal. All lanes participate in the barrier even
when their column index is out of range. The new reduction changes the
order of FP32 addition. Check the raw and normalized outputs against
the CPU calculation at widths 16, 516, 2,044 and 2,048 with
`metal_v5_whole_graph_writeback_grouped_rms_and_q8_input_gate`.

On M5 Ultra, use the same CLI, baseline plugin and target as in the
preceding section. Replace only the plugin. Disable timing for the
[sampling comparison](qwen4-sampling.md#reproduce-the-comparison).
Set the device loop limit to two for ordinary decoding and three
for adaptive cap-three MTP. Use 96 tokens, 12 greedy repetitions
and chat seeds 42–53. The MTP controls reuse the last matching
[BF16 and Q8_0 measurements](qwen4-sampling.md#quantize-only-the-draft-output-projection).
All chat MTP runs use the Q8_0 draft head.

| Mode | Decode | Median tok/s before → after | First ms before → after | Total ms before → after | Faster seeds |
| --- | --- | ---: | ---: | ---: | ---: |
| Greedy | Ordinary | 155.41 → 159.96 | 48.68 → 48.50 | 660.26 → 642.20 | — |
| Greedy | MTP BF16 | 191.22 → 192.66 | 49.09 → 48.93 | 545.85 → 542.01 | — |
| Greedy | MTP Q8_0 | 209.84 → 211.66 | 48.22 → 47.96 | 500.84 → 496.87 | — |
| Thinking | Ordinary | 146.32 → 151.05 | 95.77 → 95.19 | 745.08 → 723.94 | 12/12 |
| Non-thinking | Ordinary | 145.42 → 149.61 | 96.53 → 95.90 | 749.98 → 730.96 | 12/12 |
| Thinking | MTP | 162.88 → 165.93 | 107.00 → 107.02 | 690.06 → 679.12 | 12/12 |
| Non-thinking | MTP | 148.11 → 150.94 | 108.41 → 108.53 | 750.06 → 737.99 | 12/12 |

Function and Inline agreed in each configuration. Across builds all
greedy and MTP cases matched IDs, publication sizes and counters.
Ordinary Non-thinking matched all seeds. Ordinary Thinking diverged
on seed 49 at token 85 (one-based). The other 11 seeds matched.
Do not assume bitwise reproducibility across reduction schedules.

The first two ordinary greedy runs of the wider kernel measured
159.94 and 159.69 tok/s. Two controls measured 155.00 and 155.41.
The table uses the second control. Both MTP drafts kept 64 accepted
proposals out of 86 across 30 greedy verification calls. The Q8_0
greedy and GPU timing runs used the prototype with the same shader
on this geometry. The final build also rejects nonpositive widths.

Repeat the [separate GPU check](qwen4-sampling.md#separate-gpu-timing-check)
with the Q8_0 draft head. Across 48 warm three-row calls, the median
fell from 9.399 to 9.185 ms and p95 from 9.450 to 9.300 ms. Single
draft calls measured 0.893 and 0.887 ms median. Runs use separate
processes and one prompt per profile.

Other single-row prototypes kept the original writeback. Recomputing
the Q8_0 stream projection input activation in registers measured
154.48 tok/s. Using a subgroup sum to combine split Q8_0 partials
measured 154.98. Increasing the split from two to four subgroups
on deep projections with 129–512 output slices measured 156.12 and
155.07 against the two controls above. None showed a consistent
advantage.

### Read broadcast operands directly in comparisons and Where

On M5 Ultra, repeat the [sampling comparison](qwen4-sampling.md#reproduce-the-comparison)
with the same 9a45ce233 CLI and the a7944223f plugin as control.
Use the full-width grouped RMS kernel in both plugins. In the updated
plugin each selection operand reads coordinate zero on a singleton
axis and repeats lane zero on a broadcast channel. This avoids tiling
a scalar across 248,320 logits for a comparison. One expanded FP32
operand of this shape occupies 993,280 logical bytes per row. This is
the intermediate size. Peak allocation and DRAM traffic were not measured.

For a separate timing check use Non-thinking, ordinary decoding,
the device loop limit of two, seed 42 without the seed sweep, eight
generated tokens and `NXRT_DRIFT_METAL_TIMING=1`. Exclude both warm-up
requests. Check the last range end against the graph node count.

| Per call | Calls | Dispatches before → after | Median GPU ms | p95 GPU ms |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 24 | 1,826 → 1,826 | 88.333 → 88.386 | 88.495 → 88.508 |
| Two steps | 72 | 1,213 → 1,197 | 11.857 → 11.814 | 12.200 → 12.113 |
| Final step | 24 | 610 → 604 | 5.939 → 5.927 | 6.010 → 5.993 |

Disable tracing for 96 tokens. Keep the preceding section's prompt,
seeds, loop limits and Q8_0 MTP draft head. The controls reuse the
full-width kernel measurements above. Each cell reports the median
of 12 Function requests. Compare rates within each seed.

| Profile | Decode | tok/s before → after | Total ms before → after | Faster seeds |
| --- | --- | ---: | ---: | ---: |
| Thinking | Ordinary | 151.05 → 151.92 | 723.94 → 722.63 | 10/12 |
| Non-thinking | Ordinary | 149.61 → 150.61 | 730.96 → 728.54 | 10/12 |
| Thinking | MTP | 165.93 → 165.65 | 679.12 → 680.76 | 5/12 |
| Non-thinking | MTP | 150.94 → 151.78 | 737.99 → 734.44 | 11/12 |

All 48 pairs matched IDs, publication sizes and counters. Ordinary
greedy measured 159.96 and 159.98 tok/s with identical outputs.
The dispatch reduction is measurable. Throughput differences are
small and the separate process runs do not show a uniform speedup.

Three independent writeback experiments retained the old selection
shaders. A scalar gate measured 159.71 tok/s and preloading scale
vectors measured 160.11. Passing 384 vectors through 6 KiB of extra
shared storage to restore the earlier 128-lane sum order measured
159.92. It reproduced all 12 pre-change ordinary Thinking sequences,
including seed 49, at 150.61 tok/s. These experiments leave the
production writeback unchanged.

### Tile private non-finite checks

Drift can check a row for infinities and NaNs without writing an
absolute value, two Boolean masks and a cast across the entire row.
For a private FP32 comparison against the maximum finite magnitude,
each subgroup checks 256 values by their unsigned magnitude bits.
A 248,320-element row now produces 970 partial flags before the final
maximum. A different threshold, an observable mask or an incomplete
tile keeps the source operations. The sampler and its precision are
unchanged.

Repeat the [sampling comparison](qwen4-sampling.md#reproduce-the-comparison)
with the preceding section's settings and its scalar broadcast build
(`cec8062eb`) as control. Use seeds 42–53 and 96 tokens on M5 Ultra.
Rates exclude the first token. Total latency includes prefill and
completion. Each cell gives the median of 12 Function requests.

| Profile | Decode | tok/s before → after | Total ms before → after | Faster seeds |
| --- | --- | ---: | ---: | ---: |
| Thinking | Ordinary | 151.92 → 152.27 | 722.63 → 719.31 | 9/12 |
| Non-thinking | Ordinary | 150.61 → 151.21 | 728.54 → 724.52 | 12/12 |
| Thinking | MTP | 165.65 → 167.10 | 680.76 → 675.35 | 12/12 |
| Non-thinking | MTP | 151.78 → 153.67 | 734.44 → 726.76 | 12/12 |

All 48 pairs matched token IDs, publication sizes and counters.
With the preceding eight-token Non-thinking timing protocol, the
median for 72 two-step calls fell from 11.814 to 11.780 ms while p95
rose from 12.113 to 12.155 ms. Dispatches fell from 1,197 to 1,187.
The 24 final single steps used 599 instead of 604 dispatches at an
unchanged median of 5.927 ms. Prefill stayed at 1,826 dispatches.
These separate runs show fewer dispatches and small throughput
differences, with no consistent tail latency improvement.

On the separate greedy capital prompt (context 128, 96 tokens),
ordinary throughput measured 159.98 → 160.34 tok/s and Q8_0 draft-head
MTP measured 212.01 → 213.44 tok/s. Both pairs preserved IDs, boundaries
and counters, with 64 of 86 proposals accepted for MTP. Greedy uses
a different graph, so its rate changes do not isolate this fusion.

### Q4_K expert loads and route selection

Use the [ordinary greedy protocol](#ordinary-decode-time-budget-on-m5-ultra)
without tracing, with plugin `c49d9251d` as control. Keep FP32 activation
and dot accumulation. Rebuild only the release plugin for each isolated
change. Each row below is a separate process with 12 warm Function
requests, shown in execution order. All runs preserved token IDs,
publication sizes and counters.

| Change | Median tok/s | Interquartile range |
| --- | ---: | ---: |
| Load four packed gate/up words together | 159.02 | 158.86–159.07 |
| Control | 160.29 | 160.13–160.44 |
| Load two packed down words together | 160.62 | 160.53–160.68 |
| Shift high nibbles in individual bytes | 159.60 | 159.46–159.70 |
| Repeat down pair | 160.61 | 160.34–160.75 |
| Track live router candidates in a bit mask per lane | 160.93 | 160.89–160.99 |
| Control | 160.52 | 160.41–160.63 |
| Extract scales and minima together in a 32-bit word | 159.72 | 159.68–159.81 |
| Repeat router mask | 160.62 | 160.53–160.66 |
| Control | 160.65 | 160.59–160.72 |

The down pair and router mask both overlapped control ranges on
repetition. Keep the original kernels. To check future router changes,
run `metal_v5_whole_graph_router_packed_grouped` on Metal. The widest
case compares fused and standalone routing through the expert output
with 17 equal candidates competing for 16 positions among 1,024 experts.

### Two subgroups per single-row mixed projection

Start from `c5bd1dbd8` and use the same release plugin build, CLI,
M5 Ultra and 96-token ordinary greedy setup as above. The Q8_0 and
BF16/FP16 projections share an activation. Each subgroup computes four
columns independently, so changing the group size preserves both the
dot reduction order and the storage types. Use two subgroups where the
device supports 64 threads, otherwise one.

| Workgroup experiment | Median tok/s | Interquartile range | Total ms |
| --- | ---: | ---: | ---: |
| 64 threads | 161.30 | 161.16–161.35 | 639.33 |
| 128 threads, half bank first | 161.04 | 160.88–161.12 | 639.74 |
| 256 threads | 160.34 | 160.12–160.45 | 641.09 |
| Control, 128 threads | 160.61 | 160.31–160.70 | 642.22 |
| Repeat 64 threads | 161.59 | 161.26–161.72 | 636.41 |
| Control, 128 threads | 160.67 | 160.29–160.89 | 640.30 |

Each row is a separate process with 12 warm Function samples.
All runs matched tokens, publication sizes and counters. Keep the
original bank order. The repeated 64-thread run was about 0.6% faster
than either surrounding control.

For a diagnostic trace use eight greedy tokens with a loop limit of
two. Compare with the [six-token verification trace](qwen4-sampling.md#separate-gpu-timing-check)
using the Q8_0 draft head. In a local profiling build split Metal
command buffers at every dispatch in the zero-based range [144, 224)
for graphs with more than 500 nodes. Use 144 dispatches per buffer
outside the window in those graphs. Identify the shaders by their
source and input sizes. Exclude the first two requests. These isolated
medians include scheduling effects and do not add up to a request time.

| Dispatch | Ordinary, 72 calls × occurrences | Three-row verification, 48 calls × occurrences |
| --- | ---: | ---: |
| Wide Q8_0 input projection | 30 µs × 5 | 36 µs × 2 |
| Q4_K gate and up | 21 µs × 7 | 34 µs × 3 |
| Q4_K down mixture | 12 µs × 7 | 20 µs × 3 |

Only the ordinary wide projection includes the narrow bank. Its median
fell to 29 µs with 64 threads. Its p95 stayed at 30 µs. The two-step
trace median stayed at 11.168 ms. Use untraced runs for throughput.

Repeat the two recommended [sampling profiles](qwen4-sampling.md#reproduce-the-comparison)
with seeds 42–53 and 96 tokens, using the ordinary controls from the
non-finite check experiment. Both policies matched all token IDs and
publication boundaries. These small changes come from separate runs.

| Ordinary profile | Median tok/s before → after | Total ms before → after | Faster seeds |
| --- | ---: | ---: | ---: |
| Thinking | 152.27 → 153.71 | 719.31 → 713.75 | 12/12 |
| Non-thinking | 151.21 → 151.53 | 724.52 → 724.26 | 11/12 |

### Write complementary Q8_0 projection slices directly

A three-row verifier exposes the first slice of a wide projection
for state publication. Reading the prefix in the convolution alone
left both slice dispatches in place. Instead, when two aligned slices
cover all columns and no reader observes the full projection, write
each four-column result directly to the corresponding output. Preserve
both bindings even when the graph lists the tail first. Use the
existing FP32 dot order for two to four rows with more than 512
four-column slices. Other projections keep their original lowering.

Compare the M5 Ultra release plugin at `03e017032` with the new build
using the [separate GPU timing check](qwen4-sampling.md#separate-gpu-timing-check)
and Q8_0 draft head. Use adaptive command buffer sizing and exclude
the first two requests. Thirty eligible projections remove two
dispatches each. The median number of submissions per verification
fell from ten to nine. All 48 warm verification calls stayed below
10 ms in each trace.

| Three-row verification | Dispatches | Median GPU ms | p95 GPU ms | Maximum ms |
| --- | ---: | ---: | ---: | ---: |
| Separate slices | 1,188 | 9.174 | 9.255 | 9.288 |
| Direct writes | 1,128 | 9.077 | 9.142 | 9.214 |

The 96 warm draft calls measured 0.866 ms median in both runs.
The 16-row prefill stayed at 1,664 dispatches and measured 41.257
and 41.240 ms respectively. These intervals exclude host work.

Disable timing and use the [96-token comparison](qwen4-sampling.md#reproduce-the-comparison)
with adaptive MTP cap three and device loop limit three. Use the same
Q8_0 draft head. Each cell gives the median of 12 warm Function
requests. The two chat profiles use seeds 42–53.

| MTP | tok/s before → after | First ms before → after | Total ms before → after | Faster seeds |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 213.75 → 215.61 | 48.03 → 48.14 | 492.51 → 488.95 | — |
| Thinking | 167.59 → 167.89 | 106.83 → 106.87 | 673.78 → 672.71 | 9/12 |
| Non-thinking | 154.16 → 156.11 | 108.18 → 108.16 | 724.74 → 716.45 | 12/12 |

All 24 chat pairs and the greedy comparison matched token IDs,
publication sizes and counters. Greedy accepted 64 of 86 proposals
in 30 verification calls. An earlier build also used a static slice
limit for ordinary unsplit Q8_0 projections. It measured 215.52,
168.46 and 155.68 tok/s respectively. The final change preserves the
original shader for those projections. Small changes, especially for
Thinking, are within the variation between runs.

With the original BF16 draft on the final build, greedy measured
195.45 tok/s (IQR 194.77–195.84), 49.12 ms first publication and
535.14 ms total. That prompt produced the same tokens, publication
sizes and acceptance counts as the Q8_0 head. This comparison does
not establish equivalence for other prompts.

### Where the BF16 draft spends GPU time

On M5 Ultra with Drift Metal at `ed4f8edbf`, repeat the
[separate GPU timing check](qwen4-sampling.md#separate-gpu-timing-check)
with the original BF16 sidecar and Q4_K_M target. For attribution only,
set `NXRT_DRIFT_METAL_DISPATCHES_PER_RANGE=1` and take the median
of each zero-based dispatch in the 77-node graph across all 104 calls,
including warmup. The diagnostic backend also logged kernel input
extents. Individual command buffers change scheduling and introduce
overhead. Use the adaptive run below for whole-call timing.

| Dispatch | Operation | Isolated median µs |
| --- | --- | ---: |
| 69 | Vocabulary projection | 888 |
| 23 | Projection with 8,388,608 packed words | 35 |
| 49, 51, 58 | Routed expert projections | 20, 19, 19 |

The vocabulary matrix spans 248,320 × 2,048 × 2 bytes, or 254,279,680
32-bit words. This matches BF16 storage. Reading the matrix once per
call implies 1.15 TB/s of logical weight traffic at the measured time.
This calculation does not measure DRAM traffic. The
[Q8_0 head experiment](qwen4-sampling.md#quantize-only-the-draft-output-projection)
changes the draft weights and can change acceptance.

Unset the range override. Each row changes one part of the control.
Use 96 warm single-token draft calls per build.

| Build | Dispatches | Median ms | p95 ms |
| --- | ---: | ---: | ---: |
| Control | 77 | 1.313 | 1.349 |
| Reuse local TopK bounds across reshapes for dense experts | 73 | 1.320 | 1.376 |
| Two independent subgroups per routed BF16 workgroup | 77 | 1.312 | 1.340 |
| Two instead of four subgroups per wide unsplit half GEMV | 77 | 1.311 | 1.345 |

The bounds experiment let dense projections read the low INT64 word
directly when a local TopK proved every ID in range. Dispatches 48,
50 and 55 in the control all read the same routes. With timing off,
repeat the preceding 96-token greedy MTP protocol in control, prototype,
control order. Median rates were 194.04, 179.15 and 192.04 tok/s with
BF16 and 211.89, 214.43 and 214.56 tok/s with the Q8_0 head. Within
each triple, tokens, publication sizes and counters matched. The BF16
slowdown in one process needs replication before attributing it to the
change. None of the three experiments established a consistent gain.
Keep the existing kernels and route validation.

### Stream projection scratch and replay

Use the M5 Ultra, Q4_K_M target and
[96-token ordinary protocol](qwen4-sampling.md#reproduce-the-comparison)
with a two-token device loop and the Metal backend from `8f5ef8133`.
A four-stream projection with 256 inputs can cache 64 transformed FP32
vectors alongside four stream sums. The cache costs 1,024 bytes and
one workgroup barrier. The sums occupy another 64 bytes. Recomputing
the input pair in registers removes that first barrier but repeats
the activation in each subgroup.

| Greedy experiment in run order | Median tok/s | Interquartile range |
| --- | ---: | ---: |
| Control | 160.51 | 160.20–160.73 |
| Unroll the mixed projection Q8_0 loop by two | 159.69 | 159.18–160.38 |
| Recompute the half projection inputs | 161.93 | 161.40–162.09 |
| Control | 160.97 | 160.89–161.02 |
| Recompute the half projection inputs | 155.70 | 155.08–157.18 |
| Control | 159.91 | 156.65–161.05 |

Keep caching where it fits. With resource checks in place, the
ordinary greedy run measured 161.12 tok/s (IQR 160.46–161.47).
Thinking and non-thinking measured 153.54 and 151.23 tok/s over
seeds 42–53. All 24 sampled outputs matched the earlier two-subgroup
mixed projection run on token IDs, publication sizes and counters.
These measurements preceded the separate replay fallback and used
the full device budget. They do not establish a speedup.

To exercise smaller budgets, run the Metal replay suite with
`fusion-ablation`. The stream fixtures constrain the advertised
threadgroup storage on a real GPU. They compare the cached and
uncached paths with an exposed gate and reload the same graph with
zero available scratch. This tests resource selection independently
of chip generation.

### Paired routing workgroup experiment

On M5 Ultra at `eeff6b3cf` use the
[paired plugin comparison](qwen4-sampling.md#reproduce-the-comparison)
for ordinary decoding with a device loop limit of two, Q4_K_M and 96
output tokens. Use 12 greedy rounds and seeds 42–53 for each chat
profile. Keep both engines loaded. The first run used an experimental
test option that replaced the Metal path before building the engine
configuration. The reverse run used the general candidate option to
replace the native plugin path in that configuration.

For the candidate, group eight independent output slices per fused
Q4_K router workgroup where 256 threads fit and the bank has at least
eight slices. Each subgroup still owns four columns. The first subgroup
selects the expert once for the workgroup. For a 512-column bank this
reduces selections per routed expert from 32 to 16. Keep the original
four subgroups for standalone projections.

The table reports the median of 12 per-request throughput changes,
always eight relative to four, and the number of faster requests.
Reverse the ratio when the eight-subgroup plugin loads first.

| Profile | Four loaded first | Eight loaded first |
| --- | ---: | ---: |
| Greedy | −0.52% (5/12) | +0.30% (7/12) |
| Thinking | +0.54% (9/12) | +0.08% (10/12) |
| Non-thinking | +0.68% (9/12) | −0.01% (6/12) |

All 72 pairs agreed on IDs, publication sizes and counters. Background
compilation varied during the experiments. Treat sub-percent
differences cautiously. In a separate diagnostic using the
[isolated dispatch window](#two-subgroups-per-single-row-mixed-projection),
the 504 warm gate and up dispatches measured 21 µs median in both
builds, with p95 of 21 and 22 µs respectively. Keep the original
workgroup size. A separate four-subgroup down projection prototype
measured 160.41 tok/s against 160.82 for the control in independent
greedy processes. The two runs had identical outputs.

### Ordinary Q4_K loop and shared port reuse

On M5 Ultra repeat the [ordinary greedy protocol](#ordinary-decode-time-budget-on-m5-ultra)
with the CLI at `a68408e16`, Q4_K_M, 96 tokens, context 128 and a
two-token loop. Use the release Drift plugin with the dense prefill
storage check from #7285 and the native backend from #7278. Rebuild
the candidate from `cbf32df4d` and compare adjacent Function requests
using [the paired benchmark](qwen4-sampling.md#reproduce-the-comparison). Neither experiment
changes the order of FP32 dot products. All 24 pairs matched token IDs,
publication sizes and counters.

| Q4_K gate experiment | Control tok/s | Candidate tok/s | Median paired change | Wins |
| --- | ---: | ---: | ---: | ---: |
| Separate gate and up passes within one subgroup | 154.20 | 154.69 | +0.14% | 9/12 |
| Fully unroll the eight-word loop | 153.72 | 144.00 | −6.04% | 0/12 |

For the first experiment loop twice over four columns with loop
unrolling disabled, accumulating into separate halves of the same
eight outputs. Each pass reads the activations again. For the second,
use the original kernel with `#pragma clang loop unroll(full)` on
the inner word loop. Keep the compiler's default.

In separate processes, submitting the first 16 dispatches early when
the adaptive range reached 64 or more measured 154.19 tok/s against
155.03 for the control. A 12-token timing run showed ten submissions
instead of nine for the 1,141-node graph. Across 120 warm two-step
calls per configuration, median GPU time went from 11.04 to 11.37 ms.
Keep the existing scheduler.

To check shared port reuse, count active hits, alternate hits, slot
replacements and initial attachments inside `BindSharedPortLocked`.
Reset after input binding. Compare two and three slots with cyclic
replacement, keeping the active slot until the new binding succeeds.
Enable `NXRT_DRIFT_METAL_TIMING=1`. Exclude cold requests and count
both Inline and Function for the 1,141-node graph only. Both builds
gave the following distribution over 24 × 47 calls. The third slot
saved no binding work.

| Calls | Active hits | Alternate hits | Replacements | New attachments |
| ---: | ---: | ---: | ---: | ---: |
| 1,056 | 83 | 162 | 0 | 0 |
| 24 | 83 | 40 | 0 | 122 |
| 24 | 22 | 40 | 122 | 61 |
| 24 | 83 | 101 | 61 | 0 |

For the two-slot trace, sum the 47 two-step calls and the final
562-node single step for each warm Function request. Exclude the
1,626-node prefill. Median time for 95 tokens was 593.56 ms,
including 543.29 ms of GPU execution and 4.66 ms of port binding.
At 180 tok/s the entire budget is 527.78 ms. Even with all non-GPU
time removed, GPU work would need to fall by 15.52 ms in this trace.

### Compare stop IDs in parallel

For a two-step window, the first selected ID determines whether to
publish one or two tokens. Multiple stop IDs used to add Equal, Not
and And for each entry. Compare the INT64 ID to the full list once,
then reduce the cast boolean mask along the last axis. The original
finite-score predicate still gates publication. Single stops retain
a scalar comparison and empty lists use just the validity check.

Repeat the [ordinary greedy protocol](#ordinary-decode-time-budget-on-m5-ultra)
on M5 Ultra with the plugin used for the preceding loop experiment.
Compare the CLI at `a68408e16` with the updated CLI based on
`b45a561d9`. Use 12 tokens and Metal timing. Exclude both warmups.
Over 120 warm two-step invocations, dispatches fell from 1,141 to
1,130. The final single step stayed at 562. GPU medians were 11.040
and 11.063 ms per window. The trace shows less submitted work without
an established throughput gain.

With timing off, repeat the 96-token [chat profiles](qwen4-sampling.md#reproduce-the-comparison)
with seeds 42–53. Each cell is the median Function rate in tok/s
over 12 warm requests in its own process. Both updated runs matched
the control on IDs, publication sizes and speculative counters for
every seed.

| Profile | Updated | Control | Updated repeat |
| --- | ---: | ---: | ---: |
| Thinking | 145.81 | 152.48 | 151.64 |
| Non-thinking | 145.46 | 150.88 | 151.51 |

Separate greedy processes returned identical outputs at 160.87
(updated) and 146.90 tok/s (control). The variation between runs
limits conclusions about speed. The benefit here is a fixed number
of predicate nodes for any admitted list of two or more IDs.

## Share a row scan between ArgMax and the non-finite check

Use the [ordinary greedy protocol](#ordinary-decode-time-budget-on-m5-ultra)
on M5 Ultra with the CLI at `ea4eb65d6`. Compare the preceding control
plugin and the updated plugin with the same Metal backend. The two
reductions read the same 248,320 FP32 scores. Saving a flag in a spare
word of each partial index result removes one logical read of 993,280
bytes per step. This count excludes cache effects.

Drift checks for a 32-lane subgroup, room for 32 threads along X and
three buffer arguments at both compilation and reload. The kernel uses
no threadgroup scratch or tensor operations. A device outside those
limits can evaluate the two outputs separately. Tests cover reduced
limits and disabled fusion. The performance measurements cover only
the M5 Ultra.

With Metal timing enabled, generate 12 tokens. Exclude the warmup
pair. Token IDs, publication sizes and speculative counters matched.

| Graph | Dispatches before → after | Median GPU ms before → after | p95 GPU ms before → after |
| --- | ---: | ---: | ---: |
| Two steps, 120 calls | 1,130 → 1,126 | 11.063 → 10.991 | 11.149 → 11.199 |
| Final step, 24 calls | 562 → 560 | 5.453 → 5.446 | 5.550 → 5.576 |

With timing off, alternate 12 pairs of 96-token greedy requests in
each plugin order, then repeat the [chat profiles](qwen4-sampling.md#reproduce-the-comparison)
in separate processes with seeds 42–53. All IDs, publication sizes
and speculative counters matched. The stochastic comparison checks
correctness outside the greedy pattern.

| Run | Previous tok/s | Updated tok/s | Previous / updated time to first token, ms |
| --- | ---: | ---: | ---: |
| Greedy, previous plugin loaded first | 160.62 | 160.60 | 49.11 / 49.78 |
| Greedy, updated plugin loaded first | 152.42 | 152.98 | 51.37 / 51.01 |
| Thinking | 151.64 | 152.57 | 94.91 / 95.15 |
| Non-thinking | 151.51 | 146.10 | 95.50 / 96.74 |

The median paired greedy changes were +0.17% and +0.19%, with
7 wins in 12 pairs each way. Variation exceeds the effect. These
measurements do not establish an end-to-end speedup.

To isolate the bandwidth effect, resize the `metal_checked_max` fixture
to 64 × 248,320. Fill with −1 and set column i of row i to i.
Allocate shared inputs and both outputs once per device handle. Use
`Device::execute` with one dispatch, alternating the order of enabled
and exact-disabled `DriftArgMaxWithNonFinite` for each pair. Verify
every index and flag after each call. Enable Metal timing, discard 10
pairs and measure 100 more. The separate path had five graph nodes
including a reshape, the joint path two. Median GPU time fell from
0.290 to 0.232 ms and p95 from 0.323 to 0.248 ms. The synchronous
median fell from 0.464 to 0.414 ms. This larger batch exercises the
same reduction with 64 times the input of single-row decoding.

Run the 12-token case in a fresh process with
`NXRT_DRIFT_METAL_DISABLE_TENSOR=1`. The fallback returned the same
IDs, publication sizes and counters. This exercises the feature switch
on the same device. Repeat on each target GPU for performance claims.

### Q4_K activation sharing and command scheduling

Repeat the [paired ordinary comparison](#ordinary-q4_k-loop-and-shared-port-reuse)
using CLI `ea4eb65d6`, control plugin `7f8dd679a` and the native
backend from #7278 on M5 Ultra. Use 96 greedy tokens and 12 warm
pairs for each experiment. All pairs matched IDs, publication
boundaries and counters.

| Prototype | Median paired change | Wins |
| --- | ---: | ---: |
| Convert unpacked integers through half before FP32 | +0.08% | 6/12 |
| Share activation sums during route selection | −0.11% | 3/12 |
| Also share the activation vector | +0.49% | 6/12 |
| Shared vector, plugin order reversed | −0.08% | 6/12 |

For the first experiment convert codes from 0 to 15 to half exactly
before widening to float in gate, up and down. Keep FP32 projections.
For the next experiment retain the first subgroup for routing, and
use two of the waiting subgroups to sum the low and high halves of
each 64-element activation segment. Broadcast the 64 FP32 sums through
threadgroup memory at the existing barrier. The last variant also
stages the 2,048 FP32 activation elements. Require four subgroups
and enough threadgroup memory. A compile diagnostic confirmed that
the 2,048 × 512 projections used the shared vector. Keep the original
kernels.

In the 12-token [greedy trace](#share-a-row-scan-between-argmax-and-the-non-finite-check)
force `NXRT_DRIFT_METAL_CONCURRENT_GRAPH=1` in a fresh process.
Dependency analysis grouped 1,126 dispatches into 1,078 batches,
only 40 with parallel work. The median of 120 warm two-step calls
went from 11.000 to 11.157 ms and p95 from 11.059 to 11.302 ms.
The default scheduling threshold keeps this graph serial.

### Prune wide TopK blocks with a per-lane bound

On M5 Ultra use the CLI at `ea4eb65d6`, Metal backend from #7278 and
release plugin at `7f8dd679a` as control. Rebuild the plugin with the
updated first stage. For FP32 rows with at least 65,536 effective
columns, one to four rows and K from 4 through 32, the subgroup
path splits a row into 256 spans. Each lane retains four key/index
pairs from its span. Merge up to three ranks per lane. If the
fourth pair in any lane can beat the current kth pair, scan the span
again, omitting the three candidates already merged from each lane.
In particular, one lane can supply all K winners. Equal keys favor
earlier indices even when the earlier index arrives in the second pass.

For an isolated test adapt
`metal_v5_topk_rolling_large_channels_matches_reference` to use
248,320 columns, K = 20 and the row counts below. For each flat index
`i`, compute `v = (i as u32).wrapping_mul(0x9e3779b9)` and use
`(v ^ (v >> 16)).wrapping_mul(0x85ebca6b) as i32 as f32` as the
score. Set columns past the live prefix to negative infinity. In a local
test build compile both shader
variants in the same process. Use identical shared buffers, alternate
which executable goes first for 110 pairs per case, and enable
`NXRT_DRIFT_METAL_TIMING=1`. Discard ten pairs. Compare the final
values byte for byte and the INT64 indices against a host sort.

| Input | Previous median / p95 µs | Updated median / p95 µs | Faster pairs |
| --- | ---: | ---: | ---: |
| One row | 119 / 121 | 86 / 88 | 100/100 |
| Three rows | 136.5 / 142.1 | 80.5 / 82 | 100/100 |
| 64,000 live columns | 51 / 95 | 39 / 71 | 100/100 |
| Fully masked | 33 / 33 | 33 / 33 | 40/100 |
| Ascending index as score | 53 / 54 | 32 / 32 | 100/100 |
| Negated index as score | 57 / 70 | 57.5 / 69 | 25/100 |
| Index at multiples of 32, zero elsewhere | 57 / 124 | 63 / 136 | 0/100 |

Use a single row unless indicated. Compare within each row since GPU
timings varied across runs. Concentrating all winners in one lane
forces a second scan, which can cost more than the earlier rolling
merge. The new selection uses the same three dispatches and scratch
buffers as before.

With tracing off, alternate the two plugins for the
[recommended chat profiles](qwen4-sampling.md#reproduce-the-comparison).
Use the same 96-token limit, seeds 42–53 and a device loop depth of
two. Repeat with plugin load order reversed. Each row shows median
rates over 12 warm Function requests and the median of 12 paired
rate changes, always updated relative to previous. All 48 pairs
matched token IDs, publication sizes and counters.

| Profile | Loaded first | Previous tok/s | Updated tok/s | Median paired change | Wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Thinking | Previous | 147.88 | 148.00 | +0.93% | 8/12 |
| Thinking | Updated | 151.68 | 151.25 | −0.41% | 5/12 |
| Non-thinking | Previous | 145.17 | 145.70 | +0.35% | 8/12 |
| Non-thinking | Updated | 141.22 | 143.60 | +0.06% | 7/12 |

The paired changes across both orders were +0.22% for Thinking
and +0.10% for Non-thinking. Variation in the full decoder leaves
the end-to-end benefit uncertain. Greedy sampling uses ArgMax.

For connected MTP repeat both chat profiles with the
[Q8_0 draft head](qwen4-sampling.md#quantize-only-the-draft-output-projection).
Use adaptive widths and set the loop limit to the cap. Run the updated
plugin first in Thinking then Non-thinking order and the previous
plugin in reverse order. All 24 pairs agreed on IDs, boundaries and
counters. The table uses separate processes, so changes in system
load may influence these rates.

| Profile | Cap | Accepted / proposed | Calls | Previous tok/s | Updated tok/s | Updated first / total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | 3 | 658 / 1,127 | 459 | 162.78 | 164.63 | 107.17 / 684.47 |
| Non-thinking | 2 | 573 / 932 | 542 | 148.37 | 157.41 | 108.45 / 712.31 |

One Non-thinking seed (46) differed from the older draft-width
study. Both builds in this comparison reproduced the same 50
acceptances from 78 proposals at that seed.

### Split-K decode over live prefixes

The short prompt above slowed down when only the reserved cache grew.
The length-input Attention path stopped fusing at 256 keys. For longer
aligned caches, each query row now splits its visible prefix across
workgroups and merges independent partials. Causal rows end at the
valid length minus the number of later queries. A partial vector never
extends visibility. The operation still writes the same state shapes.

Use the release Metal plugin before and after this change with the same
CLI harness, M5 Ultra (64 GPU cores), Qwen4-35B-A3B Q4_K_M and original
BF16 MTP sidecar from ggml-org revision
`3491e7cd686ae33d406931faf76db98fc6cb9c06`. Use raw streaming greedy
generation. Set `NXRT_DEVICE_TOKEN_LOOP=2` for ordinary decode, 0 for
single-step checks and 3 with `--spec-type mtp --spec-draft-max 3`
for connected speculation. Use the first 1,024 tokens of the UTF-8
string formed by prepending `BENCH-7c44d217fa5a4d2c91bbb146f0f6271b `
(including the space) to the
[Python benchmark corpus](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/admin/bench_corpora/code_python.txt).
Decode those IDs to the raw prompt and verify round-trip tokenization.
The prompt SHA-256 is
`e28ffcbd6039c99f9b6015abcc7920b6fdbf48dfee4baf5162961cf44057ff52`.

Median tokens per second after first publication at capacity 1,152,
one warmup pair excluded. Each measurement alternates the two workflow
dispatch modes. Control and candidate ran separately.

| Prompt | Output tokens | Mode | Control | Split-K | Requests per build |
| --- | ---: | --- | ---: | ---: | --- |
| The capital of France is | 96 | Two-step | 104.85 | 161.07 | 4 each |
| Python | 128 | Two-step | 76.70 | 149.67 | 6 and 4 |
| Python | 128 | MTP | 121.13 | 177.04 | 6 and 4 |

At capacity 128 the short control measured 162.09 tok/s with identical
IDs. On Python, the old two-step loop first differed from single-step
at output 72. The new single-step (143.14 tok/s), two-step and MTP
outputs matched all 128 IDs of the original single-step and MTP runs.
This observation does not isolate the original numerical difference
or imply bitwise equivalence across reduction schedules. Median Python
time to last token fell from 2,124 to 1,305 ms for two-step and from
1,597 to 1,264 ms for MTP. The corpus provides a workload only. No
external runtime was timed here.

For the CPU-cache chat prompt and both recommended sampling profiles
above, set capacity 1,152 and alternate plugin order for seeds 42–44.
The ordinary two-step runs matched IDs and publication boundaries
across all six pairs of 96-token requests. Median rates rose from
101.77 to 159.82 tok/s with reasoning high and from 102.26 to 158.94
with reasoning off. These are short prompts with spare capacity.

### Sparse verification with per-row split-K

Repeat the preceding Python benchmark at 4,096 input tokens, 128
generated tokens and capacity 4,224. Use the same corpus and prefix
with the longer token cut. The UTF-8 prompt SHA-256 is
`f982be5b93c00128ebcb1a8365be89b3d9bf42d4dcb349a4ddc75c0202a9b90d`.
The target now has ten sparse indexed Attention layers per forward.
The Metal diagnostic `drift-sparse-indexed-attention` reports 20
instances in the two-step graph. Tuning the contiguous prefix kernel
cannot explain differences in this workload.

At 34ad30b86, the single-step and two-step outputs agreed. Both
fixed depth one and adaptive depth three first differed from ordinary
at output 49 and agreed with each other across 128 tokens. The verifier
used the sparse prefill reduction for multiple queries, while ordinary
decode split the unique keys into 16 groups. Apply that same grouping
to each of up to four rows, with separate counts and key lists.

The rates below use four warm requests per configuration. Each hash
prefix is SHA-256 over 128 little-endian u32 token IDs. Acceptance
counts are per request.

| Mode | Accepted / proposed | Verify calls | tok/s | First ms | Last ms | Output |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Ordinary two-step | — | — | 97.81 | 1785.98 | 3085.86 | 6511de0364 |
| Adaptive MTP before | 71 / 128 | 54 | 80.88 | 2208.36 | 3776.77 | 84dbc5d14a |
| Adaptive MTP per-row | 74 / 133 | 53 | 94.51 | 2291.33 | 3607.70 | 6511de0364 |

The different continuations change proposal acceptance, so these are
end-to-end observations. Ordinary decode remained faster for this
prompt. The matching output establishes parity for this case only.

For comparison, on the 1,024-token input set `NXRT_SPEC_DYNAMIC_K=0`
and keep the device loop limit at three. Fixed depths one, two and
three measured 131.62, 174.86 and 185.95 tok/s over six requests each,
with 68, 52 and 41 verifications. Depth one varied widely, from 100
to 147 tok/s. Adaptive depth three used 45 verifications for 177.04
tok/s. All returned the same 128 IDs (7048bdfbe7). This single greedy
continuation does not justify pinning a global depth.

The 4,096-token depth-one check used two warm requests per build.
With the same fixed configuration it moved from 71.37 to 116.76 tok/s
and from 75 to 71 verification calls. Output changed from 84dbc5d14a
to 6511de0364. Time to last token fell from 3,943 to 3,290 ms, still
longer than ordinary two-step including prefill.

### Connected verification with replacement state

Repeat the preceding 4,096-token Python run on M5 Ultra with the
77053b281 Drift plugin and the same BF16 sidecar. Toggle
`NXRT_DEVICE_TOKEN_LOOP` between 0 and 3, leaving adaptive depth
enabled with a cap of three. Exclude one warmup pair per process.
Each run includes four requests alternating Function and Inline.

The separate proposer runs through the tentative suffix. It snapshots
destructive replacements after the anchor and restores them before
refreshing accepted rows. In the connected graph only the first
proposal step returns its state. Each later step takes the preceding
step's fixed-shape outputs as inputs and exports a token. This lets
the proposer retain the exact anchor without a recurrent snapshot.
Compressed state with its own codecs stays on the separate path.

For the diagnostic run only, request 16 tokens and set
`NXRT_DRIFT_METAL_TIMING=1`. Count graph calls from the end of sidecar
prefill through the last publication. The target processes the prompt
in two chunks and the sidecar in 16 chunks of 256 tokens. Report the
Metal input and graph download counters separately. Direct output
bytes describe shared tensor extents and do not measure bus traffic.

| Path | Graph calls | Host input bytes | Host download bytes | Direct output bytes |
| --- | ---: | ---: | ---: | ---: |
| Separate | 19 | 2,868,376 | 2,429,476 | 2,221,950,976 |
| Connected | 6 | 426,808 | 2,167,356 | 2,145,406,976 |

All four traced requests per path had the same byte counts, including
warmup. On the last two requests, summed GPU intervals were 99.10 and
98.86 ms separate versus 99.94 and 100.41 ms connected. Each connected
request used five speculative calls and one plain tail call. The
sidecar prefill alone returned 16 × 8 MiB in both modes. Its cost is
outside the decode interval and included in time to first token.

For the 96-token CPU-cache chat prompt, use the same capacity of 4,224
and the recommended high and off parameter sets with seeds 42–44.
Run connected first and then separate. All six seed pairs matched
token IDs, publication sizes and acceptance statistics. Median rates
across six warm requests per mode were 139.83 → 147.29 tok/s high and
124.62 → 126.70 off. The high control included an unusually slow
request. These short prompts fit the presence history limit. A long
prompt with nonzero presence penalty can still fall back to separate
execution. The device loop stays opt-in.

For the untraced 128-token greedy Python prompt, run once in each
order. All four processes returned 6511de0364, matching publication
boundaries and 74 accepted drafts out of 133 across 53 verifications.

| Order | Separate tok/s | Connected tok/s | First ms, separate → connected | Last ms, separate → connected |
| --- | ---: | ---: | --- | --- |
| Separate first | 116.07 | 121.40 | 2162 → 2166 | 3257 → 3212 |
| Connected first | 112.13 | 118.67 | 2226 → 2199 | 3364 → 3269 |

### MTP prompt cache without draft hidden downloads

The [oMLX prompt priming implementation](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/patches/mlx_lm_mtp/prompt_priming.py)
consumes hidden rows as the backbone advances. NXRT still collects the
target rows first. During draft cache construction the runner pairs
each prompt token with the previous target row, starting with zero.
It borrows across chunk boundaries and retains the last target row for
the first proposal. This removes the extra full-prompt shifted vector
(128 MiB at 4,096 × 8,192 FP32 elements). Only draft cache construction
can discard the draft activations. Verification needs all target rows
and subsequent draft steps need their own feedback.

Repeat the connected 16-token diagnostic above on the same M5 Ultra
with Metal timing enabled. Compare the engine at 1540e6db6 with this
change, keeping Drift and the BF16 sidecar fixed. Count just the 16
draft prefill calls per request (201 nodes, 36 inputs in this build).
Across four requests including warmup, every call changed as follows.

| Bytes per 256-row draft prefill | Before | After |
| --- | ---: | ---: |
| Host inputs | 8,392,712 | 8,392,712 |
| Host downloads | 8,388,608 | 0 |
| Direct outputs | 10,188,800 | 18,577,408 |

The graph still computes these activations and writes them into shared
output storage. The counters measure explicit transfers, not physical
DRAM traffic or peak memory. This leaves the target-to-draft input
copy and the draft head computation as separate costs.

For the untraced 4K Python prompt and 128 greedy output tokens,
compare four warm requests per build to the separate-first run above.
Run the candidate connected first. Both paths retained the token hash,
publication boundaries and acceptance statistics.

| Path | First ms, before → after | Decode tok/s, before → after |
| --- | ---: | ---: |
| Connected | 2166 → 2163 | 121.40 → 121.22 |
| Separate | 2162 → 2166 | 116.07 → 115.46 |

These small differences do not establish a latency or throughput win.
Repeat the connected CPU-cache chat test above with seeds 42–44.
All six seed and policy combinations matched the previous token IDs,
publication boundaries and acceptance statistics. Median warm decode
rates were 147.29 → 143.96 tok/s for high and 126.70 → 125.86 for off.

### Compile a state-only profile for MTP prompt cache construction

The draft prefill consumes target hidden rows. The first proposal
consumes the final target row. Neither operation reads draft prefill
logits or draft activations. Keep only the declared present-state
outputs of the original draft graph for this phase. Dead-node
elimination can then remove all computations downstream of the last
cache update, including an entire feed-forward branch when it has no
state consumers. The number of retained layers depends on graph
dependencies. Ordinary draft and verification steps use their original
graphs.

Compare against 9eebf8d45 with the same M5 Ultra, Drift build, 4K
Python input, capacity 4,224 and BF16 sidecar as above. Run the
connected 16-token diagnostic with `NXRT_DRIFT_METAL_TIMING=1`.
Sum `gpu_ms` for the 16 draft cache calls in each request, excluding
target prefill and all autoregressive steps. This measures work on
256-row chunks, not the single-row draft latency goal.

| Draft prefill metric | Full | State only |
| --- | ---: | ---: |
| Metal nodes per chunk | 201 | 96 |
| Metal inputs per chunk | 36 | 16 |
| Direct output bytes per chunk | 18,577,408 | 9,195,520 |
| Host downloads per chunk | 0 | 0 |
| Summed GPU ms, first request | 338.85 | 44.79 |
| Summed GPU ms, subsequent requests | 333.25, 333.36, 333.38 | 29.06, 29.08, 29.10 |

All four requests returned the same tokens, publication boundaries and
speculation counters across builds. Each chunk still feeds 8,392,704
host bytes. The extra profile may compile on first use. Summed GPU
time excludes this cost and should not be interpreted as cold TTFT.

Disable timing and repeat the 128-token greedy workload, connected
first in both builds. Report medians over four warm requests per path
and build. Both paths kept token hash `6511de0364`, all publication
boundaries and 74 accepted drafts out of 133 over 53 verification steps.

| Path | First ms, full → state only | Last ms, full → state only | Decode tok/s, full → state only |
| --- | ---: | ---: | ---: |
| Connected | 2163 → 1859 | 3211 → 2907 | 121.22 → 121.47 |
| Separate | 2166 → 1866 | 3267 → 2956 | 115.46 → 116.31 |

The gain is concentrated before the first token. The decode rates
remain close across builds.

For the connected CPU-cache chat above, use seeds 42–44 and the same
two sampling profiles. All six comparisons matched IDs, publication
boundaries and speculation counters. Across six warm requests per
profile, median first token latency fell from 107.63 to 98.89 ms
(high) and 109.85 to 100.20 ms (off). Decode rates were 143.96 →
146.71 and 125.86 → 127.66 tok/s respectively.

### Compact sparse Attention keys with a bitmap

Use the 4,096-token Python prompt, 4,224 capacity and 128 outputs
described above on the 64-core M5 Ultra. Keep the CLI at 122d8d510
and backend from #7278. Compare the Drift plugin from #7305 to the
bitmap implementation. Run the candidate first, ordinary and then
adaptive MTP, followed by the control in the same order. Set
`NXRT_DEVICE_TOKEN_LOOP=2` for ordinary and 3 for connected MTP
with the BF16 draft and depth cap three. Disable tracing. Each cell
reports a median across four warm requests, alternating Function and
Inline. Each path preserved all 128 greedy IDs (hash 6511de0364),
publication boundaries and counters. MTP accepted 74 of 133 proposals
across 53 verifications.

| Mode | Decode tok/s, sort → bitmap | First ms, sort → bitmap | Last ms, sort → bitmap |
| --- | ---: | ---: | ---: |
| Ordinary | 100.41 → 108.47 | 1779 → 1773 | 3043 → 2947 |
| Adaptive MTP | 121.27 → 129.96 | 1854 → 1862 | 2900 → 2839 |

The compactor handles 2,051 signed indices per row in this example.
A row with over 2,048 valid indices previously sorted 4,096 slots.
Now 132 words represent all physical positions. A prefix scan over
population counts assigns ordered output ranges. Each worker emits
set bits from low to high, retaining the attention accumulation order.
Use the sorting fallback when the bitmap exceeds 65,536 positions or
has more words than input indices.

For attribution, use eight greedy outputs with the loop disabled,
`NXRT_DRIFT_METAL_TIMING=1` and
`NXRT_DRIFT_METAL_DISPATCHES_PER_RANGE=1`. The diagnostic backend
also printed shader names, inputs and source for the last 100 nodes.
Dispatch 1005 (zero-based) in the 1,028-node ordinary graph had one
input with 4,102 words. Its median over 28 calls including warmup
fell from 125 to 10 µs. Per-dispatch submission changes scheduling,
so these isolated timings cannot be summed to predict throughput.

Repeat adaptive MTP on the same raw Python prompt with seed 42,
top-k 20, and two warm requests per plugin and policy, control first.
These runs use the sampling parameters only, without the chat template
or a reasoning-mode switch. The long prefix exceeds the connected
presence-history limit. Allow the existing fallback. Both profiles
matched token IDs, publication boundaries and proposal statistics.
Treat the small samples as a check on this continuation.

| Temperature / top-p / presence | Accepted / proposed | Hash prefix | Decode tok/s, sort → bitmap |
| --- | ---: | --- | ---: |
| 1 / 0.95 / 0 | 68 / 128 | 75ff94247e | 114.10 → 123.96 |
| 0.7 / 0.8 / 1.5 | 61 / 130 | 1d7b582150 | 99.13 → 106.23 |

### Complete short TopK comparisons inside each SIMD group

Use the same M5 Ultra, CLI, backend and 4K Python prompt as the
[bitmap comparison](#compact-sparse-attention-keys-with-a-bitmap).
Compare plugin afbbce09f to the new TopK shader. The sparse Attention
path selects 512 entries from 1,057 scores. The full 2,048-slot
bitonic network has 66 comparison stages. Only 21 of these stages
exchange data at distances of 32 or more. Keep these comparisons
in threadgroup memory. For shorter distances, exchange ordering keys
and original indices in registers. Retain the original total order
and merge the constant suffix after sorting the active prefix.

Repeat the eight-token single-step diagnostic. Dispatch 990 in the
1,028-node graph had 1,057 input elements. Its median isolated GPU
time across 28 calls was 61 µs originally and 46 µs with subgroup
comparisons alone. With 512 threads and a subgroup maximum for the
prefix length it took 23 µs. These diagnostic timings include the
cost of submitting dispatches separately. The 512-thread variant
requires support for that workgroup size and an addressable grid.
The 128-thread path uses the same ordering and subgroup algorithm.

Disable tracing and repeat the greedy comparison with 128 outputs,
four warm requests per cell, ordinary first and then adaptive MTP.
Rerun the previous plugin after the new one. All three runs per path
returned the same IDs, publication boundaries and acceptance counts.
The table reports median decode tok/s after the first publication.

| Path | Previous | Subgroup | Previous repeat |
| --- | ---: | ---: | ---: |
| Ordinary | 108.47 | 113.81 | 108.88 |
| BF16 MTP | 129.96 | 133.45 | 129.60 |

Median time to last token was 2,883 ms ordinary and 2,816 ms MTP
with the new shader. The previous plugin took 2,947 and 2,839 ms
respectively, then 2,948 and 2,834 ms on repeat.

With the two raw-prompt sampling settings above, seed 42 and two warm
runs per profile, decode moved from 123.96 to 126.13 tok/s (high)
and from 106.23 to 106.86 (off). Both matched the previous tokens,
publication sizes and proposal statistics. The off difference is
small and its time to last token rose from 3,053 to 3,062 ms.

### Pairing repeated Q4_K expert routes

On the same 64-core M5 Ultra use CLI 122d8d510 and plugin 99fd8cbf3
as control. Use the original Q4_K_M target, BF16 MTP file, raw
`The capital of France is`, capacity 128, seven greedy output tokens
and two proposals. Set `NXRT_SPEC_DYNAMIC_K=0`,
`NXRT_DEVICE_TOKEN_LOOP=0` and `NXRT_DRIFT_METAL_TIMING=1`.
Alternate Function and Inline. Exclude one warmup pair and measure
six further pairs.

For locally generated TopK routes, pair adjacent tokens. Each selected
expert searches for its ID among its neighbor's selections. On a match
the even token's workgroup reads each packed gate and up word once
and accumulates two independent FP32 results. The odd token's matching
workgroup exits. Unmatched experts keep their own workgroup.

| GPU phase | Calls per build | Control median ms | Paired median ms |
| --- | ---: | ---: | ---: |
| Three-row verification | 24 | 9.084 | 9.115 |
| Single-row draft | 36 | 1.306 | 1.297 |
| Draft with refresh | 12 | 1.426 | 1.431 |

All tokens, publication sizes and proposal statistics matched.
The prototype adds a route search and extra accumulators. This test
does not establish that pairing pays for them. Keep independent
expert workgroups.

### Share split-K softmax across sparse and contiguous attention

Repeat the preceding TopK section's 4,096-token Python experiment
with 99fd8cbf3 as control. In the eight-token single-step diagnostic,
dispatch 1006 consumes a compact index list, counts and packed caches.
Over 28 calls the median isolated time was 69 µs with serial score
loops, 61 µs after reusing the contiguous kernel's SIMD softmax and
60 µs after broadcasting compact indices within each subgroup. The
last change removes the shared index array and one barrier per tile.
All three runs produced the same tokens.

With tracing disabled the separate-process greedy measurements gave
113.81 → 106.77 tok/s for ordinary decode and 133.45 → 133.46 tok/s
for adaptive MTP. The ordinary result prompted a paired check. Load
both plugins into the same process using `NXRT_DECODER_BENCH_CANDIDATE`
with the new plugin path, use Function for both, exclude one warmup
pair and reverse execution order every round. Use seeds 42–45 and
128 outputs as above. Each pair must match all IDs, publication
boundaries and speculation counters.

In ordinary decode the paired control reached 115.50 tok/s and the
candidate reached 116.64. The candidate won four of four pairs with
a median paired gain of 1.05%. Individual changes were +1.16%,
+1.15%, +0.95% and +0.03%. The gain is small compared with the
variation across independent processes. Do not infer a general
speedup from the isolated kernel ratio.

A paired MTP run with both model instances resident was stopped during
warmup. The process was waiting for Metal completion and the system
was using over 11 GB of swap. No timing from this attempt is included.
Repeat adaptive MTP with one model at a time, control first and then
candidate. Four warm requests per plugin gave 130.32 and 134.98 tok/s.
Both runs retained hash 6511de0364, publication boundaries and 74/133
accepted proposals across 53 verifications. The difference between
repeats makes the magnitude of the MTP gain uncertain.

The two raw-prompt sampling checks (seed 42, two requests per profile)
also retained tokens, publication sizes and acceptance counters. High
went from 126.13 to 128.41 tok/s and off from 106.86 to 106.64.

### Keep long presence histories in the verification graph

The control above falls back once the prompt, accepted tokens and
proposals exceed 256 IDs with a nonzero presence penalty. Retain the
compact profile for short histories and small vocabularies. For longer
histories, send one Boolean per vocabulary entry shared by all rows.
The host rebuilds that mask from the full history at each call.
Scatter only the recent proposals on device. Row r counts proposals
before r. A token seen in both places pays one penalty. The two-step
ordinary graph also counts the feedback token when selecting its
successor. Profile shapes depend on vocabulary and width, never on the
exact prompt length.

The [oMLX presence processor](https://github.com/jundot/omlx/blob/df629c8376f72887706afd78763fef109e7a0a40/omlx/utils/sampling.py#L533-L546)
also uses a vocabulary mask. Its [scheduler](https://github.com/jundot/omlx/blob/df629c8376f72887706afd78763fef109e7a0a40/omlx/scheduler.py#L9498-L9504)
excludes the prompt. NXRT retains the prompt to match its existing
processor. Matching penalty values alone does not establish identical
sampling distributions across engines.

Use the same 4,096-token raw Python prompt, 4,224 context, 128 new
tokens and M5 Ultra as above. Use the engine after #7311 and the
same #7317 Drift plugin for both builds. Run one model instance at a
time with `NXRT_DECODER_BENCH_SEEDS='[42,43,44]'`. Alternate Function
and Inline for each seed after warmup. Set `NXRT_DEVICE_TOKEN_LOOP=2`
for ordinary decode or 3 for adaptive BF16 MTP with draft cap 3.
Use top-k 20 and the off and high sampling parameters from the table
above. These are raw completions without a chat template. Report
medians over six requests per cell. First and last measure time from
request start to the corresponding publication.

| Path | Decode tok/s | First ms | Last ms |
| --- | ---: | ---: | ---: |
| Ordinary off | 110.77 → 115.32 | 1766 → 1772 | 2906 → 2873 |
| Adaptive MTP off | 103.92 → 114.74 | 1912 → 1879 | 3135 → 2979 |
| Adaptive MTP high | 114.82 → 114.49 | 1858 → 1879 | 2963 → 2995 |

Run control first for off, candidate first for high. All three seed
pairs matched IDs, publication boundaries and speculative counters in
each comparison. High has zero penalty and bypasses the change. Its
small difference is within the variation observed between runs.

For the 16-token off diagnostic with seed 42 and Metal timing enabled,
the two measured dispatches agree. After prefill each request changed
from 27 to seven graph calls, six connected verifications and a tail
call. Both accepted eight of 14 proposals. On the last request the
Metal host input counter fell from 2,868,632 to 427,344 bytes and
graph downloads from 2,613,828 to 2,351,708 bytes. Graph uploads
increased from 25,536 to 5,960,896 bytes. Each connected call reports
993,280 bytes, four bytes per vocabulary entry despite the one-byte
host mask. These counters measure different layers. The improvement
comes with more graph upload work and still requires host history.

### Pack Boolean graph feeds before device normalization

Repeat the 16-token off diagnostic above with engine b8ca47ee2 and
change only the Drift plugin. A little-endian shader backend can take
complete groups of four BOOL bytes as one I32 input word. A dispatch
normalizes nonzero bytes to one and restores the logical shape before
the first consumer. Partial words keep the previous host widening path.

Both versions used six verification calls and one tail call after
prefill. The last measured request had these counters in bytes.

| Counter | Host widening | Device unpack |
| --- | ---: | ---: |
| Graph host uploads | 5,960,896 | 1,216 |
| Metal host inputs | 427,344 | 1,917,264 |
| Graph host downloads | 2,351,708 | 2,351,708 |

The 1,216-byte tail upload is unchanged. For each verification,
993,280 bytes of staged graph upload become 248,320 bytes of borrowed
Metal input. This is a 75% reduction in the mask representation at
the input boundary. The mask still originates on the host and the
device still produces one word per element for consumers. Each
connected graph has one extra node.

For throughput, disable tracing. Keep the 4K Python prompt, off
sampling, 128 outputs and seeds 42–44. Use separate processes for
each plugin. Run the packed version first for ordinary sampling and
the control first for adaptive MTP.

| Path | Decode tok/s | First ms | Last ms |
| --- | ---: | ---: | ---: |
| Ordinary | 116.73 → 117.35 | 1767 → 1766 | 2855 → 2848 |
| Adaptive MTP | 117.68 → 117.76 | 1851 → 1854 | 2933 → 2932 |

All seeds matched token IDs, publication boundaries and speculation
counters across plugins. The six-request medians show little change in
throughput. The benefit measured here is smaller input buffers and
elimination of host widening for these masks.

### Fuse private routing into short multi-row expert projections

Use the same M5 Ultra, Q4_K_M model and BF16 sidecar as in
[the repeated expert comparison](#pairing-repeated-q4_k-expert-routes).
Compare the engine at b8ca47ee2 and control plugin at 6f288a1e7
with the new plugin. Keep the native backend fixed.

First test a change to the down projection alone. On the short capital
prompt with context 256 and 128 greedy outputs use the ordinary two-step
loop and eight alternating Function pairs in one process. Each of four
adjacent lanes decodes the Q4_K header for one output column and shares
its four FP32 factors with the other lanes via subgroup shuffles. This
preserved all outputs but won only one pair with a median change of
−0.37%. Retain the previous down kernel for all subsequent runs.

Use the seven-token fixed-depth timing protocol linked above. Set
`NXRT_DECODER_BENCH_SEEDS='[42,43,44,45,46,47]'` to select six rounds
after the warmup pair. Each verification has three rows. On each row
the first expert's first workgroup publishes the normalized weights
and indices. All other workgroups stop ranking after identifying
their own expert. The index table is flat in token-major order and
the weights have a separate row for each token.

The verification graph shrank from 1,130 to 1,050 nodes. Measure
the 24 warm verification calls separately from the 36 single-row
draft calls. The prototypes use the same route selection with
different workgroup layouts.

| Layout | Verification median ms | Verification p95 ms | Draft median ms |
| --- | ---: | ---: | ---: |
| Separate router | 9.039 | 9.220 | 1.303 |
| Four independent slices per group | 9.104 | 9.251 | 1.305 |
| Two subgroups per slice, one slice per group | 8.727 | 8.832 | 1.299 |
| Two subgroups per slice, two slices per group | 8.885 | 8.987 | 1.305 |
| One slice per group, final build | 8.796 | 8.911 | 1.293 |
| Separate router, repeat | 9.056 | 9.175 | 1.307 |

The final build requires 64 threads and space for an aligned FP32
vector and an expert ID when fusing multiple rows. It keeps the two
banks in different subgroups and restricts fusion to at most eight
rows. Larger batches retain the separate router. The Metal test
`metal_v5_whole_graph_router_packed_grouped` includes three distinct
score rows with a tied middle row and requires exact equality with
the standalone router. Run the test again with the Cargo
`fusion-ablation` feature for serialization and replay.

Disable tracing and restore dynamic depth for the end-to-end tests.
Use `NXRT_DEVICE_TOKEN_LOOP=3`, BF16 MTP cap three and one loaded
model at a time. Run the 4K greedy Python test with 128 outputs and
capacity 4,224, candidate first with seeds 42–44 and then control
first with 42–43. Run the short capital prompt with 96 greedy outputs
and capacity 128, seeds 42–47. For the cache explanation chat use the
high and off prompts above with 96 outputs, capacity 4,224, seeds
42–44 and the corresponding sampling policies. Run the control first
in each short comparison. Seeds select repeated rounds for greedy.
Report medians over both dispatch orders after warmup.
Repeat the short greedy comparison in reverse order. Repeat high
with the candidate first and seeds `[42,43,44,42,43,44]` so each
seed appears in both dispatch orders.

| Workload | Decode tok/s | First ms | Last ms |
| --- | ---: | ---: | ---: |
| 4K Python | 135.90 → 134.06 | 1835 → 1889 | 2771 → 2841 |
| 4K Python repeat | 133.72 → 136.34 | 1886 → 1866 | 2849 → 2796 |
| Chat off | 127.42 → 128.65 | 100 → 100 | 846 → 839 |
| Chat high | 147.55 → 131.45 | 99 → 102 | 743 → 828 |
| Short greedy | 175.70 → 197.04 | 48 → 46 | 588 → 528 |
| Short greedy repeat | 195.87 → 196.34 | 46 → 46 | 531 → 530 |
| Chat high repeat | 148.45 → 150.36 | 99 → 99 | 739 → 730 |

Every paired comparison preserved IDs, publication sizes and speculation
counters. The 4K trace with 16 outputs, off sampling and seed 42 also
removed 80 nodes in each of the six connected calls. The tail stayed
at 1,100 nodes. Short greedy retained 64 acceptances out of 86 proposals
across 30 calls. Neither the large first short-prompt gain nor the
initial chat high slowdown reproduced. The 4K results changed direction
with process order. The repeatable gain here is in three-row GPU
verification, with no consistent estimate of overall throughput gain.

### Sparse attention split count and merge

The [oMLX result](https://omlx.ai/benchmarks/performance/2nywvmta)
reports 155.5 tok/s for 4K Python and 138.6 for 128K on a 64-core M5
Ultra with oQ8e, Lightning MTP and INT8 activation prefill. The saved
model recipe has temperature 1. The [0.8.6rc1 benchmark driver](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/admin/benchmark.py#L1058-L1065)
requests temperature zero and ignores EOS. Use greedy as the closest
reference here. Different weights, prompt prefixes and acceptance rates
preclude attributing the throughput difference to one kernel.

For the NXRT ablation use the M5 Ultra (64 GPU cores), Drift Metal,
Q4_K_M, raw 4K Python and capacity 4,224 as above. Start from
`2d11d4a9c`. Set `NXRT_DEVICE_TOKEN_LOOP=0`, eight greedy outputs,
seed 42, one warmup pair and one measured pair. With the diagnostic
Metal backend set `NXRT_DRIFT_METAL_TIMING=1` and
`NXRT_DRIFT_METAL_DISPATCHES_PER_RANGE=1`. Take medians over all
28 single-token calls including warmup, at the last sparse attention
pair in the 1,028-dispatch graph (zero-based 1,006 and 1,007).
Timing each dispatch separately perturbs scheduling.

| Variant | Split µs | Merge µs |
| --- | ---: | ---: |
| 16 splits | 60 | 8 |
| 32 splits | 36 | 12 |
| 64 splits | 29 | 20 |
| 32 splits, SIMD merge | 36 | 8 |

Alternating score buffers, keeping the query in registers, direct
half-vector reads and unrolling by four gave split medians of 59, 60,
58 and 60 µs respectively. The selected variant keeps the original
cache reads. It budgets two 16-key tiles per split before doubling
from 16 to 32, using the smaller of padded index capacity and physical
key count. The partial buffers grow by 16 × (value width + 4) floats
per head per query in that case. Each SIMD group computes one weight
per split and shares it across value channels. The accumulator visits
splits in ascending order. The new partition can change FP32 rounding
relative to the old one. Decode and short verification use the same
partition for a given capacity.

Restore the normal backend and disable timing. Generate 128 tokens
with the same prompt and capacity. Use `compare_decoder_dispatch`
with `NXRT_DEVICE_TOKEN_LOOP=2` for ordinary greedy decode and set
`NXRT_DECODER_BENCH_CANDIDATE` to the new plugin. Alternate the two
plugins in the same process with seeds 42–45 after warmup. Each uses
Function dispatch. For MTP set the loop to 3, unset the candidate,
use BF16 drafts with adaptive cap three and run one plugin at a time.
Compare to the preceding 4K greedy repeat with seeds 42–43. Rerun
both plugins with seeds 42–44 for high (temperature 1, top-k 20,
top-p 0.95, presence 0) and off (0.7, 20, 0.80, 1.5). These are
sampling policies applied to the raw corpus without chat formatting.
Report medians after warmup across both dispatch orders.

| 4K Python | Decode tok/s | First ms | Last ms |
| --- | ---: | ---: | ---: |
| Ordinary greedy | 115.24 → 117.80 | 1776 → 1774 | 2879 → 2853 |
| MTP greedy | 136.34 → 137.71 | 1866 → 1839 | 2796 → 2761 |
| MTP high | 119.04 → 119.13 | 1849 → 1845 | 2916 → 2914 |
| MTP off | 117.11 → 120.10 | 1871 → 1855 | 2949 → 2909 |

Ordinary decode won four of four pairs with median paired gain 2.17%.
MTP comparisons across processes are descriptive, especially the
near-zero high difference. Every comparison preserved IDs, publication
sizes and speculation counters. Greedy MTP accepted 74 of 133 proposals
in 53 verification calls and matched all 128 ordinary IDs. The Metal
reference test covers both split counts, including a 132-channel value
with only one active lane in the last SIMD group for value writes.
Disabling tensor acceleration on this machine exercises fallback
coverage but gives no measurement on earlier Apple GPUs.

### Direct broadcast of integer index operands

Repeat the preceding 4K Python experiment starting from `db2698dc0`
on the same M5 Ultra. In the isolated trace, find the final sparse
selector TopK and sum the dispatch times after it through the index
concatenation, inclusive of the concatenation. Take the median over
the 28 calls. This interval narrowed from dispatches 991–1,002 to
953–960 and measured 54 → 32 µs. Four temporary tiles disappeared.
Across the whole graph, prefill went from 2,552 to 2,472 dispatches
and single-step decode from 1,028 to 986. The per-dispatch timing
includes instrumentation costs and cannot predict end-to-end gains.

A singleton INT64 channel has two 32-bit words. Each output slice
can read the same pair twice with a single `.xyxy` swizzle. This also
handles the final slice of an odd-length vector. Other singleton axes
read coordinate zero. Standalone and whole-graph arithmetic share
this rule. Test with `metal_selection_standalone_broadcasts_signed_pairs`
and the `metal_v5_whole_graph_int64` tests.

Disable instrumentation and repeat the throughput protocol above.
Use the preceding MTP results as controls. The ordinary control and
candidate alternated in a fresh process and the candidate won all
four pairs (median paired gain 1.96%).

| 4K Python | Decode tok/s | First ms | Last ms |
| --- | ---: | ---: | ---: |
| Ordinary greedy | 119.62 → 121.96 | 1771 → 1769 | 2833 → 2808 |
| MTP greedy | 137.71 → 138.68 | 1839 → 1838 | 2761 → 2755 |
| MTP high | 119.13 → 117.92 | 1845 → 1854 | 2914 → 2931 |
| MTP off | 120.10 → 118.69 | 1855 → 1858 | 2909 → 2931 |

Every comparison preserved IDs, publication sizes and speculation
counts. To check the small sampled slowdowns, rerun the control alone
after the candidate using the same seeds and order (off then high).
The second control measured 108.20 tok/s for off and 116.82 for high.
Both differences changed direction. The variation between controls
exceeded the initial deltas, so these runs establish no reliable
sampled throughput change.

### Proposal width and verification cost at 4K

Use `9fed8aa75`, Drift Metal on the 64-core M5 Ultra, Q4_K_M and the
BF16 MTP sidecar. Repeat the 4K Python experiment above (capacity 4,224,
128 greedy outputs, seeds 42–43, alternating Function and Inline after
a warmup pair). Set both `--spec-draft-max` and `NXRT_DEVICE_TOKEN_LOOP`
to the cap and run one process per row. For fixed widths set
`NXRT_SPEC_DYNAMIC_K=0`. This still permits a one-token proposal when
the full width exceeds the remaining budget. Run the fixed rows in
order 2, 1, 3. Report medians over four warm requests, counting tokens
after the first publication. Counts are per request.

| Policy | Accept / propose | Verify calls | tok/s | First ms | Last ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive 1, 3 (preceding run) | 74 / 133 | 53 | 138.68 | 1838 | 2755 |
| Fixed 1 | 56 / 71 | 71 | 142.45 | 1832 | 2727 |
| Fixed 2 | 72 / 109 | 55 | 148.92 | 1830 | 2684 |
| Fixed 3 | 79 / 140 | 48 | 143.23 | 1832 | 2719 |
| Adaptive 1, 2, 3 (experiment) | 77 / 130 | 50 | 140.17 | 1845 | 2752 |
| Adaptive 1, 2 | 69 / 104 | 58 | 145.60 | 1851 | 2723 |
| Adaptive 1, 3 (repeat) | 74 / 133 | 53 | 138.24 | 1853 | 2768 |

All policies returned the same 128 greedy IDs (SHA-256 prefix
`6511de0364`). For fixed two, 127 tokens after first publication at
148.92 tok/s correspond to about 853 ms. Keeping the same 55 calls
would require 635 ms at 200 tok/s and 508 ms at 250 tok/s. The
average budget per call including host overhead falls from 15.51 ms
to 11.55 and 9.24 ms respectively.

For the adaptive 1, 3 trace enable `NXRT_DRIFT_METAL_TIMING=1`,
leave range sizing at its default and use seed 42. In the two warm
requests, each used 13 one-proposal and 40 three-proposal calls.
The 26 one-proposal GPU intervals (1,700 nodes) had a median of
11.123 ms. The 80 three-proposal intervals (1,978, 2,011 or 2,012 nodes)
had a median of 16.834 ms. Their combined sums per request were 817.76
and 819.37 ms. These intervals include the connected proposer and
target. They cannot measure target-only verification time. A larger
proposal batch can save calls while increasing total time. For example,
fixed three used seven fewer calls than fixed two but generated 31
more proposals.

For the experiment, change only `DynamicDraftWidth::rungs` to return
every width from one through the cap when it fits the three-profile
budget. Keep the original initial width, acceptance updates, cooldown
and the sparse set for larger caps. This adds a third shape when the
cap is three. Disable tracing for the short greedy prompt (capacity
128) and the cache explanation chat (capacity 4,224). Use 96 outputs,
seeds 42–44 and the high and off templates and sampling policies above.

| Prompt | Adaptive 1, 3 tok/s | Adaptive 1, 2, 3 tok/s |
| --- | ---: | ---: |
| Short greedy, control first | 194.09 | 169.71 |
| Short greedy, experiment first | 199.04 | 190.13 |
| Chat high, experiment first | 151.13 | 141.98 |
| Chat off, experiment first | 131.82 | 136.43 |

Short greedy preserved IDs but needed 31 calls instead of 30 and
89 proposals instead of 86. Each Function and Inline pair agreed
within a schedule. Changing schedules changed sampled continuations
for all three seeds in both chat profiles. Treat these as workload
observations, since the sampler consumes different draws. Keep the
existing default. The fixed-width result is specific to this prompt
and cannot establish a general choice of proposal depth.

Repeat the timing trace with fixed two. Each warm request had 54
two-proposal calls (1,838, 1,871 or 1,872 nodes) and one single-proposal
tail. The sums of the connected decode GPU intervals were 755.49 and
758.14 ms. The corresponding wall windows were 862.87 and 853.57 ms.
Even if all time outside those GPU intervals disappeared, the faster
GPU sum would imply about 168 tok/s. With unchanged output and call
counts, reaching 200 tok/s requires cutting at least 120 ms from
those serial GPU intervals, roughly 16%. This is a lower bound for
this schedule. The gaps between the wall and GPU measurements include
instrumentation and synchronization and cannot be assigned to host
compute alone.

### Read grouped heads in gated RMS and Q8 verification projections

Repeat the seven-token fixed-depth test on M5 Ultra (64 GPU cores)
with the Q4_K_M target, BF16 MTP, the short capital prompt, capacity
128, `NXRT_DEVICE_TOKEN_LOOP=0`, `NXRT_SPEC_DYNAMIC_K=0`, draft cap
two and `NXRT_DRIFT_METAL_TIMING=1`. Keep the native backend fixed
and vary the Drift plugin starting from `0b77c2e8b`. Use seeds 42–47
as repeat indices, alternate Function and Inline, exclude the first
warmup pair and report 24 three-row target calls and 36 single-row
draft calls per plugin. Each row uses a separate process.

| Plugin | Target dispatches | Target median ms | Target p95 ms | Draft median ms |
| --- | ---: | ---: | ---: | ---: |
| Control | 1,039 | 8.790 | 8.960 | 1.331 |
| Read permuted gate during RMS | 1,009 | 8.743 | 8.920 | 1.341 |
| Also read permuted activation during Q8 projection | 979 | 8.608 | 8.790 | 1.311 |
| Control repeat | 1,039 | 8.812 | 8.957 | 1.299 |

Each of 30 recurrent layers previously materialized a permutation
on either side of the normalization. Both shaders now map a logical
head to a physical head within the same token. Q8 still shares
weights across the rows of one tile. It maps the two activation
vectors independently because a pair can straddle a head boundary.
Keep the explicit permutation for larger projection batches. The
two changes together removed 60 dispatches and reduced median target
time by about 2% against both controls.

For end-to-end results disable tracing and restore adaptive depth.
Repeat the preceding proposal width benchmark with the unmodified
controller at caps two and three. Compare the final plugin against
the last two adaptive control rows above. Use the same three seeds
and both dispatch orders for the short prompt and chat profiles,
with cap three and loop limit three. The chat controls use the
original controller. For ordinary greedy use the same-process
4K Python protocol with four alternating pairs and loop limit two.

| Prompt | Decode tok/s | First ms | Last ms |
| --- | ---: | ---: | ---: |
| 4K Python MTP cap two | 145.60 → 146.96 | 1851 → 1839 | 2723 → 2703 |
| 4K Python MTP cap three | 138.24 → 139.64 | 1853 → 1832 | 2768 → 2742 |
| Short greedy | 194.09 → 192.82 | 46 → 46 | 536 → 539 |
| 4K Python ordinary | 118.41 → 117.63 | 1779 → 1774 | 2852 → 2853 |
| 4K Python ordinary, reverse load order | 111.26 → 114.94 | 1783 → 1782 | 2940 → 2882 |
| Chat high | 151.13 → 134.84 | 99 → 101 | 728 → 812 |
| Chat off | 131.82 → 131.07 | 101 → 100 | 821 → 825 |
| Chat high repeat | 149.22 → 153.47 | 99 → 99 | 736 → 718 |

Ordinary decode won one of four pairs, then two of four with
reversed load order. After the large initial chat high slowdown,
run control first and repeat seeds 42, 43, 44 twice per plugin
with both dispatches after warmup. The reversal leaves the chat
effect unresolved. Token IDs, publication sizes and proposal
counters matched between plugins for the sampled runs. These
measurements support a reduction in three-row GPU work. Overall
throughput varies by prompt and run order.

The Metal tests compare two through five rows with an independent
Q8 reference at head widths 12 and 132. They exercise pairs crossing
head boundaries, serialized three-row RMS replay and offset rejection.
The implementation uses existing Metal operations and has no chip
model check. Other Apple GPU generations remain unmeasured.

### Workgroup order in expert projections and sparse verification

Start from `324d82e5e` and repeat the previous seven-token fixed-depth
test with the same M5 Ultra, Q4_K_M target and BF16 draft. Swap the
two outer grid axes of one Q4_K shader at a time. Keep the threadgroup
size, routing, reductions and weight format unchanged. In the gate
and up shader, move column groups ahead of routes and update the
router publication guard to use the column axis. In the down shader,
move output slices ahead of tokens. Restore the control between edits.

| Grid change | Three-row target median ms | p95 ms | Draft median ms |
| --- | ---: | ---: | ---: |
| Gate and up | 8.693 | 8.913 | 1.294 |
| Down | 8.587 | 8.778 | 1.314 |
| Unchanged control | 8.583 | 8.683 | 1.310 |

All three produced identical token IDs, publication sizes and proposal
counts. Neither change reduced median verification time. Keep both
original layouts.

For a longer context use the 4,096-token Python input, capacity 4,224
and seeds 42 and 43. Keep the two-proposal fixed schedule. Use the
diagnostic Metal backend with one dispatch per range for the final
96 dispatches. Each of six requests including warmup verified twice
and accepted all four proposals. The target graph grew from 979 to
1,457 dispatches. Over 12 calls the last sparse split and merge
(ranges starting at 1,410 and 1,411) took 75 and 9 µs at median.
The following expert gate and up took 36.5 µs and down took 20 µs.
These are instrumented durations. They include scheduling overhead.

In a third prototype keep the Q4_K control layout. Swap the sparse
split kernel's workgroup axes to place adjacent queries and heads
on the same key split. Leave merge order and partial layouts intact.
The split and merge medians moved to 74 and 8 µs. Repeat with the
regular backend and adaptive range sizing, keeping fixed proposal
depth and `NXRT_DRIFT_METAL_TIMING=1`. Run the prototype first, then
control. Exclude one warmup pair and use seeds 42–45 for four more
pairs per build, giving 16 warm three-row calls.

| Run | Three-row median ms | Single draft median ms |
| --- | ---: | ---: |
| Queries adjacent | 10.250 | 1.535 |
| Original order | 10.616 | 1.592 |
| Original order, repeat | 10.316 | 1.533 |
| Queries adjacent, repeat | 10.282 | 1.534 |

For the reverse run use seeds 42 and 43 after warmup, giving eight
target and twelve single draft calls per plugin. Token IDs, publication
sizes and counters matched in both orders. The apparent 3.4% reduction
shrank to 0.3% on repeat. The draft graph also uses the sparse shader
and showed essentially unchanged time on repeat. Keep the original
order. At 4K the target still exceeds 10 ms even though the short
prompt meets that budget.

### Read TopK scores from the sorted keys

Repeat the 4K Python diagnostic from the workgroup order experiment
on the 64-core M5 Ultra with Q4_K_M, BF16 MTP and the plugin built
from `434abea24`. Keep the native backend fixed. For each plugin
run six seven-token requests including warmup. The last large TopK
selects 512 of 1,057 scores per row, including a constant suffix.
Measure the range starting at 1,396 in the 1,457-dispatch graph.
Report the two verifications separately because they have distinct
timings. Each cell covers six calls, rounded to microseconds.

| Build in run order | First verification µs | Second verification µs |
| --- | ---: | ---: |
| Prior control from the workgroup order experiment | 15 | 24 |
| Sorted keys | 14 | 23 |
| Rebuilt control | 15 | 24 |
| Sorted keys repeat | 13.5 | 23 |

The FP32 workgroup selection kernel already holds the ordered key
for each selected value. Invert the ordering transform on that key
to recover its original bits. A constant suffix uses the retained
suffix key. Limit the binary search for the suffix insertion point
to the requested ranks and skip the search when the last candidate
there already sorts before or ties the suffix. This preserves the
original index ordering on ties.

The Metal payload test runs both directions against Rust
`f32::total_cmp` and checks the value bits and index of every
result. Include negative zero, infinities and NaNs. For a constant
suffix also test prefix lengths 511, 512 and 513 with K = 512.

For end-to-end runs restore the normal backend, disable tracing
and use 128 greedy outputs. For ordinary decode use the alternating
plugin protocol with loop limit two and four paired rounds after
warmup. For MTP use adaptive depth, loop limit two, cap two, and
two warm pairs of Function and Inline per plugin after warmup.

Ordinary decode went from 120.02 to 120.51 tok/s. The median
paired change was +0.075% with two wins in four rounds. Median
first and last token times went from 1,782 and 2,836 ms to 1,796
and 2,848 ms.
MTP measured 147.65 → 146.19 tok/s with median first and last token
times of 1,862 → 1,869 ms and 2,728 → 2,740 ms. The candidate ran
first. Both plugins produced the same 128 IDs, publication boundaries
and counters, including 69 accepted proposals of 104.

For the 96-token chat profiles use cap three, loop limit three
and seeds 42–44. Compare each with the unchanged plugin from
the grouped head experiment. Tokens, publication boundaries and
proposal counts matched for every seed. The earlier high and off
medians were 134.84 and 131.07 tok/s. This run measured 149.28 and
120.44 respectively. These were separate runs with substantial
variation in both directions.
Repeat off back to back with a fresh control and then the candidate.
The medians were 131.10 and 131.64 tok/s with matching results.
The measured gain is local to the ranking range. These data do
not establish an end-to-end speedup.

### Merge a short run across a TopK sorting boundary

Use the same M5 Ultra, Q4_K_M target, BF16 drafts, 4K Python prompt,
capacity 4,224 and seven-token diagnostic as in the preceding experiment.
Start with the selected plugin from `e0b8e6878`. Keep two proposals
and disable adaptive depth and the device loop for GPU range timing.

The number of scores preceding the constant suffix changes during
generation. Even a single additional score after 1,024 used to grow
the workgroup sort to 2,048 slots. Instead, if K fits the complete
power-of-two block and there are at most 32 extra scores, sort that
block and insert the extras by rank. Only the first K entries of the
sorted block can still win. Each extra follows all equal scores in the
sorted block and all earlier extras tied with it. The upper half of
the index buffer can store the winning slots because the unsorted
extras retain their original positions.

| Variant | First verification µs | Second verification µs |
| --- | ---: | ---: |
| Previous sorted keys | 14 | 23 |
| Separate rank buffer | 14.5 | 16 |
| Reuse the upper half of the index buffer | 15 | 15.5 |
| Compare ties by slot, final build | 15 | 16 |

These medians cover six calls per column at the last large TopK
range. The final kernel trades one microsecond on the first call
for seven on the second. It uses the same threadgroup storage
and device requirements as the control.

For the longer diagnostic increase output length to 128 and use
seed 42. Include one warmup pair and one measured pair. Each of
the four requests performed 55 verifications with a fixed proposal
cap of two. They accepted 72 of 109 proposals. Compare the same
range for each verification position over 220 calls per plugin.

| Verification positions, one-based | Control median µs | New median µs |
| --- | ---: | ---: |
| 1 | 14 | 15 |
| 2–14 | 22 | 16 |
| 15–28 | 22 | 17 |
| 29–42 | 22 | 17 |
| 43–55 | 22 | 18 |
| All 220 calls | 22 | 17 |

The p95 for that range went from 23 to 19 µs. The full instrumented
target median moved from 10.476 to 10.526 ms and the single draft
median from 1.541 to 1.544 ms. Timing individual dispatch ranges
changes scheduling. The improvement was specific to the ranking
kernel and did not establish a faster target graph.

For throughput disable Metal timing, restore adaptive depth and
set the device loop limit to two. Run one plugin at a time with
a warmup pair and two more Function and Inline pairs using seeds
42 and 43. Use 128 greedy outputs, first MTP with a cap of two,
then ordinary, candidate before control. A separate trial with
both MTP engines resident was stopped during warmup after more
than two minutes with no measured pair. It contributes no samples.

| Mode | Decode tok/s | First ms | Last ms |
| --- | ---: | ---: | ---: |
| Ordinary | 118.54 → 117.86 | 1,766 → 1,813 | 2,839 → 2,891 |
| Adaptive MTP | 147.80 → 139.78 | 1,837 → 1,891 | 2,698 → 2,798 |
| Adaptive MTP, candidate repeat | 147.80 → 145.76 | 1,837 → 1,852 | 2,698 → 2,724 |
| Adaptive MTP, consecutive control and candidate repeat | 146.00 → 147.49 | 1,857 → 1,846 | 2,729 → 2,707 |

Across these adaptive comparisons both plugins returned 128 identical
IDs with the same publication boundaries and accepted 69 of 104
proposals. Repeating the control and candidate in succession reversed
the direction of the throughput change. The measurements establish
a lower cost for the ranking range over the long run. They do not
establish an end-to-end throughput improvement.

Repeat the preceding chat high and off protocol with the new plugin.
All three seeds matched token IDs, publication boundaries and
acceptance statistics for each profile. High measured 147.90 tok/s
and off measured 124.61 tok/s, compared to 149.28 and 131.64 in
the previous run. These short prompts do not exercise the same
4K sorting boundary. The separate runs leave the chat throughput
effect unresolved.

### Measure overlapping Metal command buffers during sparse prefill

With `NXRT_DRIFT_METAL_TIMING=1`, read `gpu_span_ms` for the time
from the earliest valid command buffer start to the latest end of
one graph execution. This span includes gaps. The existing `gpu_ms`
sums individual command buffer durations and can count overlapping
intervals more than once. `wait_ms` starts after encoding, when
previously submitted work may already be executing. Use request
timestamps for user-visible latency.

Start at `4c809f8f9` on the 64-core M5 Ultra. Use the Q4_K_M and
BF16 MTP seven-token diagnostic with 4,096 Python tokens, capacity
4,224, seeds 42 and 43, fixed depth two and device loop disabled.
Use the regular backend built from pinned ML Drift with this timing
change and the default range sizing. Compare two CLI builds with
the same Drift plugin. For the prototype only, unsqueeze the
negative-infinity score mask on the last axis, multiply unmasked
TopK indices by the group size, add the offsets, then use Where
to fill all excluded offsets with −1. This removes Max but adds
a mask view. Keep the original graph in production.

Each warm request executed two 2,509-dispatch prefill graphs,
with 126 submissions apiece. The rows show medians in milliseconds
over four warm requests. Keep the two calls separate.

| Graph | Call | Host wait | GPU sum | GPU span |
| --- | ---: | ---: | ---: | ---: |
| Original | 1 | 842.842 | 843.820 | 843.674 |
| Prototype | 1 | 843.073 | 1075.016 | 844.500 |
| Original | 2 | 888.337 | 889.218 | 889.074 |
| Prototype | 2 | 889.167 | 1134.585 | 890.512 |

The apparent 245 ms increase in the second call's GPU sum corresponds
to a 1.438 ms change in its span. Median time to first token moved
from 1,841 to 1,838 ms. The three-row verification graph retained
1,457 dispatches and a median span of 10.252 ms over eight warm
calls with each build. The original single draft median span was
1.526 ms over 12 warm calls. Tokens, publication boundaries and
proposal counts matched. This trial does not justify the graph change.

### Comparing decode engines and grouped sparse keys

The [oMLX record](https://omlx.ai/benchmarks/performance/2nywvmta)
links a 4K result in its length sweep. Use the 155.5 tokens/s row for
the 4K comparison. The headline 138.6 tokens/s is at 128K. Keep the
oQ8e weights and Lightning MTP label with those numbers. For cross-engine
runs, record the cache precision independently of weight precision, as in
[baseRT's benchmark script](https://github.com/basecompute/baseRT/blob/327354fea49085aace8b169ff7390a230b9003c3/benchmarks/scripts/three_way_benchmark.sh#L48-L60).
The [public baseRT tree](https://github.com/basecompute/baseRT/blob/327354fea49085aace8b169ff7390a230b9003c3/README.md#L233-L249)
distributes its engine separately. The comparison scripts cannot establish
how its Metal kernels schedule expert reads.

A separate experiment worth running is to score each warmed draft width
by expected committed tokens per millisecond. The
[oMLX MTP controller](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/patches/mlx_lm_mtp/batch_generator.py#L2749-L2775)
times whole cycles on the host, periodically probes stale depths and
[compares against plain decode](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/patches/mlx_lm_mtp/batch_generator.py#L3064-L3087).
The [oMLX DFlash controller](https://github.com/jundot/omlx/blob/df629c8376f72887706afd78763fef109e7a0a40/omlx/speculative/dflash/depth.py#L261-L346)
uses conditional acceptance at each position and measured costs. For
example, the expected yield at depth two is 1 + p₁ + p₁p₂ where p₂
is conditional on accepting the first proposal. For sequential MTP the
cost must include both draft steps and any cache repair. Compare against
the existing NXRT acceptance ladder with identical seeds, prompts and
warmed shapes. The measurements below retain that ladder.

In Drift the sparse key list sometimes comes from a closed expansion
of group IDs followed by a tail of individual keys. For aligned groups
of 2, 4, 8, 16 or 32 consecutive keys one atomic OR sets all visible bits
in the group. Clip the last group to the physical key count and merge
the tail into the same bitmap. A shared expansion, a different offset
sequence or a bitmap beyond the scan budget keeps the original path.
This uses the existing 128-thread, 32-lane subgroup capability check.

Repeat the preceding seven-token experiment with the backend at
`eb0e143c8` and change only the Drift plugin. On the 64-core M5 Ultra,
the initial prototype reduced the two prefill graphs from 2,509 to
2,449 dispatches each, three-row verification from 1,457 to 1,397,
and one-row drafts from 139 to 133. Median verification GPU span fell
from 10.252 to 10.184 ms and draft span from 1.526 to 1.516 ms.
After replay validation changes the same dispatch counts measured
10.218 and 1.518 ms. This remains above the 10 ms verification goal.

For throughput turn off timing, enable adaptive width and use 128 greedy
outputs, loop limit two, MTP cap two, seeds 42 and 43. Each cell is the
median of four warm requests alternating Inline and Function. Measure
decode after the first token. The second run reverses plugin order and
includes the final replay checks in the candidate build.

| Run | Path | Control tok/s | Grouped tok/s | First ms, control → grouped | Last ms, control → grouped |
| --- | --- | ---: | ---: | ---: | ---: |
| Candidate first | Ordinary | 118.47 | 126.33 | 1,769 → 1,752 | 2,842 → 2,756 |
| Candidate first | MTP | 147.17 | 151.96 | 1,848 → 1,842 | 2,707 → 2,682 |
| Control first | MTP | 147.33 | 152.23 | 1,858 → 1,827 | 2,717 → 2,662 |
| Control first | Ordinary | 123.34 | 126.60 | 1,758 → 1,751 | 2,789 → 2,755 |

All four runs emitted the same 128 tokens, including across ordinary
and MTP generation. MTP accepted 69 of 104 proposals in 58 verification
steps. Publication sizes matched each path's control. MTP gained about
3.3% in each order. Ordinary control runs varied by nearly five tokens/s,
so use the smaller 2.6% gain for planning until more runs are available.
The short GPU spans alone do not explain the whole throughput difference.

As a separate correctness check, repeat the short CPU-cache chat with
96 outputs, MTP cap and device loop limit three, top-k 20 and seeds
42, 43 and 44. Set high to temperature 1, top-p 0.95 and presence
penalty 0. Set off to 0.7, 0.80 and 1.5. All seeds matched the saved
pre-change tokens, boundaries and counters for each mode. Medians over
six warm requests were 149.85 tokens/s for high and 130.14 for off,
with first publication at 99.25 and 101.53 ms respectively. The saved
controls used an earlier backend build, so use these as absolute rates.

### Verification depth, scheduling and sparse reduction order

Use `bd85ceedb`, the same M5 Ultra, Q4_K_M, BF16 MTP and 4,096-token
Python prefix. Set capacity 4,224, 128 greedy outputs, device loop
limit four, `NXRT_SPEC_DYNAMIC_K=0`, seeds 42 and 43, and run one
process per proposal limit. Discard a warmup pair and take the median
over the four subsequent Inline and Function requests. The ID column
is the SHA-256 prefix over little-endian u32 output tokens.

| Depth | Calls | Accepted / proposed | Decode tok/s | First ms | Last ms | IDs |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 71 | 56 / 71 | 145.95 | 1,841 | 2,711 | 6511de0364 |
| 2 | 55 | 72 / 109 | 154.69 | 1,833 | 2,656 | 6511de0364 |
| 3 | 48 | 79 / 140 | 140.33 | 1,851 | 2,757 | 6511de0364 |
| 4 | 46 | 81 / 181 | 93.39 | 1,855 | 3,215 | 84dbc5d14a |

A local greedy scheduling trial compared the existing warmed widths
{1, 2} or {1, 3}. Time each cycle from selection through state repair,
before publication. Use the first two samples per width to initialize
its cost to their minimum. Update with weight 0.2 and clip each new
sample to 1.5 times the estimate. For each position reached through the
first rejection, decay successes and trials by 0.94 before adding the
observation, then estimate conditional acceptance as (successes + 1) /
(trials + 2). Score by cumulative expected yield divided by measured
cost as above. Require a 2% advantage to switch, probing widths after
16 unused cycles. Exclude cooldown from this prototype.

The two limits measured 154.80 and 146.57 tokens/s. Greedy IDs matched
ordinary decoding. With limit two the four warm requests used 55, 62,
55 and 57 verification steps. Limit three used 62 each time. The
0.11 tokens/s difference from fixed two gives little evidence of a
speedup. Timing-dependent block sizes also change random draw order
for sampled decoding. Keep the existing deterministic controller
and the strict publication comparison in the benchmark.

At depth four, five query rows entered sparse prefill. The first
difference was token 49 (newline ID 198 in place of 567). Repeating
with the plugin preceding grouped compaction gave the same IDs and
acceptance trace as the depth-four control. The discontinuity also
matches the earlier multi-row failure at `34ad30b86`.

Keep the decode split and merge order through 16 sparse query rows.
A split owns one head and one query, so threadgroup memory is unchanged.
The extra global partial storage compared with prefill is
`queries × heads × splits × (value_width + 4) × 4` bytes. At 16 rows,
16 heads, 32 splits and width 256 this is 8.125 MiB. Retain prefill for
larger windows. The test compares the first head of the first query
bitwise with single-row decode through 16 rows and checks all rows
against an independent FP32 calculation, including 17-row prefill.

With just this change, fixed four returned `6511de0364` and accepted
86 of 155 proposals over 41 calls. Decode reached 127.54 tokens/s
(+36.6%), first publication 1,981 ms and last publication 2,976 ms.
The slower first publication and changed continuation limit what the
rate says about individual kernels. Compare the full requests. With
Metal timing and only seed 42 the candidate reached 133.24 tokens/s.
The fastest measured fixed width on this input remained two.

The debug Metal replay suite ran five timed executions per arm.
Across 36 sparse fixtures, median synchronous execution time was
456 µs enabled, 1,368 µs with DriftSparseIndices disabled and 452 µs
on reload. Individual enabled/disabled ratios ranged from 0.10 to
1.09, including regressions on some fixtures. This comparison switches
the entire fusion, independently of the row cutoff experiment.

With seed 42, device loop limit seven and two warm requests per
depth, both fixed five and fixed seven matched the full 128-token
ordinary sequence. Five took 40 calls (87 of 188 proposals accepted)
at 122.00 tokens/s. Seven took 38 calls (89 of 242 accepted) at
106.79 tokens/s. Extending the window improved consistency here.
It does not justify selecting a wider default.

Repeat the preceding 96-token chat with fixed four and loop limit
four. High measured 105.60 tokens/s and off 121.86, with first
publication at 98.64 and 100.30 ms. Inline and Function matched IDs,
publication sizes and proposal counters within each of the three
seeds per mode. These sampled continuations have different schedules
from the earlier adaptive measurements.

### Cross-row expert reuse in three-row verification

Start at `9f7982aa4` on the 64-core M5 Ultra. Hold Q4_K_M, BF16 MTP,
capacity 4,224 and fixed depth two constant. Set
`NXRT_DEVICE_TOKEN_LOOP=0` and `NXRT_SPEC_DYNAMIC_K=0`. Separate the
routing census from the timing run because copying intermediate results
changes the schedule.

For the census use 32 outputs and seed 42. Run one warmup pair and
one measured pair. In a disposable Metal diagnostic build, record the
dispatch number and third output ID of each fused gate shader writing
`router_indices`. Select only tables with 48 signed 32-bit words.
On these graphs encode in serial order. Immediately after each gate,
before its storage can be reused, end the compute encoder and blit
192 bytes from that tensor's buffer and offset to a distinct 256-byte
slot in shared memory. Resume encoding and inspect only after command
completion. Production execution has no such copies or barriers.

Read the low words as three rows of eight IDs, checking each row has
eight distinct entries from the 256-expert bank. Keep layer and call
boundaries. For each table count how many experts appear once, twice
and three times. Let those counts be A, B and C. Reading each expert
once saves B + 2C of the A + 2B + 3C logical reads. Pairing only the
first two occurrences saves B + C. Matching only at the same TopK
rank saves the sum of three minus the distinct ID count at each rank.
These are logical weight reuse opportunities. GPU caches can already
satisfy some of these reads.

Use the raw 4K Python prompt for greedy and the short CPU-cache chat
and sampling parameters above for high and off. Each request had 12
full three-row verifications across 40 layers, or 480 tables with
11,520 selections. All four captures per workload matched exactly.
Count one request per workload. Exclude smaller tail verifications.

| Workload | A | B | C | All duplicates | First pair | Same rank only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python greedy | 5,536 | 1,792 | 800 | 29.44% | 22.50% | 6.79% |
| Chat high | 6,223 | 1,840 | 539 | 25.33% | 20.65% | 5.43% |
| Chat off | 5,463 | 1,686 | 895 | 30.17% | 22.40% | 7.82% |

Restore the regular Metal backend for timing. Use the seven-token
4K Python protocol with seeds 42 and 43 and record the median GPU
span of eight warm verifications and twelve warm drafts. In one
prototype both subgroups selected their own expert, eliminating the
initial barrier. Only the original writer published the route table.
For the other two builds, keep TopK separate for short multi-row
gates whose routes fit in a subgroup. In the paired build each lane
read one route. A subgroup sum counted matching predecessors, and
a subgroup minimum found the next matching row. The first occurrence
read each Q4_K gate and up word once for both activations, with
separate FP32 accumulators. The second returned early and the third
used its original dot product. Down projection stayed unchanged.

| Implementation | Verify dispatches | Verify ms | Draft ms |
| --- | ---: | ---: | ---: |
| Independent subgroup routing | 1,397 | 10.718 | 1.566 |
| Fused router control | 1,397 | 10.148 | 1.512 |
| Separate router with paired reads | 1,477 | 10.560 | 1.515 |
| Separate router control | 1,477 | 10.457 | 1.510 |

Token IDs, publication sizes and proposal statistics matched. Confirmed
the paired shader in a separate diagnostic dump. The census used a
longer generation, so its percentages describe available reuse on
that workload only. Separating the router cost 0.309 ms in this trial,
and pairing did not recover that cost. Retain the fused path. A future
experiment could produce pair indices once while publishing routes,
avoiding a search in every output slice.

### Precomputing paired routes

Repeat the seven-token protocol above at `d676cc4ba`. Flatten the
private ID table in the router to remove the separate reshape in each
layer. For the paired variant, put all rows in one workgroup, one
subgroup per row, with up to 32 selections in threadgroup memory.
After a barrier each selected rank finds the first two occurrences of
its expert across rows. Store the partner position for the first, a
skip marker for the second and ordinary work for all other positions
in a private side field. Keep public TopK indices unchanged. The flat
control uses one workgroup per row and the original single-row reads.

In a separate diagnostic build, capture both fields immediately after
routing on the 32-token Python workload. Check that every partner is
in a later row, selects the same expert and has a skip marker. Expand
the work list and check each of the 24 output slots occurs exactly
once. All 1,920 tables passed across four repeated requests with
2,592 pairs per request. Expert sets matched the fused control in every
row. In one table per request, experts 72 and 164 exchanged ranks in
the second row. Token IDs, publication sizes and proposal counters
matched, so this is output agreement with a known intermediate difference.

With the unmodified backend, the median GPU spans in run order were

| Variant | Verify dispatches | Verify ms | Draft ms |
| --- | ---: | ---: | ---: |
| Precomputed pairs | 1,437 | 10.506 | 1.506 |
| Fused | 1,397 | 10.165 | 1.514 |
| Flat | 1,437 | 11.120 | 1.585 |
| Flat repeat | 1,437 | 10.293 | 1.518 |
| Fused repeat | 1,397 | 10.240 | 1.514 |

Draft time also rose in the first flat run, although its kernel was
unchanged. The flat measurements bracket the paired result, so these
trials cannot isolate the cost of matching. Neither alternative showed
an improvement over fused routing on this device. Retain the fused
path and avoid extrapolating this ordering to other GPU generations.

### DFlash2 at 4K and sliding-window mask construction

Repeat the fixed-depth 128-token protocol above with the Q8_0 DFlash2
sidecar, disabling adaptive depth. Set the device loop limit to the
proposal limit. With the pre-change CLI harness used for the depth
sweep and the same Drift plugin the four warm medians were

| Limit | Verify calls | Accepted / proposed | Decode tok/s | First ms | Last ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 69 | 58 / 270 | 78.73 | 1,812 | 3,426 |
| 2 | 79 | 48 / 157 | 74.39 | 1,938 | 3,674 |

Both runs matched the ordinary greedy output digest `6511de0364`.
For a separate trace with limit four, use 12 tokens, seed 42, device
loop disabled and Metal timing enabled. After a warmup pair, the 14
draft calls (456 nodes) had a median GPU span of 6.032 ms. The ten
five-row verifications (1,778 nodes) took 13.992 ms. Exclude the
shorter verification calls near the output limit from that median.
The backend reported about 10 MiB of Host input per draft even though
the graph executor reported no Host uploads. The counters measure
different boundaries. The full window uses ten FP16 history tensors
of shape [1, 2, 2048, 128] backed by Host storage.

For query offset i, the visible history contains the most recent
min(base, max(0, window − 1 − i)) committed positions. Fill the
suffix ending at the next write cursor, wrapping once when needed.
Benchmark only the allocation and construction of the additive mask
with `rustc -O`, window 2,048, eight queries, noncausal noise block
and 10,000 consecutive base positions starting at 4,096. Pass both
dimensions and the resulting vector through `std::hint::black_box`.
Two ABBA rounds gave median times of 9.74 and 1.21 microseconds per
mask. This saves less than 0.01 ms per block. The draft GPU time and
low acceptance rate remain much larger constraints.

Rebuild the CLI harness with this mask change. Greedy at limits two
and four and the short adaptive chat at limit four (high and off,
seeds 42, 43 and 44) retained all IDs, publication sizes and proposal
counters. The repeat measured 84.31 and 80.19 tok/s for greedy and
116.49 and 110.78 for high and off, compared with 118.76 and 113.52
for the earlier chat runs. Run-to-run variation exceeds the isolated
mask savings. Use the rebuilt harness for further comparisons.

### Short attention over long additive rows

Use the same 12-token Q8_0 DFlash2 trace. To locate bottlenecks in a
disposable Metal backend, log the generated shader source by node index,
raise the diagnostic range queue capacity to 512 and set a one-dispatch
range only for the 456-node draft. The five softmax operations at zero-based
indices 80, 163, 244, 325 and 410 each took about 0.34 ms. The value
reductions immediately following them each took about 0.31 ms. These
isolated timings include extra submission overhead. Restore the ordinary
backend for all comparisons below.

The additive bias kept this graph on the separate score, softmax and
value path. Its keys already included the history, so a check for a
separate past input left each row on one thread. Use the existing SIMD
softmax for short multi-query rows with at least 256 keys on capable
Metal devices. Each subgroup computes exponentials in parallel and
broadcasts them in key order for the FP32 sum. Across 14 warm draft
calls the median GPU span fell from 6.032 to 4.503 ms. The five-row
target spans were 13.992 and 14.057 ms respectively.

For dense FP32 values with complete probability vectors, issuing four
independent reads before the ordered accumulation reduced draft time
further to 4.261 ms. The target took 14.077 ms. Keep the zero-weight
guards so masked NaNs cannot contaminate the sum. The aligned variant
requires matching key and probability extents. Retain the original
loop for partial vectors, cache indirection and dynamic bounds.

With timing disabled, repeat the greedy 128-token limit-four benchmark.
The first separate runs measured 80.19 tok/s for the control, 85.35 for
SIMD softmax and 85.13 with both changes. Resolve the small difference
by passing the second plugin via `NXRT_DECODER_BENCH_CANDIDATE` to
`compare_decoder_dispatch`. Load both before warming either, fix the
dispatch to Function and alternate first position across seeds 42–45.
Each row below is a separate paired process on the 64-core M5 Ultra.

| Change | Control tok/s (range) | Candidate tok/s (range) | First ms | Last ms |
| --- | ---: | ---: | ---: | ---: |
| SIMD softmax | 79.16 (77.90–79.97) | 85.29 (84.85–85.61) | 1,847 → 1,843 | 3,451 → 3,332 |
| Aligned values on SIMD | 84.56 (78.91–85.82) | 85.77 (82.66–86.96) | 1,842 → 1,820 | 3,349 → 3,323 |

Each candidate won all four pairs. Wall-clock variability was largest
in the second comparison. Both runs retained the 128 greedy IDs,
publication boundaries and 58 accepted proposals out of 270. Use the
paired differences separately. They do not predict a gain for MTP or
ordinary decode, which have different query geometry.

Repeat with the final plugin and the same CLI as the control, without
paired plugin loading. The 4K greedy run measured 85.12 tok/s with
1,831 ms to first publication and 3,323 ms to last. On the short chat
with adaptive cap four and seeds 42–44, high went from 116.49 to
117.63 tok/s and off from 110.78 to 111.65. First publication took
97.06 and 98.96 ms respectively. All tokens, boundaries and counters
matched each control. The chat differences are within the variation
of separate runs. These measurements cover only the M5 Ultra.

### Pair FP16 value slices in sparse verification

On `4caf8ba6b` a three-row sparse attention workgroup used four SIMD
groups. Each of its two alternating key streams assigned two groups to
64 float4 value slices. With packed FP16 storage, consecutive lanes
selected opposite halves of the same 16-byte vector. Assign one group
per stream and let each lane accumulate both halves independently.
Keep the split boundaries, 16-key softmax tiles, lane reduction and
final stream addition in the same order. Apply this only to multiple
queries with at least 32 head/query pairs and two full groups of slices
per stream on the original path. The final reduction keeps 64 threads.

To isolate the scheduling decision, compile the sparse split and merge
with 16 query heads, two KV heads, width 256, scale 0.0625 and 4,224
packed FP16 positions. For row i, take the first 2,051 − 17i even
indices in a capacity of 2,052. Use fixed finite inputs, compare output
bytes and time a synchronous batch of 24 dispatches with resident
buffers. Rotate the control, a trial staging two 16-score tiles per
barrier, and the paired values variant. Discard one round, then take
the median per call in microseconds over nine rounds on M5 Ultra (64
GPU cores). These are elapsed batch timings with submission overhead.

| Queries | Original | Two score tiles | Paired values |
| ---: | ---: | ---: | ---: |
| 1 | 74.76 | 74.88 | 82.47 |
| 3 | 115.27 | 117.45 | 93.03 |

Paired values won all nine three-row comparisons and lost all nine
single-row comparisons. In a separate sweep they won all nine rounds
each at 2, 3, 4, 8 and 16 queries. All outputs matched byte for byte.
Keep single-query decode on the original path. The paired shader also
matches the dense FP32 reference in
`metal_sparse_packed_value_pairs_match_dense_rows`, including empty
splits, short tails and both split counts.

For the full model, keep the Q4_K_M target, BF16 MTP and 4K Python
protocol with fixed depth and device loop limit two. Use separate
processes with one plugin resident and collect both Inline and Function
samples after warmup. The first control used seeds 42 and 43. Add 44
for the candidate and second control. All runs produced the same 128
greedy IDs as ordinary decode, with 72 of 109 proposals accepted over
55 verification calls. Ordinary decode measured 126.84 tok/s on the
first control. Its one-query path is unchanged.

| Run order | Decode tok/s (range) | First ms | Last ms |
| --- | ---: | ---: | ---: |
| Control | 154.80 (154.23–155.34) | 1,831 | 2,652 |
| Paired | 156.41 (155.05–156.92) | 1,830 | 2,642 |
| Control | 151.85 (151.49–152.08) | 1,840 | 2,675 |

The candidate beat the two control medians by 1.0% and 3.0%. The
spread across controls makes the size of the gain uncertain. In a
separate two-plugin trace with a prototype, verification GPU spans
ranged from 9.934 to 62.318 ms. Avoid using this run to estimate
steady-state latency.

Repeat the short CPU-cache chat with adaptive BF16 MTP cap three,
loop limit three and 96 tokens. Use top-k 20 and seeds 42–44. Set
temperature, top-p and presence penalty to (1, 0.95, 0) for high and
(0.7, 0.80, 1.5) for off. All IDs, publication sizes and counters
matched each profile's control. The six warm samples include both
dispatch modes. The paired version ran first in both comparisons.

| Mode | Control tok/s (range) | Paired tok/s (range) | First ms | Last ms |
| --- | ---: | ---: | ---: | ---: |
| High | 144.82 (79.16–148.63) | 155.85 (86.66–163.31) | 100.56 → 98.43 | 755.90 → 707.56 |
| Off | 127.87 (94.21–160.02) | 132.32 (93.70–161.74) | 100.89 → 100.09 | 844.40 → 817.99 |

These ranges reflect different sampled continuations and run conditions.
Use them for correctness and workload context. The measured rates apply
only to this 64-core M5 Ultra.

For the final latency trace use one plugin per process, control first,
16 greedy tokens on the 4K Python prefix, fixed depth two, seeds 42
and 43, `NXRT_DEVICE_TOKEN_LOOP=0` and `NXRT_DRIFT_METAL_TIMING=1`.
Discard one warmup pair and collect `gpu_span_ms` across four requests.
Use the 1,397-node graph for three-row verification and the 133-node
graph for one-row drafts. The p95 uses linear interpolation between
ordered samples at index 0.95 × (count − 1).

| Phase | Samples per build | Control median ms | Paired median ms | Paired p95 ms | Paired max ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three-row verification | 24 | 10.228 | 9.954 | 10.060 | 10.088 |
| One-row draft | 32 | 1.518 | 1.507 | 1.583 | 1.612 |

All 24 control verifications exceeded 10 ms, compared with five in the
paired build. This meets 10 ms at the median only. Treat the smaller
draft difference as noise since the one-row path did not change.

### How much can a cheaper draft projection buy at 4K?

Repeat the preceding 4,096-token Python protocol with the paired
attention build merged in `5900ff11a`. Use the 64-core M5 Ultra, Q4_K_M
target, 4,224 capacity, greedy, 128 generated tokens, seeds 42–44,
one warmup pair and six measured Inline and Function requests per
process. Disable dynamic depth and use the depth as the device loop
limit (two for plain decode). Run depths one, two, three, plain and
then two with the [Q8_0 draft output matrix](qwen4-sampling.md#quantize-only-the-draft-output-projection).
Leave all other sidecar tensors unchanged. Report medians and exclude the
first token from decode throughput.

| Draft output | Depth | Verify calls | Accepted / proposed | tok/s | First ms | Last ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1 | 71 | 56 / 71 | 146.99 | 1868.48 | 2731.39 |
| BF16 | 2 | 55 | 72 / 109 | 156.08 | 1861.29 | 2676.97 |
| BF16 | 3 | 48 | 79 / 140 | 148.27 | 1828.82 | 2685.76 |
| Plain | 0 | 0 | 0 / 0 | 126.78 | 1751.41 | 2753.24 |
| Q8_0 | 2 | 55 | 72 / 109 | 168.28 | 1827.77 | 2583.39 |

Every run produced the same IDs (`6511de0364`). At depth two the
publication groups and acceptance counts also matched across artifacts.
The Q8_0 draft output improved throughput by 7.8%. Going from BF16
depth two to three saved seven target calls at the expense of 31
additional proposals. At 127 timed tokens the BF16 depth-two run
needs to save about 179 ms to reach 200 tok/s. The 128-token
trace has 66 calls to the 133-node graph and 43 to a 159-node graph.
The uninstrumented kernels in the preceding 16-token timing run took
1.507 and 1.824 ms respectively at the median (32 and 16 samples).
Their weighted sum is about 178 ms. Only a fraction is spent reading
the output matrix. Plan for verification and cycle overhead improvements
as well. This estimate combines different runs and assumes serial costs.

The [oMLX 4K result](https://omlx.ai/benchmarks/performance/jx8jy9ft)
uses oQ8e and Lightning MTP. Its 155.5 tok/s provides context across
artifacts. The [current oMLX chain](https://github.com/jundot/omlx/blob/edc6dcfe4972eb9442d543394d9ce4eb504f3865/omlx/patches/mlx_lm_mtp/batch_generator.py#L5590-L5611)
computes greedy acceptance on device and schedules the next draft
asynchronously. Measure host waits per committed block separately
from the draft and verifier GPU spans. In the [baseRT converter](https://github.com/basecompute/baseRT/blob/327354fea49085aace8b169ff7390a230b9003c3/base-convert/crates/base-convert/src/main.rs#L1328-L1342),
eligible K-quants can retain inline scales and packed GGUF bytes.
Treat the [format's cached backend repacking](https://github.com/basecompute/baseRT/blob/327354fea49085aace8b169ff7390a230b9003c3/base-convert/FORMAT.md#L76-L90)
as a design option. The public converter alone cannot tell us which
layout their proprietary Metal runtime picked.

Repeat the preceding short CPU-cache chat (96 outputs, adaptive cap
three, seeds 42–44) with that Q8_0 artifact. Use top-k 20 for both.
With high effort (temperature 1, top-p 0.95, presence penalty 0)
the six samples had median 169.62 tok/s and range 100.21–178.10.
With thinking off (0.7, 0.80, 1.5) the median was 147.24 and range
104.39–181.57. The preceding BF16 runs measured 155.85 and 132.32.
All three seeds matched their respective BF16 IDs, publication groups
and counts here. Other seeds can diverge when draft weights change.

### One-bit candidate recall on the BF16 draft trace

The [oMLX scan](https://github.com/jundot/omlx/blob/edc6dcfe4972eb9442d543394d9ce4eb504f3865/omlx/patches/mlx_lm_mtp/draft_scan.py#L95-L122)
uses one bit per weight and two BF16 numbers per 128 weights.
Its [candidate projection](https://github.com/jundot/omlx/blob/edc6dcfe4972eb9442d543394d9ce4eb504f3865/omlx/patches/mlx_lm_mtp/batch_generator.py#L2136-L2189)
rescores selected rows. The linked
benchmark record does not establish whether that path ran.

For a local diagnostic repeat BF16 depth two with seed 42, device loop
disabled and Metal timing enabled. In separate diagnostic builds, split
the encoder immediately before the BF16 output projection in the
133-node and 159-node graphs. Blit its 2,048 FP32 input values to shared
memory before the allocation is reused. Read after completion. Both
graphs feed one row to the projection. The four requests including
warmup repeated the same vectors byte for byte. Count one request only.
Discard timings from these builds.

For each row of the 248,320 × 2,048 draft matrix, group weights by
128 and mark those strictly above the group mean. Store the lower
partition mean and the difference of the two means rounded separately
to BF16. For each 32 activations scale by maximum absolute value
divided by 127 (one for all zeros), round to nearest even and rescale.
Score each group as the lower mean times the original activation sum
plus the difference times the rescaled sum over marked positions.
Use NumPy FP32 matrix products for the coarse scores and the reference
BF16 weights expanded to FP32. Count scores strictly above the reference
winner to get its zero-based rank. This emulates the arithmetic without
reproducing the Metal reduction order.

| Candidates rescored | 1 | 16 | 64 | 128 | 256 | 512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference winners retained out of 109 | 62 | 100 | 105 | 106 | 107 | 109 |

Interleave the two traces by graph order, splitting cycles at each
1,397-node verification. Skip the first published token and compare
the first group-size-minus-one predictions of each cycle with the
corresponding emitted IDs. All 72 accepted predictions matched. At
128 candidates the three missed winners ranked 187, 259 and 283
(one-based), all outside accepted prefixes. This assesses a fixed
trace. Changing a proposal can change later states and acceptance.

The packed scan would read 79,462,400 bytes plus 524,288 bytes for
128 BF16 rows versus 1,017,118,720 bytes for the complete projection,
excluding activations, selection and temporary buffers. Test a
device-resident scan and exact rescore on greedy drafts first. Keep
target verification exact. Sampled speculation needs the actual draft
distribution for the acceptance and correction rules. Candidate
recall alone cannot validate that distribution or predict GPU speed.

### Strided buckets for greedy draft selection

Use the preceding 109 BF16 draft inputs to compare alternatives to
a global top-k sort. Split a vocabulary of V rows into B buckets.
Strided bucket j contains row IDs j, j+B, j+2B and so on. Contiguous
bucket j covers IDs from floor(jV/B) to floor((j+1)V/B) exclusive.
Rescore only the highest coarse score per bucket with the original
BF16 weights. Break ties by lower ID. Either layout can discard the
winner when high-scoring rows collide.

For the CPU oracle concatenate one request's raw projection input
captures from the 133-node and 159-node graphs, 66 rows then 43.
The row order does not affect aggregate recall. Use the original
sidecar and a headerless file of little-endian FP32 values.

```sh
uv run --python 3.12 scripts/benchmark_draft_buckets.py "$MTP" inputs.f32 --buckets 512 2048 4096 8192
uv run --python 3.12 scripts/test_benchmark_draft_buckets.py
```

In a local standalone Metal prototype on the same 64-core M5 Ultra,
pack each 128 weights as four masks followed by one word holding the
BF16 gap and lower mean. One 32-lane SIMD group forms eight bit planes
for 32 signed activation codes offset by 128. For each mask, sum the
popcounts of its intersections with the planes weighted by powers of
two, subtract 128 times the mask popcount, and multiply by the activation
scale. Apply the gap and lower mean correction as above. One SIMD group
scores four vocabulary rows. Reduce each bucket with one SIMD group.
Use the same four-row FP32 dot product and SIMD reduction for full and
gathered BF16 rows, followed by argmax.

Each sample encodes all stages for one vector in one command buffer.
Rotate full, 512, 2048, 8192 and 4096 choices by one position per input.
Exclude five warmup rounds. Report median GPU start-to-end microseconds
over 109 vectors, excluding offline packing, model loading and host
submission. The full control uses 512 partial maxima before the final
reduction. The CPU oracle and Metal agreed on all eight match counts.

| Buckets | Contiguous matches | Strided matches | Strided accepted IDs retained | Strided µs |
| ---: | ---: | ---: | ---: | ---: |
| Full | 109 | 109 | 72 | 881.62 |
| 512 | 92 | 107 | 71 | 95.33 |
| 2048 | 101 | 109 | 72 | 76.46 |
| 4096 | 102 | 109 | 72 | 84.50 |
| 8192 | 105 | 109 | 72 | 107.12 |

For a separate local end-to-end experiment start with the BF16 depth-two
4K protocol above, including device loop limit two. In the instrumented
backend replace each draft projection with activation packing, scoring,
2,048 strided bucket maxima and gathered BF16 rescoring. Initialize the
other draft scores to the lowest finite FP32 value and retain the existing
greedy reduction. Leave the target graph's Q8_0 projection intact.
A diagnostic run logged 872 replacements across eight requests, exactly
109 per request on average. Its six measured requests reached median
175.96 tok/s. Disable logging for the comparison below.

| Run | Median tok/s | Range | First ms | Last ms |
| --- | ---: | ---: | ---: | ---: |
| Full before | 153.19 | 150.29–154.92 | 1884.17 | 2717.53 |
| Strided | 174.49 | 173.02–176.36 | 1847.52 | 2577.32 |
| Full after | 154.41 | 151.23–156.95 | 1850.19 | 2675.06 |

All three processes used the same backend build. Other simulator work
was active on this host, so retain both controls. The prototype gained
13.0–13.9% with identical IDs, publication boundaries and acceptance
counts. Reaching 200 tok/s still requires saving about 93 ms across the
127 timed tokens. Do not extrapolate the recall or timing to other
prompts, chips or sampling policies.

Only the CPU replay tool is included here. The local Metal experiment
uses a separately prepared copy of one draft matrix. A production path
needs explicit authoring of approximate proposal selection, validated
weight identity, capability checks and memory accounting. Replacing
an ordinary projection by shape would silently change its semantics.
Keep the original full projection available for arbitrary logits
consumers and sampling paths that need the proposal distribution.

### Direct Q1_0 projection on Metal

The standard GGUF Q1_0 wire format provides a second candidate scorer.
Use the same BF16 draft matrix and FP32 inputs as above. For each 128
weights store the mean absolute value rounded to FP16 followed by 16
bytes of signs, with bit zero first and one indicating a nonnegative
weight. This produces 71,516,160 bytes. The projection consumes FP32
activations directly. It uses the signed scale for each weight without
quantizing the input or materializing a dense weight matrix.

On the 64-core M5 Ultra, use a local variant of
`metal_k_quant_simdgroup_projections_match_cpu_reference` with one
prepared whole graph, a constant packed matrix of shape [248320, 2048]
and one input row per call. Enable `NXRT_DRIFT_METAL_TIMING=1` and
record `gpu_span_ms` for the graph, including output delivery to the
graph boundary. Run the original codec from `024e0e7cb`, the direct
shader and the original codec again in separate processes. Exclude
the first five calls from each set of 109 for timing.

| Q1_0 path | Median ms | Min–max ms |
| --- | ---: | ---: |
| Original codec | 3.1335 | 2.470–6.660 |
| Direct | 0.2850 | 0.282–0.326 |
| Original repeat | 6.2915 | 4.049–6.716 |

The two controls varied substantially. All 109 top IDs in each run
matched the CPU Q1_0 projection. Only 65 matched the original BF16
projection directly. In a separate standalone Metal trial, feeding
these scores through 2,048 strided buckets and rescoring the winners
with BF16 retained 109 of 109 BF16 predictions. That trial kept
intermediate buffers on device and took 134 µs median for the full
selection sequence. The graph timing above exports a full vocabulary
row and uses a different harness. Neither measures generation speed.

Drift selects the direct projection for eligible Q1_0 matrices on
32-lane subgroup devices. The shader reads one byte per lane for
each of four output columns. Sixteen lanes cover a block. Inactive
lanes contribute zero to the reduction for the last unpaired block.
The ordinary BF16 graph and draft policy remain unchanged.

### Explicit strided draft projection

Use a separate draft artifact to enable candidate scoring. The original
BF16 sidecar continues to request a full projection. For a trusted
standalone little-endian GGUF v3 with BF16 `output.weight`, set `MTP`
to the original path and choose an unused output path on a filesystem
supporting hard links. Allow space for the original payload plus the
Q1_0 scorer. The helper writes a new file and does not edit the input.

```sh
export MTP_BUCKETS="$PWD/mtp-strided.gguf"
uv run --python 3.12 scripts/benchmark_gguf_draft_buckets.py "$MTP" "$MTP_BUCKETS" --buckets 2048
uv run --python 3.12 scripts/test_benchmark_gguf_draft_buckets.py
```

Pass `--mtp-model "$MTP_BUCKETS"` in place of the BF16 draft in the
4K and chat commands. The helper adds the [GGUF draft fields](../../crates/onnx-gguf-importer/README.md)
and 71,516,160 bytes of Q1_0 data for this model. During development
the local run used a filesystem clone with the same scorer bytes and
unchanged tensor offsets, omitting two descriptive fields to make room
in its header. The helper preserves the descriptive fields and relocates
the payload as a whole.

Mobius emits standard ONNX operations for the proposal. Reshape the
padded vocabulary into groups of B columns. ArgMax over groups takes
the first maximum per column. Multiply by B and add the column offsets
to recover the original IDs. Gather the corresponding full rows before
casting them to FP32. Compute their dot products and scatter the results
into a vocabulary row initialized to the lowest finite FP32 value.
The internal pad uses negative infinity. Returning negative infinity
for excluded logits would trigger the connected loop's nonfinite check.
Only the proposal graph consumes the scorer. The connected sampler
verifies deterministic proposals against the original target policy.

For the end-to-end comparison use the M5 Ultra with 64 GPU cores,
the Q4_K_M target, Drift Metal, context capacity 4,224 and the same
release build for both sidecars. Disable timing instrumentation for
throughput. Measure one warmup pair then six requests alternating
Function and Inline over seeds 42–44. Use the raw 4K Python prompt,
128 greedy outputs, fixed depth two and device loop limit two. In a
separate seven-output timing run the initial and continuing connected
graphs used 1,734 and 1,767 Metal dispatches respectively.

| Draft | Median tok/s | Range | First ms | Last ms |
| --- | ---: | ---: | ---: | ---: |
| Strided | 169.73 | 90.48–170.41 | 1833.49 | 2589.28 |
| BF16 | 154.51 | 149.81–157.34 | 1835.63 | 2658.85 |

The strided run retained one slow sample. All 128 IDs, publication
groups and acceptance counters matched (72/109 accepted, 55 verifier
calls). The median gain was 9.9%. To reach 200 tok/s still requires
saving about 113 ms across the 127 timed tokens. This portable graph
uses Q1_0 scoring and separate selection and rescore operators. The
earlier local kernel prototype used different arithmetic.

Repeat the short CPU-cache chat with adaptive depth up to three, loop
limit three, 96 outputs, top-k 20 and seeds 42–44. Use temperature 1,
top-p 0.95 and presence penalty 0 for high effort. With thinking off
use 0.7, 0.80 and 1.5 respectively. Other builds ran on the host during
parts of the controls. Retain the ranges and treat rates for differing
continuations as workload observations.

| Mode | BF16 median tok/s (range) | Strided median tok/s (range) |
| --- | ---: | ---: |
| High | 154.35 (92.06–161.70) | 173.56 (102.16–185.12) |
| Off | 124.84 (85.65–165.45) | 148.56 (105.65–189.17) |

All high-effort seeds and off seed 42 matched across artifacts,
including publication groups. Off seed 43 retained the same IDs with
51/101 accepted instead of 50/102. Off seed 44 first differed at
output 62 (one-based), with 48/108 accepted versus 52/107. A change
in deterministic proposals can change how a fixed draw maps to a
verified token. These three seeds cannot establish distributional
equivalence. The CPU and Metal sampler tests independently compare
deterministic proposal verification with a scalar reference.

### Where historical drafts can help

The [oMLX session](https://omlx.ai/benchmarks/performance/2nywvmta)
used Python code, oQ8e weights, INT8 activation prefill and Lightning
MTP on a 64-core M5 Ultra. Its [benchmark driver](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/admin/benchmark.py#L1058-L1067)
requests temperature zero even though the model recipe lists one.
The [throughput calculation](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/admin/benchmark.py#L1128-L1152)
prefers the engine's generation rate when available. The public record
does not give the random prompt prefix, generated IDs or per-step
proposal source. Its length sweep changes the continuation as well as
the attention length.

Repeat the strided experiment above on the same host. Keep the fixed
prefix from the 1K Python experiment, truncate the encoded corpus at each
length, check the round trip and set capacity to prompt length plus 128.
Use one warmup pair, then one Function and one Inline sample with seed
42 for each new length. The 4K row reuses the six measurements above.
NXRT reports 127 tokens divided by elapsed time from first to last
publication. Compare workload trends only, given the different weights,
draft policy, prompt prefix and timing conventions.

| Input | oMLX tok/s | NXRT tok/s | NXRT first ms | Accepted | Eligible / steps | Unique positions | Saved steps at 7 / 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 155.5 | 169.73 | 1833 | 72/109 | 0/55 | 0 | 0 / 0 |
| 8192 | 201.3 | 187.90 | 3727 | 80/93 | 4/47 | 9 | 1 / 2 |
| 16384 | 218.3 | 186.85 | 7615 | 81/91 | 17/46 | 46 | 7 / 11 |
| 32768 | 233.6 | 116.25 | 16712 | 80/92 | 28/47 | 81 | 14 / 21 |

Only the first five columns describe model runs. The last three are
offline estimates on NXRT greedy output. At 32K the final single token
adds one plain step to 46 speculative verifications.

Save a JSON object with integer arrays `prompt` (input IDs), `output`
and `chunks` (the first and second lists in the decoder benchmark's
baseline tuple). Run from the project root.

```sh
python3 scripts/test_measure_draft_lookup.py
python3 scripts/measure_draft_lookup.py trace.json
python3 scripts/measure_draft_lookup.py trace.json --width 15
```

At each recorded boundary, consider the latest 32 occurrences of the
last three tokens including the current one. Pick the longest earlier
suffix match of 12–64 tokens, preferring the most recent tie. Take
2–7 subsequent committed IDs and reserve one output for verification.
Count each matching output position once across overlapping probes.
The saved-step oracle uses hindsight to shorten a proposal and rejoin
the recorded trace at a later boundary. Dynamic programming selects
disjoint replacements. Repeat with a cap of 15 to measure sensitivity.
The [oMLX proposer](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/patches/mlx_lm_mtp/context_copy.py)
also gates wider windows on prior success and pauses after misses.
The oracle ignores these gates, cache repair and the cost of verifying
more rows. It cannot predict throughput or attribute the external score.

For repeated code, test a historical proposal before paying for the MTP
head. Charge the verifier and draft history repair to the same cycle.
For 4K, focus on [direct selected-row rescoring](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/patches/mlx_lm_mtp/batch_generator.py#L1874-L1918)
and [weight reuse across verification rows](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/patches/row_exact_qmv.py).
Preserve reduction order when comparing greedy IDs. The
[baseRT API](https://github.com/basecompute/baseRT/blob/327354fea49085aace8b169ff7390a230b9003c3/include/baseRT/baseRT.h#L890-L922)
separates hidden row capture from GPU token selection and documents
fallbacks for unsupported output stages. Measure both transfers when
evaluating speculative execution. Its public interface alone cannot
establish which kernels ran on this model.

A second 32K pair reached 162.20 tok/s with first publication at
15,711 ms. Both runs returned identical IDs, groups and counters.
At a fixed 16K prompt, increasing capacity from 16,512 to 32,896
gave 170.83 tok/s with identical output and counters. These separate
runs show enough variation to require interleaving before attributing a
slowdown to capacity. Check active lengths in the indexer as well as
attention. The [oMLX verification path](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py#L2290-L2339)
shares index scores across short windows, then restricts each row to
complete causal blocks.

### Check the capture point before tuning DFlash2

The Q8_0 draft used above identifies itself as RadixArk Dflash2. The
[baseRT converter](https://github.com/basecompute/baseRT/blob/327354fea49085aace8b169ff7390a230b9003c3/base-convert/crates/base-convert/src/main.rs#L249-L255)
distinguishes a learned attention input mix for RadixArk from a stream
mean for a different checkpoint. NXRT's [hybrid trunk](../../crates/nxrt-mobius/src/models/hybrid.rs)
takes a mean at layer entry. The [RadixArk configuration](https://huggingface.co/RadixArk/Qwen4-35B-A3B-DFlash2/blob/main/config.json)
lists layers 19, 23, 27, 31 and 35. Validate layer numbering and capture
values against reference rows before changing the graph. Compare
proposal acceptance on identical target IDs. Equal final greedy IDs
alone cannot detect a mismatched draft feature. Carry the feature
semantics explicitly when exporting a sidecar. A model name cannot
establish this contract.

### DFlash2 feature comparison

On the Q8_0 draft from the 4K experiment, the GGUF already gives
block inputs 20, 24, 28, 32 and 36. These follow the five zero-based
output layers in the source configuration. Leave the indices unchanged.
The synthetic two-layer CPU test checks the captured values against
`blk.1.hc_attn.mixed` and `blk.0.hc_attn.mixed` from the independent
[NumPy implementation](../../crates/onnx-gguf-importer/tests/fixtures/qwen4/reference.py)
for token 0, including the first block's per-layer embedding. The full
checkpoint comparison measures acceptance and generation. It does not
provide a reference dump of the full model's internal activations.

Use the trusted unmodified DFlash2 draft as `DFLASH`. Set the
[GGUF feature source](../../crates/onnx-gguf-importer/README.md)
on a separate copy. The benchmark helper keeps all 81 tensor offsets
relative to the aligned payload. Its SHA-256 before and after was
`aca0a060c305411c043037e51dee376598abd45fb9465408cecba6a4d139d448`.

```sh
export DFLASH_MIX="$PWD/dflash-mix.gguf"
uv run --python 3.12 scripts/test_benchmark_dflash_taps.py
uv run --python 3.12 scripts/benchmark_dflash_taps.py "$DFLASH" "$DFLASH_MIX" hc_mix
export NXRT_SPEC_DYNAMIC_K=0 NXRT_DEVICE_TOKEN_LOOP=4
export NXRT_DECODER_BENCH_SEEDS='[42,43,44]'
```

Use each file in turn with `--spec-type dflash2 --dflash-model "$DFLASH"
--spec-draft-max 4` on the same 64-core M5 Ultra, Q4_K_M target, 4,224
capacity, raw Python prompt of 4,096 tokens and 128 greedy outputs.
Use a warmup pair then alternate Function and Inline once per seed,
with Metal timing off. Run each artifact separately.

| Feature | Median tok/s (range) | First ms | Last ms | Accepted | Verifications |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer input mean | 88.02 (86.82–88.12) | 1822.39 | 3263.90 | 58/270 | 69 |
| Learned mix | 114.37 (114.21–114.71) | 1808.79 | 2920.64 | 74/209 | 53 |

All runs matched the 128 greedy token IDs (digest prefix
`6511de0364`). The mix improved median throughput by 29.9% on this
prompt. An earlier pair before sharing the grouped reshape measured
87.97 and 106.39 tok/s with the same IDs, grouping and counters for
each respective feature. The MTP results above remain faster.

For sampling, use the earlier CPU-cache chat prompt with 96 outputs,
the same cap, loop and seeds. Use top-k 20, high reasoning effort with
temperature 1, top-p 0.95 and presence penalty 0, or thinking off with
0.7, 0.80 and 1.5. These runs preceded sharing the grouped reshape
between layer-input taps and normalization. Acceptance pools one
trace per seed. Throughput includes both dispatches per seed.

| Mode | Mean tok/s (range) | Mix tok/s (range) | Mean acceptance | Mix acceptance |
| --- | ---: | ---: | ---: | ---: |
| High | 124.95 (91.42–136.82) | 136.00 (86.04–141.43) | 35.6% | 35.5% |
| Off | 101.91 (91.53–119.32) | 126.16 (110.64–130.52) | 25.9% | 34.1% |

Function and Inline matched within each seed and draft. Across drafts
the first sampled ID difference was at position nine (one-based) for
all six combinations. A different deterministic proposal changes how
the verifier maps draws to IDs. These are different continuations.
Three seeds give no proof of distributional equality. The high-effort
results show that improved acceptance is workload-dependent.

### Selected BF16 row dot products

For the strided draft above the 2,048 selected BF16 rows each contain
2,048 elements. Gathering them writes 8 MiB before the cast, FP32
multiplication and reduction. Drift can read the selected weights into
registers, widen each pair of BF16 values and accumulate against the
shared FP32 activation. It returns four scores and a bounds flag per
group. Both halves of each signed INT64 index participate in validation.
A shared intermediate or unsupported layout retains the ONNX chain.
The fast path needs a 32-lane subgroup and five buffer arguments.
The reduction order can affect low bits of the scores.

Use the explicit strided artifact, 64-core M5 Ultra, 4K Python prompt,
fixed MTP depth two, 4,224 capacity, device loop limit two, seeds 42–44
and the same release CLI and native Metal backend for both plugins.
For GPU spans use 48 greedy outputs with `NXRT_DRIFT_METAL_TIMING=1`.
Exclude the warmup pair and group the six measured requests by dispatch
count. These spans include the connected draft and verification work.

| Control dispatches | Fused dispatches | Samples per plugin | Median GPU ms before / after | p95 ms before / after |
| ---: | ---: | ---: | ---: | ---: |
| 1739 | 1729 | 18 | 11.715 / 11.517 | 11.839 / 11.654 |
| 1772 | 1762 | 60 | 11.866 / 11.430 | 11.951 / 11.527 |
| 1773 | 1763 | 36 | 11.884 / 11.430 | 11.955 / 11.560 |

For throughput disable timing and generate 128 greedy tokens. Each cell
has six requests after one warmup pair. Reverse plugin order on the
second pass. Other activity on this shared host can affect timings.

| Order | Control tok/s (range) | Fused tok/s (range) | First ms before / after | Last ms before / after |
| --- | ---: | ---: | ---: | ---: |
| Fused first | 158.74 (143.29–167.84) | 170.07 (169.15–170.77) | 1882.09 / 1836.60 | 2682.33 / 2584.07 |
| Control first | 167.87 (161.97–169.21) | 174.10 (173.52–176.03) | 1839.99 / 1837.01 | 2598.69 / 2566.47 |

The second pair improved median throughput by 3.7%. The first control
had a wider spread and slower prefill, so its larger difference may
include unrelated variation. Both pairs preserved the complete greedy
sequence, publication groups and 72/109 accepted across 55 calls.

Repeat the strided CPU-cache chat with adaptive MTP up to three,
loop limit three and 96 outputs. Across both modes and all three
seeds the two plugins matched on IDs, publication groups and counts.
High effort rose from 165.61 to 178.13 tok/s. Thinking off fell from
147.81 to 143.14 tok/s. The six fused off samples ranged from 103.47
to 180.52 tok/s across seeds and dispatches. This run does not
establish a consistent speedup in sampled chat.

### Price the next proposal before increasing depth

The [oMLX controller](https://github.com/jundot/omlx/blob/9f86abb63f5c23066933cc9a96e0f35e4b3c40c7/omlx/patches/mlx_lm_mtp/batch_generator.py#L3059-L3092)
tracks conditional acceptance by position. For two proposals its
expected progress is `1 + p1 + p1*p2` tokens. A third adds only
`p1*p2*p3`. Divide progress by full cycle time at each depth, including
draft, verification and state repair. Include ordinary decode in the
comparison. When measuring asynchronous work, use elapsed time across
completed blocks. Charging only submission time rewards a deeper queue.

At `caf376d2c`, [NXRT's controller](../../crates/nxrt-engine/src/native_speculative/dynamic_k.rs)
tracks aggregate acceptance and changes among prewarmed widths.
With a draft cap of three the available positive widths are one and
three. Raising the cap from two replaces the two-proposal option.
The [baseRT rollback contract](https://github.com/basecompute/baseRT/blob/327354fea49085aace8b169ff7390a230b9003c3/include/baseRT/baseRT.h#L779-L795)
also illustrates why width matters for arithmetic. It documents
row-dependent small matrix kernels and a separate bit-exact mode.
A cost model should distinguish the actual row counts and validate
both full acceptance and partial rollback.

Repeat the preceding strided CPU-cache chat on the same 64-core M5
Ultra. Hold `NXRT_SPEC_DYNAMIC_K=1`, device loop limit two, capacity
4,224, 96 outputs, top-k 20 and seeds 42–44 fixed. Run high then off
at cap two, then high and off at cap three. Use temperature, top-p and
presence penalty (1, 0.95, 0) for high and (0.7, 0.8, 1.5) for off.
Measure the median across both dispatches for each seed together
(six samples per cell). Count proposals and accepted tokens once
per seed, excluding warmup.

| Mode | Draft cap | Median tok/s | Range | Accepted / proposed | Verifications |
| --- | ---: | ---: | ---: | ---: | ---: |
| High | 2 | 183.39 | 140.26–188.00 | 162 / 218 | 119 |
| High | 3 | 144.10 | 93.06–170.39 | 166 / 286 | 114 |
| Off | 2 | 162.05 | 119.41–167.06 | 154 / 231 | 131 |
| Off | 3 | 111.80 | 68.30–147.99 | 160 / 301 | 119 |

At high effort the larger cap proposed 68 extra tokens and saved five
verifications. With thinking off it proposed 70 extra and saved 12.
Both dispatches matched IDs, publication groups and counters within
every seed and configuration. All six cross-cap ID comparisons
differed. [Verification draws](../../crates/nxrt-engine/src/sampling.rs)
depend on the accepted prefix and whether it reached the end of the
draft. Changing width can change the sampled continuation. Run order,
timing spread and different continuations preclude a causal speedup
claim. Keep the width policy deterministic for seeded comparisons.
Evaluate a calibrated cost table on held-out prompts with frozen costs
and compare greedy IDs separately before adopting a new policy.

### Check activation reuse with alternating plugin order

On the same build, use the 4K Python prefix, 128 greedy outputs,
capacity 4,224, ordinary decode and loop limit two. In the mixed Q8
and half projection, try computing eight Q8 columns per subgroup in
place of four. Reuse both activation vectors and preserve each dot's
reduction order. Separate processes measured 123.36 tok/s for control
and 126.26 for the candidate. With both plugins loaded, alternate the
first plugin each round after warmup, using Function for both and
seeds 42–46. Control won all five pairs with median 126.61 versus
125.11 tok/s. A second version using compiler-unrolled arrays gave
118.49 versus 121.91, with control ranging from 105.34 to 127.08.
Both comparisons preserved output IDs. Neither experiment justified
changing the kernel default.

### Recheck an intermediate proposal width at cap three

Repeat the 4K Python greedy benchmark with the strided draft sidecar,
128 outputs, capacity 4,224, adaptive cap three, device loop limit
three, seeds 42–44 and the same Drift plugin from `caf376d2c`.
The CLI harness compares both Function and Inline after a warmup
pair. Run control first once, then the candidate first twice. For the
experiment set the middle rung to `(max_k - 1).clamp(1, 3)` after
normalizing the cap to at least one. With an
intermediate width a complete rejection at depth three now backs
off to two, and a remaining budget of three tokens can use two
proposals and one bonus. This adds one verification shape at this
cap, within the existing three-entry budget. Fixed depth and
adaptive caps other than three keep their previous choices.

| Run order | Widths | Median tok/s | First publication ms | Last publication ms |
| --- | --- | ---: | ---: | ---: |
| First | 1, 3 | 162.62 | 1,836 | 2,617 |
| Second | 1, 2, 3 | 173.14 | 1,829 | 2,564 |
| First in repeat | 1, 2, 3 | 155.01 | 1,907 | 2,740 |
| Second in repeat | 1, 3 | 163.80 | 1,854 | 2,631 |
| First in third pair | 1, 2, 3 | 170.02 | 1,844 | 2,589 |
| Second in third pair | 1, 3 | 165.29 | 1,843 | 2,612 |

Every greedy run returned the same 128 IDs (`6511de0364`). The
intermediate width reduced target calls from 53 to 50 and changed
acceptance from 74/133 to 77/130. The runs used separate processes
and other tests ran between some processes. The timing spread makes
the call count the more reproducible observation.

Repeat the preceding 96-output sampled chat experiment with cap and
loop limit both three. Run the new build first. High effort measured
168.48 tok/s versus 164.35 on the old build, despite 123 versus 114
total verifications across three seeds. Thinking off measured 164.94
versus 150.57, with 119 verifications in each build. Within each
build both dispatches agreed on IDs, publication groups and counters.
All six sampled sequences changed across builds. The change affects
the verification draws described above, so these rates describe
different continuations.

For a counterexample, use the raw prompt `The capital of France is`,
capacity 128 and 96 greedy outputs, candidate first. The intermediate
width preserved all IDs but needed 31 calls and 89 proposals versus
30 and 86. Median throughput fell from 236.97 to 225.97 tok/s and
last publication moved from 447 to 467 ms. This repeats the earlier
short-prompt result with the strided draft. See also the
[12-seed comparison](qwen4-sampling.md#draft-width-after-transient-buffer-reuse).
Keep the default. A controller that accounts for cost should demonstrate
benefit on both prompts before replacing the current policy.

### Direct four-element reads for packed sparse attention

Repeat the [paired value experiment](#pair-fp16-value-slices-in-sparse-verification)
at `e25bfc875` on the 64-core M5 Ultra, rotating two variants for
15 measured rounds after one warmup. Keep identical packed FP16
keys and values and 24 synchronous dispatches per batch. Instead of
selecting two words from an int4, address each four-channel slice
as a half4 when the full slice count fits signed 32-bit indexing.
The cache stays in place. Split boundaries, FP32 reductions and
masked lanes stay unchanged. All output bytes matched.

| Queries | Control µs | Direct µs | Faster rounds |
| ---: | ---: | ---: | ---: |
| 2 | 82.31 | 81.88 | 9/15 |
| 3 | 92.11 | 90.28 | 14/15 |
| 4 | 103.99 | 101.69 | 14/15 |
| 8 | 150.71 | 145.91 | 14/15 |
| 16 | 232.84 | 225.06 | 15/15 |

The one-query shader is unchanged. Separate trials with 64-bit
indexing won only seven of 15 three-query rounds and two of 15
eight-query rounds. Use the original reader outside the paired
layout or if the index bound fails. Run the Metal test
`metal_sparse_packed_value_pairs_match_dense_rows` to compare
dense, packed values only and both banks packed, including empty
rows and partial splits.

For the Q4_K_M target with the strided draft sidecar, use the 4K
Python prefix, capacity 4,224, fixed MTP depth two and seeds 42–44.
Measure seven greedy outputs with the device loop disabled and Metal
timing enabled. Compare one plugin at a time. Two complete instances
in one process exceeded the available Metal memory. The 12 warm
three-row GPU spans had median 9.953 ms before and 10.006 ms after,
with p95 10.048 and 10.378 ms. The 18 single-row draft calls measured
0.804 and 0.814 ms at median. These spans exclude host time. The
seven-token prompt continuation accepted all proposals, so use the
128-token run for throughput.

Disable timing and use loop limit two for 128 greedy outputs. Run
the candidate first. The six warm samples measured 170.87 tok/s at
median versus 170.94 for control. First publication took 1,860 versus
1,836 ms. Both produced the same IDs, publication groups and 72/109
acceptances in 55 calls. This experiment establishes a local sparse
kernel gain. The full request difference is too small to infer a
throughput gain.

In the short sampled chat with adaptive cap and loop limit three,
both modes reproduced the previous control IDs, publication groups
and counters for all three seeds. The new plugin measured 178.82
tok/s at high effort and 148.84 with thinking off. The previous
control measured 164.35 and 150.57 in separate runs.

### Extract Q4_K codes before converting to byte vectors

For a packed word `q`, mask with `0x0f0f0f0f` to keep the low four
bits of each byte. For the high codes shift the word right four bits
before applying the same mask. This clears all bits imported from
neighboring bytes. Reinterpret each result as four unsigned bytes
and convert directly to FP32. Keep scale and minimum decoding,
dot accumulation order, routing and shared-expert handling unchanged.

To isolate the arithmetic on the 64-core M5 Ultra, build a Drift
graph with 24 copies of the same shader and distinct outputs,
sharing immutable Q4_K banks across copies. Time a batch of four
synchronous graph executions and divide elapsed time by 96. This
includes amortized binding and dispatch time and uses warm weights.
Use 256 experts, eight selected per token, input and output widths
2,048 and intermediate width 512. Compare the fused normalized router
and gate/up separately from the down mixture. For the latter use
even expert IDs in ascending order without shared experts. Compare
all outputs byte for byte, including route IDs and coefficients.

Rotate six versions, discarding the first round and measuring 25.
Compare byte masks, word masks before or after shifting with signed
and unsigned conversion, and a word mask on the low codes alone.
The table compares the original and unsigned post-shift word mask.
Each entry is median microseconds followed by the number of rounds
where the word mask was faster. All output bytes matched.

| Rows | Gate/up before → after | Wins | Down before → after | Wins |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 21.19 → 21.13 | 16 | 15.65 → 15.02 | 15 |
| 2 | 27.60 → 27.58 | 13 | 20.48 → 19.13 | 17 |
| 3 | 34.71 → 34.05 | 20 | 24.08 → 23.57 | 17 |
| 4 | 42.49 → 41.23 | 22 | 30.15 → 29.73 | 17 |
| 8 | 72.57 → 70.27 | 22 | 44.99 → 44.73 | 19 |

Use the preceding seven-token 4K experiment with the strided sidecar
and fixed depth two. Run the word mask first, then the byte mask
at `f0ec9b175`. With no connected loop, read the GPU span of each
graph after the warmup pair. The 12 three-row verifications moved
from 9.964 to 9.907 ms at median and 10.057 to 10.022 ms at p95.
The 18 one-row draft calls moved from 0.810 to 0.804 ms at median.
These deltas are small relative to run-to-run variation. Seven tokens
gave only two full-accept cycles per request.

Use the Metal test
`metal_v5_q4k_grouped_prefill_matches_single_token_decode` for the
scalar FP64 comparison. Each block includes a rotating word with
bytes F0, 0F, FF and 00. Repeat with tensor operations disabled.

For throughput use the 4K Python prefix, capacity 4,224, 128 greedy
outputs, loop limit two and timing off. In separate processes the
six-sample ordinary median fell from 127.16 to 124.35 tok/s. Repeat
with both plugins in one process and
`NXRT_DECODER_BENCH_CANDIDATE` pointing to the word-mask plugin.
Use seeds 42–49, alternate which plugin runs first and keep Function
dispatch fixed. The new version won six of eight pairs with median
125.74 versus 125.58 tok/s. Both produced the same IDs throughout.
The median of the eight paired percentage changes was +0.73%.

The short CPU-cache chat with adaptive depth and loop limit three
preserved token IDs, publication groups and acceptance statistics for
seeds 42–44 in both sampling modes. High effort measured 179.78 tok/s
versus 178.82 previously and thinking off measured 153.79 versus
148.84. These are separate runs on one prompt.

For 128 greedy outputs at fixed MTP depth two the first word-mask
run measured 155.97 tok/s versus the earlier control at 170.87.
Repeat both builds under one host lock in separate processes,
control first. Median throughput rose from 175.48 to 176.68 tok/s,
first publication moved from 1,828 to 1,829 ms and last publication
from 2,551 to 2,548 ms. All runs preserved the greedy IDs, groups
and 72/109 acceptances in 55 calls. The isolated arithmetic benefit
is clearer than the end-to-end change.

### Read FP32 key banks directly in masked score reductions

The [oMLX selection code](https://github.com/jundot/omlx/blob/df629c8376f72887706afd78763fef109e7a0a40/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py#L2392-L2417)
distinguishes single-row selection from multi-row scoring. In Drift the
existing masked score pattern expected a widening Cast. A native FP32
bank has no Cast, leaving a full transpose and weight conversion before
each of ten very narrow products. At 4,224 capacity each bank has
1,056 rows of 128 floats. The ten transposes alone write 5.16 MiB
per token in ordinary decode.

Repeat the preceding Q4_K_M Python benchmark against `726143a2a` on
the 64-core M5 Ultra. Use 4,096 prompt tokens, 128 greedy outputs,
loop limit two and no timing instrumentation. A first implementation
reused the packed shader's parallel reduction with FP32 reads. With
the two plugins interleaved in Function mode and seeds 42–47,
ordinary throughput rose from 126.21 to 129.62 tok/s. The candidate
won all six pairs and preserved the token sequence.

At fixed MTP depth two, this version reduced the three-row verifier
from 1,402 to 1,332 nodes but changed the seventh greedy ID from
264 to 1132. The first six matched. Across 128 outputs, acceptance
changed from 72/109 to 71/111 and the median rate from 176.63 to
172.38 tok/s. Reject that comparison as evidence of a speedup.
A close score match against a scalar reference alone does not
establish that downstream TopK selects the same blocks.

Keep the reduction unchanged and explicitly request a flat view
of the FP32 bank. Read slice `key * (depth / 4) + channel`. This
restored the 128 IDs (digest prefix `6511de0364`), publication
groups, and 72/109 acceptances in 55 calls. The isolated change
implicates layout or addressing, though it does not identify the
first differing GPU value. Replaying with a separate serial dot
loop also matched the first seven IDs. Keep the existing shaders.

The seven-output diagnostic with device loop disabled and Metal
timing enabled measured a median 9.852 ms across four three-row
spans and 0.800 ms across six one-row draft spans. The verifier
had 1,332 nodes and the one-row draft had 136, down from 1,402
and 142. These small samples exclude prefill and host work.

For the full fixed-depth run use seeds 42–44 with a Function and
Inline sample per seed after warmup. Separate processes measured
176.63 tok/s on the control and 173.08 with flat reads. Repeating
under one host lock in reverse order gave 178.93 with flat reads
and 176.75 on the control. First publication in that pair was
1,828 ms for both. The direction changed between runs. Count this
as a reduction in dispatches with inconclusive MTP throughput.

Repeat the 96-output CPU-cache chat with adaptive depth and loop
limit three on the same seeds. Keep top-k 20. High effort (temperature
1, top-p 0.95, presence penalty 0) measured 181.89 tok/s and thinking
off (0.7, 0.80, 1.5) measured 154.84. The previous measurements were
179.78 and 153.79. All IDs, groups and speculative counters matched
within each mode and seed. These are separate runs.

For the final ordinary decode comparison rerun the interleaved
Function pair above with the flat plugin, seeds 42–47. Median
throughput rose from 125.43 to 127.80 tok/s (+1.9%). All six pairs
improved, by 0.89 to 3.69 tok/s, with identical output IDs. This
leaves a 52.2 tok/s gap to the lower ordinary target of 180.

For a long-context correctness check, repeat the 32,768-token row
from the length sweep with capacity 32,896 and seed 42. Function
measured 167.73 and Inline 134.55 tok/s, with median first publication
at 15,848 ms. Both matched the earlier 128 IDs, groups and acceptance
(80/92). Large variance and intervening changes preclude attributing
the difference from the historical 116.25 tok/s to this fusion.

### Keep short TopK comparisons in registers

At 32,896 capacity a pooled index score row has 8,224 keys and
one padding element. TopK retains 512. The split path sorted blocks
of 512 with a workgroup barrier after every bitonic step, then used
the same barriers while merging the winners. With aligned 32-lane
subgroups, XOR partners at distances 16 through 1 stay within the
subgroup. Keep both the sortable key and the original index in
registers for these steps. Retain a workgroup barrier between
register passes and shared-memory comparisons. Use 512 threads on
devices that support that width for blocks of at least 512, with
128 as the fallback. The partial tensors and dispatch count stay
unchanged. A separate trial adding a middle merge stage on eight
splits slowed the isolated three-row case.

Compare against `4a921e5e6` on the 64-core M5 Ultra with the same
Metal backend. Use the `check_topk` fixture in
[the Metal test](../../crates/nxrt-ep-drift/src/drift/tests/decoder_block/prefill.rs)
with largest first. Use its repeating 251-value pattern, filling
each row from the active count onward with negative infinity.
For timing, repeat the prepared Dispatch 32 times in one
`device.execute` call using the same shared buffers. Measure wall
time around each call divided by 32. Exclude graph construction,
compilation and reference checks. Discard five batches then take the
median of 20 batches. Alternate test binaries in candidate, control,
control, candidate order four times under the host lock. Report the
median of eight medians in microseconds. These times include
amortized command submission and wait time. Single-dispatch GPU
timings varied considerably more.

| Rows | Channels | Active | K | Control µs | Register merge µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 2081 | 2048 | 512 | 71.5 | 53.4 |
| 3 | 4129 | 4096 | 512 | 68.2 | 39.9 |
| 1 | 8225 | 8192 | 512 | 79.1 | 43.3 |
| 3 | 8225 | 8192 | 512 | 84.6 | 50.5 |
| 3 | 8225 | 2048 | 512 | 66.9 | 43.4 |
| 3 | 8225 | 0 | 512 | 36.5 | 30.5 |
| 3 | 16385 | 16384 | 512 | 108.4 | 57.1 |
| 3 | 32769 | 32768 | 512 | 136.1 | 67.3 |

Repeat the 32K greedy MTP test above. Both 128-ID sequences and
publication groups matched, with 80/92 acceptances. Function and
Inline reached 98.86 and 181.73 tok/s versus the previous 167.73
and 134.55. First publication took 15,586 ms at the median versus
15,848 ms. The large spread with a single sample per dispatch
prevents a throughput conclusion. At 4K with three seeds and both
dispatches, fixed-depth MTP measured 178.51 tok/s, first publication
1,828 ms, last publication 2,543 ms. This falls within the earlier
range. All IDs, groups and counters matched.

For a paired comparison, use the 8,192-token Python corpus prefix,
capacity 8,320, ordinary greedy decode, loop limit two and 128 outputs.
Hold Function dispatch fixed and interleave plugins in the same process
as in the previous ordinary comparison with seeds 42–47.
Median throughput increased from 114.20 to 117.85 tok/s and first and
last publication moved from 3,625 and 4,744 ms to 3,586 and 4,664 ms.
Both builds got faster over the session. The candidate won all six
pairs with a median paired change of +2.53% and identical IDs.

The same short chat with adaptive MTP and seeds 42–44 produced
182.55 tok/s at high effort and 153.68 with thinking off. IDs,
publication groups and speculative statistics matched each control.
The short prompts do not isolate the long-row TopK path.

### How much can fewer Metal calls save at 4K?

On the 64-core M5 Ultra at faf7774ef, use the 4,096-token raw Python
prefix above, Q4_K_M target, capacity 4,224 and 128 greedy outputs.
Use the [paired dispatch harness](qwen4-sampling.md) with
`NXRT_DECODER_BENCH_SEEDS='[42,43,44]'`, `NXRT_DRIFT_METAL_TIMING=1`
and `NXRT_SPEC_DYNAMIC_K=0`. Capture stdout and stderr together.
Use `NXRT_DEVICE_TOKEN_LOOP=2` for ordinary and connected runs and
0 for split. Both MTP runs use two proposals and the same strided
Q1_0 shortlist with BF16 rescoring. All three produced identical IDs.
Both MTP runs accepted 72 of 109 proposals over 55 verification steps.

After one warmup pair per mode, take independent medians across six
samples per mode. These are separate instrumented runs. The table
describes where time went on this workload, with no adjustment for
run order or tracing overhead. See [all samples](qwen4-4k-metal-timing.csv).

| Mode | Decode calls | First to last ms | GPU span ms | Other Metal ms | Outside Metal ms | tok/s | GPU span alone tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 64 | 984.18 | 894.74 | 34.51 | 54.68 | 129.04 | 141.94 |
| Split MTP | 164 | 788.61 | 635.63 | 63.02 | 89.12 | 161.04 | 199.80 |
| Connected MTP | 55 | 718.94 | 621.64 | 28.73 | 68.71 | 176.65 | 204.30 |

For sequential calls, sum each call's GPU span to include gaps and
avoid double counting overlapping command buffers. Other Metal time
is encode + wait + read minus that span. Outside Metal is the remaining
first-to-last publication time. Divide the 127 subsequent tokens by
each elapsed interval. The GPU-only column holds the observed spans
fixed and removes all remaining time. It is a diagnostic estimate.
Changes in scheduling can also change the spans themselves.

Ordinary decode needs 705.56 ms for 180 tok/s. Even eliminating all
time outside GPU spans leaves 189.19 ms to save inside them. Split
drafts took 0.790 and 1.115 ms at median for the two graph sizes
(p95 0.821 and 1.143). Three-row verification took 9.762 ms at median
and 9.945 at p95. At the observed acceptance, 55 verifications at
that median alone would take 537 ms. Reaching 250 tok/s in 508 ms
requires cheaper verification or fewer steps. Connected MTP needs
another 83.94 ms to reach 200 tok/s.

The graph sizes below identify this specific trace. Inspect graph
boundaries again after changing a model, fusion or proposal policy.
The parser checks the ordered prefill prefix and decode histogram
for each sample. It cannot infer graph semantics from node counts.

```sh
python3 scripts/measure_decoder_metal.py --mode ordinary --prefill 2382:2 --decode 1788:63,866:1 ordinary.log
python3 scripts/measure_decoder_metal.py --mode split --prefill 2454:2,91:16 --decode 136:66,161:43,1332:55 split.log
python3 scripts/measure_decoder_metal.py --mode connected --prefill 2454:2,91:16 --decode 1647:11,1679:28,1680:15,1512:1 connected.log
```

### Fixed MTP width and verifier row ownership

Repeat the preceding 4K greedy experiment on the M5 Ultra with Metal
timing off and seeds 42 and 43. Use the same pre-change CLI and Drift
plugin as above. Set both the proposal limit and device loop limit to
each width in order 2, 3, 1, 4, 4, 1, 3, 2. Start a process per width,
discard a warmup pair, then alternate Function and Inline. Pool the
eight samples per width. All 32 outputs matched the ordinary 128 IDs.
The final limited step can use a smaller width. Divide first-to-last
elapsed time by the verification count to include draft and repair.

| Limit | Accepted / proposed | Verifications | Median cycle ms | Median tok/s | Range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 56 / 71 | 71 | 11.07 | 161.58 | 134.90–164.31 |
| 2 | 72 / 109 | 55 | 13.10 | 176.32 | 163.09–180.35 |
| 3 | 79 / 140 | 48 | 15.19 | 174.25 | 164.44–176.35 |
| 4 | 86 / 155 | 41 | 18.92 | 163.76 | 152.75–165.82 |

Width four saved 14 verifications over width two but missed the
15.49 ms cycle budget for 200 tok/s at 41 steps. Widths two and
three had overlapping rates. Other builds ran during this sweep.
Keep the existing width policy pending more workloads.

The verifier owns a contiguous FP32 vector. Transfer it before rollback,
truncate to the anchor and the accepted prefix, and keep that order
until the next draft input. A plain step appends one new hidden row.
A declined connected proposal leaves the pending batch available to
the split path.

For width two the 55 post-prefill publications total 127 tokens and
the last contains two. The old connected path copied 127 rows into a
snapshot, 127 into the runner and 126 into the next inputs' temporary
vectors (the initial anchor plus all but the last publication).
At 8,192 FP32 values per row this removes 11.875 MiB of explicit
vector copies per request, excluding reallocations. This is source
accounting. Tensor construction still copies the input and the GPU
still runs the same projections.

Repeat width two with seeds 42–44 and six measured samples per build.
With the connected loop disabled, split MTP measured 160.44 tok/s
before and 166.45 after. The first connected repeat overlapped the
engine tests and fell from a prior 178.51 to 152.23 tok/s. For the
96-token adaptive cap-three chat, high effort measured 182.55 then
180.39 and thinking off 153.68 then 151.29. All IDs, publication
groups and counters matched their respective controls on both paths
and both sampling profiles. These separate runs do not resolve the
latency effect of the removed copies.

After the suite finished, alternate old, new, new, old processes
with seed 42, one warmup pair and one measured pair each. Connected
medians by process were 178.22, 171.54, 178.83 and 175.18 tok/s.
Pooling the four samples per build gives 176.43 before and 175.45
after. Keep the copy reduction without claiming a throughput gain.

### Reserved capacity and unaligned prefix attention

Use the 64-core M5 Ultra, Qwen4-35B-A3B Q4_K_M and ordinary greedy
completion without speculation. With the CLI at d6648547e and Drift
plugin at faf7774ef, set the device loop limit to two and disable
tracing. Generate 96 tokens. As above, exclude the initial publication
from elapsed time and token count, warm both dispatches and alternate
them. Use 12 measured pairs for the short input and three at 4K.

| Raw input | Capacity | Median tok/s | First token ms |
| --- | ---: | ---: | ---: |
| The capital of France is | 128 | 162.07 | 48.76 |
| Same short input | 4,224 | 138.30 | 50.41 |
| 4,096-token Python prefix | 4,224 | 127.78 | 1,751.87 |

The first two runs generated the same IDs. The last changes the content
as well as the length. The first-to-last interval excludes prefill.

To isolate capacity, hold the short input fixed, disable the device
loop, set `NXRT_DRIFT_METAL_TIMING=1` and use seed 42 with 12 outputs.
Take the median GPU span of the 22 post-prefill calls in one measured
pair after warmup. The following measurements precede the alignment fix.

| Capacity | Decode graph nodes | GPU span ms |
| ---: | ---: | ---: |
| 128 | 564 | 5.382 |
| 1,024 | 574 | 5.329 |
| 2,044 | 574 | 5.319 |
| 2,047 | 594 | 10.598 |
| 2,048 | 574 | 5.395 |
| 2,050 | 594 | 10.583 |
| 2,051 | 594 | 10.599 |
| 2,052 | 874 | 6.205 |
| 4,224 | 866 | 6.414 |
| 8,192 | 866 | 6.350 |

Two independent effects appear. The GGUF index budget is 2,048 tokens
with groups of four on ten layers. Up to 2,051 positions all complete
groups and the unfinished tail fit. The [profile selection](../../crates/nxrt-mobius/src/models/hybrid_causal.rs)
can omit index history. At 2,052 the next group can complete, so the
decoder maintains pooled keys and a tail even early in the request.
Simply dropping that history would break later sparse selection.

Separately, Drift's mask scan visits entire four-key blocks. Prefix
attention has an explicit live length. Its short kernel stops at the
exact count and its split kernel clips the last tile to the same count.
Requiring aligned capacity on both paths forced prefix attention to
materialize intermediate results unnecessarily. Retain the alignment
check only for the mask scan.

After the change, capacities 2,050 and 2,051 both ran 574 nodes at
5.391 and 5.434 ms respectively. For 96 outputs at 2,051 with the
two-token loop restored, tracing off and seeds 42–44, separate six-sample
medians were 80.31 and 160.76 tok/s. A second test loaded both plugins
in one process, held Function dispatch fixed and alternated order over
the same three seeds. The candidate won all three pairs with medians
of 77.48 and 142.52 tok/s. IDs and publication groups matched. Neither
measurement projects a gain for the already aligned 4,224 setting.

For the CPU-cache chat at capacity 2,051, use the recommended
sampling profiles above, adaptive MTP cap three, loop limit three,
96 outputs and seeds 42–44. Two engines in one process exhausted
Metal memory for both profiles. Run one engine at a time, candidate
first, alternating Function and Inline in each process. The six-sample
medians were 140.66 to 184.81 tok/s at high effort and 128.30 to
169.76 with thinking off. Compare these separate runs cautiously.
IDs, publication groups and speculative counters matched for every seed.

### Split TopK with a short live prefix

Large reservations can leave entire splits masked. In the first run
of a split with at least 512 slots, reduce the last non-mask position
across subgroups during loading. If it fits in the first subgroup,
sort just those 32 lanes. A prefix of zero or one needs no sort.
The remaining equal infinities are already ordered by original index,
followed by padding. A key below the mask in the requested total
order forces the full sort. Later chunks can still beat the threshold.

Use the same M5 Ultra, comparing Drift at 4cd389dba with this change.
For an isolated probe, use the repeating 251-value FP32 pattern in
`metal_v5_topk_rolling_large_channels_matches_reference`, fill the
suffix with negative infinity and request the largest 512. Compile
both graphs, reuse buffers and time batches of 32 executions with
host elapsed time divided by 32. Alternate first graph each pair,
warm five pairs and measure 30. Check values and INT64 indices
against the CPU reference. The last column counts faster batches.

| Rows | Width | Live | Before µs | After µs | Wins |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8,225 | 32 | 26.95 | 23.75 | 30 |
| 3 | 8,225 | 32 | 31.05 | 26.22 | 30 |
| 3 | 32,769 | 32 | 34.80 | 31.91 | 30 |
| 3 | 8,225 | 0 | 31.00 | 26.48 | 30 |
| 1 | 8,225 | 8,192 | 43.89 | 44.51 | 10 |
| 3 | 8,225 | 8,192 | 51.62 | 51.52 | 13 |
| 3 | 32,769 | 32,768 | 67.70 | 68.04 | 8 |

The extra vote can cost time on mostly live rows. For the short France
prompt above, reserve 32,896 positions, generate 96 greedy tokens with
loop limit two and alternate plugins in one process with seeds 42–45.
All four pairs matched output and favored the candidate, with median
throughput of 116.11 and 116.76 tok/s. This small difference needs
more runs to establish an end-to-end benefit. The 4,224 reservation
does not use this split kernel.

For a sampled correctness check, run the CPU-cache chat at capacity
16,384 with adaptive MTP cap three, loop limit three, seed 42 and 96
outputs. Load one engine at a time. Both recommended sampling profiles
matched IDs, publication groups and proposal counters across builds.

### Rolling TopK with a constant tail

Between 2,049 and 4,095 scores, the 512-rank rolling kernel can
encounter a long constant suffix. Find the last different payload
with two subgroup maxima and one workgroup barrier. This removes
seven barriers for the 128-thread group. Round the first sort up
to a power of two covering the prefix, with at least 32 lanes and
at most one full chunk. The unused slots already contain padding.
When more chunks follow, the first chunk still sorts in full.

Repeat the isolated paired protocol above against 06471ff77. Build
one FP32 row of 2,048 entries followed by a Pad of 512 negative
infinities. Fill the first N entries with a repeating pattern of
2, negative infinity, 2, -1, -1 and the remainder with negative
infinity. Include Pad in both graphs. N counts pattern entries,
so N=32 ends with an infinity and the sort sees 31 live positions.
The table reports host microseconds per execution.

| N | Before | After | Wins in 30 pairs |
| ---: | ---: | ---: | ---: |
| 31 | 33.88 | 27.63 | 30 |
| 32 | 33.36 | 27.17 | 30 |
| 33 | 31.07 | 24.80 | 29 |
| 257 | 31.84 | 27.36 | 29 |
| 513 | 45.08 | 44.52 | 15 |
| 2,048 | 51.57 | 51.93 | 16 |

A separate attempt to remove a barrier for widths up to 2,048 won
12 of 30 pairs at 1,056 inputs plus 512 padding entries and N=32.
Leave that path unchanged.

On the 64-core M5 Ultra use the same short France input, Q4_K_M
model and 96 ordinary greedy outputs with loop limit two. Reserve
8,192 tokens and alternate plugins in one process for seeds 42–49.
All eight pairs matched output and favored the new plugin. Median
decode throughput rose from 133.89 to 135.60 tok/s. The 4,224-token
reservation uses the smaller sort and receives no benefit here.

For the CPU-cache chat with the same reservation, run adaptive MTP
with cap three, loop limit three, seed 42 and 96 outputs. Both
recommended profiles preserved IDs, publication groups and proposal
counters. Separate two-sample medians were 186.46 to 185.17 tok/s at
high effort and 189.04 to 190.14 with thinking off. This checks
sampled correctness without establishing a throughput gain.

### Fold the invalid group mask into sparse visibility

A grouped expansion can replace an ID with -1 when its FP32 score
equals negative infinity. Each key of that group is then negative.
Pass the original IDs and scores to the bitmap kernel and skip its
atomic OR for exactly that bit pattern. A NaN leaves the group
visible. Keep the individual tail, clipping, deduplication and
ascending reduction order. Require the exact scalar constants, no
broadcast across score or index rows and private Equal and Where
results. This preserves a separate mask when another consumer needs it.

Compare the Drift plugin at 1a6bd25dd with the fused version on the
64-core M5 Ultra. Use the same Q4_K_M model and CLI as the reserved
capacity test above, context 4,224 and device loop two. Alternate
plugins in one process with Function dispatch and seeds 42–47.
Exclude the first publication and disable timing. Token IDs matched.

| Greedy input | Outputs | Before tok/s | After tok/s | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Short France prompt | 96 | 136.17 | 137.45 | 5/6 |
| 4,096-token Python prefix | 128 | 126.46 | 127.53 | 4/6 |

Ordinary decode fell from 866 to 846 dispatches. For a separate
GPU diagnostic use the Python prefix, strided sidecar, seven outputs,
seed 42, adaptive MTP cap two, loop disabled and Metal timing enabled.
Run the candidate first. Both proposals were accepted on each step.
Including warmup, the median of eight three-row GPU spans fell from
9.732 to 9.510 ms (1,332 to 1,312 nodes). Twelve one-row draft spans
measured 0.810 and 0.804 ms (136 to 134 nodes). These samples cover
two verification steps per request and exclude host work.

For a separate check use the 96-token CPU-cache chat, the same
4,224 capacity, adaptive cap and loop limit three, and seed 42.
With one Function and one Inline sample per plugin, high effort
measured 190.57 to 191.58 tok/s and thinking off 196.18 to 195.15.
IDs, publication groups and proposal counters matched across plugins.
The speed changes have opposite signs and only one seed was tested.

Finally, disable timing, pin MTP to two proposals, restore loop limit
two and generate 128 greedy tokens on the 4K prefix. Use seeds 42–44
and alternate Function and Inline after a warmup pair. Run separate
processes, control first. The six-sample median went from 175.97 to
179.44 tok/s. First publication measured 1,831.45 to 1,825.24 ms and
last publication 2,557.50 to 2,535.78 ms. Both builds accepted 72
of 109 proposals in 55 verification steps and reproduced the same
IDs and groups. Process order and run variance can affect this result.

### Share FP32 bank loads across score heads

For the masked score reduction with four 128-wide heads, each head
previously read the same bank and exchanged results through shared
memory. Instead let eight lanes score a key against all four heads
in registers. Read each FP32 vector once and keep channel order
`lane % 8 + 8 * j`, the shuffle order 4, 2, 1 and the original head
order. A subgroup writes four scores. Packed FP8 retains its own
consecutive channel order and eight slices per subgroup.

Compare against 800bae224 on the 64-core M5 Ultra. Use the FP32
data patterns in `check_masked_scores` with the first N keys visible
per query, 4 heads, head width 128, ReLU and division by sqrt(128).
Pass a flat FP32 bank and an INT32 mask directly to the score shader.
Rotate control and 1, 2, 4 and 8 slices per subgroup over 30 rounds,
discarding the first five. Time 32 synchronous dispatches in one
batch with reused buffers and divide elapsed time by 32. Check all
variants against the original output bytes in the first round.
The table compares medians in microseconds with one slice per subgroup.

| Queries | Keys | N | Before | One slice | Faster rounds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 128 | 27.46 | 23.47 | 25/25 |
| 3 | 128 | 128 | 23.11 | 23.34 | 9/25 |
| 1 | 1,056 | 32 | 28.13 | 23.42 | 25/25 |
| 1 | 1,056 | 1,024 | 28.12 | 24.17 | 25/25 |
| 3 | 1,056 | 1,024 | 24.39 | 23.67 | 16/25 |
| 1 | 8,224 | 8,192 | 32.82 | 28.72 | 25/25 |
| 3 | 8,224 | 8,192 | 35.45 | 31.22 | 25/25 |

Keep the existing multi-query path below 1,024 keys. Require aligned
four-key slices and 128-thread workgroup support. As above, repeat
the ordinary greedy comparison with capacity 4,224, loop limit two,
Function dispatch and seeds 42–47. The 4K prefix rose from 129.75 to
130.49 tok/s, with matching IDs and five wins in six pairs.
The short prompt with the same reservation was essentially flat at
135.26 versus 135.17 tok/s (two wins in six). The short live prefix
lets most workgroups skip their score calculation in either kernel.

Against the previous section's MTP measurements, rerun the same
commands with the new plugin. The 4K fixed-depth median was 178.86
versus 179.44 tok/s. The CPU-cache chat measured 193.49 versus
191.58 at high effort and 197.36 versus 195.15 with thinking off.
These separate measurements reproduced IDs, groups and proposal
counters. They do not establish an MTP throughput improvement.

At 32,768 prompt tokens, capacity 32,896, seed 42 and fixed depth two,
Function and Inline reproduced the previous 128 greedy IDs and groups,
including 80 accepted proposals out of 92 in 46 steps. Median throughput
was 182.50 tok/s across the two samples. Use this as a correctness check
given the historical spread and intervening changes.

### Split single-row Q4_K gate and up projections

Use two subgroups per four outputs, one per bank, with the same
reduction order as multi-row execution. A single-row gate needs room
for 64 threads along X and 32 bytes of shared storage to accommodate
both the aligned partial vector and a possible router ID. Keep the
previous layouts available on devices below those limits.

To isolate the projection on the 64-core M5 Ultra, build 24 independent
gate/up calls with FP32 inputs and 256 Q4_K experts each. For call i,
assign scores 8.0 − 0.1 × (expert ID modulo 8) to the eight consecutive
IDs starting at 8i and zero elsewhere. This exercises 192 different
expert pairs, or 216 MiB of logical weight reads at K=2048 and N=512.
Actual DRAM traffic depends on cache reuse. Repeat with explicit
selected IDs to omit routing. Alternate layouts after warmup. Divide
wall time for four synchronous graph executions by 96. Check outputs
byte for byte. The temporary comparison used the Bazel fastbuild
test binary and optimized Metal backend.

| Routing | K × N | Previous µs | Split µs | Faster pairs |
| --- | --- | ---: | ---: | ---: |
| Fused | 256 × 128 | 17.036 | 15.584 | 25/25 |
| Fused | 512 × 512 | 18.181 | 18.289 | 10/25 |
| Fused | 2048 × 512 | 29.584 | 28.556 | 37/50 |
| Fused | 2048 × 1024 | 40.250 | 36.852 | 25/25 |
| Explicit | 2048 × 512 | 26.070 | 24.955 | 34/50 |
| Explicit | 2048 × 1024 | 35.819 | 33.958 | 24/25 |

These are medians. The smaller fused square case lost 0.108 µs.
Wider packed loads in the gate and down projections and changes to
router rank accumulation gave no consistent improvement.

Repeat the ordinary greedy Function benchmark against 297aa8ee3
with seeds 42–49 and loop limit two. Load the new plugin first. The
short France prompt at capacity 128 with 96 outputs moved from
159.86 to 160.08 tok/s. The 4K Python prefix at capacity 4,224 with
128 outputs moved from 129.17 to 129.26. In the opposite load order
an earlier variant restricted to K ≥ 2048 measured 157.05 to 157.72
and 130.56 to 130.19 respectively. All generated IDs matched.
The isolated improvement has no clear end-to-end effect here.

With fixed two-proposal MTP, the same 4K prefix, 128 outputs and
seeds 42–44, separate six-sample runs measured 178.86 and 180.10
tok/s. Median first publication took 1,832 and 1,828 ms. IDs,
publication sizes and acceptance counters matched. Treat the
difference between separate runs as descriptive.

### Experiment with direct FP16 slices for unpaired sparse attention

The packed buffer also holds consecutive half4 slices when a lane
accumulates just one value slice. The trial used the same address calculation
as paired verification. Check channel alignment and signed address
range separately for keys and values. Preserve the split count and
the FP32 reduction order.

Repeat the [paired value experiment](#pair-fp16-value-slices-in-sparse-verification)
with 24 measured rounds and one warmup on the 64-core M5 Ultra.
Rotate four variants. Keep the capacity at 4,224. Vary the number
of visible even indices in the first query, subtracting 17 for each
subsequent query. Each sample averages 24 synchronous batch entries.
Every output byte matched. Times below are median microseconds.

| Queries | Visible | Previous | Direct | Query in registers | Both |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 47.263 | 46.986 | 47.233 | 47.425 |
| 1 | 128 | 47.918 | 47.700 | 48.067 | 48.239 |
| 1 | 512 | 55.707 | 55.153 | 55.795 | 56.102 |
| 1 | 2,051 | 92.678 | 91.096 | 93.234 | 91.949 |
| 3 | 2,051 | 118.774 | 119.290 | 122.645 | 122.712 |

The direct variant won 20 of 24 single-query pairs at 2,051 keys.
The three-query shader already used direct addressing and serves
as a noise check. Keep query staging in threadgroup memory.

Use Drift at 5929efa25 as the control. Hold Function dispatch,
capacity 4,224 and loop limit two fixed. Alternate the plugins for
seeds 42–49. The 4K Python prefix with 128 greedy outputs measured
129.82 to 129.15 tok/s. The direct variant won five of eight pairs.
The short France prompt with 96 outputs measured 137.24 to 134.99
and won two pairs. Token IDs matched.

Separate processes with fixed two-proposal MTP on the 4K input
and seeds 42–44 measured 180.10 to 179.51 tok/s. For the CPU-cache
chat at seed 42, adaptive cap and loop limit three, the recommended
profiles measured 192.71 to 192.64 at high effort and 196.97 to
197.63 with thinking off. IDs, publication sizes and acceptance
counters matched. These runs provide no evidence of an MTP speedup.

Reverse the plugin load order for the short prompt and use seeds
42–53. The original measured 139.00 tok/s and direct addressing
138.93, with five wins for direct addressing. Keep the original
single-query implementation. Retain the one-query dense reference
in `metal_sparse_packed_value_pairs_match_dense_rows` for future
changes to this path.

### Experiment with contiguous writes during bitmap compaction

An independent trial on the same device replaced four iterations
of the set-bit loop with four scalar stores or a single int4 write.
Only take this branch when four consecutive bits are set and the
destination starts on a vector boundary. Adjacent logical keys across
a vector boundary can occupy nonconsecutive physical locations in a
multi-row buffer. An unchecked scalar block failed at three rows.

Use 512 groups of four. For row r, assign group j to
`(71j + 11r) mod (width / 4)`, mask groups past the live count with
negative infinity and add tail keys 3, 12, 21 and width minus one.
Compare counts and every live key with a CPU sorted set. Rotate the
three variants for 25 rounds after warmup, timing batches of 64
executions. Both aligned variants matched at 1, 3 and 128 rows.
For one row at width 4,224 with 512 live groups, median time was
24.55 µs originally, 24.64 with scalar blocks and 24.98 with vector
stores. Three rows took 22.97, 22.67 and 23.03 µs. Increasing width
to 32,768 gave 23.50, 23.93 and 24.37 µs at three rows. Keep the
existing per-key loop.

### Fuse constant suffix padding with TopK

When a last-axis FP32 Pad only supplies a TopK, Drift can read the
original scores and carry the fill bits and logical width in a private
`PaddedTopK` call. Find the last physical score with a different bit
pattern. Sort that prefix and insert the constant suffix in rank order,
including all original indices on ties. Even negative infinity can rank
ahead of a negative NaN. Simply deleting the padding would also break
K values larger than the source width.

Use the existing single-workgroup kernel for logical widths 512–2,048
with at least 64 physical scores and K ≥ 64. Keep the original Pad if
another consumer or a graph output needs its result. Check subgroup,
thread and shared storage limits again on reload. The replay fixtures
cover largest and smallest selection on unaligned 1,030-score rows,
513 inputs padded to K = 640 with negative zero, and the first active
rank beyond the 1,024-entry sort boundary. Match the CPU total order,
FP32 bits and both words of each INT64 index. Compare enabled, disabled
and reloaded execution and reject a claimed noncontiguous port.

For a temporary isolation experiment on the 64-core M5 Ultra, compile
two graphs with the same 1,056 scores, a single negative infinity
appended and K = 512. Materialize Pad in one graph and pass the
negative infinity bits to TopK in the other. Fill the first N inputs
by repeating 2, negative infinity, 2, −1, −1 and set the last active
score to 2. Mask the rest with negative infinity. After warmup,
alternate 40 pairs of batches, each averaging 32 executions with
resident buffers. Median wall time includes submission overhead.

| N | Separate µs | Fused µs | Faster pairs |
| ---: | ---: | ---: | ---: |
| 0 | 23.21 | 20.92 | 38/40 |
| 32 | 23.22 | 21.14 | 39/40 |
| 512 | 39.67 | 35.58 | 39/40 |
| 1,024 | 28.34 | 26.20 | 38/40 |
| 1,025 | 29.07 | 27.03 | 36/40 |
| 1,056 | 30.66 | 28.81 | 35/40 |

Two other experiments kept the extra dispatch. Skipping suffix loads
lost 25 of 30 pairs at N = 32 with 512 padding entries. Unrolling
the subgroup comparisons won 30 of 32 isolated pairs at N = 1,024
with one padding entry. That version lost six of eight ordinary
4K decode pairs in each plugin load order (130.38 to 129.06 and
131.26 to 130.46 tok/s). Retain the existing comparison loops.

Compare against #7413 on the same hardware with the d6648547e CLI
and the Q4_K_M model. Reserve 4,224 tokens and alternate the optimized
plugins in one process using Function dispatch, ordinary greedy
decoding, loop limit two and seeds 42–49. Exclude the first publication.
The measured fusion predates the final device-limit checks, which
select the same 512-thread kernel here.

| Input | Outputs | Separate tok/s | Fused tok/s | Faster pairs | Median paired change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short France prompt | 96 | 129.79 | 131.29 | 6/8 | +0.40% |
| 4K Python prefix | 128 | 131.15 | 131.29 | 4/8 | −0.01% |

All IDs matched. The 4K comparison shows no reliable throughput
gain. The short prompt varied substantially between runs. With
Metal timing enabled separately, loop disabled, seven outputs and
seed 42, the 4K decode graph dropped from 846 to 836 dispatches.

After the device-limit checks, before the final Rust enum refactor,
run separate processes at the same capacity. Use fixed two-proposal
MTP on the 4K input with seeds 42–44. The six-sample median rose
from 180.10 to 180.35 tok/s with 72/109 proposals accepted in 55
steps. On the CPU-cache chat at seed 42, use adaptive cap and loop
limit three, 96 outputs and the two recommended profiles. The two
samples per profile measured 192.71 to 192.81 tok/s at high effort
(58/91) and 196.97 to 196.71 with thinking off (61/92). All token
IDs, publication sizes and speculative counters matched. Treat these
as correctness checks.

### Read the first position of each pooled group

Each pooled key uses all group members for the key mean, but only
the first member for the two rotary coefficients. Select row zero
and the coefficient interval together on axes 2 and 3. Squeeze the
singleton group axis to keep the same position table contract as
the query. The slice reads from assembled groups, including any
saved tail. Selecting from the new input alone would lose the first
position of a group spanning two chunks.

On the 64-core M5 Ultra, compare builds from 64893e748 with and
without this Mobius change, using the same Drift plugin, Qwen4-35B-A3B
Q4_K_M weights and capacity 4,224. With the device loop disabled,
Metal timing on, seed 42 and the short France prompt, the single-token
graph falls from 836 to 816 dispatches. The two separate row gathers
disappear in each of ten layers. The long-context index is still
maintained even at the beginning of the request.

Disable timing and set the loop limit to two. Use ordinary greedy
decoding for 96 tokens on the short prompt and 128 on the 4K Python
prefix. Repeat the latter with two fixed MTP proposals. In separate
processes run the original build, the change twice and the original
again. Warm both paths and alternate Function and Inline for seeds
42–44. Report Function median tok/s from first to last publication
for each run and the pooled six samples per build.

| Input | Original | Change | Repeat change | Repeat original | Original pooled | Change pooled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short prompt | 136.81 | 140.37 | 140.72 | 139.63 | 138.34 | 140.46 |
| 4K Python | 130.14 | 132.53 | 131.43 | 129.11 | 129.90 | 132.28 |
| 4K Python with MTP | 180.71 | 180.08 | 180.30 | 180.04 | 180.41 | 180.19 |

Both orders improved ordinary decode. The MTP medians were close
and one changed-build sample fell to 162.99 tok/s. MTP accepted
72/109 proposals in 55 verification steps on both builds.

For a sampling check, use the CPU-cache chat with adaptive depth up
to three, loop limit three, seed 42 and 96 outputs. With top-k 20,
use temperature 1.0, top-p 0.95 and zero presence penalty for high
effort, then 0.7, 0.80 and 1.5 with thinking off. The median of one
Function and one Inline run was 192.63 to 193.70 tok/s (58/91) and
196.69 to 198.02 (61/92), respectively. The sample is too small
to establish a speedup. Token IDs, publication groups and proposal
statistics matched across builds in all cases.

### Mixed projection width and sparse partial layout experiments

Use Drift at `c493bb446` on the 64-core M5 Ultra. These are temporary
optimized Metal tests. Each sample measures wall time for a batch of
24 resident executions divided by 24. Rotate variant order each round.
Exclude three warmup rounds. Compare within each experiment, since
clocks and submission overhead affect the absolute times.

For the mixed projection, resize the Q8HalfPair test to one row of
2,048 FP32 inputs, 12,288 Q8_0 outputs without bias and 64 BF16-weight
outputs with bias. Preserve the four-lane division of each Q8 block
and the FP32 accumulation order. Give each subgroup four, two or one
output columns. Use scalar stores for the narrower variants. Double
or quadruple the Q8 subgroup count, leaving the BF16 path unchanged.
Check the Q8 output bytes against the original after each execution
batch. Across 33 measured rounds, median times were 84.16, 85.59 and
84.58 µs respectively. The two narrower versions won 7 and 8 rounds.
Keep four columns.

For sparse attention, repeat the [direct FP16 slice experiment](#experiment-with-direct-fp16-slices-for-unpaired-sparse-attention)
with 22 measured rounds. Keep the original cache reads. Change only
the temporary FP32 value vectors between split and merge. With 32
splits, the original vector address is
`(channel_slice * rows + row) * 32 + split`. Try swapping channel
slice and split, then making the channel slices contiguous within
each row and split. For width 256 the latter address is
`(row * 32 + split) * 64 + channel_slice`. Both retained all output
bytes. Report median microseconds.

| Queries | First row keys | Original | Swapped | Contiguous per split |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 47.67 | 52.68 | 52.44 |
| 1 | 128 | 52.06 | 55.70 | 56.28 |
| 1 | 512 | 54.27 | 59.28 | 58.76 |
| 1 | 2,051 | 72.87 | 77.96 | 77.59 |
| 3 | 2,051 | 88.36 | 91.03 | 91.31 |

Neither layout won any of the 110 rounds. Interleaving groups of
four or eight channel slices also slowed the single-query tests.
Contiguous writes across lanes sacrifice contiguous reads of successive
splits by each merge lane. Retain the current layout.

A separate trial extended the softmax tile sum to all 16 positions,
using zero weights beyond the live count. It failed byte equality at
2,051 keys. Extending only the value loop passed but lost 21 of 22
rounds for one query at 2,051 keys. Keep the live bounds on both loops.

### Delay reuse of small temporaries in long Metal graphs

Reusing a buffer too early can make two independent branches conflict.
The scheduler must wait for the last read on one branch before the
next write on the other. Keep the existing checks on actual byte ranges
and change the lifetimes that the allocator sees before scheduling.

Use the existing automatic long-graph candidates (1,025–4,096 known
dispatches with a large internal activation). For each original final
use, allow 64 KiB of aligned temporary storage to live up to 16 more
dispatches. Charge multiple tensors ending at the same dispatch against
one bucket. No more than 16 extra buckets overlap at any point, so the
additional live bytes are bounded by 1 MiB. This does not cap allocator
fragmentation or total process memory. Use the adjusted lifetimes for
the offset cache lookup. Compact graphs keep the existing all-or-nothing
budget. External bindings and graph results keep their original contract.

Run the strict fork/join test with Metal timing enabled. Repeat with six
sets of inputs. A 1,120-dispatch graph of small activations stays serial.
The 1,127-dispatch large-only graph overlaps work without deferral.
The mixed graph uses 162 rounds of 32 × 32 branches and a broadcast
addition with a 512 KiB intermediate. It ran 1,135 dispatches in 492
batches on the M5 Ultra. Check both outputs after each rebinding.

For real-model reproduction use the 64-core M5 Ultra, Qwen4-35B-A3B
Q4_K_M, the strided draft sidecar, capacity 4,224 and the same release
CLI and Drift plugin for both runs. Change only the native Metal backend.
Use raw 4K Python and fixed MTP depth two. For timing only, set
`NXRT_DEVICE_TOKEN_LOOP=0`, `NXRT_SPEC_DYNAMIC_K=0` and
`NXRT_DRIFT_METAL_TIMING=1`. Generate 16 greedy tokens with seed 42.
Discard one warmup pair, then measure one Function and Inline pair.
Use median GPU span per graph, including gaps between submissions.

| Measurement | Original | Windowed |
| --- | ---: | ---: |
| Three-row verifier dispatches | 1,282 | 1,282 |
| Verifier batches | 993 | 816 |
| Batches with parallel work | 192 | 243 |
| Verifier offset buffer bytes | 10,514,704 | 10,713,104 |
| Three-row verification ms (12 calls) | 9.517 | 8.716 |
| Draft ms (16 calls, 131 dispatches) | 0.775 | 0.773 |
| Prompt chunk ms (4 calls) | 864.25 | 862.81 |

For throughput disable tracing and restore a two-token loop. Generate
128 tokens with seeds 42–44. Alternate Function and Inline and report
the median of six measured runs per process. Use tokens and elapsed
time after first publication. Run the original, windowed twice and
the original again. The rates in order were 180.56, 190.40, 191.23
and 154.68 tok/s. All six samples in the last process were below
the first control's minimum. The first comparison gave a 5.45% gain.
One further original run measured 181.27 tok/s.
All five processes accepted 72 of 109 drafts over 55 verifications.
Treat the last control as evidence of run-to-run variation.

Repeat without MTP, windowed first. For sampling use the same CPU-cache
chat and high/off profiles as the pooled group comparison, 96 outputs,
adaptive depth and loop limit three, baseline first. Use seeds 42–44
for each pair of processes. Include all six samples per process, even
when a new proposal length needs a different graph on the first run.

| Scenario | Median tok/s | First publication ms | Total ms |
| --- | ---: | ---: | ---: |
| Ordinary greedy 4K | 129.57 → 136.53 | 1,752.16 → 1,735.18 | 2,732.53 → 2,666.00 |
| MTP high | 183.75 → 195.05 | 98.44 → 96.52 | 615.56 → 583.17 |
| MTP off | 157.37 → 165.86 | 99.81 → 97.58 | 704.60 → 670.91 |

The three high seeds accepted 58/91, 53/104 and 55/91. With thinking
off they accepted 61/92, 51/101 and 48/108. The different accepted
lengths make single-seed and multi-seed rates hard to compare. Each
paired run matched all token IDs, publication sizes and proposal
statistics. These timings cover one M5 Ultra. The scheduler uses
buffer lifetimes and graph properties without chip-specific dispatch.
