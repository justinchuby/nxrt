# Single-forward draft verification on a Host-visible GPU

The target can verify a block of deterministic proposals with a single ONNX
graph after its forward. The graph takes scores, proposed IDs and (for a
bounded stochastic distribution) explicit acceptance and resampling draws.
It returns two INT64 scalars, the accepted prefix length and the next token.
The final row uses an out-of-set proposal so it always supplies a bonus.
A stochastic **proposer** would need to supply its own distribution. This
contract only handles deterministic proposals, including when the target is
stochastic.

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
