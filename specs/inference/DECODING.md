# Decoder Workflow Functions

Design for two package-local [Workflow Functions](FUNCTIONS.md). The body
is the executable contract. A reader may expand either function without
recognizing its identity. Treat the following as design targets until an
export and its runtime pass the checks below.

## Executable coverage

[Autoregressive](examples/generate.yaml) binds a scalar decoder with an
opaque history and a selector. [Linear speculation](examples/speculative.yaml)
binds stateless single-token transitions with a deterministic target. The
target computes its choice for the current token and a bonus for the proposed
token. Accepting a matching proposal with room left emits both. Rejection
or a one-token budget emits the target choice with a padding value of -1.
Only the final valid token becomes pending. This profile has no stop IDs.
The acceptance graph computes the remaining budget and continuation flag.

These two conformance fixtures exercise expansion and loop execution.
Neither establishes checkpoint migration or device placement. The remaining
sections specify the broader contracts for model producers.

### Standalone GGUF text generation

For direct standalone Native text generation, Mobius authors a checked V3
program in memory. The engine binds one request-scoped transition to the
loaded session. The autoregressive function calls
`pkg.nxrt.native.decode_token@1`. Linear speculation calls
`pkg.nxrt.native.verify_block@1`. The V3 loop owns the trip bound,
continuation predicate and block events. The transition owns the pending
input, forward pass, sampling, verification and provisional KV changes.
Only a continuation flag and fixed-width token IDs cross back into V3.
Unused lanes contain -1. The engine checks the event against staged IDs
before publication. Streaming commits a block before delivering it.
Buffered generation retains the whole-turn transaction.

The function names are local to the document. This profile fuses the
roles described below into one component. A reader must check the body
and its binding before selecting a specialization.

This binding requires a Native participant. It does not export independent
draft and verifier graphs. Authored package workflows, paired media and
queued server requests have separate entry points.

Use `nxrt generate model.gguf "The capital of France is" --raw --greedy
--stream --decoder-dispatch inline` to interpret the loop directly.
The default `function` expands the local function. Both paths execute the
same generic loop with the same transition and provider kernels.

## Shared boundary

Bind concrete tensor ports, dtypes, vocabulary mapping, history axes, limits,
stop policy and effects from the admitted components. Supply the selection
policy explicitly. Keep tokenization, chat formatting, tool handling and
delivery outside the loop. A caller can observe a selected token before
that token is consumed by the decoder. Keep both counts.

- A zero output limit performs no model call, RNG draw or publication.
- One iteration consumes the pending input, then selects the next token.
  A terminal token is recorded but excluded from visible text. A limit
  never forces one extra step to consume the last selection.
- Update all feedback from the same prior cut. Bound varying axes with the
  declared capacity. Preserve cross-layer aliases, masks, positions and
  hidden state. A function call creates no new transaction.
- The surrounding turn owns publication. Never publish a draft, a rejected
  score row or a candidate cache. Cancellation or failure before the
  commit leaves a retryable cut, including the selector's RNG state.

## Ordinary generation

`pkg.nxrt.generate.autoregressive@1` binds a decoder and a selector. Carry
the pending IDs, history and running predicate. Consume the whole prompt
on the first step, then the last selected token for incremental decoders.
A full-prefix decoder consumes the accumulated input instead. Derive the
input schedule from the explicit feedback contract. Feed the final logit
row to the bound selector and emit exactly one selection per completed
iteration. A processor requiring text must receive the same decoded
history as in reference execution.

## Linear speculative generation

`pkg.nxrt.generate.speculative.linear@1` binds proposal, verification and
acceptance roles. Keep the draft and target feedback distinct. A chained
proposal may borrow a fixed target cut and map its private vocabulary
through a checked table. Tree proposals require explicit ancestry and
cannot use a linear executor.

1. Start from a primed target cut. Bound proposals by remaining output
   capacity, request limits and the declared maximum proposal width.
2. Verify the proposal block against the original cut. Compare proposal
   zero with the saved target choice. Compare proposal i with verifier
   row i − 1. The last row predicts the next token after full acceptance.
3. Stop at the first mismatch or terminal choice. For greedy acceptance
   choose the lowest index on ties and reject invalid scores. A stochastic
   acceptance rule needs its own probability and RNG contract.
4. Full acceptance retains both candidate cuts. Zero acceptance retains
   both originals. On partial acceptance restore the exact prefix or
   replay the accepted inputs from the originals. Replay must leave the
   same next choice and cannot consume extra selection draws.
5. Publish only the accepted prefix and an explicitly pending correction
   when needed. Consume the correction exactly once before proposing
   again. A stop token ends the run without entering either history.

## Execution and measurement

Keep logits, KV, draft context, masks and verification intermediates on
their owning device when the bound provider supports the entire region.
Prefer a final-row selection or a block reduction with a compact result
containing token IDs, accepted length and status. Export full scores only
for an explicit consumer. Count host reads of shared memory separately
from physical device transfers. A host-visible buffer may still require
a completion wait.

Prove body, effects, data placement, vocabulary, tie breaking, nonfinite
handling, RNG order and cancellation before substituting a region.
Decline unsupported policies before executing effects. Retain the original
selector for constraints or processors that cannot be lowered. Do not
restart a partially executed region on a different backend.

Compare direct import, relocated export and reference expansion with the
specialized path. Include zero trips, early stop, full and partial
acceptance, first-token mismatch, correction, cancellation, retry, changed
bodies and continued decoding. Compare tokens, consumed history, all
feedback, draw order and externally visible publications. Measure cold
preparation separately from warm time to first token and steady-state
latency per delivered token. Record acceptance rate, verifier calls,
replay work, host-visible bytes, transfer bytes in each direction and
synchronization counts per provider. Unknown counters stay unreported.

### Measuring V3 dispatch with a loaded GGUF

Build the opt-in comparison harness and run it with a local checkpoint
and a compatible Drift Metal plugin. Set up the backend library as for
`nxrt generate`. The argument array includes the executable name.

```sh
bazelisk build -c opt //:_nxrt-cli-test
export NXRT_DECODER_BENCH_ARGS='["nxrt","generate","model.gguf","The capital of France is","--raw","--stream","--drift-metal","plugin.dylib","--max-context","128","--max-new-tokens","96","--greedy","--host-ram-limit","76GiB"]'
bazel-bin/_nxrt-cli-test --ignored compare_decoder_dispatch --nocapture
```

For MTP append `"--spec-type","mtp","--mtp-model","mtp.gguf","--spec-draft-max","2"`
to the array. Each invocation loads the model once, resets history per
request, warms both modes and alternates their order for
12 rounds. The harness asserts identical IDs, block sizes and speculation
statistics. Each SAMPLE records round, mode, token count, first block size
and elapsed nanoseconds at first callback, last callback and return.
Measure steady throughput as tokens after the first block divided by time
between first and last callbacks. Use at least two visible blocks.

### Historical comparison before removing event-loop specialization

At [6300b01](https://github.com/justinchuby/nxrt/commit/6300b01b9b9cc52fc4ffe7e658c3cbd09128d02c)
on an Apple M5 Ultra with Drift Metal, Qwen4-35B-A3B Q4_K_M and the
optional BF16 MTP companion (ggml-org revision
`3491e7cd686ae33d406931faf76db98fc6cb9c06`), the above 96-token run gave
these median steady rates in tokens/s. The final column shows the median
within-round percentage change from inline to specialized, with a
descriptive 95% bootstrap interval over the 12 pairs (10,000 resamples).

| Generation | Inline | Reference | Specialized | Paired change |
| --- | ---: | ---: | ---: | ---: |
| Autoregressive | 125.17 | 124.98 | 125.02 | -0.03% [-0.27%, +0.16%] |
| MTP, width 2 | 67.29 | 67.04 | 67.45 | +0.23% [-0.33%, +0.49%] |

All modes produced the same 96 token IDs. MTP accepted 56 of 73 proposals
in 39 verification steps per request. Both intervals include zero.
This single prompt gives no evidence of a throughput gain from loop
specialization. It cannot isolate the cost of moving a selection or
verification operation across the device boundary.
