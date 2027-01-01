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

These two conformance fixtures exercise expansion and direct dispatch.
Neither establishes checkpoint migration or device placement. The remaining
sections specify the broader contracts for model producers.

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
