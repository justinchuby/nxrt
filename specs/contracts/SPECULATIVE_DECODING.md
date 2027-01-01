# Speculative decoding

**V3 target · application driver** · `pkg.nxrt.speculation@1`

Drivers can use only public program inputs and results. Each program
commits to its immediate caller. A driver can hold private tensor results
across turns. It cannot reverse a committed opaque write, inspect an SSA
temporary or invoke an internal component. Use exactly one of these forms.

## Graph acceptance

[Example 11](../../examples/inference_metadata/v3/11-speculative-proposer-verifier.yaml)
binds `program`. Proposals flow directly into verification. Consume the
accepted `tokens` result. The `proposer`, `target` and `verification`
references are static proof obligations. Trace the specified accepted
output to the actual public emit. Reject mismatches. Never sample again.
A distribution-preserving claim requires evidence for acceptance and RNG.

The Native SDK supports one required int64 prompt matrix and one int64
`tokens` matrix with the same batch. After function expansion, two
stateless, effect-free graph calls share the prompt. One int64 draft
matrix flows directly to the verifier. The final emit must use the named
verifier output. Check fixed proposal widths at resolution. Check symbolic
widths in `1..=max_proposal_width` before verification on the selected
interface only. The optional driver's constraints do not modify a separately
prepared tensor program.

Use `inspected.prepare_accepted_tokens()?.run(&prompt)` for typed execution.
For dynamic execution, select the interface and call `prepare_finite()`.
Pass the declared prompt port and request `tokens` when running the model.
Both APIs consume graph-selected IDs.
The reader checks data flow. It cannot prove the verifier's probability
law from `distribution_preserving: true`.

## Two program roles

```text
 accepted prefix + last target scores + private feedback
          |                            |
       propose                         |
          |                            |
    draft IDs or logits                |
          |                            |
    select and map IDs -------> verify(input_ids, feedback)
                                      |
                    target logits + candidate feedback
                                      |
                    accept prefix, discard or replay
                                      |
                 replace private baseline and publish
```

Bind exactly `propose` and `verify` under `programs`. The examples use
private tensors and no external effects. Reject writable external state
unless every participating write can be isolated and discarded.

- `max_proposal_width` is a positive cap. `selection: greedy` follows
  [greedy selection](GENERATION.md). `alignment: next_token` means each
  row predicts the token after its input. Prime the target with the
  prompt or a saved cut that includes next-token scores.
- [Hybrid](../../examples/inference_metadata/v3/20-qwen3_5-hybrid-speculative-decoding.yaml)
  binds `draft: draft_tokens`. Feed the current accepted input to
  `propose.input_ids` and read candidate IDs in order.
- [Chained](../../examples/inference_metadata/v3/22-qwen3-chained-speculative-decoding.yaml)
  and [shared-input](../../examples/inference_metadata/v3/24-gemma4-e2b-assistant-speculative.yaml)
  bind `draft: draft_logits`. Start `propose.token_ids` with the last
  accepted target ID. Select from the last score row and feed the mapped
  target ID into the next proposal call. Embedding and fusion belong in
  the exported graph. `shared_weight` identifies an immutable asset
  dependency for validation only.
- `context.seed` names a verify output. Bind its last valid row to
  `context.input` on propose. Carry `context.next` from propose between
  draft steps if present. Otherwise keep the seed fixed for this round
  and advance separate recycled feedback. `initial_recycled: zero`
  initializes that feedback at the first step with checked extents.
  `shared_reads` maps propose inputs to read-only verify inputs from the
  accepted cut. Check type, extent and version identity.
- `feedback` maps each resource to a role and its public input/output
  pair. Check [feedback compatibility](TENSOR_STATE_BINDING.md).
  `vocabulary` requires identical token semantics or a complete
  draft-to-target ID mapping. Reject holes and invalid IDs.

Pass the mapped block to `verify.input_ids` with the accepted baseline.
Compare position zero with the saved target choice and position i > 0
with `verify.logits[i-1]` along the proposal axis. Stop at the first
mismatch, stop ID or request bound. Full acceptance retains the last row
for the next round. On mismatch select the target correction. It becomes
consumed only when fed back. Discard scores from rejected suffixes.

Restore or replay all participants to their actual consumed prefix before
publishing. If any required cut fails, discard candidates and preserve
the baseline. No stochastic acceptance rule follows from a Boolean flag.

### Rust split-role execution

`InspectedModel::prepare_speculation` selects the unique compatible
interface. For multiple interfaces use `resolve` with an explicit key
and call `Selection::prepare_speculation`. The prepared owner binds both
programs once. Call `prime` with a nonempty prompt, initial verify tensors
keyed by input name, a per-call program budget and a cancellation callback.
The returned run borrows the owner and retains its own feedback.

`round(limit, stop_ids, cancelled)` returns the consumed prefix, an
optional correction and an optional terminal ID. After a correction call
`consume_correction` to advance the verifier before proposing again.
Cancellation leaves the last published history and pending choice intact.
A zero limit performs no calls. The byte budget also caps token history.

For chained logits call `prime_with_draft` with a separate `DraftState`.
Its feedback map uses public propose input names. Supply the draft history
immediately before the last prompt token. For `initial_recycled: zero`,
set `DraftState.zero` to the recycled input name and a concrete
`[1, 1, hidden]` shape. Omit that input from the feedback map. For a
proposer using only shared reads, ordinary `prime` suffices.

Each proposal starts from the last accepted token and verify context.
Shared reads borrow the same immutable verify tensors for the whole
round. Rejection discards speculative draft feedback and replays the
accepted prefix from the saved pair of histories. The draft cache trails
the verifier by one token. Feeding a correction advances both caches.
A cancelled round leaves both at the previous cut.

A mapped vocabulary artifact contains one little-endian signed int64
target ID per draft column. Validate every ID against the target vocabulary
and the exact column count against draft scores. Both the mapping and
`shared_weight` are package-relative dependencies. The driver requires a
nonempty weight asset and leaves embedding lookup to the graph.

The split-role Rust driver handles one row, greedy selection, host int64
tokens and float16 or float32 scores. Stochastic acceleration remains
unsupported.

### Stochastic acceleration

The greedy wire contract above cannot authorize stochastic verification.
A stochastic implementation needs an explicit versioned agreement on the
proposal distribution, target policy and random streams. Otherwise decline
the acceleration and use ordinary sampling if available. Never change the
requested policy to obtain a fast path.

For rejection sampling, let q and p be the normalized draft and target
distributions at the same accepted prefix after constraints, history and
vocabulary mapping. Accept a proposal x with q(x) > 0 with probability
min(1, p(x)/q(x)). On rejection draw from normalized max(p − q, 0) and
stop verifying the suffix. A zero residual has no rejection path. When
all proposals pass, an extra target draw requires remaining budget and
a nonterminal prefix. A selected correction is still unconsumed.

Record proposal, acceptance and correction draws separately. Preserve
only accepted history and declared random effects. Discard rejected
grammar and adaptive updates. Distributional equivalence does not promise
identical tokens at a fixed seed. For q = [0.75, 0.25] and p = [0.25, 0.75],
accept the first ID one third of the time it is proposed, always accept
the second and correct every rejection to the second. The final law is p.

**Greedy golden case.** Saved target choice 8, draft [8, 4, 5] and verifier
choices [9, 3, 7] yield one accepted token and correction 9. Before feeding
9 back, history advanced by 8 alone. Compare zero, partial and full
acceptance and subsequent logits to ordinary decode using only program
calls. Missing exports or missing proof exclude the driver.
