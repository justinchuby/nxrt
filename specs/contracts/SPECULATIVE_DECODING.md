# Speculative decoding

**V3 target · application driver** · `pkg.nxrt.speculation@1`

The typed program exposes one round. The driver coordinates proposal,
verification and acceptance. A caller of the raw program receives its
declared results without implicit acceptance or extra rounds.

| Parameters | Admission |
| --- | --- |
| `proposer`, `target` | Resolve component identities in the selected program and check the actual invocation bindings |
| `max_proposal_width` | Positive integer bounded by the verifier, context and available recovery window |
| `vocabulary` | Prove identical token semantics or validate the complete mapped artifact, direction and reachable IDs |
| `verification` | Bind the named target output and either a graph-produced accepted path or a trusted runtime selection |
| `distribution_preserving` | Boolean obligation. A true value needs evidence for the sampler, proposal probabilities, correction and RNG behavior |
| `candidates` | Map each participating resource to a real input and candidate output. Include the full recovery closure |
| Chained options | Validate recurrent edges, folded seeds, port bindings, embedding tables and shared inputs or weights before preparing |

[Graph acceptance](../../examples/inference_metadata/v3/11-speculative-proposer-verifier.yaml)
can return accepted tokens directly. For
[hybrid](../../examples/inference_metadata/v3/20-qwen3_5-hybrid-speculative-decoding.yaml)
and [chained](../../examples/inference_metadata/v3/22-qwen3-chained-speculative-decoding.yaml)
rounds, keep tensor candidates private to the driver. A rejected suffix
must not leak into another request. Validate the accepted length per row.
Recover all participants at a consistent cut using proven truncation,
snapshots or replay. Include non-token resources such as sampler state.
A driver cannot undo a committed opaque write. Stage it inside a single
turn or require isolated branches before the first write.

**Checks.** Exercise zero, partial and full acceptance, a vocabulary hole,
divergent rows and a missing recurrent checkpoint. Compare subsequent
logits and observable state with ordinary decoding. Include the
[shared-input assistant](../../examples/inference_metadata/v3/24-gemma4-e2b-assistant-speculative.yaml).
If only the acceleration is unavailable, preserve ordinary decoding when
a separately admitted equivalent path exists.
