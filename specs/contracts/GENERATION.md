# Generation

**V3 target · application driver** · `pkg.nxrt.text.greedy@1`

[Example](../../examples/inference_metadata/v3/mobile/tiny.yaml) · [Reusable loop](../inference/FUNCTIONS.md)

The driver binds one program. `ids`, `mask` and `positions` identify
integer input ports and `logits` identifies the floating vocabulary
output. Check row, sequence and vocabulary extents against the graph.
`tokenizer` identifies a local asset. `add_special` and `parse_special`
are explicit Booleans. `max_rows` is a positive bound. Resolve the actual
token ID set before admitting inputs or selected outputs. Require positive
`vocab_size` and a `stop_ids` list of distinct valid IDs. Match these
against the tokenizer and output vocabulary. Reject inconsistent assets.

`feedback: matching_zero` requires unambiguous input/output pairs by exact
name, compatible dtypes and valid initial zero extents. Validate each
successor under the [tensor feedback rules](TENSOR_STATE_BINDING.md).
Reject ambiguous pairings and unknown initial shapes. The driver owns
the next request, including masks and positions. Do not advance the
consumed cursor merely because a selected token was delivered.

Take the last valid logits for each active row. Greedy selection chooses
the lowest valid token ID among equal maxima. Reject nonfinite valid
scores. Never select a padding column. Stop at the request bound or first
stop ID. Report the selected stop ID and terminal status to the caller,
omit it from generated text and do not feed it back automatically.
For scores [0, 4, 4] select ID 1. With stop IDs [2], scores [0, 1, 4]
yield terminal ID 2, unchanged text and no additional consumed input. A zero
generation budget publishes no generated tokens. Check the exact cursor
at the last consumed input before continuation. Keep prompt rendering
and tool syntax outside the step registry.

A package may instead express selection and stopping in a graph and
function. Never sample a second time. Stochastic generation must declare
its own contract including RNG consumption, cancellation and replay.
A speculative implementation must meet the [acceptance rules](SPECULATIVE_DECODING.md).

**Checks.** Compare prompt-only, one-token, tied logits, stop-token and
canceled execution. Change tokenizer or adapter identity and ensure no
stale plan or prefix is reused. Run an unknown function by expansion.
