# Decision heads

**V3 target · application driver** · [SystemOne behavior](../../docs/server/SYSTEMONE.md)

The metadata wire version and decision contract revision are independent.
Keep the exact task revision through migration. A decision driver binds
a program that evaluates the declared head and reports actual usage.
It must not replace a missing classifier with generated text.

| Decision revision | Distinct obligation |
| --- | --- |
| 1 | Text-only input policy and declared answer semantics |
| 2 | Ordered encoded image endpoints and prompt usage |
| 3 | Typed media order and optional spoken instructions |
| 4 | Explicit joint or packed question sets, structural inputs and label groups |

## Revision 1

[Text binding](examples/text-decision.yaml) · `pkg.nxrt.decision@1`

Bind an int64 token matrix of shape `[1, sequence]` and, when required by
the graph, an int64 option count of shape `[1]`. The driver renders the
declared template once per policy variant and checks the tokenizer against
the input vocabulary. The program returns a committed float32 probability
for each option. Validate the distribution before reversing the second
variant back to request order and averaging. Count admitted text tokens
across variants. Apply the declared confidence and scoring rules.

The Rust driver takes a JSON state and question. The dynamic interface takes
the same values as UTF-8 JSON byte vectors named `state` and `question`.
It returns `probabilities` in request order and scalar int64 `prompt_tokens`.
The [GGUF tests](../../crates/nxrt-engine/src/engine/prepared_decision.rs)
exercise pointer and label heads with a standalone archive reader.

## Revision 4

[V3 binding](examples/decision.yaml) · `pkg.nxrt.decision@4`

Bind `tokens` plus the six distinct `set.inputs` ports. Bind `results`
to declared program outputs and check the packaged `tokenizer` descriptor.
Reject a missing label mask, duplicate structural target or width mismatch.

The Rust SDK selects this revision with `InspectedModel::prepare_decision_set`.
Build each `DecisionQuestion` against the prepared model's `contract()`.
Call `decide_batch_with_control` for cancellation and publication of all
answers together. The dynamic interface takes UTF-8 JSON byte vectors
`state` and `questions` (an array), with encoded bytes in `media.i` by
declared position and `spoken.i` by question index, both zero-based.
Request any nonempty subset of these results in any order.

| Result | Type | Meaning |
| --- | --- | --- |
| `probabilities` | float32 vector | Concatenate the rows in question order |
| `option_counts` | int64 vector | Length of each row |
| `prompt_tokens` | int64 scalar | Sum the usage once per actual invocation |

Use the [packed fixture](../../tests/fixtures/onnx_genai_workflows/decision_sets/inference_metadata.json)
as a migration oracle. Preserve the stateless private-host requirement.
Validate the input policy, set recipe, execution mode, question limit,
spoken policy, six distinct structural ports, attention scope, media order
and output width against the selected program. Reject duplicate endpoint
ownership and legacy image lists in a typed-media contract.

Tokenize recipe pieces independently. Keep user text separate from
structural tokens. Preserve question and answer spans, label group order,
per-question option counts and the declared pooling and confidence rules.
Every label token must exist in the tokenizer and fit the head width.
Validate actual usage and output-to-question correspondence before
publishing. Joint contextualization and independent packed execution
must never be silently substituted for one another.

**Checks.** Exercise different option counts, multi-token labels, mixed
media and reordered requests. Reject an out-of-range label, overlapping
structural bindings, unsupported spoken input and missing actual usage.
Check the SDK and server resolve identical availability for the same
package, environment and request.
