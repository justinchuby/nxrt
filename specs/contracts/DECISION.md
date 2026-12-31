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

## Revision 4

[V3 binding](examples/decision.yaml) · `pkg.nxrt.decision@4`

Bind `tokens` plus the six distinct `set.inputs` ports. Bind `results`
to declared program outputs and check the packaged `tokenizer` descriptor.
Reject a missing label mask, duplicate structural target or width mismatch.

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
