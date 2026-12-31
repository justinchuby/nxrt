# Additional catalogue bindings

**V3 targets** · [Catalogue](../../examples/inference_metadata/v3/README.md)

For each identity below bind the exact ports in the example, check dtype,
rank, units and local assets, and reject unknown parameter fields. A missing
optional driver leaves typed calls available. Missing step providers exclude
the program that needs them. These obligations supplement the examples.
They do not advertise installed support.

## Application drivers

| Revision | Required behavior and rejection case |
| --- | --- |
| `pkg.nxrt.visual@1` | Bind each declared image or video output and its range. Preserve frame order. Reject an absent selected result or unknown range. |
| `pkg.nxrt.classification@1` | Resolve input and class scores, optional canvas transform and ordered labels. Validate label count against width. Preserve ties in class-index order. Reject invalid canvases. Raw scores alone need only the direct projection in [MNIST](../../examples/inference_metadata/v3/mobile/mnist.yaml). |
| `pkg.nxrt.foreground@1` | Bind RGB canvas and mask, apply declared letterbox padding and remove it when projecting to source geometry. Reject impossible dimensions. |
| `pkg.nxrt.text.entailment@1` | Bind tokenizer, byte and token limits, ID, mask and segment ports and ordered class labels. Require a score per label. Reject excess lengths before invocation. |
| `pkg.nxrt.synthesis.characters@1` | Check UTF-8 limit, alphabet, separators, ASCII case policy, vocabulary and blank, then bind IDs and mask. Return waveform at the declared rate. Reject unsupported characters and invalid sample rates. |
| `org.example.utterances@1` | Resolve the named paired recognizer without cycles. Honor sample rate, frame size, silence threshold, retained silence, minimum, maximum and increasing draft thresholds in samples. Replace drafts and finalize once. Reject clock mismatch. |

## Host steps

`onnx-genai.image-preprocess@1` binds encoded bytes to the ordered image
transforms and declared pixel result in [pixel flow](../../examples/inference_metadata/v3/21-shared-prefix-pixel-flow.yaml).
Validate transform inputs, pixel budget, channels, interpolation, scale
and normalization. Reject unsupported transforms before decoding.

`onnx-genai.token-policy@1.0` in [ACE](../../examples/inference_metadata/v3/26-ace-music-v1-flash.yaml)
requires a trusted selector, matching tokenizer vocabulary and stop IDs.
Validate logits, token, activity, completion and accepted-length ports.
Require the selected policy and its state and effect contract to be bound
before invocation. Reject an unavailable policy. Never silently forward
logits or choose a sampling algorithm by model name.

## Optional scheduling

`org.example.stable_prefix@1` selects a peer program and ordered edges.
Apply the [prefix bounds](../../examples/inference_metadata/v3/README.md#music-generation-and-incremental-delivery)
only after proving independence and identical publication order. Reject
malformed recognized edges. Without an eligible schedule execute the
ordered reference body.
