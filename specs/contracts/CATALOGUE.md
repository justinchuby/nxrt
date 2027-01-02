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
| `pkg.nxrt.speech.utterances@1` | Resolve the named paired recognizer without cycles. Honor sample rate, frame size, silence threshold, retained silence, minimum, maximum and increasing draft thresholds in samples. Replace drafts and finalize once. Reject clock mismatch. |

### Semantic segmentation

`pkg.nxrt.semantic_segmentation@1` assigns one class ID per oriented source
pixel. The program accepts one required `uint8` RGB image of shape
`[1, height, width, 3]`. It emits an `int64` map of shape `[1, height, width]`.
The height and width declarations must match on both ports. Check the concrete
dimensions again when the program returns, including anonymous extents.

```json
{
  "program": "segment",
  "contract": "pkg.nxrt.semantic_segmentation@1",
  "parameters": {
    "rgb": "source_pixels",
    "classes": "class_ids",
    "labels": ["background", "person", "bicycle"],
    "ignore_index": 255
  }
}
```

The driver exposes the stable names `rgb` and `classes`. The parameters bind
them to program ports. The nonempty label array uses zero-based IDs. Reject
blank labels, an optional ignore index overlapping a named class and any
returned ID outside the table other than that index. An ignored pixel has no
class. Keep it transparent and omit it from class counts.

The program owns any resize, crop, padding, normalization and inverse mapping.
For a coarse score map, specify the model's interpolation convention and
class selection order in the program. For example, resizing scores before
ArgMax can give different boundaries than resizing a map of winning IDs.
The renderer uses the original oriented image, selects colors and displays
the declared labels. Overlapping object instances require separate masks
and instance identities.

### Regular grid forecasts

`pkg.nxrt.regular_grid@1` selects one stateless, effect-free program.
Its parameters are the [typed application bindings](../../crates/nxrt-metadata/src/application.rs)
and a `regular_grid` transform. Bind three required FP32 inputs by public
name for grid features, global features and noise. Bind one materialized
FP32 prediction. All four share a symbolic leading row dimension. Derive
channel counts from field order, history, forcing and level counts. Reject
mismatched geometry, incomplete feedback and ambiguous clock or noise sources.

Each request owns its ensemble rows, random draws and physical history.
Supply either target timestamps or explicit forcings. Explicit noise excludes
a seed. For each step, normalize the history, prepare clocks and samples,
invoke the public step and apply predicted differences or absolute values
in physical units. Publish selected targets after the full horizon succeeds.
Cancellation discards the private trajectory. The Rust driver
`GridForecast::bind` accepts a prepared program runtime and an interface name.
`ForecastLimits` bounds the horizon, ensemble rows, published bytes and
per-step work. Direct calls to the normalized step require no driver.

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
