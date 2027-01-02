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

### Live video captions

`pkg.nxrt.video_caption@1` gives one ordered sequence its own prepared
handle. The program decides when a sentence starts, changes or ends. A
pause can mean the signer is still thinking. A dropped frame can also
create a gap. Neither lets the camera or UI commit a subtitle.

An ASL to English interface in a V3 package looks like this.

```json
{
  "live": {
    "contract": "pkg.nxrt.video_caption@1",
    "program": "frame",
    "parameters": { "source": "ase", "target": "en" }
  }
}
```

The source and target are language tags. Use `und` for an undetermined
source. Advertise these from inspection. A language tag alone gives no
evidence of translation quality.

| Required port | Meaning |
| --- | --- |
| Input `rgb` | Upright, unmirrored uint8 [1,H,W,3]. Keep dimensions constant for the sequence. A mirrored preview must not reverse the input. |
| Input `clock` | int64 [2] containing nonnegative capture microseconds on a monotonic clock and a final-frame flag (0 or 1). Preserve gaps and reject duplicate or decreasing times. |
| Output `event` | int64 [4] containing kind, start microseconds, end microseconds and byte count. |
| Output `text` | uint8 [capacity] with fixed positive capacity. Read only the indicated UTF-8 prefix. |

Each turn commits one materialized result. **Idle** (0) leaves the screen
unchanged. **Draft** (1) replaces the one pending caption. **Commit** (2)
publishes the supplied sentence once and clears the draft. **Retract** (3)
removes an existing draft. Idle and retract require zero timing and length
fields. Drafts and commits require nonblank text and
`first_capture <= start <= end <= current_capture`. Once a caption commits,
later captions must start at or after its end.

The host should bound capture queues and serialize calls. Keep one frame
of lookahead to flag the last real frame on graceful stop. The package
owns any temporal state, visual features, decoding and language processing.
The driver retains only sequence bookkeeping between turns. On the final
frame resolve any pending draft. On cancellation drop the handle, discard
the draft and leave committed subtitles intact. Restart with a fresh handle
after an execution or output error because program state may have advanced.
Keep video and generated text out of diagnostics.

In Rust select the named interface and call `prepare_video_caption()`,
then `push(&rgb, capture_us, final_frame)`. Tensor bindings use
`prepare_finite()` on the same selection and request `["event", "text"]`
for every frame. The program's committed results can describe a draft
because UI revisions span multiple successful program calls.

### Promptable image segmentation

`pkg.nxrt.promptable_segmentation@1` binds an image encoder and one or more
edit programs. Keep the same prepared handle while editing one oriented photo.
The package owns image sampling, prompt transforms, candidate selection,
feedback representation and projection of probabilities to the source image.
The app owns gestures, letterbox hit testing and display. For example, a
package supporting point edits, rectangle edits and point-based refinement
can declare this interface in the V3 document.

```json
{
  "photo": {
    "contract": "pkg.nxrt.promptable_segmentation@1",
    "programs": {
      "encode": "vision",
      "points": "select_points",
      "box": "select_box",
      "refine_points": "correct_selection"
    }
  }
}
```

Bind exact public names with no interface remapping or parameters. Each
program uses required inputs, committed materialized outputs and effect-free
components without state slots. The driver owns the following cross-call state.

```text
oriented rgb ──► encode ──► immutable feature tensors + source size
                                    │ shared across edits
     normalized points or box ──► edit ◄── previous feedback on refinement
                                    │
                              validate mask
                                    │
                  publish mask and revision, replace private feedback
```

* `encode` takes only `rgb` uint8 `[1,H,W,3]`. Emit one or more feature
  tensors. Choose names distinct from the edit ports. Each edit takes all
  features by matching name, dtype and dimensions, plus `size` int64
  `[2]` containing H and W. This allows dynamic source sizes even when
  the encoder operates on a fixed internal canvas.
* `points` adds `points` float32 `[N,2]` (x,y) and `labels` int64 `[N]`
  (1 include, 0 exclude). `box` adds `box` float32 `[4]` (left, top,
  right, bottom) with strictly positive area. `points_box` adds both.
  Coordinates use the oriented source edges in [0,1], origin at top left.
  Supply the complete prompt for that edit. Inspection exposes `rgb`,
  supported `edits` and the fixed or symbolic N per role in `point_counts`.
* Every edit returns `mask` float32 `[1,H,W]` with probabilities in [0,1].
  Add a `refine_` variant of any declared role to accept private `feedback`
  from the last successful edit. When any refinement is supported, **all**
  edits must also return `feedback` of the same declared dtype and shape.
  Otherwise omit it. A package may retain low-resolution logits here.

The finite tensor API uses int64 `[1]` revisions scoped to one handle.
Submit `rgb` alone and request `["revision"]`. For edits supply the latest
revision under `revision` for a fresh selection or `previous` for refinement,
plus the prompt ports. Request `["mask","revision"]` in order. A stale
revision, invalid prompt or invalid result leaves the previous edit intact.
Encoding another image releases the old image before allocating replacements,
even if encoding fails. Call Rust `clear()` or release the handle on reset
or memory pressure. After eviction, encode again and discard stale UI events.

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
