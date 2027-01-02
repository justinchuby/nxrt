# NXRT Mobile

This guide describes the currently shipped products. The [unified Workflow
SDK target](../docs/architecture/SDK_DESIGN.md#one-application-sdk) moves
generation into the Workflow surface. Keep new task semantics in shared Rust
drivers while the existing packages migrate.

Track delivery in [#6381](https://github.com/justinchuby/nxrt/issues/6381).
Both Playground apps use the public, in-process Native CPU session. The base
SDK has no network dependency.

| Consumer | Build and test |
| --- | --- |
| C | [Build an archive and check the C ABI](native/README.md) |
| Swift | [Build the XCFramework, test Swift and open the SwiftUI app](apple/README.md) · [Local files and optional Hugging Face SDK](apple/README.md#choose-a-model-source) |
| Kotlin | [Check JNI on a host JVM, build the AAR and install the Compose app](android/README.md) |

For a graph with opaque state ports, use the SDK's `InvocationSession`.
The [Swift](apple/README.md#carry-state-across-calls) and
[Kotlin](android/README.md#carry-state-across-calls) examples pass a KV
history explicitly. The [native guide](native/README.md#explicit-state)
covers shared owners, immutable versions and retries. The Playground
tensor editor still handles ordinary tensor graphs only.

See the [universal SDK design](../docs/architecture/SDK_DESIGN.md) and [streaming workflow design](../docs/architecture/STREAMING_WORKFLOW.md) for planned interfaces and acceptance criteria.

## Inspect a local model and run independent calls

In the Workflow distribution, inspect the package before loading its graphs.
A descriptor with status `needs_preparation` still needs graph, placement
and memory checks. Inspect the full UTF-8 descriptor document through Swift
`descriptorData` or Kotlin `descriptorJson` for input and output contracts.
Try the following examples offline with the [v3 classifier](native/tests/classifier.json)
saved as `inference_metadata.json` and the [ReLU graph](native/relu.onnx.textproto)
saved as `model.onnx.textproto` in the same directory. The tensor program
exposes `pixels` and `scores` independently of the graph's `X` and `Y` ports.

```swift
import NXRTWorkflow
let scores = try await Model.withInspected(directory) { model in
  let prepared = try await model.prepareTensors()
  return try await prepared.run(["pixels": image], outputs: ["scores"])["scores"]
}
```

```kotlin
import ai.nxrt.Model
val scores = Model.withInspected(directory.absolutePath) { model ->
    val prepared = model.prepareTensors()
    prepared.run(mapOf("pixels" to image), listOf("scores")).getValue("scores")
}
```

Keep the package files available until `withInspected` returns. Prepare once
and run as many calls as needed inside the scope. It closes the model and
all prepared handles on success, error or cancellation. Return output tensors
or other detached values. Use `Model.inspect` with explicit `close` when the
model must live across separate UI actions.

Use `prepareTensors(entry:)` in Swift or `prepareTensors(entry)` in Kotlin
to select a named program. Omit the key for a compatible default or sole
compatible choice. The default contract is `nxrt.tensor` version 1
with materialized results. Prepare once per inspection. Each run starts fresh.
For v3, the program key and direct projection key have separate namespaces.
For example, select the renamed ports in the [classification example](../specs/inference/examples/classify.yaml)
with `prepareTensors(entry: "classify", contract: "nxrt.projection")` in Swift or
`prepareTensors("classify", "nxrt.projection")` in Kotlin. Supply `sample` and
request `confidence`. Inspection describes these ports before graph loading.
Swift and Kotlin expose these declarations through `descriptor.tensors` on
available tensor programs and projections. Its `inputs` and `outputs` maps
use public names. Each port carries its dtype and shape with fixed, symbolic
or unconstrained dimensions. The input's `required` flag distinguishes a
mandatory value from an optional override. Other contracts have no tensor
projection in this field. The full JSON descriptor retains defaults and
constraints.

After preparing the owning program, pass a projection key to a single call.
For example, the classification example accepts the following calls on the
same prepared tensor model.

```swift
let raw = try await prepared.run(["features": features], outputs: ["scores"])
let view = try await prepared.run(["sample": features], outputs: ["confidence"], projection: "classify")
```

```kotlin
val raw = prepared.run(mapOf("features" to features), listOf("scores"))
val view = prepared.run(mapOf("sample" to features), listOf("confidence"), projection = "classify")
```

Omit the projection to use the original ports again. Preparing a projection
directly restricts the model to that view. The C function `nxrt_run_tensor_model`
takes the optional projection key immediately after the model handle. Pass
`NULL` for the prepared ports.

Preparation checks the required components and host steps. A driver contract
cannot be selected as a direct projection.

Keep files immutable until close. Reinspect after changing the installation
or after failed preparation. Keep Kotlin calls on the owning worker thread.

### Generate tokens on a v3 tensor model

To omit a v3 driver at inspection, pass `disabledDrivers: ["pkg.nxrt.text.generate@1"]`
in Swift or `disabledDrivers = setOf("pkg.nxrt.text.generate@1")` in Kotlin.
C callers pass an array of exact contract IDs and its length to
`nxrt_inspect_workflow_model` (use `NULL, 0` for defaults). An optional
disabled view reports `unavailable` with the contract ID. Its program and
direct projections remain usable. A required disabled view prevents preparation
of the package. This runtime choice leaves the binary unchanged.

Inspect `descriptor.generation` on the owning `nxrt.tensor` program. Each key
names a generation interface. Check both the program and view for
`needs_preparation` before selecting it. The raw descriptor includes the
package sampling policy. The typed view exposes row limits, vocabulary
sizes and stop IDs. Prepare the program once with `prepareTensors`.

```swift
let tokens = try await prepared.withTokens("a", interface: "reply",
    maxPromptTokens: 1, maxNewTokens: 4) { events in
  var ids: [UInt32] = []
  for try await event in events { ids.append(event.token) }
  return ids
}
```

```kotlin
val tokens = prepared.tokens("a", interfaceName = "reply",
    maxPromptTokens = 1, maxNewTokens = 4).toList().map { it.token }
```

Open the [generation directory](native/tests/generation) with its
declaration, graph, tokenizer and chat template. The Rust driver encodes
the prompt and checks its token count. The last selected ID has
yet to enter the model, so `consumed` excludes it. A stop ID is delivered
with `stopped` set. Set `rendering: .generated` in Swift or
`rendering = TokenRendering.GENERATED` in Kotlin to receive the generated
suffix. Choose `.withPrompt` or `TokenRendering.WITH_PROMPT` to include
the prompt. Replace the displayed answer with `event.text` on each change.
Both modes omit the stop ID and let the tokenizer revise partial characters.
Each event reports program execution time and logical feedback tensor bytes. For long
answers allow enough output bytes for the event and its full UTF-8 text.
ID-only requests skip this rendering and leave `event.text` absent.

For a named v3 generation interface, `maxNewTokens = 0` validates the
prompt and sampling policy and completes with no events. Prompt and queue
limits must still be positive. The explicit decoder API requires a positive
generation limit.

The same prepared handle can run tensor calls again once the stream scope
ends. A call during an active stream fails immediately. Each request gets
fresh history and a new selector. Pass a complete JSON object via Swift
`samplingJSON` or Kotlin `samplingJson` to override the package policy for
one run. The C API takes the interface name after the model argument to
`nxrt_start_tokens`. Pass null chat options for raw text. Set `render_text`
to 0 for IDs only, 1 for generated text or 2 to include the prompt.
Read token events with `nxrt_text_next` operation 3 and release each lease
before waiting for more credit.

### Chat on the same prepared program

Check that the selected generation view declares `chat == true`. Supply
the full history for each request. The Rust owner renders the package
template and checks its byte, operation and prompt token limits before
generation. Chat requests include replacement text by default.

```swift
import NXRTWorkflow

let options = ChatOptions(maxRenderedBytes: 4096, maxOperations: 10000)
let answer = try await prepared.withChat([ChatMessage(.user, "a")], interface: "reply",
    options: options, maxPromptTokens: 8, maxNewTokens: 4) { events in
  var text = ""
  for try await event in events { text = event.text ?? "" }
  return text
}
```

```kotlin
val answer = prepared.chat(listOf(ChatMessage(ChatMessage.Role.USER, "a")),
    interfaceName = "reply", options = ChatOptions(4096, 10000),
    maxPromptTokens = 8, maxNewTokens = 4).toList().last().text
```

In C, pass a pointer to `NxrtChatOptions` after the interface name. The
prompt buffer then carries a UTF-8 JSON array of messages with `role`
and `content`. Set `tools_json` to null or a JSON declaration for the
template. Tool execution belongs to the caller. Use the same operation 3
events and cancellation handle as for a raw prompt.

### Chat with a photo

[Build the SmolVLM-256M-Instruct example](native/tests/smolvlm/README.md)
from its three pinned ONNX exports. Keep the resulting package outside the
app bundle and import it locally. The SDK reads the same generation interface
for trained and synthetic packages.

Open **Models → Inspect model → Photo chat** on a package with a
[chat RGB input](../specs/contracts/GENERATION.md#chat-prompts). Attach a
photo once and send your question. Follow-ups reuse the same oriented
pixels and prior turns. Replacing the photo starts a fresh conversation.
Clearing the conversation or backgrounding the app drops the attachment
and transcript. Playground submits full history on each turn and makes
no promise of persistent KV or image-feature caching.

Choose a `generationChoices` entry with a non-null `rgb`. Supply uint8
`[1,H,W,3]` in RGB order and the zero-based user message index. One image
is supported per conversation. Use that same index and tensor again when
you append the assistant reply and next user question to `messages`.

```swift
let decoder = try await model.prepareGeneration(choice)
let options = ChatOptions(maxRenderedBytes: 65536, maxOperations: 1000000,
                          image: .init(messageIndex: 0, rgb: pixels))
try await decoder.withGeneration(.chat(messages, options: options), maxNewTokens: 64) { events in
  for try await event in events {
    if let text = event.text { print(text) }
  }
}
```

```kotlin
val decoder = model.prepareGeneration(choice)
val options = ChatOptions(65536, 1000000, image = ChatOptions.Image(0, pixels))
decoder.generate(GenerationModel.Input.Chat(messages, options), 64).collect { event ->
    event.text?.let { println(it) }
}
```

The C entry point `nxrt_start_tokens_with_image` borrows an `NxrtValue`
through startup. Send a structural image part in the selected message.
Only the slot and text enter the template. Pixels travel separately.
The SDK emits replacement snapshots as in ordinary chat.

Regenerate [the synthetic fixture](native/tests/photoChat.nxrtpackage)
with `python3 mobile/native/chat_fixture.py`. It uses actual RGB means to
choose a token, then emits EOS. It tests attachment handling and token
delivery without measuring a trained model's understanding. Run
`RunMetricsTests/testPhotoChat` and `PlaygroundTest#photoChat` for two
colors, longer history and missing-image rejection. For UI tests, stage
the package like the [voice fixture](#synthesize-a-sentence) with title
`00 Photo chat fixture`. Run `PlaygroundUITests/testPhotoChat` and
`PlaygroundTest#photoChatUi` with `-e photoChatUI true` on Android.

### Placement

Pass a placement policy to `Model.inspect` to check feasibility before
loading graphs. The managed workflow owner uses Native CPU. A strict request
for another device or exclusive provider returns an unavailable descriptor
with field `execution.device`. A preference permits CPU and records the reason
in `execution.fallback`. For example, use `placement: .prefer(.webGPU)` in
Swift or `placement = PlacementPolicy.Prefer(ExecutionDevice.WEBGPU)` in Kotlin.
Per-graph sessions have their own provider selection and placement report.

Use `model.workflowReport` for the same preflight that Playground shows
under **Inspect model**. The snapshot survives closing the model. Its
`descriptors` include rejected entries. `inputInterfaces` selects entries
with SDK input descriptions for building controls. Use
`report.generationChoices` to populate text controls from the same inspection.
It preserves the program and interface name for each usable generation view.
Disabled views remain in the report with their rejection reason. For example, a classifier
without canvas geometry still appears in the report and accepts a prepared
tensor through `classify`. It does not offer a photo input.

Use `report.summary` for display. It gives the planned owner or the rejected
field and reason, CPU fallback when applicable, and the declared I/O estimate.
Inspect the structured descriptors for programmatic decisions. A plan alone
does not establish which kernels ran or whether the model fits in memory.

Each descriptor exposes the candidate provider and device, the binary graph
load limit, and optional `execution.workflowIOBytes`. The estimate counts one
copy of each declared workflow input and output using tensor shapes and storage
types. It is absent for symbolic sizes or overflow. It excludes adapter payloads,
weights, caches, queues and scratch. Preparation still checks the graphs and
memory policy. The estimate reserves no memory.

Playground selects execution explicitly. Independent stages use the prepared
tensor model, including stochastic speech synthesis. Stages carrying
declared outputs to the next call opt into feedback. A preparation error always reaches the caller.

To exercise the six real catalog graphs on simulators, verify each file
against the byte count and SHA-256 in `catalog/<name>.json` and copy it as
`catalog/<name>.onnx` under the Playground app cache (`Library/Caches` on iOS,
`cache` on Android). Use `mnist`, `mobilenet`, `u2netp`, `kolam`, `mnli` and
`mms`. Verify the additional [character vocabulary](catalog/mms_vocab.json)
and [entailment tokenizer](catalog/mnli_tokenizer.json). Copy them as
`catalog/vocab.json` and `catalog/pair.json` respectively. Run `DownloadTests/testCatalogTensors` on the iOS simulator and
`-e catalog true -e class ai.nxrt.playground.PlaygroundTest#catalogTensors`
on the Android emulator. The tests validate waveform samples without playback.

## Read one committed journal

The [example workflow](native/tests/publications.json) emits scores, an event
and a revision from the same activation. Inspect the `nxrt.publications` v1
descriptor for input ports and output families. Prepare once on the model worker.

```swift
let journal = try await model.preparePublications()
let records = try await journal.run(["pixels": pixels], maxItems: 5, maxBytes: 48)
```

```kotlin
val journal = model.preparePublications()
val records = journal.run(mapOf("pixels" to pixels), maxItems = 5, maxBytes = 48)
```

This finite API admits direct tensor inputs without external effects.
In [revision mode](native/tests/revisions.json), records retain their original
provisional flags followed by a commit for the same transaction. That commit
uses a separate control slot. No previews escape during execution.
Each call returns copies in authored order after the transaction commits.
The limits bound record count and cumulative logical tensor bytes, including
replacements. Allow space for finalization even when it has no payload.
The reduced view has a separate budget of the same size. Plan additional
memory for graph execution, the aggregate outputs and binding copies.
The example needs three 16-byte tensors and four records. At 47 bytes the
engine rejects the turn before committing. After success the records survive
model close. Apply revisions by output, stream, base and lineage in order.
A finalize operation closes a stream. It is not a new tensor.

## Preview a revision transaction

When the `nxrt.publications` descriptor has `preview: true`, a fresh inspection
can prepare live delivery. The [revision fixture](native/tests/revisions.json)
emits one draft and a finalize. Both are provisional. The callback holds
one queue slot until it returns. Return false to request cancellation.

```swift
let live = try await model.preparePreview()
let decision = try await live.preview(["pixels": pixels], maxItems: 2, maxBytes: 16,
                                      queueBytes: 16) { row in
  print(row.transaction, row.operation)
  return true
}
await live.close()
```

```kotlin
val live = model.preparePreview()
val decision = live.preview(mapOf("pixels" to pixels), maxItems = 2, maxBytes = 16,
                            queueBytes = 16) { row ->
    println(row.operation)
    true
}
```

Swift dispatches the callback to a background queue. Kotlin executes the
call on the owning worker. Always reconcile `decision.outcome` before making
a preview permanent. A commit can win a cancellation race. On abort restore
the saved content of each named stream at its baseline head, sequence,
lineage and closed flag. If no decision was available, discard the local
preview and reopen the model. Journal limits cover the complete transaction
even when a consumer releases every queue slot immediately.

## Rank alternative hypotheses

Under **Models → Inspect model**, select **Text entailment** for the desired
entry. Enter a premise and one claim to see support, neutrality and contradiction
probabilities. Enter two to sixteen claims, one per line, to rank alternatives.
The Playground limits the number of comparisons in a run. The package
declares the UTF-8 limit for each text and the token limit for each pair in
`descriptor.entailment`. Rust checks the encoded pair, including special tokens.

To test an installed package with a non-default entry, run
`python3 mobile/native/entailment_fixture.py DIR /tmp/claim.nxrtpackage`
with the pinned MobileBERT `model_quantized.onnx` and `tokenizer.json`
in DIR. Stage it like the [voice fixture](#synthesize-a-sentence), with title
`00 Claim fixture`. Run `testPackageEntailment` on iOS or
`PlaygroundTest#packageEntailment` with `-e claimUI true` on Android.
The `verify` entry accepts 64 bytes per text and 48 tokens per pair.

For a prepared [entailment program](catalog/workflows/mnli/inference_metadata.json),
supply one premise and a nonempty list of alternatives. A separate claim can
be evaluated on the same model without changing the ranking.

```swift
let scorer = try await model.prepareEntailment(entry: descriptor.entry)
let ranking = try await scorer.rank(premise: ticket, hypotheses: alternatives)
let support = try await scorer.compare(premise: ticket, hypothesis: claim)
```

```kotlin
val scorer = model.prepareEntailment(descriptor.entry)
val ranking = scorer.rank(ticket, alternatives)
val support = scorer.compare(ticket, claim)
```

Both bindings check cancellation between comparisons. Rust applies softmax
across raw entailment logits and returns aligned class indices and relative
weights, highest first. Equal scores retain input order. These weights always
select a best alternative, even when none is supported. Use `compare` for
the support, neutrality and contradiction of a single claim. Dynamic callers
can reuse previous pair results by passing `entailment_logits` as one float32
vector to the entailment driver and requesting `indices` and `probabilities`.

## Classify one example

[Handwriting](catalog/workflows/mnist/inference_metadata.json) and
[photos](catalog/workflows/mobilenet/inference_metadata.json) both declare
`pkg.nxrt.classification` version 1. Its `input` selects one required
application tensor and `logits` selects a materialized float32 row of shape
`[1, classes]`. Inspection reports the accepted input type and shape and the
number of classes. Pass an already normalized example in the declared layout.

```swift
let classifier = try await model.prepareClassifier()
let ranking = try await classifier.classify(input)
let best = ranking.indices.first
```

```kotlin
val classifier = model.prepareClassifier()
val ranking = classifier.classify(input)
val best = ranking.indices.first()
```

Rust ranks finite logits in descending order with the lower class index
first on ties. Each probability is the softmax weight for the class at
the same position. Keep labels in original class order and index them with
the returned IDs. The dynamic equivalent uses
`prepareTensors(contract: "pkg.nxrt.classification")` in Swift or
`prepareTensors(contract = "pkg.nxrt.classification")` in Kotlin.
Supply `input` and request either or both vectors, `indices` (int64) and
`probabilities` (float32). To access raw logits, open a fresh inspection
and select `nxrt.tensor`. Close the model when done.

For [oriented RGB images](catalog/workflows/mobilenet/rgb.json), call
`classifyImage(rgb)` on the classifier. Supply packed sRGB8 with shape
`[1, height, width, 3]`. Rust returns the actual crop and display names in
rank order. Dynamic callers can also request `canvas` and `labels` when
declared. See the [label and geometry rules](catalog/README.md#two-stage-image-inference).

## Use a packaged photo workflow

Under **Models**, install a local or Hub `.nxrtpackage`, choose **Inspect model**
and expand **Photo workflow** for the desired entry. Try the sample or choose
a photo. Classification also supports the camera. The package defines canvas
geometry and preprocessing. Playground displays RGB canvases up to 4096 pixels
per side. The foreground view switches between overlay, mask and aligned image.

Both SDKs expose `descriptor.imageTask` for classifiers and foreground
interfaces with canvas geometry, and for source-aligned semantic class maps. A classifier that takes an already
prepared tensor stays available through `classify`. A matching declaration
still requires successful preparation.

Classification labels are optional. Check `descriptor.hasClassLabels` during
inspection. When the interface omits labels, `classifyImage` returns an empty
`labels` list alongside the canvas, ranked class IDs and probabilities.
Playground shows IDs from `prediction.ranking.indices` and offers the story
shortcut only for a named prediction. Pass the selected entry explicitly when a package has multiple
interfaces of the same type.

```swift
let classifier = try await model.prepareClassifier(entry: descriptor.entry)
let prediction = try await classifier.classifyImage(rgb)
```

```kotlin
val classifier = model.prepareClassifier(entry = descriptor.entry)
val prediction = classifier.classifyImage(rgb)
```

For foreground segmentation, select the entry with `prepareForeground` and
call `segmentAligned(rgb)`. Each preparation uses a fresh inspection.

To exercise these paths offline, place the pinned MobileNet and U²-NetP
graphs in a temporary directory as `mobilenet.onnx` and `u2netp.onnx`.
Run `python3 mobile/native/vision_fixture.py "$work"` with that directory.
The MobileNet fixture exposes labeled `photo`, ID-only `unlabeled` and
preprocessed `tensor_only` interfaces over the same weights. Copy both
generated packages into `vision-fixtures` in the Playground cache.
Run `DownloadTests/testPackageVision` on iOS Simulator or
`PlaygroundTest#packageVision` with `-e vision true` on Android.
For the optional photo UI test, use a clean simulator and stage the generated
MobileNet package as `local.nxrtpackage` in a new `ModelLab-<uuid>` folder
under Application Support or Android no_backup. Set its `title` file to
`00 Vision fixture`. Run `PlaygroundUITests/testPackagePhoto` and
`PlaygroundUITests/testPackageClassIDs` on iOS or `PlaygroundTest#packagePhoto`
and `PlaygroundTest#packageClassIds` with `-e visionUI true` on Android.

## Caption live video

Install a package declaring [live video captions](../specs/contracts/CATALOGUE.md#live-video-captions).
In **Live captions**, select the installed package and inspect it. The camera
controls appear for a supported video interface. Choose a camera, then
**Start live captions**. The front preview is mirrored locally. The workflow
receives the full upright frame without preview mirroring or a center crop.
Use symbolic height and width for camera input when the package can handle
different resolutions. A fixed-size port requires matching captured frames.

Inside `Model.withInspected`, select an entry with `descriptor.videoCaption`.
Prepare once per capture and push frames serially. Use monotonic capture
microseconds, including gaps when frames are dropped. Keep the orientation
and dimensions stable. The workflow owns temporal context and decoding.

```swift
let driver = try await model.prepareVideoCaption(entry: descriptor.entry)
let update = try await driver.push(rgb, captureUs: timestampUs, finalFrame: isLast)
```

```kotlin
val driver = model.prepareVideoCaption(descriptor.entry)
val update = driver.push(rgb, captureUs = timestampUs, finalFrame = isLast)
```

`CaptionUpdate` carries a replacement draft, a committed subtitle, a
retraction or an idle event. Drafts and commits include start and end times
on the capture clock. Playground displays up to three recent commits and
one draft. **Finish** marks the next captured frame as final and stops.
**Cancel** closes the session without requesting a final prediction.
Prepare a new handle after closing or after a workflow failure.

The camera accepts a frame only while the consumer is waiting. On Android,
run `PlaygroundTest#videoCameraFrames` with `syntheticCamera=frames` and
camera permission on a disposable emulator with both cameras set to
`emulated`. The iOS Simulator test uses bundled sample frames. These
tests use `videoFrames.json` for an idle sequence and the `captions.json`
fixture for deterministic subtitle events. Neither fixture translates ASL.

## Select a region with points or a box

Open an installed package with a [promptable image interface](../specs/contracts/CATALOGUE.md#promptable-image-segmentation)
in **Segment a photo**. Choose **Mark sample photo** or **Choose photo to mark**.
Tap **Include** or **Exclude** and mark the photo. For **Box**, tap two
opposite corners. **Apply** uses the current marks on the encoded photo.
**Refine** also uses feedback from the last successful prediction. Each
submission supplies a complete prompt. **Clear marks** discards pending
marks and **Done** closes the editor and releases the encoded image.

Inside `Model.withInspected`, select a descriptor with `promptable` and
supply oriented uint8 RGB `[1,H,W,3]` matching its RGB port. Check
`capability.edits` and `pointCounts` first. These examples assume the
package accepts one point. Coordinates are fractions of the photo extent
from the top left. Keep the latest returned image for each successive
edit. Reusing a stale revision fails.

```swift
let editor = try await model.preparePromptableSegmentation(entry: descriptor.entry)
var image = try await editor.encode(rgb)
image = try await image.edit(points: [.init(x: 0.3, y: 0.5, include: true)])
let probabilities = try image.mask?.floats()
```

```kotlin
val editor = model.preparePromptableSegmentation(descriptor.entry)
var image = editor.encode(rgb)
image = image.edit(listOf(PromptImage.Point(0.3f, 0.5f, true)))
val probabilities = image.mask?.toFloatArray()
```

The float32 mask has shape `[1,H,W]` in source coordinates. The Playground
highlights probabilities of at least 0.5. The shared `native/tests/prompts.json`
fixture checks revision handling and numerical feedback on a synthetic
two-pixel image. It does not measure the quality of a trained segmenter.

## Label regions in a photo

Open a package declaring [semantic segmentation](../specs/contracts/CATALOGUE.md#semantic-segmentation)
and choose **Segment a photo**. The workflow owns resizing, normalization,
prediction and alignment back to the supplied photo. Pass oriented uint8 RGB
`[1,H,W,3]` matching the inspected `descriptor.semantic.rgb` dimensions.
The SDK returns an int64 `[1,H,W]` tensor. Skip `capability.ignoreIndex`
before indexing `capability.labels` with each class ID.

```swift
let segmenter = try await model.prepareSemanticSegmentation(entry: descriptor.entry)
let classes = try await segmenter.segment(rgb)
let ids = try classes.int64s()
```

```kotlin
val segmenter = model.prepareSemanticSegmentation(descriptor.entry)
val ids = segmenter.segment(rgb).toLongArray()
```

Playground leaves ignored pixels unchanged in the overlay and black in the
mask. The legend lists up to 12 classes by pixel count. Both mobile test
suites run the same [dominant-channel fixture](native/tests/categories.json)
on a 3 × 2 image to check orientation, class order and ignored pixels.
For a trained model, [package SegFormer-B0 and verify the overlay](native/tests/segformer/README.md)
against a PyTorch prediction on a rotated photo.

## Segment a foreground

The [foreground workflow](catalog/workflows/u2netp/inference_metadata.json)
bundles an [input graph](catalog/workflows/u2netp/input.onnx.textproto)
alongside the downloaded model. The v3 program binds all seven graph
outputs and publishes only the primary mask. Rust fits the image to the declared
RGB8 canvas, including black borders. The workflow scales by the brightest
channel value with a minimum divisor of one, normalizes and transposes.
Use `try await model.prepareForeground()` in Swift or
`model.prepareForeground()` in Kotlin, then call `segment(rgb)` on the
prepared model. The result contains one float32 probability per canvas
pixel. Use `segmentAligned(rgb)` for the matching canvas and mask.
Choose the threshold and overlay in the app.

The dynamic contract `pkg.nxrt.foreground` version 1 takes `rgb` of shape
`[1, height, width, 3]` and returns `mask` of shape
`[1, 1, canvasHeight, canvasWidth]` with optional `canvas`. Rust checks the declared dimensions during inspection
and validates alignment and the probability range on every call.

## Generate a sample from a seed

A [seeded workflow](catalog/workflows/kolam/inference_metadata.json) can
expose `pkg.nxrt.seeded_normal@1` alongside direct tensor execution.
Inspect `descriptor.seededNormal` for the noise and sample ports. Select
the interface by its public entry even if the package has no default program.

```swift
let sampler = try await model.prepareSeededNormal(entry: descriptor.entry)
let sample = try await sampler.sample(seed: 1)
```

```kotlin
val sampler = model.prepareSeededNormal(descriptor.entry)
val sample = sampler.sample(1L)
```

Reuse the prepared sampler for subsequent calls. The result is a tensor
whose interpretation belongs to the consumer.

In **Models → Inspect model → Seeded sampling**, enter a seed and tap **Run
sampler**. The preview shows the actual shape and up to eight values, or a
byte count. **View as grayscale** interprets a normalized float32 plane
`[H, W]` or `[1, H, W]` as pixels. The preview accepts up to one million
pixels, at most 4096 per side and a rounding tolerance of 0.001 at either
end of [0, 1]. These display limits do not constrain the sampling interface.

Run `python3 mobile/native/seeded_fixture.py MODEL /tmp/seed.nxrtpackage`
with the pinned Kolam ONNX file. Stage the resulting package like the
[voice fixture](#synthesize-a-sentence) with title `00 Seed fixture`.
Run `testPackageSampling` on iOS or `PlaygroundTest#packageSampling` with
`-e seedUI true` on Android. Both exercise the named `draw` entry without
a default program, then check the preview for seeds 1, 2 and 1 again.

The dynamic interface maps `seed` (int64[1], 1 through 2147483646) to
`sample`. Bind `noise` to the program's sole required float32 tensor with
fixed positive dimensions (up to 64 MiB), and `output` to a program output.
Set `algorithm` to `park_miller_48271_box_muller_cos`. Rust starts a fresh
sequence per call. This reproduces the noise sequence without requiring
bit-identical model execution across execution providers.

## Synthesize a sentence

The [character synthesis contract](catalog/workflows/mms/inference_metadata.json)
binds a UTF-8 phrase to a JSON vocabulary, interleaved blanks, a validity
mask and a mono waveform. Include `vocab.json` and the pinned ONNX model
in the directory. Inspect the declared alphabet, separators, byte limit
and sample rate before offering the voice. Both Playgrounds list each supported
`descriptor.synthesis` under **Models → Inspect model**. Pass the selected
`descriptor.entry` to `model.prepareSynthesis(entry: descriptor.entry)` in
Swift or `model.prepareSynthesis(descriptor.entry)` in Kotlin. Omitting the
entry selects the default voice when unambiguous. Rust handles character
normalization and vocabulary lookup.

The downloaded MMS example uses the same capability view and playback path.
Inspection takes a ModelStore lease, resolves the single synthesis descriptor
and closes the model before the user types. Synthesis reopens the installation
under the run lease. The example supplies its initial phrase and license
notice. Input limits come from the active descriptor. The bundled example
allows 100 UTF-8 bytes while the named fixture below allows 24.

To exercise the downloaded model offline, copy the pinned graph and
vocabulary to `catalog/mms.onnx` and `catalog/vocab.json` in the simulator
app cache. Run `DownloadTests/testExampleVoice` on iOS or
`PlaygroundTest#exampleVoice` with `-e catalog true` on Android. Both tests
check the descriptor and require audible mono samples without starting playback.

To reproduce the package UI tests, run
`python3 mobile/native/synthesis_fixture.py DIR` with the catalog MMS
`model.onnx` and `vocab.json` in DIR. This checks the pinned hashes and writes
a local `voice.nxrtpackage` with a named `narrate` entry and a 24-byte limit.
In a clean simulator installation, stage it as `ModelLab-<UUID>/local.nxrtpackage`
under Application Support (iOS) or no_backup (Android), with sibling file
`title` containing `00 Voice fixture`. Use a lowercase UUID on Android
(`uuidgen | tr '[:upper:]' '[:lower:]'` on macOS) so ModelStore lists it. Run `testPackageSynthesis` and `testExploreSynthesis` on iOS or
`PlaygroundTest#packageSynthesis` and `PlaygroundTest#exploreSynthesis` with `-e voiceUI true` on Android. The tests
stop before playback.

```swift
let voice = try await model.prepareSynthesis()
let audio = try await voice.synthesize("Hello, world!")
let samples = try audio.samples.floats()
```

```kotlin
val voice = model.prepareSynthesis()
val audio = voice.synthesize("Hello, world!")
val samples = audio.samples.toFloatArray()
```

Use `audio.sampleRate` for playback. The dynamic contract
`pkg.nxrt.synthesis.characters` version 1 accepts `text` as a rank-one uint8
UTF-8 vector and returns `samples` as a complete float32 row plus an optional
`sample_rate` int64 vector of length one. A failed call returns no playable
audio. The host chooses duration, audibility and output device policies.
This is sentence-level generation. Keep the returned samples for exact replay
when the graph samples randomly. Both directories and archives bind the
same program. The bundled graph keeps its spectrogram internal.

## Upload a single tensor in chunks

For a fixed non-scalar input, prepare an upload and provide rank-one chunks
in row-major order. `TensorChunk.offset` is a zero-based element count.
Provide the other arguments in `fixed`. The selected outputs arrive together
after the source finishes. For the [activation fixture](native/tests/classifier.json)
send two float32 elements at offset 0 and another two at offset 2.

```swift
let upload = try await model.prepareUpload()
let result = try await upload.upload(chunks, input: "pixels", outputs: ["scores"],
                                     stagingBytes: 16, inputBytes: 8, outputBytes: 16)
await upload.close()
```

```kotlin
val upload = model.prepareUpload()
val result = upload.upload(chunks, "pixels", listOf("scores"),
                           stagingBytes = 16, inputBytes = 8, outputBytes = 16)
```

The staging limit covers one complete input. The input queue and output
bundle have separate byte bounds. Gaps, overlaps and incomplete input fail
the run. Start a fresh upload from offset zero to retry.

## Stream independent tensor calls

Choose a single-input tensor workflow and one declared output. Every packet
is a complete invocation with fresh state. Outputs arrive in order while
the source is still open. For example, the [activation fixture](native/tests/classifier.json)
takes four float32 values per packet. Use a demand-driven source or bound
its own queue separately.

```swift
let stream = try await model.prepareTensorStream()
try await stream.withOutputs(packets, input: "pixels", output: "scores",
                             inputBytes: 16, outputBytes: 16, queueItems: 1) { events in
  for try await tensor in events { print(try tensor.floats()) }
}
await stream.close()
```

```kotlin
val stream = model.prepareTensorStream()
stream.map(packets, "pixels", "scores", inputBytes = 16, outputBytes = 16,
           queueItems = 1).collect { println(it.toFloatArray().contentToString()) }
```

Collect Kotlin flows on the model owner. Complete the input flow normally to
drain pending outputs. If capture stops with a `CancellationException`, the
SDK cancels the current run and propagates that cancellation to the collector,
including a collector suspended while processing an output. An input failure
propagates its original error. After catching a source cancellation, a caller
whose own job is still active can collect again on the same prepared model.

In Swift, returning nil from an active input iterator finishes input and
drains outputs. Returning nil after the producer task cancels itself throws
`CancellationError` from the scope. A throwing source can propagate its own
error to the caller while a reader is waiting for output.

Ending collection early or returning from the Swift closure cancels
outstanding work. Swift also cancels the
current native run when a task awaiting `StreamEvents.AsyncIterator.next()` is cancelled.
This includes a child reader with its own timeout while the enclosing task
remains active. Use one reader and return from the closure after cancellation
so the SDK can drain the producer. Each new collection or closure starts a
fresh run. Use `onMetrics` to inspect queue peaks and
cancellation latency. Both tensor and speech streams share the generated
`NxrtStreamRun` and `NxrtStreamWait` handles. Tensor results transfer to
the caller at dequeue. Account separately for results retained by the app.

A worker can commit its outcome while it still owns an admission slot.
The runner releases that slot before reporting the terminal outcome, including
on cancellation. Await the Swift scope or join the Kotlin collection before
starting another call. Other callers may take the slot and the host can still
reduce its limit. A late cancellation cannot change a committed outcome.

## Transcribe a clip or preview an utterance

For `pkg.nxrt.speech.ctc@1`, read `descriptor.ctc` to get the required sample
rate and maximum samples per call. Supply mono float32 PCM shaped
`[1, samples]` at that rate. The package owns feature extraction and the
vocabulary. Rust decodes CTC frames into text.

```swift
if let clip = descriptor.ctc {
  let recognizer = try await model.prepareCTC(entry: descriptor.entry)
  let text = try await recognizer.transcribe(pcm, sampleRate: Int(clip.sampleRate))
  print(text)
}
```

```kotlin
Model.withInspected(path) { model ->
    val descriptor = model.descriptors.single { it.entry == "listen" && it.ctc != null }
    val clip = requireNotNull(descriptor.ctc)
    val recognizer = model.prepareCTC(descriptor.entry)
    println(recognizer.transcribe(pcm, clip.sampleRate.toInt()))
}
```

Open **Models → Inspect model → CTC transcription**. Playground accepts
8–96 kHz mono PCM16 WAV input and microphone utterances from 0.1 seconds
up to the smaller of ten seconds and the entry's sample limit. Longer
recordings from files are rejected. Live capture ends at the limit.
The SDK converts audio to the selected CTC interface's 8–192 kHz rate
before counting samples or making drafts. A 24 kHz test interface accepts
exactly 48,960 samples for the bundled 2.04-second recording. Both
`testPackageSampleRate` and `packageSampleRate` verify that the synthetic
graph sees the complete recording via file input and paced replay.
The prepared model processes each complete prefix again. Each draft
replaces the preceding text and may change earlier words. A slow device
can skip drafts while preserving the final audio. For continuous input
across multiple windows see [paired speech](#stream-paired-speech).

To reproduce the UI checks, run
`python3 mobile/native/ctc_fixture.py MODEL /tmp/ctc.nxrtpackage` with
the pinned NeMo ONNX file. Stage the package like the
[voice fixture](#synthesize-a-sentence), with title `00 CTC fixture`.
Run `testPackageCTC` on iOS or `PlaygroundTest#packageCTC` with
`-e ctcUI true` on Android. The package has a named `listen` interface
and no default program. Both tests transcribe the bundled 32,640-sample
recording in one call and through paced replay without microphone access.

## Choose a live caption interface

Call `model.captionInterface(entry: name)` in Swift or
`model.captionInterface(name)` in Kotlin after inspection. The SDK looks
across streaming transducers and utterance policies. A package with two
speech recognizers and one live policy resolves to that policy. A package
with two live interfaces needs an explicit choice. An unknown key or an
ambiguous lookup returns nil or null. Offer the eligible entries from
`model.descriptors` and let the user pick one.

Pass the resolved entry to `prepareTransducer` when the descriptor has
`transducer`. For `utterances`, pass the policy entry to Swift
`prepareUtterances` or Kotlin `withUtterances`. The policy selects its own
recognizer. Playground uses this lookup for both staged Hub examples and
installed packages. The app checks audio limits and controls capture,
playback pacing and display.

To adapt a microphone or sample recording, pass the actual input rate and
the selected descriptor's rate to Swift `ResampledPCM` or Kotlin
`resampledPCM`. Use mono float32 blocks up to 65,536 samples at 8–192 kHz.
Equal rates skip conversion. Otherwise the SDK keeps a Rust resampling
filter across blocks, ignores empty blocks and drains only at normal EOF.
After conversion, all sample offsets refer to the output rate. Divide by
that rate to display seconds. The paired speech packet API also supports
internal resampling. Choose one conversion point per stream.

## Stream a transducer

A `pkg.nxrt.speech.transducer@1` interface binds multiple programs to one
persistent speech recognizer. Select the public interface name, then take the
sample rate, window, hop and flush from that same descriptor. Audio advances
by the hop. The window also includes overlapping lookahead. Finish the stream
to receive trailing text. Never drop PCM blocks or append the same delta twice.

```swift
let entry = "listen"
guard let profile = model.transducerCapability(entry: entry),
      (8000...192000).contains(profile.sampleRate), profile.window <= 32000, profile.flush <= 32000 else {
  return // Offer another interface or audio configuration.
}
let recognizer = try await model.prepareTransducer(entry: entry)
let pcm = try ResampledPCM(blocks, from: 16000, to: profile.sampleRate)
try await recognizer.withSteps(pcm, sampleRate: profile.sampleRate, maxWindowSamples: 32000,
                               lineBreakAfter: 30) { steps in
  for try await step in steps { print(step.delta, terminator: "") }
}
```

```kotlin
Model.withInspected(path, maxLoadBytes = loadLimit) { model ->
    val entry = "listen"
    val profile = requireNotNull(model.transducerCapability(entry))
    require(profile.sampleRate in 8000..192000 && profile.window <= 32000 && profile.flush <= 32000)
    val recognizer = model.prepareTransducer(entry)
    val pcm = blocks.resampledPCM(16000, profile.sampleRate)
    recognizer.steps(pcm, profile.sampleRate, 32000, lineBreakAfter = 30).collect { print(it.delta) }
}
```

Here `blocks` supplies sequential mono float32 PCM at 16 kHz. Playground
supports a window and flush of up to 32,000 samples each. These are host
limits. Other clients can choose their own limits. Omitting the name requires
an unambiguous transducer. An unknown name returns nil or null during
capability lookup, so the app can offer a different interface before preparation.
In C use `nxrt_prepare_transducer_entry` for a
named interface or `nxrt_prepare_transducer` for automatic resolution.
Inspect again after a failed preparation.

Under **Models → Inspect model**, open **Streaming transducer** and select
**Stream sample** or **Start continuous captions**. The sample replays the
bundled English recording locally. The app retains recent text in memory.

For the two-entry UI test, run
`python3 mobile/native/transducer_fixture.py DIR /tmp/transducer.nxrtpackage`
with the seven pinned local files used by `mobile/native/stage_transducer.py`.
Stage the output like the [voice fixture](#synthesize-a-sentence) with title
`00 Transducer fixture`. Run `testPackageTransducer` and `testExploreTransducer` on iOS or
`PlaygroundTest#packageTransducer` and `PlaygroundTest#exploreTransducer` with `-e trUI true` on Android. Both
select `listen` from two public interfaces over the same programs without
a default. The separate multilingual regression replays the three language
samples with different input block sizes.

## Stream paired speech

The Workflow distributions expose `pkg.nxrt.speech.encoder_decoder` version 1.
Each matching descriptor exposes `speech` with the sample rate, window and
overlap sizes, languages and modes for that interface. The convenience
property `model.speech` is available only when exactly one profile is ready
to prepare. For multiple profiles, choose a descriptor and pass its public
key to `model.prepareSpeech(entry: descriptor.entry)` in Swift,
`model.prepareSpeech(descriptor.entry)` in Kotlin or
`nxrt_prepare_speech_entry(model, entry)` in C. An unknown name fails.
Inspect again to switch interfaces or retry after a failed preparation.
The examples use the same entry for inspection and preparation. Pass
`nil` or `null` to the capability lookup only when there is one available
speech profile. A missing or ambiguous match returns no profile.

Check the model window against your memory budget before preparation.
The profile's `options` helper uses that window as the limit and enables
resampling when the input rate differs. Feed contiguous normalized mono
float samples at the input rate. Split packets to fit the input byte
budget and bound the capture source separately. Both
rates must be 8–192 kHz with at most 16:1 downsampling. Window limits count
frontend samples. Output offsets and aligned units stay in source samples.

```swift
guard let profile = model.speechCapability(entry: entry),
      profile.windowSamples <= maxSamples else { return }
let speech = try await model.prepareSpeech(entry: entry)
var options = profile.options(inputSampleRate: rate)
options.timing = true
try await speech.withCaptions(packets, options: options) { captions in
  for try await window in captions { print(window.coverage, window.transcript) }
}
```

```kotlin
val profile = requireNotNull(model.speechCapability(entry))
require(profile.windowSamples <= maxSamples)
val speech = model.prepareSpeech(entry)
val options = profile.options(inputSampleRate = rate).copy(timing = true)
speech.captions(packets, options).collect { window ->
    println("${window.coverageStart}..${window.endExclusive} ${window.transcript}")
}
```

Collect the Kotlin flow on the model worker. Use one run at a time. Ending
the source flushes the tail. Leaving the Swift scope or cancelling collection
cancels unfinished work. Use a cancellation-aware source. Each transcript
covers all context, including overlap. Display windows independently.
Only coverage intervals partition the stream. Timing uses absolute, half-open
sample ranges starting from the configured origin.

Supply the optional `onMetrics` closure to `withCaptions` or `captions`
to observe each run after shutdown, including cancellation. Keep it brief
and nonthrowing. Both platforms read Rust's queue counters. Peak items and
payload bytes include leased packets. Blocked attempts count retries, so a
nonzero value indicates backpressure and does not imply lost audio.
`firstPublicationNs` measures from opening the stream to enqueueing its
first committed window, including source delays. `cancellationToOutcomeNs`
measures from accepted cancellation to worker resolution. Missing intervals
are nil or null. Neither interval measures display latency.

In Playground, install an imported paired speech package under **Models**
and choose **Inspect model**. Expand **Package transcription** for the
desired interface to see its options. **Transcribe bundled WAV** runs the local
sample. **Choose WAV** accepts mono PCM16 at 8–96 kHz for 0.1–10 seconds.
The app reads the rate from the file and passes up to one second per send
to the SDK. At 96 kHz, one float32 block uses 384,000 bytes and fits the
default 1 MiB input queue. The 10-second limit bounds decoded audio to
960,000 samples. The fixed-rate raw tensor editor still requires 16 kHz.
The language and mode menus use the values advertised by the package.
Leave them at their defaults to let the SDK select the prompt. **Request
timestamps** adds each aligned unit returned by the SDK in seconds relative
to the original recording. Windows can overlap.
The SDK resamples the input when the frontend rate differs. Playground accepts
frontend rates from 8 to 192 kHz and windows up to both 60 seconds and 960,000
samples. Choose an adequate model limit before installing.

Choose **Start package microphone** to stream local audio to the same prepared
speech interface. The first caption needs one full model window plus inference
time. **Finish captions** flushes shorter recordings and the remaining tail.
**Cancel** stops the run. Windows may repeat words in their overlap. The view
retains recent text and clears it in the background. An overrun stops capture
so the SDK never treats a gap as continuous audio. A package with a long
window can take tens of seconds to produce its first caption. This path does
not assume a pause detector or draft policy.

The catalog Q4 download stages the pinned files with a
[paired contract](catalog/workflows/nanoFeatures/paired.json). Both paths use
`prepareSpeech`. Rust manages the Q4 decoder feedback tensors.

For the Playground multi-entry test, run
`python3 mobile/native/paired_fixture.py speech.nxrtpackage paired.nxrtpackage`
on a local V3 Nano package and copy the output to the Playground app cache.
Select `DownloadTests/testNamedSpeech` or `PlaygroundTest#namedSpeech` with
`-e paired true` on Android. The fixture shares weights between two interfaces
with different mode defaults. The tests reject a missing entry, select
`listen` and compare the text and timestamps from WAV and stream inputs.
For the ambiguity check, add `--multiple` to the fixture command and use
`multiple.nxrtpackage` as the output. Copy it to the app cache and run
`DownloadTests/testAmbiguousCaptions` or `PlaygroundTest#ambiguousCaptions`
with `-e multiple true` on Android. The SDK must reject an implicit choice
and accept an explicit retry on the same inspection.

For the corresponding UI tests, stage the same file like the
[voice fixture](#synthesize-a-sentence) with title `00 Paired fixture`.
Run `testPairedEntry` on iOS or `PlaygroundTest#pairedEntry` with
`-e pairedUI true` on Android.

For opt-in simulator tests, stage the paired Nano test package as
`speech.nxrtpackage` beside `en.pcm`, `zh.pcm` and `ja.pcm` from the importer
speech run fixtures (16 kHz mono signed 16-bit samples divided by 32768,
stored as little-endian float32). Set `NXRT_SPEECH_FIXTURES` to this directory
for Swift's `speechWindows`. On Android, select the target emulator with `ANDROID_SERIAL`.
Build and install the Workflow test APK from the repository root.

```sh
mobile/android/build-aar.sh --workflow :assembleWorkflowDebugAndroidTest
adb -s "$ANDROID_SERIAL" install -r mobile/android/build/outputs/apk/androidTest/workflow/debug/nxrt-workflow-debug-androidTest.apk
```

Stage those four files under `cache/speech` in the `ai.nxrt.test` sandbox, then run

```sh
adb -s "$ANDROID_SERIAL" shell am instrument -w -e speech true -e class ai.nxrt.SpeechTest \
  ai.nxrt.test/androidx.test.runner.AndroidJUnitRunner
```

With the 874 MiB paired test package, this three-language check passed on a
3 GiB arm64 Android emulator under the default host budget. It also checks
cancellation, bounded queues, source offsets and 48 kHz resampling.
The separate Q4 catalog test below exercises repeated growing clips.

For the Playground tests, stage the
package directly in the app cache as `speech.nxrtpackage` and run
`DownloadTests/testPackageSpeech` or `PlaygroundTest#packageSpeech` with
`-e speech true` on Android. Both check default transcription and compare text and
timestamps between WAV transcription and chunked replay. They also hold a
full window open until a caption arrives, then send a final short clip.
Replay exercises the SDK stream without opening a microphone.
Use the same package with `DownloadTests/testPackageSpeechSourceRate` or
`PlaygroundTest#packageSpeechSourceRate` (also with `-e speech true`).
These tests create a 48 kHz version of the bundled clip padded beyond one
queue submission, check transcription and timestamps, and verify rejection
by the fixed-rate tensor loader.

The Android Playground test passed on the 3 GiB emulator
with the 874 MiB paired package. The managed encoder recycles CPU tensor
intermediates at last use while the decoder keeps its own sessions.

### Compare distributed speech consumers to Rust

Use the same local paired package and three WAV files as the opt-in
`cohere_asr_v2_speech_run` importer test. Set `NXRT_SPEECH` to the absolute
package path and `NXRT_SAMPLE` to the directory containing `en.wav`, `zh.wav`
and `ja.wav`. The log includes the complete transcript and alignments.
Use only test recordings intended for local logging.

```bash
set -o pipefail
work=$(mktemp -d)
bazelisk test -c opt //:onnx-transformers-importer-test-llama_native \
    --test_env=NXRT_SPEECH --test_env=NXRT_SAMPLE --test_env=NXRT_SPEECH_TRACE=1 \
    --test_arg=--ignored --test_arg=cohere_asr_v2_speech_run --test_arg=--nocapture \
    --test_output=all --test_timeout=600 2>&1 | tee "$work/trace.log"
python3 mobile/stage_speech.py "$work/trace.log" "$NXRT_SAMPLE" "$NXRT_SPEECH" "$work/speech"
```

With the local SwiftPM distribution staged by `mobile/apple/stage-swift.sh --workflow`,
run the standalone consumer on the iOS simulator.

```bash
NXRT_SWIFT_DISTRIBUTION="$PWD/mobile/apple/Artifacts/release-workflow" \
NXRT_SPEECH_FIXTURES="$work/speech" mobile/apple/check-ios.sh --simulator
```

For Android, stage Maven artifacts and run `mobile/android/check-maven.sh`
once with `ANDROID_SERIAL` set to the emulator. Use an emulator with an
empty fixture directory. The shell must allow the app to traverse the newly
created directory. Keep the large model outside the measured APK.

```bash
(
    set -eu
    [[ "$ANDROID_SERIAL" == emulator-* ]]
    test "$(adb -s "$ANDROID_SERIAL" shell getprop ro.kernel.qemu)" = 1
    files=/sdcard/Android/data/ai.nxrt.consumer/files
    adb -s "$ANDROID_SERIAL" shell "mkdir -p $files && mkdir $files/speech && chmod 755 $files/speech"
    adb -s "$ANDROID_SERIAL" push "$work/speech/"{expected.json,en.pcm,zh.pcm,ja.pcm,speech.nxrtpackage} "$files/speech/"
    NXRT_CHECK_SPEECH=1 mobile/android/check-maven.sh
)
```

Both consumers check the complete speech descriptor and compare the UTF-8
transcript, stop reason, coverage and every aligned unit against Rust at
1, 17 and 100 ms, irregular packet sizes and a single buffer. They also
exercise rejection, reuse and two independent source clocks. The streaming
tests use capacity one in both directions.

### Segment audio for a clip recognizer

For a recognizer that re-encodes a growing clip, a V3 package can expose
`pkg.nxrt.speech.utterances@1`. The [Nano example](catalog/workflows/nanoFeatures/paired.json)
names its paired recognizer in `parameters.recognizer` and defines silence
thresholds, draft offsets and clip limits in `parameters.segments`.
Rust validates the target, shared encode/decode roles, clock and segment
bounds during inspection. Each binding names its own recognizer even if
several share weights. An unavailable optional binding leaves the separate
speech interface usable.

Omit `entry` when exactly one inspected descriptor offers `utterances`.
With several bindings, pass the chosen descriptor's public name as `entry`.
An unknown name fails even when a single binding is available. Count
utterance bindings independently of the number of speech recognizers.
For example, the [paired test package](#stream-paired-speech) has a `live`
interface targeting `listen`. Both examples assume contiguous 16 kHz mono
PCM. The host budget must cover the recognizer window, which can be larger
than the longest utterance. Check `policy.requiredSamples(in: model.descriptors)`
in Swift or `policy.requiredSamples(model.descriptors)` in Kotlin before
offering capture. A missing result means the paired recognizer is unavailable.
The SDK repeats this check before preparing weights.

```swift
guard let policy = model.captionInterface(entry: "live")?.utterances else { return }
let pcm = try ResampledPCM(blocks, from: 16000, to: policy.sampleRate)
let (speech, stream) = try await model.prepareUtterances(
  entry: "live", sampleRate: policy.sampleRate, maxSamples: 960000)
try await stream.transcribe(pcm, with: speech) { update in
  display(update.start, update.window.transcript, update.final)
}
```

```kotlin
Model.withInspected(path, maxLoadBytes = limit) { model ->
    val policy = requireNotNull(model.captionInterface("live")?.utterances)
    val pcm = blocks.resampledPCM(16000, policy.sampleRate)
    model.withUtterances("live", sampleRate = policy.sampleRate, maxSamples = 960000) { speech, stream ->
        stream.transcribe(pcm, speech) { update ->
            display(update.start, update.window.transcript, update.final)
        }
    }
}
```

Supply a `Sendable` Swift `AsyncSequence` of `[Float]` blocks or a Kotlin
`Flow<FloatArray>`. The SDK splits blocks for the Rust segmenter and awaits
each recognition and display callback before advancing. It flushes the
pending utterance once at normal EOF. End input normally to finish the last
phrase. Cancellation, capture errors and callback failures propagate without
a final flush. Discard the segmenter after the call.

Updates carry the original sample span, a draft or final flag, the decoded
`window` and the recognition time in `elapsed`. Replace drafts with the
same `start`. Check `window.stop` for silence or truncation before committing
text. Only finals request alignment. Display `window.units` directly on the
source clock. Pass optional `language` and `mode` arguments to `transcribe`
to select values advertised by the recognizer.

In Playground, open **Inspect model → Live transcription**. **Stream sample**
replays the bundled recording offline. **Start continuous captions** uses the
microphone. Both use the same binding as the catalog demo. Playground
accepts 8–192 kHz models with windows up to 60 seconds and 960,000 samples. A package that declares only
the paired recognizer keeps windowed transcription without inferred drafts.

To exercise this path, use the paired UI fixture above with `testLiveEntry`
on iOS or `PlaygroundTest#liveEntry` and `-e pairedUI true` on Android.
The package's 800-sample frames and one-second draft differ from the
catalog settings. The named speech tests also check rejection when the
host budget covers the clip but falls short of the recognition window.
Use a 6 GiB Android emulator for this 874 MiB paired fixture. On a 3 GiB
emulator the encoder hit the process memory limit during preparation, even
with a 1024 MiB model load limit. File admission and runtime allocation
have separate budgets. The Q4 replay below uses different weights.

Standalone JSON segmentation policies and single-binding V3 documents
can also open a segmenter directly.
Use `consume` to split a capture block, awaiting each event before reading more audio.
Call `speech.caption(event)` to decode one such event at its original sample offset.
Drafts skip alignment. Finals request timed units.
Open with the PCM sample rate and a host maximum in samples. Feed ordered
nonempty mono float packets of at most `packetLimit` samples. Rust reblocks
short packets, skips leading silence, and retains at most one utterance
and one frame. Call `finish()` once at EOF. Close the Kotlin stream with
`use`. Dropping a stream discards any pending audio.

Each optional event owns a copy of the clip to recognize. Replace the draft
for the same `start` on each update. A final closes the utterance. Use
`start` for alignment and `endExclusive` for elapsed source time. The latter
includes trimmed silence. These positions refer to the PCM supplied to the
segmenter. A final audio boundary alone does not commit a transcript.

### Check the six-file caption adapter offline

Use `DownloadTests/testCatalogCaptions` on the iOS simulator or
`-e q4 true -e class ai.nxrt.playground.PlaygroundTest#catalogCaptions` on
the Android emulator. Use release native libraries for the real-time
sample feed. Under the Playground cache, install all six
[Q4 pins](catalog/cohere.json) in `q4` and the three WAV pins from
[Starling](catalog/starling.json) in `nxrt-caption-samples`. Use the
`HubArtifact.file` locations (SHA-256 followed by the lowercase extension,
or `.bin` for the external weight files). The tests open and verify local
files before starting. They run the same samples and caption pipeline
as **Stream three languages** without opening a microphone.

The Q4 replay passed on the iOS simulator and 3 and 6 GiB arm64 Android
emulators. Previously the 3 GiB configuration rejected an encoder allocation
at 1,415 frames. The paired driver now releases CPU intermediates after their
last use in encoder-only tensor sessions. Decoder sessions, including graphs
shared by both phases, keep their existing reuse policy.

On the 6 GiB emulator, process RSS at the third final caption went from
1,778 and 1,777 MiB to 1,175 and 1,176 MiB across two replays of the same
recordings. These are callback samples. They do not establish peak memory
or a device minimum.

The tests reload and replay in one process (three times on iOS, twice on Android),
checking the full transcript and timeline digests on each pass. They report
`readyToDraftMs` and `readyToFinalMs` from source readiness to the first
nonempty draft and finalized caption at the UI callback. These durations
include sample pacing and endpoint detection but exclude model preparation.
The draft is a replaceable display hypothesis. The final is an utterance
boundary, distinct from each underlying inference commit. Compare the three
`finalRSSBytes` checkpoints with `beforeLoadRSSBytes` and
`afterCloseRSSBytes`. They cover the entire process. An unavailable reading
is reported as `unknown`. Use these samples to spot growth during a run.
The iOS test also records the Mach physical footprint and allocator live
and reserved bytes after each close. RSS can include clean mappings and
reusable pages. Compare the footprint with the pre-load value to check for
retained storage across closes. The simulator test allows 128 MiB of process
growth, below a full Q4 model and above observed startup costs. This is a
regression check for the fixture, not a limit imposed on SDK users.
Simulator timings and resident memory do not establish device performance.

## Run a workflow

In either Playground, open **Models → Add text generation example → Inspect model**.
Each named v3 text interface gets its own prompt, output limit and history.
The SDK exposes `model.workflowReport.generationChoices` (also available
as `model.generationChoices`) with the owning program, interface
name, context rows and chat availability. Pass the selected choice to
`prepareGeneration`. This checks that the current inspection still offers
the same choice before loading its program. A disabled driver or changed
choice requires a fresh selection. Matching choices do not establish file
identity. Keep the installation lease for the entire run.

The prepared generator binds the program and interface together. Use text
for raw completion or chat messages with explicit template limits for a
chat-capable choice. Both paths use Rust tokenization and start with
fresh state. The caller supplies conversation history on each chat turn.
A default program is optional. Each request must fit
`promptTokens + maxNewTokens - 1 <= maxRows`. Lower **Output limit** to
leave room for a longer prompt. The UI caps output at 128 tokens per turn.

For a positive output request, use `choice.budget(requestedOutput: 32)` in
Swift or `choice.budget(32)` in Kotlin to size UI controls. The bound
generator computes the prompt budget from the requested output and
applies any stricter caller limit. Requests beyond the context are rejected.
The last sampled token is never fed back.
Rust validates the encoded prompt, including the rendered chat template.

Inspection sums the bytes in one row of every bound feedback tensor.
`feedbackBytesPerRow` times the consumed rows gives the logical payload
reported by each token event. Use `choice.feedbackBytes(consumedRows: n)`
(Swift) or `choice.feedbackBytes(n)` (Kotlin) for checked arithmetic.
Missing estimates, overflow and out-of-range counts return nil or null.
Zero means no explicit feedback payload. This counts one copy and excludes
weights, internal state, extra buffers, transfers and workspace. Keep memory
admission independent of this number.

Both SDKs own the native worker through inspection, stream collection and
cleanup. Swift keeps the closure on the caller’s actor. Kotlin runs it on
the model worker, so switch to the main dispatcher for UI updates.

```swift
try await Model.withInspected(url, maxLoadBytes: 67_108_864) { model in
  guard let choice = model.generationChoices.first(where: { $0.name == "reply" }) else { return }
  let generator = try await model.prepareGeneration(choice)
  try await generator.withGeneration(.text("user hello assistant"), maxNewTokens: 2) { events in
    for try await event in events where event.changed {
      if let text = event.text { await show(text) }
    }
  }
}
```

```kotlin
Model.withInspected(path, maxLoadBytes = 67108864L) { model ->
    val choice = model.generationChoices.single { it.name == "reply" }
    val generator = model.prepareGeneration(choice)
    generator.generate(GenerationModel.Input.Text("user hello assistant"), maxNewTokens = 2).collect { event ->
        event.text?.let { text -> withContext(Dispatchers.Main) { show(text) } }
    }
}
```

Stage [dual.nxrtpackage](native/dual.nxrtpackage) like the
[voice fixture](#synthesize-a-sentence) with title
`00 Multiple views`. Run `testMultipleGenerationViews` on iOS or
`PlaygroundTest#multipleGenerationViews` with `-e multiText true` on Android.
The raw `complete` interface has six rows. The `reply` interface supports chat.
Run `testExplorePackage` or `explorePackage` with the same fixture and Android
flag to verify rejection in Generate art and inference in Write a story.
With the sampler UI fixture and its Android flag, run `testExploreSampling`
or `exploreSampling` for seed replay from Explore.

For declaration routing, stage the packages from the individual scenario
tests in the app cache under `explore-fixtures/`. Name them
`mobilenet.nxrtpackage`, `u2netp.nxrtpackage`, `seed.nxrtpackage`,
`claim.nxrtpackage`, `voice.nxrtpackage`, `ctc.nxrtpackage` and
`transducer.nxrtpackage`. Run `DownloadTests/testExploreInterfaces` or
`PlaygroundTest#exploreInterfaces`. These checks inspect the SDK reports
without loading the model weights.

To test the lower-level tensor editor, return to the bundled text example.
Expand **Tensor workflow · step · nxrt.tensor** and choose **Run tensor workflow**.
With the default sizes, the result includes `history [1, 2, 1]` and
`logits [1, 1, 6]`. These names come from the package's public program ports.
Turn off **Return history** and run again to request only `logits` from the SDK.
Selecting fewer outputs limits the tensors returned to the app. The program
may still compute intermediate values or update state. Select at least one
output to run. The graph editor separately exposes the default graph's own ports.

The workflow editor estimates dense bytes for the inputs you supply and the
outputs you request before allocating input buffers. It omits blank optional
inputs, counts attached media and binds named dimensions from supplied inputs.
An anonymous output extent or a symbol with no input binding stays unresolved.
Unsupported types and arithmetic overflow also leave the byte total unknown.
For the text example, the default inputs occupy 12 bytes. The output total is
unknown until you deselect the dynamically sized history, leaving 24 bytes of
logits. These figures exclude model weights, state, intermediates, runtime
copies and allocator overhead. They do not predict peak memory or device fit.

After a successful run, **Actual tensors** shows the input buffers supplied and
the selected buffers returned by the SDK. For example, the default step returns
8 bytes of history plus 24 bytes of logits. **Run with memory checks** also
samples the process after assembling inputs but before opening the model, after
preparation, after the SDK returns outputs and after closing the model. Ordinary
runs skip these four samples. The last checkpoint can still include input data,
allocator caches and unrelated work. The lifetime RSS high-water mark can
predate the run. Missing readings remain unavailable. These local results
replace the previous preview and are not exported.

For other installed packages, inspection lists the tensor entries exposed by
the SDK. Named dimensions share a size across inputs. Unnamed dimensions
can be set independently. Sizes start at one. Enter comma-separated values
or leave a required input blank for zeros. Blank optional inputs are omitted.
The editor accepts Float16, BFloat16, Float32, Float64, Bool and signed or
unsigned integers of 8, 16, 32 or 64 bits. Inputs share a limit of one million
elements. Integer parsing preserves the full UInt64 range. Half-precision
inputs pass through Float32 before narrowing. Values that would produce
infinity or NaN are rejected. Output previews show up to eight values or a
byte count for an unfamiliar type.

For compatible ports, expand **Use media input** to attach photos or WAV
files. Each workflow input can hold its own attachment. The editor checks
shared dimensions before accepting another file. Attachments replace typed
values until removed and count toward the same limit. Backgrounding the
app clears them. Android retains existing attachments while the system
picker opens for an additional file. Verify the displayed conversion
against the model card. A compatible shape only enables the picker.
Choose a conversion explicitly or use numeric input.

The [typed V3 workflow](native/tests/typed.json) and its
[Identity graph](native/tests/typed.onnx.textproto) exercise all 13 types.
To run the example locally, save the JSON as `inference_metadata.json` beside
the graph and open the directory with `Model.withInspected`. Select the
`echo` program. Kernel support depends on the model and execution provider.

For a [graph-free V3 workflow](native/tests/graphless.json), save just the
JSON as `inference_metadata.json` in an empty directory. Use the same
`Model.withInspected` and `prepareTensors` calls to run `echo`. It emits
the Int64 input `x` as `y`. The same fixture includes a `media` program
that returns a 160 × 96 RGB crop and a waveform. Its Boolean mask shares
the waveform's `samples` axis. The editor fills a blank mask with zeros.

Declared assets and graph references still undergo validation. Publishing
a graph-backed `.nxrtpackage` or exporting ONNX still requires a primary
graph.

For v3 programs, use [Model.inspect and prepareTensors](#inspect-a-local-model-and-run-independent-calls).
The lower-level `Workflow.load` (Swift) and `Workflow.open` (Kotlin) examples
below use a v2 workflow directory.
The Rust engine loads a directory containing inference metadata and local
artifacts, or a managed `.nxrtpackage`. Application code uses logical input
and output names. The same API works after graph ports are renamed in metadata.

```swift
import NXRTWorkflow
let model = try await Workflow.load(directory)
do {
  let outputs = try await model.run(["image": image], outputs: ["scores"])
  await model.close()
  return outputs["scores"]
} catch {
  await model.close()
  throw error
}
```

```kotlin
import ai.nxrt.Workflow
val scores = Workflow.open(directory.absolutePath).use { model ->
    model.run(mapOf("image" to image), listOf("scores")).getValue("scores")
}
```

Keep the directory immutable until close. Kotlin calls must stay on one
worker thread. Swift serializes calls on a private worker. Ordinary directories
use the native interpreter, including graphs with private random operators.
Selecting an entrypoint or supplying a positive slot capacity requests managed
execution. Archives use the managed loader too. Use `reset()` between independent
sequences and after an execution error. The optional `feedback` setting for
[explicit tensor caches](catalog/README.md#what-controls-execution) defaults
to off. Use the generation API for packaged text generation.

For a small offline integration example, see the [Swift consumer](apple/consumer/Sources/Check/main.swift)
and [Kotlin consumer](android/consumer/src/workflowChecks/kotlin/Decoders.kt). Both use the
[same metadata](native/tests/workflow/inference_metadata.json) with the bundled
[ReLU graph](native/relu.onnx.textproto) copied as `model.onnx.textproto`.
The application sends `pixels` and requests `scores`. The graph's internal names
`X` and `Y` stay behind the workflow boundary. Both consumers run again after
reset and check that a closed workflow rejects further calls.

## Platform coverage

Use the [Swift](apple/README.md) or [Kotlin](android/README.md) guide to
build a local SDK. The build targets are arm64 iOS 16+ and Android API 26+
on arm64-v8a. A target floor alone gives no evidence of performance or
compatibility on the oldest supported OS. The checks below use locally
staged artifacts. Public distribution and physical device qualification
remain open.

Use this table to review [#6381](https://github.com/justinchuby/nxrt/issues/6381)
by workstream. Each issue owns its full acceptance criteria. The linked changes
are implementation examples. Record simulator, emulator and physical runs
separately, including model revision, OS, device, build flags, actual provider
and any failures. Include a constrained device in the hardware matrix.

| Workstream | Reproduce locally | Merged changes | Remaining checks |
| --- | --- | --- | --- |
| [Packaging #6382](https://github.com/justinchuby/nxrt/issues/6382) | SwiftPM XCFramework and Maven AAR. Check [module inventories](#offline-sdk-inventory) and [independent consumers](#standalone-sdk-startup). | [#6574](https://github.com/justinchuby/nxrt/pull/6574) · [#6576](https://github.com/justinchuby/nxrt/pull/6576) · [#6652](https://github.com/justinchuby/nxrt/pull/6652) | Verify published artifacts from clean apps and measure release builds on physical devices. |
| [Inference #6383](https://github.com/justinchuby/nxrt/issues/6383) | Run [cross-format KV handoff](#cross-format-kv-handoff) and [generation cancellation](#playground-resource-policy) with independent consumers. | [#6447](https://github.com/justinchuby/nxrt/pull/6447) · [#6590](https://github.com/justinchuby/nxrt/pull/6590) · [#6690](https://github.com/justinchuby/nxrt/pull/6690) | Qualify [named tensor workflows](#run-a-workflow) across target devices. Verify long-running cancellation and close under device pressure. |
| [Model sources #6384](https://github.com/justinchuby/nxrt/issues/6384) | Check [Hub pins and sidecars](#search-and-browse), [interrupted transfers](#test-interruption-during-a-live-download), offline reopen and failed updates. | [#6638](https://github.com/justinchuby/nxrt/pull/6638) · [#6642](https://github.com/justinchuby/nxrt/pull/6642) · [#6645](https://github.com/justinchuby/nxrt/pull/6645) · [#6666](https://github.com/justinchuby/nxrt/pull/6666) · [#6669](https://github.com/justinchuby/nxrt/pull/6669) | Verify [HubAccess](#authenticated-hub-access) with real gated accounts and server-side revocation. On phones test process loss and space reclamation after the last lease. |
| [Inspection #6385](https://github.com/justinchuby/nxrt/issues/6385) | Compare [install budgets](#inspect-an-installation-before-downloading), [tensor sizes](#estimate-dense-input-and-output-sizes) and [activation plans](#estimate-activation-storage-for-a-concrete-input). | [#6601](https://github.com/justinchuby/nxrt/pull/6601) · [#6657](https://github.com/justinchuby/nxrt/pull/6657) · [#6659](https://github.com/justinchuby/nxrt/pull/6659) | Extend [dense KV growth](#compare-context-lengths) to provider-reported opaque state, shared backing and transfer overlap. Extend [local comparison history](#local-comparison-history) to accelerators with reliable driver and option identities. Calibrate peak estimates on devices. |
| [Playground #6386](https://github.com/justinchuby/nxrt/issues/6386) | Run [SwiftUI and Compose demos](#try-playground) for generic inputs, TinyStories, live camera and [streaming speech](#streaming-speech-checks). | [#6634](https://github.com/justinchuby/nxrt/pull/6634) · [#6671](https://github.com/justinchuby/nxrt/pull/6671) · [#6675](https://github.com/justinchuby/nxrt/pull/6675) · [#6676](https://github.com/justinchuby/nxrt/pull/6676) · [#6679](https://github.com/justinchuby/nxrt/pull/6679) | Verify VoiceOver and TalkBack navigation across all screens after [automated checks](#device-ui-checks). Qualify real camera and microphone capture and permission flows on hardware. |
| [Acceleration #6387](https://github.com/justinchuby/nxrt/issues/6387) | Check [strict selection and fallback](#choose-execution-placement) for CPU, optional Drift Metal and optional Drift GLES. | [#6528](https://github.com/justinchuby/nxrt/pull/6528) · [#6530](https://github.com/justinchuby/nxrt/pull/6530) · [#6531](https://github.com/justinchuby/nxrt/pull/6531) | Record kernel placement, correctness and transfer costs on hardware. QNN needs separate evidence. Include a non-Qualcomm Android. |
| [Resources and Lab #6388](https://github.com/justinchuby/nxrt/issues/6388) | Inject [pressure and cancellation](#playground-resource-policy), [compare diagnostics](#diagnostics-overhead), [replay a public Lab report](#standalone-lab-replay) and [validate sustained runs](#sustained-lab-runs). | [#6682](https://github.com/justinchuby/nxrt/pull/6682) · [#6683](https://github.com/justinchuby/nxrt/pull/6683) · [#6686](https://github.com/justinchuby/nxrt/pull/6686) · [#6687](https://github.com/justinchuby/nxrt/pull/6687) · [#6690](https://github.com/justinchuby/nxrt/pull/6690) | Extend [MobileNetV2 replay](#standalone-lab-replay) to nonzero public inputs. Measure sustained throughput, throttling and memory on hardware. Check accelerator fences and diagnostics overhead on devices. |

## Try Playground

Open **Models** (then **Add model** if an installation is selected). Scroll
to a catalog entry to download its pinned weights. Once installed, find
the example controls on the selected model, above its raw tensor details.

| Demo | Try this |
| --- | --- |
| [Decision](catalog/README.md#english-decisions) | Download MobileBERT. Analyze the sample ticket, switch examples or edit the claim and rerun. |
| [Image generation](catalog/README.md#image-generation) | Download Kolam Kala. Generate a pattern, step forward, then return to the same seed. |
| [Foreground segmentation](catalog/README.md#foreground-segmentation) | Download U²-Net. Segment the sample or choose a photo. Switch among overlay, mask and original. |
| [Text to speech](catalog/README.md#english-text-to-speech) | Choose a 256 MiB model limit. Download the noncommercial MMS voice, synthesize a short English sentence, then play or replay it. |
| [Continuous multilingual captions](catalog/README.md#continuous-multilingual-captions) | Set the model limit to 1024 MiB. Download Nano (14 languages) or Starling (8 languages), then stream the three-language sample or speak into the microphone. |
| [Speech recognition](catalog/README.md#english-speech) | Download NeMo. Transcribe the English sample, then try an audio file. |
| [Photo classification](catalog/README.md#two-stage-image-inference) | Download MobileNetV2. Classify the sample or choose a photo. |
| Text generation | Download TinyStories and its tokenizer. Continue a story from a prompt, a photo label or a transcript. |

See the [showcase plan](SHOWCASE.md) for additional model families, their
interaction designs and acceptance tests.

### Explore the tools

Start in **Explore** and choose a scenario. Live captions, art generation,
speech synthesis, segmentation, photo classification, story completion,
decision making, audio transcription and handwriting recognition each have
a dedicated entry. Choosing a task does not start a download. Review the
model and size first, then choose whether to install it.

Explore loads example configurations in the background. Android reads the
selected example. On iOS, photo and speech tools also check the examples
they can send results to. Both apps validate each model and its companions
as one Hub snapshot. If a file is missing or revisions differ, you can
still choose an installed package. **Models** lists unavailable examples
separately.

To use your own model, install a `.nxrtpackage` from a file or Hugging Face
in **Models**. Open a scenario under **Explore**, tap **Use installed package**
and choose the saved copy. The picker lists packages without opening each
one. Only the selected package is inspected, under a store lease and the
selected load limit. **Use example** returns to the catalog without removing
the package.

To pass a result between tools, tap **Keep text for another tool** under
a transcript, a still photo’s top label, a story, a completion or the
latest assistant reply. Choose the destination yourself. For example,
open **Text to speech**, select an installed voice package, and tap
**Use kept text as speech input**. Review or edit the text before tapping
**Synthesize speech**. You can also use the text as a prompt, chat message,
ticket or premise. A populated field offers an explicit replacement action.

Each Playground window holds one result of up to 64 KiB of UTF-8 in memory.
Inserting the result consumes it. **Discard text**, backgrounding the app
or a memory-pressure reset clears the pending transfer. This feature
does not use the system clipboard. Destination input limits still apply.

When the archive exceeds the current limit, Explore waits for you to choose
a limit before opening it. You can keep the current limit or select the
smallest available preset that covers the file. For example, for a 114 MB
voice package and a 64 MiB limit, tap **Inspect with 256 MiB limit**.
An archive can contain multiple workflows, so its size alone does not
determine the memory needed for a particular run. A larger limit can
increase memory pressure. Changing the limit clears the prior inspection
and results. Tap the inspection button to refresh the controls.

| Scenario | Controls from the SDK workflow report |
|---|---|
| Write a story | Named text generation views, with chat when declared |
| Generate art | Seeded normal sampling with optional grayscale preview |
| Classify a photo or Segment a photo | Classification with canvas geometry, foreground extraction or source-aligned semantic segmentation |
| Text to speech | Character synthesis |
| Make a decision | Text entailment |
| Transcribe audio | CTC or paired speech |
| Live captions | Streaming transducers, utterance policies or paired speech |

The handwriting canvas still uses its dedicated digit model. A package
without a matching interface can still be opened in **Models** for its
other workflows, tensor editor and graph inspection. A matching declaration
does not establish device support or guarantee the weights will load.

1. **Explore → Recognize digits** uses a [pinned MNIST model](https://huggingface.co/onnxmodelzoo/mnist-12/tree/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5)
   from Hugging Face. Check the repository, license and download size.
   Draw a digit in the center and tap **Download from Hugging Face**.
   The app verifies the byte count and SHA-256 in the [bundled descriptor](catalog/mnist.json)
   before publishing the file. No drawing is sent to the network.
2. Tap **Recognize**. A three-pixel-wide vertical stroke centered in the
   28 × 28 grid should give 1. Restart in airplane mode and try another digit.
   The same installation appears under **Models**. Removing it from either
   screen removes it from both. The Swift Hub client may still have a cached
   copy outside the installed library.
3. **Models** keeps an offline library of trusted ONNX models.
   **Model limit** starts at 64 MiB. Choose 256, 1024 or 4096 MiB to allow
   larger installs for this screen. The limit includes companion files and
   external weights. Local files must be self-contained. A standalone binary
   ONNX graph can be at most 2 GiB. Use external weights or a package for
   larger models. Increasing the limit can exhaust device memory.
   Start offline with **Add bundled ReLU** or **Add bundled .nxrtpackage**.
   Use **Choose local ONNX or package** with the system file picker or paste
   a public Hugging Face file link. Select **Repository**
   to enter the repository, revision and exact path separately. Or select
   **Search**, enter a name or owner and tap **Search Hugging Face**. Choose
   a public repository and filter its ONNX files and packages by path. The screen explains
   restricted access, missing SHA-256 evidence and files over the size limit.
   **Check Hub file** fetches metadata only. Review the resolved commit URL
   and size, check the license with the publisher and tap **Install model**.
   A transfer never runs the graph. Relaunch and tap **Inspect model** to
   read its declarations without creating a session. For a Hub graph that needs
   [external weights](#install-an-onnx-graph-with-external-weights), check
   and approve those separately.
4. Set **Size s1**, **Size s2** and other dynamic dimensions (default 1).
   Equal symbols use the same size across all input axes. For example, for
   token IDs and a mask both shaped `s1 × s2`, use 1 and 3 for one sequence
   of three tokens. Enter `101, 42, 102` and `true, true, true` if the model
   expects Int64 IDs and a Bool mask. Supply the model's actual token IDs.
   Numeric fields do no tokenization or preprocessing. For compatible
   inputs, expand **Use media input** to attach a sample or choose a file.
   Verify the input contract against the model card before choosing this
   option. Matching shapes alone cannot establish the intended modality.

   | Input type and shape | Explicit conversion |
   | --- | --- |
   | UInt8 `[1,H,W,3]` | Center crop to W × H, RGB in NHWC order. Each dynamic spatial axis defaults to 224. Each side must be 1–4096 and the crop must fit the element limit. |
   | Float32 `[1,3,224,224]` | Center crop to 224 × 224, divide by 255, subtract RGB means (0.485, 0.456, 0.406), divide by (0.229, 0.224, 0.225), transpose to NCHW |
   | Float32 `[1,samples]` | Mono PCM16 WAV at 16 kHz, 0.1–10 seconds, scaled by 1/32768. No resampling or padding |

   One attachment overrides that port’s numeric field and sets its symbolic
   dimensions, including sizes shared with other ports. Other inputs keep
   their numeric values. Check length and mask inputs explicitly. **Remove
   media** restores the numeric field and leaves sizes editable. Switching
   models, inspecting again or backgrounding clears the attachment. Media
   preparation precedes inference timing and uses CPU. Placement settings
   apply to the graph you run.

   Try this offline in **Models** with **Add RGB preprocessing** or
   **Add speech features**. Tap **Inspect model**, expand **Use media
   input**, attach the corresponding sample, then **Run locally**. The
   graphs return normalized pixels or audio features and a length.
   They reuse the assets from the classification and transcription demos.

   Enter comma-separated finite Float16, BFloat16, Float32, Float64,
   signed or unsigned 8-, 16-, 32- or 64-bit integers, or Bool values
   (`true`, `false`, `1`, `0`). Leave a field blank for zeros.
   Initializers keep their defaults. Unknown ranks and other types require
   the SDK. **Run locally** checks prepared shapes, returns output shapes
   and byte counts, and previews up to eight values of each supported type.
   The editor permits nonnegative sizes up to one million per axis and up
   to one million total input elements.
   All requested outputs are materialized before preview. The file
   limit does not bound model memory. Use small trusted graphs only.
   **Add model** keeps earlier installations. Open **Library** to switch
   files. Each entry shows the graph file size and a short local identifier.
   Switching clears inputs, results and measurements. **Delete from Models**
   removes only the selected copy. The original local file is untouched.
   A deletion hides the entry on the next library scan and rejects new work
   from stale windows. Existing requests can still open companions and
   finish. The last request releases the installation after native teardown.
   A separate deletion marker lets the next scan retry interrupted cleanup.
   This coordination covers windows in one Playground process. SDK callers
   managing their own files must coordinate their own readers and writers.
   Changing **Model limit** clears the current inspection, weight plan and
   measurements. Inspect again before running. Lowering it keeps existing
   installs and download journals. Resume checks the current limit again.
   This choice resets when the screen is recreated. A package above the
   selected limit can still be previewed before download.

   **Library quota** shows logical usage and lets you choose 64, 128, 256,
   512 or 1024 MiB, or **No limit** (default). The choice persists across
   launches. New installs reserve their model and companion bytes before Hub
   transfer or local publication. External weights reserve the missing blobs.
   The charge includes in-flight reservations and files pending deletion
   until the last reader closes. Interrupted weight installs retain charges
   for completed blobs. Limits below usage are rejected. Nothing is evicted
   automatically.

   Each installation has a private directory. The quota counts top-level
   payloads once per installation. Metadata, partial downloads, temporary
   staging, and duplicate assembly files are outside the quota. Check device
   free space separately. Cancelled Hub downloads can be discarded manually.
5. In **Models**, select **Add model** if needed, then **Download MobileNetV2**
   (14 MB). Tap **Try sample photo** or **Choose photo** for local CPU inference.
   The app reads a single image up to 32 MiB and 50 megapixels, applies orientation
   and displays the 224 × 224 center crop. A [shared ONNX input graph](catalog/mobilenet_input.onnx.textproto)
   converts the crop into normalized NCHW Float32. The classifier consumes
   that tensor and the app shows the top three ImageNet labels after softmax.
   This recipe verifies the [bundled pin](catalog/README.md) on each run.
   Other files have no inferred photo recipe. The app does not upload photos.

   On iOS or Android, tap **Start live camera** and allow camera access to classify
   the rear camera's center crop. The preview shows the frame that produced
   the three labels. Playground reuses both sessions, skips
   frames while busy and waits 250 ms after each prediction. Tap **Stop
   camera** to clear the preview and release the sessions. Leaving the
   screen or losing foreground activity stops capture. Camera permission is
   optional. **Choose photo** works without it. Only the demo apps use
   AVFoundation and CameraX for capture. No camera frames are written to
   storage or sent to the Hub.
6. In **Models**, tap **Download NeMo** (27 MB). Choose **Transcribe sample**
   or **Choose WAV** for a mono, 16 kHz, signed PCM16 recording between 0.1 and
   10 seconds. The demo uses an English speech recognizer and greedy CTC decoding.
   WAV input needs no microphone permission. The app reads the file locally and
   clears the transcript and timing when backgrounded. The real-time factor
   (RTF) divides elapsed time by decoded frames / 16,000. A value below 1
   means the pipeline finished faster than the recording plays. Timing starts
   when reading the WAV and ends after SDK cleanup. It includes local model
   verification, feature extraction and recognition with fresh sessions,
   and CTC decoding. It excludes selection, download and display. The timing
   stays on screen only and is independent of the Models diagnostics export.
   See the [speech recipe](catalog/README.md#english-speech)
   for model, recording and attribution details.

   On iOS or Android, tap **Stream sample** to see drafts without microphone access.
   For a live utterance, tap **Start microphone**, allow access and wait for
   **Listening…**. Tap **Finish utterance** or let capture reach 10 seconds.
   Leaving the screen or pausing the activity cancels capture. Audio stays
   in memory. Only a nonempty final transcript can seed a story or a ticket.
   To triage a voice message, install MobileBERT and NeMo. Open NeMo,
   transcribe an English WAV and choose **Use transcript as ticket**.
   Review the text and edit the claim before choosing **Analyze ticket**.
   This runs locally. No ticket is submitted. Switching models or putting
   the app in the background resets the ticket to the sample.

   NeMo exposes no streaming state here. The app reuses one prepared CTC workflow and
   reprocesses the utterance so far each second, replacing the draft. Under
   load it skips stale drafts and keeps the full audio for the final pass.
   The 10-second cap bounds memory and repeated work. Reported duration for
   this mode is audio length. Use the WAV path for cold inference timing.
7. **Download TinyStories** in **Models** installs a quantized language model
   and its tokenizer together (16 MB). Review the linked model card first.
   Tap **Generate story** to continue an English prompt offline. Use **Cancel**
   to stop between steps. See the [generation recipe](catalog/README.md#story-completion).

   A standalone graph installed by Hub link stays available for tensor
   inspection. **Write a story** requires the same graph and the pinned
   tokenizer together. Both selections can coexist. The library labels
   multi-file entries with the file count and total declared size. Each
   installation counts separately against storage and can be deleted
   independently.

   **Use a photo or recording as a starting point.** Install TinyStories
   with its tokenizer first. Choose **Add model** to install MobileNetV2
   or NeMo, or open either one from **Library**. After classification,
   choose **Use top label in story**. After transcription, choose
   **Use transcript in story**. Review or edit the English prompt, then
   choose **Generate story**. Shorten prompts longer than 64 tokens.
   Both steps run locally after installation. Only the top class name
   or the transcript goes into the prompt. TinyStories generates fiction
   and has no access to pixels or audio. It cannot verify a caption or
   answer a spoken question reliably. No generation runs on selection,
   and no prompt is saved to the library.
8. In **Models**, choose **Add text generation example**, **Inspect model**, enter `hello`, then tap
   **Generate up to 128 tokens**. The [synthetic decoder](native/chat.nxrtpackage)
   replies `reply` to `hello`. Send `hello hello` next and it replies `reply`
   again. Tap **Clear conversation** and repeat `hello hello` to get
   `reply reply`. The previous assistant message changes the model's logits.
   For managed workflows without named views, choose **Try text generation**.
   Enable **Use chat template** for packages declaring a template, or enter a
   fully formatted raw prompt. Each request opens a fresh decoder and streams
   locally. Chat resends the complete conversation kept in memory. Clear it
   explicitly, change modes or background the app to discard it. Stopped and
   failed turns stay out of history. Graph placement controls apply only to
   the tensor runner.
9. **State Lab** runs two bundled graphs offline. In **Accumulator**, tap
   **Add 2** to reach 5. **Save branch**, add 2 again to reach 7, then
   **Restore branch** and **Subtract 1**. The graph now returns 4. In
   **KV attention**, append [2, 4] and then [0, 0]. The second query has
   equal scores for both rows, so the output is [1, 2]. Restore a shorter
   prefix or reset when the eight-row history fills.
10. **Tensor Lab** runs a [bundled ReLU graph](native/relu.onnx.textproto)
   without a download. Verify X = [-1, 0, 2, 3] produces Y = [0, 0, 2, 3].
   Change a slider and run again.

State Lab keeps one current version and one optional saved version. Restore
changes the input to the next call and leaves the saved version available.
Reset, a model change, leaving the tab or backgrounding the app releases both
versions. These examples use the public SDK and known graph contracts for
[TensorBundle](native/accumulator.onnx.textproto) and
[KVCache](native/history.onnx.textproto). They do not infer a state mapping
for an arbitrary import or persist state to disk.

The handwriting example installs a single graph through `HubInstaller`.
The signed [catalog pin](catalog/mnist.json) gives its revision, size and
digest. The [workflow document](catalog/workflows/mnist/inference_metadata.json)
binds its classifier ports. The model counts against the shared library quota.
Earlier pre-release builds kept a standalone digit file outside the library.
Reinstall once if the shared library has no matching entry.

The digest checks the bytes against the chosen source. It does not establish
publisher trust, graph safety or runtime compatibility. Use app-private storage
and serialize deletion with active readers. Single-file installation does not
resolve external data or load a package automatically.

### Pause and resume

In **Models**, choose **Pause** during a Hub download. After relaunch,
**Unfinished downloads** shows the original pinned URL, file count and total
bytes. **Resume download** uses the saved revision even if the repository's
default branch moved. **Discard download** frees the staged files without
touching installed models. An unreadable plan can only be discarded. No
download restarts automatically.

Within each Playground process, simultaneous requests for the same pinned
selection in the same library share a transfer, quota reservation and install.
Each caller must pass its own size checks. A different digest or companion
list for an active entrypoint conflicts. Pausing one request detaches it.
The transfer stops when the last request leaves. Wait for it to stop before
resuming or discarding its journal.

The Playground keeps the selection, partial bytes and completed files in an
app-private directory excluded from backup. Retry verifies each completed
file (including the TinyStories model before fetching a missing tokenizer).
Before publishing, Playground reopens the entire selection and checks every
digest together. This adds a local read of the selected payloads. Only the
final directory rename makes the model available in the offline library.

To try an updated revision, use **Add model** and keep the working copy.
The quota must cover both revisions. Quota refusal, an interrupted companion
transfer or failed verification leaves the earlier installation available.
Resume or discard the unfinished revision independently. After testing the
new installation, remove the old one explicitly to reclaim space.

For external ONNX weights, reopen the installed graph and repeat
**Check Hub weights** and **Install weights** to reuse verified files.
Progress counts received bytes. Wait for the offline entry before using the model.

The SDK defaults to a private `.transfers` directory under the installation
root. Pass a stable private cache when the install directory is temporary.
Keep the cache and its parent directories under app control. Both mobile
platforms reject a symbolic link at the cache directory or partial file and
require the locked partial to have just one hard link. A restart can truncate
this file. If validation fails, stop all writers, discard the stale staging
entry without following links, then retry. Keep the active installation.
Use the same descriptor and cache on retry. The cache key includes the
SHA-256, length and extension. One writer can hold a file at a time. A second
writer fails with a retryable lock diagnostic. Pause takes effect between
network reads, before the final synchronous verification. For multi-file installs, retain the staging directory and call `open`
before fetching a previously completed companion.

Both clients follow up to eight HTTPS redirects. They reject destinations
with embedded credentials and reapply the original range and identity
encoding at each hop. HTTP 401/403 indicate an access problem. For HTTP 429,
wait before retrying the saved download. An error response body cannot
replace a partial file, even when the error page exceeds the model size.

A 206 response must match the exact remaining interval. A full 200 response
restarts the file at zero. A complete cached file goes straight to verification.
NXRT checks the whole digest before atomic publication and resets corrupt data.
A successful install releases the partial payload and retains a zero-byte
lock file. Evict the private cache only when no downloads are active.
A fresh `inspectInstall` budgets a full transfer and a verified copy. For
resumes on one volume, use Swift `pin.download(to: root, availableBytes: free)`
or Kotlin `pin.download(root, availableBytes = free)`. These overloads use
the default cache and check the remaining payload after locking the file.
An 8 MiB download with 3 MiB saved needs 13 MiB more. When only publication
remains, it needs 8 MiB. Supply current free space, excluding any reserved
headroom. This check cannot reserve space against other writers. If the
volume fills, free space and retry with the same cache. A completed transfer
survives publication errors. Allow extra space for filesystem overhead.

In Swift and Kotlin, `HubFileLink.parse(link)` extracts `repository`,
`revision` and `filename` offline. Pass these fields to `HubArtifact.resolve`
to pin the file. Use an HTTPS link on huggingface.co with the path
`/owner/model/blob/revision/path` or `/owner/model/resolve/revision/path`.
Encode a slash inside a revision as `%2F`. Only the optional
`?download=true` suffix is accepted. Do not paste credentials or signed URLs.

### Authenticated Hub access

The SDK defaults to anonymous requests. After explicit sign-in, create one
`HubAccess` per login from a [fine-grained read token](https://huggingface.co/docs/hub/security-tokens)
supplied by the host. The user must already have [repository access](https://huggingface.co/docs/hub/models-gated).
The SDK does not prompt for credentials or read them from the environment.
Playground and the optional Swift `HuggingFaceCatalog` search stay anonymous.

```swift
let access = try HubAccess(token: token)
let pin = try await HubArtifact.resolve(repository: repo, filename: filename,
                                        maxBytes: limit, access: access)
// After the user reviews the revision and size
let file = try await pin.download(to: accountDirectory)
```

```kotlin
// On an I/O worker
val access = HubAccess(token)
val pin = HubArtifact.resolve(repo, filename, maxBytes = limit, access = access)
// After the user reviews the revision and size
val file = pin.download(accountDirectory)
```

Keep the login handle so the sign-out handler can call `access.revoke()`
(on a worker on Android). The handle cannot be reactivated. Revocation drops
the local token, requests cancellation of active HTTP operations and prevents
subsequent network use. A transfer that has entered synchronous verification
and publication can still finish. Await outstanding jobs before removing
account storage. Revocation does not invalidate the token on Hugging Face
or remove downloaded files. Use the Hub token settings for remote revocation.

`HubSnapshot.search` and `browse` also accept `access`. Pins selected from
a snapshot inherit its handle, as do external files planned from a bound
graph. The handle covers range previews, downloads and `ModelSource` staging.
Only the canonical HTTPS Hub receives the bearer header. Once a request
leaves that origin, all subsequent hops are anonymous, even on return.
Descriptors never store tokens. Rebind a restored pin with
`pin.withAccess(access)` after login.

Scope model stores, transfer caches, shared jobs and any optional
`swift-huggingface` cache to the signed-in account. An offline open or a
verified local cache hit does not check remote permissions. Never ship
tokens in an app, paste them into repository URLs or include them in logs.

### Search and browse

Search returns up to 12 models with a published commit. Refine the query
to narrow the list. A restricted result can require login or license
approval and cannot be opened through Playground search. Browsing fetches
up to 8 MiB of metadata for the selected commit, with 10,000 files by
default. The SDK lists all sized files. Playground shows the first 20 ONNX
matches and a local filter. Only the selected file counts toward the
installation byte limit. Selection reuses the same listing without network
access. Release the snapshot when finished to drop that metadata.

Before preview or installation, both Playgrounds show the repository's
declared license IDs and flag restricted or unknown access. This also
applies to pasted file links. The model card opens in the browser on
request at the pinned revision. The README may be missing. Review the
terms there. Missing or malformed declarations display as unavailable.
Playground skips preview and installation for known restricted selections.

Swift and Kotlin expose this context as `snapshot.notice` and
`artifact.notice` on fresh selections. A restored descriptor has no notice.
Publisher metadata stays out of verification and resume keys. For the
pre-release C ABI, replace `nxrt_hub_resolve` with `nxrt_hub_review` and
pass only the returned JSON's `descriptor` string to artifact functions.
Rebuild native libraries and bindings together.

The Swift example checks for an exact public result

```swift
let matches = try await HubSnapshot.search("onnxmodelzoo/mnist-12")
if let hit = matches.first(where: { !$0.restricted && $0.repository == "onnxmodelzoo/mnist-12" }) {
  let snapshot = try await HubSnapshot.browse(repository: hit.repository, revision: hit.revision)
  let plan = try snapshot.selectModel(filename: "mnist-12.onnx")
  print(plan.bytes)
}
```

In Kotlin on a worker thread

```kotlin
import ai.nxrt.selectModel

val matches = HubSnapshot.search("onnxmodelzoo/mnist-12")
matches.firstOrNull { !it.restricted && it.repository == "onnxmodelzoo/mnist-12" }?.let { hit ->
    val snapshot = HubSnapshot.browse(hit.repository, hit.revision)
    val plan = snapshot.selectModel("mnist-12.onnx")
    println(plan.bytes)
}
```

### Run a packaged graph

Both SDKs and Playgrounds accept a trusted, immutable, local
`.nxrtpackage` ZIP anywhere the tensor session accepts a model path. In
Playground choose **Add bundled .nxrtpackage**, tap **Inspect model**,
then **Run locally**. Blank input gives 2. Enter 3 to get 5. The weight
comes from a separate member inside the package. No extraction or second
download is needed. On Android the file picker must provide a display
name ending in `.nxrtpackage`.

Swift

```swift
let session = try await Session.load(url)
let result = try await session.run(["X": Tensor([3], shape: [1])], outputs: ["Y"])
await session.close()
```

Kotlin, on a worker thread

```kotlin
Session.open(file.absolutePath).use { session ->
    val input = Tensor.floats(longArrayOf(1), floatArrayOf(3f))
    session.run(mapOf("X" to input), listOf("Y")).getValue("Y").toFloatArray()
}
```

`InvocationSession` accepts the same package path for graphs with explicit
state. See [graph selection and storage constraints](native/README.md#packaged-graphs).
Opening a graph does not run an enclosing workflow or generation loop.

### Install an ONNX graph with external weights

In Playground, tap **Inspect model**, then **Check Hub weights**. This
explicit network step checks the entire graph, including nested tensors
that the top-level initializer count may miss. Review the download and
staging estimates, then tap **Install weights**. Inspect again to verify
the assembly and enable local execution. After interruption, repeat the
check and installation. Verified complete files are reused. Deleting the
library entry also removes its weights.

In the SDK, after installing a pinned graph into a fresh private directory, ask for
its external dependencies. Planning fetches the listing at the graph's
commit, checks the graph digest and validates the required byte ranges.
Pass a saved sized listing to the synchronous overload to avoid network
access. The total byte limit includes the graph. The file count limit also
applies to the listing. Review the requested files, their total size and
the free space required for staging before granting consent.
`additionalPeakBytes` reserves the sidecars plus an assembled copy of the
graph and every sidecar if the filesystem denies hard links. Allow extra
room for filesystem overhead and unrelated writes.

Swift, off the main actor

```swift
let group = try await HubGroup.plan(graph: graph, in: root, maxBytes: budget)
if approved(group.downloadBytes) {
  for file in group.files { try await file.download(to: root) }
  let path = try group.publish(in: root)
  // Save group.descriptor with the app's private library record.
  let model = try await Session.load(path)
  await model.close()
}
```

Kotlin, on a worker thread

```kotlin
val group = HubGroup.plan(graph, root, budget)
if (approved(group.downloadBytes)) {
    group.files.forEach { it.download(root) }
    val path = group.publish(root)
    // Save group.descriptor with the app's private library record.
    Session.open(path.absolutePath).use { model -> println(model.signature()) }
}
```

Use `HubGroup.open` with the saved descriptor, root and budget to verify
the assembled graph and weights on offline restart. Supply only trusted
app-owned descriptors. Keep each installation on a private volume with
atomic renames. Keep it immutable through session use.
See the [native contract](native/README.md#hub-groups-for-onnx-external-data)
for lifecycle and failure handling.

Managed workflows from
`.nxrtpackage` archives and text streaming have separate integration work in
[SDK](https://github.com/justinchuby/nxrt/issues/6383),
[Hub](https://github.com/justinchuby/nxrt/issues/6384) and
[Playground](https://github.com/justinchuby/nxrt/issues/6386).

## Playground resource policy

All Playground inference sessions in one scene or activity share the
[optional host grant](native/README.md#optional-host-admission). The host
uses these example limits. The SDK leaves them to the embedding application.

| Signal | New native loads, initializations and runs |
| --- | --- |
| Background or stopped activity | No admission. Cancel producers at call boundaries. |
| Foreground, low power or serious thermal pressure | One concurrent call. Android thermal hints require API 29+. |
| Foreground, no reported constraints for 10 seconds | Up to two concurrent calls. |
| Memory warning | Retire the grant, drop the demo screens and require **Start fresh**. |

Already admitted calls can finish. The limit counts calls across sessions,
independently of the number of CPU threads used by a kernel. No grant
measures RAM or promises immediate reclamation. Inputs, results and saved
branches are transient. The application never replays them after a warning.
Committed models remain in the offline library. A new scene or activity
after process loss starts with no in-memory checkpoint.

The memory test injects the iOS notification through a Debug-only control
and calls the Android trim callback. It saves a branch and checks two
pressure cycles. The pause survives iOS backgrounding and Android activity
recreation, including a trim delivered while stopped. Android retains only
the pause flag in a ViewModel backed by saved state. A warning after the last
OS snapshot may be lost on process death. UI-hidden alone leaves the grant
intact. After **Start fresh** the accumulator starts at 3 with no branch and
subtracting 1 returns 2.

The Android `retiredSessionCannotUseReplacementGrant` test retains an SDK
output and its session across a warning. The old output remains readable,
the old session rejects new work and the replacement produces the same
answer.

The iOS `DriftTests/testInFlightPressure` and Android
`PressureTest#inFlightPressure` tests exercise the native part of the
warning during an actual CPU Attention call with 262,144 past rows per head.
Both require the host snapshot to show a zero limit **and one active call**
after revocation. They fail if the call already finished. One pass drains
normally, rejects a subsequent run and verifies every returned key and value
after session closure. A second pass also cancels the caller. The native run
still completes once, admission drains to zero and no result is published.
Swift observes cancellation in the SDK. Android checks coroutine cancellation
after the synchronous call and closes on the same worker before join returns.

These Attention checks inject the grant change directly. The generation
checks below exercise the same limiter with a streaming decoder. Neither
test simulates physical RAM exhaustion, process death or GPU fences.

For generation, the Engine test
`cancel_at_prefill_and_decode_boundaries_then_retry` pauses the tiny decoder
after the first or second forward and cancels from a second thread. It checks
the exact published token prefix, forward count and a complete retry on the
same engine. Run `cargo test -p nxrt-engine --lib application::decoder` to exercise these
checkpoints. The standalone mobile consumers separately exercise early exit
and model reuse at delivery boundaries. A managed workflow may commit before
delivery, so event counts alone cannot locate an in-flight forward.

For a real decoder, put the pinned TinyStories graph and tokenizer under
`Library/Caches/story` on iOS or `cache/story` on Android. Name each file
with the SHA-256 from `mobile/catalog/tiny.json` or `tiny_tokenizer.json`
and its original extension (`.onnx` or `.json`). Run
`DriftTests/DownloadTests/testCancelStoryAndRetry` or
`PlaygroundTest#cancelStoryAndRetry` with `-e catalog true` on Android.
The reader pauses after one and seven deliveries on separate runs. Each
pause must produce a blocked writer, a single queued event, at most 4096
queued bytes and one final metrics snapshot. At each boundary, exercise
both ordinary cancellation and cancellation after setting the dedicated
limiter to zero. The latter must observe one active stream under the zero
limit. A separate run revokes admission at event seven without cancelling
and must still finish all 32 events.

After either cancellation or completion, the active count must return to
zero. While paused, a new generation on the same prepared program must fail
with an admission error before publishing a token. Restore the limit to one
and compare all 32 retry events to the reference, excluding elapsed time.
This models temporary suspension. A memory warning retires the Playground
grant permanently and requires a fresh owner.
The Rust test `terminal_delivery_releases_admission_before_retry` holds
cleanup open to check the ordering independently of device speed.

## Validation

Run host checks first, then build device targets. Test repeat inference,
missing files, relaunch and leaving the screen during execution. Record OS,
hardware, configuration, artifact size and observed result. A host pass or
unsigned device build alone does not verify device execution.

### Download a checked development snapshot

In [Mobile SDK consumers](https://github.com/justinchuby/nxrt/actions/workflows/mobile-sdk.yml),
choose **Run workflow** on a trusted revision and enable **Retain checked
pre-release SDKs and Android native symbols for seven days**. Normal PR runs
perform the checks without retaining these artifacts. A successful platform
job attaches the following downloads to the workflow run. Select the same
commit and run attempt when matching the Android binaries and symbols.

| Artifact prefix | Contents |
| --- | --- |
| `nxrt-apple-` | `release/` and `release-workflow/` with SwiftPM and XCFramework ZIPs, inventories, SHA-256 sums and a Workflow Playground project |
| `nxrt-maven-` | Local repository with all six Android coordinates, sources, Playground ZIP, inventory and symbol index |
| `nxrt-android-symbols-` | Matching unstripped JNI libraries by variant and ABI, with SHA-256 sums |

Extract each Actions download into a separate empty directory. Check the
commit in the SDK's `build-info.txt` against the workflow run. Use the offline
checks below with the extracted Apple variant directory or Maven root. For
Android symbols run `sha256sum -c SHA256SUMS` from their extracted root,
then match them to the Maven download as described below.
Follow the [SwiftPM](apple/README.md) or [Gradle](android/README.md) consumer
instructions. Use a fresh Gradle cache or refresh dependencies when switching
between snapshots with the same development version.

These are temporary CI builds. They do not publish a release, sign a shipping
app, upload to Maven Central or establish physical device support.

### Open Playground from a development snapshot

Verify the [SDK inventory](#offline-sdk-inventory) first. Use a fresh
directory per build, including when the development version is unchanged.
The examples use prebuilt Native CPU binaries. No Rust, Bazel, CMake or
app-side native compilation is required. Xcode and Gradle need their normal
third-party dependencies available for the first build. Model weights are
downloaded separately when requested.

**iOS** — Extract `release-workflow/nxrt-swift-workflow-<version>.zip` with
Archive Utility or `ditto -x -k`. Preserve the executable bit on
`sdk/apple/embed-metal.sh`. Open `sdk/apple/Playground/Playground.xcodeproj`
in Xcode on an Apple Silicon Mac, select the `PlaygroundDeviceTests` scheme and
an arm64 iPhone simulator, then Run. Keep the sibling SDK, catalog and
native fixtures in place. The optional Metal frameworks are excluded.

**Android** — In the Maven download root, extract
`nxrt-playground-<version>.zip` so `sample/` and `ai/` are siblings.
Open `sample/android/playground` in Android Studio, or use Gradle 8.11.1,
JDK 17 and the Android 35 SDK from the Maven root.

```sh
gradle -p sample/android/playground assembleDebug
adb -s "$ANDROID_SERIAL" install -r sample/android/playground/build/outputs/apk/debug/Playground-debug.apk
```

Choose an arm64-v8a emulator. The standalone project restricts the
`ai.nxrt` group to the local Maven snapshot. Keep its generated
`gradle.properties` next to the settings file.

On either platform choose **Models → Add bundled .nxrtpackage**, inspect
the model and run locally with the initial zero input. Expect a single
Float32 value of 2. This step needs no network or Hub account. The app uses
the development Playground identifier. Use a clean simulator to avoid
replacing an existing installation.

### Offline SDK inventory

Staging writes `nxrt-<distribution>-<version>.json` next to the Apple ZIPs
or at the Maven repository root. Keep a trusted copy from the build that
produced the SDK. Verify before extracting or resolving dependencies with
Python 3.11+ and the [standalone checker](sdk_inventory.py).

```sh
version=0.1.0-dev.9
python3 mobile/sdk_inventory.py apple mobile/apple/Artifacts/release "$version"
python3 mobile/sdk_inventory.py apple-workflow mobile/apple/Artifacts/release-workflow "$version"
python3 mobile/sdk_inventory.py android mobile/android/build/maven "$version"
```

Choose the command matching your distribution. Only maintainers staging new
artifacts should use `--write`. The check reads the archives without installing
the SDK. It compares SHA-256 and size for the selected release files. On Apple
it compares every XCFramework payload in the two ZIPs and checks the declared
arm64 slices and header sets. On Android it checks all six coordinates,
Gradle file references, Maven checksums, minimum API level, packaged JNI
library paths and native binding classes. Other versions in the repository
are outside this check. The Maven inventory also pins the demo ZIP and
`nxrt-android-symbols-<version>.json`. To associate crash symbols with a
specific SDK, pass the separate symbol root.

```sh
python3 mobile/sdk_inventory.py android "$MAVEN_ROOT" "$version" --symbols "$SYMBOL_ROOT"
```

During staging the NDK checks the unstripped ELF symbol table and build ID,
then strips a temporary copy and checks its SHA-256 against the exact JNI
member in the AAR. The offline check matches both hashes to the index and
prints the build ID and symbol path for each coordinate. Match the ID from
the crash report before symbolication. An unstripped library may lack source
line information for code compiled without debug info. The NDK and symbol
files are optional when checking the Maven download alone.

For a single-version symbol snapshot, add `--snapshot-checksums` to the
verification command. CI rejects missing, extra or symlinked files and
writes `SHA256SUMS` from the verified pairs. Run `sha256sum -c SHA256SUMS`
inside the symbol directory to check the files independently.

The standalone Android build checks the resolved release dependency graph
for each SDK variant and verifies that its minified test app requests no
Internet permission. The host app opts into networking. The Maven snapshot
includes `sdk-dependencies.txt` with the exact selected versions for each
test app. A host application can resolve different versions.

A matching inventory establishes consistency with the supplied reference.
Anyone able to replace both the inventory and the artifacts could regenerate
the hashes. Obtain them through a trusted release channel.

### Reopen a package in a new process

The [standalone checks](#standalone-sdk-startup) exercise these archives
on an iOS simulator or Android emulator. They use only local fixtures and
synthetic Hub descriptors. The tests run without a live repository.

| SDK modules | Fixture | Required output in both processes |
| --- | --- | --- |
| Hub | [external](native/external.nxrtpackage) | Float32 input `X = [0]` gives `Y = [2]` using packaged weights. |
| Hub and Workflow | [chat](native/chat.nxrtpackage) | One user turn with `hello` gives token IDs 4 and 5, final text `reply` and EOS. |
| Hub and Workflow | [generation](native/generation.nxrtpackage) | Same graph and output with a six-row budget instead of 4096. |
| Hub and Workflow | [completion](native/completion.nxrtpackage) | Raw `user hello hello assistant` gives IDs 4, 4 and 5, final text `reply reply` and EOS at six consumed rows. |
| Hub and Workflow | [dual](native/dual.nxrtpackage) | With no default program, both interfaces independently produce the chat and raw results above. |

For each archive, the first process starts with an empty store, installs
through `HubInstaller` and runs under `HubSelection.withInstalled`. The next
process receives only the installation directory. It reopens the verified
selection, repeats inference, releases its lease and deletes the installation.
All four generation archives install as `nested/model.nxrtpackage`. The
consumer reads `generationChoices` without relying on filenames. Each
`prepareGeneration` consumes an inspection, so the client opens a fresh
inspection for each choice under the same installation lease. Each stream
uses a one-item queue. The tests check the consumed rows and four bytes of
feedback per row from this fixture’s scalar Float32 history.

In Playground, run **Add bundled .nxrtpackage** for the external-weight
case or **Add text generation example** for the chat case. Inspect the
model, leave chat enabled and enter `hello`. The [UI checks](#device-ui-checks)
exercise these paths separately. Live download and physical-device checks
are tracked separately in [#6384](https://github.com/justinchuby/nxrt/issues/6384).

### Cross-format KV handoff

Every [standalone SDK variant](#standalone-sdk-startup) runs the same
[Attention graph](native/history.onnx.textproto) directly and from
[history.nxrtpackage](native/history.nxrtpackage). The fixture generator
embeds the graph unchanged. The [native smoke test](native/smoke.sh)
regenerates the archive and checks its bytes against the checked-in copy.

The producer and consumer can each load either representation. Each of
the four pairings creates a fresh KV owner. The producer appends one row
and closes before the consumer opens with the same owner. Both SDKs check
every output against known Float32 values of shape `[1, 1, 1, 2]` and
compare the bytes to the direct-to-direct run.

| Call | Cache passed in | Input | Expected output |
| --- | --- | --- | --- |
| Produce prefix | Empty | [2, 4] | [2, 4] |
| Continue | Saved prefix | [0, 0] | [1, 2] |
| Start independent request | Fresh empty | [0, 0] | [0, 0] |
| Branch | Original prefix | [2, 4] | [2, 4] |

The zero query averages all rows, so accidental reuse in the independent
request changes the answer. Branching also detects mutation of the prefix
because the cache holds only two rows. This tests in-process ownership across
sessions with a compatible graph. It gives no guarantee of state portability
across unrelated models or process restarts.

Each pairing also runs eight simulated suspension and recovery cycles.
The host drops its call limit to zero, checks that an attempted update is
denied, closes the session and checks that no call remains active. After
restoring the limit, a replacement session retries against the saved prefix.
The test alternates the continue and branch inputs, requires a successor
and compares output bytes to the uninterrupted run. This exercises the
admission and eviction path with a live state owner. An application that
loses the owner on process death must rebuild state from retained inputs
or tell the user that the request cannot resume.

### Standalone SDK startup

After staging the [Apple](apple/README.md) or [Android](android/README.md)
SDK, run `mobile/apple/check-ios.sh --simulator` or
`ANDROID_SERIAL=<serial> mobile/android/check-maven.sh` from the repository
root. Each startup check emits an `nxrtStartup=` JSON record in nanoseconds.
[The shared check](check-startup.py) requires a complete series and verifies
that the total covers all measured phases. It prints milliseconds per variant.

- `initNs` starts before the first SDK version check and includes creating a
  one-slot host grant. `loadNs` measures opening the local ReLU graph with
  diagnostics enabled. Both SDKs check the CPU route.
- `firstResultNs` spans both phases, input setup and the first call through
  float conversion. `runsNs` keeps that call and eleven subsequent calls in
  order. The warm median excludes the first. Each result must match exactly.
- After closing the session, `reloadNs` and `rerunNs` measure opening a new
  session and running it once in the same process with the same grant.

One local sample per core consumer, SDK 0.1.0-dev.9, all times in ms.

| Target | Init | Load | First call | First result | Warm median | Reload | Rerun |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| iOS 27.2 arm64 simulator | 0.089 | 11.076 | 0.421 | 11.652 | 0.031 | 2.967 | 0.059 |
| Android 35 arm64 emulator, 16 KiB | 0.681 | 6.301 | 0.259 | 7.296 | 0.006 | 2.092 | 0.018 |

The clocks exclude process launch, asset staging and UI work. SDK calls
include bridge overhead. The OS file cache may already be warm. Use these
samples to check the instrumentation only. Platform comparisons, app launch
latency and device performance require separate controlled measurements.

### Diagnostics overhead

The same standalone commands run a paired CPU ReLU check after startup.
Two fresh sessions share the one-slot host. One uses SDK defaults and must
reject diagnostics reads. The other opts into timing and must report exactly
416 successful calls. The native timing payload holds four saturating or
bounded 64-bit values (32 bytes) and keeps no per-run history.

Each session warms up for 32 calls. The consumer then measures 12 pairs of
32-call batches, alternating which session runs first. The host clock includes
SDK dispatch, output conversion and an exact result check on every call.
Session creation, warmup and reading diagnostics are outside these batches.
The startup JSON keeps the 12 batch durations per mode under `diagnostics`.
The shared checker reports nanoseconds per call.

- `off` and `on` are the median batch durations divided by 32.
- `pairedDelta` is the median of (on − off) / 32 computed within each pair.
- `deltaMAD` is the median absolute deviation of those paired differences.

One local smoke run using the core artifacts yielded the following values.
Both simulator checks were active on the same host.

| Target | Off | On | Paired delta | Delta MAD |
| --- | ---: | ---: | ---: | ---: |
| iOS arm64 simulator | 28,184 | 59,253 | +12,204 | 14,680 |
| Android arm64 emulator, 16 KiB | 8,609 | 8,701 | −141 | 1,343 |

Both deltas were smaller in magnitude than their MAD. Scheduling and JIT
noise can even reverse the sign. CI checks the record and correctness only.
This measures default call latency and the incremental cost of enabling
timing. Isolating any residual cost of the disabled branch would require a
separate build with that code removed.

### Device UI checks

Use clean simulators or dedicated test devices. The live tests download the
pinned public model and recognize a drawn stroke. After relaunch (iOS) or
activity recreation (Android), they select **Use sample 1** without drawing,
check the canvas state, run the same classifier again and remove the download.

For an offline accessibility check, run `testLargeTensorControls` on iOS
or `PlaygroundTest#adjustableInputs` on Android. The iOS test requests the
largest accessibility size. Repeat the Android test at 200% font size on
a dedicated emulator. Check with VoiceOver or TalkBack separately that
each slider announces its numeric value, changing X1 from −1 to 10 clears
the old result, and **Run on device** produces Y1 = 10. Automated UI tests
inspect accessibility properties and actions, not spoken feedback.

The photo test downloads MobileNetV2, checks for a cat label in the
top three on the bundled sample, then deletes the model. The speech test expects
“where is my brother now” on the bundled WAV. The story test checks the first six generated tokens.
The live story input test (`testStoryInputs` on iOS, `storyInputs` on
Android) installs all three models, checks both editable prompts against
the source results, verifies that both continuations add text and removes
the installations. Allow about 57 MB of downloads plus staging space.
The live spoken ticket test (`testSpokenTicket` on iOS, `spokenTicket`
on Android) checks the exact transcript in the editable field, waits for
explicit analysis and verifies a result before removing both models.
The bundled WAV tests the handoff. It has no expected routing category.
Check the system pickers separately
with a portrait photo, a WAV and an unsupported recording. Use English device
settings. The external weights test downloads a pinned
[MNIST graph and sidecar](https://huggingface.co/wenyun/cnn-mnist-digit-recognition/tree/70e94ef5c4153fc0490cb0d424c35c435b46a65c)
and checks the output shape after reopening the library. Verify the intended
tests ran without skips. A separate cold start in airplane mode checks that
the installed model really works without a connection.

After building the Apple XCFramework, run from the repository root with
`IOS_SIMULATOR_ID` set to the desired simulator UUID.

```sh
xcodebuild -project mobile/apple/Playground/Playground.xcodeproj \
  -scheme PlaygroundDeviceTests \
  -destination "platform=iOS Simulator,id=$IOS_SIMULATOR_ID" \
  -parallel-testing-enabled NO test
```

For offline checks, add
`-only-testing:PlaygroundUITests/PlaygroundUITests/testBundledGraph`,
`-only-testing:PlaygroundUITests/PlaygroundUITests/testLargeTensorControls`,
`-only-testing:PlaygroundUITests/PlaygroundUITests/testMediaInputs`,
`-only-testing:DriftTests/TensorEditorTests`,
`-only-testing:DriftTests/DriftTests/testInFlightPressure`,
`-only-testing:PlaygroundUITests/PlaygroundUITests/testMemoryWarning` and
`-only-testing:PlaygroundUITests/PlaygroundUITests/testStateLab`.
Each live test skips an existing installation to preserve the user's copy.

With an ARM64 Android device attached, run the following from the same SDK
and debug signing environment. Repeat on 4 KB and 16 KB devices. Run against
one test target at a time.

```sh
adb shell getconf PAGE_SIZE
mobile/android/build-aar.sh :connectedCoreDebugAndroidTest \
  :playground:connectedDebugAndroidTest \
  -Pandroid.testInstrumentationRunnerArguments.liveHub=true
```

Omit the liveHub property to skip the network tests. The app and UI runner must
be signed with the same debug certificate. The library instrumented test checks
JNI status, tensor ownership and thread safety separately from Compose.

### Check a public download across process restarts

Use an empty, disposable Playground installation. The handwriting test
downloads the public MNIST pin and deletes its test installation. On iOS
select `PlaygroundUITests/PlaygroundUITests/testDigitsDownloadAndRelaunch`.
The test terminates and launches the app, opens Models and returns to Explore
for a second prediction. It leaves network conditions unchanged.

On Android, install the debug app and its instrumentation APK on an emulator.
Set `ANDROID_SERIAL` to that emulator. The first phase leaves a marker with
the installation ID in the app cache. Stop the app, enable airplane mode
and turn off Wi-Fi in the emulator. Verify there is no active default network
before the second phase. Restore the emulator's network after testing.

```sh
check_digits() {
  adb shell am instrument -w -e liveHub true -e digitPhase "$1" \
    -e class 'ai.nxrt.playground.PlaygroundTest#downloadAndRecognize' \
    ai.nxrt.playground.test/androidx.test.runner.AndroidJUnitRunner
}
check_digits install
adb shell am force-stop ai.nxrt.playground
# Disconnect the emulator here.
adb shell dumpsys connectivity | grep 'Active default network'
check_digits reopen
```

Check for `OK (1 test)` in both runs. Reopen checks the exact installation,
the Models entry, prediction 1 from the sample stroke and an empty library
after confirmed deletion.

Repeat the same procedure on an empty emulator for a two-file model.
Replace `digitPhase` with `storyPhase` and `downloadAndRecognize` with
`stories`. Reopen checks the installation ID, runs greedy completion,
switches to the seeded sampling interface and runs again before deletion.
On iOS, `testStories` exercises both interfaces in one launch with the
network available.

### Reopen a local generation package after process termination

Playground keeps the installed package. Chat history, drafts and decoder
state are temporary. Reopening starts a fresh conversation. Applications
that require continuity must retain and resubmit their own history.

Use an empty simulator or emulator. The test installs the bundled chat
example, generates a reply, then leaves an unsent draft. After relaunch
it reopens the installation, checks that there is no previous turn and
the empty input cannot start generation, repeats the first turn, runs
raw completion and deletes the example. On iOS run
`PlaygroundUITests/PlaygroundUITests/testPackagedGeneration`. The test
terminates the app and waits for it to stop before launching it again.

On Android set `ANDROID_SERIAL` to a disposable emulator. For an offline
check, disconnect it as above before both phases and restore connectivity
afterward. The test marker contains only the test process ID and the
installation directory name. Reopen requires a different process and
the same installation.

```sh
check_generation() {
  adb shell am instrument -w -e generationPhase "$1" \
    -e class 'ai.nxrt.playground.PlaygroundTest#packagedGeneration' \
    ai.nxrt.playground.test/androidx.test.runner.AndroidJUnitRunner
}
check_generation install
adb shell am force-stop ai.nxrt.playground
check_generation reopen
```

Check that each phase reports `OK (1 test)` without skips. Running without
`generationPhase` retains the single-process chat and raw completion test.

### Check companion selection across Models and Explore

On a fresh installation, run iOS `testStoryCompanions` or Android
`PlaygroundTest#storyCompanions` with `-e liveHub true`. The tests install
the pinned TinyStories graph alone from a public link. They check that
the standalone entry has no story controls, then download the complete
selection from Explore, generate a story and choose the two-file entry
from Library. Removing it must leave the graph alone. The tests then remove
that graph too. Use `testStoryInputs` or `PlaygroundTest#storyInputs` to
exercise photo and transcript handoff to the complete selection.

### Streaming speech checks

For Cohere Transcribe 2 Nano, select `PlaygroundUITests/PlaygroundUITests/testCohereCaptions`
or Android `PlaygroundTest#cohereCaptions` with the same live Hub settings as Starling.
For Starling, select `PlaygroundUITests/PlaygroundUITests/testMultilingualCaptions`
or Android `PlaygroundTest#multilingualCaptions` with `liveHub=true` on an empty
Playground install. Allow about 340 MB for the download. Both tests check for
Chinese before the stream ends, English and Japanese in the completed transcript,
validate the [100 measured streaming steps](catalog/README.md#reading-the-live-caption-timings),
then restart, finish early and remove the install. They use paced PCM without
microphone access. See the [hardware checklist](catalog/README.md#continuous-multilingual-captions).

On iOS, add `-only-testing:PlaygroundUITests/PlaygroundUITests/testStreamSpeech`
to the simulator UI command above. It uses a Debug-only permission denial
and paced sample input. Check draft delivery, background cancellation,
early finish and the complete transcription. The offline
`DriftTests/RunMetricsTests` suite also checks 8, 16, 44.1 and 48 kHz
conversion, irregular input blocks and a slow consumer.

On Android, the opt-in `PlaygroundTest#streamSpeech` check with `liveHub=true` downloads
NeMo and sends the sample through the streaming path in paced blocks. It
checks partial output, pause, restart, early finish and the 2,040 ms final
transcript against the WAV recipe. To exercise denial on a disposable
emulator, suppress the permission prompt with recording access denied and
pass `-e microphoneDenied true` to the instrumentation runner. Neither
test requires live recording. Check physical microphone capture, interruption
and latency separately.

### iOS live camera checks

Run the simulator UI command above with
`-only-testing:PlaygroundUITests/PlaygroundUITests/testLiveCamera` on an
empty test library. The Debug simulator test downloads the pinned MobileNetV2
model, injects the bundled cat picture as rotated Core Image frames and
checks the top labels across repeated predictions, stop, restart and return
from the Home Screen. It checks denied access and a missing camera separately.
Only the simulator Debug build includes the injected inputs. On hardware,
verify the permission prompt, orientation in portrait and landscape, preview
and camera indicator after stopping. The simulator does not exercise an
AVFoundation sensor or establish sustained device performance.

### Android live camera checks

Use an empty disposable emulator started with `-camera-back emulated
-camera-front none`, the debug Playground and its test APK. The test
downloads MobileNetV2 and deletes its own installation. With the camera
permission granted to Playground, run this opt-in check against that
emulator only.

```sh
adb -s "$ANDROID_SERIAL" shell am instrument -w -r -e syntheticCamera granted \
  -e class ai.nxrt.playground.PlaygroundTest#liveCamera \
  ai.nxrt.playground.test/androidx.test.runner.AndroidJUnitRunner
```

Confirm status code 0 after multiple classified frames, stop, restart and
activity pause. Repeat with camera access denied and the permission prompt
suppressed, changing `granted` to `denied`. The photo picker must remain
enabled. Run the separate `vision` test with `liveHub=true` to check the
sample photo. The synthetic camera checks lifecycle and inference, not
physical sensor orientation or sustained device throughput.

### Test interruption during a live download

Use an empty disposable emulator or simulator with Playground already installed.
These opt-in checks contact Hugging Face for the pinned 27 MB NeMo model.
They interrupt the process after at least 1 MiB of payload has reached storage.
Run from the repository root.

- **Android** Install both current debug APKs (Playground and its test APK).
  Set `ANDROID_SERIAL` to the emulator, with Wi-Fi and cellular data initially on
  and airplane mode off. Run `mobile/android/check-recovery.sh`. The first
  instrumentation process intentionally dies. The next checks the pinned
  descriptor and the first source byte offset against the partial on disk.
  Progress is captured before the UI can coalesce updates.
  Look for `fullRestart=false` to confirm range reuse. A full HTTP 200 restarts
  safely. The script temporarily disables both connections, checks for no
  default network before and after a cold transcription, deletes the test
  model and re-enables both connections on exit.
- **iOS** Boot the simulator, set `IOS_SIMULATOR_ID` to its UUID and run
  `mobile/apple/check-recovery.py`. The host observes the partial file,
  terminates Playground via CoreSimulator, and checks that no installation
  was published. The script compares the saved pin with the catalog and
  checks the accepted offset against the retained length. HTTP 206 means
  range reuse. HTTP 200 means the server required a full restart. The UI
  test resumes the transfer, relaunches, transcribes the bundled audio and
  deletes the model. On this final launch the recovery build fails on any
  NXRTHub network request or swift-huggingface catalog search. The simulator
  retains network connectivity, so this checks those specific transports only.

Both checks require the transcript `where is my brother now` and verify
that deletion leaves no staged or installed model in the test library.
If a run fails, use Models to inspect the unfinished download or installed
test model before retrying.

## Read prepared model ports

Call `try await session.signature()` in Swift or `session.signature()` on
the Kotlin session thread. The returned `inputs` and `outputs` are ordered
copies that survive session close. Each contains a name, ONNX element type
(`dataType` in Swift, `dtype` in Kotlin, zero when unknown) and optional shape.

- Missing shape means unknown rank or a non-tensor. An empty shape means scalar.
- A nonnegative dimension is a concrete extent, including zero. Negative values
  mark symbols. Equal symbols within this session must receive the same extent.
  Resolve all symbols to concrete sizes before constructing a Tensor.
- Inspecting a prepared session requires loading the local model. It cannot
  certify that a given input will run, estimate peak memory or verify a device.

## Session diagnostics and load limits

Turn on local diagnostics when opening a session. Read a snapshot after a run
and before closing the session. The copy remains usable after close. Sessions
without diagnostics skip clock reads and allocate no timing history.

```swift
let session = try await Session.load(url, diagnostics: true, maxLoadBytes: 64 * 1024 * 1024)
do {
  _ = try await session.run(inputs, outputs: names)
  let stats = try await session.diagnostics()
  print(stats.device, stats.successfulRuns, stats.lastRunNanoseconds as Any)
} catch {
  await session.close()
  throw error
}
await session.close()
```

```kotlin
Session.open(path, diagnostics = true, maxLoadBytes = 64L * 1024 * 1024).use { session ->
    session.run(inputs, names)
    val stats = session.diagnostics()
    println(listOf(stats.device, stats.successfulRuns, stats.lastRunNanoseconds))
}
```

### Estimate activation storage for a concrete input

In Playground, select **Estimate activations · 1 run** in Models. This
runs the graph once in a fresh diagnostic session with your edited inputs
and placement. It shows the output, the estimated activation bytes and
process memory samples. The samples include other app allocations and can
miss transient peaks. The estimate and RSS measure different things. Do
not sum them. An unavailable estimate is distinct from a zero-byte plan.
This action has no timing export. **Measure** and **Compare** open new
sessions without requesting activation planning.

For a headless app, use a fresh diagnostic session. Before the first
`run` in the examples above, call `try await session.enableActivationMemoryPlan()`
in Swift or `session.enableActivationMemoryPlan()` in Kotlin. Both return
`false` for partitioned execution. The session can still run on the chosen
route and Playground still samples process RSS. After execution
read `stats.plannedActivationBytes`. In C use
`nxrt_enable_activation_memory_plan(session)` and read
`planned_activation_bytes` from `NxrtSessionDiagnostics`.

This opt-in lasts until close. It adds work to eligible top-level eager runs
of that session. Keep latency tests on a separate session. The planner uses
concrete shapes and observed view aliases to estimate activation storage
under buffer reuse. Actual allocations may differ. Weights, persistent
state, device workspace and process overhead need separate accounting.

A missing value (negative in C) means no complete estimate. The C API
returns `NXRT_NOT_IMPLEMENTED` for partitioned execution because regions
have independent lifetimes.
Replay can retain an earlier estimate. To compare shapes, use a fresh
session for each. Playground timing comparisons leave planning off.

### Load limits and timing comparisons

A positive `maxLoadBytes` tightens the existing source, expanded protobuf and
inline payload limits independently. The Models tensor runner uses the current
model limit up to the native 2 GiB graph ceiling. The 64 MiB text parser cap
still applies. The same graph limit applies to CPU comparisons. This does
not cap mapped external weights, device allocations, execution workspace or
process memory. Managed text generation uses its own engine limits. An
omitted SDK limit preserves the loader defaults.

In **Models**, choose **Measure 5 runs** or **Measure 51 runs** for a fresh
session with one set of inputs. Load and first execution are shown separately.
The remaining 4 or 50 invocations form the warm series. Warm means the
session has executed once. Caches may still be filling and the device may
still be heating up. The longer comparison is bounded by run count and
cannot establish thermally sustained performance. Only the last
output is previewed. Stateful or random operations can change between runs.
The load measurement covers native session construction. Each execution
measurement covers synchronous native inference, excluding host input
preparation, app bridge copies, display, and snapshot queries. Successful
calls alone contribute to run timings. Cache counters cover the lifetime of
the executor, including work done before a failed call. A missing activation
plan remains unavailable. The session device and mixed/fallback indicators
do not establish per-operator accelerator coverage.

**Compare 5 runs with CPU** measures the selected placement first, closes
the session and runs the same input tensors through a fresh CPU-only session.
Each session has a first call and four warm samples. Check the selected route
for CPU fallback. With automatic placement both sessions may use CPU.
The CPU session runs second and can benefit from warm file caches or encounter
different thermal conditions. Repeat on the target hardware before choosing a
provider. A comparison retains the final selected outputs (up to 16 MiB)
while running the reference. This limit is checked after materialization.

Only the fifth outputs are compared. All names, types and shapes must match.
Finite Float32 values must satisfy
`abs(candidate - cpu) <= 1e-5 + 1e-4 * abs(cpu)`. Other types use exact byte
equality. Random operations, state and precision differences can affect
agreement. Matching the CPU does not validate model quality or earlier steps.

Cancel or background the Models screen to stop submitting further passes.
Already running native work may finish before teardown. Partial comparisons
are discarded. Normal **Run locally** performs one run without timing.
**Share diagnostics** opens the system share sheet with a versioned
`nxrt.mobile.run.v7` JSON report. It contains platform, OS and runtime version,
requested placement, all native durations in order (`samplesNanoseconds`)
and session counters. Comparisons include `cpuReference` with CPU load time,
ordered durations, warm statistics, selected output byte count and `agrees`.
The top-level measurements, memory and thermal samples cover only the selected
session. CPU reference outputs and individual errors are never exported.
The `warm` summary includes `count`, `medianNanoseconds` and
`populationStdDevNanoseconds` (SD with denominator N). Only the long series
reports `p95Nanoseconds` using nearest rank, the 48th fastest of 50.
Each session records the native call limit, power saver and OS thermal
category before loading and after the last run. A comparison includes
`cpuReference.before` and `cpuReference.after` as well as the selected
session's `before` and `after`. The `conditionCheck` field summarizes
these checkpoints. A change in call limit (`grantChanged`) takes precedence
over `powerChanged`, missing thermal data (`incomplete`) and `thermalChanged`.
Repeat the measurement under stable conditions before comparing timings.
Even `matched` cannot rule out intermediate throttling. Output agreement
is evaluated independently. The report omits paths, repository and graph
names, input values, outputs and credentials. No upload happens automatically.

The summary and export include the process page size (`pageSizeBytes`, when
available) and an `environment` hint. iOS distinguishes `simulator` and
`deviceBuild` at compile time. Android flags known emulator hardware or
product names as `emulator`, otherwise `unknown`. Raw build properties are
never exported. Neither a device build nor a 16 KiB page size proves a run
on a physical phone. Record the test device separately for hardware claims.

The report's `memory` object samples app process RSS at `beforeLoad`,
`afterLoad` and `afterRuns` (one entry per run with outputs still live). Each
checkpoint omits unavailable counters. `residentBytes` measures current RSS
and `lifetimePeakResidentBytes` includes earlier work in this process. iOS
reads Mach task info, including the separate `physicalFootprintBytes` charge,
and Android reads VmRSS and VmHWM from /proc/self/status.
The largest post-run sample can miss temporary allocations. These values
cannot isolate model memory or determine GPU use. Sampling happens outside
native timings and may affect subsequent runs. Normal runs skip sampling.

### Local comparison history

Repeat **Compare 5 runs with CPU** under the same conditions to see the previous
final-output comparison alongside the current run. Playground keeps one 32-byte
record in the app cache, only for the three pinned zero-input replay recipes below,
with CPU execution and matching host samples. Another eligible comparison replaces
it. Edited inputs, attachments, missing thermal data and accelerator runs skip
history. The result stays out of shared diagnostics. A match never grants
admission, skips execution or upgrades a model to Verified.

Swift and Kotlin hosts can use `ValidationScope` independently of Playground.

1. Start from a fresh session preparation report. Supply immutable identities for
   the complete artifact set, adapters, workflow, concrete workload (inputs,
   shapes, context and outputs), precision, runtime build, hardware, OS build,
   driver, provider options, budget and comparison procedure. Explicitly identify
   inapplicable fields such as no adapters. Skip history for unknown identities.
   The scope includes runtime version, requested policy and ordered placement
   regions. Fallback, mixed and incomplete plans are ineligible.
2. Call `previous` with private cached bytes. Changes to any field, corruption
   and missing records are cache misses. These bytes cannot authenticate a report.
3. After completing the check, call `record` with its outcome and that run's
   diagnostics. Atomically replace the local record on success. The host owns
   validation and must pair the correct session, outputs and reference.

### Standalone Lab replay

In Models choose **Add bundled .nxrtpackage**, inspect it, keep the default
input, select Automatic or CPU only and choose **Compare 5 runs with CPU**.
When the summary shows **Replay · external-zero-v1**, use **Share diagnostics**
and save the JSON locally. After staging the SDK artifacts as described above,
run either standalone check from the repository root with an absolute report path.

```bash
NXRT_REPLAY_REPORT="$PWD/report.json" mobile/apple/check-ios.sh --simulator
NXRT_REPLAY_REPORT="$PWD/report.json" ANDROID_SERIAL=emulator-5554 mobile/android/check-maven.sh
```

The checks default to the minimal configuration in `mobile/native/replay.json`.
`mobile/replay.py` accepts up to 64 KiB and passes only the requested policy,
`replay.maxLoadBytes` and a single call limit to the clean core consumer.
Both apps omit the recipe if the grant changes. The runner requires all
four call limits to agree and rejects older reports missing this evidence.
The recipe pins the package by SHA-256, feeds Float32 X=[0] and fetches Y.
Each session runs five times with native diagnostics. The first sample is
excluded from the warm median. The candidate closes before the required CPU
reference opens. Both runners check Y=[2] on every run and print the route
and native nanoseconds. Check the reported providers when comparing devices.
Automatic placement, thermal conditions, SDK builds and latency can differ.

To replay a downloaded model, open the default Hub file in **Models**,
install it, inspect it and use the same comparison with unedited inputs.
For **Replay · mnist-zero-v1**, provide a separate local copy of
[MNIST-12](https://huggingface.co/onnxmodelzoo/mnist-12/blob/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5/mnist-12.onnx)
alongside the exported report. The check never downloads models.

```bash
export NXRT_REPLAY_REPORT="$PWD/report.json" NXRT_REPLAY_MNIST="$PWD/mnist-12.onnx"
mobile/apple/check-ios.sh --simulator
ANDROID_SERIAL=emulator-5554 mobile/android/check-maven.sh
```

The host stages only the 26,143-byte file matching the [catalog pin](catalog/mnist.json).
The runners feed Float32 zeros to `Input3` with shape [1, 1, 28, 28] and
check all ten `Plus214_Output_0` scores on every run against independent
ONNX Runtime 1.32.0 CPU output (absolute tolerance 1e-5). Android stages
downloaded fixtures only in a temporary core APK after the standard package
size and startup checks.

For a larger comparison, choose **Download MobileNetV2**, **Inspect model**
and **Compare 5 runs with CPU** with default inputs. Leave the symbolic batch
at one and do not attach a photo. Save the diagnostics showing
**Replay · mobilenet-zero-v1**. Supply a local copy of the
[pinned model](https://huggingface.co/onnxmodelzoo/mobilenetv2-12/blob/23a2a25eaaa6fcd61865414c8a1acf13dda66b7a/mobilenetv2-12.onnx).

```bash
export NXRT_REPLAY_REPORT="$PWD/report.json" NXRT_REPLAY_MOBILENET="$PWD/mobilenetv2-12.onnx"
mobile/apple/check-ios.sh --simulator
ANDROID_SERIAL=emulator-5554 mobile/android/check-maven.sh
```

Both Playgrounds and the staging script use [the same catalog](catalog/replay_cases.json).
Only the recipe ID and load limit go in the replay field. A report cannot
choose a path, tensor, tolerance or expected value. Each standalone runner
checks all 1,000 logits for Float32 zeros of shape [1, 3, 224, 224] on
every call, including sustained windows. The absolute tolerance is 1e-4.
The temporary core replay APK includes about 14 MB of extra assets before compression.
To reproduce the [reference vector](native/replay_outputs.json) independently
with NumPy and the ONNX Python package, run the following from the repo root.

```python
import hashlib, json, os
from pathlib import Path

import numpy as np
from onnx.reference import ReferenceEvaluator

model = Path(os.environ["NXRT_REPLAY_MOBILENET"]).read_bytes()
pin = json.loads(Path("mobile/catalog/mobilenet.json").read_text())
assert hashlib.sha256(model).hexdigest() == pin["sha256"]
scores, = ReferenceEvaluator(model).run(None, {"input": np.zeros((1, 3, 224, 224), np.float32)})
expected = json.loads(Path("mobile/native/replay_outputs.json").read_text())["mobilenet-zero-v1"]
np.testing.assert_allclose(scores[0], expected, atol=1e-4, rtol=0)
```

Reports for edited inputs, media or other models omit the recipe. Unsupported
configurations fail before the build. No report content supplies a model path,
download URL, input bytes or executable code.

### Sustained Lab runs

Set `NXRT_SUSTAIN_WINDOW_SECONDS` locally to run ten consecutive windows
after a [standalone Lab replay](#standalone-lab-replay). The default is 0
(disabled). Acceptable window lengths are 1 through 30 whole seconds. A
shared report cannot enable the extra work. For example, run a minute with
the bundled package, or set the report and corresponding local model variable above.

```bash
NXRT_SUSTAIN_WINDOW_SECONDS=6 mobile/apple/check-ios.sh --simulator
NXRT_SUSTAIN_WINDOW_SECONDS=6 ANDROID_SERIAL=emulator-5554 mobile/android/check-maven.sh
```

Use the same input, model revision, device and power conditions for repeats.
The core consumer opens a third session with the requested candidate policy
after closing the candidate and CPU reference sessions. It validates five
warmup calls, then checks the shape and every output value on each timed call
against the same fixed oracle. A mismatch fails the check. Each window finishes
its last call before sampling the host. No per-call list grows with duration.

The local `nxrtSustained` line contains a `nxrt.sustained.v1` JSON record.

- `checked / (elapsedNs / 1e9)` gives checked calls per second. This wall
  time includes SDK overhead, diagnostics and output validation.
- `meanNs` and `stdDevNs` report native inference time and population
  standard deviation within each window. They exclude the bridge and validation.
- `before` and each `after` sample show power saving, platform thermal status
  and process RSS in bytes when available. Missing RSS or unavailable thermal
  status means unknown. Short transients can fall between samples. A critical
  sample prevents the next window from starting. Fewer than ten windows fails
  the host check, with the partial record retained in the command output.
- Record the device model and SDK build separately when sharing results.
  Android environment detection is a hint. A change in throughput alone does
  not establish throttling. Simulator runs exercise correctness and reporting
  only. The iOS script links an unsigned device slice and executes on Simulator.

### Text generation timing

TinyStories and packaged generation show a local summary after a successful
request. The clock starts before opening local artifacts and includes
verification, loading and prompt processing. TTFT ends when the first token
event reaches the app, including an empty text delta. First text ends on the
first nonempty delta (first change to the decoded prompt for TinyStories).
Neither measures screen refresh. The example package produces two events,
one for `reply` and one empty EOS, followed by a separate finish notification.

After-first throughput is (event count − 1) / (last arrival − first arrival).
It includes EOS when emitted, excludes the finish notification and is
unavailable without a positive interval. Token gaps use the median and,
from 20 intervals, nearest-rank p95. These are app observations including
decoding and scheduling. For named workflow generation interfaces, TinyStories,
raw prompts and chat use the same SDK token events. **Prefill run** divides
the first event’s consumed rows by the time Rust spent running that tensor
program. **Logical feedback** shows the final consumed rows and the sum of
the logical sizes of the feedback tensors. It excludes logits, workspace
and allocation overhead. An explicit decoder stream without these fields
only reports arrival metrics.

Timing retains at most 32 or 128 timestamps respectively, with no text or
IDs. Editing the prompt or backgrounding clears the summary. The tensor
diagnostics export does not include these results.

## Install one local model

Use this path for a self-contained file selected by the user or shipped with
the app. Choose the storage name from a trusted format. The source display
name can contain arbitrary text and is used only for the library title.
For example, given a selected binary ONNX file and a private library directory,
install it once and persist the returned root.

Swift with `NXRTModelSource`

```swift
let root = try await ModelStore.shared.installLocal(
  LocalFileSource(url), in: directory, as: "local.onnx",
  policy: StagingPolicy(maxBytes: limit, availableBytes: free))
try await ModelStore.shared.withLease(root) {
  let file = try ModelStore.localFile(in: root)
  // Inspect or run file here, then close native readers before returning.
}
```

Kotlin on an I/O worker

```kotlin
val source = LocalFileSource(displayName) { requireNotNull(resolver.openInputStream(uri)) }
val job = currentCoroutineContext()
val root = ModelStore.installLocal(source, directory, "local.onnx", StagingPolicy(limit, free)) {
    job.ensureActive()
}
ModelStore.withLease(root) {
    val file = ModelStore.localFile(root)
    // Inspect or run file here, then close native readers before returning.
}
```

Use `local.nxrtpackage` for a package. The store also accepts bundled
`.onnx.textproto` fixtures. A local installation contains one nonempty
regular model file and an optional display title. Opening fails if the
payload is missing, ambiguous or a symbolic link. The store enforces the
transfer budget and library quota. Inspect the contents before running.
Use a pinned selection for Hub downloads and companion files.

## Install and reopen a pinned selection

After the user approves a pinned snapshot and a byte budget, pass its
`HubSelection` to the optional Hub SDK. Use an app-private library directory.
Keep the returned installation directory identifier so you can reconstruct
`root` relative to that library on the next launch. The SDK stores the pins
in `hub.json`. No Hub credentials or network access are needed to reopen it.

Swift with NXRTHub

```swift
let installer = HubInstaller(directory: library)
let root = try await installer.install(selection, budget: cap)

// Also works on a later launch with the restored root.
try await HubSelection.withInstalled(in: root, maxBytes: cap) { files in
    try await runModel(files[0])
}
```

Kotlin with a Hub variant, on an I/O dispatcher

```kotlin
val installer = HubInstaller(library)
val root = installer.install(selection, budget = cap)

HubSelection.withInstalled(root, cap) { files ->
    runModel(files.first())
}
```

To rediscover an installation from trusted pins, use
`try await selection.findInstallation(in: library)` or
`selection.findInstallation(library)` on a Kotlin I/O worker. Discovery,
resuming transfers and joining an active download compare ordered pins by
immutable URL, byte count and digest. JSON formatting can differ. Discovery
reads declarations only and skips unrelated or unreadable records. Verify
the payload under a lease before inference. Use a separate private directory
for each account.

For a library index, compare `selection.identities` with the expected
ordered list of `HubArtifact.identity` values. They carry no access token
or HTTP client. Comparing just the first URL could route a graph without its
tokenizer to a text interface. Identity equality tells you which files were
selected. It does not detect changed or missing bytes after installation.
Use `withInstalled` for verification and execution. The callback receives
paths only after all pinned files pass their size and digest checks. If a
companion is missing or corrupt, the error identifies its repository path
(for example, `assets/tokenizer.json`). Offer a separate reinstall action.
Keep any working revision until the replacement passes verification.
Opening a selection never starts a repair download.

Here `runModel` is application code that opens the entrypoint and finishes all
inference before returning. The lease covers verification of every file and
the entire callback. Close sessions and mapped files inside it. Use ModelStore
for deletion so physical removal waits for readers. A retired installation
disappears from the listing immediately and stays charged until its last
lease and reservation end. Swift uses the parent volume’s case rules for
installation UUIDs, including reservations made before files exist.
The descriptor must stay
in trusted storage because it determines which hashes to accept.

The default installation budget is 64 MiB. Larger selections require an
explicit budget up to 4 GiB, subject to the library quota and the 2 GiB
binary ONNX limit. Matching requests in one process share a transfer.
Cancelling the last subscriber pauses it. Use `list()` to find unfinished
items, recheck consent and budget, then install the saved selection again or
call `discard`. The SDK rechecks the ordered file identities before deleting
a pending download. If the same entrypoint now has a different selection,
or the journal changed between readable and unreadable, refresh the list
and let the user review the current item. Cleanup removes links inside
the staging directory without following them into installed models.
Unreadable journals from older Playground builds may need to be discarded
and downloaded again. Installed descriptors are unchanged.

A custom source factory can supply an authenticated transport, a cache adapter
or a LocalFileSource. It must stage a regular file directly in the supplied
directory. The installer verifies all pins and rejects unexpected files before
publishing the directory atomically. Scope private downloads by account.

## Inspect an installation before downloading

Before picking a file, call Swift
`HubStorageCandidate.rankModels(files, modelLimit: cap, availableBytes: free, library: budget)`
or Kotlin `HubStorageCandidate.rankModels(files, cap, free, budget)` on a single
snapshot. Both use the same filename rules as local import. The SDK recognizes
`.onnx` and `.nxrtpackage` case-insensitively and applies the binary graph
size limit. A filename alone cannot establish compatibility. Inspect the model
before execution. For companion files, use `rank` and `snapshot.select`
with an explicit size limit. Selecting a model resolves metadata only.
Installation still enforces the current host budget.

Playground ranks matching files before limiting the list. Estimated
fits come first, followed by unknown budgets, known shortfalls and unavailable
files. Smaller files come first within each group and ties keep listing order.

Compare the peak transfer plus verified copy against free disk and one retained
copy against both the per-model cap and remaining library quota. A missing
library budget means unknown, while a measured budget without a limit means
unlimited. Refresh after changes to free space or reservations. The estimate
does not reserve space or account for partial downloads or cache hits.

For a freshly resolved pin, use Swift `try pin.inspectInstall(availableBytes: budget)`
or Kotlin `pin.inspectInstall(budget)`. The host supplies a current disk grant
in bytes. Omitting it leaves the shortfall unknown. This operation makes no
network or file requests. Both SDKs expose the same Rust report. The transfer
rechecks space after locking its partial file.

To include library quota and the per-model limit, pass a `HubArtifact` or
`HubSelection` to the same estimate used by the Models confirmation screen.

```swift
let estimate = HubStorageEstimate(selection, modelLimit: cap, availableBytes: free, library: budget)
print(estimate.explanation)
```

```kotlin
val estimate = HubStorageEstimate(selection, cap, free, budget)
println(estimate.explanation)
```

For a fresh sequential install, peak payload is the largest sum of all
files retained through the current file plus its temporary transfer.
A 9 MiB graph followed by a 3 MiB companion needs 18 MiB at peak. Reversing
the order needs 21 MiB. Both reserve 12 MiB of quota. Equal content is
counted per selected path for this conservative estimate. An unrepresentable
peak or missing budget remains unknown.

Models refreshes the budget on foreground entry and after operations such
as quota changes. Unfinished downloads show the fresh estimate as a reference.
Resume checks verified files and partial transfers at execution time, so
a fresh-install shortfall alone does not disable retry.

For example, MNIST requires 26,143 download bytes and 26,143 retained bytes.
A fresh installation needs at least 52,286 bytes while the transfer and verified
copy coexist on one volume. Allow extra space for the descriptor, filesystem
allocation and concurrent writers. Recheck before starting the transfer. Models
refuses known shortfalls and lets the user retry after freeing space. A missing
budget is advisory. All writes can still fail.

This check says nothing about model memory, external assets or kernel coverage.
Only the Playground host reads available space. On Apple platforms see the
[required reason for checking space before a write](https://developer.apple.com/documentation/bundleresources/app-privacy-configuration/nsprivacyaccessedapitypes/nsprivacyaccessedapitype).
The host keeps this value local and excludes it from shared measurements.

## Preview a remote package

Select a pinned Hugging Face `.nxrtpackage` and tap **Preview package**.
This is a separate network request. It works even for packages above the
Playground installation limit. The app requests the final 256 KiB at most
(the whole file when smaller). It requires a matching uncompressed HTTP
206 response and never retries with an unrestricted GET. The transport may
receive extra bytes before cancelling a noncompliant response.

The Hub SDK fetches the suffix. The Workflow SDK reads its directory
using the same Rust ZIP index checks as local admission.

```swift
let tail = try await pin.previewTail()
let hints = try PackagePreview(tail: tail, totalBytes: pin.bytes)
```

```kotlin
// Run network I/O on a worker thread.
val hints = PackagePreview.fromTail(pin.previewTail(), pin.bytes)
```

Missing ranges or a directory larger than the window leave compatibility
unknown. File counts, declared uncompressed bytes, a graph manifest and root
metadata filenames are unverified hints. They cannot establish a valid default
workflow, memory fit or device support. Preview bytes never enter the install
cache. Install separately to verify the pinned length and SHA-256.

## Inspect a local package

**Inspect model** checks two independent entry points. A standalone graph can
run without a managed workflow. A managed workflow can reference multiple
components without a standalone default graph. Tap the text workflow status
for details, including a missing default graph or invalid metadata.

- Use `Session.inspect` to read the default graph declarations.
- Playground uses one bounded `Model.withInspected` call for workflow discovery.
  It displays text controls only for named v3 views in the returned
  `workflowReport.generationChoices`. If inspection fails or all views are
  rejected, inspect the details. A package with only a managed default decoder
  has no named text control in Playground.
- For an explicit default decoder check outside Playground, call `try await Model.checkTextGeneration(url)`
  in Swift or `Model.checkTextGeneration(file)` from a Kotlin coroutine.
  For v3, this checks the default program's generation interfaces, graph
  signatures, tokenizer and declared chat template. The check may map weights
  but creates no sessions. Managed workflows check their generation contract.
  Load the verified package separately to prepare kernels and check device limits.

## Inspect a local ONNX model

In Swift use `let source = try await Session.inspect(url, maxLoadBytes: 67108864)`.
On a Kotlin worker thread use `val source = Session.inspect(path, 67108864L)`.
The C equivalents are `nxrt_inspect_model`, `nxrt_declared_port` and
`nxrt_release_declarations`. Keep the source immutable during inspection.

Read `source.irVersion`, `source.defaultOpset` and `source.signature.inputs`.
The source signature includes inputs with initializers. A missing shape means
unknown rank or a non-dense port. An empty shape denotes a scalar. Repeated
negative extents refer to the same symbolic size within this inspection.
IDs can change across inspections and session creation.

Inspection admits the full source against loader limits and skips binary tensor
payloads when decoding declarations. It never opens external weights.
`source.externalInitializerTensors` counts root dense and sparse initializer
tensors stored externally. For a standalone Hub graph, use **Check Hub
weights** to discover sidecars, including tensors inside nested graphs and
attributes that this count omits. For a packaged graph the selected members
are verified when the session opens them.
Only an actual session can report the prepared signature. Always bind against
that signature before execution. For automatic inputs, use
`source.usingDefaults(preparedSignature)` on the same immutable file to omit
inputs that already have initializers. Inspection alone does not establish operator
support, memory fit or output correctness.

### Estimate dense input and output sizes

Call `tensorPayload` on the inspected or prepared signature. For example, if
the current signature uses `-1` for batch and `-2` for sequence length, compare
candidate lengths before allocating input tensors.

```swift
for length: Int64 in [128, 2048] {
  let estimate = try source.signature.tensorPayload(sizes: [-1: 1, -2: length])
  print(length, estimate.inputBytes as Any, estimate.outputBytes as Any)
}
```

```kotlin
import ai.nxrt.tensorPayload

for (length in listOf(128L, 2048L)) {
    val estimate = source.signature.tensorPayload(mapOf(-1L to 1L, -2L to length))
    println("$length ${estimate.inputBytes} ${estimate.outputBytes}")
}
```

Each estimate counts one logical dense payload per port, rounding each packed
tensor to whole bytes. A scalar has one element. A zero axis makes the element
count zero. Source inputs with defaults are omitted unless `includeInitializers`
is true. An unknown rank, unresolved nonzero shape, variable-width element
type or arithmetic overflow leaves the corresponding byte total unavailable.
Inspect `inputs` and `outputs` for per-port sizes and reasons. Provide bindings
from the same signature. The SDK rejects unknown IDs and negative sizes.

Playground updates these numbers from the current editor sizes (initially 1
for each input symbol). It checks its one-million-input-element limit before
running. Placement inspection remains available for oversized requests.
Weights, intermediate activations, state growth, allocator alignment, copies,
and shared backing are outside the estimate. A small payload establishes
neither operator compatibility nor peak memory fit.

### Compare context lengths

For a graph with explicit KV feeds, select the inputs named by its contract.
In [the attention fixture](native/tests/attention.onnx.textproto), `pk` and
`pv` share one dynamic past-length dimension at axis 2. Inspect first, then
compare lengths without allocating a cache or loading an execution provider.

```swift
let signature = try await Session.inspect(url).signature
if let shape = signature.inputs.first(where: { $0.name == "pk" })?.shape,
   shape.count == 4, shape[2] < 0 {
  let change = try signature.inputPayloadChange(
    names: ["pk", "pv"], from: [shape[2]: 0], to: [shape[2]: 131072])
  print(change.deltaBytes as Any) // 2097152
}
```

```kotlin
import ai.nxrt.inputPayloadChange

val signature = Session.inspect(file.absolutePath).signature
val shape = checkNotNull(signature.inputs.single { it.name == "pk" }.shape)
require(shape.size == 4 && shape[2] < 0)
val change = signature.inputPayloadChange(
    setOf("pk", "pv"), mapOf(shape[2] to 0L), mapOf(shape[2] to 131072L))
println(change.deltaBytes) // 2097152
```

Supply only symbols of the selected inputs. Explicitly selected initializer
inputs count too. Inspect `before.inputs` and `after.inputs` for unknowns.
A decrease gives a negative delta. If either total is unknown, the delta
is unavailable. The SDK makes no assumptions about axis order, layer count,
weight precision or the physical layout of opaque state.

Both Playgrounds look up the [TinyStories generation interface](catalog/workflows/tiny/inference_metadata.json)
through `model.generationChoices`. Choose `generate` for greedy completion
or `sample` for seeded sampling. Both choices use the same program.
The SDK reports 95 context rows for `generate`. Reserving up to 32 new
tokens leaves 64 prompt tokens because the decoder never consumes the last
sampled token. When the app reopens the model, `prepareGeneration` checks
the choice against the current report and binds the owning program.

After generation, Rust reports the logical feedback payload. This excludes
logits, workspace and overlapping old and new buffers.

## Choose execution placement

The current mobile builds include Native CPU. The device names in the SDK
express requests. They do not imply a linked provider or compatible hardware.
The **Models** tab lets you compare automatic selection, CPU-only execution
and preferred or required Core ML (iOS) or QNN (Android). These accelerator
requests currently demonstrate fallback or refusal. An Android build with
[the optional Drift libraries](android/README.md#bundle-opengl-es-explicitly)
also offers exclusive OpenGL ES execution with Host I/O. On iOS the
[optional Drift frameworks](apple/README.md#bundle-metal-explicitly) offer
exclusive Metal execution with Host I/O. Automatic selection never loads
either plugin.

Use **Inspect model** for source declarations, then **Check placement** to
load the selected graph, resolve its dependencies and prepare a session
without creating feeds or invoking inference. This can compile kernels and
allocate memory. Keep external weights installed. A strict placement failure
surfaces the native error. A preferred device falling back to CPU reports
**Partial** with the local reason. The report remains useful when the
Playground input editor cannot construct a tensor for a particular model.

Both SDKs expose the same `preparationReport()` used by Playground. The
snapshot includes the requested policy, runtime version, actual placement,
prepared signature and up to eight regions. Read `omittedRegions` to detect
truncation. `unresolvedInputs` lists ports with unknown type, rank or symbolic
dimensions. A fixed shape alone cannot prove a particular input is valid.
The snapshot survives close and describes only this session. Recheck after
changing the model, configuration or environment. **Run locally** opens a
new session and reports its own route. Successful preparation provides no
peak memory guarantee or output validation.

With diagnostics enabled, `report.loadNanoseconds` measures native session
construction, excluding the download and SDK setup. It is absent when timing
is disabled. **Check placement** enables timing and samples process RSS before
and after opening the session. Other app activity can affect either reading.
A mapped weight may first become resident during inference. These readings
cannot predict the peak, including temporary buffers and growing state. The
executor needs runtime shapes and alias information for activation planning.
A missing activation estimate is unknown, even for a fixed input shape.

```swift
let model = try await Session.load(url, diagnostics: true, placement: .prefer(.coreML))
let report = try await model.preparationReport()
print(report.summary)
let plan = report.placement
for index in 0..<Int(plan.regions ?? 1) {
  let region = try await model.executionRegion(at: index)
  print(region.provider, region.device, region.deviceIndex, region.sourceNodes as Any)
}
await model.close()
print(plan.device, plan.deviceIndex, plan.mixed)
```

```kotlin
Session.open(path, diagnostics = true, placement = PlacementPolicy.Prefer(ExecutionDevice.QNN)).use { model ->
    val report = model.preparationReport()
    println(report.summary)
    val plan = report.placement
    for (index in 0L until (plan.regions ?: 1L)) {
        val region = model.executionRegion(index)
        println("${region.provider} · ${region.device}:${region.deviceIndex} · ${region.sourceNodes}")
    }
    println("${plan.device}:${plan.deviceIndex}, mixed=${plan.mixed}")
}
```

Automatic uses the default built-in resolver. Prefer allows CPU work, including
when the requested provider is unavailable. Require rejects graph work assigned
to another device before returning the session. Host I/O staging is separate.
Neither policy retries a failed model load, compilation or run. No provider is
downloaded. Precision stays as authored.

The C API accepts canonical device names at ordinal zero in
`nxrt_set_session_device`. Use `nxrt_session_placement` even when diagnostics are
disabled. The device identifies the first region or the standalone executor.
Check `mixed` before assuming a single device. A missing region or transfer count
means the session did not publish a partition plan. Transfer counts describe
planned cross-provider edges, not measured copies. Keep `fallbackReason` local
as it can include provider paths. Only the fallback flag enters the share sheet.

Read individual assignments with `nxrt_session_region` and copy both names
before the next session operation. Swift and Kotlin copy them automatically.
A standalone executor has a provider at index zero and no source node count.
An explicit empty plan has no assignments. Partition sizes count nodes before
private provider rewrites. Provider ownership and the device used for planning
cannot establish which kernels ran inside a plugin. The Models tab shows up to
eight assignments in plan order. The diagnostics export omits provider names.

### Check Drift Attention execution

Run the three-step [FP32 causal Attention fixture](native/tests/attention.onnx.textproto)
alone in a fresh process. Drift samples the trace setting once. Leave tracing off
for performance measurements. Use a trusted build of the plugin and backend for
each platform. These commands run from the repository root with a booted simulator
or an explicitly selected Android emulator.

After [building the Metal frameworks](apple/README.md#bundle-metal-explicitly),
set `UDID` to the simulator identifier and run

```sh
set -o pipefail
xcodebuild -project mobile/apple/Playground/Playground.xcodeproj -scheme PlaygroundDeviceTests \
  -destination "platform=iOS Simulator,id=$UDID" -parallel-testing-enabled NO \
  NXRT_DRIFT_METAL=YES 'OTHER_SWIFT_FLAGS=$(inherited) -DNXRT_TRACE_DRIFT' \
  -only-testing:DriftTests/DriftTests/testMultiRowAttention test \
  | python3 mobile/check-drift-attention.py metal
```

After [bundling GLES](android/README.md#bundle-opengl-es-explicitly) install
the matching debug application and test APK on the same target. Use the
instrumentation option only for this isolated test. It temporarily redirects
native stderr to an unlinked file and returns the three counter lines.

```sh
set -o pipefail
adb -s "$ANDROID_SERIAL" shell am instrument -w -r -e nxrtTraceDrift true \
  -e class ai.nxrt.playground.DriftTest#multiRowAttentionReusesReturnedKeyAndValue \
  ai.nxrt.playground.test/androidx.test.runner.AndroidJUnitRunner \
  | python3 mobile/check-drift-attention.py opengl_es
```

Each provider feeds back its own K/V outputs. The checker requires CPU parity
(absolute tolerance 1e-5), a single strict Drift region and a successful
execution trace per round. Logical input and output each grow from 112 to
144 to 176 bytes at past lengths 3, 5 and 7.

- On Metal the graph counters cover staging, direct output and KV reuse. The
  backend reports submissions, graph nodes and repacking. For example, the
  simulator reported zero staged input bytes but repacked 112, 64 and 64
  bytes. The second and third rounds reused 80 and 112 bytes of KV.
- On GLES a specialized append can pad history and add a mask. At capacity
  128 its host executable received 2,632 bytes and produced 2,112 bytes in
  each round. These counts include the padding. The graph staging counters
  apply only when the whole graph path runs.

The counters describe specific software boundaries. Do not add them to infer
bus traffic or use simulator results to claim hardware acceleration. GPU
kernel names, actual device transfers and performance need a device capture.
