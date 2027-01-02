# Playground showcase

Under [Mobile #6381](https://github.com/justinchuby/nxrt/issues/6381) and
[Playground #6386](https://github.com/justinchuby/nxrt/issues/6386), the
question for each demo is what someone can do locally after one download.
Use the [working examples](README.md#try-playground) today. Only expose a
new example after both apps can actually run its pinned model.

## Mobile reference workloads

Track these [acceptance criteria](https://github.com/justinchuby/nxrt/issues/6386)
separately from the installed demos. Both apps should use the same packaged
programs. Capture, permissions, playback and rendering belong to the apps.

- **Grounded chat and voice conversation.** Use [LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B)
  as a reference. Rust exposes the [native audio path](../docs/genai/BARE_GGUF_IMPORT.md#realtime-audio-companion)
  through `VoiceSession` with explicit turn commits and interruption. Native
  mobile bindings and playback validation remain open. Test image grounding
  independently with a follow-up turn and a changed image.
  Both Playgrounds support [single-photo chat](README.md#chat-with-a-photo)
  on V3 generation packages declaring an RGB input. The synthetic UI test
  checks attachment, follow-up and reset. The [trained SmolVLM check](native/tests/smolvlm/README.md)
  changes the pixels while holding both prompts fixed, then asks about a real
  photo. This uses a local package built from pinned weights.
- **Semantic segmentation.** Render [class IDs](../specs/contracts/CATALOGUE.md#semantic-segmentation)
  over an oriented photo. The [SegFormer-B0 check](native/tests/segformer/README.md)
  compares class overlap and overlay alignment with an independent PyTorch
  run on a rotated ADE20K scene. Use small images to limit score-map memory.
- **Promptable segmentation.** Start with [SAM 3](https://huggingface.co/facebook/sam3)
  image prompts. Reuse the three prepared feature maps for point and box edits
  via the [tracker import paths](../crates/onnx-transformers-importer/README.md).
  Map taps through the actual display transform. Test a negative point, a box,
  cancellation, a changed photo and eviction under pressure. Keep concept
  prompts and [SAM 3.1 multi-object video tracking](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)
  as separate capability checks. Respect gated access and model terms.
- **Continuous ASL to English.** Both Playgrounds can run a
  [live video caption package](README.md#caption-live-video). The synthetic
  fixtures verify transport and subtitle display state. The
  [How2Sign tests](native/tests/how2sign/README.md) also compare trained
  visual features and greedy mBART IDs with PyTorch. On 12 real clips,
  reversing time left nine outputs unchanged. The model produced text for
  all frozen clips and a synthetic pattern without signing. Keep it out of
  live examples pending quality improvements. Preserve the face, hands and upper body in
  timestamped frames. Bound capture queues, separate draft subtitles from
  final translations and measure subtitle lag on signer-disjoint clips.
  Test pauses, mirrored input, dropped frames and no-sign intervals.

## What to show next

| Experience | Interaction and visible result | Acceptance beyond successful loading |
| --- | --- | --- |
| Decisions | Edit one support ticket. Route it to a team, estimate urgency and check whether it asks for a refund. | Compare distributions, expected score and yes probability with the reference. Change a detail and rerun. |
| Text to speech | MMS English already renders a short sentence. Next add selectable voices and play the first chunk while later chunks run. | Check input IDs and PCM against pinned fixtures. Check sample rate, clipping, interruption, headphone changes and replay. |
| Multimodal chat | Pick a photo, ask about an object, then ask about its color without attaching again. | Include a counterexample with the same class label and a different color. Reuse image features for follow-ups. Clear them when the image or conversation changes. |
| Music generation | Pick a seed, duration and musical description. Generate a short original instrumental loop locally. | Validate codec frame count, waveform duration and a deterministic short reference. Stop mid-generation and verify no further PCM is queued. |
| Text to image | Change a prompt while holding the seed fixed. Show denoising progress and the final picture. | Compare the initial latent, one scheduler step and decoded output with reference tolerances. Verify memory admission before loading the largest stage. |
| Segmentation | Highlight a subject, label regions or mark a selection with points and boxes. | Both editors reuse image features across prompt edits. Validate a trained promptable package on both platforms before showcasing its accuracy. |
| Speech recognition | Cohere Transcribe 2 Nano revises multilingual drafts until a pause. Starling streams with an encoder cache. NeMo transcribes short English clips. Review the final transcript as a MobileBERT ticket, then explicitly request analysis. | Keep interim transcripts separate from the final input. Test silence and cancellation as well as the sample. |

The current Kolam example generates unconditioned patterns. The photo-to-story
example sends a label to TinyStories. Neither exercises an image-conditioned
language decoder or a diffusion pipeline.

## Decision models

[MobileBERT](catalog/README.md#english-decisions) is available now for English
ticket routing and claim evaluation. The next model adds arbitrary criteria
and ordinal scores. Keep each model’s own encoding and score semantics.

### Tiny-Jev conversion plan

[Tiny-Jev](https://huggingface.co/lostargon/Tiny-Jev/tree/62449fb3272d68fb8c8fe8a33082566643a76d0b)
has a Qwen3 backbone and a scalar head. Its publisher provides safetensors and
[custom Python](https://huggingface.co/lostargon/Tiny-Jev/blob/62449fb3272d68fb8c8fe8a33082566643a76d0b/modeling_tiny_jev.py).
The [host importer](../crates/onnx-transformers-importer/README.md#decision-readout)
builds the Qwen3 backbone and scalar head in one graph. The CPU test uses
the published weights and a fixed token sequence. Mobile prompt encoding,
distribution and device qualification remain open. The graph accepts one
unpadded question per pass. Only option slots may be masked.
Convert the weights on a trusted build host. Ship a data-only
`.nxrtpackage` with the graph, tokenizer, ordered criteria, template,
temperature convention, licenses and reference cases. Never execute downloaded
Python on a phone. Test a smaller weight format against the original distribution
before promoting it. A matching winning label alone can hide calibration drift.

```text
ticket + question + ordered options
     ↓ tokenizer and per-option cue positions
input_ids, opt_positions, opt_mask
     ↓ one forward pass over the complete input
Qwen3 hidden states → gather → layer norm → scalar head
     ↓ apply temperature once → mask padding → softmax over valid options
probabilities → Choice | Score | Noul
```

- Preserve option order and the exact template. The reference indexes the last
  cue token immediately before each option marker. Compare IDs and positions
  before comparing logits. Reject an empty option set or a question whose
  fixed text exceeds the context. When necessary trim the state only, retaining
  the reference head and tail split. Never drop a criterion silently.
- **Choice** shows the highest probability and every alternative. **Score**
  computes the expected zero-based ordinal index. **Noul** evaluates the
  ordered pair no, yes and returns the second probability. Show uncertainty
  and let users decide whether to act. Never route a real ticket automatically.
- Start with one question. Add batched questions over one state and check that
  padding cannot win or alter the answer. Include a negated claim, reordered
  options and an overlong state. Measure peak memory and complete decision
  latency including tokenization. No token generation loop is required.

## Shared boundaries

```text
SwiftUI / Compose      input, previews, follow-ups, stop, playback
         ↓
Example or add-on      tokenizer, transforms, workflow, output interpretation
         ↓
SDK                    ModelSource → verified install → lease
                       admission → sessions and state → release
         ↓
Execution provider     local kernels and device storage
```

Keep task names out of the core runtime. Share a bounded PCM sink between
speech and music. Keep their tokenizers, synthesis and codecs independent.
For large multi-stage models, measure coexistence before keeping sessions
resident. Allow stage-by-stage loading and release when the device is tight.
The host owns cancellation and discards stale callbacks on backgrounding.
Report time to first playable audio or visible result, complete time, peak
memory, downloaded bytes and actual provider. Qualify physical devices
separately from simulators. A failed admission should identify the limiting
resource before asking for another download.
