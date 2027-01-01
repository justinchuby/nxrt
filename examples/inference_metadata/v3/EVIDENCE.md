# V3 program evidence

Snapshot for [#7007](https://github.com/justinchuby/nxrt/issues/7007) on 2026-12-31.
The first 63 entries come from the catalogue, followed by two contract
examples and three inference examples. Each row refers to one program.

Run `cargo test -p nxrt-metadata --test programs catalogue_structure_and_roundtrip -- --nocapture`
to reproduce the schema, scope, round trip and first dependency checks.
The Rust reader attempts resolution with no supplied graphs, protocols,
steps or drivers. The dependency column identifies the first requirement
in that environment. Additional dependencies may exist. A dash means
the corresponding stage has no verified result with supplied dependencies.
The catalogue omits weights and many illustrative graphs. Proposed opaque
artifacts need a graph proof before use.

For checked rows, resolution and execution use the matching graph from
[the Python catalogue tests](../../../crates/nxrt-python/tests/test_program_catalogue.py),
[the CTC test](../../../crates/nxrt-engine/src/transcription/program.rs),
[the ACE streaming test](../../../crates/nxrt-engine/tests/ace_music_v1_flash_e2e.rs),
[direct contract tests](../../../crates/nxrt-python/tests/test_program_contracts.py),
[engine examples](../../../crates/nxrt-engine/src/pipeline/workflow/program/tests.rs)
or [generation tests](../../../crates/nxrt-engine/src/pipeline/workflow/program/generation_tests.rs).
The [TinyStories test](../../../crates/nxrt-engine/src/pipeline/workflow/program/tests/generate.rs)
uses the [pinned mobile assets](../../../mobile/catalog/README.md#story-completion).
Place the verified graph and tokenizer in one directory as `model.onnx`
and `text.json`. Run `NXRT_TINY_STORIES=/path/to/assets cargo test -p nxrt-engine --lib tiny_stories_mobile_program -- --ignored`.
The catalogue test checks that the mobile JSON and YAML declare the same
program. The story test checks the expected opening and cache growth.
It does not compare all logits or the categorical trajectory.

For MNIST, MobileNet, Kolam and NeMo, set `NXRT_CATALOG_ROOT` as described
in the [mobile catalogue](../../../mobile/catalog/README.md#what-controls-execution)
and run `pytest crates/nxrt-python/tests/test_program_catalogue.py -k pinned_program`
with the Native extension installed. Each test verifies the pinned bytes,
packages the mobile JSON with its graph and compares the logical result
to a bare Native session on zero and seeded inputs (rtol and atol 1e-5).
This checks package binding and repeated calls. Both sides use the same CPU kernels.

With the same root, `-k pinned_rgb_pipeline` checks both invocations of
MobileNet RGB and U²-Net. The reference computes normalization and layout
in NumPy, then runs the bare CPU graph. Black and seeded dark images
distinguish fixed scaling from per-image peak scaling. The comparison covers
the complete public result. Six auxiliary segmentation outputs remain local.
Temporary Swift and Kotlin consumers on simulators also exercised center
cropping, 1,000 ranked labels and letterbox padding. Both returned class
111 on a uniform gray rectangle. The sampled mask values differed by
about 6e-8. Full cross-platform mask parity was not measured.

With the same root, run `pytest crates/nxrt-python/tests/test_program_catalogue.py -k stages`
to exercise the five standalone speech programs. Keep the original pinned
filenames in each stage directory, including Cohere external data. The test
checks each member's digest and copies it into a fresh package. It compares
all outputs against the corresponding bare CPU graph (rtol and atol 1e-5).
Starling advances 116 tensors independently on both paths over two blocks,
then tests prediction and joining with explicit histories. Cohere supplies
the encoder result to the decoder and feeds back 16 tensors after the prompt.
These synthetic inputs check tensor programs. PCM drain, segmentation, token
policy and transcription quality require separate evidence.

For the paired speech package, point `NXRT_COHERE` at a local snapshot
with the original paths from [the six pins](../../../mobile/catalog/cohere.json).
Run the same catalogue test with `-k paired`. It checks both tokenizers and
the two graphs with their external data before loading the two named entries.
The caller starts with empty decoder feedback for each clip. Feature lengths
80, 96 and 80 exercise a change of acoustic memory and replay of the first
input. Each prompt and continuation uses independent reference and program
histories. This checks explicit epoch boundaries at the program API.

For `test_pinned_text_program`, put the original graph and sidecar filenames
in `$NXRT_CATALOG_ROOT/mnli` and `$NXRT_CATALOG_ROOT/mms`. The test verifies
all four pins. Compare the three MNLI logits for each pair. Check both MMS
paths for finite, non-silent audio with the original graph. Its two random
draws affect duration and samples, so the pointwise comparison uses a copy
with explicit ONNX seeds on both random nodes.

The [paired speech test](../../../mobile/catalog/README.md#cohere-transcribe-2-nano)
interleaved two decoder cursors in Rust and verified independent replay.
Temporary iOS and Android simulator consumers used `prepareSpeech` on the
same package for English, Chinese and English again. The transcripts
matched Rust, including punctuation. The reported timing unit counts
were 18, 28 and 18. Individual sample ranges were not compared.

The [Starling package](../../../mobile/catalog/README.md#starling-with-streaming-encoder-cache)
uses the same three programs with explicit roles. Set `NXRT_TRANSDUCER`
to the staged directory and run the catalogue test with `-k transducer`.
The reference calls the feature and encoder graphs separately, while the
package accepts PCM. The prediction and join calls check all output values.
On the iOS and Android simulators, two packet sizes (1,600 and 4,093)
produced identical deltas per platform on the pinned Chinese, English
and Japanese recordings. Each run emitted 100 windows before finish
and three during drain. On the host, the Rust `transducer_packet_parity`
test also produced the same text at both packet sizes before and after
the v3 migration. This checks the hop and padding policy.

The [graph acceptance tests](../../../crates/nxrt-engine/src/application/speculation/acceptance_tests.rs)
load example 11 unchanged with synthetic graphs. A verifier accepts 8 for
prompt [7] and corrects the same draft to 6 for [3,5]. Compare raw program,
typed and dynamic SDK output bytes. This checks routing and consumption,
without establishing stochastic equivalence.

The [hybrid decoding test](../../../crates/nxrt-engine/src/application/speculation/tests.rs)
loads example 20 unchanged with two synthetic Native graphs. The proposal
graph returns three IDs. The verifier produces FP16 logits, appends IDs
to separate key and value histories and preserves the linear and
convolution inputs. Check all four successors after partial acceptance
and the next prediction after correction. A separate pair with renamed
programs compares full scores and history against token-by-token execution
for zero, partial and full acceptance. Neither test uses Qwen weights.

The [chained tests](../../../crates/nxrt-engine/src/application/speculation/chained_tests.rs)
load examples 22 and 24 unchanged with generated graphs. In 22 a five-entry
mapping produces target IDs 8, 4 and 5. Check both histories and the recycled
hidden tensor after rejection, correction and a new round. In 24 all four
shared reads contribute to each choice along with the projected context
and current token. Verify all six histories and the next scores across two
rounds. These are synthetic Native CPU executions. The shared weight files
are dependency fixtures. They do not exercise trained embeddings.

The [NeMo test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
runs `pcm_ctc_sample` with the [offline clip](../../../mobile/catalog/README.md#english-speech).
It checks the expected transcript, half a second of silence, and replay.
With the driver disabled it checks frame counts and replay of all score bytes.

Frontend arrays are checked against ONNX ReferenceEvaluator at 1e-4 absolute
and relative tolerance. These tests use the CPU binding on the host. The CTC case uses a nearest-center graph and an explicit valid prefix per row.
The tools case uses an identity graph. A separate [application test](../../../crates/nxrt-serving/tests/offline_assistant.rs)
uses a prompt-dependent graph to verify rendered input and validated calls.
The decision case uses the repository's packed head. These catalogue probes
exercise tensor behavior only, as does the two-write scatter fixture with
one scalar per position. A separate [SDK test](../../../crates/nxrt-engine/src/decision/set/tests.rs)
runs the decision driver with joint bidirectional and packed causal attention,
comparing the three probability rows and total usage against an F64 oracle.

| Document | Program | Structure | First dependency | Resolved | Native CPU | Parity |
| --- | --- | --- | --- | --- | --- | --- |
| [01-gemma4-text-decoder](01-gemma4-text-decoder.yaml) | `main` | Pass | `gemma4/decoder.onnx.textproto` | — | — | — |
| [02-cosmos3-edge-rollout](02-cosmos3-edge-rollout.yaml) | `main` | Pass | `cosmos3-edge/world_step.onnx.textproto` | — | — | — |
| [03-qwen3_5-vlm](03-qwen3_5-vlm.yaml) | `main` | Pass | `qwen3_5_vlm/vision_encoder.onnx.textproto` | — | — | — |
| [04-whisper-encoder-decoder](04-whisper-encoder-decoder.yaml) | `main` | Pass | `whisper/encoder.onnx.textproto` | — | — | — |
| [05-wav2vec2-ctc](05-wav2vec2-ctc.yaml) | `main` | Pass | `wav2vec2/encoder_ctc.onnx.textproto` | Pass | Pass | Valid prefixes, blank and repeated labels |
| [06-personaplex-full-duplex](06-personaplex-full-duplex.yaml) | `main` | Pass | `personaplex/audio_encoder.onnx.textproto` | — | — | — |
| [07-stable-diffusion-text-to-image](07-stable-diffusion-text-to-image.yaml) | `main` | Pass | `stable_diffusion/text_encoder.onnx.textproto` | — | — | — |
| [08-qwen-image-edit](08-qwen-image-edit.yaml) | `main` | Pass | `qwen_image_edit/text_encoder.onnx.textproto` | — | — | — |
| [09-cogvideox-text-to-video](09-cogvideox-text-to-video.yaml) | `main` | Pass | `cogvideox/text_encoder.onnx.textproto` | — | — | — |
| [10-lora-adapter-selection](10-lora-adapter-selection.yaml) | `main` | Pass | `pkg.nxrt.adapter_overlay@1` | — | — | — |
| [11-speculative-proposer-verifier](11-speculative-proposer-verifier.yaml) | `main` | Pass | `speculative/proposer.onnx.textproto` | Pass | Pass | Synthetic acceptance and correction across three APIs |
| [12-esm2-protein-encoder](12-esm2-protein-encoder.yaml) | `main` | Pass | `esm2/encoder.onnx.textproto` | — | — | — |
| [13-protbert-protein-encoder](13-protbert-protein-encoder.yaml) | `main` | Pass | `protbert/encoder.onnx.textproto` | — | — | — |
| [14-weathernext-rollout](14-weathernext-rollout.yaml) | `main` | Pass | `weathernext/forecast_step.onnx.textproto` | — | — | — |
| [15-windowed-attention](15-windowed-attention.yaml) | `main` | Pass | `windowed/local_attention.onnx.textproto` | — | — | — |
| [16-linear-attention-recurrent](16-linear-attention-recurrent.yaml) | `main` | Pass | `linear_attention/step.onnx.textproto` | — | — | — |
| [17-causal-convolution-recurrent](17-causal-convolution-recurrent.yaml) | `main` | Pass | `hybrid_linear_conv/step.onnx.textproto` | — | — | — |
| [18-static-cache-indexed-scatter](18-static-cache-indexed-scatter.yaml) | `main` | Pass | `static_cache/decoder.onnx.textproto` | Pass | Pass | NumPy writes |
| [19-operator-abi-comparison](19-operator-abi-comparison.yaml) | `main` | Pass | `operators/tensor_scatter.onnx.textproto` | — | — | — |
| [20-qwen3_5-hybrid-speculative-decoding](20-qwen3_5-hybrid-speculative-decoding.yaml) | `propose` | Pass | `qwen3_5_hybrid/draft_decoder.onnx.textproto` | Pass | Pass | Three synthetic proposal IDs |
| [20-qwen3_5-hybrid-speculative-decoding](20-qwen3_5-hybrid-speculative-decoding.yaml) | `verify` | Pass | `qwen3_5_hybrid/target_decoder.onnx.textproto` | Pass | Pass | Synthetic FP16 choices and four feedback tensors |
| [21-shared-prefix-pixel-flow](21-shared-prefix-pixel-flow.yaml) | `main` | Pass | `policies/flow_schedule.onnx.textproto` | — | — | — |
| [22-qwen3-chained-speculative-decoding](22-qwen3-chained-speculative-decoding.yaml) | `propose` | Pass | `exports/propose_with_embedding.onnx` | Pass | Pass | Mapped IDs and recycled hidden state |
| [22-qwen3-chained-speculative-decoding](22-qwen3-chained-speculative-decoding.yaml) | `verify` | Pass | `exports/verify_with_hidden.onnx` | Pass | Pass | Synthetic next scores and cache after correction |
| [23-gemma4-e2b-decoder](23-gemma4-e2b-decoder.yaml) | `main` | Pass | `gemma4_e2b/decoder.onnx.textproto` | — | — | — |
| [24-gemma4-e2b-assistant-speculative](24-gemma4-e2b-assistant-speculative.yaml) | `propose` | Pass | `exports/propose_with_embedding.onnx` | Pass | Pass | Four shared reads and projected context |
| [24-gemma4-e2b-assistant-speculative](24-gemma4-e2b-assistant-speculative.yaml) | `verify` | Pass | `gemma4_e2b/decoder.onnx.textproto` | Pass | Pass | Synthetic next scores and six histories |
| [25-gemma4-26b-a4b-moe-decoder](25-gemma4-26b-a4b-moe-decoder.yaml) | `main` | Pass | `gemma4_26b_a4b/decoder.onnx.textproto` | — | — | — |
| [26-ace-music-v1-flash](26-ace-music-v1-flash.yaml) | `depth_1` | Pass | `opaque/lm_prelude.onnx` | — | — | — |
| [26-ace-music-v1-flash](26-ace-music-v1-flash.yaml) | `main` | Pass | `org.example.chunks@1` | — | — | — |
| [27-ace-music-v1-flash-caption-to-audio](27-ace-music-v1-flash-caption-to-audio.yaml) | `main` | Pass | `condition.onnx` | — | — | — |
| [27-ace-music-v1-flash-caption-to-audio](27-ace-music-v1-flash-caption-to-audio.yaml) | `render_audio` | Pass | `prompt_encoder.onnx` | — | — | — |
| [28-sd15-guided](28-sd15-guided.yaml) | `main` | Pass | `policies/diffusion_schedule.onnx.textproto` | Pass | Pass | Guided image and latent |
| [29-ace-music-package](29-ace-music-package.yaml) | `codes` | Pass | `condition.onnx.textproto` | — | — | — |
| [29-ace-music-package](29-ace-music-package.yaml) | `main` | Pass | `condition.onnx.textproto` | — | — | — |
| [29-ace-music-package](29-ace-music-package.yaml) | `render` | Pass | `unpack_codes.onnx.textproto` | — | — | — |
| [29-ace-music-package](29-ace-music-package.yaml) | `render_audio` | Pass | `prompt_encoder.onnx.textproto` | — | — | — |
| [29-ace-music-package](29-ace-music-package.yaml) | `stream_audio` | Pass | `org.example.chunks@1` | — | — | — |
| [30-ace-music-streaming](30-ace-music-streaming.yaml) | `main` | Pass | `org.example.chunks@1` | Pass | Pass | 8 tokens and 48 stereo frames |
| [kolam](mobile/kolam.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Bare graph on zero and seeded inputs |
| [mms](mobile/mms.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Unseeded PCM checks and seeded waveform comparison |
| [mnist](mobile/mnist.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Bare graph on zero and seeded inputs |
| [mnli](mobile/mnli.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | All three logits for two token pairs |
| [mobilenet-rgb](mobile/mobilenet-rgb.yaml) | `main` | Pass | `input.onnx.textproto` | Pass | Pass | NumPy RGB normalization and all 1,000 scores |
| [mobilenet](mobile/mobilenet.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Bare graph on zero and seeded inputs |
| [nanoDecoder](mobile/nanoDecoder.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Prompt, next logits and 16 successors |
| [nanoEncoder](mobile/nanoEncoder.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Hidden states and both timing heads |
| [nanoFeatures-paired](mobile/nanoFeatures-paired.yaml) | `decode` | Pass | `decoder_model_merged_q4.onnx` | Pass | Pass | Three epochs, prompt and next logits and 16 successors |
| [nanoFeatures-paired](mobile/nanoFeatures-paired.yaml) | `encode` | Pass | `encoder_model_q4.onnx` | Pass | Pass | Acoustic memory and both timing heads over 80, 96 and 80 frames |
| [nanoFeatures](mobile/nanoFeatures.yaml) | `main` | Pass | `model.onnx.textproto` | Pass | Pass | Two PCM lengths |
| [nemo-ctc](mobile/nemo-ctc.yaml) | `recognize` | Pass | `features.onnx.textproto` | Pass | Pass | Transcript, silence and direct score replay |
| [nemo](mobile/nemo.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Bare graph on zero and seeded inputs |
| [nemoFeatures](mobile/nemoFeatures.yaml) | `main` | Pass | `model.onnx.textproto` | Pass | Pass | Two feature and length pairs |
| [normalize](mobile/normalize.yaml) | `main` | Pass | `model.onnx.textproto` | Pass | Pass | RGB tensor |
| [starlingDecoder](mobile/starlingDecoder.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Two prediction histories |
| [starlingEncoder-transducer](mobile/starlingEncoder-transducer.yaml) | `encode` | Pass | `features.onnx.textproto` | Pass | Pass | Two overlapping windows, 116 successors per window |
| [starlingEncoder-transducer](mobile/starlingEncoder-transducer.yaml) | `join` | Pass | `joiner.onnx` | Pass | Pass | Joined scores for both windows |
| [starlingEncoder-transducer](mobile/starlingEncoder-transducer.yaml) | `predict` | Pass | `decoder.onnx` | Pass | Pass | Two prediction histories |
| [starlingEncoder](mobile/starlingEncoder.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Two blocks and 116 successors |
| [starlingFeatures](mobile/starlingFeatures.yaml) | `main` | Pass | `model.onnx.textproto` | Pass | Pass | Two overlapping windows |
| [starlingJoiner](mobile/starlingJoiner.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Two score vectors |
| [tiny](mobile/tiny.yaml) | `main` | Pass | `model.onnx` | Pass | Pass | Greedy story prefix and feedback sizes over 32 selections |
| [u2netp](mobile/u2netp.yaml) | `main` | Pass | `input.onnx.textproto` | Pass | Pass | NumPy peak normalization and full primary mask |
| [decision](../../../specs/contracts/examples/decision.yaml) | `main` | Pass | `model.onnx.textproto` | Pass | Pass | Packed head formula |
| [tools](../../../specs/contracts/examples/tools.yaml) | `generate` | Pass | `generate.onnx` | Pass | Pass | Echo IDs |
| [classify](../../../specs/inference/examples/classify.yaml) | `predict` | Pass | `graphs/classifier.onnx` | Pass | Pass | Expected scores |
| [forecast](../../../specs/inference/examples/forecast.yaml) | `forecast` | Pass | `graphs/forecast.onnx` | Pass | Pass | Events and summary |
| [generate](../../../specs/inference/examples/generate.yaml) | `generate` | Pass | `graphs/greedy.onnx` | Pass | Pass | Events and later reads |
