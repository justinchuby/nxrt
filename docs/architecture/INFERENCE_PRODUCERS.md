# V3 producer and consumer coverage

Evidence for [#7007](https://github.com/justinchuby/nxrt/issues/7007) as of 2026-12-31.
A pass applies only to the listed fixture and output mode. Binding checks
the final graph signatures and owners. Offline checks reopen an exported
artifact. Native checks execute it on CPU. A blank evidence cell (—) means
there is no verified v3 result for that stage. Old workflow tests and model
catalogue parsing do not establish end-to-end support.

| Source or tool | Declaration | Binding | Offline | Native | Evidence and remaining work |
| --- | --- | --- | --- | --- | --- |
| Workflow-only Rust classifier | Pass | Pass | — | — | [Builder tests](../../crates/nxrt-metadata/tests/programs.rs) compare the authored classifier to YAML and reject a changed output extent. |
| Indexed quantized feedback | Pass | Pass | — | Pass | [Paired scatter](../../crates/nxrt-engine/src/pipeline/workflow/program/tests/quantized_feedback.rs) updates INT8 codes and FP32 scales with one index. A failed update retains both previous tensors. |
| Shared recurrent state | Pass | Pass | — | Pass | [Directed recovery tests](../../crates/nxrt-engine/src/pipeline/workflow/program/tests/recovery_groups.rs) use four matrix slots, a read-only projection and a transitive dependency. The decoder reuses a retained projection across rollback. A different source snapshot invalidates it even when the matrix contents match. |
| Graph with registered host step | Pass | Pass | Pass | Pass | [Mixed classifier](../../crates/nxrt-engine/src/pipeline/workflow/program/tests/host.rs) adds an explicitly registered tensor operation after MatMul. Tests cover late registration, directory reopening, missing authorization and stale bindings. |
| Mobius direct graph | Pass | Pass | Pass | Pass | [Assembly](../../crates/nxrt-mobius/src/assembly/program.rs) derives ports. [Engine tests](../../crates/nxrt-engine/src/pipeline/workflow/program/tests.rs) check initializer omission, overrides and carry after an archive round trip. |
| PT2 linear and mutations | Pass | Pass | Pass | Pass | [Importer](../../crates/onnx-torch-importer/tests/integration.rs) covers bare export, Auto, Always, Never, hints, graph-owned defaults and retained plan identity. [CLI accumulator](../../crates/nxrt-cli/tests/pt2_e2e.rs) covers loose, directory, archive and pack, binary, textproto and JSON, including a subsequent feedback call. |
| External PT2 lowering | Bare | Pass | — | — | [Custom tensor gate](../../examples/mobius-authoring/author/tests/public.rs) exported standard ONNX with local source dependencies. Repeat with packaged registry dependencies and the separate reader. |
| Transformers WeatherNext 2 Mini | Pass | Pass | Pass | Pass | [Pinned checkpoint](../../examples/weathernext2/README.md), normalized step, loose graph with and without metadata, directory and archive. See the numerical checks below. |
| Tensor logits with growing feedback | Pass | Pass | Pass | Pass | [Generation test](../../crates/nxrt-engine/src/pipeline/workflow/program/tests/generate.rs) runs a small ONNX decoder with one integer history, positions and mask. A fresh process opens the moved archive and compares greedy and seeded categorical sequences, stop status and consumed length. The same Rust application handle can call a raw program and a projection with generation disabled. A required disabled driver prevents preparation. |
| Split GGUF causal decoder | Pass | Pass | Pass | Pass | [Three-member Q4 fixture](../../crates/nxrt-cli/tests/bare_gguf_e2e.rs) uses the embedded tokenizer, Jinja conversation template and explicit past/present bindings. The split source is removed before a new process reopens the moved archive. [Prepared import tests](../../crates/nxrt-engine/src/engine/prepared_import_tests.rs) compare first greedy IDs between direct Native and in-memory v3 generation for split FP32 and Q4 models and for contiguous and sparse input-only IDs. Both paths reject tokenizer IDs beyond the embedding table. |
| Transformers causal decoder | Pass | Pass | Pass | Pass | [One-layer SafeTensors fixture](../../crates/nxrt-cli/tests/import_e2e.rs) supplies tokenizer JSON, named templates, a boundary token, stop IDs and ordered sampling defaults including disabled top-k. The [shared test](../../crates/nxrt-cli/tests/support/mod.rs) renders a chat prompt on direct import and after relocation, checks both encoded IDs and compares selected IDs, stop status and consumed length for default, greedy and seeded categorical requests. For both sources it also compares every float output bit for prefill and one subsequent call with feedback. |
| GGUF token-row encoder | Pass | Pass | Pass | Pass | [BERT fixture](../../crates/nxrt-engine/src/engine/prepared_embedding.rs) compares token IDs and normalized vectors from direct Engine import and the [in-memory product](../../crates/nxrt-mobius/src/assembly/program/encoder.rs). A fresh reader runs typed and dynamic [embedding](../../specs/contracts/TEXT_EMBEDDING.md) calls from a moved archive and reads token rows with the driver disabled. The direct Engine path still uses a workflow profile. |
| Tool choice on logits | Pass | Pass | Pass | Pass | [Native fixture](../../crates/nxrt-serving/tests/offline_assistant.rs) reopens a tagged JSON decoder archive. With top-k 1, automatic selection favors `write`. Named selection forces `read` in the SDK and resident host. Both split the envelope across tokens. This fixture covers CPU, with and without a special EOS designation. |
| Complete tool replies | Pass | Pass | Pass | Pass | [Native SDK and serving fixture](../../crates/nxrt-serving/tests/offline_assistant.rs) uses a prompt-dependent ONNX graph. The typed driver checks all four [documented protocols](../../specs/contracts/TOOL_PROTOCOLS.md). Tagged JSON also covers dynamic tensors, a resident turn, cancellation, schema rejection and archive reopening after removing the source. Forced grammar needs a separate logits path. |
| Decision sets | Pass | Pass | Pass | Pass | [SDK tests](../../crates/nxrt-engine/src/decision/set/tests.rs) reopen exported joint and packed variants of [revision 4](../../specs/contracts/examples/decision.yaml) after removing the source directory. Typed and dynamic results use an independent F64 reference. The [resident host](../../crates/nxrt-serving/tests/offline_assistant.rs) checks revision selection, retry and unload with a standalone JSON tokenizer. Mixed media and HTTP serving remain unverified for v3. |
| GGUF text decisions | Pass | Pass | Pass | Pass | [Pointer and label fixtures](../../crates/nxrt-engine/src/engine/prepared_decision.rs) compare the direct Engine, [in-memory program](../../crates/nxrt-mobius/src/assembly/program/decision.rs) and a moved archive opened by a fresh Native CPU reader. Tests cover probabilities, answers and prompt usage for choice, score and boolean questions. Only [decision revision 1](../../specs/contracts/DECISION.md) is covered. The direct Engine still uses a workflow profile and serving needs a separate cutover. |
| Prepared audio and image | — | — | — | — | Audit [prepared imports](../../crates/nxrt-engine/src/engine/prepared_import.rs) and companion verification for each peer. |
| Cohere ASR | Pass | Pass | Pass | Pass | The [checkpoint writer](../../crates/onnx-transformers-importer/src/cohere_asr_v2/package.rs) emits four graphs, forkable audio and text groups, and both tokenizer assets. [Original BF16 Nano tests](../../crates/onnx-transformers-importer/tests/support/cohere_asr_v2_subsampler_native.rs) compare interleaved cursors from a direct product and reopened archive. Native CPU produced English, Chinese and Japanese transcripts with timed units. |
| Diffusers DDIM | Pass | Pass | Pass | Pass | [Pixel tests](../../crates/onnx-diffusers-importer/src/tests/workflow.rs) compare direct and relocated seeded and supplied programs, RGB projections, dynamic geometry, epsilon and velocity references. |
| Dance Diffusion | Pass | Pass | Pass | Pass | [IPNDM tests](../../crates/onnx-diffusers-importer/src/tests/workflow.rs) cover seeded and supplied programs, relocated archives, solver history, sample alignment, cropping and PCM16 delivery. |
| Oobleck decoder | Pass | Pass | Pass | Pass | [Decoder tests](../../crates/onnx-diffusers-importer/src/tests/workflow/audio.rs) cover FP32, FP16 and BF16 weights, changing latent lengths, stereo waveform references and WAV delivery. |
| ACE-Step Turbo (Diffusers) | Pass | Pass | Pass | Pass | [Four-entry archive](../../crates/onnx-diffusers-importer/src/tests/workflow/audio/ace/tokens.rs) compares direct execution to a fresh process after source removal. Conditions, embeddings, tokens and seeded programs share one sampler and decoder. Checked invocation counts, FP32 samples, WAV bytes and crop before normalization. |
| Stable Audio | Pass | Pass | Pass | Pass | [Native snapshot tests](../../crates/onnx-diffusers-importer/src/tests/workflow/audio.rs) check projected and text conditioning, raw vs adapted WAV bytes, EDM waveform samples against Diffusers, trimming, guidance and cosine SDE replay. Synthetic weights. No Brownian-tree parity claim. |
| CogVideoX, Wan 2.1 and HunyuanVideo | Pass | Pass | Pass | Pass | [Clip tests](../../crates/onnx-diffusers-importer/src/tests/workflow/volume.rs) compare direct programs with archived projections and both noise paths after relocation to a fresh process. Synthetic checkpoints cover frame order, padded and masked captions, UniPC history and [distilled flow](../../crates/onnx-diffusers-importer/src/tests/workflow/joint_video.rs) against reference samples. |
| SD3, AuraFlow, PixArt, Latte and DiT | Pass | Pass | Pass | Pass | [Synthetic image and video tests](../../crates/onnx-diffusers-importer/src/tests/workflow/image_flow.rs) reopen exported programs and check generation, editing, dynamic guidance, class labels, prompt towers, solver replay and frame subsets against references. |
| ControlNet and nine-channel SD / SDXL inpainting | Pass | Pass | Pass | Pass | Synthetic [ControlNet](../../crates/onnx-diffusers-importer/src/tests/workflow/control.rs) and [inpainting](../../crates/onnx-diffusers-importer/src/tests/workflow/inpaint.rs) packages cover zero-scale DDIM and PNDM parity, seeded replay, masked context reuse and dynamic geometry. |
| Dynamic pretokenized SD and SDXL | Pass | Pass | Pass | Pass | [Native fixtures](../../crates/onnx-diffusers-importer/src/tests/workflow.rs) compare DDIM, Euler and PNDM trajectories and RGB, source geometry, latent edits and precision. [Checker tests](../../crates/onnx-diffusers-importer/src/tests/workflow/checker.rs) verify flags and filtered RGB before publication. |
| Standalone Diffusers transformer and video decoder | Pass | Pass | Pass | Pass | [Component export](../../crates/onnx-diffusers-importer/src/workflow.rs) uses the final graph ports. The [Native test runner](../../crates/onnx-diffusers-importer/src/tests/workflow/sampler.rs) publishes, reopens and calls `main`. These calls leave scheduling to the application. |
| Other Diffusers | — | — | — | — | Migrate [workflow helpers](../../crates/onnx-diffusers-importer/src/workflow.rs) for tokenized text assets, fixed grids, FLUX, noise, motion and other video paths. Check solver order, guidance, latents, rendering and RNG. |
| ComfyUI guided SD | Pass | Pass | Pass | Pass | [Actual converter](../../crates/nxrt-comfyui-config/tests/golden_workflow.rs) and [fixture builder](../../scripts/build_comfyui_workflow_fixture.py) produce the [Native test](../../crates/nxrt-engine/tests/comfyui_workflow_e2e.rs). Compares image and latent, defaults, seed, steps and guidance. Other topologies have declaration tests. Adapter-enabled graphs and V3 image HTTP serving remain unverified. |
| ACE scripts | — | — | — | — | Audit `build_ace_music*` and [Mobius conversion](../../scripts/convert_ace_music_v1_flash_mobius_opset29.py) for multi-pass state and audio publication. |
| Tiny graph generators | Pass | Pass | Pass | Pass | [18 builders](../../scripts/test_tiny_graph_workflows.py) use [one writer](../../scripts/tiny_graph_workflows.py) for independent stages and explicit links. Native CPU executes all 62 generated programs after relocation. These are synthetic fixtures, separate from the model catalogue. |
| Speech WAV generator | Pass | Pass | Pass | Pass | The [generator](../../scripts/build_tiny_speech_wav.py) produces five [v3 packages](../../tests/fixtures/programs/). The [SDK](../../crates/nxrt-engine/tests/onnx_owned_audio_conformance.rs) compares WAV, PCM16 and float32 bytes after relocation. [Reference tests](../../crates/nxrt-engine/src/native_workflow_parity.rs) compare all four buffered programs with checked opset 28 conversions in ORT, including both mono and stereo outputs. A fresh [Model Host process](../../crates/nxrt-serving/tests/offline_assistant.rs) selects mono or stereo and checks ambiguous delivery and text interfaces. Buffered [/tts and /v1/audio/speech](../../crates/nxrt-server/src/tests_speech_multipart.rs) use v3. [PCM route tests](../../crates/nxrt-server/src/tests_speech_sampling.rs) exercise a three-window v3 loop with both encodings, early disconnect and retry. The separate native decoder, legacy loop and session tests still use earlier fixtures. |
| Axis rewriting | Pass | — | — | — | [Axis naming](../../scripts/name_sequence_axes.py) follows direct v3 invoke and emit bindings. [Tests](../../scripts/test_name_sequence_axes.py) cover renamed ports, mixed cache widths, conflicting aliases and comment preservation. |
| Mobile staging | Pass | Pass | Pass | Pass | [Chat fixtures](../../mobile/native/chat_fixture.py) author a V3 history graph and generation binding. [Foreign lifecycle](../../scripts/conformance/lifecycle.c) reopens the short archive, checks sampler ownership, admission, text and EOS. The Playground archive uses the same graph with a larger row budget. |
| Gemma assistant | Pass | Pass | Pass | Pass | [Standard](../../scripts/build_tiny_gemma4_assistant.py) and [mixed](../../scripts/build_tiny_gemma4_assistant_mixed.py) builders expose target and assistant tensor programs. [Native relocation tests](../../scripts/test_tiny_graph_workflows.py) compare all four entries against direct execution and check projected state and logits against NumPy. Generation policy belongs to separate packages. |
| External data repacker | Preserve | Partial | Partial | — | [Six offline cases](../../scripts/test_repack_external_data.py) cover shared ranges, nested attributes, missing data, output equivalence and overwrite refusal. Repeat through Native. |
| Legacy migration tools | — | — | — | — | Remove [migrate_model_io](../../crates/nxrt-engine/src/bin/migrate_model_io.rs) and v2-only rewriters at cutover. |

## Reproduce the graph fixture checks

Install the Native Python extension and the CI Python dependencies, then run
`NXRT_CHECK_TINY_NATIVE=1 NXRT_VALIDATE_METADATA=target/debug/validate_metadata python scripts/test_tiny_graph_workflows.py`
with the built validator. Each builder writes to a temporary directory.
The test runs the graphs directly, moves an archive, removes the source
directory and compares every named output in a new process. The routed
decoder also compares four generated tokens against a closed-form result.
CUDA-oriented fixtures use CPU here. This check does not measure GPU execution.

The [export helper](../../scripts/tiny_onnx.py) converts standard operators to
opset 29 and checks the resulting graph. For the scripts with an optional
ORT reference, ORT 1.32 supports through opset 28. Only its in-memory
reference copy goes through the ONNX version converter to 28.

Regenerate speech packages and ORT oracles with
`python scripts/build_tiny_speech_wav.py --ort-references tests/fixtures/ort_reference/speech`.
Only the test oracles target opset 28. Their filenames bind them to the
SHA-256 of the respective opset 29 graph. Run
`cargo test -p nxrt-engine --lib native_workflow_parity::speech_wav`
with the ORT reference library configured.

## Numerical checks

WeatherNext 2 Mini revision `d6dc14db73874d36285b9cfd34c4e1fd8723605c`
produced the same 758-node graph and two byte-identical weight files as
the previous export. At the declared field means, one member, seed 0 and
Unix timestamp 1728280800, all 29 physical fields matched exactly over one
step. The new archive ran through the CPython 3.12 extension. This is a
migration check on synthetic inputs. It does not assess forecast skill.

The [direct import and moved archive test](../../crates/nxrt-cli/src/import/grid_parity.rs)
used a perturbed history, seed 23, two members and two forecast steps.
All 29 direct outputs were finite. Both members differed for each tested
temperature field. A new process without the source environment variable
opened the typed step and the physical application. Its last-step
`temperature` and `2m_temperature` matched the direct slices byte for byte.
The source files remained on disk. Other fields were not compared across
processes in this test.

The [three specification fixtures](../../specs/inference/examples) have
small matching graphs in [engine tests](../../crates/nxrt-engine/src/pipeline/workflow/program/tests.rs)
and [generation tests](../../crates/nxrt-engine/src/pipeline/workflow/program/generation_tests.rs).
They exercise renamed classification, forecast events and private summary,
and a decoder where emitted IDs 8 and 9 leave consumed history 7 and 8.
The [Python package test](../../crates/nxrt-python/tests/test_package.py)
authors a two-call function after importing the compiled extension, then
checks an archived projection and optional versus required driver loss.

## Workflow SDK cutover

| Previous surface | Current entry and evidence |
| --- | --- |
| Swift `NXRTGenAI` and `GenerationModel` | Removed. The [Swift consumer](../../mobile/apple/consumer/Sources/Check/main.swift) uses `NXRTWorkflow.Model.withDecoder` for local directories and managed archives. It checks EOS, history, cancellation, retry and concurrent close. |
| Android `nxrt-genai` and `GenerationNative` | Removed. The [Kotlin consumer](../../mobile/android/consumer/src/workflowChecks/kotlin/Decoders.kt) runs through `Model.withDecoder` in both `nxrt-workflow` and the Hub + Text + Workflow bundle. It checks bounded credit, rejection, cancellation and reuse. |
| Generation callback library and header | Removed. [C and C++](../../scripts/conformance/lifecycle.c) compare streamed and collected text, test cross-thread cancellation and transfer a sampler exactly once. [Python ctypes](../../scripts/conformance/lifecycle.py) checks the same ABI's result lifetime. |
| Explicit tensor feedback | [Standalone stages](../../mobile/catalog/README.md) select the optional v3 driver for fixed Starling encoder state and bounded Cohere decoder history. [SDK regression](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs) checks refusal, retry, isolation and direct execution with the driver disabled. |
| Text pairs and synthesis | [Entailment](../../mobile/catalog/workflows/mnli/inference_metadata.json) and [character synthesis](../../mobile/catalog/workflows/mms/inference_metadata.json) bind tokenizer and vocabulary assets to finite v3 programs. The [offline assistant](../../crates/nxrt-serving/tests/support/assistant.rs) checks direct and hosted audio parity and the lifetime of returned samples across shutdown. |
| Vision interfaces | [Classification](../../mobile/catalog/workflows/mobilenet/rgb.json) and [foreground](../../mobile/catalog/workflows/u2netp/inference_metadata.json) select v3 programs with declared geometry. The [SDK tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs) compare typed and dynamic results and check label count, port shape and driver loss. |
| Paired speech | The [speech driver](../../crates/nxrt-engine/src/transcription/paired/program.rs) binds explicit feedback and independent cursors for the [two v3 roles](../../mobile/catalog/workflows/nanoFeatures/paired.json). The importer path with opaque slot groups still uses managed workflows. |
| Frame-synchronous speech | The [transducer driver](../../crates/nxrt-engine/src/transcription/transducer.rs) prepares the three roles of one v3 interface together. [Offline checks](../../mobile/catalog/README.md#starling-with-streaming-encoder-cache) cover tensor parity, independent runs, packet boundaries and drain. |
| Workflow completion on a logits entry | [Swift](../../mobile/apple/consumer/Sources/Check/main.swift) and [Kotlin](../../mobile/android/consumer/src/workflowChecks/kotlin/WorkflowCheck.kt) reuse a prepared v3 tensor program for direct scores and token events. Both check seed 42 against `[0, 1, 0, 1]`, compare chat snapshots and exercise driver loss. [TinyStories](../../mobile/catalog/workflows/tiny/inference_metadata.json) uses prompt-inclusive token events from the same driver. The [offline assistant](../../crates/nxrt-serving/tests/support/assistant.rs) compares direct and hosted token streams on a v3 logits program. Removed the separate v2 snapshot driver and its preparation APIs. C callers select a named interface with `nxrt_start_tokens`. |

The mobile results use CPU execution on simulators. The explicit decoder
binding shares the Workflow model and stream ABI. Its descriptor list is
empty. It does not establish v3 discovery or projection support for a raw
decoder directory. For a V3 package it binds the default logits program
only when one generation view is available. Multiple views require explicit
selection on an inspected program.
The ctypes result covers C ownership only. Python application parity needs
independent tests.

## Coverage limits

The [catalogue](../../examples/inference_metadata/v3/README.md) has 51
documents with 63 programs. Structural checks cover these and the separate
tools and decision fixtures. See [per-program results](../../examples/inference_metadata/v3/EVIDENCE.md)
for indexed scatter, guided diffusion, streaming ACE and the contract examples.
Most entries still need matching model packages and numerical checks.
Discovery and cross-language parity remain unverified outside the fixtures
above. Device-resident execution requires separate evidence.
