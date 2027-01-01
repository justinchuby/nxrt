# Inference metadata v3 example audit

[Specification](../../../specs/INFERENCE_METADATA.md) · [Architecture](../../../docs/architecture/INFERENCE_METADATA.md) · [Running v2 catalogue](../catalogue/README.md)

See [per-program evidence](EVIDENCE.md) for resolution, execution and parity.
Each first line identifies the source
in the repository. Resolve artifact paths in the corresponding model package.
The YAML files do not redistribute weights, drivers or generated opaque graphs.
Run `bazelisk test //:nxrt-metadata-test-programs`
to check the v3 declarations against the Rust schema, validate lexical scope
and compare typed documents after a JSON round trip. Signature resolution,
execution and parity require separate evidence.

The 27 numbered catalogue entries, three integration fixtures and 21 Mobile
workflows give 51 documents and 63 peer programs. This covers the maintained
example catalogue and Mobile workflow documents. It does not enumerate every
generated model, test mutation or deployment. The Apple SD JSON files next to
the catalogue select providers and remain deployment inputs.

## What the comparison changed

The five operations were sufficient for the graph calls. Real packages also
need explicit loop indices, bounded shape changes, private tensor fills,
presence checks, and a way to distinguish an absent result from an empty one.
The [execution rules](../../../specs/inference/EXECUTION.md) and
[publication rules](../../../specs/inference/PUBLICATION.md) specify these.
These examples show expanded bodies for comparison with the source. See
[forecast](../../../specs/inference/examples/forecast.yaml) for factoring a
loop into a reusable function.

- **Direct execution.** Use typed input tensors and graph-defined ports.
  Existing tensor graphs keep their ABI. Additional `next_*` outputs make
  caller-managed feedback explicit. Preserve each candidate separately
  until the application accepts the turn. Returning a tensor does not
  magically create a persistent opaque object.
- **Graph changes.** Paths under `opaque/` denote proposed graph exports
  with actual opaque ports. A producer must prove the original transition,
  including initialization and growth bounds, and export it or keep explicit
  tensor feedback. Changing a filename cannot convert a tensor graph.
- **Host dependencies.** Versioned interfaces in this directory illustrate
  target bindings. Availability requires a matching trusted implementation
  and assets. A driver for speculation must validate acceptance, vocabulary,
  rollback and state correspondence. Example 11 exposes one graph-verified
  round. Examples 20, 22 and 24 split the source calls into propose and
  verify roles under the [driver contract](../../../specs/contracts/SPECULATIVE_DECODING.md).
  Paths under `exports/` require new graph exports with explicit embedding
  and context ports. The old graph binaries cannot substitute unchanged.
  An optimization hint with no executable drafter, such as the old DSpark
  hint, supplies no such guarantee. Resource estimates, plan residency and
  prefill reuse are host planning inputs.
- **Batching.** The conditional image, guided SD and music examples use one
  row as the reference. Multiple independent streams may progress at
  different rates. Never take the first row's predicate for the whole batch.

## Per-model comparison

| V3 document | Contract and migration boundary |
| --- | --- |
| [01 Gemma 4](01-gemma4-text-decoder.yaml) | Separate tensor feedback pairs. Graphs define the attention math. |
| [02 Cosmos3 Edge](02-cosmos3-edge-rollout.yaml) | Bound the rollout and return the world state separately from the observation and latent. |
| [03 Qwen3.5 VLM](03-qwen3_5-vlm.yaml) | Encoder, projector, decoder. Supply prepared image and token inputs. |
| [04 Whisper](04-whisper-encoder-decoder.yaml) | Encoder and one decoder call. Logits alone do not implement a transcription session. |
| [05 Wav2Vec2](05-wav2vec2-ctc.yaml) | Preserve valid frame lengths, inline vocabulary, blank and collapse rules in the CTC interface. |
| [06 PersonaPlex](06-personaplex-full-duplex.yaml) | Carry dialogue and codec histories independently across duplex audio steps. Audio clocks are external. |
| [07 Stable Diffusion](07-stable-diffusion-text-to-image.yaml) | Pass the final latent to the image decoder, including a zero-step path. |
| [08 Qwen Image Edit](08-qwen-image-edit.yaml) | Image conditioning joins text conditioning before denoising. Decode the final carry. |
| [09 CogVideoX](09-cogvideox-text-to-video.yaml) | Preserve temporal latent rank and decode the final carry. |
| [10 LoRA selection](10-lora-adapter-selection.yaml) | Explicit segments, counts, scales and activity go to a trusted overlay with bound adapter artifacts. |
| [11 Proposer and verifier](11-speculative-proposer-verifier.yaml) | Graphs emit accepted tokens. A driver can coordinate repeated rounds. |
| [12 ESM-2](12-esm2-protein-encoder.yaml) | Residue IDs and mask to embeddings. No task driver. |
| [13 ProtBert](13-protbert-protein-encoder.yaml) | Same application shape with a distinct graph contract. |
| [14 WeatherNext](14-weathernext-rollout.yaml) | The atmosphere is a carry and an explicit feedback result for the next invocation. |
| [15 Windowed attention](15-windowed-attention.yaml) | Two ordinary graph calls. Return the streaming graph's next tensor. |
| [16 Linear recurrence](16-linear-attention-recurrent.yaml) | The accumulator crosses the graph boundary as a tensor. |
| [17 Causal convolution](17-causal-convolution-recurrent.yaml) | Keep accumulator and convolution history separate. |
| [18 Indexed scatter](18-static-cache-indexed-scatter.yaml) | Preserve explicit cache, indices and lengths. The caller advances positions. |
| [19 Operator ABI comparison](19-operator-abi-comparison.yaml) | Preserve each graph boundary including the legacy ingress example. No EP dispatch policy. |
| [20 Hybrid speculation](20-qwen3_5-hybrid-speculative-decoding.yaml) | Candidate KV, linear and convolution successors need coordinated acceptance. |
| [21 Shared-prefix pixel flow](21-shared-prefix-pixel-flow.yaml) | Optional image and latent, paired prefixes, solver and mutually exclusive logits or image. |
| [22 Chained speculation](22-qwen3-chained-speculative-decoding.yaml) | Preserve both histories, recycled hidden output, vocabulary mapping and shared weights. |
| [23 Gemma 4 E2B](23-gemma4-e2b-decoder.yaml) | All layer-indexed tensor ports remain explicit. |
| [24 Gemma 4 assistant](24-gemma4-e2b-assistant-speculative.yaml) | An optional driver coordinates the assistant and target, including shared inputs and acceptance. |
| [25 Gemma 4 MoE](25-gemma4-26b-a4b-moe-decoder.yaml) | Routing stays inside the model graph. Expert placement remains a deployment choice. |
| [26 ACE Music Flash](26-ace-music-v1-flash.yaml) | Deep and shallow programs use separate resources. Gate emission by active row and audio by window readiness. |
| [27 Caption to audio](27-ace-music-v1-flash-caption-to-audio.yaml) | Sample codes, prepare conditioning, solve overlapping windows and trim codec output. Also expose render_audio. |
| [28 Guided SD 1.5](28-sd15-guided.yaml) | Checked-in ComfyUI graph fixture. Test both final latent and decoded image. |
| [29 ACE Music package](29-ace-music-package.yaml) | Five programs covering codes, rendering, streaming and buffered generation. Preserve stable-prefix dependencies. |
| [30 ACE Music streaming](30-ace-music-streaming.yaml) | Tiny stateful graph fixture. Test distinct recurrent passes and three gated PCM windows. |

## Stable Diffusion

```text
positive and negative tokens → two encoder calls
seed and offset → noise → latent
                            ↓
         timestep lookup → scale → denoise twice
                            ↑          ↓
                       next latent ← guidance and solver
                            ↓
                    VAE → image
```

In 07, 08 and 09 the original decoder consumes the request latent directly.
The new versions intentionally decode the last carry. A non-identity step
must change the result. Zero trips preserve the input. Fixture 28 goes
further and tests the real schedule lookup, repeated denoiser binding,
guidance and solver graphs. Seeded graph operations own noise generation.

## Music generation and incremental delivery

```text
caption → condition → token loop → music codes
                            │          ↓
                       token output    window loop → solver loop → song
                                                                    ↓
                                          PCM ← trim ← codec window loop
```

The recurrent passes in 26 and 27 bind the same graph to different
slot sets. Example 30 uses the checked-in tensor graph twice with separate
key, value, SSM and convolution carries. Sharing a graph must never share the two passes' histories.
The token payload and its next input are different from an accumulated
sequence. A growing or shrinking carry is bounded independently of the
published token list. Empty replacements define both outputs on zero trips.

In 29, `org.example.stable_prefix@1` describes optional overlap. Iteration
zero needs 22 code rows, then 28, 34, 46 and so on, capped by the total.
Withhold the last 16 revisable rows from the next stage until the producer
finishes. The codec requires 6, 12, 18 and subsequent multiples of six.
Validate the named producer carries, immutable dependencies, numerical
equivalence, isolation and publication ordering before overlapping work.
Without proof, run the loops sequentially. This preserves the computation
but does not promise the same first-audio latency.

The example revision protocol `org.example.chunks@1` starts each stream
with an empty replacement. Each append extends its declared axis in order.
Finalize once, prohibit further changes and commit or abort all streams
together. The declared shape is the assembled result. Consumers must discard
provisional chunks on abort. A buffered file can do this. Irreversible
speaker playback needs separately committed windows or an explicit external
delivery contract. A streaming delivery label cannot make playback atomic.

## Streaming speech

```text
16 kHz samples → overlapping window → encode → eight frames
                          ↑              │          ↓
                  116 feedback tensors ←─┘    predict + join → token history
                                                     ↓
                                              committed text delta
```

[Starling](mobile/starlingEncoder-transducer.yaml) binds three programs.
The driver advances 5,120 samples after a 7,440-sample window. Reuse the
2,320-sample overlap, retain resampler history and drain the declared tail
once at end of input. Start with zero feedback and the declared predictor
seed. Match cache names, check actual extents against the next inputs and
isolate all 116 candidates until the window succeeds. A failed join must
not advance the clock or publish text. Stop and drain have distinct effects.

[Cohere Nano](mobile/nanoFeatures-paired.yaml) uses an encoder and a decoder
with 16 feedback ports. Its utterance driver uses the packaged segment
thresholds for draft refresh and finalization. Replace drafts, avoid
publishing the same words twice, reset the decoder epoch and preserve
alignment metadata. [NeMo CTC](mobile/nemo-ctc.yaml) describes finite
clips. Applying CTC independently to adjacent chunks can duplicate words.
Continuous CTC requires cross-chunk blank and repeat state plus an explicit
valid extent. The clip interface makes no streaming promise.

## Mobile documents

[kolam](mobile/kolam.yaml), [mms](mobile/mms.yaml), [mnist](mobile/mnist.yaml), [mnli](mobile/mnli.yaml), [mobilenet-rgb](mobile/mobilenet-rgb.yaml), [mobilenet](mobile/mobilenet.yaml), [nanoDecoder](mobile/nanoDecoder.yaml), [nanoEncoder](mobile/nanoEncoder.yaml), [nanoFeatures-paired](mobile/nanoFeatures-paired.yaml), [nanoFeatures](mobile/nanoFeatures.yaml), [nemo-ctc](mobile/nemo-ctc.yaml), [nemo](mobile/nemo.yaml), [nemoFeatures](mobile/nemoFeatures.yaml), [normalize](mobile/normalize.yaml), [starlingDecoder](mobile/starlingDecoder.yaml), [starlingEncoder-transducer](mobile/starlingEncoder-transducer.yaml), [starlingEncoder](mobile/starlingEncoder.yaml), [starlingFeatures](mobile/starlingFeatures.yaml), [starlingJoiner](mobile/starlingJoiner.yaml), [tiny](mobile/tiny.yaml), [u2netp](mobile/u2netp.yaml).

## Evidence required at handoff

Record four independent outcomes per program and interface. **Structure**
checks authored names and dataflow. **Resolution** checks real graph ports,
lineage, providers, assets and exact contract revisions. **Execution** runs
a native turn. **Parity** compares outputs and subsequent state with an
independent oracle. Include the missing dependency for a blocked outcome.
A reference probe never counts as a native run.

| Fixtures | Evidence possible from this checkout | Additional requirement for native parity |
| --- | --- | --- |
| 01–04, 06–17, 19, 21, 23, 25 | Structure | Matching model packages, assets and providers. Test optional interfaces separately. |
| 20, 22, 24 | Structure and public role bindings | Actual graph signatures, new exports where indicated, accepted-prefix and replay oracle |
| 26, 27, 29 | Structure | Opaque graph exports or verified explicit tensor paths, matching drivers and weights |
| 05 | Native CTC with explicit frame lengths and padded rows | Acoustic weights and tokenizer-backed vocabulary |
| 18 | Two Native indexed writes and batched versus independent rows | Real decoder weights |
| 28 | Native guided image and latent match the reference arrays | Real checkpoint and converter parity |
| 30 | Native tensor feedback, three PCM windows, final-window rejection and retry | Opaque storage and real-time playback remain untested |
| Mobile documents | Structure, plus Native Starling, NeMo, Nano and RGB frontends | Staged model assets, target drivers and per-stream clock and cancellation checks |

The [tool](../../../specs/contracts/examples/tools.yaml) and
[packed decision](../../../specs/contracts/examples/decision.yaml)
bindings are separate specification fixtures outside the catalogue count.
The tool graph is a placeholder. The decision fixture references the
[existing package](../../../tests/fixtures/onnx_genai_workflows/decision_sets).
The direct tensor paths run with an echo graph and the packed decision head.
Application driver coverage is separate.

## Reproduce the checks

Use Python with PyYAML. The numerical check also needs NumPy, protobuf
and ONNX with support for the fixture operators including SwiGLU.

```sh
python3 examples/inference_metadata/v3/check.py
python3 examples/inference_metadata/v3/reference.py
```

The first check compares source coverage, ordered graph calls, bindings,
scope, publication paths, slot membership and selected speech contracts.
For a source already on v3 it also requires the entire parsed document to
match its catalogue counterpart, including every interface and parameter.
The second runs 28 and 30 through ONNX ReferenceEvaluator against the
repository reference arrays. The ACE graph arguments and successors are explicit loop carries. It also checks
two overlapping Starling windows against the encoder input signature.
The encoder, predictor and joiner weights are external. Neither check
implements v3 admission or proves opaque graph support, real-time delivery,
driver correctness or EP performance. Run the Native ACE test with
`bazelisk test //:nxrt-engine-test-ace_music_v1_flash_e2e`. For guided diffusion,
run `pytest crates/nxrt-python/tests/test_program_catalogue.py` with the
compiled extension.
