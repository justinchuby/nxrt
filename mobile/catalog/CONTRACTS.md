# Playground execution contracts

Both apps stage [the same documents](workflows). Paths below are relative to
`workflows/<stage>/inference_metadata.json`. For every stage,
`pipeline.workflow.inputs.*.source.name` is the application input key,
`inputs.*.contract` and `outputs.*.contract` describe dtype and dimensions,
`components.*.implementation.artifact` selects the graph and `steps` maps
physical ports and emits logical outputs. The catalog pins select files.
Neither filenames nor UI labels establish capabilities.

The table tracks the nine app scenarios. The middle column identifies
inference facts still owned by these particular consumers, including proposed
moves. A generic SDK caller cannot assume them for another package.

| Scenario and current declarations | Inference rules and remaining package facts | Host decisions |
|---|---|---|
| Handwriting · [mnist](workflows/mnist/inference_metadata.json) | One 28 × 28 plane in [0,1], light ink on dark background. Ten scores in digit order. Bind polarity, scale and class order with the input and labels. The classification extension binds the input and logits. Rust returns ranked classes and softmax probabilities. | Stroke thickness, canvas size, example strokes and display confidence. |
| Photo and camera · [RGB classification](workflows/mobilenet/rgb.json) | Oriented sRGB, center crop to fill 224². [The input graph](mobilenet_input.onnx.textproto) owns division by 255, channel means, deviations and NHWC to NCHW. Rust crops, runs both stages and returns the exact canvas, ranked probabilities and display names from the 1,000 ordered [labels](synset.txt). | Source selection, camera cadence, thumbnail memory limits, top results and story prompts. |
| Foreground · [u2netp](workflows/u2netp/inference_metadata.json) | Fit oriented RGB on a black 320² canvas. The [input graph](workflows/u2netp/input.onnx.textproto) divides by max(1, peak), subtracts [0.485, 0.456, 0.406], divides by [0.229, 0.224, 0.225] and transposes to NCHW. Rust returns the fitted canvas with the aligned single-channel probability mask. | Overlay color, score threshold 0.5, foreground fraction and view selection. |
| Pattern generation · [kolam](workflows/kolam/inference_metadata.json) | 100 normal variates and a 64² grayscale plane in [0,1]. Bind distribution and range. For reproducible seed input specify the generator and transform. Current demos use Park–Miller (48271 modulo 2147483647) then Box–Muller cosine. | Seed navigation, display quantization and counting bright pixels. |
| Ticket decisions · [mnli](workflows/mnli/inference_metadata.json) | The entailment extension binds the tokenizer, feature ports, token and byte limits and class order. Rust runs the pair template and returns three probabilities plus the raw entailment logit. | 1,024-byte text limits, three team hypotheses and names, cross-team ranking, support minus contradiction. |
| Story · [tiny](workflows/tiny/inference_metadata.json) | The generation extension defaults to greedy selection in this fixture and binds tokenizer, positions, feedback, row limit and mask. Rust checks the package vocabulary and stop IDs, selects from the last row and publishes complete text snapshots. Request overrides use the shared Rust sampling policy. | 1,024-byte and 64-token prompt caps, 32 new tokens, display and handoff from other demos. |
| English speech · [PCM CTC](workflows/nemo/ctc.json) | The workflow connects [features](nemo_features.onnx.textproto) and lengths to the recognizer. The CTC interface declares 16 kHz mono, the sample limit, [indexed vocabulary](nemo_tokens.txt), blank ID and word marker. Rust collapses repeats before removing blanks. | PCM16 WAV reader, 0.1–10 second clip limit, draft cadence, microphone permissions and transcript actions. |
| Multilingual captions · [paired package](../../crates/nxrt-metadata/src/transcription/paired.rs) or catalog graphs below | The paired extension declares frontend, languages, modes, prompt tokens, encoder/decoder relationship, stop rules and alignment. Rust owns windowing, conversion when requested, token selection and sample offsets. Separate catalog graphs still require their own contracts. | File or microphone, bounded capture, finish versus cancel, draft display rate, retained lines, timeline and performance display. |
| Synthesis · [mms](workflows/mms/inference_metadata.json) | The character extension binds English normalization, [vocabulary pin](mms_vocab.json), blank 0 at both ends and between characters, all-ones mask and 16 kHz mono waveform. Only committed samples may reach playback. | 100 characters, punctuation guidance, reject inaudible clips and clips over 30 seconds, PCM16 playback and replay. |

## Catalog caption adapters

- Nano Q4 uses the [v3 paired speech declaration](workflows/nanoFeatures/paired.json).
  Rust binds the pinned graphs, initializes each decoder carry on its declared
  growth axis, and owns the automatic verbatim prompt, 192-step limit,
  tokenizer pairing, feature extraction and timing. The separate
  [features](workflows/nanoFeatures/inference_metadata.json),
  [encoder](workflows/nanoEncoder/inference_metadata.json) and
  [decoder](workflows/nanoDecoder/inference_metadata.json) remain graph fixtures.
  The shared [utterance policy](workflows/nanoFeatures/utterances.json) uses 100 ms blocks,
  mean-square silence below 0.00000625, 800 ms quiet or 15 seconds per
  utterance, minimum 300 ms, up to 150 ms trailing quiet and optional drafts
  at 2, 5 and 10 seconds. The Rust segmenter returns absolute sample
  positions to both apps. The host caps each utterance at 240,000 samples.
- The [Starling transducer](workflows/starlingEncoder/transducer.json) combines [features](workflows/starlingFeatures/inference_metadata.json),
  [encoder](workflows/starlingEncoder/inference_metadata.json),
  [decoder](workflows/starlingDecoder/inference_metadata.json) and
  [joiner](workflows/starlingJoiner/inference_metadata.json). The v3 interface binds
  `encode`, `predict` and `join` by role. One runtime owns their sessions.
  Each recording starts with zero-filled encoder feedback and a fresh
  prediction history. The Rust driver reads the 16 kHz source, initial 120 reflected samples, 7,440-sample context,
  5,120-sample stride, 8 × 512 encoded rows, one second of final padding,
  two-token prediction seeded by −1 and 0, 16,000 classes, blank/control
  IDs 0 and 10 and text IDs above 10. Breaking lines after 30 blank steps
  and keeping the last 1,600 characters are presentation choices.

The app selects load limits, download and storage budgets, permission prompts,
themes and diagnostics. Package declarations must remain independently
inspectable and usable offline. Verify a replacement against the exact
installed assets before deleting a catalog adapter.
