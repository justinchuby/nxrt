# Transcription

**V3 target · application drivers** · [Interface rules](../inference/INTERFACES.md)

A transcript can start from frames, tokens or encoded audio. Check the
resolved signature first. A token result must never be decoded as logits.
Use one authoritative valid extent per row. Derive it from a unique
padding relationship or bind an explicit count. Reject conflicting
sources, negative counts and counts beyond the actual time dimension.
Never require the author to repeat a proven relation in multiple fields.

## Frame decoding

[Wav2Vec2](../../examples/inference_metadata/v3/05-wav2vec2-ctc.yaml)
uses `pkg.nxrt.ctc@1`. Bind floating `scores` and integer `lengths`.
Validate distinct time and class axes, vocabulary cardinality, blank ID,
ignored tokens and word delimiter. Apply argmax over classes on valid
frames only. When requested, collapse consecutive repetitions before
removing blanks. A blank between equal labels preserves both occurrences.
Reject invalid class IDs. An empty valid prefix produces empty text.

[NeMo](../../examples/inference_metadata/v3/mobile/nemo-ctc.yaml) uses
`pkg.nxrt.speech.ctc@1` with a PCM input, sample rate, maximum samples,
logits port, token asset, class count, blank ID and word marker. Validate
the feature graph and its valid output extent. A finite clip carries no
implicit promise of incremental decoding.

## Windowed transducer

[Starling](../../examples/inference_metadata/v3/mobile/starlingEncoder-transducer.yaml)
uses `pkg.nxrt.speech.transducer@1` with encode, predict and join roles.
Require a positive sample rate and `0 < hop <= window` in samples.
Bind PCM, frame, history, prediction, context and score ports. Verify
predictor seed shape, class table, skipped and silent IDs, extra rows
and token asset. Validate reflection and flush counts before allocation.

Slide by the hop, retain overlap and resampler history, and drain once at
end of input. With `matching_zero`, initialize matching feedback ports
from their typed zero shapes and check each actual successor before reuse.
Stage the clock, all tensor feedback, predictor history and text delta
together. Reject the window on a failed join. Never publish partial text
as final or reuse another stream's history.

## Paired encoder and decoder

[Cohere Nano](../../examples/inference_metadata/v3/mobile/nanoFeatures-paired.yaml)
uses `pkg.nxrt.speech.encoder_decoder@1`. Bind encode and decode roles.
Declare the text tokenizer asset in `tokenizer`, the output vocabulary width
in `vocab_size` and the stop ID in `eos`. An optional alignment head binds
its own `alignment.tokenizer` independently of text decoding.
Validate the frontend clock and feature geometry, tokenizer IDs, language
and mode maps, prompt, context capacity and each epoch feedback axis.
Validate optional alignment against the actual timing heads and token
asset. Reject requests for timestamps without an admitted source.
At an epoch boundary retire dependent decoder feedback. A segmentation
driver may refresh drafts and finalize once per utterance.

**Checks.** Cover padded frames with high invalid logits, silence,
repeated labels across a chunk boundary, failed join followed by retry,
drain versus cancel, epoch reset and two interleaved streams.
