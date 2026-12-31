# Audio delivery

**V3 target · application driver** · `pkg.nxrt.audio@1`

[Buffered and streaming programs](../../examples/inference_metadata/v3/29-ace-music-package.yaml)
share tensor computation. Bind `output` to the audio result. Validate
the positive integer `sample_rate_hz` and `channels` against the producer.
The examples use [row, channel, sample] floating values. Count samples per
channel, trim declared overlap once, and reject nonfinite samples.

`container`, `encoding` and `delivery` are explicit. Check the requested
combination before running. The examples cover buffered WAV with PCM16
little-endian and raw float32 little-endian, buffered or streaming.
Interleave channels in sample order at the byte boundary. Only complete
sample frames may cross it. Honor the declared `prevent_clipping` policy.
Reject unsupported encoding or processing combinations.

### Sample conversion

After resampling, use binary32 arithmetic. Raw float32 preserves finite
samples unchanged. For PCM16, `prevent_clipping` defaults to false (gain 1).
When true, use these rules before quantization.

- Buffered delivery uses one peak P across the entire row and all channels.
  Multiply by 1/P when P exceeds 1, otherwise use gain 1.
- Streaming delivery uses one peak P across channels at each sample instant.
  Gain is 1 up to 0.875, then `(1 - 0.015625 / (P - 0.875 + 0.125)) / P`.
  Splitting a chunk cannot change the encoded bytes.

Clamp to [-1,1], multiply by 32767 and round to nearest integer with
ties away from zero. Encode signed little-endian. Without protection,
[-2, -0.5, 0, 0.5, 2] yields [-32767, -16384, 0, 16384, 32767].
For stereo [1, 0.5], protected streaming gives [30719, 15360].
Buffered protection on [2, 1] gives [32767, 16384]. Compare chunking
within one delivery mode. Different gains can legitimately differ.

## Publication and playback

The example revision protocol `org.example.chunks@1` initializes each
stream with an empty replacement, permits ordered appends on a fixed axis
and requires one finalize. The final shape describes the concatenation.
Associate every provisional update with a transaction, stream, sequence
and lineage. Reject gaps, repeated finalization and changes after finalize.
A terminal abort restores the previous baseline across streams.

A sound already heard cannot be rolled back. Buffer until commit, expose
individually committed windows, or admit a separate external delivery
contract with an irreversible prefix. Never translate an aborted prefix
into a successful full result or replay it automatically. Early scheduling
using stable prefixes grants no permission to publish early.

**Checks.** In the [tiny music fixture](../../examples/inference_metadata/v3/30-ace-music-streaming.yaml),
three windows produce 48 samples per channel. Compare buffered and assembled
PCM before encoding. Cover zero windows, a canceled final chunk, an invalid
channel count and a sink that cannot reconcile provisional output.
