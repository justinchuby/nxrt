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

### Rates and byte limits

`sample_rate_hz` is the delivery rate. Optional positive integer
`source_sample_rate_hz` defaults to it. For buffered delivery resample each
channel from the source rate to the delivery rate before computing gain.
Use the [planar resampler](../../crates/nxrt-engine/src/pipeline/audio.rs).
Round the source frame count times the rate ratio to the nearest frame,
with halves rounded up. Validate every input sample even when no frames
remain. Streaming windows require matching rates because resampling each
window independently would reset the filter and clock.

Use `ProgramAudio::encoded_len(source_frames)` to plan admission.
`ProgramAudio::encode(channels, planar, max_bytes)` checks the final byte
count before conversion. Include all channels and the 44-byte header for
WAV. The limit covers the encoded result. Scratch space and the source
waveform are separate. With 64 stereo source frames at 48 kHz and PCM16
delivery at 24 kHz, reserve 128 bytes for raw output or 172 for WAV.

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

The Rust SDK advertises v3 provisional programs as `nxrt.revisions`
revision 1. Select the program with `InspectedModel::resolve`, then use
`prepare_application` and `ApplicationModel::call_revising`. The descriptor
includes the protocol and shape of each output. The sink receives borrowed
tensors. It must own and bound any data it retains. A successful `begin`
has one terminal notification, including when an update fails or the
request is cancelled. See the [paired direct and text calls](../../crates/nxrt-engine/tests/onnx_owned_audio_conformance.rs).

**Checks.** In the [tiny music fixture](../../examples/inference_metadata/v3/30-ace-music-streaming.yaml),
three windows produce 48 samples per channel. Compare buffered and assembled
PCM before encoding. Cover zero windows, a canceled final chunk, an invalid
channel count and a sink that cannot reconcile provisional output.
