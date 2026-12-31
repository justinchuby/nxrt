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
A whole-clip transform needs buffering unless the driver can preserve it
incrementally. Reject unsupported encoding or processing combinations.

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
