//! Delivery for an already committed row or streaming window.
use super::*;
use nxrt_metadata::program::{CheckedDocument, audio::Audio};

/// A checked encoding bound to one named interface. This does not open a
/// graph or grant permission to publish a provisional waveform.
#[derive(Clone, Debug)]
pub struct ProgramAudio {
    program: String,
    format: Audio,
}

impl ProgramAudio {
    pub fn bind(checked: &CheckedDocument, interface: &str) -> anyhow::Result<Self> {
        let doc = checked.document();
        let view = doc
            .interfaces
            .get(interface)
            .with_context(|| format!("interfaces.{interface}: select a declared audio view"))?;
        let format = Audio::from_interface(view, &doc.programs)
            .with_context(|| format!("interfaces.{interface}: check the audio binding"))?;
        let program = view
            .program
            .clone()
            .context("bind a single audio program")?;
        Ok(Self { program, format })
    }

    pub fn program(&self) -> &str {
        &self.program
    }
    pub fn format(&self) -> &Audio {
        &self.format
    }

    pub fn output_format(&self) -> AudioOutputFormat {
        let f = &self.format;
        match (f.container, f.encoding) {
            (MediaContainer::Wav, _) => AudioOutputFormat::Wav,
            (_, MediaEncoding::PcmS16Le) => AudioOutputFormat::PcmS16Le,
            (_, MediaEncoding::PcmF32Le) => AudioOutputFormat::PcmF32Le,
        }
    }

    /// Encode a single committed waveform with its transport metadata.
    pub fn encode_buffered(
        &self,
        waveform: &nxrt_session::Tensor,
        max_bytes: usize,
    ) -> anyhow::Result<EncodedAudio> {
        let f = &self.format;
        let channels = f.channels.get();
        let sample_rate_hz = f.sample_rate_hz.get();
        anyhow::ensure!(
            f.delivery == MediaDelivery::Buffered,
            "select a buffered audio interface"
        );
        anyhow::ensure!(
            matches!(&waveform.shape[..], [1,c,_] if *c==usize::from(channels)),
            "output {}: expected [1,{channels},samples], got {:?}",
            f.output,
            waveform.shape
        );
        let samples = waveform
            .try_as_slice_f32()
            .context("supply host float32 audio samples")?;
        let format = self.output_format();
        Ok(EncodedAudio {
            bytes: self.encode(usize::from(channels), samples, max_bytes)?,
            content_type: format.content_type(sample_rate_hz, channels),
            sample_rate_hz,
            channels,
        })
    }

    /// Exact encoded size for a complete row or committed window. The argument
    /// counts source frames per channel, before any buffered rate conversion.
    pub fn encoded_len(&self, frames: usize) -> anyhow::Result<usize> {
        let f = &self.format;
        let channels = usize::from(f.channels.get());
        let source = f.source_sample_rate_hz.unwrap_or(f.sample_rate_hz);
        let target =
            StreamingResampler::new(source, f.sample_rate_hz).remaining_output_samples(frames)?;
        let width = if f.encoding == MediaEncoding::PcmF32Le {
            4
        } else {
            2
        };
        let payload = target
            .checked_mul(channels)
            .and_then(|n| n.checked_mul(width))
            .context("encoded audio byte length overflow")?;
        let required = if f.container == MediaContainer::Wav {
            anyhow::ensure!(
                payload <= (u32::MAX - 36) as usize,
                "WAV payload exceeds RIFF size limit"
            );
            payload
                .checked_add(44)
                .context("WAV byte length overflow")?
        } else {
            payload
        };
        Ok(required)
    }

    /// Encode one complete planar row for buffered delivery or one committed
    /// planar window for streaming delivery. The channel dimension is explicit.
    /// The byte limit includes the WAV header and applies before resampling.
    pub fn encode(
        &self,
        channels: usize,
        planar: &[f32],
        max_bytes: usize,
    ) -> anyhow::Result<Vec<u8>> {
        let f = &self.format;
        anyhow::ensure!(
            channels == usize::from(f.channels.get()),
            "output {}: received {channels} channels, supply {} planar channels",
            f.output,
            f.channels
        );
        let format = match f.encoding {
            MediaEncoding::PcmS16Le => AudioOutputFormat::PcmS16Le,
            MediaEncoding::PcmF32Le => AudioOutputFormat::PcmF32Le,
        };
        anyhow::ensure!(
            planar.len().is_multiple_of(channels),
            "output {}: supply complete planar frames for {channels} channels",
            f.output
        );
        let source = f.source_sample_rate_hz.unwrap_or(f.sample_rate_hz);
        let frames = planar.len() / channels;
        let required = self.encoded_len(frames)?;
        anyhow::ensure!(
            required <= max_bytes,
            "output {} requires {required} bytes, increase the audio limit from {max_bytes}",
            f.output
        );
        if f.delivery == MediaDelivery::Streaming {
            return encode_planar_pcm_with_peaks(planar, channels, format, f.prevent_clipping);
        }
        let protect = f.prevent_clipping && f.encoding == MediaEncoding::PcmS16Le;
        let mut owned;
        let samples = if source != f.sample_rate_hz || protect {
            owned = if source != f.sample_rate_hz {
                // A short row can round to zero frames. Still validate every source sample.
                if let Some(index) = planar.iter().position(|value| !value.is_finite()) {
                    bail!("output {}: non-finite source sample at {index}", f.output);
                }
                resample_planar(
                    planar,
                    channels,
                    frames,
                    source.get(),
                    f.sample_rate_hz.get(),
                )?
            } else {
                let mut scaled = Vec::new();
                scaled
                    .try_reserve_exact(planar.len())
                    .context("reserve bounded row for PCM16 peak attenuation")?;
                scaled.extend_from_slice(planar);
                scaled
            };
            if protect {
                attenuate_overload(&mut owned)?;
            }
            &owned[..]
        } else {
            planar
        };
        match f.container {
            MediaContainer::Wav => encode_pcm16_wav(samples, channels, f.sample_rate_hz.get()),
            MediaContainer::Raw => encode_planar_pcm(samples, channels, format),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_metadata::program::{Limits, parse};

    fn binding(channels: u16, streaming: bool, protect: bool) -> anyhow::Result<ProgramAudio> {
        with_rate(channels, streaming, protect, "")
    }
    fn with_rate(
        channels: u16,
        streaming: bool,
        protect: bool,
        source_rate: &str,
    ) -> anyhow::Result<ProgramAudio> {
        let (delivery, family) = if streaming {
            (
                "streaming",
                ", family: revisions, protocol: org.example.chunks@1",
            )
        } else {
            ("buffered", "")
        };
        let source = format!(
            r#"
schema_version: v3
programs:
  pass:
    inputs:
      x: {{dtype: float32, shape: [1,{channels},n]}}
    outputs:
      wave: {{dtype: float32, shape: [1,{channels},n]{family}}}
    body:
      - emit: {{output: wave, value: x}}
interfaces:
  listen:
    program: pass
    contract: pkg.nxrt.audio@1
    parameters:
      output: wave
      container: raw
      encoding: pcm_s16_le
      sample_rate_hz: 16000
      {source_rate}
      channels: {channels}
      delivery: {delivery}
      prevent_clipping: {protect}
"#
        );
        ProgramAudio::bind(&parse(&source, Limits::default())?, "listen")
    }
    #[test]
    fn buffered_conversion_admits_output_before_resampling() -> anyhow::Result<()> {
        let source = "source_sample_rate_hz: 32000";
        let mut row = with_rate(2, false, true, source)?;
        row.format.container = MediaContainer::Wav;
        let planar = [2., 2., 2., 2., 2., -1., -1., -1., -1., -1.];
        // Five input frames round to three. The byte bound includes the header.
        assert_eq!(row.encoded_len(5)?, 56);
        assert!(row.encoded_len(usize::MAX).is_err());
        assert!(row.encoded_len(u32::MAX as usize).is_err());
        let error = row.encode(2, &planar, 55).unwrap_err();
        assert!(error.to_string().contains("56 bytes"), "{error}");
        let wav = row.encode(2, &planar, 56)?;
        assert_eq!(&wav[24..28], &16000u32.to_le_bytes());
        assert_eq!(&wav[44..], pcm(&[32767, -16384].repeat(3)));
        assert!(row.encode(2, &planar[..9], 56).is_err());
        let tiny = with_rate(1, false, false, "source_sample_rate_hz: 48000")?;
        assert!(tiny.encode(1, &[f32::NAN], 0).is_err());
        assert!(tiny.encode(1, &[1.], 0)?.is_empty());
        let mut up = with_rate(1, false, false, "source_sample_rate_hz: 1")?;
        up.format.encoding = MediaEncoding::PcmF32Le;
        let err = up.encode(1, &[0.25], 63999).unwrap_err();
        assert!(err.to_string().contains("64000 bytes"), "{err}");
        assert_eq!(
            up.encode(1, &[0.25], 64000)?,
            0.25f32.to_le_bytes().repeat(16000)
        );
        assert!(with_rate(1, false, false, "source_sample_rate_hz: 0").is_err());
        let err = with_rate(2, true, false, source).unwrap_err();
        assert!(
            format!("{err:#}").contains("source_sample_rate_hz"),
            "{err:#}"
        );
        let stream = with_rate(2, true, false, "source_sample_rate_hz: 16000")?;
        assert!(stream.encode(2, &[1., 0.], 3).is_err());
        assert_eq!(stream.encode(2, &[1., 0.], 4)?, pcm(&[32767, 0]));
        Ok(())
    }

    fn pcm(data: &[i16]) -> Vec<u8> {
        data.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    #[test]
    fn gains_and_frame_boundaries() -> anyhow::Result<()> {
        let mono = binding(1, false, false)?;
        assert_eq!(
            mono.encode(1, &[-2., -0.5, 0., 0.5, 2.], 64)?,
            pcm(&[-32767, -16384, 0, 16384, 32767])
        );
        let mut buffered = binding(2, false, true)?;
        assert_eq!(buffered.encode(2, &[2., 1.], 64)?, pcm(&[32767, 16384]));
        buffered.format.container = MediaContainer::Wav;
        assert_eq!(
            &buffered.encode(2, &[2., 1.], 64)?[44..],
            pcm(&[32767, 16384])
        );
        let mut stream = binding(2, true, true)?;
        let first = stream.encode(2, &[1., 0.5], 64)?;
        assert_eq!(first, pcm(&[30719, 15360]));
        let last = stream.encode(2, &[0.5, -1.], 64)?;
        assert_eq!(
            stream.encode(2, &[1., 0.5, 0.5, -1.], 64)?,
            [first, last].concat()
        );
        assert!(stream.encode(1, &[1.], 64).is_err());
        assert!(stream.encode(2, &[1.], 64).is_err());
        assert!(stream.encode(2, &[1., f32::NAN], 64).is_err());
        stream.format.encoding = MediaEncoding::PcmF32Le;
        assert_eq!(
            stream.encode(2, &[2., 3., 4., 5.], 64)?,
            [2f32, 4., 3., 5.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        Ok(())
    }
}
