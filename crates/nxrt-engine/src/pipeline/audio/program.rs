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

    /// Encode one complete planar row for buffered delivery or one committed
    /// planar window for streaming delivery. The channel dimension is explicit.
    pub fn encode(&self, channels: usize, planar: &[f32]) -> anyhow::Result<Vec<u8>> {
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
        if f.delivery == MediaDelivery::Streaming {
            return encode_planar_pcm_with_peaks(planar, channels, format, f.prevent_clipping);
        }
        let mut scaled;
        let samples = if f.prevent_clipping && f.encoding == MediaEncoding::PcmS16Le {
            scaled = Vec::new();
            scaled
                .try_reserve_exact(planar.len())
                .context("reserve bounded row for PCM16 peak attenuation")?;
            scaled.extend_from_slice(planar);
            attenuate_overload(&mut scaled)?;
            &scaled[..]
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
      channels: {channels}
      delivery: {delivery}
      prevent_clipping: {protect}
"#
        );
        ProgramAudio::bind(&parse(&source, Limits::default())?, "listen")
    }
    fn pcm(data: &[i16]) -> Vec<u8> {
        data.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    #[test]
    fn gains_and_frame_boundaries() -> anyhow::Result<()> {
        let mono = binding(1, false, false)?;
        assert_eq!(
            mono.encode(1, &[-2., -0.5, 0., 0.5, 2.])?,
            pcm(&[-32767, -16384, 0, 16384, 32767])
        );
        let mut buffered = binding(2, false, true)?;
        assert_eq!(buffered.encode(2, &[2., 1.])?, pcm(&[32767, 16384]));
        buffered.format.container = MediaContainer::Wav;
        assert_eq!(&buffered.encode(2, &[2., 1.])?[44..], pcm(&[32767, 16384]));
        let mut stream = binding(2, true, true)?;
        let first = stream.encode(2, &[1., 0.5])?;
        assert_eq!(first, pcm(&[30719, 15360]));
        let last = stream.encode(2, &[0.5, -1.])?;
        assert_eq!(
            stream.encode(2, &[1., 0.5, 0.5, -1.])?,
            [first, last].concat()
        );
        assert!(stream.encode(1, &[1.]).is_err());
        assert!(stream.encode(2, &[1.]).is_err());
        assert!(stream.encode(2, &[1., f32::NAN]).is_err());
        stream.format.encoding = MediaEncoding::PcmF32Le;
        assert_eq!(
            stream.encode(2, &[2., 3., 4., 5.])?,
            [2f32, 4., 3., 5.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        Ok(())
    }
}
