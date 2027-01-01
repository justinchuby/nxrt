//! A single audio view of a public program output.
use super::{assets::decode, check::error, *};
use crate::{MediaContainer, MediaDelivery, MediaEncoding, MetadataError};
use std::num::{NonZeroU16, NonZeroU32};

pub const CONTRACT: &str = "pkg.nxrt.audio@1";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Audio {
    pub output: String,
    pub container: MediaContainer,
    pub encoding: MediaEncoding,
    pub channels: NonZeroU16,
    pub sample_rate_hz: NonZeroU32,
    /// The waveform rate before buffered conversion. Defaults to the delivery rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_sample_rate_hz: Option<NonZeroU32>,
    pub delivery: MediaDelivery,
    #[serde(default)]
    pub prevent_clipping: bool,
}

impl Audio {
    /// Keep raw waveform execution available without a delivery driver.
    pub fn interface(&self, program: &str) -> Result<Interface, MetadataError> {
        let parameters =
            serde_json::from_value(serde_json::to_value(self).map_err(|e| error(e.to_string()))?)
                .map_err(|e| error(e.to_string()))?;
        Ok(Interface {
            program: Some(program.into()),
            programs: None,
            inputs: None,
            outputs: None,
            contract: Some(CONTRACT.into()),
            parameters: Some(parameters),
            requirement: Requirement::Optional,
        })
    }
    pub fn from_interface(
        view: &Interface,
        programs: &Names<Program>,
    ) -> Result<Self, MetadataError> {
        if view.contract.as_deref() != Some(CONTRACT) || view.programs.is_some() {
            return Err(error(format!("select a single program with {CONTRACT}")));
        }
        let program = view
            .program
            .as_ref()
            .and_then(|id| programs.get(id))
            .ok_or_else(|| error("program: bind a declared audio program"))?;
        let params = view
            .parameters
            .as_ref()
            .ok_or_else(|| error("parameters: declare the audio output and delivery format"))?;
        let audio: Self = decode(params, "parameters")?;
        let output = program.outputs.get(&audio.output).ok_or_else(|| {
            error(format!(
                "parameters.output: select a public waveform instead of {:?}",
                audio.output
            ))
        })?;
        if output.optional
            || output.dtype != Dtype::Float32
            || !matches!(output.shape.as_slice(), [_,Dim::Fixed(count),_] if *count==u64::from(audio.channels.get()))
        {
            return Err(error(format!(
                "parameters.channels: bind {:?} to required float32 [rows, {}, samples]",
                audio.output, audio.channels
            )));
        }
        if audio.delivery == MediaDelivery::Streaming
            && audio
                .source_sample_rate_hz
                .is_some_and(|source| source != audio.sample_rate_hz)
        {
            return Err(error(
                "parameters.source_sample_rate_hz: streaming requires the producer and delivery rates to match",
            ));
        }
        let family = match audio.delivery {
            MediaDelivery::Buffered => Family::Materialized,
            MediaDelivery::Streaming => Family::Revisions,
        };
        if output.family != family {
            return Err(error(format!(
                "parameters.delivery: select a {family:?} waveform for {:?} delivery",
                audio.delivery
            )));
        }
        if audio.container == MediaContainer::Wav
            && (audio.delivery != MediaDelivery::Buffered
                || audio.encoding != MediaEncoding::PcmS16Le)
        {
            return Err(error(
                "parameters.container: use buffered pcm_s16_le for WAV or select raw PCM",
            ));
        }
        if audio.container == MediaContainer::Wav
            && (audio.channels.get().checked_mul(2).is_none()
                || audio
                    .sample_rate_hz
                    .get()
                    .checked_mul(2 * u32::from(audio.channels.get()))
                    .is_none())
        {
            return Err(error(
                "parameters.sample_rate_hz: reduce the sample rate or channel count to fit WAV block alignment and byte rate",
            ));
        }
        Ok(audio)
    }
}
