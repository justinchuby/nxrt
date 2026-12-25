use super::{AUDIO, Envelope, PARENT_TYPE, open_component};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::mel_transformer_encoder::projector::{MaskedAudioProjector, ReadoutFrames},
    nn::{Activation, LayerNorm, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const LEGACY: &str = "model.vq_adaptor.layers.";

#[derive(Deserialize)]
struct Config {
    #[serde(flatten)]
    envelope: Envelope,
    text_config: Text,
    audio_merge_size: Option<NonZeroUsize>,
    projector_bias: Option<bool>,
    projector_hidden_act: Option<String>,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: NonZeroUsize,
    rms_norm_eps: Option<f32>,
}

pub struct ImportedMossAudioProjector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub merge_size: NonZeroUsize,
}

/// Import MOSS's audio-frame merge and projector in original checkpoint precision.
/// Feed untrimmed encoder rows and the original Int64 mel prefix mask for each
/// chunk, in source sample/chunk order. Outputs contain only the valid groups.
pub fn import_moss_transcribe_diarize_projector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMossAudioProjector> {
    ensure!(
        options.context_limit.is_none(),
        "MOSS audio projector does not take a text context_limit; provide a complete encoded chunk and its mel mask"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read the original MOSS projector and audio geometry")?;
    ensure!(
        cfg.envelope.audio.model_type == PARENT_TYPE,
        "MOSS projector requires the original parent config"
    );
    let (audio, declared, _) = cfg.envelope.audio_config()?;
    ensure!(
        audio.model_type == AUDIO,
        "MOSS projector requires the original audio_config"
    );
    ensure!(
        cfg.projector_hidden_act
            .as_deref()
            .is_none_or(|a| a == "silu"),
        "MOSS audio projector requires the released SiLU activation"
    );
    let merge = cfg
        .audio_merge_size
        .unwrap_or(NonZeroUsize::new(4).unwrap());
    let positions = audio.max_source_positions;
    let mel_frames = positions
        .checked_mul(2)
        .and_then(NonZeroUsize::new)
        .filter(|n| i64::try_from(n.get()).is_ok())
        .context("MOSS max_source_positions must give a positive Int64 mel window")?;
    ensure!(
        positions.is_multiple_of(merge.get()),
        "MOSS audio_merge_size {merge} must divide max_source_positions {positions}; restore the original window geometry"
    );
    let merged = audio
        .hidden_size
        .checked_mul(merge.get())
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .context("MOSS merged audio width must be a positive Int64 extent")?;
    let out = cfg.text_config.hidden_size.get();
    let epsilon = cfg.text_config.rms_norm_eps.unwrap_or(1e-6);
    ensure!(
        i64::try_from(out).is_ok() && epsilon.is_finite() && epsilon > 0.,
        "MOSS projector requires an Int64-sized text width and a positive finite rms_norm_eps; got {out}, {epsilon}"
    );
    let bias = cfg.projector_bias.unwrap_or(true);
    let candidates = [
        ("model.multi_modal_projector.", "linear_1.weight"),
        ("multi_modal_projector.", "linear_1.weight"),
        (LEGACY, "0.weight"),
    ];
    let (source, prefix) = open_component(directory, admission.clone(), &candidates)?;
    let [up, down, norm] = if prefix == LEGACY {
        ["0", "2", "3"]
    } else {
        ["linear_1", "linear_2", "norm"]
    };
    let mut roles = Roles::new(&source, &format!("{prefix}{up}.weight"), declared)?;
    let dtype = roles.dtype;
    let mut bind = |stem, width| -> Result<Linear> {
        let stem = format!("{prefix}{stem}");
        Ok(Linear::new(
            roles.take_parameter(&format!("{stem}.weight"), &[out, width])?,
            bias.then(|| roles.take_parameter(&format!("{stem}.bias"), &[out]))
                .transpose()?,
            dtype,
        )?)
    };
    let up = bind(up, merged)?;
    let down = bind(down, out)?;
    let norm = LayerNorm::new(
        roles.take_parameter(&format!("{prefix}{norm}.weight"), &[out])?,
        Some(roles.take_parameter(&format!("{prefix}{norm}.bias"), &[out])?),
        epsilon,
        dtype,
    )?;
    ensure!(
        !roles.source.keys().any(|name| name.starts_with(prefix)),
        "MOSS projector contains unused tensors in {prefix}; restore matching projector_bias and original weights"
    );
    let graph = MaskedAudioProjector {
        mel_frames,
        frames: ReadoutFrames::Merge(merge),
        dtype,
        up,
        down,
        activation: Activation::Silu,
        norm: Some(norm),
    }
    .build(options.graph_limits)
    .context("build the MOSS chunk projector with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "moss_audio_projector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMossAudioProjector {
        graph: artifact.into_parts().0,
        weights,
        dtype,
        merge_size: merge,
    })
}
