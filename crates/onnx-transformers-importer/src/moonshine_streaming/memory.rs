use super::{Config, read_config};
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::positioned_memory::PositionedMemory, nn::Linear};
use std::{path::Path, sync::Arc};

const POSITIONS: &str = "pos_emb.weight";

pub struct ImportedMoonshineStreamingMemory {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_audio_frames: usize,
    pub input_width: usize,
    pub output_width: usize,
}

/// Import decoder cross-attention memory preparation from a Float32 Moonshine Streaming checkpoint.
/// Feed fresh `encoder_hidden_states` of shape `[batch, audio_frames, input_width]`.
/// The output does not contain a KV cache; prepare it once per encoded waveform.
pub fn import_moonshine_streaming_memory_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMoonshineStreamingMemory> {
    ensure!(
        options.context_limit.is_none(),
        "Moonshine Streaming cross-attention memory has no text context_limit; omit that option"
    );
    let config = read_config(directory)?;
    let [frames, width, output] = memory_geometry(&config)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = decoder_roles(&source)?;
    let builder = bind_memory(&mut roles, frames, width, output)?;
    let graph = builder
        .build(options.graph_limits)
        .context("build the Moonshine Streaming acoustic position and width bridge")?;
    let (artifact, weights) = bind_component(
        "moonshine_streaming_memory",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMoonshineStreamingMemory {
        graph: artifact.into_parts().0,
        weights,
        max_audio_frames: frames,
        input_width: width,
        output_width: output,
    })
}

pub(super) fn memory_geometry(config: &Config) -> Result<[usize; 3]> {
    ensure!(
        config.model_type == "moonshine_streaming",
        "Moonshine Streaming cross-attention memory needs the parent checkpoint containing decoder weights"
    );
    let encoder = config
        .encoder_config
        .as_ref()
        .context("Moonshine Streaming parent needs its original encoder_config")?;
    ensure!(
        encoder
            .model_type
            .as_deref()
            .is_none_or(|kind| kind == "moonshine_streaming_encoder"),
        "Moonshine Streaming encoder_config must describe moonshine_streaming_encoder"
    );
    let width = encoder.hidden_size.unwrap_or(320);
    let output = config.hidden_size.unwrap_or(320);
    let frames = config.max_position_embeddings.unwrap_or(4096);
    ensure!(
        [width, output, frames]
            .into_iter()
            .all(|x| x > 0 && i64::try_from(x).is_ok()),
        "Moonshine Streaming encoder width {width}, decoder width {output}, and position count {frames} must be positive ONNX Int64 dimensions"
    );
    Ok([frames, width, output])
}

pub(super) fn decoder_roles(source: &AdmittedSafeTensors) -> Result<Roles<'_>> {
    let bare = source
        .tensors()
        .any(|(key, _)| key == "decoder.pos_emb.weight");
    let wrapped = source
        .tensors()
        .any(|(key, _)| key == "model.decoder.pos_emb.weight");
    ensure!(
        bare != wrapped,
        "Moonshine Streaming requires exactly one original decoder position namespace, under decoder. or model.decoder."
    );
    Roles::in_namespace(
        source,
        if bare { "decoder." } else { "model.decoder." },
        POSITIONS,
        Some(DataType::Float32),
    )
}

pub(super) fn bind_memory(
    roles: &mut Roles<'_>,
    frames: usize,
    input: usize,
    output: usize,
) -> Result<PositionedMemory> {
    let positions = roles.take_parameter(POSITIONS, &[frames, input])?;
    let projection = if input == output {
        None
    } else {
        Some(Linear::new(
            roles.take_parameter("proj.weight", &[output, input])?,
            None,
            DataType::Float32,
        )?)
    };
    if let Some(role) = roles
        .source
        .keys()
        .find(|k| k.starts_with("proj.") || k.starts_with("pos_emb."))
    {
        anyhow::bail!(
            "unexpected Moonshine Streaming memory tensor {role:?}; restore the weights matching the encoder and decoder widths"
        );
    }
    Ok(PositionedMemory {
        positions,
        projection,
    })
}
