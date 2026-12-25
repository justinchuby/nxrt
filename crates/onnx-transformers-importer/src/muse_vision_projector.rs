//! Original Muse visual adapter and language-space projection.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::activated_vision_adapter::ActivatedVisionAdapter,
    nn::{Activation, Linear},
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

const ENTRY: &str = "import_muse_vision_projector_checkpoint";
pub(crate) const GLIMMER: FamilyRegistration =
    FamilyRegistration::new("muse_glimmer").with_explicit_component(ENTRY);

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    out_hidden_size: Option<usize>,
    projector_hidden_size: Option<usize>,
    projector_hidden_act: Option<String>,
    text_config: Text,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
    rms_norm_eps: Option<f32>,
}

pub struct ImportedMuseVisionProjector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub input_width: usize,
    pub output_width: usize,
    pub dtype: DataType,
}

/// Import only the Muse Spark or Muse Glimmer post-vision projector.
/// Pass already encoded image or video rows as `image_features` in checkpoint dtype.
/// `projected_features` retains the same row order and has the source language width.
pub fn import_muse_vision_projector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMuseVisionProjector> {
    ensure!(
        options.context_limit.is_none(),
        "Muse vision projector has no text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let model_type = resolver::checkpoint_identity(&bytes)?.model_type;
    let (base, generation) = match model_type.as_str() {
        "muse_spark" => ("MuseSparkModel", "MuseSparkForConditionalGeneration"),
        "muse_glimmer" => ("MuseGlimmerModel", "MuseGlimmerForConditionalGeneration"),
        other => anyhow::bail!(
            "Muse vision projector requires muse_spark or muse_glimmer, got {other:?}; supply an original parent checkpoint"
        ),
    };
    let config: Config =
        serde_json::from_slice(&bytes).context("read the original Muse vision projector config")?;
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == base || name == generation)),
        "Muse vision projector expects {base} or {generation}, got {:?}",
        config.architectures
    );
    let input_width = config.out_hidden_size.unwrap_or(6144);
    let hidden = config.projector_hidden_size.unwrap_or(4096);
    let output_width = config.text_config.hidden_size;
    ensure!(
        [input_width, hidden, output_width]
            .into_iter()
            .all(|n| n > 0 && i64::try_from(n).is_ok()),
        "Muse vision projector requires positive Int64 widths; got vision={input_width}, projector={hidden}, text={output_width}"
    );
    let epsilon = config.text_config.rms_norm_eps.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "Muse vision projector requires finite positive text RMS epsilon, got {epsilon}"
    );
    let activation = match config.projector_hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "silu" | "swish" => Activation::Silu,
        "relu" => Activation::Relu,
        other => anyhow::bail!(
            "unsupported Muse projector_hidden_act={other:?}; restore a supported source activation"
        ),
    };
    let declared = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut namespaces = ["", "model."].into_iter().filter(|prefix| {
        let key = format!("{prefix}vision_adapter.fc1.weight");
        source.tensors().any(|(name, _)| name == key)
    });
    let (Some(prefix), None) = (namespaces.next(), namespaces.next()) else {
        anyhow::bail!(
            "Muse projector requires exactly one original vision_adapter.fc1.weight namespace; restore a single source layout"
        );
    };
    let path = |role| format!("{prefix}{role}");
    let mut roles = Roles::new(&source, &path("vision_adapter.fc1.weight"), declared)?;
    let adapter = path("vision_adapter.");
    let projection = path("vision_projection.");
    roles
        .source
        .retain(|name, _| name.starts_with(&adapter) || name.starts_with(&projection));
    let dtype = roles.dtype;
    ensure!(
        matches!(dtype, DataType::Float32 | DataType::BFloat16),
        "Muse vision projector needs original Float32 or BFloat16 weights, got {dtype:?}; do not retype checkpoint tensors"
    );
    let mut linear = |name, out, inp| -> Result<Linear> {
        let weight = roles.take_parameter(&path(name), &[out, inp])?;
        Ok(Linear::new(weight, None, DataType::Float32)?)
    };
    let projector = ActivatedVisionAdapter {
        adapter: [
            linear("vision_adapter.fc1.weight", hidden, input_width)?,
            linear("vision_adapter.fc2.weight", hidden, hidden)?,
        ],
        projection: linear("vision_projection.weight", output_width, hidden)?,
        activation,
        epsilon,
        dtype,
    };
    ensure!(
        roles.source.is_empty(),
        "unexpected Muse projector tensor {:?}; restore the original bias-free adapter",
        roles.source.keys().next()
    );
    let graph = projector.build(options.graph_limits)
        .context("build the standard ONNX Muse vision projector; check the original adapter and projection geometry")?;
    let (artifact, weights) = bind_component(
        "muse_vision_projector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMuseVisionProjector {
        graph: artifact.into_parts().0,
        weights,
        input_width,
        output_width,
        dtype,
    })
}
