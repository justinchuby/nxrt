use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component,
    config::declared_dtype,
    open_checkpoint_weights,
    resolver::checkpoint_identity,
    vision::{Size, vision_config},
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::fourier_sparse_prompts::FourierSparsePrompts;
pub use nxrt_mobius::models::fourier_sparse_prompts::SparsePrompts as Sam3TrackerSparsePrompts;
use serde::Deserialize;
use std::{path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    prompt_encoder_config: Option<PromptConfig>,
}

#[derive(Default, Deserialize)]
struct PromptConfig {
    model_type: Option<String>,
    auto_map: Option<serde_json::Value>,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    hidden_size: Option<usize>,
    num_point_embeddings: Option<usize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedSam3TrackerPrompts {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_side: usize,
    pub grid_side: usize,
    pub width: usize,
}

/// Import sparse tracker prompts without a mask input. Use pixel-space
/// points `[batch, sets, points, 2]`, labels `[batch, sets, points]`,
/// and/or pixel-space corner boxes `[batch, sets, 4]`.
pub fn import_sam3_tracker_prompts_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    prompts: Sam3TrackerSparsePrompts,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerPrompts> {
    let bytes = vision_config(directory, options)?;
    ensure!(
        checkpoint_identity(&bytes)?.model_type == "sam3_tracker",
        "SAM3 tracker prompts require a built-in Sam3TrackerModel checkpoint"
    );
    let config: Config =
        serde_json::from_slice(&bytes).context("read SAM3 tracker prompt config")?;
    let prompt = config.prompt_encoder_config.unwrap_or_default();
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == "Sam3TrackerModel"))
            && prompt
                .model_type
                .as_deref()
                .is_none_or(|name| matches!(name, "" | "sam3_tracker_prompt_encoder"))
            && prompt.auto_map.is_none(),
        "SAM3 tracker prompts require the original built-in tracker and prompt encoder configs"
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let prompt_dtype = declared_dtype(prompt.dtype.as_deref(), prompt.torch_dtype.as_deref())?;
    ensure!(
        [dtype, prompt_dtype]
            .into_iter()
            .flatten()
            .all(|d| d == DataType::Float32),
        "SAM3 tracker prompts require original Float32 weights, got model dtype {dtype:?} and prompt dtype {prompt_dtype:?}"
    );
    let image_side = square(prompt.image_size, 1008, "image_size")?;
    let patch = square(prompt.patch_size, 14, "patch_size")?;
    ensure!(
        patch <= image_side,
        "SAM3 tracker patch_size={patch} exceeds image_size={image_side}; restore the original geometry"
    );
    let grid_side = image_side / patch;
    let width = prompt.hidden_size.unwrap_or(256);
    let labels = prompt.num_point_embeddings.unwrap_or(4);
    ensure!(
        width > 0
            && width.is_multiple_of(2)
            && labels >= 4
            && [width, labels]
                .into_iter()
                .all(|x| i64::try_from(x).is_ok()),
        "SAM3 tracker needs positive even hidden_size and at least four point embeddings within ONNX Int64"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let namespaces = ["prompt_encoder.", "tracker_model.prompt_encoder."];
    let mut present = [false; 2];
    for (key, _) in source.tensors() {
        for (seen, namespace) in present.iter_mut().zip(namespaces) {
            *seen |= key.starts_with(namespace);
        }
    }
    let namespace = match present {
        [true, false] => namespaces[0],
        [false, true] => namespaces[1],
        _ => anyhow::bail!(
            "SAM3 tracker prompts require exactly one original prompt_encoder namespace (canonical/wrapped presence: {present:?}); restore a complete, unmixed checkpoint"
        ),
    };
    let mut roles = Roles::in_namespace(
        &source,
        namespace,
        "point_embed.weight",
        Some(DataType::Float32),
    )?;
    let component = FourierSparsePrompts {
        image_side,
        grid_side,
        width,
        fourier: roles.take_parameter("shared_embedding.positional_embedding", &[2, width / 2])?,
        labels: roles.take_parameter("point_embed.weight", &[labels, width])?,
        not_a_point: roles.take_parameter("not_a_point_embed.weight", &[1, width])?,
        no_mask: roles.take_parameter("no_mask_embed.weight", &[1, width])?,
    };
    if let Some(key) = roles
        .source
        .keys()
        .find(|key| !key.starts_with("mask_embed."))
    {
        anyhow::bail!(
            "unexpected SAM3 tracker prompt tensor {namespace}{key}; restore the original sparse prompt weights"
        );
    }
    let graph = component
        .build(prompts, options.graph_limits)
        .context("build SAM3 tracker sparse prompt embeddings")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_prompts",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerPrompts {
        graph: artifact.into_parts().0,
        weights,
        image_side,
        grid_side,
        width,
    })
}

fn square(size: Option<Size>, default: usize, field: &str) -> Result<usize> {
    let [h, w] = match size {
        None => [default; 2],
        Some(Size::Scalar(n)) => [n; 2],
        Some(Size::Pair(dims)) => dims,
    };
    ensure!(
        h == w && h > 0 && i64::try_from(h).is_ok(),
        "SAM3 tracker {field}={h}x{w} must be square, positive, and within ONNX Int64"
    );
    Ok(h)
}
