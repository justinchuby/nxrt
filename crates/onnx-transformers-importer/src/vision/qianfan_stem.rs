use super::{
    Size,
    qianfan_projector::{bind_projector, open_visual_shard, role_keys, roles as projector_roles},
    square_patch_grid,
};
use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::clip::{
    raster_patch_stem::RasterPatchStem,
    scaled_patch_encoder::{ScaledPatchAttention, ScaledPatchBlock, ScaledPatchEncoder},
};
use nxrt_mobius::{
    models::grid_rotary_vision::GridRotaryActivation,
    nn::{Activation, LayerNorm, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const PREFIX: &str = "vision_model.embeddings.";
const BLOCKS: &str = "vision_model.encoder.layers.";
const REQUIRED: [&str; 4] = [
    "patch_embedding.weight",
    "patch_embedding.bias",
    "class_embedding",
    "position_embedding",
];

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    force_image_size: Option<usize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Vision {
    model_type: String,
    hidden_size: NonZeroUsize,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    num_channels: Option<NonZeroUsize>,
    use_absolute_position_embeddings: Option<bool>,
    use_mask_token: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    num_hidden_layers: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
    layer_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    norm_type: Option<String>,
    qkv_bias: Option<bool>,
    attention_bias: Option<bool>,
    use_qk_norm: Option<bool>,
    use_mean_pooling: Option<bool>,
}

pub struct ImportedQianfanOcrStem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_size: NonZeroUsize,
    pub dtype: DataType,
}

#[derive(Clone, Copy)]
enum Output {
    Stem,
    Encoded,
    Projected,
}

/// Import the original Qianfan OCR patch convolution, class token and position table.
/// Pass normalized Float32 `pixel_values` at training resolution in NCHW order.
/// `patch_embeddings` contains the class token followed by raster patch rows.
pub fn import_qianfan_ocr_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedQianfanOcrStem> {
    import_visual(directory, admission, options, Output::Stem)
}

/// Import the fixed-grid Qianfan OCR stem and packed-QKV transformer.
/// Pass normalized Float32 NCHW tiles. `image_features` skips the class token
/// and feeds the standalone projector; `last_hidden_state` includes it.
pub fn import_qianfan_ocr_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedQianfanOcrStem> {
    import_visual(directory, admission, options, Output::Encoded)
}

/// Import normalized fixed-resolution tiles directly to language-width features.
/// The output, `projected_features`, excludes the class token and retains the
/// raster order of the original v2 spatial merge.
pub fn import_qianfan_ocr_projected_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedQianfanOcrStem> {
    import_visual(directory, admission, options, Output::Projected)
}

fn import_visual(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    output: Output,
) -> Result<ImportedQianfanOcrStem> {
    ensure!(
        options.context_limit.is_none(),
        "Qianfan OCR patch stem does not take a language context_limit; provide a native tile"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "qianfan_ocr",
        "Qianfan OCR patch stem requires the original qianfan_ocr parent config"
    );
    let cfg: Config =
        serde_json::from_slice(&bytes).context("read Qianfan OCR patch stem geometry")?;
    let v = cfg.vision_config;
    let channels = v.num_channels.map_or(3, NonZeroUsize::get);
    ensure!(
        cfg.architectures
            .as_deref()
            .is_none_or(|a| a == ["QianfanOCRModel"] || a == ["QianfanOCRForConditionalGeneration"])
            && v.model_type == "qianfan_ocr_vision"
            && channels == 3
            && v.use_absolute_position_embeddings != Some(false)
            && v.use_mask_token != Some(true),
        "Qianfan OCR patch stem requires the original unmasked RGB vision config with a class token and learned positions"
    );
    let default_size = Size::Scalar(cfg.force_image_size.unwrap_or(448));
    let (image, patch, tokens) = square_patch_grid(
        "Qianfan OCR patch stem",
        v.image_size.as_ref().unwrap_or(&default_size),
        v.patch_size.as_ref().unwrap_or(&Size::Scalar(14)),
        Some(channels),
        1,
    )?;
    ensure!(
        cfg.force_image_size.is_none_or(|n| n == image),
        "Qianfan OCR force_image_size disagrees with vision image_size {image}; use the original crop geometry"
    );
    let dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(declared_dtype(
        cfg.dtype.as_deref(),
        cfg.torch_dtype.as_deref(),
    )?);
    let geometry = (!matches!(output, Output::Stem))
        .then(|| EncoderGeometry::resolve(&v, tokens))
        .transpose()?;
    let projected = matches!(output, Output::Projected);
    let (source, projector_names) = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Qianfan OCR SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read original Qianfan OCR SafeTensors index")?;
        let mut keys = REQUIRED.map(|key| format!("{PREFIX}{key}")).to_vec();
        if geometry.is_some() {
            keys.extend(
                index
                    .weight_map
                    .keys()
                    .filter(|key| key.starts_with(BLOCKS))
                    .cloned(),
            );
        }
        let names = projected
            .then(|| projector_roles(|key| index.weight_map.contains_key(key)))
            .transpose()?;
        if let Some(names) = names {
            keys.extend(role_keys(names));
        }
        let source = open_visual_shard(directory, &index, &keys, admission.clone())?;
        if geometry.is_some() {
            for (key, _) in source.tensors().filter(|(key, _)| key.starts_with(BLOCKS)) {
                ensure!(
                    index.weight_map.contains_key(key),
                    "Qianfan OCR visual tensor {key:?} is absent from the weight index; restore the original index"
                );
            }
        }
        (source, names)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let names = projected
            .then(|| projector_roles(|key| source.tensors().any(|(name, _)| name == key)))
            .transpose()?;
        (source, names)
    };
    let mut roles = Roles::in_namespace(&source, PREFIX, REQUIRED[0], dtype)?;
    let dtype = roles.dtype;
    let hidden = v.hidden_size.get();
    let patch_weight = roles.take_parameter(REQUIRED[0], &[hidden, channels, patch, patch])?;
    let patch_bias = roles.take_parameter(REQUIRED[1], &[hidden])?;
    let class_token = roles.take_parameter(REQUIRED[2], &[1, 1, hidden])?;
    let positions = roles.take_parameter(REQUIRED[3], &[1, tokens, hidden])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Qianfan OCR patch stem tensor {:?}; restore the four original embedding weights",
        roles.source.keys().next()
    );
    let image_size = NonZeroUsize::new(image).context("Qianfan OCR needs a nonempty image grid")?;
    let stem = RasterPatchStem {
        image_size,
        channels,
        hidden,
        dtype,
        patch_size: NonZeroUsize::new(patch).context("Qianfan OCR needs a nonempty patch size")?,
        patch_weight,
        patch_bias: Some(patch_bias),
        class_token: Some(class_token),
        positions,
        pre_norm: None,
    };
    let (component, graph) = if let Some(geometry) = geometry {
        ensure!(
            !source
                .tensors()
                .any(|(key, _)| key.starts_with("vision_model.layernorm.")),
            "Qianfan OCR fixed-grid route does not use a terminal LayerNorm; restore the original released config and weights"
        );
        let encoder = geometry.bind(&source, v.hidden_size, dtype)?;
        if let Some(names) = projector_names {
            let projector = bind_projector(&bytes, &source, names)?;
            (
                "qianfan_ocr_projected_vision",
                encoder
                    .build_projected_raster(&stem, &projector, options.graph_limits)
                    .context("build the combined Qianfan OCR encoder and projector")?,
            )
        } else {
            (
                "qianfan_ocr_vision",
                encoder.build_raster(&stem, options.graph_limits).context(
                    "build the Qianfan OCR packed-QKV transformer with standard ONNX opset 29",
                )?,
            )
        }
    } else {
        (
            "qianfan_ocr_stem",
            stem.build(options.graph_limits)
                .context("build the Qianfan OCR patch stem with standard ONNX opset 29")?,
        )
    };
    let (artifact, weights) = bind_component(
        component,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedQianfanOcrStem {
        graph: artifact.into_parts().0,
        weights,
        image_size,
        dtype,
    })
}

struct EncoderGeometry {
    depth: usize,
    heads: NonZeroUsize,
    intermediate: usize,
    epsilon: f32,
    qkv: usize,
}

impl EncoderGeometry {
    fn resolve(v: &Vision, tokens: usize) -> Result<Self> {
        let depth = v
            .num_hidden_layers
            .context("Qianfan OCR vision requires num_hidden_layers")?
            .get();
        let heads = v
            .num_attention_heads
            .context("Qianfan OCR vision requires num_attention_heads")?;
        let intermediate = v
            .intermediate_size
            .context("Qianfan OCR vision requires intermediate_size")?
            .get();
        let epsilon = v.layer_norm_eps.unwrap_or(1e-6);
        ensure!(
            depth <= 512
                && v.hidden_size.get().is_multiple_of(heads.get())
                && i64::try_from(intermediate).is_ok()
                && epsilon.is_finite()
                && epsilon > 0.
                && v.hidden_act.as_deref().is_none_or(|a| a == "gelu")
                && v.norm_type.as_deref().is_none_or(|n| n == "layer_norm")
                && v.use_qk_norm != Some(true)
                && v.use_mean_pooling != Some(false)
                && v.qkv_bias != Some(false)
                && v.attention_bias != Some(false),
            "Qianfan OCR vision requires valid head geometry and the released biased QKV, pre-LayerNorm, exact GELU profile without Q/K or terminal normalization"
        );
        ensure!(
            tokens
                .checked_mul(tokens)
                .and_then(|n| n.checked_mul(heads.get()))
                .is_some_and(|n| n <= 64 * 1024 * 1024),
            "Qianfan OCR grid with {tokens} tokens and {heads} heads exceeds the per-tile dense attention bound"
        );
        let qkv = v
            .hidden_size
            .get()
            .checked_mul(3)
            .filter(|&w| i64::try_from(w).is_ok())
            .context("Qianfan OCR packed QKV width must fit Int64")?;
        Ok(Self {
            depth,
            heads,
            intermediate,
            epsilon,
            qkv,
        })
    }

    fn bind(
        &self,
        source: &AdmittedSafeTensors,
        hidden: NonZeroUsize,
        dtype: DataType,
    ) -> Result<ScaledPatchEncoder> {
        let h = hidden.get();
        let mut roles = Roles::in_namespace(source, BLOCKS, "0.attn.qkv.weight", Some(dtype))?;
        let mut blocks = Vec::with_capacity(self.depth);
        for i in 0..self.depth {
            let norm = |r: &mut Roles<'_>, name| -> Result<_> {
                Ok(LayerNorm::new(
                    r.take_parameter(&format!("{i}.{name}.weight"), &[h])?,
                    Some(r.take_parameter(&format!("{i}.{name}.bias"), &[h])?),
                    self.epsilon,
                    DataType::Float32,
                )?)
            };
            let affine = |r: &mut Roles<'_>, name, out, inp| -> Result<_> {
                Ok(Linear::new(
                    r.take_parameter(&format!("{i}.{name}.weight"), &[out, inp])?,
                    Some(r.take_parameter(&format!("{i}.{name}.bias"), &[out])?),
                    DataType::Float32,
                )?)
            };
            blocks.push(ScaledPatchBlock {
                attention_norm: norm(&mut roles, "norm1")?,
                qkv: affine(&mut roles, "attn.qkv", self.qkv, h)?,
                attention_out: affine(&mut roles, "attn.proj", h, h)?,
                attention_scale: roles.take_parameter(&format!("{i}.ls1"), &[h])?,
                ffn_norm: norm(&mut roles, "norm2")?,
                ffn_up: affine(&mut roles, "mlp.fc1", self.intermediate, h)?,
                ffn_down: affine(&mut roles, "mlp.fc2", h, self.intermediate)?,
                ffn_scale: roles.take_parameter(&format!("{i}.ls2"), &[h])?,
            });
        }
        ensure!(
            roles.source.is_empty(),
            "unexpected Qianfan OCR vision block tensor {:?}; restore the original packed-QKV weights",
            roles.source.keys().next()
        );
        Ok(ScaledPatchEncoder {
            hidden,
            heads: self.heads,
            dtype,
            attention: ScaledPatchAttention::Eager,
            activation: GridRotaryActivation::Standard(Activation::GeluErf),
            blocks,
        })
    }
}
