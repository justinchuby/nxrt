use super::{
    Size, square_patch_grid,
    step3p7_projector::{ProjectorGeometry, validate_auto_map},
};
use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        clip::{
            raster_patch_stem::RasterPatchStem,
            scaled_patch_encoder::{ScaledPatchAttention, ScaledPatchBlock, ScaledPatchEncoder},
        },
        grid_rotary_vision::GridRotaryActivation,
    },
    nn::{LayerNorm, Linear},
};
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

const PREFIX: &str = "vision_model.";
const BLOCKS: &str = "vision_model.transformer.resblocks.";
const REQUIRED: [&str; 4] = [
    "conv1.weight",
    "positional_embedding",
    "ln_pre.weight",
    "ln_pre.bias",
];

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    auto_map: Option<BTreeMap<String, String>>,
}

#[derive(Deserialize)]
struct Vision {
    model_type: String,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    #[serde(alias = "width")]
    hidden_size: Option<NonZeroUsize>,
    num_channels: Option<NonZeroUsize>,
    use_cls_token: Option<bool>,
    ues_cls_token: Option<bool>,
    use_ln_pre: Option<bool>,
    use_abs_posemb: Option<bool>,
    layer_norm_eps: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    layers: Option<NonZeroUsize>,
    heads: Option<NonZeroUsize>,
    mlp_ratio: Option<f64>,
    use_ln_post: Option<bool>,
    use_rope2d: Option<bool>,
    rope_theta: Option<f32>,
    rope_theta_rescale_factor: Option<f32>,
    hidden_act: Option<String>,
    pool_type: Option<String>,
    output_dim: Option<NonZeroUsize>,
}

pub struct ImportedStep3p7Stem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_size: usize,
    pub dtype: DataType,
}

#[derive(Clone, Copy)]
enum Output {
    Stem,
    Encoded,
    Projected,
}

/// Import Step 3.7 Flash's native-resolution patch stem, absolute position
/// table and pre-LayerNorm. Pass normalized Float32 NCHW `pixel_values`.
/// `patch_embeddings` contains only raster patch rows in checkpoint dtype.
pub fn import_step3p7_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedStep3p7Stem> {
    import_visual(directory, admission, options, Output::Stem)
}

/// Import the original native-resolution Step 3.7 Flash image transformer.
/// Pass normalized Float32 NCHW `pixel_values`. The class-free
/// `image_features` output feeds the standalone stride-2 projector.
pub fn import_step3p7_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedStep3p7Stem> {
    import_visual(directory, admission, options, Output::Encoded)
}

/// Import Step 3.7 Flash's native-resolution vision encoder and downsampling
/// projector as one graph, from normalized NCHW `pixel_values` to `projected_features`.
pub fn import_step3p7_projected_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedStep3p7Stem> {
    import_visual(directory, admission, options, Output::Projected)
}

fn import_visual(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    output: Output,
) -> Result<ImportedStep3p7Stem> {
    ensure!(
        options.context_limit.is_none(),
        "Step3.7 patch stem does not take a language context_limit; provide a native tile"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg: Config =
        serde_json::from_slice(&bytes).context("read the original Step3.7 vision stem config")?;
    let v = cfg.vision_config;
    let channels = v.num_channels.map_or(3, NonZeroUsize::get);
    ensure!(
        cfg.model_type == "step3p7"
            && v.model_type == "perception_encoder"
            && channels == 3
            && cfg
                .architectures
                .as_deref()
                .is_none_or(|a| a == ["Step3p7ForConditionalGeneration"] || a == ["Step3p7Model"])
            && v.use_cls_token.or(v.ues_cls_token) != Some(true)
            && v.use_ln_pre != Some(false)
            && v.use_abs_posemb != Some(false),
        "Step3.7 patch stem requires the original RGB perception encoder with pre-LayerNorm and absolute positions but no class token"
    );
    validate_auto_map(cfg.auto_map.as_ref())?;
    let (image, patch, rows) = square_patch_grid(
        "Step3.7 patch stem",
        v.image_size.as_ref().unwrap_or(&Size::Scalar(728)),
        v.patch_size.as_ref().unwrap_or(&Size::Scalar(14)),
        Some(channels),
        0,
    )?;
    let h = v.hidden_size.map_or(1536, NonZeroUsize::get);
    let epsilon = v.layer_norm_eps.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "Step3.7 layer_norm_eps must be finite and positive, got {epsilon}"
    );
    let dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(declared_dtype(
        cfg.dtype.as_deref(),
        cfg.torch_dtype.as_deref(),
    )?);
    let geometry = (!matches!(output, Output::Stem))
        .then(|| EncoderGeometry::resolve(&v, h, rows))
        .transpose()?;
    let projector = matches!(output, Output::Projected)
        .then(|| ProjectorGeometry::read(&bytes))
        .transpose()?;
    let mut keys = REQUIRED.map(|key| format!("{PREFIX}{key}")).to_vec();
    if let Some(g) = &geometry {
        keys.extend(
            (0..g.depth).flat_map(|i| BLOCK_ROLES.map(|role| format!("{BLOCKS}{i}.{role}"))),
        );
    }
    let (source, names) = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Step3.7 SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Step3.7 SafeTensors index")?;
        let names = projector
            .as_ref()
            .map(|p| p.layout(|key| index.weight_map.contains_key(key)))
            .transpose()?;
        if let (Some(p), Some(names)) = (&projector, names) {
            keys.extend(p.keys(names));
        }
        let source = index.open_selected(directory, keys.iter().map(String::as_str), admission.clone())
            .context("open original Step3.7 vision weights; restore the original visual shards named by the index")?;
        (source, names)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let names = projector
            .as_ref()
            .map(|p| p.layout(|key| source.tensors().any(|(name, _)| name == key)))
            .transpose()?;
        (source, names)
    };
    let mut roles = Roles::in_namespace(&source, PREFIX, REQUIRED[0], dtype)?;
    let dtype = roles.dtype;
    ensure!(
        !roles.source.contains_key("conv1.bias") && !roles.source.contains_key("class_embedding"),
        "Step3.7 patch stem needs the original biasless patch convolution and no class embedding"
    );
    let patch_weight = roles.take_parameter(REQUIRED[0], &[h, channels, patch, patch])?;
    let positions = roles.take_parameter(REQUIRED[1], &[rows, h])?;
    let pre_norm = LayerNorm::new(
        roles.take_parameter(REQUIRED[2], &[h])?,
        Some(roles.take_parameter(REQUIRED[3], &[h])?),
        epsilon,
        DataType::Float32,
    )?;
    let stem = RasterPatchStem {
        image_size: NonZeroUsize::new(image).context("Step3.7 needs a nonempty image grid")?,
        channels,
        hidden: h,
        dtype,
        patch_size: NonZeroUsize::new(patch).context("Step3.7 needs a nonempty patch size")?,
        patch_weight,
        patch_bias: None,
        class_token: None,
        positions,
        pre_norm: Some(pre_norm),
    };
    let (component, graph) = if let Some(g) = geometry {
        ensure!(
            !roles.source.keys().any(|key| key.starts_with("ln_post.")),
            "Step3.7 released vision expects no terminal LayerNorm; restore the original visual config"
        );
        let encoder = g.bind(&source, h, epsilon, dtype)?;
        if let Some((projector, names)) = projector.zip(names) {
            let projector = projector.bind(&source, names)?;
            (
                "step3p7_projected_vision",
                encoder
                    .build_conv_projected_raster(&stem, &projector, options.graph_limits)
                    .context("build the combined Step3.7 vision encoder and projector")?,
            )
        } else {
            (
            "step3p7_vision",
            encoder.build_raster(&stem, options.graph_limits).context(
                "build Step3.7 interleaved axial vision transformer with standard ONNX opset 29",
            )?,
        )
        }
    } else {
        (
            "step3p7_stem",
            stem.build(options.graph_limits)
                .context("build the Step3.7 patch stem with standard ONNX opset 29")?,
        )
    };
    let (artifact, weights) = bind_component(
        component,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedStep3p7Stem {
        graph: artifact.into_parts().0,
        weights,
        image_size: image,
        dtype,
    })
}

const BLOCK_ROLES: [&str; 14] = [
    "ln_1.weight",
    "ln_1.bias",
    "attn.in_proj_weight",
    "attn.in_proj_bias",
    "attn.out_proj.weight",
    "attn.out_proj.bias",
    "ls_1.gamma",
    "ln_2.weight",
    "ln_2.bias",
    "mlp.c_fc.weight",
    "mlp.c_fc.bias",
    "mlp.c_proj.weight",
    "mlp.c_proj.bias",
    "ls_2.gamma",
];

struct EncoderGeometry {
    depth: usize,
    heads: NonZeroUsize,
    inner: usize,
    qkv: usize,
    theta: f32,
}

impl EncoderGeometry {
    fn resolve(v: &Vision, hidden: usize, rows: usize) -> Result<Self> {
        let depth = v.layers.map_or(47, NonZeroUsize::get);
        let heads = v.heads.unwrap_or(NonZeroUsize::new(16).unwrap());
        let theta = v.rope_theta.unwrap_or(10_000.);
        let inner = (hidden as f64 * v.mlp_ratio.unwrap_or(8960. / 1536.)).trunc();
        ensure!(
            depth <= 512
                && hidden.is_multiple_of(heads.get())
                && (hidden / heads.get()).is_multiple_of(4)
                && inner.is_finite()
                && inner >= 1.
                && inner < i64::MAX as f64
                && theta.is_finite()
                && theta > 0.
                && v.rope_theta_rescale_factor.is_none_or(|f| f == 1.)
                && v.use_ln_post != Some(true)
                && v.use_rope2d != Some(false)
                && v.hidden_act.as_deref().is_none_or(|x| x == "quick_gelu")
                && v.pool_type.as_deref().is_none_or(|x| x == "none")
                && v.output_dim.is_none(),
            "Step3.7 vision requires the original patch-only axial QuickGELU profile and valid layer, head, rotary and MLP geometry"
        );
        ensure!(
            rows.checked_mul(rows)
                .and_then(|n| n.checked_mul(heads.get()))
                .is_some_and(|n| n <= 128 * 1024 * 1024),
            "Step3.7 grid has {rows} patches and {heads} heads and exceeds the per-tile attention bound"
        );
        let qkv = hidden
            .checked_mul(3)
            .filter(|&w| i64::try_from(w).is_ok())
            .context("Step3.7 packed QKV width must fit Int64")?;
        Ok(Self {
            depth,
            heads,
            inner: inner as usize,
            qkv,
            theta,
        })
    }

    fn bind(
        &self,
        source: &AdmittedSafeTensors,
        h: usize,
        epsilon: f32,
        dtype: DataType,
    ) -> Result<ScaledPatchEncoder> {
        let mut r = Roles::in_namespace(source, BLOCKS, "0.attn.in_proj_weight", Some(dtype))?;
        let blocks = (0..self.depth)
            .map(|i| {
                let norm = |r: &mut Roles<'_>, name| -> Result<_> {
                    Ok(LayerNorm::new(
                        r.take_parameter(&format!("{i}.{name}.weight"), &[h])?,
                        Some(r.take_parameter(&format!("{i}.{name}.bias"), &[h])?),
                        epsilon,
                        DataType::Float32,
                    )?)
                };
                let affine = |r: &mut Roles<'_>, weight, bias, out, inp| -> Result<_> {
                    Ok(Linear::new(
                        r.take_parameter(&format!("{i}.{weight}"), &[out, inp])?,
                        Some(r.take_parameter(&format!("{i}.{bias}"), &[out])?),
                        DataType::Float32,
                    )?)
                };
                Ok(ScaledPatchBlock {
                    attention_norm: norm(&mut r, "ln_1")?,
                    qkv: affine(
                        &mut r,
                        "attn.in_proj_weight",
                        "attn.in_proj_bias",
                        self.qkv,
                        h,
                    )?,
                    attention_out: affine(
                        &mut r,
                        "attn.out_proj.weight",
                        "attn.out_proj.bias",
                        h,
                        h,
                    )?,
                    attention_scale: r.take_parameter(&format!("{i}.ls_1.gamma"), &[h])?,
                    ffn_norm: norm(&mut r, "ln_2")?,
                    ffn_up: affine(&mut r, "mlp.c_fc.weight", "mlp.c_fc.bias", self.inner, h)?,
                    ffn_down: affine(
                        &mut r,
                        "mlp.c_proj.weight",
                        "mlp.c_proj.bias",
                        h,
                        self.inner,
                    )?,
                    ffn_scale: r.take_parameter(&format!("{i}.ls_2.gamma"), &[h])?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            r.source.is_empty(),
            "unexpected Step3.7 vision block tensor {:?}; restore the original transformer weights",
            r.source.keys().next()
        );
        Ok(ScaledPatchEncoder {
            hidden: NonZeroUsize::new(h).context("Step3.7 needs positive hidden width")?,
            heads: self.heads,
            dtype,
            blocks,
            attention: ScaledPatchAttention::AxialSdpa { theta: self.theta },
            activation: GridRotaryActivation::QuickGelu,
        })
    }
}
