use super::{PreparedVision, VisionDefinition, VisionKind, label_rows};
use crate::{Roles, config::declared_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::convnext::{
        ChannelNorm, ConvNext, ConvNextBlock, ConvNextHead, ConvNextStage, Response,
        SpatialProjection,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

const STAGE_EPSILON: f32 = 1e-6;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    depths: Vec<usize>,
    hidden_sizes: Vec<usize>,
    num_stages: Option<usize>,
    num_channels: Option<usize>,
    patch_size: Option<usize>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    layer_scale_init_value: Option<f32>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "image_size")]
    _image_size: Option<IgnoredAny>,
    #[serde(rename = "drop_path_rate")]
    _drop_path_rate: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "out_features", alias = "_out_features")]
    _out_features: Option<IgnoredAny>,
    #[serde(rename = "out_indices", alias = "_out_indices")]
    _out_indices: Option<IgnoredAny>,
    #[serde(rename = "stage_names")]
    _stage_names: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

struct Geometry {
    channels: usize,
    patch: usize,
    labels: Option<usize>,
    kind: VisionKind,
    final_epsilon: f32,
    activation: Activation,
    layer_scale: bool,
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    prepare_variant(bytes, kind, false)
}

pub(crate) fn prepare_v2(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    prepare_variant(bytes, kind, true)
}

fn prepare_variant(bytes: &[u8], kind: VisionKind, v2: bool) -> Result<PreparedVision> {
    let (model, class, base, prefix) = if v2 {
        (
            "ConvNeXt V2",
            "ConvNextV2ForImageClassification",
            "ConvNextV2Model",
            "convnextv2.",
        )
    } else {
        (
            "ConvNeXt",
            "ConvNextForImageClassification",
            "ConvNextModel",
            "convnext.",
        )
    };
    let c: Config = serde_json::from_slice(bytes).with_context(|| {
        format!("read {model} config.json; supply the original data-only config")
    })?;
    let classifier = match c.architectures.as_deref() {
        None => kind == VisionKind::Classification,
        Some([name]) if name == class => true,
        Some([name]) if name == base => false,
        _ => anyhow::bail!(
            "{model} import requires {base} or {class}; got {:?}",
            c.architectures
        ),
    };
    ensure!(
        classifier || kind == VisionKind::Features,
        "{model} classification requires {class}; use the feature importer for {base}"
    );
    let channels = c.num_channels.unwrap_or(3);
    let patch = c.patch_size.unwrap_or(4);
    ensure!(
        channels > 0
            && i64::try_from(channels).is_ok()
            && patch > 0
            && i64::try_from(patch).is_ok(),
        "{model} num_channels={channels} and patch_size={patch} must be positive Int64 dimensions; restore the original stem"
    );
    let total = c.depths.iter().try_fold(0usize, |n, d| n.checked_add(*d));
    ensure!(
        !c.depths.is_empty()
            && c.depths.len() == c.hidden_sizes.len()
            && c.num_stages.is_none_or(|n| n == c.depths.len())
            && c.depths.iter().all(|&d| d > 0)
            && total.is_some_and(|n| n <= 512)
            && c.hidden_sizes.iter().all(|&n| n > 0
                && n.checked_mul(4)
                    .is_some_and(|total| i64::try_from(total).is_ok())),
        "{model} depths={:?} and hidden_sizes={:?} must describe matching positive stages with at most 512 blocks and representable expansion widths",
        c.depths,
        c.hidden_sizes
    );
    ensure!(
        (!v2 || c.layer_scale_init_value.is_none())
            && c.layer_scale_init_value.is_none_or(f32::is_finite),
        "{model} layer_scale_init_value={:?} is invalid; V1 requires a finite value when declared and V2 uses GRN instead",
        c.layer_scale_init_value
    );
    let final_epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        final_epsilon.is_finite() && final_epsilon > 0.,
        "{model} layer_norm_eps must be finite and positive; restore the original final LayerNorm epsilon"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        value => anyhow::bail!(
            "{model} hidden_act={value:?} is unsupported; supply an original GELU checkpoint"
        ),
    };
    let labels = classifier
        .then(|| {
            label_rows(
                model,
                c.num_labels,
                c.id2label.as_ref(),
                c.label2id.as_ref(),
            )
        })
        .transpose()?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let g = Geometry {
        channels,
        patch,
        labels,
        kind,
        final_epsilon,
        activation,
        layer_scale: !v2 && c.layer_scale_init_value.unwrap_or(1e-6) > 0.,
    };
    Ok(Box::new(move |source| {
        definition(c, g, dtype, model, prefix, v2, source)
            .map(|d| VisionDefinition::ConvNext(Box::new(d)))
    }))
}

fn norm(roles: &mut Roles<'_>, stem: &str, width: usize, epsilon: f32) -> Result<ChannelNorm> {
    Ok(ChannelNorm {
        scale: roles.take(&format!("{stem}.weight"), &[width])?,
        bias: roles.take(&format!("{stem}.bias"), &[width])?,
        epsilon,
    })
}

fn spatial(
    roles: &mut Roles<'_>,
    stem: &str,
    shape: [usize; 4],
    stride: usize,
    padding: usize,
    groups: usize,
) -> Result<SpatialProjection> {
    Ok(SpatialProjection {
        weight: roles.take(&format!("{stem}.weight"), &shape)?,
        bias: roles.take(&format!("{stem}.bias"), &[shape[0]])?,
        stride,
        padding,
        groups,
    })
}

fn definition(
    c: Config,
    g: Geometry,
    dtype: Option<DataType>,
    model: &str,
    prefix: &str,
    v2: bool,
    source: &AdmittedSafeTensors,
) -> Result<ConvNext> {
    ensure!(
        source.tensors().count() <= 16_384,
        "{model} checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    const PATCH: &str = "embeddings.patch_embeddings";
    let patch_weight = format!("{PATCH}.weight");
    let prefixed = format!("{prefix}{patch_weight}");
    let bare = source.tensors().any(|(name, _)| name == patch_weight);
    let has_prefix = source.tensors().any(|(name, _)| name == prefixed);
    ensure!(
        bare != has_prefix,
        "{model} requires exactly one original patch key ({patch_weight} or {prefixed}); restore a single source namespace"
    );
    let prefix = if bare { "" } else { prefix };
    let patch_name = format!("{prefix}{PATCH}");
    let mut roles = Roles::new(source, &format!("{patch_name}.weight"), dtype)?;
    let mut width = c.hidden_sizes[0];
    let stem = spatial(
        &mut roles,
        &patch_name,
        [width, g.channels, g.patch, g.patch],
        g.patch,
        0,
        1,
    )?;
    let stem_norm = norm(
        &mut roles,
        &format!("{prefix}embeddings.layernorm"),
        width,
        STAGE_EPSILON,
    )?;
    let mut stages = Vec::with_capacity(c.depths.len());
    for (stage, (&out, &depth)) in c.hidden_sizes.iter().zip(&c.depths).enumerate() {
        let root = format!("{prefix}encoder.stages.{stage}");
        let downsample = if stage == 0 {
            None
        } else {
            Some((
                norm(
                    &mut roles,
                    &format!("{root}.downsampling_layer.0"),
                    width,
                    STAGE_EPSILON,
                )?,
                spatial(
                    &mut roles,
                    &format!("{root}.downsampling_layer.1"),
                    [out, width, 2, 2],
                    2,
                    0,
                    1,
                )?,
            ))
        };
        width = out;
        let inner = 4 * width;
        let mut blocks = Vec::with_capacity(depth);
        for index in 0..depth {
            let path = |role| format!("{root}.layers.{index}.{role}");
            let response = if v2 {
                Response::Global {
                    scale: roles.take(&path("grn.weight"), &[1, 1, 1, inner])?,
                    bias: roles.take(&path("grn.bias"), &[1, 1, 1, inner])?,
                }
            } else if g.layer_scale {
                Response::LayerScale(roles.take(&path("layer_scale_parameter"), &[width])?)
            } else {
                Response::None
            };
            blocks.push(ConvNextBlock {
                spatial: spatial(&mut roles, &path("dwconv"), [width, 1, 7, 7], 1, 3, width)?,
                norm: norm(&mut roles, &path("layernorm"), width, STAGE_EPSILON)?,
                expand: roles.linear(&path("pwconv1"), inner, width, true)?,
                contract: roles.linear(&path("pwconv2"), width, inner, true)?,
                activation: g.activation,
                response,
            });
        }
        stages.push(ConvNextStage { downsample, blocks });
    }
    let pooler = format!("{prefix}layernorm");
    let head = if g.kind == VisionKind::Classification {
        let labels = g
            .labels
            .context("ConvNeXt classification requires the original label geometry")?;
        Some(ConvNextHead {
            norm: norm(&mut roles, &pooler, width, g.final_epsilon)?,
            projection: roles.linear("classifier", labels, width, true)?,
        })
    } else {
        roles.omit(&format!("{pooler}.weight"), &[width])?;
        roles.omit(&format!("{pooler}.bias"), &[width])?;
        if let Some(labels) = g.labels {
            roles.omit("classifier.weight", &[labels, width])?;
            roles.omit("classifier.bias", &[labels])?;
        }
        None
    };
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected {model} tensor {name:?}; restore the original classification checkpoint and stage geometry"
        );
    }
    Ok(ConvNext {
        channels: g.channels,
        stem,
        stem_norm,
        stages,
        head,
        tensors: roles.bindings,
    })
}
