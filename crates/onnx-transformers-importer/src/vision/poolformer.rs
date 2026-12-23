use super::{PreparedVision, VisionDefinition, VisionKind, label_rows, spatial_projection};
use crate::{Roles, config::declared_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::poolformer::{
        GroupNormWeights, PoolFormer, PoolFormerBlock, PoolFormerHead, PoolFormerStage,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    num_channels: Option<usize>,
    depths: Option<Vec<usize>>,
    hidden_sizes: Option<Vec<usize>>,
    num_encoder_blocks: Option<usize>,
    patch_sizes: Option<Vec<usize>>,
    strides: Option<Vec<usize>>,
    padding: Option<Vec<usize>>,
    mlp_ratio: Option<f64>,
    pool_size: Option<usize>,
    hidden_act: Option<String>,
    use_layer_scale: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "num_hidden_layers")]
    _num_hidden_layers: Option<IgnoredAny>,
    #[serde(rename = "patch_size")]
    _patch_size: Option<IgnoredAny>,
    #[serde(rename = "stride")]
    _stride: Option<IgnoredAny>,
    #[serde(rename = "drop_path_rate")]
    _drop_path_rate: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "layer_scale_init_value")]
    _layer_scale_init_value: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

struct Stage {
    depth: usize,
    channels: usize,
    inner: usize,
    patch: usize,
    stride: usize,
    padding: usize,
}

struct Geometry {
    channels: usize,
    stages: Vec<Stage>,
    pool_size: usize,
    labels: Option<usize>,
    activation: Activation,
    layer_scale: bool,
    kind: VisionKind,
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read PoolFormer config.json; supply the original data-only PoolFormer config")?;
    let classifier = match c.architectures.as_deref() {
        None => kind == VisionKind::Classification,
        Some([name]) if name == "PoolFormerForImageClassification" => true,
        Some([name]) if name == "PoolFormerModel" => false,
        _ => anyhow::bail!(
            "PoolFormer requires PoolFormerModel or PoolFormerForImageClassification; got {:?}",
            c.architectures
        ),
    };
    ensure!(
        classifier || kind == VisionKind::Features,
        "PoolFormer classification requires PoolFormerForImageClassification; use the feature importer for PoolFormerModel"
    );
    let channels = c.num_channels.unwrap_or(3);
    let pool_size = c.pool_size.unwrap_or(3);
    ensure!(
        positive_dim(channels) && positive_dim(pool_size) && !pool_size.is_multiple_of(2),
        "PoolFormer num_channels={channels} and pool_size={pool_size} must be positive Int64 dimensions and pool_size must be odd; restore the original residual geometry"
    );
    let depth = c.depths.unwrap_or_else(|| vec![2, 2, 6, 2]);
    let widths = c.hidden_sizes.unwrap_or_else(|| vec![64, 128, 320, 512]);
    let patches = c.patch_sizes.unwrap_or_else(|| vec![7, 3, 3, 3]);
    let strides = c.strides.unwrap_or_else(|| vec![4, 2, 2, 2]);
    let pads = c.padding.unwrap_or_else(|| vec![2, 1, 1, 1]);
    let count = c.num_encoder_blocks.unwrap_or(4);
    ensure!(
        count > 0
            && [&depth, &widths, &patches, &strides, &pads]
                .iter()
                .all(|v| v.len() == count)
            && depth.iter().all(|&d| d > 0)
            && depth
                .iter()
                .try_fold(0usize, |n, &d| n.checked_add(d))
                .is_some_and(|n| n <= 512),
        "PoolFormer num_encoder_blocks={count} must agree with depths, hidden_sizes, patch_sizes, strides, and padding; restore nonempty stages with at most 512 total blocks"
    );
    let ratio = c.mlp_ratio.unwrap_or(4.);
    let stages = (0..count)
        .map(|i| {
            let (width, patch, stride, padding) = (widths[i], patches[i], strides[i], pads[i]);
            let inner = (width as f64 * ratio).trunc();
            let inner = usize::try_from(inner as i64)
                .ok()
                .filter(|_| (1.0..i64::MAX as f64).contains(&inner));
            ensure!(
                positive_dim(width) && positive_dim(patch) && positive_dim(stride)
                    && i64::try_from(padding).is_ok(),
                "PoolFormer stage {i} has invalid width={width}, patch={patch}, stride={stride}, or padding={padding}; restore representable original patch geometry"
            );
            let inner = inner.with_context(|| format!(
                "PoolFormer stage {i} width={width} and mlp_ratio={ratio} must yield a positive representable expansion width; restore the original MLP geometry"
            ))?;
            Ok(Stage { depth: depth[i], channels: width, inner, patch, stride, padding })
        })
        .collect::<Result<_>>()?;
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" => Activation::Silu,
        value => anyhow::bail!(
            "PoolFormer hidden_act={value:?} is unsupported; supply a GELU, ReLU or SiLU checkpoint"
        ),
    };
    let labels = classifier
        .then(|| {
            label_rows(
                "PoolFormer",
                c.num_labels,
                c.id2label.as_ref(),
                c.label2id.as_ref(),
            )
        })
        .transpose()?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let geometry = Geometry {
        channels,
        stages,
        pool_size,
        labels,
        activation,
        layer_scale: c.use_layer_scale.unwrap_or(true),
        kind,
    };
    Ok(Box::new(move |source| {
        definition(geometry, dtype, source).map(|d| VisionDefinition::PoolFormer(Box::new(d)))
    }))
}

fn positive_dim(n: usize) -> bool {
    n > 0 && i64::try_from(n).is_ok()
}

fn norm(roles: &mut Roles<'_>, stem: &str, width: usize) -> Result<GroupNormWeights> {
    Ok(GroupNormWeights {
        scale: roles.take(&format!("{stem}.weight"), &[width])?,
        bias: roles.take(&format!("{stem}.bias"), &[width])?,
    })
}

fn definition(
    g: Geometry,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<PoolFormer> {
    ensure!(
        source.tensors().count() <= 16_384,
        "PoolFormer checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    const PATCH: &str = "encoder.patch_embeddings.0.projection.weight";
    let prefixed = format!("poolformer.{PATCH}");
    let bare = source.tensors().any(|(name, _)| name == PATCH);
    let wrapped = source.tensors().any(|(name, _)| name == prefixed);
    ensure!(
        bare != wrapped,
        "PoolFormer requires exactly one original patch key ({PATCH} or {prefixed}); restore a single source namespace"
    );
    let prefix = if bare { "" } else { "poolformer." };
    let mut roles = Roles::new(source, if bare { PATCH } else { &prefixed }, dtype)?;
    let mut width = g.channels;
    let mut stages = Vec::with_capacity(g.stages.len());
    for (i, stage) in g.stages.into_iter().enumerate() {
        let patch = spatial_projection(
            &mut roles,
            &format!("{prefix}encoder.patch_embeddings.{i}.projection"),
            [stage.channels, width, stage.patch, stage.patch],
            stage.stride,
            stage.padding,
            1,
        )?;
        width = stage.channels;
        let mut blocks = Vec::with_capacity(stage.depth);
        for j in 0..stage.depth {
            let path = |role| format!("{prefix}encoder.block.{i}.{j}.{role}");
            let scales = if g.layer_scale {
                Some([
                    roles.take(&path("layer_scale_1"), &[width])?,
                    roles.take(&path("layer_scale_2"), &[width])?,
                ])
            } else {
                None
            };
            blocks.push(PoolFormerBlock {
                before: norm(&mut roles, &path("before_norm"), width)?,
                after: norm(&mut roles, &path("after_norm"), width)?,
                expand: spatial_projection(
                    &mut roles,
                    &path("output.conv1"),
                    [stage.inner, width, 1, 1],
                    1,
                    0,
                    1,
                )?,
                contract: spatial_projection(
                    &mut roles,
                    &path("output.conv2"),
                    [width, stage.inner, 1, 1],
                    1,
                    0,
                    1,
                )?,
                activation: g.activation,
                scales,
            });
        }
        stages.push(PoolFormerStage { patch, blocks });
    }
    let head = if g.kind == VisionKind::Classification {
        let labels = g
            .labels
            .context("PoolFormer classification requires the original label geometry")?;
        Some(PoolFormerHead {
            norm: norm(&mut roles, "norm", width)?,
            classifier: roles.linear("classifier", labels, width, true)?,
        })
    } else {
        if let Some(labels) = g.labels {
            roles.omit("norm.weight", &[width])?;
            roles.omit("norm.bias", &[width])?;
            roles.omit("classifier.weight", &[labels, width])?;
            roles.omit("classifier.bias", &[labels])?;
        }
        None
    };
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected PoolFormer tensor {name:?}; restore the original checkpoint roles and stage geometry"
        );
    }
    Ok(PoolFormer {
        channels: g.channels,
        pool_size: g.pool_size,
        // All PoolFormer GroupNorm layers use PyTorch's default epsilon.
        epsilon: 1e-5,
        stages,
        head,
        tensors: roles.bindings,
    })
}
