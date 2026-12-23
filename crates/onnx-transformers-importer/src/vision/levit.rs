//! LeViT final token features (not the pooled output or classification heads).
//! Source layout: Transformers `7c10499824af65dad91c0f7e0122ab6282d5994c`.
use super::{PreparedVision, VisionDefinition, VisionKind, label_rows};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::TensorBinding,
    models::{
        attention_subsample_vision::{
            AttentionSubsampleVision, LinearBatchNorm, ResidualMlp, SpatialAttention, SpatialBlock,
            SpatialQkv, SquareQueryGrid,
        },
        conv_norm::{ConvActivation, ConvBatchNorm, ConvPadding},
    },
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("levit").with_vision(prepare);

const STEM: &str = "patch_embeddings.embedding_layer_1.convolution.weight";
const SUBSAMPLE_STRIDE: usize = 2;
const SUBSAMPLE_VALUE_RATIO: usize = 4;
const SUBSAMPLE_MLP_RATIO: usize = 2;

#[derive(Deserialize)]
#[serde(untagged)]
enum DownOp {
    Transition((String, usize, usize, usize, usize, usize)),
    End([String; 1]),
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    image_size: usize,
    patch_size: usize,
    num_channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    hidden_sizes: [usize; 3],
    num_attention_heads: [usize; 3],
    depths: [usize; 3],
    key_dim: [usize; 3],
    attention_ratio: [usize; 3],
    mlp_ratio: [usize; 3],
    drop_path_rate: f64,
    down_ops: Option<Vec<DownOp>>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_hidden_states: bool,
    output_attentions: bool,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: None,
            image_size: 224,
            patch_size: 16,
            num_channels: 3,
            kernel_size: 3,
            stride: 2,
            padding: 1,
            hidden_sizes: [128, 256, 384],
            num_attention_heads: [4, 8, 12],
            depths: [4, 4, 4],
            key_dim: [16; 3],
            attention_ratio: [2; 3],
            mlp_ratio: [2; 3],
            drop_path_rate: 0.,
            down_ops: None,
            num_labels: None,
            id2label: None,
            label2id: None,
            dtype: None,
            torch_dtype: None,
            output_hidden_states: false,
            output_attentions: false,
            _initializer_range: None,
            _return_dict: None,
            _transformers_version: None,
            _name_or_path: None,
            _problem_type: None,
        }
    }
}

fn validate_attention(
    grid: SquareQueryGrid,
    heads: usize,
    key: usize,
    ratio: usize,
    key_copies: usize,
) -> bool {
    key.checked_mul(ratio)
        .and_then(|v| key.checked_mul(key_copies)?.checked_add(v))
        .and_then(|n| n.checked_mul(heads))
        .is_some_and(|width| width <= 8192)
        && grid
            .query_rows()
            .checked_mul(grid.key_rows())
            .and_then(|n| n.checked_mul(heads))
            .is_some_and(|scores| scores <= 4 * 1024 * 1024)
}

impl Config {
    fn stem_side(&self) -> Result<usize> {
        ensure!(
            (self.kernel_size, self.stride, self.padding, self.patch_size) == (3, 2, 1, 16)
                && (16..=512).contains(&self.image_size)
                && self.image_size.is_multiple_of(self.patch_size),
            "LeViT requires the four-layer kernel=3, stride=2, padding=1 stem with patch_size=16 and a square image_size divisible by 16 in 16..=512; got kernel={}, stride={}, padding={}, patch_size={}, image_size={}. The stem's ceil grid must match the encoder's floor grid; do not pad or crop to force a match",
            self.kernel_size,
            self.stride,
            self.padding,
            self.patch_size,
            self.image_size
        );
        Ok(self.image_size / self.patch_size)
    }

    fn validate_stages(&self, mut side: usize) -> Result<()> {
        ensure!(
            (1..=16).contains(&self.num_channels)
                && self.hidden_sizes[0] >= 8
                && self.hidden_sizes.iter().all(|n| (1..=4096).contains(n))
                && self.depths.iter().all(|n| (1..=64).contains(n))
                && self.key_dim.iter().all(|n| (1..=4096).contains(n))
                && self
                    .num_attention_heads
                    .iter()
                    .all(|n| (1..=4096).contains(n))
                && self.attention_ratio.iter().all(|n| (1..=4096).contains(n)),
            "LeViT requires three positive stages within supported bounds; channels={}, widths={:?}, depths={:?}, key_dim={:?}, heads={:?}, attention_ratio={:?}",
            self.num_channels,
            self.hidden_sizes,
            self.depths,
            self.key_dim,
            self.num_attention_heads,
            self.attention_ratio
        );
        for stage in 0..3 {
            let grid = SquareQueryGrid::new(side, 1)?;
            let width = self.hidden_sizes[stage];
            ensure!(
                validate_attention(
                    grid,
                    self.num_attention_heads[stage],
                    self.key_dim[stage],
                    self.attention_ratio[stage],
                    2,
                ) && width
                    .checked_mul(self.mlp_ratio[stage])
                    .is_some_and(|n| n <= 8192),
                "LeViT stage {stage} exceeds the 8192 projection/MLP width or 4 Mi-element attention score bound for its configured grid, heads and ratios"
            );
            if stage < 2 {
                let grid = SquareQueryGrid::new(side, SUBSAMPLE_STRIDE)?;
                let heads = width / self.key_dim[0];
                ensure!(
                    heads > 0
                        && validate_attention(
                            grid,
                            heads,
                            self.key_dim[0],
                            SUBSAMPLE_VALUE_RATIO,
                            1,
                        ),
                    "LeViT transition {stage} requires at least one subsampling head within the 8192 projection width and 4 Mi-element score bounds; width={width}, key_dim[0]={}",
                    self.key_dim[0]
                );
                side = grid.query_side();
            }
        }
        if let Some(ops) = &self.down_ops {
            // Legacy configs serialize the two derived transitions, sometimes with a sentinel.
            ensure!(
                matches!(ops.len(), 2 | 3) && (0..2).all(|stage| {
                    matches!(&ops[stage], DownOp::Transition((name, key, heads, ratio, mlp, stride))
                            if name == "Subsample" && *key == self.key_dim[0]
                                && *heads == self.hidden_sizes[stage] / self.key_dim[0]
                                && *ratio == SUBSAMPLE_VALUE_RATIO && *mlp == SUBSAMPLE_MLP_RATIO
                                && *stride == SUBSAMPLE_STRIDE)
                })
                    && ops
                        .get(2)
                        .is_none_or(|op| matches!(op, DownOp::End([end]) if end.is_empty())),
                "LeViT down_ops must match the two original stride-two Subsample transitions derived from hidden_sizes and key_dim[0], optionally followed by the empty sentinel"
            );
        }
        Ok(())
    }
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    ensure!(
        kind == VisionKind::Features,
        "LeViT import exposes the final LevitModel token features; use the image feature importer, not classification"
    );
    let c: Config = serde_json::from_slice(bytes).context(
        "read LeViT config.json; supply the original scalar, fixed-resolution LeViT config",
    )?;
    ensure!(
        c.model_type == "levit",
        "expected model_type=\"levit\", got {:?}",
        c.model_type
    );
    let heads: &[&str] = match c.architectures.as_deref() {
        None => &[],
        Some([name]) if name == "LevitModel" => &[],
        Some([name]) if name == "LevitForImageClassification" => &["classifier"],
        Some([name]) if name == "LevitForImageClassificationWithTeacher" => {
            &["classifier", "classifier_distill"]
        }
        _ => anyhow::bail!(
            "LeViT features require LevitModel or an original LeViT classifier checkpoint; got {:?}",
            c.architectures
        ),
    };
    ensure!(
        !c.output_hidden_states && !c.output_attentions,
        "LeViT image features expose only the final token sequence; disable output_hidden_states and output_attentions"
    );
    ensure!(
        (0.0..=1.0).contains(&c.drop_path_rate),
        "LeViT drop_path_rate={} is not a probability; restore the original config",
        c.drop_path_rate
    );
    let side = c.stem_side()?;
    c.validate_stages(side)?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "LeViT currently requires original, explicitly declared float32 storage for the Float32 feature graph; got {dtype:?}"
    );
    let labels = if heads.is_empty() {
        0
    } else {
        label_rows(
            "LeViT",
            c.num_labels,
            c.id2label.as_ref(),
            c.label2id.as_ref(),
        )?
    };
    Ok(Box::new(move |source| {
        let model = definition(c, side, heads, labels, source)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            let result = model.build(limits)?;
            Ok(super::VisionGeometry::projected(
                result.graph,
                (result.image_side, result.image_side),
                Some(result.tokens),
                result.hidden_size,
            ))
        }))
    }))
}

fn batch_norm(roles: &mut Roles<'_>, root: &str, width: usize) -> Result<[String; 4]> {
    let counter = format!("{root}.num_batches_tracked");
    if let Some(tensor) = roles.source.remove(counter.as_str()) {
        ensure!(
            tensor.dtype == DataType::Int64 && tensor.shape.is_empty(),
            "LeViT BatchNorm counter {counter:?} must have original scalar Int64 storage"
        );
    }
    Ok([
        roles.take(&format!("{root}.weight"), &[width])?,
        roles.take(&format!("{root}.bias"), &[width])?,
        roles.take(&format!("{root}.running_mean"), &[width])?,
        roles.take(&format!("{root}.running_var"), &[width])?,
    ])
}

fn projection(
    roles: &mut Roles<'_>,
    root: &str,
    input: usize,
    output: usize,
) -> Result<LinearBatchNorm> {
    Ok(LinearBatchNorm {
        weight: roles.take(&format!("{root}.linear.weight"), &[output, input])?,
        norm: batch_norm(roles, &format!("{root}.batch_norm"), output)?,
    })
}

fn mlp(roles: &mut Roles<'_>, root: &str, width: usize, ratio: usize) -> Result<SpatialBlock> {
    let inner = width * ratio;
    Ok(SpatialBlock::Mlp(Box::new(ResidualMlp {
        up: projection(roles, &format!("{root}.module.linear_up"), width, inner)?,
        down: projection(roles, &format!("{root}.module.linear_down"), inner, width)?,
        intermediate_width: inner,
    })))
}

fn bias_indices(
    roles: &mut Roles<'_>,
    source: &AdmittedSafeTensors,
    root: &str,
    grid: SquareQueryGrid,
) -> Result<Option<String>> {
    let name = format!("{root}.attention_bias_idxs");
    let Some(tensor) = roles.source.remove(name.as_str()) else {
        return Ok(None);
    };
    let shape = [grid.query_rows(), grid.key_rows()];
    ensure!(
        tensor.dtype == DataType::Int64 && tensor.shape == shape,
        "legacy LeViT attention offset buffer {name:?} must have original Int64 shape {shape:?}"
    );
    let bytes = source.tensor_bytes(&name).with_context(|| {
        format!("missing mapped bytes for LeViT attention offset buffer {name:?}")
    })?;
    ensure!(
        bytes.len() == shape[0] * shape[1] * 8
            && bytes
                .chunks_exact(8)
                .zip(grid.bias_indices())
                .all(|(stored, index)| stored == index.to_le_bytes()),
        "legacy LeViT attention offset buffer {name:?} disagrees with the canonical fixed-grid indices; restore the original grid"
    );
    roles.bindings.insert(
        name.clone(),
        TensorBinding {
            name: name.clone(),
            storage_dtype: DataType::Int64,
            storage_shape: shape.to_vec(),
            logical_shape: shape.to_vec(),
            packed_format: None,
        },
    );
    Ok(Some(name))
}

struct AttentionGeometry {
    input: usize,
    output: usize,
    heads: usize,
    key: usize,
    value: usize,
    side: usize,
    query_stride: Option<usize>,
}

fn attention(
    roles: &mut Roles<'_>,
    source: &AdmittedSafeTensors,
    root: &str,
    g: AttentionGeometry,
) -> Result<SpatialBlock> {
    let qkv = if let Some(stride) = g.query_stride {
        SpatialQkv::Subsample {
            stride,
            query: projection(roles, &format!("{root}.queries"), g.input, g.heads * g.key)?,
            key_value: projection(
                roles,
                &format!("{root}.keys_values"),
                g.input,
                g.heads * (g.key + g.value),
            )?,
        }
    } else {
        SpatialQkv::Joint(projection(
            roles,
            &format!("{root}.queries_keys_values"),
            g.input,
            g.heads * (2 * g.key + g.value),
        )?)
    };
    let grid = SquareQueryGrid::new(g.side, g.query_stride.unwrap_or(1))?;
    Ok(SpatialBlock::Attention(Box::new(SpatialAttention {
        qkv,
        heads: g.heads,
        key_width: g.key,
        value_width: g.value,
        output_width: g.output,
        projection: projection(
            roles,
            &format!("{root}.projection"),
            g.heads * g.value,
            g.output,
        )?,
        bias: roles.take(
            &format!("{root}.attention_biases"),
            &[g.heads, grid.key_rows()],
        )?,
        bias_indices: bias_indices(roles, source, root, grid)?,
    })))
}

fn definition(
    c: Config,
    stem_side: usize,
    heads: &[&str],
    labels: usize,
    source: &AdmittedSafeTensors,
) -> Result<AttentionSubsampleVision> {
    ensure!(
        source.tensors().count() <= 16_384,
        "LeViT checkpoint exceeds the 16384-tensor limit; supply a bounded checkpoint"
    );
    let prefix = if heads.is_empty() { "" } else { "levit." };
    let mut roles = Roles::new(source, &format!("{prefix}{STEM}"), Some(DataType::Float32))
        .context("bind the original LeViT convolutional stem")?;
    let mut stem = Vec::new();
    let mut input = c.num_channels;
    for (i, factor) in [8, 4, 2, 1].into_iter().enumerate() {
        let output = c.hidden_sizes[0] / factor;
        let root = format!("{prefix}patch_embeddings.embedding_layer_{}", i + 1);
        stem.push(ConvBatchNorm {
            weight: roles.take(
                &format!("{root}.convolution.weight"),
                &[output, input, c.kernel_size, c.kernel_size],
            )?,
            norm: batch_norm(&mut roles, &format!("{root}.batch_norm"), output)?,
            stride: c.stride,
            groups: 1,
            padding: ConvPadding::Symmetric,
            activation: ConvActivation::None,
        });
        input = output;
    }
    let mut blocks = Vec::new();
    let mut side = stem_side;
    for stage in 0..3 {
        let width = c.hidden_sizes[stage];
        let stage_root = format!("{prefix}encoder.stages.{stage}.layers");
        let mut layer = 0;
        for _ in 0..c.depths[stage] {
            blocks.push(attention(
                &mut roles,
                source,
                &format!("{stage_root}.{layer}.module"),
                AttentionGeometry {
                    input: width,
                    output: width,
                    heads: c.num_attention_heads[stage],
                    key: c.key_dim[stage],
                    value: c.key_dim[stage] * c.attention_ratio[stage],
                    side,
                    query_stride: None,
                },
            )?);
            layer += 1;
            if c.mlp_ratio[stage] > 0 {
                blocks.push(mlp(
                    &mut roles,
                    &format!("{stage_root}.{layer}"),
                    width,
                    c.mlp_ratio[stage],
                )?);
                layer += 1;
            }
        }
        if let Some(&next_width) = c.hidden_sizes.get(stage + 1) {
            let key = c.key_dim[0];
            blocks.push(attention(
                &mut roles,
                source,
                &format!("{stage_root}.{layer}"),
                AttentionGeometry {
                    input: width,
                    output: next_width,
                    heads: width / key,
                    key,
                    value: key * SUBSAMPLE_VALUE_RATIO,
                    side,
                    query_stride: Some(SUBSAMPLE_STRIDE),
                },
            )?);
            side = side.div_ceil(SUBSAMPLE_STRIDE);
            blocks.push(mlp(
                &mut roles,
                &format!("{stage_root}.{}", layer + 1),
                next_width,
                SUBSAMPLE_MLP_RATIO,
            )?);
        }
    }
    let width = c.hidden_sizes[2];
    for head in heads {
        let norm = batch_norm(&mut roles, &format!("{head}.batch_norm"), width)?;
        let weight = roles.take(&format!("{head}.linear.weight"), &[labels, width])?;
        let bias = roles.take(&format!("{head}.linear.bias"), &[labels])?;
        for name in norm.into_iter().chain([weight, bias]) {
            roles.bindings.remove(&name);
        }
    }
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected LeViT tensor {name:?}; restore the original architecture, namespace and stage geometry"
        );
    }
    Ok(AttentionSubsampleVision {
        channels: c.num_channels,
        image_side: c.image_size,
        stem_side,
        stem,
        blocks,
        epsilon: 1e-5,
        tensors: roles.bindings,
    })
}
