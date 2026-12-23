//! Original EfficientNet classifier as defined by Transformers at
//! 7c10499824af65dad91c0f7e0122ab6282d5994c.
use super::{PreparedVision, Size, VisionDefinition, VisionKind, label_rows};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::models::squeeze_excited_mbconv::{
    FinalPooling, NormalizedConvWeights, PointwiseWeights, SpatialGeometry, SpatialPadding,
    SqueezeExcitedBlock, SqueezeExcitedMbConv,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("efficientnet").with_vision(prepare);

const EMBEDDINGS: &str = "efficientnet.embeddings";
const ENCODER: &str = "efficientnet.encoder";
const STEM_WEIGHT: &str = "efficientnet.embeddings.convolution.weight";
const MAX_BLOCKS: usize = 128;
const MAX_CHANNELS: usize = 16_384;
const MAX_TENSORS: usize = 4_096;

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    num_channels: usize,
    image_size: Size,
    width_coefficient: f64,
    depth_coefficient: f64,
    depth_divisor: usize,
    kernel_sizes: Vec<usize>,
    in_channels: Vec<usize>,
    out_channels: Vec<usize>,
    depthwise_padding: Vec<usize>,
    strides: Vec<usize>,
    num_block_repeats: Vec<usize>,
    expand_ratios: Vec<usize>,
    squeeze_expansion_ratio: f64,
    hidden_act: String,
    hidden_dim: usize,
    pooling_type: String,
    batch_norm_eps: f32,
    batch_norm_momentum: f64,
    dropout_rate: f64,
    drop_connect_rate: f64,
    output_hidden_states: bool,
    out_features: Option<Vec<String>>,
    out_indices: Option<Vec<usize>>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "num_hidden_layers")]
    _num_hidden_layers: Option<IgnoredAny>,
    #[serde(rename = "stage_names")]
    _stage_names: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<bool>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: None,
            num_channels: 3,
            image_size: Size::Scalar(600),
            width_coefficient: 2.,
            depth_coefficient: 3.1,
            depth_divisor: 8,
            kernel_sizes: vec![3, 3, 5, 3, 5, 5, 3],
            in_channels: vec![32, 16, 24, 40, 80, 112, 192],
            out_channels: vec![16, 24, 40, 80, 112, 192, 320],
            depthwise_padding: Vec::new(),
            strides: vec![1, 2, 2, 2, 1, 2, 1],
            num_block_repeats: vec![1, 2, 2, 3, 3, 4, 1],
            expand_ratios: vec![1, 6, 6, 6, 6, 6, 6],
            squeeze_expansion_ratio: 0.25,
            hidden_act: "swish".into(),
            hidden_dim: 2560,
            pooling_type: "mean".into(),
            batch_norm_eps: 1e-3,
            batch_norm_momentum: 0.99,
            dropout_rate: 0.5,
            drop_connect_rate: 0.2,
            output_hidden_states: false,
            out_features: None,
            out_indices: None,
            num_labels: None,
            id2label: None,
            label2id: None,
            dtype: None,
            torch_dtype: None,
            _initializer_range: None,
            _num_hidden_layers: None,
            _stage_names: None,
            _return_dict: None,
            _problem_type: None,
            _name_or_path: None,
            _transformers_version: None,
        }
    }
}

struct Block {
    input: usize,
    output: usize,
    expanded: usize,
    squeezed: usize,
    kernel: usize,
    spatial: SpatialGeometry,
    residual: bool,
}

struct Profile {
    channels: usize,
    stem: usize,
    blocks: Vec<Block>,
    tail: usize,
    epsilon: f32,
    pool: FinalPooling,
    labels: usize,
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    ensure!(
        kind == VisionKind::Classification,
        "EfficientNet import supports classification only; use the image classification importer"
    );
    let c: Config = serde_json::from_slice(bytes).context(
        "read EfficientNet config.json; supply the original data-only EfficientNet configuration",
    )?;
    ensure!(
        c.model_type == "efficientnet"
            && matches!(c.architectures.as_deref(), Some([name]) if name == "EfficientNetForImageClassification"),
        "EfficientNet requires EfficientNetForImageClassification; got model_type {:?}, architectures {:?}",
        c.model_type,
        c.architectures
    );
    ensure!(
        !c.output_hidden_states && c.out_features.is_none() && c.out_indices.is_none(),
        "EfficientNet classification emits logits only; disable output_hidden_states, out_features and out_indices"
    );
    ensure!(
        declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())? == Some(DataType::Float32),
        "EfficientNet requires original explicitly declared float32 SafeTensors for convolution and BatchNorm inference; reduced-precision source execution is not supported"
    );
    let labels = label_rows(
        "EfficientNet",
        c.num_labels,
        c.id2label.as_ref(),
        c.label2id.as_ref(),
    )?;
    let profile = c.profile(labels)?;
    Ok(Box::new(move |source| {
        let model = profile.bind(source)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            Ok(super::VisionGeometry::spatial(model.build(limits)?))
        }))
    }))
}

impl Config {
    fn channels(&self, base: usize) -> Result<usize> {
        let value = base as f64 * self.width_coefficient;
        ensure!(
            base > 0 && value <= MAX_CHANNELS as f64,
            "EfficientNet width_coefficient={} and base channels {base} must yield at most {MAX_CHANNELS} scaled channels; restore the original filter geometry",
            self.width_coefficient
        );
        let divisor = self.depth_divisor;
        let rounded = (((value + divisor as f64 / 2.) as usize / divisor) * divisor).max(divisor);
        let rounded = if (rounded as f64) < 0.9 * value {
            rounded + divisor
        } else {
            rounded
        };
        ensure!(
            rounded <= MAX_CHANNELS,
            "EfficientNet rounded channel width {rounded} exceeds {MAX_CHANNELS}"
        );
        Ok(rounded)
    }

    fn profile(&self, labels: usize) -> Result<Profile> {
        let [height, width] = match &self.image_size {
            Size::Scalar(n) => [*n, *n],
            Size::Pair(pair) => *pair,
        };
        ensure!(
            self.num_channels == 3
                && height > 0
                && width > 0
                && i64::try_from(height).is_ok()
                && i64::try_from(width).is_ok(),
            "EfficientNet num_channels={} and image_size={height}x{width} must declare a positive RGB image",
            self.num_channels
        );
        ensure!(
            matches!(self.hidden_act.as_str(), "silu" | "swish"),
            "EfficientNet hidden_act={:?} is unsupported; supply the original SiLU/Swish profile",
            self.hidden_act
        );
        ensure!(
            self.width_coefficient.is_finite()
                && self.width_coefficient > 0.
                && self.depth_coefficient.is_finite()
                && self.depth_coefficient > 0.
                && (1..=MAX_CHANNELS).contains(&self.depth_divisor)
                && self.squeeze_expansion_ratio > 0.
                && self.squeeze_expansion_ratio <= 1.,
            "EfficientNet width_coefficient={}, depth_coefficient={}, depth_divisor={}, or squeeze_expansion_ratio={} is outside the bounded positive original MBConv profile",
            self.width_coefficient,
            self.depth_coefficient,
            self.depth_divisor,
            self.squeeze_expansion_ratio
        );
        ensure!(
            self.batch_norm_eps.is_finite()
                && self.batch_norm_eps > 0.
                && [
                    self.batch_norm_momentum,
                    self.dropout_rate,
                    self.drop_connect_rate
                ]
                .into_iter()
                .all(|p| (0.0..=1.0).contains(&p)),
            "EfficientNet batch_norm_eps={}, batch_norm_momentum={}, dropout_rate={}, or drop_connect_rate={} is invalid; restore the original normalization and dropout settings",
            self.batch_norm_eps,
            self.batch_norm_momentum,
            self.dropout_rate,
            self.drop_connect_rate
        );
        let stages = self.in_channels.len();
        ensure!(
            (1..=MAX_BLOCKS).contains(&stages)
                && [
                    self.out_channels.len(),
                    self.kernel_sizes.len(),
                    self.strides.len(),
                    self.num_block_repeats.len(),
                    self.expand_ratios.len()
                ]
                .iter()
                .all(|&n| n == stages),
            "EfficientNet in_channels, out_channels, kernel_sizes, strides, num_block_repeats and expand_ratios must describe the same 1..={MAX_BLOCKS} stages"
        );
        let tail = self.channels(1280)?;
        ensure!(
            self.hidden_dim == tail,
            "EfficientNet hidden_dim={} does not match the scaled final convolution width {tail}; restore the matching BatchNorm and classifier width",
            self.hidden_dim
        );
        let pool = match self.pooling_type.as_str() {
            "mean" => FinalPooling::Mean { window: tail },
            "max" => FinalPooling::Max { window: tail },
            mode => anyhow::bail!(
                "EfficientNet pooling_type={mode:?} is unsupported; use the original mean or max pooling"
            ),
        };
        let mut symmetric: BTreeSet<_> = self.depthwise_padding.iter().copied().collect();
        ensure!(
            symmetric.len() == self.depthwise_padding.len(),
            "EfficientNet depthwise_padding={:?} repeats block indices; supply unique expanded block indices",
            self.depthwise_padding
        );
        let stem = self.channels(32)?;
        let mut previous = stem;
        let mut blocks = Vec::new();
        for stage in 0..stages {
            let input = self.channels(self.in_channels[stage])?;
            let output = self.channels(self.out_channels[stage])?;
            let kernel = self.kernel_sizes[stage];
            let stride = self.strides[stage];
            let ratio = self.expand_ratios[stage];
            let repeats = (self.depth_coefficient * self.num_block_repeats[stage] as f64).ceil();
            ensure!(
                input == previous
                    && matches!(kernel, 3 | 5)
                    && matches!(stride, 1 | 2)
                    && ratio > 0
                    && repeats >= 1.
                    && repeats <= (MAX_BLOCKS - blocks.len()) as f64,
                "EfficientNet stage {stage} has input {input} (previous {previous}), kernel {kernel}, stride {stride}, expansion {ratio}, or scaled repeats {repeats} outside the supported original MBConv geometry and {MAX_BLOCKS}-block limit"
            );
            for repeat in 0..repeats as usize {
                let (input, stride) = if repeat == 0 {
                    (input, stride)
                } else {
                    (output, 1)
                };
                let expanded = input.checked_mul(ratio).filter(|&n| n <= MAX_CHANNELS)
                    .with_context(|| format!("EfficientNet stage {stage} expansion {input} * {ratio} exceeds {MAX_CHANNELS} channels; restore original widths"))?;
                let squeezed = ((input as f64 * self.squeeze_expansion_ratio) as usize).max(1);
                let padding = if stride != 2 || symmetric.remove(&blocks.len()) {
                    SpatialPadding::Symmetric
                } else {
                    SpatialPadding::ShortLeading
                };
                blocks.push(Block {
                    input,
                    output,
                    expanded,
                    squeezed,
                    kernel,
                    spatial: SpatialGeometry { stride, padding },
                    // The pinned source suppresses skip on the first block of every stage.
                    residual: repeat > 0,
                });
            }
            previous = output;
        }
        ensure!(
            symmetric.is_empty(),
            "EfficientNet depthwise_padding indices {symmetric:?} do not address stride-two blocks in the scaled stage schedule"
        );
        let feature_extent = |mut n: usize| {
            n /= 2;
            for block in &blocks {
                if block.spatial.stride == 2 {
                    n = match block.spatial.padding {
                        SpatialPadding::Symmetric => n.div_ceil(2),
                        SpatialPadding::ShortLeading => n / 2,
                    };
                }
            }
            n
        };
        ensure!(
            (1..=tail).contains(&feature_extent(height))
                && (1..=tail).contains(&feature_extent(width)),
            "EfficientNet image_size={height}x{width} cannot produce one final pooled cell per channel with window {tail}; restore a compatible input image size"
        );
        Ok(Profile {
            channels: self.num_channels,
            stem,
            blocks,
            tail,
            epsilon: self.batch_norm_eps,
            pool,
            labels,
        })
    }
}

fn normalized(
    roles: &mut Roles<'_>,
    conv: &str,
    norm: &str,
    shape: [usize; 4],
) -> Result<NormalizedConvWeights> {
    let weight = roles.take(&format!("{conv}.weight"), &shape)?;
    let counter = format!("{norm}.num_batches_tracked");
    // This PyTorch buffer is read only in training mode.
    if let Some(tensor) = roles.source.remove(counter.as_str()) {
        ensure!(
            tensor.dtype == DataType::Int64 && tensor.shape.is_empty(),
            "EfficientNet training counter {counter:?} must have original scalar Int64 storage"
        );
    }
    Ok(NormalizedConvWeights {
        weight,
        norm: [
            roles.take(&format!("{norm}.weight"), &[shape[0]])?,
            roles.take(&format!("{norm}.bias"), &[shape[0]])?,
            roles.take(&format!("{norm}.running_mean"), &[shape[0]])?,
            roles.take(&format!("{norm}.running_var"), &[shape[0]])?,
        ],
    })
}

fn pointwise(
    roles: &mut Roles<'_>,
    path: &str,
    input: usize,
    output: usize,
) -> Result<PointwiseWeights> {
    Ok(PointwiseWeights {
        weight: roles.take(&format!("{path}.weight"), &[output, input, 1, 1])?,
        bias: roles.take(&format!("{path}.bias"), &[output])?,
    })
}

impl Profile {
    fn bind(self, source: &AdmittedSafeTensors) -> Result<SqueezeExcitedMbConv> {
        ensure!(
            source.tensors().take(MAX_TENSORS + 1).count() <= MAX_TENSORS,
            "EfficientNet checkpoint exceeds the {MAX_TENSORS}-tensor limit; supply the original classifier weights"
        );
        let mut roles = Roles::new(source, STEM_WEIGHT, Some(DataType::Float32))
            .context("bind EfficientNet original stem convolution and storage dtype")?;
        let stem = normalized(
            &mut roles,
            &format!("{EMBEDDINGS}.convolution"),
            &format!("{EMBEDDINGS}.batchnorm"),
            [self.stem, self.channels, 3, 3],
        )?;
        let mut blocks = Vec::with_capacity(self.blocks.len());
        let mut channels = self.stem;
        for (i, b) in self.blocks.iter().enumerate() {
            let path = format!("{ENCODER}.blocks.{i}");
            let expansion = (b.input != b.expanded)
                .then(|| {
                    normalized(
                        &mut roles,
                        &format!("{path}.expansion.expand_conv"),
                        &format!("{path}.expansion.expand_bn"),
                        [b.expanded, b.input, 1, 1],
                    )
                })
                .transpose()?;
            blocks.push(SqueezeExcitedBlock {
                expansion,
                depthwise: normalized(
                    &mut roles,
                    &format!("{path}.depthwise_conv.depthwise_conv"),
                    &format!("{path}.depthwise_conv.depthwise_norm"),
                    [b.expanded, 1, b.kernel, b.kernel],
                )?,
                spatial: b.spatial,
                squeeze: pointwise(
                    &mut roles,
                    &format!("{path}.squeeze_excite.reduce"),
                    b.expanded,
                    b.squeezed,
                )?,
                excite: pointwise(
                    &mut roles,
                    &format!("{path}.squeeze_excite.expand"),
                    b.squeezed,
                    b.expanded,
                )?,
                projection: normalized(
                    &mut roles,
                    &format!("{path}.projection.project_conv"),
                    &format!("{path}.projection.project_bn"),
                    [b.output, b.expanded, 1, 1],
                )?,
                residual: b.residual,
            });
            channels = b.output;
        }
        let tail = normalized(
            &mut roles,
            &format!("{ENCODER}.top_conv"),
            &format!("{ENCODER}.top_bn"),
            [self.tail, channels, 1, 1],
        )?;
        let classifier = roles.linear("classifier", self.labels, self.tail, true)?;
        if let Some(name) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected EfficientNet tensor {name:?}; restore the original classifier namespace and MBConv roles"
            );
        }
        Ok(SqueezeExcitedMbConv {
            channels: self.channels,
            epsilon: self.epsilon,
            stem,
            stem_spatial: SpatialGeometry {
                stride: 2,
                padding: SpatialPadding::ShortLeading,
            },
            blocks,
            tail,
            pool: self.pool,
            classifier,
            tensors: roles.bindings,
        })
    }
}
