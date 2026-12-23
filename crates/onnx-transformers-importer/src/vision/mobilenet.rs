use super::{PreparedVision, VisionDefinition, VisionKind, label_rows, normalized_conv};
use crate::{Roles, config::declared_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::models::{
    conv_norm::{ConvActivation, ConvPadding},
    mobilenet::{InvertedResidual, MobileNet},
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

// The source constructor fixes this topology; config scales its channel widths.
const PROJECTED: [usize; 17] = [
    16, 24, 24, 32, 32, 32, 64, 64, 64, 64, 96, 96, 96, 160, 160, 160, 320,
];
const STRIDES: [usize; 16] = [2, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1];
const FIRST: &str = "conv_stem.first_conv.convolution.weight";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    num_channels: Option<usize>,
    depth_multiplier: Option<f64>,
    depth_divisible_by: Option<usize>,
    min_depth: Option<usize>,
    expand_ratio: Option<f64>,
    output_stride: Option<usize>,
    first_layer_is_expansion: Option<bool>,
    finegrained_output: Option<bool>,
    hidden_act: Option<String>,
    tf_padding: Option<bool>,
    layer_norm_eps: Option<f32>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "image_size")]
    _image_size: Option<IgnoredAny>,
    #[serde(rename = "classifier_dropout_prob")]
    _classifier_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "semantic_loss_ignore_index")]
    _semantic_loss_ignore_index: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

struct Geometry {
    channels: usize,
    stem_width: usize,
    projected: Vec<usize>,
    expanded: Vec<usize>,
    tail_width: usize,
    stem_expands: bool,
    padding: ConvPadding,
    epsilon: f32,
    labels: Option<usize>,
}

fn rounded_width(value: f64, divisor: usize, minimum: usize) -> Result<usize> {
    let value = value.round_ties_even();
    ensure!(
        (0. ..usize::MAX as f64).contains(&value),
        "MobileNetV2 scaled channel width {value} exceeds its representable range; restore the original width multipliers"
    );
    let value = value as usize;
    let mut width = (value.checked_add(divisor / 2).context(
        "MobileNetV2 channel rounding overflows; restore depth_divisible_by and width multipliers",
    )? / divisor
        * divisor)
        .max(minimum);
    if (width as f64) < 0.9 * value as f64 {
        width = width.checked_add(divisor).context(
            "MobileNetV2 channel correction overflows; restore the original channel geometry",
        )?;
    }
    ensure!(
        width > 0 && i64::try_from(width).is_ok(),
        "MobileNetV2 rounded channel width {width} must be positive and fit ONNX Int64; restore the original width multipliers"
    );
    Ok(width)
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    let c: Config = serde_json::from_slice(bytes).context(
        "read MobileNetV2 config.json; supply the original data-only MobileNetV2 config",
    )?;
    let classifier = match c.architectures.as_deref() {
        None => kind == VisionKind::Classification,
        Some([name]) if name == "MobileNetV2Model" => false,
        Some([name]) if name == "MobileNetV2ForImageClassification" => true,
        _ => anyhow::bail!(
            "MobileNetV2 import requires MobileNetV2Model or MobileNetV2ForImageClassification; got {:?}",
            c.architectures
        ),
    };
    ensure!(
        classifier || kind == VisionKind::Features,
        "MobileNetV2 classification requires MobileNetV2ForImageClassification; use the feature importer for MobileNetV2Model"
    );
    ensure!(
        c.output_stride.unwrap_or(32) == 32 && c.hidden_act.as_deref().is_none_or(|a| a == "relu6"),
        "MobileNetV2 requires the original ReLU6 output_stride=32 profile; dilated output strides or another activation are unsupported"
    );
    let channels = c.num_channels.unwrap_or(3);
    let divisor = c.depth_divisible_by.unwrap_or(8);
    let minimum = c.min_depth.unwrap_or(8);
    let depth = c.depth_multiplier.unwrap_or(1.);
    let expand = c.expand_ratio.unwrap_or(6.);
    ensure!(
        channels > 0
            && i64::try_from(channels).is_ok()
            && divisor > 0
            && minimum > 0
            && depth.is_finite()
            && depth > 0.
            && expand.is_finite()
            && expand > 0.,
        "MobileNetV2 requires positive channel/rounding dimensions and finite positive depth_multiplier and expand_ratio"
    );
    let scale = |nominal| rounded_width(nominal as f64 * depth, divisor, minimum);
    let projected = PROJECTED
        .into_iter()
        .map(scale)
        .collect::<Result<Vec<_>>>()?;
    let expanded = projected[..STRIDES.len()]
        .iter()
        .map(|&input| rounded_width(input as f64 * expand, divisor, minimum))
        .collect::<Result<Vec<_>>>()?;
    let tail_width = if c.finegrained_output.unwrap_or(true) && depth < 1. {
        1280
    } else {
        scale(1280)?
    };
    let epsilon = c.layer_norm_eps.unwrap_or(1e-3);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "MobileNetV2 layer_norm_eps must be finite and positive; restore the original BatchNorm epsilon"
    );
    let labels = classifier
        .then(|| {
            label_rows(
                "MobileNetV2",
                c.num_labels,
                c.id2label.as_ref(),
                c.label2id.as_ref(),
            )
        })
        .transpose()?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let g = Geometry {
        channels,
        stem_width: scale(32)?,
        projected,
        expanded,
        tail_width,
        epsilon,
        labels,
        stem_expands: !c.first_layer_is_expansion.unwrap_or(true),
        padding: if c.tf_padding.unwrap_or(true) {
            ConvPadding::SameUpper
        } else {
            ConvPadding::Symmetric
        },
    };
    Ok(Box::new(move |source| {
        definition(g, dtype, kind, source).map(|d| VisionDefinition::MobileNet(Box::new(d)))
    }))
}

fn definition(
    g: Geometry,
    dtype: Option<DataType>,
    kind: VisionKind,
    source: &AdmittedSafeTensors,
) -> Result<MobileNet> {
    ensure!(
        source.tensors().count() <= 16_384,
        "MobileNetV2 checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    let prefixed = format!("mobilenet_v2.{FIRST}");
    let bare = source.tensors().any(|(name, _)| name == FIRST);
    let has_prefix = source.tensors().any(|(name, _)| name == prefixed);
    ensure!(
        bare != has_prefix,
        "MobileNetV2 requires exactly one original stem key ({FIRST} or {prefixed}); restore a single source namespace"
    );
    let key = |stem: &str| {
        if bare {
            stem.to_owned()
        } else {
            format!("mobilenet_v2.{stem}")
        }
    };
    let mut roles = Roles::new(source, &key(FIRST), dtype)?;
    let stem_width = g.stem_width;
    let relu6 = ConvActivation::Relu6;
    let linear = ConvActivation::None;
    let mut conv = |stem: &str, dims, stride, groups, activation| {
        normalized_conv(
            &mut roles,
            &key(stem),
            dims,
            stride,
            groups,
            g.padding,
            activation,
        )
    };
    let mut stem = vec![conv(
        "conv_stem.first_conv",
        [stem_width, g.channels, 3, 3],
        2,
        1,
        relu6,
    )?];
    if g.stem_expands {
        stem.push(conv(
            "conv_stem.expand_1x1",
            [stem_width, stem_width, 1, 1],
            1,
            1,
            relu6,
        )?);
    }
    stem.push(conv(
        "conv_stem.conv_3x3",
        [stem_width, 1, 3, 3],
        1,
        stem_width,
        relu6,
    )?);
    stem.push(conv(
        "conv_stem.reduce_1x1",
        [g.projected[0], stem_width, 1, 1],
        1,
        1,
        linear,
    )?);
    let mut blocks = Vec::with_capacity(STRIDES.len());
    for (index, stride) in STRIDES.into_iter().enumerate() {
        let input = g.projected[index];
        let output = g.projected[index + 1];
        let mid = g.expanded[index];
        blocks.push(InvertedResidual {
            layers: [
                conv(
                    &format!("layer.{index}.expand_1x1"),
                    [mid, input, 1, 1],
                    1,
                    1,
                    relu6,
                )?,
                conv(
                    &format!("layer.{index}.conv_3x3"),
                    [mid, 1, 3, 3],
                    stride,
                    mid,
                    relu6,
                )?,
                conv(
                    &format!("layer.{index}.reduce_1x1"),
                    [output, mid, 1, 1],
                    1,
                    1,
                    linear,
                )?,
            ],
            residual: stride == 1 && input == output,
        });
    }
    let tail = conv(
        "conv_1x1",
        [g.tail_width, g.projected[STRIDES.len()], 1, 1],
        1,
        1,
        relu6,
    )?;
    let classifier = match kind {
        VisionKind::Classification => Some(
            roles.linear(
                "classifier",
                g.labels
                    .context("MobileNetV2 classification requires the original label geometry")?,
                g.tail_width,
                true,
            )?,
        ),
        VisionKind::Features => {
            if let Some(labels) = g.labels {
                roles.omit("classifier.weight", &[labels, g.tail_width])?;
                roles.omit("classifier.bias", &[labels])?;
            }
            None
        }
    };
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected MobileNetV2 tensor {name:?}; restore the original classification or feature checkpoint"
        );
    }
    Ok(MobileNet {
        channels: g.channels,
        epsilon: g.epsilon,
        stem,
        blocks,
        tail,
        classifier,
        tensors: roles.bindings,
    })
}
