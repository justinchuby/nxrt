use super::{PreparedVision, VisionDefinition, VisionKind, label_rows};
use crate::{Roles, config::declared_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::models::resnet::{ConvBatchNorm, ResNet, ResidualBlock};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

const STEM: &str = "embedder.embedder";

#[derive(Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum LayerKind {
    Basic,
    #[default]
    Bottleneck,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    depths: Vec<usize>,
    hidden_sizes: Vec<usize>,
    embedding_size: usize,
    num_channels: Option<usize>,
    layer_type: Option<LayerKind>,
    hidden_act: Option<String>,
    downsample_in_first_stage: Option<bool>,
    downsample_in_bottleneck: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read ResNet config.json; supply the original data-only ResNet config")?;
    let classifier = match c.architectures.as_deref() {
        None => kind == VisionKind::Classification,
        Some([name]) if name == "ResNetModel" => false,
        Some([name]) if name == "ResNetForImageClassification" => true,
        _ => anyhow::bail!(
            "ResNet import requires ResNetModel or ResNetForImageClassification; got {:?}",
            c.architectures
        ),
    };
    ensure!(
        classifier || kind == VisionKind::Features,
        "ResNet classification requires ResNetForImageClassification; use the feature importer for ResNetModel"
    );
    ensure!(
        c.hidden_act.as_deref().is_none_or(|act| act == "relu"),
        "ResNet hidden_act={:?} is unsupported; supply an original ReLU checkpoint",
        c.hidden_act
    );
    let layer = c.layer_type.unwrap_or_default();
    let channels = c.num_channels.unwrap_or(3);
    ensure!(
        channels > 0
            && i64::try_from(channels).is_ok()
            && c.embedding_size > 0
            && i64::try_from(c.embedding_size).is_ok(),
        "ResNet num_channels={channels} and embedding_size={} must be positive Int64 dimensions; restore the original stem",
        c.embedding_size
    );
    ensure!(
        !c.depths.is_empty()
            && c.depths.len() == c.hidden_sizes.len()
            && c.depths.iter().all(|&count| count > 0)
            && c.depths
                .iter()
                .try_fold(0usize, |a, b| a.checked_add(*b))
                .is_some_and(|count| count <= 512)
            && c.hidden_sizes.iter().all(|&n| n > 0
                && i64::try_from(n).is_ok()
                && (layer == LayerKind::Basic || n.is_multiple_of(4))),
        "ResNet depths={:?} and hidden_sizes={:?} must declare matching positive stages with at most 512 blocks; bottleneck widths must be divisible by four",
        c.depths,
        c.hidden_sizes
    );
    ensure!(
        layer == LayerKind::Bottleneck || c.downsample_in_bottleneck != Some(true),
        "ResNet downsample_in_bottleneck is not an option for Basic blocks; restore the original stage config"
    );
    let labels = classifier
        .then(|| {
            label_rows(
                "ResNet",
                c.num_labels,
                c.id2label.as_ref(),
                c.label2id.as_ref(),
            )
        })
        .transpose()?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        definition(c, layer, channels, labels, dtype, kind, source)
            .map(|d| VisionDefinition::Residual(Box::new(d)))
    }))
}

fn conv(
    roles: &mut Roles<'_>,
    stem: &str,
    input: usize,
    output: usize,
    kernel: usize,
    stride: usize,
    relu: bool,
) -> Result<ConvBatchNorm> {
    let weight = roles.take(
        &format!("{stem}.convolution.weight"),
        &[output, input, kernel, kernel],
    )?;
    let batches = format!("{stem}.normalization.num_batches_tracked");
    if let Some(tensor) = roles.source.remove(batches.as_str()) {
        ensure!(
            tensor.dtype == DataType::Int64 && tensor.shape.is_empty(),
            "ResNet training counter {batches:?} must be the original Int64 scalar; restore the checkpoint buffer"
        );
    }
    let mut norm = Vec::with_capacity(4);
    for role in ["weight", "bias", "running_mean", "running_var"] {
        norm.push(roles.take(&format!("{stem}.normalization.{role}"), &[output])?);
    }
    let norm = norm.try_into().expect("four declared BatchNorm roles");
    Ok(ConvBatchNorm {
        weight,
        norm,
        stride,
        relu,
    })
}

fn definition(
    c: Config,
    layer: LayerKind,
    channels: usize,
    labels: Option<usize>,
    dtype: Option<DataType>,
    kind: VisionKind,
    source: &AdmittedSafeTensors,
) -> Result<ResNet> {
    ensure!(
        source.tensors().count() <= 16_384,
        "ResNet checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    let stem_weight = format!("{STEM}.convolution.weight");
    let prefixed = format!("resnet.{stem_weight}");
    let bare = source.tensors().any(|(name, _)| name == stem_weight);
    let has_prefix = source.tensors().any(|(name, _)| name == prefixed);
    ensure!(
        bare != has_prefix,
        "ResNet requires exactly one original stem key ({stem_weight} or {prefixed}); restore a single source namespace"
    );
    let prefix = if bare { "" } else { "resnet." };
    let mut roles = Roles::new(source, &format!("{prefix}{stem_weight}"), dtype)?;
    let stem = conv(
        &mut roles,
        &format!("{prefix}{STEM}"),
        channels,
        c.embedding_size,
        7,
        2,
        true,
    )?;
    let mut blocks = Vec::new();
    let mut input = c.embedding_size;
    for (stage, (&depth, &output)) in c.depths.iter().zip(&c.hidden_sizes).enumerate() {
        let stage_stride = if stage > 0 || c.downsample_in_first_stage.unwrap_or(false) {
            2
        } else {
            1
        };
        for index in 0..depth {
            let path = format!("{prefix}encoder.stages.{stage}.layers.{index}");
            let stride = if index == 0 { stage_stride } else { 1 };
            let shortcut = if input != output || stride != 1 {
                Some(conv(
                    &mut roles,
                    &format!("{path}.shortcut"),
                    input,
                    output,
                    1,
                    stride,
                    false,
                )?)
            } else {
                None
            };
            let specs = match layer {
                LayerKind::Basic => vec![(input, output, 3, stride), (output, output, 3, 1)],
                LayerKind::Bottleneck => {
                    let middle = output / 4;
                    let first = c.downsample_in_bottleneck.unwrap_or(false) && index == 0;
                    vec![
                        (input, middle, 1, if first { stride } else { 1 }),
                        (middle, middle, 3, if first { 1 } else { stride }),
                        (middle, output, 1, 1),
                    ]
                }
            };
            let main = specs
                .iter()
                .enumerate()
                .map(|(i, &(input, output, kernel, stride))| {
                    conv(
                        &mut roles,
                        &format!("{path}.layer.{i}"),
                        input,
                        output,
                        kernel,
                        stride,
                        i + 1 < specs.len(),
                    )
                })
                .collect::<Result<_>>()?;
            blocks.push(ResidualBlock { main, shortcut });
            input = output;
        }
    }
    let classifier = if kind == VisionKind::Classification {
        Some(roles.linear(
            "classifier.1",
            labels.context("ResNet classification requires the original label geometry")?,
            input,
            true,
        )?)
    } else {
        if let Some(labels) = labels {
            roles.omit("classifier.1.weight", &[labels, input])?;
            roles.omit("classifier.1.bias", &[labels])?;
        }
        None
    };
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected ResNet tensor {name:?}; restore the original classification checkpoint and stage geometry"
        );
    }
    Ok(ResNet {
        channels,
        epsilon: 1e-5,
        stem,
        blocks,
        classifier,
        tensors: roles.bindings,
    })
}
