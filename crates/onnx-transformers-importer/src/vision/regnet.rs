//! RegNet classifier roles from Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
use super::{
    PreparedVision, VisionDefinition, VisionKind, label_rows, normalized_conv, spatial_projection,
};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::models::{
    conv_norm::{ConvActivation, ConvBatchNorm, ConvPadding},
    grouped_bottleneck_vision::{GroupedBottleneck, GroupedBottleneckVision, SqueezeExcitation},
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

const STEM: &str = "regnet.embedder.embedder";
pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("regnet").with_vision(prepare);

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    num_channels: usize,
    embedding_size: usize,
    hidden_sizes: Vec<usize>,
    depths: Vec<usize>,
    groups_width: usize,
    layer_type: String,
    hidden_act: String,
    downsample_in_first_stage: bool,
    output_hidden_states: bool,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<bool>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: None,
            num_channels: 3,
            embedding_size: 32,
            hidden_sizes: vec![128, 192, 512, 1088],
            depths: vec![2, 6, 12, 2],
            groups_width: 64,
            layer_type: "y".into(),
            hidden_act: "relu".into(),
            downsample_in_first_stage: true,
            output_hidden_states: false,
            num_labels: None,
            id2label: None,
            label2id: None,
            dtype: None,
            torch_dtype: None,
            _return_dict: None,
            _name_or_path: None,
            _problem_type: None,
            _transformers_version: None,
        }
    }
}

struct Stage {
    channels: usize,
    depth: usize,
    groups: usize,
    stride: usize,
    squeeze_widths: Option<[usize; 2]>,
}

fn squeeze_width(input: usize) -> usize {
    // The pinned source rounds input_channels / 4 to nearest, with ties to even.
    (input as f64 / 4.).round_ties_even() as usize
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read RegNet config.json; supply the original data-only RegNet config")?;
    ensure!(
        c.model_type == "regnet"
            && c.architectures.as_deref().is_none_or(
                |names| matches!(names, [name] if name == "RegNetForImageClassification")
            )
            && kind == VisionKind::Classification,
        "RegNet supports only RegNetForImageClassification logits; got model_type {:?} and architectures {:?}",
        c.model_type,
        c.architectures
    );
    ensure!(
        !c.output_hidden_states,
        "RegNet classification exposes only logits; output_hidden_states=true is unsupported"
    );
    ensure!(
        c.hidden_act == "relu",
        "RegNet hidden_act={:?} is unsupported; supply an original ReLU checkpoint",
        c.hidden_act
    );
    let squeeze = match c.layer_type.as_str() {
        "x" => false,
        "y" => true,
        _ => anyhow::bail!(
            "RegNet layer_type={:?} must be x or y; restore the original bottleneck configuration",
            c.layer_type
        ),
    };
    let is_dimension = |n: usize| n > 0 && i64::try_from(n).is_ok();
    ensure!(
        is_dimension(c.num_channels) && is_dimension(c.embedding_size),
        "RegNet num_channels={} and embedding_size={} must be positive Int64 dimensions",
        c.num_channels,
        c.embedding_size
    );
    ensure!(
        c.groups_width > 0,
        "RegNet groups_width must be positive; restore the original grouped convolution configuration"
    );
    ensure!(
        !c.depths.is_empty()
            && c.depths.len() == c.hidden_sizes.len()
            && c.depths.iter().all(|&depth| depth > 0)
            && c.depths
                .iter()
                .try_fold(0usize, |total, depth| total.checked_add(*depth))
                .is_some_and(|total| total <= 512)
            && c.hidden_sizes.iter().copied().all(is_dimension),
        "RegNet depths={:?} and hidden_sizes={:?} must declare matching positive stages with at most 512 blocks",
        c.depths,
        c.hidden_sizes
    );
    let labels = label_rows(
        "RegNet",
        c.num_labels,
        c.id2label.as_ref(),
        c.label2id.as_ref(),
    )?;
    // The shared convolution and BatchNorm graph computes in Float32, so only
    // original explicitly declared Float32 storage has the same precision.
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "RegNet requires original Float32 weights declared by dtype or torch_dtype; got {dtype:?}"
    );
    let mut stages = Vec::with_capacity(c.depths.len());
    let mut input = c.embedding_size;
    for (i, (&depth, &channels)) in c.depths.iter().zip(&c.hidden_sizes).enumerate() {
        let groups = (channels / c.groups_width).max(1);
        ensure!(
            channels.is_multiple_of(groups),
            "RegNet stage {i} hidden size {channels} is not divisible by the {groups} groups implied by groups_width={}",
            c.groups_width
        );
        let squeeze_widths = if squeeze {
            let first = squeeze_width(input);
            let later = squeeze_width(channels);
            ensure!(
                first > 0 && (depth == 1 || later > 0),
                "RegNet stage {i} would round squeeze-excitation input channels ({input} first, {channels} later) to a zero-width projection; restore the original stage widths"
            );
            Some([first, later])
        } else {
            None
        };
        stages.push(Stage {
            channels,
            depth,
            groups,
            stride: if i > 0 || c.downsample_in_first_stage {
                2
            } else {
                1
            },
            squeeze_widths,
        });
        input = channels;
    }
    let channels = c.num_channels;
    let embedding_size = c.embedding_size;
    Ok(Box::new(move |source| {
        let model = bind(channels, embedding_size, &stages, labels, source)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            Ok(super::VisionGeometry::spatial(model.build(limits)?))
        }))
    }))
}

fn convolution(
    roles: &mut Roles<'_>,
    path: &str,
    shape: [usize; 4],
    stride: usize,
    groups: usize,
    activation: ConvActivation,
) -> Result<ConvBatchNorm> {
    normalized_conv(
        roles,
        path,
        shape,
        stride,
        groups,
        ConvPadding::Symmetric,
        activation,
    )
}

fn bind(
    channels: usize,
    embedding_size: usize,
    stages: &[Stage],
    labels: usize,
    source: &AdmittedSafeTensors,
) -> Result<GroupedBottleneckVision> {
    ensure!(
        source.tensors().count() <= 16_384,
        "RegNet checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    let mut roles = Roles::new(
        source,
        &format!("{STEM}.convolution.weight"),
        Some(DataType::Float32),
    )
    .context("bind the RegNet stem convolution in the original regnet namespace")?;
    let relu = ConvActivation::Relu;
    let linear = ConvActivation::None;
    let stem = convolution(
        &mut roles,
        STEM,
        [embedding_size, channels, 3, 3],
        2,
        1,
        relu,
    )?;
    let mut blocks = Vec::new();
    let mut input = embedding_size;
    for (i, stage) in stages.iter().enumerate() {
        let out = stage.channels;
        for j in 0..stage.depth {
            let path = format!("regnet.encoder.stages.{i}.layers.{j}");
            let stride = if j == 0 { stage.stride } else { 1 };
            let shortcut = if input != out || stride != 1 {
                Some(convolution(
                    &mut roles,
                    &format!("{path}.shortcut"),
                    [out, input, 1, 1],
                    stride,
                    1,
                    linear,
                )?)
            } else {
                None
            };
            let entry = convolution(
                &mut roles,
                &format!("{path}.layer.0"),
                [out, input, 1, 1],
                1,
                1,
                relu,
            )?;
            let spatial = convolution(
                &mut roles,
                &format!("{path}.layer.1"),
                [out, out / stage.groups, 3, 3],
                stride,
                stage.groups,
                relu,
            )?;
            let (gate, exit_index) = if let Some([first, later]) = stage.squeeze_widths {
                let reduced = if j == 0 { first } else { later };
                let attention = format!("{path}.layer.2.attention");
                let reduce = spatial_projection(
                    &mut roles,
                    &format!("{attention}.0"),
                    [reduced, out, 1, 1],
                    1,
                    0,
                    1,
                )?;
                let expand = spatial_projection(
                    &mut roles,
                    &format!("{attention}.2"),
                    [out, reduced, 1, 1],
                    1,
                    0,
                    1,
                )?;
                (Some(SqueezeExcitation { reduce, expand }), 3)
            } else {
                (None, 2)
            };
            let exit = convolution(
                &mut roles,
                &format!("{path}.layer.{exit_index}"),
                [out, out, 1, 1],
                1,
                1,
                linear,
            )?;
            blocks.push(GroupedBottleneck {
                entry,
                spatial,
                gate,
                exit,
                shortcut,
            });
            input = out;
        }
    }
    let classifier = roles.linear("classifier.1", labels, input, true)?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected RegNet tensor {name:?}; restore the original classifier weights and matching stage configuration"
        );
    }
    Ok(GroupedBottleneckVision {
        channels,
        epsilon: 1e-5,
        stem,
        blocks,
        classifier,
        tensors: roles.bindings,
    })
}
