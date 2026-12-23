use super::{PreparedVision, Size, VisionDefinition, VisionKind, label_rows, normalized_conv};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::{
        conv_norm::{ConvActivation, ConvBatchNorm, ConvPadding},
        convnext::ChannelNorm,
        patch_fold_vision::{
            Bottleneck, PatchFoldVision, PatchStage, PatchTransformerBlock, SpatialStage,
        },
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("mobilevit").with_vision(prepare);

// Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c fixes these stage schedules.
const STEM_STRIDE: usize = 2;
const CONV_STAGES: [(usize, usize); 2] = [(1, 1), (3, 2)];
const PATCH_DEPTHS: [usize; 3] = [2, 4, 3];
const PATCH_STAGE_STRIDE: usize = 2;
const STEM_KEY: &str = "mobilevit.conv_stem.convolution.weight";
const MAX_IMAGE_SIDE: usize = 512;
const MAX_WIDTH: usize = 4096;
const MAX_SCORES: usize = 16 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    num_channels: Option<usize>,
    image_size: Option<Size>,
    patch_size: Option<usize>,
    hidden_sizes: Option<[usize; 3]>,
    neck_hidden_sizes: Option<[usize; 7]>,
    num_attention_heads: Option<usize>,
    mlp_ratio: Option<f64>,
    expand_ratio: Option<f64>,
    hidden_act: Option<String>,
    conv_kernel_size: Option<usize>,
    output_stride: Option<usize>,
    hidden_dropout_prob: Option<f64>,
    attention_probs_dropout_prob: Option<f64>,
    classifier_dropout_prob: Option<f64>,
    layer_norm_eps: Option<f32>,
    qkv_bias: Option<bool>,
    output_hidden_states: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "aspp_out_channels")]
    _aspp_out_channels: Option<IgnoredAny>,
    #[serde(rename = "aspp_dropout_prob")]
    _aspp_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "atrous_rates")]
    _atrous_rates: Option<IgnoredAny>,
    #[serde(rename = "semantic_loss_ignore_index")]
    _semantic_loss_ignore_index: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

struct Geometry {
    channels: usize,
    image: [usize; 2],
    patch: usize,
    neck: [usize; 7],
    hidden: [usize; 3],
    mlp: [usize; 3],
    expanded: [usize; 5],
    heads: usize,
    kernel: usize,
    epsilon: f32,
    qkv_bias: bool,
    labels: usize,
}

fn expanded_width(input: usize, ratio: f64) -> Result<usize> {
    let value = (input as f64 * ratio).round_ties_even();
    ensure!(
        (0. ..=MAX_WIDTH as f64).contains(&value),
        "MobileViT expand_ratio={ratio} with {input} channels exceeds the width limit {MAX_WIDTH}"
    );
    let mut width = ((value as usize + 4) / 8 * 8).max(8);
    if (width as f64) < 0.9 * value {
        width += 8;
    }
    Ok(width)
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    let c: Config = serde_json::from_slice(bytes).context(
        "read MobileViT config.json; supply the original MobileViTForImageClassification config with a scalar patch_size",
    )?;
    ensure!(
        c.model_type == "mobilevit"
            && kind == VisionKind::Classification
            && c.architectures
                .as_deref()
                .is_none_or(|a| matches!(a, [name] if name == "MobileViTForImageClassification")),
        "MobileViT supports the MobileViTForImageClassification logits route only; got model_type {:?} and architectures {:?}",
        c.model_type,
        c.architectures
    );
    ensure!(
        c.output_stride.unwrap_or(32) == 32
            && c.hidden_act.as_deref().is_none_or(|name| name == "silu")
            && !c.output_hidden_states.unwrap_or(false),
        "MobileViT requires output_stride=32, hidden_act=silu and output_hidden_states=false; dilated stages, other activations and intermediate output ports are not supported"
    );
    for (name, value) in [
        ("hidden_dropout_prob", c.hidden_dropout_prob),
        (
            "attention_probs_dropout_prob",
            c.attention_probs_dropout_prob,
        ),
        ("classifier_dropout_prob", c.classifier_dropout_prob),
    ] {
        ensure!(
            value.is_none_or(|p| (0. ..=1.).contains(&p)),
            "MobileViT {name} must be a probability in [0, 1], got {value:?}"
        );
    }
    let channels = c.num_channels.unwrap_or(3);
    let image = match c.image_size.unwrap_or(Size::Scalar(256)) {
        Size::Scalar(side) => [side; 2],
        Size::Pair(size) => size,
    };
    let patch = c.patch_size.unwrap_or(2);
    let neck = c
        .neck_hidden_sizes
        .unwrap_or([16, 32, 64, 96, 128, 160, 640]);
    let hidden = c.hidden_sizes.unwrap_or([144, 192, 240]);
    let heads = c.num_attention_heads.unwrap_or(4);
    let kernel = c.conv_kernel_size.unwrap_or(3);
    let epsilon = c.layer_norm_eps.unwrap_or(1e-5);
    ensure!(
        (1..=MAX_WIDTH).contains(&channels)
            && neck
                .into_iter()
                .chain(hidden)
                .all(|n| (1..=MAX_WIDTH).contains(&n)),
        "MobileViT num_channels, neck_hidden_sizes and hidden_sizes must be in 1..={MAX_WIDTH}; got {channels}, {neck:?}, {hidden:?}"
    );
    ensure!(
        heads > 0 && hidden.iter().all(|n| n.is_multiple_of(heads)),
        "MobileViT num_attention_heads={heads} must be positive and divide all hidden_sizes {hidden:?}"
    );
    ensure!(
        (1..=15).contains(&kernel) && !kernel.is_multiple_of(2),
        "MobileViT conv_kernel_size={kernel} must be a positive odd kernel no larger than 15"
    );
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "MobileViT layer_norm_eps={epsilon} must be finite and positive"
    );
    ensure!(
        image.iter().all(|n| (1..=MAX_IMAGE_SIDE).contains(n))
            && (1..=MAX_IMAGE_SIDE).contains(&patch),
        "MobileViT image_size={image:?} and patch_size={patch} require positive sides no larger than {MAX_IMAGE_SIDE}"
    );
    let [mut h, mut w] = image;
    for stride in [STEM_STRIDE]
        .into_iter()
        .chain(CONV_STAGES.map(|(_, stride)| stride))
    {
        h = h.div_ceil(stride);
        w = w.div_ceil(stride);
    }
    for (index, _) in PATCH_DEPTHS.into_iter().enumerate() {
        h = h.div_ceil(PATCH_STAGE_STRIDE);
        w = w.div_ceil(PATCH_STAGE_STRIDE);
        ensure!(
            h.is_multiple_of(patch) && w.is_multiple_of(patch),
            "MobileViT patch stage {index} has {h}x{w} features at image_size={image:?}, not divisible by patch_size={patch}; choose an aligned static input profile (bilinear patch resizing is unsupported)"
        );
        let tokens = (h / patch) * (w / patch);
        let scores = (h * w)
            .checked_mul(tokens)
            .and_then(|n| n.checked_mul(heads));
        ensure!(
            scores.is_some_and(|n| n <= MAX_SCORES),
            "MobileViT patch stage {index} exceeds {MAX_SCORES} attention score elements; choose a smaller static image_size"
        );
    }
    let mlp_ratio = c.mlp_ratio.unwrap_or(2.);
    let expand_ratio = c.expand_ratio.unwrap_or(4.);
    ensure!(
        mlp_ratio.is_finite() && mlp_ratio > 0. && expand_ratio.is_finite() && expand_ratio > 0.,
        "MobileViT mlp_ratio={mlp_ratio} and expand_ratio={expand_ratio} must be finite and positive"
    );
    let mlp = hidden.map(|n| (n as f64 * mlp_ratio).trunc());
    ensure!(
        mlp.iter().all(|n| (1. ..=MAX_WIDTH as f64).contains(n)),
        "MobileViT mlp_ratio={mlp_ratio} yields widths {mlp:?}; use original MLP widths in 1..={MAX_WIDTH}"
    );
    let expanded = [
        expanded_width(neck[0], expand_ratio)?,
        expanded_width(neck[1], expand_ratio)?,
        expanded_width(neck[2], expand_ratio)?,
        expanded_width(neck[3], expand_ratio)?,
        expanded_width(neck[4], expand_ratio)?,
    ];
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let g = Geometry {
        channels,
        image,
        patch,
        neck,
        hidden,
        mlp: mlp.map(|n| n as usize),
        expanded,
        heads,
        kernel,
        epsilon,
        qkv_bias: c.qkv_bias.unwrap_or(true),
        labels: label_rows(
            "MobileViT",
            c.num_labels,
            c.id2label.as_ref(),
            c.label2id.as_ref(),
        )?,
    };
    Ok(Box::new(move |source| {
        let model = definition(g, dtype, source)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            let [height, width] = model.image_size;
            let (graph, labels) = model.build(limits)?;
            Ok(super::VisionGeometry::projected(
                graph,
                (width, height),
                None,
                labels,
            ))
        }))
    }))
}

fn conv(
    roles: &mut Roles<'_>,
    name: &str,
    shape: [usize; 4],
    stride: usize,
    groups: usize,
) -> Result<ConvBatchNorm> {
    normalized_conv(
        roles,
        name,
        shape,
        stride,
        groups,
        ConvPadding::Symmetric,
        ConvActivation::None,
    )
}

fn bottleneck(
    roles: &mut Roles<'_>,
    name: &str,
    input: usize,
    output: usize,
    expanded: usize,
    stride: usize,
) -> Result<Bottleneck> {
    Ok(Bottleneck {
        expand: conv(
            roles,
            &format!("{name}.expand_1x1"),
            [expanded, input, 1, 1],
            1,
            1,
        )?,
        depthwise: conv(
            roles,
            &format!("{name}.conv_3x3"),
            [expanded, 1, 3, 3],
            stride,
            expanded,
        )?,
        reduce: conv(
            roles,
            &format!("{name}.reduce_1x1"),
            [output, expanded, 1, 1],
            1,
            1,
        )?,
        residual: stride == 1 && input == output,
    })
}

fn norm(roles: &mut Roles<'_>, name: &str, width: usize, epsilon: f32) -> Result<ChannelNorm> {
    Ok(ChannelNorm {
        scale: roles.take(&format!("{name}.weight"), &[width])?,
        bias: roles.take(&format!("{name}.bias"), &[width])?,
        epsilon,
    })
}

fn definition(
    g: Geometry,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<PatchFoldVision> {
    ensure!(
        source.tensors().count() <= 16_384,
        "MobileViT checkpoint exceeds the 16384-tensor limit; restore the original classification checkpoint"
    );
    ensure!(
        source.tensors().any(|(key, _)| key == STEM_KEY),
        "MobileViT classifier is missing {STEM_KEY:?}; restore the original mobilevit backbone namespace"
    );
    let mut roles = Roles::new(source, STEM_KEY, dtype)?;
    let stem = conv(
        &mut roles,
        "mobilevit.conv_stem",
        [g.neck[0], g.channels, 3, 3],
        STEM_STRIDE,
        1,
    )?;
    let mut stages = Vec::new();
    for (stage, (depth, stride)) in CONV_STAGES.into_iter().enumerate() {
        let output = g.neck[stage + 1];
        let mut blocks = Vec::new();
        for i in 0..depth {
            let input_index = stage + usize::from(i != 0);
            blocks.push(bottleneck(
                &mut roles,
                &format!("mobilevit.encoder.layer.{stage}.layer.{i}"),
                g.neck[input_index],
                output,
                g.expanded[input_index],
                if i == 0 { stride } else { 1 },
            )?);
        }
        stages.push(SpatialStage::Bottlenecks(blocks));
    }
    for (i, depth) in PATCH_DEPTHS.into_iter().enumerate() {
        let stage = CONV_STAGES.len() + i;
        let name = format!("mobilevit.encoder.layer.{stage}");
        let out = g.neck[stage + 1];
        let hidden = g.hidden[i];
        let mlp = g.mlp[i];
        let kernel = g.kernel;
        let downsample = bottleneck(
            &mut roles,
            &format!("{name}.downsampling_layer"),
            g.neck[stage],
            out,
            g.expanded[stage],
            PATCH_STAGE_STRIDE,
        )?;
        let local = conv(
            &mut roles,
            &format!("{name}.conv_kxk"),
            [out, out, kernel, kernel],
            1,
            1,
        )?;
        let embed = roles.take(
            &format!("{name}.conv_1x1.convolution.weight"),
            &[hidden, out, 1, 1],
        )?;
        let mut blocks = Vec::with_capacity(depth);
        for j in 0..depth {
            let block = format!("{name}.transformer.layer.{j}");
            let qkv = format!("{block}.attention.attention");
            blocks.push(PatchTransformerBlock {
                attention_norm: norm(
                    &mut roles,
                    &format!("{block}.layernorm_before"),
                    hidden,
                    g.epsilon,
                )?,
                query: roles.linear(&format!("{qkv}.query"), hidden, hidden, g.qkv_bias)?,
                key: roles.linear(&format!("{qkv}.key"), hidden, hidden, g.qkv_bias)?,
                value: roles.linear(&format!("{qkv}.value"), hidden, hidden, g.qkv_bias)?,
                attention_output: roles.linear(
                    &format!("{block}.attention.output.dense"),
                    hidden,
                    hidden,
                    true,
                )?,
                mlp_norm: norm(
                    &mut roles,
                    &format!("{block}.layernorm_after"),
                    hidden,
                    g.epsilon,
                )?,
                mlp_expand: roles.linear(
                    &format!("{block}.intermediate.dense"),
                    mlp,
                    hidden,
                    true,
                )?,
                mlp_reduce: roles.linear(&format!("{block}.output.dense"), hidden, mlp, true)?,
            });
        }
        stages.push(SpatialStage::Patches(Box::new(PatchStage {
            downsample,
            local,
            embed,
            patch_size: [g.patch; 2],
            heads: g.heads,
            blocks,
            final_norm: norm(&mut roles, &format!("{name}.layernorm"), hidden, g.epsilon)?,
            project: conv(
                &mut roles,
                &format!("{name}.conv_projection"),
                [out, hidden, 1, 1],
                1,
                1,
            )?,
            fuse: conv(
                &mut roles,
                &format!("{name}.fusion"),
                [out, 2 * out, kernel, kernel],
                1,
                1,
            )?,
        })));
    }
    let tail = conv(
        &mut roles,
        "mobilevit.conv_1x1_exp",
        [g.neck[6], g.neck[5], 1, 1],
        1,
        1,
    )?;
    let classifier = roles.linear("classifier", g.labels, g.neck[6], true)?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected MobileViT tensor {name:?}; restore the original classification checkpoint and config"
        );
    }
    Ok(PatchFoldVision {
        image_size: g.image,
        channels: g.channels,
        batch_norm_epsilon: 1e-5,
        activation: Activation::Silu,
        stem,
        stages,
        tail,
        classifier,
        tensors: roles.bindings,
    })
}
