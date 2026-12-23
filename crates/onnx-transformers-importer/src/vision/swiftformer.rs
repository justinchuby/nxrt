use super::{
    PreparedVision, Size, VisionDefinition, VisionGeometry, VisionKind, spatial_projection,
};
use crate::{
    Roles,
    config::{declared_dtype, label_rows},
    family_registry::FamilyRegistration,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    builder::Parameter,
    models::additive_spatial_attention::{
        AdditiveMixer, AdditiveSpatialAttention, AdditiveStage, ConvolutionalMixer,
        DistilledSpatialHead, NormalizedProjection, PointwiseMlp,
    },
    nn::{Activation, Linear},
};
use serde::Deserialize;
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("swiftformer").with_vision(prepare);

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    num_channels: Option<usize>,
    depths: Option<Vec<usize>>,
    embed_dims: Option<Vec<usize>>,
    downsamples: Option<Vec<bool>>,
    mlp_ratio: Option<usize>,
    hidden_act: Option<String>,
    down_patch_size: Option<Size>,
    down_stride: Option<usize>,
    down_pad: Option<usize>,
    batch_norm_eps: Option<f32>,
    use_layer_scale: Option<bool>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

struct Geometry {
    channels: usize,
    depths: Vec<usize>,
    widths: Vec<usize>,
    downsamples: Vec<bool>,
    ratio: usize,
    eps: f32,
    patch: [usize; 2],
    stride: usize,
    pad: usize,
    activation: Activation,
    scales: bool,
    labels: Option<usize>,
    classify: bool,
}

fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    let c: Config =
        serde_json::from_slice(bytes).context("read original SwiftFormer config.json")?;
    ensure!(
        c.model_type == "swiftformer",
        "SwiftFormer requires model_type=swiftformer"
    );
    ensure!(
        c.output_attentions != Some(true) && c.output_hidden_states != Some(true),
        "SwiftFormer imports final features or logits; disable optional encoder diagnostics"
    );
    let classify = kind == VisionKind::Classification;
    let checkpoint_head = match c.architectures.as_deref() {
        None => classify,
        Some([name]) if name == "SwiftFormerForImageClassification" => true,
        Some([name]) if !classify && name == "SwiftFormerModel" => false,
        _ => anyhow::bail!(
            "SwiftFormer requires its original base or image classification architecture, got {:?}",
            c.architectures
        ),
    };
    let depths = c.depths.unwrap_or_else(|| vec![3, 3, 6, 4]);
    let widths = c.embed_dims.unwrap_or_else(|| vec![48, 56, 112, 220]);
    let downsamples = c.downsamples.unwrap_or_else(|| vec![true; 4]);
    let channels = c.num_channels.unwrap_or(3);
    let ratio = c.mlp_ratio.unwrap_or(4);
    let eps = c.batch_norm_eps.unwrap_or(1e-5);
    let stride = c.down_stride.unwrap_or(2);
    let pad = c.down_pad.unwrap_or(1);
    let patch = match c.down_patch_size.unwrap_or(Size::Scalar(3)) {
        Size::Scalar(side) => [side; 2],
        Size::Pair(pair) => pair,
    };
    let positive = |n: usize| n > 0 && i64::try_from(n).is_ok();
    ensure!(
        !depths.is_empty()
            && depths.len() == widths.len()
            && downsamples.len() >= depths.len() - 1
            && depths
                .iter()
                .try_fold(0usize, |n, &d| n.checked_add(d))
                .is_some_and(|n| (2..=512).contains(&n))
            && depths.iter().all(|&d| d > 0)
            && widths[0] >= 2
            && widths
                .iter()
                .all(|&w| positive(w) && w.checked_mul(ratio).is_some_and(positive))
            && [channels, stride, patch[0], patch[1]]
                .into_iter()
                .all(positive)
            && i64::try_from(pad).is_ok()
            && eps.is_finite()
            && eps > 0.,
        "SwiftFormer needs aligned nonempty stages, valid widths, positive depths and downsample geometry, and finite positive BatchNorm epsilon"
    );
    let labels = checkpoint_head
        .then(|| {
            label_rows(
                "SwiftFormer",
                c.num_labels,
                c.id2label.as_ref(),
                c.label2id.as_ref(),
            )
        })
        .transpose()?;
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        name => anyhow::bail!(
            "SwiftFormer hidden_act={name:?} is unsupported; supply an original GELU, ReLU or SiLU checkpoint"
        ),
    };
    let geometry = Geometry {
        channels,
        depths,
        widths,
        downsamples,
        ratio,
        eps,
        patch,
        stride,
        pad,
        activation,
        scales: c.use_layer_scale.unwrap_or(true),
        labels,
        classify,
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "SwiftFormer requires explicitly declared original Float32 weights, got {dtype:?}; do not retype checkpoint tensors"
    );
    Ok(Box::new(move |source| {
        let model = bind(geometry, dtype, source)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            Ok(VisionGeometry::spatial(model.build(limits)?))
        }))
    }))
}

fn bn(roles: &mut Roles<'_>, stem: &str, width: usize) -> Result<[Parameter; 4]> {
    let counter = format!("{stem}.num_batches_tracked");
    if let Some(tensor) = roles.source.remove(counter.as_str()) {
        ensure!(
            tensor.dtype == DataType::Int64 && tensor.shape.is_empty(),
            "SwiftFormer {counter:?} must have original scalar Int64 storage"
        );
    }
    let mut role = |suffix| roles.take_parameter(&format!("{stem}.{suffix}"), &[width]);
    Ok([
        role("weight")?,
        role("bias")?,
        role("running_mean")?,
        role("running_var")?,
    ])
}

fn mlp(
    roles: &mut Roles<'_>,
    path: &str,
    names: [&str; 2],
    width: usize,
    inner: usize,
    activation: Activation,
) -> Result<PointwiseMlp> {
    Ok(PointwiseMlp {
        expand: spatial_projection(
            roles,
            &format!("{path}.{}", names[0]),
            [inner, width, 1, 1],
            1,
            0,
            1,
        )?,
        contract: spatial_projection(
            roles,
            &format!("{path}.{}", names[1]),
            [width, inner, 1, 1],
            1,
            0,
            1,
        )?,
        activation,
    })
}

fn local(
    roles: &mut Roles<'_>,
    stem: &str,
    width: usize,
    inner: usize,
) -> Result<ConvolutionalMixer> {
    Ok(ConvolutionalMixer {
        depthwise: NormalizedProjection {
            conv: spatial_projection(
                roles,
                &format!("{stem}.depth_wise_conv"),
                [width, 1, 3, 3],
                1,
                1,
                width,
            )?,
            norm: bn(roles, &format!("{stem}.norm"), width)?,
        },
        mlp: mlp(
            roles,
            stem,
            ["point_wise_conv1", "point_wise_conv2"],
            width,
            inner,
            Activation::GeluErf,
        )?,
        scale: roles.take_parameter(&format!("{stem}.layer_scale"), &[width, 1, 1])?,
    })
}

fn global(
    roles: &mut Roles<'_>,
    stem: &str,
    width: usize,
    inner: usize,
    act: Activation,
    scales: bool,
) -> Result<AdditiveMixer> {
    let local = local(roles, &format!("{stem}.local_representation"), width, width)?;
    let attn = format!("{stem}.attn");
    let mlp_stem = format!("{stem}.linear");
    let scales = scales
        .then(|| {
            Ok::<_, anyhow::Error>([
                roles.take_parameter(&format!("{stem}.layer_scale_1"), &[width, 1, 1])?,
                roles.take_parameter(&format!("{stem}.layer_scale_2"), &[width, 1, 1])?,
            ])
        })
        .transpose()?;
    let mut linear = |role: &str| -> Result<Linear> {
        let weight = roles.take_parameter(&format!("{attn}.{role}.weight"), &[width, width])?;
        let bias = roles.take_parameter(&format!("{attn}.{role}.bias"), &[width])?;
        Ok(Linear::new(weight, Some(bias), DataType::Float32)?)
    };
    let query = linear("to_query")?;
    let key = linear("to_key")?;
    let project = linear("proj")?;
    let output = linear("final")?;
    Ok(AdditiveMixer {
        local,
        query,
        key,
        weight: roles.take_parameter(&format!("{attn}.w_g"), &[width, 1])?,
        project,
        output,
        norm: bn(roles, &format!("{mlp_stem}.norm1"), width)?,
        mlp: mlp(roles, &mlp_stem, ["fc1", "fc2"], width, inner, act)?,
        scales,
    })
}

fn bind(
    g: Geometry,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<AdditiveSpatialAttention> {
    ensure!(
        source.tensors().count() <= 16_384,
        "SwiftFormer exceeds the 16384-tensor admission limit"
    );
    let prefix = if g.labels.is_some() {
        "swiftformer."
    } else {
        ""
    };
    let key = |r: &str| format!("{prefix}{r}");
    let stem_key = key("patch_embed.patch_embedding");
    let mut roles = Roles::new(source, &format!("{stem_key}.0.weight"), dtype)?;
    let first = g.widths[0];
    let stem = [
        NormalizedProjection {
            conv: spatial_projection(
                &mut roles,
                &format!("{stem_key}.0"),
                [first / 2, g.channels, 3, 3],
                2,
                1,
                1,
            )?,
            norm: bn(&mut roles, &format!("{stem_key}.1"), first / 2)?,
        },
        NormalizedProjection {
            conv: spatial_projection(
                &mut roles,
                &format!("{stem_key}.3"),
                [first, first / 2, 3, 3],
                2,
                1,
                1,
            )?,
            norm: bn(&mut roles, &format!("{stem_key}.4"), first)?,
        },
    ];
    let mut network = 0;
    let mut stages = Vec::with_capacity(g.depths.len());
    for (i, &depth) in g.depths.iter().enumerate() {
        let width = g.widths[i];
        let blocks = key(&format!("encoder.network.{network}.blocks"));
        let locals = (0..depth - 1)
            .map(|j| local(&mut roles, &format!("{blocks}.{j}"), width, width * g.ratio))
            .collect::<Result<Vec<_>>>()?;
        let global = global(
            &mut roles,
            &format!("{blocks}.{}", depth - 1),
            width,
            width * g.ratio,
            g.activation,
            g.scales,
        )?;
        network += 1;
        let next = if let Some(&next_width) = g.widths.get(i + 1)
            && (g.downsamples[i] || width != next_width)
        {
            let stage = key(&format!("encoder.network.{network}"));
            network += 1;
            Some(NormalizedProjection {
                conv: spatial_projection(
                    &mut roles,
                    &format!("{stage}.proj"),
                    [next_width, width, g.patch[0], g.patch[1]],
                    g.stride,
                    g.pad,
                    1,
                )?,
                norm: bn(&mut roles, &format!("{stage}.norm"), next_width)?,
            })
        } else {
            None
        };
        stages.push(AdditiveStage {
            local: locals,
            global,
            next,
        });
    }
    let head = if let Some(labels) = g.labels {
        let width = *g
            .widths
            .last()
            .context("SwiftFormer requires a final stage")?;
        let norm = bn(&mut roles, "norm", width)?;
        let classifiers = [
            roles.linear("head", labels, width, true)?,
            roles.linear("dist_head", labels, width, true)?,
        ];
        g.classify
            .then_some(DistilledSpatialHead { norm, classifiers })
    } else {
        None
    };
    ensure!(
        roles.source.is_empty(),
        "unexpected SwiftFormer tensor {:?}; verify stage and distillation roles",
        roles.source.keys().next()
    );
    Ok(AdditiveSpatialAttention {
        input_channels: g.channels,
        epsilon: g.eps,
        stem,
        stages,
        head,
        tensors: roles.bindings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_stage_lists_that_cannot_produce_a_valid_network() {
        let good = br#"{"model_type":"swiftformer","dtype":"float32","depths":[2,1],"embed_dims":[16,24],"downsamples":[false]}"#;
        assert!(prepare(good, VisionKind::Features).is_ok());
        let bad = br#"{"model_type":"swiftformer","depths":[2,1],"embed_dims":[16],"downsamples":[false]}"#;
        assert!(
            prepare(bad, VisionKind::Features)
                .err()
                .unwrap()
                .to_string()
                .contains("aligned nonempty stages")
        );
    }
}
