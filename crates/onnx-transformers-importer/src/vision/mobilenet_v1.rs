use super::{
    PreparedVision, VisionDefinition, VisionGeometry, VisionKind, label_rows, normalized_conv,
};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_mobius::models::{
    conv_norm::{ConvActivation, ConvPadding},
    spatial_stack::{SpatialStack, SpatialStackOutput},
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("mobilenet_v1").with_vision(prepare);

const FIRST: &str = "conv_stem.convolution.weight";
// The source constructor fixes these strides; config scales the channel widths.
const STRIDES: [usize; 13] = [1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    num_channels: Option<usize>,
    depth_multiplier: Option<f64>,
    min_depth: Option<usize>,
    hidden_act: Option<String>,
    tf_padding: Option<bool>,
    layer_norm_eps: Option<f32>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "image_size")]
    _image_size: Option<IgnoredAny>,
    #[serde(rename = "classifier_dropout_prob")]
    _classifier_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

fn scaled_width(depth: usize, multiplier: f64, minimum: usize) -> Result<usize> {
    let scaled = depth as f64 * multiplier;
    ensure!(
        (0. ..i64::MAX as f64).contains(&scaled),
        "MobileNetV1 depth_multiplier={multiplier} makes nominal width {depth} exceed ONNX Int64; restore the original width multiplier"
    );
    Ok((scaled as usize).max(minimum))
}

fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read MobileNetV1 config.json; supply the original built-in MobileNetV1 config")?;
    ensure!(
        c.model_type == "mobilenet_v1",
        "MobileNetV1 requires model_type=mobilenet_v1; restore the original config"
    );
    ensure!(
        c.output_hidden_states != Some(true) && c.output_attentions != Some(true),
        "MobileNetV1 imports only final features and pooled output or logits; disable optional encoder diagnostics"
    );
    let classifier = match c.architectures.as_deref() {
        None => kind == VisionKind::Classification,
        Some([name]) if name == "MobileNetV1Model" => false,
        Some([name]) if name == "MobileNetV1ForImageClassification" => true,
        _ => anyhow::bail!(
            "MobileNetV1 requires MobileNetV1Model or MobileNetV1ForImageClassification, got {:?}",
            c.architectures
        ),
    };
    ensure!(
        classifier || kind == VisionKind::Features,
        "MobileNetV1Model has no classification head; use the feature importer"
    );
    let channels = c.num_channels.unwrap_or(3);
    let depth = c.depth_multiplier.unwrap_or(1.);
    let minimum = c.min_depth.unwrap_or(8);
    ensure!(
        channels > 0
            && i64::try_from(channels).is_ok()
            && i64::try_from(minimum).is_ok()
            && depth.is_finite()
            && depth > 0.
            && minimum > 0,
        "MobileNetV1 num_channels, min_depth and depth_multiplier must be finite, positive and fit the original channel geometry"
    );
    let epsilon = c.layer_norm_eps.unwrap_or(0.001);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "MobileNetV1 layer_norm_eps must be finite and positive; restore the original BatchNorm epsilon"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("relu6") {
        "relu6" => ConvActivation::Relu6,
        "relu" => ConvActivation::Relu,
        other => anyhow::bail!(
            "MobileNetV1 hidden_act={other:?} is unsupported; import the original relu6 or relu profile"
        ),
    };
    let padding = if c.tf_padding.unwrap_or(true) {
        ConvPadding::SameUpper
    } else {
        ConvPadding::Symmetric
    };
    let declared_labels = c
        .num_labels
        .or_else(|| c.id2label.as_ref().map(BTreeMap::len));
    let labels = if !classifier
        || declared_labels == Some(0)
            && c.id2label.as_ref().is_none_or(BTreeMap::is_empty)
            && c.label2id.as_ref().is_none_or(BTreeMap::is_empty)
    {
        None
    } else {
        Some(label_rows(
            "MobileNetV1",
            declared_labels,
            c.id2label.as_ref(),
            c.label2id.as_ref(),
        )?)
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "MobileNetV1 needs explicitly declared original Float32 weights, got {dtype:?}; do not retype checkpoint tensors"
    );
    let mut nominal = 32;
    let stem = scaled_width(nominal, depth, minimum)?;
    let stages = STRIDES
        .into_iter()
        .enumerate()
        .map(|(index, stride)| {
            if index == 0 || stride == 2 {
                nominal *= 2;
            }
            Ok((stride, scaled_width(nominal, depth, minimum)?))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Box::new(move |source| {
        ensure!(
            source.tensors().count() <= 16_384,
            "MobileNetV1 checkpoint exceeds the 16384-tensor import limit; supply the original model and head tensors"
        );
        let wrapped = format!("mobilenet_v1.{FIRST}");
        let bare = source.tensors().any(|(name, _)| name == FIRST);
        let prefixed = source.tensors().any(|(name, _)| name == wrapped);
        ensure!(
            bare != prefixed,
            "MobileNetV1 requires exactly one original stem key ({FIRST} or {wrapped}); restore a single source namespace"
        );
        let key = |name: &str| {
            if prefixed {
                format!("mobilenet_v1.{name}")
            } else {
                name.to_owned()
            }
        };
        let mut roles = Roles::new(source, &key(FIRST), dtype)?;
        let mut conv = |name: &str, dims, stride, groups| {
            normalized_conv(
                &mut roles,
                &key(name),
                dims,
                stride,
                groups,
                padding,
                activation,
            )
        };
        let mut layers = vec![conv("conv_stem", [stem, channels, 3, 3], 2, 1)?];
        let mut width = stem;
        for (index, (stride, output)) in stages.into_iter().enumerate() {
            layers.push(conv(
                &format!("layer.{}", index * 2),
                [width, 1, 3, 3],
                stride,
                width,
            )?);
            layers.push(conv(
                &format!("layer.{}", index * 2 + 1),
                [output, width, 1, 1],
                1,
                1,
            )?);
            width = output;
        }
        let output = match (kind, labels) {
            (VisionKind::Classification, Some(rows)) => {
                SpatialStackOutput::Classifier(roles.linear("classifier", rows, width, true)?)
            }
            (VisionKind::Classification, None) => SpatialStackOutput::PooledLogits,
            (VisionKind::Features, rows) => {
                if let Some(rows) = rows {
                    let head = roles.linear("classifier", rows, width, true)?;
                    roles.bindings.remove(&head.weight);
                    if let Some(bias) = head.bias {
                        roles.bindings.remove(&bias);
                    }
                }
                SpatialStackOutput::Features
            }
        };
        ensure!(
            roles.source.is_empty(),
            "unexpected MobileNetV1 tensor {:?}; restore the original model and head tensors",
            roles.source.keys().next()
        );
        let model = SpatialStack {
            channels,
            epsilon,
            layers,
            output,
            tensors: roles.bindings,
        };
        Ok(VisionDefinition::from_builder(move |limits| {
            Ok(VisionGeometry::spatial(model.build(limits)?))
        }))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_width_scaling_truncates_and_honors_min_depth() {
        assert_eq!(scaled_width(32, 0.3, 8).unwrap(), 9);
        assert_eq!(scaled_width(32, 0.1, 8).unwrap(), 8);
        assert!(scaled_width(1024, 1e30, 8).is_err());
    }

    #[test]
    fn rejects_classification_on_a_base_checkpoint() {
        let config = br#"{"model_type":"mobilenet_v1","dtype":"float32","architectures":["MobileNetV1Model"]}"#;
        assert!(prepare(config, VisionKind::Features).is_ok());
        assert!(prepare(config, VisionKind::Classification).is_err());
    }

    #[test]
    fn rejects_undeclared_precision_and_nonstandard_source_architecture() {
        for (fields, message) in [
            ("", "explicitly declared original Float32"),
            (
                r#","dtype":"float16""#,
                "explicitly declared original Float32",
            ),
            (
                r#","dtype":"float32","auto_map":{}"#,
                "unknown field `auto_map`",
            ),
        ] {
            let config = format!(r#"{{"model_type":"mobilenet_v1"{fields}}}"#);
            let Err(err) = prepare(config.as_bytes(), VisionKind::Features) else {
                panic!("unexpected admission: {config}");
            };
            assert!(format!("{err:#}").contains(message), "{err:#}");
        }
    }
}
