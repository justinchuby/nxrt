use super::{
    PreparedVision, VisionDefinition, VisionGeometry, VisionKind, build_vision, vision_config,
};
use crate::{
    ImportOptions, Roles, config::declared_dtype, family_registry::FamilyRegistration,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::convnext::{
        ChannelNorm, ConvNext, ConvNextBlock, ConvNextStage, FeatureReadout, Response,
    },
    nn::Activation,
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("dinov3_convnext")
    .with_vision(prepare)
    .with_explicit_component("import_dinov3_convnext_backbone_checkpoint");

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    depths: Option<Vec<usize>>,
    hidden_sizes: Option<Vec<usize>>,
    num_stages: Option<usize>,
    num_channels: Option<usize>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    layer_scale_init_value: Option<f32>,
    is_decoder: Option<bool>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    #[serde(alias = "_out_features")]
    out_features: Option<Vec<String>>,
    #[serde(alias = "_out_indices")]
    out_indices: Option<Vec<isize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

struct Plan {
    depths: Vec<usize>,
    widths: Vec<usize>,
    channels: usize,
    epsilon: f32,
    activation: Activation,
    dtype: Option<DataType>,
    stages: Option<Vec<usize>>,
}

fn select_stages(config: &Config, count: usize) -> Result<Vec<usize>> {
    let names = std::iter::once("stem".to_owned())
        .chain((1..=count).map(|i| format!("stage{i}")))
        .collect::<Vec<_>>();
    let by_name = config.out_features.as_ref().map(|names_requested| {
        names_requested.iter().map(|name| {
            names.iter().position(|stage| stage == name)
                .with_context(|| format!("unknown DINOv3 ConvNeXt out_features entry {name:?}; choose from {names:?}"))
        }).collect::<Result<Vec<_>>>()
    }).transpose()?;
    let by_index = config
        .out_indices
        .as_ref()
        .map(|indices| {
            indices
                .iter()
                .map(|&index| {
                    let size = names.len() as isize;
                    let offset = if index < 0 { index + size } else { index };
                    ensure!(
                        (0..size).contains(&offset),
                        "DINOv3 ConvNeXt out_indices entry {index} is outside {}..{size}",
                        -size
                    );
                    Ok(offset as usize)
                })
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    ensure!(
        by_name
            .as_ref()
            .zip(by_index.as_ref())
            .is_none_or(|(a, b)| a == b),
        "DINOv3 ConvNeXt out_indices and out_features must select the same stages"
    );
    let stages = by_name.or(by_index).unwrap_or_else(|| vec![count]);
    ensure!(
        !stages.is_empty() && stages.windows(2).all(|s| s[0] < s[1]),
        "DINOv3 ConvNeXt feature stages {stages:?} must be unique, nonempty and in encoder order"
    );
    Ok(stages)
}

fn read(bytes: &[u8], backbone: bool) -> Result<Plan> {
    checkpoint_identity(bytes)?;
    let c: Config =
        serde_json::from_slice(bytes).context("read original DINOv3 ConvNeXt config.json")?;
    let architecture = if backbone {
        "DINOv3ConvNextBackbone"
    } else {
        "DINOv3ConvNextModel"
    };
    ensure!(
        c.model_type == "dinov3_convnext"
            && c.architectures
                .as_deref()
                .is_none_or(|names| matches!(names, [name] if name == architecture)),
        "DINOv3 ConvNeXt import requires model_type=dinov3_convnext and {architecture}; got {:?} / {:?}",
        c.model_type,
        c.architectures
    );
    ensure!(
        c.is_decoder != Some(true)
            && c.output_attentions != Some(true)
            && c.output_hidden_states != Some(true),
        "DINOv3 ConvNeXt imports encoder features or selected backbone maps; disable decoder and optional diagnostic outputs"
    );
    let widths = c
        .hidden_sizes
        .clone()
        .unwrap_or_else(|| vec![96, 192, 384, 768]);
    let depths = c.depths.clone().unwrap_or_else(|| vec![3, 3, 9, 3]);
    let channels = c.num_channels.unwrap_or(3);
    ensure!(
        (1..=16).contains(&channels)
            && (1..=8).contains(&widths.len())
            && widths.len() == depths.len()
            && c.num_stages.is_none_or(|n| n == widths.len())
            && widths.iter().all(|w| (1..=4096).contains(w))
            && depths.iter().all(|d| (1..=128).contains(d))
            && depths.iter().sum::<usize>() <= 128,
        "invalid DINOv3 ConvNeXt num_channels={channels}, hidden_sizes={widths:?}, depths={depths:?}; supply original positive stage geometry (at most 128 blocks)"
    );
    let epsilon = c.layer_norm_eps.unwrap_or(1e-6);
    ensure!(
        epsilon.is_finite() && epsilon > 0. && c.layer_scale_init_value.is_none_or(f32::is_finite),
        "DINOv3 ConvNeXt requires positive finite layer_norm_eps and finite layer_scale_init_value"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        other => anyhow::bail!(
            "unsupported DINOv3 ConvNeXt hidden_act={other:?}; use a supported GELU checkpoint"
        ),
    };
    let stages = backbone
        .then(|| select_stages(&c, widths.len()))
        .transpose()?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "DINOv3 ConvNeXt requires explicitly declared original Float32 weights, got {dtype:?}; do not retype checkpoint tensors"
    );
    Ok(Plan {
        depths,
        widths,
        channels,
        epsilon,
        activation,
        dtype,
        stages,
    })
}

fn norm(roles: &mut Roles<'_>, path: &str, width: usize, epsilon: f32) -> Result<ChannelNorm> {
    Ok(ChannelNorm {
        scale: roles.take(&format!("{path}.weight"), &[width])?,
        bias: roles.take(&format!("{path}.bias"), &[width])?,
        epsilon,
    })
}

impl Plan {
    fn bind(self, source: &AdmittedSafeTensors) -> Result<(ConvNext, FeatureReadout)> {
        use super::spatial_projection as conv;
        const STEM: &str = "stages.0.downsample_layers";
        ensure!(
            source.tensors().count() <= 16_384,
            "DINOv3 ConvNeXt checkpoint exceeds 16384 tensors"
        );
        let prefix = |root| format!("{root}{STEM}.0.weight");
        let has = |key: &str| source.tensors().any(|(name, _)| name == key);
        let root = match (has(&prefix("")), has(&prefix("model."))) {
            (true, false) => "",
            (false, true) => "model.",
            _ => anyhow::bail!(
                "DINOv3 ConvNeXt requires exactly one original bare or model-prefixed stage namespace; restore the unmixed checkpoint"
            ),
        };
        let stem_path = format!("{root}{STEM}");
        let mut roles = Roles::new(source, &prefix(root), self.dtype)?;
        let first = self.widths[0];
        let stem = conv(
            &mut roles,
            &format!("{stem_path}.0"),
            [first, self.channels, 4, 4],
            4,
            0,
            1,
        )?;
        let stem_norm = norm(&mut roles, &format!("{stem_path}.1"), first, self.epsilon)?;
        let mut stages = Vec::with_capacity(self.widths.len());
        let mut previous = first;
        for (index, (&width, &depth)) in self.widths.iter().zip(&self.depths).enumerate() {
            let root = format!("{root}stages.{index}");
            let downsample = if index == 0 {
                None
            } else {
                let path = format!("{root}.downsample_layers");
                Some((
                    norm(&mut roles, &format!("{path}.0"), previous, self.epsilon)?,
                    conv(
                        &mut roles,
                        &format!("{path}.1"),
                        [width, previous, 2, 2],
                        2,
                        0,
                        1,
                    )?,
                ))
            };
            let mut blocks = Vec::with_capacity(depth);
            for block in 0..depth {
                let role = |suffix| format!("{root}.layers.{block}.{suffix}");
                blocks.push(ConvNextBlock {
                    spatial: conv(
                        &mut roles,
                        &role("depthwise_conv"),
                        [width, 1, 7, 7],
                        1,
                        3,
                        width,
                    )?,
                    norm: norm(&mut roles, &role("layer_norm"), width, self.epsilon)?,
                    expand: roles.linear(&role("pointwise_conv1"), 4 * width, width, true)?,
                    contract: roles.linear(&role("pointwise_conv2"), width, 4 * width, true)?,
                    activation: self.activation,
                    response: Response::LayerScale(roles.take(&role("gamma"), &[width])?),
                });
            }
            stages.push(ConvNextStage { downsample, blocks });
            previous = width;
        }
        let readout = match self.stages {
            None => FeatureReadout::NormalizedTokens(norm(
                &mut roles,
                "layer_norm",
                previous,
                self.epsilon,
            )?),
            Some(stages) => FeatureReadout::SpatialStages(stages),
        };
        if let Some(name) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected DINOv3 ConvNeXt tensor {name:?}; supply the original base or backbone weights"
            );
        }
        Ok((
            ConvNext {
                channels: self.channels,
                stem,
                stem_norm,
                stages,
                head: None,
                tensors: roles.bindings,
            },
            readout,
        ))
    }

    fn prepare(self) -> PreparedVision {
        Box::new(move |source| {
            let (encoder, readout) = self.bind(source)?;
            Ok(VisionDefinition::from_builder(move |limits| {
                let graph = encoder.build_features(&readout, limits)?;
                Ok(match readout {
                    FeatureReadout::NormalizedTokens(_) => VisionGeometry::dynamic_tokens(graph),
                    FeatureReadout::SpatialStages(_) => VisionGeometry::spatial(graph),
                })
            }))
        })
    }
}

fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    ensure!(
        kind == VisionKind::Features,
        "DINOv3 ConvNeXt has no image classification route; use the feature or backbone importer"
    );
    Ok(read(bytes, false)?.prepare())
}

pub struct ImportedDinov3ConvNextBackbone {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    /// NCHW outputs in the configured stage order; 0 identifies the input stem.
    pub stages: Vec<usize>,
}

pub fn import_dinov3_convnext_backbone_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedDinov3ConvNextBackbone> {
    let plan = read(&vision_config(directory, options)?, true)?;
    let stages = plan
        .stages
        .clone()
        .context("missing DINOv3 ConvNeXt backbone stage selection")?;
    let (_, graph, weights) = build_vision(directory, admission, options, plan.prepare())?;
    Ok(ImportedDinov3ConvNextBackbone {
        graph,
        weights,
        stages,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admits_matching_names_and_negative_indices() {
        let bytes = br#"{"model_type":"dinov3_convnext","dtype":"float32","depths":[1,1],"hidden_sizes":[8,16],
            "_out_features":["stem","stage2"],"_out_indices":[0,-1]}"#;
        assert_eq!(read(bytes, true).unwrap().stages, Some(vec![0, 2]));
    }

    #[test]
    fn refuses_disagreeing_stage_selection() {
        let bytes = br#"{"model_type":"dinov3_convnext","dtype":"float32","depths":[1,1],"hidden_sizes":[8,16],
            "_out_features":["stage1"],"_out_indices":[-1]}"#;
        assert!(
            read(bytes, true)
                .err()
                .unwrap()
                .to_string()
                .contains("same stages")
        );
    }
}
