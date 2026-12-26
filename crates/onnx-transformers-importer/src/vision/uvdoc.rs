//! Source binding for UVDoc's predicted coordinate grid.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::dilated_spatial_grid::{
        DilatedSpatialBackbone, DilatedSpatialGrid, GridActivation, GridConv, GridNormConv,
        GridResidual, SpatialPadding,
    },
    nn::Activation,
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("uvdoc").with_explicit_component("import_uvdoc_checkpoint");
pub(crate) const BACKBONE: FamilyRegistration = FamilyRegistration::new("uvdoc_backbone")
    .with_explicit_component("import_uvdoc_backbone_checkpoint");

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    backbone_config: Backbone,
    kernel_size: usize,
    bridge_connector: [usize; 2],
    #[serde(rename = "out_point_positions2D")]
    output_layers: [[usize; 2]; 2],
    dilation_values: Option<Vec<Vec<usize>>>,
    padding_mode: String,
    hidden_act: String,
    output_hidden_states: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Backbone {
    model_type: String,
    architectures: Option<Vec<String>>,
    resnet_head: Vec<[usize; 2]>,
    resnet_configs: Vec<Vec<(usize, usize, usize, bool)>>,
    stage_configs: Vec<Vec<[usize; 2]>>,
    kernel_size: Option<usize>,
    #[serde(alias = "_out_indices")]
    out_indices: Option<Vec<i64>>,
    #[serde(alias = "_out_features")]
    out_features: Option<Vec<String>>,
    stage_names: Option<Vec<String>>,
    depths: Option<Vec<usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedUvDocBackbone {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub input_channels: usize,
    pub grid_stride: usize,
    pub stages: Vec<usize>,
}

/// Import selected stage maps from an original standalone UVDoc backbone.
/// Stage 0 is the common trunk; each higher stage is an independent bridge.
pub fn import_uvdoc_backbone_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedUvDocBackbone> {
    ensure!(
        options.context_limit.is_none(),
        "UVDoc backbone accepts image dimensions, not a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "uvdoc_backbone",
        "UVDoc backbone import needs the original standalone uvdoc_backbone config"
    );
    let config: Backbone =
        serde_json::from_slice(&bytes).context("read original UVDoc backbone configuration")?;
    let (_, grid_stride) = config.geometry(options.graph_limits.max_nodes)?;
    let stages = config.stages()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = Roles::new(
        &source,
        "resnet.resnet_head.0.convolution.weight",
        Some(DataType::Float32),
    )?;
    let backbone = config.bind(&mut roles, "")?;
    ensure!(
        roles.source.is_empty(),
        "unexpected UVDoc backbone tensor {:?}; restore the original standalone checkpoint",
        roles.source.keys().next()
    );
    let graph = backbone
        .build(options.graph_limits, &stages)
        .context("build the selected UVDoc backbone feature maps")?;
    let (artifact, weights) = bind_component(
        "uvdoc_backbone",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedUvDocBackbone {
        graph: artifact.into_parts().0,
        weights,
        input_channels: backbone.channels,
        grid_stride,
        stages,
    })
}

pub struct ImportedUvDoc {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub input_channels: usize,
    pub grid_stride: usize,
    pub minimum_image_side: usize,
}

/// Import UVDoc from its original Float32 checkpoint.
/// Feed prepared NCHW `pixel_values` at or above `minimum_image_side`.
/// The output is a coordinate grid, not a resampled image.
pub fn import_uvdoc_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedUvDoc> {
    ensure!(
        options.context_limit.is_none(),
        "UVDoc accepts image dimensions, not a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "uvdoc",
        "UVDoc grid import needs the original uvdoc parent config"
    );
    let config: Config = serde_json::from_slice(&bytes)
        .context("read original UVDoc coordinate-grid configuration")?;
    let (padding, grid_stride, minimum_image_side) =
        config.geometry(options.graph_limits.max_nodes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let grid = config.bind(&source, padding)?;
    let graph = grid
        .build(options.graph_limits)
        .context("build the UVDoc coordinate grid")?;
    let (artifact, weights) = bind_component(
        "uvdoc_grid",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedUvDoc {
        graph: artifact.into_parts().0,
        weights,
        input_channels: grid.backbone.channels,
        grid_stride,
        minimum_image_side,
    })
}

impl Config {
    fn geometry(&self, max_nodes: usize) -> Result<(SpatialPadding, usize, usize)> {
        let b = &self.backbone_config;
        ensure!(
            self.architectures
                .as_deref()
                .is_none_or(|a| a == ["UVDocModel"])
                && b.model_type == "uvdoc_backbone"
                && self.output_hidden_states != Some(true),
            "UVDoc needs the original UVDocModel and uvdoc_backbone with no diagnostic hidden states"
        );
        ensure!(
            declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?
                .is_none_or(|d| d == DataType::Float32),
            "UVDoc requires original Float32 convolutions and BatchNorm tensors; do not retype the checkpoint"
        );
        ensure!(
            (1..=127).contains(&self.kernel_size) && !self.kernel_size.is_multiple_of(2),
            "UVDoc needs an odd coordinate-head kernel in 1..=127"
        );
        ensure!(
            matches!(self.hidden_act.as_str(), "prelu" | "relu" | "gelu" | "silu"),
            "UVDoc hidden_act {:?} is unsupported; use the original coordinate-head activation",
            self.hidden_act
        );
        let branches = b.stage_configs.len();
        let (channels, stride) = b.geometry(max_nodes)?;
        ensure!(
            b.stages()?.into_iter().eq(1..=branches),
            "UVDoc head needs all {branches} bridge branches in source order; restore out_indices or out_features"
        );
        ensure!(
            self.dilation_values
                .as_ref()
                .is_none_or(|v| v.len() == branches
                    && v.iter()
                        .zip(&b.stage_configs)
                        .all(|(a, b)| a.iter().copied().eq(b.iter().map(|pair| pair[1])))),
            "UVDoc dilation_values must agree with the backbone stage_configs"
        );
        let joined = chain(channels, self.bridge_connector)?;
        let refined = chain(joined, self.output_layers[0])?;
        ensure!(
            chain(refined, self.output_layers[1])? == 2,
            "UVDoc output must have two coordinate channels"
        );
        let mode = match self.padding_mode.as_str() {
            "zeros" => SpatialPadding::Zero,
            "reflect" => SpatialPadding::Reflect,
            "replicate" => SpatialPadding::Replicate,
            other => bail!(
                "UVDoc padding_mode {other:?} is unsupported; use zeros, reflect or replicate"
            ),
        };
        let minimum = if matches!(mode, SpatialPadding::Reflect) {
            self.kernel_size / 2 * stride + 1
        } else {
            1
        };
        Ok((mode, stride, minimum))
    }

    fn bind(
        &self,
        source: &AdmittedSafeTensors,
        padding: SpatialPadding,
    ) -> Result<DilatedSpatialGrid> {
        let mut roles = Roles::new(
            source,
            "backbone.resnet.resnet_head.0.convolution.weight",
            Some(DataType::Float32),
        )?;
        let backbone = self.backbone_config.bind(&mut roles, "backbone.")?;
        let relu = || GridActivation::Pointwise(Activation::Relu);
        let [width, joined] = self.bridge_connector;
        let merged = width
            .checked_mul(backbone.bridges.len())
            .context("UVDoc bridge width overflows; restore original branch geometry")?;
        let join = norm(
            &mut roles,
            "head.bridge_connector",
            [merged, joined],
            Spec::symmetric(1, 1, 1, false),
            relu(),
        )?;
        let head = "head.out_point_positions2D";
        let act = match self.hidden_act.as_str() {
            "prelu" => GridActivation::ScalarPRelu(
                roles.take_parameter(&format!("{head}.conv_down.activation.weight"), &[1])?,
            ),
            "gelu" => GridActivation::Pointwise(Activation::GeluErf),
            "silu" => GridActivation::Pointwise(Activation::Silu),
            _ => relu(),
        };
        let spec = Spec {
            mode: padding,
            ..Spec::symmetric(self.kernel_size, 1, 1, false)
        };
        let refine = norm(
            &mut roles,
            &format!("{head}.conv_down"),
            self.output_layers[0],
            spec,
            act,
        )?;
        let output = conv(
            &mut roles,
            &format!("{head}.conv_up"),
            self.output_layers[1],
            Spec { bias: true, ..spec },
        )?;
        ensure!(
            roles.source.is_empty(),
            "unexpected UVDoc weight {:?}; restore the original coordinate-grid checkpoint",
            roles.source.keys().next()
        );
        Ok(DilatedSpatialGrid {
            backbone,
            join,
            refine,
            output,
        })
    }
}

impl Backbone {
    fn geometry(&self, max_nodes: usize) -> Result<(usize, usize)> {
        ensure!(
            self.model_type == "uvdoc_backbone"
                && self
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["UVDocBackbone"]),
            "UVDoc backbone needs the original UVDocBackbone architecture"
        );
        ensure!(
            declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?
                .is_none_or(|d| d == DataType::Float32),
            "UVDoc backbone requires original Float32 convolution and BatchNorm tensors; do not retype the checkpoint"
        );
        ensure!(
            self.kernel_size.unwrap_or(5) == 5,
            "UVDoc backbone needs its original size-five residual kernels to preserve skip geometry"
        );
        ensure!(
            !self.resnet_head.is_empty()
                && !self.stage_configs.is_empty()
                && self.stage_configs.iter().all(|s| !s.is_empty())
                && self.resnet_head.len()
                    + self.resnet_configs.iter().map(Vec::len).sum::<usize>()
                    + self.stage_configs.iter().map(Vec::len).sum::<usize>()
                    <= max_nodes,
            "UVDoc needs a nonempty stem and bridge branches within the graph node budget"
        );
        let mut channels = self.resnet_head[0][0];
        let mut downs = self.resnet_head.len();
        for &dims in &self.resnet_head {
            channels = chain(channels, dims)?;
        }
        for &(input, output, dilation, down) in self.resnet_configs.iter().flatten() {
            channels = chain(channels, [input, output])?;
            ensure!(
                (1..=2048).contains(&dilation) && (down || input == output),
                "UVDoc residual dilation {dilation} or shortcut geometry {input}->{output} is invalid"
            );
            downs += usize::from(down);
        }
        ensure!(
            self.stage_configs
                .iter()
                .flatten()
                .all(|&[width, d]| width == channels && (1..=2048).contains(&d)),
            "UVDoc parallel bridge stages must preserve trunk width {channels} and use positive bounded dilation"
        );
        ensure!(
            downs <= 20,
            "UVDoc input stride 2^{downs} exceeds the import limit"
        );
        Ok((channels, 1usize << downs))
    }

    fn stages(&self) -> Result<Vec<usize>> {
        let count = self.stage_configs.len() + 1;
        let names = std::iter::once(String::from("stem"))
            .chain((1..count).map(|i| format!("stage{i}")))
            .collect::<Vec<_>>();
        ensure!(
            self.stage_names.as_ref().is_none_or(|s| s == &names)
                && self.depths.as_ref().is_none_or(|d| d
                    .iter()
                    .copied()
                    .eq(self.stage_configs.iter().map(Vec::len))),
            "UVDoc stage_names or depths disagree with the configured backbone branches"
        );
        let by_name = self.out_features.as_ref().map(|features| features.iter().map(|name| {
            names.iter().position(|n| n == name).with_context(|| format!("unknown UVDoc feature stage {name:?}; use the configured stage names"))
        }).collect::<Result<Vec<_>>>()).transpose()?;
        let by_index = self.out_indices.as_ref().map(|indices| indices.iter().map(|&index| {
            let normalized = if index < 0 { index + count as i64 } else { index };
            usize::try_from(normalized).ok().filter(|&i| i < count)
                .with_context(|| format!("UVDoc feature index {index} is outside {count} configured stages"))
        }).collect::<Result<Vec<_>>>()).transpose()?;
        ensure!(
            by_name
                .as_ref()
                .zip(by_index.as_ref())
                .is_none_or(|(a, b)| a == b),
            "UVDoc out_features and out_indices must select the same feature stages"
        );
        let stages = by_name.or(by_index).unwrap_or_else(|| vec![count - 1]);
        ensure!(
            !stages.is_empty() && stages.windows(2).all(|pair| pair[0] < pair[1]),
            "UVDoc feature stages must be nonempty, strictly increasing and unique"
        );
        Ok(stages)
    }

    fn bind(&self, roles: &mut Roles<'_>, prefix: &str) -> Result<DilatedSpatialBackbone> {
        let b = self;
        let relu = || GridActivation::Pointwise(Activation::Relu);
        let identity = || GridActivation::Identity;
        let mut stem = Vec::new();
        for (i, &dims) in b.resnet_head.iter().enumerate() {
            stem.push(norm(
                roles,
                &format!("{prefix}resnet.resnet_head.{i}"),
                dims,
                Spec::symmetric(5, 2, 1, false),
                relu(),
            )?);
        }
        let mut trunk = Vec::new();
        for (i, stage) in b.resnet_configs.iter().enumerate() {
            for (j, &(input, out, dilation, down)) in stage.iter().enumerate() {
                let key = format!("{prefix}resnet.resnet_down.{i}.layers.{j}");
                let stride = if down { 2 } else { 1 };
                let main = [
                    norm(
                        roles,
                        &format!("{key}.conv_start"),
                        [input, out],
                        Spec::symmetric(5, stride, dilation, true),
                        relu(),
                    )?,
                    norm(
                        roles,
                        &format!("{key}.conv_final"),
                        [out, out],
                        Spec::symmetric(5, 1, dilation, true),
                        identity(),
                    )?,
                ];
                let shortcut = down
                    .then(|| {
                        norm(
                            roles,
                            &format!("{key}.conv_down"),
                            [input, out],
                            Spec::symmetric(5, stride, 1, true),
                            identity(),
                        )
                    })
                    .transpose()?;
                trunk.push(GridResidual { main, shortcut });
            }
        }
        let bridges = b
            .stage_configs
            .iter()
            .enumerate()
            .map(|(i, branch)| {
                branch
                    .iter()
                    .enumerate()
                    .map(|(j, &[width, dilation])| {
                        norm(
                            roles,
                            &format!("{prefix}bridge.bridge.{i}.blocks.{j}"),
                            [width, width],
                            Spec::symmetric(3, 1, dilation, false),
                            relu(),
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DilatedSpatialBackbone {
            channels: b.resnet_head[0][0],
            stem,
            trunk,
            bridges,
        })
    }
}

fn chain(previous: usize, [input, output]: [usize; 2]) -> Result<usize> {
    ensure!(
        previous == input && (1..=16_384).contains(&input) && (1..=16_384).contains(&output),
        "UVDoc convolution expected {previous} input channels, got [{input},{output}]; restore original positive channel geometry"
    );
    Ok(output)
}

#[derive(Clone, Copy)]
struct Spec {
    kernel: usize,
    stride: i64,
    dilation: usize,
    bias: bool,
    mode: SpatialPadding,
}
impl Spec {
    fn symmetric(kernel: usize, stride: i64, dilation: usize, bias: bool) -> Self {
        Self {
            kernel,
            stride,
            dilation,
            bias,
            mode: SpatialPadding::Zero,
        }
    }
}

fn conv(
    roles: &mut Roles<'_>,
    key: &str,
    [input, output]: [usize; 2],
    s: Spec,
) -> Result<GridConv> {
    Ok(GridConv {
        weight: roles.take_parameter(
            &format!("{key}.weight"),
            &[output, input, s.kernel, s.kernel],
        )?,
        bias: s
            .bias
            .then(|| roles.take_parameter(&format!("{key}.bias"), &[output]))
            .transpose()?,
        stride: s.stride,
        dilation: s.dilation as i64,
        padding: (s.dilation * (s.kernel / 2)) as i64,
        mode: s.mode,
    })
}

fn norm(
    roles: &mut Roles<'_>,
    key: &str,
    dims: [usize; 2],
    spec: Spec,
    activation: GridActivation,
) -> Result<GridNormConv> {
    let conv = conv(roles, &format!("{key}.convolution"), dims, spec)?;
    let counter = format!("{key}.normalization.num_batches_tracked");
    if let Some(t) = roles.source.remove(counter.as_str()) {
        ensure!(
            t.dtype == DataType::Int64 && t.shape.is_empty(),
            "UVDoc {counter} must be an original scalar Int64 BatchNorm counter"
        );
    }
    let mut param = |p| roles.take_parameter(&format!("{key}.normalization.{p}"), &[dims[1]]);
    let norm = [
        param("weight")?,
        param("bias")?,
        param("running_mean")?,
        param("running_var")?,
    ];
    Ok(GridNormConv {
        conv,
        norm,
        activation,
    })
}
