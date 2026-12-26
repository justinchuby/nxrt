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
        DilatedSpatialGrid, GridActivation, GridConv, GridNormConv, GridResidual, SpatialPadding,
    },
    nn::Activation,
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("uvdoc").with_explicit_component("import_uvdoc_checkpoint");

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
    resnet_head: Vec<[usize; 2]>,
    resnet_configs: Vec<Vec<(usize, usize, usize, bool)>>,
    stage_configs: Vec<Vec<[usize; 2]>>,
    kernel_size: Option<usize>,
    #[serde(alias = "_out_indices")]
    out_indices: Option<Vec<usize>>,
    #[serde(alias = "_out_features")]
    out_features: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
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
        input_channels: grid.channels,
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
        for dtype in [
            declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?,
            declared_dtype(b.dtype.as_deref(), b.torch_dtype.as_deref())?,
        ] {
            ensure!(
                dtype.is_none_or(|d| d == DataType::Float32),
                "UVDoc requires original Float32 convolutions and BatchNorm tensors; do not retype the checkpoint"
            );
        }
        ensure!(
            b.kernel_size.unwrap_or(5) == 5
                && (1..=127).contains(&self.kernel_size)
                && !self.kernel_size.is_multiple_of(2),
            "UVDoc needs original size-five residual kernels and an odd coordinate-head kernel in 1..=127"
        );
        ensure!(
            matches!(self.hidden_act.as_str(), "prelu" | "relu" | "gelu" | "silu"),
            "UVDoc hidden_act {:?} is unsupported; use the original coordinate-head activation",
            self.hidden_act
        );
        let branches = b.stage_configs.len();
        ensure!(
            !b.resnet_head.is_empty()
                && branches > 0
                && b.stage_configs.iter().all(|s| !s.is_empty())
                && b.resnet_head.len()
                    + b.resnet_configs.iter().map(Vec::len).sum::<usize>()
                    + b.stage_configs.iter().map(Vec::len).sum::<usize>()
                    <= max_nodes,
            "UVDoc needs a nonempty stem and bridge branches within the graph node budget"
        );
        ensure!(
            b.out_indices
                .as_ref()
                .is_some_and(|v| v.iter().copied().eq(1..=branches))
                || b.out_features.as_ref().is_some_and(|v| v
                    .iter()
                    .enumerate()
                    .all(|(i, s)| *s == format!("stage{}", i + 1))
                    && v.len() == branches),
            "UVDoc head needs all {branches} bridge branches in source order; restore out_indices or out_features"
        );
        if let Some(indices) = &b.out_indices {
            ensure!(
                indices.iter().copied().eq(1..=branches),
                "UVDoc out_indices must select all bridge branches in order"
            );
        }
        if let Some(features) = &b.out_features {
            ensure!(
                features.len() == branches
                    && features
                        .iter()
                        .enumerate()
                        .all(|(i, s)| *s == format!("stage{}", i + 1)),
                "UVDoc out_features must select all bridge branches in order"
            );
        }
        let mut channels = b.resnet_head[0][0];
        let mut downs = b.resnet_head.len();
        let chain = |previous, [input, output]: [usize; 2]| -> Result<usize> {
            ensure!(
                previous == input
                    && (1..=16_384).contains(&input)
                    && (1..=16_384).contains(&output),
                "UVDoc convolution expected {previous} input channels, got [{input},{output}]; restore original positive channel geometry"
            );
            Ok(output)
        };
        for &dims in &b.resnet_head {
            channels = chain(channels, dims)?;
        }
        for &(input, output, dilation, down) in b.resnet_configs.iter().flatten() {
            channels = chain(channels, [input, output])?;
            ensure!(
                (1..=2048).contains(&dilation) && (down || input == output),
                "UVDoc residual dilation {dilation} or shortcut geometry {input}->{output} is invalid"
            );
            downs += usize::from(down);
        }
        ensure!(
            b.stage_configs
                .iter()
                .flatten()
                .all(|&[width, d]| width == channels && (1..=2048).contains(&d)),
            "UVDoc parallel bridge stages must preserve trunk width {channels} and use positive bounded dilation"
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
        ensure!(
            downs <= 20,
            "UVDoc input stride 2^{downs} exceeds the import limit"
        );
        let stride = 1usize << downs;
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
        let b = &self.backbone_config;
        let mut roles = Roles::new(
            source,
            "backbone.resnet.resnet_head.0.convolution.weight",
            Some(DataType::Float32),
        )?;
        let relu = || GridActivation::Pointwise(Activation::Relu);
        let identity = || GridActivation::Identity;
        let mut stem = Vec::new();
        for (i, &dims) in b.resnet_head.iter().enumerate() {
            stem.push(norm(
                &mut roles,
                &format!("backbone.resnet.resnet_head.{i}"),
                dims,
                Spec::symmetric(5, 2, 1, false),
                relu(),
            )?);
        }
        let mut trunk = Vec::new();
        for (i, stage) in b.resnet_configs.iter().enumerate() {
            for (j, &(input, out, dilation, down)) in stage.iter().enumerate() {
                let key = format!("backbone.resnet.resnet_down.{i}.layers.{j}");
                let stride = if down { 2 } else { 1 };
                let main = [
                    norm(
                        &mut roles,
                        &format!("{key}.conv_start"),
                        [input, out],
                        Spec::symmetric(5, stride, dilation, true),
                        relu(),
                    )?,
                    norm(
                        &mut roles,
                        &format!("{key}.conv_final"),
                        [out, out],
                        Spec::symmetric(5, 1, dilation, true),
                        identity(),
                    )?,
                ];
                let shortcut = down
                    .then(|| {
                        norm(
                            &mut roles,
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
                            &mut roles,
                            &format!("backbone.bridge.bridge.{i}.blocks.{j}"),
                            [width, width],
                            Spec::symmetric(3, 1, dilation, false),
                            relu(),
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let [width, joined] = self.bridge_connector;
        let merged = width
            .checked_mul(bridges.len())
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
            channels: b.resnet_head[0][0],
            stem,
            trunk,
            bridges,
            join,
            refine,
            output,
        })
    }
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
