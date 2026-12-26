use super::geometry::linear;
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, resolver::checkpoint_identity, vision::vision_config,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Parameter,
    models::{
        spatial_mask_downsampler::SpatialMaskDownsampler,
        spatial_memory_encoder::{SpatialMemoryBlock, SpatialMemoryEncoder, SpatialMemoryEntry},
    },
    nn::{Activation, LayerNorm},
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::Value;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Header {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Config {
    mask_downsampler_embed_dim: Option<NonZeroUsize>,
    mask_downsampler_kernel_size: Option<NonZeroUsize>,
    mask_downsampler_stride: Option<NonZeroUsize>,
    mask_downsampler_padding: Option<usize>,
    mask_downsampler_total_stride: Option<NonZeroUsize>,
    mask_downsampler_hidden_act: Option<String>,
    vision_config: Option<VisionGeometry>,
    memory_encoder_hidden_size: Option<NonZeroUsize>,
    memory_encoder_output_channels: Option<NonZeroUsize>,
    memory_fuser_num_layers: Option<usize>,
    memory_fuser_embed_dim: Option<NonZeroUsize>,
    memory_fuser_intermediate_dim: Option<NonZeroUsize>,
    memory_fuser_kernel_size: Option<NonZeroUsize>,
    memory_fuser_padding: Option<usize>,
    memory_fuser_hidden_act: Option<String>,
    image_size: Option<NonZeroUsize>,
    prompt_encoder_config: Option<PromptGeometry>,
    sigmoid_scale_for_mem_enc: Option<f32>,
    sigmoid_bias_for_mem_enc: Option<f32>,
    enable_occlusion_spatial_embedding: Option<bool>,
}

#[derive(Deserialize)]
struct PromptGeometry {
    patch_size: Option<NonZeroUsize>,
}

#[derive(Deserialize)]
struct VisionGeometry {
    backbone_feature_sizes: Option<Vec<[usize; 2]>>,
}

pub struct ImportedSam3TrackerMemoryMask {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
}

/// Import the Tracker Video memory mask downsampler. Feed Float32
/// `memory_masks` of shape `[batch, 1, height, width]` after the caller's
/// resize, probability/binarization, and scale/bias processing. This stage
/// does not read or write a temporal memory bank.
pub fn import_sam3_tracker_memory_mask_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMemoryMask> {
    let config: Config = read_video_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (component, width) = config.bind_mask(&source)?;
    let graph = component
        .build(options.graph_limits)
        .context("build tracker video mask downsampler")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_memory_mask",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerMemoryMask {
        graph: artifact.into_parts().0,
        weights,
        width,
    })
}

pub struct ImportedSam3TrackerMemoryEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub grid: [usize; 2],
    pub mask_shape: [usize; 2],
    pub width: usize,
}

/// Import the learned memory encoder over prepared Float32 NCHW image
/// features and masks. Returns Float32 spatial memory and sine positions,
/// before occlusion conditioning, storage conversion, or temporal updates.
pub fn import_sam3_tracker_memory_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMemoryEncoder> {
    import_memory_encoder(directory, admission, options, None)
}

/// Import one memory entry from Float32 raster-major `[pixels, batch, channels]`
/// vision features and `[batch, 1, height, width]` `mask_logits`. Point-derived
/// masks use a strict positive threshold; other masks use sigmoid. Feed
/// `[batch, 1]` `object_score_logits` when the checkpoint enables occlusion.
/// Returns raster-major BFloat16 features and Float32 positions, without state.
pub fn import_sam3_tracker_memory_entry_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mask_from_points: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMemoryEncoder> {
    import_memory_encoder(directory, admission, options, Some(mask_from_points))
}

fn import_memory_encoder(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    entry: Option<bool>,
) -> Result<ImportedSam3TrackerMemoryEncoder> {
    let config: Config = read_video_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = config.bind_encoder(&source, entry.is_some())?;
    let (graph, name) = if let Some(mask_from_points) = entry {
        let entry = config.bind_entry(&source, component.memory_width.get(), mask_from_points)?;
        (
            component
                .build_entry(&entry, options.graph_limits)
                .context("build tracker video memory entry")?,
            "sam3_tracker_memory_entry",
        )
    } else {
        (
            component
                .build(options.graph_limits)
                .context("build tracker video spatial memory encoder")?,
            "sam3_tracker_memory_encoder",
        )
    };
    let (artifact, weights) = bind_component(
        name,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerMemoryEncoder {
        graph: artifact.into_parts().0,
        weights,
        grid: component.grid,
        mask_shape: component.mask_shape,
        width: component.memory_width.get(),
    })
}

pub(super) fn read_video_config<T: DeserializeOwned>(
    directory: &Path,
    options: ImportOptions,
) -> Result<T> {
    let bytes = tracker_video_config(directory, options)?;
    serde_json::from_slice(&bytes).context("read tracker video component config")
}

/// Resolve the tracker subconfig without changing the checkpoint namespace.
pub(super) fn tracker_video_config(directory: &Path, options: ImportOptions) -> Result<Vec<u8>> {
    let mut bytes = vision_config(directory, options)?;
    if checkpoint_identity(&bytes)?.model_type == "sam3_video" {
        #[derive(Deserialize)]
        struct Parent {
            #[serde(flatten)]
            header: Header,
            tracker_config: Value,
        }
        let parent: Parent =
            serde_json::from_slice(&bytes).context("read Sam3VideoModel tracker_config")?;
        validate_header(&parent.header, "Sam3VideoModel")?;
        let mut tracker = parent.tracker_config;
        let fields = tracker.as_object_mut().context(
            "Sam3VideoModel tracker_config must be a built-in tracker configuration object",
        )?;
        fields
            .entry("model_type")
            .or_insert(Value::String("sam3_tracker_video".into()));
        bytes = serde_json::to_vec(&tracker).context("resolve nested Tracker Video config")?;
    }
    ensure!(
        checkpoint_identity(&bytes)?.model_type == "sam3_tracker_video",
        "SAM3 tracker stages require a built-in Sam3TrackerVideoModel or Sam3VideoModel tracker_config"
    );
    let config: Header =
        serde_json::from_slice(&bytes).context("read tracker video checkpoint header")?;
    validate_header(&config, "Sam3TrackerVideoModel")?;
    Ok(bytes)
}

fn validate_header(config: &Header, architecture: &str) -> Result<()> {
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == architecture)),
        "tracker video stages require the built-in {architecture} architecture"
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    ensure!(
        dtype.is_none_or(|dtype| dtype == DataType::Float32),
        "tracker video stages support original Float32 weights, not {dtype:?}"
    );
    Ok(())
}

pub(super) fn memory_namespace(source: &AdmittedSafeTensors, component: &str) -> Result<String> {
    let canonical = format!("{component}.");
    let wrapped = format!("tracker_model.{component}.");
    let mut present = [false; 2];
    for (key, _) in source.tensors() {
        present[0] |= key.starts_with(&canonical);
        present[1] |= key.starts_with(&wrapped);
    }
    match present {
        [true, false] => Ok(canonical),
        [false, true] => Ok(wrapped),
        _ => bail!(
            "tracker video {component} requires one complete canonical or tracker_model namespace; found canonical/wrapped presence {present:?}"
        ),
    }
}

impl Config {
    fn bind_mask(&self, source: &AdmittedSafeTensors) -> Result<(SpatialMaskDownsampler, usize)> {
        let width = self
            .mask_downsampler_embed_dim
            .map_or(256, NonZeroUsize::get);
        let kernel = self
            .mask_downsampler_kernel_size
            .map_or(3, NonZeroUsize::get);
        let stride = self
            .mask_downsampler_stride
            .unwrap_or(NonZeroUsize::new(2).unwrap());
        let padding = self.mask_downsampler_padding.unwrap_or(1);
        let total = self
            .mask_downsampler_total_stride
            .map_or(16, NonZeroUsize::get);
        let step = stride.get();
        ensure!(
            step > 1,
            "mask_downsampler_stride={step} must be greater than one"
        );
        ensure!(
            [width, kernel, padding, total, step]
                .into_iter()
                .all(|n| i64::try_from(n).is_ok()),
            "tracker video mask downsampler dimensions must fit ONNX Int64"
        );
        let mut remainder = total;
        let mut stages = 0;
        while remainder.is_multiple_of(step) {
            remainder /= step;
            stages += 1;
        }
        ensure!(
            remainder == 1,
            "mask_downsampler_total_stride={total} is not an exact power of mask_downsampler_stride={step}; restore checkpoint geometry"
        );
        let activation = activation(
            self.mask_downsampler_hidden_act.as_deref(),
            "mask_downsampler_hidden_act",
        )?;
        let namespace = memory_namespace(source, "memory_encoder.mask_downsampler")?;
        let mut roles = Roles::in_namespace(
            source,
            &namespace,
            "final_conv.weight",
            Some(DataType::Float32),
        )?;
        let mut layers = Vec::with_capacity(stages);
        let mut input = 1usize;
        for i in 0..stages {
            let output = input
                .checked_mul(step)
                .and_then(|n| n.checked_mul(step))
                .filter(|&n| i64::try_from(n).is_ok())
                .context("tracker video mask downsampler channel growth exceeds ONNX Int64")?;
            let stem = format!("layers.{i}");
            let convolution = conv(
                &mut roles,
                &format!("{stem}.conv"),
                [output, input, kernel, kernel],
            )?;
            let norm = LayerNorm::new(
                roles.take_parameter(&format!("{stem}.layer_norm.weight"), &[output])?,
                Some(roles.take_parameter(&format!("{stem}.layer_norm.bias"), &[output])?),
                1e-6,
                DataType::Float32,
            )?;
            layers.push((convolution, norm));
            input = output;
        }
        let projection = conv(&mut roles, "final_conv", [width, input, 1, 1])?;
        if let Some(key) = roles.source.keys().next() {
            bail!(
                "unexpected tracker mask downsampler tensor {namespace}{key}; restore the checkpoint config and weights as a matched pair"
            );
        }
        Ok((
            SpatialMaskDownsampler {
                stages: layers,
                stride,
                padding,
                activation,
                projection,
            },
            width,
        ))
    }

    fn bind_encoder(
        &self,
        source: &AdmittedSafeTensors,
        entry: bool,
    ) -> Result<SpatialMemoryEncoder> {
        let (mask, mask_width) = self.bind_mask(source)?;
        let input_width = self
            .memory_encoder_hidden_size
            .unwrap_or(NonZeroUsize::new(256).unwrap());
        let memory_width = self
            .memory_encoder_output_channels
            .unwrap_or(NonZeroUsize::new(64).unwrap());
        let hidden = input_width.get();
        let output = memory_width.get();
        let grid = match self.vision_config.as_ref().and_then(|c| c.backbone_feature_sizes.as_deref()) {
            Some(sizes) => *sizes.last().context("tracker vision_config.backbone_feature_sizes must contain the coarsest memory grid")?,
            None => [72; 2],
        };
        let num_blocks = self.memory_fuser_num_layers.unwrap_or(2);
        let fuser_width = self.memory_fuser_embed_dim.map_or(256, NonZeroUsize::get);
        let inner = self
            .memory_fuser_intermediate_dim
            .map_or(1024, NonZeroUsize::get);
        let kernel = self.memory_fuser_kernel_size.map_or(7, NonZeroUsize::get);
        let padding = self.memory_fuser_padding.unwrap_or(3);
        ensure!(
            mask_width == hidden && (num_blocks == 0 || fuser_width == hidden),
            "tracker memory encoder width {hidden}, mask width {mask_width}, and active fuser width {fuser_width} must match"
        );
        ensure!(
            output.is_multiple_of(4)
                && grid.iter().all(|&n| n > 0)
                && [hidden, output, inner, kernel, padding, grid[0], grid[1]]
                    .into_iter()
                    .all(|n| i64::try_from(n).is_ok()),
            "tracker memory encoder requires positive Int64 extents and an output width divisible by four for sine positions"
        );
        ensure!(
            num_blocks == 0 || padding.checked_mul(2) == Some(kernel - 1),
            "memory_fuser_kernel_size={kernel} and memory_fuser_padding={padding} must preserve the residual grid"
        );
        let mask_shape = if entry {
            self.entry_mask_shape(&mask, grid)?
        } else {
            [
                self.mask_extent(&mask, grid[0])?,
                self.mask_extent(&mask, grid[1])?,
            ]
        };
        let mask_namespace = memory_namespace(source, "memory_encoder.mask_downsampler")?;
        let namespace = mask_namespace
            .strip_suffix("mask_downsampler.")
            .context("resolve tracker memory encoder namespace")?;
        let mut roles = Roles::in_namespace(
            source,
            namespace,
            "feature_projection.weight",
            Some(DataType::Float32),
        )?;
        let feature_projection = conv(&mut roles, "feature_projection", [hidden, hidden, 1, 1])?;
        let memory_projection = conv(&mut roles, "projection", [output, hidden, 1, 1])?;
        let activation = activation(
            self.memory_fuser_hidden_act.as_deref(),
            "memory_fuser_hidden_act",
        )?;
        let mut blocks = Vec::new();
        for i in 0..num_blocks {
            let stem = format!("memory_fuser.layers.{i}");
            let depthwise = conv(
                &mut roles,
                &format!("{stem}.depthwise_conv"),
                [hidden, 1, kernel, kernel],
            )?;
            let norm = LayerNorm::new(
                roles.take_parameter(&format!("{stem}.layer_norm.weight"), &[hidden])?,
                Some(roles.take_parameter(&format!("{stem}.layer_norm.bias"), &[hidden])?),
                1e-6,
                DataType::Float32,
            )?;
            blocks.push(SpatialMemoryBlock {
                depthwise,
                padding,
                norm,
                expand: linear(
                    &mut roles,
                    &format!("{stem}.pointwise_conv1"),
                    inner,
                    hidden,
                )?,
                contract: linear(
                    &mut roles,
                    &format!("{stem}.pointwise_conv2"),
                    hidden,
                    inner,
                )?,
                activation,
                scale: roles.take_parameter(&format!("{stem}.scale"), &[hidden])?,
            });
        }
        if let Some(key) = roles
            .source
            .keys()
            .find(|k| !k.starts_with("mask_downsampler."))
        {
            bail!(
                "unexpected tracker memory encoder tensor {namespace}{key}; restore the checkpoint config and weights as a matched pair"
            );
        }
        Ok(SpatialMemoryEncoder {
            input_width,
            memory_width,
            grid,
            mask_shape,
            mask,
            feature_projection,
            blocks,
            memory_projection,
        })
    }

    fn mask_extent(&self, mask: &SpatialMaskDownsampler, grid: usize) -> Result<usize> {
        let size = grid
            .checked_mul(
                self.mask_downsampler_total_stride
                    .map_or(16, NonZeroUsize::get),
            )
            .filter(|&size| i64::try_from(size).is_ok())
            .context("tracker memory mask extent exceeds ONNX Int64")?;
        let extent = self.projected_mask_extent(mask, size)?;
        ensure!(
            extent == grid,
            "tracker memory mask size {size} projects to {extent}, not the declared vision extent {grid}"
        );
        Ok(size)
    }

    fn projected_mask_extent(&self, mask: &SpatialMaskDownsampler, size: usize) -> Result<usize> {
        let kernel = self
            .mask_downsampler_kernel_size
            .map_or(3, NonZeroUsize::get);
        let pad = mask
            .padding
            .checked_mul(2)
            .context("tracker memory mask padding overflow")?;
        let mut extent = size;
        for _ in &mask.stages {
            extent = extent
                .checked_add(pad)
                .and_then(|x| x.checked_sub(kernel))
                .context("tracker memory mask padded extent cannot fit the downsampling kernel")?
                / mask.stride.get()
                + 1;
        }
        Ok(extent)
    }

    fn entry_mask_shape(
        &self,
        mask: &SpatialMaskDownsampler,
        grid: [usize; 2],
    ) -> Result<[usize; 2]> {
        let image_size = self.image_size.map_or(1008, NonZeroUsize::get);
        let patch_size = self
            .prompt_encoder_config
            .as_ref()
            .and_then(|c| c.patch_size)
            .map_or(14, NonZeroUsize::get);
        let size = image_size.checked_mul(4).map(|side| side / patch_size)
            .and_then(|side| side.checked_mul(4))
            .filter(|&side| side > 0 && i64::try_from(side).is_ok())
            .context("tracker video memory mask resize target must be positive and fit ONNX Int64; check image_size and prompt_encoder_config.patch_size")?;
        let projected = self.projected_mask_extent(mask, size)?;
        ensure!(
            grid == [projected; 2],
            "tracker memory entry resize target {size} projects to {projected}x{projected}, not the declared vision grid {grid:?}; restore matching patch and mask geometry"
        );
        Ok([size; 2])
    }

    fn bind_entry(
        &self,
        source: &AdmittedSafeTensors,
        width: usize,
        mask_from_points: bool,
    ) -> Result<SpatialMemoryEntry> {
        let occlusion = if self.enable_occlusion_spatial_embedding.unwrap_or(true) {
            let namespace = memory_namespace(source, "memory_encoder.mask_downsampler")?;
            let prefix = namespace
                .strip_suffix("memory_encoder.mask_downsampler.")
                .context("resolve tracker occlusion tensor namespace")?;
            let name = format!("{prefix}occlusion_spatial_embedding_parameter");
            Some(
                Roles::new(source, &name, Some(DataType::Float32))?
                    .take_parameter(&name, &[1, width])?,
            )
        } else {
            None
        };
        Ok(SpatialMemoryEntry {
            mask_from_points,
            mask_scale: self.sigmoid_scale_for_mem_enc.unwrap_or(20.),
            mask_bias: self.sigmoid_bias_for_mem_enc.unwrap_or(-10.),
            occlusion,
        })
    }
}

pub(super) fn activation(name: Option<&str>, field: &str) -> Result<Activation> {
    Ok(match name.unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" => Activation::Silu,
        name => bail!(
            "unsupported tracker video {field}={name:?}; use a supported checkpoint activation"
        ),
    })
}

fn conv(roles: &mut Roles<'_>, name: &str, shape: [usize; 4]) -> Result<[Parameter; 2]> {
    Ok([
        roles.take_parameter(&format!("{name}.weight"), &shape)?,
        roles.take_parameter(&format!("{name}.bias"), &[shape[0]])?,
    ])
}
