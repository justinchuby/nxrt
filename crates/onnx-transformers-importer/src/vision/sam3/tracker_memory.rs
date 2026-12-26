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
    models::spatial_mask_downsampler::SpatialMaskDownsampler,
    nn::{Activation, LayerNorm},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    mask_downsampler_embed_dim: Option<NonZeroUsize>,
    mask_downsampler_kernel_size: Option<NonZeroUsize>,
    mask_downsampler_stride: Option<NonZeroUsize>,
    mask_downsampler_padding: Option<usize>,
    mask_downsampler_total_stride: Option<NonZeroUsize>,
    mask_downsampler_hidden_act: Option<String>,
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
    let bytes = vision_config(directory, options)?;
    ensure!(
        checkpoint_identity(&bytes)?.model_type == "sam3_tracker_video",
        "SAM3 tracker memory masks require a built-in Sam3TrackerVideoModel checkpoint"
    );
    let config: Config =
        serde_json::from_slice(&bytes).context("read tracker video mask downsampler config")?;
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == "Sam3TrackerVideoModel")),
        "tracker video mask downsampling requires the Sam3TrackerVideoModel architecture"
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    ensure!(
        dtype.is_none_or(|dtype| dtype == DataType::Float32),
        "tracker video mask downsampling supports original Float32 weights, not {dtype:?}"
    );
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
        let activation = match self
            .mask_downsampler_hidden_act
            .as_deref()
            .unwrap_or("gelu")
        {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "relu" => Activation::Relu,
            "silu" => Activation::Silu,
            name => bail!(
                "unsupported tracker video mask_downsampler_hidden_act={name:?}; use a supported checkpoint activation"
            ),
        };
        let namespace = mask_namespace(source)?;
        let mut roles = Roles::in_namespace(
            source,
            namespace,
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
}

fn mask_namespace(source: &AdmittedSafeTensors) -> Result<&'static str> {
    let canonical = "memory_encoder.mask_downsampler.";
    let wrapped = "tracker_model.memory_encoder.mask_downsampler.";
    let mut present = [false; 2];
    for (key, _) in source.tensors() {
        present[0] |= key.starts_with(canonical);
        present[1] |= key.starts_with(wrapped);
    }
    match present {
        [true, false] => Ok(canonical),
        [false, true] => Ok(wrapped),
        _ => bail!(
            "tracker video mask downsampler requires one complete canonical or tracker_model namespace; found canonical/wrapped presence {present:?}"
        ),
    }
}

fn conv(roles: &mut Roles<'_>, name: &str, shape: [usize; 4]) -> Result<[Parameter; 2]> {
    Ok([
        roles.take_parameter(&format!("{name}.weight"), &shape)?,
        roles.take_parameter(&format!("{name}.bias"), &[shape[0]])?,
    ])
}
