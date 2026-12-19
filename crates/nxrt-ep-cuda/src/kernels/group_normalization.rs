//! ONNX `InstanceNormalization` and `GroupNormalization`.

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ep_ops::group_normalization::CUDA_SOURCE;
use nxrt_ir::{DataType, Node};

use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, cuptr};

const BLOCK: u32 = 256;

#[derive(Clone, Copy, Debug)]
enum Affine {
    PerGroup,
    PerChannel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stash {
    Instance,
    Legacy,
    Float,
    Double,
    Float16,
    BFloat16,
}

impl Stash {
    fn read(node: &Node, opset: u64) -> Result<Self> {
        match nxrt_ep_ops::group_normalization::declared_stash_type(node, opset)
            .map_err(EpError::KernelFailed)?
        {
            None => Ok(Self::Legacy),
            Some(1) => Ok(Self::Float),
            Some(11) => Ok(Self::Double),
            Some(10) => Ok(Self::Float16),
            Some(16) => Ok(Self::BFloat16),
            Some(stash) => Err(EpError::KernelFailed(format!(
                "GroupNormalization stash_type={stash} is invalid; use FLOAT (1), FLOAT16 (10), DOUBLE (11), or BFLOAT16 (16)"
            ))),
        }
    }

    fn kernel_entry(self, dtype: DataType) -> Result<&'static str> {
        let stash = if self == Self::Legacy {
            match dtype {
                DataType::Float32 => Self::Float,
                DataType::Float64 => Self::Double,
                DataType::Float16 => Self::Float16,
                DataType::BFloat16 => Self::BFloat16,
                _ => self,
            }
        } else {
            self
        };
        match (dtype, stash) {
            (DataType::Float64, Self::Float) => Ok("normalize_group_f64_float_stash"),
            (DataType::Float64, Self::Double) => Ok("normalize_group_f64"),
            (DataType::Float32, Self::Float | Self::Instance) => Ok("normalize_group_f32"),
            (DataType::Float16, Self::Instance) => Ok("normalize_group_f16"),
            (DataType::BFloat16, Self::Instance) => Ok("normalize_group_bf16"),
            (DataType::Float16, Self::Float) => Ok("normalize_group_f16_float_stash"),
            (DataType::BFloat16, Self::Float) => Ok("normalize_group_bf16_float_stash"),
            (DataType::Float32, Self::Float16) => Ok("normalize_group_f32_f16_stash"),
            (DataType::Float16, Self::Float16) => Ok("normalize_group_f16_f16_stash"),
            (DataType::BFloat16, Self::Float16) => Ok("normalize_group_bf16_f16_stash"),
            (DataType::Float64, Self::Float16) => Ok("normalize_group_f64_f16_stash"),
            (DataType::Float32, Self::BFloat16) => Ok("normalize_group_f32_bf16_stash"),
            (DataType::Float16, Self::BFloat16) => Ok("normalize_group_f16_bf16_stash"),
            (DataType::BFloat16, Self::BFloat16) => Ok("normalize_group_bf16_bf16_stash"),
            (DataType::Float64, Self::BFloat16) => Ok("normalize_group_f64_bf16_stash"),
            (DataType::Float32, Self::Double) => Ok("normalize_group_f32_double_stash"),
            (DataType::Float16, Self::Double) => Ok("normalize_group_f16_double_stash"),
            (DataType::BFloat16, Self::Double) => Ok("normalize_group_bf16_double_stash"),
            _ => Err(not_implemented(format!(
                "normalization dtype {dtype:?} (supported: Float32, Float16, BFloat16, and Float64 for GroupNormalization)"
            ))),
        }
    }
}

pub struct InstanceNormalizationFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for InstanceNormalizationFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GroupNormalizationKernel {
            runtime: self.runtime.clone(),
            groups: None,
            stash: Stash::Instance,
            epsilon: node
                .attr("epsilon")
                .and_then(|attribute| attribute.as_float())
                .unwrap_or(1e-5),
            affine: Affine::PerChannel,
        }))
    }
}

pub struct GroupNormalizationFactory {
    pub runtime: Arc<CudaRuntime>,
    pub since_version: u64,
}

impl KernelFactory for GroupNormalizationFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        _shapes: &[nxrt_ir::Shape],
        dtypes: &[nxrt_ir::DataType],
    ) -> Option<String> {
        Stash::read(node, opset)
            .and_then(|stash| {
                if let Some(&dtype) = dtypes.first() {
                    stash.kernel_entry(dtype)?;
                }
                Ok(())
            })
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let (groups, epsilon, affine, stash) = parse_group_attributes(node, self.since_version)?;
        Ok(Box::new(GroupNormalizationKernel {
            runtime: self.runtime.clone(),
            groups: Some(groups),
            stash,
            epsilon,
            affine,
        }))
    }
}

fn parse_group_attributes(node: &Node, since_version: u64) -> Result<(usize, f32, Affine, Stash)> {
    let groups = node
        .attr("num_groups")
        .and_then(|attribute| attribute.as_int())
        .ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_ep GroupNormalization: required num_groups attribute is missing".into(),
            )
        })?;
    let groups = usize::try_from(groups)
        .ok()
        .filter(|&value| value != 0)
        .ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep GroupNormalization: num_groups must be positive, got {groups}"
            ))
        })?;
    Ok((
        groups,
        node.attr("epsilon")
            .and_then(|attribute| attribute.as_float())
            .unwrap_or(1e-5),
        if since_version >= 21 {
            Affine::PerChannel
        } else {
            Affine::PerGroup
        },
        Stash::read(node, since_version)?,
    ))
}

struct GroupNormalizationKernel {
    runtime: Arc<CudaRuntime>,
    groups: Option<usize>,
    stash: Stash,
    epsilon: f32,
    affine: Affine,
}

impl Kernel for GroupNormalizationKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let op = if self.groups.is_some() {
            "GroupNormalization"
        } else {
            "InstanceNormalization"
        };
        if inputs.len() != 3 || outputs.len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: expected 3 inputs and 1 output, got {} and {}",
                inputs.len(),
                outputs.len()
            )));
        }
        let x = &inputs[0];
        if x.shape.len() < 3 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: X must have rank at least 3"
            )));
        }
        if self.groups.is_none() && x.dtype == DataType::Float64 {
            return Err(not_implemented(format!(
                "{op} does not support Float64 on CUDA; select a provider preserving the input precision"
            )));
        }
        let entry = self.stash.kernel_entry(x.dtype)?;
        if inputs
            .iter()
            .any(|input| input.dtype != x.dtype || !input.is_contiguous())
            || outputs[0].dtype != x.dtype
            || !outputs[0].is_contiguous()
        {
            return Err(not_implemented(format!(
                "{op} requires contiguous, same-dtype tensors"
            )));
        }
        if outputs[0].shape != x.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output shape must match X"
            )));
        }
        let channels = x.shape[1];
        let spatial = x.shape[2..].iter().product::<usize>();
        let groups = self.groups.unwrap_or(channels);
        if channels == 0 || spatial == 0 || !channels.is_multiple_of(groups) {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: channels ({channels}) must be non-zero and divisible by groups ({groups}); spatial dimensions must be non-empty"
            )));
        }
        let affine_length = match self.affine {
            Affine::PerGroup => groups,
            Affine::PerChannel => channels,
        };
        for (name, input) in [("scale", &inputs[1]), ("bias", &inputs[2])] {
            if input.shape != [affine_length] {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: {name} must have shape [{affine_length}], got {:?}",
                    input.shape
                )));
            }
        }

        let instances = x.shape[0];
        let flat_groups = instances
            .checked_mul(groups)
            .ok_or_else(|| EpError::KernelFailed(format!("cuda_ep {op}: group count overflow")))?;
        if flat_groups == 0 {
            return Ok(());
        }
        let grid = u32::try_from(flat_groups).map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep {op}: {flat_groups} groups exceed CUDA grid"
            ))
        })?;
        if matches!(x.dtype, DataType::Float16 | DataType::BFloat16)
            || matches!(self.stash, Stash::Float16 | Stash::BFloat16)
        {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        let function = self
            .runtime
            .nvrtc_function("group_normalization_v4", CUDA_SOURCE, entry)?;
        let x_pointer = cuptr(x.data_ptr::<u8>() as *const c_void);
        let scale_pointer = cuptr(inputs[1].data_ptr::<u8>() as *const c_void);
        let bias_pointer = cuptr(inputs[2].data_ptr::<u8>() as *const c_void);
        let output_pointer = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let channels_per_group = channels / groups;
        let group_size = channels_per_group
            .checked_mul(spatial)
            .ok_or_else(|| EpError::KernelFailed(format!("cuda_ep {op}: group size overflow")))?
            as u64;
        let spatial = spatial as u64;
        let channels_per_group = channels_per_group as u64;
        let groups = groups as u64;
        let per_channel = matches!(self.affine, Affine::PerChannel) as i32;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&x_pointer)
            .arg(&scale_pointer)
            .arg(&bias_pointer)
            .arg(&output_pointer)
            .arg(&group_size)
            .arg(&spatial)
            .arg(&channels_per_group)
            .arg(&groups)
            .arg(&per_channel)
            .arg(&self.epsilon);
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|error| driver_err(&format!("launch {op}"), error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, Node, NodeId};

    #[test]
    fn group_normalization_requires_positive_group_count() {
        let node = Node::new(NodeId(0), "GroupNormalization", vec![], vec![]);
        assert!(parse_group_attributes(&node, 18).is_err());

        let mut node = node;
        node.attributes
            .insert("num_groups".into(), Attribute::Int(0));
        assert!(parse_group_attributes(&node, 18).is_err());
    }

    #[test]
    fn opset_21_rejects_invalid_stash_type() {
        let mut node = Node::new(NodeId(0), "GroupNormalization", vec![], vec![]);
        node.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        node.attributes
            .insert("stash_type".into(), Attribute::Int(6));
        assert!(parse_group_attributes(&node, 21).is_err());
        assert!(parse_group_attributes(&node, 18).is_ok());
        assert!(
            nxrt_ep_ops::group_normalization::unsupported_stash(&node, 21)
                .unwrap()
                .contains("stash_type=6")
        );
        assert!(nxrt_ep_ops::group_normalization::unsupported_stash(&node, 18).is_none());
    }

    #[test]
    fn float64_group_norm_selects_the_declared_statistic_precision() {
        let mut node = Node::new(NodeId(0), "GroupNormalization", vec![], vec![]);
        node.attributes
            .insert("num_groups".into(), Attribute::Int(1));
        let (_, _, _, legacy) = parse_group_attributes(&node, 18).unwrap();
        let (_, _, _, default) = parse_group_attributes(&node, 21).unwrap();
        node.attributes
            .insert("stash_type".into(), Attribute::Int(11));
        let (_, _, _, double) = parse_group_attributes(&node, 21).unwrap();
        assert_eq!(
            legacy.kernel_entry(DataType::Float64).unwrap(),
            "normalize_group_f64"
        );
        assert_eq!(
            default.kernel_entry(DataType::Float64).unwrap(),
            "normalize_group_f64_float_stash"
        );
        assert_eq!(
            double.kernel_entry(DataType::Float64).unwrap(),
            "normalize_group_f64"
        );
        assert_eq!(
            double.kernel_entry(DataType::Float32).unwrap(),
            "normalize_group_f32_double_stash"
        );
    }

    #[test]
    fn half_storage_distinguishes_legacy_float_and_instance_statistics() {
        assert_eq!(
            Stash::Legacy.kernel_entry(DataType::Float16).unwrap(),
            "normalize_group_f16_f16_stash"
        );
        assert_eq!(
            Stash::Legacy.kernel_entry(DataType::BFloat16).unwrap(),
            "normalize_group_bf16_bf16_stash"
        );
        assert_eq!(
            Stash::Float.kernel_entry(DataType::Float16).unwrap(),
            "normalize_group_f16_float_stash"
        );
        assert_eq!(
            Stash::Instance.kernel_entry(DataType::Float16).unwrap(),
            "normalize_group_f16"
        );
        assert_eq!(
            Stash::Float16.kernel_entry(DataType::Float64).unwrap(),
            "normalize_group_f64_f16_stash"
        );
    }
}
