//! ONNX `InstanceNormalization` and `GroupNormalization`.

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, Node};

use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, cuptr};

const BLOCK: u32 = 256;
const SOURCE: &str = r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>

template <typename T> __device__ float load_norm(T value);
template <> __device__ float load_norm<float>(float value) { return value; }
template <> __device__ float load_norm<__half>(__half value) { return __half2float(value); }
template <> __device__ float load_norm<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}
template <typename T> __device__ T store_norm(double value);
template <> __device__ float store_norm<float>(double value) { return static_cast<float>(value); }
template <> __device__ double store_norm<double>(double value) { return value; }
template <> __device__ __half store_norm<__half>(double value) {
  return __double2half(value);
}
template <> __device__ __nv_bfloat16 store_norm<__nv_bfloat16>(double value) {
  return __double2bfloat16(value);
}

template <typename Acc, typename T>
__device__ Acc group_load(T value) { return static_cast<Acc>(load_norm<T>(value)); }
template <typename Acc>
__device__ Acc group_load(double value) { return static_cast<Acc>(value); }

template <typename Acc> __device__ Acc group_std(Acc variance);
template <> __device__ float group_std(float variance) { return rsqrtf(variance); }
template <> __device__ double group_std(double variance) { return 1.0 / sqrt(variance); }

template <typename Acc, bool DIVIDE>
__device__ Acc group_scale(Acc variance) {
  return DIVIDE ? static_cast<Acc>(sqrtf(static_cast<float>(variance))) : group_std(variance);
}

template <typename T, typename Acc, bool TYPED_AFFINE>
__device__ T group_affine(Acc value, T scale, T bias) {
  if (TYPED_AFFINE) {
    const double normalized = group_load<double>(store_norm<T>(static_cast<double>(value)));
    const T scaled = store_norm<T>(__dmul_rn(normalized, group_load<double>(scale)));
    return store_norm<T>(__dadd_rn(group_load<double>(scaled), group_load<double>(bias)));
  }
  return store_norm<T>(value * group_load<Acc>(scale) + group_load<Acc>(bias));
}

template <int STASH, typename Acc>
__device__ Acc round_group_value(Acc value) {
  if (STASH == 10) return static_cast<Acc>(__half2float(__double2half(value)));
  if (STASH == 16) return static_cast<Acc>(__bfloat162float(__double2bfloat16(value)));
  return value;
}

template <typename Acc, int STASH, typename T>
__device__ Acc load_group_value(T value) {
  // Round Float64 directly to the stash format; a Float32 intermediate can double-round.
  return STASH == 0 ? group_load<Acc>(value)
                    : static_cast<Acc>(round_group_value<STASH>(group_load<double>(value)));
}

template <typename Acc> __device__ Acc add_square(Acc sum, Acc value) {
  return sum + value * value;
}
template <> __device__ double add_square(double sum, double value) {
  return __dadd_rn(sum, __dmul_rn(value, value));
}

// Low-stash statistics follow the schema's rounded E[X^2] - E[X]^2.
// The ordinary FLOAT/DOUBLE path keeps its centered variance reduction.
template <typename T, typename Acc, int STASH, bool TYPED_AFFINE, bool DIVIDE>
__device__ void normalize_group(
    const T* x, const T* scale, const T* bias, T* y,
    unsigned long long group_size, unsigned long long spatial,
    unsigned long long channels_per_group, unsigned long long num_groups,
    int per_channel, float epsilon) {
  __shared__ Acc sums[256];
  __shared__ Acc squares[256];
  const unsigned long long flat_group = blockIdx.x;
  const unsigned long long base = flat_group * group_size;
  Acc sum = 0;
  for (unsigned long long offset = threadIdx.x; offset < group_size; offset += blockDim.x) {
    sum += load_group_value<Acc, STASH>(x[base + offset]);
  }
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride != 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sums[threadIdx.x] += sums[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const Acc mean = round_group_value<STASH>(sums[0] / static_cast<Acc>(group_size));
  Acc square = 0;
  for (unsigned long long offset = threadIdx.x; offset < group_size; offset += blockDim.x) {
    const Acc value = load_group_value<Acc, STASH>(x[base + offset]);
    if (STASH == 0) {
      square = add_square(square, value - mean);
    } else {
      square += round_group_value<STASH>(value * value);
    }
  }
  squares[threadIdx.x] = square;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride != 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      squares[threadIdx.x] += squares[threadIdx.x + stride];
    }
    __syncthreads();
  }
  Acc variance = round_group_value<STASH>(squares[0] / static_cast<Acc>(group_size));
  if (STASH != 0) variance = round_group_value<STASH>(variance - round_group_value<STASH>(mean * mean));
  const Acc stabilized = round_group_value<STASH>(variance + round_group_value<STASH>(static_cast<Acc>(epsilon)));
  const Acc scale_norm = round_group_value<STASH>(group_scale<Acc, DIVIDE>(stabilized));
  const unsigned long long group = flat_group % num_groups;
  for (unsigned long long offset = threadIdx.x; offset < group_size; offset += blockDim.x) {
    const unsigned long long channel_in_group = offset / spatial;
    const unsigned long long affine =
        per_channel ? group * channels_per_group + channel_in_group : group;
    const Acc centered = round_group_value<STASH>(load_group_value<Acc, STASH>(x[base + offset]) - mean);
    const Acc value = round_group_value<STASH>(DIVIDE ? centered / scale_norm : centered * scale_norm);
    y[base + offset] = group_affine<T, Acc, TYPED_AFFINE>(value, scale[affine], bias[affine]);
  }
}

#define DEFINE_NORMALIZE_GROUP(TYPE, ACC, STASH, TYPED_AFFINE, DIVIDE, SUFFIX) \
extern "C" __global__ void normalize_group_##SUFFIX( \
    const TYPE* x, const TYPE* scale, const TYPE* bias, TYPE* y, \
    unsigned long long group_size, unsigned long long spatial, \
    unsigned long long channels_per_group, unsigned long long num_groups, \
    int per_channel, float epsilon) { \
  normalize_group<TYPE, ACC, STASH, TYPED_AFFINE, DIVIDE>( \
      x, scale, bias, y, group_size, spatial, channels_per_group, num_groups, per_channel, epsilon); \
}

DEFINE_NORMALIZE_GROUP(float, float, 0, false, false, f32)
DEFINE_NORMALIZE_GROUP(__half, float, 0, false, false, f16)
DEFINE_NORMALIZE_GROUP(__nv_bfloat16, float, 0, false, false, bf16)
DEFINE_NORMALIZE_GROUP(double, double, 0, true, false, f64)
DEFINE_NORMALIZE_GROUP(__half, float, 0, true, true, f16_float_stash)
DEFINE_NORMALIZE_GROUP(__nv_bfloat16, float, 0, true, true, bf16_float_stash)
DEFINE_NORMALIZE_GROUP(double, float, 0, true, true, f64_float_stash)

#define DEFINE_EXTRA_STASHES(TYPE, SUFFIX) \
  DEFINE_NORMALIZE_GROUP(TYPE, float, 10, true, true, SUFFIX##_f16_stash) \
  DEFINE_NORMALIZE_GROUP(TYPE, float, 16, true, true, SUFFIX##_bf16_stash)

DEFINE_EXTRA_STASHES(float, f32)
DEFINE_EXTRA_STASHES(__half, f16)
DEFINE_EXTRA_STASHES(__nv_bfloat16, bf16)
DEFINE_EXTRA_STASHES(double, f64)
DEFINE_NORMALIZE_GROUP(float, double, 0, true, false, f32_double_stash)
DEFINE_NORMALIZE_GROUP(__half, double, 0, true, false, f16_double_stash)
DEFINE_NORMALIZE_GROUP(__nv_bfloat16, double, 0, true, false, bf16_double_stash)
"#;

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
            .nvrtc_function("group_normalization_v3", SOURCE, entry)?;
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
