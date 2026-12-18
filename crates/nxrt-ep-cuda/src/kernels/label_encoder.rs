//! Device-resident ONNX ML LabelEncoder lookup.

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ep_ops::label_encoder::NumericTable;
use nxrt_ir::{DataType, DeviceId, Node, Shape};
use nxrt_memory_api::MemoryRole;

use crate::error::driver_err;
use crate::runtime::{CudaRuntime, NativeDeviceAllocation, cuptr};

pub const DTYPES: &[DataType] = &[
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::Float32,
    DataType::Float64,
];

const SOURCE: &str = r#"
extern "C" __global__ void label_encoder(
    const void* input, void* output, const unsigned long long* table,
    unsigned long long elements, unsigned long long entries,
    int key_width, int value_width, int canonical_float) {
  for (auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long key = key_width == 8 ? ((const unsigned long long*)input)[i]
        : key_width == 4 ? ((const unsigned int*)input)[i] : ((const unsigned short*)input)[i];
    if (canonical_float && key_width == 4) {
      auto magnitude = key & 0x7fffffffull;
      if (magnitude == 0) key = 0;
      if (magnitude > 0x7f800000ull) key = 0x7fc00000ull;
    } else if (canonical_float) {
      auto magnitude = key & 0x7fffffffffffffffull;
      if (magnitude == 0) key = 0;
      if (magnitude > 0x7ff0000000000000ull) key = 0x7ff8000000000000ull;
    }
    unsigned long long lo = 0, hi = entries;
    while (lo < hi) {
      auto mid = lo + (hi - lo) / 2;
      if (table[mid * 2] < key) lo = mid + 1;
      else hi = mid;
    }
    auto value = lo < entries && table[lo * 2] == key
        ? table[lo * 2 + 1] : table[entries * 2 + 1];
    if (value_width == 8) ((unsigned long long*)output)[i] = value;
    else if (value_width == 4) ((unsigned int*)output)[i] = (unsigned int)value;
    else ((unsigned short*)output)[i] = (unsigned short)value;
  }
}
"#;

pub struct LabelEncoderFactory(pub Arc<CudaRuntime>);

impl KernelFactory for LabelEncoderFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        _: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        match NumericTable::parse(node, opset) {
            Err(error) => Some(error.to_string()),
            Ok(table)
                if dtypes.first().is_some_and(|dtype| {
                    *dtype != DataType::Undefined && *dtype != table.key_dtype
                }) =>
            {
                Some(format!(
                    "CUDA LabelEncoder requires a {:?} input matching the key table",
                    table.key_dtype
                ))
            }
            Ok(_) => None,
        }
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let table = NumericTable::parse(node, node.local_opset().unwrap_or(4))?;
        let entries = table.rows.len() as u64;
        let bytes = table
            .rows
            .into_iter()
            .chain(std::iter::once((0, table.fallback)))
            .flat_map(|(key, value)| key.to_le_bytes().into_iter().chain(value.to_le_bytes()))
            .collect::<Vec<_>>();
        let device = NativeDeviceAllocation::allocate(
            &self.0,
            bytes.len(),
            MemoryRole::Workspace { step_scoped: false },
        )?;
        // SAFETY: the owned allocation covers the full immutable table; htod is synchronous.
        unsafe { self.0.htod(&bytes, device.ptr()) }?;
        Ok(Box::new(Lookup {
            runtime: self.0.clone(),
            device,
            input_dtype: table.key_dtype,
            output_dtype: table.output_dtype,
            entries,
            canonical_float: table.canonical_float,
        }))
    }
}

struct Lookup {
    runtime: Arc<CudaRuntime>,
    device: NativeDeviceAllocation,
    input_dtype: DataType,
    output_dtype: DataType,
    entries: u64,
    canonical_float: bool,
}

impl Kernel for Lookup {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        nxrt_ep_api::CaptureSupport::unsupported(
            "CUDA LabelEncoder requires eager execution with a synchronized lookup table use",
        )
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "CUDA LabelEncoder requires one input and output".into(),
            ));
        };
        let device = DeviceId::cuda(self.runtime.ordinal());
        if input.device != device
            || output.device != device
            || input.dtype != self.input_dtype
            || output.dtype != self.output_dtype
            || input.shape != output.shape
            || !input.is_contiguous()
            || !output.is_contiguous()
        {
            return Err(EpError::KernelFailed("CUDA LabelEncoder requires contiguous tensors on the selected CUDA device, with lookup table types and equal shapes".into()));
        }
        let elements = input.validate()? as u64;
        output.validate()?;
        if elements == 0 {
            return Ok(());
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed("CUDA LabelEncoder currently requires eager execution; disable graph capture for this node".into()));
        }
        let src = cuptr(input.data_ptr::<u8>().cast::<c_void>());
        let dst = cuptr(output.data_ptr_mut::<u8>().cast_const().cast::<c_void>());
        let table = self.device.ptr();
        let key_width = self.input_dtype.byte_size() as i32;
        let value_width = self.output_dtype.byte_size() as i32;
        if !src.is_multiple_of(key_width as u64) || !dst.is_multiple_of(value_width as u64) {
            return Err(EpError::KernelFailed(
                "CUDA LabelEncoder requires element-aligned input and output addresses".into(),
            ));
        }
        let function = self
            .runtime
            .nvrtc_function("ml_label_encoder", SOURCE, "label_encoder")?;
        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&function);
        let canonical_float = i32::from(self.canonical_float);
        launch
            .arg(&src)
            .arg(&dst)
            .arg(&table)
            .arg(&elements)
            .arg(&self.entries)
            .arg(&key_width)
            .arg(&value_width)
            .arg(&canonical_float);
        // SAFETY: arguments match the device signature; validated dense buffers
        // and the owned lookup table cover all reads and writes until synchronize.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (elements.div_ceil(256).min(65_535) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch CUDA LabelEncoder", error))?;
        self.runtime.synchronize()
    }
}
