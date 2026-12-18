//! Device-resident ONNX ML LabelEncoder lookup through HIPRTC.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, LazyLock};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::label_encoder::{NUMERIC_LOOKUP_SOURCE, NumericTable, validate_device_io};
use nxrt_ir::{DataType, DeviceId, Node, Shape, TensorLayout};

use crate::hip::{CopyKind, HipDevice, HipKernel, ptr_arg};

pub(crate) static SOURCE: LazyLock<String> = LazyLock::new(|| {
    format!("#define NXRT_LOOKUP_DEVICE __device__\n{NUMERIC_LOOKUP_SOURCE}{DISPATCH}\0")
});

const DISPATCH: &str = r#"
extern "C" __global__ void label_encoder(
    const void* input, void* output, const unsigned long long* table,
    unsigned long long elements, unsigned long long entries,
    int key_width, int value_width, int canonical_float) {
  for (auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += (unsigned long long)gridDim.x * blockDim.x) {
    nxrt_label_lookup(input, output, table, i, entries, key_width, value_width, canonical_float);
  }
}
"#;

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == "ai.onnx.ml" && node.op_type == "LabelEncoder"
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU LabelEncoder: {detail}"))
}

pub(crate) fn parse(node: &Node, opset: u64) -> Result<NumericTable> {
    if !(2..=5).contains(&opset) || !node.overload.is_empty() {
        return Err(invalid(format_args!(
            "requires a standard ML LabelEncoder at opset 2 through 5, got {opset}; run opset conversion"
        )));
    }
    NumericTable::parse(node, opset)
}

pub(crate) fn admit(
    table: &NumericTable,
    shapes: &[Shape],
    input_dtypes: &[DataType],
    layouts: &[TensorLayout],
) -> Result<()> {
    let ([shape], [dtype], [layout]) = (shapes, input_dtypes, layouts) else {
        return Err(invalid(
            "bind one numeric tensor with shape and layout metadata",
        ));
    };
    if *dtype != table.key_dtype {
        return Err(invalid(format_args!(
            "input has {dtype:?} elements, but the key table requires {:?}",
            table.key_dtype
        )));
    }
    if layout.strides.is_some()
        && !nxrt_ir::as_static_shape(shape).is_some_and(|shape| layout.is_contiguous(&shape))
    {
        return Err(invalid("materialize noncontiguous input before binding"));
    }
    Ok(())
}

struct Dictionary {
    hip: Arc<HipDevice>,
    address: NonNull<c_void>,
}

// SAFETY: this opaque HIP allocation is written only before publication.
// Borrowers launch synchronously on the retained device, and only the owner
// frees it, after those borrows have ended.
unsafe impl Send for Dictionary {}
unsafe impl Sync for Dictionary {}

impl Drop for Dictionary {
    fn drop(&mut self) {
        // SAFETY: no kernel can still borrow this table; HIP launches synchronize.
        if let Err(error) = unsafe { self.hip.free(self.address.as_ptr()) } {
            tracing::error!(%error, "AMD GPU LabelEncoder dictionary release failed");
        }
    }
}

pub(crate) struct Lookup {
    device: DeviceId,
    kernel: Arc<HipKernel>,
    dictionary: Dictionary,
    entries: u64,
    key_dtype: DataType,
    value_dtype: DataType,
    canonical_float: bool,
}

impl Lookup {
    pub(crate) fn new(
        table: NumericTable,
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        let bytes = table.word_table_bytes();
        let address = hip.allocate(bytes.len())?;
        let dictionary = Dictionary { hip, address };
        // SAFETY: this new HIP allocation owns a disjoint range as large as
        // the host bytes, which stay live through the synchronous copy.
        unsafe {
            dictionary.hip.copy(
                bytes.as_ptr().cast(),
                address.as_ptr(),
                bytes.len(),
                CopyKind::HostToDevice,
            )
        }?;
        Ok(Self {
            device,
            kernel,
            dictionary,
            entries: table.rows.len() as u64,
            key_dtype: table.key_dtype,
            value_dtype: table.output_dtype,
            canonical_float: table.canonical_float,
        })
    }
}

impl Kernel for Lookup {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(invalid("bind one tensor input and one output"));
        };
        let mut elements =
            validate_device_io(input, output, self.device, self.key_dtype, self.value_dtype)?
                as u64;
        if elements == 0 {
            return Ok(());
        }
        let mut src = input.data_ptr::<c_void>();
        let mut dst = output.data_ptr_mut::<c_void>();
        let mut table = self.dictionary.address.as_ptr();
        let mut entries = self.entries;
        let mut key_width = self.key_dtype.byte_size() as i32;
        let mut value_width = self.value_dtype.byte_size() as i32;
        let mut canonical_float = i32::from(self.canonical_float);
        let blocks = elements.div_ceil(256).min(65_535) as u32;
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut dst),
            ptr_arg(&mut table),
            ptr_arg(&mut elements),
            ptr_arg(&mut entries),
            ptr_arg(&mut key_width),
            ptr_arg(&mut value_width),
            ptr_arg(&mut canonical_float),
        ];
        // SAFETY: argument types match the entry point; validated disjoint
        // tensor storage and the immutable table are borrowed until completion.
        unsafe { self.kernel.launch(blocks, 256, &mut args) }
    }
}
