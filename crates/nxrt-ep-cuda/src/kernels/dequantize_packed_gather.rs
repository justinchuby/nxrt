//! CUDA `DequantizePacked -> Gather(axis=0)` without materializing the table.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{
    CaptureSupport, DeviceGraphResource, DevicePtr, EpError, ExecutionProvider, Kernel,
    KernelConstantInput, KernelFactory, Result, SealedDeviceAllocation, TensorBacking, TensorMut,
    TensorView,
};
use nxrt_ir::dequantize_packed::Metadata;
use nxrt_ir::{DataType, DeviceId, DeviceType, Node, dequantize_packed_gather};

use super::dequantize_packed::{decoder_kind, decoder_source};
use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, MappedHostTable, cuptr};

const ENTRY: &str = "dequantize_packed_gather";
const ROWS_ENTRY: &str = "dequantize_packed_gather_rows";
const VALIDATE_ENTRY: &str = "dequantize_packed_gather_validate_indices";
const THREADS: u32 = 256;
/// Packed bytes one CTA stages in shared memory per row chunk.
const ROW_CHUNK_BYTES: usize = 16 * 1024;

const GATHER_SOURCE: &str = r#"
__device__ __forceinline__ long long packed_gather_row(
    const void* indices, unsigned long long selected, long long rows, int index_is_i64)
{
    const long long row = index_is_i64
        ? ((const long long*)indices)[selected]
        : (long long)((const int*)indices)[selected];
    return row < 0 ? row + rows : row;
}

__device__ __forceinline__ void store_gathered(
    unsigned char* output, unsigned long long lane, int dtype, float value)
{
    switch (dtype) {
    case 1: reinterpret_cast<float*>(output)[lane] = value; break;
    case 11: reinterpret_cast<double*>(output)[lane] = value; break;
    case 10: {
        unsigned short f16;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(f16) : "f"(value));
        reinterpret_cast<unsigned short*>(output)[lane] = f16;
        break;
    }
    case 16:
        reinterpret_cast<unsigned short*>(output)[lane] = to_bfloat16(value);
        break;
    }
}

extern "C" __global__ void dequantize_packed_gather_validate_indices(
    const void* indices, unsigned long long count, long long rows,
    int index_is_i64, unsigned int* capture_error)
{
    unsigned long long selected =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)blockDim.x * gridDim.x;
    for (; selected < count; selected += stride) {
        const long long row = packed_gather_row(indices, selected, rows, index_is_i64);
        if (row < 0 || row >= rows) atomicOr(capture_error, 64u);
    }
}

extern "C" __global__ void dequantize_packed_gather(
    const unsigned char* packed, const void* indices, unsigned char* output,
    unsigned long long lanes, unsigned long long row_elements,
    long long rows, unsigned long long selections_per_batch, int index_is_i64, int width, int bytes, int kind, int dtype,
    unsigned int* capture_error)
{
    unsigned long long lane =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)blockDim.x * gridDim.x;
    for (; lane < lanes; lane += stride) {
        const unsigned long long selected = lane / row_elements;
        const long long row = packed_gather_row(indices, selected, rows, index_is_i64);
        if (row < 0 || row >= rows) {
            if (capture_error) atomicOr(capture_error, 64u);
            continue;
        }
        const unsigned long long source_lane =
            (selected / selections_per_batch * rows + (unsigned long long)row) * row_elements + lane % row_elements;
        const unsigned char* block = packed + source_lane / width * bytes;
        store_gathered(output, lane, dtype, decode_onnx_gguf(block, kind, source_lane % width));
    }
}

// One CTA per (selected row, chunk of whole blocks). The chunk's packed bytes
// are read once with coalesced loads and decoded from shared memory, so a
// table in mapped host memory crosses the bus once per selected byte.
extern "C" __global__ void dequantize_packed_gather_rows(
    const unsigned char* packed, const void* indices, unsigned char* output,
    unsigned long long row_elements, long long rows, int index_is_i64,
    int width, int bytes, int kind, int dtype, unsigned int chunk_blocks,
    unsigned int* capture_error)
{
    extern __shared__ __align__(16) unsigned char staged[];
    const unsigned long long selected = blockIdx.x;
    const long long row = packed_gather_row(indices, selected, rows, index_is_i64);
    if (row < 0 || row >= rows) {
        if (capture_error && threadIdx.x == 0) atomicOr(capture_error, 64u);
        return;
    }
    const unsigned long long row_blocks = row_elements / width;
    const unsigned long long first = (unsigned long long)blockIdx.y * chunk_blocks;
    if (first >= row_blocks) return;
    const unsigned long long blocks =
        row_blocks - first < chunk_blocks ? row_blocks - first : chunk_blocks;
    const unsigned char* source =
        packed + ((unsigned long long)row * row_blocks + first) * bytes;
    const unsigned long long count = blocks * bytes;
    if ((((unsigned long long)source) & 3ull) == 0 && (count & 3ull) == 0) {
        const unsigned int* words = reinterpret_cast<const unsigned int*>(source);
        unsigned int* staged_words = reinterpret_cast<unsigned int*>(staged);
        for (unsigned long long i = threadIdx.x; i < count / 4; i += blockDim.x)
            staged_words[i] = words[i];
    } else {
        for (unsigned long long i = threadIdx.x; i < count; i += blockDim.x)
            staged[i] = source[i];
    }
    __syncthreads();
    const unsigned long long base = selected * row_elements + first * width;
    for (unsigned long long e = threadIdx.x; e < blocks * width; e += blockDim.x)
        store_gathered(output, base + e, dtype,
                       decode_onnx_gguf(staged + e / width * bytes, kind, e % width));
}
"#;

pub(super) struct Factory(pub Arc<CudaRuntime>);

/// Whether a node's packed table (input 0) is a row-gather table that the
/// kernel keeps in mapped host memory instead of device memory.
///
/// A row gather reads only the selected rows, so its per-step traffic is
/// independent of the table size while device residency costs the whole
/// table. Embedding tables such as Gemma's per-layer token embeddings are
/// gigabytes of which each token reads a few kilobytes; like llama.cpp's
/// host-resident input layer, they are served from host memory.
pub(crate) fn host_resident_table(node: &Node, input_idx: usize) -> bool {
    if input_idx != 0 {
        return false;
    }
    if node.domain() == nxrt_ir::RUNTIME_DOMAIN && node.op_type == dequantize_packed_gather::OP {
        return Metadata::from_node(node)
            .is_ok_and(|metadata| dequantize_packed_gather::batch_dims(node, &metadata) == Ok(0));
    }
    matches!(
        nxrt_ir::gguf_functions::parse_verified(node),
        Some(nxrt_ir::gguf_functions::VerifiedGgufOp::PackedGetRows(spec)) if spec.batch_dims == 0
    )
}

/// Where a prepared constant table lives.
enum TableStorage {
    /// Page-locked host memory that kernels read through its mapped address.
    Host(MappedHostTable),
    /// Device fallback when host memory cannot be page-locked.
    Device(Arc<dyn SealedDeviceAllocation>),
}

/// A prepared constant packed table, shared by every shape specialization of
/// one node.
struct HostTable {
    table: TableStorage,
    dtype: DataType,
    shape: Vec<usize>,
    strides: Vec<i64>,
    device: DeviceId,
}

struct PackedGatherKernel {
    runtime: Arc<CudaRuntime>,
    metadata: Metadata,
    batch_dims: usize,
    host_table: Option<Arc<HostTable>>,
    last_call_capture_safe: AtomicBool,
}

fn invalid(detail: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("cuda_ep DequantizePackedGather: {}", detail.into()))
}

fn source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let mut source = decoder_source().to_owned();
        source.push_str(GATHER_SOURCE);
        source
    })
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let metadata = Metadata::from_node(node).map_err(invalid)?;
        let batch_dims = dequantize_packed_gather::batch_dims(node, &metadata).map_err(invalid)?;
        Ok(Box::new(PackedGatherKernel {
            runtime: self.0.clone(),
            metadata,
            batch_dims,
            host_table: None,
            last_call_capture_safe: AtomicBool::new(false),
        }))
    }
}

/// Grid of the row-staged kernel.
struct StagedLaunch {
    selected: u32,
    chunks: u32,
    chunk_blocks: u32,
    shared_mem_bytes: u32,
}

impl PackedGatherKernel {
    /// The row-staged launch for a non-batched gather whose grid fits one
    /// launch; larger gathers use the grid-stride lane kernel.
    fn staged_launch(
        &self,
        layout: &dequantize_packed_gather::Layout,
        width: i32,
        bytes: i32,
    ) -> Option<StagedLaunch> {
        if self.batch_dims != 0 {
            return None;
        }
        let block_bytes = usize::try_from(bytes).ok().filter(|&bytes| bytes > 0)?;
        let block_width = usize::try_from(width).ok().filter(|&width| width > 0)?;
        let row_blocks = layout.row_elements / block_width;
        let chunk_blocks = (ROW_CHUNK_BYTES / block_bytes).clamp(1, row_blocks.max(1));
        Some(StagedLaunch {
            selected: u32::try_from(layout.indices)
                .ok()
                .filter(|&selected| selected <= i32::MAX as u32)?,
            chunks: u32::try_from(row_blocks.div_ceil(chunk_blocks))
                .ok()
                .filter(|&chunks| chunks <= 65_535)?,
            chunk_blocks: u32::try_from(chunk_blocks).ok()?,
            shared_mem_bytes: u32::try_from(chunk_blocks * block_bytes).ok()?,
        })
    }

    fn validate_empty_rows(
        &self,
        indices: &TensorView,
        count: usize,
        rows: usize,
        device_validation: bool,
    ) -> Result<()> {
        // Even after host validation, prepare the entry for a later capture;
        // a validation-only launch still needs a warm NVRTC module.
        let function = self
            .runtime
            .nvrtc_function(ENTRY, source(), VALIDATE_ENTRY)?;
        if !device_validation {
            return Ok(());
        }
        let rows = i64::try_from(rows).map_err(|_| invalid("row count exceeds i64"))?;
        let count = u64::try_from(count).map_err(|_| invalid("index count exceeds u64"))?;
        let index_is_i64 = i32::from(indices.dtype == DataType::Int64);
        let indices = cuptr(indices.data_ptr::<u8>().cast::<c_void>());
        let capture_error = self.runtime.capture_error_ptr();
        let grid = count.div_ceil(u64::from(THREADS)).clamp(1, 65_535) as u32;
        let stream = self.runtime.stream();
        let mut args = stream.launch_builder(&function);
        args.arg(&indices)
            .arg(&count)
            .arg(&rows)
            .arg(&index_is_i64)
            .arg(&capture_error);
        // SAFETY: the contiguous index buffer covers `count` elements, and
        // the runtime owns the live latch. Packed input and output aren't read.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch DequantizePackedGather index validation", error))?;
        Ok(())
    }

    fn validate_indices_host(&self, indices: &TensorView, rows: usize) -> Result<()> {
        let mut bytes = vec![0; indices.dtype.storage_bytes(indices.numel())];
        if !bytes.is_empty() {
            // SAFETY: the contiguous device input and host destination have the
            // same validated fixed-width byte count.
            unsafe {
                self.runtime
                    .dtoh(&mut bytes, cuptr(indices.data_ptr::<u8>().cast::<c_void>()))?
            };
        }
        for lane in bytes.chunks_exact(indices.dtype.byte_size()) {
            let raw = match indices.dtype {
                DataType::Int32 => i64::from(i32::from_ne_bytes(lane.try_into().unwrap())),
                DataType::Int64 => i64::from_ne_bytes(lane.try_into().unwrap()),
                _ => unreachable!("validated indices dtype"),
            };
            let normalized = if raw < 0 {
                i128::from(raw) + rows as i128
            } else {
                i128::from(raw)
            };
            if normalized < 0 || normalized >= rows as i128 {
                return Err(invalid(format!(
                    "index {raw} is out of range for decoded axis 0 dimension {rows}"
                )));
            }
        }
        Ok(())
    }
}

impl Kernel for PackedGatherKernel {
    fn prepare_constant_inputs(
        &mut self,
        constants: &[Option<KernelConstantInput<'_>>],
        provider: &dyn ExecutionProvider,
    ) -> Result<()> {
        if self.batch_dims != 0 || self.host_table.is_some() {
            return Ok(());
        }
        let Some(Some(table)) = constants.first() else {
            return Ok(());
        };
        let device = DeviceId::cuda(self.runtime.ordinal());
        if provider.device_id() != device
            || provider.runtime_identity() != Some(Arc::as_ptr(&self.runtime) as usize)
        {
            return Err(invalid(
                "the packed table was offered by a different provider runtime or device",
            ));
        }
        self.metadata
            .validate_input(table.dtype, table.shape)
            .map_err(invalid)?;
        let expected = table.dtype.storage_bytes(table.shape.iter().product());
        if table.bytes.len() != expected {
            return Err(invalid(format!(
                "packed table has {} bytes but its {:?} {:?} shape needs {expected}",
                table.bytes.len(),
                table.dtype,
                table.shape
            )));
        }
        let mut strides = vec![1i64; table.shape.len()];
        for axis in (0..table.shape.len().saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1] * table.shape[axis + 1] as i64;
        }
        let storage = match self.runtime.alloc_mapped_host_copy(table.bytes) {
            Ok(host) => TableStorage::Host(host),
            Err(host_error) => {
                TableStorage::Device(provider.upload_sealed_constant(table.bytes, 256).map_err(
                    |device_error| {
                        invalid(format!(
                            "cannot place the {}-byte packed table in mapped host memory \
                             ({host_error}) or device memory ({device_error}); free host or \
                             device memory and reload the model",
                            table.bytes.len()
                        ))
                    },
                )?)
            }
        };
        self.host_table = Some(Arc::new(HostTable {
            table: storage,
            dtype: table.dtype,
            shape: table.shape.to_vec(),
            strides,
            device,
        }));
        Ok(())
    }

    fn shareable_constant_state(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        self.host_table
            .as_ref()
            .map(|table| Arc::clone(table) as Arc<dyn std::any::Any + Send + Sync>)
    }

    fn adopt_shareable_constant_state(
        &mut self,
        state: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        let Ok(table) = Arc::downcast::<HostTable>(state) else {
            return Ok(false);
        };
        self.metadata
            .validate_input(table.dtype, &table.shape)
            .map_err(invalid)?;
        self.host_table = Some(table);
        Ok(true)
    }

    fn constant_input_override(&self, input_idx: usize) -> Option<TensorView<'_>> {
        if input_idx != 0 {
            return None;
        }
        let table = self.host_table.as_ref()?;
        let view = |data| {
            TensorView::new(
                data,
                table.dtype,
                &table.shape,
                &table.strides,
                table.device,
            )
        };
        Some(match &table.table {
            TableStorage::Host(host) => view(DevicePtr(host.device_ptr() as *const c_void)),
            TableStorage::Device(allocation) => {
                view(allocation.ptr()).with_backing(TensorBacking::Sealed {
                    provider_context: allocation.provider_context(),
                    allocation: allocation.allocation_identity(),
                })
            }
        })
    }

    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        self.host_table
            .as_ref()
            .map(|table| {
                vec![DeviceGraphResource::new(
                    Arc::as_ptr(table) as usize,
                    Arc::clone(table),
                )]
            })
            .unwrap_or_default()
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.last_call_capture_safe.store(false, Ordering::Relaxed);
        let ([packed, indices], [output]) = (inputs, outputs) else {
            return Err(invalid(
                "expected packed data and indices inputs and one output",
            ));
        };
        let layout = dequantize_packed_gather::layout(
            &self.metadata,
            self.batch_dims,
            packed.dtype,
            packed.shape,
            indices.dtype,
            indices.shape,
            output.dtype,
            output.shape,
        )
        .map_err(invalid)?;
        if packed.device.device_type != DeviceType::Cuda
            || packed.device != indices.device
            || packed.device != output.device
        {
            return Err(invalid(
                "packed data, indices, and output must be on the same CUDA device",
            ));
        }
        if !packed.is_contiguous() || !indices.is_contiguous() || !output.is_contiguous() {
            return Err(not_implemented(
                "DequantizePackedGather requires contiguous inputs and output",
            ));
        }
        packed.validate()?;
        indices.validate()?;
        output.validate()?;
        if layout.rows == 0 && layout.indices != 0 {
            return Err(invalid(
                "indices cannot select from an empty decoded axis 0",
            ));
        }
        if layout.indices == 0 {
            self.last_call_capture_safe.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let capturing = self.runtime.is_capturing()?;
        let device_validation = capturing || self.runtime.eager_sync_deferred();
        if !device_validation {
            self.validate_indices_host(indices, layout.rows)?;
        }
        if layout.lanes == 0 {
            self.validate_empty_rows(indices, layout.indices, layout.rows, device_validation)?;
            self.last_call_capture_safe.store(true, Ordering::Relaxed);
            return Ok(());
        }

        let (width, bytes) = self.metadata.format().block();
        let width = i32::try_from(width).map_err(|_| invalid("block width exceeds i32"))?;
        let bytes = i32::try_from(bytes).map_err(|_| invalid("block byte count exceeds i32"))?;
        let rows = i64::try_from(layout.rows).map_err(|_| invalid("row count exceeds i64"))?;
        let lanes =
            u64::try_from(layout.lanes).map_err(|_| invalid("output element count exceeds u64"))?;
        let row_elements = u64::try_from(layout.row_elements)
            .map_err(|_| invalid("decoded row element count exceeds u64"))?;
        let index_is_i64 = i32::from(indices.dtype == DataType::Int64);
        let kind = decoder_kind(self.metadata.format());
        let dtype = self.metadata.dtype().to_onnx();
        let selections_per_batch = layout.selections_per_batch as u64;
        let capture_error = if device_validation {
            self.runtime.capture_error_ptr()
        } else {
            0
        };
        if capturing && let Some(table) = self.host_table.as_ref() {
            self.runtime.require_captured_address_owner(
                Arc::as_ptr(table) as usize,
                "DequantizePackedGather prepared table",
            )?;
        }
        let packed = cuptr(packed.data_ptr::<u8>().cast::<c_void>());
        let indices = cuptr(indices.data_ptr::<u8>().cast::<c_void>());
        let output = cuptr(output.data_ptr_mut::<u8>().cast::<c_void>());
        let stream = self.runtime.stream();
        if let Some(staged) = self.staged_launch(&layout, width, bytes) {
            let StagedLaunch {
                selected,
                chunks,
                chunk_blocks,
                shared_mem_bytes,
            } = staged;
            let function = self.runtime.nvrtc_function(ENTRY, source(), ROWS_ENTRY)?;
            let mut args = stream.launch_builder(&function);
            args.arg(&packed)
                .arg(&indices)
                .arg(&output)
                .arg(&row_elements)
                .arg(&rows)
                .arg(&index_is_i64)
                .arg(&width)
                .arg(&bytes)
                .arg(&kind)
                .arg(&dtype)
                .arg(&chunk_blocks)
                .arg(&capture_error);
            // SAFETY: argument order matches ROWS_ENTRY; each CTA reads whole
            // blocks of one validated row and writes only that row's lanes.
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (selected, chunks, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes,
                })
            }
            .map_err(|error| driver_err("launch DequantizePackedGather rows", error))?;
            self.last_call_capture_safe.store(true, Ordering::Relaxed);
            return if capturing {
                Ok(())
            } else {
                self.runtime.synchronize()
            };
        }
        let function = self.runtime.nvrtc_function(ENTRY, source(), ENTRY)?;
        let grid = lanes.div_ceil(u64::from(THREADS)).clamp(1, 65_535) as u32;
        let mut args = stream.launch_builder(&function);
        args.arg(&packed)
            .arg(&indices)
            .arg(&output)
            .arg(&lanes)
            .arg(&row_elements)
            .arg(&rows)
            .arg(&selections_per_batch)
            .arg(&index_is_i64)
            .arg(&width)
            .arg(&bytes)
            .arg(&kind)
            .arg(&dtype)
            .arg(&capture_error);
        // SAFETY: argument order matches ENTRY; validated contiguous buffers
        // cover every selected packed block and output lane.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch DequantizePackedGather", error))?;
        self.last_call_capture_safe.store(true, Ordering::Relaxed);
        if capturing {
            Ok(())
        } else {
            self.runtime.synchronize()
        }
    }

    fn capture_support(&self) -> CaptureSupport {
        if self.last_call_capture_safe.load(Ordering::Relaxed) {
            CaptureSupport::Supported
        } else {
            CaptureSupport::Unsupported {
                reason: "DequantizePackedGather has not completed a capture-safe launch".into(),
            }
        }
    }
}
