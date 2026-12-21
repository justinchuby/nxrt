//! Synchronous, host-bound Apple Neural Engine graph plugin.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use nxrt_ep_api::{
    DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, Kernel, KernelMatch, Result,
    TensorMut, TensorView, tensor::host,
};
use nxrt_ir::{DataType, DeviceId, DeviceType, Graph, Node, Shape, TensorLayout};
mod lower;
mod replicas;
pub use replicas::{AneProgramCache, AneReplicas, Invocation};
mod specialize;

nxrt_ep_plugin::export_ep_factories!(|| Box::new(AneExecutionProvider));

/// The host owns the boundary tensors. Each compiled partition exclusively
/// owns its ANE program, request bindings and staging surfaces.
pub struct AneExecutionProvider;

fn error(message: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ANE: {message}"))
}

fn probe() -> Result<()> {
    engine_count().map(drop)
}

/// Physical engines reported by AppleNeuralEngine. Dispatch placement is
/// managed by macOS, so these are concurrency slots, not device ordinals.
pub fn engine_count() -> Result<std::num::NonZeroUsize> {
    let device = ane::DeviceInfo::current().map_err(|e| {
        error(format!(
            "cannot query AppleNeuralEngine.framework ({e}); check macOS private API access"
        ))
    })?;
    if !device.has_ane || device.engine_count == 0 {
        return Err(error("no Neural Engine detected; select a host EP"));
    }
    Ok(std::num::NonZeroUsize::new(device.engine_count as usize).expect("validated engine count"))
}

const HOST_ONLY: &str = "ANE graph kernels require caller-provided host tensors; use the host allocator for partition I/O";

impl ExecutionProvider for AneExecutionProvider {
    fn prepare_required_graph(&self, graph: &mut nxrt_ir::Graph) -> Result<()> {
        nxrt_ep_ops::optimize::require_current_opset(graph)
    }

    fn name(&self) -> &str {
        "ane"
    }
    // The plugin ABI describes addressability of boundary memory.
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn initialize(&mut self, _: &EpConfig) -> Result<()> {
        probe()
    }
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        _: &Node,
        _: u64,
        _: &[Shape],
        _: &[DataType],
        _: &[TensorLayout],
    ) -> KernelMatch {
        KernelMatch::unsupported("ANE requires a closed static FP16 partition")
    }
    fn get_kernel(&self, node: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn Kernel>> {
        Err(error(format!(
            "{} requires graph compilation; submit a static FP16 partition",
            node.op_type
        )))
    }
    fn admits_whole_partition(&self, g: &Graph) -> bool {
        lower::plan(g, false).is_ok() && probe().is_ok()
    }
    fn compile_claimed_partition(&self, g: &Graph) -> Result<Option<Box<dyn Kernel>>> {
        probe()?;
        let plan = lower::plan(g, true)?;
        Ok(Some(Box::new(compile(g, &plan, DataType::Float16)?)))
    }
    fn allocate(&self, _: usize, _: usize) -> Result<DeviceBuffer> {
        Err(error(HOST_ONLY))
    }
    fn deallocate(&self, _: DeviceBuffer) -> Result<()> {
        Err(error(HOST_ONLY))
    }
    fn copy(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<()> {
        Err(error(HOST_ONLY))
    }
    fn copy_async(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<Fence> {
        Err(error(HOST_ONLY))
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

impl AneExecutionProvider {
    /// Explicit FP16 compute with FP32 ports and optional singleton INT64
    /// feeds whose values are explicitly cast to FP32. Specializes a symbolic
    /// leading batch to one and validates that contract on every invocation.
    pub fn compile_fp32_with_fp16_compute(&self, g: &Graph) -> Result<Box<dyn Kernel>> {
        probe()?;
        Ok(Box::new(compile(
            g,
            &specialize::plan(g)?,
            DataType::Float32,
        )?))
    }
}

fn compile(g: &Graph, plan: &lower::Plan, dtype: DataType) -> Result<Partition> {
    let surface_dtype = if dtype == DataType::Float32 {
        ane::DataType::Float32
    } else {
        ane::DataType::Float16
    };
    let descriptor = ane::CompilationDescriptor {
        output_types: Some(vec![surface_dtype; plan.outputs.len()]),
        ..Default::default()
    };
    let program = plan.graph.compile(&plan.outputs, &[], Some(&descriptor)).map_err(|e| {
            error(format!(
                "compiling {} nodes for {} outputs failed: {e}; verify ANE access and supported shapes",
                g.num_nodes(), plan.outputs.len()
            ))
        })?;
    bind_partition(g, plan, dtype, program)
}

fn bind_partition(
    g: &Graph,
    plan: &lower::Plan,
    dtype: DataType,
    program: ane::Executable,
) -> Result<Partition> {
    let mut feeds = Vec::new();
    for &tensor in program.feed_tensors() {
        let &(index, ref fourier) = plan
            .inputs
            .get(&tensor)
            .ok_or_else(|| error("unbound ANE input; check partition input order"))?;
        let buf = program
            .input(tensor)
            .and_then(|s| Ok(s.allocate()?))
            .map_err(|e| error(format!("input {index} IOSurface {:?}: {e}", tensor.shape())))?;
        feeds.push(Feed {
            fourier: fourier.clone(),
            tensor,
            dtype: g.value(g.inputs()[index]).dtype(),
            index,
            shape: if dtype == DataType::Float32 {
                specialize::dims(g, g.inputs()[index])?
            } else {
                tensor.shape().to_vec()
            },
            buffer: buf,
            resident: None,
        });
    }
    let outputs = plan
        .outputs
        .iter()
        .map(|&t| {
            program
                .output(t)
                .and_then(|s| Ok(s.allocate()?))
                .map_err(|e| error(format!("output IOSurface {:?}: {e}", t.shape())))
        })
        .collect::<Result<_>>()?;
    Ok(Partition {
        dtype,
        program,
        feeds,
        outputs,
        arity: g.inputs().len(),
    })
}

struct Feed {
    tensor: ane::Tensor,
    fourier: Option<specialize::Fourier>,
    dtype: DataType,
    shape: Vec<usize>,
    index: usize,
    buffer: ane::TensorData,
    // Only trusted session constants can persist across executions.
    resident: Option<std::cell::Cell<bool>>,
}

struct Partition {
    dtype: DataType,
    program: ane::Executable,
    feeds: Vec<Feed>,
    outputs: Vec<ane::TensorData>,
    arity: usize,
}
impl Kernel for Partition {
    fn set_constant_inputs(&mut self, flags: &[bool]) {
        for feed in &mut self.feeds {
            feed.resident = flags
                .get(feed.index)
                .copied()
                .unwrap_or(false)
                .then(std::cell::Cell::default);
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.stage(inputs, outputs, None)?.run()?;
        self.read(outputs)
    }
}
struct Dispatch<'a> {
    program: &'a ane::Executable,
    feeds: Vec<&'a ane::TensorData>,
    outputs: &'a [ane::TensorData],
}
impl Dispatch<'_> {
    fn submit(&self) -> Result<ane::Submission> {
        let bindings: Vec<_> = self.outputs.iter().collect();
        self.program
            .run_async(&self.feeds, Some(&bindings), None)
            .map_err(|e| error(format!("submitting ANE partition: {e}")))
    }
    fn run(&self) -> Result<()> {
        let bindings: Vec<_> = self.outputs.iter().collect();
        self.program
            .run(&self.feeds, Some(&bindings), None)
            .map_err(|e| error(format!("executing partition: {e}")))?;
        Ok(())
    }
}
impl Partition {
    fn stage<'a>(
        &'a self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        shared: Option<(&[TensorView], &'a [Feed])>,
    ) -> Result<Dispatch<'a>> {
        if inputs.len() != self.arity || outputs.len() != self.outputs.len() {
            return Err(error(format!(
                "expected {} inputs and {} outputs, got {} and {}",
                self.arity,
                self.outputs.len(),
                inputs.len(),
                outputs.len()
            )));
        }
        for (out, buffer) in outputs.iter().zip(&self.outputs) {
            if out.is_absent() || out.dtype != self.dtype || out.shape != buffer.shape() {
                return Err(error(format!(
                    "expected {:?} output {:?}, got {:?} {:?}",
                    self.dtype,
                    buffer.shape(),
                    out.dtype,
                    out.shape
                )));
            }
            host::validate_host_output("ANE", out)?;
        }
        let mut feeds = Vec::with_capacity(self.feeds.len());
        for feed in &self.feeds {
            let i = feed.index;
            let buf = &feed.buffer;
            let v = &inputs[i];
            if v.is_absent() || v.dtype != feed.dtype || v.shape != feed.shape {
                return Err(error(format!(
                    "expected {:?} input {i} {:?}, got {:?} {:?}",
                    feed.dtype, feed.shape, v.dtype, v.shape
                )));
            }
            // Share the first lane's staged surface only within this wave.
            // The next invocation can reuse the host address for different data.
            if let Some((views, first)) = shared
                && v.device.is_host_accessible()
                && v.device == views[i].device
                && v.data.0 == views[i].data.0
                && v.byte_offset == views[i].byte_offset
                && v.strides == views[i].strides
                && v.is_contiguous()
                && let Some(src) = first
                    .iter()
                    .find(|f| f.tensor == feed.tensor && f.buffer.spec() == buf.spec())
            {
                v.validate()?;
                feeds.push(&src.buffer);
                continue;
            }
            feeds.push(buf);
            if feed.resident.as_ref().is_some_and(std::cell::Cell::get) {
                continue;
            }
            let dense;
            let bytes = if v.device.is_host_accessible() && v.is_contiguous() {
                v.validate()?;
                // SAFETY: the caller owns this readable host view through execute.
                // Validation and the admitted shape bound its dense byte span.
                unsafe { std::slice::from_raw_parts(v.data_ptr::<u8>(), v.byte_size()) }
            } else {
                dense = host::to_dense_bytes(v)?;
                &dense
            };
            let converted;
            let bytes = if feed.dtype == DataType::Int64 {
                let value = i64::from_ne_bytes(
                    bytes
                        .try_into()
                        .map_err(|_| error(format!("input {i} requires a single INT64 value")))?,
                );
                converted = (value as f32).to_ne_bytes();
                &converted[..]
            } else {
                bytes
            };
            if let Some(fourier) = &feed.fourier {
                let x =
                    f32::from_ne_bytes(bytes.try_into().map_err(|_| {
                        error(format!("input {i} requires one Fourier coordinate"))
                    })?);
                let mut dst = buf
                    .as_f32_slice_mut()
                    .map_err(|e| error(format!("mapping Fourier input {i}: {e}")))?;
                fourier.write(x, &mut dst);
            } else {
                buf.write_bytes(bytes)
                    .map_err(|e| error(format!("writing input {i} to IOSurface: {e}")))?;
            }
            if let Some(loaded) = &feed.resident {
                loaded.set(true);
            }
        }
        Ok(Dispatch {
            program: &self.program,
            feeds,
            outputs: &self.outputs,
        })
    }
    fn read(&self, outputs: &mut [TensorMut]) -> Result<()> {
        for (out, buffer) in outputs.iter_mut().zip(&self.outputs) {
            if self.dtype == DataType::Float32 && buffer.spec().is_contiguous() {
                let data = buffer.as_f32_slice().map_err(error)?;
                host::write_dense_bytes(out, bytemuck::cast_slice(&data[..]))?;
                continue;
            }
            let bytes = buffer
                .read_bytes()
                .map_err(|e| error(format!("reading output IOSurface: {e}")))?;
            host::write_dense_bytes(out, &bytes)?;
        }
        Ok(())
    }
}
pub mod prefill;

/// Native normalizes the standard domain before passing us a graph.
///
/// # Safety
/// The caller provides a writable extension table and error buffer per the V1 ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_query_extensions_v1(
    out: *mut nxrt_ep_api::abi::extensions::NxrtEpExtensionsV1,
    error_buf: *mut std::ffi::c_char,
    error_capacity: usize,
) -> i32 {
    use nxrt_ep_api::abi::extensions::{
        CAP_REQUIRES_ONNX_29, NxrtEpExtensionsV1, respond_extensions_v1,
    };
    let table = NxrtEpExtensionsV1 {
        capabilities: CAP_REQUIRES_ONNX_29,
        ..Default::default()
    };
    // SAFETY: the caller supplies both buffers under the negotiated V1 contract.
    unsafe { respond_extensions_v1(out, error_buf, error_capacity, table) }
}
