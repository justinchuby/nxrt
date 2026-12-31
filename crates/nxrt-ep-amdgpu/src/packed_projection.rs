use std::ffi::c_void;
use std::sync::Arc;

use nxrt_ep_api::{
    EpError, Kernel, Result, TensorMetadata, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel},
};
use nxrt_ir::{
    DataType, DeviceId, Graph, Node, Shape, TensorLayout, checked_numel,
    dequantize_packed::Format,
    gguf_functions::{self, VerifiedGgufOp},
};

use crate::hip::{GraphApi, HipKernel, InvocationGraph, overlaps, ptr_arg};

const TILE_LANES: u32 = 32;
const THREADS: u32 = 256;
const ROW_TILE: usize = 4;
// Keep the initial route near the measured large prefill regime. The work per
// tile must amortize four accumulators without selecting it for short prompts.
const TILED_MIN_ROWS: usize = 512;
const RETAINED_Q5_TILED_ROWS: usize = 128;
const Q5_TILED_MIN_WIDTH: usize = 4096;
const Q5_TILED_MIN_DEPTH: usize = 512;
const Q6_TILED_WIDTH: std::ops::RangeInclusive<usize> = 768..=1024;
const Q6_TILED_MIN_DEPTH: usize = 4096;

pub(crate) const Q5_SOURCE: &str = concat!(
    "#define NXRT_PACKED_Q5_0\n",
    include_str!("packed_block32.hip"),
    include_str!("packed_k_block.hip"),
    include_str!("packed_projection.hip"),
    "\0"
);

pub(crate) const Q5_FOUR_ROWS_SOURCE: &str = concat!(
    include_str!("packed_block32.hip"),
    include_str!("packed_projection_four_rows.hip"),
    "\0"
);
pub(crate) const Q6_FOUR_ROWS_SOURCE: &str = concat!(
    "#define NXRT_PACKED_Q6_K\n",
    include_str!("packed_block32.hip"),
    include_str!("packed_k_block.hip"),
    include_str!("packed_projection_four_rows.hip"),
    "\0"
);

macro_rules! retained_source {
    ($encoding:literal) => {
        concat!(
            "#define NXRT_PACKED_RETAINED\n",
            $encoding,
            include_str!("packed_block32.hip"),
            include_str!("packed_k_block.hip"),
            include_str!("packed_projection.hip"),
            include_str!("packed_projection_four_rows.hip"),
            "\0"
        )
    };
}
pub(crate) const Q5_RETAINED_SOURCE: &str = retained_source!("#define NXRT_PACKED_Q5_0\n");
pub(crate) const Q6_RETAINED_SOURCE: &str = retained_source!("#define NXRT_PACKED_Q6_K\n");

#[derive(Clone, Copy)]
pub(crate) enum Encoding {
    Q8,
    Q5,
    Q4K,
    Q6K,
}

impl Encoding {
    fn from_format(format: Format) -> Option<Self> {
        Some(match format {
            Format::Q8_0 => Self::Q8,
            Format::Q5_0 => Self::Q5,
            Format::Q4K => Self::Q4K,
            Format::Q6K => Self::Q6K,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Geometry {
    pub(crate) encoding: Encoding,
    width: usize,
    depth: usize,
    packed_bytes: usize,
}

struct Launch {
    elements: usize,
    blocks: u32,
    four_row_blocks: Option<u32>,
}

impl Geometry {
    pub(crate) fn from_q8(layout: crate::recurrent_region::corridor::Q8Layout) -> Self {
        Self {
            encoding: Encoding::Q8,
            width: layout.width,
            depth: layout.depth,
            packed_bytes: layout.bytes,
        }
    }

    pub(crate) fn from_spec(node: &Node, opset: u64, spec: Option<VerifiedGgufOp>) -> Result<Self> {
        let Some(VerifiedGgufOp::PackedMulMat(spec)) = spec else {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU node '{}' requires a verified portable pkg.gguf MulMat function; use the canonical GGUF lowering",
                node.name
            )));
        };
        let Some(encoding) = Encoding::from_format(spec.format).filter(|_| {
            opset == gguf_functions::VERSION as u64
                && spec.activation_dtype == DataType::Float32
                && spec.output_dtype == DataType::Float32
                && matches!(node.inputs(), [Some(_), Some(_)])
                && matches!(node.outputs(), [Some(_)])
        }) else {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU GGUF node '{}' at opset {opset} has {:?} weights and {:?} -> {:?} compute; bind canonical Q8_0, Q5_0, Q4_K or Q6_K packed weights with FP32 input/output",
                node.name, spec.format, spec.activation_dtype, spec.output_dtype
            )));
        };
        let width = usize::try_from(spec.width).unwrap_or(0);
        let depth = usize::try_from(spec.depth).unwrap_or(0);
        let (elements, bytes) = spec.format.block();
        let packed_bytes = (width > 0 && depth > 0 && depth.is_multiple_of(elements))
            .then(|| (depth / elements).checked_mul(width)?.checked_mul(bytes))
            .flatten()
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| EpError::KernelFailed(format!(
                "AMD GPU {} weight geometry [{}, {}] is unrepresentable; use positive [N,K] with complete blocks and an addressable packed size",
                spec.format.name(), spec.width, spec.depth,
            )))?;
        Ok(Self {
            encoding,
            width,
            depth,
            packed_bytes,
        })
    }

    pub(crate) fn check_inputs(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        if dtypes != [DataType::Float32, DataType::Uint8] {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU packed projection requires FP32 activation and UINT8 packed weights, got {dtypes:?}; use the canonical GGUF lowering"
            )));
        }
        let ([x, w], [x_layout, w_layout]) = (shapes, layouts) else {
            return Err(EpError::KernelFailed(
                "AMD GPU packed projection needs shape and layout metadata for both inputs".into(),
            ));
        };
        if x.last().and_then(|dim| dim.as_static()) != Some(self.depth)
            || !matches!(w.as_slice(), [bytes] if bytes.as_static() == Some(self.packed_bytes))
        {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU packed projection expects activation depth {} and packed weight shape [{}], got {x:?} and {w:?}; preserve the original GGUF block bytes",
                self.depth, self.packed_bytes
            )));
        }
        let concrete_x = nxrt_ir::as_static_shape(x);
        let x_contiguous = x_layout.strides.is_none()
            || concrete_x
                .as_ref()
                .is_some_and(|shape| x_layout.is_contiguous(shape));
        if !x_contiguous || !w_layout.is_contiguous(&[self.packed_bytes]) {
            return Err(EpError::KernelFailed(
                "AMD GPU packed projection requires contiguous device tensors; materialize strided operands before binding".into(),
            ));
        }
        if let Some(x) = concrete_x {
            self.validate_geometry(&x, &[self.packed_bytes])?;
        }
        Ok(())
    }

    fn supports_four_row_weights(&self) -> bool {
        match self.encoding {
            Encoding::Q5 => self.width >= Q5_TILED_MIN_WIDTH && self.depth >= Q5_TILED_MIN_DEPTH,
            // Q6_K reuse was qualified for deep, narrow projections, not the
            // wide Q5_0 regime or arbitrary Q6_K shapes.
            Encoding::Q6K => {
                Q6_TILED_WIDTH.contains(&self.width) && self.depth >= Q6_TILED_MIN_DEPTH
            }
            Encoding::Q8 | Encoding::Q4K => false,
        }
    }

    fn validate_geometry(&self, x: &[usize], w: &[usize]) -> Result<Launch> {
        self.validate_geometry_for(x, w, false)
    }

    fn validate_geometry_for(&self, x: &[usize], w: &[usize], retained: bool) -> Result<Launch> {
        if x.last() != Some(&self.depth) || w != [self.packed_bytes] {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU packed projection expects activation depth {} and packed weight shape [{}], got {x:?} and {w:?}; bind the canonical dense input views",
                self.depth, self.packed_bytes
            )));
        }
        let rows = checked_numel(&x[..x.len() - 1]);
        let (rows, outputs) = rows
            .and_then(|rows| rows.checked_mul(self.width).map(|outputs| (rows, outputs)))
            .filter(|&(_, count)| count <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(|| EpError::KernelFailed(format!(
                "AMD GPU packed projection output with activation {x:?} and width {} is too large; split the activation batch",
                self.width
            )))?;
        let blocks = u32::try_from(outputs.div_ceil((THREADS / TILE_LANES) as usize))
            .ok()
            // HIP requires gridDim.x * blockDim.x < 2^32.
            .filter(|&blocks| blocks.checked_mul(THREADS).is_some())
            .ok_or_else(|| EpError::KernelFailed(format!(
                "AMD GPU packed projection needs too many blocks for {outputs} outputs; split the activation batch"
            )))?;
        // The extra measured chunk applies only to a private Q5 retained node;
        // smaller tails and the ordinary packed launch keep their existing grid.
        let measured_chunk =
            retained && matches!(self.encoding, Encoding::Q5) && rows == RETAINED_Q5_TILED_ROWS;
        let four_row_blocks = (self.supports_four_row_weights()
            && (rows >= TILED_MIN_ROWS || measured_chunk)
            && rows.is_multiple_of(ROW_TILE))
        .then(|| blocks.div_ceil(ROW_TILE as u32));
        Ok(Launch {
            elements: outputs,
            blocks,
            four_row_blocks,
        })
    }
}

pub(crate) struct Projection {
    geometry: Geometry,
    module: Arc<HipKernel>,
    four_rows: Option<Arc<HipKernel>>,
    retained_tiles: bool,
    device: DeviceId,
    graph_api: Option<GraphApi>,
    terminal: Option<TerminalSource>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TerminalSource {
    FlashContext,
    SealedGather,
}

fn unavailable(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD retained packed projection: {reason}"))
}

pub(crate) fn replay_family(node: &Node) -> bool {
    matches!(gguf_functions::parse_verified(node), Some(VerifiedGgufOp::PackedMulMat(spec))
        if Encoding::from_format(spec.format).is_some())
}

pub(crate) fn replay_q5_family(node: &Node) -> bool {
    matches!(gguf_functions::parse_verified(node), Some(VerifiedGgufOp::PackedMulMat(spec))
        if spec.format == Format::Q5_0)
}

pub(crate) fn is_retained_private_q8_projection(graph: &Graph, node: &Node) -> bool {
    let [Some(output)] = node.outputs() else {
        return false;
    };
    // Exclude the public-result path before checking geometry: that path
    // consults its source producer and would recurse through Flash.
    !graph.outputs().contains(output)
        && matches!(
            replay_geometry(graph, node, graph.effective_opset(node).unwrap_or(0)),
            Ok((
                Geometry {
                    encoding: Encoding::Q8,
                    ..
                },
                None
            ))
        )
}

pub(crate) fn replay_geometry(
    graph: &Graph,
    node: &Node,
    opset: u64,
) -> Result<(Geometry, Option<TerminalSource>)> {
    let geometry = Geometry::from_spec(node, opset, gguf_functions::parse_verified(node))?;
    let ([Some(x), Some(weight)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return Err(unavailable("bind activation, immutable weight and output"));
    };
    if node.has_runtime_artifact()
        || graph.value(*x).producer().is_none()
        || graph.inputs().contains(x)
        || graph.outputs().contains(x)
        || graph.inputs().contains(weight)
        || graph.value(*weight).producer().is_some()
        || graph.initializer(*weight).is_none()
    {
        return Err(unavailable(
            "bind internal activation scratch with immutable Compile-owned packed weight",
        ));
    }
    let terminal = if graph.outputs().contains(y) {
        let producer = graph.node(
            graph
                .value(*x)
                .producer()
                .expect("checked activation producer"),
        );
        let opset = graph.effective_opset(producer).unwrap_or(0);
        if !graph.uses(*y).is_empty() {
            return Err(unavailable(
                "bind an unconsumed public result for a terminal retained packed projection",
            ));
        }
        match geometry.encoding {
            Encoding::Q5
                if crate::cache_attention::mask_binding(producer)
                    == Some(crate::attention::MaskBinding::Converted) =>
            {
                crate::cache_attention::check_node(graph, producer, opset)?;
                if crate::cache_attention::retained_context_width(graph, producer)?
                    != Some(geometry.depth)
                {
                    return Err(unavailable(
                        "bind the verified internal Flash context at the compiled projection depth",
                    ));
                }
                Some(TerminalSource::FlashContext)
            }
            Encoding::Q8 if crate::gather::matches(producer) => {
                let (_, width) = crate::gather::replay_spec(graph, producer, opset)?;
                if producer.outputs() != [Some(*x)] || width != geometry.depth {
                    return Err(unavailable(
                        "bind the exact private result of a sealed Gather at the compiled projection depth",
                    ));
                }
                Some(TerminalSource::SealedGather)
            }
            _ => {
                return Err(unavailable(
                    "a retained public packed projection requires a proved Flash context for Q5_0 or a sealed Gather result for Q8_0",
                ));
            }
        }
    } else {
        None
    };
    let [x, weight, y] = [x, weight, y].map(|id| graph.value(*id));
    geometry.check_inputs(
        &[x.shape().to_vec(), weight.shape().to_vec()],
        &[x.dtype(), weight.dtype()],
        &[x.layout.clone(), weight.layout.clone()],
    )?;
    let dense_y = y.layout.strides.is_none()
        || nxrt_ir::as_static_shape(y.shape()).is_some_and(|shape| y.layout.is_contiguous(&shape));
    if y.dtype() != DataType::Float32
        || !dense_y
        || !matches!(y.shape().split_last(), Some((last, leading))
            if last.as_static() == Some(geometry.width) && leading == &x.shape()[..x.shape().len() - 1])
    {
        return Err(unavailable(format!(
            "bind a dense FP32 output preserving the activation's leading axes with width {}",
            geometry.width
        )));
    }
    Ok((geometry, terminal))
}

impl Projection {
    pub(crate) fn new(
        geometry: Geometry,
        module: Arc<HipKernel>,
        device: DeviceId,
        shapes: &[Vec<usize>],
        load_four_rows: impl FnOnce() -> Option<Arc<HipKernel>>,
    ) -> Result<Self> {
        let [x, w] = shapes else {
            return Err(EpError::KernelFailed(
                "AMD GPU packed projection needs activation and packed weight shapes".into(),
            ));
        };
        let launch = geometry.validate_geometry(x, w)?;
        // The plugin uses zero for unresolved leading dimensions at compile time.
        // Actual rows are checked again against the fast path at execution.
        let four_rows = if launch.four_row_blocks.is_some()
            || (launch.elements == 0 && geometry.supports_four_row_weights())
        {
            load_four_rows()
        } else {
            None
        };
        Ok(Self {
            geometry,
            module,
            four_rows,
            retained_tiles: false,
            device,
            graph_api: None,
            terminal: None,
        })
    }

    pub(crate) fn retained(
        geometry: Geometry,
        module: Arc<HipKernel>,
        device: DeviceId,
        terminal: Option<TerminalSource>,
        load_retained_tiles: impl FnOnce() -> Option<Arc<HipKernel>>,
    ) -> Result<Self> {
        let tiled = if terminal.is_none() && geometry.supports_four_row_weights() {
            load_retained_tiles()
        } else {
            None
        };
        let retained_tiles = tiled.is_some();
        let module = tiled.unwrap_or(module);
        Ok(Self {
            geometry,
            graph_api: Some(module.graph_api()?),
            module,
            four_rows: None,
            retained_tiles,
            device,
            terminal,
        })
    }

    pub(crate) fn retained_widths(&self) -> Option<(usize, usize)> {
        (self.terminal.is_none() && self.graph_api.is_some() && self.module.replay_supported())
            .then_some((self.geometry.depth, self.geometry.width))
    }

    pub(crate) fn retained_terminal(&self) -> Option<(TerminalSource, usize)> {
        if self.graph_api.is_none() || !self.module.replay_supported() {
            return None;
        }
        Some((self.terminal?, self.geometry.depth))
    }
}

impl Kernel for Projection {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.graph_api.is_some()
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if self.graph_api.is_none() {
            return Ok(None);
        }
        let [x, weight] = inputs else {
            return Err(unavailable("bind activation and weight metadata"));
        };
        if !x.present
            || !weight.present
            || x.dtype != DataType::Float32
            || weight.dtype != DataType::Uint8
        {
            return Err(unavailable(
                "bind present FP32 activation and UINT8 packed weight metadata",
            ));
        }
        if self
            .geometry
            .validate_geometry(x.shape, weight.shape)?
            .elements
            == 0
        {
            return Err(unavailable("bind at least one logical activation row"));
        }
        let mut shape = x.shape[..x.shape.len() - 1].to_vec();
        shape.push(self.geometry.width);
        Ok(Some(vec![shape]))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        self.graph_api.map(|_| self as &dyn DeviceRecordingKernel)
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        if self.graph_api.is_some() {
            return Err(unavailable(
                "use retained Native replay; direct execution is disabled",
            ));
        }
        self.execute_bound(inputs, outputs, None)
    }
}

impl DeviceRecordingKernel for Projection {
    fn begin_recording(&self, stream: std::num::NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        let api = self
            .graph_api
            .ok_or_else(|| unavailable("ordinary projection cannot begin retained recording"))?;
        InvocationGraph::for_partition(&self.module, api, stream)
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        let recording = InvocationGraph::from_recording(recording)?;
        if self.graph_api.is_none() || !recording.is_retained() {
            return Err(unavailable(
                "use a certified retained recording with its compiled immutable weight",
            ));
        }
        self.execute_bound(inputs, outputs, Some(recording))
    }
}

impl Projection {
    fn execute_bound(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        recording: Option<&mut InvocationGraph>,
    ) -> Result<()> {
        let ([x, w], [y]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "AMD GPU packed projection needs two inputs and one output; bind all tensor ports"
                    .into(),
            ));
        };
        let launch = self.geometry.validate_geometry_for(
            x.shape,
            w.shape,
            recording.is_some() && self.retained_tiles,
        )?;
        let x_leading = &x.shape[..x.shape.len() - 1];
        if y.shape.split_last() != Some((&self.geometry.width, x_leading)) {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU packed projection output shape {:?} does not match activation leading axes {x_leading:?} and width {}; bind the inferred dense output",
                y.shape, self.geometry.width
            )));
        }
        x.validate()?;
        w.validate()?;
        y.validate()?;
        if x.device != self.device
            || w.device != self.device
            || y.device != self.device
            || x.dtype != DataType::Float32
            || w.dtype != DataType::Uint8
            || y.dtype != DataType::Float32
            || !x.is_contiguous()
            || !w.is_contiguous()
            || !y.is_contiguous()
            || y.is_absent()
            || (launch.elements != 0 && (x.is_absent() || w.is_absent()))
        {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU packed projection requires contiguous FP32/UINT8 inputs and FP32 output on {:?}; received {:?}/{:?} -> {:?}, on {:?}/{:?} -> {:?}",
                self.device, x.dtype, w.dtype, y.dtype, x.device, w.device, y.device
            )));
        }
        if launch.elements == 0 {
            if recording.is_some() {
                return Err(unavailable("bind at least one logical activation row"));
            }
            return Ok(());
        }
        let mut x_ptr = x.data_ptr::<c_void>();
        let mut w_ptr = w.data_ptr::<c_void>();
        let mut y_ptr = y.data_ptr_mut::<c_void>();
        for (src_ptr, bytes) in [(x_ptr, x.byte_size()), (w_ptr, w.byte_size())] {
            if overlaps(src_ptr.addr(), bytes, y_ptr.addr(), y.byte_size()) {
                return Err(EpError::KernelFailed(
                    "AMD GPU packed projection output overlaps an input; bind disjoint device storage".into(),
                ));
            }
            if recording.is_some()
                && (overlaps(x_ptr.addr(), x.byte_size(), w_ptr.addr(), w.byte_size())
                    || [x_ptr.addr(), y_ptr.addr()]
                        .into_iter()
                        .any(|address| !address.is_multiple_of(align_of::<f32>())))
            {
                return Err(unavailable(
                    "bind disjoint activation and packed weight with aligned FP32 activation and output",
                ));
            }
        }
        let (mut depth, mut width, mut count) = (
            self.geometry.depth as u64,
            self.geometry.width as u64,
            launch.elements as u64,
        );
        let mut args = [
            ptr_arg(&mut x_ptr),
            ptr_arg(&mut w_ptr),
            ptr_arg(&mut y_ptr),
            ptr_arg(&mut depth),
            ptr_arg(&mut width),
            ptr_arg(&mut count),
        ];
        if let Some(recording) = recording {
            if self.retained_tiles {
                let mut use_tiles = u32::from(launch.four_row_blocks.is_some());
                let mut args = [
                    args[0],
                    args[1],
                    args[2],
                    args[3],
                    args[4],
                    args[5],
                    ptr_arg(&mut use_tiles),
                ];
                // SAFETY: Both launch geometries use this same retained HIP
                // function and ABI. The slot pins the checked buffers.
                return unsafe {
                    self.module.record_graph_node(
                        recording,
                        "retained tiled-capable packed projection",
                        launch.four_row_blocks.unwrap_or(launch.blocks),
                        THREADS,
                        &mut args,
                    )
                };
            }
            // SAFETY: The retained slot pins these checked operands, compiled
            // weights and the same stock function through completion.
            return unsafe {
                self.module.record_graph_node(
                    recording,
                    "retained packed projection",
                    launch.blocks,
                    THREADS,
                    &mut args,
                )
            };
        }
        let (kernel, blocks) = self
            .four_rows
            .as_ref()
            .zip(launch.four_row_blocks)
            .unwrap_or((&self.module, launch.blocks));
        // SAFETY: Both kernels use the same ABI and borrow the validated
        // Device buffers through launch completion.
        unsafe { kernel.launch(blocks, THREADS, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_projection_requires_verified_projection_and_exact_dense_geometry() {
        for (format, depth, packed_bytes) in [
            (Format::Q5_0, 32, 64 * 22),
            (Format::Q8_0, 32, 64 * 34),
            (Format::Q4K, 512, 64 * 2 * 144),
            (Format::Q6K, 512, 64 * 2 * 210),
        ] {
            check_retained_projection(format, depth, packed_bytes);
        }
    }

    fn check_retained_projection(format: Format, depth: usize, packed_bytes: usize) {
        use nxrt_ir::{Dim, NodeId, WeightRef};
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        graph.set_opset_import(gguf_functions::DOMAIN, 1);
        let seq = Dim::Symbolic(graph.intern_symbol("seq"));
        let activation = vec![1.into(), seq, depth.into()];
        let host = graph.create_value(DataType::Float32, activation.clone());
        let x = graph.create_value(DataType::Float32, activation);
        let w = graph.create_value(DataType::Uint8, vec![packed_bytes.into()]);
        graph.set_initializer(
            w,
            WeightRef::Unresolved {
                dtype: DataType::Uint8,
                dims: vec![packed_bytes],
            },
        );
        let y = graph.create_value(DataType::Float32, vec![1.into(), seq, 64.into()]);
        graph.set_inputs(vec![host]);
        graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(host)], vec![x]));
        let fun = gguf_functions::packed_mul_mat(format, 64, depth as i64).unwrap();
        let mut call = Node::new(NodeId(0), &fun.name, vec![Some(x), Some(w)], vec![y]);
        call.set_domain(&fun.domain);
        call.overload = fun.overload.clone();
        let id = graph.insert_node(call);
        assert!(replay_geometry(&graph, graph.node(id), 1).is_err());
        let tag = gguf_functions::verify_tag(&fun).and_then(std::num::NonZeroU8::new);
        graph.node_mut(id).set_verified_function_specialization(tag);
        let (geometry, terminal) = replay_geometry(&graph, graph.node(id), 1).unwrap();
        assert_eq!((geometry.depth, geometry.width), (depth, 64));
        assert!(terminal.is_none());
        let mut mutable_weight = graph.clone();
        mutable_weight.add_input(w);
        assert!(replay_geometry(&mutable_weight, mutable_weight.node(id), 1).is_err());
        let mut foreign_weight = graph.clone();
        foreign_weight.remove_initializer(w).unwrap();
        assert!(replay_geometry(&foreign_weight, foreign_weight.node(id), 1).is_err());
        let mut invalid_span = graph.clone();
        invalid_span
            .value_mut(w)
            .set_dim(0, (packed_bytes - 1).into());
        assert!(replay_geometry(&invalid_span, invalid_span.node(id), 1).is_err());
        for visible in [x, y] {
            let mut escapes = graph.clone();
            escapes.set_outputs(vec![visible]);
            assert!(replay_geometry(&escapes, escapes.node(id), 1).is_err());
        }
        let unknown = graph.intern_symbol("unproved_width");
        graph.value_mut(y).set_dim(2, Dim::Symbolic(unknown));
        assert!(replay_geometry(&graph, graph.node(id), 1).is_err());
    }

    #[test]
    fn retained_projection_does_not_claim_unsupported_q2_k_calls() {
        use nxrt_ir::{NodeId, ValueId, dequantize_packed::Format};

        let fun = gguf_functions::packed_mul_mat(Format::Q2K, 64, 256).unwrap();
        let mut call = Node::new(
            NodeId(0),
            &fun.name,
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        call.set_domain(&fun.domain);
        call.overload = fun.overload.clone();
        let tag = gguf_functions::verify_tag(&fun).and_then(std::num::NonZeroU8::new);
        call.set_verified_function_specialization(tag);
        assert!(gguf_functions::parse_verified(&call).is_some());
        assert!(!replay_family(&call));
    }

    fn packed_geometry(format: Format, width: usize, depth: usize) -> Geometry {
        let (block_width, block_bytes) = format.block();
        Geometry {
            encoding: Encoding::from_format(format).unwrap(),
            width,
            depth,
            packed_bytes: width * (depth / block_width) * block_bytes,
        }
    }

    #[test]
    fn per_row_projection_keeps_partial_final_block() {
        let geometry = packed_geometry(Format::Q5_0, 65, 96);
        let launch = geometry
            .validate_geometry(&[3, 96], &[geometry.packed_bytes])
            .unwrap();
        assert_eq!((launch.elements, launch.blocks), (195, 25));
        assert!(launch.four_row_blocks.is_none());
    }

    #[test]
    fn four_row_grid_requires_large_q5_weights_and_complete_row_tiles() {
        let geometry = packed_geometry(Format::Q5_0, 4097, 512);
        for rows in [0, 1, 508, 511, 513, 515] {
            let launch = geometry
                .validate_geometry(&[rows, 512], &[geometry.packed_bytes])
                .unwrap();
            assert!(launch.four_row_blocks.is_none(), "rows={rows}");
        }

        for activation in [vec![2, 256, 512], vec![516, 512]] {
            let launch = geometry
                .validate_geometry(&activation, &[geometry.packed_bytes])
                .unwrap();
            assert_eq!(
                launch.four_row_blocks,
                Some(launch.elements.div_ceil(32) as u32)
            );
        }
        for other in [
            packed_geometry(Format::Q5_0, 4095, 512),
            packed_geometry(Format::Q5_0, 4097, 480),
            Geometry {
                encoding: Encoding::Q8,
                packed_bytes: 4097 * 16 * 34,
                ..geometry
            },
        ] {
            let launch = other
                .validate_geometry(&[512, other.depth], &[other.packed_bytes])
                .unwrap();
            assert!(launch.four_row_blocks.is_none());
        }
    }

    #[test]
    fn four_row_q6_grid_requires_deep_narrow_weights_and_complete_row_tiles() {
        for (format, rows, width, depth, admitted) in [
            (Format::Q6K, 508, 895, 4864, false),
            (Format::Q6K, 512, 895, 4864, true),
            (Format::Q6K, 513, 895, 4864, false),
            (Format::Q6K, 516, 895, 4864, true),
            (Format::Q6K, 512, 767, 4096, false),
            (Format::Q6K, 512, 768, 4096, true),
            (Format::Q6K, 512, 1024, 4096, true),
            (Format::Q6K, 512, 1025, 4096, false),
            (Format::Q6K, 512, 895, 3840, false),
            (Format::Q4K, 512, 895, 4864, false),
        ] {
            let geometry = packed_geometry(format, width, depth);
            let launch = geometry
                .validate_geometry(&[rows, depth], &[geometry.packed_bytes])
                .unwrap();
            let expected = admitted.then_some((rows * width).div_ceil(32) as u32);
            assert_eq!(
                launch.four_row_blocks, expected,
                "{format:?} {rows} {width} {depth}"
            );
        }
    }

    #[test]
    fn retained_q5_tiles_only_the_extra_complete_128_row_chunk() {
        for (format, width, depth, admitted) in [
            (Format::Q5_0, 4864, 896, true),
            (Format::Q5_0, 4097, 512, true),
            (Format::Q5_0, 4095, 896, false),
            (Format::Q5_0, 4864, 480, false),
            (Format::Q6K, 896, 4864, false),
            (Format::Q4K, 4864, 1024, false),
        ] {
            let geometry = packed_geometry(format, width, depth);
            for rows in [1, 124, 127, 128, 129, 132, 508, 512, 513, 516] {
                let launch = geometry
                    .validate_geometry(&[1, rows, depth], &[geometry.packed_bytes])
                    .unwrap();
                let tiled = geometry
                    .validate_geometry_for(&[1, rows, depth], &[geometry.packed_bytes], true)
                    .unwrap()
                    .four_row_blocks;
                let expected = if rows == 128 && admitted {
                    Some((rows * width).div_ceil(32) as u32)
                } else {
                    launch.four_row_blocks
                };
                assert_eq!(tiled, expected, "{format:?} {width} {depth} {rows}");
                if rows == 128 {
                    assert_eq!(launch.four_row_blocks, None);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a gfx942 wave64 ROCm GPU and HIPRTC under /opt/rocm"]
    fn four_row_q5_matches_stock_and_refuses_invalid_bindings() -> Result<()> {
        four_row_matches_stock_and_refuses_invalid_bindings(
            Format::Q5_0,
            4097,
            512,
            false,
            &[512, 1, 508, 513, 516, 1],
        )
    }

    #[test]
    #[ignore = "requires a gfx942 wave64 ROCm GPU and HIPRTC under /opt/rocm"]
    fn four_row_q6_matches_stock_and_refuses_invalid_bindings() -> Result<()> {
        four_row_matches_stock_and_refuses_invalid_bindings(
            Format::Q6K,
            895,
            4864,
            false,
            &[512, 1, 508, 513, 516, 1],
        )
    }

    #[test]
    #[ignore = "requires a gfx942 wave64 ROCm GPU and HIPRTC under /opt/rocm"]
    fn retained_tiles_update_grid_and_mode_without_changing_function() -> Result<()> {
        let rows = &[512, 1, 508, 513, 516, 1];
        four_row_matches_stock_and_refuses_invalid_bindings(Format::Q5_0, 4097, 512, true, rows)?;
        four_row_matches_stock_and_refuses_invalid_bindings(Format::Q6K, 895, 4864, true, rows)
    }

    #[test]
    #[ignore = "requires a gfx942 wave64 ROCm GPU and HIPRTC under /opt/rocm"]
    fn retained_q5_128_updates_in_place_and_preserves_partial_rows() -> Result<()> {
        let rows = &[128, 127, 1, 128, 124, 128, 1, 129];
        four_row_matches_stock_and_refuses_invalid_bindings(Format::Q5_0, 4864, 896, true, rows)?;
        four_row_matches_stock_and_refuses_invalid_bindings(Format::Q5_0, 4097, 512, true, rows)
    }

    fn four_row_matches_stock_and_refuses_invalid_bindings(
        format: Format,
        width: usize,
        depth: usize,
        retained: bool,
        lengths: &[usize],
    ) -> Result<()> {
        use crate::hip::{CopyKind, HipDevice, ImmutableAllocation};
        use crate::hiprtc::HipRtc;
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, device_recording::ReplaySubmission};
        use nxrt_ir::DeviceType;
        use std::{ffi::CStr, num::NonZeroUsize, path::Path, ptr::NonNull};

        struct Output<'a>(&'a HipDevice, NonNull<c_void>);

        impl Drop for Output<'_> {
            fn drop(&mut self) {
                // SAFETY: this test is the sole owner of the synchronized allocation.
                if let Err(error) = unsafe { self.0.free(self.1.as_ptr()) } {
                    tracing::error!(%error, "AMD packed projection test output release failed");
                }
            }
        }

        let hip = HipDevice::load(Path::new("/opt/rocm/lib/libamdhip64.so"), 0)?;
        assert_eq!(hip.wave_width()?, 64);
        let rtc = HipRtc::load(Path::new("/opt/rocm/lib/libhiprtc.so"))?;
        let compile = |source, name| -> Result<_> {
            let _guard = hip.select()?;
            let code = rtc.compile_for_selected_device(source, name)?;
            Ok(Arc::new(HipKernel::load(hip.clone(), &code, name)?))
        };
        let (stock_source, tiled_source, tiled_name) = match (format, retained) {
            (Format::Q5_0, true) => (
                Q5_SOURCE,
                Q5_RETAINED_SOURCE,
                c"retained_packed_projection_q5",
            ),
            (Format::Q5_0, false) => (
                concat!(
                    "#define NXRT_PACKED_Q5_0\n",
                    include_str!("packed_block32.hip"),
                    include_str!("packed_k_block.hip"),
                    include_str!("packed_projection.hip"),
                    "\0"
                ),
                Q5_FOUR_ROWS_SOURCE,
                c"packed_projection_four_rows",
            ),
            (Format::Q6K, _) => (
                concat!(
                    "#define NXRT_PACKED_Q6_K\n",
                    include_str!("packed_block32.hip"),
                    include_str!("packed_k_block.hip"),
                    include_str!("packed_projection.hip"),
                    "\0"
                ),
                if retained {
                    Q6_RETAINED_SOURCE
                } else {
                    Q6_FOUR_ROWS_SOURCE
                },
                if retained {
                    c"retained_packed_projection_q6"
                } else {
                    c"packed_projection_four_rows_q6"
                },
            ),
            _ => panic!("missing four-row fixture for {format:?}"),
        };
        let stock = compile(
            CStr::from_bytes_with_nul(stock_source.as_bytes()).unwrap(),
            c"packed_projection",
        )?;
        let tiled = compile(
            CStr::from_bytes_with_nul(tiled_source.as_bytes()).unwrap(),
            tiled_name,
        )?;
        let geometry = packed_geometry(format, width, depth);
        let w_shape = [geometry.packed_bytes];
        let (_, block_bytes) = format.block();
        let mut packed = Vec::with_capacity(geometry.packed_bytes);
        for block in 0..geometry.packed_bytes / block_bytes {
            let scale = [0x3800_u16, 0xbc00, 0x0001, 0x8000][block % 4];
            let payload = (0..block_bytes - 2).map(|i| (block.wrapping_mul(17) + i * 19) as u8);
            if format == Format::Q5_0 {
                packed.extend(scale.to_le_bytes());
                packed.extend(payload);
            } else {
                packed.extend(payload);
                packed.extend(scale.to_le_bytes());
            }
        }
        assert_eq!(packed.len(), geometry.packed_bytes);
        let w_storage = ImmutableAllocation::upload(hip.clone(), &packed)?;
        let device = DeviceId::new(DeviceType::Rocm, 0);
        let w = || {
            TensorView::new(
                DevicePtr(w_storage.as_ptr()),
                DataType::Uint8,
                &w_shape,
                &[1],
                device,
            )
        };
        let shapes = [vec![0, depth], w_shape.to_vec()];
        let (baseline, candidate) = if retained {
            (
                Projection::retained(geometry, stock.clone(), device, None, || None)?,
                Projection::retained(geometry, stock, device, None, || Some(tiled))?,
            )
        } else {
            (
                Projection::new(geometry, stock.clone(), device, &shapes, || None)?,
                Projection::new(geometry, stock, device, &shapes, || Some(tiled))?,
            )
        };
        assert_eq!(candidate.four_rows.is_some(), !retained);
        assert_eq!(candidate.retained_tiles, retained);
        let max_rows = *lengths.iter().max().unwrap();
        let mut input = (0..max_rows * depth)
            .map(|i| ((i * 13 + i / depth * 7) % 509) as f32 / 113. - 2.)
            .collect::<Vec<_>>();
        for row in [lengths[0] - 1, max_rows - 1] {
            let offset = row * depth;
            input[offset..offset + 4].copy_from_slice(&[
                f32::INFINITY,
                f32::NAN,
                -0.0,
                f32::from_bits(1),
            ]);
        }
        let x_bytes = input
            .iter()
            .flat_map(|x| x.to_ne_bytes())
            .collect::<Vec<_>>();
        let x_storage = ImmutableAllocation::upload(hip.clone(), &x_bytes)?;
        let out = Output(&hip, hip.allocate(max_rows * width * size_of::<f32>() + 8)?);
        let stream = NonZeroUsize::new(hip.stream().addr()).unwrap();
        let [mut stock_graph, mut tiled_graph] = if retained {
            [
                Some(baseline.begin_recording(stream)?),
                Some(candidate.begin_recording(stream)?),
            ]
        } else {
            [None, None]
        };
        for (generation, &rows) in lengths.iter().enumerate() {
            let x_shape = [rows, depth];
            assert_eq!(
                geometry
                    .validate_geometry_for(&x_shape, &w_shape, retained)?
                    .four_row_blocks
                    .is_some(),
                matches!(rows, 512 | 516) || (retained && format == Format::Q5_0 && rows == 128)
            );
            let y_shape = [rows, width];
            let x_strides = [depth as i64, 1];
            let y_strides = [width as i64, 1];
            let x = || {
                TensorView::new(
                    DevicePtr(x_storage.as_ptr()),
                    DataType::Float32,
                    &x_shape,
                    &x_strides,
                    device,
                )
            };
            let size = rows * width * size_of::<f32>();
            let poison = vec![0xff_u8; size + 8];
            let fill = || {
                // SAFETY: the live Host input and Device allocation are disjoint and sized alike.
                unsafe {
                    hip.copy(
                        poison.as_ptr().cast(),
                        out.1.as_ptr(),
                        poison.len(),
                        CopyKind::HostToDevice,
                    )
                }
            };
            let read = || -> Result<Vec<u8>> {
                let mut bytes = vec![0; poison.len()];
                // SAFETY: the synchronized Device source and Host allocation cover the copy.
                unsafe {
                    hip.copy(
                        out.1.as_ptr(),
                        bytes.as_mut_ptr().cast(),
                        bytes.len(),
                        CopyKind::DeviceToHost,
                    )
                }?;
                Ok(bytes)
            };
            let execute = |kernel: &Projection,
                           graph: &mut Option<Box<dyn DeviceRecording>>,
                           x: TensorView<'_>,
                           shape: [usize; 2],
                           strides: [i64; 2]| {
                let output = TensorMut::new(
                    DevicePtrMut(out.1.as_ptr()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    device,
                );
                if let Some(graph) = graph {
                    // SAFETY: Both graphs are test-owned, use the same fixed
                    // disjoint addresses, and every launch is fenced below.
                    unsafe { kernel.record(graph.as_mut(), &[x, w()], &mut [output]) }
                } else {
                    kernel.execute(&[x, w()], &mut [output])
                }
            };
            let submit = |graph: &mut Option<Box<dyn DeviceRecording>>| -> Result<()> {
                if let Some(graph) = graph {
                    let _guard = hip.select()?;
                    // SAFETY: All bindings/modules are held across submission.
                    let result = unsafe { graph.enqueue() };
                    if let Err(error) = hip.synchronize_selected() {
                        eprintln!("retained packed test could not fence GPU work: {error}");
                        std::process::abort();
                    }
                    result?;
                }
                Ok(())
            };
            for (slot, graph) in [&mut stock_graph, &mut tiled_graph].into_iter().enumerate() {
                if let Some(graph) = graph {
                    // SAFETY: The previous generation is complete, and this
                    // fixture retains the stream and both addressed buffers.
                    unsafe {
                        graph.begin_replay(ReplaySubmission {
                            stream: stream.get(),
                            plan: 1,
                            slot: slot as u64,
                            generation: generation as u64 + 1,
                        })
                    }?;
                }
            }
            if generation == 0 {
                fill()?;
                let err = execute(
                    &candidate,
                    &mut tiled_graph,
                    x(),
                    [width, rows],
                    [rows as i64, 1],
                )
                .unwrap_err();
                assert!(
                    err.to_string()
                        .contains("does not match activation leading axes")
                );
                assert!(
                    execute(
                        &candidate,
                        &mut tiled_graph,
                        x(),
                        y_shape,
                        [width as i64 - 1, 1]
                    )
                    .is_err()
                );
                let x_strided = [depth as i64 - 1, 1];
                let strided = TensorView::new(
                    DevicePtr(x_storage.as_ptr()),
                    DataType::Float32,
                    &x_shape,
                    &x_strided,
                    device,
                );
                assert!(
                    execute(&candidate, &mut tiled_graph, strided, y_shape, y_strides).is_err()
                );
                let mut half = x();
                half.dtype = DataType::Float16;
                let err =
                    execute(&candidate, &mut tiled_graph, half, y_shape, y_strides).unwrap_err();
                assert!(err.to_string().contains("contiguous FP32/UINT8 inputs"));
                assert_eq!(read()?, poison);
            }
            fill()?;
            execute(&baseline, &mut stock_graph, x(), y_shape, y_strides)?;
            submit(&mut stock_graph)?;
            let expected = read()?;
            fill()?;
            execute(&candidate, &mut tiled_graph, x(), y_shape, y_strides)?;
            submit(&mut tiled_graph)?;
            let actual = read()?;
            assert!(actual == expected, "different output bits at {rows} rows");
            assert_eq!(&actual[size..], &[0xff; 8]);
            for (row, bytes) in actual[..size].chunks_exact(width * 4).enumerate() {
                if row != lengths[0] - 1 && row != max_rows - 1 {
                    assert!(
                        bytes
                            .chunks_exact(4)
                            .all(|v| f32::from_ne_bytes(v.try_into().unwrap()).is_finite()),
                        "non-finite or unwritten output at row {row} of {rows}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn launch_rejects_a_padded_grid_with_two_to_the_32_threads() {
        let geometry = Geometry {
            encoding: Encoding::Q8,
            width: 65_536,
            depth: 1_024,
            packed_bytes: 65_536 * (1_024 / 32) * 34,
        };
        assert!(
            geometry
                .validate_geometry(&[2_047, 1_024], &[geometry.packed_bytes])
                .is_ok()
        );
        assert!(
            geometry
                .validate_geometry(&[2_048, 1_024], &[geometry.packed_bytes])
                .is_err()
        );
        let geometry = Geometry {
            width: 1,
            ..geometry
        };
        let first_invalid = ((u32::MAX / THREADS) * (THREADS / TILE_LANES)) as usize + 1;
        assert!(
            geometry
                .validate_geometry(&[first_invalid - 1, 1_024], &[geometry.packed_bytes])
                .is_ok()
        );
        assert!(
            geometry
                .validate_geometry(&[first_invalid, 1_024], &[geometry.packed_bytes])
                .is_err()
        );
    }
}
