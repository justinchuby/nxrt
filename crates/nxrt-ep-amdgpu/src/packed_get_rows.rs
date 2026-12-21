use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use nxrt_ep_api::{
    EpError, Kernel, Result, TensorMetadata, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel, ReplayIndexSeal},
};
use nxrt_ir::{
    DataType, DeviceId, Graph, Node, Shape, TensorLayout,
    dequantize_packed::{Format, Metadata},
    dequantize_packed_gather,
    gguf_functions::PackedGetRows,
};

use crate::hip::{GraphApi, HipDevice, HipKernel, InvocationGraph, StatusFlag, overlaps, ptr_arg};

const THREADS: u32 = 256;
macro_rules! packed_rows_source {
    ($define:literal) => {
        concat!(
            $define,
            include_str!("packed_block32.hip"),
            include_str!("packed_get_rows.hip"),
            "\0"
        )
    };
}
pub(crate) const SOURCE: &str = packed_rows_source!("");
pub(crate) const SEALED_SOURCE: &str = packed_rows_source!("#define NXRT_PACKED_ROWS_SEALED\n");
pub(crate) const Q4_K_SEALED_SOURCE: &str = concat!(
    "#define NXRT_PACKED_ROWS_SEALED\n#define NXRT_PACKED_ROWS_Q4_K\n",
    include_str!("packed_block32.hip"),
    include_str!("packed_k_block.hip"),
    include_str!("packed_get_rows.hip"),
    "\0"
);

pub(crate) fn replay_geometry(
    graph: &Graph,
    node: &Node,
    opset: u64,
) -> Result<(Geometry, DataType)> {
    use nxrt_ir::gguf_functions::{VerifiedGgufOp, parse_verified};
    let (Some(VerifiedGgufOp::PackedGetRows(spec)), [Some(table), Some(indices)], [Some(output)]) =
        (parse_verified(node), node.inputs(), node.outputs())
    else {
        return Err(invalid(
            "use the original two-operand verified packed GetRows call",
        ));
    };
    if opset != 1
        || graph.inputs().contains(table)
        || graph.value(*table).producer().is_some()
        || !graph.inputs().contains(indices)
        || graph.value(*indices).producer().is_some()
        || graph.initializers().contains_key(indices)
    {
        return Err(invalid(
            "bind an immutable compiled table and direct signed Host index input, not a Device producer",
        ));
    }
    let geometry = Geometry::from_retained_spec(spec)?;
    if geometry.is_q4_k() && !graph.is_constant_initializer(*table) {
        return Err(invalid(
            "bind the original immutable Q4_K table as a Compile-owned initializer",
        ));
    }
    let (table, indices, output) = (
        graph.value(*table),
        graph.value(*indices),
        graph.value(*output),
    );
    geometry.check_inputs(
        &[table.shape().to_vec(), indices.shape().to_vec()],
        &[table.dtype(), indices.dtype()],
        &[table.layout.clone(), indices.layout.clone()],
    )?;
    if output.dtype() != DataType::Float32
        || !matches!(output.shape().split_last(), Some((width, prefix))
            if width.as_static() == Some(geometry.0.shape()[1]) && prefix == indices.shape())
        || !(output.layout.strides.is_none()
            || nxrt_ir::as_static_shape(output.shape())
                .is_some_and(|shape| output.layout.is_contiguous(&shape)))
    {
        return Err(invalid(
            "bind a dense FP32 output with the compiled index shape followed by the exact packed row width",
        ));
    }
    Ok((geometry, indices.dtype()))
}

fn invalid(message: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU packed GetRows: {message}"))
}

pub(crate) struct Geometry(Metadata);

impl Geometry {
    pub(crate) fn from_spec(spec: PackedGetRows) -> Result<Self> {
        Self::from_spec_with_q4_k(spec, false)
    }

    pub(crate) fn from_retained_spec(spec: PackedGetRows) -> Result<Self> {
        Self::from_spec_with_q4_k(spec, true)
    }

    fn from_spec_with_q4_k(spec: PackedGetRows, allow_q4_k: bool) -> Result<Self> {
        if !(matches!(spec.format, Format::Q8_0 | Format::Q5_0)
            || allow_q4_k && spec.format == Format::Q4K)
            || spec.batch_dims != 0
            || spec.output_dtype != DataType::Float32
            || spec.shape.len() != 2
        {
            let formats = if allow_q4_k {
                "Q8_0, Q5_0 or Q4_K"
            } else {
                "Q8_0 or Q5_0"
            };
            return Err(invalid(format!(
                "got format {}, table shape {:?}, batch_dims={} and result {:?}; bind a rank-2 {formats} table with batch_dims=0 and FP32 result, or select a provider supporting this layout",
                spec.format.name(),
                spec.shape,
                spec.batch_dims,
                spec.output_dtype
            )));
        }
        let shape = spec
            .shape
            .into_iter()
            .map(usize::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|error| invalid(format!("table dimensions must fit usize: {error}")))?;
        let metadata =
            Metadata::from_parts(spec.format, shape, spec.output_dtype).map_err(invalid)?;
        dequantize_packed_gather::row_geometry(&metadata).map_err(invalid)?;
        Ok(Self(metadata))
    }

    pub(crate) fn is_q4_k(&self) -> bool {
        self.0.format() == Format::Q4K
    }

    pub(crate) fn check_inputs(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        let (
            [table, ids],
            [DataType::Uint8, DataType::Int32 | DataType::Int64],
            [table_layout, ids_layout],
        ) = (shapes, dtypes, layouts)
        else {
            return Err(invalid("bind a UINT8 packed table and INT32 or INT64 ids"));
        };
        if !matches!(table.as_slice(), [bytes] if bytes.as_static() == Some(self.0.packed_bytes()))
            || !table_layout.is_contiguous(&[self.0.packed_bytes()])
            || !(ids_layout.strides.is_none()
                || nxrt_ir::as_static_shape(ids)
                    .is_some_and(|shape| ids_layout.is_contiguous(&shape)))
        {
            return Err(invalid(format!(
                "expected dense ids and a contiguous table of {} packed bytes, got {table:?} and ids {ids:?}; preserve the original GGUF blocks",
                self.0.packed_bytes()
            )));
        }
        Ok(())
    }
}

pub(crate) struct GetRows {
    geometry: Geometry,
    kernel: Arc<HipKernel>,
    device: DeviceId,
    mode: RowsMode,
}

enum RowsMode {
    Checked(Mutex<StatusFlag>),
    Sealed {
        api: GraphApi,
        index_dtype: DataType,
        rows: i64,
    },
}

impl GetRows {
    pub(crate) fn new(
        geometry: Geometry,
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        let status = StatusFlag::new(hip)?;
        Ok(Self {
            geometry,
            kernel,
            device,
            mode: RowsMode::Checked(Mutex::new(status)),
        })
    }

    pub(crate) fn sealed(
        geometry: Geometry,
        kernel: Arc<HipKernel>,
        device: DeviceId,
        index_dtype: DataType,
    ) -> Result<Self> {
        let rows = i64::try_from(geometry.0.shape()[0])
            .ok()
            .filter(|&rows| rows > 0)
            .ok_or_else(|| {
                invalid("the immutable packed table needs a positive signed row count")
            })?;
        let api = kernel.graph_api()?;
        Ok(Self {
            geometry,
            kernel,
            device,
            mode: RowsMode::Sealed {
                api,
                index_dtype,
                rows,
            },
        })
    }

    pub(crate) fn retained_width(&self) -> Option<usize> {
        matches!(self.mode, RowsMode::Sealed { .. }).then_some(self.geometry.0.shape()[1])
    }
}

impl Kernel for GetRows {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.retained_width().is_some()
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let Some(width) = self.retained_width() else {
            return Ok(None);
        };
        let [table, indices] = inputs else {
            return Err(invalid(
                "bind the exact packed table and sealed index operand",
            ));
        };
        if !table.present
            || !indices.present
            || self.index_seal().map(|seal| seal.onnx_dtype) != Some(indices.dtype.to_onnx())
        {
            return Err(invalid(
                "bind the packed table and the compiled signed Host index dtype",
            ));
        }
        let mut shape = indices.shape.to_vec();
        shape.push(width);
        dequantize_packed_gather::layout(
            &self.geometry.0,
            0,
            table.dtype,
            table.shape,
            indices.dtype,
            indices.shape,
            DataType::Float32,
            &shape,
        )
        .map_err(invalid)?;
        Ok(Some(vec![shape]))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        self.retained_width()
            .map(|_| self as &dyn DeviceRecordingKernel)
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        if self.retained_width().is_some() {
            return Err(invalid(
                "use the retained Native replay path with sealed Host indices; direct execution is disabled",
            ));
        }
        self.execute_bound(inputs, outputs, None)
    }
}

impl DeviceRecordingKernel for GetRows {
    fn index_seal(&self) -> Option<ReplayIndexSeal> {
        match self.mode {
            RowsMode::Sealed {
                index_dtype, rows, ..
            } => Some(ReplayIndexSeal {
                input: 1,
                onnx_dtype: index_dtype.to_onnx(),
                rows,
            }),
            RowsMode::Checked(_) => None,
        }
    }

    fn begin_recording(&self, stream: std::num::NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        let RowsMode::Sealed { api, .. } = self.mode else {
            return Err(invalid(
                "ordinary GetRows has synchronous index status; choose sealed retained replay",
            ));
        };
        InvocationGraph::for_partition(&self.kernel, api, stream)
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        if self.index_seal().is_none() {
            return Err(invalid(
                "only a sealed retained index operand can record GetRows",
            ));
        }
        self.execute_bound(
            inputs,
            outputs,
            Some(InvocationGraph::from_recording(recording)?),
        )
    }
}

impl GetRows {
    fn execute_bound(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        recording: Option<&mut InvocationGraph>,
    ) -> Result<()> {
        let ([table, ids], [output]) = (inputs, outputs) else {
            return Err(invalid("bind two inputs and one writable output"));
        };
        let layout = dequantize_packed_gather::layout(
            &self.geometry.0,
            0,
            table.dtype,
            table.shape,
            ids.dtype,
            ids.shape,
            output.dtype,
            output.shape,
        )
        .map_err(invalid)?;
        table.validate()?;
        ids.validate()?;
        output.validate()?;
        if table.device != self.device
            || ids.device != self.device
            || output.device != self.device
            || !table.is_contiguous()
            || !ids.is_contiguous()
            || !output.is_contiguous()
            || output.is_absent()
            || table.is_absent()
            || (layout.lanes != 0 && ids.is_absent())
        {
            return Err(invalid(format!(
                "bind contiguous present tensors on {:?}",
                self.device
            )));
        }
        if layout.lanes == 0 {
            if recording.is_some() {
                return Err(invalid("retained GetRows requires nonempty sealed indices"));
            }
            return Ok(());
        }
        let mut table_ptr = table.data_ptr::<c_void>();
        let mut ids_ptr = ids.data_ptr::<c_void>();
        let mut output_ptr = output.data_ptr_mut::<c_void>();
        let dst = output_ptr.addr();
        for (src, bytes) in [
            (table_ptr.addr(), table.byte_size()),
            (ids_ptr.addr(), ids.byte_size()),
        ] {
            if overlaps(src, bytes, dst, output.byte_size()) {
                return Err(invalid(
                    "output overlaps an input; bind disjoint device buffers",
                ));
            }
        }
        let mut flag = match &self.mode {
            RowsMode::Checked(flag) => {
                Some(flag.lock().map_err(|_| {
                    invalid("index validation lock was poisoned; rebuild the session")
                })?)
            }
            RowsMode::Sealed { index_dtype, .. }
                if recording.is_some()
                    && ids.dtype == *index_dtype
                    && ids_ptr.addr().is_multiple_of(ids.dtype.byte_size())
                    && output_ptr.addr().is_multiple_of(align_of::<f32>()) =>
            {
                None
            }
            RowsMode::Sealed { .. } => {
                return Err(invalid(
                    "bind the compiled sealed index dtype and aligned Device views through retained replay",
                ));
            }
        };
        let mut flag_ptr = match &mut flag {
            Some(flag) => flag.reset()?,
            None => std::ptr::null_mut(),
        };
        let mut lanes = layout.lanes as u64;
        let mut width = layout.row_elements as u64;
        let mut rows = layout.rows as i64;
        let (block_width, block_bytes) = self.geometry.0.format().block();
        let mut block_width = block_width as u32;
        let mut block_bytes = block_bytes as u32;
        let mut table_is_q5 = i32::from(self.geometry.0.format() == Format::Q5_0);
        let mut ids_are_i64 = i32::from(ids.dtype == DataType::Int64);
        let mut args = [
            ptr_arg(&mut table_ptr),
            ptr_arg(&mut ids_ptr),
            ptr_arg(&mut output_ptr),
            ptr_arg(&mut lanes),
            ptr_arg(&mut width),
            ptr_arg(&mut rows),
            ptr_arg(&mut block_width),
            ptr_arg(&mut block_bytes),
            ptr_arg(&mut table_is_q5),
            ptr_arg(&mut ids_are_i64),
            ptr_arg(&mut flag_ptr),
        ];
        let blocks = layout
            .lanes
            .div_ceil(THREADS as usize)
            .min((u32::MAX / THREADS) as usize) as u32;
        // SAFETY: Device extents are validated, input/output borrows cover the
        // synchronized launch, and this invocation exclusively owns the flag.
        if let Some(recording) = recording {
            // SAFETY: The Native adapter has verified the exact read-only
            // index endpoint and owns all backing through its fence.
            return unsafe {
                self.kernel.record_graph_node(
                    recording,
                    "sealed packed GetRows",
                    blocks,
                    THREADS,
                    &mut args,
                )
            };
        }
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }?;
        if flag.expect("ordinary checked GetRows").is_set()? {
            return Err(EpError::InvalidTensorData {
                reason: format!(
                    "AMD GPU {} GetRows: index outside [{}, {}); supply valid embedding IDs",
                    self.geometry.0.format().name(),
                    -rows,
                    rows
                ),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_rows_require_original_direct_indices_and_exact_row_shape() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        graph.set_opset_import(nxrt_ir::gguf_functions::DOMAIN, 1);
        let symbol = nxrt_ir::Dim::Symbolic(graph.intern_symbol("seq"));
        let table = graph.create_value(DataType::Uint8, vec![(7 * 44).into()]);
        let indices = graph.create_value(DataType::Int64, vec![1.into(), symbol]);
        let output = graph.create_value(DataType::Float32, vec![1.into(), symbol, 64.into()]);
        graph.set_inputs(vec![indices]);
        graph.set_outputs(vec![output]);
        let fun = PackedGetRows {
            format: Format::Q5_0,
            shape: vec![7, 64],
            batch_dims: 0,
            output_dtype: DataType::Float32,
        }
        .function()
        .unwrap();
        let mut node = Node::new(
            nxrt_ir::NodeId(0),
            &fun.name,
            vec![Some(table), Some(indices)],
            vec![output],
        );
        node.set_domain(&fun.domain);
        node.overload = fun.overload.clone();
        let id = graph.insert_node(node);
        assert!(replay_geometry(&graph, graph.node(id), 1).is_err());
        let tag = nxrt_ir::gguf_functions::verify_tag(&fun).and_then(std::num::NonZeroU8::new);
        graph.node_mut(id).set_verified_function_specialization(tag);
        replay_geometry(&graph, graph.node(id), 1).unwrap();
        let mut live_table = graph.clone();
        live_table.insert_input(0, table);
        assert!(replay_geometry(&live_table, live_table.node(id), 1).is_err());
        let mut computed = graph.clone();
        let from_device = computed.create_value(DataType::Int64, vec![1.into(), symbol]);
        computed.insert_node(Node::new(
            nxrt_ir::NodeId(0),
            "Identity",
            vec![Some(indices)],
            vec![from_device],
        ));
        computed.replace_input(id, 1, Some(from_device));
        assert!(replay_geometry(&computed, computed.node(id), 1).is_err());
        graph.value_mut(output).set_dim(2, 32.into());
        assert!(replay_geometry(&graph, graph.node(id), 1).is_err());
    }

    #[test]
    fn get_rows_admits_only_implemented_format_geometry() {
        let spec = |format, width| PackedGetRows {
            format,
            shape: vec![7, width],
            batch_dims: 0,
            output_dtype: DataType::Float32,
        };
        assert!(Geometry::from_spec(spec(Format::Q8_0, 576)).is_ok());
        assert!(Geometry::from_spec(spec(Format::Q5_0, 896)).is_ok());
        assert!(Geometry::from_spec(spec(Format::Q5_0, 897)).is_err());
        assert!(Geometry::from_spec(spec(Format::Q4K, 1024)).is_err());
        assert!(Geometry::from_spec(spec(Format::Q5_1, 896)).is_err());
    }

    #[test]
    fn retained_q4_k_rows_prove_original_packed_span_and_immutable_table() {
        use nxrt_ir::{Dim, NodeId, WeightRef, gguf_functions};

        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        graph.set_opset_import(gguf_functions::DOMAIN, 1);
        let query = Dim::Symbolic(graph.intern_symbol("query"));
        let table = graph.create_value(DataType::Uint8, vec![21_711_024.into()]);
        let ids = graph.create_value(DataType::Int64, vec![1.into(), query]);
        let result = graph.create_value(DataType::Float32, vec![1.into(), query, 768.into()]);
        graph.add_input(ids);
        graph.add_output(result);
        let spec = PackedGetRows {
            format: Format::Q4K,
            shape: vec![50_257, 768],
            batch_dims: 0,
            output_dtype: DataType::Float32,
        };
        assert!(Geometry::from_spec(spec.clone()).is_err());
        let function = spec.function().unwrap();
        let mut call = Node::new(
            NodeId(0),
            &function.name,
            vec![Some(table), Some(ids)],
            vec![result],
        );
        call.set_domain(&function.domain);
        call.overload = function.overload.clone();
        let call = graph.insert_node(call);
        let tag = gguf_functions::verify_tag(&function).and_then(std::num::NonZeroU8::new);
        graph
            .node_mut(call)
            .set_verified_function_specialization(tag);
        assert!(replay_geometry(&graph, graph.node(call), 1).is_err());
        graph.set_initializer(
            table,
            WeightRef::Unresolved {
                dtype: DataType::Uint8,
                dims: vec![21_711_024],
            },
        );
        let (geometry, dtype) = replay_geometry(&graph, graph.node(call), 1).unwrap();
        assert_eq!(geometry.0.shape(), [50_257, 768]);
        assert_eq!(geometry.0.packed_bytes(), 21_711_024);
        assert_eq!(dtype, DataType::Int64);
        for bad in [
            {
                let mut live = graph.clone();
                live.add_input(table);
                live
            },
            {
                let mut truncated = graph.clone();
                truncated.value_mut(table).set_dim(0, 21_711_023.into());
                truncated
            },
            {
                let mut wrong_width = graph.clone();
                wrong_width.value_mut(result).set_dim(2, 767.into());
                wrong_width
            },
        ] {
            assert!(replay_geometry(&bad, bad.node(call), 1).is_err());
        }
    }
}
