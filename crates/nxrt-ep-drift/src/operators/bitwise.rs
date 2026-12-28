use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::arithmetic::SignedBinary;
use nxrt_ir::{DataType, Graph, Node, Shape};

use super::{
    Backend, DeviceGraph, diagnostic,
    select_shader::{self, F64_ADD, F64_DIV, Operation, Words},
    select_shape,
};

#[derive(Clone, Copy)]
pub(super) struct WordArithmetic {
    integer: u32,
    pub(super) float: u32,
    host: SignedBinary,
}

impl WordArithmetic {
    pub(super) fn paired_opcode(self, dtype: DataType) -> Option<u32> {
        match (dtype, self.host) {
            (DataType::Int64, _) => Some(self.integer),
            (DataType::Float64, SignedBinary::Add) => Some(F64_ADD),
            (DataType::Float64, SignedBinary::Div) => Some(F64_DIV),
            _ => None,
        }
    }
}

pub(super) fn supports_paired_shapes(shapes: &[Shape]) -> bool {
    if shapes.iter().any(|shape| shape.len() > 4)
        || !super::elementwise::supports(2, shapes, &[DataType::Float32; 2])
    {
        return false;
    }
    let extents = shapes
        .iter()
        .map(|shape| {
            shape
                .iter()
                .map(|dim| dim.as_static().unwrap_or(1))
                .collect()
        })
        .collect::<Vec<Vec<usize>>>();
    extents.iter().any(|shape| shape.contains(&0))
        || Bitwise::arithmetic(0, &extents).is_some_and(|spec| spec.words_fit())
}

pub(super) struct SignedUnary {
    integer: u32,
    pub(super) float: u32,
}

impl SignedUnary {
    pub(super) fn claim(graph: &Graph, node: &Node, opset: u64) -> Option<Self> {
        let ([Some(x)], [Some(y)]) = (node.inputs(), node.outputs()) else {
            return None;
        };
        if !cfg!(target_endian = "little")
            || !node.is_default_domain()
            || opset < 6
            || !node.attributes.is_empty()
            || node.has_runtime_artifact()
            || !node.overload.is_empty()
            || [x, y]
                .iter()
                .any(|&&id| graph.value(id).dtype() != DataType::Int64)
        {
            return None;
        }
        let super::Lowering::Elementwise {
            code: float,
            inputs: 1,
        } = super::opcode(node, opset)?
        else {
            return None;
        };
        let code = match node.op_type.as_str() {
            "Neg" => select_shader::I64_NEG,
            "Abs" => select_shader::I64_ABS,
            _ => return None,
        };
        let dims = graph
            .value(*x)
            .tensor_shape()?
            .iter()
            .map(|d| d.as_static().unwrap_or(1))
            .collect();
        Bitwise::arithmetic(code, &[dims])?
            .words_fit()
            .then_some(Self {
                integer: code,
                float,
            })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        super::runtime_geometry::prepare("signed unary", move |shapes| {
            let spec = Bitwise::arithmetic(self.integer, shapes)
                .filter(|s| s.words_fit())
                .ok_or_else(|| {
                    EpError::KernelFailed("ML Drift signed unary exceeds word geometry".into())
                })?;
            Ok(spec.prepare(Arc::clone(&backend)))
        })
    }
}

#[test]
fn signed_unary_checks_word_capacity_and_port_types() {
    use nxrt_ir::{NodeId, static_shape};
    let mut graph = Graph::new();
    let x = graph.create_value(DataType::Int64, static_shape([3]));
    let y = graph.create_value(DataType::Int64, static_shape([3]));
    let node = Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]);
    assert!(SignedUnary::claim(&graph, &node, 29).is_some());
    assert!(SignedUnary::claim(&graph, &node, 5).is_none());
    graph.value_mut(x).set_shape(static_shape([1 << 30]));
    assert!(SignedUnary::claim(&graph, &node, 29).is_none());
    let x = graph.create_value(DataType::Float32, static_shape([3]));
    let node = Node::new(NodeId(0), "Abs", vec![Some(x)], vec![y]);
    assert!(SignedUnary::claim(&graph, &node, 29).is_none());
}

/// Arithmetic and ordering on tensors carried as paired words.
pub(super) fn word_arithmetic(node: &Node, opset: u64) -> Option<WordArithmetic> {
    if !cfg!(target_endian = "little")
        || !node.is_default_domain()
        || !node.attributes.is_empty()
        || !matches!(node.inputs(), [Some(_), Some(_)])
        || !matches!(node.outputs(), [Some(_)])
    {
        return None;
    }
    let (integer, float, host) = match node.op_type.as_str() {
        "Add" if opset >= 7 => (25, super::ADD_CODE, SignedBinary::Add),
        "Sub" if opset >= 7 => (26, super::SUB_CODE, SignedBinary::Sub),
        "Mul" if opset >= 7 => (27, 1, SignedBinary::Mul),
        "Min" if opset >= 13 => (28, 41, SignedBinary::Min),
        "Max" if opset >= 13 => (29, 40, SignedBinary::Max),
        "Div" if opset >= 7 => (30, 2, SignedBinary::Div),
        _ => return None,
    };
    Some(WordArithmetic {
        integer,
        float,
        host,
    })
}

pub(super) fn prepare_arithmetic(
    arithmetic: WordArithmetic,
    backend: Arc<Backend>,
) -> Box<dyn Kernel> {
    Box::new(PairedArithmetic {
        arithmetic,
        backend,
        compiled: Mutex::new(None),
    })
}

struct PairedArithmetic {
    arithmetic: WordArithmetic,
    backend: Arc<Backend>,
    compiled: Mutex<Option<BitwiseKernel>>,
}

impl Kernel for PairedArithmetic {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([left, right], [output]) = (inputs, &mut *outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift paired arithmetic needs two inputs and one output".into(),
            ));
        };
        let dtype = left.dtype;
        let code = self.arithmetic.paired_opcode(dtype).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift paired arithmetic does not support {dtype:?} for this operator"
            ))
        })?;
        // Metadata results already reside on Host. Use the portable scalar
        // contract rather than sending small results through a shader.
        const MAX_HOST_INT64_ELEMENTS: usize = 64;
        if dtype == DataType::Int64
            && output.dtype == DataType::Int64
            && output
                .checked_numel()
                .is_some_and(|elements| (1..=MAX_HOST_INT64_ELEMENTS).contains(&elements))
        {
            return self.arithmetic.host.execute_host(left, right, output);
        }
        let expected = nxrt_ir::broadcast_shapes(left.shape, right.shape).map_err(|error| {
            EpError::KernelFailed(format!("ML Drift {dtype:?} arithmetic: {error}"))
        })?;
        if inputs
            .iter()
            .any(|input| input.is_absent() || input.dtype != dtype)
            || output.is_absent()
            || output.dtype != dtype
            || output.shape != expected
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {dtype:?} arithmetic requires matching input and output types and output shape {expected:?}"
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        if dtype == DataType::Float64 {
            output.validate()?;
            for input in inputs {
                input.validate()?;
                super::cast::validate_disjoint_buffers(
                    "Float64 arithmetic",
                    input.data_ptr::<u8>(),
                    input.byte_size(),
                    output.data_ptr_mut::<u8>(),
                    output.byte_size(),
                )?;
            }
        }
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(format!(
                "ML Drift {dtype:?} arithmetic specialization lock is poisoned"
            ))
        })?;
        if let Some(kernel) = compiled.as_ref().filter(|kernel| {
            kernel.spec.code == code
                && kernel
                    .spec
                    .input_shapes
                    .iter()
                    .map(Vec::as_slice)
                    .eq([left.shape, right.shape])
        }) {
            return kernel.execute(inputs, outputs);
        }
        let shapes = [left.shape.to_vec(), right.shape.to_vec()];
        let spec = Bitwise::arithmetic(code, &shapes).filter(Bitwise::words_fit).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift {dtype:?} arithmetic cannot bind shapes {shapes:?}; use broadcastable rank at most four within the GPU word capacity"
            ))
        })?;
        compiled
            .insert(BitwiseKernel {
                spec,
                backend: Arc::clone(&self.backend),
                compiled: Mutex::new(None),
            })
            .execute(inputs, outputs)
    }
}

pub(super) struct Bitwise {
    code: u32,
    opset: u64,
    input_shapes: Vec<Vec<usize>>,
    output_shape: Vec<usize>,
    inputs: Vec<[i32; 4]>,
    output: [i32; 4],
}

fn byte_width(dtype: DataType) -> Option<usize> {
    match dtype {
        DataType::Int8 | DataType::Uint8 => Some(1),
        DataType::Int16 | DataType::Uint16 => Some(2),
        DataType::Int32 | DataType::Uint32 => Some(4),
        DataType::Int64 | DataType::Uint64 => Some(8),
        _ => None,
    }
}

fn is_signed(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
    )
}

impl Bitwise {
    pub(super) fn opcode(node: &Node, opset: u64) -> Option<u32> {
        if !node.is_default_domain() || !matches!(node.outputs(), [Some(_)]) {
            return None;
        }
        let code = if node.op_type == "BitShift" {
            use nxrt_ep_api::bitshift::SINCE_VERSION;
            if opset < SINCE_VERSION
                || node.attributes.len() != 1
                || !matches!(node.inputs(), [Some(_), Some(_)])
            {
                return None;
            }
            match node.attr("direction")?.as_str()? {
                "LEFT" => 19,
                "RIGHT" => 20,
                _ => return None,
            }
        } else if node.op_type == "Mod" {
            use nxrt_ir::modulo::ModMode;
            if opset < 10
                || node.attributes.keys().any(|key| key != "fmod")
                || !matches!(node.inputs(), [Some(_), Some(_)])
            {
                return None;
            }
            match ModMode::parse(node).ok()? {
                ModMode::Floor => 21,
                ModMode::Trunc => 22,
            }
        } else {
            if opset < 18 || !node.attributes.is_empty() {
                return None;
            }
            match (node.op_type.as_str(), node.inputs()) {
                ("BitwiseAnd", [Some(_), Some(_)]) => 15,
                ("BitwiseOr", [Some(_), Some(_)]) => 16,
                ("BitwiseXor", [Some(_), Some(_)]) => 17,
                ("BitwiseNot", [Some(_)]) => 18,
                _ => return None,
            }
        };
        Some(code)
    }

    pub(super) fn supports_shapes(
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> bool {
        let arity = node.inputs().len();
        if !shapes.iter().all(|shape| shape.len() <= 4)
            || !super::elementwise::supports(arity, shapes, &vec![DataType::Float32; arity])
        {
            return false;
        }
        let probe = shapes
            .iter()
            .map(|shape| vec![1; shape.len()])
            .collect::<Vec<_>>();
        Self::parse(node, opset, &probe).is_some_and(|spec| spec.supports(dtypes))
    }

    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let code = Self::opcode(node, opset)?;
        if node.inputs().len() != shapes.len() {
            return None;
        }
        let mut spec = Self::arithmetic(code, shapes)?;
        spec.opset = opset;
        Some(spec)
    }

    fn arithmetic(code: u32, shapes: &[Vec<usize>]) -> Option<Self> {
        let (output_shape, inputs, output) = if shapes.iter().any(|s| s.contains(&0)) {
            let shape = shapes.iter().try_fold(Vec::new(), |output, input| {
                nxrt_ir::broadcast_shapes(&output, input).ok()
            })?;
            (shape, vec![[1; 4]; shapes.len()], [1; 4])
        } else {
            select_shape(shapes)?
        };
        Some(Self {
            code,
            opset: 0,
            input_shapes: shapes.to_vec(),
            output_shape,
            inputs,
            output,
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        let Some(&first) = dtypes.first() else {
            return false;
        };
        dtypes.len() == self.inputs.len()
            && self.admits_version(first)
            && dtypes.iter().all(|&dtype| dtype == first)
            && match self.wire_width(first) {
                Some(8) => self.words_fit(),
                Some(_) => true,
                None => false,
            }
    }

    fn wire_width(&self, dtype: DataType) -> Option<usize> {
        if matches!(
            self.code,
            25..=30 | select_shader::I64_NEG | select_shader::I64_ABS
        ) {
            return (dtype == DataType::Int64).then_some(8);
        }
        if matches!(self.code, F64_ADD | F64_DIV) {
            return (dtype == DataType::Float64).then_some(8);
        }
        if dtype == DataType::Float32 {
            use nxrt_ir::modulo::ModMode;
            let mode = match self.code {
                21 => ModMode::Floor,
                22 => ModMode::Trunc,
                _ => return None,
            };
            mode.validate_dtype(self.opset, dtype).ok()?;
            Some(4)
        } else {
            byte_width(dtype)
        }
    }

    fn admits_version(&self, dtype: DataType) -> bool {
        !matches!(self.code, 19 | 20) || self.opset >= 28 || !is_signed(dtype)
    }

    fn words_fit(&self) -> bool {
        std::iter::once(&self.output)
            .chain(&self.inputs)
            .all(|shape| {
                shape.iter().map(|&dim| i64::from(dim)).product::<i64>()
                    <= i64::from(i32::MAX - 3) / 2
            })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(BitwiseKernel {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }

    fn compile(&self, backend: &Arc<Backend>, words: Words) -> Result<DeviceGraph> {
        // A 64-bit element occupies two adjacent integer channels. Both
        // words receive the same bitwise operation and broadcast together.
        let paired = words.width == 8;
        let to_words = |mut shape: [i32; 4]| {
            shape[3] *= if paired { 2 } else { 1 };
            shape
        };
        let inputs = self
            .inputs
            .iter()
            .copied()
            .map(to_words)
            .collect::<Vec<_>>();
        let output = to_words(self.output);
        Ok(DeviceGraph {
            handle: select_shader::compile(
                &backend.builder_api,
                Operation::Words(words),
                &inputs,
                output,
            )?,
            backend: Arc::clone(backend),
        })
    }
}

struct BitwiseKernel {
    spec: Bitwise,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Words, DeviceGraph)>>,
}

impl Kernel for BitwiseKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift bitwise operation needs dense host tensors matching the compiled shapes and one output of the same dtype".into()
        )
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let width = self.spec.wire_width(output.dtype).ok_or_else(invalid)?;
        if !self.spec.admits_version(output.dtype)
            || inputs.len() != self.spec.inputs.len()
            || inputs
                .iter()
                .zip(&self.spec.input_shapes)
                .any(|(input, shape)| {
                    input.shape != shape
                        || input.dtype != output.dtype
                        || input.is_absent()
                        || !input.is_contiguous()
                        || !input.device.device_type.is_host_accessible()
                        || (input.byte_size() != 0 && input.data_ptr::<u8>().is_null())
                })
            || output.shape != self.spec.output_shape
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || (output.byte_size() != 0 && output.data_ptr_mut::<u8>().is_null())
            || (width == 8 && !self.spec.words_fit())
        {
            return Err(invalid());
        }
        if output.shape.contains(&0) {
            return Ok(());
        }
        let paired = width == 8;
        let words = Words {
            code: self.spec.code
                + if output.dtype == DataType::Float32 {
                    2
                } else {
                    0
                },
            width,
            signed: is_signed(output.dtype),
        };
        let mut cached = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift bitwise graph cache lock is poisoned".into())
        })?;
        if cached.as_ref().is_none_or(|(current, _)| *current != words) {
            *cached = Some((words, self.spec.compile(&self.backend, words)?));
        }
        let (_, graph) = cached.as_ref().expect("bitwise graph was compiled above");
        let mut staged_inputs = Vec::new();
        let mut source = Vec::with_capacity(inputs.len());
        for input in inputs {
            let ptr = input.data_ptr::<u8>();
            if width >= 4 && ptr.cast::<u32>().is_aligned() {
                source.push(ptr.cast::<c_void>());
            } else {
                let elements = input.shape.iter().product::<usize>();
                // SAFETY: the validated dense input covers elements * width bytes.
                let bytes = unsafe { std::slice::from_raw_parts(ptr, elements * width) };
                let words: Vec<u32> = bytes
                    .chunks_exact(width.min(4))
                    .map(|bytes| match bytes {
                        [a] => u32::from(*a),
                        [a, b] => u32::from(u16::from_ne_bytes([*a, *b])),
                        [a, b, c, d] => u32::from_ne_bytes([*a, *b, *c, *d]),
                        _ => unreachable!("validated integer word width"),
                    })
                    .collect();
                source.push(words.as_ptr().cast::<c_void>());
                staged_inputs.push(words);
            }
        }
        let ptr = output.data_ptr_mut::<u8>();
        let elements = self.spec.output_shape.iter().product::<usize>();
        let mut staged_output = Vec::new();
        let destination = if width >= 4 && ptr.cast::<u32>().is_aligned() {
            ptr.cast::<c_void>()
        } else {
            staged_output.resize(elements * if paired { 2 } else { 1 }, 0_u32);
            staged_output.as_mut_ptr().cast::<c_void>()
        };
        let mut error = [0; 1024];
        // SAFETY: input and output storage matches the compiled word shapes.
        let status = unsafe { graph.handle.run(&source, &[destination], &mut error) };
        if status != 0 {
            return Err(diagnostic("execute bitwise operation", &error));
        }
        if !staged_output.is_empty() {
            // SAFETY: the validated dense output covers elements * width bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, elements * width) };
            for (bytes, word) in bytes.chunks_exact_mut(width.min(4)).zip(staged_output) {
                match bytes {
                    [byte] => *byte = word as u8,
                    [_, _] => bytes.copy_from_slice(&(word as u16).to_ne_bytes()),
                    [_, _, _, _] => bytes.copy_from_slice(&word.to_ne_bytes()),
                    _ => unreachable!("validated integer word width"),
                }
            }
        }
        Ok(())
    }
}
