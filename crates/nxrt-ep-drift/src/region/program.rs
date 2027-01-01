use super::*;

pub(in super::super) fn compile(
    backend: &Arc<Backend>,
    graph: &Graph,
    node: &Node,
    shapes: &[Vec<usize>],
) -> Result<Box<dyn Kernel>> {
    let invalid = || {
        EpError::KernelFailed(format!(
            "ML Drift region '{}' needs well-formed static inputs, FP32 instructions and outputs",
            node.name
        ))
    };
    let data = node
        .attr("instructions")
        .and_then(Attribute::as_ints)
        .ok_or_else(invalid)?;
    let mut dimensions = shapes
        .iter()
        .map(|shape| expand_bhwc(shape).map(RegionInput::float))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(invalid)?;
    if dimensions.is_empty()
        || dimensions.len() != node.inputs().len()
        || data.len() < RECORD_WORDS
        || data.len() % RECORD_WORDS != 0
    {
        return Err(invalid());
    }
    if let Some(imports) = node.attr("cast_imports") {
        let imports = imports.as_ints().ok_or_else(invalid)?;
        if !cfg!(target_endian = "little") || imports.len() % 5 != 0 {
            return Err(invalid());
        }
        for record in imports.chunks_exact(5) {
            let slot = usize::try_from(record[0]).map_err(|_| invalid())?;
            let port = dimensions.get_mut(slot).ok_or_else(invalid)?;
            let source_shape = shapes.get(slot).ok_or_else(invalid)?;
            let count = super::super::cast_elements(std::slice::from_ref(source_shape))
                .ok_or_else(invalid)?;
            let logical_shape = record[1..]
                .iter()
                .map(|&dim| usize::try_from(dim))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| invalid())?;
            let logical = expand_bhwc(&logical_shape).ok_or_else(invalid)?;
            if port.storage != FP32_REGION_INPUT || logical.iter().product::<i32>() != count {
                return Err(invalid());
            }
            *port = RegionInput {
                shape: logical,
                storage: I64_CAST_REGION_INPUT,
            };
        }
    }
    if node.inputs().iter().zip(&dimensions).any(|(value, port)| {
        value
            .and_then(|id| graph.try_value(id))
            .is_none_or(|input| input.dtype() != port.dtype())
    }) {
        return Err(invalid());
    }
    let output_shapes = node
        .outputs()
        .iter()
        .map(|output| {
            let value = graph.try_value((*output)?)?;
            if value.dtype() != DataType::Float32 {
                return None;
            }
            as_static_shape(value.tensor_shape()?)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(invalid)?;
    let output_slots = node
        .attr("output_slots")
        .and_then(Attribute::as_ints)
        .ok_or_else(invalid)?
        .iter()
        .map(|&slot| u32::try_from(slot))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| invalid())?;
    if output_slots.is_empty() || output_slots.len() != output_shapes.len() {
        return Err(invalid());
    }
    let mut instructions = Vec::with_capacity(data.len() / RECORD_WORDS);
    for record in data.chunks_exact(RECORD_WORDS) {
        let mut dims = [0i32; 12];
        for (src, dst) in record[3..].iter().zip(&mut dims) {
            *dst = i32::try_from(*src).map_err(|_| invalid())?;
        }
        instructions.push(RegionNode {
            node: DriftNode {
                op: u32::try_from(record[0]).map_err(|_| invalid())?,
                left: u32::try_from(record[1]).map_err(|_| invalid())?,
                right: u32::try_from(record[2]).map_err(|_| invalid())?,
            },
            output: dims[..4].try_into().map_err(|_| invalid())?,
            geometry: dims[4..].try_into().map_err(|_| invalid())?,
        });
    }
    for (&slot, shape) in output_slots.iter().zip(&output_shapes) {
        let index = (slot as usize)
            .checked_sub(shapes.len())
            .ok_or_else(invalid)?;
        let expected = expand_bhwc(shape).ok_or_else(invalid)?;
        if instructions.get(index).map(|node| node.output) != Some(expected) {
            return Err(invalid());
        }
    }
    Ok(Box::new(RegionKernel {
        backend: Arc::clone(backend),
        dimensions,
        instructions,
        output_shapes,
        output_slots,
        input_shapes: shapes.to_vec(),
        constants: vec![false; shapes.len()],
        compiled: Mutex::new(None),
    }))
}

pub(super) struct RegionKernel {
    pub(super) backend: Arc<Backend>,
    pub(super) dimensions: Vec<RegionInput>,
    pub(super) instructions: Vec<RegionNode>,
    pub(super) output_shapes: Vec<Vec<usize>>,
    pub(super) output_slots: Vec<u32>,
    pub(super) input_shapes: Vec<Vec<usize>>,
    pub(super) constants: Vec<bool>,
    pub(super) compiled: Mutex<Option<DeviceGraph>>,
}

impl Kernel for RegionKernel {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        if constants.len() == self.constants.len() {
            self.constants.copy_from_slice(constants);
            for (constant, port) in self.constants.iter_mut().zip(&self.dimensions) {
                *constant &= port.storage == FP32_REGION_INPUT;
            }
            // The native graph carries at least one runtime argument.
            if self.constants.iter().all(|&constant| constant) {
                self.constants[0] = false;
            }
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.input_shapes.len()
            || inputs
                .iter()
                .zip(self.input_shapes.iter().zip(&self.dimensions))
                .any(|(input, (shape, port))| {
                    input.dtype != port.dtype()
                        || input.shape != shape
                        || !input.device.device_type.is_host_accessible()
                        || !input.is_contiguous()
                        || input.is_absent()
                })
            || outputs.len() != self.output_shapes.len()
            || outputs
                .iter()
                .zip(&self.output_shapes)
                .any(|(output, shape)| {
                    output.dtype != DataType::Float32
                        || output.shape != shape
                        || !output.device.device_type.is_host_accessible()
                        || !output.is_contiguous()
                        || output.is_absent()
                })
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift region requires compatible dense host inputs {:?} and FP32 outputs {:?}",
                self.input_shapes, self.output_shapes
            )));
        }
        let destinations = outputs
            .iter_mut()
            .map(|output| {
                let pointer = output.data_ptr_mut::<f32>();
                if pointer.is_null() || !pointer.is_aligned() {
                    return Err(EpError::KernelFailed(
                        "ML Drift region output is null or unaligned".into(),
                    ));
                }
                Ok(pointer.cast::<c_void>())
            })
            .collect::<Result<Vec<_>>>()?;
        let mut sources = Vec::with_capacity(inputs.len());
        let mut constant_data = Vec::with_capacity(inputs.len());
        for (input, &constant) in inputs.iter().zip(&self.constants) {
            input.validate()?;
            let source = input.data_ptr::<f32>();
            if source.is_null()
                || !source.is_aligned()
                || (input.dtype == DataType::Int64 && !source.cast::<i64>().is_aligned())
            {
                return Err(EpError::KernelFailed(
                    "ML Drift region input is null or unaligned".into(),
                ));
            }
            constant_data.push(if constant { source } else { std::ptr::null() });
            if !constant {
                sources.push(source.cast::<c_void>());
            }
        }
        let mut guard = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift region cache lock was poisoned".into()))?;
        let graph = match guard.as_ref() {
            Some(graph) => graph,
            None => {
                // SAFETY: the validated constants remain live during compilation.
                let handle = unsafe {
                    plan::compile(
                        &self.backend,
                        &self.dimensions,
                        &constant_data,
                        &self.instructions,
                        &self.output_slots,
                        "compile region",
                    )
                }?;
                record_compiled_region(
                    self.instructions.len(),
                    self.constants.iter().filter(|&&constant| constant).count(),
                );
                guard.insert(DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                })
            }
        };
        let mut error = [0; 1024];
        // SAFETY: all live pointers span the validated shapes and the call is synchronous.
        let status = unsafe { graph.handle.run(&sources, &destinations, &mut error) };
        if status != 0 {
            return Err(diagnostic("execute region", &error));
        }
        Ok(())
    }
}

pub(in super::super) enum GatedOperation {
    Add {
        matrix: [i32; 4],
        gate: [i32; 4],
    },
    Rms {
        matrix: [i32; 4],
        scale: [i32; 4],
        epsilon: f32,
        sigmoid_only: bool,
    },
}

impl GatedOperation {
    pub(in super::super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.domain() != "com.microsoft"
            || opset != 1
            || !matches!(node.inputs(), [Some(_), Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return None;
        }
        let [x, value, gate] = shapes else {
            return None;
        };
        let (&last, leading) = x.split_last()?;
        if last == 0 {
            return None;
        }
        let outer = nxrt_ir::gemm::checked_elements(leading)?;
        match node.op_type.as_str() {
            "GatedAdd" if node.attributes.is_empty() && x == value => {
                let mut gate_shape = x.clone();
                *gate_shape.last_mut()? = 1;
                if gate != &gate_shape {
                    return None;
                }
                Some(Self::Add {
                    matrix: bhwc(&[outer, last])?,
                    gate: bhwc(&[outer, 1])?,
                })
            }
            "GatedRMSNorm" if x == gate => {
                let &[channels] = value.as_slice() else {
                    return None;
                };
                if channels == 0 || !last.is_multiple_of(channels) {
                    return None;
                }
                let mut epsilon = 1e-5;
                let mut sigmoid_only = false;
                for (name, attr) in &node.attributes {
                    match name.as_str() {
                        "epsilon" => epsilon = attr.as_float()?,
                        "activation" => match attr.as_str()? {
                            "silu" | "swish" => {}
                            "sigmoid" => sigmoid_only = true,
                            _ => return None,
                        },
                        _ => return None,
                    }
                }
                if !epsilon.is_finite() || epsilon < 0.0 {
                    return None;
                }
                Some(Self::Rms {
                    matrix: bhwc(&[outer.checked_mul(last / channels)?, channels])?,
                    scale: bhwc(&[channels])?,
                    epsilon,
                    sigmoid_only,
                })
            }
            _ => None,
        }
    }

    pub(in super::super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let (program, result) = match self {
            Self::Add { matrix, gate } => {
                let mut program = RegionProgram::new(vec![matrix, matrix, gate]);
                let update = program.pointwise(1, 1, 2, matrix);
                let sum = program.pointwise(0, 0, update, matrix);
                (program, sum)
            }
            Self::Rms {
                matrix,
                scale,
                epsilon,
                sigmoid_only,
            } => {
                let mut program = RegionProgram::new(vec![matrix, scale, matrix]);
                let epsilon = program.constant(epsilon);
                let one = program.constant(1.0);
                let (normalized, _, _) = program.normalize_rows(0, matrix, epsilon, one, true);
                let scaled = program.pointwise(1, normalized, 1, matrix);
                let sigmoid = program.pointwise(7, 2, 0, matrix);
                let gate = if sigmoid_only {
                    sigmoid
                } else {
                    program.pointwise(1, 2, sigmoid, matrix)
                };
                let result = program.pointwise(1, scaled, gate, matrix);
                (program, result)
            }
        };
        program.compile(
            backend,
            shapes,
            shapes[0].clone(),
            result,
            "compile gated FP32 operation",
        )
    }
}

pub(in super::super) struct LinearAttentionGate {
    pub(super) activation: [i32; 4],
    pub(super) param: [i32; 4],
    pub(super) with_beta: bool,
    pub(super) output_slots: usize,
}

impl LinearAttentionGate {
    pub(in super::super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.domain() != "com.microsoft"
            || node.op_type != "LinearAttentionGate"
            || opset != 1
            || !node.attributes.is_empty()
            || !matches!(node.inputs(), [Some(_), Some(_), Some(_), ..] if node.inputs().len() <= 4)
            || !matches!(node.outputs(), [Some(_)] | [Some(_), _])
            || shapes.len() != node.inputs().len()
        {
            return None;
        }
        let [_, _, heads] = shapes[0].as_slice() else {
            return None;
        };
        if shapes[1] != [*heads] || shapes[2] != [*heads] {
            return None;
        }
        let with_beta = node.outputs().get(1).is_some_and(Option::is_some);
        let has_b = node.inputs().get(3).is_some_and(Option::is_some);
        if (with_beta && !has_b) || (has_b && shapes[3] != shapes[0]) {
            return None;
        }
        Some(Self {
            activation: bhwc(&shapes[0])?,
            param: bhwc(&shapes[1])?,
            with_beta,
            output_slots: node.outputs().len(),
        })
    }

    pub(in super::super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let mut inputs = vec![self.activation, self.param, self.param];
        if self.with_beta {
            inputs.push(self.activation);
        }
        let mut program = RegionProgram::new(inputs);
        let shifted = program.pointwise(0, 0, 1, self.activation);
        let positive = program.pointwise(51, shifted, 0, self.activation);
        let decay = program.pointwise(1, positive, 2, self.activation);
        let mut results = vec![decay];
        let mut output_shapes = vec![Some(shapes[0].clone())];
        if self.with_beta {
            results.push(program.pointwise(7, 3, 0, self.activation));
            output_shapes.push(Some(shapes[0].clone()));
        }
        output_shapes.resize(self.output_slots, None);
        let handle = program.compile_handle(backend, &results, "compile LinearAttentionGate")?;
        Ok(Box::new(LinearAttentionGateKernel {
            bound_inputs: shapes.len(),
            inner: super::super::DriftKernel {
                handle,
                output_shapes,
                input_shapes: shapes[..if self.with_beta { 4 } else { 3 }].to_vec(),
            },
        }))
    }
}

pub(super) struct LinearAttentionGateKernel {
    pub(super) bound_inputs: usize,
    pub(super) inner: super::super::DriftKernel,
}

impl Kernel for LinearAttentionGateKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.bound_inputs {
            return Err(EpError::KernelFailed(format!(
                "ML Drift LinearAttentionGate expected {} input slots, got {}",
                self.bound_inputs,
                inputs.len()
            )));
        }
        self.inner
            .execute(&inputs[..self.inner.input_shapes.len()], outputs)
    }
}

pub(super) struct RegionProgram {
    pub(super) inputs: Vec<[i32; 4]>,
    pub(super) constants: Vec<Option<f32>>,
    pub(super) nodes: Vec<RegionNode>,
}

impl RegionProgram {
    pub(super) fn new(inputs: Vec<[i32; 4]>) -> Self {
        let constants = vec![None; inputs.len()];
        Self {
            inputs,
            constants,
            nodes: Vec::new(),
        }
    }

    pub(super) fn constant(&mut self, value: f32) -> u32 {
        let id = self.inputs.len() as u32;
        self.inputs.push([1; 4]);
        self.constants.push(Some(value));
        id
    }

    pub(super) fn emit(
        &mut self,
        op: u32,
        left: u32,
        right: u32,
        output: [i32; 4],
        geometry: [i32; 8],
    ) -> u32 {
        let id = (self.inputs.len() + self.nodes.len()) as u32;
        self.nodes.push(RegionNode {
            node: DriftNode { op, left, right },
            output,
            geometry,
        });
        id
    }

    pub(super) fn pointwise(&mut self, op: u32, left: u32, right: u32, output: [i32; 4]) -> u32 {
        self.emit(op, left, right, output, [0; 8])
    }

    pub(super) fn normalize_rows(
        &mut self,
        x: u32,
        matrix: [i32; 4],
        epsilon: u32,
        one: u32,
        rms: bool,
    ) -> (u32, Option<u32>, u32) {
        let reduced = [matrix[0], matrix[1], matrix[2], 1];
        let mean = (!rms).then(|| self.pointwise(MEAN, x, 0, reduced));
        let centered = mean.map_or(x, |mean| self.pointwise(SUB_CODE, x, mean, matrix));
        let squared = self.pointwise(1, centered, centered, matrix);
        let variance = self.pointwise(MEAN, squared, 0, reduced);
        let stable = self.pointwise(0, variance, epsilon, reduced);
        let stdev = self.pointwise(8, stable, 0, reduced);
        let inverse = self.pointwise(2, one, stdev, reduced);
        let normalized = self.pointwise(1, centered, inverse, matrix);
        (normalized, mean, inverse)
    }

    pub(super) fn compile(
        &self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
        output: Vec<usize>,
        result: u32,
        action: &str,
    ) -> Result<Box<dyn Kernel>> {
        let handle = self.compile_handle(backend, &[result], action)?;
        Ok(Box::new(super::super::DriftKernel {
            handle,
            output_shapes: vec![Some(output)],
            input_shapes: shapes.to_vec(),
        }))
    }

    /// Defer compilation until first execution so constant weight/bias inputs
    /// reported via `set_constant_inputs` stay resident in GPU memory.
    pub(super) fn compile_resident(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
        output: Vec<usize>,
        result: u32,
    ) -> Box<dyn Kernel> {
        debug_assert!(self.constants.iter().all(Option::is_none));
        let dimensions = self.inputs.into_iter().map(RegionInput::float).collect();
        Box::new(RegionKernel {
            backend: Arc::clone(backend),
            dimensions,
            instructions: self.nodes,
            output_shapes: vec![output],
            output_slots: vec![result],
            input_shapes: shapes.to_vec(),
            constants: vec![false; shapes.len()],
            compiled: Mutex::new(None),
        })
    }

    pub(super) fn compile_handle(
        &self,
        backend: &Arc<Backend>,
        results: &[u32],
        action: &str,
    ) -> Result<crate::drift::HostExecutable> {
        let constants: Vec<_> = self
            .constants
            .iter()
            .map(|value| value.as_ref().map_or(std::ptr::null(), std::ptr::from_ref))
            .collect();
        let inputs: Vec<_> = self
            .inputs
            .iter()
            .copied()
            .map(RegionInput::float)
            .collect();
        // SAFETY: owned scalar constants stay live until compilation returns.
        unsafe { plan::compile(backend, &inputs, &constants, &self.nodes, results, action) }
    }
}
