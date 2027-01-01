use super::*;

#[derive(Clone, Copy)]
pub(super) enum ClipBound {
    Input(u32),
    Constant(f32),
}

pub(in super::super) struct Clip {
    pub(super) bounds: [Option<ClipBound>; 2],
    pub(super) inputs: Vec<[i32; 4]>,
    pub(super) slots: Vec<usize>,
    pub(super) shapes: Vec<Vec<usize>>,
}

impl Clip {
    pub(super) fn signature(
        node: &Node,
        opset: u64,
    ) -> Option<([Option<ClipBound>; 2], Vec<usize>)> {
        if node.op_type != "Clip"
            || !node.is_default_domain()
            || opset < 6
            || node.outputs().len() != 1
            || !node.inputs().first().is_some_and(Option::is_some)
        {
            return None;
        }
        let mut bounds = [None, None];
        let slots: Vec<_> = node
            .inputs()
            .iter()
            .enumerate()
            .filter_map(|(index, input)| input.is_some().then_some(index))
            .collect();
        if opset < 11 {
            if node.inputs().len() != 1 {
                return None;
            }
            for (name, value) in &node.attributes {
                let index = match name.as_str() {
                    "min" => 0,
                    "max" => 1,
                    _ => return None,
                };
                bounds[index] = Some(ClipBound::Constant(value.as_float()?));
            }
        } else {
            if node.inputs().len() > 3 || !node.attributes.is_empty() {
                return None;
            }
            for (runtime, &slot) in slots.iter().enumerate().skip(1) {
                bounds[slot - 1] = Some(ClipBound::Input(runtime as u32));
            }
        }
        Some((bounds, slots))
    }

    pub(in super::super) fn supports(
        node: &Node,
        opset: u64,
        shapes: &[nxrt_ir::Shape],
        types: &[DataType],
    ) -> bool {
        let Some((_, slots)) = Self::signature(node, opset) else {
            return false;
        };
        shapes.first().is_some_and(|data| data.len() <= 4)
            && slots.iter().enumerate().all(|(position, &slot)| {
                let shape = if shapes.len() == node.inputs().len() {
                    shapes.get(slot)
                } else {
                    shapes.get(position)
                };
                let dtype = if types.len() == node.inputs().len() {
                    types.get(slot)
                } else {
                    types.get(position)
                };
                dtype == Some(&DataType::Float32)
                    && shape.is_some_and(|shape| slot == 0 || shape.is_empty())
            })
    }

    pub(in super::super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let (bounds, slots) = Self::signature(node, opset)?;
        let selected: Vec<_> = if shapes.len() == node.inputs().len() {
            slots.iter().map(|&index| shapes[index].clone()).collect()
        } else if shapes.len() == slots.len() {
            shapes.to_vec()
        } else {
            return None;
        };
        if selected[1..].iter().any(|shape| !shape.is_empty()) {
            return None;
        }
        Some(Self {
            bounds,
            slots,
            inputs: selected
                .iter()
                .map(|shape| {
                    bhwc(
                        &shape
                            .iter()
                            .map(|&extent| extent.max(1))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Option<_>>()?,
            shapes: selected,
        })
    }

    pub(crate) fn new_graph(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let (bounds, slots) = Self::signature(node, opset)?;
        if shapes.len() != slots.len() || shapes[1..].iter().any(|shape| !shape.is_empty()) {
            return None;
        }
        Some(Self {
            bounds,
            slots,
            inputs: Vec::new(),
            shapes: shapes.to_vec(),
        })
    }

    pub(crate) fn emit_graph(
        &self,
        builder: &mut crate::drift::builder::Builder,
        inputs: &[crate::drift::builder::Value],
    ) -> Result<crate::drift::builder::Value> {
        use crate::binary_shader::BinaryShader;
        use crate::drift::builder::{Scalar, Tensor};
        let Some(input) = inputs.first() else {
            return Err(EpError::KernelFailed(
                "whole-graph Clip is missing its data input".into(),
            ));
        };
        let mut result = input.clone();
        for (operation, bound) in [BinaryShader::Maximum, BinaryShader::Minimum]
            .into_iter()
            .zip(self.bounds)
        {
            let Some(bound) = bound else { continue };
            let bound = match bound {
                ClipBound::Input(slot) => inputs.get(slot as usize).cloned().ok_or_else(|| {
                    EpError::KernelFailed("whole-graph Clip is missing a bound".into())
                })?,
                ClipBound::Constant(value) => {
                    builder.constant(Tensor::new([1; 4], Scalar::F32)?, &value.to_le_bytes())?
                }
            };
            result = emit_pointwise(builder, operation, &result, &bound)?;
        }
        Ok(result)
    }

    pub(in super::super) fn compile(self, backend: &Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let output = self.inputs[0];
        let mut program = RegionProgram::new(self.inputs);
        let bounds = self.bounds.map(|bound| {
            bound.map(|bound| match bound {
                ClipBound::Input(index) => index,
                ClipBound::Constant(value) => program.constant(value),
            })
        });
        let mut result = 0;
        for (op, bound) in [40, 41].into_iter().zip(bounds) {
            if let Some(bound) = bound {
                result = program.pointwise(op, result, bound, output);
            }
        }
        if result == 0 {
            result = program.pointwise(RESHAPE, 0, 0, output);
        }
        let inner = program.compile(
            backend,
            &self.shapes,
            self.shapes[0].clone(),
            result,
            "compile Clip",
        )?;
        Ok(Box::new(ClipKernel {
            inner,
            slots: self.slots,
        }))
    }
}

pub(super) struct ClipKernel {
    pub(super) inner: Box<dyn Kernel>,
    pub(super) slots: Vec<usize>,
}

impl Kernel for ClipKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if let (Some(input), [output]) = (inputs.first(), &*outputs)
            && input.shape.contains(&0)
            && input.shape == output.shape
            && input.dtype == DataType::Float32
            && output.dtype == DataType::Float32
            && !input.is_absent()
            && !output.is_absent()
        {
            return Ok(());
        }
        if inputs.len() == self.slots.len() {
            return self.inner.execute(inputs, outputs);
        }
        let selected = self
            .slots
            .iter()
            .map(|&index| inputs.get(index).copied())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                EpError::KernelFailed("ML Drift Clip inputs differ from the compiled bounds".into())
            })?;
        self.inner.execute(&selected, outputs)
    }
}

pub(in super::super) struct Activation {
    pub(super) inputs: Vec<[i32; 4]>,
    pub(super) output: Vec<usize>,
    pub(super) alpha: f32,
    pub(super) beta: Option<f32>,
    pub(super) piecewise: Option<u32>,
    pub(super) gamma: Option<f32>,
}

pub(super) fn emit_pointwise(
    builder: &mut crate::drift::builder::Builder,
    operation: crate::binary_shader::BinaryShader,
    input: &crate::drift::builder::Value,
    parameter: &crate::drift::builder::Value,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let shape = input.shape();
    if parameter
        .shape()
        .into_iter()
        .zip(shape)
        .any(|(p, d)| p != 1 && p != d)
    {
        return Err(EpError::KernelFailed(
            "incompatible pointwise parameter shape".into(),
        ));
    }
    let shader = operation.source(shape, parameter.shape(), shape);
    // SAFETY: parameter axes are singleton or match the data. Each output
    // vector uses the same checked geometry as the left operand.
    let values = unsafe {
        builder.shader(
            &shader,
            &[(c"left", input), (c"right", parameter)],
            &[(c"output", Tensor::new(shape, Scalar::F32)?)],
            None,
            None,
        )
    }?;
    Ok(values[0].clone())
}

impl Activation {
    pub(crate) fn piecewise_code(node: &Node, version: u64) -> Option<u32> {
        match node.op_type.as_str() {
            "LeakyRelu" if version >= 6 => Some(46),
            "PRelu" if version >= 7 => Some(46),
            "Elu" | "Selu" if version >= 6 => Some(47),
            "Celu" if version >= 12 => Some(48),
            "ThresholdedRelu" if version >= 10 => Some(49),
            _ => None,
        }
    }

    pub(crate) fn emit_piecewise(
        self,
        builder: &mut crate::drift::builder::Builder,
        inputs: &[crate::drift::builder::Value],
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Binary, Scalar, Tensor};
        use crate::lowering_binary::Operation;
        let Some(Operation::Shader(op)) = self
            .piecewise
            .and_then(|code| Operation::from_opcode(code).ok())
        else {
            return Err(EpError::KernelFailed("expected a piecewise shader".into()));
        };
        if inputs.len() != self.inputs.len()
            || inputs
                .iter()
                .zip(self.inputs)
                .any(|(v, shape)| v.shape() != shape)
        {
            return Err(EpError::KernelFailed("invalid activation layout".into()));
        }
        let scalar = Tensor::new([1; 4], Scalar::F32)?;
        let slope = match inputs.get(1) {
            Some(slope) => slope.clone(),
            None => builder.constant(scalar, &self.alpha.to_le_bytes())?,
        };
        let result = emit_pointwise(builder, op, &inputs[0], &slope)?;
        if let Some(gamma) = self.gamma {
            let scale = builder.constant(scalar, &gamma.to_le_bytes())?;
            builder.binary(Binary::Mul, &result, &scale)
        } else {
            Ok(result)
        }
    }

    pub(in super::super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.outputs().len() != 1
            || node.inputs().len() != shapes.len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let mut alpha = 1.0;
        let mut beta = None;
        let piecewise = Self::piecewise_code(node, opset);
        let mut gamma = None;
        match (node.op_type.as_str(), shapes) {
            ("SwiGLU", [x, y]) if opset >= 28 && x == y => {}
            ("HardSigmoid", [_]) if opset >= 6 => {
                alpha = 0.2;
                beta = Some(0.5);
            }
            ("PRelu", [input, slope])
                if piecewise.is_some()
                    && node.attributes.is_empty()
                    && slope.len() <= input.len()
                    && slope
                        .iter()
                        .rev()
                        .zip(input.iter().rev())
                        .all(|(slope, input)| *slope == 1 || slope == input) => {}
            ("PRelu", _) => return None,
            (op, [_]) if piecewise.is_some() => match op {
                "LeakyRelu" => alpha = 0.01,
                "Selu" => {
                    alpha = 1.6732632;
                    gamma = Some(1.050701);
                }
                _ => {}
            },
            _ => return None,
        }
        for (key, value) in &node.attributes {
            match key.as_str() {
                "alpha" => alpha = value.as_float()?,
                "beta" if beta.is_some() => beta = Some(value.as_float()?),
                "gamma" if gamma.is_some() => gamma = Some(value.as_float()?),
                _ => return None,
            }
        }
        if piecewise == Some(48) && !(alpha > 0. && alpha.is_finite()) {
            return None;
        }
        Some(Self {
            inputs: shapes
                .iter()
                .map(|shape| bhwc(shape))
                .collect::<Option<_>>()?,
            output: shapes[0].clone(),
            alpha,
            beta,
            piecewise,
            gamma,
        })
    }

    pub(in super::super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let output = self.inputs[0];
        let mut program = RegionProgram::new(self.inputs);
        if let Some(op) = self.piecewise {
            let alpha = if shapes.len() == 2 {
                1
            } else {
                program.constant(self.alpha)
            };
            let gamma = self.gamma.map(|value| program.constant(value));
            let activation = program.pointwise(op, 0, alpha, output);
            let result = gamma.map_or(activation, |gamma| {
                program.pointwise(1, activation, gamma, output)
            });
            return program.compile(
                backend,
                shapes,
                self.output,
                result,
                "compile piecewise activation",
            );
        }
        let alpha = (self.alpha != 1.).then(|| program.constant(self.alpha));
        let range = self.beta.map(|beta| {
            (
                program.constant(beta),
                program.constant(0.),
                program.constant(1.),
            )
        });
        let scaled = alpha.map_or(0, |alpha| program.pointwise(1, 0, alpha, output));
        let result = if let Some((beta, min, max)) = range {
            let shifted = program.pointwise(0, scaled, beta, output);
            let clamped = program.pointwise(40, shifted, min, output);
            program.pointwise(41, clamped, max, output)
        } else {
            let gate = program.pointwise(7, scaled, 0, output);
            let activated = program.pointwise(1, 0, gate, output);
            if shapes.len() == 2 {
                program.pointwise(1, activated, 1, output)
            } else {
                activated
            }
        };
        program.compile(backend, shapes, self.output, result, "compile activation")
    }
}

pub(in super::super) struct BiasGelu {
    pub(super) inputs: [[i32; 4]; 2],
}

impl BiasGelu {
    pub(in super::super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "BiasGelu"
            || node.domain() != "com.microsoft"
            || opset != 1
            || !node.attributes.is_empty()
            || !matches!(node.inputs(), [Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return None;
        }
        let [input, bias] = shapes else { return None };
        let [width] = bias.as_slice() else {
            return None;
        };
        if input.last()? != width {
            return None;
        }
        Some(Self {
            inputs: [bhwc(input)?, bhwc(bias)?],
        })
    }

    pub(in super::super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let output = self.inputs[0];
        let mut program = RegionProgram::new(self.inputs.into());
        let shifted = program.pointwise(0, 0, 1, output);
        let result = program.pointwise(38, shifted, shifted, output);
        program.compile(
            backend,
            shapes,
            shapes[0].clone(),
            result,
            "compile BiasGelu",
        )
    }
}

pub(in super::super) const HALF_CONV_OP: &str = "HalfConv";
