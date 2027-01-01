use super::*;

pub(in super::super) struct GemmOptions {
    pub trans_a: bool,
    pub trans_b: bool,
    pub alpha: f32,
    pub beta: f32,
}

impl GemmOptions {
    pub(in super::super) fn supports_shapes(
        &self,
        shapes: &[&nxrt_ir::Shape],
        version: u64,
    ) -> bool {
        let [a, b, bias @ ..] = shapes else {
            return false;
        };
        let Ok(axes) = nxrt_ir::gemm::GemmAxes::new(
            a.len(),
            b.len(),
            self.trans_a,
            self.trans_b,
            version >= nxrt_ir::gemm::ND_GEMM_OPSET,
        ) else {
            return false;
        };
        let y = axes.output_dims(a, b).copied().collect::<Vec<_>>();
        // Only reject contradictions visible before specialization. Recheck
        // exact shapes and broadcast strides before creating device commands.
        if a[axes.a_k]
            .as_static()
            .zip(b[axes.b_k].as_static())
            .is_some_and(|(x, w)| x != w)
        {
            return false;
        }
        if let [c] = bias {
            if !nxrt_ir::gemm::bias_broadcasts(c, &y, |d| d.as_static()) {
                return false;
            }
            if y.len() > 4 && self.beta != 0.0 && !crate::broadcast_fits_wire(&[&y, c]) {
                return false;
            }
        }
        shapes.iter().copied().chain([&y]).all(|dims| {
            crate::checked_dims(
                &dims
                    .iter()
                    .map(|d| d.as_static().unwrap_or(1))
                    .collect::<Vec<_>>(),
            )
            .is_some()
        })
    }

    pub(in super::super) fn parse(node: &Node, opset: u64) -> Option<Self> {
        if node.op_type != "Gemm"
            || !node.is_default_domain()
            || opset < 7
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || !matches!(node.outputs(), [Some(_)])
            || !matches!(
                node.inputs(),
                [Some(_), Some(_)] | [Some(_), Some(_), Some(_)]
            )
        {
            return None;
        }
        let mut trans_a = false;
        let mut trans_b = false;
        let mut alpha = 1.0;
        let mut beta = 1.0;
        let flag = |attribute: &Attribute| match attribute.as_int()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        };
        for (name, value) in &node.attributes {
            match name.as_str() {
                "transA" => trans_a = flag(value)?,
                "transB" => trans_b = flag(value)?,
                "alpha" => alpha = value.as_float()?,
                "beta" => beta = value.as_float()?,
                _ => return None,
            }
        }
        Some(Self {
            trans_a,
            trans_b,
            alpha,
            beta,
        })
    }
}

pub(in super::super) struct Gemm {
    pub(in super::super) inputs: Vec<[i32; 4]>,
    pub(in super::super) output: Vec<usize>,
    pub(in super::super) matrix: nxrt_ir::gemm::GemmGeometry,
    pub(in super::super) options: GemmOptions,
    pub(super) product: [i32; 4],
    pub(in super::super) result: [i32; 4],
}

impl Gemm {
    pub(in super::super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        use nxrt_ir::gemm::{GemmGeometry, ND_GEMM_OPSET, validate_bias};

        let options = GemmOptions::parse(node, opset)?;
        let [a, b, bias @ ..] = shapes else {
            return None;
        };
        if bias.len() > 1 || shapes.len() != node.inputs().len() {
            return None;
        }
        let matrix = GemmGeometry::new(
            a,
            b,
            options.trans_a,
            options.trans_b,
            opset >= ND_GEMM_OPSET,
        )
        .ok()?;
        let output: Vec<_> = matrix.axes.output_dims(a, b).copied().collect();
        // All batch axes share B. Bind them as one contiguous batch for
        // the product, then restore the broadcast strides needed by C.
        let product = bhwc(&[matrix.batch, matrix.m, matrix.n])?;
        let mut lhs = bhwc(&[matrix.batch, matrix.m, matrix.k])?;
        if matrix.axes.trans_a {
            lhs.swap(2, 3);
        }
        let mut inputs = vec![lhs, bhwc(b)?];
        let mut result = product;
        if let [c] = bias {
            validate_bias(c, &output).ok()?;
            if options.beta == 0.0 {
                inputs.push(bhwc(&[nxrt_ir::checked_numel(c)?])?);
            } else if output.len() <= 4 {
                result = bhwc(&output)?;
                inputs.push(bhwc(c)?);
            } else {
                let (_, ports, view) = crate::folded_broadcast(&[&output, c])?;
                result = view;
                inputs.push(ports[1]);
            }
        }
        Some(Self {
            inputs,
            output,
            matrix,
            options,
            product,
            result,
        })
    }

    pub(in super::super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let mut program = RegionProgram::new(self.inputs);
        let alpha = (self.options.alpha != 1.0).then(|| program.constant(self.options.alpha));
        let beta = (shapes.len() == 3 && self.options.beta != 0.0 && self.options.beta != 1.0)
            .then(|| program.constant(self.options.beta));
        let mut transpose = |index: u32| {
            let mut shape = program.inputs[index as usize];
            shape.swap(2, 3);
            program.emit(TRANSPOSE, index, 0, shape, [0, 1, 3, 2, 0, 0, 0, 0])
        };
        let a = if self.matrix.axes.trans_a {
            transpose(0)
        } else {
            0
        };
        let b = if self.options.trans_b {
            transpose(1)
        } else {
            1
        };
        let out = self.product;
        let mut result = program.emit(
            MATMUL,
            a,
            b,
            out,
            [
                self.matrix.batch as i32,
                1,
                self.matrix.m as i32,
                self.matrix.k as i32,
                self.matrix.n as i32,
                0,
                0,
                0,
            ],
        );
        if let Some(alpha) = alpha {
            result = program.pointwise(1, result, alpha, out);
        }
        if shapes.len() == 3 && self.options.beta != 0.0 {
            let bias = if let Some(beta) = beta {
                program.pointwise(1, 2, beta, program.inputs[2])
            } else {
                2
            };
            if self.result != out {
                result = program.pointwise(RESHAPE, result, 0, self.result);
            }
            result = program.pointwise(0, result, bias, self.result);
        }
        program.compile(backend, shapes, self.output, result, "compile Gemm")
    }
}

pub(in super::super) struct Variadic {
    pub(super) inputs: Vec<[i32; 4]>,
    pub(super) output: Vec<usize>,
    pub(super) operation: u32,
    pub(super) mean: bool,
}

impl Variadic {
    pub(in super::super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || opset < 8
            || !node.attributes.is_empty()
            || node.outputs().len() != 1
            || shapes.is_empty()
            || shapes.len() != node.inputs().len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let operation = match node.op_type.as_str() {
            "Sum" | "Mean" => 0,
            "Max" => 40,
            "Min" => 41,
            _ => return None,
        };
        let output = shapes.iter().try_fold(Vec::new(), |out, shape| {
            nxrt_ir::broadcast_shapes(&out, shape).ok()
        })?;
        bhwc(&output)?;
        Some(Self {
            inputs: shapes
                .iter()
                .map(|shape| bhwc(shape))
                .collect::<Option<_>>()?,
            output,
            operation,
            mean: node.op_type == "Mean",
        })
    }

    pub(in super::super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let mut program = RegionProgram::new(self.inputs);
        let denominator =
            (self.mean && shapes.len() > 1).then(|| program.constant(shapes.len() as f32));
        let output = bhwc(&self.output).ok_or_else(|| {
            EpError::KernelFailed(
                "ML Drift variadic output dimensions exceed backend capacity".into(),
            )
        })?;
        let mut result = 0;
        // Each instruction describes the intermediate pair's broadcast, which
        // may be smaller than the final variadic result.
        let mut partial = program.inputs[0];
        for input in 1..shapes.len() {
            partial = super::super::lowering_binary::broadcast_output(partial, program.inputs[input])
                .map_err(|axis| {
                    EpError::KernelFailed(format!(
                        "ML Drift variadic input {input} cannot broadcast at BHWC axis {axis}; use compatible dimensions"
                    ))
                })?;
            result = program.pointwise(self.operation, result, input as u32, partial);
        }
        if let Some(denominator) = denominator {
            result = program.pointwise(2, result, denominator, output);
        } else if shapes.len() == 1 {
            result = program.pointwise(RESHAPE, 0, 0, output);
        }
        program.compile(
            backend,
            shapes,
            self.output,
            result,
            "compile variadic operation",
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NormKind {
    Layer,
    Rms,
    Instance,
    Group,
    Batch,
}
