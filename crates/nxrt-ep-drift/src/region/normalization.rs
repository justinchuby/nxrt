use super::*;

pub(in super::super) struct Normalization {
    pub(super) kind: NormKind,
    pub(super) inputs: Vec<[i32; 4]>,
    pub(super) output: Vec<usize>,
    pub(super) matrix: [i32; 4],
    pub(super) channel_shape: [i32; 4],
    pub(super) grouped_affine: Option<[i32; 4]>,
    pub(super) stats_shape: Option<Vec<usize>>,
    pub(super) output_count: usize,
    pub(super) epsilon: f32,
}

impl Normalization {
    pub(crate) fn group_matrix(&self) -> Option<[i32; 4]> {
        (self.kind == NormKind::Group && self.grouped_affine.is_none()).then_some(self.matrix)
    }

    pub(crate) fn batch_parameters(&self) -> Option<([i32; 4], f32)> {
        (self.kind == NormKind::Batch).then_some((self.channel_shape, self.epsilon))
    }

    pub(crate) const BATCH_PORTS: [&'static std::ffi::CStr; 5] =
        [c"src", c"gain", c"bias", c"mean", c"variance"];

    /// The logical channel is axis one. Right-aligned BHWC storage puts
    /// that axis in the vector lanes for NC, x for NCW and y for NCHW.
    pub(crate) fn batch_shader(&self) -> Option<String> {
        if self.kind != NormKind::Batch {
            return None;
        }
        let read = |name: &str| match self.output.len() {
            2 => format!("args.{name}.Read(0,0,s,0)"),
            rank => {
                let channel = if rank == 3 { "x" } else { "y" };
                format!("ucl::Init<float4>(args.{name}.Read(0,0,{channel}/4,0)[{channel}%4])")
            }
        };
        let [gain, bias, mean, variance] = ["gain", "bias", "mean", "variance"].map(read);
        let epsilon = self.epsilon.to_bits();
        Some(format!(
            r#"
MAIN_FUNCTION($0) {{
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || s >= args.output.Slices()) return;
  float4 eps = ucl::Init<float4>(ucl::Reinterpret<uint, float>(0x{epsilon:08x}u));
  float4 centered = args.src.Read(x,y,s,b) - {mean};
  float4 normalized = centered / sqrt({variance} + eps);
  // The backend derives a variable name from the write operand when
  // linking a following elementwise operation.
  float4 result = normalized * {gain} + {bias};
  args.output.Write(result, x,y,s,b);
}}
"#
        ))
    }

    pub(in super::super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let simplified = node.op_type == "SimplifiedLayerNormalization";
        let kind = match node.op_type.as_str() {
            "LayerNormalization" if opset >= 17 => NormKind::Layer,
            "RMSNormalization" if opset >= 23 => NormKind::Rms,
            "SimplifiedLayerNormalization" if opset >= 1 => NormKind::Rms,
            "InstanceNormalization" if opset >= 6 => NormKind::Instance,
            "GroupNormalization" if opset >= 18 => NormKind::Group,
            "BatchNormalization" if opset >= 7 => NormKind::Batch,
            _ => return None,
        };
        let domain_ok =
            node.is_default_domain() || (simplified && node.domain() == "com.microsoft");
        let output_ok = matches!(node.outputs(), [Some(_)])
            || (simplified && matches!(node.outputs(), [Some(_), _]));
        if !domain_ok
            || !output_ok
            || shapes.len() != node.inputs().len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        if !match kind {
            NormKind::Layer => matches!(shapes.len(), 2 | 3),
            NormKind::Rms => shapes.len() == 2,
            NormKind::Instance | NormKind::Group => shapes.len() == 3,
            NormKind::Batch => shapes.len() == 5,
        } {
            return None;
        }
        let [input, params @ ..] = shapes else {
            return None;
        };
        let mut axis = -1;
        let mut epsilon = 1e-5;
        let mut groups = None;
        for (name, value) in &node.attributes {
            match name.as_str() {
                "axis" if matches!(kind, NormKind::Layer | NormKind::Rms) => {
                    axis = value.as_int()?
                }
                "epsilon" => epsilon = value.as_float()?,
                "num_groups" if kind == NormKind::Group => {
                    groups = usize::try_from(value.as_int()?)
                        .ok()
                        .filter(|&groups| groups != 0);
                }
                "stash_type"
                    if kind == NormKind::Group && opset >= 21 && value.as_int() == Some(1) => {}

                "stash_type"
                    if matches!(kind, NormKind::Layer | NormKind::Rms)
                        && value.as_int() == Some(1) => {}
                "training_mode" if kind == NormKind::Batch && value.as_int() == Some(0) => {}
                "spatial" if kind == NormKind::Batch && opset < 9 && value.as_int() == Some(1) => {}
                "momentum" if kind == NormKind::Batch => {
                    value.as_float()?;
                }
                _ => return None,
            }
        }
        if !epsilon.is_finite() || epsilon < 0.0 {
            return None;
        }
        let inputs = shapes
            .iter()
            .map(|shape| bhwc(shape))
            .collect::<Option<Vec<_>>>()?;
        use nxrt_ir::gemm::{checked_elements, validate_bias};
        let mut channel_shape = [1; 4];
        let mut grouped_affine = None;
        let mut stats_shape = None;
        let matrix = if kind == NormKind::Group {
            let [batch, channels, spatial @ ..] = input.as_slice() else {
                return None;
            };
            let groups = groups?;
            if spatial.is_empty() || !channels.is_multiple_of(groups) {
                return None;
            }
            let affine_extent = if opset < 21 { groups } else { *channels };
            if params.iter().any(|shape| shape != &[affine_extent]) {
                return None;
            }
            let width = (channels / groups).checked_mul(checked_elements(spatial)?)?;
            if opset < 21 {
                grouped_affine = Some(bhwc(&[*batch, groups, width])?);
                channel_shape = bhwc(&[groups, 1])?;
            } else {
                channel_shape[5 - input.len()] = i32::try_from(*channels).ok()?;
            }
            bhwc(&[batch.checked_mul(groups)?, width])?
        } else if matches!(kind, NormKind::Batch | NormKind::Instance) {
            let [_, channels, spatial @ ..] = input.as_slice() else {
                return None;
            };
            if params.iter().any(|shape| shape != &[*channels])
                || (kind == NormKind::Instance && spatial.is_empty())
            {
                return None;
            }
            channel_shape[5 - input.len()] = i32::try_from(*channels).ok()?;
            bhwc(&[checked_elements(&input[..2])?, checked_elements(spatial)?])?
        } else {
            let axis = nxrt_ir::squeeze::normalize_axes(&[axis], input.len()).ok()?[0];
            let (outer, inner) = input.split_at(axis);
            if simplified && node.outputs().get(1).is_some_and(Option::is_some) {
                let mut reduced = input.clone();
                reduced[axis..].fill(1);
                stats_shape = Some(reduced);
            }
            for param in params {
                validate_bias(param, input).ok()?;
            }
            bhwc(&[checked_elements(outer)?, checked_elements(inner)?])?
        };
        Some(Self {
            kind,
            epsilon,
            matrix,
            channel_shape,
            grouped_affine,
            stats_shape,
            output_count: node.outputs().len(),
            inputs,
            output: input.clone(),
        })
    }

    pub(in super::super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let out = self.inputs[0];
        if backend.builder_api.supports_shader()
            && let Some(source) = self.batch_shader()
        {
            let mut builder = builder::Builder::new(&backend.builder_api)?;
            let ports = Self::BATCH_PORTS
                .into_iter()
                .zip(&self.inputs)
                .map(|(name, &shape)| Ok((name, builder.float_input(shape)?)))
                .collect::<Result<Vec<_>>>()?;
            let result = builder.named_shader(ports, out, &source)?;
            return Ok(Box::new(super::super::DriftKernel {
                handle: builder.finish(&[result])?,
                output_shapes: vec![Some(self.output)],
                input_shapes: shapes.to_vec(),
            }));
        }
        let affine_shape = self.grouped_affine.unwrap_or(out);
        let mut program = RegionProgram::new(self.inputs);
        let epsilon = program.constant(self.epsilon);
        let mut stats = None;
        let normalized = if self.kind == NormKind::Batch {
            let mean = program.pointwise(RESHAPE, 3, 0, self.channel_shape);
            let variance = program.pointwise(RESHAPE, 4, 0, self.channel_shape);
            let centered = program.pointwise(SUB_CODE, 0, mean, out);
            let stable = program.pointwise(0, variance, epsilon, self.channel_shape);
            let stdev = program.pointwise(8, stable, 0, self.channel_shape);
            program.pointwise(2, centered, stdev, out)
        } else {
            let numerator = program.constant(1.0);
            let x = program.pointwise(RESHAPE, 0, 0, self.matrix);
            let (normalized, _, reciprocal) = program.normalize_rows(
                x,
                self.matrix,
                epsilon,
                numerator,
                self.kind == NormKind::Rms,
            );
            if let Some(shape) = &self.stats_shape {
                let stats_dims = bhwc(shape).ok_or_else(|| {
                    EpError::KernelFailed(
                        "ML Drift normalization statistic shape exceeds backend capacity".into(),
                    )
                })?;
                stats = Some(program.pointwise(RESHAPE, reciprocal, 0, stats_dims));
            }
            program.pointwise(RESHAPE, normalized, 0, affine_shape)
        };
        let channel_params = matches!(
            self.kind,
            NormKind::Batch | NormKind::Instance | NormKind::Group
        );
        let scale = if channel_params {
            program.pointwise(RESHAPE, 1, 0, self.channel_shape)
        } else {
            1
        };
        let scaled = program.pointwise(1, normalized, scale, affine_shape);
        let result = if shapes.len() >= 3 {
            let bias = if channel_params {
                program.pointwise(RESHAPE, 2, 0, self.channel_shape)
            } else {
                2
            };
            program.pointwise(0, scaled, bias, affine_shape)
        } else {
            scaled
        };
        let result = if affine_shape != out {
            program.pointwise(RESHAPE, result, 0, out)
        } else {
            result
        };
        if self.output_count == 1 {
            return program.compile(
                backend,
                shapes,
                self.output,
                result,
                "compile normalization",
            );
        }
        let results: Vec<_> = std::iter::once(result).chain(stats).collect();
        let handle = program.compile_handle(backend, &results, "compile normalization")?;
        Ok(Box::new(super::super::DriftKernel {
            handle,
            output_shapes: vec![Some(self.output), self.stats_shape],
            input_shapes: shapes.to_vec(),
        }))
    }
}

pub(in super::super) struct SkipNormalization {
    pub(super) rms: bool,
    pub(super) epsilon: f32,
    pub(super) slots: Vec<usize>,
    pub(super) slot_count: usize,
    pub(super) shapes: Vec<Vec<usize>>,
    pub(super) inputs: Vec<[i32; 4]>,
    pub(super) output_shapes: Vec<Option<Vec<usize>>>,
    pub(super) matrix: [i32; 4],
    pub(super) reduced: [i32; 4],
}

impl SkipNormalization {
    pub(in super::super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let rms = match node.op_type.as_str() {
            "SkipLayerNormalization" => false,
            "SkipSimplifiedLayerNormalization" => true,
            _ => return None,
        };
        if node.domain() != "com.microsoft"
            || opset != 1
            || !(3..=if rms { 4 } else { 5 }).contains(&node.inputs().len())
            || node.inputs()[..3].iter().any(Option::is_none)
            || !(1..=4).contains(&node.outputs().len())
            || node.outputs()[0].is_none()
            || node.attributes.keys().any(|key| key != "epsilon")
        {
            return None;
        }
        let epsilon = match node.attr("epsilon") {
            Some(value) => value.as_float()?,
            None if rms => 1e-5,
            None => 1e-12,
        };
        if !epsilon.is_finite() || epsilon < 0.0 {
            return None;
        }
        let slots: Vec<_> = node
            .inputs()
            .iter()
            .enumerate()
            .filter_map(|(slot, value)| value.is_some().then_some(slot))
            .collect();
        let shapes = if shapes.len() == node.inputs().len() {
            slots
                .iter()
                .map(|&slot| shapes[slot].clone())
                .collect::<Vec<_>>()
        } else if shapes.len() == slots.len() {
            shapes.to_vec()
        } else {
            return None;
        };
        let [activation, skip, params @ ..] = shapes.as_slice() else {
            return None;
        };
        let (&width, outer) = activation.split_last()?;
        if (rms && nxrt_ir::broadcast_shapes(activation, skip).ok()? != *activation)
            || (!rms && skip != activation)
            || params
                .iter()
                .any(|shape| nxrt_ir::checked_numel(shape) != Some(width))
            || (rms && params.iter().any(|shape| shape.as_slice() != [width]))
        {
            return None;
        }
        let matrix = bhwc(&[nxrt_ir::checked_numel(outer)?, width])?;
        let mut stats_shape = outer.to_vec();
        stats_shape.push(1);
        let reduced = bhwc(&stats_shape)?;
        let mut inputs = shapes
            .iter()
            .map(|shape| bhwc(shape))
            .collect::<Option<Vec<_>>>()?;
        // The skip-layer schema treats affine inputs as dense hidden vectors.
        for input in &mut inputs[2..] {
            *input = bhwc(&[width])?;
        }
        let output_shapes = node
            .outputs()
            .iter()
            .enumerate()
            .map(|(slot, value)| {
                value.map(|_| {
                    if matches!(slot, 0 | 3) {
                        activation.clone()
                    } else {
                        stats_shape.clone()
                    }
                })
            })
            .collect();
        Some(Self {
            rms,
            epsilon,
            slots,
            slot_count: node.inputs().len(),
            shapes,
            inputs,
            output_shapes,
            matrix,
            reduced,
        })
    }

    pub(in super::super) fn supports(&self, dtypes: &[DataType]) -> bool {
        if dtypes.len() == self.slot_count {
            self.slots
                .iter()
                .all(|&slot| dtypes[slot] == DataType::Float32)
        } else {
            dtypes.len() == self.slots.len()
                && dtypes.iter().all(|&dtype| dtype == DataType::Float32)
        }
    }

    pub(in super::super) fn compile(self, backend: &Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let out = self.inputs[0];
        let mut program = RegionProgram::new(self.inputs);
        let epsilon = program.constant(self.epsilon);
        let one = program.constant(1.0);
        let zero = program.constant(0.0);
        let position = |slot| {
            self.slots
                .iter()
                .position(|&input| input == slot)
                .map(|i| i as u32)
        };
        let residual = program.pointwise(0, 0, 1, out);
        let bias = position(if self.rms { 3 } else { 4 });
        let residual = if !self.rms || bias.is_some() {
            program.pointwise(0, residual, bias.unwrap_or(zero), out)
        } else {
            residual
        };
        let data = program.pointwise(RESHAPE, residual, 0, self.matrix);
        let (normalized, mean, inverse) =
            program.normalize_rows(data, self.matrix, epsilon, one, self.rms);
        let normalized = program.pointwise(RESHAPE, normalized, 0, out);
        let scaled = program.pointwise(1, normalized, 2, out);
        let result = if let Some(beta) = (!self.rms).then(|| position(3)).flatten() {
            program.pointwise(0, scaled, beta, out)
        } else {
            scaled
        };
        let results = self
            .output_shapes
            .iter()
            .enumerate()
            .filter_map(|(slot, shape)| {
                shape.as_ref().map(|_| match slot {
                    0 => result,
                    1 => match mean {
                        Some(mean) => program.pointwise(RESHAPE, mean, 0, self.reduced),
                        None => program.pointwise(EXPAND, zero, 0, self.reduced),
                    },
                    2 => program.pointwise(RESHAPE, inverse, 0, self.reduced),
                    _ => residual,
                })
            })
            .collect::<Vec<_>>();
        let handle = program.compile_handle(backend, &results, "compile skip normalization")?;
        Ok(Box::new(SkipNormalizationKernel {
            slots: self.slots,
            slot_count: self.slot_count,
            inner: super::super::DriftKernel {
                handle,
                output_shapes: self.output_shapes,
                input_shapes: self.shapes,
            },
        }))
    }
}

pub(super) struct SkipNormalizationKernel {
    pub(super) slots: Vec<usize>,
    pub(super) slot_count: usize,
    pub(super) inner: super::super::DriftKernel,
}

impl Kernel for SkipNormalizationKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() == self.slots.len() {
            return self.inner.execute(inputs, outputs);
        }
        if inputs.len() != self.slot_count
            || inputs
                .iter()
                .enumerate()
                .any(|(slot, input)| !self.slots.contains(&slot) && !input.is_absent())
        {
            return Err(EpError::KernelFailed(
                "ML Drift skip normalization input slots differ from the compiled signature".into(),
            ));
        }
        let present: Vec<_> = self.slots.iter().map(|&slot| inputs[slot]).collect();
        self.inner.execute(&present, outputs)
    }
}
