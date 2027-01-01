use super::*;

#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub(super) enum Operation {
    Multi(multi::Group),
    Linear(Format),
    Activated {
        format: Format,
        activation: crate::lower::Activation,
        bias: bool,
        hidden: Option<usize>,
    },
    Half,
    Dense,
    SwiGlu {
        hidden: usize,
        formats: [Format; 3],
    },
}

impl Operation {
    pub(super) fn weight_slot(&self, bank: usize) -> usize {
        if matches!(self, Self::Multi(_)) {
            multi::weight_slot(bank)
        } else {
            1 + bank
        }
    }
    pub(super) fn bank_count(&self) -> usize {
        match self {
            Self::Activated { bias, hidden, .. } => {
                1 + usize::from(*bias) + usize::from(hidden.is_some())
            }
            Self::Half | Self::Dense => 1,
            _ => self.packed_formats().len(),
        }
    }
    pub(super) fn packed_formats(&self) -> &[Format] {
        match self {
            Self::Half | Self::Dense => &[],
            Self::Multi(group) => &group.formats,
            Self::Linear(f) | Self::Activated { format: f, .. } => std::slice::from_ref(f),
            Self::SwiGlu { formats, .. } => formats,
        }
    }
}

#[derive(Clone)]
pub(super) struct Region {
    pub(super) rows: usize,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) op: Operation,
}

// The compiler requires aligned IOSurface row starts. Reinterpret the
// contiguous sequence at the MIL boundary without changing element order,
// adding padding, or copying through another Host buffer.
pub(super) fn output_layout(rows: usize, width: usize) -> Option<[usize; 2]> {
    const LANE: usize = ane::DataType::Float32.aligned_row_stride(1);
    if width.is_multiple_of(LANE) {
        return Some([rows, width]);
    }
    let count = rows.checked_mul(width)?;
    (count.is_multiple_of(LANE) && count / LANE <= i32::MAX as usize)
        .then_some([count / LANE, LANE])
}

impl Region {
    pub(super) fn output_widths(&self) -> &[usize] {
        match &self.op {
            Operation::Multi(group) => &group.widths,
            _ => std::slice::from_ref(&self.n),
        }
    }

    // Charge only transfers incremental to host work. Head packing replaces
    // the host transpose, but still counts as a physical staged write. RMS writes
    // straight into the input surface. Residual and bias additions consume
    // their output surfaces during work shared with the host path.
    pub(super) fn staged_width(&self, node: &Node) -> usize {
        let output = match &self.op {
            Operation::Multi(group) => group.staged_width(node),
            _ => self.n,
        };
        match node.op_type.as_str() {
            norm::OP => 0,
            norm::LINEAR | norm::SWIGLU | norm::MULTI => output,
            residual::LINEAR if node.attr(heads::HEADS).is_some() => 0,
            residual::OP | residual::LINEAR => self.k,
            _ => self.k + output,
        }
    }

    pub(super) fn parameters(&self) -> usize {
        match self.op {
            Operation::Multi(_) | Operation::Linear(_) | Operation::Half | Operation::Dense => {
                self.k * self.n
            }
            Operation::Activated { bias, hidden, .. } => {
                hidden.unwrap_or(self.n)
                    * (self.k + usize::from(bias) + if hidden.is_some() { self.n } else { 0 })
            }
            Operation::SwiGlu { hidden, .. } => hidden * (2 * self.k + self.n),
        }
    }
    pub(super) fn max_width(&self) -> usize {
        let width = self.k.max(self.n);
        match self.op {
            Operation::Multi(_) | Operation::Linear(_) | Operation::Half | Operation::Dense => {
                width
            }
            Operation::Activated { hidden, .. } => width.max(hidden.unwrap_or(0)),
            Operation::SwiGlu { hidden, .. } => width.max(hidden),
        }
    }
    pub(super) fn half_shape(node: &Node) -> Option<[usize; 2]> {
        let ([n, k], dtype) = half_metadata(node).ok()?;
        (dtype == DataType::Float16
            && half_output_dtype(node).ok()? == DataType::Float32
            && n.max(k) <= MAX_CHANNELS
            && k.is_multiple_of(ane::DataType::Float32.aligned_row_stride(1))
            && node
                .attributes
                .keys()
                .all(|a| matches!(a.as_str(), "shape" | "weight_dtype" | "output_dtype")))
        .then_some([n, k])
    }

    pub(super) fn parse(node: &Node, shapes: &[Vec<usize>]) -> Option<Self> {
        if chain::matches(node) {
            return chain::parse(node, shapes);
        }
        if let Some(bias) = dense_projection(node) {
            let [x, w, rest @ ..] = shapes else {
                return None;
            };
            if (node.op_type == "Gemm" && x.len() != 2) || x.is_empty() {
                return None;
            }
            let &[k, n] = w.as_slice() else { return None };
            if (bias && !matches!(rest,[b] if b.as_slice()==[n])) || (!bias && !rest.is_empty()) {
                return None;
            }
            let rows = packed::activation_rows(x, k)?;
            if k == 0
                || n == 0
                // At the channel limit the compiler can reject the
                // transposed FP32 input stride even for a single bank.
                || k >= MAX_CHANNELS
                || n > MAX_CHANNELS
                || !k.is_multiple_of(ane::DataType::Float32.aligned_row_stride(1))
                || rows == 0
                || rows > i32::MAX as usize
            {
                return None;
            }
            rows.checked_mul(k.max(n))?.checked_mul(4)?;
            k.checked_mul(n)?.checked_mul(4)?;
            return Some(Self {
                rows,
                k,
                n,
                op: Operation::Dense,
            });
        }
        if node.domain() == nxrt_ir::RUNTIME_DOMAIN && node.op_type == HALF_OP {
            let [x, w] = shapes else {
                return None;
            };
            let [n, k] = Self::half_shape(node)?;
            let rows = packed::activation_rows(x, k)?;
            if w.as_slice() != [n, k] || rows == 0 || rows > i32::MAX as usize {
                return None;
            }
            rows.checked_mul(k.max(n))?.checked_mul(4)?;
            return Some(Self {
                rows,
                k,
                n,
                op: Operation::Half,
            });
        }
        if node.domain() == nxrt_ir::RUNTIME_DOMAIN && node.op_type == multi::OP {
            return multi::Group::parse(node, shapes);
        }
        if node.domain() == nxrt_ir::RUNTIME_DOMAIN && node.op_type == "BlockQuantizedMatMul" {
            let (rows, k, n, format) = packed::matrix(node, shapes)?;
            let activation = packed::epilogue(node)?;
            nxrt_quantization::validate_gguf_format(format).ok()?;
            if rows == 0 || rows > i32::MAX as usize || k.max(n) > MAX_CHANNELS {
                return None;
            }
            rows.checked_mul(k.max(n))?.checked_mul(4)?;
            return Some(Self {
                rows,
                k,
                n,
                op: if let Some(activation) = activation {
                    Operation::Activated {
                        format,
                        activation,
                        bias: shapes.len() == 3,
                        hidden: None,
                    }
                } else if shapes.len() == 3 {
                    Operation::Multi(multi::Group::biased(format, n))
                } else {
                    Operation::Linear(format)
                },
            });
        }
        if let Some(count) = residual::projection_inputs(node) {
            return Self::parse(&residual::plain(node), shapes.get(..count)?);
        }
        if node.domain() != nxrt_ir::RUNTIME_DOMAIN
            || node.op_type != "BlockQuantizedSwiGLU"
            || !(4..=7).contains(&node.inputs().len())
            || node.inputs()[4..].iter().any(Option::is_some)
            || node.outputs().len() != 1
            || !node.attributes.keys().all(|a| {
                matches!(
                    a.as_str(),
                    "K" | "N"
                        | "N_ff"
                        | "formats"
                        | "has_down"
                        | "activation_arithmetic"
                        | "block_layout_version"
                        | "_nxrt_stream_decoded_rows"
                )
            })
            || node
                .attr("block_layout_version")
                .is_some_and(|a| a.as_int() != Some(1))
            || nxrt_ir::packed_arithmetic::ActivationArithmetic::from_node(node).ok()?
                != nxrt_ir::packed_arithmetic::ActivationArithmetic::Float32
        {
            return None;
        }
        if let Some(a) = node.attr("has_down")
            && a.as_int() != Some(1)
        {
            return None;
        }
        let dim = |name| {
            usize::try_from(node.attr(name)?.as_int()?)
                .ok()
                .filter(|&x| x > 0)
        };
        let (k, hidden, n) = (dim("K")?, dim("N_ff")?, dim("N")?);
        let [x, gate, up, down, ..] = shapes else {
            return None;
        };
        let (&last, prefix) = x.split_last()?;
        if last != k {
            return None;
        }
        let rows = prefix.iter().try_fold(1usize, |p, d| p.checked_mul(*d))?;
        if rows == 0 || rows > i32::MAX as usize {
            return None;
        }
        let Attribute::Strings(names) = node.attr("formats")? else {
            return None;
        };
        let mut formats = Vec::new();
        for (name, (shape, width, depth)) in
            names
                .iter()
                .zip([(gate, hidden, k), (up, hidden, k), (down, n, hidden)])
        {
            let format = Format::parse(std::str::from_utf8(name).ok()?)?;
            nxrt_quantization::validate_gguf_format(format).ok()?;
            let (block, bytes) = format.block();
            if !depth.is_multiple_of(block) || shape.as_slice() != [width, depth / block, bytes] {
                return None;
            }
            formats.push(format);
        }
        if names.len() != 3 {
            return None;
        }
        hidden
            .checked_mul(k.checked_mul(2)?.checked_add(n)?)?
            .checked_mul(4)?;
        rows.checked_mul(k.max(n).max(hidden))?.checked_mul(4)?;
        Some(Self {
            rows,
            k,
            n,
            op: Operation::SwiGlu {
                hidden,
                formats: formats.try_into().ok()?,
            },
        })
    }
    pub(super) fn compile(
        &self,
        shared: &SharedProgram,
        counters: &Counters,
    ) -> Result<Vec<Arc<Procedure>>> {
        let weights = &shared.banks;
        let tile = shared.tile;
        let decode = shared.decode;
        let blockwise = shared.blockwise;
        let pair = shared.pairing.is_some();
        // Paired calls wait with partial inputs and bypass the group lock.
        if pair && shared.surfaces.is_some() {
            return Err(error(
                "paired ANE requests require private surfaces; use a worker pool",
            ));
        }
        let g = ane::Graph::new();
        let formats = self.op.packed_formats();
        if weights.len() != self.op.bank_count() {
            return Err(error(
                "ANE projection weight count mismatch; rebuild the session",
            ));
        }
        // A wide linear down projection can exceed the ANE compiler's
        // convolution stride range. Split the contraction, keeping each pair
        // of gate/up rows and its down columns in the same ANE program.
        let constant = |i: usize,
                        rows: std::ops::Range<usize>,
                        cols: std::ops::Range<usize>,
                        shape: [usize; 2]| {
            let dims = [rows.len(), cols.len()];
            if blockwise && formats[i] == Format::Q4_0 {
                let (codes, scales) = signed_slice(&weights[i], shape, rows, cols)?;
                let config = ane::BlockwiseQuantization::new(
                    ane::WeightDataType::Int4,
                    &scales,
                    [dims[0], dims[1] / 32],
                );
                return g.blockwise_weights(&codes, dims, &config).map_err(error);
            }
            let packed = decode_slice(formats[i], &weights[i], shape, rows, cols)
                .map_err(|e| error(format!("projection bank {i} {shape:?}: {e}")))?;
            g.constant_with_bytes(bytemuck::cast_slice(&packed), dims, ane::DataType::Float16)
                .map_err(error)
        };
        enum Constants {
            Linear(Vec<ane::Tensor>),
            SwiGlu {
                banks: Vec<(ane::Tensor, ane::Tensor, ane::Tensor)>,
                half: ane::Tensor,
                one: ane::Tensor,
            },
        }
        let half_weight = |bytes: &[u8], n: usize, k: usize| {
            if bytes.len() != n * k * 2 {
                return Err(error(format!(
                    "expected {} bytes for FP16 projection [{n},{k}], got {}. Check initializer storage",
                    n * k * 2,
                    bytes.len()
                )));
            }
            g.constant_with_bytes(bytes, [n, k], ane::DataType::Float16)
                .map_err(error)
        };
        let mut down = None;
        let schedule = shared.compiled.split.as_ref().map(|split| split.schedule);
        let split_columns = matches!(schedule, Some(parallel::Schedule::Outputs(_)))
            && self.output_widths().len() == 1;
        let halves = [self.n / 2; 2];
        let contraction = matches!(schedule, Some(parallel::Schedule::Contraction));
        let partials = [self.n; 2];
        let physical = if contraction {
            &partials[..]
        } else if split_columns {
            &halves[..]
        } else {
            self.output_widths()
        };
        let constants = match self.op {
            Operation::Multi(_) if split_columns => Constants::Linear(vec![
                constant(0, 0..self.n / 2, 0..self.k, [self.n, self.k])?,
                constant(0, self.n / 2..self.n, 0..self.k, [self.n, self.k])?,
            ]),
            Operation::Multi(ref group) => Constants::Linear(
                group
                    .widths
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| constant(i, 0..n, 0..self.k, [n, self.k]))
                    .collect::<Result<_>>()?,
            ),
            Operation::Dense => {
                let width = if split_columns { self.n / 2 } else { self.n };
                let mut tensors = Vec::new();
                for start in (0..self.n).step_by(width) {
                    let data = dense_columns(&weights[0], self.k, self.n, start..start + width)?;
                    tensors.push(half_weight(bytemuck::cast_slice(&data), width, self.k)?);
                }
                Constants::Linear(tensors)
            }
            Operation::Half => Constants::Linear(vec![half_weight(&weights[0], self.n, self.k)?]),
            Operation::Activated {
                hidden: Some(hidden),
                bias,
                ..
            } => {
                down = Some(half_weight(
                    &weights[1 + usize::from(bias)],
                    self.n,
                    hidden,
                )?);
                Constants::Linear(vec![constant(0, 0..hidden, 0..self.k, [hidden, self.k])?])
            }
            Operation::Linear(_) | Operation::Activated { .. } => {
                Constants::Linear(vec![constant(0, 0..self.n, 0..self.k, [self.n, self.k])?])
            }
            Operation::SwiGlu { hidden, .. } => {
                let mut banks = Vec::new();
                for range in hidden_slices(hidden, formats[2]) {
                    let gate = constant(0, range.clone(), 0..self.k, [hidden, self.k])?;
                    let up = constant(1, range.clone(), 0..self.k, [hidden, self.k])?;
                    let down = constant(2, 0..self.n, range, [self.n, hidden])?;
                    banks.push((gate, up, down));
                }
                let half = g.constant(&[0.5], [1, 1]).map_err(error)?;
                let one = g.constant(&[1.], [1, 1]).map_err(error)?;
                Constants::SwiGlu { banks, half, one }
            }
        };
        // Retain immutable bias in the program key. Materialize it once,
        // before the activation, including for constexpr Q4 weights.
        let bias = if matches!(self.op, Operation::Activated { bias: true, .. }) {
            let width = match self.op {
                Operation::Activated {
                    hidden: Some(hidden),
                    ..
                } => hidden,
                _ => self.n,
            };
            if weights[1].len() != width * 4 {
                return Err(error(
                    "invalid packed activation bias. Supply one F32 value per output channel",
                ));
            }
            let values: Vec<_> = weights[1]
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().expect("four bytes")))
                .collect();
            Some(g.constant(&values, [width]).map_err(error)?)
        } else {
            None
        };
        let exact = shared.exact_prefill;
        let widths = exact
            .into_iter()
            .flat_map(|s| s.widths().map(|w| w.get()))
            .chain(procedure_widths(tile, decode).take_while(|_| exact.is_none()))
            .chain(pair.then_some(2));
        let mut feeds = vec![];
        let mut outputs = vec![];
        for rows in widths.clone() {
            let x = g
                .placeholder([rows, self.k], ane::DataType::Float32)
                .map_err(error)?;
            // The binding's linear operator only accepts literal constants.
            // A constexpr weight requires an explicit transposed RHS matmul.
            let project = |x: &ane::Tensor, w: &ane::Tensor, index: usize| {
                if blockwise && formats.get(index) == Some(&Format::Q4_0) {
                    g.matrix_multiplication(x, w, false, true)
                } else {
                    g.linear(x, w, None)
                }
            };
            // Build the same expression for fused and pipelined regions.
            // In the latter, terminate the producer at the private activation.
            let mut handoff = None;
            let mut link = |value: ane::Tensor| -> Result<ane::Tensor> {
                if !matches!(schedule, Some(parallel::Schedule::Pipeline)) {
                    return Ok(value);
                }
                let &[_, width] = value.shape() else {
                    return Err(error(
                        "ANE pipeline needs a matrix activation. Recompile the projection pair",
                    ));
                };
                if handoff.replace(value).is_some() {
                    return Err(error(
                        "ANE pipeline needs a single hidden bank. Reduce hidden width or use serial execution",
                    ));
                }
                g.placeholder([rows, width], ane::DataType::Float16)
                    .map_err(error)
            };
            let mut y = match &constants {
                Constants::Linear(weights) => weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        let width = physical[i];
                        let shape = output_layout(rows, width).ok_or_else(|| {
                            error(format!(
                                "cannot bind dense ANE output [{rows},{width}]. Choose a tile whose F32 output byte count is a multiple of 64"
                            ))
                        })?;
                        let y = project(&x, w, if split_columns { 0 } else { i }).map_err(error)?;
                        let y = match self.op {
                            Operation::Activated { activation, .. } => {
                                let y = match bias {
                                    Some(ref bias) => g.addition(&y, bias).map_err(error)?,
                                    None => y,
                                };
                                let y = activation.apply(&g, &y).map_err(error)?;
                                match down {
                                    Some(ref w) => g.linear(&link(y)?, w, None).map_err(error)?,
                                    None => y,
                                }
                            }
                            _ => y,
                        };
                        if shape == [rows, width] {
                            Ok(y)
                        } else {
                            g.reshape(&y, shape).map_err(error)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?,
                Constants::SwiGlu { banks, half, one } => {
                    let mut results = Vec::new();
                    for (gate, up, down) in banks {
                        let a = project(&x, gate, 0).map_err(error)?;
                        let b = project(&x, up, 1).map_err(error)?;
                        // SiLU(a) = (a / 2) * (1 + tanh(a / 2)). On ANE this avoids
                        // the sigmoid precision loss accumulated over many residual blocks.
                        let z = g.multiplication(&a, half).map_err(error)?;
                        let activated = g
                            .tanh(&z)
                            .and_then(|t| g.addition(&t, one))
                            .and_then(|v| g.multiplication(&v, &z))
                            .map_err(error)?;
                        let activation = g.multiplication(&activated, &b).map_err(error)?;
                        let partial = project(&link(activation)?, down, 2).map_err(error)?;
                        if !contraction && let Some(previous) = results.pop() {
                            results.push(g.addition(&previous, &partial).map_err(error)?);
                        } else {
                            results.push(partial);
                        }
                    }
                    if results.len() != physical.len() {
                        return Err(error(
                            "unexpected SwiGLU partial count. Recompile for the active contraction width",
                        ));
                    }
                    results
                }
            };
            if let Some(mid) = handoff {
                y.push(mid);
            }
            feeds.push(x);
            outputs.push(y);
        }
        let compile = |range: std::ops::Range<usize>,
                       desc: Option<&ane::CompilationDescriptor>|
         -> Result<Vec<ane::Executable>> {
            let targets: Vec<_> = outputs
                .iter()
                .map(|out| (&out[range.clone()], [].as_slice()))
                .collect();
            let programs = g.compile_shared(&targets, desc).map_err(|e| {
                let action = if program_capacity_error(&e) {
                    counters.program_denials.fetch_add(1, Ordering::Relaxed);
                    "insufficient ANE program resources. Reduce resident regions or release competing programs and retry"
                } else {
                    "check compiler support or disable mixed precision"
                };
                error(format!(
                    "compile shared {:?} tile={tile} K={} N={}: {e}; {action}",
                    self.op, self.k, self.n
                ))
            })?;
            if programs.len() != targets.len() {
                return Err(error(format!(
                    "expected {} ANE procedures, compiler returned {}",
                    targets.len(),
                    programs.len()
                )));
            }
            Ok(programs)
        };
        // MIL compilation walks only the dependencies of each target set.
        // The input is shared read-only, each weight belongs to one set.
        let count = physical.len();
        // Pipelined banks append their private activation after the public
        // outputs. Only the producer exports FP16. Each stage shares one
        // set of constants across all its procedures.
        let (programs, peers, cut) = match schedule {
            Some(parallel::Schedule::Pipeline) => {
                let desc = ane::CompilationDescriptor {
                    output_types: Some(vec![ane::DataType::Float16]),
                    ..Default::default()
                };
                (
                    compile(count..count + 1, Some(&desc))?,
                    compile(0..count, None)?,
                    0,
                )
            }
            Some(parallel::Schedule::Contraction) => {
                (compile(0..1, None)?, compile(1..2, None)?, 1)
            }
            Some(parallel::Schedule::Outputs(cut)) => {
                (compile(0..cut, None)?, compile(cut..count, None)?, cut)
            }
            None => (compile(0..count, None)?, Vec::new(), count),
        };
        let mut peers = peers.into_iter();
        programs
            .into_iter()
            .zip(feeds)
            .zip(outputs)
            .zip(widths)
            .map(|(((executable, x), ys), width)| {
                let input = executable.input(x).map_err(error)?.clone();
                let peer = peers.next();
                let outputs = ys
                    .into_iter()
                    .take(count)
                    .enumerate()
                    .map(|(i, y)| {
                        let owner = if i < cut {
                            &executable
                        } else {
                            peer.as_ref().ok_or_else(|| error(
                                "missing ANE projection branch. Recompile the grouped projection"
                            ))?
                        };
                        owner.output(y).cloned().map_err(error)
                    })
                    .collect::<Result<_>>()?;
                Ok(Arc::new(Procedure {
                    width,
                    executable,
                    peer,
                    input,
                    outputs,
                }))
            })
            .collect()
    }
}
