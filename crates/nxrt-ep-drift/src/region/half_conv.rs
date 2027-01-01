use super::*;

pub(in super::super) fn is_half_conv(node: &Node, opset: u64) -> bool {
    crate::drift::rewrite::private_v1(node, HALF_CONV_OP, opset)
        && matches!(node.outputs(), [Some(_)])
}

/// Fuse `Cast(BF16/FP16 -> FP32) -> Conv3d` (with optional `Cast(BF16/FP16 -> FP32)`
/// bias) into `pkg.nxrt._private.drift::HalfConv` so 3D VAEs and CNNs read
/// half-precision weights directly from zero-copy mmap without materializing
/// multi-GB FP32 copies or GPU C-padding repacks.
pub(in super::super) struct HalfConvFusion;

impl HalfConvFusion {
    pub(super) fn half_cast_source(
        graph: &nxrt_ir::Graph,
        value_id: nxrt_ir::ValueId,
        consumer: NodeId,
    ) -> Option<(NodeId, nxrt_ir::ValueId)> {
        if graph.outputs().contains(&value_id) {
            return None;
        }
        let pid = graph.value(value_id).producer()?;
        let cast = graph.node(pid);
        let opset = graph.effective_opset(cast)?;
        if crate::cast::cast_target(cast, opset) != Some(DataType::Float32)
            || !cast.overload.is_empty()
            || cast.has_runtime_artifact()
        {
            return None;
        }
        let uses = graph.uses(value_id);
        if uses.len() != 1 || uses[0].0 != consumer {
            return None;
        }
        let [Some(src)] = cast.inputs() else {
            return None;
        };
        if !matches!(
            graph.value(*src).dtype(),
            DataType::BFloat16 | DataType::Float16
        ) {
            return None;
        }
        Some((pid, *src))
    }

    pub(super) fn recognize(
        graph: &nxrt_ir::Graph,
        node: &Node,
        captured: &std::collections::HashSet<nxrt_ir::ValueId>,
    ) -> Option<nxrt_ir::graph_rewrite::ClosedReplacement> {
        if !node.is_default_domain()
            || node.op_type != "Conv"
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || node.outputs().len() != 1
            || !matches!(node.inputs().len(), 2 | 3)
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let x = node.inputs()[0]?;
        let w_f32 = node.inputs()[1]?;
        if captured.contains(&w_f32) || graph.value(x).dtype() != DataType::Float32 {
            return None;
        }
        let (w_cast_id, w_half) = Self::half_cast_source(graph, w_f32, node.id())?;
        let x_shape = graph.value(x).tensor_shape()?;
        let w_shape = nxrt_ir::as_static_shape(graph.value(w_half).tensor_shape()?)?;
        if x_shape.len() != 5 || w_shape.len() != 5 {
            return None;
        }
        let [_oc, _ic, _kd, _kh, kw] = w_shape.as_slice() else {
            return None;
        };
        if !(1..=8).contains(kw) {
            return None;
        }
        let numel = nxrt_ir::checked_numel(&w_shape)?;
        if numel == 0 || numel % 8 != 0 || numel / 2 > (i32::MAX - 3) as usize {
            return None;
        }
        // Validate Conv3d attributes match the zero-copy simdgroup fast path.
        let mut strides = [1i32; 3];
        let mut dilations = [1i32; 3];
        let mut pads = [0i32; 6];
        let mut groups = 1usize;
        for (key, value) in &node.attributes {
            match key.as_str() {
                "auto_pad" if value.as_str() == Some("NOTSET") => {}
                "group" => groups = usize::try_from(value.as_int()?).ok()?,
                "kernel_shape"
                    if value.as_ints()?
                        == [w_shape[2] as i64, w_shape[3] as i64, w_shape[4] as i64] => {}
                "strides" => strides = conv_attr(value, 1)?,
                "dilations" => dilations = conv_attr(value, 1)?,
                "pads" => pads = conv_attr(value, 0)?,
                _ => return None,
            }
        }
        if groups != 1 || strides[2] != 1 || dilations[2] != 1 || pads[2] < 0 {
            return None;
        }
        let mut source_nodes = vec![w_cast_id];
        let mut new_inputs = vec![Some(x), Some(w_half)];
        if let Some(Some(b_f32)) = node.inputs().get(2) {
            if !captured.contains(b_f32)
                && let Some((b_cast_id, b_half)) = Self::half_cast_source(graph, *b_f32, node.id())
                && let Some(b_shape) = nxrt_ir::as_static_shape(graph.value(b_half).tensor_shape()?)
                && b_shape == [w_shape[0]]
                && w_shape[0] % 2 == 0
            {
                source_nodes.push(b_cast_id);
                new_inputs.push(Some(b_half));
            } else {
                new_inputs.push(Some(*b_f32));
            }
        }
        source_nodes.push(node.id());
        let mut replacement = node.clone();
        replacement.set_domain(DOMAIN);
        replacement.op_type = HALF_CONV_OP.to_string();
        replacement.version = Some(1);
        let replacement = replacement.with_inputs(new_inputs);
        Some(nxrt_ir::graph_rewrite::ClosedReplacement {
            source_nodes,
            replacement,
        })
    }
}

impl nxrt_ir::graph_rewrite::OptimizationPass for HalfConvFusion {
    fn name(&self) -> &str {
        "HalfConvFusion"
    }

    fn closed_replacements(
        &self,
        graph: &nxrt_ir::Graph,
    ) -> std::result::Result<
        Vec<nxrt_ir::graph_rewrite::ClosedReplacement>,
        nxrt_ir::graph_rewrite::OptimizerError,
    > {
        let matcher = nxrt_ir::pattern::MatchSession::new(graph)?;
        let captured: std::collections::HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let mut proposals = Vec::new();
        for node in graph.nodes().values() {
            let Some(proposal) = Self::recognize(graph, node, &captured) else {
                continue;
            };
            let outputs: Vec<_> = proposal.replacement.output_values().collect();
            if matcher
                .first_escaping_use(&proposal.source_nodes, &outputs)
                .is_none()
            {
                proposals.push(proposal);
            }
        }
        Ok(proposals)
    }

    fn run(
        &self,
        graph: &mut nxrt_ir::Graph,
        _: &nxrt_ir::graph_rewrite::PassContext,
    ) -> std::result::Result<(), nxrt_ir::graph_rewrite::OptimizerError> {
        let groups: Vec<(Vec<NodeId>, Node)> = self
            .closed_replacements(graph)?
            .into_iter()
            .map(|proposal| (proposal.source_nodes, proposal.replacement))
            .collect();
        if !groups.is_empty() {
            crate::drift::rewrite::install(graph, groups)?;
        }
        Ok(())
    }
}

// Normalize lower-rank spatial convolutions to depth one. The shader
// addresses dense NCHW storage directly, including the original half filters.
// Graph values own a padded final word. Standalone kernels borrow the
// caller's exact buffer and cannot read past its last half.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PackedSource {
    Borrowed,
    Graph,
}

pub(super) fn packed_conv(
    c: &Conv2d,
    shapes: &[Vec<usize>],
    source: PackedSource,
) -> Option<Conv3d> {
    let [batch, ic, h, w] = c.inputs[0];
    let [oc, wic, kh, kw] = c.inputs[1];
    let [_, _, oh, ow] = c.output_bhwc;
    let [sh, sw, dh, dw, pt, pl, _, _] = c.geometry;
    if ic != wic
        || !(sw == 1 || (sw == 2 && kw <= 3 && ow <= (i32::MAX - 96) / 2))
        || dw != 1
        || !(1..=8).contains(&kw)
        || ic > i32::MAX - 31
        || oc > i32::MAX - 31
        || pl > i32::MAX - 32
        || ow > i32::MAX - 31
    {
        return None;
    }
    for (slot, dims) in shapes.iter().chain([&c.output]).enumerate() {
        let n = nxrt_ir::checked_numel(dims)?;
        let partial_word = slot == 0 && source == PackedSource::Graph;
        if n == 0 || (!partial_word && n % 2 != 0) || n > (i32::MAX - 3) as usize {
            return None;
        }
    }
    if !nxrt_ir::checked_numel(&shapes[1])?.is_multiple_of(8) {
        return None;
    }
    Some(Conv3d {
        batch,
        ic,
        oc,
        ic_g: ic,
        groups: 1,
        in_dhw: [1, h, w],
        k_dhw: [1, kh, kw],
        out_dhw: [1, oh, ow],
        strides: [1, sh, sw],
        dilations: [1, dh, dw],
        pads: [0, pt, pl],
        output: c.output.clone(),
        has_bias: shapes.len() == 3,
    })
}

pub(in super::super) fn supports_half_conv(
    node: &Node,
    opset: u64,
    shapes: &[nxrt_ir::Shape],
    dtypes: &[DataType],
) -> bool {
    if !is_half_conv(node, opset)
        || !cfg!(target_endian = "little")
        || node.outputs().len() != 1
        || node.inputs().len() != shapes.len()
        || !matches!(shapes.len(), 2 | 3)
        || node.inputs().iter().any(Option::is_none)
        || dtypes.len() != shapes.len()
        || dtypes[0] != DataType::Float32
        || !matches!(dtypes[1], DataType::BFloat16 | DataType::Float16)
    {
        return false;
    }
    if let Some(&b_dt) = dtypes.get(2)
        && !matches!(
            b_dt,
            DataType::Float32 | DataType::BFloat16 | DataType::Float16
        )
    {
        return false;
    }
    let [input, weights, bias @ ..] = shapes else {
        return false;
    };
    if input.len() != 5 || weights.len() != 5 {
        return false;
    }
    if let Some(w_static) = nxrt_ir::as_static_shape(weights) {
        let Some(numel) = nxrt_ir::checked_numel(&w_static) else {
            return false;
        };
        if numel == 0
            || numel % 8 != 0
            || numel / 2 > (i32::MAX - 3) as usize
            || !(1..=8).contains(&w_static[4])
        {
            return false;
        }
        if let Some(bias_shape) = bias.first()
            && (bias_shape.len() != 1
                || bias_shape[0].as_static().is_some_and(|b| b != w_static[0])
                || (dtypes[2] != DataType::Float32 && w_static[0] % 2 != 0))
        {
            return false;
        }
    }
    let mut strides = [1i32; 3];
    let mut dilations = [1i32; 3];
    let mut pads = [0i32; 6];
    let mut groups = 1usize;
    for (key, value) in &node.attributes {
        match key.as_str() {
            "auto_pad" if value.as_str() == Some("NOTSET") => {}
            "group" => {
                let Some(g) = value.as_int().and_then(|v| usize::try_from(v).ok()) else {
                    return false;
                };
                groups = g;
            }
            "kernel_shape" => {
                let Some(ks) = value.as_ints() else {
                    return false;
                };
                if ks.len() != 3 || ks.iter().any(|&k| k <= 0) {
                    return false;
                }
            }
            "strides" => {
                let Some(s) = conv_attr::<3>(value, 1) else {
                    return false;
                };
                strides = s;
            }
            "dilations" => {
                let Some(d) = conv_attr::<3>(value, 1) else {
                    return false;
                };
                dilations = d;
            }
            "pads" => {
                let Some(p) = conv_attr::<6>(value, 0) else {
                    return false;
                };
                pads = p;
            }
            _ => return false,
        }
    }
    groups == 1 && strides[2] == 1 && dilations[2] == 1 && pads[2] >= 0
}

pub(in super::super) fn compile_half_conv3d(
    node: &Node,
    backend: &Arc<Backend>,
    shapes: &[Vec<usize>],
) -> Result<Box<dyn Kernel>> {
    let mut dummy = node.clone();
    dummy.set_domain("");
    dummy.op_type = "Conv".to_string();
    let spec = Conv3d::new(&dummy, 24, shapes).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "ML Drift HalfConv3d does not support concrete shapes {shapes:?} and attributes {:?}",
            node.attributes
        ))
    })?;
    if spec.groups != 1
        || spec.strides[2] != 1
        || spec.dilations[2] != 1
        || !(1..=8).contains(&spec.k_dhw[2])
        || spec.pads[2] < 0
    {
        return Err(EpError::KernelFailed(format!(
            "ML Drift HalfConv3d requires ungrouped Conv3d with unit width stride/dilation, got {shapes:?}"
        )));
    }
    let w_numel = nxrt_ir::checked_numel(&shapes[1])
        .ok_or_else(|| EpError::KernelFailed("ML Drift HalfConv3d weight size overflows".into()))?;
    if w_numel == 0 || w_numel % 8 != 0 || w_numel / 2 > (i32::MAX - 3) as usize {
        return Err(EpError::KernelFailed(format!(
            "ML Drift HalfConv3d requires weight element count divisible by 8, got {w_numel}"
        )));
    }
    Ok(Box::new(HalfConv3dKernel {
        packed: false,
        spec,
        backend: Arc::clone(backend),
        input_shapes: shapes.to_vec(),
        w_words: (w_numel / 2) as i32,
        compiled: Mutex::new(None),
    }))
}

pub(super) struct HalfConv3dKernel {
    pub(super) packed: bool,
    pub(super) spec: Conv3d,
    pub(super) backend: Arc<Backend>,
    pub(super) input_shapes: Vec<Vec<usize>>,
    pub(super) w_words: i32,
    pub(super) compiled: Mutex<Option<(DataType, Option<DataType>, DeviceGraph)>>,
}

impl Kernel for HalfConv3dKernel {
    fn mapped_input_slots(&self) -> &[usize] {
        if self.backend.supports_mapped_run() {
            &[1]
        } else {
            &[]
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let packed = self.packed;
        if inputs.len() != self.input_shapes.len()
            || if packed {
                inputs.iter().any(|v| v.dtype != inputs[1].dtype)
            } else {
                inputs[0].dtype != DataType::Float32
            }
            || !matches!(inputs[1].dtype, DataType::BFloat16 | DataType::Float16)
            || inputs.iter().zip(&self.input_shapes).any(|(input, shape)| {
                input.shape != shape
                    || !input.device.device_type.is_host_accessible()
                    || !input.is_contiguous()
                    || input.is_absent()
            })
            || outputs.len() != 1
            || outputs[0].dtype != inputs[0].dtype
            || outputs[0].shape != self.spec.output
            || !outputs[0].device.device_type.is_host_accessible()
            || !outputs[0].is_contiguous()
            || outputs[0].is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift HalfConv3d requires matching dense activation ports, BF16/FP16 weights {:?}, and output {:?}",
                self.input_shapes, self.spec.output
            )));
        }
        let bias_dtype = inputs.get(2).map(|b| b.dtype);
        if let Some(dt) = bias_dtype
            && !matches!(
                dt,
                DataType::Float32 | DataType::BFloat16 | DataType::Float16
            )
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift HalfConv3d unsupported bias dtype {dt:?}"
            )));
        }
        for input in inputs {
            input.validate()?;
        }
        let dst = outputs[0].data_ptr_mut::<f32>();
        if dst.is_null() || !dst.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift HalfConv3d output pointer is null or unaligned".into(),
            ));
        }
        let src_ptr = inputs[0].data_ptr::<u8>();
        let w_ptr = inputs[1].data_ptr::<u8>();
        if src_ptr.is_null() || w_ptr.is_null() {
            return Err(EpError::KernelFailed(
                "ML Drift HalfConv3d received null input pointer".into(),
            ));
        }
        let mut ptrs: Vec<*const c_void> = vec![src_ptr.cast(), w_ptr.cast()];
        if let Some(b) = inputs.get(2) {
            let b_ptr = b.data_ptr::<u8>();
            if b_ptr.is_null() {
                return Err(EpError::KernelFailed(
                    "ML Drift HalfConv3d received null bias pointer".into(),
                ));
            }
            ptrs.push(b_ptr.cast());
        }
        let w_dtype = inputs[1].dtype;
        let mut guard = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift HalfConv3d cache lock was poisoned".into())
        })?;
        let graph = match guard.as_ref() {
            Some((cached_w, cached_b, graph))
                if *cached_w == w_dtype && *cached_b == bias_dtype =>
            {
                graph
            }
            _ => {
                let mut b = builder::Builder::new(&self.backend.builder_api)?;
                let src_shape = [
                    self.spec.batch,
                    self.spec.ic,
                    self.spec.in_dhw[0] * self.spec.in_dhw[1],
                    self.spec.in_dhw[2],
                ];
                let format = packed.then_some(if w_dtype == DataType::Float16 {
                    builder::WordFormat::Float16
                } else {
                    builder::WordFormat::BFloat16
                });
                let program = self
                    .spec
                    .half_program(
                        b.supports_subgroup()
                            && (packed
                                || spatial::stride_tile_fits(
                                    self.spec.strides[2],
                                    b.max_workgroup_bytes(),
                                )),
                        b.supports_tensor_ops(),
                        if packed {
                            spatial::filter_sharing(
                                b.max_workgroup_x() >= 256,
                                b.max_workgroup_bytes(),
                            )
                        } else {
                            spatial::float_filter_sharing(
                                b.max_workgroup_x() >= 256,
                                b.max_workgroup_bytes(),
                            )
                        },
                        bias_dtype,
                        w_dtype,
                        if packed {
                            spatial::ConvInput::Packed
                        } else {
                            spatial::ConvInput::Float
                        },
                    )
                    .expect("ordinary half filters always have a scalar fallback");
                let src = if program.direct {
                    b.word_input([1, 1, 1, src_shape.iter().product::<i32>() / 2])?
                } else if format.is_some() {
                    let flat = b.flat_float_input(src_shape.iter().product(), format)?;
                    b.reshape(flat, src_shape)?
                } else {
                    b.float_input(src_shape)?
                };
                let weights = b.word_input([1, 1, 1, self.w_words])?;
                let bias = match bias_dtype {
                    Some(DataType::Float32) => Some(b.float_input([1, self.spec.oc, 1, 1])?),
                    Some(DataType::BFloat16 | DataType::Float16) => {
                        if self.spec.oc % 2 != 0 {
                            return Err(EpError::KernelFailed(
                                "ML Drift HalfConv3d half bias requires even OC".into(),
                            ));
                        }
                        Some(b.word_input([1, 1, 1, self.spec.oc / 2])?)
                    }
                    _ => None,
                };
                let result = program.emit(&mut b, src, weights, bias)?;
                let handle = if format.is_some() && !program.direct {
                    let count = self.spec.output.iter().product::<usize>() as i32;
                    let flat = b.reshape(result, [1, 1, 1, count])?;
                    b.finish_flat_float(flat, count, format)?
                } else {
                    b.finish(&[result])?
                };
                &guard
                    .insert((
                        w_dtype,
                        bias_dtype,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .2
            }
        };
        let mut error = [0; 1024];
        // SAFETY: validated live input/output pointers match compiled shapes and
        // optional immutable mapping lives through synchronous execution.
        let status = unsafe {
            match inputs[1].mapped_source() {
                Some(backing) if self.backend.supports_mapped_run() => graph.handle.run_mapped(
                    &ptrs,
                    &[dst.cast()],
                    &crate::InputMapping {
                        input_index: 1,
                        base: backing.as_ptr().cast(),
                        bytes: backing.len(),
                    },
                    &mut error,
                ),
                _ => graph.handle.run(&ptrs, &[dst.cast()], &mut error),
            }
        };
        if status != 0 {
            return Err(diagnostic("execute HalfConv3d", &error));
        }
        Ok(())
    }
}
