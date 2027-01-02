use super::*;

pub(in super::super) fn supports_packed_conv(
    node: &Node,
    opset: u64,
    shapes: &[nxrt_ir::Shape],
    dtypes: &[DataType],
) -> bool {
    supports_packed_conv_source(node, opset, shapes, dtypes, PackedSource::Borrowed)
}

pub(in super::super) fn supports_packed_conv_source(
    node: &Node,
    opset: u64,
    shapes: &[nxrt_ir::Shape],
    dtypes: &[DataType],
    source: PackedSource,
) -> bool {
    if !cfg!(target_endian = "little")
        || !matches!(dtypes.first(), Some(DataType::Float16 | DataType::BFloat16))
        || (opset < 22 && dtypes[0] == DataType::BFloat16)
        || dtypes.len() != shapes.len()
        || !dtypes.iter().all(|d| *d == dtypes[0])
    {
        return false;
    }
    let Some((x, params)) = shapes.split_first() else {
        return false;
    };
    let Some(mut dims) = params
        .iter()
        .map(|s| as_static_shape(s))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let Some(w) = dims.first() else {
        return false;
    };
    if !(3..=4).contains(&x.len()) || x.len() != w.len() {
        return false;
    }
    // Require complete words for every symbolic extent except the graph
    // activation. Concrete geometry is checked again at specialization.
    if !nxrt_ir::is_fully_static(x)
        && (!w[0].is_multiple_of(2)
            || (source == PackedSource::Borrowed && !w[1].is_multiple_of(2)))
    {
        return false;
    }
    let mut input = Vec::new();
    for (axis, d) in x.iter().enumerate() {
        input.push(d.as_static().unwrap_or(if axis == 0 { 1 } else { w[axis] }));
    }
    dims.insert(0, input);
    Conv2d::new(node, opset, &dims)
        .and_then(|c| packed_conv(&c, &dims, source))
        .is_some()
}

// Kernel construction receives concrete shapes but no element types.
pub(super) struct SpatialKernel {
    pub(super) float: Box<dyn Kernel>,
    pub(super) packed: HalfConv3dKernel,
}

impl Kernel for SpatialKernel {
    fn mapped_input_slots(&self) -> &[usize] {
        self.packed.mapped_input_slots()
    }
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.float.set_constant_inputs(constants)
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.first().is_some_and(|x| x.dtype == DataType::Float32) {
            self.float.execute(inputs, outputs)
        } else {
            self.packed.execute(inputs, outputs)
        }
    }
}

/// ONNX automatic padding is resolved from concrete spatial extents, never
/// from a model identity or an assumed symmetric kernel.
fn auto_pad_mode(node: &Node) -> Option<&str> {
    let mode = match node.attr("auto_pad") {
        Some(value) => value.as_str()?,
        None => "NOTSET",
    };
    if !matches!(mode, "NOTSET" | "VALID" | "SAME_UPPER" | "SAME_LOWER")
        || (mode != "NOTSET" && node.attr("pads").is_some())
    {
        return None;
    }
    Some(mode)
}

fn resolve_auto_pads(
    node: &Node,
    input: &[usize],
    kernel: &[usize],
    strides: &[i32],
    dilations: &[i32],
    pads: &mut [i32],
) -> Option<()> {
    let mode = auto_pad_mode(node)?;
    if mode == "NOTSET" {
        return Some(());
    }
    pads.fill(0);
    if mode == "VALID" {
        return Some(());
    }
    for axis in 0..input.len() {
        let extent = input[axis];
        let stride = usize::try_from(strides[axis]).ok()?;
        let effective = kernel[axis]
            .checked_sub(1)?
            .checked_mul(usize::try_from(dilations[axis]).ok()?)?
            .checked_add(1)?;
        let output = extent.checked_add(stride.checked_sub(1)?)? / stride;
        let covered = output
            .checked_sub(1)?
            .checked_mul(stride)?
            .checked_add(effective)?;
        let total = covered.saturating_sub(extent);
        let before = total / 2 + usize::from(mode == "SAME_LOWER" && !total.is_multiple_of(2));
        pads[axis] = i32::try_from(before).ok()?;
        pads[axis + input.len()] = i32::try_from(total - before).ok()?;
    }
    Some(())
}

pub(in super::super) fn supports_conv(
    node: &Node,
    opset: u64,
    shapes: &[nxrt_ir::Shape],
    dtypes: &[DataType],
) -> bool {
    if node.op_type != "Conv"
        || !node.is_default_domain()
        || opset == 0
        || node.outputs().len() != 1
        || node.inputs().len() != shapes.len()
        || node.inputs().iter().any(Option::is_none)
        || dtypes.len() != shapes.len()
        || dtypes.iter().any(|&dtype| dtype != DataType::Float32)
    {
        return false;
    }
    if let Some(static_shapes) = shapes
        .iter()
        .map(|shape| nxrt_ir::as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        return Conv2d::new(node, opset, &static_shapes).is_some()
            || Conv3d::new(node, opset, &static_shapes).is_some();
    }
    let [input, weights, bias @ ..] = shapes else {
        return false;
    };
    let rank = input.len();
    if !(3..=5).contains(&rank) || weights.len() != rank || bias.len() > 1 {
        return false;
    }
    if let Some(bias_shape) = bias.first()
        && (bias_shape.len() != 1
            || bias_shape[0]
                .as_static()
                .zip(weights[0].as_static())
                .is_some_and(|(b, f)| b != f))
    {
        return false;
    }
    if auto_pad_mode(node).is_none() {
        return false;
    }
    let spatial = rank - 2;
    let mut groups = 1usize;
    for (key, value) in &node.attributes {
        match key.as_str() {
            "auto_pad" => {}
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
                if ks.len() != spatial
                    || ks
                        .iter()
                        .zip(&weights[2..])
                        .any(|(&k, dim)| k <= 0 || dim.as_static().is_some_and(|w| w as i64 != k))
                {
                    return false;
                }
            }
            "strides" | "dilations" => {
                let Some(vals) = value.as_ints() else {
                    return false;
                };
                if vals.len() != spatial
                    || vals
                        .iter()
                        .any(|&v| i32::try_from(v).ok().is_none_or(|v| v < 1))
                {
                    return false;
                }
            }
            "pads" => {
                let Some(vals) = value.as_ints() else {
                    return false;
                };
                if vals.len() != spatial * 2
                    || vals
                        .iter()
                        .any(|&v| i32::try_from(v).ok().is_none_or(|v| v < 0))
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
    if groups == 0 {
        return false;
    }
    if let (Some(ic), Some(fc)) = (input[1].as_static(), weights[1].as_static())
        && fc.checked_mul(groups) != Some(ic)
    {
        return false;
    }
    if let Some(oc) = weights[0].as_static()
        && oc % groups != 0
    {
        return false;
    }
    true
}

pub(in super::super) struct Conv2d {
    pub(super) inputs: Vec<[i32; 4]>,
    pub(super) output_bhwc: [i32; 4],
    pub(super) output: Vec<usize>,
    pub(super) geometry: [i32; 8],
}

impl Conv2d {
    pub(in super::super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "Conv"
            || !node.is_default_domain()
            || opset == 0
            || node.outputs().len() != 1
            || node.inputs().len() != shapes.len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let [input, weights, bias @ ..] = shapes else {
            return None;
        };
        let (is_1d, batch, channels, height, width, filters, filter_channels, kernel_h, kernel_w) =
            match (input.as_slice(), weights.as_slice()) {
                ([b, c, l], [f, fc, kl]) => (true, *b, *c, 1usize, *l, *f, *fc, 1usize, *kl),
                ([b, c, h, w], [f, fc, kh, kw]) => (false, *b, *c, *h, *w, *f, *fc, *kh, *kw),
                _ => return None,
            };
        if bias.len() > 1 || bias.first().is_some_and(|shape| shape != &[filters]) {
            return None;
        }
        let mut strides = [1, 1];
        let mut dilations = [1, 1];
        let mut pads = [0, 0, 0, 0];
        let mut groups = 1;
        for (key, value) in &node.attributes {
            match key.as_str() {
                "auto_pad" => {}
                "group" => groups = usize::try_from(value.as_int()?).ok()?,
                "kernel_shape" if is_1d && value.as_ints()? == [kernel_w as i64] => {}
                "kernel_shape"
                    if !is_1d && value.as_ints()? == [kernel_h as i64, kernel_w as i64] => {}
                "strides" if is_1d => {
                    let [sw] = conv_attr::<1>(value, 1)?;
                    strides = [1, sw];
                }
                "strides" if !is_1d => strides = conv_attr(value, 1)?,
                "dilations" if is_1d => {
                    let [dw] = conv_attr::<1>(value, 1)?;
                    dilations = [1, dw];
                }
                "dilations" if !is_1d => dilations = conv_attr(value, 1)?,
                "pads" if is_1d => {
                    let [pl, pr] = conv_attr::<2>(value, 0)?;
                    pads = [0, pl, 0, pr];
                }
                "pads" if !is_1d => pads = conv_attr(value, 0)?,
                _ => return None,
            }
        }
        resolve_auto_pads(
            node,
            &[height, width],
            &[kernel_h, kernel_w],
            &strides,
            &dilations,
            &mut pads,
        )?;
        if groups == 0 || filter_channels.checked_mul(groups)? != channels || filters % groups != 0
        {
            return None;
        }
        let mut inputs = vec![
            bhwc(&[batch, channels, height, width])?,
            bhwc(&[filters, filter_channels, kernel_h, kernel_w])?,
        ];
        if bias.len() == 1 {
            inputs.push(bhwc(&[filters])?);
        }
        let mut out_hw = [0usize; 2];
        for (axis, (extent, kernel)) in [(height, kernel_h), (width, kernel_w)]
            .into_iter()
            .enumerate()
        {
            let stride = strides[axis] as usize;
            let dilation = dilations[axis] as usize;
            let padded = extent
                .checked_add(pads[axis] as usize)?
                .checked_add(pads[axis + 2] as usize)?;
            let effective = kernel
                .checked_sub(1)?
                .checked_mul(dilation)?
                .checked_add(1)?;
            i32::try_from(padded).ok()?;
            i32::try_from(effective).ok()?;
            out_hw[axis] = padded.checked_sub(effective)? / stride + 1;
        }
        let output_bhwc = bhwc(&[batch, filters, out_hw[0], out_hw[1]])?;
        let output = if is_1d {
            vec![batch, filters, out_hw[1]]
        } else {
            vec![batch, filters, out_hw[0], out_hw[1]]
        };
        let [sh, sw] = strides;
        let [dh, dw] = dilations;
        let [pt, pl, pb, pr] = pads;
        Some(Self {
            inputs,
            output_bhwc,
            output,
            geometry: [sh, sw, dh, dw, pt, pl, pb, pr],
        })
    }

    pub(in super::super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let packed = if backend.builder_api.supports_subgroup() && cfg!(target_endian = "little") {
            packed_conv(&self, shapes, PackedSource::Borrowed)
        } else {
            None
        };
        let output = self.output_bhwc;
        let mut program = RegionProgram::new(self.inputs);
        let conv = program.emit(42, 0, 1, output, self.geometry);
        let result = if shapes.len() == 3 {
            let channels = program.pointwise(RESHAPE, 2, 0, [1, output[1], 1, 1]);
            program.pointwise(0, conv, channels, output)
        } else {
            conv
        };
        let float = program.compile_resident(backend, shapes, self.output, result);
        if let Some(spec) = packed {
            let packed = HalfConv3dKernel {
                packed: true,
                spec,
                backend: Arc::clone(backend),
                input_shapes: shapes.to_vec(),
                w_words: (shapes[1].iter().product::<usize>() / 2) as i32,
                compiled: Mutex::new(None),
            };
            Ok(Box::new(SpatialKernel { float, packed }))
        } else {
            Ok(float)
        }
    }
}

/// Native Metal 3D convolution (`NCDHW`) operating on zero-copy `[B, C, D*H, W]` buffers.
pub(in super::super) struct Conv3d {
    pub(super) batch: i32,
    pub(super) ic: i32,
    pub(super) oc: i32,
    pub(super) ic_g: i32,
    pub(super) groups: i32,
    pub(super) in_dhw: [i32; 3],
    pub(super) k_dhw: [i32; 3],
    pub(super) out_dhw: [i32; 3],
    pub(super) strides: [i32; 3],
    pub(super) dilations: [i32; 3],
    pub(super) pads: [i32; 3],
    pub(super) output: Vec<usize>,
    pub(super) has_bias: bool,
}

impl Conv3d {
    pub(in super::super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "Conv"
            || !node.is_default_domain()
            || opset == 0
            || node.outputs().len() != 1
            || node.inputs().len() != shapes.len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let [input, weights, bias @ ..] = shapes else {
            return None;
        };
        let [batch, channels, id, ih, iw] = input.as_slice() else {
            return None;
        };
        let [filters, filter_channels, kd, kh, kw] = weights.as_slice() else {
            return None;
        };
        if bias.len() > 1 || bias.first().is_some_and(|shape| shape != &[*filters]) {
            return None;
        }
        let mut strides = [1, 1, 1];
        let mut dilations = [1, 1, 1];
        let mut pads = [0, 0, 0, 0, 0, 0];
        let mut groups = 1usize;
        for (key, value) in &node.attributes {
            match key.as_str() {
                "auto_pad" => {}
                "group" => groups = usize::try_from(value.as_int()?).ok()?,
                "kernel_shape" if value.as_ints()? == [*kd as i64, *kh as i64, *kw as i64] => {}
                "strides" => strides = conv_attr(value, 1)?,
                "dilations" => dilations = conv_attr(value, 1)?,
                "pads" => pads = conv_attr(value, 0)?,
                _ => return None,
            }
        }
        resolve_auto_pads(
            node,
            &[*id, *ih, *iw],
            &[*kd, *kh, *kw],
            &strides,
            &dilations,
            &mut pads,
        )?;
        if groups == 0 || filter_channels.checked_mul(groups)? != *channels || filters % groups != 0
        {
            return None;
        }
        let mut out_dhw_usize = [0usize; 3];
        for (axis, (&extent, &kernel)) in [id, ih, iw].into_iter().zip([kd, kh, kw]).enumerate() {
            let stride = strides[axis] as usize;
            let dilation = dilations[axis] as usize;
            let padded = extent
                .checked_add(pads[axis] as usize)?
                .checked_add(pads[axis + 3] as usize)?;
            let effective = kernel
                .checked_sub(1)?
                .checked_mul(dilation)?
                .checked_add(1)?;
            i32::try_from(padded).ok()?;
            i32::try_from(effective).ok()?;
            out_dhw_usize[axis] = padded.checked_sub(effective)? / stride + 1;
        }
        let [od, oh, ow] = out_dhw_usize;
        let in_dh = id.checked_mul(*ih)?;
        let k_dh = kd.checked_mul(*kh)?;
        let out_dh = od.checked_mul(oh)?;
        bhwc(&[*batch, *channels, in_dh, *iw])?;
        bhwc(&[*filters, *filter_channels, k_dh, *kw])?;
        bhwc(&[*batch, *filters, out_dh, ow])?;
        Some(Self {
            batch: i32::try_from(*batch).ok()?,
            ic: i32::try_from(*channels).ok()?,
            oc: i32::try_from(*filters).ok()?,
            ic_g: i32::try_from(*filter_channels).ok()?,
            groups: i32::try_from(groups).ok()?,
            in_dhw: [
                i32::try_from(*id).ok()?,
                i32::try_from(*ih).ok()?,
                i32::try_from(*iw).ok()?,
            ],
            k_dhw: [
                i32::try_from(*kd).ok()?,
                i32::try_from(*kh).ok()?,
                i32::try_from(*kw).ok()?,
            ],
            out_dhw: [
                i32::try_from(od).ok()?,
                i32::try_from(oh).ok()?,
                i32::try_from(ow).ok()?,
            ],
            strides,
            dilations,
            pads: [pads[0], pads[1], pads[2]],
            output: vec![*batch, *filters, od, oh, ow],
            has_bias: bias.len() == 1,
        })
    }

    pub(in super::super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Conv3dKernel {
            spec: self,
            backend: Arc::clone(backend),
            input_shapes: shapes.to_vec(),
            constants: vec![false; shapes.len()],
            compiled: Mutex::new(None),
        }))
    }
}

pub(super) struct Conv3dKernel {
    pub(super) spec: Conv3d,
    pub(super) backend: Arc<Backend>,
    pub(super) input_shapes: Vec<Vec<usize>>,
    pub(super) constants: Vec<bool>,
    pub(super) compiled: Mutex<Option<DeviceGraph>>,
}

impl Kernel for Conv3dKernel {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        if constants.len() == self.constants.len() {
            self.constants.copy_from_slice(constants);
            // Keep at least one runtime input so the compiled graph is executable.
            if self.constants.iter().all(|&constant| constant) {
                self.constants[0] = false;
            }
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.input_shapes.len()
            || inputs.iter().zip(&self.input_shapes).any(|(input, shape)| {
                input.dtype != DataType::Float32
                    || input.shape != shape
                    || !input.device.device_type.is_host_accessible()
                    || !input.is_contiguous()
                    || input.is_absent()
            })
            || outputs.len() != 1
            || outputs[0].dtype != DataType::Float32
            || outputs[0].shape != self.spec.output
            || !outputs[0].device.device_type.is_host_accessible()
            || !outputs[0].is_contiguous()
            || outputs[0].is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Conv3d requires dense FP32 host inputs {:?} and output {:?}",
                self.input_shapes, self.spec.output
            )));
        }
        let dst = outputs[0].data_ptr_mut::<f32>();
        if dst.is_null() || !dst.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift Conv3d output pointer is null or unaligned".into(),
            ));
        }
        let mut runtime_sources = Vec::with_capacity(inputs.len());
        let mut ptrs = Vec::with_capacity(inputs.len());
        for (input, &is_const) in inputs.iter().zip(&self.constants) {
            input.validate()?;
            let ptr = input.data_ptr::<f32>();
            if ptr.is_null() || !ptr.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift Conv3d input pointer is null or unaligned".into(),
                ));
            }
            ptrs.push(ptr);
            if !is_const {
                runtime_sources.push(ptr.cast::<c_void>());
            }
        }
        let mut guard = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift Conv3d cache lock was poisoned".into()))?;
        let graph = match guard.as_ref() {
            Some(graph) => graph,
            None => {
                let mut b = builder::Builder::new(&self.backend.builder_api)?;
                let bind = |b: &mut builder::Builder<'_>,
                            slot: usize,
                            shape: [i32; 4]|
                 -> Result<builder::Value> {
                    if self.constants[slot] {
                        let count = self.input_shapes[slot].iter().product::<usize>();
                        // SAFETY: validated contiguous FP32 host input covers `count` elements.
                        let slice = unsafe { std::slice::from_raw_parts(ptrs[slot], count) };
                        b.float_constant(shape, slice)
                    } else {
                        b.float_input(shape)
                    }
                };
                let src = bind(
                    &mut b,
                    0,
                    [
                        self.spec.batch,
                        self.spec.ic,
                        self.spec.in_dhw[0] * self.spec.in_dhw[1],
                        self.spec.in_dhw[2],
                    ],
                )?;
                let weights = bind(
                    &mut b,
                    1,
                    [
                        self.spec.oc,
                        self.spec.ic_g,
                        self.spec.k_dhw[0] * self.spec.k_dhw[1],
                        self.spec.k_dhw[2],
                    ],
                )?;
                let bias = self
                    .spec
                    .has_bias
                    .then(|| bind(&mut b, 2, [1, self.spec.oc, 1, 1]))
                    .transpose()?;
                let result = spatial::convolution_3d(
                    &mut b,
                    src,
                    weights,
                    bias,
                    self.spec.in_dhw,
                    self.spec.k_dhw,
                    self.spec.out_dhw,
                    self.spec.strides,
                    self.spec.dilations,
                    self.spec.pads,
                    self.spec.groups,
                )?;
                let handle = b.finish(&[result])?;
                record_resident_initializers(
                    self.constants.iter().filter(|&&constant| constant).count(),
                );
                guard.insert(DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                })
            }
        };
        let mut error = [0; 1024];
        // SAFETY: validated live input and output pointers span the compiled shapes.
        let status = unsafe {
            graph
                .handle
                .run(&runtime_sources, &[dst.cast()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute Conv3d", &error));
        }
        Ok(())
    }
}

pub(super) fn conv_attr<const N: usize>(value: &Attribute, minimum: i32) -> Option<[i32; N]> {
    let values: &[i64; N] = value.as_ints()?.try_into().ok()?;
    let mut output = [0; N];
    for (result, &value) in output.iter_mut().zip(values) {
        let value = i32::try_from(value).ok()?;
        if value < minimum {
            return None;
        }
        *result = value;
    }
    Some(output)
}

#[cfg(test)]
mod auto_pad_tests {
    use super::*;

    fn node(mode: &str) -> Node {
        let mut node = Node::new(NodeId(0), "Conv", vec![], vec![]);
        node.attributes
            .insert("auto_pad".into(), Attribute::String(mode.into()));
        node
    }

    #[test]
    fn automatic_pads_keep_odd_taps_on_the_declared_side() {
        for (mode, expected) in [
            ("SAME_UPPER", [1, 3, 1, 4]),
            ("SAME_LOWER", [1, 4, 1, 3]),
            ("VALID", [0; 4]),
        ] {
            let mut pads = [99; 4];
            resolve_auto_pads(&node(mode), &[8, 9], &[4, 8], &[2, 2], &[1, 1], &mut pads).unwrap();
            assert_eq!(pads, expected);
        }
        let mut one = [99; 2];
        resolve_auto_pads(&node("SAME_UPPER"), &[9], &[4], &[2], &[1], &mut one).unwrap();
        assert_eq!(one, [1, 2]);
        let mut three = [99; 6];
        resolve_auto_pads(
            &node("SAME_LOWER"),
            &[5, 6, 7],
            &[2, 3, 4],
            &[2, 2, 2],
            &[2, 1, 1],
            &mut three,
        )
        .unwrap();
        assert_eq!(three, [1, 1, 2, 1, 0, 1]);
    }

    #[test]
    fn automatic_pads_reject_conflicts_unknown_modes_and_overflow() {
        let mut pads = [0; 2];
        let mut conflict = node("SAME_UPPER");
        conflict
            .attributes
            .insert("pads".into(), Attribute::Ints(vec![0, 0]));
        assert!(resolve_auto_pads(&conflict, &[9], &[3], &[2], &[1], &mut pads).is_none());
        for bad in ["same_upper", "UNKNOWN"] {
            assert!(resolve_auto_pads(&node(bad), &[9], &[3], &[2], &[1], &mut pads).is_none());
        }
        for (extent, stride) in [(0, 2), (9, 0), (usize::MAX, 2)] {
            assert!(
                resolve_auto_pads(
                    &node("SAME_UPPER"),
                    &[extent],
                    &[3],
                    &[stride],
                    &[1],
                    &mut pads
                )
                .is_none()
            );
        }
    }
}
