use super::*;

pub(in super::super) struct WindowPool {
    pub(super) spec: nxrt_ir::pooling::Window2d,
    pub(super) input: [i32; 4],
    pub(super) output: Vec<usize>,
}

impl WindowPool {
    pub(in super::super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if (node.op_type == "LpPool" && opset < 18)
            || !node.is_default_domain()
            || !matches!(node.inputs(), [Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return None;
        }
        let [shape] = shapes else { return None };
        let spec = nxrt_ir::pooling::Window2d::parse(node).ok()?;
        let output = spec.output_shape(shape).ok()?;
        bhwc(&output)?;
        if spec.lp_power.is_some()
            && (0..2).any(|axis| {
                (output[axis + 2] as i64 - 1) * i64::from(spec.strides[axis])
                    + i64::from(spec.kernel[axis])
                    > i64::from(i32::MAX)
            })
        {
            return None;
        }
        Some(Self {
            spec,
            input: bhwc(shape)?,
            output: output.to_vec(),
        })
    }

    pub(in super::super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let mut program = RegionProgram::new(vec![self.input]);
        let output = bhwc(&self.output).ok_or_else(|| {
            EpError::KernelFailed("ML Drift Pool output exceeds backend capacity".into())
        })?;
        let (op, geometry) = self.geometry();
        let result = program.emit(op, 0, 0, output, geometry);
        program.compile(backend, shapes, self.output, result, "compile Pool")
    }

    pub(crate) fn graph_source(&self, input: [i32; 4], output: [i32; 4]) -> Option<String> {
        if self.input != input || bhwc(&self.output)? != output {
            return None;
        }
        let (op, geometry) = self.geometry();
        Some(spatial::pool_source(geometry, op))
    }

    pub(super) fn geometry(&self) -> (u32, [i32; 8]) {
        let [kh, kw] = self.spec.kernel;
        let [sh, sw] = self.spec.strides;
        let [pt, pl, pb, pr] = self.spec.pads;
        if let Some(power) = self.spec.lp_power {
            (70, [kh, kw, sh, sw, pt, pl, power, 0])
        } else {
            let op = if self.spec.max {
                43
            } else if self.spec.include_pad {
                45
            } else {
                44
            };
            (op, [kh, kw, sh, sw, pt, pl, pb, pr])
        }
    }
}

pub(in super::super) struct SplitKernel {
    pub(super) backend: Arc<Backend>,
    pub(super) spec: nxrt_ir::split::Split,
    pub(super) input: Vec<usize>,
    pub(super) graph: Mutex<Option<(Vec<usize>, DeviceGraph)>>,
}

impl SplitKernel {
    pub(in super::super) fn admits(
        spec: &nxrt_ir::split::Split,
        shapes: &[Vec<usize>],
        types: &[DataType],
    ) -> bool {
        use nxrt_ir::split::Parts;
        let Some(input) = shapes.first() else {
            return false;
        };
        if input.is_empty() || super::super::checked_dims(input).is_none() {
            return false;
        }
        if matches!(spec.parts, Parts::Input) {
            return types == [DataType::Float32, DataType::Int64]
                && shapes
                    .get(1)
                    .is_some_and(|shape| *shape == [spec.output_count]);
        }
        matches!(
            types,
            [DataType::Float32] | [DataType::Float32, DataType::Undefined]
        ) && spec
            .plan(input, None)
            .is_ok_and(|(_, sizes)| !sizes.contains(&0))
    }

    pub(in super::super) fn prepare(
        backend: Arc<Backend>,
        spec: nxrt_ir::split::Split,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let input = shapes
            .first()
            .filter(|shape| !shape.is_empty() && super::super::checked_dims(shape).is_some())
            .ok_or_else(|| {
                EpError::KernelFailed("ML Drift Split needs a static FP32 input".into())
            })?;
        Ok(Box::new(Self {
            backend,
            spec,
            input: input.clone(),
            graph: Mutex::new(None),
        }))
    }
}

impl Kernel for SplitKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        use nxrt_ir::split::Parts;
        let malformed = || {
            EpError::KernelFailed(
            "ML Drift Split requires dense FP32 buffers and an INT64 vector when sizes are supplied".into()
        )
        };
        let dense = |value: &TensorView| {
            value.device.device_type.is_host_accessible()
                && value.is_contiguous()
                && !value.is_absent()
        };
        let input = inputs
            .first()
            .filter(|input| {
                input.dtype == DataType::Float32 && input.shape == self.input && dense(input)
            })
            .ok_or_else(malformed)?;
        let sizes = if matches!(self.spec.parts, Parts::Input) {
            let value = inputs
                .get(1)
                .filter(|input| {
                    input.dtype == DataType::Int64
                        && input.shape == [self.spec.output_count]
                        && dense(input)
                })
                .ok_or_else(malformed)?;
            let pointer = value.data_ptr::<i64>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(malformed());
            }
            // SAFETY: the dense host sizes tensor covers the validated count.
            Some(unsafe { std::slice::from_raw_parts(pointer, self.spec.output_count) })
        } else {
            None
        };
        let (axis, sizes) = self
            .spec
            .plan(&self.input, sizes)
            .map_err(EpError::KernelFailed)?;
        if sizes.len() != outputs.len() || sizes.contains(&0) {
            return Err(EpError::KernelFailed(
                "ML Drift Split needs one nonempty tensor for each output".into(),
            ));
        }
        let source = input.data_ptr::<f32>();
        if source.is_null() || !source.is_aligned() {
            return Err(malformed());
        }
        let mut destinations = Vec::with_capacity(outputs.len());
        let mut shapes = Vec::with_capacity(outputs.len());
        for (output, &size) in outputs.iter_mut().zip(&sizes) {
            let mut expected = self.input.clone();
            expected[axis] = size;
            let pointer = output.data_ptr_mut::<f32>();
            if output.shape != expected
                || output.dtype != DataType::Float32
                || !output.device.device_type.is_host_accessible()
                || !output.is_contiguous()
                || output.is_absent()
                || pointer.is_null()
                || !pointer.is_aligned()
            {
                return Err(EpError::KernelFailed(format!(
                    "ML Drift Split output requires dense FP32 shape {expected:?}, got {:?}",
                    output.shape
                )));
            }
            shapes.push(
                super::super::axis_view(&expected, axis)
                    .ok_or_else(malformed)?
                    .0,
            );
            destinations.push(pointer.cast::<c_void>());
        }
        let mut guard = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift Split graph cache lock was poisoned".into())
        })?;
        if !guard
            .as_ref()
            .is_some_and(|(previous, _)| *previous == sizes)
        {
            let (input, native_axis) =
                super::super::axis_view(&self.input, axis).ok_or_else(malformed)?;
            let mut program = RegionProgram::new(vec![input]);
            let mut result_ids = Vec::with_capacity(shapes.len());

            let mut start = 0;
            for shape in shapes {
                let mut geometry = [0, 0, 0, 0, 1, 1, 1, 1];
                geometry[native_axis] = start;
                start += shape[native_axis];
                result_ids.push(program.emit(SLICE, 0, 0, shape, geometry));
            }
            let handle = program.compile_handle(&self.backend, &result_ids, "compile Split")?;
            *guard = Some((
                sizes,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = guard.as_ref().ok_or_else(malformed)?;
        let mut error = [0; 1024];
        // SAFETY: validated input and disjoint outputs are borrowed only for the synchronous call.
        let status = unsafe {
            graph
                .handle
                .run(&[source.cast()], &destinations, &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute Split", &error));
        }
        Ok(())
    }
}

pub(in super::super) struct PadKernel {
    pub(super) backend: Arc<Backend>,
    pub(super) spec: nxrt_ir::pad::Parameters,
    pub(super) input: Vec<usize>,
    pub(super) graph: Mutex<Option<(PadGeometry, DeviceGraph)>>,
}

#[derive(PartialEq, Eq)]
pub(super) struct PadGeometry {
    pub(super) plan: Vec<nxrt_ir::pad::PackedAxis>,
    pub(super) fill: u32,
}

impl PadKernel {
    pub(super) fn accepts_input(shape: &[usize]) -> bool {
        if shape.len() <= 4 {
            return shape.contains(&0) || bhwc(shape).is_some();
        }
        shape.contains(&0) || Self::flat(shape).is_some()
    }

    pub(super) fn flat(shape: &[usize]) -> Option<[i32; 4]> {
        let n = nxrt_ir::checked_numel(shape)?;
        (n > 0 && n <= (i32::MAX - 3) as usize).then_some([1, 1, 1, n as i32])
    }

    pub(in super::super) fn supports(
        spec: &nxrt_ir::pad::Parameters,
        shapes: &[nxrt_ir::Shape],
        types: &[DataType],
    ) -> bool {
        let Some(input) = shapes.first() else {
            return false;
        };
        if spec.pads.is_some() && input.iter().any(|dim| dim.as_static().is_none()) {
            return false;
        }
        let concrete = shapes
            .iter()
            .enumerate()
            .map(|(slot, shape)| {
                shape
                    .iter()
                    .map(|dim| {
                        dim.as_static()
                            .unwrap_or(if slot == 0 { 1 } else { usize::MAX })
                    })
                    .collect()
            })
            .collect::<Vec<_>>();
        Self::admits(spec, &concrete, types)
    }

    pub(in super::super) fn admits(
        spec: &nxrt_ir::pad::Parameters,
        shapes: &[Vec<usize>],
        types: &[DataType],
    ) -> bool {
        if types.first() != Some(&DataType::Float32) {
            return false;
        }
        let Some(input) = shapes.first().filter(|shape| Self::accepts_input(shape)) else {
            return false;
        };
        if spec.pads.is_some() {
            return spec.plan(input, None, None).is_ok();
        }
        let vector_len = |slot| match (types.get(slot), shapes.get(slot).map(Vec::as_slice)) {
            (Some(DataType::Int64 | DataType::Int32), Some([count])) => Some(*count),
            _ => None,
        };
        if spec.value_input
            && (types.get(2) != Some(&DataType::Float32)
                || shapes.get(2).is_none_or(|shape| !shape.is_empty()))
        {
            return false;
        }
        let axis_count = if spec.axes_input {
            let Some(count) = vector_len(3) else {
                return false;
            };
            count
        } else {
            input.len()
        };
        types.get(1) == Some(&DataType::Int64)
            && axis_count <= input.len()
            && vector_len(1) == Some(2 * axis_count)
    }

    pub(in super::super) fn prepare(
        backend: Arc<Backend>,
        spec: nxrt_ir::pad::Parameters,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let input = shapes
            .first()
            .filter(|shape| Self::accepts_input(shape))
            .ok_or_else(|| {
                EpError::KernelFailed("ML Drift Pad needs a representable input".into())
            })?;
        Ok(Box::new(Self {
            backend,
            spec,
            input: input.clone(),
            graph: Mutex::new(None),
        }))
    }
}

impl Kernel for PadKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        use nxrt_ir::pad::Mode;
        let dense = |input: &TensorView| {
            input.device.device_type.is_host_accessible()
                && input.is_contiguous()
                && !input.is_absent()
        };
        let data = inputs
            .first()
            .filter(|input| {
                dense(input) && input.dtype == DataType::Float32 && input.shape == self.input
            })
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift Pad data must be a dense host FP32 tensor of the compiled shape"
                        .into(),
                )
            })?;
        let values = |slot, name, int32| -> Result<Vec<i64>> {
            let bad = || {
                EpError::KernelFailed(format!(
                    "ML Drift Pad {name} must be a dense host integer vector"
                ))
            };
            let input: &TensorView = inputs.get(slot).ok_or_else(bad)?;
            let [count] = input.shape else {
                return Err(bad());
            };
            if !dense(input) {
                return Err(bad());
            }
            if *count == 0 {
                return Ok(Vec::new());
            }
            if input.dtype == DataType::Int64 {
                let pointer = input.data_ptr::<i64>();
                if pointer.is_null() || !pointer.is_aligned() {
                    return Err(bad());
                }
                // SAFETY: the dense INT64 input spans the validated number of entries.
                return Ok(unsafe { std::slice::from_raw_parts(pointer, *count) }.to_vec());
            }
            if int32 && input.dtype == DataType::Int32 {
                let pointer = input.data_ptr::<i32>();
                if pointer.is_null() || !pointer.is_aligned() {
                    return Err(bad());
                }
                // SAFETY: the dense INT32 input spans the validated number of entries.
                return Ok(unsafe { std::slice::from_raw_parts(pointer, *count) }
                    .iter()
                    .map(|&value| i64::from(value))
                    .collect());
            }
            Err(bad())
        };
        let pads = self
            .spec
            .pads
            .is_none()
            .then(|| values(1, "pads", false))
            .transpose()?;
        let axes = self
            .spec
            .axes_input
            .then(|| values(3, "axes", true))
            .transpose()?;
        let mut fill = self.spec.value;
        if self.spec.mode == Mode::Constant && self.spec.value_input {
            let bad = || {
                EpError::KernelFailed(
                    "ML Drift Pad constant value must be a dense host FP32 scalar".into(),
                )
            };
            let scalar = inputs
                .get(2)
                .filter(|value| {
                    dense(value) && value.dtype == DataType::Float32 && value.shape.is_empty()
                })
                .ok_or_else(bad)?;
            let pointer = scalar.data_ptr::<f32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(bad());
            }
            // SAFETY: the validated scalar addresses one FP32 element.
            fill = unsafe { pointer.read() };
        }
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift Pad requires one output".into(),
            ));
        };
        self.run(data, output, pads.as_deref(), axes.as_deref(), fill)
    }
}

impl PadKernel {
    pub(super) fn run(
        &self,
        data: &TensorView,
        output: &mut TensorMut,
        pads: Option<&[i64]>,
        axes: Option<&[i64]>,
        fill: f32,
    ) -> Result<()> {
        use nxrt_ir::pad::Mode;
        let plan = self
            .spec
            .plan(&self.input, pads, axes)
            .map_err(EpError::KernelFailed)?;
        let expected: Vec<_> = plan.iter().map(|axis| axis.output).collect();
        if output.dtype != DataType::Float32
            || output.shape != expected
            || !output.is_contiguous()
            || output.is_absent()
            || !output.device.device_type.is_host_accessible()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Pad requires dense FP32 output with shape {expected:?}, got {:?}",
                output.shape
            )));
        }
        data.validate()?;
        output.validate()?;
        if expected.contains(&0) {
            return Ok(());
        }
        let destination = output.data_ptr_mut::<f32>();
        if destination.is_null() || !destination.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift Pad requires aligned writable FP32 output".into(),
            ));
        }
        if self.spec.mode == Mode::Constant && plan.iter().any(|axis| axis.cropped == 0) {
            // SAFETY: the validated contiguous output covers these FP32 elements.
            unsafe { std::slice::from_raw_parts_mut(destination, output.byte_size() / 4) }
                .fill(fill);
            return Ok(());
        }
        let geometry = PadGeometry {
            plan,
            fill: fill.to_bits(),
        };
        let source = data.data_ptr::<f32>();
        if source.is_null() || !source.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift Pad requires aligned FP32 input".into(),
            ));
        }
        let mut guard = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift Pad graph cache lock was poisoned".into())
        })?;
        if !guard
            .as_ref()
            .is_some_and(|(previous, _)| *previous == geometry)
        {
            let handle = self.compile(&geometry.plan, &expected, fill)?;
            *guard = Some((
                geometry,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = guard
            .as_ref()
            .ok_or_else(|| EpError::KernelFailed("ML Drift Pad graph missing".into()))?;
        let mut error = [0; 1024];
        // SAFETY: buffers span the checked graph geometry through the synchronous run.
        let status = unsafe {
            graph
                .handle
                .run(&[source.cast()], &[destination.cast()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute Pad", &error));
        }
        Ok(())
    }
    pub(super) fn compile(
        &self,
        plan: &[nxrt_ir::pad::PackedAxis],
        expected: &[usize],
        fill: f32,
    ) -> Result<crate::drift::HostExecutable> {
        use nxrt_ir::pad::Mode;
        let invalid_geometry = || {
            EpError::KernelFailed("ML Drift Pad requires nonempty cropped and padded tensors within GPU index capacity".into())
        };
        if self.input.len() > 4 {
            let mut b = builder::Builder::new(&self.backend.builder_api)?;
            let input = b.float_input(Self::flat(&self.input).ok_or_else(invalid_geometry)?)?;
            let output = Self::flat(expected).ok_or_else(invalid_geometry)?;
            let code =
                layout_shader::logical_pad(&self.input, plan, self.spec.mode, fill.to_bits());
            let result = b.named_shader([(c"src", input)], output, &code)?;
            return b.finish(&[result]);
        }
        let cropped: Vec<_> = plan.iter().map(|axis| axis.cropped).collect();
        let mut starts = [0; 4];
        let cropped = bhwc(&cropped).ok_or_else(invalid_geometry)?;
        let mut padding = [0; 8];
        let output = bhwc(expected).ok_or_else(invalid_geometry)?;
        let shift = 4 - self.input.len();
        for (axis, entry) in plan.iter().enumerate() {
            let before = i32::try_from(entry.pad_begin).map_err(|_| invalid_geometry())?;
            let after = output[axis + shift] - cropped[axis + shift] - before;
            if after < 0 {
                return Err(invalid_geometry());
            }
            starts[axis + shift] =
                i32::try_from(entry.crop_start).map_err(|_| invalid_geometry())?;
            padding[axis + shift] = before;
            padding[axis + shift + 4] = after;
        }
        let input = bhwc(&self.input).ok_or_else(invalid_geometry)?;
        let mut program = RegionProgram::new(vec![input]);
        let fill_id = if self.spec.mode == Mode::Constant {
            program.constant(fill)
        } else {
            0
        };
        let crop = if cropped != input {
            let [b, h, w, c] = starts;
            program.emit(SLICE, 0, 0, cropped, [b, h, w, c, 1, 1, 1, 1])
        } else {
            0
        };
        let operation = match self.spec.mode {
            Mode::Constant => 52,
            Mode::Reflect => 53,
            Mode::Edge => 54,
            Mode::Wrap => 55,
        };
        let result = if padding == [0; 8] {
            program.pointwise(RESHAPE, crop, 0, output)
        } else {
            program.emit(operation, crop, fill_id, output, padding)
        };
        program.compile_handle(&self.backend, &[result], "compile Pad")
    }
}

pub(in super::super) struct CenterCropPad {
    pub(super) axes: Vec<usize>,
    pub(super) input: Vec<usize>,
}

impl CenterCropPad {
    pub(in super::super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "CenterCropPad"
            || opset < 18
            || !matches!(node.inputs(), [Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
            || node.attributes.keys().any(|key| key != "axes")
        {
            return None;
        }
        let [input, target] = shapes else { return None };
        bhwc(input)?;
        let axes = match node.attr("axes") {
            Some(axes) => nxrt_ir::squeeze::normalize_axes(axes.as_ints()?, input.len()).ok()?,
            None => (0..input.len()).collect(),
        };
        if target.as_slice() != [axes.len()] {
            return None;
        }
        Some(Self {
            axes,
            input: input.clone(),
        })
    }

    pub(in super::super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(CenterCropPadKernel {
            axes: self.axes,
            pad: PadKernel {
                backend,
                input: self.input,
                spec: nxrt_ir::pad::Parameters {
                    mode: nxrt_ir::pad::Mode::Constant,
                    pads: None,
                    value: 0.0,
                    value_input: false,
                    axes_input: false,
                },
                graph: Mutex::new(None),
            },
        })
    }
}

pub(super) struct CenterCropPadKernel {
    pub(super) axes: Vec<usize>,
    pub(super) pad: PadKernel,
}

impl Kernel for CenterCropPadKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, shape], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift CenterCropPad requires data, a shape vector, and one output".into(),
            ));
        };
        data.validate()?;
        shape.validate()?;
        output.validate()?;
        if data.dtype != DataType::Float32
            || data.shape != self.pad.input
            || shape.dtype != DataType::Int64
            || shape.shape != [self.axes.len()]
            || [data, shape].iter().any(|input| {
                !input.is_contiguous() || !input.device.device_type.is_host_accessible()
            })
        {
            return Err(EpError::KernelFailed(
                "ML Drift CenterCropPad needs dense host FP32 data and its INT64 shape vector"
                    .into(),
            ));
        }
        let target = if self.axes.is_empty() {
            &[]
        } else {
            let pointer = shape.data_ptr::<i64>();
            if !pointer.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift CenterCropPad shape vector is unaligned".into(),
                ));
            }
            // SAFETY: shape is a validated contiguous INT64 vector.
            unsafe { std::slice::from_raw_parts(pointer, self.axes.len()) }
        };
        let rank = self.pad.input.len();
        let mut pads = vec![0; 2 * rank];
        let mut expected = self.pad.input.clone();
        for (&axis, &size) in self.axes.iter().zip(target) {
            let size = i32::try_from(size).ok().filter(|&extent| extent >= 0).ok_or_else(|| {
                EpError::KernelFailed(format!("ML Drift CenterCropPad shape extent {size} at axis {axis} must fit a nonnegative i32"))
            })?;
            let delta = i64::from(size) - self.pad.input[axis] as i64;
            let before = delta / 2;
            pads[axis] = before;
            pads[rank + axis] = delta - before;
            expected[axis] = size as usize;
        }
        if output.shape != expected || output.dtype != DataType::Float32 {
            return Err(EpError::KernelFailed(format!(
                "ML Drift CenterCropPad expected FP32 output with shape {expected:?}, got {:?} {:?}",
                output.dtype, output.shape
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        self.pad.run(data, output, Some(&pads), None, 0.0)
    }
}
