use super::*;

/// The input geometry proves every present output's element count, even when
/// its declared shape is unresolved. Known output facts must agree with it.
pub(super) fn skip_norm_route(
    inputs: &[TensorMetadata<'_>],
    outputs: &[OutputMetadata<'_>],
    native_bf16_available: bool,
) -> Result<SkipNormRoute> {
    if inputs
        .first()
        .is_none_or(|input| input.dtype != DataType::BFloat16)
    {
        return Ok(SkipNormRoute::Direct);
    }
    let error = |message: String| {
        EpError::KernelFailed(format!(
            "cuda_ep SkipSimplifiedLayerNormalization: {message}; check BF16 input/output geometry before preparing workspace"
        ))
    };
    if !(3..=4).contains(&inputs.len()) || outputs.is_empty() || outputs.len() > 4 {
        return Err(error(format!(
            "expected 3-4 inputs and 1-4 outputs, got {} and {}",
            inputs.len(),
            outputs.len()
        )));
    }
    for (index, input) in inputs[..3].iter().enumerate() {
        if !input.present {
            return Err(error(format!("required input slot {index} is absent")));
        }
    }
    let shape = inputs[0].shape;
    let hidden = *shape
        .last()
        .ok_or_else(|| error("input must have rank >= 1".into()))?;
    if hidden == 0 {
        return Err(error("empty hidden (last) dimension".into()));
    }
    if inputs[1].dtype != DataType::BFloat16 {
        return Err(error(format!(
            "skip dtype {:?} must match BF16 input",
            inputs[1].dtype
        )));
    }
    for (index, input) in inputs
        .iter()
        .enumerate()
        .skip(2)
        .filter(|(_, input)| input.present)
    {
        if !matches!(input.dtype, DataType::BFloat16 | DataType::Float32) || input.shape != [hidden]
        {
            return Err(error(format!(
                "parameter slot {index} must be BF16 or F32 with shape [{hidden}], got {:?} {:?}",
                input.dtype, input.shape
            )));
        }
    }
    let broadcast = nxrt_ir::broadcast_shapes(shape, inputs[1].shape).map_err(EpError::Ir)?;
    if broadcast != shape {
        return Err(error(format!(
            "skip shape {:?} does not broadcast to input {shape:?}",
            inputs[1].shape
        )));
    }
    let elements = skip_norm_elements(shape, "input")?;
    let groups = skip_norm_elements(&shape[..shape.len() - 1], "group")?;
    let mut output_counts = [0usize; 4];
    for (index, output) in outputs.iter().enumerate() {
        let (dtype, known) = match output {
            OutputMetadata::Absent if index == 0 => {
                return Err(error("required output slot 0 is absent".into()));
            }
            OutputMetadata::Absent => continue,
            OutputMetadata::Unresolved { dtype } => (*dtype, None),
            OutputMetadata::Tensor { dtype, shape } => (*dtype, Some(shape.as_ref())),
        };
        let count = if index == 0 || index == 3 {
            elements
        } else {
            groups
        };
        let dtype_valid = if index == 0 || index == 3 {
            dtype == DataType::BFloat16
        } else {
            matches!(dtype, DataType::BFloat16 | DataType::Float32)
        };
        if !dtype_valid {
            return Err(error(format!(
                "output slot {index} has unsupported dtype {dtype:?} for BF16 normalization"
            )));
        }
        if let Some(output_shape) = known
            && (skip_norm_elements(output_shape, &format!("output slot {index}"))? != count
                || ((index == 0 || index == 3) && output_shape != shape))
        {
            return Err(error(format!(
                "output slot {index} shape {output_shape:?} must contain {count} elements{}",
                if index == 0 || index == 3 {
                    " and equal the input shape"
                } else {
                    ""
                }
            )));
        }
        output_counts[index] = count;
    }
    if native_bf16_available
        && elements == skip_norm_elements(inputs[1].shape, "skip")?
        && inputs.get(3).is_none_or(|bias| !bias.present)
    {
        return Ok(SkipNormRoute::Bf16Native);
    }
    let mut regions = [std::alloc::Layout::from_size_align(0, 16).expect("fixed alignment"); 8];
    if elements != 0 {
        for (index, input) in inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| input.present && input.dtype == DataType::BFloat16)
        {
            let bytes = skip_norm_elements(input.shape, &format!("input slot {index}"))?
                .checked_mul(4)
                .ok_or_else(|| {
                    error(format!(
                        "input slot {index} F32 staging byte count exceeds usize"
                    ))
                })?;
            regions[index] = std::alloc::Layout::from_size_align(bytes, 16).map_err(|_| {
                error(format!(
                    "input slot {index} F32 staging exceeds addressable capacity"
                ))
            })?;
        }
        for (index, count) in output_counts.into_iter().enumerate() {
            let bytes = count.checked_mul(4).ok_or_else(|| {
                error(format!(
                    "output slot {index} F32 staging byte count exceeds usize"
                ))
            })?;
            regions[index + 4] = std::alloc::Layout::from_size_align(bytes, 16).map_err(|_| {
                error(format!(
                    "output slot {index} F32 staging exceeds addressable capacity"
                ))
            })?;
        }
    }
    Ok(SkipNormRoute::Bf16Staged(WorkspaceLayout::new(regions)?))
}

pub(super) fn skip_stat_bf16_mask(outputs: &[TensorMut]) -> i32 {
    [1, 2]
        .into_iter()
        .enumerate()
        .fold(0, |mask, (bit, index)| {
            mask | if outputs
                .get(index)
                .is_some_and(|output| !output.is_absent() && output.dtype == DataType::BFloat16)
            {
                1 << bit
            } else {
                0
            }
        })
}

#[derive(Debug)]
pub(super) struct SkipBroadcastMetadataKey {
    pub(super) input_shape: Vec<usize>,
    pub(super) skip_shape: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(super) struct SkipBroadcastMetadataCache {
    pub(super) storage: DeviceMetadataCache<SkipBroadcastMetadataKey>,
}

impl SkipBroadcastMetadataCache {
    pub(super) fn new(runtime: Arc<CudaRuntime>) -> Self {
        Self {
            storage: DeviceMetadataCache::new(runtime),
        }
    }

    pub(super) fn reserve(
        &mut self,
        input_shape: &[usize],
        skip_shape: &[usize],
    ) -> Result<CUdeviceptr> {
        self.storage.get_or_prepare(
            "SkipSimplifiedLayerNorm broadcast metadata",
            |key| key.input_shape == input_shape && key.skip_shape == skip_shape,
            || {
                let metadata = skip_broadcast_metadata(input_shape, skip_shape)?;
                Ok((
                    SkipBroadcastMetadataKey {
                        input_shape: input_shape.to_vec(),
                        skip_shape: skip_shape.to_vec(),
                    },
                    u64_bytes(&metadata).to_vec(),
                ))
            },
        )
    }

    pub(super) fn device_graph_resource(&self) -> Option<DeviceGraphResource> {
        self.storage.device_graph_resource()
    }
}

impl SkipSimplifiedLayerNormKernel {
    /// Borrow one caller-funded staging layout for the complete widen/compute/
    /// narrow sequence. The common lane retains capacity and capture ownership.
    pub(super) fn run_bf16_via_f32(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        layout: WorkspaceLayout<8>,
        workspace: Option<WorkspaceView>,
        metadata: &mut SkipBroadcastMetadataCache,
    ) -> Result<bool> {
        let regions = layout.bind(workspace).map_err(|source| EpError::Backend {
            operation: "bind complete caller workspace for SkipSimplifiedLayerNormalization BF16 staging",
            source: Box::new(source),
        })?;
        if self.runtime.is_capturing()? && layout.bytes() != 0 {
            let used = WorkspaceView::new(
                workspace
                    .expect("nonempty layout binding required backing")
                    .ptr(),
                layout.bytes(),
            );
            self.runtime.require_registered_workspace_capture(
                used,
                "SkipSimplifiedLayerNormalization BF16 staging",
            )?;
        }
        let mut f32_inputs = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.iter().enumerate() {
            if input.dtype == DataType::BFloat16
                && !input.is_absent()
                && regions[index].bytes() != 0
            {
                let ptr = cuptr(regions[index].ptr().0);
                super::super::cast::launch_cast_raw(
                    &self.runtime,
                    cuptr(input.data_ptr::<u8>().cast()),
                    DataType::BFloat16,
                    ptr,
                    DataType::Float32,
                    input.numel(),
                )?;
                f32_inputs.push(TensorView::new(
                    DevicePtr(raw_ptr(ptr).cast_const()),
                    DataType::Float32,
                    input.shape,
                    input.strides,
                    input.device,
                ));
            } else {
                // Empty BF16 views still need the F32 dispatch dtype; no bytes
                // are read and the direct body exits for an empty batch.
                let mut view = *input;
                if !view.is_absent() && view.dtype == DataType::BFloat16 {
                    view.dtype = DataType::Float32;
                }
                f32_inputs.push(view);
            }
        }
        let mut f32_outputs = outputs
            .iter()
            .enumerate()
            .map(|(index, output)| {
                let view = TensorMut::new(
                    regions[index + 4].ptr(),
                    DataType::Float32,
                    output.shape,
                    output.strides,
                    output.device,
                );
                if output.is_absent() {
                    view.mark_absent()
                } else {
                    view
                }
            })
            .collect::<Vec<_>>();
        let capture_safe = self.run_direct(&f32_inputs, &mut f32_outputs, metadata)?;
        for (index, output) in outputs.iter_mut().enumerate() {
            if !output.is_absent() && output.numel() != 0 {
                super::super::cast::launch_cast_raw(
                    &self.runtime,
                    cuptr(regions[index + 4].ptr().0),
                    DataType::Float32,
                    cuptr(output.data_ptr_mut::<u8>().cast()),
                    output.dtype,
                    output.numel(),
                )?;
            }
        }
        Ok(capture_safe)
    }

    /// Native byte-exact bf16 fused Skip-RMSNorm. Preconditions (checked by the
    /// caller): input is bf16, the skip is dense (same element count), there is
    /// no bias, and the bf16 NVRTC headers are available. Mirrors the f16 path's
    /// validation but launches `skip_rmsnorm_bf16` with the same block-tree
    /// reduction config as `rmsnorm_bf16`, so a folded `Add → RMSNorm` seam is
    /// bit-identical to running the standalone `Add(bf16)` + `rmsnorm_bf16`.
    pub(super) fn run_bf16_native(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        metadata: &mut SkipBroadcastMetadataCache,
    ) -> Result<bool> {
        let op = "SkipSimplifiedLayerNormalization";
        let input = &inputs[0];
        let skip = &inputs[1];
        let gamma = &inputs[2];
        if skip.dtype != DataType::BFloat16 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: skip dtype {:?} must match input dtype BFloat16",
                skip.dtype
            )));
        }
        if outputs[0].dtype != DataType::BFloat16 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output dtype {:?} must match input dtype BFloat16",
                outputs[0].dtype
            )));
        }
        require_param_for_activation(op, "gamma", DataType::BFloat16, gamma.dtype)?;
        require_contiguous(op, "input", input.is_contiguous())?;
        require_contiguous(op, "skip", skip.is_contiguous())?;
        require_contiguous(op, "gamma", gamma.is_contiguous())?;
        require_contiguous(op, "output", outputs[0].is_contiguous())?;
        self.runtime.require_nvrtc_half_headers(op)?;

        let rank = input.shape.len();
        if rank == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: input must have rank >= 1"
            )));
        }
        let norm_size = input.shape[rank - 1];
        let num_groups: usize = input.shape[..rank - 1].iter().product();
        if norm_size == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: empty hidden (last) dimension"
            )));
        }
        if gamma.shape != [norm_size] {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: gamma shape {:?} must equal [{norm_size}]",
                gamma.shape
            )));
        }
        let broadcast = nxrt_ir::broadcast_shapes(input.shape, skip.shape).map_err(EpError::Ir)?;
        if broadcast != input.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: skip shape {:?} is not broadcastable to input shape {:?}",
                skip.shape, input.shape
            )));
        }
        if outputs[0].shape != input.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output shape {:?} must equal input shape {:?}",
                outputs[0].shape, input.shape
            )));
        }
        if num_groups == 0 {
            return Ok(false);
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let elements = input.numel() as u64;
            let groups = num_groups as u64;
            elements
                .saturating_mul(5)
                .saturating_add(groups.saturating_mul(4))
        });

        // Optional Mean/InvStdDev stat outputs may be declared in bf16 (they are
        // typically unused); track their precision so the kernel narrows.
        let mean_ptr = optional_bf16_stat_ptr(op, "Mean", outputs, 1, num_groups)?;
        let invstd_ptr = optional_bf16_stat_ptr(op, "InvStdDev", outputs, 2, num_groups)?;
        let stat_bf16_mask = skip_stat_bf16_mask(outputs);
        let sum_ptr = match outputs.get_mut(3).filter(|output| !output.is_absent()) {
            None => 0u64,
            Some(t) => {
                if t.dtype != DataType::BFloat16 {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: input_skip_bias_sum dtype {:?} must match input dtype BFloat16",
                        t.dtype
                    )));
                }
                if t.shape != input.shape {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: input_skip_bias_sum shape {:?} must equal input shape {:?}",
                        t.shape, input.shape
                    )));
                }
                cuptr(t.data_ptr_mut::<u8>() as *const c_void)
            }
        };
        let (groups_u, norm_i) = (
            u32::try_from(num_groups).map_err(|_| dim_overflow(op, "num_groups", num_groups))?,
            i32::try_from(norm_size).map_err(|_| dim_overflow(op, "norm_size", norm_size))?,
        );
        let rank_i = i32::try_from(rank).map_err(|_| dim_overflow(op, "rank", rank))?;
        let input_ptr = cuptr(input.data_ptr::<u8>() as *const c_void);
        let skip_ptr = cuptr(skip.data_ptr::<u8>() as *const c_void);
        let gamma_ptr = cuptr(gamma.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let metadata_ptr = metadata.reserve(input.shape, skip.shape)?;
        let dense_skip = i32::from(skip.numel() == input.numel());
        let bias_ptr = 0u64;
        let has_bias = 0i32;
        let gamma_is_bf16 = i32::from(gamma.dtype == DataType::BFloat16);
        let bias_is_bf16 = 0i32;
        let bf16_entry = "skip_rmsnorm_bf16_warp";
        nxrt_ep_api::record_kernel_variant!(
            "skip_rmsnorm_bf16",
            "SkipSimplifiedLayerNormalization hidden={norm_size}: native byte-exact bf16 \
             (bf16-rounded residual sum, rmsnorm_bf16 block-tree reduction)"
        );
        let func =
            self.runtime
                .nvrtc_function(SKIP_RMSNORM_MODULE, SKIP_RMSNORM_SRC, bf16_entry)?;
        let stream = self.runtime.stream();
        let mut builder = stream.launch_builder(&func);
        let groups_i = groups_u_i32(groups_u);
        builder
            .arg(&input_ptr)
            .arg(&skip_ptr)
            .arg(&gamma_ptr)
            .arg(&bias_ptr)
            .arg(&y_ptr)
            .arg(&sum_ptr)
            .arg(&mean_ptr)
            .arg(&invstd_ptr)
            .arg(&metadata_ptr)
            .arg(&rank_i)
            .arg(&groups_i)
            .arg(&norm_i)
            .arg(&has_bias)
            .arg(&dense_skip)
            .arg(&gamma_is_bf16)
            .arg(&bias_is_bf16)
            .arg(&stat_bf16_mask)
            .arg(&self.epsilon);
        // Match `rmsnorm_bf16` exactly (same block-tree reduction and f32
        // shared-memory bytes/thread) so the summation order is bit-identical:
        // both sides size their block from `norm_block_threads`, which is a pure
        // function of shape and device.
        let caps = self.runtime.capabilities();
        let cfg = self.runtime.reduction_launch_config(
            &func,
            groups_u,
            norm_block_threads(
                norm_size,
                groups_u as usize,
                caps.multiprocessor_count(),
                caps.max_threads_per_block(),
            ),
            std::mem::size_of::<f32>() as u32,
        )?;
        // SAFETY: all pointers reference validated device buffers; metadata holds
        // two rank-length u64 arrays (output shape and skip strides).
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err("launch skip_rmsnorm_bf16", e))?;
        Ok(num_groups == 1)
    }

    pub(super) fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        self.last_call_capture_safe.store(false, Ordering::Relaxed);
        let mut candidate = self.metadata.lock().map_err(|_| EpError::KernelFailed(
            "cuda_ep SkipSimplifiedLayerNormalization metadata state is poisoned; rebuild the provider before warming again".into(),
        ))?.clone();
        let capture_safe = self.run_candidate(inputs, outputs, workspace, &mut candidate)?;
        publish_metadata_candidate(
            &self.metadata,
            candidate,
            "SkipSimplifiedLayerNormalization",
        )?;
        self.last_call_capture_safe
            .store(capture_safe, Ordering::Relaxed);
        Ok(())
    }

    pub(super) fn run_candidate(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        metadata: &mut SkipBroadcastMetadataCache,
    ) -> Result<bool> {
        let op = "SkipSimplifiedLayerNormalization";
        if !(3..=4).contains(&inputs.len()) || outputs.is_empty() || outputs.len() > 4 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: expected 3-4 inputs and 1-4 outputs, got {} and {}; preserve optional slots",
                inputs.len(),
                outputs.len()
            )));
        }
        if inputs[0].dtype == DataType::BFloat16 {
            let input_metadata: [_; 4] = std::array::from_fn(|index| {
                inputs.get(index).map_or(
                    TensorMetadata::new(DataType::Float32, &[], false),
                    |input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()),
                )
            });
            let output_metadata: [_; 4] = std::array::from_fn(|index| {
                outputs
                    .get(index)
                    .map_or(OutputMetadata::Absent, OutputMetadata::from_view)
            });
            let route = skip_norm_route(
                &input_metadata[..inputs.len()],
                &output_metadata[..outputs.len()],
                self.native_bf16_available,
            )?;
            for (index, input) in inputs
                .iter()
                .enumerate()
                .filter(|(_, input)| !input.is_absent())
            {
                require_contiguous(
                    op,
                    ["input", "skip", "gamma", "bias"][index],
                    input.is_contiguous(),
                )?;
            }
            for (index, output) in outputs
                .iter()
                .enumerate()
                .filter(|(_, output)| !output.is_absent())
            {
                require_contiguous(
                    op,
                    ["Y", "Mean", "InvStdDev", "residual sum"][index],
                    output.is_contiguous(),
                )?;
            }
            match route {
                SkipNormRoute::Bf16Native => self.run_bf16_native(inputs, outputs, metadata),
                SkipNormRoute::Bf16Staged(layout) => {
                    self.run_bf16_via_f32(inputs, outputs, layout, workspace, metadata)
                }
                SkipNormRoute::Direct => unreachable!("BF16 route classified above"),
            }
        } else {
            self.run_direct(inputs, outputs, metadata)
        }
    }

    pub(super) fn run_direct(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        metadata: &mut SkipBroadcastMetadataCache,
    ) -> Result<bool> {
        let op = "SkipSimplifiedLayerNormalization";
        let input = &inputs[0];
        let skip = &inputs[1];
        let gamma = &inputs[2];
        let bias = inputs.get(3).filter(|bias| !bias.is_absent());
        require_f16_or_f32(op, "input", input.dtype)?;
        let is_half = input.dtype == DataType::Float16;
        if skip.dtype != input.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: skip dtype {:?} must match input dtype {:?}",
                skip.dtype, input.dtype
            )));
        }
        if outputs[0].dtype != input.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output dtype {:?} must match input dtype {:?}",
                outputs[0].dtype, input.dtype
            )));
        }
        if is_half {
            require_f16_or_f32(op, "gamma", gamma.dtype)?;
        } else {
            require_f32(op, "gamma", gamma.dtype)?;
        }
        require_contiguous(op, "input", input.is_contiguous())?;
        require_contiguous(op, "skip", skip.is_contiguous())?;
        require_contiguous(op, "gamma", gamma.is_contiguous())?;
        require_contiguous(op, "output", outputs[0].is_contiguous())?;
        if is_half {
            self.runtime.require_nvrtc_half_headers(op)?;
        }

        let rank = input.shape.len();
        if rank == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: input must have rank >= 1"
            )));
        }
        let norm_size = input.shape[rank - 1];
        let num_groups: usize = input.shape[..rank - 1].iter().product();
        if norm_size == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: empty hidden (last) dimension"
            )));
        }
        if gamma.shape != [norm_size] {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: gamma shape {:?} must equal [{norm_size}]",
                gamma.shape
            )));
        }
        let bias_ptr = optional_norm_vec_ptr(op, "bias", bias, norm_size, is_half)?;
        let broadcast = nxrt_ir::broadcast_shapes(input.shape, skip.shape).map_err(EpError::Ir)?;
        if broadcast != input.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: skip shape {:?} is not broadcastable to input shape {:?}",
                skip.shape, input.shape
            )));
        }
        if outputs[0].shape != input.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output shape {:?} must equal input shape {:?}",
                outputs[0].shape, input.shape
            )));
        }
        if num_groups == 0 {
            return Ok(false);
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let elements = input.numel() as u64;
            let groups = num_groups as u64;
            let mut flops = elements
                .saturating_mul(5)
                .saturating_add(groups.saturating_mul(4));
            if bias.is_some() {
                flops = flops.saturating_add(elements);
            }
            flops
        });

        // Optional Mean/InvStdDev stat outputs may be f16 in a half graph (they
        // are typically unused). Track their precision so the kernel narrows.
        let gamma_is_half = i32::from(gamma.dtype == DataType::Float16);
        let bias_is_half = i32::from(bias.is_some_and(|b| b.dtype == DataType::Float16));
        let (mean_ptr, invstd_ptr, stat_is_half) = if is_half {
            let mean = optional_half_stat_ptr(op, "Mean", outputs, 1, num_groups)?;
            let invstd = optional_half_stat_ptr(op, "InvStdDev", outputs, 2, num_groups)?;
            let stat_half = i32::from(
                outputs.get(1).is_some_and(|t| t.dtype == DataType::Float16)
                    || outputs.get(2).is_some_and(|t| t.dtype == DataType::Float16),
            );
            (mean, invstd, stat_half)
        } else {
            let (mean, invstd) = optional_stat_ptrs(op, outputs, num_groups)?;
            (mean, invstd, 0)
        };
        let sum_ptr = match outputs.get_mut(3).filter(|output| !output.is_absent()) {
            None => 0u64,
            Some(t) => {
                if t.dtype != input.dtype {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: input_skip_bias_sum dtype {:?} must match input dtype {:?}",
                        t.dtype, input.dtype
                    )));
                }
                if t.shape != input.shape {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: input_skip_bias_sum shape {:?} must equal input shape {:?}",
                        t.shape, input.shape
                    )));
                }
                cuptr(t.data_ptr_mut::<u8>() as *const c_void)
            }
        };
        let (groups_u, norm_i) = (
            u32::try_from(num_groups).map_err(|_| dim_overflow(op, "num_groups", num_groups))?,
            i32::try_from(norm_size).map_err(|_| dim_overflow(op, "norm_size", norm_size))?,
        );
        let rank_i = i32::try_from(rank).map_err(|_| dim_overflow(op, "rank", rank))?;
        let has_bias = i32::from(bias_ptr != 0);
        let input_ptr = cuptr(input.data_ptr::<u8>() as *const c_void);
        let skip_ptr = cuptr(skip.data_ptr::<u8>() as *const c_void);
        let gamma_ptr = cuptr(gamma.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let metadata_ptr = metadata.reserve(input.shape, skip.shape)?;
        let dense_skip = i32::from(skip.numel() == input.numel());
        let selection = select_skip_rmsnorm_variant(
            is_half,
            dense_skip != 0,
            norm_size,
            bias_ptr != 0,
            gamma_is_half != 0,
        );
        let variant_name = match selection.variant {
            SkipRmsnormVariant::F32Dense => "skip_rmsnorm_f32_dense",
            SkipRmsnormVariant::F32 => "skip_rmsnorm_f32",
            SkipRmsnormVariant::F16Generic => "skip_rmsnorm_f16_generic",
            SkipRmsnormVariant::F16WarpHalf4 => "skip_rmsnorm_f16_warp_half4",
        };
        // Decode/speculative-verify grids (few rows) route the one-warp half4
        // path through the multi-warp block kernel so the single row is spread
        // over a whole block, hiding the Long-Scoreboard global-load latency the
        // lone warp cannot. Prefill (many rows) keeps the byte-identical warp
        // kernel. The residual/sum outputs stay byte-identical either way; only
        // the fp32 sum-of-squares reduction order changes.
        let use_skip_block = matches!(selection.variant, SkipRmsnormVariant::F16WarpHalf4)
            && groups_u <= SKIP_RMSNORM_BLOCK_MAX_GROUPS;
        // The block-tree kernels finish the intra-warp offsets (<= 16) of the
        // sum-of-squares reduction with `__shfl_down_sync` in registers rather
        // than through shared memory, dropping 5 `__syncthreads` and 5 shared
        // read/write rounds per row. The pairing/order (and `__fadd_rn`
        // rounding) is bit-identical to the shared tree, proven by the
        // `warp_reduce` byte-for-byte unit tests, so there is nothing to choose
        // between them and no lever to choose it with. The one-warp
        // `warp_half4` and generic `skip_rmsnorm_f16` paths already reduce via
        // `__shfl` and have no shared tail to hoist.
        let entry = if use_skip_block {
            "skip_rmsnorm_f16_block_half4_warp"
        } else {
            match selection.variant {
                SkipRmsnormVariant::F32Dense => "skip_rmsnorm_f32_dense_warp",
                SkipRmsnormVariant::F32 => "skip_rmsnorm_f32_warp",
                _ => selection.entry,
            }
        };
        nxrt_ep_api::record_kernel_variant!(
            variant_name,
            "SkipSimplifiedLayerNormalization hidden={norm_size}: {}",
            selection.reason
        );
        let func = self
            .runtime
            .nvrtc_function(SKIP_RMSNORM_MODULE, SKIP_RMSNORM_SRC, entry)?;
        let stream = self.runtime.stream();
        let mut builder = stream.launch_builder(&func);
        let groups_i = groups_u_i32(groups_u);
        builder
            .arg(&input_ptr)
            .arg(&skip_ptr)
            .arg(&gamma_ptr)
            .arg(&bias_ptr)
            .arg(&y_ptr)
            .arg(&sum_ptr)
            .arg(&mean_ptr)
            .arg(&invstd_ptr)
            .arg(&metadata_ptr)
            .arg(&rank_i)
            .arg(&groups_i)
            .arg(&norm_i)
            .arg(&has_bias);
        if is_half {
            builder
                .arg(&dense_skip)
                .arg(&gamma_is_half)
                .arg(&bias_is_half)
                .arg(&stat_is_half)
                .arg(&self.epsilon);
        } else {
            builder.arg(&self.epsilon);
        }
        // SAFETY: all pointers reference validated device buffers; metadata has
        // two rank-length u64 arrays describing the output shape and skip strides.
        let cfg = if use_skip_block {
            // Multi-warp block per row: `reduction_launch_config` sizes the
            // power-of-two thread count and the `red[tid]` dynamic shared memory.
            self.runtime.reduction_launch_config(
                &func,
                groups_u,
                SKIP_RMSNORM_BLOCK_THREADS,
                std::mem::size_of::<f32>() as u32,
            )?
        } else if is_half {
            LaunchConfig {
                grid_dim: (groups_u, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            let preferred_threads = preferred_norm_block_threads(
                norm_size,
                self.runtime.capabilities().max_threads_per_block(),
            );
            self.runtime.reduction_launch_config(
                &func,
                groups_u,
                preferred_threads,
                std::mem::size_of::<f32>() as u32,
            )?
        };
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err(&format!("launch {entry}"), e))?;
        // Capture-safety at query-width > 1 (speculative-decode M=K). The launch
        // grid is static (`groups_u` fixed for a fixed shape), no mid-kernel
        // sync / host read-back / device alloc-free happens on the hot path, and
        // the shape-keyed `SkipBroadcastMetadataCache` already rejects any
        // shape change (which includes a change in `num_groups`, since it keys on
        // the full input/skip shape) mid-capture — the same pre-warmed
        // cold-miss safety valve the Marlin repack cache uses. So a fixed,
        // pre-warmed M=K shape records and replays safely just like decode's
        // M=1; the earlier `num_groups == 1` restriction was conservative, not a
        // real capture hazard, and kept every batched (speculative-verify /
        // prefill) node declaring KernelCaptureUnsupported. BF16 staging binds
        // the admitted caller lane and verifies its real capture pin.
        Ok(true)
    }
}

impl Kernel for SkipSimplifiedLayerNormKernel {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.private_rewrite
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if !self.private_rewrite {
            return Ok(None);
        }
        private_skip_rmsnorm_output_shapes(inputs).map(Some)
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Ready(
            skip_norm_route(inputs, outputs, self.native_bf16_available)?.requirement(),
        ))
    }
    fn supports_strided_input(&self, _idx: usize) -> bool {
        false
    }
    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        let mut resources = Vec::with_capacity(1);
        if let Ok(metadata) = self.metadata.lock()
            && let Some(resource) = metadata.device_graph_resource()
        {
            resources.push(resource);
        }
        resources
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        if self.last_call_capture_safe.load(Ordering::Relaxed) {
            nxrt_ep_api::CaptureSupport::Supported
        } else {
            nxrt_ep_api::CaptureSupport::unsupported(
                "SkipSimplifiedLayerNormalization shape/dtype signature does not match the warmed capture signature (pre-warm the fixed M=K shape before capture)",
            )
        }
    }
}

pub(super) fn private_skip_rmsnorm_output_shapes(
    inputs: &[TensorMetadata<'_>],
) -> Result<Vec<Vec<usize>>> {
    if let [a, b, scale] = inputs
        && a.present
        && b.present
        && scale.present
        && a.shape == b.shape
        && let Some((width, leading)) = a.shape.split_last()
        && scale.shape == [*width]
    {
        return Ok(vec![
            a.shape.to_vec(),
            leading.to_vec(),
            leading.to_vec(),
            a.shape.to_vec(),
        ]);
    }
    Err(EpError::KernelFailed(
        "CUDA private residual RMSNorm requires equal residual shapes and a scale vector matching their last axis; rebuild from the original Add and RMSNormalization".into(),
    ))
}

// ─────────────────────────── SkipLayerNormalization ─────────────────────────

/// Factory reading `epsilon` (default 1e-5). SkipLayerNorm always normalizes the
/// last dimension (hidden size), so it takes no `axis`.
pub struct SkipLayerNormFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for SkipLayerNormFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let epsilon = node
            .attr("epsilon")
            .and_then(|a| a.as_float())
            .unwrap_or(1e-5);
        Ok(Box::new(SkipLayerNormKernel {
            epsilon,
            runtime: self.runtime.clone(),
            last_call_capture_safe: AtomicBool::new(false),
        }))
    }
}

/// Fused f32/f16/bf16 SkipLayerNormalization kernel (`com.microsoft`).
///
/// Inputs: `input`, `skip`, `gamma`, optional `beta`, optional `bias`.
/// Outputs: `output`, optional `mean`, optional `inv_std_var`, optional
/// `input_skip_bias_sum` (positional slots 1..=3).
#[derive(Debug)]
pub struct SkipLayerNormKernel {
    pub(super) epsilon: f32,
    pub(super) runtime: Arc<CudaRuntime>,
    pub(super) last_call_capture_safe: AtomicBool,
}
