use super::*;

impl MatMulNBitsKernel {
    /// Route already-initialized FP16 execution without resetting resources.
    /// BF16 staging holds its arena borrow while entering this same dispatch.
    pub(super) fn dispatch_f16(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        parts: MatMulNBitsWorkspaceParts,
    ) -> Result<()> {
        if self.gate_up_swiglu {
            self.run_f16_gate_up_swiglu(inputs, outputs, parts)
        } else {
            self.run_f16(inputs, outputs, parts)
        }
    }

    /// BFloat16-activation path. The tuned int4/int8 GEMV/GEMM kernels are
    /// implemented for Float16 and Float32 activations only, so BFloat16 inputs
    /// are staged through Float16: every BFloat16 operand (activation, scales,
    /// and any fused residual/gamma) is converted into a scratch Float16 buffer,
    /// the reused fp16 path runs the actual matmul against the still-quantized
    /// int4/int8 weights, and the Float16 result is converted back to BFloat16.
    ///
    /// Only the small activation/scale/output buffers are converted; the packed
    /// weights (the memory-bound term in decode) keep their int4/int8 layout, so
    /// the extra work is a handful of pointwise casts per node. Float16 losslessly
    /// represents the post-normalization magnitudes MatMulNBits consumes here.
    /// Capture eligibility follows the selected FP16 route and its retained
    /// staging resources; conversion contents are refreshed for dynamic inputs.
    pub(super) fn run_bf16(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        require_dtype("A", inputs[0].dtype, DataType::BFloat16)?;
        require_dtype("Y", outputs[0].dtype, DataType::BFloat16)?;

        let a = &inputs[0];
        if a.is_absent() || a.shape.last() != Some(&self.k) {
            return Err(error(format!(
                "A must be present with trailing K={}, got {:?}; provide the activation geometry",
                self.k, a.shape
            )));
        }
        let expected_output_shape = [&a.shape[..a.shape.len() - 1], &[self.n]].concat();
        if outputs[0].shape != expected_output_shape {
            return Err(error(format!(
                "Y must have shape {expected_output_shape:?}, got {:?}",
                outputs[0].shape
            )));
        }
        for (index, input) in inputs.iter().enumerate() {
            if !input.is_absent() && input.dtype == DataType::BFloat16 && !input.is_contiguous() {
                return Err(error(format!(
                    "BF16 input {index} must be contiguous; materialize it before MatMulNBits"
                )));
            }
        }
        let parts = self.bind_workspace(inputs, workspace)?;
        let capturing = self.runtime.is_capturing()?;
        if capturing && let Some(used) = parts.used {
            self.runtime
                .require_registered_workspace_capture(used, "MatMulNBits BF16 staging")?;
        }
        let cache_slots = bf16_scale_slots(self.gate_up_swiglu);
        let is_cached = |index: usize, input: &TensorView| {
            !input.is_absent()
                && bf16_scale_input_is_cacheable(
                    &self.constant_inputs,
                    self.gate_up_swiglu,
                    index,
                    input.dtype,
                )
        };
        let out_n = checked_matmul_rows(a.shape)?
            .checked_mul(self.n)
            .ok_or_else(|| error("BF16 output extent overflows; reduce the output shape"))?;

        // Stage the constant scale slots once into the persistent cache (this is
        // allocation-free on every call after the first warmup call, so the
        // captured decode graph only replays cache hits).
        let mut cached = [None; MATMUL_MAX_INPUTS];
        let mut consts = [(0, 0); BF16_MAX_CACHED_SCALES];
        let mut indices = [0; BF16_MAX_CACHED_SCALES];
        let mut count = 0;
        for &index in cache_slots {
            if let Some(input) = inputs.get(index).filter(|input| is_cached(index, input)) {
                indices[count] = index;
                consts[count] = (
                    cuptr(input.data_ptr::<u8>() as *const c_void),
                    parts.input_elements[index],
                );
                count += 1;
            }
        }
        let prepared = if count != 0 {
            let cache = &self.bf16_const_cache;
            let read = cache.staged(&self.runtime, &consts[..count], capturing)?;
            for index in 0..count {
                cached[indices[index]] = Some(read.pointers[index]);
            }
            Some(read)
        } else {
            None
        };
        let mut f16_inputs = std::array::from_fn::<_, MATMUL_MAX_INPUTS, _>(|_| {
            TensorView::absent(DataType::Undefined)
        });
        for (index, input) in inputs.iter().enumerate() {
            if let Some(ptr) = cached[index] {
                f16_inputs[index] = TensorView::new(
                    DevicePtr(raw_ptr(ptr).cast_const()),
                    DataType::Float16,
                    input.shape,
                    input.strides,
                    input.device,
                );
            } else if let Some(region) = parts.inputs[index] {
                let ptr = cuptr(region.ptr().0.cast_const());
                super::super::cast::launch_cast_raw(
                    &self.runtime,
                    cuptr(input.data_ptr::<u8>() as *const c_void),
                    DataType::BFloat16,
                    ptr,
                    DataType::Float16,
                    parts.input_elements[index],
                )?;
                f16_inputs[index] = TensorView::new(
                    DevicePtr(raw_ptr(ptr).cast_const()),
                    DataType::Float16,
                    input.shape,
                    input.strides,
                    input.device,
                );
            } else {
                f16_inputs[index] = *input;
            }
        }
        let result = parts.result.ok_or_else(|| error("BF16 staging result region is absent; query and pass the BF16 workspace requirement"))?;
        let out_ptr = cuptr(result.ptr().0.cast_const());
        let out_shape = outputs[0].shape;
        let out_strides = outputs[0].strides;
        let out_device = outputs[0].device;
        let mut y_f16 = TensorMut::new(
            DevicePtrMut(raw_ptr(out_ptr)),
            DataType::Float16,
            out_shape,
            out_strides,
            out_device,
        );
        // Offer the real bf16 output to the fp16 path: the split-K decode GEMVs
        // can narrow into it directly and save this node's staging cast. The
        // offer is restored (not just cleared) so a nested bf16 call cannot
        // strand an outer one, and it is restored before `?` so an error cannot
        // leave it published.
        let dst_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let offer = Some(Bf16DirectOut {
            staging: out_ptr,
            dst: dst_ptr,
            elements: out_n,
            taken: false,
        });
        let previous = BF16_DIRECT_OUT.with(|cell| cell.replace(offer));
        // Do not restart call initialization: preserve constant-resource use
        // facts and carry the already-bound prefill/BLAS regions through dispatch.
        let run_result = self.dispatch_f16(
            &f16_inputs[..inputs.len()],
            std::slice::from_mut(&mut y_f16),
            parts.prefill,
        );
        let settled = BF16_DIRECT_OUT.with(|cell| cell.replace(previous));
        run_result?;
        if !settled.is_some_and(|offer| offer.taken) {
            super::super::cast::launch_cast_raw(
                &self.runtime,
                out_ptr,
                DataType::Float16,
                dst_ptr,
                DataType::BFloat16,
                out_n,
            )?;
        }
        // Keep the exact prepared owner through all consumer/cast submissions,
        // even if a later call replaces the cache's current signature.
        drop(prepared);
        // Preserve the capture-eligibility flag set by the selected FP16 route.
        // Staging casts are ordered against caller backing and constant owners.
        Ok(())
    }

    /// Direct fp16-activation x int4/int8-weight path. Scales may be fp16 or
    /// f32. M=1 uses the capture-safe decode GEMVs; M>1 uses a portable tiled
    /// CUDA-core GEMM with fp32 accumulation and fp16 output.
    pub(super) fn run_f16(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        parts: MatMulNBitsWorkspaceParts,
    ) -> Result<()> {
        require_dtype("A", inputs[0].dtype, DataType::Float16)?;
        require_dtype("B", inputs[1].dtype, DataType::Uint8)?;
        let scales_fp16 = match inputs[2].dtype {
            DataType::Float16 => true,
            DataType::Float32 => false,
            other => {
                return Err(error(format!(
                    "scales must have dtype Float16 or Float32 for fp16 activations, got {other:?}"
                )));
            }
        };
        require_dtype("Y", outputs[0].dtype, DataType::Float16)?;

        let a_shape = inputs[0].shape;
        if a_shape.is_empty() || a_shape[a_shape.len() - 1] != self.k {
            return Err(error(format!(
                "A must have rank >= 1 and last dimension K={}, got {:?}",
                self.k, a_shape
            )));
        }
        let expected_output_shape = [&a_shape[..a_shape.len() - 1], &[self.n]].concat();
        if outputs[0].shape != expected_output_shape {
            return Err(error(format!(
                "Y must have shape {expected_output_shape:?}, got {:?}",
                outputs[0].shape
            )));
        }

        let k_blocks = self.k.div_ceil(self.block_size);
        let blob_size = self.block_size * self.bits / 8;
        require_shape("B", inputs[1].shape, &[self.n, k_blocks, blob_size])?;
        require_flat_or_matrix_shape("scales", inputs[2].shape, self.n, k_blocks)?;

        let zero_points = optional_input(inputs, 3);
        let zp_row_bytes = (k_blocks * self.bits).div_ceil(8);
        if let Some(zero_points) = zero_points {
            require_dtype("zero_points", zero_points.dtype, DataType::Uint8)?;
            require_flat_or_matrix_shape("zero_points", zero_points.shape, self.n, zp_row_bytes)?;
        }
        let group_indices = optional_input(inputs, 4);
        let bias = optional_input(inputs, 5);
        let rows = a_shape[..a_shape.len() - 1].iter().product::<usize>();
        if let Some(bias) = bias {
            require_dtype("bias", bias.dtype, DataType::Float16)?;
            // A folded residual epilogue binds the residual activation into this
            // same slot: `[1, 1, N]` (N elements) at decode, or `[1, S, N]`
            // (rows * N elements) at prefill. A genuine broadcast bias is `[N]`.
            if bias.numel() != self.n && bias.numel() != rows * self.n {
                return Err(error(format!(
                    "bias must have {} elements (broadcast [N]) or {} elements (per-token \
                     [1, S, N] residual), got {:?}",
                    self.n,
                    rows * self.n,
                    bias.shape
                )));
            }
        }
        let gamma = optional_input(inputs, 6);
        if self.rmsnorm_prologue {
            let gamma = gamma.ok_or_else(|| {
                error("rmsnorm_prologue fusion requires the normalization weight at input 6")
            })?;
            require_gamma_dtype(gamma.dtype)?;
            require_shape("gamma", gamma.shape, &[self.k])?;
        }

        for (name, contiguous) in [
            ("A", inputs[0].is_contiguous()),
            ("B", inputs[1].is_contiguous()),
            ("scales", inputs[2].is_contiguous()),
            (
                "zero_points",
                zero_points.is_none_or(TensorView::is_contiguous),
            ),
            ("bias", bias.is_none_or(TensorView::is_contiguous)),
            ("gamma", gamma.is_none_or(TensorView::is_contiguous)),
            ("Y", outputs[0].is_contiguous()),
        ] {
            if !contiguous {
                return Err(error(format!(
                    "{name} must be contiguous on the CUDA execution provider"
                )));
            }
        }

        let m = checked_matmul_rows(a_shape)?;
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let mut flops = (m as u64)
                .saturating_mul(self.n as u64)
                .saturating_mul(self.k as u64)
                .saturating_mul(2);
            if bias.is_some() {
                flops = flops.saturating_add((m as u64).saturating_mul(self.n as u64));
            }
            if self.rmsnorm_prologue {
                let elements = (m as u64).saturating_mul(self.k as u64);
                flops = flops
                    .saturating_add(elements.saturating_mul(4))
                    .saturating_add((m as u64).saturating_mul(4));
            }
            flops
        });
        // Non-block-32 layouts are served by the model-agnostic general-block-size
        // fp16 kernels (int4/int8 decode GEMV + int4/int8 prefill GEMM). The tuned
        // block-32 fusions (rmsnorm prologue, gate/up SwiGLU, down-projection) are
        // gated to block_size==32 in the optimizer, so a non-block-32 node always
        // arrives here as a plain int4/int8 GEMV/GEMM. The general-block-size GEMV
        // selects the packed layout from `bits`, so bits==8 with a non-block-32
        // width routes to it just like int4 does.
        if group_indices.is_some() {
            return Err(error(
                "MatMulNBits CUDA fp16 activations do not support g_idx. Why: the block-32 fp16 \
                 kernels map each K block directly to its scale and zero point and do not implement \
                 group remapping. How to fix: omit g_idx, provide f32 activations, or select another \
                 execution provider",
            ));
        }

        if m == 0 {
            self.last_call_capture_safe.store(false, Ordering::Relaxed);
            return Ok(());
        }

        if m > 1 {
            // Small-batch decode fast path: for M within the crossover bound,
            // reuse the capture-safe single-row decode GEMV once per row instead
            // of the tiled prefill GEMM. The tiled GEMM tiles M in 16-row blocks,
            // so M=2..16 pay the same M-independent full-weight-grid pass; the
            // looped GEMV instead reads the weights once per row and skips that
            // fixed overhead, which is faster while M x gemv_step < tiled_step
            // (measured crossover ~11 on qwen05b-q4; see DECODE_GEMV_LOOP_MAX_M_*).
            // Excludes the fused SwiGLU/decomposed-SiLU epilogues, which have no
            // single-row GEMV equivalent in `dispatch_f16_decode_gemv_row`.
            //
            // Numerics: each row is computed byte-identically to a single-sequence
            // (M==1) decode of that row — the strongest batching-correctness
            // guarantee (a batched row produces the same tokens as if run alone).
            // Capture-safe: every per-row launch is static-grid, allocation- and
            // sync-free, so the batch decode graph captures and replays it.
            // Streaming: the resident weight is read M times from VRAM, not
            // re-streamed, so the weight-offload HtoD 1/N amortization is intact.
            if f16_decode_row_loop(
                m,
                self.k,
                self.gate_up_swiglu,
                self.rmsnorm_prologue,
                self.decomposed_silu,
                DECODE_GEMV_LOOP_MAX_M,
            ) {
                nxrt_ep_api::record_kernel_variant!(
                    "gemv_f16_batched_loop",
                    "M={} small-batch decode: {} single-row decode GEMV launches (one per row), \
                     each byte-identical to M==1 decode; skips the tiled prefill GEMM's \
                     M-independent full-weight-grid pass",
                    m,
                    m
                );
                self.last_call_capture_safe.store(true, Ordering::Relaxed);
                let per_token_bias =
                    bias.filter(|b| b.numel() == m * self.n && m * self.n != self.n);
                let a_base = inputs[0].data_ptr::<u8>();
                let y_base = outputs[0].data_ptr_mut::<u8>();
                let bias_base = per_token_bias.map(|b| b.data_ptr::<u8>());
                let a_row_shape = [1usize, self.k];
                let a_row_strides = [self.k as i64, 1];
                let y_row_shape = [1usize, self.n];
                let y_row_strides = [self.n as i64, 1];
                let a_row_bytes = self.k * 2; // fp16 activation
                let y_row_bytes = self.n * 2; // fp16 output / residual
                for row in 0..m {
                    let a_row = TensorView::new(
                        DevicePtr(a_base.wrapping_add(row * a_row_bytes) as *const c_void),
                        DataType::Float16,
                        &a_row_shape,
                        &a_row_strides,
                        inputs[0].device,
                    );
                    let mut y_row = TensorMut::new(
                        DevicePtrMut(y_base.wrapping_add(row * y_row_bytes) as *mut c_void),
                        DataType::Float16,
                        &y_row_shape,
                        &y_row_strides,
                        outputs[0].device,
                    );
                    let bias_row = bias_base.map(|base| {
                        TensorView::new(
                            DevicePtr(base.wrapping_add(row * y_row_bytes) as *const c_void),
                            DataType::Float16,
                            &y_row_shape,
                            &y_row_strides,
                            inputs[0].device,
                        )
                    });
                    let bias_ref = match bias_row {
                        Some(ref b) => Some(b),
                        None => bias,
                    };
                    self.dispatch_f16_decode_gemv_row(
                        &a_row,
                        &inputs[1],
                        &inputs[2],
                        scales_fp16,
                        zero_points,
                        bias_ref,
                        gamma,
                        &mut y_row,
                        k_blocks,
                        blob_size,
                        zp_row_bytes,
                    )?;
                }
                return Ok(());
            }
            // SAFETY: the tiled prefill kernel itself has fixed pointers and no
            // allocation or host synchronization. We nevertheless keep the
            // advertised capture contract conservative: variable-M prefill is
            // outside the persistent M=1 decode graph and has no replay coverage.
            self.last_call_capture_safe.store(false, Ordering::Relaxed);
            // A folded residual epilogue supplies a per-token residual (rows * N
            // elements) in the bias slot; index it with row stride N. A genuine
            // broadcast bias (N elements) keeps stride 0.
            let bias_row_stride = match bias {
                Some(bias) if bias.numel() == m * self.n && m * self.n != self.n => self.n,
                _ => 0,
            };
            // Dequantize to fp16 and run the GEMM on cuBLASLt tensor cores. This
            // sits ahead of Marlin because both of the int4 M>1 kernels below
            // leave most of the machine idle on this shape: Marlin stages
            // nothing in shared memory, so every warp re-reads its whole A panel
            // from global memory, and the f32 dequant fallback gives up tensor
            // cores. One K*N dequantize pass buys the full fp16 tensor-core rate
            // for the matmul itself, which prefill is large enough to amortize.
            // Ineligibility and launch errors fall through to Marlin and then
            // the tiled GEMM (Rule 11 fallback contract).
            if dequant_f16_gemm_enabled()
                && m >= DEQUANT_F16_GEMM_MIN_M
                && !self.gate_up_swiglu
                && !self.decomposed_silu
                && !self.rmsnorm_prologue
                && group_indices.is_none()
            {
                match self.try_dequant_f16_cublas_gemm(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    scales_fp16,
                    zero_points,
                    bias,
                    &mut outputs[0],
                    m,
                    bias_row_stride,
                    k_blocks,
                    blob_size,
                    zp_row_bytes,
                    parts,
                ) {
                    Ok(true) => {
                        nxrt_ep_api::record_kernel_variant!(
                            "gemm_dequant_f16_cublas",
                            "M={} prefill: dequantize int{} weights to [K, N] fp16, then \
                             cuBLASLt fp16 tensor-core GEMM with f32 accumulation",
                            m,
                            self.bits
                        );
                        return Ok(());
                    }
                    Ok(false) => {
                        // Not eligible at runtime (bias form, scratch size).
                    }
                    Err(_err) => {
                        // Hard launch error; fall through rather than fail the op.
                    }
                }
            }
            // Opt-in Marlin int4 tensor-core GEMM for the M>1 path. Gated on
            // SM80+, int4, immutable initializer weights, no g_idx (checked
            // above), no fused SwiGLU/RMSNorm epilogue yet, and
            // `NXRT_MARLIN_M_GT_1`. Runtime weights cannot use Marlin:
            // the kernel-owned address key is valid only while an immutable
            // constant remains bound to this kernel. On any ineligibility or
            // runtime error it falls through to the byte-identical portable
            // tiled GEMM below (Rule 11 fallback contract).
            if marlin_gemm::marlin_m_gt_1_enabled()
                && self.bits == 4
                && !self.gate_up_swiglu
                && !self.decomposed_silu
                && !self.rmsnorm_prologue
                && self.marlin_weight_inputs_constant()
                && marlin_gemm::device_supports_marlin(
                    self.runtime.capabilities().compute_capability(),
                )
            {
                match self.try_launch_marlin_gemm(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    scales_fp16,
                    zero_points,
                    bias,
                    &mut outputs[0],
                    m,
                    bias_row_stride,
                    parts,
                ) {
                    Ok(Some(warm)) => {
                        // Static grid + (when warm) no alloc/repack/sync this
                        // call ⇒ capture-safe. A cold first call repacked and is
                        // reported unsafe; subsequent replays hit the cache.
                        self.last_call_capture_safe.store(warm, Ordering::Relaxed);
                        nxrt_ep_api::record_kernel_variant!(
                            "gemm_marlin_int4",
                            "M={} prefill/verify: fp16 activation, int4, block_size={}, \
                             zero_points={} → Marlin SM80 mma.sync int4 tensor-core GEMM \
                             (static grid, capture-safe when weights are pre-repacked)",
                            m,
                            self.block_size,
                            zero_points.is_some()
                        );
                        return Ok(());
                    }
                    Ok(None) => {
                        // Not eligible at runtime (e.g. dims); fall through.
                    }
                    Err(_err) => {
                        // Hard launch error: fall through to the portable tiled
                        // GEMM rather than fail the op. The tiled variant records
                        // its own kernel-variant note below.
                    }
                }
            }
            if self.rmsnorm_prologue {
                let gamma = gamma.ok_or_else(|| {
                    error("rmsnorm_prologue fusion requires the normalization weight at input 6")
                })?;
                // Opt-in Marlin int4 tensor-core GEMM with the fused RMS-norm
                // prologue: stage the per-token normalized activation into
                // scratch (byte-identical to the standalone prologue), then run
                // Marlin over it. Caller scratch is prepared before dispatch;
                // immutable weights must already be repacked for capture. Falls
                // through to the tiled rmsnorm GEMM on ineligibility / error.
                if marlin_gemm::marlin_m_gt_1_enabled()
                    && self.bits == 4
                    && !self.gate_up_swiglu
                    && !self.decomposed_silu
                    && self.marlin_weight_inputs_constant()
                    && marlin_gemm::device_supports_marlin(
                        self.runtime.capabilities().compute_capability(),
                    )
                {
                    match self.try_launch_marlin_gemm_rmsnorm(
                        &inputs[0],
                        &inputs[1],
                        &inputs[2],
                        scales_fp16,
                        zero_points,
                        gamma,
                        bias,
                        &mut outputs[0],
                        m,
                        bias_row_stride,
                        parts,
                    ) {
                        Ok(Some(warm)) => {
                            // Static grid + prepared caller scratch + cached weights ⇒ capture-safe
                            // on a warm replay; a cold call allocated and is
                            // reported unsafe.
                            self.last_call_capture_safe.store(warm, Ordering::Relaxed);
                            nxrt_ep_api::record_kernel_variant!(
                                "gemm_marlin_int4_rmsnorm",
                                "M={} prefill/verify: RMS-normalization prologue \
                                 (SkipSimplifiedLayerNormalization folded) into prepared caller scratch, \
                                 then Marlin SM80 mma.sync int4 tensor-core GEMM (capture-safe \
                                 when weights are cached and caller scratch is prepared)",
                                m
                            );
                            return Ok(());
                        }
                        Ok(None) => {
                            // Not eligible (e.g. dims); fall through to tiled.
                        }
                        Err(_err) => {
                            // Hard error: fall through to the tiled rmsnorm GEMM.
                        }
                    }
                }
                nxrt_ep_api::record_kernel_variant!(
                    "gemm_f16_tiled_rmsnorm",
                    "M={} prefill: RMS-normalization prologue (SkipSimplifiedLayerNormalization \
                     folded) into a per-token scratch, then portable 16x16 tiled GEMM with fp32 \
                     accumulation; not advertised as CUDA-graph capture-safe",
                    m
                );
                return self.launch_f16_gemm_rmsnorm_prefill(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                    gamma,
                    bias,
                    &mut outputs[0],
                    m,
                    k_blocks,
                    bias_row_stride,
                    parts.normalized,
                );
            }
            nxrt_ep_api::record_kernel_variant!(
                "gemm_f16_tiled",
                "M={} prefill: fp16 activation, bits={}, block_size={}, zero_points={}, \
                 scales={} → portable 16x16 CUDA-core tiled GEMM with fp32 accumulation; \
                 not advertised as CUDA-graph capture-safe",
                m,
                self.bits,
                self.block_size,
                zero_points.is_some(),
                if scales_fp16 { "fp16" } else { "fp32" }
            );
            return self.launch_f16_gemm(
                &inputs[0],
                &inputs[1],
                &inputs[2],
                scales_fp16,
                zero_points,
                bias,
                &mut outputs[0],
                m,
                k_blocks,
                blob_size,
                bias_row_stride,
            );
        }

        self.last_call_capture_safe.store(true, Ordering::Relaxed);
        self.dispatch_f16_decode_gemv_row(
            &inputs[0],
            &inputs[1],
            &inputs[2],
            scales_fp16,
            zero_points,
            bias,
            gamma,
            &mut outputs[0],
            k_blocks,
            blob_size,
            zp_row_bytes,
        )
    }

    /// Dispatch one single-row (M==1) fp16-activation decode GEMV for `a_row`
    /// into `y_row`, selecting the specialized kernel by bits/block_size/rmsnorm
    /// exactly as the M==1 path does. `packed`/`scales`/`zero_points`/`gamma` are
    /// the shared weight metadata; `bias` is the row's bias/residual slice (or a
    /// broadcast `[N]` bias). Reused by [`Self::run_f16`] for the true M==1 step
    /// and by the small-batch looped decode path (one call per row).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_f16_decode_gemv_row(
        &self,
        a_row: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        scales_fp16: bool,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        gamma: Option<&TensorView>,
        y_row: &mut TensorMut,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
    ) -> Result<()> {
        if self.bits == 8 && self.block_size == 32 {
            if self.rmsnorm_prologue {
                let gamma = gamma.ok_or_else(|| {
                    error("rmsnorm_prologue fusion requires the normalization weight at input 6")
                })?;
                if !scales_fp16 {
                    return Err(error(
                        "rmsnorm_prologue fusion requires fp16 scales (the fused kernel replicates \
                         the fp16 general scales path)",
                    ));
                }
                nxrt_ep_api::record_kernel_variant!(
                    "gemv_int8_f16_scales_f16_rmsnorm",
                    "M==1 decode: fp16 activation, bits=8, block_size=32, fp16 scales, \
                     zero_points={} → int8 GEMV with fused RMS-normalization prologue \
                     (SkipSimplifiedLayerNormalization folded)",
                    zero_points.is_some()
                );
                return self.launch_int8_f16_gemv_rmsnorm(
                    a_row,
                    packed,
                    scales,
                    zero_points,
                    gamma,
                    bias,
                    y_row,
                    k_blocks,
                );
            }
            nxrt_ep_api::record_kernel_variant!(
                "gemv_int8_f16",
                "M==1 decode: fp16 activation, bits=8, block_size=32, zero_points={} → direct \
                 capture-safe GEMV",
                zero_points.is_some()
            );
            return self.launch_int8_f16_gemv(
                a_row,
                packed,
                scales,
                scales_fp16,
                zero_points,
                bias,
                y_row,
                k_blocks,
            );
        }
        if self.rmsnorm_prologue {
            let gamma = gamma.ok_or_else(|| {
                error("rmsnorm_prologue fusion requires the normalization weight at input 6")
            })?;
            if !scales_fp16 {
                return Err(error(
                    "rmsnorm_prologue fusion requires fp16 scales (the fused kernel replicates \
                     the fp16 general scales path)",
                ));
            }
            nxrt_ep_api::record_kernel_variant!(
                "gemv_f16_scales_f16_rmsnorm",
                "M==1 decode: fp16 activation, bits=4, block_size=32, fp16 scales, \
                 zero_points={} → general GEMV with fused RMS-normalization prologue \
                 (SkipSimplifiedLayerNormalization folded)",
                zero_points.is_some()
            );
            return self.launch_f16_gemv_rmsnorm(
                a_row,
                packed,
                scales,
                zero_points,
                gamma,
                bias,
                y_row,
                k_blocks,
                blob_size,
                zp_row_bytes,
            );
        }
        self.launch_f16_gemv(
            a_row,
            packed,
            scales,
            scales_fp16,
            zero_points,
            bias,
            y_row,
            k_blocks,
            blob_size,
            zp_row_bytes,
        )
    }
}
