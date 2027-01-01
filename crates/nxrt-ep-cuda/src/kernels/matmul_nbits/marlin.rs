use super::*;

impl MatMulNBitsKernel {
    /// Attempt the opt-in Marlin int4 tensor-core GEMM for the M>1 path.
    ///
    /// Returns `Ok(Some(warm))` when the kernel launched (`warm == true` means
    /// the repacked weights were already cached, so this call did no allocation
    /// and is CUDA-graph capture-safe), `Ok(None)` when the inputs are not
    /// eligible (caller falls through to the portable tiled GEMM), or `Err` on a
    /// hard launch failure (caller also falls through).
    ///
    /// Eligibility (SM80, int4, no fused SwiGLU/RMSNorm epilogue, opt-in flag)
    /// is checked by the caller; here we validate the numeric shape contract
    /// (`K` divisible by 16 and by the group size). The caller also requires B
    /// to be an immutable graph constant before the kernel-owned cache is
    /// entered, then the weight is repacked into the tensor-core layout once.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_launch_marlin_gemm(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        scales_fp16: bool,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        m: usize,
        bias_row_stride: usize,
        parts: MatMulNBitsWorkspaceParts,
    ) -> Result<Option<bool>> {
        // Shape contract: the tensor-core kernel tiles K in units of 16 and
        // applies one scale per quantization group, so K must be divisible by
        // both. Anything else stays on the portable tiled GEMM.
        if !self.marlin_shape_supported() {
            return Ok(None);
        }
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits Marlin int4 tensor-core GEMM")?;

        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let (weights_ptr, warm) = self.marlin_repack_cache.ensure_repacked(
            packed_ptr,
            self.n,
            self.k,
            self.block_size,
        )?;

        let args = marlin_gemm::MarlinGemmArgs {
            activation: cuptr(activation.data_ptr::<u8>() as *const c_void),
            weights: weights_ptr,
            scales: cuptr(scales.data_ptr::<u8>() as *const c_void),
            zero_points: zero_points.map(|t| cuptr(t.data_ptr::<u8>() as *const c_void)),
            bias: bias.map(|t| cuptr(t.data_ptr::<u8>() as *const c_void)),
            output: cuptr(output.data_ptr_mut::<u8>() as *const c_void),
            m,
            k: self.k,
            n: self.n,
            group_size: self.block_size,
            scales_fp16,
            bias_post_round: self.fold_bias_post_round && bias.is_some(),
            bias_row_stride,
        };
        // Split-K (opt-in): partition K across grid.z to fill idle SMs when the
        // base block count is small. Partials borrow the caller composite;
        // the reduce applies
        // the same fold_bias epilogue. Falls back to the byte-identical direct
        // kernel whenever the heuristic declines to split.
        self.maybe_launch_marlin_splitk(&args, parts.partials)?;
        Ok(Some(warm))
    }

    /// Launch `args` through split-K when enabled and the heuristic elects to
    /// split, otherwise through the direct kernel. Both variants use prepared
    /// caller backing; only immutable weight repacking can make a call cold.
    pub(super) fn maybe_launch_marlin_splitk(
        &self,
        args: &marlin_gemm::MarlinGemmArgs,
        partials: WorkspaceView,
    ) -> Result<()> {
        let split_k = self.marlin_split_k(args.m);
        if split_k > 1 {
            let bytes = accelerator_regions(args.m, args.k, args.n, split_k, false)?[0].size();
            let pointer = caller_region_pointer(partials, bytes, "Marlin split-K partials")?;
            marlin_gemm::launch_marlin_gemm_splitk(&self.runtime, args, split_k, pointer)
        } else {
            marlin_gemm::launch_marlin_gemm(&self.runtime, args)
        }
    }

    /// Marlin M>1 GEMM with the fused RMS-normalization prologue. Stages the
    /// per-token normalized activation into prepared caller scratch (byte-identical to the
    /// standalone `launch_rmsnorm_prefill` output the tiled path uses), then runs
    /// the Marlin int4 tensor-core GEMM over the normalized rows. Returns
    /// `Some(warm)` when it launched (`warm` means the repacked weights were
    /// already cached; scratch is always prepared caller backing),
    /// or `None` when the shape is ineligible (caller falls through to the tiled
    /// rmsnorm GEMM).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_launch_marlin_gemm_rmsnorm(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        scales_fp16: bool,
        zero_points: Option<&TensorView>,
        gamma: &TensorView,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        m: usize,
        bias_row_stride: usize,
        parts: MatMulNBitsWorkspaceParts,
    ) -> Result<Option<bool>> {
        if !self.marlin_shape_supported() {
            return Ok(None);
        }
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits Marlin int4 tensor-core GEMM (rmsnorm)")?;

        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let (weights_ptr, weights_warm) = self.marlin_repack_cache.ensure_repacked(
            packed_ptr,
            self.n,
            self.k,
            self.block_size,
        )?;
        // Normalized activation borrows the complete prepared caller lane.
        let scratch_bytes = m * self.k * std::mem::size_of::<half::f16>();
        let scratch = caller_region_pointer(
            parts.normalized,
            scratch_bytes,
            "Marlin normalized activation",
        )?;

        self.launch_rmsnorm_prefill(activation, gamma, scratch, m)?;
        let args = marlin_gemm::MarlinGemmArgs {
            activation: scratch,
            weights: weights_ptr,
            scales: cuptr(scales.data_ptr::<u8>() as *const c_void),
            zero_points: zero_points.map(|t| cuptr(t.data_ptr::<u8>() as *const c_void)),
            bias: bias.map(|t| cuptr(t.data_ptr::<u8>() as *const c_void)),
            output: cuptr(output.data_ptr_mut::<u8>() as *const c_void),
            m,
            k: self.k,
            n: self.n,
            group_size: self.block_size,
            scales_fp16,
            bias_post_round: self.fold_bias_post_round && bias.is_some(),
            bias_row_stride,
        };
        self.maybe_launch_marlin_splitk(&args, parts.partials)?;
        Ok(Some(weights_warm))
    }

    /// Dequantize + fp16 cuBLASLt M>1 path for the paired gate/up SwiGLU MLP
    /// fusion, optionally with the fused RMS-norm prologue.
    ///
    /// These are the widest projections in the decoder and therefore most of
    /// prefill's arithmetic, so leaving them on Marlin while the unfused nodes
    /// moved to tensor cores would cap the win. The structure is the Marlin
    /// path's: stage the normalized activation once, run the two projections
    /// into prepared caller scratch, then apply the same fp16 SiluMul epilogue — only
    /// the two GEMMs differ.
    ///
    /// Returns `Ok(false)` when ineligible so the caller falls through.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_dequant_f16_gate_up_prefill(
        &self,
        activation: &TensorView,
        packed_gate: &TensorView,
        scales_gate: &TensorView,
        packed_up: &TensorView,
        scales_up: &TensorView,
        scales_fp16: bool,
        zp_gate: Option<&TensorView>,
        zp_up: Option<&TensorView>,
        gamma: Option<&TensorView>,
        output: &mut TensorMut,
        m: usize,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
        parts: MatMulNBitsWorkspaceParts,
    ) -> Result<bool> {
        let Some(block_shift) = self.dequant_f16_block_shift() else {
            return Ok(false);
        };
        let weight_bytes = self
            .k
            .checked_mul(self.n)
            .and_then(|elems| elems.checked_mul(2))
            .ok_or_else(|| error("dequantized f16 weight size overflowed"))?;
        if weight_bytes > dequant_f16_gemm_max_scratch_bytes() {
            return Ok(false);
        }
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits dequant f16 gate/up SwiGLU GEMM")?;

        // Stage the RMS-normalized activation once (as the Marlin path
        // does), so both projections read the same normalized copy.
        let act_ptr = if let Some(gamma) = gamma {
            let norm_bytes = m * self.k * std::mem::size_of::<half::f16>();
            let norm = caller_region_pointer(
                parts.normalized,
                norm_bytes,
                "dequant normalized activation",
            )?;
            self.launch_rmsnorm_prefill(activation, gamma, norm, m)?;
            norm
        } else {
            cuptr(activation.data_ptr::<u8>() as *const c_void)
        };

        let out_bytes = output.byte_size();
        // The caller gate region holds the gate projection; the up
        // projection writes the real output and SiluMul folds them in place.
        let gate_buf = caller_region_pointer(parts.gate, out_bytes, "dequant gate projection")?;
        // The gate GEMM consumes this region before the up dequant overwrites
        // it on the same stream. Only one K*N half-weight region is live.
        let weight =
            caller_region_pointer(parts.dequantized, weight_bytes, "dequantized half weight")?;
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);

        for (packed, scales, zero_points, out) in [
            (packed_gate, scales_gate, zp_gate, gate_buf),
            (packed_up, scales_up, zp_up, output_ptr),
        ] {
            self.launch_dequant_f16(
                packed,
                scales,
                scales_fp16,
                zero_points,
                weight,
                k_blocks,
                blob_size,
                zp_row_bytes,
                block_shift,
            )?;
            let params = self.dequant_f16_gemm_ex(act_ptr, weight, out, m, None);
            // SAFETY: the dequantized [N, K] weight was just written, the
            // activation is the validated (optionally normalized) [M, K] fp16
            // panel, and the destination is a distinct [M, N] fp16 buffer.
            unsafe {
                blas::governed_gemm_ex(
                    self.runtime.blas(),
                    self.runtime.stream_ptr(),
                    &params,
                    parts.blas,
                    "MatMulNBits",
                )
            }?;
        }

        crate::kernels::elementwise::launch_silu_mul_f16_raw(
            &self.runtime,
            gate_buf,
            output_ptr,
            output_ptr,
            output.numel(),
            self.decomposed_silu,
        )?;
        Ok(true)
    }

    /// Marlin M>1 path for the paired gate/up SwiGLU MLP fusion (optionally with
    /// a fused RMS-norm prologue). Runs both projections through the Marlin int4
    /// tensor-core GEMM into prepared caller scratch, then the same fp16 SiluMul epilogue
    /// the tiled path uses (`silu(gate) * up`, decomposed or not). Returns
    /// `Some(warm)` when it launched (`warm` means every repacked weight was
    /// already cached; scratch is always prepared caller backing), or `None` when the shape is ineligible (caller falls
    /// through to the tiled gate/up prefill).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_launch_marlin_gate_up_prefill(
        &self,
        activation: &TensorView,
        packed_gate: &TensorView,
        scales_gate: &TensorView,
        packed_up: &TensorView,
        scales_up: &TensorView,
        zp_gate: Option<&TensorView>,
        zp_up: Option<&TensorView>,
        gamma: Option<&TensorView>,
        output: &mut TensorMut,
        m: usize,
        parts: MatMulNBitsWorkspaceParts,
    ) -> Result<Option<bool>> {
        if !self.marlin_shape_supported() {
            return Ok(None);
        }
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits Marlin int4 gate/up SwiGLU GEMM")?;

        let packed_gate_ptr = cuptr(packed_gate.data_ptr::<u8>() as *const c_void);
        let packed_up_ptr = cuptr(packed_up.data_ptr::<u8>() as *const c_void);
        let (weights_gate, gate_w_warm) = self.marlin_repack_cache.ensure_repacked(
            packed_gate_ptr,
            self.n,
            self.k,
            self.block_size,
        )?;
        let (weights_up, up_w_warm) = self.marlin_repack_cache.ensure_repacked(
            packed_up_ptr,
            self.n,
            self.k,
            self.block_size,
        )?;

        // Optionally stage the RMS-normalized activation in its caller region,
        // byte-identical to the standalone prologue; both projections
        // then read that single normalized copy.
        let act_ptr = if let Some(gamma) = gamma {
            let norm_bytes = m * self.k * std::mem::size_of::<half::f16>();
            let norm = caller_region_pointer(
                parts.normalized,
                norm_bytes,
                "Marlin normalized activation",
            )?;
            self.launch_rmsnorm_prefill(activation, gamma, norm, m)?;
            norm
        } else {
            cuptr(activation.data_ptr::<u8>() as *const c_void)
        };

        // Caller gate-projection region. The up projection writes the
        // real output; SiluMul folds them into the output in place.
        let out_bytes = output.byte_size();
        let gate_buf = caller_region_pointer(parts.gate, out_bytes, "Marlin gate projection")?;
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);

        let gate_args = marlin_gemm::MarlinGemmArgs {
            activation: act_ptr,
            weights: weights_gate,
            scales: cuptr(scales_gate.data_ptr::<u8>() as *const c_void),
            zero_points: zp_gate.map(|t| cuptr(t.data_ptr::<u8>() as *const c_void)),
            bias: None,
            output: gate_buf,
            m,
            k: self.k,
            n: self.n,
            group_size: self.block_size,
            scales_fp16: true,
            bias_post_round: false,
            bias_row_stride: 0,
        };
        // Route both projections through split-K: at the M=K speculative-verify
        // width these gate/up GEMMs (the largest MLP projections) are
        // memory/latency-bound, so `choose_split_k` elects an 8-way K split to
        // fill the SMs. Partials use the caller region sequentially (gate
        // fully reduces into `gate_buf` before the up GEMM overwrites the
        // partials), so the stream ordering keeps it correct and capture-safe.
        self.maybe_launch_marlin_splitk(&gate_args, parts.partials)?;

        let up_args = marlin_gemm::MarlinGemmArgs {
            activation: act_ptr,
            weights: weights_up,
            scales: cuptr(scales_up.data_ptr::<u8>() as *const c_void),
            zero_points: zp_up.map(|t| cuptr(t.data_ptr::<u8>() as *const c_void)),
            bias: None,
            output: output_ptr,
            m,
            k: self.k,
            n: self.n,
            group_size: self.block_size,
            scales_fp16: true,
            bias_post_round: false,
            bias_row_stride: 0,
        };
        self.maybe_launch_marlin_splitk(&up_args, parts.partials)?;

        crate::kernels::elementwise::launch_silu_mul_f16_raw(
            &self.runtime,
            gate_buf,
            output_ptr,
            output_ptr,
            output.numel(),
            self.decomposed_silu,
        )?;

        Ok(Some(gate_w_warm && up_w_warm))
    }
}
