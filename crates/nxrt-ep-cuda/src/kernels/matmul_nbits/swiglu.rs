use super::*;

impl MatMulNBitsKernel {
    /// Paired gate/up projection + SwiGLU path (see
    /// [`crate::optimizer::CudaGateUpSwiGluFusion`]). Inputs are
    /// `[x, W_gate, scales_gate, W_up, scales_up]`. M=1 keeps the paired decode
    /// GEMV unchanged; M>1 reuses the portable tiled prefill GEMM for both
    /// projections before applying the existing fp16 `silu(gate)*up` kernel.
    pub(super) fn run_f16_gate_up_swiglu(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        parts: MatMulNBitsWorkspaceParts,
    ) -> Result<()> {
        // Contract from `CudaGateUpSwiGluFusion`:
        //   [x, W_gate, scales_gate, W_up, scales_up, (gamma?)@5, (zp_gate?)@6, (zp_up?)@7]
        // Slot 5 carries the RMS-norm gamma when the skip-rmsnorm prologue is
        // folded in; slots 6/7 carry per-projection asymmetric zero points
        // (both present for asymmetric weights, both absent for symmetric ones).
        if !(5..=8).contains(&inputs.len()) || outputs.len() != 1 {
            return Err(error(format!(
                "gate/up SwiGLU fusion expects 5 to 8 inputs [x, W_gate, scales_gate, W_up, \
                 scales_up, (gamma), (zp_gate, zp_up)] and 1 output, got {} inputs and {} outputs",
                inputs.len(),
                outputs.len()
            )));
        }
        require_dtype("A", inputs[0].dtype, DataType::Float16)?;
        require_dtype("W_gate", inputs[1].dtype, DataType::Uint8)?;
        require_dtype("scales_gate", inputs[2].dtype, DataType::Float16)?;
        require_dtype("W_up", inputs[3].dtype, DataType::Uint8)?;
        require_dtype("scales_up", inputs[4].dtype, DataType::Float16)?;
        require_dtype("Y", outputs[0].dtype, DataType::Float16)?;
        let gamma = if self.rmsnorm_prologue {
            let gamma = optional_input(inputs, 5).ok_or_else(|| {
                error("rmsnorm_prologue fusion requires the normalization weight at input 5")
            })?;
            require_gamma_dtype(gamma.dtype)?;
            require_shape("gamma", gamma.shape, &[self.k])?;
            if !gamma.is_contiguous() {
                return Err(error(
                    "gamma must be contiguous on the CUDA execution provider".to_string(),
                ));
            }
            Some(gamma)
        } else {
            None
        };

        let a_shape = inputs[0].shape;
        if a_shape.is_empty() || a_shape[a_shape.len() - 1] != self.k {
            return Err(error(format!(
                "A must have rank >= 1 and last dimension K={}, got {:?}",
                self.k, a_shape
            )));
        }
        let m = checked_matmul_rows(a_shape)?;
        let expected_output_shape = [&a_shape[..a_shape.len() - 1], &[self.n]].concat();
        if outputs[0].shape != expected_output_shape {
            return Err(error(format!(
                "Y must have shape {expected_output_shape:?}, got {:?}",
                outputs[0].shape
            )));
        }

        if self.block_size != 32 || self.bits != 4 {
            return Err(error(format!(
                "gate/up SwiGLU fusion received bits={} and block_size={}. Why: the fused fp16 \
                 path implements the block-32 packed int4 layout. How to fix: export 4-bit \
                 MatMulNBits weights with block_size=32 or disable this fusion",
                self.bits, self.block_size
            )));
        }
        let k_blocks = self.k.div_ceil(self.block_size);
        let blob_size = self.block_size / 2;
        require_shape("W_gate", inputs[1].shape, &[self.n, k_blocks, blob_size])?;
        require_shape("W_up", inputs[3].shape, &[self.n, k_blocks, blob_size])?;
        require_flat_or_matrix_shape("scales_gate", inputs[2].shape, self.n, k_blocks)?;
        require_flat_or_matrix_shape("scales_up", inputs[4].shape, self.n, k_blocks)?;

        // Optional asymmetric zero points (slots 6/7). Symmetric weights omit
        // both and the kernels apply the implicit `zp == 8` subtrahend, matching
        // the historical byte-identical path. Require them paired: mixing a
        // zero-point projection with a symmetric one is never valid.
        let zp_gate = optional_input(inputs, 6);
        let zp_up = optional_input(inputs, 7);
        if zp_gate.is_some() != zp_up.is_some() {
            return Err(error(
                "gate/up SwiGLU fusion requires zero points for both projections or neither"
                    .to_string(),
            ));
        }
        let zp_row_bytes = (k_blocks * self.bits).div_ceil(8);
        for (name, zp) in [("zp_gate", zp_gate), ("zp_up", zp_up)] {
            if let Some(zp) = zp {
                require_dtype(name, zp.dtype, DataType::Uint8)?;
                require_flat_or_matrix_shape(name, zp.shape, self.n, zp_row_bytes)?;
                if !zp.is_contiguous() {
                    return Err(error(format!(
                        "{name} must be contiguous on the CUDA execution provider"
                    )));
                }
            }
        }

        for (name, contiguous) in [
            ("A", inputs[0].is_contiguous()),
            ("W_gate", inputs[1].is_contiguous()),
            ("scales_gate", inputs[2].is_contiguous()),
            ("W_up", inputs[3].is_contiguous()),
            ("scales_up", inputs[4].is_contiguous()),
            ("Y", outputs[0].is_contiguous()),
        ] {
            if !contiguous {
                return Err(error(format!(
                    "{name} must be contiguous on the CUDA execution provider"
                )));
            }
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let rows = m as u64;
            let mut flops = rows
                .saturating_mul(self.n as u64)
                .saturating_mul(self.k as u64)
                .saturating_mul(4)
                .saturating_add(rows.saturating_mul(self.n as u64).saturating_mul(5));
            if self.rmsnorm_prologue {
                let elements = rows.saturating_mul(self.k as u64);
                flops = flops
                    .saturating_add(elements.saturating_mul(4))
                    .saturating_add(rows.saturating_mul(4));
            }
            flops
        });

        if m == 0 {
            self.last_call_capture_safe.store(false, Ordering::Relaxed);
            nxrt_ep_api::record_kernel_variant!(
                "gate_up_swiglu_empty",
                "M=0 gate/up SwiGLU has an empty output and requires no CUDA launch"
            );
            return Ok(());
        }
        if m > 1 {
            // Small-batch decode fast path (mirrors the plain-GEMV loop in
            // `run_f16`): for M within the crossover window, loop the capture-safe
            // M==1 fused gate/up SwiGLU GEMV once per row instead of the tiled
            // prefill GEMM. Each row is computed byte-identically to a
            // single-sequence (M==1) fused SwiGLU decode of that row, and every
            // per-row launch is static-grid, allocation- and sync-free, so the
            // batch decode graph captures it as part of the whole-subgraph capture
            // instead of fragmenting into an eager seam. This is the node that
            // otherwise leaves batch-N (M>=2) decode capturing as many segments as
            // there are MLP layers, whose per-step eager replay dominates the
            // M>=2 step cost. Streaming is unaffected: the resident gate/up weight
            // is read M times from VRAM, not re-streamed (HtoD 1/N amortization
            // intact).
            //
            // GATED TO THE RMS-NORM-PROLOGUE (`gamma.is_some()`) PATH ONLY. The
            // production skip-rmsnorm fusion (`CudaGateUpSwiGluFusion` +
            // `FusedProjectionNBits`) folds the pre-MLP RMS norm
            // into this node for every RMSNorm architecture (Qwen/Llama/Phi), so
            // the resident-model decode win lives entirely on this branch. A ULP
            // sweep (`fp16_gate_up_swiglu_rmsnorm_two_op_ulp_bound_sweep`) shows
            // the fused rmsnorm decode GEMV is BYTE-IDENTICAL (0 ULP, 0/60 cases)
            // to the two-op decode reference at M==1, so routing M>1 through the
            // per-row loop is byte-exact to running each row alone as M==1 decode
            // (the batching contract) AND within the two-op decode identity.
            //
            // The PLAIN (`gamma.is_none()`) gate/up SwiGLU is intentionally NOT
            // routed here: its M==1 fused decode GEMV is measured up to 2 ULP off
            // the two-op decode reference (8/56 cases in
            // `fp16_gate_up_swiglu_two_op_ulp_bound_sweep`), so a looped M>1
            // decode-GEMV would change plain-path logits vs the two-op path by
            // more than 1 ULP. It stays on the prefill/Marlin path (advertised
            // capture-unsafe at M>1) pending a decision on that bound in #1334.
            if f16_decode_row_loop(
                m,
                self.k,
                self.gate_up_swiglu,
                self.rmsnorm_prologue,
                self.decomposed_silu,
                DECODE_GEMV_LOOP_MAX_M,
            ) && let Some(gamma) = gamma
            {
                nxrt_ep_api::record_kernel_variant!(
                    "gate_up_swiglu_rmsnorm_batched_loop",
                    "M={} small-batch rmsnorm decode: {} single-row fused gate/up SwiGLU \
                         GEMV launches (one per row), each byte-identical to M==1 decode; keeps \
                         the batch decode graph a single captured subgraph instead of a \
                         per-MLP-layer eager seam",
                    m,
                    m
                );
                self.last_call_capture_safe.store(true, Ordering::Relaxed);
                let a_base = inputs[0].data_ptr::<u8>();
                let y_base = outputs[0].data_ptr_mut::<u8>();
                let a_row_shape = [1usize, self.k];
                let a_row_strides = [self.k as i64, 1];
                let y_row_shape = [1usize, self.n];
                let y_row_strides = [self.n as i64, 1];
                let a_row_bytes = self.k * 2; // fp16 activation
                let y_row_bytes = self.n * 2; // fp16 output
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
                    self.launch_gate_up_swiglu_rmsnorm(
                        &a_row,
                        &inputs[1],
                        &inputs[2],
                        &inputs[3],
                        &inputs[4],
                        zp_gate,
                        zp_up,
                        gamma,
                        &mut y_row,
                        k_blocks,
                        blob_size,
                        zp_row_bytes,
                    )?;
                }
                return Ok(());
            }
            self.last_call_capture_safe.store(false, Ordering::Relaxed);
            // Dequantize both projections to fp16 and run them on cuBLASLt
            // tensor cores, ahead of Marlin, for the reason given at the
            // unfused M>1 site: Marlin re-reads its whole A panel from global
            // memory per warp on these shapes. These are the widest projections
            // in the decoder, so leaving them behind would cap the win.
            if dequant_f16_gemm_enabled() && m >= DEQUANT_F16_GEMM_MIN_M {
                match self.try_dequant_f16_gate_up_prefill(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    &inputs[3],
                    &inputs[4],
                    inputs[2].dtype == DataType::Float16,
                    zp_gate,
                    zp_up,
                    gamma,
                    &mut outputs[0],
                    m,
                    k_blocks,
                    blob_size,
                    zp_row_bytes,
                    parts,
                ) {
                    Ok(true) => {
                        nxrt_ep_api::record_kernel_variant!(
                            "gate_up_swiglu_dequant_f16_cublas",
                            "M={} prefill: dequantize both int{} projections to [N, K] fp16, \
                             two cuBLASLt fp16 tensor-core GEMMs, then the fp16 SiluMul \
                             epilogue",
                            m,
                            self.bits
                        );
                        return Ok(());
                    }
                    Ok(false) => {
                        tracing::debug!(m, "CUDA FP16 gate/up dequantize path is ineligible");
                    }
                    Err(error) => {
                        tracing::debug!(m, %error, "CUDA FP16 gate/up dequantize path failed; trying the next supported kernel");
                    }
                }
            }
            // Opt-in Marlin int4 tensor-core path for the paired gate/up MLP:
            // both projections run on tensor cores, then the same fp16 SiluMul
            // epilogue. This is the bulk of prefill/verify cost and the last
            // MatMulNBits node that otherwise falls back to the tiled GEMM at
            // M>1 (which would keep the captured forward segmented). Warm replays
            // (cached weights + prepared caller scratch) are capture-safe. Falls through to the
            // tiled gate/up prefill on ineligibility or launch error.
            if marlin_gemm::marlin_m_gt_1_enabled()
                && self.bits == 4
                && self.marlin_weight_inputs_constant()
                && marlin_gemm::device_supports_marlin(
                    self.runtime.capabilities().compute_capability(),
                )
            {
                match self.try_launch_marlin_gate_up_prefill(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    &inputs[3],
                    &inputs[4],
                    zp_gate,
                    zp_up,
                    gamma,
                    &mut outputs[0],
                    m,
                    parts,
                ) {
                    Ok(Some(warm)) => {
                        self.last_call_capture_safe.store(warm, Ordering::Relaxed);
                        nxrt_ep_api::record_kernel_variant!(
                            "gate_up_swiglu_marlin_prefill",
                            "M={} prefill/verify: {}paired gate/up Marlin SM80 mma.sync int4 \
                             tensor-core GEMMs followed by fp16 SiluMul (capture-safe when \
                             weights are cached and caller scratch is prepared)",
                            m,
                            if gamma.is_some() {
                                "RMS-normalization prologue then "
                            } else {
                                ""
                            }
                        );
                        return Ok(());
                    }
                    Ok(None) => {
                        // Ineligible shape; fall through to the tiled prefill.
                    }
                    Err(_err) => {
                        // Hard error; fall through to the tiled prefill.
                    }
                }
            }
            if let Some(gamma) = gamma {
                nxrt_ep_api::record_kernel_variant!(
                    "gate_up_swiglu_rmsnorm_prefill",
                    "M={} prefill: RMS-normalization prologue into scratch, then two portable \
                     block-32 int4 fp16 tiled GEMMs with fp32 accumulation, followed by fp16 \
                     SiluMul; not advertised as CUDA-graph capture-safe",
                    m
                );
                return self.launch_gate_up_swiglu_rmsnorm_prefill(
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    &inputs[3],
                    &inputs[4],
                    zp_gate,
                    zp_up,
                    gamma,
                    &mut outputs[0],
                    m,
                    k_blocks,
                    zp_row_bytes,
                    parts.normalized,
                    parts.gate,
                );
            }
            nxrt_ep_api::record_kernel_variant!(
                "gate_up_swiglu_prefill",
                "M={} prefill: two portable block-32 int4 fp16 tiled GEMMs with fp32 \
                 accumulation, followed by fp16 SiluMul; not advertised as CUDA-graph \
                 capture-safe",
                m
            );
            return self.launch_gate_up_swiglu_prefill(
                &inputs[0],
                &inputs[1],
                &inputs[2],
                &inputs[3],
                &inputs[4],
                zp_gate,
                zp_up,
                &mut outputs[0],
                m,
                k_blocks,
                parts.gate,
            );
        }

        if let Some(gamma) = gamma {
            nxrt_ep_api::record_kernel_variant!(
                "gate_up_swiglu_rmsnorm_fused",
                "fp16 block-32 M==1 decode: fused RMS-normalization prologue + paired gate/up \
                 int4 GEMV + SwiGLU (silu(gate)*up) in one capture-safe kernel; the RMS \
                 reduction runs once for both projections and reproduces the standalone norm \
                 plus two-op fp16 rounding for byte-identical greedy tokens"
            );
            self.last_call_capture_safe.store(true, Ordering::Relaxed);
            return self.launch_gate_up_swiglu_rmsnorm(
                &inputs[0],
                &inputs[1],
                &inputs[2],
                &inputs[3],
                &inputs[4],
                zp_gate,
                zp_up,
                gamma,
                &mut outputs[0],
                k_blocks,
                blob_size,
                zp_row_bytes,
            );
        }

        nxrt_ep_api::record_kernel_variant!(
            "gate_up_swiglu_fused",
            "fp16 block-32 M==1 decode: fused paired gate/up int4 GEMV + SwiGLU \
             (silu(gate)*up) in one capture-safe kernel; reproduces the two-op fp16 \
             rounding for byte-identical greedy tokens"
        );

        self.last_call_capture_safe.store(true, Ordering::Relaxed);
        self.launch_gate_up_swiglu(
            &inputs[0],
            &inputs[1],
            &inputs[2],
            &inputs[3],
            &inputs[4],
            zp_gate,
            zp_up,
            &mut outputs[0],
            k_blocks,
            blob_size,
            zp_row_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gate_up_swiglu_prefill(
        &self,
        activation: &TensorView,
        packed_gate: &TensorView,
        scales_gate: &TensorView,
        packed_up: &TensorView,
        scales_up: &TensorView,
        zp_gate: Option<&TensorView>,
        zp_up: Option<&TensorView>,
        output: &mut TensorMut,
        m: usize,
        k_blocks: usize,
        gate_workspace: WorkspaceView,
    ) -> Result<()> {
        let scratch = cuptr(gate_workspace.ptr().0.cast_const());
        let scratch_shape = output.shape.to_vec();
        let scratch_strides = output.strides.to_vec();
        let mut gate_output = TensorMut::new(
            DevicePtrMut(raw_ptr(scratch)),
            DataType::Float16,
            &scratch_shape,
            &scratch_strides,
            output.device,
        );

        self.launch_f16_gemm(
            activation,
            packed_gate,
            scales_gate,
            true,
            zp_gate,
            None,
            &mut gate_output,
            m,
            k_blocks,
            self.block_size * self.bits / 8,
            0,
        )?;
        self.launch_f16_gemm(
            activation,
            packed_up,
            scales_up,
            true,
            zp_up,
            None,
            output,
            m,
            k_blocks,
            self.block_size * self.bits / 8,
            0,
        )?;
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        crate::kernels::elementwise::launch_silu_mul_f16_raw(
            &self.runtime,
            scratch,
            output_ptr,
            output_ptr,
            output.numel(),
            self.decomposed_silu,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gate_up_swiglu(
        &self,
        activation: &TensorView,
        packed_gate: &TensorView,
        scales_gate: &TensorView,
        packed_up: &TensorView,
        scales_up: &TensorView,
        zp_gate: Option<&TensorView>,
        zp_up: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
    ) -> Result<()> {
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits fp16 gate/up SwiGLU GEMV")?;
        // Symmetric weights launch the `HasZp == false` entry, whose PTX drops the
        // per-block zero-point load entirely; only asymmetric weights pay for it.
        // When `NXRT_GATEUP_VEC` is armed, the symmetric entries reroute to
        // their byte-identical fused-symmetric `_vec` sibling (fewer issued ops).
        let has_zp = zp_gate.is_some() || zp_up.is_some();
        let vec = !has_zp && gate_up_vec_enabled();
        let entry = match (self.decomposed_silu, has_zp, vec) {
            (true, true, _) => GATE_UP_DECOMPOSED_SWIGLU_ZP_ENTRY,
            (true, false, true) => GATE_UP_DECOMPOSED_SWIGLU_VEC_ENTRY,
            (true, false, false) => GATE_UP_DECOMPOSED_SWIGLU_ENTRY,
            (false, true, _) => GATE_UP_SWIGLU_ZP_ENTRY,
            (false, false, true) => GATE_UP_SWIGLU_VEC_ENTRY,
            (false, false, false) => GATE_UP_SWIGLU_ENTRY,
        };
        let function = self
            .runtime
            .nvrtc_function(GEMV_F16_MODULE, GEMV_F16_SRC, entry)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_gate_ptr = cuptr(packed_gate.data_ptr::<u8>() as *const c_void);
        let scales_gate_ptr = cuptr(scales_gate.data_ptr::<u8>() as *const c_void);
        let packed_up_ptr = cuptr(packed_up.data_ptr::<u8>() as *const c_void);
        let scales_up_ptr = cuptr(scales_up.data_ptr::<u8>() as *const c_void);
        let zp_gate_ptr = zp_gate
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let zp_up_ptr = zp_up
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let blob_size = as_i32("block blob size", blob_size)?;
        let zp_row_bytes = as_i32("zero-point row byte count", zp_row_bytes)?;
        let threads = GATE_UP_SWIGLU_THREADS;
        let columns_per_block = (threads / 32) as usize;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_gate_ptr)
            .arg(&scales_gate_ptr)
            .arg(&packed_up_ptr)
            .arg(&scales_up_ptr)
            .arg(&zp_gate_ptr)
            .arg(&zp_up_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks)
            .arg(&blob_size)
            .arg(&zp_row_bytes);
        // SAFETY: restricted to fp16 block-32 M=1 inputs validated above; both
        // persistent weight/scale sets and the output are fixed device pointers,
        // the scalar ABI matches the paired entry point, and the kernel uses only
        // registers + warp shuffles (no per-call alloc, shared memory, or sync),
        // so the launch is legal to record into and replay from a CUDA graph.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.n.div_ceil(columns_per_block) as u32, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits fp16 gate/up SwiGLU GEMV", err))
    }

    /// Decode (M==1) paired gate/up SwiGLU with a fused RMS-normalization
    /// prologue. The block reduces the shared activation once and stages the
    /// normalized activation in launch-time dynamic shared memory (`K *
    /// sizeof(f16)`, bounded by the fusion's `K % 128 == 0` predicate), then
    /// both projections read that single staged copy. Fixing the reduction to a
    /// single pass is what recovers the double-recompute cost the fan-out-2
    /// post-attention norm otherwise pays.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gate_up_swiglu_rmsnorm(
        &self,
        activation: &TensorView,
        packed_gate: &TensorView,
        scales_gate: &TensorView,
        packed_up: &TensorView,
        scales_up: &TensorView,
        zp_gate: Option<&TensorView>,
        zp_up: Option<&TensorView>,
        gamma: &TensorView,
        output: &mut TensorMut,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
    ) -> Result<()> {
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits fp16 gate/up SwiGLU RMS-norm GEMV")?;
        // `NXRT_GATEUP_VEC` reroutes the symmetric RMS-norm-fused entries to
        // their byte-identical fused-symmetric `_vec` sibling (fewer issued ops);
        // `NXRT_GATEUP_OCC` further reroutes them to the `_vec_occ` sibling
        // (same body + `__launch_bounds__(256, 8)` to raise occupancy 62->83% and
        // hide the Short-Scoreboard shared-load latency). Both are byte-identical.
        let has_zp = zp_gate.is_some() || zp_up.is_some();
        let vec = !has_zp && gate_up_vec_enabled();
        let occ = !has_zp && gate_up_occ_enabled();
        let entry = match (self.decomposed_silu, has_zp, occ, vec) {
            (true, true, _, _) => GATE_UP_DECOMPOSED_SWIGLU_RMSNORM_ZP_ENTRY,
            (true, false, true, _) => GATE_UP_DECOMPOSED_SWIGLU_RMSNORM_VEC_OCC_ENTRY,
            (true, false, false, true) => GATE_UP_DECOMPOSED_SWIGLU_RMSNORM_VEC_ENTRY,
            (true, false, false, false) => GATE_UP_DECOMPOSED_SWIGLU_RMSNORM_ENTRY,
            (false, true, _, _) => GATE_UP_SWIGLU_RMSNORM_ZP_ENTRY,
            (false, false, true, _) => GATE_UP_SWIGLU_RMSNORM_VEC_OCC_ENTRY,
            (false, false, false, true) => GATE_UP_SWIGLU_RMSNORM_VEC_ENTRY,
            (false, false, false, false) => GATE_UP_SWIGLU_RMSNORM_ENTRY,
        };
        let function = self
            .runtime
            .nvrtc_function(GEMV_F16_MODULE, GEMV_F16_SRC, entry)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_gate_ptr = cuptr(packed_gate.data_ptr::<u8>() as *const c_void);
        let scales_gate_ptr = cuptr(scales_gate.data_ptr::<u8>() as *const c_void);
        let packed_up_ptr = cuptr(packed_up.data_ptr::<u8>() as *const c_void);
        let scales_up_ptr = cuptr(scales_up.data_ptr::<u8>() as *const c_void);
        let zp_gate_ptr = zp_gate
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let zp_up_ptr = zp_up
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let gamma_ptr = cuptr(gamma.data_ptr::<u8>() as *const c_void);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let blob_size = as_i32("block blob size", blob_size)?;
        let zp_row_bytes = as_i32("zero-point row byte count", zp_row_bytes)?;
        let gamma_is_half: i32 = (gamma.dtype == DataType::Float16) as i32;
        let epsilon = self.rmsnorm_epsilon;
        let threads = GATE_UP_SWIGLU_THREADS;
        let columns_per_block = (threads / 32) as usize;
        let shared_mem_bytes = (self.k * std::mem::size_of::<half::f16>()) as u32;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_gate_ptr)
            .arg(&scales_gate_ptr)
            .arg(&packed_up_ptr)
            .arg(&scales_up_ptr)
            .arg(&zp_gate_ptr)
            .arg(&zp_up_ptr)
            .arg(&gamma_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks)
            .arg(&blob_size)
            .arg(&zp_row_bytes)
            .arg(&gamma_is_half)
            .arg(&epsilon);
        // SAFETY: restricted to fp16 block-32 M=1 inputs validated above; the
        // weight/scale/gamma sets and the output are fixed device pointers, the
        // scalar ABI matches the paired RMS-norm entry point, and the kernel
        // stages the normalized activation in launch-time dynamic shared memory
        // (`K * sizeof(f16)`, bounded by the fusion's `K % 128 == 0` predicate)
        // using only registers, warp shuffles, and `__syncthreads` — no per-call
        // allocation or host sync — so it is legal to record into and replay
        // from a CUDA graph.
        // Clamp the K-sized activation stage to the device's shared-memory
        // budget: opt into >48 KB when the card allows it, and fail loudly
        // (rather than launch-crash on a smaller consumer GPU) if K exceeds even
        // the opt-in ceiling.
        self.runtime
            .configure_dynamic_shared_memory(&function, shared_mem_bytes)?;
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.n.div_ceil(columns_per_block) as u32, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits fp16 gate/up SwiGLU RMS-norm GEMV", err))
    }

    /// Prefill (M>1) gate/up SwiGLU with an RMS-normalization prologue.
    /// Normalizes each token row into scratch (byte-identical to
    /// `skip_rmsnorm_f16_warp_half4`), then runs the standard paired gate/up
    /// SwiGLU prefill over the normalized activation. Prefill is outside the
    /// persistent decode graph; normalization and gate output borrow disjoint
    /// regions of the prepared composite workspace.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gate_up_swiglu_rmsnorm_prefill(
        &self,
        activation: &TensorView,
        packed_gate: &TensorView,
        scales_gate: &TensorView,
        packed_up: &TensorView,
        scales_up: &TensorView,
        zp_gate: Option<&TensorView>,
        zp_up: Option<&TensorView>,
        gamma: &TensorView,
        output: &mut TensorMut,
        m: usize,
        k_blocks: usize,
        _zp_row_bytes: usize,
        normalized_workspace: WorkspaceView,
        gate_workspace: WorkspaceView,
    ) -> Result<()> {
        let scratch = cuptr(normalized_workspace.ptr().0.cast_const());
        let scratch_shape = [m, self.k];
        let scratch_strides = [self.k as i64, 1];
        let normalized = TensorView::new(
            DevicePtr(raw_ptr(scratch) as *const c_void),
            DataType::Float16,
            &scratch_shape,
            &scratch_strides,
            activation.device,
        );
        self.launch_rmsnorm_prefill(activation, gamma, scratch, m)?;
        self.launch_gate_up_swiglu_prefill(
            &normalized,
            packed_gate,
            scales_gate,
            packed_up,
            scales_up,
            zp_gate,
            zp_up,
            output,
            m,
            k_blocks,
            gate_workspace,
        )
    }
}
