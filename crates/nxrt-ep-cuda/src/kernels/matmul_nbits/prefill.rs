use super::*;

impl MatMulNBitsKernel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_f16_gemm(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        scales_fp16: bool,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        m: usize,
        k_blocks: usize,
        blob_size: usize,
        bias_row_stride: usize,
    ) -> Result<()> {
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits fp16 prefill GEMM")?;
        let general_block_size = self.block_size != 32;
        let entry = if general_block_size {
            GEMM_F16_GENERAL_BS_ENTRY
        } else {
            GEMM_F16_ENTRY
        };
        let function = self
            .runtime
            .nvrtc_function(GEMV_F16_MODULE, GEMV_F16_SRC, entry)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = zero_points
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let bias_ptr = bias
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let m_i32 = as_i32("M", m)?;
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let bits = as_i32("bits", self.bits)?;
        let scales_fp16_flag = scales_fp16 as i32;
        let bias_post_round_flag: i32 = (self.fold_bias_post_round && bias.is_some()) as i32;
        let bias_row_stride_i32 = as_i32("bias row stride", bias_row_stride)?;
        let block_size_i32 = as_i32("block_size", self.block_size)?;
        let blob_size_i32 = as_i32("block blob size", blob_size)?;
        let grid_x = u32::try_from(self.n.div_ceil(GEMM_F16_TILE))
            .map_err(|_| error(format!("N={} exceeds CUDA prefill grid limits", self.n)))?;
        let grid_y = u32::try_from(m.div_ceil(GEMM_F16_TILE))
            .map_err(|_| error(format!("M={m} exceeds CUDA prefill grid limits")))?;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&m_i32)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks)
            .arg(&bits)
            .arg(&scales_fp16_flag)
            .arg(&bias_post_round_flag)
            .arg(&bias_row_stride_i32);
        // The general-block-size prefill kernel takes two extra trailing scalars
        // (`block_size`, `blob_size`) to derive the packed layout for any block
        // width; the tuned block-32 kernel bakes those in and takes neither.
        if general_block_size {
            builder.arg(&block_size_i32).arg(&blob_size_i32);
        }
        // SAFETY: dense tensors and all dimensions were validated
        // above. The 16x16 CTA uses 4 KiB of statically sized shared memory,
        // ordinary fp32 CUDA-core arithmetic, and fp16 conversions only. It has
        // no tensor-core/PTX/cp.async dependency, so the same path is the
        // portable fallback on every CUDA SM supported by this crate.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (GEMM_F16_TILE as u32, GEMM_F16_TILE as u32, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits fp16 prefill GEMM", err))
    }

    /// M>1 prefill path for the fused RMS-normalization prologue. It stages the
    /// per-token normalized activation (byte-identical to the standalone
    /// `skip_rmsnorm_f16_warp_half4` output) into scratch, then runs the
    /// portable tiled GEMM over it. Prefill is outside the persistent decode
    /// graph; normalized activation borrows the prepared composite workspace.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_f16_gemm_rmsnorm_prefill(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
        gamma: &TensorView,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        m: usize,
        k_blocks: usize,
        bias_row_stride: usize,
        normalized_workspace: WorkspaceView,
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
        self.launch_f16_gemm(
            &normalized,
            packed,
            scales,
            true,
            zero_points,
            bias,
            output,
            m,
            k_blocks,
            self.block_size * self.bits / 8,
            bias_row_stride,
        )
    }

    /// Launches the standalone RMS-normalization prologue used by prefill. One
    /// warp normalizes one token row of `activation` into `normalized`.
    pub(super) fn launch_rmsnorm_prefill(
        &self,
        activation: &TensorView,
        gamma: &TensorView,
        normalized: CUdeviceptr,
        m: usize,
    ) -> Result<()> {
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits fp16 RMS-norm prefill prologue")?;
        let function =
            self.runtime
                .nvrtc_function(GEMV_F16_MODULE, GEMV_F16_SRC, RMSNORM_PREFILL_ENTRY)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let gamma_ptr = cuptr(gamma.data_ptr::<u8>() as *const c_void);
        let normalized_ptr = normalized;
        let norm_size = as_i32("K", self.k)?;
        let num_groups = as_i32("M", m)?;
        let gamma_is_half: i32 = (gamma.dtype == DataType::Float16) as i32;
        let epsilon = self.rmsnorm_epsilon;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&gamma_ptr)
            .arg(&normalized_ptr)
            .arg(&norm_size)
            .arg(&num_groups)
            .arg(&gamma_is_half)
            .arg(&epsilon);
        // SAFETY: `activation` and `gamma` are validated contiguous fp16 tensors
        // and `normalized` is a `K * M`-half scratch buffer allocated by the
        // caller. Each of the `M` one-warp blocks reads/writes only its own row
        // with the launch-predicate-guaranteed `K % 128 == 0` half4 chunking.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (m as u32, 1, 1),
                block_dim: (RMSNORM_PREFILL_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits fp16 RMS-norm prefill prologue", err))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_int8_f16_gemv(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        scales_fp16: bool,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
    ) -> Result<()> {
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits int8 fp16 GEMV")?;
        // Grid-starved standalone int8-zp GEMV (e.g. Phi's int8 down projection,
        // grid 384 / ~0.48 waves/SM): when K is a whole multiple of the 256-wide
        // step and the shape uses the 256-thread large path, take the split-K
        // entry (K_SPLIT warps/column, K_SPLIT x larger grid) to fill the SMs.
        // This kernel has no serial prologue, so the extra grid parallelism pays
        // off directly. Asymmetric int8 (with zero points) fires unconditionally
        // on the large path; SYMMETRIC int8 (no zero points) opts in only when
        // the live SM count says the single-warp grid is too narrow (mirrors the
        // symmetric int4 grid-fill gate [`use_f16_symmetric_splitk`]), so the
        // already-occupied wide projections keep the byte-identical single-warp
        // entry and small consumer GPUs are unaffected. The symmetric split-K
        // reassociates the per-column fp32 partials (near-equal, not
        // byte-identical).
        let large_path_eligible = self.k.is_multiple_of(256)
            && !(self.n <= GEMV_F16_SMALL_N_MAX && self.k <= GEMV_F16_SMALL_N_MAX);
        let capabilities = self.runtime.capabilities();
        let use_splitk = large_path_eligible
            && (zero_points.is_some()
                || use_f16_symmetric_splitk(
                    self.k,
                    self.n,
                    capabilities.multiprocessor_count(),
                    capabilities.max_threads_per_block(),
                ));
        let entry = if use_splitk {
            GEMV_INT8_F16_SPLITK_ENTRY
        } else {
            GEMV_INT8_F16_ENTRY
        };
        let function = self
            .runtime
            .nvrtc_function(GEMV_F16_MODULE, GEMV_F16_SRC, entry)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = zero_points
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let bias_ptr = bias
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let scales_fp16_flag = scales_fp16 as i32;
        let bias_post_round_flag: i32 = (self.fold_bias_post_round && bias.is_some()) as i32;
        let threads = if self.n <= GEMV_F16_SMALL_N_MAX && self.k <= GEMV_F16_SMALL_N_MAX {
            GEMV_F16_SMALL_THREADS
        } else {
            GEMV_F16_LARGE_THREADS
        };
        let columns_per_block = if use_splitk {
            (threads / 32) as usize / GEMV_INT8_F16_SPLITK
        } else {
            (threads / 32) as usize
        };
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks)
            .arg(&scales_fp16_flag)
            .arg(&bias_post_round_flag);
        // SAFETY: validation restricts this entry to dense fp16 block-32 M=1
        // tensors. The kernel uses fixed device pointers, registers, and warp
        // shuffles only, so it performs no allocation or synchronization and is
        // legal to capture and replay on every CUDA SM supported by this crate.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.n.div_ceil(columns_per_block) as u32, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits int8 fp16 GEMV", err))
    }

    /// INT8 decode GEMV with a fused RMS-normalization prologue. Mirrors
    /// [`Self::launch_f16_gemv_rmsnorm`] but dispatches the int8 sibling kernel,
    /// which shares the RMS reduction / normalized-activation staging bit-for-bit
    /// and swaps in the block-32 int8 dequant dot. Restricted to fp16 scales and
    /// block-32, matching the fusion's eligibility gates.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_int8_f16_gemv_rmsnorm(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
        gamma: &TensorView,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
    ) -> Result<()> {
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits int8 fp16 RMS-norm-prologue GEMV")?;
        if bias.is_some() {
            if self.fold_bias_post_round {
                nxrt_ep_api::record_kernel_variant_stage!(
                    "bias",
                    "qkv_bias_fused",
                    "folded standalone Add(MatMulNBits, bias) into GEMV epilogue with \
                     fp16-after-round semantics fp16(fp16(acc)+bias) (token-identity preserved)"
                );
            } else {
                nxrt_ep_api::record_kernel_variant_stage!(
                    "bias",
                    "bias_native",
                    "native MatMulNBits bias: single-round epilogue fp16(acc+bias)"
                );
            }
        }
        let entry = if zero_points.is_some() {
            GEMV_INT8_F16_SCALES_F16_RMSNORM_ZP_ENTRY
        } else {
            GEMV_INT8_F16_SCALES_F16_RMSNORM_ENTRY
        };
        let function = self
            .runtime
            .nvrtc_function(GEMV_F16_MODULE, GEMV_F16_SRC, entry)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = zero_points
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let gamma_ptr = cuptr(gamma.data_ptr::<u8>() as *const c_void);
        let bias_ptr = bias
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let bias_post_round_flag: i32 = (self.fold_bias_post_round && bias.is_some()) as i32;
        let gamma_is_half: i32 = (gamma.dtype == DataType::Float16) as i32;
        let epsilon = self.rmsnorm_epsilon;
        let threads = if self.n <= GEMV_F16_SMALL_N_MAX && self.k <= GEMV_F16_SMALL_N_MAX {
            GEMV_F16_SMALL_THREADS
        } else {
            GEMV_F16_LARGE_THREADS
        };
        let columns_per_block = (threads / 32) as usize;
        let shared_mem_bytes = (self.k * std::mem::size_of::<half::f16>()) as u32;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&gamma_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks)
            .arg(&bias_post_round_flag)
            .arg(&gamma_is_half)
            .arg(&epsilon);
        // SAFETY: restricted to block-32 M=1 fp16 inputs with fp16 scales, all
        // dtype/shape/contiguity validated above. The kernel stages the
        // normalized activation in launch-time dynamic shared memory
        // (`K * sizeof(f16)`, bounded by the fusion's `K % 128 == 0` predicate)
        // and uses only registers, warp shuffles, and `__syncthreads` — no
        // per-call allocation or host synchronization — so it is legal to record
        // into and replay from a CUDA graph.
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
        .map_err(|err| driver_err("launch MatMulNBits int8 fp16 RMS-norm-prologue GEMV", err))
    }
}
