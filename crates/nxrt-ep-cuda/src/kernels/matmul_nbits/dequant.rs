use super::*;

impl MatMulNBitsKernel {
    /// Dequantize the int4/int8 weights to `[K, N]` fp16 and run the GEMM on
    /// cuBLASLt tensor cores.
    ///
    /// Returns `Ok(false)` when this call is not eligible, so the caller falls
    /// through to Marlin / the tiled GEMM under the usual fallback contract.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_dequant_f16_cublas_gemm(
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
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
        parts: MatMulNBitsWorkspaceParts,
    ) -> Result<bool> {
        // cuBLASLt's bias epilogue adds one value per output column into the f32
        // accumulator before rounding. That is exactly `bias_post_round == 0`
        // with a broadcast bias; a per-token residual (row stride N) or a folded
        // standalone `Add` (which must round the accumulator *first*) would be a
        // different computation, so both stay on the existing paths.
        if bias.is_some() && (bias_row_stride != 0 || self.fold_bias_post_round) {
            return Ok(false);
        }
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

        // Borrow retained caller capacity. The shared lane handles growth and
        // retirement outside dispatch; this helper only writes its region.
        let weight =
            caller_region_pointer(parts.dequantized, weight_bytes, "dequantized half weight")?;
        let result = self
            .launch_dequant_f16(
                packed,
                scales,
                scales_fp16,
                zero_points,
                weight,
                k_blocks,
                blob_size,
                zp_row_bytes,
                block_shift,
            )
            .and_then(|()| {
                let params = self.dequant_f16_gemm_ex(
                    cuptr(activation.data_ptr::<u8>() as *const c_void),
                    weight,
                    cuptr(output.data_ptr_mut::<u8>() as *const c_void),
                    m,
                    bias.map(|bias| cuptr(bias.data_ptr::<u8>() as *const c_void)),
                );
                // SAFETY: A is the freshly written [N, K] fp16 dequantized
                // weight, B the validated [M, K] fp16 activation, and C the op's
                // [M, N] fp16 output, which aliases neither. The workspace and
                // stream outlive the call.
                unsafe {
                    blas::governed_gemm_ex(
                        self.runtime.blas(),
                        self.runtime.stream_ptr(),
                        &params,
                        parts.blas,
                        "MatMulNBits",
                    )
                }
            });

        // The caller retains capacity; there is no per-launch release.
        result.map(|()| true)
    }

    /// The one place the dequantize + fp16 GEMM's column-major mapping lives, so
    /// the launch and the declared workspace requirement cannot drift apart.
    ///
    /// cuBLAS is column-major, and the row-major product `C[M, N] = A[M, K] ·
    /// W[K, N]` is the column-major product `Cᶜ[N, M] = Wᵀ · Aᶜ`. The
    /// dequantized weight is `[N, K]` row-major, i.e. `K × N` column-major, so
    /// transposing it gives the `N × K` first operand; the `[M, K]` row-major
    /// activation is already `K × M` column-major and needs no transpose. The
    /// epilogue bias then indexes the `m = N` axis, which is the output channel
    /// a MatMulNBits bias is defined over.
    pub(super) fn dequant_f16_gemm_ex(
        &self,
        activation: CUdeviceptr,
        weight_nk: CUdeviceptr,
        output: CUdeviceptr,
        m: usize,
        bias: Option<CUdeviceptr>,
    ) -> GemmEx {
        GemmEx {
            dtype: GemmDtype::F16,
            transa: true,
            transb: false,
            m: self.n,
            n: m,
            k: self.k,
            alpha: 1.0,
            beta: 0.0,
            a: weight_nk,
            lda: self.k,
            b: activation,
            ldb: self.k,
            c: output,
            ldc: self.n,
            epilogue: bias.map(|bias| GemmEpilogue {
                kind: GemmEpilogueKind::Bias,
                bias,
            }),
        }
    }

    /// Whether this node's quantization layout is expressible by the packed
    /// eight-nibble word the fp16 dequant kernel reads.
    pub(super) fn dequant_f16_block_shift(&self) -> Option<i32> {
        if self.bits != 4 || !self.k.is_multiple_of(8) {
            return None;
        }
        if !self.block_size.is_multiple_of(8) || !self.block_size.is_power_of_two() {
            return None;
        }
        Some(self.block_size.trailing_zeros() as i32)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dequant_f16(
        &self,
        packed: &TensorView,
        scales: &TensorView,
        scales_fp16: bool,
        zero_points: Option<&TensorView>,
        weight: cudarc::driver::sys::CUdeviceptr,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
        block_shift: i32,
    ) -> Result<()> {
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = zero_points
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let k = as_i32("K", self.k)?;
        let k_blocks_i = as_i32("K block count", k_blocks)?;
        let blob_size_i = as_i32("block blob size", blob_size)?;
        let zp_row_bytes_i = as_i32("zero-point row size", zp_row_bytes)?;
        let scales_fp16_flag: i32 = scales_fp16 as i32;
        let words = self.k / 8;
        let grid_x = words.div_ceil(BLOCK_THREADS as usize) as u32;
        let grid_y = as_i32("N", self.n)? as u32;
        let function =
            self.runtime
                .nvrtc_function(DEQUANT_F16_MODULE, DEQUANT_F16_SRC, DEQUANT_F16_ENTRY)?;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&weight)
            .arg(&k)
            .arg(&k_blocks_i)
            .arg(&blob_size_i)
            .arg(&zp_row_bytes_i)
            .arg(&block_shift)
            .arg(&scales_fp16_flag);
        // SAFETY: argument order/types match the CUDA entry point; all device
        // buffers were shape-validated and `weight` has N*K fp16 elements.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (grid_x.max(1), grid_y, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits f16 dequant", err))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dequant(
        &self,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
        group_indices: Option<&TensorView>,
        weight: cudarc::driver::sys::CUdeviceptr,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
    ) -> Result<()> {
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = zero_points
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let group_indices_ptr = group_indices
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let block_size = as_i32("block_size", self.block_size)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let blob_size = as_i32("block blob size", blob_size)?;
        let zp_row_bytes = as_i32("zero-point row size", zp_row_bytes)?;
        let bits = as_i32("bits", self.bits)?;
        let total = self.k * self.n;
        let blocks = total.div_ceil(BLOCK_THREADS as usize).clamp(1, 65_535) as u32;
        let function = self
            .runtime
            .nvrtc_function(DEQUANT_MODULE, DEQUANT_SRC, DEQUANT_ENTRY)?;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&group_indices_ptr)
            .arg(&weight)
            .arg(&k)
            .arg(&n)
            .arg(&block_size)
            .arg(&k_blocks)
            .arg(&blob_size)
            .arg(&zp_row_bytes)
            .arg(&bits);
        // SAFETY: argument order/types match the CUDA entry point; all device
        // buffers were shape-validated and `weight` has K*N f32 elements.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits dequant", err))
    }
}
