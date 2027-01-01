use super::*;

impl MatMulNBitsKernel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_accuracy4_gemv(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
        workspace: Accuracy4Scratch,
    ) -> Result<()> {
        let quantize_function =
            self.runtime
                .nvrtc_function(GEMV_MODULE, GEMV_SRC, QUANTIZE_ACCURACY4_ENTRY)?;
        let capabilities = self.runtime.capabilities();
        let stage64 = use_accuracy4_stage64(
            self.n,
            capabilities.multiprocessor_count(),
            capabilities.compute_capability(),
            capabilities.max_shared_memory_per_block_optin(),
        );
        let gemv_entry = if stage64 {
            GEMV_ACCURACY4_STAGE64_ENTRY
        } else {
            GEMV_ACCURACY4_ENTRY
        };
        let gemv_function = self
            .runtime
            .nvrtc_function(GEMV_MODULE, GEMV_SRC, gemv_entry)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let bias_ptr = bias
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let padded_k = as_i32("padded K", workspace.padded_k)?;

        let mut quantize_builder = self.runtime.stream().launch_builder(&quantize_function);
        quantize_builder
            .arg(&activation_ptr)
            .arg(&workspace.quantized_activation)
            .arg(&workspace.activation_scale)
            .arg(&k)
            .arg(&padded_k);
        // SAFETY: the borrowed workspace covers padded_k int8 values plus one
        // f32 scale per block-32, and the scalar ABI matches the quantization
        // entry point. One warp (CUDA block) quantizes one K-block.
        unsafe {
            quantize_builder.launch(LaunchConfig {
                grid_dim: ((workspace.padded_k / 32) as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|err| driver_err("launch MatMulNBits accuracy_level=4 quantization", err))?;

        let mut gemv_builder = self.runtime.stream().launch_builder(&gemv_function);
        gemv_builder
            .arg(&workspace.quantized_activation)
            .arg(&workspace.activation_scale)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks);
        // SAFETY: this path is restricted to symmetric block-32 M=1 inputs; the
        // persistent quantized activation is initialized by the preceding stream
        // launch, and the scalar ABI matches the tiled GEMV entry point.
        unsafe {
            gemv_builder.launch(LaunchConfig {
                grid_dim: (
                    self.n.div_ceil(GEMV_ACCURACY4_COLUMNS_PER_BLOCK) as u32,
                    1,
                    1,
                ),
                block_dim: (GEMV_ACCURACY4_THREADS, 1, 1),
                shared_mem_bytes: if stage64 {
                    GEMV_ACCURACY4_STAGE64_SHARED_BYTES
                } else {
                    GEMV_ACCURACY4_SHARED_BYTES
                },
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits accuracy_level=4 GEMV", err))
    }

    /// General-block-size fp32-activation accuracy_level=4 decode GEMV. Quantizes
    /// the fp32 activation to int8 ONCE per K-block into the caller workspace
    /// (matching the tiled reference's per-block quantization), then runs a
    /// warp-per-column blockwise GEMV whose grid width is chosen from the device
    /// multiprocessor count so it fills consumer and datacenter GPUs alike. This
    /// replaces the grid-starved tiled `matmul_nbits_accuracy4` fallback for M==1
    /// int4 decode (any power-of-two block_size, symmetric or asymmetric),
    /// bit-for-bit identically, and eliminates the per-output re-quantization.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_accuracy4_gemv_blockwise(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
        workspace: Accuracy4Scratch,
    ) -> Result<()> {
        let quantize_function = self.runtime.nvrtc_function(
            GEMV_MODULE,
            GEMV_SRC,
            QUANTIZE_ACCURACY4_BLOCKWISE_ENTRY,
        )?;
        let gemv_function =
            self.runtime
                .nvrtc_function(GEMV_MODULE, GEMV_SRC, GEMV_ACCURACY4_BLOCKWISE_ENTRY)?;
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
        let block_size = as_i32("block_size", self.block_size)?;
        let k_blocks_arg = as_i32("K block count", k_blocks)?;
        let blob_size_arg = as_i32("block blob size", blob_size)?;
        let zp_row_bytes_arg = as_i32("zero-point row size", zp_row_bytes)?;
        let padded_k = as_i32("padded K", workspace.padded_k)?;

        let mut quantize_builder = self.runtime.stream().launch_builder(&quantize_function);
        quantize_builder
            .arg(&activation_ptr)
            .arg(&workspace.quantized_activation)
            .arg(&workspace.activation_scale)
            .arg(&k)
            .arg(&block_size)
            .arg(&padded_k);
        // SAFETY: the borrowed workspace covers padded_k int8 values plus one
        // f32 scale per K-block, and the scalar ABI matches the quantization
        // entry point. One warp (CUDA block) quantizes one K-block.
        unsafe {
            quantize_builder.launch(LaunchConfig {
                grid_dim: (k_blocks as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|err| {
            driver_err(
                "launch MatMulNBits accuracy_level=4 blockwise quantization",
                err,
            )
        })?;

        let warps =
            select_accuracy4_gemv_warps(self.n, self.runtime.capabilities().multiprocessor_count());
        let grid = self.n.div_ceil(warps as usize) as u32;
        let mut gemv_builder = self.runtime.stream().launch_builder(&gemv_function);
        gemv_builder
            .arg(&workspace.quantized_activation)
            .arg(&workspace.activation_scale)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks_arg)
            .arg(&block_size)
            .arg(&blob_size_arg)
            .arg(&zp_row_bytes_arg);
        // SAFETY: the persistent quantized activation is initialized by the
        // preceding stream launch, the scalar ABI matches the blockwise GEMV
        // entry point, and each warp reduces exactly one output column.
        unsafe {
            gemv_builder.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (warps * 32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits accuracy_level=4 blockwise GEMV", err))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_accuracy4(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        m: usize,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
    ) -> Result<()> {
        let total = m.checked_mul(self.n).ok_or_else(|| {
            error(format!(
                "accuracy_level=4 output size {m} * {} overflows usize",
                self.n
            ))
        })?;
        let blocks = total.div_ceil(BLOCK_THREADS as usize).clamp(1, 65_535) as u32;
        let function =
            self.runtime
                .nvrtc_function(ACCURACY4_MODULE, ACCURACY4_SRC, ACCURACY4_ENTRY)?;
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
        let m = as_i32("M", m)?;
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let block_size = as_i32("block_size", self.block_size)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let blob_size = as_i32("block blob size", blob_size)?;
        let zp_row_bytes = as_i32("zero-point row size", zp_row_bytes)?;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&m)
            .arg(&k)
            .arg(&n)
            .arg(&block_size)
            .arg(&k_blocks)
            .arg(&blob_size)
            .arg(&zp_row_bytes);
        // SAFETY: all tensors were dtype/shape/contiguity validated above and
        // the scalar ABI matches `matmul_nbits_accuracy4`.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits accuracy_level=4", err))
    }
}
