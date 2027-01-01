use super::*;

impl MatMulNBitsKernel {
    pub(super) fn uses_dequant_cublas_workspace(
        &self,
        dtype: DataType,
        a_shape: &[usize],
        group_indices_present: bool,
    ) -> bool {
        if dtype != DataType::Float32 || a_shape.is_empty() || a_shape[a_shape.len() - 1] != self.k
        {
            return false;
        }
        let Ok(m) = checked_matmul_rows(a_shape) else {
            return false;
        };
        f32_matmul_route(
            m,
            self.bits,
            self.accuracy_level,
            self.block_size,
            group_indices_present,
            self.round_affine_weights,
        ) == F32MatMulRoute::Dequant
    }

    /// Whether a half-precision activation at M>1 would take the dequantize +
    /// fp16 cuBLASLt tensor-core GEMM, which needs the same declared workspace
    /// the f32 fallback does. BFloat16 counts: it stages through Float16 and
    /// lands on the very same path, carrying this workspace with it.
    pub(super) fn uses_dequant_f16_cublas_workspace(
        &self,
        dtype: DataType,
        a_shape: &[usize],
        group_indices_present: bool,
    ) -> bool {
        if !matches!(dtype, DataType::Float16 | DataType::BFloat16)
            || a_shape.is_empty()
            || a_shape[a_shape.len() - 1] != self.k
            || group_indices_present
        {
            return false;
        }
        let Ok(m) = checked_matmul_rows(a_shape) else {
            return false;
        };
        if f16_decode_row_loop(
            m,
            self.k,
            self.gate_up_swiglu,
            self.rmsnorm_prologue,
            self.decomposed_silu,
            DECODE_GEMV_LOOP_MAX_M,
        ) {
            return false;
        }
        // Deliberately looser than the launch-site gates: this only has to be an
        // upper bound. Declaring a workspace a call turns out not to need costs
        // nothing, whereas under-declaring makes `governed_gemm_ex` fail at
        // launch — after the dequantize has already run — and silently fall back.
        m > 1
            && dequant_f16_gemm_enabled()
            && m >= DEQUANT_F16_GEMM_MIN_M
            && self.k.saturating_mul(self.n).saturating_mul(2)
                <= dequant_f16_gemm_max_scratch_bytes()
    }

    pub(super) fn marlin_shape_supported(&self) -> bool {
        self.block_size != 0 && self.k.is_multiple_of(16) && self.k.is_multiple_of(self.block_size)
    }

    pub(super) fn marlin_split_k(&self, m: usize) -> usize {
        if marlin_gemm::marlin_splitk_enabled() {
            marlin_gemm::choose_split_k(
                m,
                self.n,
                self.k / self.block_size.max(1),
                self.runtime.capabilities().multiprocessor_count(),
            )
        } else {
            1
        }
    }

    pub(super) fn accelerator_workspace_regions(
        &self,
        inputs: &[TensorMetadata<'_>],
        m: usize,
    ) -> Result<[std::alloc::Layout; 2]> {
        let Some(a) = inputs.first().filter(|a| a.present) else {
            return accelerator_regions(0, 0, 0, 1, false);
        };
        let reachable = matches!(a.dtype, DataType::Float16 | DataType::BFloat16)
            && a.shape.last() == Some(&self.k)
            && m > 1
            && !f16_decode_row_loop(
                m,
                self.k,
                self.gate_up_swiglu,
                self.rmsnorm_prologue,
                self.decomposed_silu,
                DECODE_GEMV_LOOP_MAX_M,
            );
        if !reachable {
            return accelerator_regions(0, 0, 0, 1, false);
        }
        let group_indices =
            !self.gate_up_swiglu && inputs.get(4).is_some_and(|input| input.present);
        let dequantized = (self.gate_up_swiglu
            || (!self.decomposed_silu && !self.rmsnorm_prologue))
            && self.dequant_f16_block_shift().is_some()
            && self.uses_dequant_f16_cublas_workspace(a.dtype, a.shape, group_indices);
        let marlin = !group_indices
            && (self.gate_up_swiglu || !self.decomposed_silu)
            && self.bits == 4
            && self.marlin_shape_supported()
            && self.marlin_weight_inputs_constant()
            && marlin_gemm::marlin_m_gt_1_enabled()
            && marlin_gemm::device_supports_marlin(
                self.runtime.capabilities().compute_capability(),
            );
        accelerator_regions(
            m,
            self.k,
            self.n,
            if marlin { self.marlin_split_k(m) } else { 1 },
            dequantized,
        )
    }

    pub(super) fn workspace_layout_for(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<MatMulNBitsWorkspaceLayout> {
        let a = inputs.first().filter(|a| a.present);
        let m = match a {
            Some(a) if a.shape.last() == Some(&self.k) => checked_matmul_rows(a.shape)?,
            _ => 0,
        };
        let blas = self.blas_workspace_requirement_for(inputs)?;
        let prefill = MatMulPrefillGeometry {
            dtype: a.map_or(DataType::Undefined, |a| a.dtype),
            m,
            k: self.k,
            n: self.n,
            gate_up: self.gate_up_swiglu,
            rmsnorm: self.rmsnorm_prologue,
            decomposed_silu: self.decomposed_silu,
        }
        .regions(
            DECODE_GEMV_LOOP_MAX_M,
            usize::try_from(blas.capacity.minimum())
                .map_err(|_| error("BLAS workspace exceeds usize; reduce prefill dimensions"))?,
        )?;
        let output_elements = if a.is_some_and(|a| a.dtype == DataType::BFloat16) {
            m.checked_mul(self.n).ok_or_else(|| {
                error("BF16 result element count overflows; reduce the output shape")
            })?
        } else {
            0
        };
        let f32_scratch = if a.is_some_and(|a| a.dtype == DataType::Float32) {
            match f32_matmul_route(
                m,
                self.bits,
                self.accuracy_level,
                self.block_size,
                inputs.get(4).is_some_and(|input| input.present),
                self.round_affine_weights,
            ) {
                F32MatMulRoute::QuantizedGemv => {
                    Accuracy4Geometry::new(self.k, self.block_size)?.allocation_layout()?
                }
                F32MatMulRoute::Dequant => F32DequantGeometry::new(m, self.k, self.n)?.weight,
                _ => std::alloc::Layout::new::<()>(),
            }
        } else {
            std::alloc::Layout::new::<()>()
        };
        MatMulNBitsWorkspaceLayout::new(
            prefill,
            inputs,
            &self.constant_inputs,
            self.gate_up_swiglu,
            output_elements,
            f32_scratch,
            self.accelerator_workspace_regions(inputs, m)?,
        )
    }

    pub(super) fn workspace_requirement_for(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<WorkspaceRequirement> {
        let layout = self.workspace_layout_for(inputs)?;
        Ok(blas::governed_workspace_requirement(layout.bytes()))
    }

    pub(super) fn bind_prefill_workspace(
        &self,
        inputs: &[TensorView],
        workspace: Option<WorkspaceView>,
    ) -> Result<MatMulNBitsWorkspaceParts> {
        // Single-token/empty half routes cannot reach a prefill or BLAS launch.
        // Keep their established hot path free of metadata construction/planning.
        let a = inputs
            .first()
            .ok_or_else(|| error("workspace binding requires activation input A"))?;
        let m = if a.shape.last() == Some(&self.k) {
            checked_matmul_rows(a.shape)?
        } else {
            0
        };
        if m <= 1
            || f16_decode_row_loop(
                m,
                self.k,
                self.gate_up_swiglu,
                self.rmsnorm_prologue,
                self.decomposed_silu,
                DECODE_GEMV_LOOP_MAX_M,
            )
        {
            return Ok(MatMulNBitsWorkspaceParts::EMPTY);
        }
        let binding = self.bind_workspace(inputs, workspace)?;
        if self.runtime.is_capturing()?
            && let Some(used) = binding.used
        {
            self.runtime
                .require_registered_workspace_capture(used, "MatMulNBits half-prefill composite")?;
        }
        Ok(binding.prefill)
    }

    pub(super) fn bind_workspace(
        &self,
        inputs: &[TensorView],
        workspace: Option<WorkspaceView>,
    ) -> Result<MatMulNBitsWorkspaceBinding> {
        // The concrete kernel accepts at most the positional facts it stores.
        // Keep runtime refinement on the stack, including single-token decode.
        if inputs.len() > self.constant_inputs.len() {
            return Err(error(
                "too many inputs to bind MatMulNBits workspace; use the declared fusion signature",
            ));
        }
        let metadata: [_; MATMUL_MAX_INPUTS] = std::array::from_fn(|index| {
            inputs
                .get(index)
                .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
                .unwrap_or(TensorMetadata::new(DataType::Undefined, &[], false))
        });
        self.workspace_layout_for(&metadata[..inputs.len()])?
            .bind(workspace)
    }

    pub(super) fn blas_workspace_requirement_for(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<WorkspaceRequirement> {
        let Some(a) = inputs.first().filter(|a| a.present) else {
            return Ok(WorkspaceRequirement::NONE);
        };
        let group_indices_present = inputs.get(4).is_some_and(|input| input.present);
        // The fused gate/up node has no group-index or bias slot: it spends
        // inputs 3..=4 on the up projection's packed weights and scales, and
        // 5..=6 on the two zero-point tensors. Reading them positionally, as the
        // unfused node does, makes every fused node look group-indexed and
        // bias-carrying, which silently denies it a workspace.
        let fused = self.gate_up_swiglu;
        let dtype = if self.uses_dequant_cublas_workspace(a.dtype, a.shape, group_indices_present) {
            GemmDtype::F32
        } else if self.uses_dequant_f16_cublas_workspace(
            a.dtype,
            a.shape,
            !fused && group_indices_present,
        ) {
            GemmDtype::F16
        } else {
            return Ok(WorkspaceRequirement::NONE);
        };
        let m = checked_matmul_rows(a.shape)?;
        if dtype == GemmDtype::F16 {
            // Take the larger of the bias and no-bias plans rather than trying to
            // predict which the launch will pick: the requirement only has to be
            // an upper bound, and under-declaring fails the launch outright.
            let mut bytes = 0;
            let biases: &[Option<u64>] = if fused { &[None] } else { &[None, Some(0)] };
            for bias in biases {
                let params = self.dequant_f16_gemm_ex(1, 1, 1, m, *bias);
                bytes = bytes.max(blas::gemm_ex_workspace_bytes(self.runtime.blas(), &params)?);
            }
            return Ok(blas::governed_workspace_requirement(bytes));
        }
        let geometry = F32DequantGeometry::new(m, self.k, self.n)?;
        let params = GemmParams {
            dtype,
            a: 1,
            b: 1,
            c: 1,
            m,
            k: self.k,
            n: self.n,
            batch: 1,
            a_batch_stride: geometry.activation_elements,
            b_batch_stride: 0,
            epilogue: inputs
                .get(5)
                .filter(|bias| bias.present)
                .map(|_| GemmEpilogue {
                    kind: GemmEpilogueKind::Bias,
                    bias: 0,
                }),
        };
        let bytes = blas::gemm_workspace_bytes(self.runtime.blas(), &params)?;
        Ok(blas::governed_workspace_requirement(bytes))
    }
}
