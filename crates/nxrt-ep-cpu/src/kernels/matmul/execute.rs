use super::*;

impl Kernel for MatMulKernel {
    fn resolve_output_shapes(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        projection_shapes(inputs)
    }

    fn workspace_requirement(
        &self,
        _inputs: &[nxrt_ep_api::TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        Ok(nxrt_ep_api::WorkspacePreparation::Deferred)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _metadata: &[nxrt_ep_api::TensorMetadata<'_>],
        _output_metadata: &[nxrt_ep_api::OutputMetadata<'_>],
        _cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        check_arity("MatMul", inputs, outputs, 2, 2, 1)?;
        let requirement = if wide::required(inputs, outputs) {
            wide::workspace(inputs, outputs, true)?
        } else if integer::required(inputs, outputs) {
            integer::workspace(inputs, outputs)?
        } else {
            let geom = matmul_geometry(&inputs[0], &inputs[1])?;
            self.result_plan(inputs, outputs, &geom, self.backend)?
                .requirement()
        };
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
            requirement,
        ))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.execute_with_workspace_usage(inputs, outputs, workspace)
            .map(|_| ())
    }

    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.prepack.set_constant_inputs(constant_inputs);
    }

    fn shareable_constant_state(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        self.prepack.shareable_constant_state()
    }
    fn adopt_shareable_constant_state(
        &mut self,
        state: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        self.prepack.adopt_shareable_constant_state(state)
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_with_workspace_usage(inputs, outputs, None)
            .map(|_| ())
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn estimated_flops(&self) -> Option<u64> {
        self.flops
    }
}

impl MatMulKernel {
    pub(crate) fn new(
        resources: CpuMemoryResources,
        flops: Option<u64>,
        backend: CpuBackend,
    ) -> Self {
        Self {
            backend,
            prepack: MatMulPrepack::new(resources),
            flops,
        }
    }

    pub(in super::super) fn prepare_operand<'a>(
        &self,
        index: usize,
        original: &'a TensorView<'_>,
    ) -> Result<DenseOperand<'a>> {
        if index >= 2 {
            return Err(EpError::KernelFailed(format!(
                "MatMul operand preparation received slot {index}; use A=0 or B=1"
            )));
        }
        self.prepack.dense(index, original)
    }

    /// Consume prepared row-major f32 storage without erasing its grant identity.
    /// Source readers remain alive through optional packing and execution.
    pub(in super::super) fn execute_prepared_operands(
        &self,
        a: &DenseOperand<'_>,
        a_shape: &[usize],
        b: &DenseOperand<'_>,
        b_shape: &[usize],
        output: &mut [f32],
        execution: &mut operation::BoundOperation<'_, '_>,
    ) -> Result<()> {
        self.execute_prepared_operands_with_backend(
            a,
            a_shape,
            b,
            b_shape,
            output,
            execution,
            self.backend,
        )
    }

    pub(super) fn execute_prepared_operands_with_backend(
        &self,
        a: &DenseOperand<'_>,
        a_shape: &[usize],
        b: &DenseOperand<'_>,
        b_shape: &[usize],
        output: &mut [f32],
        execution: &mut operation::BoundOperation<'_, '_>,
        backend: CpuBackend,
    ) -> Result<()> {
        for (name, values, shape) in [("A", a, a_shape), ("B", b, b_shape)] {
            let expected = checked_matmul_numel(shape, name)?;
            std::alloc::Layout::array::<f32>(expected).map_err(|_| EpError::KernelFailed(format!("MatMul prepared {name} shape {shape:?} exceeds addressable f32 storage; reduce the dimensions")))?;
            if values.len() != expected {
                return Err(EpError::KernelFailed(format!(
                    "MatMul prepared {name} has {} elements but shape {shape:?} requires {expected}; preserve the complete prepared operand",
                    values.len()
                )));
            }
        }
        let geometry = matmul_geometry_from_shapes(a_shape, b_shape)?;
        std::alloc::Layout::array::<f32>(geometry.result_len).map_err(|_| EpError::KernelFailed(format!("MatMul prepared output needs {} f32 elements, exceeding addressable storage; reduce the broadcast dimensions",geometry.result_len)))?;

        let right = b.as_ref();
        matmul_dense_into_with_backend(
            a.as_ref(),
            right,
            &geometry,
            backend,
            Some(&self.prepack),
            output,
            execution,
        )
    }

    #[cfg(test)]
    pub(super) fn execute_prepared_fixture(
        &self,
        a: &DenseOperand<'_>,
        a_shape: &[usize],
        b: &DenseOperand<'_>,
        b_shape: &[usize],
        output: &mut [f32],
    ) -> Result<()> {
        self.execute_prepared_fixture_with_backend(a, a_shape, b, b_shape, output, self.backend)
    }
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_prepared_fixture_with_backend(
        &self,
        a: &DenseOperand<'_>,
        a_shape: &[usize],
        b: &DenseOperand<'_>,
        b_shape: &[usize],
        output: &mut [f32],
        backend: CpuBackend,
    ) -> Result<()> {
        let plan = operation::OperationPlan::f32_shapes(a_shape, b_shape, backend)?;
        with_operation_fixture(&plan, |execution| {
            self.execute_prepared_operands_with_backend(
                a, a_shape, b, b_shape, output, execution, backend,
            )
        })
    }
    pub(super) fn phase_plan(
        &self,
        inputs: &[TensorView],
        geom: &MatMulGeometry,
        backend: CpuBackend,
    ) -> Result<operation::OperationPlan> {
        operation::OperationPlan::projection(
            &inputs[0],
            &inputs[1],
            geom,
            backend,
            operation::DecodeRoutes::RowsOrVectors,
            self.prepack.constant_inputs[1],
            false,
        )
    }
    pub(super) fn result_plan(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        geom: &MatMulGeometry,
        backend: CpuBackend,
    ) -> Result<operation::ResultPlan> {
        let direct = outputs
            .first()
            .is_some_and(|out| output_is_direct_f32_eligible(&inputs[0], &inputs[1], out))
            && !operation::constant_half_rescue(
                &inputs[0],
                &inputs[1],
                geom,
                self.prepack.constant_inputs[1],
            );
        let storage = if direct {
            operation::ResultStorage::Direct(geom.result_len)
        } else {
            operation::ResultStorage::Workspace(geom.result_len)
        };
        operation::ResultPlan::new(self.phase_plan(inputs, geom, backend)?, storage)
    }

    #[cfg(test)]
    pub(super) fn execute_with_backend(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        backend: CpuBackend,
    ) -> Result<()> {
        check_arity("MatMul", inputs, outputs, 2, 2, 1)?;
        let requirement = if wide::required(inputs, outputs) {
            wide::workspace(inputs, outputs, true)?
        } else if integer::required(inputs, outputs) {
            integer::workspace(inputs, outputs)?
        } else {
            let geom = matmul_geometry(&inputs[0], &inputs[1])?;
            self.result_plan(inputs, outputs, &geom, backend)?
                .requirement()
        };
        let mut backing = vec![0u128; (requirement.capacity.preferred() as usize).div_ceil(16)];
        let workspace = (!backing.is_empty()).then(|| {
            nxrt_ep_api::WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                backing.len() * 16,
            )
        });
        self.run_with_backend(inputs, outputs, backend, workspace)
            .map(|_| ())
    }

    /// Capacity of the complete selected result-plus-phase layout, including
    /// staged decode results. This is not touched bytes or allocator charge;
    /// wide arithmetic keeps its separate attribution.
    pub(in super::super) fn execute_with_workspace_usage(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<nxrt_ep_api::WorkspaceView>,
    ) -> Result<Option<usize>> {
        self.run_with_backend(inputs, outputs, self.backend, workspace)
    }
    pub(super) fn run_with_backend(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        backend: CpuBackend,
        workspace: Option<nxrt_ep_api::WorkspaceView>,
    ) -> Result<Option<usize>> {
        check_arity("MatMul", inputs, outputs, 2, 2, 1)?;
        if super::super::matmul::wide::required(inputs, outputs) {
            return super::super::matmul::wide::matmul("MatMul", inputs, outputs, false, workspace)
                .map(|_| None);
        }
        if integer::required(inputs, outputs) {
            return integer::matmul(inputs, outputs, workspace).map(|_| None);
        }

        // F64 consumed the original views above; the resolved backend only
        // selects arithmetic for the remaining f32/half paths.
        let geom = matmul_geometry(&inputs[0], &inputs[1])?;
        let result_plan = self.result_plan(inputs, outputs, &geom, backend)?;
        // SAFETY: executor lends exclusive Host storage, disjoint from tensors,
        // until the blocking operation and every worker join.
        let mut result = unsafe { result_plan.bind(workspace) }?;
        let bytes = result.bytes();
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            (numel(&geom.batch_shape) as u64)
                .saturating_mul(geom.m as u64)
                .saturating_mul(geom.n as u64)
                .saturating_mul(geom.k as u64)
                .saturating_mul(2)
        });

        // SAFETY: Direct has the live eligibility proof; Workspace staging is
        // disjoint until the successful final publish.
        unsafe {
            result.with_output("MatMul", &mut outputs[0], |out, execution| {
                self.compute_into(inputs, &geom, backend, out, execution)
            })
        }?;
        Ok(Some(bytes))
    }

    pub(super) fn compute_into(
        &self,
        inputs: &[TensorView],
        geom: &MatMulGeometry,
        backend: CpuBackend,
        out: &mut operation::OutputSlot<'_>,
        execution: &mut operation::BoundOperation<'_, '_>,
    ) -> Result<()> {
        if out.len() != geom.result_len {
            return Err(EpError::KernelFailed(format!(
                "MatMul requires {} output values, received {}; bind the complete result",
                geom.result_len,
                out.len()
            )));
        }
        if out.is_empty() {
            validate_f32_widen_input("MatMul empty A", &inputs[0])?;
            validate_f32_widen_input("MatMul empty B", &inputs[1])?;
            return Ok(());
        }
        // Fast path for unbatched M=1, N=1 contiguous aligned F32 dot product
        // (e.g. MoE shared-expert scalar gate `[1, 1, K] x [K, 1]`): avoids
        // prepack cache lookup, transpose materialization, and parallel GEMV.
        if geom.m == 1
            && geom.n == 1
            && geom.k >= 32
            && numel(&geom.batch_shape) <= 1
            && inputs[0].dtype == nxrt_ir::DataType::Float32
            && inputs[1].dtype == nxrt_ir::DataType::Float32
            && inputs[0].is_contiguous()
            && inputs[1].is_contiguous()
            && inputs[0].numel() == geom.k
            && inputs[1].numel() == geom.k
            && inputs[0].device.is_host_accessible()
            && inputs[1].device.is_host_accessible()
            && inputs[0].data_ptr::<f32>().is_aligned()
            && inputs[1].data_ptr::<f32>().is_aligned()
        {
            inputs[0].validate()?;
            inputs[1].validate()?;
            // SAFETY: validated host-accessible contiguous aligned f32 slices of length geom.k.
            let a = unsafe { std::slice::from_raw_parts(inputs[0].data_ptr::<f32>(), geom.k) };
            let b = unsafe { std::slice::from_raw_parts(inputs[1].data_ptr::<f32>(), geom.k) };
            out.initialized()[0] = dot_f32_scalar_or_neon(a, b);
            return Ok(());
        }
        // FP16 storage GEMV: when B is a constant Float16 weight and M=1
        // (decode), GEMV directly from the f16 mmap'd data — reading 2 bytes
        // per weight instead of 4, halving memory bandwidth. This MUST be
        // checked before try_matmul_half_into: the blocked GEMM is ~4× slower than
        // the bandwidth-optimal NEON GEMV at M=1 decode shapes.
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if backend == CpuBackend::Accelerate
            && geom.m == 1
            && numel(&geom.batch_shape) <= 1
            && geom.b_promoted_rank == 2
            && inputs[1].dtype == nxrt_ir::DataType::Float16
            && half_source::aligned_host(&inputs[1])
        {
            // Try the transposed-B cache first (contiguous weights).
            if let Some(bt_f16) =
                self.prepack
                    .transposed_b_half(&inputs[1], geom.k, geom.n, HalfFormat::F16)?
            {
                #[cfg(all(test, target_arch = "aarch64"))]
                GEMV_F16_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let a_dense = self.prepack.dense(0, &inputs[0])?;
                let out = out.initialized();
                out.fill(0.0);
                accelerate_gemm::neon_gemv_f16_col_parallel(
                    &a_dense,
                    bt_f16.as_slice(),
                    out,
                    geom.k,
                    geom.n,
                );
                return Ok(());
            }
            // Column-major B[K,N] with strides [1, K]: memory is already
            // B^T[N,K] row-major — exactly what the GEMV expects. Use the raw
            // mmap'd data directly (zero-copy, no transpose needed). This
            // avoids a ~960 ms f32 densification on the 896×151936 lm_head
            // weight that would otherwise dominate the first decode step.
            let b_view = &inputs[1];
            if self.prepack.constant_inputs[1]
                && b_view.shape.len() == 2
                && b_view.strides.len() == 2
                && b_view.strides[0] == 1
                && b_view.strides[1] == b_view.shape[0] as i64
            {
                #[cfg(all(test, target_arch = "aarch64"))]
                GEMV_F16_COLMAJ_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                #[cfg(all(test, target_arch = "aarch64"))]
                GEMV_F16_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let a_dense = self.prepack.dense(0, &inputs[0])?;
                let bt_f16 = half_source::column_major("MatMul column-major decode B", b_view)?
                    .ok_or_else(|| EpError::KernelFailed("MatMul column-major decode lost its aligned dense Host layout; prepare the matching B view".into()))?;
                let out = out.initialized();
                out.fill(0.0);
                accelerate_gemm::neon_gemv_f16_col_parallel(&a_dense, bt_f16, out, geom.k, geom.n);
                return Ok(());
            }
        }

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if backend == CpuBackend::Accelerate
            && geom.m == 1
            && numel(&geom.batch_shape) <= 1
            && geom.b_promoted_rank == 2
            && untransposed_f16_decode_into(
                &self.prepack,
                &inputs[0],
                &inputs[1],
                geom.k,
                geom.n,
                out,
            )?
        {
            return Ok(());
        }

        // x86 16-bit storage GEMV: the mirror of the Accelerate path above.
        // `try_matmul_half_into` packs both operands into cache-sized panels, which
        // pays for itself only when a panel of B is reused across several rows
        // of A. At M=1 there is no reuse, so the packing is pure overhead on a
        // memory-bound problem. Must precede `try_matmul_half_into` for the same
        // reason the Accelerate block does.
        //
        // Serves bf16 as well as f16. bf16 had no decode GEMV at all, so a
        // single-token decode was widening and packing the entire weight to
        // multiply it by one row.
        //
        // Which of the two GEMVs runs is `half_decode_gemv_dispatch`'s call,
        // not this site's: a *constant* [K, N] weight is transposed once
        // (budgeted, see `node_weight_transpose_cache_bytes`) and read by
        // `gemv_half_nk`, because the in-place [K, N] walk crosses a page
        // every `p` and runs 1.56-2.98x slower. A non-constant B, or a
        // declined cache, still reads in place through `gemv_half_kn` — so
        // this site remains available to a weight a prepacked transpose could
        // not serve. The transpose carries an actual 2*K*N Host grant and
        // remains reclaimable while idle; its forecast is not an admission.
        //
        // No weight is large enough to divert this to the fused GEBP. That
        // handover existed (`half_decode_prefers_gebp`, `k * n >= 1M`) and was
        // retired: re-measured through this kernel with
        // `benches/half_decode_gemv_ab.rs` it is a loss at every shape at 8
        // threads (1.3x-5.0x) and a loss at the model shapes even at 32
        // (k = 4096 1.1x-2.4x, a 136M lm_head 1.16x).
        //
        // The GEBP earns its packing by reusing a `KC x NR` panel across the
        // rows of A, and at `m == 1` `m_panels` is 1 -- every panel is
        // consumed once, so none of the packing is repaid. What it costs is
        // ~2x the DRAM read traffic (`pack_b_half` walks B column-strip-major
        // and uses 32 bytes of each 64-byte line at the usual one panel per
        // strip) plus the widening work and a fork/join over strips that one
        // row of A cannot amortise. So there is nothing to retune: a
        // decode-specialised GEBP that skips packing B is this GEMV.
        //
        // A *batched* `m == 1` half MatMul still reaches the GEBP through
        // `try_matmul_half_into`, because the batch guard below keeps it off this
        // GEMV and its only other destination is the row-blocked GEMM.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if try_half_decode_gemv_into(&self.prepack, &inputs[0], &inputs[1], geom, out)? {
            return Ok(());
        }

        // Shared with `Gemm`; see `prepare_packed_half_prefill`.

        // Dedicated half-precision path: contiguous f16/bf16 operands stay in
        // 16-bit storage and are packed in cache-sized panels for f32
        // accumulation. Bf16 may use the runtime-gated AVX-512 BF16 kernel;
        // every other host uses the portable blocked implementation.
        if try_matmul_half_into(&inputs[0], &inputs[1], geom, execution.half_tile(), out)? {
            return Ok(());
        }

        // Non-contiguous f16 weight rescue: when B is a constant Float16 weight
        // stored column-major (e.g. lm_head vocab projection), route through
        // BNNS with `trans_b: true` to avoid materialising a contiguous copy.
        //
        // Column-major B[K,N] in memory is equivalent to row-major B^T[N,K].
        // BNNS `trans_b` handles the transpose internally via AMX, eliminating
        // a 272 MB strided copy that previously cost ~280 ms.
        //
        // For non-column-major non-contiguous layouts, fall back to the
        // contiguous copy path (cached when retention is admitted, otherwise
        // owned only by this call).
        //
        // The `constant_inputs[1]` guard is essential: non-constant activations
        // (e.g. a Transpose view of another op's output) must NOT enter this
        // block because `contiguous_b_f16()` returns None for non-constants,
        // which would leave `out` as all zeros — a silent correctness bug.
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if operation::constant_half_rescue(
            &inputs[0],
            &inputs[1],
            geom,
            self.prepack.constant_inputs[1],
        ) {
            #[cfg(test)]
            NONCONTIG_RESCUE_TEST_HITS.set(NONCONTIG_RESCUE_TEST_HITS.get() + 1);
            let b_view = &inputs[1];
            let b_shape = b_view.shape;
            let b_strides = b_view.strides;

            let a_bits = half_source::contiguous("MatMul constant-layout rescue A", &inputs[0])?
                .ok_or_else(|| EpError::KernelFailed("MatMul constant-layout rescue needs aligned contiguous Host A; prepare the matching activation view".into()))?;

            // Check for column-major: 2-D with strides [1, K] (stride-0 = 1,
            // stride-1 = rows). This is exactly B^T stored row-major.
            let is_column_major = b_shape.len() == 2
                && b_strides.len() == 2
                && b_strides[0] == 1
                && b_strides[1] == b_shape[0] as i64;

            // A trivial batch (all dims are 1) behaves identically to no batch.
            let trivial_batch =
                geom.batch_shape.is_empty() || geom.batch_shape.iter().all(|&d| d == 1);

            if out.is_empty() || geom.k == 0 {
                out.initialized().fill(0.0);
            } else {
                let tile=execution.half_tile().ok_or_else(|| EpError::KernelFailed("half MatMul constant-layout rescue needs its prepared fallback lane; prepare and bind operation workspace before dispatch".into()))?;
                {
                    if is_column_major && trivial_batch {
                        // B is column-major [K,N]: memory is row-major B^T[N,K].
                        // Pass the raw data and let BNNS transpose internally.
                        let bt_bits = half_source::column_major("MatMul constant-layout rescue B", b_view)?
                            .ok_or_else(|| EpError::KernelFailed("MatMul constant-layout rescue lost its aligned dense Host B layout; prepare the matching weight view".into()))?;
                        let out = out.initialized();
                        out.fill(0.0);
                        if !accelerate_gemm::bnns_matmul_f16_trans_b(
                            a_bits, bt_bits, out, geom.m, geom.k, geom.n,
                        ) {
                            // Fallback: materialise contiguous copy
                            if let Some(b_contig) = self.prepack.contiguous_b_f16(b_view)? {
                                tile.run(a_bits, b_contig.as_slice(), out)?;
                            }
                        }
                    } else if let Some(b_contig) = self.prepack.contiguous_b_f16(b_view)? {
                        let out = out.initialized();
                        out.fill(0.0);
                        // Non-column-major or batched: use the prepared copy,
                        // borrowing the cache or owning a temporary until compute ends.
                        if trivial_batch {
                            if !accelerate_gemm::bnns_matmul_f16(
                                a_bits,
                                b_contig.as_slice(),
                                out,
                                geom.m,
                                geom.k,
                                geom.n,
                            ) {
                                tile.run(a_bits, b_contig.as_slice(), out)?;
                            }
                        } else {
                            bnns_half_dense_into(a_bits, b_contig.as_slice(), geom, out, tile)?;
                        }
                    } else {
                        out.initialized().fill(0.0);
                    }
                }
            }
            return Ok(());
        }

        matmul_prepacked_into(
            &inputs[0],
            &inputs[1],
            geom,
            backend,
            &self.prepack,
            out,
            execution,
        )
    }
}

/// Whether `MatMulKernel::execute` may GEMM directly into `out`'s backing
/// buffer instead of the intermediate-vector + narrowing fallback.
///
/// Requires an aligned, addressable CPU Float32 contiguous output and no
/// overlap with either input's complete physical stride span. This includes
/// raw half/rescue readers, padded views and negative strides. Invalid source
/// span geometry conservatively selects staged output; source conversion still
/// performs its own typed validation before reading payloads.
pub(crate) fn output_is_direct_f32_eligible(
    a: &TensorView,
    b: &TensorView,
    out: &TensorMut,
) -> bool {
    use nxrt_ir::DataType;
    use nxrt_ir::DeviceType;

    if out.device.device_type != DeviceType::Cpu
        || out.dtype != DataType::Float32
        || !out.is_contiguous()
    {
        return false;
    }

    // Row-major-contiguous Float32: the whole logical extent is one dense range
    // starting at the element origin.
    let Some(out_bytes) = out
        .checked_byte_size()
        .filter(|&bytes| bytes <= isize::MAX as usize)
    else {
        return false;
    };
    let Some(out_origin) = (out.data.0 as usize).checked_add(out.byte_offset) else {
        return false;
    };
    // Empty outputs return before constructing a typed slice. Their unused
    // allocation sentinel need not have f32 alignment.
    if out_bytes != 0
        && (out_origin == 0 || !out_origin.is_multiple_of(std::mem::align_of::<f32>()))
    {
        return false;
    }
    let Some(out_end) = out_origin.checked_add(out_bytes) else {
        return false;
    };

    !std::iter::once(a)
        .chain(std::iter::once(b))
        .any(|input| output_overlaps_input(out_origin, out_end, input, out.device))
}

/// Pointer-range overlap test between the output byte range `[out_origin,
/// out_end)` and one input's element-origin byte range, on the same device.
/// Absent (null) inputs never overlap.
pub(super) fn output_overlaps_input(
    out_origin: usize,
    out_end: usize,
    input: &TensorView,
    out_device: nxrt_ir::DeviceId,
) -> bool {
    if input.is_absent() || input.device != out_device {
        return false;
    }
    // Raw half/rescue paths may still read a noncontiguous source while Y is
    // written. Logical element bytes do not cover padding or negative strides.
    use crate::strided::validate_host_storage;
    let geometry = match input.dtype {
        DataType::Float32 => validate_host_storage::<f32>("MatMul direct output", "input", input),
        DataType::Float64 => validate_host_storage::<f64>("MatMul direct output", "input", input),
        DataType::Float16 => {
            validate_host_storage::<half::f16>("MatMul direct output", "input", input)
        }
        DataType::BFloat16 => {
            validate_host_storage::<half::bf16>("MatMul direct output", "input", input)
        }
        _ => return true,
    };
    geometry.map_or(true, |geometry| {
        geometry.overlaps_range(out_origin, out_end)
    })
}
