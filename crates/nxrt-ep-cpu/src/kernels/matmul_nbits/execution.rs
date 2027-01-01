use super::*;

impl Kernel for MatMulNBitsKernel {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        // A post-store bias preserves the projection's leading axes even
        // when they only become concrete after an earlier dynamic operator.
        let activation = inputs
            .first()
            .filter(|input| input.present)
            .ok_or_else(|| {
                error("missing activation A at input 0; supply its shape and floating-point dtype")
            })?;
        self.validate_activation_geometry(activation.dtype, activation.shape)?;
        let mut shape = activation.shape.to_vec();
        *shape.last_mut().expect("validated activation rank") = self.n;
        Ok(Some(vec![shape]))
    }

    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        for (index, is_constant) in self.constant_inputs.iter_mut().enumerate() {
            *is_constant = constant_inputs.get(index).copied().unwrap_or(false);
        }
    }

    fn prepare_constant_inputs(
        &mut self,
        constants: &[Option<nxrt_ep_api::KernelConstantInput<'_>>],
        _provider: &dyn nxrt_ep_api::ExecutionProvider,
    ) -> Result<()> {
        if !self.constant_inputs[1] || !self.constant_inputs[2] {
            return Ok(());
        }
        let (Some(packed), Some(scales)) = (
            constants.get(1).and_then(Option::as_ref),
            constants.get(2).and_then(Option::as_ref),
        ) else {
            return Ok(());
        };
        if packed.bytes.is_empty() || scales.bytes.is_empty() {
            return Ok(());
        }
        // Only enroll constants certified by a live `Arc`-owned immutable
        // backing (e.g. a session's `WeightStore`). Bare borrowed slices stay
        // on the per-kernel cache path so address reuse cannot cause ABA hits.
        let (Some(packed_owner), Some(scales_owner)) = (
            packed.immutable_owner.as_ref().filter(|o| o.is_alive()),
            scales.immutable_owner.as_ref().filter(|o| o.is_alive()),
        ) else {
            return Ok(());
        };
        let zp = constants.get(3).and_then(Option::as_ref);
        if zp.is_some() && !self.constant_inputs[3] {
            return Ok(());
        }
        let zp_owner = match zp {
            Some(z) => match z.immutable_owner.as_ref().filter(|o| o.is_alive()) {
                Some(owner) => Some(owner),
                None => return Ok(()),
            },
            None => None,
        };
        let g_idx = constants.get(4).and_then(Option::as_ref);
        if g_idx.is_some() && !self.constant_inputs[4] {
            return Ok(());
        }
        let g_idx_owner = match g_idx {
            Some(g) => match g.immutable_owner.as_ref().filter(|o| o.is_alive()) {
                Some(owner) => Some(owner),
                None => return Ok(()),
            },
            None => None,
        };
        let identity = NBitsPackIdentity {
            packed_ptr: packed.bytes.as_ptr() as usize,
            packed_bytes: packed.bytes.len(),
            scales_ptr: scales.bytes.as_ptr() as usize,
            scales_bytes: scales.bytes.len(),
            scales_dtype: scales.dtype,
            zp_ptr: zp.map_or(0, |z| z.bytes.as_ptr() as usize),
            zp_bytes: zp.map_or(0, |z| z.bytes.len()),
            zp_dtype: zp.map_or(DataType::Undefined, |z| z.dtype),
            g_idx_ptr: g_idx.map_or(0, |g| g.bytes.as_ptr() as usize),
            g_idx_bytes: g_idx.map_or(0, |g| g.bytes.len()),
            g_idx_dtype: g_idx.map_or(DataType::Undefined, |g| g.dtype),
            k: self.k,
            n: self.n,
            bits: self.bits,
            block_size: self.block_size,
            accuracy_level: self.accuracy_level,
            round_affine_weights: self.round_affine_weights,
            dense_byte_limit: self.dense_weights.byte_limit(),
        };
        let entry = self.shared_pack_registry.get_or_insert(
            identity,
            packed_owner,
            scales_owner,
            zp_owner,
            g_idx_owner,
            || SharedNBitsEntry {
                caches: Arc::clone(&self.native_packs),
                dense_weights: Arc::clone(&self.dense_weights),
                packed_owner: packed_owner.clone(),
                scales_owner: scales_owner.clone(),
                zp_owner: zp_owner.cloned(),
                g_idx_owner: g_idx_owner.cloned(),
            },
        );
        self.native_packs = Arc::clone(&entry.caches);
        self.dense_weights = Arc::clone(&entry.dense_weights);
        self.shared_pack_entry = Some(entry);
        Ok(())
    }

    fn shareable_constant_state(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        let parameters = self.shareable_weight_parameters()?;
        Some(Arc::new(SharedNBitsWeightState {
            caches: self.native_packs.clone(),
            dense_weights: self.dense_weights.clone(),
            memory: self.weight_memory.clone(),
            parameters,
        }))
    }

    fn adopt_shareable_constant_state(
        &mut self,
        state: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        let Ok(shared) = Arc::downcast::<SharedNBitsWeightState>(state) else {
            return Ok(false);
        };
        if self.shareable_weight_parameters().as_ref() != Some(&shared.parameters) {
            return Ok(false);
        }
        if !self.weight_memory.shares_source_with(&shared.memory) {
            return Err(error(
                "cannot adopt derived weights from a different derived-weight grant source; construct this node's shape variants from clones of the same CpuMemoryResources",
            ));
        }
        self.native_packs = shared.caches.clone();
        self.dense_weights = shared.dense_weights.clone();
        self.shared_pack_entry = None;
        Ok(true)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        if !(3..=6).contains(&inputs.len()) || !inputs[0].present {
            return Err(error(
                "activation workspace needs 3..=6 input slots with present A (0); provide complete MatMulNBits metadata",
            ));
        }
        self.validate_activation_geometry(inputs[0].dtype, inputs[0].shape)?;
        if inputs[0].shape.contains(&0) {
            return Ok(nxrt_ep_api::WorkspacePreparation::Ready(
                WorkspaceRequirement::NONE,
            ));
        }
        Ok(nxrt_ep_api::WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _: &[TensorMetadata<'_>],
        _: &[nxrt_ep_api::OutputMetadata<'_>],
        _: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        let [output] = outputs else {
            return Err(error("float workspace needs one output; bind Y"));
        };
        let prepared = FloatingWorkspace::new(self, inputs, output)?;
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
            prepared.requirement(),
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_with_float_workspace(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.execute_with_float_workspace(inputs, outputs, workspace)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn estimated_flops(&self) -> Option<u64> {
        self.flops
    }
}

impl MatMulNBitsKernel {
    pub(super) fn validate_activation_geometry(
        &self,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<()> {
        require_float_compute_dtype("A", dtype)?;
        if shape.last() != Some(&self.k) {
            return Err(error(format!(
                "activation workspace A must have rank >= 1 and last dimension K={}, got {shape:?}; provide matching activation metadata",
                self.k
            )));
        }
        let elements = if shape.contains(&0) {
            0
        } else {
            shape.iter().try_fold(1usize, |count, &extent| count.checked_mul(extent))
                .ok_or_else(|| error(format!("activation shape {shape:?} element count overflows usize; reduce the activation dimensions")))?
        };
        std::alloc::Layout::array::<f32>(elements).map_err(|_| error(format!("activation shape {shape:?} exceeds addressable f32 conversion storage; reduce the activation dimensions")))?;
        Ok(())
    }

    pub(super) fn can_prepack_inputs(&self, inputs: &[TensorView]) -> bool {
        self.constant_inputs[1]
            && self.constant_inputs[2]
            && optional_input(inputs, 3).is_none_or(|_| self.constant_inputs[3])
            && optional_input(inputs, 4).is_none_or(|_| self.constant_inputs[4])
    }

    pub(super) fn execute_with_float_workspace(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        check_arity("MatMulNBits", inputs, outputs, 3, 6, 1)?;
        require_float_compute_dtype("A", inputs[0].dtype)?;
        require_dtype("B", inputs[1].dtype, DataType::Uint8)?;
        require_float_compute_dtype("scales", inputs[2].dtype)?;
        require_float_compute_dtype("Y", outputs[0].dtype)?;

        let a_shape = inputs[0].shape;
        let prepared = FloatingWorkspace::new(self, inputs, &outputs[0])?;
        // SAFETY: executor lends live exclusive Host backing for this dispatch.
        // Full composite binding precedes conversions and every cache read/build.
        let [
            mut activation_lane,
            mut bias_lane,
            mut output_lane,
            packed_lane,
            scales_lane,
            points_lane,
            groups_lane,
            mut decoded_lane,
        ] = unsafe {
            super::super::decoded_projection::ProjectionScratch::bind_layout(
                "MatMulNBits float workspace binding",
                prepared.layout_for_offer(workspace),
                workspace,
            )?
        };

        let mut dense_inputs = DenseInputWorkspace::new(
            &prepared.weights,
            [packed_lane, scales_lane, points_lane, groups_lane],
        );
        let k_blocks = self.k.div_ceil(self.block_size);
        let blob_size = self.block_size * self.bits / 8;
        require_flat_or_matrix_shape("scales", inputs[2].shape, self.n, k_blocks)?;

        let zero_points = optional_input(inputs, 3);
        if let Some(zp) = zero_points {
            require_dtype("zero_points", zp.dtype, DataType::Uint8)?;
            let zp_blob_size = (k_blocks * self.bits).div_ceil(8);
            require_flat_or_matrix_shape("zero_points", zp.shape, self.n, zp_blob_size)?;
        }

        let group_indices = optional_input(inputs, 4);
        if let Some(g_idx) = group_indices {
            require_dtype("g_idx", g_idx.dtype, DataType::Int32)?;
            let padded_k = k_blocks * self.block_size;
            if g_idx.shape != [self.k] && g_idx.shape != [padded_k] {
                return Err(error(format!(
                    "g_idx must have shape [{}] or [{padded_k}], got {:?}",
                    self.k, g_idx.shape
                )));
            }
        }
        require_shape("B", inputs[1].shape, &[self.n, k_blocks, blob_size])?;

        if prepared.output_elements == 0 {
            crate::trace::record_kernel_metrics(inputs, outputs, || 0);
            return Ok(());
        }
        let bias = prepared
            .bias
            .as_ref()
            .map(|source| source.read(&mut bias_lane))
            .transpose()?;

        let can_prepack = prepared.can_prepack;
        let activations = prepared.activation.read(&mut activation_lane)?;
        let m = if a_shape.contains(&0) {
            0
        } else {
            numel(&a_shape[..a_shape.len() - 1])
        };
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let mut flops = (m as u64)
                .saturating_mul(self.n as u64)
                .saturating_mul(self.k as u64)
                .saturating_mul(2);
            if bias.is_some() {
                flops = flops.saturating_add((m as u64).saturating_mul(self.n as u64));
            }
            flops
        });
        let result_len = m.checked_mul(self.n).ok_or_else(|| {
            error(format!(
                "output [{m}, {}] element count overflows usize; reduce the activation rows or N",
                self.n
            ))
        })?;
        std::alloc::Layout::array::<f32>(result_len).map_err(|_| error(format!("output [{m}, {}] exceeds addressable f32 compute storage; reduce the activation rows or N", self.n)))?;
        // Empty results create no typed output slice and invoke no packing.
        if result_len == 0 {
            return Ok(());
        }
        let direct_result = prepared.direct_output;
        let mut result_slot = if direct_result {
            let ptr = outputs[0].data_ptr_mut::<std::mem::MaybeUninit<f32>>();
            if ptr.is_null() || !ptr.is_aligned() {
                return Err(error(format!(
                    "direct Host f32 output pointer must be non-null and {}-byte aligned",
                    std::mem::align_of::<f32>()
                )));
            }
            // SAFETY: preparation proves aligned contiguous Host f32 output,
            // addressable geometry and disjointness from all live input spans.
            // Defer zero-initialization via `OutputSlot::DirectUninit` so any
            // fallible validation (e.g. `g_idx` checks or weight admission)
            // leaves caller outputs untouched.
            crate::kernels::matmul::operation::OutputSlot::DirectUninit(unsafe {
                std::slice::from_raw_parts_mut(ptr, result_len)
            })
        } else {
            crate::kernels::matmul::operation::OutputSlot::Initialized(
                output_lane.initialized_prefix(prepared.output_elements)?,
            )
        };
        // Reproduce the removed output store before a folded Add. Keep the
        // bias out of borrowed GEMV/GEMM accumulators on that path. Reuse the
        // existing FP32 staging lane, including for half and bfloat outputs.
        let finish = |result: &mut [f32], pending: Option<&[f32]>, output: &mut TensorMut| {
            if let Some(values) = pending {
                for row in result.chunks_exact_mut(self.n) {
                    for (v, b) in row.iter_mut().zip(values) {
                        let stored = match (self.post_store_bias, output.dtype) {
                            (true, DataType::Float16) => half::f16::from_f32(*v).to_f32(),
                            (true, DataType::BFloat16) => half::bf16::from_f32(*v).to_f32(),
                            _ => *v,
                        };
                        *v = stored + b;
                    }
                }
            }
            if direct_result {
                Ok(())
            } else {
                write_compute_f32(output, result)
            }
        };
        if self.round_affine_weights {
            // A standalone DequantizeLinear rounds each weight before MatMul;
            // the factored block dot cannot replace that rounding boundary.
            decoder_workspace::project(
                prepared.decoder.as_ref(),
                &mut decoded_lane,
                &mut dense_inputs,
                activations,
                &mut result_slot,
            )?;
            return finish(result_slot.initialized(), bias, &mut outputs[0]);
        }
        let dot_kernel = selected_dot_kernel();
        if let Some(BorrowedInt4 {
            packed,
            scales,
            zero_points: borrowed_zero_points,
        }) = prepared.borrowed_int4
        {
            let (bias, post) = if self.post_store_bias {
                (None, bias)
            } else {
                (bias, None)
            };
            // Gate on *symmetry* explicitly, not on "a zero_points input happens
            // to exist". Symmetric int4 (no zero_points) has the implicit
            // midpoint 8 and is mathematically simpler than the asymmetric case,
            // yet it used to fall past this zero-copy path all the way to the
            // resident f32 `weight_nk` cache (~8x the file size in RAM). It now
            // borrows the packed int4 in place like the asymmetric case, using
            // `None` zero points to mean the implicit midpoint (see #979).
            #[cfg(test)]
            if borrowed_zero_points.is_none() {
                BORROWED_INT4_SYMMETRIC_TEST_CALLS.fetch_add(1, Ordering::Relaxed);
            } else {
                BORROWED_INT4_ASYMMETRIC_TEST_CALLS.fetch_add(1, Ordering::Relaxed);
            }
            // Prefill wide enough to amortize the pack runs on the *global*
            // pool, not the decode pool, and so is dispatched before the
            // `with_decode_pool` installation below. The decode pool is
            // deliberately narrow (the flat default caps at eight workers,
            // sized for per-token latency where a wider fork/join loses); a
            // prefill GEMM is the opposite regime -- one bulk parallel region
            // per call that wants the whole machine, exactly like the f32
            // dense fallback's `sgemm_simd_packed`. Running it inside the
            // decode pool measured 2.4x slower purely from the narrower pool.
            #[cfg(target_arch = "x86_64")]
            if let Some(plan) = prepared.quant.as_ref() {
                let result = result_slot.initialized();
                plan.run(activations, bias, result, &mut decoded_lane)?;
                #[cfg(test)]
                INT4_PREFILL_GEBP_TEST_CALLS.fetch_add(1, Ordering::Relaxed);
                return finish(result, post, &mut outputs[0]);
            }
            let result = result_slot.initialized();
            // `m == 1` is what makes the deferral provable rather than hopeful.
            // Every kernel reachable from this closure at `m == 1`
            // (`borrowed_affine_int4_matmul_nblock`, `borrowed_affine_int4_matmul`)
            // parallelises solely through `parallel_output_rows_repeated`, which
            // installs the pool on demand. The one branch that drives Rayon
            // directly, `borrowed_affine_int4_matmul_prefill`, is gated on
            // `m >= 2` and so is unreachable here by construction.
            let run_borrowed_int4 = || {
                #[cfg(target_arch = "x86_64")]
                if m >= 2
                    && !matches!(dot_kernel, DotKernel::Scalar)
                    && self.block_size.is_multiple_of(32)
                {
                    borrowed_affine_int4_matmul_prefill(
                        activations,
                        packed,
                        scales,
                        borrowed_zero_points,
                        bias,
                        result,
                        m,
                        self.k,
                        self.n,
                        self.block_size,
                        dot_kernel,
                    );
                    return;
                }
                #[cfg(target_arch = "x86_64")]
                if !matches!(dot_kernel, DotKernel::Scalar) && self.block_size.is_multiple_of(32) {
                    #[cfg(all(test, target_arch = "x86_64"))]
                    BORROWED_INT4_NBLOCK_TEST_CALLS.fetch_add(1, Ordering::Relaxed);
                    borrowed_affine_int4_matmul_nblock(
                        activations,
                        packed,
                        scales,
                        borrowed_zero_points,
                        bias,
                        result,
                        m,
                        self.k,
                        self.n,
                        self.block_size,
                    );
                    return;
                }
                borrowed_affine_int4_matmul(
                    activations,
                    packed,
                    scales,
                    borrowed_zero_points,
                    bias,
                    result,
                    m,
                    self.k,
                    self.n,
                    self.block_size,
                    dot_kernel,
                );
            };
            if m == 1 {
                with_decode_pool_lazy(run_borrowed_int4)
            } else {
                with_decode_pool(run_borrowed_int4)
            }?;
            return finish(result, post, &mut outputs[0]);
        }

        if self.bits == 2 && group_indices.is_none() {
            let operand =
                self.resolve_nbits_operand(&inputs[1], &inputs[2], zero_points, can_prepack)?;
            let packed_weight = operand.view();
            let result = result_slot.initialized();
            if m == 1 {
                with_decode_pool_lazy(|| {
                    packed_nbits_gemv(
                        activations,
                        &packed_weight,
                        result,
                        self.k,
                        self.n,
                        self.bits,
                        self.block_size,
                    );
                })?;
            } else {
                packed_nbits_gemm(
                    activations,
                    &packed_weight,
                    result,
                    m,
                    self.k,
                    self.n,
                    self.bits,
                    self.block_size,
                );
            }
        } else if self.bits == 4
            && self.accuracy_level == 4
            && m == 1
            && group_indices.is_none()
            && dot_kernel.supports_int4_direct(self.block_size, zero_points.is_some())
        {
            if dot_kernel.uses_kai_sdot_direct(self.bits, self.block_size) {
                let prepared_weight = self.load_native_weight(
                    &self.native_packs.packed_kai_qsi4_weight,
                    can_prepack,
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                )?;
                let packed_weight = &*prepared_weight;
                let result = result_slot.initialized();
                with_decode_pool(|| {
                    kai_sdot_matmul_m1(
                        activations,
                        packed_weight,
                        result,
                        self.k,
                        self.n,
                        self.block_size,
                        dot_kernel,
                    );
                })?;
            } else {
                let prepared_weight = self.load_native_weight(
                    &self.native_packs.packed_int4_weight,
                    can_prepack,
                    &inputs[1],
                    &inputs[2],
                    None,
                )?;
                let packed_weight = &*prepared_weight;
                let result = result_slot.initialized();
                with_decode_pool(|| {
                    int4_matmul_m1(
                        activations,
                        packed_weight,
                        result,
                        self.k,
                        self.n,
                        self.block_size,
                        dot_kernel,
                    );
                })?;
            }
        } else if self.bits == 4
            && self.accuracy_level == 4
            && group_indices.is_none()
            && m <= INT4_NIBBLE_MAX_ROWS
            && !dot_kernel.uses_vnni_int4_direct()
            && int4_nibble::supported(self.block_size)
        {
            // No VNNI on this host, so the alternative below is
            // `prepack_int8_weight`, which expands every nibble to a whole
            // `i8`. Decode reads each weight exactly once, so that expansion
            // doubles the only stream that matters. This route consumes the
            // wire layout at 0.5 B/weight instead -- see `int4_nibble`.
            let operand =
                self.resolve_nbits_operand(&inputs[1], &inputs[2], zero_points, can_prepack)?;
            let packed_weight = operand.view();
            let result = result_slot.initialized();
            record_int4_route(Int4Route::PackedNibble);
            with_decode_pool(|| {
                int4_nibble_matmul(
                    activations,
                    &packed_weight,
                    result,
                    m,
                    self.k,
                    self.n,
                    self.block_size,
                );
            })?;
        } else if self.bits == 4 && self.accuracy_level == 4 && group_indices.is_none() {
            record_int4_route(Int4Route::ExpandedInt8);
            let prepared_weight = self.load_native_weight(
                &self.native_packs.int8_weight,
                can_prepack,
                &inputs[1],
                &inputs[2],
                zero_points,
            )?;
            let int8_weight = &*prepared_weight;
            let result = result_slot.initialized();
            if m == 1 {
                with_decode_pool(|| {
                    int8_matmul(
                        activations,
                        int8_weight,
                        result,
                        m,
                        self.k,
                        self.n,
                        self.block_size,
                        dot_kernel,
                    );
                })?;
            } else {
                #[cfg(target_arch = "x86_64")]
                {
                    if m >= amx::AMX_PREFILL_MIN_M
                        && amx::amx_block_size_supported(self.block_size)
                        && crate::isa::amx_int8()
                    {
                        amx::int8_matmul_amx(
                            activations,
                            int8_weight,
                            result,
                            m,
                            self.k,
                            self.n,
                            self.block_size,
                        );
                    } else {
                        int8_matmul(
                            activations,
                            int8_weight,
                            result,
                            m,
                            self.k,
                            self.n,
                            self.block_size,
                            dot_kernel,
                        );
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    int8_matmul(
                        activations,
                        int8_weight,
                        result,
                        m,
                        self.k,
                        self.n,
                        self.block_size,
                        dot_kernel,
                    );
                }
            }
        } else if self.bits == 8 && m == 1 && group_indices.is_none() {
            // 8-bit decode GEMV: keep the weight at one byte per element and
            // dequantize on the fly, instead of pre-expanding it to f32 (4x the
            // memory traffic) as the generic `weight_nk` path below does.
            //
            // KAI quantizes activations to int8. Only CompInt8 permits this,
            // including on ARM64 platforms where KAI is the default. The
            // fallback keeps f32 or uses int16 when reduced precision is allowed.
            let int8_compute_allowed = self.accuracy_level == 4;
            if int8_compute_allowed && dot_kernel.uses_kai_sdot_direct(self.bits, self.block_size) {
                let prepared_weight = self.load_native_weight(
                    &self.native_packs.packed_kai_qsi8_weight,
                    can_prepack,
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                )?;
                let packed_weight = &*prepared_weight;
                let result = result_slot.initialized();
                with_decode_pool(|| {
                    kai_sdot_matmul_m1(
                        activations,
                        packed_weight,
                        result,
                        self.k,
                        self.n,
                        self.block_size,
                        dot_kernel,
                    );
                })?;
            } else {
                let prepared_weight = self.load_native_weight(
                    &self.native_packs.packed_u8_weight,
                    can_prepack,
                    &inputs[1],
                    &inputs[2],
                    zero_points,
                )?;
                let weight_u8 = &*prepared_weight;
                let result = result_slot.initialized();
                let int16_activation = reduced_precision_activation_allowed(self.accuracy_level);
                with_decode_pool(|| {
                    if int16_activation {
                        // int16-activation fast path: quantize the activation to
                        // int16 per K-block and reduce against the u8 weight with a
                        // SIMD int16 dot product, replacing the widening u8->f32
                        // FMA with a denser int16 madd. This *is* a reduced-precision
                        // compute type, so it is gated on `accuracy_level` -- see
                        // `reduced_precision_activation_allowed`.
                        gemv_nk_u8_i16(
                            activations,
                            &weight_u8.values,
                            &weight_u8.scales,
                            &weight_u8.scaled_zero_points,
                            result,
                            self.k,
                            self.n,
                            self.block_size,
                        );
                    } else {
                        gemv_nk_u8(
                            activations,
                            &weight_u8.values,
                            &weight_u8.scales,
                            &weight_u8.scaled_zero_points,
                            result,
                            self.k,
                            self.n,
                            self.block_size,
                        );
                    }
                })?;
            }
        } else if m == 1 {
            match self.load_dense_weight(&mut dense_inputs, can_prepack, WeightLayout::Nk)? {
                Some(weight) => {
                    let result = result_slot.initialized();
                    with_decode_pool_lazy(|| {
                        gemv_nk(activations, weight.as_slice(), result, self.k, self.n);
                    })?
                }
                None => decoder_workspace::project(
                    prepared.decoder.as_ref(),
                    &mut decoded_lane,
                    &mut dense_inputs,
                    activations,
                    &mut result_slot,
                )?,
            }
        } else {
            // Prefill / batched (m > 1) fallback for cases not owned by the
            // 4-bit int8 path above (notably 8-bit weights, and generic
            // accuracy levels or grouped quantization). Dequantizing straight
            // into the transposed `Kn` layout the dense GEMM wants is a
            // strided-scatter transpose (each K step writes at stride N), which
            // thrashes cache and dominated prefill wall time (~95% of the
            // MatMulNBits cost, measured ~45 ms/node on Qwen3-0.6B). Instead,
            // dequantize once into the natural, contiguous `Nk` layout -- cached
            // in the same `weight_nk` slot the m==1 generic path uses, so
            // constant weights pay the dequant once -- and let a transposed-B
            // ("NT") dense GEMM consume it directly (`B_nk[n, k]^T`). The GEMM
            // then streams each weight row once and reuses it across all m
            // activation rows, the amortization a per-row GEMV lacks. Available
            // on every backend with an NT GEMM: MLAS (`trans_b`) and, on the
            // default build, the native `SimdX86` NT packer (#959, #1091).
            // Backends without one keep the previous direct-`Kn` dense path.
            // Ordering against the NT route (#1176) turns on whether NT
            // actually keeps its dequantized `Nk` weight resident. When it
            // does, NT wins outright: one dequant for the whole session, then
            // a cache-tiled NT GEMM that streams each weight row once.
            //
            // When the memory governor declined that cache (#971 -- the
            // expanded f32 footprint did not fit the budget), NT has no cache
            // to amortize into and rebuilds the entire `k * n` f32 panel on
            // *every* call. That is precisely the cost this fused GEBP exists
            // to remove, and it is worst in exactly the configuration that
            // caused the decline: memory is scarce, yet the NT route would
            // materialize ~51 MB per prefill for a 3584x3584 8-bit node. The
            // fused pack allocates only per-strip scratch, so consult it first
            // whenever NT would not keep the weight resident.
            #[cfg(target_arch = "x86_64")]
            let nt_keeps_weight_resident = self.can_retain_dense(can_prepack, &self.dense_key()?);
            #[cfg(target_arch = "x86_64")]
            let used_gebp_first = !nt_keeps_weight_resident
                && prepared.quant.is_some()
                && self.try_int8_prefill_gebp(
                    prepared.quant.as_ref(),
                    &mut decoded_lane,
                    activations,
                    result_slot.initialized(),
                )?;
            #[cfg(not(target_arch = "x86_64"))]
            let used_gebp_first = false;
            let used_fast_nt = !used_gebp_first
                && self.try_prefill_nk_nt(
                    &mut dense_inputs,
                    can_prepack,
                    activations,
                    m,
                    &mut result_slot,
                )?;
            if !used_gebp_first && !used_fast_nt {
                // 8-bit prefill: fuse the dequant into the GEBP's B pack
                // instead of materializing a `k * n` f32 weight per call.
                //
                // This is the only route left for `bits == 8, m > 1` on a
                // native (non-MLAS) build, and it is the *worst* shape of the
                // whole fallback: `dequantize_weight(Kn)` writes four bytes of
                // f32 for every one byte of weight read, into a buffer far
                // larger than any cache, at stride `n` -- and does it again on
                // every call, because nothing here caches the `Kn` layout. A
                // 3584x3584 8-bit node materializes 51 MB per prefill to
                // multiply it once. Fusing dequant into the pack reads each
                // packed byte once per call into an L1-resident panel that all
                // `m` rows reuse, which is the same fix #1117 made for 4-bit,
                // and it allocates only the per-strip scratch.
                //
                // Numerics are unchanged: same `(q - zero_point) * scale`, same
                // f32 accumulation, applied in the same depth order. It is
                // therefore not gated on `accuracy_level` -- the route it
                // replaces was full-f32 compute at every level, and so is this.
                #[cfg(target_arch = "x86_64")]
                let used_gebp = prepared.quant.is_some()
                    && self.try_int8_prefill_gebp(
                        prepared.quant.as_ref(),
                        &mut decoded_lane,
                        activations,
                        result_slot.initialized(),
                    )?;
                #[cfg(not(target_arch = "x86_64"))]
                let used_gebp = false;
                if !used_gebp {
                    // A baseline-only offer deliberately disables optional NN
                    // before a Kn materialization can spend weight quota/copies.
                    let funded_dense = prepared
                        .dense
                        .as_ref()
                        .filter(|plan| decoded_lane.fits(plan.region()));
                    let dense_weight = if let Some(plan) = funded_dense {
                        self.load_dense_weight(&mut dense_inputs, false, WeightLayout::Kn)?
                            .map(|weight| (plan, weight))
                    } else {
                        None
                    };
                    match dense_weight {
                        Some((plan, weight)) => plan.run(
                            activations,
                            weight.as_slice(),
                            result_slot.initialized(),
                            &mut decoded_lane,
                        )?,
                        None => decoder_workspace::project(
                            prepared.decoder.as_ref(),
                            &mut decoded_lane,
                            &mut dense_inputs,
                            activations,
                            &mut result_slot,
                        )?,
                    }
                }
            }
        }
        finish(result_slot.initialized(), bias, &mut outputs[0])
    }
}

impl MatMulNBitsKernel {
    pub(super) fn shareable_weight_parameters(&self) -> Option<NBitsWeightParameters> {
        // Optional dynamic metadata still prevents retention at execute's
        // can_prepack gate. No mutable operand can fill these shared slots.
        if !self.constant_inputs[1] || !self.constant_inputs[2] {
            return None;
        }
        Some(NBitsWeightParameters {
            k: self.k,
            n: self.n,
            bits: self.bits,
            block_size: self.block_size,
            accuracy_level: self.accuracy_level,
            round_affine_weights: self.round_affine_weights,
            constant_inputs: self.constant_inputs,
            dense_byte_limit: self.dense_weights.byte_limit(),
        })
    }

    /// The compact kernels consume ONNX wire bytes and f32 scales unchanged.
    /// Borrow them when no conversion or NUMA/SPMD first-touch placement is
    /// required; otherwise retain the existing prepared constant/temporary path.
    pub(super) fn resolve_nbits_operand<'a>(
        &'a self,
        packed: &TensorView<'a>,
        scales: &TensorView<'a>,
        zero_points: Option<&TensorView<'a>>,
        can_prepack: bool,
    ) -> Result<PackedNBitsOperand<'a>> {
        if numa_decode_active().is_none()
            && spmd_decode_active().is_none()
            && let Some(view) = borrow_nbits_wire(packed, scales, zero_points)
        {
            return Ok(PackedNBitsOperand::View(view));
        }
        Ok(PackedNBitsOperand::Prepared(self.load_native_weight(
            &self.native_packs.packed_nbits_weight,
            can_prepack,
            packed,
            scales,
            zero_points,
        )?))
    }

    pub(super) fn load_native_weight<T: NativePackedWeight>(
        &self,
        cache: &NativeWeightCache<T>,
        retain: bool,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<PreparedWeightRef<T>> {
        if !retain {
            return self
                .prepare_native_weight(packed, scales, zero_points)
                .map(PreparedWeightRef::Owned);
        }
        if let Some(weight) = cache.get() {
            return Ok(PreparedWeightRef::Cached(weight));
        }
        // Pressure callbacks take only the payload lock, never this fill gate.
        // Admission and construction cannot run under a payload/accounting lock.
        let _fill = self
            .native_packs
            .native_pack_fill
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(weight) = cache.get() {
            return Ok(PreparedWeightRef::Cached(weight));
        }
        let weight = Arc::new(self.prepare_native_weight(packed, scales, zero_points)?);
        cache.insert(Arc::clone(&weight));
        // Keep a reader before publishing: pressure cannot remove a new pack
        // between installation and the executing caller taking ownership.
        Ok(PreparedWeightRef::Cached(weight))
    }

    pub(super) fn prepare_native_weight<T: NativePackedWeight>(
        &self,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<PreparedWeight<T>> {
        let placed = numa_decode_active().is_some() || spmd_decode_active().is_some();
        let (bytes, peak) =
            self.native_preparation_bytes(T::LAYOUT, packed, scales, zero_points, placed)?;
        let mut grant = match self.weight_memory.try_grant(peak)? {
            WeightAdmission::Granted(grant) => grant,
            WeightAdmission::Declined(reason) => return Err(EpError::Memory(reason)),
        };
        let weight = T::build(self, packed, scales, zero_points)?;
        // Temporary input copies and first-touch sources have been destroyed.
        let owned = grant.split_off(bytes)?;
        Ok(PreparedWeight {
            weight,
            bytes,
            _grant: owned,
        })
    }

    pub(super) fn native_preparation_bytes(
        &self,
        layout: NativePackLayout,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
        placed: bool,
    ) -> Result<(usize, usize)> {
        let (raw, widen_peak) = nbits_preparation_bytes(packed, scales, zero_points, false)?;
        let valid_layout = self.block_size != 0
            && match layout {
                NativePackLayout::Wire => matches!(self.bits, 2 | 4 | 8),
                NativePackLayout::Int4 => self.bits == 4 && zero_points.is_none(),
                NativePackLayout::Int8 => self.bits == 4 && self.block_size.is_multiple_of(2),
                NativePackLayout::U8 => self.bits == 8,
                NativePackLayout::Kai => {
                    matches!(self.bits, 4 | 8) && self.block_size.is_multiple_of(4)
                }
            };
        if !valid_layout {
            return Err(error(format!(
                "native {layout:?} preparation rejects bits={}, block_size={}, zero_points={}; use supported bit/block geometry and symmetric operands for Int4",
                self.bits,
                self.block_size,
                zero_points.is_some()
            )));
        }
        let overflow = || {
            error(format!(
                "native {layout:?} preparation byte count overflows for K={}, N={}, bits={}, block_size={}; use addressable weight dimensions",
                self.k, self.n, self.bits, self.block_size
            ))
        };
        let product = |dims: &[usize]| {
            dims.iter().try_fold(1usize, |bytes, &dim| {
                bytes.checked_mul(dim).ok_or_else(overflow)
            })
        };
        let scale_bytes = product(scales.shape)?.checked_mul(4).ok_or_else(overflow)?;
        let blocks = self.k.div_ceil(self.block_size);
        let metadata = product(&[self.n, blocks])?;
        let scale_retained = scale_bytes;
        let (payload, input_copies) = match layout {
            NativePackLayout::Wire | NativePackLayout::Int4 => (raw, 0),
            NativePackLayout::Int8 => {
                let values = product(&[self.n, blocks, self.block_size])?;
                let sums = metadata.checked_mul(4).ok_or_else(overflow)?;
                (
                    values
                        .checked_add(sums)
                        .and_then(|v| v.checked_add(scale_retained))
                        .ok_or_else(overflow)?,
                    raw.checked_sub(scale_bytes).ok_or_else(overflow)?,
                )
            }
            NativePackLayout::U8 => {
                let values = product(&[self.n, self.k])?;
                let points = metadata.checked_mul(4).ok_or_else(overflow)?;
                (
                    values
                        .checked_add(points)
                        .and_then(|v| v.checked_add(scale_retained))
                        .ok_or_else(overflow)?,
                    raw.checked_sub(scale_bytes).ok_or_else(overflow)?,
                )
            }
            NativePackLayout::Kai => {
                let outputs = self
                    .n
                    .div_ceil(KAI_SDOT_OUTPUTS)
                    .checked_mul(KAI_SDOT_OUTPUTS)
                    .ok_or_else(overflow)?;
                let values = product(&[
                    outputs,
                    blocks,
                    self.block_size / 4,
                    if self.bits == 4 { 2 } else { 4 },
                ])?;
                // Tiled f32 scales, i32 RHS sums and i16 zero-point offsets.
                let meta = product(&[outputs, blocks, 10])?;
                (values.checked_add(meta).ok_or_else(overflow)?, raw)
            }
        };
        let build_peak = payload
            .checked_add(input_copies)
            .ok_or_else(overflow)?
            .max(widen_peak);
        let placement_peak = payload
            .checked_mul(if placed { 2 } else { 1 })
            .ok_or_else(overflow)?;
        Ok((payload, build_peak.max(placement_peak)))
    }

    pub(super) fn prepack_nbits_weight(
        &self,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<PackedNBitsWeight> {
        Ok(PackedNBitsWeight {
            values: to_dense_bytes(packed)?,
            scales: to_dense_compute_f32(scales)?,
            zero_points: zero_points.map(to_dense_bytes).transpose()?,
        })
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn try_int8_prefill_gebp(
        &self,
        plan: Option<&gebp_workspace::QuantWorkspace<'_>>,
        scratch: &mut super::super::decoded_projection::ProjectionScratch<'_>,
        activations: &[f32],
        result: &mut [f32],
    ) -> Result<bool> {
        let ran = gebp_workspace::try_int8(plan, scratch, activations, result)?;
        #[cfg(test)]
        if ran {
            INT8_PREFILL_GEBP_TEST_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        Ok(ran)
    }

    /// Prefill / batched (`m > 1`) fast path for the dense-dequantize fallback:
    /// dequantize the constant weight once into the natural, contiguous `Nk`
    /// (`[n, k]`) layout, cache it in the same `weight_nk` slot the `m == 1`
    /// decode path uses, and run a **transposed-B ("NT") dense GEMM** so each
    /// weight row is streamed once and reused across all `m` activation rows.
    /// Returns `Ok(true)` when it handled the GEMM, `Ok(false)` when the host
    /// GEMM backend has no NT variant or the complete expansion is declined.
    /// The caller can then try fused GEBP before the granted KN/row fallback.
    ///
    /// This replaces the strided-scatter `Kn` dequant (each K step writing at
    /// stride N) that dominated large-model time-to-first-token (#959, #1091).
    /// It is available on every backend with an NT GEMM — MLAS's cache-tiled
    /// `sgemm` with `trans_b`, and, now, the native `SimdX86` packer that reads
    /// `B_nk` row-wise into an L1-resident pack tile (the same idea, ported off
    /// MLAS), plus Apple Accelerate's transposed-B SGEMM. The resolved
    /// capability is [`super::super::matmul::NtGemm`], including its weight-reuse
    /// policy. Apple prefill uses NT only with admitted NK retention. Both layouts represent
    /// the same matrix, but f32 reduction order can differ; f64-oracle tests
    /// validate numerical error rather than inferring bit identity from layout.
    pub(super) fn try_prefill_nk_nt(
        &self,
        sources: &mut DenseInputWorkspace<'_, '_>,
        can_prepack: bool,
        activations: &[f32],
        m: usize,
        result: &mut crate::kernels::matmul::operation::OutputSlot<'_>,
    ) -> Result<bool> {
        #[cfg(all(test, any(target_os = "macos", target_os = "ios")))]
        use crate::backend::CpuBackend;

        let backend = self.backend;
        #[cfg(all(test, any(target_os = "macos", target_os = "ios")))]
        if backend == CpuBackend::Accelerate && tests::legacy_apple_kn_forced() {
            return Ok(false);
        }
        let Some(gemm) = super::super::matmul::NtGemm::resolve(backend) else {
            return Ok(false);
        };
        if gemm.requires_retained_weights()
            && !self.can_retain_dense(can_prepack, &self.dense_key()?)
        {
            return Ok(false);
        }

        let Some(weight) = self.load_dense_weight(sources, can_prepack, WeightLayout::Nk)? else {
            // Let the caller try its fused dequant-GEBP before row decoding;
            // a refused complete buffer must not hide a bounded fast path.
            return Ok(false);
        };
        let weight_nk = weight.as_slice();

        // C[m, n] = A[m, k] * B_nk[n, k]^T -- reads the Nk weight as the
        // transposed operand without materializing a Kn copy. The selected
        // backend may reduce f32 products differently from NN. Timed on
        // the same `gemv` phase the `Kn` route reports, so a profile taken
        // across the two routes compares like with like.
        gemm.run(
            activations,
            weight_nk,
            result.initialized(),
            m,
            self.k,
            self.n,
        )?;
        #[cfg(all(test, any(target_os = "macos", target_os = "ios")))]
        if backend == CpuBackend::Accelerate {
            tests::record_apple_nt_success();
        }
        Ok(true)
    }

    /// Standard-layout `B` size in bytes for this node
    /// (`[N, ceil(K / block_size), block_size * bits / 8]`), i.e. the number of
    /// packed weight bytes a prepack/dequant reads. Used only to size the
    /// one-time prepack/dequant cost under `NXRT_PROFILE=mm`.
    pub(super) fn nbits_weight_bytes(&self) -> usize {
        let k_blocks = self.k.div_ceil(self.block_size);
        let blob_size = self.block_size * self.bits / 8;
        self.n * k_blocks * blob_size
    }

    pub(super) fn prepack_int8_weight(
        &self,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<Int8Weight> {
        let packed = to_dense_bytes(packed)?;
        let scales = to_dense_compute_f32(scales)?;
        let packed_zero_points = zero_points.map(to_dense_bytes).transpose()?;
        let k_blocks = self.k.div_ceil(self.block_size);
        debug_assert_eq!(self.bits, 4);
        let blob_size = self.block_size / 2;
        let zp_row_bytes = k_blocks.div_ceil(2);
        let padded_k = k_blocks * self.block_size;
        let mut values = vec![0i8; self.n * padded_k];
        let mut block_sums = vec![0i32; self.n * k_blocks];

        for output in 0..self.n {
            for block in 0..k_blocks {
                let zero_point = packed_zero_points.as_ref().map_or(8, |points| {
                    let byte = points[output * zp_row_bytes + block / 2];
                    if block.is_multiple_of(2) {
                        byte & 0x0f
                    } else {
                        byte >> 4
                    }
                });
                let block_start = block * self.block_size;
                let valid = self.k.saturating_sub(block_start).min(self.block_size);
                let packed_start = (output * k_blocks + block) * blob_size;
                let values_start = output * padded_k + block_start;
                let mut sum = 0i32;
                for offset in 0..valid {
                    let byte = packed[packed_start + offset / 2];
                    let quantized = if offset.is_multiple_of(2) {
                        byte & 0x0f
                    } else {
                        byte >> 4
                    };
                    let value = quantized as i8 - zero_point as i8;
                    values[values_start + offset] = value;
                    sum += value as i32;
                }
                block_sums[output * k_blocks + block] = sum;
            }
        }

        Ok(Int8Weight {
            values,
            scales,
            block_sums,
        })
    }

    pub(super) fn prepack_kai_sdot_weight(
        &self,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<PackedKaiSdotWeight> {
        debug_assert!(matches!(self.bits, 4 | 8));
        debug_assert!(self.block_size.is_multiple_of(KAI_SDOT_K_GROUP));
        let packed = to_dense_bytes(packed)?;
        let scales = to_dense_compute_f32(scales)?;
        let packed_zero_points = zero_points.map(to_dense_bytes).transpose()?;
        Ok(prepack_kai_sdot_from_bytes(
            &packed,
            scales,
            packed_zero_points.as_deref(),
            self.n,
            self.k,
            self.bits,
            self.block_size,
        ))
    }

    /// Prepack an 8-bit `MatMulNBits` weight into a dense `[N, K]` `u8` buffer
    /// with per-block `scale` and pre-scaled zero point (`scale * zero_point`),
    /// for the on-the-fly-dequant decode GEMV ([`gemv_nk_u8`]).
    ///
    /// Keeps one byte per weight (vs. 4 for a fully dequantized `f32` weight),
    /// which is the memory that dominates 8-bit CPU decode.
    pub(super) fn prepack_u8_weight(
        &self,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
    ) -> Result<PackedU8Weight> {
        debug_assert_eq!(self.bits, 8);
        let packed = to_dense_bytes(packed)?;
        let scales = to_dense_compute_f32(scales)?;
        let packed_zero_points = zero_points.map(to_dense_bytes).transpose()?;
        let k_blocks = self.k.div_ceil(self.block_size);
        // 8-bit blob is one byte per weight; zero points are one byte per block.
        let blob_size = self.block_size;
        let zp_row_bytes = k_blocks;
        let mut values = vec![0u8; self.n * self.k];
        let mut scaled_zero_points = vec![0.0f32; self.n * k_blocks];
        for output in 0..self.n {
            for block in 0..k_blocks {
                let zero_point = packed_zero_points
                    .as_ref()
                    .map_or(128u8, |points| points[output * zp_row_bytes + block]);
                let scale = scales[output * k_blocks + block];
                scaled_zero_points[output * k_blocks + block] = scale * zero_point as f32;
                let block_start = block * self.block_size;
                let valid = self.k.saturating_sub(block_start).min(self.block_size);
                let packed_start = (output * k_blocks + block) * blob_size;
                let values_start = output * self.k + block_start;
                values[values_start..values_start + valid]
                    .copy_from_slice(&packed[packed_start..packed_start + valid]);
            }
        }
        Ok(PackedU8Weight {
            values,
            scales,
            scaled_zero_points,
        })
    }

    pub(super) fn can_retain_dense(&self, can_prepack: bool, key: &NBitsDenseKey) -> bool {
        can_prepack && key.bytes <= self.dense_weights.byte_limit()
    }

    pub(super) fn dense_key(&self) -> Result<NBitsDenseKey> {
        let bytes = self.k.checked_mul(self.n).and_then(|v| v.checked_mul(4))
            .ok_or_else(|| error(format!("MatMulNBits f32 weight byte count overflows for K={}, N={}; use addressable dimensions", self.k, self.n)))?;
        Ok(NBitsDenseKey { bytes })
    }

    pub(super) fn load_dense_weight(
        &self,
        sources: &mut DenseInputWorkspace<'_, '_>,
        can_prepack: bool,
        layout: WeightLayout,
    ) -> Result<Option<Arc<GrantedWeight>>> {
        let key = self.dense_key()?;
        let retain = matches!(layout, WeightLayout::Nk) && self.can_retain_dense(can_prepack, &key);
        let placement = if matches!(layout, WeightLayout::Nk) {
            DenseWeightPlacement::active()
        } else {
            DenseWeightPlacement::Local
        };
        // The resolved placement owns both the peak rule and the actual copy.
        let peak = placement.build_peak(key.bytes)?;
        let spec = if retain {
            WeightSpec::cached(&key)?
        } else {
            WeightSpec::transient(key.bytes)
        }
        .with_build_peak(peak);
        match self.dense_weights.load_group_owned(&[spec], |_| {
            let built = mm_profile::time_prepack(
                if matches!(layout, WeightLayout::Nk) {
                    "dequant-nk"
                } else {
                    "dequant-kn"
                },
                self.nbits_weight_bytes(),
                || self.dequantize_weight(sources, layout),
            )?;
            Ok(placement.place(built, self.n))
        })? {
            WeightLoad::Ready(mut loaded) => Ok(Some(loaded.weights.remove(0))),
            WeightLoad::Declined(_) => Ok(None),
        }
    }

    pub(super) fn dequantize_weight(
        &self,
        sources: &mut DenseInputWorkspace<'_, '_>,
        layout: WeightLayout,
    ) -> Result<Vec<f32>> {
        let rows = sources.rows()?;
        let elements = self.dense_key()?.bytes / 4;
        let mut output =
            super::super::decoded_projection::zeroed_f32("MatMulNBits", "dense weight", elements)?;
        match layout {
            WeightLayout::Nk => output
                .par_chunks_mut(self.k)
                .enumerate()
                .for_each(|(feature, output)| rows.decode_row(feature, output)),
            WeightLayout::Kn => {
                output
                    .par_chunks_mut(self.n)
                    .enumerate()
                    .for_each(|(depth, output)| {
                        for (feature, value) in output.iter_mut().enumerate() {
                            *value = rows.value(feature, depth);
                        }
                    })
            }
        }
        Ok(output)
    }
}
