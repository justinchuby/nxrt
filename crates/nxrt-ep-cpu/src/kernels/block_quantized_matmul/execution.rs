use super::*;

impl Kernel for BlockQuantizedMatMulKernel {
    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        self.metadata_rows(inputs)?;
        let mut shape = inputs[0].shape.to_vec();
        *shape.last_mut().expect("projection_rows requires K") = self.n;
        Ok(Some(vec![shape]))
    }

    fn shareable_constant_state(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        if !self.retains_derived_weights() {
            return None;
        }
        Some(Arc::new(SharedBlockWeightState {
            parameters: BlockStateParameters {
                k: self.k,
                n: self.n,
                format: self.format,
                arithmetic: self.arithmetic,
                epilogue: self.node_state.epilogue,
                cache_bytes: self.node_state.cache.byte_limit(),
            },
            state: Arc::clone(&self.node_state),
        }))
    }

    fn adopt_shareable_constant_state(
        &mut self,
        state: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        let Ok(shared) = Arc::downcast::<SharedBlockWeightState>(state) else {
            return Ok(false);
        };
        let parameters = BlockStateParameters {
            k: self.k,
            n: self.n,
            format: self.format,
            arithmetic: self.arithmetic,
            epilogue: self.node_state.epilogue,
            cache_bytes: self.node_state.cache.byte_limit(),
        };
        if !self.retains_derived_weights() || parameters != shared.parameters {
            return Ok(false);
        }
        if self.prepared_projection.get_mut().is_some() {
            return Err(error(
                "cannot adopt derived weight state while a projection plan or weight ticket is live; finish or discard that execution before rebinding",
            ));
        }
        if !self
            .node_state
            .cache
            .shares_source_with(&shared.state.cache)
        {
            return Err(error(
                "cannot adopt derived weights from a different derived-weight grant source; create shape variants from clones of the same CpuMemoryResources",
            ));
        }
        self.node_state = Arc::clone(&shared.state);
        Ok(true)
    }

    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.packed_b_constant = constant_inputs.get(1).copied().unwrap_or(false);
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        #[cfg(test)]
        WORKSPACE_METADATA_QUERIES.with(|queries| queries.set(queries.get() + 1));
        let rows = self.metadata_rows(inputs)?;
        if rows != 0 {
            return Ok(nxrt_ep_api::WorkspacePreparation::Deferred);
        }
        let requirement = self
            .plan_workspace(rows, 0, InputStaging::default())?
            .requirement();
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(requirement))
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        _outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        _output_metadata: &[nxrt_ep_api::OutputMetadata<'_>],
        _cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        let previous = self.prepared_projection.borrow_mut().take();
        drop(previous);
        let rows = self.metadata_rows(metadata)?;
        let packed_bytes = self.packed_lane_bytes(rows, inputs)?;
        let activation = inputs.first().filter(|v| !v.is_absent()).ok_or_else(|| error("live workspace planning needs activation A; bind its Host tensor view before admission"))?;
        let activation = ProjectionInput::new(OP, "A", activation)?;
        let bias = inputs
            .get(2)
            .filter(|v| !v.is_absent())
            .map(|v| ProjectionInput::new(OP, "bias", v))
            .transpose()?;
        let staging = InputStaging::for_sources(rows, &activation, bias.as_ref());
        let mut prepared = self.plan_workspace(rows, packed_bytes, staging)?;
        let requirement = prepared.requirement();
        // Stream Q8_0 directly with NEON (and L1-tiled multi-row sdot for
        // prefill) instead of expanding into 3.76x larger dense f32 buffers
        // that thrash the weight cache and bloat RSS.
        let direct_neon_q8 = {
            #[cfg(target_arch = "aarch64")]
            {
                rows > 0
                    && self.arithmetic == ActivationArithmetic::Float32
                    && direct_q8_bank(self.format, self.k, self.n)
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                false
            }
        };
        let dense = if rows > 0
            && !direct_neon_q8
            && self.arithmetic == ActivationArithmetic::Float32
            && requirement.capacity.minimum() > 0
        {
            // Full expansion is optional: a valid compressed minimum must not
            // become invalid merely because its f32 cache cannot be represented.
            self.k
                .checked_mul(self.n)
                .and_then(|elements| std::alloc::Layout::array::<f32>(elements).ok())
                .map(|layout| layout.size())
                .filter(|&bytes| bytes > 0 && bytes <= self.node_state.cache.byte_limit())
                .map_or(DenseAdmission::Streamed, |bytes| DenseAdmission::Required {
                    bytes,
                    ticket: None,
                })
        } else {
            DenseAdmission::Streamed
        };
        prepared.matrix = if matches!(dense, DenseAdmission::Required { .. }) {
            Some(dense_workspace::Plan::tiered(
                self.backend,
                rows,
                self.k,
                self.n,
                dense_workspace::Scheduling::Parallel,
            )?)
        } else {
            None
        };
        prepared.preferred = prepared
            .matrix
            .as_ref()
            .and_then(|matrix| {
                let mut regions = prepared.minimum.regions();
                let phase = matrix.region();
                regions[0] = std::alloc::Layout::from_size_align(
                    regions[0].size().max(phase.size()),
                    regions[0].align().max(phase.align()),
                )
                .ok()?;
                WorkspaceLayout::new(regions).ok()
            })
            .unwrap_or(prepared.minimum);
        prepared.dense = dense;
        let preparation = prepared.preparation()?;
        *self.prepared_projection.borrow_mut() = Some(prepared);
        Ok(preparation)
    }

    fn prepare_host_workspace_admission(
        &self,
        inputs: &[TensorView],
        offer: nxrt_ep_api::HostWorkspaceOffer,
        attempt: nxrt_ep_api::HostAdmissionAttempt,
    ) -> Result<nxrt_ep_api::HostAdmissionDecision> {
        use nxrt_ep_api::{HostAdmissionAttempt, HostAdmissionDecision};
        let (bytes, previous_ticket) = {
            let mut prepared = self.prepared_projection.borrow_mut();
            let prepared = prepared.as_mut().ok_or_else(|| error("Host admission has no live projection plan; prepare current inputs before admitting weights"))?;
            let DenseAdmission::Required { bytes, ticket } = &mut prepared.dense else {
                return Err(error(
                    "Host admission was requested for a streamed-only plan; use its Ready workspace preparation",
                ));
            };
            // Return the previous grant/fill permit before asking this cache
            // again. Cold tickets are owned and deliberately non-reentrant.
            (*bytes, ticket.take())
        };
        drop(previous_ticket);
        let packed = inputs.get(1).filter(|v| !v.is_absent()).ok_or_else(|| {
            error(
                "Host dense admission needs present packed_B storage; bind the packed weight view",
            )
        })?;
        let source = PackedByteSource::full(OP, packed)?;
        let key = if self.packed_b_constant {
            Some(self.node_state.identity.resolve(
                packed,
                self.format,
                self.k,
                self.n,
                0,
                None,
                || source.digest(),
            )?)
        } else {
            None
        };
        let preparation = self
            .node_state
            .cache
            .prepare_group(&[match key.as_deref() {
                Some(key) => WeightSpec::cached(key)?,
                None => WeightSpec::transient(bytes),
            }])?;
        if matches!(
            &preparation,
            WeightPreparation::Declined(
                nxrt_memory_api::MemoryError::TierExhausted { .. }
                    | nxrt_memory_api::MemoryError::CapacityUnavailable { .. }
            )
        ) && attempt == HostAdmissionAttempt::CurrentOwner
            && offer.tight_target().is_some()
        {
            return Ok(HostAdmissionDecision::RetryTightMinimum);
        }
        let mut prepared = self.prepared_projection.borrow_mut();
        let Some(PreparedProjection {
            dense: DenseAdmission::Required { ticket, .. },
            ..
        }) = prepared.as_mut()
        else {
            return Err(error(
                "projection plan changed during Host admission; keep preparation and execution exclusive for one kernel",
            ));
        };
        let funded = !matches!(preparation, WeightPreparation::Declined(_));
        *ticket = Some(preparation);
        let preferred = prepared.as_ref().expect("plan was checked above");
        if funded
            && (preferred.preferred.bytes() > preferred.minimum.bytes()
                || preferred.preferred.alignment() > preferred.minimum.alignment())
        {
            return Ok(HostAdmissionDecision::ReadyWithPreference(
                nxrt_ep_api::HostAdmissionRequirement::new(WorkspaceRequirement {
                    capacity: nxrt_ep_api::CapacityRange::exact(preferred.preferred.bytes() as u64),
                    alignment: preferred.preferred.alignment(),
                    ..preferred.requirement()
                })?,
            ));
        }
        Ok(HostAdmissionDecision::Ready)
    }

    fn discard_host_workspace_admission(&self) {
        let previous = self.prepared_projection.borrow_mut().take();
        drop(previous);
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_prepared_projection(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.execute_prepared_projection(inputs, outputs, workspace)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn require_compute_dtype(name: &str, got: DataType) -> Result<()> {
    if matches!(
        got,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        Ok(())
    } else {
        Err(error(format!(
            "{name} has unsupported dtype {got:?}; BlockQuantizedMatMul requires Float32, Float16, or BFloat16 activation storage; \
             internal arithmetic is selected explicitly. Cast \
             {name} to one of those dtypes before this operator"
        )))
    }
}

impl BlockQuantizedMatMulKernel {
    pub(super) fn retains_derived_weights(&self) -> bool {
        match self.arithmetic {
            ActivationArithmetic::Float32 => self.node_state.cache.byte_limit() > 0,
            ActivationArithmetic::Q8K | ActivationArithmetic::Q8_0 => {
                packed_projection::q8_k_rows8::bytes_for(
                    self.arithmetic,
                    self.format,
                    self.k,
                    self.n,
                )
                .is_some()
            }
        }
    }

    #[cfg(test)]
    pub(super) fn execute_admitted_with_workspace(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        use nxrt_ep_api::ExecutionProvider;
        let preparation = self
            .prepared_projection
            .borrow()
            .as_ref()
            .map(PreparedProjection::preparation)
            .transpose()?;
        let Some(preparation) = preparation else {
            return self.execute_in_context(
                inputs,
                outputs,
                nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
            );
        };
        let provider = matches!(
            preparation,
            nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(_)
        )
        .then(|| crate::CpuExecutionProvider::new().unwrap());
        let host = provider
            .as_ref()
            .and_then(|p| p.synchronous_host_workspace())
            .map(|service| service.execution_proof());
        let resolved = preparation.resolve_execution(self, inputs, host,
            nxrt_ep_api::WorkspaceTightFloor::Unresolved, |request| -> Result<_> {
                let (nxrt_ep_api::WorkspaceAdmissionRequest::Fit(_) | nxrt_ep_api::WorkspaceAdmissionRequest::Upgrade { .. }) = request else {
                    return Err(error("manual test workspace cannot retire governed backing; use a real pool fixture for tight replacement"));
                };
                Ok(workspace)
            })?;
        self.execute_in_context(
            inputs,
            outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(resolved.view(), None),
        )
    }

    pub(super) fn metadata_rows(&self, inputs: &[TensorMetadata<'_>]) -> Result<usize> {
        let Some(a) = inputs.first().filter(|a| a.present) else {
            return Err(error(
                "workspace planning needs present activation A metadata; provide the activation shape",
            ));
        };
        self.projection_rows(a.shape)
    }

    pub(super) fn packed_lane_bytes(&self, rows: usize, inputs: &[TensorView]) -> Result<usize> {
        let packed = inputs.get(1).filter(|v| !v.is_absent()).ok_or_else(|| error(
            "live workspace planning needs present packed_B storage; bind the packed weight view before admission"
        ))?;
        require_shape(
            "packed_B",
            packed.shape,
            &[
                self.n,
                self.k.div_ceil(self.format.qk()),
                self.format.block_bytes(),
            ],
        )?;
        let source = PackedByteSource::full(OP, packed)?;
        Ok(if rows == 0 { 0 } else { source.copy_bytes() })
    }

    pub(super) fn plan_workspace(
        &self,
        rows: usize,
        packed_bytes: usize,
        staging: InputStaging,
    ) -> Result<PreparedProjection> {
        let projection = PackedProjectionPlan::for_matrix(self.arithmetic, rows, self.k, self.n);
        let (minimum, result_elements) =
            self.execution_workspace_layout(rows, projection, packed_bytes, staging)?;
        Ok(PreparedProjection {
            rows,
            packed_bytes,
            staging,
            minimum,
            preferred: minimum,
            matrix: None,
            result_elements,
            projection,
            dense: DenseAdmission::Streamed,
        })
    }

    pub(super) fn execution_workspace_layout(
        &self,
        rows: usize,
        plan: PackedProjectionPlan,
        packed_bytes: usize,
        staging: InputStaging,
    ) -> Result<(WorkspaceLayout<5>, usize)> {
        let result_elements = rows.checked_mul(self.n).ok_or_else(|| error(format!(
            "final output staging element count overflows for rows={rows}, N={}; reduce batch or projection dimensions", self.n
        )))?;
        let result = std::alloc::Layout::array::<f32>(result_elements).map_err(|_| error(format!(
            "final f32 output staging for rows={rows}, N={} exceeds addressable capacity; reduce batch or projection dimensions", self.n
        )))?;
        // All regions coexist. Dense hits skip decode and packed staging,
        // but still consume current activations and bias. Complete admission
        // covers a streamed fallback without another workspace request.
        let projection = plan.maximum_layout(rows, [(self.k, self.n)])?;
        let packed = std::alloc::Layout::array::<f32>(packed_bytes.div_ceil(4)).map_err(|_| error(format!(
            "packed_B workspace of {packed_bytes} bytes exceeds addressable capacity; reduce projection dimensions"
        )))?;
        let input_layout = |elements, name| {
            std::alloc::Layout::array::<f32>(elements).map_err(|_| error(format!(
            "{name} conversion workspace for {elements} f32 values exceeds addressable capacity; reduce projection dimensions"
        )))
        };
        Ok((
            WorkspaceLayout::new([
                projection,
                result,
                packed,
                input_layout(staging.activation, "A")?,
                input_layout(staging.bias, "bias")?,
            ])?,
            result_elements,
        ))
    }

    pub(super) fn projection_rows(&self, shape: &[usize]) -> Result<usize> {
        if shape.last() != Some(&self.k) {
            return Err(error(format!(
                "A workspace shape {shape:?} must end with K={}; provide matching activation dimensions",
                self.k
            )));
        }
        let axes = &shape[..shape.len() - 1];
        if axes.contains(&0) {
            return Ok(0);
        }
        axes.iter()
            .try_fold(1usize, |rows, &extent| rows.checked_mul(extent))
            .ok_or_else(|| {
                error(format!(
                    "A workspace shape {shape:?} overflows token count; reduce batch dimensions"
                ))
            })
    }
    pub(super) fn execute_prepared_projection(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let projection_plan = self.prepared_projection.borrow_mut().take();
        check_arity(OP, inputs, outputs, 2, 3, 1)?;
        require_compute_dtype("A", inputs[0].dtype)?;
        require_dtype("packed_B", inputs[1].dtype, DataType::Uint8)?;
        require_compute_dtype("Y", outputs[0].dtype)?;
        if outputs[0].dtype != inputs[0].dtype {
            return Err(error(format!(
                "Y dtype {:?} must match A dtype {:?}",
                outputs[0].dtype, inputs[0].dtype
            )));
        }

        let a_shape = inputs[0].shape;
        if a_shape.is_empty() || a_shape[a_shape.len() - 1] != self.k {
            return Err(error(format!(
                "A must have rank >= 1 and last dimension K={}, got {:?}",
                self.k, a_shape
            )));
        }
        let y_shape = outputs[0].shape;
        if y_shape.len() != a_shape.len()
            || y_shape.last() != Some(&self.n)
            || y_shape[..y_shape.len() - 1] != a_shape[..a_shape.len() - 1]
        {
            return Err(error(format!(
                "Y must have shape with leading dimensions {:?} followed by N={}, got {y_shape:?}; match A's leading dimensions and the configured output width",
                &a_shape[..a_shape.len() - 1],
                self.n
            )));
        }

        let blocks = self.k.div_ceil(self.format.qk());
        require_shape(
            "packed_B",
            inputs[1].shape,
            &[self.n, blocks, self.format.block_bytes()],
        )?;

        let m = self.projection_rows(a_shape)?;
        nxrt_ep_api::record_kernel_variant_stage!(
            "projection",
            "block_matmul.projection",
            "format={:?}, arithmetic={}, rows={m}, K={}, N={}",
            self.format,
            self.arithmetic.name(),
            self.k,
            self.n
        );
        let prepared = projection_plan.ok_or_else(|| error(
            "execution plan is absent or consumed; call workspace_requirement_for_execution in the selected execution context before workspace admission and launch"
        ))?;
        let plan = prepared.projection;
        let bias_view = inputs.get(2).filter(|input| !input.is_absent());
        if let Some(bias) = bias_view {
            require_compute_dtype("bias", bias.dtype)?;
            if bias.dtype != inputs[0].dtype {
                return Err(error(format!(
                    "bias dtype {:?} must match A dtype {:?}",
                    bias.dtype, inputs[0].dtype
                )));
            }
            require_shape("bias", bias.shape, &[self.n])?;
        }
        let source = PackedByteSource::full(OP, &inputs[1])?;
        let packed_bytes = if m == 0 { 0 } else { source.copy_bytes() };
        let activation_source = ProjectionInput::new(OP, "A", &inputs[0])?;
        let bias_source = bias_view
            .map(|v| ProjectionInput::new(OP, "bias", v))
            .transpose()?;
        let staging = InputStaging::for_sources(m, &activation_source, bias_source.as_ref());
        if prepared.rows != m
            || prepared.packed_bytes != packed_bytes
            || prepared.staging != staging
        {
            return Err(error(
                "prepared rows or input staging changed; prepare and admit the current A/packed_B/bias geometry before execution",
            ));
        }
        let layout = prepared.layout(workspace);
        let result_elements = prepared.result_elements;
        // SAFETY: the executor exclusively lends live Host storage for this
        // dispatch. Complete binding proves capacity, alignment and disjoint
        // regions before materializing any activation, bias or packed payload.
        let [
            mut scratch,
            mut output_staging,
            mut packed_lane,
            mut activation_lane,
            mut bias_lane,
        ] = unsafe {
            ProjectionScratch::bind_layout(
                "BlockQuantizedMatMul execution workspace binding",
                layout,
                workspace,
            )
        }?;
        if m == 0 {
            return write_dense_f32_narrow(OP, &mut outputs[0], &[]);
        }
        let bias = bias_source
            .as_ref()
            .map(|source| source.read(&mut bias_lane))
            .transpose()?;
        let activations = activation_source.read(&mut activation_lane)?;
        let dense = match prepared.dense {
            DenseAdmission::Streamed => None,
            DenseAdmission::Required { bytes, ticket } => {
                let preparation = ticket.ok_or_else(|| error(
                    "dense Host weight ticket is absent; resolve workspace preparation with synchronous Host support and hold its cleanup guard through execution"))?;
                match preparation.build_slices(|_, output| {
                    BLOCK_QUANT_MATMUL_DENSE_EXPANSIONS.fetch_add(1, Ordering::Relaxed);
                    let packed = source.read(&mut packed_lane)?;
                    decode_dense_weight_into(
                        self.format,
                        self.k,
                        self.n,
                        packed,
                        output,
                        DenseWeightLayout::Kn,
                    )
                })? {
                    WeightLoad::Ready(mut loaded) => {
                        if loaded.statuses[0] == WeightCacheStatus::Hit {
                            BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        Some((
                            loaded.weights.remove(0),
                            bytes,
                            self.node_state.cache.byte_limit(),
                        ))
                    }
                    WeightLoad::Declined(reason) => {
                        nxrt_ep_api::record_kernel_variant!(
                            "block_matmul.streamed_rows",
                            "Host derived-weight grant declined: {reason}"
                        );
                        None
                    }
                }
            }
        };
        let Some((dense, dense_bytes, cache_budget)) = dense else {
            let packed = source.read(&mut packed_lane)?;
            #[cfg(target_arch = "aarch64")]
            if self.arithmetic == ActivationArithmetic::Float32
                && uses_q8_0_f32_neon(self.format, self.k)
            {
                let mut input_ranges = [0..0, 0..0, 0..0];
                let mut range_count = 0usize;
                let mut push_range = |ptr: *const u8, bytes: usize| {
                    let start = ptr as usize;
                    input_ranges[range_count] = start..start.saturating_add(bytes);
                    range_count += 1;
                };
                push_range(packed.as_ptr(), packed.len());
                push_range(
                    activations.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(activations),
                );
                if let Some(b) = bias {
                    push_range(b.as_ptr().cast::<u8>(), std::mem::size_of_val(b));
                }
                if result_elements > 0
                    && crate::dtype::output_direct_write_eligible(
                        &outputs[0],
                        result_elements,
                        &input_ranges[..range_count],
                    )
                {
                    // SAFETY: `output_direct_write_eligible` proved `outputs[0]` is a
                    // live contiguous Host f32 buffer of `result_elements` disjoint
                    // from `packed`, `activations`, and `bias`.
                    let direct = unsafe {
                        std::slice::from_raw_parts_mut(
                            outputs[0].data_ptr_mut::<f32>(),
                            result_elements,
                        )
                    };
                    unsafe {
                        project_q8_0_f32_neon(packed, activations, m, self.k, self.n, bias, direct);
                    }
                    #[cfg(test)]
                    output_workspace_tests::record_q8_0_neon_return();
                    self.node_state.epilogue.apply_in_place(direct);
                    return Ok(());
                }
                let result = output_staging.initialized_prefix(result_elements)?;
                // SAFETY: runtime NEON feature check passed; dimensions and
                // packed/activation/output slice lengths were validated above.
                unsafe {
                    project_q8_0_f32_neon(packed, activations, m, self.k, self.n, bias, result);
                }
                #[cfg(test)]
                output_workspace_tests::record_q8_0_neon_return();
                self.node_state.epilogue.apply_in_place(result);
                return write_dense_f32_narrow(OP, &mut outputs[0], result);
            }
            let read_ranges = [
                crate::dtype::slice_byte_range(activations),
                crate::dtype::slice_byte_range(packed),
                bias.map_or(0..0, crate::dtype::slice_byte_range),
            ];
            let can_direct_write = matches!(
                self.arithmetic,
                ActivationArithmetic::Float32 | ActivationArithmetic::Q8K
            ) && result_elements > 0
                && crate::dtype::output_direct_write_eligible(
                    &outputs[0],
                    result_elements,
                    &read_ranges,
                );
            if let Some(rows8) = self.rows8_weight(&inputs[1], &source, packed)? {
                if can_direct_write {
                    // SAFETY: `output_direct_write_eligible` proved `outputs[0]` is a
                    // host-accessible, aligned, contiguous Float32 buffer of `result_elements`
                    // elements disjoint from `activations`, `packed`, and `bias`.
                    let direct_out = unsafe {
                        std::slice::from_raw_parts_mut(
                            outputs[0].data_ptr_mut::<f32>(),
                            result_elements,
                        )
                    };
                    packed_projection::q8_k_rows8::project_for(
                        self.arithmetic,
                        self.format,
                        packed,
                        rows8.as_slice(),
                        activations,
                        m,
                        self.k,
                        self.n,
                        bias,
                        &mut scratch,
                        direct_out,
                    )?;
                    self.node_state.epilogue.apply_in_place(direct_out);
                    return Ok(());
                }
                let result = output_staging.initialized_prefix(result_elements)?;
                packed_projection::q8_k_rows8::project_for(
                    self.arithmetic,
                    self.format,
                    packed,
                    rows8.as_slice(),
                    activations,
                    m,
                    self.k,
                    self.n,
                    bias,
                    &mut scratch,
                    result,
                )?;
                self.node_state.epilogue.apply_in_place(result);
                return write_dense_f32_narrow(OP, &mut outputs[0], result);
            }
            if can_direct_write {
                // SAFETY: `output_direct_write_eligible` proved `outputs[0]` is a
                // host-accessible, aligned, contiguous Float32 buffer of `result_elements`
                // elements disjoint from `activations`, `packed`, and `bias`.
                let direct_out = unsafe {
                    std::slice::from_raw_parts_mut(
                        outputs[0].data_ptr_mut::<f32>(),
                        result_elements,
                    )
                };
                plan.project(
                    self.format,
                    packed,
                    activations,
                    m,
                    self.k,
                    self.n,
                    bias,
                    &mut scratch,
                    direct_out,
                )?;
                self.node_state.epilogue.apply_in_place(direct_out);
                return Ok(());
            }
            let result = output_staging.initialized_prefix(result_elements)?;
            plan.project(
                self.format,
                packed,
                activations,
                m,
                self.k,
                self.n,
                bias,
                &mut scratch,
                result,
            )?;
            self.node_state.epilogue.apply_in_place(result);
            return write_dense_f32_narrow(OP, &mut outputs[0], result);
        };
        nxrt_ep_api::record_kernel_variant!(
            "block_matmul.dense_resident_set",
            "dense projection uses {dense_bytes} derived bytes; cache budget is {cache_budget} bytes"
        );
        let weight_kn = dense.as_slice();

        let result = output_staging.initialized_prefix(result_elements)?;
        #[cfg(test)]
        BLOCK_QUANTIZED_MATMUL_DENSE_F32_TEST_HITS
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        prepared.matrix.as_ref().ok_or_else(||error("admitted dense weights have no prepared matrix operation; prepare the complete projection before execution"))?
            .run_available(activations,weight_kn,result,&mut scratch)?;
        if let Some(bias) = bias {
            for row in result.chunks_exact_mut(self.n) {
                for (value, bias) in row.iter_mut().zip(bias) {
                    *value += bias;
                }
            }
        }
        self.node_state.epilogue.apply_in_place(result);
        write_dense_f32_narrow(OP, &mut outputs[0], result)
    }

    /// The governed persistent rows8 repack for an explicit integer
    /// (`q8_k` / `q8_0`) projection with a constant weight, built once per
    /// weight identity.
    pub(super) fn rows8_weight(
        &self,
        view: &TensorView,
        source: &PackedByteSource,
        packed: &[u8],
    ) -> Result<Option<Arc<super::super::weight_cache::GrantedWeight<Vec<u8>>>>> {
        if !self.packed_b_constant {
            return Ok(None);
        }
        let Some(bytes) =
            packed_projection::q8_k_rows8::bytes_for(self.arithmetic, self.format, self.k, self.n)
        else {
            return Ok(None);
        };
        let key = Rows8Key {
            source: self.node_state.identity.resolve(
                view,
                self.format,
                self.k,
                self.n,
                0,
                None,
                || source.digest(),
            )?,
            bytes,
        };
        load_rows8(
            &self.node_state.rows8,
            &key,
            self.arithmetic,
            self.format,
            packed,
            self.k,
            self.n,
        )
    }

    #[cfg(test)]
    pub(super) fn dequantize_weight_kn(&self, packed: &TensorView) -> Result<Vec<f32>> {
        let packed = PackedByteSource::full(OP, packed)?.owned()?;
        BLOCK_QUANT_MATMUL_DENSE_EXPANSIONS.fetch_add(1, Ordering::Relaxed);
        dequantize_weight_kn(self.format, self.k, self.n, &packed)
    }
}
