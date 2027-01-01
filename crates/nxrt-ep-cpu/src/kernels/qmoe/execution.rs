use super::*;

impl QMoEKernel {
    pub(super) fn new(node: &Node, host_cache: WeightOffloadHostCache) -> Result<Self> {
        let (attributes, bits, block_size) = quantized_moe_attributes(node)?;
        Ok(Self {
            layer_id: node.id().0,
            attributes,
            bits,
            block_size,
            weight_offload: WeightOffloadMode::from_env(),
            host_cache,
            prefetch_experts: weight_offload_prefetch_default(),
            prepared_projection: std::cell::Cell::new(None),
        })
    }

    pub(super) fn dimensions(&self, input: &[usize], fc2: &[usize]) -> Result<Dimensions> {
        if !matches!(input.len(), 2 | 3) {
            return Err(error(format!(
                "input must be 2-D [rows, hidden] or 3-D [batch, sequence, hidden], got {input:?}"
            )));
        }
        let hidden = input[input.len() - 1];
        let rows = checked_product(&input[..input.len() - 1], "flattened input row count")?;
        checked_tensor_layout("input 0", input, DataType::Float32)?;
        if !hidden.is_multiple_of(self.block_size) {
            return Err(error(format!(
                "hidden_size {hidden} must be divisible by block_size {}",
                self.block_size
            )));
        }
        require_rank("fc2_experts_weights", fc2, 3)?;
        if fc2[1] != hidden {
            return Err(error(format!(
                "fc2_experts_weights hidden axis {} must equal input hidden_size {hidden}; correct the packed expert shape",
                fc2[1]
            )));
        }
        let inter = fc2[2]
            .checked_mul(8 / self.bits)
            .ok_or_else(|| error("fc2 inter_size overflow"))?;
        if inter == 0 || !inter.is_multiple_of(self.block_size) {
            return Err(error(format!(
                "inferred inter_size {inter} must be non-zero and divisible by block_size {}",
                self.block_size
            )));
        }
        Ok(Dimensions {
            experts: fc2[0],
            rows,
            hidden,
            inter,
            fc1_size: self.attributes.checked_fc1_size(inter, "QMoE")?,
        })
    }

    /// Preserve original-source eligibility and route/cache bookkeeping even
    /// when an empty invocation needs no payload reads.
    pub(super) fn begin_route_operation<'a>(
        &'a self,
        fc1: &QuantizedExpertMetadata,
        fc2: &QuantizedExpertMetadata,
        fc3: Option<&QuantizedExpertMetadata>,
        routes: &ExpertGroupCounts<'_>,
    ) -> Result<Option<HostCacheOperation<'a>>> {
        if !self.weight_offload.enabled
            || !fc1.pageable
            || !fc2.pageable
            || fc3.is_some_and(|weights| !weights.pageable)
        {
            return Ok(None);
        }
        let mut regions = Vec::new();
        regions.extend_from_slice(&fc1.mapped_regions);
        regions.extend_from_slice(&fc2.mapped_regions);
        if let Some(weights) = fc3 {
            regions.extend_from_slice(&weights.mapped_regions);
        }
        metrics().record_mapped_regions(&regions).map_err(error)?;
        metrics().record_routes(self.layer_id, routes);
        self.host_cache
            .begin_operation(
                ExpertCacheKey::new(self.layer_id, 0, self.bits, self.block_size, fc1, fc2, fc3),
                fc1.experts,
                QuantizedExpertMetadata::expanded_bytes(fc1, fc2, fc3)?,
            )
            .map(Some)
    }

    /// Serial experts reuse one pair of FC banks. Contributions retain route
    /// slots until the dead input bank becomes the final accumulator.
    pub(super) fn execution_workspace_layout(
        &self,
        dims: &Dimensions,
        has_fc3: bool,
        plan: DecodedProjectionPlan,
        has_router_weights: bool,
        snapshots: [std::alloc::Layout; input_workspace::COUNT],
    ) -> Result<WorkspaceLayout<20>> {
        if dims.rows == 0 {
            return WorkspaceLayout::new([std::alloc::Layout::new::<()>(); 20]);
        }
        let [a, b] = MoeWorkspace::bank_layouts(
            dims.rows,
            dims.hidden,
            dims.inter,
            &self.attributes,
            has_fc3,
        )?;
        let elements = checked_product(
            &[dims.rows, self.attributes.k, dims.hidden],
            "routed contribution element count",
        )?;
        let contributions = std::alloc::Layout::array::<f32>(elements).map_err(|_| {
            error("routed contribution bytes exceed addressable workspace; reduce batch, top-k or hidden width")
        })?;
        let decoder = plan.maximum_layout(
            dims.rows,
            [(dims.hidden, dims.fc1_size), (dims.inter, dims.hidden)]
                .into_iter()
                .chain(
                    self.attributes
                        .uses_separate_gate(has_fc3)
                        .then_some((dims.hidden, dims.inter)),
                ),
        )?;
        let routing = if dims.rows == 0 {
            std::alloc::Layout::new::<()>()
        } else {
            RoutingArena::layout(
                dims.rows,
                dims.experts,
                self.attributes.k,
                has_router_weights,
            )?
        };
        let mut regions = [std::alloc::Layout::new::<()>(); 20];
        regions[..5].copy_from_slice(&[a, b, contributions, decoder, routing]);
        regions[5..].copy_from_slice(&snapshots);
        WorkspaceLayout::new(regions)
    }
}

impl QMoEKernel {
    // Descriptor-independent compute/routing prefix. A nonempty operation
    // still needs live layout refinement for its source snapshot regions.
    pub(super) fn workspace_prefix_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        plan: DecodedProjectionPlan,
    ) -> Result<WorkspaceRequirement> {
        #[cfg(test)]
        WORKSPACE_METADATA_QUERIES.with(|queries| queries.set(queries.get() + 1));
        let input = inputs
            .first()
            .filter(|input| input.present)
            .ok_or_else(|| {
                error("required input 0 ('input') is absent during workspace preparation")
            })?;
        if input.dtype != DataType::Float32 {
            return Err(error(format!(
                "input requires Float32, got {:?}",
                input.dtype
            )));
        }
        let fc2 = inputs.get(5).filter(|input| input.present).ok_or_else(|| {
            error("required input 5 ('fc2_experts_weights') is absent during workspace preparation; provide packed FC2 metadata")
        })?;
        if fc2.dtype != DataType::Uint8 {
            return Err(error(format!(
                "fc2_experts_weights requires Uint8, got {:?}",
                fc2.dtype
            )));
        }
        let dims = self.dimensions(input.shape, fc2.shape)?;
        let layout = self.execution_workspace_layout(
            &dims,
            inputs.get(8).is_some_and(|v| v.present),
            plan,
            inputs.get(14).is_some_and(|v| v.present),
            [std::alloc::Layout::new::<()>(); input_workspace::COUNT],
        )?;
        Ok(WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(layout.bytes() as u64),
            alignment: layout.alignment(),
            ..WorkspaceRequirement::NONE
        })
    }
}

impl Kernel for QMoEKernel {
    fn routed_program(&self) -> Option<&dyn nxrt_ep_api::routed_execution::RoutedProgram> {
        Some(self)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        let plan = DecodedProjectionPlan::for_current_pool(std::num::NonZeroUsize::new(1).unwrap());
        let requirement = self.workspace_prefix_requirement(inputs, plan)?;
        Ok(if requirement.capacity.minimum() == 0 {
            nxrt_ep_api::WorkspacePreparation::Ready(requirement)
        } else {
            nxrt_ep_api::WorkspacePreparation::Deferred
        })
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        _outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        _output_metadata: &[nxrt_ep_api::OutputMetadata<'_>],
        cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        // Exclusive kernel ownership spans refinement, admission and launch.
        // Failed preparation must not leave a previously selected plan usable.
        self.prepared_projection.set(None);
        let plan = DecodedProjectionPlan::for_current_pool(std::num::NonZeroUsize::new(1).unwrap());
        if cached.is_none() {
            self.workspace_prefix_requirement(metadata, plan)?;
        }
        InputSnapshots::check_metadata(inputs, metadata)?;
        let sources = InputSnapshots::new(inputs)?;
        let dims = self.dimensions(metadata[0].shape, metadata[5].shape)?;
        let layout = self.execution_workspace_layout(
            &dims,
            metadata.get(8).is_some_and(|v| v.present),
            plan,
            metadata.get(14).is_some_and(|v| v.present),
            sources.layouts(dims.rows == 0)?,
        )?;
        let requirement = WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(layout.bytes() as u64),
            alignment: layout.alignment(),
            ..WorkspaceRequirement::NONE
        };
        self.prepared_projection.set(Some(plan));
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
            requirement,
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run_with_driver(
            inputs,
            outputs,
            workspace,
            &mut nxrt_ep_api::routed_execution::ProviderLocalRoutedDriver,
        )
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl nxrt_ep_api::routed_execution::RoutedProgram for QMoEKernel {
    fn execute_routed(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
        driver: &mut dyn nxrt_ep_api::routed_execution::RoutedDriver,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run_with_driver(inputs, outputs, workspace, driver)
    }
}

impl QMoEKernel {
    pub(super) fn run_with_driver(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        driver: &mut dyn nxrt_ep_api::routed_execution::RoutedDriver,
    ) -> Result<()> {
        let projection_plan = self.prepared_projection.take();
        check_arity("QMoE", inputs, outputs, 7, 21, 1)?;
        for (index, name) in [
            (0, "input"),
            (1, "router_probs"),
            (2, "fc1_experts_weights"),
            (3, "fc1_scales"),
            (5, "fc2_experts_weights"),
            (6, "fc2_scales"),
        ] {
            if inputs[index].is_absent() {
                return Err(error(format!(
                    "required input {index} ('{name}') is absent"
                )));
            }
        }
        require_dtype("input", &inputs[0], DataType::Float32)?;
        require_dtype("router_probs", &inputs[1], DataType::Float32)?;
        require_dtype("fc1_experts_weights", &inputs[2], DataType::Uint8)?;
        require_dtype("fc1_scales", &inputs[3], DataType::Float32)?;
        require_dtype("fc2_experts_weights", &inputs[5], DataType::Uint8)?;
        require_dtype("fc2_scales", &inputs[6], DataType::Float32)?;
        if outputs[0].dtype != DataType::Float32 {
            return Err(error(format!(
                "output requires Float32, got {:?}",
                outputs[0].dtype
            )));
        }
        for (index, name) in [
            (4, "fc1_experts_bias"),
            (7, "fc2_experts_bias"),
            (9, "fc3_scales"),
            (10, "fc3_experts_bias"),
            (14, "router_weights"),
        ] {
            if let Some(input) = optional_input(inputs, index) {
                require_dtype(name, input, DataType::Float32)?;
            }
        }
        for (index, name) in [
            (8, "fc3_experts_weights"),
            (11, "fc1_zero_points"),
            (12, "fc2_zero_points"),
            (13, "fc3_zero_points"),
        ] {
            if let Some(input) = optional_input(inputs, index) {
                require_dtype(name, input, DataType::Uint8)?;
            }
        }
        if let Some((index, _)) = inputs
            .iter()
            .enumerate()
            .skip(15)
            .find(|(_, input)| !input.is_absent())
        {
            return Err(error(format!(
                "input {index} is only used by FP4/FP8 QMoE modes, which are unsupported by this integer kernel"
            )));
        }

        let x_shape = inputs[0].shape;
        if !matches!(x_shape.len(), 2 | 3) {
            return Err(error(format!(
                "input must be 2-D [rows, hidden] or 3-D [batch, sequence, hidden], got {x_shape:?}"
            )));
        }
        if outputs[0].shape != x_shape {
            return Err(error(format!(
                "output shape {:?} must equal input shape {x_shape:?}",
                outputs[0].shape
            )));
        }
        let dims = self.dimensions(x_shape, inputs[5].shape)?;
        let Dimensions {
            rows,
            hidden,
            inter,
            fc1_size,
            ..
        } = dims;
        for (index, input) in inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| !input.is_absent())
        {
            checked_tensor_layout(&format!("input {index}"), input.shape, input.dtype)?;
        }
        let output_elements = checked_tensor_layout("output", outputs[0].shape, outputs[0].dtype)?;
        require_rank("router_probs", inputs[1].shape, 2)?;
        if inputs[1].shape[0] != rows {
            return Err(error(format!(
                "router_probs rows {} must equal flattened input rows {rows}",
                inputs[1].shape[0]
            )));
        }
        let experts = inputs[1].shape[1];
        if self.attributes.k > experts {
            return Err(error(format!(
                "requires 0 < k <= num_experts, got k={} and num_experts={experts}",
                self.attributes.k
            )));
        }
        if inputs[5].shape[0] != experts {
            return Err(error(format!(
                "fc2_experts_weights must start with [experts={experts}, hidden={hidden}], got {:?}",
                inputs[5].shape
            )));
        }

        let fc1 = QuantizedExpertMetadata::new(
            "fc1",
            &inputs[2],
            &inputs[3],
            optional_input(inputs, 11),
            experts,
            fc1_size,
            hidden,
            self.bits,
            self.block_size,
            self.weight_offload.enabled,
        )?;
        let fc2 = QuantizedExpertMetadata::new(
            "fc2",
            &inputs[5],
            &inputs[6],
            optional_input(inputs, 12),
            experts,
            hidden,
            inter,
            self.bits,
            self.block_size,
            self.weight_offload.enabled,
        )?;

        validate_bias("fc1_experts_bias", inputs, 4, experts, fc1_size)?;
        validate_bias("fc2_experts_bias", inputs, 7, experts, hidden)?;

        let has_fc3 = optional_input(inputs, 8).is_some();
        let uses_separate_gate = self.attributes.uses_separate_gate(has_fc3);
        let fc3 = if uses_separate_gate {
            let weights = optional_input(inputs, 8)
                .ok_or_else(|| error("unfused swiglu requires input 8 fc3_experts_weights"))?;
            let scales = optional_input(inputs, 9)
                .ok_or_else(|| error("fc3_experts_weights requires input 9 fc3_scales"))?;
            validate_bias("fc3_experts_bias", inputs, 10, experts, inter)?;
            Some(QuantizedExpertMetadata::new(
                "fc3",
                weights,
                scales,
                optional_input(inputs, 13),
                experts,
                inter,
                hidden,
                self.bits,
                self.block_size,
                self.weight_offload.enabled,
            )?)
        } else {
            for (index, name) in [
                (8, "fc3_experts_weights"),
                (9, "fc3_scales"),
                (10, "fc3_experts_bias"),
                (13, "fc3_zero_points"),
            ] {
                if optional_input(inputs, index).is_some() {
                    return Err(error(format!(
                        "{name} is only valid for unfused swiglu or silu gated-GLU"
                    )));
                }
            }
            None
        };

        if let Some(router_weights) = optional_input(inputs, 14) {
            require_exact_shape("router_weights", router_weights.shape, &[rows, experts])?;
        }

        let has_router_weights = optional_input(inputs, 14).is_some();
        let expected_output_elements = checked_product(&[rows, hidden], "output element count")?;
        if output_elements != expected_output_elements {
            return Err(error(format!(
                "output has {output_elements} elements, expected {expected_output_elements}"
            )));
        }
        // SAFETY: the executor lends Host-accessible scratch exclusively for
        // this dispatch. Only the main compute thread borrows it; the prefetch
        // worker owns weights independently and never receives this lane.
        let projection_plan = projection_plan.ok_or_else(|| error(
            "QMoE expert workspace execution plan is absent or consumed; refine workspace_requirement_for_execution in the selected execution context before admission and launch"
        ))?;
        let sources = InputSnapshots::new(inputs)?;
        let empty = dims.rows == 0;
        // SAFETY: one exclusive Host operation loan covers compute and every
        // independently live source snapshot, including worker-visible banks.
        let [
            bank_a,
            bank_b,
            mut contribution_scratch,
            decoder,
            mut routing_lane,
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
        ] = unsafe {
            ProjectionScratch::bind_layout(
                "QMoE expert workspace",
                self.execution_workspace_layout(
                    &dims,
                    has_fc3,
                    projection_plan,
                    has_router_weights,
                    sources.layouts(empty)?,
                )?,
                workspace,
            )?
        };
        if empty {
            let routes = ExpertRoutes::empty(self.attributes.k)?;
            return nxrt_ep_api::routed_execution::dispatch_routed(
                &routes,
                &mut |_| {
                    drop(self.begin_route_operation(&fc1, &fc2, fc3.as_ref(), routes.counts())?);
                    write_dense_f32(&mut outputs[0], &[])
                },
                driver,
            );
        }
        let mut snapshot_lanes = [
            s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14,
        ];
        let values = sources.read(&mut snapshot_lanes)?;
        let x = values.floats(0)?;
        let router = values.floats(1)?;
        let fc1_bias = values.optional_floats(4)?;
        let fc2_bias = values.optional_floats(7)?;
        let fc3_bias = values.optional_floats(10)?;
        let aggregation = values.optional_floats(14)?;
        let fc1 = fc1.bind(values.bank(input_workspace::Bank::First)?);
        let fc2 = fc2.bind(values.bank(input_workspace::Bank::Second)?);
        let fc3 = fc3
            .as_ref()
            .map(|metadata| {
                values
                    .bank(input_workspace::Bank::Third)
                    .map(|values| metadata.bind(values))
            })
            .transpose()?;
        let mut expert_workspace = QMoEWorkspace {
            experts: MoeWorkspace {
                input: bank_a,
                projection: bank_b,
            },
            decoder,
            plan: projection_plan,
        };
        let tasks = if rows == 0 {
            ExpertRoutes::empty(self.attributes.k)?
        } else {
            RoutingArena::bind(
                rows,
                experts,
                self.attributes.k,
                aggregation.is_some(),
                &mut routing_lane,
            )?
            .build(
                router,
                aggregation,
                self.attributes.normalize_routing_weights,
            )?
        };
        let route_slots = tasks.route_count();
        for row in 0..rows {
            // Investigation probe (default-OFF): mirror of the CUDA route dump so
            // a CPU-vs-CUDA run can be diffed for benign borderline-argmax
            // reassociation vs a real router top-k divergence.
            if std::env::var_os("NXRT_QMOE_ROUTE_DUMP").is_some() {
                static CALL: AtomicU64 = AtomicU64::new(0);
                let call = CALL.fetch_add(1, Ordering::Relaxed);
                let row_logits = &router[checked_range(row, experts, "router row")?];
                let order: Vec<usize> = tasks.row_selections(row)?.map(|(e, _)| e).collect();
                let mut sorted = order.clone();
                sorted.sort_unstable();
                let selected_set: std::collections::HashSet<usize> =
                    order.iter().copied().collect();
                let min_selected = order
                    .iter()
                    .map(|&e| row_logits[e])
                    .fold(f32::INFINITY, f32::min);
                let max_rejected = (0..experts)
                    .filter(|e| !selected_set.contains(e))
                    .map(|e| row_logits[e])
                    .fold(f32::NEG_INFINITY, f32::max);
                let margin = min_selected - max_rejected;
                eprintln!(
                    "QMOE_ROUTE_CPU call={call} row={row} order={order:?} set={sorted:?} \
                     min_sel_logit={min_selected:.8e} max_rej_logit={max_rejected:.8e} \
                     margin={margin:.8e}"
                );
            }
        }
        let contribution_elements =
            checked_product(&[route_slots, hidden], "routed contribution element count")?;
        checked_byte_count(
            contribution_elements,
            std::mem::size_of::<f32>(),
            "routed contribution byte count",
        )?;
        let contributions = contribution_scratch.zeroed_prefix(contribution_elements)?;
        let body = ExpertBody {
            input: x,
            fc1: &fc1,
            fc2: &fc2,
            fc3: fc3.as_ref(),
            fc1_bias,
            fc2_bias,
            fc3_bias,
            fc1_size,
            hidden,
            inter,
            attributes: &self.attributes,
        };
        let mut compute = |group: ExpertGroup<'_>,
                           weights: ExpertExecutionView<'_>,
                           contributions: &mut [f32]|
         -> Result<()> {
            body.run(group, weights, &mut expert_workspace)?
                .write_weighted(contributions)
        };

        let mut execute =
            |schedule: nxrt_ep_api::routed_experts::ExpertSchedule<'_>| -> Result<()> {
                if let Some(cache_operation) = self.begin_route_operation(
                    fc1.metadata,
                    fc2.metadata,
                    fc3.as_ref().map(|weights| weights.metadata),
                    tasks.counts(),
                )? {
                    for subset in schedule.subsets() {
                        if subset.is_empty() {
                            continue;
                        }
                        // Every bank with an active operation or retained entry participates
                        // in the capacity proof. The operation freezes that registry until
                        // its worker finishes, so another layer cannot invalidate the proof
                        // by registering and admitting a previously unseen bank midway.
                        let prefetch_memory = if self.prefetch_experts && subset.counts().len() > 1
                        {
                            cache_operation.prefetch_memory(subset.counts())?
                        } else {
                            None
                        };
                        if let Some(prefetch_memory) = prefetch_memory {
                            // Single-ahead prefetch pipeline: a dedicated worker leases
                            // (and, on a miss, dequantizes) expert `n+1` while the main
                            // thread computes expert `n`, overlapping the host-side
                            // transfer with compute. Leases are still issued strictly in
                            // ascending expert order within this subset (one request in
                            // flight). All retains its original cache admission and
                            // access-counter order; explicit partition order may change
                            // the order across subsets.
                            // Concurrent payload-residency peaks may reflect the overlap.
                            run_prefetched_expert_groups(
                                subset.groups().map(|group| (group.expert(), group)),
                                |expert| {
                                    lease_route_first_expert(
                                        &cache_operation,
                                        expert,
                                        &fc1,
                                        &fc2,
                                        fc3.as_ref(),
                                        &prefetch_memory,
                                    )
                                },
                                |_expert, expert_tasks, weights| {
                                    compute(expert_tasks, weights.view(), contributions)
                                },
                            )?;
                        } else {
                            let mut window = cache_operation.serial_streaming_window(
                                subset.counts().len(),
                                &fc1,
                                &fc2,
                                fc3.as_ref(),
                            );
                            for expert_tasks in subset.groups() {
                                let expert = expert_tasks.expert();
                                if let Some(window) = &mut window {
                                    window.with_expert(expert, |weights| {
                                        compute(expert_tasks, weights, contributions)
                                    })?;
                                    continue;
                                }
                                let weights = lease_route_first_expert(
                                    &cache_operation,
                                    expert,
                                    &fc1,
                                    &fc2,
                                    fc3.as_ref(),
                                    &ExpertMemoryScope::OnDemand(self.host_cache.memory()),
                                )?;
                                compute(expert_tasks, weights.view(), contributions)?;
                            }
                        }
                    }
                } else {
                    for subset in schedule.subsets() {
                        if subset.is_empty() {
                            continue;
                        }
                        let mut window = SerialStreamingWindow::for_transient(
                            subset.counts().len(),
                            self.host_cache.memory(),
                            &fc1,
                            &fc2,
                            fc3.as_ref(),
                        )?;
                        for expert_tasks in subset.groups() {
                            let expert = expert_tasks.expert();
                            if let Some(window) = &mut window {
                                window.with_expert(expert, |weights| {
                                    compute(expert_tasks, weights, contributions)
                                })?;
                            } else {
                                let weights = load_transient_expert(
                                    expert,
                                    &fc1,
                                    &fc2,
                                    fc3.as_ref(),
                                    self.host_cache.memory(),
                                    false,
                                )?;
                                compute(expert_tasks, weights.view(), contributions)?;
                            }
                        }
                    }
                }
                Ok(())
            };
        nxrt_ep_api::routed_execution::dispatch_routed(&tasks, &mut execute, driver)?;
        // All expert reads and the prefetch scope have ended. Bank A is at
        // least rows*hidden and is dead until it becomes the zero accumulator.
        // Keep the original +0 start and route-slot += order, including -0/NaN.
        let output = expert_workspace
            .experts
            .input
            .zeroed_prefix(output_elements)?;
        let mut slot = 0usize;
        // RoutingScratch returns min(k, experts) selections, and k <= experts
        // was validated above. Every row therefore owns exactly k consecutive
        // contribution slots in the original score order; no route copy is
        // needed after tasks have consumed the expert/weight pairs.
        for row in 0..rows {
            let output_range = checked_range(row, hidden, "output row")?;
            let output_row = &mut output[output_range];
            for _ in 0..self.attributes.k {
                let contribution_range = checked_range(slot, hidden, "routed contribution row")?;
                for (output_value, contribution) in output_row
                    .iter_mut()
                    .zip(&contributions[contribution_range])
                {
                    *output_value += contribution;
                }
                slot = slot
                    .checked_add(1)
                    .ok_or_else(|| error("routed contribution index overflow"))?;
            }
        }
        debug_assert_eq!(slot, route_slots);
        write_dense_f32(&mut outputs[0], output)
    }
}
