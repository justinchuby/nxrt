use super::*;

impl InferenceSession {
    /// Borrow declared initial codecs without mutating live kernel progression.
    /// This is a reset/cold-owner boundary, not an implicit per-request reseed.
    pub fn visit_initial_node_execution_states(
        &self,
        mut visitor: impl FnMut(
            &NodeExecutionStatePath,
            &dyn nxrt_ep_api::NodeRunState,
        ) -> NodeStateVisitResult,
    ) -> Result<()> {
        if self.decode_inline_exec.is_some() || self.verify_exec.is_some() {
            return Err(SessionError::UnsupportedExecutionState {
                reason: "initial node state requires explicit sibling provenance; implement a complete logical-node inventory before resetting this session".into(),
            });
        }
        self.exec.visit_initial_node_execution_states(&mut visitor)
    }

    /// Borrow every semantic node-state codec under exclusive session access.
    /// The visitor admits and supplies its own payload/undo storage; this method
    /// does not allocate serialized buffers or certify a full workflow snapshot.
    /// Provider inventory is resolved before invoking the first visitor.
    pub fn visit_node_execution_states(
        &mut self,
        mut visitor: impl FnMut(
            &NodeExecutionStatePath,
            &dyn nxrt_ep_api::NodeRunState,
        ) -> NodeStateVisitResult,
    ) -> Result<()> {
        if self.decode_inline_exec.is_some() || self.verify_exec.is_some() {
            return Err(SessionError::UnsupportedExecutionState {
                reason: "node execution-state access requires explicit sibling provenance; disable inline/verify executors or supply a complete shared logical-node inventory before capture or restore".into(),
            });
        }
        self.exec.visit_node_execution_states(&mut visitor)
    }

    /// Original canonical initializer owners, independent of optimized graph
    /// liveness. Sharing this store retains existing mapping grants and inline
    /// payloads; it does not admit additional payload allocations.
    pub fn initializer_store(&self) -> &std::sync::Arc<nxrt_loader::WeightStore> {
        self.exec.weights()
    }

    /// Primary entry point: load a model with auto device detection.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::builder().model(path).build()
    }

    /// Load a model from an in-memory buffer.
    pub fn load_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::builder().model_bytes(bytes).build()
    }

    /// Build a session directly from an in-memory IR [`Graph`](nxrt_ir::Graph).
    ///
    /// Initializer bytes are read from the graph's inline [`WeightRef`](nxrt_ir::WeightRef)s, so no
    /// on-disk model or weight store is required. Useful for programmatically
    /// constructed graphs and tests.
    pub fn from_graph(mut graph: nxrt_ir::Graph) -> Result<Self> {
        let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
        let providers = ExecutionProviderOrder::new(session_build::auto_detect_cpu_ep()?);
        lower_ingress(&mut graph, &weights, true)?;
        // No on-disk model: `embed_mode=0` external EPContext blobs resolve
        // relative to the current directory (consistent with the loader's
        // in-memory `base_dir` default).
        Self::from_parts(
            graph,
            weights,
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                try_host_root: true,
                preparation: PreparationOptions::default(),
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers,
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
    }

    /// Build a session from an in-memory IR [`Graph`](nxrt_ir::Graph)
    /// with a caller-supplied execution provider and weight store.
    ///
    /// Like [`Self::from_graph`] but lets the caller choose the execution
    /// provider (e.g. a native CUDA EP) and supply the [`WeightStore`](nxrt_loader::WeightStore) whose
    /// mmap backs the graph's initializer [`WeightRef`](nxrt_ir::WeightRef)s. This is how the MTP
    /// draft LM-head projection reuses the target model's already-loaded int4
    /// `MatMulNBits` initializers zero-copy on the native CUDA EP, without
    /// re-exporting a sidecar or dequantising the weight host-side.
    /// `fallback` supplies the initialized CPU provider and its session resources;
    /// `None` selects the standalone CPU defaults if fallback is needed.
    pub fn from_graph_with_provider(
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        provider: std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>,
        fallback: Option<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>>,
    ) -> Result<Self> {
        Self::from_graph_with_providers(
            graph,
            weights,
            model_dir,
            ExecutionProviderOrder::new(provider),
            fallback,
        )
    }

    /// Build a session from in-memory IR with explicitly ordered native providers.
    ///
    /// The ordered path prefers a whole-graph provider. Supported static graphs
    /// can otherwise split across providers unless `NXRT_HETERO=0`.
    pub fn from_graph_with_providers(
        mut graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        providers: ExecutionProviderOrder,
        fallback: Option<Provider>,
    ) -> Result<Self> {
        lower_ingress(&mut graph, &weights, true)?;
        Self::from_parts(
            graph,
            weights,
            model_dir,
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                try_host_root: true,
                preparation: PreparationOptions::default(),
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers,
                fallback_provider: fallback,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
    }

    pub(super) fn from_parts(
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        ep_context_config: EpContextDumpConfig,
        model_metadata: ModelMetadata,
        execution: SessionExecutionConfig,
    ) -> Result<Self> {
        Self::from_parts_with_model_path(
            graph,
            weights,
            model_dir,
            None,
            ep_context_config,
            model_metadata,
            execution,
        )
    }

    pub(super) fn from_parts_with_model_path(
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        model_path: Option<PathBuf>,
        ep_context_config: EpContextDumpConfig,
        model_metadata: ModelMetadata,
        execution: SessionExecutionConfig,
    ) -> Result<Self> {
        let SessionExecutionConfig {
            try_host_root,
            preparation,
            load_limits,
            runtime_policy,
            sibling_storage,
            providers,
            fallback_provider,
            execution_resources,
            shared_weights,
            placement_plan,
        } = execution;
        // Establish the canonical-domain invariant for programmatically built
        // graphs (the loader already normalizes at proto-materialization time):
        // the default ONNX domain is `""`, never `"ai.onnx"`. The executor and
        // validators rely on this, comparing `domain.is_empty()` directly.
        let mut graph = graph;
        executor::prepare_execution(&mut graph)?;
        {
            let mut span = trace_span("session.normalize_validate", "session");
            preparation.normalize_validate_source(&mut graph)?;
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("nodes", graph.num_nodes() as u64)
                        .with("values", graph.values().len() as u64),
                );
            }
        }

        let (inputs, outputs) = {
            let mut span = trace_span("session.io_meta", "session");
            let inputs = io_meta(&graph, graph.inputs());
            let outputs = io_meta(&graph, graph.outputs());
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("inputs", inputs.len() as u64)
                        .with("outputs", outputs.len() as u64),
                );
            }
            (inputs, outputs)
        };
        // Native providers bind graph-local kernels before placement. Plugin
        // providers restore their own nodes while compiling the candidate.
        let ep = &providers.primary;
        if ep.handles_ep_context_in_custom_passes() {
            // A filename passed to a plugin cannot represent a pinned package mapping.
            if weights.is_package_backed() {
                epcontext::require_embedded(&graph)?;
            }
            epcontext::validate_ep_context_nodes_before_plugin(&graph, model_dir)?;
        } else {
            let eps: [(nxrt_ep_api::EpId, &dyn nxrt_ep_api::ExecutionProvider); 1] =
                [(nxrt_ep_api::EpId(0), ep.as_ref())];
            let mut span = trace_span("session.epcontext_restore", "session");
            nxrt_executor::bind_ep_context_nodes(
                &mut graph,
                model_dir,
                &weights,
                &eps,
                shared_weights.as_deref(),
            )?;
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("provider", ep.name().to_string())
                        .with("model_dir", model_dir.display().to_string()),
                );
            }
        }

        let mut exec = {
            let mut span = trace_span("session.executor_build", "session");
            let exec = crate::session_build::build_ordered(
                graph,
                weights,
                providers,
                fallback_provider,
                execution_resources,
                runtime_policy,
                preparation,
                ep_context_config.enable,
                &load_limits,
                model_path,
                shared_weights.clone(),
                placement_plan.as_ref().map(|p| &p.report.heterogeneous),
                try_host_root,
            )?;
            if let Some(span) = span.as_mut() {
                span.set_args(Args::new().with("cache_entries", exec.cache_stats().entries as u64));
            }
            exec
        };
        let placement_plan = match (placement_plan, exec.routed_mut()) {
            (Some(prepared), Some((routing, _))) => {
                routing.publish_placement(prepared)?;
                None
            }
            (prepared, _) => prepared.map(|p| p.report),
        };
        Ok(Self {
            // A complete Device region retains the caller's strict policy.
            runtime_policy: runtime_policy
                .with_require_cuda(runtime_policy.require_cuda && !exec.has_host_partitions()),
            sibling_storage,
            ep_context_config,
            shared_weights,
            placement_plan,
            ..Self::with_plan(exec, inputs, outputs, model_metadata)
        })
    }

    pub(crate) fn from_region_plan(exec: session_plan::SessionPlan) -> Self {
        let graph = exec.graph();
        let inputs = io_meta(graph, graph.inputs());
        let outputs = io_meta(graph, graph.outputs());
        Self::with_plan(exec, inputs, outputs, ModelMetadata::default())
    }

    pub(super) fn with_plan(
        exec: session_plan::SessionPlan,
        inputs: Vec<IoMeta>,
        outputs: Vec<IoMeta>,
        model_metadata: ModelMetadata,
    ) -> Self {
        Self {
            inputs,
            outputs,
            model_metadata,
            exec,
            runtime_policy: SessionRuntimePolicy::default(),
            decode_inline_exec: None,
            sibling_storage: None,
            verify_exec: None,
            ep_context_config: EpContextDumpConfig::default(),
            shared_weights: None,
            placement_plan: None,
            lowered_cover_cost: None,
        }
    }

    /// Return the [`SharedWeightGroup`] this session participates in, if any.
    pub fn weight_sharing_group(&self) -> Option<&SharedWeightGroup> {
        self.shared_weights
            .as_deref()
            .map(SharedWeightSessionGuard::group)
    }

    /// Return the inspectable assignment and estimates from the placement
    /// planner. A routed program reports the same compiled cover as
    /// [`Self::heterogeneous_plan`]. Explicit compiled Host placement
    /// uses that view and [`Self::lowered_cover_cost`] instead.
    /// Restoring an EPContext preserves the original source assignment
    /// because the cached wrapper uses a different graph.
    pub fn placement_plan(&self) -> Option<&PlacementPlan> {
        self.placement_plan
            .as_ref()
            .or_else(|| self.exec.routing()?.placement_plan())
    }

    /// The estimates used to choose this compiled Host cover, when present.
    pub fn lowered_cover_cost(&self) -> Option<&LoweredCoverCost> {
        self.lowered_cover_cost.as_ref()
    }

    /// Start a configuration builder.
    pub fn builder() -> SessionBuilder {
        SessionBuilder::new()
    }

    /// Visit directly managed resident/shared primary-executor handles without
    /// allocating a collection. Mixed plans have no primary executor and report
    /// no handles here. This is not a complete arena/kernel/provider or
    /// sibling-executor inventory. Borrowed/unmanaged handles are omitted; do
    /// not infer an allocation's absence or residency solely from this view.
    pub fn visit_primary_managed_buffers<'a>(
        &'a self,
        mut visitor: impl FnMut(SessionBufferAllocation<'a>),
    ) {
        // Region-local ValueIds cannot be reported as source graph values.
        if let Some(exec) = self.exec.single() {
            exec.visit_primary_managed_buffers(&mut visitor);
        }
    }

    /// Run inference with named inputs, returning the graph outputs in order.
    pub fn run(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>> {
        self.exec.run(inputs)
    }

    /// Run with contiguous host bytes whose owner remains borrowed until return.
    /// Applies the same alignment, immutable-use, dtype and shape guards as
    /// `run`; padding is excluded and input aliases are removed on unwind too.
    /// Uses ordinary storage planning: executor-owned input staging may remain
    /// allocated across calls. This differs from `run_scoped_host_inputs`, whose
    /// eligible Host inputs enter the invocation-scoped external-binding path.
    /// Mixed plans validate every input before dispatch and borrow the same
    /// views for each region. Graph outputs always own their storage.
    pub fn run_host_inputs(&mut self, inputs: &[(&str, HostTensorRef<'_>)]) -> Result<Vec<Tensor>> {
        self.exec.run_inputs(RegionInputs::Host(inputs), None)
    }

    /// Execute with invocation-scoped Host inputs. Eligible aligned read-only
    /// inputs become external loans and do not resize executor-owned input
    /// staging. Inputs also published as graph outputs retain the existing
    /// owned-staging fallback. Every loan ends on return, error or unwind;
    /// scoped addresses cannot enter capture/replay or pinned workspace lanes.
    /// Requires tensor outputs and synchronous Host access wherever an input
    /// is lent directly. Compiled Device regions upload into private storage.
    pub fn run_scoped_host_inputs(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.exec.run_inputs(RegionInputs::ScopedHost(inputs), None)
    }

    /// Check the loaded storage/inventory and exact Host funding without
    /// executing inputs, allocating an arena or issuing a reservation.
    pub fn validate_temporary_host_arena(
        &self,
        funding: &nxrt_ep_api::resources::ResourceFunding,
    ) -> Result<()> {
        self.exec.validate_temporary_host_arena(funding)
    }

    /// Prepare a bounded synchronous Host storage transaction. Preserve
    /// every participating region's activation containers by move.
    /// Semantic KV/RNG state must be restored separately by its complete owner.
    pub fn begin_temporary_host_arena(
        &mut self,
        funding: &nxrt_ep_api::resources::ResourceFunding,
        maximum_runs: usize,
    ) -> Result<HostArenaTicket> {
        self.exec.begin_temporary_host_arena(funding, maximum_runs)
    }

    /// Retire transaction-issued backing and restore original live storage.
    /// Unborrowed idle blocks may be reissued and physically released. A failed
    /// provider cleanup permanently invalidates reuse and retains real ownership.
    pub fn finish_temporary_host_arena(&mut self, ticket: HostArenaTicket) -> Result<()> {
        self.exec.finish_temporary_host_arena(ticket)
    }

    pub fn run_in_temporary_host_arena(
        &mut self,
        ticket: &HostArenaTicket,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        ticket.0.execute(self.exec.instance_id(), || {
            self.run_scoped_host_inputs(inputs)
        })
    }

    pub fn run_in_temporary_host_arena_with_device_bindings(
        &mut self,
        ticket: &HostArenaTicket,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        ticket.0.execute(self.exec.instance_id(), || {
            self.run_host_inputs_with_device_bindings(inputs, bindings)
        })
    }

    /// Reject semantic writes while storage retirement is unresolved.
    pub fn ensure_original_host_arena(&self) -> Result<()> {
        self.exec.ensure_original_host_arena()
    }

    /// Attach the shared runtime trace context. When enabled, the executor opens
    /// one span per executed op so kernels can attach kernel-variant and
    /// capture-rejection reasons to a live span. Defaults to a disabled no-op
    /// context, so untraced runs pay only a single relaxed atomic load per op.
    pub fn set_trace_context(&mut self, trace: nxrt_tracer::TraceContext) {
        self.exec.set_trace_context(trace);
    }

    /// Run inference and preserve tensor, map, or sequence outputs.
    pub fn run_outputs(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<SessionOutput>> {
        self.exec.run_input_values(RegionInputs::Tensors(inputs))
    }

    /// Run with tensor inputs and explicitly declared, typed Host maps.
    pub fn run_outputs_with_maps(
        &mut self,
        inputs: &[(&str, &Tensor)],
        maps: &[(&str, &map_sequence::MapValue)],
    ) -> Result<Vec<SessionOutput>> {
        self.exec.run_outputs_with_maps(inputs, maps)
    }

    /// F5 Stage 1 decode-plan memo activity counters `(primed, rebuilt, replayed,
    /// ineligible)` over this session's lifetime. `replayed > 0` after a decode
    /// run proves the memo actually engaged on the real (persistent-KV-binding)
    /// path; the coordinator's on-model A/B reads this to reject a vacuous pass.
    pub fn decode_memo_counts(&self) -> (u64, u64, u64, u64) {
        self.exec
            .native_regions()
            .map(|exec| exec.decode_memo_counts())
            .fold((0, 0, 0, 0), |(a, b, c, d), (w, x, y, z)| {
                (a + w, b + x, c + y, d + z)
            })
    }

    /// F5 Stage 2 view-plan activity counters `(views_reused, dispatch_elided)`
    /// over this session's lifetime. Both `> 0` after a decode run prove the
    /// invariant zero-copy view reuse and pure-view dispatch elision actually
    /// fired on the real path (not a vacuous pass); an on-model A/B reads this
    /// alongside [`Self::decode_memo_counts`].
    pub fn decode_view_plan_counts(&self) -> (u64, u64) {
        self.exec
            .native_regions()
            .map(|exec| exec.decode_view_plan_counts())
            .fold((0, 0), |(a, b), (x, y)| (a + x, b + y))
    }

    /// Opt this session into activation planning for subsequent top-level eager
    /// runs. Use a separate session for latency measurements. Returns false for
    /// partitioned execution where no whole-plan estimate is available.
    #[must_use]
    pub fn enable_activation_memory_plan(&mut self) -> bool {
        let Some(exec) = self.exec.single_mut() else {
            return false;
        };
        exec.enable_activation_memory_plan();
        true
    }

    /// Measure each Native region on subsequent eager runs. Returns the
    /// number of participating regions. Opaque Device calls are excluded.
    /// Also sample live boundary slots on routed plans, even with no Native regions.
    /// Use a separate session for latency measurements.
    pub fn enable_region_activation_memory_plans(&mut self) -> usize {
        if let Some((routing, _)) = self.exec.routed_mut() {
            routing.boundary_memory.get_or_insert_with(Default::default);
        }
        let regions = self.exec.native_regions_mut();
        let count = regions.len();
        for region in regions {
            region.enable_activation_memory_plan();
        }
        count
    }
}
