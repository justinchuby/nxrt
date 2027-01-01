use super::*;

impl InferenceSession {
    /// Last successful routed execution measured after enabling region plans.
    /// Excludes external bindings and provider internals. Never add this peak
    /// to local activation peaks, which may overlap or occur at different times.
    pub fn region_boundary_memory_stats(&self) -> Option<hetero::RegionBoundaryMemoryStats> {
        self.exec.routing()?.boundary_memory.as_ref()?.last
    }

    /// Last local estimate per Native executor. A region without a measured
    /// eager run returns None. Replay may retain an earlier measurement.
    /// Peaks exclude inter-region storage and cannot be added to obtain a
    /// whole-session peak.
    pub fn region_activation_memory_plan_stats(
        &self,
    ) -> impl ExactSizeIterator<
        Item = (
            nxrt_ep_api::executor_artifacts::ExecutorInstanceId,
            Option<ActivationMemoryPlanStats>,
        ),
    > + '_ {
        self.exec
            .native_regions()
            .map(|region| (region.instance_id(), region.activation_memory_plan_stats()))
    }

    /// Most recent activation-memory planner measurement. Mixed plans have
    /// independent region lifetimes and no whole-plan measurement.
    ///
    /// Populated only by measured top-level eager runs, after concrete shapes
    /// and zero-copy view aliases are known. Stage-2 replay and nested runs skip
    /// re-planning and leave the last measured result. The planner's
    /// `naive_bytes` is an upper-bound activation-owner baseline, not the
    /// executor's exact current allocation behavior (in-place aliases and
    /// sequences can allocate less).
    pub fn activation_memory_plan_stats(&self) -> Option<ActivationMemoryPlanStats> {
        self.exec.single()?.activation_memory_plan_stats()
    }

    /// How many times the single-trip `Scan` inline dual-path
    /// (`NXRT_SCAN_INLINE_SINGLE_TRIP`) engaged over this session's
    /// lifetime. `> 0` after a decode run proves the runtime `trip_count == 1`
    /// inline path actually fired (not a silently gated-out pass); an on-model
    /// flag-on/flag-off A/B reads this alongside the token stream to prove the
    /// dual-path is both engaged and byte-exact.
    pub fn scan_inline_single_trip_count(&self) -> u64 {
        self.exec
            .native_regions()
            .map(|exec| exec.scan_inline_single_trip_count())
            .sum()
    }

    /// Run with persistent device allocations supplying graph inputs and,
    /// optionally, aliasing graph outputs. Bound outputs are returned as `None`
    /// because their bytes remain resident in the caller-owned allocation.
    /// Allocate each binding through this session or a sibling sharing its
    /// provider instance. Read-only Host inputs can also use a certified
    /// sharing peer outside capture. Matching device IDs alone are insufficient.
    /// On a routed plan, inputs must have a single consuming Host region
    /// and outputs must be terminal.
    /// An alias in that region requires [Self::prepare_host_alias]. Each binding needs
    /// its full static extent and stays borrowed until the region completes.
    pub fn run_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.exec.run_with_device_bindings(inputs, bindings)
    }

    /// Synchronously loan eligible read-only Host inputs while retaining actual
    /// caller-owned device I/O allocations (including in-place KV). Captures of
    /// loaned inputs share their borrow; misaligned/movable-output inputs use
    /// owned staging. Temporary addresses never enter graph capture signatures
    /// or survive return/error/unwind. Compiled Device readers use their
    /// ordinary owned uploads. Bound ports still require a compatible writer.
    pub fn run_host_inputs_with_device_bindings(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.exec
            .run_bound(RegionInputs::ScopedHost(inputs), bindings, None)
    }

    /// Run with compact loans for certified terminal KV outputs and original
    /// retained Host history. All other outputs keep ordinary metadata.
    pub fn run_host_inputs_with_retained_kv_tails(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
    ) -> Result<DeviceBindingOutputs> {
        self.exec
            .run_with_caller_sized_kv_tails(inputs, bindings, pairs, positions, true, None)
    }

    /// Evidence-only synchronous run with exact draft-shaped loans for named,
    /// certified terminal K/V outputs on caller-sized plugin partitions. Other
    /// outputs retain the ordinary caller-sized shape and allocation contract.
    #[cfg(feature = "staged-kv-tail-test-probe")]
    #[doc(hidden)]
    pub fn run_host_inputs_with_caller_sized_kv_tails_for_test(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
    ) -> Result<DeviceBindingOutputs> {
        self.exec
            .run_with_caller_sized_kv_tails(inputs, bindings, pairs, positions, false, None)
    }

    /// Counts only prepared Native kernels with traffic support. Opaque device
    /// partitions do not expose their internal counters.
    /// Arm production BlockQuantizedMoE traffic before capture and hold
    /// exclusive session ownership through all observed phases.
    pub fn observe_block_quantized_moe_traffic(
        &mut self,
        config: BlockQuantizedMoeTrafficConfig,
    ) -> Result<BlockQuantizedMoeTrafficObserver<'_>> {
        self.exec.prepare_traffic_observation()?;
        let slots = self.exec.native_regions().len();
        let mut observer = BlockQuantizedMoeTrafficObserver {
            plan: &mut self.exec,
            inputs: &self.inputs,
            phase: BlockQuantizedMoeTrafficPhase::Load,
            request_id: config.request_id,
            armed: smallvec::SmallVec::with_capacity(slots),
        };
        for region in observer.plan.native_regions_mut() {
            // Drop rolls back earlier successful regions if a later arm fails.
            observer
                .armed
                .push(region.arm_block_quantized_moe_traffic(config.request_id)? != 0);
        }
        if !observer.armed.contains(&true) {
            return Err(SessionError::Internal(
                "session has no prepared BlockQuantizedMoE kernel to observe".into(),
            ));
        }
        Ok(observer)
    }

    /// Reserve known metadata workspace bounds without launching kernels. Inspect
    /// Complete versus Deferred; unresolved demand is admitted at actual eager
    /// dispatch, and neither report grants capture readiness.
    /// Both execution and preparation reject duplicate or conflicting input
    /// owners. Direct preparation can use partial feeds for metadata bounds.
    /// Routed plans validate the full source invocation. Serial regions on
    /// the same synchronous provider share each lifetime peak. Independent
    /// lanes contribute separate capacity. For Device scratch certification,
    /// use [SessionExecutionLane::prepare_with_device_bindings].
    pub fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<WorkspacePreparationReport> {
        self.bound_program(ProgramTarget::Main)?
            .prepare(inputs, bindings)
    }

    pub fn prepare_mapped_growth(
        &self,
        bytes: u64,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<Option<nxrt_memory_governor::MappedGrowthGrant>> {
        Ok(self
            .exec
            .memory_owner()
            .prepare_mapped_growth(bytes, role)?)
    }

    pub fn release_mapped_growth(&self, bytes: u64, role: nxrt_memory_api::MemoryRole) {
        self.exec.memory_owner().release_mapped_growth(bytes, role);
    }

    /// Locations of graph nodes that declare owned kernel workspace.
    pub fn workspace_node_locations(&self) -> &[String] {
        self.exec.workspace_node_locations()
    }

    /// Prepare a sibling that inlines single-trip recurrent Scan bodies.
    /// Returns false when no eligible Scan exists. The original and rebuilt
    /// plans must both prove all mutable state travels through explicit ports.
    /// A hidden generator or unknown inventory leaves the original plan intact.
    pub fn enable_decode_inline(&mut self) -> Result<bool> {
        if self.decode_inline_exec.is_none() {
            self.decode_inline_exec = self
                .exec
                .decode_inline_sibling(self.runtime_policy, self.sibling_storage.as_ref())?;
        }
        Ok(self.decode_inline_exec.is_some())
    }

    /// Whether a decode-inline sibling executor is built and ready to run.
    pub fn decode_inline_ready(&self) -> bool {
        self.decode_inline_exec.is_some()
    }

    /// Prepare private execution resources for speculative verification.
    /// Both the primary and rebuilt plans must prove that all mutable
    /// state is explicit. Direct executors own a separate Verify recording.
    /// Routed plans share the selected region schedule and stateless Device
    /// calls. Use distinct input and output bindings for updates, since
    /// in-place approvals belong to the original writer.
    /// Repeated calls reuse the same prepared context.
    pub fn enable_verify_sibling(&mut self) -> Result<bool> {
        if self.verify_exec.is_none() {
            let mut sibling = self
                .exec
                .verify_sibling(self.runtime_policy, self.sibling_storage.as_ref())?;
            sibling.pin_fixed_capacity_kv_capture_symbols();
            self.verify_exec = Some(sibling);
        }
        Ok(self.verify_exec.is_some())
    }

    /// Whether the verify-dedicated sibling executor is built and ready to run.
    pub fn verify_sibling_ready(&self) -> bool {
        self.verify_exec.is_some()
    }

    /// Allocate through the region that consumes this input. See
    /// [Self::run_with_device_bindings] for restrictions on routed plans.
    pub fn allocate_device_binding(
        &self,
        input_name: impl Into<String>,
        output_name: Option<impl Into<String>>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        let input_name = input_name.into();
        let output_name = output_name.map(Into::into);
        let exec = self.exec.binding_executor(
            Some(input_name.as_str()),
            output_name.as_deref(),
            dtype,
            &physical_shape,
            &logical_shape,
        )?;
        Ok(exec.allocate_device_binding(
            input_name,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
        )?)
    }

    /// Allocate a fixed-stride persistent binding. An empty `input_name`
    /// creates an output-only binding whose logical output may be a subshape of
    /// the capture-stable physical allocation.
    pub fn allocate_device_binding_fixed_strides(
        &self,
        input_name: impl Into<String>,
        output_name: impl Into<String>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        let input_name = input_name.into();
        let output_name = output_name.into();
        let exec = self.exec.binding_executor(
            (!input_name.is_empty()).then_some(input_name.as_str()),
            Some(output_name.as_str()),
            dtype,
            &physical_shape,
            &logical_shape,
        )?;
        Ok(exec.allocate_device_binding_fixed_strides(
            input_name,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
        )?)
    }

    /// Allocate a persistent binding whose virtual allocation is larger than
    /// the shape currently exposed to kernels.
    ///
    /// Lazy device allocators use `committed_ranges` to map only the parts that
    /// are live. Eager allocators preserve the old behaviour and commit the
    /// whole allocation, so callers must gate memory-sensitive use on
    /// [`InferenceSession::commits_on_demand`].
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_device_binding_committed(
        &self,
        input_name: impl Into<String>,
        output_name: Option<impl Into<String>>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
        allocation_bytes: usize,
        committed_ranges: Vec<std::ops::Range<usize>>,
    ) -> Result<DeviceIoBinding> {
        let input_name = input_name.into();
        let output_name = output_name.map(Into::into);
        let exec = self.exec.binding_executor(
            Some(input_name.as_str()),
            output_name.as_deref(),
            dtype,
            &physical_shape,
            &logical_shape,
        )?;
        Ok(exec.allocate_device_binding_committed(
            input_name,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
            allocation_bytes,
            committed_ranges,
        )?)
    }

    /// Bind a persistent buffer the **caller** allocated on this session's
    /// execution device.
    ///
    /// [`Self::allocate_device_binding`] has the execution provider allocate,
    /// which puts the bytes outside any budget kept elsewhere. This entry point
    /// is for the opposite arrangement: a memory manager owns the allocation and
    /// lends it to the session, so device memory can be leased, pooled, or
    /// migrated by code this crate knows nothing about.
    ///
    /// The session **borrows**; dropping the binding does not free the buffer.
    ///
    /// # Safety
    ///
    /// * `ptr` must be non-null, on this session's device, correctly aligned,
    ///   and at least `len_bytes` long; `len_bytes` must cover
    ///   `physical_shape` (this part is checked and reported).
    /// * The allocation must outlive the returned binding and every run that
    ///   reads or writes it, including a captured device graph that recorded
    ///   its address.
    /// * Nothing else may write to the memory while the binding is live.
    pub unsafe fn device_binding_from_external_memory(
        &self,
        spec: crate::tensor::ExternalMemorySpec,
    ) -> Result<DeviceIoBinding> {
        let exec = self.exec.binding_executor(
            spec.bind_input.then_some(spec.input_name.as_str()),
            spec.output_name.as_deref(),
            spec.dtype,
            &spec.physical_shape,
            &spec.logical_shape,
        )?;
        // SAFETY: delegated to this function's contract.
        unsafe { Ok(exec.device_binding_from_external_memory(spec)?) }
    }

    /// Allocate a persistent buffer for a graph output without also binding it
    /// as an input.
    pub fn allocate_device_output_binding(
        &self,
        output_name: impl Into<String>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        let output_name = output_name.into();
        let exec = self.exec.binding_executor(
            None,
            Some(output_name.as_str()),
            dtype,
            &physical_shape,
            &logical_shape,
        )?;
        Ok(exec.allocate_device_output_binding(
            output_name,
            dtype,
            physical_shape,
            logical_shape,
        )?)
    }

    /// Execute once while recording the kernel launches into a device graph.
    ///
    /// `NotCapturable` declines this step before execution, so callers may retry
    /// eagerly with the same inputs and bindings. Routed plans decline here
    /// because their Device recordings belong to [Self::execution_lane].
    /// Errors, including unresolved prior submissions, grant no retry.
    pub fn try_capture_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        self.exec.try_capture_with_device_bindings(inputs, bindings)
    }

    /// Replay the installed device graph after the caller has refreshed any
    /// persistent scalar inputs. Only [`DeviceGraphReplayResult::NotExecuted`]
    /// permits an eager retry. A retired graph may have completed this step.
    /// On error, discard the result and propagate the failure.
    pub fn replay_device_graph(
        &mut self,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphReplayResult> {
        self.exec.replay_device_graph(bindings)
    }

    /// Invalidate the installed device graph before reset, rewind, shape change,
    /// or binding destruction. Routed plans check outstanding completion
    /// and return `false` because no session-owned graph was installed.
    pub fn reset_device_graph(&mut self) -> Result<bool> {
        self.reset_program_graph(ProgramTarget::Main)
    }

    /// Whether all Native regions of this session retain their workspace
    /// across runs. An opaque Device-only plan has no Native workspace.
    pub fn main_exec_workspace_lane_pinned(&self) -> bool {
        let mut regions = self.exec.native_regions();
        !regions.as_slice().is_empty() && regions.all(|region| region.workspace_lane_pinned())
    }

    /// Pin or unpin the Native workspace lanes across runs. Pinning keeps the
    /// workspace peaks available between calls and can increase live memory.
    /// It does not pin sibling sessions or opaque Device captures.
    pub fn set_main_exec_pin_workspace_lane(&mut self, pin: bool) {
        for region in self.exec.native_regions_mut() {
            region.set_pin_workspace_lane(pin);
        }
    }

    /// Pin the fixed-capacity KV sequence-axis symbols CONSTANT so CUDA-graph
    /// capture ADMITS the attention nodes (`GroupQueryAttention` in particular)
    /// instead of vetoing each as a growing-seq eager seam. Returns the total
    /// number of symbols pinned across this session's executors.
    ///
    /// Call this ONLY once the engine has bound fixed-capacity, device-resident
    /// KV (physical `[.., max_len, ..]`, valid length read on-device) and CUDA
    /// graphs are enabled — see
    /// [`executor::Executor::pin_fixed_capacity_kv_capture_symbols`] for the full
    /// correctness argument. A growing/paged KV decoder must NOT call this.
    pub fn pin_fixed_capacity_kv_capture_symbols(&mut self) -> usize {
        let mut pinned = self.exec.pin_fixed_capacity_kv_capture_symbols();
        if let Some(inline) = self.decode_inline_exec.as_deref_mut() {
            pinned += inline.pin_fixed_capacity_kv_capture_symbols();
        }
        if let Some(verify) = self.verify_exec.as_deref_mut() {
            pinned += verify.pin_fixed_capacity_kv_capture_symbols();
        }
        pinned
    }

    /// Number of captured device-graph segments installed by the most recent
    /// [`Self::try_capture_with_device_bindings`] call.
    ///
    /// `1` for a whole-subgraph capture; `>= 2` when the CUDA EP claimed the
    /// subgraph but split it into segments around non-capturable seam nodes.
    pub fn captured_graph_segment_count(&self) -> usize {
        self.exec.captured_segment_count()
    }

    /// Structured, transparent segment boundaries from the most recent capture:
    /// one entry per non-capturable seam node the EP ran eagerly between captured
    /// segments (with its structural seam kind and `CaptureSupport` decline reason).
    /// Empty for a whole-subgraph capture.
    pub fn capture_segmentation(&self) -> &[CaptureDecline] {
        self.exec.capture_segmentation()
    }

    /// Read (without clearing) any latching device capture-safety error recorded
    /// during graph replay, as a raw violation bitmask (zero when none). Callers
    /// poll this at the per-step logits sync to fail before consuming a token
    /// produced from an out-of-range captured replay.
    pub fn check_device_capture_error(&self) -> Result<u32> {
        self.exec.check_device_capture_error()
    }

    pub fn device_allocation_counts(&self) -> Option<DeviceAllocationCounts> {
        self.exec
            .memory_owner()
            .device_allocation_counts()
            .map(|(allocations, frees)| DeviceAllocationCounts { allocations, frees })
    }

    pub fn raw_device_allocation_site_stats(
        &self,
    ) -> Vec<nxrt_ep_api::RawDeviceAllocationSiteStats> {
        self.exec.memory_owner().raw_device_allocation_site_stats()
    }
}
