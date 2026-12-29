//! Session entry points and thread-bound execution lanes.

use super::*;

/// One provider assignment in prepared execution order. A host plugin can
/// dispatch kernels internally. The planning device does not identify those kernels.
#[derive(Debug)]
pub struct ExecutionRegion<'a> {
    pub provider: &'a str,
    pub device: DeviceId,
    /// Partition membership before private provider rewrites. Unavailable
    /// for a standalone executor without a source cover.
    pub source_nodes: Option<usize>,
}

/// A thread-local borrow of a session. Device regions reuse one stream across
/// calls. The lane keeps exclusive port backing after last use and the last
/// fenced scratch loans within each region's budget. Dropping it releases
/// these loans and captures before the stream and session.
pub struct SessionExecutionLane<'a> {
    pub(super) plan: &'a mut SessionPlan,
    pub(super) device: DeviceLane,
}

impl<'a> SessionExecutionLane<'a> {
    pub(super) fn new(plan: &'a mut SessionPlan) -> Self {
        let fixed_sequences = plan
            .routing()
            .and_then(|routes| routes.program.first_device())
            .map(|_| FixedSequences::new(FixedSequencePolicy::Automatic));
        Self {
            plan,
            device: DeviceLane {
                fixed_sequences,
                ..Default::default()
            },
        }
    }

    /// Keep fixed bindings for eligible ordered Device sequences and dispatch
    /// them without automatically recording a graph. This cancels a pending
    /// default recording. It does not retire a live capture or override an
    /// explicit `enable_fixed_sequence_capture` request.
    pub fn enable_fixed_sequence_reuse(&mut self) -> Result<()> {
        self.enable_fixed_sequences(FixedSequencePolicy::Reuse)
    }

    /// Allow capture of eligible ordered sequences with private ingress and
    /// intermediates whose Device readers are all in the sequence. Fresh
    /// inputs to later calls can stay bound across runs, which can retain
    /// more Device storage than eager execution. The plugin must
    /// separately admit ordered dispatch and capture. If it declines capture,
    /// keep the bindings for ordinary dispatch. Existing prepared sequences
    /// that have not tried recording keep their bindings and get an initial
    /// attempt. Declined and retired captures require an explicit recapture
    /// request.
    pub fn enable_fixed_sequence_capture(&mut self) -> Result<()> {
        self.enable_fixed_sequences(FixedSequencePolicy::Capture)
    }

    /// Return to ordinary eager dispatch, retiring this lane's fixed
    /// bindings and any captured executables.
    /// Keep the bindings and policy on error. A direct session graph
    /// belongs to the session and is unaffected by this lane-only request.
    pub fn disable_fixed_sequences(&mut self) -> Result<()> {
        if let owner @ RecordingOwner::Lane(_) = self.plan.recording_owner()? {
            owner.reset(Some(&mut self.device))?;
            self.device.fixed_sequences = None;
        }
        Ok(())
    }

    fn enable_fixed_sequences(&mut self, policy: FixedSequencePolicy) -> Result<()> {
        if !matches!(self.plan.recording_owner()?,
            RecordingOwner::Lane(routes) if routes.program.first_device().is_some()
        ) {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: "fixed sequences require a Device region on an execution lane. Use try_capture_with_device_bindings for session-owned recordings".into(),
            });
        }
        if let Some(sequences) = &mut self.device.fixed_sequences {
            if sequences.policy == FixedSequencePolicy::Capture {
                // Explicit capture already includes reuse.
                return Ok(());
            }
            if sequences.policy == FixedSequencePolicy::Automatic {
                // A prepared automatic batch already covers all Device
                // calls. Only eligibility declines need a wider search.
                sequences
                    .starts
                    .retain(|_, entry| !matches!(entry, FixedSequence::Declined));
                if let Some(workspace) = &mut self.device.workspace {
                    workspace.bindings.ports.clear();
                }
            }
            if policy != sequences.policy {
                for entry in sequences.starts.values_mut() {
                    if let FixedSequence::Prepared { recording, .. } = entry {
                        match (policy, *recording) {
                            (FixedSequencePolicy::Capture, FixedRecording::Unrequested) => {
                                *recording = FixedRecording::Initial;
                            }
                            (FixedSequencePolicy::Reuse, FixedRecording::Initial) => {
                                *recording = FixedRecording::Unrequested;
                            }
                            _ => {}
                        }
                    }
                }
            }
            sequences.policy = policy;
        } else {
            if let Some(workspace) = &mut self.device.workspace {
                workspace.bindings.ports.clear();
            }
            self.device.fixed_sequences = Some(FixedSequences::new(policy));
        }
        Ok(())
    }

    /// Number of captured sequences currently owned by this lane.
    pub fn captured_device_sequence_count(&self) -> usize {
        self.device.fixed_sequences.as_ref().map_or(0, |sequences| {
            sequences
                .starts
                .values()
                .filter(
                    |entry| matches!(entry, FixedSequence::Prepared { sequence, .. } if sequence.is_captured()),
                )
                .count()
        })
    }

    /// Retire all installed graphs for this execution context. A direct
    /// plan resets the session graph. A routed plan retires only this lane's
    /// recordings, keeping its fixed bindings, policy and pending attempts.
    /// Returns true if at least one graph was retired. A refused lane reset
    /// leaves all of its recordings installed.
    pub fn reset_device_graph(&mut self) -> Result<bool> {
        self.plan.recording_owner()?.reset(Some(&mut self.device))
    }

    /// Retire the captured executable that starts at this zero-based plan
    /// region. Preserve its bindings for ordinary certified dispatch and
    /// leave other sequences unchanged. Returns `false` if the Device region
    /// does not start a live capture. To record it again, request recapture.
    pub fn retire_fixed_sequence_capture(&mut self, first_region: usize) -> Result<bool> {
        self.require_device_region(first_region)?;
        self.device.retire_captures(Some(first_region))
    }

    /// Request one warm-and-record attempt the next time this prepared
    /// sequence runs. The bindings and sibling captures stay unchanged.
    /// Returns `false` without changing the lane if no uncaptured sequence
    /// starts here, if capture is not enabled, or if an attempt is already
    /// requested. A recording decline keeps ordinary dispatch and does not
    /// request another attempt.
    pub fn request_fixed_sequence_recapture(&mut self, first_region: usize) -> Result<bool> {
        let capture_enabled = self
            .device
            .fixed_sequences
            .as_ref()
            .is_some_and(|sequences| sequences.policy != FixedSequencePolicy::Reuse);
        let Some(FixedSequence::Prepared {
            sequence,
            recording,
            ..
        }) = self.fixed_sequence_at(first_region)?
        else {
            return Ok(false);
        };
        if !capture_enabled || sequence.is_captured() || recording.pending() {
            return Ok(false);
        }
        *recording = FixedRecording::Recapture;
        Ok(true)
    }

    fn require_device_region(&mut self, first_region: usize) -> Result<()> {
        if !matches!(self.plan.recording_owner()?,
            RecordingOwner::Lane(routes) if routes.program.steps.get(first_region)
                .is_some_and(|part| matches!(part.runner, RegionTarget::Device(_)))
        ) {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "region #{first_region} is not a Device region in this lane. Use a Device region index from the session plan"
                ),
            });
        }
        Ok(())
    }

    pub(super) fn fixed_sequence_at(
        &mut self,
        first_region: usize,
    ) -> Result<Option<&mut FixedSequence>> {
        self.require_device_region(first_region)?;
        Ok(self
            .device
            .fixed_sequences
            .as_mut()
            .and_then(|sequences| sequences.starts.get_mut(&first_region)))
    }

    /// Run with the same input validation and output order as the session.
    pub fn run(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>> {
        self.plan
            .run_inputs(RegionInputs::Tensors(inputs), Some(&mut self.device))
    }

    /// Admit Native workspace and check Device scratch requirements on
    /// this lane's own stream without submitting graph work.
    pub fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<crate::WorkspacePreparationReport> {
        self.plan
            .prepare_with_device_bindings(inputs, bindings, Some(&mut self.device))
    }

    /// Run with the session's persistent bindings and this lane's workspace.
    /// Routed plans borrow the original bindings only through completion.
    pub fn run_with_device_bindings(
        &mut self,
        inputs: RegionInputs<'_>,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<crate::DeviceBindingOutputs> {
        self.plan
            .run_bound(inputs, bindings, Some(&mut self.device))
    }

    /// Run with the same compact terminal writes as
    /// [`crate::InferenceSession::run_host_inputs_with_retained_kv_tails`].
    /// The lane can retain private Device workspaces and recordings. The
    /// original Host history and draft output loans expire on return.
    pub fn run_host_inputs_with_retained_kv_tails(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
    ) -> Result<crate::DeviceBindingOutputs> {
        self.plan.run_with_caller_sized_kv_tails(
            inputs,
            bindings,
            pairs,
            positions,
            true,
            Some(&mut self.device),
        )
    }

    /// Use the session's external binding contract with this lane's Device
    /// stream, workspace and captures. Caller bindings last for this run only.
    ///
    /// # Safety
    /// The caller must satisfy the ownership, completion and alias guarantees
    /// of [`crate::InferenceSession::run_with_external_tensor_bindings`].
    pub unsafe fn run_with_external_tensor_bindings(
        &mut self,
        inputs: RegionInputs<'_>,
        external: &mut [crate::ExternalTensorBinding<'_>],
    ) -> Result<(
        crate::DeviceBindingOutputs,
        Vec<crate::DeviceBindingTransferStats>,
    )> {
        // SAFETY: the same checked invocation borrows all caller bindings.
        unsafe {
            self.plan
                .run_external(inputs, external, Some(&mut self.device))
        }
    }

    /// Borrow Host bytes for this invocation only.
    pub fn run_host_inputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.plan
            .run_inputs(RegionInputs::Host(inputs), Some(&mut self.device))
    }

    /// Loan aligned inputs to synchronous Host regions for this invocation.
    /// Compiled Device regions upload into private ports, including on replay.
    pub fn run_scoped_host_inputs(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.plan
            .run_inputs(RegionInputs::ScopedHost(inputs), Some(&mut self.device))
    }
}

impl crate::InferenceSession {
    /// Borrow this session on the calling thread. Device streams open lazily
    /// after input validation. A certified Device batch can reuse fixed
    /// bindings automatically without extending its eager submission span.
    /// Eligible fixed batches record once on their next run after warming.
    /// Use `SessionExecutionLane::enable_fixed_sequence_reuse` before
    /// recording to keep fixed bindings without capture.
    pub fn execution_lane(&mut self) -> SessionExecutionLane<'_> {
        SessionExecutionLane::new(&mut self.exec)
    }

    /// Prepare verification and borrow both contexts on this thread, in
    /// (primary, verify) order. Each lane retains only its own Device ports,
    /// scratch loans and recordings. Interleave calls on the two lanes to
    /// keep both sets of addresses stable across steps.
    pub fn execution_lanes_with_verify(
        &mut self,
    ) -> Result<(SessionExecutionLane<'_>, SessionExecutionLane<'_>)> {
        self.enable_verify_sibling()?;
        let verify = self
            .verify_exec
            .as_deref_mut()
            .expect("prepared verify context");
        Ok((
            SessionExecutionLane::new(&mut self.exec),
            SessionExecutionLane::new(verify),
        ))
    }

    /// Read one prepared assignment without parsing the placement report.
    /// When no source partition plan exists, index zero describes the selected
    /// executor. A present but empty plan has no assignments.
    pub fn execution_region(&self, index: usize) -> Option<ExecutionRegion<'_>> {
        if let Some(routes) = self.exec.routing() {
            let partition = routes.program.plan.partitions.get(index)?;
            return Some(ExecutionRegion {
                provider: routes.program.providers.get(&partition.ep)?.name(),
                device: partition.device,
                source_nodes: Some(partition.nodes.len()),
            });
        }
        let executor = self.exec.single()?;
        (index == 0).then(|| ExecutionRegion {
            provider: executor.provider().name(),
            device: executor.device_id(),
            source_nodes: None,
        })
    }

    /// Source placement for a region plan, including a full Device cover.
    /// A selected executor without a source cover returns `None`.
    pub fn heterogeneous_plan(&self) -> Option<&HeterogeneousPlan> {
        self.exec.routing().map(|routes| &*routes.program.plan)
    }

    /// Compile a complete cover on a governed strict Device plugin and
    /// optional Host regions. With no Host offers, every node must run on
    /// the Device. With `None`, the Device provider offers the remaining
    /// regions. Otherwise it must admit each proposed Device region exactly,
    /// without regrouping, before any region compiles. The Host and Device
    /// regions must cover the source once and remain schedulable.
    /// With exact cuts or supplied Host regions, symbolic extents and their
    /// relations may stay private to a region. Every exposed port still
    /// requires fixed geometry.
    /// `scratch_bytes_per_region` bounds each dynamic region's scratch requests
    /// on every invocation, including loans reused by an execution lane.
    ///
    /// # Safety
    /// The configured Device plugin must preserve earlier ComputeInfos across
    /// subsequent GetCapability and Compile callbacks, including failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit covers supply both providers, source boundaries, and workspace limits"
    )]
    pub unsafe fn from_selected_device_regions(
        graph: &Graph,
        weights: &Arc<WeightStore>,
        host: Arc<dyn ExecutionProvider>,
        host_offers: Vec<SourceRegionClaim>,
        device: Arc<crate::PluginExecutionProvider>,
        device_regions: Option<&[&[NodeId]]>,
        scratch_bytes_per_region: usize,
        limits: &OnnxLoadLimits,
    ) -> Result<Self> {
        let (providers, device_id) = SessionPlan::device_cover_providers(
            host.clone(),
            device.clone(),
            device.as_ref(),
            DeviceCoverPolicy::SuppliedHostCompiler,
        )?;
        validate_region_source(graph, &providers, limits)?;
        let needs_cut_geometry_proof = if (device_regions.is_some() || !host_offers.is_empty())
            && !device.spec().contract().uses_symbolic_geometry()
        {
            validate_device_source(graph, &device)?.needs_cut_proof()
        } else {
            validate_execution_subset(graph)?;
            false
        };
        let cache = source_view_cache(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let host_boundary = OrtGraphView::new(&view);
        if let Some(invalid) = host_offers
            .iter()
            .find(|offer| !host_boundary.classify_boundary(offer).is_exact())
        {
            return Err(SessionError::Internal(format!(
                "selected Host region {:?} does not have the exact source boundary; query a new offer on this graph before compiling",
                invalid.node_ids,
            )));
        }
        let partitions = selected_host_partitions(
            &providers,
            host_offers
                .into_iter()
                .map(|offer| (EpId(0), offer))
                .collect(),
        )?;
        let retained: Vec<_> = partitions
            .iter()
            .map(|part| part.nodes.as_slice())
            .collect();
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let proposed = match device_regions {
            Some(requested) => Some(Self::exact_device_claims(&view, &retained, requested)?),
            None if needs_cut_geometry_proof => {
                Some(crate::plugin_provider::propose_remaining_device_regions(
                    &host_boundary,
                    &retained,
                )?)
            }
            None => None,
        };
        let offers = match proposed {
            None => device.strict_device_cover_offers(graph, &resolver, &retained)?,
            Some(claims) => {
                if needs_cut_geometry_proof {
                    validate_device_host_cut_shapes(graph, &partitions, claims.iter())?;
                }
                device.strict_exact_device_offers(graph, &resolver, claims)?
            }
        };
        if offers.is_empty() {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: "the strict Device plugin offered none of the remaining regions; choose a different complete cover".into(),
            });
        }
        // SAFETY: the caller certifies repeated Compile on this exact provider.
        let execution = unsafe {
            SessionPlan::compile_cover(
                &RegionSource::Borrowed(graph),
                weights,
                &providers,
                &host,
                device_id,
                partitions,
                DeviceSelection::Batch {
                    offers,
                    automatic: None,
                },
                scratch_bytes_per_region,
                &DeviceBuild::explicit(limits),
            )?
            .ok_or_else(|| SessionError::Internal(
                "an explicit Device cover was unexpectedly declined; supply a complete compatible cover".into(),
            ))?
        };
        Ok(Self::from_region_plan(execution))
    }

    pub(super) fn exact_device_claims(
        view: &nxrt_ir::GraphView<'_>,
        host_regions: &[&[NodeId]],
        device_regions: &[&[NodeId]],
    ) -> Result<Vec<SourceRegionClaim>> {
        let invalid = |reason| SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: reason,
        };
        if device_regions.is_empty() {
            return Err(invalid(
                "select at least one Device region for an exact mixed cover".into(),
            ));
        }

        let mut owners = HashMap::with_capacity(view.graph().num_nodes());
        for (kind, regions) in [("Host", host_regions), ("Device", device_regions)] {
            for (index, region) in regions.iter().enumerate() {
                if region.is_empty() {
                    return Err(invalid(format!(
                        "proposed {kind} region #{index} has no source nodes; supply a nonempty cut"
                    )));
                }
                for &node in *region {
                    if view.node_index(node).is_none() {
                        return Err(invalid(format!(
                            "proposed {kind} region #{index} names absent source node #{}; select nodes from the supplied graph",
                            node.0,
                        )));
                    }
                    if let Some((other_kind, other_index)) = owners.insert(node, (kind, index)) {
                        return Err(invalid(format!(
                            "source node #{} appears more than once in the proposed cover ({other_kind} region #{other_index}, {kind} region #{index}); select disjoint cuts",
                            node.0,
                        )));
                    }
                }
            }
        }
        if let Some(node) = view
            .graph()
            .nodes()
            .keys()
            .find(|node| !owners.contains_key(node))
        {
            return Err(invalid(format!(
                "the proposed mixed cover does not cover source node #{}; include it in a Host or Device region",
                node.0,
            )));
        }
        if !OrtGraphView::new(view).source_regions_are_schedulable(
            host_regions
                .iter()
                .copied()
                .chain(device_regions.iter().copied()),
        ) {
            return Err(invalid(
                "the proposed mixed regions form a cycle when treated as indivisible cuts; choose convex cuts that can execute in dependency order".into(),
            ));
        }
        Ok(device_regions
            .iter()
            .map(|region| {
                let mut nodes: Vec<_> = region
                    .iter()
                    .map(|&id| view.node_index(id).expect("validated region member"))
                    .collect();
                nodes.sort_unstable_by_key(|index| index.as_usize());
                let members: HashSet<_> = nodes.iter().copied().collect();
                SourceRegionClaim::from_membership(view, &nodes, |node| members.contains(&node))
            })
            .collect())
    }

    /// Opt in to Device-first placement: prefer a whole Device program,
    /// otherwise use closed Host offers for the remaining nodes. Return
    /// `None` without compiling if the source is outside the static subset
    /// or the search cannot complete a cover with at least one Device region.
    ///
    /// # Safety
    /// The configured Device plugin must preserve earlier ComputeInfos across
    /// subsequent GetCapability and Compile callbacks, including failure.
    pub unsafe fn try_from_device_regions(
        graph: &Graph,
        weights: &Arc<WeightStore>,
        host: Arc<dyn ExecutionProvider>,
        device: Arc<crate::PluginExecutionProvider>,
        scratch_bytes_per_region: usize,
        limits: &OnnxLoadLimits,
    ) -> Result<Option<Self>> {
        // SAFETY: this public entry point supplies the same repeated-Compile
        // authorization as the session integration.
        let execution = unsafe {
            SessionPlan::build_automatic_for_session(
                RegionSource::Borrowed(graph),
                weights,
                host,
                device,
                scratch_bytes_per_region,
                &DeviceBuild::explicit(limits),
                DeviceCoverPolicy::SuppliedHostCompiler,
                DeviceSearch::Probe,
            )?
        };
        Ok(execution.map(Self::from_region_plan))
    }
}
