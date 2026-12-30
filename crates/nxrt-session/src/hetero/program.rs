//! Share the immutable program and retain independent routing state for each context.

use super::*;

/// Validated placement and immutable port and release schedules. A Device
/// invocation is stateless and owns its compiled runtime. Each execution
/// context supplies its own stream, storage, validation and publication.
pub(super) struct RegionProgram {
    pub(super) resident_count: usize,
    pub(super) layouts: BoundaryLayouts,
    #[cfg(test)]
    pub(super) slots: RegionSlots,
    pub(super) graph: Arc<Graph>,
    pub(super) inputs: TensorInputPlan,
    pub(super) boundary_ports: std::sync::OnceLock<BoundaryPorts>,
    pub(super) weights: Arc<WeightStore>,
    pub(super) plan: ProgramPlan,
    pub(super) primary: Option<EpId>,
    pub(super) providers: HashMap<EpId, Arc<dyn ExecutionProvider>>,
    pub(super) steps: Vec<RegionStep>,
    pub(super) fixed_ports: FixedPorts,
    pub(super) outputs: Box<[OutputSlot]>,
    // First call per distinct runtime, in execution order. Sibling contexts
    // share these indices but never a cached health result.
    pub(super) device_runtimes: smallvec::SmallVec<usize, 1>,
    pub(super) placement_report: String,
    pub(super) device_scratch_bytes: usize,
    pub(super) build: NativeRegionBuild,
    pub(super) shared: SharedBoundaryPlan,
}

/// A priced session and its verification sibling share the same immutable
/// cuts. The report owns the compiled plan once placement is published.
pub(super) enum ProgramPlan {
    Execution(HeterogeneousPlan),
    Reported(crate::PlacementPlan),
}

impl std::ops::Deref for ProgramPlan {
    type Target = HeterogeneousPlan;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Execution(plan) => plan,
            Self::Reported(report) => &report.heterogeneous,
        }
    }
}

impl RegionProgram {
    pub(super) fn index_device_runtimes(steps: &[RegionStep]) -> smallvec::SmallVec<usize, 1> {
        let mut first = smallvec::SmallVec::<usize, 1>::new();
        for (index, step) in steps.iter().enumerate() {
            let RegionTarget::Device(call) = &step.runner else {
                continue;
            };
            if !first.iter().any(|&prior| {
                call.invocation
                    .shares_runtime_with(&steps[prior].device_call().invocation)
            }) {
                first.push(index);
            }
        }
        first
    }

    pub(super) fn first_device(&self) -> Option<usize> {
        self.device_runtimes.first().copied()
    }

    fn native_steps(&self) -> impl Iterator<Item = (&Partition, &RegionStep, NativeRegionId)> {
        self.plan
            .partitions
            .iter()
            .zip(&self.steps)
            .filter_map(|(source, step)| match step.runner {
                RegionTarget::Native(index) => Some((source, step, index)),
                RegionTarget::Device(_) => None,
            })
    }
}

/// The mapping is local to one selected program. Opaque Device steps
/// contribute no Native executor and must not shift Native indices.
pub(super) struct MappedRegion<'a> {
    pub(super) program: &'a RegionProgram,
    pub(super) partition: &'a Partition,
    pub(super) step: &'a RegionStep,
}

impl RegionRouting {
    /// Match each executor to its source before using it. State access and
    /// verification must agree even when the program has no Native steps.
    pub(super) fn fold_native<'a, R, T>(
        routes: Option<&'a Self>,
        native: impl Iterator<Item = R>,
        mut value: T,
        mut apply: impl FnMut(T, usize, R, Option<MappedRegion<'a>>) -> Result<T>,
    ) -> Result<T> {
        if routes.is_some_and(|r| r.program.steps.len() != r.program.plan.partitions.len()) {
            return Err(SessionError::Internal(
                "region steps no longer match the selected partitions. Rebuild the session".into(),
            ));
        }
        let mut mapping = routes.map(|r| (&*r.program, r.program.native_steps()));
        for (index, region) in native.enumerate() {
            let source = if let Some((program, steps)) = &mut mapping {
                let Some((partition, step, _)) = steps.next().filter(|(_, _, id)| id.0 == index)
                else {
                    return Err(SessionError::Internal(format!(
                        "region program has no matching source for Native executor {index}. Rebuild the session"
                    )));
                };
                Some(MappedRegion {
                    program,
                    partition,
                    step,
                })
            } else {
                None
            };
            value = apply(value, index, region, source)?;
        }
        if mapping.is_some_and(|(_, mut steps)| steps.next().is_some()) {
            return Err(SessionError::Internal(
                "region program is missing Native executors. Rebuild the session".into(),
            ));
        }
        Ok(value)
    }
}

/// Keep the exact compiler policy, fallback and resource authority of
/// the selected cover. Never run placement again for a verify context.
pub(super) struct NativeRegionBuild {
    pub(super) model_path: Option<PathBuf>,
    pub(super) limits: OnnxLoadLimits,
    pub(super) preparation: crate::PreparationOptions,
    pub(super) log_growing_symbols: bool,
    pub(super) execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    pub(super) shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    pub(super) extracted_fallback: Option<Arc<dyn ExecutionProvider>>,
    pub(super) fallback: Option<Arc<dyn ExecutionProvider>>,
}

/// Mutable resources for one execution context. In particular an alias
/// authorization belongs to the exact writer that approved it.
pub(crate) struct RegionRouting {
    pub(super) program: Arc<RegionProgram>,
    pub(crate) instance: nxrt_ep_api::executor_artifacts::ExecutorInstanceId,
    pub(crate) workspace_locations: std::sync::OnceLock<Box<[String]>>,
    pub(super) transfers: TransferRecovery,
    pub(super) inputs: SuppliedHostInputs,
    pub(super) private_feed: Option<(NativeRegionId, ValueId)>,
    // Authorizations belong to this exact compiled writer, never its sibling.
    pub(super) persistent_aliases: HashSet<(ValueId, ValueId)>,
    // Only port identities and empty binding capacity survive a call.
    pub(super) scratch_bindings: HostBindings<'static>,
    pub(crate) boundary_memory: Option<Box<residents::BoundaryTracker>>,
    pub(super) scratch_values: residents::ResidentScratch,
    // The session-facing owner can differ from every private compiler.
    pub(crate) host_output_allocator: crate::HostTensorAllocator,
    pub(super) leases: BoundaryLeases,
    // Stays set after failed retirement, even if a prefix was restored.
    pub(crate) private_arena: bool,
    pub(super) last_transfer_count: usize,
    #[cfg(test)]
    pub(super) last_release_counts: Vec<usize>,
}

impl RegionRouting {
    pub(crate) fn publish_placement(
        &mut self,
        prepared: crate::placement::PreparedPlacement,
    ) -> Result<()> {
        let Some(program) = Arc::get_mut(&mut self.program) else {
            return Err(SessionError::Internal(
                "region program was shared before placement publication. Publish the plan before creating verification contexts".into(),
            ));
        };
        let ProgramPlan::Execution(plan) = &mut program.plan else {
            return Err(SessionError::Internal(
                "region program already has a placement report. Publish placement only once".into(),
            ));
        };
        program.plan = ProgramPlan::Reported(prepared.bind(plan)?);
        Ok(())
    }

    pub(crate) fn placement_plan(&self) -> Option<&crate::PlacementPlan> {
        match &self.program.plan {
            ProgramPlan::Execution(_) => None,
            ProgramPlan::Reported(report) => Some(report),
        }
    }

    /// Device invocation admission already proved an empty inventory.
    /// Only extracted ports require a translation back to source nodes.
    pub(crate) fn visit_region_states<'a>(
        routes: Option<&Self>,
        native: impl Iterator<Item = nxrt_executor::RegionStateAccess<'a>>,
        visitor: &mut nxrt_executor::StateVisitor<'_>,
    ) -> Result<()> {
        let states = Self::fold_native(
            routes,
            native,
            nxrt_executor::RegionNodeStates::default(),
            |states, index, region, source| {
                let Some(source) = source else {
                    return Ok(states.with_identity(region)?);
                };
                states
                    .with_mapped(region, |local, prepared| {
                        source
                            .partition
                            .state_source(&source.program.graph, local, prepared)
                    })
                    .map_err(|error| SessionError::UnsupportedExecutionState {
                        reason: format!(
                            "Native executor {index} cannot map its semantic state: {error}"
                        ),
                    })
            },
        )?;
        Ok(states.visit(visitor)?)
    }

    /// A single compiled region may still omit unused inputs or forward
    /// outputs outside Compute. Independent invocations cannot route those.
    pub(crate) fn whole_device_kernel(
        &self,
    ) -> Option<(
        &crate::PluginExecutionProvider,
        &nxrt_ep_api::abi::PluginCompiledKernel,
    )> {
        let [part] = self.program.steps.as_slice() else {
            return None;
        };
        let RegionTarget::Device(call) = &part.runner else {
            return None;
        };
        if !part
            .input_feeds
            .iter()
            .all(|f| matches!(f.source, InputSource::External))
            || !part.input_feeds.iter().map(|f| f.value).eq(self
                .program
                .graph
                .inputs()
                .iter()
                .copied())
            || self.program.plan.partitions[0].outputs.as_slice() != self.program.graph.outputs()
        {
            return None;
        }
        let owner = self
            .program
            .providers
            .get(&part.ep)?
            .as_any()?
            .downcast_ref()?;
        Some((owner, call.invocation.kernel()))
    }
}

impl RegionRouting {
    pub(super) fn new(
        program: Arc<RegionProgram>,
        native: &[Executor],
        host_output_allocator: crate::HostTensorAllocator,
    ) -> Result<Self> {
        Ok(Self {
            instance: nxrt_executor::issue_executor_instance_id()?,
            workspace_locations: Default::default(),
            leases: BoundaryLeases::default(),
            private_arena: false,
            transfers: TransferRecovery::default(),
            inputs: program.inputs.arguments(),
            private_feed: program.steps.iter().find_map(|part| {
                let RegionTarget::Native(index) = part.runner else {
                    return None;
                };
                if native[index.0].device_id().is_host_accessible() {
                    return None;
                }
                part.input_feeds
                    .iter()
                    .find(|feed| matches!(feed.source, InputSource::External))
                    .map(|feed| (index, feed.value))
            }),
            persistent_aliases: Default::default(),
            scratch_bindings: Default::default(),
            boundary_memory: None,
            scratch_values: Default::default(),
            host_output_allocator,
            program,
            last_transfer_count: 0,
            #[cfg(test)]
            last_release_counts: Vec::new(),
        })
    }

    pub(crate) fn validate_private_outputs(
        &self,
        native: &[Executor],
        funding: &nxrt_ep_api::resources::ResourceFunding,
    ) -> Result<()> {
        // A pending transfer could keep a private owner past restoration.
        // Every boundary here must be consumed synchronously in place.
        if native.is_empty() {
            return Err(SessionError::UnsupportedModel { reason: "private Host replay needs an owning Native region. Use ordinary execution for a forwarding-only graph".into() });
        }
        if self.program.first_device().is_some()
            || !self.program.plan.transfers.is_empty()
            || self
                .program
                .graph
                .inputs()
                .iter()
                .any(|&v| self.program.graph.is_initializer(v))
            || self.program.graph.outputs().iter().any(|&v| {
                self.program
                    .graph
                    .value(v)
                    .tensor_dtype()
                    .is_none_or(|d| d.bit_size() == 0)
            })
            || native
                .iter()
                .any(|child| child.provider().defers_device_validation())
        {
            return Err(SessionError::UnsupportedModel {
                reason: "private Host replay requires synchronous tensor regions with fixed-width outputs, immutable initializers and no asynchronous transfer owners. Use ordinary session execution for this plan".into(),
            });
        }
        // Replay may replace scratch, never the authority for output copies.
        if !self
            .host_output_allocator
            .host_payload_funding()
            .is_some_and(|proof| funding.matches_host_payload(&proof))
        {
            return Err(SessionError::UnsupportedModel {
                reason: "private output copies require the same Host funding as the region buffers. Bind the session's original Host authority".into(),
            });
        }
        Ok(())
    }

    // A previous failure may belong to a later region or a sibling lane.
    // Reject it before reserving scratch or letting an earlier writer run.
    // This snapshot never substitutes for admission at actual submission.
    pub(crate) fn settle_submissions(&mut self) -> Result<()> {
        self.transfers.settle()?;
        for &index in &self.program.device_runtimes {
            self.program.steps[index]
                .device_call()
                .invocation
                .ensure_not_quarantined()?;
        }
        Ok(())
    }

    pub(crate) fn capture_decline(&self) -> crate::CaptureDeclineReport {
        crate::CaptureDeclineReport::graph(if self.program.first_device().is_some() {
            "Device regions require a retained execution_lane for replay. Run with current feeds and bindings on the lane or run eagerly"
        } else {
            "Routed Native regions require per-call binding and publication. Run this plan eagerly with the same bindings"
        })
    }

    pub(crate) fn warmup_boundaries(&mut self, verify: Option<&mut Self>) -> Result<()> {
        if verify
            .as_ref()
            .is_some_and(|v| !Arc::ptr_eq(&self.program, &v.program))
        {
            return Err(SessionError::Internal(
                "verification boundaries require the original region program".into(),
            ));
        }
        self.program
            .shared
            .warmup(&mut self.leases, verify.map(|v| &mut v.leases))
    }

    pub(crate) fn placement_report(&self) -> &str {
        &self.program.placement_report
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
    pub(crate) fn compiled_host_partition_count(&self) -> usize {
        self.program
            .plan
            .partitions
            .iter()
            .filter(|part| matches!(part.execution, PartitionExecution::CompiledHost(_)))
            .count()
    }

    // A fresh CPU worker replays source operators. Compiled offers may
    // instead own private kernels, resources or state that cannot be cloned.
    pub(crate) fn cpu_worker_source(&self) -> Result<crate::cpu_workers::CpuWorkerSource<'_>> {
        if self.program.plan.partitions.iter().any(|part| {
            !matches!(part.execution, PartitionExecution::Extracted)
                || self.program.providers[&part.ep].device_type() != DeviceType::Cpu
        }) {
            return Err(SessionError::UnsupportedCpuWorkerPlan {
                reason: "CPU workers require extracted CPU regions. Compiled offers and non-CPU providers can own private execution state".into(),
            });
        }
        let build = &self.program.build;
        Ok(crate::cpu_workers::CpuWorkerSource {
            graph: self.graph(),
            load_limits: build.limits,
            execution_resources: build.execution_resources.as_ref(),
        })
    }

    pub(crate) fn weights(&self) -> &Arc<WeightStore> {
        &self.program.weights
    }

    pub(crate) fn graph(&self) -> &Graph {
        &self.program.graph
    }

    pub(super) fn ensure_device_stream(&self, lane: &mut DeviceLane) -> Result<()> {
        if self.program.first_device().is_some() && lane.stream.is_none() {
            lane.stream = self.open_device_stream()?;
        }
        Ok(())
    }

    pub(super) fn open_device_stream(
        &self,
    ) -> Result<Option<nxrt_ep_api::abi::PluginDeviceStream>> {
        let partition = &self.program.steps[self
            .program
            .first_device()
            .expect("selected Device cover has a Device partition")];
        let call = partition.device_call();
        if !call.invocation.kernel().supports_device_stream() {
            return Ok(None);
        }
        call.invocation.open_device_stream().map(Some).map_err(|error| {
            let provider = self.program.providers[&partition.ep].name();
            SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "provider '{provider}' could not open the planned Device stream: {error}; select a stream-capable plugin or use a CPU session"
                ),
            }
        })
    }

    pub(crate) fn primary_device(&self) -> DeviceId {
        self.program
            .primary
            .map_or_else(DeviceId::cpu, |ep| self.program.providers[&ep].device_id())
    }

    #[cfg(test)]
    pub(crate) fn last_transfer_count(&self) -> usize {
        self.last_transfer_count
    }

    #[cfg(test)]
    pub(crate) fn last_release_count(&self, value: ValueId, ep: EpId) -> usize {
        self.program
            .slots
            .get(value, ep)
            .ok()
            .and_then(|slot| self.last_release_counts.get(slot.0))
            .copied()
            .unwrap_or(0)
    }
}
