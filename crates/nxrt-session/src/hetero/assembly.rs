//! Compile Native regions and assemble the selected program.

use super::*;

pub(super) struct BuiltRegion {
    pub(super) executor: Executor,
    pub(super) inputs: Vec<(ValueId, String)>,
}

impl NativeRegionBuild {
    #[allow(
        clippy::too_many_arguments,
        reason = "A child lends its state scope only for the duration of region preparation"
    )]
    pub(super) fn compile(
        &self,
        graph: &Graph,
        weights: &Arc<WeightStore>,
        partition: &Partition,
        provider: &Arc<dyn ExecutionProvider>,
        offer: Option<&SourceRegionClaim>,
        child: Option<&nxrt_executor::NodeStateScope>,
        host_preparation: &mut Option<nxrt_ir::graph_rewrite::PassContext>,
    ) -> Result<ControlFlow<SessionError, BuiltRegion>> {
        let extraction = match offer {
            None => extract_subgraph(graph, partition),
            Some(offer) => extract_compiled_host_region(
                graph,
                partition,
                offer,
                provider.as_ref(),
                host_preparation.get_or_insert_with(|| {
                    let context = self.preparation.pass_context(weights);
                    if let Some(path) = self.model_path.as_deref() {
                        context.with_model_path(path)
                    } else {
                        context
                    }
                }),
                self.execution_resources.as_ref(),
            )
            .map_err(|error| partition.build_error(graph, provider.name(), error))?,
        };
        let extracted_fallback = self
            .extracted_fallback
            .as_ref()
            .filter(|_| partition.execution == PartitionExecution::Extracted);
        // A compiling facade cannot supply an extracted region's leaf kernels.
        let fallback_ep = extracted_fallback
            .filter(|provider| provider.host_region_compiler().is_none())
            .cloned()
            .or_else(|| self.fallback.clone());
        let native_body = extraction.leaf.is_some();
        let leaf = extraction.leaf.unwrap_or_else(|| provider.clone());
        use crate::executor::RegionBoundary;
        let source = |local, prepared: &Graph| partition.state_source(graph, local, prepared);
        let boundary = match child {
            Some(scope) => RegionBoundary::ChildRegion {
                scope,
                members: &partition.nodes,
                source: &source,
            },
            None => RegionBoundary::CallerProvided,
        };
        let executor = match crate::session_build::build_region(
            extraction.graph,
            Arc::clone(weights),
            leaf,
            self.preparation,
            self.log_growing_symbols,
            crate::executor::BuildEnvironment {
                load_limits: self.limits,
                fallback_ep,
                execution_resources: self.execution_resources.clone(),
                node_state_scope: None,
                shared_weights: self.shared_weights.clone(),
                model_path: self.model_path.clone(),
            },
            boundary,
        ) {
            Ok(executor) => executor,
            // Only an extracted caller-bound port can decline. Do not infer
            // retryability from the public session error after conversion.
            Err(error @ nxrt_executor::RuntimeError::UnsupportedRegionBoundary { .. })
                if partition.is_extracted() =>
            {
                return Ok(ControlFlow::Break(partition.build_error(
                    graph,
                    provider.name(),
                    error.into(),
                )));
            }
            Err(error) => return Err(partition.build_error(graph, provider.name(), error.into())),
        };
        let compiled = executor.graph();
        if native_body {
            if !offer.is_some_and(|claim| preserves_host_ports(graph, claim, compiled))
                || extraction
                    .input_feeds
                    .iter()
                    .any(|(id, name)| compiled.value(*id).name.as_deref() != Some(name.as_str()))
            {
                return Err(SessionError::Internal(format!(
                    "provider '{}' changed the prepared Host ports during optimization. Preserve their identity, order and geometry",
                    provider.name()
                )));
            }
            executor.validate_routed_host_program(self.execution_resources.as_ref())?;
        } else if compiled.outputs().len() != partition.outputs.len()
            || compiled
                .outputs()
                .iter()
                .zip(&partition.outputs)
                .any(|(&id, &source)| {
                    compiled.value(id).name.as_deref() != Some(subgraph_value_name(source).as_str())
                })
        {
            return Err(SessionError::Internal(format!(
                "provider '{}' changed the ordered region outputs. Preserve the extracted ports during compilation",
                provider.name()
            )));
        }
        Ok(ControlFlow::Continue(BuiltRegion {
            executor,
            inputs: extraction.input_feeds,
        }))
    }
}

impl SessionPlan {
    #[cfg(test)]
    pub(crate) fn build(
        plan: HeterogeneousPlan,
        graph: &Graph,
        weights: &Arc<WeightStore>,
        providers: &[ProviderPlacement],
        memory_owner: &Arc<dyn ExecutionProvider>,
        execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
        limits: &OnnxLoadLimits,
    ) -> Result<Self> {
        RegionPlanBuilder {
            weights,
            providers,
            memory_owner,
            execution_resources,
            log_growing_symbols: false,
            preparation: crate::PreparationOptions::Fixed,
            limits,
            shared_weights: None,
        }
        .build(plan, graph)
    }
}

/// The allocation owner can differ from every private compiler. Keep the
/// selected providers, grants and source authority together until binding.
pub(crate) struct RegionPlanBuilder<'a> {
    pub weights: &'a Arc<WeightStore>,
    pub providers: &'a [ProviderPlacement],
    pub memory_owner: &'a Arc<dyn ExecutionProvider>,
    pub execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    pub log_growing_symbols: bool,
    pub preparation: crate::PreparationOptions,
    pub limits: &'a OnnxLoadLimits,
    pub shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
}

/// Only a provisional selection may decline its extracted boundaries.
/// Compiled Device calls have already bound their initializer grants.
pub(super) enum RegionBindings<'a> {
    Assigned,
    Child {
        scope: &'a nxrt_executor::NodeStateScope,
        provisional: bool,
    },
    Candidate {
        extracted_fallback: Option<&'a Arc<dyn ExecutionProvider>>,
    },
    CompiledDevice {
        kernels: Vec<nxrt_ep_api::abi::PluginCompiledKernel>,
        scratch_bytes: usize,
    },
}

impl RegionPlanBuilder<'_> {
    pub(crate) fn build<'g>(
        self,
        plan: HeterogeneousPlan,
        source: impl Into<RegionSource<'g>>,
    ) -> Result<SessionPlan> {
        self.bind_native(plan, source, RegionBindings::Assigned)?
            .ok_or_else(|| {
                SessionError::Internal("a selected region plan declined during binding".into())
            })
    }

    pub(crate) fn try_candidate<'g>(
        self,
        plan: HeterogeneousPlan,
        source: impl Into<RegionSource<'g>>,
        extracted_fallback: Option<&Arc<dyn ExecutionProvider>>,
    ) -> Result<Option<SessionPlan>> {
        self.bind_native(
            plan,
            source,
            RegionBindings::Candidate { extracted_fallback },
        )
    }

    pub(crate) fn bind_child(
        self,
        plan: HeterogeneousPlan,
        graph: &Arc<Graph>,
        scope: &nxrt_executor::NodeStateScope,
        provisional: bool,
    ) -> Result<Option<SessionPlan>> {
        if !scope.child_needs_state_projection(|node| plan.node_placement.contains_key(&node))? {
            let result = if provisional {
                self.try_candidate(plan, graph, None)?
            } else {
                Some(self.build(plan, graph)?)
            };
            if let Some(session) = &result {
                session.require_stateless_regions()?;
            }
            return Ok(result);
        }
        if plan
            .legalized_graph
            .as_ref()
            .is_some_and(|source| !Arc::ptr_eq(source, graph))
            || plan.partitions.iter().any(|part| !part.is_extracted())
        {
            return Err(SessionError::UnsupportedExecutionState {
                reason: "mutable child state needs an unchanged source graph and extracted regions. Keep the body on its original provider".into(),
            });
        }
        self.bind_native(plan, graph, RegionBindings::Child { scope, provisional })
    }

    fn bind_native<'g>(
        mut self,
        plan: HeterogeneousPlan,
        source: impl Into<RegionSource<'g>>,
        bindings: RegionBindings<'_>,
    ) -> Result<Option<SessionPlan>> {
        self.preparation = plan.host_preparation.unwrap_or(self.preparation);
        self.execution_resources = self
            .execution_resources
            .as_ref()
            .map(|resources| {
                resources.bind_initializer_sources(self.weights.retained_external_mappings())
            })
            .transpose()?;
        let graph = plan
            .legalized_graph
            .clone()
            .unwrap_or_else(|| source.into().retain());
        self.assemble(plan, graph, bindings)
    }

    pub(super) fn assemble(
        self,
        plan: HeterogeneousPlan,
        graph: Arc<Graph>,
        bindings: RegionBindings<'_>,
    ) -> Result<Option<SessionPlan>> {
        let Self {
            weights,
            providers,
            memory_owner,
            execution_resources,
            log_growing_symbols,
            preparation,
            limits,
            shared_weights,
        } = self;
        let (child, provisional) = match &bindings {
            RegionBindings::Child { scope, provisional } => (Some(*scope), *provisional),
            _ => (None, matches!(bindings, RegionBindings::Candidate { .. })),
        };
        let (extracted_fallback, device_kernels, device_scratch_bytes) = match bindings {
            RegionBindings::CompiledDevice {
                kernels,
                scratch_bytes,
            } => (None, kernels, scratch_bytes),
            RegionBindings::Assigned | RegionBindings::Child { .. } => (None, Vec::new(), 0),
            RegionBindings::Candidate { extracted_fallback } => (extracted_fallback, Vec::new(), 0),
        };
        if plan
            .host_offer_weights
            .as_ref()
            .is_some_and(|owner| !owner.ptr_eq(&Arc::downgrade(weights)))
        {
            return Err(SessionError::Internal(
                "selected Host cover no longer uses the initializer store from discovery; execute with the original store or query new offers".into(),
            ));
        }
        let provider_by_ep: HashMap<EpId, Arc<dyn ExecutionProvider>> = providers
            .iter()
            .map(|slot| {
                // Use the exact offer issuer. Allocation ownership is unchanged.
                let provider = plan.host_execution_provider(slot.ep, &slot.provider)?;
                Ok((slot.ep, Arc::clone(provider)))
            })
            .collect::<Result<_>>()?;

        if device_kernels.is_empty()
            && plan
                .partitions
                .iter()
                .any(|part| matches!(part.execution, PartitionExecution::CompiledHost(_)))
            && let Some(placement_summary) =
                host_exclusive_conflict(&plan.partitions, |ep| provider_by_ep.get(&ep))
        {
            return Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary });
        }

        for &(from, to) in plan.shared_host_boundaries.iter() {
            if !provider_by_ep
                .get(&from)
                .zip(provider_by_ep.get(&to))
                .is_some_and(|(from, to)| shares_host_boundary(from, to))
            {
                return Err(SessionError::Internal(format!(
                    "Host boundary sharing between EpId({}) and EpId({}) lost its allocator proof; replan with the configured provider instances",
                    from.0, to.0,
                )));
            }
        }

        let transfers = plan.resolve_transfers(&graph)?;
        // The owner can be a separate authority even on an all-Device plan.
        // A compiler's domain alone does not admit the session's output copies.
        if let Some(resources) = &execution_resources {
            resources.validate_provider(memory_owner.as_ref())?;
        }
        let host_output_allocator = crate::HostTensorAllocator::new(memory_owner.clone())?;
        // Consume each slot exactly once, before compiling any Host region.
        let mut device_kernels: Vec<_> = device_kernels.into_iter().map(Some).collect();
        let bound_partitions = plan
            .partitions
            .iter()
            .map(|part| {
                let provider = provider_by_ep.get(&part.ep).ok_or_else(|| {
                    SessionError::Internal(format!(
                        "heterogeneous plan references missing EpId({}); rebuild the cover with the configured providers",
                        part.ep.0,
                    ))
                })?;
                // Check every participant before the first Host Compile. An
                // unused fallback need not join the caller's resource domain.
                if let Some(resources) = &execution_resources {
                    resources.validate_provider(provider.as_ref())?;
                }
                if let PartitionExecution::CompiledHost(offer) = &part.execution
                    && (plan.host_offer_weights.is_none() || offer.source.is_none())
                {
                    return Err(SessionError::Internal(
                        "Host candidate has no bound discovery context; execute the selected cover after resource admission".into(),
                    ));
                }
                let device = match &part.execution {
                    PartitionExecution::CompiledDevice(_, DeviceRegionInputs::Bound(slot, inputs)) => {
                        let kernel = device_kernels.get_mut(slot.0).and_then(Option::take).ok_or_else(|| {
                            SessionError::Internal(format!(
                                "selected Device region {:?} has no unique compiled kernel at slot {}. Use the original InferenceSession or recompile the complete cover",
                                part.nodes, slot.0
                            ))
                        })?;
                        Some((inputs.as_ref(), kernel))
                    }
                    PartitionExecution::CompiledDevice(_, DeviceRegionInputs::Admitted(_)) => {
                        return Err(SessionError::Internal(
                            "selected Device regions need their compiled runtime. Compile the selected cover before execution".into(),
                        ));
                    }
                    PartitionExecution::CompiledHost(_) | PartitionExecution::Extracted => None,
                };
                Ok((provider, part.selected_source_offer(&graph, provider)?, device))
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(extra) = device_kernels.iter().position(Option::is_some) {
            return Err(SessionError::Internal(format!(
                "Device compiler returned an unclaimed kernel at slot {extra}. Return exactly one kernel per selected region in offer order"
            )));
        }

        let has_compiled_regions = plan
            .partitions
            .iter()
            .any(|part| part.execution != PartitionExecution::Extracted);
        let build = NativeRegionBuild {
            preparation,
            log_growing_symbols,
            limits: *limits,
            model_path: plan.host_model_path.clone(),
            execution_resources,
            shared_weights,
            // Verification can only need this extra owner when a source
            // partition still has to be extracted. Closed regions have
            // already selected all their providers.
            extracted_fallback: extracted_fallback
                .filter(|_| plan.partitions.iter().any(Partition::is_extracted))
                .cloned(),
            fallback: providers
                .iter()
                .find(|entry| {
                    entry.provider.device_type() == DeviceType::Cpu
                        && (!has_compiled_regions
                            || entry.provider.host_region_compiler().is_none())
                })
                .map(|entry| Arc::clone(&entry.provider)),
        };
        let mut host_preparation = None;
        let mut build_native = |partition: &Partition,
                                provider: &Arc<dyn ExecutionProvider>,
                                offer: Option<&SourceRegionClaim>| {
            match build.compile(
                &graph,
                weights,
                partition,
                provider,
                offer,
                child,
                &mut host_preparation,
            )? {
                ControlFlow::Continue(region) => Ok(Some(region)),
                ControlFlow::Break(error) if provisional => {
                    tracing::trace!(%error, "declining provisional extracted boundary");
                    Ok(None)
                }
                ControlFlow::Break(error) => Err(error),
            }
        };
        // Check every tentative boundary before the first Host Compile.
        // An all-extracted plan can bind in a single pass without staging.
        let preflight = provisional && has_compiled_regions;
        let mut extracted = Vec::new();
        if preflight {
            for (partition, (provider, offer, _)) in plan.partitions.iter().zip(&bound_partitions) {
                if partition.is_extracted() {
                    let Some(region) = build_native(partition, provider, *offer)? else {
                        return Ok(None);
                    };
                    extracted.push(region);
                }
            }
        }
        let mut extracted = extracted.into_iter();

        let mut slots = RegionSlots::default();
        let mut native = smallvec::SmallVec::<Executor, 1>::with_capacity(
            plan.partitions.len().saturating_sub(device_kernels.len()),
        );
        let mut steps = Vec::with_capacity(plan.partitions.len());
        let mut device_disposition = None;
        for (index, (partition, (provider, offer, device))) in
            plan.partitions.iter().zip(bound_partitions).enumerate()
        {
            if let Some((inputs, kernel)) = device {
                let disposition = if kernel.supports_device_stream() {
                    PluginOutputDisposition::Resident
                } else {
                    PluginOutputDisposition::Host
                };
                if *device_disposition.get_or_insert(disposition) != disposition {
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "Device region {index} changed the submission lane's stream capability. Compile all Device regions on one runtime"
                        ),
                    });
                }
                let dispositions = vec![disposition; partition.outputs.len()];
                let input_feeds = inputs
                    .iter()
                    .map(|&value| {
                        RegionInput::plan(
                            &graph,
                            &plan,
                            &transfers,
                            &mut slots,
                            partition,
                            value,
                            subgraph_value_name(value),
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                if disposition == PluginOutputDisposition::Host
                    && let Some(feed) = input_feeds
                        .iter()
                        .find(|feed| matches!(feed.source, InputSource::Resident(_)))
                {
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "Device region {index} input '{}' requires a resident Device value. Select a stream-aware plugin or use a Host boundary",
                            feed.name
                        ),
                    });
                }
                steps.push(RegionStep {
                    ep: partition.ep,
                    input_feeds,
                    output_slots: slots.outputs(&partition.outputs, partition.ep),
                    string_slots: Box::default(),
                    release_after: Vec::new(),
                    runner: RegionTarget::Device(DeviceCall {
                        invocation: kernel.prepare_device_invocation(&dispositions)?,
                        ports: DevicePorts::new(index, disposition),
                        max_calls: 1,
                        independent_cpu: 0,
                    }),
                });
                continue;
            }
            let BuiltRegion {
                executor,
                inputs: input_feeds,
            } = if preflight && partition.is_extracted() {
                extracted
                    .next()
                    .expect("extracted regions follow plan order")
            } else {
                let Some(region) = build_native(partition, provider, offer)? else {
                    return Ok(None);
                };
                region
            };
            steps.push(RegionStep {
                ep: partition.ep,
                input_feeds: input_feeds
                    .into_iter()
                    .map(|(value, name)| {
                        RegionInput::plan(
                            &graph, &plan, &transfers, &mut slots, partition, value, name,
                        )
                    })
                    .collect::<Result<_>>()?,
                output_slots: slots.outputs(&partition.outputs, partition.ep),
                string_slots: partition
                    .outputs
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &value)| {
                        (graph.value(value).dtype() == DataType::String).then_some(i)
                    })
                    .collect(),
                runner: {
                    let index = NativeRegionId(native.len());
                    native.push(executor);
                    RegionTarget::Native(index)
                },
                release_after: Vec::new(),
            });
        }

        let outputs = plan_outputs(&graph, &plan.partitions, &steps, &slots)?;
        let layouts = BoundaryLayouts::plan(&graph, &plan.partitions, &steps, slots.len())?;
        if device_disposition == Some(PluginOutputDisposition::Host) {
            plan_inline_destinations(&mut steps);
        }
        let fixed_ports = plan_releases(&outputs, &plan.partitions, &mut steps);
        if device_disposition == Some(PluginOutputDisposition::Resident) {
            plan_fixed_spans(&plan.partitions, &mut steps);
            plan_device_submissions(&plan, &mut steps, &native);
        }
        let program = Arc::new(RegionProgram {
            fixed_ports,
            resident_count: slots.len(),
            #[cfg(test)]
            slots,
            inputs: TensorInputPlan::new(&graph),
            boundary_ports: Default::default(),
            shared: SharedBoundaryPlan::plan(&graph, &plan, &provider_by_ep, &steps, &layouts)?,
            layouts,
            build,
            outputs,
            device_runtimes: RegionProgram::index_device_runtimes(&steps),
            placement_report: placement_summary(&plan, &graph, providers),
            graph,
            weights: Arc::clone(weights),
            plan: ProgramPlan::Execution(plan),
            // A Device cover keeps the session-facing allocator on Host.
            primary: providers.first().map(|slot| slot.ep),
            providers: provider_by_ep,
            steps,
            device_scratch_bytes,
        });
        let routes = RegionRouting::new(program, &native, host_output_allocator)?;
        eprintln!(
            "[onnx-genai-info] heterogeneous placement: {}",
            routes.placement_report()
        );
        Ok(Some(SessionPlan::routed(native, routes)))
    }
}
