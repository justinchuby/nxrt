//! Provider-order search after ingress and explicit assignments.
//! Probe whole registrations before combining regions. A rejected candidate
//! can advance the search, but an accepted compile failure is final.
use super::*;
use crate::Provider;
use crate::hetero::{HeterogeneousPlan, PlacementDecision};
use nxrt_executor::selected::CoverageDecline;
use std::borrow::Cow;

pub(super) fn build(
    graph: Arc<Graph>,
    weights: Arc<WeightStore>,
    primary: Provider,
    additional: Vec<Provider>,
    environment: SessionBuildEnvironment,
    try_host_root: bool,
) -> Result<SessionPlan> {
    let selected = &environment.selected;
    let mode = environment.placement_mode;
    let mut source = OrderedHostSource::new(
        &graph,
        &weights,
        &selected.load_limits,
        selected.model_path.as_deref(),
    );
    let requested = 1 + additional.len();
    if mode.hetero_enabled && graph.subgraphs().is_empty() && !mode.preserve_single_opset {
        source = source.with_requested_slots(requested);
    }
    let mut probes: Vec<_> = std::iter::repeat_with(mixed::WholeProbe::default)
        .take(requested)
        .collect();
    let primary_decline = match probe_whole(
        &source,
        std::iter::once(&primary).chain(&additional),
        &environment,
        try_host_root,
        &mut probes,
    )? {
        ControlFlow::Break(plan) => return Ok(plan),
        ControlFlow::Continue(decline) => decline,
    };
    // Whole-graph coverage and partition eligibility are independent.
    // Keep managed strings on the existing primary/host placement path.
    let split_eligible = match crate::hetero::validate_top_level_tensor_graph(&graph) {
        Ok(()) => true,
        Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => false,
        Err(error) => return Err(error),
    };

    if split_eligible && needs_host_string_split(&graph, primary.as_ref()) {
        return mixed::build_prepared(graph, weights, primary, environment);
    }
    let mut coverage = probes[0].coverage.take();
    let searched_cpu = if split_eligible && mode.hetero_enabled {
        let cpu = resolve_cpu_fallback(selected.fallback_ep.as_ref())?;
        let slots = std::iter::once(primary.clone())
            .chain(additional)
            .chain(std::iter::once(cpu.clone()))
            .zip(0_u32..)
            .map(|(provider, id)| ProviderPlacement {
                ep: EpId(id),
                provider,
            })
            .collect::<Vec<_>>();
        let regions = OrderedRegions {
            source: &source,
            slots: &slots,
            cpu: &cpu,
            mode,
            selected,
            probes: &probes,
        };
        if let Some(plan) = regions.search(&mut coverage)? {
            return Ok(plan);
        }
        Some(cpu)
    } else {
        None
    };

    let mut terminal = SessionBuildEnvironment {
        placement_mode: mode.whole(Selection::Automatic),
        selected: environment.selected,
    };
    if let Some(report) = coverage {
        // The primary transaction has drained. Only the replacement compiles.
        let cpu = match searched_cpu {
            Some(cpu) => cpu,
            None => resolve_cpu_fallback(terminal.selected.fallback_ep.as_ref())?,
        };
        return terminal.replace_declined(graph, weights, cpu, report);
    }
    let cpu = terminal
        .selected
        .fallback_ep
        .take()
        .ok_or(primary_decline)?;
    if let Some(exec) = terminal.probe_root(try_host_root, &graph, &weights, &cpu)? {
        return Ok(exec);
    }
    mixed::build_terminal_candidate(
        graph,
        weights,
        ProviderPlacement {
            ep: EpId(requested as u32),
            provider: cpu,
        },
        terminal,
    )
}

fn probe_whole<'a>(
    source: &OrderedHostSource<'_>,
    providers: impl Iterator<Item = &'a Provider>,
    environment: &SessionBuildEnvironment,
    try_host_root: bool,
    probes: &mut [mixed::WholeProbe],
) -> Result<ControlFlow<SessionPlan, SessionError>> {
    let mut primary_decline = None;
    for (index, ep) in providers.enumerate() {
        if let Some(exec) =
            environment.probe_root(try_host_root, source.graph, source.weights, ep)?
        {
            return Ok(ControlFlow::Break(exec));
        }
        let slot = ProviderPlacement {
            ep: EpId(index as u32),
            provider: ep.clone(),
        };
        let mode = environment
            .placement_mode
            .whole(Selection::Ordered(slot.ep));
        // Give each registration its full turn on the immutable source.
        // Once a complete region cover wins, no candidate gets a private
        // mutable graph or a second chance to override the selection.
        if let Some(exec) = mixed::try_build_homogeneous_host_cover(
            source,
            slot,
            mode,
            &environment.selected,
            mixed::HomogeneousHostSearch::PreferWhole,
        )? {
            return Ok(ControlFlow::Break(exec));
        }
        match mixed::build_whole_candidate(
            Arc::clone(source.graph),
            Arc::clone(source.weights),
            Arc::clone(ep),
            SessionBuildEnvironment {
                placement_mode: mode,
                selected: environment.selected.clone(),
            },
            Some(&mut probes[index]),
        ) {
            Ok(exec) => return Ok(ControlFlow::Break(exec)),
            Err(error @ SessionError::OrderedProviderDeclined { .. }) => {
                if index == 0 {
                    primary_decline = Some(error);
                }
            }
            Err(error) => return Err(error),
        }
    }
    let primary_decline = primary_decline.ok_or_else(|| {
        SessionError::Internal("ordered placement did not record the primary decline".into())
    })?;

    Ok(ControlFlow::Continue(primary_decline))
}

fn ordered_closed_region_candidates<'a>(
    graph: &Graph,
    slots: &'a [ProviderPlacement],
    allow_live_functions: bool,
) -> Option<(&'a [ProviderPlacement], &'a ProviderPlacement, bool)> {
    let (completion, requested) = slots.split_last()?;
    // A non-Host binding could trigger a separate Host retry.
    if requested.is_empty()
        || graph.nodes().is_empty()
        || slots
            .iter()
            .any(|slot| !slot.provider.device_id().is_host_accessible())
        || !requested
            .iter()
            .all(|slot| slot.provider.independent_regions().is_none())
    {
        return None;
    }
    let plain_source = crate::hetero::is_plain_region_source(graph);
    // Private artifacts still use compatibility. Only an audited retry
    // without a terminal fallback can split a live function source.
    (plain_source
        || crate::hetero::can_skip_closed_provider_leaf_discovery(graph)
        || (allow_live_functions
            && crate::hetero::is_unprepared_region_source(graph)
            && crate::hetero::is_flat_host_region_source(graph)))
    .then_some((requested, completion, plain_source))
}

fn has_resident_device(requested: &[ProviderPlacement]) -> bool {
    requested.iter().any(|slot| {
        crate::plugin_provider::resident_device_plugin(slot.provider.as_ref()).is_some()
    })
}

struct OrderedRegions<'a, 'g> {
    source: &'a OrderedHostSource<'g>,
    slots: &'a [ProviderPlacement],
    cpu: &'a Provider,
    mode: BuildPlacement,
    selected: &'a BuildEnvironment,
    probes: &'a [mixed::WholeProbe],
}

type PreparedSource<'g> = (Cow<'g, Graph>, bool);

/// Reuse both the legalized source and the Device decision if a closed
/// provider search has already inspected them.
#[derive(Default)]
struct Discovery<'g> {
    prepared: Option<PreparedSource<'g>>,
    device_declined: bool,
}

impl<'g> OrderedRegions<'_, 'g> {
    fn host_cover(
        &self,
        slots: &[ProviderPlacement],
        full_order: bool,
    ) -> Result<ControlFlow<SessionPlan, Option<Box<HeterogeneousPlan>>>> {
        mixed::try_build_ordered_host_cover(
            self.source,
            slots,
            self.cpu,
            self.mode.preparation,
            self.mode.log_growing_symbols,
            self.selected,
            full_order,
        )
    }

    fn device_cover(&self, audit_function_cuts: bool) -> Result<Option<SessionPlan>> {
        #[cfg(test)]
        crate::hetero::note_ordered_device_cover_attempt();
        mixed::try_build_ordered_device_host_cover(
            self.source,
            self.slots,
            self.mode,
            self.selected,
            audit_function_cuts,
            self.probes,
        )
    }

    fn placement_source(&self) -> Result<PreparedSource<'g>> {
        Ok(nxrt_executor::placement_source(
            self.source.graph,
            self.slots,
            &self.selected.load_limits,
            crate::executor::executor_owns_node,
        )?)
    }

    fn audit_functions(&self) -> Result<()> {
        nxrt_loader::function_inline::IrFunctionExpansionBudget::new(&self.selected.load_limits)
            .graph(self.source.graph, 0)?;
        Ok(())
    }

    fn known_ranks(&self) -> bool {
        self.source
            .graph
            .values()
            .values()
            .all(|value| value.tensor_shape().is_some())
    }

    fn search(&self, coverage: &mut Option<Box<CoverageDecline>>) -> Result<Option<SessionPlan>> {
        let retained = if self.mode.preserve_single_opset {
            None
        } else {
            match self.host_cover(self.slots, true)? {
                ControlFlow::Break(exec) => return Ok(Some(exec)),
                ControlFlow::Continue(plan) => plan,
            }
        };
        let no_terminal = coverage.is_none() && self.selected.fallback_ep.is_none();
        let mut discovery = Discovery::default();
        if coverage.is_none()
            && let ControlFlow::Break(outcome) = self.closed_regions(&mut discovery)?
        {
            return Ok(outcome);
        }
        let unclaimed = match self.discover(retained, discovery.prepared) {
            Ok(ControlFlow::Continue(PlacementDecision::SingleProvider(ep))) => {
                let only_implicit_cpu =
                    no_terminal && self.slots.last().is_some_and(|slot| slot.ep == ep);
                if !only_implicit_cpu {
                    return Ok(None);
                }
                if let Some(exec) = self.retry_host_cover()? {
                    return Ok(Some(exec));
                }
                None
            }
            Ok(ControlFlow::Continue(PlacementDecision::Heterogeneous(plan))) => {
                return self.bind_split(*plan);
            }
            // A closed Device region may handle a cut standalone kernels cannot.
            Ok(ControlFlow::Break(_)) if no_terminal => None,
            Err(error @ SessionError::UnsupportedOp { .. }) => Some(error),
            Ok(ControlFlow::Break(_))
            | Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => return Ok(None),
            Err(error) => return Err(error),
        };
        if !discovery.device_declined
            && let Some(exec) = self.device_cover(false)?
        {
            return Ok(Some(exec));
        }
        if let Some(error) = unclaimed {
            if self.selected.fallback_ep.is_none() {
                return Err(error);
            }
            // The configured provider must prepare the original source. The
            // primary's partial coverage cannot authorize this replacement.
            tracing::trace!(%error, "letting the configured whole fallback prepare an unclaimed source");
            *coverage = None;
        }
        Ok(None)
    }

    /// Break with a complete plan or return to terminal placement. Continue
    /// only when standalone discovery can still change the outcome.
    fn closed_regions(
        &self,
        discovery: &mut Discovery<'g>,
    ) -> Result<ControlFlow<Option<SessionPlan>>> {
        let graph = self.source.graph;
        let no_terminal = self.selected.fallback_ep.is_none();
        let portable = self.source.portable.get() == Some(&true);
        if !no_terminal
            && portable
            && let [requested @ .., _] = self.slots
            && requested
                .iter()
                .all(|slot| crate::placement::compile_only_host_compiler(slot.provider.as_ref()))
            && matches!(crate::hetero::standalone_shape_refusal(graph), Ok(None))
        {
            let (source, changed) = self.placement_source()?;
            if crate::hetero::is_unprepared_region_source(&source) {
                source.topological_order()?;
                tracing::trace!(
                    "ordered Host cover declined; preparing the configured whole fallback without standalone discovery"
                );
                return Ok(ControlFlow::Break(None));
            }
            discovery.prepared = Some((source, changed));
        }
        let Some((requested, completion, plain)) =
            ordered_closed_region_candidates(graph, self.slots, no_terminal)
        else {
            return Ok(ControlFlow::Continue(()));
        };
        if no_terminal && plain {
            if !graph.model_functions.is_empty() {
                self.audit_functions()?;
            }
            return self.device_cover(false).map(ControlFlow::Break);
        }
        if self.mode.preserve_single_opset {
            return Ok(ControlFlow::Continue(()));
        }
        if let Some(fallback) = self.selected.fallback_ep.as_deref() {
            if fallback.independent_regions().is_none() {
                return self.try_before_terminal(requested).map(ControlFlow::Break);
            }
            if requested.iter().all(|slot| {
                let provider = slot.provider.as_ref();
                provider.host_region_compiler().is_some()
                    && crate::plugin_provider::resident_device_plugin(provider).is_none()
            }) {
                return Ok(ControlFlow::Break(None));
            }
            return Ok(ControlFlow::Continue(()));
        }
        let resident = has_resident_device(requested);
        if resident || crate::hetero::can_skip_closed_provider_leaf_discovery(graph) || portable {
            return self.try_without_terminal(discovery, requested, completion, resident, portable);
        }
        Ok(ControlFlow::Continue(()))
    }

    fn try_before_terminal(&self, requested: &[ProviderPlacement]) -> Result<Option<SessionPlan>> {
        match crate::hetero::standalone_shape_refusal(self.source.graph) {
            Ok(None) => {
                self.audit_functions()?;
                self.device_cover(false)
            }
            Ok(Some(_))
                if has_resident_device(requested)
                    && self.known_ranks()
                    && crate::placement::compile_only_host_compiler(self.cpu.as_ref()) =>
            {
                self.device_cover(false)
            }
            Ok(Some(reason)) => {
                tracing::trace!(%reason, "keeping the configured whole fallback without an eligible ordered Device retry");
                Ok(None)
            }
            Err(error @ SessionError::HeterogeneousExecutionUnsupported { .. }) => {
                tracing::trace!(%error, "keeping the configured whole fallback without an eligible ordered Device retry");
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    fn try_without_terminal(
        &self,
        discovery: &mut Discovery<'g>,
        requested: &[ProviderPlacement],
        completion: &ProviderPlacement,
        resident: bool,
        portable: bool,
    ) -> Result<ControlFlow<Option<SessionPlan>>> {
        let graph = self.source.graph;
        let shape_refusal = match crate::hetero::standalone_shape_refusal(graph) {
            Ok(reason) if reason.is_none() || self.known_ranks() => reason,
            // Non-tensors and unknown ranks require the ordinary diagnostic path.
            Ok(_) | Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => {
                return Ok(ControlFlow::Continue(()));
            }
            Err(error) => return Err(error),
        };
        if shape_refusal.is_none() && !portable {
            self.audit_functions()?;
        }
        let live = nxrt_executor::contains_model_function_calls(graph);
        if resident && let Some(exec) = self.device_cover(live)? {
            return Ok(ControlFlow::Break(Some(exec)));
        }
        // A symbolic interior prevents extraction. The implicit CPU cannot win alone.
        if shape_refusal.is_some() || (!resident && !live) {
            return Ok(ControlFlow::Break(None));
        }
        // Live functions may expose artifacts that need standalone placement.
        let (source, changed) = if live {
            self.placement_source()?
        } else {
            (Cow::Borrowed(graph.as_ref()), false)
        };
        if crate::hetero::is_unprepared_region_source(&source) {
            if resident {
                source.topological_order()?;
                crate::hetero::check_whole_completion(&source, requested, completion)?;
                return Ok(ControlFlow::Break(None));
            }
            if !nxrt_executor::contains_model_function_calls(&source) {
                return Ok(ControlFlow::Break(None));
            }
        }
        discovery.prepared = Some((source, changed));
        discovery.device_declined = resident;
        Ok(ControlFlow::Continue(()))
    }

    fn discover(
        &self,
        retained: Option<Box<HeterogeneousPlan>>,
        prepared: Option<PreparedSource<'g>>,
    ) -> Result<ControlFlow<String, PlacementDecision>> {
        if let Some(plan) = retained {
            return plan.admit_ordered_split(Cow::Borrowed(self.source.graph), false, self.slots);
        }
        #[cfg(test)]
        crate::hetero::note_ordered_region_search();
        let source = match prepared {
            Some(source) => source,
            None => {
                if let Some(reason) = crate::hetero::standalone_shape_refusal(self.source.graph)? {
                    return Ok(ControlFlow::Break(reason));
                }
                self.placement_source()?
            }
        };
        crate::hetero::place_regions(source, self.slots)
    }

    fn retry_host_cover(&self) -> Result<Option<SessionPlan>> {
        // Live function offers must see the full, unfiltered provider order.
        if self.mode.preserve_single_opset
            || self.selected.execution_resources.is_some()
            || self
                .slots
                .iter()
                .all(|slot| slot.provider.device_id().is_host_accessible())
            || nxrt_executor::contains_model_function_calls(self.source.graph)
        {
            return Ok(None);
        }
        let hosts: Vec<_> = self
            .slots
            .iter()
            .filter(|slot| slot.provider.device_id().is_host_accessible())
            .cloned()
            .collect();
        Ok(self.host_cover(&hosts, false)?.break_value())
    }

    fn bind_split(&self, plan: HeterogeneousPlan) -> Result<Option<SessionPlan>> {
        RegionPlanBuilder {
            weights: self.source.weights,
            providers: self.slots,
            memory_owner: self.cpu,
            execution_resources: self.selected.execution_resources.clone(),
            log_growing_symbols: self.mode.log_growing_symbols,
            preparation: self.mode.preparation,
            limits: &self.selected.load_limits,
            shared_weights: self.selected.shared_weights.clone(),
        }
        .try_candidate(plan, self.source.graph, None)
    }
}
