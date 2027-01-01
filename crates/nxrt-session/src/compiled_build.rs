use super::*;

impl SessionBuilder {
    pub(super) fn build_compiled_host_cover(
        &mut self,
        mut graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_path: Option<&Path>,
        providers: ExecutionProviderOrder,
        admit_resources: HostCoverAdmission,
        shared_weights: Option<std::sync::Arc<SharedWeightSessionGuard>>,
    ) -> Result<InferenceSession> {
        executor::prepare_execution(&mut graph)?;
        graph.normalize_domains();
        nxrt_loader::validate_model_for_native_execution(&graph)?;
        let mut control = self.placement_control.take().unwrap_or_default();
        let model = self.placement_cost_model.take().unwrap_or_default();
        let candidates = placement_candidates(&providers);
        let resources = self.execution_resources.take();
        let mut incompatible = Vec::new();
        if let Some(resources) = &resources {
            for candidate in &candidates {
                if !control.excluded_eps.contains(&candidate.ep)
                    && let Err(error) = resources.validate_provider(candidate.provider.as_ref())
                {
                    control.excluded_eps.insert(candidate.ep);
                    incompatible.push(format!("EpId({}): {error}", candidate.ep.0));
                }
            }
        }
        let with_resource_context = |error| {
            if incompatible.is_empty() {
                return error;
            }
            let detail = incompatible.join("; ");
            match error {
                SessionError::HeterogeneousExecutionUnsupported { placement_summary } => {
                    SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "{placement_summary}. Incompatible resources: {detail}"
                        ),
                    }
                }
                SessionError::Internal(reason) => {
                    SessionError::Internal(format!("{reason}. Incompatible resources: {detail}"))
                }
                error => error,
            }
        };
        let offers = hetero::HostRegionOffers::query_for_providers(
            std::sync::Arc::new(graph),
            weights,
            model_path,
            candidates,
            &self.load_limits,
            hetero::HostOfferConstraints::Resolve {
                control: control.clone(),
                shared_weights: shared_weights.as_deref(),
            },
            PreparationOptions::Fixed,
            |_, _| true,
        )
        .map_err(&with_resource_context)?;
        let allow_split = session_build::hetero_placement_env_enabled(true);
        let selected = offers
            .search_with_policy(model, control, allow_split, true, admit_resources)
            .map_err(with_resource_context)?;
        selected.build_session(resources, shared_weights)
    }
}
